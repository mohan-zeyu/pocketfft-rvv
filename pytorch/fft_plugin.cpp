// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// The engine for a PyTorch that is installed already: this library registers other CPU kernels for
// the three operators behind torch.fft, torch.stft and torch.istft. README.md says how to build,
// use and check it.
//
// The arguments and results are those of PyTorch's own kernels, which are in
// aten/src/ATen/native/mkl/SpectralOps.cpp. Those make a new plan for every call and use one
// thread. Here, plans are kept, and several threads share the lines of a large tensor.

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <pthread.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/Resize.h>
#include <ATen/native/SpectralOpsUtils.h>
#include <torch/library.h>

// A transform may use one thread for so many numbers. This is what PyTorch's other operators do;
// tests set a smaller one.
#ifndef FFT_PLUGIN_GRAIN
#  define FFT_PLUGIN_GRAIN 32768
#endif

// ---- threads and plans for pocketfft_hdronly.h ----

namespace
  {

// Calls work(0), ..., work(count-1) on the threads of PyTorch's other operators. Threads of
// pocketfft's own would compete with these, which wait busily for a while after every operator, and
// if the main thread is tied to a processor (OMP_PROC_BIND), they would all be tied to that one.
//
// The parts of an iterator over `count` bytes reach these threads through code in PyTorch's
// library. at::parallel_for in this file would need -fopenmp and the same OpenMP library.
void on_pytorch_threads(size_t count, const std::function<void(size_t)> &work)
  {
  at::Tensor bytes = at::empty({int64_t(count)}, at::kByte);
  const char *const first = static_cast<const char *>(bytes.const_data_ptr());
  const auto do_part = [&](char **data, const int64_t *stride, int64_t length)
  {
    for (int64_t k = 0; k < length; ++k)
      work(size_t(data[0] + k * stride[0] - first));
  };
  at::TensorIterator::nullary_op(bytes).for_each(do_part, 1);
  }

constexpr size_t kept_plans = 16;

// Longer plans take up to 30 bytes per point (float). Unless a tensor is a single line, making them
// is little of the time.
constexpr size_t longest_kept_plan = 65536;

// A plan from those of this kind that this thread has used last, or a new one.
//
// pocketfft's own cache (POCKETFFT_CACHE_SIZE) belongs to all threads. A process made by fork()
// would wait forever for its lock if another thread held it at that moment, and a thread that is
// still running at the end of the program would use a cache that is gone.
template<typename Plan>
std::shared_ptr<Plan> kept_plan(size_t length)
  {
  if (length > longest_kept_plan) return std::make_shared<Plan>(length);
  thread_local std::array<std::shared_ptr<Plan>, kept_plans> plans;  // the last one used is first
  const auto fits = [&](const std::shared_ptr<Plan> &plan)
  { return plan && (plan->length() == length); };
  const auto free_or_fits = [&](const std::shared_ptr<Plan> &plan) { return !plan || fits(plan); };
  // if there is neither, the last place: its plan has not been used for the longest time
  const auto place = std::find_if(plans.begin(), plans.end() - 1, free_or_fits);
  if (!fits(*place)) *place = std::make_shared<Plan>(length);
  std::rotate(plans.begin(), place, place + 1);
  return plans.front();
  }

  }  // namespace

#define POCKETFFT_THREAD_MAP on_pytorch_threads
#define POCKETFFT_GET_PLAN kept_plan
#include <pocketfft_hdronly.h>

namespace
  {

using at::DimVector;
using at::IntArrayRef;
using at::Tensor;

// ---- tensors as pocketfft sees them ----

pocketfft::shape_t shape(const Tensor &t)
  {
  return pocketfft::shape_t(t.sizes().begin(), t.sizes().end());
  }

pocketfft::shape_t axes(IntArrayRef dim) { return pocketfft::shape_t(dim.begin(), dim.end()); }

pocketfft::stride_t strides_in_bytes(const Tensor &t)
  {
  pocketfft::stride_t strides(t.strides().begin(), t.strides().end());
  for (auto &stride : strides)
    stride *= t.element_size();
  return strides;
  }

// The numbers of a tensor. This is not t.const_data_ptr<T>(), because clang looks for that under
// another name than the one it has in a PyTorch compiled by GCC.
template<typename T>
const T *numbers(const Tensor &t)
  {
  constexpr auto type = c10::CppTypeToScalarType<T>::value;
  TORCH_CHECK(
      t.scalar_type() == type, "expected scalar type ", type, " but found ", t.scalar_type());
  return static_cast<const T *>(t.const_data_ptr());
  }

// c10::complex and std::complex have the same layout.
template<typename T>
const std::complex<T> *complex_numbers(const Tensor &t)
  {
  return reinterpret_cast<const std::complex<T> *>(numbers<c10::complex<T>>(t));
  }
template<typename T>
std::complex<T> *complex_result(const Tensor &t)
  {
  return reinterpret_cast<std::complex<T> *>(t.data_ptr<c10::complex<T>>());
  }

// calls function(T()), where T is float or double, the type of the numbers in t
template<typename Function>
void with_type(const Tensor &t, Function function)
  {
  if (c10::toRealValueType(t.scalar_type()) == at::kFloat)
    function(float());
  else
    function(double());
  }

// ---- how a transform is done ----

// The factor of the result. `whole` is the input or output that has the size of the transform.
template<typename T>
T factor(const Tensor &whole, IntArrayRef dim, int64_t normalization)
  {
  using mode = at::native::fft_norm_mode;
  int64_t n = 1;
  for (auto d : dim)
    n *= whole.size(d);
  switch (mode(normalization))
    {
  case mode::none: return T(1);
  case mode::by_n: return T(1) / T(n);
  case mode::by_root_n: return T(1) / std::sqrt(T(n));
    }
  TORCH_CHECK(false, "Unsupported normalization type ", normalization);
  }

// In a process made by fork(), GCC's OpenMP waits forever if its parent had threads. PyTorch's own
// kernels work there, because they use one.
bool is_forked = false;
const int registered = pthread_atfork(nullptr, nullptr, [] { is_forked = true; });

// At most as many as torch.set_num_threads() says. pocketfft uses fewer if there are fewer lines.
size_t thread_count(const Tensor &whole)
  {
  if (at::in_parallel_region() || is_forked) return 1;
  const int64_t useful = whole.numel() / FFT_PLUGIN_GRAIN;
  return size_t(std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), useful)));
  }

// ---- the kernels ----

Tensor fft_c2c(const Tensor &self, IntArrayRef dim, int64_t normalization, bool forward)
  {
  TORCH_CHECK(self.is_complex());
  if (dim.empty()) return self.clone();
  Tensor result = at::empty(self.sizes(), self.options());
  with_type(self,
      [&](auto number)
      {
        using T = decltype(number);
        pocketfft::c2c(shape(self), strides_in_bytes(self), strides_in_bytes(result), axes(dim),
            forward, complex_numbers<T>(self), complex_result<T>(result),
            factor<T>(self, dim, normalization), thread_count(self));
      });
  return result;
  }

Tensor fft_r2c(const Tensor &self, IntArrayRef dim, int64_t normalization, bool onesided)
  {
  TORCH_CHECK(self.is_floating_point());
  DimVector size(self.sizes().begin(), self.sizes().end());
  const size_t last = size_t(dim.back());  // an error if there is none
  if (onesided) size[last] = size[last] / 2 + 1;
  Tensor result = at::empty(size, self.options().dtype(c10::toComplexType(self.scalar_type())));
  with_type(self,
      [&](auto number)
      {
        using T = decltype(number);
        pocketfft::r2c(shape(self), strides_in_bytes(self), strides_in_bytes(result), axes(dim),
            true, numbers<T>(self), complex_result<T>(result), factor<T>(self, dim, normalization),
            thread_count(self));
      });
  if (!onesided) at::native::_fft_fill_with_conjugate_symmetry_(result, dim);
  return result;
  }

Tensor fft_c2r(const Tensor &self, IntArrayRef dim, int64_t normalization, int64_t last_dim_size)
  {
  TORCH_CHECK(self.is_complex());
  DimVector size(self.sizes().begin(), self.sizes().end());
  size[size_t(dim.back())] = last_dim_size;
  Tensor result = at::empty(size, self.options().dtype(c10::toRealValueType(self.scalar_type())));
  with_type(self,
      [&](auto number)
      {
        using T = decltype(number);
        pocketfft::c2r(shape(result), strides_in_bytes(self), strides_in_bytes(result), axes(dim),
            false, complex_numbers<T>(self), result.data_ptr<T>(),
            factor<T>(result, dim, normalization), thread_count(result));
      });
  return result;
  }

// The same with a tensor for the result
Tensor &copy_to(Tensor &out, const Tensor &result)
  {
  at::native::resize_output(out, result.sizes());
  return out.copy_(result);
  }
Tensor &fft_c2c_out(
    const Tensor &self, IntArrayRef dim, int64_t normalization, bool forward, Tensor &out)
  {
  return copy_to(out, fft_c2c(self, dim, normalization, forward));
  }
Tensor &fft_r2c_out(
    const Tensor &self, IntArrayRef dim, int64_t normalization, bool onesided, Tensor &out)
  {
  return copy_to(out, fft_r2c(self, dim, normalization, onesided));
  }
Tensor &fft_c2r_out(
    const Tensor &self, IntArrayRef dim, int64_t normalization, int64_t last_dim_size, Tensor &out)
  {
  return copy_to(out, fft_c2r(self, dim, normalization, last_dim_size));
  }

  }  // namespace

TORCH_LIBRARY_IMPL(aten, CPU, library)
  {
  library.impl("_fft_c2c", TORCH_FN(fft_c2c));
  library.impl("_fft_c2c.out", TORCH_FN(fft_c2c_out));
  library.impl("_fft_r2c", TORCH_FN(fft_r2c));
  library.impl("_fft_r2c.out", TORCH_FN(fft_r2c_out));
  library.impl("_fft_c2r", TORCH_FN(fft_c2r));
  library.impl("_fft_c2r.out", TORCH_FN(fft_c2r_out));
  }
