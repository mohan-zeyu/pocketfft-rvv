// The engine for a PyTorch that is installed already: this library registers other CPU kernels for the three operators behind torch.fft, torch.stft
// and torch.istft. PyTorch is not built again. The arguments and results are those of PyTorch's own kernels (SpectralOps.cpp in aten/src/ATen/native/mkl).
// These make a new plan for every call and use one thread; here, plans are kept, and large tensors of several lines are transformed by several of the
// threads that PyTorch has.
//
//     pytorch/build.sh fft_plugin.so
//     python3 -c "import torch; torch.ops.load_library('./fft_plugin.so'); print(torch.fft.fft(torch.ones(4)))"
//
// PyTorch warns once that kernels are replaced. Programs that AOTInductor has compiled call PyTorch's own kernels directly, not these.
// Not for versions with MKL, which has a faster FFT; there is none for RISC-V.
#ifndef FFT_PLUGIN_GRAIN
#define FFT_PLUGIN_GRAIN 32768          // a thread for so many numbers, as in PyTorch's other operators
#endif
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

// Calls f(0), ..., f(n-1) on the threads of PyTorch's other operators. Threads of pocketfft's own would compete with these, which wait busily for a while
// after every operator, and where the main thread is tied to a processor (OMP_PROC_BIND) they would all be tied to that one. The parts of an iterator over
// n bytes reach PyTorch's threads through code inside of its library; at::parallel_for in this file would need -fopenmp and the same OpenMP library.
static void on_pytorch_threads(size_t n, const std::function<void(size_t)> &f)
  {
  at::Tensor bytes = at::empty({int64_t(n)}, at::kByte);
  const char *const first = static_cast<const char *>(bytes.const_data_ptr());
  auto iter = at::TensorIterator::nullary_op(bytes);
  iter.for_each([&](char **data, const int64_t *stride, int64_t count)
    { for (int64_t k=0; k<count; ++k) f(size_t(data[0]+k*stride[0]-first)); }, 1);
  }
#define POCKETFFT_THREAD_MAP on_pytorch_threads

// Of each kind, the 16 plans that this thread has used last. With pocketfft's own cache (POCKETFFT_CACHE_SIZE) all threads would share them: a process made
// by fork() would wait forever for the lock if another thread held it at that moment, and a thread that outlives main() would use a cache that is gone.
// Plans of longer lines are not kept: they take up to 30 bytes per point (float), and unless the tensor is a single line, little of the time.
template<typename Plan> static std::shared_ptr<Plan> kept_plan(size_t length)
  {
  if (length>65536) return std::make_shared<Plan>(length);
  thread_local std::array<std::shared_ptr<Plan>, 16> plans;     // the last one used comes first
  const auto p = std::find_if(plans.begin(), plans.end()-1, [&](const std::shared_ptr<Plan> &x) { return !x || (x->length()==length); });
  if (!*p || ((*p)->length()!=length)) *p = std::make_shared<Plan>(length);
  std::rotate(plans.begin(), p, p+1);
  return plans.front();
  }
#define POCKETFFT_GET_PLAN kept_plan
#include <pocketfft_hdronly.h>

namespace {

using at::Tensor; using at::IntArrayRef; using at::DimVector;

pocketfft::shape_t shape(const Tensor &t) { return pocketfft::shape_t(t.sizes().begin(), t.sizes().end()); }
pocketfft::shape_t axes(IntArrayRef dim) { return pocketfft::shape_t(dim.begin(), dim.end()); }
pocketfft::stride_t strides(const Tensor &t)
  {
  pocketfft::stride_t s(t.strides().begin(), t.strides().end());
  for (auto &x : s) x *= t.element_size();
  return s;
  }
// The numbers of a tensor. Not t.const_data_ptr<T>(): clang looks for it under another name than a PyTorch compiled by GCC has it.
template<typename T> const T *numbers(const Tensor &t)
  {
  constexpr auto type = c10::CppTypeToScalarType<T>::value;
  TORCH_CHECK(t.scalar_type()==type, "expected scalar type ", type, " but found ", t.scalar_type());
  return static_cast<const T *>(t.const_data_ptr());
  }
template<typename T> const std::complex<T> *in(const Tensor &t) { return reinterpret_cast<const std::complex<T> *>(numbers<c10::complex<T>>(t)); }
template<typename T> std::complex<T> *out(const Tensor &t) { return reinterpret_cast<std::complex<T> *>(t.data_ptr<c10::complex<T>>()); }

// calls f with a float or a double, the type of the numbers in t
template<typename F> void with_type(const Tensor &t, F f) { if (c10::toRealValueType(t.scalar_type())==at::kFloat) f(float()); else f(double()); }

// whole: the input or output that has the size of the transform
template<typename T> T factor(const Tensor &whole, IntArrayRef dim, int64_t normalization)
  {
  using mode = at::native::fft_norm_mode;
  TORCH_CHECK((normalization>=0) && (normalization<=2), "Unsupported normalization type ", normalization);
  int64_t n = 1;
  for (auto d : dim) n *= whole.size(d);
  return mode(normalization)==mode::by_n ? T(1)/T(n) : mode(normalization)==mode::by_root_n ? T(1)/std::sqrt(T(n)) : T(1);
  }
// In a process made by fork() GCC's OpenMP waits forever if its parent had threads. PyTorch's own kernels work there, because they use one.
bool forked = false;
const int at_fork = pthread_atfork(nullptr, nullptr, [] { forked = true; });
size_t threads(const Tensor &whole)     // at most as many as torch.set_num_threads() says; pocketfft takes one for a single line
  {
  if (at::in_parallel_region() || forked) return 1;
  return size_t(std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), whole.numel()/FFT_PLUGIN_GRAIN)));
  }

Tensor c2c(const Tensor &self, IntArrayRef dim, int64_t normalization, bool forward)
  {
  TORCH_CHECK(self.is_complex());
  if (dim.empty()) return self.clone();
  Tensor res = at::empty(self.sizes(), self.options());
  with_type(self, [&](auto t) {
    using T = decltype(t);
    pocketfft::c2c(shape(self), strides(self), strides(res), axes(dim), forward, in<T>(self), out<T>(res), factor<T>(self, dim, normalization), threads(self));
    });
  return res;
  }

Tensor r2c(const Tensor &self, IntArrayRef dim, int64_t normalization, bool onesided)
  {
  TORCH_CHECK(self.is_floating_point());
  DimVector size(self.sizes().begin(), self.sizes().end());
  const auto last = dim.back();         // throws if there is none
  if (onesided) size[last] = size[last]/2+1;
  Tensor res = at::empty(size, self.options().dtype(c10::toComplexType(self.scalar_type())));
  with_type(self, [&](auto t) {
    using T = decltype(t);
    pocketfft::r2c(shape(self), strides(self), strides(res), axes(dim), true, numbers<T>(self), out<T>(res), factor<T>(self, dim, normalization), threads(self));
    });
  if (!onesided) at::native::_fft_fill_with_conjugate_symmetry_(res, dim);
  return res;
  }

Tensor c2r(const Tensor &self, IntArrayRef dim, int64_t normalization, int64_t last_dim_size)
  {
  TORCH_CHECK(self.is_complex());
  DimVector size(self.sizes().begin(), self.sizes().end());
  size[dim.back()] = last_dim_size;
  Tensor res = at::empty(size, self.options().dtype(c10::toRealValueType(self.scalar_type())));
  with_type(self, [&](auto t) {
    using T = decltype(t);
    pocketfft::c2r(shape(res), strides(self), strides(res), axes(dim), false, in<T>(self), res.data_ptr<T>(), factor<T>(res, dim, normalization), threads(res));
    });
  return res;
  }

Tensor &put(const Tensor &res, Tensor &out) { at::native::resize_output(out, res.sizes()); return out.copy_(res); }
Tensor &c2c_out(const Tensor &x, IntArrayRef dim, int64_t normalization, bool forward, Tensor &out) { return put(c2c(x, dim, normalization, forward), out); }
Tensor &r2c_out(const Tensor &x, IntArrayRef dim, int64_t normalization, bool onesided, Tensor &out) { return put(r2c(x, dim, normalization, onesided), out); }
Tensor &c2r_out(const Tensor &x, IntArrayRef dim, int64_t normalization, int64_t size, Tensor &out) { return put(c2r(x, dim, normalization, size), out); }

} // unnamed namespace

TORCH_LIBRARY_IMPL(aten, CPU, m)
  {
  m.impl("_fft_c2c", TORCH_FN(c2c)); m.impl("_fft_c2c.out", TORCH_FN(c2c_out));
  m.impl("_fft_r2c", TORCH_FN(r2c)); m.impl("_fft_r2c.out", TORCH_FN(r2c_out));
  m.impl("_fft_c2r", TORCH_FN(c2r)); m.impl("_fft_c2r.out", TORCH_FN(c2r_out));
  }
