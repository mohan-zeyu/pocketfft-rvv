// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
// The section "NumPy" has loops of numpy/fft/_pocketfft_umath.cpp (NumPy 2.5):
// Copyright (C) 2004-2018 Max-Planck-Society, author Martin Reinecke
// Copyright (c) 2005-2025, NumPy Developers
// THIRD_PARTY.md has the terms of both, which are those of the BSD-3-Clause licence.
//
// calls.cpp - pocketfft called the way NumPy, PyTorch and SciPy call it: one kind of call,
// repeated.
//
//   calls <function> <float|double> <shape> <axes> <repetitions> [time]
//
// Shape and axes are numbers with commas, for example 64,1024 1. The shape is that of the real or
// of the full complex array. The functions:
//
//   numpy-fft, -ifft, -rfft, -irfft   one axis. For each index of the other axes but the last one,
//                                     NumPy makes a plan and transforms line by line or, if there
//                                     are at least VLEN<T>::val lines, all lines in one call.
//   torch-c2c, -r2c, -c2r             the public functions with the whole shape
//   torch-istft                       the transform inside torch.istft: in the spectrum, the frames
//                                     are the fast axis
//   dct1 to dct4, dst1 to dst4        scipy.fft up to version 1.17 with norm="ortho"
//   fftpack                           scipy.fftpack.rfft: the spectrum in the order of FFTPACK
//   plan-c2c, -r2c, -c2r              one line in place with a plan that exists
//
// NumPy and PyTorch make a plan in every call. SciPy keeps 16: for its functions, compile with
// -DPOCKETFFT_CACHE_SIZE=16.
//
// The output is a hash of the result and, with "time", the nanoseconds of a repetition.
#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"

#include "../tests/common.h"

#include <chrono>
#include <cstdlib>
#include <cstring>

namespace
  {

using std::ptrdiff_t;
using std::size_t;
using test::contiguous;
using test::product;
using test::shape;
using test::strides;
namespace detail = pocketfft::detail;

// ---- NumPy ----
//
// The loops of _pocketfft_umath.cpp for lines along one axis, without the interface of a ufunc.

struct inner_loop
  {
  const char *in;
  char *out;
  size_t lines;
  ptrdiff_t next_line_in, next_line_out;  // bytes from one line to the next one
  ptrdiff_t step_in, step_out;            // bytes from one element of a line to the next one
  };

template<typename T>
void copy_input(const char *in, ptrdiff_t step, size_t available, T *buffer, size_t n)
  {
  const size_t copied = available <= n ? available : n;
  size_t i = 0;
  for (; i < copied; ++i, in += step)
    buffer[i] = *reinterpret_cast<const T *>(in);
  for (; i < n; ++i)
    buffer[i] = 0;
  }

template<typename T>
void copy_output(const T *buffer, char *out, ptrdiff_t step, size_t n)
  {
  for (size_t i = 0; i < n; ++i, out += step)
    *reinterpret_cast<T *>(out) = buffer[i];
  }

// Whether NumPy hands over all lines in one call: only if there are vectors, and a vector of lines
template<typename T>
bool in_one_call(size_t lines)
  {
#ifdef POCKETFFT_NO_VECTORS
  constexpr size_t lanes = 1;
#else
  constexpr size_t lanes = detail::VLEN<T>::val;
#endif
  return (lanes > 1) && (lines >= lanes);
  }

template<typename T>
__attribute__((noinline)) void fft_loop(inner_loop l, size_t n, bool forward, T factor)
  {
  typedef std::complex<T> C;
  if (in_one_call<T>(l.lines))
    {
    pocketfft::c2c<T>({l.lines, n}, {l.next_line_in, l.step_in}, {l.next_line_out, l.step_out}, {1},
        forward, reinterpret_cast<const C *>(l.in), reinterpret_cast<C *>(l.out), factor);
    return;
    }
  const auto plan = detail::get_plan<detail::pocketfft_c<T>>(n);
  const bool buffered = l.step_out != sizeof(C);
  detail::arr<C> buffer(buffered ? n : 0);
  for (size_t i = 0; i < l.lines; ++i, l.in += l.next_line_in, l.out += l.next_line_out)
    {
    C *const line = buffered ? buffer.data() : reinterpret_cast<C *>(l.out);
    if (l.in != reinterpret_cast<char *>(line)) copy_input(l.in, l.step_in, n, line, n);
    plan->exec(reinterpret_cast<detail::cmplx<T> *>(line), factor, forward);
    if (buffered) copy_output(line, l.out, l.step_out, n);
    }
  }

template<typename T>
__attribute__((noinline)) void rfft_loop(inner_loop l, size_t n, T factor)
  {
  typedef std::complex<T> C;
  const size_t spectrum = n / 2 + 1;
  if (in_one_call<T>(l.lines))
    {
    pocketfft::r2c<T>({l.lines, n}, {l.next_line_in, l.step_in}, {l.next_line_out, l.step_out}, 1,
        true, reinterpret_cast<const T *>(l.in), reinterpret_cast<C *>(l.out), factor);
    return;
    }
  const auto plan = detail::get_plan<detail::pocketfft_r<T>>(n);
  const bool buffered = l.step_out != sizeof(C);
  detail::arr<C> buffer(buffered ? spectrum : 0);
  for (size_t i = 0; i < l.lines; ++i, l.in += l.next_line_in, l.out += l.next_line_out)
    {
    C *const line = buffered ? buffer.data() : reinterpret_cast<C *>(l.out);
    T *const numbers = reinterpret_cast<T *>(line) + 1;  // re X[0], re X[1], im X[1], ...
    copy_input(l.in, l.step_in, n, numbers, 2 * spectrum - 1);
    plan->exec(numbers, factor, true);
    line[0] = line[0].imag();
    if (buffered) copy_output(line, l.out, l.step_out, spectrum);
    }
  }

template<typename T>
__attribute__((noinline)) void irfft_loop(inner_loop l, size_t n, T factor)
  {
  typedef std::complex<T> C;
  const size_t spectrum = n / 2 + 1;
  if (in_one_call<T>(l.lines))
    {
    pocketfft::c2r<T>({l.lines, n}, {l.next_line_in, l.step_in}, {l.next_line_out, l.step_out}, 1,
        false, reinterpret_cast<const C *>(l.in), reinterpret_cast<T *>(l.out), factor);
    return;
    }
  const auto plan = detail::get_plan<detail::pocketfft_r<T>>(n);
  const bool buffered = l.step_out != sizeof(T);
  detail::arr<T> buffer(buffered ? n : 0);
  for (size_t i = 0; i < l.lines; ++i, l.in += l.next_line_in, l.out += l.next_line_out)
    {
    T *const line = buffered ? buffer.data() : reinterpret_cast<T *>(l.out);
    const auto real_part = [&](size_t k)
    { return *reinterpret_cast<const T *>(l.in + ptrdiff_t(k) * l.step_in); };
    line[0] = real_part(0);
    if (n > 1)
      {
      copy_input(
          l.in + l.step_in, l.step_in, spectrum - 1, reinterpret_cast<C *>(line + 1), (n - 1) / 2);
      if (n % 2 == 0) line[n - 1] = real_part(n / 2);
      }
    plan->exec(line, factor, false);
    if (buffered) copy_output(line, l.out, l.step_out, n);
    }
  }

// Calls f for each index of the axes that are neither transformed nor the last one of the others,
// as the machinery of ufuncs does it.
template<typename F>
void for_each_inner_loop(const shape &size, size_t axis, const strides &in, const strides &out,
    const char *from, char *to, const F &f)
  {
  shape others;
  strides others_in, others_out;
  for (size_t a = 0; a < size.size(); ++a)
    if (a != axis)
      {
      others.push_back(size[a]);
      others_in.push_back(in[a]);
      others_out.push_back(out[a]);
      }
  if (others.empty())
    {
    others = {1};
    others_in = others_out = {0};
    }
  const size_t lines = others.back();
  others.pop_back();
  for (size_t i = 0; i < product(others); ++i)
    {
    size_t rest = i;
    ptrdiff_t offset_in = 0, offset_out = 0;
    for (size_t a = others.size(); a-- > 0;)
      {
      offset_in += ptrdiff_t(rest % others[a]) * others_in[a];
      offset_out += ptrdiff_t(rest % others[a]) * others_out[a];
      rest /= others[a];
      }
    f(inner_loop{from + offset_in, to + offset_out, lines, others_in.back(), others_out.back(),
        in[axis], out[axis]});
    }
  }

// ---- the functions ----

enum class project
  {
  numpy,
  torch,
  scipy,
  plan
  };
enum class kind
  {
  c2c,
  r2c,
  c2r,
  dct,
  dst,
  fftpack
  };

struct function
  {
  const char *name;
  project by;
  kind what;
  bool forward;
  int type;  // of a cosine or sine transform
  };
const function functions[] = {{"numpy-fft", project::numpy, kind::c2c, true, 0},
    {"numpy-ifft", project::numpy, kind::c2c, false, 0},
    {"numpy-rfft", project::numpy, kind::r2c, true, 0},
    {"numpy-irfft", project::numpy, kind::c2r, false, 0},
    {"torch-c2c", project::torch, kind::c2c, true, 0},
    {"torch-r2c", project::torch, kind::r2c, true, 0},
    {"torch-c2r", project::torch, kind::c2r, false, 0},
    {"torch-istft", project::torch, kind::c2r, false, 0},
    {"dct1", project::scipy, kind::dct, true, 1}, {"dct2", project::scipy, kind::dct, true, 2},
    {"dct3", project::scipy, kind::dct, true, 3}, {"dct4", project::scipy, kind::dct, true, 4},
    {"dst1", project::scipy, kind::dst, true, 1}, {"dst2", project::scipy, kind::dst, true, 2},
    {"dst3", project::scipy, kind::dst, true, 3}, {"dst4", project::scipy, kind::dst, true, 4},
    {"fftpack", project::scipy, kind::fftpack, true, 0},
    {"plan-c2c", project::plan, kind::c2c, true, 0},
    {"plan-r2c", project::plan, kind::r2c, true, 0},
    {"plan-c2r", project::plan, kind::c2r, false, 0}};

double nanoseconds()
  {
  const auto since_start = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::nano>(since_start).count();
  }

template<typename T>
void print_hash(const std::vector<T> &numbers)
  {
  double sum = 0;
  for (size_t i = 0; i < numbers.size(); ++i)
    sum += double(numbers[i]) * double(1 + i % 7);
  std::uint64_t bits;
  std::memcpy(&bits, &sum, sizeof(bits));
  std::printf("%016llx\n", static_cast<unsigned long long>(bits));
  }

// A call with its arrays
template<typename T>
class call
  {
  typedef std::complex<T> C;
  const function f;
  const shape size, axes;
  T factor;
  strides in, out;
  std::vector<T> x, y;

  // The spectrum of n real numbers has n/2+1 elements.
  shape spectrum() const
    {
    shape result = size;
    result[axes.back()] = size[axes.back()] / 2 + 1;
    return result;
    }

  void choose_factor()
    {
    factor = 1;
    for (const size_t axis : axes)
      {
      if (!f.forward) factor /= T(size[axis]);
      if ((f.what == kind::dct) || (f.what == kind::dst)) factor /= std::sqrt(T(2 * size[axis]));
      }
    // the result is the input of the next repetition, and this keeps the numbers in range
    if (f.by == project::plan) factor = 1 / std::sqrt(T(size[0]));
    }

  void make_arrays()
    {
    const bool from_complex = (f.what == kind::c2c) || (f.what == kind::c2r);
    const bool to_complex = (f.what == kind::c2c) || (f.what == kind::r2c);
    const shape from = f.what == kind::c2r ? spectrum() : size;
    const shape to = f.what == kind::r2c ? spectrum() : size;
    in = contiguous(from, from_complex ? sizeof(C) : sizeof(T));
    out = contiguous(to, to_complex ? sizeof(C) : sizeof(T));
    if (std::strcmp(f.name, "torch-istft") == 0) in = {sizeof(C), ptrdiff_t(size[0] * sizeof(C))};
    x = test::random_numbers(1).numbers<T>(product(from) * (from_complex ? 2 : 1));
    if ((f.by == project::plan) && (f.what == kind::c2r)) x.resize(size[0]);  // in FFTPACK's order
    y.resize(product(to) * (to_complex ? 2 : 1));
    }

  void run_numpy()
    {
    const size_t n = size[axes[0]];
    for_each_inner_loop(size, axes[0], in, out, reinterpret_cast<const char *>(x.data()),
        reinterpret_cast<char *>(y.data()),
        [&](const inner_loop &l)
        {
          if (f.what == kind::c2c)
            fft_loop<T>(l, n, f.forward, factor);
          else if (f.what == kind::r2c)
            rfft_loop<T>(l, n, factor);
          else
            irfft_loop<T>(l, n, factor);
        });
    }

  void run_public_function()
    {
    const T *const from = x.data();
    T *const to = y.data();
    const C *const complex_from = reinterpret_cast<const C *>(from);
    C *const complex_to = reinterpret_cast<C *>(to);
    switch (f.what)
      {
    case kind::c2c:
      pocketfft::c2c(size, in, out, axes, f.forward, complex_from, complex_to, factor);
      break;
    case kind::r2c: pocketfft::r2c(size, in, out, axes, true, from, complex_to, factor); break;
    case kind::c2r: pocketfft::c2r(size, in, out, axes, false, complex_from, to, factor); break;
    case kind::dct: pocketfft::dct(size, in, out, axes, f.type, from, to, factor, true); break;
    case kind::dst: pocketfft::dst(size, in, out, axes, f.type, from, to, factor, true); break;
    case kind::fftpack:
      pocketfft::r2r_fftpack(size, in, out, axes, true, true, from, to, factor);
      break;
      }
    }

  // The time of all repetitions of one line in place, without that of making the plan
  double run_plan(long repetitions)
    {
    const size_t n = size[0];
    double begin;
    if (f.what == kind::c2c)
      {
      const detail::pocketfft_c<T> plan(n);
      begin = nanoseconds();
      for (long i = 0; i < repetitions; ++i)
        plan.exec(reinterpret_cast<detail::cmplx<T> *>(x.data()), factor, true);
      }
    else
      {
      const detail::pocketfft_r<T> plan(n);
      begin = nanoseconds();
      for (long i = 0; i < repetitions; ++i)
        plan.exec(x.data(), factor, f.forward);
      }
    return nanoseconds() - begin;
    }

  public:
  call(const function &what, const shape &size_, const shape &axes_)
      : f(what), size(size_), axes(axes_)
    {
    choose_factor();
    make_arrays();
    }

  // Returns the nanoseconds of all repetitions together.
  double run(long repetitions)
    {
    if (f.by == project::plan) return run_plan(repetitions);
    const double begin = nanoseconds();
    for (long i = 0; i < repetitions; ++i)
      if (f.by == project::numpy)
        run_numpy();
      else
        run_public_function();
    return nanoseconds() - begin;
    }

  void print_result() const { print_hash(f.by == project::plan ? x : y); }
  };

// ---- the command line ----

shape numbers_with_commas(const char *text)
  {
  shape result;
  char *rest;
  for (const char *p = text; *p != 0; p = *rest == ',' ? rest + 1 : rest)
    {
    result.push_back(std::strtoull(p, &rest, 10));
    if (rest == p) return {};
    }
  return result;
  }

const function *find_function(const char *name)
  {
  for (const function &f : functions)
    if (std::strcmp(f.name, name) == 0) return &f;
  return nullptr;
  }

bool is_valid(const shape &size, const shape &axes)
  {
  if (size.empty() || axes.empty() || (product(size) == 0)) return false;
  return std::all_of(axes.begin(), axes.end(), [&](size_t axis) { return axis < size.size(); });
  }

template<typename T>
void measure(const function &f, const shape &size, const shape &axes, long repetitions, bool timed)
  {
  call<T> c(f, size, axes);
  const double time = c.run(repetitions);
  if (timed) std::printf("%.1f ns\n", time / double(repetitions));
  c.print_result();
  }

  }  // namespace

int main(int argc, char **argv)
  {
  const function *const f = argc >= 6 ? find_function(argv[1]) : nullptr;
  if (f == nullptr)
    {
    std::fprintf(stderr,
        "usage: calls <function> <float|double> <shape> <axes> <repetitions> [time]\nfunctions:");
    for (const function &known : functions)
      std::fprintf(stderr, " %s", known.name);
    std::fprintf(stderr, "\n");
    return 2;
    }
  const shape size = numbers_with_commas(argv[3]), axes = numbers_with_commas(argv[4]);
  if (!is_valid(size, axes))
    {
    std::fprintf(stderr, "calls: no array of shape %s with axes %s\n", argv[3], argv[4]);
    return 2;
    }
  const long repetitions = std::atol(argv[5]);
  if (std::strcmp(argv[2], "double") == 0)
    measure<double>(*f, size, axes, repetitions, argc > 6);
  else
    measure<float>(*f, size, axes, repetitions, argc > 6);
  return 0;
  }
