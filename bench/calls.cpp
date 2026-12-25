// calls.cpp - pocketfft called the way its users call it, one kind of call per run, repeated.
//
//   calls <case> <float|double> <shape> <axes> <repetitions> [time]        shape, axes:
//   comma-separated, e.g. 64,1024 1
//
//   numpy-fft numpy-ifft numpy-rfft numpy-irfft   one axis: the loops of
//   numpy/fft/_pocketfft_umath.cpp (NumPy 2.5), which numpy.fft
//                                                 calls once per call and axis: a plan per call,
//                                                 then line by line, or all lines at once if there
//                                                 are at least VLEN<T>::val of them. shape is that
//                                                 of the real or full complex array. The inner loop
//                                                 runs over the last other axis, as in a ufunc.
//   torch-c2c torch-r2c torch-c2r                 the public functions with the whole shape:
//   aten/src/ATen/native/mkl/SpectralOps.cpp torch-istft                                   the
//   inverse transform inside torch.istft: frames are the fast axis of the spectrum dct2 dct3 dct4
//   dst2 ...                       scipy.fft up to version 1.17 with norm="ortho" fftpack
//   scipy.fftpack.rfft: spectra in the order of FFTPACK plan-c2c plan-r2c plan-c2r one line in
//   place with a plan built once (the kernel alone)
//
// Compile with -DPOCKETFFT_CACHE_SIZE=16 for SciPy; NumPy and PyTorch build a plan in every call.
// Prints a hash of the result and, with "time", the nanoseconds per repetition (for real machines:
// bench/board.py).
#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
using namespace pocketfft;

static uint64_t seed = 88172645463325252ull;
static double rnd()
  {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return double(seed >> 11) / 9007199254740992.0 - 0.5;
  }
template<typename T>
static std::vector<T> random_numbers(size_t n)
  {
  std::vector<T> v(n);
  for (auto &x : v)
    x = T(rnd());
  return v;
  }
template<typename T>
static void print_hash(const std::vector<T> &v)
  {
  double s = 0;
  for (size_t i = 0; i < v.size(); ++i)
    s += double(v[i]) * double(1 + i % 7);
  uint64_t u;
  std::memcpy(&u, &s, 8);
  printf("%016lx\n", (unsigned long)u);
  }
static stride_t contiguous(const shape_t &s, size_t el)
  {
  stride_t r(s.size());
  ptrdiff_t q = ptrdiff_t(el);
  for (size_t i = s.size(); i-- > 0;)
    {
    r[i] = q;
    q *= ptrdiff_t(s[i]);
    }
  return r;
  }
static size_t product(const shape_t &s)
  {
  size_t p = 1;
  for (auto v : s)
    p *= v;
  return p;
  }
static double now()
  {
  return std::chrono::duration<double, std::nano>(
      std::chrono::steady_clock::now().time_since_epoch())
      .count();
  }
static bool timed;
static void print_time(double begin, long reps)
  {
  if (timed) printf("%.1f ns\n", (now() - begin) / double(reps));
  }

// ---- the loops of numpy/fft/_pocketfft_umath.cpp (Copyright (c) NumPy Developers, BSD-3-Clause),
// without the ufunc plumbing -------------
typedef ptrdiff_t npy_intp;
template<typename T>
static inline void copy_input(char *in, npy_intp step_in, size_t nin, T buff[], size_t n)
  {
  size_t ncopy = nin <= n ? nin : n, i;
  char *ip = in;
  for (i = 0; i < ncopy; i++, ip += step_in)
    buff[i] = *(T *)ip;
  for (; i < n; i++)
    buff[i] = 0;
  }
template<typename T>
static inline void copy_output(T buff[], char *out, npy_intp step_out, size_t n)
  {
  char *op = out;
  for (size_t i = 0; i < n; i++, op += step_out)
    *(T *)op = buff[i];
  }
struct loop
  {
  char *ip, *op;
  size_t n_outer;
  npy_intp si, so, step_in, step_out;
  };
template<typename T>
static bool batch(const loop &l)
  {
  constexpr auto vlen = detail::VLEN<T>::val;
  return (vlen > 1) && (l.n_outer >= vlen);
  }
template<typename T>
__attribute__((noinline)) static void fft_loop(loop l, size_t n, bool direction, T fct)
  {
#ifndef POCKETFFT_NO_VECTORS
  if (batch<T>(l))
    {
    c2c({l.n_outer, n}, {l.si, l.step_in}, {l.so, l.step_out}, {1}, direction,
        (std::complex<T> *)l.ip, (std::complex<T> *)l.op, fct);
    return;
    }
#endif
  auto plan = detail::get_plan<detail::pocketfft_c<T>>(n);
  auto buffered = (l.step_out != sizeof(std::complex<T>));
  detail::arr<std::complex<T>> buff(buffered ? n : 0);
  for (size_t i = 0; i < l.n_outer; i++, l.ip += l.si, l.op += l.so)
    {
    std::complex<T> *op_or_buff = buffered ? buff.data() : (std::complex<T> *)l.op;
    if (l.ip != (char *)op_or_buff) copy_input(l.ip, l.step_in, n, op_or_buff, n);
    plan->exec((detail::cmplx<T> *)op_or_buff, fct, direction);
    if (buffered) copy_output(op_or_buff, l.op, l.step_out, n);
    }
  }
template<typename T>
__attribute__((noinline)) static void rfft_loop(loop l, size_t npts, T fct)
  {
  const size_t nout = npts / 2 + 1;
#ifndef POCKETFFT_NO_VECTORS
  if (batch<T>(l))
    {
    r2c({l.n_outer, npts}, {l.si, l.step_in}, {l.so, l.step_out}, 1, FORWARD, (T *)l.ip,
        (std::complex<T> *)l.op, fct);
    return;
    }
#endif
  auto plan = detail::get_plan<detail::pocketfft_r<T>>(npts);
  auto buffered = (l.step_out != sizeof(std::complex<T>));
  detail::arr<std::complex<T>> buff(buffered ? nout : 0);
  for (size_t i = 0; i < l.n_outer; i++, l.ip += l.si, l.op += l.so)
    {
    std::complex<T> *op_or_buff = buffered ? buff.data() : (std::complex<T> *)l.op;
    copy_input(l.ip, l.step_in, npts, &((T *)op_or_buff)[1], nout * 2 - 1);
    plan->exec(&((T *)op_or_buff)[1], fct, FORWARD);
    op_or_buff[0] = op_or_buff[0].imag();
    if (buffered) copy_output(op_or_buff, l.op, l.step_out, nout);
    }
  }
template<typename T>
__attribute__((noinline)) static void irfft_loop(loop l, size_t npts, T fct)
  {
  const size_t nin = npts / 2 + 1;
#ifndef POCKETFFT_NO_VECTORS
  if (batch<T>(l))
    {
    c2r({l.n_outer, npts}, {l.si, l.step_in}, {l.so, l.step_out}, 1, BACKWARD,
        (std::complex<T> *)l.ip, (T *)l.op, fct);
    return;
    }
#endif
  auto plan = detail::get_plan<detail::pocketfft_r<T>>(npts);
  auto buffered = (l.step_out != sizeof(T));
  detail::arr<T> buff(buffered ? npts : 0);
  for (size_t i = 0; i < l.n_outer; i++, l.ip += l.si, l.op += l.so)
    {
    T *op_or_buff = buffered ? buff.data() : (T *)l.op;
    op_or_buff[0] = ((T *)l.ip)[0];
    if (npts > 1)
      {
      copy_input(
          l.ip + l.step_in, l.step_in, nin - 1, (std::complex<T> *)&op_or_buff[1], (npts - 1) / 2);
      if (npts % 2 == 0) op_or_buff[npts - 1] = ((T *)(l.ip + ptrdiff_t(npts / 2) * l.step_in))[0];
      }
    plan->exec(op_or_buff, fct, BACKWARD);
    if (buffered) copy_output(op_or_buff, l.op, l.step_out, npts);
    }
  }
// as the ufunc machinery: one inner loop over the last axis that is not transformed, for every
// index of the others
template<typename F>
static void outer_loops(const shape_t &shape, size_t axis, const stride_t &si, const stride_t &so,
    char *in, char *out, const F &f)
  {
  shape_t rest;
  stride_t ri, ro;
  for (size_t i = 0; i < shape.size(); ++i)
    if (i != axis)
      {
      rest.push_back(shape[i]);
      ri.push_back(si[i]);
      ro.push_back(so[i]);
      }
  if (rest.empty())
    {
    rest.push_back(1);
    ri.push_back(0);
    ro.push_back(0);
    }
  const size_t inner = rest.back();
  const ptrdiff_t ii = ri.back(), io = ro.back();
  rest.pop_back();
  for (size_t k = 0; k < product(rest); ++k)
    {
    size_t r = k;
    ptrdiff_t oi = 0, oo = 0;
    for (size_t i = rest.size(); i-- > 0;)
      {
      oi += ptrdiff_t(r % rest[i]) * ri[i];
      oo += ptrdiff_t(r % rest[i]) * ro[i];
      r /= rest[i];
      }
    f(loop{in + oi, out + oo, inner, ii, io, si[axis], so[axis]});
    }
  }

template<typename T>
static int run(const std::string &c, const shape_t &shape, const shape_t &axes, long reps)
  {
  using C = std::complex<T>;
  shape_t half(shape);
  half[axes.back()] = shape[axes.back()] / 2 + 1;
  const bool torch = c.compare(0, 6, "torch-") == 0, numpy = c.compare(0, 6, "numpy-") == 0,
             plan = c.compare(0, 5, "plan-") == 0;
  const std::string op = c.substr(c.find('-') + 1);
  const bool from_half = op == "c2r" || op == "irfft" || op == "istft",
             to_half = op == "r2c" || op == "rfft", fftpack = c == "fftpack",
             real = c[0] == 'd' || fftpack, full = !from_half && !to_half && !real;
  const bool forward = !(from_half || op == "ifft");
  T fct = T(1);
  if (!forward)
    for (auto a : axes)
      fct /= T(shape[a]);
  if (real && !fftpack)
    for (auto a : axes)
      fct /= std::sqrt(T(2 * shape[a]));
  std::vector<T> x(random_numbers<T>(from_half ? 2 * product(half)
          : full                               ? 2 * product(shape)
                                               : product(shape)));
  std::vector<T> y(to_half ? 2 * product(half) : full ? 2 * product(shape) : product(shape));
  stride_t si(contiguous(from_half ? half : shape, (from_half || full) ? sizeof(C) : sizeof(T))),
      so(contiguous(to_half ? half : shape, (to_half || full) ? sizeof(C) : sizeof(T)));
  if (op == "istft") si = {ptrdiff_t(sizeof(C)), ptrdiff_t(shape[0] * sizeof(C))};
  if (plan)
    {
    const size_t n = shape[0];
    std::vector<T> z(x.begin(), x.begin() + ptrdiff_t(full ? 2 * n : n));
    const T scale =
        T(1) / std::sqrt(T(n));  // keeps the numbers in range when the result is the next input
    double begin;
    if (full)
      {
      detail::pocketfft_c<T> p(n);
      begin = now();
      for (long r = 0; r < reps; ++r)
        p.exec((detail::cmplx<T> *)z.data(), scale, true);
      }
    else
      {
      detail::pocketfft_r<T> p(n);
      begin = now();
      for (long r = 0; r < reps; ++r)
        p.exec(z.data(), scale, to_half);
      }
    print_time(begin, reps);
    print_hash(z);
    return 0;
    }
  const double begin = now();
  for (long r = 0; r < reps; ++r)
    {
    if (numpy)
      outer_loops(shape, axes[0], si, so, (char *)x.data(), (char *)y.data(),
          [&](const loop &l)
          {
            const size_t n = shape[axes[0]];
            if (full)
              fft_loop<T>(l, n, forward, fct);
            else if (to_half)
              rfft_loop<T>(l, n, fct);
            else
              irfft_loop<T>(l, n, fct);
          });
    else if (torch)
      {
      if (full)
        c2c(shape, si, so, axes, forward, (const C *)x.data(), (C *)y.data(), fct);
      else if (to_half)
        r2c(shape, si, so, axes, forward, x.data(), (C *)y.data(), fct);
      else
        c2r(shape, si, so, axes, forward, (const C *)x.data(), y.data(), fct);
      }
    else if (fftpack)
      r2r_fftpack(shape, si, so, axes, true, true, x.data(), y.data(), fct);
    else if (c.size() == 4 && c[1] == 'c')
      dct(shape, si, so, axes, c[3] - '0', x.data(), y.data(), fct, true);
    else if (c.size() == 4 && c[1] == 's')
      dst(shape, si, so, axes, c[3] - '0', x.data(), y.data(), fct, true);
    else
      return 2;
    }
  print_time(begin, reps);
  print_hash(y);
  return 0;
  }
static shape_t list(const char *s)
  {
  shape_t r;
  char *e;
  for (const char *p = s; *p; p = *e ? e + 1 : e)
    r.push_back(strtoul(p, &e, 10));
  return r;
  }
int main(int argc, char **argv)
  {
  if (argc < 6)
    {
    fprintf(stderr, "usage: %s case float|double shape axes repetitions [time]\n", argv[0]);
    return 2;
    }
  timed = argc > 6;
  const shape_t shape(list(argv[3])), axes(list(argv[4]));
  const long reps = atol(argv[5]);
  return !strcmp(argv[2], "double") ? run<double>(argv[1], shape, axes, reps)
                                    : run<float>(argv[1], shape, axes, reps);
  }
