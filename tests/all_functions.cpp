// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// all_functions.cpp - uses every public function and the plan classes for float, double and long
// double. It is only compiled (tests/run.py compilers), with HEADER one of the two forms of the
// library and HAS_ENGINE saying whether this compiler has to accept the engine. C++11.
#include HEADER

#if HAS_ENGINE && !defined(POCKETFFT_RVV)
#  error "the engine is missing"
#elif !HAS_ENGINE && defined(POCKETFFT_RVV)
#  error "the engine is not meant for this compiler"
#endif

using namespace pocketfft;

template<typename T>
void all_functions(const shape_t &shape, const stride_t &real, const stride_t &complex,
    const shape_t &axes, const T *x, T *y, const std::complex<T> *z, std::complex<T> *w, T factor,
    size_t threads)
  {
  c2c(shape, complex, complex, axes, true, z, w, factor, threads);
  r2c(shape, real, complex, axes, true, x, w, factor, threads);
  r2c(shape, real, complex, axes[0], true, x, w, factor, threads);
  c2r(shape, complex, real, axes, false, z, y, factor, threads);
  c2r(shape, complex, real, axes[0], false, z, y, factor, threads);
  dct(shape, real, real, axes, 2, x, y, factor, true, threads);
  dst(shape, real, real, axes, 2, x, y, factor, true, threads);
  r2r_fftpack(shape, real, real, axes, true, true, x, y, factor, threads);
  r2r_separable_hartley(shape, real, real, axes, x, y, factor, threads);
  r2r_genuine_hartley(shape, real, real, axes, x, y, factor, threads);
  r2r_separable_fht(shape, real, real, axes, x, y, factor, threads);
  r2r_genuine_fht(shape, real, real, axes, x, y, factor, threads);
  }

template<typename T>
void plans(size_t n, T *real, detail::cmplx<T> *complex, T factor)
  {
  detail::get_plan<detail::pocketfft_c<T>>(n)->exec(complex, factor, true);
  detail::get_plan<detail::pocketfft_r<T>>(n)->exec(real, factor, true);
  }

#define INSTANTIATE(T)                                                                         \
  template void all_functions<T>(const shape_t &, const stride_t &, const stride_t &,          \
      const shape_t &, const T *, T *, const std::complex<T> *, std::complex<T> *, T, size_t); \
  template void plans<T>(size_t, T *, detail::cmplx<T> *, T);
INSTANTIATE(float)
INSTANTIATE(double)
INSTANTIATE(long double)
