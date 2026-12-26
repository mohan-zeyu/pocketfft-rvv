// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// module.cpp - what an extension module like NumPy's needs of pocketfft: complex and real
// transforms of arrays, and plans of single lines, for float, double and long double.
// bench/code_size.py compiles it to see how large that gets and how long it takes.
#include "pocketfft_hdronly.h"

using namespace pocketfft;

template<typename T>
void transforms(const shape_t &shape, const stride_t &strides, const shape_t &axes,
    std::complex<T> *complex, T *real)
  {
  const T factor = 1;
  c2c(shape, strides, strides, axes, true, complex, complex, factor);
  r2c(shape, strides, strides, size_t(0), true, real, complex, factor);
  c2r(shape, strides, strides, size_t(0), true, complex, real, factor);
  const auto complex_plan = detail::get_plan<detail::pocketfft_c<T>>(shape[0]);
  complex_plan->exec(reinterpret_cast<detail::cmplx<T> *>(complex), factor, true);
  detail::get_plan<detail::pocketfft_r<T>>(shape[0])->exec(real, factor, true);
  }

template void transforms(
    const shape_t &, const stride_t &, const shape_t &, std::complex<float> *, float *);
template void transforms(
    const shape_t &, const stride_t &, const shape_t &, std::complex<double> *, double *);
template void transforms(
    const shape_t &, const stride_t &, const shape_t &, std::complex<long double> *, long double *);
