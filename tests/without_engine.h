// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// without_engine.h - transforms by a file of the program that was compiled without the engine.
// Include it after transform.h.

#ifndef POCKETFFT_RVV_TESTS_WITHOUT_ENGINE_H
#define POCKETFFT_RVV_TESTS_WITHOUT_ENGINE_H

namespace test
  {

// apply<double>() of that file
void apply_without_engine(
    const transform &t, const strides &in, const strides &out, const void *x, void *y);

  }  // namespace test

#endif
