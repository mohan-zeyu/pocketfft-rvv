// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// without_engine.cpp - a file of lifetime_check that is compiled without the engine
// (-DPOCKETFFT_NO_RVV), under the same names of functions and classes as the files with it.
#include "pocketfft_hdronly.h"

#include "common.h"
#include "transform.h"

#include "without_engine.h"

void test::apply_without_engine(
    const transform &t, const strides &in, const strides &out, const void *x, void *y)
  {
  apply<double>(t, in, out, x, y);
  }
