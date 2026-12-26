// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// reference.cpp - upstream's scalar code in double precision, under a name of its own: what
// nd_check and long_check compare the engine with. It is linked into both of them.
#define POCKETFFT_NAMESPACE pocketfft_reference
#define POCKETFFT_NO_VECTORS
#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"

#include "common.h"
#include "transform.h"

std::vector<double> test::reference(const transform &t, const std::vector<double> &x)
  {
  return apply<double>(t, x);
  }
