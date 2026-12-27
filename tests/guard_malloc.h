// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// guard_malloc.h - lets allocations of a program fail that is linked with guard_malloc.cpp.

#ifndef POCKETFFT_RVV_TESTS_GUARD_MALLOC_H
#define POCKETFFT_RVV_TESTS_GUARD_MALLOC_H

#include <cstddef>

namespace guard_malloc
  {

// From now on, the k-th allocation (from 1) of at least min_bytes gets no memory, and if and_later
// is set, neither do those after it.
void fail_allocation(long k, bool and_later, std::size_t min_bytes);

// Ends this. Returns whether an allocation has failed.
bool stop_failing();

  }  // namespace guard_malloc

#endif
