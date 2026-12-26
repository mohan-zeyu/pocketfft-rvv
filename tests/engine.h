// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// engine.h - which code the transforms of a file use. Include it after pocketfft_hdronly.h.

#ifndef POCKETFFT_RVV_TESTS_ENGINE_H
#define POCKETFFT_RVV_TESTS_ENGINE_H

#include <cstddef>

namespace test
  {

// These depend on the options of the file that includes them, so every file has its own.
namespace
  {

// Which code the transforms of this file use: "engine", or "scalar" if the engine is not compiled,
// the processor has no V, or POCKETFFT_DISABLE_RVV is set.
[[maybe_unused]] const char *code_in_use()
  {
#ifdef POCKETFFT_RVV
  return pocketfft::detail::rvv::enabled() ? "engine" : "scalar";
#else
  return "scalar";
#endif
  }

// How many numbers of type T a vector register holds; 1 with the scalar code
template<typename T>
[[maybe_unused]] std::size_t lanes()
  {
#ifdef POCKETFFT_RVV
  if (pocketfft::detail::rvv::enabled()) return pocketfft::detail::rvv::lanes_per_register<T>();
#endif
  return 1;
  }

// The shortest line of complex numbers that the engine transforms as a matrix if it is alone
template<typename T>
[[maybe_unused]] std::size_t shortest_long_line()
  {
#ifdef POCKETFFT_RVV
  return pocketfft::detail::rvv::tuning::long_line_bytes() / (2 * sizeof(T));
#else
  return 1024;
#endif
  }

  }  // namespace

  }  // namespace test

#endif
