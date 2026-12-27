// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// other_options.h - files of one program that were compiled with other options of pocketfft.
// other_options.cpp is compiled once for each of them. Include this after transform.h.

#ifndef POCKETFFT_RVV_TESTS_OTHER_OPTIONS_H
#define POCKETFFT_RVV_TESTS_OTHER_OPTIONS_H

namespace test
  {

struct other_file
  {
  const char *options;
  std::vector<double> (*apply)(const transform &, const std::vector<double> &);
  std::string (*name_of_engine)();
  };

extern const other_file one_thread, memalign, pthreads, no_exceptions, plan_cache, small_plan_cache,
    own_plans, own_threads_and_plans;

// In the last of these files, whether the program's functions for threads and plans were called;
// and whether the caller of such a function is an ordinary thread afterwards, even if a part threw
// an exception. If it still took itself for one of several, its next transform would leave out the
// lines of the others.
bool hooks_are_used_and_caller_is_free();

// The name of the namespace with the engine, as text
#ifdef POCKETFFT_RVV
#  define POCKETFFT_RVV_TEXT_OF(name) #name
#  define POCKETFFT_RVV_TEXT(name) POCKETFFT_RVV_TEXT_OF(name)
#  define POCKETFFT_RVV_ABI_TEXT POCKETFFT_RVV_TEXT(POCKETFFT_RVV_ABI)
#else
#  define POCKETFFT_RVV_ABI_TEXT ""
#endif

  }  // namespace test

#endif
