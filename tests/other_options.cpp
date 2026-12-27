// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// other_options.cpp - compiled several times for uses_check, each time with other options of
// pocketfft and with -DFILE_NAME=<its name in other_options.h>.

#if defined(POCKETFFT_THREAD_MAP) || defined(POCKETFFT_GET_PLAN)
#  include <atomic>
#  include <functional>
#  include <memory>
#  include <thread>
#  include <vector>

namespace
  {

std::atomic<int> thread_maps, plans_made;

// Threads of the program. As in OpenMP the caller works, too, and may do several parts.
[[maybe_unused]] void program_threads(size_t parts, const std::function<void(size_t)> &part)
  {
  ++thread_maps;
  std::vector<std::thread> threads;
  for (size_t i = 2; i < parts; ++i)
    threads.emplace_back(part, i);
  part(1);
  part(0);
  for (std::thread &t : threads)
    t.join();
  }

template<typename Plan>
[[maybe_unused]] std::shared_ptr<Plan> program_plan(size_t length)
  {
  ++plans_made;
  return std::make_shared<Plan>(length);
  }

  }  // namespace
#endif

#include "pocketfft_hdronly.h"

#include "common.h"
#include "transform.h"

#include "other_options.h"

namespace
  {

std::vector<double> transform_here(const test::transform &t, const std::vector<double> &x)
  {
  return test::apply<double>(t, x);
  }

std::string engine_here() { return POCKETFFT_RVV_ABI_TEXT; }

  }  // namespace

#define TEXT_OF(name) #name
#define TEXT(name) TEXT_OF(name)
const test::other_file test::FILE_NAME = {TEXT(FILE_NAME), transform_here, engine_here};

#if defined(POCKETFFT_THREAD_MAP) && defined(POCKETFFT_GET_PLAN)
bool test::hooks_are_used_and_caller_is_free()
  {
  using namespace pocketfft::detail::threading;
  const int maps_before = thread_maps;
  bool thrown = false;
  try
    {
    thread_map(2, [] { throw 1; });
    }
  catch (int)
    {
    thrown = true;
    }
  const bool used = (plans_made > 0) && (maps_before > 0) && (thread_maps == maps_before + 1);
  return thrown && used && (thread_id() == 0) && (num_threads() == 1);
  }
#endif
