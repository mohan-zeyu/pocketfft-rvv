// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// lifetime_check.cpp - what happens around the transforms: memory that runs out at any point, plans
// that are moved, two threads that make a part of a plan at once, transforms in destructors at the
// end of a thread or of the program, and files with and without the engine in one program. It is
// linked with guard_malloc.cpp, so that any use of freed memory ends it.
#include "pocketfft_hdronly.h"

#include "common.h"
#include "engine.h"
#include "transform.h"

#include "guard_malloc.h"
#include "without_engine.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

namespace
  {

using namespace test;

results found;

transform make(kind what, const shape &size, const shape &axes, size_t threads = 1)
  {
  transform t;
  t.what = what;
  t.size = size;
  t.axes = axes;
  t.forward = what != kind::c2r;
  t.threads = threads;
  return t;
  }

transform make_dct(int type, const shape &size, const shape &axes)
  {
  transform t = make(kind::dct, size, axes);
  t.type = type;
  return t;
  }

// A transform with its arrays, so that repeating it allocates nothing but what the library needs
struct job
  {
  transform t;
  strides in, out;
  std::vector<double> x, y;

  explicit job(const transform &what)
      : t(what),
        in(contiguous(t.input_shape(), t.input_numbers() * sizeof(double))),
        out(contiguous(t.output_shape(), t.output_numbers() * sizeof(double))),
        x(random_numbers(1).numbers<double>(product(t.input_shape()) * t.input_numbers())),
        y(product(t.output_shape()) * t.output_numbers())
    {
    }

  const std::vector<double> &run()
    {
    apply<double>(t, in, out, x.data(), y.data());
    return y;
    }

  std::vector<double> run_without_engine() const
    {
    std::vector<double> result(y.size());
    apply_without_engine(t, in, out, x.data(), result.data());
    return result;
    }
  };

double difference(const std::vector<double> &a, const std::vector<double> &b)
  {
  return relative_rms_error(a.data(), b.data(), a.size());
  }

const double limit = 1e-14;

// ---- memory runs out ----

// Lets the k-th allocation of a transform fail, for every k, alone or with all that follow. There
// has to be an exception, and afterwards the same transform has to give the same bits.
void check_failing_allocations(job &j, bool and_later)
  {
  const std::vector<double> want = j.run();
  // The pool of threads of pocketfft itself does not survive a failure, so with several threads
  // only the larger blocks, which are scratch memory, are not granted.
  const size_t min_bytes = j.t.threads > 1 ? 1024 : 0;
  bool failed = true;
  for (long k = 1; failed; ++k)
    {
    bool thrown = false;
    guard_malloc::fail_allocation(k, and_later, min_bytes);
    try
      {
      j.run();
      }
    catch (const std::bad_alloc &)
      {
      thrown = true;
      }
    failed = guard_malloc::stop_failing();
    const std::string what = j.t.description() + ", no memory for allocation " + std::to_string(k);
    found.check(thrown == failed, what + ": no exception");
    found.check(j.run() == want, what + ": another result afterwards");
    }
  }

// A thread keeps its scratch memory for the next transform, and that of a longer line needs more.
// If there is none, the old memory is gone, and no later transform may use it or free it again.
void check_kept_memory_that_cannot_grow()
  {
  job shorter(make(kind::c2c, {500}, {0})), longer(make(kind::c2c, {5000}, {0}));
  const std::vector<double> want_shorter = shorter.run(), want_longer = longer.run();
  bool failed = true;
  for (long k = 1; failed; ++k)
    std::thread(
        [&]
        {
          shorter.run();  // the first transform of this thread
          bool thrown = false;
          guard_malloc::fail_allocation(k, false, 0);
          try
            {
            longer.run();
            }
          catch (const std::bad_alloc &)
            {
            thrown = true;
            }
          failed = guard_malloc::stop_failing();
          const std::string what = "a longer line, no memory for allocation " + std::to_string(k);
          found.check(thrown == failed, what + ": no exception");
          found.check(shorter.run() == want_shorter, what + ": another result of the shorter one");
          found.check(longer.run() == want_longer, what + ": another result afterwards");
        })
        .join();
  }

void check_transform(const transform &t)
  {
  job j(t);
  found.check_error<double>(difference(j.run(), j.run_without_engine()), limit,
      "the engine and the file without it: " + t.description());
  check_failing_allocations(j, false);
  check_failing_allocations(j, true);
  }

void check_transforms()
  {
  for (const size_t n : sizes{12, 61, 1009, 8192})
    check_transform(make(kind::c2c, {n}, {0}));
  for (const size_t n : sizes{40, 45, 61, 1009})
    check_transform(make(kind::r2c, {n}, {0}));
  for (const size_t n : sizes{40, 1009})
    check_transform(make(kind::c2r, {n}, {0}));
  check_transform(make(kind::c2c, {20, 24}, {0, 1}));
  check_transform(make(kind::c2c, {9, 6, 35}, {1, 2, 0}));
  check_transform(make(kind::r2c, {20, 34}, {0, 1}));
  check_transform(make(kind::c2r, {45, 12}, {1, 0}));
  check_transform(make(kind::hartley, {12, 30}, {0, 1}));
  check_transform(make_dct(1, {9, 17}, {0, 1}));
  check_transform(make_dct(2, {100}, {0}));
  check_transform(make_dct(3, {12, 20}, {0, 1}));
  check_transform(make_dct(4, {16, 9}, {0, 1}));
  check_transform(make_dct(4, {1, 64}, {1}));
  check_transform(make(kind::c2c, {64, 512}, {0, 1}, 3));
  check_transform(make(kind::r2c, {512, 100}, {0, 1}, 3));
  }

// ---- plans are moved ----

// Plans by value, as in containers: after some moves, those for n+1 points
void check_moved_plans(size_t n)
  {
  using namespace pocketfft::detail;
  std::vector<pocketfft_c<double>> complex_plans;
  std::vector<pocketfft_r<double>> real_plans;
  for (size_t length = n - 1; length <= n + 1; ++length)
    {
    complex_plans.emplace_back(length);
    real_plans.emplace_back(length);
    }
  complex_plans[0] = std::move(complex_plans[2]);
  real_plans[0] = std::move(real_plans[2]);
  complex_plans.pop_back();
  real_plans.pop_back();

  const job complex_line(make(kind::c2c, {n + 1}, {0})), real_line(make(kind::r2c, {n + 1}, {0}));
  std::vector<double> z = complex_line.x, r = real_line.x;
  complex_plans[0].exec(reinterpret_cast<cmplx<double> *>(z.data()), 1., true);
  real_plans[0].exec(r.data(), 1., true);
  const std::string what = " plan of " + std::to_string(n + 1) + " points after a move";
  found.check_error<double>(
      difference(z, complex_line.run_without_engine()), limit, "complex" + what);
  std::vector<double> want = real_line.run_without_engine();
  want.erase(want.begin() + 1);  // the imaginary part of X[0], which the plan leaves out,
  want.resize(r.size());         // and that of X[n/2]
  found.check_error<double>(difference(r, want), limit, "real" + what);
  }

// ---- two threads make a part of a plan at once ----

std::atomic<int> parts(0);  // that exist
struct counted_part
  {
  counted_part() { ++parts; }
  ~counted_part() { --parts; }
  counted_part(const counted_part &) = delete;
  counted_part &operator=(const counted_part &) = delete;
  };

// Neither thread is ready with its part when the other one looks. Both have to get the same one,
// and the one that nobody gets has to go.
void check_part_that_two_threads_make()
  {
    {
    const pocketfft::detail::rvv::made_on_first_use<counted_part> part;
    std::atomic<int> making(0);
    const auto make = [&]
    {
      ++making;
      while (making < 2)
        std::this_thread::yield();
      return new counted_part;
    };
    const counted_part *others = nullptr;
    std::thread other([&] { others = &part.get(make); });
    const counted_part *const mine = &part.get(make);
    other.join();
    found.check(
        mine == others, "two threads that make a part of a plan at once get different ones");
    found.check(mine == part.if_made(), "a part of a plan is not the one that two threads made");
    found.check(parts == 1, "two threads made a part, and " + std::to_string(parts) + " are left");
    }
  found.check(parts == 0, std::to_string(parts) + " parts are left after the end of their plan");
  }

// ---- the end of a thread and of the program ----

// Transforms in its destructor, before or after the memory is gone that the thread keeps for its
// next transform. A failure ends the program at once, because main() may have ended already.
struct late_transform
  {
  const char *end_of;
  ~late_transform()
    {
    job j(make(kind::c2c, {1000}, {0}));
    if (difference(j.run(), j.run_without_engine()) <= limit) return;
    std::printf("FAILED a transform at the end of the %s\n", end_of);
    std::fflush(stdout);
    std::_Exit(1);
    }
  };
const late_transform at_exit{"program"};

void transform_something() { job(make(kind::c2c, {20, 24}, {0, 1})).run(); }

void check_ends_of_threads()
  {
  std::thread(
      []
      {
        const thread_local late_transform made_before_the_memory{"thread"};
        static_cast<void>(&made_before_the_memory);
        transform_something();
      })
      .join();
  std::thread(
      []
      {
        transform_something();
        const thread_local late_transform made_after_the_memory{"thread"};
        static_cast<void>(&made_after_the_memory);
      })
      .join();
  // late_transform ends the program if its result is wrong
  found.check(true, "transforms at the end of a thread");
  }

  }  // namespace

int main()
  {
  check_transforms();
  check_kept_memory_that_cannot_grow();
  for (const size_t n : sizes{2, 3, 13, 46, 62, 101, 1010, 8193})
    check_moved_plans(n);
  check_part_that_two_threads_make();
  check_ends_of_threads();
  return found.summary(code_in_use());
  }
