// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: decides whether and how the engine is compiled, and gives it a name.
//
// pocketfft_hdronly.h includes this file before it opens its namespaces, because of the system
// headers. There is no include guard: pocketfft_rvv.h undefines most of these macros at its end,
// and a program may include the library again under another POCKETFFT_NAMESPACE.
//
// What it defines if the engine can be compiled, and nothing otherwise:
//   POCKETFFT_RVV            1
//   POCKETFFT_RVV_ABI        the name of the inline namespace around pocketfft::detail
//   POCKETFFT_RVV_DISPATCH   1 if this file is compiled without V: the engine is chosen at run time
//   POCKETFFT_RVV_TARGET     before every function that contains vector instructions
//   POCKETFFT_RVV_INLINE     before every small function that vector code calls
//
// Functions for one row or one block of rows have the word `inline` as well. It is a hint for GCC,
// which then folds larger functions into their callers at -O3. With few lines, a call takes a part
// of the time that counts.

#undef POCKETFFT_RVV
#undef POCKETFFT_RVV_ABI
#undef POCKETFFT_RVV_MODE
#undef POCKETFFT_RVV_NAME_THREADS
#undef POCKETFFT_RVV_NAME_PLANS
#undef POCKETFFT_RVV_NAME_CACHE
#undef POCKETFFT_RVV_NAME_CACHE_OF
#undef POCKETFFT_RVV_NAME_MEMORY
#undef POCKETFFT_RVV_NAME_ERRORS

// The version of the engine, also for programs. It is part of POCKETFFT_RVV_ABI, so that libraries
// with different versions can live in one process: raise it with every change of the engine
// (scripts/make_single_header.py checks this).
#define POCKETFFT_RVV_VERSION_MAJOR 2
#define POCKETFFT_RVV_VERSION_MINOR 0
#define POCKETFFT_RVV_VERSION_PATCH 0

#if defined(__riscv) && !defined(POCKETFFT_NO_RVV) && !defined(POCKETFFT_NO_VECTORS)
#  if defined(__riscv_vector)
// The whole file is compiled with V. Zve32x and the like, the subsets of V for embedded cores,
// define __riscv_vector as well; they are not enough. clang 17 announces version 0.12 of the
// intrinsics, too, but lacks those that make a pair of vectors.
#    if defined(__riscv_v_intrinsic) && (__riscv_v_intrinsic >= 12000) && \
        defined(__riscv_v_elen_fp) && (__riscv_v_elen_fp >= 64) &&        \
        (!defined(__clang__) || (__clang_major__ >= 18))
#      define POCKETFFT_RVV 1
#      define POCKETFFT_RVV_MODE _static
#      define POCKETFFT_RVV_TARGET
#    endif
#  elif defined(__linux__) && (__riscv_xlen == 64) && defined(__riscv_flen) && (__riscv_flen >= 64)
// Compiled without V. These compilers accept vector intrinsics in functions with a target
// attribute.
#    if (defined(__clang__) && (__clang_major__ >= 19)) || \
        (!defined(__clang__) && defined(__GNUC__) && (__GNUC__ >= 14))
#      define POCKETFFT_RVV 1
#      define POCKETFFT_RVV_DISPATCH 1
#      define POCKETFFT_RVV_MODE _dispatch
#      define POCKETFFT_RVV_TARGET __attribute__((target("arch=+v")))
#    endif
#  endif
#endif

#ifdef POCKETFFT_RVV

// GCC leaves functions with vector arguments out of line, because its estimate of their size is far
// too high. And it never inlines a function without V into one with V: std::min() would be a call
// in every iteration of a loop, with vector registers saved around it.
#  define POCKETFFT_RVV_INLINE inline __attribute__((always_inline)) POCKETFFT_RVV_TARGET

// The files of a program may be compiled with different options, but functions of the same name are
// linked only once. So every option that changes a plan or a shared function is part of the name.
#  if defined(POCKETFFT_NO_MULTITHREADING)
#    define POCKETFFT_RVV_NAME_THREADS _1thread
#  elif defined(POCKETFFT_THREAD_MAP)
#    define POCKETFFT_RVV_NAME_THREADS _own_threads
#  elif defined(POCKETFFT_PTHREADS)
#    define POCKETFFT_RVV_NAME_THREADS _pthreads
#  else
#    define POCKETFFT_RVV_NAME_THREADS
#  endif
#  if defined(POCKETFFT_GET_PLAN)
#    define POCKETFFT_RVV_NAME_PLANS _own_plans
#  elif defined(POCKETFFT_CACHE_SIZE) && (POCKETFFT_CACHE_SIZE != 0)
#    define POCKETFFT_RVV_NAME_CACHE_OF(size) _cache##size
#    define POCKETFFT_RVV_NAME_CACHE(size) POCKETFFT_RVV_NAME_CACHE_OF(size)
#    define POCKETFFT_RVV_NAME_PLANS POCKETFFT_RVV_NAME_CACHE(POCKETFFT_CACHE_SIZE)
#  else
#    define POCKETFFT_RVV_NAME_PLANS
#  endif
#  if defined(POCKETFFT_USE_POSIX_MEMALIGN)
#    define POCKETFFT_RVV_NAME_MEMORY _memalign
#  else
#    define POCKETFFT_RVV_NAME_MEMORY
#  endif
#  if defined(POCKETFFT_NO_EXCEPTIONS)
#    define POCKETFFT_RVV_NAME_ERRORS _abort
#  else
#    define POCKETFFT_RVV_NAME_ERRORS
#  endif
#  define POCKETFFT_RVV_JOIN(major, minor, patch, mode, threads, plans, memory, errors) \
    rvv_##major##_##minor##_##patch##mode##threads##plans##memory##errors
#  define POCKETFFT_RVV_NAME(...) POCKETFFT_RVV_JOIN(__VA_ARGS__)
#  define POCKETFFT_RVV_ABI                                                          \
    POCKETFFT_RVV_NAME(POCKETFFT_RVV_VERSION_MAJOR, POCKETFFT_RVV_VERSION_MINOR,     \
        POCKETFFT_RVV_VERSION_PATCH, POCKETFFT_RVV_MODE, POCKETFFT_RVV_NAME_THREADS, \
        POCKETFFT_RVV_NAME_PLANS, POCKETFFT_RVV_NAME_MEMORY, POCKETFFT_RVV_NAME_ERRORS)

#  include <riscv_vector.h>
#  include <atomic>
#  include <cmath>
#  include <cstddef>
#  include <cstdint>
#  include <cstdlib>
#  include <cstring>
#  include <initializer_list>
#  include <limits>
#  include <type_traits>
#  if defined(__linux__)
#    include <sys/auxv.h>
#  endif

#endif  // POCKETFFT_RVV
