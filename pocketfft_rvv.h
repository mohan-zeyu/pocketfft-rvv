// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// pocketfft_rvv.h - an engine for pocketfft in RISC-V Vector (RVV 1.0) intrinsics
//
// pocketfft_hdronly.h includes this file inside of its namespace detail; programs include only that
// one. The same code runs with vectors of any length from 128 bits on: every loop asks vsetvl how
// many elements it may process.
//
// There are two ways to compile it, and pocketfft_rvv/config.h chooses:
//  - The file is compiled with V (-march=rv64gcv, or a profile that contains it). Needs GCC 14 or
//    clang 17. Such a program needs a CPU with V in any case.
//  - The file is compiled without V (-march=rv64gc, what most Linux distributions use). The
//    functions in this namespace then carry target("arch=+v"), and pocketfft_hdronly.h enters them
//    only if enabled() finds V at run time. So one program runs on CPUs with and without V. Needs
//    Linux, a 64-bit CPU with double precision, and GCC 14 or clang 19.
// With GCC 14, files that include this must not be compiled with -flto: the compiler then fails.
//
// POCKETFFT_NO_RVV leaves the engine out, and so does pocketfft's own POCKETFFT_NO_VECTORS.
//
// Words with a special meaning here (docs/design.md explains the algorithms):
//   line         the numbers of one one-dimensional transform
//   pass         one step of a mixed-radix transform. As everywhere in pocketfft, ip is its radix,
//                l1 the product of the radices before it, and ido = n/(l1*ip)
//   leg          one of the ip inputs or outputs of a butterfly
//   lane         one element of a vector register
//   lock step    transforming several lines together, each of them in a lane of its own
//   row          element number k of all lines that are transformed in lock step
//   split        real and imaginary parts in separate arrays; the opposite is interleaved
//   packed       the format of rows in scratch memory: a vector of real parts, a vector of
//                imaginary parts, the next vector of real parts, and so on

#ifndef POCKETFFT_RVV
#  error "include pocketfft_hdronly.h, not this file"
#endif

namespace rvv
  {
#include "pocketfft_rvv/cpu.h"
#include "pocketfft_rvv/vectors.h"
#include "pocketfft_rvv/tuning.h"
#include "pocketfft_rvv/constants.h"
#include "pocketfft_rvv/access.h"
#include "pocketfft_rvv/butterflies.h"
#include "pocketfft_rvv/memory.h"
#include "pocketfft_rvv/roots.h"
#include "pocketfft_rvv/passes.h"
#include "pocketfft_rvv/rows.h"
#include "pocketfft_rvv/radices.h"
#include "pocketfft_rvv/complex_passes.h"
#include "pocketfft_rvv/stockham.h"
#include "pocketfft_rvv/complex_lock_step.h"
#include "pocketfft_rvv/four_step.h"
#include "pocketfft_rvv/complex_plan.h"
#include "pocketfft_rvv/bluestein.h"
#include "pocketfft_rvv/prime.h"
#include "pocketfft_rvv/complex_line.h"
#include "pocketfft_rvv/made_on_first_use.h"
#include "pocketfft_rvv/complex_transform.h"
#include "pocketfft_rvv/array_rows.h"
#include "pocketfft_rvv/real_line.h"
#include "pocketfft_rvv/real_even.h"
#include "pocketfft_rvv/real_passes.h"
#include "pocketfft_rvv/real_odd.h"
#include "pocketfft_rvv/real_transform.h"
  }  // namespace rvv

// declared here, defined later in pocketfft_hdronly.h
template<typename T>
class cndarr;
template<typename T>
class ndarr;
template<typename T0>
class pocketfft_c;
template<typename T0>
class pocketfft_r;
template<typename T0>
class T_dct1;
template<typename T0>
class T_dst1;
template<typename T0>
class T_dcst23;
template<typename T0>
class T_dcst4;
struct ExecC2C;
struct ExecDcst;
struct ExecHartley;
struct ExecFHT;
struct ExecR2R;

namespace rvv
  {
#include "pocketfft_rvv/array_lines.h"
#include "pocketfft_rvv/arrays.h"
#include "pocketfft_rvv/nd_complex.h"
#include "pocketfft_rvv/nd_real.h"
#include "pocketfft_rvv/nd_cosine.h"
#include "pocketfft_rvv/entry.h"
  }  // namespace rvv

// These were for the files above only. POCKETFFT_RVV, the version, and POCKETFFT_RVV_ABI with its
// parts stay defined, so that a program can ask for them.
#undef POCKETFFT_RVV_DISPATCH
#undef POCKETFFT_RVV_TARGET
#undef POCKETFFT_RVV_INLINE
