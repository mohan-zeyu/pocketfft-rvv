// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: finds out at run time whether the engine can be used.

// Whether the CPU has the ratified version of V. The kernels of some boards report V for the draft
// 0.7.1, too. There, "ta, ma" are reserved bits, and vtype becomes negative (vill).
POCKETFFT_RVV_TARGET inline bool has_ratified_v()
  {
  long vtype;
  __asm__ volatile("vsetvli %0, zero, e8, m1, ta, ma\n\tcsrr %0, vtype"
                   : "=r"(vtype)
                   :
                   : "vl", "vtype");
  return vtype >= 0;
  }

// Whether the engine is to be used; found out once. pocketfft_hdronly.h asks this before it calls
// anything else in this namespace, so a program compiled without V is safe on a CPU without V.
// The environment variable POCKETFFT_DISABLE_RVV, with any value, selects the scalar code.
inline bool enabled()
  {
  static const bool yes = []()
  {
#if defined(__linux__)
    if (std::getenv("POCKETFFT_DISABLE_RVV")) return false;
    // V is bit 'V' - 'A' of AT_HWCAP. The kernel sets it if this process may use vectors.
    const unsigned long v_bit = 1UL << ('V' - 'A');
    return ((getauxval(AT_HWCAP) & v_bit) != 0) && has_ratified_v();
#else
    return true;  // compiled with V, see config.h: the program needs a CPU with V anyway
#endif
  }();
  return yes;
  }
