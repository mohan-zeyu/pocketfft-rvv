// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// aligned_access.h - counts the vector loads and stores at addresses that are no multiple of the
// size of a number. QEMU executes them; real processors may trap or take very long. The intrinsics
// that the engine uses become macros that look at the address first. Include this before
// pocketfft_hdronly.h. nd_check.cpp checks that no kind of access is forgotten here.

#ifndef POCKETFFT_RVV_TESTS_ALIGNED_ACCESS_H
#define POCKETFFT_RVV_TESTS_ALIGNED_ACCESS_H

#if defined(__riscv) && !defined(POCKETFFT_NO_RVV) && !defined(POCKETFFT_NO_VECTORS)

#  include <riscv_vector.h>
#  include <cstdint>

static unsigned long misaligned_accesses = 0;

// The address p, after a look at it and at the stride in bytes. This is no function, because GCC
// would not inline it into functions with a target attribute.
#  define POCKETFFT_RVV_SEEN(p, stride)                                       \
    __extension__({                                                           \
      const auto address = p;                                                 \
      const std::uintptr_t bits =                                             \
          reinterpret_cast<std::uintptr_t>(address) | std::uintptr_t(stride); \
      if (bits % sizeof(*address) != 0)                                       \
        __atomic_fetch_add(&misaligned_accesses, 1, __ATOMIC_RELAXED);        \
      address;                                                                \
    })

#  define __riscv_vle32_v_f32m1(p, vl) __riscv_vle32_v_f32m1(POCKETFFT_RVV_SEEN(p, 0), vl)
#  define __riscv_vle32_v_f32m2(p, vl) __riscv_vle32_v_f32m2(POCKETFFT_RVV_SEEN(p, 0), vl)
#  define __riscv_vle64_v_f64m1(p, vl) __riscv_vle64_v_f64m1(POCKETFFT_RVV_SEEN(p, 0), vl)
#  define __riscv_vle64_v_f64m2(p, vl) __riscv_vle64_v_f64m2(POCKETFFT_RVV_SEEN(p, 0), vl)
#  define __riscv_vlse32_v_f32m1(p, stride, vl) \
    __riscv_vlse32_v_f32m1(POCKETFFT_RVV_SEEN(p, stride), stride, vl)
#  define __riscv_vlse32_v_f32m2(p, stride, vl) \
    __riscv_vlse32_v_f32m2(POCKETFFT_RVV_SEEN(p, stride), stride, vl)
#  define __riscv_vlse64_v_f64m1(p, stride, vl) \
    __riscv_vlse64_v_f64m1(POCKETFFT_RVV_SEEN(p, stride), stride, vl)
#  define __riscv_vlse64_v_f64m2(p, stride, vl) \
    __riscv_vlse64_v_f64m2(POCKETFFT_RVV_SEEN(p, stride), stride, vl)
#  define __riscv_vlseg2e32_v_f32m1x2(p, vl) \
    __riscv_vlseg2e32_v_f32m1x2(POCKETFFT_RVV_SEEN(p, 0), vl)
#  define __riscv_vlseg2e32_v_f32m2x2(p, vl) \
    __riscv_vlseg2e32_v_f32m2x2(POCKETFFT_RVV_SEEN(p, 0), vl)
#  define __riscv_vlseg2e64_v_f64m1x2(p, vl) \
    __riscv_vlseg2e64_v_f64m1x2(POCKETFFT_RVV_SEEN(p, 0), vl)
#  define __riscv_vlseg2e64_v_f64m2x2(p, vl) \
    __riscv_vlseg2e64_v_f64m2x2(POCKETFFT_RVV_SEEN(p, 0), vl)

#  define __riscv_vse32_v_f32m1(p, v, vl) __riscv_vse32_v_f32m1(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vse32_v_f32m2(p, v, vl) __riscv_vse32_v_f32m2(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vse64_v_f64m1(p, v, vl) __riscv_vse64_v_f64m1(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vse64_v_f64m2(p, v, vl) __riscv_vse64_v_f64m2(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vsse32_v_f32m1(p, stride, v, vl) \
    __riscv_vsse32_v_f32m1(POCKETFFT_RVV_SEEN(p, stride), stride, v, vl)
#  define __riscv_vsse32_v_f32m2(p, stride, v, vl) \
    __riscv_vsse32_v_f32m2(POCKETFFT_RVV_SEEN(p, stride), stride, v, vl)
#  define __riscv_vsse64_v_f64m1(p, stride, v, vl) \
    __riscv_vsse64_v_f64m1(POCKETFFT_RVV_SEEN(p, stride), stride, v, vl)
#  define __riscv_vsse64_v_f64m2(p, stride, v, vl) \
    __riscv_vsse64_v_f64m2(POCKETFFT_RVV_SEEN(p, stride), stride, v, vl)
#  define __riscv_vsseg2e32_v_f32m1x2(p, v, vl) \
    __riscv_vsseg2e32_v_f32m1x2(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vsseg2e32_v_f32m2x2(p, v, vl) \
    __riscv_vsseg2e32_v_f32m2x2(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vsseg2e64_v_f64m1x2(p, v, vl) \
    __riscv_vsseg2e64_v_f64m1x2(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vsseg2e64_v_f64m2x2(p, v, vl) \
    __riscv_vsseg2e64_v_f64m2x2(POCKETFFT_RVV_SEEN(p, 0), v, vl)

// the same stores under the names that leave the type to the compiler
#  define __riscv_vse32(p, v, vl) __riscv_vse32(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vsse32(p, stride, v, vl) \
    __riscv_vsse32(POCKETFFT_RVV_SEEN(p, stride), stride, v, vl)
#  define __riscv_vsseg2e32(p, v, vl) __riscv_vsseg2e32(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vse64(p, v, vl) __riscv_vse64(POCKETFFT_RVV_SEEN(p, 0), v, vl)
#  define __riscv_vsse64(p, stride, v, vl) \
    __riscv_vsse64(POCKETFFT_RVV_SEEN(p, stride), stride, v, vl)
#  define __riscv_vsseg2e64(p, v, vl) __riscv_vsseg2e64(POCKETFFT_RVV_SEEN(p, 0), v, vl)

#endif

#endif
