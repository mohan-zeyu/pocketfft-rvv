// aligned_access.h - include it before pocketfft: counts the vector loads and stores at addresses
// that are no multiple of the element's size. QEMU executes them; on real CPUs they may trap or
// take very long. The names of the intrinsics become macros that look at the address first.
#ifndef ALIGNED_ACCESS_H
#define ALIGNED_ACCESS_H
#if defined(__riscv) && !defined(POCKETFFT_NO_RVV) && !defined(POCKETFFT_NO_VECTORS)
#  include <riscv_vector.h>
#  include <cstddef>
#  include <cstdint>
static unsigned long misaligned = 0;
#  define SEEN(p, step)                                                                \
    __extension__({                                                                    \
      auto p_ = p;                                                                     \
      if ((reinterpret_cast<std::uintptr_t>(p_) | std::uintptr_t(step)) % sizeof(*p_)) \
        __atomic_fetch_add(&misaligned, 1, __ATOMIC_RELAXED);                          \
      p_;                                                                              \
    })
#  define __riscv_vle32_v_f32m1(p, vl) __riscv_vle32_v_f32m1(SEEN(p, 0), vl)
#  define __riscv_vle32_v_f32m2(p, vl) __riscv_vle32_v_f32m2(SEEN(p, 0), vl)
#  define __riscv_vle64_v_f64m1(p, vl) __riscv_vle64_v_f64m1(SEEN(p, 0), vl)
#  define __riscv_vle64_v_f64m2(p, vl) __riscv_vle64_v_f64m2(SEEN(p, 0), vl)
#  define __riscv_vlse32_v_f32m1(p, bs, vl) __riscv_vlse32_v_f32m1(SEEN(p, bs), bs, vl)
#  define __riscv_vlse32_v_f32m2(p, bs, vl) __riscv_vlse32_v_f32m2(SEEN(p, bs), bs, vl)
#  define __riscv_vlse64_v_f64m1(p, bs, vl) __riscv_vlse64_v_f64m1(SEEN(p, bs), bs, vl)
#  define __riscv_vlse64_v_f64m2(p, bs, vl) __riscv_vlse64_v_f64m2(SEEN(p, bs), bs, vl)
#  define __riscv_vlseg2e32_v_f32m1x2(p, vl) __riscv_vlseg2e32_v_f32m1x2(SEEN(p, 0), vl)
#  define __riscv_vlseg2e32_v_f32m2x2(p, vl) __riscv_vlseg2e32_v_f32m2x2(SEEN(p, 0), vl)
#  define __riscv_vlseg2e64_v_f64m1x2(p, vl) __riscv_vlseg2e64_v_f64m1x2(SEEN(p, 0), vl)
#  define __riscv_vlseg2e64_v_f64m2x2(p, vl) __riscv_vlseg2e64_v_f64m2x2(SEEN(p, 0), vl)
#  define __riscv_vse32_v_f32m1(p, v, vl) __riscv_vse32_v_f32m1(SEEN(p, 0), v, vl)
#  define __riscv_vse32_v_f32m2(p, v, vl) __riscv_vse32_v_f32m2(SEEN(p, 0), v, vl)
#  define __riscv_vse64_v_f64m1(p, v, vl) __riscv_vse64_v_f64m1(SEEN(p, 0), v, vl)
#  define __riscv_vse64_v_f64m2(p, v, vl) __riscv_vse64_v_f64m2(SEEN(p, 0), v, vl)
#  define __riscv_vsse32_v_f32m1(p, bs, v, vl) __riscv_vsse32_v_f32m1(SEEN(p, bs), bs, v, vl)
#  define __riscv_vsse32_v_f32m2(p, bs, v, vl) __riscv_vsse32_v_f32m2(SEEN(p, bs), bs, v, vl)
#  define __riscv_vsse64_v_f64m1(p, bs, v, vl) __riscv_vsse64_v_f64m1(SEEN(p, bs), bs, v, vl)
#  define __riscv_vsse64_v_f64m2(p, bs, v, vl) __riscv_vsse64_v_f64m2(SEEN(p, bs), bs, v, vl)
#  define __riscv_vsseg2e32_v_f32m1x2(p, v, vl) __riscv_vsseg2e32_v_f32m1x2(SEEN(p, 0), v, vl)
#  define __riscv_vsseg2e32_v_f32m2x2(p, v, vl) __riscv_vsseg2e32_v_f32m2x2(SEEN(p, 0), v, vl)
#  define __riscv_vsseg2e64_v_f64m1x2(p, v, vl) __riscv_vsseg2e64_v_f64m1x2(SEEN(p, 0), v, vl)
#  define __riscv_vsseg2e64_v_f64m2x2(p, v, vl) __riscv_vsseg2e64_v_f64m2x2(SEEN(p, 0), v, vl)
#endif
#endif
