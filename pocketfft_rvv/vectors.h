// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: vector registers of float and double, and the operations on them.

// vsetvl for elements of 64 bits, and the largest vector length. With clang 19 and 20, files that
// are compiled without V do not get these macros from riscv_vector.h, although the builtins behind
// them are there for functions with a target attribute.
#if defined(__clang__) && !defined(__riscv_vsetvl_e64m1)
#  define POCKETFFT_RVV_SETVL_E64(n, log2_lmul) __builtin_rvv_vsetvli(n, 3, log2_lmul)
#  define POCKETFFT_RVV_VLMAX_E64(log2_lmul) __builtin_rvv_vsetvlimax(3, log2_lmul)
#else
#  define POCKETFFT_RVV_SETVL_E64(n, log2_lmul) \
    (log2_lmul == 0 ? __riscv_vsetvl_e64m1(n) : __riscv_vsetvl_e64m2(n))
#  define POCKETFFT_RVV_VLMAX_E64(log2_lmul) \
    (log2_lmul == 0 ? __riscv_vsetvlmax_e64m1() : __riscv_vsetvlmax_e64m2())
#endif
POCKETFFT_RVV_INLINE size_t setvl_e64m1(size_t n) { return POCKETFFT_RVV_SETVL_E64(n, 0); }
POCKETFFT_RVV_INLINE size_t setvl_e64m2(size_t n) { return POCKETFFT_RVV_SETVL_E64(n, 1); }
POCKETFFT_RVV_INLINE size_t setvl_e32m1(size_t n) { return __riscv_vsetvl_e32m1(n); }
POCKETFFT_RVV_INLINE size_t setvl_e32m2(size_t n) { return __riscv_vsetvl_e32m2(n); }
POCKETFFT_RVV_INLINE size_t vlmax_e64m1() { return POCKETFFT_RVV_VLMAX_E64(0); }
POCKETFFT_RVV_INLINE size_t vlmax_e64m2() { return POCKETFFT_RVV_VLMAX_E64(1); }
POCKETFFT_RVV_INLINE size_t vlmax_e32m1() { return __riscv_vsetvlmax_e32m1(); }
POCKETFFT_RVV_INLINE size_t vlmax_e32m2() { return __riscv_vsetvlmax_e32m2(); }
#undef POCKETFFT_RVV_SETVL_E64
#undef POCKETFFT_RVV_VLMAX_E64

// Arithmetic: these intrinsics have the same name for all types.
template<typename T_, typename Vec>
struct vector_arithmetic
  {
  using T = T_;
  using vec = Vec;
  static POCKETFFT_RVV_INLINE vec add(vec a, vec b, size_t vl) { return __riscv_vfadd(a, b, vl); }
  static POCKETFFT_RVV_INLINE vec sub(vec a, vec b, size_t vl) { return __riscv_vfsub(a, b, vl); }
  static POCKETFFT_RVV_INLINE vec mul(vec a, vec b, size_t vl) { return __riscv_vfmul(a, b, vl); }
  static POCKETFFT_RVV_INLINE vec mul(vec a, T b, size_t vl) { return __riscv_vfmul(a, b, vl); }
  // sum + b*c
  static POCKETFFT_RVV_INLINE vec fma(vec sum, vec b, vec c, size_t vl)
    {
    return __riscv_vfmacc(sum, b, c, vl);
    }
  static POCKETFFT_RVV_INLINE vec fma(vec sum, vec b, T c, size_t vl)
    {
    return __riscv_vfmacc(sum, c, b, vl);
    }
  // sum - b*c
  static POCKETFFT_RVV_INLINE vec fms(vec sum, vec b, vec c, size_t vl)
    {
    return __riscv_vfnmsac(sum, b, c, vl);
    }
  static POCKETFFT_RVV_INLINE vec fms(vec sum, vec b, T c, size_t vl)
    {
    return __riscv_vfnmsac(sum, c, b, vl);
    }
  // b*c - sum
  static POCKETFFT_RVV_INLINE vec fmsr(vec sum, vec b, T c, size_t vl)
    {
    return __riscv_vfmsac(sum, c, b, vl);
    }
  };

// vector_ops<T, LMUL>: groups of LMUL registers with elements of type T. vec2 is a pair of them, as
// the segment instructions need it. Strides are in bytes.
template<typename T, size_t LMUL>
struct vector_ops;
// clang-format off
#define POCKETFFT_RVV_VECTOR_OPS(T_, SEW, LMUL) \
template<> struct vector_ops<T_, LMUL>: vector_arithmetic<T_, vfloat##SEW##m##LMUL##_t> \
  { \
  using vec2 = vfloat##SEW##m##LMUL##x2_t; \
  static POCKETFFT_RVV_INLINE size_t vlmax() { return vlmax_e##SEW##m##LMUL(); } \
  static POCKETFFT_RVV_INLINE size_t setvl(size_t n) { return setvl_e##SEW##m##LMUL(n); } \
  static POCKETFFT_RVV_INLINE vec load(const T *p, size_t vl) \
    { return __riscv_vle##SEW##_v_f##SEW##m##LMUL(p, vl); } \
  static POCKETFFT_RVV_INLINE vec load_strided(const T *p, ptrdiff_t stride, size_t vl) \
    { return __riscv_vlse##SEW##_v_f##SEW##m##LMUL(p, stride, vl); } \
  static POCKETFFT_RVV_INLINE vec2 load_interleaved(const T *p, size_t vl) \
    { return __riscv_vlseg2e##SEW##_v_f##SEW##m##LMUL##x2(p, vl); } \
  static POCKETFFT_RVV_INLINE void store(T *p, vec v, size_t vl) \
    { __riscv_vse##SEW(p, v, vl); } \
  static POCKETFFT_RVV_INLINE void store_strided(T *p, ptrdiff_t stride, vec v, size_t vl) \
    { __riscv_vsse##SEW(p, stride, v, vl); } \
  static POCKETFFT_RVV_INLINE void store_interleaved(T *p, vec a, vec b, size_t vl) \
    { __riscv_vsseg2e##SEW(p, __riscv_vcreate_v_f##SEW##m##LMUL##x2(a, b), vl); } \
  static POCKETFFT_RVV_INLINE vec get0(vec2 v) { return __riscv_vget_f##SEW##m##LMUL(v, 0); } \
  static POCKETFFT_RVV_INLINE vec get1(vec2 v) { return __riscv_vget_f##SEW##m##LMUL(v, 1); } \
  static POCKETFFT_RVV_INLINE vec set(T a, size_t vl) \
    { return __riscv_vfmv_v_f_f##SEW##m##LMUL(a, vl); } \
  };
POCKETFFT_RVV_VECTOR_OPS(double, 64, 1)
POCKETFFT_RVV_VECTOR_OPS(double, 64, 2)
POCKETFFT_RVV_VECTOR_OPS(float, 32, 1)
POCKETFFT_RVV_VECTOR_OPS(float, 32, 2)
#undef POCKETFFT_RVV_VECTOR_OPS
// clang-format on

// The number of elements in one register
template<typename T>
POCKETFFT_RVV_TARGET inline size_t lanes_per_register()
  {
  return vector_ops<T, 1>::vlmax();
  }

// std::min() for loops with vector instructions: that one would not be inlined there
POCKETFFT_RVV_INLINE size_t min_size(size_t a, size_t b) { return b < a ? b : a; }

// Products of complex vectors with (c, s), which may be vectors or numbers. They return through
// references, because a struct cannot hold vectors whose length is unknown at compile time.
// (re, im) = (a + i*b) * (c - i*s)
template<typename R, typename Factor>
POCKETFFT_RVV_INLINE void multiply_conj(typename R::vec a, typename R::vec b, Factor c, Factor s,
    typename R::vec &re, typename R::vec &im, size_t vl)
  {
  re = R::fma(R::mul(a, c, vl), b, s, vl);
  im = R::fms(R::mul(b, c, vl), a, s, vl);
  }
// (re, im) = (a + i*b) * (c + i*s)
template<typename R, typename Factor>
POCKETFFT_RVV_INLINE void multiply(typename R::vec a, typename R::vec b, Factor c, Factor s,
    typename R::vec &re, typename R::vec &im, size_t vl)
  {
  re = R::fms(R::mul(a, c, vl), b, s, vl);
  im = R::fma(R::mul(b, c, vl), a, s, vl);
  }

// Whether there are vector instructions for numbers of type T0
template<typename T0>
constexpr bool is_vectorized()
  {
  return std::is_same<T0, double>::value || std::is_same<T0, float>::value;
  }
