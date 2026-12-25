// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: roots of unity and tables of them.

// ---- roots of unity ----

// w[2t], w[2t+1] = cos, sin of 2 pi t/n. One octant (or the smallest range the parity of n allows)
// is evaluated, with fdlibm's kernels on [0, pi/4] and an argument in double-double; the rest
// follows by symmetry.
POCKETFFT_RVV_INLINE void store_pair(double *p, vfloat64m2_t a, vfloat64m2_t b, size_t vl)
  {
  __riscv_vsseg2e64_v_f64m2x2(p, __riscv_vcreate_v_f64m2x2(a, b), vl);
  }
POCKETFFT_RVV_INLINE void store_pair(float *p, vfloat64m2_t a, vfloat64m2_t b, size_t vl)
  {
  __riscv_vsseg2e32_v_f32m1x2(p,
      __riscv_vcreate_v_f32m1x2(
          __riscv_vfncvt_f_f_w_f32m1(a, vl), __riscv_vfncvt_f_f_w_f32m1(b, vl)),
      vl);
  }
// p*z + c, a step of Horner's scheme
POCKETFFT_RVV_INLINE vfloat64m2_t horner_step(vfloat64m2_t p, vfloat64m2_t z, double c, size_t vl)
  {
  return __riscv_vfadd_vf_f64m2(__riscv_vfmul_vv_f64m2(p, z, vl), c, vl);
  }
// w[t] = (sc*cos x, ss*sin x), or (ss*sin x, sc*cos x) if swap, with x = (r0+t*step) * (kh+kl) in
// [0, pi/4]
template<typename T0>
POCKETFFT_RVV_TARGET inline void sincos_run(T0 *w, size_t cnt, double r0, double step, double kh,
    double kl, double sc, double ss, bool swap)
  {
  for (size_t t = 0; t < cnt;)
    {
    const size_t vl = setvl_e64m2(cnt - t);
    vfloat64m2_t r = __riscv_vfcvt_f_xu_v_f64m2(__riscv_vid_v_u64m2(vl), vl);
    r = __riscv_vfadd_vf_f64m2(
        __riscv_vfmul_vf_f64m2(r, step, vl), r0 + double(t) * step, vl);  // exact integers
    vfloat64m2_t x = __riscv_vfmul_vf_f64m2(r, kh, vl);
    vfloat64m2_t y = __riscv_vfmacc_vf_f64m2(
        __riscv_vfmsac_vf_f64m2(x, kh, r, vl), kl, r, vl);  // x+y = r*(kh+kl)
    vfloat64m2_t z = __riscv_vfmul_vv_f64m2(x, x, vl), zl = __riscv_vfmsac_vv_f64m2(z, x, x, vl),
                 hz = __riscv_vfmul_vf_f64m2(z, 0.5, vl);
    vfloat64m2_t p = __riscv_vfadd_vf_f64m2(
        __riscv_vfmul_vf_f64m2(z, 1.58969099521155010221e-10, vl), -2.50507602534068634195e-08, vl);
    p = horner_step(p, z, 2.75573137070700676789e-06, vl);
    p = horner_step(p, z, -1.98412698298579493134e-04, vl);
    p = horner_step(p, z, 8.33333333332248946124e-03, vl);
    p = horner_step(p, z, -1.66666666666666324348e-01, vl);
    vfloat64m2_t s = __riscv_vfmacc_vv_f64m2(
        __riscv_vfnmsac_vv_f64m2(y, hz, y, vl), __riscv_vfmul_vv_f64m2(z, x, vl), p, vl);
    s = __riscv_vfadd_vv_f64m2(x, s, vl);
    p = __riscv_vfadd_vf_f64m2(
        __riscv_vfmul_vf_f64m2(z, -1.13596475577881948265e-11, vl), 2.08757232129817482790e-09, vl);
    p = horner_step(p, z, -2.75573143513906633035e-07, vl);
    p = horner_step(p, z, 2.48015872894767294178e-05, vl);
    p = horner_step(p, z, -1.38888888888741095749e-03, vl);
    p = horner_step(p, z, 4.16666666666666019037e-02, vl);
    vfloat64m2_t c = __riscv_vfrsub_vf_f64m2(hz, 1., vl);
    vfloat64m2_t e = __riscv_vfsub_vv_f64m2(__riscv_vfrsub_vf_f64m2(c, 1., vl), hz, vl);
    e = __riscv_vfmacc_vv_f64m2(e, __riscv_vfmul_vv_f64m2(z, z, vl), p, vl);
    e = __riscv_vfnmsac_vf_f64m2(__riscv_vfnmsac_vv_f64m2(e, x, y, vl), 0.5, zl, vl);
    c = __riscv_vfadd_vv_f64m2(c, e, vl);
    c = __riscv_vfmul_vf_f64m2(c, sc, vl);
    s = __riscv_vfmul_vf_f64m2(s, ss, vl);
    if (swap)
      store_pair(w + 2 * t, s, c, vl);
    else
      store_pair(w + 2 * t, c, s, vl);
    t += vl;
    }
  }
// w[t] = (sr*w[c-t].r, si*w[c-t].i) for first <= t <= last, components of the source exchanged if
// swap
template<typename T0>
POCKETFFT_RVV_TARGET inline void mirror_roots(
    T0 *w, size_t first, size_t last, size_t c, T0 sr, T0 si, bool swap)
  {
  using R = vector_ops<T0, 1>;
  const T0 *a = w + 2 * (c - first) + (swap ? 1 : 0), *b = w + 2 * (c - first) + (swap ? 0 : 1);
  const ptrdiff_t bs = -ptrdiff_t(2 * sizeof(T0));
  for (size_t t = 0, vl, cnt = last + 1 - first; t < cnt; t += vl)
    {
    vl = R::setvl(cnt - t);
    R::store_interleaved(w + 2 * (first + t), R::mul(R::load_strided(a - 2 * t, bs, vl), sr, vl),
        R::mul(R::load_strided(b - 2 * t, bs, vl), si, vl), vl);
    }
  }
// entries 0..last of the table for n: w[2t], w[2t+1] = cos, sin of 2 pi m*t/n, m*last <= n
template<typename T0>
void roots_of_unity(T0 *w, size_t n, size_t last, size_t m = 1)
  {
  const double pio4_h = 7.85398163397448278999e-01, pio4_l = 3.06161699786838301793e-17,
               dn = double(n);
  const double kh = pio4_h / dn,
               kl = (std::fma(-kh, dn, pio4_h) + pio4_l) /
      dn;  // pi/(4n): entry t is at r*(kh+kl), r = 8mt
  // evaluated: 0..e; symmetry gives the rest
  size_t e = (m > 1) ? last : std::min(last, (n & 7) == 0 ? n / 8 : (n & 1) == 0 ? n / 4 : n / 2);
  for (size_t o = 0, t = 0; t <= e; ++o)  // octant o: o*n <= 8mt <= (o+1)*n
    {
    const size_t cnt = std::min(((o + 1) * n) / (8 * m), e) + 1 - t;
    if (cnt == 0) continue;
    const bool odd = o & 1;  // angle = o*pi/4 + x or (o+1)*pi/4 - x
    const double r0 = odd ? double((o + 1) * n - 8 * m * t) : double(8 * m * t - o * n),
                 step = 8 * double(m);
    const size_t q = o & 7;
    sincos_run(w + 2 * t, cnt, r0, odd ? -step : step, kh, kl, (q >= 3) && (q <= 6) ? -1. : 1.,
        (q == 2) || (q == 4) || (q == 5) || (q == 7) ? -1. : 1., ((q + 1) & 2) != 0);
    t += cnt;
    }
  if (m > 1) return;
  if ((n & 7) == 0 && e < last)
    {
    const size_t to = std::min(last, n / 4);
    mirror_roots(w, e + 1, to, n / 4, T0(1), T0(1), true);
    e = to;
    }
  if ((n & 1) == 0 && e < last)
    {
    const size_t to = std::min(last, n / 2);
    mirror_roots(w, e + 1, to, n / 2, T0(-1), T0(1), false);
    e = to;
    }
  if (e < last) mirror_roots(w, e + 1, last, n, T0(1), T0(-1), false);
  }

// ---- twiddle tables ----

// Tables of roots of unity with a regular structure are products of two short tables, calculated in
// double precision: with C lanes in a chunk, exp(2 pi i j*(C*q+r)/n) = exp(2 pi i j*r/n) * exp(2 pi
// i j*C*q/n). A plan is often made for one transform only.
POCKETFFT_RVV_INLINE void store_rounded(double *p, vfloat64m2_t a, size_t vl)
  {
  __riscv_vse64_v_f64m2(p, a, vl);
  }
POCKETFFT_RVV_INLINE void store_rounded(float *p, vfloat64m2_t a, size_t vl)
  {
  __riscv_vse32_v_f32m1(p, __riscv_vfncvt_f_f_w_f32m1(a, vl), vl);
  }
// c[l], s[l] = (a[l], b[l]) * (x, y) as complex numbers
template<typename T0>
POCKETFFT_RVV_TARGET void rotate(
    T0 *c, T0 *s, const double *a, const double *b, double x, double y, size_t cnt)
  {
  for (size_t l = 0, vl; l < cnt; l += vl)
    {
    vl = setvl_e64m2(cnt - l);
    const vfloat64m2_t p = __riscv_vle64_v_f64m2(a + l, vl), q = __riscv_vle64_v_f64m2(b + l, vl);
    store_rounded(c + l, __riscv_vfnmsac_vf_f64m2(__riscv_vfmul_vf_f64m2(p, x, vl), y, q, vl), vl);
    store_rounded(s + l, __riscv_vfmacc_vf_f64m2(__riscv_vfmul_vf_f64m2(q, x, vl), y, p, vl), vl);
    }
  }
// roots_of_unity(w, n, last, m) for any m: common factors 2 of m and n are cancelled
template<typename T0>
void reduced_roots_of_unity(T0 *w, size_t n, size_t last, size_t m)
  {
  while (((m | n) & 1) == 0)
    {
    m /= 2;
    n /= 2;
    }
  roots_of_unity(w, n, last, m);
  }
// cos and sin of 2 pi m*j*i/n for the legs first <= j < end and 0 <= i < cnt, m*j*i < n: chunk q of
// leg j at w + q*step + (j-first)*leg, its sines sd further on
template<typename T0>
void root_table(T0 *w, size_t step, size_t leg, size_t sd, size_t n, size_t first, size_t end,
    size_t cnt, size_t m = 1)
  {
  const size_t C = size_t(twiddle_chunk<T0>()), R = std::min(C, cnt), Q = (cnt - 1) / C,
               legs = end - first;
  const size_t na = 2 * ((end - 1) * (R - 1) + 1), nb = 2 * ((end - 1) * Q + 1);
  if (Q == 0)  // one chunk: straight from the table
    {
    scratch_memory<T0> mem;
    T0 *const a = mem.get(na);
    reduced_roots_of_unity(a, n, (end - 1) * (R - 1), m);
    for (size_t j = first; j < end; ++j, w += leg)
      gather_split(w, w + sd, a, ptrdiff_t(2 * j * sizeof(T0)), R);
    return;
    }
  scratch_memory<double> mem;
  double *const a = mem.get(na + nb + 2 * legs * C), *const b = a + na, *const r = b + nb;
  reduced_roots_of_unity(a, n, (end - 1) * (R - 1), m);
  reduced_roots_of_unity(b, n, (end - 1) * Q, C * m);
  for (size_t j = 0; j < legs; ++j)
    gather_split(
        r + 2 * j * C, r + 2 * j * C + C, a, ptrdiff_t(2 * (first + j) * sizeof(double)), R);
  for (size_t q = 0; q <= Q; ++q, w += step)
    for (size_t j = 0; j < legs; ++j)
      {
      const double *e = b + 2 * q * (first + j);
      rotate(w + j * leg, w + j * leg + sd, r + 2 * j * C, r + 2 * j * C + C, e[0], e[1],
          std::min(C, cnt - q * C));
      }
  }
// the table of a pass
template<typename T0>
void pass_twiddles(T0 *w, size_t n, size_t first, size_t end, size_t ido)
  {
  const size_t C = size_t(twiddle_chunk<T0>());
  root_table(w, 2 * (end - first) * C, 2 * C, C, n, first, end, ido);
  }
