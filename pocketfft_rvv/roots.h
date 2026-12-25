// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: roots of unity and tables of them. Plans are often made for a single
// transform, so this has to be fast. All calculations are in double precision.

// ---- vectors of double, stored as T0 ----

POCKETFFT_RVV_INLINE void store_rounded(double *p, vfloat64m2_t a, size_t vl)
  {
  vector_ops<double, 2>::store(p, a, vl);
  }
POCKETFFT_RVV_INLINE void store_rounded(float *p, vfloat64m2_t a, size_t vl)
  {
  vector_ops<float, 1>::store(p, __riscv_vfncvt_f_f_w_f32m1(a, vl), vl);
  }

POCKETFFT_RVV_INLINE void store_rounded_interleaved(
    double *p, vfloat64m2_t a, vfloat64m2_t b, size_t vl)
  {
  vector_ops<double, 2>::store_interleaved(p, a, b, vl);
  }
POCKETFFT_RVV_INLINE void store_rounded_interleaved(
    float *p, vfloat64m2_t a, vfloat64m2_t b, size_t vl)
  {
  vector_ops<float, 1>::store_interleaved(
      p, __riscv_vfncvt_f_f_w_f32m1(a, vl), __riscv_vfncvt_f_f_w_f32m1(b, vl), vl);
  }

// ---- cosine and sine ----

// sin and cos of x + x_low for 0 <= x <= pi/4, where x_low is what x lacks in precision. Both need
// z + z_low = x*x and half_z = z/2, so these are arguments. The polynomials are those of
// __kernel_sin and __kernel_cos in fdlibm:
//   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//   Developed at SunSoft, a Sun Microsystems, Inc. business.
//   Permission to use, copy, modify, and distribute this software is freely granted, provided that
//   this notice is preserved.

// p*z + c, a step of Horner's scheme
POCKETFFT_RVV_INLINE vfloat64m2_t horner_step(vfloat64m2_t p, vfloat64m2_t z, double c, size_t vl)
  {
  return __riscv_vfadd(__riscv_vfmul(p, z, vl), c, vl);
  }

POCKETFFT_RVV_INLINE vfloat64m2_t kernel_sin(
    vfloat64m2_t x, vfloat64m2_t x_low, vfloat64m2_t z, vfloat64m2_t half_z, size_t vl)
  {
  using R = vector_ops<double, 2>;
  vfloat64m2_t p = R::mul(z, 1.58969099521155010221e-10, vl);
  p = __riscv_vfadd(p, -2.50507602534068634195e-08, vl);
  p = horner_step(p, z, 2.75573137070700676789e-06, vl);
  p = horner_step(p, z, -1.98412698298579493134e-04, vl);
  p = horner_step(p, z, 8.33333333332248946124e-03, vl);
  p = horner_step(p, z, -1.66666666666666324348e-01, vl);
  // x + (x_low - x_low*z/2 + z*x*p)
  vfloat64m2_t rest = R::fms(x_low, half_z, x_low, vl);
  rest = R::fma(rest, R::mul(z, x, vl), p, vl);
  return R::add(x, rest, vl);
  }

POCKETFFT_RVV_INLINE vfloat64m2_t kernel_cos(vfloat64m2_t x, vfloat64m2_t x_low, vfloat64m2_t z,
    vfloat64m2_t z_low, vfloat64m2_t half_z, size_t vl)
  {
  using R = vector_ops<double, 2>;
  vfloat64m2_t p = R::mul(z, -1.13596475577881948265e-11, vl);
  p = __riscv_vfadd(p, 2.08757232129817482790e-09, vl);
  p = horner_step(p, z, -2.75573143513906633035e-07, vl);
  p = horner_step(p, z, 2.48015872894767294178e-05, vl);
  p = horner_step(p, z, -1.38888888888741095749e-03, vl);
  p = horner_step(p, z, 4.16666666666666019037e-02, vl);
  // c + ((1 - c) - z/2 + z*z*p - x*x_low - z_low/2) with c = 1 - z/2, rounded
  const vfloat64m2_t c = __riscv_vfrsub(half_z, 1., vl);
  vfloat64m2_t rest = R::sub(__riscv_vfrsub(c, 1., vl), half_z, vl);
  rest = R::fma(rest, R::mul(z, z, vl), p, vl);
  rest = R::fms(rest, x, x_low, vl);
  rest = R::fms(rest, z_low, 0.5, vl);
  return R::add(c, rest, vl);
  }

// An angle in octant o is o*pi/4 + x if o is even and (o+1)*pi/4 - x if it is odd, with x between 0
// and pi/4. Its cosine is cos_sign * cos(x) and its sine sin_sign * sin(x); if swap, these are its
// sine and its cosine.
struct octant
  {
  double cos_sign, sin_sign;
  bool swap;

  static octant number(size_t o)
    {
    static const octant octants[8] = {{1, 1, false}, {1, 1, true}, {1, -1, true}, {-1, 1, false},
        {-1, -1, false}, {-1, -1, true}, {-1, 1, true}, {1, -1, false}};
    return octants[o % 8];
    }
  };

// ---- roots of unity ----

// Cosine and sine, interleaved, of `count` angles in one octant. The x of angle t is
// (first + t*step) * (unit + unit_low), where unit_low has the bits that unit cannot hold.
template<typename T0>
POCKETFFT_RVV_TARGET void roots_in_octant(T0 *w, size_t count, double first, double step,
    double unit, double unit_low, const octant place)
  {
  using R = vector_ops<double, 2>;
  using vec = R::vec;
  for (size_t t = 0, vl; t < count; t += vl)
    {
    vl = R::setvl(count - t);
    const vec lane = __riscv_vfcvt_f_xu_v_f64m2(__riscv_vid_v_u64m2(vl), vl);
    // first and step are integers, so units is exact.
    const vec units = __riscv_vfadd(R::mul(lane, step, vl), first + double(t) * step, vl);
    const vec x = R::mul(units, unit, vl);
    const vec x_low = R::fma(R::fmsr(x, units, unit, vl), units, unit_low, vl);
    const vec z = R::mul(x, x, vl), half_z = R::mul(z, 0.5, vl);
    const vec z_low = __riscv_vfmsac(z, x, x, vl);
    const vec s = R::mul(kernel_sin(x, x_low, z, half_z, vl), place.sin_sign, vl);
    const vec c = R::mul(kernel_cos(x, x_low, z, z_low, half_z, vl), place.cos_sign, vl);
    if (place.swap)
      store_rounded_interleaved(w + 2 * t, s, c, vl);
    else
      store_rounded_interleaved(w + 2 * t, c, s, vl);
    }
  }

// The entries 0 ... last of roots_of_unity(), each of them calculated
template<typename T0>
void calculate_roots(T0 *w, size_t n, size_t last, size_t m)
  {
  // The angles are multiples of pi/(4n): that of entry t is 8*m*t units, and an octant has n units.
  const double quarter_pi = 7.85398163397448278999e-01, quarter_pi_low = 3.06161699786838301793e-17;
  const double octant_units = double(n), unit = quarter_pi / octant_units;
  const double unit_low =
      (std::fma(-unit, octant_units, quarter_pi) + quarter_pi_low) / octant_units;
  size_t t = 0;
  for (size_t o = 0; t <= last; ++o)
    {
    const size_t end = std::min((o + 1) * n / (8 * m), last) + 1;
    if (end == t) continue;  // no entry in this octant
    const bool odd = (o & 1) != 0;
    const double first = odd ? double((o + 1) * n - 8 * m * t) : double(8 * m * t - o * n);
    const double step = odd ? -8 * double(m) : 8 * double(m);
    roots_in_octant(w + 2 * t, end - t, first, step, unit, unit_low, octant::number(o));
    t = end;
    }
  }

// The entries begin ... last from others: entry t is entry center-t, with cosine and sine exchanged
// if swap, and then multiplied by the signs
template<typename T0>
POCKETFFT_RVV_TARGET void mirror_roots(
    T0 *w, size_t begin, size_t last, size_t center, bool swap, T0 cos_sign, T0 sin_sign)
  {
  using R = vector_ops<T0, 1>;
  const T0 *const source = w + 2 * (center - begin);
  const T0 *const cosines = source + (swap ? 1 : 0), *const sines = source + (swap ? 0 : 1);
  const ptrdiff_t back = -ptrdiff_t(2 * sizeof(T0));
  for (size_t t = 0, vl, count = last + 1 - begin; t < count; t += vl)
    {
    vl = R::setvl(count - t);
    const auto c = R::mul(R::load_strided(cosines - 2 * t, back, vl), cos_sign, vl);
    const auto s = R::mul(R::load_strided(sines - 2 * t, back, vl), sin_sign, vl);
    R::store_interleaved(w + 2 * (begin + t), c, s, vl);
    }
  }

// Entry t is w[2t], w[2t+1] = cos, sin of 2 pi m*t/n, for 0 <= t <= last, where m*last <= n.
template<typename T0>
void roots_of_unity(T0 *w, size_t n, size_t last, size_t m = 1)
  {
  const bool divisible_by_8 = (n & 7) == 0, even = (n & 1) == 0;
  // With m = 1, symmetry saves most of the work: the entries up to an angle of pi/4, pi/2 or pi are
  // calculated, depending on n, and each mirror_roots() doubles the range.
  size_t done = last;
  if (m == 1) done = std::min(last, divisible_by_8 ? n / 8 : even ? n / 4 : n / 2);
  calculate_roots(w, n, done, m);
  if (divisible_by_8 && done < last)
    {
    const size_t next = std::min(last, n / 4);
    mirror_roots(w, done + 1, next, n / 4, true, T0(1), T0(1));
    done = next;
    }
  if (even && done < last)
    {
    const size_t next = std::min(last, n / 2);
    mirror_roots(w, done + 1, next, n / 2, false, T0(-1), T0(1));
    done = next;
    }
  if (done < last) mirror_roots(w, done + 1, last, n, false, T0(1), T0(-1));
  }

// The same table, with the common factors 2 of m and n cancelled: often m becomes 1, and most of
// the entries follow from symmetry.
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

// ---- tables ----

// (cosines + i*sines)[l] = (a + i*b)[l] * (c + i*s) for 0 <= l < count
template<typename T0>
POCKETFFT_RVV_TARGET void rotate(
    T0 *cosines, T0 *sines, const double *a, const double *b, double c, double s, size_t count)
  {
  using R = vector_ops<double, 2>;
  for (size_t l = 0, vl; l < count; l += vl)
    {
    vl = R::setvl(count - l);
    R::vec re, im;
    multiply<R>(R::load(a + l, vl), R::load(b + l, vl), c, s, re, im, vl);
    store_rounded(cosines + l, re, vl);
    store_rounded(sines + l, im, vl);
    }
  }

// Copies root number j*i of an interleaved table for each leg first <= j < end and each lane
// i < lanes: the cosines of leg j to target + (j-first)*leg_distance, its sines sine_distance
// further on.
template<typename T0>
void gather_legs(T0 *target, size_t leg_distance, size_t sine_distance, const T0 *roots,
    size_t first, size_t end, size_t lanes)
  {
  for (size_t j = first; j < end; ++j, target += leg_distance)
    gather_split(target, target + sine_distance, roots, ptrdiff_t(2 * j * sizeof(T0)), lanes);
  }

// Fills a table with cos and sin of 2 pi m*j*i/n for the legs first <= j < end and the lanes
// 0 <= i < lanes, where m*j*i < n. The lanes are in chunks of twiddle_chunk(): the cosines of leg j
// for the lanes of chunk q are at w + q*chunk_distance + (j-first)*leg_distance, and its sines
// sine_distance further on.
template<typename T0>
void root_table(T0 *w, size_t chunk_distance, size_t leg_distance, size_t sine_distance, size_t n,
    size_t first, size_t end, size_t lanes, size_t m = 1)
  {
  const size_t chunk = size_t(twiddle_chunk<T0>()), legs = end - first;
  if (lanes <= chunk)
    {
    const size_t last = (end - 1) * (lanes - 1);
    scratch_memory<T0> memory;
    T0 *const roots = memory.get(2 * (last + 1));
    reduced_roots_of_unity(roots, n, last, m);
    gather_legs(w, leg_distance, sine_distance, roots, first, end, lanes);
    return;
    }
  // Lane i = chunk*q + r of leg j needs root number j*i: the product of root j*r of a fine table
  // and root j*q of a coarse one, whose roots are `chunk` times as far apart. The first chunk has
  // fine roots only, and every chunk is the first one times coarse roots.
  const size_t last_fine = (end - 1) * (chunk - 1);
  const size_t last_coarse = (end - 1) * ((lanes - 1) / chunk);
  scratch_memory<double> memory;
  double *const fine = memory.get(2 * (last_fine + 1) + 2 * (last_coarse + 1) + 2 * legs * chunk);
  double *const coarse = fine + 2 * (last_fine + 1);
  double *const first_chunk = coarse + 2 * (last_coarse + 1);
  reduced_roots_of_unity(fine, n, last_fine, m);
  reduced_roots_of_unity(coarse, n, last_coarse, chunk * m);
  gather_legs(first_chunk, 2 * chunk, chunk, fine, first, end, chunk);
  for (size_t q = 0; q * chunk < lanes; ++q, w += chunk_distance)
    for (size_t j = 0; j < legs; ++j)
      {
      const double *const cosines = first_chunk + 2 * j * chunk;
      const double *const root = coarse + 2 * q * (first + j);
      T0 *const target = w + j * leg_distance;
      rotate(target, target + sine_distance, cosines, cosines + chunk, root[0], root[1],
          std::min(chunk, lanes - q * chunk));
      }
  }

// ---- the twiddle factors of a pass ----

// A table in the format that twiddle_chunk() describes: for each of the ido lanes the factors of
// `legs` legs
template<typename T0>
struct twiddle_table
  {
  const T0 *w;
  size_t legs;

  static size_t size(size_t legs, size_t ido)
    {
    return 2 * legs * round_up(ido, size_t(twiddle_chunk<T0>()));
    }
  // The chunk whose first lane is i
  POCKETFFT_RVV_INLINE const T0 *chunk(size_t i) const { return w + 2 * legs * i; }
  // The factors of lane i
  POCKETFFT_RVV_INLINE twiddle_shared<T0> at(size_t i) const
    {
    const size_t lane = i & size_t(twiddle_chunk<T0>() - 1);
    return {chunk(i - lane) + lane};
    }
  };

// Fills such a table for the legs first <= j < end with cos and sin of 2 pi j*i/n for lane i.
template<typename T0>
void pass_twiddles(T0 *w, size_t n, size_t first, size_t end, size_t ido)
  {
  const size_t chunk = size_t(twiddle_chunk<T0>());
  root_table(w, 2 * (end - first) * chunk, 2 * chunk, chunk, n, first, end, ido);
  }
