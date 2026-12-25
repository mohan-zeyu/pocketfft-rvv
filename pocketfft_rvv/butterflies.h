// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the complex butterflies, one source for each radix.
//
// They calculate the forward transform; the backward one is the same with real and imaginary parts
// exchanged. All inputs are read before the first output is written, so a pass may work in place.
// The object io is a butterfly_io. lmul is the register group that a pass may use: 2 if that leaves
// enough registers for the variables of the butterfly, otherwise 1.

struct radix2
  {
  static constexpr size_t ip = 2, lmul = 2;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using vec = typename R::vec;
    const size_t vl = io.vl;
    vec ar, ai, br, bi;
    io.read(0, ar, ai);
    io.read(1, br, bi);
    io.write_first(R::add(ar, br, vl), R::add(ai, bi, vl));
    io.write(1, R::sub(ar, br, vl), R::sub(ai, bi, vl));
    }
  };

struct radix4
  {
  static constexpr size_t ip = 4, lmul = 2;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using vec = typename R::vec;
    const size_t vl = io.vl;
    vec pr, pi, qr, qi, sr, si, tr, ti;
    io.read_pair(0, 2, pr, pi, qr, qi);
    io.read_pair(1, 3, sr, si, tr, ti);
    io.write_first(R::add(pr, sr, vl), R::add(pi, si, vl));
    io.write(1, R::add(qr, ti, vl), R::sub(qi, tr, vl));  // q - i*t
    io.write(2, R::sub(pr, sr, vl), R::sub(pi, si, vl));
    io.write(3, R::sub(qr, ti, vl), R::add(qi, tr, vl));  // q + i*t
    }
  };

struct radix8
  {
  static constexpr size_t ip = 8, lmul = 1;

  // With w = exp(-pi i/4) and the transforms e of the even and o of the odd inputs,
  //   output k = e_k + w^k o_k,   output k+4 = e_k - w^k o_k,   0 <= k < 4
  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = io.vl;
    vec pr, pi, qr, qi, sr, si, tr, ti;
    io.read_pair(1, 5, pr, pi, qr, qi);
    io.read_pair(3, 7, sr, si, tr, ti);
    const vec o0r = R::add(pr, sr, vl), o0i = R::add(pi, si, vl);
    const vec o2r = R::sub(pr, sr, vl), o2i = R::sub(pi, si, vl);
    const vec ur = R::add(qr, ti, vl), ui = R::sub(qi, tr, vl);  // q - i*t
    const vec vr = R::sub(qr, ti, vl), vi = R::add(qi, tr, vl);  // q + i*t
    // o1 and o3 contain w = (1-i) * sqrt(1/2). The factor w^2 = -i of o2 and o3 follows at the end.
    constexpr T sqrt_half = constants<T>::sqrt_half();
    const vec o1r = R::mul(R::add(ur, ui, vl), sqrt_half, vl);
    const vec o1i = R::mul(R::sub(ui, ur, vl), sqrt_half, vl);
    const vec o3r = R::mul(R::add(vr, vi, vl), sqrt_half, vl);
    const vec o3i = R::mul(R::sub(vi, vr, vl), sqrt_half, vl);

    io.read_pair(0, 4, pr, pi, qr, qi);
    io.read_pair(2, 6, sr, si, tr, ti);
    const vec e0r = R::add(pr, sr, vl), e0i = R::add(pi, si, vl);
    const vec e2r = R::sub(pr, sr, vl), e2i = R::sub(pi, si, vl);
    const vec e1r = R::add(qr, ti, vl), e1i = R::sub(qi, tr, vl);
    const vec e3r = R::sub(qr, ti, vl), e3i = R::add(qi, tr, vl);

    io.write_first(R::add(e0r, o0r, vl), R::add(e0i, o0i, vl));
    io.write(1, R::add(e1r, o1r, vl), R::add(e1i, o1i, vl));
    io.write(2, R::add(e2r, o2i, vl), R::sub(e2i, o2r, vl));
    io.write(3, R::add(e3r, o3i, vl), R::sub(e3i, o3r, vl));
    io.write(4, R::sub(e0r, o0r, vl), R::sub(e0i, o0i, vl));
    io.write(5, R::sub(e1r, o1r, vl), R::sub(e1i, o1i, vl));
    io.write(6, R::sub(e2r, o2i, vl), R::add(e2i, o2r, vl));
    io.write(7, R::sub(e3r, o3i, vl), R::add(e3i, o3r, vl));
    }
  };

// ---- odd radices ----

// With ip = 2h+1, a = input 0, and the sums p_j = input j + input ip-j and the differences
// q_j = input j - input ip-j for 1 <= j <= h, the outputs k and ip-k are u_k -+ i*v_k with
//   u_k = a + sum_j cos(2 pi jk/ip) p_j,   v_k = sum_j sin(2 pi jk/ip) q_j,   1 <= k <= h.
// c1, s1, c2, ... are cos and sin of 2 pi/ip, 4 pi/ip, ... up to h; beyond that c_(ip-m) = c_m and
// s_(ip-m) = -s_m.

// sum + x*c + y*d + ... for vectors x, y, ... and numbers c, d, ...
template<typename R>
POCKETFFT_RVV_INLINE typename R::vec add_products(size_t, typename R::vec sum)
  {
  return sum;
  }
template<typename R, typename... More>
POCKETFFT_RVV_INLINE typename R::vec add_products(
    size_t vl, typename R::vec sum, typename R::vec x, typename R::T c, More... more)
  {
  return add_products<R>(vl, R::fma(sum, x, c, vl), more...);
  }

// x*c + y*d + ...
template<typename R, typename... More>
POCKETFFT_RVV_INLINE typename R::vec sum_products(
    size_t vl, typename R::vec x, typename R::T c, More... more)
  {
  return add_products<R>(vl, R::mul(x, c, vl), more...);
  }

struct radix3
  {
  static constexpr size_t ip = 3, lmul = 2;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = io.vl;
    constexpr T s1 = constants<T>::sin1_3();
    vec ar, ai, pr, pi, qr, qi;
    io.read(0, ar, ai);
    io.read_pair(1, 2, pr, pi, qr, qi);
    io.write_first(R::add(ar, pr, vl), R::add(ai, pi, vl));
    const vec ur = R::fms(ar, pr, T(0.5), vl), ui = R::fms(ai, pi, T(0.5), vl);
    io.write_pair(1, 2, ur, ui, R::mul(qr, s1, vl), R::mul(qi, s1, vl));
    }
  };

struct radix5
  {
  static constexpr size_t ip = 5, lmul = 1;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    using K = constants<T>;
    const size_t vl = io.vl;
    constexpr T c1 = K::cos1_5(), c2 = K::cos2_5(), s1 = K::sin1_5(), s2 = K::sin2_5();
    vec ar, ai, p1r, p1i, q1r, q1i, p2r, p2i, q2r, q2i;
    io.read(0, ar, ai);
    io.read_pair(1, 4, p1r, p1i, q1r, q1i);
    io.read_pair(2, 3, p2r, p2i, q2r, q2i);
    const vec xr = R::add(ar, p1r, vl), xi = R::add(ai, p1i, vl);
    io.write_first(R::add(xr, p2r, vl), R::add(xi, p2i, vl));

    const vec u1r = add_products<R>(vl, ar, p1r, c1, p2r, c2);
    const vec u1i = add_products<R>(vl, ai, p1i, c1, p2i, c2);
    const vec v1r = sum_products<R>(vl, q1r, s1, q2r, s2);
    const vec v1i = sum_products<R>(vl, q1i, s1, q2i, s2);
    io.write_pair(1, 4, u1r, u1i, v1r, v1i);
    const vec u2r = add_products<R>(vl, ar, p1r, c2, p2r, c1);
    const vec u2i = add_products<R>(vl, ai, p1i, c2, p2i, c1);
    const vec v2r = sum_products<R>(vl, q1r, s2, q2r, -s1);
    const vec v2i = sum_products<R>(vl, q1i, s2, q2i, -s1);
    io.write_pair(2, 3, u2r, u2i, v2r, v2i);
    }
  };

struct radix7
  {
  static constexpr size_t ip = 7, lmul = 1;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    using K = constants<T>;
    const size_t vl = io.vl;
    constexpr T c1 = K::cos1_7(), c2 = K::cos2_7(), c3 = K::cos3_7();
    constexpr T s1 = K::sin1_7(), s2 = K::sin2_7(), s3 = K::sin3_7();
    vec ar, ai, p1r, p1i, q1r, q1i, p2r, p2i, q2r, q2i, p3r, p3i, q3r, q3i;
    io.read(0, ar, ai);
    io.read_pair(1, 6, p1r, p1i, q1r, q1i);
    io.read_pair(2, 5, p2r, p2i, q2r, q2i);
    io.read_pair(3, 4, p3r, p3i, q3r, q3i);
    const vec xr = R::add(ar, p1r, vl), xi = R::add(ai, p1i, vl);
    const vec yr = R::add(p2r, p3r, vl), yi = R::add(p2i, p3i, vl);
    io.write_first(R::add(xr, yr, vl), R::add(xi, yi, vl));

    const vec u1r = add_products<R>(vl, ar, p1r, c1, p2r, c2, p3r, c3);
    const vec u1i = add_products<R>(vl, ai, p1i, c1, p2i, c2, p3i, c3);
    const vec v1r = sum_products<R>(vl, q1r, s1, q2r, s2, q3r, s3);
    const vec v1i = sum_products<R>(vl, q1i, s1, q2i, s2, q3i, s3);
    io.write_pair(1, 6, u1r, u1i, v1r, v1i);
    const vec u2r = add_products<R>(vl, ar, p1r, c2, p2r, c3, p3r, c1);
    const vec u2i = add_products<R>(vl, ai, p1i, c2, p2i, c3, p3i, c1);
    const vec v2r = sum_products<R>(vl, q1r, s2, q2r, -s3, q3r, -s1);
    const vec v2i = sum_products<R>(vl, q1i, s2, q2i, -s3, q3i, -s1);
    io.write_pair(2, 5, u2r, u2i, v2r, v2i);
    const vec u3r = add_products<R>(vl, ar, p1r, c3, p2r, c1, p3r, c2);
    const vec u3i = add_products<R>(vl, ai, p1i, c3, p2i, c1, p3i, c2);
    const vec v3r = sum_products<R>(vl, q1r, s3, q2r, -s1, q3r, s2);
    const vec v3i = sum_products<R>(vl, q1i, s3, q2i, -s1, q3i, s2);
    io.write_pair(3, 4, u3r, u3i, v3r, v3i);
    }
  };

struct radix11
  {
  static constexpr size_t ip = 11, lmul = 1;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    using K = constants<T>;
    const size_t vl = io.vl;
    constexpr T c1 = K::cos1_11(), c2 = K::cos2_11(), c3 = K::cos3_11(), c4 = K::cos4_11();
    constexpr T s1 = K::sin1_11(), s2 = K::sin2_11(), s3 = K::sin3_11(), s4 = K::sin4_11();
    constexpr T c5 = K::cos5_11(), s5 = K::sin5_11();
    vec ar, ai, p1r, p1i, p2r, p2i, p3r, p3i, p4r, p4i, p5r, p5i;
    vec q1r, q1i, q2r, q2i, q3r, q3i, q4r, q4i, q5r, q5i;
    io.read(0, ar, ai);
    io.read_pair(1, 10, p1r, p1i, q1r, q1i);
    io.read_pair(2, 9, p2r, p2i, q2r, q2i);
    io.read_pair(3, 8, p3r, p3i, q3r, q3i);
    io.read_pair(4, 7, p4r, p4i, q4r, q4i);
    io.read_pair(5, 6, p5r, p5i, q5r, q5i);
    // The order of the sum is that of real_radix_any, so that element 0 of a spectrum has the same
    // bits, whichever of the two calculates it.
    const vec xr = R::add(p1r, p2r, vl), xi = R::add(p1i, p2i, vl);
    const vec yr = R::add(xr, p3r, vl), yi = R::add(xi, p3i, vl);
    const vec zr = R::add(yr, p4r, vl), zi = R::add(yi, p4i, vl);
    const vec wr = R::add(zr, p5r, vl), wi = R::add(zi, p5i, vl);
    io.write_first(R::add(ar, wr, vl), R::add(ai, wi, vl));

    const vec u1r = add_products<R>(vl, ar, p1r, c1, p2r, c2, p3r, c3, p4r, c4, p5r, c5);
    const vec u1i = add_products<R>(vl, ai, p1i, c1, p2i, c2, p3i, c3, p4i, c4, p5i, c5);
    const vec v1r = sum_products<R>(vl, q1r, s1, q2r, s2, q3r, s3, q4r, s4, q5r, s5);
    const vec v1i = sum_products<R>(vl, q1i, s1, q2i, s2, q3i, s3, q4i, s4, q5i, s5);
    io.write_pair(1, 10, u1r, u1i, v1r, v1i);
    const vec u2r = add_products<R>(vl, ar, p1r, c2, p2r, c4, p3r, c5, p4r, c3, p5r, c1);
    const vec u2i = add_products<R>(vl, ai, p1i, c2, p2i, c4, p3i, c5, p4i, c3, p5i, c1);
    const vec v2r = sum_products<R>(vl, q1r, s2, q2r, s4, q3r, -s5, q4r, -s3, q5r, -s1);
    const vec v2i = sum_products<R>(vl, q1i, s2, q2i, s4, q3i, -s5, q4i, -s3, q5i, -s1);
    io.write_pair(2, 9, u2r, u2i, v2r, v2i);
    const vec u3r = add_products<R>(vl, ar, p1r, c3, p2r, c5, p3r, c2, p4r, c1, p5r, c4);
    const vec u3i = add_products<R>(vl, ai, p1i, c3, p2i, c5, p3i, c2, p4i, c1, p5i, c4);
    const vec v3r = sum_products<R>(vl, q1r, s3, q2r, -s5, q3r, -s2, q4r, s1, q5r, s4);
    const vec v3i = sum_products<R>(vl, q1i, s3, q2i, -s5, q3i, -s2, q4i, s1, q5i, s4);
    io.write_pair(3, 8, u3r, u3i, v3r, v3i);
    const vec u4r = add_products<R>(vl, ar, p1r, c4, p2r, c3, p3r, c1, p4r, c5, p5r, c2);
    const vec u4i = add_products<R>(vl, ai, p1i, c4, p2i, c3, p3i, c1, p4i, c5, p5i, c2);
    const vec v4r = sum_products<R>(vl, q1r, s4, q2r, -s3, q3r, s1, q4r, s5, q5r, -s2);
    const vec v4i = sum_products<R>(vl, q1i, s4, q2i, -s3, q3i, s1, q4i, s5, q5i, -s2);
    io.write_pair(4, 7, u4r, u4i, v4r, v4i);
    const vec u5r = add_products<R>(vl, ar, p1r, c5, p2r, c1, p3r, c4, p4r, c2, p5r, c3);
    const vec u5i = add_products<R>(vl, ai, p1i, c5, p2i, c1, p3i, c4, p4i, c2, p5i, c3);
    const vec v5r = sum_products<R>(vl, q1r, s5, q2r, -s1, q3r, s4, q4r, -s2, q5r, s3);
    const vec v5i = sum_products<R>(vl, q1i, s5, q2i, -s1, q3i, s4, q4i, -s2, q5i, s3);
    io.write_pair(5, 6, u5r, u5i, v5r, v5i);
    }
  };

// Any other odd radix, and 1, which changes nothing. There are not enough registers for the p_j and
// q_j, so they go through scratch memory.
template<typename T>
struct radix_any
  {
  static constexpr size_t lmul = 1;
  size_t ip;
  const T *roots;  // cos and sin of 2 pi j/ip in roots[2*j] and roots[2*j+1], 0 <= j < ip
  T *pairs;        // scratch memory for 2*(ip-1) vectors: p_1, q_1, p_2, q_2, ...

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    const size_t h = ip / 2;
    typename IO::vec ar, ai, sum_r, sum_i;
    io.read(0, ar, ai);
    add_and_store_pairs(io, ar, ai, sum_r, sum_i);
    io.write_first(sum_r, sum_i);
    // Two pairs of outputs in each sweep over the p_j and q_j. If h is odd, the last sweep has the
    // same pair twice. At -O3 GCC 14 calculates it once, but not if min_size() hides the condition.
    for (size_t k = 1; k <= h; k += 2)
      write_pairs(io, ar, ai, k, k < h ? k + 1 : k);
    }

  private:
  // Reads all inputs but a and stores the p_j and q_j. The sum is that of a and all p_j, made of
  // partial sums: see pairs_per_partial_sum().
  template<typename IO, typename vec>
  POCKETFFT_RVV_INLINE void add_and_store_pairs(
      const IO &io, vec ar, vec ai, vec &sum_r, vec &sum_i) const
    {
    using R = typename IO::R;
    constexpr size_t part = pairs_per_partial_sum();
    const size_t vl = io.vl, h = ip / 2;
    T *to = pairs;
    sum_r = ar;
    sum_i = ai;
    size_t j = 1, k = ip - 1;  // two inputs that belong together
    while (j <= h)
      {
      const size_t end = min_size(j + part, h + 1);
      vec partial_r = R::set(T(0), vl), partial_i = partial_r;
      for (; j < end; ++j, --k, to += 4 * vl)
        {
        vec pr, pi, qr, qi;
        io.read_pair(ptrdiff_t(j), ptrdiff_t(k), pr, pi, qr, qi);
        R::store(to, pr, vl);
        R::store(to + vl, pi, vl);
        R::store(to + 2 * vl, qr, vl);
        R::store(to + 3 * vl, qi, vl);
        partial_r = R::add(partial_r, pr, vl);
        partial_i = R::add(partial_i, pi, vl);
        }
      sum_r = R::add(sum_r, partial_r, vl);
      sum_i = R::add(sum_i, partial_i, vl);
      }
    }

  // Calculates u_k and v_k for k = k1 and k = k2, which may be the same, and writes these outputs.
  template<typename IO, typename vec>
  POCKETFFT_RVV_INLINE void write_pairs(const IO &io, vec ar, vec ai, size_t k1, size_t k2) const
    {
    using R = typename IO::R;
    const size_t vl = io.vl, h = ip / 2;
    size_t m1 = k1, m2 = k2;  // j*k1 and j*k2 modulo ip
    const T *from = pairs;
    vec pr = R::load(from, vl), pi = R::load(from + vl, vl);
    vec qr = R::load(from + 2 * vl, vl), qi = R::load(from + 3 * vl, vl);
    vec u1r = R::fma(ar, pr, cos(m1), vl), u1i = R::fma(ai, pi, cos(m1), vl);
    vec u2r = R::fma(ar, pr, cos(m2), vl), u2i = R::fma(ai, pi, cos(m2), vl);
    vec v1r = R::mul(qr, sin(m1), vl), v1i = R::mul(qi, sin(m1), vl);
    vec v2r = R::mul(qr, sin(m2), vl), v2i = R::mul(qi, sin(m2), vl);
    for (size_t j = 2; j <= h; ++j)
      {
      from += 4 * vl;
      m1 += k1;
      if (m1 >= ip) m1 -= ip;
      m2 += k2;
      if (m2 >= ip) m2 -= ip;
      pr = R::load(from, vl);
      pi = R::load(from + vl, vl);
      qr = R::load(from + 2 * vl, vl);
      qi = R::load(from + 3 * vl, vl);
      u1r = R::fma(u1r, pr, cos(m1), vl);
      u1i = R::fma(u1i, pi, cos(m1), vl);
      u2r = R::fma(u2r, pr, cos(m2), vl);
      u2i = R::fma(u2i, pi, cos(m2), vl);
      v1r = R::fma(v1r, qr, sin(m1), vl);
      v1i = R::fma(v1i, qi, sin(m1), vl);
      v2r = R::fma(v2r, qr, sin(m2), vl);
      v2i = R::fma(v2i, qi, sin(m2), vl);
      }
    io.write_pair(ptrdiff_t(k1), ptrdiff_t(ip - k1), u1r, u1i, v1r, v1i);
    if (k2 != k1) io.write_pair(ptrdiff_t(k2), ptrdiff_t(ip - k2), u2r, u2i, v2r, v2i);
    }

  POCKETFFT_RVV_INLINE T cos(size_t j) const { return roots[2 * j]; }
  POCKETFFT_RVV_INLINE T sin(size_t j) const { return roots[2 * j + 1]; }
  };

// ---- the butterfly for a radix ----

// Calls function(butterfly, ...) with the butterfly for this radix; any, a radix_any, if it has
// none of its own. This is a macro because a function template such as pass_first cannot be an
// argument.
#define POCKETFFT_RVV_FOR_RADIX(radix, any, function, ...) \
  do                                                       \
    switch (radix)                                         \
      {                                                    \
    case 2: function(radix2(), __VA_ARGS__); break;        \
    case 3: function(radix3(), __VA_ARGS__); break;        \
    case 4: function(radix4(), __VA_ARGS__); break;        \
    case 5: function(radix5(), __VA_ARGS__); break;        \
    case 7: function(radix7(), __VA_ARGS__); break;        \
    case 8: function(radix8(), __VA_ARGS__); break;        \
    case 11: function(radix11(), __VA_ARGS__); break;      \
    default: function(any, __VA_ARGS__);                   \
      }                                                    \
    while (0)
