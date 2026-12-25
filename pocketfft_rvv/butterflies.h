// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the complex butterflies, one source for each radix.

// ---- butterflies ----

// Forward transform only (the backward one is the forward one with re and im exchanged). All legs
// are read before the first one is written, so a pass may work in place. FFTPACK's decimation in
// frequency: twiddles on the output side. GCC's scheduler moves all loads to the beginning and all
// stores to the end, and starts all sums at the same time. The larger radices have no registers
// left for that. Loads and stores do not move across this.
POCKETFFT_RVV_INLINE void fence()
  {
#if !defined(__clang__)
  __asm__ volatile("" : : : "memory");
#endif
  }
#define POCKETFFT_RVV_READ(v, j)                                  \
  const auto v##_t = c.in.get(j, vl);                             \
  const vec v##r = c.in.re(v##_t, vl), v##i = c.in.im(v##_t, vl); \
  fence()
#define POCKETFFT_RVV_ADD(o, a, b) \
  const vec o##r = R::add(a##r, b##r, vl), o##i = R::add(a##i, b##i, vl)
#define POCKETFFT_RVV_SUB(o, a, b) \
  const vec o##r = R::sub(a##r, b##r, vl), o##i = R::sub(a##i, b##i, vl)
#define POCKETFFT_RVV_SUB_I(o, a, b) \
  const vec o##r = R::add(a##r, b##i, vl), o##i = R::sub(a##i, b##r, vl) /* a - i*b */
#define POCKETFFT_RVV_ADD_I(o, a, b) \
  const vec o##r = R::sub(a##r, b##i, vl), o##i = R::add(a##i, b##r, vl) /* a + i*b */
#define POCKETFFT_RVV_WRITE_FIRST(v) \
  c.out.put(0, v##r, v##i, vl);      \
  fence()
#define POCKETFFT_RVV_WRITE(j, v) \
  c.put(j, v##r, v##i);           \
  fence()

struct radix2
  {
  static constexpr size_t ip = 2, lmul = 2;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_ADD(x, a, b);
    POCKETFFT_RVV_WRITE_FIRST(x);
    POCKETFFT_RVV_SUB(y, a, b);
    POCKETFFT_RVV_WRITE(1, y);
    }
  };
struct radix3
  {
  static constexpr size_t ip = 3, lmul = 2;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T s1 = T(0.8660254037844386467637231707529362L);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(d, 2);
    POCKETFFT_RVV_ADD(s, b, d);
    POCKETFFT_RVV_SUB(t, b, d);
    POCKETFFT_RVV_ADD(x, a, s);
    POCKETFFT_RVV_WRITE_FIRST(x);
    const vec ur = R::fms(ar, sr, T(0.5), vl), ui = R::fms(ai, si, T(0.5), vl);
    const vec vr = R::mul(tr, s1, vl), vi = R::mul(ti, s1, vl);
    POCKETFFT_RVV_SUB_I(y, u, v);
    POCKETFFT_RVV_WRITE(1, y);
    POCKETFFT_RVV_ADD_I(z, u, v);
    POCKETFFT_RVV_WRITE(2, z);
    }
  };
struct radix4
  {
  static constexpr size_t ip = 4, lmul = 2;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(e, 2);
    POCKETFFT_RVV_ADD(p, a, e);
    POCKETFFT_RVV_SUB(q, a, e);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(f, 3);
    POCKETFFT_RVV_ADD(s, b, f);
    POCKETFFT_RVV_SUB(t, b, f);
    POCKETFFT_RVV_ADD(w, p, s);
    POCKETFFT_RVV_WRITE_FIRST(w);
    POCKETFFT_RVV_SUB_I(x, q, t);
    POCKETFFT_RVV_WRITE(1, x);
    POCKETFFT_RVV_SUB(y, p, s);
    POCKETFFT_RVV_WRITE(2, y);
    POCKETFFT_RVV_ADD_I(z, q, t);
    POCKETFFT_RVV_WRITE(3, z);
    }
  };
// odd radices, h = (ip-1)/2: s_j = leg j + leg ip-j, d_j = leg j - leg ip-j,
//   out(u), out(ip-u) = (a + sum_j cos(2 pi u j/ip) s_j) -+ i * sum_j sin(2 pi u j/ip) d_j
struct radix5
  {
  static constexpr size_t ip = 5, lmul = 1;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.3090169943749474241022934171828191L),
                s1 = T(0.9510565162951535721164393333793821L),
                c2 = T(-0.8090169943749474241022934171828191L),
                s2 = T(0.5877852522924731291687059546390728L);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(e, 4);
    POCKETFFT_RVV_ADD(p, b, e);
    POCKETFFT_RVV_SUB(s, b, e);
    POCKETFFT_RVV_READ(f, 2);
    POCKETFFT_RVV_READ(g, 3);
    POCKETFFT_RVV_ADD(q, f, g);
    POCKETFFT_RVV_SUB(t, f, g);
      {
      POCKETFFT_RVV_ADD(x, a, p);
      POCKETFFT_RVV_ADD(y, x, q);
      POCKETFFT_RVV_WRITE_FIRST(y);
      }
#define POCKETFFT_RVV_PAIR(u1, u2, x1, x2, y1, y2)             \
  do                                                           \
    {                                                          \
    const vec ur = R::fma(R::fma(ar, pr, x1, vl), qr, x2, vl), \
              ui = R::fma(R::fma(ai, pi, x1, vl), qi, x2, vl); \
    const vec vr = R::fma(R::mul(sr, y1, vl), tr, y2, vl),     \
              vi = R::fma(R::mul(si, y1, vl), ti, y2, vl);     \
    POCKETFFT_RVV_SUB_I(y, u, v);                              \
    POCKETFFT_RVV_WRITE(u1, y);                                \
    POCKETFFT_RVV_ADD_I(z, u, v);                              \
    POCKETFFT_RVV_WRITE(u2, z);                                \
    } while (0)
    POCKETFFT_RVV_PAIR(1, 4, c1, c2, s1, s2);
    POCKETFFT_RVV_PAIR(2, 3, c2, c1, s2, -s1);
#undef POCKETFFT_RVV_PAIR
    }
  };
struct radix7
  {
  static constexpr size_t ip = 7, lmul = 1;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.6234898018587335305250048840042398L),
                s1 = T(0.7818314824680298087084445266740578L),
                c2 = T(-0.2225209339563144042889025644967948L),
                s2 = T(0.9749279121818236070181316829939312L),
                c3 = T(-0.9009688679024191262361023195074451L),
                s3 = T(0.433883739117558120475768332848359L);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(e, 6);
    POCKETFFT_RVV_ADD(p, b, e);
    POCKETFFT_RVV_SUB(s, b, e);
    POCKETFFT_RVV_READ(f, 2);
    POCKETFFT_RVV_READ(g, 5);
    POCKETFFT_RVV_ADD(q, f, g);
    POCKETFFT_RVV_SUB(t, f, g);
    POCKETFFT_RVV_READ(h, 3);
    POCKETFFT_RVV_READ(k, 4);
    POCKETFFT_RVV_ADD(m, h, k);
    POCKETFFT_RVV_SUB(w, h, k);
      {
      POCKETFFT_RVV_ADD(x, a, p);
      POCKETFFT_RVV_ADD(y, q, m);
      POCKETFFT_RVV_ADD(z, x, y);
      POCKETFFT_RVV_WRITE_FIRST(z);
      }
#define POCKETFFT_RVV_PAIR(u1, u2, x1, x2, x3, y1, y2, y3)                         \
  do                                                                               \
    {                                                                              \
    const vec ur = R::fma(R::fma(R::fma(ar, pr, x1, vl), qr, x2, vl), mr, x3, vl), \
              ui = R::fma(R::fma(R::fma(ai, pi, x1, vl), qi, x2, vl), mi, x3, vl); \
    const vec vr = R::fma(R::fma(R::mul(sr, y1, vl), tr, y2, vl), wr, y3, vl),     \
              vi = R::fma(R::fma(R::mul(si, y1, vl), ti, y2, vl), wi, y3, vl);     \
    POCKETFFT_RVV_SUB_I(y, u, v);                                                  \
    POCKETFFT_RVV_WRITE(u1, y);                                                    \
    POCKETFFT_RVV_ADD_I(z, u, v);                                                  \
    POCKETFFT_RVV_WRITE(u2, z);                                                    \
    } while (0)
    POCKETFFT_RVV_PAIR(1, 6, c1, c2, c3, s1, s2, s3);
    POCKETFFT_RVV_PAIR(2, 5, c2, c3, c1, s2, -s3, -s1);
    POCKETFFT_RVV_PAIR(3, 4, c3, c1, c2, s3, -s1, s2);
#undef POCKETFFT_RVV_PAIR
    }
  };
struct radix8
  {
  static constexpr size_t ip = 8, lmul = 1;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T h = T(0.707106781186547524400844362104849L);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(f, 5);
    POCKETFFT_RVV_ADD(p, b, f);
    POCKETFFT_RVV_SUB(q, b, f);
    POCKETFFT_RVV_READ(d, 3);
    POCKETFFT_RVV_READ(k, 7);
    POCKETFFT_RVV_ADD(s, d, k);
    POCKETFFT_RVV_SUB(t, d, k);
    POCKETFFT_RVV_ADD(b1, p, s);
    POCKETFFT_RVV_SUB(b3, p, s);  // b3 still to be multiplied by -i
    POCKETFFT_RVV_SUB_I(u, q, t);
    POCKETFFT_RVV_ADD_I(v, q, t);
    // b5 = u*(1-i)*h ; b7 = v*(1-i)*h, the latter still to be multiplied by -i
    const vec b5r = R::mul(R::add(ur, ui, vl), h, vl), b5i = R::mul(R::sub(ui, ur, vl), h, vl);
    const vec b7r = R::mul(R::add(vr, vi, vl), h, vl), b7i = R::mul(R::sub(vi, vr, vl), h, vl);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(e, 4);
    POCKETFFT_RVV_ADD(l, a, e);
    POCKETFFT_RVV_SUB(m, a, e);
    POCKETFFT_RVV_READ(g, 2);
    POCKETFFT_RVV_READ(j, 6);
    POCKETFFT_RVV_ADD(n, g, j);
    POCKETFFT_RVV_SUB(w, g, j);
    POCKETFFT_RVV_ADD(a0, l, n);
    POCKETFFT_RVV_SUB(a2, l, n);
    POCKETFFT_RVV_SUB_I(a4, m, w);
    POCKETFFT_RVV_ADD_I(a6, m, w);
      {
      POCKETFFT_RVV_ADD(y, a0, b1);
      POCKETFFT_RVV_WRITE_FIRST(y);
      }
      {
      POCKETFFT_RVV_ADD(y, a4, b5);
      POCKETFFT_RVV_WRITE(1, y);
      }
      {
      POCKETFFT_RVV_SUB_I(y, a2, b3);
      POCKETFFT_RVV_WRITE(2, y);
      }
      {
      POCKETFFT_RVV_SUB_I(y, a6, b7);
      POCKETFFT_RVV_WRITE(3, y);
      }
      {
      POCKETFFT_RVV_SUB(y, a0, b1);
      POCKETFFT_RVV_WRITE(4, y);
      }
      {
      POCKETFFT_RVV_SUB(y, a4, b5);
      POCKETFFT_RVV_WRITE(5, y);
      }
      {
      POCKETFFT_RVV_ADD_I(y, a2, b3);
      POCKETFFT_RVV_WRITE(6, y);
      }
      {
      POCKETFFT_RVV_ADD_I(y, a6, b7);
      POCKETFFT_RVV_WRITE(7, y);
      }
    }
  };
struct radix11
  {
  static constexpr size_t ip = 11, lmul = 1;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.8412535328311811688618116489193677L),
                s1 = T(0.5406408174555975821076359543186917L),
                c2 = T(0.4154150130018864255292741492296232L),
                s2 = T(0.9096319953545183714117153830790285L),
                c3 = T(-0.1423148382732851404437926686163697L),
                s3 = T(0.9898214418809327323760920377767188L),
                c4 = T(-0.6548607339452850640569250724662936L),
                s4 = T(0.7557495743542582837740358439723444L),
                c5 = T(-0.9594929736144973898903680570663277L),
                s5 = T(0.2817325568414296977114179153466169L);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(b_, 10);
    POCKETFFT_RVV_ADD(p1, b, b_);
    POCKETFFT_RVV_SUB(d1, b, b_);
    POCKETFFT_RVV_READ(e, 2);
    POCKETFFT_RVV_READ(e_, 9);
    POCKETFFT_RVV_ADD(p2, e, e_);
    POCKETFFT_RVV_SUB(d2, e, e_);
    POCKETFFT_RVV_READ(f, 3);
    POCKETFFT_RVV_READ(f_, 8);
    POCKETFFT_RVV_ADD(p3, f, f_);
    POCKETFFT_RVV_SUB(d3, f, f_);
    POCKETFFT_RVV_READ(g, 4);
    POCKETFFT_RVV_READ(g_, 7);
    POCKETFFT_RVV_ADD(p4, g, g_);
    POCKETFFT_RVV_SUB(d4, g, g_);
    POCKETFFT_RVV_READ(k, 5);
    POCKETFFT_RVV_READ(k_, 6);
    POCKETFFT_RVV_ADD(p5, k, k_);
    POCKETFFT_RVV_SUB(d5, k, k_);
      {
      POCKETFFT_RVV_ADD(x, p1, p2);
      POCKETFFT_RVV_ADD(y, x, p3);
      POCKETFFT_RVV_ADD(z, y, p4);
      POCKETFFT_RVV_ADD(w, z, p5);
      POCKETFFT_RVV_ADD(v, a, w);
      POCKETFFT_RVV_WRITE_FIRST(v);
      }  // the order of real_radix_any
#define POCKETFFT_RVV_PAIR(u1, u2, x1, x2, x3, x4, x5, y1, y2, y3, y4, y5)                         \
  do                                                                                               \
    {                                                                                              \
    const vec ur = R::fma(                                                                         \
        R::fma(R::fma(R::fma(R::fma(ar, p1r, x1, vl), p2r, x2, vl), p3r, x3, vl), p4r, x4, vl),    \
        p5r, x5, vl);                                                                              \
    const vec ui = R::fma(                                                                         \
        R::fma(R::fma(R::fma(R::fma(ai, p1i, x1, vl), p2i, x2, vl), p3i, x3, vl), p4i, x4, vl),    \
        p5i, x5, vl);                                                                              \
    const vec vr =                                                                                 \
        R::fma(R::fma(R::fma(R::fma(R::mul(d1r, y1, vl), d2r, y2, vl), d3r, y3, vl), d4r, y4, vl), \
            d5r, y5, vl);                                                                          \
    const vec vi =                                                                                 \
        R::fma(R::fma(R::fma(R::fma(R::mul(d1i, y1, vl), d2i, y2, vl), d3i, y3, vl), d4i, y4, vl), \
            d5i, y5, vl);                                                                          \
    POCKETFFT_RVV_SUB_I(y, u, v);                                                                  \
    POCKETFFT_RVV_WRITE(u1, y);                                                                    \
    POCKETFFT_RVV_ADD_I(z, u, v);                                                                  \
    POCKETFFT_RVV_WRITE(u2, z);                                                                    \
    } while (0)
    POCKETFFT_RVV_PAIR(1, 10, c1, c2, c3, c4, c5, s1, s2, s3, s4, s5);
    POCKETFFT_RVV_PAIR(2, 9, c2, c4, c5, c3, c1, s2, s4, -s5, -s3, -s1);
    POCKETFFT_RVV_PAIR(3, 8, c3, c5, c2, c1, c4, s3, -s5, -s2, s1, s4);
    POCKETFFT_RVV_PAIR(4, 7, c4, c3, c1, c5, c2, s4, -s3, s1, s5, -s2);
    POCKETFFT_RVV_PAIR(5, 6, c5, c1, c4, c2, c3, s5, -s1, s4, -s2, s3);
#undef POCKETFFT_RVV_PAIR
    }
  };
// any odd radix: the sums and differences go to tmp (4 vectors per pair of legs), then two output
// pairs per sweep over them
template<typename T>
struct radix_any
  {
  static constexpr size_t lmul = 1;
  size_t ip;
  const T *cs;  // cs[2j], cs[2j+1] = cos, sin of 2 pi j/ip
  T *tmp;       // room for 2*(ip-1) vectors
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using vec = typename R::vec;
    const size_t vl = c.vl, h = (ip - 1) / 2;
    POCKETFFT_RVV_READ(a, 0);
    vec xr = ar, xi = ai;
    T *t = tmp;
    for (size_t j = 1; j <= h;)  // the sum of all legs in parts of 16: one running sum of similar
                                 // numbers collects errors of one sign
      {
      vec yr = R::set(T(0), vl), yi = yr;
      for (const size_t e_ = min_size(j + 15, h); j <= e_; ++j, t += 4 * vl)
        {
        POCKETFFT_RVV_READ(b, ptrdiff_t(j));
        POCKETFFT_RVV_READ(e, ptrdiff_t(ip - j));
        POCKETFFT_RVV_ADD(p, b, e);
        POCKETFFT_RVV_SUB(d, b, e);
        R::store(t, pr, vl);
        R::store(t + vl, pi, vl);
        R::store(t + 2 * vl, dr, vl);
        R::store(t + 3 * vl, di, vl);
        yr = R::add(yr, pr, vl);
        yi = R::add(yi, pi, vl);
        }
      xr = R::add(xr, yr, vl);
      xi = R::add(xi, yi, vl);
      }
    POCKETFFT_RVV_WRITE_FIRST(x);
    for (size_t u = 1; u <= h; u += 2)
      {
      const size_t w = (u < h) ? u + 1 : u;  // the last pair is computed twice when h is odd
      size_t ju = u, jw = w;
      t = tmp;
      vec p0r = ar, p0i = ai, q0r = ar, q0i = ai;
      vec sr = R::load(t, vl), si = R::load(t + vl, vl), dr = R::load(t + 2 * vl, vl),
          di = R::load(t + 3 * vl, vl);
      p0r = R::fma(p0r, sr, cs[2 * ju], vl);
      p0i = R::fma(p0i, si, cs[2 * ju], vl);
      q0r = R::fma(q0r, sr, cs[2 * jw], vl);
      q0i = R::fma(q0i, si, cs[2 * jw], vl);
      vec p1r = R::mul(dr, cs[2 * ju + 1], vl), p1i = R::mul(di, cs[2 * ju + 1], vl);
      vec q1r = R::mul(dr, cs[2 * jw + 1], vl), q1i = R::mul(di, cs[2 * jw + 1], vl);
      for (size_t j = 2; j <= h; ++j)
        {
        t += 4 * vl;
        ju += u;
        if (ju >= ip) ju -= ip;
        jw += w;
        if (jw >= ip) jw -= ip;
        sr = R::load(t, vl);
        si = R::load(t + vl, vl);
        dr = R::load(t + 2 * vl, vl);
        di = R::load(t + 3 * vl, vl);
        p0r = R::fma(p0r, sr, cs[2 * ju], vl);
        p0i = R::fma(p0i, si, cs[2 * ju], vl);
        q0r = R::fma(q0r, sr, cs[2 * jw], vl);
        q0i = R::fma(q0i, si, cs[2 * jw], vl);
        p1r = R::fma(p1r, dr, cs[2 * ju + 1], vl);
        p1i = R::fma(p1i, di, cs[2 * ju + 1], vl);
        q1r = R::fma(q1r, dr, cs[2 * jw + 1], vl);
        q1i = R::fma(q1i, di, cs[2 * jw + 1], vl);
        }
        {
        POCKETFFT_RVV_SUB_I(y, p0, p1);
        POCKETFFT_RVV_WRITE(ptrdiff_t(u), y);
        POCKETFFT_RVV_ADD_I(z, p0, p1);
        POCKETFFT_RVV_WRITE(ptrdiff_t(ip - u), z);
        }
      if (w != u)
        {
        POCKETFFT_RVV_SUB_I(y, q0, q1);
        POCKETFFT_RVV_WRITE(ptrdiff_t(w), y);
        POCKETFFT_RVV_ADD_I(z, q0, q1);
        POCKETFFT_RVV_WRITE(ptrdiff_t(ip - w), z);
        }
      }
    }
  };

#undef POCKETFFT_RVV_READ
#undef POCKETFFT_RVV_ADD
#undef POCKETFFT_RVV_SUB
#undef POCKETFFT_RVV_SUB_I
#undef POCKETFFT_RVV_ADD_I
#undef POCKETFFT_RVV_WRITE_FIRST
#undef POCKETFFT_RVV_WRITE
