// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: real transforms of odd length.

// ---- real transforms of odd length n = ip*m ----

// One pass over real numbers (radix ip = 2h+1, the largest prime factor of n), then complex
// transforms of length m for the residues k = 0 and k = h+1 .. 2h modulo ip only: the others are
// the conjugates of these. The way back is the mirror image. A butterfly of the real pass works on
// the sums and differences p, q of the legs j and ip-j and delivers u, v with
//   element k = u -+ i*v (forward) or u +- v (backward) for the pairs of outputs k, ip-k.
struct real_radix3
  {
  static constexpr size_t ip = 3;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using V = typename R::vec;
    using T = typename R::T;
    const size_t vl = c.vl;
    V p, q;
    const V a = c.first();
    c.pair(1, p, q);
    c.sum(R::add(a, p, vl));
    c.put(1, R::fms(a, p, T(0.5), vl), R::mul(q, T(0.8660254037844386467637231707529362L), vl));
    }
  };
struct real_radix5
  {
  static constexpr size_t ip = 5;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using V = typename R::vec;
    using T = typename R::T;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.3090169943749474241022934171828191L),
                s1 = T(0.9510565162951535721164393333793821L),
                c2 = T(-0.8090169943749474241022934171828191L),
                s2 = T(0.5877852522924731291687059546390728L);
    V p1, q1, p2, q2;
    const V a = c.first();
    c.pair(1, p1, q1);
    c.pair(2, p2, q2);
    c.sum(R::add(R::add(a, p1, vl), p2, vl));
    c.put(1, R::fma(R::fma(a, p1, c1, vl), p2, c2, vl), R::fma(R::mul(q1, s1, vl), q2, s2, vl));
    c.put(2, R::fma(R::fma(a, p1, c2, vl), p2, c1, vl), R::fms(R::mul(q1, s2, vl), q2, s1, vl));
    }
  };
struct real_radix7
  {
  static constexpr size_t ip = 7;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using V = typename R::vec;
    using T = typename R::T;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.6234898018587335305250048840042398L),
                s1 = T(0.7818314824680298087084445266740578L),
                c2 = T(-0.2225209339563144042889025644967948L),
                s2 = T(0.9749279121818236070181316829939312L),
                c3 = T(-0.9009688679024191262361023195074451L),
                s3 = T(0.433883739117558120475768332848359L);
    V p1, q1, p2, q2, p3, q3;
    const V a = c.first();
    c.pair(1, p1, q1);
    c.pair(2, p2, q2);
    c.pair(3, p3, q3);
    c.sum(R::add(R::add(a, p1, vl), R::add(p2, p3, vl), vl));
    c.put(1, R::fma(R::fma(R::fma(a, p1, c1, vl), p2, c2, vl), p3, c3, vl),
        R::fma(R::fma(R::mul(q1, s1, vl), q2, s2, vl), q3, s3, vl));
    c.put(2, R::fma(R::fma(R::fma(a, p1, c2, vl), p2, c3, vl), p3, c1, vl),
        R::fms(R::fms(R::mul(q1, s2, vl), q2, s3, vl), q3, s1, vl));
    c.put(3, R::fma(R::fma(R::fma(a, p1, c3, vl), p2, c1, vl), p3, c2, vl),
        R::fma(R::fms(R::mul(q1, s3, vl), q2, s1, vl), q3, s2, vl));
    }
  };
template<typename T0>
struct real_radix_any  // any odd radix; cs: roots of order ip, tmp: room for ip-1 vectors
  {
  size_t ip;
  const T0 *cs;
  T0 *tmp;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using V = typename R::vec;
    const size_t vl = c.vl, h = ip / 2;
    const V a = c.first();
    V sum = a;
    for (size_t j = 1; j <= h;)  // in parts of 16, as in radix_any
      {
      V part = R::set(T0(0), vl);
      for (const size_t e = min_size(j + 15, h); j <= e; ++j)
        {
        V p, q;
        c.pair(j, p, q);
        R::store(tmp + (2 * j - 2) * vl, p, vl);
        R::store(tmp + (2 * j - 1) * vl, q, vl);
        part = R::add(part, p, vl);
        }
      sum = R::add(sum, part, vl);
      }
    c.sum(sum);
    for (size_t k = 1; k <= h;
         k += 2)  // two pairs of outputs per sweep over the sums and differences
      {
      const size_t l = (k < h) ? k + 1 : k;  // the last pair is computed twice when h is odd
      size_t jk = k, jl = l;
      V p = R::load(tmp, vl), q = R::load(tmp + vl, vl);
      V u = R::fma(a, p, cs[2 * jk], vl), v = R::mul(q, cs[2 * jk + 1], vl),
        s = R::fma(a, p, cs[2 * jl], vl), t = R::mul(q, cs[2 * jl + 1], vl);
      for (size_t j = 2; j <= h; ++j)
        {
        jk += k;
        if (jk >= ip) jk -= ip;
        jl += l;
        if (jl >= ip) jl -= ip;
        p = R::load(tmp + (2 * j - 2) * vl, vl);
        q = R::load(tmp + (2 * j - 1) * vl, vl);
        u = R::fma(u, p, cs[2 * jk], vl);
        v = R::fma(v, q, cs[2 * jk + 1], vl);
        s = R::fma(s, p, cs[2 * jl], vl);
        t = R::fma(t, q, cs[2 * jl + 1], vl);
        }
      c.put(k, u, v);
      if (l != k) c.put(l, s, t);
      }
    }
  };
// w: exp(2 pi i r*i/n) for the residues r = h+1 .. 2h; leg b of the table and block b > 0 belong to
// r = h+b
template<typename R_>
struct real_first_io  // x: legs m apart; q: element i of block b at b + (h+1)*i
  {
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  size_t vl, h, m;
  const T *x, *w;
  T *qr, *qi;
  POCKETFFT_RVV_INLINE V first() const { return R::load(x, vl); }
  POCKETFFT_RVV_INLINE void pair(size_t j, V &p, V &q) const
    {
    const V a = R::load(x + m * j, vl), b = R::load(x + m * (2 * h + 1 - j), vl);
    p = R::add(a, b, vl);
    q = R::sub(a, b, vl);
    }
  POCKETFFT_RVV_INLINE ptrdiff_t bs() const { return ptrdiff_t((h + 1) * sizeof(T)); }
  POCKETFFT_RVV_INLINE void sum(V a) const
    {
    R::store_strided(qr, bs(), a, vl);
    R::store_strided(qi, bs(), R::set(T(0), vl), vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t k, V u, V v) const
    {
    const size_t b = h + 1 - k;  // output ip-k = u + i*v
    const V c = R::load(w + (2 * ptrdiff_t(b) - 2) * twiddle_chunk<T>(), vl),
            d = R::load(w + (2 * ptrdiff_t(b) - 1) * twiddle_chunk<T>(), vl);
    R::store_strided(qr + b, bs(), R::fma(R::mul(u, c, vl), v, d, vl), vl);
    R::store_strided(qi + b, bs(), R::fms(R::mul(v, c, vl), u, d, vl), vl);
    }
  };
template<typename R_>
struct real_last_io  // p: element i of block b at b + (h+1)*i; x: legs m apart
  {
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  size_t vl, h, m;
  const T *pr, *pi, *w;
  T *x;
  POCKETFFT_RVV_INLINE ptrdiff_t bs() const { return ptrdiff_t((h + 1) * sizeof(T)); }
  POCKETFFT_RVV_INLINE V first() const { return R::load_strided(pr, bs(), vl); }
  POCKETFFT_RVV_INLINE void pair(size_t j, V &p, V &q) const
    {
    const size_t b = h + 1 - j;
    const V r = R::load_strided(pr + b, bs(), vl), s = R::load_strided(pi + b, bs(), vl);
    const V c = R::load(w + (2 * ptrdiff_t(b) - 2) * twiddle_chunk<T>(), vl),
            d = R::load(w + (2 * ptrdiff_t(b) - 1) * twiddle_chunk<T>(), vl);
    p = R::fms(R::mul(r, c, vl), s, d, vl);
    q = R::fma(R::mul(s, c, vl), r, d, vl);
    }
  POCKETFFT_RVV_INLINE void sum(V a) const { R::store(x, a, vl); }
  POCKETFFT_RVV_INLINE void put(size_t k, V u, V v) const
    {
    R::store(x + m * k, R::add(u, v, vl), vl);
    R::store(x + m * (2 * h + 1 - k), R::sub(u, v, vl), vl);
    }
  };
template<typename R, typename T0, typename BF>
POCKETFFT_RVV_INLINE void real_first_with(
    const BF bf, size_t m, const T0 *x, T0 *qr, T0 *qi, const twiddle_table<T0> &tw)
  {
  const size_t h = bf.ip / 2, C = size_t(twiddle_chunk<T0>());
  for (size_t i = 0; i < m; i += C)
    for (size_t l = 0, vl, cnt = min_size(C, m - i); l < cnt; l += vl)
      {
      vl = R::setvl(cnt - l);
      bf.run(real_first_io<R>{
          vl, h, m, x + i + l, tw.chunk(i) + l, qr + (h + 1) * (i + l), qi + (h + 1) * (i + l)});
      }
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void real_first(
    const BF bf, size_t m, const T0 *x, T0 *qr, T0 *qi, const twiddle_table<T0> tw)
  {
  if (one_register_tw<T0>(m))
    real_first_with<vector_ops<T0, 1>>(bf, m, x, qr, qi, tw);
  else
    real_first_with<vector_ops<T0, 2>>(bf, m, x, qr, qi, tw);
  }
template<typename R, typename T0, typename BF>
POCKETFFT_RVV_INLINE void real_last_with(
    const BF bf, size_t m, const T0 *pr, const T0 *pi, T0 *x, const twiddle_table<T0> &tw)
  {
  const size_t h = bf.ip / 2, C = size_t(twiddle_chunk<T0>());
  for (size_t i = 0; i < m; i += C)
    for (size_t l = 0, vl, cnt = min_size(C, m - i); l < cnt; l += vl)
      {
      vl = R::setvl(cnt - l);
      bf.run(real_last_io<R>{
          vl, h, m, pr + (h + 1) * (i + l), pi + (h + 1) * (i + l), tw.chunk(i) + l, x + i + l});
      }
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void real_last(
    const BF bf, size_t m, const T0 *pr, const T0 *pi, T0 *x, const twiddle_table<T0> tw)
  {
  if (one_register_tw<T0>(m))
    real_last_with<vector_ops<T0, 1>>(bf, m, pr, pi, x, tw);
  else
    real_last_with<vector_ops<T0, 2>>(bf, m, pr, pi, x, tw);
  }
// The same for rows. x: one row of leg 0, the other legs leg bytes further on, lanes ls bytes
// apart. q: one row of block 0 in scratch format, the other blocks blk elements further on.
template<typename R_, typename X>
struct real_rows_io
  {
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  size_t vl, h;
  X *x;
  ptrdiff_t leg, ls;
  twiddle_shared<T> w;
  typename std::conditional<std::is_const<X>::value, T, const T>::type *q;
  ptrdiff_t blk;
  POCKETFFT_RVV_INLINE X *row(size_t j) const { return bytes_after_v<T>(x, ptrdiff_t(j) * leg); }
  };
template<typename R_, bool one>
struct real_first_row : real_rows_io<R_, const typename R_::T>  // one: all factors are 1
  {
  using B = real_rows_io<R_, const typename R_::T>;
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  using B::blk;
  using B::h;
  using B::q;
  using B::vl;
  POCKETFFT_RVV_INLINE explicit real_first_row(const B &b) : B(b) {}
  POCKETFFT_RVV_INLINE V get(size_t j) const
    {
    return B::ls == ptrdiff_t(sizeof(T)) ? R::load(B::row(j), vl)
                                         : R::load_strided(B::row(j), B::ls, vl);
    }
  POCKETFFT_RVV_INLINE V first() const { return get(0); }
  POCKETFFT_RVV_INLINE void pair(size_t j, V &p, V &d) const
    {
    const V a = get(j), b = get(2 * h + 1 - j);
    p = R::add(a, b, vl);
    d = R::sub(a, b, vl);
    }
  POCKETFFT_RVV_INLINE void sum(V a) const
    {
    R::store(q, a, vl);
    R::store(q + vl, R::set(T(0), vl), vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t k, V u, V v) const
    {
    const size_t b = h + 1 - k;
    T *o = q + ptrdiff_t(b) * blk;
    if (one)
      {
      R::store(o, u, vl);
      R::store(o + vl, v, vl);
      return;
      }
    const T c = B::w.cos(ptrdiff_t(b)), d = B::w.sin(ptrdiff_t(b));
    R::store(o, R::fma(R::mul(u, c, vl), v, d, vl), vl);
    R::store(o + vl, R::fms(R::mul(v, c, vl), u, d, vl), vl);
    }
  };
template<typename R_, bool one>
struct real_last_row : real_rows_io<R_, typename R_::T>
  {
  using B = real_rows_io<R_, typename R_::T>;
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  using B::blk;
  using B::h;
  using B::q;
  using B::vl;
  POCKETFFT_RVV_INLINE explicit real_last_row(const B &b) : B(b) {}
  POCKETFFT_RVV_INLINE void set(size_t j, V a) const
    {
    if (B::ls == ptrdiff_t(sizeof(T)))
      R::store(B::row(j), a, vl);
    else
      R::store_strided(B::row(j), B::ls, a, vl);
    }
  POCKETFFT_RVV_INLINE V first() const { return R::load(q, vl); }
  POCKETFFT_RVV_INLINE void pair(size_t j, V &p, V &d) const
    {
    const size_t b = h + 1 - j;
    const T *o = q + ptrdiff_t(b) * blk;
    const V r = R::load(o, vl), s = R::load(o + vl, vl);
    if (one)
      {
      p = r;
      d = s;
      return;
      }
    const T c = B::w.cos(ptrdiff_t(b)), t = B::w.sin(ptrdiff_t(b));
    p = R::fms(R::mul(r, c, vl), s, t, vl);
    d = R::fma(R::mul(s, c, vl), r, t, vl);
    }
  POCKETFFT_RVV_INLINE void sum(V a) const { set(0, a); }
  POCKETFFT_RVV_INLINE void put(size_t k, V u, V v) const
    {
    set(k, R::add(u, v, vl));
    set(2 * h + 1 - k, R::sub(u, v, vl));
    }
  };
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void real_first_rows(const BF bf, size_t m, const T0 *x, ptrdiff_t is,
    ptrdiff_t ls, T0 *q, size_t lanes, const twiddle_table<T0> tw)
  {
  using R = vector_ops<T0, 1>;
  for (size_t i = 0; i < m; ++i, x = bytes_after_v<T0>(x, is), q += 2 * lanes)
    for (size_t l = 0, vl; l < lanes; l += vl)
      {
      vl = R::setvl(lanes - l);
      const real_rows_io<R, const T0> c{vl, bf.ip / 2, bytes_after_v<T0>(x, ptrdiff_t(l) * ls),
          ptrdiff_t(m) * is, ls, tw.at(i), q + 2 * l, ptrdiff_t(2 * m * lanes)};
      if (i == 0)
        bf.run(real_first_row<R, true>(c));
      else
        bf.run(real_first_row<R, false>(c));
      }
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void real_last_rows(const BF bf, size_t m, const T0 *q,
    typename complex_plan<T0>::row_index k, T0 *x, ptrdiff_t os, ptrdiff_t ls, size_t lanes,
    const twiddle_table<T0> tw)
  {
  using R = vector_ops<T0, 1>;
  for (size_t i = 0; i < m; ++i, x = bytes_after_v<T0>(x, os), k.up())
    {
    const T0 *const row = q + 2 * k.row() * lanes;
    for (size_t l = 0, vl; l < lanes; l += vl)
      {
      vl = R::setvl(lanes - l);
      const real_rows_io<R, T0> c{vl, bf.ip / 2, bytes_after_v<T0>(x, ptrdiff_t(l) * ls),
          ptrdiff_t(m) * os, ls, tw.at(i), row + 2 * l, ptrdiff_t(2 * m * lanes)};
      if (i == 0)
        bf.run(real_last_row<R, true>(c));
      else
        bf.run(real_last_row<R, false>(c));
      }
    }
  }
#define POCKETFFT_RVV_FOR_REAL_RADIX(ip_, gen_, fn_, ...) \
  do                                                      \
    switch (ip_)                                          \
      {                                                   \
    case 3: fn_(real_radix3(), __VA_ARGS__); break;       \
    case 5: fn_(real_radix5(), __VA_ARGS__); break;       \
    case 7: fn_(real_radix7(), __VA_ARGS__); break;       \
    default: fn_(gen_, __VA_ARGS__);                      \
      }                                                   \
    while (0)
// (yr, yi)[k*ys] = (g*xr, gi*xi)[k*xs]
template<typename T0>
POCKETFFT_RVV_TARGET void copy_scaled(
    const T0 *xr, const T0 *xi, ptrdiff_t xs, T0 *yr, T0 *yi, ptrdiff_t ys, size_t cnt, T0 g, T0 gi)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t bx = xs * ptrdiff_t(sizeof(T0)), by = ys * ptrdiff_t(sizeof(T0));
  for (size_t k = 0, vl; k < cnt; k += vl)
    {
    vl = R::setvl(cnt - k);
    const auto a = R::mul(R::load_strided(xr + ptrdiff_t(k) * xs, bx, vl), g, vl),
               b = R::mul(R::load_strided(xi + ptrdiff_t(k) * xs, bx, vl), gi, vl);
    R::store_strided(yr + ptrdiff_t(k) * ys, by, a, vl);
    R::store_strided(yi + ptrdiff_t(k) * ys, by, b, vl);
    }
  }
template<typename T0>
class real_odd_plan
  {
  private:
  size_t n, ip, m, h, d;
  complex_plan<T0> c;  // h+1 transforms of length m
  arr<T0> w, cs;
  twiddle_table<T0> tw() const { return {w.data(), h}; }

  public:
  // n odd; p: its largest prime factor, or 1
  real_odd_plan(size_t length, size_t p)
      : n(length),
        ip(p),
        m(n / ip),
        h(ip / 2),
        d(scratch_distance<T0>((h + 1) * m)),
        c(m, h + 1),
        w(m > 1 ? twiddle_table<T0>::size(h, m) : 0),
        cs(ip > 7 ? 2 * ip : 0)
    {
    if (ip > 7) roots_of_unity(cs.data(), ip, ip - 1);  // as in POCKETFFT_RVV_FOR_REAL_RADIX
    if (m > 1) pass_twiddles(w.data(), n, h + 1, ip, m);
    }

  // ---- one line, n not prime. s: scratch_size() elements ----

  size_t scratch_size() const
    {
    return 4 * d + std::max(c.line_scratch(), 4 * h * lanes_per_register<T0>());
    }
  // interleaved result X[k] at x+2*k for 0 < k < n/2, X[0] (real) in x0
  void forward(const T0 *in, T0 *x, T0 &x0, T0 fct, bool cj, T0 *s) const
    {
    T0 *const b[2] = {s, s + 2 * d}, *tmp = s + 4 * d;
    const T0 gi = cj ? -fct : fct;
    const real_radix_any<T0> g{ip, cs.data(), tmp};
    POCKETFFT_RVV_FOR_REAL_RADIX(ip, g, real_first, m, in, s, s + d, tw());
    const T0 *z = b[c.transform_line({nullptr, s, s + d}, 1, nullptr, T0(1), true, b, d, tmp)];
    const ptrdiff_t zs = ptrdiff_t(h + 1), xs = ptrdiff_t(2 * ip);
    x0 = z[0] * fct;
    copy_scaled(z + zs, z + d + zs, zs, x + xs, x + xs + 1, xs, m / 2, fct, gi);
    for (size_t r = h + 1; r < ip; ++r)  // element j is X[r + ip*j]
      {
      const T0 *y = z + (r - h), *u = y + m / 2 * (h + 1);
      T0 *p = x + 2 * r, *q = x + 2 * (ip * (m - 1 - m / 2) + ip - r);
      copy_scaled(y, y + d, zs, p, p + 1, xs, m / 2, fct, gi);
      copy_scaled(
          u, u + d, zs, q, q + 1, -xs, m - m / 2, fct, -gi);  // beyond n/2: X[n-k] = conj X[k]
      }
    }
  // the unnormalized backward transform; x may overlap with out
  void backward(const T0 *x, T0 x0, T0 *out, T0 fct, bool cj, T0 *s) const
    {
    T0 *const b[2] = {s, s + 2 * d}, *tmp = s + 4 * d;
    const T0 f2 = 2 * fct;
    const ptrdiff_t xs = ptrdiff_t(2 * ip);
    s[0] = x0 * fct;
    s[d] = T0(0);
    const size_t L = h + 1;
    const ptrdiff_t ys = ptrdiff_t(L);
    copy_scaled(x + xs, x + xs + 1, xs, s + L, s + d + L, ys, m / 2, fct, cj ? -fct : fct);
    copy_scaled(x + ptrdiff_t(m / 2) * xs, x + ptrdiff_t(m / 2) * xs + 1, -xs, s + L * (m - m / 2),
        s + d + L * (m - m / 2), ys, m / 2, fct, cj ? fct : -fct);
    for (size_t r = h + 1; r < ip; ++r)
      {
      const T0 *p = x + 2 * r, *q = x + 2 * (ip * (m - 1 - m / 2) + ip - r);
      T0 *y = s + (r - h), *u = y + L * (m / 2);
      copy_scaled(p, p + 1, xs, y, y + d, ys, m / 2, f2, cj ? -f2 : f2);
      copy_scaled(q, q + 1, -xs, u, u + d, ys, m - m / 2, f2, cj ? f2 : -f2);
      }
    const T0 *z = b[c.transform_line({nullptr, s, s + d}, 1, nullptr, T0(1), false, b, d, tmp)];
    const real_radix_any<T0> g{ip, cs.data(), tmp};
    POCKETFFT_RVV_FOR_REAL_RADIX(ip, g, real_last, m, z, z + d, out, tw());
    }

  // ---- lines side by side, as in real_even_plan ----

  size_t row_count() const { return (h + 1) * m; }
  size_t rows_scratch(size_t lanes) const
    {
    return 2 * row_count() * lanes + std::max(c.line_scratch(), 2 * h * lanes_per_register<T0>());
    }

  private:
  // Element j of block b is X[r + ip*j], r = 0 or h+b, or the conjugate of X[n-r-ip*j]: what f(row
  // of X, row of scratch memory, sign) needs
  template<typename F>
  void each_row(size_t b, const F &f) const
    {
    const size_t r = b == 0 ? 0 : h + b;
    for (size_t j = 0; j < m; ++j)
      {
      const size_t k = r + ip * j;
      if (2 * k < n)
        f(k, j, false);
      else
        f(n - k, j, true);
      }
    }

  public:
  template<typename Sp>
  void forward_rows(const T0 *in, ptrdiff_t is, ptrdiff_t li, const Sp &sp, size_t lanes, T0 fct,
      bool cj, T0 *s) const
    {
    T0 *const tmp = s + 2 * row_count() * lanes;
    const real_radix_any<T0> g{ip, cs.data(), tmp};
    POCKETFFT_RVV_FOR_REAL_RADIX(ip, g, real_first_rows, m, in, is, li, s, lanes, tw());
    for (size_t b = 0; b <= h; ++b, s += 2 * m * lanes)
      {
      c.transform_rows_in_place(s, lanes, true, tmp);
      typename complex_plan<T0>::row_index a(c, 0);
      each_row(b,
          [&](size_t k, size_t, bool conj)
          {
            if ((b > 0) || !conj)
              write_complex_row(sp(k), s + 2 * a.row() * lanes, lanes, fct,
                  k == 0             ? T0(0)
                      : (conj != cj) ? -fct
                                     : fct);
            a.up();
          });
      }
    }
  template<typename Sp>
  void backward_rows(
      const Sp &sp, T0 *out, ptrdiff_t os, ptrdiff_t lo, size_t lanes, T0 fct, bool cj, T0 *s) const
    {
    T0 *const tmp = s + 2 * row_count() * lanes, *q = s;
    for (size_t b = 0; b <= h; ++b, q += 2 * m * lanes)
      {
      const T0 f = b == 0 ? fct : 2 * fct;
      each_row(b,
          [&](size_t k, size_t j, bool conj) {
            read_complex_row(sp(k), q + 2 * j * lanes, lanes, f,
                k == 0             ? T0(0)
                    : (conj != cj) ? -f
                                   : f);
          });
      c.transform_rows_in_place(q, lanes, false, tmp);
      }
    const real_radix_any<T0> g{ip, cs.data(), tmp};
    POCKETFFT_RVV_FOR_REAL_RADIX(ip, g, real_last_rows, m, s,
        typename complex_plan<T0>::row_index(c, 0), out, os, lo, lanes, tw());
    }
  };

#undef POCKETFFT_RVV_FOR_REAL_RADIX
