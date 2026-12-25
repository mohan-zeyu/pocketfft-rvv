// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: real transforms of even length.

// ---- real transforms of even length ----

// The transform Z of a + i*b, where a and b are the even and the odd elements of the line and m =
// n/2, contains those of a and b:
//   2 A[k] = Z[k] + conj Z[m-k],   2 i B[k] = Z[k] - conj Z[m-k];   back: Z[k] = A[k] + i B[k],
//   Z[m-k] = conj A[k] + i conj B[k],
// and with w = exp(-2 pi i/n)   X[k] = A[k] + w^k B[k],   X[m-k] = conj(A[k] - w^k B[k]).
// cj: conjugate the spectrum. (c, s) = conj w^k; g is a factor.
template<typename R, bool cj>
struct spectrum_pair
  {
  using V = typename R::vec;
  using T = typename R::T;
  // Z[k], Z[m-k] -> (x, y) = X[k], X[m-k] times 2g; Tw is a vector or a number
  template<typename Tw>
  static POCKETFFT_RVV_INLINE void post(V &zr, V &zi, V &yr, V &yi, Tw c, Tw s, T g, size_t vl)
    {
    V ar = R::add(zr, yr, vl), ai = cj ? R::sub(yi, zi, vl) : R::sub(zi, yi, vl),
      br = R::add(zi, yi, vl), bi = R::sub(yr, zr, vl);
    const V tr = R::fma(R::mul(br, c, vl), bi, s, vl),
            ti = cj ? R::fms(R::mul(br, s, vl), bi, c, vl) : R::fms(R::mul(bi, c, vl), br, s, vl);
    ar = R::mul(ar, g, vl);
    ai = R::mul(ai, g, vl);
    zr = R::fma(ar, tr, g, vl);
    zi = R::fma(ai, ti, g, vl);
    yr = R::fms(ar, tr, g, vl);
    yi = R::fmsr(ai, ti, g, vl);
    }
  // (x, y) = X[k], X[m-k] -> Z[k], Z[m-k] (times 1, for the transform without a factor)
  template<typename Tw>
  static POCKETFFT_RVV_INLINE void pre(V &xr, V &xi, V &yr, V &yi, Tw c, Tw s, size_t vl)
    {
    const V ar = R::add(xr, yr, vl), ai = cj ? R::sub(yi, xi, vl) : R::sub(xi, yi, vl),
            dr = R::sub(xr, yr, vl), di = R::add(xi, yi, vl);
    const V br = cj ? R::fma(R::mul(dr, c, vl), di, s, vl) : R::fms(R::mul(dr, c, vl), di, s, vl);
    const V bi = cj ? R::fms(R::mul(dr, s, vl), di, c, vl) : R::fma(R::mul(dr, s, vl), di, c, vl);
    xr = R::sub(ar, bi, vl);
    xi = R::add(ai, br, vl);
    yr = R::add(ar, bi, vl);
    yi = R::sub(br, ai, vl);
    }
  };

// ---- a line of even length: Z in split format, X interleaved, 0 < k <= m/2 ----

template<typename T0, typename Cj>
POCKETFFT_RVV_TARGET void spectrum_from_half(
    Cj, size_t m, const T0 *zr, const T0 *zi, T0 *x, const T0 *c, const T0 *s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, e = m / 2; k <= e; k += vl)
    {
    vl = R::setvl(e + 1 - k);
    auto ar = R::load(zr + k, vl), ai = R::load(zi + k, vl),
         br = R::load_strided(zr + m - k, back, vl), bi = R::load_strided(zi + m - k, back, vl);
    spectrum_pair<R, Cj::value>::post(
        ar, ai, br, bi, R::load(c + k, vl), R::load(s + k, vl), g, vl);
    R::store_strided(x + 2 * (m - k), 2 * back, br, vl);
    R::store_strided(x + 2 * (m - k) + 1, 2 * back, bi, vl);
    R::store_interleaved(x + 2 * k, ar, ai, vl);
    }
  }
template<typename T0, typename Cj>
POCKETFFT_RVV_TARGET void half_from_spectrum(
    Cj, size_t m, const T0 *x, T0 *zr, T0 *zi, const T0 *c, const T0 *s)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, e = m / 2; k <= e; k += vl)
    {
    vl = R::setvl(e + 1 - k);
    const auto a = R::load_interleaved(x + 2 * k, vl);
    auto ar = R::get0(a), ai = R::get1(a), br = R::load_strided(x + 2 * (m - k), 2 * back, vl),
         bi = R::load_strided(x + 2 * (m - k) + 1, 2 * back, vl);
    spectrum_pair<R, Cj::value>::pre(ar, ai, br, bi, R::load(c + k, vl), R::load(s + k, vl), vl);
    R::store_strided(zr + m - k, back, br, vl);
    R::store_strided(zi + m - k, back, bi, vl);
    R::store(zr + k, ar, vl);
    R::store(zi + k, ai, vl);
    }
  }

// ---- the same for rows; z and y are rows in scratch format ----

template<typename T0>
struct complex_rows
  {
  T0 *p;
  ptrdiff_t st, ls;  // bytes from row to row, from lane to lane
  complex_row<T0> operator()(size_t k) const { return {bytes_after<T0>(p, ptrdiff_t(k) * st), ls}; }
  };
// Two rows of real numbers a, b in place of a row of complex numbers z, for the transforms with
// real results:
//   a = ca*re(z) + sa*im(z), b = sb*re(z) - cb*im(z)   (put),      z = ca*a + sa*b + i(sb*a - cb*b)
//   (get)
template<typename T0>
struct real_row_pair
  {
  T0 *a, *b;
  ptrdiff_t ls;
  T0 ca, sa, cb, sb;
  template<typename R>
  static POCKETFFT_RVV_INLINE typename R::vec ld(const T0 *p, ptrdiff_t l, ptrdiff_t ls, size_t vl)
    {
    return ls == ptrdiff_t(sizeof(T0)) ? R::load(p + l, vl)
                                       : R::load_strided(bytes_after_v<T0>(p, l * ls), ls, vl);
    }
  template<typename R>
  static POCKETFFT_RVV_INLINE void sto(
      T0 *p, ptrdiff_t l, ptrdiff_t ls, typename R::vec v, size_t vl)
    {
    if (ls == ptrdiff_t(sizeof(T0)))
      R::store(p + l, v, vl);
    else
      R::store_strided(bytes_after_v<T0>(p, l * ls), ls, v, vl);
    }
  // b first: if both are the same row, that is a
  template<typename R>
  POCKETFFT_RVV_INLINE void put(size_t l, typename R::vec x, typename R::vec y, size_t vl) const
    {
    sto<R>(b, ptrdiff_t(l), ls, R::fms(R::mul(x, sb, vl), y, cb, vl), vl);
    sto<R>(a, ptrdiff_t(l), ls, R::fma(R::mul(x, ca, vl), y, sa, vl), vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(size_t l, typename R::vec &x, typename R::vec &y, size_t vl) const
    {
    const typename R::vec p = ld<R>(a, ptrdiff_t(l), ls, vl), q = ld<R>(b, ptrdiff_t(l), ls, vl);
    x = R::fma(R::mul(p, ca, vl), q, sa, vl);
    y = R::fms(R::mul(p, sb, vl), q, cb, vl);
    }
  };
template<typename T0, typename Cj, typename X>
POCKETFFT_RVV_TARGET void spectrum_from_half_row(
    Cj, const T0 *z, const T0 *y, const X xk, const X xm, size_t lanes, T0 c, T0 s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    auto ar = R::load(z + 2 * l, vl), ai = R::load(z + 2 * l + vl, vl), br = R::load(y + 2 * l, vl),
         bi = R::load(y + 2 * l + vl, vl);
    spectrum_pair<R, Cj::value>::post(ar, ai, br, bi, c, s, g, vl);
    xk.template put<R>(l, ar, ai, vl);
    xm.template put<R>(l, br, bi, vl);
    }
  }
// X[0] and X[m], which are real, from Z[0], in the way of real_even_plan::forward for one line
template<typename T0, typename X>
POCKETFFT_RVV_TARGET void spectrum_from_half_row0(
    const T0 *z, const X a, const X b, size_t lanes, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const V p = R::load(z + 2 * l, vl), q = R::load(z + 2 * l + vl, vl), o = R::set(T0(0), vl);
    a.template put<R>(l, R::mul(R::add(p, q, vl), g, vl), o, vl);
    b.template put<R>(l, R::mul(R::sub(p, q, vl), g, vl), o, vl);
    }
  }
template<typename T0, typename Cj, typename X>
POCKETFFT_RVV_TARGET void half_from_spectrum_row(
    Cj, const X xk, const X xm, T0 *z, T0 *y, size_t lanes, T0 c, T0 s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V ar, ai, br, bi;
    xk.template get<R>(l, ar, ai, vl);
    xm.template get<R>(l, br, bi, vl);
    ar = R::mul(ar, g, vl);
    ai = R::mul(ai, g, vl);
    br = R::mul(br, g, vl);
    bi = R::mul(bi, g, vl);
    spectrum_pair<R, Cj::value>::pre(ar, ai, br, bi, c, s, vl);
    R::store(z + 2 * l, ar, vl);
    R::store(z + 2 * l + vl, ai, vl);
    R::store(y + 2 * l, br, vl);
    R::store(y + 2 * l + vl, bi, vl);
    }
  }
// Z[0] from X[0] and X[m], which are real
template<typename T0, typename X>
POCKETFFT_RVV_TARGET void half_from_spectrum_row0(const X a, const X b, T0 *z, size_t lanes, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V p, q, o;
    a.template get<R>(l, p, o, vl);
    b.template get<R>(l, q, o, vl);
    p = R::mul(p, g, vl);
    q = R::mul(q, g, vl);
    R::store(z + 2 * l, R::add(p, q, vl), vl);
    R::store(z + 2 * l + vl, R::sub(p, q, vl), vl);
    }
  }
// a row of complex numbers outside <-> scratch format; factors fr and fi for the re and im parts
template<typename T0, typename X>
POCKETFFT_RVV_TARGET void read_complex_row(const X x, T0 *z, size_t lanes, T0 fr, T0 fi)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V a, b;
    x.template get<R>(l, a, b, vl);
    R::store(z + 2 * l, R::mul(a, fr, vl), vl);
    R::store(z + 2 * l + vl, R::mul(b, fi, vl), vl);
    }
  }
// rows of re and im parts, lanes ls bytes apart <-> scratch format
template<typename T0>
POCKETFFT_RVV_TARGET void gather_row(T0 *z, const T0 *r, const T0 *i, ptrdiff_t ls, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t o = ptrdiff_t(l) * ls;
    R::store(z + 2 * l, R::load_strided(bytes_after_v<T0>(r, o), ls, vl), vl);
    R::store(z + 2 * l + vl, R::load_strided(bytes_after_v<T0>(i, o), ls, vl), vl);
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET void scatter_row(T0 *r, T0 *i, ptrdiff_t ls, const T0 *z, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t o = ptrdiff_t(l) * ls;
    R::store_strided(bytes_after_v<T0>(r, o), ls, R::load(z + 2 * l, vl), vl);
    R::store_strided(bytes_after_v<T0>(i, o), ls, R::load(z + 2 * l + vl, vl), vl);
    }
  }

template<typename T0>
class real_even_plan
  {
  private:
  size_t n, m;  // m = n/2
  complex_line_plan<T0> l;
  complex_plan<T0> r;  // complex transforms of length m: for single lines or for rows only, the
                       // other one is empty
  arr<T0> tw;          // cos and then sin of 2 pi k/n, 0 <= k <= m/2

  public:
  // n even. line: for single lines, too
  real_even_plan(size_t length, bool line)
      : n(length), m(n / 2), l(line ? m : 0), r(line ? 0 : m, 1, true), tw(2 * (m / 2 + 1))
    {
    const size_t cnt = m / 2 + 1;
    root_table(tw.data(), size_t(twiddle_chunk<T0>()), 0, cnt, n, 1, 2, cnt);
    }

  // ---- one line. s: scratch_size() elements ----

  size_t scratch_size() const { return l.scratch_size(); }
  // interleaved result X[k] at x+2*k for 0 < k < n/2; the real numbers X[0] and X[n/2] go to x0 and
  // xm
  void forward(const T0 *in, T0 *x, T0 &x0, T0 &xm, T0 fct, bool cj, T0 *s) const
    {
    const T0 *z = l.transform({in, nullptr, nullptr}, nullptr, T0(1), true, s),
             *zi = z + l.im_distance(), *w = tw.data();
    const T0 p = z[0], q = zi[0], g = fct * T0(0.5);
    if (cj)
      spectrum_from_half(yes(), m, z, zi, x, w, w + m / 2 + 1, g);
    else
      spectrum_from_half(no(), m, z, zi, x, w, w + m / 2 + 1, g);
    x0 = (p + q) * fct;
    xm = (p - q) * fct;
    }
  // the unnormalized backward transform to consecutive real numbers; x may overlap with out
  void backward(const T0 *x, T0 x0, T0 xm, T0 *out, T0 fct, bool cj, T0 *s) const
    {
    const T0 *w = tw.data();
    T0 *si = s + l.im_distance();
    if (cj)
      half_from_spectrum(yes(), m, x, s, si, w, w + m / 2 + 1);
    else
      half_from_spectrum(no(), m, x, s, si, w, w + m / 2 + 1);
    s[0] = x0 + xm;
    si[0] = x0 - xm;
    l.transform({nullptr, s, si}, out, fct, false, s);
    }

  // ---- lines side by side: lane l of element j is at in + j*is + l*li, the same for out (strides
  // in bytes); sp(k): row k of the ----

  // spectrum, see complex_rows
  const complex_plan<T0> *rows_plan() const
    {
    return l.empty() ? &r : l.rows_plan();
    }  // null: not possible with this plan
  size_t rows_scratch(size_t lanes) const { return rows_plan()->rows_scratch(lanes); }
  template<typename Sp>
  void forward_rows(const T0 *in, ptrdiff_t is, ptrdiff_t li, const Sp &sp, size_t lanes, T0 fct,
      bool cj, T0 *s) const
    {
    const complex_plan<T0> &c = *rows_plan();
    const ptrdiff_t T = sizeof(T0);
    if ((li == T) && (is % T == 0))
      c.transform_rows_from_split(in, bytes_after<T0>(in, is), 2 * is / T, lanes, s);
    else
      {
      for (size_t j = 0; j < m; ++j)
        gather_row(s + 2 * j * lanes, bytes_after<T0>(in, ptrdiff_t(2 * j) * is),
            bytes_after<T0>(in, ptrdiff_t(2 * j + 1) * is), li, lanes);
      c.transform_rows_in_place(s, lanes, true, s + 2 * m * lanes);
      }
    typename complex_plan<T0>::row_index a(c, 0), b(c, 0);
    const T0 g = fct * T0(0.5), *w = tw.data(), *v = w + m / 2 + 1;
    spectrum_from_half_row0(s, sp(0), sp(m), lanes, fct);
    for (size_t k = 1; k <= m / 2; ++k)
      {
      a.up();
      b.down();
      const T0 *z = s + 2 * a.row() * lanes, *y = s + 2 * b.row() * lanes;
      if (cj)
        spectrum_from_half_row(yes(), z, y, sp(k), sp(m - k), lanes, w[k], v[k], g);
      else
        spectrum_from_half_row(no(), z, y, sp(k), sp(m - k), lanes, w[k], v[k], g);
      }
    }
  template<typename Sp>
  void backward_rows(
      const Sp &sp, T0 *out, ptrdiff_t os, ptrdiff_t lo, size_t lanes, T0 fct, bool cj, T0 *s) const
    {
    const complex_plan<T0> &c = *rows_plan();
    const ptrdiff_t T = sizeof(T0);
    const T0 *w = tw.data(), *v = w + m / 2 + 1;
    for (size_t k = 0; k <= m / 2; ++k)
      {
      T0 *z = s + 2 * k * lanes, *y = s + 2 * (m - k) * lanes;
      if (k == 0)
        half_from_spectrum_row0(sp(k), sp(m - k), z, lanes, fct);
      else if (cj)
        half_from_spectrum_row(yes(), sp(k), sp(m - k), z, y, lanes, w[k], v[k], fct);
      else
        half_from_spectrum_row(no(), sp(k), sp(m - k), z, y, lanes, w[k], v[k], fct);
      }
    if ((lo == T) && (os % T == 0))
      {
      c.transform_rows_to_split(s, lanes, out, bytes_after<T0>(out, os), 2 * os / T);
      return;
      }
    c.transform_rows_in_place(s, lanes, false, s + 2 * m * lanes);
    typename complex_plan<T0>::row_index a(c, 0);
    for (size_t j = 0; j < m; ++j, a.up())
      scatter_row(bytes_after<T0>(out, ptrdiff_t(2 * j) * os),
          bytes_after<T0>(out, ptrdiff_t(2 * j + 1) * os), lo, s + 2 * a.row() * lanes, lanes);
    }
  };
