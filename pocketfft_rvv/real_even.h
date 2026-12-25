// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: real transforms of even length, by a complex transform of half the
// length and one more pass over its result.
//
// With m = n/2, a line x is read as m complex numbers z[j] = x[2j] + i x[2j+1]. If A and B are the
// spectra of the even and of the odd elements, that of z is Z = A + i B. Spectra of real numbers
// have A[m-k] = conj A[k], and that separates the two:
//   2 A[k] = Z[k] + conj Z[m-k],    2 i B[k] = Z[k] - conj Z[m-k].
// Combined, they are the spectrum X of the line; with w = exp(-2 pi i/n)
//   X[k] = A[k] + w^k B[k],         X[m-k] = conj(A[k] - w^k B[k]).
// The way back begins with the inverse of this pass, which leads from X to
//   Z[k] = A[k] + i B[k],           Z[m-k] = conj A[k] + i conj B[k].

// The pass for a pair of elements k and m-k, in registers. (c, s) = conj w^k, as vectors or as
// numbers. conjugate: the spectrum is conj X instead of X.
template<typename R, bool conjugate>
struct spectrum_pair
  {
  using V = typename R::vec;
  using T = typename R::T;

  // before: Z[k] in x and Z[m-k] in y; after: 2 g X[k] in x and 2 g X[m-k] in y
  template<typename Factor>
  static POCKETFFT_RVV_INLINE void from_half(
      V &xr, V &xi, V &yr, V &yi, Factor c, Factor s, T g, size_t vl)
    {
    // a = 2 A[k], b = 2 B[k], t = w^k b; with the other sign of ai and ti if conjugate
    V ar = R::add(xr, yr, vl), ai = conjugate ? R::sub(yi, xi, vl) : R::sub(xi, yi, vl);
    const V br = R::add(xi, yi, vl), bi = R::sub(yr, xr, vl);
    const V tr = R::fma(R::mul(br, c, vl), bi, s, vl);
    const V ti =
        conjugate ? R::fms(R::mul(br, s, vl), bi, c, vl) : R::fms(R::mul(bi, c, vl), br, s, vl);
    ar = R::mul(ar, g, vl);
    ai = R::mul(ai, g, vl);
    xr = R::fma(ar, tr, g, vl);
    xi = R::fma(ai, ti, g, vl);
    yr = R::fms(ar, tr, g, vl);
    yi = R::fmsr(ai, ti, g, vl);
    }

  // before: X[k] in x and X[m-k] in y; after: 2 Z[k] in x and 2 Z[m-k] in y, which is what the
  // transform without a factor needs
  template<typename Factor>
  static POCKETFFT_RVV_INLINE void to_half(
      V &xr, V &xi, V &yr, V &yi, Factor c, Factor s, size_t vl)
    {
    // a = 2 A[k], t = w^k b, b = 2 B[k]; with the other sign of ti on the way in if conjugate
    const V ar = R::add(xr, yr, vl), ai = conjugate ? R::sub(yi, xi, vl) : R::sub(xi, yi, vl);
    const V tr = R::sub(xr, yr, vl), ti = R::add(xi, yi, vl);
    const V br =
        conjugate ? R::fma(R::mul(tr, c, vl), ti, s, vl) : R::fms(R::mul(tr, c, vl), ti, s, vl);
    const V bi =
        conjugate ? R::fms(R::mul(tr, s, vl), ti, c, vl) : R::fma(R::mul(tr, s, vl), ti, c, vl);
    xr = R::sub(ar, bi, vl);
    xi = R::add(ai, br, vl);
    yr = R::add(ar, bi, vl);
    yi = R::sub(br, ai, vl);
    }
  };

// ---- the pass for one line ----

// Z in split format <-> X interleaved, for 0 < k < m; c[k] and s[k] are cos and sin of 2 pi k/n.
// g: half of the factor of the transform. For k = m/2 the pair is one element; both stores write
// it.
template<bool conjugate, typename T0>
POCKETFFT_RVV_TARGET void spectrum_from_half(
    size_t m, const T0 *zr, const T0 *zi, T0 *x, const T0 *c, const T0 *s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = m / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    auto xr = R::load(zr + k, vl), xi = R::load(zi + k, vl);
    auto yr = R::load_strided(zr + m - k, back, vl), yi = R::load_strided(zi + m - k, back, vl);
    spectrum_pair<R, conjugate>::from_half(
        xr, xi, yr, yi, R::load(c + k, vl), R::load(s + k, vl), g, vl);
    R::store_strided(x + 2 * (m - k), 2 * back, yr, vl);
    R::store_strided(x + 2 * (m - k) + 1, 2 * back, yi, vl);
    R::store_interleaved(x + 2 * k, xr, xi, vl);
    }
  }
template<bool conjugate, typename T0>
POCKETFFT_RVV_TARGET void half_from_spectrum(
    size_t m, const T0 *x, T0 *zr, T0 *zi, const T0 *c, const T0 *s)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = m / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    const auto xk = R::load_interleaved(x + 2 * k, vl);
    auto xr = R::get0(xk), xi = R::get1(xk);
    auto yr = R::load_strided(x + 2 * (m - k), 2 * back, vl),
         yi = R::load_strided(x + 2 * (m - k) + 1, 2 * back, vl);
    spectrum_pair<R, conjugate>::to_half(
        xr, xi, yr, yi, R::load(c + k, vl), R::load(s + k, vl), vl);
    R::store_strided(zr + m - k, back, yr, vl);
    R::store_strided(zi + m - k, back, yi, vl);
    R::store(zr + k, xr, vl);
    R::store(zi + k, xi, vl);
    }
  }

// ---- the pass for lines in lock step ----

// Rows k and m-k of the half transform, packed at zk and zmk <-> rows k and m-k of the spectrum.
// (c, s) = cos, sin of 2 pi k/n
template<bool conjugate, typename T0, typename Row>
POCKETFFT_RVV_TARGET void spectrum_from_half_row(
    const T0 *zk, const T0 *zmk, const Row xk, const Row xmk, size_t lanes, T0 c, T0 s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V xr, xi, yr, yi;
    load_packed<R>(zk, l, xr, xi, vl);
    load_packed<R>(zmk, l, yr, yi, vl);
    spectrum_pair<R, conjugate>::from_half(xr, xi, yr, yi, c, s, g, vl);
    xk.template put<R>(l, xr, xi, vl);
    xmk.template put<R>(l, yr, yi, vl);
    }
  }
template<bool conjugate, typename T0, typename Row>
POCKETFFT_RVV_TARGET void half_from_spectrum_row(
    const Row xk, const Row xmk, T0 *zk, T0 *zmk, size_t lanes, T0 c, T0 s, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V xr, xi, yr, yi;
    xk.template get<R>(l, xr, xi, vl);
    xmk.template get<R>(l, yr, yi, vl);
    xr = R::mul(xr, fct, vl);
    xi = R::mul(xi, fct, vl);
    yr = R::mul(yr, fct, vl);
    yi = R::mul(yi, fct, vl);
    spectrum_pair<R, conjugate>::to_half(xr, xi, yr, yi, c, s, vl);
    store_packed<R>(zk, l, xr, xi, vl);
    store_packed<R>(zmk, l, yr, yi, vl);
    }
  }

// The same for k = 0: X[0] and X[m] are real, the sum and the difference of the two parts of Z[0].
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET void spectrum_from_half_row0(
    const T0 *z0, const Row x0, const Row xm, size_t lanes, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const V zero = R::set(T0(0), vl);
    V zr, zi;
    load_packed<R>(z0, l, zr, zi, vl);
    x0.template put<R>(l, R::mul(R::add(zr, zi, vl), fct, vl), zero, vl);
    xm.template put<R>(l, R::mul(R::sub(zr, zi, vl), fct, vl), zero, vl);
    }
  }
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET void half_from_spectrum_row0(
    const Row x0, const Row xm, T0 *z0, size_t lanes, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V a, b, unused;
    x0.template get<R>(l, a, unused, vl);
    xm.template get<R>(l, b, unused, vl);
    a = R::mul(a, fct, vl);
    b = R::mul(b, fct, vl);
    store_packed<R>(z0, l, R::add(a, b, vl), R::sub(a, b, vl), vl);
    }
  }

// ---- the plan ----

template<typename T0>
class real_even_plan
  {
  private:
  size_t m;                    // half of the length
  complex_line_plan<T0> line;  // The complex transform of length m, for a single line, or if the
  complex_plan<T0> rows;       // plan is for lines in lock step only this one; the other is empty.
  arr<T0> roots;               // cos and then sin of 2 pi k/n for 0 <= k <= m/2

  const T0 *cosines() const { return roots.data(); }
  const T0 *sines() const { return roots.data() + m / 2 + 1; }

  public:
  // single_line: the plan is for single lines, too
  real_even_plan(size_t length, bool single_line)
      : m(length / 2),
        line(single_line ? m : 0),
        rows(single_line ? 0 : m, 1, true),
        roots(2 * (m / 2 + 1))
    {
    const size_t count = m / 2 + 1;
    root_table(roots.data(), size_t(twiddle_chunk<T0>()), 0, count, length, 1, 2, count);
    }

  // ---- one line ----

  size_t scratch_size() const { return line.scratch_size(); }

  // X[k] goes to x + 2*k for 0 < k < m, the real numbers X[0] and X[m] go to x0 and xm
  void forward(const T0 *in, T0 *x, T0 &x0, T0 &xm, T0 fct, bool conjugate, T0 *scratch) const
    {
    const T0 *const zr = line.transform({in, nullptr, nullptr}, nullptr, T0(1), true, scratch);
    const T0 *const zi = zr + line.im_distance();
    const T0 re0 = zr[0], im0 = zi[0];
    if (conjugate)
      spectrum_from_half<true>(m, zr, zi, x, cosines(), sines(), fct * T0(0.5));
    else
      spectrum_from_half<false>(m, zr, zi, x, cosines(), sines(), fct * T0(0.5));
    x0 = (re0 + im0) * fct;
    xm = (re0 - im0) * fct;
    }

  // the unnormalized backward transform; x may overlap with out
  void backward(const T0 *x, T0 x0, T0 xm, T0 *out, T0 fct, bool conjugate, T0 *scratch) const
    {
    T0 *const zr = scratch, *const zi = scratch + line.im_distance();
    if (conjugate)
      half_from_spectrum<true>(m, x, zr, zi, cosines(), sines());
    else
      half_from_spectrum<false>(m, x, zr, zi, cosines(), sines());
    zr[0] = x0 + xm;
    zi[0] = x0 - xm;
    line.transform({nullptr, zr, zi}, out, fct, false, scratch);
    }

  // ---- lines in lock step ----

  // Lane l of element j is at in + j*in_distance + l*lane_distance (distances in bytes), the same
  // for out. spectrum(k) is row k of the spectrum, 0 <= k <= m; see array_rows.h. scratch:
  // rows_scratch(lanes) numbers

  // the plan for the complex transforms; null: this one is for single lines only
  const complex_plan<T0> *rows_plan() const { return line.empty() ? &rows : line.rows_plan(); }
  size_t rows_scratch(size_t lanes) const { return rows_plan()->rows_scratch(lanes); }

  template<typename Spectrum>
  void forward_rows(const T0 *in, ptrdiff_t in_distance, ptrdiff_t lane_distance,
      const Spectrum &spectrum, size_t lanes, T0 fct, bool conjugate, T0 *scratch) const
    {
    const complex_plan<T0> &plan = *rows_plan();
    const ptrdiff_t number_bytes = sizeof(T0);
    if ((lane_distance == number_bytes) && (in_distance % number_bytes == 0))
      plan.transform_rows_from_split(
          in, bytes_after<T0>(in, in_distance), 2 * in_distance / number_bytes, lanes, scratch);
    else
      {
      for (size_t j = 0; j < m; ++j)
        gather_row(scratch + 2 * j * lanes, bytes_after<T0>(in, ptrdiff_t(2 * j) * in_distance),
            bytes_after<T0>(in, ptrdiff_t(2 * j + 1) * in_distance), lane_distance, lanes);
      plan.transform_rows_in_place(scratch, lanes, true, scratch + 2 * m * lanes);
      }
    typename complex_plan<T0>::row_index index_k(plan, 0), index_mk(plan, 0);
    const T0 *const c = cosines(), *const s = sines(), g = fct * T0(0.5);
    spectrum_from_half_row0(scratch, spectrum(0), spectrum(m), lanes, fct);
    for (size_t k = 1; k <= m / 2; ++k)
      {
      index_k.up();
      index_mk.down();
      const T0 *zk = scratch + 2 * index_k.row() * lanes,
               *zmk = scratch + 2 * index_mk.row() * lanes;
      if (conjugate)
        spectrum_from_half_row<true>(zk, zmk, spectrum(k), spectrum(m - k), lanes, c[k], s[k], g);
      else
        spectrum_from_half_row<false>(zk, zmk, spectrum(k), spectrum(m - k), lanes, c[k], s[k], g);
      }
    }

  template<typename Spectrum>
  void backward_rows(const Spectrum &spectrum, T0 *out, ptrdiff_t out_distance,
      ptrdiff_t lane_distance, size_t lanes, T0 fct, bool conjugate, T0 *scratch) const
    {
    const complex_plan<T0> &plan = *rows_plan();
    const ptrdiff_t number_bytes = sizeof(T0);
    const T0 *const c = cosines(), *const s = sines();
    for (size_t k = 0; k <= m / 2; ++k)
      {
      T0 *zk = scratch + 2 * k * lanes, *zmk = scratch + 2 * (m - k) * lanes;
      if (k == 0)
        half_from_spectrum_row0(spectrum(k), spectrum(m - k), zk, lanes, fct);
      else if (conjugate)
        half_from_spectrum_row<true>(spectrum(k), spectrum(m - k), zk, zmk, lanes, c[k], s[k], fct);
      else
        half_from_spectrum_row<false>(
            spectrum(k), spectrum(m - k), zk, zmk, lanes, c[k], s[k], fct);
      }
    if ((lane_distance == number_bytes) && (out_distance % number_bytes == 0))
      {
      plan.transform_rows_to_split(
          scratch, lanes, out, bytes_after<T0>(out, out_distance), 2 * out_distance / number_bytes);
      return;
      }
    plan.transform_rows_in_place(scratch, lanes, false, scratch + 2 * m * lanes);
    typename complex_plan<T0>::row_index index(plan, 0);
    for (size_t j = 0; j < m; ++j, index.up())
      scatter_row(bytes_after<T0>(out, ptrdiff_t(2 * j) * out_distance),
          bytes_after<T0>(out, ptrdiff_t(2 * j + 1) * out_distance), lane_distance,
          scratch + 2 * index.row() * lanes, lanes);
    }
  };
