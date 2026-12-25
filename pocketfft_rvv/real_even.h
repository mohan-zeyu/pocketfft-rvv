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

// ---- the pass over the half transform ----

// Elements k and m-k, in the registers lo and hi. (c, s) is conj w^k, as vectors or as numbers.
// conj: the spectrum is conj X instead of X.
template<typename R, bool conj>
struct spectrum_pair
  {
  using T = typename R::T;
  using vec = typename R::vec;

  // From Z[k] in lo and Z[m-k] in hi to X[k] and X[m-k], both times 2g
  template<typename Factor>
  static POCKETFFT_RVV_INLINE void from_half(
      vec &lo_re, vec &lo_im, vec &hi_re, vec &hi_im, Factor c, Factor s, T g, size_t vl)
    {
    // a = 2 A[k], b = 2 B[k], t = w^k b; with conj, ai and ti have the other sign
    vec ar = R::add(lo_re, hi_re, vl);
    vec ai = conj ? R::sub(hi_im, lo_im, vl) : R::sub(lo_im, hi_im, vl);
    const vec br = R::add(lo_im, hi_im, vl), bi = R::sub(hi_re, lo_re, vl);
    const vec tr = R::fma(R::mul(br, c, vl), bi, s, vl);
    const vec ti =
        conj ? R::fms(R::mul(br, s, vl), bi, c, vl) : R::fms(R::mul(bi, c, vl), br, s, vl);
    ar = R::mul(ar, g, vl);
    ai = R::mul(ai, g, vl);
    lo_re = R::fma(ar, tr, g, vl);
    lo_im = R::fma(ai, ti, g, vl);
    hi_re = R::fms(ar, tr, g, vl);
    hi_im = R::fmsr(ai, ti, g, vl);
    }

  // From X[k] in lo and X[m-k] in hi to 2 Z[k] and 2 Z[m-k], as the unnormalized transform needs
  // them
  template<typename Factor>
  static POCKETFFT_RVV_INLINE void to_half(
      vec &lo_re, vec &lo_im, vec &hi_re, vec &hi_im, Factor c, Factor s, size_t vl)
    {
    // a = 2 A[k], t = w^k b, b = 2 B[k]; with conj, ti has the other sign
    const vec ar = R::add(lo_re, hi_re, vl);
    const vec ai = conj ? R::sub(hi_im, lo_im, vl) : R::sub(lo_im, hi_im, vl);
    const vec tr = R::sub(lo_re, hi_re, vl), ti = R::add(lo_im, hi_im, vl);
    vec br, bi;
    if (conj)
      {
      br = R::fma(R::mul(tr, c, vl), ti, s, vl);
      bi = R::fms(R::mul(tr, s, vl), ti, c, vl);
      }
    else
      {
      br = R::fms(R::mul(tr, c, vl), ti, s, vl);
      bi = R::fma(R::mul(tr, s, vl), ti, c, vl);
      }
    lo_re = R::sub(ar, bi, vl);
    lo_im = R::add(ai, br, vl);
    hi_re = R::add(ar, bi, vl);
    hi_im = R::sub(br, ai, vl);
    }
  };

// ---- the pass for one line ----

// Z in split format <-> X interleaved, for 0 < k < m; c[k] and s[k] are cos and sin of 2 pi k/n.
// g: half of the factor of the transform. For k = m/2 the pair is one element; both stores write
// it.
template<bool conj, typename T0>
POCKETFFT_RVV_TARGET void spectrum_from_half(
    size_t m, const T0 *zr, const T0 *zi, T0 *spectrum, const T0 *c, const T0 *s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = m / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    auto lo_re = R::load(zr + k, vl), lo_im = R::load(zi + k, vl);
    auto hi_re = R::load_strided(zr + m - k, back, vl),
         hi_im = R::load_strided(zi + m - k, back, vl);
    spectrum_pair<R, conj>::from_half(
        lo_re, lo_im, hi_re, hi_im, R::load(c + k, vl), R::load(s + k, vl), g, vl);
    R::store_strided(spectrum + 2 * (m - k), 2 * back, hi_re, vl);
    R::store_strided(spectrum + 2 * (m - k) + 1, 2 * back, hi_im, vl);
    R::store_interleaved(spectrum + 2 * k, lo_re, lo_im, vl);
    }
  }
template<bool conj, typename T0>
POCKETFFT_RVV_TARGET void half_from_spectrum(
    size_t m, const T0 *spectrum, T0 *zr, T0 *zi, const T0 *c, const T0 *s)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = m / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    const auto parts = R::load_interleaved(spectrum + 2 * k, vl);
    auto lo_re = R::get0(parts), lo_im = R::get1(parts);
    auto hi_re = R::load_strided(spectrum + 2 * (m - k), 2 * back, vl),
         hi_im = R::load_strided(spectrum + 2 * (m - k) + 1, 2 * back, vl);
    spectrum_pair<R, conj>::to_half(
        lo_re, lo_im, hi_re, hi_im, R::load(c + k, vl), R::load(s + k, vl), vl);
    R::store_strided(zr + m - k, back, hi_re, vl);
    R::store_strided(zi + m - k, back, hi_im, vl);
    R::store(zr + k, lo_re, vl);
    R::store(zi + k, lo_im, vl);
    }
  }

// ---- the pass for lines in lock step ----

// Rows k and m-k of the half transform, packed at zk and zmk <-> rows k and m-k of the spectrum.
// (c, s) = cos, sin of 2 pi k/n
template<bool conj, typename T0, typename Row>
POCKETFFT_RVV_TARGET inline void spectrum_from_half_row(
    const T0 *zk, const T0 *zmk, const Row xk, const Row xmk, size_t lanes, T0 c, T0 s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    vec lo_re, lo_im, hi_re, hi_im;
    load_packed<R>(zk, l, lo_re, lo_im, vl);
    load_packed<R>(zmk, l, hi_re, hi_im, vl);
    spectrum_pair<R, conj>::from_half(lo_re, lo_im, hi_re, hi_im, c, s, g, vl);
    xk.template put<R>(l, lo_re, lo_im, vl);
    xmk.template put<R>(l, hi_re, hi_im, vl);
    }
  }
template<bool conj, typename T0, typename Row>
POCKETFFT_RVV_TARGET inline void half_from_spectrum_row(
    const Row xk, const Row xmk, T0 *zk, T0 *zmk, size_t lanes, T0 c, T0 s, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    vec lo_re, lo_im, hi_re, hi_im;
    xk.template get<R>(l, lo_re, lo_im, vl);
    xmk.template get<R>(l, hi_re, hi_im, vl);
    lo_re = R::mul(lo_re, fct, vl);
    lo_im = R::mul(lo_im, fct, vl);
    hi_re = R::mul(hi_re, fct, vl);
    hi_im = R::mul(hi_im, fct, vl);
    spectrum_pair<R, conj>::to_half(lo_re, lo_im, hi_re, hi_im, c, s, vl);
    store_packed<R>(zk, l, lo_re, lo_im, vl);
    store_packed<R>(zmk, l, hi_re, hi_im, vl);
    }
  }

// The same for k = 0: X[0] and X[m] are real, the sum and the difference of the two parts of Z[0].
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET void spectrum_from_half_row0(
    const T0 *z0, const Row x0, const Row xm, size_t lanes, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const vec zero = R::set(T0(0), vl);
    vec zr, zi;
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
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    vec a, b, unused;
    x0.template get<R>(l, a, unused, vl);
    xm.template get<R>(l, b, unused, vl);
    a = R::mul(a, fct, vl);
    b = R::mul(b, fct, vl);
    store_packed<R>(z0, l, R::add(a, b, vl), R::sub(a, b, vl), vl);
    }
  }

// ---- the plan ----

template<typename T0>
class real_even_plan final : public real_line_plan<T0>
  {
  private:
  size_t m;                    // half of the length
  complex_transform<T0> half;  // of length m
  arr<T0> roots;               // cos, then sin of 2 pi k/n for 0 <= k <= m/2

  const T0 *cosines() const { return roots.data(); }
  const T0 *sines() const { return roots.data() + m / 2 + 1; }

  public:
  // length: even
  explicit real_even_plan(size_t length) : m(length / 2), half(m), roots(2 * (m / 2 + 1))
    {
    const size_t count = m / 2 + 1;  // of the cosines, which are followed by as many sines
    root_table(roots.data(), size_t(twiddle_chunk<T0>()), 0, count, length, 1, 2, count);
    }

  // ---- one line ----

  size_t scratch_size() const override { return half.line_plan().scratch_size(); }

  void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &xm, T0 fct, bool conj, T0 *scratch) const override
    {
    const complex_line_plan<T0> &plan = half.line_plan();
    const T0 *const zr = plan.transform_to_scratch({in, nullptr, nullptr}, true, scratch);
    const T0 *const zi = zr + plan.im_distance();
    if (conj)
      spectrum_from_half<true>(m, zr, zi, spectrum, cosines(), sines(), fct * T0(0.5));
    else
      spectrum_from_half<false>(m, zr, zi, spectrum, cosines(), sines(), fct * T0(0.5));
    x0 = (zr[0] + zi[0]) * fct;
    xm = (zr[0] - zi[0]) * fct;
    }

  void backward(
      const T0 *spectrum, T0 x0, T0 xm, T0 *out, T0 fct, bool conj, T0 *scratch) const override
    {
    const complex_line_plan<T0> &plan = half.line_plan();
    T0 *const zr = scratch, *const zi = scratch + plan.im_distance();
    if (conj)
      half_from_spectrum<true>(m, spectrum, zr, zi, cosines(), sines());
    else
      half_from_spectrum<false>(m, spectrum, zr, zi, cosines(), sines());
    zr[0] = x0 + xm;
    zi[0] = x0 - xm;
    plan.transform({nullptr, zr, zi}, out, fct, false, scratch);
    }

  // ---- lines in lock step ----

  // The same transforms for one line in each lane. Element j of line l is at in + j*stride +
  // l*line_stride (in bytes), and the same for out. spectrum(k) is row k of the spectrum for
  // 0 <= k <= m, an object with the functions put() and get() of array_rows.h. The length must not
  // have a prime factor above tuning::max_lock_step_factor().

  // The numbers of T0 that forward_rows() and backward_rows() need as scratch memory
  size_t rows_scratch(size_t lanes) const { return half.rows_plan()->rows_scratch(lanes); }

  template<typename Spectrum>
  void forward_rows(const T0 *in, ptrdiff_t stride, ptrdiff_t line_stride, const Spectrum &spectrum,
      size_t lanes, T0 fct, bool conj, T0 *scratch) const
    {
    const complex_plan<T0> &plan = *half.rows_plan();
    const ptrdiff_t number_bytes = sizeof(T0);
    // Lines side by side need no copy: rows 2j and 2j+1 are the two parts of row j of z.
    if ((line_stride == number_bytes) && (stride % number_bytes == 0))
      plan.transform_rows_from_split(
          in, bytes_after<T0>(in, stride), 2 * stride / number_bytes, lanes, scratch);
    else
      {
      for (size_t j = 0; j < m; ++j)
        gather_row(scratch + 2 * j * lanes, bytes_after<T0>(in, ptrdiff_t(2 * j) * stride),
            bytes_after<T0>(in, ptrdiff_t(2 * j + 1) * stride), line_stride, lanes);
      T0 *const more_scratch = scratch + 2 * m * lanes;
      plan.transform_rows_in_place(scratch, lanes, true, more_scratch);
      }
    // The rows of Z are in digit-reversed order.
    typename complex_plan<T0>::row_index index_k(plan, 0), index_mk(plan, 0);
    const T0 *const c = cosines(), *const s = sines(), g = fct * T0(0.5);
    spectrum_from_half_row0(scratch, spectrum(0), spectrum(m), lanes, fct);
    for (size_t k = 1; k <= m / 2; ++k)
      {
      index_k.up();
      index_mk.down();
      const T0 *const zk = scratch + 2 * index_k.row() * lanes;
      const T0 *const zmk = scratch + 2 * index_mk.row() * lanes;
      if (conj)
        spectrum_from_half_row<true>(zk, zmk, spectrum(k), spectrum(m - k), lanes, c[k], s[k], g);
      else
        spectrum_from_half_row<false>(zk, zmk, spectrum(k), spectrum(m - k), lanes, c[k], s[k], g);
      }
    }

  template<typename Spectrum>
  void backward_rows(const Spectrum &spectrum, T0 *out, ptrdiff_t stride, ptrdiff_t line_stride,
      size_t lanes, T0 fct, bool conj, T0 *scratch) const
    {
    const complex_plan<T0> &plan = *half.rows_plan();
    const T0 *const c = cosines(), *const s = sines();
    half_from_spectrum_row0(spectrum(0), spectrum(m), scratch, lanes, fct);
    for (size_t k = 1; k <= m / 2; ++k)
      {
      T0 *const zk = scratch + 2 * k * lanes, *const zmk = scratch + 2 * (m - k) * lanes;
      if (conj)
        half_from_spectrum_row<true>(spectrum(k), spectrum(m - k), zk, zmk, lanes, c[k], s[k], fct);
      else
        half_from_spectrum_row<false>(
            spectrum(k), spectrum(m - k), zk, zmk, lanes, c[k], s[k], fct);
      }
    const ptrdiff_t number_bytes = sizeof(T0);
    if ((line_stride == number_bytes) && (stride % number_bytes == 0))
      {
      plan.transform_rows_to_split(
          scratch, lanes, out, bytes_after<T0>(out, stride), 2 * stride / number_bytes);
      return;
      }
    T0 *const more_scratch = scratch + 2 * m * lanes;
    plan.transform_rows_in_place(scratch, lanes, false, more_scratch);
    typename complex_plan<T0>::row_index index(plan, 0);
    for (size_t j = 0; j < m; ++j, index.up())
      scatter_row(bytes_after<T0>(out, ptrdiff_t(2 * j) * stride),
          bytes_after<T0>(out, ptrdiff_t(2 * j + 1) * stride), line_stride,
          scratch + 2 * index.row() * lanes, lanes);
    }
  };
