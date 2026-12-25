// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: Bluestein's algorithm, for lengths with a large prime factor.

// ---- Bluestein's algorithm for lengths with a large prime factor ----

// X[k] = conj b[k] * sum_j (x[j] conj b[j]) b[k-j], b[k] = exp(pi i k^2/n): a cyclic convolution of
// a more convenient length n2. The backward transform exchanges re and im on both sides.
template<typename R, bool swap, typename P>
struct lanes_interleaved  // interleaved complex numbers
  {
  using V = typename R::vec;
  P p;
  POCKETFFT_RVV_INLINE void get(size_t k, V &a, V &b, size_t vl) const
    {
    const auto v = R::load_interleaved(p + 2 * k, vl);
    a = swap ? R::get1(v) : R::get0(v);
    b = swap ? R::get0(v) : R::get1(v);
    }
  POCKETFFT_RVV_INLINE void put(size_t k, V a, V b, size_t vl) const
    {
    if (swap)
      R::store_interleaved(p + 2 * k, b, a, vl);
    else
      R::store_interleaved(p + 2 * k, a, b, vl);
    }
  };
template<typename R, typename P>
struct lanes_split  // separate arrays
  {
  using V = typename R::vec;
  P r, i;
  POCKETFFT_RVV_INLINE void get(size_t k, V &a, V &b, size_t vl) const
    {
    a = R::load(r + k, vl);
    b = R::load(i + k, vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t k, V a, V b, size_t vl) const
    {
    R::store(r + k, a, vl);
    R::store(i + k, b, vl);
    }
  };
// y[k] = g * x[k] * conj w[k] (or w[k]) for k < cnt; w in split format, wd elements from re to im
template<typename T0, typename Conj, typename X, typename Y>
POCKETFFT_RVV_TARGET void multiply_chirp(
    Conj, const X x, const Y y, const T0 *w, size_t wd, size_t cnt, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t k = 0, vl; k < cnt; k += vl)
    {
    vl = R::setvl(cnt - k);
    V a, b;
    x.get(k, a, b, vl);
    const V c = R::load(w + k, vl), s = R::load(w + wd + k, vl);
    V p = Conj::value ? R::fma(R::mul(a, c, vl), b, s, vl) : R::fms(R::mul(a, c, vl), b, s, vl);
    V q = Conj::value ? R::fms(R::mul(b, c, vl), a, s, vl) : R::fma(R::mul(b, c, vl), a, s, vl);
    if (g != T0(1))
      {
      p = R::mul(p, g, vl);
      q = R::mul(q, g, vl);
      }
    y.put(k, p, q, vl);
    }
  }
template<typename T0>
class bluestein_plan
  {
  private:
  size_t n, n2, d;
  mixed_radix_plan<T0> p;
  arr<T0> bk,
      bkf;  // b[k], 0 <= k < n; transform of the extended b, divided by n2; both in split format

  public:
  // The cheapest length n2 >= 2n-1 of the form 2^a * {1, 3, 5, 9, 15}, or 0 if all this is not
  // cheaper than limit; see complex_plan::line_cost()
  static size_t conv_length(size_t n, double limit)
    {
    size_t best = 0, lg = 0;
    while ((n >> lg) > 1)
      ++lg;
    if (limit <= double(n) * tuning::min_convolution_cost(lg))
      return 0;  // no length is cheaper than this: saves the search
    for (size_t f : {size_t(1), size_t(3), size_t(5), size_t(9), size_t(15)})
      {
      size_t len = 16 * f;
      while (len < 2 * n - 1)
        len *= 2;
      const double c =
          2 * passes_cost<T0>(radices(len)) + tuning::convolution_product_cost() * double(len + n);
      if (c < limit)
        {
        best = len;
        limit = c;
        }
      }
    return best;
    }
  bluestein_plan(size_t length, size_t conv) : n(length), n2(conv), d(0), p(radices(conv))
    {
    d = p.im_distance();
    arr<T0> w(4 * n);
    scratch_memory<T0> mem;
    T0 *const s = mem.get(scratch_size());
    roots_of_unity(w.data(), 2 * n, 2 * n - 1);
    bk.resize(2 * n);
    bkf.resize(2 * d);
    size_t c = 0;  // k^2 mod 2n
    for (size_t k = 0; k < n; ++k)
      {
      bk[k] = w[2 * c];
      bk[n + k] = w[2 * c + 1];
      c += 2 * k + 1;
      if (c >= 2 * n) c -= 2 * n;
      }
    const T0 g = T0(1) / T0(n2);
    for (size_t k = 0; k < n2; ++k)
      s[k] = s[d + k] = T0(0);
    for (size_t k = 0; k < n; ++k)
      {
      s[k] = bk[k] * g;
      s[d + k] = bk[n + k] * g;
      if (k > 0)
        {
        s[n2 - k] = s[k];
        s[d + n2 - k] = s[d + k];
        }
      }
    const T0 *f = p.transform_to_scratch({nullptr, s, s + d}, true, s);
    for (size_t k = 0; k < n2; ++k)
      {
      bkf[k] = f[k];
      bkf[d + k] = f[d + k];
      }
    }
  size_t im_distance() const { return d; }
  size_t scratch_size() const { return p.scratch_size(); }
  const T0 *transform(line_source<T0> x, T0 *y, T0 fct, bool fwd, T0 *s) const
    {
    using R = vector_ops<T0, 1>;
    using In = const T0 *;
    using Out = T0 *;
    T0 *const w = s;
    const lanes_split<R, Out> a{w, w + d};
    if (x.interleaved == nullptr)
      multiply_chirp(yes(), lanes_split<R, In>{fwd ? x.re : x.im, fwd ? x.im : x.re}, a, bk.data(),
          n, n, T0(1));
    else if (fwd)
      multiply_chirp(
          yes(), lanes_interleaved<R, false, In>{x.interleaved}, a, bk.data(), n, n, T0(1));
    else
      multiply_chirp(
          yes(), lanes_interleaved<R, true, In>{x.interleaved}, a, bk.data(), n, n, T0(1));
    for (size_t k = n; k < n2; ++k)
      w[k] = w[d + k] = T0(0);
    T0 *r = p.transform_to_scratch({nullptr, w, w + d}, true, s);
    const lanes_split<R, Out> f{r, r + d};
    multiply_chirp(no(), lanes_split<R, In>{r, r + d}, f, bkf.data(), d, n2, T0(1));
    r = p.transform_to_scratch({nullptr, r, r + d}, false, s);
    const lanes_split<R, In> z{r, r + d};
    if (y == nullptr)
      {
      const lanes_split<R, Out> o{r + (fwd ? 0 : d), r + (fwd ? d : 0)};
      multiply_chirp(yes(), z, o, bk.data(), n, n, T0(1));
      return r;
      }
    if (fwd)
      multiply_chirp(yes(), z, lanes_interleaved<R, false, Out>{y}, bk.data(), n, n, fct);
    else
      multiply_chirp(yes(), z, lanes_interleaved<R, true, Out>{y}, bk.data(), n, n, fct);
    return nullptr;
    }
  };
