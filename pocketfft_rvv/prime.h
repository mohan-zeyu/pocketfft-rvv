// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: short prime lengths by the sums of the definition.

// ---- short prime lengths ----

// The sums of the definition: with s_j, d_j = x_j +- x_(n-j) and m = n/2
//   X_k, X_(n-k) = (x_0 + sum_j cos(2 pi jk/n) s_j) -+ i sum_j sin(2 pi jk/n) d_j,   1 <= j, k <=
//   m,
// the product of a matrix and a vector, with the lanes along k: one line alone fills the vectors,
// which the passes above cannot do for such a length. j and k run through the powers g^a and g^b of
// a number g (Rader's order): then jk = g^(a+b), and row a of the matrix is what begins at element
// a of one short table. Real numbers need half of the sums; their way back is the same with 2 X_j.
enum sums_kind
  {
  sums_complex,
  sums_to_half,
  sums_from_half
  };
// w: the table, its sines sd further on. v: re s_j, re d_j and, for complex numbers, im s_j, im
// d_j. y: m elements each of re X_k, im X_k, re X_(n-k), im X_(n-k); of re X_k, im X_k (with the
// factor fi*sg[k]); or of x_k, x_(n-k)
template<sums_kind K, typename T0>
POCKETFFT_RVV_TARGET void prime_sums(
    const T0 *w, size_t sd, const T0 *sg, size_t m, const T0 *v, T0 r0, T0 i0, T0 *y, T0 fct, T0 fi)
  {
  using R = vector_ops<T0, 2>;
  using V = typename R::vec;
  for (size_t k = 0, vl; k < m; k += vl)
    {
    vl = R::setvl(m - k);
    V ar = R::set(r0, vl), ai = R::set(i0, vl), br = R::set(T0(0), vl), bi = br;
    const T0 *c = w + k, *q = v;
    for (size_t j = 0; j < m; ++j, ++c, q += K == sums_complex ? 4 : 2)
      {
      const V x = R::load(c, vl), z = R::load(c + sd, vl);
      ar = R::fma(ar, x, q[0], vl);
      br = R::fma(br, z, q[1], vl);
      if (K == sums_complex)
        {
        ai = R::fma(ai, x, q[2], vl);
        bi = R::fma(bi, z, q[3], vl);
        }
      }
    T0 *const o = y + k;
    if (K == sums_to_half)
      {
      R::store(o, R::mul(ar, fct, vl), vl);
      R::store(o + m, R::mul(R::mul(br, R::load(sg + k, vl), vl), fi, vl), vl);
      }
    else if (K == sums_from_half)
      {
      R::store(o, R::mul(R::sub(ar, br, vl), fct, vl), vl);
      R::store(o + m, R::mul(R::add(ar, br, vl), fct, vl), vl);
      }
    else
      {
      R::store(o, R::mul(R::add(ar, bi, vl), fct, vl), vl);
      R::store(o + m, R::mul(R::sub(ai, br, vl), fct, vl), vl);
      R::store(o + 2 * m, R::mul(R::sub(ar, bi, vl), fct, vl), vl);
      R::store(o + 3 * m, R::mul(R::add(ai, br, vl), fct, vl), vl);
      }
    }
  }
template<typename T0>
class prime_plan
  {
  private:
  static constexpr size_t part =
      16;  // the sum of all elements is made of sums of so many pairs, 1 to m, as in radix_any:
           // then X[0] of a line does not depend on whether it is transformed alone
  size_t n, m;
  arr<T0> w;  // cos and sin of 2 pi g^e/n for 0 <= e < 2m-1; for each k: 1 if it is below n/2, -1
              // otherwise
  uint8_t pos[127], ord[127];  // the order of the j and the k: g^0, ..., g^(m-1) mod n, one of each
                               // pair k, n-k; where to find pair k+1 in it
  size_t sines() const { return 2 * m - 1; }
  const T0 *signs() const { return w.data() + 2 * sines(); }

  public:
  // n: a prime below 256; 0: an empty plan
  explicit prime_plan(size_t length) : n(length), m(n / 2), w(5 * m)
    {
    if (n == 0) return;
    size_t a = 0, t = 1;
    for (size_t g = 2; a < m; ++g)  // until none of g^1, ..., g^(m-1) is 1 or -1
      for (a = 0, t = 1; (a < m) && ((a == 0) || ((t != 1) && (t != n - 1))); ++a)
        {
        pos[a] = uint8_t(t);
        t = t * g % n;
        }
    scratch_memory<T0> mem;
    T0 *const c = mem.get(2 * n);
    roots_of_unity(c, n, n - 1);
    for (size_t e = 0; e < sines(); ++e)  // g^e; t = g^m is 1 or -1
      {
      const size_t k = e < m ? pos[e] : t == 1 ? pos[e - m] : n - pos[e - m];
      w[e] = c[2 * k];
      w[sines() + e] = c[2 * k + 1];
      }
    for (size_t k = 0; k < m; ++k)
      {
      const bool up = pos[k] > m;
      w[2 * sines() + k] = up ? T0(-1) : T0(1);
      ord[(up ? n - pos[k] : pos[k]) - 1] = uint8_t(k);
      }
    }
  bool empty() const { return n == 0; }
  size_t scratch_size() const { return 8 * m; }
  // y: re parts at yr + k*ys, im parts at yi + k*ys; may be x
  void transform(line_source<T0> x, T0 *yr, T0 *yi, ptrdiff_t ys, T0 fct, bool fwd, T0 *s) const
    {
    const ptrdiff_t xs = x.interleaved != nullptr ? 2 : 1;
    const T0 *const xr = x.interleaved != nullptr ? x.interleaved : x.re;
    const T0 *const xi = x.interleaved != nullptr ? x.interleaved + 1 : x.im;
    const T0 r0 = xr[0], i0 = xi[0];
    T0 r = r0, i = i0, *const q = s + 4 * m;
    for (size_t j = 0; j < m;)
      {
      T0 u = 0, v = 0;
      for (const size_t e = std::min(j + part, m); j < e; ++j)
        {
        const size_t k = ord[j];
        T0 *const o = s + 4 * k;
        const ptrdiff_t a = ptrdiff_t(pos[k]) * xs, b = ptrdiff_t(n - pos[k]) * xs;
        const T0 ar = xr[a], ai = xi[a], br = xr[b], bi = xi[b];
        o[0] = ar + br;
        o[1] = ar - br;
        o[2] = ai + bi;
        o[3] = ai - bi;
        u += o[0];
        v += o[2];
        }
      r += u;
      i += v;
      }
    prime_sums<sums_complex>(w.data(), sines(), signs(), m, s, r0, i0, q, fct, fct);
    yr[0] = r * fct;
    yi[0] = i * fct;
    const T0 *const u = q + (fwd ? 0 : 2 * m),
                    *const v = q + (fwd ? 2 * m : 0);  // backward: X_k and X_(n-k) exchanged
    for (size_t k = 0; k < m; ++k)
      {
      const ptrdiff_t a = ptrdiff_t(pos[k]) * ys, b = ptrdiff_t(n - pos[k]) * ys;
      yr[a] = u[k];
      yi[a] = u[m + k];
      yr[b] = v[k];
      yi[b] = v[m + k];
      }
    }
  // real numbers <-> X[k] at x+2*k for 0 < k < n/2, X[0] in x0; see real_even_plan
  void forward(const T0 *in, T0 *x, T0 &x0, T0 fct, bool cj, T0 *s) const
    {
    const T0 r0 = in[0];
    T0 r = r0, *const q = s + 2 * m;
    for (size_t j = 0; j < m;)
      {
      T0 u = 0;
      for (const size_t e = std::min(j + part, m); j < e; ++j)
        {
        const size_t k = ord[j];
        const T0 a = in[pos[k]], b = in[n - pos[k]];
        s[2 * k] = a + b;
        s[2 * k + 1] = a - b;
        u += a + b;
        }
      r += u;
      }
    x0 = r * fct;
    prime_sums<sums_to_half>(w.data(), sines(), signs(), m, s, r0, T0(0), q, fct, cj ? fct : -fct);
    for (size_t k = 0; k < m; ++k)
      {
      T0 *const o = x + 2 * std::min(size_t(pos[k]), n - pos[k]);
      o[0] = q[k];
      o[1] = q[m + k];
      }
    }
  void backward(const T0 *x, T0 x0, T0 *out, T0 fct, bool cj, T0 *s) const
    {
    const T0 g = cj ? T0(-2) : T0(2), *const sg = signs();
    T0 r = x0, *const q = s + 2 * m;
    for (size_t j = 0; j < m;)
      {
      T0 u = 0;
      for (const size_t e = std::min(j + part, m); j < e; ++j)
        {
        const size_t k = ord[j];
        const T0 *const i = x + 2 * (j + 1);
        s[2 * k] = 2 * i[0];
        s[2 * k + 1] = g * i[1] * sg[k];
        u += 2 * i[0];
        }
      r += u;
      }
    out[0] = r * fct;
    prime_sums<sums_from_half>(w.data(), sines(), sg, m, s, x0, T0(0), q, fct, fct);
    for (size_t k = 0; k < m; ++k)
      {
      out[pos[k]] = q[k];
      out[n - pos[k]] = q[m + k];
      }
    }
  };
