// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: short prime lengths by the sums of the definition.
//
// With m = (n-1)/2, s_j = x_j + x_(n-j) and d_j = x_j - x_(n-j), for 1 <= j, k <= m:
//   X_k, X_(n-k) = (x_0 + sum_j cos(2 pi jk/n) s_j) -+ i sum_j sin(2 pi jk/n) d_j.
// From half a spectrum back to real numbers it is the same with s_j = 2 re X_j, d_j = 2 im X_j:
//   x_k, x_(n-k) = (X_0 + sum_j cos(2 pi jk/n) s_j) -+ sum_j sin(2 pi jk/n) d_j.
// These are products of matrices and vectors. With the lanes along k one line alone fills the
// vectors, which passes cannot do for such a length. In Rader's order, j and k are powers of a
// number g, j = g^a and k = g^b modulo n. Then jk = g^(a+b), and row a of a matrix is the stretch
// of one short table that begins at element a.

// The numbers for these products
template<typename T0>
struct prime_tables
  {
  size_t m;
  const T0 *cosines, *sines;  // of 2 pi g^e/n for 0 <= e < 2m
  const T0 *signs;            // for each k = g^b: 1 if k < n/2, otherwise -1
  };

enum class prime_sums
  {
  complex_to_complex,
  real_to_half,  // to X_k for 0 < k < n/2; the others are the conjugates of these
  half_to_real
  };

// The sums for all k = g^b, in the order of b, multiplied by fct. pairs: s_j and d_j for all
// j = g^a, in the order of a; of complex numbers re s_j, re d_j, im s_j, im d_j. The results are
// m elements each of
//   complex_to_complex   re X_k, im X_k, re X_(n-k), im X_(n-k)
//   real_to_half         re X_k, im X_k, or with n-k instead of k if that is below n/2. fct_im is
//                        -fct, or fct for the conjugate spectrum.
//   half_to_real         x_k, x_(n-k)
template<prime_sums kind, typename T0>
POCKETFFT_RVV_TARGET void calculate_prime_sums(
    const prime_tables<T0> &tables, const T0 *pairs, T0 re0, T0 im0, T0 *out, T0 fct, T0 fct_im)
  {
  using R = vector_ops<T0, 2>;
  using vec = typename R::vec;
  const size_t m = tables.m;
  for (size_t k = 0, vl; k < m; k += vl)
    {
    vl = R::setvl(m - k);
    vec cos_re = R::set(re0, vl), cos_im = R::set(im0, vl);  // the sums with cosines and s_j
    vec sin_re = R::set(T0(0), vl), sin_im = sin_re;         // the sums with sines and d_j
    const T0 *c_row = tables.cosines + k, *s_row = tables.sines + k, *pair = pairs;
    for (size_t j = 0; j < m; ++j, ++c_row, ++s_row)
      {
      const vec c = R::load(c_row, vl), s = R::load(s_row, vl);
      cos_re = R::fma(cos_re, c, pair[0], vl);
      sin_re = R::fma(sin_re, s, pair[1], vl);
      pair += 2;
      if (kind == prime_sums::complex_to_complex)
        {
        cos_im = R::fma(cos_im, c, pair[0], vl);
        sin_im = R::fma(sin_im, s, pair[1], vl);
        pair += 2;
        }
      }
    T0 *const o = out + k;
    if (kind == prime_sums::complex_to_complex)
      {
      R::store(o, R::mul(R::add(cos_re, sin_im, vl), fct, vl), vl);
      R::store(o + m, R::mul(R::sub(cos_im, sin_re, vl), fct, vl), vl);
      R::store(o + 2 * m, R::mul(R::sub(cos_re, sin_im, vl), fct, vl), vl);
      R::store(o + 3 * m, R::mul(R::add(cos_im, sin_re, vl), fct, vl), vl);
      }
    else if (kind == prime_sums::real_to_half)
      {
      const vec signed_sin = R::mul(sin_re, R::load(tables.signs + k, vl), vl);
      R::store(o, R::mul(cos_re, fct, vl), vl);
      R::store(o + m, R::mul(signed_sin, fct_im, vl), vl);
      }
    else
      {
      R::store(o, R::mul(R::sub(cos_re, sin_re, vl), fct, vl), vl);
      R::store(o + m, R::mul(R::add(cos_re, sin_re, vl), fct, vl), vl);
      }
    }
  }

template<typename T0>
class prime_plan
  {
  private:
  static constexpr size_t max_length = 255;  // the numbers below n are stored in bytes
  static_assert(
      (tuning::max_prime_complex() <= max_length) && (tuning::max_prime_real() <= max_length),
      "prime_plan has no room for such lengths");

  size_t n, m;
  arr<T0> numbers;                    // the arrays of prime_tables, one after the other
  uint8_t powers[max_length / 2];     // g^a modulo n for 0 <= a < m: k or n-k for all 0 < k < n/2
  uint8_t exponents[max_length / 2];  // the a with powers[a] = k or n-k, at k-1

  prime_tables<T0> tables() const
    {
    return {m, numbers.data(), numbers.data() + 2 * m, numbers.data() + 4 * m};
    }

  // Finds the smallest g that has powers of all k or n-k: none of g^1, ..., g^(m-1) is 1 or -1.
  // Returns g^m modulo n, which is.
  size_t find_powers()
    {
    for (size_t g = 2;; ++g)
      {
      size_t a = 0, power = 1;
      do
        {
        powers[a++] = uint8_t(power);
        power = power * g % n;
        } while ((a < m) && (power != 1) && (power != n - 1));
      if (a == m) return power;
      }
    }

  // The sum of element 0 and all pairs. pair(k) returns the sum of pair k+1 and stores what the
  // other sums need. The order and the partial sums are those of radix_any, so that element 0 of
  // a result has the same bits whether a line is alone or one of several in lock step.
  template<typename Number, typename Pair>
  Number sum_of_pairs(Number sum, const Pair &pair) const
    {
    for (size_t k = 0; k < m;)
      {
      Number partial_sum{};
      for (const size_t end = std::min(k + pairs_per_partial_sum(), m); k < end; ++k)
        partial_sum += pair(k);
      sum += partial_sum;
      }
    return sum;
    }

  public:
  prime_plan() : n(0), m(0) {}  // an empty plan

  // length: a prime up to max_length
  explicit prime_plan(size_t length) : n(length), m(n / 2), numbers(5 * m)
    {
    T0 *const cosines = numbers.data(), *const sines = cosines + 2 * m;
    T0 *const signs = cosines + 4 * m;
    const size_t next_power = find_powers();  // 1 or n-1
    scratch_memory<T0> memory;
    T0 *const roots = memory.get(2 * n);
    roots_of_unity(roots, n, n - 1);
    for (size_t a = 0; a < m; ++a)
      {
      const size_t k = powers[a], next_k = next_power == 1 ? k : n - k;  // g^a and g^(m+a)
      cosines[a] = roots[2 * k];
      sines[a] = roots[2 * k + 1];
      cosines[m + a] = roots[2 * next_k];
      sines[m + a] = roots[2 * next_k + 1];
      signs[a] = k <= m ? T0(1) : T0(-1);
      exponents[(k <= m ? k : n - k) - 1] = uint8_t(a);
      }
    }

  bool empty() const { return n == 0; }
  size_t scratch_size() const { return 8 * m; }  // half for the pairs, half for the results

  // The transform of complex numbers, multiplied by fct. Element k of the result goes to
  // out_re + k*out_distance and out_im + k*out_distance, which may be the input.
  void transform(const line_source<T0> &line, T0 *out_re, T0 *out_im, ptrdiff_t out_distance,
      T0 fct, bool fwd, T0 *scratch) const
    {
    const bool interleaved = line.interleaved != nullptr;
    const T0 *const re = interleaved ? line.interleaved : line.re;
    const T0 *const im = interleaved ? line.interleaved + 1 : line.im;
    const size_t in_distance = interleaved ? 2 : 1;
    T0 *const pairs = scratch, *const results = scratch + 4 * m;
    const cmplx<T0> x0(re[0], im[0]);
    const cmplx<T0> sum = sum_of_pairs(x0,
        [&](size_t k)
        {
          const size_t a = exponents[k];
          const size_t j = powers[a] * in_distance, mirrored = (n - powers[a]) * in_distance;
          const cmplx<T0> u(re[j], im[j]), v(re[mirrored], im[mirrored]), s = u + v, d = u - v;
          T0 *const pair = pairs + 4 * a;
          pair[0] = s.r;
          pair[1] = d.r;
          pair[2] = s.i;
          pair[3] = d.i;
          return s;
        });
    calculate_prime_sums<prime_sums::complex_to_complex>(
        tables(), pairs, x0.r, x0.i, results, fct, fct);
    out_re[0] = sum.r * fct;
    out_im[0] = sum.i * fct;
    // The backward transform is the forward one with X_k and X_(n-k) exchanged.
    const T0 *const at_k = fwd ? results : results + 2 * m;
    const T0 *const at_mirrored = fwd ? results + 2 * m : results;
    for (size_t b = 0; b < m; ++b)
      {
      const ptrdiff_t k = ptrdiff_t(powers[b]) * out_distance;
      const ptrdiff_t mirrored = ptrdiff_t(n - powers[b]) * out_distance;
      out_re[k] = at_k[b];
      out_im[k] = at_k[m + b];
      out_re[mirrored] = at_mirrored[b];
      out_im[mirrored] = at_mirrored[m + b];
      }
    }

  // Between n real numbers and the first half of their spectrum, or of its conjugate: X[k] at
  // x + 2*k for 0 < k < n/2, and X[0], which is real, in x0. The real numbers may overlap with x.
  void forward(const T0 *in, T0 *x, T0 &x0, T0 fct, bool conjugate, T0 *scratch) const
    {
    T0 *const pairs = scratch, *const results = scratch + 2 * m;
    const T0 in0 = in[0];
    const T0 sum = sum_of_pairs(in0,
        [&](size_t k)
        {
          const size_t a = exponents[k];
          const T0 u = in[powers[a]], v = in[n - powers[a]];
          pairs[2 * a] = u + v;
          pairs[2 * a + 1] = u - v;
          return u + v;
        });
    x0 = sum * fct;
    calculate_prime_sums<prime_sums::real_to_half>(
        tables(), pairs, in0, T0(0), results, fct, conjugate ? fct : -fct);
    for (size_t b = 0; b < m; ++b)
      {
      const size_t k = std::min<size_t>(powers[b], n - powers[b]);
      x[2 * k] = results[b];
      x[2 * k + 1] = results[m + b];
      }
    }

  void backward(const T0 *x, T0 x0, T0 *out, T0 fct, bool conjugate, T0 *scratch) const
    {
    T0 *const pairs = scratch, *const results = scratch + 2 * m;
    const T0 fct_im = conjugate ? T0(-2) : T0(2), *const signs = tables().signs;
    const T0 sum = sum_of_pairs(x0,
        [&](size_t k)
        {
          const size_t a = exponents[k];
          const T0 s = 2 * x[2 * (k + 1)], d = fct_im * x[2 * (k + 1) + 1] * signs[a];
          pairs[2 * a] = s;
          pairs[2 * a + 1] = d;
          return s;
        });
    out[0] = sum * fct;
    calculate_prime_sums<prime_sums::half_to_real>(tables(), pairs, x0, T0(0), results, fct, fct);
    for (size_t b = 0; b < m; ++b)
      {
      out[powers[b]] = results[b];
      out[n - powers[b]] = results[m + b];
      }
    }
  };
