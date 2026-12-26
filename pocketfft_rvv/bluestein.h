// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: Bluestein's algorithm, for lengths with a large prime factor.
//
// With the chirp b[k] = exp(pi i k^2/n),
//   X[k] = conj b[k] * sum_j (x[j] conj b[j]) b[k-j].
// The sum is a cyclic convolution of any length from 2n-1 on, so it can have one without large
// factors. The backward transform is the forward one with the real and imaginary parts exchanged on
// both sides.

// out[k] = in[k] * w[k], or in[k] * conj w[k], for 0 <= k < count. in and out are of the classes in
// access.h; the numbers are the lanes of leg 0. They may be the same memory. The imaginary parts of
// w are im_distance elements behind the real parts.
template<bool conj, typename T0, typename In, typename Out>
POCKETFFT_RVV_TARGET void multiply_chirp(
    const In in, const Out out, const T0 *w, size_t im_distance, size_t count)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t k = 0, vl; k < count; k += vl)
    {
    vl = R::setvl(count - k);
    vec re, im;
    in.from_lane(k).get(0, re, im, vl);
    const vec c = R::load(w + k, vl), s = R::load(w + im_distance + k, vl);
    if (conj)
      multiply_conj<R>(re, im, c, s, re, im, vl);
    else
      multiply<R>(re, im, c, s, re, im, vl);
    out.from_lane(k).put(0, re, im, vl);
    }
  }

// re[k] = im[k] = 0 for begin <= k < end
template<typename T0>
POCKETFFT_RVV_TARGET void clear_split(T0 *re, T0 *im, size_t begin, size_t end)
  {
  using R = vector_ops<T0, 2>;
  for (size_t k = begin, vl; k < end; k += vl)
    {
    vl = R::setvl(end - k);
    const typename R::vec zero = R::set(T0(0), vl);
    R::store(re + k, zero, vl);
    R::store(im + k, zero, vl);
    }
  }

template<typename T0>
class bluestein_plan
  {
  private:
  using R = vector_ops<T0, 1>;

  size_t n, convolution_length;
  mixed_radix_plan<T0> convolution;  // the transforms for it
  arr<T0> chirp;                     // b[k] for 0 <= k < n: real parts, then imaginary parts
  // The transform of b[k] for -n < k < n, divided by the length of the convolution. The imaginary
  // parts are im_distance() elements behind the real parts.
  arr<T0> chirp_spectrum;

  void make_chirp()
    {
    arr<T0> roots(4 * n);
    roots_of_unity(roots.data(), 2 * n, 2 * n - 1);
    size_t square = 0;  // k^2 modulo 2n, the period of the chirp
    for (size_t k = 0; k < n; ++k)
      {
      chirp[k] = roots[2 * square];
      chirp[n + k] = roots[2 * square + 1];
      square += 2 * k + 1;
      if (square >= 2 * n) square -= 2 * n;
      }
    }

  void make_chirp_spectrum()
    {
    const size_t distance = im_distance();
    const T0 fct = T0(1) / T0(convolution_length);
    scratch_memory<T0> memory;
    T0 *const re = memory.get(scratch_size()), *const im = re + distance;
    clear_split(re, im, 0, convolution_length);
    for (size_t k = 0; k < n; ++k)
      {
      re[k] = chirp[k] * fct;
      im[k] = chirp[n + k] * fct;
      }
    for (size_t k = 1; k < n; ++k)
      {
      re[convolution_length - k] = re[k];
      im[convolution_length - k] = im[k];
      }
    const T0 *const spectrum = convolution.transform_to_scratch({nullptr, re, im}, true, re);
    for (size_t k = 0; k < convolution_length; ++k)
      {
      chirp_spectrum[k] = spectrum[k];
      chirp_spectrum[distance + k] = spectrum[distance + k];
      }
    }

  // The sums in the formula. Returns the address of their real parts; the imaginary parts are
  // im_distance() elements behind them. For a backward transform they are exchanged.
  T0 *convolve(const line_source<T0> &line, bool fwd, T0 *scratch) const
    {
    const size_t distance = im_distance();
    T0 *const re = scratch, *const im = scratch + distance;
    const out_split<R> product{re, im, 0};
    if (line.interleaved == nullptr)
      multiply_chirp<true>(
          fwd ? in_split<R>{line.re, line.im, 0} : in_split<R>{line.im, line.re, 0}, product,
          chirp.data(), n, n);
    else if (fwd)
      multiply_chirp<true>(
          in_interleaved<R, false>{line.interleaved, 0}, product, chirp.data(), n, n);
    else
      multiply_chirp<true>(
          in_interleaved<R, true>{line.interleaved, 0}, product, chirp.data(), n, n);
    clear_split(re, im, n, convolution_length);
    T0 *const spectrum = convolution.transform_to_scratch({nullptr, re, im}, true, scratch);
    multiply_chirp<false>(in_split<R>{spectrum, spectrum + distance, 0},
        out_split<R>{spectrum, spectrum + distance, 0}, chirp_spectrum.data(), distance,
        convolution_length);
    return convolution.transform_to_scratch(
        {nullptr, spectrum, spectrum + distance}, false, scratch);
    }

  public:
  // ---- the choice of a convolution ----

  // What the transform of n elements costs with a convolution of this length, in the unit of
  // passes_cost()
  static double cost(size_t n, size_t length)
    {
    return 2 * passes_cost<T0>(radices(length)) +
        tuning::convolution_product_cost() * double(length + n);
    }

  // A lower bound of this for any length
  static double min_cost(size_t n)
    {
    size_t log2_n = 0;  // rounded down
    while ((n >> log2_n) > 1)
      ++log2_n;
    return double(n) * tuning::min_convolution_cost(log2_n);
    }

  // The cheapest length of the form 2^a * {1, 3, 5, 9, 15} with a >= 4, or 0 if none of them costs
  // less than the limit
  static size_t cheapest_convolution(size_t n, double limit)
    {
    if (limit <= min_cost(n)) return 0;  // saves the search in most cases
    size_t best = 0;
    for (size_t odd : {size_t(1), size_t(3), size_t(5), size_t(9), size_t(15)})
      {
      size_t length = 16 * odd;
      while (length < 2 * n - 1)
        length *= 2;
      const double estimate = cost(n, length);
      if (estimate < limit)
        {
        best = length;
        limit = estimate;
        }
      }
    return best;
    }

  // ---- the plan, with the functions of mixed_radix_plan ----

  bluestein_plan(size_t line_length, size_t length)
      : n(line_length),
        convolution_length(length),
        convolution(radices(length)),
        chirp(2 * n),
        chirp_spectrum(2 * im_distance())
    {
    make_chirp();
    make_chirp_spectrum();
    }

  size_t im_distance() const { return convolution.im_distance(); }
  size_t scratch_size() const { return convolution.scratch_size(); }

  // These two are not inlined, for the same reason as those of four_step_plan.

  POCKETFFT_NOINLINE void transform(
      const line_source<T0> &line, T0 *out, T0 fct, bool fwd, T0 *scratch) const
    {
    const T0 *const re = convolve(line, fwd, scratch), *const im = re + im_distance();
    const in_split<R> sums{re, im, 0};
    if (fwd)
      multiply_chirp<true>(sums, out_interleaved<R, false, true>{out, 0, fct}, chirp.data(), n, n);
    else
      multiply_chirp<true>(sums, out_interleaved<R, true, true>{out, 0, fct}, chirp.data(), n, n);
    }

  POCKETFFT_NOINLINE T0 *transform_to_scratch(
      const line_source<T0> &line, bool fwd, T0 *scratch) const
    {
    T0 *const re = convolve(line, fwd, scratch), *const im = re + im_distance();
    const out_split<R> result = fwd ? out_split<R>{re, im, 0} : out_split<R>{im, re, 0};
    multiply_chirp<true>(in_split<R>{re, im, 0}, result, chirp.data(), n, n);
    return re;
    }
  };
