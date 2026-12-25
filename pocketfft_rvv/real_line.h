// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: transforms of one line of real numbers: what all algorithms for them
// have in common, and those for very short lines, for short prime lengths and for lengths with a
// large prime factor.

// ---- the interface ----

// A transform between n real numbers and the first half of their spectrum. X[0] and, if n is even,
// X[n/2] are real numbers, too. They are arguments of their own, because every caller has them in
// another place. The elements between them are interleaved complex numbers, X[k] at spectrum + 2*k.
// The real numbers and the spectrum may overlap: all input is read before the first result is
// written.
template<typename T0>
class real_line_plan
  {
  public:
  virtual ~real_line_plan() = default;

  // The numbers of T0 that forward() and backward() need as scratch memory
  virtual size_t scratch_size() const = 0;

  // X[k] = fct * sum_j in[j] exp(-2 pi i j*k/n); conj: the conjugates of these. X[0] goes to x0 and
  // X[n/2] to xm, which keeps its value if n is odd.
  virtual void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &xm, T0 fct, bool conj, T0 *scratch) const = 0;

  // out[j] = fct * sum_k X[k] exp(2 pi i j*k/n) for 0 <= k < n, where X[n-k] = conj X[k]; conj: the
  // input has the conjugates of these. xm is not used if n is odd.
  virtual void backward(
      const T0 *spectrum, T0 x0, T0 xm, T0 *out, T0 fct, bool conj, T0 *scratch) const = 0;
  };

// ---- up to five numbers ----

// The spectrum of such a line has at most two complex numbers, which are not worth a vector. These
// functions do what real_line_plan::forward() and backward() do. They are not inline because their
// callers would have to save registers for them, also for all longer lines.
constexpr size_t max_length_of_formulas() { return 5; }

template<typename T0>
POCKETFFT_NOINLINE void forward_by_formula(
    size_t n, const T0 *in, T0 *spectrum, T0 &x0, T0 &xm, T0 fct, bool conj)
  {
  using K = constants<T0>;
  const T0 fct_im = conj ? -fct : fct;
  const T0 a = in[0], b = n > 1 ? in[1] : T0(0), c = n > 2 ? in[2] : T0(0);
  const T0 d = n > 3 ? in[3] : T0(0), e = n > 4 ? in[4] : T0(0);
  if (n == 1)
    x0 = a * fct;
  else if (n == 2)
    {
    x0 = (a + b) * fct;
    xm = (a - b) * fct;
    }
  else if (n == 3)
    {
    const T0 sum = b + c;
    x0 = (a + sum) * fct;
    spectrum[2] = (a - T0(0.5) * sum) * fct;
    spectrum[3] = K::sin1_3() * (c - b) * fct_im;
    }
  else if (n == 4)
    {
    const T0 even = a + c, odd = b + d;
    x0 = (even + odd) * fct;
    xm = (even - odd) * fct;
    spectrum[2] = (a - c) * fct;
    spectrum[3] = (d - b) * fct_im;
    }
  else
    {
    const T0 sum1 = b + e, sum2 = c + d, difference1 = e - b, difference2 = d - c;
    x0 = (a + sum1 + sum2) * fct;
    spectrum[2] = (a + K::cos1_5() * sum1 + K::cos2_5() * sum2) * fct;
    spectrum[3] = (K::sin1_5() * difference1 + K::sin2_5() * difference2) * fct_im;
    spectrum[4] = (a + K::cos2_5() * sum1 + K::cos1_5() * sum2) * fct;
    spectrum[5] = (K::sin2_5() * difference1 - K::sin1_5() * difference2) * fct_im;
    }
  }

template<typename T0>
POCKETFFT_NOINLINE void backward_by_formula(
    size_t n, const T0 *spectrum, T0 x0, T0 xm, T0 *out, T0 fct, bool conj)
  {
  using K = constants<T0>;
  const T0 two = conj ? T0(-2) : T0(2);  // for imaginary parts
  const T0 re1 = n > 2 ? 2 * spectrum[2] : T0(0), im1 = n > 2 ? two * spectrum[3] : T0(0);
  if (n == 1)
    out[0] = x0 * fct;
  else if (n == 2)
    {
    out[0] = (x0 + xm) * fct;
    out[1] = (x0 - xm) * fct;
    }
  else if (n == 3)
    {
    const T0 a = x0 - T0(0.5) * re1, b = K::sin1_3() * im1;
    out[0] = (x0 + re1) * fct;
    out[1] = (a - b) * fct;
    out[2] = (a + b) * fct;
    }
  else if (n == 4)
    {
    const T0 even = x0 + xm, odd = x0 - xm;
    out[0] = (even + re1) * fct;
    out[1] = (odd - im1) * fct;
    out[2] = (even - re1) * fct;
    out[3] = (odd + im1) * fct;
    }
  else
    {
    const T0 re2 = 2 * spectrum[4], im2 = two * spectrum[5];
    const T0 a1 = x0 + K::cos1_5() * re1 + K::cos2_5() * re2;
    const T0 b1 = K::sin1_5() * im1 + K::sin2_5() * im2;
    const T0 a2 = x0 + K::cos2_5() * re1 + K::cos1_5() * re2;
    const T0 b2 = K::sin2_5() * im1 - K::sin1_5() * im2;
    out[0] = (x0 + re1 + re2) * fct;
    out[1] = (a1 - b1) * fct;
    out[2] = (a2 - b2) * fct;
    out[3] = (a2 + b2) * fct;
    out[4] = (a1 + b1) * fct;
    }
  }

// ---- a short prime length: the sums of the definition ----

template<typename T0>
class real_prime_plan final : public real_line_plan<T0>
  {
  private:
  prime_plan<T0> sums;

  public:
  explicit real_prime_plan(size_t length) : sums(length) {}

  size_t scratch_size() const override { return sums.scratch_size(); }
  void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &, T0 fct, bool conj, T0 *scratch) const override
    {
    sums.forward(in, spectrum, x0, fct, conj, scratch);
    }
  void backward(
      const T0 *spectrum, T0 x0, T0, T0 *out, T0 fct, bool conj, T0 *scratch) const override
    {
    sums.backward(spectrum, x0, out, fct, conj, scratch);
    }
  };

// ---- an odd length: a complex transform of the same length ----

template<typename T0>
class real_as_complex_plan final : public real_line_plan<T0>
  {
  private:
  size_t n;
  complex_line_plan<T0> plan;

  public:
  // convolution_length: for Bluestein's algorithm, or 0 for passes
  real_as_complex_plan(size_t length, size_t convolution_length)
      : n(length), plan(n, convolution_length)
    {
    }

  size_t scratch_size() const override { return plan.scratch_size(); }

  void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &, T0 fct, bool conj, T0 *scratch) const override
    {
    T0 *const re = scratch, *const im = scratch + plan.im_distance();
    for (size_t j = 0; j < n; ++j)
      {
      re[j] = in[j];
      im[j] = T0(0);
      }
    // The backward transform of real numbers is the conjugate of the forward one.
    const T0 *const zr = plan.transform({nullptr, re, im}, nullptr, T0(1), !conj, scratch);
    const T0 *const zi = zr + plan.im_distance();
    x0 = zr[0] * fct;
    for (size_t k = 1; 2 * k < n; ++k)
      {
      spectrum[2 * k] = zr[k] * fct;
      spectrum[2 * k + 1] = zi[k] * fct;
      }
    }

  void backward(
      const T0 *spectrum, T0 x0, T0, T0 *out, T0 fct, bool conj, T0 *scratch) const override
    {
    T0 *const re = scratch, *const im = scratch + plan.im_distance();
    re[0] = x0;
    im[0] = T0(0);
    for (size_t k = 1; 2 * k < n; ++k)
      {
      re[k] = re[n - k] = spectrum[2 * k];
      im[k] = spectrum[2 * k + 1];
      im[n - k] = -spectrum[2 * k + 1];
      }
    const T0 *const z = plan.transform({nullptr, re, im}, nullptr, T0(1), conj, scratch);
    for (size_t j = 0; j < n; ++j)
      out[j] = z[j] * fct;
    }
  };
