// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the real transforms of one length, for a line by itself and for lines in
// lock step. The class pocketfft_r has one of these objects.

// Lines that lie one after the other must be transposed for passes in lock step, and the longer
// they are, the better they fill the vectors by themselves. This is the number of lines of n real
// numbers from which on lock step pays, or 0 if it never does because n is larger than `longest`.
template<typename T0>
size_t min_lines_for_lock_step(size_t n, size_t longest)
  {
  if (n > longest) return 0;
  const size_t lanes = lanes_per_register<T0>();
  const bool long_line = n > tuning::registers_of_a_long_line() * lanes;
  return std::max(tuning::min_lines(), long_line ? 2 * lanes : lanes);
  }

// For types without vector instructions, such as long double, pocketfft_r uses its scalar code.
template<typename T0, bool vectorized = is_vectorized<T0>()>
class real_transform
  {
  public:
  explicit real_transform(size_t) {}
  bool available() const { return false; }
  void exec(T0 *, T0, bool) const {}
  };

template<typename T0>
class real_transform<T0, true>
  {
  private:
  size_t n;
  bool usable;   // the CPU has V
  bool by_sums;  // `line` is a real_prime_plan

  // One of these two is for lines in lock step, depending on whether the length is even or odd.
  made_on_first_use<real_even_plan<T0>> even;
  made_on_first_use<real_odd_plan<T0>> odd;
  std::unique_ptr<const real_line_plan<T0>> single;  // can do single lines only

  // The fastest plan for a single line: one of the three above, or null for formulas
  const real_line_plan<T0> *line;

  // The length of the convolution for Bluestein's algorithm, or 0 if real_odd_plan is faster. For
  // lengths with a prime factor that has no butterfly of its own; a line of a prime length has no
  // other way than the convolution.
  size_t convolution_length(const radices &factors) const
    {
    const size_t largest = factors.radix[0], m = n / largest;
    if (m == 1)
      return bluestein_plan<T0>::cheapest_convolution(n, std::numeric_limits<double>::max());
    const double pass = double(n) * tuning::real_pass_cost(largest);
    const double blocks = passes_cost<T0>(radices(m), (largest + 1) / 2);
    return bluestein_plan<T0>::cheapest_convolution(n, pass + blocks);
    }

  // Makes the fastest plan for a single line of odd length.
  const real_line_plan<T0> *make_odd_line()
    {
    const radices factors(n);
    const size_t largest = factors.radix[0];
    const bool own_butterflies = factors.largest_any == 0;
    if ((largest == n) && (n <= tuning::max_prime_real()))
      {
      // If there is a butterfly for this length, a complex transform with it is faster than the
      // sums.
      by_sums = !own_butterflies;
      if (by_sums)
        single.reset(new real_prime_plan<T0>(n));
      else
        single.reset(new real_as_complex_plan<T0>(n, 0));
      return single.get();
      }
    const size_t convolution = own_butterflies ? 0 : convolution_length(factors);
    if (convolution == 0) return &odd.set(new real_odd_plan<T0>(n, largest));
    single.reset(new real_as_complex_plan<T0>(n, convolution));
    return single.get();
    }

  public:
  explicit real_transform(size_t length)
      : n(length), usable(enabled()), by_sums(false), line(nullptr)
    {
    if (!usable || (n <= max_length_of_formulas())) return;
    line = n % 2 == 0 ? &even.set(new real_even_plan<T0>(n)) : make_odd_line();
    }

  // False: pocketfft_r has to use its scalar code, and nothing else here may be called.
  bool available() const { return usable; }

  // min_lines_for_lock_step(), but 0 for a prime length: its sums fill the vectors with one line.
  size_t min_lines(size_t longest) const
    {
    return by_sums ? 0 : min_lines_for_lock_step<T0>(n, longest);
    }

  // Calls f(plan) with the plan for lines in lock step, a real_even_plan or a real_odd_plan. False:
  // a prime factor of the length is too large for passes, and the lines have to be transformed one
  // by one.
  template<typename F>
  bool with_rows_plan(const F &f) const
    {
    const radices factors(n);
    if (factors.largest_any > tuning::max_lock_step_factor()) return false;
    if (n % 2 == 0)
      f(even.get([this]() { return new real_even_plan<T0>(n); }));
    else
      f(odd.get([&]() { return new real_odd_plan<T0>(n, factors.radix[0]); }));
    return true;
    }

  // One line, see real_line_plan
  size_t scratch_size() const { return line == nullptr ? 0 : line->scratch_size(); }
  void forward(const T0 *in, T0 *spectrum, T0 &x0, T0 &xm, T0 fct, bool conj, T0 *scratch) const
    {
    if (line == nullptr)
      forward_by_formula(n, in, spectrum, x0, xm, fct, conj);
    else
      line->forward(in, spectrum, x0, xm, fct, conj, scratch);
    }
  void backward(const T0 *spectrum, T0 x0, T0 xm, T0 *out, T0 fct, bool conj, T0 *scratch) const
    {
    if (line == nullptr)
      backward_by_formula(n, spectrum, x0, xm, out, fct, conj);
    else
      line->backward(spectrum, x0, xm, out, fct, conj, scratch);
    }

  // One line in place: from real numbers to the spectrum in FFTPACK's order, X[0], re X[1], im
  // X[1], re X[2] and so on, or back
  void exec(T0 *c, T0 fct, bool fwd) const
    {
    scratch_memory<T0> memory;
    T0 *const scratch = memory.get(scratch_size());
    T0 *const spectrum = c - 1;  // X[k] is at spectrum + 2*k
    T0 x0 = c[0], xm = n % 2 == 0 ? c[n - 1] : T0(0);
    if (!fwd)
      {
      backward(spectrum, x0, xm, c, fct, false, scratch);
      return;
      }
    forward(c, spectrum, x0, xm, fct, false, scratch);
    c[0] = x0;
    if (n % 2 == 0) c[n - 1] = xm;
    }
  };
