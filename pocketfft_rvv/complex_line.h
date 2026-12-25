// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: a complex line of any length, by the cheapest algorithm.

// ---- complex transform of one line of any length ----

template<typename T0>
class complex_line_plan
  {
  private:
  struct way
    {
    bool sums;
    size_t conv;
    };  // the sums of a prime length, a convolution of length conv, or else passes
  mixed_radix_plan<T0> mix;
  prime_plan<T0> prime;
  std::unique_ptr<bluestein_plan<T0>> blue;  // one of them is not empty
  size_t d;

  static way best(size_t n)
    {
    const radices f(n);
    if ((f.top != 0) && (f.count == 1) && (n <= tuning::max_prime_complex())) return {true, 0};
    return {false, f.top == 0 ? 0 : bluestein_plan<T0>::conv_length(n, passes_cost<T0>(f))};
    }
  complex_line_plan(size_t n, way w)
      : mix((w.sums || (w.conv != 0)) ? mixed_radix_plan<T0>() : mixed_radix_plan<T0>(radices(n))),
        prime(w.sums ? prime_plan<T0>(n) : prime_plan<T0>()),
        blue(w.conv != 0 ? new bluestein_plan<T0>(n, w.conv) : nullptr),
        d(blue ? blue->im_distance() : scratch_distance<T0>(n))
    {
    }

  public:
  // 0 for an empty plan
  explicit complex_line_plan(size_t n) : complex_line_plan(n, n == 0 ? way{false, 0} : best(n)) {}
  complex_line_plan(size_t n, size_t conv)
      : complex_line_plan(n, way{false, conv}) {}  // by a convolution of length conv
  bool empty() const { return d == 0; }
  // the plan for lines side by side, if this one has it
  const complex_plan<T0> *rows_plan() const
    {
    return (blue || !prime.empty()) ? nullptr : mix.rows_plan();
    }
  size_t im_distance() const { return d; }
  size_t scratch_size() const
    {
    return blue          ? blue->scratch_size()
        : !prime.empty() ? 2 * d + prime.scratch_size()
                         : mix.scratch_size();
    }
  // y set: the result times fct goes there. Otherwise it stays in scratch memory, without the
  // factor: re parts at the returned address, im parts im_distance() elements further on. The input
  // may be in scratch memory, too: at s and s+im_distance().
  const T0 *transform(line_source<T0> x, T0 *y, T0 fct, bool fwd, T0 *s) const
    {
    if (blue) return blue->transform(x, y, fct, fwd, s);
    if (!prime.empty())
      {
      if (y != nullptr)
        {
        prime.transform(x, y, y + 1, 2, fct, fwd, s + 2 * d);
        return nullptr;
        }
      prime.transform(x, s, s + d, 1, T0(1), fwd, s + 2 * d);
      return s;
      }
    if (y == nullptr) return mix.transform_to_scratch(x, fwd, s);
    mix.transform(x, y, fct, fwd, s);
    return nullptr;
    }
  };
