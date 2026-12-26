// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: one complex line of any length, by the cheapest algorithm.

template<typename T0>
class complex_line_plan
  {
  private:
  enum algorithm
    {
    by_passes,
    by_sums,        // those of the definition, for a prime length
    by_convolution  // Bluestein's algorithm
    };
  struct choice
    {
    algorithm how;
    size_t convolution_length;  // 0 for the other two
    };

  algorithm how;
  // Only the plan for this algorithm is not empty.
  mixed_radix_plan<T0> passes;
  prime_plan<T0> sums;
  std::unique_ptr<bluestein_plan<T0>> bluestein;
  size_t distance;  // from the real to the imaginary parts of a line in scratch memory

  static choice with_convolution(size_t length)
    {
    return {length != 0 ? by_convolution : by_passes, length};
    }
  static choice cheapest(const radices &factors)
    {
    if (factors.top == 0) return {by_passes, 0};
    if ((factors.count == 1) && (factors.n <= tuning::max_prime_complex())) return {by_sums, 0};
    return with_convolution(bluestein_plan<T0>::conv_length(factors.n, passes_cost<T0>(factors)));
    }

  complex_line_plan(const radices &factors, const choice &chosen)
      : how(chosen.how),
        passes(how == by_passes ? mixed_radix_plan<T0>(factors) : mixed_radix_plan<T0>()),
        sums(how == by_sums ? prime_plan<T0>(factors.n) : prime_plan<T0>()),
        bluestein(how == by_convolution
                ? new bluestein_plan<T0>(factors.n, chosen.convolution_length)
                : nullptr),
        distance(how == by_passes ? passes.im_distance()
                : how == by_sums  ? scratch_distance<T0>(factors.n)
                                  : bluestein->im_distance())
    {
    }
  explicit complex_line_plan(const radices &factors) : complex_line_plan(factors, cheapest(factors))
    {
    }

  public:
  // An empty plan. Even a CPU without V can make it: none of the constructors that run for it asks
  // for the length of a vector register.
  complex_line_plan() : how(by_passes), distance(0) {}

  // The plan for length 0 is empty, too.
  explicit complex_line_plan(size_t n) : complex_line_plan(radices(n)) {}

  // Bluestein's algorithm with a convolution of this length or, if that is 0, passes
  complex_line_plan(size_t n, size_t convolution_length)
      : complex_line_plan(radices(n), with_convolution(convolution_length))
    {
    }

  bool empty() const { return distance == 0; }

  // The plan for several lines in lock step if this one has it, otherwise null
  const complex_plan<T0> *rows_plan() const
    {
    return how == by_passes ? passes.rows_plan() : nullptr;
    }

  size_t im_distance() const { return distance; }
  size_t scratch_size() const
    {
    switch (how)
      {
    case by_sums: return 2 * distance + sums.scratch_size();
    case by_convolution: return bluestein->scratch_size();
    default: return passes.scratch_size();
      }
    }

  // The transform of the line, multiplied by fct, to interleaved numbers at out, which may be the
  // line itself. The line may also be in scratch memory, in separate arrays at `scratch` and
  // scratch + im_distance(). If out is null, this does the same as transform_to_scratch().
  const T0 *transform(const line_source<T0> &line, T0 *out, T0 fct, bool fwd, T0 *scratch) const
    {
    if (out == nullptr) return transform_to_scratch(line, fwd, scratch);
    switch (how)
      {
    case by_sums: sums.transform(line, out, out + 1, 2, fct, fwd, scratch + 2 * distance); break;
    case by_convolution: bluestein->transform(line, out, fct, fwd, scratch); break;
    default: passes.transform(line, out, fct, fwd, scratch);
      }
    return nullptr;
    }

  // The transform to scratch memory. Returns the address of the real parts; the imaginary parts are
  // im_distance() elements behind them.
  const T0 *transform_to_scratch(const line_source<T0> &line, bool fwd, T0 *scratch) const
    {
    switch (how)
      {
    case by_sums:
      sums.transform(line, scratch, scratch + distance, 1, T0(1), fwd, scratch + 2 * distance);
      return scratch;
    case by_convolution: return bluestein->transform_to_scratch(line, fwd, scratch);
    default: return passes.transform_to_scratch(line, fwd, scratch);
      }
    }
  };
