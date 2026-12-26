// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the radices of a length, and what passes with them cost.

// The radices of the passes for n elements, in the order of the passes: 8 and 4, then the odd prime
// factors, the largest first, then a single 2. The second pass over a line has as many lanes as the
// first radix says, so a 2 would be a bad beginning. n = 1 has a pass with radix 1, n = 0 has none.
struct radices
  {
  static constexpr size_t max_count = 40;  // 3^40 is the largest power of 3 below 2^64

  size_t n, count;
  size_t radix[max_count];
  size_t largest_any;  // the largest radix without a butterfly of its own, or 0

  // whether a pass with this radix has to use radix_any
  static bool needs_radix_any(size_t ip) { return ip > tuning::max_own_radix(); }

  explicit radices(size_t length) : n(length), count(0), largest_any(0)
    {
    radix[0] = 1;  // for n = 1: radix_any with radix 1 copies its input
    if (n == 0) return;
    size_t rest = n, twos = 0;
    for (; rest % 2 == 0; rest /= 2)
      ++twos;
    // 2^twos = 8^eights * 4^fours, or a single 2
    const size_t fours = (twos == 1) ? 0 : (3 - twos % 3) % 3;
    const size_t eights = (twos - 2 * fours) / 3;
    for (size_t i = 0; i < eights; ++i)
      radix[count++] = 8;
    for (size_t i = 0; i < fours; ++i)
      radix[count++] = 4;

    const size_t first_odd = count;
    for (size_t p = 3; p * p <= rest; p += 2)
      for (; rest % p == 0; rest /= p)
        radix[count++] = p;
    if (rest > 1) radix[count++] = rest;
    if ((count > first_odd) && needs_radix_any(radix[count - 1])) largest_any = radix[count - 1];
    std::reverse(radix + first_odd, radix + count);

    if (twos == 1) radix[count++] = 2;
    if (n == 1) count = 1;
    }
  };

// ---- estimates, to choose between algorithms ----

// The lanes that a loop over `count` elements pays for in a pass with radix ip. A group of
// registers costs the same however few of its lanes are active. The small radices use groups of two
// registers where one is not enough, see fits_one_register().
inline size_t paid_lanes(size_t ip, size_t count, size_t register_lanes)
  {
  const size_t lmul = (ip <= radix4::ip) && (count > register_lanes) ? radix4::lmul : 1;
  const size_t vector_lanes = lmul * register_lanes;
  return (count + vector_lanes - 1) / vector_lanes * vector_lanes;
  }

// Whether a pass between the first and the last one over a line should have its lanes along i
// instead of k. That takes strided loads and stores, but fills the vectors better if l1 is small.
template<typename T0>
bool strided_is_cheaper(size_t ip, size_t l1, size_t ido, size_t register_lanes)
  {
  return (l1 > 1) && (ido > 1) &&
      (l1 * paid_lanes(ip, ido, register_lanes) * tuning::strided_cost<T0>() <
          ido * paid_lanes(ip, l1, register_lanes) * tuning::consecutive_cost());
  }

// What the passes with these radices over one line cost: a rough number of cycles, multiplied by
// the lanes of a register. batch: the same for so many lines at once, see complex_plan.
template<typename T0>
double passes_cost(const radices &factors, size_t batch = 1)
  {
  const size_t register_lanes = lanes_per_register<T0>();
  double cost = 0;
  size_t l1 = batch;
  for (size_t q = 0; q < factors.count; ++q)
    {
    const size_t ip = factors.radix[q], ido = factors.n * batch / (l1 * ip);
    const size_t lanes = std::min(
        l1 * paid_lanes(ip, ido, register_lanes), ido * paid_lanes(ip, l1, register_lanes));
    cost += double(lanes * ip) * tuning::butterfly_cost(ip);
    l1 *= ip;
    }
  return cost;
  }
