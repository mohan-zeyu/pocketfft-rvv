// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes over one line.

// ---- passes ----

using yes = std::true_type;
using no = std::false_type;

// the twiddles of a pass; legs: how many there are per lane
template<typename T0>
struct twiddle_table
  {
  const T0 *w;
  size_t legs;
  static size_t size(size_t legs, size_t ido)
    {
    const size_t C = size_t(twiddle_chunk<T0>());
    return 2 * legs * ((ido + C - 1) & ~(C - 1));
    }
  POCKETFFT_RVV_INLINE const T0 *chunk(size_t i) const
    {
    return w + 2 * legs * i;
    }  // i: first lane of a chunk
  POCKETFFT_RVV_INLINE twiddle_shared<T0> at(size_t i) const
    {
    const size_t k = i & size_t(twiddle_chunk<T0>() - 1);
    return {chunk(i - k) + k};
    }
  };
template<typename BF, typename T>
struct load_twiddles  // fixed radix: load them into registers
  {
  using type = twiddle_shared_loaded<T, BF::ip - 1>;
  static POCKETFFT_RVV_INLINE type get(twiddle_shared<T> t)
    {
    type r;
    for (size_t j = 0; j + 1 < BF::ip; ++j)
      {
      r.x[j] = t.cos(ptrdiff_t(j) + 1);
      r.y[j] = t.sin(ptrdiff_t(j) + 1);
      }
    return r;
    }
  };
template<typename T>
struct load_twiddles<radix_any<T>, T>
  {
  using type = twiddle_shared<T>;
  static POCKETFFT_RVV_INLINE type get(twiddle_shared<T> t) { return t; }
  };

// call fn_(butterfly, arguments...) for the radix ip_; gen_: the radix_any object for radices
// without a butterfly of their own
#define POCKETFFT_RVV_FOR_RADIX(ip_, gen_, fn_, ...) \
  do                                                 \
    switch (ip_)                                     \
      {                                              \
    case 2: fn_(radix2(), __VA_ARGS__); break;       \
    case 3: fn_(radix3(), __VA_ARGS__); break;       \
    case 4: fn_(radix4(), __VA_ARGS__); break;       \
    case 5: fn_(radix5(), __VA_ARGS__); break;       \
    case 7: fn_(radix7(), __VA_ARGS__); break;       \
    case 8: fn_(radix8(), __VA_ARGS__); break;       \
    case 11: fn_(radix11(), __VA_ARGS__); break;     \
    default: fn_(gen_, __VA_ARGS__);                 \
      }                                              \
    while (0)

// ---- passes of a single line: Stockham's order. Input leg j at k + l1*(i + ido*j), output leg j
// at k + l1*(j + ip*i), 0 <= k < l1, ----

// 0 <= i < ido; the twiddles depend on i and j only. From the second pass on the lanes run along k:
// consecutive elements with one and the same twiddle. Segment loads and stores occur in the first
// and last pass only and stay at LMUL 1: larger groups cost more than their share on several cores.
// The price of a register group does not depend on the number of its active lanes, so loops of a
// single vector use one register. cnt: the most lanes that they need at once
template<typename T0>
POCKETFFT_RVV_INLINE bool one_register(size_t cnt)
  {
  return cnt <= vector_ops<T0, 1>::vlmax();
  }
// lanes along the twiddles: at most a chunk of them at once
template<typename T0>
POCKETFFT_RVV_INLINE bool one_register_tw(size_t cnt)
  {
  return one_register<T0>(min_size(cnt, size_t(twiddle_chunk<T0>())));
  }
// first pass (l1 = 1): lanes along i; from interleaved numbers or separate arrays
template<typename R, bool swap>
POCKETFFT_RVV_INLINE in_interleaved<R, swap> lanes_from(const in_interleaved<R, swap> &a, size_t i)
  {
  return {a.p + 2 * i, a.leg};
  }
template<typename R>
POCKETFFT_RVV_INLINE in_split<R> lanes_from(const in_split<R> &a, size_t i)
  {
  return {a.r + i, a.i + i, a.leg};
  }
template<typename T0, typename BF, typename In>
POCKETFFT_RVV_TARGET void pass_first(
    const BF bf, size_t ido, const In in, T0 *qr, T0 *qi, const twiddle_table<T0> tw)
  {
  using R = vector_ops<T0, 1>;
  const size_t C = size_t(twiddle_chunk<T0>());
  const ptrdiff_t bo = ptrdiff_t(bf.ip * sizeof(T0));
  for (size_t i = 0; i < ido; i += C)
    {
    const T0 *w = tw.chunk(i);
    for (size_t l = i, vl, end = min_size(i + C, ido); l < end; l += vl, w += vl)
      {
      vl = R::setvl(end - l);
      const butterfly_io<R, In, out_split_strided<R>, twiddle_per_lane<T0>> c{
          vl, lanes_from(in, l), {qr + bf.ip * l, qi + bf.ip * l, 1, bo}, {w}};
      bf.run(c);
      }
    }
  }
template<typename R, typename T0, typename BF, typename Tw>
POCKETFFT_RVV_INLINE void pass_middle_row(
    const BF bf, size_t ido, size_t l1, const T0 *pr, const T0 *pi, T0 *qr, T0 *qi, const Tw &tw)
  {
  for (size_t k = 0, vl; k < l1; k += vl)
    {
    vl = R::setvl(l1 - k);
    const butterfly_io<R, in_split<R>, out_split<R>, Tw> c{
        vl, {pr + k, pi + k, ptrdiff_t(l1 * ido)}, {qr + k, qi + k, ptrdiff_t(l1)}, tw};
    bf.run(c);
    }
  }
template<typename R, typename T0, typename BF>
POCKETFFT_RVV_INLINE void pass_middle_with(const BF bf, size_t ido, size_t l1, const T0 *pr,
    const T0 *pi, T0 *qr, T0 *qi, const twiddle_table<T0> &tw)
  {
  pass_middle_row<R>(bf, ido, l1, pr, pi, qr, qi, twiddle_none());
  for (size_t i = 1; i < ido; ++i)
    pass_middle_row<R>(bf, ido, l1, pr + l1 * i, pi + l1 * i, qr + l1 * bf.ip * i,
        qi + l1 * bf.ip * i, load_twiddles<BF, T0>::get(tw.at(i)));
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void pass_middle(const BF bf, size_t ido, size_t l1, const T0 *pr,
    const T0 *pi, T0 *qr, T0 *qi, const twiddle_table<T0> tw)
  {
  if ((BF::lmul == 1) || one_register<T0>(l1))
    pass_middle_with<vector_ops<T0, 1>>(bf, ido, l1, pr, pi, qr, qi, tw);
  else
    pass_middle_with<vector_ops<T0, BF::lmul>>(bf, ido, l1, pr, pi, qr, qi, tw);
  }
// inner pass with a k loop much shorter than the vectors: lanes along i, strided
template<typename R, typename T0, typename BF>
POCKETFFT_RVV_INLINE void pass_middle_strided_with(const BF bf, size_t ido, size_t l1, const T0 *pr,
    const T0 *pi, T0 *qr, T0 *qi, const twiddle_table<T0> &tw)
  {
  const size_t C = size_t(twiddle_chunk<T0>());
  const ptrdiff_t bi = ptrdiff_t(l1 * sizeof(T0)), bo = bi * ptrdiff_t(bf.ip);
  for (size_t k = 0; k < l1; ++k, ++pr, ++pi, ++qr, ++qi)
    for (size_t i = 0; i < ido; i += C)
      {
      const T0 *w = tw.chunk(i);
      for (size_t l = i, vl, end = min_size(i + C, ido); l < end; l += vl, w += vl)
        {
        vl = R::setvl(end - l);
        const size_t p = l1 * l, q = p * bf.ip;
        const butterfly_io<R, in_split_strided<R>, out_split_strided<R>, twiddle_per_lane<T0>> c{vl,
            {pr + p, pi + p, ptrdiff_t(l1 * ido), bi}, {qr + q, qi + q, ptrdiff_t(l1), bo}, {w}};
        bf.run(c);
        }
      }
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void pass_middle_strided(const BF bf, size_t ido, size_t l1, const T0 *pr,
    const T0 *pi, T0 *qr, T0 *qi, const twiddle_table<T0> tw)
  {
  if ((BF::lmul == 1) || one_register_tw<T0>(ido))
    pass_middle_strided_with<vector_ops<T0, 1>>(bf, ido, l1, pr, pi, qr, qi, tw);
  else
    pass_middle_strided_with<vector_ops<T0, BF::lmul>>(bf, ido, l1, pr, pi, qr, qi, tw);
  }
// last pass (ido = 1): separate arrays -> interleaved numbers
template<typename T0, typename BF, typename Swap, typename Scale>
POCKETFFT_RVV_TARGET void pass_last(
    const BF bf, Swap, Scale, size_t l1, const T0 *pr, const T0 *pi, T0 *out, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < l1; k += vl)
    {
    vl = R::setvl(l1 - k);
    const butterfly_io<R, in_split<R>, out_interleaved<R, Swap::value, Scale::value>, twiddle_none>
        c{vl, {pr + k, pi + k, ptrdiff_t(l1)}, {out + 2 * k, ptrdiff_t(2 * l1), fct}, {}};
    bf.run(c);
    }
  }
