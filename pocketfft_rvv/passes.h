// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes over one line, and over several lines in lock step.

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

// ---- passes of several lines in lock step ----

// A row holds one element of every line. In scratch memory a row consists of a vector of re parts,
// a vector of im parts, the next vector of re parts, ...; outside it is a run of interleaved
// complex numbers or two runs of real ones. The passes work in place (decimation in frequency,
// depth first); the last one writes the digit-reversed result directly to where it belongs.
template<typename T0>
struct rows_packed
  {
  T0 *s;
  ptrdiff_t leg, row, blk;  // from one leg, butterfly, block of a pass to the next
  size_t swap;  // all bits set: exchange re and im. No bool, for which compilers make two copies of
                // the loops
  rows_packed(T0 *s_, ptrdiff_t leg_, ptrdiff_t row_, ptrdiff_t blk_, bool sw)
      : s(s_), leg(leg_), row(row_), blk(blk_), swap(size_t(0) - size_t(sw))
    {
    }
  template<typename R>
  POCKETFFT_RVV_INLINE in_split<R> in(ptrdiff_t o, size_t l, size_t vl) const
    {
    const T0 *a = s + o + 2 * l;
    return {a + (vl & swap), a + (vl & ~swap), leg};
    }
  template<typename R>
  POCKETFFT_RVV_INLINE out_split<R> out(ptrdiff_t o, size_t l, size_t vl) const
    {
    T0 *a = s + o + 2 * l;
    return {a + (vl & swap), a + (vl & ~swap), leg};
    }
  };
template<typename T0>
struct rows_split
  {
  T0 *r, *i;
  ptrdiff_t leg, row, blk;
  template<typename R>
  POCKETFFT_RVV_INLINE in_split<R> in(ptrdiff_t o, size_t l, size_t) const
    {
    return {r + o + l, i + o + l, leg};
    }
  template<typename R>
  POCKETFFT_RVV_INLINE out_split<R> out(ptrdiff_t o, size_t l, size_t) const
    {
    return {r + o + l, i + o + l, leg};
    }
  };
template<typename T0>
struct rows_interleaved
  {
  const T0 *p;
  ptrdiff_t leg, row, blk;
  template<typename R>
  POCKETFFT_RVV_INLINE in_interleaved<R, false> in(ptrdiff_t o, size_t l, size_t) const
    {
    return {p + o + 2 * l, leg};
    }
  };
// Output 0 of a butterfly goes to p, output j > 0 to q + j*leg: the backward transform is the
// forward one with element k in row n-k, but element 0 stays where it is.
template<typename R, bool scale>
struct out_first_apart
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *p, *q;
  ptrdiff_t leg;
  T fct;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    if (scale)
      {
      a = R::mul(a, fct, vl);
      b = R::mul(b, fct, vl);
      }
    R::store_interleaved(j == 0 ? p : q + j * leg, a, b, vl);
    }
  };
template<typename T0, bool scale>
struct rows_out
  {
  T0 *p, *q;
  ptrdiff_t leg, row, blk;
  T0 fct;
  template<typename R>
  POCKETFFT_RVV_INLINE out_first_apart<R, scale> out(ptrdiff_t o, size_t l, size_t) const
    {
    return {p + o + 2 * l, q + o + 2 * l, leg, fct};
    }
  };
template<typename R, typename BF, typename P, typename Q, typename Tw>
POCKETFFT_RVV_INLINE void rows_butterfly(
    const BF bf, const P &p, ptrdiff_t po, const Q &q, ptrdiff_t qo, size_t lanes, const Tw &tw)
  {
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const auto in = p.template in<R>(po, l, vl);
    const auto out = q.template out<R>(qo, l, vl);
    const butterfly_io<R, typename std::decay<decltype(in)>::type,
        typename std::decay<decltype(out)>::type, Tw>
        c{vl, in, out, tw};
    bf.run(c);
    }
  }
template<typename T0, typename BF, typename P, typename Q>
POCKETFFT_RVV_TARGET void rows_pass(const BF bf, size_t blocks, size_t ido, const P src,
    const Q dst, size_t lanes, const twiddle_table<T0> tw)
  {
  using R = vector_ops<T0, 1>;
  const P p = src;
  const Q q =
      dst;  // the arguments are in memory; without a copy clang reads them again after every store
  for (size_t b = 0; b < blocks; ++b)
    {
    const ptrdiff_t po = ptrdiff_t(b) * p.blk, qo = ptrdiff_t(b) * q.blk;
    rows_butterfly<R>(bf, p, po, q, qo, lanes, twiddle_none());
    for (size_t i = 1; i < ido; ++i)
      rows_butterfly<R>(bf, p, po + ptrdiff_t(i) * p.row, q, qo + ptrdiff_t(i) * q.row, lanes,
          load_twiddles<BF, T0>::get(tw.at(i)));
    }
  }
// One row of a matrix, scratch format -> a column of the transposed one: element l goes to r[l*bs],
// i[l*bs] (bs in bytes), times exp(-+ i(x + y[l])) with (ca, sa) = cos, sin x and cos y[] at cy,
// sin y[] at sy; + if sg = -1.
template<typename T0>
POCKETFFT_RVV_TARGET void transpose_row(const T0 *z, T0 *r, T0 *i, ptrdiff_t bs, const T0 *cy,
    const T0 *sy, T0 ca, T0 sa, T0 sg, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const V cb = R::load(cy + l, vl), sb = R::load(sy + l, vl), x = R::load(z + 2 * l, vl),
            y = R::load(z + 2 * l + vl, vl);
    const V c = R::fms(R::mul(cb, ca, vl), sb, sa, vl),
            s = R::fma(R::mul(sb, sg * ca, vl), cb, sg * sa, vl);
    R::store_strided(
        bytes_after_v<T0>(r, ptrdiff_t(l) * bs), bs, R::fma(R::mul(x, c, vl), y, s, vl), vl);
    R::store_strided(
        bytes_after_v<T0>(i, ptrdiff_t(l) * bs), bs, R::fms(R::mul(y, c, vl), x, s, vl), vl);
    }
  }
// a row of complex numbers outside, ls bytes apart; 0 is possible, too: one spectrum for all lanes
template<typename T0>
struct complex_row
  {
  T0 *p;
  ptrdiff_t ls;
  template<typename R>
  POCKETFFT_RVV_INLINE void put(size_t l, typename R::vec a, typename R::vec b, size_t vl) const
    {
    if (ls == ptrdiff_t(2 * sizeof(T0)))
      {
      R::store_interleaved(p + 2 * l, a, b, vl);
      return;
      }
    T0 *const q = bytes_after_v<T0>(p, ptrdiff_t(l) * ls);
    R::store_strided(q, ls, a, vl);
    R::store_strided(q + 1, ls, b, vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(size_t l, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    if (ls == ptrdiff_t(2 * sizeof(T0)))
      {
      const auto v = R::load_interleaved(p + 2 * l, vl);
      a = R::get0(v);
      b = R::get1(v);
      return;
      }
    T0 *const q = bytes_after_v<T0>(p, ptrdiff_t(l) * ls);
    a = R::load_strided(q, ls, vl);
    b = R::load_strided(q + 1, ls, vl);
    }
  };
// scratch format -> such a row; factors fr and fi for the re and im parts
template<typename T0, typename X>
POCKETFFT_RVV_TARGET void write_complex_row(const X x, const T0 *z, size_t lanes, T0 fr, T0 fi)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    x.template put<R>(
        l, R::mul(R::load(z + 2 * l, vl), fr, vl), R::mul(R::load(z + 2 * l + vl, vl), fi, vl), vl);
    }
  }
