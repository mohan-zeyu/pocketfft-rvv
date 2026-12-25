// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes over several lines in lock step.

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
