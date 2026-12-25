// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: how a butterfly reads its inputs, applies its twiddle factors and writes
// its outputs.

// ---- memory access policies ----

// A butterfly of radix ip reads legs 0..ip-1 and writes legs 0..ip-1. A policy knows where lane 0
// of leg 0 is, the distance between two legs (in elements of T) and how the lanes of one leg are
// spread in memory.
struct leg_offset
  {
  ptrdiff_t o;
  };
template<typename R>
struct in_split  // separate re and im arrays, consecutive lanes
  {
  using T = typename R::T;
  using vec = typename R::vec;
  using tok = leg_offset;
  const T *r, *i;
  ptrdiff_t leg;
  POCKETFFT_RVV_INLINE tok get(ptrdiff_t j, size_t) const { return {j * leg}; }
  POCKETFFT_RVV_INLINE vec re(tok t, size_t vl) const { return R::load(r + t.o, vl); }
  POCKETFFT_RVV_INLINE vec im(tok t, size_t vl) const { return R::load(i + t.o, vl); }
  };
template<typename R>
struct in_split_strided  // separate re and im arrays, lanes bs bytes apart
  {
  using T = typename R::T;
  using vec = typename R::vec;
  using tok = leg_offset;
  const T *r, *i;
  ptrdiff_t leg, bs;
  POCKETFFT_RVV_INLINE tok get(ptrdiff_t j, size_t) const { return {j * leg}; }
  POCKETFFT_RVV_INLINE vec re(tok t, size_t vl) const { return R::load_strided(r + t.o, bs, vl); }
  POCKETFFT_RVV_INLINE vec im(tok t, size_t vl) const { return R::load_strided(i + t.o, bs, vl); }
  };
template<typename R, bool swap>
struct in_interleaved  // interleaved complex numbers, consecutive lanes; swap: exchange re and im
  {
  using T = typename R::T;
  using vec = typename R::vec;
  using tok = typename R::vec2;
  const T *p;
  ptrdiff_t leg;
  POCKETFFT_RVV_INLINE tok get(ptrdiff_t j, size_t vl) const
    {
    return R::load_interleaved(p + j * leg, vl);
    }
  POCKETFFT_RVV_INLINE vec re(tok t, size_t) const { return swap ? R::get1(t) : R::get0(t); }
  POCKETFFT_RVV_INLINE vec im(tok t, size_t) const { return swap ? R::get0(t) : R::get1(t); }
  };
template<typename R>
struct out_split
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *r, *i;
  ptrdiff_t leg;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    R::store(r + j * leg, a, vl);
    R::store(i + j * leg, b, vl);
    }
  };
template<typename R>
struct out_split_strided
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *r, *i;
  ptrdiff_t leg, bs;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    R::store_strided(r + j * leg, bs, a, vl);
    R::store_strided(i + j * leg, bs, b, vl);
    }
  };
template<typename R, bool swap, bool scale>
struct out_interleaved
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *p;
  ptrdiff_t leg;
  T fct;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    if (scale)
      {
      a = R::mul(a, fct, vl);
      b = R::mul(b, fct, vl);
      }
    if (swap)
      R::store_interleaved(p + j * leg, b, a, vl);
    else
      R::store_interleaved(p + j * leg, a, b, vl);
    }
  };

// ---- twiddle policies: write (a + i*b) * conj(w_j) to leg j = 1..ip-1 ----

struct twiddle_none
  {
  template<typename R, typename Out>
  static POCKETFFT_RVV_INLINE void put(
      twiddle_none, const Out &o, ptrdiff_t j, typename R::vec a, typename R::vec b, size_t vl)
    {
    o.put(j, a, b, vl);
    }
  };
// Tables: chunks of twiddle_chunk lanes; in a chunk first the cosines of leg 1, then its sines,
// then leg 2, ... The size of a chunk, a vector of 1024 bits, is the same on every CPU: a plan may
// be used on a core with another vector length than the one that made it.
template<typename T>
constexpr ptrdiff_t twiddle_chunk()
  {
  return ptrdiff_t(128 / sizeof(T));
  }
template<typename T>
struct twiddle_per_lane  // one twiddle per lane
  {
  const T *w;  // leg 1, first lane
  template<typename R, typename Out>
  static POCKETFFT_RVV_INLINE void put(twiddle_per_lane t, const Out &o, ptrdiff_t j,
      typename R::vec a, typename R::vec b, size_t vl)
    {
    typename R::vec x = R::load(t.w + (2 * j - 2) * twiddle_chunk<T>(), vl),
                    y = R::load(t.w + (2 * j - 1) * twiddle_chunk<T>(), vl);
    o.put(j, R::fma(R::mul(a, x, vl), b, y, vl), R::fms(R::mul(b, x, vl), a, y, vl), vl);
    }
  };
template<typename T>
struct twiddle_shared  // the same twiddle for all lanes, read from the table
  {
  const T *w;
  POCKETFFT_RVV_INLINE T cos(ptrdiff_t j) const { return w[(2 * j - 2) * twiddle_chunk<T>()]; }
  POCKETFFT_RVV_INLINE T sin(ptrdiff_t j) const { return w[(2 * j - 1) * twiddle_chunk<T>()]; }
  template<typename R, typename Out>
  static POCKETFFT_RVV_INLINE void put(
      twiddle_shared t, const Out &o, ptrdiff_t j, typename R::vec a, typename R::vec b, size_t vl)
    {
    const T x = t.cos(j), y = t.sin(j);
    o.put(j, R::fma(R::mul(a, x, vl), b, y, vl), R::fms(R::mul(b, x, vl), a, y, vl), vl);
    }
  };
template<typename T, size_t N>
struct twiddle_shared_loaded  // the same, loaded once for several vectors of lanes
  {
  T x[N], y[N];
  template<typename R, typename Out>
  static POCKETFFT_RVV_INLINE void put(const twiddle_shared_loaded &t, const Out &o, ptrdiff_t j,
      typename R::vec a, typename R::vec b, size_t vl)
    {
    o.put(j, R::fma(R::mul(a, t.x[j - 1], vl), b, t.y[j - 1], vl),
        R::fms(R::mul(b, t.x[j - 1], vl), a, t.y[j - 1], vl), vl);
    }
  };

template<typename R_, typename In, typename Out, typename Tw>
struct butterfly_io
  {
  using R = R_;
  using vec = typename R::vec;
  size_t vl;
  In in;
  Out out;
  Tw tw;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b) const
    {
    Tw::template put<R>(tw, out, j, a, b, vl);
    }
  };
