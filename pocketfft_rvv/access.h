// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: how a butterfly reads its inputs, applies its twiddle factors and writes
// its outputs.
//
// In the vector code R is a class vector_ops<T, LMUL> and vl the number of lanes in use. Distances
// are in elements of T, strides in bytes. A complex vector is a pair of variables such as ar and
// ai, its real and its imaginary part: a struct cannot hold vectors whose length is unknown at
// compile time, and GCC 14 copies the parts of a register tuple back and forth.

// ---- the legs of a butterfly in memory ----

// These classes read or write leg j of a butterfly, a + i*b. They know where lane 0 of leg 0 is and
// the distances to the next leg and the next lane; without lane_distance, lanes are consecutive.
// from_lane(k) is the same without the first k lanes.

// Real and imaginary parts in separate arrays
template<typename R>
struct in_split
  {
  using T = typename R::T;
  using vec = typename R::vec;
  const T *re, *im;
  ptrdiff_t leg_distance;

  POCKETFFT_RVV_INLINE in_split from_lane(size_t k) const { return {re + k, im + k, leg_distance}; }
  POCKETFFT_RVV_INLINE void get(ptrdiff_t j, vec &a, vec &b, size_t vl) const
    {
    a = R::load(re + j * leg_distance, vl);
    b = R::load(im + j * leg_distance, vl);
    }
  };

template<typename R>
struct in_split_strided
  {
  using T = typename R::T;
  using vec = typename R::vec;
  const T *re, *im;
  ptrdiff_t leg_distance, lane_distance;

  POCKETFFT_RVV_INLINE in_split_strided from_lane(size_t k) const
    {
    const ptrdiff_t offset = ptrdiff_t(k) * lane_distance;
    return {re + offset, im + offset, leg_distance, lane_distance};
    }
  POCKETFFT_RVV_INLINE void get(ptrdiff_t j, vec &a, vec &b, size_t vl) const
    {
    const ptrdiff_t stride = lane_distance * ptrdiff_t(sizeof(T));
    a = R::load_strided(re + j * leg_distance, stride, vl);
    b = R::load_strided(im + j * leg_distance, stride, vl);
    }
  };

// Interleaved complex numbers; swap: exchange real and imaginary parts
template<typename R, bool swap>
struct in_interleaved
  {
  using T = typename R::T;
  using vec = typename R::vec;
  const T *p;
  ptrdiff_t leg_distance;

  POCKETFFT_RVV_INLINE in_interleaved from_lane(size_t k) const
    {
    return {p + 2 * k, leg_distance};
    }
  POCKETFFT_RVV_INLINE void get(ptrdiff_t j, vec &a, vec &b, size_t vl) const
    {
    const auto parts = R::load_interleaved(p + j * leg_distance, vl);
    a = swap ? R::get1(parts) : R::get0(parts);
    b = swap ? R::get0(parts) : R::get1(parts);
    }
  };

template<typename R>
struct out_split
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *re, *im;
  ptrdiff_t leg_distance;

  POCKETFFT_RVV_INLINE out_split from_lane(size_t k) const
    {
    return {re + k, im + k, leg_distance};
    }
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    R::store(re + j * leg_distance, a, vl);
    R::store(im + j * leg_distance, b, vl);
    }
  };

template<typename R>
struct out_split_strided
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *re, *im;
  ptrdiff_t leg_distance, lane_distance;

  POCKETFFT_RVV_INLINE out_split_strided from_lane(size_t k) const
    {
    const ptrdiff_t offset = ptrdiff_t(k) * lane_distance;
    return {re + offset, im + offset, leg_distance, lane_distance};
    }
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    const ptrdiff_t stride = lane_distance * ptrdiff_t(sizeof(T));
    R::store_strided(re + j * leg_distance, stride, a, vl);
    R::store_strided(im + j * leg_distance, stride, b, vl);
    }
  };

// scale: multiply by fct
template<typename R, bool swap, bool scale>
struct out_interleaved
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *p;
  ptrdiff_t leg_distance;
  T fct;

  POCKETFFT_RVV_INLINE out_interleaved from_lane(size_t k) const
    {
    return {p + 2 * k, leg_distance, fct};
    }
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    if (scale)
      {
      a = R::mul(a, fct, vl);
      b = R::mul(b, fct, vl);
      }
    if (swap)
      R::store_interleaved(p + j * leg_distance, b, a, vl);
    else
      R::store_interleaved(p + j * leg_distance, a, b, vl);
    }
  };

// ---- twiddle factors ----

// The outputs j > 0 of a butterfly are multiplied by the conjugates of twiddle factors. A table of
// these consists of chunks of so many lanes: first the cosines of leg 1 for all lanes of the chunk,
// then its sines, then those of leg 2, and so on. The lanes of a chunk fill 128 bytes, a vector of
// 1024 bits, on every CPU: a core may use a plan that another one with other vectors has made.
template<typename T>
constexpr ptrdiff_t twiddle_chunk()
  {
  return ptrdiff_t(128 / sizeof(T));
  }

// These classes multiply output j, a + i*b, by the conjugate of its twiddle factor.

// All factors are 1, as in the butterflies for i = 0.
struct twiddle_none
  {
  template<typename R>
  POCKETFFT_RVV_INLINE void apply(ptrdiff_t, typename R::vec &, typename R::vec &, size_t) const
    {
    }
  };

// Every lane has a factor of its own. w points to lane 0 of leg 1 in a table.
template<typename T>
struct twiddle_per_lane
  {
  const T *w;

  template<typename R>
  POCKETFFT_RVV_INLINE void apply(
      ptrdiff_t j, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    const typename R::vec cosines = R::load(w + (2 * j - 2) * twiddle_chunk<T>(), vl);
    const typename R::vec sines = R::load(w + (2 * j - 1) * twiddle_chunk<T>(), vl);
    multiply_conj<R>(a, b, cosines, sines, a, b, vl);
    }
  };

// All lanes have the same factor, which is read from the table for each vector.
template<typename T>
struct twiddle_shared
  {
  const T *w;

  POCKETFFT_RVV_INLINE T cos(ptrdiff_t j) const { return w[(2 * j - 2) * twiddle_chunk<T>()]; }
  POCKETFFT_RVV_INLINE T sin(ptrdiff_t j) const { return w[(2 * j - 1) * twiddle_chunk<T>()]; }
  template<typename R>
  POCKETFFT_RVV_INLINE void apply(
      ptrdiff_t j, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    multiply_conj<R>(a, b, cos(j), sin(j), a, b, vl);
    }
  };

// The same, read once for several vectors: the factors of the legs 1 to N
template<typename T, size_t N>
struct twiddle_shared_loaded
  {
  T cosines[N], sines[N];

  template<typename R>
  POCKETFFT_RVV_INLINE void apply(
      ptrdiff_t j, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    multiply_conj<R>(a, b, cosines[j - 1], sines[j - 1], a, b, vl);
    }
  };

// ---- what a butterfly works with ----

// Reads, multiplies and writes the legs of a butterfly for vl lanes.
template<typename Ops, typename In, typename Out, typename Twiddles>
struct butterfly_io
  {
  using R = Ops;
  using vec = typename R::vec;
  size_t vl;
  In in;
  Out out;
  Twiddles twiddles;

  // Loads and stores do not move across this. GCC's scheduler moves all loads of a butterfly to its
  // beginning and all stores to its end, and starts all sums at the same time. The larger radices
  // have no registers left for that.
  static POCKETFFT_RVV_INLINE void fence()
    {
#if !defined(__clang__)
    __asm__ volatile("" : : : "memory");
#endif
    }

  // a = input j
  POCKETFFT_RVV_INLINE void read(ptrdiff_t j, vec &ar, vec &ai) const
    {
    in.get(j, ar, ai, vl);
    fence();
    }
  // p = input j + input k, q = input j - input k
  POCKETFFT_RVV_INLINE void read_pair(
      ptrdiff_t j, ptrdiff_t k, vec &pr, vec &pi, vec &qr, vec &qi) const
    {
    vec ar, ai, br, bi;
    read(j, ar, ai);
    read(k, br, bi);
    pr = R::add(ar, br, vl);
    pi = R::add(ai, bi, vl);
    qr = R::sub(ar, br, vl);
    qi = R::sub(ai, bi, vl);
    }

  // output 0 = a; it has no twiddle factor
  POCKETFFT_RVV_INLINE void write_first(vec ar, vec ai) const
    {
    out.put(0, ar, ai, vl);
    fence();
    }
  // output j = a, times its twiddle factor
  POCKETFFT_RVV_INLINE void write(ptrdiff_t j, vec ar, vec ai) const
    {
    twiddles.template apply<R>(j, ar, ai, vl);
    out.put(j, ar, ai, vl);
    fence();
    }
  // output j = u - i*v and output k = u + i*v, times their twiddle factors
  POCKETFFT_RVV_INLINE void write_pair(
      ptrdiff_t j, ptrdiff_t k, vec ur, vec ui, vec vr, vec vi) const
    {
    write(j, R::add(ur, vi, vl), R::sub(ui, vr, vl));
    write(k, R::sub(ur, vi, vl), R::add(ui, vr, vl));
    }
  };
