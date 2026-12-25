// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: rows of an array, and how they get into and out of scratch memory.

// ---- lanes of a row ----

// The numbers in the lanes l ... l+vl-1 of a row that has its lane 0 at p and its lanes `distance`
// bytes apart. Consecutive numbers get the faster instruction.
template<typename R>
POCKETFFT_RVV_INLINE typename R::vec load_lanes(
    const typename R::T *p, size_t l, ptrdiff_t distance, size_t vl)
  {
  using T = typename R::T;
  if (distance == ptrdiff_t(sizeof(T))) return R::load(p + l, vl);
  return R::load_strided(bytes_after_v<T>(p, ptrdiff_t(l) * distance), distance, vl);
  }
template<typename R>
POCKETFFT_RVV_INLINE void store_lanes(
    typename R::T *p, size_t l, ptrdiff_t distance, typename R::vec v, size_t vl)
  {
  using T = typename R::T;
  if (distance == ptrdiff_t(sizeof(T)))
    R::store(p + l, v, vl);
  else
    R::store_strided(bytes_after_v<T>(p, ptrdiff_t(l) * distance), distance, v, vl);
  }

// The complex numbers in the lanes l ... l+vl-1 of a packed row at z, where l is the first lane of
// a vector
template<typename R>
POCKETFFT_RVV_INLINE void load_packed(
    const typename R::T *z, size_t l, typename R::vec &re, typename R::vec &im, size_t vl)
  {
  re = R::load(z + 2 * l, vl);
  im = R::load(z + 2 * l + vl, vl);
  }
template<typename R>
POCKETFFT_RVV_INLINE void store_packed(
    typename R::T *z, size_t l, typename R::vec re, typename R::vec im, size_t vl)
  {
  R::store(z + 2 * l, re, vl);
  R::store(z + 2 * l + vl, im, vl);
  }

// ---- rows of an array ----

// Rows of complex numbers have a class for each way to store them in an array: complex_row and
// real_row_pair. Its functions
//   get<R>(l, re, im, vl)   and   put<R>(l, re, im, vl)
// read and write the numbers in the lanes l ... l+vl-1.

// A function object that finds row k of interleaved complex numbers. Distances are in bytes.
template<typename T0>
struct complex_rows
  {
  T0 *first;
  ptrdiff_t row_distance, lane_distance;
  complex_row<T0> operator()(size_t k) const
    {
    return {bytes_after<T0>(first, ptrdiff_t(k) * row_distance), lane_distance};
    }
  };

// Two rows a and b of real numbers in the place of one row of complex numbers, for the transforms
// with real results: each of them is a mixture of the real and the imaginary parts.
//   put:  a = ca*re + sa*im,   b = sb*re - cb*im
//   get:  re = ca*a + sa*b,    im = sb*a - cb*b
// a and b may be the same row, for an element of a spectrum that is real. Then it gets a.
template<typename T0>
struct real_row_pair
  {
  T0 *a, *b;
  ptrdiff_t lane_distance;  // bytes
  T0 ca, sa, cb, sb;
  template<typename R>
  static POCKETFFT_RVV_INLINE typename R::vec ld(const T0 *p, ptrdiff_t l, ptrdiff_t ls, size_t vl)
    {
    return load_lanes<R>(p, size_t(l), ls, vl);
    }
  template<typename R>
  static POCKETFFT_RVV_INLINE void sto(
      T0 *p, ptrdiff_t l, ptrdiff_t ls, typename R::vec v, size_t vl)
    {
    store_lanes<R>(p, size_t(l), ls, v, vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void put(size_t l, typename R::vec re, typename R::vec im, size_t vl) const
    {
    store_lanes<R>(b, l, lane_distance, R::fms(R::mul(re, sb, vl), im, cb, vl), vl);
    store_lanes<R>(a, l, lane_distance, R::fma(R::mul(re, ca, vl), im, sa, vl), vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(size_t l, typename R::vec &re, typename R::vec &im, size_t vl) const
    {
    const typename R::vec va = load_lanes<R>(a, l, lane_distance, vl);
    const typename R::vec vb = load_lanes<R>(b, l, lane_distance, vl);
    re = R::fma(R::mul(va, ca, vl), vb, sa, vl);
    im = R::fms(R::mul(va, sb, vl), vb, cb, vl);
    }
  };

// ---- between an array and scratch memory ----

// A row of complex numbers of an array -> the packed row z, with factors for the two parts
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET void read_complex_row(
    const Row row, T0 *z, size_t lanes, T0 factor_re, T0 factor_im)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    typename R::vec re, im;
    row.template get<R>(l, re, im, vl);
    store_packed<R>(z, l, R::mul(re, factor_re, vl), R::mul(im, factor_im, vl), vl);
    }
  }

// A row of real parts and a row of imaginary parts, each with its lanes `distance` bytes apart
// <-> the packed row z
template<typename T0>
POCKETFFT_RVV_TARGET void gather_row(
    T0 *z, const T0 *re, const T0 *im, ptrdiff_t distance, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t o = ptrdiff_t(l) * distance;
    R::store(z + 2 * l, R::load_strided(bytes_after_v<T0>(re, o), distance, vl), vl);
    R::store(z + 2 * l + vl, R::load_strided(bytes_after_v<T0>(im, o), distance, vl), vl);
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET void scatter_row(T0 *re, T0 *im, ptrdiff_t distance, const T0 *z, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t o = ptrdiff_t(l) * distance;
    R::store_strided(bytes_after_v<T0>(re, o), distance, R::load(z + 2 * l, vl), vl);
    R::store_strided(bytes_after_v<T0>(im, o), distance, R::load(z + 2 * l + vl, vl), vl);
    }
  }
