// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: rows of an array, and how they get into and out of scratch memory.
//
// In an array the numbers in neighbouring lanes of a row are `stride` bytes apart. In scratch
// memory a row is packed: a vector of real parts, a vector of imaginary parts, the next vector of
// real parts, and so on.

// ---- vl lanes of a row, from `lane` on ----

// Real numbers of an array; lane 0 is at `row`. Consecutive ones get the faster instruction.
template<typename R>
POCKETFFT_RVV_INLINE typename R::vec load_lanes(
    const typename R::T *row, size_t lane, ptrdiff_t stride, size_t vl)
  {
  using T = typename R::T;
  if (stride == ptrdiff_t(sizeof(T))) return R::load(row + lane, vl);
  return R::load_strided(bytes_after_v<T>(row, ptrdiff_t(lane) * stride), stride, vl);
  }
template<typename R>
POCKETFFT_RVV_INLINE void store_lanes(
    typename R::T *row, size_t lane, ptrdiff_t stride, typename R::vec v, size_t vl)
  {
  using T = typename R::T;
  if (stride == ptrdiff_t(sizeof(T)))
    R::store(row + lane, v, vl);
  else
    R::store_strided(bytes_after_v<T>(row, ptrdiff_t(lane) * stride), stride, v, vl);
  }

// Complex numbers of a packed row. The vl lanes have to be those of one of its vectors, as they are
// in a loop that begins with lane 0 and asks setvl() for the rest of the row.
template<typename R>
POCKETFFT_RVV_INLINE void load_packed(
    const typename R::T *row, size_t lane, typename R::vec &re, typename R::vec &im, size_t vl)
  {
  re = R::load(row + 2 * lane, vl);
  im = R::load(row + 2 * lane + vl, vl);
  }
template<typename R>
POCKETFFT_RVV_INLINE void store_packed(
    typename R::T *row, size_t lane, typename R::vec re, typename R::vec im, size_t vl)
  {
  R::store(row + 2 * lane, re, vl);
  R::store(row + 2 * lane + vl, im, vl);
  }

// ---- rows of complex numbers in an array ----

// There is a class for each way to store them, complex_row and real_row_pair. Both have the
// functions
//   get<R>(lane, re, im, vl)  and  put<R>(lane, re, im, vl).

// A row of interleaved numbers whose lanes are `stride` bytes apart. With a stride of 0, all lanes
// read the same number. put() and get() are for vl lanes from `lane` on.
template<typename T0>
struct complex_row
  {
  T0 *p;
  ptrdiff_t stride;

  template<typename R>
  POCKETFFT_RVV_INLINE void put(size_t lane, typename R::vec a, typename R::vec b, size_t vl) const
    {
    if (consecutive())
      {
      R::store_interleaved(p + 2 * lane, a, b, vl);
      return;
      }
    T0 *const target = bytes_after_v<T0>(p, ptrdiff_t(lane) * stride);
    R::store_strided(target, stride, a, vl);
    R::store_strided(target + 1, stride, b, vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(
      size_t lane, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    if (consecutive())
      {
      const auto parts = R::load_interleaved(p + 2 * lane, vl);
      a = R::get0(parts);
      b = R::get1(parts);
      return;
      }
    const T0 *const source = bytes_after_v<T0>(p, ptrdiff_t(lane) * stride);
    a = R::load_strided(source, stride, vl);
    b = R::load_strided(source + 1, stride, vl);
    }

  private:
  POCKETFFT_RVV_INLINE bool consecutive() const { return stride == ptrdiff_t(2 * sizeof(T0)); }
  };

// A function object that returns row k of an array of interleaved complex numbers. Strides are in
// bytes: from one element of a line to the next, and from line to line.
template<typename T0>
struct complex_rows
  {
  T0 *first;
  ptrdiff_t stride, line_stride;

  complex_row<T0> operator()(size_t k) const
    {
    return {bytes_after<T0>(first, ptrdiff_t(k) * stride), line_stride};
    }
  };

// Two rows of real numbers that stand for one of complex numbers, as transforms with real results
// need it. Each of them is a sum of the real and the imaginary parts, with two factors:
//   put:  a = ca*re + sa*im,   b = sb*re - cb*im;
//   get:  re = ca*a + sa*b,    im = sb*a - cb*b.
// a and b are the same row for an element of the spectrum that is a real number: that row gets a.
template<typename T0>
struct real_row_pair
  {
  T0 *a, *b;
  ptrdiff_t stride;
  T0 ca, sa, cb, sb;

  template<typename R>
  POCKETFFT_RVV_INLINE void put(
      size_t lane, typename R::vec re, typename R::vec im, size_t vl) const
    {
    store_lanes<R>(b, lane, stride, R::fms(R::mul(re, sb, vl), im, cb, vl), vl);
    store_lanes<R>(a, lane, stride, R::fma(R::mul(re, ca, vl), im, sa, vl), vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(
      size_t lane, typename R::vec &re, typename R::vec &im, size_t vl) const
    {
    const typename R::vec va = load_lanes<R>(a, lane, stride, vl);
    const typename R::vec vb = load_lanes<R>(b, lane, stride, vl);
    re = R::fma(R::mul(va, ca, vl), vb, sa, vl);
    im = R::fms(R::mul(va, sb, vl), vb, cb, vl);
    }
  };

// ---- between an array and scratch memory ----

// A row of complex numbers of an array -> the packed row z, its real parts times fct_re and its
// imaginary parts times fct_im. The way back is write_complex_row().
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET inline void read_complex_row(
    const Row row, T0 *z, size_t lanes, T0 fct_re, T0 fct_im)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    typename R::vec re, im;
    row.template get<R>(l, re, im, vl);
    store_packed<R>(z, l, R::mul(re, fct_re, vl), R::mul(im, fct_im, vl), vl);
    }
  }

// Writes a packed row, its real parts times fct_re and its imaginary parts times fct_im, to a row
// of other memory: an object with put() like complex_row.
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET inline void write_complex_row(
    const Row target, const T0 *packed, size_t lanes, T0 fct_re, T0 fct_im)
  {
  using R = vector_ops<T0, 1>;
  for (size_t lane = 0, vl; lane < lanes; lane += vl)
    {
    vl = R::setvl(lanes - lane);
    const T0 *const re = packed + 2 * lane, *const im = re + vl;
    target.template put<R>(
        lane, R::mul(R::load(re, vl), fct_re, vl), R::mul(R::load(im, vl), fct_im, vl), vl);
    }
  }

// A row of real parts and a row of imaginary parts of an array <-> the packed row z
template<typename T0>
POCKETFFT_RVV_TARGET inline void gather_row(
    T0 *z, const T0 *re, const T0 *im, ptrdiff_t stride, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t offset = ptrdiff_t(l) * stride;
    store_packed<R>(z, l, R::load_strided(bytes_after_v<T0>(re, offset), stride, vl),
        R::load_strided(bytes_after_v<T0>(im, offset), stride, vl), vl);
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET inline void scatter_row(
    T0 *re, T0 *im, ptrdiff_t stride, const T0 *z, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t offset = ptrdiff_t(l) * stride;
    typename R::vec a, b;
    load_packed<R>(z, l, a, b, vl);
    R::store_strided(bytes_after_v<T0>(re, offset), stride, a, vl);
    R::store_strided(bytes_after_v<T0>(im, offset), stride, b, vl);
    }
  }
