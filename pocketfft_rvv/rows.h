// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes over several lines in lock step. The legs of a butterfly are
// rows here, and its lanes are the lines.

// ---- where the rows are ----

// These classes know the first row of a pass and the distances from one leg, one butterfly (row)
// and one block to the next. in<R>() and out<R>() are the legs of the butterfly at an offset from
// the first one, for vl lanes from `lane` on.

// Packed rows in scratch memory: the imaginary parts of vl lanes are vl elements after the real
// ones.
template<typename T0>
struct rows_packed
  {
  T0 *first;
  ptrdiff_t leg_distance, row_distance, block_distance;
  // All bits are set if real and imaginary parts are to be exchanged. With a bool instead,
  // compilers make two copies of the loops.
  size_t swap_mask;

  rows_packed(T0 *rows, ptrdiff_t leg, ptrdiff_t row, ptrdiff_t block, bool swap)
      : first(rows),
        leg_distance(leg),
        row_distance(row),
        block_distance(block),
        swap_mask(size_t(0) - size_t(swap))
    {
    }
  template<typename R>
  POCKETFFT_RVV_INLINE in_split<R> in(ptrdiff_t offset, size_t lane, size_t vl) const
    {
    const T0 *p = first + offset + 2 * lane;
    return {p + (vl & swap_mask), p + (vl & ~swap_mask), leg_distance};
    }
  template<typename R>
  POCKETFFT_RVV_INLINE out_split<R> out(ptrdiff_t offset, size_t lane, size_t vl) const
    {
    T0 *p = first + offset + 2 * lane;
    return {p + (vl & swap_mask), p + (vl & ~swap_mask), leg_distance};
    }
  };

// Rows of real parts and rows of imaginary parts
template<typename T0>
struct rows_split
  {
  T0 *re, *im;
  ptrdiff_t leg_distance, row_distance, block_distance;

  template<typename R>
  POCKETFFT_RVV_INLINE in_split<R> in(ptrdiff_t offset, size_t lane, size_t) const
    {
    return {re + offset + lane, im + offset + lane, leg_distance};
    }
  template<typename R>
  POCKETFFT_RVV_INLINE out_split<R> out(ptrdiff_t offset, size_t lane, size_t) const
    {
    return {re + offset + lane, im + offset + lane, leg_distance};
    }
  };

// Rows of interleaved numbers that a transform reads
template<typename T0>
struct rows_interleaved
  {
  const T0 *first;
  ptrdiff_t leg_distance, row_distance, block_distance;

  template<typename R>
  POCKETFFT_RVV_INLINE in_interleaved<R, false> in(ptrdiff_t offset, size_t lane, size_t) const
    {
    return {first + offset + 2 * lane, leg_distance};
    }
  };

// Rows of interleaved numbers that a transform writes, times fct if `scale`. The backward transform
// is the forward one with element k > 0 in row n-k, but element 0 stays in row 0. That is why
// output 0 of a butterfly has an address of its own; output j > 0 goes to others + j*leg_distance.
template<typename R, bool scale>
struct out_first_apart
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *first, *others;
  ptrdiff_t leg_distance;
  T fct;

  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    T *const p = j == 0 ? first : others + j * leg_distance;
    out_interleaved<R, false, scale>{p, 0, fct}.put(0, a, b, vl);
    }
  };
template<typename T0, bool scale>
struct rows_out
  {
  T0 *first, *others;
  ptrdiff_t leg_distance, row_distance, block_distance;
  T0 fct;

  template<typename R>
  POCKETFFT_RVV_INLINE out_first_apart<R, scale> out(ptrdiff_t offset, size_t lane, size_t) const
    {
    return {first + offset + 2 * lane, others + offset + 2 * lane, leg_distance, fct};
    }
  };

// ---- the passes ----

// One butterfly for all lanes. The offsets say which one it is in the source and in the target.
template<typename R, typename Butterfly, typename Source, typename Target, typename Twiddles>
POCKETFFT_RVV_INLINE void rows_butterfly(const Butterfly &butterfly, const Source &source,
    ptrdiff_t source_offset, const Target &target, ptrdiff_t target_offset, size_t lanes,
    const Twiddles &twiddles)
  {
  for (size_t lane = 0, vl; lane < lanes; lane += vl)
    {
    vl = R::setvl(lanes - lane);
    const auto in = source.template in<R>(source_offset, lane, vl);
    const auto out = target.template out<R>(target_offset, lane, vl);
    using In = typename std::decay<decltype(in)>::type;
    using Out = typename std::decay<decltype(out)>::type;
    butterfly.run(butterfly_io<R, In, Out, Twiddles>{vl, in, out, twiddles});
    }
  }

// A pass over `blocks` blocks of ido butterflies. Source and target may be the same rows.
template<typename T0, typename Butterfly, typename Source, typename Target>
POCKETFFT_RVV_TARGET void rows_pass(const Butterfly butterfly, size_t blocks, size_t ido,
    const Source source, const Target target, size_t lanes, const twiddle_table<T0> twiddles)
  {
  using R = vector_ops<T0, 1>;
  // The arguments are in memory. Without copies, clang loads them after every store.
  const Source from = source;
  const Target to = target;
  for (size_t b = 0; b < blocks; ++b)
    {
    const ptrdiff_t from_block = ptrdiff_t(b) * from.block_distance;
    const ptrdiff_t to_block = ptrdiff_t(b) * to.block_distance;
    rows_butterfly<R>(butterfly, from, from_block, to, to_block, lanes, twiddle_none());
    for (size_t i = 1; i < ido; ++i)
      rows_butterfly<R>(butterfly, from, from_block + ptrdiff_t(i) * from.row_distance, to,
          to_block + ptrdiff_t(i) * to.row_distance, lanes,
          load_twiddles(butterfly, twiddles.at(i)));
    }
  }

// ---- rows of other memory ----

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

// Writes a packed row, its real parts times fct_re and its imaginary parts times fct_im, to a row
// of other memory: an object with put() like complex_row.
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET void write_complex_row(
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

// Writes a packed row of a matrix as a column of its transpose: lane l, times exp(-i*(x + y[l]))
// for a sign of 1 or exp(i*(x + y[l])) for a sign of -1, goes to re and im, both l*stride bytes
// further on. The angles are given by their cosines and sines.
template<typename T0>
POCKETFFT_RVV_TARGET void transpose_row(const T0 *packed, T0 *re, T0 *im, ptrdiff_t stride,
    const T0 *cos_y, const T0 *sin_y, T0 cos_x, T0 sin_x, T0 sign, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    vec a = R::load(packed + 2 * l, vl), b = R::load(packed + 2 * l + vl, vl);
    const vec cy = R::load(cos_y + l, vl), sy = R::load(sin_y + l, vl);
    // c = cos(x + y), s = sign * sin(x + y)
    const vec c = R::fms(R::mul(cy, cos_x, vl), sy, sin_x, vl);
    const vec s = R::fma(R::mul(sy, sign * cos_x, vl), cy, sign * sin_x, vl);
    multiply_conj<R>(a, b, c, s, a, b, vl);
    R::store_strided(bytes_after_v<T0>(re, ptrdiff_t(l) * stride), stride, a, vl);
    R::store_strided(bytes_after_v<T0>(im, ptrdiff_t(l) * stride), stride, b, vl);
    }
  }
