// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: a long complex line as a matrix, by the four-step algorithm.
//
// Every pass over a line that is larger than the L2 cache reads and writes all of it in main
// memory. This algorithm does so only twice. With n = n1*n2, and x[n2*r + j] in row r and column j
// of the matrix,
//   X[k + n1*l] = sum_j exp(-2 pi i jl/n2) exp(-2 pi i jk/n) sum_r exp(-2 pi i rk/n1) x[n2*r + j].
// The first step transforms the columns, a strip of them in lock step, and multiplies the results
// by the twiddle factors exp(-2 pi i jk/n). The second step transforms the rows, whose results are
// the columns of the output.

// Whether a line of n complex numbers is long enough for this
template<typename T0>
constexpr bool is_long_line(size_t n)
  {
  return n >= tuning::long_line_bytes() / (2 * sizeof(T0));
  }

// The number of rows of the matrix: the largest product of radices up to sqrt(n), with at least two
// radices in it and two left over, because lock_step_transform::from_split() needs two passes. 0 if
// there is none. The search goes through the radices recursively: q is the number of the next one,
// `used` that of the radices in the product so far.
inline size_t rows_of_matrix(
    const radices &factors, size_t q = 0, size_t product = 1, size_t used = 0)
  {
  if (q == factors.count) return (used >= 2) && (factors.count >= used + 2) ? product : 0;
  const size_t without = rows_of_matrix(factors, q + 1, product, used);
  const size_t with = product * factors.radix[q];
  if (with > factors.n / with) return without;
  return std::max(without, rows_of_matrix(factors, q + 1, with, used + 1));
  }

// Writes a packed row of a matrix as a column of its transpose: lane l, times exp(-i*(x + y[l]))
// for a sign of 1 or exp(i*(x + y[l])) for a sign of -1, goes to re and im, both l*stride bytes
// further on. The angles are given by their cosines and sines.
template<typename T0>
POCKETFFT_RVV_TARGET inline void transpose_row(const T0 *packed, T0 *re, T0 *im, ptrdiff_t stride,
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

template<typename T0>
class four_step_plan
  {
  private:
  size_t n1, n2;
  complex_passes<T0> column_passes, row_passes;  // transforms of length n1 and n2
  size_t strip;  // so many columns, then so many rows are transformed together; a power of two
  // The twiddle factor of row k and column j is a product: j = s + t with the first column s of a
  // strip and t < strip. strip_roots has cos, sin of 2 pi sk/n: for each strip the cosines of all
  // rows, then the sines. inner_roots has cos, sin of 2 pi tk/n: for each row the cosines of all t,
  // then the sines.
  arr<T0> strip_roots, inner_roots;

  static size_t strip_width(size_t n, size_t n2)
    {
    static_assert((POCKETFFT_RVV_STRIP_BYTES >= tuning::narrow_bytes()) &&
            ((POCKETFFT_RVV_STRIP_BYTES & (POCKETFFT_RVV_STRIP_BYTES - 1)) == 0),
        "POCKETFFT_RVV_STRIP_BYTES must be a power of two, at least 256");
    // Wide strips are easier to prefetch, but take more scratch memory. If the line, the matrix and
    // the result fit a small L2 cache, that should not push them out.
    const bool line_fits_l2 = 6 * n * sizeof(T0) < tuning::small_l2_bytes();
    const bool wide_is_too_large = n2 * POCKETFFT_RVV_STRIP_BYTES > tuning::max_strip_rows_bytes();
    const size_t bytes =
        line_fits_l2 && wide_is_too_large ? tuning::narrow_bytes() : POCKETFFT_RVV_STRIP_BYTES;
    return bytes / (2 * sizeof(T0));
    }

  // The first step. Returns the matrix, in the buffer that does not contain the line.
  const T0 *transform_columns(
      const line_source<T0> &line, bool fwd, const pass_buffers<T0> &buffers) const
    {
    T0 *const matrix = buffers.free_buffer(line), *const scratch = buffers.for_butterflies();
    for (size_t column = 0; column < n2; column += strip)
      {
      const size_t lanes = std::min(strip, n2 - column);
      const lock_step_transform<T0> transform{column_passes, lanes, true,
          rows_target<T0>::to_scratch(), scratch + column_passes.rows_size(lanes)};
      if (line.interleaved != nullptr)
        transform.from_interleaved(line.interleaved + 2 * column, ptrdiff_t(2 * n2), scratch);
      else
        transform.from_split(line.re + column, line.im + column, ptrdiff_t(n2), scratch);
      store_columns(scratch, column, lanes, fwd, matrix);
      }
    return matrix;
    }

  // Multiplies the results for the columns from `column` on by the twiddle factors and stores them
  // in the matrix. That consists of blocks of `strip` rows, one after the other: for each column
  // the real parts of these rows, then the imaginary parts. So the second step reads it from the
  // beginning to the end. In a plain matrix the rows of a block would be spread over addresses n1
  // elements apart, which compete for a few sets of the cache if n1 is a power of two.
  void store_columns(const T0 *packed, size_t column, size_t lanes, bool fwd, T0 *matrix) const
    {
    const T0 *const strip_cos = strip_roots.data() + 2 * n1 * (column / strip);
    const T0 *const strip_sin = strip_cos + n1;
    typename lock_step_transform<T0>::row_index element(column_passes, 0);
    for (size_t k = 0; k < n1; ++k, element.up())
      {
      // Element k of the forward transform is element n1-k of the backward transform.
      const size_t row = fwd || (k == 0) ? k : n1 - k;
      const size_t block = row & ~(strip - 1), block_rows = std::min(strip, n1 - block);
      T0 *const re = matrix + 2 * (block * n2 + column * block_rows) + (row - block);
      const T0 *const inner_cos = inner_roots.data() + 2 * strip * row;
      transpose_row(packed + 2 * element.row() * lanes, re, re + block_rows,
          ptrdiff_t(2 * block_rows * sizeof(T0)), inner_cos, inner_cos + strip, strip_cos[row],
          strip_sin[row], fwd ? T0(1) : T0(-1), lanes);
      }
    }

  // The second step for the block of rows that begins with this one
  void transform_block(
      const T0 *matrix, size_t row, bool fwd, const rows_target<T0> &target, T0 *scratch) const
    {
    const size_t lanes = std::min(strip, n1 - row);
    const T0 *const re = matrix + 2 * row * n2, *const im = re + lanes;
    const lock_step_transform<T0> transform{
        row_passes, lanes, fwd, target, scratch + row_passes.rows_size(lanes)};
    transform.from_split(re, im, ptrdiff_t(2 * lanes), scratch);
    }

  public:
  // rows: rows_of_matrix() for n
  four_step_plan(size_t n, size_t rows)
      : n1(rows),
        n2(n / rows),
        column_passes(radices(n1), 1),
        row_passes(radices(n2), 1),
        strip(strip_width(n, n2))
    {
    const size_t chunk = size_t(twiddle_chunk<T0>()), strips = (n2 + strip - 1) / strip;
    strip_roots.resize(2 * n1 * strips);
    inner_roots.resize(2 * strip * n1);
    root_table(strip_roots.data(), chunk, 2 * n1, n1, n, 0, strips, n1, strip);
    root_table(inner_roots.data(), chunk, 2 * strip, strip, n, 0, n1, strip);
    }

  // Elements of scratch memory behind the two buffers
  size_t scratch_size() const
    {
    return std::max(column_passes.rows_scratch(strip), row_passes.rows_scratch(strip));
    }

  // The transform in two forms, as in stockham.h. They are not inlined, so that the functions that
  // call them for a long line stay small and fast for short lines.

  POCKETFFT_NOINLINE void to_interleaved(
      const line_source<T0> &line, T0 *out, T0 fct, bool fwd, const pass_buffers<T0> &buffers) const
    {
    const T0 *const matrix = transform_columns(line, fwd, buffers);
    for (size_t row = 0; row < n1; row += strip)
      transform_block(matrix, row, fwd,
          rows_target<T0>::to_interleaved(out + 2 * row, ptrdiff_t(2 * n1), fct),
          buffers.for_butterflies());
    }

  POCKETFFT_NOINLINE T0 *to_buffer(
      const line_source<T0> &line, bool fwd, const pass_buffers<T0> &buffers) const
    {
    const T0 *const matrix = transform_columns(line, fwd, buffers);
    T0 *const re = matrix == buffers.first() ? buffers.second() : buffers.first();
    T0 *const im = re + buffers.im_distance;
    for (size_t row = 0; row < n1; row += strip)
      transform_block(matrix, row, fwd,
          rows_target<T0>::to_split(re + row, im + row, ptrdiff_t(n1)), buffers.for_butterflies());
    return re;
    }
  };
