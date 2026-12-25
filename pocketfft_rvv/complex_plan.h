// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: complex transforms by mixed-radix passes, as the rest of the engine uses
// them.

// ---- several lines at once ----

// Lines in lock step, see lock_step_transform, or a batch of lines. Distances are in elements of
// T0.
template<typename T0>
class complex_plan : public complex_passes<T0>
  {
  public:
  using row_index = typename lock_step_transform<T0>::row_index;
  using complex_passes<T0>::length;
  using complex_passes<T0>::rows_size;

  complex_plan() = default;  // an empty plan

  // batch: the number of lines for transform_batch(); it does not matter for the other functions
  explicit complex_plan(const radices &factors, size_t batch = 1)
      : complex_passes<T0>(factors, batch)
    {
    }
  explicit complex_plan(size_t n, size_t batch = 1) : complex_plan(radices(n), batch) {}

  // Interleaved numbers: element m of line l is at in + m*in_distance + 2*l, that of the result at
  // out + m*out_distance + 2*l and multiplied by fct. Both may be the same memory. scratch:
  // rows_scratch(lanes) elements. Inlined by force, see lock_step_transform.
  inline __attribute__((always_inline)) void transform_rows(const T0 *in, ptrdiff_t in_distance,
      T0 *out, ptrdiff_t out_distance, size_t lanes, T0 fct, bool fwd, T0 *scratch) const
    {
    const rows_target<T0> target = rows_target<T0>::to_interleaved(out, out_distance, fct);
    const bool one_pass = this->size() == 1;
    if (one_pass)
      lock_step(lanes, fwd, target, scratch).in_one_pass(in, in_distance);
    else
      lock_step(lanes, fwd, target, scratch + rows_size(lanes))
          .from_interleaved(in, in_distance, scratch);
    }

  // Packed rows in scratch memory. Element k of the result is in row row_index(*this, k).row().
  // butterfly_scratch: line_scratch() elements
  void transform_rows_in_place(T0 *packed, size_t lanes, bool fwd, T0 *butterfly_scratch) const
    {
    if (length() > 1)
      lock_step(lanes, fwd, rows_target<T0>::to_scratch(), butterfly_scratch).from_scratch(packed);
    }

  // The forward transform with the same result at `scratch`, but from rows of real parts at
  // re + m*row_distance and rows of imaginary parts at im + m*row_distance. scratch:
  // rows_scratch(lanes) elements
  void transform_rows_from_split(
      const T0 *re, const T0 *im, ptrdiff_t row_distance, size_t lanes, T0 *scratch) const
    {
    lock_step(lanes, true, rows_target<T0>::to_scratch(), scratch + rows_size(lanes))
        .from_split(re, im, row_distance, scratch);
    }

  // The backward transform from packed rows in natural order at `scratch`, which are overwritten,
  // to rows of real parts at re + k*row_distance and rows of imaginary parts at
  // im + k*row_distance. scratch: rows_scratch(lanes) elements
  void transform_rows_to_split(
      T0 *scratch, size_t lanes, T0 *re, T0 *im, ptrdiff_t row_distance) const
    {
    lock_step(
        lanes, false, rows_target<T0>::to_split(re, im, row_distance), scratch + rows_size(lanes))
        .from_scratch(scratch);
    }

  // A batch of lines, with element m of line b at b + batch*m of separate arrays. The result goes
  // to one of the buffers, whose address it returns. The lines may be in the other one.
  T0 *transform_batch(const line_source<T0> &lines, bool fwd, const pass_buffers<T0> &buffers) const
    {
    return stockham_to_buffer(*this, lines, fwd, buffers);
    }

  // ---- the forms of some functions that transforms.h, real_even.h and real_odd.h use ----

  complex_plan(size_t n, size_t batch, bool) : complex_plan(n, batch) {}
  static double line_cost(size_t, const radices &factors, size_t batch)
    {
    return passes_cost<T0>(factors, batch);
    }
  int transform_line(const line_source<T0> &lines, int, T0 *, T0, bool fwd, T0 *const buffers[2],
      size_t distance, T0 *) const
    {
    return transform_batch(lines, fwd, {buffers[0], distance}) == buffers[1];
    }

  private:
  lock_step_transform<T0> lock_step(
      size_t lanes, bool fwd, const rows_target<T0> &target, T0 *butterfly_scratch) const
    {
    return {*this, lanes, fwd, target, butterfly_scratch};
    }
  };

// ---- one line ----

// One line of any length: by passes in Stockham's order or, if it is long, as a matrix
template<typename T0>
class mixed_radix_plan
  {
  private:
  size_t distance;  // from the real to the imaginary parts of a line in scratch memory
  std::unique_ptr<four_step_plan<T0>> matrix;
  complex_plan<T0> passes;  // empty if there is a matrix

  static four_step_plan<T0> *new_matrix(const radices &factors)
    {
    const size_t rows = rows_of_matrix(factors);
    return rows != 0 ? new four_step_plan<T0>(factors.n, rows) : nullptr;
    }

  public:
  mixed_radix_plan() : distance(0) {}  // an empty plan
  explicit mixed_radix_plan(const radices &factors)
      : distance(scratch_distance<T0>(factors.n)),
        matrix(is_long_line<T0>(factors.n) ? new_matrix(factors) : nullptr),
        passes(matrix ? complex_plan<T0>() : complex_plan<T0>(factors))
    {
    }

  size_t im_distance() const { return distance; }
  size_t scratch_size() const
    {
    return pass_buffers<T0>::size(
        distance, matrix ? matrix->scratch_size() : passes.line_scratch());
    }

  // The plan for several lines in lock step, or null if there is a matrix
  const complex_plan<T0> *rows_plan() const { return matrix ? nullptr : &passes; }

  // The transform of the line, multiplied by fct, to interleaved numbers at out, which may be the
  // line itself. scratch: scratch_size() elements
  void transform(const line_source<T0> &line, T0 *out, T0 fct, bool fwd, T0 *scratch) const
    {
    const pass_buffers<T0> buffers{scratch, distance};
    if (matrix)
      matrix->to_interleaved(line, out, fct, fwd, buffers);
    else
      stockham_to_interleaved(passes, line, out, fct, fwd, buffers);
    }

  // The transform to scratch memory. Returns the address of the real parts; the imaginary parts are
  // im_distance() elements behind them. The line may be in scratch memory, too: at `scratch` and
  // scratch + im_distance(), or where another transform has left it.
  T0 *transform_to_scratch(const line_source<T0> &line, bool fwd, T0 *scratch) const
    {
    const pass_buffers<T0> buffers{scratch, distance};
    return matrix ? matrix->to_buffer(line, fwd, buffers)
                  : stockham_to_buffer(passes, line, fwd, buffers);
    }
  };
