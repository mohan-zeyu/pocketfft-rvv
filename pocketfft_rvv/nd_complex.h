// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: complex transforms, and transforms between real and complex numbers, of
// all lines of an array along one axis. fwd: with exp(-2 pi i jk/n), otherwise with its conjugate.

// ---- complex to complex ----

// A group of lines in lock step. False, and nothing is done, if there is no plan for that.
template<typename T0>
bool c2c_rows(const complex_transform<T0> &transform, const line_group<cmplx<T0>, cmplx<T0>> &group,
    T0 fct, bool fwd, scratch_memory<T0> &memory)
  {
  const complex_plan<T0> *const plan = transform.rows_plan();
  if (plan == nullptr) return false;
  const array_lines<const cmplx<T0>> in = group.in;
  const array_lines<cmplx<T0>> out = group.out;
  const size_t n = in.length, lanes = group.count;
  T0 *const rows = memory.get(plan->rows_scratch(group.largest));
  if (in.side_by_side() && out.side_by_side())
    {
    const ptrdiff_t number_bytes = sizeof(T0);
    plan->transform_rows(in.row_address(0), in.stride / number_bytes, out.row_address(0),
        out.stride / number_bytes, lanes, fct, fwd, rows);
    return true;
    }
  // Other lines have to be transposed on both sides.
  for (size_t k = 0; k < n; ++k)
    gather_row(
        rows + 2 * k * lanes, in.row_address(k), in.row_address(k) + 1, in.line_stride, lanes);
  plan->transform_rows_in_place(rows, lanes, fwd, rows + 2 * n * lanes);
  typename complex_plan<T0>::row_index index(*plan, 0);
  for (size_t k = 0; k < n; ++k, index.up())
    write_complex_row(complex_row<T0>{out.row_address(k), out.line_stride},
        rows + 2 * index.row() * lanes, lanes, fct, fct);
  return true;
  }

template<typename T0>
void c2c_lines(const cndarr<cmplx<T0>> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_c<T0> &plan, T0 fct, bool fwd)
  {
  const complex_transform<T0> &transform = plan.rvv_plan();
  const complex_line_plan<T0> &line_plan = transform.line_plan();
  const size_t n = in.shape(axis), vector_lanes = lanes_per_register<T0>();
  // Short lines are transposed if there are two vectors of them.
  const size_t longest = tuning::registers_of_a_long_line() * vector_lanes;
  const size_t min_transposed = n < longest ? 2 * vector_lanes : 0;
  line_groups<cmplx<T0>, cmplx<T0>> groups(
      in, out, axis, {/*scratch_rows=*/n, /*min_lines=*/1, min_transposed, /*slow_lines=*/false});
  scratch_memory<T0> memory;
  const auto rows = [&](const line_group<cmplx<T0>, cmplx<T0>> &group)
  { return c2c_rows(transform, group, fct, fwd, memory); };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  { line_plan.transform({from, nullptr, nullptr}, to, fct, fwd, scratch); };
  transform_lines(groups, memory, line_plan.scratch_size(), rows, line);
  }

// ---- between real and complex numbers ----

// What to do with a group of lines and a plan for rows: r2c_rows{...}(plan). A function object with
// a template, because a lambda cannot be one in C++11. conj: the spectrum is conjugated.
template<typename T0>
struct r2c_rows
  {
  const line_group<T0, cmplx<T0>> &group;
  T0 fct;
  bool conj;
  scratch_memory<T0> &memory;

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> &in = group.in;
    const array_lines<cmplx<T0>> &out = group.out;
    const complex_rows<T0> spectrum{out.row_address(0), out.stride, out.line_stride};
    plan.forward_rows(in.row_address(0), in.stride, in.line_stride, spectrum, group.count, fct,
        conj, memory.get(plan.rows_scratch(group.largest)));
    }
  };
template<typename T0>
struct c2r_rows
  {
  const line_group<cmplx<T0>, T0> &group;
  T0 fct;
  bool conj;
  scratch_memory<T0> &memory;

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const cmplx<T0>> &in = group.in;
    const array_lines<T0> &out = group.out;
    const complex_rows<const T0> spectrum{in.row_address(0), in.stride, in.line_stride};
    plan.backward_rows(spectrum, out.row_address(0), out.stride, out.line_stride, group.count, fct,
        conj, memory.get(plan.rows_scratch(group.largest)));
    }
  };

// n: the length of the real lines
template<typename T0>
lock_step_conditions conditions_for_real_lines(const real_transform<T0> &transform, size_t n)
  {
  const size_t min_lines = (n & 1) != 0 ? tuning::min_lines_for_small_gain() : 1;
  const size_t min_transposed = transform.min_lines(tuning::max_real_length<T0>());
  return {/*scratch_rows=*/n / 2 + 1, min_lines, min_transposed, /*slow_lines=*/false};
  }

template<typename T0>
void r2c_lines(const cndarr<T0> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  const real_transform<T0> &transform = plan.rvv_plan();
  const size_t n = in.shape(axis);
  line_groups<T0, cmplx<T0>> groups(in, out, axis, conditions_for_real_lines(transform, n));
  scratch_memory<T0> memory;
  const auto rows = [&](const line_group<T0, cmplx<T0>> &group)
  { return transform.with_rows_plan(r2c_rows<T0>{group, fct, !fwd, memory}); };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  {
    T0 first, middle = T0(0);  // X[0] and, for even n, X[n/2] are real
    transform.forward(from, to, first, middle, fct, !fwd, scratch);
    to[0] = first;
    to[1] = T0(0);
    if ((n & 1) == 0)
      {
      to[n] = middle;
      to[n + 1] = T0(0);
      }
  };
  transform_lines(groups, memory, transform.scratch_size(), rows, line);
  }

template<typename T0>
void c2r_lines(const cndarr<cmplx<T0>> &in, ndarr<T0> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  const real_transform<T0> &transform = plan.rvv_plan();
  const size_t n = out.shape(axis);
  line_groups<cmplx<T0>, T0> groups(in, out, axis, conditions_for_real_lines(transform, n));
  scratch_memory<T0> memory;
  const auto rows = [&](const line_group<cmplx<T0>, T0> &group)
  { return transform.with_rows_plan(c2r_rows<T0>{group, fct, fwd, memory}); };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  {
    const T0 middle = (n & 1) == 0 ? from[n] : T0(0);
    transform.backward(from, from[0], middle, to, fct, fwd, scratch);
  };
  transform_lines(groups, memory, transform.scratch_size(), rows, line);
  }
