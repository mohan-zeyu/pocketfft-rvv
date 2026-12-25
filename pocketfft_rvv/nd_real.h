// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: transforms between real arrays, of all lines along one axis: what they
// have in common, Hartley transforms, and spectra in FFTPACK's order. nd_cosine.h has the others.
//
// Each of them is a real or complex transform between two rearrangements of the elements. After it,
// an element of the spectrum becomes two real numbers, which are sums of its real and its imaginary
// part with two factors each. In lock step, the last step of the transform writes these two rows
// instead of a row of the spectrum: a real_row_pair says where they are and has the factors.

// ---- in lock step ----

// to[l * to_stride] = factor * from[l * from_stride] for 0 <= l < count, strides in bytes
template<typename T0>
POCKETFFT_RVV_INLINE void copy_lanes(
    T0 *to, ptrdiff_t to_stride, const T0 *from, ptrdiff_t from_stride, size_t count, T0 factor)
  {
  using R = vector_ops<T0, 1>;
  using rows = real_row_pair<T0>;
  for (size_t l = 0, vl; l < count; l += vl)
    {
    vl = R::setvl(count - l);
    typename R::vec v = rows::template ld<R>(from, ptrdiff_t(l), from_stride, vl);
    if (factor != T0(1)) v = R::mul(v, factor, vl);
    rows::template sto<R>(to, ptrdiff_t(l), to_stride, v, vl);
    }
  }
// the same as a function for code without vector instructions
template<typename T0>
POCKETFFT_RVV_TARGET void copy_strided(
    T0 *to, ptrdiff_t to_stride, const T0 *from, ptrdiff_t from_stride, size_t count, T0 factor)
  {
  copy_lanes(to, to_stride, from, from_stride, count, factor);
  }
// row k of `to` = factor * row k of `from`, for all of them
template<typename T0, typename Element>
POCKETFFT_RVV_TARGET void copy_rows(
    const array_lines<T0> &to, const array_lines<Element> &from, size_t lanes, T0 factor)
  {
  char *to_row = to.first;
  const char *from_row = from.first;
  const ptrdiff_t to_stride = to.stride, from_stride = from.stride;
  const ptrdiff_t to_lane = to.line_stride, from_lane = from.line_stride;
  for (size_t rows = to.length; rows > 0; --rows)
    {
    copy_lanes(reinterpret_cast<T0 *>(to_row), to_lane, reinterpret_cast<const T0 *>(from_row),
        from_lane, lanes, factor);
    to_row += to_stride;
    from_row += from_stride;
    }
  }

// What the function objects ..._rows need to transform a group of lines. They are called with a
// plan for rows, and are no lambdas because a lambda cannot be a template in C++11.
template<typename T0>
struct real_group
  {
  const line_group<T0, T0> &lines;
  scratch_memory<T0> &memory;      // for the plan
  scratch_memory<T0> &rearranged;  // see get_rows()

  // Scratch memory for n rows of real numbers. It is lost with the next call.
  array_lines<T0> get_rows(size_t n) const
    {
    char *const first = reinterpret_cast<char *>(rearranged.get(n * lines.largest));
    const ptrdiff_t number_bytes = sizeof(T0);
    return {first, ptrdiff_t(lines.count) * number_bytes, number_bytes, n};
    }

  // The real transform and the way back. spectrum(k) is a real_row_pair for row k of the spectrum.
  template<typename Plan, typename Element, typename Spectrum>
  void forward(const Plan &plan, const array_lines<Element> &from, const Spectrum &spectrum, T0 fct,
      bool conj = false) const
    {
    plan.forward_rows(from.row_address(0), from.stride, from.line_stride, spectrum, lines.count,
        fct, conj, memory.get(plan.rows_scratch(lines.largest)));
    }
  template<typename Plan, typename Spectrum>
  void backward(const Plan &plan, const Spectrum &spectrum, const array_lines<T0> &to, T0 fct,
      bool conj = false) const
    {
    plan.backward_rows(spectrum, to.row_address(0), to.stride, to.line_stride, lines.count, fct,
        conj, memory.get(plan.rows_scratch(lines.largest)));
    }
  };

// whether all numbers of an array are at multiples of their size
template<typename T0>
bool all_aligned(const cndarr<T0> &array)
  {
  bool aligned = is_aligned(sizeof(T0), array.data(), {});
  for (ptrdiff_t stride : array.stride())
    aligned = aligned && (stride % ptrdiff_t(sizeof(T0)) == 0);
  return aligned;
  }

// For transforms that have vector code of their own for lock step only: does all lines of two
// arrays with rows(group), which gets a real_group. False, and nothing is done, if there is only
// one line, if lock step does not pay, or if rows() returns false because the length is not suited
// for it. scratch_rows: see lock_step_conditions. All threads get the same answer: there are not
// more of them than lines (util::thread_count), so that each calls rows().
template<typename T0, typename Rows>
bool transform_in_lock_step(
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, size_t scratch_rows, const Rows &rows)
  {
  const size_t n = in.shape(axis);
  if ((in.size() == n) || !all_aligned(in) || !all_aligned(out)) return false;
  const size_t min_transposed = n <= tuning::max_dct_length<T0>() ? tuning::min_lines() : 0;
  line_groups<T0, T0> groups(
      in, out, axis, {scratch_rows, /*min_lines=*/1, min_transposed, /*slow_lines=*/true});
  if (!groups.all_in_lock_step()) return false;
  scratch_memory<T0> memory, rearranged;
  while (const line_group<T0, T0> *lines = groups.next())
    if (!rows(real_group<T0>{*lines, memory, rearranged})) return false;
  return true;
  }

// ---- spectra as real numbers ----

// How the spectrum X of n real numbers is stored as n real numbers
struct real_order
  {
  enum kind
    {
    hartley,  // re X[k] + im X[k] at k and re X[k] - im X[k] at n-k, for 0 <= k <= n/2
    fht,      // the same with k and n-k exchanged
    fftpack   // X[0], re X[1], im X[1], re X[2], ...
    };
  kind order;
  bool backward;  // from the spectrum to the numbers
  bool conj;      // the spectrum is conjugated
  };

template<typename T0>
struct real_order_rows
  {
  const real_group<T0> &group;
  T0 fct;
  real_order format;

  // row k of the spectrum, which is stored in these lines
  template<typename Element>
  real_row_pair<Element> spectrum_row(const array_lines<Element> &lines, size_t k) const
    {
    const size_t n = lines.length;
    const ptrdiff_t stride = lines.line_stride;
    const T0 one = T0(1), zero = T0(0);
    const bool packed = format.order == real_order::fftpack;
    if ((k == 0) || (2 * k == n))  // a real number
      {
      Element *const row = lines.row_address(packed && (k > 0) ? n - 1 : k);
      return {row, row, stride, one, zero, zero, zero};
      }
    if (packed)
      return {
          lines.row_address(2 * k - 1), lines.row_address(2 * k), stride, one, zero, -one, zero};
    const size_t sum = format.order == real_order::hartley ? k : n - k;
    return {lines.row_address(sum), lines.row_address(n - sum), stride, one, one, one, one};
    }

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> &in = group.lines.in;
    const array_lines<T0> &out = group.lines.out;
    const auto stored_in = [&](size_t k) { return spectrum_row(in, k); };
    const auto stored_out = [&](size_t k) { return spectrum_row(out, k); };
    if (format.backward)
      group.backward(plan, stored_in, out, fct, format.conj);
    else
      group.forward(plan, in, stored_out, fct, format.conj);
    }
  };
