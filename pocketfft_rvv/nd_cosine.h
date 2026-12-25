// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: cosine and sine transforms of all lines of an array along one axis.
// x[0], ..., x[n-1] is a line. As everywhere in pocketfft, the results are twice the sums that are
// written here.

// ---- types 2 and 3 ----

// (p, q) = (a*c + b*s, a*s - b*c). This is its own inverse, because c*c + s*s = 1.
template<typename R>
POCKETFFT_RVV_INLINE void reflect(typename R::vec a, typename R::vec b, typename R::vec c,
    typename R::vec s, typename R::vec &p, typename R::vec &q, size_t vl)
  {
  p = R::fma(R::mul(a, c, vl), b, s, vl);
  q = R::fms(R::mul(a, s, vl), b, c, vl);
  }

// C[k] and C[n-k] of one line for 0 < k < n/2, from V[k] at spectrum + 2*k; see dct23
template<typename T0>
POCKETFFT_RVV_TARGET void dct_from_spectrum(
    const T0 *spectrum, T0 *line, const T0 *cosines, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = (n - 1) / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    const auto v = R::load_interleaved(spectrum + 2 * k, vl);
    const auto c = R::load(cosines + k - 1, vl);
    const auto s = R::load_strided(cosines + n - k - 1, back, vl);
    typename R::vec a, b;
    reflect<R>(R::get0(v), R::get1(v), c, s, a, b, vl);
    if (cosine)
      {
      R::store(line + k, a, vl);
      R::store_strided(line + n - k, back, b, vl);
      }
    else
      {
      R::store_strided(line + n - 1 - k, back, a, vl);
      R::store(line + k - 1, b, vl);
      }
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET void spectrum_from_dct(
    const T0 *line, T0 *spectrum, const T0 *cosines, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = (n - 1) / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    const auto a = cosine ? R::load(line + k, vl) : R::load_strided(line + n - 1 - k, back, vl);
    const auto b = cosine ? R::load_strided(line + n - k, back, vl) : R::load(line + k - 1, vl);
    const auto c = R::load(cosines + k - 1, vl);
    const auto s = R::load_strided(cosines + n - k - 1, back, vl);
    typename R::vec re, im;
    reflect<R>(a, b, c, s, re, im, vl);
    R::store_interleaved(spectrum + 2 * k, re, im, vl);
    }
  }

// Let V be the spectrum of the line in the order x[0] x[2] x[4] ... x[5] x[3] x[1]. Then the sums
// of type 2, C[k] = sum_j x[j] cos(pi k (2j+1)/2n), follow from
//   C[k] - i C[n-k] = exp(-pi i k/2n) V[k].
// For even n, V[n/2] is real, and C[n/2] = cos(pi/4) V[n/2].
// The sine transform is the cosine transform of x[0], -x[1], x[2], -x[3], ... in reverse order.
// Type 3 goes the way back.
template<typename T0>
struct dct23
  {
  const real_transform<T0> &transform;
  size_t n;
  const T0 *cosines;  // cos(pi (i+1)/2n) for 0 <= i < n
  T0 fct;
  T0 factor0;   // C[0] has this factor, too
  bool cosine;  // or sine

  size_t evens() const { return (n + 1) / 2; }  // number of elements at even places of the line
  size_t odds() const { return n / 2; }
  T0 sign_of_odds() const { return cosine ? T0(1) : T0(-1); }
  // the place of C[k]
  size_t place(size_t k) const { return cosine ? k : n - 1 - k; }
  // where C[k] and C[n-k] are, and how to make them from V[k] or V[k] from them
  template<typename Element>
  real_row_pair<Element> spectrum_row(const array_lines<Element> &lines, size_t k) const
    {
    const ptrdiff_t stride = lines.line_stride;
    Element *const a = lines.row_address(place(k));
    if (k == 0) return {a, a, stride, factor0, T0(0), T0(0), T0(0)};
    const T0 c = cosines[k - 1], s = cosines[n - k - 1];
    return {a, lines.row_address(place(n - k)), stride, c, s, c, s};
    }

  // One line of type 2 and one of type 3, both between consecutive numbers. work: 2n+2 numbers,
  // scratch: as many as the real transform needs
  void type2(const T0 *from, T0 *to, T0 *work, T0 *scratch) const
    {
    const ptrdiff_t number_bytes = sizeof(T0);
    T0 *const reordered = work, *const spectrum = work + n;
    copy_strided(reordered, number_bytes, from, 2 * number_bytes, evens(), T0(1));
    copy_strided(reordered + evens(), number_bytes, from + 2 * odds() - 1, -2 * number_bytes,
        odds(), sign_of_odds());
    T0 first, middle = T0(0);
    transform.forward(reordered, spectrum, first, middle, 2 * fct, false, scratch);
    dct_from_spectrum(spectrum, to, cosines, n, cosine);
    to[place(0)] = first * factor0;
    if ((n & 1) == 0) to[place(n / 2)] = middle * cosines[n / 2 - 1];
    }
  void type3(const T0 *from, T0 *to, T0 *work, T0 *scratch) const
    {
    const ptrdiff_t number_bytes = sizeof(T0);
    T0 *const reordered = work, *const spectrum = work + n;
    spectrum_from_dct(from, spectrum, cosines, n, cosine);
    const T0 first = from[place(0)] * factor0;
    const T0 middle = (n & 1) == 0 ? from[place(n / 2)] * constants<T0>::sqrt2() : T0(0);
    transform.backward(spectrum, first, middle, reordered, fct, false, scratch);
    copy_strided(to, 2 * number_bytes, reordered, number_bytes, evens(), T0(1));
    copy_strided(to + 2 * odds() - 1, -2 * number_bytes, reordered + evens(), number_bytes, odds(),
        sign_of_odds());
    }
  };

template<typename T0>
struct dct2_rows
  {
  const dct23<T0> &dct;
  const real_group<T0> &group;

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> in = group.lines.in;
    const array_lines<T0> out = group.lines.out, reordered = group.get_rows(dct.n);
    const size_t evens = dct.evens(), odds = dct.odds(), lanes = group.lines.count;
    copy_rows(reordered.rows(0, 1, evens), in.rows(0, 2, evens), lanes, T0(1));
    copy_rows(
        reordered.rows(evens, 1, odds), in.rows(2 * odds - 1, -2, odds), lanes, dct.sign_of_odds());
    const auto spectrum = [&](size_t k) { return dct.spectrum_row(out, k); };
    group.forward(plan, reordered, spectrum, 2 * dct.fct);
    }
  };
template<typename T0>
struct dct3_rows
  {
  const dct23<T0> &dct;
  const real_group<T0> &group;

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> in = group.lines.in;
    const array_lines<T0> out = group.lines.out, reordered = group.get_rows(dct.n);
    const size_t evens = dct.evens(), odds = dct.odds(), lanes = group.lines.count;
    const auto spectrum = [&](size_t k) { return dct.spectrum_row(in, k); };
    group.backward(plan, spectrum, reordered, dct.fct);
    copy_rows(out.rows(0, 2, evens), reordered.rows(0, 1, evens), lanes, T0(1));
    copy_rows(out.rows(2 * odds - 1, -2, odds), reordered.rows(evens, 1, odds), lanes,
        dct.sign_of_odds());
    }
  };

// exec: an ExecDcst; it says which type, cosine or sine, and whether C[0] has another factor
template<typename Exec, typename T0>
void dct23_lines(const Exec &exec, const cndarr<T0> &in, ndarr<T0> &out, size_t axis,
    const T_dcst23<T0> &plan, T0 fct)
  {
  const real_transform<T0> &transform = plan.rvv_fftplan().rvv_plan();
  const size_t n = in.shape(axis);
  const bool type2 = exec.type == 2;
  const T0 sqrt2 = constants<T0>::sqrt2(), ortho_factor = type2 ? sqrt2 / 2 : sqrt2;
  const dct23<T0> dct{
      transform, n, plan.rvv_twiddle(), fct, exec.ortho ? ortho_factor : T0(1), exec.cosine};
  const size_t min_transposed = transform.min_lines(tuning::max_dct_length<T0>());
  line_groups<T0, T0> groups(in, out, axis,
      {/*scratch_rows=*/n, tuning::min_lines_for_small_gain(), min_transposed,
          /*slow_lines=*/false});
  scratch_memory<T0> memory, rearranged;
  const auto rows = [&](const line_group<T0, T0> &lines)
  {
    const real_group<T0> group{lines, memory, rearranged};
    return type2 ? transform.with_rows_plan(dct2_rows<T0>{dct, group})
                 : transform.with_rows_plan(dct3_rows<T0>{dct, group});
  };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  {
    T0 *const work = rearranged.get(2 * n + 2);
    if (type2)
      dct.type2(from, to, work, scratch);
    else
      dct.type3(from, to, work, scratch);
  };
  transform_lines(groups, memory, transform.scratch_size(), rows, line);
  }

// ---- type 4 of even length ----

// With w[k] = exp(-pi i (8k+1)/8n), the sums D[k] = sum_j x[j] cos(pi (2k+1)(2j+1)/4n) follow from
//   D[2k] - i D[n-1-2k] = w[k] Z[k],   Z the transform of   w[k] (x[2k] + i x[n-1-2k])
// for 0 <= k < n/2. The sine transform is the cosine transform of the line in reverse order, with
// the other sign for D[1], D[3], ...

// one line: the numbers that Z is the transform of, times fct
template<typename T0>
POCKETFFT_RVV_TARGET void dct4_to_complex(
    const T0 *line, size_t n, bool cosine, const cmplx<T0> *w, T0 fct, T0 *re, T0 *im)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t step = cosine ? 2 : -2, stride = step * ptrdiff_t(sizeof(T0));
  const T0 *a = cosine ? line : line + n - 1, *b = cosine ? line + n - 1 : line;
  for (size_t k = 0, vl; k < n / 2; k += vl)
    {
    vl = R::setvl(n / 2 - k);
    const auto root = R::load_interleaved(&w[k].r, vl);
    const auto x = R::load_strided(a, stride, vl), y = R::load_strided(b, -stride, vl);
    typename R::vec p, q;
    multiply<R>(x, y, R::get0(root), R::get1(root), p, q, vl);
    R::store(re + k, R::mul(p, fct, vl), vl);
    R::store(im + k, R::mul(q, fct, vl), vl);
    a += ptrdiff_t(vl) * step;
    b -= ptrdiff_t(vl) * step;
    }
  }
// twice the sums from Z
template<typename T0>
POCKETFFT_RVV_TARGET void dct4_from_complex(
    const T0 *re, const T0 *im, const cmplx<T0> *w, T0 *line, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t stride = 2 * sizeof(T0);
  const T0 odd = cosine ? T0(-2) : T0(2);
  for (size_t k = 0, vl; k < n / 2; k += vl)
    {
    vl = R::setvl(n / 2 - k);
    const auto root = R::load_interleaved(&w[k].r, vl);
    typename R::vec p, q;
    multiply<R>(R::load(re + k, vl), R::load(im + k, vl), R::get0(root), R::get1(root), p, q, vl);
    R::store_strided(line + 2 * k, stride, R::mul(p, T0(2), vl), vl);
    R::store_strided(line + n - 1 - 2 * k, -stride, R::mul(q, odd, vl), vl);
    }
  }

// A group of lines in lock step. False, and nothing is done, if there is no plan for that.
template<typename T0>
bool dct4_rows(const complex_transform<T0> &transform, const line_group<T0, T0> &group,
    const cmplx<T0> *w, T0 fct, bool cosine, scratch_memory<T0> &memory)
  {
  const complex_plan<T0> *const plan = transform.rows_plan();
  if (plan == nullptr) return false;
  const array_lines<const T0> in = group.in;
  const array_lines<T0> out = group.out;
  const size_t n = in.length, lanes = group.count;
  T0 *const rows = memory.get(plan->rows_scratch(group.largest));
  for (size_t k = 0; k < n / 2; ++k)
    {
    const size_t a = 2 * k, b = n - 1 - 2 * k;
    const real_row_pair<const T0> pair{in.row_address(cosine ? a : b),
        in.row_address(cosine ? b : a), in.line_stride, w[k].r, -w[k].i, -w[k].r, w[k].i};
    read_complex_row(pair, rows + 2 * k * lanes, lanes, fct, fct);
    }
  plan->transform_rows_in_place(rows, lanes, true, rows + n * lanes);
  typename complex_plan<T0>::row_index index(*plan, 0);
  const T0 odd = cosine ? T0(2) : T0(-2);
  for (size_t k = 0; k < n / 2; ++k, index.up())
    {
    const real_row_pair<T0> pair{out.row_address(2 * k), out.row_address(n - 1 - 2 * k),
        out.line_stride, 2 * w[k].r, -2 * w[k].i, odd * w[k].r, -odd * w[k].i};
    write_complex_row(pair, rows + 2 * index.row() * lanes, lanes, T0(1), T0(1));
    }
  return true;
  }

template<typename T0>
void dct4_lines(
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dcst4<T0> &plan, T0 fct, bool cosine)
  {
  const complex_transform<T0> &transform = plan.rvv_fft()->rvv_plan();
  const complex_line_plan<T0> &line_plan = transform.line_plan();
  const cmplx<T0> *const w = plan.rvv_twiddle();
  const size_t n = in.shape(axis), im_distance = line_plan.im_distance();
  const size_t min_transposed = min_lines_for_lock_step<T0>(n, tuning::max_dct4_length<T0>());
  line_groups<T0, T0> groups(
      in, out, axis, {/*scratch_rows=*/n, /*min_lines=*/1, min_transposed, /*slow_lines=*/false});
  scratch_memory<T0> memory;
  const auto rows = [&](const line_group<T0, T0> &group)
  { return dct4_rows(transform, group, w, fct, cosine, memory); };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  {
    T0 *const re = scratch, *const im = scratch + im_distance;
    dct4_to_complex(from, n, cosine, w, fct, re, im);
    const T0 *const spectrum =
        line_plan.transform({nullptr, re, im}, nullptr, T0(1), true, scratch);
    dct4_from_complex(spectrum, spectrum + im_distance, w, to, n, cosine);
  };
  transform_lines(groups, memory, line_plan.scratch_size(), rows, line);
  }

// ---- type 1 and type 4 of odd length: in lock step only ----

// Type 1: the real transform of one period of the line, which goes on as the cosines or sines do:
//   x[0] x[1] ... x[n-1] ... x[2] x[1]                 2(n-1) numbers for the cosine transform,
//   0 x[0] x[1] ... x[n-1] 0 -x[n-1] ... -x[1] -x[0]   2(n+1) numbers for the sine transform.
// The second spectrum is imaginary; its elements 1 to n, with the other sign, are the result.
// ortho: the first and the last element have other factors, in the cosine transform only.
template<typename T0>
struct dct1_rows
  {
  const real_group<T0> &group;
  T0 fct;
  bool cosine, ortho;

  array_lines<T0> cosine_period() const
    {
    const array_lines<const T0> &in = group.lines.in;
    const size_t last = in.length - 1, lanes = group.lines.count;
    const array_lines<T0> period = group.get_rows(2 * last);
    copy_rows(period.rows(0, 1, last + 1), in, lanes, T0(1));
    copy_rows(period.rows(last + 1, 1, last - 1), in.rows(last - 1, -1, last - 1), lanes, T0(1));
    if (ortho)
      copy_rows(period.rows(0, ptrdiff_t(last), 2), in.rows(0, ptrdiff_t(last), 2), lanes,
          constants<T0>::sqrt2());
    return period;
    }
  array_lines<T0> sine_period() const
    {
    const array_lines<const T0> &in = group.lines.in;
    const size_t n = in.length, lanes = group.lines.count;
    const array_lines<T0> period = group.get_rows(2 * (n + 1));
    std::fill_n(period.row_address(0), lanes, T0(0));
    copy_rows(period.rows(1, 1, n), in, lanes, T0(1));
    std::fill_n(period.row_address(n + 1), lanes, T0(0));
    copy_rows(period.rows(n + 2, 1, n), in.rows(n - 1, -1, n), lanes, T0(-1));
    return period;
    }

  // Element k of the spectrum gives one row of the result.
  real_row_pair<T0> spectrum_row(const array_lines<T0> &period, size_t k) const
    {
    const array_lines<T0> &out = group.lines.out;
    const size_t n = out.length;
    if (cosine)
      {
      const bool at_an_end = (k == 0) || (k == n - 1);
      const T0 factor = ortho && at_an_end ? constants<T0>::sqrt2() / 2 : T0(1);
      T0 *const row = out.row_address(k);
      return {row, row, out.line_stride, factor, T0(0), T0(0), T0(0)};
      }
    if ((k == 0) || (k == n + 1))  // not wanted: to a row that has been read already
      {
      T0 *const row = period.row_address(0);
      return {row, row, period.line_stride, T0(0), T0(0), T0(0), T0(0)};
      }
    T0 *const row = out.row_address(k - 1);
    return {row, row, out.line_stride, T0(0), T0(-1), T0(0), T0(0)};
    }

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<T0> period = cosine ? cosine_period() : sine_period();
    const auto spectrum = [&](size_t k) { return spectrum_row(period, k); };
    group.forward(plan, period, spectrum, fct);
    }
  };

// Type 4 of odd length: FFTW's algorithm, see T_dcst4::exec. With h = n/2, let R be the spectrum of
// x[h], x[h+4], x[h+8], ..., where the line goes on beyond its end as the cosines do:
// x[n+j] = -x[n-1-j], x[2n+j] = -x[j]. Then two of the sums follow from each R[k]:
//   D[a] = re(exp(-pi i (2a+1)/4) R[k])   and   D[b] = re(exp(pi i (2b+1)/4) R[k]).
// The sine transform is the cosine transform of the line in reverse order, with the other sign for
// D[1], D[3], ...
template<typename T0>
struct dct4_odd_rows
  {
  const real_group<T0> &group;
  T0 fct;
  bool cosine;

  // twice the sums that follow from R[k]
  real_row_pair<T0> spectrum_row(const array_lines<T0> &out, size_t k) const
    {
    const size_t n = out.length, h = n / 2, i = (k - 1) / 2;
    const size_t a = k == 0 ? h : (k & 1) != 0 ? i : h + 1 + i;
    const size_t b = k == 0 ? h : (k & 1) != 0 ? n - 1 - i : h - 1 - i;
    // 2 sin(pi (2j+1)/4); for j+1 it is 2 cos(pi (2j+1)/4), and for j+2 it has the other sign
    const T0 r = constants<T0>::sqrt2(), twice_sin[4] = {r, r, -r, -r};
    const size_t turn = !cosine && ((a & 1) != 0) ? 2 : 0;  // a and b are both even or both odd
    const auto factor = [&](size_t j) { return twice_sin[(j + turn) & 3]; };
    T0 *const row_a = out.row_address(a), *const row_b = out.row_address(b);
    if (k == 0) return {row_a, row_b, out.line_stride, factor(a + 1), T0(0), T0(0), T0(0)};
    return {row_a, row_b, out.line_stride, factor(a + 1), factor(a), factor(b), factor(b + 1)};
    }

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> in = group.lines.in;
    const size_t n = in.length, lanes = group.lines.count;
    const array_lines<T0> out = group.lines.out, reordered = group.get_rows(n);
    // The continued line repeats itself after 4n elements. Each quarter is the line or its mirror
    // image, with one of the two signs.
    for (size_t j = 0, m = n / 2, count; j < n; j += count, m += 4 * count)
      {
      const size_t quarter = m / n, k = m % n;
      count = std::min(n - j, (n - 1 - k) / 4 + 1);
      const T0 sign = (quarter == 1) || (quarter == 2) ? T0(-1) : T0(1);
      const bool reverse = ((quarter & 1) != 0) == cosine;
      copy_rows(reordered.rows(j, 1, count),
          in.rows(reverse ? n - 1 - k : k, reverse ? -4 : 4, count), lanes, sign);
      }
    const auto spectrum = [&](size_t k) { return spectrum_row(out, k); };
    group.forward(plan, reordered, spectrum, fct);
    }
  };
