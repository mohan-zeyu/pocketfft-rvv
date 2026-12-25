// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: complex transforms, and transforms between real and complex numbers,
// along one axis of an array.

template<typename T0>
void c2c_lines(const cndarr<cmplx<T0>> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_c<T0> &plan, T0 fct, bool fwd)
  {
  const complex_transform<T0> &v(plan.rvv_plan());
  const complex_line_plan<T0> &c(v.line_plan());
  const size_t n = in.shape(axis), VL = lanes_per_register<T0>();
  scratch_memory<T0> mem;
  line_buffers<T0> buf;
  line_pair<T0, 2, 2> a(in, out, axis, n, n < tuning::registers_of_a_long_line() * VL ? 2 * VL : 0);
  while (a.next())
    {
    const array_lines<T0, 2> x(a.in()), y(a.out());
    const size_t cnt = a.cnt();
    const complex_plan<T0> *r = a.together() ? v.rows_plan() : nullptr;
    if (r != nullptr)
      {
      T0 *const s = mem.get(r->rows_scratch(a.most));
      const T0 *p = x.address(0);
      T0 *q = y.address(0);
      if (a.adjacent())
        {
        r->transform_rows(
            p, x.st / ptrdiff_t(sizeof(T0)), q, y.st / ptrdiff_t(sizeof(T0)), cnt, fct, fwd, s);
        continue;
        }
      for (size_t m = 0; m < n; ++m)
        gather_row(s + 2 * m * cnt, bytes_after<T0>(p, ptrdiff_t(m) * x.st),
            bytes_after<T0>(p, ptrdiff_t(m) * x.st) + 1, x.ls, cnt);
      r->transform_rows_in_place(s, cnt, fwd, s + 2 * n * cnt);
      typename complex_plan<T0>::row_index k(*r, 0);
      for (size_t m = 0; m < n; ++m, k.up())
        write_complex_row(complex_row<T0>{bytes_after<T0>(q, ptrdiff_t(m) * y.st), y.ls},
            s + 2 * k.row() * cnt, cnt, fct, fct);
      continue;
      }
    T0 *const s = mem.get(c.scratch_size());
    one_by_one(x, y, 0, cnt, buf,
        [&](const T0 *p, T0 *q) { c.transform({p, nullptr, nullptr}, q, fct, fwd, s); });
    }
  }
// what the generic functions below do with a plan for lines side by side (a lambda cannot be
// generic in C++11)
template<typename T0>
struct r2c_rows
  {
  const array_lines<T0, 1> &x;
  const array_lines<T0, 2> &y;
  size_t cnt, most;
  T0 fct;
  bool cj;
  scratch_memory<T0> &mem;
  template<typename P>
  void operator()(const P &p) const
    {
    p.forward_rows(x.address(0), x.st, x.ls, complex_rows<T0>{y.address(0), y.st, y.ls}, cnt, fct,
        cj, mem.get(p.rows_scratch(most)));
    }
  };
template<typename T0>
struct c2r_rows
  {
  const array_lines<T0, 2> &x;
  const array_lines<T0, 1> &y;
  size_t cnt, most;
  T0 fct;
  bool cj;
  scratch_memory<T0> &mem;
  template<typename P>
  void operator()(const P &p) const
    {
    p.backward_rows(complex_rows<const T0>{x.address(0), x.st, x.ls}, y.address(0), y.st, y.ls, cnt,
        fct, cj, mem.get(p.rows_scratch(most)));
    }
  };
// real -> complex (fwd: exp(-...)) along one axis
template<typename T0>
void r2c_lines(const cndarr<T0> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  const real_transform<T0> &v(plan.rvv_plan());
  const size_t n = in.shape(axis), h = n / 2;
  scratch_memory<T0> mem;
  line_buffers<T0> buf;
  line_pair<T0, 1, 2> a(in, out, axis, h + 1, v.min_lines(tuning::max_real_length<T0>()));
  while (a.next())
    {
    const array_lines<T0, 1> x(a.in());
    const array_lines<T0, 2> y(a.out());
    const size_t cnt = a.cnt();
    if (a.together((n & 1) != 0 ? 4 : 1) &&
        v.with_rows_plan(r2c_rows<T0>{x, y, cnt, a.most, fct, !fwd, mem}))
      continue;
    T0 *const s = mem.get(v.scratch_size());
    one_by_one(x, y, 0, cnt, buf,
        [&](const T0 *p, T0 *q)
        {
          T0 x0, xm = T0(0);
          v.forward(p, q, x0, xm, fct, !fwd, s);
          q[0] = x0;
          q[1] = T0(0);
          if ((n & 1) == 0)
            {
            q[2 * h] = xm;
            q[2 * h + 1] = T0(0);
            }
        });
    }
  }
template<typename T0>
void c2r_lines(const cndarr<cmplx<T0>> &in, ndarr<T0> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  const real_transform<T0> &v(plan.rvv_plan());
  const size_t n = out.shape(axis), h = n / 2;
  scratch_memory<T0> mem;
  line_buffers<T0> buf;
  line_pair<T0, 2, 1> a(in, out, axis, h + 1, v.min_lines(tuning::max_real_length<T0>()));
  while (a.next())
    {
    const array_lines<T0, 2> x(a.in());
    const array_lines<T0, 1> y(a.out());
    const size_t cnt = a.cnt();
    if (a.together((n & 1) != 0 ? 4 : 1) &&
        v.with_rows_plan(c2r_rows<T0>{x, y, cnt, a.most, fct, fwd, mem}))
      continue;
    T0 *const s = mem.get(v.scratch_size());
    one_by_one(x, y, 0, cnt, buf, [&](const T0 *p, T0 *q)
        { v.backward(p, p[0], ((n & 1) == 0) ? p[2 * h] : T0(0), q, fct, fwd, s); });
    }
  }
