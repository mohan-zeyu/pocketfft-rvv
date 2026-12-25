// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: transforms with real results along one axis: cosine, sine, Hartley,
// FFTPACK's order.

// ---- transforms with real results: lines side by side ----

// q[l*lq] = g*p[l*lp] (distances in bytes)
template<typename T0>
POCKETFFT_RVV_TARGET void copy_row(T0 *q, ptrdiff_t lq, const T0 *p, ptrdiff_t lp, size_t cnt, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using D = real_row_pair<T0>;
  for (size_t l = 0, vl; l < cnt; l += vl)
    {
    vl = R::setvl(cnt - l);
    typename R::vec v = D::template ld<R>(p, ptrdiff_t(l), lp, vl);
    if (g != T0(1)) v = R::mul(v, g, vl);
    D::template sto<R>(q, ptrdiff_t(l), lq, v, vl);
    }
  }
// A group of lines and what each of the jobs below needs. They are called with a plan for lines
// side by side, see real_transform_fp::rows.
template<typename T0>
struct real_group
  {
  const array_lines<T0, 1> &x, &y;
  size_t cnt, most;
  scratch_memory<T0> &mem, &tmp;
  T0 fct;
  static constexpr ptrdiff_t T = sizeof(T0);
  T0 *in(size_t k) const { return bytes_after<T0>(x.p, ptrdiff_t(k) * x.st); }
  T0 *out(size_t k) const { return bytes_after<T0>(y.p, ptrdiff_t(k) * y.st); }
  // rows of the lines in another order
  T0 *row_memory(size_t n) const { return tmp.get(n * most); }
  void put(T0 *b, size_t j, size_t k, T0 g) const { copy_row(b + j * cnt, T, in(k), x.ls, cnt, g); }
  // the transform of n such rows; sp(k): where row k of the spectrum goes
  template<typename P, typename Sp>
  void forward(const P &p, const T0 *b, const Sp &sp, T0 f) const
    {
    p.forward_rows(b, ptrdiff_t(cnt) * T, T, sp, cnt, f, false, mem.get(p.rows_scratch(most)));
    }
  };
// Types 2 and 3. The line x = (x0, x1, x2, ...) reordered to (x0, x2, ..., x3, x1) has a spectrum V
// with 2 (x cos)[k] - 2i (x cos)[n-k] = exp(-pi i k/2n) V[k]. The sine transform is the cosine
// transform of x0, -x1, x2, -x3, ... in reverse order. Type 3 is type 2 backwards. w: cos(pi
// (i+1)/2n) for 0 <= i < n; c0: factor of element 0 of the spectrum
template<typename T0>
struct dct23_job
  {
  const real_group<T0> &g;
  int type;
  bool cosine;
  const T0 *w;
  T0 c0;
  template<typename P>
  void operator()(const P &p) const
    {
    const size_t n = g.x.n, h = (n + 1) / 2;
    const T0 odd = cosine ? T0(1) : T0(-1);
    T0 *const b = g.row_memory(n);
    const array_lines<T0, 1> &o = type == 2 ? g.y : g.x;  // where the spectrum is
    const auto sp = [&](size_t k) -> real_row_pair<T0>
    {
      const auto row = [&](size_t j)
      { return bytes_after<T0>(o.p, ptrdiff_t(cosine ? j : n - 1 - j) * o.st); };
      if (k == 0) return {row(0), row(0), o.ls, c0, T0(0), T0(0), T0(0)};
      return {row(k), row(n - k), o.ls, w[k - 1], w[n - k - 1], w[k - 1], w[n - k - 1]};
    };
    if (type == 2)
      {
      for (size_t j = 0; j < n; ++j)
        g.put(b, j, j < h ? 2 * j : 2 * (n - 1 - j) + 1, j < h ? T0(1) : odd);
      g.forward(p, b, sp, 2 * g.fct);
      return;
      }
    p.backward_rows(
        sp, b, ptrdiff_t(g.cnt) * g.T, g.T, g.cnt, g.fct, false, g.mem.get(p.rows_scratch(g.most)));
    for (size_t j = 0; j < n; ++j)
      copy_row(g.out(j < h ? 2 * j : 2 * (n - 1 - j) + 1), g.y.ls, b + j * g.cnt, g.T, g.cnt,
          j < h ? T0(1) : odd);
    }
  };
// Type 1: the transform of the line continued to an even (cosine) or odd (sine) sequence of 2(n-1)
// or 2(n+1) numbers
template<typename T0>
struct dct1_job
  {
  const real_group<T0> &g;
  bool cosine, ortho;
  template<typename P>
  void operator()(const P &p) const
    {
    const size_t n = g.x.n, N = cosine ? 2 * (n - 1) : 2 * (n + 1), o = cosine ? 0 : 1;
    const T0 r2 = T0(1.414213562373095048801688724209698L);
    T0 *const b = g.row_memory(N);
    for (size_t k = 0; k < n; ++k)
      {
      const T0 f = ortho && ((k == 0) || (k == n - 1)) ? r2 : T0(1);
      g.put(b, k + o, k, f);
      if (k + o > 0) g.put(b, N - k - o, k, cosine ? f : -f);
      }
    if (!cosine)
      for (size_t l = 0; l < g.cnt; ++l)
        b[l] = b[(n + 1) * g.cnt + l] = T0(0);
    g.forward(
        p, b,
        [&](size_t k) -> real_row_pair<T0>
        {
          if (cosine)
            return {g.out(k), g.out(k), g.y.ls,
                ortho && ((k == 0) || (k == n - 1)) ? r2 / 2 : T0(1), T0(0), T0(0), T0(0)};
          if ((k == 0) || (k == n + 1))
            return {b, b, g.T, T0(0), T0(0), T0(0), T0(0)};  // not wanted: anywhere
          return {g.out(k - 1), g.out(k - 1), g.y.ls, T0(0), T0(-1), T0(0), T0(0)};
        },
        g.fct);
    }
  };
// Type 4, n odd: FFTW's algorithm, see T_dcst4::exec
template<typename T0>
struct dct4_odd_job
  {
  const real_group<T0> &g;
  bool cosine;
  template<typename P>
  void operator()(const P &p) const
    {
    const size_t n = g.x.n, h = n / 2;
    T0 *const b = g.row_memory(n);
    for (size_t i = 0, m = h; i < n; ++i, m += 4)
      {
      const size_t q = m / n, r = (q & 1) != 0 ? n - 1 - m % n : m % n;
      g.put(b, i, cosine ? r : n - 1 - r, (q == 1) || (q == 2) ? T0(-1) : T0(1));
      }
    const auto sg = [](size_t i)
    {
      const T0 r2 = T0(1.414213562373095048801688724209698L);
      return (i & 2) != 0 ? -r2 : r2;
    };
    g.forward(
        p, b,
        [&](size_t k) -> real_row_pair<T0>
        {
          if (k == 0)
            return {g.out(h), g.out(h), g.y.ls, !cosine && ((h & 1) != 0) ? -sg(h + 1) : sg(h + 1),
                T0(0), T0(0), T0(0)};
          const size_t i = (k - 1) / 2, a = (k & 1) != 0 ? i : h + 1 + i,
                       c = (k & 1) != 0 ? n - 1 - i : h - 1 - i;  // two elements of the result
          const T0 f =
              !cosine && ((a & 1) != 0) ? T0(-1) : T0(1);  // a and c are both even or both odd
          return {g.out(a), g.out(c), g.y.ls, f * sg(a + 1), f * sg(a), f * sg(c), f * sg(c + 1)};
        },
        g.fct);
    }
  };
// Type 4, n even: a complex transform of length n/2 between two rotations, see T_dcst4::exec
template<typename T0>
void dct4_even(const real_group<T0> &g, const complex_plan<T0> &p, bool cosine, const cmplx<T0> *w)
  {
  const size_t n = g.x.n, h = n / 2;
  T0 *const s = g.mem.get(p.rows_scratch(g.most));
  const T0 q = cosine ? T0(2) : T0(-2);
  for (size_t i = 0; i < h; ++i)
    {
    const size_t a = 2 * i, b = n - 1 - 2 * i;
    read_complex_row(real_row_pair<T0>{g.in(cosine ? a : b), g.in(cosine ? b : a), g.x.ls, w[i].r,
                         -w[i].i, -w[i].r, w[i].i},
        s + 2 * i * g.cnt, g.cnt, g.fct, g.fct);
    }
  p.transform_rows_in_place(s, g.cnt, true, s + 2 * h * g.cnt);
  typename complex_plan<T0>::row_index r(p, 0);
  for (size_t i = 0; i < h; ++i, r.up())
    write_complex_row(real_row_pair<T0>{g.out(2 * i), g.out(n - 1 - 2 * i), g.y.ls, 2 * w[i].r,
                          -2 * w[i].i, q * w[i].r, -q * w[i].i},
        s + 2 * r.row() * g.cnt, g.cnt, T0(1), T0(1));
  }
// Hartley transforms: X[k] = a + ib gives the elements a+b and a-b, k and n-k for the first kind,
// n-k and k for the second one ("fht"). FFTPACK's order: X[0], re X[1], im X[1], re X[2], ...;
// back: from there. conj: with the conjugate spectrum
struct real_order
  {
  enum kind
    {
    hartley,
    fht,
    fftpack
    } k;
  bool back, conj;
  };
template<typename T0>
struct order_job
  {
  const real_group<T0> &g;
  real_order o;
  template<typename P>
  void operator()(const P &p) const
    {
    const size_t n = g.x.n;
    const bool pack = o.k == real_order::fftpack;
    const array_lines<T0, 1> &z = o.back ? g.x : g.y;
    const auto sp = [&](size_t k) -> real_row_pair<T0>
    {
      const auto row = [&](size_t j) { return bytes_after<T0>(z.p, ptrdiff_t(j) * z.st); };
      if ((k == 0) || (2 * k == n))
        {
        T0 *const r = row(pack && (k > 0) ? n - 1 : k);
        return {r, r, z.ls, T0(1), T0(0), T0(0), T0(0)};
        }
      if (pack) return {row(2 * k - 1), row(2 * k), z.ls, T0(1), T0(0), T0(-1), T0(0)};
      return {row(o.k == real_order::fht ? n - k : k), row(o.k == real_order::fht ? k : n - k),
          z.ls, T0(1), T0(1), T0(1), T0(1)};
    };
    T0 *const s = g.mem.get(p.rows_scratch(g.most));
    if (o.back)
      p.backward_rows(sp, g.out(0), g.y.st, g.y.ls, g.cnt, g.fct, o.conj, s);
    else
      p.forward_rows(g.in(0), g.x.st, g.x.ls, sp, g.cnt, g.fct, o.conj, s);
    }
  };
// f(group) for all lines of an array; false, and nothing done: they are long and one after the
// other, or f cannot do this length. rows: of complex numbers that f needs, in g.mem and g.tmp
// together. All threads get the same answer: there are no more threads than lines
// (util::thread_count), so each of them asks f at least once.
template<typename T0, typename F>
bool transform_in_lock_step(
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, T0 fct, size_t rows, const F &f)
  {
  const size_t n = in.shape(axis);
  if (in.size() == n) return false;  // one line
  scratch_memory<T0> mem, tmp;
  line_pair<T0, 1, 1> a(in, out, axis, rows, n <= tuning::max_dct_length<T0>() ? 8 : 0, true);
  if (!a.all_together(in, out)) return false;
  while (a.next())
    {
    const array_lines<T0, 1> x(a.in()), y(a.out());
    if (!f(real_group<T0>{x, y, a.cnt(), a.most, mem, tmp, fct})) return false;
    }
  return true;
  }

// ---- cosine and sine transforms of types 2 and 3, also line by line ----

// one line: spectrum elements 0 < k < n/2 at v+2*k, w as above
template<typename T0>
POCKETFFT_RVV_TARGET void dct_post(const T0 *v, T0 *y, const T0 *w, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, e = (n - 1) / 2; k <= e; k += vl)
    {
    vl = R::setvl(e + 1 - k);
    const auto z = R::load_interleaved(v + 2 * k, vl);
    const auto c = R::load(w + k - 1, vl), s = R::load_strided(w + n - k - 1, back, vl);
    const auto a = R::fma(R::mul(R::get0(z), c, vl), R::get1(z), s, vl),
               b = R::fms(R::mul(R::get0(z), s, vl), R::get1(z), c, vl);
    if (cosine)
      {
      R::store(y + k, a, vl);
      R::store_strided(y + n - k, back, b, vl);
      }
    else
      {
      R::store_strided(y + n - 1 - k, back, a, vl);
      R::store(y + k - 1, b, vl);
      }
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET void dct_pre(const T0 *x, T0 *v, const T0 *w, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, e = (n - 1) / 2; k <= e; k += vl)
    {
    vl = R::setvl(e + 1 - k);
    const auto a = cosine ? R::load(x + k, vl) : R::load_strided(x + n - 1 - k, back, vl),
               b = cosine ? R::load_strided(x + n - k, back, vl) : R::load(x + k - 1, vl);
    const auto c = R::load(w + k - 1, vl), s = R::load_strided(w + n - k - 1, back, vl);
    R::store_interleaved(
        v + 2 * k, R::fma(R::mul(a, c, vl), b, s, vl), R::fms(R::mul(a, s, vl), b, c, vl), vl);
    }
  }
template<typename T0>
void dct_lines(const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dcst23<T0> &plan, T0 fct,
    bool ortho, int type, bool cosine)
  {
  const real_transform<T0> &v(plan.rvv_fftplan().rvv_plan());
  const T0 *const w = plan.rvv_twiddle();
  const size_t n = in.shape(axis), h = (n + 1) / 2;
  const T0 r2 = T0(1.414213562373095048801688724209698L),
           c0 = !ortho ? T0(1)
      : type == 2      ? r2 / 2
                       : r2,
           g = cosine ? T0(1) : T0(-1);
  scratch_memory<T0> mem, tmp;
  line_buffers<T0> buf;
  line_pair<T0, 1, 1> a(in, out, axis, n, v.min_lines(tuning::max_dct_length<T0>()));
  while (a.next())
    {
    const array_lines<T0, 1> x(a.in()), y(a.out());
    const size_t cnt = a.cnt();
    if (a.together(4) &&
        v.with_rows_plan(
            dct23_job<T0>{real_group<T0>{x, y, cnt, a.most, mem, tmp, fct}, type, cosine, w, c0}))
      continue;
    T0 *const s = mem.get(v.scratch_size()), *const b = tmp.get(2 * n + 2), *const z = b + n;
    one_by_one(x, y, 0, cnt, buf,
        [&](const T0 *p, T0 *q)
        {
          constexpr ptrdiff_t T = sizeof(T0);
          T0 z0, zm = T0(0);
          if (type == 2)
            {
            copy_row(b, T, p, 2 * T, h, T0(1));
            copy_row(b + h, T, p + 2 * (n / 2) - 1, -2 * T, n / 2, g);
            v.forward(b, z, z0, zm, 2 * fct, false, s);
            dct_post(z, q, w, n, cosine);
            q[cosine ? 0 : n - 1] = z0 * c0;
            if ((n & 1) == 0) q[cosine ? n / 2 : n / 2 - 1] = zm * w[n / 2 - 1];
            }
          else
            {
            dct_pre(p, z, w, n, cosine);
            z0 = p[cosine ? 0 : n - 1] * c0;
            if ((n & 1) == 0) zm = p[cosine ? n / 2 : n / 2 - 1] * r2;
            v.backward(z, z0, zm, b, fct, false, s);
            copy_row(q, 2 * T, b, T, h, T0(1));
            copy_row(q + 2 * (n / 2) - 1, -2 * T, b + h, T, n / 2, g);
            }
        });
    }
  }

// ---- type 4 of even length, also line by line ----

// (yr[k*ys], yi[k*yt]) = (g*re, h*im) of (xr[k*xs] + i*xi[k*xt]) * w[k]
template<typename T0>
POCKETFFT_RVV_TARGET void rotate_line(const T0 *xr, ptrdiff_t xs, const T0 *xi, ptrdiff_t xt,
    const cmplx<T0> *w, T0 *yr, ptrdiff_t ys, T0 *yi, ptrdiff_t yt, size_t cnt, T0 g, T0 h)
  {
  using R = vector_ops<T0, 1>;
  using D = real_row_pair<T0>;
  constexpr ptrdiff_t T = sizeof(T0);
  for (size_t l = 0, vl; l < cnt; l += vl)
    {
    vl = R::setvl(cnt - l);
    const auto z = R::load_interleaved(&w[l].r, vl);
    const auto c = R::get0(z), s = R::get1(z);
    const auto a = D::template ld<R>(xr, ptrdiff_t(l), xs * T, vl),
               b = D::template ld<R>(xi, ptrdiff_t(l), xt * T, vl);
    D::template sto<R>(
        yr, ptrdiff_t(l), ys * T, R::mul(R::fms(R::mul(a, c, vl), b, s, vl), g, vl), vl);
    D::template sto<R>(
        yi, ptrdiff_t(l), yt * T, R::mul(R::fma(R::mul(b, c, vl), a, s, vl), h, vl), vl);
    }
  }
template<typename T0>
void dct4_lines(
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dcst4<T0> &plan, T0 fct, bool cosine)
  {
  const complex_transform<T0> &v(plan.rvv_fft()->rvv_plan());
  const complex_line_plan<T0> &c(v.line_plan());
  const cmplx<T0> *const w = plan.rvv_twiddle();
  const size_t n = in.shape(axis), h = n / 2, d = c.im_distance();
  scratch_memory<T0> mem, tmp;
  line_buffers<T0> buf;
  line_pair<T0, 1, 1> a(
      in, out, axis, n, min_lines_for_lock_step<T0>(n, tuning::max_dct_length<T0>() / 2));
  while (a.next())
    {
    const array_lines<T0, 1> x(a.in()), y(a.out());
    const size_t cnt = a.cnt();
    const complex_plan<T0> *r = a.together() ? v.rows_plan() : nullptr;
    if (r != nullptr)
      {
      dct4_even(real_group<T0>{x, y, cnt, a.most, mem, tmp, fct}, *r, cosine, w);
      continue;
      }
    T0 *const s = mem.get(c.scratch_size());
    one_by_one(x, y, 0, cnt, buf,
        [&](const T0 *p, T0 *q)
        {
          if (cosine)
            rotate_line(p, 2, p + n - 1, -2, w, s, 1, s + d, 1, h, fct, fct);
          else
            rotate_line(p + n - 1, -2, p, 2, w, s, 1, s + d, 1, h, fct, fct);
          const T0 *z = c.transform({nullptr, s, s + d}, nullptr, T0(1), true, s);
          rotate_line(z, 1, z + d, 1, w, q, 2, q + n - 1, -2, h, T0(2), cosine ? T0(-2) : T0(2));
        });
    }
  }
