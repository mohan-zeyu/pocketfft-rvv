// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: complex transforms by passes: one line, a long line as a matrix, or
// lines in lock step.

// one line of data: interleaved complex numbers at p or, if p is null, separate re and im arrays
template<typename T0>
struct line_source
  {
  const T0 *p, *r, *i;
  };

// The factors of n in the order of the passes: 8 and 4, odd primes, the largest first, a single 2.
// This gives the second pass over a line as many lanes as possible.
struct radices
  {
  size_t cnt, f[40];  // 3^40 is the largest power of 3 below 2^64
  size_t top;         // the largest one without a butterfly of its own, or 0
  static bool generic(size_t ip) { return ip > tuning::max_own_radix(); }
  explicit radices(size_t n) : cnt(0), top(0)
    {
    size_t e2 = 0;
    while ((n != 0) && ((n & 1) == 0))
      {
      ++e2;
      n >>= 1;
      }
    size_t fours = (e2 == 1) ? 0 : (3 - e2 % 3) % 3;  // 2^e2 = 4^fours * 8^...
    for (size_t e = e2 - 2 * fours; e >= 3; e -= 3)
      f[cnt++] = 8;
    for (; fours > 0; --fours)
      f[cnt++] = 4;
    const size_t odd = cnt;
    for (size_t d = 3; d * d <= n; d += 2)
      while ((n % d) == 0)
        {
        f[cnt++] = d;
        n /= d;
        }
    if (n > 1) f[cnt++] = n;
    if ((cnt > odd) && generic(f[cnt - 1])) top = f[cnt - 1];
    std::reverse(f + odd, f + cnt);
    if (e2 == 1) f[cnt++] = 2;
    if (cnt == 0) f[cnt++] = 1;  // the general butterfly of radix 1 changes nothing
    }
  };

// Complex transform by mixed-radix passes: single lines with Stockham's autosorting passes (out of
// place), lines side by side in place and depth first. The backward transform is computed as the
// forward one with re and im exchanged on both sides.
template<typename T0>
class complex_plan
  {
  private:
  struct pass
    {
    size_t ip, l1, ido;
    bool along_i;  // single line: lanes along i instead of k
    twiddle_table<T0> tw;
    T0 *cs;  // radix without a butterfly of its own: the roots of order ip
    };
  size_t n, np,
      maxgen;  // length, number of passes, largest radix without a butterfly of its own (or 0)
  arr<T0> mem;
  arr<pass> ps;
  // Long lines: no passes but the two plans for the columns and the rows of a matrix. strip: so
  // many of them are transformed together, see line_as_matrix. ta: cos, sin of 2 pi g*strip*k/n for
  // the columns g*strip and the rows k, tb: the same for the columns 0 <= l < strip.
  std::unique_ptr<complex_plan> cols, rws;
  size_t strip;
  T0 *ta, *tb;

  static bool generic(size_t ip) { return radices::generic(ip); }
  // the lanes that the vectors of a loop over cnt elements offer, see one_register
  static size_t lanes(size_t ip, size_t cnt, size_t v1)
    {
    const size_t v = (ip <= 4) && (cnt > v1) ? 2 * v1 : v1;
    return (cnt + v - 1) / v * v;
    }
  // whether the pass is cheaper with strided accesses, because it fills more lanes that way
  static bool lanes_along_i(size_t ip, size_t l1, size_t ido, size_t v1)
    {
    return (l1 > 1) && (ido > 1) &&
        (l1 * lanes(ip, ido, v1) * tuning::strided_cost<T0>() <
            ido * lanes(ip, l1, v1) * tuning::consecutive_cost());
    }

  // the number of rows of the matrix: the largest product of radices up to sqrt(n) that leaves two
  // passes or more for the columns and for the rows, as transform_rows_from_interleaved and
  // transform_rows_from_split need; or 0. m, a product of c radices: the part of those before the
  // q-th.
  size_t split(const radices &f, size_t q = 0, size_t m = 1, size_t c = 0) const
    {
    if (q == f.cnt) return (c >= 2) && (f.cnt >= c + 2) ? m : 0;
    const size_t without = split(f, q + 1, m, c), with = m * f.f[q];
    return (with <= n / with) ? std::max(without, split(f, q + 1, with, c + 1)) : without;
    }

  public:
  // Rough number of cycles of one line, to choose between algorithms: radix by radix what a
  // butterfly costs per element with full vectors, times the lanes that the vectors of the pass
  // offer. lot: as below, the cost is that of all these lines.
  static double line_cost(size_t len, const radices &f, size_t lot = 1)
    {
    const size_t v1 = lanes_per_register<T0>();
    double res = 0;
    size_t l1 = lot;
    for (size_t q = 0; q < f.cnt; ++q)
      {
      const size_t ip = f.f[q], ido = len * lot / (l1 * ip);
      res += double(std::min(l1 * lanes(ip, ido, v1), ido * lanes(ip, l1, v1)) * ip) *
          tuning::butterfly_cost(ip);
      l1 *= ip;
      }
    return res;
    }
  static double line_cost(size_t len) { return line_cost(len, radices(len)); }
  // whether a line is transformed as a matrix
  static bool is_long(size_t len) { return len >= tuning::long_line_bytes() / (2 * sizeof(T0)); }
  // lot: the line functions transform that many lines at once, element m of line b at b + lot*m,
  // before and after (split format). rows: the plan is for the functions rows_... (always possible
  // unless the line is long). Length 0 makes an empty plan.
  explicit complex_plan(size_t length, size_t lot = 1, bool rows = false)
      : n(length), np(0), maxgen(0), strip(0), ta(nullptr), tb(nullptr)
    {
    if (n > 0) make(lot, rows);
    }
  complex_plan(complex_plan &&) = default;
  complex_plan &operator=(complex_plan &&) = default;
  POCKETFFT_NOINLINE ~complex_plan() {
  }  // GCC would put a copy of it, with those of cols and rws inside, in dozens of places

  private:
  void make(size_t lot, bool rows)
    {
    const radices f(n);
    if (is_long(n) && (lot == 1) && !rows)
      if (const size_t n1 = split(f))
        {
        const size_t n2 = n / n1, C = size_t(twiddle_chunk<T0>());
        // Wide strips are easier to prefetch, but double the scratch memory.
        const bool fits_with_arrays = 6 * n * sizeof(T0) < tuning::small_l2_bytes();
        const bool wide_rows_too_large = 4 * n2 * C * sizeof(T0) > tuning::max_strip_rows_bytes();
        strip = fits_with_arrays && wide_rows_too_large
            ? C
            : POCKETFFT_RVV_STRIP_BYTES / tuning::narrow_bytes() * C;
        const size_t g = (n2 + strip - 1) / strip;
        cols.reset(new complex_plan(n1, 1, true));
        rws.reset(new complex_plan(n2, 1, true));
        mem.resize(2 * n1 * (g + strip));
        ta = mem.data();
        tb = ta + 2 * n1 * g;
        root_table(ta, C, 2 * n1, n1, n, 0, g, n1, strip);
        root_table(tb, C, 2 * strip, strip, n, 0, n1, strip);
        return;
        }
    const size_t v1 = lanes_per_register<T0>();
    size_t l1 = 1, sz = 0;
    np = f.cnt;
    maxgen = f.top;
    ps.resize(np);
    for (size_t q = 0; q < np; ++q)
      {
      const size_t ip = f.f[q], ido = n / (l1 * ip);
      ps[q] = {ip, l1 * lot, ido, lanes_along_i(ip, l1 * lot, ido, v1), {nullptr, ip - 1}, nullptr};
      if (ido > 1) sz += twiddle_table<T0>::size(ip - 1, ido);
      if (generic(ip)) sz += 2 * ip;
      l1 *= ip;
      }
    if (sz == 0) return;
    mem.resize(sz);
    T0 *m = mem.data();
    for (size_t q = 0; q < np; ++q)
      {
      pass &p(ps[q]);
      if (p.ido > 1)
        {
        pass_twiddles(m, p.ip * p.ido, 1, p.ip, p.ido);
        p.tw.w = m;
        m += twiddle_table<T0>::size(p.ip - 1, p.ido);
        }
      if (generic(p.ip))
        {
        p.cs = m;
        m += 2 * p.ip;
        roots_of_unity(p.cs, p.ip, p.ip - 1);
        }
      }
    }

  public:
  size_t length() const { return n; }

  // ---- one line ----

  // s: two pairs of scratch arrays (re at s[k], im at s[k]+d, d >= n; what lies between them may be
  // overwritten, too), tmp: line_scratch() elements more. The first pass writes to s[w]. If y is
  // all null the result stays in scratch memory; transform_line() returns the index of the pair
  // that holds it. fct applies to interleaved output only.
  size_t line_scratch() const
    {
    return cols ? std::max(cols->rows_scratch(strip), rws->rows_scratch(strip))
                : 2 * maxgen * lanes_per_register<T0>();
    }
  int transform_line(
      line_source<T0> x, int w, T0 *y, T0 fct, bool fwd, T0 *const s[2], size_t d, T0 *tmp) const
    {
    if (cols) return line_as_matrix(x, w, y, fct, fwd, s, d, tmp);
    if ((np == 1) && (x.p != nullptr))  // the last pass does not read interleaved numbers
      {
      gather_split(s[w], s[w] + d, x.p, ptrdiff_t(2 * sizeof(T0)), n);
      x = {nullptr, s[w], s[w] + d};
      w ^= 1;
      }
    for (size_t q = 0; q + 1 < np; ++q, w ^= 1)
      {
      const pass &p(ps[q]);
      const radix_any<T0> g{p.ip, p.cs, tmp};
      T0 *b = s[w];
      using R = vector_ops<T0, 1>;
      const ptrdiff_t ido = ptrdiff_t(p.ido);
      if (x.p != nullptr)
        {
        if (fwd)
          POCKETFFT_RVV_FOR_RADIX(
              p.ip, g, pass_first, p.ido, (in_interleaved<R, false>{x.p, 2 * ido}), b, b + d, p.tw);
        else
          POCKETFFT_RVV_FOR_RADIX(
              p.ip, g, pass_first, p.ido, (in_interleaved<R, true>{x.p, 2 * ido}), b, b + d, p.tw);
        x.p = nullptr;
        }
      else
        {
        if ((q == 0) && !fwd) std::swap(x.r, x.i);
        if (p.l1 == 1)
          POCKETFFT_RVV_FOR_RADIX(
              p.ip, g, pass_first, p.ido, (in_split<R>{x.r, x.i, ido}), b, b + d, p.tw);
        else if (p.along_i)
          POCKETFFT_RVV_FOR_RADIX(
              p.ip, g, pass_middle_strided, p.ido, p.l1, x.r, x.i, b, b + d, p.tw);
        else
          POCKETFFT_RVV_FOR_RADIX(p.ip, g, pass_middle, p.ido, p.l1, x.r, x.i, b, b + d, p.tw);
        }
      x.r = b;
      x.i = b + d;
      }
    if ((np == 1) && !fwd) std::swap(x.r, x.i);
    const pass &p(ps[np - 1]);
    const radix_any<T0> g{p.ip, p.cs, tmp};
    if (y != nullptr)
      {
      if (!fwd)
        POCKETFFT_RVV_FOR_RADIX(p.ip, g, pass_last, yes(), yes(), p.l1, x.r, x.i, y, fct);
      else if (fct != T0(1))
        POCKETFFT_RVV_FOR_RADIX(p.ip, g, pass_last, no(), yes(), p.l1, x.r, x.i, y, fct);
      else
        POCKETFFT_RVV_FOR_RADIX(p.ip, g, pass_last, no(), no(), p.l1, x.r, x.i, y, fct);
      return -1;
      }
    POCKETFFT_RVV_FOR_RADIX(
        p.ip, g, pass_middle, 1, p.l1, x.r, x.i, s[w] + (fwd ? 0 : d), s[w] + (fwd ? d : 0), p.tw);
    return w;
    }

  bool can_transform_rows() const { return !cols; }

  private:
  // Every pass over a line that is larger than the L2 cache reads and writes all of it in main
  // memory. The four-step algorithm does that only twice: with the line as a matrix of n1 rows and
  // n2 columns, transform the columns (length n1, a strip of them in lock step), multiply element k
  // of column j by exp(-2 pi i j*k/n) and transform the rows (length n2), whose results are the
  // columns of the output. Backward: BWD(x)[k] = FWD(x)[-k]; for rows to scratch memory, exchange
  // re and im on both sides. In between, the matrix is stored in the order in which the second step
  // reads it: a block for each group of rows k, in it for each j the re parts of these rows, then
  // their im parts. In a plain matrix a group would be spread over addresses n1 elements apart,
  // which compete for a few sets of the cache if n1 is a power of two, and which are hard to
  // prefetch.
  int line_as_matrix(
      line_source<T0> x, int w, T0 *y, T0 fct, bool fwd, T0 *const s[2], size_t d, T0 *tmp) const
    {
    const size_t n1 = cols->n, n2 = rws->n;
    T0 *const m = s[w];  // the matrix after the first step
    const T0 *t = ta;
    for (size_t j = 0; j < n2; j += strip, t += 2 * n1)
      {
      const size_t lanes = std::min(strip, n2 - j);
      if (x.p != nullptr)
        cols->transform_rows_from_interleaved(x.p + 2 * j, ptrdiff_t(2 * n2), lanes, tmp);
      else
        cols->transform_rows_from_split(x.r + j, x.i + j, ptrdiff_t(n2), lanes, tmp);
      row_index r(*cols, 0);
      for (size_t k = 0; k < n1; ++k, r.up())
        {
        const size_t o = (fwd || (k == 0)) ? k : n1 - k, group = o - (o & (strip - 1)),
                     rows = std::min(strip, n1 - group);
        T0 *const p = m + 2 * (group * n2 + j * rows) + (o - group);
        const T0 *const y0 = tb + 2 * strip * o;
        transpose_row(tmp + 2 * r.row() * lanes, p, p + rows, ptrdiff_t(2 * rows * sizeof(T0)), y0,
            y0 + strip, t[o], t[n1 + o], fwd ? T0(1) : T0(-1), lanes);
        }
      }
    T0 *yr = s[w ^ 1], *yi = yr + d;  // the result, if it stays in scratch memory
    const bool turned = !fwd && (y == nullptr);
    if (turned) std::swap(yr, yi);
    for (size_t k = 0; k < n1; k += strip)
      {
      const size_t lanes = std::min(strip, n1 - k);
      const ptrdiff_t os = ptrdiff_t(n1);
      const rows_end e = (y != nullptr)
          ? rows_end{rows_end::interleaved, y + 2 * k, nullptr, 2 * os, fct, fwd}
          : rows_end{rows_end::two_runs, yr + k, yi + k, os, T0(1), true};
      const T0 *const p = m + 2 * k * n2;
      rws->transform_rows_from_split(
          p + (turned ? lanes : 0), p + (turned ? 0 : lanes), ptrdiff_t(2 * lanes), lanes, tmp, e);
      }
    return (y != nullptr) ? -1 : (w ^ 1);
    }

  public:
  // ---- lines side by side ----

  // the first pass, from rows elsewhere to scratch memory
  template<typename P>
  void first_rows(const P &in, size_t lanes, T0 *s) const
    {
    const pass &p(ps[0]);
    const radix_any<T0> g{p.ip, p.cs, s + 2 * n * lanes};
    const ptrdiff_t row = ptrdiff_t(2 * lanes);
    POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, 1, p.ido, in,
        rows_packed<T0>{s, ptrdiff_t(p.ido) * row, row, 0, false}, lanes, p.tw);
    }
  // Interleaved: lane l of element m at in + m*is + 2*l and out + m*os + 2*l (strides in elements
  // of T0); in may be out.
  size_t rows_scratch(size_t lanes) const { return 2 * n * lanes + line_scratch(); }
  void transform_rows(const T0 *in, ptrdiff_t is, T0 *out, ptrdiff_t os, size_t lanes, T0 fct,
      bool fwd, T0 *s) const
    {
    const pass &p(ps[0]);
    const rows_interleaved<T0> x{in, ptrdiff_t(p.ido) * is, is, 0};
    if (np > 1)
      {
      first_rows(x, lanes, s);
      rows_rest(1, s, 0, 1, lanes, rows_end{rows_end::interleaved, out, nullptr, os, fct, fwd},
          s + 2 * n * lanes);
      return;
      }
    last_rows(p, radix_any<T0>{p.ip, p.cs, s}, 1, x, out, fwd ? out : out + ptrdiff_t(n) * os,
        fwd ? os : -os, 0, fct, lanes);
    }
  // Forward or backward in scratch memory; element k of the result ends up in scratch row
  // digit_reversed(k), see row_index. tmp: line_scratch() elements
  void transform_rows_in_place(T0 *s, size_t lanes, bool fwd, T0 *tmp) const
    {
    if (n > 1) rows_rest(0, s, 0, 1, lanes, rows_end::in_scratch(fwd), tmp);
    }
  // the same (forward), from rows of interleaved numbers elsewhere, is elements of T0 apart (at
  // least two passes)
  void transform_rows_from_interleaved(const T0 *in, ptrdiff_t is, size_t lanes, T0 *s) const
    {
    first_rows(rows_interleaved<T0>{in, ptrdiff_t(ps[0].ido) * is, is, 0}, lanes, s);
    rows_rest(1, s, 0, 1, lanes, rows_end::in_scratch(true), s + 2 * n * lanes);
    }
  // the same from rows of re parts and rows of im parts
  void transform_rows_from_split(
      const T0 *inr, const T0 *ini, ptrdiff_t is, size_t lanes, T0 *s) const
    {
    transform_rows_from_split(inr, ini, is, lanes, s, rows_end::in_scratch(true));
    }

  private:
  struct rows_end
    {
    enum kind
      {
      interleaved,
      two_runs,
      in_place
      } k;
    T0 *r, *i;
    ptrdiff_t os;
    T0 fct;
    bool fwd;
    static rows_end in_scratch(bool fwd) { return {in_place, nullptr, nullptr, 0, T0(1), fwd}; }
    };
  void transform_rows_from_split(
      const T0 *inr, const T0 *ini, ptrdiff_t is, size_t lanes, T0 *s, const rows_end &e) const
    {
    first_rows(rows_split<const T0>{inr, ini, ptrdiff_t(ps[0].ido) * is, is, 0}, lanes, s);
    if (np > 1) rows_rest(1, s, 0, 1, lanes, e, s + 2 * n * lanes);
    }

  public:
  // backward, from scratch rows in natural order (overwritten) to rows of re parts and rows of im
  // parts
  void transform_rows_to_split(T0 *s, size_t lanes, T0 *outr, T0 *outi, ptrdiff_t os) const
    {
    rows_rest(0, s, 0, 1, lanes, rows_end{rows_end::two_runs, outr, outi, os, T0(1), false},
        s + 2 * n * lanes);
    }
  // walks through the output indices k one by one and knows the row where transform_rows_in_place
  // and transform_rows_from_split left them
  class row_index
    {
    private:
    const pass *ps;
    size_t np, r, dig[40];

    public:
    row_index(const complex_plan &p, size_t k) : ps(p.ps.data()), np(p.np), r(0)
      {
      for (size_t q = 0; q < np; ++q)
        {
        dig[q] = k % ps[q].ip;
        k /= ps[q].ip;
        r += dig[q] * ps[q].ido;
        }
      }
    size_t row() const { return r; }
    void up()
      {
      for (size_t q = 0; q < np; ++q)
        {
        r += ps[q].ido;
        if (++dig[q] < ps[q].ip) return;
        r -= ps[q].ip * ps[q].ido;
        dig[q] = 0;
        }
      }
    void down()
      {
      for (size_t q = 0; q < np; ++q)
        {
        if (dig[q] > 0)
          {
          --dig[q];
          r -= ps[q].ido;
          return;
          }
        dig[q] = ps[q].ip - 1;
        r += dig[q] * ps[q].ido;
        }
      }
    };

  private:
  // The passes from q on. s: the blocks that one butterfly of pass q-1 left behind; block b holds
  // the outputs o + b*st plus multiples of st*blocks.
  void rows_rest(
      size_t q, T0 *s, size_t o, size_t st, size_t lanes, const rows_end &e, T0 *tmp) const
    {
    const pass &p(ps[q]);
    const radix_any<T0> g{p.ip, p.cs, tmp};
    const size_t blocks = (q == 0) ? 1 : ps[q - 1].ip;
    const ptrdiff_t row = ptrdiff_t(2 * lanes), blk = ptrdiff_t(p.ip * p.ido) * row,
                    leg = ptrdiff_t(p.ido) * row;
    const bool sw = (e.k != rows_end::interleaved) && !e.fwd;  // backward: exchange re and im
    if (q + 1 < np)
      {
      for (size_t b = 0; b < blocks; ++b, s += blk)
        {
        POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, 1, p.ido,
            rows_packed<const T0>{s, leg, row, 0, sw}, rows_packed<T0>{s, leg, row, 0, sw}, lanes,
            p.tw);
        rows_rest(q + 1, s, o + b * st, st * blocks, lanes, e, tmp);
        }
      return;
      }
    const ptrdiff_t n1 = ptrdiff_t(n / p.ip);  // distance of the outputs of one butterfly
    if (e.k == rows_end::in_place)
      POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, blocks, 1,
          rows_packed<const T0>{s, leg, row, blk, sw}, rows_packed<T0>{s, leg, row, blk, sw}, lanes,
          p.tw);
    else if (e.k == rows_end::two_runs)
      POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, blocks, 1,
          rows_packed<const T0>{s, leg, row, blk, sw},
          rows_split<T0>{(sw ? e.i : e.r) + ptrdiff_t(o) * e.os,
              (sw ? e.r : e.i) + ptrdiff_t(o) * e.os, n1 * e.os, 0, ptrdiff_t(st) * e.os},
          lanes, p.tw);
    else
      {
      const ptrdiff_t os = e.fwd ? e.os : -e.os, step = ptrdiff_t(st) * os;
      T0 *to = (e.fwd ? e.r : e.r + ptrdiff_t(n) * e.os) + ptrdiff_t(o) * os;
      size_t b = 0;
      if (!e.fwd && (o == 0))
        {
        last_rows(p, g, 1, rows_packed<const T0>{s, leg, row, 0, false}, e.r, to, n1 * os, 0, e.fct,
            lanes);
        b = 1;
        s += blk;
        to += step;
        }
      if (b < blocks)
        last_rows(p, g, blocks - b, rows_packed<const T0>{s, leg, row, blk, false}, to, to, n1 * os,
            step, e.fct, lanes);
      }
    }
  template<typename In>
  void last_rows(const pass &p, const radix_any<T0> &g, size_t blocks, const In &in, T0 *r, T0 *q,
      ptrdiff_t leg, ptrdiff_t blk, T0 fct, size_t lanes) const
    {
    if (fct != T0(1))
      POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, blocks, 1, in,
          (rows_out<T0, true>{r, q, leg, 0, blk, fct}), lanes, p.tw);
    else
      POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, blocks, 1, in,
          (rows_out<T0, false>{r, q, leg, 0, blk, fct}), lanes, p.tw);
    }
  };

#undef POCKETFFT_RVV_FOR_RADIX
