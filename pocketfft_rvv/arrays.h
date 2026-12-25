// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the lines of an array: which ones together, by which thread, from where
// to where.

// cnt lines of n elements of E numbers, st bytes from element to element, ls from line to line <->
// consecutive elements, d numbers from line to line. One vector of each line in turn, because
// neighbouring lines share their cache lines.
template<size_t E, typename T0>
POCKETFFT_RVV_TARGET void gather_lines(
    T0 *buf, size_t d, const T0 *p, ptrdiff_t st, ptrdiff_t ls, size_t n, size_t cnt)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < n;
       k += vl, buf += E * vl, p = bytes_after_v<T0>(p, ptrdiff_t(vl) * st))
    {
    vl = R::setvl(n - k);
    const T0 *a = p;
    T0 *o = buf;
    for (size_t q = 0; q < cnt; ++q, a = bytes_after_v<T0>(a, ls), o += d)
      if (E == 1)
        R::store(o, R::load_strided(a, st, vl), vl);
      else
        R::store_interleaved(o, R::load_strided(a, st, vl), R::load_strided(a + 1, st, vl), vl);
    }
  }
template<size_t E, typename T0>
POCKETFFT_RVV_TARGET void scatter_lines(
    T0 *p, ptrdiff_t st, ptrdiff_t ls, const T0 *buf, size_t d, size_t n, size_t cnt)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < n;
       k += vl, buf += E * vl, p = bytes_after_v<T0>(p, ptrdiff_t(vl) * st))
    {
    vl = R::setvl(n - k);
    T0 *a = p;
    const T0 *o = buf;
    for (size_t q = 0; q < cnt; ++q, a = bytes_after_v<T0>(a, ls), o += d)
      {
      if (E == 1)
        {
        R::store_strided(a, st, R::load(o, vl), vl);
        continue;
        }
      const auto v = R::load_interleaved(o, vl);
      R::store_strided(a, st, R::get0(v), vl);
      R::store_strided(a + 1, st, R::get1(v), vl);
      }
    }
  }

// ---- lines of an array ----

inline bool all_multiples_of(size_t unit, std::initializer_list<ptrdiff_t> v)
  {
  for (auto x : v)
    if (x % ptrdiff_t(unit) != 0) return false;
  return true;
  }

// Lines in memory: elements of E numbers (1 real, 2 complex), n per line; st bytes from element to
// element, ls from line to line.
template<typename T0, size_t E>
struct array_lines
  {
  void *p;
  ptrdiff_t st, ls;
  size_t n;
  bool ok;  // all addresses are multiples of sizeof(T0)
  static constexpr ptrdiff_t el = ptrdiff_t(E * sizeof(T0));
  bool consecutive() const { return ok && (st == el); }
  T0 *address(size_t l) const { return bytes_after<T0>(p, ptrdiff_t(l) * ls); }
  // complex<float> at multiples of 8 bytes, which is the rule: each number can be moved as one
  // element of 64 bits
  bool in_one_piece() const
    {
    return ok && (E == 2) && (el == 8) &&
        all_multiples_of(8, {st, ls, ptrdiff_t(reinterpret_cast<uintptr_t>(p) % 8)});
    }
  // cnt lines from l on <-> consecutive elements, line by line d numbers apart
  void gather(T0 *buf, size_t d, size_t l, size_t cnt) const
    {
    if (in_one_piece())
      {
      gather_lines<1>(bytes_after<double>(buf, 0), d / 2,
          bytes_after<const double>(p, ptrdiff_t(l) * ls), st, ls, n, cnt);
      return;
      }
    if (ok)
      {
      gather_lines<E>(buf, d, address(l), st, ls, n, cnt);
      return;
      }
    for (size_t q = 0; q < cnt; ++q)
      for (size_t k = 0; k < n; ++k)
        std::memcpy(static_cast<void *>(buf + q * d + E * k),
            bytes_after<char>(p, ptrdiff_t(l + q) * ls + ptrdiff_t(k) * st), size_t(el));
    }
  void scatter(const T0 *buf, size_t d, size_t l, size_t cnt) const
    {
    if (in_one_piece())
      {
      scatter_lines<1>(bytes_after<double>(p, ptrdiff_t(l) * ls), st, ls,
          bytes_after<const double>(buf, 0), d / 2, n, cnt);
      return;
      }
    if (ok)
      {
      scatter_lines<E>(address(l), st, ls, buf, d, n, cnt);
      return;
      }
    for (size_t q = 0; q < cnt; ++q)
      for (size_t k = 0; k < n; ++k)
        std::memcpy(bytes_after<char>(p, ptrdiff_t(l + q) * ls + ptrdiff_t(k) * st),
            static_cast<const void *>(buf + q * d + E * k), size_t(el));
    }
  };

// ---- multi-dimensional arrays ----

// The lines of an array pair along one axis, as groups of lines at a constant distance from each
// other. How a group is transformed should not depend on the number of threads, or the last bits of
// the result would: the groups are the same for all threads, and a thread that has only a part of
// one knows how large the whole is.
class line_groups
  {
  private:
  struct dim
    {
    size_t n;
    ptrdiff_t i, o;
    size_t pos;
    };
  std::vector<dim> dims;  // the other axes, the one with the smallest strides last
  size_t rem;
  bool parts;  // this thread's lines are less than a vector: groups of its own

  static size_t mag(ptrdiff_t s) { return size_t(s < 0 ? -s : s); }
  static bool smaller(const dim &a, const dim &b)
    {
    return (mag(a.o) != mag(b.o)) ? mag(a.o) < mag(b.o) : mag(a.i) < mag(b.i);
    }

  public:
  ptrdiff_t li, lo;   // distance between the lines of a group (bytes)
  ptrdiff_t oi, oo;   // current group: offset of its first line
  size_t cnt, whole;  // the number of its lines, and of those of the whole group

  template<typename Ain, typename Aout>
  line_groups(const Ain &in, const Aout &out, size_t axis)
      : rem(1), parts(false), oi(0), oo(0), cnt(0), whole(0)
    {
    dims.reserve(in.ndim());
    for (size_t a = 0; a < in.ndim(); ++a)
      if ((a != axis) && (in.shape(a) > 1))
        {
        dims.push_back({in.shape(a), in.stride(a), out.stride(a), 0});
        rem *= in.shape(a);
        }
    for (size_t k = 1; k < dims.size(); ++k)
      for (size_t j = k; (j > 0) && smaller(dims[j - 1], dims[j]); --j)
        std::swap(dims[j - 1], dims[j]);
    for (size_t k = dims.size(); k-- > 1;)  // merge axes that continue each other
      if ((dims[k - 1].i == ptrdiff_t(dims[k].n) * dims[k].i) &&
          (dims[k - 1].o == ptrdiff_t(dims[k].n) * dims[k].o))
        {
        dims[k - 1] = {dims[k - 1].n * dims[k].n, dims[k].i, dims[k].o, 0};
        dims.erase(dims.begin() + ptrdiff_t(k));
        }
    if (dims.empty()) dims.push_back({1, 0, 0, 0});
    li = dims.back().i;
    lo = dims.back().o;
    }
  size_t inner() const { return dims.back().n; }  // the lines that groups are cut from
  // take this thread's share, in units of so many lines of a group (or what is left at the end);
  // false: there are not enough for all
  bool share(size_t unit)
    {
    const size_t nshares = threading::num_threads(), me = threading::thread_id();
    if (nshares < 2) return true;
    const size_t per = (inner() + unit - 1) / unit, units = rem / inner() * per,
                 a = units * me / nshares, b = units * (me + 1) / nshares;
    if ((units < nshares) && (unit > 1)) return false;
    size_t first = a / per * inner() + a % per * unit;
    rem = b / per * inner() + b % per * unit - first;
    for (size_t k = dims.size(); k-- > 0;)
      {
      dim &d(dims[k]);
      d.pos = first % d.n;
      first /= d.n;
      oi += ptrdiff_t(d.pos) * d.i;
      oo += ptrdiff_t(d.pos) * d.o;
      }
    return true;
    }
  size_t per_thread() const
    {
    return (rem + threading::num_threads() - 1) / threading::num_threads();
    }  // before share()
  void share_lines()
    {
    parts = true;
    share(1);
    }
  // the next group of at most limit lines
  bool next(size_t limit)
    {
    dim *d = &dims.back();
    d->pos += cnt;
    oi += ptrdiff_t(cnt) * li;
    oo += ptrdiff_t(cnt) * lo;
    rem -= cnt;
    if (rem == 0) return false;
    for (; d->pos == d->n; --d)
      {
      oi += d[-1].i - ptrdiff_t(d->pos) * d->i;
      oo += d[-1].o - ptrdiff_t(d->pos) * d->o;
      d->pos = 0;
      ++d[-1].pos;
      }
    const size_t q = dims.back().pos, p = q % limit;
    whole = std::min(limit, inner() - (q - p));
    cnt = std::min(rem, parts ? std::min(limit, inner() - q) : whole - p);
    if (parts) whole = inner();
    return true;
    }
  };

// The number of lines in a group, if their transform needs `rows` rows of complex numbers in
// scratch memory. adjacent: the lines lie side by side, as columns do. Then a group fills whole
// cache lines and so much of a row that a page or a cache line is visited only once. Otherwise: 0
// if there is not enough room for one vector of lines.
template<typename T0>
size_t group_size(size_t rows, bool adjacent)
  {
  const size_t v = lanes_per_register<T0>(), number_bytes = 2 * sizeof(T0);
  const size_t widest = adjacent && (rows > tuning::max_rows_of_narrow_group())
      ? POCKETFFT_RVV_GROUP_BYTES
      : tuning::narrow_bytes();
  const size_t room = adjacent
      ? std::max(tuning::cache_line_bytes(), tuning::max_group_bytes_columns() / rows)
      : tuning::max_group_bytes_lines() / rows;
  const size_t lines = std::min(widest, room) / number_bytes / v * v;
  if (lines > 0) return lines;
  return adjacent || (room >= v * number_bytes) ? v : 0;
  }

// f(a, b) for the lines from first to end: from a to b, both consecutive. Lines that are not go
// through buffers, so many at a time that neighbours share the cache lines they come from or go to.
template<typename T0>
struct line_buffers
  {
  arr<T0> in, out;
  };
template<typename T0, size_t E, size_t F, typename Func>
void one_by_one(const array_lines<T0, E> &x, const array_lines<T0, F> &y, size_t first, size_t end,
    line_buffers<T0> &buf, const Func &f)
  {
  const bool cx = x.consecutive(), cy = y.consecutive();
  const size_t dx = scratch_distance<T0>(E * x.n), dy = scratch_distance<T0>(F * y.n);
  const size_t many = (x.ls == x.el) || (y.ls == y.el)
      ? tuning::cache_line_bytes() / sizeof(T0) / std::min(E, F)
      : 1;
  if (!cx && buf.in.size() == 0) buf.in.resize(many * dx);
  if (!cy && buf.out.size() == 0) buf.out.resize(many * dy);
  for (size_t l = first, cnt; l < end; l += cnt)
    {
    cnt = std::min(many, end - l);
    if (!cx) x.gather(buf.in.data(), dx, l, cnt);
    for (size_t q = 0; q < cnt; ++q)
      f(cx ? x.address(l + q) : buf.in.data() + q * dx,
          cy ? y.address(l + q) : buf.out.data() + q * dy);
    if (!cy) y.scatter(buf.out.data(), dy, l, cnt);
    }
  }
// An array pair and the groups of its lines along one axis, at most `most` lines each.
template<typename T0, size_t E, size_t F>
class line_pair
  {
  private:
  char *pi, *po;
  ptrdiff_t si, so;
  size_t n, m;
  line_groups g;
  bool side, alone, slow;  // slow: scalar code has a part in the transform of a single line
  size_t many;  // from how many lines one after the other on they are transposed; 0: never

  static ptrdiff_t rest(const void *p)
    {
    return ptrdiff_t(reinterpret_cast<uintptr_t>(p) % sizeof(T0));
    }
  // Lines side by side are ready for passes in lock step, but have to fill more than half a vector.
  // Lines one after the other must be transposed on both sides, which pays from a certain number
  // on, and if they are long and not slow only with well filled vectors.
  bool lock_step(size_t lines) const
    {
    const size_t v = lanes_per_register<T0>(), lanes = (lines + v - 1) / v * v;
    return !alone &&
        (side ? 2 * lines > v
              : (many != 0) && (lines >= many) &&
                    (slow || (std::max(n, m) <= 8 * v) || (4 * lines > 3 * lanes)));
    }

  public:
  const size_t most;
  // rows: of complex numbers in scratch memory; many_: see above, but at least a vector
  template<typename Ain, typename Aout>
  line_pair(const Ain &in, Aout &out, size_t axis, size_t rows, size_t many_, bool slow_ = false)
      : pi(reinterpret_cast<char *>(in.address())),
        po(reinterpret_cast<char *>(out.address())),
        si(in.stride(axis)),
        so(out.stride(axis)),
        n(in.shape(axis)),
        m(out.shape(axis)),
        g(in, out, axis),
        side((g.li == ptrdiff_t(E * sizeof(T0))) && (g.lo == ptrdiff_t(F * sizeof(T0)))),
        alone(false),
        slow(slow_),
        many(0),
        most(std::max<size_t>(tuning::cache_line_bytes() / sizeof(T0) / std::min(E, F),
            group_size<T0>(rows, side)))  // neighbours share cache lines, see one_by_one
    {
    if ((many_ != 0) && (group_size<T0>(rows, side) >= lanes_per_register<T0>()))
      many = std::max(many_, lanes_per_register<T0>());
    // With fewer vectors of lines than threads all of them get lines: more than half a vector is
    // transformed in lock step, others by themselves.
    if (!g.share(lock_step(std::min(most, g.inner())) ? lanes_per_register<T0>() : 1))
      {
      if (side && (2 * g.per_thread() > lanes_per_register<T0>()))
        g.share_lines();
      else
        {
        alone = true;
        g.share(1);
        }
      }
    }
  bool next() { return g.next(most); }
  size_t cnt() const { return g.cnt; }
  bool adjacent() const { return side; }
  array_lines<T0, E> in() const
    {
    return {pi + g.oi, si, g.li, n, all_multiples_of(sizeof(T0), {si, g.li, rest(pi + g.oi)})};
    }
  array_lines<T0, F> out() const
    {
    return {po + g.oo, so, g.lo, m, all_multiples_of(sizeof(T0), {so, g.lo, rest(po + g.oo)})};
    }
  bool together(size_t min_lines = 1) const
    {
    return (g.whole >= min_lines) && lock_step(g.whole) && in().ok && out().ok;
    }
  // the same for all groups, before the first next()
  template<typename Ain, typename Aout>
  bool all_together(const Ain &x, const Aout &y) const
    {
    bool ok = all_multiples_of(sizeof(T0), {rest(pi), rest(po)});
    for (size_t k = 0; k < x.ndim(); ++k)
      ok = ok && all_multiples_of(sizeof(T0), {x.stride(k), y.stride(k)});
    return ok && lock_step(std::min(most, g.inner()));
    }
  };
