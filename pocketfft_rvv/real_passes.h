// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the pass between a line of real numbers of odd length and the blocks of
// complex numbers, with its butterflies. real_odd.h explains the algorithm.
//
// ip = 2h+1 is the radix, and the line has ip*m elements. The butterflies i = 0 ... m-1 of the pass
// have the elements i + m*j of the line as legs j, on one side, and element i of all blocks on the
// other.

// ---- butterflies ----

// Both directions have the same butterflies. Their input is a number a and two numbers p_j, q_j for
// each pair j, ip-j of the other legs, 1 <= j <= h. Their output is the sum of a and all p_j, and
// for each pair k, ip-k of the other outputs, 1 <= k <= h, the two numbers
//   u_k = a + sum_j cos(2 pi j*k/ip) p_j,    v_k = sum_j sin(2 pi j*k/ip) q_j.
// The object io reads and writes them. It knows what they are, see real_pass_io.

struct real_radix3
  {
  static constexpr size_t ip = 3;
  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    constexpr T s1 = constants<T>::sin1_3();
    const size_t vl = io.vl;
    const vec a = io.read_first();
    vec p, q;
    io.read_pair(1, p, q);
    io.write_first(R::add(a, p, vl));
    io.write_pair(1, R::fms(a, p, T(0.5), vl), R::mul(q, s1, vl));
    }
  };

struct real_radix5
  {
  static constexpr size_t ip = 5;
  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    constexpr T c1 = constants<T>::cos1_5(), s1 = constants<T>::sin1_5();
    constexpr T c2 = constants<T>::cos2_5(), s2 = constants<T>::sin2_5();
    const size_t vl = io.vl;
    const vec a = io.read_first();
    vec p1, q1, p2, q2;
    io.read_pair(1, p1, q1);
    io.read_pair(2, p2, q2);
    io.write_first(R::add(R::add(a, p1, vl), p2, vl));
    io.write_pair(
        1, R::fma(R::fma(a, p1, c1, vl), p2, c2, vl), R::fma(R::mul(q1, s1, vl), q2, s2, vl));
    io.write_pair(
        2, R::fma(R::fma(a, p1, c2, vl), p2, c1, vl), R::fms(R::mul(q1, s2, vl), q2, s1, vl));
    }
  };

struct real_radix7
  {
  static constexpr size_t ip = 7;
  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    constexpr T c1 = constants<T>::cos1_7(), s1 = constants<T>::sin1_7();
    constexpr T c2 = constants<T>::cos2_7(), s2 = constants<T>::sin2_7();
    constexpr T c3 = constants<T>::cos3_7(), s3 = constants<T>::sin3_7();
    const size_t vl = io.vl;
    const vec a = io.read_first();
    vec p1, q1, p2, q2, p3, q3;
    io.read_pair(1, p1, q1);
    io.read_pair(2, p2, q2);
    io.read_pair(3, p3, q3);
    io.write_first(R::add(R::add(a, p1, vl), R::add(p2, p3, vl), vl));
    io.write_pair(1, R::fma(R::fma(R::fma(a, p1, c1, vl), p2, c2, vl), p3, c3, vl),
        R::fma(R::fma(R::mul(q1, s1, vl), q2, s2, vl), q3, s3, vl));
    io.write_pair(2, R::fma(R::fma(R::fma(a, p1, c2, vl), p2, c3, vl), p3, c1, vl),
        R::fms(R::fms(R::mul(q1, s2, vl), q2, s3, vl), q3, s1, vl));
    io.write_pair(3, R::fma(R::fma(R::fma(a, p1, c3, vl), p2, c1, vl), p3, c2, vl),
        R::fma(R::fms(R::mul(q1, s3, vl), q2, s1, vl), q3, s2, vl));
    }
  };

// Any odd radix
template<typename T0>
struct real_radix_any
  {
  size_t ip;
  const T0 *roots;  // cos and sin of 2 pi j/ip in roots[2*j] and roots[2*j+1] for 0 <= j < ip
  T0 *pairs;        // scratch memory for ip-1 vectors: p_1, q_1, p_2, q_2, ...

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using vec = typename R::vec;
    const size_t vl = io.vl, h = ip / 2;
    const vec a = io.read_first();
    io.write_first(add_and_store_pairs(io, a));
    // Two pairs of outputs in each sweep over the p_j and q_j. If h is odd, the last sweep
    // calculates the same pair twice.
    for (size_t k1 = 1; k1 <= h; k1 += 2)
      {
      const size_t k2 = k1 < h ? k1 + 1 : k1;
      size_t jk1 = k1, jk2 = k2;  // j*k1 and j*k2 modulo ip
      vec p = R::load(pairs, vl), q = R::load(pairs + vl, vl);
      vec u1 = R::fma(a, p, roots[2 * jk1], vl), v1 = R::mul(q, roots[2 * jk1 + 1], vl);
      vec u2 = R::fma(a, p, roots[2 * jk2], vl), v2 = R::mul(q, roots[2 * jk2 + 1], vl);
      for (size_t j = 2; j <= h; ++j)
        {
        jk1 += k1;
        if (jk1 >= ip) jk1 -= ip;
        jk2 += k2;
        if (jk2 >= ip) jk2 -= ip;
        p = R::load(pairs + (2 * j - 2) * vl, vl);
        q = R::load(pairs + (2 * j - 1) * vl, vl);
        u1 = R::fma(u1, p, roots[2 * jk1], vl);
        v1 = R::fma(v1, q, roots[2 * jk1 + 1], vl);
        u2 = R::fma(u2, p, roots[2 * jk2], vl);
        v2 = R::fma(v2, q, roots[2 * jk2 + 1], vl);
        }
      io.write_pair(k1, u1, v1);
      if (k2 != k1) io.write_pair(k2, u2, v2);
      }
    }

  private:
  // Reads all p_j and q_j and stores them in `pairs`. Returns the sum of a and the p_j.
  template<typename IO, typename vec>
  POCKETFFT_RVV_INLINE vec add_and_store_pairs(const IO &io, vec a) const
    {
    using R = typename IO::R;
    const size_t vl = io.vl, h = ip / 2;
    vec sum = a;
    for (size_t j = 1; j <= h;)
      {
      vec partial_sum = R::set(T0(0), vl);
      for (const size_t last = min_size(j + pairs_per_partial_sum() - 1, h); j <= last; ++j)
        {
        vec p, q;
        io.read_pair(j, p, q);
        R::store(pairs + (2 * j - 2) * vl, p, vl);
        R::store(pairs + (2 * j - 1) * vl, q, vl);
        partial_sum = R::add(partial_sum, p, vl);
        }
      sum = R::add(sum, partial_sum, vl);
      }
    return sum;
    }
  };

// ---- where the butterflies read and write ----

// On one side of the pass are the legs of real numbers, on the other one the blocks of complex
// numbers. Both have a class for one line, which has its lanes along i, and one for lines in lock
// step, with a line in each lane. get() and put() are for vl lanes from the one that the object
// points to; from_lane(l) leaves out the lanes before l, and after() goes to another row. Number is
// T0, or const T0 for the input.

// Leg j of one line begins m*j numbers after leg 0.
template<typename R, typename Number>
struct legs_of_line
  {
  using vec = typename R::vec;
  Number *x;
  size_t m;

  POCKETFFT_RVV_INLINE vec get(size_t j, size_t vl) const { return R::load(x + m * j, vl); }
  POCKETFFT_RVV_INLINE void put(size_t j, vec a, size_t vl) const { R::store(x + m * j, a, vl); }
  };

// Leg j of several lines is a row of real numbers. Strides are in bytes.
template<typename R, typename Number>
struct legs_of_rows
  {
  using vec = typename R::vec;
  Number *x;
  ptrdiff_t leg_stride, line_stride;

  POCKETFFT_RVV_INLINE legs_of_rows after(ptrdiff_t bytes) const
    {
    return {bytes_after_v<typename R::T>(x, bytes), leg_stride, line_stride};
    }
  POCKETFFT_RVV_INLINE legs_of_rows from_lane(size_t l) const
    {
    return after(ptrdiff_t(l) * line_stride);
    }
  POCKETFFT_RVV_INLINE vec get(size_t j, size_t vl) const
    {
    return load_lanes<R>(after(ptrdiff_t(j) * leg_stride).x, 0, line_stride, vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t j, vec a, size_t vl) const
    {
    store_lanes<R>(after(ptrdiff_t(j) * leg_stride).x, 0, line_stride, a, vl);
    }
  };

// The blocks of one line are in split format, element i of block b at b + (h+1)*i.
template<typename R, typename Number>
struct blocks_of_line
  {
  using vec = typename R::vec;
  Number *re, *im;
  ptrdiff_t stride;  // (h+1) numbers, in bytes

  POCKETFFT_RVV_INLINE void get(size_t b, vec &a_re, vec &a_im, size_t vl) const
    {
    a_re = R::load_strided(re + b, stride, vl);
    a_im = R::load_strided(im + b, stride, vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t b, vec a_re, vec a_im, size_t vl) const
    {
    R::store_strided(re + b, stride, a_re, vl);
    R::store_strided(im + b, stride, a_im, vl);
    }
  };

// Element i of a block of several lines is a packed row.
template<typename R, typename Number>
struct blocks_of_rows
  {
  using vec = typename R::vec;
  Number *z;
  size_t block_size;  // in numbers

  POCKETFFT_RVV_INLINE blocks_of_rows after(size_t numbers) const
    {
    return {z + numbers, block_size};
    }
  POCKETFFT_RVV_INLINE blocks_of_rows from_lane(size_t l) const { return after(2 * l); }
  POCKETFFT_RVV_INLINE void get(size_t b, vec &a_re, vec &a_im, size_t vl) const
    {
    load_packed<R>(z + b * block_size, 0, a_re, a_im, vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t b, vec a_re, vec a_im, size_t vl) const
    {
    store_packed<R>(z + b * block_size, 0, a_re, a_im, vl);
    }
  };

// The twiddle factor for element i of block b > 0 is (cos, sin) of 2 pi (h+b)*i/n; block 0 has
// none. The lanes of one line have factors of their own, lines in lock step have the same one.
template<typename R>
struct twiddles_of_line
  {
  using T = typename R::T;
  using vec = typename R::vec;
  static constexpr bool all_one = false;
  const T *w;  // in a chunk of the twiddle_table, the cosine of block 1 for lane 0

  POCKETFFT_RVV_INLINE vec cos(size_t b, size_t vl) const
    {
    return R::load(w + ptrdiff_t(2 * b - 2) * twiddle_chunk<T>(), vl);
    }
  POCKETFFT_RVV_INLINE vec sin(size_t b, size_t vl) const
    {
    return R::load(w + ptrdiff_t(2 * b - 1) * twiddle_chunk<T>(), vl);
    }
  };
template<typename R, bool one>
struct twiddles_of_row
  {
  using T = typename R::T;
  static constexpr bool all_one = one;  // for i = 0
  twiddle_shared<T> w;

  POCKETFFT_RVV_INLINE T cos(size_t b, size_t) const { return w.cos(ptrdiff_t(b)); }
  POCKETFFT_RVV_INLINE T sin(size_t b, size_t) const { return w.sin(ptrdiff_t(b)); }
  };

// What the butterflies read and write:
//   forward    a, p_j and q_j are leg 0, the sum and the difference of the legs j and ip-j;
//              the residues k and ip-k get u_k - i v_k and u_k + i v_k, and the latter is stored
//   backward   a is the real number of residue 0, p_j + i q_j the complex one of residue ip-j;
//              the legs k and ip-k get u_k + v_k and u_k - v_k
template<typename Ops, bool forward, typename Legs, typename Blocks, typename Twiddles>
struct real_pass_io;

template<typename Ops, typename Legs, typename Blocks, typename Twiddles>
struct real_pass_io<Ops, true, Legs, Blocks, Twiddles>
  {
  using R = Ops;
  using vec = typename R::vec;
  size_t vl, h;
  Legs legs;
  Blocks blocks;
  Twiddles twiddles;

  POCKETFFT_RVV_INLINE vec read_first() const { return legs.get(0, vl); }
  POCKETFFT_RVV_INLINE void read_pair(size_t j, vec &p, vec &q) const
    {
    const vec a = legs.get(j, vl), b = legs.get(2 * h + 1 - j, vl);
    p = R::add(a, b, vl);
    q = R::sub(a, b, vl);
    }
  POCKETFFT_RVV_INLINE void write_first(vec sum) const
    {
    blocks.put(0, sum, R::set(typename R::T(0), vl), vl);
    }
  POCKETFFT_RVV_INLINE void write_pair(size_t k, vec u, vec v) const
    {
    const size_t b = h + 1 - k;  // the block of residue ip-k
    if (!Twiddles::all_one)
      multiply_conj<R>(u, v, twiddles.cos(b, vl), twiddles.sin(b, vl), u, v, vl);
    blocks.put(b, u, v, vl);
    }
  };

template<typename Ops, typename Legs, typename Blocks, typename Twiddles>
struct real_pass_io<Ops, false, Legs, Blocks, Twiddles>
  {
  using R = Ops;
  using vec = typename R::vec;
  size_t vl, h;
  Legs legs;
  Blocks blocks;
  Twiddles twiddles;

  POCKETFFT_RVV_INLINE vec read_first() const
    {
    vec re, zero;
    blocks.get(0, re, zero, vl);
    return re;
    }
  POCKETFFT_RVV_INLINE void read_pair(size_t j, vec &p, vec &q) const
    {
    const size_t b = h + 1 - j;  // the block of residue ip-j
    blocks.get(b, p, q, vl);
    if (!Twiddles::all_one) multiply<R>(p, q, twiddles.cos(b, vl), twiddles.sin(b, vl), p, q, vl);
    }
  POCKETFFT_RVV_INLINE void write_first(vec sum) const { legs.put(0, sum, vl); }
  POCKETFFT_RVV_INLINE void write_pair(size_t k, vec u, vec v) const
    {
    legs.put(k, R::add(u, v, vl), vl);
    legs.put(2 * h + 1 - k, R::sub(u, v, vl), vl);
    }
  };

// ---- the pass ----

// These are classes with one function, so that real_odd_plan::run_pass() can choose the butterfly
// for all of them. X and Z are T0, or const T0 for the input. Butterflies are passed by value: with
// a reference, compilers read their members again after every store.

// One line, forward from the numbers x to the blocks, backward from the blocks to x
template<bool forward>
struct real_line_pass
  {
  template<typename Butterfly, typename T0, typename X, typename Z>
  static POCKETFFT_RVV_TARGET void run(
      const Butterfly butterfly, size_t m, const twiddle_table<T0> twiddles, X *x, Z *re, Z *im)
    {
    if (chunk_fits_one_register<T0>(m))
      run_with<vector_ops<T0, 1>>(butterfly, m, twiddles, x, re, im);
    else
      run_with<vector_ops<T0, 2>>(butterfly, m, twiddles, x, re, im);
    }

  private:
  template<typename R, typename Butterfly, typename T0, typename X, typename Z>
  static POCKETFFT_RVV_INLINE void run_with(
      const Butterfly butterfly, size_t m, const twiddle_table<T0> &twiddles, X *x, Z *re, Z *im)
    {
    using IO =
        real_pass_io<R, forward, legs_of_line<R, X>, blocks_of_line<R, Z>, twiddles_of_line<R>>;
    const size_t h = butterfly.ip / 2, chunk = size_t(twiddle_chunk<T0>());
    const ptrdiff_t stride = ptrdiff_t((h + 1) * sizeof(T0));
    for (size_t begin = 0; begin < m; begin += chunk)
      {
      const T0 *const w = twiddles.chunk(begin);
      for (size_t i = begin, vl, end = min_size(begin + chunk, m); i < end; i += vl)
        {
        vl = R::setvl(end - i);
        butterfly.run(
            IO{vl, h, {x + i, m}, {re + (h + 1) * i, im + (h + 1) * i, stride}, {w + (i - begin)}});
        }
      }
    }
  };

// Butterflies for several lines in lock step
template<bool forward, typename R, typename Butterfly, typename X, typename Z, typename Twiddles>
POCKETFFT_RVV_INLINE void real_lanes(const Butterfly butterfly, size_t lanes,
    const legs_of_rows<R, X> &legs, const blocks_of_rows<R, Z> &blocks, const Twiddles &twiddles)
  {
  using IO = real_pass_io<R, forward, legs_of_rows<R, X>, blocks_of_rows<R, Z>, Twiddles>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    butterfly.run(IO{vl, butterfly.ip / 2, legs.from_lane(l), blocks.from_lane(l), twiddles});
    }
  }

// Several lines, from the numbers x to the blocks at z. Strides are in bytes, from one element of a
// line to the next and from line to line. Element i of a block goes to its packed row i.
struct real_rows_forward
  {
  template<typename Butterfly, typename T0>
  static POCKETFFT_RVV_TARGET void run(const Butterfly butterfly, size_t m,
      const twiddle_table<T0> twiddles, size_t lanes, const T0 *x, ptrdiff_t stride,
      ptrdiff_t line_stride, T0 *z)
    {
    using R = vector_ops<T0, 1>;
    const legs_of_rows<R, const T0> legs{x, ptrdiff_t(m) * stride, line_stride};
    const blocks_of_rows<R, T0> blocks{z, 2 * m * lanes};
    real_lanes<true>(butterfly, lanes, legs, blocks, twiddles_of_row<R, true>{twiddles.at(0)});
    for (size_t i = 1; i < m; ++i)
      real_lanes<true>(butterfly, lanes, legs.after(ptrdiff_t(i) * stride),
          blocks.after(2 * i * lanes), twiddles_of_row<R, false>{twiddles.at(i)});
    }
  };

// Several lines, from the blocks at z to the numbers x. Element i of a block is in the packed row
// where the complex transform of the block has left it.
struct real_rows_backward
  {
  template<typename Butterfly, typename T0>
  static POCKETFFT_RVV_TARGET void run(const Butterfly butterfly, size_t m,
      const twiddle_table<T0> twiddles, size_t lanes, T0 *x, ptrdiff_t stride,
      ptrdiff_t line_stride, const T0 *z, const complex_plan<T0> *transform)
    {
    using R = vector_ops<T0, 1>;
    const legs_of_rows<R, T0> legs{x, ptrdiff_t(m) * stride, line_stride};
    const blocks_of_rows<R, const T0> blocks{z, 2 * m * lanes};
    typename complex_plan<T0>::row_index index(*transform, 0);
    real_lanes<false>(butterfly, lanes, legs, blocks, twiddles_of_row<R, true>{twiddles.at(0)});
    for (size_t i = 1; i < m; ++i)
      {
      index.up();
      real_lanes<false>(butterfly, lanes, legs.after(ptrdiff_t(i) * stride),
          blocks.after(2 * index.row() * lanes), twiddles_of_row<R, false>{twiddles.at(i)});
      }
    }
  };
