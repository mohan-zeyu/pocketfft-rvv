// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: real transforms of odd length, by one pass over real numbers and complex
// transforms of what it leaves.
//
// A pass over real numbers costs half as much as one over complex numbers, so it gets the most
// expensive radix: the length is n = ip*m, and ip = 2h+1 is its largest prime factor. With
// w = exp(-2 pi i/n), the spectrum X of a line x is
//   X[r + ip*k] = sum_i w^(ip*i*k) y_r[i],   where   y_r[i] = w^(r*i) sum_j w^(m*r*j) x[i + m*j]
// for the residues 0 <= r < ip and the legs 0 <= j < ip, with 0 <= i, k < m. The pass calculates
// all y_r, and each of them is then transformed by itself. Because x is real, the residues r and
// ip-r have conjugate results, and one of the two is enough. What is left are h+1 blocks: block 0
// has the residue 0 and block b the residue h+b, for 1 <= b <= h.
//
// The way back is the mirror image: complex transforms of the blocks, then the pass from them to x.

// ---- between the blocks of one line and its spectrum ----

// Complex numbers, the parts of element k at re + k*distance and im + k*distance
template<typename Number>
struct split_numbers
  {
  Number *re, *im;
  ptrdiff_t distance;
  };

// to[k] = from[k], the real parts times fct_re and the imaginary parts times fct_im
template<typename T0>
POCKETFFT_RVV_INLINE void copy_scaled(const split_numbers<const T0> &from,
    const split_numbers<T0> &to, size_t count, T0 fct_re, T0 fct_im)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t from_stride = from.distance * ptrdiff_t(sizeof(T0));
  const ptrdiff_t to_stride = to.distance * ptrdiff_t(sizeof(T0));
  for (size_t k = 0, vl; k < count; k += vl)
    {
    vl = R::setvl(count - k);
    const ptrdiff_t i = ptrdiff_t(k) * from.distance, o = ptrdiff_t(k) * to.distance;
    const auto re = R::load_strided(from.re + i, from_stride, vl);
    const auto im = R::load_strided(from.im + i, from_stride, vl);
    R::store_strided(to.re + o, to_stride, R::mul(re, fct_re, vl), vl);
    R::store_strided(to.im + o, to_stride, R::mul(im, fct_im, vl), vl);
    }
  }

// ---- the plan ----

template<typename T0>
class real_odd_plan
  {
  private:
  size_t n, ip, m, h;              // n = ip*m, ip = 2h+1
  size_t im_distance;              // from the real to the imaginary parts of the blocks of one line
  complex_plan<T0> transform;      // of a block, and for one line of all blocks at once
  arr<T0> twiddle_factors, roots;  // see twiddles() and run_pass()

  // The numbers in the table of roots, which only real_radix_any needs
  static size_t roots_size(size_t radix) { return radix > real_radix7::ip ? 2 * radix : 0; }

  twiddle_table<T0> twiddles() const { return {twiddle_factors.data(), h}; }

  // Runs one of the classes of real_passes.h with the butterfly of radix ip. vectors: scratch
  // memory for ip-1 of them; args: where the pass reads and writes
  template<typename Pass, typename... Args>
  void run_pass(T0 *vectors, Args... args) const
    {
    switch (ip)
      {
    case 3: Pass::run(real_radix3(), m, twiddles(), args...); break;
    case 5: Pass::run(real_radix5(), m, twiddles(), args...); break;
    case 7: Pass::run(real_radix7(), m, twiddles(), args...); break;
    default: Pass::run(real_radix_any<T0>{ip, roots.data(), vectors}, m, twiddles(), args...);
      }
    }

  // Transforms the blocks of one line, which are at the beginning of the scratch memory. The result
  // is at the returned address, in the same format.
  const T0 *transform_blocks(T0 *scratch, bool fwd) const
    {
    T0 *const buffers[2] = {scratch, scratch + 2 * im_distance};
    const int result = transform.transform_line({nullptr, scratch, scratch + im_distance}, 1,
        nullptr, T0(1), fwd, buffers, im_distance, scratch + 4 * im_distance);
    return buffers[result];
    }

  // Element i of a transformed block with residue r is element k = r + ip*i of the spectrum. Beyond
  // n/2 it is the conjugate of X[n-k]. That is so for the elements i >= m/2 of a block b > 0, and
  // for the elements i > m/2 of block 0, which are the conjugates of its others.

  // One line: the elements i, i+1, ... of block b; z points to the blocks.
  template<typename Number>
  POCKETFFT_RVV_INLINE split_numbers<Number> in_block(Number *z, size_t b, size_t i) const
    {
    Number *const re = z + b + (h + 1) * i;
    return {re, re + im_distance, ptrdiff_t(h + 1)};
    }
  // One line: X[k], X[k+step], ... of an interleaved spectrum with X[k] at spectrum + 2*k
  template<typename Number>
  static POCKETFFT_RVV_INLINE split_numbers<Number> in_spectrum(
      Number *spectrum, size_t k, ptrdiff_t step)
    {
    return {spectrum + 2 * k, spectrum + 2 * k + 1, 2 * step};
    }

  // One line: from the transformed blocks to the spectrum, except for X[0], which is real
  POCKETFFT_RVV_INLINE void spectrum_from_blocks(const T0 *z, T0 *spectrum, T0 fct, T0 fct_im) const
    {
    const size_t half = m / 2;
    const ptrdiff_t step = ptrdiff_t(ip);
    copy_scaled<T0>(in_block(z, 0, 1), in_spectrum(spectrum, ip, step), half, fct, fct_im);
    for (size_t b = 1; b <= h; ++b)
      {
      const size_t r = h + b;
      copy_scaled<T0>(in_block(z, b, 0), in_spectrum(spectrum, r, step), half, fct, fct_im);
      copy_scaled<T0>(in_block(z, b, half), in_spectrum(spectrum, n - r - ip * half, -step),
          m - half, fct, -fct_im);
      }
    }
  // The way back. A block b > 0 stands for two residues, r and ip-r, so it counts twice.
  POCKETFFT_RVV_INLINE void blocks_from_spectrum(const T0 *spectrum, T0 *z, T0 fct, T0 fct_im) const
    {
    const size_t half = m / 2;
    const ptrdiff_t step = ptrdiff_t(ip);
    copy_scaled<T0>(in_spectrum(spectrum, ip, step), in_block(z, 0, 1), half, fct, fct_im);
    copy_scaled<T0>(
        in_spectrum(spectrum, ip * half, -step), in_block(z, 0, m - half), half, fct, -fct_im);
    for (size_t b = 1; b <= h; ++b)
      {
      const size_t r = h + b;
      copy_scaled<T0>(in_spectrum(spectrum, r, step), in_block(z, b, 0), half, 2 * fct, 2 * fct_im);
      copy_scaled<T0>(in_spectrum(spectrum, n - r - ip * half, -step), in_block(z, b, half),
          m - half, 2 * fct, -2 * fct_im);
      }
    }

  // Several lines: calls f(i, k, conj_k) for the elements i of block b, one after the other.
  // Element i is X[k], or if conj_k, the conjugate of X[k].
  template<typename F>
  void each_element(size_t b, const F &f) const
    {
    const size_t r = b == 0 ? 0 : h + b, below_half = b == 0 ? m / 2 + 1 : m / 2;
    for (size_t i = 0; i < below_half; ++i)
      f(i, r + ip * i, false);
    for (size_t i = below_half; i < m; ++i)
      f(i, n - r - ip * i, true);
    }
  // The factor for the imaginary part of X[k], if fct is the one for the real part. X[0] is real.
  static T0 imaginary_factor(size_t k, bool conj, T0 fct)
    {
    return k == 0 ? T0(0) : (conj ? -fct : fct);
    }

  // The numbers in the packed rows of one block
  size_t block_size(size_t lanes) const { return 2 * m * lanes; }

  public:
  // length: odd; largest_factor: its largest prime factor, or 1 for length 1
  real_odd_plan(size_t length, size_t largest_factor)
      : n(length),
        ip(largest_factor),
        m(n / ip),
        h(ip / 2),
        im_distance(scratch_distance<T0>((h + 1) * m)),
        transform(m, h + 1),
        twiddle_factors(m > 1 ? twiddle_table<T0>::size(h, m) : 0),
        roots(roots_size(ip))
    {
    if (roots.size() > 0) roots_of_unity(roots.data(), ip, ip - 1);
    if (m > 1) pass_twiddles(twiddle_factors.data(), n, h + 1, ip, m);
    }

  // ---- one line; the length must not be a prime number ----

  // Two buffers for the blocks, and behind them what the complex transform needs or ip-1 vectors of
  // two registers
  size_t scratch_size() const
    {
    const size_t vectors = 2 * (ip - 1) * lanes_per_register<T0>();
    return 4 * im_distance + std::max(transform.line_scratch(), vectors);
    }

  // From real numbers to X[k] at spectrum + 2*k for 0 < k < n/2, X[0] to x0. conj: the conjugate
  // spectrum
  POCKETFFT_RVV_TARGET void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 fct, bool conj, T0 *scratch) const
    {
    run_pass<real_line_pass<true>>(scratch + 4 * im_distance, in, scratch, scratch + im_distance);
    const T0 *const z = transform_blocks(scratch, true);
    x0 = z[0] * fct;
    spectrum_from_blocks(z, spectrum, fct, conj ? -fct : fct);
    }

  // The unnormalized backward transform; the spectrum may overlap with out.
  POCKETFFT_RVV_TARGET void backward(
      const T0 *spectrum, T0 x0, T0 *out, T0 fct, bool conj, T0 *scratch) const
    {
    scratch[0] = x0 * fct;
    scratch[im_distance] = T0(0);
    blocks_from_spectrum(spectrum, scratch, fct, conj ? -fct : fct);
    const T0 *const z = transform_blocks(scratch, false);
    run_pass<real_line_pass<false>>(scratch + 4 * im_distance, out, z, z + im_distance);
    }

  // ---- lines in lock step, as in real_even_plan ----

  // The packed rows of all blocks, and behind them what the complex transform needs or ip-1 vectors
  // of one register
  size_t rows_scratch(size_t lanes) const
    {
    const size_t vectors = (ip - 1) * lanes_per_register<T0>();
    return (h + 1) * block_size(lanes) + std::max(transform.line_scratch(), vectors);
    }

  template<typename Spectrum>
  void forward_rows(const T0 *in, ptrdiff_t stride, ptrdiff_t line_stride, const Spectrum &spectrum,
      size_t lanes, T0 fct, bool conj, T0 *scratch) const
    {
    T0 *const more_scratch = scratch + (h + 1) * block_size(lanes);
    run_pass<real_rows_forward>(more_scratch, lanes, in, stride, line_stride, scratch);
    typename complex_plan<T0>::row_index index(transform, 0);  // begins anew with every block
    for (size_t b = 0; b <= h; ++b)
      {
      T0 *const z = scratch + b * block_size(lanes);
      transform.transform_rows_in_place(z, lanes, true, more_scratch);
      each_element(b,
          [&](size_t, size_t k, bool conj_k)
          {
            if ((b > 0) || !conj_k)  // block 0 has its elements beyond n/2 below n/2, too
              write_complex_row(spectrum(k), z + 2 * index.row() * lanes, lanes, fct,
                  imaginary_factor(k, conj_k != conj, fct));
            index.up();
          });
      }
    }

  template<typename Spectrum>
  void backward_rows(const Spectrum &spectrum, T0 *out, ptrdiff_t stride, ptrdiff_t line_stride,
      size_t lanes, T0 fct, bool conj, T0 *scratch) const
    {
    T0 *const more_scratch = scratch + (h + 1) * block_size(lanes);
    for (size_t b = 0; b <= h; ++b)
      {
      T0 *const z = scratch + b * block_size(lanes);
      const T0 fct_b = b == 0 ? fct : 2 * fct;  // see blocks_from_spectrum()
      each_element(b,
          [&](size_t i, size_t k, bool conj_k)
          {
            read_complex_row(spectrum(k), z + 2 * i * lanes, lanes, fct_b,
                imaginary_factor(k, conj_k != conj, fct_b));
          });
      transform.transform_rows_in_place(z, lanes, false, more_scratch);
      }
    run_pass<real_rows_backward>(
        more_scratch, lanes, out, stride, line_stride, scratch, &transform);
    }
  };
