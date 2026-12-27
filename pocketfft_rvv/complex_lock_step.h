// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: several complex lines by passes in lock step, one lane for each line.
//
// Decimation in frequency, in place and depth first. A pass with radix ip over n rows leaves ip
// blocks of n/ip rows, each of which is a transform of its own, and the passes after it finish one
// block after the other. So a block that fits a cache stays there until it is done.

// Where the last pass writes the rows of the result
template<typename T0>
struct rows_target
  {
  enum place
    {
    scratch,     // the scratch memory of the passes: packed rows in the order of row_index
    split,       // row k at re + k*row_distance and im + k*row_distance
    interleaved  // row k at re + k*row_distance, multiplied by fct
    };
  place where;
  T0 *re, *im;
  ptrdiff_t row_distance;  // in elements of T0
  T0 fct;

  static rows_target to_scratch() { return {scratch, nullptr, nullptr, 0, T0(1)}; }
  static rows_target to_split(T0 *re, T0 *im, ptrdiff_t row_distance)
    {
    return {split, re, im, row_distance, T0(1)};
    }
  static rows_target to_interleaved(T0 *out, ptrdiff_t row_distance, T0 fct)
    {
    return {interleaved, out, nullptr, row_distance, fct};
    }
  };

// The transform of `lanes` lines. The passes work on packed rows in scratch memory, which has room
// for complex_passes::rows_size(lanes) elements. The input is there, or the first pass reads it
// from elsewhere.
//
// The backward transform is the forward one with the real and imaginary parts exchanged on both
// sides. For an interleaved target it is the forward one with element k > 0 in row n-k instead: one
// instruction loads or stores both parts, so exchanging them would take a second version of the
// loops.
//
// Some functions are inlined by force: a call takes as long as a pass over a few short lines, and
// compilers cannot know that.
template<typename T0>
struct lock_step_transform
  {
  const complex_passes<T0> &passes;
  size_t lanes;
  bool fwd;
  rows_target<T0> target;
  T0 *butterfly_scratch;  // complex_passes::butterfly_scratch_size() elements

  // From the packed rows themselves, which are overwritten
  void from_scratch(T0 *packed) const { passes_from(0, packed, 0, 1); }

  // From rows elsewhere, row m at re + m*row_distance and im + m*row_distance. If there is only one
  // pass, the target must be the scratch memory.
  void from_split(const T0 *re, const T0 *im, ptrdiff_t row_distance, T0 *packed) const
    {
    if (swapped()) std::swap(re, im);
    const ptrdiff_t leg_distance = ptrdiff_t(passes[0].ido) * row_distance;
    first_pass(rows_split<const T0>{re, im, leg_distance, row_distance, 0}, packed);
    }

  // The same from interleaved numbers, row m at in + m*row_distance, for a forward transform or an
  // interleaved target
  void from_interleaved(const T0 *in, ptrdiff_t row_distance, T0 *packed) const
    {
    const ptrdiff_t leg_distance = ptrdiff_t(passes[0].ido) * row_distance;
    first_pass(rows_interleaved_in<T0>{in, leg_distance, row_distance, 0}, packed);
    }

  // The whole transform if there is only one pass: from interleaved numbers to interleaved numbers,
  // without packed rows in between
  inline __attribute__((always_inline)) void in_one_pass(const T0 *in, ptrdiff_t row_distance) const
    {
    const rows_interleaved_in<T0> source{in, row_distance, row_distance, 0};
    pass_to_interleaved(passes[0], 1, source, interleaved_rows(0, 0, 1));
    }

  // Which packed row has element k of the spectrum if the target is the scratch memory. For
  // k = d0 + ip0*(d1 + ip1*(d2 + ...)) it is row d0*ido0 + d1*ido1 + d2*ido2 + ..., with ip and ido
  // of the passes 0, 1, 2 and so on. An object stands for one k and can go to its neighbours.
  class row_index
    {
    private:
    const complex_pass<T0> *passes;
    size_t count, current;
    size_t digits[radices::max_count];

    public:
    row_index(const complex_passes<T0> &all, size_t k)
        : passes(&all[0]), count(all.size()), current(0)
      {
      for (size_t q = 0; q < count; ++q)
        {
        digits[q] = k % passes[q].ip;
        k /= passes[q].ip;
        current += digits[q] * passes[q].ido;
        }
      }

    size_t row() const { return current; }

    // to k+1, or from the last element to the first one
    void up()
      {
      for (size_t q = 0; q < count; ++q)
        {
        current += passes[q].ido;
        if (++digits[q] < passes[q].ip) return;
        current -= passes[q].ip * passes[q].ido;
        digits[q] = 0;
        }
      }

    // to k-1, or from the first element to the last one
    void down()
      {
      for (size_t q = 0; q < count; ++q)
        {
        if (digits[q] > 0)
          {
          --digits[q];
          current -= passes[q].ido;
          return;
          }
        digits[q] = passes[q].ip - 1;
        current += digits[q] * passes[q].ido;
        }
      }
    };

  private:
  // whether the packed rows have real and imaginary parts exchanged
  bool swapped() const { return !fwd && (target.where != rows_target<T0>::interleaved); }

  ptrdiff_t packed_row_distance() const { return ptrdiff_t(2 * lanes); }

  // One pass over `blocks` blocks of ido butterflies
  template<typename Source, typename Result>
  inline __attribute__((always_inline)) void run_pass(const complex_pass<T0> &pass, size_t blocks,
      size_t ido, const Source &source, const Result &result) const
    {
    POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(butterfly_scratch), rows_pass, blocks, ido,
        source, result, lanes, pass.twiddles);
    }

  // The first pass from elsewhere to the packed rows, and then the others
  template<typename Source>
  void first_pass(const Source &source, T0 *packed) const
    {
    const complex_pass<T0> &pass(passes[0]);
    const ptrdiff_t row = packed_row_distance(), leg = ptrdiff_t(pass.ido) * row;
    run_pass(pass, 1, pass.ido, source, rows_packed<T0>(packed, leg, row, 0, swapped()));
    if (passes.size() > 1) passes_from(1, packed, 0, 1);
    }

  // The passes from q on, over the blocks that one butterfly of pass q-1 has written. Block b
  // yields the elements first + b*step + i*blocks*step of the spectrum, i = 0, 1, 2, ...
  void passes_from(size_t q, T0 *packed, size_t first, size_t step) const
    {
    const complex_pass<T0> &pass(passes[q]);
    const size_t blocks = (q == 0) ? 1 : passes[q - 1].ip;
    if (q + 1 < passes.size())
      {
      const ptrdiff_t row = packed_row_distance(), leg = ptrdiff_t(pass.ido) * row;
      const bool swap = swapped();
      for (size_t b = 0; b < blocks; ++b, packed += ptrdiff_t(pass.ip) * leg)
        {
        run_pass(pass, 1, pass.ido, rows_packed<const T0>(packed, leg, row, 0, swap),
            rows_packed<T0>(packed, leg, row, 0, swap));
        passes_from(q + 1, packed, first + b * step, blocks * step);
        }
      }
    else
      last_pass(pass, blocks, packed, first, step);
    }

  // The last pass over these blocks, which have ip rows each
  inline __attribute__((always_inline)) void last_pass(
      const complex_pass<T0> &pass, size_t blocks, T0 *packed, size_t first, size_t step) const
    {
    const ptrdiff_t row = packed_row_distance(), block = ptrdiff_t(pass.ip) * row;
    const rows_packed<const T0> source(packed, row, row, block, swapped());
    const size_t leg_step = blocks * step;  // n/ip, from one output of a butterfly to the next
    if (target.where == rows_target<T0>::scratch)
      run_pass(pass, blocks, 1, source, rows_packed<T0>(packed, row, row, block, swapped()));
    else if (target.where == rows_target<T0>::split)
      {
      T0 *re = target.re + ptrdiff_t(first) * target.row_distance;
      T0 *im = target.im + ptrdiff_t(first) * target.row_distance;
      if (swapped()) std::swap(re, im);
      const rows_split<T0> result{re, im, ptrdiff_t(leg_step) * target.row_distance, 0,
          ptrdiff_t(step) * target.row_distance};
      run_pass(pass, blocks, 1, source, result);
      }
    else if (fwd || (first > 0))
      packed_to_interleaved(pass, blocks, source, interleaved_rows(first, step, leg_step));
    else
      {
      // Element 0 is the only one that stays in its row, so block 0 is done by itself.
      packed_to_interleaved(pass, 1, source, interleaved_rows(0, 0, leg_step));
      const rows_packed<const T0> others(packed + block, row, row, block, false);
      if (blocks > 1)
        packed_to_interleaved(pass, blocks - 1, others, interleaved_rows(step, step, leg_step));
      }
    }

  // The rows for interleaved results, if output j of the butterfly for block b is the element
  // first + b*step + j*leg_step of the spectrum. Element k > 0 goes to row k or, in the backward
  // transform, to row n-k.
  rows_interleaved_out<T0, true> interleaved_rows(size_t first, size_t step, size_t leg_step) const
    {
    const size_t first_row = fwd ? first : passes.length() - first;
    const ptrdiff_t next_element = fwd ? target.row_distance : -target.row_distance;
    T0 *const others = target.re + ptrdiff_t(first_row) * target.row_distance;
    T0 *const output0 = first == 0 ? target.re : others;
    return {output0, others, ptrdiff_t(leg_step) * next_element, 0, ptrdiff_t(step) * next_element,
        target.fct};
    }

  // The last pass to these rows; it multiplies only if the factor is not 1.
  template<typename Source>
  inline __attribute__((always_inline)) void pass_to_interleaved(const complex_pass<T0> &pass,
      size_t blocks, const Source &source, const rows_interleaved_out<T0, true> &result) const
    {
    if (result.fct != T0(1))
      run_pass(pass, blocks, 1, source, result);
    else
      run_pass(pass, blocks, 1, source,
          rows_interleaved_out<T0, false>{result.first, result.others, result.leg_distance,
              result.row_distance, result.block_distance, result.fct});
    }

  // The same from packed rows. This one is a call, because last_pass() needs it in three places.
  void packed_to_interleaved(const complex_pass<T0> &pass, size_t blocks,
      const rows_packed<const T0> &source, const rows_interleaved_out<T0, true> &result) const
    {
    pass_to_interleaved(pass, blocks, source, result);
    }
  };

#undef POCKETFFT_RVV_FOR_RADIX
