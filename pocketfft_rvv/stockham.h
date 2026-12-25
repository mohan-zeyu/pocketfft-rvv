// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: one complex line by passes in Stockham's order. They sort the result as
// they go, but do not work in place. The backward transform is the forward one with the real and
// imaginary parts exchanged on both sides.

// One line of complex numbers: interleaved or, if that is null, in separate arrays
template<typename T0>
struct line_source
  {
  const T0 *interleaved, *re, *im;
  };

// Scratch memory for one line. The line goes back and forth between two buffers of 2*im_distance
// elements, all of which may be overwritten. It has up to im_distance complex numbers: the real
// parts are at the beginning of a buffer, the imaginary parts im_distance elements further on.
// Behind the buffers is room for the butterflies, complex_passes::line_scratch() elements.
template<typename T0>
struct pass_buffers
  {
  T0 *scratch;
  size_t im_distance;

  static size_t size(size_t im_distance, size_t line_scratch)
    {
    return 4 * im_distance + line_scratch;
    }
  T0 *first() const { return scratch; }
  T0 *second() const { return scratch + 2 * im_distance; }
  T0 *for_butterflies() const { return scratch + 4 * im_distance; }

  // a buffer that does not contain the line
  T0 *free_buffer(const line_source<T0> &line) const
    {
    return (line.re == first()) || (line.im == first()) ? second() : first();
    }
  };

// All passes but the last one. Returns the line as that one needs it: in separate arrays, which are
// exchanged for the backward transform. Inlined by force, because a call takes as long as a pass
// over a short line, and compilers cannot know that.
template<typename T0>
inline __attribute__((always_inline)) line_source<T0> stockham_first_passes(
    const complex_passes<T0> &passes, line_source<T0> line, bool fwd, pass_buffers<T0> buffers)
  {
  using R = vector_ops<T0, 1>;
  T0 *const scratch = buffers.for_butterflies();
  if (!fwd) std::swap(line.re, line.im);
  for (size_t q = 0; q + 1 < passes.size(); ++q)
    {
    const complex_pass<T0> &pass(passes[q]);
    const ptrdiff_t leg_distance = ptrdiff_t(pass.ido);  // in the first pass, where l1 is 1
    T0 *const re = buffers.free_buffer(line), *const im = re + buffers.im_distance;
    if (line.interleaved != nullptr)
      {
      if (fwd)
        POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_first, pass.ido,
            (in_interleaved<R, false>{line.interleaved, 2 * leg_distance}), re, im, pass.twiddles);
      else
        POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_first, pass.ido,
            (in_interleaved<R, true>{line.interleaved, 2 * leg_distance}), re, im, pass.twiddles);
      }
    else if (pass.l1 == 1)
      POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_first, pass.ido,
          (in_split<R>{line.re, line.im, leg_distance}), re, im, pass.twiddles);
    else if (pass.strided)
      POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_middle_strided, pass.ido,
          pass.l1, line.re, line.im, re, im, pass.twiddles);
    else
      POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_middle, pass.ido, pass.l1,
          line.re, line.im, re, im, pass.twiddles);
    line = {nullptr, re, im};
    }
  if (line.interleaved == nullptr) return line;
  // The only pass is the last one, which does not read interleaved numbers.
  T0 *const re = buffers.first(), *const im = re + buffers.im_distance;
  gather_split(re, im, line.interleaved, ptrdiff_t(2 * sizeof(T0)), passes.length());
  return fwd ? line_source<T0>{nullptr, re, im} : line_source<T0>{nullptr, im, re};
  }

// The transform of the line to interleaved numbers, multiplied by fct. They may overwrite the line.
// Only forward transforms have a version without the multiplication, because backward ones are
// usually normalized.
template<typename T0>
void stockham_to_interleaved(const complex_passes<T0> &passes, line_source<T0> line, T0 *out,
    T0 fct, bool fwd, pass_buffers<T0> buffers)
  {
  line = stockham_first_passes(passes, line, fwd, buffers);
  const complex_pass<T0> &pass(passes.last());
  T0 *const scratch = buffers.for_butterflies();
  if (!fwd)
    POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), (pass_last<true, true>), pass.l1,
        line.re, line.im, out, fct);
  else if (fct != T0(1))
    POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), (pass_last<false, true>), pass.l1,
        line.re, line.im, out, fct);
  else
    POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), (pass_last<false, false>), pass.l1,
        line.re, line.im, out, fct);
  }

// The transform of the line to one of the buffers, whose address it returns. The line may be in the
// other one.
template<typename T0>
T0 *stockham_to_buffer(
    const complex_passes<T0> &passes, line_source<T0> line, bool fwd, pass_buffers<T0> buffers)
  {
  line = stockham_first_passes(passes, line, fwd, buffers);
  const complex_pass<T0> &pass(passes.last());
  T0 *const scratch = buffers.for_butterflies();
  T0 *const buffer = buffers.free_buffer(line);
  T0 *const re = fwd ? buffer : buffer + buffers.im_distance;
  T0 *const im = fwd ? buffer + buffers.im_distance : buffer;
  POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_middle, 1, pass.l1, line.re,
      line.im, re, im, pass.twiddles);
  return buffer;
  }
