// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes over one line, in Stockham's order.
//
// The butterfly for i and k reads leg j at k + l1*(i + ido*j) and writes it to k + l1*(j + ip*i),
// 0 <= i < ido, 0 <= k < l1. Its twiddle factors depend on i and j only. So lanes along k are
// consecutive and have the same factors. Lanes along i are l1 or more elements apart and have
// factors of their own; they are for a small l1, as in the first pass, where it is 1.

// Choices at compile time, as arguments
using yes = std::true_type;
using no = std::false_type;

// Whether so many lanes fit one register. Then a loop over them uses one, because the price of a
// group of registers does not depend on the number of its active lanes.
template<typename T0>
POCKETFFT_RVV_INLINE bool one_register(size_t lanes)
  {
  return lanes <= vector_ops<T0, 1>::vlmax();
  }

// The same for lanes with twiddle factors of their own, which are done chunk by chunk
template<typename T0>
POCKETFFT_RVV_INLINE bool one_register_tw(size_t lanes)
  {
  return one_register<T0>(min_size(lanes, size_t(twiddle_chunk<T0>())));
  }

// Twiddle factors for several vectors of lanes: loaded, or left in the table for radix_any, which
// has too many of them
template<typename Butterfly, typename T>
POCKETFFT_RVV_INLINE twiddle_shared_loaded<T, Butterfly::ip - 1> load_twiddles(
    const Butterfly &, twiddle_shared<T> factors)
  {
  twiddle_shared_loaded<T, Butterfly::ip - 1> loaded;
  for (size_t j = 1; j < Butterfly::ip; ++j)
    {
    loaded.cosines[j - 1] = factors.cos(ptrdiff_t(j));
    loaded.sines[j - 1] = factors.sin(ptrdiff_t(j));
    }
  return loaded;
  }
template<typename T>
POCKETFFT_RVV_INLINE twiddle_shared<T> load_twiddles(
    const radix_any<T> &, twiddle_shared<T> factors)
  {
  return factors;
  }

// ---- loops over lanes ----

// All lanes have the same twiddle factors.
template<typename R, typename Butterfly, typename In, typename Out, typename Twiddles>
POCKETFFT_RVV_INLINE void run_lanes(const Butterfly &butterfly, size_t lanes, const In &in,
    const Out &out, const Twiddles &twiddles)
  {
  for (size_t k = 0, vl; k < lanes; k += vl)
    {
    vl = R::setvl(lanes - k);
    butterfly.run(
        butterfly_io<R, In, Out, Twiddles>{vl, in.from_lane(k), out.from_lane(k), twiddles});
    }
  }

// The lanes run along i and have twiddle factors of their own.
template<typename R, typename T0, typename Butterfly, typename In>
POCKETFFT_RVV_INLINE void run_lanes_along_i(const Butterfly &butterfly, size_t ido, const In &in,
    const out_split_strided<R> &out, const twiddle_table<T0> &twiddles)
  {
  const size_t chunk = size_t(twiddle_chunk<T0>());
  for (size_t begin = 0; begin < ido; begin += chunk)
    {
    const T0 *w = twiddles.chunk(begin);
    for (size_t i = begin, vl, end = min_size(begin + chunk, ido); i < end; i += vl, w += vl)
      {
      vl = R::setvl(end - i);
      butterfly.run(butterfly_io<R, In, out_split_strided<R>, twiddle_per_lane<T0>>{
          vl, in.from_lane(i), out.from_lane(i), {w}});
      }
    }
  }

// ---- passes ----

// Interleaved numbers occur only at the two ends of a transform: pass_first can read them, and
// pass_last writes them. These two use single registers for all radices, because several cores
// charge segment loads and stores of a group more than their share.

// The first pass; in: in_interleaved or in_split
template<typename T0, typename Butterfly, typename In>
POCKETFFT_RVV_TARGET void pass_first(const Butterfly butterfly, size_t ido, const In in, T0 *out_re,
    T0 *out_im, const twiddle_table<T0> twiddles)
  {
  using R = vector_ops<T0, 1>;
  const out_split_strided<R> out{out_re, out_im, 1, ptrdiff_t(butterfly.ip)};
  run_lanes_along_i<R>(butterfly, ido, in, out, twiddles);
  }

// A pass between separate arrays, with lanes along k. Those for i begin l1*i elements after those
// for 0 in the input, and l1*ip*i elements in the output. pass_middle_with() uses the registers R,
// and pass_middle() chooses them.
template<typename R, typename T0, typename Butterfly>
POCKETFFT_RVV_INLINE void pass_middle_with(const Butterfly &butterfly, size_t ido, size_t l1,
    const T0 *in_re, const T0 *in_im, T0 *out_re, T0 *out_im, const twiddle_table<T0> &twiddles)
  {
  const in_split<R> in{in_re, in_im, ptrdiff_t(l1 * ido)};
  const out_split<R> out{out_re, out_im, ptrdiff_t(l1)};
  run_lanes<R>(butterfly, l1, in, out, twiddle_none());
  for (size_t i = 1; i < ido; ++i)
    run_lanes<R>(butterfly, l1, in.from_lane(l1 * i), out.from_lane(l1 * butterfly.ip * i),
        load_twiddles(butterfly, twiddles.at(i)));
  }
template<typename T0, typename Butterfly>
POCKETFFT_RVV_TARGET void pass_middle(const Butterfly butterfly, size_t ido, size_t l1,
    const T0 *in_re, const T0 *in_im, T0 *out_re, T0 *out_im, const twiddle_table<T0> twiddles)
  {
  if ((Butterfly::lmul == 1) || one_register<T0>(l1))
    pass_middle_with<vector_ops<T0, 1>>(butterfly, ido, l1, in_re, in_im, out_re, out_im, twiddles);
  else
    pass_middle_with<vector_ops<T0, Butterfly::lmul>>(
        butterfly, ido, l1, in_re, in_im, out_re, out_im, twiddles);
  }

// The same with lanes along i
template<typename R, typename T0, typename Butterfly>
POCKETFFT_RVV_INLINE void pass_middle_strided_with(const Butterfly &butterfly, size_t ido,
    size_t l1, const T0 *in_re, const T0 *in_im, T0 *out_re, T0 *out_im,
    const twiddle_table<T0> &twiddles)
  {
  for (size_t k = 0; k < l1; ++k, ++in_re, ++in_im, ++out_re, ++out_im)
    {
    const in_split_strided<R> in{in_re, in_im, ptrdiff_t(l1 * ido), ptrdiff_t(l1)};
    const out_split_strided<R> out{out_re, out_im, ptrdiff_t(l1), ptrdiff_t(l1 * butterfly.ip)};
    run_lanes_along_i<R>(butterfly, ido, in, out, twiddles);
    }
  }
template<typename T0, typename Butterfly>
POCKETFFT_RVV_TARGET void pass_middle_strided(const Butterfly butterfly, size_t ido, size_t l1,
    const T0 *in_re, const T0 *in_im, T0 *out_re, T0 *out_im, const twiddle_table<T0> twiddles)
  {
  if ((Butterfly::lmul == 1) || one_register_tw<T0>(ido))
    pass_middle_strided_with<vector_ops<T0, 1>>(
        butterfly, ido, l1, in_re, in_im, out_re, out_im, twiddles);
  else
    pass_middle_strided_with<vector_ops<T0, Butterfly::lmul>>(
        butterfly, ido, l1, in_re, in_im, out_re, out_im, twiddles);
  }

// The last pass, whose ido is 1. Swap: exchange real and imaginary parts; Scale: multiply by fct
template<typename T0, typename Butterfly, typename Swap, typename Scale>
POCKETFFT_RVV_TARGET void pass_last(const Butterfly butterfly, Swap, Scale, size_t l1,
    const T0 *in_re, const T0 *in_im, T0 *out, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  run_lanes<R>(butterfly, l1, in_split<R>{in_re, in_im, ptrdiff_t(l1)},
      out_interleaved<R, Swap::value, Scale::value>{out, ptrdiff_t(2 * l1), fct}, twiddle_none());
  }
