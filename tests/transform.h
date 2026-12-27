// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// transform.h - any transform of pocketfft's interface as a value, so that a test can make all of
// them with one call. Include it after pocketfft_hdronly.h and common.h.

#ifndef POCKETFFT_RVV_TESTS_TRANSFORM_H
#define POCKETFFT_RVV_TESTS_TRANSFORM_H

namespace test
  {

enum class kind
  {
  c2c,
  r2c,
  c2r,
  dct,
  dst,
  fftpack,
  hartley,
  fht
  };

struct transform
  {
  kind what = kind::c2c;
  shape size;  // of the real array, or of the full complex one
  shape axes;
  bool forward = true;
  double factor = 1;
  int type = 2;         // of a cosine or sine transform
  bool ortho = false;   // of a cosine or sine transform
  bool to_half = true;  // fftpack: from real numbers to the spectrum
  size_t threads = 1;

  bool from_complex() const { return (what == kind::c2c) || (what == kind::c2r); }
  bool to_complex() const { return (what == kind::c2c) || (what == kind::r2c); }

  // The spectrum of n real numbers has n/2+1 elements.
  shape input_shape() const { return what == kind::c2r ? spectrum() : size; }
  shape output_shape() const { return what == kind::r2c ? spectrum() : size; }

  // real numbers in an element
  size_t input_numbers() const { return from_complex() ? 2 : 1; }
  size_t output_numbers() const { return to_complex() ? 2 : 1; }

  std::string description() const
    {
    static const char *const names[] = {
        "c2c", "r2c", "c2r", "dct", "dst", "fftpack", "hartley", "fht"};
    std::string text = names[int(what)];
    if ((what == kind::dct) || (what == kind::dst))
      text += " type " + std::to_string(type) + (ortho ? " ortho" : "");
    else
      text += forward ? " forward" : " backward";
    text += " shape";
    for (const size_t n : size)
      text += " " + std::to_string(n);
    text += " axes";
    for (const size_t axis : axes)
      text += " " + std::to_string(axis);
    if (threads > 1) text += " threads " + std::to_string(threads);
    return text;
    }

  private:
  shape spectrum() const
    {
    shape result(size);
    result[axes.back()] = size[axes.back()] / 2 + 1;
    return result;
    }
  };

// These call the library under the name that this file gives it (POCKETFFT_NAMESPACE) and with this
// file's options, so every file has its own.
namespace
  {

// Transforms x to y. Strides are in bytes.
template<typename T>
[[maybe_unused]] void apply(
    const transform &t, const strides &in, const strides &out, const void *x, void *y)
  {
  using namespace POCKETFFT_NAMESPACE;
  typedef std::complex<T> C;
  const T factor = T(t.factor);
  const T *const real_in = static_cast<const T *>(x);
  const C *const complex_in = static_cast<const C *>(x);
  T *const real_out = static_cast<T *>(y);
  C *const complex_out = static_cast<C *>(y);
  switch (t.what)
    {
  case kind::c2c:
    c2c(t.size, in, out, t.axes, t.forward, complex_in, complex_out, factor, t.threads);
    break;
  case kind::r2c:
    r2c(t.size, in, out, t.axes, t.forward, real_in, complex_out, factor, t.threads);
    break;
  case kind::c2r:
    c2r(t.size, in, out, t.axes, t.forward, complex_in, real_out, factor, t.threads);
    break;
  case kind::dct:
    dct(t.size, in, out, t.axes, t.type, real_in, real_out, factor, t.ortho, t.threads);
    break;
  case kind::dst:
    dst(t.size, in, out, t.axes, t.type, real_in, real_out, factor, t.ortho, t.threads);
    break;
  case kind::fftpack:
    r2r_fftpack(
        t.size, in, out, t.axes, t.to_half, t.forward, real_in, real_out, factor, t.threads);
    break;
  case kind::hartley:
    r2r_separable_hartley(t.size, in, out, t.axes, real_in, real_out, factor, t.threads);
    break;
  case kind::fht:
    r2r_separable_fht(t.size, in, out, t.axes, real_in, real_out, factor, t.threads);
    break;
    }
  }

// The same for arrays without gaps
template<typename T>
[[maybe_unused]] std::vector<T> apply(const transform &t, const std::vector<T> &x)
  {
  const shape in = t.input_shape(), out = t.output_shape();
  std::vector<T> y(product(out) * t.output_numbers());
  apply<T>(t, contiguous(in, t.input_numbers() * sizeof(T)),
      contiguous(out, t.output_numbers() * sizeof(T)), x.data(), y.data());
  return y;
  }

  }  // namespace

// The scalar code in double precision, for comparison: compiled in reference.cpp under a name of
// its own and without the engine. Arrays without gaps.
std::vector<double> reference(const transform &t, const std::vector<double> &x);

// Makes X[0] and X[n/2] real in each line of n/2+1 complex numbers, as they are in the spectrum of
// n real ones.
template<typename T>
void make_real_ends(std::vector<T> &spectra, size_t n)
  {
  const size_t numbers = 2 * (n / 2 + 1);
  for (size_t line = 0; line < spectra.size(); line += numbers)
    {
    spectra[line + 1] = 0;
    if (n % 2 == 0) spectra[line + n + 1] = 0;
    }
  }

  }  // namespace test

#endif
