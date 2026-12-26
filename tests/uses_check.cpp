// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// uses_check.cpp - ways to use the header that upstream's header allows, too:
//  - after <complex.h>, which defines a macro I;
//  - twice in one file, under two names;
//  - with functors of the program's own for detail::general_nd();
//  - with the plans themselves, as NumPy does it;
//  - for one line that is alone or one of many;
//  - in one program with files that were compiled with other options (other_options.cpp). They are
//    linked first, because the linker keeps the first copy of a function.
#include <complex.h>
#ifndef I
#  define I (1.0if)  // as <complex.h> has it, but not with -std=c++17
#endif

#include "pocketfft_hdronly.h"

#include "common.h"
#include "engine.h"
#include "transform.h"

#include "other_options.h"

#undef POCKETFFT_HDRONLY_H
#undef POCKETFFT_NAMESPACE
#define POCKETFFT_NAMESPACE second_copy
#include "pocketfft_hdronly.h"

#include <cstring>
#include <limits>
#include <set>

namespace
  {

using namespace test;

results found;

template<typename T>
void check_close(const std::vector<T> &got, const std::vector<T> &want, const std::string &what)
  {
  found.check_error<T>(relative_rms_error(got.data(), want.data(), want.size()),
      20 * double(std::numeric_limits<T>::epsilon()), what);
  }

template<typename T>
bool same_bits(const T &a, const T &b)
  {
  return std::memcmp(&a, &b, sizeof(T)) == 0;
  }

// ---- functors of the program ----

// Lines of n numbers along one axis of an array without gaps
struct lines_of_array
  {
  size_t n, lines, axis, threads;
  shape size() const { return axis == 0 ? shape{n, lines} : shape{lines, n}; }
  size_t place_in_line(size_t i) const { return axis == 0 ? i / lines : i % n; }
  std::string description() const
    {
    return std::to_string(lines) + " lines of " + std::to_string(n) + " along axis " +
        std::to_string(axis) + ", " + std::to_string(threads) + " threads";
    }
  };

using namespace pocketfft::detail;

// A filter along one axis: transform, weights for the frequencies, transform back. The members have
// the names that the header's own functors use, but this is not one of them.
template<typename T0>
struct filter
  {
  const std::vector<T0> &weight;
  bool forward, ortho, cosine;
  int type;

  template<typename T, size_t vlen>
  void operator()(const multi_iter<vlen> &it, const cndarr<cmplx<T0>> &in, ndarr<cmplx<T0>> &out,
      T *buf, const pocketfft_c<T0> &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, T0(1), true);
    for (size_t k = 0; k < it.length_out(); ++k)
      {
      buf[k].r *= weight[k];
      buf[k].i *= weight[k];
      }
    plan.exec(buf, fct, false);
    copy_output(it, buf, out);
    }

  template<typename T, size_t vlen>
  void operator()(const multi_iter<vlen> &it, const cndarr<T0> &in, ndarr<T0> &out, T *buf,
      const pocketfft_r<T0> &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, T0(1), true);
    for (size_t k = 0; k < it.length_out(); ++k)
      buf[k] *= weight[(k + 1) / 2];
    plan.exec(buf, fct, false);
    copy_output(it, buf, out);
    }

  // cosine and sine transforms, and weights for their results
  template<typename Plan, typename T, size_t vlen>
  void operator()(const multi_iter<vlen> &it, const cndarr<T0> &in, ndarr<T0> &out, T *buf,
      const Plan &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, fct, ortho, type, cosine);
    for (size_t k = 0; k < it.length_out(); ++k)
      buf[k] *= weight[k];
    copy_output(it, buf, out);
    }
  };

// Element is T or a complex number of pocketfft, Plan a plan of pocketfft for it.
template<typename Plan, typename Element, typename T>
std::vector<T> filtered(const lines_of_array &a, const std::vector<T> &x, const filter<T> &f)
  {
  const strides step = contiguous(a.size(), sizeof(Element));
  std::vector<T> y(x.size());
  cndarr<Element> in(x.data(), a.size(), step);
  ndarr<Element> out(y.data(), a.size(), step);
  general_nd<Plan>(in, out, {a.axis}, T(1) / T(a.n), a.threads, f);
  return y;
  }

template<typename T>
void check_complex_filter(const lines_of_array &a, const std::vector<T> &weight)
  {
  typedef std::complex<T> C;
  const std::vector<T> x = random_numbers(a.n).numbers<T>(2 * product(a.size()));
  const strides step = contiguous(a.size(), sizeof(C));
  const C *const from = reinterpret_cast<const C *>(x.data());
  std::vector<T> spectrum(x.size()), copy(x.size());
  C *const s = reinterpret_cast<C *>(spectrum.data());

  second_copy::c2c(a.size(), step, step, {a.axis}, true, from, s, T(1), a.threads);
  pocketfft::c2c(a.size(), step, step, {a.axis}, true, from, reinterpret_cast<C *>(copy.data()),
      T(1), a.threads);
  found.check(copy == spectrum, "two copies of the header: " + a.description());

  for (size_t i = 0; i < x.size() / 2; ++i)
    s[i] *= weight[a.place_in_line(i)];
  second_copy::c2c(a.size(), step, step, {a.axis}, false, s, s, T(1) / T(a.n), a.threads);
  check_close(filtered<pocketfft_c<T>, cmplx<T>>(a, x, {weight, true, false, true, 2}), spectrum,
      "complex filter: " + a.description());
  }

template<typename T>
void check_real_filter(const lines_of_array &a, const std::vector<T> &weight)
  {
  const std::vector<T> x = random_numbers(a.n).numbers<T>(product(a.size()));
  const strides step = contiguous(a.size(), sizeof(T));
  std::vector<T> y(x.size());
  second_copy::r2r_fftpack(
      a.size(), step, step, {a.axis}, true, true, x.data(), y.data(), T(1), a.threads);
  for (size_t i = 0; i < x.size(); ++i)
    y[i] *= weight[(a.place_in_line(i) + 1) / 2];
  second_copy::r2r_fftpack(
      a.size(), step, step, {a.axis}, false, false, y.data(), y.data(), T(1) / T(a.n), a.threads);
  check_close(filtered<pocketfft_r<T>, T>(a, x, {weight, true, false, true, 2}), y,
      "real filter: " + a.description());
  }

template<typename T>
void check_cosine_filter(
    const lines_of_array &a, const std::vector<T> &weight, int type, bool cosine)
  {
  const std::vector<T> x = random_numbers(a.n).numbers<T>(product(a.size()));
  const strides step = contiguous(a.size(), sizeof(T));
  std::vector<T> want(x.size()), got;
  const auto call = cosine ? second_copy::dct<T> : second_copy::dst<T>;
  call(
      a.size(), step, step, {a.axis}, type, x.data(), want.data(), T(1) / T(a.n), false, a.threads);
  for (size_t i = 0; i < x.size(); ++i)
    want[i] *= weight[a.place_in_line(i)];
  const filter<T> f{weight, true, false, cosine, type};
  if (type == 4)
    got = filtered<T_dcst4<T>, T>(a, x, f);
  else if (type != 1)
    got = filtered<T_dcst23<T>, T>(a, x, f);
  else if (cosine)
    got = filtered<T_dct1<T>, T>(a, x, f);
  else
    got = filtered<T_dst1<T>, T>(a, x, f);
  check_close(got, want,
      std::string(cosine ? "cosine" : "sine") + " filter of type " + std::to_string(type) + ": " +
          a.description());
  }

template<typename T>
void check_filters(const lines_of_array &a)
  {
  std::vector<T> weight(a.n);
  for (size_t k = 0; k < a.n; ++k)
    weight[k] = T(1) / T(1 + std::min(k, a.n - k));
  check_complex_filter(a, weight);
  check_real_filter(a, weight);
  for (int type = 1; type <= 4; ++type)
    for (const bool cosine : {true, false})
      check_cosine_filter(a, weight, type, cosine);
  }

// ---- plans ----

std::complex<double> root(size_t t, size_t n, bool forward)
  {
  const double pi = 3.141592653589793238462643383279502884;
  return std::polar(1., (forward ? -2 : 2) * pi * double(t % n) / double(n));
  }

// Element k of a transform, by the definition
template<typename T>
std::complex<double> element(const std::vector<cmplx<T>> &x, size_t k, bool forward)
  {
  std::complex<double> sum = 0;
  for (size_t j = 0; j < x.size(); ++j)
    sum += std::complex<double>(double(x[j].r), double(x[j].i)) * root(j * k, x.size(), forward);
  return sum;
  }

// The spectrum of a real line in the order of pocketfft_r: re X[0], re X[1], im X[1], re X[2], ...
template<typename T>
std::vector<T> packed_spectrum(const std::vector<T> &x, T factor)
  {
  const size_t n = x.size();
  std::vector<cmplx<T>> line(n);
  for (size_t j = 0; j < n; ++j)
    line[j].Set(x[j], T(0));
  std::vector<T> y;
  for (size_t k = 0; 2 * k <= n; ++k)
    {
    const std::complex<double> value = element(line, k, true) * double(factor);
    y.push_back(T(value.real()));
    if ((k > 0) && (2 * k < n)) y.push_back(T(value.imag()));
    }
  return y;
  }

// The real line whose spectrum x is, in that order, without the factor 1/n
template<typename T>
std::vector<T> line_of_packed_spectrum(const std::vector<T> &x, T factor)
  {
  const size_t n = x.size();
  std::vector<cmplx<T>> spectrum(n);
  for (size_t k = 0; k < n; ++k)
    {
    const size_t m = std::min(k, n - k);  // X[n-k] = conj X[k]
    const T im = (m == 0) || (2 * m == n) ? T(0) : x[2 * m];
    spectrum[k].Set(m == 0 ? x[0] : x[2 * m - 1], k <= n - k ? im : -im);
    }
  std::vector<T> y(n);
  for (size_t j = 0; j < n; ++j)
    y[j] = T(element(spectrum, j, false).real() * double(factor));
  return y;
  }

template<typename T>
void check_plans(size_t n)
  {
  const T factor = T(-0.75);
  const std::vector<T> x = random_numbers(n).numbers<T>(2 * n);
  const std::vector<T> line(x.begin(), x.begin() + ptrdiff_t(n));
  const pocketfft_c<T> complex_plan(n);
  const pocketfft_r<T> real_plan(n);
  for (const bool forward : {true, false})
    {
    const std::string what = std::string(type_name<T>()) + " plan of " + std::to_string(n) +
        (forward ? " points, forward" : " points, backward");
    std::vector<cmplx<T>> z(n);
    for (size_t j = 0; j < n; ++j)
      z[j].Set(x[2 * j], x[2 * j + 1]);
    std::vector<T> want, got;
    for (size_t k = 0; k < n; ++k)
      {
      const std::complex<double> value = element(z, k, forward) * double(factor);
      want.insert(want.end(), {T(value.real()), T(value.imag())});
      }
    complex_plan.exec(z.data(), factor, forward);
    for (const cmplx<T> &value : z)
      got.insert(got.end(), {value.r, value.i});
    check_close(got, want, "complex " + what);

    got = line;
    real_plan.exec(got.data(), factor, forward);
    want = forward ? packed_spectrum(line, factor) : line_of_packed_spectrum(line, factor);
    check_close(got, want, "real " + what);
    }
  }

// ---- a line alone and the same line among others ----

// X[0], the sum of a line, has the same bits whether the line is alone or one of many, in rows or
// in columns. NumPy's tests need that: they compare arrays in different orders, and where later
// sums cancel, a last bit that differs exceeds their tolerance. (It does not hold for transforms
// back to real numbers, for a prime factor above 11 of a length that is not a prime, and for long
// lines, which are transformed as a matrix if they are alone.)
template<typename T>
class sums_of_lines
  {
  typedef std::complex<T> C;
  static const size_t all = 64;  // registers of 1,024 bits hold 32 float: 16 lines are few, 64 many
  const size_t n;
  const T factor = T(1) / T(3);
  std::vector<C> rows, columns;  // the same lines; of real numbers: their real parts
  std::vector<T> real_rows, real_columns;

  // X[0] of a line that is alone
  C alone(size_t line, transform t) const
    {
    t.size = {n};
    t.axes = {0};
    std::vector<C> y(n);
    const void *const x = t.what == kind::c2c ? static_cast<const void *>(&rows[line * n])
                                              : static_cast<const void *>(&real_rows[line * n]);
    const size_t bytes = t.input_numbers() * sizeof(T);
    apply<T>(t, contiguous(t.size, bytes), contiguous(t.size, sizeof(C)), x, y.data());
    return y[0];
    }

  // the same by a plan
  C by_plan(size_t line, bool forward) const
    {
    std::vector<cmplx<T>> z(n);
    for (size_t j = 0; j < n; ++j)
      z[j].Set(rows[line * n + j].real(), rows[line * n + j].imag());
    pocketfft_c<T>(n).exec(z.data(), factor, forward);
    return {z[0].r, z[0].i};
    }

  // X[0] of all lines, transformed in one call
  std::vector<C> together(size_t lines, bool in_columns, transform t) const
    {
    t.size = in_columns ? shape{n, lines} : shape{lines, n};
    t.axes = {size_t(in_columns ? 0 : 1)};
    const bool real = t.what == kind::r2c;
    const void *const x = in_columns
        ? (real ? static_cast<const void *>(real_columns.data()) : columns.data())
        : (real ? static_cast<const void *>(real_rows.data()) : rows.data());
    // the arrays hold `all` lines, of which only the first ones are transformed
    const size_t bytes = t.input_numbers() * sizeof(T);
    const strides in = contiguous(in_columns ? shape{n, all} : shape{all, n}, bytes);
    const strides out = contiguous(t.output_shape(), sizeof(C));
    std::vector<C> y(product(t.output_shape())), sums(lines);
    apply<T>(t, in, out, x, y.data());
    for (size_t line = 0; line < lines; ++line)
      sums[line] = y[in_columns ? line : line * t.output_shape()[1]];
    return sums;
    }

  public:
  explicit sums_of_lines(size_t length)
      : n(length), rows(n * all), columns(n * all), real_rows(n * all), real_columns(n * all)
    {
    random_numbers rng(n);
    for (size_t line = 0; line < all; ++line)
      for (size_t j = 0; j < n; ++j)
        {
        const C value(T(rng.uniform() + 1), T(rng.uniform() + 1));
        rows[line * n + j] = columns[j * all + line] = value;
        real_rows[line * n + j] = real_columns[j * all + line] = value.real();
        }
    }

  void check(kind what, bool forward) const
    {
    transform t;
    t.what = what;
    t.forward = forward;
    t.factor = double(factor);
    for (const size_t lines : sizes{16, all})
      {
      const std::vector<C> in_rows = together(lines, false, t),
                           in_columns = together(lines, true, t);
      bool same = true;
      for (size_t line = 0; line < lines; line += 3)
        {
        const C want = alone(line, t);
        same = same && same_bits(in_rows[line], want) && same_bits(in_columns[line], want);
        if (what == kind::c2c) same = same && same_bits(by_plan(line, forward), want);
        }
      found.check(same,
          std::string(type_name<T>()) + " X[0] of a line of " + std::to_string(n) +
              " points, alone and among " + std::to_string(lines));
      }
    }
  };

template<typename T>
void check_sums(size_t n)
  {
  const sums_of_lines<T> lines(n);
  lines.check(kind::c2c, true);
  lines.check(kind::c2c, false);
  lines.check(kind::r2c, true);
  }

// Whether n is a prime or has no prime factor above 11
bool has_equal_sums(size_t n)
  {
  size_t rest = n, divisor = 2;
  for (const size_t factor : sizes{2, 3, 5, 7, 11})
    while (rest % factor == 0)
      rest /= factor;
  while ((divisor < n) && (n % divisor != 0))
    ++divisor;
  return (rest == 1) || (divisor >= n);
  }

// ---- files with other options ----

const other_file *const other_files[] = {&one_thread, &memalign, &pthreads, &no_exceptions,
    &plan_cache, &small_plan_cache, &own_plans, &own_threads_and_plans};

void check_other_files()
  {
  transform t;
  t.size = {60, 250};
  t.axes = {0, 1};
  for (const kind what : {kind::c2c, kind::r2c, kind::c2r, kind::dct, kind::hartley})
    {
    t.what = what;
    t.forward = what != kind::c2r;
    t.threads = 1;
    const std::vector<double> x =
        random_numbers(1).numbers<double>(product(t.input_shape()) * t.input_numbers());
    const std::vector<double> want = apply<double>(t, x);
    for (const size_t threads : sizes{4, 1})
      {
      t.threads = threads;
      for (const other_file *file : other_files)
        found.check(file->apply(t, x) == want,
            std::string("a file with other options, ") + file->options + ": " + t.description());
      }
    }
  found.check(hooks_are_used_and_caller_is_free(), "threads and plans of the program");
  }

// The options change classes and shared functions. So files with different options must not use
// each other's: the namespaces of their engines have different names.
void check_names()
  {
  const std::string own = POCKETFFT_RVV_ABI_TEXT;
  if (own.empty()) return;
  std::set<std::string> names{own};
  for (const other_file *file : other_files)
    found.check(names.insert(file->name_of_engine()).second,
        std::string("the engine has the same name with other options: ") + file->options);
  }

  }  // namespace

int main()
  {
  for (size_t n = 1; n <= 200; ++n)
    if (has_equal_sums(n))
      {
      check_sums<double>(n);
      check_sums<float>(n);
      }
  for (const size_t threads : sizes{1, 3})
    for (const size_t axis : sizes{0, 1})
      for (const size_t n : sizes{5, 16, 45, 100, 202})
        for (const size_t lines : sizes{1, 7, 40})
          {
          check_filters<double>({n, lines, axis, threads});
          check_filters<float>({n, lines, axis, threads});
          }
  for (size_t n = 1; n <= 70; ++n)
    {
    check_plans<double>(n);
    check_plans<float>(n);
    }
  check_other_files();
  check_names();
  return found.summary(code_in_use());
  }
