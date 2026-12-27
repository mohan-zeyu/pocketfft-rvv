// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// long_check.cpp - one line at a time, of any length, against the scalar code in double precision;
// the same in long double, which has no vector code and must reach the scalar one; and parts of the
// engine by themselves: tables of roots of unity, and an estimate that saves a search.
//
//   long_check n...
#include "pocketfft_hdronly.h"

#include "common.h"
#include "engine.h"
#include "transform.h"

#include <cstdlib>
#include <limits>

namespace
  {

using namespace test;

results found;

std::string name_of(const char *type, const transform &t)
  {
  return std::string(type) + " " + t.description();
  }

// ---- transforms ----

template<typename T>
void check(const transform &t, std::vector<T> x, bool in_place)
  {
  const std::vector<double> want = reference(t, {x.begin(), x.end()});
  std::vector<T> y;
  if (in_place)
    {
    const strides step = contiguous(t.size, t.input_numbers() * sizeof(T));
    apply<T>(t, step, step, x.data(), x.data());
    y.swap(x);
    }
  else
    y = apply<T>(t, x);
  const double limit = 6 * double(std::numeric_limits<T>::epsilon());
  found.check_error<T>(relative_rms_error(y.data(), want.data(), want.size()), limit,
      name_of(type_name<T>(), t) + (in_place ? " in place" : ""));
  }

template<typename T>
void check_transforms(size_t n)
  {
  random_numbers rng(n);
  transform t;
  t.size = {n};
  t.axes = {0};
  for (const bool forward : {true, false})
    {
    t.forward = forward;
    t.what = kind::c2c;
    const std::vector<T> x = rng.numbers<T>(2 * n);
    t.factor = 0.75;
    check<T>(t, x, false);
    t.factor = 1;
    check<T>(t, x, true);
    t.factor = 0.5;
    t.what = kind::r2c;
    check<T>(t, rng.numbers<T>(n), false);
    t.what = kind::c2r;
    check<T>(t, rng.numbers<T>(2 * (n / 2 + 1)), false);
    }
  t.what = kind::dct;
  t.ortho = true;
  for (const int type : {2, 3})
    {
    t.type = type;
    check<T>(t, rng.numbers<T>(n), false);
    }
  }

void check_long_double(size_t n)
  {
  const std::vector<double> x = random_numbers(n).numbers<double>(n);
  transform t;
  t.what = kind::r2c;
  t.size = {n};
  t.axes = {0};
  const std::vector<double> want = reference(t, x);
  const std::vector<long double> spectrum = apply<long double>(t, {x.begin(), x.end()});
  const double limit = 6 * std::numeric_limits<double>::epsilon();
  found.check_error<double>(relative_rms_error(spectrum.data(), want.data(), want.size()), limit,
      name_of("long double", t));
  t.what = kind::c2r;
  t.forward = false;
  t.factor = 1 / double(n);
  const std::vector<long double> back = apply<long double>(t, spectrum);
  found.check_error<double>(
      relative_rms_error(back.data(), x.data(), n), limit, name_of("long double", t));
  }

#ifdef POCKETFFT_RVV
namespace rvv = pocketfft::detail::rvv;

// ---- tables ----

// The error of a cosine or sine, in units of the last place of numbers between 1/2 and 1
template<typename T>
double units(T got, long double want)
  {
  return double(std::fabs(got - want)) / double(std::numeric_limits<T>::epsilon() / 2);
  }

// The larger error of the cosine and the sine of 2 pi t/n
template<typename T>
double units(T cosine, T sine, size_t t, size_t n)
  {
  const long double angle = 6.283185307179586476925286766559005768L * t / n;
  return std::max(units(cosine, std::cos(angle)), units(sine, std::sin(angle)));
  }

template<typename T>
void check_roots_of_unity()
  {
  std::vector<size_t> lengths = {100, 127, 360, 1000, 1001, 1024, 3125};
  for (size_t n = 1; n <= 64; ++n)
    lengths.push_back(n);
  const T untouched = 77;
  for (const size_t n : lengths)
    {
    std::vector<T> w(2 * n + 1, untouched);
    rvv::roots_of_unity(w.data(), n, n - 1);
    double error = 0;
    for (size_t t = 0; t < n; ++t)
      error = std::max(error, units(w[2 * t], w[2 * t + 1], t, n));
    const std::string what =
        std::string(type_name<T>()) + " roots of unity of order " + std::to_string(n);
    found.check(error <= 1, what + ": error " + std::to_string(error) + " units");
    found.check(w[2 * n] == untouched, what + ": wrote behind the end");
    }
  }

// The twiddle factors of a pass: chunks of cosines and of sines, for each leg but the first
template<typename T>
void check_pass_twiddles()
  {
  const size_t chunk = size_t(rvv::twiddle_chunk<T>());
  const double limit = sizeof(T) == sizeof(double) ? 4 : 1;  // products of two rounded numbers
  for (const size_t ip : sizes{2, 5, 8, 11, 19})
    for (const size_t ido : sizes{7, 40, 200})
      {
      const size_t legs = ip - 1, chunks = (ido + chunk - 1) / chunk;
      std::vector<T> w(2 * legs * chunk * chunks);
      rvv::pass_twiddles(w.data(), ip * ido, 1, ip, ido);
      double error = 0;
      for (size_t i = 0; i < ido; ++i)
        for (size_t leg = 1; leg < ip; ++leg)
          {
          const size_t cosine = 2 * chunk * (legs * (i / chunk) + leg - 1) + i % chunk;
          error = std::max(error, units(w[cosine], w[cosine + chunk], i * leg, ip * ido));
          }
      found.check(error <= limit,
          std::string(type_name<T>()) + " twiddle factors of radix " + std::to_string(ip) +
              ", ido " + std::to_string(ido) + ": error " + std::to_string(error) + " units");
      }
  }

// ---- an estimate ----

// Whether a convolution is considered for lines of n points: only if a prime factor has no
// butterfly of its own
bool may_need_convolution(size_t n)
  {
  for (const size_t factor : sizes{2, 3, 5, 7, 11})
    while (n % factor == 0)
      n /= factor;
  return n > 1;
  }

// Whether a convolution for n points is cheaper than tuning::min_convolution_cost(), which saves
// the search for the best one if even this is too much. It has to be a lower bound: with a limit
// just above it, the search must not find anything.
template<typename T>
bool is_cheaper_than_bound(size_t n)
  {
  size_t lg = 0;
  while ((n >> lg) > 1)
    ++lg;
  const double bound = double(n) * rvv::tuning::min_convolution_cost(lg);
  const double limit = std::nextafter(bound, std::numeric_limits<double>::infinity());
  return rvv::bluestein_plan<T>::cheapest_convolution(n, limit) != 0;
  }

template<typename T>
void check_convolution_estimate()
  {
  size_t wrong = 0, first_wrong = 0;
  for (size_t n = 13; n < 300000; n += n < 20000 ? 1 : 97)
    if (may_need_convolution(n) && is_cheaper_than_bound<T>(n) && (wrong++ == 0)) first_wrong = n;
  found.check(wrong == 0,
      std::string(type_name<T>()) + ": min_convolution_cost() is too high for " +
          std::to_string(wrong) + " lengths, the first is " + std::to_string(first_wrong));
  const double no_limit = std::numeric_limits<double>::infinity();
  found.check(rvv::bluestein_plan<T>::cheapest_convolution(1009, no_limit) >= 2 * 1009 - 1,
      "the search for the length of a convolution finds nothing at all");
  }

template<typename T>
void check_parts()
  {
  check_roots_of_unity<T>();
  check_pass_twiddles<T>();
  check_convolution_estimate<T>();
  }
#endif

  }  // namespace

int main(int argc, char **argv)
  {
#ifdef POCKETFFT_RVV
  if (rvv::enabled())
    {
    check_parts<double>();
    check_parts<float>();
    }
#endif
  for (const size_t n : sizes{8, 15, 64, 100, 1009, 1024})
    check_long_double(n);
  for (int i = 1; i < argc; ++i)
    {
    const size_t n = std::strtoull(argv[i], nullptr, 10);
    check_transforms<double>(n);
    check_transforms<float>(n);
    }
  return found.summary(code_in_use());
  }
