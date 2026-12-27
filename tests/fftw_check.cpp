// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// fftw_check.cpp - complex and real transforms against FFTW 3 in double precision, which runs in
// the same program: lines of many lengths, rows, strides, in place.
//
//   fftw_check <longest>        lines of up to so many points
//
// The error of a case is the largest absolute error divided by the largest number of the result.
#include "pocketfft_hdronly.h"

#include "common.h"
#include "engine.h"
#include "transform.h"

#include <cstdlib>
#include <fftw3.h>

namespace
  {

using namespace test;

// for every kind of pass, for all three ways to handle prime factors, and the lengths around powers
// of two
const size_t lengths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 16, 17, 19, 23, 24, 26, 30, 31, 32,
    33, 39, 47, 48, 49, 53, 60, 64, 65, 77, 96, 97, 100, 101, 120, 121, 128, 129, 143, 169, 180,
    231, 240, 256, 257, 352, 360, 448, 512, 720, 1000, 1001, 1009, 1023, 1024, 1025, 1200, 1331,
    1536, 2048, 2160, 2401, 3000, 4096, 5400, 8192, 10007, 12288, 14400, 16384, 32400, 65536, 65537,
    262144, 1048576};

results found;

// ---- FFTW ----

fftw_complex *as_fftw(double *numbers) { return reinterpret_cast<fftw_complex *>(numbers); }

// A plan of FFTW for one line, with its arrays
class fftw_line
  {
  std::vector<double> in, out;
  fftw_plan plan;

  public:
  // t: a transform of one line without gaps
  explicit fftw_line(const transform &t)
      : in(product(t.input_shape()) * t.input_numbers()),
        out(product(t.output_shape()) * t.output_numbers()),
        plan(nullptr)
    {
    const int n = int(t.size[0]);
    if (t.what == kind::c2c)
      plan = fftw_plan_dft_1d(n, as_fftw(in.data()), as_fftw(out.data()),
          t.forward ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE);
    else if (t.what == kind::r2c)
      plan = fftw_plan_dft_r2c_1d(n, in.data(), as_fftw(out.data()), FFTW_ESTIMATE);
    else
      plan = fftw_plan_dft_c2r_1d(n, as_fftw(in.data()), out.data(), FFTW_ESTIMATE);
    if (plan != nullptr) return;
    std::printf("fftw_check: no plan for %s\n", t.description().c_str());
    std::exit(1);
    }
  ~fftw_line() { fftw_destroy_plan(plan); }
  fftw_line(const fftw_line &) = delete;
  fftw_line &operator=(const fftw_line &) = delete;

  size_t input_size() const { return in.size(); }

  const std::vector<double> &transform_line(const double *x)
    {
    std::copy(x, x + in.size(), in.begin());
    fftw_execute(plan);
    return out;
    }
  };

void conjugate(std::vector<double> &numbers)
  {
  for (size_t i = 1; i < numbers.size(); i += 2)
    numbers[i] = -numbers[i];
  }

// The lines of x one after the other. For real numbers FFTW has only r2c with exp(-i...) and c2r
// with exp(+i...); the other two are their complex conjugates.
std::vector<double> transform_by_fftw(const transform &t, std::vector<double> x)
  {
  transform one_line = t;
  one_line.size = {t.size.back()};
  one_line.axes = {0};
  fftw_line line(one_line);
  if ((t.what == kind::c2r) && t.forward) conjugate(x);
  std::vector<double> y;
  for (size_t i = 0; i < x.size(); i += line.input_size())
    {
    const std::vector<double> &result = line.transform_line(&x[i]);
    y.insert(y.end(), result.begin(), result.end());
    }
  if ((t.what == kind::r2c) && !t.forward) conjugate(y);
  for (double &value : y)
    value *= t.factor;
  return y;
  }

// ---- comparison ----

// The largest error over the largest number; complex numbers count by their absolute value.
double largest_error(
    const std::vector<double> &got, const std::vector<double> &want, size_t numbers_in_element)
  {
  double error = 0, largest = 0;
  for (size_t i = 0; i < want.size(); i += numbers_in_element)
    {
    const size_t im = i + numbers_in_element - 1;  // of a real number: itself
    const double im_weight = numbers_in_element == 2 ? 1 : 0;
    const double difference = std::hypot(got[i] - want[i], im_weight * (got[im] - want[im]));
    if (!(difference <= error)) error = difference;  // also if it is not a number
    largest = std::max(largest, std::hypot(want[i], im_weight * want[im]));
    }
  return largest > 0 ? error / largest : error;
  }

// Copies elements that are `step` elements apart in one of the arrays.
template<typename To, typename From>
std::vector<To> spread(const std::vector<From> &x, size_t element, size_t step)
  {
  std::vector<To> y(x.size() * step);
  for (size_t i = 0; i < x.size(); ++i)
    y[i / element * element * step + i % element] = To(x[i]);
  return y;
  }
template<typename To, typename From>
std::vector<To> gather(const std::vector<From> &x, size_t element, size_t step)
  {
  std::vector<To> y(x.size() / step);
  for (size_t i = 0; i < y.size(); ++i)
    y[i] = To(x[i / element * element * step + i % element]);
  return y;
  }

strides with_step(const shape &size, size_t element_bytes, size_t step)
  {
  return contiguous(size, element_bytes * step);
  }

enum class place
  {
  separate,  // from one array to another one
  spaced,    // the same, with elements that are 3 and 2 elements apart
  same       // in place
  };

template<typename T>
void check(const transform &t, place where)
  {
  const size_t in = t.input_numbers(), out = t.output_numbers();
  const size_t in_step = where == place::spaced ? 3 : 1, out_step = where == place::spaced ? 2 : 1;
  std::vector<T> x = random_numbers(t.size.back()).numbers<T>(product(t.input_shape()) * in);
  if (t.what == kind::c2r) make_real_ends(x, t.size.back());
  const std::vector<double> want = transform_by_fftw(t, {x.begin(), x.end()});

  std::vector<T> from = spread<T>(x, in, in_step);
  std::vector<T> to(where == place::same ? 0 : product(t.output_shape()) * out * out_step);
  std::vector<T> &result = where == place::same ? from : to;
  apply<T>(t, with_step(t.input_shape(), in * sizeof(T), in_step),
      with_step(t.output_shape(), out * sizeof(T), out_step), from.data(), result.data());

  static const char *const names[] = {"", ", spaced", ", in place"};
  found.check_error<T>(largest_error(gather<double>(result, out, out_step), want, out),
      sizeof(T) == sizeof(double) ? 1e-14 : 3e-6,
      std::string(type_name<T>()) + " " + t.description() + names[int(where)]);
  }

void check_all_kinds(const shape &size, place where)
  {
  transform t;
  t.size = size;
  t.axes = {size.size() - 1};
  for (const kind what : {kind::c2c, kind::r2c, kind::c2r})
    for (const bool forward : {true, false})
      {
      if ((where == place::same) && (what != kind::c2c)) continue;
      t.what = what;
      t.forward = forward;
      t.factor = forward ? 1 : 1 / double(size.back());
      check<double>(t, where);
      check<float>(t, where);
      }
  }

  }  // namespace

int main(int argc, char **argv)
  {
  if (argc != 2)
    {
    std::fprintf(stderr, "usage: fftw_check <longest>\n");
    return 2;
    }
  const size_t longest = std::strtoull(argv[1], nullptr, 10);
  for (const size_t n : lengths)
    if (n <= longest) check_all_kinds({n}, place::separate);
  for (const size_t rows : sizes{5, 9})
    for (const size_t n : sizes{16, 100, 1009, 4096})
      check_all_kinds({rows, n}, place::separate);
  for (const size_t n : sizes{17, 1000, 4096})
    check_all_kinds({n}, place::spaced);
  check_all_kinds({5, 100}, place::spaced);
  for (const size_t n : sizes{8, 1000, 4096})
    {
    check_all_kinds({n}, place::same);
    check_all_kinds({5, n}, place::same);
    }
  return found.summary(code_in_use());
  }
