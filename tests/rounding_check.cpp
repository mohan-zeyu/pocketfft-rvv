// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// rounding_check.cpp - how large the rounding errors are: every transform of one line, and of 16
// lines side by side, against the scalar code in long double.
//
//   rounding_check <limit> n...
//
// prints for each transform and input the largest relative rms error over all lengths, in units of
// epsilon, and the length that has it. None may be above the limit.
//
// Random numbers around 0 show little, because their errors cancel. In a line of similar numbers
// one element of the spectrum holds everything, and the errors of a long running sum have the same
// sign. An impulse shows each root of unity by itself. Above 1,000 points the reference would take
// minutes: only constant lines, whose transforms are known.
#include "pocketfft_hdronly.h"

#include "common.h"
#include "engine.h"
#include "transform.h"

#include <cstdlib>
#include <limits>
#include <map>

namespace
  {

using namespace test;

const size_t longest_reference = 1000;

enum class input
  {
  random,
  constant,
  similar,
  impulse
  };
const std::pair<input, const char *> inputs[] = {{input::random, "random"},
    {input::constant, "constant"}, {input::similar, "similar"}, {input::impulse, "impulse"}};

struct named_transform
  {
  const char *name;
  kind what;
  bool forward;
  int type;
  };
const named_transform transforms[] = {{"c2c forward", kind::c2c, true, 0},
    {"c2c backward", kind::c2c, false, 0}, {"r2c", kind::r2c, true, 0},
    {"c2r", kind::c2r, false, 0}, {"dct 2", kind::dct, true, 2}, {"dct 3", kind::dct, true, 3}};

// The largest error of a transform and an input, and the length that has it
struct worst_error
  {
  double error = 0;
  size_t n = 0;
  };
std::map<std::string, worst_error> table;

// Numbers of type T, which use all of their bits, as long double
template<typename T>
std::vector<long double> make_input(input what, const transform &t, random_numbers &rng)
  {
  const size_t rows = t.input_shape()[0], numbers = t.input_numbers();
  std::vector<long double> x(rows * numbers);
  for (size_t i = 0; i < x.size(); ++i)
    {
    const size_t row = i / numbers;
    double value = 0;
    switch (what)
      {
    case input::random: value = rng.uniform(); break;
    case input::constant: value = 0.7; break;
    case input::similar: value = 1 + 0.1 * rng.uniform(); break;
    case input::impulse: value = row == (rows / 2 + 1) % rows ? 1 : 0; break;
      }
    x[i] = T(value);
    }
  if (t.what == kind::c2r)
    {
    const size_t n = t.size[0];
    for (size_t row = 0; row < rows; ++row)
      if ((row == 0) || (2 * row == n) || (n > longest_reference)) x[2 * row + 1] = 0;
    }
  return x;
  }

// The transform of a line of equal numbers c: n*c, or twice that for a dct, then zeros
std::vector<long double> transform_of_constant(
    const transform &t, const std::vector<long double> &x)
  {
  std::vector<long double> y(product(t.output_shape()) * t.output_numbers());
  const long double sum = static_cast<long double>(t.size[0]) * (t.what == kind::dct ? 2 : 1);
  for (size_t part = 0; part < t.output_numbers(); ++part)
    y[part] = part < t.input_numbers() ? sum * x[part] : 0;
  return y;
  }

// `lines` copies of a line, side by side
template<typename T>
std::vector<T> side_by_side(const std::vector<long double> &x, size_t numbers, size_t lines)
  {
  std::vector<T> result;
  result.reserve(x.size() * lines);
  for (size_t row = 0; row < x.size(); row += numbers)
    for (size_t line = 0; line < lines; ++line)
      for (size_t part = 0; part < numbers; ++part)
        result.push_back(T(x[row + part]));
  return result;
  }

// The error of one of several lines that are side by side
template<typename T>
double error_of_line(const std::vector<T> &y, const std::vector<long double> &want, size_t numbers,
    size_t lines, size_t line)
  {
  std::vector<T> got;
  for (size_t row = 0; row < want.size() / numbers; ++row)
    for (size_t part = 0; part < numbers; ++part)
      got.push_back(y[(row * lines + line) * numbers + part]);
  return relative_rms_error(got.data(), want.data(), want.size()) /
      double(std::numeric_limits<T>::epsilon());
  }

template<typename T>
void measure(const named_transform &what, const std::pair<input, const char *> &in, size_t n)
  {
  transform t;
  t.what = what.what;
  t.forward = what.forward;
  t.type = what.type;
  t.size = {n};
  t.axes = {0};
  random_numbers rng(n);
  const std::vector<long double> x = make_input<T>(in.first, t, rng);
  const std::vector<long double> want =
      n > longest_reference ? transform_of_constant(t, x) : apply<long double>(t, x);
  for (const size_t lines : sizes{1, 16})
    {
    t.size = {n, lines};
    const std::vector<T> y = apply<T>(t, side_by_side<T>(x, t.input_numbers(), lines));
    const double error = error_of_line(y, want, t.output_numbers(), lines, lines / 3);
    worst_error &worst = table[std::string(type_name<T>()) +
        (lines == 1 ? ",one line," : ",16 lines,") + what.name + "," + in.second];
    if (!(error <= worst.error)) worst = {error, n};  // also if it is not a number
    }
  }

  }  // namespace

int main(int argc, char **argv)
  {
  if (argc < 3)
    {
    std::fprintf(stderr, "usage: rounding_check <limit> n...\n");
    return 2;
    }
  const double limit = std::strtod(argv[1], nullptr);
  for (int i = 2; i < argc; ++i)
    {
    const size_t n = std::strtoull(argv[i], nullptr, 10);
    for (const auto &in : inputs)
      for (const named_transform &t : transforms)
        {
        // a long constant line, but not dct 3, whose result is not as simple
        if ((n > longest_reference) && ((in.first != input::constant) || (t.type == 3))) continue;
        measure<double>(t, in, n);
        measure<float>(t, in, n);
        }
    }
  results found;
  std::printf("type,lines,transform,input,worst_eps,n\n");
  for (const auto &row : table)
    {
    const worst_error &worst = row.second;
    std::printf("%s,%.2f,%zu\n", row.first.c_str(), worst.error, worst.n);
    found.check(worst.error <= limit, row.first + ": more than " + argv[1] + " epsilon");
    }
  return found.summary(code_in_use());
  }
