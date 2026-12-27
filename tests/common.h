// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// common.h - what the test programs share: random numbers, strides, errors, and the line that every
// program ends with.

#ifndef POCKETFFT_RVV_TESTS_COMMON_H
#define POCKETFFT_RVV_TESTS_COMMON_H

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace test
  {

using std::ptrdiff_t;
using std::size_t;
typedef std::vector<size_t> shape;
typedef std::vector<ptrdiff_t> strides;
typedef std::initializer_list<size_t> sizes;  // for loops over given numbers

inline size_t product(const shape &s)
  {
  size_t result = 1;
  for (const size_t n : s)
    result *= n;
  return result;
  }

// The strides, in bytes, of an array without gaps. Its last axis is the fastest one.
inline strides contiguous(const shape &s, size_t element_bytes)
  {
  strides result(s.size());
  size_t stride = element_bytes;
  for (size_t axis = s.size(); axis-- > 0;)
    {
    result[axis] = ptrdiff_t(stride);
    stride *= s[axis];
    }
  return result;
  }

// A linear congruential generator, so that every machine gets the same numbers
class random_numbers
  {
  std::uint64_t state;

  std::uint64_t next()
    {
    state = state * 6364136223846793005u + 1442695040888963407u;
    return state;
    }

  public:
  // The multiplication spreads neighbouring seeds.
  explicit random_numbers(std::uint64_t seed) : state(seed * 0x9E3779B97F4A7C15u + 1) {}

  // 0 to n-1. The lowest bits of the generator repeat after few numbers and are left out.
  size_t below(size_t n) { return size_t((next() >> 20) % n); }

  // -1 to 1, with 53 random bits
  double uniform() { return double(next() >> 11) / double(std::uint64_t(1) << 52) - 1; }

  template<typename T>
  std::vector<T> numbers(size_t count)
    {
    std::vector<T> result(count);
    for (T &x : result)
      x = T(uniform());
    return result;
    }
  };

// sqrt(sum (a - b)^2 / sum b^2). A complex number counts as two real ones.
template<typename A, typename B>
double relative_rms_error(const A *a, const B *b, size_t count)
  {
  typedef decltype(A() + B() + 1.0) wide;
  wide error = 0, norm = 0;
  for (size_t i = 0; i < count; ++i)
    {
    const wide difference = wide(a[i]) - wide(b[i]);
    error += difference * difference;
    norm += wide(b[i]) * wide(b[i]);
    }
  return double(std::sqrt(norm > 0 ? error / norm : error));
  }

// Counts the checks of a program and remembers the largest error for each type.
class results
  {
  size_t checks = 0, failed = 0;
  double largest_double = -1, largest_float = -1;  // -1: no error was measured

  public:
  // One check. Says what was checked if it has failed.
  bool check(bool ok, const std::string &what)
    {
    ++checks;
    if (ok) return true;
    ++failed;
    std::printf("FAILED %s\n", what.c_str());
    return false;
    }

  // One check of an error that must not be above a limit. An error that is not a number is.
  template<typename T>
  bool check_error(double error, double limit, const std::string &what)
    {
    double &largest = sizeof(T) == sizeof(double) ? largest_double : largest_float;
    largest = std::max(largest, error);
    char numbers[80];
    std::snprintf(numbers, sizeof(numbers), ": error %.3g, limit %.3g", error, limit);
    return check(error <= limit, what + numbers);
    }

  // The last line of every test program, which tests/run.py reads. An error that was not measured
  // is a minus sign. code: which code the transforms used, see engine.h.
  // Returns the exit status of the program. It is a failure if nothing was checked.
  int summary(const char *code) const
    {
    std::printf("SUMMARY checks=%zu failed=%zu", checks, failed);
    print_largest("double", largest_double);
    print_largest("float", largest_float);
    std::printf(" code=%s\n", code);
    return (failed > 0) || (checks == 0) ? 1 : 0;
    }

  private:
  static void print_largest(const char *type, double error)
    {
    if (error < 0)
      std::printf(" %s=-", type);
    else
      std::printf(" %s=%.3g", type, error);
    }
  };

template<typename T>
const char *type_name()
  {
  return sizeof(T) == sizeof(double) ? "double" : "float";
  }

  }  // namespace test

#endif
