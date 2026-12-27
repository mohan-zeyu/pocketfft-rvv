// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// nd_check.cpp - transforms of arrays: every public function on random shapes, axes and memory
// layouts, against the scalar code in double precision.
//
//   nd_check [cases] [seed]
//
// A layout is contiguous, padded, in any order of the axes, with negative strides, with strides
// that are odd multiples of an element or no multiple of it (columns of packed records), with a
// stride of 0 (an input that repeats itself), or at an address without any alignment. Where the
// interface allows it, some transforms work in place.
//
// Besides the numbers, this checks that
//  - no byte outside of the output changes;
//  - no line influences another one;
//  - the result does not depend on the number of threads if each has a vector full of lines;
//  - no vector access is misaligned (aligned_access.h).
#include "aligned_access.h"
#include "pocketfft_hdronly.h"

#include "common.h"
#include "engine.h"
#include "transform.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

namespace
  {

using namespace test;

random_numbers rng(1);
results found;

template<typename T>
constexpr double limit()
  {
  return sizeof(T) == sizeof(double) ? 4e-15 : 2e-6;
  }

shape random_order(size_t count)
  {
  shape order(count);
  std::iota(order.begin(), order.end(), size_t(0));
  for (size_t i = count; i > 1; --i)
    std::swap(order[i - 1], order[rng.below(i)]);
  return order;
  }

// ---- arrays in memory ----

// Where the elements of an array are: strides in bytes, the offset of the first element, and the
// number of bytes around all of them
struct layout
  {
  strides step;
  size_t offset, bytes;
  std::string name;
  };

layout plain_layout(const shape &size, size_t element_bytes)
  {
  return {contiguous(size, element_bytes), 0, product(size) * element_bytes, "contiguous"};
  }

// The same some bytes further on
layout moved(layout l, size_t bytes)
  {
  l.offset += bytes;
  l.bytes += bytes;
  l.name += " misaligned";
  return l;
  }

layout random_layout(const shape &size, size_t element_bytes)
  {
  enum
    {
    contiguous_axes,
    reversed_axes,
    mixed_axes,
    spaced_elements,
    negative_strides
    };
  static const char *const names[] = {"contiguous", "reversed", "mixed", "spaced", "negative"};
  const size_t style = rng.below(5), axes = size.size();
  // half an element, as between the complex numbers of records that also hold a real one, or less
  const auto odd_gap = [&] { return rng.below(2) ? element_bytes / 2 : 1 + rng.below(15); };

  shape order(axes);  // the last one is the fastest axis
  std::iota(order.begin(), order.end(), size_t(0));
  if (style == reversed_axes) std::reverse(order.begin(), order.end());
  if (style == mixed_axes) order = random_order(axes);

  layout result{strides(axes), 0, 0, names[style]};
  size_t stride = element_bytes;
  if (style == spaced_elements)
    {
    stride *= 1 + rng.below(3);
    if (rng.below(4) == 0) stride += odd_gap();
    }
  for (size_t i = axes; i-- > 0;)
    {
    const size_t axis = order[i];
    const bool negative = (style == negative_strides) && rng.below(2);
    result.step[axis] = negative ? -ptrdiff_t(stride) : ptrdiff_t(stride);
    if (negative) result.offset += stride * (size[axis] - 1);
    const bool padded = style >= mixed_axes;
    stride *= size[axis] + (padded ? rng.below(3) : 0);
    if (padded && (rng.below(8) == 0)) stride += odd_gap();
    }
  result.bytes = stride;
  return rng.below(6) == 0 ? moved(result, 1 + rng.below(15)) : result;
  }

// Lets an input repeat itself along one axis, as broadcast arrays do.
void repeat_one_axis(layout &l)
  {
  ptrdiff_t &stride = l.step[rng.below(l.step.size())];
  if (stride <= 0) return;
  stride = 0;
  l.name += " repeated";
  }

// An array in memory. What lies between its elements holds a pattern, so that a write to it shows.
class array
  {
  static constexpr char pattern = 0x5a;
  const layout where;
  const shape size;
  const size_t element_bytes;
  std::vector<char> memory;

  // f(byte offset) for all elements, the last axis first
  template<typename F>
  void for_each_element(F f) const
    {
    shape position(size.size(), 0);
    for (size_t i = product(size); i > 0; --i)
      {
      ptrdiff_t offset = ptrdiff_t(where.offset);
      for (size_t axis = 0; axis < size.size(); ++axis)
        offset += ptrdiff_t(position[axis]) * where.step[axis];
      f(size_t(offset));
      for (size_t axis = size.size(); axis-- > 0;)
        {
        if (++position[axis] < size[axis]) break;
        position[axis] = 0;
        }
      }
    }

  public:
  array(const layout &l, const shape &s, size_t bytes)
      : where(l), size(s), element_bytes(bytes), memory(l.bytes, pattern)
    {
    }

  char *first() { return memory.data() + where.offset; }
  const strides &step() const { return where.step; }

  template<typename T>
  void write(const std::vector<T> &numbers)
    {
    const char *from = reinterpret_cast<const char *>(numbers.data());
    for_each_element(
        [&](size_t offset)
        {
          std::memcpy(&memory[offset], from, element_bytes);
          from += element_bytes;
        });
    }

  template<typename T>
  std::vector<T> read() const
    {
    std::vector<T> numbers(product(size) * element_bytes / sizeof(T));
    char *to = reinterpret_cast<char *>(numbers.data());
    for_each_element(
        [&](size_t offset)
        {
          std::memcpy(to, &memory[offset], element_bytes);
          to += element_bytes;
        });
    return numbers;
    }

  // The bytes between and around the elements that have changed
  size_t changed_gaps() const
    {
    std::vector<bool> element(memory.size());
    for_each_element([&](size_t offset)
        { std::fill_n(element.begin() + ptrdiff_t(offset), element_bytes, true); });
    size_t changed = 0;
    for (size_t i = 0; i < memory.size(); ++i)
      changed += !element[i] && (memory[i] != pattern);
    return changed;
    }
  };

// ---- one transform against the scalar code ----

// X[0] and X[n/2] of real numbers are real. Their imaginary part has to be +0: with -0 the phase of
// a negative number would be -pi instead of pi. Only for transforms along one axis.
template<typename T>
void check_signs_of_zeros(
    const transform &t, const std::vector<T> &spectrum, const std::string &what)
  {
  const size_t axis = t.axes[0], n = t.size[axis];
  size_t inner = 1, negative = 0;
  for (size_t a = axis + 1; a < t.size.size(); ++a)
    inner *= t.size[a];
  for (size_t i = 0; i < spectrum.size() / 2; ++i)
    {
    const size_t k = i / inner % (n / 2 + 1);
    if ((k == 0) || (2 * k == n)) negative += std::signbit(spectrum[2 * i + 1]);
    }
  found.check(negative == 0, what + ": negative zeros");
  }

template<typename T>
void check(const transform &t, const layout &in, const layout &out, bool in_place)
  {
  const std::string what = std::string(type_name<T>()) + " " + t.description() + " in " + in.name +
      " out " + (in_place ? "in place" : out.name);
  array x(in, t.input_shape(), t.input_numbers() * sizeof(T));
  array y(out, t.output_shape(), t.output_numbers() * sizeof(T));
  x.write(rng.numbers<T>(product(t.input_shape()) * t.input_numbers()));
  const std::vector<T> input = x.read<T>();  // an input that repeats itself holds fewer
  array &result = in_place ? x : y;

  apply<T>(t, x.step(), result.step(), x.first(), result.first());

  const std::vector<T> got = result.read<T>();
  const std::vector<double> want = reference(t, {input.begin(), input.end()});
  found.check_error<T>(relative_rms_error(got.data(), want.data(), want.size()), limit<T>(), what);
  const size_t changed = result.changed_gaps();
  if (changed > 0)
    found.check(false, what + ": wrote " + std::to_string(changed) + " bytes outside");
  if ((t.what == kind::r2c) && (t.axes.size() == 1)) check_signs_of_zeros(t, got, what);
  }

shape random_size(size_t longest)
  {
  const size_t axes = 1 + rng.below(4), long_axis = rng.below(axes), most_elements = 20000;
  shape size;
  for (size_t axis = 0; axis < axes; ++axis)
    {
    const size_t most =
        axis == long_axis ? (rng.below(3) == 0 ? longest : 40) : (rng.below(2) == 0 ? 20 : 4);
    size_t n = 1 + rng.below(most);
    if (product(size) * n > most_elements) n = 1 + rng.below(3);
    size.push_back(n);
    }
  return size;
  }

transform random_transform(size_t longest)
  {
  static const kind kinds[] = {kind::c2c, kind::c2c, kind::c2c, kind::r2c, kind::r2c, kind::c2r,
      kind::c2r, kind::dct, kind::dct, kind::dst, kind::dst, kind::fftpack, kind::hartley,
      kind::fht};
  transform t;
  t.what = kinds[rng.below(sizeof(kinds) / sizeof(kinds[0]))];
  t.size = random_size(longest);
  t.axes = random_order(t.size.size());
  t.axes.resize(1 + rng.below(t.size.size()));
  t.forward = rng.below(2);
  t.factor = (rng.below(2) ? 1. : 0.125 * double(1 + rng.below(7))) * (rng.below(6) ? 1 : -1);
  t.type = 1 + int(rng.below(4));
  t.ortho = rng.below(2);
  t.to_half = rng.below(2);
  if (rng.below(6) == 0) t.threads = 2 + rng.below(7);  // often more than vectors of lines
  if ((t.what == kind::dct) && (t.type == 1))           // needs two points or more
    for (const size_t axis : t.axes)
      if (t.size[axis] < 2) t.type = 2;
  return t;
  }

template<typename T>
void check_random_transform(size_t longest)
  {
  const transform t = random_transform(longest);
  layout in = random_layout(t.input_shape(), t.input_numbers() * sizeof(T));
  const layout out = random_layout(t.output_shape(), t.output_numbers() * sizeof(T));
  const bool in_place = (t.from_complex() == t.to_complex()) && (rng.below(3) == 0);
  if (!in_place && (rng.below(5) == 0)) repeat_one_axis(in);
  check<T>(t, in, out, in_place);
  }

// Arrays of two axes without gaps, for what random shapes hit too rarely
template<typename T>
void check_plain_transform(kind what, const shape &size, size_t axis, double factor, size_t threads)
  {
  transform t;
  t.what = what;
  t.size = size;
  t.axes = {axis};
  t.forward = what != kind::c2r;
  t.factor = factor;
  t.threads = threads;
  check<T>(t, plain_layout(t.input_shape(), t.input_numbers() * sizeof(T)),
      plain_layout(t.output_shape(), t.output_numbers() * sizeof(T)), what == kind::c2c);
  }

template<typename T>
void check_plain_transforms()
  {
  for (const kind what : {kind::c2c, kind::r2c, kind::c2r})
    {
    for (const size_t n : sizes{1, 2, 3, 4, 5})
      for (const size_t lines : sizes{1, 6})
        check_plain_transform<T>(what, {n, lines}, 0, -0.75, 1);
    // single lines whose passes need all of their scratch memory, and two that need a convolution:
    // 257, and 514 with at least 1,026 elements, a little more than a power of two
    for (const size_t n : sizes{65, 77, 99, 117, 143, 257, 514, 1001})
      check_plain_transform<T>(what, {1, n}, 1, 1, 1);
    // columns with fewer vectors of lines than threads, which still share them: each thread has
    // more than half a vector (upstream gives short lines fewer threads)
    for (const size_t threads : sizes{3, 4, 5})
      check_plain_transform<T>(what, {1000, threads * lanes<T>() / 2 + 1}, 0, 1, threads);
    // several groups of columns of different width, the last one narrow; for real numbers, 315
    // leaves blocks of 45, whose results are not in natural order
    for (const size_t n : sizes{100, 300, 315, 600})
      check_plain_transform<T>(what, {n, 131}, 0, 1, 1);
    // several long columns in lock step, which cannot use the plan of a long line that is alone
    const size_t n = shortest_long_line<T>() * (what == kind::c2c ? 1 : 2);
    check_plain_transform<T>(what, {n, lanes<T>()}, 0, 1, 1);
    }
  }

// Transforms from real to real numbers: columns in lock step, and one line at an address between
// two numbers, which must not be transformed where it is
template<typename T>
void check_real_transforms()
  {
  for (const kind what : {kind::dct, kind::dst, kind::fftpack, kind::hartley, kind::fht})
    for (int type = 1; type <= ((what == kind::dct) || (what == kind::dst) ? 4 : 1); ++type)
      for (const bool option : {false, true})
        for (const size_t n : sizes{9, 16})
          {
          transform t;
          t.what = what;
          t.type = type;
          t.ortho = t.to_half = option;
          t.axes = {0};
          t.size = {n, lanes<T>()};
          const layout columns = plain_layout(t.size, sizeof(T));
          check<T>(t, columns, columns, false);
          t.size = {n};
          const layout line = moved(plain_layout(t.size, sizeof(T)), sizeof(T) / 2);
          check<T>(t, line, line, false);
          }
  }

// ---- independence of lines and of threads ----

// Transforms of `lines` lines of n points: side by side, or one after another
transform lines_of(kind what, size_t n, size_t lines, bool side_by_side)
  {
  transform t;
  t.what = what;
  t.size = side_by_side ? shape{n, lines} : shape{lines, n};
  t.axes = {size_t(side_by_side ? 0 : 1)};
  t.forward = what != kind::c2r;
  return t;
  }

// Calls f(index of the element) for the elements of one line.
template<typename F>
void for_each_in_line(const shape &size, size_t axis, size_t line, F f)
  {
  for (size_t k = 0; k < size[axis]; ++k)
    f(axis == 0 ? k * size[1] + line : line * size[1] + k);
  }

// A line full of NaN next to the others must not change a single bit of their results.
template<typename T>
void check_isolation(size_t longest)
  {
  static const kind kinds[] = {kind::c2c, kind::r2c, kind::c2r};
  const size_t n = 2 + rng.below(longest), lines = 2 + rng.below(40), bad = rng.below(lines);
  transform t = lines_of(kinds[rng.below(3)], n, lines, rng.below(2));
  t.forward = rng.below(2);
  const size_t axis = t.axes[0], in = t.input_numbers(), out = t.output_numbers();

  std::vector<T> x = rng.numbers<T>(product(t.input_shape()) * in);
  const std::vector<T> clean = apply<T>(t, x);
  for_each_in_line(t.input_shape(), axis, bad,
      [&](size_t i) { std::fill_n(&x[i * in], in, std::numeric_limits<T>::quiet_NaN()); });
  const std::vector<T> disturbed = apply<T>(t, x);

  size_t changed = 0;
  for (size_t line = 0; line < lines; ++line)
    if (line != bad)
      for_each_in_line(t.output_shape(), axis, line, [&](size_t i)
          { changed += std::memcmp(&clean[i * out], &disturbed[i * out], out * sizeof(T)) != 0; });
  found.check(changed == 0,
      std::string(type_name<T>()) + " " + t.description() + ": NaN in line " + std::to_string(bad) +
          " changed " + std::to_string(changed) + " elements of others");
  }

// The same bits from any number of threads that is not above the number of vectors of lines
template<typename T>
void check_threads(transform t)
  {
  const size_t lines = t.size[1 - t.axes[0]];
  const std::vector<T> x = rng.numbers<T>(product(t.input_shape()) * t.input_numbers());
  const std::vector<T> one_thread = apply<T>(t, x);
  for (t.threads = 2; (t.threads <= 5) && (t.threads * lanes<T>() <= lines); ++t.threads)
    {
    const std::vector<T> y = apply<T>(t, x);
    found.check(std::memcmp(y.data(), one_thread.data(), y.size() * sizeof(T)) == 0,
        std::string(type_name<T>()) + " " + t.description() + ": other bits than one thread");
    }
  }

template<typename T>
void check_threads_of_random_transform(size_t longest)
  {
  static const kind kinds[] = {kind::c2c, kind::r2c, kind::c2r, kind::dct, kind::dst};
  const size_t n = 1 + rng.below(rng.below(3) == 0 ? longest : 40);
  const size_t lines = 5 * lanes<T>() + rng.below(3 * lanes<T>() + 20);
  transform t = lines_of(kinds[rng.below(5)], n, lines, rng.below(2));
  t.type = n > 1 ? 1 + int(rng.below(4)) : 2;
  check_threads<T>(t);
  }

// One line of prime length and lines in lock step give other last bits. So all threads have to
// choose the same way, however few lines each of them gets.
template<typename T>
void check_threads_of_prime_lengths()
  {
  const size_t v = lanes<T>();
  for (const size_t n : sizes{13, 31, 127})
    for (const size_t lines : sizes{2 * v + 1, 3 * v + 1, 5 * v})
      for (const kind what : {kind::c2c, kind::r2c})
        check_threads<T>(lines_of(what, n, lines, false));
  }

// ---- alignment ----

#ifdef POCKETFFT_RVV

// Every kind of vector access that the engine has, at an address between two numbers
template<typename T, size_t LMUL>
#  ifndef __riscv_vector
__attribute__((target("arch=+v")))
#  endif
void make_misaligned_accesses()
  {
  typedef pocketfft::detail::rvv::vector_ops<T, LMUL> R;
  alignas(8) T room[8] = {};
  T *const p = reinterpret_cast<T *>(reinterpret_cast<char *>(room) + sizeof(T) / 2);
  const ptrdiff_t stride = 2 * ptrdiff_t(sizeof(T));
  R::store(p, R::load(p, 1), 1);
  R::store_strided(p, stride, R::load_strided(p, stride, 1), 1);
  const typename R::vec2 pair = R::load_interleaved(p, 1);
  R::store_interleaved(p, R::get0(pair), R::get1(pair), 1);
  }

// No access so far was misaligned, and those above would have been noticed.
void check_alignment()
  {
  if (!pocketfft::detail::rvv::enabled()) return;
  found.check(
      misaligned_accesses == 0, std::to_string(misaligned_accesses) + " misaligned accesses");
  misaligned_accesses = 0;
  make_misaligned_accesses<double, 1>();
  make_misaligned_accesses<double, 2>();
  make_misaligned_accesses<float, 1>();
  make_misaligned_accesses<float, 2>();
  found.check(misaligned_accesses == 4 * 6,
      "only " + std::to_string(misaligned_accesses) + " of 24 misaligned accesses were noticed");
  }

#else
void check_alignment() {}
#endif

  }  // namespace

int main(int argc, char **argv)
  {
  const size_t cases = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 400;
  rng = random_numbers(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  for (size_t i = 0; i < cases; ++i)
    {
    const size_t longest = (i % 64 < 2) ? 6000 : (i % 8 < 2) ? 600 : 130;
    switch (i % 32)
      {
    case 7:
    case 23: check_isolation<double>(longest); break;
    case 8:
    case 24: check_isolation<float>(longest); break;
    case 3: check_threads_of_random_transform<double>(longest); break;
    case 4: check_threads_of_random_transform<float>(longest); break;
    default:
      if (i % 2)
        check_random_transform<double>(longest);
      else
        check_random_transform<float>(longest);
      }
    }
  check_threads_of_prime_lengths<double>();
  check_threads_of_prime_lengths<float>();
  check_plain_transforms<double>();
  check_plain_transforms<float>();
  check_real_transforms<double>();
  check_real_transforms<float>();
  check_alignment();
  return found.summary(code_in_use());
  }
