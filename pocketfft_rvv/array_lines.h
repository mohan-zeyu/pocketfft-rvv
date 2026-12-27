// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: lines of an array that have a constant distance from each other, and
// copies of them in consecutive memory.

// Whether an address and some strides in bytes are multiples of `unit`, a power of 2
inline bool is_aligned(size_t unit, const void *address, std::initializer_list<ptrdiff_t> strides)
  {
  size_t bits = size_t(reinterpret_cast<uintptr_t>(address));
  for (ptrdiff_t stride : strides)
    bits |= size_t(stride);
  return bits % unit == 0;
  }

// ---- copies of lines ----

// Copies lines to a buffer. There, the elements of a line are consecutive, and the next line begins
// `distance` numbers further on. An element consists of N numbers; strides are in bytes. One vector
// of each line in turn, because neighbouring lines share their cache lines.
template<size_t N, typename T0>
POCKETFFT_RVV_TARGET void gather_lines(T0 *buffer, size_t distance, const T0 *lines,
    ptrdiff_t stride, ptrdiff_t line_stride, size_t length, size_t count)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < length; k += vl)
    {
    vl = R::setvl(length - k);
    const T0 *from = lines;
    T0 *to = buffer;
    for (size_t line = 0; line < count; ++line)
      {
      if (N == 1)
        R::store(to, R::load_strided(from, stride, vl), vl);
      else
        R::store_interleaved(
            to, R::load_strided(from, stride, vl), R::load_strided(from + 1, stride, vl), vl);
      from = bytes_after_v<T0>(from, line_stride);
      to += distance;
      }
    lines = bytes_after_v<T0>(lines, ptrdiff_t(vl) * stride);
    buffer += N * vl;
    }
  }

// The way back
template<size_t N, typename T0>
POCKETFFT_RVV_TARGET void scatter_lines(T0 *lines, ptrdiff_t stride, ptrdiff_t line_stride,
    const T0 *buffer, size_t distance, size_t length, size_t count)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < length; k += vl)
    {
    vl = R::setvl(length - k);
    const T0 *from = buffer;
    T0 *to = lines;
    for (size_t line = 0; line < count; ++line)
      {
      if (N == 1)
        R::store_strided(to, stride, R::load(from, vl), vl);
      else
        {
        const auto elements = R::load_interleaved(from, vl);
        R::store_strided(to, stride, R::get0(elements), vl);
        R::store_strided(to + 1, stride, R::get1(elements), vl);
        }
      from += distance;
      to = bytes_after_v<T0>(to, line_stride);
      }
    lines = bytes_after_v<T0>(lines, ptrdiff_t(vl) * stride);
    buffer += N * vl;
    }
  }

// Memory for copies of lines
template<typename T0>
struct line_buffer
  {
  arr<T0> memory;
  size_t distance = 0;  // from line to line, in numbers

  // Makes room for `count` lines of so many numbers. All calls for one buffer ask for the same.
  void reserve(size_t count, size_t numbers)
    {
    if (memory.size() != 0) return;
    distance = scratch_distance<T0>(numbers);
    memory.resize(count * distance);
    }
  T0 *line(size_t k) { return memory.data() + k * distance; }
  const T0 *line(size_t k) const { return memory.data() + k * distance; }
  };

// ---- lines of an array ----

// The type of the numbers of which an array element consists
template<typename Element>
struct number_of
  {
  using type = Element;
  };
template<typename T0>
struct number_of<cmplx<T0>>
  {
  using type = T0;
  };

// Lines of an array, with a constant distance from each other. Element is T0 or cmplx<T0>, const
// for input. Strides are in bytes; neither they nor the addresses need be multiples of sizeof(T0).
template<typename Element>
struct array_lines
  {
  using T0 = typename number_of<typename std::remove_const<Element>::type>::type;
  using T = typename std::conditional<std::is_const<Element>::value, const T0, T0>::type;
  using byte = typename std::conditional<std::is_const<Element>::value, const char, char>::type;
  static constexpr ptrdiff_t element_bytes = sizeof(Element);
  static constexpr size_t numbers = sizeof(Element) / sizeof(T0);  // in an element

  byte *first;            // element 0 of line 0
  ptrdiff_t stride;       // from element to element
  ptrdiff_t line_stride;  // from line to line
  size_t length;          // elements of a line

  // where a line begins
  T *line_address(size_t line) const
    {
    return bytes_after<T>(first, ptrdiff_t(line) * line_stride);
    }
  // where row k begins, the elements number k of all lines
  T *row_address(size_t k) const { return bytes_after<T>(first, ptrdiff_t(k) * stride); }
  // the rows begin, begin + step, begin + 2 * step, ...
  array_lines rows(size_t begin, ptrdiff_t step, size_t count) const
    {
    return {first + ptrdiff_t(begin) * stride, step * stride, line_stride, count};
    }

  // whether all numbers are at multiples of their size, as vector instructions need it
  bool aligned() const { return is_aligned(sizeof(T0), first, {stride, line_stride}); }
  bool consecutive() const { return (stride == element_bytes) && aligned(); }
  // as columns are in an array without gaps
  bool side_by_side() const { return line_stride == element_bytes; }

  // copies `count` lines, from line `begin` on, to the first lines of a buffer
  void gather(line_buffer<T0> &buffer, size_t begin, size_t count) const
    {
    T0 *const to = buffer.line(0);
    const size_t distance = buffer.distance;
    if (movable_as_double())
      gather_lines<1>(reinterpret_cast<double *>(to), distance / 2,
          reinterpret_cast<const double *>(line_address(begin)), stride, line_stride, length,
          count);
    else if (aligned())
      gather_lines<numbers>(to, distance, line_address(begin), stride, line_stride, length, count);
    else
      for (size_t line = 0; line < count; ++line)
        for (size_t k = 0; k < length; ++k)
          std::memcpy(to + line * distance + k * numbers, address(begin + line, k), element_bytes);
    }
  // and back
  void scatter(const line_buffer<T0> &buffer, size_t begin, size_t count) const
    {
    const T0 *const from = buffer.line(0);
    const size_t distance = buffer.distance;
    if (movable_as_double())
      scatter_lines<1>(reinterpret_cast<double *>(line_address(begin)), stride, line_stride,
          reinterpret_cast<const double *>(from), distance / 2, length, count);
    else if (aligned())
      scatter_lines<numbers>(
          line_address(begin), stride, line_stride, from, distance, length, count);
    else
      for (size_t line = 0; line < count; ++line)
        for (size_t k = 0; k < length; ++k)
          std::memcpy(
              address(begin + line, k), from + line * distance + k * numbers, element_bytes);
    }

  private:
  // A complex<float> at a multiple of 8 bytes, which is the rule, can be moved like one double.
  bool movable_as_double() const
    {
    return (numbers == 2) && (element_bytes == 8) && is_aligned(8, first, {stride, line_stride});
    }
  byte *address(size_t line, size_t k) const
    {
    return first + ptrdiff_t(line) * line_stride + ptrdiff_t(k) * stride;
    }
  };
