// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the numbers that choose between algorithms and limit sizes.
//
// They come from estimated cycles on four cores (bench/cycles.py, results/cycles.csv; the cost of
// each instruction is in plugins/costs/) and, where the size of caches matters, from a timing
// simulation (bench/gem5/, results/gem5_*.csv). None of them was measured on a board;
// docs/hardware-run-guide.md says how to do that. They change the speed of a transform, and of its
// result at most the last bits.

// Bytes of a row that a strip of columns fills when a long line is transformed as a matrix, and
// that a group of columns of an array with many rows fills. For experiments they can be set on the
// command line, for all files of a program alike: the first one to a power of two from 256 on, the
// second one to a multiple of 256.
#ifndef POCKETFFT_RVV_STRIP_BYTES
#  define POCKETFFT_RVV_STRIP_BYTES 512
#endif
#ifndef POCKETFFT_RVV_GROUP_BYTES
#  define POCKETFFT_RVV_GROUP_BYTES 512
#endif

namespace tuning
  {

// ---- one line by passes ----

// The cost of a pass with strided loads and stores, relative to one with consecutive elements
template<typename T0>
constexpr size_t strided_cost()
  {
  return sizeof(T0) == 8 ? 13 : 14;
  }
constexpr size_t consecutive_cost() { return 8; }

// Largest radix with a butterfly of its own; larger ones use radix_any
constexpr size_t max_own_radix() { return 11; }

// Rough number of cycles per leg and vector of a butterfly
inline double butterfly_cost(size_t ip)
  {
  static const double cost[max_own_radix() + 1] = {0, 0, 4, 7, 6.5, 11, 0, 15, 10, 0, 0, 22};
  return ip > max_own_radix() ? 10 + 0.9 * double(ip) : cost[ip];
  }

// ---- long lines ----

// From so many bytes on, a line of complex numbers is transformed as a matrix. With the scratch
// arrays of the passes it is then four times as large, and no longer fits a typical L2 cache.
constexpr size_t long_line_bytes() { return size_t(1) << 17; }

// The L2 cache that the scratch memory of a long line should fit, if input and output do as well;
// and how much of it the rows of one strip may take. Beyond this, strips are 256 bytes wide.
constexpr size_t small_l2_bytes() { return size_t(1) << 19; }
constexpr size_t max_strip_rows_bytes() { return size_t(1) << 16; }

// ---- lengths with a large prime factor ----

// Longest prime length that is calculated with the sums of the definition. Compared with passes and
// a convolution, the sums stop being faster at about 120 for a plan that is used many times, and at
// about 250 for one that is made for a single transform. For real numbers they take half as long.
constexpr size_t max_prime_complex() { return 180; }
constexpr size_t max_prime_real() { return 249; }

// What a convolution for n elements costs, in cycles for as many elements as a register holds.
// First a lower bound for 2^lg <= n < 2^(lg+1): if even this is too much, the search for the best
// length is left out. It has to fit butterfly_cost(). There radix 4 is the cheapest one with 6.5/2
// cycles per factor of 2, which is 13 for the two transforms of 2n elements; 38 is the least that
// comes in addition, at n = 16. Then the three multiplications besides the two transforms.
inline double min_convolution_cost(size_t lg) { return double(38 + 13 * lg); }
constexpr double convolution_product_cost() { return 8; }

// Cycles per element of the pass over real numbers for an odd length, with radix ip
inline double real_pass_cost(size_t ip) { return 5 + 0.45 * double(ip); }

// ---- lines in lock step ----

// A prime factor p costs a pass in lock step O(p) per element. Lengths with a larger one are
// transformed line by line, with Bluestein's algorithm.
constexpr size_t max_lock_step_factor() { return 128; }

// Lines that lie one after the other must be transposed before and after passes in lock step, and
// the longer a line is, the better it fills the vectors by itself. So there are limits for the
// length of such lines, and for their number: at least as many as fill one register, or two if a
// line of n real numbers fills this many registers by itself.
constexpr size_t min_lines() { return 8; }
constexpr size_t registers_of_a_long_line() { return 8; }
template<typename T0>
size_t max_real_length()
  {
  return std::max<size_t>(64, 28 * lanes_per_register<T0>());
  }
template<typename T0>
constexpr size_t max_dct_length()
  {
  return 1024 / sizeof(T0);
  }
// The same for type 4 of even length, which is a complex transform of half the length
template<typename T0>
constexpr size_t max_dct4_length()
  {
  return max_dct_length<T0>() / 2;
  }

// Real transforms of odd length and cosine and sine transforms of types 2 and 3 gain less from lock
// step than others. They need so many lines, however these lie.
constexpr size_t min_lines_for_small_gain() { return 4; }

// A vector costs the same however few lines are in it. So lines that lie side by side have to fill
// more than half a vector, and long ones that must be transposed more than three quarters of the
// lanes of all vectors that they need.
constexpr bool fill_half(size_t lines, size_t lanes) { return 2 * lines > lanes; }
constexpr bool fill_three_quarters(size_t lines, size_t lanes) { return 4 * lines > 3 * lanes; }

// ---- memory ----

constexpr size_t cache_line_bytes() { return 64; }

// Addresses at a distance of a multiple of this compete for the same set of an L1 cache. It is the
// size of one way: of 32 KiB with 8 ways, or of 64 KiB with 16.
constexpr size_t cache_way_bytes() { return 4096; }

// Scratch memory that a function has on the stack: enough for one line of 128 complex numbers of
// type double. For such lines malloc would take a good part of the time.
constexpr size_t stack_scratch_bytes() { return 4096; }

// The most scratch memory that a thread keeps for its next transform. It stays allocated until the
// thread ends.
constexpr size_t max_kept_scratch_bytes() { return size_t(1) << 20; }

// Scratch memory for the rows of a group of lines. Columns of an array may use the L2 cache,
// because only the first pass goes through all rows. The L1 cache has to hold lines that lie one
// after the other, too, and has to have room left for them.
constexpr size_t max_group_bytes_columns() { return size_t(1) << 21; }
constexpr size_t max_group_bytes_lines() { return size_t(1) << 15; }

// Up to so many rows a group of columns fills 256 bytes of a row, and all its rows fit an L1 cache
// of 64 KiB; with more rows it fills POCKETFFT_RVV_GROUP_BYTES.
constexpr size_t max_rows_of_narrow_group() { return 256; }
constexpr size_t narrow_bytes() { return 256; }

  }  // namespace tuning
