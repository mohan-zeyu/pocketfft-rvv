// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes of a complex transform with their tables.

template<typename T0>
struct complex_pass
  {
  size_t ip, l1, ido;
  bool strided;                // over a single line: see strided_is_cheaper()
  twiddle_table<T0> twiddles;  // empty in the last pass, whose ido is 1
  const T0 *roots;             // cos, sin of 2 pi j/ip if radix_any does this pass, otherwise null

  // for POCKETFFT_RVV_FOR_RADIX; scratch: complex_passes::butterfly_scratch_size() elements
  radix_any<T0> any_radix(T0 *scratch) const { return {ip, roots, scratch}; }
  };

// The passes of a transform of length n, in their order. Several threads can use them at once, also
// on cores whose vectors have another length than on the core that made the tables.
template<typename T0>
class complex_passes
  {
  private:
  size_t n, count;
  size_t largest_any;  // the largest radix that is left to radix_any, or 0
  arr<complex_pass<T0>> passes;
  arr<T0> tables;

  // elements in the tables of one pass
  static size_t twiddles_size(size_t ip, size_t ido)
    {
    return ido > 1 ? twiddle_table<T0>::size(ip - 1, ido) : 0;
    }
  static size_t roots_size(size_t ip) { return radices::needs_radix_any(ip) ? 2 * ip : 0; }

  // makes the tables of a pass at `table` and returns the end of them
  static T0 *make_tables(complex_pass<T0> &pass, T0 *table)
    {
    const size_t ip = pass.ip, ido = pass.ido;
    if (ido > 1)
      {
      pass_twiddles(table, ip * ido, 1, ip, ido);
      pass.twiddles = {table, ip - 1};
      table += twiddles_size(ip, ido);
      }
    if (radices::needs_radix_any(ip))
      {
      roots_of_unity(table, ip, ip - 1);
      pass.roots = table;
      table += roots_size(ip);
      }
    return table;
    }

  public:
  complex_passes() : n(0), count(0), largest_any(0) {}  // no passes at all

  // batch: see complex_plan
  complex_passes(const radices &factors, size_t batch)
      : n(factors.n), count(factors.count), largest_any(factors.largest_any), passes(count)
    {
    const size_t register_lanes = lanes_per_register<T0>();
    size_t size = 0, l1 = 1;
    for (size_t q = 0; q < count; ++q)
      {
      const size_t ip = factors.radix[q], ido = n / (l1 * ip);
      passes[q] = {ip, l1 * batch, ido, strided_is_cheaper<T0>(ip, l1 * batch, ido, register_lanes),
          {nullptr, ip - 1}, nullptr};
      size += twiddles_size(ip, ido) + roots_size(ip);
      l1 *= ip;
      }
    tables.resize(size);
    T0 *table = tables.data();
    for (size_t q = 0; q < count; ++q)
      table = make_tables(passes[q], table);
    }

  size_t length() const { return n; }
  size_t size() const { return count; }
  const complex_pass<T0> &operator[](size_t q) const { return passes[q]; }
  const complex_pass<T0> &last() const { return passes[count - 1]; }

  // Elements of T0 in scratch memory: for the butterflies, for the packed rows of several lines,
  // and for these rows with the butterflies behind them
  size_t butterfly_scratch_size() const { return 2 * largest_any * lanes_per_register<T0>(); }
  size_t rows_size(size_t lanes) const { return 2 * n * lanes; }
  size_t rows_scratch(size_t lanes) const { return rows_size(lanes) + butterfly_scratch_size(); }
  };
