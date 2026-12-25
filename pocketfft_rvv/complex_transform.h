// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the complex transforms of one length, for a line by itself and for lines
// in lock step. The class pocketfft_c has one of these objects.

// Whether there are vector instructions for numbers of type T0
template<typename T0>
constexpr bool is_vectorized()
  {
  return std::is_same<T0, double>::value || std::is_same<T0, float>::value;
  }

// For other types, such as long double, pocketfft_c uses its scalar code.
template<typename T0, bool vectorized = is_vectorized<T0>()>
class complex_transform
  {
  public:
  explicit complex_transform(size_t) {}
  bool available() const { return false; }
  void exec(cmplx<T0> *, T0, bool) const {}
  };

template<typename T0>
class complex_transform<T0, true>
  {
  private:
  size_t n;
  complex_line_plan<T0> line;                // empty if the CPU has no V
  made_on_first_use<complex_plan<T0>> rows;  // for lines in lock step, if `line` has no such plan

  // Not inline, because it is rarely needed and the radices take a large stack frame.
  POCKETFFT_NOINLINE const complex_plan<T0> *make_rows_plan() const
    {
    if (radices(n).top > tuning::max_lock_step_factor()) return nullptr;
    return &rows.get([this]() { return new complex_plan<T0>(n, 1, true); });
    }

  public:
  explicit complex_transform(size_t length) : n(length), line(enabled() ? n : 0) {}

  // False: pocketfft_c has to use its scalar code, and nothing else here may be called.
  bool available() const { return !line.empty(); }

  const complex_line_plan<T0> &line_plan() const { return line; }

  // The plan for lines in lock step. Null: a prime factor of the length is too large for passes,
  // and the lines have to be transformed one by one.
  const complex_plan<T0> *rows_plan() const
    {
    if (line.rows_plan() != nullptr) return line.rows_plan();
    if (rows.if_made() != nullptr) return rows.if_made();
    return make_rows_plan();
    }

  // One line, in place
  void exec(cmplx<T0> *c, T0 fct, bool fwd) const
    {
    if (n == 1)
      {
      c->r *= fct;
      c->i *= fct;
      return;
      }
    scratch_memory<T0> memory;
    T0 *const scratch = memory.get(line.scratch_size());
    line.transform({&c->r, nullptr, nullptr}, &c->r, fct, fwd, scratch);
    }
  };
