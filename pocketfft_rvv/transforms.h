// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: what the classes pocketfft_c and pocketfft_r use.

// ---- plans for the classes pocketfft_c and pocketfft_r ----

template<typename P>
class made_on_first_use  // built by the first thread that needs it
  {
  private:
  mutable std::atomic<P *> p;

  public:
  made_on_first_use() : p(nullptr) {}
  made_on_first_use(made_on_first_use &&o) noexcept : p(o.p.exchange(nullptr)) {}
  made_on_first_use &operator=(made_on_first_use &&o) noexcept
    {
    delete p.exchange(o.p.exchange(nullptr));
    return *this;
    }
  ~made_on_first_use() { delete p.load(); }
  template<typename Make>
  const P &get(const Make &make) const
    {
    P *q = p.load(std::memory_order_acquire);
    if (q == nullptr)
      {
      std::unique_ptr<P> f(make());
      if (p.compare_exchange_strong(q, f.get(), std::memory_order_acq_rel)) q = f.release();
      }
    return *q;
    }
  };
// The general templates are for types without an RVV version, such as long double.
template<typename T0>
struct complex_transform
  {
  explicit complex_transform(size_t) {}
  bool available() const { return false; }
  template<typename T>
  void exec(cmplx<T> *, T0, bool) const
    {
    }
  };
template<typename T0>
struct real_transform
  {
  explicit real_transform(size_t) {}
  bool available() const { return false; }
  template<typename T>
  void exec(T *, T0, bool) const
    {
    }
  };
template<typename T0>
class complex_transform_fp
  {
  private:
  size_t n;
  complex_line_plan<T0> one;
  made_on_first_use<complex_plan<T0>> many;

  public:
  explicit complex_transform_fp(size_t len) : n(len), one(enabled() ? n : 0) {}
  bool available() const { return !one.empty(); }  // false: use scalar code
  const complex_line_plan<T0> &line_plan() const { return one; }
  // lines side by side; null: do them one by one
  const complex_plan<T0> *rows_plan() const
    {
    if (one.rows_plan()) return one.rows_plan();
    return radices(n).top > tuning::max_lock_step_factor()
        ? nullptr
        : &many.get([this]() { return new complex_plan<T0>(n, 1, true); });
    }
  void exec(cmplx<T0> *c, T0 fct, bool fwd) const
    {
    if (n == 1)
      {
      c->r *= fct;
      c->i *= fct;
      return;
      }
    scratch_memory<T0> s;
    one.transform({&c->r, nullptr, nullptr}, &c->r, fct, fwd, s.get(one.scratch_size()));
    }
  };

// Lines one after the other must be transposed for passes in lock step, and the longer they are the
// better they fill vectors themselves: from how many lines of n real numbers on does lock step pay?
// 0: never
template<typename T0>
size_t min_lines_for_lock_step(size_t n, size_t longest)
  {
  const size_t v = lanes_per_register<T0>();
  if (n > longest) return 0;
  return std::max(tuning::min_lines(), n > tuning::registers_of_a_long_line() * v ? 2 * v : v);
  }

template<typename T0>
class real_transform_fp
  {
  private:
  size_t n;
  std::unique_ptr<real_even_plan<T0>> even;
  std::unique_ptr<real_odd_plan<T0>> odd;
  std::unique_ptr<prime_plan<T0>> prime;
  std::unique_ptr<complex_line_plan<T0>> full;  // at most one of them
  made_on_first_use<real_even_plan<T0>> even_rows;
  made_on_first_use<real_odd_plan<T0>> odd_rows;  // if that one cannot do rows
  bool few;  // up to 5 points, by formulas: vectors would hold one or two numbers

  static constexpr T0 c1()
    {
    return T0(0.3090169943749474241022934171828191L);
    }  // cos and sin of 2*pi/5 and 4*pi/5
  static constexpr T0 s1() { return T0(0.9510565162951535721164393333793821L); }
  static constexpr T0 c2() { return T0(-0.8090169943749474241022934171828191L); }
  static constexpr T0 s2() { return T0(0.5877852522924731291687059546390728L); }
  static constexpr T0 s3() { return T0(0.8660254037844386467637231707529362L); }  // sin(2*pi/3)
  void few_forward(const T0 *in, T0 *x, T0 &x0, T0 &xm, T0 f, bool cj) const
    {
    const T0 g = cj ? -f : f, a = in[0], b = n > 1 ? in[1] : T0(0), c = n > 2 ? in[2] : T0(0),
             d = n > 3 ? in[3] : T0(0), e = n > 4 ? in[4] : T0(0);
    if (n == 1)
      x0 = a * f;
    else if (n == 2)
      {
      x0 = (a + b) * f;
      xm = (a - b) * f;
      }
    else if (n == 3)
      {
      const T0 p = b + c;
      x0 = (a + p) * f;
      x[2] = (a - T0(0.5) * p) * f;
      x[3] = s3() * (c - b) * g;
      }
    else if (n == 4)
      {
      const T0 p = a + c, q = b + d;
      x0 = (p + q) * f;
      xm = (p - q) * f;
      x[2] = (a - c) * f;
      x[3] = (d - b) * g;
      }
    else
      {
      const T0 p = b + e, q = c + d, u = e - b, v = d - c;
      x0 = (a + p + q) * f;
      x[2] = (a + c1() * p + c2() * q) * f;
      x[3] = (s1() * u + s2() * v) * g;
      x[4] = (a + c2() * p + c1() * q) * f;
      x[5] = (s2() * u - s1() * v) * g;
      }
    }
  void few_backward(const T0 *x, T0 x0, T0 xm, T0 *out, T0 f, bool cj) const
    {
    const T0 r = n > 2 ? 2 * x[2] : T0(0), i = n > 2 ? (cj ? -2 : 2) * x[3] : T0(0);
    if (n == 1)
      out[0] = x0 * f;
    else if (n == 2)
      {
      out[0] = (x0 + xm) * f;
      out[1] = (x0 - xm) * f;
      }
    else if (n == 3)
      {
      const T0 p = x0 - T0(0.5) * r, q = s3() * i;
      out[0] = (x0 + r) * f;
      out[1] = (p - q) * f;
      out[2] = (p + q) * f;
      }
    else if (n == 4)
      {
      const T0 p = x0 + xm, q = x0 - xm;
      out[0] = (p + r) * f;
      out[1] = (q - i) * f;
      out[2] = (p - r) * f;
      out[3] = (q + i) * f;
      }
    else
      {
      const T0 r2 = 2 * x[4], i2 = (cj ? -2 : 2) * x[5];
      const T0 p = x0 + c1() * r + c2() * r2, u = s1() * i + s2() * i2,
               q = x0 + c2() * r + c1() * r2, v = s2() * i - s1() * i2;
      out[0] = (x0 + r + r2) * f;
      out[1] = (p - u) * f;
      out[2] = (q - v) * f;
      out[3] = (q + v) * f;
      out[4] = (p + u) * f;
      }
    }

  public:
  explicit real_transform_fp(size_t len) : n(len), few(enabled() && (len <= 5))
    {
    if (few || !enabled()) return;
    if ((n & 1) == 0)
      {
      even.reset(new real_even_plan<T0>(n, true));
      return;
      }
    const radices f(n);
    const size_t p = f.f[0];  // the largest prime factor
    // up to 11, a butterfly of the complex transform is faster than the sums
    if ((p == n) && (n <= tuning::max_prime_real()))
      {
      if (f.top == 0)
        full.reset(new complex_line_plan<T0>(n));
      else
        prime.reset(new prime_plan<T0>(n));
      return;
      }
    // a radix costs half as much in the real pass as in a complex transform
    const size_t conv = f.top == 0
        ? 0
        : bluestein_plan<T0>::conv_length(n,
              p == n ? std::numeric_limits<double>::max()
                     : double(n) * tuning::real_pass_cost(p) +
                      complex_plan<T0>::line_cost(n / p, radices(n / p), (p + 1) / 2));
    if (conv == 0)
      odd.reset(new real_odd_plan<T0>(n, p));
    else
      full.reset(new complex_line_plan<T0>(n, conv));
    }
  bool available() const { return few || even || odd || prime || full; }  // false: use scalar code
  // see there; the sums of a prime length fill the vectors with one line
  size_t min_lines(size_t longest) const
    {
    return prime ? 0 : min_lines_for_lock_step<T0>(n, longest);
    }
  // f(plan) with the plan that does lines side by side; false: there is none
  template<typename F>
  bool with_rows_plan(const F &f) const
    {
    const radices r(n);
    if (r.top > tuning::max_lock_step_factor()) return false;
    if (n & 1)
      f(odd ? *odd : odd_rows.get([&]() { return new real_odd_plan<T0>(n, r.f[0]); }));
    else
      f((even && even->rows_plan())
              ? *even
              : even_rows.get([this]() { return new real_even_plan<T0>(n, false); }));
    return true;
    }
  // Single lines, between consecutive real numbers and an interleaved spectrum without its real
  // elements: X[k] at x+2*k for 0 < k < n/2, X[0] in x0, X[n/2] of an even length in xm. x and the
  // real numbers may overlap.
  size_t scratch_size() const
    {
    return few  ? 1
        : even  ? even->scratch_size()
        : odd   ? odd->scratch_size()
        : prime ? prime->scratch_size()
                : full->scratch_size();
    }
  void forward(const T0 *in, T0 *x, T0 &x0, T0 &xm, T0 fct, bool cj, T0 *s) const
    {
    if (few)
      {
      few_forward(in, x, x0, xm, fct, cj);
      return;
      }
    if (even)
      {
      even->forward(in, x, x0, xm, fct, cj, s);
      return;
      }
    if (odd)
      {
      odd->forward(in, x, x0, fct, cj, s);
      return;
      }
    if (prime)
      {
      prime->forward(in, x, x0, fct, cj, s);
      return;
      }
    T0 *si = s + full->im_distance();
    for (size_t k = 0; k < n; ++k)
      {
      s[k] = in[k];
      si[k] = T0(0);
      }
    const T0 *z = full->transform({nullptr, s, si}, nullptr, T0(1), !cj, s),
             *zi = z + full->im_distance();
    x0 = z[0] * fct;
    for (size_t k = 1; 2 * k < n; ++k)
      {
      x[2 * k] = z[k] * fct;
      x[2 * k + 1] = zi[k] * fct;
      }
    }
  void backward(const T0 *x, T0 x0, T0 xm, T0 *out, T0 fct, bool cj, T0 *s) const
    {
    if (few)
      {
      few_backward(x, x0, xm, out, fct, cj);
      return;
      }
    if (even)
      {
      even->backward(x, x0, xm, out, fct, cj, s);
      return;
      }
    if (odd)
      {
      odd->backward(x, x0, out, fct, cj, s);
      return;
      }
    if (prime)
      {
      prime->backward(x, x0, out, fct, cj, s);
      return;
      }
    T0 *si = s + full->im_distance();
    s[0] = x0;
    si[0] = T0(0);
    for (size_t k = 1; 2 * k < n; ++k)
      {
      s[k] = s[n - k] = x[2 * k];
      si[k] = x[2 * k + 1];
      si[n - k] = -x[2 * k + 1];
      }
    const T0 *z = full->transform({nullptr, s, si}, nullptr, T0(1), cj, s);
    for (size_t k = 0; k < n; ++k)
      out[k] = z[k] * fct;
    }
  // FFTPACK's order: X[0], re X[1], im X[1], re X[2], ..., in place
  void exec(T0 *c, T0 fct, bool r2hc) const
    {
    scratch_memory<T0> mem;
    T0 *const s = mem.get(scratch_size());
    T0 xm = T0(0);
    if (r2hc)
      {
      T0 x0;
      forward(c, c - 1, x0, xm, fct, false, s);
      c[0] = x0;
      if ((n & 1) == 0) c[n - 1] = xm;
      }
    else
      backward(c - 1, c[0], ((n & 1) == 0) ? c[n - 1] : T0(0), c, fct, false, s);
    }
  };

template<>
struct complex_transform<double> : complex_transform_fp<double>
  {
  using complex_transform_fp<double>::complex_transform_fp;
  };
template<>
struct complex_transform<float> : complex_transform_fp<float>
  {
  using complex_transform_fp<float>::complex_transform_fp;
  };
template<>
struct real_transform<double> : real_transform_fp<double>
  {
  using real_transform_fp<double>::real_transform_fp;
  };
template<>
struct real_transform<float> : real_transform_fp<float>
  {
  using real_transform_fp<float>::real_transform_fp;
  };
