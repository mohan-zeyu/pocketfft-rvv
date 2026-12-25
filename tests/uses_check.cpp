// uses_check.cpp - the header used in ways that upstream's header allows, too: after <complex.h>,
// which defines a macro I; twice in one file under two names; with functors of the program's own
// for detail::general_nd(); with the plans themselves, as NumPy does it; for one line that is alone
// or one of many; and in one program with files that were compiled with other options. Those are
// linked first, because the linker keeps the first copy of a function.
//
//   $CXX -O2 -DOTHER=one_thread -DPOCKETFFT_NO_MULTITHREADING -c uses_check.cpp -o one_thread.o
//   $CXX -O2 -DOTHER=memalign -DPOCKETFFT_USE_POSIX_MEMALIGN -c uses_check.cpp -o memalign.o
//   $CXX -O2 -DOTHER=pthreads -DPOCKETFFT_PTHREADS -c uses_check.cpp -o pthreads.o
//   $CXX -O2 -DOTHER=no_exceptions -DPOCKETFFT_NO_EXCEPTIONS -c uses_check.cpp -o no_exceptions.o
//   $CXX -O2 -DOTHER=hooks -DPOCKETFFT_THREAD_MAP=program_map -DPOCKETFFT_GET_PLAN=program_plan -c
//   uses_check.cpp -o hooks.o $CXX -O2 one_thread.o memalign.o pthreads.o no_exceptions.o hooks.o
//   uses_check.cpp -pthread -o uses_check uses_check        exit status 1 if a result is wrong
#include <complex.h>
#ifndef I
#  define I (1.0if)  // as <complex.h> has it, but not with -std=c++17
#endif
#ifdef POCKETFFT_THREAD_MAP
#  include <functional>
#  include <memory>
#  include <thread>
#  include <vector>
// A program with threads and plans of its own. As in OpenMP, the caller works, too, and there may
// be fewer threads than parts.
static size_t maps = 0, plans = 0;
template<typename Plan>
static std::shared_ptr<Plan> POCKETFFT_GET_PLAN(size_t length)
  {
  ++plans;
  return std::make_shared<Plan>(length);
  }
static void POCKETFFT_THREAD_MAP(size_t n, const std::function<void(size_t)> &part)
  {
  ++maps;
  std::vector<std::thread> t;
  for (size_t i = 2; i < n; ++i)
    t.emplace_back(part, i);
  part(1);
  part(0);
  for (auto &x : t)
    x.join();
  }
#endif
#include "pocketfft_hdronly.h"
#include <string>

// some transforms of an array of 60 x 250, kind < 5
static std::vector<double> transform(size_t kind, const std::vector<double> &x, size_t threads)
  {
  using namespace pocketfft;
  typedef std::complex<double> C;
  const shape_t s{60, 250}, ax{0, 1};
  const stride_t r{250 * 8, 8}, c{250 * 16, 16}, h{126 * 16, 16};
  std::vector<double> y(x.size());
  const C *ci = reinterpret_cast<const C *>(x.data());
  C *co = reinterpret_cast<C *>(y.data());
  switch (kind)
    {
  case 0: c2c(s, c, c, ax, true, ci, co, 1., threads); break;
  case 1: r2c(s, r, h, ax, true, x.data(), co, 1., threads); break;
  case 2: c2r(s, h, r, ax, false, ci, y.data(), 1., threads); break;
  case 3: dct(s, r, r, ax, 2, x.data(), y.data(), 1., false, threads); break;
  default: r2r_separable_hartley(s, r, r, ax, x.data(), y.data(), 1., threads);
    }
  return y;
  }
// The options change classes and shared functions, so that the files must not use each other's:
// their names in the linker differ.
#ifdef POCKETFFT_RVV
#  define TEXT_OF(x) #x
#  define TEXT(x) TEXT_OF(x)
static const std::string own_name(TEXT(POCKETFFT_RVV_ABI));
#else
static const std::string own_name;
#endif
#define DECLARE(other)                                                                \
  namespace other                                                                     \
    {                                                                                 \
  std::vector<double> run(size_t kind, const std::vector<double> &x, size_t threads); \
  std::string name();                                                                 \
    }
DECLARE(one_thread)
DECLARE(memalign) DECLARE(pthreads) DECLARE(no_exceptions) DECLARE(hooks) namespace hooks
  {
  bool used_and_caller_as_before();
  }
#ifdef OTHER
std::vector<double> OTHER::run(size_t kind, const std::vector<double> &x, size_t threads)
  {
  return transform(kind, x, threads);
  }
std::string OTHER::name() { return own_name; }
#  ifdef POCKETFFT_THREAD_MAP
// The caller was a part of several for a while; if it still took itself for one, its next transform
// would leave out the lines of the others.
bool hooks::used_and_caller_as_before()
  {
  using namespace pocketfft::detail::threading;
  const size_t before = maps;
  bool thrown = false;
  try
    {
    thread_map(2, [] { throw 1; });
    }
  catch (int)
    {
    thrown = true;
    }
  return thrown && (plans > 0) && (before > 0) && (maps == before + 1) && (thread_id() == 0) &&
      (num_threads() == 1);
  }
#  endif
#else

#  undef POCKETFFT_HDRONLY_H
#  undef POCKETFFT_NAMESPACE
#  define POCKETFFT_NAMESPACE again
#  include "pocketfft_hdronly.h"
#  include <cstdio>
#  include <cstring>
#  include <set>
typedef std::vector<size_t> shape;
typedef std::vector<ptrdiff_t> strides;

// A filter along one axis: transform, weights for the frequencies, transform back. The members have
// the names that the header's own functors use; nevertheless it is not one of them.
using namespace pocketfft::detail;
template<typename T0>
struct filter
  {
  const std::vector<T0> &weight;
  bool forward, ortho, cosine;
  int type;
  template<typename T, size_t vlen>
  void operator()(const multi_iter<vlen> &it, const cndarr<cmplx<T0>> &in, ndarr<cmplx<T0>> &out,
      T *buf, const pocketfft_c<T0> &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, T0(1), true);
    for (size_t k = 0; k < it.length_out(); ++k)
      {
      buf[k].r *= weight[k];
      buf[k].i *= weight[k];
      }
    plan.exec(buf, fct, false);
    copy_output(it, buf, out);
    }
  template<typename T, size_t vlen>
  void operator()(const multi_iter<vlen> &it, const cndarr<T0> &in, ndarr<T0> &out, T *buf,
      const pocketfft_r<T0> &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, T0(1), true);
    for (size_t k = 0; k < it.length_out(); ++k)
      buf[k] *= weight[(k + 1) / 2];
    plan.exec(buf, fct, false);
    copy_output(it, buf, out);
    }
  // cosine transforms and weights for their results
  template<typename Plan, typename T, size_t vlen>
  void operator()(const multi_iter<vlen> &it, const cndarr<T0> &in, ndarr<T0> &out, T *buf,
      const Plan &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, fct, ortho, type, cosine);
    for (size_t k = 0; k < it.length_out(); ++k)
      buf[k] *= weight[k];
    copy_output(it, buf, out);
    }
  };
template<typename T0>
static bool close(const std::vector<T0> &a, const std::vector<T0> &b)
  {
  double e = 0, s = 0;
  for (size_t i = 0; i < a.size(); ++i)
    {
    e += double((a[i] - b[i]) * (a[i] - b[i]));
    s += double(b[i] * b[i]);
    }
  return (s > 0) && (std::sqrt(e / s) < 20 * double(std::numeric_limits<T0>::epsilon()));
  }
static int failed = 0;
static void report(const char *what, const char *type, size_t n, size_t lines, size_t axis, bool ok)
  {
  printf("%s %s n %zu lines %zu axis %zu%s\n", what, type, n, lines, axis, ok ? "" : ": FAILED");
  failed += !ok;
  }

template<typename T0>
static void check(const char *type, size_t n, size_t lines, size_t axis, size_t threads)
  {
  typedef std::complex<T0> C;
  const shape s = axis == 0 ? shape{n, lines} : shape{lines, n}, ax{axis};
  const size_t N = n * lines, m = N / s[0];
  const T0 f = T0(1) / T0(n);
  const strides sc{ptrdiff_t(m * sizeof(C)), ptrdiff_t(sizeof(C))},
      sr{ptrdiff_t(m * sizeof(T0)), ptrdiff_t(sizeof(T0))};
  std::vector<T0> x(2 * N), y(2 * N), z(2 * N), w(n);
  for (size_t i = 0; i < 2 * N; ++i)
    x[i] = T0((i * 7919) % 1009) / T0(504) - T0(1);
  for (size_t k = 0; k < n; ++k)
    w[k] = T0(1) / T0(1 + std::min(k, n - k));
  const auto cplx = [](std::vector<T0> &v) { return reinterpret_cast<C *>(v.data()); };
  const auto freq = [&](size_t i) { return axis == 0 ? i / lines : i % n; };

  again::c2c(s, sc, sc, ax, true, cplx(x), cplx(z), T0(1), threads);
  for (size_t i = 0; i < N; ++i)
    cplx(z)[i] *= w[freq(i)];
  again::c2c(s, sc, sc, ax, false, cplx(z), cplx(z), f, threads);
    {
    cndarr<cmplx<T0>> in(x.data(), s, sc);
    ndarr<cmplx<T0>> out(y.data(), s, sc);
    general_nd<pocketfft_c<T0>>(in, out, ax, f, threads, filter<T0>{w, true, false, true, 2});
    }
  report("complex filter", type, n, lines, axis, close(y, z));
  pocketfft::c2c(s, sc, sc, ax, true, cplx(x), cplx(y), T0(1), threads);
  again::c2c(s, sc, sc, ax, true, cplx(x), cplx(z), T0(1), threads);
  report("two copies", type, n, lines, axis, y == z);

  x.resize(N);
  y.assign(N, T0(0));
  z.assign(N, T0(0));
  again::r2r_fftpack(s, sr, sr, ax, true, true, x.data(), z.data(), T0(1), threads);
  for (size_t i = 0; i < N; ++i)
    z[i] *= w[(freq(i) + 1) / 2];
  again::r2r_fftpack(s, sr, sr, ax, false, false, z.data(), z.data(), f, threads);
    {
    cndarr<T0> in(x.data(), s, sr);
    ndarr<T0> out(y.data(), s, sr);
    general_nd<pocketfft_r<T0>>(in, out, ax, f, threads, filter<T0>{w, true, false, true, 2});
    }
  report("real filter", type, n, lines, axis, close(y, z));

  for (int t = 1; t <= 4; ++t)
    {
    again::dct(s, sr, sr, ax, t, x.data(), z.data(), f, false, threads);
    for (size_t i = 0; i < N; ++i)
      z[i] *= w[freq(i)];
    cndarr<T0> in(x.data(), s, sr);
    ndarr<T0> out(y.data(), s, sr);
    const filter<T0> g{w, true, false, true, t};
    if (t == 1)
      general_nd<T_dct1<T0>>(in, out, ax, f, threads, g);
    else if (t == 4)
      general_nd<T_dcst4<T0>>(in, out, ax, f, threads, g);
    else
      general_nd<T_dcst23<T0>>(in, out, ax, f, threads, g);
    report("cosine filter", type, n, lines, axis, close(y, z));
    again::dst(s, sr, sr, ax, t, x.data(), z.data(), f, false, threads);
    for (size_t i = 0; i < N; ++i)
      z[i] *= w[freq(i)];
    const filter<T0> h{w, true, false, false, t};
    if (t == 1)
      general_nd<T_dst1<T0>>(in, out, ax, f, threads, h);
    else if (t == 4)
      general_nd<T_dcst4<T0>>(in, out, ax, f, threads, h);
    else
      general_nd<T_dcst23<T0>>(in, out, ax, f, threads, h);
    report("sine filter", type, n, lines, axis, close(y, z));
    }
  }
// The plans themselves, with a factor, against the sum that defines the transform
template<typename T0>
static void check_plan(const char *type, size_t n)
  {
  const pocketfft_c<T0> pc(n);
  const pocketfft_r<T0> pr(n);
  const T0 f = T0(-0.75);
  for (int forward = 0; forward < 2; ++forward)
    {
    std::vector<cmplx<T0>> c(n);
    std::vector<T0> r(n), got, want, half;
    for (size_t i = 0; i < n; ++i)
      {
      r[i] = T0((i * 7919 + 3) % 1009) / T0(504) - T0(1);
      c[i].Set(r[i], T0((i * 31 + 7) % 1013) / T0(506) - T0(1));
      }
    for (size_t k = 0; k < n; ++k)
      {
      std::complex<double> u(0), v(0);  // u: of c, v: of r or of the spectrum in r
      for (size_t i = 0; i < n; ++i)
        {
        const double a =
            2 * 3.141592653589793238 * double(i * k % n) / double(n) * (forward ? -1 : 1);
        const std::complex<double> e(std::cos(a), std::sin(a));
        u += std::complex<double>(double(c[i].r), double(c[i].i)) * e;
        if (forward)
          v += double(r[i]) * e;
        else if (i == 0)
          v += double(r[0]);
        else if (2 * i < n)
          v += 2 * (std::complex<double>(double(r[2 * i - 1]), double(r[2 * i])) * e).real();
        else if (2 * i == n)
          v += double(r[n - 1]) * e.real();
        }
      want.push_back(T0(u.real() * double(f)));
      want.push_back(T0(u.imag() * double(f)));
      if (!forward)
        half.push_back(T0(v.real() * double(f)));
      else if (2 * k <= n)
        {
        half.push_back(T0(v.real() * double(f)));
        if ((k > 0) && (2 * k < n)) half.push_back(T0(v.imag() * double(f)));
        }
      }
    pc.exec(c.data(), f, forward != 0);
    pr.exec(r.data(), f, forward != 0);
    for (const auto &z : c)
      {
      got.push_back(z.r);
      got.push_back(z.i);
      }
    report("complex plan", type, n, 1, 0, close(got, want));
    report("real plan", type, n, 1, 0, close(r, half));
    }
  }
// X[0], the sum of a line, has the same bits whether the line is alone or one of many, in rows or
// in columns (not in transforms back to real numbers, not if a prime factor above 11 divides a
// length that is not a prime, and not for long lines, which are transformed as a matrix if they are
// alone: there one line may use another algorithm than many). NumPy's tests need that: they compare
// arrays in different orders, and a last bit that differs between such sums exceeds their tolerance
// where later sums cancel.
template<typename T0>
static void check_alone(const char *type, size_t n)
  {
  typedef std::complex<T0> C;
  const size_t all = 64, h = n / 2 + 1;
  const T0 f = T0(1) / T0(3);  // vectors of 1,024 bits hold 32 float: 16 lines are few, 64 many
  const ptrdiff_t c = sizeof(C), r = sizeof(T0), l = all, sn = ptrdiff_t(n), sh = ptrdiff_t(h);
  std::vector<C> x(n * all), xt(n * all), rows(n * all), cols(n * all), one(n), alone(all);
  std::vector<T0> y(n * all), yt(n * all);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < all; ++j)
      {
      x[j * n + i] = xt[i * all + j] = C(T0(((j * n + i) * 7919 + 13) % 1009) / T0(1009),
          T0(((j * n + i) * 31 + 7) % 1013) / T0(1013));
      y[j * n + i] = yt[i * all + j] = x[j * n + i].real();
      }
  const auto same = [](const C &a, const C &b) { return std::memcmp(&a, &b, sizeof(C)) == 0; };
  const pocketfft_c<T0> plan(n);
  for (int kind = 0; kind < 3; ++kind)  // backward, forward, real
    {
    bool plans = true;
    for (size_t j = 0; j < all; j += 3)
      {
      if (kind < 2)
        pocketfft::c2c(
            shape{n}, strides{c}, strides{c}, shape{0}, kind == 1, &x[j * n], one.data(), f);
      else
        pocketfft::r2c(shape{n}, strides{r}, strides{c}, shape{0}, true, &y[j * n], one.data(), f);
      alone[j] = one[0];
      if (kind == 2) continue;
      std::vector<cmplx<T0>> z(n);
      for (size_t i = 0; i < n; ++i)
        z[i].Set(x[j * n + i].real(), x[j * n + i].imag());
      plan.exec(z.data(), f, kind == 1);
      plans = plans && same(C(z[0].r, z[0].i), one[0]);
      }
    for (size_t lines : {size_t(16), all})
      {
      if (kind < 2)
        {
        pocketfft::c2c(shape{lines, n}, strides{sn * c, c}, strides{sn * c, c}, shape{1}, kind == 1,
            x.data(), rows.data(), f);
        pocketfft::c2c(shape{n, lines}, strides{l * c, c}, strides{l * c, c}, shape{0}, kind == 1,
            xt.data(), cols.data(), f);
        }
      else
        {
        pocketfft::r2c(shape{lines, n}, strides{sn * r, r}, strides{sh * c, c}, shape{1}, true,
            y.data(), rows.data(), f);
        pocketfft::r2c(shape{n, lines}, strides{l * r, r}, strides{l * c, c}, shape{0}, true,
            yt.data(), cols.data(), f);
        }
      bool ok = plans;
      for (size_t j = 0; j < lines; j += 3)
        ok = ok && same(rows[j * (kind < 2 ? n : h)], alone[j]) && same(cols[j], alone[j]);
      const char *const names[3] = {"alone or in a batch, backward", "alone or in a batch, forward",
          "alone or in a batch, real"};
      report(names[kind], type, n, lines, 0, ok);
      }
    }
  }
int main()
  {
  for (size_t n = 1; n <= 200; ++n)
    {
    size_t rest = n, d = 2;
    for (size_t p : {size_t(2), size_t(3), size_t(5), size_t(7), size_t(11)})
      while (rest % p == 0)
        rest /= p;
    while (n % d && d < n)
      ++d;
    if (rest == 1 || d == n)
      {
      check_alone<double>("double", n);
      check_alone<float>("float", n);
      }
    }
  for (size_t threads = 1; threads < 4; threads += 2)
    for (size_t axis = 0; axis < 2; ++axis)
      for (size_t n : {size_t(5), size_t(16), size_t(45), size_t(100), size_t(202)})
        for (size_t lines : {size_t(1), size_t(7), size_t(40)})
          {
          check<double>("double", n, lines, axis, threads);
          check<float>("float", n, lines, axis, threads);
          }
  for (size_t n = 1; n <= 70; ++n)
    {
    check_plan<double>("double", n);
    check_plan<float>("float", n);
    }
  std::vector<double> x(2 * 60 * 250);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = double((i * 7919) % 1009) / 504 - 1;
  for (size_t kind = 0; kind < 5; ++kind)
    {
    const std::vector<double> one = transform(kind, x, 1);
    const bool ok = (transform(kind, x, 4) == one) && (one_thread::run(kind, x, 4) == one) &&
        (memalign::run(kind, x, 4) == one) && (pthreads::run(kind, x, 4) == one) &&
        (no_exceptions::run(kind, x, 4) == one) && (hooks::run(kind, x, 4) == one) &&
        (hooks::run(kind, x, 1) == one) && hooks::used_and_caller_as_before();
    printf("files with other options, kind %zu%s\n", kind, ok ? "" : ": FAILED");
    failed += !ok;
    }
  const std::set<std::string> names{own_name, one_thread::name(), memalign::name(),
      pthreads::name(), no_exceptions::name(), hooks::name()};
  const bool ok = own_name.empty() || (names.size() == 6);
  printf("files with other options have other names%s\n", ok ? "" : ": FAILED");
  failed += !ok;
  printf("%d failed\n", failed);
  return failed != 0;
  }
#endif
