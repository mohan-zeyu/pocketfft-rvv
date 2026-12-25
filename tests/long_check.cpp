// long_check.cpp - one line at a time, of any length: every transform of 1-D arrays, against the
// scalar code in double precision; the real transforms in long double, for which there is no vector
// code: they have to reach the scalar one; and the tables of cosines and sines, against long
// double. Link with the reference object described in nd_check.cpp.      long_check n... Exit
// status 1 if a relative rms error exceeds the tolerance.
#include "pocketfft_hdronly.h"
#include <cstdio>
#include <cstdlib>
#include <limits>
using std::ptrdiff_t;
using std::size_t;
typedef std::vector<size_t> shape;
typedef std::vector<ptrdiff_t> strides;
namespace reference
  {
typedef std::complex<double> Z;
void c2c(
    const shape &, const strides &, const strides &, const shape &, bool, const Z *, Z *, double);
void r2c(const shape &, const strides &, const strides &, const shape &, bool, const double *, Z *,
    double);
void c2r(const shape &, const strides &, const strides &, const shape &, bool, const Z *, double *,
    double);
void dct(const shape &, const strides &, const strides &, const shape &, int, const double *,
    double *, double, bool);
  }  // namespace reference
static int failed = 0;
template<typename T>
static void judge(const char *what, size_t n, const T *a, const double *b, size_t cnt)
  {
  double e = 0, m = 0;
  for (size_t k = 0; k < cnt; ++k)
    {
    const double d = double(a[k]) - b[k];
    e += d * d;
    m += b[k] * b[k];
    }
  e = std::sqrt(e / m);
  const bool bad = !(e <= 6 * std::numeric_limits<T>::epsilon());
  failed += bad;
  std::printf("%-22s %-6s n=%8zu %.2e%s\n", what, sizeof(T) == 8 ? "double" : "float", n, e,
      bad ? "  FAILED" : "");
  }
template<typename T>
static void test(size_t n)
  {
  typedef std::complex<T> C;
  typedef std::complex<double> Z;
  const ptrdiff_t c = sizeof(C), z = sizeof(Z), r = sizeof(T), d = sizeof(double);
  std::vector<C> x(n), y(n);
  std::vector<Z> xd(n), yd(n);
  uint64_t s = n;
  auto rnd = [&]()
  {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return T(double(int64_t(s >> 32)) / 4294967296. * 2 - 1);
  };
  for (size_t k = 0; k < n; ++k)
    {
    x[k] = C(rnd(), rnd());
    xd[k] = Z(x[k]);
    }
  for (int f = 0; f < 2; ++f)
    {
    reference::c2c({n}, {z}, {z}, {0}, f == 0, xd.data(), yd.data(), 0.75);
    pocketfft::c2c<T>({n}, {c}, {c}, {0}, f == 0, x.data(), y.data(), T(0.75));
    judge(f ? "c2c backward" : "c2c forward", n, reinterpret_cast<T *>(y.data()),
        reinterpret_cast<double *>(yd.data()), 2 * n);
    y = x;
    reference::c2c({n}, {z}, {z}, {0}, f == 0, xd.data(), yd.data(), 1.);
    pocketfft::c2c<T>({n}, {c}, {c}, {0}, f == 0, y.data(), y.data(), T(1));
    judge(f ? "c2c backward in place" : "c2c forward in place", n, reinterpret_cast<T *>(y.data()),
        reinterpret_cast<double *>(yd.data()), 2 * n);
    }
  std::vector<T> q(n), p(n);
  std::vector<double> qd(n), pd(n);
  for (size_t k = 0; k < n; ++k)
    qd[k] = q[k] = rnd();
  const size_t h = n / 2 + 1;
  for (int f = 0; f < 2; ++f)
    {
    reference::r2c({n}, {d}, {z}, {0}, f == 0, qd.data(), yd.data(), 0.5);
    pocketfft::r2c<T>({n}, {r}, {c}, {0}, f == 0, q.data(), y.data(), T(0.5));
    judge(f ? "r2c exp(+)" : "r2c", n, reinterpret_cast<T *>(y.data()),
        reinterpret_cast<double *>(yd.data()), 2 * h);
    xd[0] = xd[0].real();
    if ((n & 1) == 0) xd[h - 1] = xd[h - 1].real();
    for (size_t k = 0; k < h; ++k)
      x[k] = C(xd[k]);
    reference::c2r({n}, {z}, {d}, {0}, f == 0, xd.data(), pd.data(), 0.5);
    pocketfft::c2r<T>({n}, {c}, {r}, {0}, f == 0, x.data(), p.data(), T(0.5));
    judge(f ? "c2r" : "c2r exp(-)", n, p.data(), pd.data(), n);
    }
  for (int t = 2; t < 4; ++t)
    {
    reference::dct({n}, {d}, {d}, {0}, t, qd.data(), pd.data(), 0.5, true);
    pocketfft::dct<T>({n}, {r}, {r}, {0}, t, q.data(), p.data(), T(0.5), true);
    judge(t == 2 ? "dct 2" : "dct 3", n, p.data(), pd.data(), n);
    }
  }
static void test_long_double(size_t n)
  {
  typedef long double L;
  typedef std::complex<double> Z;
  const ptrdiff_t r = sizeof(L), c = 2 * sizeof(L);
  std::vector<L> x(n), z(n);
  std::vector<std::complex<L>> X(n / 2 + 1, {-99, -99});
  std::vector<double> xd(n), Xf(2 * (n / 2 + 1)), zd(n);
  std::vector<Z> Xd(n / 2 + 1);
  for (size_t i = 0; i < n; ++i)
    xd[i] = double(x[i] = L(i * i % 7) - 2);
  pocketfft::r2c<L>({n}, {r}, {c}, size_t(0), true, x.data(), X.data(), 1.L);
  reference::r2c({n}, {sizeof(double)}, {sizeof(Z)}, {0}, true, xd.data(), Xd.data(), 1.);
  for (size_t k = 0; k <= n / 2; ++k)
    {
    Xf[2 * k] = double(X[k].real());
    Xf[2 * k + 1] = double(X[k].imag());
    }
  judge("r2c, long double", n, Xf.data(), reinterpret_cast<double *>(Xd.data()), Xf.size());
  pocketfft::c2r<L>({n}, {c}, {r}, size_t(0), false, X.data(), z.data(), 1.L / L(n));
  for (size_t i = 0; i < n; ++i)
    zd[i] = double(z[i]);
  judge("c2r, long double", n, zd.data(), xd.data(), n);
  }
#ifdef POCKETFFT_RVV
// the largest absolute error in units of the last place of numbers between 1/2 and 1
template<typename T>
static void test_tables()
  {
  namespace rvv = pocketfft::detail::rvv;
  double single = 0, product = 0;
  const auto err = [](T a, long double b)
  { return double(std::fabs(a - b)) / (std::numeric_limits<T>::epsilon() / 2); };
  const long double pi2 = 6.283185307179586476925286766559005768L;
  std::vector<size_t> lengths;
  for (size_t n = 1; n <= 64; ++n)
    lengths.push_back(n);
  for (size_t n : {100, 127, 360, 1000, 1001, 1024, 3125})
    lengths.push_back(n);
  for (size_t n : lengths)
    {
    std::vector<T> w(2 * n + 1, T(77));
    rvv::roots_of_unity(w.data(), n, n - 1);
    for (size_t t = 0; t < n; ++t)
      {
      const long double a = pi2 * t / n;
      single =
          std::max(single, std::max(err(w[2 * t], std::cos(a)), err(w[2 * t + 1], std::sin(a))));
      }
    if (w[2 * n] != T(77)) single = 99;  // wrote past the end
    }
  for (size_t ip : {2, 5, 8, 11, 19})
    for (size_t ido : {7, 40, 200})  // the table of a pass
      {
      const size_t C = size_t(rvv::twiddle_chunk<T>()), legs = ip - 1;
      std::vector<T> w(2 * legs * ((ido + C - 1) / C * C));
      rvv::pass_twiddles(w.data(), ip * ido, 1, ip, ido);
      for (size_t i = 0; i < ido; ++i)
        for (size_t j = 1; j < ip; ++j)
          {
          const T *q = w.data() + 2 * legs * (i / C * C) + 2 * C * (j - 1) + i % C;
          const long double a = pi2 * (i * j) / (ip * ido);
          product = std::max(product, std::max(err(q[0], std::cos(a)), err(q[C], std::sin(a))));
          }
      }
  for (int k = 0; k < 2; ++k)
    {
    const double e = k ? product : single;
    const bool bad = !(e <= (k ? (sizeof(T) == 8 ? 4. : 1.) : 1.));
    failed += bad;
    std::printf("%-22s %-6s n=%8d %.2e%s\n", k ? "tables of passes" : "roots of unity",
        sizeof(T) == 8 ? "double" : "float", 3125, e * std::numeric_limits<T>::epsilon() / 2,
        bad ? "  FAILED" : "");
    }
  }
#endif
int main(int argc, char **argv)
  {
#ifdef POCKETFFT_RVV
  if (pocketfft::detail::rvv::enabled())
    {
    test_tables<double>();
    test_tables<float>();
    }
#endif
  for (size_t n : {8, 15, 64, 100, 1009, 1024})
    test_long_double(n);
  for (int k = 1; k < argc; ++k)
    {
    const size_t n = std::strtoul(argv[k], nullptr, 10);
    test<double>(n);
    test<float>(n);
    }
  std::printf("%d failed\n", failed);
  return failed != 0;
  }
