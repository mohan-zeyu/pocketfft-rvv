// accuracy_check.cpp - how large the rounding errors are, in units of epsilon: every transform of
// one line and of 16 lines side by side, against the scalar code in long double.
//
// Random numbers around 0 show little: their errors cancel. In a line of similar numbers one
// element of the spectrum holds everything, and the errors of one long running sum have the same
// sign. An impulse shows each root of unity by itself. Above 1000 elements the reference takes
// minutes: only constant lines, whose transforms are known.
//   accuracy_check most n...      prints the largest relative rms error per transform and input;
//   exit status 1 if one is above most
#include "pocketfft_hdronly.h"
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
using std::ptrdiff_t;
using std::size_t;
typedef long double L;
typedef std::complex<L> Z;
struct worst
  {
  double e = 0;
  size_t n = 0;
  };
static std::map<std::string, worst> table;
static uint64_t s = 1;
static double rnd()
  {
  s = s * 6364136223846793005ULL + 1442695040888963407ULL;
  return double(int64_t(s)) / 9223372036854775808.;
  }
static const char *const kinds[] = {"random", "constant", "similar", "impulse"};
// a number of type T that uses all its bits
template<typename T>
static L input(int kind, size_t j, size_t n)
  {
  return L(T(kind == 0 ? rnd()
          : kind == 1  ? 0.7
          : kind == 2  ? 1 + 0.1 * rnd()
                       : (j == (n / 2 + 1) % n ? 1. : 0.)));
  }
template<typename T>
struct reference
  {
  static constexpr size_t longest = 1000;
  size_t n;
  int kind;
  std::vector<Z> x, forward, backward, half, spectrum;
  std::vector<L> r, back, dct2, dct3;
  reference(size_t n_, int kind_)
      : n(n_),
        kind(kind_),
        x(n),
        forward(n),
        backward(n),
        half(n / 2 + 1),
        spectrum(n / 2 + 1),
        r(n),
        back(n),
        dct2(n),
        dct3(n)
    {
    const pocketfft::stride_t zs{sizeof(Z)}, ls{sizeof(L)};
    const pocketfft::shape_t shp{n};
    for (size_t j = 0; j < n; ++j)
      {
      const L a = input<T>(kind, j, n), b = input<T>(kind, j, n);
      x[j] = Z(a, b);
      r[j] = input<T>(kind, j, n);
      }
    for (size_t k = 0; k <= n / 2; ++k)
      {
      const L a = input<T>(kind, k, n / 2 + 1), b = input<T>(kind, k, n / 2 + 1);
      spectrum[k] = Z(a, (n > longest) || (k == 0) || (2 * k == n) ? 0 : b);
      }
    if (n > longest)
      {
      const L sum = L(n) * r[0];
      forward[0] = backward[0] = Z(sum, sum);
      half[0] = back[0] = sum;
      dct2[0] = 2 * sum;
      return;
      }
    pocketfft::c2c<L>(shp, zs, zs, {0}, true, x.data(), forward.data(), 1.L);
    pocketfft::c2c<L>(shp, zs, zs, {0}, false, x.data(), backward.data(), 1.L);
    pocketfft::r2c<L>(shp, ls, zs, size_t(0), true, r.data(), half.data(), 1.L);
    pocketfft::c2r<L>(shp, zs, ls, size_t(0), false, spectrum.data(), back.data(), 1.L);
    pocketfft::dct<L>(shp, ls, ls, {0}, 2, r.data(), dct2.data(), 1.L, false);
    pocketfft::dct<L>(shp, ls, ls, {0}, 3, r.data(), dct3.data(), 1.L, false);
    }
  };
template<typename T>
static void test(const reference<T> &o, size_t cnt)
  {
  typedef std::complex<T> C;
  const size_t n = o.n, h = n / 2 + 1, use = cnt > 1 ? 5 : 0;
  const ptrdiff_t w = ptrdiff_t(cnt);
  const pocketfft::shape_t shp{n, cnt};
  const pocketfft::stride_t sc{w * ptrdiff_t(sizeof(C)), sizeof(C)},
      sr{w * ptrdiff_t(sizeof(T)), sizeof(T)};
  std::vector<C> x(n * cnt), y(n * cnt);
  std::vector<T> p(n * cnt), q(n * cnt);
  const auto judge = [&](const char *what, size_t rows, const auto &a, const auto &b)
  {
    L e = 0, m = 0;
    for (size_t k = 0; k < rows; ++k)
      {
      const auto v = a[k * cnt + use];
      const Z d = Z(v) - Z(b[k]);
      e += std::norm(d);
      m += std::norm(Z(b[k]));
      }
    const double r = double(std::sqrt(e / m)) / double(std::numeric_limits<T>::epsilon());
    worst &t(table[std::string(sizeof(T) == 8 ? "double " : "float  ") +
        (cnt > 1 ? "16 lines  " : "one line  ") + what + kinds[o.kind]]);
    if (!(r <= t.e))
      {
      t.e = r;
      t.n = n;
      }
  };
  for (size_t j = 0; j < n; ++j)
    for (size_t l = 0; l < cnt; ++l)
      {
      x[j * cnt + l] = C(o.x[j]);
      p[j * cnt + l] = T(o.r[j]);
      }
  pocketfft::c2c<T>(shp, sc, sc, {0}, true, x.data(), y.data(), T(1));
  judge("c2c forward   ", n, y, o.forward);
  pocketfft::c2c<T>(shp, sc, sc, {0}, false, x.data(), y.data(), T(1));
  judge("c2c backward  ", n, y, o.backward);
  pocketfft::r2c<T>(shp, sr, sc, size_t(0), true, p.data(), y.data(), T(1));
  judge("r2c           ", h, y, o.half);
  pocketfft::dct<T>(shp, sr, sr, {0}, 2, p.data(), q.data(), T(1), false);
  judge("dct 2         ", n, q, o.dct2);
  if (n <= o.longest)
    {
    pocketfft::dct<T>(shp, sr, sr, {0}, 3, p.data(), q.data(), T(1), false);
    judge("dct 3         ", n, q, o.dct3);
    }
  for (size_t k = 0; k < h; ++k)
    for (size_t l = 0; l < cnt; ++l)
      x[k * cnt + l] = C(o.spectrum[k]);
  pocketfft::c2r<T>(shp, sc, sr, size_t(0), false, x.data(), q.data(), T(1));
  judge("c2r           ", n, q, o.back);
  }
int main(int argc, char **argv)
  {
  const double most = argc > 1 ? std::atof(argv[1]) : 4;
  for (int k = 2; k < argc; ++k)
    for (int kind = 0; kind < 4; ++kind)
      {
      const size_t n = std::strtoul(argv[k], nullptr, 10);
      if ((n > reference<double>::longest) && (kind != 1)) continue;
      const reference<double> d(n, kind);
      const reference<float> f(n, kind);
      for (size_t cnt : {1, 16})
        {
        test<double>(d, cnt);
        test<float>(f, cnt);
        }
      }
  int failed = 0;
  for (const auto &e : table)
    {
    const bool bad = !(e.second.e <= most);
    failed += bad;
    std::printf("%-42s %6.2f eps at n = %zu%s\n", e.first.c_str(), e.second.e, e.second.n,
        bad ? "  FAILED" : "");
    }
  std::printf("%d lengths, %d failed\n", argc - 2, failed);
  return failed != 0;
  }
