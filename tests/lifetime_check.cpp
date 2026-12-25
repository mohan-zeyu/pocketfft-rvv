// lifetime_check.cpp - what happens around the transforms: memory that runs out at any point, plans
// that are moved, transforms in destructors at the end of a thread or of the program, and a program
// whose files were compiled with and without the RVV code.
//
//   $CXX -O2 -DSECOND_FILE -DPOCKETFFT_NO_RVV -c lifetime_check.cpp -o second.o
//   $CXX -O2 lifetime_check.cpp second.o guard_malloc.cpp -pthread -o lifetime_check
//   lifetime_check        exit status 1 if something is wrong; guard_malloc.cpp makes any use of
//   freed memory a crash
#include "pocketfft_hdronly.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
typedef std::complex<double> C;
typedef std::vector<size_t> shape;
typedef std::vector<ptrdiff_t> strides;

struct job
  {
  const char *name;
  int kind;
  shape s, ax;
  strides i, o;
  size_t threads, len;
  };  // len: numbers in the output
static void run(const job &j, const double *in, double *out)
  {
  using namespace pocketfft;
  const C *ci = reinterpret_cast<const C *>(in);
  C *co = reinterpret_cast<C *>(out);
  if (j.kind == 0)
    c2c(j.s, j.i, j.o, j.ax, true, ci, co, 1., j.threads);
  else if (j.kind == 1)
    r2c(j.s, j.i, j.o, j.ax, true, in, co, 1., j.threads);
  else if (j.kind == 2)
    c2r(j.s, j.i, j.o, j.ax, false, ci, out, 1., j.threads);
  else if (j.kind == 9)
    r2r_separable_hartley(j.s, j.i, j.o, j.ax, in, out, 1., j.threads);
  else
    dct(j.s, j.i, j.o, j.ax, j.kind - 10, in, out, 1., false, j.threads);
  }
namespace second
  {
void transform(const job &j, const double *in, double *out);
  }
#ifdef SECOND_FILE
void second::transform(const job &j, const double *in, double *out) { run(j, in, out); }
#else

extern "C"
  {
  extern std::atomic<long> guard_malloc_countdown;
  extern bool guard_malloc_all;
  extern size_t guard_malloc_min;
  }

static strides contiguous(const shape &s, size_t el)
  {
  strides r(s.size());
  ptrdiff_t c = ptrdiff_t(el);
  for (size_t k = s.size(); k-- > 0;)
    {
    r[k] = c;
    c *= ptrdiff_t(s[k]);
    }
  return r;
  }
static job make(const char *name, int kind, const shape &s, const shape &ax, size_t threads = 1)
  {
  shape h(s);
  h[ax.back()] = s[ax.back()] / 2 + 1;
  const shape &si = kind == 2 ? h : s, &so = kind == 1 ? h : s;
  size_t len = kind < 2 ? 2 : 1;
  for (auto n : so)
    len *= n;
  return {name, kind, s, ax, contiguous(si, kind == 0 || kind == 2 ? 16 : 8),
      contiguous(so, kind < 2 ? 16 : 8), threads, len};
  }
static std::vector<double> input()
  {
  std::vector<double> v(1 << 16);
  uint64_t x = 88172645463325252ull;
  for (auto &a : v)
    {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    a = double(x >> 11) * 0x1p-53 - 0.5;
    }
  return v;
  }
static bool close(const std::vector<double> &a, const std::vector<double> &b)
  {
  double e = 0, s = 0;
  for (size_t i = 0; i < a.size(); ++i)
    {
    e += (a[i] - b[i]) * (a[i] - b[i]);
    s += b[i] * b[i];
    }
  return e <= s * 1e-28;
  }

// a transform in a destructor, after or before the memory that the thread keeps for the next one is
// gone
struct late
  {
  const char *where;
  ~late()
    {
    const job j(make("late", 0, {1000}, {0}));
    const std::vector<double> x(input());
    std::vector<double> a(j.len), b(j.len);
    run(j, x.data(), a.data());
    second::transform(j, x.data(), b.data());
    if (!close(a, b))
      {
      printf("FAIL: transform at the end of the %s\n", where);
      fflush(stdout);
      _Exit(1);
      }
    }
  };
static late at_exit{"program"};

int main()
  {
  int bad = 0;
  size_t failed = 0, checks = 0;
  const std::vector<double> x(input());
  const std::vector<job> jobs = {make("c2c 12", 0, {12}, {0}), make("c2c 61", 0, {61}, {0}),
      make("c2c 1009", 0, {1009}, {0}), make("c2c 8192", 0, {8192}, {0}),
      make("c2c 20x24", 0, {20, 24}, {0, 1}), make("c2c 9x6x35", 0, {9, 6, 35}, {1, 2, 0}),
      make("r2c 40", 1, {40}, {0}), make("r2c 45", 1, {45}, {0}), make("r2c 61", 1, {61}, {0}),
      make("r2c 1009", 1, {1009}, {0}), make("r2c 20x34", 1, {20, 34}, {0, 1}),
      make("c2r 40", 2, {40}, {0}), make("c2r 45x12", 2, {45, 12}, {1, 0}),
      make("c2r 1009", 2, {1009}, {0}), make("dct1 9x17", 11, {9, 17}, {0, 1}),
      make("dct2 100", 12, {100}, {0}), make("dct3 12x20", 13, {12, 20}, {0, 1}),
      make("dct4 16x9", 14, {16, 9}, {0, 1}), make("dct4 1x64", 14, {1, 64}, {1}),
      make("hartley 12x30", 9, {12, 30}, {0, 1}),
      make("c2c 64x512, 3 threads", 0, {64, 512}, {0, 1}, 3),
      make("r2c 512x100, 3 threads", 1, {512, 100}, {0, 1}, 3)};
  for (const job &j : jobs)
    {
    std::vector<double> ref(j.len), a(j.len), b(j.len);
    run(j, x.data(), ref.data());
    second::transform(j, x.data(), b.data());
    ++checks;
    if (!close(ref, b))
      {
      ++bad;
      printf("FAIL %s: the scalar code of the other file gives something else\n", j.name);
      }
    // the k-th allocation fails, alone or with all that follow; then the same transform again. With
    // several threads only the scratch memory: the thread pool of pocketfft itself does not survive
    // a failure
    guard_malloc_min = j.threads > 1 ? 1024 : 0;
    for (int all = 0; all < 2; ++all)
      for (long k = 1;; ++k)
        {
        bool thrown = false;
        guard_malloc_all = all;
        guard_malloc_countdown = k;
        try
          {
          run(j, x.data(), a.data());
          }
        catch (const std::bad_alloc &)
          {
          thrown = true;
          }
        const bool hit = guard_malloc_countdown < 0;
        guard_malloc_countdown = 0;
        guard_malloc_all = false;
        ++checks;
        if (hit) ++failed;
        if (hit != thrown)
          {
          ++bad;
          printf("FAIL %s: allocation %ld failed, but no exception\n", j.name, k);
          }
        run(j, x.data(), a.data());
        if (memcmp(a.data(), ref.data(), j.len * 8) != 0)
          {
          ++bad;
          printf("FAIL %s: other result after allocation %ld had failed\n", j.name, k);
          }
        if (!hit) break;
        }
    }
  guard_malloc_min = 0;
  // plans by value, as in containers
  for (size_t n : {1, 2, 12, 45, 61, 100, 1009, 8192})
    {
    using namespace pocketfft::detail;
    std::vector<pocketfft_c<double>> c;
    std::vector<pocketfft_r<double>> r;
    for (size_t k = 0; k < 3; ++k)
      {
      c.emplace_back(n + k);
      r.emplace_back(n + k);
      }
    c[0] = std::move(c[2]);
    r[0] = std::move(r[2]);
    c.pop_back();
    r.pop_back();
    std::vector<double> a(x.begin(), x.begin() + ptrdiff_t(2 * n + 4)), b(a), s(a.size()),
        t(a.size());
    c[0].exec(reinterpret_cast<cmplx<double> *>(a.data()), 1., true);
    r[0].exec(b.data(), 1., true);
    second::transform(make("", 0, {n + 2}, {0}), x.data(), s.data());
    second::transform(make("", 1, {n + 2}, {0}), x.data(), t.data());
    b.resize(n + 2);
    t.erase(t.begin() + 1);
    t.resize(n + 2);
    checks += 2;
    if (!close(a, s) || !close(b, t))
      {
      ++bad;
      printf("FAIL: moved plans of length %zu\n", n + 2);
      }
    }
  std::thread(
      [&]()
      {
        thread_local late l{"thread"};
        (void)&l;
        std::vector<double> a(jobs[4].len);
        run(jobs[4], x.data(), a.data());
      })
      .join();
  std::thread(
      [&]()
      {
        std::vector<double> a(jobs[4].len);
        run(jobs[4], x.data(), a.data());
        thread_local late l{"thread"};
        (void)&l;
      })
      .join();
#  ifdef POCKETFFT_RVV
  const char *path =
      pocketfft::detail::rvv::enabled() ? "RVV" : "scalar (RVV compiled in, not used)";
#  else
  const char *path = "no RVV";
#  endif
  printf("lifetime_check: %zu cases, %d failed, %zu failing allocations, path %s\n", checks + 2,
      bad, failed, path);
  return bad != 0;
  }
#endif
