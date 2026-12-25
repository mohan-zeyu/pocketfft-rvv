// batch_dump: c2c or r2c over the last axis of a (rows, n) double array, as numpy.fft.fft(x,
// axis=-1) does. usage: batch_dump <c2c|r2c> <rows> <n> <outprefix> [reps]      writes
// <outprefix>.in / .out (reps == 1 only)
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../pocketfft_hdronly.h"
int main(int argc, char **argv)
  {
  if (argc < 5)
    {
    fprintf(stderr, "usage: batch_dump <c2c|r2c> <rows> <n> <outprefix> [reps]\n");
    return 2;
    }
  bool real = !strcmp(argv[1], "r2c");
  size_t rows = strtoull(argv[2], 0, 10), n = strtoull(argv[3], 0, 10), no = real ? n / 2 + 1 : n;
  std::string pre = argv[4];
  int reps = argc > 5 ? atoi(argv[5]) : 1;
  using namespace pocketfft;
  std::vector<std::complex<double>> in(real ? 0 : rows * n), out(rows * no);
  std::vector<double> rin(real ? rows * n : 0);
  unsigned long s = 0x9E3779B97F4A7C15UL;
  auto rnd = [&]()
  {
    s = s * 6364136223846793005UL + 1442695040888963407UL;
    return double(long(s >> 11)) / double(1UL << 52);
  };
  if (real)
    for (auto &v : rin)
      v = rnd();
  else
    for (auto &v : in)
      {
      double a = rnd(), b = rnd();
      v = {a, b};
      }
  shape_t shape{rows, n};
  shape_t axes{1};
  stride_t sc{ptrdiff_t(n * sizeof(std::complex<double>)), ptrdiff_t(sizeof(std::complex<double>))};
  stride_t sr{ptrdiff_t(n * sizeof(double)), ptrdiff_t(sizeof(double))};
  stride_t so{
      ptrdiff_t(no * sizeof(std::complex<double>)), ptrdiff_t(sizeof(std::complex<double>))};
  for (int r = 0; r < reps; r++)
    {
    if (real)
      r2c<double>(shape, sr, so, axes, true, rin.data(), out.data(), 1.0);
    else
      c2c<double>(shape, sc, sc, axes, true, in.data(), out.data(), 1.0);
    }
  FILE *f = fopen((pre + ".in").c_str(), "wb");
  if (real)
    fwrite(rin.data(), sizeof(double), rin.size(), f);
  else
    fwrite(in.data(), sizeof(std::complex<double>), in.size(), f);
  fclose(f);
  f = fopen((pre + ".out").c_str(), "wb");
  fwrite(out.data(), sizeof(std::complex<double>), out.size(), f);
  fclose(f);
  return 0;
  }
