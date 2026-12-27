// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// dump.cpp - transforms random numbers and writes them and the results to a file, so that
// tests/run.py can compare the results with those of NumPy.
//
//   dump <file> <lines>x<n>...
//
// For each shape and for double, then float, the file has c2c forward, c2c backward, r2c and c2r
// along the last axis with the factor 1, each as input and output, without gaps.
#include "pocketfft_hdronly.h"

#include "common.h"
#include "engine.h"
#include "transform.h"

#include <cstdlib>

namespace
  {

using namespace test;

class output_file
  {
  std::FILE *file;

  public:
  explicit output_file(const char *name) : file(std::fopen(name, "wb"))
    {
    if (file == nullptr) std::perror(name);
    }
  ~output_file() { close(); }
  bool is_open() const { return file != nullptr; }

  template<typename T>
  bool write(const std::vector<T> &numbers)
    {
    return std::fwrite(numbers.data(), sizeof(T), numbers.size(), file) == numbers.size();
    }

  bool close()
    {
    const bool ok = (file == nullptr) || (std::fclose(file) == 0);
    file = nullptr;
    return ok;
    }
  };

template<typename T>
void dump(const shape &size, output_file &file, results &found)
  {
  random_numbers rng(size.back());
  transform t;
  t.size = size;
  t.axes = {size.size() - 1};
  static const std::pair<kind, bool> transforms[] = {
      {kind::c2c, true}, {kind::c2c, false}, {kind::r2c, true}, {kind::c2r, false}};
  for (const auto &what : transforms)
    {
    t.what = what.first;
    t.forward = what.second;
    std::vector<T> x = rng.numbers<T>(product(t.input_shape()) * t.input_numbers());
    if (t.what == kind::c2r) make_real_ends(x, size.back());
    const std::vector<T> y = apply<T>(t, x);
    found.check(file.write(x) && file.write(y), "writing " + t.description());
    }
  }

  }  // namespace

int main(int argc, char **argv)
  {
  if (argc < 3)
    {
    std::fprintf(stderr, "usage: dump <file> <lines>x<n>...\n");
    return 2;
    }
  output_file file(argv[1]);
  if (!file.is_open()) return 1;
  results found;
  for (int i = 2; i < argc; ++i)
    {
    char *rest = nullptr;
    const size_t lines = std::strtoull(argv[i], &rest, 10);
    const size_t n = *rest == 'x' ? std::strtoull(rest + 1, nullptr, 10) : 0;
    if ((lines == 0) || (n == 0))
      {
      std::fprintf(stderr, "dump: %s is not <lines>x<n>\n", argv[i]);
      return 2;
      }
    const shape size = lines == 1 ? shape{n} : shape{lines, n};
    dump<double>(size, file, found);
    dump<float>(size, file, found);
    }
  found.check(file.close(), "closing the file");
  return found.summary(code_in_use());
  }
