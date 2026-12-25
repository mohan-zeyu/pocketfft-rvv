#!/usr/bin/env python3
"""Size of the machine code and time to compile a module that needs everything NumPy's needs: complex and real transforms of arrays
and plans of single lines in float, double and long double. Upstream's scalar code, the second round, this version.

    python3 bench/code_size.py      -> results/code_size.csv   (about 4 minutes)
"""

import csv
import os
import resource
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolchain import BUILDS, ROOT  # noqa: E402
from cycles import round2_headers  # noqa: E402

MODULE = """
#include "pocketfft_hdronly.h"
using namespace pocketfft;
template<typename T> void use(const shape_t &s, const stride_t &a, const shape_t &x, std::complex<T> *c, T *r)
  {
  c2c(s, a, a, x, true, c, c, T(1)); r2c(s, a, a, size_t(0), true, r, c, T(1)); c2r(s, a, a, size_t(0), true, c, r, T(1));
  detail::get_plan<detail::pocketfft_c<T>>(s[0])->exec(reinterpret_cast<detail::cmplx<T> *>(c), T(1), true);
  detail::get_plan<detail::pocketfft_r<T>>(s[0])->exec(r, T(1), true);
  }
template void use(const shape_t &, const stride_t &, const shape_t &, std::complex<float> *, float *);
template void use(const shape_t &, const stride_t &, const shape_t &, std::complex<double> *, double *);
template void use(const shape_t &, const stride_t &, const shape_t &, std::complex<long double> *, long double *);
"""


def main():
    old = round2_headers()
    rows = []
    with tempfile.TemporaryDirectory() as d:
        with open(f"{d}/module.cpp", "w") as f:
            f.write(MODULE)
        for compiler, build in (("GCC", "gcc-dispatch"), ("clang", "clang-whole")):
            for level in ("-O2", "-O3"):
                for code, headers, flags in (
                    ("scalar", ROOT, ["-DPOCKETFFT_NO_RVV"]),
                    ("round 2", old, []),
                    ("now", ROOT, []),
                ):
                    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
                    subprocess.run(
                        [
                            *BUILDS[build],
                            "-std=c++17",
                            "-w",
                            "-fPIC",
                            level,
                            *flags,
                            "-I",
                            headers,
                            "-c",
                            f"{d}/module.cpp",
                            "-o",
                            f"{d}/m.o",
                        ],
                        check=True,
                    )
                    seconds = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - before
                    size = (
                        subprocess.run(
                            ["riscv64-linux-gnu-size", f"{d}/m.o"],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        .stdout.split("\n")[1]
                        .split()[0]
                    )
                    rows.append([compiler, build, level, code, size, f"{seconds:.1f}"])
                    print(*rows[-1], flush=True)
    with open(os.path.join(ROOT, "results", "code_size.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["compiler", "build", "level", "code", "bytes", "cpu_seconds"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
