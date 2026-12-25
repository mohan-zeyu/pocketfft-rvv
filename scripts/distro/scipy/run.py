#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Put the engine into the SciPy of Ubuntu 25.04 for riscv64 and test it.

SciPy has pocketfft in one module, scipy/fft/_pocketfft/pypocketfft. It is compiled again from the
source of the package and replaced in a copy of the package. Nothing is installed.

modules:
  distro   as Ubuntu ships it
  norvv    with the header of this repository, but without the engine
  rvv      with the engine

parts, and their files in build/results/:
  tests    SciPy's own tests of everything that transforms     scipy_distro_tests.csv
  errors   rounding errors of cosine and sine transforms of
           float32, which the strictest test looks at          scipy_distro_float.csv

The tests take hours. The first run downloads the packages (scripts/ubuntu_ports.py).
"""

import csv
import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packaged_python as packaged
import toolchain
from packaged_python import Table
from toolchain import REPO

HERE = Path(__file__).resolve().parent
MODULE = f"fft/_pocketfft/pypocketfft{packaged.EXTENSION}"
OPTIONS = {
    "norvv": ["-DPOCKETFFT_NO_RVV"],
    "rvv": [],
}
# Bits of a vector register, for each module
SITUATIONS = {"distro": (0,), "norvv": (0,), "rvv": (0, *packaged.VECTOR_LENGTHS)}
TESTS = [
    *("scipy.fft", "scipy.fftpack", "scipy.signal.tests.test_short_time_fft"),
    *("scipy.signal.tests.test_spectral", "scipy.signal.tests.test_czt"),
]
# These two compare with results that have rounding errors themselves, and allow little more than
# those. docs/correctness-report.md has the numbers.
KNOWN_FAILURES = ("::test_definition[13-3-float32]", "::TestSTFT::test_roundtrip_scaling")


@functools.cache
def packages() -> dict[str, Path]:
    """Compile the modules. Returns the directory with scipy/ for each of them."""
    source = packaged.install("scipy") / "scipy/fft/_pocketfft/pypocketfft.cxx"
    directories = {"distro": packaged.MODULES}
    for name, options in OPTIONS.items():
        module = packaged.WORK / "scipy" / name / Path(MODULE).name
        # as in SciPy's meson.build
        options = [*options, "-DPOCKETFFT_PTHREADS", "-DPOCKETFFT_CACHE_SIZE=16", "-I", REPO]
        packaged.compile_module(source, module, [*options, "-I", packaged.ROOT / "usr/include"])
        directories[name] = packaged.replace_module("scipy", MODULE, module)
    return directories


def tests(jobs: int) -> Table:
    pytest = ["-m", "pytest", "-p", "no:cacheprovider", "-q", "-rfE", "--pyargs", *TESTS]

    def run(situation: tuple[str, int]) -> list[object]:
        name, vlen = situation
        command = packaged.python(vlen, *pytest, modules=[packages()[name]])
        cpu = packaged.cpu_name(vlen)
        return [name, cpu, *packaged.run_tests(f"scipy-{name}-{cpu}", command)]

    packages()
    situations = [(name, vlen) for name, some in SITUATIONS.items() for vlen in some]
    rows = list(toolchain.in_parallel(run, situations, jobs))
    columns = ("module", "cpu")
    return packaged.tests_table("scipy_distro_tests.csv", columns, rows, KNOWN_FAILURES)


def errors(jobs: int) -> Table:
    def run(situation: tuple[str, str, int]) -> list[list[str]]:
        code, name, vlen = situation
        script = [HERE / "float_errors.py", code]
        r = toolchain.run(packaged.python(vlen, *script, modules=[packages()[name]]))
        if r.status:
            raise RuntimeError(f"{toolchain.quote(r.command)}: status {r.status} {r.last_line()}")
        return list(csv.reader(r.output.splitlines()))

    packages()
    situations = [("scalar code", "norvv", 0), ("engine", "rvv", 256)]
    rows = [row for some in toolchain.in_parallel(run, situations, jobs) for row in some]
    columns = ("lengths", "above_1e-7", "mean_error_1e-7", "largest_error_1e-7", "note")
    return Table("scipy_distro_float.csv", ("module", "transform", "type", *columns), rows)


if __name__ == "__main__":
    parts = {"tests": tests, "errors": errors}
    toolchain.exit_with(functools.partial(packaged.main, __doc__, parts))
