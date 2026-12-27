#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Put the engine into the NumPy of Ubuntu 25.04 for riscv64, test it and count instructions.

NumPy has pocketfft in one module, numpy/fft/_pocketfft_umath. It is compiled again from the source
of the package and replaced in a copy of the package. Nothing is installed.

modules:
  distro          as Ubuntu ships it
  stock-rebuild   the same source, compiled here: does the way to compile it matter?
  rvv             the same with the header of this repository

parts, and their files in build/results/:
  sizes    bytes of the module                           numpy_distro_builds.csv
  tests    NumPy's own tests of numpy.fft                numpy_distro_tests.csv
  counts   instructions of calls from Python; this
           needs plugins/build.sh                        numpy_distro_counts.csv

The first run downloads the packages (scripts/ubuntu_ports.py).
"""

import functools
import itertools
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packaged_python as packaged
import toolchain
from packaged_python import Table
from toolchain import REPO

HERE = Path(__file__).resolve().parent
MODULE = f"fft/_pocketfft_umath{packaged.EXTENSION}"

# Where the tests run, and where instructions are counted: bits of a vector register
TESTS = {
    "distro": (0, 256),
    "stock-rebuild": (0, 256),
    "rvv": (0, *packaged.VECTOR_LENGTHS),
}
COUNTS = {"distro": (0, 128, 256, 512), "stock-rebuild": (256,), "rvv": (0, 128, 256, 512)}

LENGTHS = (1024, 4096, 65536, 1000, 44100, 4099)
CALLS = [*itertools.product(("fft", "rfft", "irfft"), LENGTHS), ("fft2d", 1024)]
NUMBERS = 1 << 18  # that the repetitions of a call transform together
CORE = "x60"  # the plugin wants to know one; the number of instructions does not depend on it


@functools.cache
def packages() -> dict[str, Path]:
    """Compile the modules. Returns the directory with numpy/ for each of them."""
    source = packaged.install("numpy")
    headers = {"stock-rebuild": source / "numpy/fft/pocketfft", "rvv": REPO}
    directories = {"distro": packaged.MODULES}
    for name, header in headers.items():
        directory = packaged.WORK / "numpy" / name
        directory.mkdir(parents=True, exist_ok=True)
        # The file includes "pocketfft/pocketfft_hdronly.h", which is looked for beside it first.
        copy = directory / "_pocketfft_umath.cpp"
        shutil.copyfile(source / "numpy/fft/_pocketfft_umath.cpp", copy)
        link = directory / "pocketfft"
        link.unlink(missing_ok=True)
        link.symlink_to(header)
        module = directory / Path(MODULE).name
        includes = ["-I", HERE, "-I", packaged.MODULES / "numpy/_core/include"]
        packaged.compile_module(copy, module, includes)
        directories[name] = packaged.replace_module("numpy", MODULE, module)
    return directories


def sizes(jobs: int) -> Table:
    rows = [[name, (d / "numpy" / MODULE).stat().st_size] for name, d in packages().items()]
    return Table("numpy_distro_builds.csv", ("variant", "module_bytes"), rows)


def tests(jobs: int) -> Table:
    pytest = ["-m", "pytest", "-p", "no:cacheprovider", "-q", "-rfE", "--pyargs", "numpy.fft"]

    def run(situation: tuple[str, int]) -> list[object]:
        name, vlen = situation
        command = packaged.python(vlen, *pytest, modules=[packages()[name]])
        cpu = packaged.cpu_name(vlen)
        return [name, cpu, *packaged.run_tests(f"numpy-{name}-{cpu}", command)]

    packages()
    situations = [(name, vlen) for name, some in TESTS.items() for vlen in some]
    rows = list(toolchain.in_parallel(run, situations, jobs))
    return packaged.tests_table("numpy_distro_tests.csv", ("variant", "cpu"), rows)


def count(name: str, vlen: int) -> list[int]:
    """The instructions of each call in CALLS"""
    lines = {"fft2d": 64}
    repetitions = [max(1, NUMBERS // (n * lines.get(function, 1))) for function, n in CALLS]
    calls = [f"{f},{n},{r}" for (f, n), r in zip(CALLS, repetitions, strict=True)]
    directory = packages()[name]
    command = [HERE / "count.py", directory, *calls]
    numbers, output = packaged.count_calls(CORE, command, repetitions, vlen)
    if output != str(directory / "numpy" / MODULE):
        raise RuntimeError(f"{name}: the module that ran is {output}")
    return [round(call["insns.total"]) for call in numbers]


def counts(jobs: int) -> Table:
    packages()
    situations = [(name, vlen) for name, some in COUNTS.items() for vlen in some]
    results = toolchain.in_parallel(lambda s: count(*s), situations, jobs)
    counted = dict(zip(situations, results, strict=True))
    rows = []
    for (name, vlen), numbers in counted.items():
        where = [name, packaged.cpu_name(vlen)]
        ubuntu = counted["distro", vlen]
        for (function, n), number, other in zip(CALLS, numbers, ubuntu, strict=True):
            rows.append([*where, function, n, number, f"{other / number:.3f}"])
    header = ("variant", "cpu", "case", "n", "instructions", "distro_over_variant")
    return Table("numpy_distro_counts.csv", header, rows)


if __name__ == "__main__":
    parts = {"sizes": sizes, "tests": tests, "counts": counts}
    toolchain.exit_with(functools.partial(packaged.main, __doc__, parts))
