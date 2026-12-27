#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Measure how large and how slow to compile a module becomes with the engine.

bench/module.cpp needs what NumPy's module needs. It is compiled in the two ways of the packages of
Linux distributions, by GCC with a choice at run time and by clang with V for everything, with
upstream's scalar code and with the engine. The result is build/results/code_size.csv.
"""

import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cases
import toolchain
from toolchain import BUILD, REPO

RESULT = "code_size.csv"
HEADER = ["compiler", "build", "level", "code", "bytes", "cpu_seconds"]
BUILDS = {"GCC": "gcc-dispatch", "clang": "clang-whole"}


def compile_module(build: str, level: str, code: str, headers: Path) -> tuple[int, float]:
    """Bytes of machine code and constants, and the seconds of processor time that it took."""
    scalar = ["-DPOCKETFFT_NO_RVV"] if code == "scalar" else []
    object_file = BUILD / "module.o"
    object_file.parent.mkdir(exist_ok=True)
    command = [*toolchain.compiler(build), "-std=c++17", "-fPIC", level, *scalar, "-I", headers]
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
    r = toolchain.run([*command, "-c", REPO / "bench/module.cpp", "-o", object_file])
    seconds = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - before
    if r.status:
        raise RuntimeError(f"{toolchain.quote(r.command)}\n{r.errors[:2000]}")
    return toolchain.code_size(object_file), seconds


def main() -> int:
    parser = toolchain.argument_parser(__doc__)
    cases.add_options(parser, jobs=False)  # one compiler at a time, because its time is measured
    args = cases.parse(parser)
    headers = cases.headers(args)
    rows = []
    for compiler, build in BUILDS.items():
        for level in ("-O2", "-O3"):
            for code in ("scalar", *(["baseline"] if args.baseline else []), "engine"):
                label = f"{compiler} {level} {code}"
                if args.only not in label:
                    continue
                size, seconds = compile_module(build, level, code, headers[code == "baseline"])
                rows.append([compiler, build, level, code, size, f"{seconds:.1f}"])
                print(f"{label:22} {size:>9,} bytes {seconds:5.1f} s", flush=True)
    return cases.write(args, RESULT, HEADER, rows)


if __name__ == "__main__":
    toolchain.exit_with(main)
