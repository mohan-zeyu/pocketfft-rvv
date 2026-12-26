#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Count the instructions of whole calls on x86-64, AArch64 and riscv64.

On x86-64 and AArch64 the header does what upstream's does. Its vector code transforms several lines
at a time, one in each lane, so a call with a single line has none. "scalar" is the same header
without this code. A count compares work, not time: an instruction of RVV can work on a group of up
to eight registers. bench/cycles.py takes that into account.

The result is build/results/architectures.csv. It needs plugins/build.sh before, and the emulators
of all three architectures. GCC compiles all programs with -O3.
"""

import re
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cases
import programs
import toolchain
from cases import Call
from programs import Program

RESULT = "architectures.csv"
HEADER = ["architecture", "code", "compiler", "call", "type", "shape", "axes", "instructions"]
PLUGIN = toolchain.BUILD / "plugins/libinstruction_classes.so"
REPETITIONS = 10

CALLS = (  # those of the table in README.md
    Call("numpy-fft", "double", "1,1024", "1"),
    Call("numpy-fft", "double", "1024,64", "0"),
    Call("numpy-rfft", "double", "32,2048", "1"),
    Call("torch-r2c", "float", "128,400", "1"),
    Call("torch-r2c", "float", "4,32,64,64", "2,3"),
    Call("dct2", "double", "256,256", "0,1"),
)


class Code(NamedTuple):
    architecture: str
    name: str
    build: str  # see scripts/toolchain.py
    options: tuple[str, ...] = ()
    vlen: int = 0  # of riscv64; 0: a processor without V

    def program(self, call: Call) -> Program:
        keeps_plans = ("-DPOCKETFFT_CACHE_SIZE=16",) if call.is_scipy else ()
        name = "-".join(
            [self.build, *["scalar"] * bool(self.options), *["keeps-plans"] * call.is_scipy]
        )
        return programs.calls(self.build, "-O3", *self.options, *keeps_plans, name=name)

    def emulation(self) -> list[str]:
        if self.architecture == "riscv64":
            return toolchain.riscv_emulation(self.vlen)
        return [toolchain.find(EMULATORS[self.architecture]), "-cpu", "max"]


EMULATORS = {"x86-64": "qemu-x86_64", "AArch64": "qemu-aarch64"}
SCALAR = ("-DPOCKETFFT_NO_VECTORS",)
CODES = (
    Code("x86-64", "scalar", "x86-64", SCALAR),
    Code("x86-64", "SSE2", "x86-64"),
    Code("x86-64", "AVX2", "x86-64-v3"),
    Code("AArch64", "scalar", "aarch64", SCALAR),
    Code("AArch64", "NEON", "aarch64"),
    Code("riscv64", "scalar", "gcc-scalar"),
    Code("riscv64", "engine, 128 bits", "gcc-dispatch", vlen=128),
    Code("riscv64", "engine, 256 bits", "gcc-dispatch", vlen=256),
    Code("riscv64", "engine, 512 bits", "gcc-dispatch", vlen=512),
)


class Job(NamedTuple):
    code: Code
    call: Call
    program: Program

    def __str__(self) -> str:
        return f"{self.code.architecture:8} {self.code.name:17} {self.call!s:30}"


def executed(job: Job, repetitions: int) -> int:
    """All instructions of a program that makes the call so many times."""
    with tempfile.NamedTemporaryFile("r", suffix=".txt") as log:
        emulator, *cpu = job.code.emulation()
        plugin = ["-plugin", PLUGIN, "-d", "plugin", "-D", log.name]
        program = [job.program.path, *job.call.arguments(repetitions)]
        r = toolchain.run([emulator, *plugin, *cpu, *program])
        total = re.search(r"total=(\d+)", log.read())
    if r.status or not total:
        raise RuntimeError(f"{toolchain.quote(r.command)}: status {r.status}: {r.last_line()}")
    return int(total[1])


def count(job: Job) -> int:
    """The instructions of one call. What the program does only once cancels."""
    return round((executed(job, 1 + REPETITIONS) - executed(job, 1)) / REPETITIONS)


def main() -> int:
    parser = toolchain.argument_parser(__doc__)
    cases.add_options(parser, baseline=False)
    args = cases.parse(parser)
    if not PLUGIN.exists():
        raise toolchain.Missing(f"{toolchain.relative(PLUGIN)} is missing: run plugins/build.sh")
    jobs = [Job(code, call, code.program(call)) for code in CODES for call in CALLS]
    jobs = [job for job in jobs if args.only in str(job)]
    if not jobs:
        raise toolchain.Missing(f"nothing contains {args.only}")
    programs.build((job.program for job in jobs), args.jobs)
    rows = []
    for job, number in zip(jobs, toolchain.in_parallel(count, jobs, args.jobs), strict=True):
        compiler = programs.version_of(toolchain.compiler(job.code.build)[0]).splitlines()[0]
        call = job.call
        rows.append([*job.code[:2], compiler, call.call, call.type, call.shape, call.axes, number])
        print(f"{job} {number:>12,}", flush=True)
    return cases.write(args, RESULT, HEADER, rows)


if __name__ == "__main__":
    toolchain.exit_with(main)
