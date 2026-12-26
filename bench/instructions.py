#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Count the instructions of transforms, for lengths that reach every kind of pass.

A count is exact and repeatable, unlike a time, and takes minutes instead of an hour. So it shows at
once what a change of the engine does to other lengths and vector lengths. It is no measure of
speed: vector instructions cost more than others (bench/cycles.py).

kinds, and their names in bench/calls.cpp:
  x2c             plan-c2c: one line in place, with a plan that exists
  c2c, r2c, c2r   torch-c2c and others: the public functions, which make a plan in every call

x2c and c2r multiply with a factor, as numpy.fft.ifft and irfft do.

The result is build/results/instructions.csv. It needs plugins/build.sh before.
"""

import itertools
import sys
from argparse import Namespace
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
import cases
import programs
import rvvcost
import toolchain
from cases import Call, Code
from programs import Program

RESULT = "instructions.csv"
HEADER = ["build", "compiler", "kind", "type", "n", "factors", "cpu", "instructions"]

FUNCTIONS = {"x2c": "plan-c2c", "c2c": "torch-c2c", "r2c": "torch-r2c", "c2r": "torch-c2r"}
FACTORS = {
    64: "2^6",
    256: "2^8",
    1024: "2^10",
    4096: "2^12",
    65536: "2^16",
    1000: "2^3 5^3",
    3125: "5^5",
    3888: "2^4 3^5",
    48000: "2^7 3 5^3",
    2401: "7^4",
    3087: "3^2 7^3",
    4410: "2 3^2 5 7^2",
    44100: "2^2 3^2 5^2 7^2",
    1331: "11^3",
    3993: "3 11^3",
    2197: "13^3",
    4199: "13 17 19",
    4099: "prime (Bluestein)",
    10007: "prime (Bluestein)",
}
IN_FLOAT = (4096, 44100, 4199, 4099)

VECTOR_LENGTHS = (0, 128, 256, 512)  # 0: a processor without V
REPETITIONS = 10
CORE = "x60"  # the plugin wants to know one; it makes no difference for the number of instructions


class Job(NamedTuple):
    build: str
    kind: str
    type: str
    n: int
    vlen: int
    program: Program


def jobs(args: Namespace) -> list[Job]:
    headers = cases.headers(args)
    baselines = ("baseline",) if args.baseline else ()
    found = []
    for compiler, code in itertools.product(("gcc", "clang"), ("scalar", "dispatch", *baselines)):
        build = f"{compiler}-{'scalar' if code == 'scalar' else 'dispatch'}"
        for kind, type_, n in itertools.product(FUNCTIONS, ("double", "float"), FACTORS):
            if type_ == "double" or n in IN_FLOAT:
                call = Call(FUNCTIONS[kind], type_, str(n), "0")
                program = Code(build, baseline=code == "baseline").program(call, headers)
                vector_lengths = VECTOR_LENGTHS[:1] if code == "scalar" else VECTOR_LENGTHS
                for vlen in vector_lengths:
                    found.append(Job(f"{compiler}-{code}", kind, type_, n, vlen, program))
    return [job for job in found if args.only in " ".join(map(str, job[:5]))]


def count(job: Job) -> int:
    """The instructions of one transform."""
    call = Call(FUNCTIONS[job.kind], job.type, str(job.n), "0")
    cost = rvvcost.per_call(
        CORE, lambda n: [job.program.path, *call.arguments(n)], 1, 1 + REPETITIONS, job.vlen
    )
    return round(cost["insns.total"])


def main() -> int:
    parser = toolchain.argument_parser(__doc__)
    cases.add_options(parser)
    args = cases.parse(parser)
    toolchain.need_plugin(rvvcost.PLUGIN)
    wanted = jobs(args)
    if not wanted:
        raise toolchain.Missing(f"nothing contains {args.only}")
    programs.build((job.program for job in wanted), args.jobs)
    rows = []
    for job, number in zip(wanted, toolchain.in_parallel(count, wanted, args.jobs), strict=True):
        compiler = toolchain.version(job.build.partition("-")[0])
        cpu = f"VLEN {job.vlen}" if job.vlen else "no V"
        rows.append([job.build, compiler, *job[1:4], FACTORS[job.n], cpu, number])
        if args.only or args.baseline:
            print(f"{job.build:16} {job.kind} {job.type:6} {job.n:6} {cpu:9} {number:>12,}")
    return cases.write(args, RESULT, HEADER, rows)


if __name__ == "__main__":
    toolchain.exit_with(main)
