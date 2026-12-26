#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Estimate the cycles of the calls that NumPy, PyTorch and SciPy make, on four real cores.

An instruction count cannot tell a cheap vector instruction from an expensive one, nor a transform
that stays in the cache from one that does not. The QEMU plugin rvvcost charges each vector
instruction the cost that was measured on a core, and simulates the caches of that core
(plugins/README.md). bench/calls.txt has the calls. The numbers are those of one call: the
difference of two runs with different numbers of repetitions.

versions of the code, compiled by clang with V if nothing else is said:
  scalar             upstream's code, without V
  compiler           upstream's code; the compiler may make vector code of it
  engine             this library
  engine, 16 plans   the same for one line, if NumPy kept 16 plans as SciPy does
  GCC, scalar        upstream's code, compiled by GCC without V
  GCC, engine        this library, compiled by GCC without V, with a choice at run time
  baseline, and GCC, baseline: the engine of the commit that --baseline names

The result is build/results/cycles.csv. It takes about an hour on three processors and needs
plugins/build.sh before. For work on the engine:

  bench/cycles.py --baseline HEAD --only "numpy-fft double 64"
"""

import itertools
import sys
from argparse import Namespace
from dataclasses import astuple, fields
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
import cases
import programs
import rvvcost
import toolchain
from cases import Call
from programs import Program

RESULT = "cycles.csv"

# The columns that are measured, and their names in what rvvcost.per_call() returns
MEASURED = {
    "cycles": ["cycles.serial"],
    "cycles_overlapped": ["cycles.overlapped"],
    "vload": ["cycles.vload"],
    "vstore": ["cycles.vstore"],
    "varith": ["cycles.varith"],
    "scalar_memory": ["cycles.smem"],
    "scalar_other": ["cycles.salu", "cycles.vset"],
    "instructions": ["insns.total"],
    "l1_misses": ["mem.l1miss"],
    "l2_misses": ["mem.l2miss"],
    "dram_bytes": ["mem.dram"],
    "tlb_misses": ["mem.tlbmiss"],
}

HEADER = [*(field.name for field in fields(Call)), "code", "core", "vlen", *MEASURED]

# Codes that show how much depends on the compiler: one core in order and one out of order are
# enough. The others are measured on all cores.
ON_ALL_CORES = ("scalar", "engine", "baseline")
TWO_CORES = ("x60", "c920v2")

OTHERS = ("scalar", "baseline")  # whose cycles are printed as multiples of the engine's

# A run transforms so many numbers, or 512 arrays if they are small, which takes seconds; the scalar
# code a quarter of that.
NUMBERS = 1 << 18
MOST_REPETITIONS = 512


class Job(NamedTuple):
    call: Call
    core: str
    code: str  # a name of the list above
    program: Program


def jobs(args: Namespace) -> list[Job]:
    """What is measured, in the order of the result file."""
    headers = cases.headers(args)
    return [
        Job(call, core, name, code.program(call, headers))
        for call in cases.calls(args.only)
        for core in rvvcost.CORES
        for name, code in cases.codes(args).items()
        if (name in ON_ALL_CORES or core in TWO_CORES)
        and (name != "engine, 16 plans" or (call.is_numpy and call.shape.startswith("1,")))
    ]


def measure(job: Job) -> dict | None:
    """What the plugin says about one repetition; nothing if the program fails."""
    repetitions = max(1, min(MOST_REPETITIONS, NUMBERS // job.call.elements))
    if job.code.endswith("scalar"):
        repetitions = max(1, repetitions // 4)
    try:
        return rvvcost.per_call(
            job.core, lambda n: [job.program.path, *job.call.arguments(n)], 1, 1 + repetitions
        )
    except RuntimeError as e:
        print(f"FAILED  {job.call}, {job.code}, {job.core}: {e}", file=sys.stderr)
        return None


def row(job: Job, cost: dict) -> list[object]:
    """A line of the result file"""
    where = [*astuple(job.call), job.code, job.core, rvvcost.CORES[job.core].vlen]
    return [*where, *(f"{sum(cost[key] for key in keys):.0f}" for keys in MEASURED.values())]


def describe(call: Call, cycles: dict[tuple[str, str], float]) -> str:
    """The engine's cycles on each core, and those of others over them. cycles: by core and code"""
    parts = [f"{call!s:34}"]
    for core in rvvcost.CORES:
        if engine := cycles.get((core, "engine")):
            others = [cycles[core, c] / engine for c in OTHERS if (core, c) in cycles]
            parts.append(f"{core} {engine:,.0f} " + " ".join(f"{ratio:.2f}" for ratio in others))
    return " | ".join(parts)


def main() -> int:
    parser = toolchain.argument_parser(__doc__)
    cases.add_options(parser)
    args = cases.parse(parser)
    toolchain.need_plugin(rvvcost.PLUGIN)
    wanted = jobs(args)
    programs.build((job.program for job in wanted), args.jobs)

    others = ", ".join(name for name in OTHERS if name in cases.codes(args))
    print(f"for each core: cycles with the engine, and how many times as many with: {others}")
    costs = zip(wanted, toolchain.in_parallel(measure, wanted, args.jobs), strict=True)
    rows, warnings = [], set()
    for call, of_call in itertools.groupby(costs, lambda pair: pair[0].call):
        measured = {job: cost for job, cost in of_call if cost}
        rows += [row(job, cost) for job, cost in measured.items()]
        warnings |= {
            f"{j.core}: {text}" for j, cost in measured.items() for text in cost["warnings"]
        }
        cycles = {(job.core, job.code): cost["cycles.serial"] for job, cost in measured.items()}
        print(describe(call, cycles), flush=True)
    for warning in sorted(warnings):
        print(f"warning: {warning}", file=sys.stderr)
    return cases.write(args, RESULT, HEADER, rows, failed=len(wanted) - len(rows))


if __name__ == "__main__":
    toolchain.exit_with(main)
