#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Simulate the calls that depend on memory with gem5: a second opinion on the estimated cycles.

bench/cycles.py has no time for cache misses. Here a generic core waits for its caches and DRAM
(machine.py). The numbers are those of one call per point: the difference of a run with two calls
and a run with one.

experiments:
  calls     upstream's scalar code and the engine           build/results/gem5.csv
  strips    long lines, as a matrix with strips of columns
            that fill 256 or 512 bytes of a row             build/results/gem5_matrix.csv
  groups    transforms along columns, in groups of
            256 or 512 bytes                                build/results/gem5_width.csv

A simulation takes some minutes, all of them take many hours. Finished ones are kept in build/gem5/
until the program changes. bench/gem5/README.md says how to build gem5.
"""

import re
import shutil
import sys
from argparse import Namespace
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cases
import programs
import toolchain
from cases import Call
from programs import Object, Program
from toolchain import BUILD, REPO

MACHINE = REPO / "bench/gem5/machine.py"

# Options of machine.py. The machine out of order resembles an XuanTie C920v2.
PREFETCHING = ("--prefetch",)
OUT_OF_ORDER = (
    *("--cpu", "o3", "--vlen", "128", "--l1", "64KiB", "--l2", "2MiB"),
    *("--clock", "2.6GHz", "--mem", "DDR4_2400_8x8", "--prefetch"),
)
MACHINES = {
    "in order": (),
    "in order, prefetching": PREFETCHING,
    "in order, prefetching, half the bandwidth": (*PREFETCHING, "--mem", "LPDDR3_1600_1x32"),
    "in order, prefetching the next lines": ("--prefetch-next", "2"),
    "out of order, prefetching": OUT_OF_ORDER,
    "out of order, prefetching, L1 with 2 ways": (*OUT_OF_ORDER, "--l1ways", "2"),
}

STATISTICS = {
    "cycles_per_point": ["system.cpu.numCycles"],
    "instructions_per_point": ["simInsts"],
    "l1_misses_per_point": ["system.cpu.dcache.overallMisses::total"],
    "l2_misses_per_point": ["system.l2.overallMisses::total"],
    "dram_bytes_per_point": [
        "system.mem_ctrl.dram.dramBytesRead",
        "system.mem_ctrl.dram.dramBytesWritten",
    ],
}


class Simulation(NamedTuple):
    row: tuple[object, ...]  # the first columns of the result
    machine: str
    program: Program
    call: Call


# ---- programs ------------------------------------------------------------------------------------


def simulated_program(name: str, build: str, *options: str, headers: Path = REPO) -> Program:
    """bench/calls.cpp for a machine of gem5"""
    calls = Object("bench/calls.cpp", build, ("-O3", *options), headers)
    objects = (calls, Object("bench/gem5/hwcap.cpp", build))
    return Program(f"gem5/{name}", build, objects, ("-Wl,--wrap=getauxval",))


def headers_for_groups() -> Path:
    """The library with groups of POCKETFFT_RVV_GROUP_BYTES for any number of rows.

    The engine makes narrow groups for few rows, whatever the macro says. This experiment shows why.
    """
    directory = BUILD / "sources/groups"
    shutil.rmtree(directory, ignore_errors=True)
    shutil.copytree(REPO / "pocketfft_rvv", directory / "pocketfft_rvv")
    for name in ("pocketfft_hdronly.h", "pocketfft_rvv.h"):
        shutil.copy(REPO / name, directory)
    tuning = directory / "pocketfft_rvv/tuning.h"
    limit = r"(max_rows_of_narrow_group\(\) \{ return) \d+;"
    text, found = re.subn(limit, r"\1 0;", tuning.read_text())
    if found != 1:
        raise RuntimeError("max_rows_of_narrow_group() is not in pocketfft_rvv/tuning.h")
    tuning.write_text(text)
    return directory


# ---- experiments ---------------------------------------------------------------------------------


def calls_experiment(args: Namespace) -> Iterator[Simulation]:
    """Lines and the columns of an image, with scalar code and with the engine"""
    programs_ = {"scalar": simulated_program("scalar", "clang-scalar")}
    if args.baseline:
        headers = cases.headers_of(args.baseline)
        programs_["baseline"] = simulated_program("baseline", "clang-whole", headers=headers)
    programs_["engine"] = simulated_program("engine", "clang-whole")
    image = "1024,256"
    shapes = {
        "in order": ("1,1024", "1,4096", "1,16384", "1,65536", "1,262144", "32,1024", image),
        "in order, prefetching": ("1,4096", "1,65536", "1,262144", image),
        "out of order, prefetching": ("1,1024", "1,4096", "1,65536", "1,262144"),
        "in order, prefetching, half the bandwidth": ("1,65536", "1,262144", image),
    }
    for machine, some in shapes.items():
        for shape in some:
            call = Call("numpy-fft", "double", shape, "0" if shape == image else "1")
            for code, program in programs_.items():
                yield Simulation((machine, shape, call.axes, code), machine, program, call)


def strips_experiment(args: Namespace) -> Iterator[Simulation]:
    lengths = {
        "in order": (16384, 65536, 262144, 524288),
        "in order, prefetching": (16384, 65536, 262144, 524288, 1048576),
        "in order, prefetching, half the bandwidth": (16384, 65536, 262144),
        "out of order, prefetching": (16384, 65536, 262144, 524288),
    }
    for machine, some in lengths.items():
        for n in some:
            call = Call("numpy-fft", "double", f"1,{n}", "1")
            for width in (256, 512):
                macro = f"-DPOCKETFFT_RVV_STRIP_BYTES={width}"
                program = simulated_program(f"strips-{width}", "clang-whole", macro)
                yield Simulation((machine, call.shape, width), machine, program, call)


def groups_experiment(args: Namespace) -> Iterator[Simulation]:
    in_order, next_lines = "in order", "in order, prefetching the next lines"
    two_ways = "out of order, prefetching, L1 with 2 ways"
    others = {  # than the two machines that simulate all shapes
        "64,64": (two_ways,),
        "128,128": (two_ways,),
        "200,256": (),
        "256,256": (in_order, next_lines, two_ways),
        "288,256": (in_order, two_ways),
        "320,320": (in_order, two_ways),
        "384,384": (two_ways,),
        "480,640": (two_ways,),
        "512,512": (in_order, next_lines, two_ways),
        "640,480": (two_ways,),
        "1024,256": (in_order,),
        "2048,128": (in_order,),
        "4096,64": (in_order,),
    }
    calls = {Call("numpy-fft", "double", shape, "0"): some for shape, some in others.items()}
    calls |= {Call("numpy-rfft", "double", s, "0"): (two_ways,) for s in ("512,512", "640,640")}
    headers = headers_for_groups()
    for call, some in calls.items():
        name = call.call.removeprefix("numpy-")
        for machine in ("in order, prefetching", "out of order, prefetching", *some):
            for width in (256, 512):
                macro = f"-DPOCKETFFT_RVV_GROUP_BYTES={width}"
                program = simulated_program(
                    f"groups-{width}", "clang-whole", macro, headers=headers
                )
                row = (name, machine, call.shape, call.axes, width)
                yield Simulation(row, machine, program, call)


class Experiment(NamedTuple):
    simulations: Callable[[Namespace], Iterator[Simulation]]
    result: str  # file
    columns: tuple[str, ...]  # before those of STATISTICS


EXPERIMENTS = {
    "calls": Experiment(calls_experiment, "gem5.csv", ("machine", "shape", "axis", "code")),
    "strips": Experiment(strips_experiment, "gem5_matrix.csv", ("machine", "shape", "strip_bytes")),
    "groups": Experiment(
        groups_experiment, "gem5_width.csv", ("call", "machine", "shape", "axis", "group_bytes")
    ),
}


# ---- running gem5 --------------------------------------------------------------------------------


def is_finished(statistics: Path, program: Program) -> bool:
    """Whether there is a complete simulation of this program."""
    return (
        statistics.exists()
        and "End Simulation Statistics" in statistics.read_text()
        and statistics.stat().st_mtime > max(program.path.stat().st_mtime, MACHINE.stat().st_mtime)
    )


def simulate(simulation: Simulation, calls: int) -> dict[str, float]:
    """The statistics of a program that makes so many calls."""
    _, machine, program, call = simulation
    name = f"{machine} {call} {program.path.name} {calls}"
    directory = BUILD / "gem5" / re.sub(r"\W+", "-", name)
    statistics = directory / "stats.txt"
    if not is_finished(statistics, program):
        start = [toolchain.find("gem5"), "--quiet", "--outdir", directory, MACHINE]
        r = toolchain.run([*start, *MACHINES[machine], "--", program.path, *call.arguments(calls)])
        if r.status:
            raise RuntimeError(f"{toolchain.quote(r.command)}: status {r.status} {r.last_line()}")
    text = statistics.read_text()
    return {
        column: sum(float(re.search(rf"^{re.escape(n)}\s+(\S+)", text, re.M)[1]) for n in names)
        for column, names in STATISTICS.items()
    }


def per_point(simulation: Simulation) -> dict[str, float]:
    """What the second call of a program costs."""
    one, two = simulate(simulation, 1), simulate(simulation, 2)
    return {column: (two[column] - one[column]) / simulation.call.elements for column in one}


def parse_arguments() -> Namespace:
    parser = toolchain.argument_parser(__doc__)
    parser.add_argument("experiments", nargs="*", metavar="experiment", help="all if none is named")
    cases.add_options(parser)
    args = cases.parse(parser)
    if unknown := [name for name in args.experiments if name not in EXPERIMENTS]:
        parser.error(f"unknown experiment {', '.join(unknown)}")
    return args


def run_experiment(name: str, wanted: list[Simulation], args: Namespace) -> int:
    """Simulate, print and write the results. Returns the exit status."""
    experiment = EXPERIMENTS[name]
    programs.build((s.program for s in wanted), args.jobs)
    rows = []
    columns = [c for c in STATISTICS if name == "calls" or c != "instructions_per_point"]
    results = toolchain.in_parallel(per_point, wanted, args.jobs)
    for s, numbers in zip(wanted, results, strict=True):
        rows.append([*s.row, *(f"{numbers[column]:.4g}" for column in columns)])
        print(*rows[-1], sep=" | ", flush=True)
    return cases.write(args, experiment.result, [*experiment.columns, *columns], rows)


def main() -> int:
    args = parse_arguments()
    toolchain.find("gem5")
    wanted = {
        name: [
            s for s in EXPERIMENTS[name].simulations(args) if args.only in " ".join(map(str, s.row))
        ]
        for name in args.experiments or EXPERIMENTS
    }
    if not any(wanted.values()):
        raise toolchain.Missing(f"no simulation contains {args.only}")
    return max(run_experiment(name, some, args) for name, some in wanted.items() if some)


if __name__ == "__main__":
    toolchain.exit_with(main)
