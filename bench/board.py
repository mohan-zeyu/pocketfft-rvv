#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Measure the calls of bench/calls.txt on a RISC-V machine, next to the estimates for its core.

  bench/board.py --core x60 --cpu 2

For each call and compiler this prints the time with the engine, how many times as long the scalar
code takes, and in brackets how many times as long it was estimated to take (results/cycles.csv).
Every program runs five times, in turn with the others, and the median counts; the result file has
the fastest run, too.

One compiler is enough: what needs the other one is left out. The machine should be idle and have a
fixed clock (docs/hardware-run-guide.md). It takes about a quarter of an hour. The results are
build/results/board.csv, and board.txt with a description of the machine.
"""

import platform
import re
import shutil
import statistics
import sys
from argparse import Namespace
from dataclasses import astuple, fields
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cases
import programs
import result_files
import toolchain
from cases import Call, Code
from toolchain import Missing

RESULT = "board.csv"
HEADER = [
    *(field.name for field in fields(Call)),
    *("code", "repetitions", "ns_fastest", "ns_median"),
]
# The versions of the code for each compiler: the engine, and what it is compared with
VERSIONS = {
    "clang": ("engine", ("scalar", "baseline")),
    "gcc": ("GCC, engine", ("GCC, scalar", "GCC, baseline")),
}
CORES = ("x60", "c920v2", "x100", "p870")

RUNS = 5
MOST_REPETITIONS = 1 << 24


class Time(NamedTuple):
    repetitions: int
    fastest: float  # nanoseconds of one repetition
    median: float


def nanoseconds(command: list[str], call: Call, repetitions: int) -> float:
    """The time of one repetition as bench/calls.cpp reports it."""
    r = toolchain.run([*command, *call.arguments(repetitions), "time"])
    if r.status:
        raise RuntimeError(f"{toolchain.quote(r.command)}: exit status {r.status} {r.last_line()}")
    return float(re.match(r"([\d.]+) ns", r.output)[1])


def repetitions_for(command: list[str], call: Call, seconds: float) -> int:
    """How many repetitions take about so many seconds."""
    wanted = seconds * 1e9
    n = 1
    while (time := nanoseconds(command, call, n)) * n < wanted / 8 and n < MOST_REPETITIONS:
        n *= 4
    return max(1, int(wanted / max(time, 1)))


def measure(commands: dict[str, list[str]], call: Call, seconds: float) -> dict[str, Time]:
    """The times of a call with all versions of the code."""
    repetitions = {name: repetitions_for(c, call, seconds) for name, c in commands.items()}
    times: dict[str, list[float]] = {name: [] for name in commands}
    for _ in range(RUNS):
        for name, command in commands.items():
            times[name].append(nanoseconds(command, call, repetitions[name]))
    return {n: Time(repetitions[n], min(t), statistics.median(t)) for n, t in times.items()}


def estimates(core: str | None) -> dict[tuple[str, str], float]:
    """Cycles by call and code"""
    if not core:
        return {}
    rows = result_files.read(result_files.PUBLISHED / "cycles.csv")
    calls = [Call(*(r[field.name] for field in fields(Call))) for r in rows]
    return {
        (str(call), r["code"]): float(r["cycles"])
        for call, r in zip(calls, rows, strict=True)
        if r["core"] == core
    }


def describe(call: Call, times: dict[str, Time], estimated: dict[tuple[str, str], float]) -> str:
    """A line of the table"""
    parts = [f"{call!s:34}"]
    for compiler, (engine, others) in VERSIONS.items():
        if engine not in times:
            continue
        part = f"{compiler}: {times[engine].median:,.0f} ns"
        for other in others:
            if other in times:
                part += f" {times[other].median / times[engine].median:.2f}"
            if (str(call), other) in estimated:
                ratio = estimated[str(call), other] / estimated[str(call), engine]
                part += f" ({ratio:.2f})"
        parts.append(part)
    return " | ".join(parts)


def installed_compilers() -> list[str]:
    found = []
    for compiler in VERSIONS:
        try:
            toolchain.find(compiler)
        except Missing as e:
            print(f"left out: {e}", file=sys.stderr)
        else:
            found.append(compiler)
    if not found:
        raise Missing("there is no compiler to measure with")
    return found


def describe_machine(compilers: list[str], cpu: int | None) -> str:
    """The system, the compilers, the processor and its clock."""
    lines = [platform.platform(), *map(toolchain.version, compilers)]
    lines.append(f"commit {result_files.commit()}")
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        about = re.compile(r"(isa|uarch|model name|mmu)\b")
        lines += sorted(set(filter(about.match, cpuinfo.read_text().splitlines())))
    clock = Path(f"/sys/devices/system/cpu/cpu{cpu or 0}/cpufreq")
    for name in ("scaling_governor", "scaling_cur_freq", "cpuinfo_max_freq"):
        if (clock / name).exists():
            lines.append(f"{name}: {(clock / name).read_text().strip()}")
    return "\n".join(lines) + "\n"


def parse_arguments() -> Namespace:
    parser = toolchain.argument_parser(__doc__)
    parser.add_argument("--core", choices=CORES, help="show the estimates for this core, too")
    parser.add_argument("--cpu", type=int, help="run on this processor (needs taskset)")
    parser.add_argument(
        "--seconds", type=float, default=0.1, help="length of one measurement (%(default)s)"
    )
    cases.add_selection(parser)
    return parser.parse_args()


def start_of_commands(cpu: int | None) -> list[str]:
    if cpu is None:
        return toolchain.native_runner()
    if not shutil.which("taskset"):
        raise Missing("taskset is missing, which --cpu needs (Ubuntu: apt-get install util-linux)")
    return ["taskset", "-c", str(cpu), *toolchain.native_runner()]


def main() -> int:
    args = parse_arguments()
    compilers, start = installed_compilers(), start_of_commands(args.cpu)
    names = [name for c in compilers for name in (VERSIONS[c][0], *VERSIONS[c][1])]
    codes: dict[str, Code] = {n: c for n, c in cases.codes(args).items() if n in names}
    headers, calls = cases.headers(args), cases.calls(args.only)
    made = {
        (call, name): code.program(call, headers) for call in calls for name, code in codes.items()
    }
    programs.build(made.values(), toolchain.JOBS)

    estimated = estimates(args.core)
    rows = []
    for call in calls:
        commands = {name: [*start, str(made[call, name].path)] for name in codes}
        times = measure(commands, call, args.seconds)
        rows += [
            [*astuple(call), name, n, f"{fastest:.1f}", f"{median:.1f}"]
            for name, (n, fastest, median) in times.items()
        ]
        print(describe(call, times, estimated), flush=True)
    path = result_files.write(RESULT, HEADER, rows)
    path.with_suffix(".txt").write_text(describe_machine(compilers, args.cpu))
    print(f"{toolchain.relative(path)}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    toolchain.exit_with(main)
