# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""What the measurements compare: the calls, and the versions of the code that make them."""

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import programs
import result_files
import toolchain
from programs import Program
from toolchain import BUILD, REPO, Missing

# ---- calls ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Call:
    """A line of bench/calls.txt with one of its types and shapes. bench/calls.cpp makes it."""

    call: str  # the function
    type: str
    shape: str
    axes: str

    @property
    def elements(self) -> int:
        return math.prod(map(int, self.shape.split(",")))

    @property
    def is_numpy(self) -> bool:
        return self.call.startswith("numpy")

    @property
    def is_scipy(self) -> bool:
        return self.call.startswith(("dct", "dst", "fftpack"))

    def arguments(self, repetitions: int) -> list[str]:
        return [self.call, self.type, self.shape, self.axes, str(repetitions)]

    def __str__(self) -> str:
        return f"{self.call} {self.type} {self.shape} {self.axes}"


def calls(only: str = "") -> list[Call]:
    """The calls of bench/calls.txt whose text contains `only`."""
    found = []
    for line in (REPO / "bench/calls.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            function, types, axes, *shapes = line.split()
            found += [Call(function, t, shape, axes) for t in types.split(",") for shape in shapes]
    found = [call for call in found if only in str(call)]
    if not found:
        raise Missing(f"no call in bench/calls.txt contains {only}")
    return found


# ---- versions of the code ------------------------------------------------------------------------


@dataclass(frozen=True)
class Code:
    build: str  # see scripts/toolchain.py
    baseline: bool = False  # with the headers of the commit that --baseline names
    keeps_plans: bool = False  # as SciPy does it: 16 plans

    def program(self, call: Call, headers: dict[bool, Path]) -> Program:
        """The program for a call. headers: those of the baseline and of the working tree."""
        keeps_plans = self.keeps_plans or call.is_scipy
        options = ("-DPOCKETFFT_CACHE_SIZE=16",) if keeps_plans else ()
        name = "-".join([self.build, *["baseline"] * self.baseline, *["keeps-plans"] * keeps_plans])
        directory = headers[self.baseline]
        return programs.calls(self.build, "-O3", *options, headers=directory, name=name)


# The names are those of the result files. The engine is compiled in the two ways of the packages of
# Linux distributions: for processors that all have V (clang), and with a choice at run time (GCC).
CODES = {
    "scalar": Code("clang-scalar"),  # upstream's code
    "compiler": Code("clang-compiler"),  # the same, but clang may make vector code of it
    "engine": Code("clang-whole"),
    "GCC, scalar": Code("gcc-scalar"),
    "GCC, engine": Code("gcc-dispatch"),
    "engine, 16 plans": Code("clang-whole", keeps_plans=True),
}
BASELINES = {
    "baseline": Code("clang-whole", baseline=True),
    "GCC, baseline": Code("gcc-dispatch", baseline=True),
}


def git(*arguments: str) -> toolchain.Run:
    return toolchain.run([toolchain.find("git"), "-C", REPO, *arguments])


def headers_of(revision: str) -> Path:
    """The library as it was in a commit, in build/sources/."""
    r = git("rev-parse", "--verify", f"{revision}^{{commit}}")
    if r.status:
        raise Missing(f"there is no commit {revision} in this clone")
    commit = r.output.strip()
    directory = BUILD / "sources" / commit
    for name in git("ls-tree", "-r", "--name-only", commit).output.splitlines():
        if name.startswith("pocketfft"):
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(git("show", f"{commit}:{name}").output)
    return directory


# ---- options and results -------------------------------------------------------------------------


def add_selection(parser: argparse.ArgumentParser, baseline: bool = True) -> None:
    """What is measured"""
    parser.set_defaults(baseline=None)
    parser.add_argument("--only", default="", metavar="TEXT", help="only what contains TEXT")
    if baseline:
        parser.add_argument(
            "--baseline", metavar="COMMIT", help="measure the engine of another commit, too"
        )


def add_options(parser: argparse.ArgumentParser, jobs: bool = True, baseline: bool = True) -> None:
    """What the measurements understand whose results are in results/"""
    add_selection(parser, baseline)
    parser.add_argument(
        "--update", action="store_true", help="copy the results to results/ if all is complete"
    )
    if jobs:
        toolchain.add_jobs_option(parser)


def parse(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    if args.update and (args.only or args.baseline):
        parser.error("--update needs the usual, complete results: not with --only, --baseline")
    return args


def codes(args: argparse.Namespace) -> dict[str, Code]:
    return {**CODES, **(BASELINES if args.baseline else {})}


def headers(args: argparse.Namespace) -> dict[bool, Path]:
    """For Code.program()"""
    return {False: REPO, True: headers_of(args.baseline) if args.baseline else REPO}


def write(
    args: argparse.Namespace, name: str, header: Sequence[str], rows: list, failed: int = 0
) -> int:
    """Write the results to build/results/ and, with --update, to results/. Returns the status."""
    kind = "partial" if args.only or args.baseline else ""
    path = result_files.write(name, header, rows, result_files.NEW / kind)
    print(f"{toolchain.relative(path)}: {len(rows)} rows, {failed} measurements failed")
    if failed or not rows:
        return 1
    if args.update:
        result_files.publish([name])
    return 0
