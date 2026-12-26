#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Where the tools are, how a program is compiled, and on which processor it runs.

Other programs import this file. Called by itself it lists the tools that it finds, and how to get
the others. Tools are looked up in PATH. Environment variables:
  RV_GXX, RV_CLANGXX   other compilers for riscv64 than g++-14 and clang++-19
  A64_GXX              another compiler for AArch64 than g++-14
  QEMU_PREFIX          an installation of QEMU, if its programs are not in PATH
  GEM5                 gem5.opt, if it is not in PATH
  JOBS                 processes at a time; without it, one for each processor
  NATIVE_RUNNER        a command to put before programs that run on this machine, to try
                       "tests/run.py --native" and bench/board.py without a RISC-V board
"""

import argparse
import functools
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, TypeVar

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "build"
JOBS = int(os.environ.get("JOBS") or os.cpu_count() or 1)
TIMED_OUT = 124  # the status that timeout(1) reports


class Missing(Exception):
    """A tool or a file is missing; the message says how to get it."""


# ---- command lines -------------------------------------------------------------------------------


def argument_parser(documentation: str) -> argparse.ArgumentParser:
    """A parser whose --help shows the documentation of the program, line by line."""
    summary, _, details = documentation.partition("\n")
    return argparse.ArgumentParser(
        description=summary, epilog=details, formatter_class=argparse.RawDescriptionHelpFormatter
    )


def add_jobs_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-j", "--jobs", type=int, default=JOBS, help="processes at a time (%(default)s)"
    )


def exit_with(main: Callable[[], int]) -> NoReturn:
    """Run a program; what is missing or broken gives a message and status 1, no traceback."""
    try:
        sys.exit(main())
    except (Missing, RuntimeError, FileNotFoundError) as e:
        sys.exit(f"{Path(sys.argv[0]).name}: {e}")
    except BrokenPipeError:  # the reader of the output, such as head, has seen enough
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)


def need_plugin(plugin: Path) -> None:
    """Raise Missing if this plugin of QEMU is not built, before anything is compiled for it."""
    if not plugin.exists():
        raise Missing(f"{relative(plugin)} is missing: run plugins/build.sh")


def relative(path: Path) -> str:
    """A path as one types it at the top of the repository."""
    return str(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def quote(command: Iterable[object]) -> str:
    """The command as one types it at the top of the repository."""
    return shlex.join(map(str, command)).replace(f"{REPO}/", "")


# ---- running programs ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """A finished command."""

    command: list[str]
    status: int  # as a shell reports it: 128 + n after signal n
    output: str
    errors: str = ""
    seconds: float = 0

    def last_line(self) -> str:
        lines = (self.output + self.errors).strip().splitlines()
        return lines[-1] if lines else ""


def run(
    command: Iterable[object],
    timeout: float | None = None,
    environment: dict[str, str] | None = None,
    directory: Path | None = None,
) -> Run:
    """Run a command to its end and keep what it prints. environment: variables to add."""
    command = [str(word) for word in command]
    variables = {**os.environ, **environment} if environment else None
    start = time.monotonic()
    try:
        p = subprocess.run(
            command,
            capture_output=True,
            timeout=timeout,
            env=variables,
            cwd=directory,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return Run(command, TIMED_OUT, "", f"no end after {timeout:.0f} s", timeout)
    except OSError as e:
        return Run(command, 127, "", str(e))
    status = p.returncode if p.returncode >= 0 else 128 - p.returncode
    output, errors = (text.decode(errors="replace") for text in (p.stdout, p.stderr))
    return Run(command, status, output, errors, time.monotonic() - start)


Item = TypeVar("Item")
Result = TypeVar("Result")


def in_parallel(
    function: Callable[[Item], Result], items: Iterable[Item], jobs: int
) -> Iterator[Result]:
    """The results in the order of the items. The first exception leaves out what has not begun."""
    pool = ThreadPoolExecutor(jobs)
    try:
        yield from pool.map(function, items)
    finally:
        pool.shutdown(cancel_futures=True)


# ---- tools ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tool:
    names: tuple[str, ...]  # the first one that is installed is taken
    package: str  # of Ubuntu 24.04
    variable: str = ""  # names another one


# On a RISC-V machine, GCC needs no name of the target.
GCC = Tool(("g++-14", "g++-15", "g++"), "g++-14", "RV_GXX")
GCC_CROSS = Tool(
    tuple(f"riscv64-linux-gnu-{name}" for name in GCC.names), "g++-14-riscv64-linux-gnu", "RV_GXX"
)
TOOLS = {
    "gcc": GCC if platform.machine() == "riscv64" else GCC_CROSS,
    "clang": Tool(("clang++-19", "clang++-20", "clang++-21", "clang++"), "clang-19", "RV_CLANGXX"),
    "aarch64": Tool(
        ("aarch64-linux-gnu-g++-14", "aarch64-linux-gnu-g++"),
        "g++-14-aarch64-linux-gnu",
        "A64_GXX",
    ),
    "host": Tool(("g++", "c++"), "g++"),
    "objdump": Tool(("riscv64-linux-gnu-objdump",), "binutils-riscv64-linux-gnu"),
    "size": Tool(("riscv64-linux-gnu-size",), "binutils-riscv64-linux-gnu"),
    "dpkg-deb": Tool(("dpkg-deb",), "dpkg"),
    "git": Tool(("git",), "git"),
}


@functools.cache
def find(name: str) -> str:
    """The path of a tool, or Missing with what to do about it."""
    if name.startswith("qemu-"):
        return find_qemu(name)
    if name == "gem5":
        return find_gem5()
    tool = TOOLS.get(name) or Tool((name,), name.replace("++", ""))
    wanted = os.environ.get(tool.variable) if tool.variable else None
    for candidate in [wanted] if wanted else tool.names:
        if found := shutil.which(candidate):
            return found
    if wanted:
        raise Missing(f"{tool.variable}={wanted}: there is no such program")
    other = f"; for another one set {tool.variable}" if tool.variable else ""
    raise Missing(f"{tool.names[0]} is missing (Ubuntu: apt-get install {tool.package}){other}")


def find_qemu(name: str) -> str:
    """An emulator for single programs, after a test that it works."""
    prefix = os.environ.get("QEMU_PREFIX")
    found = shutil.which(name) or (prefix and shutil.which(f"{prefix}/bin/{name}"))
    if not found:
        raise Missing(
            f"{name} is not in PATH (Ubuntu: apt-get install qemu-user); "
            "for another installation set QEMU_PREFIX"
        )
    r = run([found, "--version"])
    if r.status or "version" not in r.output:
        raise Missing(f"{found} does not work: exit status {r.status} {r.last_line()}")
    return found


def find_gem5() -> str:
    found = shutil.which(os.environ.get("GEM5") or "gem5.opt")
    if not found:
        raise Missing("gem5.opt is not in PATH; GEM5 names it (bench/gem5/README.md: how to build)")
    return found


def version(name: str) -> str:
    """The first line that a tool prints about its version."""
    lines = run([find(name), "--version"]).output.splitlines()
    return lines[0] if lines else "unknown version"


# ---- compiling -----------------------------------------------------------------------------------

RISCV = "-march=rv64gc_zba_zbb_zbs"
RISCV_WITH_V = "-march=rv64gcv_zba_zbb_zbs"

# The builds: "gcc-" or "clang-" and one of these.
MODES = {
    "dispatch": (RISCV,),  # without V, as Linux distributions compile: the choice is at run time
    "whole": (RISCV_WITH_V,),  # with V for everything
    "scalar": (RISCV, "-DPOCKETFFT_NO_RVV"),  # upstream's code
    "compiler": (RISCV_WITH_V, "-DPOCKETFFT_NO_RVV"),  # upstream's code, vectors by the compiler
}
RISCV_BUILDS = tuple(f"{compiler}-{mode}" for compiler in ("gcc", "clang") for mode in MODES)
OTHER_ARCHITECTURES = {
    "x86-64": ("host",),
    "x86-64-v3": ("host", "-march=x86-64-v3"),
    "aarch64": ("aarch64",),
}


def compiler(build: str) -> list[str]:
    """The compiler for a build, with the options that make it this build."""
    if build in OTHER_ARCHITECTURES:
        name, *options = OTHER_ARCHITECTURES[build]
        return [find(name), *options]
    name, _, mode = build.rpartition("-")  # the compiler may be a program such as clang++-17
    target = ["--target=riscv64-linux-gnu"] if name.startswith("clang") else []
    return [find(name), *target, *MODES[mode]]


def code_size(file: Path) -> int:
    """The bytes of machine code and constants in an object file or a program."""
    r = run([find("size"), file])
    if r.status:
        raise RuntimeError(f"size: {r.last_line()}")
    return int(r.output.splitlines()[1].split()[0])


# ---- processors ----------------------------------------------------------------------------------


def riscv_cpu(vlen: int, options: str = "") -> str:
    """QEMU's name of a processor with vector registers of vlen bits; 0: without vectors.

    QEMU 8.2 prints a message among the results if the version of V is not named.
    """
    vectors = f"v=true,vext_spec=v1.0,vlen={vlen},elen=64" if vlen else "v=false"
    return ",".join(filter(None, ["rv64", vectors, "zba=true,zbb=true,zbs=true", options]))


def riscv_emulation(
    vlen: int, options: str = "", environment: dict[str, str] | None = None
) -> list[str]:
    """What stands before a riscv64 program so that it runs on such a processor."""
    variables = [
        x for name, value in (environment or {}).items() for x in ("-E", f"{name}={value}")
    ]
    return [find("qemu-riscv64"), "-cpu", riscv_cpu(vlen, options), *variables]


def native_runner() -> list[str]:
    """What stands before a program that runs on this machine: usually nothing."""
    return shlex.split(os.environ.get("NATIVE_RUNNER", ""))


# ---- what is installed ---------------------------------------------------------------------------


def main() -> int:
    argument_parser(__doc__).parse_args()
    for name in (*TOOLS, "qemu-riscv64", "qemu-aarch64", "gem5"):
        try:
            print(f"{name:14}{find(name)}")
        except Missing as e:
            print(f"{name:14}- {e}")
    return 0


if __name__ == "__main__":
    exit_with(main)
