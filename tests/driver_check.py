# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Checks that tests/run.py notices what goes wrong.

Each experiment runs a copy of the driver with small scripts in the place of the compilers and of
the emulator, which do something wrong. The driver has to end with the right status and has to say
what has happened.
"""

import os
import shutil
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import toolchain
from check import Check, Options, Outcome, Task, only_wanted
from toolchain import BUILD, REPO

# A compiler that makes empty files
COMPILER = """\
while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done
: > "$out"
[ "$out" = "${out%.o}" ] || echo "$out:" > "${out%.o}.d"
"""
LONG_ERROR = 'yes "error: the first of many messages" | head -c 100000 >&2; exit 1'


def summary(checks: int = 9, failed: int = 0, code: str = "$code") -> str:
    """What a test program prints at its end; $code: what the processor makes it use."""
    engine = 'case "$*" in *v=false*) code=scalar ;; *) code=engine ;; esac'
    errors = "double=1e-16 float=-"
    return f'{engine}; echo "SUMMARY checks={checks} failed={failed} {errors} code={code}"'


# QEMU's answer to an option of a processor that it does not know
OLD_EMULATOR = f"""\
case "$*" in *rvv_vl_half_avl*)
  echo "qemu: Property 'max-riscv-cpu.rvv_vl_half_avl' not found" >&2
  exit 1
esac
{summary()}"""


@dataclass(frozen=True)
class Experiment:
    emulator: str = summary()  # shell commands
    compiler: str = COMPILER
    arguments: tuple[str, ...] = ("--quick",)
    environment: tuple[tuple[str, str], ...] = ()
    status: int = 1  # that the driver must have
    message: str = ""  # that must be in its output
    publishes: bool = False


EXPERIMENTS = {
    "all is well": Experiment(status=0, message="all checks passed"),
    "all is well in a complete run": Experiment(
        arguments=("--update",), status=0, message="all checks passed", publishes=True
    ),
    "a program crashes": Experiment("kill -SEGV $$", message="exit status 139"),
    "a program crashes in a complete run": Experiment(
        "kill -SEGV $$", arguments=("--update",), message="1 check failed"
    ),
    "a program prints nothing": Experiment("exit 0", message="no summary"),
    "a check fails": Experiment(
        f"echo 'FAILED c2c: error 1'; {summary(failed=1)}; exit 1", message="c2c: error 1"
    ),
    "a check fails and the status is 0": Experiment(summary(failed=1), message="1 checks failed"),
    "a program checks nothing": Experiment(summary(checks=0), message="nothing was checked"),
    "the scalar code runs": Experiment(summary(code="scalar"), message="instead of engine"),
    "the engine runs without V": Experiment(summary(code="engine"), message="instead of scalar"),
    "the emulator is too old for a situation": Experiment(
        OLD_EMULATOR, status=0, message="left out: nd_check clang-whole VLEN 256 half-vl"
    ),
    "a complete run leaves something out": Experiment(
        OLD_EMULATOR, arguments=("--update",), message="no update"
    ),
    "the emulator does not start": Experiment("exit 1", message="does not work"),
    "the compiler prints 100 KB": Experiment(compiler=LONG_ERROR, message="the first of many"),
    "the compiler is missing": Experiment(
        environment=(("RV_GXX", "no-such-g++"),), message="RV_GXX=no-such-g++"
    ),
    "the name of a check is wrong": Experiment(
        arguments=("array",), status=2, message="unknown check array"
    ),
    "one run by its name, which others contain": Experiment(
        arguments=("--quick", "--only", "nd_check clang-whole VLEN 256"), status=0, message="1 run,"
    ),
    "there is no such run": Experiment(
        arguments=("--only", "no such run"), message="nothing to check"
    ),
    "a quick run cannot be published": Experiment(
        arguments=("--quick", "--update"), status=2, message="--update needs"
    ),
}


class Driver(Check):
    name = "driver"
    about = "tests/run.py notices crashes, wrong results, empty results and missing tools"

    def tasks(self, options: Options) -> dict[str, Task]:
        tasks = {what: partial(self.attempt, what, e) for what, e in EXPERIMENTS.items()}
        return only_wanted(tasks, options)

    def attempt(self, what: str, experiment: Experiment) -> Outcome:
        home = BUILD / "driver" / what.replace(" ", "-")
        shutil.rmtree(home, ignore_errors=True)
        for part in ("scripts", "tests"):
            shutil.copytree(REPO / part, home / part, ignore=shutil.ignore_patterns("__pycache__"))
        published = home / "results/check_arrays.csv"
        published.parent.mkdir()
        published.write_text("untouched\n")
        # version is what the driver asks first; a broken emulator fails there, too
        works = "" if what == "the emulator does not start" else self.answer("qemu version 0")
        self.script(home / "bin/qemu-riscv64", works + experiment.emulator)
        self.script(home / "bin/compiler", self.answer("compiler 0") + experiment.compiler)
        compiler = str(home / "bin/compiler")
        environment = {
            "PATH": f"{home / 'bin'}:{os.environ['PATH']}",
            "RV_GXX": compiler,
            "RV_CLANGXX": compiler,
            **dict(experiment.environment),
        }
        driver = [sys.executable, home / "tests/run.py", "arrays", *experiment.arguments]
        r = toolchain.run(driver, 120, environment)
        problems = []
        if r.status != experiment.status:
            problems.append(f"exit status {r.status} instead of {experiment.status}")
        if experiment.message not in r.output + r.errors:
            problems.append(f'does not say "{experiment.message}"')
        if (published.read_text() != "untouched\n") != experiment.publishes:
            problems.append(f"{'does not write' if experiment.publishes else 'writes'} results/")
        return Outcome("noticed", problems=problems, run=r)

    @staticmethod
    def answer(version: str) -> str:
        return f'[ "$1" = --version ] && echo "{version}" && exit\n'

    @staticmethod
    def script(path: Path, commands: str) -> None:
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"#!/bin/sh\n{commands}\n")
        path.chmod(0o755)
