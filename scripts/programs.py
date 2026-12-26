# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Compiles the programs of tests/ and bench/ into build/, and keeps them until something changes.

A file is made again if its command, its compiler or the text of a file that it was made from has
changed. What a compiler complains about is shown at once, and nothing else is started after that.

Commands run at the top of the repository and have relative paths, so that a copy of the repository
with its build/ is up to date.
"""

import contextlib
import fcntl
import functools
import hashlib
import json
import os
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import toolchain
from toolchain import BUILD, REPO, relative

SHOWN_LINES = 40  # of the messages of a compiler; the rest is in a file

# Warnings are errors in every program, and in the headers that it includes. WERROR= in the
# environment lets them pass, for the changed engine of tests/mistakes.py.
WARNINGS = (
    *("-Wall", "-Wextra", "-Wshadow", "-Wconversion", "-Wsign-conversion", "-Wold-style-cast"),
    *os.environ.get("WERROR", "-Werror").split(),
)
# GCC warns about upstream's Bluestein transform, but nothing there is uninitialized.
FALSE_ALARMS = dict.fromkeys(
    ("gcc-scalar", *toolchain.OTHER_ARCHITECTURES), ("-Wno-maybe-uninitialized",)
)


class BuildError(RuntimeError):
    """A program that does not compile or link."""


@dataclass(frozen=True)
class Object:
    """A source file, compiled for one build (see toolchain.MODES)."""

    source: str  # relative to the top of the repository
    build: str
    options: tuple[str, ...] = ()  # besides -O2, which another level replaces
    headers: Path = REPO  # the directory with pocketfft_hdronly.h

    @property
    def path(self) -> Path:
        """Objects that differ in anything have different names."""
        name = Path(self.source).stem
        special = [*self.options, *([str(self.headers)] if self.headers != REPO else [])]
        if special:
            name += "-" + hashlib.sha256(" ".join(special).encode()).hexdigest()[:8]
        return BUILD / "objects" / self.build / f"{name}.o"

    def command(self) -> list[object]:
        includes = ["-I", self.headers, "-I", REPO / "tests"]
        # other versions of the library are not judged
        judged = [*WARNINGS, *FALSE_ALARMS.get(self.build, ())]
        usual = ["-std=c++17", "-O2", *(judged if self.headers == REPO else ["-w"])]
        return [
            *(*toolchain.compiler(self.build), *usual, *self.options, *includes),
            *("-MMD", "-c", REPO / self.source, "-o", self.path),
        ]


@dataclass(frozen=True)
class Program:
    """Objects and libraries in the order in which they are linked."""

    name: str  # in build/, for example gcc-dispatch/nd_check
    build: str
    objects: tuple[Object, ...]
    options: tuple[str, ...] = ()  # for the linker, and libraries

    @property
    def path(self) -> Path:
        return BUILD / self.name

    def command(self) -> list[object]:
        return [
            *(*toolchain.compiler(self.build), "-static", "-pthread"),
            *(o.path for o in self.objects),
            *(*self.options, "-o", self.path),
        ]


# ---- up to date or not ---------------------------------------------------------------------------


@functools.cache
def version_of(compiler: str) -> str:
    return toolchain.run([compiler, "--version"]).output


@functools.cache
def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words_of(command: Iterable[object]) -> list[str]:
    """The command as it runs at the top of the repository."""
    return [relative(word) if isinstance(word, Path) else str(word) for word in command]


def record_of(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def is_current(path: Path, command: list[str]) -> bool:
    """Whether the file was made by this command, and from files that have not changed since."""
    try:
        record = json.loads(record_of(path).read_text())
    except (OSError, ValueError):
        return False
    return (
        path.exists()
        and record["command"] == command
        and record["compiler"] == version_of(command[0])
        and all((REPO / p).exists() and digest(REPO / p) == d for p, d in record["files"].items())
    )


def dependencies(object_path: Path) -> list[Path]:
    """The files that an object was made from, without those of the system."""
    text = object_path.with_suffix(".d").read_text().replace("\\\n", " ")
    return [REPO / name for name in text.partition(":")[2].split()]


def make(path: Path, command: Iterable[object], inputs: Iterable[Path] | None) -> None:
    """Run the command that makes a file unless the file is current. inputs: None for an object."""
    command = words_of(command)
    if is_current(path, command):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    record_of(path).unlink(missing_ok=True)
    r = toolchain.run(command, directory=REPO)
    if r.status:
        print(describe_failure(path, r), file=sys.stderr, flush=True)
        raise BuildError(f"cannot make {relative(path)}")
    files = dependencies(path) if inputs is None else inputs
    record = {
        "command": command,
        "compiler": version_of(command[0]),
        "files": {relative(p): digest(p) for p in files},
    }
    record_of(path).write_text(json.dumps(record))


def describe_failure(path: Path, r: toolchain.Run) -> str:
    """The first messages; all of them are in a file beside the one that could not be made."""
    log = path.with_name(path.name + ".log")
    messages = r.output + r.errors
    log.write_text(f"{toolchain.quote(r.command)}\n\n{messages}")
    lines = messages.splitlines()
    shown = "\n".join(line[:300] for line in lines[:SHOWN_LINES])
    rest = f"\n... {len(lines) - SHOWN_LINES} more lines" if len(lines) > SHOWN_LINES else ""
    return f"{toolchain.quote(r.command)}\n{shown}{rest}\nall messages: {relative(log)}"


def make_all(what: str, tasks: Iterable[tuple], jobs: int) -> None:
    """make() for all of these; after an error only those that run already come to their end."""
    stale = [task for task in tasks if not is_current(task[0], words_of(task[1]))]
    if stale:
        print(f"{what}: {len(stale)} files", flush=True)
    pool = ThreadPoolExecutor(jobs)
    try:
        for finished in as_completed([pool.submit(make, *task) for task in stale]):
            finished.result()
    finally:
        pool.shutdown(cancel_futures=True)


@contextlib.contextmanager
def only_one_process() -> Iterator[None]:
    """Wait until no other process makes files in build/: it may be about to make the same ones."""
    BUILD.mkdir(exist_ok=True)
    with (BUILD / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("waiting for another process that compiles in build/", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def build(programs: Iterable[Program], jobs: int) -> None:
    """Make programs that are not up to date, with so many compilers at a time."""
    programs = list(dict.fromkeys(programs))
    if not programs:
        return
    objects = dict.fromkeys(o for p in programs for o in p.objects)
    with only_one_process():
        make_all("compiling", [(o.path, o.command(), None) for o in objects], jobs)
        inputs = {p: [o.path for o in p.objects] for p in programs}
        make_all("linking", [(p.path, p.command(), inputs[p]) for p in programs], jobs)


# ---- a program that both tests and benchmarks use ------------------------------------------------


def calls(build: str, *options: str, headers: Path = REPO, name: str = "") -> Program:
    """bench/calls.cpp: the calls of NumPy, PyTorch and SciPy. name: tells variants apart."""
    program = Object("bench/calls.cpp", build, options, headers)
    return Program(f"calls/{name or build}", build, (program,))
