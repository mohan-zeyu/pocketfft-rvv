# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""What the checks of tests/run.py have in common.

A check makes a list of tasks. Each task runs one program or one compiler, looks at what comes out,
and returns an Outcome.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from programs import Program
from toolchain import Run


@dataclass(frozen=True)
class Options:
    """What the user wants to run."""

    quick: bool = False
    native: bool = False
    only: str = ""  # tasks whose label contains this text, or the one with this label
    cases: int | None = None  # random arrays in each situation
    seed: int = 1


@dataclass
class Outcome:
    """What a task has found."""

    summary: str = ""  # in words
    rows: list[list[object]] = field(default_factory=list)  # for the result file
    problems: list[str] = field(default_factory=list)  # none: all is well
    run: Run | None = None
    left_out: str = ""  # why this could not be tried here
    note: str = ""  # what the user should know although all is well
    seconds: float = 0  # that it took


Task = Callable[[], Outcome]


class Check:
    """Base of all checks. The attributes are for the user."""

    name: str
    about: str
    results: str = ""  # file in results/, or nothing
    header: tuple[str, ...] = ()  # its columns
    has_native_form = False

    def require(self, options: Options) -> None:
        """Raise Missing if a tool is not there, before anything is built."""

    def programs(self, options: Options) -> list[Program]:
        """What has to be built before the tasks run."""
        return []

    def tasks(self, options: Options) -> dict[str, Task]:
        """The tasks by their labels, which say in words what is run."""
        raise NotImplementedError


def only_wanted(tasks: dict[str, Task], options: Options) -> dict[str, Task]:
    if options.only in tasks:  # although others may contain this label
        return {options.only: tasks[options.only]}
    return {label: task for label, task in tasks.items() if options.only in label}
