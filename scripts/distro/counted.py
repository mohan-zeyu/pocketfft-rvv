# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Calls whose cost the QEMU plugin rvvcost counts, for scripts that run in the emulated Python.

packaged_python.count_calls() starts such a script and reads the numbers.
"""

import contextlib
import os
from collections.abc import Callable


def mark() -> None:
    """A system call that fails, and that the plugin recognizes"""
    with contextlib.suppress(OSError):
        os.lseek(-7, 0, 0)


def count(call: Callable[[], object], repetitions: int) -> None:
    """Make a call twice, so that it is as in the middle of a program, and count the next ones."""
    for _ in range(2):
        call()
    mark()
    for _ in range(repetitions):
        call()
    mark()
