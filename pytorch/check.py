#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Check the extension that build.sh makes: does it give the results of PyTorch's own kernels, and
does it get along with several threads and with fork()?

Prints one line per check. The exit status is 1 if one of them fails. This takes a few seconds, and
some minutes under an emulator.
"""

import argparse
import ctypes
import gc
import os
import signal
import sys
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import Tensor

# Differences from PyTorch's own kernels, in units of the last place of the largest number of a
# result. Rounding errors of both transforms are a few of them.
MAX_DIFFERENCE = 20
# Bytes that may stay allocated after transforms whose plans are not kept
MAX_GROWTH = 5e6
# After so many seconds a process made by fork() does not come to its end any more.
CHILD_TIMEOUT = 60

THREADS = 4
# The operators whose kernels the extension replaces
OPERATORS = ["_fft_c2c", "_fft_c2c.out", "_fft_r2c", "_fft_r2c.out", "_fft_c2r", "_fft_c2r.out"]
# More lengths than plans of one kind are kept (16)
MANY_LENGTHS = [64, 100, 127, 128, 135, 200, 243, 256, 257, 300, 343, 400]
MANY_LENGTHS += [441, 512, 600, 625, 700, 729, 800, 1000, 1024, 1155]


class Report:
    """Prints a line for every check and counts them."""

    def __init__(self) -> None:
        self.checks = 0
        self.failed = 0

    def add(self, what: str, ok: bool, detail: str = "") -> None:
        self.checks += 1
        self.failed += not ok
        text = f"{what}: {detail}" if detail else what
        print(f"{'ok    ' if ok else 'FAILED'} {text}", flush=True)


def transforms(x: Tensor) -> list[Tensor]:
    """All kinds of transforms of a complex matrix and of its real part.

    Forward and backward, along the last axis, the first, and both.
    """
    real, fft = x.real, torch.fft
    n = 2 * x.shape[1] - 2 or 1  # a real line whose spectrum is a row of x
    return [
        fft.fft(x),
        fft.ifft(x, dim=0, norm="ortho"),
        fft.fft2(x),
        fft.fft(x, dim=0, norm="forward"),
        fft.rfft(real),
        fft.rfft2(real, norm="ortho"),
        fft.rfft(real, dim=0),
        fft.irfft(x, n=n),
        fft.irfft(x, n=n + 1, norm="forward"),
        fft.irfft2(x, s=(len(x), n)),
        torch._fft_r2c(real, [0, 1], 0, False),
    ]


def same_bits(results: list[Tensor], expected: list[Tensor]) -> bool:
    return all(torch.equal(a, b) for a, b in zip(results, expected, strict=True))


def content(t: Tensor) -> bytes:
    """The numbers of a complex tensor."""
    return bytes(memoryview(torch.view_as_real(t).numpy()).cast("B"))


def difference(result: Tensor, expected: Tensor) -> float:
    """In units of the last place of the largest expected number, infinity for NaN."""
    if result.shape != expected.shape or result.dtype != expected.dtype:
        return float("inf")
    largest = expected.abs().max()
    units = float((result - expected).abs().max() / largest) / torch.finfo(expected.dtype).eps
    return units if units >= 0 else float("inf")


def check_registration(report: Report) -> None:
    def is_replaced(operator: str) -> bool:
        kernels = torch._C._dispatch_dump_table(f"aten::{operator}").splitlines()
        return any(line.startswith("CPU:") and "fft_plugin.cpp" in line for line in kernels)

    missing = [operator for operator in OPERATORS if not is_replaced(operator)]
    report.add(
        "all kernels are replaced", not missing, f"not {', '.join(missing)}" if missing else ""
    )


def check_results(report: Report, inputs: list[Tensor], own_results: list[list[Tensor]]) -> None:
    worst = {torch.complex64: 0.0, torch.complex128: 0.0}
    for x, own in zip(inputs, own_results, strict=True):
        for result, expected in zip(transforms(x), own, strict=True):
            worst[x.dtype] = max(worst[x.dtype], difference(result, expected))
    report.add(
        "results of PyTorch's own kernels",
        max(worst.values()) < MAX_DIFFERENCE,
        f"largest difference {worst[torch.complex64]:.1f} (float) and "
        f"{worst[torch.complex128]:.1f} epsilon (double) of the largest number",
    )


def check_numbers_of_threads(report: Report, x: Tensor) -> None:
    torch.set_num_threads(1)
    expected = transforms(x)
    differing = []
    for threads in (2, 3, 4, 7):
        torch.set_num_threads(threads)
        if not same_bits(transforms(x), expected):
            differing.append(threads)
    torch.set_num_threads(THREADS)
    report.add(
        "the same bits with 1, 2, 3, 4 and 7 threads",
        not differing,
        f"others with {differing}" if differing else "",
    )


def check_threads_of_program(report: Report, number: int = 5) -> None:
    """Several threads at once, each of which needs more plans than are kept."""
    inputs = [torch.randn(20000 // n + 1, n, dtype=torch.complex64) for n in MANY_LENGTHS]
    torch.set_num_threads(1)
    expected = [transforms(x) for x in inputs]
    torch.set_num_threads(THREADS)

    def wrong_lengths(thread: int) -> list[int]:
        # every thread goes through the lengths in an order of its own
        order = [(i * (2 * thread + 3) + thread) % len(inputs) for i in range(len(inputs))]
        return [MANY_LENGTHS[i] for i in order if not same_bits(transforms(inputs[i]), expected[i])]

    with ThreadPoolExecutor(number) as pool:
        wrong = [n for lengths in pool.map(wrong_lengths, range(number)) for n in lengths]
    report.add(
        f"{number} threads of the program at once",
        not wrong,
        f"other results for the lengths {wrong}" if wrong else "",
    )


def transforms_in_child(x: Tensor, expected: bytes) -> bool:
    """Whether a process made by fork() gives the expected result, and in time."""
    child = os.fork()
    if child == 0:
        status = 1
        try:
            status = int(content(torch.fft.fft(x)) != expected)
        finally:
            os._exit(status)
    end = time.monotonic() + CHILD_TIMEOUT
    while time.monotonic() < end:
        finished, status = os.waitpid(child, os.WNOHANG)
        if finished:
            return status == 0
        time.sleep(0.002)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    return False


def check_fork(report: Report, what: str, x: Tensor, children: int, busy: bool = False) -> None:
    """busy: another thread transforms all the time, so that it may hold any lock at the fork."""
    expected = content(torch.fft.fft(x))
    stop = threading.Event()

    def count_transforms() -> int:
        done = 0
        while not stop.is_set():
            torch.fft.fft(x)
            done += 1
        return done

    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(count_transforms) if busy else None
        try:
            good = sum(transforms_in_child(x, expected) for _ in range(children))
        finally:
            stop.set()
        was_busy = other is None or other.result() > 0
    parent_works = content(torch.fft.fft(x)) == expected
    detail = f"{good} of {children} children gave the right result"
    if not parent_works:
        detail += ", their parent did not"
    if not was_busy:
        detail += ", the other thread did nothing"
    report.add(what, good == children and parent_works and was_busy, detail)


def allocated_bytes() -> int | None:
    """The memory that this process has allocated, or None if the C library does not say."""

    names = ("arena", "ordblks", "smblks", "hblks", "hblkhd")
    names += ("usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")

    class Mallinfo2(ctypes.Structure):  # struct mallinfo2 of glibc 2.33 and later
        _fields_ = [(name, ctypes.c_size_t) for name in names]

    try:
        mallinfo2 = ctypes.CDLL(None).mallinfo2
    except AttributeError:
        return None
    mallinfo2.restype = Mallinfo2
    gc.collect()
    info = mallinfo2()
    return info.uordblks + info.hblkhd


def check_memory(report: Report) -> None:
    what = "memory after 20 long lines of different lengths"
    before = allocated_bytes()
    if before is None:
        print(f"not checked: {what} (this C library has no mallinfo2)")
        return
    for k in range(20):
        torch.fft.rfft(torch.ones(100003 + 1009 * k))
    growth = allocated_bytes() - before
    report.add(what, growth < MAX_GROWTH, f"{growth / 1e6:.1f} MB more")


def check_errors(report: Report, x: Tensor) -> None:
    calls: dict[str, Callable[[], Tensor]] = {
        "no axis": lambda: torch._fft_r2c(x.real, [], 0, False),
        "an unknown normalization": lambda: torch._fft_c2c(x, [1], 7, True),
        "an axis that is not there": lambda: torch.fft.fft(x, dim=2),
    }
    for what, call in calls.items():
        try:
            call()
        except (RuntimeError, IndexError) as error:
            report.add(f"error for {what}", True, str(error).splitlines()[0][:80])
        else:
            report.add(f"error for {what}", False, "none")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("extension", type=Path, help="the library, for example ./fft_plugin.so")
    options = parser.parse_args()
    if not options.extension.exists():
        parser.error(f"{options.extension} does not exist; pytorch/build.sh makes it")

    warnings.simplefilter("ignore")  # PyTorch's, that kernels are replaced
    torch.manual_seed(1)
    torch.set_num_threads(THREADS)
    shapes = [(1, 1), (3, 5), (16, 64), (100, 127), (256, 100), (64, 1024)]
    types = (torch.complex64, torch.complex128)
    inputs = [torch.randn(shape, dtype=dtype) for shape in shapes for dtype in types]
    own_results = [transforms(x) for x in inputs]
    torch.ops.load_library(str(options.extension.resolve()))

    many_lines = torch.randn(256, 1024, dtype=torch.complex64)
    short_line = torch.randn(1, 64, dtype=torch.complex64)
    report = Report()
    check_registration(report)
    if report.failed:
        return 1  # the other checks would compare PyTorch's own kernels with themselves
    check_results(report, inputs, own_results)
    check_numbers_of_threads(report, many_lines)
    check_threads_of_program(report)
    torch.randn(1 << 20).add(1)  # from here on, PyTorch's threads are running
    check_fork(report, "fork()", many_lines, 5)
    check_fork(
        report, "fork() while another thread transforms short lines", short_line, 100, busy=True
    )
    check_fork(
        report, "fork() while another thread transforms many lines", many_lines, 20, busy=True
    )
    check_memory(report)
    check_errors(report, many_lines)
    print(f"{report.checks} checks, {report.failed} failed")
    return int(report.failed != 0)


if __name__ == "__main__":
    sys.exit(main())
