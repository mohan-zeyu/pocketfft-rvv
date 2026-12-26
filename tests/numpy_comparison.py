# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Compares the transforms that tests/dump.cpp has written to a file with those of NumPy."""

import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from toolchain import Missing

try:
    import numpy as np
except ImportError as e:
    raise Missing("NumPy is missing (Ubuntu: apt-get install python3-numpy)") from e

Shape = tuple[int, int]  # lines, points

# Largest error of an element, relative to the largest element of the result. The errors of the
# scalar code are up to 1.4e-15 and 3.8e-7.
LIMITS = {"double": 1e-14, "float": 3e-6}

REAL = {"double": np.float64, "float": np.float32}
COMPLEX = {"double": np.complex128, "float": np.complex64}

# in the order of the file; norm="forward" leaves out the factor 1/n
KINDS = {
    "c2c forward": lambda x, n: np.fft.fft(x),
    "c2c backward": lambda x, n: np.fft.ifft(x, norm="forward"),
    "r2c": lambda x, n: np.fft.rfft(x),
    "c2r": lambda x, n: np.fft.irfft(x, n, norm="forward"),
}


class Truncated(Exception):
    """The file ends before the result of a transform."""


@dataclass
class Tally:
    """The transforms of one kind."""

    cases: int = 0
    failed: int = 0
    worst: dict[str, float] = field(default_factory=dict)  # type -> largest error

    def worst_errors(self) -> list[str]:
        """For the result file: in double and in float"""
        return [f"{self.worst[type_]:.3g}" if type_ in self.worst else "" for type_ in REAL]


def read(file, dtype: type, lines: int, columns: int) -> np.ndarray:
    data = np.fromfile(file, dtype, lines * columns)
    if data.size != lines * columns:
        raise Truncated
    return data.reshape(lines, columns)


def transforms(path: Path, shapes: Iterable[Shape]) -> Iterator[tuple[str, str, float]]:
    """(kind, what in words, error) for each transform in the file, in its order."""
    with path.open("rb") as file:
        for lines, n in shapes:
            for type_ in REAL:
                for kind, reference in KINDS.items():
                    what = f"{type_} {kind}, {lines} x {n}"
                    try:
                        x = read(file, *input_format(kind, type_, lines, n))
                        y = read(file, *output_format(kind, type_, lines, n))
                    except Truncated:
                        raise Truncated(f"the file ends before the result of {what}") from None
                    wide = np.float64 if kind == "r2c" else np.complex128
                    want = reference(x.astype(wide), n)
                    error = np.max(np.abs(y - want)) / np.max(np.abs(want))
                    yield kind, what, float(error)


def input_format(kind: str, type_: str, lines: int, n: int) -> tuple[type, int, int]:
    if kind == "r2c":
        return REAL[type_], lines, n
    return COMPLEX[type_], lines, n // 2 + 1 if kind == "c2r" else n


def output_format(kind: str, type_: str, lines: int, n: int) -> tuple[type, int, int]:
    if kind == "c2r":
        return REAL[type_], lines, n
    return COMPLEX[type_], lines, n // 2 + 1 if kind == "r2c" else n


def compare(path: Path, shapes: Iterable[Shape]) -> tuple[dict[str, Tally], list[str]]:
    """A tally for each kind, and what is wrong."""
    tallies = {kind: Tally() for kind in KINDS}
    problems = []
    try:
        for kind, what, error in transforms(path, shapes):
            type_ = what.split()[0]
            tally = tallies[kind]
            tally.cases += 1
            tally.worst[type_] = max(tally.worst.get(type_, 0), error)
            if not error <= LIMITS[type_]:  # also if it is not a number
                tally.failed += 1
                problems.append(f"{what}: error {error:.3g}, limit {LIMITS[type_]:g}")
    except Truncated as e:
        problems.append(str(e))
    return tallies, problems


def in_words(kinds: Iterable[Tally]) -> str:
    kinds = list(kinds)
    worst = {t: max((k.worst.get(t, 0) for k in kinds), default=0) for t in REAL}
    errors = ", ".join(f"{error:.3g} ({type_})" for type_, error in worst.items())
    return f"{sum(k.cases for k in kinds):,} transforms, largest error {errors}"
