# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Rounding errors of SciPy's cosine and sine transforms of float32, for run.py.

  float_errors.py <name for the first column>

run.py runs this in the emulated Python. It prints a line for each transform and type.

The input is that of SciPy's tests: 0, 1, 2, ..., n-1. The error is the one that they look at: the
largest error of an element over the largest element, here against the result in double precision.
Its unit is 1e-7. That is what test_definition[13-3-float32] allows, for the sine transform of type
3; the other tests of float32 allow 1e-6 or 1e-5. The last line is about that test. Its reference is
FFTW's result in single precision, which has an error itself.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.fft import dct, dst

UNIT = 1e-7
LENGTHS = range(2, 1101)


def error(result: np.ndarray, reference: np.ndarray, largest: float) -> float:
    return float(np.abs(result.astype(np.float64) - reference).max() / largest / UNIT)


def error_of(transform, type_: int, n: int) -> float:
    x = np.arange(n, dtype=np.float32)
    exact = transform(x.astype(np.float64), type=type_)
    return error(transform(x, type=type_), exact, np.abs(exact).max())


def strictest_test() -> tuple[float, float, float]:
    """1,024 points: the error, that of FFTW, and the difference between the two"""
    x = np.arange(1024, dtype=np.float32)
    exact, ours = dst(x.astype(np.float64), type=3), dst(x, type=3)
    references = Path(scipy.__file__).parent / "fftpack/tests/fftw_single_ref.npz"
    fftw = np.load(references)["dst_3_1024"].astype(np.float64)
    pairs = ((ours, exact), (fftw, exact), (ours, fftw))
    return tuple(error(a, b, exact.max()) for a, b in pairs)


def main() -> None:
    out = csv.writer(sys.stdout, lineterminator="\n")
    for name, transform in (("dct", dct), ("dst", dst)):
        for type_ in (1, 2, 3, 4):
            errors = [error_of(transform, type_, n) for n in LENGTHS]
            above = sum(e > 1 for e in errors)
            numbers = [len(errors), above, f"{np.mean(errors):.2f}", f"{max(errors):.2f}"]
            out.writerow([sys.argv[1], name, type_, *numbers, ""])
    ours, fftw, difference = strictest_test()
    note = (
        f"n = 1024 only: error {ours:.2f}; error of FFTW's result {fftw:.2f}; "
        f"difference between the two {difference:.2f}"
    )
    numbers = [1, int(difference > 1), f"{ours:.2f}", f"{ours:.2f}"]
    out.writerow([sys.argv[1], "dst", 3, *numbers, note])


if __name__ == "__main__":
    main()
