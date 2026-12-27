# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Calls of numpy.fft for run.py, which runs this in the emulated Python under the plugin rvvcost.

  count.py <directory with numpy/> <function,length,repetitions>...

Prints the file of the module that was used.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, sys.argv[1])
import numpy as np
import numpy.fft._pocketfft_umath as module
from counted import count

ROWS = 64  # of the array for fft2d


def make_call(function: str, n: int):
    rng = np.random.default_rng(n)

    def complex_numbers(*shape: int):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    if function == "fft":
        x = complex_numbers(n)
        return lambda: np.fft.fft(x)
    if function == "rfft":
        x = rng.standard_normal(n)
        return lambda: np.fft.rfft(x)
    if function == "irfft":
        x = complex_numbers(n // 2 + 1)
        return lambda: np.fft.irfft(x, n)
    if function == "fft2d":  # not numpy.fft.fft2: many lines in one call
        x = complex_numbers(ROWS, n)
        return lambda: np.fft.fft(x, axis=-1)
    raise SystemExit(f"count.py: unknown function {function}")


for argument in sys.argv[2:]:
    function, n, repetitions = argument.split(",")
    count(make_call(function, int(n)), int(repetitions))
print(module.__file__)
