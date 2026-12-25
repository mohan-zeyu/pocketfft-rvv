"""Rounding errors of SciPy's cosine and sine transforms of float32 numbers, for scripts/scipy_distro.sh, which runs this inside the emulated
Python: one line per transform and type, to standard output.

The input is that of SciPy's tests, 0, 1, 2, ..., n-1, for all n from 2 to 1100, and the error the one that they look at: the largest error of an
element divided by the largest element, here against the result in double precision.  Unit: 1e-7, which is what test_definition[13-3-float32]
allows (sine transform of type 3; the other tests for float32 allow 1e-6 or 1e-5).  The last line is about that test: its reference
is FFTW's result in single precision, which has an error itself.
"""

import os
import sys

import numpy as np
import scipy
from scipy.fft import dct, dst

module = sys.argv[1]
for name, transform in (("dct", dct), ("dst", dst)):
    for t in (1, 2, 3, 4):
        e = []
        for n in range(2, 1101):
            x = np.arange(n, dtype=np.float32)
            exact = transform(x.astype(np.float64), type=t)
            e.append(
                float(
                    np.abs(transform(x, type=t).astype(np.float64) - exact).max()
                    / np.abs(exact).max()
                    * 1e7
                )
            )
        print(
            f"{module},{name},{t},{len(e)},{sum(v > 1 for v in e)},{np.mean(e):.2f},{max(e):.2f},"
        )
x = np.arange(1024, dtype=np.float32)
exact, here = dst(x.astype(np.float64), type=3), dst(x, type=3).astype(np.float64)
fftw = np.load(
    os.path.join(os.path.dirname(scipy.__file__), "fftpack", "tests", "fftw_single_ref.npz")
)["dst_3_1024"].astype(np.float64)
error = [
    float(np.abs(a - b).max() / exact.max() * 1e7)
    for a, b in ((here, exact), (fftw, exact), (here, fftw))
]
print(
    f"{module},dst,3,1,{int(error[2] > 1)},{error[0]:.2f},{error[0]:.2f},"
    f"n = 1024 only: error {error[0]:.2f}; error of FFTW's result {error[1]:.2f}; difference between the two {error[2]:.2f}"
)
