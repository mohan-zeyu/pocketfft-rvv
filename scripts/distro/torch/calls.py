# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Functions of PyTorch that end in its FFT, for run.py, which runs this in the emulated Python.

calls.py <library with other kernels, or -> <repetitions of the first call> <of the second>...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from counted import count

torch.set_num_threads(1)
torch.manual_seed(1)
if sys.argv[1] != "-":
    torch.ops.load_library(sys.argv[1])

line = torch.randn(1024, dtype=torch.complex64)
frames = torch.randn(128, 400)
sound, window = torch.randn(80000), torch.hann_window(400)
image = torch.randn(256, 256, dtype=torch.complex64)
layer = torch.randn(4, 14, 14, 384)
modes = torch.randn(4, 32, 64, 33, dtype=torch.complex64)

CALLS = [
    lambda: torch.fft.fft(line),
    lambda: torch.fft.rfft(frames),
    # 5 seconds at 16 kHz, as in speech recognition
    lambda: torch.stft(sound, 400, 160, window=window, return_complex=True),
    lambda: torch.fft.fft2(image),
    # a network that filters images in the frequency domain
    lambda: torch.fft.rfft2(layer, dim=(1, 2), norm="ortho"),
    # the way back of a Fourier neural operator
    lambda: torch.fft.irfft2(modes, s=(64, 64)),
]


for call, repetitions in zip(CALLS, sys.argv[2:], strict=True):
    count(call, int(repetitions))
