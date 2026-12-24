"""Functions of PyTorch that end in its FFT, for scripts/torch_cycles.py, which runs this inside the emulated Python:

    torch_calls.py <library with other kernels, or -> <how often to count the first call> <the second one> ...

Each call is made twice, so that plans, memory and caches are as in the middle of a program, and then counted: between two marks for the
plugin rvvcost.
"""
import os
import sys

import torch

torch.set_num_threads(1)
torch.manual_seed(1)
if sys.argv[1] != "-":
    torch.ops.load_library(sys.argv[1])

c64 = torch.complex64
line, frames, sound, window = torch.randn(1024, dtype=c64), torch.randn(128, 400), torch.randn(80000), torch.hann_window(400)
image, layer, modes = torch.randn(256, 256, dtype=c64), torch.randn(4, 14, 14, 384), torch.randn(4, 32, 64, 33, dtype=c64)
CALLS = [
    lambda: torch.fft.fft(line),
    lambda: torch.fft.rfft(frames),
    lambda: torch.stft(sound, 400, 160, window=window, return_complex=True),            # 5 seconds at 16 kHz, as speech recognition does it
    lambda: torch.fft.fft2(image),
    lambda: torch.fft.rfft2(layer, dim=(1, 2), norm="ortho"),                           # a network that filters images in the frequency domain
    lambda: torch.fft.irfft2(modes, s=(64, 64)),                                        # a Fourier neural operator, back
]


def mark():
    try:
        os.lseek(-7, 0, 0)
    except OSError:
        pass


for f, n in zip(CALLS, sys.argv[2:]):
    for _ in range(2):
        y = f()
    mark()
    for _ in range(int(n)):
        y = f()
    mark()
