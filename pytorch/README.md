# The engine for an installed PyTorch

PyTorch is one large library, and nobody should have to build it for a faster FFT. It lets other
libraries replace its operators, though. `fft_plugin.cpp` does this for `torch.fft`, `torch.stft`
and `torch.istft`: it is a small library that contains pocketfft with the RISC-V engine, and a
program loads it with one line. [docs/performance-report.md](../docs/performance-report.md)
estimates what that gains.

## Build

You need GCC 14 or clang 19, or a newer one, and PyTorch's headers. On Debian 13 and Ubuntu 25.04
these are the packages `g++-14` and `libtorch-dev`; a PyTorch from `pip` brings its headers along.

```bash
pytorch/build.sh fft_plugin.so
```

The library belongs to the version of PyTorch that it was compiled for. `pytorch/build.sh --help`
lists the settings for another Python or compiler. `make extension` builds the library in `build/`
and checks it.

## Use

```python
import torch

torch.ops.load_library("./fft_plugin.so")
x = torch.fft.rfft(torch.randn(128, 400))
```

PyTorch warns once that kernels are replaced. Nothing else changes for the program: arguments,
results, gradients and errors are the same, apart from the last bits of the results.

## What it does differently

* **It keeps plans.** PyTorch makes a new plan in every call. The extension keeps the last 16 plans
  of each kind for each thread, for lines of up to 65,536 points.
* **It uses several threads.** PyTorch's own FFT uses one. The extension lets the threads of
  PyTorch's other operators share the lines of a tensor: one for every 32,768 numbers, and at most
  as many as `torch.set_num_threads` allows. One line is always the work of one thread. The number
  of threads does not change the result, except in the last bits if there are only a few lines.
* **After `fork()` it uses one thread**, as in the worker processes of a `DataLoader`. GCC's OpenMP
  waits forever there if the parent had threads. The kept plans have no lock that a child could wait
  for.

On a processor without the vector extension it runs pocketfft's scalar code, with the same plans and
threads.

## Check

```bash
python3 pytorch/check.py ./fft_plugin.so
```

This compares the results with those of PyTorch's own kernels. It also checks what PyTorch's tests
leave out: the same bits with any number of threads, several threads of the program at once,
processes made by `fork()`, memory, and errors. `scripts/distro/torch/run.py` runs PyTorch's own
tests with the extension, on Ubuntu's packages in an emulator;
[docs/correctness-report.md](../docs/correctness-report.md) has the results.

## Limits

* It was tested with PyTorch 2.6.0 from Ubuntu 25.04, in an emulator. No RISC-V board was available.
* Programs that PyTorch has compiled ahead of time (AOTInductor) call PyTorch's own kernels directly
  and do not use it.
* A PyTorch with MKL has a faster FFT for x86-64 already. There is no MKL for RISC-V.
