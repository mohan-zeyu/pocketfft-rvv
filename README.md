# pocketfft for RISC-V vectors

[pocketfft](https://github.com/mreineck/pocketfft) is the FFT inside NumPy, SciPy (up to 1.17), ITK,
and PyTorch on processors without MKL. This repository adds an engine for RISC-V to it, written with
intrinsics of the vector extension RVV 1.0. The interface stays the same. One program runs on every
RISC-V processor: with vector registers of 128 bits or more, and without vectors. Nothing changes on
other architectures.

## Speed

How many times as fast as upstream's scalar code, estimated for four cores:

<!-- gen:speed -->
| call | X60 | C920v2 | X100 | P870 |
| :--- | ---: | ---: | ---: | ---: |
| `numpy.fft.fft`, 1,024 points | 2.3 | 1.4 | 1.6 | 1.5 |
| `numpy.fft.fft`, 1,024 x 64, axis 0 | 3.1 | 1.6 | 2.0 | 1.6 |
| `numpy.fft.rfft`, 32 x 2,048 | 2.7 | 1.5 | 1.8 | 1.5 |
| `torch.fft.rfft`, 128 x 400 | 3.8 | 2.2 | 2.5 | 2.3 |
| `torch.fft.rfft2`, 4 x 32 x 64 x 64 | 6.1 | 3.2 | 4.1 | 3.5 |
| `scipy.fft.dctn`, type 2, 256 x 256 | 2.7 | 1.5 | 1.9 | 1.6 |
<!-- /gen -->

SpacemiT X60 and X100 have vector registers of 256 bits, XuanTie C920v2 and SiFive P870 of 128 bits;
the X60 works in order. **These numbers are estimates**: no RISC-V board was available. They add up
the published cost of each vector instruction. The [performance report](docs/performance-report.md)
says how far to trust them, what is not faster, and how the engine compares with upstream's vector
code on x86-64 and ARM. The [hardware guide](docs/hardware-run-guide.md) says how to measure on a
board.

The results agree with NumPy, FFTW and upstream's scalar code to rounding, as the [correctness
report](docs/correctness-report.md) shows.

## Quick start

`dist/pocketfft_hdronly_rvv.h` is pocketfft with the engine in one file. This program,
`example.cpp`, transforms eight numbers:

```cpp
#include <iostream>
#include "pocketfft_hdronly_rvv.h"

int main() {
  std::vector<std::complex<double>> x{0, 1, 2, 3, 4, 5, 6, 7}, y(8);
  const pocketfft::shape_t shape{8}, axes{0};
  const pocketfft::stride_t strides{sizeof(x[0])};  // in bytes
  pocketfft::c2c(shape, strides, strides, axes, pocketfft::FORWARD, x.data(), y.data(), 1.);
  for (auto z : y) std::cout << z << '\n';
}
```

On a RISC-V machine:

```bash
g++-14 -O2 -I dist example.cpp -o example && ./example
```

On another computer, with a cross compiler and an emulator (Ubuntu 24.04: `g++-14-riscv64-linux-gnu`
and `qemu-user`):

```bash
riscv64-linux-gnu-g++-14 -O2 -static -I dist example.cpp -o example
qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=256 ./example
```

```
(28,0)
(-4,9.65685)
(-4,4)
(-4,1.65685)
(-4,0)
(-4,-1.65685)
(-4,-4)
(-4,-9.65685)
```

With `-cpu rv64,v=false`, a processor without vectors, the same program prints the same numbers. It
then runs the scalar code.

**Requirements.** GCC 14 or clang 19, or newer; clang 18 is enough for a program that is compiled
with V. Older compilers get upstream's code. No option is needed, but GCC 14 cannot compile the
header with `-flto`. A program that is compiled without V chooses at run time, on Linux.

## Use

* **NumPy, SciPy, ITK**: replace the header in their copy of pocketfft. For an installed NumPy or
  SciPy, one extension module has to be compiled again: [docs/integration.md](docs/integration.md).
* **PyTorch**: the same, or an extension for a PyTorch that is installed already:
  [pytorch/](pytorch/README.md).
* **Other programs** with a copy of pocketfft gain without a change of their code.
  [docs/integration.md](docs/integration.md) lists all switches and what callers can do themselves.

The program uses vectors if Linux allows them for the process. `POCKETFFT_DISABLE_RVV=1` in the
environment switches them off.

## Check

The checks run in an emulator, on an x86-64 computer with Ubuntu 24.04. The first run downloads FFTW
from Ubuntu's archive:

```bash
sudo apt-get install make g++ g++-14-riscv64-linux-gnu g++-14-aarch64-linux-gnu clang-19 \
  qemu-user python3-numpy
make check
```

`make check` compares with NumPy, FFTW and the scalar code, for several vector lengths and without
vectors. It takes minutes. `make` alone lists the other targets. The [correctness
report](docs/correctness-report.md) says what is checked and what is not.

## What is where

| | |
|:---|:---|
| [`pocketfft_hdronly.h`](pocketfft_hdronly.h) | upstream's header with the hooks for the engine |
| [`pocketfft_rvv.h`](pocketfft_rvv.h), [`pocketfft_rvv/`](pocketfft_rvv) | the engine |
| [`dist/`](dist) | both in one file, and the hooks as a patch |
| [`pytorch/`](pytorch) | the extension for an installed PyTorch |
| [`tests/`](tests), [`bench/`](bench), [`plugins/`](plugins) | checks; estimates and measurements; the cost model |
| [`scripts/`](scripts) | tools; NumPy's, SciPy's and PyTorch's own tests with Ubuntu's packages |
| [`results/`](results) | every measured number; the tables in the documents are made from them |
| [`upstream/`](upstream) | upstream's header, unchanged |
| [`docs/design.md`](docs/design.md) | how the engine works and why |
| [`docs/performance-report.md`](docs/performance-report.md) | how fast it is, and how far to trust the estimates |
| [`docs/correctness-report.md`](docs/correctness-report.md) | how accurate it is, and how it was checked |
| [`docs/integration.md`](docs/integration.md) | how to use it in other projects; all switches |
| [`docs/hardware-run-guide.md`](docs/hardware-run-guide.md) | how to measure on a board |
| [`docs/related-work.md`](docs/related-work.md) | other FFTs for RISC-V vectors |
| [`docs/technical-report/main.pdf`](docs/technical-report/main.pdf) | the whole work in one report, with figures |

[CHANGELOG.md](CHANGELOG.md) has the versions, [CONTRIBUTING.md](CONTRIBUTING.md) the rules for
changes.

## Status and limits

* The code is complete and checked in emulators, and with the FFT tests of NumPy, SciPy and PyTorch.
  It has not run on a RISC-V processor, and it has not been offered to upstream.
* The engine is large. NumPy's FFT module grows from 286 KB to 962 KB, 3.4 times. A module with the
  same transforms takes 41 s instead of 13 s to compile (GCC 14, `-O2`). There is no switch for a
  smaller engine.
* Lines of 3 to 15 points for which a plan exists take up to 39 % more cycles than with scalar code,
  by the estimate. A few narrow arrays are slower, too.
* `long double` uses upstream's scalar code.
* With registers of 512 bits and more the results are right, but nobody knows whether the engine is
  fast.

## Licence

BSD-3-Clause, like pocketfft: [LICENSE.md](LICENSE.md). [THIRD_PARTY.md](THIRD_PARTY.md) lists what
comes from other projects.
