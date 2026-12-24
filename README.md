# pocketfft with a vector engine for RISC-V

[pocketfft](https://github.com/mreineck/pocketfft) is the FFT inside NumPy, SciPy (up to 1.17), PyTorch on processors without MKL, and ITK. On RISC-V their copies run scalar code; only the newest one, ITK's, can use vectors, for several lines at once and if the whole program is compiled with V. This repository is pocketfft
with an engine written in RVV 1.0 intrinsics: one header more, the same interface, no build option.

* **One binary for all processors.** Vectors of any length; code for `rv64gc` contains the engine as well and chooses at run time.
* **Made for the calls that programs make.** One line with a new plan, many lines, columns, images, real data, cosine transforms, lengths with large prime factors.
* **Nothing changes for other architectures.** There the preprocessor produces the same text as from upstream's header.

## How fast

Estimated cycles on four cores, from published measurements of each vector instruction. Larger is better:

<!-- gen:headline -->
| call | scalar / now, X60 | scalar / now, C920v2 | scalar / now, X100 | scalar / now, P870 | round 2 / now, X60 | round 2 / now, C920v2 | round 2 / now, X100 | round 2 / now, P870 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `numpy.fft.fft(x)`, 1,024 points, `complex128` | 2.30 | 1.34 | 1.58 | 1.54 | 1.70 | 1.50 | 1.64 | 1.60 |
| `numpy.fft.fft(x)`, 65,536 points | 2.35 | 1.29 | 1.63 | 1.40 | 1.55 | 1.39 | 1.61 | 1.34 |
| `numpy.fft.fft(x)`, 64 rows of 1,024 | 2.72 | 1.40 | 1.77 | 1.59 | 1.81 | 1.54 | 1.76 | 1.64 |
| `numpy.fft.fft(x, axis=0)`, 1,024 rows of 64 | 3.07 | 1.58 | 2.02 | 1.64 | 2.15 | 1.75 | 2.10 | 1.66 |
| `numpy.fft.rfft(x)`, 1,024 points, `float64` | 2.21 | 1.37 | 1.63 | 1.41 | 1.67 | 1.43 | 1.57 | 1.34 |
| `numpy.fft.fft(x)`, 251 points, a prime | 2.41 | 1.35 | 1.68 | 1.58 | 1.79 | 1.49 | 1.71 | 1.58 |
| `torch.fft.rfft`, 128 frames of 400, `float32` | 3.77 | 2.17 | 2.49 | 2.28 | 1.85 | 1.78 | 1.81 | 3.59 |
| `torch.fft.rfft2`, 4 x 14 x 14 x 384, axes 1 and 2 | 15.15 | 8.65 | 11.14 | 7.80 | 29.64 | 11.03 | 29.44 | 10.46 |
| `scipy.fft.dctn(x)`, 256 x 256, `float64` | 2.59 | 1.47 | 1.90 | 1.57 | 2.02 | 1.56 | 1.90 | 1.50 |

Source: `results/cycles.csv`.
<!-- /gen -->

<!-- gen:memory -->
The estimates leave out the time that a core waits for memory. A timing simulation with caches and DRAM (gem5; `docs/performance-report.md`, section 8) includes it. There, on in-order cores, `numpy.fft.fft(x, axis=0)` of 1,024 rows of 256 numbers is 3.5 to 6.0 times as fast as with the scalar code and 2.2 to 3.8 times as fast as in the second round, one line of 65,536 points 2.5 to 3.0 and 1.3 to 1.7 times; on an out-of-order core that line is 1.7 and 1.6 times as fast.
<!-- /gen -->

**No RISC-V board was available.** All of this is an estimate, and `docs/performance-report.md` says how far it can be trusted. On a board, this one command measures the same calls (in a clone with the full history, because it compiles the second round, too):

```sh
RV_GXX=g++-14 RV_CLANGXX=clang++-19 python3 bench/board.py --core x60
```

## How exact

<!-- gen:result -->
126,576 checks, none failed: 90,800 with random arrays, single lines, other uses and allocations that fail, 15,256 against NumPy, 20,520 against FFTW. The largest relative rms error of a transform with the engine is 9.7e-16 for `double` and 3.4e-07 for `float`; against FFTW, the largest single error divided by the largest number of the reference is 1.1e-15 and 3.4e-07 (scalar code: 1.4e-15 and 3.8e-07). For the inputs that are hardest on sums, the largest rms error is 3.0 epsilon; with the scalar code it is 18.5.
<!-- /gen -->

<!-- gen:consumers -->
The projects' own FFT tests, run on Ubuntu's packages for riscv64 with the engine at vector lengths from 128 to 1,024 bits: 156 of 156 pass in NumPy, 6,773 of 6,775 pass in SciPy, 324 of 324 pass in PyTorch. `docs/numpy-distro.md` shows them, and section 7 there what the others are about.
<!-- /gen -->

The details are in `docs/correctness-report.md`.

## How to use it

Replace `pocketfft_hdronly.h` in your project by `dist/pocketfft_hdronly_rvv.h`, or put `pocketfft_hdronly.h` and `pocketfft_rvv.h` side by side. GCC 14 or clang 19 is needed (clang 17 if the whole program is compiled with V); older compilers get the scalar code. With GCC 14, the file
must not be compiled with `-flto`. `docs/integration.md` has the switches, what each project calls, and what else would make its transforms faster.

An installed PyTorch need not be built again. `pytorch/build.sh fft_plugin.so` compiles an extension that gives it the engine; then `torch.ops.load_library("./fft_plugin.so")` in a program is enough.
Besides GCC 14 or clang 19 it needs PyTorch's headers (in Ubuntu 25.04 the package `libtorch-dev`).

<!-- gen:extension -->
With Ubuntu's PyTorch 2.6.0 the extension makes six typical calls from Python 1.4 to 13 times as fast on the four cores of the estimates (`docs/numpy-distro.md`, section 8).
<!-- /gen -->

## What is where

| | |
|:---|:---|
| `pocketfft_rvv.h` | the engine |
| `pocketfft_hdronly.h`, `upstream/` | pocketfft with the hooks for it, and without |
| `dist/` | both in one file, and the hooks as a patch |
| `docs/design.md` | how the engine works, why, what was wrong before, what was left alone |
| `docs/performance-report.md`, `docs/correctness-report.md` | measurements and checks |
| `docs/integration.md`, `docs/numpy-distro.md` | using it in NumPy, PyTorch, SciPy, ITK; Ubuntu's NumPy, SciPy and PyTorch with the engine, and what their own tests say |
| `pytorch/` | the extension for an installed PyTorch |
| `docs/hardware-run-guide.md`, `docs/related-work.md` | measuring on a board; what others have done |
| `bench/calls.cpp`, `bench/cycles.py`, `bench/board.py`, `bench/gem5/` | the calls; their estimated cycles; the same on a board; a timing simulation |
| `plugins/` | the cost model: a QEMU plugin and the measured costs of four cores |
| `tests/`, `scripts/check_*` | the checks |
| `results/` | all measurements; the tables in the documents are generated from them (`docs/gen_tables.py`) |
| `scripts/toolchain.py`, `make_single_header.py`, `fetch_fftw.sh`, `count_lengths.py`, `package_deliverables.sh` | compilers and emulator, the files in `dist/`, FFTW for the checks, instruction counts, a hand-over package |
| `scripts/numpy_distro/`, `scipy_distro.sh`, `torch_distro.sh` | Ubuntu's NumPy, SciPy and PyTorch with the engine: their own tests |
| `docs/rounds-1-2/`, `results/rounds-1-2/`, `harness/`, the older scripts (`build.sh`, `common.sh`, `run_*`, `measure_*`, `insncount.sh`, `numpy_sweep.sh`, `make_report_tables.py`, `summarize_correctness.py`) | the record of the first two rounds, whose engine was replaced, and its tools |

## Checking it

With packages of Ubuntu 24.04 only; these are the two main checks of the CI (`.github/workflows/ci.yml` has the others):

```sh
sudo apt-get install g++-14-riscv64-linux-gnu clang-19 qemu-user python3-numpy
```

```sh
RV_CLANGXX=clang++-19 QEMU_RV=qemu-riscv64 python3 scripts/check_numpy.py --quick
```

```sh
RV_CLANGXX=clang++-19 QEMU_RV=qemu-riscv64 python3 scripts/check_arrays.py --quick
```

Without `--quick` the scripts write `results/check_*.csv`.

## History

| round | |
|:---|:---|
| 1 and 2 (November 2026) | vector code for every pass of one line; choice at run time. Tuned by counting instructions, which hides what an instruction and a cache miss cost |
| 3 (December 2026) | a new engine, designed with a cost model and with the calls of NumPy, PyTorch and SciPy. `docs/design.md`, section 2, lists what was wrong |

BSD 3-clause license, like pocketfft.
