# Integration

This document is for projects that contain a copy of pocketfft, and for distributions that package
them. A program gets the engine when its copy of the header is replaced. Its own code stays as it
is.

## 1. What to replace, and what a caller gets

pocketfft is one header, `pocketfft_hdronly.h`. Put
[dist/pocketfft_hdronly_rvv.h](../dist/pocketfft_hdronly_rvv.h) in its place, under the old name.
This file contains the engine. A project that prefers separate files takes `pocketfft_hdronly.h`,
`pocketfft_rvv.h` and the directory `pocketfft_rvv/`. The patch in [dist/](../dist) shows what
differs from upstream's header `4d865cb` (branch `cpp`).

All functions of upstream keep their meaning. So do the names of the namespace `detail` that NumPy
uses: `VLEN`, `get_plan`, `pocketfft_c`, `pocketfft_r`, `arr` and `cmplx`. A program that hands
vector types of its own to these plan classes compiles only with `POCKETFFT_NO_RVV`. Results differ
from upstream's in the last bits ([correctness-report.md](correctness-report.md), section 1).
Transforms of `long double` use upstream's code.

No option is needed to get the engine. What the compiler makes of the header depends on how the file
is compiled:

| compiled for | compiler | result |
|:---|:---|:---|
| RISC-V without V, such as `-march=rv64gc` | GCC 14, clang 19 or newer, for Linux | the engine if the kernel reports V, otherwise scalar code; decided at run time |
| RISC-V with V, such as `-march=rv64gcv` or a profile that contains it | GCC 14, clang 18 or newer | the engine; the program needs a processor with V |
| RISC-V, older compilers | | upstream's code |
| other architectures | | upstream's code |

A package that has to run on every RISC-V processor is compiled without V. With V, the compiler may
use vectors outside of the engine as well, and the program stops with an illegal instruction on a
processor without them.

## 2. NumPy, SciPy, PyTorch and ITK

| project | its copy of pocketfft | the file that includes it |
|:---|:---|:---|
| NumPy | `numpy/fft/pocketfft` | `numpy/fft/_pocketfft_umath.cpp` |
| SciPy up to 1.17 | `scipy/_lib/pocketfft` | `scipy/fft/_pocketfft/pypocketfft.cxx` |
| PyTorch | `third_party/pocketfft` | `aten/src/ATen/native/mkl/SpectralOps.cpp` |
| ITK | `Modules/ThirdParty/PocketFFT` | the `PocketFFT` image filters |

NumPy, SciPy and PyTorch have a git submodule there. For them, the new header has to be in the
repository that the submodule names, or the submodule has to name another one. ITK has a copy.

* **NumPy** makes a new plan in every call. It hands 8 or more lines over together and transforms
  fewer one by one, with the plan classes.
* **SciPy** keeps 16 plans and can use several threads. From 1.18 on it has another FFT library and
  gains nothing.
* **PyTorch** uses pocketfft where it has no MKL, so on every RISC-V processor. It hands over a
  whole tensor with all axes, for one thread.
* **ITK** hands over a whole image, for several threads.

[performance-report.md](performance-report.md) has estimates for the first three. ITK was not tried.

## 3. Compilers

* **GCC 14 and link-time optimization.** With `-flto`, GCC 14 cannot compile vector intrinsics. It
  stops with `target specific builtin not available` or an internal error. Add `-fno-lto` for the
  file that includes the header. clang 19 has no such problem.
* **C++11** or newer is needed, as for upstream's header.
* **Subsets of V** for embedded processors, such as Zve32x, are not enough.
* **The draft V 0.7.1** (Allwinner D1, TH1520, SG2042) is another instruction set. These processors
  get scalar code, even if their kernel reports V.
* **Size.** A module with the engine is several times as large and takes longer to compile
  ([performance-report.md](performance-report.md), section 4).

## 4. An installed NumPy, SciPy or PyTorch

**NumPy and SciPy** contain pocketfft in one extension module each: `_pocketfft_umath` and
`pypocketfft`. This module can be compiled again from the source of the same version and put in the
place of the old one. Nothing else has to be built. The scripts in
[scripts/distro/](../scripts/distro) do this for Ubuntu's packages for riscv64. They download the
packages, compile the module, and run the project's own tests with it, without installing anything:

```bash
scripts/distro/numpy/run.py sizes tests
```

```bash
scripts/distro/scipy/run.py tests   # hours
```

On a RISC-V computer, a few commands do it for the installed NumPy
([hardware-run-guide.md](hardware-run-guide.md), section 6).

Two things are not obvious. SciPy's module needs the options of its build file,
`-DPOCKETFFT_PTHREADS -DPOCKETFFT_CACHE_SIZE=16`. NumPy's module includes the private header
`npy_config.h`, which needs files of NumPy's build; the script has a small one in its place.

**PyTorch** is one large library, but it lets other libraries replace its operators.
[pytorch/](../pytorch/README.md) has an extension that does this for the FFT. A program loads it
with one line.

## 5. Several versions in one process

Libraries with and without the engine, or with different versions of pocketfft, can live in one
process. All classes of the engine are in one namespace. Its name contains the engine's version and
the options for threads, plans, memory and exceptions, so the linker does not mix them up. There are
two rules for the files of one program. Those that set `POCKETFFT_THREAD_MAP` or
`POCKETFFT_GET_PLAN` must all name the same function. And the two macros for experiments,
`POCKETFFT_RVV_STRIP_BYTES` and `POCKETFFT_RVV_GROUP_BYTES`, have to be the same everywhere.

## 6. What callers can do themselves

* **Keep plans.** Up to 64 points, an estimated 30 % to 61 % of a call of NumPy is the plan.
  `-DPOCKETFFT_CACHE_SIZE=16` in the build of NumPy or PyTorch keeps 16 of them. Upstream's cache
  has weaknesses, though. All threads share it, so a process made by `fork()` waits forever if
  another thread held its lock at that moment. A program that ends while a thread transforms can
  crash. And plans of long lines are large: for a prime length, at least three times as large as the
  line. A library that cannot accept this brings a store of its own, `POCKETFFT_GET_PLAN`;
  `pytorch/fft_plugin.cpp` has one.
* **Hand over all lines at once** instead of calling the function in a loop. Then short lines and
  columns are transformed together.
* **NumPy: single precision for single precision.** `numpy.fft.fft` calculates a `complex64` array
  in double precision and converts the result (seen in NumPy 2.2.3 and 2.5.3). The reason is the
  factor 1: `_raw_fft` passes it as a Python integer, and that selects the loop for `double`. A
  `float32` instead would do, as it already happens with `norm="ortho"`.
* **Use threads.** PyTorch does not pass `nthreads`, so an FFT uses one thread whatever
  `torch.set_num_threads` says. Threads share the lines; one line is always the work of one thread.
* **Avoid large prime factors.** `scipy.fft.next_fast_len`, or `good_size_cmplx` and
  `good_size_real` in `pocketfft::detail::util`, return the next length without them.
* **Use real transforms for real numbers.** For arrays and for lines of 1,024 points and more,
  `rfft` takes an estimated 0.5 to 0.7 times the cycles of `fft`. For one line of 16 or 64 points it
  is not faster, partly because its plan costs more.

## 7. Switches

| switch | where | effect |
|:---|:---|:---|
| `POCKETFFT_DISABLE_RVV` | environment | scalar code from the same program, for comparisons or if a processor makes mistakes. Any value switches the engine off, also `0`. It is read once, before the first transform |
| `POCKETFFT_NO_RVV` | macro | leaves the engine out |
| `POCKETFFT_NO_VECTORS` | macro | upstream's: leaves out all vector code, the engine included |
| `POCKETFFT_GET_PLAN` | macro | the program's own store of plans: the name of a function template `f<Plan>(length)` that returns a `std::shared_ptr<Plan>`, a new one or one that it has kept |
| `POCKETFFT_THREAD_MAP` | macro | the program's own threads: the name of a function `f(n, g)` that calls `g(0)` to `g(n-1)` on them, waits for all and passes exceptions on |
| `POCKETFFT_CACHE_SIZE` | macro | upstream's: how many plans of each kind are kept; 0 if it is not set |
| `POCKETFFT_NO_MULTITHREADING` | macro | upstream's: one thread, whatever the caller asks for |
| `POCKETFFT_PTHREADS` | macro | upstream's: its threads survive `fork()` |
| `POCKETFFT_USE_POSIX_MEMALIGN` | macro | upstream's: memory comes from `posix_memalign` |
| `POCKETFFT_NO_EXCEPTIONS` | macro | upstream's: an error ends the program |
| `POCKETFFT_NAMESPACE` | macro | upstream's: another name for the namespace `pocketfft` |
| `POCKETFFT_RVV_STRIP_BYTES`, `POCKETFFT_RVV_GROUP_BYTES` | macro | for experiments: how many bytes of a row are transformed together (`pocketfft_rvv/tuning.h`). The first is a power of two from 256 on, the second a multiple of 256 |

The header defines `POCKETFFT_RVV` as 1 if it contains the engine, and
`POCKETFFT_RVV_VERSION_MAJOR`, `_MINOR` and `_PATCH`.
