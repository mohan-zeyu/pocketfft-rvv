# Using the header in NumPy, PyTorch, SciPy and ITK

What each project calls, what it has to change, and what else would make its transforms faster. The survey behind this, with the quoted source code of all four projects
(November 2026), is in `docs/rounds-1-2/integration-survey.md`.

## 1. Replacing the header

pocketfft is one header, and every project has its own copy. Replace it by `dist/pocketfft_hdronly_rvv.h`, or by `pocketfft_hdronly.h` with `pocketfft_rvv.h` beside it. No call changes,
and no build option is needed:

| the file that includes it is compiled for | compiler | result |
|:---|:---|:---|
| RISC-V with V (`-march=rv64gcv`, RVA23) | GCC 14 or clang 17 and later | the engine; on Linux the header still looks at `POCKETFFT_DISABLE_RVV` and at what the kernel reports, but the program needs a processor with V anyway |
| RISC-V without V (`-march=rv64gc`: Debian, Fedora, Ubuntu before 25.10) | GCC 14 or clang 19 and later, Linux | the engine if the kernel reports V, upstream's code if not |
| RISC-V, older compilers | | upstream's code |
| anything else | | upstream's code, unchanged |

Switches:

* `-DPOCKETFFT_NO_RVV` leaves the engine out, `-DPOCKETFFT_NO_VECTORS` as well.
* The environment variable `POCKETFFT_DISABLE_RVV` (any value) switches to upstream's code at the start of a program: two versions from one binary.
* GCC 14 cannot compile vector intrinsics with `-flto`; the file needs `-fno-lto`.

Files or libraries with and without the engine, or with another version of pocketfft, can be parts of one program: the engine's plans have names of their own.

## 2. The projects

| project | version it has | calls | effect of a new header |
|:---|:---|:---|:---|
| NumPy, `numpy/fft/_pocketfft_umath.cpp` | `33ae5dc` (2024) | for 8 lines or more along the innermost of the other axes: the public functions; for fewer, or if it has to append zeros: `get_plan` and `exec` of the plan, line by line. A new plan for every such group: `axis=1` of 100 x 64 x 3 is done three lines at a time with 100 plans | faster (section 3 of `docs/performance-report.md`). NumPy uses names of the namespace `detail` (`VLEN`, `get_plan`, `pocketfft_c`, `pocketfft_r`, `arr`, `cmplx`); they are all still there |
| PyTorch, `aten/src/ATen/native/mkl/SpectralOps.cpp` | `0fa0ef5` (2024) | the public functions with the whole tensor and all axes, one thread, a new plan in every call | faster (section 4). Without building PyTorch: see below |
| SciPy up to 1.17, `scipy/fft/_pocketfft` | a copy of the C++ version | the public functions, 16 plans kept, `workers` threads; `dct` and `dst` too | faster (section 5). Ubuntu 25.04 has 1.14.1 |
| SciPy 1.18 and later | none: it uses ducc0 | | none |
| ITK, `Modules/ThirdParty/PocketFFT` | `c90e55b` (2026) | the public functions, all axes of an image, in place, several threads | faster (as for `fft2` in PyTorch) |

What does not gain, mostly lines of a few points, is listed in section 11 of `docs/performance-report.md`.

Whether NumPy calls the public functions depends on the header: it asks `VLEN<T>::val`. Upstream's header says 1 for a program compiled without V, and NumPy transforms line by line then; the
engine says 8 (`docs/design.md`, section 5).

**A PyTorch that is installed already** can use the engine as an extension: PyTorch lets other libraries register kernels for its operators. This compiles `pytorch/fft_plugin.cpp` for it, in about a minute on a PC.
It needs GCC 14 or clang 19 (`g++-14` unless `CXX` says something else) and PyTorch's headers; in Ubuntu 25.04 these are the packages `g++-14` and `libtorch-dev`:

```sh
pytorch/build.sh fft_plugin.so
python3 pytorch/check.py ./fft_plugin.so        # compares it with PyTorch's own kernels
```

After that, one line in a program is enough, `torch.ops.load_library("./fft_plugin.so")`. The extension also does two things of section 3 that PyTorch does not: it keeps plans, for each thread the
last 16 of lines of up to 65,536 points, and it lets several of PyTorch's threads share the lines of a tensor of 65,536 numbers and more.

`docs/numpy-distro.md` shows all this in practice: Ubuntu's NumPy and SciPy with a new FFT module and nothing else, Ubuntu's PyTorch with the extension, and the results of their own tests.

## 3. What the projects could do in addition

**Keep plans.** For lines of up to 64 points, 30 to 61 % of a call is the plan. Estimated cycles of a `numpy.fft` call for one line, as it is and with the 16 plans that `-DPOCKETFFT_CACHE_SIZE=16` keeps, one
option in NumPy's or PyTorch's build:

<!-- gen:plan-cache -->
| call | type | n | X60: a plan per call | 16 plans | ratio | C920v2: a plan per call | 16 plans | ratio |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| `fft` | double | 8 | 1,785 | 1,235 | 1.45 | 1,124 | 784 | 1.43 |
| `fft` | double | 16 | 2,567 | 1,326 | 1.94 | 1,729 | 897 | 1.93 |
| `fft` | double | 64 | 4,375 | 2,445 | 1.79 | 3,472 | 1,875 | 1.85 |
| `fft` | double | 256 | 12,846 | 8,069 | 1.59 | 11,556 | 7,016 | 1.65 |
| `fft` | double | 1,024 | 43,651 | 33,294 | 1.31 | 41,144 | 30,653 | 1.34 |
| `fft` | double | 4,096 | 166,232 | 139,794 | 1.19 | 157,985 | 130,135 | 1.21 |
| `fft` | double | 65,536 | 3,511,101 | 3,365,729 | 1.04 | 3,423,675 | 3,261,436 | 1.05 |
| `fft` | double | 1 | 1,328 | 809 | 1.64 | 815 | 496 | 1.64 |
| `fft` | double | 13 | 3,022 | 1,437 | 2.10 | 1,993 | 954 | 2.09 |
| `fft` | double | 17 | 3,378 | 1,587 | 2.13 | 2,278 | 1,056 | 2.16 |
| `fft` | double | 61 | 8,710 | 5,449 | 1.60 | 7,318 | 4,643 | 1.58 |
| `fft` | double | 127 | 22,139 | 16,124 | 1.37 | 20,300 | 15,199 | 1.34 |
| `fft` | double | 251 | 63,686 | 30,464 | 2.09 | 61,695 | 30,765 | 2.01 |
| `rfft` | double | 26 | 4,245 | 1,713 | 2.48 | 2,791 | 1,150 | 2.43 |
| `rfft` | double | 29 | 4,125 | 1,908 | 2.16 | 2,966 | 1,425 | 2.08 |
| `rfft` | double | 34 | 4,626 | 1,870 | 2.47 | 3,197 | 1,290 | 2.48 |
| `rfft` | double | 37 | 4,977 | 2,507 | 1.99 | 3,789 | 1,836 | 2.06 |
| `rfft` | double | 61 | 7,386 | 4,005 | 1.84 | 6,246 | 3,496 | 1.79 |
| `rfft` | double | 151 | 24,586 | 16,121 | 1.53 | 22,342 | 15,388 | 1.45 |
| `rfft` | double | 961 | 60,822 | 45,841 | 1.33 | 64,057 | 48,390 | 1.32 |
| `rfft` | float | 1,763 | 91,005 | 61,474 | 1.48 | 97,923 | 64,681 | 1.51 |
| `irfft` | double | 26 | 4,178 | 1,646 | 2.54 | 2,736 | 1,095 | 2.50 |
| `irfft` | double | 37 | 4,961 | 2,490 | 1.99 | 3,775 | 1,822 | 2.07 |
| `rfft` | double | 16 | 2,826 | 1,458 | 1.94 | 1,772 | 921 | 1.92 |
| `rfft` | double | 64 | 5,231 | 2,129 | 2.46 | 3,864 | 1,541 | 2.51 |
| `rfft` | double | 1,024 | 29,687 | 20,161 | 1.47 | 26,937 | 17,789 | 1.51 |
| `rfft` | double | 4,096 | 108,919 | 85,528 | 1.27 | 101,973 | 78,205 | 1.30 |
| `irfft` | double | 1,024 | 28,513 | 18,987 | 1.50 | 27,337 | 18,190 | 1.50 |
| `rfft` | double | 225 | 12,951 | 6,244 | 2.07 | 10,928 | 5,424 | 2.01 |

Source: `results/cycles.csv`.
<!-- /gen -->

This cache is upstream's. All threads share it, behind a lock, and it goes when the program ends. That is right for most programs, but three things can happen that cannot without it. Plans of long lines add up: one for a prime
length takes 25 bytes per point in single precision, 16 of them for recordings of ten million samples several gigabytes. A process made by `fork()` waits forever if another thread held the lock at that moment. And a program that
ends while another thread is still transforming can crash. A library that has to live with all this defines `POCKETFFT_GET_PLAN` as the name of a function template `f<Plan>(length)` that returns a `std::shared_ptr<Plan>`, a new one
or one it has kept; `pytorch/fft_plugin.cpp` has one that avoids all three in ten lines.

**Hand over all lines at once.** One call for many lines is much faster than a loop over lines in Python, and for many lines it is also faster than one plan and many `exec` calls in C++, above
all if the lines are short or side by side in memory (`docs/design.md`, section 5, has numbers for 8 to 1,000 rows).

**NumPy: single precision for single precision.** `np.fft.fft(x)` of a `complex64` array is calculated in double precision: the factor 1 is handed to the ufunc as a Python integer, which selects
the loop for `double`, and the result is converted (NumPy 2.2.3 and 2.5.3; `rfft` too). With `norm="forward"` or `"ortho"`, or in the inverse transform, the factor is a `float32`, and the whole call is
calculated in single precision, with twice as many numbers in a vector and no conversions. A factor of the right type in `_raw_fft` would do.

**Use threads.** PyTorch does not pass `nthreads`, so a transform uses one processor whatever `torch.set_num_threads` says (the extension passes it). The threads share the lines, one line is always the work of one thread, and
lines of less than 1,000 points are not worth more than one thread for every four of them; this is upstream's rule. The result does not depend on the number of threads, except in the last bits if there
are fewer vectors of lines than threads (`docs/design.md`, section 5). By default pocketfft starts threads of its own. A program that has some already defines `POCKETFFT_THREAD_MAP` as the name of a function `f(n, g)` that calls
`g(0)` to `g(n-1)` on them, waits for all of them and passes exceptions on. `pytorch/fft_plugin.cpp` does this for PyTorch's threads: these wait busily for a while after every operator, and others would compete with them.

**Avoid lengths with large prime factors.** `pocketfft::detail::util::good_size_cmplx(n)` and `good_size_real(n)` return the next length with factors up to 11 or 5. `scipy.fft.next_fast_len` does the same.

**Use real transforms for real data.** `rfft` takes 0.5 to 0.65 of the time of `fft` for many lines and about two thirds for one line of 1,024 to 4,096 points. For one line of 16 or 64 points it is not faster (1.0 to 1.2 times the time), partly because its plan
costs more.

## 4. Things to know

* Results differ from those of upstream's code in the last bits, and so do single lines from the same lines in a larger array. Errors are as small as before (`docs/correctness-report.md`).
* `long double` uses upstream's code.
* A package that has to run everywhere is compiled for the baseline without V; the header then chooses at run time. If the whole file is compiled with V, the compiler uses vectors outside of the engine, too, and the program stops on a processor
  without them.
* The environment variable is read once, before the first transform.
* Processors with the draft V 0.7.1 (Allwinner D1, TH1520, SG2042) use upstream's code, also if their kernel reports V.
