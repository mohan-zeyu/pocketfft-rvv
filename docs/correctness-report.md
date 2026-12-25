# Correctness report

**Result.**

<!-- gen:result -->
126,576 checks, none failed: 90,800 with random arrays, single lines, other uses and allocations that fail, 15,256 against NumPy, 20,520 against FFTW. The largest relative rms error of a transform with the engine is 9.7e-16 for `double` and 3.4e-07 for `float`; against FFTW, the largest single error divided by the largest number of the reference is 1.1e-15 and 3.4e-07 (scalar code: 1.4e-15 and 3.8e-07). For the inputs that are hardest on sums, the largest rms error is 3.0 epsilon; with the scalar code it is 18.5.
<!-- /gen -->

The requirement of the competition is an error of at most 1e-5 against mainstream libraries. The errors here are nearly ten orders of magnitude below that for `double`, and nearly 30 times below it for `float`, whose epsilon is 1.2e-7.

Everything ran under QEMU 11.1.3 user mode. All tables are generated from `results/*.csv` by `docs/gen_tables.py`.

## 1. What is compared with what

| check | program | reference | what it covers |
|:---|:---|:---|:---|
| arrays | `scripts/check_arrays.py`, `tests/nd_check.cpp` | upstream's scalar code in double precision, compiled separately | all public transforms on random arrays: 1 to 4 axes in any order, contiguous, padded, negative, odd and zero strides, strides that are no multiple of the element (columns of packed records), misaligned, in place, 1 to 8 threads |
| lines | the same, `tests/long_check.cpp` | the same; `long double` for the tables of cosines and sines | complex and real transforms and DCT types 2 and 3 of single lines, 23 long lengths from 8,192 to 524,288 elements (5 to 8 per vector length); real transforms of `long double`, which have no vector code and must reach the scalar one |
| life cycle | the same, `tests/lifetime_check.cpp` | - | every single allocation fails once (with several threads, every one of 1 KiB and more, because upstream's thread pool does not survive a failure); plans are moved; transforms at the end of threads and of the program; files with and without the engine in one program |
| choice of the code | the same, `tests/v071_check.cpp` | - | a simulated processor with the draft V 0.7.1 whose kernel reports V |
| other uses | the same, `tests/uses_check.cpp` | - | the header after `<complex.h>`, whose macro `I` breaks careless code; twice in one file under two names; with a program's own functors for `detail::general_nd`; the plan classes alone, as NumPy uses them, for all lengths up to 70; one line alone and the same line in rows and in columns (section 7); in one program with files compiled with five sets of other options, one of them with threads and plans of the program's own. Compiled with the strictest warnings as errors |
| rounding errors | `scripts/check_accuracy.py`, `tests/accuracy_check.cpp` | upstream's scalar code in `long double` (128 bits on RISC-V) | complex and real transforms and DCT types 2 and 3 of many lengths up to 1,000, with random numbers, a constant, similar numbers and an impulse; constant lines (without DCT type 3) of eight more lengths up to 6,010 |
| NumPy | `scripts/check_numpy.py` | NumPy on the host | 86 lengths that reach every kernel, `c2c`, `r2c`, `c2r`, both types |
| rows | `scripts/check_batch.py` | NumPy on the host | arrays of rows, the call of `numpy.fft.fft(x)` for two axes |
| FFTW | `scripts/check_fftw.py`, `tests/fft_check.cpp` | FFTW 3.3.10 (Ubuntu's package for riscv64) | lines up to 2^20 points, rows, strides, in place |
| NumPy's own tests | `scripts/numpy_distro/run_all.sh` | theirs | the 156 tests of `numpy.fft` on Ubuntu's NumPy with this header (`docs/numpy-distro.md`, section 4) |
| SciPy's own tests | `scripts/scipy_distro.sh` | theirs, results of FFTW among them | the tests of `scipy.fft`, `scipy.fftpack` and the spectral part of `scipy.signal` on Ubuntu's SciPy with this header (section 7 there): two fail, and why |
| PyTorch's own tests | `scripts/torch_distro.sh` | theirs, results of NumPy among them | the tests of `torch.fft`, `torch.stft` and `torch.istft` and those of all operators, for these functions, on Ubuntu's PyTorch with the extension in `pytorch/` (section 8 there) |
| the extension by itself | `pytorch/check.py` | PyTorch's own kernels | one and more threads, several threads of a program at once, `fork()`, memory, errors |
| other architectures | `scripts/check_other_isa.sh` | upstream's header; NumPy | x86-64, x86-64-v3, AArch64, and RISC-V without the engine: the preprocessed header is upstream's text apart from white space, for six sets of options |

The CPU configurations are vector lengths of 128, 256, 512 and 1024 bits; a CPU without V, on which the same binary has to run the scalar code; a CPU that fills all elements it may overwrite (behind the vector length or masked
off) with ones; and one whose `vsetvl` returns half of the remaining length where the specification lets it. "Guard pages": every heap block lies between two inaccessible pages, so that a single byte read or written outside is a crash.

## 2. Arrays, lines and life cycle

<!-- gen:check-arrays -->
| check | build | CPU | cases | failed | largest error, `double` | `float` |
|:---|:---|:---|---:|---:|---:|---:|
| arrays | clang, V for the whole program | VLEN 128 | 1,168 | 0 | 7.6e-16 | 2.1e-07 |
| arrays | clang, V for the whole program | VLEN 256 | 1,168 | 0 | 6.8e-16 | 2.2e-07 |
| arrays | clang, V for the whole program | VLEN 512 | 1,168 | 0 | 6.8e-16 | 2.3e-07 |
| arrays | clang, V for the whole program | VLEN 1024 | 1,168 | 0 | 6.9e-16 | 2.3e-07 |
| other uses | clang, V for the whole program | VLEN 128 | 3,374 | 0 |  |  |
| other uses | clang, V for the whole program | VLEN 256 | 3,374 | 0 |  |  |
| other uses | clang, V for the whole program | VLEN 1024 | 3,374 | 0 |  |  |
| lines | clang, V for the whole program | VLEN 128 | 156 | 0 | 4.7e-16 | 1.9e-07 |
| lines | clang, V for the whole program | VLEN 256 | 176 | 0 | 4.7e-16 | 1.7e-07 |
| lines | clang, V for the whole program | VLEN 512 | 116 | 0 | 4.7e-16 | 1.6e-07 |
| lines | clang, V for the whole program | VLEN 1024 | 136 | 0 | 9.7e-16 | 2.5e-07 |
| arrays | clang, V for the whole program | VLEN 256, all ones | 1,168 | 0 | 6.5e-16 | 2.1e-07 |
| arrays | clang, V for the whole program | VLEN 256, vl = AVL/2 | 1,168 | 0 | 6.6e-16 | 2.4e-07 |
| lines | clang, V for the whole program | VLEN 128, all ones | 156 | 0 | 4.7e-16 | 1.9e-07 |
| lines | clang, V for the whole program | VLEN 1024, vl = AVL/2 | 136 | 0 | 9.7e-16 | 2.5e-07 |
| arrays | GCC, run-time dispatch | VLEN 128 | 1,168 | 0 | 6.6e-16 | 2.4e-07 |
| arrays | GCC, run-time dispatch | VLEN 256 | 1,168 | 0 | 7.5e-16 | 2.2e-07 |
| arrays | GCC, run-time dispatch | VLEN 512 | 1,168 | 0 | 6.9e-16 | 2.2e-07 |
| arrays | GCC, run-time dispatch | VLEN 1024 | 1,168 | 0 | 6.8e-16 | 2.1e-07 |
| arrays | GCC, run-time dispatch | no V | 418 | 0 | 0.0e+00 | 1.6e-07 |
| other uses | GCC, run-time dispatch | VLEN 128 | 3,374 | 0 |  |  |
| other uses | GCC, run-time dispatch | VLEN 256 | 3,374 | 0 |  |  |
| other uses | GCC, run-time dispatch | VLEN 1024 | 3,374 | 0 |  |  |
| other uses | GCC, run-time dispatch | no V | 3,374 | 0 |  |  |
| lines | GCC, run-time dispatch | VLEN 128 | 156 | 0 | 4.7e-16 | 1.9e-07 |
| lines | GCC, run-time dispatch | VLEN 256 | 176 | 0 | 4.5e-16 | 1.7e-07 |
| lines | GCC, run-time dispatch | VLEN 512 | 116 | 0 | 4.4e-16 | 1.6e-07 |
| lines | GCC, run-time dispatch | VLEN 1024 | 136 | 0 | 9.6e-16 | 2.5e-07 |
| arrays | GCC, run-time dispatch | VLEN 256, all ones | 1,168 | 0 | 7.0e-16 | 2.2e-07 |
| arrays | GCC, run-time dispatch | VLEN 256, vl = AVL/2 | 1,168 | 0 | 6.8e-16 | 2.2e-07 |
| lines | GCC, run-time dispatch | VLEN 128, all ones | 156 | 0 | 4.7e-16 | 1.9e-07 |
| lines | GCC, run-time dispatch | VLEN 1024, vl = AVL/2 | 136 | 0 | 9.6e-16 | 2.5e-07 |
| arrays | clang, run-time dispatch | VLEN 128 | 1,168 | 0 | 7.2e-16 | 2.1e-07 |
| arrays | clang, run-time dispatch | VLEN 256 | 1,168 | 0 | 6.9e-16 | 2.4e-07 |
| arrays | clang, run-time dispatch | VLEN 512 | 1,168 | 0 | 6.4e-16 | 2.3e-07 |
| arrays | clang, run-time dispatch | VLEN 1024 | 1,168 | 0 | 6.6e-16 | 2.1e-07 |
| arrays | clang, run-time dispatch | no V | 418 | 0 | 0.0e+00 | 2.2e-07 |
| other uses | clang, run-time dispatch | VLEN 128 | 3,374 | 0 |  |  |
| other uses | clang, run-time dispatch | VLEN 256 | 3,374 | 0 |  |  |
| other uses | clang, run-time dispatch | VLEN 1024 | 3,374 | 0 |  |  |
| other uses | clang, run-time dispatch | no V | 3,374 | 0 |  |  |
| arrays | GCC, V for the whole program | VLEN 128 | 1,168 | 0 | 7.0e-16 | 2.4e-07 |
| arrays | GCC, V for the whole program | VLEN 256 | 1,168 | 0 | 6.7e-16 | 2.2e-07 |
| arrays | GCC, V for the whole program | VLEN 512 | 1,168 | 0 | 6.3e-16 | 2.3e-07 |
| arrays | GCC, V for the whole program | VLEN 1024 | 1,168 | 0 | 7.2e-16 | 2.2e-07 |
| other uses | GCC, V for the whole program | VLEN 128 | 3,374 | 0 |  |  |
| other uses | GCC, V for the whole program | VLEN 256 | 3,374 | 0 |  |  |
| other uses | GCC, V for the whole program | VLEN 1024 | 3,374 | 0 |  |  |
| arrays | clang, run-time dispatch | VLEN 256, guard page after each block | 1,168 | 0 | 6.9e-16 | 1.9e-07 |
| arrays | clang, run-time dispatch | VLEN 256, guard page before each block | 1,168 | 0 | 7.6e-16 | 2.4e-07 |
| lines | clang, run-time dispatch | VLEN 256, guard page after each block | 176 | 0 | 4.7e-16 | 1.7e-07 |
| lines | clang, run-time dispatch | VLEN 256, guard page before each block | 176 | 0 | 4.7e-16 | 1.7e-07 |
| life cycle | clang, run-time dispatch | VLEN 128, guard page after each block | 692 | 0 |  |  |
| life cycle | clang, run-time dispatch | VLEN 256, guard page after each block | 700 | 0 |  |  |
| life cycle | clang, run-time dispatch | VLEN 1024, guard page after each block | 740 | 0 |  |  |
| life cycle | clang, run-time dispatch | no V, guard page after each block | 4,008 | 0 |  |  |
| arrays | GCC, run-time dispatch | VLEN 128, guard page after each block | 1,168 | 0 | 6.1e-16 | 2.0e-07 |
| arrays | GCC, run-time dispatch | VLEN 128, guard page before each block | 1,168 | 0 | 5.8e-16 | 2.0e-07 |
| lines | GCC, run-time dispatch | VLEN 128, guard page after each block | 156 | 0 | 4.7e-16 | 1.9e-07 |
| lines | GCC, run-time dispatch | VLEN 128, guard page before each block | 156 | 0 | 4.7e-16 | 1.9e-07 |
| life cycle | GCC, run-time dispatch | VLEN 128, guard page after each block | 692 | 0 |  |  |
| life cycle | GCC, run-time dispatch | VLEN 256, guard page after each block | 700 | 0 |  |  |
| life cycle | GCC, run-time dispatch | VLEN 1024, guard page after each block | 738 | 0 |  |  |
| life cycle | GCC, run-time dispatch | no V, guard page after each block | 4,008 | 0 |  |  |
| draft V 0.7.1 | GCC, run-time dispatch | no V | 1 | 0 |  |  |
| draft V 0.7.1 | clang, run-time dispatch | no V | 1 | 0 |  |  |
| **all** |  |  | 90,800 | 0 | 9.7e-16 | 2.5e-07 |

Source: `results/check_arrays.csv`.
<!-- /gen -->

Errors are relative rms errors of a whole array or line. "Life cycle": a case is one failing allocation or one scenario.

**Aligned accesses.** A CPU may refuse vector elements at addresses that are no multiple of their size; an emulator does not. `nd_check` places arrays at odd addresses, with odd strides and with strides that are no multiple of the element's size, too, and looks at the address and the stride of every vector load and store of
the engine (`tests/aligned_access.h`). One misaligned access is a failure. So that the check cannot fail unnoticed, the program first makes one on purpose and tests that it is counted.

## 3. Rounding errors

The largest rms error of a line, divided by the rms of the result, in units of epsilon (2.2e-16 or 1.2e-7), and where it happens:

<!-- gen:accuracy -->
| input | `double`, engine | `double`, scalar code | `float`, engine | `float`, scalar code |
|:---|---:|---:|---:|---:|
| constant | 3.0 (`c2r`, 1203) | 18.0 (`c2r`, 3987) | 2.9 (`c2r`, 5401) | 18.5 (`r2c`, 3987) |
| impulse | 2.2 (`dct 3`, 446) | 2.6 (`c2c forward`, 326) | 2.1 (`c2r`, 398) | 2.1 (`c2c backward`, 346) |
| random | 2.0 (`c2c backward`, 514) | 2.2 (`c2c forward`, 454) | 2.0 (`r2c`, 241) | 1.9 (`c2c backward`, 149) |
| similar | 2.5 (`c2r`, 239) | 2.8 (`dct 3`, 167) | 2.0 (`c2c backward`, 257) | 3.1 (`c2r`, 227) |

Source: `results/check_rounding.csv`.
<!-- /gen -->

A constant is the hard case for lengths with a large prime factor: X[0] is a sum of n equal numbers, and everything else is zero but for rounding. The engine first adds up parts of the line, at most 16 pairs each, and then the parts; upstream adds one number after the other.

## 4. NumPy

<!-- gen:check-numpy -->
| build | CPU | cases | failed | largest error, `double` | `float` |
|:---|:---|---:|---:|---:|---:|
| GCC, run-time dispatch | VLEN 128 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, run-time dispatch | VLEN 256 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, run-time dispatch | VLEN 512 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, run-time dispatch | VLEN 1024 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, run-time dispatch | no V | 688 | 0 | 2.8e-16 | 1.5e-07 |
| clang, run-time dispatch | VLEN 128 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| clang, run-time dispatch | VLEN 256 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| clang, run-time dispatch | VLEN 512 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| clang, run-time dispatch | VLEN 1024 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| clang, run-time dispatch | no V | 688 | 0 | 2.9e-16 | 1.3e-07 |
| clang, run-time dispatch | VLEN 256, `POCKETFFT_DISABLE_RVV` | 688 | 0 | 2.9e-16 | 1.3e-07 |
| GCC, V for the whole program | VLEN 256 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| clang, V for the whole program | VLEN 256 | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, without the engine | no V | 688 | 0 | 2.8e-16 | 1.5e-07 |
| clang, run-time dispatch | VLEN 128, guard page after each block | 688 | 0 | 4.7e-16 | 1.4e-07 |
| clang, run-time dispatch | VLEN 128, guard page before each block | 688 | 0 | 4.7e-16 | 1.4e-07 |
| clang, run-time dispatch | VLEN 512, guard page after each block | 688 | 0 | 4.7e-16 | 1.4e-07 |
| clang, run-time dispatch | VLEN 512, guard page before each block | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, run-time dispatch | VLEN 256, guard page after each block | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, run-time dispatch | VLEN 256, guard page before each block | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, run-time dispatch | VLEN 1024, guard page after each block | 688 | 0 | 4.7e-16 | 1.4e-07 |
| GCC, run-time dispatch | VLEN 1024, guard page before each block | 688 | 0 | 4.7e-16 | 1.4e-07 |
| **all** |  | 15,136 | 0 | 4.7e-16 | 1.5e-07 |

Source: `results/check_numpy.csv`.
<!-- /gen -->

Error, here and in sections 5 and 6: the largest absolute error divided by the largest number of the reference. Within one build the outputs are bit-identical for all four vector lengths in 684 of 688 cases: which elements share a vector does not change what is
calculated. The other four (`float`, 34 complex or 68 real points) differ at 1024 bits only, because the choice between passes and Bluestein's algorithm depends on the vector length (`docs/design.md`, section 7).

## 5. Rows

<!-- gen:check-batch -->
| build | CPU | cases | failed | largest error, `double` | `float` |
|:---|:---|---:|---:|---:|---:|
| GCC, without the engine | no V | 12 | 0 | 8.3e-17 |  |
| GCC, run-time dispatch | VLEN 128 | 12 | 0 | 2.9e-16 |  |
| GCC, run-time dispatch | VLEN 256 | 12 | 0 | 2.9e-16 |  |
| GCC, run-time dispatch | VLEN 512 | 12 | 0 | 2.9e-16 |  |
| GCC, V for the whole program | VLEN 256 | 12 | 0 | 2.9e-16 |  |
| clang, without the engine | no V | 12 | 0 | 8.3e-17 |  |
| clang, run-time dispatch | VLEN 128 | 12 | 0 | 2.9e-16 |  |
| clang, run-time dispatch | VLEN 256 | 12 | 0 | 2.9e-16 |  |
| clang, run-time dispatch | VLEN 512 | 12 | 0 | 2.9e-16 |  |
| clang, V for the whole program | VLEN 256 | 12 | 0 | 2.9e-16 |  |
| **all** |  | 120 | 0 | 2.9e-16 |  |

Source: `results/check_rows.csv`.
<!-- /gen -->

## 6. FFTW

<!-- gen:check-fftw -->
| build | CPU | cases | longest line | failed | largest error, `double` | `float` |
|:---|:---|---:|---:|---:|---:|---:|
| GCC, without the engine | no V | 1,080 | 1,048,576 | 0 | 1.4e-15 | 3.2e-07 |
| clang, V for the whole program | VLEN 128 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| clang, V for the whole program | VLEN 256 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| clang, V for the whole program | VLEN 512 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| clang, V for the whole program | VLEN 1024 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| GCC, V for the whole program | VLEN 128 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| GCC, V for the whole program | VLEN 256 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| GCC, V for the whole program | VLEN 512 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| GCC, V for the whole program | VLEN 1024 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| clang, run-time dispatch | VLEN 128 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| clang, run-time dispatch | VLEN 256 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| clang, run-time dispatch | VLEN 512 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| clang, run-time dispatch | VLEN 1024 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| clang, run-time dispatch | no V | 1,080 | 1,048,576 | 0 | 1.3e-15 | 3.8e-07 |
| GCC, run-time dispatch | VLEN 128 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| GCC, run-time dispatch | VLEN 256 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| GCC, run-time dispatch | VLEN 512 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| GCC, run-time dispatch | VLEN 1024 | 1,080 | 1,048,576 | 0 | 1.1e-15 | 3.4e-07 |
| GCC, run-time dispatch | no V | 1,080 | 1,048,576 | 0 | 1.4e-15 | 3.2e-07 |

Source: `results/check_fftw.csv`.
<!-- /gen -->

## 7. Properties that results have beyond accuracy

* **The number of threads does not change them**, to the last bit, as long as there are at least as many vectors of lines as threads (`docs/design.md`, section 5). `nd_check` tests it.
* **A line does not influence another one.** `nd_check` puts NaN into one line and tests that the results of the others stay the same bit by bit.
* **X[0], the sum of a line, does not depend on the layout**: it has the same bits whether the line is transformed alone, in rows or in columns. This holds for complex transforms, `r2c`, the Hartley transform, `r2r_fftpack` of real numbers and the cosine transforms of types 1 and 2, for all lengths without a prime factor above 11 and all prime lengths, below 8,192 points (`float`: 16,384). For type 1 of n numbers, the length that
  counts is 2(n-1). A sum that is zero may have the other sign. `uses_check` tests complex transforms and `r2c` up to 200 points. NumPy's test suite relies on this property (section 9). Other lengths may use another algorithm for one line than for many.
* **The other last bits differ** from those of upstream's scalar code, because the order of the operations differs, and in part between single lines and lines in lock step. Programs that compare hashes of spectra will notice.

## 8. Do the checks see mistakes?

109 changed versions of the header, each with one wrong line: a wrong sign or constant, two legs exchanged, a scratch array that is too short, a limit that is off by one, a missing case. The checks ran on each until one failed:

<!-- gen:mistakes -->
| found by | changed versions |
|:---|---:|
| arrays | 77 |
| lines | 10 |
| other uses | 9 |
| arrays with guard pages | 3 |
| rounding errors | 3 |
| life cycle | 1 |
| draft V 0.7.1 | 1 |
| nothing: the change has no effect that a caller could see | 5 |
| **all** | 109 |

Source: `results/mistakes.csv` with the changed lines.
<!-- /gen -->

Five of them got through at first. In three the engine no longer noticed that the elements of a line are not aligned to their size although the first one is, as in a column of packed records: the array check had no such strides. In two, a long line became a matrix
with a single radix on one side, which happens only if the length has a large prime factor: the line check had no such length. Both checks have them since and find all five; the header itself had treated these cases correctly.

## 9. Errors found on the way

| defect | state |
|:---|:---|
| Round 2: `r2c` and `c2r` of `long double` returned garbage in builds with the engine | fixed; tested by `long_check` |
| First version of this round: X[0] of a length with a large prime factor was one long sum, with up to 20 epsilon of error for thousands of similar numbers (upstream's scalar code has such sums, too) | fixed: sums of parts of 16 pairs; tested by `accuracy_check` |
| First version of this round: the imaginary parts of X[0] and X[n/2] of real transforms in lock step could be -0, where upstream's code says +0 | fixed; tested by `nd_check` |
| All versions before: a processor with the draft V 0.7.1 whose kernel reports V got code for V 1.0 | it gets the scalar code; tested by `v071_check` with a simulated processor |
| First version of this round, speed only: in builds with run-time dispatch GCC called small helper functions in the vector loops, up to 1.9 times slower | they are part of the loops now; watched by `scripts/check_inlining.py` |
| Upstream's code with the engine: `r2r_fftpack` works in place if the elements of a line are adjacent, even if they are not aligned. NumPy arrays can be like that, and vector loads need aligned elements | fixed: such lines are copied; tested by `nd_check` |
| First version of this round: in a program with files compiled with and without `POCKETFFT_NO_MULTITHREADING`, transforms with several threads were wrong, because the linker kept one copy of a function for both (upstream's header has the same flaw where the compiler does not inline that function, as GCC with `-Os`); with and without `POCKETFFT_USE_POSIX_MEMALIGN`, the program crashed. `POCKETFFT_PTHREADS` and `POCKETFFT_NO_EXCEPTIONS` change shared functions, too | all four options are part of the namespace's name; tested by `uses_check` |
| First version of this round: the functors of a program that calls `detail::general_nd` with its own were ignored | fixed; tested by `uses_check` |
| First version of this round, speed only: GCC spilled up to 30 registers in the butterfly of radix 11 | fixed (`docs/design.md`, section 11) |
| This round until its last version: X[0] of a prime length, and of real transforms of even length and of length 11, could differ in the last bit between a line alone and the same line among others. All errors were small, and none of the checks above noticed. But one of NumPy's own tests (`test_fft_with_order`) compares two orders of an array and allows less than one unit in the last place of the sums that cancel in it; it failed | fixed: both ways add the numbers up in the same order and multiply the sum by the factor once; tested by `uses_check` |

## 10. Reproduce

```sh
python3 scripts/check_arrays.py
```

```sh
python3 scripts/check_accuracy.py
```

```sh
python3 scripts/check_numpy.py
```

```sh
python3 scripts/check_batch.py
```

```sh
scripts/fetch_fftw.sh && python3 scripts/check_fftw.py
```

```sh
scripts/check_other_isa.sh
```

The CI (`.github/workflows/ci.yml`) runs the quick forms of the first three, the fourth and the last one on every push, with packages of Ubuntu 24.04 only.
