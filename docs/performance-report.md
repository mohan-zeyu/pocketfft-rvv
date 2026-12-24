# Performance report

**Bottom line.** The calls that programs make need fewer cycles than in the second round and than with upstream's scalar code, on all four cores:

<!-- gen:bottom -->
|  | calls | times fewer cycles than the second round | than scalar code |
|:---|---:|---:|---:|
| `numpy.fft`, one line | 29 | 1.7 to 2.3 | 1.5 to 2.1 |
| `numpy.fft`, arrays | 26 | 1.8 to 2.7 | 1.5 to 2.2 |
| `torch.fft` | 18 | 2.6 to 4.2 | 2.8 to 4.8 |
| `scipy.fft`, `scipy.fftpack` | 16 | 2.1 to 3.1 | 1.9 to 3.0 |

Source: `results/cycles.csv`; geometric means, lowest and highest of four cores.

The calls of `numpy.fft` are also why this round was necessary. The second round executed 1.52 to 1.72 times fewer instructions for them than the scalar code, and needed 1.15 to 1.48 times as many cycles. It had been measured by instructions only.
<!-- /gen -->

What does not gain is mostly lines of less than 16 points, and odd lengths on cores with 128-bit vectors (section 11).

These are estimates. No RISC-V board was available. `docs/hardware-run-guide.md` has the procedure for one; section 1 says what the numbers contain and what not.

All tables are generated from `results/*.csv` by `docs/gen_tables.py`. The reports of the first two rounds are in `docs/rounds-1-2/`.

## 1. How it was measured

**Calls, not kernels.** `bench/calls.cpp` makes the calls of the frameworks: NumPy's way of choosing between one call per line and one for all, in place for one line; PyTorch's single
call with all axes; SciPy's with a cache of 16 plans. If a program makes a plan for every call, the plan is part of the measurement.

**Estimated cycles** (sections 2 to 7; `bench/cycles.py`). `plugins/rvvcost.c`, a QEMU plugin, charges every executed vector instruction the reciprocal throughput
that was measured for its mnemonic, element width, register group and vector length on the core (rvv-bench; `plugins/costs/`), and simulates L1, L2 and the address translation cache.

| core | order | VLEN | L1 data | L2 | assumed scalar costs: integer, memory, floating point, branch |
|:---|:---|---:|:---|:---|:---|
| SpacemiT X60 (K1) | in order | 256 | 32 KiB, 4 ways | 512 KiB | 0.5, 1, 1, 1 |
| T-Head C920v2 (SG2044) | out of order | 128 | 64 KiB, 2 ways | 2 MiB | 0.33, 0.5, 0.5, 1 |
| SpacemiT X100 (K3) | out of order | 256 | 64 KiB, 4 ways | 4 MiB | 0.25, 0.5, 0.5, 1 |
| SiFive P870 | out of order | 128 | 64 KiB, 8 ways (assumed) | 2 MiB (assumed) | 0.17, 0.33, 0.5, 0.5 |

The number used is the sum of all costs: no latencies, no overlap, no time for cache misses. It is a good guide to which of two vector programs is better, less so for the comparison with scalar code, whose costs are
assumptions. Real chips have shown the gain of one of the changes, separate arrays instead of segment accesses, to be smaller than the model says on the X60 and X100 (`docs/design.md`, section 12).

**Timing simulation** (section 8; `bench/gem5/`). For what depends on memory, gem5 runs the same programs on an in-order and an out-of-order core with DRAM.

**Instructions** (section 9; `scripts/count_lengths.py`), the measure of the first two rounds.

**Versions compared.** "Scalar": upstream's code without V. "Round 2": commit `6b12aae`. "Now": this version. clang 19 with V for the whole program unless stated otherwise; `-O3`.

## 2. Summary

How many times faster than the second round (first four columns) and than scalar code (last four):

<!-- gen:summary -->
| calls | number | X60 | C920v2 | X100 | P870 | X60 | C920v2 | X100 | P870 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NumPy, one line, factors up to 11 | 14 | 1.61 (0.84-2.26) | 1.39 (0.83-1.83) | 1.56 (0.83-2.41) | 1.37 (0.82-1.97) | 1.79 (0.82-2.44) | 1.29 (0.82-1.68) | 1.41 (0.80-1.68) | 1.38 (0.81-1.86) |
| NumPy, one line, larger prime factors | 15 | 3.12 (1.19-15.23) | 2.02 (0.93-4.34) | 3.18 (1.21-14.94) | 2.34 (1.15-12.41) | 2.36 (1.44-4.13) | 1.73 (1.35-2.66) | 1.87 (1.21-3.15) | 1.72 (1.34-2.51) |
| NumPy, rows | 22 | 2.79 (1.07-18.92) | 1.79 (0.94-6.12) | 2.87 (1.06-20.32) | 2.03 (0.96-15.36) | 2.08 (1.00-4.87) | 1.50 (0.88-3.97) | 1.68 (0.94-4.07) | 1.60 (0.94-4.01) |
| NumPy, other axes | 4 | 2.06 (1.47-2.64) | 1.68 (1.35-1.95) | 1.96 (1.42-2.35) | 1.56 (1.36-1.66) | 2.72 (1.61-3.62) | 1.52 (1.16-1.81) | 1.86 (1.23-2.41) | 1.60 (1.44-1.71) |
| PyTorch | 18 | 4.15 (1.18-31.40) | 2.60 (0.94-11.42) | 3.87 (1.07-30.97) | 3.42 (0.89-10.77) | 4.82 (1.34-15.15) | 2.78 (0.90-8.90) | 3.34 (1.00-11.14) | 2.93 (0.92-7.80) |
| SciPy | 16 | 3.09 (1.18-8.43) | 2.12 (1.11-4.72) | 3.13 (1.27-9.05) | 2.23 (1.14-5.04) | 3.05 (1.72-6.36) | 1.96 (1.08-4.42) | 2.37 (1.29-5.31) | 1.90 (1.19-3.45) |
| kernel, plan made before | 52 | 1.76 (1.19-5.89) | 1.45 (1.05-3.01) | 1.80 (1.12-6.76) | 1.79 (1.01-4.39) | 2.61 (0.91-5.06) | 1.53 (0.81-2.44) | 1.81 (0.69-3.12) | 1.65 (0.89-2.82) |

Source: `results/cycles.csv`; geometric mean (smallest-largest).
<!-- /gen -->

"Scalar" transforms one line after the other. Only if the whole program is compiled with V does upstream's header transform several lines at once, 4 of `double` or 8 of `float`; section 7 compares with that, too.

## 3. NumPy

<!-- gen:numpy-calls -->
| call | type | array | X60 | C920v2 | X100 | P870 | X60 | C920v2 | X100 | P870 |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fft` | double | one line of 8 | 1.84 | 1.83 | 1.81 | 1.97 | 1.68 | 1.68 | 1.59 | 1.86 |
| `fft` | double | one line of 16 | 2.26 | 1.57 | 2.41 | 1.72 | 1.57 | 1.45 | 1.43 | 1.57 |
| `fft` | double | one line of 64 | 1.74 | 1.52 | 1.64 | 1.58 | 1.82 | 1.35 | 1.47 | 1.57 |
| `fft` | double | one line of 256 | 1.83 | 1.52 | 1.71 | 1.47 | 2.11 | 1.33 | 1.53 | 1.51 |
| `fft` | double | one line of 1,024 | 1.70 | 1.50 | 1.64 | 1.60 | 2.30 | 1.34 | 1.58 | 1.54 |
| `fft` | double | one line of 4,096 | 1.70 | 1.52 | 1.67 | 1.34 | 2.44 | 1.39 | 1.65 | 1.54 |
| `fft` | double | one line of 65,536 | 1.55 | 1.39 | 1.61 | 1.34 | 2.35 | 1.29 | 1.63 | 1.40 |
| `fft` | double | 1,000 x 8 | 3.81 | 2.35 | 3.64 | 2.23 | 2.90 | 1.81 | 2.35 | 1.95 |
| `fft` | double | 1,000 x 16 | 6.39 | 1.59 | 7.20 | 2.01 | 2.04 | 1.32 | 1.61 | 1.54 |
| `fft` | double | 4 x 16 | 3.05 | 1.42 | 3.46 | 1.69 | 1.48 | 1.26 | 1.30 | 1.44 |
| `fft` | double | 16 x 16 | 3.99 | 1.30 | 4.71 | 1.60 | 1.48 | 1.11 | 1.26 | 1.28 |
| `fft` | double | 64 x 1,024 | 1.81 | 1.54 | 1.76 | 1.64 | 2.72 | 1.40 | 1.77 | 1.59 |
| `fft` | double | 64 x 1,000 | 1.66 | 1.43 | 1.64 | 1.18 | 2.62 | 1.36 | 1.71 | 1.31 |
| `fft` | double | 1,024 x 64, columns | 2.15 | 1.75 | 2.10 | 1.66 | 3.07 | 1.58 | 2.02 | 1.64 |
| `fft` | double | 1,024 x 256, columns | 2.15 | 1.75 | 2.10 | 1.66 | 3.07 | 1.58 | 2.02 | 1.64 |
| `fft` | double | 100 x 64 x 3, axis 1 | 1.47 | 1.35 | 1.42 | 1.36 | 1.61 | 1.16 | 1.23 | 1.44 |
| `fft` | double | one line of 1 | 0.84 | 0.83 | 0.83 | 0.82 | 0.82 | 0.82 | 0.80 | 0.81 |
| `fft` | double | one line of 13 | 3.88 | 2.15 | 3.95 | 3.80 | 1.64 | 1.53 | 1.39 | 1.55 |
| `fft` | double | one line of 17 | 4.92 | 2.41 | 5.00 | 4.67 | 1.80 | 1.63 | 1.51 | 1.60 |
| `fft` | double | one line of 61 | 15.23 | 4.33 | 14.94 | 12.41 | 3.60 | 2.53 | 2.89 | 2.43 |
| `fft` | double | one line of 127 | 2.74 | 2.33 | 2.71 | 2.00 | 3.35 | 2.04 | 2.54 | 2.08 |
| `fft` | double | one line of 251 | 1.79 | 1.49 | 1.71 | 1.58 | 2.41 | 1.35 | 1.68 | 1.58 |
| `fft` | double | 4 x 8 | 1.61 | 1.52 | 1.51 | 1.65 | 1.38 | 1.32 | 1.19 | 1.52 |
| `fft` | double | 4 x 12 | 2.09 | 1.42 | 2.21 | 1.56 | 1.37 | 1.20 | 1.20 | 1.35 |
| `fft` | double | 8 x 4 | 1.39 | 1.18 | 1.53 | 1.16 | 1.06 | 1.00 | 1.04 | 1.06 |
| `fft` | double | 8 x 8 | 1.41 | 1.22 | 1.48 | 1.22 | 1.16 | 1.02 | 1.10 | 1.10 |
| `fft` | double | 8 x 15 | 1.28 | 1.05 | 1.32 | 1.02 | 1.13 | 0.89 | 0.97 | 0.95 |
| `fft` | double | 8 x 17 | 8.99 | 3.83 | 9.66 | 9.54 | 2.13 | 2.09 | 1.77 | 2.03 |
| `fft` | double | 100 x 1 | 1.07 | 0.94 | 1.06 | 0.96 | 1.01 | 0.88 | 0.95 | 0.94 |
| `fft` | double | 100 x 17 | 18.92 | 6.12 | 20.32 | 15.36 | 4.07 | 3.16 | 3.34 | 2.94 |
| `rfft` | double | one line of 26 | 1.68 | 1.41 | 1.65 | 1.37 | 1.44 | 1.35 | 1.21 | 1.34 |
| `rfft` | double | one line of 29 | 3.16 | 2.18 | 3.37 | 2.01 | 1.97 | 1.65 | 1.63 | 1.62 |
| `rfft` | double | one line of 34 | 1.95 | 1.53 | 1.94 | 1.45 | 1.68 | 1.48 | 1.40 | 1.44 |
| `rfft` | double | one line of 37 | 3.74 | 2.40 | 4.03 | 2.22 | 2.22 | 1.74 | 1.81 | 1.72 |
| `rfft` | double | one line of 61 | 5.53 | 3.12 | 6.11 | 2.89 | 2.95 | 2.08 | 2.40 | 2.04 |
| `rfft` | double | one line of 151 | 8.46 | 4.34 | 9.21 | 3.94 | 4.13 | 2.66 | 3.15 | 2.51 |
| `rfft` | double | one line of 961 | 1.19 | 0.99 | 1.21 | 1.15 | 2.69 | 1.42 | 1.97 | 1.34 |
| `rfft` | double | 8 x 12 | 1.60 | 1.17 | 1.72 | 1.34 | 1.00 | 0.94 | 0.94 | 0.98 |
| `rfft` | double | 100 x 2 | 5.34 | 4.58 | 5.65 | 4.44 | 4.07 | 3.97 | 4.07 | 4.01 |
| `rfft` | float | one line of 1,763 | 1.35 | 0.93 | 1.32 | 1.38 | 3.98 | 2.04 | 2.75 | 2.05 |
| `irfft` | double | one line of 26 | 1.69 | 1.42 | 1.65 | 1.38 | 1.45 | 1.35 | 1.21 | 1.36 |
| `irfft` | double | one line of 37 | 3.78 | 2.40 | 3.98 | 2.22 | 2.24 | 1.77 | 1.83 | 1.75 |
| `ifft` | double | 64 x 1,024 | 1.97 | 1.71 | 1.94 | 1.90 | 2.95 | 1.52 | 1.91 | 1.64 |
| `fft` | float | 64 x 1,024 | 1.91 | 1.54 | 1.67 | 1.64 | 4.87 | 2.37 | 3.00 | 2.90 |
| `rfft` | double | one line of 16 | 1.71 | 1.51 | 1.76 | 1.58 | 1.34 | 1.35 | 1.27 | 1.41 |
| `rfft` | double | one line of 64 | 1.49 | 1.22 | 1.42 | 1.21 | 1.38 | 1.14 | 1.17 | 1.19 |
| `rfft` | double | one line of 1,024 | 1.67 | 1.43 | 1.57 | 1.34 | 2.21 | 1.37 | 1.63 | 1.41 |
| `rfft` | double | one line of 4,096 | 1.60 | 1.45 | 1.55 | 1.30 | 2.34 | 1.37 | 1.68 | 1.40 |
| `rfft` | double | 1,000 x 16 | 6.19 | 2.91 | 6.54 | 3.02 | 2.93 | 2.02 | 2.48 | 1.97 |
| `rfft` | double | 32 x 2,048 | 1.82 | 1.60 | 1.69 | 1.65 | 2.74 | 1.48 | 1.82 | 1.51 |
| `rfft` | double | 1,024 x 64, columns | 2.64 | 1.95 | 2.35 | 1.59 | 3.62 | 1.81 | 2.41 | 1.71 |
| `irfft` | double | one line of 1,024 | 1.68 | 1.43 | 1.58 | 1.39 | 2.38 | 1.40 | 1.67 | 1.53 |
| `irfft` | double | 1,000 x 16 | 6.52 | 3.06 | 6.95 | 3.00 | 3.22 | 2.12 | 2.62 | 2.11 |
| `irfft` | double | 32 x 2,048 | 1.91 | 1.62 | 1.87 | 1.72 | 3.03 | 1.55 | 2.03 | 1.69 |
| `rfft` | double | one line of 225 | 1.30 | 1.01 | 1.18 | 0.95 | 1.39 | 0.97 | 1.03 | 0.97 |

Source: `results/cycles.csv`.
<!-- /gen -->

One line at a time, NumPy makes a plan for every call. For lines of up to 64 points, that is 30 to 61 % of the call (`docs/integration.md`, section 3), and it is why the vectorized calculation of twiddle factors counts. For other axes than the last one the lines
are side by side in memory and are transformed in lock step without any transposition, 1.6 to 2.6 times faster than in the second round, which copied them out one by one. The array of 100 x 64 x 3 is the exception: NumPy hands its lines over three at a time, which is too few for lock step (1.35 to 1.47 times). The largest gains over the second round are those of short prime lengths
(17, 61, 151 points) and of many short rows. The two rows with `float` are NumPy's loops for single precision, which forward transforms reach only if `norm` is given (`docs/integration.md`, section 3).

## 4. PyTorch

<!-- gen:torch-calls -->
| call | type | array | X60 | C920v2 | X100 | P870 | X60 | C920v2 | X100 | P870 |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rfft`, `rfft2` | float | 64 x 1,024 | 2.03 | 1.80 | 1.94 | 4.58 | 4.89 | 2.58 | 3.14 | 2.80 |
| `rfft`, `rfft2` | float | 128 x 400 | 1.85 | 1.78 | 1.81 | 3.59 | 3.77 | 2.17 | 2.49 | 2.28 |
| `rfft`, `rfft2` | float | 4 x 14 x 14 x 384, axes 1, 2 | 29.64 | 11.03 | 29.44 | 10.46 | 15.15 | 8.65 | 11.14 | 7.80 |
| `rfft`, `rfft2` | float | 64 x 3 x 32 x 32, axes 2, 3 | 10.09 | 4.10 | 9.58 | 5.71 | 5.99 | 3.60 | 4.24 | 3.89 |
| `rfft`, `rfft2` | float | 4 x 32 x 64 x 64, axes 2, 3 | 6.27 | 3.10 | 5.73 | 4.68 | 6.03 | 3.23 | 4.10 | 3.48 |
| `irfft2` | float | 4 x 14 x 14 x 384, axes 1, 2 | 28.22 | 11.42 | 28.47 | 9.34 | 14.12 | 8.90 | 10.52 | 7.49 |
| `irfft2` | float | 4 x 32 x 64 x 64, axes 2, 3 | 6.24 | 3.05 | 5.73 | 4.75 | 6.39 | 3.38 | 4.30 | 3.69 |
| `istft` | float | 64 x 1,024 | 2.02 | 1.58 | 1.86 | 4.36 | 4.94 | 2.45 | 3.16 | 2.93 |
| `istft` | float | 256 x 400 | 2.01 | 1.64 | 1.86 | 3.48 | 4.03 | 2.13 | 2.61 | 2.45 |
| `fft`, `fft2` | float | 2 x 512 x 96, axis 1 | 4.55 | 2.94 | 3.48 | 2.42 | 7.95 | 3.80 | 4.97 | 4.05 |
| `fft`, `fft2` | float | 8 x 16 x 16 x 64, axes 1, 2 | 31.40 | 9.89 | 30.97 | 10.77 | 10.74 | 5.87 | 7.55 | 6.79 |
| `fft`, `fft2` | float | 64 x 1,155 | 1.45 | 1.30 | 1.38 | 1.19 | 5.21 | 2.73 | 3.20 | 2.57 |
| `fft`, `fft2` | float | 256 x 256, axes 0, 1 | 3.07 | 2.28 | 2.51 | 2.15 | 5.81 | 2.90 | 3.70 | 3.36 |
| `rfft`, `rfft2` | float | 64 x 8 x 8, axes 1, 2 | 13.21 | 6.65 | 13.70 | 7.77 | 6.41 | 4.74 | 5.41 | 5.04 |
| `rfft`, `rfft2` | float | 225 x 2, columns | 1.18 | 0.98 | 1.07 | 1.44 | 1.46 | 1.01 | 1.06 | 1.10 |
| `rfft`, `rfft2` | float | 1,000 x 2, columns | 1.49 | 1.35 | 1.34 | 2.19 | 2.49 | 1.52 | 1.72 | 1.67 |
| `rfft`, `rfft2` | double | 225 x 2, columns | 1.27 | 0.94 | 1.17 | 0.89 | 1.36 | 0.90 | 1.00 | 0.92 |
| `rfft`, `rfft2` | double | 100 x 3, columns | 1.43 | 1.01 | 1.37 | 0.91 | 1.34 | 0.95 | 1.06 | 0.93 |

Source: `results/cycles.csv`.
<!-- /gen -->

`float` has twice as many lanes as `double`. The images of 14 x 14 with 384 channels are a layer of a vision model with spectral mixing, 128 x 400 are 128 frames of a short-time transform.

## 5. SciPy

<!-- gen:scipy-calls -->
| call | type | array | X60 | C920v2 | X100 | P870 | X60 | C920v2 | X100 | P870 |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| DCT-II | float | 100 x 40 | 7.66 | 3.32 | 7.50 | 5.04 | 5.37 | 3.17 | 3.95 | 3.17 |
| DCT-II | double | 512 x 8 x 8, axes 1, 2 | 7.71 | 4.11 | 8.26 | 3.79 | 4.09 | 3.01 | 3.62 | 2.69 |
| DCT-II | double | 256 x 256, axes 0, 1 | 2.02 | 1.56 | 1.90 | 1.50 | 2.59 | 1.47 | 1.90 | 1.57 |
| DCT-III | double | 256 x 256, axes 0, 1 | 2.06 | 1.45 | 1.88 | 1.50 | 2.61 | 1.36 | 1.87 | 1.53 |
| DST-II | double | 64 x 256 | 1.87 | 1.52 | 1.79 | 1.65 | 2.60 | 1.52 | 1.90 | 1.67 |
| DCT-IV | double | 64 x 256 | 1.82 | 1.75 | 1.88 | 2.04 | 2.59 | 1.52 | 1.88 | 1.63 |
| DCT-I | double | 100 x 8 | 8.43 | 4.63 | 9.05 | 3.75 | 6.36 | 4.42 | 5.31 | 3.45 |
| DCT-I | double | 100 x 16 | 4.14 | 2.27 | 4.21 | 2.32 | 3.11 | 2.00 | 2.52 | 1.72 |
| DCT-IV | double | 100 x 8 | 7.54 | 4.72 | 7.37 | 4.11 | 5.40 | 3.86 | 4.55 | 3.25 |
| DCT-IV | double | 100 x 16 | 5.09 | 3.34 | 4.65 | 2.97 | 4.30 | 2.83 | 3.43 | 2.39 |
| DST-I | double | 127 x 127, axes 0, 1 | 1.65 | 1.33 | 1.64 | 1.14 | 2.21 | 1.27 | 1.63 | 1.21 |
| DCT-IV | float | 9 x 129 | 3.34 | 1.85 | 3.88 | 1.83 | 3.17 | 2.21 | 2.50 | 2.03 |
| `fftpack.rfft` | double | 64 x 256 | 1.18 | 1.15 | 1.27 | 1.22 | 1.72 | 1.10 | 1.29 | 1.19 |
| `fftpack.rfft` | float | 12 x 200 | 1.48 | 1.50 | 1.52 | 2.98 | 2.44 | 1.71 | 1.72 | 1.73 |
| DCT-II | double | 8 x 8, axes 0, 1 | 3.99 | 2.59 | 4.47 | 2.55 | 2.30 | 1.98 | 2.16 | 1.89 |
| DCT-II | double | 200 x 3, columns | 1.61 | 1.11 | 1.58 | 1.28 | 1.78 | 1.08 | 1.36 | 1.20 |

Source: `results/cycles.csv`.
<!-- /gen -->

SciPy keeps 16 plans, so plans do not count here. SciPy 1.18 changed to another FFT library; this is for the versions that distributions ship today.

## 6. The transform alone

One line in place with a plan that exists, the measure of the first two rounds:

<!-- gen:kernel -->
| call | type | array | X60 | C920v2 | X100 | P870 | X60 | C920v2 | X100 | P870 |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pocketfft_c` | double | 16 | 5.15 | 1.49 | 6.05 | 2.08 | 1.69 | 1.20 | 1.37 | 1.35 |
| `pocketfft_c` | double | 64 | 1.65 | 1.55 | 1.66 | 1.63 | 2.18 | 1.26 | 1.51 | 1.40 |
| `pocketfft_c` | double | 256 | 1.74 | 1.63 | 1.78 | 1.61 | 2.55 | 1.35 | 1.69 | 1.48 |
| `pocketfft_c` | double | 1,024 | 1.71 | 1.57 | 1.71 | 1.82 | 2.72 | 1.40 | 1.76 | 1.53 |
| `pocketfft_c` | double | 4,096 | 1.67 | 1.53 | 1.69 | 1.42 | 2.75 | 1.40 | 1.77 | 1.47 |
| `pocketfft_c` | double | 16,384 | 1.42 | 1.29 | 1.51 | 1.19 | 2.30 | 1.17 | 1.54 | 1.24 |
| `pocketfft_c` | double | 65,536 | 1.42 | 1.28 | 1.50 | 1.32 | 2.37 | 1.20 | 1.59 | 1.27 |
| `pocketfft_c` | float | 16 | 5.89 | 3.01 | 6.76 | 3.39 | 1.59 | 1.57 | 1.23 | 1.88 |
| `pocketfft_c` | float | 64 | 1.73 | 1.53 | 1.69 | 1.56 | 3.30 | 1.88 | 2.26 | 2.32 |
| `pocketfft_c` | float | 256 | 1.63 | 1.55 | 1.57 | 1.67 | 4.40 | 2.20 | 2.78 | 2.65 |
| `pocketfft_c` | float | 1,024 | 1.63 | 1.46 | 1.56 | 1.69 | 4.91 | 2.35 | 3.01 | 2.82 |
| `pocketfft_c` | float | 4,096 | 1.59 | 1.43 | 1.51 | 1.31 | 5.06 | 2.36 | 3.06 | 2.75 |
| `pocketfft_c` | float | 16,384 | 1.28 | 1.22 | 1.28 | 1.18 | 4.21 | 1.99 | 2.65 | 2.32 |
| `pocketfft_c` | float | 65,536 | 1.40 | 1.24 | 1.37 | 1.26 | 4.58 | 2.12 | 2.85 | 2.45 |
| `pocketfft_c` | double | 60 | 1.90 | 1.46 | 1.94 | 1.56 | 2.13 | 1.22 | 1.50 | 1.28 |
| `pocketfft_c` | double | 1,000 | 1.58 | 1.46 | 1.60 | 1.34 | 2.62 | 1.35 | 1.71 | 1.28 |
| `pocketfft_c` | double | 1,001 | 1.61 | 1.30 | 1.66 | 1.96 | 3.33 | 1.73 | 2.31 | 1.48 |
| `pocketfft_c` | double | 4,410 | 1.67 | 1.45 | 1.64 | 1.49 | 2.74 | 1.39 | 1.75 | 1.29 |
| `pocketfft_c` | double | 1,009 | 2.08 | 1.84 | 2.08 | 1.90 | 3.43 | 1.69 | 2.32 | 1.98 |
| `pocketfft_c` | double | 9,973 | 1.53 | 1.29 | 1.59 | 1.48 | 3.74 | 1.83 | 2.58 | 2.04 |
| `pocketfft_c` | double | 262,144 | 1.43 | 1.28 | 1.50 | 1.15 | 2.41 | 1.22 | 1.61 | 1.28 |
| `pocketfft_r`, forward | double | 64 | 1.82 | 1.31 | 2.02 | 1.23 | 1.77 | 1.21 | 1.37 | 1.27 |
| `pocketfft_r`, forward | double | 256 | 1.53 | 1.36 | 1.55 | 1.32 | 2.26 | 1.31 | 1.57 | 1.40 |
| `pocketfft_r`, forward | double | 1,024 | 1.57 | 1.48 | 1.58 | 1.38 | 2.63 | 1.45 | 1.80 | 1.50 |
| `pocketfft_r`, forward | double | 4,096 | 1.62 | 1.52 | 1.59 | 1.37 | 2.75 | 1.47 | 1.83 | 1.48 |
| `pocketfft_r`, forward | double | 65,536 | 1.50 | 1.40 | 1.50 | 1.24 | 2.53 | 1.33 | 1.74 | 1.35 |
| `pocketfft_r`, forward | float | 64 | 2.62 | 1.64 | 2.89 | 3.57 | 1.91 | 1.68 | 1.44 | 1.90 |
| `pocketfft_r`, forward | float | 256 | 2.18 | 1.49 | 2.24 | 4.19 | 3.44 | 2.00 | 2.34 | 2.30 |
| `pocketfft_r`, forward | float | 1,024 | 1.72 | 1.58 | 1.70 | 4.21 | 4.52 | 2.37 | 2.90 | 2.65 |
| `pocketfft_r`, forward | float | 4,096 | 1.67 | 1.59 | 1.61 | 3.83 | 4.86 | 2.44 | 3.05 | 2.69 |
| `pocketfft_r`, forward | float | 65,536 | 1.56 | 1.47 | 1.50 | 3.02 | 4.74 | 2.31 | 3.00 | 2.53 |
| `pocketfft_r`, backward | double | 64 | 2.00 | 1.30 | 2.15 | 1.28 | 1.94 | 1.19 | 1.45 | 1.35 |
| `pocketfft_r`, backward | double | 256 | 1.60 | 1.31 | 1.60 | 1.34 | 2.38 | 1.27 | 1.63 | 1.47 |
| `pocketfft_r`, backward | double | 1,024 | 1.65 | 1.45 | 1.63 | 1.39 | 2.80 | 1.44 | 1.87 | 1.56 |
| `pocketfft_r`, backward | double | 4,096 | 1.65 | 1.47 | 1.63 | 1.38 | 2.82 | 1.42 | 1.88 | 1.54 |
| `pocketfft_r`, backward | double | 65,536 | 1.55 | 1.40 | 1.55 | 1.25 | 2.63 | 1.33 | 1.78 | 1.39 |
| `pocketfft_r`, backward | float | 64 | 2.99 | 1.65 | 3.16 | 3.83 | 2.19 | 1.71 | 1.58 | 2.05 |
| `pocketfft_r`, backward | float | 256 | 2.30 | 1.41 | 2.31 | 4.39 | 3.66 | 1.97 | 2.44 | 2.46 |
| `pocketfft_r`, backward | float | 1,024 | 1.81 | 1.51 | 1.76 | 4.39 | 4.80 | 2.35 | 3.03 | 2.79 |
| `pocketfft_r`, backward | float | 4,096 | 1.72 | 1.49 | 1.64 | 4.01 | 5.01 | 2.38 | 3.12 | 2.81 |
| `pocketfft_r`, backward | float | 65,536 | 1.63 | 1.40 | 1.56 | 3.18 | 4.93 | 2.30 | 3.09 | 2.62 |
| `pocketfft_r`, forward | double | 225 | 1.48 | 1.05 | 1.46 | 1.01 | 1.84 | 1.04 | 1.25 | 1.05 |
| `pocketfft_r`, forward | double | 1,001 | 2.07 | 1.72 | 2.20 | 2.16 | 4.44 | 2.37 | 3.05 | 1.95 |
| `pocketfft_r`, forward | double | 1,155 | 1.37 | 1.46 | 1.42 | 1.79 | 3.40 | 1.92 | 2.32 | 1.73 |
| `pocketfft_r`, forward | double | 44,100 | 1.41 | 1.36 | 1.49 | 1.31 | 3.27 | 1.78 | 2.30 | 1.51 |
| `pocketfft_c` | double | 3 | 1.67 | 1.24 | 1.81 | 1.44 | 0.98 | 0.92 | 0.84 | 1.00 |
| `pocketfft_c` | double | 5 | 1.34 | 1.16 | 1.30 | 1.34 | 0.95 | 0.87 | 0.75 | 0.91 |
| `pocketfft_c` | double | 8 | 1.31 | 1.13 | 1.24 | 1.28 | 0.92 | 0.81 | 0.69 | 0.91 |
| `pocketfft_c` | double | 11 | 1.19 | 1.09 | 1.12 | 1.22 | 1.14 | 0.96 | 0.79 | 0.89 |
| `pocketfft_r`, forward | double | 5 | 3.50 | 2.94 | 4.33 | 2.59 | 1.95 | 2.21 | 1.98 | 2.12 |
| `pocketfft_r`, forward | double | 9 | 1.75 | 1.38 | 1.97 | 1.72 | 0.91 | 0.98 | 0.85 | 1.09 |
| `pocketfft_r`, forward | double | 15 | 1.58 | 1.16 | 1.78 | 1.34 | 0.94 | 0.90 | 0.84 | 1.01 |

Source: `results/cycles.csv`.
<!-- /gen -->

## 7. Where the cycles go, and compilers

<!-- gen:where -->
| call | engine | cycles | vector loads | vector stores | vector arithmetic | scalar memory | other scalar | instructions | L1 misses | DRAM bytes |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pocketfft_c` double 1,024 | round 2 | 43.7 | 23.3 | 7.9 | 9.8 | 0.5 | 2.2 | 14.8 | 1.29 | 0 |
| `pocketfft_c` double 1,024 | now | 25.6 | 7.5 | 6.4 | 8.5 | 0.6 | 2.5 | 16.4 | 1.41 | 0 |
| `pocketfft_r`, forward double 1,024 | round 2 | 23.4 | 11.2 | 5.5 | 4.7 | 0.4 | 1.5 | 5.8 | 0.00 | 0 |
| `pocketfft_r`, forward double 1,024 | now | 14.9 | 4.3 | 3.6 | 4.8 | 0.4 | 1.8 | 10.4 | 0.30 | 0 |
| `fft` double one line of 1,024 | round 2 | 72.6 | 29.3 | 10.5 | 16.7 | 4.8 | 11.2 | 37.3 | 2.25 | 0 |
| `fft` double one line of 1,024 | now | 42.6 | 11.3 | 10.8 | 11.1 | 1.9 | 7.6 | 30.3 | 2.35 | 0 |
| `fft` double 64 x 1,024 | round 2 | 45.6 | 22.5 | 9.0 | 9.4 | 0.5 | 4.1 | 20.3 | 1.92 | 48 |
| `fft` double 64 x 1,024 | now | 25.2 | 7.5 | 6.5 | 8.0 | 0.6 | 2.6 | 16.0 | 1.53 | 48 |
| `fft` double 1,024 x 64, columns | round 2 | 52.3 | 24.6 | 11.6 | 9.4 | 0.5 | 6.1 | 26.3 | 3.09 | 200 |
| `fft` double 1,024 x 64, columns | now | 24.3 | 6.6 | 5.8 | 8.0 | 0.8 | 3.2 | 18.1 | 1.78 | 102 |
| `rfft`, `rfft2` float 4 x 14 x 14 x 384, axes 1, 2 | round 2 | 265.9 | 85.1 | 58.4 | 26.1 | 44.2 | 52.2 | 143.5 | 1.29 | 22 |
| `rfft`, `rfft2` float 4 x 14 x 14 x 384, axes 1, 2 | now | 9.0 | 1.9 | 1.6 | 2.2 | 1.5 | 1.7 | 7.5 | 0.37 | 22 |
| DCT-II double 256 x 256, axes 0, 1 | round 2 | 76.8 | 21.2 | 11.2 | 8.8 | 13.9 | 21.7 | 50.3 | 2.16 | 199 |
| DCT-II double 256 x 256, axes 0, 1 | now | 38.1 | 10.4 | 8.5 | 8.8 | 2.7 | 7.7 | 29.2 | 1.09 | 48 |

Source: `results/cycles.csv`, per element, X60.
<!-- /gen -->

In these calls the second round spent 60 to 73 % of its cycles on memory instructions, vector and scalar ones together. The table also shows why instruction counts were misleading: for one line with a plan this version executes more instructions than the second
round (up to 1.8 times as many) and needs 1.6 to 1.7 times fewer cycles; in the other calls the counts differ less than the cycles.

Two compilers and what they make of upstream's code when it may use V ("compiler / now" in the last two columns):

<!-- gen:compilers -->
| calls | number | X60 | C920v2 | X60 | C920v2 | X60 | C920v2 | X60 | C920v2 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NumPy, one line, factors up to 11 | 14 | 1.64 (0.82-2.24) | 1.42 (0.82-1.87) | 1.65 (0.83-2.28) | 1.19 (0.82-1.59) | 1.02 (0.99-1.07) | 1.02 (1.00-1.06) | 1.90 (0.84-2.52) | 1.36 (0.83-1.72) |
| NumPy, one line, larger prime factors | 15 | 3.25 (1.20-22.88) | 2.15 (0.95-7.94) | 2.25 (1.35-4.13) | 1.68 (1.19-2.73) | 1.00 (0.98-1.05) | 1.00 (0.99-1.02) | 2.66 (1.58-5.64) | 1.99 (1.33-3.66) |
| NumPy, rows | 22 | 3.02 (0.83-24.80) | 1.95 (0.76-9.15) | 2.02 (0.92-4.88) | 1.46 (0.82-4.55) | 1.00 (0.90-1.06) | 1.01 (0.92-1.06) | 2.21 (1.09-3.73) | 1.53 (0.99-2.16) |
| NumPy, other axes | 4 | 2.31 (1.60-2.66) | 1.93 (1.49-2.18) | 2.61 (1.55-3.50) | 1.47 (1.11-1.79) | 1.00 (0.97-1.01) | 1.00 (1.00-1.01) | 2.64 (2.00-2.99) | 1.44 (1.31-1.50) |
| PyTorch | 18 | 4.16 (1.11-31.61) | 2.58 (0.90-10.88) | 4.38 (1.20-14.02) | 2.55 (0.81-8.37) | 0.99 (0.85-1.04) | 1.01 (0.92-1.04) | 3.13 (1.49-6.81) | 1.73 (0.91-3.84) |
| SciPy | 16 | 3.02 (1.23-7.98) | 2.03 (1.08-4.45) | 2.81 (1.70-5.97) | 1.86 (1.05-4.35) | 1.05 (0.99-1.10) | 1.04 (1.00-1.12) | 2.15 (1.51-3.30) | 1.33 (0.95-2.13) |
| kernel, plan made before | 52 | 1.98 (1.28-5.87) | 1.61 (1.03-3.07) | 2.48 (0.83-4.84) | 1.48 (0.77-2.47) | 1.02 (0.98-1.15) | 1.02 (0.98-1.17) | 2.73 (0.97-4.98) | 1.68 (0.86-2.57) |

Source: `results/cycles.csv`; geometric mean (smallest-largest).
<!-- /gen -->

The four pairs of columns, each for X60 and C920v2: GCC 14, second round / now; GCC 14, scalar / now; code of GCC 14 / code of clang 19 for this version; upstream's code compiled by clang with V / now.

## 8. Long lines and columns: timing simulation

<!-- gen:gem5 -->
| machine | `numpy.fft.fft`, `complex128` | scalar | round 2 | now | round 2 / now | scalar: DRAM bytes | round 2 | now |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| in order | one line of 1,024 | 217.5 | 104.3 | 73.6 | 1.42 | 0 | 0 | 0 |
| in order | one line of 4,096 | 255.8 | 104.8 | 91.9 | 1.14 | 0 | 0 | 0 |
| in order | one line of 16,384 | 503.0 | 282.5 | 190.4 | 1.48 | 196 | 189 | 130 |
| in order | one line of 65,536 | 775.7 | 453.2 | 261.7 | 1.73 | 390 | 407 | 172 |
| in order | one line of 262,144 | 824.3 | 532.3 | 302.4 | 1.76 | 397 | 417 | 207 |
| in order | 32 x 1,024 | 210.7 | 119.7 | 76.3 | 1.57 | 48 | 48 | 49 |
| in order | 1,024 x 256, columns | 388.8 | 245.6 | 110.5 | 2.22 | 194 | 194 | 68 |
| in order, prefetching | one line of 4,096 | 239.4 | 97.8 | 90.7 | 1.08 | 0 | 0 | 0 |
| in order, prefetching | one line of 65,536 | 358.2 | 172.4 | 119.8 | 1.44 | 391 | 418 | 236 |
| in order, prefetching | one line of 262,144 | 389.8 | 178.3 | 133.1 | 1.34 | 397 | 425 | 271 |
| in order, prefetching | 1,024 x 256, columns | 378.2 | 239.8 | 63.3 | 3.79 | 194 | 194 | 131 |
| out of order, prefetching | one line of 1,024 | 28.9 | 23.4 | 13.3 | 1.76 | 0 | 0 | 1 |
| out of order, prefetching | one line of 4,096 | 26.6 | 23.1 | 15.4 | 1.50 | 0 | 0 | 0 |
| out of order, prefetching | one line of 65,536 | 73.3 | 68.5 | 43.5 | 1.58 | 215 | 217 | 114 |
| out of order, prefetching | one line of 262,144 | 129.2 | 133.2 | 93.1 | 1.43 | 385 | 412 | 193 |
| in order, prefetching, half the bandwidth | one line of 65,536 | 385.3 | 207.6 | 155.5 | 1.34 | 391 | 418 | 236 |
| in order, prefetching, half the bandwidth | one line of 262,144 | 418.3 | 215.1 | 170.0 | 1.27 | 397 | 424 | 269 |
| in order, prefetching, half the bandwidth | 1,024 x 256, columns | 460.9 | 304.1 | 84.4 | 3.60 | 194 | 194 | 131 |

Source: `results/gem5.csv`, cycles and bytes per point.
<!-- /gen -->

A pass over a line that does not fit the L2 cache moves all of it from and to DRAM. The matrix algorithm does that twice, whatever the length is. For columns the second round copied every line out of the array and back.

**How the matrix is stored decides about long lines.** The passes of the second round read memory from one end to the other, and prefetching hides the latency of that well. The first version of the matrix algorithm in this round (a plain matrix) moved fewer
bytes, but jumped from row to row; on the in-order core with prefetching it lost against the second round from 65,536 points on, with half the bandwidth by up to 14 %. Now the matrix is stored in the order in which the second step
reads it, in wider strips (`docs/design.md`, section 4). On this core the order gains 2 to 13 %, the width another 12 to 37 %. The table shows both changes one after the other, for `numpy.fft.fft` of one line:

<!-- gen:matrix -->
| machine | points | round 2 | plain matrix, strips of 256 bytes | in reading order, strips of 256 bytes | in reading order, strips of 512 bytes (now) | round 2 / now |
|:---|---:|---:|---:|---:|---:|---:|
| in order | 16,384 | 282.5 | 175.4 | 176.0 | 190.4 | 1.48 |
| in order | 65,536 | 453.2 | 267.7 | 262.2 | 261.7 | 1.73 |
| in order | 262,144 | 532.3 | 285.3 | 270.6 | 302.4 | 1.76 |
| in order | 524,288 | 574.7 |  | 277.8 | 316.8 | 1.81 |
| in order, prefetching | 16,384 | 136.8 | 110.2 | 108.1 | 96.2 | 1.42 |
| in order, prefetching | 65,536 | 172.4 | 176.4 | 164.2 | 119.8 | 1.44 |
| in order, prefetching | 262,144 | 178.3 | 191.1 | 169.2 | 133.1 | 1.34 |
| in order, prefetching | 524,288 | 195.1 |  | 176.8 | 135.5 | 1.44 |
| in order, prefetching | 1,048,576 | 223.5 |  | 179.3 | 138.8 | 1.61 |
| in order, prefetching, half the bandwidth | 16,384 | 156.4 | 127.2 | 125.5 | 115.2 | 1.36 |
| in order, prefetching, half the bandwidth | 65,536 | 207.6 | 237.1 | 220.9 | 155.5 | 1.34 |
| in order, prefetching, half the bandwidth | 262,144 | 215.1 | 244.7 | 222.7 | 170.0 | 1.27 |
| out of order, prefetching | 16,384 | 30.2 | 20.7 | 20.8 | 20.9 | 1.45 |
| out of order, prefetching | 65,536 | 68.5 | 44.9 | 42.1 | 43.5 | 1.58 |
| out of order, prefetching | 262,144 | 133.2 | 115.5 | 111.6 | 93.1 | 1.43 |
| out of order, prefetching | 524,288 | 171.5 |  | 120.2 | 90.3 | 1.90 |

Source: `results/gem5_matrix.csv`, cycles per point.
<!-- /gen -->

The wider strips have a price on a core without any prefetching, because they take more of the L2 cache: up to 14 % more time than strips of 256 bytes. How well real cores prefetch is a question for a board
(`docs/hardware-run-guide.md`, section 5).

**Which matrix**, when the length is no power of two, matters less than the width of the strips on the in-order core with prefetching; on the other two machines both matter about equally. The first version of this round multiplied the radices in the order of the passes until the square root was reached (64 x 640 for 40,960 points), and gave the wide strips up if they needed more than 256 KiB of
scratch memory. Without this limit most of these lengths are faster on cores that prefetch. The shape of the matrix then makes a difference of up to 13 % in one direction or the other, and the engine takes the one that is closest to a square, because it needs the least scratch memory (117,294 points
are 339 x 346 and not 6 x 19,549):

<!-- gen:split -->
| machine | points | round 2 | radices in order, strips of 256 bytes | radices in order, strips of 512 bytes | closest to a square, strips of 512 bytes (now) | round 2 / now |
|:---|---:|---:|---:|---:|---:|---:|
| in order | 40,960 | 462.2 | 241.3 (64 x 640) | 246.2 (64 x 640) | 237.9 (160 x 256) | 1.94 |
| in order | 100,000 | 525.2 | 241.2 (160 x 625) | 249.0 (160 x 625) | 241.2 (200 x 500) | 2.18 |
| in order | 196,608 | 626.5 | 272.9 (256 x 768) | 275.0 (256 x 768) | 294.6 (384 x 512) | 2.13 |
| in order, prefetching | 40,960 | 164.3 | 144.9 (64 x 640) | 112.3 (64 x 640) | 121.0 (160 x 256) | 1.36 |
| in order, prefetching | 100,000 | 165.5 | 149.9 (160 x 625) | 110.7 (160 x 625) | 115.5 (200 x 500) | 1.43 |
| in order, prefetching | 196,608 | 197.9 | 171.8 (256 x 768) | 124.1 (256 x 768) | 130.2 (384 x 512) | 1.52 |
| out of order, prefetching | 40,960 | 44.5 | 31.6 (64 x 640) | 32.8 (64 x 640) | 34.3 (160 x 256) | 1.30 |
| out of order, prefetching | 100,000 | 123.2 | 48.5 (160 x 625) | 43.2 (160 x 625) | 44.2 (200 x 500) | 2.79 |
| out of order, prefetching | 196,608 | 157.4 | 80.8 (256 x 768) | 72.2 (256 x 768) | 63.7 (384 x 512) | 2.47 |

Source: `results/gem5_split.csv`, cycles per point (matrix).
<!-- /gen -->

**How wide a group of columns should be** depends on the caches. A group of 512 instead of 256 bytes of every row halves the number of visits, but needs twice the scratch memory. For more than 256 rows, neither of the two fits an
L1 cache of 64 KiB, and then the wider one was faster on every machine with prefetching, by 2 to 54 %. From 1,024 rows on, its scratch memory leaves too little room in an L2 cache of 512 KiB as well. With prefetching it is still faster, because only the first pass goes through all
rows (`docs/design.md`, section 5). For 256 rows the machines disagree: it gains a quarter on the in-order cores with prefetching and takes 14 and 24 % more time on the out-of-order ones. For 64 to 200 rows it gains 1 to 22 %. So the engine uses 512 bytes for more than 256 rows, up to 2 MiB of scratch memory, and
stays with 256 bytes for fewer until a board has decided (`docs/hardware-run-guide.md`, section 5). Without prefetching, 1,024 rows are as fast as in groups of 256 bytes, but 2,048 rows take 30 % longer.

<!-- gen:width -->
| rows | columns of | in order | in order, prefetching | in order, prefetching the next lines | out of order, prefetching | out of order, prefetching, L1 with 2 ways |
|:---|:---|---:|---:|---:|---:|---:|
| 64 | `fft` of 64 x 64 |  | 1.02 |  | 1.09 | 1.09 |
| 128 | `fft` of 128 x 128 |  | 1.09 |  | 1.02 | 1.02 |
| 200 | `fft` of 200 x 256 |  | 1.22 |  | 1.01 |  |
| 256 | `fft` of 256 x 256 | 1.04 | 1.26 | 1.28 | 0.88 | 0.81 |
| 257 | `rfft` of 512 x 512 |  | 1.54 |  | 1.22 | 1.15 |
| 288 | `fft` of 288 x 256 | 1.05 | 1.24 |  | 1.36 | 1.35 |
| 320 | `fft` of 320 x 320 | 1.03 | 1.15 |  | 1.29 | 1.11 |
| 321 | `rfft` of 640 x 640 |  | 1.38 |  | 1.43 | 1.42 |
| 384 | `fft` of 384 x 384 |  | 1.23 |  | 1.45 | 1.50 |
| 480 | `fft` of 480 x 640 |  | 1.19 |  | 1.02 | 1.07 |
| 512 | `fft` of 512 x 512 | 1.01 | 1.17 | 1.16 | 1.18 | 1.28 |
| 640 | `fft` of 640 x 480 |  | 1.16 |  | 1.23 | 1.20 |
| 1,024 | `fft` of 1,024 x 256 | 1.02 | 1.21 |  | 1.45 |  |
| 2,048 | `fft` of 2,048 x 128 | 0.77 | 1.18 |  | 1.25 |  |
| 4,096 | `fft` of 4,096 x 64 | 0.95 | 1.22 |  | 1.10 |  |

Source: `results/gem5_width.csv`, cycles with 256 / with 512 bytes.
<!-- /gen -->

The machines (`bench/gem5/machine.py`) are gem5's generic cores with the sizes of the X60 (in order: VLEN 256, 32 KiB and 512 KiB of cache, DDR3-1600, 1.6 GHz) and of the C920v2 (out of order: VLEN 128, 64 KiB and 2 MiB, DDR4-2400, 2.6 GHz).
They are not models of those cores.

## 9. Instructions

Per transform; the columns 128, 256 and 512 say how many times fewer than the scalar code:

<!-- gen:instructions -->
| n | factors | kernel, scalar | 128 | 256 | 512 | `c2c`, scalar | 128 | 256 | 512 | `r2c`, scalar | 128 | 256 | 512 |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2^6 | 2,588 | 1.8 | 2.8 | 4.0 | 11,116 | 1.8 | 2.1 | 2.3 | 10,760 | 1.4 | 1.5 | 1.6 |
| 256 | 2^8 | 15,943 | 2.3 | 4.2 | 7.2 | 35,007 | 2.3 | 3.3 | 4.2 | 25,104 | 1.9 | 2.4 | 2.8 |
| 1,024 | 2^10 | 70,053 | 2.2 | 4.3 | 8.0 | 122,484 | 2.7 | 4.6 | 7.1 | 85,972 | 2.5 | 4.0 | 5.6 |
| 4,096 | 2^12 | 306,176 | 2.0 | 4.0 | 7.6 | 481,623 | 2.6 | 4.8 | 8.5 | 324,195 | 2.7 | 4.8 | 7.9 |
| 65,536 | 2^16 | 7,111,878 | 1.6 | 3.0 | 5.5 | 9,620,653 | 2.1 | 3.9 | 7.1 | 5,959,328 | 2.4 | 4.5 | 8.1 |
| 1,000 | 2^3 5^3 | 75,181 | 2.0 | 3.8 | 7.1 | 126,749 | 2.3 | 3.9 | 6.0 | 88,025 | 2.1 | 3.3 | 4.3 |
| 3,125 | 5^5 | 317,821 | 2.0 | 3.6 | 6.6 | 456,330 | 2.4 | 4.1 | 7.0 | 264,338 | 2.0 | 3.6 | 6.2 |
| 3,888 | 2^4 3^5 | 485,518 | 3.3 | 5.7 | 12.4 | 653,686 | 3.6 | 5.9 | 10.9 | 363,847 | 3.1 | 5.4 | 7.9 |
| 48,000 | 2^7 3 5^3 | 6,391,491 | 1.7 | 3.2 | 5.8 | 8,244,073 | 2.1 | 3.9 | 7.1 | 4,559,594 | 2.1 | 4.0 | 7.1 |
| 2,401 | 7^4 | 202,643 | 1.9 | 3.6 | 6.8 | 312,947 | 2.3 | 4.2 | 7.1 | 406,137 | 4.8 | 8.3 | 12.7 |
| 3,087 | 3^2 7^3 | 321,643 | 2.2 | 4.3 | 8.1 | 458,740 | 2.6 | 4.8 | 8.1 | 473,451 | 4.6 | 8.1 | 12.8 |
| 4,410 | 2 3^2 5 7^2 | 475,155 | 2.2 | 4.3 | 8.1 | 663,917 | 2.6 | 4.8 | 8.3 | 604,658 | 3.9 | 7.0 | 11.5 |
| 44,100 | 2^2 3^2 5^2 7^2 | 6,095,620 | 1.6 | 3.0 | 5.4 | 7,802,278 | 2.0 | 3.7 | 6.6 | 6,524,150 | 2.8 | 5.2 | 9.1 |
| 1,331 | 11^3 | 178,908 | 3.3 | 6.3 | 10.7 | 243,406 | 3.3 | 5.9 | 9.1 | 230,896 | 3.8 | 6.0 | 9.5 |
| 3,993 | 3 11^3 | 576,047 | 2.9 | 5.6 | 9.8 | 747,590 | 3.1 | 5.8 | 9.6 | 710,280 | 4.1 | 7.0 | 12.0 |
| 2,197 | 13^3 | 520,931 | 1.9 | 3.5 | 6.9 | 624,561 | 2.1 | 3.8 | 6.9 | 369,505 | 2.2 | 4.1 | 7.1 |
| 4,199 | 13 17 19 | 1,185,126 | 1.9 | 3.7 | 6.9 | 1,365,854 | 2.0 | 3.9 | 7.1 | 803,622 | 2.4 | 4.3 | 7.2 |
| 4,099 | prime (Bluestein) | 2,026,065 | 1.4 | 2.6 | 4.5 | 3,500,187 | 1.4 | 2.3 | 3.5 | 3,540,297 | 1.4 | 2.2 | 3.4 |
| 10,007 | prime (Bluestein) | 5,163,719 | 1.7 | 3.2 | 5.8 | 8,784,581 | 1.7 | 2.8 | 4.3 | 8,881,527 | 1.7 | 2.7 | 4.1 |

Source: `results/lengths_insns.csv`, clang, `double`.
<!-- /gen -->

"Kernel": the plan exists. `c2c`, `r2c`: with the plan, as NumPy and PyTorch call them. A wider vector always means fewer instructions; whether it also means less time depends on how wide the units of the core are.

## 10. A complete NumPy, a complete PyTorch

`docs/numpy-distro.md`: Ubuntu's riscv64 packages, whole calls including the Python interpreter. NumPy with only the FFT module rebuilt on this header (section 5 there, instructions), and PyTorch with the extension that
gives it the engine (section 8, estimated cycles).

<!-- gen:torch-imitation -->
Four of the calls in the real PyTorch are also in `bench/calls.cpp`. PyTorch's own kernels take 2 % to 4 % more cycles than their imitation compiled by GCC, as Ubuntu's PyTorch is (X60 and C920v2), and the extension 4 % to 8 % more than its imitation (four cores): that is the interpreter, PyTorch's dispatcher and the new tensor. So the benchmark makes the calls that PyTorch makes. The gains of the whole calls are between 17 % smaller and 1 % larger than those in this report, whose scalar code was compiled by clang.
<!-- /gen -->

## 11. What is not faster, and what it costs

Every call that takes more cycles than the scalar code or than the second round on at least one core (bold):

<!-- gen:not-faster -->
| call | type | array | scalar / now, X60 | scalar / now, C920v2 | scalar / now, X100 | scalar / now, P870 | round 2 / now, X60 | round 2 / now, C920v2 | round 2 / now, X100 | round 2 / now, P870 |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fft` | double | one line of 1 | **0.82** | **0.82** | **0.80** | **0.81** | **0.84** | **0.83** | **0.83** | **0.82** |
| `fft` | double | 8 x 15 | 1.13 | **0.89** | **0.97** | **0.95** | 1.28 | 1.05 | 1.32 | 1.02 |
| `fft` | double | 100 x 1 | 1.01 | **0.88** | **0.95** | **0.94** | 1.07 | **0.94** | 1.06 | **0.96** |
| `rfft` | double | one line of 961 | 2.69 | 1.42 | 1.97 | 1.34 | 1.19 | **0.99** | 1.21 | 1.15 |
| `rfft` | double | 8 x 12 | 1.00 | **0.94** | **0.94** | **0.98** | 1.60 | 1.17 | 1.72 | 1.34 |
| `rfft` | float | one line of 1,763 | 3.98 | 2.04 | 2.75 | 2.05 | 1.35 | **0.93** | 1.32 | 1.38 |
| `pocketfft_c` | double | 3 | **0.98** | **0.92** | **0.84** | 1.00 | 1.67 | 1.24 | 1.81 | 1.44 |
| `pocketfft_c` | double | 5 | **0.95** | **0.87** | **0.75** | **0.91** | 1.34 | 1.16 | 1.30 | 1.34 |
| `pocketfft_c` | double | 8 | **0.92** | **0.81** | **0.69** | **0.91** | 1.31 | 1.13 | 1.24 | 1.28 |
| `pocketfft_c` | double | 11 | 1.14 | **0.96** | **0.79** | **0.89** | 1.19 | 1.09 | 1.12 | 1.22 |
| `pocketfft_r`, forward | double | 9 | **0.91** | **0.98** | **0.85** | 1.09 | 1.75 | 1.38 | 1.97 | 1.72 |
| `pocketfft_r`, forward | double | 15 | **0.94** | **0.90** | **0.84** | 1.01 | 1.58 | 1.16 | 1.78 | 1.34 |
| `rfft` | double | one line of 225 | 1.39 | **0.97** | 1.03 | **0.97** | 1.30 | 1.01 | 1.18 | **0.95** |
| `rfft`, `rfft2` | float | 225 x 2, columns | 1.46 | 1.01 | 1.06 | 1.10 | 1.18 | **0.98** | 1.07 | 1.44 |
| `rfft`, `rfft2` | double | 225 x 2, columns | 1.36 | **0.90** | 1.00 | **0.92** | 1.27 | **0.94** | 1.17 | **0.89** |
| `rfft`, `rfft2` | double | 100 x 3, columns | 1.34 | **0.95** | 1.06 | **0.93** | 1.43 | 1.01 | 1.37 | **0.91** |

Source: `results/cycles.csv`; 16 of 141 calls.
<!-- /gen -->

* **Lines of 3 to 15 points with a plan that exists**: up to 1.45 times as long as the scalar code, at most 105 cycles more. There is little arithmetic in such a line; most of
  the work is around it. In a NumPy call, which makes a plan, lines of 8 points gain (section 3).
* **One point**: the plan is a larger object than upstream's, 90 to 240 cycles. Rows of one point: up to 13 % more.
* **Exactly 8 rows of a few points**: NumPy hands them to the public function (`docs/design.md`, section 5), which costs more than its loop over the lines; up to 13 % more than the scalar code.
* **Odd lengths on cores with 128-bit vectors**, one line or two columns, **and three columns of 100 points**: up to 12 % more. If the units of a core overlapped perfectly, this version would be ahead in all of these cases on the C920v2, and up to 15 % behind the second round
  in three on the P870.
* **Upstream's code, compiled by clang with V for the whole program**, transforms several lines at once in registers of 128 bits. On the C920v2 this is 9 % faster than the engine for 128 rows of 400 `float`
  and 6 % faster for the sine transform of type 1 of 127 x 127 `double`. It is also ahead for single complex lines of 5 to 11 points with a plan (up to 17 %) and for one point (20 %), and by up to 2 % in three more calls. In the mean of each group it needs 1.3 to 2 times as many cycles as the engine there (section 7).

With GCC and the choice at run time the calls of the table are behind as well, except `rfft` of 961 points, by up to 32 % (rows of one point).

**Size.** Every pass exists once for each kind of memory that it reads and writes, for two types and up to eight kinds of butterflies. Machine code and time to compile a module that needs all of it, like NumPy's. Upstream's code is scalar in the rows of GCC; compiled with V, as in the rows of clang, it contains vector code for several lines at once:

<!-- gen:code-size -->
| build |  | upstream's code, KB | round 2 | now | upstream's code, seconds | round 2 | now |
|:---|:---|---:|---:|---:|---:|---:|---:|
| GCC 14, dispatch | -O2 | 288 | 446 | 776 | 12 | 24 | 34 |
| GCC 14, dispatch | -O3 | 316 | 460 | 850 | 12 | 22 | 36 |
| clang 19, V for all | -O2 | 543 | 516 | 826 | 11 | 11 | 17 |
| clang 19, V for all | -O3 | 553 | 529 | 845 | 14 | 12 | 19 |

Source: `results/code_size.csv` (`bench/code_size.py`).
<!-- /gen -->

## 12. Reproduce

```sh
plugins/build.sh
```

```sh
python3 bench/cycles.py
```

```sh
python3 scripts/count_lengths.py
```

```sh
GEM5=/path/to/gem5.opt python3 bench/gem5/run.py
```

```sh
python3 docs/gen_tables.py
```

`scripts/toolchain.py` finds the compilers; `RV_GXX` and `RV_CLANGXX` override it. The emulator has to be built with `--enable-plugins`. If things are elsewhere: `QSRC=<QEMU source tree> plugins/build.sh`, `Q_RV=<qemu-riscv64> python3 bench/cycles.py`,
`QEMU_RV=<qemu-riscv64> PLUGIN_INSN=<libinsn.so> python3 scripts/count_lengths.py`.
