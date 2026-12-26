# Performance report

With the engine, calls of NumPy, PyTorch and SciPy are faster than with upstream's scalar code, on
all four cores of this estimate. The table shows how many times as fast, as geometric means over the
89 calls of the benchmark:

<!-- gen:mean-gains -->
| calls | X60 | C920v2 | X100 | P870 |
| :--- | ---: | ---: | ---: | ---: |
| `numpy.fft`, one line | 2.1 | 1.5 | 1.6 | 1.5 |
| `numpy.fft`, arrays | 2.2 | 1.5 | 1.7 | 1.6 |
| `torch.fft` | 4.8 | 2.8 | 3.3 | 2.9 |
| `scipy.fft`, `scipy.fftpack` | 3.0 | 2.0 | 2.4 | 1.9 |
<!-- /gen -->

The gain grows with the number of elements in a vector register. The X60 and the X100 have registers
of 256 bits, the other two of 128 bits. PyTorch mostly transforms `float32`, NumPy and SciPy mostly
`float64`. Lines of 3 to 15 points for which a plan exists take up to 45 % more cycles than with
scalar code, and a few narrow arrays are slower, too (section 4).

**These numbers are estimates.** No RISC-V board was available. Section 1 says how they are made and
how far to trust them. [hardware-run-guide.md](hardware-run-guide.md) says how to measure on a
board.

## 1. How the estimate works, and how far to trust it

[bench/calls.cpp](../bench/calls.cpp) makes the calls as the projects make them. NumPy makes a new
plan for every call, PyTorch hands over a whole tensor, and SciPy keeps 16 plans. The program runs
under the emulator QEMU. A plugin ([plugins/](../plugins)) adds up what its instructions cost on
four real cores:

* **A vector instruction** costs the reciprocal throughput that
  [rvv-bench](https://camel-cdr.github.io/rvv-bench-results/) measured on the core for this
  instruction, element width and register group.
* **A scalar instruction** has an assumed cost, which follows from the width of the core.
* **Cache misses** are counted with simulated caches, but add nothing to the cycles.

<!-- gen:cores -->
| core | execution | vector register | L1 data cache | L2 cache | scalar integer, memory, floating point, branch: cycles |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SpacemiT X60 (K1) | in order | 256 bits | 32 KiB, 4 ways | 512 KiB, 16 ways | 0.5, 1, 1, 1 |
| XuanTie C920v2 (SG2044) | out of order | 128 bits | 64 KiB, 2 ways | 2048 KiB, 16 ways | 0.33, 0.5, 0.5, 1 |
| SpacemiT X100 (K3) | out of order | 256 bits | 64 KiB, 4 ways | 4096 KiB, 16 ways | 0.25, 0.5, 0.5, 1 |
| SiFive P870 | out of order | 128 bits | 64 KiB, 8 ways | 2048 KiB, 16 ways | 0.17, 0.33, 0.5, 0.5 |
<!-- /gen -->

The last column has the assumed cycles of a scalar instruction. The caches of the P870 are assumed,
too, because there is no board with this core. The ratios in sections 2 to 4 are the cycles of
upstream's header, compiled without V, divided by those of the engine, compiled with V. clang 19
compiled both.

**How far to trust it.** The estimate is a sum of costs. It has no latencies, no overlap between
instructions and no time for memory. Five observations help to judge the result:

* **Scalar instructions.** Their costs are assumed. All cycles of the scalar code rest on them, but
  only 32 % to 42 % of the engine's (the median on each core). If they take 20 % fewer cycles than
  assumed, the means above shrink by 10 % to 16 %.
* **Overlap.** Memory, vector and scalar units of a core can work at the same time. If they
  overlapped perfectly, the means above would be 1.9 to 4.8 instead of 1.5 to 4.8; the ratio of a
  single call changes by up to 1.9 times.
* **Another simulator.** A line of 1,024 points stays in the L2 cache. For this line the timing
  simulation of section 5, which knows how long a core waits for that cache, finds a gain of 3.0 on
  an in-order core and of 2.2 on an out-of-order core. The estimates for the X60 and the C920v2,
  whose vector length and cache sizes these cores have, are 2.3 and 1.3.
* **Real chips.** This engine keeps real and imaginary parts in separate arrays between the passes.
  Seibel et al. compared this with segment loads and stores in every pass ([arXiv
  2612.15532](https://arxiv.org/abs/2612.15532), numbers read off figure 2). It was 1.04 to 1.5
  times as fast on the C920v2, but made hardly a difference on the X60 and the X100 (0.92 to 1.04).
  There the costs of the single instructions promise a gain, too.
* **The calls.** With Ubuntu's PyTorch 2.6.0, whole calls from Python take 4 % to 8 % more cycles
  than the same calls in `bench/calls.cpp`. That is the interpreter and PyTorch's dispatcher.

**So how far?** The factors can be off by a good part of their size, in both directions, and a ratio
near 1 says nothing. Only a board can settle that.

## 2. Calls of NumPy

<!-- gen:numpy-calls -->
| call | X60 | C920v2 | X100 | P870 |
| :--- | ---: | ---: | ---: | ---: |
| `numpy.fft.fft`, 16 points | 1.6 | 1.4 | 1.4 | 1.6 |
| `numpy.fft.fft`, 256 points | 2.1 | 1.3 | 1.5 | 1.5 |
| `numpy.fft.fft`, 1,024 points | 2.3 | 1.3 | 1.6 | 1.5 |
| `numpy.fft.fft`, 65,536 points | 2.4 | 1.3 | 1.6 | 1.4 |
| `numpy.fft.fft`, 251 points | 2.4 | 1.4 | 1.7 | 1.6 |
| `numpy.fft.fft`, 1,000 x 16 | 2.0 | 1.3 | 1.6 | 1.5 |
| `numpy.fft.fft`, 64 x 1,024 | 2.7 | 1.4 | 1.8 | 1.6 |
| `numpy.fft.fft`, 1,024 x 64, axis 0 | 3.1 | 1.6 | 2.0 | 1.6 |
| `numpy.fft.rfft`, 1,024 points | 2.2 | 1.4 | 1.6 | 1.4 |
| `numpy.fft.rfft`, 1,000 x 16 | 2.9 | 2.0 | 2.5 | 2.0 |
| `numpy.fft.rfft`, 32 x 2,048 | 2.7 | 1.5 | 1.8 | 1.5 |
| `numpy.fft.irfft`, 32 x 2,048 | 3.0 | 1.5 | 2.0 | 1.7 |
<!-- /gen -->

The numbers are `complex128` or `float64`. An array is transformed along its last axis if no other
one is named.

* **One line.** NumPy makes a plan in every call. Up to 64 points, this is 30 % to 61 % of a call
  even with the engine, which calculates the tables with vectors, too.
* **Several lines.** From 8 lines on, NumPy hands them over together, and the engine transforms
  short ones in lock step. Columns (axis 0) need no transposition for this and gain more than rows
  of the same length.
* **Prime lengths** such as 251 gain as much as powers of two.
* **Single precision** gains more: 2.4 to 4.9 for 64 x 1,024. But NumPy transforms a `complex64`
  array in double precision in the usual case ([integration.md](integration.md), section 6).

## 3. Calls of PyTorch and SciPy

<!-- gen:torch-and-scipy-calls -->
| call | X60 | C920v2 | X100 | P870 |
| :--- | ---: | ---: | ---: | ---: |
| `torch.fft.rfft`, 64 x 1,024 | 4.9 | 2.6 | 3.1 | 2.8 |
| `torch.fft.rfft`, 128 x 400 | 3.8 | 2.2 | 2.5 | 2.3 |
| `torch.istft`, 256 x 400 | 4.0 | 2.1 | 2.6 | 2.5 |
| `torch.fft.rfft2`, 4 x 32 x 64 x 64 | 6.0 | 3.2 | 4.1 | 3.5 |
| `torch.fft.rfft2`, 4 x 14 x 14 x 384, axes 1 and 2 | 15.1 | 8.6 | 11.1 | 7.8 |
| `torch.fft.fft2`, 256 x 256 | 5.8 | 2.9 | 3.7 | 3.4 |
| `scipy.fft.dctn`, type 2, 256 x 256 | 2.6 | 1.5 | 1.9 | 1.6 |
| `scipy.fft.dct`, type 4, 64 x 256 | 2.6 | 1.5 | 1.9 | 1.6 |
| `scipy.fft.dct`, type 2, 100 x 40, `float32` | 5.4 | 3.2 | 3.9 | 3.2 |
| `scipy.fft.dstn`, type 1, 127 x 127 | 2.2 | 1.3 | 1.6 | 1.2 |
<!-- /gen -->

PyTorch's numbers are `float32` here, SciPy's `float64` if nothing else is said.

* **Images.** The tensor of 4 x 14 x 14 x 384 is a layer of a vision model: 384 channels for 14 x 14
  patches. Its lines are short and lie side by side. The scalar code copies every line out of the
  tensor and back. The engine transforms many of them together, and reads and writes them where they
  lie.
* **An installed PyTorch** need not be built again: [pytorch/](../pytorch/README.md) has an
  extension for it. Six typical calls from Python with Ubuntu's PyTorch 2.6.0 are 1.4 to 13.1 times
  as fast with the extension. `torch.stft` gains least. There, most of the remaining time is
  PyTorch's own work around the transform: it cuts the signal into frames and applies the window.
* **SciPy** keeps 16 plans, so making them does not count. SciPy 1.18 changed to another FFT
  library; the numbers are for older versions, which distributions still ship.

## 4. What is not faster, and the size of the code

Of all 141 measured calls, 13 need more cycles than scalar code on at least one core (values below
1):

<!-- gen:slower-calls -->
| call | X60 | C920v2 | X100 | P870 |
| :--- | ---: | ---: | ---: | ---: |
| `numpy.fft.fft`, 1 point | 0.82 | 0.82 | 0.80 | 0.81 |
| `numpy.fft.fft`, 8 x 15 | 1.13 | 0.89 | 0.97 | 0.95 |
| `numpy.fft.fft`, 100 x 1 | 1.01 | 0.88 | 0.95 | 0.94 |
| `numpy.fft.rfft`, 8 x 12 | 1.00 | 0.94 | 0.94 | 0.98 |
| one complex line, its plan exists, 3 points | 0.98 | 0.92 | 0.84 | 1.00 |
| one complex line, its plan exists, 5 points | 0.95 | 0.87 | 0.75 | 0.91 |
| one complex line, its plan exists, 8 points | 0.92 | 0.81 | 0.69 | 0.91 |
| one complex line, its plan exists, 11 points | 1.14 | 0.96 | 0.79 | 0.89 |
| one real line, its plan exists, 9 points | 0.91 | 0.98 | 0.85 | 1.09 |
| one real line, its plan exists, 15 points | 0.94 | 0.90 | 0.84 | 1.01 |
| `numpy.fft.rfft`, 225 points | 1.39 | 0.97 | 1.03 | 0.97 |
| `torch.fft.rfft`, 225 x 2, axis 0, `float64` | 1.36 | 0.90 | 1.00 | 0.92 |
| `torch.fft.rfft`, 100 x 3, axis 0, `float64` | 1.34 | 0.95 | 1.06 | 0.93 |
<!-- /gen -->

* **Very short lines.** There is little arithmetic in a line of 3 to 15 points; most of the work is
  around it. With a plan that exists, the engine needs at most 105 cycles more than the scalar code.
  In a call of NumPy, which makes a plan, lines of 8 points are faster on all four cores.
* **One point.** Here the plan is all that counts, and the plan of the engine is a larger object.
* **Exactly 8 rows of a few points.** NumPy hands them to a function for arrays, which costs more
  than NumPy's loop over the lines.
* **Odd lengths and narrow arrays with registers of 128 bits.** Such a register holds two `double`,
  so there is little to gain. Three columns do not fill two registers, and two columns of odd length
  are transformed one by one.

**Upstream's code compiled with V.** If the whole program is compiled with V, clang makes vector
code from upstream's header, too, for several lines at once. In the mean of each group, this code
takes 1.3 to 3.1 times as many cycles as the engine (X60 and C920v2). Some calls are faster with it,
for example 128 rows of 400 `float` numbers on the C920v2, by 9 %.

**Size.** The engine is large. It has its passes several times: for both types of numbers, for one
line and for rows, and for each way to read and write them. NumPy's FFT module in Ubuntu 25.04 grows
from 286 KB to 962 KB, 3.4 times, if it is compiled with the engine. A module with the same
transforms takes 34 s instead of 12 s to compile (GCC 14, `-O2`, choice at run time). There is no
switch for a smaller engine; `POCKETFFT_NO_RVV` leaves all of it out. With clang 19 and V for the
whole file, the machine code grows from 543 KB to 826 KB.

## 5. Long lines and columns, and compilers

The estimate does not say how long a core waits for memory. The simulator
[gem5](https://www.gem5.org) does. [bench/gem5/](../bench/gem5) has an in-order core with the vector
length and the cache sizes of the X60, with and without prefetching, and an out-of-order core with
those of the C920v2. These are gem5's generic cores, not models of the two. Cycles and bytes are per
point:

<!-- gen:simulation -->
| machine | `numpy.fft.fft` | scalar: cycles | engine: cycles | ratio | scalar: DRAM bytes | engine: DRAM bytes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| in order | 1,024 points | 218 | 74 | 3.0 | 0 | 0 |
| in order | 65,536 points | 776 | 262 | 3.0 | 390 | 172 |
| in order | 262,144 points | 824 | 302 | 2.7 | 397 | 207 |
| in order | 1,024 x 256, axis 0 | 389 | 110 | 3.5 | 194 | 68 |
| in order, prefetching | 65,536 points | 358 | 120 | 3.0 | 391 | 236 |
| in order, prefetching | 262,144 points | 390 | 133 | 2.9 | 397 | 271 |
| in order, prefetching | 1,024 x 256, axis 0 | 378 | 63 | 6.0 | 194 | 131 |
| out of order, prefetching | 1,024 points | 29 | 13 | 2.2 | 0 | 1 |
| out of order, prefetching | 65,536 points | 73 | 43 | 1.7 | 215 | 114 |
| out of order, prefetching | 262,144 points | 129 | 93 | 1.4 | 385 | 193 |
<!-- /gen -->

* **Long lines.** 65,536 points do not fit the L2 cache of the in-order core. Every pass of the
  scalar code moves all of them from main memory and back. The engine transforms the line as a
  matrix. In principle that takes two such trips, or 96 bytes per point, whatever the length is
  ([design.md](design.md), section 5). The simulation counts 114 to 271 bytes.
* **Columns.** The scalar code visits a cache line once for every column in it. The engine visits it
  once for a group of columns.
* **Less bandwidth.** With half the memory bandwidth the gains are 2.5 to 5.5 (in order,
  prefetching).
* **The width of a strip** of the matrix, 512 bytes, is a compromise. With prefetching, long lines
  are up to 1.4 times as fast as with 256 bytes; without, they take up to 14 % longer. Which one is
  right for a core is a question for a board.

**Compilers.** GCC 14 and clang 19 make about equally fast code of the engine. GCC's program,
compiled without V and with the choice at run time, needs 0.99 to 1.05 times the cycles of clang's
in the mean of each group (X60 and C920v2).

## 6. x86-64 and ARM

The engine is code for RISC-V only. On x86-64 and ARM the header does what upstream's does, which
has vector code for both. These are the executed instructions of six calls, in thousands, compiled
by GCC with `-O3`:

<!-- gen:architectures -->
| code | `numpy.fft.fft`, 1,024 points | `numpy.fft.fft`, 1,024 x 64, axis 0 | `numpy.fft.rfft`, 32 x 2,048 | `torch.fft.rfft`, 128 x 400 | `torch.fft.rfft2`, 4 x 32 x 64 x 64 | `scipy.fft.dctn`, type 2, 256 x 256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| x86-64, scalar | 127 | 6,320 | 3,638 | 2,548 | 36,887 | 7,280 |
| x86-64, SSE2 | 127 | 3,546 | 2,206 | 900 | 15,116 | 5,131 |
| x86-64, AVX2 | 92 | 1,634 | 1,013 | 484 | 9,033 | 2,424 |
| AArch64, scalar | 89 | 4,240 | 2,834 | 1,897 | 29,927 | 5,412 |
| AArch64, NEON | 89 | 2,505 | 1,720 | 735 | 11,780 | 3,865 |
| riscv64, scalar | 105 | 5,138 | 3,261 | 2,224 | 36,006 | 7,133 |
| riscv64, engine, 128 bits | 52 | 2,297 | 1,309 | 590 | 7,557 | 3,625 |
| riscv64, engine, 256 bits | 32 | 1,189 | 677 | 347 | 4,179 | 2,013 |
| riscv64, engine, 512 bits | 23 | 635 | 361 | 251 | 2,509 | 1,238 |
<!-- /gen -->

* **Registers of the same length.** With 128 bits the engine needs 6 to 42 % fewer instructions than
  upstream's code with NEON and 29 to 59 % fewer than with SSE2. With 256 bits it needs 17 to 65 %
  fewer than upstream's code with AVX2.
* **Longer registers.** The same program runs on all register lengths. Each doubling divides its
  instructions by 1.4 to 1.9.
* **One line.** Upstream's vector code transforms several lines at a time, one in each lane. It has
  none for a single line, so SSE2 and NEON change nothing in the first column.

This compares work, not time. An instruction of RVV can work on up to eight registers and then take
eight times as long. The estimates of sections 2 to 5 take that into account, but they exist for
RISC-V only. Comparing time needs boards.

## 7. How to measure again

`make bench` repeats the measurements of sections 1 to 4 and 6, in about an hour with three
processes. With `UPDATE=1` it copies the new numbers to `results/`. `make tables` then writes them
into the documents and names every sentence that has to be corrected. The plugin needs a QEMU that
was built with support for plugins ([plugins/](../plugins)).

```bash
make bench UPDATE=1
make tables
```

The timing simulation takes several hours and needs gem5:

```bash
GEM5=/path/to/gem5.opt python3 bench/gem5/run.py --update
```

[results/README.md](../results/README.md) says for each result file which program makes it.
