# Design

This document explains how the RISC-V Vector engine of pocketfft works and why it is built this way.
[performance-report.md](performance-report.md) has the numbers,
[correctness-report.md](correctness-report.md) the checks, and [integration.md](integration.md) says
how to use it.

## 1. Goals

* **Fast for whole calls.** What counts is a call of `numpy.fft`, `torch.fft` or `scipy.fft`, with
  its plan, its copies and its memory traffic, not a kernel alone.
* **One program for every processor.** Vectors of any length from 128 bits on, and processors
  without vectors.
* **Nothing changes for anyone else.** The interface stays. On other architectures the preprocessor
  produces upstream's text.
* **Results as accurate as upstream's.**
* **Maintainable.** The arithmetic of each complex radix is written once. C++11 and intrinsics, no
  kernels in assembly, no tricks for a single core.

What the callers do decides what has to be fast:

| caller | what one call does | what follows |
|:---|:---|:---|
| `numpy.fft` | makes a plan, uses it for the lines along one axis, throws it away | making the plan counts as much as the transform |
| `torch.fft`, `torch.stft` | the same for a whole tensor and all axes, mostly `float` | many short lines, often side by side in memory |
| `scipy.fft` up to 1.17 | keeps 16 plans; cosine and sine transforms, too | these need vectors as well |
| ITK | images, several threads | threads share a plan |

## 2. Words

| word | meaning |
|:---|:---|
| line | the numbers of one one-dimensional transform |
| plan | what is calculated once for a length: its factors and its tables |
| pass | one step of a mixed-radix transform; its radix is a factor of the length |
| butterfly | the arithmetic of a pass: a short transform of `ip` numbers, its legs |
| twiddle factor | the root of unity by which an output of a butterfly is multiplied |
| lane | one element of a vector register |
| lock step | several lines are transformed together, each in a lane of its own |
| row | element number k of all lines that are transformed in lock step |
| group, strip | the lines of an array, or of a matrix, that are transformed together |
| split, interleaved | real and imaginary parts in separate arrays, or alternating as in `std::complex` |

## 3. Structure

`pocketfft_hdronly.h` is upstream's header with a few hooks (`#ifdef POCKETFFT_RVV`). It includes
the engine, `pocketfft_rvv.h` with these files, from the inside to the outside:

| file in `pocketfft_rvv/` | content |
|:---|:---|
| `config.h`, `cpu.h` | how the engine is compiled; whether the processor can run it |
| `vectors.h`, `constants.h`, `tuning.h` | operations on registers; constants; every number that chooses an algorithm |
| `access.h`, `butterflies.h` | where a butterfly reads, writes and finds its twiddle factors; the butterflies |
| `roots.h`, `memory.h`, `made_on_first_use.h` | roots of unity and tables; scratch memory; parts of a plan that only some calls need |
| `passes.h`, `rows.h` | the passes over one line, and over several lines in lock step |
| `radices.h`, `complex_passes.h`, `stockham.h`, `four_step.h`, `complex_lock_step.h`, `complex_plan.h` | complex transforms made of passes: one line, a long line as a matrix, several lines |
| `bluestein.h`, `prime.h`, `complex_line.h`, `complex_transform.h` | lengths with a large prime factor; the choice between the algorithms; what the class `pocketfft_c` holds |
| `real_even.h`, `real_odd.h`, `real_passes.h`, `real_line.h`, `real_transform.h` | real transforms; what the class `pocketfft_r` holds |
| `arrays.h`, `array_lines.h`, `array_rows.h`, `nd_complex.h`, `nd_real.h`, `nd_cosine.h`, `entry.h` | the lines and rows of an array; all transforms along one axis; the functions that the hooks call |

A butterfly is arithmetic on vectors and nothing else. It asks its context for leg j and hands leg j
back. The context knows the layout of the memory and the twiddle factors. All combinations are
resolved at compile time, so one source serves single lines, rows, split and interleaved data. There
is only a forward transform. The backward one exchanges real and imaginary parts at both ends, or
writes element k of the result to place n-k.

Two hooks have nothing to do with vectors and work on every architecture: a program can bring its
own threads and its own store of plans ([integration.md](integration.md), section 7).

## 4. One line

**Two formats.** The caller's numbers are interleaved. Reading them with a segment load costs up to
3.3 times as much as two plain loads, depending on the core. So only the first pass reads
interleaved numbers, and only the last one writes them. In between, all passes work on split arrays
with plain loads and stores.

**Stockham's order.** Every pass reads one array and writes another, and the result comes out in
natural order. From the second pass on, the lanes run over butterflies with the same twiddle factor,
which stays in scalar registers. In the first pass this inner loop has length one, and in the second
one it may still be much shorter than a vector. There the lanes run over the twiddle factors
instead, which takes strided loads or stores. No step has to move elements within a register.

**Order of the radices.** 8 and 4 first, then odd primes from the largest to the smallest, a single
2 last. A 2 at the beginning would leave the second pass only two lanes.

**Register groups.** Between the first and the last pass, radices 2, 3 and 4 use groups of two
registers. The other radices need the registers for themselves. A loop whose elements fit one
register uses one, because on most cores the price of a group does not depend on how full it is.

## 5. Long lines

From 128 KiB on, a line and its scratch arrays do not fit a small L2 cache, and every pass moves
everything through main memory. Such a line is transformed as a matrix with up to √n rows: first its
columns in lock step, then a multiplication by twiddle factors, then its rows. So in principle the
data crosses the memory bus twice, whatever the number of passes is. (The length needs four radices
for this, two for each side of the matrix.)

How the matrix is stored between the two steps determines the speed. In a plain matrix, the rows
that are transformed together would be spread over addresses √n elements apart. For powers of two
these compete for a few places in the cache, and they are hard to prefetch. So the first step writes
the matrix in the order in which the second one reads it, from front to back, one strip of rows
after the other. A strip is 512 bytes wide. (Some of the shortest of these lines use 256 bytes, so
that everything still fits an L2 cache of 512 KiB.)

## 6. Several lines

With one lane per line, a transform needs neither permutations nor tables with an entry for each
lane. With many lines, nearly every vector is full from the first pass to the last.

* **Format.** In scratch memory a row is a vector of real parts, a vector of imaginary parts, the
  next vector of real parts, and so on. So both parts of a number lie close together.
* **Order.** In place and depth first: after the first pass, the blocks are finished one after the
  other, so that the later passes stay in the L1 cache. The last pass writes every output directly to
  its place, so there is no separate reordering.
* **Width.** A group of columns fills 256 bytes of a row, and 512 bytes if there are more than 256
  rows. So a cache line or a page is visited once and used completely. In a simulation, exactly 256
  rows are faster with 256 bytes on a core that works out of order, and with 512 bytes on one that
  works in order; fewer rows are up to 22 % faster with 512 bytes on both. Above 4,096 rows a group
  is narrower, because its scratch memory is limited to 2 MiB, but it always fills a cache line.

Lines that lie side by side, as columns do, are done this way if they fill more than half a vector.
Transforms that gain less from it, such as those of real lines of odd length, need at least four
lines. Lines that lie one after the other have to be transposed on the way in and out. This pays for
short ones; long ones fill the vectors by themselves. The limits are in `tuning.h`. A pass with a
prime factor p costs O(p) per element. So lengths with a prime factor above 128 are done line by
line, unless passes are the best way for a single complex line, too.

NumPy hands over several lines at once only if there are at least `VLEN<T>::val` of them and this
constant is not 1. Upstream's header says 1 where it has no vector code; the engine says 8.

## 7. Real numbers

* **Even length.** The line is read as n/2 complex numbers. One more pass over the spectrum
  separates the transforms of the even and the odd elements and combines them.
* **Odd length.** One pass over the real numbers with the largest prime factor p yields p transforms
  of length n/p. The spectrum of a real line repeats itself, so only (p+1)/2 of them are calculated,
  in lock step.
* **Up to five points.** A single line is calculated with formulas, without vectors.
* **Cosine, sine and Hartley transforms.** Each is a real or complex transform between two
  rearrangements. Element k of the spectrum becomes two real numbers, each a sum of its real and
  imaginary part with two factors. In lock step, the last step of the real transform writes through
  such a description, so there is no extra pass over the data.

## 8. Large prime factors

There are three ways:

* **Sums.** A prime length up to 180 (real numbers: 249) leaves the passes nothing to vectorize if
  there is only one line. The definition is evaluated instead, as a product of a matrix and a vector
  with the lanes along the outputs. If inputs and outputs are numbered by the powers of a generator
  (Rader's order), every row of the matrix is a stretch of one short table. So all loads are
  consecutive.
* **Passes.** A butterfly for any odd radix, with O(p) operations per element.
* **Bluestein's algorithm** turns the transform into a convolution of a convenient length.

Short primes use sums. For other lengths with a prime factor above 11, the engine estimates the
cycles of the last two ways and takes the cheaper one.

The sum of all elements is made of partial sums of 16 pairs. One running sum of similar numbers
would collect rounding errors of one sign.

## 9. Plans

A plan is made for almost every call, so its tables are calculated with vectors as well. Sines and
cosines come from polynomials for one octant with an argument in double-double precision; symmetry
gives the rest. The table of a pass is a product of two much shorter ones, one complex
multiplication per entry.

Tables consist of chunks of 1,024 bits, whatever the length of a vector is. A plan made on one core
therefore works on any other one, which matters for processors with two kinds of cores.

## 10. Memory and threads

* The scratch arrays of a line start 1 KiB apart modulo 4 KiB. Otherwise the real and imaginary
  parts of input and output would compete for the same places in the cache.
* Up to 4 KiB of scratch memory are on the stack. For more, each thread keeps one block of up to 1
  MiB, because the system would map and clear the pages again for every call.
* A plan has no scratch memory, so threads can share it. Parts of a plan that only some calls need
  are made by the first thread that needs them.
* The groups of lines are the same for any number of threads, and so are the results, bit for bit.
  The exception is an array with fewer vectors of lines than threads.

## 11. One program for all processors

* A file compiled for `rv64gc`, as most Linux distributions do it, gets the engine through
  `__attribute__((target("arch=+v")))`. The kernel says through `AT_HWCAP` whether the process may
  use vectors. Some kernels also report the draft version 0.7.1 of the extension; one `vsetvli`
  tells it apart.
* GCC does not inline a function without V into one with it. So every helper that vector code calls
  has the attribute, too. `tests/run.py inlining` looks for calls that were missed.
* GCC 14 moves all loads of a butterfly to its beginning and all stores to its end, and then runs
  out of registers. An empty `asm` statement after each of them keeps the order.
* The linker keeps one copy of an inline function, even if files were compiled with different
  options. So the engine is in an inline namespace whose name contains its version and all options
  that change a plan or a shared function.

## 12. How decisions are made

No RISC-V board was available. A QEMU plugin adds up the published cost of each vector instruction
on four cores and simulates their caches ([plugins/](../plugins)). The model has no latencies, and
its main number assumes that instructions do not overlap. For cases that depend on memory, a timing
simulation with gem5 is the second opinion. Section 1 of the performance report says how far these
estimates can be trusted. All numbers that they led to are in `tuning.h`, and
[hardware-run-guide.md](hardware-run-guide.md) says how to check the most important ones on a board.

Counting instructions instead is misleading. One core executes a segment load as fast as two plain
loads, another one takes three times as long, and neither count shows a cache miss.

## 13. What was left out

| idea | reason |
|:---|:---|
| permutations and transposes in registers | slow on some cores, and not needed in this order of loops |
| Rader's algorithm with a fast convolution | where a convolution pays, Bluestein's algorithm works for all lengths |
| radix 16, larger register groups | not enough registers, or no gain in the estimates |
| prefetching, non-temporal hints, assembly | tied to one core |
| fixed vector lengths (`-mrvv-vector-bits`) | one program has to serve all processors |
| wider groups for arrays of up to 256 rows | faster in the simulation, except for 256 rows on a core that works out of order; a question for a board |
| `long double` | there are no vector instructions for it |
| half precision | upstream does not support it |
