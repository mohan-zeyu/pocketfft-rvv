# Design of the RVV engine

| | |
|:---|:---|
| Status | third round, 2026-12-24 |
| Code | `pocketfft_rvv.h` (the engine), hooks in `pocketfft_hdronly.h` (upstream `4d865cb`; the difference is `dist/pocketfft_hdronly.rvv.patch`) |
| Replaces | the engine of rounds 1 and 2; its design document, reports and measurements are kept in `docs/rounds-1-2/` and `results/rounds-1-2/` |
| Companions | `docs/performance-report.md` (numbers), `docs/correctness-report.md` (checks), `docs/integration.md` (how NumPy, PyTorch, SciPy and ITK reach this code), `docs/hardware-run-guide.md` (measuring on a board), `docs/related-work.md` |

No board was available. Speed is estimated with a cost model built from published measurements of four cores, and checked with a
timing simulator for the cases that depend on memory. Section 12 says how far these estimates can be trusted.

## 1. What has to be fast

The engine is designed for the calls that programs make, not for a kernel in isolation:

| caller | what one call does | what follows from it |
|:---|:---|:---|
| `numpy.fft.fft(x)`, one line | builds a plan, transforms one line in place, throws the plan away | making the plan counts as much as the transform |
| `numpy.fft`, many lines or another axis | a plan and one call for all lines along the innermost of the other axes if there are at least `VLEN<T>::val` of them, else line by line; so 300 lines of an array of 100 x 64 x 3 come three at a time | the header decides which way NumPy goes |
| `torch.fft`, also `torch.stft` | one call with the whole tensor and all axes, mostly `float`, never in place | lines side by side in memory; often short (images of 14 x 14 or 32 x 32 patches) or a few hundred points (audio) |
| `scipy.fft` up to 1.17 | the same with a cache of 16 plans; cosine and sine transforms as well | 1.18 changed to another library, but distributions still ship older versions (Ubuntu 25.04: 1.14.1) |
| ITK | images, all axes, several threads | a plan must be usable by several threads at once |

## 2. What was wrong with the engine of rounds 1 and 2

It vectorized the passes of one line, was correct for `float` and `double`, and was tuned by counting instructions under QEMU. An
instruction count hides what an instruction costs. In the published measurements (`plugins/costs/`) a segment load of two registers of
`double` takes 1.0 (C920v2) to 3.3 times (X100) as long as two plain loads, a segment store 1.1 (X60) to 2.6 times (C920v2) as long as two
plain stores. It hides memory traffic as well. With costs attached, and with the calls of section 1 instead of single long lines, these
flaws appeared:

| flaw | effect | now |
|:---|:---|:---|
| every pass read and wrote interleaved complex numbers with segment instructions | the dearest memory instructions of the vector extension in every pass | separate arrays between the passes; segment accesses only at the two ends (section 4) |
| lines of an array were transformed one by one, columns copied out and back in scalar code | columns took a multiple of the time and of the memory traffic they need | lines side by side in lock step (section 5) |
| the LMUL depended on the radix alone, and first passes could run with one element per vector | short transforms (8 and 16 points, some of 64) slower than scalar code; with wider vectors those of 16 points were slower still | lanes run along the longer loop, segment accesses at LMUL 1 (section 4) |
| twiddle factors by a scalar recurrence or a table per radix | most of the time of a NumPy call of a short or medium line | vectorized roots of unity, tables as products of two short ones (section 9) |
| short prime lengths by O(p^2) scalar passes or by Bluestein's algorithm | one complex line of 61 points took 1.7 to 5.2 times as long as with scalar code, a real one 1.4 to 2.6 times; a complex one of 251 points gained on the X60 only | sums in Rader's order (section 7) |
| cosine, sine and Hartley transforms used the scalar templates | lines of up to 40 points took 1.05 to 2.3 times as long as with scalar code; lines of 256 points gained 21 to 31 % on the X60, but at most 6 % on the other cores, where some took up to 1.25 times as long | lines in lock step for all of them (section 8) |
| a header switch kept NumPy from calling the array functions at all | improvements there would not have reached NumPy | `VLEN<T>::val` = 8 (section 5) |
| `r2c` and `c2r` of `long double` returned garbage | the header sent a type without RVV code into the RVV functions | overloads for the supported types only; tested |
| the end of a transform copied or scaled the whole line in an extra pass; the scratch memory of long lines was mapped anew for every call | one more pass over the data at half of the lengths; page faults in every call | the last pass writes the result, scaled, where it belongs; section 10 |

Nothing exotic had to be removed. The former engine was plain, but it was optimized for the wrong measure. What all changes gain together is in
`docs/performance-report.md`; its section 8 shows single steps for long lines and for columns.

## 3. Structure

```
nd_any, nd_r2c, nd_c2r            hooks called by general_nd, general_r2c, general_c2r
c2c_lines, r2c_lines, c2r_lines,  the arrays of these transforms, in lock step or line by line; dct_lines: types 2 and 3, dct4_lines: type 4
dct_lines, dct4_lines             of even length
side_by_side, ..._job             all transforms with real results in lock step: DCT and DST 1 to 4, Hartley, FFTPACK's order
line_groups, line_pair            which lines of an array to transform together, by which thread, from where to where
plan_c, plan_r                    what the classes pocketfft_c and pocketfft_r hold (NumPy calls their exec() directly)
evenplan, oddplan                 real transforms
cline                             a complex line of any length:  cplan, prime_line or bluestein
cplan                             mixed-radix complex transform: one line, lines in lock step, one long line as a matrix
prime_line, bluestein             short prime lengths; lengths with a large prime factor
bf2 bf3 bf4 bf5 bf7 bf8 bf11 bfg  butterflies, one source for every complex pass; bfg: any other odd radix
rf3 rf5 rf7 rfg                   the same for the real pass of odd lengths (section 6), one source for one line and for rows
in_unit, in_seg, ... tw_vec, ...  where a butterfly reads, writes and finds its twiddle factors
traits<T, LMUL>                   the vector instructions
```

A butterfly is written once, as arithmetic on vectors. It asks its context for leg `j` and hands leg `j` back. The context knows the
memory layout and the twiddle factors:

* `in_unit`, `out_unit`: real and imaginary parts in separate arrays, consecutive lanes;
* `in_strided`, `out_strided`: the same with a distance between the lanes;
* `in_seg`, `out_seg`: interleaved complex numbers (segment instructions);
* `tw_none`, `tw_reg` (one twiddle factor for all lanes, in scalar registers), `tw_vec` (one per lane, from a table).

All combinations are resolved at compile time. Only the forward transform exists. The backward one is the forward one with real and
imaginary parts exchanged on both sides, which costs nothing where they are separate, or the forward one with element k written to place n - k: so in the sums of
section 7, and for interleaved results of lines in lock step and of the matrix algorithm.

## 4. One line

**Stockham's order.** Pass `q` with radix `ip` has `l1` = product of the radices before it and `ido` = n / (l1 ip). It reads leg `j` at
`k + l1 (i + ido j)` and writes it to `k + l1 (j + ip i)`. Twiddle factors depend on `i` and `j` only. From the second pass on, the lanes run
along `k`: consecutive elements, all with the same twiddle factor, which stays in scalar registers. So the inner loops consist of
`vle`, `vse` and arithmetic. No permutation instruction occurs anywhere.

**Two formats.** The first pass reads the caller's interleaved numbers with `vlseg2` and writes separate arrays; the last pass writes
interleaved numbers with `vsseg2`, multiplied by the caller's factor if there is one. In between there are separate arrays.

**Which loop to vectorize.** In the first pass `l1` = 1 and the lanes must run along `i` (strided stores). In the second pass `l1` may still
be shorter than a vector. `lanes_along_i` compares the number of vectors both ways, weighted with the price of strided accesses.

**Order of the radices.** 8 and 4 first, then odd primes from the largest to the smallest, a single 2 last. The second pass then has eight or
four lanes for lengths divisible by 4 and as many as the largest prime factor for the others; a radix 2 at the beginning would leave it two.

**LMUL.** Radices 2, 3 and 4 use groups of two registers, the others need the registers for themselves. The first and the last pass
use single registers: several cores charge segment accesses more than in proportion to LMUL. On three of the four cores a group costs
the same however few of its lanes are active, so a loop whose lanes all fit one register uses one (`one_register`).

**Long lines.** From 64 KiB per array of parts on (8,192 `double`, 16,384 `float` points) a line and its scratch arrays do not fit an L2 cache of
512 KiB, and every pass moves everything through main memory. `line_as_matrix` treats the line as a matrix with about sqrt(n) rows: it transforms
the columns in lock step (section 5), multiplies by twiddle factors, and transforms the rows, whose results are the columns of the
output. The data crosses the memory bus twice instead of once per pass. This is the classical four-step algorithm; its building
blocks are the ones that arrays need anyway. The number of rows is the largest product of the line's radices up to sqrt(n) (`split`): the closer the
matrix is to a square, the less scratch memory the longer of its two sides needs, and the number of passes stays the same. 100,000 points become 200 x 500.

What makes it fast is the way the matrix is stored between the two steps, and the width of its strips. As a plain matrix, the rows that are transformed together would be spread over addresses `n1` elements
apart. For powers of two these compete for a few sets of the cache, and they are hard to prefetch: on the simulated in-order core with prefetching, the
algorithm was then slower than the second round's passes from 65,536 points on, because those read memory from one end to the other. So the first step stores the matrix the way the second
one reads it, front to back: a block for every strip of rows. That gains 2 to 13 % there, and strips of rows and columns that are 512 instead of 256 bytes of complex numbers wide another 12 to 37 % (`docs/performance-report.md`, section 8). Only the shortest of these lines (up to about
11,000 `double` or 22,000 `float` points) may have strips of 256 bytes: they fit an L2 cache of 512 KiB with all they need, and wider strips must not change that. So the scratch
memory of a strip is limited to 64 KiB here, which gives 8,192 `double` wide strips and 16,384 `float` narrow ones.

## 5. Lines in lock step

If several lines are to be transformed, one lane per line needs neither shuffles nor twiddle tables with an entry per lane, and every vector is
full from the first pass to the last.

**Format.** A *row* holds element `m` of all lines. In scratch memory a row is a vector of real parts, a vector of imaginary parts, the
next vector of real parts, and so on, so that both parts of a lane share a page and mostly a cache line pair.

**Order.** Decimation in frequency, in place, depth first (`rows_rest`): after the first pass over all rows, the `ip` blocks are finished one after
the other. A block that fits the L1 cache stays there until it is done. The result would be in digit-reversed order; the last pass writes its
outputs directly to their places in the output array, so there is no separate reordering. A length with a single pass (8 or any
smaller radix, a prime) goes directly from the input to the output array.

**How many lines at a time.** `group_size`: columns fill 256 bytes of a row, so that a visit to a cache line or page is used completely. When rows are a multiple of
4 KiB apart, all elements of a column compete for the same few cache lines; a narrow group would load every line several times. From 257 rows on, the scratch memory of
such a group does not fit an L1 cache of 64 KiB, and then twice the width costs nothing there but halves the visits: 512 bytes. From about 1,000 rows on, such a group does not
fit the L2 cache of a small core either. On cores that prefetch it still pays, because of the depth-first order: only the first pass goes through all rows, and the
blocks after it fit again. The limit is 2 MiB of scratch memory, that is 4,096 rows; more rows get less of the width, but always a cache line or a vector.
If the lines lie one after the other, the limit is 32 KiB: the L1 cache then has to hold the group's part of the array as well.

**When.** `line_pair::lock_step` decides:

* lines side by side (columns): if they fill more than half a vector. Lengths with a prime factor above 128 are the exception, however the lines lie: a pass in lock step costs O(p) per element, so these are done line by line (`rows_max_factor`), except for complex
  transforms whose single line uses passes anyway. Real transforms of odd length and cosine and sine transforms of types 2 and 3 gain less from
  lock step and need at least four lines;
* lines one after the other: they have to be transposed on the way in and out. This pays for short lines, if there are enough of them. Long lines fill the vectors by
  themselves, a group of them leaves the L1 cache, and a vector of lines that is half empty costs as much as a full one. The limits are 8 vectors for complex
  transforms, 28 vectors or 64 points for real ones, 1 KiB for cosine, sine and Hartley transforms (type 4 of even length: 512 bytes). Complex lines need two vectors of
  lines. The others need one vector of lines, or two if they are longer than 8 vectors, and in any case at least 8 lines; if they are longer than 8 vectors, they must also fill the vectors to more than three quarters, so that with vectors of four lanes
  9 rows of 100 points are done one by one, not as three vectors. Real transforms and cosine transforms of types 2 and 3 of a prime length that are sums (section 7) are
  never transposed. Where scalar code still has a part in the transform of a single line (type 1, type 4 of odd length, Hartley, FFTPACK's order), one vector of lines is
  enough for all lengths, however full the next one is. These limits were found by running both ways through the cost model, with and without a price for cache misses, for 8
  to 64 lines of 8 to 400 points.

**One by one.** Lines that are not consecutive go through a buffer. Neighbours share their cache lines, so a cache line full of them is copied at a time, one vector of each in turn. This
is the way of `torch.istft`, whose spectra lie side by side while the frames do not. A `complex<float>` is moved as one 64-bit element if the addresses allow it.

**Threads.** The groups are the same for all threads; a thread that has only a part of one transforms its lines the way the whole group would be. So the result does not
depend on the number of threads, down to the last bit, with one exception: if there are fewer vectors of lines than threads. Then every thread takes its
share of the lines, and transforms them in lock step if they lie side by side and fill more than half a vector, otherwise one by one. That keeps all threads busy.

**NumPy.** `numpy.fft` calls `pocketfft::c2c` for all lines at once only if there are at least `VLEN<T>::val` of them. The constant is 1 where the
header has no vector code, which is what rounds 1 and 2 reported. It is 8 now. In the estimates, one call for 1,000 rows of 8 or 16 points takes 0.33 to 0.82 times as long as separate ones with one plan (extrapolated from the
calls for one and for four rows), for 16 rows of 16 points 0.93 to 1.04 times, and for exactly 8 rows of 8 points 0.93 to 1.24 times. The clear losers are 8 real rows of two to five points, because the call itself
costs more than their transforms. The number of threads that the header chooses does not change.

## 6. Real transforms

**Even length.** The line is read as n/2 complex numbers; one more pass over the spectrum (`half_post`, `half_pre`) separates the transforms of the
even and the odd elements and combines them. This replaces a second set of butterflies for real data and works for lines and for rows
alike.

**Odd length.** One real pass with the largest prime factor `p` yields `p` sub-transforms of length n/p. The spectrum of a real line repeats itself, so only
(p + 1)/2 of them are calculated, as ordinary complex transforms that run in lock step. The way back is the mirror image.

**Prime length.** See the next section.

**Up to five points.** Formulas without vectors: such a line has one or two complex numbers in its spectrum, and preparing vectors for them took longer than upstream's scalar code. Many
lines are done in lock step like all others.

## 7. Lengths with a large prime factor

There are three ways. `cline::best` picks one for complex lines, the constructor of `plan_r_fp` for real lines of odd length, both from the length, the number type and the vector length of the processor (so the last bits of a result can differ between processors
with different vectors):

* **Passes.** `bfg` handles any odd radix with O(p) operations per element.
* **Sums.** A prime length below 180 (real transforms: below 250) leaves the passes nothing to vectorize if there is only one line. `prime_line` evaluates the
  definition instead: X[k] is a sum over j of x[j] and x[n-j] times cos(2 pi jk/n) and sin(2 pi jk/n), a matrix times a vector, with the lanes
  along k. Rader's trick is to number j and k by the powers of a generator g: j = g^a, k = g^b. Then jk = g^(a+b), so row a of the matrix is the stretch of one short
  table that begins at entry a. All loads are consecutive, the table has 2 (n - 2) numbers instead of n^2/2, and nothing has to be permuted
  inside the loop. This is O(n^2), but with one multiply-add per term and full vectors. X[0], the sum of all elements, is added up in parts of 16
  pairs: one running sum of similar numbers would collect errors of the same sign. The pairs come in the order j = 1, 2, 3, ... there, not in that of the powers. That is the order of `bfg`,
  so that X[0] of a line has the same bits whether the line is alone or one of many. The last bit counts where such sums cancel later on: NumPy's own tests compare two orders of an array
  and allow less than one unit in the last place of them.
* **Bluestein's algorithm** turns the transform into a convolution of a length 2^a times 1, 3, 5, 9 or 15. The convolution stays in separate arrays from
  beginning to end.

The choice compares estimates of the passes and of the cheapest convolution. A plan is made for every NumPy call, so the comparison first tests whether any
convolution could win at all, which takes a few instructions.

## 8. Cosine, sine and Hartley transforms

Types 2 and 3 are real transforms of the reordered line (x0, x2, x4, ..., x5, x3, x1), followed by a rotation of the spectrum. In lock step the
rotation is part of the last step of the real transform, so it needs no extra pass over the data.

The other transforms with real results are a real or complex transform between two rearrangements of this kind: element k of the spectrum becomes two real numbers in two
rows, each a sum of its real and imaginary part with two factors. `pair_row` is that description, and the last step of the real transform writes through it. With it
each transform is a small function that says where the rows are (`dct1_job`, `dct4_odd_job`, `dct4_even`, `order_job`), and
all of them run in lock step.

Single lines of types 2 and 3, and of type 4 if the length is even, have vectorized rotations of their own (`dct_lines`, `dct4_lines`). The others use
upstream's code around the new real transform.

## 9. Plans

NumPy and PyTorch make a plan for every call. Its cost is the calculation of twiddle factors:

* `roots` evaluates sine and cosine for one octant with the polynomials of fdlibm and an argument in double-double arithmetic, vectorized; symmetry gives the
  rest. Compared with `long double` the errors are at most 0.7 units in the last place of a number between 1/2 and 1 (`tests/long_check.cpp`).
* `root_rows`: the table of a pass has the entries exp(2 pi i j k / n). For k = C q + r this is a product of two entries of much shorter tables, calculated in double
  precision with one complex multiplication per entry (errors at most 1.8 units for `double`, 0.5 for `float`; the same test fails above 4 and 1).
* Tables consist of chunks of 1024 bits, whatever the length of a vector is. A plan made on one core therefore works on any other. This matters for processors
  with two kinds of cores and for plan caches.

A plan for one line and one for many lines may differ (evenplan with or without the single-line part, Bluestein). The second one is made when it is needed
first, and published with a compare-exchange, because `exec` is `const` and several threads may use a plan at once.

## 10. Memory

* Scratch arrays of one line start 1 KiB apart modulo 4 KiB. The legs of a pass are often multiples of 4 KiB apart; without the offset the real and
  imaginary parts of input and output would all compete for the same cache set.
* Up to 4 KiB of scratch memory are on the stack. For more, a thread keeps one block of up to 1 MiB. glibc returns freed memory of this size to the system,
  and a transform would have its pages mapped and cleared again for every call.
* No scratch memory belongs to a plan.

## 11. One binary for all processors, two compilers

* A translation unit compiled with V needs no attribute. One compiled for `rv64gc`, the baseline of most distributions, gets the engine through
  `__attribute__((target("arch=+v")))`. On Linux both ask `getauxval(AT_HWCAP)` once. Every way into the namespace `rvv` passes this check. The kernels of some boards report V for the
  draft V 0.7.1, so one `vsetvli` finds out whether the processor accepts the settings of V 1.0, as dav1d and OpenBLAS do it.
* All loops use `vsetvl`. Nothing depends on the vector length being a constant, nor on `vsetvl` returning the maximum before the end of a loop.
* GCC does not inline a function without V into one with that attribute. So every helper that vector code calls has it, too (`POCKETFFT_RVV_INLINE`), even `least()`, which
  replaces `std::min()`. Otherwise each use would be a call with vector registers saved around it. `scripts/check_inlining.py` looks for such calls.
* GCC 14 schedules all loads of a butterfly to its beginning and all stores to its end, and then spills registers. That cost up to 30 % in radix 11, which needs nearly all of them, and
  up to 4 % in radix 7 and 8. An empty `asm` statement after each load and each store (`PFR_FENCE`) keeps them in place; the option `-fno-schedule-insns` gains nothing on top of it.
  Rounds 1 and 2 used the attribute `optimize`, which GCC's manual declares unsuitable for production code.
* One program may contain files compiled with different options. The linker keeps one copy of every inline function, so whatever changes a class or its meaning has to be in its name: the
  code is in an inline namespace such as `rvv5_dispatch`, whose name also says which of `POCKETFFT_NO_MULTITHREADING`, `POCKETFFT_THREAD_MAP`, `POCKETFFT_PTHREADS`,
  `POCKETFFT_USE_POSIX_MEMALIGN` and `POCKETFFT_NO_EXCEPTIONS` are set. Two libraries in one process, one with this header and one with upstream's, do not meet each other's code either.
* The header is included by `pocketfft_hdronly.h` twice: first for the system headers and the decision (outside of all namespaces), later for the code.

## 12. How the decisions were made, and how far to trust them

`plugins/rvvcost.c` watches a program under QEMU and adds up the published reciprocal throughput of each vector instruction (rvv-bench; per LMUL, element width and vector
length) on four cores, an assumed cost of the scalar instructions, and the misses in simulated L1, L2 and address translation caches. Warnings:

* The model has no latencies, and its main number assumes that instructions do not overlap. A second number is the lower bound if all units overlap perfectly. For
  memory-bound cases a gem5 simulation served as a second opinion (`docs/performance-report.md`).
* Indexed loads have no published cost; the engine uses none.
* Measurements on real chips (arXiv 2612.15532, figure 2) show that separate arrays instead of segment accesses gain nothing on SpacemiT X60 and X100 (0.92 to 1.04), gain
  1.04 to 1.5 on C920v2 and 1.2 to 1.6 on a core with 1024-bit vectors, and lose on SiFive X280 (0.77 to 0.97). The model expects 1.1 to 1.25 on the first two. What it says about the order of the loops,
  lock step, plans and memory traffic does not depend on this.
* The gains of single changes that this document names without a file in `results/` were measured on the way, against the version before the change, and were not kept.

## 13. What was left alone, and why

| | reason |
|:---|:---|
| permutations (`vrgather`, `vslide`), transposes in registers | slow on several cores (rvv-bench: `vrgather.vv` on one register of bytes takes 4 cycles on X60, 64 on A100, 68 on X280), and not needed in this order of loops |
| Rader's algorithm with a fast convolution | only its order of the elements is used; at lengths where a convolution pays, Bluestein's works for all of them |
| lengths of one or two points | the call costs more than the arithmetic |
| radix 16, split radix, LMUL 4 and 8 | not enough registers, or no gain in the model on any two cores |
| prefetching, non-temporal hints, assembly | tied to one core |
| fixed vector lengths (`-mrvv-vector-bits`) | one binary has to serve all processors |
| groups of columns that fill 512 bytes of a row for 256 rows and less, too | the best width depends on the core: in the timing simulation 256 x 256 `double` gain a quarter on the in-order core with prefetching and lose 14 to 24 % on out-of-order cores with 64 KiB of L1 cache; 64 to 200 rows gain 1 to 22 % on both (`results/gem5_width.csv`, `bench/gem5/wider.patch`). Something to try on a board |
| `long double`, half precision | rare; the first one has no vector instructions, the second one is not supported by upstream |

## 14. For upstream

The change to `pocketfft_hdronly.h` is a set of `#ifdef POCKETFFT_RVV` hooks. Without the engine the preprocessor produces upstream's text, apart from white space, on all other
architectures and on RISC-V with `POCKETFFT_NO_RVV`; `scripts/check_other_isa.sh` compares it. The engine needs C++11, no library and no build option. `dist/pocketfft_hdronly_rvv.h` is
the same in one file.
