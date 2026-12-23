# Design of the RVV engine

| | |
|:---|:---|
| Status | third round, 2026-12-23 |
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
| `numpy.fft`, many lines or another axis | one call for all lines if there are at least `VLEN<T>::val` of them, else line by line | the header decides which way NumPy goes |
| `torch.fft`, also `torch.stft` | one call with the whole tensor and all axes, mostly `float`, never in place | lines side by side in memory; often short (images of 14 x 14 or 32 x 32 patches) or a few hundred points (audio) |
| `scipy.fft` up to 1.17 | the same with a cache of 16 plans; cosine and sine transforms as well | 1.18 changed to another library, but current distributions ship 1.11 to 1.17 |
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
| the LMUL depended on the radix alone, and first passes could run with one element per vector | short transforms (8 to 64 points) slower than scalar code; wider vectors made them slower still | lanes run along the longer loop, segment accesses at LMUL 1 (section 4) |
| twiddle factors by a scalar recurrence or a table per radix | most of the time of a NumPy call of a short or medium line | vectorized roots of unity, tables as products of two short ones (section 9) |
| short prime lengths by O(p^2) scalar passes or by Bluestein's algorithm | one line of 61 or 251 points gained little or nothing from vectors | sums in Rader's order (section 7) |
| cosine, sine and Hartley transforms used the scalar templates | slower than upstream, which transforms several lines at once | lines in lock step for all of them (section 8) |
| a header switch kept NumPy from calling the array functions at all | improvements there would not have reached NumPy | `VLEN<T>::val` = 8 (section 5) |
| `r2c` and `c2r` of `long double` returned garbage | the header sent a type without RVV code into the RVV functions | overloads for the supported types only; tested |
| GCC: the attribute that keeps it from spilling was on wrappers, not on the functions with the loops | GCC's code slower than clang's | on every function with vector code |
| the end of a transform copied or scaled the whole line in an extra pass; the scratch memory of long lines was mapped anew for every call | one more pass over the data at half of the lengths; page faults in every call | the last pass writes the result, scaled, where it belongs; section 10 |

Nothing exotic had to be removed. The former engine was plain, but it was optimized for the wrong measure. How much each change gains is in
`docs/performance-report.md`.

## 3. Structure

```
nd_any, nd_r2c, nd_c2r            hooks called by general_nd, general_r2c, general_c2r
c2c_lines, r2c_lines,             the arrays of these four transforms, in lock step or line by line
c2r_lines, dct_lines
side_by_side, ..._job             all transforms with real results in lock step: DCT and DST 1 to 4, Hartley, FFTPACK's order
line_groups, line_pair            which lines of an array to transform together, by which thread, from where to where
plan_c, plan_r                    what the classes pocketfft_c and pocketfft_r hold (NumPy calls their exec() directly)
evenplan, oddplan                 real transforms
cline                             a complex line of any length:  cplan, prime_line or bluestein
cplan                             mixed-radix complex transform: one line, lines in lock step, one long line as a matrix
prime_line, bluestein             short prime lengths; lengths with a large prime factor
bf2 bf3 bf4 bf5 bf7 bf8 bf11 bfg  butterflies, one source for every use; bfg: any other odd radix
in_unit, in_seg, ... tw_vec, ...  where a butterfly reads, writes and finds its twiddle factors
traits<T, LMUL>                   the vector instructions
```

A butterfly is written once, as arithmetic on vectors. It asks its context for leg `j` and hands leg `j` back. The context knows the
memory layout and the twiddle factors:

* `in_unit`, `out_unit`: real and imaginary parts in separate arrays, consecutive lanes;
* `in_strided`, `out_strided`: the same with a distance between the lanes;
* `in_seg`, `out_seg`: interleaved complex numbers (segment instructions);
* `tw_none`, `tw_reg` (one twiddle factor for all lanes, in scalar registers), `tw_vec` (one per lane, from a table).

All combinations are resolved at compile time. Only the forward transform exists: the backward one is the forward one with real and
imaginary parts exchanged on both sides, which costs nothing where they are separate.

## 4. One line

**Stockham's order.** Pass `q` with radix `ip` has `l1` = product of the radices before it and `ido` = n / (l1 ip). It reads leg `j` at
`k + l1 (i + ido j)` and writes it to `k + l1 (j + ip i)`. Twiddle factors depend on `i` and `j` only. From the second pass on, the lanes run
along `k`: consecutive elements, all with the same twiddle factor, which stays in scalar registers. So the inner loops consist of
`vle`, `vse` and arithmetic. No permutation instruction occurs anywhere.

**Two formats.** The first pass reads the caller's interleaved numbers with `vlseg2` and writes separate arrays; the last pass writes
interleaved numbers with `vsseg2`, multiplied by the caller's factor if there is one. In between there are separate arrays.

**Which loop to vectorize.** In the first pass `l1` = 1 and the lanes must run along `i` (strided stores). In the second pass `l1` may still
be shorter than a vector. `lanes_along_i` compares the number of vectors both ways, weighted with the price of strided accesses.

**Order of the radices.** 8 and 4 first, then odd primes from the largest to the smallest, a single 2 last. The second pass then has as many
lanes as possible.

**LMUL.** Radices 2, 3 and 4 use groups of two registers, the others need the registers for themselves. The first and the last pass
use single registers: several cores charge segment accesses more than in proportion to LMUL, and a group with few active lanes costs as
much as a full one.

**Long lines.** From 64 KiB per array of parts on (8,192 `double`, 16,384 `float` points) a line and its scratch arrays do not fit an L2 cache of
512 KiB, and every pass moves everything through main memory. `line_as_matrix` treats the line as a matrix with about sqrt(n) rows: it transforms
the columns in lock step (section 5), multiplies by twiddle factors, and transforms the rows, whose results are the columns of the
output. The data crosses the memory bus twice instead of once per pass. This is the classical four-step algorithm; its building
blocks are the ones that arrays need anyway.

## 5. Lines in lock step

If several lines are to be transformed, one lane per line needs neither shuffles nor twiddle tables with an entry per lane, and every vector is
full from the first pass to the last.

**Format.** A *row* holds element `m` of all lines. In scratch memory a row is a vector of real parts, a vector of imaginary parts, the
next vector of real parts, and so on, so that both parts of a lane share a page and mostly a cache line pair.

**Order.** Decimation in frequency, in place, depth first (`rows_rest`): after the first pass over all rows, the `ip` blocks are finished one after
the other. A block that fits the L1 cache stays there until it is done. The result would be in digit-reversed order; the last pass writes its
outputs directly to their places in the output array, so there is no separate reordering.

**How many lines at a time.** `group_size`: as many as fill 256 bytes of a row, so that a visit to a cache line or page is used completely, but at most
256 KiB of scratch memory. When rows are a multiple of 4 KiB apart, all elements of a column compete for the same few cache lines; a
narrow group would load every line several times.

**When.** `line_pair::lock_step` decides:

* lines side by side (columns): if they fill more than half a vector;
* lines one after the other: they have to be transposed on the way in and out. This pays for short lines, if there are many. For complex transforms
  up to 4 vectors long: from 2 vectors of lines on. For real transforms up to 64 points and for cosine, sine and Hartley transforms up to 128: from 8 lines or a
  vector of lines on, whichever is more. Beyond that the group leaves the L1 cache and single lines win.

**Threads.** The groups are the same for all threads; a thread that has only a part of one transforms its lines the way the whole group would be. So the result does not
depend on the number of threads, down to the last bit, with one exception: if there are fewer vectors of lines than threads, each line is
transformed by itself, because that keeps all threads busy.

**NumPy.** `numpy.fft` calls `pocketfft::c2c` for all lines at once only if there are at least `VLEN<T>::val` of them. The constant is 1 where the
header has no vector code, which is what rounds 1 and 2 reported. It is 8 now: with 8 rows and more, one call is as fast as separate ones or faster. The
number of threads that the header chooses does not change.

## 6. Real transforms

**Even length.** The line is read as n/2 complex numbers; one more pass over the spectrum (`half_post`, `half_pre`) separates the transforms of the
even and the odd elements and combines them. This replaces a second set of butterflies for real data and works for lines and for rows
alike.

**Odd length.** One real pass with the largest prime factor `p` yields `p` sub-transforms of length n/p. The spectrum of a real line repeats itself, so only
(p + 1)/2 of them are calculated, as ordinary complex transforms that run in lock step. The way back is the mirror image.

**Prime length.** See the next section.

## 7. Lengths with a large prime factor

There are three ways, and `cline::best` picks one from the length alone:

* **Passes.** `bfg` handles any odd radix with O(p) operations per element.
* **Sums.** A prime length below 180 (real transforms: below 250) leaves the passes nothing to vectorize if there is only one line. `prime_line` evaluates the
  definition instead: X[k] is a sum over j of x[j] and x[n-j] times cos(2 pi jk/n) and sin(2 pi jk/n), a matrix times a vector, with the lanes
  along k. Rader's trick is to number j and k by the powers of a generator g: j = g^a, k = g^b. Then jk = g^(a+b), so row a of the matrix is the stretch of one short
  table that begins at entry a. All loads are consecutive, the table has 2 (n - 1) numbers instead of n^2/2, and nothing has to be permuted
  inside the loop. This is O(n^2), but with one multiply-add per term and full vectors.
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

Single lines use upstream's code around the new real transform.

## 9. Plans

NumPy and PyTorch make a plan for every call. Its cost is the calculation of twiddle factors:

* `roots` evaluates sine and cosine for one octant with the polynomials of fdlibm and an argument in double-double arithmetic, vectorized; symmetry gives the
  rest. Compared with `long double` the errors are at most 0.7 units in the last place of a number between 1/2 and 1 (`tests/long_check.cpp`).
* `root_rows`: the table of a pass has the entries exp(2 pi i j k / n). For k = C q + r this is a product of two entries of much shorter tables, calculated in double
  precision with one complex multiplication per entry (errors at most 1.8 units for `double`, 0.5 for `float`).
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

* A translation unit compiled with V uses the engine directly. One compiled for `rv64gc`, the baseline of most distributions, gets the engine through
  `__attribute__((target("arch=+v")))` and asks `getauxval(AT_HWCAP)` once. Every way into the namespace `rvv` passes this check.
* All loops use `vsetvl`. Nothing depends on the vector length being a constant, nor on `vsetvl` returning the maximum before the end of a loop.
* GCC 14 schedules all loads of a butterfly to its beginning and then spills registers. `POCKETFFT_RVV_ENTRY` switches this scheduling pass off for the functions with vector
  code. The attribute has no effect on the caller's code.
* The header is included by `pocketfft_hdronly.h` twice: first for the system headers and the decision (outside of all namespaces), later for the code.

## 12. How the decisions were made, and how far to trust them

`plugins/rvvcost.c` watches a program under QEMU and adds up the published reciprocal throughput of each vector instruction (rvv-bench; per LMUL, element width and vector
length) on four cores, an assumed cost of the scalar instructions, and the misses in simulated L1, L2 and address translation caches. Warnings:

* The model has no latencies, and its main number assumes that instructions do not overlap. A second number is the lower bound if all units overlap perfectly. For
  memory-bound cases a gem5 simulation served as a second opinion (`docs/performance-report.md`).
* Indexed loads have no published cost; the engine uses none.
* Measurements on real chips (arXiv 2612.15532, figure 2) show that separate arrays instead of segment accesses gain nothing on SpacemiT X60 and X100 (0.92 to 1.04), but
  1.04 to 1.5 on C920v2 and 1.2 to 1.6 on a core with 1024-bit vectors. The model expects 1.1 to 1.25 on the first two. What it says about the order of the loops,
  lock step, plans and memory traffic does not depend on this.

## 13. What was left alone, and why

| | reason |
|:---|:---|
| permutations (`vrgather`, `vslide`), transposes in registers | slow on several cores (rvv-bench: `vrgather.vv` on one register of bytes takes 4 cycles on X60, 64 on A100, 68 on X280), and not needed in this order of loops |
| Rader's algorithm with a fast convolution | only its order of the elements is used; at lengths where a convolution pays, Bluestein's works for all of them |
| lengths of one or two points | the call costs more than the arithmetic |
| radix 16, split radix, LMUL 4 and 8 | not enough registers, or no gain in the model on any two cores |
| prefetching, non-temporal hints, assembly | tied to one core |
| fixed vector lengths (`-mrvv-vector-bits`) | one binary has to serve all processors |
| `long double`, half precision | rare; the first one has no vector instructions, the second one is not supported by upstream |

## 14. For upstream

The change to `pocketfft_hdronly.h` is a set of `#ifdef POCKETFFT_RVV` hooks; all other architectures compile to the same code as before. The engine needs C++11, no library
and no build option. `dist/pocketfft_hdronly_rvv.h` is the same in one file.
