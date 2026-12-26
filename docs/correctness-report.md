# Correctness report

The results of the engine agree with NumPy, FFTW and upstream's scalar code to rounding: for
`double` and `float`, with vector registers of 128 to 1,024 bits, and on processors without vectors.
For lines of up to a million points, the largest error is 1.1e-15 of the largest number of the
result in `double`, and 3.4e-7 in `float`. Upstream's scalar code reaches 1.4e-15 and 3.8e-7.

The FFT tests of NumPy and PyTorch pass with the engine. In SciPy's, two tests fail that allow less
than the rounding errors of another algorithm (section 6).

All this was run with the emulator QEMU. No RISC-V processor was available.

## 1. What counts as correct

An FFT has rounding errors, and two correct libraries differ in the last bits. So the checks compare
with a reference and allow an error of the size that rounding makes:

* 1e-14 (`double`) and 3e-6 (`float`) of the largest number, against NumPy and FFTW;
* 4e-15 and 2e-6 as relative rms error of a random array, 6 epsilon for a single line;
* 4 epsilon for inputs that are hard on sums (section 4).

Other properties have to hold bit by bit:

* A line gives the same result whatever its neighbours contain, even NaN.
* The number of threads does not change the result, as long as there are at least as many vectors of
  lines as threads.
* X[0], the sum of a line, is the same number for a line alone and for the same line in rows or in
  columns. NumPy's own tests rely on this. It holds for prime lengths and for lengths without a
  prime factor above 11, as long as the line is not transformed as a matrix. It is tested up to 200
  points.
* The imaginary part of X[0] and X[n/2] of a real line is +0, not -0.
* Nothing outside of the output array is written.

Apart from X[0], a line alone and the same line among others may differ in the last bits, and both
may differ from upstream's scalar code. Programs that compare hashes of spectra will notice.

## 2. What is compared with what

`tests/run.py --list` explains the checks, and `tests/run.py <check>` runs one of them. All of them
pass.

<!-- gen:checks -->
| check | what it calculates | compared with | cases | error, `double` | error, `float` |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `numpy` | one line, lengths for every butterfly | NumPy | 15,136 | 4.7e-16 | 1.4e-7 |
| `rows` | many lines in one call | NumPy | 480 | 4.7e-16 | 1.7e-7 |
| `fftw` | lines up to 1,048,576 points, rows | FFTW 3.3.10 | 20,520 | 1.1e-15 | 3.4e-7 |
| `arrays` | random shapes and layouts | scalar code | 28,868 | 7.6e-16 | 2.4e-7 |
| `arrays` | single long lines | scalar code | 2,416 | 9.7e-16 | 2.5e-7 |
| `arrays` | unusual uses of the header | usual calls | 47,236 |  |  |
| `arrays` | allocations that fail | calls with enough memory | 12,278 |  |  |
<!-- /gen -->

The errors are the largest ones with the engine. In the first three rows, an error is the largest
absolute one of a transform, divided by the largest number of the reference. In the others it is the
relative rms error of an array or a line.

* **NumPy** transforms the same numbers on the host. The lengths reach every butterfly and all three
  ways for prime factors.
* **FFTW** (Ubuntu's package for riscv64) runs in the same process.
* **Upstream's scalar code** is compiled separately and calculates in `double`. The arrays have one
  to four axes in any order, gaps, negative strides, a stride of zero, and addresses and strides
  that are no multiples of the element's size. They are transformed in place or not, by one to eight
  threads, with every kind of transform: complex, real, cosine, sine, Hartley and FFTPACK's order.
* **Unusual uses of the header:** after `<complex.h>`; twice in one file under two names; with
  functors of the program's own; the plan classes alone, as NumPy uses them; in one program with
  files that were compiled with other options (section 5).

Two more checks give no numbers. `inlining` looks for small functions that vector code calls instead
of containing them. `other-architectures` compares the preprocessed header with upstream's for
x86-64, AArch64 and RISC-V without the engine: apart from white space it is the same text.

## 3. In which situations

GCC 14 and clang 19 compile the programs, with V for the whole program or without V and with the
choice at run time. Each program runs in several of these situations:

| situation | which mistakes it shows |
|:---|:---|
| registers of 128, 256, 512 and 1,024 bits | code for one vector length |
| instructions fill elements that they may overwrite with ones | results that rely on the rest of a register |
| `vsetvl` returns half of the remaining length where the standard allows it | loops that expect full registers |
| no vector extension, or `POCKETFFT_DISABLE_RVV` is set | vector instructions outside of the engine, the wrong choice |
| a simulated processor with the draft V 0.7.1 whose kernel reports V | a wrong decision about the processor |
| every heap block lies between two inaccessible pages | reading or writing behind the end or before the start |

A shorter form of all this, `make check`, runs on every push.

## 4. Accuracy

Most inputs hide rounding errors, because errors of different signs cancel. The check `rounding` has
four kinds of input that show more. The table has the largest relative rms error of a transform in
units of epsilon (2.2e-16 for `double`, 1.2e-7 for `float`). The reference is upstream's scalar code
in `long double`, which has 128 bits on RISC-V.

<!-- gen:rounding -->
| input | `double`, engine | `double`, scalar code | `float`, engine | `float`, scalar code |
| :--- | ---: | ---: | ---: | ---: |
| random numbers | 2.1 | 2.3 | 1.9 | 1.9 |
| similar numbers | 2.0 | 3.0 | 2.0 | 3.3 |
| equal numbers | 3.0 | 18.0 | 2.9 | 18.5 |
| one number, the others zero | 2.2 | 2.6 | 2.1 | 2.1 |
<!-- /gen -->

Equal numbers are the hard case for lengths with a large prime factor, because X[0] is then one long
sum. Upstream adds one number after the other. The engine adds partial sums ([design.md](design.md),
section 8).

For cosine and sine transforms of `float32` numbers, the scalar code is often a little more
accurate. Over 1,099 lengths, the mean error of the engine is between 21 % smaller and 22 % larger,
depending on the type of the transform. The largest error of a single number grows from 2.3e-7 to
3.5e-7 of the largest result for the cosine transform of type 4, and shrinks from 3.5e-7 to 1.6e-7
for the sine transform of type 3. The other six types are between these two.

## 5. Robustness

* **Aligned accesses.** A processor may refuse vector elements at addresses that are no multiple of
  their size; the emulator does not. So the check `arrays` looks at the address and the stride of
  every vector load and store of the engine. A deliberate mistake at the end proves that it counts.
* **No memory.** Every single allocation fails once. The transform then throws `std::bad_alloc`, and
  the next one is right. With several threads only allocations of 1 KiB and more fail in the check,
  because upstream's thread pool does not survive every failure: if there is no memory for a task,
  it returns while other threads still use its variables. The program can crash then, with and
  without the engine.
* **Threads.** Transforms also run in destructors at the end of a thread and of the program. Threads
  may share a plan.
* **Different options in one program.** Files with and without the engine, and with other options
  for threads, plans, memory and exceptions, are linked together. Each keeps its own classes and
  functions.
* **PyTorch's extension** has a check of its own, `pytorch/check.py`: several threads, processes
  made by `fork()`, memory and errors ([pytorch/](../pytorch/README.md)).

## 6. The tests of NumPy, SciPy and PyTorch

These tests ran on Ubuntu 25.04's packages for riscv64, with registers of 128 to 1,024 bits. In
NumPy and SciPy only the FFT module was compiled again, with the engine; PyTorch got the extension.

* **NumPy 2.2.3:** 156 of 156 tests of `numpy.fft` pass.
* **PyTorch 2.6.0:** 324 of 324 tests of `torch.fft`, `torch.stft` and `torch.istft` pass. With
  registers of 256 bits, so do 1,463 of 1,463 tests of the operators that use them, for example
  gradients and compiled functions. PyTorch skips 43 and 453 more, with and without the extension.
* **SciPy 1.14.1:** 6,773 of 6,775 tests of `scipy.fft`, `scipy.fftpack` and the spectral part of
  `scipy.signal` pass.

On a processor without vectors, the same modules of NumPy and SciPy pass all of them. These two
tests of SciPy fail with the engine:

* `test_definition[13-3-float32]` transforms 0, 1, ..., 1023 with the sine transform of type 3 and
  compares with FFTW in single precision. It allows 1.0e-7 of the largest result, 1.4 units in the
  last place. The engine differs by 1.1e-7. FFTW's own error is 0.72e-7, the engine's is 0.75e-7 in
  the other direction, and the scalar code errs like FFTW. Over all lengths, the engine is more
  accurate than the scalar code for this type.
* `TestSTFT::test_roundtrip_scaling` expects exact zeros after a transform and its inverse. The
  engine transforms a real line as a complex one of half the length and returns rounding errors
  there. SciPy has corrected the test: the release candidate 2.0.0rc1 allows 1e-15.

## 7. Do the checks see mistakes?

`make check-mistakes` plants 109 mistakes in copies of the engine, one at a time: a wrong sign, two
constants exchanged, a scratch array that is too short, a limit that is off by one, a processor that
nobody asks. After each one it runs the check that has to notice it. The checks notice all of them.
`tests/mistakes.toml` is the list, `results/mistakes.csv` the result. It has only mistakes that a
caller of the library can see. Those that passed at first led to new cases in the checks.

## 8. What was not checked

* **A RISC-V processor.** QEMU executes the instructions as the standard describes them. It does not
  show mistakes of a processor, nor what its weaker order of memory accesses does to threads.
* **Other compilers.** clang 18 accepts the engine if the whole program has V, but only a small
  example was run with it. With clang 17 the header is upstream's code. GCC 15 and newer were not
  tried.
* **ITK.** Its FFT filters were not run.
* **Lines of more than 1,048,576 points**, and registers of more than 1,024 bits.
* **Other systems** than Linux, and 32-bit RISC-V.
