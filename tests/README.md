# Tests

```bash
tests/run.py --list                      # what the checks compare
tests/run.py --quick numpy arrays        # two of them, in the short form of the CI
tests/run.py arrays --only gcc-dispatch  # some runs of the complete form
tests/run.py --native --quick arrays     # on a RISC-V machine, without an emulator
tests/mistakes.py                        # do the checks notice mistakes in the engine?
```

`run.py` compiles the test programs with GCC and clang and runs them under QEMU, with registers of
128 to 1,024 bits and without vectors. [situations.txt](situations.txt) is the list of these
situations. What was found is in the
[correctness report](../docs/correctness-report.md).

A run that fails is reported with the command that repeats it, and all that it printed is in
`build/logs/`. A program that crashes, that checks nothing or that uses the wrong code (scalar
instead of the engine) is a failure, and so is a missing tool.

## Programs

| program | check | what it does |
|:---|:---|:---|
| `dump.cpp` | `numpy`, `rows`, `other-architectures` | writes transforms to a file; `numpy_comparison.py` compares them with NumPy's |
| `nd_check.cpp` | `arrays` | random shapes, axes, strides, transforms in place and with threads, against the scalar code; no byte outside of the output changes, and no vector access is misaligned |
| `long_check.cpp` | `arrays` | single lines of given lengths, `long double`, the tables of roots of unity, a choice of the engine for lengths with large factors |
| `uses_check.cpp` | `arrays` | unusual ways to use the header: twice in one file, with other options in each file of a program, plan classes alone, transforms of the program's own |
| `lifetime_check.cpp` | `arrays` | allocations that fail, plans that are moved, transforms at the end of a thread and of the program |
| `v071_check.cpp` | `arrays` | a processor with the draft V 0.7.1 whose kernel reports V |
| `rounding_check.cpp` | `rounding` | rounding errors for inputs that are hard on sums, in units of epsilon |
| `fftw_check.cpp` | `fftw` | lines of up to 2^20 points, rows, strides, in place, against FFTW |
| `all_functions.cpp` | `compilers` | uses every public function; it is only compiled |

Some files are linked into others. `reference.cpp` is upstream's scalar code under another name, the
reference of `nd_check` and `long_check`. `guard_malloc.cpp` puts every heap block between two
inaccessible pages. `aligned_access.h` looks at the address of every vector load and store.

`common.h` has what all of them share: random numbers, strides, and the class `results`, which
counts checks and prints the last line that `run.py` reads:

```text
SUMMARY checks=389 failed=0 double=6.66e-16 float=2.25e-07 code=engine
```

## Checks

`run.py` is the command line. `check.py` says what a check is, `program_checks.py` has the checks
that run programs, `code_checks.py` those that look at compiled code, and `situations.py` how each
program is compiled. `driver_check.py` runs copies of `run.py` with compilers and emulators that
fail in different ways: does it notice?

`mistakes.py` plants the mistakes of [mistakes.toml](mistakes.toml) in copies of the engine, one at a
time, and runs the check that has to notice it. `test_mistakes.py` is its own test.

A new test program needs a line in `situations.txt`. A new check needs a class and a line in
`run.py`, and its name in the Makefile, from which the CI takes it.
