# Tests

The programs here are built and run by the scripts in `scripts/`; what they found is in `docs/correctness-report.md`.

| program | script | what it does |
|:---|:---|:---|
| `nd_check.cpp` | `check_arrays.py` | all transforms on random arrays, in place too, with strides that are no multiple of the element, too, with one to several threads, against upstream's scalar code in double precision; independence of lines and of the number of threads; no misaligned vector access |
| `aligned_access.h` | | included in `nd_check.cpp`: looks at the address of every vector load and store |
| `long_check.cpp` | `check_arrays.py` | single lines of given lengths, `long double`, tables of cosines and sines |
| `accuracy_check.cpp` | `check_accuracy.py` | rounding errors in units of epsilon for inputs that are hard on sums, against `long double` |
| `v071_check.cpp` | `check_arrays.py` | a processor with the draft V 0.7.1 whose kernel reports V: scalar code has to be chosen |
| `uses_check.cpp` | `check_arrays.py` | the header after `<complex.h>`, twice in one file under two names, with functors of the program's own for `general_nd`; the plan classes alone, as NumPy uses them, for all lengths up to 70; X[0] of one line, alone and among others, bit for bit; one program with files compiled with five sets of other options, one of them with threads and plans of the program's own; strict warnings |
| `lifetime_check.cpp` | `check_arrays.py` | allocations that fail, plans that are moved, transforms at the end of threads and of the program, files with and without the engine in one program |
| `guard_malloc.cpp` | `check_arrays.py`, `check_numpy.py` | linked into the others: every heap block between two inaccessible pages. `nd_check` is compiled with `POCKETFFT_RVV_EXACT_SCRATCH` for this, so that the engine's scratch memory is on the heap, too, and no byte larger than asked for |
| `fftdump.cpp`, `compare_numpy.py` | `check_numpy.py`, `check_other_isa.sh`, `count_lengths.py` | one transform, its result compared with NumPy's |
| `../bench/batch_dump.cpp` | `check_batch.py` | the same for rows |
| `fft_check.cpp` | `check_fftw.py` | lines up to 2^20 points, rows, strides, in place, against Ubuntu's FFTW 3.3.10 (`scripts/fetch_fftw.sh`) |

`scripts/check_inlining.py` needs no test program. It lists the small functions that vector code calls instead of containing them, which costs time but changes no result. `scripts/check_other_isa.sh`
compares the preprocessed text of the header with upstream's for x86-64, AArch64 and RISC-V without the engine: apart from white space it is the same.

By hand, on any machine with the packages of the CI:

```sh
mkdir -p build && riscv64-linux-gnu-g++-14 -O2 -static -I. -DND_REFERENCE -DPOCKETFFT_NAMESPACE=pocketfft_ref -DPOCKETFFT_NO_RVV -DPOCKETFFT_NO_VECTORS -c tests/nd_check.cpp -o build/ref.o
```

```sh
riscv64-linux-gnu-g++-14 -O2 -static -I. tests/nd_check.cpp build/ref.o -o build/nd_check
```

```sh
qemu-riscv64 -cpu rv64,v=true,vlen=256 build/nd_check 500 1
```

The two numbers are the number of cases and the seed. A failing case prints its kind, shape, axes and the kind of memory layout; the same two numbers give the same cases again, at the same vector length.

`framework_callsites.cpp`, `test_real.cpp` and most of `bench/fft*.cpp` are from rounds 1 and 2 (`docs/rounds-1-2/tests-README.md`). They still build; `bench/calls.cpp` has taken their place.
