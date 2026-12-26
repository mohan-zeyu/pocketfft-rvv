# Results

Every number in the documents comes from a file here; `docs/gen_tables.py` makes the tables. The
programs below write to `build/results/`. With `--update` they also copy a file here, but only if it
is complete and nothing failed, and they note in `environment.txt` which commit and which tools made
it. Each program has a `--help`.

`build` is a compiler and a way to compile: `dispatch` without V, so that the choice is at run time;
`whole` with V for everything; `scalar` without the engine. `code` is what ran: `scalar` is
upstream's code, `compiler` the same with vector code by the compiler, `engine` this library.

## Correctness

| File | What it shows | Made by |
|:---|:---|:---|
| `check_numpy.csv` | single lines against NumPy | `tests/run.py numpy` |
| `check_rows.csv` | many lines in one call against NumPy | `tests/run.py rows` |
| `check_arrays.csv` | random arrays, long lines, unusual uses, failing allocations against scalar code | `tests/run.py arrays` |
| `check_fftw.csv` | lines up to 2^20 points against FFTW | `tests/run.py fftw` |
| `check_rounding.csv` | rounding errors for inputs that are hard on sums, in units of epsilon | `tests/run.py rounding` |
| `mistakes.csv` | mistakes planted in copies of the engine, one at a time, and the check that noticed each | `tests/mistakes.py` |

## Speed and size

| File | What it shows | Made by |
|:---|:---|:---|
| `cycles.csv` | estimated cycles of the calls of NumPy, PyTorch and SciPy on four cores | `bench/cycles.py` |
| `instructions.csv` | executed instructions for lengths with different factors | `bench/instructions.py` |
| `architectures.csv` | executed instructions on x86-64, AArch64 and riscv64 | `bench/architectures.py` |
| `code_size.csv` | bytes of a module like NumPy's, and the time to compile it | `bench/code_size.py` |
| `gem5.csv` | simulated cycles of calls that depend on memory | `bench/gem5/run.py calls` |
| `gem5_matrix.csv` | long lines as a matrix, with narrow and with wide strips of columns | `bench/gem5/run.py strips` |
| `gem5_width.csv` | transforms along columns, in narrow and in wide groups | `bench/gem5/run.py groups` |
| `previous_version.csv` | version 1.1: geometric means over the calls of `cycles.csv` | measured for 2.0, with the engine of commit `6b12aae` |

## Ubuntu's NumPy, SciPy and PyTorch

| File | What it shows | Made by |
|:---|:---|:---|
| `numpy_distro_tests.csv` | NumPy's own tests of `numpy.fft` with the engine | `scripts/distro/numpy/run.py tests` |
| `numpy_distro_builds.csv` | bytes of NumPy's FFT module | `scripts/distro/numpy/run.py sizes` |
| `numpy_distro_counts.csv` | instructions of calls from Python, with Ubuntu's module and with others | `scripts/distro/numpy/run.py counts` |
| `scipy_distro_tests.csv` | SciPy's own tests of everything that transforms | `scripts/distro/scipy/run.py tests` |
| `scipy_distro_float.csv` | rounding errors of cosine and sine transforms of `float32` | `scripts/distro/scipy/run.py errors` |
| `torch_distro_tests.csv` | PyTorch's own tests of `torch.fft` with the extension | `scripts/distro/torch/run.py tests` |
| `torch_distro_ops.csv` | PyTorch's tests of all operators, for those that use the FFT | `scripts/distro/torch/run.py operators` |
| `torch_distro_cycles.csv` | estimated cycles of calls from Python | `scripts/distro/torch/run.py cycles` |
