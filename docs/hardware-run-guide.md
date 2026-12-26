# Measuring on a RISC-V board

All speeds in this repository are estimates. This guide replaces them by measurements. It is for
somebody who has a board with vectors and wants to know how fast an FFT is on it.

## 1. What you need

**A processor with RVV 1.0**:

| processor | boards | register | what makes it interesting |
|:---|:---|---:|:---|
| SpacemiT X60 (K1, M1) | Banana Pi BPI-F3, Milk-V Jupiter, Orange Pi RV2 | 256 bits | works in order, closest to the cost model |
| SpacemiT X100 (K3) | K3 Pico-ITX, Milk-V Jupiter 2 | 256 bits | works out of order; segment loads cost most here |
| XuanTie C920v2 (SG2044) | servers | 128 bits | works out of order, short registers; the smallest gains |

The C906, C910 and the first C920 (Allwinner D1, TH1520, SG2042) have the draft V 0.7.1. The engine
recognizes them and leaves the work to the scalar code.

**Linux 6.5 or later.** This shows whether programs may use vectors:

```bash
grep -m1 isa /proc/cpuinfo
cat /proc/sys/abi/riscv_v_default_allow
```

The first line must contain a `v` among the single letters, the second one must be 1.

**A compiler, Python and NumPy.** GCC 14 or clang 19; one of them is enough:

```bash
sudo apt-get install g++-14 clang-19 python3-numpy git
```

## 2. First check that the results are right

```bash
tests/run.py --native --quick numpy arrays
```

This compares with NumPy, and with the scalar code for arrays of random shape. If the engine is not
used, section 5 has the usual reasons.

## 3. Measure

Fix the clock, stop other work, and start one command. It takes about a quarter of an hour:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
python3 bench/board.py --core x60 --cpu 2
```

It makes all calls of the [performance report](performance-report.md) with upstream's scalar code
and with the engine, five times each in turn. For each call it prints the time, the ratio of the two
versions, and the ratio that was estimated for the core. The results are in
`build/results/board.csv`, a description of the machine is in `board.txt` beside it. `--only
numpy-fft` measures only one kind of call, and `--help` explains the rest.

## 4. What to look at first

1. **`numpy-fft double 1,1024`** is one line of 1,024 points, which stays in the L2 cache. If its
   ratio is far from the estimate, all others are doubtful, too.
2. **`numpy-fft double 1,65536` and `plan-c2c double 262144`** are long lines. The estimate has no
   time for cache misses. The engine moves fewer bytes through the main memory. On the X60 this
   ratio is about the same as that of the cycles, so the measured ratio should be near the estimate.
   On the other cores the bytes differ more than the cycles, so the measured ratio should be larger.
   If it is clearly smaller than this, the matrix algorithm begins too early for the core.
3. **`numpy-fft double 1024,64` and `1024,256`** are columns. The scalar code visits a cache line
   once for every column in it. In the simulation, the ratio of `1024,256` is larger than the one
   estimated for the X60.
4. **`numpy-fft double 8,8`, `16,16` and `1000,8`** are short rows, which NumPy hands over in one
   call from 8 rows on. One after the other, N rows of 8 points would take t1 + (N-1)(t4-t1)/3,
   where t1 and t4 are the times of `1,8` and `4,8`. If the one call takes longer, 8 is too small
   for `VLEN<T>::val`.
5. **`torch-r2c float 4,14,14,384`** has the largest gain in the estimates on three of the four
   cores.

Some numbers of the engine wait for a board. They are in `pocketfft_rvv/tuning.h`:

* From which length on should a line be transformed as a matrix (`long_line_bytes`)?
* How wide should a strip of such a matrix be? 512 bytes are up to 1.4 times as fast as 256 in the
  simulation of a core that prefetches, and slower on one that does not.
* How wide should a group of columns be? The engine takes 512 bytes for more than 256 rows and 256
  bytes for fewer. In the simulation, 512 bytes are at least as fast for fewer rows, too. Only for
  exactly 256 rows do the cores disagree.
* Up to which length should rows be transformed in lock step (`max_real_length`, `max_dct_length`)?

Two macros set the widths of 512 bytes for a build. This compares them with 256 bytes, for long
lines and for columns:

```bash
mkdir -p build
for bytes in 256 512; do
  g++-14 -O3 -I. -DPOCKETFFT_RVV_STRIP_BYTES=$bytes -DPOCKETFFT_RVV_GROUP_BYTES=$bytes \
    bench/calls.cpp -o build/calls_$bytes
  for call in "1,65536 1" "1,262144 1" "512,512 0" "1024,256 0"; do
    echo "$bytes bytes, $call: $(build/calls_$bytes numpy-fft double $call 200 time | head -1)"
  done
done
```

## 5. How to read and report the results

* Report medians and ratios, not the best run. Say which board, core, kernel and compiler it was;
  `board.txt` has most of that.
* A ratio below the estimate can come from latencies, which the model does not know, or from memory
  that limits both versions.
* Results from a board are welcome as an issue or a pull request, also if they contradict the
  estimates.

**When the engine is not used:**

* `POCKETFFT_DISABLE_RVV` is set. Any value switches the engine off, also `0`. Unset the variable.
* The kernel does not allow vectors for the process, see section 1.
* The processor has the draft V 0.7.1, or the compiler is too old.

**When the numbers jump:**

* Boards without a fan get slower after a minute. Watch the temperature, and compare the first calls
  with a second run.
* Some processors have several kinds of cores. The K3 has X100 cores and others with registers of
  1,024 bits. Choose one with `--cpu`.

## 6. In NumPy and PyTorch

**PyTorch**, as Debian and Ubuntu ship it (packages `python3-torch` and `libtorch-dev`), gets the
engine through the extension in [pytorch/](../pytorch/README.md). This builds it and measures one
call without it and with it, on one thread:

```bash
pytorch/build.sh
python3 -m timeit -s "import torch; torch.set_num_threads(1); x = torch.randn(4, 14, 14, 384)" \
  "torch.fft.rfft2(x, dim=(1, 2))"
python3 -m timeit -s "import torch; torch.set_num_threads(1); x = torch.randn(4, 14, 14, 384);
torch.ops.load_library('./fft_plugin.so')" "torch.fft.rfft2(x, dim=(1, 2))"
```

**NumPy** 2.0 and later have pocketfft in one module, which has to be compiled again from the source
of the same version, `numpy-<version>.tar.gz` from PyPI. This does it in a copy of the package that
the distribution has installed; it needs the headers of Python (`python3-dev`):

```bash
version=$(python3 -c "import numpy; print(numpy.__version__)")
mkdir -p build/numpy
cp -r "$(python3 -c "import numpy; print(numpy.__path__[0])")" build/numpy/
tar xf "numpy-$version.tar.gz" -C build "numpy-$version/numpy/fft"
cp dist/pocketfft_hdronly_rvv.h "build/numpy-$version/numpy/fft/pocketfft/pocketfft_hdronly.h"
g++-14 -std=c++17 -O2 -fPIC -shared -fvisibility=hidden $(python3-config --includes) \
  -I scripts/distro/numpy -I build/numpy/numpy/_core/include \
  "build/numpy-$version/numpy/fft/_pocketfft_umath.cpp" \
  -o "build/numpy/numpy/fft/_pocketfft_umath$(python3-config --extension-suffix)"
```

Then the switch compares both versions:

```bash
export PYTHONPATH=$PWD/build/numpy
python3 -m timeit -s "import numpy; x = numpy.ones(1024) + 0j" "numpy.fft.fft(x)"
POCKETFFT_DISABLE_RVV=1 python3 -m timeit -s "import numpy; x = numpy.ones(1024) + 0j" \
  "numpy.fft.fft(x)"
```
