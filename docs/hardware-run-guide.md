# Measuring on a RISC-V board

All speeds in this repository are estimates. This is how to replace them with measurements. The long version from round 1, with sources for the hardware and for the kernel interfaces, is
`docs/rounds-1-2/hardware-run-guide.md`.

## 1. Which board

| processor | boards | VLEN | why |
|:---|:---|---:|:---|
| SpacemiT X60 (K1, M1) | Banana Pi BPI-F3, Milk-V Jupiter, Orange Pi RV2, Muse Pi | 256 | cheap, in order: closest to the cost model |
| SpacemiT X100 (K3) | K3 Pico-ITX, Milk-V Jupiter 2 and others | 256 | out of order; segment accesses cost most here |
| T-Head C920v2 (SG2044) | servers | 128 | out of order, 128 bits: the case with the smallest gains in the estimates |

Not usable: C906, C910 and the first C920 (Allwinner D1, TH1520, SG2042). They have V 0.7.1, a different instruction set. The header notices that, also if the vendor's kernel reports V all the same, and uses upstream's code.

## 2. Is V there?

```sh
grep -m1 isa /proc/cpuinfo; cat /proc/sys/abi/riscv_v_default_allow
```

The first line has to contain a `v` among the single letters, the second one has to be 1. Linux 6.5 or later is needed. On a K3, choose one of the X100 cores (`--cpu`
below): the A100 ones have vectors of 1024 bits and other speeds.

## 3. Correct first

```sh
sudo apt-get install g++-14 clang-19 python3-numpy git patch
```

```sh
RV_GXX=g++-14 RV_CLANGXX=clang++-19 python3 scripts/check_numpy.py --native --quick
```

Random arrays against upstream's code, which needs no NumPy:

```sh
mkdir -p build && g++-14 -O2 -I. -DND_REFERENCE -DPOCKETFFT_NAMESPACE=pocketfft_ref -DPOCKETFFT_NO_RVV -DPOCKETFFT_NO_VECTORS -c tests/nd_check.cpp -o build/ref.o
```

```sh
g++-14 -O2 -I. tests/nd_check.cpp build/ref.o -pthread -o build/nd_check && build/nd_check 1000 1
```

## 4. Then fast

Use a clone with the full history, because the second round is compiled from commit `6b12aae` (without it, the script leaves the second round out). Fix the clock and keep the machine idle:

```sh
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

```sh
RV_GXX=g++-14 RV_CLANGXX=clang++-19 python3 bench/board.py --core x60 --cpu 2
```

This makes all calls of the performance report with three programs per compiler (scalar, second round, this version) and, with clang only, two more (upstream's code with the compiler's own vectors, which question 5 below needs, and NumPy's single lines with 16 plans kept), each five times in turn, and prints the measured ratios beside the estimated ones.
It writes `results/board.csv` (nanoseconds, fastest and median) and `results/board.txt` (kernel, compilers, processor). `--only numpy-fft` restricts it.

Watch the temperature: boards without a fan slow down after a minute, and the last calls then look slower than the first ones.

The effect in a program that people use, PyTorch as Debian and Ubuntu ship it, once without and once with the engine:

```sh
sudo apt-get install g++-14 python3-torch libtorch-dev && pytorch/build.sh fft_plugin.so
```

```sh
python3 -m timeit -s "import torch; x = torch.randn(4, 14, 14, 384)" "torch.fft.rfft2(x, dim=(1, 2))"
```

```sh
python3 -m timeit -s "import torch; torch.ops.load_library('./fft_plugin.so'); x = torch.randn(4, 14, 14, 384)" "torch.fft.rfft2(x, dim=(1, 2))"
```

`torch.set_num_threads(1)` in the first argument leaves the effect of several threads out. `scripts/torch_calls.py` has more calls; their estimates are in `docs/numpy-distro.md`, section 8.

## 5. Questions that only a board can answer

1. **How much is the change of the memory format worth?** The estimate for this change alone is 10 to 25 % for long complex lines on the X60 and X100; a published measurement of the same idea says 0 (`docs/design.md`, section 12). `plan-c2c` of 1024 to 4096
   points against the second round contains it together with the other changes to the passes: estimated 1.5 to 1.7 times. A measured ratio that is lower by about that share would suggest that the format gains nothing there.
2. **How much do lock step and the matrix algorithm gain?** They reduce cache misses, which the estimate counts but does not charge. The ratios for columns (`1024,64` and `1024,256`, axis 0) should be better than estimated. For lines of 65,536 points and more see question 7.
3. **Where does lock step end?** The limits (`docs/design.md`, section 5) come from the model. If short rows are slower than single lines somewhere, or few columns slower than one after the other, `longest_real()`, `longest_dct()`, `line_pair::lock_step()` and, for complex rows, the last argument of `line_pair` in `c2c_lines()` are the places to change.
4. **Is `VLEN<T>::val` = 8 right?** From that many rows on, NumPy makes one call for all rows instead of using one plan line by line. Take t1 = `numpy-fft` of `1,8` and t4 = `4,8`: N rows one by one take t1 + (N-1)(t4-t1)/3. The one call for `8,8` should not take much more,
   and those for `16,16` (with `1,16` and `4,16`) and `1000,8` should take less. The estimates: 0.93 to 1.24, 0.93 to 1.04 and 0.33 to 0.56 times.
5. **Is upstream's code compiled with V (`compiler`) slower than the engine everywhere?**
6. **How wide should a group of columns be?** Groups fill 256 bytes of a row for up to 256 rows, and 512 bytes for more, because they do not fit an L1 cache of 64 KiB then anyway (`docs/design.md`, section 5). In the timing simulation
   256 x 256 points gain from 512 bytes on an in-order core and lose on out-of-order ones, and columns of 1,024 rows and more gain although their scratch memory then does not fit a small L2 cache (`results/gem5_width.csv`). The second result
   needs a prefetcher, and it may be different when all cores share the cache. The commands are below.
7. **How good is the prefetcher?** `numpy-fft` of `1,65536` and `plan-c2c` of `262144`, now and in the second round (both are in `results/board.csv`), and the first one on all cores at the same time, below (`docs/performance-report.md`, section 8). If the second round wins on one core, the matrix algorithm begins too early there: the limit is `is_long()`. The strips of the
   matrix are 512 bytes wide, which is right for cores that prefetch and too wide for those that do not; the commands below compare them with 256 bytes.

For question 7, all cores at the same time, with the programs that `bench/board.py` leaves behind (on a K3, only the X100 cores):

```sh
for p in round2 now; do for c in $(seq 0 $(($(nproc) - 1))); do (taskset -c $c build/cycles/calls_$p numpy-fft double 1,65536 1 500 time | head -1 | sed "s/^/$p, processor $c: /") & done; wait; done
```

For questions 6 and 7, nanoseconds per call for columns (`0`) and for long lines (`1`), with groups and strips of 256 and of 512 bytes:

```sh
patch -p1 < bench/gem5/wider.patch
for w in 1 2; do g++-14 -O3 -std=c++17 -march=rv64gcv_zba_zbb_zbs -I. -DPFR_STRIP=$w -DPFR_GROUP=$((256*w)) bench/calls.cpp -o build/width$w; done
patch -R -p1 < bench/gem5/wider.patch
```

```sh
for s in "128,128 0" "256,256 0" "512,512 0" "1024,256 0" "2048,128 0" "1,16384 1" "1,65536 1" "1,262144 1" "1,1048576 1"; do for w in 1 2; do echo "$s, $((256*w)) bytes: $(build/width$w numpy-fft double $s 200 time | head -1)"; done; done
```

With performance counters (`perf stat -e cycles,instructions,cache-misses`), the instructions per call, from the difference of two runs with different numbers of repetitions, can be compared with the column `instructions` of `results/cycles.csv`.
