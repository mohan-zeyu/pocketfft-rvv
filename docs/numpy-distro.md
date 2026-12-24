# The engine inside a distribution's NumPy, SciPy and PyTorch (Ubuntu 25.04, riscv64)

`bench/calls.cpp` imitates NumPy's call sites. This document describes the real thing: the
riscv64 NumPy that Ubuntu ships, with **only its FFT extension module rebuilt** against the header of this
repository, running NumPy's **own** FFT tests and real `numpy.fft` calls under QEMU user mode. Sections 7 and 8 do the same with SciPy and PyTorch.

Everything is scripted: sections 1 to 6 in `scripts/numpy_distro/`, section 7 in `scripts/scipy_distro.sh`, section 8 in `scripts/torch_distro.sh`. The tables are generated from the CSV files in `results/`
(no number in a table is typed by hand), those of the first six sections by `scripts/numpy_distro/make_tables.py`, the others by `docs/gen_tables.py`.

## 1. Setup

| item | value |
|:---|:---|
| distribution | Ubuntu 25.04 "plucky", riscv64 (`http://ports.ubuntu.com/ubuntu-ports`); its baseline ISA is rv64gc, no V |
| NumPy | `python3-numpy 1:2.2.3+ds-5` (CPython 3.13.3); the module replaced is `numpy/fft/_pocketfft_umath.cpython-313-riscv64-linux-gnu.so` |
| source of the module | `numpy/fft/_pocketfft_umath.cpp` from `numpy_2.2.3+ds.orig.tar.xz` of the same upload, compiled unmodified |
| emulator | QEMU 11.1.3 user mode (`qemu-riscv64 -L <sysroot>`), instruction counts from its `libinsn` TCG plugin |
| emulated CPUs | `novec`: `rv64,v=false,zba=true,zbb=true,zbs=true`; `vlenN`: `rv64,v=true,vlen=N,elen=64,zba=true,zbb=true,zbs=true` |
| compiler | `riscv64-linux-gnu-g++-14` (Ubuntu 14.2.0-4ubuntu2~24.04.2) on an x86-64 Ubuntu 24.04 host |
| header under test | `pocketfft_hdronly.h` and `pocketfft_rvv.h` of the third round; SHA256 of each file in `results/numpy_distro_logs/build_info_rvv.txt`. The results of the second round are in `results/rounds-1-2/` |

Nothing is installed on the host. `fetch_sysroot.sh` downloads the packages below, compares each SHA256 with the
value pinned in the script and unpacks them with `dpkg-deb -x`. With `--check-index` it also verifies the chain
InRelease (gpgv, Ubuntu archive keyring) -> `Packages.xz` / `Sources.xz` -> pinned hashes; that check passed
for all entries. Once Ubuntu 25.04 has left this server, set `MIRROR` to Ubuntu's archive of old releases. The list is sufficient on its own: the build and two test situations were repeated in a
private sysroot made from exactly these packages, and the four rebuilt modules came out bit-identical there.

<!-- BEGIN GENERATED packages -->
| package | version | SHA256 | file |
|:---|:---|:---|:---|
| libc6 | 2.41-6ubuntu1 | `cb9e6d59a6cbbccdd037ac28a4dd39d697a662ee1c970873d2017e2ed524220c` | libc6_2.41-6ubuntu1_riscv64.deb |
| libgcc-s1 | 15-20250404-0ubuntu1 | `43078b7cbb04fd391aa7e9296ee7941160bf808be9eec53597ee10997878ec01` | libgcc-s1_15-20250404-0ubuntu1_riscv64.deb |
| libstdc++6 | 15-20250404-0ubuntu1 | `fdac784e1f3af22f3a6892991b74934a4a1eaa66bceb43e14d1375084bbb97c0` | libstdc++6_15-20250404-0ubuntu1_riscv64.deb |
| libgfortran5 | 15-20250404-0ubuntu1 | `5f5779e50e5648a7c44c251c105096d981cba6f566e5500488f374c06b5a78d0` | libgfortran5_15-20250404-0ubuntu1_riscv64.deb |
| zlib1g | 1:1.3.dfsg+really1.3.1-1ubuntu1 | `9e148de68a790262bb5efac96ba7079086cee080cde15ad8ed9b9c1a83a6b024` | zlib1g_1.3.dfsg+really1.3.1-1ubuntu1_riscv64.deb |
| libexpat1 | 2.7.1-1 | `7b327b21248a394cd160f7a58e12a9250ac355a386b051445b40ee9458aadcb6` | libexpat1_2.7.1-1_riscv64.deb |
| libffi8 | 3.4.7-1 | `903d5b586d53682a3681089c176ea8d6c8b23bbbdcbc42f38ddd30c260babf37` | libffi8_3.4.7-1_riscv64.deb |
| python3.13-minimal | 3.13.3-1 | `4f7bc4c6c608a5d11b8b5591594bcb5b2a5db3fd6fe1a9ef7dd1ebfcbf9bc319` | python3.13-minimal_3.13.3-1_riscv64.deb |
| libpython3.13-minimal | 3.13.3-1 | `f75f548383509d062c38c4cdb2ba76e40099679c58d4ce8f56510295669a29e4` | libpython3.13-minimal_3.13.3-1_riscv64.deb |
| libpython3.13-stdlib | 3.13.3-1 | `81f7be9d3bc203ed5a640cfd83408b442507eca7afb337569b496d2032ac7376` | libpython3.13-stdlib_3.13.3-1_riscv64.deb |
| libpython3.13-dev | 3.13.3-1 | `6a30b5ca369da96b23f981bdb0ae22a4bc75c171e2d122c6c833909f1b380835` | libpython3.13-dev_3.13.3-1_riscv64.deb |
| libblas3 | 3.12.1-2 | `98a192ca70da9e10dcdfccbd91d0bad0c734048fcf676674d13182221d8c1e86` | libblas3_3.12.1-2_riscv64.deb |
| liblapack3 | 3.12.1-2 | `5f0a407f4cb3319b172da5e1ca68e8e2a7452e787988c8414031c26ae230418b` | liblapack3_3.12.1-2_riscv64.deb |
| python3-numpy | 1:2.2.3+ds-5 | `4f984149f85598eba4a79a13a1d6fddb159c456e36af2700fcba2d927bff6f9d` | python3-numpy_2.2.3+ds-5_riscv64.deb |
| python3-numpy-dev | 1:2.2.3+ds-5 | `d4e762a875b69a8f92a26ce1a640022a6ade9ff46afb815f1f0cd9acd97b2773` | python3-numpy-dev_2.2.3+ds-5_riscv64.deb |
| python3-pytest | 8.3.5-1 | `06b9868a7acda41f53a57168203dc4bfafb6168fbb5e775f05c92c552c457e3f` | python3-pytest_8.3.5-1_all.deb |
| python3-iniconfig | 1.1.1-2 | `6494eb5cbbe535ba1637d2e364b15b00e79c40cbad9dc422f8cf5d21ec4e7186` | python3-iniconfig_1.1.1-2_all.deb |
| python3-pluggy | 1.5.0-1 | `aeb82f5403f88816dc74011a375eff96fc0c1b3e6e035fb1430ecfc375852719` | python3-pluggy_1.5.0-1_all.deb |
| python3-packaging | 24.2-1 | `dbe200c8fa49f6c4e4c82fc20418e6d26f0689317bdf1edf00854da87ec53d0c` | python3-packaging_24.2-1_all.deb |
| python3-hypothesis | 6.127.4-1 | `780d3ed2245966e175a29206ebf008baaac243cfc2d31c3ee73245fc9252d22e` | python3-hypothesis_6.127.4-1_all.deb |
| python3-attr | 25.1.0-1 | `67802e83218770961f6786006bf4abb08bab7325ee391b98fe58705f821f8b68` | python3-attr_25.1.0-1_all.deb |
| python3-sortedcontainers | 2.4.0-2 | `b7db13098aa10059e8fc252d0ebdd786604c3fde75036cec12565871af6959ad` | python3-sortedcontainers_2.4.0-2_all.deb |
| numpy (source) | 1:2.2.3+ds-5 | `4c364099b70bfa39fd2f2f3f5cb1db1cfc683fed23bb4ac38c4e3f5b44d4c8be` | numpy_2.2.3+ds-5.dsc |
| numpy (source) | 1:2.2.3+ds-5 | `7e8b7f36d9540f9d62dde84201e2f0a430bbb09419dcd69a7a285d7015ba6505` | numpy_2.2.3+ds.orig.tar.xz |
| numpy (source) | 1:2.2.3+ds-5 | `c0e7e5b2284898f8fc820360cb322fe2d06cb498839910f30b982f756c50a358` | numpy_2.2.3+ds-5.debian.tar.xz |
<!-- END GENERATED packages -->

## 2. Commands

The scripts need a `qemu-riscv64` that was built with plugins (`QEMU_RV`) and the plugin `libinsn.so` of the same QEMU (`PLUGIN_INSN`), and two directories: one to unpack the distribution in (`SYSROOT`) and one to keep the packages (`DEB_CACHE`).
The defaults in `scripts/numpy_distro/common.sh` are those of the machine on which this was done, so set all four:

```sh
export QEMU_RV=/path/to/qemu-riscv64 PLUGIN_INSN=/path/to/libinsn.so SYSROOT=$PWD/build/plucky DEB_CACHE=$PWD/build/plucky-packages
```

```sh
scripts/numpy_distro/fetch_sysroot.sh --check-index   # download, verify, unpack; NumPy source -> build/numpy_distro/src
scripts/numpy_distro/build_ext.sh                     # the four modules below -> build/numpy_distro/overlay/<variant>/
scripts/numpy_distro/run_tests.sh                     # NumPy's numpy/fft/tests -> results/numpy_distro_tests.csv
scripts/numpy_distro/run_counts.sh                    # instruction counts + output comparison -> results/numpy_distro_{counts,accuracy}.csv
python3 scripts/numpy_distro/make_tables.py           # rewrite the tables of sections 1 to 6
scripts/numpy_distro/run_all.sh                       # all of the above

# The headers are those of the last commit. For the files as they are now, or others (environment; see the head of build_ext.sh):
PFFT_HEADERS=$PWD scripts/numpy_distro/run_all.sh
# another compiler or ISA string
CXX="clang++-20 --target=riscv64-linux-gnu" MARCH=rv64gc MARCH_V=rv64gcv_zba_zbb_zbs scripts/numpy_distro/build_ext.sh
```

A run by hand (what `run_py` in `scripts/numpy_distro/common.sh` does):

```sh
S=$SYSROOT; O=build/numpy_distro/overlay/rvv
env -i PATH=/usr/bin:/bin setarch x86_64 -R $QEMU_RV -L $S \
  -cpu rv64,v=true,vlen=256,elen=64,zba=true,zbb=true,zbs=true \
  -E PYTHONHOME=$S/usr -E PYTHONPATH=$O:$S/usr/lib/python3/dist-packages \
  -E LD_LIBRARY_PATH=$S/usr/lib/riscv64-linux-gnu/blas:$S/usr/lib/riscv64-linux-gnu/lapack \
  -E PYTHONPYCACHEPREFIX=build/numpy_distro/pycache -E PYTHONHASHSEED=0 \
  $S/usr/bin/python3.13 -P -c 'import numpy as np, numpy.fft._pocketfft_umath as m; print(m.__file__); print(np.fft.fft(np.arange(8.)))'
```

The unpacked sysroot is never written to. A rebuilt module is installed into an overlay: a private copy of the
distribution's `numpy` package directory in which exactly one file, the FFT extension, is replaced, put first
on `PYTHONPATH`. Byte code is cached outside the sysroot.

## 3. The modules

<!-- BEGIN GENERATED builds -->
| variant | pocketfft header | -march | defines | vector instructions in the file (static) | size (bytes) | module SHA256 (first 16 hex digits) |
|:---|:---|:---|:---|---:|---:|:---|
| distro | NumPy 2.2.3 vendored (as shipped by Ubuntu) | - | - | 0 | 285504 | `080e97f47bc1c6bd` |
| stock-rebuild | NumPy 2.2.3 vendored | `rv64gc` | -DPOCKETFFT_NO_RVV | 0 | 310536 | `d97190134df1969b` |
| norvv | this repository | `rv64gc` | -DPOCKETFFT_NO_RVV | 0 | 310640 | `0a031c9302575b60` |
| rvv | this repository | `rv64gc` | - | 38715 | 962224 | `9bae5b0f9e4100a9` |
| rvv-march-v | this repository | `rv64gcv_zba_zbb_zbs` | - | 41713 | 869600 | `a4988195872c1da4` |
<!-- END GENERATED builds -->

* `distro` is the file from the package, untouched.
* `stock-rebuild` is the control for the procedure: NumPy's own vendored header, same flags as the others.
* `norvv` is the header of this repository with the backend compiled out (`-DPOCKETFFT_NO_RVV`): it shows what
  the newer upstream pocketfft plus the hooks cost or gain without any vector code.
* `rvv` is the header of this repository in a translation unit compiled for the distribution baseline
  (`-march=rv64gc`): only the kernels carry `target("arch=+v")` and are entered after a run-time check. This is
  the form a distribution with an rv64gc baseline could ship.
* `rvv-march-v` compiles the whole translation unit with V. The compiler may then use vector instructions
  anywhere, so this module needs a CPU with V.

Common flags: `-std=c++17 -fPIC -fvisibility=hidden -DNDEBUG -mabi=lp64d -O2 -fno-omit-frame-pointer
-fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -D_FORTIFY_SOURCE=3`, linked
with `-shared -Wl,--as-needed -Wl,-z,relro -Wl,-O1` (full command lines in
`results/numpy_distro_logs/build_info_<variant>.txt`). These flags are a reconstruction of the distribution's
build: frame pointers and the stack protector are visible in the shipped binary, `-O2` and the remaining
hardening flags are assumed from Ubuntu's defaults; the exact command line is not recorded in the package.

Is the distribution's module built from the same file? Evidence, in `results/numpy_distro_logs/symbols_vs_distro.txt`
and in the tables below:

1. its `.note.package` says `numpy 1:2.2.3+ds-5 riscv64`; the source used here is the orig tarball of that
   upload (SHA256 from the signed `.dsc`), and none of the nine Debian patches touches `numpy/fft`;
2. `stock-rebuild` has the same dynamic symbol interface (one exported function, `PyInit__pocketfft_umath`;
   the same undefined symbols; one additional weak libstdc++ template instance);
3. `stock-rebuild` returns bit-identical arrays to `distro` for every compared case (maximum relative error 0
   in section 6) and needs the same number of instructions per call to within the ratios of section 5.4.

`stock-rebuild` is not byte-identical to `distro` and was not expected to be: the host's cross GCC 14.2 is a
different Ubuntu build of GCC 14.2 than the one the package was built with, and the flags are reconstructed.

## 4. NumPy's own FFT tests

`run_tests.sh` runs `pytest -v --pyargs numpy.fft.tests` (the `test_pocketfft.py` and `test_helper.py` that the
package installs; they are identical to the files in the source tarball) in one QEMU process per situation.
Before the tests start, the process prints which extension module it imported, the SHA256 of that file and the
file the dynamic loader mapped (`ND_MODULE_FILE`, `ND_MODULE_SHA256`, `ND_MODULE_MAPPED` in each log); the
hash in the table is that of the imported file and matches the build table above.

<!-- BEGIN GENERATED tests -->
| module | emulated CPU | outcome | passed | failed | errors | skipped | exit status | vset* instructions executed | imported module SHA256 (first 16) | log |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|:---|:---|
| distro | novec | pass | 156 | 0 | 0 | 0 | 0 | 0 | `080e97f47bc1c6bd` | `results/numpy_distro_logs/distro_novec.log` |
| stock-rebuild | novec | pass | 156 | 0 | 0 | 0 | 0 | 0 | `d97190134df1969b` | `results/numpy_distro_logs/stock-rebuild_novec.log` |
| norvv | novec | pass | 156 | 0 | 0 | 0 | 0 | 0 | `0a031c9302575b60` | `results/numpy_distro_logs/norvv_novec.log` |
| rvv | novec | pass | 156 | 0 | 0 | 0 | 0 | 0 | `9bae5b0f9e4100a9` | `results/numpy_distro_logs/rvv_novec.log` |
| rvv | vlen128 | pass | 156 | 0 | 0 | 0 | 0 | 14,039,243 | `9bae5b0f9e4100a9` | `results/numpy_distro_logs/rvv_vlen128.log` |
| rvv | vlen256 | pass | 156 | 0 | 0 | 0 | 0 | 7,259,384 | `9bae5b0f9e4100a9` | `results/numpy_distro_logs/rvv_vlen256.log` |
| rvv | vlen512 | pass | 156 | 0 | 0 | 0 | 0 | 3,908,564 | `9bae5b0f9e4100a9` | `results/numpy_distro_logs/rvv_vlen512.log` |
| rvv | vlen1024 | pass | 156 | 0 | 0 | 0 | 0 | 2,562,857 | `9bae5b0f9e4100a9` | `results/numpy_distro_logs/rvv_vlen1024.log` |
| distro | vlen256 | pass | 156 | 0 | 0 | 0 | 0 | 0 | `080e97f47bc1c6bd` | `results/numpy_distro_logs/distro_vlen256.log` |
| stock-rebuild | vlen256 | pass | 156 | 0 | 0 | 0 | 0 | 0 | `d97190134df1969b` | `results/numpy_distro_logs/stock-rebuild_vlen256.log` |
| norvv | vlen256 | pass | 156 | 0 | 0 | 0 | 0 | 0 | `0a031c9302575b60` | `results/numpy_distro_logs/norvv_vlen256.log` |
| rvv-march-v | novec | crash-SIGILL | 7 | 0 | 0 | 0 | 132 | 1 | `a4988195872c1da4` | `results/numpy_distro_logs/rvv-march-v_novec.log` |
| rvv-march-v | vlen128 | pass | 156 | 0 | 0 | 0 | 0 | 14,231,247 | `a4988195872c1da4` | `results/numpy_distro_logs/rvv-march-v_vlen128.log` |
| rvv-march-v | vlen256 | pass | 156 | 0 | 0 | 0 | 0 | 7,448,258 | `a4988195872c1da4` | `results/numpy_distro_logs/rvv-march-v_vlen256.log` |
| rvv-march-v | vlen512 | pass | 156 | 0 | 0 | 0 | 0 | 4,111,742 | `a4988195872c1da4` | `results/numpy_distro_logs/rvv-march-v_vlen512.log` |
| rvv-march-v | vlen1024 | pass | 156 | 0 | 0 | 0 | 0 | 2,798,065 | `a4988195872c1da4` | `results/numpy_distro_logs/rvv-march-v_vlen1024.log` |
<!-- END GENERATED tests -->

Reading the table:

* "vset\* instructions executed" counts executed `vsetvli`/`vsetivli`/`vsetvl` instructions (libinsn `match=vset`).
  It is zero for every module without vector code and on the CPU without V, and non-zero where the RVV kernels
  ran: NumPy's tests do exercise them.
* `rvv` passes on the CPU without V as well: the module compiled for rv64gc falls back to the scalar code.
* `rvv-march-v` on the CPU without V dies with SIGILL (exit status 132) in the eighth test, the first one
  that performs a transform (the seven before it only test `fftshift`/`fftfreq`); the count in the "passed"
  column is the number of tests that had passed before. This is the expected behaviour of a module compiled
  with V everywhere and the reason the `rvv` build mode exists. The single executed `vset*` instruction is the
  faulting one.
* The package does not ship NumPy's `pytest.ini` (which turns warnings into errors); the runs use pytest's
  defaults. No run reported a warning.
* Full logs: `results/numpy_distro_logs/<module>_<cpu>.log`.

## 5. Instruction counts of real `numpy.fft` calls

`scripts/numpy_distro/np_fft_count.py run CASE N REPS` builds one input (seeded generator) and calls the NumPy
function `REPS` times. `run_counts.sh` executes it as a complete Python process under QEMU with the `libinsn`
plugin and reports

    insns_per_call = (insns(REPS = N) - insns(REPS = 1)) / (N - 1)

so interpreter start-up, imports and input generation cancel and what remains is one complete call:
Python wrapper, ufunc dispatch, output allocation, plan construction (NumPy builds the plan on every call),
NumPy's input copy and the transform. N is 51 for the array of shape (64, 1024); for the single lines it is 2001 for n <= 1024, 501 for n <= 4099, 51 otherwise.
Cases: `np.fft.fft` of complex128, `np.fft.rfft` of float64, `np.fft.irfft(X, n)` of complex128, and
`np.fft.fft(x, axis=-1)` on a complex128 array of shape (64, 1024). The ratio in parentheses is
`distro / this module` on the same emulated CPU (larger than 1 = fewer instructions than the distribution's
module).

### 5.1 Distribution module vs `rvv` module (instructions per call)

<!-- BEGIN GENERATED counts-main -->
| call | n | distro module | rvv module, VLEN 128 | rvv module, VLEN 256 | rvv module, VLEN 512 |
|:---|---:|---:|---:|---:|---:|
| `fft` c128 | 1024 | 147,161 | 97,020 (1.52x) | 76,494 (1.92x) | 66,648 (2.21x) |
| `fft` c128 | 4096 | 466,017 | 271,376 (1.72x) | 179,397 (2.60x) | 133,649 (3.49x) |
| `fft` c128 | 65536 | 8,618,617 | 5,689,594 (1.51x) | 3,240,824 (2.66x) | 2,022,751 (4.26x) |
| `fft` c128 | 1000 | 152,836 | 107,059 (1.43x) | 82,635 (1.85x) | 70,811 (2.16x) |
| `fft` c128 | 44100 | 7,063,297 | 4,652,453 (1.52x) | 2,662,067 (2.65x) | 1,676,124 (4.21x) |
| `fft` c128 | 4099 | 3,255,723 | 2,865,993 (1.14x) | 1,675,211 (1.94x) | 1,080,258 (3.01x) |
| `rfft` f64 | 1024 | 114,681 | 82,830 (1.38x) | 69,214 (1.66x) | 62,271 (1.84x) |
| `rfft` f64 | 4096 | 322,938 | 194,944 (1.66x) | 138,043 (2.34x) | 109,325 (2.96x) |
| `rfft` f64 | 65536 | 5,327,112 | 3,163,952 (1.68x) | 1,872,132 (2.85x) | 1,226,486 (4.34x) |
| `rfft` f64 | 1000 | 116,620 | 90,419 (1.29x) | 74,753 (1.56x) | 68,499 (1.70x) |
| `rfft` f64 | 44100 | 6,007,519 | 2,874,834 (2.09x) | 1,694,849 (3.54x) | 1,099,073 (5.47x) |
| `rfft` f64 | 4099 | 3,281,242 | 2,907,390 (1.13x) | 1,716,775 (1.91x) | 1,121,145 (2.93x) |
| `irfft` c128 | 1024 | 119,853 | 85,034 (1.41x) | 71,420 (1.68x) | 64,418 (1.86x) |
| `irfft` c128 | 4096 | 342,842 | 199,358 (1.72x) | 138,859 (2.47x) | 108,275 (3.17x) |
| `irfft` c128 | 65536 | 5,587,524 | 3,066,277 (1.82x) | 1,777,641 (3.14x) | 1,133,486 (4.93x) |
| `irfft` c128 | 1000 | 122,554 | 92,484 (1.33x) | 76,955 (1.59x) | 70,762 (1.73x) |
| `irfft` c128 | 44100 | 6,023,523 | 2,819,064 (2.14x) | 1,633,609 (3.69x) | 1,042,364 (5.78x) |
| `irfft` c128 | 4099 | 3,291,677 | 2,912,227 (1.13x) | 1,720,782 (1.91x) | 1,125,494 (2.92x) |
| `fft(axis=-1)` (64, n) c128 | 1024 | 4,732,097 | 2,214,097 (2.14x) | 1,186,884 (3.99x) | 677,862 (6.98x) |
<!-- END GENERATED counts-main -->

("distro module" column: on the VLEN 256 CPU; its counts on the other CPU models are in the CSV and in 5.4.
The ratio in each cell uses the distribution module's count on the same CPU model as that cell.)

### 5.2 The module compiled with V everywhere, `rvv-march-v` (instructions per call)

<!-- BEGIN GENERATED counts-march-v -->
| call | n | distro module | rvv-march-v module, VLEN 128 | rvv-march-v module, VLEN 256 | rvv-march-v module, VLEN 512 |
|:---|---:|---:|---:|---:|---:|
| `fft` c128 | 1024 | 147,161 | 96,313 (1.53x) | 75,973 (1.94x) | 65,775 (2.24x) |
| `fft` c128 | 4096 | 466,017 | 268,032 (1.74x) | 176,131 (2.65x) | 129,931 (3.59x) |
| `fft` c128 | 65536 | 8,618,617 | 5,404,196 (1.59x) | 3,075,238 (2.80x) | 1,904,974 (4.53x) |
| `fft` c128 | 1000 | 152,836 | 105,706 (1.45x) | 81,533 (1.88x) | 69,173 (2.21x) |
| `fft` c128 | 44100 | 7,063,297 | 4,336,205 (1.63x) | 2,471,667 (2.86x) | 1,547,911 (4.56x) |
| `fft` c128 | 4099 | 3,255,723 | 2,663,569 (1.22x) | 1,558,992 (2.09x) | 1,006,653 (3.23x) |
| `rfft` f64 | 1024 | 114,681 | 82,150 (1.40x) | 68,387 (1.68x) | 61,332 (1.87x) |
| `rfft` f64 | 4096 | 322,938 | 189,920 (1.70x) | 132,458 (2.44x) | 103,799 (3.11x) |
| `rfft` f64 | 65536 | 5,327,112 | 3,009,608 (1.77x) | 1,750,183 (3.04x) | 1,125,859 (4.73x) |
| `rfft` f64 | 1000 | 116,620 | 88,531 (1.32x) | 72,838 (1.60x) | 66,484 (1.75x) |
| `rfft` f64 | 44100 | 6,007,519 | 2,672,542 (2.25x) | 1,551,723 (3.87x) | 991,151 (6.06x) |
| `rfft` f64 | 4099 | 3,281,242 | 2,703,418 (1.21x) | 1,599,111 (2.05x) | 1,047,233 (3.13x) |
| `irfft` c128 | 1024 | 119,853 | 84,020 (1.43x) | 70,099 (1.71x) | 63,155 (1.90x) |
| `irfft` c128 | 4096 | 342,842 | 193,838 (1.77x) | 133,073 (2.58x) | 102,716 (3.34x) |
| `irfft` c128 | 65536 | 5,587,524 | 2,900,745 (1.93x) | 1,655,292 (3.38x) | 1,034,149 (5.40x) |
| `irfft` c128 | 1000 | 122,554 | 90,485 (1.35x) | 74,800 (1.64x) | 68,487 (1.79x) |
| `irfft` c128 | 44100 | 6,023,523 | 2,607,574 (2.31x) | 1,488,807 (4.05x) | 933,834 (6.45x) |
| `irfft` c128 | 4099 | 3,291,677 | 2,705,411 (1.22x) | 1,601,489 (2.06x) | 1,048,884 (3.14x) |
| `fft(axis=-1)` (64, n) c128 | 1024 | 4,732,097 | 2,176,685 (2.17x) | 1,174,311 (4.03x) | 661,942 (7.14x) |
<!-- END GENERATED counts-march-v -->

A module compiled with V everywhere needs 1 to 10 % fewer instructions than one that chooses at run time (4 to 5 % in the mean): the compiler may use V outside of the engine, too, and Zba, Zbb and Zbs. Both make the check at
run time; the last column of section 5.4 shows that it costs nothing that could be seen.

### 5.3 Summary of the ratios

<!-- BEGIN GENERATED counts-summary -->
| module | emulated CPU | cases | smallest ratio | geometric mean | largest ratio | cases with more instructions |
|:---|:---|---:|:---|---:|:---|---:|
| rvv | novec | 19 | 0.99x (rfft, n = 1000) | 1.00x | 1.00x (rfft, n = 65536) | 17 |
| rvv | vlen128 | 19 | 1.13x (rfft, n = 4099) | 1.54x | 2.14x (fft2d, n = 1024) | 0 |
| rvv | vlen256 | 19 | 1.56x (rfft, n = 1000) | 2.32x | 3.99x (fft2d, n = 1024) | 0 |
| rvv | vlen512 | 19 | 1.70x (rfft, n = 1000) | 3.18x | 6.98x (fft2d, n = 1024) | 0 |
| rvv-march-v | vlen128 | 19 | 1.21x (rfft, n = 4099) | 1.60x | 2.31x (irfft, n = 44100) | 0 |
| rvv-march-v | vlen256 | 19 | 1.60x (rfft, n = 1000) | 2.43x | 4.05x (irfft, n = 44100) | 0 |
| rvv-march-v | vlen512 | 19 | 1.75x (rfft, n = 1000) | 3.35x | 7.14x (fft2d, n = 1024) | 0 |
| stock-rebuild | vlen256 | 19 | 0.99x (rfft, n = 1024) | 1.00x | 1.00x (fft, n = 44100) | 19 |
| norvv | vlen256 | 19 | 1.00x (fft, n = 1024) | 1.00x | 1.00x (irfft, n = 44100) | 13 |
<!-- END GENERATED counts-summary -->

### 5.4 Controls (instructions per call)

<!-- BEGIN GENERATED counts-controls -->
| call | n | distro, no V | distro, VLEN 256 | stock-rebuild, VLEN 256 | norvv, VLEN 256 | rvv, no V |
|:---|---:|---:|---:|---:|---:|---:|
| `fft` c128 | 1024 | 147,154 | 147,161 | 148,627 (0.99x) | 147,691 (1.00x) | 147,619 (1.00x) |
| `fft` c128 | 4096 | 466,148 | 466,017 | 468,064 (1.00x) | 467,173 (1.00x) | 467,919 (1.00x) |
| `fft` c128 | 65536 | 8,622,720 | 8,618,617 | 8,624,875 (1.00x) | 8,621,296 (1.00x) | 8,620,165 (1.00x) |
| `fft` c128 | 1000 | 152,824 | 152,836 | 154,250 (0.99x) | 153,371 (1.00x) | 153,365 (1.00x) |
| `fft` c128 | 44100 | 7,061,723 | 7,063,297 | 7,063,639 (1.00x) | 7,062,694 (1.00x) | 7,063,729 (1.00x) |
| `fft` c128 | 4099 | 3,255,500 | 3,255,723 | 3,257,658 (1.00x) | 3,255,235 (1.00x) | 3,259,770 (1.00x) |
| `rfft` f64 | 1024 | 114,679 | 114,681 | 116,175 (0.99x) | 114,988 (1.00x) | 115,251 (0.99x) |
| `rfft` f64 | 4096 | 322,940 | 322,938 | 325,152 (0.99x) | 323,402 (1.00x) | 324,004 (1.00x) |
| `rfft` f64 | 65536 | 5,329,040 | 5,327,112 | 5,335,400 (1.00x) | 5,327,825 (1.00x) | 5,325,918 (1.00x) |
| `rfft` f64 | 1000 | 116,533 | 116,620 | 118,176 (0.99x) | 117,009 (1.00x) | 117,180 (0.99x) |
| `rfft` f64 | 44100 | 6,007,678 | 6,007,519 | 6,013,114 (1.00x) | 6,008,918 (1.00x) | 6,012,293 (1.00x) |
| `rfft` f64 | 4099 | 3,281,226 | 3,281,242 | 3,283,157 (1.00x) | 3,280,937 (1.00x) | 3,292,047 (1.00x) |
| `irfft` c128 | 1024 | 119,897 | 119,853 | 121,186 (0.99x) | 120,297 (1.00x) | 120,506 (0.99x) |
| `irfft` c128 | 4096 | 343,054 | 342,842 | 344,577 (0.99x) | 343,874 (1.00x) | 344,136 (1.00x) |
| `irfft` c128 | 65536 | 5,587,419 | 5,587,524 | 5,592,815 (1.00x) | 5,588,483 (1.00x) | 5,588,918 (1.00x) |
| `irfft` c128 | 1000 | 122,579 | 122,554 | 123,792 (0.99x) | 122,929 (1.00x) | 123,300 (0.99x) |
| `irfft` c128 | 44100 | 6,021,773 | 6,023,523 | 6,023,785 (1.00x) | 6,020,381 (1.00x) | 6,027,788 (1.00x) |
| `irfft` c128 | 4099 | 3,291,509 | 3,291,677 | 3,293,852 (1.00x) | 3,291,335 (1.00x) | 3,302,035 (1.00x) |
| `fft(axis=-1)` (64, n) c128 | 1024 | 4,731,366 | 4,732,097 | 4,736,554 (1.00x) | 4,731,880 (1.00x) | 4,736,821 (1.00x) |
<!-- END GENERATED counts-controls -->

* `distro, no V` vs `distro, VLEN 256`: the distribution's module does not depend on the CPU model.
* `stock-rebuild`: the rebuild procedure by itself reproduces the distribution's counts.
* `norvv`: the effect of the newer pocketfft and of the hooks without vector code.
* `rvv, no V`: the cost of the scalar fallback of the dual-path module on a CPU without V.

### 5.5 Repeatability

Each row has a second `REPS = 1` run (`insns_1_repeat`); `noise_per_call = |insns_1 - insns_1_repeat| / (N - 1)`
gives the scale of the error of the quotient (one repetition, so an indication and not a bound). Host
address-space randomisation is switched off (`setarch -R`) and `PYTHONHASHSEED` is fixed; whole-process counts
still differ between identical runs, and the cause was not investigated.

<!-- BEGIN GENERATED counts-noise -->
- rows in `results/numpy_distro_counts.csv`: 247; rows whose two REPS=1 runs gave the identical count: 0
- largest difference between the two REPS=1 runs of a row: 319,297 instructions (rvv, novec, fft2d, n = 1024)
- largest `noise_per_call / insns_per_call`: 0.380 % (rvv-march-v, vlen512, irfft, n = 65536: 3,930 of 1,034,149 instructions per call)
<!-- END GENERATED counts-noise -->

## 6. Outputs of the rebuilt modules vs the distribution module

`np_fft_count.py dump` stores the results of all cases above for every length, plus single-precision
variants (`fft` of `complex64` and `rfft` of `float32` with `norm="ortho"`, `irfft` of `complex64`). Without a `norm`, NumPy 2 calculates forward transforms of
single-precision arrays in double precision and converts the result (`docs/integration.md`, section 3).
`np_fft_count.py compare` reports `max |new - distro| / max |distro|` per array and fails above 1e-12 (double)
or 1e-5 (single). Both modules run on the same emulated CPU.

<!-- BEGIN GENERATED accuracy -->
| module | emulated CPU | arrays compared | max rel. error, double (limit 1e-12) | max rel. error, single (limit 1e-5) | arrays over the limit |
|:---|:---|---:|---:|---:|---:|
| rvv | novec | 37 | 0.00e+00 | 0.00e+00 | 0 |
| rvv | vlen128 | 37 | 6.77e-16 | 3.18e-07 | 0 |
| rvv | vlen256 | 37 | 6.77e-16 | 3.18e-07 | 0 |
| rvv | vlen512 | 37 | 6.77e-16 | 3.18e-07 | 0 |
| rvv-march-v | vlen128 | 37 | 6.77e-16 | 3.18e-07 | 0 |
| rvv-march-v | vlen256 | 37 | 6.77e-16 | 3.18e-07 | 0 |
| rvv-march-v | vlen512 | 37 | 6.77e-16 | 3.18e-07 | 0 |
| stock-rebuild | vlen256 | 37 | 0.00e+00 | 0.00e+00 | 0 |
| norvv | vlen256 | 37 | 0.00e+00 | 0.00e+00 | 0 |
<!-- END GENERATED accuracy -->

Per-array values: `results/numpy_distro_accuracy.csv`; log: `results/numpy_distro_logs/counts_accuracy.log`.

## 7. SciPy's own tests

`scripts/scipy_distro.sh` does the same with SciPy: Ubuntu 25.04's riscv64 SciPy 1.14.1, whose extension module `scipy/fft/_pocketfft/pypocketfft` is
compiled again from SciPy's source with this header and the options of SciPy's build file. The tests are those of `scipy.fft` and `scipy.fftpack`, which
compare the cosine and sine transforms with results of FFTW, and three test files of `scipy.signal` whose functions rest on the FFT (short-time transforms, spectral
estimates, the chirp z-transform).

<!-- gen:scipy-tests -->
| module | emulated CPU | passed | failed | errors | skipped | failures that SciPy expects | failed test |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Ubuntu's module | no V | 6,775 | 0 | 0 | 0 | 1 |  |
| `norvv`: this header without the engine | no V | 6,775 | 0 | 0 | 0 | 1 |  |
| `rvv` | no V | 6,775 | 0 | 0 | 0 | 1 |  |
| `rvv` | VLEN 128 | 6,773 | 2 | 0 | 0 | 1 | `test_definition[13-3-float32]`, `test_roundtrip_scaling` |
| `rvv` | VLEN 256 | 6,773 | 2 | 0 | 0 | 1 | `test_definition[13-3-float32]`, `test_roundtrip_scaling` |
| `rvv` | VLEN 512 | 6,773 | 2 | 0 | 0 | 1 | `test_definition[13-3-float32]`, `test_roundtrip_scaling` |
| `rvv` | VLEN 1024 | 6,773 | 2 | 0 | 0 | 1 | `test_definition[13-3-float32]`, `test_roundtrip_scaling` |

Source: `results/scipy_distro_tests.csv`.
<!-- /gen -->

**Two tests fail with the engine.** Both allow less than the rounding errors that different algorithms make:

* `test_definition[13-3-float32]` (`scipy.fft`) transforms the `float32` numbers 0, 1, ..., 1023 with the sine transform of type 3 and compares the result with that of FFTW in single
  precision. The difference may be 1.0e-7 of the largest result, 1.4 units in its last place, and is 1.1e-7, 1.5 units; all other tests of `float32` numbers allow 1e-6 or 1e-5. FFTW's result has an error of
  0.72e-7 itself, the engine's one of 0.75e-7 in the other direction. The scalar code (0.72e-7) happens to err like FFTW. For this transform the engine is the more exact one on average, as the
  table below shows. Changing it for the sake of one length would be tuning for a test.
* `TestSTFT::test_roundtrip_scaling` (`scipy.signal`) transforms the signal 2, 0, -2, 0, 2, ... to a spectrogram and back and expects exact zeros where the signal is zero. Upstream's real transform
  handles the samples with odd numbers apart from the others, so that zeros stay zeros. The engine transforms a real line of even length as a complex one of half the length, as other fast libraries do, and returns
  up to 6e-16 there. SciPy has corrected the test: the release candidate 2.0.0rc1 allows 1e-15.

Rounding errors of SciPy's transforms of `float32` numbers, for the input of those tests, 0, 1, 2, ..., n-1:

<!-- gen:scipy-float -->
| transform of `float32` | mean error, scalar code | mean error, engine | largest error, scalar code | largest error, engine | lengths with more than 1, scalar code | lengths with more than 1, engine |
|:---|---:|---:|---:|---:|---:|---:|
| cosine, type 1 | 0.29 | 0.35 | 1.63 | 1.77 | 18 | 25 |
| cosine, type 2 | 0.33 | 0.34 | 1.74 | 1.53 | 20 | 22 |
| cosine, type 3 | 0.69 | 0.84 | 2.14 | 3.09 | 142 | 290 |
| cosine, type 4 | 0.77 | 0.90 | 2.33 | 3.55 | 214 | 363 |
| sine, type 1 | 0.67 | 0.74 | 2.59 | 3.04 | 163 | 225 |
| sine, type 2 | 0.74 | 0.82 | 4.08 | 4.63 | 224 | 269 |
| sine, type 3 | 0.63 | 0.50 | 3.47 | 1.62 | 152 | 70 |
| sine, type 4 | 0.57 | 0.65 | 2.47 | 2.79 | 104 | 175 |

Source: `results/scipy_distro_float.csv`, 1,099 lengths from 2 to 1,100, unit 1e-7 of the largest result.
<!-- /gen -->

## 8. PyTorch: the engine as an extension

PyTorch's FFT is part of one library with everything else, and nobody should have to build that for a faster FFT. PyTorch lets other libraries register kernels for its operators. `pytorch/fft_plugin.cpp`
does so for the three operators behind `torch.fft`, `torch.stft` and `torch.istft`. Its kernels take and return the same as PyTorch's own. They also keep plans (for each thread the last 16 of lines of up to 65,536 points), where PyTorch makes a new one for
every call, and where PyTorch uses one thread, they let several share the lines of a tensor of 65,536 numbers and more: the threads that PyTorch has for its other operators, and at most as many as `torch.set_num_threads` allows.
`pytorch/build.sh` compiles the file for the PyTorch that is installed (section 2 of `docs/integration.md` says what it needs). A program needs one more line:

```python
import torch
torch.ops.load_library("./fft_plugin.so")
```

The library belongs to the version of PyTorch that it was compiled for; `python3 pytorch/check.py ./fft_plugin.so` tests it there. Programs that PyTorch has compiled ahead of time (AOTInductor) do not use it: they call PyTorch's own
kernels without asking for others.

`scripts/torch_distro.sh tests` runs PyTorch's own tests of these functions (`test/test_spectral_ops.py` and its copy of NumPy's FFT tests) on Ubuntu 25.04's PyTorch 2.6.0 for riscv64:

<!-- gen:torch-tests -->
| kernels | emulated CPU | passed | failed | errors | skipped |
|:---|:---|---:|---:|---:|---:|
| PyTorch's own | no V | 324 | 0 | 0 | 43 |
| the extension | no V | 324 | 0 | 0 | 43 |
| the extension | VLEN 128 | 324 | 0 | 0 | 43 |
| the extension | VLEN 256 | 324 | 0 | 0 | 43 |
| the extension | VLEN 512 | 324 | 0 | 0 | 43 |
| the extension | VLEN 1024 | 324 | 0 | 0 | 43 |
| the extension, up to four threads however small the tensor | VLEN 256 | 324 | 0 | 0 | 43 |

Source: `results/torch_distro_tests.csv`.
<!-- /gen -->

Most of the skipped tests want arrays in Fortran order, which PyTorch does not have; the others CUDA, numbers of 16 bits, a function of NumPy to compare with that does not exist, or the package librosa.

What a kernel can easily get wrong is tested elsewhere in PyTorch, for every operator: gradients and their gradients, forward mode, compiled functions, arrays given for the result, conjugated, negated and non-contiguous arguments. `scripts/torch_distro.sh ops` runs
these tests for all functions that use the FFT:

<!-- gen:torch-ops -->
| PyTorch's test file | kernels | emulated CPU | passed | failed | errors | skipped | failures that PyTorch expects |
|:---|:---|:---|---:|---:|---:|---:|---:|
| `test/test_ops.py`: results, arrays given for the result, views, references, fake tensors | PyTorch's own | no V | 1,282 | 0 | 0 | 302 | 12 |
| `test/test_ops.py`: results, arrays given for the result, views, references, fake tensors | the extension, up to four threads however small the tensor | VLEN 256 | 1,282 | 0 | 0 | 302 | 12 |
| `test/test_ops_gradients.py`: gradients and their gradients | PyTorch's own | no V | 73 | 0 | 0 | 111 | 1 |
| `test/test_ops_gradients.py`: gradients and their gradients | the extension, up to four threads however small the tensor | VLEN 256 | 73 | 0 | 0 | 111 | 1 |
| `test/test_ops_fwd_gradients.py`: forward mode | PyTorch's own | no V | 74 | 0 | 0 | 37 | 0 |
| `test/test_ops_fwd_gradients.py`: forward mode | the extension, up to four threads however small the tensor | VLEN 256 | 74 | 0 | 0 | 37 | 0 |
| `test/test_ops_jit.py`: compiled functions | PyTorch's own | no V | 34 | 0 | 0 | 3 | 0 |
| `test/test_ops_jit.py`: compiled functions | the extension, up to four threads however small the tensor | VLEN 256 | 34 | 0 | 0 | 3 | 0 |

Source: `results/torch_distro_ops.csv`.
<!-- /gen -->

At the end it runs `pytorch/check.py`, which tests what PyTorch's tests leave out: the same bits with any number of threads, several threads of the program at once, processes made by `fork()` (also while another thread transforms, as PyTorch's `DataLoader` makes them)
and the memory that stays allocated.

`scripts/torch_distro.sh cycles` estimates the cycles of whole calls, from Python and back, with the cost model of `docs/performance-report.md`; one thread, each call after two of the same kind:

<!-- gen:torch-cycles -->
| call | X60: PyTorch's own | X60: engine | C920v2: PyTorch's own | C920v2: engine | X100: PyTorch's own | X100: engine | P870: PyTorch's own | P870: engine | ratio, X60 | ratio, C920v2 | ratio, X100 | ratio, P870 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `torch.fft.fft(x)`, 1,024 points, `complex64` | 107,656 | 28,022 | 60,294 | 24,120 | 57,443 | 19,589 | 43,761 | 15,059 | 3.8 | 2.5 | 2.9 | 2.9 |
| `torch.fft.rfft(x)`, 128 x 400, `float32` | 2,012,852 | 563,579 | 1,130,217 | 525,262 | 1,078,799 | 429,751 | 824,324 | 370,963 | 3.6 | 2.2 | 2.5 | 2.2 |
| `torch.stft(x, 400, 160)`, 80,000 samples | 12,807,079 | 7,163,184 | 7,686,401 | 5,318,193 | 7,190,836 | 4,669,069 | 5,107,304 | 3,345,880 | 1.8 | 1.4 | 1.5 | 1.5 |
| `torch.fft.fft2(x)`, 256 x 256, `complex64` | 7,763,787 | 1,539,379 | 4,200,679 | 1,640,508 | 4,028,404 | 1,217,696 | 3,150,573 | 1,064,666 | 5.0 | 2.6 | 3.3 | 3.0 |
| `torch.fft.rfft2(x, dim=(1, 2))`, 4 x 14 x 14 x 384 | 38,104,505 | 2,904,365 | 23,789,396 | 3,060,859 | 22,174,236 | 2,169,952 | 15,140,242 | 2,145,299 | 13.1 | 7.8 | 10.2 | 7.1 |
| `torch.fft.irfft2(x)`, 4 x 32 x 64 x 64 | 33,069,588 | 6,201,585 | 19,074,473 | 6,685,115 | 18,123,725 | 4,767,892 | 13,229,793 | 4,214,563 | 5.3 | 2.9 | 3.8 | 3.1 |

Source: `results/torch_distro_cycles.csv`, estimated cycles per call.
<!-- /gen -->

`torch.stft` gains least: with the engine, more than half of what is left is not the transform, but PyTorch cutting the signal into frames and multiplying them with the window, for which this distribution has scalar code.

## 9. What this shows, and what it does not

Shown:

* The header is a drop-in replacement in a real NumPy: `_pocketfft_umath.cpp` of NumPy 2.2.3 compiles
  unmodified against it, the resulting module loads into the distribution's CPython 3.13 / NumPy 2.2.3 and
  passes NumPy's own FFT test-suite at VLEN 128, 256, 512 and 1024.
* One module, compiled for the distribution's rv64gc baseline, serves CPUs with and without V (section 4).
* The numerical results of real `numpy.fft` calls agree with the distribution's module to rounding
  (section 6).
* The number of instructions executed per complete `numpy.fft` call, with everything NumPy does around the
  transform included (section 5): interpreter and ufunc overhead, output allocation, NumPy's per-call plan
  construction and input copy. These are ratios of instructions, not of the estimated cycles in
  `docs/performance-report.md`, whose calls leave the interpreter and the ufunc machinery out. Section 5.3 says for every group how many cases needed more
  instructions than with the distribution's module.

Not shown:

* **No timing.** These are instruction counts under QEMU, and in section 8 estimated cycles. A vector instruction is not one cycle; the speed on
  hardware depends on the core (vector datapath width, cost of segment loads/stores, `vsetvl`) and can be
  better or worse than the count ratio. No RISC-V hardware was available.
* Not a distribution package build: only the FFT extension was compiled, outside NumPy's meson build, with a
  cross compiler from Ubuntu 24.04 and reconstructed flags; it is linked against the host's cross glibc 2.39 /
  libstdc++ 14 and run against the sysroot's glibc 2.41 / libstdc++ 15. One private NumPy header
  (`npy_config.h`, which includes files generated by NumPy's build) is replaced by a shim with the same public
  includes; the FFT source uses nothing else from it.
* The V implementation is QEMU's, and the run-time detection saw QEMU's emulated `AT_HWCAP`; behaviour on a
  kernel/CPU combination with partial vector support is not covered.
* The tests are the FFT tests of the three projects only (one pytest process per situation); the repository's own correctness
  matrix (`docs/correctness-report.md`) is what covers lengths, strides and tails systematically.
* One compiler (GCC 14.2) is behind every number of sections 3 to 6. With `CXX="clang++-20 --target=riscv64-linux-gnu"`
  the four modules build and import (smoke test only, no results recorded).
* The counts of section 5 cover six lengths, three vector lengths and double precision; single precision was compared for
  correctness (section 6) but not counted.
