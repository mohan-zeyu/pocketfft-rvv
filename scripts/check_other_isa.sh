#!/usr/bin/env bash
# Nothing changes on other architectures. For x86-64, AArch64 and RISC-V without the engine the header is, apart from white space, the same
# text as upstream's after preprocessing. A few transforms are compared with NumPy as well: natively and under qemu-aarch64.
#   scripts/check_other_isa.sh
# env: A64_GXX (default aarch64-linux-gnu-g++-14, else aarch64-linux-gnu-g++), QEMU_A64 (default qemu-aarch64)
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT"
O=build/other; mkdir -p $O; T=$(mktemp -d); fail=0
A64_GXX=${A64_GXX:-$(command -v aarch64-linux-gnu-g++-14 || command -v aarch64-linux-gnu-g++)}
QEMU_A64=${QEMU_A64:-$( [ -x /opt/qemu/bin/qemu-aarch64 ] && echo /opt/qemu/bin/qemu-aarch64 || echo qemu-aarch64)}
g++ -O3 -std=c++17 -I. tests/fftdump.cpp -o $O/fftdump_x86 || exit 1
g++ -O3 -std=c++17 -march=x86-64-v3 -I. tests/fftdump.cpp -o $O/fftdump_x86v3 || exit 1
$A64_GXX -O3 -std=c++17 -static -I. tests/fftdump.cpp -o $O/fftdump_a64 || exit 1
# text <header> <compiler> [options]: what the compiler sees, without white space
text() { local h=$1; shift; "$@" -std=c++17 -E -P -x c++ -include "$h" /dev/null | tr -d '[:space:]' | sha256sum || echo "$h does not compile"; }
RV_GXX=${RV_GXX:-$(command -v riscv64-linux-gnu-g++-14 || command -v riscv64-linux-gnu-g++ || true)}
n_same=0
for cc in "g++" "g++ -march=x86-64-v3" "$A64_GXX" ${RV_GXX:+"$RV_GXX -DPOCKETFFT_NO_RVV"}; do
  for o in "" -DPOCKETFFT_NO_VECTORS -DPOCKETFFT_NO_MULTITHREADING -DPOCKETFFT_PTHREADS -DPOCKETFFT_USE_POSIX_MEMALIGN -DPOCKETFFT_CACHE_SIZE=16; do
    if [ "$(text pocketfft_hdronly.h $cc $o)" = "$(text upstream/pocketfft_hdronly.upstream.h $cc $o)" ]; then n_same=$((n_same+1)); else echo "FAIL: $cc $o: not upstream's code"; fail=1; fi
  done
done
[ "$(text pocketfft_hdronly.h g++)" != "$(text pocketfft_hdronly.h g++ -DPOCKETFFT_NO_VECTORS)" ] || { echo "FAIL: the comparison does not see differences"; fail=1; }
echo "x86-64, AArch64, RISC-V without the engine: upstream's code with $n_same combinations of compiler and options"
n_ok=0
for n in 7 16 77 143 1000 1024 2401 4099 4199 4410; do for ty in double float; do for k in "c2c 1" "c2c 0" "r2c 1" "c2r 0"; do
  set -- $k
  for b in x86 x86v3 a64; do
    pre=$T/${b}_$1$2_${ty}_$n
    if [ $b = a64 ]; then $QEMU_A64 $O/fftdump_a64 $1 $ty $n $2 $pre 1; else $O/fftdump_$b $1 $ty $n $2 $pre 1; fi
    if python3 tests/compare_numpy.py $1 $ty $n $2 $pre > $T/cmp.txt 2>&1; then n_ok=$((n_ok+1)); else echo "FAIL $b: $(tail -1 $T/cmp.txt)"; fail=1; fi
  done
done; done; done
echo "x86-64, x86-64-v3, AArch64: $n_ok transforms agree with NumPy"
exit $fail
