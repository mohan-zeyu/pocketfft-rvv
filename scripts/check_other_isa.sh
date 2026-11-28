#!/usr/bin/env bash
# The header must stay unchanged in behaviour on other architectures: build tests/fftdump natively (x86-64) and
# for AArch64 (run under qemu-aarch64), and compare a few transforms with NumPy.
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
