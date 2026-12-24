#!/bin/bash
# fetch_fftw.sh - Ubuntu's FFTW 3.3.10 for riscv64, the reference of scripts/check_fftw.py -> build/fftw-riscv64/{include,lib}
# Only the static library and the header are taken from the package; the hash is the one in Ubuntu's signed index.
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
URL=${FFTW_URL:-http://ports.ubuntu.com/ubuntu-ports/pool/main/f/fftw3/libfftw3-dev_3.3.10-1ubuntu3_riscv64.deb}
SHA256=275f160626b10f16d7e0bb18fde1f25c40ebc50ddd642444f9da2290a7f9e1da
OUT=build/fftw-riscv64
[ -f $OUT/lib/libfftw3.a ] && { echo "$OUT is there"; exit 0; }
mkdir -p build; tmp=$(mktemp -d build/fftw.XXXXXX); trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 -o "$tmp/fftw.deb" "$URL"
echo "$SHA256  $tmp/fftw.deb" | sha256sum -c - >/dev/null || { echo "wrong hash: $URL"; exit 1; }
mkdir "$tmp/x" && dpkg-deb -x "$tmp/fftw.deb" "$tmp/x"
mkdir -p $OUT/include $OUT/lib
cp "$tmp/x/usr/include/fftw3.h" $OUT/include/
cp "$tmp/x/usr/lib/riscv64-linux-gnu/libfftw3.a" $OUT/lib/
echo "fetched $OUT"
