#!/bin/bash
# scipy_distro.sh - SciPy's own tests, run on the riscv64 SciPy that Ubuntu 25.04 ships, with its FFT extension module (scipy/fft/_pocketfft/pypocketfft)
# as shipped or compiled again with the header of this repository.
#
#   scripts/numpy_distro/fetch_sysroot.sh          once: Python, NumPy and their libraries
#   scripts/scipy_distro.sh [module:cpu ...]       module: distro (as shipped), norvv (this header without the engine), rvv
#                                                  cpu: novec, vlen128, vlen256, vlen512, vlen1024
#
# TESTS: what pytest gets (default below: everything that transforms in scipy.fft, scipy.fftpack and scipy.signal).
# PFFT_HEADERS: directory with pocketfft_hdronly.h and pocketfft_rvv.h (default: this repository's root).
# Output: results/scipy_distro_tests.csv, one row per situation (the logs stay in build/scipy_distro/logs), and results/scipy_distro_float.csv,
# rounding errors of the scalar code and of the engine (scripts/scipy_float_errors.py).
# Nothing is installed: the packages are downloaded, compared with the SHA256 below (from the signed index of the distribution) and unpacked.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/numpy_distro/common.sh"
HEADERS=${PFFT_HEADERS:-$ND_ROOT}
SITUATIONS=${*:-distro:novec norvv:novec rvv:novec rvv:vlen128 rvv:vlen256 rvv:vlen512 rvv:vlen1024}
TESTS=${TESTS:---pyargs scipy.fft scipy.fftpack scipy.signal.tests.test_short_time_fft scipy.signal.tests.test_spectral scipy.signal.tests.test_czt}
CXX=${CXX:-riscv64-linux-gnu-g++-14}

export WORK=$ND_ROOT/build/scipy_distro
ROOT=$WORK/root EXT=pypocketfft.cpython-313-riscv64-linux-gnu.so
export OVERLAYS=$WORK/overlay ND_LD_PATH=$ND_LD_PATH:$ROOT/usr/lib/riscv64-linux-gnu DIST_PACKAGES=$ROOT/usr/lib/python3/dist-packages:$DIST_PACKAGES

FILES='
pool/universe/s/scipy/python3-scipy_1.14.1-4ubuntu2_riscv64.deb|6774bd9c2dbe817e8caeb79c4b8bf6688e3ee26f31262f8f236fcc01ec8526aa
pool/main/p/python-decorator/python3-decorator_5.1.1-5_all.deb|60063dc9d7b2fd681b7ed0fc71905c92ec024b314693eacdd374c836968d47e8
pool/universe/p/pybind11/pybind11-dev_2.13.6-2_all.deb|fcc8a78dad24241849fa61feca5620e7be3037dcd072e677bcf746f2f3abd36c
pool/universe/l/lbfgsb/liblbfgsb0_3.0+dfsg.4-1build1_riscv64.deb|c81809b19799863a31d68605996dd8c1defbc73ae17b13350d19bf4d0e29dac7
pool/universe/s/scipy/scipy_1.14.1.orig.tar.gz|233b1d5a9a7740c247e2d677e10273727abe867a415bfb4b88030b29195c495d
'
mkdir -p "$DEB_CACHE" "$ROOT" "$WORK/src" "$WORK/logs" "$RESULTS"
while IFS='|' read -r rel sha; do
  [ -n "$rel" ] || continue
  f=$DEB_CACHE/$(basename "$rel")
  if ! echo "$sha  $f" | sha256sum --status -c - 2>/dev/null; then
    nd_log "download $rel"
    curl -fsS --retry 3 -o "$f.part" "$MIRROR/$rel"
    echo "$sha  $f.part" | sha256sum --status -c - || { echo "SHA256 MISMATCH for $rel" >&2; exit 1; }
    mv "$f.part" "$f"
  fi
  if [ ! -f "$WORK/$(basename "$rel").unpacked" ]; then
    case $rel in
      *.deb) dpkg-deb -x "$f" "$ROOT";;
      *)     tar -C "$WORK/src" -xzf "$f" scipy-1.14.1/scipy/fft/_pocketfft/pypocketfft.cxx;;
    esac
    : > "$WORK/$(basename "$rel").unpacked"
  fi
done <<<"$FILES"

# the same options as SciPy's meson.build, and the optimization of the distribution
build() {
  local v=$1; shift
  mkdir -p "$WORK/obj/$v" "$OVERLAYS/$v"
  "$CXX" -std=c++17 -fPIC -fvisibility=hidden -DNDEBUG -march=rv64gc -mabi=lp64d -O2 -fstack-protector-strong -D_FORTIFY_SOURCE=3 \
    -DPOCKETFFT_PTHREADS -DPOCKETFFT_CACHE_SIZE=16 "$@" -I"$HEADERS" -I"$ROOT/usr/include" -I"$SYSROOT/usr/include/python3.13" \
    -idirafter "$SYSROOT/usr/include" -shared -Wl,--as-needed -Wl,-O1 \
    "$WORK/src/scipy-1.14.1/scipy/fft/_pocketfft/pypocketfft.cxx" -o "$WORK/obj/$v/$EXT"
  # a copy of the package (hard links) in which this one file is replaced
  [ -d "$OVERLAYS/$v/scipy" ] || cp -al "$ROOT/usr/lib/python3/dist-packages/scipy" "$OVERLAYS/$v/scipy"
  rm -f "$OVERLAYS/$v/scipy/fft/_pocketfft/$EXT"
  cp "$WORK/obj/$v/$EXT" "$OVERLAYS/$v/scipy/fft/_pocketfft/$EXT"
}
nd_log "build"
build norvv -DPOCKETFFT_NO_RVV
build rvv

one() {
  local v=${1%%:*} cpu=${1##*:} dir=$WORK/run/${1/:/_}
  mkdir -p "$dir"; cd "$dir"
  # shellcheck disable=SC2086
  run_py "$v" "$cpu" -- -m pytest -p no:cacheprovider -q -rfE $TESTS > "$WORK/logs/${1/:/_}.log" 2>&1 || true
  nd_log "$1: $(tail -1 "$WORK/logs/${1/:/_}.log")"
}
running=0
for s in $SITUATIONS; do
  one "$s" &
  running=$((running + 1)); if [ "$running" -ge "$JOBS" ]; then wait -n; running=$((running - 1)); fi
done
wait
errors() { local v=${1%%:*}; run_py "$v" "${1##*:}" -- "$ND_ROOT/scripts/scipy_float_errors.py" "$2" 2> "$WORK/logs/errors_$v.txt" > "$WORK/logs/errors_$v.csv"; }
errors norvv:novec "scalar code" & first=$!
errors rvv:vlen256 engine & second=$!
wait $first; wait $second                               # ends the script if one of them has crashed
{
  echo "module,transform,type,lengths,above_1e-7,mean_error_1e-7,largest_error_1e-7,note"
  cat "$WORK/logs/errors_norvv.csv" "$WORK/logs/errors_rvv.csv"
} > "$RESULTS/scipy_distro_float.csv"

{
  echo "module,cpu,passed,failed,errors,skipped,xfailed,failed_tests"
  for s in $SITUATIONS; do row=$(nd_row "$WORK/logs/${s/:/_}.log"); echo "${s/:/,},$row"; done
} > "$WORK/tests.csv"
mv "$WORK/tests.csv" "$RESULTS/scipy_distro_tests.csv"; cat "$RESULTS/scipy_distro_tests.csv"
