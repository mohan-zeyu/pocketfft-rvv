#!/bin/bash
# common.sh - shared settings for the scripts in scripts/numpy_distro (sourced, not executed).
# Every path and tool below can be overridden from the environment.

ND_ROOT=${ND_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}

# --- distribution sysroot (unpacked .debs, never modified after unpacking)
SYSROOT=${SYSROOT:-/home/user/env/distro/plucky-riscv64}
DEB_CACHE=${DEB_CACHE:-/home/user/env/distro/debs-plucky-riscv64-numpy}
MIRROR=${MIRROR:-http://ports.ubuntu.com/ubuntu-ports}
SUITE=plucky

# --- work area (untracked): NumPy source, objects, overlays
WORK=${WORK:-$ND_ROOT/build/numpy_distro}
NUMPY_SRC=$WORK/src/numpy-2.2.3
OVERLAYS=$WORK/overlay
RESULTS=${RESULTS:-$ND_ROOT/results}

# --- names fixed by the distribution packages
PYVER=3.13
EXT_NAME=_pocketfft_umath.cpython-313-riscv64-linux-gnu.so
DIST_PACKAGES=$SYSROOT/usr/lib/python3/dist-packages
DISTRO_EXT=$DIST_PACKAGES/numpy/fft/$EXT_NAME
PYTHON_RV=$SYSROOT/usr/bin/python$PYVER

# --- QEMU user mode + instruction counting plugin
QEMU_RV=${QEMU_RV:-/opt/qemu/bin/qemu-riscv64}
PLUGIN_INSN=${PLUGIN_INSN:-/home/user/env/qemu-11.1.3/build/tests/tcg/plugins/libinsn.so}
CPU_NOV=${CPU_NOV:-rv64,v=false,zba=true,zbb=true,zbs=true}
cpu_v() { echo "rv64,v=true,vlen=$1,elen=64,zba=true,zbb=true,zbs=true"; }
# cpu_of <novec|vlenN> -> QEMU -cpu string
cpu_of() { case $1 in novec) echo "$CPU_NOV";; vlen*) cpu_v "${1#vlen}";; *) echo "unknown cpu tag $1" >&2; return 1;; esac; }

JOBS=${JOBS:-$(nproc)}

# Library directories that Ubuntu normally reaches through update-alternatives symlinks
# (libblas.so.3 / liblapack.so.3); the symlinks are created by a maintainer script, which
# `dpkg-deb -x` does not run, so the directories are put on the library path instead.
ND_LD_PATH=$SYSROOT/usr/lib/riscv64-linux-gnu/blas:$SYSROOT/usr/lib/riscv64-linux-gnu/lapack

# "setarch -R" if the host allows it (empty otherwise)
if [ -z "${ND_NOASLR+x}" ]; then
  if setarch "$(uname -m)" -R true 2>/dev/null; then ND_NOASLR="setarch $(uname -m) -R"; else ND_NOASLR=""; fi
fi

# pypath_for <variant> -> PYTHONPATH (variant "distro" = the package as shipped, no overlay)
pypath_for() {
  if [ "$1" = distro ]; then echo "$DIST_PACKAGES"; else echo "$OVERLAYS/$1:$DIST_PACKAGES"; fi
}

# run_py <variant> <cpu-tag> [qemu options ...] -- <python args ...>
# Runs the riscv64 CPython of the sysroot under QEMU with a clean environment.
run_py() {
  local variant=$1 cputag=$2; shift 2
  local qopts=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do qopts+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  # Byte code is cached outside the sysroot (PYTHONPYCACHEPREFIX), so the unpacked packages stay untouched.
  # Host address-space randomisation is switched off (setarch -R) and the hash seed fixed, which makes the
  # dynamic instruction count of a Python process repeatable from run to run.
  env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 $ND_NOASLR \
    "$QEMU_RV" -L "$SYSROOT" -cpu "$(cpu_of "$cputag")" "${qopts[@]}" \
    -E PYTHONHOME="$SYSROOT/usr" \
    -E PYTHONPATH="$(pypath_for "$variant")" \
    -E LD_LIBRARY_PATH="$ND_LD_PATH" \
    -E PYTHONPYCACHEPREFIX="$WORK/pycache" -E PYTHONNOUSERSITE=1 -E PYTHONHASHSEED=0 \
    -E OMP_NUM_THREADS=1 -E OPENBLAS_NUM_THREADS=1 \
    "$PYTHON_RV" "$@"
}

nd_log() { echo "[$(date +%H:%M:%S)] $*" >&2; }
# nd_row <log>: passed,failed,errors,skipped,xfailed,failed tests, from the end of pytest's output; an error if pytest did not come to its end
nd_row() {
  local last k n row=
  last=$(tail -1 "$1")
  grep -qE '(passed|failed|error).* in [0-9.]+s' <<<"$last" || { echo "$1: the tests did not come to their end" >&2; return 1; }
  for k in passed failed error skipped xfailed; do n=$(grep -oE "[0-9]+ $k" <<<"$last" | cut -d' ' -f1 || true); row=$row${n:-0},; done
  echo "$row$(sed -n 's/^FAILED \([^ ]*\).*/\1/p' "$1" | sed 's/.*\/tests\?\///' | paste -sd' ')"
}
