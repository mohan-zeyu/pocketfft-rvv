#!/usr/bin/env bash
# Build the QEMU plugins against the plugin header of the QEMU source tree (QSRC):
#   rvvcost    cycles estimated from measured costs, and a cache simulation (used through rvvcost.py)
#   rvvclass   counts per class of instruction (harness/rvvclass.c)
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
QSRC=${QSRC:-/home/user/env/qemu-11.1.3}
[ -f "$QSRC/include/plugins/qemu-plugin.h" ] || { echo "set QSRC to a QEMU source tree (include/plugins/qemu-plugin.h)" >&2; exit 1; }
mkdir -p "$ROOT/build/plugins"
for p in plugins/rvvcost harness/rvvclass; do
  so=$ROOT/build/plugins/lib$(basename $p).so
  gcc -O2 -shared -fPIC $(pkg-config --cflags glib-2.0) -I"$QSRC/include/plugins" "$ROOT/$p.c" -o "$so" $(pkg-config --libs glib-2.0)
  echo "built $so"
done
