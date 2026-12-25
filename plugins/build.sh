#!/usr/bin/env bash
# Build the QEMU plugin rvvcost against the plugin header of the QEMU source tree (QSRC): cycles estimated from
# measured costs, and a cache simulation. It is used through rvvcost.py.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
QSRC=${QSRC:-/home/user/env/qemu-11.1.3}
[ -f "$QSRC/include/plugins/qemu-plugin.h" ] || { echo "set QSRC to a QEMU source tree (include/plugins/qemu-plugin.h)" >&2; exit 1; }
mkdir -p "$ROOT/build/plugins"
so=$ROOT/build/plugins/librvvcost.so
# shellcheck disable=SC2046  # pkg-config prints several options
gcc -O2 -shared -fPIC $(pkg-config --cflags glib-2.0) -I"$QSRC/include/plugins" "$ROOT/plugins/rvvcost.c" -o "$so" $(pkg-config --libs glib-2.0)
echo "built $so"
