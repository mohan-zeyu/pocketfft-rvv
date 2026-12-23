#!/bin/bash
# Assemble a hand-over package (sources, single-file form, patch, documents, tests, results): package_deliverables.sh [directory]
# The default directory is build/deliverables; an existing one is not overwritten.
set -euo pipefail
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); DST=${1:-$SRC/build/deliverables}
[ ! -e "$DST" ] || { echo "$DST exists already" >&2; exit 1; }
mkdir -p "$DST/source"
python3 "$SRC/scripts/make_single_header.py"
cp "$SRC"/pocketfft_hdronly.h "$SRC"/pocketfft_rvv.h "$SRC"/dist/pocketfft_hdronly_rvv.h "$SRC"/dist/pocketfft_hdronly.rvv.patch \
   "$SRC"/upstream/pocketfft_hdronly.upstream.h "$DST/source/"
cp "$SRC/README.md" "$DST/"
for d in docs tests bench scripts plugins results; do cp -r "$SRC/$d" "$DST/"; done
git -C "$SRC" log --oneline > "$DST/results/git-history.txt"
du -sh "$DST"; find "$DST" -maxdepth 2 | sort
