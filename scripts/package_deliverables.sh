#!/bin/bash
# Assemble a hand-over package: the files of this repository as they are now, in the same places, without git and without build/:
#   package_deliverables.sh [directory]
# The default directory is build/deliverables; an existing one is not overwritten.  Everything in it works as in the repository, except what
# compiles the second round from the git history (bench/cycles.py needs it, bench/board.py leaves the second round out).
set -euo pipefail
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); DST=${1:-$SRC/build/deliverables}
[ ! -e "$DST" ] || { echo "$DST exists already" >&2; exit 1; }
python3 "$SRC/scripts/make_single_header.py"
mkdir -p "$DST"
git -C "$SRC" ls-files -z --cached --others --exclude-standard | tar -C "$SRC" --null -T - -cf - | tar -C "$DST" -xf -
git -C "$SRC" log --oneline > "$DST/git-history.txt"
du -sh "$DST"; find "$DST" -maxdepth 1 | sort
