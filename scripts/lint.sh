#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
#
# Check the style of the files of this project, or correct it. Files of others are left alone: a
# file belongs to this project if it has its copyright line.
#
#   scripts/lint.sh            check; exit status 1 if anything is wrong
#   scripts/lint.sh --format   format the C++ and Python files
#
# C++: clang-format 18 (.clang-format). Python: ruff (ruff.toml). Shell: shellcheck (.shellcheckrc).
set -euo pipefail

die() {
  echo "lint.sh: $*" >&2
  exit 1
}

# The help is the comment at the top, below the licence.
usage() {
  awk 'NR > 4 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"
}

# own_files <pattern of git>...: the files of this project, separated by zero bytes. dist/ is
# generated.
own_files() {
  git grep -lzE "Copyright \(C\) 2026 the .*pocketfft-rvv" -- "$@" ':!dist'
}

# Programs and scripts that do not say whose they are and under which licence
without_licence() {
  git grep -L SPDX-License-Identifier: -- Makefile '*.c' '*.cpp' '*.h' '*.py' '*.sh' '*.toml' \
    '*.yml' ':!upstream' ':!pocketfft_hdronly.h' ':!dist' || true
}

# Programs that begin with #! but cannot be started
not_executable() {
  local mode file
  while read -r mode _ _ file; do
    [[ $mode == 100755 || $(head -c 2 "$file" | tr -d '\0') != '#!' ]] || echo "$file"
  done < <(git ls-files --stage -- ':!upstream')
}

format=0
case ${1:-} in
  "") ;;
  --format) format=1 ;;
  -h | --help) usage; exit ;;
  *) usage >&2; exit 2 ;;
esac

clang_format=$(command -v clang-format-18 || command -v clang-format) ||
  die "clang-format is missing (Ubuntu: apt-get install clang-format-18)"
command -v ruff > /dev/null || die "ruff is missing (pipx install ruff)"
command -v shellcheck > /dev/null ||
  die "shellcheck is missing (Ubuntu: apt-get install shellcheck)"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if ((format)); then
  own_files '*.c' '*.cpp' '*.h' | xargs -0 "$clang_format" -i
  ruff check --fix
  ruff format
  exit
fi

failed=0
own_files '*.c' '*.cpp' '*.h' | xargs -0 "$clang_format" --dry-run -Werror || failed=1
ruff format --check || failed=1
ruff check || failed=1
own_files '*.sh' | xargs -0 shellcheck || failed=1
while IFS= read -r file; do
  echo "$file: no licence line"
  failed=1
done < <(without_licence)
while IFS= read -r file; do
  echo "$file: has #! but is not executable"
  failed=1
done < <(not_executable)
exit "$failed"
