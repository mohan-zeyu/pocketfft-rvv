#!/bin/bash
# run_all.sh - the whole distribution-NumPy experiment in one go:
#   fetch_sysroot.sh -> build_ext.sh -> run_tests.sh -> run_counts.sh -> make_tables.py
#
#   scripts/numpy_distro/run_all.sh
#   PFFT_HEADERS=/path/to/headers scripts/numpy_distro/run_all.sh        # other headers than git HEAD
#   CXX="clang++-20 --target=riscv64-linux-gnu" scripts/numpy_distro/run_all.sh
#
# All parameters of the individual scripts (PFFT_HEADERS, CXX, MARCH, MARCH_V, CXXFLAGS_COMMON, SYSROOT, WORK,
# RESULTS, JOBS, ...) are passed through the environment. The steps keep going after a failing step so that
# the CSV files always describe what happened; the exit status is non-zero if any step failed.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
rc=0
"$HERE/fetch_sysroot.sh" || exit 1
"$HERE/build_ext.sh"     || exit 1
"$HERE/run_tests.sh"     || { echo "run_tests.sh: unexpected results" >&2; rc=1; }
"$HERE/run_counts.sh"    || { echo "run_counts.sh: failures" >&2; rc=1; }
# the directory of this repository does not belong into its own results: "." stands for it
ROOT=${ND_ROOT:-$(cd "$HERE/../.." && pwd)}; OUT=${RESULTS:-$ROOT/results}
sed -i "s|$ROOT|.|g" "$OUT"/numpy_distro_logs/* "$OUT"/numpy_distro_*.csv
python3 "$HERE/make_tables.py" || rc=1
exit $rc
