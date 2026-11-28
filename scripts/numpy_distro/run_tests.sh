#!/bin/bash
# run_tests.sh - run NumPy's own FFT tests (numpy/fft/tests: test_pocketfft.py, test_helper.py) under qemu-user
# on the distribution's NumPy with the FFT extension module as shipped and with each rebuilt module.
#
#   scripts/numpy_distro/run_tests.sh [variant:cpu ...]
#
#   variant  distro | stock-rebuild | norvv | rvv | rvv-march-v      (see build_ext.sh)
#   cpu      novec (rv64gc + zba/zbb/zbs, no V) | vlen128 | vlen256 | vlen512 | vlen1024
#
# Output: $RESULTS/numpy_distro_tests.csv (one row per situation) and $RESULTS/numpy_distro_logs/<situation>.log
# (complete pytest -v output; the "ND_" lines state the module file that was imported, its SHA256 and the file
# the dynamic loader mapped). Each run also counts executed instructions with QEMU's libinsn plugin, total and
# those whose disassembly starts with "vset" (vsetvli / vsetivli / vsetvl): a non-zero value shows that vector
# code really ran in that situation. (The second pattern, "ecall", is only there because libinsn of QEMU 11.1
# crashes at exit when a match pattern was given and no instruction matched at all.)
# A situation that dies from a signal (e.g. SIGILL) is recorded as such, with the number of tests that had
# passed before; nothing is retried or hidden. Exit status: 0 if every situation behaved as expected
# (EXPECT_CRASH lists the situations expected to crash), 1 otherwise.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

DEFAULT_SITUATIONS="distro:novec stock-rebuild:novec norvv:novec
rvv:novec rvv:vlen128 rvv:vlen256 rvv:vlen512 rvv:vlen1024
distro:vlen256 stock-rebuild:vlen256 norvv:vlen256
rvv-march-v:novec rvv-march-v:vlen128 rvv-march-v:vlen256 rvv-march-v:vlen512 rvv-march-v:vlen1024"
SITUATIONS=${*:-$DEFAULT_SITUATIONS}
# a module whose whole translation unit was compiled with V cannot run on a CPU without V
EXPECT_CRASH=${EXPECT_CRASH-rvv-march-v:novec}
TEST_TARGETS=${TEST_TARGETS:-numpy.fft.tests}
TIMEOUT=${TIMEOUT:-3600}

LOGDIR=$RESULTS/numpy_distro_logs
CSV=$RESULTS/numpy_distro_tests.csv
RUNDIR=$WORK/tests
mkdir -p "$LOGDIR" "$RUNDIR"
ulimit -c 0

run_one() {
  local sit=$1 variant=${1%%:*} cputag=${1##*:}
  local name=${variant}_${cputag}
  local dir=$RUNDIR/$name log=$LOGDIR/$name.log
  mkdir -p "$dir/tmp"
  rm -f "$dir/insn.log" "$dir/status"
  local t0=$SECONDS rc=0
  (
    cd "$dir" || exit 97
    echo "ND_SITUATION $sit"
    echo "ND_QEMU $("$QEMU_RV" --version | head -1) -cpu $(cpu_of "$cputag")"
    echo "ND_PYTHONPATH $(pypath_for "$variant")"
    [ "$variant" = distro ] || sed 's/^/ND_BUILD /' "$OVERLAYS/$variant/BUILD_INFO.txt"
    export -f run_py cpu_of cpu_v pypath_for
    export QEMU_RV SYSROOT CPU_NOV ND_NOASLR DIST_PACKAGES OVERLAYS ND_LD_PATH WORK PYTHON_RV
    timeout "$TIMEOUT" bash -c 'run_py "$@"' _ "$variant" "$cputag" \
      -plugin "$PLUGIN_INSN,inline=on,match=vset,match=ecall" -d plugin -D "$dir/insn.log" -E TMPDIR="$dir/tmp" \
      -- -P -u "$HERE/fft_tests_main.py" $TEST_TARGETS
    rc=$?
    echo "ND_EXIT_STATUS $rc"
    exit $rc
  ) > "$log" 2>&1
  rc=$?
  {
    echo "ND_INSNS total=$(grep -oE 'total insns: *[0-9]+' "$dir/insn.log" 2>/dev/null | grep -oE '[0-9]+' | tail -1)" \
         "vset=$(grep -oE 'Match: vset, hits [0-9]+' "$dir/insn.log" 2>/dev/null | grep -oE '[0-9]+$' | tail -1)"
    echo "ND_WALL_SECONDS $((SECONDS - t0))"
  } >> "$log"
  echo "$rc" > "$dir/status"
  nd_log "done $sit exit=$rc ($((SECONDS - t0)) s)"
}

nd_log "situations: $(echo $SITUATIONS)"
running=0
for sit in $SITUATIONS; do
  run_one "$sit" &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then wait -n; running=$((running - 1)); fi
done
wait

# --- one CSV row per situation, everything taken from the logs
overall=0
{
  echo "situation,variant,cpu,outcome,passed,failed,errors,skipped,xfailed,xpassed,exit_status,module_sha256,module_file,vset_insns_executed,total_insns,wall_s,log"
  for sit in $SITUATIONS; do
    variant=${sit%%:*}; cputag=${sit##*:}; name=${variant}_${cputag}; log=$LOGDIR/$name.log
    rc=$(cat "$RUNDIR/$name/status" 2>/dev/null || echo NA)
    res=$(grep -a '^ND_RESULT ' "$log" | tail -1)
    get() { echo "$res" | grep -oE "(^| )$1=[0-9]+" | grep -oE '[0-9]+$'; }
    modfile=$(grep -a '^ND_MODULE_FILE ' "$log" | tail -1 | cut -d' ' -f2-)
    modsha=$(grep -a '^ND_MODULE_SHA256 ' "$log" | tail -1 | cut -d' ' -f2)
    insn=$(grep -a '^ND_INSNS ' "$log" | tail -1)
    total=$(echo "$insn" | grep -oE 'total=[0-9]+' | grep -oE '[0-9]+'); vset=$(echo "$insn" | grep -oE 'vset=[0-9]+' | grep -oE '[0-9]+')
    wall=$(grep -a '^ND_WALL_SECONDS ' "$log" | tail -1 | cut -d' ' -f2)
    if [ -n "$res" ]; then
      p=$(get passed); f=$(get failed); e=$(get error); s=$(get skipped); xf=$(get xfailed); xp=$(get xpassed)
      if [ "$rc" = 0 ] && [ "$f" = 0 ] && [ "$e" = 0 ]; then outcome=pass; else outcome=fail; fi
    else
      # no pytest summary: the process died; count what had passed/failed so far from the -v lines
      p=$(grep -acE ' PASSED( |$)' "$log"); f=$(grep -acE ' FAILED( |$)' "$log"); e=$(grep -acE ' ERROR( |$)' "$log")
      s=$(grep -acE ' SKIPPED( |$)' "$log"); xf=0; xp=0
      case $rc in
        124) outcome="timeout";;
        132) outcome="crash-SIGILL";;
        139) outcome="crash-SIGSEGV";;
        134) outcome="crash-SIGABRT";;
        *)   outcome="crash-exit$rc";;
      esac
    fi
    expected=pass
    for x in $EXPECT_CRASH; do [ "$x" = "$sit" ] && expected=crash; done
    case "$expected:$outcome" in pass:pass|crash:crash-*) ;; *) overall=1;; esac
    echo "$sit,$variant,$cputag,$outcome,$p,$f,$e,$s,$xf,$xp,$rc,$modsha,$modfile,${vset:-},${total:-},${wall:-},results/numpy_distro_logs/$name.log"
  done
} > "$CSV"
cut -d, -f1,4-11,14-16 "$CSV" | awk -F, '{printf "%-26s %-13s %6s %6s %6s %7s %7s %7s %11s %14s %14s %6s\n", $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}' >&2
nd_log "wrote $CSV; logs in $LOGDIR; overall $([ $overall = 0 ] && echo 'as expected' || echo 'UNEXPECTED RESULTS')"
exit $overall
