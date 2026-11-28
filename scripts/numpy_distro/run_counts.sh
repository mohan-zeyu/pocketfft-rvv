#!/bin/bash
# run_counts.sh - dynamic instruction counts of real numpy.fft calls (driver for np_fft_count.py), distribution
# module vs rebuilt modules, plus the output comparison against the distribution module.
#
#   scripts/numpy_distro/run_counts.sh
#
# Method: every (variant, cpu, case, n) is executed as a complete Python process under qemu-user with the
# libinsn plugin, three times: REPS=1 twice and REPS=N once. Reported per call:
#     insns_per_call = (insns(N) - insns(1)) / (N - 1)
# so interpreter start-up, imports and input generation cancel. The second REPS=1 run measures how repeatable a
# whole-process count is; noise_per_call = |insns(1) - insns(1, repeated)| / (N - 1) bounds the error of the
# quotient. Counts are instructions executed by the guest in user mode, not times.
#
# environment: COMBOS (variant:cpu pairs), LENGTHS, CASES_1D (see defaults below), BATCH=0 (no fft2d case),
#              ACCURACY=0 (no output comparison), COUNTS_CSV / ACCURACY_CSV (output files),
#              FORCE=1 (ignore cached raw results), JOBS
# output:      $RESULTS/numpy_distro_counts.csv, $RESULTS/numpy_distro_accuracy.csv,
#              $RESULTS/numpy_distro_logs/counts_accuracy.log; raw per-run files in $WORK/counts/raw
#              (a finished run is not repeated unless FORCE=1; raw files are keyed by the SHA256 of the
#              measured module, so results of an earlier build are never reused for a rebuilt module)
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# distro and both rvv builds on every CPU model; the two scalar control builds (see build_ext.sh) at VLEN 256.
# rvv-march-v:novec is not in the list: that module cannot run without V (see run_tests.sh).
COMBOS=${COMBOS:-distro:novec distro:vlen128 distro:vlen256 distro:vlen512
rvv:novec rvv:vlen128 rvv:vlen256 rvv:vlen512
rvv-march-v:vlen128 rvv-march-v:vlen256 rvv-march-v:vlen512
stock-rebuild:vlen256 norvv:vlen256}
LENGTHS=${LENGTHS:-1024 4096 65536 1000 44100 4099}
CASES_1D=${CASES_1D:-fft rfft irfft}
BATCH=${BATCH:-1}
BATCH_LEN=1024                     # fft2d: shape (64, 1024), axis=-1
ACCURACY=${ACCURACY:-1}
FORCE=${FORCE:-0}
VARIANTS=$(for x in $COMBOS; do echo "${x%%:*}"; done | awk '!seen[$0]++')

RAW=$WORK/counts/raw
DUMPS=$WORK/counts/dumps
SCRATCH=$WORK/counts/scratch
LOGDIR=$RESULTS/numpy_distro_logs
CSV=${COUNTS_CSV:-$RESULTS/numpy_distro_counts.csv}
ACC=${ACCURACY_CSV:-$RESULTS/numpy_distro_accuracy.csv}
mkdir -p "$RAW" "$DUMPS" "$SCRATCH" "$LOGDIR"
ulimit -c 0

# N of the REPS=N run: large enough that the N-run is dominated by the transforms even for the fastest build
reps_for() {  # <case> <n>
  if [ "$1" = fft2d ]; then echo 51; return; fi
  if   [ "$2" -le 1024 ]; then echo 2001
  elif [ "$2" -le 4099 ]; then echo 501
  else echo 51; fi
}
# modfile <variant> -> the extension module that variant runs; modtag <variant> -> <variant>-<sha256 prefix>
modfile() { if [ "$1" = distro ]; then echo "$DISTRO_EXT"; else echo "$OVERLAYS/$1/numpy/fft/$EXT_NAME"; fi; }
modtag() { echo "$1-$(sha256sum "$(modfile "$1")" | cut -c1-12)"; }
has_combo() { local x; for x in $COMBOS; do [ "$x" = "$1:$2" ] && return 0; done; return 1; }
cases_of() {  # all (case:n) pairs of one combination, in output order
  local n k
  for n in $LENGTHS; do for k in $CASES_1D; do echo "$k:$n"; done; done
  [ "$BATCH" = 1 ] && echo "fft2d:$BATCH_LEN"
  return 0
}

# count_one <variant> <cpu> <case> <n> <reps> <tag>   -> $RAW/<variant>_<cpu>_<case>_<n>_r<reps><tag>.txt
count_one() {
  local variant=$1 cputag=$2 case=$3 n=$4 reps=$5 tag=$6
  local key; key=$(modtag "$variant")_${cputag}_${case}_${n}_r${reps}${tag}
  local out=$RAW/$key.txt
  if [ "$FORCE" != 1 ] && grep -q '^insns=[0-9][0-9]* rc=0 ' "$out" 2>/dev/null; then return 0; fi
  local dir=$SCRATCH/$key; mkdir -p "$dir"
  local line rc=0
  line=$(cd "$dir" && run_py "$variant" "$cputag" -plugin "$PLUGIN_INSN,inline=on" -d plugin -D "$dir/insn.log" \
           -- -P "$HERE/np_fft_count.py" run "$case" "$n" "$reps" 2>"$dir/stderr.log") || rc=$?
  local total; total=$(grep -oE 'total insns: *[0-9]+' "$dir/insn.log" 2>/dev/null | grep -oE '[0-9]+' | tail -1)
  echo "insns=${total:-NA} rc=$rc $line" > "$out"
  [ "$rc" = 0 ] || echo "FAILED rc=$rc: $key ($(tail -1 "$dir/stderr.log" 2>/dev/null))" >&2
}
dump_one() {  # <variant> <cpu>
  local out; out=$DUMPS/$(modtag "$1")_$2.npz
  if [ "$FORCE" != 1 ] && [ -s "$out" ]; then return 0; fi
  (cd "$SCRATCH" && run_py "$1" "$2" -- -P "$HERE/np_fft_count.py" dump "$out") > "${out%.npz}.log" 2>&1 \
    || echo "FAILED dump $1 $2" >&2
}
export -f count_one dump_one run_py cpu_of cpu_v pypath_for modfile modtag
export RAW DUMPS SCRATCH FORCE HERE PLUGIN_INSN QEMU_RV SYSROOT CPU_NOV ND_NOASLR DIST_PACKAGES OVERLAYS ND_LD_PATH WORK PYTHON_RV
export DISTRO_EXT EXT_NAME

# --- warm the byte-code cache once per variant, sequentially, so that no counted run compiles .py files
for v in $VARIANTS; do
  c=$(for x in $COMBOS; do [ "${x%%:*}" = "$v" ] && echo "${x##*:}"; done | head -1)
  (cd "$SCRATCH" && run_py "$v" "$c" -- -P "$HERE/np_fft_count.py" run fft 8 1) > "$SCRATCH/warm_$v.log" 2>&1 \
    || { echo "warm-up run failed for $v (see $SCRATCH/warm_$v.log)" >&2; exit 1; }
done

# --- job lists
JOBFILE=$SCRATCH/jobs.txt; DUMPJOBS=$SCRATCH/dumpjobs.txt
: > "$JOBFILE"; : > "$DUMPJOBS"
for combo in $COMBOS; do
  v=${combo%%:*}; c=${combo##*:}
  [ "$ACCURACY" = 1 ] && echo "$v $c" >> "$DUMPJOBS"
  for entry in $(cases_of); do
    k=${entry%%:*}; n=${entry##*:}; N=$(reps_for "$k" "$n")
    echo "$v $c $k $n 1 a" >> "$JOBFILE"; echo "$v $c $k $n 1 b" >> "$JOBFILE"; echo "$v $c $k $n $N a" >> "$JOBFILE"
  done
done
nd_log "$(wc -l < "$JOBFILE") counted runs, $(wc -l < "$DUMPJOBS") output dumps, $JOBS in parallel"
xargs -P "$JOBS" -L 1 bash -c 'count_one "$@"' _ < "$JOBFILE"
[ -s "$DUMPJOBS" ] && xargs -P "$JOBS" -L 1 bash -c 'dump_one "$@"' _ < "$DUMPJOBS"
nd_log "runs finished"

# --- counts CSV (every number comes from the raw files written above)
status=0
get_insns() { sed -n 's/^insns=\([0-9][0-9]*\) rc=0 .*/\1/p' "$RAW/$1.txt" 2>/dev/null; }
get_field() { grep -oE "(^| )$2=[^ ]+" "$RAW/$1.txt" 2>/dev/null | head -1 | cut -d= -f2-; }
TMPCSV=$SCRATCH/counts_nodistro.csv
: > "$TMPCSV"
for combo in $COMBOS; do
  v=${combo%%:*}; c=${combo##*:}
  for entry in $(cases_of); do
    k=${entry%%:*}; n=${entry##*:}; N=$(reps_for "$k" "$n")
    base=$(modtag "$v")_${c}_${k}_${n}
    i1=$(get_insns "${base}_r1a"); i1b=$(get_insns "${base}_r1b"); iN=$(get_insns "${base}_r${N}a")
    shape=$(get_field "${base}_r${N}a" shape); mod=$(get_field "${base}_r${N}a" module)
    cs1=$(get_field "${base}_r1a" checksum); csN=$(get_field "${base}_r${N}a" checksum)
    if [ -z "$i1" ] || [ -z "$i1b" ] || [ -z "$iN" ]; then
      echo "MISSING/FAILED measurement: $v $c $k $n" >&2; status=1
      echo "$v,$c,$k,$n,,$N,$i1,$i1b,$iN,,," >> "$TMPCSV"; continue
    fi
    # the module that was measured must be the one the row claims
    want=$(modfile "$v")
    [ "$mod" = "$want" ] || { echo "WRONG MODULE for $v $c $k $n: $mod" >&2; status=1; }
    [ "$cs1" = "$csN" ] || { echo "checksum differs between REPS=1 and REPS=$N: $v $c $k $n" >&2; status=1; }
    per=$(awk -v a="$iN" -v b="$i1" -v n="$N" 'BEGIN {printf "%.0f", (a - b) / (n - 1)}')
    noise=$(awk -v a="$i1" -v b="$i1b" -v n="$N" 'BEGIN {d = a - b; if (d < 0) d = -d; printf "%.0f", d / (n - 1)}')
    echo "$v,$c,$k,$n,$shape,$N,$i1,$i1b,$iN,$per,$noise" >> "$TMPCSV"
  done
done
{
  echo "variant,cpu,case,n,out_shape,reps_N,insns_1,insns_1_repeat,insns_N,insns_per_call,noise_per_call,distro_insns_per_call,distro_over_variant"
  awk -F, 'NR == FNR { if ($1 == "distro") d[$2 "," $3 "," $4] = $10; next }
           { r = d[$2 "," $3 "," $4]; q = (r != "" && $10 != "" && $10 > 0) ? sprintf("%.3f", r / $10) : "";
             print $0 "," r "," q }' "$TMPCSV" "$TMPCSV"
} > "$CSV"
nd_log "wrote $CSV ($(($(wc -l < "$CSV") - 1)) rows)"

# --- outputs of every rebuilt module vs the distribution module on the same emulated CPU
if [ "$ACCURACY" = 1 ]; then
  ACCLOG=$LOGDIR/counts_accuracy.log
  : > "$ACCLOG"
  echo "comparison,variant,cpu,case,n,dtype,max_rel_err,tolerance,status" > "$ACC"
  for combo in $COMBOS; do
    v=${combo%%:*}; c=${combo##*:}
    [ "$v" = distro ] && continue
    ref=$DUMPS/$(modtag distro)_$c.npz; new=$DUMPS/$(modtag "$v")_$c.npz
    if ! has_combo distro "$c" || [ ! -s "$ref" ] || [ ! -s "$new" ]; then
      echo "MISSING dump for $v $c (or no distro:$c in COMBOS)" | tee -a "$ACCLOG" >&2; status=1; continue
    fi
    part=$SCRATCH/acc_${v}_$c.csv; rm -f "$part"
    (cd "$SCRATCH" && run_py distro novec -- -P "$HERE/np_fft_count.py" compare "$ref" "$new" "${v}@${c}-vs-distro@${c}" "$part") >> "$ACCLOG" 2>&1 \
      || { echo "ACCURACY FAILURE: $v $c (see $ACCLOG)" >&2; status=1; }
    [ -f "$part" ] && tail -n +2 "$part" | sed "s/^\([^,]*\),/\1,$v,$c,/" >> "$ACC"
  done
  grep -a 'max relative error' "$ACCLOG" >&2
  nd_log "wrote $ACC"
fi
nd_log "status $status"
exit $status
