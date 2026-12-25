#!/usr/bin/env python3
"""The calls of bench/cycles.py on a real RISC-V machine: measured nanoseconds next to the estimate.

    RV_GXX=g++ RV_CLANGXX=clang++ python3 bench/board.py --core x60        -> results/board.csv, results/board.txt      (a quarter of an hour)

    --core x60|c920v2|x100|p870   whose estimate from results/cycles.csv to print beside the measured ratios
    --cpu N                       the processor to run on (taskset; default 2)
    --only TEXT                   only calls whose name contains TEXT
    --seconds S                   length of one measurement (default 0.1); every program runs five times, in turn with the others

One compiler is enough; the other one's columns are left out.  The second round's headers come from the git history; in a copy without it, or in a
shallow clone, the second round is left out, too.  The machine should be idle and its clock fixed (docs/hardware-run-guide.md).  NATIVE_RUNNER, a command to put before the programs, is for testing this script.
"""

import argparse
import csv
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "bench"), os.path.join(ROOT, "scripts")]
import cycles  # noqa: E402
import toolchain as tc  # noqa: E402

OUT = os.path.join(ROOT, "results", "board.csv")
RUNS = 5


def measure(prefix, call, codes, seconds):
    """{code: (repetitions, fastest, median)} in ns per call"""

    def run(code, reps):
        name, typ, shape, axes = call
        p = subprocess.run(
            prefix + [cycles.executable(code, name), name, typ, shape, axes, str(reps), "time"],
            capture_output=True,
            text=True,
        )
        if p.returncode:
            raise RuntimeError(f"{code} {call}: exit code {p.returncode} {p.stderr[-200:]}")
        return float(re.match(r"([\d.]+) ns", p.stdout)[1])

    reps = {}
    for code in codes:
        n = 1
        while run(code, n) * n < seconds * 1e9 / 8 and n < 1 << 24:
            n *= 4
        reps[code] = max(1, int(seconds * 1e9 / max(run(code, n), 1)))
    times = {code: [] for code in codes}
    for _ in range(RUNS):
        for code in codes:
            times[code].append(run(code, reps[code]))
    return {code: (reps[code], min(t), statistics.median(t)) for code, t in times.items()}


def estimates(core):
    path = os.path.join(ROOT, "results", "cycles.csv")
    if not core or not os.path.exists(path):
        return {}
    return {
        ((r["call"], r["type"], r["shape"], r["axes"]), r["code"]): float(r["cycles"])
        for r in csv.DictReader(open(path))
        if r["core"] == core
    }


def describe_machine():
    lines = [f"{platform.platform()}", *(tc.version(c) for c in (tc.GXX, tc.CLANGXX) if c)]
    if os.path.exists("/proc/cpuinfo"):
        lines += sorted(
            {x.strip() for x in open("/proc/cpuinfo") if re.match(r"isa|uarch|model name|mmu", x)}
        )
    return (
        "\n".join(
            lines
            + [
                f"commit {subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}"
            ]
        )
        + "\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--core", choices=("x60", "c920v2", "x100", "p870"))
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--only", default="")
    ap.add_argument("--seconds", type=float, default=0.1)
    a = ap.parse_args()
    missing = [c for c, (b, _) in cycles.BUILDS.items() if b not in tc.BUILDS]
    for c in missing:
        del cycles.BUILDS[c]
    if not cycles.BUILDS:
        raise SystemExit("no compiler: set RV_GXX or RV_CLANGXX (scripts/toolchain.py)")
    cycles.build()
    runner = os.environ.get("NATIVE_RUNNER", "").split()
    prefix = (
        ["taskset", "-c", str(a.cpu)] if shutil.which("taskset") and not runner else []
    ) + runner
    est, rows = estimates(a.core), []
    pairs = [
        (old, new, name)
        for old, new, name in (
            ("round 2", "now", "round 2 / now"),
            ("scalar", "now", "scalar / now"),
            ("GCC, round 2", "GCC, now", "GCC, round 2 / now"),
            ("GCC, scalar", "GCC, now", "GCC, scalar / now"),
        )
        if old in cycles.BUILDS and new in cycles.BUILDS
    ]
    print(
        f"{'':44s}{'ns now':>10s}"
        + "".join(f"{name:>20s}" for *_, name in pairs)
        + ("    (in brackets: the estimate)" if est else "")
    )
    for call in cycles.CALLS:
        if a.only not in call[0]:
            continue
        codes = [c for c in cycles.BUILDS if cycles.wanted(call, c, "x60")]
        t = measure(prefix, call, codes, a.seconds)
        rows += [
            [*call, c, n, f"{fast:.1f}", f"{median:.1f}"] for c, (n, fast, median) in t.items()
        ]
        line = f"{' '.join(call):44s}{t['now' if 'now' in t else 'GCC, now'][1]:10.0f}"
        for old, new, _ in pairs:
            e = est.get((call, old)), est.get((call, new))
            line += f"{t[old][1] / t[new][1]:12.2f}" + (
                f" ({e[0] / e[1]:5.2f})" if all(e) else " " * 8
            )
        print(line, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [["call", "type", "shape", "axes", "code", "repetitions", "ns_fastest", "ns_median"]]
            + rows
        )
    with open(OUT[:-4] + ".txt", "w") as f:
        f.write(describe_machine())
    print(f"wrote {OUT}: {len(rows)} rows")


if __name__ == "__main__":
    main()
