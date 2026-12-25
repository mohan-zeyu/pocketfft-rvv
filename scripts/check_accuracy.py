#!/usr/bin/env python3
"""The largest rounding error of every transform over many lengths, in units of epsilon, next to that of the scalar code.

    scripts/check_accuracy.py             all lengths to 64, primes to 257, twice the primes, mixed lengths to 1000, constant lines of some
                                          longer lengths with a large prime factor -> results/accuracy.csv (5 minutes)
    scripts/check_accuracy.py --quick     CI tier: the primes that have a method of their own, one VLEN, no file

tests/accuracy_check.cpp explains the inputs: random numbers, a constant, similar numbers, an impulse.  The reference is the scalar code
in long double.  Fails if a relative rms error is above 4 epsilon with vector code; the scalar code is measured, not judged.
"""

import argparse
import concurrent.futures as cf
import csv
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toolchain as tc  # noqa: E402

OUT = os.path.join(tc.ROOT, "build", "arrays")
PRIMES = [p for p in range(3, 258) if all(p % q for q in range(2, p))]
MIXED = [
    72,
    81,
    90,
    96,
    100,
    105,
    121,
    125,
    128,
    143,
    144,
    150,
    169,
    180,
    192,
    200,
    209,
    225,
    240,
    243,
    250,
    256,
    289,
    300,
    320,
    361,
    375,
    384,
    400,
    437,
    480,
    500,
    512,
    600,
    625,
    640,
    667,
    729,
    768,
    899,
    1000,
]
LONG = [1203, 1329, 2305, 2933, 3409, 3987, 5401, 6010]
LIMIT = 4


def run(job):
    build, vlen, lengths = job
    p = subprocess.run(
        [
            tc.QEMU,
            "-cpu",
            tc.cpu(vlen),
            os.path.join(OUT, f"accuracy_check_{build}"),
            str(LIMIT),
            *map(str, lengths),
        ],
        capture_output=True,
        text=True,
    )
    rows = re.findall(
        r"^(double|float) +(one line|16 lines) +(\S+(?: \S+)?) +(\S+) +(\S+) eps at n = (\d+)",
        p.stdout,
        re.M,
    )
    if not rows or "lengths," not in p.stdout:
        raise SystemExit(f"{job[:2]}: exit code {p.returncode}\n{p.stdout[-500:]}{p.stderr[-500:]}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    lengths = (
        [1, 2, 13, 23, 47, 61, 97, 127, 179, 199, 239, 251, 254, 478]
        if a.quick
        else sorted({*range(1, 65), *PRIMES, *(2 * p for p in PRIMES if p > 31), *MIXED, *LONG})
    )
    configs = [
        (b, v)
        for b, v in (
            [("gcc-dispatch", 256)]
            if a.quick
            else [
                ("gcc-dispatch", 128),
                ("gcc-dispatch", 256),
                ("clang-whole", 512),
                ("gcc-scalar", 256),
            ]
        )
        if b in tc.BUILDS
    ]
    tc.build(
        sorted({b for b, _ in configs}),
        OUT,
        src="tests/accuracy_check.cpp",
        exe="accuracy_check",
        flags=("-O2", "-Wall", "-Wextra", "-Werror", "-DPOCKETFFT_CACHE_SIZE=16"),
        extra={"gcc-scalar": ["-Wno-maybe-uninitialized"]},
    )  # GCC 14 sees one in upstream's Bluestein transform; it is none
    parts = 1 if a.quick else 6  # every sixth length: jobs of about the same size
    jobs = [(b, v, lengths[k::parts]) for b, v in configs for k in range(parts)]
    worst = {}
    with cf.ThreadPoolExecutor(tc.JOBS) as ex:
        for (build, vlen, _), rows in zip(jobs, ex.map(run, jobs)):
            for number, lines, transform, kind, eps, n in rows:
                key = (
                    build,
                    "" if build == "gcc-scalar" else str(vlen),
                    number,
                    lines,
                    transform,
                    kind,
                )
                worst[key] = max(worst.get(key, (-1.0, 0)), (float(eps), int(n)))
    bad = {k: v for k, v in worst.items() if k[0] != "gcc-scalar" and not v[0] <= LIMIT}
    for kind in ("random", "constant", "similar", "impulse"):
        print(
            f"{kind:9s}",
            *(
                f"{'scalar' if b == 'gcc-scalar' else f'{b} VLEN {v}'}: {max(e for k, (e, _) in worst.items() if k[0] == b and k[1] in ('', str(v)) and k[5] == kind):.2f} eps"
                for b, v in configs
            ),
            sep="  ",
        )
    for k, v in bad.items():
        print("FAILED", *k, *v)
    if not a.quick:
        with open(os.path.join(tc.ROOT, "results", "accuracy.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["build", "vlen", "type", "lines", "transform", "input", "worst_eps", "n"])
            w.writerows([*k, f"{e:.2f}", n] for k, (e, n) in worst.items())
    print(
        f"{len(lengths)} lengths, {len(configs)} configurations, {len(bad)} rows above {LIMIT} epsilon"
    )
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
