#!/usr/bin/env python3
"""c2c, r2c and c2r against FFTW 3: single lines up to 2^20 points, rows, strides, in place.

    scripts/fetch_fftw.sh && python3 scripts/check_fftw.py        -> results/check_fftw.csv      (JOBS processes)
    python3 scripts/check_fftw.py --max-n 4096                    shorter lines only, no file

tests/fft_check.cpp runs both libraries in one process.  FFTW works in double precision without vector code of its own.  Error of a
case: the largest absolute error divided by the largest number of the reference; it must not exceed 1e-5 (float and double).
Toolchain selection: scripts/toolchain.py.
"""

import argparse
import concurrent.futures as cf
import csv
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toolchain as tc  # noqa: E402

OUT = os.path.join(tc.ROOT, "build", "check_fftw")
FFTW = os.path.join(tc.ROOT, "build", "fftw-riscv64")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int)
    a = ap.parse_args()
    if not os.path.exists(os.path.join(FFTW, "lib", "libfftw3.a")):
        raise SystemExit("no FFTW: run scripts/fetch_fftw.sh")
    os.makedirs(OUT, exist_ok=True)
    names = [
        b
        for b in ("gcc-scalar", "clang-whole", "gcc-whole", "clang-dispatch", "gcc-dispatch")
        if b in tc.BUILDS
    ]
    tc.build(
        names,
        OUT,
        src="tests/fft_check.cpp",
        exe="fft_check",
        extra={n: [os.path.join(FFTW, "lib", "libfftw3.a")] for n in names},
        flags=("-O2", "-DHAVE_FFTW", "-I", os.path.join(FFTW, "include")),
    )
    configs = [
        (b, v)
        for b in names
        for v in (
            (128,)
            if b == "gcc-scalar"
            else (128, 256, 512, 1024) + (("nov",) if b.endswith("dispatch") else ())
        )
    ]

    def run(config):
        b, v = config
        out = os.path.join(OUT, f"{b}_{v}.csv")
        if os.path.exists(out):
            os.remove(out)
        cmd = [
            tc.QEMU,
            "-cpu",
            tc.cpu(v),
            os.path.join(OUT, f"fft_check_{b}"),
            "--label",
            b,
            "--csv",
            out,
        ] + (["--max-n", str(a.max_n)] if a.max_n else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        with open(out, newline="") as f:
            r = list(csv.DictReader(f))
        worst = {
            t: max(float(y["max_err_norm"]) for y in r if y["type"] == t)
            for t in ("double", "float")
        }
        bad = sum(y["status"] != "PASS" for y in r)
        if p.returncode or bad:
            print(
                "FAILED",
                " ".join(cmd),
                *(p.stdout + p.stderr).splitlines()[-12:],
                sep="\n  ",
                flush=True,
            )
        return dict(
            build=b,
            cpu="no V" if v == "nov" else f"VLEN {v}",
            cases=len(r),
            longest=max(int(y["n"]) for y in r),
            failed=bad,
            exit_code=p.returncode,
            worst_double=f"{worst['double']:.3g}",
            worst_float=f"{worst['float']:.3g}",
        )

    with cf.ThreadPoolExecutor(tc.JOBS) as ex:
        rows = list(ex.map(run, configs))
    for r in rows:
        print(
            f"{r['build']:14s} {r['cpu']:9s} {r['cases']:5d} cases up to {r['longest']} points, {r['failed']} failed, worst error double {r['worst_double']} float {r['worst_float']}"
        )
    if not a.max_n:
        with open(os.path.join(tc.ROOT, "results", "check_fftw.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    bad = sum(r["failed"] != 0 or r["exit_code"] != 0 for r in rows)
    print(f"{len(rows)} runs, {bad} failed")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
