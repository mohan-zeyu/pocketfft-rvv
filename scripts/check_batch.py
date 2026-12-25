#!/usr/bin/env python3
"""Batched transforms (rows x n, last axis: the shape of numpy.fft.fft(x, axis=-1)): correctness against NumPy
and dynamic instructions per call.

    scripts/check_batch.py [--clang clang++-19]      -> results/batch_insns.csv

Builds of bench/batch_dump.cpp:
  scalar            rv64gc, RVV compiled out                                   (CPU without V)
  dispatch          rv64gc unit, kernels selected at run time                  (VLEN 128 / 256 / 512)
  whole             unit compiled with V everywhere                              (VLEN 256)
Counts: (instructions of 5 repetitions - instructions of 1) / 4, QEMU libinsn plugin. Each configuration's
output is also compared with numpy.fft; the CSV holds the largest relative error.
Without the plugin (PLUGIN_INSN unset, as in CI) only the comparison with NumPy is made and no file is written.
"""

import argparse
import concurrent.futures as cf
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toolchain as tc  # noqa: E402

SHAPES = [(8, 4096), (64, 1000), (64, 1024), (512, 256), (64, 4410), (5, 1024)]


def run(exe, v, kind, rows, n, reps, pre, count):
    cmd = [tc.QEMU, "-cpu", tc.cpu(v)]
    log = pre + ".log"
    if count:
        cmd += ["-plugin", tc.PLUGIN_INSN, "-d", "plugin", "-D", log]
    p = subprocess.run(
        cmd + [exe, kind, str(rows), str(n), pre, str(reps)], capture_output=True, text=True
    )
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} {exe} rc={p.returncode}")
    if count:
        return next(int(line.split(":")[-1]) for line in open(log) if "total insns" in line)


def one(name, exe, v, kind, rows, n, tmp, count):
    pre = os.path.join(tmp, f"{name}_{v}_{kind}_{rows}_{n}")
    a = run(exe, v, kind, rows, n, 1, pre, count)
    if kind == "c2c":
        x = np.fromfile(pre + ".in", dtype=np.complex128).reshape(rows, n)
        ref = np.fft.fft(x, axis=-1)
    else:
        x = np.fromfile(pre + ".in", dtype=np.float64).reshape(rows, n)
        ref = np.fft.rfft(x, axis=-1)
    y = np.fromfile(pre + ".out", dtype=np.complex128).reshape(ref.shape)
    err = float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))
    if not count:
        return "", err
    b = run(exe, v, kind, rows, n, 5, pre, True)
    return (b - a) // 4, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clang", default=tc.CLANGXX)
    ap.add_argument("--out", default=os.path.join(tc.ROOT, "results", "batch_insns.csv"))
    a = ap.parse_args()
    count = bool(tc.PLUGIN_INSN)
    if a.clang:
        for k in list(tc.BUILDS):
            if k.startswith("clang"):
                tc.BUILDS[k][0] = a.clang
    names = []
    for comp in ("gcc", "clang"):
        if f"{comp}-whole" in tc.BUILDS:
            names += [f"{comp}-scalar", f"{comp}-dispatch", f"{comp}-whole"]
    exes = tc.build(
        names, os.path.join(tc.ROOT, "build", "batch"), src="bench/batch_dump.cpp", exe="batch_dump"
    )
    ver = {
        "gcc": tc.version(tc.GXX) if tc.GXX else "",
        "clang": tc.version(a.clang) if a.clang else "",
    }
    jobs = []
    for name in names:
        comp, mode = name.split("-", 1)
        for kind in ("c2c", "r2c"):
            for rows, n in SHAPES:
                for v in (
                    ("nov",)
                    if mode == "scalar"
                    else (128, 256, 512)
                    if mode == "dispatch"
                    else (256,)
                ):
                    jobs.append((name, comp, mode, kind, rows, n, v))
    out = []
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(tc.JOBS) as ex:
        futs = [
            (j, ex.submit(one, j[0], exes[j[0]], j[6], j[3], j[4], j[5], tmp, count)) for j in jobs
        ]
        for j, f in futs:
            name, comp, mode, kind, rows, n, v = j
            insns, err = f.result()
            out.append(
                dict(
                    build=name,
                    compiler=ver[comp],
                    kind=kind,
                    rows=rows,
                    n=n,
                    cpu="no-V" if v == "nov" else f"vlen={v}",
                    insns_per_call=insns,
                    max_rel_err_vs_numpy=f"{err:.3e}",
                    result="PASS" if err <= 1e-5 else "FAIL",
                )
            )
    bad = [r for r in out if r["result"] != "PASS"]
    if count:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        print(f"wrote {a.out} ({len(out)} rows, {len(bad)} failing)")
    else:
        print(
            f"batched transforms against NumPy: {len(out) - len(bad)}/{len(out)} pass (no instruction counts: PLUGIN_INSN not set)"
        )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
