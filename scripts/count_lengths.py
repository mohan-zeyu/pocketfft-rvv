#!/usr/bin/env python3
"""Dynamic instructions per transform for a set of lengths that exercises every pass.

    scripts/count_lengths.py [--clang clang++-19] [--out results/lengths_insns.csv]

For each build (scalar and dispatch, GCC and clang) and each (kind, type, n): instructions of 11 repetitions
minus instructions of 1 repetition, divided by 10, with QEMU's libinsn TCG plugin (exact and repeatable; a
trend indicator, not a time). kind x2c is the kernel NumPy executes per row (plan built once, exec in place);
c2c / r2c / c2r are the public calls without plan cache (NumPy and PyTorch default), which rebuild the plan on
every call. The dispatch build is counted at VLEN 128/256/512 and on a CPU without V; the scalar build
(POCKETFFT_NO_RVV, rv64gc) on a CPU without V.
"""

import argparse
import concurrent.futures as cf
import csv
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toolchain as tc  # noqa: E402

LENS = {  # n: factorisation / path
    64: "2^6",
    256: "2^8",
    1024: "2^10",
    4096: "2^12",
    65536: "2^16",
    1000: "2^3 5^3",
    3125: "5^5",
    3888: "2^4 3^5",
    48000: "2^7 3 5^3",
    2401: "7^4",
    3087: "3^2 7^3",
    4410: "2 3^2 5 7^2",
    44100: "2^2 3^2 5^2 7^2",
    1331: "11^3",
    3993: "3 11^3",
    2197: "13^3",
    4199: "13 17 19",
    4099: "prime (Bluestein)",
    10007: "prime (Bluestein)",
}
KINDS = ["x2c", "c2c", "r2c", "c2r"]


def count(exe, v, args):
    with tempfile.NamedTemporaryFile("r", suffix=".log") as t, tempfile.TemporaryDirectory() as d:
        cmd = (
            [
                tc.QEMU,
                "-cpu",
                tc.cpu(v),
                "-plugin",
                tc.PLUGIN_INSN,
                "-d",
                "plugin",
                "-D",
                t.name,
                exe,
            ]
            + args[:4]
            + [os.path.join(d, "o")]
            + args[4:]
        )
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} rc={p.returncode} {p.stderr[-300:]}")
        for line in open(t.name):
            if "total insns" in line:
                return int(line.split(":")[-1])
    raise RuntimeError("no plugin output")


def per_transform(exe, v, kind, typ, n):
    fwd = "0" if kind == "c2r" else "1"
    a = count(exe, v, [kind, typ, str(n), fwd, "1"])
    b = count(exe, v, [kind, typ, str(n), fwd, "11"])
    return (b - a) // 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clang", default=tc.CLANGXX)
    ap.add_argument("--out", default=os.path.join(tc.ROOT, "results", "lengths_insns.csv"))
    ap.add_argument(
        "--include",
        default=None,
        help="directory with another version of the headers (before/after runs)",
    )
    ap.add_argument("--builds", default="gcc-scalar,gcc-dispatch,clang-scalar,clang-dispatch")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--types", default="double,float")
    a = ap.parse_args()
    if not tc.PLUGIN_INSN:
        raise SystemExit(
            "set PLUGIN_INSN to QEMU's libinsn.so (built from the QEMU source tree: tests/tcg/plugins)"
        )
    if a.clang:
        for k in list(tc.BUILDS):
            if k.startswith("clang"):
                tc.BUILDS[k][0] = a.clang
    names = [n for n in a.builds.split(",") if n in tc.BUILDS]
    exes = tc.build(
        names,
        os.path.join(tc.ROOT, "build", "count-other" if a.include else "count"),
        include=a.include,
    )
    ver = {
        "gcc": tc.version(tc.GXX) if tc.GXX else "",
        "clang": tc.version(a.clang) if a.clang else "",
    }
    jobs = []
    for name in names:
        comp, mode = name.split("-")
        for kind in a.kinds.split(","):
            for typ in a.types.split(","):
                for n in LENS:
                    if typ == "float" and n not in (4096, 44100, 4199, 4099):
                        continue
                    for v in (
                        ("nov",)
                        if mode == "scalar"
                        else (128, 256, 512)
                        if mode == "whole"
                        else ("nov", 128, 256, 512)
                    ):
                        jobs.append((name, comp, mode, kind, typ, n, v))
    rows = []
    with cf.ThreadPoolExecutor(tc.JOBS) as ex:
        futs = [(j, ex.submit(per_transform, exes[j[0]], j[6], j[3], j[4], j[5])) for j in jobs]
        for i, (j, f) in enumerate(futs):
            name, comp, mode, kind, typ, n, v = j
            rows.append(
                dict(
                    build=name,
                    compiler=ver[comp],
                    kind=kind,
                    type=typ,
                    n=n,
                    factors=LENS[n],
                    cpu="no-V" if v == "nov" else f"vlen={v}",
                    insns_per_transform=f.result(),
                )
            )
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(futs)}", file=sys.stderr, flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
