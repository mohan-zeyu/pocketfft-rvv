#!/usr/bin/env python3
"""Second opinion on the calls that depend on memory: a timing simulation with gem5 instead of a table of costs.

    GEM5=/path/to/gem5/build/RISCV/gem5.opt python3 bench/gem5/run.py        -> results/gem5.csv   (JOBS simulations at a time; hours)

Programs: bench/calls.cpp as in bench/cycles.py (scalar, second round, now; clang), linked with hwcap.c.  Machines: machine.py, in order
with and without prefetching and with a slower memory, and out of order.  Per call: the difference between two calls and one.
"""

import concurrent.futures as cf
import csv
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "bench")]
import cycles  # noqa: E402
import toolchain as tc  # noqa: E402

GEM5 = os.environ.get("GEM5", "gem5.opt")
WORK = os.path.join(ROOT, "build", "gem5")
OUT = os.path.join(ROOT, "results", "gem5.csv")
IN_ORDER = ["--cpu", "minor"]
MACHINES = {
    "in order": (
        IN_ORDER,
        ["1,1024", "1,4096", "1,16384", "1,65536", "1,262144", "32,1024", "1024,256/0"],
    ),
    "in order, prefetching": (
        IN_ORDER + ["--prefetch"],
        ["1,4096", "1,65536", "1,262144", "1024,256/0"],
    ),
    "out of order, prefetching": (
        [
            "--cpu",
            "o3",
            "--vlen",
            "128",
            "--l1",
            "64KiB",
            "--l2",
            "2MiB",
            "--prefetch",
            "--clock",
            "2.6GHz",
            "--mem",
            "DDR4_2400_8x8",
        ],
        ["1,1024", "1,4096", "1,65536", "1,262144"],
    ),
    "in order, prefetching, half the bandwidth": (
        IN_ORDER + ["--prefetch", "--mem", "LPDDR3_1600_1x32"],
        ["1,65536", "1,262144", "1024,256/0"],
    ),
}
STATS = {
    "cycles": "system.cpu.numCycles",
    "instructions": "simInsts",
    "l1_misses": "system.cpu.dcache.overallMisses::total",
    "l2_misses": "system.l2.overallMisses::total",
    "read": "system.mem_ctrl.dram.dramBytesRead",
    "written": "system.mem_ctrl.dram.dramBytesWritten",
}


def executable(code):
    return os.path.join(WORK, "calls_" + code.replace(" ", ""))


def build():
    os.makedirs(WORK, exist_ok=True)
    old = cycles.round2_headers()
    for code in ("scalar", "round 2", "now"):
        b, headers = cycles.BUILDS[code]
        cc = tc.BUILDS[b]
        subprocess.run(
            cc
            + [
                "-O2",
                "-x",
                "c",
                "-c",
                os.path.join(HERE, "hwcap.c"),
                "-o",
                os.path.join(WORK, "hwcap.o"),
            ],
            check=True,
        )
        subprocess.run(
            cc
            + [
                "-O3",
                "-std=c++17",
                "-static",
                "-I",
                ROOT if headers == "." else old,
                os.path.join(ROOT, "bench", "calls.cpp"),
                os.path.join(WORK, "hwcap.o"),
                "-Wl,--wrap=getauxval",
                "-o",
                executable(code),
            ],
            check=True,
        )


def simulate(job):
    machine, options, call, code, calls = job
    shape, _, axis = call.partition("/")
    out = os.path.join(WORK, re.sub(r"\W+", "_", f"{machine}_{call}_{code}_{calls}"))
    stats = os.path.join(out, "stats.txt")
    if not (
        os.path.exists(stats)
        and "End Simulation Statistics" in open(stats).read()
        and os.path.getmtime(stats) > os.path.getmtime(executable(code))
    ):
        subprocess.run(
            [
                GEM5,
                "-q",
                "-d",
                out,
                os.path.join(HERE, "machine.py"),
                *options,
                "--",
                executable(code),
                "numpy-fft",
                "double",
                shape,
                axis or "1",
                str(calls),
            ],
            check=True,
            capture_output=True,
        )
    text = open(stats).read()
    return {k: float(re.search(re.escape(v) + r"\s+(\S+)", text)[1]) for k, v in STATS.items()}


def main():
    build()
    jobs = [
        (m, o, c, code, n)
        for m, (o, calls) in MACHINES.items()
        for c in calls
        for code in ("scalar", "round 2", "now")
        for n in (1, 2)
    ]
    with cf.ThreadPoolExecutor(int(os.environ.get("JOBS", "2"))) as ex:
        res = dict(zip([(j[0], *j[2:]) for j in jobs], ex.map(simulate, jobs)))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "machine",
                "shape",
                "axis",
                "code",
                "cycles_per_point",
                "instructions_per_point",
                "l1_misses_per_point",
                "l2_misses_per_point",
                "dram_bytes_per_point",
            ]
        )
        for (m, c, code, n), one in res.items():
            if n == 2:
                continue
            shape, _, axis = c.partition("/")
            points = cycles.elements(shape)
            d = {k: (res[(m, c, code, 2)][k] - one[k]) / points for k in STATS}
            w.writerow(
                [m, shape, axis or "1", code]
                + [
                    f"{x:.4g}"
                    for x in (
                        d["cycles"],
                        d["instructions"],
                        d["l1_misses"],
                        d["l2_misses"],
                        d["read"] + d["written"],
                    )
                ]
            )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
