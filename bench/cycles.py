#!/usr/bin/env python3
"""Estimated cycles of the calls that NumPy, PyTorch and SciPy make: scalar code, second round, this version.

    plugins/build.sh && python3 bench/cycles.py        -> results/cycles.csv     (JOBS processes; about an hour with 3)
    python3 bench/cycles.py --show                     prints results/cycles.csv as a table of ratios
    ONLY=numpy-rfft python3 bench/cycles.py            measures only the calls with that name and keeps the other rows
    CODES="now;GCC, now" python3 bench/cycles.py       the same for versions of the code
    NEW=1 python3 bench/cycles.py                      measures only what results/cycles.csv does not have yet

An instruction count cannot tell vle64.v from vlseg2e64.v, although the second costs two to five times as much on real cores, nor a
transform that stays in the cache from one that does not.  plugins/rvvcost.c charges each vector instruction its measured throughput
cost on four cores and simulates their caches; bench/calls.cpp makes the calls.  Numbers are per call: the difference of two runs
with different numbers of repetitions.

Builds: clang with V for the whole program (RVA23 distributions), GCC with -march=rv64gc and run-time dispatch (all others; two cores).
"scalar" is upstream's code without V, "compiler" the same code compiled with V, which clang vectorizes where it can (two cores).
"now, 16 plans": NumPy's calls for one line if NumPy kept 16 plans, as SciPy does, instead of making one for every call (two cores).
"""

import concurrent.futures as cf
import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "plugins"), os.path.join(ROOT, "scripts")]
import rvvcost  # noqa: E402
import toolchain as tc  # noqa: E402

OUT = os.path.join(ROOT, "results", "cycles.csv")
ROUND2 = "6b12aae"  # the last commit of the second round
BUILDS = {
    "scalar": ("clang-scalar", "."),
    "compiler": ("clang-auto", "."),
    "round 2": ("clang-whole", ROUND2),
    "now": ("clang-whole", "."),
    "GCC, scalar": ("gcc-scalar", "."),
    "GCC, round 2": ("gcc-dispatch", ROUND2),
    "GCC, now": ("gcc-dispatch", "."),
    "now, 16 plans": ("clang-whole", "."),
}
TWO_CORES = (
    "x60",
    "c920v2",
)  # for the builds that only show that the compiler does not change the picture

#        call, type, shape, axes
CALLS = [
    ("plan-c2c", t, n, "0")
    for t in ("double", "float")
    for n in ("16", "64", "256", "1024", "4096", "16384", "65536")
]
CALLS += [
    ("plan-c2c", "double", n, "0") for n in ("60", "1000", "1001", "4410", "1009", "9973", "262144")
]
CALLS += [
    (k, t, n, "0")
    for k in ("plan-r2c", "plan-c2r")
    for t in ("double", "float")
    for n in ("64", "256", "1024", "4096", "65536")
]
CALLS += [("plan-r2c", "double", n, "0") for n in ("225", "1001", "1155", "44100")]
CALLS += [
    ("numpy-fft", "double", s, a)
    for s, a in (
        ("1,8", "1"),
        ("1,16", "1"),
        ("1,64", "1"),
        ("1,256", "1"),
        ("1,1024", "1"),
        ("1,4096", "1"),
        ("1,65536", "1"),
        ("1000,8", "1"),
        ("1000,16", "1"),
        ("4,16", "1"),
        ("16,16", "1"),
        ("64,1024", "1"),
        ("64,1000", "1"),
        ("1024,64", "0"),
        ("1024,256", "0"),
        ("100,64,3", "1"),
    )
]
# lengths that are not products of 2, 3, 5, 7, 11, and small arrays
CALLS += [
    ("numpy-fft", "double", s, "1")
    for s in (
        "1,1",
        "1,13",
        "1,17",
        "1,61",
        "1,127",
        "1,251",
        "4,8",
        "4,12",
        "8,4",
        "8,8",
        "8,15",
        "8,17",
        "100,1",
        "100,17",
    )
]
CALLS += [
    ("numpy-rfft", "double", s, "1")
    for s in ("1,26", "1,29", "1,34", "1,37", "1,61", "1,151", "1,961", "8,12", "100,2")
]
CALLS += [
    ("numpy-rfft", "float", "1,1763", "1"),
    ("numpy-irfft", "double", "1,26", "1"),
    ("numpy-irfft", "double", "1,37", "1"),
]
CALLS += [("numpy-ifft", "double", "64,1024", "1"), ("numpy-fft", "float", "64,1024", "1")]
CALLS += [
    ("numpy-rfft", "double", s, a)
    for s, a in (
        ("1,16", "1"),
        ("1,64", "1"),
        ("1,1024", "1"),
        ("1,4096", "1"),
        ("1000,16", "1"),
        ("32,2048", "1"),
        ("1024,64", "0"),
    )
]
CALLS += [
    ("numpy-irfft", "double", s, a)
    for s, a in (("1,1024", "1"), ("1000,16", "1"), ("32,2048", "1"))
]
CALLS += [
    ("torch-r2c", "float", s, a)
    for s, a in (
        ("64,1024", "1"),
        ("128,400", "1"),
        ("4,14,14,384", "1,2"),
        ("64,3,32,32", "2,3"),
        ("4,32,64,64", "2,3"),
    )
]
CALLS += [("torch-c2r", "float", s, a) for s, a in (("4,14,14,384", "1,2"), ("4,32,64,64", "2,3"))]
CALLS += [("torch-istft", "float", s, "1") for s in ("64,1024", "256,400")]
CALLS += [
    ("torch-c2c", "float", s, a)
    for s, a in (("2,512,96", "1"), ("8,16,16,64", "1,2"), ("64,1155", "1"), ("256,256", "0,1"))
]
CALLS += [
    ("dct2", "float", "100,40", "1"),
    ("dct2", "double", "512,8,8", "1,2"),
    ("dct2", "double", "256,256", "0,1"),
    ("dct3", "double", "256,256", "0,1"),
    ("dst2", "double", "64,256", "1"),
    ("dct4", "double", "64,256", "1"),
]
CALLS += [(k, "double", s, "1") for k in ("dct1", "dct4") for s in ("100,8", "100,16")] + [
    ("torch-r2c", "float", "64,8,8", "1,2")
]
CALLS += [
    ("dst1", "double", "127,127", "0,1"),
    ("dct4", "float", "9,129", "1"),
    ("fftpack", "double", "64,256", "1"),
    ("fftpack", "float", "12,200", "1"),
]
# where the scalar code or the second round may be better: very short lines with a plan, odd lengths, small images, few columns
CALLS += [("plan-c2c", "double", n, "0") for n in ("3", "5", "8", "11")] + [
    ("plan-r2c", "double", n, "0") for n in ("5", "9", "15")
]
CALLS += [("numpy-rfft", "double", "1,225", "1")] + [
    ("torch-r2c", "float", s, "0") for s in ("225,2", "1000,2")
]
CALLS += [("dct2", "double", "8,8", "0,1"), ("dct2", "double", "200,3", "0")] + [
    ("torch-r2c", "double", s, "0") for s in ("225,2", "100,3")
]

HEADER = [
    "call",
    "type",
    "shape",
    "axes",
    "code",
    "core",
    "vlen",
    "cycles",
    "cycles_overlapped",
    "vload",
    "vstore",
    "varith",
    "scalar_memory",
    "scalar_other",
    "instructions",
    "l1_misses",
    "l2_misses",
    "dram_bytes",
    "tlb_misses",
]


def executable(code, call):
    if code == "now, 16 plans":
        code, call = "now", "dct"
    return os.path.join(
        ROOT,
        "build",
        "cycles",
        f"calls_{code.replace(', ', '-').replace(' ', '')}{'_cache' if call.startswith(('d', 'fftpack')) else ''}",
    )


def wanted(call, code, core):
    """is this combination measured?"""
    if code == "now, 16 plans":
        return core in TWO_CORES and call[0].startswith("numpy") and call[2].startswith("1,")
    return core in TWO_CORES or not (code.startswith("GCC") or code == "compiler")


def round2_headers():
    """the directory with the headers of the second round, from the git history; None in a copy without it"""
    d = os.path.join(ROOT, "build", "sources", ROUND2)
    os.makedirs(d, exist_ok=True)
    for h in ("pocketfft_hdronly.h", "pocketfft_rvv.h", "pocketfft_rvv_real.h"):
        p = subprocess.run(["git", "-C", ROOT, "show", f"{ROUND2}:{h}"], capture_output=True)
        if p.returncode:
            return None
        with open(os.path.join(d, h), "wb") as f:
            f.write(p.stdout)
    return d


def build():
    """two programs per code: without a plan cache (NumPy, PyTorch) and with 16 plans (SciPy)"""
    old = round2_headers()
    if old is None:
        print(
            f"commit {ROUND2} is not here (a copy without git history, or a shallow clone): the second round is left out",
            file=sys.stderr,
        )
        for c in [c for c, (_, headers) in BUILDS.items() if headers == ROUND2]:
            del BUILDS[c]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "build", "cycles"), exist_ok=True)

    def one(job):
        code, call, flags = job
        b, headers = BUILDS[code]
        subprocess.run(
            tc.BUILDS[b]
            + [
                "-O3",
                "-std=c++17",
                "-static",
                "-I",
                ROOT if headers == "." else old,
                *flags,
                os.path.join(ROOT, "bench", "calls.cpp"),
                "-o",
                executable(code, call),
            ],
            check=True,
        )

    with cf.ThreadPoolExecutor(min(3, tc.JOBS)) as ex:
        list(
            ex.map(
                one,
                [
                    (c, call, f)
                    for c in BUILDS
                    if c != "now, 16 plans"
                    for call, f in (("numpy", []), ("dct", ["-DPOCKETFFT_CACHE_SIZE=16"]))
                ],
            )
        )


def elements(shape):
    p = 1
    for v in shape.split(","):
        p *= int(v)
    return p


def measure(call, code, core):
    name, typ, shape, axes = call
    more = max(1, min(512, (1 << 18) // elements(shape)))
    if code.endswith("scalar"):
        more = max(1, more // 4)
    r = rvvcost.per_call(
        core, lambda n: [executable(code, name), name, typ, shape, axes, n], 1, 1 + more
    )
    if r["warnings"]:
        print("warning:", call, code, core, r["warnings"], file=sys.stderr)
    c = [
        r["cycles.serial"],
        r["cycles.overlapped"],
        r["cycles.vload"],
        r["cycles.vstore"],
        r["cycles.varith"],
        r["cycles.smem"],
        r["cycles.salu"] + r["cycles.vset"],
        r["insns.total"],
        r["mem.l1miss"],
        r["mem.l2miss"],
        r["mem.dram"],
        r["mem.tlbmiss"],
    ]
    return [*call, code, core, str(rvvcost.CORES[core][1])] + [f"{x:.0f}" for x in c]


def show():
    rows = {(tuple(r[:4]), r[4], r[5]): r for r in csv.reader(open(OUT)) if r[0] != HEADER[0]}
    print(
        "per call and core: cycles per element now; second round / now, one instruction after the other | overlapped; s = scalar / now;\n"
        "v = scalar code compiled with V / now; m = L1 misses of the second round / now; g = GCC: second round / now, GCC / clang now"
    )
    for call in dict.fromkeys(k[0] for k in rows):
        print(f"{call[0]:12s}{call[1]:7s}{call[2]:12s}{call[3]:4s}", end="")
        for core in rvvcost.CORES:
            now, old, sc, au = (
                rows.get((call, c, core)) for c in ("now", "round 2", "scalar", "compiler")
            )
            gn, go = (rows.get((call, c, core)) for c in ("GCC, now", "GCC, round 2"))
            if not (now and old and sc):
                continue
            q = [float(old[i]) / float(now[i]) for i in (7, 8)]
            print(
                f" | {core} {float(now[7]) / elements(call[2]):6.1f} {q[0]:5.2f}|{q[1]:4.2f} s{float(sc[7]) / float(now[7]):5.2f}"
                + (f" v{float(au[7]) / float(now[7]):5.2f}" if au else "")
                + f" m{float(old[15]) / max(1.0, float(now[15])):4.1f}"
                + (
                    f" g{float(go[7]) / float(gn[7]):5.2f} {float(gn[7]) / float(now[7]):4.2f}"
                    if gn and go
                    else ""
                ),
                end="",
            )
        print()


def main():
    if "--show" in sys.argv:
        return show()
    if round2_headers() is None:
        sys.exit(
            f"commit {ROUND2} is needed for the second round: use a clone with the full history"
        )
    build()
    only, codes = os.environ.get("ONLY"), os.environ.get("CODES")
    every = [
        (call, code, core)
        for call in CALLS
        for core in rvvcost.CORES
        for code in BUILDS
        if wanted(call, code, core)
    ]
    jobs = [
        j
        for j in every
        if (not only or j[0][0] == only) and (not codes or j[1] in codes.split(";"))
    ]
    order, failed = {j: i for i, j in enumerate(every)}, 0
    rows = []
    if os.environ.get("NEW") and os.path.exists(OUT):
        have = {(tuple(r[:4]), r[4], r[5]) for r in csv.reader(open(OUT))}
        jobs = [j for j in jobs if j not in have]
    if len(jobs) < len(every) and os.path.exists(OUT):
        keep = set(every) - set(jobs)
        rows = [r for r in csv.reader(open(OUT)) if (tuple(r[:4]), r[4], r[5]) in keep]
    with cf.ThreadPoolExecutor(int(os.environ.get("JOBS", "3"))) as ex:
        futures = {ex.submit(measure, *j): j for j in jobs}
        for i, f in enumerate(cf.as_completed(futures), 1):
            try:
                rows.append(f.result())
            except Exception as e:  # noqa: BLE001  keep going, report at the end
                failed += 1
                print("FAILED", futures[f], e, file=sys.stderr)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", file=sys.stderr, flush=True)
    rows.sort(key=lambda r: order.get((tuple(r[:4]), r[4], r[5]), 1 << 30))
    with open(OUT, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([HEADER] + rows)
    print(f"wrote {OUT}: {len(rows)} rows, {failed} failed")
    sys.exit(failed != 0)


if __name__ == "__main__":
    main()
