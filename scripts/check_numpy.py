#!/usr/bin/env python3
"""Correctness sweep against NumPy: every pass of the RVV backend, every build mode, several vector lengths.

    scripts/check_numpy.py            full matrix  -> results/check_numpy.csv
    scripts/check_numpy.py --quick    CI tier (about 2 minutes), no file written unless --out is given
    scripts/check_numpy.py --native   on a RISC-V board: no emulator, the machine's own compilers (RV_GXX=g++,
                                      RV_CLANGXX=clang++), dispatch builds with and without POCKETFFT_DISABLE_RVV
                                      and the guard builds; add --quick for the short length list

Each case runs tests/fftdump under qemu-riscv64 (c2c forward, c2c backward, r2c, c2r; float and double; one
length) and compares its output with numpy.fft of the same input on the host. Pass criterion of the
competition rubric: max |out - ref| / max |ref| <= 1e-5; the CSV keeps the measured errors.
The lengths cover every code path: powers of two (radix 2/4/8), 3- and 5-smooth, radix 7 and 11, generic odd
radices (13, 17, 19, 23), products with small and large inner length (both loop shapes of every pass), and
primes that go through Bluestein's algorithm.

Configurations: dispatch builds (rv64gc unit, target("arch=+v") kernels) at VLEN 128/256/512/1024, on a CPU
without V, and with POCKETFFT_DISABLE_RVV set; whole-program V builds at VLEN 256; the scalar build; and "guard"
builds = dispatch builds linked with tests/guard_malloc.cpp, in which every heap block lies between two
inaccessible pages, so an out-of-bounds access of any kernel ends the run with SIGSEGV (run once with the block
at the end of its mapping and once at the start). The guard itself is checked first: a deliberate
out-of-bounds read must trap.
The CSV also holds a hash of each output file; the summary reports whether the outputs of one build are
bit-identical across vector lengths.
Toolchain selection: scripts/toolchain.py.
"""

import argparse
import concurrent.futures as cf
import csv
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toolchain as tc  # noqa: E402

FULL_LENS = [
    5,
    6,
    7,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    19,
    20,
    21,
    22,
    23,
    25,
    26,
    27,
    28,
    30,
    32,
    33,
    34,
    35,
    36,
    44,
    49,
    55,
    56,
    60,
    64,
    68,
    77,
    88,
    91,
    98,
    100,
    112,
    121,
    128,
    136,
    143,
    147,
    169,
    176,
    187,
    221,
    224,
    272,
    289,
    343,
    352,
    441,
    448,
    539,
    544,
    704,
    847,
    896,
    1000,
    1001,
    1009,
    1024,
    1088,
    1183,
    1331,
    2003,
    2197,
    2401,
    3087,
    3993,
    4096,
    4099,
    4199,
    4410,
    6007,
    6591,
    9317,
    9973,
    12007,
    14641,
    16807,
    30030,
    44100,
]
QUICK_LENS = [
    7,
    16,
    21,
    49,
    77,
    100,
    121,
    143,
    169,
    343,
    441,
    1000,
    1001,
    1024,
    1331,
    2401,
    4099,
    4199,
    4410,
    44100,
]
KINDS = [("c2c", 1), ("c2c", 0), ("r2c", 1), ("c2r", 0)]


def configs(quick, native=False):
    """(build, vlen or 'nov' or 'native', POCKETFFT_DISABLE_RVV set, guard placement '' / 'end' / 'start')"""
    c = []
    if native:
        for b in ("gcc-dispatch", "clang-dispatch"):
            if b in tc.BUILDS:
                c += [(b, "native", False, ""), (b, "native", True, "")]
        for b in ("gcc-guard", "clang-guard"):
            if b in tc.BUILDS:
                c += [(b, "native", False, "end"), (b, "native", False, "start")]
        return c
    for b in ("gcc-dispatch", "clang-dispatch"):
        if b not in tc.BUILDS:
            continue
        vl = (
            (128, 256, 1024)
            if quick and b.startswith("gcc")
            else (256, 512)
            if quick
            else (128, 256, 512, 1024)
        )
        c += [(b, v, False, "") for v in vl] + [(b, "nov", False, "")]
    if "clang-dispatch" in tc.BUILDS:
        c.append(("clang-dispatch", 256, True, ""))  # POCKETFFT_DISABLE_RVV set
    elif "gcc-dispatch" in tc.BUILDS:
        c.append(("gcc-dispatch", 256, True, ""))
    for b in ("gcc-whole", "clang-whole"):
        if b in tc.BUILDS:
            c.append((b, 256, False, ""))
    if not quick and "gcc-scalar" in tc.BUILDS:
        c.append(("gcc-scalar", "nov", False, ""))
    for b, vl in (("clang-guard", (128, 512)), ("gcc-guard", (256, 1024))):
        if b in tc.BUILDS:
            for i, v in enumerate(vl):
                if quick and i:
                    continue
                c += [(b, v, False, "end"), (b, v, False, "start")]
    return c


def cpu_label(v, disabled, guard):
    return (
        ("no-V" if v == "nov" else "native" if v == "native" else f"vlen={v}")
        + ("+POCKETFFT_DISABLE_RVV" if disabled else "")
        + (f"+guard-{guard}" if guard else "")
    )


def reference(kind, typ, n, fwd, pre):
    ft, ct = (np.float32, np.complex64) if typ == "float" else (np.float64, np.complex128)
    if kind == "c2c":
        x = np.fromfile(pre + ".in", dtype=ct)
        y = np.fromfile(pre + ".out", dtype=ct)
        ref = (np.fft.fft if fwd else np.fft.ifft)(x.astype(np.complex128)) * (1 if fwd else n)
    elif kind == "r2c":
        x = np.fromfile(pre + ".in", dtype=ft)
        y = np.fromfile(pre + ".out", dtype=ct)
        ref = np.fft.rfft(x.astype(np.float64))
    else:
        x = np.fromfile(pre + ".in", dtype=ct)
        y = np.fromfile(pre + ".out", dtype=ft)
        ref = np.fft.irfft(x.astype(np.complex128), n) * n
    d = y.astype(np.complex128) - ref
    return float(np.max(np.abs(d)) / np.max(np.abs(ref))), float(
        np.linalg.norm(d) / np.linalg.norm(ref)
    )


def one(exe, build, v, disabled, guard, kind, fwd, typ, n, tmp):
    pre = os.path.join(tmp, f"{build}_{v}_{int(disabled)}{guard}_{kind}{fwd}_{typ}_{n}")
    extra = ({"POCKETFFT_DISABLE_RVV": "1"} if disabled else {}) | (
        {"GUARD_FRONT": "1"} if guard == "start" else {}
    )
    args = [exe, kind, typ, str(n), str(fwd), pre, "1"]
    if (
        v == "native"
    ):  # NATIVE_RUNNER: optional command prefix (used to exercise this path under an emulator)
        p = subprocess.run(
            os.environ.get("NATIVE_RUNNER", "").split() + args,
            capture_output=True,
            text=True,
            env=dict(os.environ, **extra),
        )
    else:
        cmd = (
            [tc.QEMU, "-cpu", tc.cpu(v)]
            + [x for k, val in extra.items() for x in ("-E", f"{k}={val}")]
            + args
        )
        p = subprocess.run(cmd, capture_output=True, text=True)
    row = dict(
        build=build,
        cpu=cpu_label(v, disabled, guard),
        kind=kind,
        type=typ,
        n=n,
        fwd=fwd,
        rc=p.returncode,
        rel_to_scale="",
        l2rel="",
        out_sha1="",
        result="FAIL",
    )
    if p.returncode == 0:
        rel, l2 = reference(kind, typ, n, fwd, pre)
        row.update(
            rel_to_scale=f"{rel:.3e}",
            l2rel=f"{l2:.3e}",
            result="PASS" if rel <= 1e-5 else "FAIL",
            out_sha1=hashlib.sha1(open(pre + ".out", "rb").read()).hexdigest()[:16],
        )
    for ext in (".in", ".out"):
        try:
            os.unlink(pre + ext)
        except OSError:
            pass
    return row


def guard_selftest(exe, native):
    """the deliberate out-of-bounds read of tests/fftdump must die with SIGSEGV in both placements"""
    ok = True
    for extra in ({}, {"GUARD_FRONT": "1"}):
        if native:
            p = subprocess.run(
                os.environ.get("NATIVE_RUNNER", "").split() + [exe],
                capture_output=True,
                text=True,
                env=dict(os.environ, GUARD_SELFTEST="1", **extra),
            )
        else:
            p = subprocess.run(
                [tc.QEMU, "-cpu", tc.cpu(256), "-E", "GUARD_SELFTEST=1"]
                + [x for k, val in extra.items() for x in ("-E", f"{k}={val}")]
                + [exe],
                capture_output=True,
                text=True,
            )
        ok = ok and p.returncode in (-11, 139)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--native", action="store_true", help="run the binaries directly (on a RISC-V machine)"
    )
    a = ap.parse_args()
    if not tc.BUILDS or not (a.native or tc.QEMU):
        raise SystemExit(
            "need qemu-riscv64 (or --native) and at least one riscv64 C++ compiler (see scripts/toolchain.py)"
        )
    cfgs = configs(a.quick, a.native)
    names = sorted({c[0] for c in cfgs})
    exes = tc.build(
        names,
        os.path.join(tc.ROOT, "build", "check"),
        extra={n: ["tests/guard_malloc.cpp"] for n in names if n.endswith("-guard")},
    )
    for n in names:
        if n.endswith("-guard") and not guard_selftest(exes[n], a.native):
            raise SystemExit(
                f"{n}: the guard self-test did not trap; guard results would mean nothing"
            )
    lens = QUICK_LENS if a.quick else FULL_LENS
    out = a.out or (
        None
        if a.quick
        else os.path.join(
            tc.ROOT, "results", "check_numpy_native.csv" if a.native else "check_numpy.csv"
        )
    )
    rows = []
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(tc.JOBS) as ex:
        futs = [
            ex.submit(one, exes[b], b, v, dis, g, k, fwd, t, n, tmp)
            for (b, v, dis, g) in cfgs
            for n in lens
            for t in ("double", "float")
            for (k, fwd) in KINDS
        ]
        for i, f in enumerate(futs):
            rows.append(f.result())
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(futs)}", file=sys.stderr, flush=True)
    if out:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    bad = [r for r in rows if r["result"] != "PASS"]
    print(
        f"compilers: {tc.version(tc.GXX) if tc.GXX else '-'} | {tc.version(tc.CLANGXX) if tc.CLANGXX else '-'}"
    )
    print("emulator:  none (native)" if a.native else f"emulator:  {tc.version(tc.QEMU)}")
    for b, v, dis, g in cfgs:
        cpu = cpu_label(v, dis, g)
        rs = [r for r in rows if r["build"] == b and r["cpu"] == cpu]
        ok = [r for r in rs if r["result"] == "PASS"]
        md = max(
            (float(r["rel_to_scale"]) for r in ok if r["type"] == "double"), default=float("nan")
        )
        mf = max(
            (float(r["rel_to_scale"]) for r in ok if r["type"] == "float"), default=float("nan")
        )
        print(
            f"{b:15s} {cpu:32s} {len(ok):5d}/{len(rs):<5d} pass   max rel err double {md:.2e}  float {mf:.2e}"
        )
    # bit-identity of the outputs of one dispatch build across vector lengths
    for b in ("gcc-dispatch", "clang-dispatch"):
        by = {}
        for r in rows:
            if (
                r["build"] == b
                and r["cpu"].startswith("vlen=")
                and "+" not in r["cpu"]
                and r["out_sha1"]
            ):
                by.setdefault((r["kind"], r["type"], r["n"], r["fwd"]), set()).add(r["out_sha1"])
        if by:
            same = sum(len(v) == 1 for v in by.values())
            print(
                f"{b}: outputs bit-identical across the vector lengths run in {same} of {len(by)} cases"
            )
    print(f"TOTAL {len(rows) - len(bad)}/{len(rows)} pass" + (f" -> {out}" if out else ""))
    for r in bad[:20]:
        print("FAIL", r)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
