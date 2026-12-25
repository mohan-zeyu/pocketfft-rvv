#!/usr/bin/env python3
"""Arrays instead of single lines: random shapes, axes and memory layouts for every public transform, against the scalar code.

    scripts/check_arrays.py                 1000 random cases per configuration -> results/check_arrays.csv (about 15 minutes)
    scripts/check_arrays.py --quick         CI tier: 120 cases, fewer configurations, no file

tests/nd_check.cpp makes the arrays (contiguous, padded, any order of the axes, negative, odd and zero strides, misaligned, in place)
and tests/long_check.cpp single lines up to 524,288 elements and the real transforms in long double.  Both compare with the scalar code
in double precision, which is compiled on its own under another namespace.  Tolerance, relative rms error: 4e-15 (double) and 2e-6
(float) for the arrays, 6 epsilon for the single lines.
tests/lifetime_check.cpp lets every single allocation fail once, moves plans, transforms at the end of threads and of the program and
links files with and without the RVV code into one program.
tests/v071_check.cpp: a CPU with the draft V 0.7.1, simulated, must run the scalar code.
tests/uses_check.cpp: the header after <complex.h>, twice in one file, with functors of the program's own, for one line that is alone or one
of many, and in one program with files that were compiled with other options.
nd_check also counts the vector loads and stores at addresses that are no multiple of the element's size (tests/aligned_access.h): some CPUs
trap on them, QEMU does not.  There must be none.

Configurations: whole-program V and function-level dispatch, both compilers, VLEN 128 to 1024, a CPU without V; vector registers in
which the CPU overwrites every element it may (tail and inactive ones with ones), and a CPU that returns vl = ceil(AVL/2) where the
specification lets it; and builds in which every heap block lies between two inaccessible pages (tests/guard_malloc.cpp).
Toolchain selection: scripts/toolchain.py.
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
LINES = {
    128: [8192, 8195, 8200, 13312, 16384, 28125, 65536],
    256: [8192, 15360, 16384, 19683, 32768, 32805, 40960, 524288],
    512: [8748, 10000, 12288, 17303, 21952],
    1024: [9240, 10007, 16000, 20014, 65536, 100000],
}
OTHER = {
    "one_thread": "-DPOCKETFFT_NO_MULTITHREADING",
    "memalign": "-DPOCKETFFT_USE_POSIX_MEMALIGN",
    "pthreads": "-DPOCKETFFT_PTHREADS",
    "no_exceptions": "-DPOCKETFFT_NO_EXCEPTIONS",
    "hooks": "-DPOCKETFFT_THREAD_MAP=program_map -DPOCKETFFT_GET_PLAN=program_plan",
}  # for files of uses_check
ONES, HALF = ",rvv_ta_all_1s=true,rvv_ma_all_1s=true", ",rvv_vl_half_avl=true"


def supported(option):
    """does this emulator know the CPU option?"""
    exe = os.path.join(OUT, "option_probe")
    if not os.path.exists(exe):
        cc = tc.BUILDS["gcc-scalar"] if "gcc-scalar" in tc.BUILDS else tc.BUILDS["clang-scalar"]
        subprocess.run(
            cc + ["-static", "-x", "c++", "-", "-o", exe],
            input="int main() { return 0; }",
            text=True,
            check=True,
        )
    return (
        subprocess.run([tc.QEMU, "-cpu", tc.cpu(256) + option, exe], capture_output=True).returncode
        == 0
    )


def configurations(quick):
    """(program, build, VLEN or 'nov', more CPU options, guard placement)"""
    c = []
    for b in ("clang-whole", "gcc-dispatch", "clang-dispatch", "gcc-whole"):
        if b not in tc.BUILDS or (quick and b in ("clang-dispatch", "gcc-whole")):
            continue
        vlens = (
            {"clang-whole": (256, 1024), "gcc-dispatch": (128, 512)}[b]
            if quick
            else (128, 256, 512, 1024)
        )
        c += [("nd_check", b, v, "", "") for v in vlens]
        if b == "gcc-dispatch" or (b == "clang-dispatch" and not quick):
            c.append(("nd_check", b, "nov", "", ""))
        if not quick or b != "clang-dispatch":
            c += [
                ("uses_check", b, v, "", "")
                for v in (
                    (256,)
                    if quick
                    else (128, 256, 1024, "nov")
                    if b.endswith("dispatch")
                    else (128, 256, 1024)
                )
            ]
        if not b.endswith("whole" if b.startswith("gcc") else "dispatch"):
            c += [("long_check", b, v, "", "") for v in vlens]
            c += [("nd_check", b, 256, o, "") for o in (ONES, HALF) if supported(o)]
            c += [
                ("long_check", b, v, o, "")
                for v, o in ((128, ONES), (1024, HALF))
                if supported(o) and not quick
            ]
    for b, v in (("clang-guard", 256), ("gcc-guard", 128)):
        if b in tc.BUILDS and not (quick and b == "gcc-guard"):
            c += [("nd_check", b, v, "", g) for g in ("end", "start")]
            c += [("long_check", b, v, "", g) for g in (("end",) if quick else ("end", "start"))]
            c += [
                ("lifetime_check", b, x, "", "end")
                for x in ((v,) if quick else (128, 256, 1024, "nov"))
            ]
    return c + [
        ("v071_check", b, "nov", "", "")
        for b in ("gcc-dispatch", "clang-dispatch")
        if b in tc.BUILDS
    ]


def run(config, cases, seed):
    program, build, v, options, guard = config
    args = {
        "nd_check": [str(cases if v != "nov" else cases // 4), str(seed)],
        "long_check": [str(n) for n in LINES.get(v, [])],
    }.get(program, [])
    cmd = [tc.QEMU, "-cpu", tc.cpu(v) + options] + (
        ["-E", "GUARD_FRONT=1"] if guard == "start" else []
    )
    p = subprocess.run(
        cmd + [os.path.join(OUT, f"{program}_{build}")] + args, capture_output=True, text=True
    )
    out = p.stdout.strip().splitlines()
    if program == "nd_check":
        m = re.search(
            r"(\d+) cases, (\d+) failed, worst relative error double (\S+) float (\S+), path (.*)",
            out[-1] if out else "",
        )
        n, failed, double, single, path = m.groups() if m else ("0", "crashed", "", "", "")
    elif program == "v071_check":
        n, failed, double, single, path = (
            "1",
            str(int(p.returncode != 0)),
            "",
            "",
            out[-1].split(": ")[-1] if out else "crashed",
        )
    else:
        n, failed = (
            str(len(out) - 1),
            out[-1].split()[0] if out and out[-1].endswith("failed") else "crashed",
        )
        e = {
            t: max(
                (
                    float(line.split()[-1])
                    for line in out[:-1]
                    if f" {t} " in line and "FAILED" not in line
                ),
                default=0,
            )
            for t in ("double", "float")
        }
        double, single, path = f"{e['double']:.3g}", f"{e['float']:.3g}", "single lines"
        if program == "uses_check":
            double, single, path = (
                "",
                "",
                "filters, plans, one line or many, a second copy of the header, files with other options",
            )
    if program == "lifetime_check":
        m = re.search(
            r"(\d+) cases, (\d+) failed, (\d+) failing allocations, path (.*)",
            out[-1] if out else "",
        )
        n, failed, path = (
            (m[1], m[2], f"{m[3]} failing allocations, {m[4]}") if m else ("0", "crashed", "")
        )
        double = single = ""
    cpu = (
        "no V"
        if v == "nov"
        else f"VLEN {v}"
        + (", all ones" if options == ONES else ", vl = AVL/2" if options == HALF else "")
    )
    row = dict(
        program=program,
        build=build,
        cpu=cpu,
        guard=guard,
        cases=n,
        failed=failed,
        exit_code=p.returncode,
        worst_double=double,
        worst_float=single,
        path=path,
    )
    if p.returncode or failed != "0":
        print("FAILED", " ".join(cmd), *args, *out[-12:], p.stderr[-500:], sep="\n  ", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cases", type=int)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if not tc.BUILDS or not tc.QEMU:
        raise SystemExit(
            "need qemu-riscv64 and at least one riscv64 C++ compiler (see scripts/toolchain.py)"
        )
    os.makedirs(OUT, exist_ok=True)
    configs = configurations(a.quick)
    # the scalar code: the reference, and for lifetime_check a second file under the same names
    second = {
        "nd_check": [
            "-DND_REFERENCE",
            "-DPOCKETFFT_NAMESPACE=pocketfft_ref",
            "-DPOCKETFFT_NO_VECTORS",
        ],
        "lifetime_check": ["-DSECOND_FILE"],
    }
    refs = {}
    for comp in sorted({c[1].split("-")[0] for c in configs}):
        for program in ("nd_check", "lifetime_check"):
            refs[comp, program] = os.path.join(OUT, f"{program}_reference_{comp}.o")
            subprocess.run(
                tc.BUILDS[f"{comp}-scalar"]
                + [
                    "-O2",
                    "-std=c++17",
                    *second[program],
                    "-I",
                    tc.ROOT,
                    "-c",
                    os.path.join(tc.ROOT, "tests", f"{program}.cpp"),
                    "-o",
                    refs[comp, program],
                ],
                check=True,
            )
    for program in ("nd_check", "long_check", "lifetime_check", "v071_check", "uses_check"):
        names = sorted({c[1] for c in configs if c[0] == program})
        extra = (
            {}
            if program in ("v071_check", "uses_check")
            else {
                n: [refs[n.split("-")[0], program.replace("long", "nd")]]
                + (["tests/guard_malloc.cpp"] if n.endswith("-guard") else [])
                + (
                    ["-DPOCKETFFT_RVV_EXACT_SCRATCH"]
                    if n.endswith("-guard") and program != "lifetime_check"
                    else []
                )
                for n in names
            }
        )
        strict = (
            ("-Wconversion", "-Wsign-conversion", "-Wold-style-cast", "-Wshadow")
            if program == "uses_check"
            else ()
        )
        others = {}
        if program == "uses_check":
            for n in names:
                others[n] = [os.path.join(OUT, f"{o}_{n}.o") for o in OTHER]
                for o, exe in zip(OTHER, others[n]):
                    subprocess.run(
                        tc.BUILDS[n]
                        + [
                            "-O2",
                            "-std=c++17",
                            f"-DOTHER={o}",
                            *OTHER[o].split(),
                            "-I",
                            tc.ROOT,
                            "-c",
                            os.path.join(tc.ROOT, "tests", "uses_check.cpp"),
                            "-o",
                            exe,
                        ],
                        check=True,
                    )
        tc.build(
            names,
            OUT,
            src=f"tests/{program}.cpp",
            exe=program,
            extra=extra,
            first=others,
            flags=("-O2", "-Wall", "-Wextra", "-Werror", *strict)
            + (("-Wl,--wrap=getauxval",) if program == "v071_check" else ()),
        )
    cases = a.cases or (120 if a.quick else 1000)
    with cf.ThreadPoolExecutor(tc.JOBS) as ex:
        rows = list(ex.map(lambda x: run(x[1], cases, a.seed + x[0]), enumerate(configs)))
    for r in rows:
        print(
            f"{r['program']:14s} {r['build']:14s} {r['cpu'] + (', guard pages at the ' + r['guard'] if r['guard'] else ''):36s} {r['cases']:>5s} checks, "
            f"{r['failed']} failed{', worst error double %s float %s' % (r['worst_double'], r['worst_float']) if r['worst_double'] else ''}  ({r['path']})"
        )
    if not a.quick:
        with open(os.path.join(tc.ROOT, "results", "check_arrays.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    bad = sum(r["failed"] != "0" or r["exit_code"] != 0 for r in rows)
    print(f"{len(rows)} runs, {bad} failed")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
