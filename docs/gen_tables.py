#!/usr/bin/env python3
"""Regenerate the tables of the reports from the files in results/.

    python3 docs/gen_tables.py            rewrites the blocks <!-- gen:NAME --> ... <!-- /gen --> in docs/*.md and README.md
    python3 docs/gen_tables.py --check    exit status 1 if a document is out of date
    python3 docs/gen_tables.py --print    prints every table

    results/cycles.csv         bench/cycles.py               estimated cycles of the calls that NumPy, PyTorch and SciPy make
    results/gem5.csv           bench/gem5/run.py             timing simulation of the calls that depend on memory
    results/lengths_insns.csv  scripts/count_lengths.py      instructions per transform
    results/check_arrays.csv   scripts/check_arrays.py       random arrays against the scalar library
    results/check_numpy.csv    scripts/check_numpy.py        single lines against NumPy
    results/batch_insns.csv    scripts/check_batch.py        rows against NumPy
    results/check_fftw.csv     scripts/check_fftw.py         single lines and rows against FFTW

The tables of the reports of rounds 1 and 2: docs/rounds-1-2/gen_tables.py.
"""
import csv
import glob
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORES = ("x60", "c920v2", "x100", "p870")
CORE_NAMES = {"x60": "X60", "c920v2": "C920v2", "x100": "X100", "p870": "P870"}


def rows(name):
    with open(os.path.join(ROOT, "results", name), newline="") as f:
        return list(csv.DictReader(f))


def table(head, body, left=1):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + ":---|" * left + "---:|" * (len(head) - left)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in body])


def source(name, more=""):
    return f"\n\nSource: `results/{name}`{more}."


def size(n):
    return f"{int(n):,}"


# ---- cycles ----------------------------------------------------------------------------------------------------------------------
class Cycles:
    def __init__(self):
        self.r = {(x["call"], x["type"], x["shape"], x["axes"], x["code"], x["core"]): x for x in rows("cycles.csv")}
        self.calls = list(dict.fromkeys(k[:4] for k in self.r))

    def get(self, call, code, core, col="cycles"):
        x = self.r.get((*call, code, core))
        return float(x[col]) if x else math.nan

    def ratio(self, call, a, b, core):
        return self.get(call, a, core) / self.get(call, b, core)


def points(shape):
    return math.prod(int(v) for v in shape.split(","))


def describe(call):
    kind, typ, shape, axes = call
    s, a = [int(v) for v in shape.split(",")], [int(v) for v in axes.split(",")]
    what = " x ".join(size(v) for v in s)
    if len(s) > 1 and s[0] == 1:
        what = f"one line of {size(s[1])}"
    elif len(s) == 2 and a == [0]:
        what += ", columns"
    elif len(s) > 1 and a != [len(s) - 1]:
        what += ", axes " + ", ".join(str(v) for v in a) if len(a) > 1 else f", axis {a[0]}"
    return what


NAMES = {"numpy-fft": "`fft`", "numpy-ifft": "`ifft`", "numpy-rfft": "`rfft`", "numpy-irfft": "`irfft`", "torch-c2c": "`fft`, `fft2`", "torch-r2c": "`rfft`, `rfft2`", "torch-c2r": "`irfft2`",
         "torch-istft": "`istft`", "dct1": "DCT-I", "dct2": "DCT-II", "dct3": "DCT-III", "dct4": "DCT-IV", "dst2": "DST-II", "plan-c2c": "`pocketfft_c`", "plan-r2c": "`pocketfft_r`, forward", "plan-c2r": "`pocketfft_r`, backward"}


def x(v):
    return "-" if math.isnan(v) else f"{v:.2f}"


def t_calls(prefix, old="round 2", new="now", scalar="scalar", cores=CORES):
    c = Cycles()
    body = []
    for call in c.calls:
        if not call[0].startswith(prefix):
            continue
        body.append([NAMES[call[0]], call[1], describe(call)] + [x(c.ratio(call, old, new, k)) for k in cores] + [x(c.ratio(call, scalar, new, k)) for k in cores])
    return table(["call", "type", "array"] + [f"{CORE_NAMES[k]}" for k in cores] * 2, body, 3) + source("cycles.csv")


def groups(calls):
    """the calls in groups: (name, calls)"""
    one = [k for k in calls if k[0].startswith("numpy") and k[2].startswith("1,")]
    many = [k for k in calls if k[0].startswith("numpy") and k not in one]
    easy = [k for k in one if max_factor(points(k[2])) <= 11]
    return [("NumPy, one line, factors up to 11", easy), ("NumPy, one line, larger prime factors", [k for k in one if k not in easy]),
            ("NumPy, rows", [k for k in many if k[3] == str(k[2].count(","))]), ("NumPy, other axes", [k for k in many if k[3] != str(k[2].count(","))]),
            ("PyTorch", [k for k in calls if k[0].startswith("torch")]), ("SciPy, cosine and sine transforms", [k for k in calls if k[0].startswith("d")]),
            ("kernel, plan made before", [k for k in calls if k[0].startswith("plan")])]


def max_factor(n):
    f, best = 2, 1
    while n > 1:
        while n % f == 0:
            n, best = n // f, f
        f += 1
    return best


def spread(v):
    return f"{math.exp(sum(map(math.log, v)) / len(v)):.2f} ({min(v):.2f}-{max(v):.2f})"


def t_compilers():
    """GCC's code, and what clang makes of upstream's code when it may use vectors"""
    c = Cycles()
    cores = ("x60", "c920v2")
    body = [[name, len(cs)] + [spread([c.ratio(k, a, b, core) for k in cs]) for a, b in (("GCC, round 2", "GCC, now"), ("GCC, scalar", "GCC, now"), ("GCC, now", "now"), ("compiler", "now")) for core in cores]
            for name, cs in groups(c.calls)]
    return table(["calls", "number"] + [CORE_NAMES[k] for k in cores] * 4, body, 1) + source("cycles.csv", "; geometric mean (smallest-largest)")


def t_where():
    """what the cycles are spent on: the second round and now"""
    c = Cycles()
    body = []
    for call in [("plan-c2c", "double", "1024", "0"), ("plan-r2c", "double", "1024", "0"), ("numpy-fft", "double", "1,1024", "1"), ("numpy-fft", "double", "64,1024", "1"), ("numpy-fft", "double", "1024,64", "0"),
                 ("torch-r2c", "float", "4,14,14,384", "1,2"), ("dct2", "double", "256,256", "0,1")]:
        if call not in c.calls:
            continue
        for code in ("round 2", "now"):
            n = points(call[2])
            g = [c.get(call, code, "x60", k) / n for k in ("cycles", "vload", "vstore", "varith", "scalar_memory", "scalar_other", "instructions", "l1_misses", "dram_bytes")]
            body.append([f"{NAMES[call[0]]} {call[1]} {describe(call)}", code] + [f"{v:.1f}" for v in g[:7]] + [f"{g[7]:.2f}", f"{g[8]:.0f}"])
    return table(["call", "engine", "cycles", "vector loads", "vector stores", "vector arithmetic", "scalar memory", "other scalar", "instructions", "L1 misses", "DRAM bytes"], body, 2) + source("cycles.csv", ", per element, X60")


def t_summary():
    c = Cycles()
    body = [[name, len(cs)] + [spread([c.ratio(k, a, "now", core) for k in cs]) for a in ("round 2", "scalar") for core in CORES] for name, cs in groups(c.calls)]
    return table(["calls", "number"] + [CORE_NAMES[k] for k in CORES] * 2, body, 1) + source("cycles.csv", "; geometric mean (smallest-largest)")


def t_gem5():
    r = rows("gem5.csv")
    get = {(y["machine"], y["shape"], y["axis"], y["code"]): y for y in r}
    body = []
    for m, s, a in dict.fromkeys((y["machine"], y["shape"], y["axis"]) for y in r):
        q = {c: get[(m, s, a, c)] for c in ("scalar", "round 2", "now")}
        body.append([m, describe(("numpy-fft", "double", s, a))] + [f"{float(q[c]['cycles_per_point']):.1f}" for c in q] + [f"{float(q['round 2']['cycles_per_point']) / float(q['now']['cycles_per_point']):.2f}"]
                    + [f"{float(q[c]['dram_bytes_per_point']):.0f}" for c in q])
    return table(["machine", "`numpy.fft.fft`, `complex128`", "scalar", "round 2", "now", "round 2 / now", "scalar: DRAM bytes", "round 2", "now"], body, 2) + source("gem5.csv", ", cycles and bytes per point")


def t_instructions():
    r = rows("lengths_insns.csv")
    get = {(y["build"], y["cpu"], y["kind"], y["type"], int(y["n"])): int(y["insns_per_transform"]) for y in r}
    ns = list(dict.fromkeys(int(y["n"]) for y in r))
    fact = {int(y["n"]): y["factors"] for y in r}
    body = []
    for n in ns:
        line = [size(n), fact[n]]
        for kind in ("x2c", "c2c", "r2c"):
            s = get[("clang-scalar", "no-V", kind, "double", n)]
            line.append(size(s))
            line += [f"{s / get[('clang-dispatch', f'vlen={v}', kind, 'double', n)]:.1f}" for v in (128, 256, 512)]
        body.append(line)
    return table(["n", "factors", "kernel, scalar", "128", "256", "512", "`c2c`, scalar", "128", "256", "512", "`r2c`, scalar", "128", "256", "512"], body, 2) + source("lengths_insns.csv", ", clang, `double`")


# ---- checks ----------------------------------------------------------------------------------------------------------------------
BUILD = {"clang-whole": "clang, V for the whole program", "gcc-whole": "GCC, V for the whole program", "clang-dispatch": "clang, run-time dispatch", "gcc-dispatch": "GCC, run-time dispatch",
         "clang-guard": "clang, dispatch, guard pages", "gcc-guard": "GCC, dispatch, guard pages", "gcc-scalar": "GCC, without the engine", "clang-scalar": "clang, without the engine"}


def t_arrays():
    r = rows("check_arrays.csv")
    what = {"nd_check": "arrays", "long_check": "lines", "lifetime_check": "life cycle"}
    worst = [[f"{float(y[c]):.1e}" if y[c] else "" for c in ("worst_double", "worst_float")] for y in r]
    body = [[what[y["program"]] + (f", block at the {y['guard']} of its pages" if y["guard"] and y["program"] == "nd_check" else ""), BUILD[y["build"]], y["cpu"], size(y["cases"]), y["failed"], *w] for y, w in zip(r, worst)]
    body.append(["**all**", "", "", size(sum(int(y["cases"]) for y in r)), sum(1 if y["failed"] == "crashed" else int(y["failed"]) for y in r)] + [f"{max(float(w[i]) for w in worst if w[i]):.1e}" for i in (0, 1)])
    return table(["check", "build", "CPU", "cases", "failed", "largest error, `double`", "`float`"], body, 3) + source("check_arrays.csv")


def t_numpy():
    r = rows("check_numpy.csv")
    body = []
    for b, c in dict.fromkeys((y["build"], y["cpu"]) for y in r):
        q = [y for y in r if (y["build"], y["cpu"]) == (b, c)]
        e = {t: max(float(y["rel_to_scale"]) for y in q if y["type"] == t and y["rel_to_scale"]) for t in ("double", "float")}
        body.append([BUILD[b], c.replace("vlen=", "VLEN ").replace("no-V", "no V").replace("+guard-end", ", block at the end of its pages").replace("+guard-start", ", block at the start").replace("+", ", "),
                     size(len(q)), sum(y["result"] != "PASS" for y in q), f"{e['double']:.1e}", f"{e['float']:.1e}"])
    body.append(["**all**", "", size(len(r)), sum(y["result"] != "PASS" for y in r)] + [f"{max(float(y['rel_to_scale']) for y in r if y['type'] == t and y['rel_to_scale']):.1e}" for t in ("double", "float")])
    return table(["build", "CPU", "cases", "failed", "largest error, `double`", "`float`"], body, 2) + source("check_numpy.csv", f", {len({y['n'] for y in r})} lengths")


def t_batch():
    r = rows("batch_insns.csv")
    body = []
    for b in dict.fromkeys(y["build"] for y in r):
        q = [y for y in r if y["build"] == b]
        body.append([BUILD[b], ", ".join(dict.fromkeys(y["cpu"].replace("vlen=", "VLEN ").replace("no-V", "no V") for y in q)), len(q), sum(y["result"] != "PASS" for y in q), f"{max(float(y['max_rel_err_vs_numpy']) for y in q):.1e}"])
    return table(["build", "CPU", "cases", "failed", "largest error"], body, 2) + source("batch_insns.csv")


def t_fftw():
    r = rows("check_fftw.csv")
    body = [[BUILD[y["build"]], y["cpu"], size(y["cases"]), size(y["longest"]), y["failed"], f"{float(y['worst_double']):.1e}", f"{float(y['worst_float']):.1e}"] for y in r]
    return table(["build", "CPU", "cases", "longest line", "failed", "largest error, `double`", "`float`"], body, 2) + source("check_fftw.csv")


TABLES = {
    "summary": t_summary,
    "numpy-calls": lambda: t_calls("numpy"),
    "torch-calls": lambda: t_calls("torch"),
    "dct-calls": lambda: t_calls("d"),
    "kernel": lambda: t_calls("plan"),
    "compilers": t_compilers,
    "where": t_where,
    "gem5": t_gem5,
    "instructions": t_instructions,
    "check-arrays": t_arrays,
    "check-numpy": t_numpy,
    "check-batch": t_batch,
    "check-fftw": t_fftw,
}


def main():
    if "--print" in sys.argv:
        for name, f in TABLES.items():
            try:
                print(f"### {name}\n\n{f()}\n")
            except FileNotFoundError as e:
                print(f"### {name}\n\nmissing: {e.filename}\n")
        return 0
    stale = 0
    for path in sorted(glob.glob(os.path.join(ROOT, "docs", "*.md")) + [os.path.join(ROOT, "README.md")]):
        text = open(path).read()
        new = re.sub(r"(<!-- gen:([a-z0-9-]+) -->\n).*?(<!-- /gen -->)", lambda m: m[1] + TABLES[m[2]]() + "\n" + m[3], text, flags=re.S)
        if new == text:
            continue
        stale += 1
        name = os.path.relpath(path, ROOT)
        if "--check" in sys.argv:
            print(f"{name} is out of date: run docs/gen_tables.py")
        else:
            open(path, "w").write(new)
            print("updated", name)
    if not stale:
        print("all tables are up to date")
    return stale if "--check" in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())
