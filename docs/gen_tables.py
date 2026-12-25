#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Write the tables of the documents from the files in results/ (results/README.md describes them).

A table stands between <!-- gen:NAME --> and <!-- /gen --> in docs/*.md and README.md.
"""

import argparse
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
    path = os.path.join(ROOT, "results", name)
    if not os.path.exists(path):
        sys.exit(f"gen_tables.py: results/{name} does not exist")
    with open(path, newline="") as f:
        found = list(csv.DictReader(f))
    if not found:
        sys.exit(f"gen_tables.py: results/{name} has no rows")
    return found


def table(head, body, left=1):
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|" + ":---|" * left + "---:|" * (len(head) - left)]
        + ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    )


def source(name, more=""):
    return f"\n\nSource: `results/{name}`{more}."


def size(n):
    return f"{int(n):,}"


# ---- cycles ----------------------------------------------------------------------------------------------------------------------
class Cycles:
    def __init__(self):
        self.r = {
            (x["call"], x["type"], x["shape"], x["axes"], x["code"], x["core"]): x
            for x in rows("cycles.csv")
        }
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


NAMES = {
    "numpy-fft": "`fft`",
    "numpy-ifft": "`ifft`",
    "numpy-rfft": "`rfft`",
    "numpy-irfft": "`irfft`",
    "torch-c2c": "`fft`, `fft2`",
    "torch-r2c": "`rfft`, `rfft2`",
    "torch-c2r": "`irfft2`",
    "torch-istft": "`istft`",
    "dct1": "DCT-I",
    "dct2": "DCT-II",
    "dct3": "DCT-III",
    "dct4": "DCT-IV",
    "dst1": "DST-I",
    "dst2": "DST-II",
    "fftpack": "`fftpack.rfft`",
    "plan-c2c": "`pocketfft_c`",
    "plan-r2c": "`pocketfft_r`, forward",
    "plan-c2r": "`pocketfft_r`, backward",
}


SCIPY = ("d", "fftpack")


def x(v):
    return "-" if math.isnan(v) else f"{v:.2f}"


def t_calls(prefix):
    c = Cycles()
    body = [
        [NAMES[call[0]], call[1], describe(call)]
        + [x(c.ratio(call, "scalar", "engine", k)) for k in CORES]
        for call in c.calls
        if call[0].startswith(prefix)
    ]
    return table(["call", "type", "array", *CORE_NAMES.values()], body, 3) + source(
        "cycles.csv", ", cycles of the scalar code / of the engine"
    )


def groups(calls):
    """the calls in groups: (name, calls)"""
    one = [k for k in calls if k[0].startswith("numpy") and k[2].startswith("1,")]
    many = [k for k in calls if k[0].startswith("numpy") and k not in one]
    easy = [k for k in one if max_factor(points(k[2])) <= 11]
    return [
        ("NumPy, one line, factors up to 11", easy),
        ("NumPy, one line, larger prime factors", [k for k in one if k not in easy]),
        ("NumPy, rows", [k for k in many if k[3] == str(k[2].count(","))]),
        ("NumPy, other axes", [k for k in many if k[3] != str(k[2].count(","))]),
        ("PyTorch", [k for k in calls if k[0].startswith("torch")]),
        ("SciPy", [k for k in calls if k[0].startswith(SCIPY)]),
        ("kernel, plan made before", [k for k in calls if k[0].startswith("plan")]),
    ]


def max_factor(n):
    f, best = 2, 1
    while n > 1:
        while n % f == 0:
            n, best = n // f, f
        f += 1
    return best


def factors(n):
    f, found = 2, []
    while n > 1:
        while n % f == 0:
            n //= f
            found.append(f)
        f += 1
    return " x ".join(
        f"{p}^{found.count(p)}" if found.count(p) > 1 else str(p) for p in dict.fromkeys(found)
    )


def spread(v):
    return f"{math.exp(sum(map(math.log, v)) / len(v)):.2f} ({min(v):.2f}-{max(v):.2f})"


def t_compilers():
    """GCC's code, and what clang makes of upstream's code when it may use vectors"""
    c = Cycles()
    cores = ("x60", "c920v2")
    body = [
        [name, len(cs)]
        + [
            spread([c.ratio(k, a, b, core) for k in cs])
            for a, b in (
                ("GCC, scalar", "GCC, engine"),
                ("GCC, engine", "engine"),
                ("compiler", "engine"),
            )
            for core in cores
        ]
        for name, cs in groups(c.calls)
    ]
    return table(["calls", "number"] + [CORE_NAMES[k] for k in cores] * 3, body, 1) + source(
        "cycles.csv", "; geometric mean (smallest-largest)"
    )


def t_where():
    """what the cycles are spent on"""
    c = Cycles()
    body = []
    for call in [
        ("plan-c2c", "double", "1024", "0"),
        ("plan-r2c", "double", "1024", "0"),
        ("numpy-fft", "double", "1,1024", "1"),
        ("numpy-fft", "double", "64,1024", "1"),
        ("numpy-fft", "double", "1024,64", "0"),
        ("torch-r2c", "float", "4,14,14,384", "1,2"),
        ("dct2", "double", "256,256", "0,1"),
    ]:
        if call not in c.calls:
            continue
        for code in ("scalar", "engine"):
            n = points(call[2])
            g = [
                c.get(call, code, "x60", k) / n
                for k in (
                    "cycles",
                    "vload",
                    "vstore",
                    "varith",
                    "scalar_memory",
                    "scalar_other",
                    "instructions",
                    "l1_misses",
                    "dram_bytes",
                )
            ]
            body.append(
                [f"{NAMES[call[0]]} {call[1]} {describe(call)}", code]
                + [f"{v:.1f}" for v in g[:7]]
                + [f"{g[7]:.2f}", f"{g[8]:.0f}"]
            )
    return table(
        [
            "call",
            "code",
            "cycles",
            "vector loads",
            "vector stores",
            "vector arithmetic",
            "scalar memory",
            "other scalar",
            "instructions",
            "L1 misses",
            "DRAM bytes",
        ],
        body,
        2,
    ) + source("cycles.csv", ", per element, X60")


HEADLINE = [
    ("`numpy.fft.fft(x)`, 1,024 points, `complex128`", ("numpy-fft", "double", "1,1024", "1")),
    ("`numpy.fft.fft(x)`, 65,536 points", ("numpy-fft", "double", "1,65536", "1")),
    ("`numpy.fft.fft(x)`, 64 rows of 1,024", ("numpy-fft", "double", "64,1024", "1")),
    ("`numpy.fft.fft(x, axis=0)`, 1,024 rows of 64", ("numpy-fft", "double", "1024,64", "0")),
    ("`numpy.fft.rfft(x)`, 1,024 points, `float64`", ("numpy-rfft", "double", "1,1024", "1")),
    ("`numpy.fft.fft(x)`, 251 points, a prime", ("numpy-fft", "double", "1,251", "1")),
    ("`torch.fft.rfft`, 128 frames of 400, `float32`", ("torch-r2c", "float", "128,400", "1")),
    (
        "`torch.fft.rfft2`, 4 x 14 x 14 x 384, axes 1 and 2",
        ("torch-r2c", "float", "4,14,14,384", "1,2"),
    ),
    ("`scipy.fft.dctn(x)`, 256 x 256, `float64`", ("dct2", "double", "256,256", "0,1")),
]


def t_headline():
    c = Cycles()
    body = [
        [text] + [x(c.ratio(call, "scalar", "engine", k)) for k in CORES] for text, call in HEADLINE
    ]
    return table(["call", *CORE_NAMES.values()], body) + source(
        "cycles.csv", ", cycles of the scalar code / of the engine"
    )


def t_not_faster():
    """every call that is slower than the scalar code on one of the cores"""
    c = Cycles()
    body = []
    for call in c.calls:
        v = [c.ratio(call, "scalar", "engine", core) for core in CORES]
        if min(v) < 0.995:
            body.append(
                [NAMES[call[0]], call[1], describe(call)]
                + [f"**{x(w)}**" if w < 0.995 else x(w) for w in v]
            )
    return table(["call", "type", "array", *CORE_NAMES.values()], body, 3) + source(
        "cycles.csv",
        f", cycles of the scalar code / of the engine; {len(body)} of {len(c.calls)} calls",
    )


def t_plan_cache():
    """what NumPy would gain from keeping plans"""
    c = Cycles()
    body = []
    for call in c.calls:
        if math.isnan(c.get(call, "engine, 16 plans", "x60")):
            continue
        line = [NAMES[call[0]], call[1], size(points(call[2]))]
        for core in ("x60", "c920v2"):
            line += [
                size(c.get(call, "engine", core)),
                size(c.get(call, "engine, 16 plans", core)),
                x(c.ratio(call, "engine", "engine, 16 plans", core)),
            ]
        body.append(line)
    return table(
        [
            "call",
            "type",
            "n",
            "X60: a plan per call",
            "16 plans",
            "ratio",
            "C920v2: a plan per call",
            "16 plans",
            "ratio",
        ],
        body,
        2,
    ) + source("cycles.csv")


def t_code_size():
    """size of a module like NumPy's"""
    r = {(v["compiler"], v["level"], v["code"]): v for v in rows("code_size.csv")}
    names = {"GCC": "GCC 14, dispatch", "clang": "clang 19, V for all"}
    body = [
        [
            names[c],
            level,
            *[f"{int(r[c, level, k]['bytes']) / 1000:.0f}" for k in ("scalar", "engine")],
            *[f"{float(r[c, level, k]['cpu_seconds']):.0f}" for k in ("scalar", "engine")],
        ]
        for c, level in dict.fromkeys(k[:2] for k in r)
    ]
    return table(
        [
            "build",
            "",
            "upstream's code, KB",
            "engine",
            "upstream's code, seconds",
            "engine",
        ],
        body,
        2,
    ) + source("code_size.csv", " (`bench/code_size.py`)")


def t_summary():
    c = Cycles()
    body = [
        [name, len(cs)]
        + [spread([c.ratio(k, "scalar", "engine", core) for k in cs]) for core in CORES]
        for name, cs in groups(c.calls)
    ]
    return table(["calls", "number", *CORE_NAMES.values()], body, 1) + source(
        "cycles.csv",
        ", cycles of the scalar code / of the engine; geometric mean (smallest-largest)",
    )


def t_bottom():
    """the summary in short: smallest and largest geometric mean of four cores"""
    c = Cycles()
    one = [k for k in c.calls if k[0].startswith("numpy") and k[2].startswith("1,")]
    sets = [
        ("`numpy.fft`, one line", one),
        ("`numpy.fft`, arrays", [k for k in c.calls if k[0].startswith("numpy") and k not in one]),
        ("`torch.fft`", [k for k in c.calls if k[0].startswith("torch")]),
        ("`scipy.fft`, `scipy.fftpack`", [k for k in c.calls if k[0].startswith(SCIPY)]),
    ]
    body = []
    for name, cs in sets:
        v = [
            math.exp(sum(math.log(c.ratio(k, "scalar", "engine", core)) for k in cs) / len(cs))
            for core in CORES
        ]
        body.append([name, len(cs), f"{min(v):.1f} to {max(v):.1f}"])
    return table(["", "calls", "times fewer cycles than scalar code"], body) + source(
        "cycles.csv", "; geometric means, lowest and highest of four cores"
    )


def t_gem5():
    r = rows("gem5.csv")
    get = {(y["machine"], y["shape"], y["axis"], y["code"]): y for y in r}
    body = []
    for m, s, a in dict.fromkeys((y["machine"], y["shape"], y["axis"]) for y in r):
        both = [get[m, s, a, c] for c in ("scalar", "engine")]
        cycles = [float(y["cycles_per_point"]) for y in both]
        body.append(
            [m, describe(("numpy-fft", "double", s, a))]
            + [f"{c:.1f}" for c in cycles]
            + [f"{cycles[0] / cycles[1]:.2f}"]
            + [f"{float(y['dram_bytes_per_point']):.0f}" for y in both]
        )
    head = ["machine", "`numpy.fft.fft`, `complex128`", "scalar", "engine", "scalar / engine"]
    return table([*head, "scalar: DRAM bytes", "engine"], body, 2) + source(
        "gem5.csv", ", cycles and bytes per point"
    )


def t_memory():
    """the sentence of the README about large arrays"""
    get = {
        (y["machine"], y["shape"], y["code"]): float(y["cycles_per_point"])
        for y in rows("gem5.csv")
    }

    def factor(shape, code, order="in order"):
        q = [
            v / get[(m, s, "engine")]
            for (m, s, c), v in get.items()
            if s == shape and c == code and m.startswith(order)
        ]
        low, high = f"{min(q):.1f}", f"{max(q):.1f}"
        return low if low == high else f"{low} to {high}"

    return (
        "The estimates leave out the time that a core waits for memory. A timing simulation with caches and DRAM (gem5; `docs/performance-report.md`, section 8) includes it. There, on in-order cores, "
        f"`numpy.fft.fft(x, axis=0)` of 1,024 rows of 256 numbers is {factor('1024,256', 'scalar')} times as fast as with the scalar code, "
        f"one line of 65,536 points {factor('1,65536', 'scalar')} times; on an out-of-order core that line is {factor('1,65536', 'scalar', 'out of order')} times as fast."
    )


def t_matrix():
    get = {
        (y["machine"], y["shape"], y["strip_bytes"]): float(y["cycles_per_point"])
        for y in rows("gem5_matrix.csv")
    }
    body = []
    for m, s in dict.fromkeys(k[:2] for k in get):
        narrow, wide = (get[m, s, w] for w in ("256", "512"))
        body.append([m, size(int(s.split(",")[1])), f"{narrow:.1f}", f"{wide:.1f}"])
    return table(
        ["machine", "points", "strips of 256 bytes", "strips of 512 bytes"], body, 1
    ) + source("gem5_matrix.csv", ", cycles per point")


def t_width():
    r = rows("gem5_width.csv")
    machines = list(
        dict.fromkeys(
            y["machine"]
            for y in sorted(r, key=lambda y: (y["machine"].startswith("out"), len(y["machine"])))
        )
    )
    get = {
        (y["call"], y["shape"], y["machine"], y["group_bytes"]): float(y["cycles_per_point"])
        for y in r
    }
    body = []
    for c, s in dict.fromkeys((y["call"], y["shape"]) for y in r):
        n, k = (int(x) for x in s.split(","))
        two = [(get.get((c, s, m, "256")), get.get((c, s, m, "512"))) for m in machines]
        body.append(
            [n if c == "fft" else n // 2 + 1, f"`{c}` of {n:,} x {k}"]
            + [f"{a / b:.2f}" if a and b else "" for a, b in two]
        )
    body.sort(key=lambda y: y[0])
    for y in body:
        y[0] = size(y[0])
    return table(["rows", "columns of", *machines], body, 2) + source(
        "gem5_width.csv", ", cycles with 256 / with 512 bytes"
    )


def t_instructions():
    r = rows("instructions.csv")
    get = {
        (y["build"], y["cpu"], y["kind"], y["type"], int(y["n"])): int(y["instructions"]) for y in r
    }
    ns = list(dict.fromkeys(int(y["n"]) for y in r))
    fact = {int(y["n"]): y["factors"] for y in r}
    body = []
    for n in ns:
        line = [size(n), fact[n]]
        for kind in ("x2c", "c2c", "r2c"):
            s = get[("clang-scalar", "no V", kind, "double", n)]
            line.append(size(s))
            line += [
                f"{s / get[('clang-dispatch', f'VLEN {v}', kind, 'double', n)]:.1f}"
                for v in (128, 256, 512)
            ]
        body.append(line)
    return table(
        [
            "n",
            "factors",
            "kernel, scalar",
            "128",
            "256",
            "512",
            "`c2c`, scalar",
            "128",
            "256",
            "512",
            "`r2c`, scalar",
            "128",
            "256",
            "512",
        ],
        body,
        2,
    ) + source("instructions.csv", ", clang, `double`")


# ---- checks ----------------------------------------------------------------------------------------------------------------------
BUILD = {
    "clang-whole": "clang, V for the whole program",
    "gcc-whole": "GCC, V for the whole program",
    "clang-dispatch": "clang, run-time dispatch",
    "gcc-dispatch": "GCC, run-time dispatch",
    "gcc-scalar": "GCC, without the engine",
    "clang-scalar": "clang, without the engine",
}
SPECIAL = {
    "": "",
    "all-ones": ", all ones",
    "half-vl": ", vl = AVL/2",
    "guard-after": ", guard page after each block",
    "guard-before": ", guard page before each block",
    "switched-off": ", `POCKETFFT_DISABLE_RVV`",
}


def t_arrays():
    r = rows("check_arrays.csv")
    what = {
        "nd_check": "arrays",
        "long_check": "lines",
        "lifetime_check": "life cycle",
        "v071_check": "draft V 0.7.1",
        "uses_check": "other uses",
    }
    worst = [
        [f"{float(y[c]):.1e}" if y[c] else "" for c in ("worst_double", "worst_float")] for y in r
    ]
    body = [
        [
            what[y["program"]],
            BUILD[y["build"]],
            y["cpu"] + SPECIAL[y["special"]],
            size(y["cases"]),
            y["failed"],
            *w,
        ]
        for y, w in zip(r, worst)
    ]
    body.append(
        [
            "**all**",
            "",
            "",
            size(sum(int(y["cases"]) for y in r)),
            sum(int(y["failed"]) for y in r),
        ]
        + [f"{max(float(w[i]) for w in worst if w[i]):.1e}" for i in (0, 1)]
    )
    return table(
        ["check", "build", "CPU", "cases", "failed", "largest error, `double`", "`float`"], body, 3
    ) + source("check_arrays.csv")


def t_accuracy():
    """the largest errors of this engine and of the scalar code"""
    r = rows("check_rounding.csv")
    body = []
    for kind in dict.fromkeys(y["input"] for y in r):
        line = [kind]
        for typ in ("double", "float"):
            for scalar in (False, True):
                w = max(
                    (
                        y
                        for y in r
                        if y["input"] == kind
                        and y["type"] == typ
                        and (y["build"] == "gcc-scalar") == scalar
                    ),
                    key=lambda y: float(y["worst_eps"]),
                )
                line.append(f"{float(w['worst_eps']):.1f} (`{w['transform']}`, {w['n']})")
        body.append(line)
    return table(
        [
            "input",
            "`double`, engine",
            "`double`, scalar code",
            "`float`, engine",
            "`float`, scalar code",
        ],
        body,
    ) + source("check_rounding.csv")


def against_numpy(name):
    r = rows(name)
    configurations = {}
    for y in r:
        configurations.setdefault((BUILD[y["build"]], y["cpu"] + SPECIAL[y["special"]]), []).append(
            y
        )

    def line(q):
        worst = [
            max((float(y[c]) for y in q if y[c]), default=None)
            for c in ("worst_double", "worst_float")
        ]
        numbers = [size(sum(int(y["cases"]) for y in q)), sum(int(y["failed"]) for y in q)]
        return numbers + ["" if w is None else f"{w:.1e}" for w in worst]

    body = [[*k, *line(q)] for k, q in configurations.items()] + [["**all**", "", *line(r)]]
    head = ["build", "CPU", "cases", "failed", "largest error, `double`", "`float`"]
    return table(head, body, 2) + source(name)


def t_fftw():
    r = rows("check_fftw.csv")
    body = [
        [
            BUILD[y["build"]],
            y["cpu"],
            size(y["cases"]),
            size(y["longest"]),
            y["failed"],
            f"{float(y['worst_double']):.1e}",
            f"{float(y['worst_float']):.1e}",
        ]
        for y in r
    ]
    return table(
        ["build", "CPU", "cases", "longest line", "failed", "largest error, `double`", "`float`"],
        body,
        2,
    ) + source("check_fftw.csv")


def t_result():
    """all checks in one paragraph"""
    files = ("check_arrays", "check_numpy", "check_rows", "check_fftw", "check_rounding")
    a, n, b, f, e = (rows(x + ".csv") for x in files)
    count = [sum(int(y["cases"]) for y in r) for r in (a, n, b, f)]
    failed = [sum(int(y["failed"]) for y in r) for r in (a, n, b, f)]
    rms = [
        max(
            [float(y["worst_" + t]) for y in a if y["worst_" + t] and y["code"] == "engine"]
            + [float(y["worst_eps"]) * unit for y in e if y["type"] == t and y["code"] == "engine"]
        )
        for t, unit in (("double", 2.0**-52), ("float", 2.0**-23))
    ]
    single = [
        [max(float(y["worst_" + t]) for y in f if y["code"] == code) for t in ("double", "float")]
        for code in ("engine", "scalar")
    ]
    eps = [max(float(y["worst_eps"]) for y in e if y["code"] == c) for c in ("engine", "scalar")]
    return (
        f"{size(sum(count))} checks, {sum(failed) or 'none'} failed: {size(count[0])} with random arrays, single lines, other uses and allocations that fail, {size(count[1] + count[2])} against NumPy, {size(count[3])} against FFTW. "
        f"The largest relative rms error of a transform with the engine is {rms[0]:.1e} for `double` and {rms[1]:.1e} for `float`; against FFTW, the largest single error divided by the largest number of the reference is {single[0][0]:.1e} and {single[0][1]:.1e} "
        f"(scalar code: {single[1][0]:.1e} and {single[1][1]:.1e}). For the inputs that are hardest on sums, the largest rms error is {eps[0]:.1f} epsilon; with the scalar code it is {eps[1]:.1f}."
    )


def t_consumers():
    """the sentence of the README about the tests of NumPy, SciPy and PyTorch"""
    said = []
    for name, file, col, engine in (
        ("NumPy", "numpy", "variant", "rvv"),
        ("SciPy", "scipy", "module", "rvv"),
        ("PyTorch", "torch", "kernels", "engine"),
    ):
        r = [
            y for y in rows(f"{file}_distro_tests.csv") if y[col] == engine and y["cpu"] != "novec"
        ]
        passed, all_ = (
            min(int(y["passed"]) for y in r),
            max(int(y["passed"]) + int(y["failed"]) + int(y["errors"]) for y in r),
        )
        said.append(f"{size(passed)} of {size(all_)} pass in {name}")
    return (
        "The projects' own FFT tests, run on Ubuntu's packages for riscv64 with the engine at vector lengths from 128 to 1,024 bits: "
        + ", ".join(said)
        + ". `docs/numpy-distro.md` shows them, and section 7 there what the others are about."
    )


def t_scipy_tests():
    cpu = {"novec": "no V"}
    module = {
        "distro": "Ubuntu's module",
        "norvv": "`norvv`: this header without the engine",
        "rvv": "`rvv`",
    }
    body = [
        [
            module[y["module"]],
            cpu.get(y["cpu"], y["cpu"].replace("vlen", "VLEN ")),
            size(y["passed"]),
            y["failed"],
            y["errors"],
            y["skipped"],
            y["xfailed"],
            ", ".join(f"`{t.split('::')[-1]}`" for t in y["failed_tests"].split()),
        ]
        for y in rows("scipy_distro_tests.csv")
    ]
    head = [
        "module",
        "emulated CPU",
        "passed",
        "failed",
        "errors",
        "skipped",
        "failures that SciPy expects",
        "failed test",
    ]
    return table(head, body, 2) + source("scipy_distro_tests.csv")


KERNELS = {
    "distro": "PyTorch's own",
    "engine": "the extension",
    "threads": "the extension, up to four threads however small the tensor",
}


def t_torch_tests():
    body = [
        [
            KERNELS[y["kernels"]],
            {"novec": "no V"}.get(y["cpu"], y["cpu"].replace("vlen", "VLEN ")),
            y["passed"],
            y["failed"],
            y["errors"],
            y["skipped"],
        ]
        for y in rows("torch_distro_tests.csv")
    ]
    return table(
        ["kernels", "emulated CPU", "passed", "failed", "errors", "skipped"], body, 2
    ) + source("torch_distro_tests.csv")


def t_torch_ops():
    what = {
        "test_ops.py": "results, arrays given for the result, views, references, fake tensors",
        "test_ops_gradients.py": "gradients and their gradients",
        "test_ops_fwd_gradients.py": "forward mode",
        "test_ops_jit.py": "compiled functions",
    }
    body = [
        [
            f"`test/{y['file']}`: {what[y['file']]}",
            KERNELS[y["kernels"]],
            {"novec": "no V"}.get(y["cpu"], y["cpu"].replace("vlen", "VLEN ")),
            size(y["passed"]),
            y["failed"],
            y["errors"],
            y["skipped"],
            y["xfailed"],
        ]
        for y in sorted(rows("torch_distro_ops.csv"), key=lambda y: list(what).index(y["file"]))
    ]
    return table(
        [
            "PyTorch's test file",
            "kernels",
            "emulated CPU",
            "passed",
            "failed",
            "errors",
            "skipped",
            "failures that PyTorch expects",
        ],
        body,
        3,
    ) + source("torch_distro_ops.csv")


WORDS = "none one two three four five six seven eight nine ten eleven twelve".split()


def torch_gains():
    get = {
        (y["call"], y["core"], y["kernels"]): float(y["cycles"])
        for y in rows("torch_distro_cycles.csv")
    }
    return get, {
        (c, x): get[c, x, "distro"] / get[c, x, "engine"] for c, x, k in get if k == "engine"
    }


def t_extension():
    """the sentence of the README about the extension"""
    _, gain = torch_gains()
    return (
        f"With Ubuntu's PyTorch 2.6.0 the extension makes {WORDS[len({c for c, _ in gain})]} typical calls from Python {min(gain.values()):.1f} to {max(gain.values()):.0f} times as fast on the four cores "
        "of the estimates (`docs/numpy-distro.md`, section 8)."
    )


def t_imitation():
    """the paragraph of the performance report that compares calls in the real PyTorch with those of bench/calls.cpp"""
    real, gain = torch_gains()
    imitated = {
        (y["call"], y["shape"], y["axes"], y["core"], y["code"]): float(y["cycles"])
        for y in rows("cycles.csv")
        if y["type"] == "float"
    }
    pairs = {
        "`torch.fft.rfft(x)`, 128 x 400, `float32`": ("torch-r2c", "128,400", "1"),
        "`torch.fft.fft2(x)`, 256 x 256, `complex64`": ("torch-c2c", "256,256", "0,1"),
        "`torch.fft.rfft2(x, dim=(1, 2))`, 4 x 14 x 14 x 384": ("torch-r2c", "4,14,14,384", "1,2"),
        "`torch.fft.irfft2(x)`, 4 x 32 x 64 x 64": ("torch-c2r", "4,32,64,64", "2,3"),
    }
    own, ours, gains = [], [], []
    for call, key in pairs.items():
        for core in dict.fromkeys(x for _, x in gain):
            if (*key, core, "GCC, scalar") in imitated:
                own.append(real[call, core, "distro"] / imitated[(*key, core, "GCC, scalar")] - 1)
            ours.append(real[call, core, "engine"] / imitated[(*key, core, "engine")] - 1)
            gains.append(
                gain[call, core]
                / (imitated[(*key, core, "scalar")] / imitated[(*key, core, "engine")])
                - 1
            )
    return (
        f"{WORDS[len(pairs)].capitalize()} of the calls in the real PyTorch are also in `bench/calls.cpp`. PyTorch's own kernels take {min(own):.0%} to {max(own):.0%} more cycles than their imitation compiled by GCC, as Ubuntu's PyTorch is "
        f"(X60 and C920v2), and the extension {min(ours):.0%} to {max(ours):.0%} more than its imitation (four cores): that is the interpreter, PyTorch's dispatcher and the new tensor. So the benchmark makes the "
        f"calls that PyTorch makes. The gains of the whole calls are between {-min(gains):.0%} smaller and {max(gains):.0%} larger than those in this report, whose scalar code was compiled by clang."
    ).replace("%", " %")


def t_torch_cycles():
    r = rows("torch_distro_cycles.csv")
    get = {(y["call"], y["kernels"], y["core"]): float(y["cycles"]) for y in r}
    cores = list(dict.fromkeys(y["core"] for y in r))
    body = []
    for c in dict.fromkeys(y["call"] for y in r):
        a, b = ([get[c, k, x] for x in cores] for k in ("distro", "engine"))
        body.append(
            [c] + [size(q) for p in zip(a, b) for q in p] + [f"{p / q:.1f}" for p, q in zip(a, b)]
        )
    head = [f"{CORE_NAMES[c]}: {k}" for c in cores for k in ("PyTorch's own", "engine")] + [
        f"ratio, {CORE_NAMES[c]}" for c in cores
    ]
    return table(["call", *head], body) + source(
        "torch_distro_cycles.csv", ", estimated cycles per call"
    )


def t_scipy_float():
    r = [y for y in rows("scipy_distro_float.csv") if y["lengths"] != "1"]
    get = {(y["module"], y["transform"], y["type"]): y for y in r}
    name = {"dct": "cosine", "dst": "sine"}
    body = []
    for x, t in dict.fromkeys((y["transform"], y["type"]) for y in r):
        a, b = get["scalar code", x, t], get["engine", x, t]
        body.append(
            [f"{name[x]}, type {t}"]
            + [
                q
                for k in ("mean_error_1e-7", "largest_error_1e-7", "above_1e-7")
                for q in (a[k], b[k])
            ]
        )
    head = [
        f"{k}, {w}"
        for k in ("mean error", "largest error", "lengths with more than 1")
        for w in ("scalar code", "engine")
    ]
    return table(["transform of `float32`", *head], body) + source(
        "scipy_distro_float.csv",
        f", {size(r[0]['lengths'])} lengths from 2 to 1,100, unit 1e-7 of the largest result",
    )


def t_mistakes():
    """which check finds how many of the mistakes that were made on purpose"""
    r = rows("mistakes.csv")
    count = {}
    for y in r:
        who = y["found by"]
        who = (
            "nothing: the change has no effect that a caller could see"
            if who.startswith("nothing")
            else who
        )
        count[who] = count.get(who, 0) + 1
    body = sorted(
        ([k, v] for k, v in count.items()), key=lambda y: (y[0].startswith("nothing"), -y[1])
    )
    return table(["found by", "changed versions"], body + [["**all**", len(r)]]) + source(
        "mistakes.csv", " with the changed lines"
    )


TABLES = {
    "headline": t_headline,
    "bottom": t_bottom,
    "summary": t_summary,
    "numpy-calls": lambda: t_calls("numpy"),
    "torch-calls": lambda: t_calls("torch"),
    "scipy-calls": lambda: t_calls(SCIPY),
    "kernel": lambda: t_calls("plan"),
    "compilers": t_compilers,
    "where": t_where,
    "plan-cache": t_plan_cache,
    "not-faster": t_not_faster,
    "code-size": t_code_size,
    "memory": t_memory,
    "gem5": t_gem5,
    "matrix": t_matrix,
    "width": t_width,
    "instructions": t_instructions,
    "check-arrays": t_arrays,
    "accuracy": t_accuracy,
    "check-numpy": lambda: against_numpy("check_numpy.csv"),
    "check-batch": lambda: against_numpy("check_rows.csv"),
    "check-fftw": t_fftw,
    "consumers": t_consumers,
    "extension": t_extension,
    "torch-imitation": t_imitation,
    "scipy-tests": t_scipy_tests,
    "scipy-float": t_scipy_float,
    "torch-tests": t_torch_tests,
    "torch-ops": t_torch_ops,
    "torch-cycles": t_torch_cycles,
    "mistakes": t_mistakes,
    "result": t_result,
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="write nothing; status 1 if a table is out of date"
    )
    check = parser.parse_args().check
    stale = 0
    for path in sorted(
        [*glob.glob(os.path.join(ROOT, "docs", "*.md")), os.path.join(ROOT, "README.md")]
    ):
        with open(path) as f:
            text = f.read()
        new = re.sub(
            r"(<!-- gen:([a-z0-9-]+) -->\n).*?(<!-- /gen -->)",
            lambda m: m[1] + TABLES[m[2]]() + "\n" + m[3],
            text,
            flags=re.S,
        )
        if new == text:
            continue
        stale += 1
        name = os.path.relpath(path, ROOT)
        if check:
            print(f"{name} is out of date: run docs/gen_tables.py")
        else:
            with open(path, "w") as f:
                f.write(new)
            print("updated", name)
    if not stale:
        print("all tables are up to date")
    return 1 if stale and check else 0


if __name__ == "__main__":
    sys.exit(main())
