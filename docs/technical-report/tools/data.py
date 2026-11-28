"""Shared access to the raw result files for the report's figure and table generators.

Every number in a plot or a generated table comes from a file under results/ or docs/data/ of this repository;
nothing is typed in. Measured with clang 23.1.6 / GCC 15.3: kernel_insns.txt, final_insns.csv, xisa_*.txt,
correctness_*.csv. Measured with clang 19.1.1 / GCC 14.2.0: lengths_insns.csv, lengths_insns_before.csv,
batch_insns.csv, check_numpy.csv, numpy_distro_*.csv.
"""
import csv
import math
import os
import re
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(REPORT))
RES = os.path.join(REPO, "results")
DOCDATA = os.path.join(REPO, "docs", "data")
VLENS = (128, 256, 512)


def gmean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


@lru_cache(None)
def load(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f))


def _table(path, skip_comments=True):
    rows = []
    with open(path) as f:
        for line in f:
            if skip_comments and line.startswith("#"):
                continue
            if line.strip():
                rows.append(line.split())
    return rows


# ------------------------------------------------------------------ clang 23.1 / GCC 15.3 files
@lru_cache(None)
def kernel_txt():
    """results/kernel_insns.txt -> {(variant, n): [v128, v256, v512]}"""
    t = _table(os.path.join(RES, "kernel_insns.txt"))
    return {(r[0], int(r[1])): [int(x) for x in r[2:5]] for r in t[1:]}


@lru_cache(None)
def final():
    """results/final_insns.csv -> {(variant, compiler, cache, kind, type, n, vlen): insns}"""
    d = {}
    for r in load("final_insns.csv"):
        d[(r["variant"], r["compiler"], r["cache"], r["kind"], r["type"], int(r["n"]), r["vlen"])] = \
            int(r["insns_per_transform"])
    return d


def final_pair(kind, cache, typ, cc, n, vlen):
    """(scalar, rvv) of the final matrix; kind x2c is the kernel measure."""
    f = final()
    sv, rv = ("kernel-scalar-rv64gc", "kernel-rvv") if kind == "x2c" else ("scalar-rv64gc", "rvv")
    return f.get((sv, cc, cache, kind, typ, n, "-")), f.get((rv, cc, cache, kind, typ, n, str(vlen)))


@lru_cache(None)
def xisa_kernel():
    t = _table(os.path.join(RES, "xisa_insns.txt"))
    return {(r[0], r[1]): [int(x) for x in r[2:5]] for r in t[1:]}   # n = 1024, 4096, 65536


@lru_cache(None)
def xisa_api():
    t = _table(os.path.join(RES, "xisa_api_insns.txt"))
    return {(r[0], r[1]): [int(x) for x in r[2:6]] for r in t[1:]}   # n = 1024, 4096, 65536, 2^20





@lru_cache(None)
def correctness(label):
    return load(f"correctness_{label}.csv")


# ------------------------------------------------------------------ clang 19.1 / GCC 14.2 files
LENGTHS = [64, 256, 1000, 1024, 1331, 2197, 2401, 3087, 3125, 3888, 3993, 4096, 4099, 4199, 4410, 10007,
           44100, 48000, 65536]


@lru_cache(None)
def lengths():
    """results/lengths_insns.csv -> {(build, kind, type, n, cpu): insns}; factors in lengths_factors()."""
    return {(r["build"], r["kind"], r["type"], int(r["n"]), r["cpu"]): int(r["insns_per_transform"])
            for r in load("lengths_insns.csv")}


@lru_cache(None)
def lengths_before():
    return {(r["build"], r["kind"], r["type"], int(r["n"]), r["cpu"]): int(r["insns_per_transform"])
            for r in load("lengths_insns_before.csv")}


@lru_cache(None)
def lengths_factors():
    return {int(r["n"]): r["factors"] for r in load("lengths_insns.csv")}


@lru_cache(None)
def lengths_ns(typ="double"):
    return sorted({int(r["n"]) for r in load("lengths_insns.csv") if r["type"] == typ})


def L(cc, kind, n, cpu, typ="double", scalar=False):
    """count from lengths_insns.csv: cc in {clang, gcc}; cpu 'no-V' or a VLEN number."""
    b = f"{cc}-{'scalar' if scalar else 'dispatch'}"
    c = cpu if cpu == "no-V" else f"vlen={cpu}"
    return lengths()[(b, kind, typ, n, c)]


def Lscalar(cc, kind, n, typ="double"):
    return L(cc, kind, n, "no-V", typ, scalar=True)


def Lbefore(cc, kind, n, vlen):
    return lengths_before()[(f"{cc}-whole", kind, "double", n, f"vlen={vlen}")]


@lru_cache(None)
def batch():
    return load("batch_insns.csv")


def batch_get(build, kind, rows, n, cpu):
    for r in batch():
        if r["build"] == build and r["kind"] == kind and int(r["rows"]) == rows and int(r["n"]) == n \
                and r["cpu"] == cpu:
            return int(r["insns_per_call"])
    raise KeyError((build, kind, rows, n, cpu))


BATCH_SHAPES = [(8, 4096), (64, 1000), (64, 1024), (512, 256), (64, 4410), (5, 1024)]


@lru_cache(None)
def check_numpy():
    return load("check_numpy.csv")



@lru_cache(None)
def nd_counts():
    return load("numpy_distro_counts.csv")


def nd_count(variant, cpu, case, n):
    for r in nd_counts():
        if r["variant"] == variant and r["cpu"] == cpu and r["case"] == case and int(r["n"]) == n:
            return r
    raise KeyError((variant, cpu, case, n))


ND_CASES = [("fft", 1024), ("fft", 4096), ("fft", 65536), ("fft", 1000), ("fft", 44100), ("fft", 4099),
            ("rfft", 1024), ("rfft", 4096), ("rfft", 65536), ("rfft", 1000), ("rfft", 44100), ("rfft", 4099),
            ("irfft", 1024), ("irfft", 4096), ("irfft", 65536), ("irfft", 1000), ("irfft", 44100),
            ("irfft", 4099), ("fft2d", 1024)]


# ------------------------------------------------------------------ pocketfft factorisation (mirrors the header)
def cfftp_factors(n):
    fac, ln = [], n
    while ln % 8 == 0:
        fac.append(8); ln //= 8
    while ln % 4 == 0:
        fac.append(4); ln //= 4
    if ln % 2 == 0:
        ln //= 2
        fac.append(2)
        fac[0], fac[-1] = fac[-1], fac[0]
    d = 3
    while d * d <= ln:
        while ln % d == 0:
            fac.append(d); ln //= d
        d += 2
    if ln > 1:
        fac.append(ln)
    return fac





def cpasses(n):
    out, l1 = [], 1
    for ip in cfftp_factors(n):
        l2 = ip * l1
        out.append((ip, l1, n // l2))
        l1 = l2
    return out



