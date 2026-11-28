"""Shared access to the raw result files for the report's figure and table generators.

Every number in a plot or a generated table comes from a file under results/ or docs/data/ of this repository;
nothing is typed in. First round (2026-11-08, clang 23.1.6 / GCC 15.3): kernel_insns.txt, final_insns.csv,
the per-step *.txt files, xisa_*.txt, x86_native_fftw_vs_pocketfft.txt, correctness_*.csv, docs/data/*.txt.
Second round (2026-11-28, clang 19.1.1 / GCC 14.2.0): lengths_insns.csv, lengths_insns_before.csv,
batch_insns.csv, check_numpy.csv, lmul_generic_experiment.txt, numpy_distro_*.csv.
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


# ------------------------------------------------------------------ first round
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
def c2c_first():
    """results/c2c_insns.txt (first RVV version, GCC 15, API no cache)."""
    t = _table(os.path.join(RES, "c2c_insns.txt"))
    return [(r[0], int(r[1]), int(r[2]), [int(x) for x in r[3:6]]) for r in t[1:]]


@lru_cache(None)
def c2c_v2():
    t = _table(os.path.join(RES, "c2c_insns_v2.txt"))
    return {(r[0], r[1], int(r[2])): [int(x) for x in r[3:6]] for r in t[1:]}


def _kv(path):
    d = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"n=(\d+)\s+(.*)", line.strip())
            if m:
                toks = m.group(2).split()
                d[int(m.group(1))] = {toks[i]: int(toks[i + 1]) for i in range(0, len(toks), 2)}
    return d


@lru_cache(None)
def api_steps():
    """API without plan cache, clang 23, VLEN 256: passes only / + twiddles / + copies."""
    v1 = _kv(os.path.join(RES, "api_nocache_insns.txt"))
    v2 = _kv(os.path.join(RES, "api_nocache_insns_v2.txt"))
    t3 = _table(os.path.join(RES, "api_nocache_insns_v3.txt"))
    v3 = {int(r[0]): [int(x) for x in r[1:]] for r in t3[1:]}
    return v1, v2, v3


@lru_cache(None)
def api_cache16():
    t = _table(os.path.join(RES, "api_cache16_insns.txt"))
    return {int(r[0]): [int(x) for x in r[1:]] for r in t[1:]}


@lru_cache(None)
def lmul_first():
    t = _table(os.path.join(RES, "lmul_experiment.txt"))
    return {(r[0], int(r[1])): [int(x) for x in r[2:5]] for r in t[1:]}


@lru_cache(None)
def x86_native():
    t = _table(os.path.join(RES, "x86_native_fftw_vs_pocketfft.txt"))
    return [(r[0], int(r[1]), int(r[2]), int(r[3]), float(r[4])) for r in t[1:]]


@lru_cache(None)
def remeasured(name):
    """docs/data/{kernel,api}_insns_remeasured.txt -> {(bin, kind, type, n): [v128, v256, v512]}"""
    t = _table(os.path.join(DOCDATA, name))
    return {(r[0], r[1], r[2], int(r[3])): [int(x) for x in r[4:7]] for r in t[1:]}


@lru_cache(None)
def correctness(label):
    return load(f"correctness_{label}.csv")


# ------------------------------------------------------------------ second round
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
    """count of the second round: cc in {clang, gcc}; cpu 'no-V' or a VLEN number."""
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
def lmul_generic():
    """results/lmul_generic_experiment.txt -> (clang {(kind, n, vlen): [l1, l2, l4]}, gcc {(kind, n): [l2, l4]})"""
    clang, gcc = {}, {}
    in_gcc = False
    with open(os.path.join(RES, "lmul_generic_experiment.txt")) as f:
        for line in f:
            if line.startswith("# gcc"):
                in_gcc = True
                continue
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            if in_gcc:
                gcc[(p[0], int(p[1]))] = [int(p[4]), int(p[5])]
            else:
                clang[(p[0], int(p[1]), int(p[2]))] = [int(x) for x in p[3:6]]
    return clang, gcc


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


def rfftp_factors(n):
    fac, ln = [], n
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


CLMUL = {2: 4, 3: 2, 4: 2, 5: 1, 7: 1, 8: 1, 11: 1}   # POCKETFFT_RVV_LMUL*, generic radix: 4
RLMUL = {2: 4, 3: 2, 4: 2, 5: 1}                      # POCKETFFT_RVV_RLMUL*, generic radix: 4


def cpasses(n):
    out, l1 = [], 1
    for ip in cfftp_factors(n):
        l2 = ip * l1
        out.append((ip, l1, n // l2))
        l1 = l2
    return out


def cmode(ip, ido, vlen, sew):
    """loop shape that drive() selects (pocketfft_rvv.h); G = generic pass (drive_g)."""
    if ip not in CLMUL:
        return "G"
    if ido == 1:
        return "W"
    vlmax = vlen // sew * CLMUL[ip]
    return "A" if ido - 1 >= (vlmax + 1) // 2 else "B"


def rpasses_fwd(n):
    fac = rfftp_factors(n)
    out, l1 = [], n
    for k1 in range(len(fac)):
        k = len(fac) - k1 - 1
        ip = fac[k]
        ido = n // l1
        l1 //= ip
        out.append((ip, l1, ido))
    return out


def rmode(ip, l1, ido, vlen, sew):
    """main-loop shape that rdrive() selects (pocketfft_rvv_real.h); G = generic pass (rg<>)."""
    if ip not in RLMUL:
        return "G"
    if ido <= 2:
        return "E"
    nvec = (ido - 1) // 2
    vlmax = vlen // sew * RLMUL[ip]
    return "M" if (nvec >= (vlmax + 1) // 2 or nvec >= l1) else "K"
