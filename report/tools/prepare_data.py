#!/usr/bin/env python3
"""prepare_data.py - derive the plot data of the technical report from the raw measurements.

Reads only ../../results/*.{csv,txt} and ../../docs/data/*.txt (never modifies them) and writes
whitespace-separated tables for pgfplots plus a few generated LaTeX fragments into ../data/.
Standard library only.  Run from anywhere:  python3 report/tools/prepare_data.py
"""
import csv
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
REPO = os.path.dirname(REPORT)
RES = os.path.join(REPO, "results")
DOCDATA = os.path.join(REPO, "docs", "data")
OUT = os.path.join(REPORT, "data")
os.makedirs(OUT, exist_ok=True)

VLENS = (128, 256, 512)


def fmt(x):
    if isinstance(x, float):
        if x == 0:
            return "0"
        if abs(x) < 1e-3 or abs(x) >= 1e7:
            return "%.6e" % x
        return "%.6f" % x
    return str(x)


def write(name, header, rows):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(fmt(x) for x in r) + "\n")
    return path


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


# ------------------------------------------------------------------------------------------
# 1. final matrix (results/final_insns.csv)
# ------------------------------------------------------------------------------------------
final = {}
dups = 0
with open(os.path.join(RES, "final_insns.csv")) as f:
    for row in csv.DictReader(f):
        key = (row["variant"], row["compiler"], row["cache"], row["kind"], row["type"],
               int(row["n"]), row["vlen"])
        if key in final:
            dups += 1
        final[key] = int(row["insns_per_transform"])
print("final_insns.csv: %d rows (%d duplicate keys)" % (len(final), dups))


def final_series(kind, cache, typ, cc):
    """rows n scalar r128 r256 r512 s128 s256 s512 for one (kind, cache, type, compiler)."""
    if kind == "x2c":
        sv, rv = "kernel-scalar-rv64gc", "kernel-rvv"
    else:
        sv, rv = "scalar-rv64gc", "rvv"
    rows = []
    for n in (1024, 4096, 65536, 1048576):
        s = final.get((sv, cc, cache, kind, typ, n, "-"))
        r = [final.get((rv, cc, cache, kind, typ, n, str(v))) for v in VLENS]
        if s is None or None in r:
            continue
        rows.append([n, s] + r + [s / x for x in r])
    return rows


HDR = ["n", "scalar", "r128", "r256", "r512", "s128", "s256", "s512"]
summary = []   # for the heat map
for kind, cache, typ, label in [
        ("x2c", "16", "double", r"kernel (plan cached)"),
        ("c2c", "0", "double", r"\texttt{c2c}, no cache"),
        ("c2c", "0", "float", r"\texttt{c2c}, no cache"),
        ("c2c", "16", "double", r"\texttt{c2c}, plan reused"),
        ("c2c", "16", "float", r"\texttt{c2c}, plan reused"),
        ("r2c", "0", "double", r"\texttt{r2c}, no cache"),
        ("r2c", "0", "float", r"\texttt{r2c}, no cache"),
        ("r2c", "16", "double", r"\texttt{r2c}, plan reused"),
        ("r2c", "16", "float", r"\texttt{r2c}, plan reused"),
        ("c2r", "0", "double", r"\texttt{c2r}, no cache"),
        ("c2r", "0", "float", r"\texttt{c2r}, no cache"),
        ("c2r", "16", "double", r"\texttt{c2r}, plan reused"),
        ("c2r", "16", "float", r"\texttt{c2r}, plan reused")]:
    line = [label, typ]
    for cc in ("clang", "gcc"):
        rows = final_series(kind, cache, typ, cc)
        write("final_%s_c%s_%s_%s.dat" % (kind, cache, typ, cc), HDR, rows)
        for j in range(3):
            line.append(gmean([r[5 + j] for r in rows]) if rows else float("nan"))
    summary.append(line)

# ---- heat map of the geometric-mean reduction (generated TikZ) ---------------------------------
# sequential blue ramp of the reference palette (steps 100..700), log scale 1x .. 32x
RAMP = ["cde2fb", "b7d3f6", "9ec5f4", "86b6ef", "6da7ec", "5598e7", "3987e5", "2a78d6",
        "256abf", "1c5cab", "184f95", "104281", "0d366b"]
RNAME = "abcdefghijklm"


def ramp_color(v, lo=1.0, hi=32.0):
    t = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
    t = min(max(t, 0.0), 1.0)
    i = int(round(t * (len(RAMP) - 1)))
    return "hm%s" % RNAME[i], (i >= 6)


cw, ch = 1.32, 0.42
lines = [r"\definecolor{hm%s}{HTML}{%s}" % (RNAME[i], RAMP[i].upper()) for i in range(len(RAMP))]
lines.append(r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]")
cols = ["128", "256", "512"]
x0 = {"clang": 6.2, "gcc": 6.2 + 3 * cw + 0.45}
lines.append(r"\node[anchor=south] at (%.3f,%.3f) {\textbf{clang 23} \textcolor{inkmuted}{(\VLEN{})}};" % (x0["clang"] + 1.5 * cw, 0.5))
lines.append(r"\node[anchor=south] at (%.3f,%.3f) {\textbf{GCC 15.3} \textcolor{inkmuted}{(\VLEN{})}};" % (x0["gcc"] + 1.5 * cw, 0.5))
for cc in ("clang", "gcc"):
    for j, c in enumerate(cols):
        lines.append(r"\node[anchor=south,text=inkmuted] at (%.3f,%.3f) {%s};" % (x0[cc] + (j + 0.5) * cw, 0.05, c))
for i, line in enumerate(summary):
    y = -(i + 1) * ch
    lines.append(r"\node[anchor=west] at (0,%.3f) {%s};" % (y + ch / 2, line[0]))
    lines.append(r"\node[anchor=west,text=inksecondary] at (4.55,%.3f) {%s};" % (y + ch / 2, line[1]))
    for k, cc in enumerate(("clang", "gcc")):
        for j in range(3):
            v = line[2 + 3 * k + j]
            col, dark = ramp_color(v)
            xx = x0[cc] + j * cw
            lines.append(r"\fill[fill=%s] (%.3f,%.3f) rectangle (%.3f,%.3f);" %
                         (col, xx + 0.02, y + 0.02, xx + cw - 0.02, y + ch - 0.02))
            lines.append(r"\node[text=%s] at (%.3f,%.3f) {%.2f$\times$};" %
                         ("white" if dark else "inkprimary", xx + cw / 2, y + ch / 2, v))
ly = -(len(summary) + 1) * ch - 0.25
for t in range(len(RAMP)):
    lines.append(r"\fill[fill=hm%s] (%.3f,%.3f) rectangle (%.3f,%.3f);" %
                 (RNAME[t], x0["clang"] + t * 0.45, ly, x0["clang"] + (t + 1) * 0.45, ly + 0.22))
for v in (1, 2, 4, 8, 16, 32):
    t = math.log(v) / math.log(32) * len(RAMP) * 0.45
    lines.append(r"\node[anchor=north,text=inksecondary] at (%.3f,%.3f) {%d$\times$};" % (x0["clang"] + t, ly - 0.02, v))
lines.append(r"\node[anchor=east,text=inksecondary] at (%.3f,%.3f) {colour scale (log):};" % (x0["clang"] - 0.1, ly + 0.11))
lines.append(r"\end{tikzpicture}")
with open(os.path.join(OUT, "summary_heatmap.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")

# ---- GCC / clang ratio at VLEN 256 --------------------------------------------------------------
rows = []
for kind, cache in (("x2c", "16"), ("c2c", "16"), ("c2c", "0"), ("r2c", "0"), ("c2r", "0")):
    for typ in ("double", "float"):
        for n in (1024, 4096, 65536, 1048576):
            rv = "kernel-rvv" if kind == "x2c" else "rvv"
            c = final.get((rv, "clang", cache, kind, typ, n, "256"))
            g = final.get((rv, "gcc", cache, kind, typ, n, "256"))
            if c and g:
                rows.append(["%s-%s-%s" % (kind, cache, typ), n, c, g, g / c])
for series in sorted(set(r[0] for r in rows)):
    write("gcc_over_clang_%s.dat" % series, ["n", "clang", "gcc", "ratio"],
          [r[1:] for r in rows if r[0] == series])

# ---- decomposition of a NumPy-style call (scalar and RVV@256 side by side), clang, double c2c ----
rows = []
for n in (1024, 4096, 65536, 1048576):
    k = final.get(("kernel-rvv", "clang", "16", "x2c", "double", n, "256"))
    a16 = final.get(("rvv", "clang", "16", "c2c", "double", n, "256"))
    a0 = final.get(("rvv", "clang", "0", "c2c", "double", n, "256"))
    ks = final.get(("kernel-scalar-rv64gc", "clang", "16", "x2c", "double", n, "-"))
    s16 = final.get(("scalar-rv64gc", "clang", "16", "c2c", "double", n, "-"))
    s0 = final.get(("scalar-rv64gc", "clang", "0", "c2c", "double", n, "-"))
    if None in (k, a16, a0, ks, s16, s0):
        continue
    a16 = max(a16, k)    # rounding noise in the differencing
    s16 = max(s16, ks)
    nm = {1024: "1024", 4096: "4096", 65536: "65,536", 1048576: "$2^{20}$"}[n]
    rows.append(["s%d" % n, "scalar", nm, 100.0 * ks / s0, 100.0 * (s16 - ks) / s0, 100.0 * (s0 - s16) / s0, s0])
    rows.append(["r%d" % n, "RVV", nm, 100.0 * k / a0, 100.0 * (a16 - k) / a0, 100.0 * (a0 - a16) / a0, a0])
write("overhead_bars.dat", ["key", "build", "nlabel", "kern", "copy", "plan", "total"], rows)

# ---- float-vs-double speed-up pairs -------------------------------------------------------------
rows = []
for (variant, cc, cache, kind, typ, n, vlen), v in final.items():
    if typ != "double" or variant not in ("rvv", "kernel-rvv"):
        continue
    sv = "kernel-scalar-rv64gc" if variant == "kernel-rvv" else "scalar-rv64gc"
    fd = final.get((variant, cc, cache, kind, "float", n, vlen))
    sd = final.get((sv, cc, cache, kind, "double", n, "-"))
    sf = final.get((sv, cc, cache, kind, "float", n, "-"))
    if fd and sd and sf:
        rows.append([vlen, cc, kind, cache, n, sd / v, sf / fd])
for v in VLENS:
    write("fvd_%d.dat" % v, ["vlen", "cc", "kind", "cache", "n", "sdouble", "sfloat"], [r for r in rows if r[0] == str(v)])
ratios = sorted(r[6] / r[5] for r in rows)
print("float-vs-double pairs: %d, ratio min %.2f median %.2f max %.2f" % (len(rows), ratios[0], ratios[len(ratios) // 2], ratios[-1]))

# ------------------------------------------------------------------------------------------
# 2. kernel table incl. 256 and 1000 (results/kernel_insns.txt)
# ------------------------------------------------------------------------------------------
kern = {}
with open(os.path.join(RES, "kernel_insns.txt")) as f:
    next(f)
    for line in f:
        p = line.split()
        kern[(p[0], int(p[1]))] = [int(x) for x in p[2:5]]
ns = sorted(set(k[1] for k in kern))
rows = []
for n in ns:
    s = kern[("c16_scalar_clang_rv64gc", n)][0]
    r = kern[("c16_rvv_clang", n)]
    g = kern[("c16_rvv_gcc", n)]
    sg = kern[("c16_scalar_gcc", n)][1]
    rows.append([n, s] + r + [s / x for x in r] + g + [sg])
KH = ["n", "scalar", "r128", "r256", "r512", "s128", "s256", "s512", "g128", "g256", "g512", "sgcc"]
write("kernel_clang.dat", KH, rows)
write("kernel_clang_pow2.dat", KH, [r for r in rows if r[0] != 1000])   # lines connect powers of two
write("kernel_clang_1000.dat", KH, [r for r in rows if r[0] == 1000])   # mixed radix: separate marker

# VLEN scaling, normalised to VLEN 128
rows = []
for v_i, v in enumerate(VLENS):
    row = [v]
    for n in (1024, 4096, 65536, 1048576):
        r = kern[("c16_rvv_clang", n)]
        row.append(r[v_i] / r[0])
    row.append(128.0 / v)
    rows.append(row)
write("vlen_scaling.dat", ["vlen", "n1k", "n4k", "n64k", "n1m", "ideal"], rows)


# ------------------------------------------------------------------------------------------
# 3. pocketfft factorisation and the RVV mode selection (mirrors pocketfft_hdronly.h /
#    pocketfft_rvv.h / pocketfft_rvv_real.h exactly)
# ------------------------------------------------------------------------------------------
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


CLMUL = {2: 4, 3: 2, 4: 2, 5: 1, 8: 1}
RLMUL = {2: 4, 3: 2, 4: 2, 5: 1}


def cpasses(n):
    """complex passes in execution order: (ip, l1, ido)."""
    out, l1 = [], 1
    for ip in cfftp_factors(n):
        l2 = ip * l1
        out.append((ip, l1, n // l2))
        l1 = l2
    return out


def cmode(ip, ido, vlen, sew):
    if ip not in CLMUL:
        return "S"
    if ido == 1:
        return "W"
    vlmax = vlen // sew * CLMUL[ip]
    return "A" if ido - 1 >= (vlmax + 1) // 2 else "B"


def rpasses_fwd(n):
    """real forward passes in execution order (rfftp::exec, r2hc: last factor first)."""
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
    if ip not in RLMUL:
        return "S"
    if ido <= 2:
        return "E"
    nvec = (ido - 1) // 2
    vlmax = vlen // sew * RLMUL[ip]
    return "M" if (nvec >= (vlmax + 1) // 2 or nvec >= l1) else "K"


MODECOL = {"W": "series1!30", "A": "series3!35", "B": "series2!35", "S": "inkmuted!25",
           "M": "series3!35", "K": "series2!35", "E": "inkmuted!18"}
MODETXT = {"W": r"$\mathrm{W}$", "A": r"$\mathrm{A}$", "B": r"$\mathrm{B}$", "S": r"scalar",
           "M": r"$\mathrm{M}$", "K": r"$\mathrm{K}$", "E": r"$\mathrm{E}$"}


def passmap_tex(title, passes, modefun, lmul):
    t = [r"\begin{tabular}{@{}r r r r r ccc ccc@{}}",
         r"\multicolumn{11}{@{}l}{\textbf{%s}}\\[1pt]" % title,
         r"\toprule",
         r" & & & & & \multicolumn{3}{c}{double @ VLEN} & \multicolumn{3}{c}{float @ VLEN}\\",
         r"\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"\# & $ip$ & $l_1$ & ido & LMUL & 128 & 256 & 512 & 128 & 256 & 512\\",
         r"\midrule"]
    for i, (ip, l1, ido) in enumerate(passes):
        cells = []
        for sew in (64, 32):
            for v in VLENS:
                m = modefun(ip, l1, ido, v, sew)
                cells.append(r"\cellcolor{%s}%s" % (MODECOL[m], MODETXT[m]))
        t.append(r"%d & %d & %d & %d & %s & %s\\" % (i + 1, ip, l1, ido, lmul.get(ip, "--"), " & ".join(cells)))
    t.append(r"\bottomrule")
    t.append(r"\end{tabular}")
    return "\n".join(t)


blocks = []
for n in (1000, 4096, 65536, 1048576):
    nm = {1048576: r"2^{20}"}.get(n, "{:,}".format(n).replace(",", r"{,}"))
    blocks.append(passmap_tex(r"complex, $n=%s$" % nm, cpasses(n),
                              lambda ip, l1, ido, v, sew: cmode(ip, ido, v, sew), CLMUL))
with open(os.path.join(OUT, "passmap_complex.tex"), "w") as f:
    f.write("\n\\hfill\n".join(blocks[:2]) + "\n\n\\medskip\n\n" + "\n\\hfill\n".join(blocks[2:]) + "\n")
rblocks = []
for n in (1000, 4096, 65536):
    nm = "{:,}".format(n).replace(",", r"{,}")
    rblocks.append(passmap_tex(r"real forward (\texttt{radf}), $n=%s$" % nm, rpasses_fwd(n), rmode, RLMUL))
with open(os.path.join(OUT, "passmap_real.tex"), "w") as f:
    f.write(rblocks[0] + "\n\\hfill\n" + rblocks[1] + "\n\n\\medskip\n\n" + rblocks[2] + "\n")

# ---- share of complex butterflies by memory-access pattern (from the loop structure) -------------
rows = []
for n in (256, 1000, 1024, 4096, 65536, 1048576):
    for v in VLENS:
        unit = strided = wpass = 0
        for ip, l1, ido in cpasses(n):
            if ip not in CLMUL:
                continue
            m = cmode(ip, ido, v, 64)
            if m == "W":
                wpass += l1
            else:
                strided += l1                      # i = 0 column
                if m == "A":
                    unit += l1 * (ido - 1)
                else:
                    strided += l1 * (ido - 1)
        tot = unit + strided + wpass
        rows.append(["%d/%d" % (n, v), n, v, 100.0 * unit / tot, 100.0 * strided / tot, 100.0 * wpass / tot])
write("bfly_access.dat", ["label", "n", "vlen", "unit", "strided", "wpass"], rows)

# ---- instructions per element and pass ---------------------------------------------------------
rows = []
for n in ns:
    npass = len(cpasses(n))
    s = kern[("c16_scalar_clang_rv64gc", n)][0]
    r = kern[("c16_rvv_clang", n)]
    rows.append([n, npass, s / (n * npass)] + [x / (n * npass) for x in r])
PH = ["n", "npass", "scalar", "r128", "r256", "r512"]
write("per_elem_pass.dat", PH, rows)
write("per_elem_pass_pow2.dat", PH, [r for r in rows if r[0] != 1000])
write("per_elem_pass_1000.dat", PH, [r for r in rows if r[0] == 1000])

with open(os.path.join(OUT, "factors.tex"), "w") as f:
    for n in (256, 1000, 1024, 4096, 65536, 1048576):
        f.write("%% n=%d complex %s real %s\n" % (n, cfftp_factors(n), rfftp_factors(n)))


# ------------------------------------------------------------------------------------------
# 4. optimisation history
# ------------------------------------------------------------------------------------------
def read_kv_line(path):
    d = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"n=(\d+)\s+(.*)", line.strip())
            if not m:
                continue
            toks = m.group(2).split()
            d[int(m.group(1))] = {toks[i]: int(toks[i + 1]) for i in range(0, len(toks), 2)}
    return d


v1 = read_kv_line(os.path.join(RES, "api_nocache_insns.txt"))
v2 = read_kv_line(os.path.join(RES, "api_nocache_insns_v2.txt"))
v3 = {}
with open(os.path.join(RES, "api_nocache_insns_v3.txt")) as f:
    next(f)
    for line in f:
        p = line.split()
        v3[int(p[0])] = [int(x) for x in p[1:]]
rows = []
for n in (256, 1024, 4096, 65536):
    s = v3[n][0]
    rows.append([n, s, v1[n]["rvv"], v2[n]["rvv"], v3[n][2],
                 s / v1[n]["rvv"], s / v2[n]["rvv"], s / v3[n][2]])
write("trend_api.dat", ["n", "scalar", "passes", "twiddle", "copy", "x1", "x2", "x3"], rows)

rows = []
with open(os.path.join(RES, "c2c_insns.txt")) as f:
    next(f)
    for line in f:
        p = line.split()
        rows.append([p[0], int(p[1])] + [float(x) for x in p[6:9]])
write("first_double.dat", ["type", "n", "x128", "x256", "x512"], [r for r in rows if r[0] == "double"])
write("first_float.dat", ["type", "n", "x128", "x256", "x512"], [r for r in rows if r[0] == "float"])

lm = {}
with open(os.path.join(RES, "lmul_experiment.txt")) as f:
    next(f)
    for line in f:
        p = line.split()
        lm[(p[0], int(p[1]))] = [int(x) for x in p[2:5]]
rows = []
for cfg in ("all1", "all2", "p8m2_p5m2", "p4m4"):
    for n in (1000, 4096, 65536):
        d = lm[("default_4_2_2_1_1", n)]
        x = lm[(cfg, n)]
        rows.append([cfg, n] + [100.0 * (x[i] / d[i] - 1) for i in range(3)])
for n in (1000, 4096, 65536):
    write("lmul_n%d.dat" % n, ["cfg", "idx", "d128", "d256", "d512"],
          [[r[0], i] + r[2:] for i, r in enumerate([r for r in rows if r[1] == n])])

# split-store experiment (results/c2c_insns_v2.txt): % change of *_split vs segment-store builds
v2s = {}
with open(os.path.join(RES, "c2c_insns_v2.txt")) as f:
    next(f)
    for line in f:
        p = line.split()
        v2s[(p[0], p[1], int(p[2]))] = [int(x) for x in p[3:6]]
rows = []
for n in (4096, 65536):
    for cc, base, split in (("clang", "c16_rvv_clang", "c16_rvv_clang_split"), ("gcc", "c16_rvv_gcc_seg", "c16_rvv_gcc_split")):
        b, s_ = v2s[(base, "c2c", n)], v2s[(split, "c2c", n)]
        rows.append(["%s-c2c-%d" % (cc, n), cc, "c2c", n] + [100.0 * (s_[i] / b[i] - 1) for i in range(3)])
write("split_store.dat", ["label", "cc", "kind", "n", "d128", "d256", "d512"], rows)

# ------------------------------------------------------------------------------------------
# 5. cross-ISA
# ------------------------------------------------------------------------------------------
xisa = {}
with open(os.path.join(RES, "xisa_insns.txt")) as f:
    next(f)
    for line in f:
        p = line.split()
        xisa[(p[0], p[1])] = [int(x) for x in p[2:5]]
xapi = {}
with open(os.path.join(RES, "xisa_api_insns.txt")) as f:
    next(f)
    for line in f:
        p = line.split()
        xapi[(p[0], p[1])] = [int(x) for x in p[2:6]]
rows = []
for j, n in enumerate((1024, 4096, 65536)):
    r = kern[("c16_rvv_clang", n)]
    rows.append([n, xisa[("x86-64", "gcc13-v3")][j], xisa[("x86-64", "clang23-v3")][j],
                 xisa[("aarch64", "gcc13-armv8.2")][j], kern[("c16_scalar_clang_rv64gc", n)][0]] + r)
write("xisa_kernel.dat", ["n", "x86gcc", "x86clang", "a64", "rvs", "r128", "r256", "r512"], rows)
for kind in ("c2c", "r2c"):
    rows = []
    for j, n in enumerate((1024, 4096, 65536, 1048576)):
        s = final[("scalar-rv64gc", "clang", "0", kind, "double", n, "-")]
        r = [final[("rvv", "clang", "0", kind, "double", n, str(v))] for v in VLENS]
        rows.append([kind, n, xapi[("x86-64", kind)][j], xapi[("aarch64", kind)][j], s] + r)
    write("xisa_api_%s.dat" % kind, ["kind", "n", "x86", "a64", "rvs", "r128", "r256", "r512"], rows)

rows = []
with open(os.path.join(RES, "x86_native_fftw_vs_pocketfft.txt")) as f:
    next(f)
    for line in f:
        p = line.split()
        rows.append([p[0], int(p[1]), int(p[2]) / 1000.0, int(p[3]) / 1000.0, float(p[4])])
write("x86_fftw_c2c.dat", ["kind", "n", "pocket_us", "fftw_us", "ratio"], [r for r in rows if r[0] == "c2c"])
write("x86_fftw_r2c.dat", ["kind", "n", "pocket_us", "fftw_us", "ratio"], [r for r in rows if r[0] == "r2c"])


# ------------------------------------------------------------------------------------------
# 6. correctness (results/correctness_*.csv)
# ------------------------------------------------------------------------------------------
def load_corr(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


c = {v: load_corr("correctness_riscv64_clang23-rvv-vlen%d.csv" % v) for v in VLENS}
scal = load_corr("correctness_riscv64_clang23-scalar.csv")
x86 = load_corr("correctness_x86-64_gcc13.csv")
cols = ["max_abs_err", "ref_max_abs", "max_err_norm", "l2_rel", "vs_dump_norm", "status"]
ident = sum(1 for a, b, d in zip(c[128], c[256], c[512]) if all(a[k] == b[k] == d[k] for k in cols))
total = len(c[256])
npass = {v: sum(1 for r in c[v] if r["status"] == "PASS") for v in VLENS}
bitid = {t: sum(1 for r in c[256] if r["type"] == t and float(r["vs_dump_norm"]) == 0.0) for t in ("float", "double")}
worst = {}
for lab, rowsx in (("Rvv", c[256]), ("Scalar", scal), ("Xsix", x86)):
    for t in ("float", "double"):
        worst[(lab, t)] = max(float(r["max_err_norm"]) for r in rowsx if r["type"] == t)
worstdump = {t: max(float(r["vs_dump_norm"]) for r in c[256] if r["type"] == t) for t in ("float", "double")}

zc = {}
for t in ("float", "double"):
    for k in ("c2c", "r2c", "c2r"):
        rr = [r for r in c[256] if r["type"] == t and r["kind"] == k]
        e = [[int(r["n"]), float(r["max_err_norm"])] for r in rr if float(r["max_err_norm"]) > 0]
        d = [[int(r["n"]), float(r["vs_dump_norm"])] for r in rr if float(r["vs_dump_norm"]) > 0]
        write("cerr_%s_%s.dat" % (t, k), ["n", "err"], e)        # exact zeros cannot go on a log axis
        write("cdump_%s_%s.dat" % (t, k), ["n", "dump"], d)
        zc[(t, k)] = len(rr) - len(e)

with open(os.path.join(OUT, "corr_macros.tex"), "w") as f:
    f.write("\\newcommand{\\corrTotal}{%d}\n" % total)
    f.write("\\newcommand{\\corrIdentical}{%d}\n" % ident)
    f.write("\\newcommand{\\corrBitIdFloat}{%d}\\newcommand{\\corrBitIdDouble}{%d}\n" % (bitid["float"], bitid["double"]))
    for (lab, t), v in worst.items():
        f.write("\\newcommand{\\corrWorst%s%s}{%.2e}\n" % (lab, t.capitalize(), v))
    for t, v in worstdump.items():
        f.write("\\newcommand{\\corrWorstDump%s}{%.2e}\n" % (t.capitalize(), v))
    f.write("\\newcommand{\\corrErrZeroDouble}{%d}\\newcommand{\\corrErrZeroFloat}{%d}\n" %
            (sum(zc[("double", k)] for k in ("c2c", "r2c", "c2r")), sum(zc[("float", k)] for k in ("c2c", "r2c", "c2r"))))
print("correctness: %d cases, identical across VLEN: %d, pass %s, bit-identical f/d %s"
      % (total, ident, npass, bitid))

# RVV error vs scalar error, case by case (both against FFTW)
key = lambda r: (r["type"], r["kind"], r["dir"], r["n"], r["batch"], r["stride_in"], r["stride_out"], r["inplace"])
smap = {key(r): float(r["max_err_norm"]) for r in scal}
for t in ("float", "double"):
    out = []
    for r in c[256]:
        if r["type"] != t:
            continue
        a, b = float(r["max_err_norm"]), smap.get(key(r))
        if b and a:
            out.append([int(r["n"]), b, a])
    write("corr_vs_scalar_%s.dat" % t, ["n", "scalar", "rvv"], out)
    print("  %s: rvv>scalar %d, rvv<scalar %d, equal %d (of %d)" % (
        t, sum(1 for o in out if o[2] > o[1]), sum(1 for o in out if o[2] < o[1]), sum(1 for o in out if o[2] == o[1]), len(out)))
