#!/usr/bin/env python3
"""Data figures of the technical report: results/*.{csv,txt} and docs/data/*.txt -> figures/*.pdf.

    python3 tools/make_figures.py              # all figures
    python3 tools/make_figures.py lengths      # only figures whose name contains 'lengths'
    PREVIEW=/some/dir python3 tools/make_figures.py   # also PNG previews

Every plotted number is read from a raw result file through tools/data.py; the pass counts of fig_vlen (b) come from
pocketfft's factorisation (tools/data.py).
"""
import math
import os
import sys
from collections import defaultdict

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import data as D
from style import (AQUA, BLUE, GREEN, GREY_T, INK, INK2, MAGENTA, MUTED, ORANGE, RED, SCALAR_C, SCALAR_DARK,
                   VIOLET, VLEN_C, W_FULL, YELLOW, plt, times, xgrid, ygrid)

OUT = os.path.join(D.REPORT, "figures")
PREVIEW = os.environ.get("PREVIEW")
CRIT_C = "#d03b3b"
GCC_C = ORANGE
CLANG_C = BLUE


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    if PREVIEW:
        os.makedirs(PREVIEW, exist_ok=True)
        fig.savefig(os.path.join(PREVIEW, name + ".png"), bbox_inches="tight", pad_inches=0.03, dpi=110)
    plt.close(fig)
    print("wrote figures/" + name + ".pdf")


def logaxis(ax, which, lo, hi, ticks, fmt=None):
    fmt = fmt or (lambda v, _: f"{v:g}")
    getattr(ax, f"set_{which}scale")("log")
    getattr(ax, f"set_{which}lim")(lo, hi)
    a = ax.xaxis if which == "x" else ax.yaxis
    a.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(fmt))


def nlabel(n):
    return {1048576: "2²⁰"}.get(n, f"{n:,}")


def xfmt(v, _):
    return f"{v:g}×"


def lenlabel(n):
    f = D.lengths_factors()[n]
    f = f.replace("prime (Bluestein)", "prime").replace(" ", "·")
    for k, s in (("^2", "²"), ("^3", "³"), ("^4", "⁴"), ("^5", "⁵"), ("^6", "⁶"), ("^7", "⁷"), ("^8", "⁸"),
                 ("^10", "¹⁰"), ("^12", "¹²"), ("^16", "¹⁶")):
        f = f.replace(k, s) if k in ("^10", "^12", "^16") else f
    for k, s in (("^2", "²"), ("^3", "³"), ("^4", "⁴"), ("^5", "⁵"), ("^6", "⁶"), ("^7", "⁷"), ("^8", "⁸")):
        f = f.replace(k, s)
    return f"{n:,}  ({f})"


def vlen_handles(vlens=(128, 256, 512), scalar=None):
    h = [Patch(color=SCALAR_C, label=scalar)] if scalar else []
    return h + [Patch(color=VLEN_C[v], label=f"VLEN {v}") for v in vlens]


# =================================================================================== front page
def fig_dev_before_after():
    ns = D.lengths_ns()
    fig, ax = plt.subplots(figsize=(W_FULL, 3.55))
    rows = list(reversed(ns))
    for y, n in enumerate(rows):
        s = D.Lscalar("clang", "x2c", n)
        b = s / D.Lbefore("clang", "x2c", n, 256)
        a = s / D.L("clang", "x2c", n, 256)
        changed = a / b > 1.05
        ax.plot([b, a], [y, y], color=BLUE if changed else SCALAR_C, lw=1.4, zorder=2, solid_capstyle="butt")
        ax.scatter([b], [y], s=26, color=SCALAR_C, zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter([a], [y], s=30, color=BLUE, zorder=4, edgecolor="white", linewidth=0.8)
        ax.text(max(a, b) * 1.09, y, times(a), va="center", fontsize=6.3, color=INK2)
    ax.axvline(1, color=CRIT_C, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(1.03, len(rows) - 0.35, "scalar build", fontsize=6.3, color=CRIT_C, va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lenlabel(n) for n in rows], fontsize=6.5)
    logaxis(ax, "x", 0.7, 20, [1, 2, 3, 4, 5, 8, 10, 15], xfmt)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("fewer instructions than the scalar build (kernel, double, VLEN 256, clang 19.1; log scale)")
    xgrid(ax)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=SCALAR_C, label="earlier header (a583b75)"),
                       Line2D([], [], marker="o", ls="", color=BLUE, label="current header (dispatch build)")],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    save(fig, "fig_dev_before_after")


# =================================================================================== optimisation journey



AXIS_C = "#c3c2b7"





HM_ROWS = [("x2c", "16", "double", "kernel (plan cached)"),
           ("c2c", "0", "double", "c2c, no cache"), ("c2c", "0", "float", "c2c, no cache"),
           ("c2c", "16", "double", "c2c, plan reused"), ("c2c", "16", "float", "c2c, plan reused"),
           ("r2c", "0", "double", "r2c, no cache"), ("r2c", "0", "float", "r2c, no cache"),
           ("r2c", "16", "double", "r2c, plan reused"), ("r2c", "16", "float", "r2c, plan reused"),
           ("c2r", "0", "double", "c2r, no cache"), ("c2r", "0", "float", "c2r, no cache"),
           ("c2r", "16", "double", "c2r, plan reused"), ("c2r", "16", "float", "c2r, plan reused")]


def heat_values():
    out = []
    for kind, cache, typ, lab in HM_ROWS:
        line = []
        for cc in ("clang", "gcc"):
            for v in D.VLENS:
                rs = []
                for n in (1024, 4096, 65536, 1048576):
                    s, r = D.final_pair(kind, cache, typ, cc, n, v)
                    if s and r:
                        rs.append(s / r)
                line.append(D.gmean(rs))
        out.append(line)
    return out


def fig_heatmap():
    vals = heat_values()
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    ramp = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    norm = LogNorm(1, 32)
    fig, ax = plt.subplots(figsize=(W_FULL, 3.3))
    nr = len(vals)
    for i, line in enumerate(vals):
        for j, v in enumerate(line):
            x = j + (0.35 if j >= 3 else 0)
            ax.add_patch(plt.Rectangle((x + 0.03, nr - 1 - i + 0.05), 0.94, 0.9, color=cmap(norm(v)), lw=0))
            ax.text(x + 0.5, nr - 1 - i + 0.5, f"{v:.2f}×", ha="center", va="center", fontsize=6.5,
                    color="white" if norm(v) > 0.45 else INK)
    ax.set_xlim(-0.05, 6.4)
    ax.set_ylim(0, nr + 1.0)
    ax.set_yticks([nr - 1 - i + 0.5 for i in range(nr)])
    ax.set_yticklabels([f"{r[3]}, {r[2]}" for r in HM_ROWS], fontsize=6.6)
    ax.set_xticks([j + 0.5 + (0.35 if j >= 3 else 0) for j in range(6)])
    ax.set_xticklabels(["128", "256", "512"] * 2)
    ax.xaxis.tick_top()
    ax.text(1.5, nr + 0.75, "clang 23 (VLEN)", ha="center", fontsize=7, fontweight="semibold", color=INK)
    ax.text(4.85, nr + 0.75, "GCC 15.3 (VLEN)", ha="center", fontsize=7, fontweight="semibold", color=INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig_heatmap")



def fig_overhead():
    rows = []
    for n in (1024, 4096, 65536, 1048576):
        f = D.final()
        k = f[("kernel-rvv", "clang", "16", "x2c", "double", n, "256")]
        a16 = f[("rvv", "clang", "16", "c2c", "double", n, "256")]
        a0 = f[("rvv", "clang", "0", "c2c", "double", n, "256")]
        ks = f[("kernel-scalar-rv64gc", "clang", "16", "x2c", "double", n, "-")]
        s16 = f[("scalar-rv64gc", "clang", "16", "c2c", "double", n, "-")]
        s0 = f[("scalar-rv64gc", "clang", "0", "c2c", "double", n, "-")]
        a16, s16 = max(a16, k), max(s16, ks)
        rows.append((f"scalar, n = {nlabel(n)}", ks / s0, (s16 - ks) / s0, (s0 - s16) / s0, s0))
        rows.append((f"RVV @256, n = {nlabel(n)}", k / a0, (a16 - k) / a0, (a0 - a16) / a0, a0))
    fig, ax = plt.subplots(figsize=(W_FULL, 2.6))
    cols = [VLEN_C[512], VLEN_C[128], YELLOW]
    labs = ["passes (kernel)", "plan lookup + copies", "plan construction"]
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i - (0.35 if i % 2 == 0 else 0) + (0.35 if False else 0)
        y = len(rows) - 1 - i + (0.2 if i % 2 == 0 else -0.05) * 0
        left = 0
        for j in range(3):
            ax.barh(y, 100 * r[1 + j], left=left, height=0.72, color=cols[j], label=labs[j] if i == 0 else None,
                    edgecolor="white", linewidth=1.0)
            if r[1 + j] > 0.06:
                ax.text(left + 50 * r[1 + j], y, f"{100 * r[1 + j]:.0f} %", ha="center", va="center", fontsize=6,
                        color="white" if j == 0 else INK)
            left += 100 * r[1 + j]
        ax.text(101.5, y, f"{r[4]:,}", va="center", fontsize=6, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=6.4)
    ax.set_xlim(0, 113)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("share of the instructions of one pocketfft::c2c call without plan cache (%); right: total")
    xgrid(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    save(fig, "fig_overhead")


def fig_vlen():
    k = D.kernel_txt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 2.45), gridspec_kw={"wspace": 0.32})
    cols = {1024: BLUE, 4096: ORANGE, 65536: AQUA, 1048576: VIOLET}
    for n, c in cols.items():
        r = k[("c16_rvv_clang", n)]
        a.plot(D.VLENS, [x / r[0] for x in r], color=c, marker="o", ms=3.5, mec="white", label=f"n = {nlabel(n)}")
    a.plot(D.VLENS, [128 / v for v in D.VLENS], color=INK2, ls=(0, (3, 2)), lw=1, label="ideal halving")
    a.set_xscale("log", base=2)
    a.xaxis.set_major_locator(FixedLocator(D.VLENS)); a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlabel("VLEN"); a.set_ylabel("instructions relative to VLEN 128")
    a.set_title("(a) VLEN scaling, clang 23 kernel")
    a.set_ylim(0.2, 1.05)
    ygrid(a)
    a.legend(fontsize=6.1, loc="upper right")
    ns = sorted({n for (_, n) in k})
    for lab, getter, col in [("scalar", lambda n: k[("c16_scalar_clang_rv64gc", n)][0], SCALAR_C)] + \
            [(f"RVV, VLEN {v}", (lambda j: (lambda n: k[("c16_rvv_clang", n)][j]))(j), VLEN_C[v]) for j, v in enumerate(D.VLENS)]:
        pw = [n for n in ns if n != 1000]
        b.plot(pw, [getter(n) / (n * len(D.cpasses(n))) for n in pw], color=col, marker="o", ms=3.5, mec="white", label=lab)
        b.scatter([1000], [getter(1000) / (1000 * len(D.cpasses(1000)))], facecolor="white", edgecolor=col, s=16, zorder=4)
    b.set_xscale("log", base=2)
    b.xaxis.set_major_locator(FixedLocator([256, 1024, 4096, 65536, 1048576])); b.xaxis.set_minor_locator(NullLocator())
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: nlabel(int(v))))
    b.set_xlabel("n"); b.set_ylabel("instructions per element and pass")
    b.set_title("(b) Cost per element and pass")
    b.set_ylim(0, 27)
    ygrid(b)
    b.legend(fontsize=6.0, loc="upper center", ncol=2)
    save(fig, "fig_vlen")



def fig_xisa():
    xk, xa, k = D.xisa_kernel(), D.xisa_api(), D.kernel_txt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 2.6), gridspec_kw={"wspace": 0.3, "width_ratios": [1.35, 1]})
    bars = [("x86-64 AVX2, GCC 13", lambda j, n: xk[("x86-64", "gcc13-v3")][j], "#c9c7bf"),
            ("x86-64 AVX2, clang 23", lambda j, n: xk[("x86-64", "clang23-v3")][j], "#dedcd5"),
            ("aarch64 NEON, GCC 13", lambda j, n: xk[("aarch64", "gcc13-armv8.2")][j], SCALAR_DARK),
            ("riscv64 scalar, clang 23", lambda j, n: k[("c16_scalar_clang_rv64gc", n)][0], SCALAR_C)] + \
           [(f"riscv64 RVV, VLEN {v}", (lambda jj: (lambda j, n: k[("c16_rvv_clang", n)][jj]))(jj), VLEN_C[v])
            for jj, v in enumerate(D.VLENS)]
    ns = (1024, 4096, 65536)
    w = 0.115
    for i, n in enumerate(ns):
        for j, (lab, g, col) in enumerate(bars):
            a.bar(i + (j - 3) * w, g(i, n), width=w * 0.9, color=col, label=lab if i == 0 else None)
    a.set_yscale("log")
    a.set_xticks(range(3)); a.set_xticklabels([f"n = {n:,}" for n in ns])
    a.set_ylabel("kernel instructions per transform (log)")
    a.set_title("(a) Same header, each ISA")
    a.set_ylim(3e3, 4e8)
    ygrid(a)
    a.legend(fontsize=5.6, loc="upper left", ncol=2)
    nsa = (1024, 4096, 65536, 1048576)
    for kind, col in (("c2c", BLUE), ("r2c", ORANGE)):
        for v, ls in ((256, "-"), (128, (0, (3, 2)))):
            ys = [xa[("x86-64", kind)][j] / D.final_pair(kind, "0", "double", "clang", n, v)[1] for j, n in enumerate(nsa)]
            b.plot(nsa, ys, color=col, ls=ls, marker="o", ms=3.3, mec="white", label=f"{kind}, RVV @ {v}")
    b.axhline(1, color=INK2, lw=0.8, ls=(0, (1, 2)))
    b.set_xscale("log", base=2)
    b.xaxis.set_major_locator(FixedLocator(nsa)); b.xaxis.set_minor_locator(NullLocator())
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: nlabel(int(v))))
    b.set_ylabel("x86-64 AVX2 / riscv64 RVV instructions")
    b.set_title("(b) Public API, no plan cache")
    b.set_xlabel("n")
    b.set_ylim(0, 7.5)
    ygrid(b)
    b.legend(fontsize=6, loc="upper left")
    save(fig, "fig_xisa")






CN_CONFIGS = [("gcc-dispatch", "vlen=128", "GCC, dispatch, VLEN 128"), ("gcc-dispatch", "vlen=256", "GCC, dispatch, VLEN 256"),
              ("gcc-dispatch", "vlen=512", "GCC, dispatch, VLEN 512"), ("gcc-dispatch", "vlen=1024", "GCC, dispatch, VLEN 1024"),
              ("gcc-dispatch", "no-V", "GCC, dispatch, no V"),
              ("clang-dispatch", "vlen=128", "clang, dispatch, VLEN 128"), ("clang-dispatch", "vlen=256", "clang, dispatch, VLEN 256"),
              ("clang-dispatch", "vlen=512", "clang, dispatch, VLEN 512"), ("clang-dispatch", "vlen=1024", "clang, dispatch, VLEN 1024"),
              ("clang-dispatch", "no-V", "clang, dispatch, no V"),
              ("clang-dispatch", "vlen=256+POCKETFFT_DISABLE_RVV", "clang, dispatch, VLEN 256, switch set"),
              ("gcc-whole", "vlen=256", "GCC, whole-program V, VLEN 256"), ("clang-whole", "vlen=256", "clang, whole-program V, VLEN 256"),
              ("gcc-scalar", "no-V", "GCC, RVV compiled out, no V"),
              ("clang-guard", "vlen=128+guard-end", "clang, guard pages (end), VLEN 128"),
              ("clang-guard", "vlen=128+guard-start", "clang, guard pages (start), VLEN 128"),
              ("clang-guard", "vlen=512+guard-end", "clang, guard pages (end), VLEN 512"),
              ("clang-guard", "vlen=512+guard-start", "clang, guard pages (start), VLEN 512"),
              ("gcc-guard", "vlen=256+guard-end", "GCC, guard pages (end), VLEN 256"),
              ("gcc-guard", "vlen=256+guard-start", "GCC, guard pages (start), VLEN 256"),
              ("gcc-guard", "vlen=1024+guard-end", "GCC, guard pages (end), VLEN 1024"),
              ("gcc-guard", "vlen=1024+guard-start", "GCC, guard pages (start), VLEN 1024")]


def fig_check_numpy():
    rows = D.check_numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 3.6), gridspec_kw={"wspace": 0.05, "width_ratios": [1.15, 1]})
    # (a) worst error per length over all 22 configurations
    for typ, col in (("double", BLUE), ("float", ORANGE)):
        worst = defaultdict(float)
        for r in rows:
            if r["type"] == typ:
                worst[int(r["n"])] = max(worst[int(r["n"])], float(r["rel_to_scale"]))
        ns = sorted(worst)
        a.scatter(ns, [worst[n] for n in ns], s=10, color=col, edgecolor="white", linewidth=0.4, label=typ, zorder=3)
    a.axhline(1e-5, color=CRIT_C, lw=0.9, ls=(0, (3, 2)))
    a.text(6, 1.7e-5, "criterion 10⁻⁵", fontsize=6.2, color=CRIT_C)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_ylim(1e-17, 1e-3); a.set_xlim(4, 6e4)
    a.set_xlabel("n (86 lengths)"); a.set_ylabel("worst max |out − ref| / max |ref| vs numpy.fft")
    a.set_title("(a) Worst error over the 22 configurations")
    ygrid(a)
    a.legend(loc="center right", fontsize=6.3)
    # (b) worst error per configuration
    y = np.arange(len(CN_CONFIGS))[::-1]
    for (bld, cpu, lab), yy in zip(CN_CONFIGS, y):
        for typ, col in (("double", BLUE), ("float", ORANGE)):
            vs = [float(r["rel_to_scale"]) for r in rows if r["build"] == bld and r["cpu"] == cpu and r["type"] == typ]
            npass = sum(1 for r in rows if r["build"] == bld and r["cpu"] == cpu and r["result"] == "PASS")
            b.scatter([max(vs)], [yy], s=14, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        b.text(3e-13, yy, f"{npass}/688", va="center", ha="center", fontsize=5.4, color=INK2)
    b.axvline(1e-5, color=CRIT_C, lw=0.9, ls=(0, (3, 2)))
    b.set_xscale("log"); b.set_xlim(1e-17, 3e-3)
    b.set_yticks(y); b.set_yticklabels([c[2] for c in CN_CONFIGS], fontsize=5.6)
    b.yaxis.tick_right()
    b.set_xlabel("worst error per configuration")
    b.set_title("(b) Per configuration (passed / cases)")
    xgrid(b)
    save(fig, "fig_check_numpy")


def fig_margin():
    groups = []
    g = D.correctness("riscv64_clang23-rvv-vlen256")
    for typ in ("double", "float"):
        groups.append(("FFTW 3.3.11 (matrix G, clang 23)", typ, max(float(r["max_err_norm"]) for r in g if r["type"] == typ)))
    for typ in ("double", "float"):
        groups.append(("scalar build of the same header (G)", typ, max(float(r["vs_dump_norm"]) for r in g if r["type"] == typ)))
    cn = D.check_numpy()
    for typ in ("double", "float"):
        groups.append(("numpy.fft, second-round matrix I", typ, max(float(r["rel_to_scale"]) for r in cn if r["type"] == typ)))
    bt = D.batch()
    groups.append(("numpy.fft, batched check J", "double", max(float(r["max_rel_err_vs_numpy"]) for r in bt)))
    acc = D.load("numpy_distro_accuracy.csv")
    for typ, dts in (("double", ("complex128", "float64")), ("float", ("complex64", "float32"))):
        groups.append(("distribution NumPy module (K)", typ,
                       max(float(r["max_rel_err"]) for r in acc if r["variant"] == "rvv" and r["dtype"] in dts)))
    names = []
    for gname, _, _ in groups:
        if gname not in names:
            names.append(gname)
    fig, ax = plt.subplots(figsize=(W_FULL, 2.1))
    hh = 0.36
    for i, nm in enumerate(names):
        y = len(names) - 1 - i
        for gname, typ, v in groups:
            if gname != nm:
                continue
            yy = y + (hh / 2 if typ == "double" else -hh / 2)
            ax.barh(yy, v, height=hh * 0.9, color=BLUE if typ == "double" else ORANGE, left=1e-18,
                    label=typ if (i == 0) else None)
            ax.text(v * 1.4, yy, f"{v:.1e}", va="center", fontsize=6, color=INK2)
    ax.axvline(1e-5, color=CRIT_C, lw=0.9, ls=(0, (3, 2)))
    ax.text(1.3e-5, len(names) - 0.55, "criterion 10⁻⁵", fontsize=6.2, color=CRIT_C)
    ax.set_xscale("log"); ax.set_xlim(1e-18, 1e-3)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(list(reversed(names)), fontsize=6.6)
    ax.set_xlabel("worst max |out − ref| / max |ref| (RVV builds; log scale)")
    xgrid(ax)
    ax.legend(loc="lower right", fontsize=6.3)
    save(fig, "fig_margin")


# =================================================================================== performance, second round
def fig_headline():
    ns = D.lengths_ns()
    rows = list(reversed(ns))
    fig, ax = plt.subplots(figsize=(W_FULL, 3.75))
    h = 0.26
    for y, n in enumerate(rows):
        s = D.Lscalar("clang", "x2c", n)
        for j, v in enumerate(D.VLENS):
            val = s / D.L("clang", "x2c", n, v)
            ax.barh(y + (1 - j) * h, val, height=h * 0.88, color=VLEN_C[v], left=0)
        ax.text(s / D.L("clang", "x2c", n, 512) + 0.3, y - h, times(s / D.L("clang", "x2c", n, 512)), va="center",
                fontsize=5.6, color=INK2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([lenlabel(n) for n in rows], fontsize=6.4)
    ax.set_xlim(0, 27.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("fewer instructions than the scalar build (kernel, double, clang 19.1)")
    xgrid(ax)
    ax.legend(handles=[Patch(color=VLEN_C[v], label=f"VLEN {v}") for v in D.VLENS],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    save(fig, "fig_headline")


def fig_lengths_api():
    ns = D.lengths_ns()
    rows = list(reversed(ns))
    fig, ax = plt.subplots(figsize=(W_FULL, 3.6))
    marks = [("x2c", "kernel", BLUE, "o"), ("c2c", "c2c, no cache", VIOLET, "s"), ("r2c", "r2c, no cache", ORANGE, "^"),
             ("c2r", "c2r, no cache", AQUA, "v")]
    for y, n in enumerate(rows):
        vs = [Lr for Lr in [D.Lscalar("clang", k, n) / D.L("clang", k, n, 256) for k, *_ in marks]]
        ax.plot([min(vs), max(vs)], [y, y], color=GREY_T, lw=3, zorder=1, solid_capstyle="round")
        for (k, lab, col, m), v in zip(marks, vs):
            ax.scatter([v], [y], marker=m, s=20, color=col, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([lenlabel(n) for n in rows], fontsize=6.4)
    logaxis(ax, "x", 1, 15, [1, 1.5, 2, 3, 4, 5, 7, 10, 14], xfmt)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("fewer instructions than scalar (clang 19.1, VLEN 256, double; log scale)")
    xgrid(ax)
    ax.legend(handles=[Line2D([], [], marker=m, ls="", color=c, label=l) for _, l, c, m in marks],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4)
    save(fig, "fig_lengths_api")



def fig_gcc_clang_lengths():
    ns = D.lengths_ns()
    fig, ax = plt.subplots(figsize=(W_FULL, 2.35))
    x = np.arange(len(ns))
    w = 0.38
    for j, (kind, lab, col) in enumerate((("x2c", "kernel", BLUE), ("r2c", "r2c, no cache", ORANGE))):
        vals = [D.L("gcc", kind, n, 256) / D.L("clang", kind, n, 256) for n in ns]
        ax.bar(x + (j - 0.5) * w, vals, width=w * 0.9, color=col, label=lab)
        if kind == "x2c":
            for xi, v, n in zip(x, vals, ns):
                if v > 1.6:
                    ax.text(xi - 0.5 * w, v + 0.04, f"{v:.1f}", ha="center", fontsize=5.6, color=INK2)
    ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xticks(x)
    ax.set_xticklabels([lenlabel(n) for n in ns], fontsize=5.8, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_ylabel("GCC 14.2 / clang 19.1 (VLEN 256)")
    ax.set_ylim(0, 2.9)
    ygrid(ax)
    ax.legend(loc="upper left", fontsize=6.3)
    save(fig, "fig_gcc_clang_lengths")


def fig_dispatch_cost():
    ns = D.lengths_ns()
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.3), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, cc, title in ((axs[0], "clang", "(a) clang 19.1"), (axs[1], "gcc", "(b) GCC 14.2")):
        for kind, lab, col, m in (("x2c", "kernel", BLUE, "o"), ("c2c", "c2c", VIOLET, "s"), ("r2c", "r2c", ORANGE, "^"),
                                  ("c2r", "c2r", AQUA, "v")):
            vals = [100 * (D.L(cc, kind, n, "no-V") / D.Lscalar(cc, kind, n) - 1) for n in ns]
            ax.plot(ns, vals, color=col, marker=m, ms=5.5, mec="white", mew=0.6, lw=0, label=lab)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([64, 256, 1024, 4096, 16384, 65536])); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.set_xlabel("n")
        ax.set_title(title)
        ygrid(ax)
    axs[0].set_ylabel("dispatch build vs RVV compiled out,\nboth on a CPU without V (%)")
    axs[0].set_ylim(-1, 5.2)
    axs[1].legend(loc="upper right", fontsize=6.2, ncol=2)
    save(fig, "fig_dispatch_cost")


def fig_batch():
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.9), sharey=True, gridspec_kw={"wspace": 0.05})
    cases = [(k, r, n) for k in ("c2c", "r2c") for r, n in D.BATCH_SHAPES]
    y = np.arange(len(cases))[::-1]
    h = 0.38
    for ax, cc, title in ((axs[0], "clang", "(a) clang 19.1"), (axs[1], "gcc", "(b) GCC 14.2")):
        for (k, r, n), yy in zip(cases, y):
            s = D.batch_get(f"{cc}-scalar", k, r, n, "no-V")
            gvec = s / D.batch_get(f"{cc}-whole-generic", k, r, n, "vlen=256")
            prow = s / D.batch_get(f"{cc}-whole", k, r, n, "vlen=256")
            ax.barh(yy + h / 2, gvec, height=h * 0.9, color=SCALAR_C, label="upstream generic vectors" if yy == y[0] else None)
            ax.barh(yy - h / 2, prow, height=h * 0.9, color=BLUE, label="lines one by one through the RVV kernels" if yy == y[0] else None)
            ax.text(prow + 0.12, yy - h / 2, f"{prow:.1f}", va="center", fontsize=5.4, color=INK2)
            ax.text(gvec + 0.12, yy + h / 2, f"{gvec:.1f}", va="center", fontsize=5.4, color=INK2)
        ax.axvline(1, color=CRIT_C, lw=0.8, ls=(0, (3, 2)))
        ax.set_xlim(0, 11.5)
        ax.set_title(title)
        ax.set_xlabel("fewer instructions than scalar (VLEN 256, double)")
        xgrid(ax)
    axs[0].set_yticks(y); axs[0].set_yticklabels([f"{k}, {r} × {n:,}" for k, r, n in cases], fontsize=6.3)
    axs[0].legend(loc="lower center", bbox_to_anchor=(1.0, 1.08), ncol=2, fontsize=6.3)
    save(fig, "fig_batch")



def fig_numpy_calls():
    rows = list(reversed(D.ND_CASES))
    fig, ax = plt.subplots(figsize=(W_FULL, 3.5))
    lab = {"fft": "fft, complex128", "rfft": "rfft, float64", "irfft": "irfft, complex128", "fft2d": "fft(axis=-1), (64, n)"}
    for y, (case, n) in enumerate(rows):
        vs = []
        for cpu, col, m in (("novec", SCALAR_DARK, "x"), ("vlen128", VLEN_C[128], "o"), ("vlen256", VLEN_C[256], "o"),
                            ("vlen512", VLEN_C[512], "o")):
            r = D.nd_count("rvv", cpu, case, n)
            v = float(r["distro_over_variant"])
            vs.append(v)
            ax.scatter([v], [y], marker=m, s=18 if m == "o" else 14, color=col,
                       edgecolor="white" if m == "o" else None, linewidth=0.5 if m == "o" else 0.9, zorder=3)
        ax.plot([min(vs), max(vs)], [y, y], color=GREY_T, lw=3, zorder=1)
    ax.axvline(1, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{lab[c]}, n = {n:,}" for c, n in rows], fontsize=6.3)
    logaxis(ax, "x", 0.85, 10, [1, 1.5, 2, 3, 4, 6, 8], xfmt)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("distribution module / rebuilt module, instructions per complete numpy.fft call (log scale)")
    xgrid(ax)
    ax.legend(handles=[Line2D([], [], marker="x", ls="", color=SCALAR_DARK, label="CPU without V (scalar fallback)")] +
              [Line2D([], [], marker="o", ls="", color=VLEN_C[v], label=f"VLEN {v}") for v in D.VLENS],
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=4)
    save(fig, "fig_numpy_calls")


ALL = [fig_headline, fig_dev_before_after, fig_vlen, fig_lengths_api, fig_overhead, fig_heatmap, fig_batch,
       fig_gcc_clang_lengths, fig_xisa, fig_dispatch_cost, fig_numpy_calls, fig_check_numpy, fig_margin]

if __name__ == "__main__":
    sel = sys.argv[1:]
    for f in ALL:
        if not sel or any(s in f.__name__ for s in sel):
            f()
