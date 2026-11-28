#!/usr/bin/env python3
"""Generated LaTeX of the technical report: results/*.{csv,txt} -> tables/t_lengths_kernel.tex (the kernel table of the
performance chapter) and tables/numbers.tex (macros for counts quoted in the text). Every number is read from a file."""
import os
from collections import defaultdict

import data as D

OUT = os.path.join(D.REPORT, "tables")


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".tex"), "w") as f:
        f.write(body)
    print("wrote tables/" + name + ".tex")


def tabular(spec, header, rows, midrules=(), pre=""):
    out = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"] + ([pre] if pre else []) + \
          [" & ".join(header) + r" \\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            out.append("\\midrule")
        out.append(" & ".join(r) + r" \\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def c(v):
    return f"{v:,}"


def x(v, d=2):
    return f"{v:.{d}f}\\x"


def fac(n):
    f = D.lengths_factors()[n]
    if f.startswith("prime"):
        return "prime"
    out = []
    for t in f.split():
        if "^" in t:
            b, e = t.split("^")
            out.append(f"{b}^{{{e}}}")
        else:
            out.append(t)
    return "$" + r"\,".join(out) + "$"


# ------------------------------------------------------------------------------------ first round







# ------------------------------------------------------------------------------------ second round
def t_lengths_kernel():
    rows = []
    for n in D.lengths_ns():
        s = D.Lscalar("clang", "x2c", n)
        r = [D.L("clang", "x2c", n, v) for v in D.VLENS]
        gs, g = D.Lscalar("gcc", "x2c", n), D.L("gcc", "x2c", n, 256)
        rows.append([c(n), fac(n), c(s)] + [c(v) for v in r] + [x(s / v) for v in r] + [c(gs), c(g), x(gs / g)])
    write("t_lengths_kernel", tabular("@{}rlrrrrrrrrrr@{}", ["$n$", "factors", "scalar", "@128", "@256", "@512",
                                                             "fewer @128", "@256", "@512", "scalar", "@256", "fewer"],
                                      rows, pre=r" & & \multicolumn{7}{c}{clang 19.1} & \multicolumn{3}{c}{GCC 14.2}\\"
                                                r"\cmidrule(lr){3-9}\cmidrule(l){10-12}"))















# ------------------------------------------------------------------------------------ numbers used in the text
def t_numbers():
    """tables/numbers.tex: macros for counts the text quotes (style.tex inputs the file if present)."""
    c = {v: D.correctness(f"riscv64_clang23-rvv-vlen{v}") for v in D.VLENS}
    scal = D.correctness("riscv64_clang23-scalar")
    x86 = D.correctness("x86-64_gcc13")
    cols = ["max_abs_err", "ref_max_abs", "max_err_norm", "l2_rel", "vs_dump_norm", "status"]
    ident = sum(1 for a, b, d in zip(c[128], c[256], c[512]) if all(a[k] == b[k] == d[k] for k in cols))
    m = {}
    m["corrTotal"] = str(len(c[256]))
    m["corrIdentical"] = str(ident)
    m["corrPass"] = str(sum(1 for r in c[256] if r["status"] == "PASS"))
    for t in ("double", "float"):
        T = t.capitalize()
        m[f"corrBitId{T}"] = str(sum(1 for r in c[256] if r["type"] == t and float(r["vs_dump_norm"]) == 0.0))
        m[f"corrCases{T}"] = str(sum(1 for r in c[256] if r["type"] == t))
        m[f"corrWorstRvv{T}"] = f"{max(float(r['max_err_norm']) for r in c[256] if r['type'] == t):.2e}"
        m[f"corrWorstScalar{T}"] = f"{max(float(r['max_err_norm']) for r in scal if r['type'] == t):.2e}"
        m[f"corrWorstXsix{T}"] = f"{max(float(r['max_err_norm']) for r in x86 if r['type'] == t):.2e}"
        m[f"corrWorstDump{T}"] = f"{max(float(r['vs_dump_norm']) for r in c[256] if r['type'] == t):.2e}"
        m[f"corrErrZero{T}"] = str(sum(1 for r in c[256] if r["type"] == t and float(r["max_err_norm"]) == 0.0))
        key = lambda r: (r["type"], r["kind"], r["dir"], r["n"], r["batch"], r["stride_in"], r["stride_out"], r["inplace"])
        smap = {key(r): float(r["max_err_norm"]) for r in scal}
        pairs = [(smap.get(key(r)), float(r["max_err_norm"])) for r in c[256] if r["type"] == t]
        pairs = [(s, v) for s, v in pairs if s and v]
        m[f"corrPairs{T}"] = str(len(pairs))
        m[f"corrPairsEq{T}"] = str(sum(1 for s, v in pairs if s == v))
        m[f"corrPairsGt{T}"] = str(sum(1 for s, v in pairs if v > s))
        m[f"corrPairsLt{T}"] = str(sum(1 for s, v in pairs if v < s))
    # second round: bit-identity of the dispatch builds across VLEN (out_sha1)
    for cc in ("gcc", "clang"):
        by = defaultdict(set)
        for r in D.check_numpy():
            if r["build"] == f"{cc}-dispatch" and r["cpu"].startswith("vlen=") and "+" not in r["cpu"]:
                by[(r["kind"], r["type"], r["n"], r["fwd"])].add(r["out_sha1"])
        m[f"cnSame{cc.capitalize()}"] = str(sum(1 for v in by.values() if len(v) == 1))
        m[f"cnKeys{cc.capitalize()}"] = str(len(by))
    m["cnLengths"] = str(len({r["n"] for r in D.check_numpy()}))
    m["cnTotal"] = f"{len(D.check_numpy()):,}"
    m["cnConfigs"] = str(len({(r['build'], r['cpu']) for r in D.check_numpy()}))
    m["batchConfigs"] = str(len(D.batch()))
    m["batchPass"] = str(sum(1 for r in D.batch() if r["result"] == "PASS"))
    m["batchWorst"] = f"{max(float(r['max_rel_err_vs_numpy']) for r in D.batch()):.1e}"
    out = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n"
    write("numbers", out)


if __name__ == "__main__":
    t_lengths_kernel()
    t_numbers()
