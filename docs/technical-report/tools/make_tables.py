#!/usr/bin/env python3
"""LaTeX tables of the technical report: results/*.{csv,txt}, docs/data/*.txt -> tables/*.tex.

The factorisation and pass-map tables are derived from pocketfft's factorisation and the loop-shape rules of
pocketfft_rvv.h / pocketfft_rvv_real.h (tools/data.py mirrors them); every other number is read from a file.
"""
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
def t_kernel():
    k = D.kernel_txt()
    ns = sorted({n for (_, n) in k})
    rows = []
    for n in ns:
        s = k[("c16_scalar_clang_rv64gc", n)][0]
        r = k[("c16_rvv_clang", n)]
        rows.append([c(n), c(s)] + [c(v) for v in r] + [x(s / v) for v in r])
    write("t_kernel", tabular("rrrrrrrr", ["$n$", "scalar (rv64gc)", "RVV @128", "@256", "@512", "fewer @128", "@256",
                                           "@512"], rows))


def t_remeasure():
    k = D.kernel_txt()
    rm = D.remeasured("kernel_insns_remeasured.txt")
    rows = []
    for n in (1024, 4096, 65536, 1048576):
        o = k[("c16_rvv_clang", n)]
        r = rm[("c16_rvv_clang", "x2c", "double", n)]
        rows.append([c(n)] + [c(v) for v in o] + [c(v) for v in r])
    write("t_remeasure", tabular("rrrrrrr", ["$n$", "original @128", "@256", "@512", "re-measured @128", "@256", "@512"],
                                 rows))


def t_factors():
    ns = [256, 1000, 1024, 4096, 65536, 1048576, 2401, 4199, 4410, 44100]
    rows = []
    for n in ns:
        cf, rf = D.cfftp_factors(n), D.rfftp_factors(n)
        def short(f):
            s = ", ".join(str(v) for v in f)
            if len(f) > 7 and len(set(f)) == 1:
                s = f"{f[0]} (\\x{len(f)})"
            return s
        rows.append([("$2^{20}$" if n == 1048576 else c(n)), short(cf), short(rf)])
    write("t_factors", tabular("@{}rll@{}", ["$n$", "complex factors (\\code{cfftp})", "real factors (\\code{rfftp})"],
                               rows, midrules=(6,)))


MODECOL = {"W": "rvlightblue", "A": "rvgreenfill", "B": "rvyellow", "G": "rvvioletfill", "M": "rvgreenfill",
           "K": "rvyellow", "E": "rvgreyfill"}


def passmap(title, passes, modefun, lmul, glmul=4):
    t = [r"\begin{tabular}[t]{@{}rrrrr*{6}{c}@{}}",
         r"\multicolumn{11}{@{}l}{\textbf{" + title + r"}}\\[1pt]",
         r"\toprule",
         r" & & & & & \multicolumn{3}{c}{double @ \vlen} & \multicolumn{3}{c}{float @ \vlen}\\",
         r"\cmidrule(lr){6-8}\cmidrule(l){9-11}",
         r"\# & $ip$ & $l_1$ & ido & \lmul & 128 & 256 & 512 & 128 & 256 & 512\\",
         r"\midrule"]
    for i, (ip, l1, ido) in enumerate(passes):
        cells = []
        for sew in (64, 32):
            for v in D.VLENS:
                m = modefun(ip, l1, ido, v, sew)
                cells.append(r"\cellcolor{%s}%s" % (MODECOL[m], m))
        t.append(r"%d & %d & %d & %d & %s & %s\\" % (i + 1, ip, l1, ido, lmul.get(ip, glmul), " & ".join(cells)))
    t += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(t)


def t_passmaps():
    def nm(n):
        return r"2^{20}" if n == 1048576 else f"{n:,}".replace(",", "{,}")
    cm = lambda ip, l1, ido, v, sew: D.cmode(ip, ido, v, sew)
    blocks = [passmap(r"complex, $n=%s$" % nm(n), D.cpasses(n), cm, D.CLMUL) for n in (1000, 4096, 65536, 1048576)]
    write("t_passmap_complex", blocks[0] + "\n\\hfill\n" + blocks[1] + "\n\n\\medskip\n\n" + blocks[2] + "\n\\hfill\n"
          + blocks[3] + "\n")
    blocks = [passmap(r"complex, $n=%s=%s$" % (nm(n), f), D.cpasses(n), cm, D.CLMUL)
              for n, f in ((2401, "7^4"), (4199, r"13\cdot17\cdot19"), (3993, r"3\cdot11^3"), (44100, r"2^2 3^2 5^2 7^2"))]
    write("t_passmap_complex2", blocks[0] + "\n\\hfill\n" + blocks[1] + "\n\n\\medskip\n\n" + blocks[2] + "\n\\hfill\n"
          + blocks[3] + "\n")
    rb = [passmap(r"real forward (\code{radf}), $n=%s$" % nm(n), D.rpasses_fwd(n), D.rmode, D.RLMUL)
          for n in (1000, 4096, 65536, 4410)]
    write("t_passmap_real", rb[0] + "\n\\hfill\n" + rb[1] + "\n\n\\medskip\n\n" + rb[2] + "\n\\hfill\n" + rb[3] + "\n")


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


def t_lengths_api():
    rows = []
    for n in D.lengths_ns():
        r = [c(n), fac(n)]
        for k in ("c2c", "r2c", "c2r"):
            s, v = D.Lscalar("clang", k, n), D.L("clang", k, n, 256)
            r += [c(s), c(v), x(s / v)]
        rows.append(r)
    write("t_lengths_api", tabular("@{}rlrrrrrrrrr@{}", ["$n$", "factors", "scalar", "RVV", "fewer", "scalar", "RVV",
                                                         "fewer", "scalar", "RVV", "fewer"], rows,
                                   pre=r" & & \multicolumn{3}{c}{\code{c2c}} & \multicolumn{3}{c}{\code{r2c}} & "
                                       r"\multicolumn{3}{c}{\code{c2r}}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}"))


def t_before_after():
    rows = []
    for n in D.lengths_ns():
        r = [c(n), fac(n)]
        for cc in ("clang", "gcc"):
            for k in ("x2c", "r2c"):
                b, a = D.Lbefore(cc, k, n, 256), D.L(cc, k, n, 256)
                r += [c(b), c(a), x(b / a)]
        rows.append(r)
    write("t_before_after", tabular("@{}rl*{12}{r}@{}", ["$n$", "factors"] + ["before", "after", ""] * 4, rows,
                                    pre=r" & & \multicolumn{3}{c}{clang kernel} & \multicolumn{3}{c}{clang \code{r2c}} & "
                                        r"\multicolumn{3}{c}{GCC kernel} & \multicolumn{3}{c}{GCC \code{r2c}}\\"
                                        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(l){12-14}"))


def t_lengths_float():
    rows = []
    for n in D.lengths_ns("float"):
        s = D.Lscalar("clang", "x2c", n, "float")
        r = [D.L("clang", "x2c", n, v, "float") for v in D.VLENS]
        gs, g = D.Lscalar("gcc", "x2c", n, "float"), D.L("gcc", "x2c", n, 256, "float")
        rows.append([c(n), fac(n), c(s)] + [c(v) for v in r] + [x(s / v) for v in r] + [c(gs), c(g), x(gs / g)])
    write("t_lengths_float", tabular("@{}rlrrrrrrrrrr@{}", ["$n$", "factors", "scalar", "@128", "@256", "@512",
                                                            "fewer @128", "@256", "@512", "scalar", "@256", "fewer"],
                                     rows, pre=r" & & \multicolumn{7}{c}{clang 19.1} & \multicolumn{3}{c}{GCC 14.2}\\"
                                               r"\cmidrule(lr){3-9}\cmidrule(l){10-12}"))


def t_dispatch_cost():
    rows = []
    for cc, name in (("clang", "clang 19.1"), ("gcc", "GCC 14.2")):
        for k, kn in (("x2c", "kernel"), ("c2c", "\\code{c2c}"), ("r2c", "\\code{r2c}"), ("c2r", "\\code{c2r}")):
            d = [(100 * (D.L(cc, k, n, "no-V") / D.Lscalar(cc, k, n) - 1), n) for n in D.lengths_ns()]
            lo, hi = min(d), max(d)
            rows.append([name, kn, str(len(d)), f"{lo[0]:+.3f}\\,\\%", c(lo[1]), f"{hi[0]:+.3f}\\,\\%", c(hi[1])])
    write("t_dispatch_cost", tabular("@{}llrrrrr@{}", ["compiler", "measure", "lengths", "smallest", "at $n$",
                                                       "largest", "at $n$"], rows, midrules=(4,)))


def t_batch():
    rows = []
    for k in ("c2c", "r2c"):
        for r_, n in D.BATCH_SHAPES:
            row = [f"\\code{{{k}}}", f"{r_} \\x{{}} {n:,}"]
            for cc in ("clang", "gcc"):
                s = D.batch_get(f"{cc}-scalar", k, r_, n, "no-V")
                gv = D.batch_get(f"{cc}-whole-generic", k, r_, n, "vlen=256")
                pr = D.batch_get(f"{cc}-whole", k, r_, n, "vlen=256")
                row += [c(s), c(gv), c(pr), x(gv / pr)]
            rows.append(row)
    write("t_batch", tabular("@{}ll*{8}{r}@{}", ["kind", "rows \\x{} $n$", "scalar", "generic", "per-row", "gen./row",
                                                  "scalar", "generic", "per-row", "gen./row"], rows, midrules=(6,),
                             pre=r" & & \multicolumn{4}{c}{clang 19.1} & \multicolumn{4}{c}{GCC 14.2}\\"
                                 r"\cmidrule(lr){3-6}\cmidrule(l){7-10}"))


CN_LABEL = {"gcc-dispatch": "GCC, dispatch (rv64gc unit)", "clang-dispatch": "clang, dispatch (rv64gc unit)",
            "gcc-whole": "GCC, whole-program V", "clang-whole": "clang, whole-program V",
            "gcc-scalar": "GCC, RVV compiled out", "clang-guard": "clang, dispatch, guard pages",
            "gcc-guard": "GCC, dispatch, guard pages"}


def cpu_label(cpu):
    s = cpu.replace("vlen=", "\\vlen{} ").replace("no-V", "no V").replace("+POCKETFFT_DISABLE_RVV", ", switch set")
    return s.replace("+guard-end", ", block at end").replace("+guard-start", ", block at start")


def t_check_numpy():
    rows = defaultdict(list)
    order = []
    for r in D.check_numpy():
        key = (r["build"], r["cpu"])
        if key not in rows:
            order.append(key)
        rows[key].append(r)
    out = []
    tot = npass = 0
    wd = wf = 0.0
    for key in order:
        rr = rows[key]
        p = sum(1 for r in rr if r["result"] == "PASS")
        d = max(float(r["rel_to_scale"]) for r in rr if r["type"] == "double")
        f = max(float(r["rel_to_scale"]) for r in rr if r["type"] == "float")
        tot += len(rr); npass += p; wd = max(wd, d); wf = max(wf, f)
        out.append([CN_LABEL[key[0]], cpu_label(key[1]), c(len(rr)), c(p), f"{d:.1e}", f"{f:.1e}"])
    out.append(["\\textbf{all}", "", f"\\textbf{{{c(tot)}}}", f"\\textbf{{{c(npass)}}}", f"{wd:.1e}", f"{wf:.1e}"])
    write("t_check_numpy", tabular("@{}llrrrr@{}", ["build", "CPU", "cases", "pass", "worst, double", "float"], out,
                                   midrules=(len(out) - 1,)))


def t_numpy_tests():
    rows = []
    for r in D.load("numpy_distro_tests.csv"):
        rows.append([r["variant"], r["cpu"].replace("vlen", "VLEN ").replace("novec", "no V"),
                     r["outcome"].replace("crash-SIGILL", "SIGILL"), r["passed"], r["failed"], r["exit_status"],
                     c(int(r["vset_insns_executed"]))])
    write("t_numpy_tests", tabular("@{}llllrrr@{}", ["module", "emulated CPU", "outcome", "passed", "failed", "exit",
                                                     "\\code{vset*} executed"], rows))


def t_numpy_summary():
    rows = []
    groups = [("rvv", "novec"), ("rvv", "vlen128"), ("rvv", "vlen256"), ("rvv", "vlen512"), ("rvv-march-v", "vlen128"),
              ("rvv-march-v", "vlen256"), ("rvv-march-v", "vlen512"), ("stock-rebuild", "vlen256"), ("norvv", "vlen256")]
    for v, cpu in groups:
        rat = []
        for case, n in D.ND_CASES:
            r = D.nd_count(v, cpu, case, n)
            rat.append((float(r["distro_over_variant"]), case, n))   # the ratio column of the CSV
        lo, hi = min(rat), max(rat)
        below = sum(1 for q in rat if q[0] < 1.0)
        rows.append([v, cpu.replace("vlen", "VLEN ").replace("novec", "no V"), str(len(rat)),
                     f"{lo[0]:.2f}\\x{{}} ({lo[1]}, {lo[2]:,})", x(D.gmean(q[0] for q in rat)),
                     f"{hi[0]:.2f}\\x{{}} ({hi[1]}, {hi[2]:,})", str(below)])
    write("t_numpy_summary", tabular("@{}llrlrlr@{}", ["module", "CPU", "calls", "smallest ratio", "geo.\\ mean",
                                                       "largest ratio", "below 1.00\\x"], rows, midrules=(1, 4, 7)))


def t_numpy_builds():
    rows = []
    for r in D.load("numpy_distro_builds.csv"):
        rows.append([r["variant"], r["header"].replace("(as shipped by Ubuntu)", "(shipped)"),
                     ("\\code{" + r["march"].replace("_", "\\_") + "}") if r["march"] else "--",
                     (r["defines"] or "--").replace("_", "\\_"), c(int(r["vector_insns_static"])), c(int(r["module_bytes"]))])
    body = tabular("@{}l>{\\raggedright\\arraybackslash}Xllrr@{}", ["module", "pocketfft header", "\\code{-march}",
                                                                      "defines", "vector insns", "bytes"], rows)
    body = body.replace("\\begin{tabular}{", "\\begin{tabularx}{\\linewidth}{").replace("\\end{tabular}", "\\end{tabularx}")
    write("t_numpy_builds", body)


def t_lmul_generic():
    clang, gcc = D.lmul_generic()
    rows = []
    for (k, n, v), vals in sorted(clang.items(), key=lambda t: (t[0][0] != "x2c", t[0][0], -t[0][1], t[0][2])):
        g = gcc.get((k, n)) if v == 256 else None
        rows.append([{"x2c": "kernel"}.get(k, f"\\code{{{k}}}"), c(n), str(v)] + [c(q) for q in vals] +
                    [x(vals[1] / vals[2]), (f"{c(g[0])} / {c(g[1])}" if g else "")])
    write("t_lmul_generic", tabular("@{}lrrrrrrl@{}", ["measure", "$n$", "\\vlen", "LMUL 1", "LMUL 2", "LMUL 4",
                                                       "m2/m4", "GCC 14.2: m2 / m4"], rows, midrules=(9, 18)))


if __name__ == "__main__":
    for f in (t_kernel, t_remeasure, t_factors, t_passmaps, t_lengths_kernel, t_lengths_api, t_before_after,
              t_lengths_float, t_dispatch_cost, t_batch, t_check_numpy, t_numpy_tests, t_numpy_summary, t_numpy_builds,
              t_lmul_generic):
        f()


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


t_numbers()
