#!/usr/bin/env python3
"""make_tables.py - regenerate the generated blocks of docs/numpy-distro.md from the CSV files in results/.

  python3 scripts/numpy_distro/make_tables.py            rewrite docs/numpy-distro.md in place
  python3 scripts/numpy_distro/make_tables.py --print    print the blocks instead

Blocks are delimited by  <!-- BEGIN GENERATED name -->  and  <!-- END GENERATED name -->.
Every figure printed here is read from results/numpy_distro_{packages,builds,tests,counts,accuracy}.csv;
nothing is computed except the quotients and extrema stated in the column headers.
"""

import csv
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results")
DOC = os.path.join(ROOT, "docs", "numpy-distro.md")


def rows(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: scripts/numpy_distro/run_all.sh writes it")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def table(header, body, align=None):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    out = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(":---" if a == "l" else "---:" for a in align) + "|",
    ]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(out)


def fmt_int(s):
    return "{:,}".format(int(s)) if s not in ("", None) else "n/a"


def block_packages():
    r = rows("numpy_distro_packages.csv")
    body = [(x["package"], x["version"], "`%s`" % x["sha256"], x["file"]) for x in r]
    return table(["package", "version", "SHA256", "file"], body, ["l", "l", "l", "l"])


def block_builds():
    r = rows("numpy_distro_builds.csv")
    body = [
        (
            x["variant"],
            x["header"],
            ("`%s`" % x["march"]) if x["march"] else "-",
            x["defines"] or "-",
            x["vector_insns_static"],
            x["module_bytes"],
            "`%s`" % x["module_sha256"][:16],
        )
        for x in r
    ]
    return table(
        [
            "variant",
            "pocketfft header",
            "-march",
            "defines",
            "vector instructions in the file (static)",
            "size (bytes)",
            "module SHA256 (first 16 hex digits)",
        ],
        body,
        ["l", "l", "l", "l", "r", "r", "l"],
    )


def block_tests():
    r = rows("numpy_distro_tests.csv")
    body = []
    for x in r:
        body.append(
            (
                x["variant"],
                x["cpu"],
                x["outcome"],
                x["passed"],
                x["failed"],
                x["errors"],
                x["skipped"],
                x["exit_status"],
                fmt_int(x["vset_insns_executed"]),
                "`%s`" % x["module_sha256"][:16],
                "`%s`" % x["log"],
            )
        )
    return table(
        [
            "module",
            "emulated CPU",
            "outcome",
            "passed",
            "failed",
            "errors",
            "skipped",
            "exit status",
            "vset* instructions executed",
            "imported module SHA256 (first 16)",
            "log",
        ],
        body,
        ["l", "l", "l", "r", "r", "r", "r", "r", "r", "l", "l"],
    )


CASE_ORDER = ["fft", "rfft", "irfft", "fft2d"]
CASE_LABEL = {
    "fft": "`fft` c128",
    "rfft": "`rfft` f64",
    "irfft": "`irfft` c128",
    "fft2d": "`fft(axis=-1)` (64, n) c128",
}


def count_index():
    idx = {}
    for x in rows("numpy_distro_counts.csv"):
        idx[(x["variant"], x["cpu"], x["case"], int(x["n"]))] = x
    return idx


def keys_in_order(idx):
    seen = []
    for v, c, k, n in idx:
        if (k, n) not in seen:
            seen.append((k, n))
    return sorted(seen, key=lambda kn: (CASE_ORDER.index(kn[0]), 0))  # stable: keeps CSV order of n


def cell(idx, variant, cpu, k, n, ratio=True):
    x = idx.get((variant, cpu, k, n))
    if not x or not x["insns_per_call"]:
        return "n/a"
    s = fmt_int(x["insns_per_call"])
    if ratio and x["distro_over_variant"]:
        s += " (%.2fx)" % float(x["distro_over_variant"])
    return s


def counts_by_vlen(variant):
    idx = count_index()
    cpus = ["vlen128", "vlen256", "vlen512"]
    body = []
    for k, n in keys_in_order(idx):
        body.append(
            [CASE_LABEL[k], n, cell(idx, "distro", "vlen256", k, n, False)]
            + [cell(idx, variant, c, k, n) for c in cpus]
        )
    return table(
        ["call", "n", "distro module"] + ["%s module, VLEN %s" % (variant, c[4:]) for c in cpus],
        body,
        ["l", "r", "r", "r", "r", "r"],
    )


def block_counts_main():
    return counts_by_vlen("rvv")


def block_counts_march_v():
    return counts_by_vlen("rvv-march-v")


def block_counts_controls():
    idx = count_index()
    body = []
    for k, n in keys_in_order(idx):
        body.append(
            [
                CASE_LABEL[k],
                n,
                cell(idx, "distro", "novec", k, n, False),
                cell(idx, "distro", "vlen256", k, n, False),
                cell(idx, "stock-rebuild", "vlen256", k, n),
                cell(idx, "norvv", "vlen256", k, n),
                cell(idx, "rvv", "novec", k, n),
            ]
        )
    return table(
        [
            "call",
            "n",
            "distro, no V",
            "distro, VLEN 256",
            "stock-rebuild, VLEN 256",
            "norvv, VLEN 256",
            "rvv, no V",
        ],
        body,
        ["l", "r", "r", "r", "r", "r", "r"],
    )


def block_counts_summary():
    r = [
        x
        for x in rows("numpy_distro_counts.csv")
        if x["distro_over_variant"] and x["variant"] != "distro"
    ]
    groups = {}
    for x in r:
        groups.setdefault((x["variant"], x["cpu"]), []).append(x)
    body = []
    for (v, c), xs in groups.items():
        q = [float(x["distro_over_variant"]) for x in xs]
        lo = min(xs, key=lambda x: float(x["distro_over_variant"]))
        hi = max(xs, key=lambda x: float(x["distro_over_variant"]))
        gm = 1.0
        for val in q:
            gm *= val
        gm **= 1.0 / len(q)
        body.append(
            (
                v,
                c,
                len(q),
                "%.2fx (%s, n = %s)" % (float(lo["distro_over_variant"]), lo["case"], lo["n"]),
                "%.2fx" % gm,
                "%.2fx (%s, n = %s)" % (float(hi["distro_over_variant"]), hi["case"], hi["n"]),
                sum(1 for x in xs if int(x["insns_per_call"]) > int(x["distro_insns_per_call"])),
            )
        )
    return table(
        [
            "module",
            "emulated CPU",
            "cases",
            "smallest ratio",
            "geometric mean",
            "largest ratio",
            "cases with more instructions",
        ],
        body,
        ["l", "l", "r", "l", "r", "l", "r"],
    )


def block_counts_noise():
    r = [x for x in rows("numpy_distro_counts.csv") if x["insns_per_call"]]
    if not r:
        return "no data"
    worst_abs = max(r, key=lambda x: abs(int(x["insns_1"]) - int(x["insns_1_repeat"])))
    worst_rel = max(r, key=lambda x: int(x["noise_per_call"]) / max(1, int(x["insns_per_call"])))
    exact = sum(1 for x in r if x["insns_1"] == x["insns_1_repeat"])
    lines = [
        "- rows in `results/numpy_distro_counts.csv`: %d; rows whose two REPS=1 runs gave the identical count: %d"
        % (len(r), exact),
        "- largest difference between the two REPS=1 runs of a row: %s instructions (%s, %s, %s, n = %s)"
        % (
            fmt_int(str(abs(int(worst_abs["insns_1"]) - int(worst_abs["insns_1_repeat"])))),
            worst_abs["variant"],
            worst_abs["cpu"],
            worst_abs["case"],
            worst_abs["n"],
        ),
        "- largest `noise_per_call / insns_per_call`: %.3f %% (%s, %s, %s, n = %s: %s of %s instructions per call)"
        % (
            100.0 * int(worst_rel["noise_per_call"]) / max(1, int(worst_rel["insns_per_call"])),
            worst_rel["variant"],
            worst_rel["cpu"],
            worst_rel["case"],
            worst_rel["n"],
            fmt_int(worst_rel["noise_per_call"]),
            fmt_int(worst_rel["insns_per_call"]),
        ),
    ]
    return "\n".join(lines)


def block_accuracy():
    r = rows("numpy_distro_accuracy.csv")
    groups = {}
    for x in r:
        g = groups.setdefault((x["variant"], x["cpu"]), {"d": [], "s": [], "fail": 0, "n": 0})
        single = x["dtype"] in ("complex64", "float32")
        g["s" if single else "d"].append(float(x["max_rel_err"]))
        g["fail"] += x["status"] != "ok"
        g["n"] += 1
    body = []
    for (v, c), g in groups.items():
        body.append(
            (
                v,
                c,
                g["n"],
                "%.2e" % max(g["d"]) if g["d"] else "n/a",
                "%.2e" % max(g["s"]) if g["s"] else "n/a",
                g["fail"],
            )
        )
    return table(
        [
            "module",
            "emulated CPU",
            "arrays compared",
            "max rel. error, double (limit 1e-12)",
            "max rel. error, single (limit 1e-5)",
            "arrays over the limit",
        ],
        body,
        ["l", "l", "r", "r", "r", "r"],
    )


BLOCKS = {
    "packages": block_packages,
    "builds": block_builds,
    "tests": block_tests,
    "counts-main": block_counts_main,
    "counts-march-v": block_counts_march_v,
    "counts-controls": block_counts_controls,
    "counts-summary": block_counts_summary,
    "counts-noise": block_counts_noise,
    "accuracy": block_accuracy,
}


def main():
    if "--print" in sys.argv:
        for name, fn in BLOCKS.items():
            print("### %s\n%s\n" % (name, fn()))
        return 0
    text = open(DOC, encoding="utf-8").read()
    for name, fn in BLOCKS.items():
        pat = re.compile(
            r"(<!-- BEGIN GENERATED %s -->\n).*?(<!-- END GENERATED %s -->)" % (name, name), re.S
        )
        if not pat.search(text):
            sys.stderr.write("marker for block %r not found in %s\n" % (name, DOC))
            return 1
        text = pat.sub(lambda m: m.group(1) + fn() + "\n" + m.group(2), text)
    open(DOC, "w", encoding="utf-8").write(text)
    print("updated", DOC)
    return 0


if __name__ == "__main__":
    sys.exit(main())
