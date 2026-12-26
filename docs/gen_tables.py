#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Write the tables of the documents from results/, and check the numbers in their text.

A table stands between <!-- gen:NAME --> and <!-- /gen -->; TABLES says which function makes it.
A number in running text is a claim: CLAIMS calculates the words around it from results/, and the
document has to contain them. After new measurements the tables follow by themselves; the claims
that are wrong are listed and have to be corrected by hand. If a result file is missing or lacks
something that a document needs, nothing is written.
"""

import argparse
import csv
import functools
import math
import re
import statistics
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "plugins"))
import rvvcost  # noqa: E402

CORES = {"x60": "X60", "c920v2": "C920v2", "x100": "X100", "p870": "P870"}
TWO_CORES = ("x60", "c920v2")  # for the programs that are measured on two cores only
CHECKS = ("numpy", "rows", "fftw", "arrays")  # those that compare results
NUMBERS = ("double", "float")

# ---- results/: only this part knows the columns of the files ---------------------------------

# The programs in the column "code" of cycles.csv, gem5.csv and code_size.csv. WITH_V is upstream's
# header compiled by clang with V, KEPT_PLANS the engine with the plans of the last 16 lengths.
SCALAR, ENGINE, WITH_V, KEPT_PLANS = "scalar", "engine", "compiler", "engine, 16 plans"
GCC_ENGINE = "GCC, engine"


class Incomplete(Exception):
    """A result file is missing, is empty or lacks a row."""


@functools.cache
def rows(name: str) -> list[dict[str, str]]:
    """The rows of a file in results/."""
    path = REPO / "results" / f"{name}.csv"
    if not path.exists():
        raise Incomplete(f"results/{name}.csv does not exist")
    with path.open(newline="") as file:
        found = list(csv.DictReader(file))
    if not found:
        raise Incomplete(f"results/{name}.csv has no rows")
    return found


def row(name: str, **wanted: str) -> dict[str, str]:
    """The only row of a file with these properties."""
    found = [r for r in rows(name) if wanted.items() <= r.items()]
    if len(found) != 1:
        raise Incomplete(f"results/{name}.csv has {len(found)} rows with {wanted}")
    return found[0]


@functools.cache
def estimates() -> dict[tuple[str, str, str], dict[str, str]]:
    """The rows of cycles.csv by call, program and core.

    A call is named by its arguments for bench/calls.cpp: kind, type, shape and axes.
    """
    return {
        (" ".join(r[c] for c in ("call", "type", "shape", "axes")), r["code"], r["core"]): r
        for r in rows("cycles")
    }


def cycles(call: str, core: str, code: str = ENGINE, column: str = "cycles") -> float:
    """Estimated cycles of a call, or another column of cycles.csv."""
    if (call, code, core) not in estimates():
        raise Incomplete(f"results/cycles.csv lacks {call!r} for {code!r} on {core}")
    return float(estimates()[call, code, core][column])


def gain(
    call: str, core: str, old: str = SCALAR, new: str = ENGINE, column: str = "cycles"
) -> float:
    """How many times as fast the new program is by its cycles, or another column of the file."""
    return cycles(call, core, old, column) / cycles(call, core, new, column)


def scalar_share(call: str, core: str) -> float:
    """The part of the engine's cycles that rests on the assumed costs of scalar instructions."""
    parts = ("scalar_memory", "scalar_other")
    return sum(cycles(call, core, column=part) for part in parts) / cycles(call, core)


def all_calls() -> list[str]:
    return list(dict.fromkeys(call for call, _, _ in estimates()))


def groups() -> dict[str, list[str]]:
    """The calls of the three projects; those with a plan that exists belong to none of them."""
    numpy = [call for call in all_calls() if call.startswith("numpy")]
    one_line = [call for call in numpy if shape_of(call)[0] == 1]
    return {
        "`numpy.fft`, one line": one_line,
        "`numpy.fft`, arrays": [call for call in numpy if call not in one_line],
        "`torch.fft`": [call for call in all_calls() if call.startswith("torch")],
        "`scipy.fft`, `scipy.fftpack`": [
            call for call in all_calls() if call.startswith(("d", "fftpack"))
        ],
    }


def means(
    old: str = SCALAR,
    new: str = ENGINE,
    column: str = "cycles",
    cores: Iterable[str] = tuple(CORES),
) -> dict[tuple[str, str], float]:
    """The geometric mean of the gains for every group and core."""
    return {
        (group, core): geometric_mean(gain(call, core, old, new, column) for call in calls)
        for group, calls in groups().items()
        for core in cores
    }


def simulated(machine: str, call: str, code: str = ENGINE) -> tuple[float, float]:
    """gem5.csv: cycles and DRAM bytes per point. A call is a shape and an axis."""
    shape, axis = call.split()
    r = row("gem5", machine=machine, shape=shape, axis=axis, code=code)
    return float(r["cycles_per_point"]), float(r["dram_bytes_per_point"])


def simulated_gain(machine: str, call: str) -> float:
    return simulated(machine, call, SCALAR)[0] / simulated(machine, call)[0]


def wide_strips(prefetching: bool) -> list[float]:
    """gem5_matrix.csv: cycles of long lines with strips of 256 bytes over those with 512."""

    def simulated_cycles(machine: str, shape: str, strip: str) -> float:
        r = row("gem5_matrix", machine=machine, shape=shape, strip_bytes=strip)
        return float(r["cycles_per_point"])

    lines = {(r["machine"], r["shape"]) for r in rows("gem5_matrix")}
    return [
        simulated_cycles(*line, "256") / simulated_cycles(*line, "512")
        for line in lines
        if ("prefetching" in line[0]) == prefetching
    ]


def wide_groups(rows_of_the_array: Callable[[int], bool]) -> dict[str, list[float]]:
    """gem5_width.csv: cycles of columns in groups of 256 bytes over those with 512, by machine."""
    ratios: dict[str, list[float]] = {}
    for narrow in rows("gem5_width"):
        if narrow["group_bytes"] == "256" and rows_of_the_array(int(narrow["shape"].split(",")[0])):
            same = {key: narrow[key] for key in ("call", "machine", "shape", "axis")}
            wide = row("gem5_width", **same, group_bytes="512")
            ratio = float(narrow["cycles_per_point"]) / float(wide["cycles_per_point"])
            ratios.setdefault(narrow["machine"], []).append(ratio)
    return ratios


class Check(NamedTuple):
    """How many cases a check has, and its largest errors in double and in float."""

    cases: int
    double: float | None
    single: float | None


def check(name: str, code: str = ENGINE, **wanted: str) -> Check:
    """check_NAME.csv: all cases with these properties, and the errors of one program."""
    found = [r for r in rows(f"check_{name}") if wanted.items() <= r.items()]
    if not found:
        raise Incomplete(f"results/check_{name}.csv has no rows with {wanted}")
    double, single = (
        max((float(r[column]) for r in found if r["code"] == code and r[column]), default=None)
        for column in ("worst_double", "worst_float")
    )
    return Check(sum(int(r["cases"]) for r in found), double, single)


def everything_passes() -> bool:
    return all(r["failed"] == "0" for name in CHECKS for r in rows(f"check_{name}"))


def situations(column: str, *names: str) -> Iterator[set[str]]:
    """The different values of a column in these checks: builds, processors, special situations."""
    for name in names:
        yield {r[column] for r in rows(f"check_{name}")}


def rounding_errors(code: str, number: str) -> dict[str, float]:
    """check_rounding.csv: input -> largest error in units of epsilon."""
    errors: dict[str, float] = {}
    for r in rows("check_rounding"):
        if (r["code"], r["type"]) == (code, number):
            errors[r["input"]] = max(errors.get(r["input"], 0), float(r["worst_eps"]))
    return errors


def float_cosines(module: str, column: str = "mean_error_1e-7") -> dict[str, float]:
    """scipy_distro_float.csv: the mean or largest error of each cosine and sine transform."""
    errors = {}
    for transform in ("dct", "dst"):
        for number in "1234":
            r = row("scipy_distro_float", module=module, transform=transform, type=number, note="")
            errors[f"{transform} {number}"] = float(r[column])
    return errors


def strict_sine_test(module: str) -> tuple[str, str, str]:
    """SciPy's strictest test: the own error, FFTW's error, and the difference of the results."""
    r = row("scipy_distro_float", module=module, transform="dst", type="3", lengths="1")
    own, fftw, difference = re.findall(r"\d+\.\d+", r["note"])
    return own, fftw, difference


def project_tests(name: str, column: str, *modules: str) -> tuple[int, int]:
    """The tests of a project that pass, and all: the worst run on a processor with vectors."""
    runs: dict[str, list[int]] = {}
    for r in rows(name):
        if r[column] in modules and r["cpu"] != "novec":
            run = runs.setdefault(f"{r['cpu']} {r[column]}", [0, 0])
            run[0] += int(r["passed"])
            run[1] += int(r["passed"]) + int(r["failed"]) + int(r["errors"])
    if not runs:
        raise Incomplete(f"results/{name}.csv has no run with vectors for {modules}")
    passed, tests = min(runs.values())
    return passed, tests


def project_processors(name: str, column: str, module: str) -> set[str]:
    """The processors on which the tests of a project ran."""
    return {r["cpu"] for r in rows(name) if r[column] == module}


def skipped_tests(name: str) -> set[int]:
    """How many tests the runs of PyTorch's tests skip: one number if it is the same for all."""
    runs: dict[tuple[str, str], int] = {}
    for r in rows(name):
        run = r["kernels"], r["cpu"]
        runs[run] = runs.get(run, 0) + int(r["skipped"])
    return set(runs.values())


def torch_cycles(call: str, core: str, kernels: str) -> float:
    """torch_distro_cycles.csv: a call from Python with the "distro"'s kernels or the "engine"."""
    return float(row("torch_distro_cycles", call=call, core=core, kernels=kernels)["cycles"])


def executed(code: str, call: str) -> int:
    """Instructions of a call; code: architecture and column code, such as "x86-64, SSE2"."""
    architecture, _, name = code.partition(", ")
    kind, number, shape, axes = call.split()
    wanted = {"architecture": architecture, "code": name, "call": kind, "type": number}
    return int(row("architectures", **wanted, shape=shape, axes=axes)["instructions"])


def published_cost(core: str, instruction: str) -> float:
    """plugins/costs/: cycles for one full register of double."""
    lines = (REPO / "plugins/costs" / f"{core}.tsv").read_text().splitlines()
    header, *body = [line.split("\t") for line in lines if not line.startswith("#")]
    costs = next(r for r in body if r[0] == instruction)
    return float(costs[header.index("e64m1")].split("/")[0])


def constant(name: str) -> int:
    """A number of the engine, from tuning.h or constants.h."""
    text = "".join((REPO / f"pocketfft_rvv/{f}.h").read_text() for f in ("tuning", "constants"))
    found = re.search(rf"\b{name}(?:\(\) {{ return)? (size_t\(1\) << )?(\d+)", text)
    if not found:
        raise Incomplete(f"tuning.h and constants.h in pocketfft_rvv/ do not define {name}")
    return 1 << int(found[2]) if found[1] else int(found[2])


# ---- words -----------------------------------------------------------------------------------


def geometric_mean(values: Iterable[float]) -> float:
    logarithms = [math.log(v) for v in values]
    return math.exp(sum(logarithms) / len(logarithms))


def span(values: Iterable[float], form: str = ".1f") -> str:
    """The smallest and the largest value: "1.3 to 2.1"."""
    values = list(values)
    return f"{min(values):{form}} to {max(values):{form}}"


def percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def power(value: float | None) -> str:
    """1.1e-15, or nothing."""
    return "" if value is None else f"{value:.1e}".replace("e-0", "e-")


def table(header: Sequence[str], body: Iterable[Iterable[object]], text_columns: int = 1) -> str:
    align = [":---"] * text_columns + ["---:"] * (len(header) - text_columns)
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in [header, align, *body])


def shape_of(call: str) -> list[int]:
    return [int(n) for n in call.split()[2].split(",")]


def function_of(kind: str, axes: int) -> str:
    """The function of a project that makes a call of bench/calls.cpp."""
    several = axes > 1
    match kind.split("-"):
        case ["plan", transform]:
            return f"one {'complex' if transform == 'c2c' else 'real'} line, its plan exists"
        case ["numpy", function]:
            return f"`numpy.fft.{function}`"
        case ["torch", "istft"]:
            return "`torch.istft`"
        case ["torch", transform]:
            function = {"r2c": "rfft", "c2r": "irfft", "c2c": "fft"}[transform]
            return f"`torch.fft.{function}{'2' if several else ''}`"
        case ["fftpack"]:
            return "`scipy.fftpack.rfft`"
    return f"`scipy.fft.{kind[:3]}{'n' if several else ''}`, type {kind[3]}"


def describe(call: str) -> str:
    """Words for a call: `numpy.fft.fft`, 1,024 x 64, axis 0, for numpy-fft double 1024,64 0."""
    kind, number, _, axes = call.split()
    shape, axes = shape_of(call), axes.split(",")
    words = [function_of(kind, len(axes))]
    if len(shape) == 1 or shape[0] == 1:
        words.append(f"{shape[-1]:,} point{'s' if shape[-1] > 1 else ''}")
    else:
        words.append(" x ".join(f"{n:,}" for n in shape))
        if int(axes[-1]) != len(shape) - 1:
            words.append(f"ax{'e' if len(axes) > 1 else 'i'}s {' and '.join(axes)}")
    if number != ("float" if kind.startswith("torch") else "double"):
        words.append("`float32`" if number == "float" else "`float64`")
    return ", ".join(words)


# ---- tables: speed ---------------------------------------------------------------------------

TYPICAL_CALLS = [
    "numpy-fft double 1,1024 1",
    "numpy-fft double 1024,64 0",
    "numpy-rfft double 32,2048 1",
    "torch-r2c float 128,400 1",
    "torch-r2c float 4,32,64,64 2,3",
    "dct2 double 256,256 0,1",
]
NUMPY_CALLS = [
    "numpy-fft double 1,16 1",
    "numpy-fft double 1,256 1",
    "numpy-fft double 1,1024 1",
    "numpy-fft double 1,65536 1",
    "numpy-fft double 1,251 1",
    "numpy-fft double 1000,16 1",
    "numpy-fft double 64,1024 1",
    "numpy-fft double 1024,64 0",
    "numpy-rfft double 1,1024 1",
    "numpy-rfft double 1000,16 1",
    "numpy-rfft double 32,2048 1",
    "numpy-irfft double 32,2048 1",
]
TORCH_AND_SCIPY_CALLS = [
    "torch-r2c float 64,1024 1",
    "torch-r2c float 128,400 1",
    "torch-istft float 256,400 1",
    "torch-r2c float 4,32,64,64 2,3",
    "torch-r2c float 4,14,14,384 1,2",
    "torch-c2c float 256,256 0,1",
    "dct2 double 256,256 0,1",
    "dct4 double 64,256 1",
    "dct2 float 100,40 1",
    "dst1 double 127,127 0,1",
]
IN_ORDER, PREFETCHING = "in order", "in order, prefetching"
OUT_OF_ORDER, SLOW_MEMORY = "out of order, prefetching", "in order, prefetching, half the bandwidth"
ONE_LINE, LONG_LINE, LONGER_LINE, COLUMNS = "1,1024 1", "1,65536 1", "1,262144 1", "1024,256 0"
SIMULATED_CALLS = {
    IN_ORDER: (ONE_LINE, LONG_LINE, LONGER_LINE, COLUMNS),
    PREFETCHING: (LONG_LINE, LONGER_LINE, COLUMNS),
    OUT_OF_ORDER: (ONE_LINE, LONG_LINE, LONGER_LINE),
}


def gain_table(calls: list[str], form: str = ".1f") -> str:
    body = [[describe(c), *(f"{gain(c, core):{form}}" for core in CORES)] for c in calls]
    return table(["call", *CORES.values()], body)


def mean_gains() -> str:
    mean = means()
    body = [[group, *(f"{mean[group, core]:.1f}" for core in CORES)] for group in groups()]
    return table(["calls", *CORES.values()], body)


def slower_calls() -> list[str]:
    """The calls that need more cycles than scalar code on a core."""
    return [c for c in all_calls() if min(gain(c, core) for core in CORES) < 0.995]


def cores() -> str:
    """The processors of the estimates, as the cost model describes them."""
    body = []
    for key, (name, vlen, l1, l2, scalar) in rvvcost.CORES.items():
        order = "in order" if key == "x60" else "out of order"
        caches = ["{} KiB, {} ways".format(*cache.split(":")) for cache in (l1, l2)]
        body.append([name, order, f"{vlen} bits", *caches, scalar.replace(":", ", ")])
    scalar = "scalar integer, memory, floating point, branch: cycles"
    header = ["core", "execution", "vector register", "L1 data cache", "L2 cache", scalar]
    return table(header, body, 2)


def simulation() -> str:
    body = []
    for machine, calls in SIMULATED_CALLS.items():
        for call in calls:
            (old, old_bytes), (new, new_bytes) = (
                simulated(machine, call, code) for code in (SCALAR, ENGINE)
            )
            what = describe(f"numpy-fft double {call}").removeprefix("`numpy.fft.fft`, ")
            speed = [f"{old:.0f}", f"{new:.0f}", f"{old / new:.1f}"]
            body.append([machine, what, *speed, f"{old_bytes:.0f}", f"{new_bytes:.0f}"])
    header = ["machine", "`numpy.fft.fft`", "scalar: cycles", "engine: cycles", "ratio"]
    return table([*header, "scalar: DRAM bytes", "engine: DRAM bytes"], body, 2)


def architectures() -> str:
    """Thousands of instructions of the typical calls on three architectures."""
    codes = dict.fromkeys(f"{r['architecture']}, {r['code']}" for r in rows("architectures"))
    body = [[code, *(f"{executed(code, c) / 1000:,.0f}" for c in TYPICAL_CALLS)] for code in codes]
    return table(["code", *map(describe, TYPICAL_CALLS)], body)


def releases() -> str:
    """CHANGELOG.md: version 1.1 against this one."""
    keys = ("numpy, one line", "numpy, arrays", "torch", "scipy")
    body = []
    for group, key in zip(groups(), keys, strict=True):
        ratios = [row("previous_version", calls=key, core=core) for core in CORES]
        body.append([group, *(f"{float(r['cycles_1.1_over_2.0']):.1f}" for r in ratios)])
    return table(["calls", *CORES.values()], body)


# ---- tables: correctness ---------------------------------------------------------------------


def longest_line() -> int:
    return max(int(r["longest"]) for r in rows("check_fftw"))


def checks() -> str:
    """One line for each check, or for each program of one."""
    body = []
    for name, program, what, reference in (
        ("numpy", "", "one line, lengths for every butterfly", "NumPy"),
        ("rows", "", "many lines in one call", "NumPy"),
        ("fftw", "", f"lines up to {longest_line():,} points, rows", "FFTW 3.3.10"),
        ("arrays", "nd_check", "random shapes and layouts", "scalar code"),
        ("arrays", "long_check", "single long lines", "scalar code"),
        ("arrays", "uses_check", "unusual uses of the header", "usual calls"),
        ("arrays", "lifetime_check", "allocations that fail", "calls with enough memory"),
    ):
        found = check(name, program=program) if program else check(name)
        errors = power(found.double), power(found.single)
        body.append([f"`{name}`", what, reference, f"{found.cases:,}", *errors])
    header = ["check", "what it calculates", "compared with", "cases"]
    return table([*header, "error, `double`", "error, `float`"], body, 3)


def rounding() -> str:
    inputs = {
        "random": "random numbers",
        "similar": "similar numbers",
        "constant": "equal numbers",
        "impulse": "one number, the others zero",
    }
    columns = [rounding_errors(code, t) for t in NUMBERS for code in (ENGINE, SCALAR)]
    body = [[text, *(f"{c[key]:.1f}" for c in columns)] for key, text in inputs.items()]
    header = [f"`{t}`, {code}" for t in NUMBERS for code in ("engine", "scalar code")]
    return table(["input", *header], body)


# ---- claims ----------------------------------------------------------------------------------

Claim = str | tuple[str, bool]  # words that a document contains; with a condition for their truth

# Calls that were measured in Python with Ubuntu's PyTorch, and the same ones in bench/calls.cpp
STFT = "`torch.stft(x, 400, 160)`, 80,000 samples"
CALLS_IN_PYTHON = {
    "`torch.fft.rfft(x)`, 128 x 400, `float32`": "torch-r2c float 128,400 1",
    "`torch.fft.fft2(x)`, 256 x 256, `complex64`": "torch-c2c float 256,256 0,1",
    "`torch.fft.rfft2(x, dim=(1, 2))`, 4 x 14 x 14 x 384": "torch-r2c float 4,14,14,384 1,2",
    "`torch.fft.irfft2(x)`, 4 x 32 x 64 x 64": "torch-c2r float 4,32,64,64 2,3",
    "`torch.fft.fft(x)`, 1,024 points, `complex64`": None,
    STFT: None,
}


def readme() -> Iterator[Claim]:
    bits = {key: core[1] for key, core in rvvcost.CORES.items()}
    wide = "SpacemiT X60 and X100 have vector registers of 256 bits"
    yield wide, bits["x60"] == bits["x100"] == 256
    yield "XuanTie C920v2 and SiFive P870 of 128 bits", bits["c920v2"] == bits["p870"] == 128
    yield from short_lines()
    yield from growth()


def short_lines() -> Iterator[Claim]:
    short = [c for c in all_calls() if c.startswith("plan") and shape_of(c)[0] <= 15]
    most = 1 / min(gain(c, core) for c in short for core in CORES) - 1
    slower = [shape_of(c)[0] for c in slower_calls() if c.startswith("plan")]
    yield f"Lines of {min(slower)} to {max(slower)} points for which a plan exists"
    yield f"take up to {percent(most)} more cycles than with scalar code"


def growth() -> Iterator[Claim]:
    """How much larger a module becomes with the engine, and how much longer it compiles."""
    old, new = (
        int(row("numpy_distro_builds", variant=module)["module_bytes"])
        for module in ("distro", "rvv")
    )
    yield f"from {old / 1000:.0f} KB to {new / 1000:.0f} KB, {new / old:.1f} times"
    old, new = (
        float(row("code_size", compiler="GCC", level="-O2", code=code)["cpu_seconds"])
        for code in (SCALAR, ENGINE)
    )
    yield f"takes {new:.0f} s instead of {old:.0f} s"


def share_of_plan() -> str:
    """How much of a call of NumPy for a short line is its plan."""
    lines = [c for c in groups()["`numpy.fft`, one line"] if 1 < shape_of(c)[1] <= 64]
    shares = [1 - 1 / gain(c, core, ENGINE, KEPT_PLANS) for c in lines for core in TWO_CORES]
    return f"{percent(min(shares))} to {percent(max(shares))} of a call"


def design() -> Iterator[Claim]:
    files = {path.name for path in (REPO / "pocketfft_rvv").glob("*.h")}
    yield from sorted(f"`{name}`" for name in files)
    named = set(re.findall(r"`(\w+\.h)`", (REPO / "docs/design.md").read_text()))
    for name in sorted(named - files - {"pocketfft_hdronly.h", "pocketfft_rvv.h"}):
        yield f"`{name}`", False  # there is no such file any more
    loads = [published_cost(c, "vlseg2e64.v") / published_cost(c, "vle64.v") / 2 for c in CORES]
    yield f"costs up to {max(loads):.1f} times as much as two plain loads"
    yield "One core executes a segment load as fast as two plain loads", 0.9 < min(loads) < 1.1
    yield "another one takes three times as long", 2.8 < max(loads) < 3.5
    yield f"From {constant('long_line_bytes') >> 10} KiB on"
    yield f"A strip is {constant('POCKETFFT_RVV_STRIP_BYTES')} bytes wide"
    narrow, wide = constant("narrow_bytes"), constant("POCKETFFT_RVV_GROUP_BYTES")
    limit = constant("max_rows_of_narrow_group")
    yield f"fills {narrow} bytes of a row, and {wide} bytes if there are more than {limit} rows"
    exactly = wide_groups(lambda n: n == limit)
    in_order = [r for machine in exactly if "in order" in machine for r in exactly[machine]]
    out_of_order = [r for machine in exactly if "out of order" in machine for r in exactly[machine]]
    yield "with 512 bytes on one that works in order", max(out_of_order) < 1 < min(in_order)
    fewer = [r for ratios in wide_groups(lambda n: n < limit).values() for r in ratios]
    yield f"fewer rows are up to {percent(max(fewer) - 1)} faster with", min(fewer) > 1
    memory = constant("max_group_bytes_columns")
    yield f"Above {memory // wide:,} rows a group is narrower"
    yield f"its scratch memory is limited to {memory >> 20} MiB"
    yield f"a prime factor above {constant('max_lock_step_factor')} are done line by line"
    limits = constant("max_prime_complex"), constant("max_prime_real")
    yield "A prime length up to {} (real numbers: {})".format(*limits)
    yield f"with a prime factor above {constant('max_own_radix')}"
    yield f"partial sums of {constant('pairs_per_partial_sum')} pairs"


def performance() -> Iterator[Claim]:
    yield from performance_summary()
    yield from performance_model()
    yield from performance_numpy()
    yield from performance_torch()
    yield from performance_price()
    yield from performance_memory()
    yield from performance_architectures()


def performance_summary() -> Iterator[Claim]:
    mean = means()
    yield "on all four cores of this estimate", min(mean.values()) > 1
    yield f"over the {sum(map(len, groups().values()))} calls of the benchmark"
    longer = all(
        mean[group, wide] > mean[group, narrow]
        for group in groups()
        for wide, narrow in (("x60", "c920v2"), ("x100", "p870"))
    )
    rows_of_1024 = ("numpy-fft float 64,1024 1", "numpy-fft double 64,1024 1")
    more = all(gain(rows_of_1024[0], core) > gain(rows_of_1024[1], core) for core in CORES)
    yield "The gain grows with the number of elements in a vector register", longer and more
    yield from short_lines()


def performance_model() -> Iterator[Claim]:
    """Section 1: how far to trust the estimate."""
    benchmark = [call for calls in groups().values() for call in calls]
    shares = [statistics.median(scalar_share(c, core) for c in benchmark) for core in CORES]
    yield f"only {percent(min(shares))} to {percent(max(shares))} of the engine's"
    # The scalar code has no other instructions: its cycles shrink to 0.8 times.
    smaller = [
        1 - geometric_mean(0.8 / (1 - 0.2 * scalar_share(c, core)) for c in calls)
        for calls in groups().values()
        for core in CORES
    ]
    yield "If they take 20 % fewer cycles than assumed"
    yield f"the means above shrink by {percent(min(smaller))} to {percent(max(smaller))}"
    serial, overlapped = means(), means(column="cycles_overlapped")
    yield f"the means above would be {span(overlapped.values())} instead of {span(serial.values())}"
    parallel = "cycles_overlapped"
    changes = [gain(c, k, column=parallel) / gain(c, k) for c in benchmark for k in CORES]
    largest = max(*changes, *(1 / c for c in changes))
    yield f"the ratio of a single call changes by up to {largest:.1f} times"
    machines = [simulated_gain(machine, ONE_LINE) for machine in (IN_ORDER, OUT_OF_ORDER)]
    yield "a gain of {:.1f} on an in-order core and of {:.1f} on an out-of-order".format(*machines)
    estimated = [gain(f"numpy-fft double {ONE_LINE}", core) for core in TWO_CORES]
    yield "are {:.1f} and {:.1f}.".format(*estimated)
    overhead = [
        torch_cycles(call, core, "engine") / cycles(same, core) - 1
        for call, same in CALLS_IN_PYTHON.items()
        if same
        for core in CORES
    ]
    yield f"take {percent(min(overhead))} to {percent(max(overhead))} more cycles than the same"


def performance_numpy() -> Iterator[Claim]:
    """Section 2."""
    yield share_of_plan()

    def as_good(call: str, other: str) -> bool:
        return all(gain(call, core) >= gain(other, core) for core in CORES)

    columns = as_good("numpy-fft double 1024,64 0", "numpy-fft double 64,1024 1")
    yield "gain more than rows of the same length", columns
    prime, power = "numpy-fft double 1,251 1", "numpy-fft double 1,256 1"
    about = all(gain(prime, core) >= 0.98 * gain(power, core) for core in CORES)
    yield "such as 251 gain about as much as powers of two, or more", about
    single = [gain("numpy-fft float 64,1024 1", core) for core in CORES]
    yield f"gains more: {span(single)} for 64 x 1,024"


def performance_torch() -> Iterator[Claim]:
    """Section 3."""
    gains = {
        (call, core): torch_cycles(call, core, "distro") / torch_cycles(call, core, "engine")
        for call in CALLS_IN_PYTHON
        for core in CORES
    }
    yield "Six typical calls from Python", len(CALLS_IN_PYTHON) == 6
    yield f"are {span(gains.values())} times as fast with the extension"
    least = all(gains[STFT, core] <= gains[call, core] for call, core in gains)
    yield "`torch.stft` gains least", least
    frames = 80000 // 160 + 1  # of 400 samples
    transform = {core: frames / 128 * cycles("torch-r2c float 128,400 1", core) for core in CORES}
    around = all(2 * transform[core] < torch_cycles(STFT, core, "engine") for core in CORES)
    yield "most of the remaining time is PyTorch's own work", around


def performance_price() -> Iterator[Claim]:
    """Section 4: what is not faster, and the size of the code."""
    yield f"Of all {len(all_calls())} measured calls, {len(slower_calls())} need more cycles"
    short = [c for c in all_calls() if c.startswith("plan") and shape_of(c)[0] <= 15]
    more = max(cycles(c, core) - cycles(c, core, SCALAR) for c in short for core in CORES)
    yield f"at most {more:.0f} cycles more than the scalar code"
    faster = all(gain("numpy-fft double 1,8 1", core) > 1 for core in CORES)
    yield "lines of 8 points are faster on all four cores", faster
    with_vectors = means(WITH_V, ENGINE, cores=TWO_CORES).values()
    yield f"In the mean of each group, this code takes {span(with_vectors)} times as many cycles"
    ahead = 1 / gain("torch-r2c float 128,400 1", "c920v2", WITH_V, ENGINE) - 1
    yield f"`float` numbers on the C920v2, by {percent(ahead)}"
    yield from growth()
    old, new = (
        int(row("code_size", compiler="clang", level="-O2", code=code)["bytes"])
        for code in (SCALAR, ENGINE)
    )
    yield f"from {old / 1000:.0f} KB to {new / 1000:.0f} KB"


def performance_memory() -> Iterator[Claim]:
    """Section 5: long lines and columns, compilers."""
    slow_memory = [simulated_gain(SLOW_MEMORY, c) for c in (LONG_LINE, LONGER_LINE, COLUMNS)]
    yield f"With half the memory bandwidth the gains are {span(slow_memory)}"
    traffic = [
        simulated(machine, call)[1]
        for machine in (IN_ORDER, PREFETCHING, OUT_OF_ORDER)
        for call in (LONG_LINE, LONGER_LINE)
    ]
    yield f"The simulation counts {min(traffic):.0f} to {max(traffic):.0f} bytes"
    yield f"up to {max(wide_strips(prefetching=True)):.1f} times as fast as with 256 bytes"
    yield f"they take up to {percent(1 / min(wide_strips(prefetching=False)) - 1)} longer"
    compilers = means(GCC_ENGINE, ENGINE, cores=TWO_CORES).values()
    yield f"needs {span(compilers, '.2f')} times the cycles of clang's"


def performance_architectures() -> Iterator[Claim]:
    """Section 6: executed instructions."""

    def ratios(code: str, other: str) -> list[float]:
        return [executed(code, call) / executed(other, call) for call in TYPICAL_CALLS]

    def fewer(code: str, other: str) -> str:
        saved = [100 * (1 - ratio) for ratio in ratios(code, other)]
        return f"{min(saved):.0f} to {max(saved):.0f} %"

    short, middle, long = (f"riscv64, engine, {bits} bits" for bits in (128, 256, 512))
    yield f"With 128 bits the engine needs {fewer(short, 'AArch64, NEON')} fewer instructions"
    yield f"with NEON and {fewer(short, 'x86-64, SSE2')} fewer than with SSE2"
    yield f"it needs {fewer(middle, 'x86-64, AVX2')} fewer than upstream's code with AVX2"
    yield f"divides its instructions by {span(ratios(short, middle) + ratios(middle, long))}"
    one_line = [
        ratios(f"{architecture}, {vectors}", f"{architecture}, scalar")[0]
        for architecture, vectors in (("x86-64", "SSE2"), ("AArch64", "NEON"))
    ]
    same = all(abs(ratio - 1) < 0.005 for ratio in one_line)
    yield "SSE2 and NEON change nothing in the first column", same


def correctness() -> Iterator[Claim]:
    yield "All of them pass.", everything_passes()
    yield from correctness_situations()
    largest = check("fftw")
    yield f"the largest error is {power(largest.double)} of the largest number of the result"
    yield f"in `double`, and {power(largest.single)} in `float`"
    scalar = check("fftw", SCALAR)
    yield f"Upstream's scalar code reaches {power(scalar.double)} and {power(scalar.single)}"
    yield "lines of up to a million points", 10**6 < longest_line() < 1.1e6
    yield f"Lines of more than {longest_line():,} points"
    small = all(max(rounding_errors(ENGINE, number).values()) <= 4 for number in NUMBERS)
    yield "4 epsilon for inputs that are hard on sums", small
    yield from correctness_cosines()
    yield from correctness_projects()
    mistakes = rows("mistakes")
    harmless = sum(r["found by"].startswith("nothing") for r in mistakes)
    yield f"{len(mistakes)} versions of the engine were made"
    yield f"{harmless} of them behave like the right version"
    yield f"The checks find the other {len(mistakes) - harmless}"


def correctness_situations() -> Iterator[Claim]:
    """Section 3: compilers, processors and special situations."""
    large = ("numpy", "fftw", "arrays")
    both = {"gcc-dispatch", "gcc-whole", "clang-dispatch", "clang-whole"}
    every_build = all(both <= builds for builds in situations("build", *large))
    yield "GCC 14 and clang 19 compile the programs", every_build
    wanted = {"VLEN 128", "VLEN 256", "VLEN 512", "VLEN 1024", "no V"}
    every_cpu = all(wanted <= cpus for cpus in situations("cpu", *large))
    yield "with vector registers of 128 to 1,024 bits, and on processors without vectors", every_cpu
    yield "registers of 128, 256, 512 and 1,024 bits", every_cpu
    special = set().union(*situations("special", *large))
    yield "elements that they may overwrite with ones", "all-ones" in special
    yield "returns half of the remaining length", "half-vl" in special
    yield "`POCKETFFT_DISABLE_RVV` is set", "switched-off" in special
    yield "between two inaccessible pages", {"guard-before", "guard-after"} <= special
    draft = check("arrays", program="v071_check").cases > 0
    yield "a simulated processor with the draft V 0.7.1", draft


def correctness_cosines() -> Iterator[Claim]:
    """Sections 4 and 6: SciPy's transforms of float32, and its strictest test."""
    old, new = float_cosines("scalar code"), float_cosines("engine")
    ratios = [new[transform] / old[transform] for transform in new]
    lengths = int(row("scipy_distro_float", module="engine", transform="dct", type="1")["lengths"])
    yield f"Over {lengths:,} lengths, the mean error of the engine is between"
    yield f"{percent(1 - min(ratios))} smaller and {percent(max(ratios) - 1)} larger"
    accurate = new["dst 3"] < old["dst 3"]
    yield "Over all lengths, the engine is more accurate than the scalar code for this", accurate
    old, new = (float_cosines(c, "largest_error_1e-7") for c in ("scalar code", "engine"))
    growth = sorted(new, key=lambda transform: new[transform] / old[transform])
    yield "The other six types are between these two", (growth[0], growth[-1]) == ("dst 3", "dct 4")
    yield f"grows from {old['dct 4']:.1f}e-7 to {new['dct 4']:.1f}e-7 of the largest result"
    yield f"shrinks from {old['dst 3']:.1f}e-7 to {new['dst 3']:.1f}e-7"
    own, fftw, difference = strict_sine_test("engine")
    yield f"The engine differs by {float(difference):.1f}e-7"
    yield f"FFTW's own error is {fftw}e-7, the engine's is {own}e-7"
    yield "the scalar code errs like FFTW", float(strict_sine_test("scalar code")[2]) < 0.5


def correctness_projects() -> Iterator[Claim]:
    """Section 6: the tests of NumPy, SciPy and PyTorch."""
    numpy = "numpy_distro_tests", "variant", "rvv"
    scipy = "scipy_distro_tests", "module", "rvv"
    torch = "torch_distro_tests", "kernels", "engine"
    operators = "torch_distro_ops", "kernels", "threads"
    text = "{:,} of {:,} tests of "
    yield text.format(*project_tests(*numpy)) + "`numpy.fft`"
    yield text.format(*project_tests(*scipy)) + "`scipy.fft`"
    yield text.format(*project_tests(*torch, "threads")) + "`torch.fft`"
    yield text.format(*project_tests(*operators)) + "the operators"

    lengths = {"vlen128", "vlen256", "vlen512", "vlen1024"}
    all_lengths = all(lengths <= project_processors(*p) for p in (numpy, scipy, torch))
    yield "packages for riscv64, with registers of 128 to 1,024 bits", all_lengths
    yield "With registers of 256 bits, so do", project_processors(*operators) == {"vlen256"}
    skipped = skipped_tests("torch_distro_tests"), skipped_tests("torch_distro_ops")
    numbers = " and ".join(str(max(s)) for s in skipped)
    same = all(len(s) == 1 for s in skipped)
    yield f"PyTorch skips {numbers} more, with and without the extension", same
    failed = {name for r in rows("scipy_distro_tests") for name in r["failed_tests"].split()}
    for name in sorted(failed):
        yield name.split("::")[-1]


def integration() -> Iterator[Claim]:
    yield share_of_plan()

    def real_over_complex(shape_and_axis: str, core: str) -> float:
        real, complex_ = (f"numpy-{f} double {shape_and_axis}" for f in ("rfft", "fft"))
        return cycles(real, core) / cycles(complex_, core)

    long = [
        real_over_complex(shape, core)
        for shape in ("1,1024 1", "1,4096 1", "1000,16 1", "1024,64 0")
        for core in CORES
    ]
    yield f"`rfft` takes an estimated {span(long)} times the cycles of `fft`"
    short = min(real_over_complex(f"1,{n} 1", core) for n in (16, 64) for core in CORES)
    yield "For one line of 16 or 64 points it is not faster", short > 0.98


def guide() -> Iterator[Claim]:
    measured = {call.rsplit(" ", 1)[0] for call in all_calls()}
    first = ("numpy-fft double 1,1024", "numpy-fft double 1,65536", "plan-c2c double 262144")
    for call in (*first, "numpy-fft double 1024,64", "numpy-fft double 8,8"):
        yield f"`{call}`", call in measured
    for shape in ("1024,256", "16,16", "1000,8", "1,8", "4,8"):
        yield f"`{shape}`", f"numpy-fft double {shape}" in measured
    # Above 1, the time that the estimate leaves out makes the measured gain larger
    long_lines = ("numpy-fft double 1,65536 1", "plan-c2c double 262144 0")
    traffic = {
        core: [gain(call, core, column="dram_bytes") / gain(call, core) for call in long_lines]
        for core in CORES
    }
    on_x60 = traffic.pop("x60")
    same = "On the X60 this ratio is about the same as that of the cycles"
    yield same, min(on_x60) > 0.85 and max(on_x60) < 1.15
    more = "On the other cores the bytes differ more than the cycles"
    yield more, min(min(ratios) for ratios in traffic.values()) > 1.15
    columns = min(simulated_gain(machine, COLUMNS) for machine in (IN_ORDER, PREFETCHING))
    larger = "the ratio of `1024,256` is larger than the one estimated for the X60"
    yield larger, columns > gain("numpy-fft double 1024,256 0", "x60")
    largest = max(
        (gain(call, core), call.rsplit(" ", 1)[0]) for call in all_calls() for core in CORES
    )
    by_core = [max(all_calls(), key=lambda call, core=core: gain(call, core)) for core in CORES]
    three = sum(call.rsplit(" ", 1)[0] == largest[1] for call in by_core) == 3
    yield f"**`{largest[1]}`** has the largest gain in the estimates on three of the four", three
    narrow, wide = constant("narrow_bytes"), constant("POCKETFFT_RVV_GROUP_BYTES")
    limit = constant("max_rows_of_narrow_group")
    yield f"{wide} bytes for more than {limit} rows and {narrow} bytes for fewer"
    yield f"up to {max(wide_strips(prefetching=True)):.1f} times as fast as {narrow}"
    fewer = [r for ratios in wide_groups(lambda n: n < limit).values() for r in ratios]
    yield "512 bytes are at least as fast for fewer rows, too", min(fewer) >= 1
    exactly = wide_groups(lambda n: n == limit)
    both = exactly[PREFETCHING][0] > 1 > exactly[OUT_OF_ORDER][0]
    yield f"Only for exactly {limit} rows do the cores disagree", both
    tuning = (REPO / "pocketfft_rvv/tuning.h").read_text()
    for name in ("long_line_bytes", "max_real_length", "max_dct_length"):
        yield f"`{name}`", f" {name}()" in tuning


CLAIMS: dict[str, Callable[[], Iterator[Claim]]] = {
    "README.md": readme,
    "docs/correctness-report.md": correctness,
    "docs/design.md": design,
    "docs/hardware-run-guide.md": guide,
    "docs/integration.md": integration,
    "docs/performance-report.md": performance,
}

TABLES: dict[str, Callable[[], str]] = {
    "architectures": architectures,
    "checks": checks,
    "cores": cores,
    "mean-gains": mean_gains,
    "numpy-calls": lambda: gain_table(NUMPY_CALLS),
    "releases": releases,
    "rounding": rounding,
    "simulation": simulation,
    "slower-calls": lambda: gain_table(slower_calls(), ".2f"),
    "speed": lambda: gain_table(TYPICAL_CALLS),
    "torch-and-scipy-calls": lambda: gain_table(TORCH_AND_SCIPY_CALLS),
}

# ---- documents -------------------------------------------------------------------------------

BLOCK = re.compile(r"(<!-- gen:([\w-]+) -->\n).*?(<!-- /gen -->)", re.DOTALL)


def documents() -> list[Path]:
    return [*sorted(REPO.glob("*.md")), *sorted((REPO / "docs").glob("*.md"))]


def wrong_claims(document: str, claims: list[Claim]) -> Iterator[str]:
    words = " ".join((REPO / document).read_text().split())
    for claim in claims:
        sentence, holds = claim if isinstance(claim, tuple) else (claim, True)
        if sentence not in words:
            yield f"{document} should say: {sentence}"
        elif not holds:
            yield f"{document} says what results/ does not support: {sentence}"


def wrong_list_of_results() -> Iterator[str]:
    """Files that results/README.md names and that do not exist, and files that it does not name."""
    directory = REPO / "results"
    named = set(re.findall(r"\w+\.(?:csv|txt)\b", (directory / "README.md").read_text()))
    present = {path.name for path in directory.iterdir()} - {"README.md"}
    yield from (f"results/README.md names {name}, which does not exist" for name in named - present)
    yield from (f"results/README.md does not name {name}" for name in present - named)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="write nothing; status 1 if a document is out of date"
    )
    write = not parser.parse_args().check
    try:
        tables = {name: make() for name, make in TABLES.items()}
        claims = {document: list(make()) for document, make in CLAIMS.items()}
    except Incomplete as e:
        sys.exit(f"gen_tables.py: {e}")

    problems, used = [], set()
    for path in documents():
        document, old = str(path.relative_to(REPO)), path.read_text()
        names = {block[2] for block in BLOCK.finditer(old)}
        used |= names
        unknown = sorted(names - tables.keys())
        problems += [f"{document}: no function makes the table {name}" for name in unknown]
        new = BLOCK.sub(lambda b: f"{b[1]}{tables[b[2]]}\n{b[3]}" if b[2] in tables else b[0], old)
        if new != old and write:
            path.write_text(new)
            print(f"wrote {document}")
        elif new != old:
            problems.append(f"{document}: tables are out of date, run docs/gen_tables.py")
        problems += wrong_claims(document, claims.get(document, []))
    problems += [f"no document has the table {name}" for name in sorted(tables.keys() - used)]
    problems += sorted(wrong_list_of_results())
    print("\n".join(problems) or "all tables and numbers agree with results/")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
