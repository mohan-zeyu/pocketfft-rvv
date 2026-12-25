#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Write the tables of the documents from results/, and check the numbers in their text.

A table stands between <!-- gen:NAME --> and <!-- /gen -->; TABLES says which function makes it.
A number in running text is a claim: CLAIMS calculates the words around it from results/, and the
document has to contain them. After new measurements the tables follow by themselves; the claims
that are wrong are listed and have to be corrected by hand.
"""

import argparse
import csv
import math
import re
import sys
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins"))
import rvvcost  # noqa: E402

CORES = {"x60": "X60", "c920v2": "C920v2", "x100": "X100", "p870": "P870"}
TWO_CORES = ("x60", "c920v2")  # for the programs that are measured on two cores only
NUMBERS = ("double", "float")

# ---- results/: only this part knows the columns of the files ---------------------------------

# The programs in the column "code" of cycles.csv and gem5.csv. "with V": upstream's header, but
# clang may use vectors. "16 plans": plans are kept from call to call.
SCALAR, ENGINE, WITH_V, KEPT_PLANS = "scalar", "now", "compiler", "now, 16 plans"
GCC_SCALAR, GCC_ENGINE = "GCC, scalar", "GCC, now"


def rows(name: str) -> list[dict[str, str]]:
    """The rows of a file in results/."""
    with (ROOT / "results" / f"{name}.csv").open(newline="") as file:
        return list(csv.DictReader(file))


class Estimates:
    """cycles.csv. A call is named by its arguments for bench/calls.cpp: kind, type, shape, axes."""

    def __init__(self) -> None:
        self.rows = {}
        for r in rows("cycles"):
            call = " ".join(r[key] for key in ("call", "type", "shape", "axes"))
            self.rows[call, r["code"], r["core"]] = r
        self.calls = list(dict.fromkeys(call for call, _, _ in self.rows))

    def cycles(self, call: str, core: str, code: str = ENGINE, column: str = "cycles") -> float:
        return float(self.rows[call, code, core][column])

    def gain(
        self,
        call: str,
        core: str,
        old: str = SCALAR,
        new: str = ENGINE,
        column: str = "cycles",
    ) -> float:
        """How many times fewer cycles the new program needs."""
        return self.cycles(call, core, old, column) / self.cycles(call, core, new, column)

    def groups(self) -> dict[str, list[str]]:
        """The calls of the three projects, without the transforms whose plan exists already."""
        numpy = [call for call in self.calls if call.startswith("numpy")]
        one_line = [call for call in numpy if shape_of(call)[0] == 1]
        return {
            "`numpy.fft`, one line": one_line,
            "`numpy.fft`, arrays": [call for call in numpy if call not in one_line],
            "`torch.fft`": [call for call in self.calls if call.startswith("torch")],
            "`scipy.fft`, `scipy.fftpack`": [
                call for call in self.calls if call.startswith(("d", "fftpack"))
            ],
        }

    def means(
        self,
        old: str = SCALAR,
        new: str = ENGINE,
        column: str = "cycles",
        cores: Iterable[str] = tuple(CORES),
    ) -> list[float]:
        """The geometric mean of the gains for every group and core."""
        return [
            geometric_mean(self.gain(call, core, old, new, column) for call in calls)
            for calls in self.groups().values()
            for core in cores
        ]


def simulations() -> dict[tuple[str, str, str], tuple[float, float]]:
    """gem5.csv: (machine, "shape axis", program) -> cycles and DRAM bytes per point."""
    return {
        (r["machine"], f"{r['shape']} {r['axis']}", r["code"]): (
            float(r["cycles_per_point"]),
            float(r["dram_bytes_per_point"]),
        )
        for r in rows("gem5")
    }


def wide_strips(prefetching: bool) -> list[float]:
    """gem5_matrix.csv: cycles of a long line with strips of 256 bytes over those with 512."""
    cycles = {}
    for r in rows("gem5_matrix"):
        width = re.search(r"in reading order, strips of (\d+) bytes", r["code"])
        if width and ("prefetching" in r["machine"]) == prefetching:
            cycles[r["machine"], r["shape"], width[1]] = float(r["cycles_per_point"])
    return [cycles[m, s, "256"] / c for (m, s, width), c in cycles.items() if width == "512"]


def has_vectors(row: dict[str, str]) -> bool:
    """Whether a row of a check is about the engine; the others are about the scalar code."""
    return row["build"] != "gcc-scalar" and not re.search("no.V|DISABLE", row["cpu"])


Errors = tuple[int, float | None, float | None]  # cases, largest error in double and in float


def worst(cases: Iterable[int], judged: list[dict[str, str]], columns: Iterable[str]) -> Errors:
    double, single = (max((float(r[c]) for r in judged if r[c]), default=None) for c in columns)
    return sum(cases), double, single


def numpy_errors() -> Errors:
    no_errors = dict.fromkeys(NUMBERS, "")
    r = [no_errors | y | {y["type"]: y["rel_to_scale"]} for y in rows("check_numpy")]
    return worst([len(r)], [y for y in r if has_vectors(y)], NUMBERS)


def rows_errors() -> Errors:
    r = [y | {"float": ""} for y in rows("batch_insns")]
    judged = [y for y in r if "scalar" not in y["build"]]
    return worst([len(r)], judged, ("max_rel_err_vs_numpy", "float"))


def fftw_errors(engine: bool = True) -> Errors:
    r = rows("check_fftw")
    judged = [y for y in r if has_vectors(y) == engine]
    return worst([int(y["cases"]) for y in r], judged, ("worst_double", "worst_float"))


def array_errors(program: str) -> Errors:
    r = [y for y in rows("check_arrays") if y["program"] == program]
    judged = [y for y in r if has_vectors(y)]
    return worst([int(y["cases"]) for y in r], judged, ("worst_double", "worst_float"))


def rounding_errors(engine: bool, number: str) -> dict[str, float]:
    """accuracy.csv: input -> largest error in units of epsilon."""
    errors: dict[str, float] = {}
    for r in rows("accuracy"):
        if (r["build"] != "gcc-scalar") == engine and r["type"] == number:
            errors[r["input"]] = max(errors.get(r["input"], 0), float(r["worst_eps"]))
    return errors


def float_cosines(module: str) -> dict[str, dict[str, str]]:
    """scipy_distro_float.csv: transform and type -> its errors over many lengths."""
    r = [r for r in rows("scipy_distro_float") if r["module"] == module and r["lengths"] != "1"]
    return {f"{y['transform']} {y['type']}": y for y in r}


def project_tests(name: str, column: str, modules: tuple[str, ...]) -> tuple[int, int]:
    """The tests of a project that pass, and all: the worst run on a processor with vectors."""
    runs: dict[str, list[int]] = {}
    for r in rows(name):
        if r[column] in modules and r["cpu"] != "novec":
            run = runs.setdefault(f"{r['cpu']} {r[column]}", [0, 0])
            run[0] += int(r["passed"])
            run[1] += int(r["passed"]) + int(r["failed"]) + int(r["errors"])
    return min(map(tuple, runs.values()))


def torch_cycles() -> dict[tuple[str, str, str], float]:
    """torch_distro_cycles.csv: (call, core, "distro" or "engine") -> cycles of a call in Python."""
    return {
        (r["call"], r["core"], r["kernels"]): float(r["cycles"])
        for r in rows("torch_distro_cycles")
    }


def published_cost(core: str, instruction: str) -> float:
    """plugins/costs: cycles for one full register of double."""
    lines = (ROOT / "plugins/costs" / f"{core}.tsv").read_text().splitlines()
    header, *body = [line.split("\t") for line in lines if not line.startswith("#")]
    row = next(r for r in body if r[0] == instruction)
    return float(row[header.index("e64m1")].split("/")[0])


def constant(name: str) -> int:
    """A number of the engine, from tuning.h or constants.h."""
    text = "".join((ROOT / f"pocketfft_rvv/{f}.h").read_text() for f in ("tuning", "constants"))
    found = re.search(rf"\b{name}(?:\(\) {{ return)? (size_t\(1\) << )?(\d+)", text)
    return 1 << int(found[2]) if found[1] else int(found[2])


# ---- words ------------------------------------------------------------------------------------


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


def table(header: Iterable[str], body: Iterable[Iterable[object]], text_columns: int = 1) -> str:
    header = list(header)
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
    """ "numpy-fft double 1024,64 0" -> "`numpy.fft.fft`, 1,024 x 64, axis 0"."""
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


# ---- tables: speed ----------------------------------------------------------------------------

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
SIMULATED_CALLS = {
    "1,024 points": "1,1024 1",
    "65,536 points": "1,65536 1",
    "262,144 points": "1,262144 1",
    "1,024 x 256, axis 0": "1024,256 0",
}


def gains(calls: list[str], form: str = ".1f") -> str:
    e = Estimates()
    body = [[describe(c), *(f"{e.gain(c, core):{form}}" for core in CORES)] for c in calls]
    return table(["call", *CORES.values()], body)


def mean_gains() -> str:
    e = Estimates()
    means = iter(e.means())
    body = [[name, *(f"{next(means):.1f}" for _ in CORES)] for name in e.groups()]
    return table(["calls", *CORES.values()], body)


def slower_calls() -> str:
    """All calls that need more cycles than scalar code on a core."""
    e = Estimates()
    slower = [c for c in e.calls if min(e.gain(c, core) for core in CORES) < 0.995]
    return gains(slower, ".2f")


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
    s = simulations()
    body = []
    for machine in dict.fromkeys(m for m, _, _ in s if "bandwidth" not in m):
        for text, call in SIMULATED_CALLS.items():
            if (machine, call, ENGINE) in s:
                (old, old_bytes), (new, new_bytes) = (s[machine, call, p] for p in (SCALAR, ENGINE))
                speed = [f"{old:.0f}", f"{new:.0f}", f"{old / new:.1f}"]
                body.append([machine, text, *speed, f"{old_bytes:.0f}", f"{new_bytes:.0f}"])
    header = ["machine", "`numpy.fft.fft`", "scalar: cycles", "engine: cycles", "ratio"]
    return table([*header, "scalar: DRAM bytes", "engine: DRAM bytes"], body, 2)


def releases() -> str:
    """CHANGELOG.md: version 1.1 against this one."""
    keys = ("numpy, one line", "numpy, arrays", "torch", "scipy")
    names = dict(zip(keys, Estimates().groups(), strict=True))
    body: dict[str, list[str]] = {}
    for r in rows("previous_version"):
        line = body.setdefault(r["calls"], [names[r["calls"]]])
        line.append(f"{float(r['cycles_1.1_over_2.0']):.1f}")
    return table(["calls", *CORES.values()], body.values())


# ---- tables: correctness ----------------------------------------------------------------------


def checks() -> str:
    """One line for each check, or for each program of one."""
    longest = max(int(r["longest"]) for r in rows("check_fftw"))
    body = [
        ("numpy", "one line, lengths for every butterfly", "NumPy", numpy_errors()),
        ("rows", "many lines in one call", "NumPy", rows_errors()),
        ("fftw", f"lines up to {longest:,} points, rows", "FFTW 3.3.10", fftw_errors()),
        ("arrays", "random shapes and layouts", "scalar code", array_errors("nd_check")),
        ("arrays", "single long lines", "scalar code", array_errors("long_check")),
        ("arrays", "unusual uses of the header", "section 5", array_errors("uses_check")),
        ("arrays", "allocations that fail", "section 5", array_errors("lifetime_check")),
    ]
    header = ["check", "what it calculates", "compared with", "cases"]
    return table(
        [*header, "error, `double`", "error, `float`"],
        [
            [f"`{name}`", what, reference, f"{cases:,}", power(double), power(single)]
            for name, what, reference, (cases, double, single) in body
        ],
        3,
    )


def rounding() -> str:
    inputs = {
        "random": "random numbers",
        "similar": "similar numbers",
        "constant": "equal numbers",
        "impulse": "one number, the others zero",
    }
    columns = [rounding_errors(engine, t) for t in NUMBERS for engine in (True, False)]
    body = [[text, *(f"{c[key]:.1f}" for c in columns)] for key, text in inputs.items()]
    header = [f"`{t}`, {code}" for t in NUMBERS for code in ("engine", "scalar code")]
    return table(["input", *header], body)


TABLES: dict[str, Callable[[], str]] = {
    "speed": lambda: gains(TYPICAL_CALLS),
    "mean-gains": mean_gains,
    "cores": cores,
    "numpy-calls": lambda: gains(NUMPY_CALLS),
    "torch-and-scipy-calls": lambda: gains(TORCH_AND_SCIPY_CALLS),
    "slower-calls": slower_calls,
    "simulation": simulation,
    "releases": releases,
    "checks": checks,
    "rounding": rounding,
}

# ---- claims -----------------------------------------------------------------------------------

# Calls that were measured in Python with Ubuntu's PyTorch, and the same calls in bench/calls.cpp
CALLS_IN_PYTHON = {
    "`torch.fft.rfft(x)`, 128 x 400, `float32`": "torch-r2c float 128,400 1",
    "`torch.fft.fft2(x)`, 256 x 256, `complex64`": "torch-c2c float 256,256 0,1",
    "`torch.fft.rfft2(x, dim=(1, 2))`, 4 x 14 x 14 x 384": "torch-r2c float 4,14,14,384 1,2",
    "`torch.fft.irfft2(x)`, 4 x 32 x 64 x 64": "torch-c2r float 4,32,64,64 2,3",
}

Claim = str | tuple[str, bool]  # words that a document contains; with a condition for their truth


def share_of_plan(e: Estimates) -> str:
    """How much of a call of NumPy for a short line is its plan."""
    lines = [c for c in e.groups()["`numpy.fft`, one line"] if 1 < shape_of(c)[1] <= 64]
    shares = [1 - 1 / e.gain(c, core, ENGINE, KEPT_PLANS) for c in lines for core in TWO_CORES]
    return f"{percent(min(shares))} to {percent(max(shares))} of a call"


def design_claims() -> Iterator[Claim]:
    for header in sorted((ROOT / "pocketfft_rvv").glob("*.h")):
        yield f"`{header.name}`"
    loads = [published_cost(c, "vlseg2e64.v") / published_cost(c, "vle64.v") / 2 for c in CORES]
    yield f"costs up to {max(loads):.1f} times as much as two plain loads"
    yield "One core executes a segment load as fast as two plain loads", 0.9 < min(loads) < 1.1
    yield "another one takes three times as long", 2.8 < max(loads) < 3.5
    yield f"From {constant('long_line_bytes') >> 10} KiB on"
    yield f"A strip is {constant('POCKETFFT_RVV_STRIP_BYTES')} bytes wide"
    narrow, wide = constant("narrow_bytes"), constant("POCKETFFT_RVV_GROUP_BYTES")
    limit = constant("max_rows_of_narrow_group")
    yield f"fills {narrow} bytes of a row, and {wide} bytes if there are more than {limit} rows"
    yield f"a prime factor above {constant('max_lock_step_factor')} are done line by line"
    limits = constant("max_prime_complex"), constant("max_prime_real")
    yield "A prime length up to {} (real numbers: {})".format(*limits)
    yield f"with a prime factor above {constant('max_own_radix')}"
    yield f"partial sums of {constant('pairs_per_partial_sum')} pairs"


def performance_claims() -> Iterator[Claim]:
    e = Estimates()
    yield "on all four cores of this estimate", min(e.means()) > 1
    yield from estimate_claims(e)
    yield from numpy_claims(e)
    yield from torch_claims(e)
    yield from price_claims(e)
    yield from simulation_claims()
    compilers = e.means(GCC_ENGINE, ENGINE, cores=TWO_CORES)
    yield f"needs {span(compilers, '.2f')} times the cycles of clang's"


def estimate_claims(e: Estimates) -> Iterator[Claim]:
    """Section 1: how far to trust the estimate."""
    overlapped = e.means(column="cycles_overlapped")
    yield f"the means above would be {span(overlapped)} instead of {span(e.means())}"
    s, line = simulations(), "1,1024 1"
    machines = ("in order", "out of order, prefetching")
    simulated = [s[m, line, SCALAR][0] / s[m, line, ENGINE][0] for m in machines]
    yield "a gain of {:.1f} on an in-order core and of {:.1f} on an out-of-order".format(*simulated)
    yield "are {:.1f} and {:.1f}.".format(
        *(e.gain(f"numpy-fft double {line}", c) for c in TWO_CORES)
    )
    python = torch_cycles()
    overhead = [
        python[call, core, "engine"] / e.cycles(same, core) - 1
        for call, same in CALLS_IN_PYTHON.items()
        for core in CORES
    ]
    yield f"take {percent(min(overhead))} to {percent(max(overhead))} more cycles than the same"


def numpy_claims(e: Estimates) -> Iterator[Claim]:
    yield share_of_plan(e)

    def as_good(call: str, other: str) -> bool:
        return all(e.gain(call, core) >= e.gain(other, core) for core in CORES)

    columns = as_good("numpy-fft double 1024,64 0", "numpy-fft double 64,1024 1")
    yield "gain more than rows of the same length", columns
    prime = as_good("numpy-fft double 1,251 1", "numpy-fft double 1,256 1")
    yield "such as 251 gain as much as powers of two", prime
    single = [e.gain("numpy-fft float 64,1024 1", core) for core in CORES]
    yield f"gains more: {span(single)} for 64 x 1,024"


def torch_claims(e: Estimates) -> Iterator[Claim]:
    cycles = torch_cycles()
    gain = {
        (call, core): cycles[call, core, "distro"] / engine
        for (call, core, kernels), engine in cycles.items()
        if kernels == "engine"
    }
    number = {6: "Six", 7: "Seven", 8: "Eight"}[len({call for call, _ in gain})]
    yield f"{number} typical calls from Python"
    yield f"need {span(gain.values())} times fewer cycles with the extension"
    stft = next(call for call, _ in gain if "stft" in call)
    least = all(
        gain[stft, core] == min(g for (_, c), g in gain.items() if c == core) for core in CORES
    )
    yield "`torch.stft` gains least", least
    frames = 80000 // 160 + 1  # of 400 samples: the call is torch.stft(x, 400, 160)
    transform = [frames / 128 * e.cycles("torch-r2c float 128,400 1", core) for core in CORES]
    around = all(2 * t < cycles[stft, c, "engine"] for t, c in zip(transform, CORES, strict=True))
    yield "most of the remaining time is PyTorch's own work", around


def price_claims(e: Estimates) -> Iterator[Claim]:
    """Section 4: what is not faster, and the size of the code."""
    lines = [c for c in e.calls if c.startswith("plan")]
    more = max(e.cycles(c, core) - e.cycles(c, core, SCALAR) for c in lines for core in CORES)
    yield f"at most {more:.0f} cycles more than the scalar code"
    faster = all(e.gain("numpy-fft double 1,8 1", core) > 1 for core in CORES)
    yield "lines of 8 points are faster on all four cores", faster
    with_vectors = e.means(WITH_V, ENGINE, cores=TWO_CORES)
    yield f"The engine needs {span(with_vectors)} times fewer cycles in the mean of each group"
    ahead = 1 / e.gain("torch-r2c float 128,400 1", "c920v2", WITH_V, ENGINE) - 1
    yield f"`float` numbers on the C920v2, by {percent(ahead)}"
    size = {(r["compiler"], r["level"], r["code"]): r for r in rows("code_size")}
    for compiler in ("GCC", "clang"):
        old, new = (size[compiler, "-O2", code] for code in (SCALAR, ENGINE))
        yield "from {:.0f} KB to {:.0f} KB".format(*(int(r["bytes"]) / 1000 for r in (old, new)))
        yield f"takes {float(new['cpu_seconds']) / float(old['cpu_seconds']):.1f} times as long"


def simulation_claims() -> Iterator[Claim]:
    """Section 5: long lines and columns."""
    s = simulations()
    slow_memory = [
        s[machine, call, SCALAR][0] / cycles
        for (machine, call, code), (cycles, _) in s.items()
        if "bandwidth" in machine and code == ENGINE
    ]
    yield f"With half the memory bandwidth the gains are {span(slow_memory)}"
    yield f"up to {max(wide_strips(prefetching=True)):.1f} times as fast as with 256 bytes"
    yield f"they take up to {percent(1 / min(wide_strips(prefetching=False)) - 1)} longer"


def correctness_claims() -> Iterator[Claim]:
    _, double, single = fftw_errors()
    yield f"the largest error is {power(double)} of the largest number of the result in `double`"
    yield f"and {power(single)} in `float`"
    _, double, single = fftw_errors(engine=False)
    yield f"Upstream's scalar code reaches {power(double)} and {power(single)}"

    old, new = float_cosines("scalar code"), float_cosines("engine")
    error = "mean_error_1e-7"
    ratios = [float(new[t][error]) / float(old[t][error]) for t in new]
    lengths = int(new["dst 3"]["lengths"])
    yield f"Over {lengths:,} lengths, the mean error of the engine is between"
    yield f"{percent(1 - min(ratios))} smaller and {percent(max(ratios) - 1)} larger"
    exact = float(new["dst 3"][error]) < float(old["dst 3"][error])
    yield "Over all lengths, the engine is more exact than the scalar code for this type", exact

    for name, column, modules, text in (
        ("numpy_distro_tests", "variant", ("rvv",), "{:,} of {:,} tests of `numpy.fft`"),
        ("scipy_distro_tests", "module", ("rvv",), "{:,} of {:,} tests of `scipy.fft`"),
        (
            "torch_distro_tests",
            "kernels",
            ("engine", "threads"),
            "{:,} of {:,} tests of `torch.fft`",
        ),
        ("torch_distro_ops", "kernels", ("threads",), "{:,} of {:,} tests of the operators"),
    ):
        yield text.format(*project_tests(name, column, modules))
    failed = {name for r in rows("scipy_distro_tests") for name in r["failed_tests"].split()}
    for name in failed:
        yield name.split("::")[-1]

    mistakes = rows("mistakes")
    harmless = sum(r["found by"].startswith("nothing") for r in mistakes)
    yield f"{len(mistakes)} versions of the engine were made"
    yield f"{harmless} of them behave like the right version"
    yield f"The checks find the other {len(mistakes) - harmless}"


def integration_claims() -> Iterator[Claim]:
    e = Estimates()
    yield share_of_plan(e)
    pairs = ("1,1024 1", "1,4096 1", "1000,16 1", "1024,64 0")
    ratios = [
        e.cycles(f"numpy-rfft double {shape}", core) / e.cycles(f"numpy-fft double {shape}", core)
        for shape in pairs
        for core in CORES
    ]
    yield f"`rfft` takes {span(ratios)} times the cycles of `fft`"
    short = min(
        e.cycles(f"numpy-rfft double 1,{n} 1", core) / e.cycles(f"numpy-fft double 1,{n} 1", core)
        for n in (16, 64)
        for core in CORES
    )
    yield "For one line of 16 or 64 points it is not faster", short > 0.98


CLAIMS: dict[str, Callable[[], Iterator[Claim]]] = {
    "docs/design.md": design_claims,
    "docs/performance-report.md": performance_claims,
    "docs/correctness-report.md": correctness_claims,
    "docs/integration.md": integration_claims,
}


def wrong_claims(document: str, text: str) -> Iterator[str]:
    """What is wrong in the running text of a document."""
    words = " ".join(text.split())
    for claim in CLAIMS[document]() if document in CLAIMS else ():
        expected, true = claim if isinstance(claim, tuple) else (claim, True)
        if expected not in words:
            yield f'the results say "{expected}", the text does not'
        elif not true:
            yield f'the results do not say "{expected}" any more'


# ---- the documents ----------------------------------------------------------------------------

GENERATED = re.compile(r"(<!-- gen:([a-z0-9-]+) -->\n).*?(<!-- /gen -->)", re.DOTALL)


def with_tables(text: str) -> str:
    return GENERATED.sub(lambda m: f"{m[1]}{TABLES[m[2]]()}\n{m[3]}", text)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit status 1 if a table or a claim is wrong",
    )
    check = parser.parse_args().check

    problems, unused = [], set(TABLES)
    for path in sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]):
        document, old = str(path.relative_to(ROOT)), path.read_text()
        new = with_tables(old)
        unused -= {name for _, name, _ in GENERATED.findall(old)}
        if new != old and check:
            problems.append(f"{document}: tables are out of date, run docs/gen_tables.py")
        elif new != old:
            path.write_text(new)
            print(f"{document}: new tables")
        problems += [f"{document}: {problem}" for problem in wrong_claims(document, new)]
    problems += [f"no document has the table {name}" for name in sorted(unused)]
    print("\n".join(problems) or "all tables and claims agree with the results")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
