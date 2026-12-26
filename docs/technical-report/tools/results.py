# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""What the figures and tables of the report need from results/, plugins/costs/ and the code.

File names, column names and spellings of the result files are known in this module only.
"""

import csv
import itertools
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import NamedTuple

REPORT = Path(__file__).resolve().parents[1]
ROOT = REPORT.parents[1]

# the cores of the estimates, in the order in which every figure and table shows them
CORES = {"x60": "X60", "c920v2": "C920v2", "x100": "X100", "p870": "P870"}
TWO_CORES = ("x60", "c920v2")  # those for which GCC's code was estimated, too


class MissingResult(Exception):
    """A file of results, a row or a constant that the report needs is not there."""


@cache
def rows(name: str) -> list[dict[str, str]]:
    """The rows of results/<name>."""
    path = ROOT / "results" / name
    if not path.exists():
        raise MissingResult(f"{path.relative_to(ROOT)} does not exist")
    with path.open(newline="") as f:
        return some(list(csv.DictReader(f)), name)


def some(found: list, where: str) -> list:
    """The list as it is; an empty one is an error, because results do not vanish on purpose."""
    if not found:
        raise MissingResult(f"{where}: nothing found of what the report needs")
    return found


def geometric_mean(values: Iterable[float]) -> float:
    values = list(values)
    return math.exp(sum(map(math.log, values)) / len(values))


# ---- estimated cycles of calls (bench/cycles.py) ----


class Call(NamedTuple):
    """One kind of call: the function, the type of the numbers, the array, the transformed axes."""

    function: str
    type: str
    shape: str
    axes: str

    @property
    def points(self) -> int:
        return math.prod(int(n) for n in self.shape.split(","))

    @property
    def lines(self) -> int:
        """The number of transforms along one axis."""
        axis = int(self.axes.split(",")[0])
        return self.points // int(self.shape.split(",")[axis])

    @property
    def group(self) -> str:
        """The library that makes such calls; single lines apart for NumPy; or "plan"."""
        if self.function.startswith("numpy"):
            return "numpy line" if self.shape.startswith("1,") else "numpy array"
        if self.function.startswith(("torch", "plan")):
            return self.function.split("-")[0]
        return "scipy"


# calls that programs make, for the overview; NumPy and SciPy in double, PyTorch in single precision
TYPICAL_CALLS = (
    ("numpy.fft.fft, one line of 1,024 points", Call("numpy-fft", "double", "1,1024", "1")),
    ("numpy.fft.fft, one line of 65,536 points", Call("numpy-fft", "double", "1,65536", "1")),
    ("numpy.fft.fft, one line of 251 points (a prime)", Call("numpy-fft", "double", "1,251", "1")),
    ("numpy.fft.rfft, one line of 1,024 points", Call("numpy-rfft", "double", "1,1024", "1")),
    ("numpy.fft.fft, 64 rows of 1,024 points", Call("numpy-fft", "double", "64,1024", "1")),
    ("numpy.fft.fft, columns of 1,024 x 64 points", Call("numpy-fft", "double", "1024,64", "0")),
    ("torch.fft.rfft, 128 frames of 400 samples", Call("torch-r2c", "float", "128,400", "1")),
    (
        "torch.fft.rfft2, 4 x 14 x 14 x 384, axes 1 and 2",
        Call("torch-r2c", "float", "4,14,14,384", "1,2"),
    ),
    ("scipy.fft.dctn, 256 x 256 points", Call("dct2", "double", "256,256", "0,1")),
)
# those whose cycles are shown by kind of instruction
CALLS_BY_COST = (
    ("numpy.fft.fft,\none line of 1,024", Call("numpy-fft", "double", "1,1024", "1")),
    ("numpy.fft.fft,\n64 rows of 1,024", Call("numpy-fft", "double", "64,1024", "1")),
    ("numpy.fft.fft,\ncolumns of 1,024 x 64", Call("numpy-fft", "double", "1024,64", "0")),
    ("torch.fft.rfft,\n128 frames of 400", Call("torch-r2c", "float", "128,400", "1")),
    ("scipy.fft.dctn,\n256 x 256", Call("dct2", "double", "256,256", "0,1")),
)

# those that were counted on x86-64 and AArch64, too
CALLS_ON_ARCHITECTURES = (
    ("numpy.fft.fft, one line of 1,024 points", Call("numpy-fft", "double", "1,1024", "1")),
    ("numpy.fft.fft, columns of 1,024 x 64 points", Call("numpy-fft", "double", "1024,64", "0")),
    ("numpy.fft.rfft, 32 rows of 2,048 points", Call("numpy-rfft", "double", "32,2048", "1")),
    ("torch.fft.rfft, 128 frames of 400 samples", Call("torch-r2c", "float", "128,400", "1")),
    (
        "torch.fft.rfft2, 4 x 32 x 64 x 64, axes 2 and 3",
        Call("torch-r2c", "float", "4,32,64,64", "2,3"),
    ),
    ("scipy.fft.dctn, 256 x 256 points", Call("dct2", "double", "256,256", "0,1")),
)

# the groups of whole calls; "plan" is the transform alone, with a plan that exists
GROUPS = ("numpy line", "numpy array", "torch", "scipy")


class Cycles:
    """results/cycles.csv: estimated cycles of each call, for each version of the code and core.

    The versions: "scalar" is upstream's code without vectors, "compiler" the same code compiled
    with V, "engine" this work; "GCC, scalar" and "GCC, engine" are compiled by GCC, the others by
    clang; "engine, 16 plans" keeps plans.
    """

    def __init__(self) -> None:
        self.row = {}
        for r in rows("cycles.csv"):
            call = Call(r["call"], r["type"], r["shape"], r["axes"])
            self.row[call, r["code"], r["core"]] = r
        self.calls = list(dict.fromkeys(call for call, _, _ in self.row))

    def get(self, call: Call, code: str, core: str, column: str = "cycles") -> float:
        try:
            return float(self.row[call, code, core][column])
        except KeyError as e:
            raise MissingResult(f"cycles.csv: no {column} for {call}, {code}, {core}") from e

    def ratio(
        self,
        call: Call,
        core: str,
        slow: str = "scalar",
        fast: str = "engine",
        column: str = "cycles",
    ) -> float:
        """How many times more cycles (or whatever the column holds) slow needs than fast."""
        return self.get(call, slow, core, column) / self.get(call, fast, core, column)

    def ratio_with_scalar_cost(self, call: Call, core: str, factor: float) -> float:
        """ratio() of cycles if every scalar instruction cost factor times what is assumed."""

        def scalar_part(code: str) -> float:
            return self.get(call, code, core, "scalar_memory") + self.get(
                call, code, core, "scalar_other"
            )

        engine = self.get(call, "engine", core) - (1 - factor) * scalar_part("engine")
        return factor * scalar_part("scalar") / engine

    def group(self, *names: str) -> list[Call]:
        return some([c for c in self.calls if c.group in names], f"cycles.csv, {names}")

    def mean(self, calls: Iterable[Call], core: str, **versions: str) -> float:
        """The geometric mean of ratio() over these calls."""
        return geometric_mean(self.ratio(c, core, **versions) for c in calls)

    def means(self, calls: Iterable[Call], cores: Iterable[str] = CORES, **versions) -> list[float]:
        calls = list(calls)
        return [self.mean(calls, core, **versions) for core in cores]


# ---- executed instructions on three architectures (bench/architectures.py) ----


def executed_instructions(architecture: str, code: str) -> list[int]:
    """For CALLS_ON_ARCHITECTURES; code: "scalar", "SSE2", "engine, 128 bits" and so on."""
    counts = {
        Call(r["call"], r["type"], r["shape"], r["axes"]): int(r["instructions"])
        for r in rows("architectures.csv")
        if (r["architecture"], r["code"]) == (architecture, code)
    }
    calls = [call for _, call in CALLS_ON_ARCHITECTURES if call in counts]
    if len(calls) != len(CALLS_ON_ARCHITECTURES):
        raise MissingResult(f"architectures.csv: too few calls for {architecture}, {code}")
    return [counts[call] for call in calls]


def times_the_instructions(code: tuple[str, str], other: tuple[str, str]) -> list[float]:
    """How many times more instructions the first code needs; each: architecture and code."""
    counts = zip(executed_instructions(*code), executed_instructions(*other), strict=True)
    return [more / fewer for more, fewer in counts]


def largest_factor(n: int) -> int:
    """The largest prime factor of n."""
    factor, largest = 2, 1
    while n > 1:
        while n % factor == 0:
            n, largest = n // factor, factor
        factor += 1
    return largest


def slower_calls(cycles: Cycles, limit: float = 0.995) -> list[Call]:
    """The calls that take more cycles than the scalar code on at least one core.

    A ratio of 0.995 or more is shown as 1.00 and does not count.
    """
    return [c for c in cycles.calls if min(cycles.ratio(c, core) for core in CORES) < limit]


class PreviousVersion(NamedTuple):
    """Version 1.1 of the engine against the scalar code, for the calls of numpy.fft on one core."""

    cycles: float  # estimated cycles of the scalar code over those of version 1.1
    instructions: float  # the same with executed instructions


def previous_version(core: str) -> PreviousVersion:
    """From results/previous_version.csv, which has a geometric mean for each group of calls."""
    name = "previous_version.csv"
    groups = [r for r in rows(name) if r["core"] == core and r["calls"].startswith("numpy")]
    calls = sum(int(r["number"]) for r in some(groups, name))

    def mean(column: str) -> float:
        return math.exp(sum(int(r["number"]) * math.log(float(r[column])) for r in groups) / calls)

    return PreviousVersion(mean("cycles_scalar_over_1.1"), mean("instructions_scalar_over_1.1"))


# ---- timing simulation (bench/gem5/) ----

IN_ORDER, PREFETCHING, OUT_OF_ORDER, HALF_BANDWIDTH = (
    "in order",
    "in order, prefetching",
    "out of order, prefetching",
    "in order, prefetching, half the bandwidth",
)
MACHINES = (IN_ORDER, PREFETCHING, HALF_BANDWIDTH, OUT_OF_ORDER)


class Simulation:
    """results/gem5.csv: numpy.fft.fft of complex128 arrays on machines with caches and DRAM."""

    def __init__(self) -> None:
        self.row = {(r["machine"], r["shape"], r["code"]): r for r in rows("gem5.csv")}

    def has(self, machine: str, shape: str) -> bool:
        return (machine, shape, "engine") in self.row

    def get(self, machine: str, shape: str, code: str, column: str = "cycles") -> float:
        """Per point: cycles, instructions or dram_bytes."""
        try:
            return float(self.row[machine, shape, code][column + "_per_point"])
        except KeyError as e:
            raise MissingResult(f"gem5.csv: no {column} for {machine}, {shape}, {code}") from e

    def ratio(self, machine: str, shape: str) -> float:
        return self.get(machine, shape, "scalar") / self.get(machine, shape, "engine")

    def ratios(self, shape: str, machines: Iterable[str] = MACHINES) -> list[float]:
        return [self.ratio(m, shape) for m in machines if self.has(m, shape)]


def strip_widths() -> dict[tuple[str, int], dict[int, float]]:
    """Cycles per point of long lines: {(machine, points): {bytes of a strip: cycles}}."""
    result = defaultdict(dict)
    for r in rows("gem5_matrix.csv"):
        points = int(r["shape"].split(",")[1])
        result[r["machine"], points][int(r["strip_bytes"])] = float(r["cycles_per_point"])
    return dict(result)


def group_widths() -> dict[tuple[str, int], float]:
    """Cycles with groups of 256 bytes over those with 512 bytes: {(machine, rows): ratio}.

    Where several arrays have so many rows, the one that comes first in the file.
    """
    cycles = {}
    for r in rows("gem5_width.csv"):
        n = int(r["shape"].split(",")[0])
        count = n if r["call"] == "fft" else n // 2 + 1  # rows of complex numbers
        key = (r["machine"], count, int(r["group_bytes"]))
        cycles.setdefault(key, float(r["cycles_per_point"]))
    return {
        (machine, count): narrow / cycles[machine, count, 512]
        for (machine, count, width), narrow in cycles.items()
        if width == 256 and (machine, count, 512) in cycles
    }


# ---- costs of instructions, and the model (plugins/) ----


@cache
def costs(core: str) -> dict[str, dict[str, float]]:
    """Cycles of each vector instruction with full vectors: {mnemonic: {"e64m1": cycles}}."""
    path = ROOT / "plugins" / "costs" / f"{core}.tsv"
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    columns = lines[0].split("\t")[1:]
    table = {}
    for line in lines[1:]:
        mnemonic, *cells = line.split("\t")
        table[mnemonic] = {
            c: float(v.split("/")[0]) for c, v in zip(columns, cells, strict=True) if v != "-"
        }
    return table


class CoreModel(NamedTuple):
    """What the estimates assume about a core."""

    name: str
    vlen: int
    l1: str  # KiB:ways
    l2: str
    scalar: str  # cycles of integer:memory:floating-point:branch instructions


def core_model(core: str) -> CoreModel:
    sys.path.insert(0, str(ROOT / "plugins"))
    try:
        import rvvcost
    finally:
        sys.path.pop(0)
    return CoreModel(*rvvcost.CORES[core])


# ---- checks (tests/) ----


class Check(NamedTuple):
    """The result of one check over all builds and processors."""

    cases: int
    failed: int
    double: float  # largest error, or 0 if the check has none
    float: float


ARRAY_PROGRAMS = {
    "arrays": "nd_check",
    "lines": "long_check",
    "life": "lifetime_check",
    "uses": "uses_check",
    "draft": "v071_check",
}


def summary(files: Iterable[str], code: str, **where: str) -> Check:
    """All cases of these files with these values, and the largest errors of this version."""
    found = [r for name in files for r in rows(name) if all(r[k] == v for k, v in where.items())]
    some(found, f"{files}, {where}")

    def worst(column: str) -> float:
        return max((float(r[column] or 0) for r in found if r["code"] == code), default=0)

    return Check(
        sum(int(r["cases"]) for r in found),
        sum(1 if r["failed"] == "crashed" else int(r["failed"]) for r in found),
        worst("worst_double"),
        worst("worst_float"),
    )


def check_arrays(kind: str) -> Check:
    """One of ARRAY_PROGRAMS; the error is the relative rms error of an array or line."""
    return summary(["check_arrays.csv"], "engine", program=ARRAY_PROGRAMS[kind])


def check_numpy() -> Check:
    """Lines and rows against NumPy: largest error, relative to the largest number of the result."""
    return summary(["check_numpy.csv", "check_rows.csv"], "engine")


def check_fftw(code: str = "engine") -> Check:
    """Lines and rows against FFTW, with the same measure of errors."""
    return summary(["check_fftw.csv"], code)


def rounding_errors() -> dict[tuple[str, str, str], dict[str, float]]:
    """Largest rms error in units of epsilon.

    {(input, transform, type): {"scalar": error, "engine": error}}
    """
    result = defaultdict(lambda: {"scalar": 0.0, "engine": 0.0})
    for r in rows("check_rounding.csv"):
        cell = result[r["input"], r["transform"], r["type"]]
        cell[r["code"]] = max(cell[r["code"]], float(r["worst_eps"]))
    return dict(result)


def scipy_errors(column: str = "mean_error_1e-7") -> dict[tuple[str, int], dict[str, float]]:
    """Mean or largest error of SciPy's float32 transforms in units of 1e-7 of the largest result.

    {("dct" or "dst", type): {"scalar": error, "engine": error}}
    """
    result = defaultdict(dict)
    for r in rows("scipy_distro_float.csv"):
        if int(r["lengths"]) > 1:
            code = "scalar" if r["module"].startswith("scalar") else "engine"
            result[r["transform"], int(r["type"])][code] = float(r[column])
    return dict(result)


def scipy_failing_transform() -> tuple[float, float, float]:
    """The sine transform of type 3 and 1,024 points that one of SciPy's tests compares.

    Errors of FFTW's result and of the engine's, and the difference between the two, in units of
    1e-7 of the largest result.
    """
    for r in rows("scipy_distro_float.csv"):
        if r["module"] == "engine" and r["note"]:
            m = re.search(
                r"error (\S+); error of FFTW's result (\S+); difference .* (\S+)$", r["note"]
            )
            return float(m[2]), float(m[1]), float(m[3])
    raise MissingResult("scipy_distro_float.csv: no row for the transform of SciPy's test")


def mistakes() -> Counter:
    """How many of the planted mistakes each check found; "nothing" for those without effect."""
    return Counter(
        "nothing" if r["found by"].startswith("nothing") else r["found by"]
        for r in rows("mistakes.csv")
    )


class ProjectTests(NamedTuple):
    """The FFT tests of a project, run on Ubuntu's package with the engine and vectors."""

    passed: int  # the smallest number over all vector lengths
    run: int
    failed: tuple[str, ...]  # names of the tests that fail


def project_tests(project: str) -> ProjectTests:
    """project: numpy, scipy or torch."""
    column, engine = {
        "numpy": ("variant", "rvv"),
        "scipy": ("module", "rvv"),
        "torch": ("kernels", "engine"),
    }[project]
    found = [
        r
        for r in rows(f"{project}_distro_tests.csv")
        if r[column] == engine and r["cpu"] != "novec"
    ]
    names = {t for r in found for t in r.get("failed_tests", "").split()}
    return ProjectTests(
        min(int(r["passed"]) for r in found),
        max(int(r["passed"]) + int(r["failed"]) + int(r["errors"]) for r in found),
        tuple(sorted(n.split("::")[-1] for n in names)),
    )


def torch_operator_tests() -> ProjectTests:
    """PyTorch's tests of all operators, for those that use the FFT."""
    found = [r for r in rows("torch_distro_ops.csv") if r["kernels"] != "distro"]
    passed = sum(int(r["passed"]) for r in found)
    failed = sum(int(r["failed"]) + int(r["errors"]) for r in found)
    return ProjectTests(passed, passed + failed, ())


# ---- Ubuntu's packages (scripts/distro/) ----


def torch_calls() -> dict[str, dict[str, float]]:
    """Calls from Python in Ubuntu's PyTorch: {call: {core: its own cycles / the engine's}}."""
    cycles = {
        (r["call"], r["core"], r["kernels"]): float(r["cycles"])
        for r in rows("torch_distro_cycles.csv")
    }
    result = defaultdict(dict)
    for call, core, kernels in cycles:
        if kernels == "engine":
            gain = cycles[call, core, "distro"] / cycles[call, core, "engine"]
            result[call.replace("`", "")][core] = gain
    return dict(result)


def numpy_instructions(vlen: int) -> list[float]:
    """Whole calls in Ubuntu's NumPy: instructions of its module over those with the engine."""
    return numpy_module_ratios("rvv", f"vlen{vlen}")


def numpy_control() -> list[float]:
    """The same for a module that was compiled again with NumPy's own header, on a CPU with V."""
    return numpy_module_ratios("stock-rebuild", "vlen256")


def numpy_module_ratios(variant: str, cpu: str) -> list[float]:
    name = "numpy_distro_counts.csv"
    found = [r for r in rows(name) if (r["variant"], r["cpu"]) == (variant, cpu)]
    return [float(r["distro_over_variant"]) for r in some(found, f"{name}, {variant}, {cpu}")]


def numpy_module_bytes(variant: str) -> int:
    """Size of NumPy's FFT module: "distro", as Ubuntu ships it, or "rvv", with the engine."""
    for r in rows("numpy_distro_builds.csv"):
        if r["variant"] == variant:
            return int(r["module_bytes"])
    raise MissingResult(f"numpy_distro_builds.csv: no module {variant}")


# ---- other results ----


def kernel_instructions(points: int, vlen: int) -> float:
    """One line, double, plan made before, clang: instructions of the scalar code / the engine's."""
    count = {
        (r["build"], r["cpu"]): int(r["instructions"])
        for r in rows("instructions.csv")
        if r["kind"] == "x2c" and r["type"] == "double" and int(r["n"]) == points
    }
    return count["clang-scalar", "no V"] / count["clang-dispatch", f"VLEN {vlen}"]


class CodeSize(NamedTuple):
    bytes: int
    seconds: float


def code_size(compiler: str, level: str, code: str) -> CodeSize:
    """A module that needs everything that NumPy's does: machine code and time to compile."""
    for r in rows("code_size.csv"):
        if (r["compiler"], r["level"], r["code"]) == (compiler, level, code):
            return CodeSize(int(r["bytes"]), float(r["cpu_seconds"]))
    raise MissingResult(f"code_size.csv: no {code} by {compiler} {level}")


def compiler_version(name: str) -> str:
    """Version of GCC ("gcc") or clang ("clang") as the result files give it."""
    for r in rows("instructions.csv"):
        if r["build"].startswith(name):
            return re.findall(r"(?:version |\) )(\d+\.\d+\.\d+)", r["compiler"])[-1]
    raise MissingResult(f"instructions.csv: no compiler {name}")


# ---- the code ----


def tuning(name: str) -> int:
    """The value of a constant function in pocketfft_rvv/tuning.h."""
    text = (ROOT / "pocketfft_rvv" / "tuning.h").read_text()
    m = re.search(rf"\b{name}\(\)\s*{{\s*return ([^;]+);", text)
    if not m:
        raise MissingResult(f"pocketfft_rvv/tuning.h: no constant {name}()")
    shift = re.fullmatch(r"size_t\(1\) << (\d+)", m[1])
    return 1 << int(shift[1]) if shift else int(m[1])


def tuning_macro(name: str) -> int:
    """The default of a macro in pocketfft_rvv/tuning.h."""
    text = (ROOT / "pocketfft_rvv" / "tuning.h").read_text()
    m = re.search(rf"# *define {name} (\d+)", text)
    if not m:
        raise MissingResult(f"pocketfft_rvv/tuning.h: no macro {name}")
    return int(m[1])


def tuning_real_rows(lanes: int) -> int:
    """Up to how many points real lines one after the other are transposed for lock step."""
    text = (ROOT / "pocketfft_rvv" / "tuning.h").read_text()
    m = re.search(r"std::max<size_t>\((\d+), (\d+) \* lanes_per_register", text)
    if not m:
        raise MissingResult("pocketfft_rvv/tuning.h: no limit for rows of real numbers")
    return max(int(m[1]), int(m[2]) * lanes)


def partial_sum() -> int:
    """So many pairs of numbers make a partial sum."""
    text = (ROOT / "pocketfft_rvv" / "constants.h").read_text()
    m = re.search(r"pairs_per_partial_sum\(\)\s*{\s*return (\d+);", text)
    if not m:
        raise MissingResult("pocketfft_rvv/constants.h: no pairs_per_partial_sum()")
    return int(m[1])


def numpy_lines() -> int:
    """From how many lines on the header asks NumPy to hand over all of them at once."""
    text = (ROOT / "pocketfft_hdronly.h").read_text()
    m = re.search(r"#ifdef POCKETFFT_RVV\n(?:.*\n){0,4}?.*VLEN<float>.*val=(\d+)", text)
    if not m:
        raise MissingResult("pocketfft_hdronly.h: no VLEN for the engine")
    return int(m[1])


def engine_version() -> str:
    text = (ROOT / "pocketfft_rvv" / "config.h").read_text()
    parts = [
        re.search(rf"# *define POCKETFFT_RVV_VERSION_{part} (\d+)", text)
        for part in ("MAJOR", "MINOR", "PATCH")
    ]
    if None in parts:
        raise MissingResult("pocketfft_rvv/config.h: no version")
    return ".".join(m[1] for m in parts)


def engine_files() -> list[Path]:
    """All files of the engine, in the order in which a program reads them."""
    main = ROOT / "pocketfft_rvv.h"
    included = re.findall(r'#include "(pocketfft_rvv/\w+\.h)"', main.read_text())
    listed = [ROOT / name for name in included]
    before = [p for p in sorted((ROOT / "pocketfft_rvv").glob("*.h")) if p not in listed]
    return [main, *before, *listed]


def file_purpose(path: Path) -> str:
    """The first sentence of the comment at the top of a file of the engine."""
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"// (?:Part of pocketfft_rvv\.h:|pocketfft_rvv\.h -) (.*)", line)
        if m:
            more = itertools.takewhile(lambda s: s.startswith("// "), lines[i + 1 :])
            return " ".join([m[1], *(s[3:] for s in more)]).split(". ")[0].rstrip(".")
    raise MissingResult(f"{path.name}: no comment that says what the file is for")


def source_of(name: str) -> str:
    """The text of a struct of the engine that stands alone in its file at the left margin."""
    for path in engine_files():
        m = re.search(rf"^struct {name}\n  \{{\n.*?^  \}};\n", path.read_text(), re.M | re.S)
        if m:
            return m[0]
    raise MissingResult(f"no file of the engine has the struct {name}")


def engine_lines() -> int:
    return sum(len(p.read_text().splitlines()) for p in engine_files())


def hook_lines() -> tuple[int, int]:
    """Lines that the engine adds to and removes from pocketfft_hdronly.h."""
    patch = (ROOT / "dist" / "pocketfft_hdronly.rvv.patch").read_text().splitlines()
    changes = [line[0] for line in patch if line[:1] in "+-" and line[:3] not in ("+++", "---")]
    return changes.count("+"), changes.count("-")
