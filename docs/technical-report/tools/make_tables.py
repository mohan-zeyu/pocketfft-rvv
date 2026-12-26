#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Write the numbers and the generated tables of the report from the result files.

tables/numbers.tex defines a macro for every measured number that the text uses. The statements of
the text that the numbers have to support are checked on the way: if one does not hold any more, the
program says which one and writes nothing.
"""

import argparse
import re
import sys
from collections.abc import Iterable
from pathlib import Path

import results
from results import CORES, Call, geometric_mean

TABLES = results.REPORT / "tables"
HEAD = "% Written by tools/make_tables.py from results/. Do not edit.\n"
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")

# ---- spellings ----


def count(value: float) -> str:
    return f"{value:,.0f}"


def word(value: int) -> str:
    return WORDS[value] if value < len(WORDS) else count(value)


def percent(share: float) -> str:
    return rf"{100 * share:.0f}\,\%"


def scientific(value: float, digits: int = 1) -> str:
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"\ensuremath{{{mantissa}\cdot10^{{{int(exponent)}}}}}"


def scientific_sans(value: float) -> str:
    """The same for the large numbers of the tiles, without the font of formulas."""
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"{mantissa}\,·\,10\textsuperscript{{\textminus{-int(exponent)}}}"


def size(number: int) -> str:
    """Bytes in KiB or MiB where that is a whole number."""
    for unit, name in ((1 << 20, "MiB"), (1 << 10, "KiB")):
        if number % unit == 0:
            return f"{number // unit}~{name}"
    return count(number)


class Statements:
    """What the text says in words, with the numbers that have to support it."""

    def __init__(self) -> None:
        self.wrong: list[str] = []

    def check(self, statement: str, holds: bool) -> None:
        if not holds:
            self.wrong.append(statement)


class Numbers(dict):
    """The macros of tables/numbers.tex: {name: text}."""

    def span(self, name: str, values: Iterable[float], spelling="{:.1f}".format) -> None:
        """<name>Low and <name>High, the smallest and the largest of these values."""
        values = list(values)
        low, high = spelling(min(values)), spelling(max(values))
        if low == high:
            raise SystemExit(f"The text says from \\{name}Low to \\{name}High, but both are {low}.")
        self[name + "Low"], self[name + "High"] = low, high

    def text(self) -> str:
        return HEAD + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in self.items())


# ---- the numbers, chapter by chapter ----


def summary_numbers(n: Numbers, say: Statements, cycles: results.Cycles) -> None:
    """Title page, results at a glance, conclusion."""
    n["engineVersion"] = results.engine_version()
    n["gccVersion"] = results.compiler_version("gcc")
    n["clangVersion"] = results.compiler_version("clang")
    means = {group: cycles.means(cycles.group(group)) for group in results.GROUPS}
    n.span("numpy", cycles.means(cycles.group("numpy line", "numpy array")))
    n.span("torch", means["torch"])
    trigonometric = [c for c in cycles.group("scipy") if c.function.startswith(("dct", "dst"))]
    n.span("scipy", cycles.means(trigonometric))
    say.check(
        "In the mean, every group is faster on all four cores.",
        min(m for group in means.values() for m in group) > 1,
    )

    typical = [cycles.ratio(c, core) for _, c in results.TYPICAL_CALLS for core in CORES]
    n.span("typical", typical)
    n["typicalCalls"] = word(len(results.TYPICAL_CALLS))
    say.check("The typical calls are faster on all four cores.", min(typical) > 1.05)

    n.span("extension", [r for call in results.torch_calls().values() for r in call.values()])
    n["fftwDouble"] = scientific(results.check_fftw("engine").double)
    n["fftwDoubleTile"] = scientific_sans(results.check_fftw("engine").double)
    n["fftwFloat"] = scientific(results.check_fftw("engine").float)
    n["fftwScalarDouble"] = scientific(results.check_fftw("scalar").double)


def code_numbers(n: Numbers, say: Statements) -> None:
    """Facts of the code that the text quotes."""
    tuning, macro = results.tuning, results.tuning_macro
    n["engineLines"] = count(results.engine_lines())
    n["hookLines"] = count(results.hook_lines()[0])
    n["longPoints"] = count(tuning("long_line_bytes") // 16)  # complex numbers in double precision
    n["longBytes"] = size(tuning("long_line_bytes"))
    n["smallCache"] = size(tuning("small_l2_bytes"))
    say.check(
        "A long line and its scratch arrays fill a small L2 cache.",
        4 * tuning("long_line_bytes") == tuning("small_l2_bytes"),
    )
    n["narrowBytes"] = count(tuning("narrow_bytes"))
    n["narrowRows"] = count(tuning("max_rows_of_narrow_group"))
    n["wideBytes"] = count(macro("POCKETFFT_RVV_STRIP_BYTES"))
    say.check(
        "Strips of a matrix and wide groups of columns have the same width.",
        macro("POCKETFFT_RVV_STRIP_BYTES") == macro("POCKETFFT_RVV_GROUP_BYTES"),
    )
    lanes = 4  # double precision, registers of 256 bits: the example of the text
    n["rowsComplex"] = count(tuning("registers_of_a_long_line") * lanes)
    n["rowsReal"] = count(results.tuning_real_rows(lanes))
    say.check("Eight lines are enough for lock step in rows.", tuning("min_lines") == 8)
    n["lockStepFactor"] = count(tuning("max_lock_step_factor"))
    n["primeComplex"] = count(tuning("max_prime_complex"))
    n["primeReal"] = count(tuning("max_prime_real"))
    n["partialSum"] = count(results.partial_sum())

    # the example: columns of 1,024 numbers, whose first pass has radix 8
    n["exampleColumns"] = count(macro("POCKETFFT_RVV_GROUP_BYTES") // 16)
    n["exampleBlock"] = size(1024 // 8 * macro("POCKETFFT_RVV_GROUP_BYTES"))
    say.check(
        "1,024 rows are more than those of a narrow group, and a group has room for them.",
        tuning("max_rows_of_narrow_group") < 1024
        and 1024 * macro("POCKETFFT_RVV_GROUP_BYTES") <= tuning("max_group_bytes_columns"),
    )
    n["numpyLines"] = word(results.numpy_lines())


def background_numbers(n: Numbers, say: Statements) -> None:
    """Costs of instructions and of memory."""
    cost = {core: {k: v.get("e64m1") for k, v in results.costs(core).items()} for core in CORES}
    loads = sorted(c["vlseg2e64.v"] / (2 * c["vle64.v"]) for c in cost.values())
    stores = [c["vsseg2e64.v"] / (2 * c["vse64.v"]) for c in cost.values()]
    say.check(
        "On three of the four cores a segment load takes longer than two loads.",
        loads[0] < 1.05 and loads[1] > 1.5,
    )
    say.check(
        "A segment store takes longer than two stores on most cores.", sorted(stores)[1] > 1.5
    )
    n["segmentLoadLow"], n["segmentLoadHigh"] = f"{loads[1]:.1f}", f"{loads[-1]:.1f}"
    n["segmentStoreHigh"] = f"{max(stores):.1f}"
    strided = [c["vlse64.v"] / c["vle64.v"] for c in cost.values()]
    strided += [c["vsse64.v"] / c["vse64.v"] for c in cost.values()]
    n.span("strided", strided)
    n.span("gather", [c["vrgather.vv"] for c in cost.values()], "{:g}".format)

    simulation = results.Simulation()
    short, long = "1,1024", "1,262144"
    n["waitShort"] = count(simulation.get(results.IN_ORDER, short, "scalar"))
    n["waitLong"] = count(simulation.get(results.IN_ORDER, long, "scalar"))
    more = simulation.get(results.IN_ORDER, long, "scalar", "instructions")
    more /= simulation.get(results.IN_ORDER, short, "scalar", "instructions")
    n["waitInstructions"] = percent(more - 1)


def design_numbers(n: Numbers, say: Statements) -> None:
    """How wide strips and groups of columns are."""
    strips = {
        key: width[512] / width[256]
        for key, width in results.strip_widths().items()
        if {256, 512} <= width.keys()
    }
    with_prefetcher = [1 - v for (m, _), v in strips.items() if m == results.PREFETCHING]
    without = [v - 1 for (m, _), v in strips.items() if m == results.IN_ORDER]
    n.span("stripGain", with_prefetcher, percent)
    n["stripLoss"] = percent(max(without))
    say.check("Wide strips are faster in order with a prefetcher.", min(with_prefetcher) > 0)

    groups = results.group_widths()
    limit = results.tuning("max_rows_of_narrow_group")
    wide = [v for (m, rows), v in groups.items() if rows > limit and "prefetching" in m]
    n["widthGainHigh"] = percent(max(wide) - 1)
    say.check("Above the limit, wide groups are faster on all with a prefetcher.", min(wide) > 1)
    fewer = [v for (_, rows), v in groups.items() if rows < limit]
    n.span("widthFewer", [v - 1 for v in fewer], percent)
    say.check("Below the limit, wide groups are faster on all machines.", min(fewer) > 1)
    without = {r: 1 / v for (m, r), v in groups.items() if m == results.IN_ORDER and r > limit}
    n["widthLoss"] = percent(max(without.values()) - 1)
    say.check(
        "Without a prefetcher both widths are about equally fast up to 1,024 rows, and wide groups "
        "are slower beyond.",
        all(v > 1 if r > 1024 else abs(v - 1) < 0.055 for r, v in without.items()),
    )
    n["widthInOrder"] = percent(groups[results.PREFETCHING, limit] - 1)
    out_of_order = [v for (m, r), v in groups.items() if r == limit and m.startswith("out")]
    n["widthOutOfOrder"] = percent(1 / min(out_of_order) - 1)
    say.check(
        "At the limit, wide groups are faster in order and slower out of order.",
        groups[results.PREFETCHING, limit] > 1 > max(out_of_order),
    )


def verification_numbers(n: Numbers, say: Statements) -> None:
    errors = results.rounding_errors()
    for code, name in (("scalar", "Scalar"), ("engine", "Engine")):
        constant = [e[code] for (kind, _, _), e in errors.items() if kind == "constant"]
        others = [e[code] for (kind, _, _), e in errors.items() if kind != "constant"]
        n["constant" + name] = f"{max(constant):.1f}"
        n["other" + name] = f"{max(others):.1f}"
    draft = results.check_arrays("draft")
    say.check(
        "On a processor with the draft version of V the scalar code runs.",
        draft.cases > 0 and not draft.failed,
    )
    say.check(
        "The scalar code's error for constant lines is much larger than the engine's.",
        float(n["constantScalar"]) > 4 * float(n["constantEngine"]),
    )

    scipy = results.scipy_errors()
    more = [e["engine"] / e["scalar"] - 1 for e in scipy.values()]
    n["scipyWorse"] = word(sum(m > 0 for m in more))
    n["scipyTransforms"] = word(len(more))
    n["scipyWorseBy"] = percent(max(more))
    n["scipyBetterBy"] = percent(-min(more))
    say.check(
        "Of SciPy's transforms only the sine transform of type 3 has a smaller mean error.",
        [k for k, e in scipy.items() if e["engine"] < e["scalar"]] == [("dst", 3)],
    )
    largest = results.scipy_errors("largest_error_1e-7")
    n["scipyLargestMore"] = word(sum(e["engine"] > e["scalar"] for e in largest.values()))
    n["scipyLargestLess"] = word(sum(e["engine"] < e["scalar"] for e in largest.values()))
    by_growth = sorted(largest, key=lambda k: largest[k]["engine"] / largest[k]["scalar"])
    say.check(
        "SciPy's largest error grows most for the cosine transform of type 4, and shrinks most for "
        "the sine transform of type 3.",
        (by_growth[0], by_growth[-1]) == (("dst", 3), ("dct", 4)),
    )
    for transform, name in ((("dct", 4), "Most"), (("dst", 3), "Least")):
        for code in ("scalar", "engine"):
            n[f"scipyLargest{name}{code.title()}"] = f"{largest[transform][code]:.1f}"
    sine = results.scipy_failing_transform()
    n["sineFftw"], n["sineEngine"], n["sineDifference"] = (f"{v:.2f}" for v in sine)
    failed = results.project_tests("scipy").failed
    say.check(
        "Two tests of SciPy fail, test_definition[13-3-float32] and test_roundtrip_scaling.",
        failed == ("test_definition[13-3-float32]", "test_roundtrip_scaling"),
    )
    for project in ("numpy", "torch"):
        tests = results.project_tests(project)
        say.check(f"All FFT tests of {project} pass.", tests.passed == tests.run)

    found = results.mistakes()
    total, harmless = sum(found.values()), found["nothing"]
    n["mistakesAll"] = count(total)
    n["mistakesFound"] = count(total - harmless)
    n["mistakesHarmless"] = word(harmless)
    n["mistakesArrays"] = count(found["arrays"])


def performance_numbers(n: Numbers, say: Statements, cycles: results.Cycles) -> None:
    whole = cycles.group(*results.GROUPS)
    n["callsAll"] = count(len(whole))
    n["callsTotal"] = count(len(cycles.calls))
    n["callsAlone"] = count(len(cycles.group("plan")))
    n["callsNumpy"] = count(len(cycles.group("numpy line", "numpy array")))
    say.check(
        "A call belongs to one of the three libraries or is a transform alone.",
        len(whole) + len(cycles.group("plan")) == len(cycles.calls),
    )
    points = [c.points for c in cycles.group("numpy line")]
    say.check("Single lines have 1 to 65,536 points.", (min(points), max(points)) == (1, 65536))
    means = {g: cycles.means(cycles.group(g)) for g in results.GROUPS}
    n.span("group", [m for group in means.values() for m in group])
    long_registers = [results.core_model(core).vlen == 256 for core in CORES]
    say.check(
        "Every group gains more on the cores with registers of 256 bits.",
        all(
            min(m for m, long in zip(group, long_registers, strict=True) if long)
            > max(m for m, long in zip(group, long_registers, strict=True) if not long)
            for group in means.values()
        ),
    )

    # the assumptions of the estimate
    numpy = cycles.group("numpy line", "numpy array")
    n.span("overlapNumpy", cycles.means(numpy, column="cycles_overlapped"))
    for group in results.GROUPS:
        calls = cycles.group(group)
        cautious = zip(
            cycles.means(calls), cycles.means(calls, column="cycles_overlapped"), strict=True
        )
        say.check(
            f"For {group}, the sum of all costs gives the smaller gain.",
            all(serial < 1.005 * parallel for serial, parallel in cautious),
        )
    discount = 0.4
    n["scalarDiscount"] = percent(discount)
    cheaper = [
        geometric_mean(cycles.ratio_with_scalar_cost(c, core, 1 - discount) for c in calls)
        for calls in map(cycles.group, results.GROUPS)
        for core in CORES
    ]
    n["discountedLow"] = f"{min(cheaper):.1f}"
    say.check("With cheaper scalar instructions the engine is still ahead.", min(cheaper) > 1.05)
    for vlen, name in ((128, "Short"), (256, "Medium"), (512, "Long")):
        n["instructions" + name] = f"{results.kernel_instructions(65536, vlen):.1f}"

    single_line_numbers(n, say, cycles)
    array_numbers(n, say, cycles)
    share_numbers(n, cycles)
    memory_numbers(n, say, cycles)
    compiler_numbers(n, say, cycles)
    architecture_numbers(n, say)
    slower_numbers(n, say, cycles)

    size_numbers(n, say)


def size_numbers(n: Numbers, say: Statements) -> None:
    """NumPy's FFT module of Ubuntu and with the engine, and the time to compile such a module."""
    before, after = map(results.numpy_module_bytes, ("distro", "rvv"))
    n["moduleBefore"], n["moduleAfter"] = count(before), count(after)
    n["moduleGrowth"] = f"{after / before:.1f}"
    before, after = (results.code_size("GCC", "-O2", c).seconds for c in ("scalar", "engine"))
    n["compileBefore"], n["compileAfter"] = f"{before:.1f}", f"{after:.1f}"
    say.check("With the engine the module takes longer to compile.", after > before)


def single_line_numbers(n: Numbers, say: Statements, cycles: results.Cycles) -> None:
    def alone(type_: str, points: int, core: str) -> float:
        return cycles.ratio(Call("plan-c2c", type_, str(points), "0"), core)

    say.check(
        "The gain of a transform alone grows from 16 points on and is largest at 1,024 or 4,096.",
        all(
            alone(t, 16, k) < alone(t, 64, k) < alone(t, 256, k)
            and max(alone(t, n, k) for n in (1024, 4096))
            > max(alone(t, n, k) for n in (256, 16384, 65536))
            for t in ("double", "float")
            for k in CORES
        ),
    )
    n.span("floatMore", [alone("float", 1024, k) / alone("double", 1024, k) for k in CORES])
    shortest = [
        cycles.ratio(Call("numpy-fft", "double", "1,8", "1"), k) - alone("double", 8, k)
        for k in CORES
    ]
    say.check("At 8 points a call with its plan gains more than without.", min(shortest) > 0)

    lines = cycles.group("numpy line")
    primes = [c for c in lines if results.largest_factor(c.points) > 11]
    others = [c for c in lines if c not in primes]
    n["primesHigh"] = f"{max(cycles.ratio(c, core) for c in primes for core in CORES):.1f}"
    say.check(
        "Lengths with large prime factors gain more than the others.",
        all(cycles.mean(primes, core) > cycles.mean(others, core) for core in CORES),
    )
    shares = [
        1 - cycles.get(c, "engine, 16 plans", core) / cycles.get(c, "engine", core)
        for c in lines
        for core in results.TWO_CORES
        if c.points <= 64
    ]
    n.span("planShare", shares, percent)
    real, complex_ = (Call(f"numpy-{f}", "double", "1,1024", "1") for f in ("rfft", "fft"))
    share = [cycles.get(real, "engine", k) / cycles.get(complex_, "engine", k) for k in CORES]
    say.check(
        "A real transform of 1,024 points takes about two thirds of a complex one.",
        min(share) > 0.6 and max(share) < 0.72,
    )


def array_numbers(n: Numbers, say: Statements, cycles: results.Cycles) -> None:
    def ratios(*call: str) -> list[float]:
        return [cycles.ratio(Call(*call), core) for core in CORES]

    columns = ratios("numpy-fft", "double", "1024,64", "0")
    line = ratios("numpy-fft", "double", "1,1024", "1")
    n.span("columnsNumpy", columns)
    say.check(
        "Columns gain more than a line of the same length.",
        all(c > s for c, s in zip(columns, line, strict=True)),
    )
    three = ratios("numpy-fft", "double", "100,64,3", "1")
    n.span("threeLines", three)
    say.check(
        "Lines in groups of three gain less than columns.",
        all(t < c for t, c in zip(three, columns, strict=True)),
    )
    n.span("layer", ratios("torch-r2c", "float", "4,14,14,384", "1,2"))


def share_numbers(n: Numbers, cycles: results.Cycles) -> None:
    """What the engine spends its cycles on, in the calls of the plot."""

    def share(call: Call, core: str, *columns: str) -> float:
        part = sum(cycles.get(call, "engine", core, c) for c in columns)
        return part / cycles.get(call, "engine", core)

    cases = [(c, core) for _, c in results.CALLS_BY_COST for core in results.TWO_CORES]
    n.span("scalarLeft", [share(*x, "scalar_memory", "scalar_other") for x in cases], percent)
    n.span("memoryShare", [share(*x, "vload", "vstore", "scalar_memory") for x in cases], percent)
    n.span("arithmeticShare", [share(*x, "varith") for x in cases], percent)


def memory_numbers(n: Numbers, say: Statements, cycles: results.Cycles) -> None:
    simulation = results.Simulation()
    n["shortInOrder"] = f"{simulation.ratio(results.IN_ORDER, '1,1024'):.1f}"
    n["shortOutOfOrder"] = f"{simulation.ratio(results.OUT_OF_ORDER, '1,1024'):.1f}"
    short_line = Call("numpy-fft", "double", "1,1024", "1")
    for core, name in (("x60", "Xsixty"), ("c920v2", "Cnine")):
        n["short" + name] = f"{cycles.ratio(short_line, core):.1f}"
    lines, columns = ("1,65536", "1,262144"), "1024,256"
    shown = [
        (machine, shape)
        for machine in (results.IN_ORDER, results.PREFETCHING, results.OUT_OF_ORDER)
        for shape in (*lines, columns)
        if simulation.has(machine, shape)
    ]
    gains = [simulation.ratio(*case) for case in shown]
    n.span("simulated", gains)
    say.check("In the simulation long lines and columns are faster.", min(gains) > 1.1)
    n.span("columns", simulation.ratios(columns))
    n.span("longLine", simulation.ratios("1,65536"))
    traffic = [
        simulation.get(*case, "engine", "dram_bytes")
        / simulation.get(*case, "scalar", "dram_bytes")
        for case in shown
    ]
    n.span("traffic", traffic, percent)
    of_lines = [simulation.get(m, s, "engine", "dram_bytes") for m, s in shown if s in lines]
    n.span("longTraffic", of_lines, count)
    for machine, name in (
        (results.HALF_BANDWIDTH, "halfBandwidth"),
        (results.PREFETCHING, "fullBandwidth"),
    ):
        n.span(name, [simulation.ratio(machine, shape) for shape in (*lines, columns)])


def compiler_numbers(n: Numbers, say: Statements, cycles: results.Cycles) -> None:
    groups = [cycles.group(g) for g in (*results.GROUPS, "plan")]
    cores = results.TWO_CORES
    difference = [abs(m - 1) for g in groups for m in cycles.means(g, cores, slow="GCC, engine")]
    n["compilerDifference"] = percent(max(difference))
    compiled = [m for g in groups for m in cycles.means(g, cores, slow="compiler")]
    n.span("compiler", compiled)
    say.check("Compiled upstream code is slower in the mean of each group.", min(compiled) > 1)
    ahead = [r for c in cycles.calls if (r := cycles.ratio(c, "c920v2", slow="compiler")) < 0.995]
    n["compilerAhead"] = word(len(ahead))
    on_x60 = [c for c in cycles.calls if cycles.ratio(c, "x60", slow="compiler") < 0.995]
    n["compilerAheadInOrder"] = word(len(on_x60))
    say.check("On the X60 it is ahead only for a few points.", all(c.points <= 8 for c in on_x60))
    n["compilerAheadBy"] = percent(1 - min(ahead))


def architecture_numbers(n: Numbers, say: Statements) -> None:
    short, middle, long = (("riscv64", f"engine, {vlen} bits") for vlen in (128, 256, 512))
    same_length = (
        (("x86-64", "SSE2"), short),
        (("AArch64", "NEON"), short),
        (("x86-64", "AVX2"), middle),
    )
    times = results.times_the_instructions
    n.span("architecture", [ratio for pair in same_length for ratio in times(*pair)])
    n.span("doubled", times(short, middle) + times(middle, long))
    one_line = [
        times((architecture, "scalar"), (architecture, vectors))[0]
        for architecture, vectors in (("x86-64", "SSE2"), ("AArch64", "NEON"))
    ]
    say.check(
        "SSE2 and NEON change nothing for a single line.",
        all(abs(ratio - 1) < 0.005 for ratio in one_line),
    )


def slower_numbers(n: Numbers, say: Statements, cycles: results.Cycles) -> None:
    slower = results.slower_calls(cycles)
    n["slowerAll"] = count(len(slower))
    alone = [c for c in slower if c.group == "plan"]
    more = [cycles.get(c, "engine", k) - cycles.get(c, "scalar", k) for c in alone for k in CORES]
    n["slowerCycles"] = count(max(more))
    say.check(
        "Transforms with a plan are slower only below 16 points.",
        all(c.points < 16 for c in alone),
    )
    say.check(
        "Whole calls are slower only for very short or odd lines or for three columns.",
        all(
            c.points // c.lines <= 16
            or c.points // c.lines % 2
            or (c.lines == 3 and c.function.startswith("torch"))
            for c in slower
            if c not in alone
        ),
    )
    for name, compiler in (("Clang", ""), ("Gcc", "GCC, ")):
        of = {"slow": f"{compiler}scalar", "fast": f"{compiler}engine"}
        worst = [min(cycles.ratio(c, k, **of) for k in results.TWO_CORES) for c in cycles.calls]
        n[f"slower{name}"] = count(sum(ratio < 0.995 for ratio in worst))
        n[f"slower{name}Worst"] = percent(1 / min(worst) - 1)
    odd = [cycles.ratio(Call("numpy-rfft", "double", "1,225", "1"), core) for core in CORES]
    n["slowerOdd"] = percent(1 / min(odd) - 1)
    say.check(
        "A real line of 225 points is slower on the two cores with registers of 128 bits.",
        [core for core, ratio in zip(CORES, odd, strict=True) if ratio < 0.995]
        == [core for core in CORES if results.core_model(core).vlen == 128],
    )
    one_line = [c for c in slower if c not in alone and c.lines == 1]
    say.check(
        "It is the only call for one line of more than a few points that is slower.",
        [c.shape for c in one_line if c.points > 16] == ["1,225"],
    )
    eight = [cycles.ratio(Call("numpy-fft", "double", "1,8", "1"), core) for core in CORES]
    say.check("A NumPy call for one line gains already at 8 points.", min(eight) > 1.3)


def integration_numbers(n: Numbers, say: Statements) -> None:
    for vlen, name in ((128, "Short"), (256, "Medium"), (512, "Long")):
        calls = results.numpy_instructions(vlen)
        n["ubuntu" + name] = f"{geometric_mean(calls):.1f}"
        say.check(f"All NumPy calls execute less at {vlen} bits.", min(calls) > 1)
    n["ubuntuCalls"] = count(len(results.numpy_instructions(256)))
    control = results.numpy_control()
    n["controlDifference"] = rf"{100 * max(abs(r - 1) for r in control):.1f}\,\%"
    stft = [
        ratios for call, ratios in results.torch_calls().items() if call.startswith("torch.stft")
    ]
    others = [r for r in results.torch_calls().values() if r not in stft]
    say.check(
        "torch.stft gains least of all calls.",
        all(stft[0][core] < min(r[core] for r in others) for core in CORES),
    )


def development_numbers(n: Numbers, say: Statements, cycles: results.Cycles) -> None:
    old = [results.previous_version(core) for core in CORES]
    n.span("oldInstructions", [v.instructions for v in old])
    n.span("oldCycles", [1 / v.cycles for v in old], "{:.2f}".format)
    say.check(
        "Version 1.1 executed fewer instructions than the scalar code and needed more cycles.",
        min(v.instructions for v in old) > 1 > max(v.cycles for v in old),
    )


def numbers(say: Statements) -> Numbers:
    n = Numbers()
    cycles = results.Cycles()
    summary_numbers(n, say, cycles)
    code_numbers(n, say)
    background_numbers(n, say)
    design_numbers(n, say)
    verification_numbers(n, say)
    performance_numbers(n, say, cycles)
    integration_numbers(n, say)
    development_numbers(n, say, cycles)
    return n


# ---- tables ----


def tabular(columns: str, head: Iterable[str], body: Iterable[Iterable[str]]) -> str:
    lines = [rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule"]
    lines += [" & ".join(head) + r"\\", r"\midrule"]
    lines += [" & ".join(row) + r"\\" for row in body]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return HEAD + "\n".join(lines) + "\n"


def cores_table() -> str:
    """The four cores and what the estimates assume about them."""

    def cache(text: str) -> str:
        kib, ways = map(int, text.split(":"))
        name = f"{kib // 1024}~MiB" if kib >= 1024 else f"{kib}~KiB"
        return f"{name}, {ways} ways"

    order = {"x60": "in order"}
    body = []
    for core in CORES:
        model = results.core_model(core)
        name, _, chip = model.name.partition(" (")
        name += f" ({chip}" if chip else ""
        body.append(
            [
                name,
                order.get(core, "out of order"),
                f"{model.vlen} bits",
                cache(model.l1),
                cache(model.l2),
                model.scalar.replace(":", ", "),
            ]
        )
    head = ("core", "execution", r"\vlen", "L1 data cache", "L2 cache", "scalar costs")
    return tabular("llrlll", head, body)


def checks_table() -> str:
    """What was compared with what, and the largest errors."""
    arrays, lines, life, uses = map(results.check_arrays, ("arrays", "lines", "life", "uses"))
    entries = (
        (
            "arrays",
            "scalar code",
            "all public transforms on random arrays: 1 to 4 axes in any order, any distances in "
            "memory, in place, 1 to 8 threads",
            arrays,
        ),
        (
            "long lines",
            r"scalar code; \code{long double}",
            "single lines of up to 524,288 points; tables of sines and cosines",
            lines,
        ),
        (
            "NumPy",
            "NumPy",
            "86 lengths that reach every butterfly and algorithm; arrays of rows",
            results.check_numpy(),
        ),
        (
            "FFTW",
            "FFTW 3.3.10",
            "lines of up to 1,048,576 points, rows, strided data, in place",
            results.check_fftw("engine"),
        ),
        (
            "life cycle",
            "--",
            "every allocation fails once; plans are moved; transforms at the end of threads and "
            "of the program",
            life,
        ),
        (
            "unusual uses",
            "--",
            "one line alone and among others; two copies of the header, and files with different "
            "options, in one program",
            uses,
        ),
    )
    body = []
    for name, reference, content, check in entries:
        if check.failed:
            raise results.MissingResult(f"the check {name} has {check.failed} failures")
        errors = [scientific(e) if e else "--" for e in (check.double, check.float)]
        body.append([name, reference, content, *errors])
    head = ("check", "reference", "what it covers", r"\code{double}", r"\code{float}")
    left = r">{\raggedright\arraybackslash}"
    columns = rf"l{left}p{{2.2cm}}{left}p{{7.6cm}}rr"
    return tabular(columns, head, body)


def projects_table() -> str:
    """The FFT tests of NumPy, SciPy and PyTorch with the engine."""
    all_lengths = "128 to 1,024 bits"
    entries = (
        ("NumPy 2.2.3", r"\code{numpy.fft}", all_lengths, results.project_tests("numpy")),
        (
            "SciPy 1.14.1",
            r"\code{scipy.fft}, \code{scipy.fftpack}, spectra of \code{scipy.signal}",
            all_lengths,
            results.project_tests("scipy"),
        ),
        (
            "PyTorch 2.6.0",
            r"\code{torch.fft}, \code{torch.stft}, \code{torch.istft}",
            all_lengths,
            results.project_tests("torch"),
        ),
        (
            "",
            "the same functions: gradients, compiled code, views",
            "256 bits",
            results.torch_operator_tests(),
        ),
    )
    body = [
        [package, functions, registers, f"{count(tests.passed)} of {count(tests.run)}"]
        for package, functions, registers, tests in entries
    ]
    return tabular("lllr", ("package", "tests of", "registers", "passed"), body)


def compilers_table() -> str:
    """Scalar code and compiled upstream code against the engine, for two compilers."""
    cycles = results.Cycles()
    names = {
        "numpy line": r"\code{numpy.fft}, one line",
        "numpy array": r"\code{numpy.fft}, arrays",
        "torch": r"\code{torch.fft}",
        "scipy": r"\code{scipy.fft}, \code{scipy.fftpack}",
        "plan": "one line, plan made before",
    }
    pairs = (("scalar", "engine"), ("GCC, scalar", "GCC, engine"), ("compiler", "engine"))
    body = [
        [
            name,
            *(
                f"{m:.2f}"
                for slow, fast in pairs
                for m in cycles.means(cycles.group(group), results.TWO_CORES, slow=slow, fast=fast)
            ),
        ]
        for group, name in names.items()
    ]
    head = ["calls"] + [CORES[core] for core in results.TWO_CORES] * len(pairs)
    number = r">{\raggedleft\arraybackslash}p{1.35cm}"
    text = tabular("l" + number * 2 * len(pairs), head, body)
    above = (
        r" & \multicolumn{2}{c}{scalar code, clang} & \multicolumn{2}{c}{scalar code, GCC}"
        r" & \multicolumn{2}{c}{upstream's vectors, clang}\\"
        "\n"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}"
    )
    return text.replace(r"\toprule", "\\toprule\n" + above)


def files_table() -> str:
    """The files of the engine, in the order in which a program reads them."""
    body = [
        [rf"\code{{{latex(p.name)}}}", latex(results.file_purpose(p)), count(lines_of(p))]
        for p in results.engine_files()
    ]
    left = r">{\raggedright\arraybackslash}"
    return tabular(rf"l{left}p{{11.4cm}}r", ("file", "what it is for", "lines"), body)


def latex(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%").replace("#", r"\#")


def lines_of(path: Path) -> int:
    return len(path.read_text().splitlines())


# ---- files ----


def generated() -> dict[str, str]:
    """The contents of all files in tables/, or an exit with the statements that are wrong."""
    say = Statements()
    texts = {
        "numbers.tex": numbers(say).text(),
        "cores.tex": cores_table(),
        "checks.tex": checks_table(),
        "projects.tex": projects_table(),
        "compilers.tex": compilers_table(),
        "files.tex": files_table(),
        "radix4.txt": results.source_of("radix4"),
    }
    if say.wrong:
        raise SystemExit("The results do not support the text:\n  " + "\n  ".join(say.wrong))
    return texts


def report_text() -> str:
    """All LaTeX of the report except the generated files, without comments."""
    files = [results.REPORT / "main.tex", results.REPORT / "style.tex"]
    for directory in ("sections", "diagrams"):
        files += sorted((results.REPORT / directory).glob("*.tex"))
    return "\n".join(re.sub(r"(?<!\\)%.*", "", f.read_text()) for f in files)


def missing_files(text: str) -> list[str]:
    r"""Files that the text names in \file{...} and that are not in the repository.

    A name may contain * for any text. Names of CSV files without a directory are in results/.
    """
    names = [n.replace(r"\_", "_") for n in re.findall(r"\\file\{((?:[^{}\\]|\\_)+)\}", text)]
    missing = []
    for name in dict.fromkeys(names):
        path = name if "/" in name or not name.endswith(".csv") else f"results/{name}"
        if not list(results.ROOT.glob(path.rstrip("/"))):
            missing.append(name)
    return missing


def check(texts: dict[str, str]) -> list[str]:
    """What is wrong with the files as they are."""
    problems = []
    for name, text in texts.items():
        path = TABLES / name
        if not path.exists() or path.read_text() != text:
            problems.append(f"tables/{name} is out of date: run tools/make_tables.py")
    text = report_text()
    used = set(re.findall(r"\\([A-Za-z]+)", text))
    macros = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", texts["numbers.tex"])
    problems += [f"no text uses \\{name}" for name in macros if name not in used]
    problems += [f"{name} does not exist" for name in missing_files(text)]
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; fail if a file is out of date, if no text uses one of the numbers, "
        "or if the text names a file that does not exist",
    )
    args = parser.parse_args()
    texts = generated()
    if args.check:
        problems = check(texts)
        print("\n".join(problems) or "tables/ is up to date")
        return 1 if problems else 0
    TABLES.mkdir(exist_ok=True)
    for name, text in texts.items():
        Path(TABLES, name).write_text(text)
        print(f"tables/{name}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except results.MissingResult as e:
        sys.exit(f"make_tables.py: {e}")
