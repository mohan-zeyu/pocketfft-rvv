#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Draw the plots of the report from the result files of the working tree.

Each function below makes one file in figures/. The diagrams are TikZ code in diagrams/.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import results
from results import CORES, Call

FIGURES = results.REPORT / "figures"

# what the axis of every plot with ratios says
AXIS_LABEL = "times as fast as the scalar code (estimated cycles, logarithmic scale)"


def core_titles() -> dict[str, str]:
    """The heading of the panel of a core: its name, and the length of its registers."""
    return {k: f"{name}, {results.core_model(k).vlen} bits" for k, name in CORES.items()}


def log_axis(ax: Axes, limits: tuple[float, float], ticks: Sequence[float]) -> None:
    """A horizontal axis for ratios. Of more than three ticks every second one has a label."""
    labelled = ticks[::2] if len(ticks) > 3 else ticks

    def label(value: float, _: int) -> str:
        return style.ratio(value) if value in labelled else ""

    ax.set_xscale("log", base=2)
    ax.set_xlim(limits)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(label))
    ax.grid(False, axis="y")


def legend_above(fig: Figure, handles: Sequence, labels: Sequence[str]) -> None:
    """One legend in a row above all panels."""
    fig.legend(
        handles,
        labels,
        ncols=len(labels),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        columnspacing=1.8,
        handletextpad=0.5,
    )


def core_panels(
    labels: Sequence[str],
    ratios: Sequence[Sequence[float]],
    *,
    height: float,
    limits: tuple[float, float],
    ticks: Sequence[float],
    gaps: Sequence[int] = (),
    left: float = 0.33,
) -> Figure:
    """One row per call and one panel per core, with bars that begin at 1, the scalar code.

    ratios: for each row one number per core. gaps: rows with a space above them.
    """
    y = np.arange(len(labels), dtype=float)
    for row in gaps:
        y[row:] += 0.55
    fig, axes = plt.subplots(1, len(CORES), figsize=(style.TEXT_WIDTH, height), sharey=True)
    fig.subplots_adjust(left=left, right=0.995, top=1 - 0.24 / height, bottom=0.42 / height)
    fig.subplots_adjust(wspace=0.09)
    for i, (ax, title) in enumerate(zip(axes, core_titles().values(), strict=True)):
        values = np.array([row[i] for row in ratios])
        colours = [style.ENGINE if v >= 1 else style.SLOWER for v in values]
        ax.barh(y, values - 1, left=1, height=0.62, color=colours)
        for position, value in zip(y, values, strict=True):
            ax.annotate(
                f"{value:.2f}" if value < 10 else f"{value:.1f}",
                (max(value, 1), position),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.8,
                color=style.INK,
            )
        ax.axvline(1, color=style.INK2, linewidth=0.8)
        ax.set_title(title, pad=4)
        log_axis(ax, limits, ticks)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, map(style.with_times, labels), color=style.INK)
    axes[0].set_ylim(y[-1] + 0.6, -0.6)
    fig.supxlabel(AXIS_LABEL, fontsize=7.5, color=style.INK2, x=(1 + left) / 2, y=0.02)
    return fig


# ---- the figures, in the order of the report ----


def typical_calls() -> Figure:
    """Nine calls that programs make, on four cores."""
    cycles = results.Cycles()
    return core_panels(
        [label for label, _ in results.TYPICAL_CALLS],
        [[cycles.ratio(call, core) for core in CORES] for _, call in results.TYPICAL_CALLS],
        height=2.75,
        limits=(0.96, 34),
        ticks=(1, 2, 4, 8, 16),
        gaps=(6, 8),
        left=0.345,
    )


def instruction_costs() -> Figure:
    """Segment and strided accesses against plain ones with the same amount of data."""
    kinds = (
        ("one segment load\n/ two plain loads", "vlseg2e64.v", "vle64.v", 2),
        ("one segment store\n/ two plain stores", "vsseg2e64.v", "vse64.v", 2),
        ("one strided load\n/ one plain load", "vlse64.v", "vle64.v", 1),
        ("one strided store\n/ one plain store", "vsse64.v", "vse64.v", 1),
    )
    fig, axes = plt.subplots(1, 4, figsize=(style.TEXT_WIDTH, 1.75), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.78, bottom=0.12, wspace=0.09)
    for ax, (title, special, plain, count) in zip(axes, kinds, strict=True):
        ratios = [
            results.costs(core)[special]["e64m1"] / (count * results.costs(core)[plain]["e64m1"])
            for core in CORES
        ]
        x = np.arange(len(CORES))
        ax.bar(x, ratios, width=0.6, color=style.COST)
        for position, ratio in zip(x, ratios, strict=True):
            ax.annotate(
                f"{ratio:.1f}",
                (position, ratio),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
        ax.axhline(1, color=style.INK2, linewidth=0.8, dashes=(5, 3))
        ax.set_xticks(x, CORES.values())
        ax.set_title(title, fontsize=7.5, pad=5)
        ax.set_ylim(0, 4)
        ax.yaxis.set_major_locator(FixedLocator(range(5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: style.ratio(v)))
        ax.grid(False, axis="x")
        ax.spines["left"].set_visible(False)
    return fig


def plot_largest_errors(ax: Axes) -> None:
    """The engine's largest error over the scalar code's, for each transform, input and type."""
    for (kind, _, _), error in results.rounding_errors().items():
        constant = kind == "constant"
        ax.plot(
            error["scalar"],
            error["engine"],
            "o",
            color=style.COST if constant else "white",
            markeredgecolor="white" if constant else style.INK2,
            markeredgewidth=0.6 if constant else 0.8,
            markersize=5.2 if constant else 4.2,
            zorder=3 if constant else 2,
        )
    limits = (1, 24)
    ax.plot(limits, limits, color=style.INK2, linewidth=0.8, dashes=(5, 3), zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator((1, 2, 4, 8, 16)))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_title("(a) Largest rms error, in units of epsilon")
    ax.set_xlabel("scalar code")
    ax.set_ylabel("engine")
    ax.text(8.2, 9.6, "equal", rotation=45, fontsize=7, color=style.INK2, ha="center")
    ax.text(9.5, 1.38, "constant lines", fontsize=7.2, ha="center")
    ax.text(1.12, 3.35, "random and\nsimilar numbers,\nimpulses", fontsize=7.2, va="bottom")


def plot_scipy_errors(ax: Axes) -> None:
    """The mean errors of SciPy's cosine and sine transforms with both versions."""
    names = {"dct": "cosine", "dst": "sine"}
    errors = results.scipy_errors()
    y = np.arange(len(errors))
    for position, error in zip(y, errors.values(), strict=True):
        a, b = error["scalar"], error["engine"]
        ax.plot((a, b), (position, position), color=style.AXIS, linewidth=1.4, zorder=1)
        ax.plot(a, position, "o", color=style.SCALAR, markersize=6, zorder=2)
        ax.plot(b, position, "o", color=style.ENGINE, markersize=6, zorder=2)
    ax.set_yticks(y, [f"{names[kind]}, type {number}" for kind, number in errors])
    ax.set_ylim(len(errors) - 0.4, -1.1)
    ax.set_xlim(0, 1)
    ax.grid(False, axis="y")
    ax.set_title("(b) Mean error in SciPy, float32")
    ax.set_xlabel("in units of 10⁻⁷ of the largest result")
    first = next(iter(errors.values()))
    ax.annotate("scalar code", (first["scalar"], -0.35), fontsize=7, ha="right", va="bottom")
    ax.annotate("engine", (first["engine"], -0.35), fontsize=7, ha="left", va="bottom")


def rounding_errors() -> Figure:
    """Largest errors of the engine against those of the scalar code; SciPy's transforms."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.5))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.17, wspace=0.42)
    plot_largest_errors(left)
    plot_scipy_errors(right)
    return fig


GROUP_NAMES = {
    "numpy line": "numpy.fft, one line",
    "numpy array": "numpy.fft, arrays",
    "torch": "torch.fft",
    "scipy": "scipy.fft, scipy.fftpack",
}


def all_calls() -> Figure:
    """Every call that was estimated, in four groups, with the geometric means."""
    cycles = results.Cycles()
    fig, axes = plt.subplots(1, 4, figsize=(style.TEXT_WIDTH, 2.3), sharey=True)
    fig.subplots_adjust(left=0.185, right=0.995, top=0.895, bottom=0.185, wspace=0.09)
    random = np.random.default_rng(1)
    for ax, (core, title) in zip(axes, core_titles().items(), strict=True):
        for position, group in enumerate(results.GROUPS):
            calls = cycles.group(group)
            values = [cycles.ratio(c, core) for c in calls]
            jitter = random.uniform(-0.15, 0.15, len(values))
            ax.plot(
                values,
                position + jitter,
                "o",
                color=style.ENGINE,
                alpha=0.45,
                markersize=3.4,
                markeredgewidth=0,
            )
            mean = cycles.mean(calls, core)
            ax.plot((mean, mean), (position - 0.24, position + 0.24), color=style.INK)
            ax.annotate(
                f"{mean:.1f}",
                (mean, position - 0.25),
                xytext=(0, 1),
                textcoords="offset points",
                ha="center",
                fontsize=7.2,
                fontweight="semibold",
            )
        ax.axvline(1, color=style.INK2, linewidth=0.8)
        ax.set_title(title, pad=4)
        log_axis(ax, (0.7, 20), (1, 2, 4, 8, 16))
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(results.GROUPS)), [GROUP_NAMES[g] for g in results.GROUPS])
    axes[0].tick_params(axis="y", labelcolor=style.INK)
    axes[0].set_ylim(len(results.GROUPS) - 0.55, -0.75)
    fig.supxlabel(AXIS_LABEL, fontsize=7.5, color=style.INK2, x=0.59, y=0.01)
    return fig


def speed_by_length() -> Figure:
    """One complex line of 8 to 262,144 points: a whole NumPy call, and the transform alone."""
    cycles = results.Cycles()
    curves = {
        "float, transform alone": ("plan-c2c", "float", style.ENGINE, "-"),
        "double, transform alone": ("plan-c2c", "double", style.COST, "-"),
        "double, a NumPy call that makes its plan": ("numpy-fft", "double", style.COST, "--"),
    }
    fig, axes = plt.subplots(1, 4, figsize=(style.TEXT_WIDTH, 2.15), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.8, bottom=0.19, wspace=0.09)
    for ax, (core, title) in zip(axes, core_titles().items(), strict=True):
        for label, (function, type_, colour, line) in curves.items():
            calls = [
                c
                for c in cycles.calls
                if (c.function, c.type) == (function, type_)
                and c.lines == 1
                and c.points >= 8
                and c.points.bit_count() == 1
            ]
            calls.sort(key=lambda c: c.points)
            ax.plot(
                [c.points for c in calls],
                [cycles.ratio(c, core) for c in calls],
                color=colour,
                linestyle=line,
                linewidth=1.4,
                marker="o",
                markersize=3.6,
                markeredgecolor="white",
                markeredgewidth=0.5,
                label=label,
            )
        ax.axhline(1, color=style.INK2, linewidth=0.8)
        ax.set_title(title, pad=4)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xlim(5.6, 380000)
        ax.set_ylim(0.62, 6)
        ax.xaxis.set_major_locator(FixedLocator((16, 256, 4096, 65536)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_major_locator(FixedLocator((1, 2, 4)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: style.ratio(v)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.spines["left"].set_visible(False)
    legend_above(fig, *axes[0].get_legend_handles_labels())
    fig.supxlabel("points of the line", fontsize=7.5, color=style.INK2, x=0.52, y=0.01)
    return fig


def where_cycles_go() -> Figure:
    """Cycles per point by kind of instruction: scalar code and engine, on two cores."""
    cycles = results.Cycles()
    calls = results.CALLS_BY_COST
    parts = {
        "vload": "vector loads",
        "vstore": "vector stores",
        "varith": "vector arithmetic",
        "scalar_memory": "scalar loads and stores",
        "scalar_other": "other scalar instructions",
    }
    fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 3.1), sharey=True)
    fig.subplots_adjust(left=0.185, right=0.97, top=0.85, bottom=0.115, wspace=0.09)
    titles = core_titles()
    for ax, core in zip(axes, results.TWO_CORES, strict=True):
        for position, (_, call) in enumerate(calls):
            for offset, code in ((-0.2, "scalar"), (0.2, "engine")):
                start = 0.0
                for column, colour in zip(parts, style.PARTS, strict=True):
                    width = cycles.get(call, code, core, column) / call.points
                    ax.barh(
                        position + offset,
                        width,
                        left=start,
                        height=0.34,
                        color=colour,
                        edgecolor="white",
                        linewidth=0.5,
                    )
                    start += width
                words = {"scalar": "  scalar code", "engine": "  engine"}[code]
                ax.annotate(
                    f"{start:.0f}" + (words if ax is axes[0] and position == 1 else ""),
                    (start, position + offset),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7,
                )
        ax.set_title(titles[core], pad=4)
        ax.grid(False, axis="y")
        ax.set_xlabel("estimated cycles per point")
        ax.spines["left"].set_visible(False)
        ax.set_xlim(left=0, right=1.14 * ax.dataLim.x1)
    labels = [style.with_times(label) for label, _ in calls]
    axes[0].set_yticks(range(len(calls)), labels, color=style.INK)
    axes[0].set_ylim(len(calls) - 0.5, -0.5)
    keys = [plt.Rectangle((0, 0), 1, 1, color=c) for c in style.PARTS]
    legend_above(fig, keys, parts.values())
    return fig


def memory_bound_calls() -> Figure:
    """Timing simulation with caches and DRAM: cycles and bytes per point."""
    simulation = results.Simulation()
    cases = {
        "1,4096": "4,096 points",
        "1,65536": "65,536 points",
        "1,262144": "262,144 points",
        "1024,256": "columns of 1,024 x 256",
    }
    machines = {
        results.IN_ORDER: "In order",
        results.PREFETCHING: "In order, with prefetching",
        results.OUT_OF_ORDER: "Out of order, with prefetching",
    }
    fig, axes = plt.subplots(2, 3, figsize=(style.TEXT_WIDTH, 3.7), sharey=True)
    fig.subplots_adjust(left=0.175, right=0.995, top=0.945, bottom=0.1, wspace=0.09, hspace=0.36)
    for column, (machine, title) in enumerate(machines.items()):
        for row, measure in enumerate(("cycles", "dram_bytes")):
            ax = axes[row, column]
            for position, shape in enumerate(cases):
                if not simulation.has(machine, shape):
                    note = "scalar code not simulated"
                    ax.text(0.02, position, note, va="center", fontsize=7, color=style.INK2)
                    continue
                scalar = simulation.get(machine, shape, "scalar", measure)
                engine = simulation.get(machine, shape, "engine", measure)
                ax.barh(position - 0.19, scalar, height=0.3, color=style.SCALAR)
                ax.barh(position + 0.19, engine, height=0.3, color=style.ENGINE)
                if measure == "cycles":
                    note = f"{scalar / engine:.1f}{style.TIMES} as fast"
                else:
                    note = f"{engine / scalar:.0%}" if scalar > 1 else "in the L2 cache"
                ax.annotate(
                    note,
                    (engine, position + 0.19),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7,
                )
            ax.set_xlim(left=0, right=1.16 * ax.dataLim.x1)
            ax.grid(False, axis="y")
            ax.spines["left"].set_visible(False)
        axes[0, column].set_title(title, pad=4)
        axes[0, column].set_xlabel("cycles per point", labelpad=2)
        axes[1, column].set_xlabel("bytes from and to DRAM per point", labelpad=2)
    labels = [style.with_times(label) for label in cases.values()]
    axes[0, 0].set_yticks(range(len(cases)), labels, color=style.INK)
    axes[0, 0].set_ylim(len(cases) - 0.45, -0.55)
    axes[1, 0].tick_params(axis="y", labelcolor=style.INK)
    axes[0, 0].annotate(
        "scalar code",
        (simulation.get(results.IN_ORDER, "1,4096", "scalar"), -0.19),
        xytext=(3, 0),
        textcoords="offset points",
        va="center",
        fontsize=7,
    )
    return fig


def other_architectures() -> Figure:
    """Upstream's vector code on x86-64 and AArch64 against the engine: executed instructions."""
    panels = {
        128: {("x86-64", "SSE2"): "o", ("AArch64", "NEON"): "D"},
        256: {("x86-64", "AVX2"): "s"},
    }
    fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 1.75), sharey=True)
    fig.subplots_adjust(left=0.33, right=0.995, top=0.78, bottom=0.22, wspace=0.09)
    names = [style.with_times(label) for label, _ in results.CALLS_ON_ARCHITECTURES]
    y = range(len(names))
    handles = []
    for ax, (vlen, codes) in zip(axes, panels.items(), strict=True):
        ax.axvline(1, color=style.ENGINE, linewidth=2)
        for code, marker in codes.items():
            ratios = results.times_the_instructions(code, ("riscv64", f"engine, {vlen} bits"))
            look = {"color": style.INK2, "markersize": 5.4, "markeredgecolor": "white"}
            handles += ax.plot(ratios, y, marker, label="{1} ({0})".format(*code), **look)
            for place in zip(ratios, y, strict=True):
                ax.annotate(
                    f"{place[0]:.1f}",
                    place,
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=6.8,
                    color=style.INK,
                )
        ax.set_title(f"Registers of {vlen} bits", pad=4)
        log_axis(ax, (0.93, 3.4), (1, 1.5, 2, 3))
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, names, color=style.INK)
    axes[0].set_ylim(len(names) - 0.4, -0.6)
    handles.insert(0, Line2D([], [], color=style.ENGINE, linewidth=2, label="the engine (RVV)"))
    legend_above(fig, handles, [h.get_label() for h in handles])
    label = "times the instructions of the engine (logarithmic scale)"
    fig.supxlabel(label, fontsize=7.5, color=style.INK2, x=0.665, y=0.02)
    return fig


def slower_label(call: Call) -> str:
    """What a call that is not faster does, for a reader of the plot."""
    lines, points = call.shape.split(",") if "," in call.shape else ("1", call.shape)
    if call.function.startswith("plan"):
        name = {"plan-c2c": "fft", "plan-r2c": "rfft"}[call.function]
        return f"{name} of {points} points, plan made before"
    name = {
        "numpy-fft": "numpy.fft.fft",
        "numpy-rfft": "numpy.fft.rfft",
        "torch-c2c": "torch.fft.fft",
        "torch-r2c": "torch.fft.rfft",
        "dct2": "scipy.fft.dct",
        "fftpack": "scipy.fftpack.rfft",
    }.get(call.function, call.function)
    if call.axes == "0":
        return f"{name}, {points} columns of {lines} points" + ", float64" * (call.type == "double")
    plural = "" if points == "1" else "s"
    count = "one line" if lines == "1" else f"{lines} rows"
    return f"{name}, {count} of {points} point{plural}"


def slower_calls() -> Figure:
    """Every call that takes more cycles than the scalar code on at least one core."""
    cycles = results.Cycles()
    slower = results.slower_calls(cycles)
    slower.sort(key=lambda c: (c.group == "plan", c.group != "numpy line", c.group == "torch"))
    first_alone = [c.group for c in slower].index("plan")
    return core_panels(
        [slower_label(c) for c in slower],
        [[round(cycles.ratio(c, core), 2) for core in CORES] for c in slower],
        height=3.05,
        limits=(0.62, 2.2),
        ticks=(0.7, 1, 1.4),
        gaps=(first_alone,),
        left=0.37,
    )


def torch_from_python() -> Figure:
    """Six calls from Python in Ubuntu's PyTorch, with the extension and without it."""
    calls = results.torch_calls()
    return core_panels(
        [c.replace(", complex64", "").replace(", float32", "") for c in calls],
        [[ratios[core] for core in CORES] for ratios in calls.values()],
        height=1.95,
        limits=(0.96, 34),
        ticks=(1, 2, 4, 8, 16),
        left=0.395,
    )


def previous_version() -> Figure:
    """Version 1.1 and the present engine: fewer instructions are not fewer cycles."""
    cycles = results.Cycles()
    calls = cycles.group("numpy line", "numpy array")
    # The number of instructions depends on the length of the registers only.
    panels = (
        ("instructions", "(a) Instructions", {"x60": "256 bits", "c920v2": "128 bits"}),
        ("cycles", "(b) Estimated cycles", CORES),
    )
    widths = [len(groups) + 0.35 for _, _, groups in panels]
    fig, axes = plt.subplots(
        1, 2, figsize=(style.TEXT_WIDTH, 1.95), sharey=True, width_ratios=widths
    )
    fig.subplots_adjust(left=0.045, right=0.995, top=0.8, bottom=0.11, wspace=0.06)
    for ax, (measure, title, groups) in zip(axes, panels, strict=True):
        x = np.arange(len(groups))
        old = [getattr(results.previous_version(core), measure) for core in groups]
        new = [cycles.mean(calls, core, column=measure) for core in groups]
        versions = ((-0.19, old, style.OLDER, style.INK), (0.19, new, style.ENGINE, "white"))
        for offset, values, colour, ink in versions:
            ax.bar(x + offset, values, width=0.36, color=colour)
            for position, value in zip(x + offset, values, strict=True):
                ax.annotate(
                    f"{value:.2f}",
                    (position, value),
                    xytext=(0, -3),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=7.2,
                    color=ink,
                )
        ax.axhline(1, color=style.INK, linewidth=0.8, dashes=(5, 3))
        ax.set_title(title, pad=4)
        ax.set_xticks(x, groups.values())
        ax.set_xlim(-0.5, len(groups) - 0.15)
        ax.set_ylim(0, 3.1)
        ax.yaxis.set_major_locator(FixedLocator(range(4)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: style.ratio(v)))
        ax.grid(False, axis="x")
        ax.spines["left"].set_visible(False)
    axes[1].text(3.44, 1, "scalar\ncode", va="center", fontsize=7, backgroundcolor="white")
    keys = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (style.OLDER, style.ENGINE)]
    legend_above(fig, keys, ["version 1.1", "this engine"])
    return fig


FIGURE_MAKERS: dict[str, Callable[[], Figure]] = {
    f.__name__: f
    for f in (
        typical_calls,
        instruction_costs,
        rounding_errors,
        all_calls,
        speed_by_length,
        where_cycles_go,
        memory_bound_calls,
        other_architectures,
        slower_calls,
        torch_from_python,
        previous_version,
    )
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("figure", nargs="*", help="names of figures (default: all)")
    parser.add_argument("--directory", type=Path, default=FIGURES, help="where the files go")
    args = parser.parse_args()
    unknown = set(args.figure) - set(FIGURE_MAKERS)
    if unknown:
        parser.error(
            f"no figure {', '.join(sorted(unknown))}; there are: {', '.join(FIGURE_MAKERS)}"
        )
    args.directory.mkdir(parents=True, exist_ok=True)
    for name in args.figure or FIGURE_MAKERS:
        figure = FIGURE_MAKERS[name]()
        # without a date, so that the same results give the same file
        figure.savefig(args.directory / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(figure)
        print(f"figures/{name}.pdf")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except results.MissingResult as e:
        sys.exit(f"make_figures.py: {e}")
