# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""The checks that run test programs in the situations of tests/situations.txt."""

import re
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import toolchain
from check import Check, Options, Outcome, Task, only_wanted
from programs import Program
from situations import Situation, native_situations_of, require_fftw, situations_of
from toolchain import BUILD, Missing, Run

SITUATION = ("build", "cpu", "special", "code")
ERRORS = ("worst_double", "worst_float")
HOUR = 3600

# ---- the last line of a test program -------------------------------------------------------------

SUMMARY = re.compile(
    r"^SUMMARY checks=(\d+) failed=(\d+) double=(\S+) float=(\S+) code=(\w+)$", re.MULTILINE
)


@dataclass(frozen=True)
class Summary:
    """What class results in tests/common.h prints at the end."""

    checks: int
    failed: int
    double: str  # largest error, or nothing if none was measured
    float: str
    code: str  # engine or scalar

    def __str__(self) -> str:
        errors = [f"{e} ({t})" for t, e in (("double", self.double), ("float", self.float)) if e]
        measured = f", largest error {', '.join(errors)}" if errors else ""
        return f"{self.checks:,} checks{measured}, code: {self.code}"


def summary_of(output: str) -> Summary | None:
    match = SUMMARY.search(output)
    if not match:
        return None
    checks, failed, *errors, code = match.groups()
    return Summary(int(checks), int(failed), *("" if e == "-" else e for e in errors), code)


def problems_of(run: Run, summary: Summary | None, expected_code: str) -> list[str]:
    """What is wrong with a run, whatever the program is."""
    said = [line for line in run.output.splitlines() if line.startswith("FAILED")]
    if summary is None:
        last_line = f": {run.last_line()}" if run.last_line() else ""
        return [f"exit status {run.status} and no summary{last_line}", *said]
    if summary.failed or run.status:
        return said or [f"exit status {run.status}, {summary.failed} checks failed"]
    if summary.checks == 0:
        return ["nothing was checked"]
    if expected_code and summary.code != expected_code:
        return [f"the code that ran is {summary.code} instead of {expected_code}"]
    return []


# ---- checks --------------------------------------------------------------------------------------


class ProgramCheck(Check):
    """Runs its programs in all situations that the table has for it."""

    has_native_form = True
    header = ("program", *SITUATION, "cases", "failed", *ERRORS)

    def situations(self, options: Options) -> list[Situation]:
        find = native_situations_of if options.native else situations_of
        return find(self.name, options.quick)

    def require(self, options: Options) -> None:
        if not options.native:
            toolchain.find("qemu-riscv64")

    def missing(self, situation: Situation, options: Options) -> str:
        """Why a situation is left out: on a RISC-V machine one of the two compilers is enough."""
        if options.native:
            try:
                toolchain.compiler(situation.build)
            except Missing as e:
                return str(e)
        return ""

    def programs(self, options: Options) -> list[Program]:
        wanted = [s for s in self.situations(options) if str(s) in self.tasks(options)]
        return [s.executable for s in wanted if not self.missing(s, options)]

    def tasks(self, options: Options) -> dict[str, Task]:
        numbered = enumerate(self.situations(options))
        return only_wanted(
            {str(s): partial(self.execute, s, options, i) for i, s in numbered}, options
        )

    def arguments(self, situation: Situation, options: Options, number: int) -> list[object]:
        """What the program gets. number: that of the situation, whichever of them are wanted."""
        raise NotImplementedError

    def execute(self, situation: Situation, options: Options, number: int) -> Outcome:
        if reason := self.missing(situation, options):
            return Outcome(left_out=reason)
        command = situation.command(*self.arguments(situation, options, number))
        run = toolchain.run(command, timeout=2 * HOUR)
        if unknown := re.search(r"Property '[\w.-]*\.(\w+)' not found", run.errors):
            return Outcome(left_out=f"this QEMU does not know {unknown[1]}")
        summary = summary_of(run.output)
        outcome = Outcome(run=run, problems=problems_of(run, summary, situation.expected_code))
        if summary:
            outcome.summary = str(summary)
            if situation.has_engine and summary.code == "scalar" and options.native:
                outcome.note = "the engine was not used, see docs/hardware-run-guide.md, section 5"
            self.examine(situation, options, summary, outcome)
        return outcome

    def examine(
        self, situation: Situation, options: Options, summary: Summary, outcome: Outcome
    ) -> None:
        """Add the rows for the result file, and problems that only this check can see."""
        s, found = situation, summary
        where = [s.program, s.build, s.cpu, s.special, found.code]
        outcome.rows = [[*where, found.checks, found.failed, found.double, found.float]]


class AgainstNumpy(ProgramCheck):
    """Transforms by tests/dump.cpp, compared with those of NumPy on this machine."""

    header = (*SITUATION, "kind", "cases", "failed", *ERRORS)

    def shapes(self, options: Options) -> list[tuple[int, int]]:
        """(lines, points)"""
        raise NotImplementedError

    def require(self, options: Options) -> None:
        super().require(options)
        import numpy_comparison  # noqa: F401  only here, so that other checks do without NumPy

    def file_of(self, situation: Situation) -> Path:
        return BUILD / "dumps" / f"{self.name} {situation}.bin".replace(" ", "-")

    def arguments(self, situation: Situation, options: Options, number: int) -> list[object]:
        return [self.file_of(situation), *(f"{lines}x{n}" for lines, n in self.shapes(options))]

    def execute(self, situation: Situation, options: Options, number: int) -> Outcome:
        file = self.file_of(situation)
        file.parent.mkdir(parents=True, exist_ok=True)
        try:
            return super().execute(situation, options, number)
        finally:
            file.unlink(missing_ok=True)

    def examine(
        self, situation: Situation, options: Options, summary: Summary, outcome: Outcome
    ) -> None:
        import numpy_comparison

        kinds, problems = numpy_comparison.compare(self.file_of(situation), self.shapes(options))
        outcome.problems += problems
        where = [situation.build, situation.cpu, situation.special, summary.code]
        outcome.rows = [
            [*where, kind, found.cases, found.failed, *found.worst_errors()]
            for kind, found in kinds.items()
        ]
        outcome.summary = numpy_comparison.in_words(kinds.values()) + f", code: {summary.code}"


class SingleLines(AgainstNumpy):
    name = "numpy"
    about = "single lines, of lengths that reach every kind of pass, against NumPy"
    results = "check_numpy.csv"

    # powers of 2; factors 3 and 5; 7 and 11; larger ones, which have no butterfly of their own; and
    # primes for Bluestein's algorithm; all of them with short and with long inner loops
    QUICK = (
        *(7, 16, 21, 49, 77, 100, 121, 143, 169, 343, 441, 1000, 1001, 1024, 1331, 2401, 4099),
        *(4199, 4410, 44100),
    )
    ALL = (
        *(5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 30, 32),
        *(33, 34, 35, 36, 44, 49, 55, 56, 60, 64, 68, 77, 88, 91, 98, 100, 112, 121, 128, 136, 143),
        *(147, 169, 176, 187, 221, 224, 272, 289, 343, 352, 441, 448, 539, 544, 704, 847, 896),
        *(1000, 1001, 1009, 1024, 1088, 1183, 1331, 2003, 2197, 2401, 3087, 3993, 4096, 4099),
        *(4199, 4410, 6007, 6591, 9317, 9973, 12007, 14641, 16807, 30030, 44100),
    )

    def shapes(self, options: Options) -> list[tuple[int, int]]:
        return [(1, n) for n in (self.QUICK if options.quick else self.ALL)]


class Rows(AgainstNumpy):
    name = "rows"
    about = "many lines in one call, one after the other in memory, against NumPy"
    results = "check_rows.csv"

    def shapes(self, options: Options) -> list[tuple[int, int]]:
        return [(8, 4096), (64, 1000), (64, 1024), (512, 256), (64, 4410), (5, 1024)]


# For long_check: lines that are transformed as a matrix, and some below that. They depend on the
# length of a vector register, because all of them everywhere would take too long.
LONG_LINES = {
    128: (8192, 8195, 8200, 13312, 16384, 28125, 65536),
    256: (8192, 15360, 16384, 19683, 32768, 32805, 40960, 524288),
    512: (8748, 10000, 12288, 17303, 21952),
    1024: (9240, 10007, 16000, 20014, 65536, 100000),
}


class Arrays(ProgramCheck):
    name = "arrays"
    about = (
        "random shapes, axes and layouts, long lines, unusual uses of the header and memory that "
        "runs out, against the scalar code"
    )
    results = "check_arrays.csv"

    def arguments(self, situation: Situation, options: Options, number: int) -> list[object]:
        if situation.program == "nd_check":
            cases = options.cases or (120 if options.quick else 1000)
            if situation.vlen == 0:  # the scalar code is not what this looks for
                cases //= 4
            return [cases, options.seed + number]
        if situation.program == "long_check":
            every = dict.fromkeys(n for some in LONG_LINES.values() for n in some)
            return list(LONG_LINES.get(situation.vlen, every))
        return []


class Rounding(ProgramCheck):
    name = "rounding"
    about = "rounding errors for inputs that are hard on sums, in units of epsilon"
    results = "check_rounding.csv"
    header = ("build", "cpu", "code", "type", "lines", "transform", "input", "worst_eps", "n")

    LIMIT = 4  # epsilon; the scalar code has up to 18.5, and is measured but not judged
    QUICK = (1, 2, 13, 23, 47, 61, 97, 127, 179, 199, 239, 251, 254, 478)
    PRIMES = tuple(p for p in range(3, 258) if all(p % q for q in range(2, p)))
    MIXED = (
        *(72, 81, 90, 96, 100, 105, 121, 125, 128, 143, 144, 150, 169, 180, 192, 200, 209, 225),
        *(240, 243, 250, 256, 289, 300, 320, 361, 375, 384, 400, 437, 480, 500, 512, 600, 625),
        *(640, 667, 729, 768, 899, 1000),
    )
    LONG_WITH_LARGE_FACTOR = (1203, 1329, 2305, 2933, 3409, 3987, 5401, 6010)

    def arguments(self, situation: Situation, options: Options, number: int) -> list[object]:
        limit = "inf" if situation.expected_code == "scalar" else self.LIMIT
        if options.quick:
            return [limit, *self.QUICK]
        doubled = (2 * p for p in self.PRIMES if p > 31)
        lengths = {*range(1, 65), *self.PRIMES, *doubled, *self.MIXED, *self.LONG_WITH_LARGE_FACTOR}
        return [limit, *sorted(lengths)]

    def examine(
        self, situation: Situation, options: Options, summary: Summary, outcome: Outcome
    ) -> None:
        lines = [line.split(",") for line in outcome.run.output.splitlines()]
        rows = [line for line in lines if line[0] in ("double", "float")]
        outcome.rows = [[situation.build, situation.cpu, summary.code, *row] for row in rows]
        if not rows:
            outcome.problems.append("no errors in the output")
            return
        worst = max(float(eps) for *_, eps, _ in rows)
        outcome.summary = f"{len(rows)} kinds, largest error {worst:.2f} epsilon, {summary.code}"


class Fftw(ProgramCheck):
    name = "fftw"
    about = "lines up to 2^20 points (quick: 2^12), rows, strides and in place, against FFTW 3"
    results = "check_fftw.csv"
    header = (*SITUATION, "cases", "longest", "failed", *ERRORS)

    def longest(self, options: Options) -> int:
        return 1 << (12 if options.quick else 20)

    def require(self, options: Options) -> None:
        super().require(options)
        require_fftw()

    def arguments(self, situation: Situation, options: Options, number: int) -> list[object]:
        return [self.longest(options)]

    def examine(
        self, situation: Situation, options: Options, summary: Summary, outcome: Outcome
    ) -> None:
        s, found = situation, summary
        where = [s.build, s.cpu, s.special, found.code]
        numbers = [found.checks, self.longest(options), found.failed, found.double, found.float]
        outcome.rows = [[*where, *numbers]]
