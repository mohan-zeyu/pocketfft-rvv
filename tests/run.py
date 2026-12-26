#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Run the checks of the engine.

Without names all checks run completely, which takes about an hour. --quick is the short form that
the CI runs on every push. What a check needs is compiled first and kept in build/.

Results go to build/results/ (of short forms to build/results/quick/), the output of failed runs to
build/logs/. The exit status is 1 if something is wrong, if there was nothing to check, or if a tool
is missing.
"""

import argparse
import os
import shlex
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import programs
import result_files
import toolchain
from check import Check, Options, Outcome, Task
from code_checks import CodeSize, Compilers, Inlining, OtherArchitectures
from driver_check import Driver
from program_checks import Arrays, Fftw, Rounding, Rows, SingleLines

CHECKS = {
    check.name: check
    for check in (
        *(SingleLines(), Rows(), Arrays(), Rounding(), Fftw()),
        *(Inlining(), CodeSize(), Compilers(), OtherArchitectures(), Driver()),
    )
}
LOGS = toolchain.BUILD / "logs"
SHOWN = 5  # problems of a run, and failed runs of a check; all of them are in build/logs/


def parse_arguments() -> argparse.Namespace:
    parser = toolchain.argument_parser(__doc__)
    parser.add_argument("checks", nargs="*", metavar="check", help="names, see --list")
    parser.add_argument("--quick", action="store_true", help="the short form, as in the CI")
    parser.add_argument("--list", action="store_true", help="list the checks")
    parser.add_argument("--only", default="", metavar="TEXT", help="runs whose name contains TEXT")
    parser.add_argument("--native", action="store_true", help="on this RISC-V machine, no emulator")
    parser.add_argument("--cases", type=int, help="random arrays in each situation, for arrays")
    parser.add_argument("--seed", type=int, default=1, help="for other random arrays")
    parser.add_argument(
        "--update", action="store_true", help="copy the results to results/ if all checks pass"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="a line for every run")
    toolchain.add_jobs_option(parser)
    args = parser.parse_args()
    if unknown := [name for name in args.checks if name not in CHECKS]:
        parser.error(f"unknown check {', '.join(unknown)}; there are {', '.join(CHECKS)}")
    if args.update and (args.quick or args.only or args.cases or args.native):
        parser.error("--update needs complete results: not with --quick, --only, --cases, --native")
    return args


def list_checks() -> None:
    for check in CHECKS.values():
        file = f"\n{'':21} results/{check.results}" if check.results else ""
        print(f"{check.name:21} {check.about}{file}")


def select(args: argparse.Namespace) -> list[Check]:
    """The checks that were asked for, or all that can run here."""
    selected = [CHECKS[name] for name in args.checks or CHECKS]
    if not args.native:
        return selected
    native = [check for check in selected if check.has_native_form]
    if args.checks and len(native) < len(selected):
        others = ", ".join(check.name for check in selected if check not in native)
        raise toolchain.Missing(f"no native form: {others}")
    return native


# ---- reports -------------------------------------------------------------------------------------


def command_for(args: argparse.Namespace, check: Check, label: str) -> str:
    """What repeats a run."""
    words = ["tests/run.py", check.name, "--only", label]
    words += [f"--{name}" for name in ("quick", "native") if getattr(args, name)]
    words += [f"--cases={args.cases}"] if args.cases else []
    words += [f"--seed={args.seed}"] if args.seed != 1 else []
    return shlex.join(words)


def save_output(check: Check, label: str, outcome: Outcome) -> None:
    """Keep everything about a failed run in build/logs/<check>/."""
    lines = [label, *outcome.problems]
    if r := outcome.run:
        lines += ["", toolchain.quote(r.command), "", r.output, r.errors]
    directory = LOGS / check.name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{label.replace(' ', '-')}.txt").write_text("\n".join(lines))


def count(number: int, what: str) -> str:
    return f"{number:,} {what}{'' if number == 1 else 's'}"


def report(args: argparse.Namespace, check: Check, outcomes: dict[str, Outcome]) -> bool:
    """A line for the check, and for each run that failed what is wrong and how to repeat it.

    The seconds are those of all its runs together. Returns whether all is well.
    """
    shutil.rmtree(LOGS / check.name, ignore_errors=True)
    failed = {label: o for label, o in outcomes.items() if o.problems}
    left_out = {label: o.left_out for label, o in outcomes.items() if o.left_out}
    runs = len(outcomes) - len(left_out)
    words = f"{len(failed)} of {runs} runs failed" if failed else count(runs, "run")
    seconds = sum(outcome.seconds for outcome in outcomes.values())
    is_good = runs > 0 and not failed
    print(f"{'ok' if is_good else 'FAILED':7} {check.name:21} {words}, {seconds:.0f} s")
    if args.verbose:
        for label, outcome in outcomes.items():
            print(f"{'':8}{label}: {outcome.summary or outcome.left_out or 'no result'}")
    for label, reason in left_out.items():
        print(f"{'':8}left out: {label}: {reason}")
    for label, outcome in outcomes.items():
        if outcome.note:
            print(f"{'':8}note: {label}: {outcome.note}")
    for number, (label, outcome) in enumerate(failed.items()):
        save_output(check, label, outcome)
        if number < SHOWN:
            print(f"{'':8}{label}")
            for problem in outcome.problems[:SHOWN]:
                print(f"{'':10}{problem[:300]}")
            print(f"{'':10}repeat: {command_for(args, check, label)}")
    if failed:
        print(f"{'':8}everything that was printed: {toolchain.relative(LOGS / check.name)}/")
    sys.stdout.flush()
    return is_good


# ---- running -------------------------------------------------------------------------------------


def attempt(task: Task) -> Outcome:
    """Run a task. What cannot be run has failed."""
    start = time.monotonic()
    try:
        outcome = task()
    except (toolchain.Missing, RuntimeError, OSError) as e:
        outcome = Outcome(problems=[str(e)])
    outcome.seconds = time.monotonic() - start
    return outcome


def execute(args: argparse.Namespace, checks: list[Check], options: Options) -> bool:
    """Run everything, report, and write the result files. Returns whether all is well."""
    is_short = args.quick or args.only or args.cases
    kind = "native" if args.native else "quick" if is_short else ""
    start = time.monotonic()
    failed, incomplete = [], []
    pool = ThreadPoolExecutor(args.jobs)
    try:
        started = {
            check: {
                label: pool.submit(attempt, task) for label, task in check.tasks(options).items()
            }
            for check in checks
        }
        for check, futures in started.items():
            outcomes = {label: future.result() for label, future in futures.items()}
            if not report(args, check, outcomes):
                failed.append(check.name)
            if check.results:
                if any(outcome.left_out for outcome in outcomes.values()):
                    incomplete.append(check.name)
                rows = [row for outcome in outcomes.values() for row in outcome.rows]
                result_files.write(check.results, check.header, rows, result_files.NEW / kind)
    finally:
        pool.shutdown(cancel_futures=True)
    if failed:
        print(f"{count(len(failed), 'check')} failed: {', '.join(failed)}")
        return False
    if args.update and incomplete:
        print(f"no update, something was left out: {', '.join(incomplete)}")
        return False
    print(f"all checks passed in {time.monotonic() - start:.0f} s")
    return True


def main() -> int:
    args = parse_arguments()
    if args.list:
        list_checks()
        return 0
    os.chdir(toolchain.REPO)
    options = Options(args.quick, args.native, args.only, args.cases, args.seed)
    checks = select(args)
    if args.only:  # not every check has such a run
        checks = [check for check in checks if check.tasks(options)]
    if not checks or not all(check.tasks(options) for check in checks):
        raise toolchain.Missing("there is nothing to check")
    for check in checks:
        check.require(options)
    programs.build([p for check in checks for p in check.programs(options)], args.jobs)
    if not execute(args, checks, options):
        return 1
    if args.update:
        result_files.publish([check.results for check in checks if check.results])
    return 0


if __name__ == "__main__":
    toolchain.exit_with(main)
