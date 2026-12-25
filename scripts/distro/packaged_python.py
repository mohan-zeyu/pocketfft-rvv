# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Python and its packages as Ubuntu 25.04 ships them for riscv64, in an emulator.

numpy/run.py, scipy/run.py and torch/run.py put the engine into these packages and run the tests of
the three projects. Everything is in build/distro/; nothing is installed.
"""

import os
import re
import shutil
import sys
import tarfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "plugins"))
import programs
import result_files
import rvvcost
import toolchain
import ubuntu_ports
from toolchain import BUILD

HERE = Path(__file__).resolve().parent
WORK = BUILD / "distro"
ROOT = WORK / "root"  # all packages
PYTHON = ROOT / "usr/bin/python3.13"
MODULES = ROOT / "usr/lib/python3/dist-packages"
EXTENSION = ".cpython-313-riscv64-linux-gnu.so"  # the end of the name of a compiled module

VECTOR_LENGTHS = (128, 256, 512, 1024)
LONGEST_TEST_RUN = 4 * 3600  # seconds


# ---- packages ------------------------------------------------------------------------------------


def install(project: str) -> Path:
    """Unpack Python, NumPy and pytest, and the packages of a project. Returns its source."""
    for name in ("bin", "sbin", "lib"):  # as in every Ubuntu; no package has these links
        (ROOT / "usr" / name).mkdir(parents=True, exist_ok=True)
        if not (ROOT / name).is_symlink():
            (ROOT / name).symlink_to(f"usr/{name}")
    source = WORK / project / "source"
    for packages in (HERE / "packages.txt", HERE / project / "packages.txt"):
        for path, sha256 in ubuntu_ports.read_list(packages):
            file = ubuntu_ports.fetch(path, sha256)
            if file.suffix == ".deb":
                ubuntu_ports.unpack(file, ROOT)
            elif not source.exists():
                unpack_source(file, source)
    emulator()  # makes a script, before several threads want to use it
    return source


def unpack_source(archive: Path, directory: Path) -> None:
    """Unpack an archive without the directory that is at its top."""
    part = directory.with_name("source.part")
    shutil.rmtree(part, ignore_errors=True)
    with tarfile.open(archive) as tar:
        tar.extractall(part, filter="data")
    (top,) = part.iterdir()
    top.rename(directory)
    part.rmdir()


def replace_module(package: str, module: str, file: Path) -> Path:
    """A copy of a package in which one compiled module is another one.

    Returns the directory of the copy for python(). The files are hard links, so it takes no space.
    """
    directory = file.parent / "packages"
    copy = directory / package
    if not copy.exists():
        shutil.copytree(MODULES / package, copy, copy_function=os.link, symlinks=True)
    target = copy / module
    target.unlink()
    shutil.copyfile(file, target)
    return directory


def compile_module(source: Path, module: Path, options: Iterable[object]) -> None:
    """Compile an extension module with GCC and the options of Ubuntu's packages."""
    options_of_ubuntu = [
        *("-O2", "-march=rv64gc", "-mabi=lp64d", "-DNDEBUG", "-D_FORTIFY_SOURCE=3"),
        *("-fno-omit-frame-pointer", "-fstack-protector-strong", "-fstack-clash-protection"),
        *("-Wl,--as-needed", "-Wl,-z,relro", "-Wl,-O1"),
    ]
    python = ["-I", ROOT / "usr/include/python3.13", "-idirafter", ROOT / "usr/include"]
    command = [toolchain.find("gcc"), "-std=c++17", "-fPIC", "-shared", "-fvisibility=hidden"]
    command += [*options_of_ubuntu, *options, *python]
    command += ["-MMD", "-MF", module.with_suffix(".d"), source, "-o", module]
    programs.make(module, command, inputs=None)


# ---- running it ----------------------------------------------------------------------------------


def emulator() -> Path:
    """A script that starts QEMU for these packages, without the variables of this machine."""
    libraries = ROOT / "usr/lib/riscv64-linux-gnu"
    variables = {
        "PYTHONHOME": ROOT / "usr",
        "PYTHONPATH": MODULES,
        "PYTHONPYCACHEPREFIX": WORK / "pycache",  # the packages stay as they are
        "PYTHONNOUSERSITE": 1,
        "PYTHONHASHSEED": 0,  # the same instructions in every run
        # links to these two are made when the packages are installed
        "LD_LIBRARY_PATH": f"{libraries}/blas:{libraries}/lapack",
        "OMP_NUM_THREADS": 1,
        "OPENBLAS_NUM_THREADS": 1,
        "TMPDIR": WORK / "tmp",
    }
    options = " ".join(f"-E '{name}={value}'" for name, value in variables.items())
    start = "exec env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8"
    text = f'#!/bin/sh\n{start} {toolchain.find("qemu-riscv64")} -L "{ROOT}" {options} "$@"\n'
    (WORK / "tmp").mkdir(parents=True, exist_ok=True)
    script = WORK / "qemu-riscv64"
    if not script.exists() or script.read_text() != text:
        script.write_text(text)
        script.chmod(0o755)
    return script


def python(vlen: int, *arguments: object, modules: Iterable[Path] = ()) -> list[object]:
    """A command that runs this Python. modules: directories that come before the packages"""
    path = ":".join(map(str, [*modules, MODULES]))
    cpu = toolchain.riscv_cpu(vlen)
    return [emulator(), "-cpu", cpu, "-E", f"PYTHONPATH={path}", PYTHON, *arguments]


def count_calls(
    core: str, command: list[object], repetitions: Iterable[int], vlen: int | None = None
) -> tuple[list[dict[str, float]], str]:
    """Run a script that uses counted.count(), under the plugin rvvcost.

    Returns the plugin's numbers for one repetition of each call, and what the script printed.
    """
    os.environ["QEMU_RV"] = str(emulator())  # which rvvcost starts
    result = rvvcost.run(core, [PYTHON, *command], vlen=vlen, marks=1)
    marks = result["marks"]
    calls = zip(marks[::2], marks[1::2], repetitions, strict=True)
    numbers = [{key: (end[key] - begin[key]) / n for key in end} for begin, end, n in calls]
    return numbers, result["output"]


def cpu_name(vlen: int) -> str:
    """In the result files"""
    return f"vlen{vlen}" if vlen else "novec"


# ---- tests ---------------------------------------------------------------------------------------

OUTCOMES = ("passed", "failed", "errors", "skipped", "xfailed")
TEST_COLUMNS = (*OUTCOMES, "failed_tests")


def run_tests(name: str, command: Iterable[object]) -> list[object]:
    """Run pytest and return the values of TEST_COLUMNS. name: of the log file"""
    log = WORK / "logs" / f"{name}.log"
    directory = WORK / "tmp" / name  # some tests write files
    for path in (log.parent, directory):
        path.mkdir(parents=True, exist_ok=True)
    r = toolchain.run(command, LONGEST_TEST_RUN, directory=directory)
    log.write_text(f"{toolchain.quote(r.command)}\n\n{r.output}{r.errors}")
    summary = r.output.rstrip().rpartition("\n")[2]
    if not re.search(r"(passed|failed|error).* in [0-9.]+s", summary):
        raise RuntimeError(f"{name}: the tests did not come to their end, see {log}")
    numbers = {what: int(n) for n, what in re.findall(r"(\d+) (\w+)", summary)}
    numbers["errors"] = numbers.get("errors", 0) + numbers.get("error", 0)
    failed = re.findall(r"^(?:FAILED|ERROR) (?:\S*/)?(\S+)", r.output, re.MULTILINE)
    print(f"{name}: {summary.strip('= ')}", flush=True)
    return [*(numbers.get(outcome, 0) for outcome in OUTCOMES), " ".join(failed)]


# ---- the command line of the programs ------------------------------------------------------------


@dataclass
class Table:
    """A result file"""

    file: str
    header: tuple[str, ...]
    rows: list[list[object]]
    is_good: bool = True


def tests_table(
    file: str, columns: tuple[str, ...], rows: list[list[object]], known: Iterable[str] = ()
) -> Table:
    """Results of run_tests(). It is not good if a test fails whose name has no known end."""
    failed = {test for row in rows for test in str(row[-1]).split()}
    unexpected = sorted(test for test in failed if not test.endswith(tuple(known)))
    if unexpected:
        print(f"unexpected failures: {' '.join(unexpected)}")
    all_ran = all(row[len(columns)] for row in rows)  # some tests have passed
    return Table(file, (*columns, *TEST_COLUMNS), rows, all_ran and not unexpected)


def main(documentation: str, parts: dict[str, Callable[[int], Table]]) -> int:
    """Run the parts that are asked for, or all. A part gets the number of processes."""
    parser = toolchain.argument_parser(documentation)
    parser.add_argument("parts", nargs="*", metavar="part", help=f"{', '.join(parts)}; or all")
    parser.add_argument(
        "--update", action="store_true", help="copy the results to results/ if all is well"
    )
    toolchain.add_jobs_option(parser)
    args = parser.parse_args()
    if unknown := [name for name in args.parts if name not in parts]:
        parser.error(f"unknown part {', '.join(unknown)}; there are {', '.join(parts)}")
    good, bad = [], []
    for name in args.parts or parts:
        table = parts[name](args.jobs)
        path = result_files.write(table.file, table.header, table.rows)
        print(f"{toolchain.relative(path)}: {len(table.rows)} rows", flush=True)
        (good if table.is_good and table.rows else bad).append(table.file)
    if bad:
        print(f"not as expected: {', '.join(bad)}")
        return 1
    if args.update:
        result_files.publish(good)
    return 0
