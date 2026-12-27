#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Test the PyTorch of Ubuntu 25.04 for riscv64 with the extension in pytorch/, and estimate cycles.

The extension is compiled for this PyTorch and loaded by its tests. Nothing is installed.

kernels:
  distro    PyTorch's own
  engine    the extension
  threads   the extension with up to four threads, however small a tensor is

parts, and their files in build/results/:
  tests       PyTorch's own tests of torch.fft, torch.stft and torch.istft
                                                          torch_distro_tests.csv
  operators   its tests of all operators, for those that use the FFT: gradients, jit, out= and
              more; and pytorch/check.py                  torch_distro_ops.csv
  cycles      estimated cycles of calls from Python, as in bench/cycles.py; this needs
              plugins/build.sh                            torch_distro_cycles.csv

The tests take hours. The first run downloads the packages (scripts/ubuntu_ports.py).
"""

import functools
import itertools
import shlex
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packaged_python as packaged
import rvvcost
import toolchain
from packaged_python import Table
from toolchain import REPO

HERE = Path(__file__).resolve().parent
WORK = packaged.WORK / "torch"  # with the extension, and what makes the tests load it

# Bits of a vector register, for each kind of kernels
TESTS = {"distro": (0,), "engine": (0, *packaged.VECTOR_LENGTHS), "threads": (256,)}
OPERATORS = {"distro": (0,), "threads": (256,)}
OPERATOR_FILES = ("test_ops", "test_ops_gradients", "test_ops_fwd_gradients", "test_ops_jit")

# The calls of calls.py, and how many are counted
CALLS = {
    "`torch.fft.fft(x)`, 1,024 points, `complex64`": 500,
    "`torch.fft.rfft(x)`, 128 x 400, `float32`": 20,
    "`torch.stft(x, 400, 160)`, 80,000 samples": 5,
    "`torch.fft.fft2(x)`, 256 x 256, `complex64`": 8,
    "`torch.fft.rfft2(x, dim=(1, 2))`, 4 x 14 x 14 x 384": 8,
    "`torch.fft.irfft2(x)`, 4 x 32 x 64 x 64": 4,
}
MEASURED = {"cycles": "cycles.serial", "instructions": "insns.total", "dram_bytes": "mem.dram"}


@functools.cache
def extension(kernels: str) -> Path:
    """Compile the extension for this PyTorch, and make a module that loads it."""
    library = WORK / f"{kernels}.so"
    WORK.mkdir(parents=True, exist_ok=True)
    python = WORK / "python3"  # pytorch/build.sh asks it for PyTorch's directory
    command = shlex.join(map(str, packaged.python(0)))
    python.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
    python.chmod(0o755)
    small = " -DFFT_PLUGIN_GRAIN=1" if kernels == "threads" else ""
    # PyTorch's libraries need others that the linker does not have to look for.
    options = f"-O2 -march=rv64gc -Wl,--allow-shlib-undefined{small}"
    environment = {"PYTHON": str(python), "CXX": toolchain.find("gcc"), "CXXFLAGS": options}
    r = toolchain.run([REPO / "pytorch/build.sh", library], environment=environment)
    if r.status:
        raise RuntimeError(f"pytorch/build.sh: status {r.status}\n{r.errors[-2000:]}")
    lines = ["import torch", f'torch.ops.load_library("{library}")']
    lines += ["torch.set_num_threads(4)"] if kernels == "threads" else []
    (WORK / f"load_{kernels}.py").write_text("\n".join(lines) + "\n")
    return library


def prepare() -> Path:
    """Returns PyTorch's directory with tests."""
    source = packaged.install("torch")
    for kernels in ("engine", "threads"):
        extension(kernels)
    shutil.copy(HERE / "only_fft.py", WORK)
    return source / "test"


def pytest(kernels: str, vlen: int, *arguments: object) -> list[object]:
    """A command that runs tests with these kernels"""
    load = [] if kernels == "distro" else ["-p", f"load_{kernels}"]
    usual = ["-m", "pytest", *load, "-p", "no:cacheprovider", "-q", "-rfE"]
    return packaged.python(vlen, *usual, *arguments, modules=[WORK])


def tests(jobs: int) -> Table:
    files = prepare()
    arguments = [files / "test_spectral_ops.py", files / "torch_np/numpy_tests/fft"]

    def run(situation: tuple[str, int]) -> list[object]:
        kernels, vlen = situation
        cpu = packaged.cpu_name(vlen)
        command = pytest(kernels, vlen, *arguments)
        return [kernels, cpu, *packaged.run_tests(f"torch-{kernels}-{cpu}", command)]

    situations = [(kernels, vlen) for kernels, some in TESTS.items() for vlen in some]
    rows = list(toolchain.in_parallel(run, situations, jobs))
    return packaged.tests_table("torch_distro_tests.csv", ("kernels", "cpu"), rows)


def operators(jobs: int) -> Table:
    files = prepare()

    def run(situation: tuple[str, int, str]) -> list[object]:
        kernels, vlen, file = situation
        cpu = packaged.cpu_name(vlen)
        only = ["-p", "only_fft", "-k", "fft or stft"]
        command = pytest(kernels, vlen, *only, files / f"{file}.py")
        # without this variable the tests want to know more about the machine
        variables = ["-E", "PYTORCH_TESTING_DEVICE_ONLY_FOR=cpu"]
        command[1:1] = variables
        name = f"torch-{kernels}-{cpu}-{file}"
        return [kernels, cpu, f"{file}.py", *packaged.run_tests(name, command)]

    situations = [(k, v, f) for k, some in OPERATORS.items() for v in some for f in OPERATOR_FILES]
    rows = list(toolchain.in_parallel(run, situations, jobs))
    table = packaged.tests_table("torch_distro_ops.csv", ("kernels", "cpu", "file"), rows)
    check = toolchain.run(packaged.python(256, REPO / "pytorch/check.py", extension("engine")))
    print(f"pytorch/check.py: status {check.status}, {check.last_line()}")
    table.is_good = table.is_good and check.status == 0
    return table


def cycles(jobs: int) -> Table:
    prepare()

    def run(situation: tuple[str, str]) -> list[dict[str, float]]:
        core, kernels = situation
        library = "-" if kernels == "distro" else extension(kernels)
        repetitions = CALLS.values()
        command = [HERE / "calls.py", library, *repetitions]
        return packaged.count_calls(core, command, repetitions)[0]

    situations = list(itertools.product(rvvcost.CORES, ("distro", "engine")))
    results = toolchain.in_parallel(run, situations, jobs)
    measured = dict(zip(situations, results, strict=True))
    rows = [
        [call, kernels, core, *(round(measured[core, kernels][i][k]) for k in MEASURED.values())]
        for i, call in enumerate(CALLS)
        for core, kernels in situations
    ]
    return Table("torch_distro_cycles.csv", ("call", "kernels", "core", *MEASURED), rows)


if __name__ == "__main__":
    parts = {"tests": tests, "operators": operators, "cycles": cycles}
    toolchain.exit_with(functools.partial(packaged.main, __doc__, parts))
