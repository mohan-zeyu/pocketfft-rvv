# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""The test programs, how they are compiled, and the situations in which they run."""

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import toolchain
from programs import Object, Program
from toolchain import BUILD, REPO, Missing

TABLE = REPO / "tests/situations.txt"
FFTW = BUILD / "fftw"  # made by scripts/fetch_fftw.py


@dataclass(frozen=True)
class Special:
    """What a word in the column "special" of the table means."""

    cpu: str = ""  # properties of QEMU's processor
    environment: dict[str, str] = field(default_factory=dict)
    guard_pages: bool = False


SPECIALS = {
    "": Special(),
    "all-ones": Special(cpu="rvv_ta_all_1s=true,rvv_ma_all_1s=true"),
    "half-vl": Special(cpu="rvv_vl_half_avl=true"),
    "switched-off": Special(environment={"POCKETFFT_DISABLE_RVV": "1"}),
    "guard-after": Special(guard_pages=True),
    "guard-before": Special(guard_pages=True, environment={"GUARD_FRONT": "1"}),
}


@dataclass(frozen=True)
class Situation:
    """A program, how it is compiled, and where it runs."""

    program: str
    build: str
    vlen: int | None  # bits of a vector register, 0: no vectors; None: this is not emulated RISC-V
    special: str = ""

    @property
    def cpu(self) -> str:
        if self.build == "aarch64":
            return "QEMU"
        if self.vlen is None:
            return "this machine"
        return f"VLEN {self.vlen}" if self.vlen else "no V"

    @property
    def has_engine(self) -> bool:
        """Whether the engine is compiled in and not switched off"""
        compiled = self.build in toolchain.RISCV_BUILDS and not self.build.endswith("-scalar")
        return compiled and self.special != "switched-off"

    @property
    def expected_code(self) -> str:
        """The code that has to run; nothing if that depends on this machine."""
        if not self.has_engine or self.vlen == 0:
            return "scalar"
        return "" if self.vlen is None else "engine"

    @property
    def executable(self) -> Program:
        return test_program(self.program, self.build, SPECIALS[self.special].guard_pages)

    def command(self, *arguments: object) -> list[str]:
        special = SPECIALS[self.special]
        if self.build == "aarch64":
            start = [toolchain.find("qemu-aarch64")]
        elif self.vlen is None:
            variables = [f"{name}={value}" for name, value in special.environment.items()]
            start = [*(["env", *variables] if variables else []), *toolchain.native_runner()]
        else:
            start = toolchain.riscv_emulation(self.vlen, special.cpu, special.environment)
        return [*start, str(self.executable.path), *map(str, arguments)]

    def __str__(self) -> str:
        return " ".join(filter(None, [self.program, self.build, self.cpu, self.special]))


# ---- the programs --------------------------------------------------------------------------------

# tests/other_options.cpp is compiled once for each of these (tests/other_options.h).
OTHER_OPTIONS = {
    "one_thread": ("-DPOCKETFFT_NO_MULTITHREADING",),
    "memalign": ("-DPOCKETFFT_USE_POSIX_MEMALIGN",),
    "pthreads": ("-DPOCKETFFT_PTHREADS",),
    "no_exceptions": ("-DPOCKETFFT_NO_EXCEPTIONS",),
    "plan_cache": ("-DPOCKETFFT_CACHE_SIZE=16",),
    "small_plan_cache": ("-DPOCKETFFT_CACHE_SIZE=2",),
    "own_plans": ("-DPOCKETFFT_GET_PLAN=program_plan",),
    "own_threads_and_plans": (
        "-DPOCKETFFT_THREAD_MAP=program_threads",
        "-DPOCKETFFT_GET_PLAN=program_plan",
    ),
}
OPTIONS = {
    "dump": ("-O3",),
    "rounding_check": ("-DPOCKETFFT_CACHE_SIZE=16",),
    "fftw_check": ("-I", str(FFTW / "include")),
}
LINKER_OPTIONS = {
    "v071_check": ("-Wl,--wrap=getauxval",),
    "fftw_check": (str(FFTW / "lib/libfftw3.a"),),
}


def test_program(name: str, build: str, guard_pages: bool = False) -> Program:
    """The program of tests/<name>.cpp and what belongs to it."""
    scalar = build.partition("-")[0] + "-scalar"
    options = OPTIONS.get(name, ())
    if guard_pages and name in ("nd_check", "long_check"):
        # not a byte of scratch memory more than asked for, so that the guard page comes next
        options = (*options, "-DPOCKETFFT_RVV_EXACT_SCRATCH")
    objects = [Object(f"tests/{name}.cpp", build, options)]
    if name in ("nd_check", "long_check"):
        objects.append(Object("tests/reference.cpp", scalar))
    if name == "lifetime_check":
        objects.append(Object("tests/without_engine.cpp", scalar))
    if name == "uses_check":  # the linker keeps the first copy of a function
        others = OTHER_OPTIONS.items()
        objects[:0] = [
            Object("tests/other_options.cpp", build, (f"-DFILE_NAME={file}", *options))
            for file, options in others
        ]
    if guard_pages:
        objects.append(Object("tests/guard_malloc.cpp", scalar))
    directory = f"{build}-guard" if guard_pages else build
    return Program(f"tests/{directory}/{name}", build, tuple(objects), LINKER_OPTIONS.get(name, ()))


def require_fftw() -> None:
    if not (FFTW / "lib/libfftw3.a").exists():
        raise Missing(f"{toolchain.relative(FFTW)} does not exist: run scripts/fetch_fftw.py")


# ---- the table -----------------------------------------------------------------------------------


def processors(text: str) -> list[int]:
    """The bits of "128,256,noV"; nothing for "-"."""
    return [] if text == "-" else [0 if word == "noV" else int(word) for word in text.split(",")]


def situations_of(check: str, quick: bool) -> list[Situation]:
    """The lines of the table for a check, one situation for each processor."""
    found = []
    for line in TABLE.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, program, build, some, more, special = line.split()
        special = "" if special == "-" else special
        if special not in SPECIALS:
            raise RuntimeError(f"{toolchain.relative(TABLE)}: unknown word {special}")
        if name == check:
            bits = processors(some) + ([] if quick else processors(more))
            found += [Situation(program, build, vlen, special) for vlen in bits]
    return found


def native_situations_of(check: str, quick: bool) -> list[Situation]:
    """The same on this machine: each program once, without what only an emulator can do."""
    found = [
        Situation(s.program, s.build, None, s.special)
        for s in situations_of(check, quick)
        if s.vlen != 0 and not SPECIALS[s.special].cpu
    ]
    return list(dict.fromkeys(found))
