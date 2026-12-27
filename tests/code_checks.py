# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""The checks that look at the code: what compilers accept, and what they make of it."""

import collections
import hashlib
import re
import shutil
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import programs
import toolchain
from check import Check, Options, Outcome, Task, only_wanted
from program_checks import AgainstNumpy
from programs import Program
from situations import Situation
from toolchain import REPO

# ---- vector code and small functions -------------------------------------------------------------

Code = dict[str, list[tuple[str, str]]]  # function -> its instructions: mnemonic, operands


def functions_of(executable: Path) -> Code:
    """The functions of a linked program. In an object file, calls have no names yet."""
    objdump = [toolchain.find("objdump"), "-d", "-C", "--no-show-raw-insn", executable]
    r = toolchain.run(objdump)
    if r.status:
        raise RuntimeError(f"objdump: {r.last_line()}")
    code: Code = {}
    body: list[tuple[str, str]] = []
    for line in r.output.splitlines():
        if start := re.match(r"[0-9a-f]+ <(.*)>:$", line):
            body = code.setdefault(start[1], [])
        elif "\t" in line:
            _, mnemonic, *operands = line.split("\t")
            body.append((mnemonic.strip(), " ".join(operands)))
    return code


class Inlining(Check):
    """GCC never inlines a function without V into one with target("arch=+v").

    So with the choice at run time, a plain helper in a vector loop (std::min, a table access) is a
    call in every iteration, with vector registers saved around it. The results stay right, so no
    other check notices.
    """

    name = "inlining"
    about = "the vector code of GCC calls no small functions, which would only cost time"

    LEVELS = ("-O2", "-O3")
    SMALL = 40  # instructions
    HARMLESS = ("row_index::", "::transform_blocks(")  # see is_small_function()
    LEAST_VECTOR_FUNCTIONS = 100  # fewer: this looks at the wrong program

    VECTOR = re.compile(r"v[ls]\w*e\d+\.v|vf\w+\.v")

    def require(self, options: Options) -> None:
        toolchain.find("objdump")

    def program(self, level: str) -> Program:
        return programs.calls("gcc-dispatch", level, name=f"gcc-dispatch{level}")

    def programs(self, options: Options) -> list[Program]:
        return [self.program(level) for level in self.LEVELS if options.only in f"GCC {level}"]

    def tasks(self, options: Options) -> dict[str, Task]:
        tasks = {f"GCC {level}": partial(self.look_at, level) for level in self.LEVELS}
        return only_wanted(tasks, options)

    def look_at(self, level: str) -> Outcome:
        code = functions_of(self.program(level).path)
        vector = [
            name
            for name, body in code.items()
            if "pocketfft" in name and any(self.VECTOR.match(mnemonic) for mnemonic, _ in body)
        ]
        calls: collections.Counter[str] = collections.Counter()
        for name in vector:
            for mnemonic, operands in code[name]:
                target = re.search(r"<([^+]*)>", operands) if mnemonic in ("jal", "call") else None
                if target and self.is_small_function(target[1], code):
                    calls[target[1]] += 1
        problems = [f"{n} calls of {name}" for name, n in calls.items()]
        if len(vector) < self.LEAST_VECTOR_FUNCTIONS:
            problems = [f"only {len(vector)} functions with vector code: is the engine in use?"]
        return Outcome(f"no call in {len(vector)} functions with vector code", problems=problems)

    def is_small_function(self, name: str, code: Code) -> bool:
        """Leaves out what is called once for a row or a line, between uses of vector registers."""
        ignored = any(part in name for part in ("stack_chk", *self.HARMLESS))
        return not ignored and len(code.get(name, ())) <= self.SMALL


# ---- size ----------------------------------------------------------------------------------------


class CodeSize(Check):
    name = "code-size"
    about = "the machine code of the engine has not grown unnoticed"

    # Bytes of bench/calls.cpp, which makes every kind of call in float and double, by GCC 14 with
    # -O2 and the choice at run time. It has 755,000; the limit is 5 % above that, so that growth is
    # a decision. The engine makes such a module about three times as large as it is with upstream's
    # code. Raise the limit in the commit that needs it, and say there what is gained.
    LARGEST = 793_000

    def require(self, options: Options) -> None:
        toolchain.find("size")

    def programs(self, options: Options) -> list[Program]:
        return [Inlining().program("-O2")]

    def tasks(self, options: Options) -> dict[str, Task]:
        return only_wanted({"GCC -O2": self.measure}, options)

    def measure(self) -> Outcome:
        program = Inlining().program("-O2").objects[0]
        size = toolchain.code_size(program.path)
        problems = []
        if size > self.LARGEST:
            problems.append(f"{size:,} bytes, more than {self.LARGEST:,}; see class CodeSize")
        return Outcome(f"{size:,} bytes, limit {self.LARGEST:,}", problems=problems)


# ---- compilers and standards ---------------------------------------------------------------------


class Compilers(Check):
    """Only checks syntax and types, which includes all templates.

    The other checks compile with optimization, where compilers find more to warn about.
    """

    name = "compilers"
    about = "no warning with GCC 14 and clang 17 to 20, C++11 to C++20, both forms of the header"

    # -Wpedantic besides those of all programs
    WARNINGS = (*programs.WARNINGS, "-Wpedantic")
    FORMS = ("pocketfft_hdronly.h", "dist/pocketfft_hdronly_rvv.h")

    # Which builds of a compiler have the engine: without V, for a choice at run time, and with V.
    # Where a compiler does not know enough of V, the header has to be upstream's code. The last
    # three are tried if they are installed.
    REQUIRED = ("gcc", "clang")
    HAS_ENGINE = (
        *(("gcc", "dispatch", True), ("gcc", "whole", True)),
        *(("clang", "dispatch", True), ("clang", "whole", True)),
        *(("clang++-20", "dispatch", True), ("clang++-20", "whole", True)),
        *(("clang++-18", "dispatch", False), ("clang++-18", "whole", True)),
        *(("clang++-17", "dispatch", False), ("clang++-17", "whole", False)),
    )

    def require(self, options: Options) -> None:
        for compiler in self.REQUIRED:
            toolchain.find(compiler)

    def tasks(self, options: Options) -> dict[str, Task]:
        tasks: dict[str, Task] = {}
        for compiler, mode, has_engine in self.HAS_ENGINE:
            if compiler not in self.REQUIRED and not shutil.which(compiler):
                tasks[compiler] = lambda: Outcome(left_out="not installed")
                continue
            build = f"{compiler}-{mode}"
            for standard in ("c++11", "c++17", "c++20"):
                task = partial(self.compile, build, standard, self.FORMS[0], has_engine)
                tasks[f"{build} {standard}"] = task
            # the text is the same, so one standard is enough
            task = partial(self.compile, build, "c++11", self.FORMS[1], has_engine)
            tasks[f"{build} c++11 dist"] = task
        return only_wanted(tasks, options)

    def compile(self, build: str, standard: str, header: str, has_engine: bool) -> Outcome:
        macros = [f'-DHEADER="{header}"', f"-DHAS_ENGINE={int(has_engine)}"]
        command = [*toolchain.compiler(build), f"-std={standard}", *self.WARNINGS, *macros]
        r = toolchain.run([*command, "-I", REPO, "-fsyntax-only", REPO / "tests/all_functions.cpp"])
        errors = [line for line in r.errors.splitlines() if re.search(r"error|warning", line)]
        problems = (errors or [f"exit status {r.status}"]) if r.status else []
        return Outcome("no warning", problems=problems, run=r)


# ---- other architectures -------------------------------------------------------------------------


class OtherArchitectures(AgainstNumpy):
    """Where there is no engine, the preprocessor makes upstream's text of the header."""

    name = "other-architectures"
    about = "nothing changes for x86-64, AArch64 and RISC-V without the engine"
    has_native_form = False

    BUILDS = ("x86-64", "x86-64-v3", "aarch64")
    MACROS = (
        "",
        *("-DPOCKETFFT_NO_VECTORS", "-DPOCKETFFT_NO_MULTITHREADING", "-DPOCKETFFT_PTHREADS"),
        *("-DPOCKETFFT_USE_POSIX_MEMALIGN", "-DPOCKETFFT_CACHE_SIZE=16"),
    )
    UPSTREAM = "upstream/pocketfft_hdronly.upstream.h"

    def require(self, options: Options) -> None:
        for tool in ("host", "aarch64", "qemu-aarch64", "gcc", "clang"):
            toolchain.find(tool)

    def situations(self, options: Options) -> list[Situation]:
        return [Situation("dump", build, None) for build in self.BUILDS]

    def shapes(self, options: Options) -> list[tuple[int, int]]:
        return [(1, n) for n in (7, 16, 77, 143, 1000, 1024, 2401, 4099, 4199, 4410)]

    def tasks(self, options: Options) -> dict[str, Task]:
        builds = (*self.BUILDS, "gcc-scalar", "clang-scalar")
        same_text = {f"text for {build}": partial(self.compare_text, build) for build in builds}
        return {**only_wanted(same_text, options), **super().tasks(options)}

    def text(self, build: str, macro: str, header: str) -> str:
        """A hash of what the compiler sees, without white space."""
        options = ["-std=c++17", "-E", "-P", "-x", "c++", *([macro] if macro else [])]
        command = [*toolchain.compiler(build), *options, "-I", REPO, "-include", REPO / header]
        r = toolchain.run([*command, "/dev/null"])
        if r.status:
            raise RuntimeError(f"{toolchain.quote(r.command)}: {r.last_line()}")
        return hashlib.sha256("".join(r.output.split()).encode()).hexdigest()

    def compare_text(self, build: str) -> Outcome:
        ours = {macro: self.text(build, macro, "pocketfft_hdronly.h") for macro in self.MACROS}
        problems = [
            f"not upstream's text {macro and f'with {macro}'}"
            for macro, text in ours.items()
            if text != self.text(build, macro, self.UPSTREAM)
        ]
        if ours["-DPOCKETFFT_NO_MULTITHREADING"] == ours[""]:
            problems.append("this comparison does not notice differences")
        return Outcome(f"upstream's text with {len(ours)} sets of options", problems=problems)
