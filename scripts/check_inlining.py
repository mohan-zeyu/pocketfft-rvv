#!/usr/bin/env python3
"""Vector code must not call small functions.

GCC never inlines a function without V into a function with target("arch=+v").  In a build with run-time dispatch, a plain helper in a
vector loop (std::min, a pointer computation, a table access) is therefore a call in every iteration, with the vector registers saved
around it.  Results stay right, so that no other test notices: transforms of odd real length once took 1.9 times as long.
This compiles bench/calls.cpp with run-time dispatch and lists the functions that vector code calls.

    python3 scripts/check_inlining.py       (RV_GXX=<compiler>, see toolchain.py)
"""

import collections
import re
import subprocess
import sys
import tempfile

from toolchain import GXX, ROOT

SMALL = 40  # instructions
ONCE_PER_ROW = "row_index::"  # called between two rows, where no vector registers are in use


def functions(disassembly):
    """name -> its instructions (mnemonic, rest of the line)"""
    code, body = {}, []
    for line in disassembly.split("\n"):
        start = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
        if start:
            body = code.setdefault(start[1], [])
        elif "\t" in line:
            part = line.split("\t")
            body.append((part[1].strip(), " ".join(part[2:])))
    return code


def main():
    bad = 0
    for level in ("-O2", "-O3"):
        with tempfile.TemporaryDirectory() as d:
            program = f"{d}/calls"  # linked, because only then the calls have names
            subprocess.run(
                [
                    GXX,
                    "-std=c++17",
                    level,
                    "-w",
                    "-static",
                    "-march=rv64gc",
                    "-I",
                    ROOT,
                    f"{ROOT}/bench/calls.cpp",
                    "-o",
                    program,
                ],
                check=True,
            )
            code = functions(
                subprocess.run(
                    ["riscv64-linux-gnu-objdump", "-d", "-C", "--no-show-raw-insn", program],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            )
        vector = {
            f
            for f, body in code.items()
            if "pocketfft" in f and any(re.match(r"v[ls]\w*e\d+\.v|vf\w+\.v", i) for i, _ in body)
        }
        calls = collections.Counter()
        for f in vector:
            for instruction, rest in code[f]:
                target = re.search(r"<([^+]*)>", rest) if instruction in ("jal", "call") else None
                if (
                    target
                    and len(code.get(target[1], ())) <= SMALL
                    and "stack_chk" not in target[1]
                ):
                    calls[target[1]] += 1
        for f, n in calls.items():
            if ONCE_PER_ROW not in f:
                bad += 1
                print(f"{level}: {n} calls of {f}, {len(code[f])} instructions")
        print(
            f"{level}: {len(vector)} functions with vector code, {sum(calls.values())} calls of small functions "
            f"({sum(n for f, n in calls.items() if ONCE_PER_ROW in f)} once per row)"
        )
        if len(vector) < 100:
            sys.exit("too few functions: is this a build with vector code?")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
