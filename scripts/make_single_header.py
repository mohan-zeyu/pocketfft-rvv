#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Make the files in dist/ from the headers:

  pocketfft_hdronly_rvv.h       pocketfft_hdronly.h with the engine inlined, for projects that
                                copy one file
  pocketfft_hdronly.rvv.patch   what differs between pocketfft_hdronly.h and upstream's
  engine.txt                    version and checksum of the engine

The version in pocketfft_rvv/config.h is part of the engine's namespace, which keeps libraries with
different versions apart in one process. So this fails if the engine changed and its version did
not.
"""

import argparse
import difflib
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = "pocketfft_hdronly.h"
INCLUDE = re.compile(r'^#include "(pocketfft_rvv[\w/]*\.h)".*\n', re.MULTILINE)


def inlined(name: str) -> str:
    """The text of a header with the engine's files in the place of their #include lines."""

    def content(include: re.Match) -> str:
        part = include[1]
        return f"// ---- begin {part} ----\n{inlined(part)}// ---- end {part} ----\n"

    return INCLUDE.sub(content, (ROOT / name).read_text())


def engine_files(name: str = MAIN) -> list[str]:
    """The files of the engine in the order in which they are included."""
    files = []
    for part in INCLUDE.findall((ROOT / name).read_text()):
        files += [part, *engine_files(part)]
    return files


def version() -> str:
    config = (ROOT / "pocketfft_rvv/config.h").read_text()
    return ".".join(
        re.search(rf"#define POCKETFFT_RVV_VERSION_{part} (\d+)", config)[1]
        for part in ("MAJOR", "MINOR", "PATCH")
    )


def patch() -> str:
    upstream = (ROOT / "upstream/pocketfft_hdronly.upstream.h").read_text()
    ours = (ROOT / MAIN).read_text()
    return "".join(
        difflib.unified_diff(
            upstream.splitlines(True), ours.splitlines(True), f"a/{MAIN}", f"b/{MAIN}"
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="write nothing, fail if a file is out of date"
    )
    parser.add_argument(
        "--same-version",
        action="store_true",
        help="keep the version although the engine changed: it has not been released yet",
    )
    options = parser.parse_args()

    text = "".join((ROOT / part).read_text() for part in engine_files())
    engine = f"{version()} {hashlib.sha256(text.encode()).hexdigest()}\n"
    record = ROOT / "dist/engine.txt"
    recorded = record.read_text() if record.exists() else ""
    if recorded.split()[:1] == [version()] and recorded != engine and not options.same_version:
        print(
            f"The engine is not the one recorded as version {version()} in dist/engine.txt.\n"
            "Raise the version in pocketfft_rvv/config.h. If this version has not been released "
            "yet, use --same-version.",
            file=sys.stderr,
        )
        return 1

    files = {
        "pocketfft_hdronly_rvv.h": inlined(MAIN),
        "pocketfft_hdronly.rvv.patch": patch(),
        "engine.txt": engine,
    }
    stale = []
    if options.check:
        stale = [name for name, new in files.items() if (ROOT / "dist" / name).read_text() != new]
    for name in stale:
        print(f"dist/{name} is out of date: run scripts/make_single_header.py", file=sys.stderr)
    if not options.check:
        (ROOT / "dist").mkdir(exist_ok=True)
        for name, content in files.items():
            (ROOT / "dist" / name).write_text(content)
            print(f"dist/{name}: {content.count(chr(10))} lines")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
