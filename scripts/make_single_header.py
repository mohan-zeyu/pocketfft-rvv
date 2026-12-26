#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Make the files in dist/ from the headers.

  pocketfft_hdronly_rvv.h       pocketfft_hdronly.h with the engine inlined, for projects that
                                copy one file
  pocketfft_hdronly.rvv.patch   what differs between pocketfft_hdronly.h and upstream's
  engine.txt                    version and SHA256 of all these headers

The version in pocketfft_rvv/config.h is part of the name of the namespace around upstream's classes
and the engine, which keeps libraries with different versions apart in one process. So this fails if
a header changed and the version did not.
"""

import difflib
import hashlib
import re
import sys

import toolchain
from toolchain import REPO

DIST = REPO / "dist"
MAIN = "pocketfft_hdronly.h"
INCLUDE = re.compile(r'^#include "(pocketfft_rvv[\w/]*\.h)".*\n', re.MULTILINE)


def inlined(name: str) -> str:
    """The text of a header with the engine's files in the place of their #include lines."""

    def content(include: re.Match) -> str:
        part = include[1]
        return f"// ---- begin {part} ----\n{inlined(part)}// ---- end {part} ----\n"

    return INCLUDE.sub(content, (REPO / name).read_text())


def engine_files(name: str = MAIN) -> list[str]:
    """The files of the engine in the order in which they are included."""
    files = []
    for part in INCLUDE.findall((REPO / name).read_text()):
        files += [part, *engine_files(part)]
    return files


def version() -> str:
    config = (REPO / "pocketfft_rvv/config.h").read_text()
    return ".".join(
        re.search(rf"#define POCKETFFT_RVV_VERSION_{part} (\d+)", config)[1]
        for part in ("MAJOR", "MINOR", "PATCH")
    )


def patch() -> str:
    upstream = (REPO / "upstream/pocketfft_hdronly.upstream.h").read_text()
    ours = (REPO / MAIN).read_text()
    return "".join(
        difflib.unified_diff(
            upstream.splitlines(True), ours.splitlines(True), f"a/{MAIN}", f"b/{MAIN}"
        )
    )


def main() -> int:
    parser = toolchain.argument_parser(__doc__)
    parser.add_argument(
        "--check", action="store_true", help="write nothing, fail if a file is out of date"
    )
    parser.add_argument(
        "--same-version",
        action="store_true",
        help="keep the version although a header changed: it has not been released yet",
    )
    args = parser.parse_args()

    text = "".join((REPO / part).read_text() for part in (MAIN, *engine_files()))
    engine = f"{version()} {hashlib.sha256(text.encode()).hexdigest()}\n"
    record = DIST / "engine.txt"
    recorded = record.read_text() if record.exists() else ""
    if recorded.split()[:1] == [version()] and recorded != engine and not args.same_version:
        print(
            f"The headers are not those recorded as version {version()} in dist/engine.txt.\n"
            "Raise the version in pocketfft_rvv/config.h. If this version has not been released "
            "yet, use --same-version.",
            file=sys.stderr,
        )
        return 1

    files = {
        DIST / "pocketfft_hdronly_rvv.h": inlined(MAIN),
        DIST / "pocketfft_hdronly.rvv.patch": patch(),
        record: engine,
    }
    stale = [p for p, new in files.items() if not p.exists() or p.read_text() != new]
    if args.check:
        for path in stale:
            print(f"{toolchain.relative(path)} is out of date: run make dist", file=sys.stderr)
        return 1 if stale else 0
    DIST.mkdir(exist_ok=True)
    for path in stale:
        path.write_text(files[path])
        print(f"wrote {toolchain.relative(path)}")
    return 0


if __name__ == "__main__":
    toolchain.exit_with(main)
