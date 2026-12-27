#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Get FFTW 3.3.10 for riscv64, the reference of "tests/run.py fftw", from Ubuntu's package.

The static library and the header go to build/fftw/. Nothing is done if they are there.
scripts/ubuntu_ports.py has the environment variables for another mirror.
"""

import shutil

import toolchain
import ubuntu_ports
from toolchain import BUILD

PACKAGE = "pool/main/f/fftw3/libfftw3-dev_3.3.10-1ubuntu3_riscv64.deb"
SHA256 = "275f160626b10f16d7e0bb18fde1f25c40ebc50ddd642444f9da2290a7f9e1da"
FILES = {
    "usr/include/fftw3.h": "include/fftw3.h",
    "usr/lib/riscv64-linux-gnu/libfftw3.a": "lib/libfftw3.a",
}


def main() -> int:
    toolchain.argument_parser(__doc__).parse_args()
    fftw = BUILD / "fftw"
    if all((fftw / file).exists() for file in FILES.values()):
        return 0
    unpacked = BUILD / "fftw-package"
    ubuntu_ports.unpack(ubuntu_ports.fetch(PACKAGE, SHA256), unpacked)
    for source, target in FILES.items():
        (fftw / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(unpacked / source, fftw / target)
    shutil.rmtree(unpacked)
    print("FFTW is in build/fftw/")
    return 0


if __name__ == "__main__":
    toolchain.exit_with(main)
