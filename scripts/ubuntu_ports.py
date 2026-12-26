# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""Packages of Ubuntu for riscv64: downloaded, compared with a known SHA256, and unpacked.

Nothing is installed, and no script of a package runs. The SHA256 of the packages in this repository
are those of Ubuntu's signed indexes. Environment variables:

  UBUNTU_PORTS      the only mirror to ask
  UBUNTU_PACKAGES   where the downloads are kept, if not in build/packages/
"""

import hashlib
import os
import urllib.request
from pathlib import Path

import toolchain
from toolchain import BUILD, Missing

# Ubuntu moves a release from the first to the second address some time after its support has ended.
# For 25.04 that was in January 2026.
MIRRORS = ("http://ports.ubuntu.com/ubuntu-ports", "http://old-releases.ubuntu.com/ubuntu")
DOWNLOADS = Path(os.environ.get("UBUNTU_PACKAGES", BUILD / "packages"))
TIMEOUT = 60  # seconds without any data


def has_sha256(file: Path, sha256: str) -> bool:
    return file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == sha256


def fetch(path: str, sha256: str) -> Path:
    """A file of the mirrors. It is downloaded only if it is not there yet."""
    file = DOWNLOADS / Path(path).name
    if has_sha256(file, sha256):
        return file
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    print(f"download {path}", flush=True)
    part = file.with_name(file.name + ".part")
    problems = []
    mirror = os.environ.get("UBUNTU_PORTS")
    for address in [mirror] if mirror else MIRRORS:
        try:
            with urllib.request.urlopen(f"{address}/{path}", timeout=TIMEOUT) as source:
                part.write_bytes(source.read())
        except OSError as e:  # URLError is one
            problems.append(f"{address}: {e}")
            continue
        if has_sha256(part, sha256):
            return part.replace(file)
        problems.append(f"{address}: wrong SHA256")
        part.unlink()
    raise Missing(f"cannot download {path}: {'; '.join(problems)}")


def unpack(package: Path, directory: Path) -> None:
    """Unpack a .deb file into a directory, once."""
    done = directory / "unpacked" / package.name
    if done.exists():
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    r = toolchain.run([toolchain.find("dpkg-deb"), "--extract", package, directory])
    if r.status:
        raise RuntimeError(f"{toolchain.quote(r.command)}: {r.last_line()}")
    done.touch()


def read_list(file: Path) -> list[tuple[str, str]]:
    """The path and the SHA256 of each file in a list of packages."""
    lines = [line.split() for line in file.read_text().splitlines()]
    return [(path, sha256) for path, sha256 in (line for line in lines if line and line[0] != "#")]
