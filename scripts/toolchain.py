"""Toolchain / emulator discovery shared by the Python scripts of this directory.

Everything is taken from the environment when set, otherwise from what an Ubuntu 24.04 host offers after

    apt-get install g++-14-riscv64-linux-gnu clang-19 qemu-user python3-numpy

  RV_GXX       riscv64 GCC C++ driver            (default riscv64-linux-gnu-g++-14)
  RV_CLANGXX   clang++ able to target riscv64    (default: newest of clang++-23, clang++-20, clang++-19 found)
  QEMU_RV      qemu-riscv64 user-mode binary     (default /opt/qemu/bin/qemu-riscv64, else the one on PATH)
  PLUGIN_INSN  QEMU TCG plugin libinsn.so        (only for instruction counts; no default on PATH)
  JOBS         parallel emulator processes       (default: number of CPUs)
"""

import os
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = "_zba_zbb_zbs"
CPU_EXT = "zba=true,zbb=true,zbs=true"


def _first(*names):
    for n in names:
        if n and (os.path.isabs(n) and os.access(n, os.X_OK) or shutil.which(n)):
            return n
    return None


GXX = os.environ.get("RV_GXX") or _first("riscv64-linux-gnu-g++-14", "riscv64-linux-gnu-g++")
CLANGXX = os.environ.get("RV_CLANGXX") or _first("clang++-23", "clang++-20", "clang++-19")
QEMU = os.environ.get("QEMU_RV") or _first("/opt/qemu/bin/qemu-riscv64", "qemu-riscv64")
PLUGIN_INSN = os.environ.get("PLUGIN_INSN") or _first(
    "/home/user/env/qemu-11.1.3/build/tests/tcg/plugins/libinsn.so"
)
JOBS = int(os.environ.get("JOBS", os.cpu_count() or 2))

# name -> (compiler argv prefix, description). "dispatch": the translation unit has no V, the kernels carry
# target("arch=+v") and are selected at run time. "whole": the unit is compiled with V. "scalar": RVV compiled out.
# "auto": the same scalar code, but the compiler may use V.
BUILDS = {}
if GXX:
    BUILDS["gcc-dispatch"] = [GXX, "-march=rv64gc" + EXT]
    BUILDS["gcc-whole"] = [GXX, "-march=rv64gcv" + EXT]
    BUILDS["gcc-scalar"] = [GXX, "-march=rv64gc" + EXT, "-DPOCKETFFT_NO_RVV"]
    BUILDS["gcc-guard"] = BUILDS[
        "gcc-dispatch"
    ]  # + tests/guard_malloc.cpp (scripts/check_numpy.py)
if CLANGXX:
    BUILDS["clang-guard"] = [CLANGXX, "--target=riscv64-linux-gnu", "-march=rv64gc" + EXT]
    BUILDS["clang-dispatch"] = [CLANGXX, "--target=riscv64-linux-gnu", "-march=rv64gc" + EXT]
    BUILDS["clang-whole"] = [CLANGXX, "--target=riscv64-linux-gnu", "-march=rv64gcv" + EXT]
    BUILDS["clang-scalar"] = [
        CLANGXX,
        "--target=riscv64-linux-gnu",
        "-march=rv64gc" + EXT,
        "-DPOCKETFFT_NO_RVV",
    ]
    BUILDS["clang-auto"] = [
        CLANGXX,
        "--target=riscv64-linux-gnu",
        "-march=rv64gcv" + EXT,
        "-DPOCKETFFT_NO_RVV",
    ]


def cpu(v):
    """v: a VLEN (128...1024) or 'nov' for a CPU without the V extension"""
    return f"rv64,v=false,{CPU_EXT}" if v == "nov" else f"rv64,v=true,vlen={v},elen=64,{CPU_EXT}"


def version(cmd):
    try:
        return subprocess.run(
            [cmd, "--version"], capture_output=True, text=True
        ).stdout.splitlines()[0]
    except Exception:
        return "?"


def build(
    names,
    outdir,
    src="tests/fftdump.cpp",
    exe="fftdump",
    include=None,
    extra=None,
    first=None,
    flags=("-O3",),
):
    """compile src for the given build names, in parallel; returns {name: path}.
    include: directory holding pocketfft_hdronly.h (default: the repository root)
    extra: {name: [more source or object files or options]} for that build, first: the same, but before src"""
    os.makedirs(outdir, exist_ok=True)
    procs = {}
    for n in names:
        out = os.path.join(outdir, f"{exe}_{n}")
        tmp = f"{out}.tmp{os.getpid()}"  # link to a private name, then rename: a concurrent run never sees a partial file
        cmd = BUILDS[n] + [*flags, "-std=c++17", "-static", "-I", include or ROOT]
        if include:  # -include wins over the test's relative #include of the header
            cmd += ["-include", os.path.join(include, "pocketfft_hdronly.h")]
        cmd += [
            x if x.startswith("-") else os.path.join(ROOT, x)
            for x in (first or {}).get(n, []) + [src] + (extra or {}).get(n, [])
        ] + ["-o", tmp]
        if len(procs) >= JOBS:  # one compiler per job at a time
            next(
                iter(p for *_, p in procs.values() if p.poll() is None), procs[next(iter(procs))][3]
            ).wait()
        procs[n] = (
            out,
            tmp,
            cmd,
            subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True),
        )
    res = {}
    for n, (out, tmp, cmd, p) in procs.items():
        log = p.communicate()[0]
        if p.returncode != 0:
            raise SystemExit(f"build {n} failed:\n{' '.join(cmd)}\n{log[-3000:]}")
        os.replace(tmp, out)
        res[n] = out
    return res
