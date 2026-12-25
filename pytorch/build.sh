#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
#
# Compiles fft_plugin.cpp for an installed PyTorch.
set -euo pipefail

usage() {
  cat <<'END'
usage: pytorch/build.sh [OUTPUT]

Compiles pytorch/fft_plugin.cpp for the PyTorch of this machine's Python.
OUTPUT (default: fft_plugin.so) works with this version of PyTorch only;
pytorch/check.py tests it.

Environment:
  PYTHON     the Python that has PyTorch (default: python3)
  CXX        GCC 14 or clang 19, or newer (default: g++-14)
  CXXFLAGS   default: -O2; if PyTorch's headers want a newer C++, for example
             "-O2 -std=c++20"
END
}

fail() {
  echo "build.sh: $*" >&2
  exit 1
}

case ${1:-} in
  -h | --help) usage; exit 0 ;;
  -*) usage >&2; exit 2 ;;
esac
[ $# -le 1 ] || { usage >&2; exit 2; }
output=${1:-fft_plugin.so}
python=${PYTHON:-python3}
cxx=${CXX:-g++-14}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

command -v "$python" > /dev/null || fail "$python not found; set PYTHON"
command -v "${cxx%% *}" > /dev/null || fail "${cxx%% *} not found; set CXX"
# two lines: the directory of PyTorch, and 1 if it uses the new ABI of GCC's C++ library, else 0
about=$("$python" -c '
import os, torch
print(os.path.dirname(torch.__file__))
print(int(torch.compiled_with_cxx11_abi()))') || fail "$python cannot import torch"
torch=${about%$'\n'*} abi=${about##*$'\n'}
[ -e "$torch/include/ATen/ATen.h" ] ||
  fail "PyTorch's headers are not in $torch/include (Debian and Ubuntu: package libtorch-dev)"

# CXX and CXXFLAGS may consist of several words.
read -ra compile <<< "$cxx -std=c++17 ${CXXFLAGS:--O2}"
compile+=(-fPIC -shared -pthread -fvisibility=hidden "-D_GLIBCXX_USE_CXX11_ABI=$abi"
  "-I$here/.." -isystem "$torch/include")
# -z defs: a function that this PyTorch does not have is an error here, not later in a program.
"${compile[@]}" "$here/fft_plugin.cpp" -Wl,-z,defs "-L$torch/lib" -ltorch_cpu -lc10 -o "$output"
