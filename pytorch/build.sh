#!/bin/sh
# build.sh [output]: compiles fft_plugin.cpp for the PyTorch of this machine's Python, or of another one:
#   PYTHON     default python3
#   CXX        default g++-14; clang++ 19 or newer is fine, too
#   CXXFLAGS   default -O2; for a PyTorch whose headers want a newer C++, "-O2 -std=c++20"
# It needs PyTorch's headers (Debian, Ubuntu: libtorch-dev). The library is for this version of PyTorch only; pytorch/check.py tests it.
# -z defs: a function that this PyTorch does not have is an error here, not later in a program.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
flags=$("${PYTHON:-python3}" -c "
import os, torch
where = os.path.dirname(torch.__file__)
print('-D_GLIBCXX_USE_CXX11_ABI=%d -isystem %s/include -L%s/lib' % (torch.compiled_with_cxx11_abi(), where, where))")
# shellcheck disable=SC2086
${CXX:-g++-14} -std=c++17 -fPIC -shared -Wl,-z,defs -pthread -fvisibility=hidden ${CXXFLAGS:--O2} -I"$here/.." "$here/fft_plugin.cpp" $flags -ltorch_cpu -lc10 -o "${1:-fft_plugin.so}"
