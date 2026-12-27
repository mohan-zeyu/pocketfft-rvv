// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// hwcap.cpp - gem5's system call emulation does not tell a program which extensions the processor
// has, so the engine would not find V. This getauxval() does. Link with -Wl,--wrap=getauxval.
#include <sys/auxv.h>

// As in Linux' asm/hwcap.h: a bit for each letter of rv64imafdcv
constexpr unsigned long extension(char letter) { return 1UL << (letter - 'A'); }

extern "C" unsigned long __wrap_getauxval(unsigned long type)
  {
  if (type != AT_HWCAP) return 0;
  return extension('I') | extension('M') | extension('A') | extension('F') | extension('D') |
      extension('C') | extension('V');
  }
