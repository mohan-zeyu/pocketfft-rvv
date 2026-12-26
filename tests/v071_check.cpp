// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// v071_check.cpp - a processor with the draft V 0.7.1 (C906, C910, the C920 of the SG2042) under a
// kernel of its vendor that reports V. The library must find out by itself and use the scalar code.
//
// QEMU does not know such a processor, so one without V plays it: the linker wraps getauxval()
// (-Wl,--wrap=getauxval), and a handler of SIGILL executes the instructions that V 0.7.1 has as
// well, vsetvli and the reading of vl and vtype. Any other vector instruction ends the program.
#include "pocketfft_hdronly.h"

#include "common.h"
#include "engine.h"

#include <csignal>
#include <cstring>
#include <sys/auxv.h>
#include <ucontext.h>
#include <unistd.h>

extern "C" unsigned long __real_getauxval(unsigned long type);
extern "C" unsigned long __wrap_getauxval(unsigned long type)
  {
  const unsigned long v_bit = 1UL << ('V' - 'A');
  return __real_getauxval(type) | (type == AT_HWCAP ? v_bit : 0);
  }

namespace
  {

using namespace test;

int emulated_instructions = 0;

struct vector_state
  {
  unsigned long vl, vtype;
  } state;

// vsetvli rd, rs1, vtypei, with vtypei = vediv(6:5) vsew(4:2) vlmul(1:0)
void set_vector_length(std::uint32_t code, const unsigned long *x)
  {
  const unsigned rs1 = (code >> 15) & 31;
  state.vtype = (code >> 20) & 0x7ff;
  if (state.vtype > 0x1f)  // a setting that V 0.7.1 does not have
    {
    state.vtype = 1UL << 63;  // vill
    state.vl = 0;
    return;
    }
  const unsigned long most = (16UL << (state.vtype & 3)) >> ((state.vtype >> 2) & 7);
  state.vl = rs1 != 0 ? std::min(x[rs1], most) : most;
  }

void execute_illegal_instruction(int, siginfo_t *, void *context)
  {
  unsigned long *const x = static_cast<ucontext_t *>(context)->uc_mcontext.__gregs;
  std::uint32_t code;
  std::memcpy(&code, reinterpret_cast<void *>(x[0]), sizeof(code));
  const unsigned rd = (code >> 7) & 31;
  unsigned long result = 0;
  if ((code & 0x8000707f) == 0x00007057)
    {
    set_vector_length(code, x);
    result = state.vl;
    }
  else if ((code & 0xfffff07f) == 0xc2002073)  // csrr rd, vl
    result = state.vl;
  else if ((code & 0xfffff07f) == 0xc2102073)  // csrr rd, vtype
    result = state.vtype;
  else
    {
    static const char message[] = "v071_check: an instruction that V 0.7.1 does not have\n";
    if (write(STDOUT_FILENO, message, sizeof(message) - 1) < 0) std::abort();
    _exit(1);
    }
  ++emulated_instructions;
  if (rd != 0) x[rd] = result;
  x[0] += sizeof(code);
  }

// The transform by its definition
std::complex<double> element(const std::vector<std::complex<double>> &x, size_t k)
  {
  const double pi = 3.141592653589793238462643383279502884;
  const size_t n = x.size();
  std::complex<double> sum = 0;
  for (size_t j = 0; j < n; ++j)
    sum += x[j] * std::polar(1., -2 * pi * double(j * k % n) / double(n));
  return sum;
  }

  }  // namespace

int main()
  {
  struct sigaction action = {};
  action.sa_sigaction = execute_illegal_instruction;
  action.sa_flags = SA_SIGINFO;
  sigaction(SIGILL, &action, nullptr);

  const size_t n = 60;
  std::vector<std::complex<double>> x(n), y(n), want(n);
  for (size_t j = 0; j < n; ++j)
    x[j] = {double(j * j % 7), double(j % 5)};
  const ptrdiff_t stride = sizeof(x[0]);
  pocketfft::c2c<double>({n}, {stride}, {stride}, {0}, true, x.data(), y.data(), 1.);
  for (size_t k = 0; k < n; ++k)
    want[k] = element(x, k);

  results found;
  found.check(
      emulated_instructions == 2, "not exactly the two instructions that ask for the version of V");
  found.check(
      !pocketfft::detail::rvv::enabled(), "the engine takes this processor for one with V 1.0");
  found.check_error<double>(relative_rms_error(reinterpret_cast<const double *>(y.data()),
                                reinterpret_cast<const double *>(want.data()), 2 * n),
      1e-14, "c2c of 60 points");
  return found.summary(code_in_use());
  }
