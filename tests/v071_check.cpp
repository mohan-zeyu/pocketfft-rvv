// v071_check.cpp - a CPU with the draft V 0.7.1 (C906, C910, the C920 of the SG2042) under a kernel
// of its vendor, which reports 'V' in AT_HWCAP: the library must find out by itself and run its
// scalar code. QEMU does not emulate such a CPU, so one without V plays it: the linker wraps
// getauxval(), and a handler of SIGILL executes the instructions that V 0.7.1 has as well, vsetvli
// and the reading of vl and vtype. Any other vector instruction ends the program.
//   $CXX -O2 -march=rv64gc v071_check.cpp -Wl,--wrap=getauxval        for the dispatch builds; run
//   on a CPU without V
#include "pocketfft_hdronly.h"
#include <csignal>
#include <cstdio>
#include <cstring>
#include <sys/auxv.h>
#include <ucontext.h>
#include <unistd.h>

extern "C" unsigned long __real_getauxval(unsigned long type);
extern "C" unsigned long __wrap_getauxval(unsigned long type)
  {
  return __real_getauxval(type) | (type == AT_HWCAP ? 1UL << ('V' - 'A') : 0);
  }

static int executed;
static void illegal_instruction(int, siginfo_t *, void *context)
  {
  static unsigned long vl, vtype;
  unsigned long *const x = static_cast<ucontext_t *>(context)->uc_mcontext.__gregs;
  unsigned long result;
  uint32_t code;
  std::memcpy(&code, reinterpret_cast<void *>(x[0]), 4);
  if ((code & 0x8000707f) ==
      0x00007057)  // vsetvli rd, rs1, vtypei with vtypei = vediv(6:5) vsew(4:2) vlmul(1:0)
    {
    vtype = (code >> 20) & 0x7ff;
    const unsigned long most = (16UL << (vtype & 3)) >> ((vtype >> 2) & 7),
                        avl = ((code >> 15) & 31) ? x[(code >> 15) & 31] : ~0UL;
    vl = std::min(avl, most);
    if (vtype > 0x1f)
      {
      vtype = 1UL << 63;
      vl = 0;
      }  // vill: a setting that it does not have
    result = vl;
    }
  else if ((code & 0xfffff07f) == 0xc2002073)
    result = vl;  // csrr rd, vl
  else if ((code & 0xfffff07f) == 0xc2102073)
    result = vtype;  // csrr rd, vtype
  else
    {
    static const char message[] = "v071_check: an instruction that V 0.7.1 does not have\n";
    if (write(1, message, sizeof(message) - 1))
      {
      }
    _exit(1);
    }
  ++executed;
  if ((code >> 7) & 31) x[(code >> 7) & 31] = result;
  x[0] += 4;
  }

int main()
  {
  struct sigaction action;
  std::memset(&action, 0, sizeof(action));
  action.sa_sigaction = illegal_instruction;
  action.sa_flags = SA_SIGINFO;
  sigaction(SIGILL, &action, nullptr);
  typedef std::complex<double> C;
  const size_t n = 60;
  std::vector<C> x(n), y(n);
  const double pi = 3.141592653589793238462643383279502884;
  for (size_t j = 0; j < n; ++j)
    x[j] = C(double(j * j % 7), double(j % 5));
  pocketfft::c2c<double>({n}, {sizeof(C)}, {sizeof(C)}, {0}, true, x.data(), y.data(), 1.);
  double e = 0;
  for (size_t k = 0; k < n; ++k)
    {
    C s(0);
    for (size_t j = 0; j < n; ++j)
      s += x[j] * std::polar(1., -2 * pi * double(j * k % n) / double(n));
    e = std::max(e, std::abs(s - y[k]));
    }
  const bool vector_code = pocketfft::detail::rvv::enabled();
  std::printf("v071_check: %d vector instructions executed, path %s, largest error %.1e\n",
      executed, vector_code ? "RVV" : "scalar", e);
  return vector_code || !(e < 1e-11) || (executed == 0);
  }
