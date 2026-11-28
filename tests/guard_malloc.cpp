// guard_malloc.cpp - link into a test program to turn every heap block into its own mapping with an
// inaccessible page on each side, so that an out-of-bounds read or write of a kernel traps (SIGSEGV)
// instead of going unnoticed. Stand-in for AddressSanitizer, which does not start under qemu-riscv64
// user mode. Single-threaded tests only (no locking).
//
//   GUARD_FRONT unset : the block ENDS at the trailing guard page (catches accesses past the end; exact for
//                       sizes that are a multiple of 16, else to the size's own power-of-two granularity)
//   GUARD_FRONT set   : the block STARTS right after the leading guard page (catches accesses before the start)
//   GUARD_SELFTEST=1  : (tests/fftdump) deliberately read one element past a buffer; must die with SIGSEGV
//
// Freed blocks are unmapped at once, so a use after free traps as well.
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

namespace {
const size_t PG = 4096;
struct ent { void *p; void *base; size_t maplen, n; };
const size_t NENT = 1u << 14;
ent tab[NENT];

int front_mode()
  {
  static int m = -1;
  if (m < 0) m = getenv("GUARD_FRONT") ? 1 : 0;
  return m;
  }
ent *find(void *p, bool insert)
  {
  size_t h = (reinterpret_cast<uintptr_t>(p) >> 4) * 0x9E3779B97F4A7C15ull >> 50;
  for (size_t i = 0; i < NENT; ++i)
    {
    ent &e = tab[(h + i) & (NENT - 1)];
    if (e.p == p) return &e;
    if (insert && (e.p == nullptr || e.p == reinterpret_cast<void *>(1))) return &e;
    if (!insert && e.p == nullptr) return nullptr;
    }
  return nullptr;
  }
void *galloc(size_t n)
  {
  if (n == 0) n = 1;
  size_t data = (n + PG - 1) & ~(PG - 1), maplen = data + 2 * PG;
  char *base = static_cast<char *>(mmap(nullptr, maplen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (base == MAP_FAILED) { errno = ENOMEM; return nullptr; }
  mprotect(base, PG, PROT_NONE);
  mprotect(base + PG + data, PG, PROT_NONE);
  char *p;
  if (front_mode()) p = base + PG;
  else
    {
    size_t al = n & (~n + 1);                 // largest power of two dividing n
    if (al > 16) al = 16;
    p = base + PG + data - ((n + al - 1) & ~(al - 1));
    }
  ent *e = find(p, true);
  if (!e) abort();
  *e = ent{p, base, maplen, n};
  return p;
  }
}

extern "C" {
void *malloc(size_t n) { return galloc(n); }
void *calloc(size_t a, size_t b) { return galloc(a * b); }           // fresh anonymous pages are zero
void free(void *p)
  {
  if (!p) return;
  ent *e = find(p, false);
  if (!e) abort();                                                    // not ours: double free or wild pointer
  munmap(e->base, e->maplen);
  e->p = reinterpret_cast<void *>(1);                                 // tombstone
  }
void *realloc(void *p, size_t n)
  {
  if (!p) return galloc(n);
  ent *e = find(p, false);
  if (!e) abort();
  size_t old = e->n;
  void *q = galloc(n);
  if (q) { memcpy(q, p, old < n ? old : n); free(p); }
  return q;
  }
void *aligned_alloc(size_t, size_t n) { return galloc(n); }
void *memalign(size_t, size_t n) { return galloc(n); }
int posix_memalign(void **out, size_t, size_t n) { *out = galloc(n); return *out ? 0 : ENOMEM; }
}
