// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// guard_malloc.cpp - linked into a test program, it puts every heap block between two inaccessible
// pages, so that an access outside of the block ends the program with SIGSEGV. (AddressSanitizer
// does not start in QEMU's user mode.) Freed blocks are unmapped at once, so a use after free ends
// the program, too.
//
// A block ends where the page behind it begins. If the environment variable GUARD_FRONT is set, it
// begins where the page before it ends. Before main() a small block shows that this works.
#include "guard_malloc.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

namespace
  {

const size_t page = 4096;

// The first page of the mapping of a block. The mapping is this page, an inaccessible one, the
// pages with the block, and another inaccessible one.
struct header
  {
  static const std::uint64_t valid = 0x6775617264706167u;
  std::uint64_t mark;  // valid, or this is not one of our blocks
  size_t mapped;       // bytes of the whole mapping
  size_t size;         // of the block
  };

bool blocks_begin_at_guard()
  {
  static const bool yes = std::getenv("GUARD_FRONT") != nullptr;
  return yes;
  }

header &header_of(void *block)
  {
  const std::uintptr_t first_page = reinterpret_cast<std::uintptr_t>(block) & ~(page - 1);
  return *reinterpret_cast<header *>(first_page - 2 * page);
  }

// ---- allocations that fail ----

std::atomic<bool> failing, has_failed, later_ones_fail;
std::atomic<long> allocations_left;
std::atomic<size_t> smallest_to_fail;

bool has_to_fail(size_t size)
  {
  if (!failing || (size < smallest_to_fail)) return false;
  const long left = --allocations_left;
  if ((left > 0) || ((left < 0) && !later_ones_fail)) return false;
  has_failed = true;
  return true;
  }

// ---- blocks ----

void *allocate(size_t size)
  {
  if (has_to_fail(size))
    {
    errno = ENOMEM;
    return nullptr;
    }
  size = std::max<size_t>(size, 1);
  const size_t accessible = (size + page - 1) & ~(page - 1), mapped = accessible + 3 * page;
  void *const mapping =
      mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mapping == MAP_FAILED)
    {
    errno = ENOMEM;
    return nullptr;
    }
  *static_cast<header *>(mapping) = {header::valid, mapped, size};
  char *const begin = static_cast<char *>(mapping) + 2 * page, *const end = begin + accessible;
  mprotect(begin - page, page, PROT_NONE);
  mprotect(end, page, PROT_NONE);
  if (blocks_begin_at_guard()) return begin;
  // As close to the end as the alignment allows that a block of this size can need
  const size_t alignment = std::min<size_t>(size & (~size + 1), 16);
  return end - ((size + alignment - 1) & ~(alignment - 1));
  }

void release(void *block)
  {
  if (block == nullptr) return;
  header &h = header_of(block);
  if (h.mark != header::valid) std::abort();
  munmap(&h, h.mapped);
  }

// ---- a test of the guard pages ----

sigjmp_buf before_access;

bool is_accessible(const volatile char *address)
  {
  if (sigsetjmp(before_access, 1) != 0) return false;
  const char unused = *address;
  static_cast<void>(unused);
  return true;
  }

struct self_test
  {
  self_test()
    {
    struct sigaction action = {}, old = {};
    action.sa_handler = [](int) { siglongjmp(before_access, 1); };
    sigaction(SIGSEGV, &action, &old);
    const size_t size = 48;
    const char *const block = static_cast<const char *>(allocate(size));
    const bool works = is_accessible(block) && is_accessible(block + size - 1) &&
        !is_accessible(blocks_begin_at_guard() ? block - 1 : block + size);
    sigaction(SIGSEGV, &old, nullptr);
    if (works) return;
    static const char message[] = "guard_malloc: a read outside of a block was not noticed\n";
    if (write(STDOUT_FILENO, message, sizeof(message) - 1) < 0) std::abort();
    _exit(1);
    }
  } before_main;

  }  // namespace

void guard_malloc::fail_allocation(long k, bool and_later, size_t min_bytes)
  {
  allocations_left = k;
  later_ones_fail = and_later;
  smallest_to_fail = min_bytes;
  has_failed = false;
  failing = true;
  }

bool guard_malloc::stop_failing()
  {
  failing = false;
  return has_failed;
  }

extern "C"
  {
  void *malloc(size_t size) { return allocate(size); }
  void *calloc(size_t count, size_t size) { return allocate(count * size); }  // new pages are zero
  void free(void *block) { release(block); }
  void *realloc(void *block, size_t size)
    {
    void *const moved = allocate(size);
    if ((block == nullptr) || (moved == nullptr)) return moved;
    std::memcpy(moved, block, std::min(size, header_of(block).size));
    release(block);
    return moved;
    }
  // Pocketfft asks for blocks aligned to 64 bytes in multiples of 64 bytes; those are.
  void *aligned_alloc(size_t, size_t size) { return allocate(size); }
  void *memalign(size_t, size_t size) { return allocate(size); }
  int posix_memalign(void **block, size_t, size_t size)
    {
    *block = allocate(size);
    return *block == nullptr ? ENOMEM : 0;
    }
  }
