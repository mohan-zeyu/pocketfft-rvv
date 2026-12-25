// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: addresses at a distance in bytes, and scratch memory.

// ---- memory at a distance in bytes ----

template<typename T>
inline T *bytes_after(void *p, ptrdiff_t o)
  {
  return reinterpret_cast<T *>(static_cast<char *>(p) + o);
  }
template<typename T>
inline const T *bytes_after(const void *p, ptrdiff_t o)
  {
  return reinterpret_cast<const T *>(static_cast<const char *>(p) + o);
  }
template<typename T>
POCKETFFT_RVV_INLINE T *bytes_after_v(void *p, ptrdiff_t o)
  {
  return reinterpret_cast<T *>(static_cast<char *>(p) + o);
  }  // in vector code
template<typename T>
POCKETFFT_RVV_INLINE const T *bytes_after_v(const void *p, ptrdiff_t o)
  {
  return reinterpret_cast<const T *>(static_cast<const char *>(p) + o);
  }
// one line of complex numbers st bytes apart -> separate arrays
template<typename T0>
POCKETFFT_RVV_TARGET void gather_split(T0 *r, T0 *i, const T0 *p, ptrdiff_t st, size_t n)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < n; k += vl)
    {
    vl = R::setvl(n - k);
    R::store(r + k, R::load_strided(bytes_after_v<T0>(p, ptrdiff_t(k) * st), st, vl), vl);
    R::store(i + k, R::load_strided(bytes_after_v<T0>(p, ptrdiff_t(k) * st) + 1, st, vl), vl);
    }
  }

// ---- scratch memory ----

// Distance of the scratch arrays of a line of len elements. The legs of a pass are often multiples
// of 4 KiB apart; so that re, im, input and output do not all compete for the same cache set, long
// arrays start 1 KiB apart modulo 4 KiB.
template<typename T0>
inline size_t scratch_distance(size_t len)
  {
  const size_t b = len * sizeof(T0);
  return (b <= 1024 ? (b + 63) & ~size_t(63) : 1024 + ((b - 1024 + 4095) & ~size_t(4095))) /
      sizeof(T0);
  }
// Scratch memory. Small amounts are part of the object, on the stack: malloc would cost as much as
// a short transform. Of larger ones each thread keeps one block for its next transform; glibc gives
// freed memory of that size back to the system, so that every transform would have to have its
// pages mapped and cleared anew.
struct thread_block
  {
#ifdef POCKETFFT_RVV_EXACT_SCRATCH  // for tests with guard pages: every block is on the heap and as
                                    // large as was asked for
  static constexpr size_t limit = 0, stack = sizeof(double);
#else
  static constexpr size_t limit = size_t(1) << 20;  // bytes that a thread may keep
  static constexpr size_t stack = 4096;             // bytes that each function has on the stack
#endif
  arr<char> mem;
  bool used;
  thread_block() : used(false) {}
  ~thread_block() { gone() = true; }
  static thread_block &mine()
    {
    static thread_local thread_block b;
    return b;
    }
  // At the end of a thread its block may go before other objects whose destructors transform
  // something.
  static bool &gone()
    {
    static thread_local bool g = false;
    return g;
    }
  };
// The old block goes first, to keep the peak low. arr::resize alone would keep its address if there
// is no memory for the new one.
template<typename T>
void grow(arr<T> &a, size_t n)
  {
  a.resize(0);
  a.resize(n);
  }
template<typename T>
class scratch_memory
  {
  private:
  static constexpr size_t small = thread_block::stack / sizeof(T);
  alignas(64) T own[small];
  arr<T> heap;
  thread_block *kept;
  T *p;
  size_t sz;
  scratch_memory(const scratch_memory &) = delete;
  scratch_memory &operator=(const scratch_memory &) = delete;

  public:
  scratch_memory() : kept(nullptr), p(own), sz(small) {}
  ~scratch_memory()
    {
    if (kept) kept->used = false;
    }
  // at least n elements; what was there before is lost if the block has to grow
  T *get(size_t n)
    {
    if (n <= sz) return p;
    const size_t bytes = n * sizeof(T);
    if ((bytes <= thread_block::limit) &&
        (kept || (!thread_block::gone() && !thread_block::mine().used)))
      {
      if (!kept)
        {
        kept = &thread_block::mine();
        kept->used = true;
        }
      if (kept->mem.size() < bytes) grow(kept->mem, bytes);
      p = reinterpret_cast<T *>(kept->mem.data());
      sz = kept->mem.size() / sizeof(T);
      }
    else
      {
      grow(heap, n);
      p = heap.data();
      sz = n;
      }
    return p;
    }
  };
