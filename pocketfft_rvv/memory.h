// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: addresses with offsets in bytes, and scratch memory.

// ---- addresses with offsets in bytes ----

template<typename T>
inline T *bytes_after(void *p, ptrdiff_t bytes)
  {
  return reinterpret_cast<T *>(static_cast<char *>(p) + bytes);
  }
template<typename T>
inline const T *bytes_after(const void *p, ptrdiff_t bytes)
  {
  return reinterpret_cast<const T *>(static_cast<const char *>(p) + bytes);
  }

// The same for functions with vector instructions, which cannot inline the ones above
template<typename T>
POCKETFFT_RVV_INLINE T *bytes_after_v(void *p, ptrdiff_t bytes)
  {
  return reinterpret_cast<T *>(static_cast<char *>(p) + bytes);
  }
template<typename T>
POCKETFFT_RVV_INLINE const T *bytes_after_v(const void *p, ptrdiff_t bytes)
  {
  return reinterpret_cast<const T *>(static_cast<const char *>(p) + bytes);
  }

// Copies n complex numbers, `stride` bytes apart, to an array of real and one of imaginary parts.
template<typename T0>
POCKETFFT_RVV_TARGET void gather_split(T0 *re, T0 *im, const T0 *p, ptrdiff_t stride, size_t n)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < n; k += vl)
    {
    vl = R::setvl(n - k);
    const T0 *const source = bytes_after_v<T0>(p, ptrdiff_t(k) * stride);
    R::store(re + k, R::load_strided(source, stride, vl), vl);
    R::store(im + k, R::load_strided(source + 1, stride, vl), vl);
    }
  }

// ---- scratch memory ----

// unit: a power of two
inline size_t round_up(size_t n, size_t unit) { return (n + unit - 1) & ~(unit - 1); }

// The distance, in elements, between the scratch arrays for lines of this length. The legs of a
// pass are often a multiple of 4 KiB apart. Real and imaginary parts, input and output would then
// all compete for the same sets of the cache; so long arrays begin a quarter of a way apart.
template<typename T0>
inline size_t scratch_distance(size_t length)
  {
  const size_t bytes = length * sizeof(T0);
  const size_t way = tuning::cache_way_bytes(), quarter = way / 4;
  if (bytes <= quarter) return round_up(bytes, tuning::cache_line_bytes()) / sizeof(T0);
  return (quarter + round_up(bytes - quarter, way)) / sizeof(T0);
  }

// The block of memory that a thread keeps for its next transform. glibc returns freed memory of
// this size to the system, and every transform would have its pages mapped and cleared anew.
struct thread_block
  {
  arr<char> memory;
  bool in_use;

  thread_block() : in_use(false) {}
  ~thread_block() { destroyed() = true; }

  static thread_block &mine()
    {
    static thread_local thread_block block;
    return block;
    }
  // Whether this thread's block is gone. When a thread ends, objects that are destroyed after the
  // block may still transform something.
  static bool &destroyed()
    {
    static thread_local bool flag = false;
    return flag;
    }
  };

// Scratch memory for one function. Small amounts are part of this object, on the stack. Larger ones
// are in the thread's block, or on the heap if they are too large for that or if a caller of this
// function uses the block.
template<typename T>
class scratch_memory
  {
  private:
#ifdef POCKETFFT_RVV_EXACT_SCRATCH
  // For tests with guard pages: every block is on the heap and as large as was asked for.
  static constexpr size_t small_bytes = sizeof(double), max_kept_bytes = 0;
#else
  static constexpr size_t small_bytes = tuning::stack_scratch_bytes();
  static constexpr size_t max_kept_bytes = tuning::max_kept_scratch_bytes();
#endif
  static constexpr size_t small_size = small_bytes / sizeof(T);

  alignas(tuning::cache_line_bytes()) T small[small_size];
  thread_block *block;  // null unless this object uses it
  arr<T> heap;
  T *current;
  size_t size;

  // The old memory goes first. arr::resize() alone would do so, too, but keep the address if there
  // is no memory for the new block, and the destructor would free it a second time.
  template<typename Element>
  static void reallocate(arr<Element> &memory, size_t n)
    {
    memory.resize(0);
    memory.resize(n);
    }

  // Whether this object may use the thread's block
  bool claim_block()
    {
    if (block != nullptr) return true;
    if (thread_block::destroyed() || thread_block::mine().in_use) return false;
    block = &thread_block::mine();
    block->in_use = true;
    return true;
    }

  POCKETFFT_NOINLINE void grow(size_t n)
    {
    const size_t bytes = n * sizeof(T);
    if ((bytes <= max_kept_bytes) && claim_block())
      {
      if (block->memory.size() < bytes) reallocate(block->memory, bytes);
      current = reinterpret_cast<T *>(block->memory.data());
      size = block->memory.size() / sizeof(T);
      }
    else
      {
      reallocate(heap, n);
      current = heap.data();
      size = n;
      }
    }

  public:
  scratch_memory() : block(nullptr), current(small), size(small_size) {}
  ~scratch_memory()
    {
    if (block != nullptr) block->in_use = false;
    }
  scratch_memory(const scratch_memory &) = delete;
  scratch_memory &operator=(const scratch_memory &) = delete;

  // Room for at least n elements. What was there before is lost if it has to grow.
  T *get(size_t n)
    {
    if (n > size) grow(n);
    return current;
    }
  };
