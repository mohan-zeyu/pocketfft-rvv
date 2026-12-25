/*
This file is part of pocketfft.

Copyright (C) 2010-2024 Max-Planck-Society
Copyright (C) 2019-2020 Peter Bell

For the odd-sized DCT-IV transforms:
  Copyright (C) 2003, 2007-14 Matteo Frigo
  Copyright (C) 2003, 2007-14 Massachusetts Institute of Technology

For the prev_good_size search:
  Copyright (C) 2024 Tan Ping Liang, Peter Bell

For the safeguards against integer overflow in good_size search:
  Copyright (C) 2024 Cris Luengo

Authors: Martin Reinecke, Peter Bell

All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifndef POCKETFFT_HDRONLY_H
#define POCKETFFT_HDRONLY_H

#ifndef __cplusplus
#error This file is C++ and requires a C++ compiler.
#endif

#if !(__cplusplus >= 201103L || (defined(_MSVC_LANG) && _MSVC_LANG >= 201103L))
#error This file requires at least C++11 support.
#endif

#ifndef POCKETFFT_NAMESPACE
#define POCKETFFT_NAMESPACE pocketfft
#endif

#ifndef POCKETFFT_CACHE_SIZE
#define POCKETFFT_CACHE_SIZE 0
#endif

#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <memory>
#include <vector>
#include <complex>
#include <algorithm>
#include <limits>
#if POCKETFFT_CACHE_SIZE!=0
#include <array>
#include <mutex>
#endif

#ifdef POCKETFFT_NO_EXCEPTIONS
#  include <cstdio>
  namespace POCKETFFT_NAMESPACE {
  namespace detail {
  [[noreturn]] inline void handle_fatal_error(const std::exception & e)
    {
    std::fprintf(stderr, "pocketfft: %s\n", e.what());
    std::abort();
    }
  }
  }
#  define POCKETFFT_THROW(exception) POCKETFFT_NAMESPACE::detail::handle_fatal_error(exception)
#else
#  define POCKETFFT_THROW(exception) throw exception
#endif

#ifndef POCKETFFT_NO_MULTITHREADING
#include <mutex>
#include <condition_variable>
#include <thread>
#include <queue>
#include <atomic>
#include <functional>
#include <new>

#ifdef POCKETFFT_PTHREADS
#  include <pthread.h>
#endif
#endif

#if defined(__riscv)
// ---- begin pocketfft_rvv/config.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: decides whether and how the engine is compiled, and gives it a name.
//
// pocketfft_hdronly.h includes this file before it opens its namespaces, because of the system
// headers. There is no include guard: pocketfft_rvv.h undefines most of these macros at its end,
// and a program may include the library again under another POCKETFFT_NAMESPACE.
//
// What it defines if the engine can be compiled, and nothing otherwise:
//   POCKETFFT_RVV            1
//   POCKETFFT_RVV_ABI        the name of the inline namespace around pocketfft::detail
//   POCKETFFT_RVV_DISPATCH   1 if this file is compiled without V: the engine is chosen at run time
//   POCKETFFT_RVV_TARGET     before every function that contains vector instructions
//   POCKETFFT_RVV_INLINE     before every small function that vector code calls

#undef POCKETFFT_RVV
#undef POCKETFFT_RVV_ABI
#undef POCKETFFT_RVV_MODE
#undef POCKETFFT_RVV_NAME_THREADS
#undef POCKETFFT_RVV_NAME_PLANS
#undef POCKETFFT_RVV_NAME_MEMORY
#undef POCKETFFT_RVV_NAME_ERRORS

// The version of the engine, also for programs. It is part of POCKETFFT_RVV_ABI, so that libraries
// with different versions can live in one process: raise it with every change of the engine
// (scripts/make_single_header.py checks this).
#define POCKETFFT_RVV_VERSION_MAJOR 2
#define POCKETFFT_RVV_VERSION_MINOR 0
#define POCKETFFT_RVV_VERSION_PATCH 0

#if defined(__riscv) && !defined(POCKETFFT_NO_RVV) && !defined(POCKETFFT_NO_VECTORS)
#  if defined(__riscv_vector)
// The whole file is compiled with V. Zve32x and the like, the subsets of V for embedded cores,
// define __riscv_vector as well; they are not enough.
#    if defined(__riscv_v_intrinsic) && (__riscv_v_intrinsic >= 12000) && \
        defined(__riscv_v_elen_fp) && (__riscv_v_elen_fp >= 64)
#      define POCKETFFT_RVV 1
#      define POCKETFFT_RVV_MODE _static
#      define POCKETFFT_RVV_TARGET
#    endif
#  elif defined(__linux__) && (__riscv_xlen == 64) && defined(__riscv_flen) && (__riscv_flen >= 64)
// Compiled without V. These compilers accept vector intrinsics in functions with a target
// attribute.
#    if (defined(__clang__) && (__clang_major__ >= 19)) || \
        (!defined(__clang__) && defined(__GNUC__) && (__GNUC__ >= 14))
#      define POCKETFFT_RVV 1
#      define POCKETFFT_RVV_DISPATCH 1
#      define POCKETFFT_RVV_MODE _dispatch
#      define POCKETFFT_RVV_TARGET __attribute__((target("arch=+v")))
#    endif
#  endif
#endif

#ifdef POCKETFFT_RVV

// GCC leaves functions with vector arguments out of line, because its estimate of their size is far
// too high. And it never inlines a function without V into one with V: std::min() would be a call
// in every iteration of a loop, with vector registers saved around it.
#  define POCKETFFT_RVV_INLINE inline __attribute__((always_inline)) POCKETFFT_RVV_TARGET

// The files of a program may be compiled with different options, but functions of the same name are
// linked only once. So every option that changes a plan or a shared function is part of the name.
#  if defined(POCKETFFT_NO_MULTITHREADING)
#    define POCKETFFT_RVV_NAME_THREADS _1thread
#  elif defined(POCKETFFT_THREAD_MAP)
#    define POCKETFFT_RVV_NAME_THREADS _own_threads
#  elif defined(POCKETFFT_PTHREADS)
#    define POCKETFFT_RVV_NAME_THREADS _pthreads
#  else
#    define POCKETFFT_RVV_NAME_THREADS
#  endif
#  if defined(POCKETFFT_GET_PLAN)
#    define POCKETFFT_RVV_NAME_PLANS _own_plans
#  elif defined(POCKETFFT_CACHE_SIZE) && (POCKETFFT_CACHE_SIZE != 0)
#    define POCKETFFT_RVV_NAME_PLANS _cache
#  else
#    define POCKETFFT_RVV_NAME_PLANS
#  endif
#  if defined(POCKETFFT_USE_POSIX_MEMALIGN)
#    define POCKETFFT_RVV_NAME_MEMORY _memalign
#  else
#    define POCKETFFT_RVV_NAME_MEMORY
#  endif
#  if defined(POCKETFFT_NO_EXCEPTIONS)
#    define POCKETFFT_RVV_NAME_ERRORS _abort
#  else
#    define POCKETFFT_RVV_NAME_ERRORS
#  endif
#  define POCKETFFT_RVV_JOIN(major, minor, patch, mode, threads, plans, memory, errors) \
    rvv_##major##_##minor##_##patch##mode##threads##plans##memory##errors
#  define POCKETFFT_RVV_NAME(...) POCKETFFT_RVV_JOIN(__VA_ARGS__)
#  define POCKETFFT_RVV_ABI                                                          \
    POCKETFFT_RVV_NAME(POCKETFFT_RVV_VERSION_MAJOR, POCKETFFT_RVV_VERSION_MINOR,     \
        POCKETFFT_RVV_VERSION_PATCH, POCKETFFT_RVV_MODE, POCKETFFT_RVV_NAME_THREADS, \
        POCKETFFT_RVV_NAME_PLANS, POCKETFFT_RVV_NAME_MEMORY, POCKETFFT_RVV_NAME_ERRORS)

#  include <riscv_vector.h>
#  include <atomic>
#  include <cmath>
#  include <cstddef>
#  include <cstdint>
#  include <cstdlib>
#  include <cstring>
#  include <initializer_list>
#  include <limits>
#  include <type_traits>
#  if defined(__linux__)
#    include <sys/auxv.h>
#  endif

#endif  // POCKETFFT_RVV
// ---- end pocketfft_rvv/config.h ----
#endif

#if defined(__GNUC__)
#define POCKETFFT_NOINLINE __attribute__((noinline))
#define POCKETFFT_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define POCKETFFT_NOINLINE __declspec(noinline)
#define POCKETFFT_RESTRICT __restrict
#else
#define POCKETFFT_NOINLINE
#define POCKETFFT_RESTRICT
#endif

namespace POCKETFFT_NAMESPACE {

namespace detail {
#ifdef POCKETFFT_RVV
// The plans look different than without the engine. This namespace keeps them apart from those in
// other files or libraries of the same program that were compiled without it, with other options,
// or with another version.
inline namespace POCKETFFT_RVV_ABI {
#endif
using std::size_t;
using std::ptrdiff_t;

// Always use std:: for <cmath> functions
template <typename T> T cos(T) = delete;
template <typename T> T sin(T) = delete;
template <typename T> T sqrt(T) = delete;

using shape_t = std::vector<size_t>;
using stride_t = std::vector<ptrdiff_t>;

constexpr bool FORWARD  = true,
               BACKWARD = false;

// only enable vector support for gcc>=5.0 and clang>=5.0
#ifndef POCKETFFT_NO_VECTORS
#define POCKETFFT_NO_VECTORS
#if defined(__INTEL_COMPILER)
// do nothing. This is necessary because this compiler also sets __GNUC__.
#elif defined(__clang__)
// AppleClang has their own version numbering
#ifdef __apple_build_version__
#  if (__clang_major__ > 9) || (__clang_major__ == 9 && __clang_minor__ >= 1)
#     undef POCKETFFT_NO_VECTORS
#  endif
#elif __clang_major__ >= 5
#  undef POCKETFFT_NO_VECTORS
#endif
#elif defined(__GNUC__)
#if __GNUC__>=5
#undef POCKETFFT_NO_VECTORS
#endif
#endif
#endif

template<typename T> struct VLEN { static constexpr size_t val=1; };

#ifndef POCKETFFT_NO_VECTORS
#ifdef POCKETFFT_RVV
// The backend batches lines by itself and the generic vector code is not compiled. VLEN only tells the users of this header
// from how many lines on one call for all of them pays off: NumPy hands over its rows at once if there are so many.
template<> struct VLEN<float> { static constexpr size_t val=8; };
template<> struct VLEN<double> { static constexpr size_t val=8; };
#elif (defined(__AVX512F__))
template<> struct VLEN<float> { static constexpr size_t val=16; };
template<> struct VLEN<double> { static constexpr size_t val=8; };
#elif (defined(__AVX__))
template<> struct VLEN<float> { static constexpr size_t val=8; };
template<> struct VLEN<double> { static constexpr size_t val=4; };
#elif (defined(__SSE2__))
template<> struct VLEN<float> { static constexpr size_t val=4; };
template<> struct VLEN<double> { static constexpr size_t val=2; };
#elif (defined(__VSX__))
template<> struct VLEN<float> { static constexpr size_t val=4; };
template<> struct VLEN<double> { static constexpr size_t val=2; };
#elif (defined(__ARM_NEON__) || defined(__ARM_NEON))
template<> struct VLEN<float> { static constexpr size_t val=4; };
template<> struct VLEN<double> { static constexpr size_t val=2; };
#elif (defined(__riscv_vector) || defined(__riscv_v_intrinsic))
template<> struct VLEN<float> { static constexpr size_t val=8; };
template<> struct VLEN<double> { static constexpr size_t val=4; };
#else
#define POCKETFFT_NO_VECTORS
#endif
#endif

// std::aligned_alloc is a bit cursed ... it doesn't exist on MacOS < 10.15
// and in musl, and other OSes seem to have even more peculiarities.
// Let's unconditionally work around it for now.
#if defined(POCKETFFT_USE_POSIX_MEMALIGN) && (defined(__APPLE__) || defined(__unix__))
// Use posix_memalign on POSIX systems when explicitly enabled.
// The portable aligned_alloc below stores metadata at ptr[-1], which conflicts
// with ASAN's heap redzone and causes intermittent bus errors.
inline void *aligned_alloc(size_t align, size_t size)
  {
  align = std::max(align, sizeof(void*)); // posix_memalign requires align >= sizeof(void*)
  void *ptr = nullptr;
  if (posix_memalign(&ptr, align, size) != 0)
    POCKETFFT_THROW(std::bad_alloc());
  return ptr;
  }
inline void aligned_dealloc(void *ptr)
    { free(ptr); }
#else
# if 0
//#if (__cplusplus >= 201703L) && (!defined(__MINGW32__)) && (!defined(_MSC_VER)) && (__MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_X_VERSION_10_15)
inline void *aligned_alloc(size_t align, size_t size)
  {
  // aligned_alloc() requires that the requested size is a multiple of "align"
  void *ptr = ::aligned_alloc(align,(size+align-1)&(~(align-1)));
  if (!ptr) POCKETFFT_THROW(std::bad_alloc());
  return ptr;
  }
inline void aligned_dealloc(void *ptr)
    { free(ptr); }
#else // portable emulation
inline void *aligned_alloc(size_t align, size_t size)
  {
  align = std::max(align, alignof(max_align_t));
  void *ptr = malloc(size+align);
  if (!ptr) POCKETFFT_THROW(std::bad_alloc());
  void *res = reinterpret_cast<void *>
    ((reinterpret_cast<uintptr_t>(ptr) & ~(uintptr_t(align-1))) + uintptr_t(align));
  (reinterpret_cast<void**>(res))[-1] = ptr;
  return res;
  }
inline void aligned_dealloc(void *ptr)
  { if (ptr) free((reinterpret_cast<void**>(ptr))[-1]); }
# endif
#endif

template<typename T> class arr
  {
  private:
    T *p;
    size_t sz;

#if defined(POCKETFFT_NO_VECTORS) && !defined(POCKETFFT_RVV)
    static T *ralloc(size_t num)
      {
      if (num==0) return nullptr;
      void *res = malloc(num*sizeof(T));
      if (!res) POCKETFFT_THROW(std::bad_alloc());
      return reinterpret_cast<T *>(res);
      }
    static void dealloc(T *ptr)
      { free(ptr); }
#else
    static T *ralloc(size_t num)
      {
      if (num==0) return nullptr;
      void *ptr = aligned_alloc(64, num*sizeof(T));
      return static_cast<T*>(ptr);
      }
    static void dealloc(T *ptr)
      { aligned_dealloc(ptr); }
#endif

  public:
    arr() : p(nullptr), sz(0) {}
    explicit arr(size_t n) : p(ralloc(n)), sz(n) {}
    arr(arr &&other) noexcept
      : p(other.p), sz(other.sz)
      { other.p=nullptr; other.sz=0; }
#ifdef POCKETFFT_RVV
    arr &operator=(arr &&other) noexcept      // for the plans of the backend: pocketfft_c and pocketfft_r can be moved
      { std::swap(p, other.p); std::swap(sz, other.sz); return *this; }
#endif
    ~arr() { dealloc(p); }

    void resize(size_t n)
      {
      if (n==sz) return;
      dealloc(p);
      p = ralloc(n);
      sz = n;
      }

    T &operator[](size_t idx) { return p[idx]; }
    const T &operator[](size_t idx) const { return p[idx]; }

    T *data() { return p; }
    const T *data() const { return p; }

    size_t size() const { return sz; }
  };

template<typename T> struct cmplx {
  T r, i;
  cmplx() = default;
  cmplx(T r_, T i_) : r(r_), i(i_) {}
  void Set(T r_, T i_) { r=r_; i=i_; }
  void Set(T r_) { r=r_; i=T(0); }
  cmplx &operator+= (const cmplx &other)
    { r+=other.r; i+=other.i; return *this; }
  template<typename T2>cmplx &operator*= (T2 other)
    { r*=other; i*=other; return *this; }
  template<typename T2>cmplx &operator*= (const cmplx<T2> &other)
    {
    T tmp = r*other.r - i*other.i;
    i = r*other.i + i*other.r;
    r = tmp;
    return *this;
    }
  template<typename T2>cmplx &operator+= (const cmplx<T2> &other)
    { r+=other.r; i+=other.i; return *this; }
  template<typename T2>cmplx &operator-= (const cmplx<T2> &other)
    { r-=other.r; i-=other.i; return *this; }
  template<typename T2> auto operator* (const T2 &other) const
    -> cmplx<decltype(r*other)>
    { return {r*other, i*other}; }
  template<typename T2> auto operator+ (const cmplx<T2> &other) const
    -> cmplx<decltype(r+other.r)>
    { return {r+other.r, i+other.i}; }
  template<typename T2> auto operator- (const cmplx<T2> &other) const
    -> cmplx<decltype(r+other.r)>
    { return {r-other.r, i-other.i}; }
  template<typename T2> auto operator* (const cmplx<T2> &other) const
    -> cmplx<decltype(r+other.r)>
    { return {r*other.r-i*other.i, r*other.i + i*other.r}; }
  template<bool fwd, typename T2> auto special_mul (const cmplx<T2> &other) const
    -> cmplx<decltype(r+other.r)>
    {
    using Tres = cmplx<decltype(r+other.r)>;
    return fwd ? Tres(r*other.r+i*other.i, i*other.r-r*other.i)
               : Tres(r*other.r-i*other.i, r*other.i+i*other.r);
    }
};
template<typename T> inline void PM(T &a, T &b, T c, T d)
  { a=c+d; b=c-d; }
template<typename T> inline void PMINPLACE(T &a, T &b)
  { T t = a; a+=b; b=t-b; }
template<typename T> inline void MPINPLACE(T &a, T &b)
  { T t = a; a-=b; b=t+b; }
template<typename T> cmplx<T> conj(const cmplx<T> &a)
  { return {a.r, -a.i}; }
template<bool fwd, typename T, typename T2> void special_mul (const cmplx<T> &v1, const cmplx<T2> &v2, cmplx<T> &res)
  {
  res = fwd ? cmplx<T>(v1.r*v2.r+v1.i*v2.i, v1.i*v2.r-v1.r*v2.i)
            : cmplx<T>(v1.r*v2.r-v1.i*v2.i, v1.r*v2.i+v1.i*v2.r);
  }

template<typename T> void ROT90(cmplx<T> &a)
  { auto tmp_=a.r; a.r=-a.i; a.i=tmp_; }
template<bool fwd, typename T> void ROTX90(cmplx<T> &a)
  { auto tmp_= fwd ? -a.r : a.r; a.r = fwd ? a.i : -a.i; a.i=tmp_; }

//
// twiddle factor section
//
template<typename T> class sincos_2pibyn
  {
  private:
    using Thigh = typename std::conditional<(sizeof(T)>sizeof(double)), T, double>::type;
    size_t N, mask, shift;
    arr<cmplx<Thigh>> v1, v2;

    static cmplx<Thigh> calc(size_t x, size_t n, Thigh ang)
      {
      x<<=3;
      if (x<4*n) // first half
        {
        if (x<2*n) // first quadrant
          {
          if (x<n) return cmplx<Thigh>(std::cos(Thigh(x)*ang), std::sin(Thigh(x)*ang));
          return cmplx<Thigh>(std::sin(Thigh(2*n-x)*ang), std::cos(Thigh(2*n-x)*ang));
          }
        else // second quadrant
          {
          x-=2*n;
          if (x<n) return cmplx<Thigh>(-std::sin(Thigh(x)*ang), std::cos(Thigh(x)*ang));
          return cmplx<Thigh>(-std::cos(Thigh(2*n-x)*ang), std::sin(Thigh(2*n-x)*ang));
          }
        }
      else
        {
        x=8*n-x;
        if (x<2*n) // third quadrant
          {
          if (x<n) return cmplx<Thigh>(std::cos(Thigh(x)*ang), -std::sin(Thigh(x)*ang));
          return cmplx<Thigh>(std::sin(Thigh(2*n-x)*ang), -std::cos(Thigh(2*n-x)*ang));
          }
        else // fourth quadrant
          {
          x-=2*n;
          if (x<n) return cmplx<Thigh>(-std::sin(Thigh(x)*ang), -std::cos(Thigh(x)*ang));
          return cmplx<Thigh>(-std::cos(Thigh(2*n-x)*ang), -std::sin(Thigh(2*n-x)*ang));
          }
        }
      }

  public:
    POCKETFFT_NOINLINE explicit sincos_2pibyn(size_t n)
      : N(n)
      {
      constexpr auto pi = 3.141592653589793238462643383279502884197L;
      Thigh ang = Thigh(0.25L*pi/n);
      size_t nval = (n+2)/2;
      shift = 1;
      while((size_t(1)<<shift)*(size_t(1)<<shift) < nval) ++shift;
      mask = (size_t(1)<<shift)-1;
      v1.resize(mask+1);
      v1[0].Set(Thigh(1), Thigh(0));
      for (size_t i=1; i<v1.size(); ++i)
        v1[i]=calc(i,n,ang);
      v2.resize((nval+mask)/(mask+1));
      v2[0].Set(Thigh(1), Thigh(0));
      for (size_t i=1; i<v2.size(); ++i)
        v2[i]=calc(i*(mask+1),n,ang);
      }

    cmplx<T> operator[](size_t idx) const
      {
      if (2*idx<=N)
        {
        auto x1=v1[idx&mask], x2=v2[idx>>shift];
        return cmplx<T>(T(x1.r*x2.r-x1.i*x2.i), T(x1.r*x2.i+x1.i*x2.r));
        }
      idx = N-idx;
      auto x1=v1[idx&mask], x2=v2[idx>>shift];
      return cmplx<T>(T(x1.r*x2.r-x1.i*x2.i), -T(x1.r*x2.i+x1.i*x2.r));
      }
  };

struct util // hack to avoid duplicate symbols
  {
  static POCKETFFT_NOINLINE size_t largest_prime_factor (size_t n)
    {
    size_t res=1;
    while ((n&1)==0)
      { res=2; n>>=1; }
    for (size_t x=3; x*x<=n; x+=2)
      while ((n%x)==0)
        { res=x; n/=x; }
    if (n>1) res=n;
    return res;
    }

  static POCKETFFT_NOINLINE double cost_guess (size_t n)
    {
    constexpr double lfp=1.1; // penalty for non-hardcoded larger factors
    size_t ni=n;
    double result=0.;
    while ((n&1)==0)
      { result+=2; n>>=1; }
    for (size_t x=3; x*x<=n; x+=2)
      while ((n%x)==0)
        {
        result+= (x<=5) ? double(x) : lfp*double(x); // penalize larger prime factors
        n/=x;
        }
    if (n>1) result+=(n<=5) ? double(n) : lfp*double(n);
    return result*double(ni);
    }

  /* inner workings of good_size_cmplx() */
  template<typename UIntT>
  static POCKETFFT_NOINLINE UIntT good_size_cmplx_typed(UIntT n)
    {
    static_assert(std::numeric_limits<UIntT>::is_integer && (!std::numeric_limits<UIntT>::is_signed),
      "type must be unsigned integer");
    if (n<=12) return n;
    if (n>std::numeric_limits<UIntT>::max()/11/2)
      {
      // The algorithm below doesn't work for this value, the multiplication can overflow.
      if (sizeof(UIntT)<sizeof(std::uint64_t))
        {
        // We can try using this algorithm with 64-bit integers:
        auto res = good_size_cmplx_typed<std::uint64_t>(n);
        if (res<=std::numeric_limits<UIntT>::max())
          return static_cast<UIntT>(res);
        }
      // Otherwise, this size is ridiculously large, people shouldn't be computing FFTs this large.
      POCKETFFT_THROW(std::runtime_error("FFT size is too large."));
      }

    UIntT bestfac=2*n;
    for (UIntT f11=1; f11<bestfac; f11*=11)
      for (UIntT f117=f11; f117<bestfac; f117*=7)
        for (UIntT f1175=f117; f1175<bestfac; f1175*=5)
          {
          UIntT x=f1175;
          while (x<n) x*=2;
          for (;;)
            {
            if (x<n)
              x*=3;
            else if (x>n)
              {
              if (x<bestfac) bestfac=x;
              if (x&1) break;
              x>>=1;
              }
            else
              return n;
            }
          }
    return bestfac;
    }
  /* returns the smallest composite of 2, 3, 5, 7 and 11 which is >= n */
  static POCKETFFT_NOINLINE size_t good_size_cmplx(size_t n)
    {
    return good_size_cmplx_typed(n);
    }
  /* returns the smallest composite of 2, 3, 5, 7 and 11 which is >= n
     and a multiple of required_factor. */
  static POCKETFFT_NOINLINE size_t good_size_cmplx(size_t n,
    size_t required_factor)
    {
    if (required_factor<1)
      POCKETFFT_THROW(std::runtime_error("required factor must not be 0"));
    return good_size_cmplx((n+required_factor-1)/required_factor) * required_factor;
    }

  /* inner workings of good_size_real() */
  template<typename UIntT>
  static POCKETFFT_NOINLINE UIntT good_size_real_typed(UIntT n)
    {
    static_assert(std::numeric_limits<UIntT>::is_integer && (!std::numeric_limits<UIntT>::is_signed),
      "type must be unsigned integer");
    if (n<=6) return n;
    if (n>std::numeric_limits<UIntT>::max()/5/2)
    {
      // The algorithm below doesn't work for this value, the multiplication can overflow.
      if (sizeof(UIntT)<sizeof(std::uint64_t))
        {
        // We can try using this algorithm with 64-bit integers:
        std::uint64_t res = good_size_real_typed<std::uint64_t>(n);
        if (res<=std::numeric_limits<UIntT>::max())
          return static_cast<UIntT>(res);
        }
      // Otherwise, this size is ridiculously large, people shouldn't be computing FFTs this large.
      POCKETFFT_THROW(std::runtime_error("FFT size is too large."));
    }

    UIntT bestfac=2*n;
    for (UIntT f5=1; f5<bestfac; f5*=5)
      {
      UIntT x = f5;
      while (x<n) x *= 2;
      for (;;)
        {
        if (x<n)
          x*=3;
        else if (x>n)
          {
          if (x<bestfac) bestfac=x;
          if (x&1) break;
          x>>=1;
          }
        else
          return n;
        }
      }
    return bestfac;
    }
  /* returns the smallest composite of 2, 3, 5 which is >= n */
  static POCKETFFT_NOINLINE size_t good_size_real(size_t n)
    {
    return good_size_real_typed(n);
    }
  /* returns the smallest composite of 2, 3, 5 which is >= n
     and a multiple of required_factor. */
  static POCKETFFT_NOINLINE size_t good_size_real(size_t n,
    size_t required_factor)
    {
    if (required_factor<1)
      POCKETFFT_THROW(std::runtime_error("required factor must not be 0"));
    return good_size_real((n+required_factor-1)/required_factor) * required_factor;
    }

  /* inner workings of prev_good_size_cmplx() */
  template<typename UIntT>
  static POCKETFFT_NOINLINE UIntT prev_good_size_cmplx_typed(UIntT n)
    {
    static_assert(std::numeric_limits<UIntT>::is_integer && (!std::numeric_limits<UIntT>::is_signed),
      "type must be unsigned integer");
    if (n<=12) return n;
    if (n>std::numeric_limits<UIntT>::max()/11)
    {
      // The algorithm below doesn't work for this value, the multiplication can overflow.
      if (sizeof(UIntT)<sizeof(std::uint64_t))
      {
        // We can try using this algorithm with 64-bit integers:
        auto res = prev_good_size_cmplx_typed<std::uint64_t>(n);
        if (res<=std::numeric_limits<UIntT>::max())
          return static_cast<UIntT>(res);
      }
      // Otherwise, this size is ridiculously large, people shouldn't be computing FFTs this large.
      POCKETFFT_THROW(std::runtime_error("FFT size is too large."));
    }

    UIntT bestfound = 1;
    for (UIntT f11 = 1;f11 <= n; f11 *= 11)
      for (UIntT f117 = f11; f117 <= n; f117 *= 7)
        for (UIntT f1175 = f117; f1175 <= n; f1175 *= 5)
          {
          UIntT x = f1175;
          while (x*2 <= n) x *= 2;
          if (x > bestfound) bestfound = x;
          while (true)
            {
            if (x * 3 <= n) x *= 3;
            else if (x % 2 == 0) x /= 2;
            else break;

            if (x > bestfound) bestfound = x;
            }
          }
    return bestfound;
    }
  /* returns the largest composite of 2, 3, 5, 7 and 11 which is <= n */
  static POCKETFFT_NOINLINE size_t prev_good_size_cmplx(size_t n)
    {
    return prev_good_size_cmplx_typed(n);
    }

  /* inner workings of prev_good_size_real() */
  template<typename UIntT>
  static POCKETFFT_NOINLINE UIntT prev_good_size_real_typed(UIntT n)
    {
    static_assert(std::numeric_limits<UIntT>::is_integer && (!std::numeric_limits<UIntT>::is_signed),
      "type must be unsigned integer");
    if (n<=6) return n;
    if (n>std::numeric_limits<UIntT>::max()/5)
    {
      // The algorithm below doesn't work for this value, the multiplication can overflow.
      if (sizeof(UIntT)<sizeof(std::uint64_t))
      {
        // We can try using this algorithm with 64-bit integers:
        auto res = prev_good_size_real_typed<std::uint64_t>(n);
        if (res<=std::numeric_limits<UIntT>::max())
          return static_cast<UIntT>(res);
      }
      // Otherwise, this size is ridiculously large, people shouldn't be computing FFTs this large.
      POCKETFFT_THROW(std::runtime_error("FFT size is too large."));
    }

    UIntT bestfound = 1;
    for (UIntT f5 = 1; f5 <= n; f5 *= 5)
      {
      UIntT x = f5;
      while (x*2 <= n) x *= 2;
      if (x > bestfound) bestfound = x;
      while (true)
        {
        if (x * 3 <= n) x *= 3;
        else if (x % 2 == 0) x /= 2;
        else break;

        if (x > bestfound) bestfound = x;
        }
      }
    return bestfound;
    }
  /* returns the largest composite of 2, 3, 5 which is <= n */
  static POCKETFFT_NOINLINE size_t prev_good_size_real(size_t n)
    {
    return prev_good_size_real_typed(n);
    }

  static size_t prod(const shape_t &shape)
    {
    size_t res=1;
    for (auto sz: shape)
      res*=sz;
    return res;
    }

  static POCKETFFT_NOINLINE void sanity_check(const shape_t &shape,
    const stride_t &stride_in, const stride_t &stride_out, bool inplace)
    {
    auto ndim = shape.size();
    if (ndim<1) POCKETFFT_THROW(std::runtime_error("ndim must be >= 1"));
    if ((stride_in.size()!=ndim) || (stride_out.size()!=ndim))
      POCKETFFT_THROW(std::runtime_error("stride dimension mismatch"));
    if (inplace && (stride_in!=stride_out))
      POCKETFFT_THROW(std::runtime_error("stride mismatch"));
    }

  static POCKETFFT_NOINLINE void sanity_check(const shape_t &shape,
    const stride_t &stride_in, const stride_t &stride_out, bool inplace,
    const shape_t &axes)
    {
    sanity_check(shape, stride_in, stride_out, inplace);
    auto ndim = shape.size();
    shape_t tmp(ndim,0);
    for (auto ax : axes)
      {
      if (ax>=ndim) POCKETFFT_THROW(std::invalid_argument("bad axis number"));
      if (++tmp[ax]>1) POCKETFFT_THROW(std::invalid_argument("axis specified repeatedly"));
      }
    }

  static POCKETFFT_NOINLINE void sanity_check(const shape_t &shape,
    const stride_t &stride_in, const stride_t &stride_out, bool inplace,
    size_t axis)
    {
    sanity_check(shape, stride_in, stride_out, inplace);
    if (axis>=shape.size()) POCKETFFT_THROW(std::invalid_argument("bad axis number"));
    }

#ifdef POCKETFFT_NO_MULTITHREADING
  static size_t thread_count (size_t /*nthreads*/, const shape_t &/*shape*/,
    size_t /*axis*/, size_t /*vlen*/)
    { return 1; }
#else
  static size_t thread_count (size_t nthreads, const shape_t &shape,
    size_t axis, size_t vlen)
    {
    if (nthreads==1) return 1;
#ifdef POCKETFFT_RVV
    vlen = 1; // single lines are vectorized, too: a thread need not have a batch
#endif
    size_t size = prod(shape);
    size_t parallel = size / (shape[axis] * vlen);
    if (shape[axis] < 1000)
      parallel /= 4;
    size_t max_threads = nthreads == 0 ?
      std::thread::hardware_concurrency() : nthreads;
    return std::max(size_t(1), std::min(parallel, max_threads));
    }
#endif
  };

namespace threading {

#ifdef POCKETFFT_NO_MULTITHREADING

constexpr inline size_t thread_id() { return 0; }
constexpr inline size_t num_threads() { return 1; }

template <typename Func>
void thread_map(size_t /* nthreads */, Func f)
  { f(); }

#else

inline size_t &thread_id()
  {
  static thread_local size_t thread_id_=0;
  return thread_id_;
  }
inline size_t &num_threads()
  {
  static thread_local size_t num_threads_=1;
  return num_threads_;
  }
static const size_t max_threads = std::max(1u, std::thread::hardware_concurrency());

class latch
  {
    std::atomic<size_t> num_left_;
    std::mutex mut_;
    std::condition_variable completed_;
    using lock_t = std::unique_lock<std::mutex>;

  public:
    explicit latch(size_t n): num_left_(n) {}

    void count_down()
      {
      lock_t lock(mut_);
      if (--num_left_)
        return;
      completed_.notify_all();
      }

    void wait()
      {
      lock_t lock(mut_);
      completed_.wait(lock, [this]{ return is_ready(); });
      }
    bool is_ready() { return num_left_ == 0; }
  };

template <typename T> class concurrent_queue
  {
    std::queue<T> q_;
    std::mutex mut_;
    std::atomic<size_t> size_;
    using lock_t = std::lock_guard<std::mutex>;

  public:

    void push(T val)
      {
      lock_t lock(mut_);
      ++size_;
      q_.push(std::move(val));
      }

    bool try_pop(T &val)
      {
      if (size_ == 0) return false;
      lock_t lock(mut_);
      // Queue might have been emptied while we acquired the lock
      if (q_.empty()) return false;

      val = std::move(q_.front());
      --size_;
      q_.pop();
      return true;
      }

    bool empty() const { return size_==0; }
  };

// C++ allocator with support for over-aligned types
template <typename T> struct aligned_allocator
  {
  using value_type = T;
  template <class U>
  explicit aligned_allocator(const aligned_allocator<U>&) {}
  aligned_allocator() = default;

  T *allocate(size_t n)
    {
    void* mem = aligned_alloc(alignof(T), n*sizeof(T));
    return static_cast<T*>(mem);
    }

  void deallocate(T *p, size_t /*n*/)
    { aligned_dealloc(p); }
  };

class thread_pool
  {
    // A reasonable guess, probably close enough for most hardware
    static constexpr size_t cache_line_size = 64;
    struct alignas(cache_line_size) worker
      {
      std::thread thread;
      std::condition_variable work_ready;
      std::mutex mut;
      std::atomic_flag busy_flag = ATOMIC_FLAG_INIT;
      std::function<void()> work;

      void worker_main(
        std::atomic<bool> &shutdown_flag,
        std::atomic<size_t> &unscheduled_tasks,
        concurrent_queue<std::function<void()>> &overflow_work)
        {
        using lock_t_inner = std::unique_lock<std::mutex>;
        bool expect_work = true;
        while (!shutdown_flag || expect_work)
          {
          std::function<void()> local_work;
          if (expect_work || unscheduled_tasks == 0)
            {
            lock_t_inner lock(mut);
            // Wait until there is work to be executed
            work_ready.wait(lock, [&]{ return (work || shutdown_flag); });
            local_work.swap(work);
            expect_work = false;
            }

          bool marked_busy = false;
          if (local_work)
            {
            marked_busy = true;
            local_work();
            }

          if (!overflow_work.empty())
            {
            if (!marked_busy && busy_flag.test_and_set())
              {
              expect_work = true;
              continue;
              }
            marked_busy = true;

            while (overflow_work.try_pop(local_work))
              {
              --unscheduled_tasks;
              local_work();
              }
            }

          if (marked_busy) busy_flag.clear();
          }
        }
      };

    concurrent_queue<std::function<void()>> overflow_work_;
    std::mutex mut_;
    std::vector<worker, aligned_allocator<worker>> workers_;
    std::atomic<bool> shutdown_;
    std::atomic<size_t> unscheduled_tasks_;
    using lock_t = std::lock_guard<std::mutex>;

    void create_threads()
      {
      lock_t lock(mut_);
      size_t nthreads=workers_.size();
      for (size_t i=0; i<nthreads; ++i)
        {
#ifndef POCKETFFT_NO_EXCEPTIONS
        try
          {
#endif
          auto *worker_i = &workers_[i];
          worker_i->busy_flag.clear();
          worker_i->work = nullptr;
          worker_i->thread = std::thread([worker_i, this]
            {
            worker_i->worker_main(shutdown_, unscheduled_tasks_, overflow_work_);
            });
#ifndef POCKETFFT_NO_EXCEPTIONS
          }
        catch (...)
          {
          shutdown_locked();
          throw;
          }
#endif
        }
      }

    void shutdown_locked()
      {
      shutdown_ = true;
      for (auto &worker_i : workers_)
        worker_i.work_ready.notify_all();

      for (auto &worker_i : workers_)
        if (worker_i.thread.joinable())
          worker_i.thread.join();
      }

  public:
    explicit thread_pool(size_t nthreads):
      workers_(nthreads)
      { create_threads(); }

    thread_pool(): thread_pool(max_threads) {}

    ~thread_pool() { shutdown(); }

    void submit(std::function<void()> work)
      {
      lock_t lock(mut_);
      if (shutdown_)
        POCKETFFT_THROW(std::runtime_error("Work item submitted after shutdown"));

      ++unscheduled_tasks_;

      // First check for any idle workers and wake those
      for (auto &worker_i : workers_)
        if (!worker_i.busy_flag.test_and_set())
          {
          --unscheduled_tasks_;
          {
          lock_t lock_inner(worker_i.mut);
          worker_i.work = std::move(work);
          }
          worker_i.work_ready.notify_one();
          return;
          }

      // If no workers were idle, push onto the overflow queue for later
      overflow_work_.push(std::move(work));
      }

    void shutdown()
      {
      lock_t lock(mut_);
      shutdown_locked();
      }

    void restart()
      {
      shutdown_ = false;
      create_threads();
      }
  };

inline thread_pool & get_pool()
  {
  static thread_pool pool;
#ifdef POCKETFFT_PTHREADS
  static std::once_flag f;
  std::call_once(f,
    []{
    pthread_atfork(
      +[]{ get_pool().shutdown(); },  // prepare
      +[]{ get_pool().restart(); },   // parent
      +[]{ get_pool().restart(); }    // child
      );
    });
#endif

  return pool;
  }

/** Map a function f over nthreads */
template <typename Func>
void thread_map(size_t nthreads, Func f)
  {
  if (nthreads == 0)
    nthreads = max_threads;

  if (nthreads == 1)
    { f(); return; }

#ifdef POCKETFFT_THREAD_MAP
  // threads of the program: this function calls its second argument with 0, ..., nthreads-1, waits for all of them and passes exceptions on
  POCKETFFT_THREAD_MAP(nthreads, [&f, nthreads](size_t i)
    {
    struct guard
      {
      size_t id=thread_id(), num=num_threads();
      ~guard() { thread_id() = id; num_threads() = num; }
      } former; (void)former;
    thread_id() = i;
    num_threads() = nthreads;
    f();
    });
#else
  auto & pool = get_pool();
  latch counter(nthreads);
#ifndef POCKETFFT_NO_EXCEPTIONS
  std::exception_ptr ex;
  std::mutex ex_mut;
#endif
  for (size_t i=0; i<nthreads; ++i)
    {
    pool.submit(
      [&f, &counter, 
#ifndef POCKETFFT_NO_EXCEPTIONS
       &ex, &ex_mut, 
#endif
       i, nthreads] {
      thread_id() = i;
      num_threads() = nthreads;
#ifndef POCKETFFT_NO_EXCEPTIONS
      try
        {
#endif
        f(); 
#ifndef POCKETFFT_NO_EXCEPTIONS
        }
      catch (...)
        {
        std::lock_guard<std::mutex> lock(ex_mut);
        ex = std::current_exception();
        }
#endif
      counter.count_down();
      });
    }
  counter.wait();
#ifndef POCKETFFT_NO_EXCEPTIONS
  if (ex)
    std::rethrow_exception(ex);
#endif
#endif
  }

#endif

}

//
// complex FFTPACK transforms
//

template<typename T0> class cfftp
  {
  private:
    struct fctdata
      {
      size_t fct;
      cmplx<T0> *tw, *tws;
      };

    size_t length;
    arr<cmplx<T0>> mem;
    std::vector<fctdata> fact;

    void add_factor(size_t factor)
      { fact.push_back({factor, nullptr, nullptr}); }

template<bool fwd, typename T> void pass2 (size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const cmplx<T0> * POCKETFFT_RESTRICT wa) const
  {
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+2*c)]; };
  auto WA = [wa, ido](size_t x, size_t i)
    { return wa[i-1+x*(ido-1)]; };

  if (ido==1)
    for (size_t k=0; k<l1; ++k)
      {
      CH(0,k,0) = CC(0,0,k)+CC(0,1,k);
      CH(0,k,1) = CC(0,0,k)-CC(0,1,k);
      }
  else
    for (size_t k=0; k<l1; ++k)
      {
      CH(0,k,0) = CC(0,0,k)+CC(0,1,k);
      CH(0,k,1) = CC(0,0,k)-CC(0,1,k);
      for (size_t i=1; i<ido; ++i)
        {
        CH(i,k,0) = CC(i,0,k)+CC(i,1,k);
        special_mul<fwd>(CC(i,0,k)-CC(i,1,k),WA(0,i),CH(i,k,1));
        }
      }
  }

#define POCKETFFT_PREP3(idx) \
        T t0 = CC(idx,0,k), t1, t2; \
        PM (t1,t2,CC(idx,1,k),CC(idx,2,k)); \
        CH(idx,k,0)=t0+t1;
#define POCKETFFT_PARTSTEP3a(u1,u2,twr,twi) \
        { \
        T ca=t0+t1*twr; \
        T cb{-t2.i*twi, t2.r*twi}; \
        PM(CH(0,k,u1),CH(0,k,u2),ca,cb) ;\
        }
#define POCKETFFT_PARTSTEP3b(u1,u2,twr,twi) \
        { \
        T ca=t0+t1*twr; \
        T cb{-t2.i*twi, t2.r*twi}; \
        special_mul<fwd>(ca+cb,WA(u1-1,i),CH(i,k,u1)); \
        special_mul<fwd>(ca-cb,WA(u2-1,i),CH(i,k,u2)); \
        }
template<bool fwd, typename T> void pass3 (size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const cmplx<T0> * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 tw1r=-0.5,
               tw1i= (fwd ? -1: 1) * T0(0.8660254037844386467637231707529362L);

  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+3*c)]; };
  auto WA = [wa, ido](size_t x, size_t i)
    { return wa[i-1+x*(ido-1)]; };

  if (ido==1)
    for (size_t k=0; k<l1; ++k)
      {
      POCKETFFT_PREP3(0)
      POCKETFFT_PARTSTEP3a(1,2,tw1r,tw1i)
      }
  else
    for (size_t k=0; k<l1; ++k)
      {
      {
      POCKETFFT_PREP3(0)
      POCKETFFT_PARTSTEP3a(1,2,tw1r,tw1i)
      }
      for (size_t i=1; i<ido; ++i)
        {
        POCKETFFT_PREP3(i)
        POCKETFFT_PARTSTEP3b(1,2,tw1r,tw1i)
        }
      }
  }

#undef POCKETFFT_PARTSTEP3b
#undef POCKETFFT_PARTSTEP3a
#undef POCKETFFT_PREP3

template<bool fwd, typename T> void pass4 (size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const cmplx<T0> * POCKETFFT_RESTRICT wa) const
  {
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+4*c)]; };
  auto WA = [wa, ido](size_t x, size_t i)
    { return wa[i-1+x*(ido-1)]; };

  if (ido==1)
    for (size_t k=0; k<l1; ++k)
      {
      T t1, t2, t3, t4;
      PM(t2,t1,CC(0,0,k),CC(0,2,k));
      PM(t3,t4,CC(0,1,k),CC(0,3,k));
      ROTX90<fwd>(t4);
      PM(CH(0,k,0),CH(0,k,2),t2,t3);
      PM(CH(0,k,1),CH(0,k,3),t1,t4);
      }
  else
    for (size_t k=0; k<l1; ++k)
      {
      {
      T t1, t2, t3, t4;
      PM(t2,t1,CC(0,0,k),CC(0,2,k));
      PM(t3,t4,CC(0,1,k),CC(0,3,k));
      ROTX90<fwd>(t4);
      PM(CH(0,k,0),CH(0,k,2),t2,t3);
      PM(CH(0,k,1),CH(0,k,3),t1,t4);
      }
      for (size_t i=1; i<ido; ++i)
        {
        T t1, t2, t3, t4;
        T cc0=CC(i,0,k), cc1=CC(i,1,k),cc2=CC(i,2,k),cc3=CC(i,3,k);
        PM(t2,t1,cc0,cc2);
        PM(t3,t4,cc1,cc3);
        ROTX90<fwd>(t4);
        CH(i,k,0) = t2+t3;
        special_mul<fwd>(t1+t4,WA(0,i),CH(i,k,1));
        special_mul<fwd>(t2-t3,WA(1,i),CH(i,k,2));
        special_mul<fwd>(t1-t4,WA(2,i),CH(i,k,3));
        }
      }
  }

#define POCKETFFT_PREP5(idx) \
        T t0 = CC(idx,0,k), t1, t2, t3, t4; \
        PM (t1,t4,CC(idx,1,k),CC(idx,4,k)); \
        PM (t2,t3,CC(idx,2,k),CC(idx,3,k)); \
        CH(idx,k,0).r=t0.r+t1.r+t2.r; \
        CH(idx,k,0).i=t0.i+t1.i+t2.i;

#define POCKETFFT_PARTSTEP5a(u1,u2,twar,twbr,twai,twbi) \
        { \
        T ca,cb; \
        ca.r=t0.r+twar*t1.r+twbr*t2.r; \
        ca.i=t0.i+twar*t1.i+twbr*t2.i; \
        cb.i=twai*t4.r twbi*t3.r; \
        cb.r=-(twai*t4.i twbi*t3.i); \
        PM(CH(0,k,u1),CH(0,k,u2),ca,cb); \
        }

#define POCKETFFT_PARTSTEP5b(u1,u2,twar,twbr,twai,twbi) \
        { \
        T ca,cb; \
        ca.r=t0.r+twar*t1.r+twbr*t2.r; \
        ca.i=t0.i+twar*t1.i+twbr*t2.i; \
        cb.i=twai*t4.r twbi*t3.r; \
        cb.r=-(twai*t4.i twbi*t3.i); \
        special_mul<fwd>(ca+cb,WA(u1-1,i),CH(i,k,u1)); \
        special_mul<fwd>(ca-cb,WA(u2-1,i),CH(i,k,u2)); \
        }
template<bool fwd, typename T> void pass5 (size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const cmplx<T0> * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 tw1r= T0(0.3090169943749474241022934171828191L),
               tw1i= (fwd ? -1: 1) * T0(0.9510565162951535721164393333793821L),
               tw2r= T0(-0.8090169943749474241022934171828191L),
               tw2i= (fwd ? -1: 1) * T0(0.5877852522924731291687059546390728L);

  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+5*c)]; };
  auto WA = [wa, ido](size_t x, size_t i)
    { return wa[i-1+x*(ido-1)]; };

  if (ido==1)
    for (size_t k=0; k<l1; ++k)
      {
      POCKETFFT_PREP5(0)
      POCKETFFT_PARTSTEP5a(1,4,tw1r,tw2r,+tw1i,+tw2i)
      POCKETFFT_PARTSTEP5a(2,3,tw2r,tw1r,+tw2i,-tw1i)
      }
  else
    for (size_t k=0; k<l1; ++k)
      {
      {
      POCKETFFT_PREP5(0)
      POCKETFFT_PARTSTEP5a(1,4,tw1r,tw2r,+tw1i,+tw2i)
      POCKETFFT_PARTSTEP5a(2,3,tw2r,tw1r,+tw2i,-tw1i)
      }
      for (size_t i=1; i<ido; ++i)
        {
        POCKETFFT_PREP5(i)
        POCKETFFT_PARTSTEP5b(1,4,tw1r,tw2r,+tw1i,+tw2i)
        POCKETFFT_PARTSTEP5b(2,3,tw2r,tw1r,+tw2i,-tw1i)
        }
      }
  }

#undef POCKETFFT_PARTSTEP5b
#undef POCKETFFT_PARTSTEP5a
#undef POCKETFFT_PREP5

#define POCKETFFT_PREP7(idx) \
        T t1 = CC(idx,0,k), t2, t3, t4, t5, t6, t7; \
        PM (t2,t7,CC(idx,1,k),CC(idx,6,k)); \
        PM (t3,t6,CC(idx,2,k),CC(idx,5,k)); \
        PM (t4,t5,CC(idx,3,k),CC(idx,4,k)); \
        CH(idx,k,0).r=t1.r+t2.r+t3.r+t4.r; \
        CH(idx,k,0).i=t1.i+t2.i+t3.i+t4.i;

#define POCKETFFT_PARTSTEP7a0(u1,u2,x1,x2,x3,y1,y2,y3,out1,out2) \
        { \
        T ca,cb; \
        ca.r=t1.r+x1*t2.r+x2*t3.r+x3*t4.r; \
        ca.i=t1.i+x1*t2.i+x2*t3.i+x3*t4.i; \
        cb.i=y1*t7.r y2*t6.r y3*t5.r; \
        cb.r=-(y1*t7.i y2*t6.i y3*t5.i); \
        PM(out1,out2,ca,cb); \
        }
#define POCKETFFT_PARTSTEP7a(u1,u2,x1,x2,x3,y1,y2,y3) \
        POCKETFFT_PARTSTEP7a0(u1,u2,x1,x2,x3,y1,y2,y3,CH(0,k,u1),CH(0,k,u2))
#define POCKETFFT_PARTSTEP7(u1,u2,x1,x2,x3,y1,y2,y3) \
        { \
        T da,db; \
        POCKETFFT_PARTSTEP7a0(u1,u2,x1,x2,x3,y1,y2,y3,da,db) \
        special_mul<fwd>(da,WA(u1-1,i),CH(i,k,u1)); \
        special_mul<fwd>(db,WA(u2-1,i),CH(i,k,u2)); \
        }

template<bool fwd, typename T> void pass7(size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const cmplx<T0> * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 tw1r= T0(0.6234898018587335305250048840042398L),
               tw1i= (fwd ? -1 : 1) * T0(0.7818314824680298087084445266740578L),
               tw2r= T0(-0.2225209339563144042889025644967948L),
               tw2i= (fwd ? -1 : 1) * T0(0.9749279121818236070181316829939312L),
               tw3r= T0(-0.9009688679024191262361023195074451L),
               tw3i= (fwd ? -1 : 1) * T0(0.433883739117558120475768332848359L);

  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+7*c)]; };
  auto WA = [wa, ido](size_t x, size_t i)
    { return wa[i-1+x*(ido-1)]; };

  if (ido==1)
    for (size_t k=0; k<l1; ++k)
      {
      POCKETFFT_PREP7(0)
      POCKETFFT_PARTSTEP7a(1,6,tw1r,tw2r,tw3r,+tw1i,+tw2i,+tw3i)
      POCKETFFT_PARTSTEP7a(2,5,tw2r,tw3r,tw1r,+tw2i,-tw3i,-tw1i)
      POCKETFFT_PARTSTEP7a(3,4,tw3r,tw1r,tw2r,+tw3i,-tw1i,+tw2i)
      }
  else
    for (size_t k=0; k<l1; ++k)
      {
      {
      POCKETFFT_PREP7(0)
      POCKETFFT_PARTSTEP7a(1,6,tw1r,tw2r,tw3r,+tw1i,+tw2i,+tw3i)
      POCKETFFT_PARTSTEP7a(2,5,tw2r,tw3r,tw1r,+tw2i,-tw3i,-tw1i)
      POCKETFFT_PARTSTEP7a(3,4,tw3r,tw1r,tw2r,+tw3i,-tw1i,+tw2i)
      }
      for (size_t i=1; i<ido; ++i)
        {
        POCKETFFT_PREP7(i)
        POCKETFFT_PARTSTEP7(1,6,tw1r,tw2r,tw3r,+tw1i,+tw2i,+tw3i)
        POCKETFFT_PARTSTEP7(2,5,tw2r,tw3r,tw1r,+tw2i,-tw3i,-tw1i)
        POCKETFFT_PARTSTEP7(3,4,tw3r,tw1r,tw2r,+tw3i,-tw1i,+tw2i)
        }
      }
  }

#undef POCKETFFT_PARTSTEP7
#undef POCKETFFT_PARTSTEP7a0
#undef POCKETFFT_PARTSTEP7a
#undef POCKETFFT_PREP7

template <bool fwd, typename T> void ROTX45(T &a) const
  {
  constexpr T0 hsqt2=T0(0.707106781186547524400844362104849L);
  if (fwd)
    { auto tmp_=a.r; a.r=hsqt2*(a.r+a.i); a.i=hsqt2*(a.i-tmp_); }
  else
    { auto tmp_=a.r; a.r=hsqt2*(a.r-a.i); a.i=hsqt2*(a.i+tmp_); }
  }
template <bool fwd, typename T> void ROTX135(T &a) const
  {
  constexpr T0 hsqt2=T0(0.707106781186547524400844362104849L);
  if (fwd)
    { auto tmp_=a.r; a.r=hsqt2*(a.i-a.r); a.i=hsqt2*(-tmp_-a.i); }
  else
    { auto tmp_=a.r; a.r=hsqt2*(-a.r-a.i); a.i=hsqt2*(tmp_-a.i); }
  }

template<bool fwd, typename T> void pass8 (size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const cmplx<T0> * POCKETFFT_RESTRICT wa) const
  {
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+8*c)]; };
  auto WA = [wa, ido](size_t x, size_t i)
    { return wa[i-1+x*(ido-1)]; };

  if (ido==1)
    for (size_t k=0; k<l1; ++k)
      {
      T a0, a1, a2, a3, a4, a5, a6, a7;
      PM(a1,a5,CC(0,1,k),CC(0,5,k));
      PM(a3,a7,CC(0,3,k),CC(0,7,k));
      PMINPLACE(a1,a3);
      ROTX90<fwd>(a3);

      ROTX90<fwd>(a7);
      PMINPLACE(a5,a7);
      ROTX45<fwd>(a5);
      ROTX135<fwd>(a7);

      PM(a0,a4,CC(0,0,k),CC(0,4,k));
      PM(a2,a6,CC(0,2,k),CC(0,6,k));
      PM(CH(0,k,0),CH(0,k,4),a0+a2,a1);
      PM(CH(0,k,2),CH(0,k,6),a0-a2,a3);
      ROTX90<fwd>(a6);
      PM(CH(0,k,1),CH(0,k,5),a4+a6,a5);
      PM(CH(0,k,3),CH(0,k,7),a4-a6,a7);
      }
  else
    for (size_t k=0; k<l1; ++k)
      {
      {
      T a0, a1, a2, a3, a4, a5, a6, a7;
      PM(a1,a5,CC(0,1,k),CC(0,5,k));
      PM(a3,a7,CC(0,3,k),CC(0,7,k));
      PMINPLACE(a1,a3);
      ROTX90<fwd>(a3);

      ROTX90<fwd>(a7);
      PMINPLACE(a5,a7);
      ROTX45<fwd>(a5);
      ROTX135<fwd>(a7);

      PM(a0,a4,CC(0,0,k),CC(0,4,k));
      PM(a2,a6,CC(0,2,k),CC(0,6,k));
      PM(CH(0,k,0),CH(0,k,4),a0+a2,a1);
      PM(CH(0,k,2),CH(0,k,6),a0-a2,a3);
      ROTX90<fwd>(a6);
      PM(CH(0,k,1),CH(0,k,5),a4+a6,a5);
      PM(CH(0,k,3),CH(0,k,7),a4-a6,a7);
      }
      for (size_t i=1; i<ido; ++i)
        {
        T a0, a1, a2, a3, a4, a5, a6, a7;
        PM(a1,a5,CC(i,1,k),CC(i,5,k));
        PM(a3,a7,CC(i,3,k),CC(i,7,k));
        ROTX90<fwd>(a7);
        PMINPLACE(a1,a3);
        ROTX90<fwd>(a3);
        PMINPLACE(a5,a7);
        ROTX45<fwd>(a5);
        ROTX135<fwd>(a7);
        PM(a0,a4,CC(i,0,k),CC(i,4,k));
        PM(a2,a6,CC(i,2,k),CC(i,6,k));
        PMINPLACE(a0,a2);
        CH(i,k,0) = a0+a1;
        special_mul<fwd>(a0-a1,WA(3,i),CH(i,k,4));
        special_mul<fwd>(a2+a3,WA(1,i),CH(i,k,2));
        special_mul<fwd>(a2-a3,WA(5,i),CH(i,k,6));
        ROTX90<fwd>(a6);
        PMINPLACE(a4,a6);
        special_mul<fwd>(a4+a5,WA(0,i),CH(i,k,1));
        special_mul<fwd>(a4-a5,WA(4,i),CH(i,k,5));
        special_mul<fwd>(a6+a7,WA(2,i),CH(i,k,3));
        special_mul<fwd>(a6-a7,WA(6,i),CH(i,k,7));
        }
      }
   }


#define POCKETFFT_PREP11(idx) \
        T t1 = CC(idx,0,k), t2, t3, t4, t5, t6, t7, t8, t9, t10, t11; \
        PM (t2,t11,CC(idx,1,k),CC(idx,10,k)); \
        PM (t3,t10,CC(idx,2,k),CC(idx, 9,k)); \
        PM (t4,t9 ,CC(idx,3,k),CC(idx, 8,k)); \
        PM (t5,t8 ,CC(idx,4,k),CC(idx, 7,k)); \
        PM (t6,t7 ,CC(idx,5,k),CC(idx, 6,k)); \
        CH(idx,k,0).r=t1.r+t2.r+t3.r+t4.r+t5.r+t6.r; \
        CH(idx,k,0).i=t1.i+t2.i+t3.i+t4.i+t5.i+t6.i;

#define POCKETFFT_PARTSTEP11a0(u1,u2,x1,x2,x3,x4,x5,y1,y2,y3,y4,y5,out1,out2) \
        { \
        T ca = t1 + t2*x1 + t3*x2 + t4*x3 + t5*x4 +t6*x5, \
          cb; \
        cb.i=y1*t11.r y2*t10.r y3*t9.r y4*t8.r y5*t7.r; \
        cb.r=-(y1*t11.i y2*t10.i y3*t9.i y4*t8.i y5*t7.i ); \
        PM(out1,out2,ca,cb); \
        }
#define POCKETFFT_PARTSTEP11a(u1,u2,x1,x2,x3,x4,x5,y1,y2,y3,y4,y5) \
        POCKETFFT_PARTSTEP11a0(u1,u2,x1,x2,x3,x4,x5,y1,y2,y3,y4,y5,CH(0,k,u1),CH(0,k,u2))
#define POCKETFFT_PARTSTEP11(u1,u2,x1,x2,x3,x4,x5,y1,y2,y3,y4,y5) \
        { \
        T da,db; \
        POCKETFFT_PARTSTEP11a0(u1,u2,x1,x2,x3,x4,x5,y1,y2,y3,y4,y5,da,db) \
        special_mul<fwd>(da,WA(u1-1,i),CH(i,k,u1)); \
        special_mul<fwd>(db,WA(u2-1,i),CH(i,k,u2)); \
        }

template<bool fwd, typename T> void pass11 (size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const cmplx<T0> * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 tw1r= T0(0.8412535328311811688618116489193677L),
               tw1i= (fwd ? -1 : 1) * T0(0.5406408174555975821076359543186917L),
               tw2r= T0(0.4154150130018864255292741492296232L),
               tw2i= (fwd ? -1 : 1) * T0(0.9096319953545183714117153830790285L),
               tw3r= T0(-0.1423148382732851404437926686163697L),
               tw3i= (fwd ? -1 : 1) * T0(0.9898214418809327323760920377767188L),
               tw4r= T0(-0.6548607339452850640569250724662936L),
               tw4i= (fwd ? -1 : 1) * T0(0.7557495743542582837740358439723444L),
               tw5r= T0(-0.9594929736144973898903680570663277L),
               tw5i= (fwd ? -1 : 1) * T0(0.2817325568414296977114179153466169L);

  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+11*c)]; };
  auto WA = [wa, ido](size_t x, size_t i)
    { return wa[i-1+x*(ido-1)]; };

  if (ido==1)
    for (size_t k=0; k<l1; ++k)
      {
      POCKETFFT_PREP11(0)
      POCKETFFT_PARTSTEP11a(1,10,tw1r,tw2r,tw3r,tw4r,tw5r,+tw1i,+tw2i,+tw3i,+tw4i,+tw5i)
      POCKETFFT_PARTSTEP11a(2, 9,tw2r,tw4r,tw5r,tw3r,tw1r,+tw2i,+tw4i,-tw5i,-tw3i,-tw1i)
      POCKETFFT_PARTSTEP11a(3, 8,tw3r,tw5r,tw2r,tw1r,tw4r,+tw3i,-tw5i,-tw2i,+tw1i,+tw4i)
      POCKETFFT_PARTSTEP11a(4, 7,tw4r,tw3r,tw1r,tw5r,tw2r,+tw4i,-tw3i,+tw1i,+tw5i,-tw2i)
      POCKETFFT_PARTSTEP11a(5, 6,tw5r,tw1r,tw4r,tw2r,tw3r,+tw5i,-tw1i,+tw4i,-tw2i,+tw3i)
      }
  else
    for (size_t k=0; k<l1; ++k)
      {
      {
      POCKETFFT_PREP11(0)
      POCKETFFT_PARTSTEP11a(1,10,tw1r,tw2r,tw3r,tw4r,tw5r,+tw1i,+tw2i,+tw3i,+tw4i,+tw5i)
      POCKETFFT_PARTSTEP11a(2, 9,tw2r,tw4r,tw5r,tw3r,tw1r,+tw2i,+tw4i,-tw5i,-tw3i,-tw1i)
      POCKETFFT_PARTSTEP11a(3, 8,tw3r,tw5r,tw2r,tw1r,tw4r,+tw3i,-tw5i,-tw2i,+tw1i,+tw4i)
      POCKETFFT_PARTSTEP11a(4, 7,tw4r,tw3r,tw1r,tw5r,tw2r,+tw4i,-tw3i,+tw1i,+tw5i,-tw2i)
      POCKETFFT_PARTSTEP11a(5, 6,tw5r,tw1r,tw4r,tw2r,tw3r,+tw5i,-tw1i,+tw4i,-tw2i,+tw3i)
      }
      for (size_t i=1; i<ido; ++i)
        {
        POCKETFFT_PREP11(i)
        POCKETFFT_PARTSTEP11(1,10,tw1r,tw2r,tw3r,tw4r,tw5r,+tw1i,+tw2i,+tw3i,+tw4i,+tw5i)
        POCKETFFT_PARTSTEP11(2, 9,tw2r,tw4r,tw5r,tw3r,tw1r,+tw2i,+tw4i,-tw5i,-tw3i,-tw1i)
        POCKETFFT_PARTSTEP11(3, 8,tw3r,tw5r,tw2r,tw1r,tw4r,+tw3i,-tw5i,-tw2i,+tw1i,+tw4i)
        POCKETFFT_PARTSTEP11(4, 7,tw4r,tw3r,tw1r,tw5r,tw2r,+tw4i,-tw3i,+tw1i,+tw5i,-tw2i)
        POCKETFFT_PARTSTEP11(5, 6,tw5r,tw1r,tw4r,tw2r,tw3r,+tw5i,-tw1i,+tw4i,-tw2i,+tw3i)
        }
      }
  }

#undef POCKETFFT_PARTSTEP11
#undef POCKETFFT_PARTSTEP11a0
#undef POCKETFFT_PARTSTEP11a
#undef POCKETFFT_PREP11

template<bool fwd, typename T> void passg (size_t ido, size_t ip,
  size_t l1, T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const cmplx<T0> * POCKETFFT_RESTRICT wa,
  const cmplx<T0> * POCKETFFT_RESTRICT csarr) const
  {
  const size_t cdim=ip;
  size_t ipph = (ip+1)/2;
  size_t idl1 = ido*l1;

  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto CC = [cc,ido,cdim](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+cdim*c)]; };
  auto CX = [cc, ido, l1](size_t a, size_t b, size_t c) -> T&
    { return cc[a+ido*(b+l1*c)]; };
  auto CX2 = [cc, idl1](size_t a, size_t b) -> T&
    { return cc[a+idl1*b]; };
  auto CH2 = [ch, idl1](size_t a, size_t b) -> const T&
    { return ch[a+idl1*b]; };

  arr<cmplx<T0>> wal(ip);
  wal[0] = cmplx<T0>(1., 0.);
  for (size_t i=1; i<ip; ++i)
    wal[i]=cmplx<T0>(csarr[i].r,fwd ? -csarr[i].i : csarr[i].i);

  for (size_t k=0; k<l1; ++k)
    for (size_t i=0; i<ido; ++i)
      CH(i,k,0) = CC(i,0,k);
  for (size_t j=1, jc=ip-1; j<ipph; ++j, --jc)
    for (size_t k=0; k<l1; ++k)
      for (size_t i=0; i<ido; ++i)
        PM(CH(i,k,j),CH(i,k,jc),CC(i,j,k),CC(i,jc,k));
  for (size_t k=0; k<l1; ++k)
    for (size_t i=0; i<ido; ++i)
      {
      T tmp = CH(i,k,0);
      for (size_t j=1; j<ipph; ++j)
        tmp+=CH(i,k,j);
      CX(i,k,0) = tmp;
      }
  for (size_t l=1, lc=ip-1; l<ipph; ++l, --lc)
    {
    // j=0
    for (size_t ik=0; ik<idl1; ++ik)
      {
      CX2(ik,l).r = CH2(ik,0).r+wal[l].r*CH2(ik,1).r+wal[2*l].r*CH2(ik,2).r;
      CX2(ik,l).i = CH2(ik,0).i+wal[l].r*CH2(ik,1).i+wal[2*l].r*CH2(ik,2).i;
      CX2(ik,lc).r=-wal[l].i*CH2(ik,ip-1).i-wal[2*l].i*CH2(ik,ip-2).i;
      CX2(ik,lc).i=wal[l].i*CH2(ik,ip-1).r+wal[2*l].i*CH2(ik,ip-2).r;
      }

    size_t iwal=2*l;
    size_t j=3, jc=ip-3;
    for (; j<ipph-1; j+=2, jc-=2)
      {
      iwal+=l; if (iwal>ip) iwal-=ip;
      cmplx<T0> xwal=wal[iwal];
      iwal+=l; if (iwal>ip) iwal-=ip;
      cmplx<T0> xwal2=wal[iwal];
      for (size_t ik=0; ik<idl1; ++ik)
        {
        CX2(ik,l).r += CH2(ik,j).r*xwal.r+CH2(ik,j+1).r*xwal2.r;
        CX2(ik,l).i += CH2(ik,j).i*xwal.r+CH2(ik,j+1).i*xwal2.r;
        CX2(ik,lc).r -= CH2(ik,jc).i*xwal.i+CH2(ik,jc-1).i*xwal2.i;
        CX2(ik,lc).i += CH2(ik,jc).r*xwal.i+CH2(ik,jc-1).r*xwal2.i;
        }
      }
    for (; j<ipph; ++j, --jc)
      {
      iwal+=l; if (iwal>ip) iwal-=ip;
      cmplx<T0> xwal=wal[iwal];
      for (size_t ik=0; ik<idl1; ++ik)
        {
        CX2(ik,l).r += CH2(ik,j).r*xwal.r;
        CX2(ik,l).i += CH2(ik,j).i*xwal.r;
        CX2(ik,lc).r -= CH2(ik,jc).i*xwal.i;
        CX2(ik,lc).i += CH2(ik,jc).r*xwal.i;
        }
      }
    }

  // shuffling and twiddling
  if (ido==1)
    for (size_t j=1, jc=ip-1; j<ipph; ++j, --jc)
      for (size_t ik=0; ik<idl1; ++ik)
        {
        T t1=CX2(ik,j), t2=CX2(ik,jc);
        PM(CX2(ik,j),CX2(ik,jc),t1,t2);
        }
  else
    {
    for (size_t j=1, jc=ip-1; j<ipph; ++j,--jc)
      for (size_t k=0; k<l1; ++k)
        {
        T t1=CX(0,k,j), t2=CX(0,k,jc);
        PM(CX(0,k,j),CX(0,k,jc),t1,t2);
        for (size_t i=1; i<ido; ++i)
          {
          T x1, x2;
          PM(x1,x2,CX(i,k,j),CX(i,k,jc));
          size_t idij=(j-1)*(ido-1)+i-1;
          special_mul<fwd>(x1,wa[idij],CX(i,k,j));
          idij=(jc-1)*(ido-1)+i-1;
          special_mul<fwd>(x2,wa[idij],CX(i,k,jc));
          }
        }
    }
  }

template<bool fwd, typename T> void pass_all(T c[], T0 fct) const
  {
  if (length==1) { c[0]*=fct; return; }
  size_t l1=1;
  arr<T> ch(length);
  T *p1=c, *p2=ch.data();

  for(size_t k1=0; k1<fact.size(); k1++)
    {
    size_t ip=fact[k1].fct;
    size_t l2=ip*l1;
    size_t ido = length/l2;
    if     (ip==4)
      pass4<fwd> (ido, l1, p1, p2, fact[k1].tw);
    else if(ip==8)
      pass8<fwd>(ido, l1, p1, p2, fact[k1].tw);
    else if(ip==2)
      pass2<fwd>(ido, l1, p1, p2, fact[k1].tw);
    else if(ip==3)
      pass3<fwd> (ido, l1, p1, p2, fact[k1].tw);
    else if(ip==5)
      pass5<fwd> (ido, l1, p1, p2, fact[k1].tw);
    else if(ip==7)
      pass7<fwd> (ido, l1, p1, p2, fact[k1].tw);
    else if(ip==11)
      pass11<fwd> (ido, l1, p1, p2, fact[k1].tw);
    else
      {
      passg<fwd>(ido, ip, l1, p1, p2, fact[k1].tw, fact[k1].tws);
      std::swap(p1,p2);
      }
    std::swap(p1,p2);
    l1=l2;
    }
  if (p1!=c)
    {
    if (fct!=1.)
      for (size_t i=0; i<length; ++i)
        c[i] = ch[i]*fct;
    else
      std::copy_n (p1, length, c);
    }
  else
    if (fct!=1.)
      for (size_t i=0; i<length; ++i)
        c[i] *= fct;
  }

  public:
    template<typename T> void exec(T c[], T0 fct, bool fwd) const
      { fwd ? pass_all<true>(c, fct) : pass_all<false>(c, fct); }

  private:
    POCKETFFT_NOINLINE void factorize()
      {
      size_t len=length;
      while ((len&7)==0)
        { add_factor(8); len>>=3; }
      while ((len&3)==0)
        { add_factor(4); len>>=2; }
      if ((len&1)==0)
        {
        len>>=1;
        // factor 2 should be at the front of the factor list
        add_factor(2);
        std::swap(fact[0].fct, fact.back().fct);
        }
      for (size_t divisor=3; divisor*divisor<=len; divisor+=2)
        while ((len%divisor)==0)
          {
          add_factor(divisor);
          len/=divisor;
          }
      if (len>1) add_factor(len);
      }

    size_t twsize() const
      {
      size_t twsize=0, l1=1;
      for (size_t k=0; k<fact.size(); ++k)
        {
        size_t ip=fact[k].fct, ido= length/(l1*ip);
        twsize+=(ip-1)*(ido-1);
        if (ip>11)
          twsize+=ip;
        l1*=ip;
        }
      return twsize;
      }

    void comp_twiddle()
      {
      sincos_2pibyn<T0> twiddle(length);
      size_t l1=1;
      size_t memofs=0;
      for (size_t k=0; k<fact.size(); ++k)
        {
        size_t ip=fact[k].fct, ido=length/(l1*ip);
        fact[k].tw=mem.data()+memofs;
        memofs+=(ip-1)*(ido-1);
        for (size_t j=1; j<ip; ++j)
          for (size_t i=1; i<ido; ++i)
            fact[k].tw[(j-1)*(ido-1)+i-1] = twiddle[j*l1*i];
        if (ip>11)
          {
          fact[k].tws=mem.data()+memofs;
          memofs+=ip;
          for (size_t j=0; j<ip; ++j)
            fact[k].tws[j] = twiddle[j*l1*ido];
          }
        l1*=ip;
        }
      }

  public:
    POCKETFFT_NOINLINE explicit cfftp(size_t length_)
      : length(length_)
      {
      if (length==0) POCKETFFT_THROW(std::runtime_error("zero-length FFT requested"));
      if (length==1) return;
      factorize();
      mem.resize(twsize());
      comp_twiddle();
      }
  };

//
// real-valued FFTPACK transforms
//

template<typename T0> class rfftp
  {
  private:
    struct fctdata
      {
      size_t fct;
      T0 *tw, *tws;
      };

    size_t length;
    arr<T0> mem;
    std::vector<fctdata> fact;

    void add_factor(size_t factor)
      { fact.push_back({factor, nullptr, nullptr}); }

/* (a+ib) = conj(c+id) * (e+if) */
template<typename T1, typename T2, typename T3> inline void MULPM
  (T1 &a, T1 &b, T2 c, T2 d, T3 e, T3 f) const
  {  a=c*e+d*f; b=c*f-d*e; }

template<typename T> void radf2 (size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa) const
  {
  auto WA = [wa,ido](size_t x, size_t i) { return wa[i+x*(ido-1)]; };
  auto CC = [cc,ido,l1](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+l1*c)]; };
  auto CH = [ch,ido](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+2*c)]; };

  for (size_t k=0; k<l1; k++)
    PM (CH(0,0,k),CH(ido-1,1,k),CC(0,k,0),CC(0,k,1));
  if ((ido&1)==0)
    for (size_t k=0; k<l1; k++)
      {
      CH(    0,1,k) = -CC(ido-1,k,1);
      CH(ido-1,0,k) =  CC(ido-1,k,0);
      }
  if (ido<=2) return;
  for (size_t k=0; k<l1; k++)
    for (size_t i=2; i<ido; i+=2)
      {
      size_t ic=ido-i;
      T tr2, ti2;
      MULPM (tr2,ti2,WA(0,i-2),WA(0,i-1),CC(i-1,k,1),CC(i,k,1));
      PM (CH(i-1,0,k),CH(ic-1,1,k),CC(i-1,k,0),tr2);
      PM (CH(i  ,0,k),CH(ic  ,1,k),ti2,CC(i  ,k,0));
      }
  }

// a2=a+b; b2=i*(b-a);
#define POCKETFFT_REARRANGE(rx, ix, ry, iy) \
  {\
  auto t1=rx+ry, t2=ry-rx, t3=ix+iy, t4=ix-iy; \
  rx=t1; ix=t3; ry=t4; iy=t2; \
  }

template<typename T> void radf3(size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 taur=-0.5, taui=T0(0.8660254037844386467637231707529362L);

  auto WA = [wa,ido](size_t x, size_t i) { return wa[i+x*(ido-1)]; };
  auto CC = [cc,ido,l1](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+l1*c)]; };
  auto CH = [ch,ido](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+3*c)]; };

  for (size_t k=0; k<l1; k++)
    {
    T cr2=CC(0,k,1)+CC(0,k,2);
    CH(0,0,k) = CC(0,k,0)+cr2;
    CH(0,2,k) = taui*(CC(0,k,2)-CC(0,k,1));
    CH(ido-1,1,k) = CC(0,k,0)+taur*cr2;
    }
  if (ido==1) return;
  for (size_t k=0; k<l1; k++)
    for (size_t i=2; i<ido; i+=2)
      {
      size_t ic=ido-i;
      T di2, di3, dr2, dr3;
      MULPM (dr2,di2,WA(0,i-2),WA(0,i-1),CC(i-1,k,1),CC(i,k,1)); // d2=conj(WA0)*CC1
      MULPM (dr3,di3,WA(1,i-2),WA(1,i-1),CC(i-1,k,2),CC(i,k,2)); // d3=conj(WA1)*CC2
      POCKETFFT_REARRANGE(dr2, di2, dr3, di3);
      CH(i-1,0,k) = CC(i-1,k,0)+dr2; // c add
      CH(i  ,0,k) = CC(i  ,k,0)+di2;
      T tr2 = CC(i-1,k,0)+taur*dr2; // c add
      T ti2 = CC(i  ,k,0)+taur*di2;
      T tr3 = taui*dr3;  // t3 = taui*i*(d3-d2)?
      T ti3 = taui*di3;
      PM(CH(i-1,2,k),CH(ic-1,1,k),tr2,tr3); // PM(i) = t2+t3
      PM(CH(i  ,2,k),CH(ic  ,1,k),ti3,ti2); // PM(ic) = conj(t2-t3)
      }
  }

template<typename T> void radf4(size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 hsqt2=T0(0.707106781186547524400844362104849L);

  auto WA = [wa,ido](size_t x, size_t i) { return wa[i+x*(ido-1)]; };
  auto CC = [cc,ido,l1](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+l1*c)]; };
  auto CH = [ch,ido](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+4*c)]; };

  for (size_t k=0; k<l1; k++)
    {
    T tr1,tr2;
    PM (tr1,CH(0,2,k),CC(0,k,3),CC(0,k,1));
    PM (tr2,CH(ido-1,1,k),CC(0,k,0),CC(0,k,2));
    PM (CH(0,0,k),CH(ido-1,3,k),tr2,tr1);
    }
  if ((ido&1)==0)
    for (size_t k=0; k<l1; k++)
      {
      T ti1=-hsqt2*(CC(ido-1,k,1)+CC(ido-1,k,3));
      T tr1= hsqt2*(CC(ido-1,k,1)-CC(ido-1,k,3));
      PM (CH(ido-1,0,k),CH(ido-1,2,k),CC(ido-1,k,0),tr1);
      PM (CH(    0,3,k),CH(    0,1,k),ti1,CC(ido-1,k,2));
      }
  if (ido<=2) return;
  for (size_t k=0; k<l1; k++)
    for (size_t i=2; i<ido; i+=2)
      {
      size_t ic=ido-i;
      T ci2, ci3, ci4, cr2, cr3, cr4, ti1, ti2, ti3, ti4, tr1, tr2, tr3, tr4;
      MULPM(cr2,ci2,WA(0,i-2),WA(0,i-1),CC(i-1,k,1),CC(i,k,1));
      MULPM(cr3,ci3,WA(1,i-2),WA(1,i-1),CC(i-1,k,2),CC(i,k,2));
      MULPM(cr4,ci4,WA(2,i-2),WA(2,i-1),CC(i-1,k,3),CC(i,k,3));
      PM(tr1,tr4,cr4,cr2);
      PM(ti1,ti4,ci2,ci4);
      PM(tr2,tr3,CC(i-1,k,0),cr3);
      PM(ti2,ti3,CC(i  ,k,0),ci3);
      PM(CH(i-1,0,k),CH(ic-1,3,k),tr2,tr1);
      PM(CH(i  ,0,k),CH(ic  ,3,k),ti1,ti2);
      PM(CH(i-1,2,k),CH(ic-1,1,k),tr3,ti4);
      PM(CH(i  ,2,k),CH(ic  ,1,k),tr4,ti3);
      }
  }

template<typename T> void radf5(size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 tr11= T0(0.3090169943749474241022934171828191L),
               ti11= T0(0.9510565162951535721164393333793821L),
               tr12= T0(-0.8090169943749474241022934171828191L),
               ti12= T0(0.5877852522924731291687059546390728L);

  auto WA = [wa,ido](size_t x, size_t i) { return wa[i+x*(ido-1)]; };
  auto CC = [cc,ido,l1](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+l1*c)]; };
  auto CH = [ch,ido](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+5*c)]; };

  for (size_t k=0; k<l1; k++)
    {
    T cr2, cr3, ci4, ci5;
    PM (cr2,ci5,CC(0,k,4),CC(0,k,1));
    PM (cr3,ci4,CC(0,k,3),CC(0,k,2));
    CH(0,0,k)=CC(0,k,0)+cr2+cr3;
    CH(ido-1,1,k)=CC(0,k,0)+tr11*cr2+tr12*cr3;
    CH(0,2,k)=ti11*ci5+ti12*ci4;
    CH(ido-1,3,k)=CC(0,k,0)+tr12*cr2+tr11*cr3;
    CH(0,4,k)=ti12*ci5-ti11*ci4;
    }
  if (ido==1) return;
  for (size_t k=0; k<l1;++k)
    for (size_t i=2, ic=ido-2; i<ido; i+=2, ic-=2)
      {
      T di2, di3, di4, di5, dr2, dr3, dr4, dr5;
      MULPM (dr2,di2,WA(0,i-2),WA(0,i-1),CC(i-1,k,1),CC(i,k,1));
      MULPM (dr3,di3,WA(1,i-2),WA(1,i-1),CC(i-1,k,2),CC(i,k,2));
      MULPM (dr4,di4,WA(2,i-2),WA(2,i-1),CC(i-1,k,3),CC(i,k,3));
      MULPM (dr5,di5,WA(3,i-2),WA(3,i-1),CC(i-1,k,4),CC(i,k,4));
      POCKETFFT_REARRANGE(dr2, di2, dr5, di5);
      POCKETFFT_REARRANGE(dr3, di3, dr4, di4);
      CH(i-1,0,k)=CC(i-1,k,0)+dr2+dr3;
      CH(i  ,0,k)=CC(i  ,k,0)+di2+di3;
      T tr2=CC(i-1,k,0)+tr11*dr2+tr12*dr3;
      T ti2=CC(i  ,k,0)+tr11*di2+tr12*di3;
      T tr3=CC(i-1,k,0)+tr12*dr2+tr11*dr3;
      T ti3=CC(i  ,k,0)+tr12*di2+tr11*di3;
      T tr5 = ti11*dr5 + ti12*dr4;
      T ti5 = ti11*di5 + ti12*di4;
      T tr4 = ti12*dr5 - ti11*dr4;
      T ti4 = ti12*di5 - ti11*di4;
      PM(CH(i-1,2,k),CH(ic-1,1,k),tr2,tr5);
      PM(CH(i  ,2,k),CH(ic  ,1,k),ti5,ti2);
      PM(CH(i-1,4,k),CH(ic-1,3,k),tr3,tr4);
      PM(CH(i  ,4,k),CH(ic  ,3,k),ti4,ti3);
      }
  }

#undef POCKETFFT_REARRANGE

template<typename T> void radfg(size_t ido, size_t ip, size_t l1,
  T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa, const T0 * POCKETFFT_RESTRICT csarr) const
  {
  const size_t cdim=ip;
  size_t ipph=(ip+1)/2;
  size_t idl1 = ido*l1;

  auto CC = [cc,ido,cdim](size_t a, size_t b, size_t c) -> T&
    { return cc[a+ido*(b+cdim*c)]; };
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> const T&
    { return ch[a+ido*(b+l1*c)]; };
  auto C1 = [cc,ido,l1] (size_t a, size_t b, size_t c) -> T&
    { return cc[a+ido*(b+l1*c)]; };
  auto C2 = [cc,idl1] (size_t a, size_t b) -> T&
    { return cc[a+idl1*b]; };
  auto CH2 = [ch,idl1] (size_t a, size_t b) -> T&
    { return ch[a+idl1*b]; };

  if (ido>1)
    {
    for (size_t j=1, jc=ip-1; j<ipph; ++j,--jc)              // 114
      {
      size_t is=(j-1)*(ido-1),
             is2=(jc-1)*(ido-1);
      for (size_t k=0; k<l1; ++k)                            // 113
        {
        size_t idij=is;
        size_t idij2=is2;
        for (size_t i=1; i<=ido-2; i+=2)                      // 112
          {
          T t1=C1(i,k,j ), t2=C1(i+1,k,j ),
            t3=C1(i,k,jc), t4=C1(i+1,k,jc);
          T x1=wa[idij]*t1 + wa[idij+1]*t2,
            x2=wa[idij]*t2 - wa[idij+1]*t1,
            x3=wa[idij2]*t3 + wa[idij2+1]*t4,
            x4=wa[idij2]*t4 - wa[idij2+1]*t3;
          PM(C1(i,k,j),C1(i+1,k,jc),x3,x1);
          PM(C1(i+1,k,j),C1(i,k,jc),x2,x4);
          idij+=2;
          idij2+=2;
          }
        }
      }
    }

  for (size_t j=1, jc=ip-1; j<ipph; ++j,--jc)                // 123
    for (size_t k=0; k<l1; ++k)                              // 122
      MPINPLACE(C1(0,k,jc), C1(0,k,j));

//everything in C
//memset(ch,0,ip*l1*ido*sizeof(double));

  for (size_t l=1,lc=ip-1; l<ipph; ++l,--lc)                 // 127
    {
    for (size_t ik=0; ik<idl1; ++ik)                         // 124
      {
      CH2(ik,l ) = C2(ik,0)+csarr[2*l]*C2(ik,1)+csarr[4*l]*C2(ik,2);
      CH2(ik,lc) = csarr[2*l+1]*C2(ik,ip-1)+csarr[4*l+1]*C2(ik,ip-2);
      }
    size_t iang = 2*l;
    size_t j=3, jc=ip-3;
    for (; j<ipph-3; j+=4,jc-=4)              // 126
      {
      iang+=l; if (iang>=ip) iang-=ip;
      T0 ar1=csarr[2*iang], ai1=csarr[2*iang+1];
      iang+=l; if (iang>=ip) iang-=ip;
      T0 ar2=csarr[2*iang], ai2=csarr[2*iang+1];
      iang+=l; if (iang>=ip) iang-=ip;
      T0 ar3=csarr[2*iang], ai3=csarr[2*iang+1];
      iang+=l; if (iang>=ip) iang-=ip;
      T0 ar4=csarr[2*iang], ai4=csarr[2*iang+1];
      for (size_t ik=0; ik<idl1; ++ik)                       // 125
        {
        CH2(ik,l ) += ar1*C2(ik,j )+ar2*C2(ik,j +1)
                     +ar3*C2(ik,j +2)+ar4*C2(ik,j +3);
        CH2(ik,lc) += ai1*C2(ik,jc)+ai2*C2(ik,jc-1)
                     +ai3*C2(ik,jc-2)+ai4*C2(ik,jc-3);
        }
      }
    for (; j<ipph-1; j+=2,jc-=2)              // 126
      {
      iang+=l; if (iang>=ip) iang-=ip;
      T0 ar1=csarr[2*iang], ai1=csarr[2*iang+1];
      iang+=l; if (iang>=ip) iang-=ip;
      T0 ar2=csarr[2*iang], ai2=csarr[2*iang+1];
      for (size_t ik=0; ik<idl1; ++ik)                       // 125
        {
        CH2(ik,l ) += ar1*C2(ik,j )+ar2*C2(ik,j +1);
        CH2(ik,lc) += ai1*C2(ik,jc)+ai2*C2(ik,jc-1);
        }
      }
    for (; j<ipph; ++j,--jc)              // 126
      {
      iang+=l; if (iang>=ip) iang-=ip;
      T0 ar=csarr[2*iang], ai=csarr[2*iang+1];
      for (size_t ik=0; ik<idl1; ++ik)                       // 125
        {
        CH2(ik,l ) += ar*C2(ik,j );
        CH2(ik,lc) += ai*C2(ik,jc);
        }
      }
    }
  for (size_t ik=0; ik<idl1; ++ik)                         // 101
    CH2(ik,0) = C2(ik,0);
  for (size_t j=1; j<ipph; ++j)                              // 129
    for (size_t ik=0; ik<idl1; ++ik)                         // 128
      CH2(ik,0) += C2(ik,j);

// everything in CH at this point!
//memset(cc,0,ip*l1*ido*sizeof(double));

  for (size_t k=0; k<l1; ++k)                                // 131
    for (size_t i=0; i<ido; ++i)                             // 130
      CC(i,0,k) = CH(i,k,0);

  for (size_t j=1, jc=ip-1; j<ipph; ++j,--jc)                // 137
    {
    size_t j2=2*j-1;
    for (size_t k=0; k<l1; ++k)                              // 136
      {
      CC(ido-1,j2,k) = CH(0,k,j);
      CC(0,j2+1,k) = CH(0,k,jc);
      }
    }

  if (ido==1) return;

  for (size_t j=1, jc=ip-1; j<ipph; ++j,--jc)                // 140
    {
    size_t j2=2*j-1;
    for(size_t k=0; k<l1; ++k)                               // 139
      for(size_t i=1, ic=ido-i-2; i<=ido-2; i+=2, ic-=2)      // 138
        {
        CC(i   ,j2+1,k) = CH(i  ,k,j )+CH(i  ,k,jc);
        CC(ic  ,j2  ,k) = CH(i  ,k,j )-CH(i  ,k,jc);
        CC(i+1 ,j2+1,k) = CH(i+1,k,j )+CH(i+1,k,jc);
        CC(ic+1,j2  ,k) = CH(i+1,k,jc)-CH(i+1,k,j );
        }
    }
  }

template<typename T> void radb2(size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa) const
  {
  auto WA = [wa,ido](size_t x, size_t i) { return wa[i+x*(ido-1)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+2*c)]; };
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };

  for (size_t k=0; k<l1; k++)
    PM (CH(0,k,0),CH(0,k,1),CC(0,0,k),CC(ido-1,1,k));
  if ((ido&1)==0)
    for (size_t k=0; k<l1; k++)
      {
      CH(ido-1,k,0) = 2*CC(ido-1,0,k);
      CH(ido-1,k,1) =-2*CC(0    ,1,k);
      }
  if (ido<=2) return;
  for (size_t k=0; k<l1;++k)
    for (size_t i=2; i<ido; i+=2)
      {
      size_t ic=ido-i;
      T ti2, tr2;
      PM (CH(i-1,k,0),tr2,CC(i-1,0,k),CC(ic-1,1,k));
      PM (ti2,CH(i  ,k,0),CC(i  ,0,k),CC(ic  ,1,k));
      MULPM (CH(i,k,1),CH(i-1,k,1),WA(0,i-2),WA(0,i-1),ti2,tr2);
      }
  }

template<typename T> void radb3(size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 taur=-0.5, taui=T0(0.8660254037844386467637231707529362L);

  auto WA = [wa,ido](size_t x, size_t i) { return wa[i+x*(ido-1)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+3*c)]; };
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };

  for (size_t k=0; k<l1; k++)
    {
    T tr2=2*CC(ido-1,1,k);
    T cr2=CC(0,0,k)+taur*tr2;
    CH(0,k,0)=CC(0,0,k)+tr2;
    T ci3=2*taui*CC(0,2,k);
    PM (CH(0,k,2),CH(0,k,1),cr2,ci3);
    }
  if (ido==1) return;
  for (size_t k=0; k<l1; k++)
    for (size_t i=2, ic=ido-2; i<ido; i+=2, ic-=2)
      {
      T tr2=CC(i-1,2,k)+CC(ic-1,1,k); // t2=CC(I) + conj(CC(ic))
      T ti2=CC(i  ,2,k)-CC(ic  ,1,k);
      T cr2=CC(i-1,0,k)+taur*tr2;     // c2=CC +taur*t2
      T ci2=CC(i  ,0,k)+taur*ti2;
      CH(i-1,k,0)=CC(i-1,0,k)+tr2;         // CH=CC+t2
      CH(i  ,k,0)=CC(i  ,0,k)+ti2;
      T cr3=taui*(CC(i-1,2,k)-CC(ic-1,1,k));// c3=taui*(CC(i)-conj(CC(ic)))
      T ci3=taui*(CC(i  ,2,k)+CC(ic  ,1,k));
      T di2, di3, dr2, dr3;
      PM(dr3,dr2,cr2,ci3); // d2= (cr2-ci3, ci2+cr3) = c2+i*c3
      PM(di2,di3,ci2,cr3); // d3= (cr2+ci3, ci2-cr3) = c2-i*c3
      MULPM(CH(i,k,1),CH(i-1,k,1),WA(0,i-2),WA(0,i-1),di2,dr2); // ch = WA*d2
      MULPM(CH(i,k,2),CH(i-1,k,2),WA(1,i-2),WA(1,i-1),di3,dr3);
      }
  }

template<typename T> void radb4(size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 sqrt2=T0(1.414213562373095048801688724209698L);

  auto WA = [wa,ido](size_t x, size_t i) { return wa[i+x*(ido-1)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+4*c)]; };
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };

  for (size_t k=0; k<l1; k++)
    {
    T tr1, tr2;
    PM (tr2,tr1,CC(0,0,k),CC(ido-1,3,k));
    T tr3=2*CC(ido-1,1,k);
    T tr4=2*CC(0,2,k);
    PM (CH(0,k,0),CH(0,k,2),tr2,tr3);
    PM (CH(0,k,3),CH(0,k,1),tr1,tr4);
    }
  if ((ido&1)==0)
    for (size_t k=0; k<l1; k++)
      {
      T tr1,tr2,ti1,ti2;
      PM (ti1,ti2,CC(0    ,3,k),CC(0    ,1,k));
      PM (tr2,tr1,CC(ido-1,0,k),CC(ido-1,2,k));
      CH(ido-1,k,0)=tr2+tr2;
      CH(ido-1,k,1)=sqrt2*(tr1-ti1);
      CH(ido-1,k,2)=ti2+ti2;
      CH(ido-1,k,3)=-sqrt2*(tr1+ti1);
      }
  if (ido<=2) return;
  for (size_t k=0; k<l1;++k)
    for (size_t i=2; i<ido; i+=2)
      {
      T ci2, ci3, ci4, cr2, cr3, cr4, ti1, ti2, ti3, ti4, tr1, tr2, tr3, tr4;
      size_t ic=ido-i;
      PM (tr2,tr1,CC(i-1,0,k),CC(ic-1,3,k));
      PM (ti1,ti2,CC(i  ,0,k),CC(ic  ,3,k));
      PM (tr4,ti3,CC(i  ,2,k),CC(ic  ,1,k));
      PM (tr3,ti4,CC(i-1,2,k),CC(ic-1,1,k));
      PM (CH(i-1,k,0),cr3,tr2,tr3);
      PM (CH(i  ,k,0),ci3,ti2,ti3);
      PM (cr4,cr2,tr1,tr4);
      PM (ci2,ci4,ti1,ti4);
      MULPM (CH(i,k,1),CH(i-1,k,1),WA(0,i-2),WA(0,i-1),ci2,cr2);
      MULPM (CH(i,k,2),CH(i-1,k,2),WA(1,i-2),WA(1,i-1),ci3,cr3);
      MULPM (CH(i,k,3),CH(i-1,k,3),WA(2,i-2),WA(2,i-1),ci4,cr4);
      }
  }

template<typename T> void radb5(size_t ido, size_t l1,
  const T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa) const
  {
  constexpr T0 tr11= T0(0.3090169943749474241022934171828191L),
               ti11= T0(0.9510565162951535721164393333793821L),
               tr12= T0(-0.8090169943749474241022934171828191L),
               ti12= T0(0.5877852522924731291687059546390728L);

  auto WA = [wa,ido](size_t x, size_t i) { return wa[i+x*(ido-1)]; };
  auto CC = [cc,ido](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+5*c)]; };
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };

  for (size_t k=0; k<l1; k++)
    {
    T ti5=CC(0,2,k)+CC(0,2,k);
    T ti4=CC(0,4,k)+CC(0,4,k);
    T tr2=CC(ido-1,1,k)+CC(ido-1,1,k);
    T tr3=CC(ido-1,3,k)+CC(ido-1,3,k);
    CH(0,k,0)=CC(0,0,k)+tr2+tr3;
    T cr2=CC(0,0,k)+tr11*tr2+tr12*tr3;
    T cr3=CC(0,0,k)+tr12*tr2+tr11*tr3;
    T ci4, ci5;
    MULPM(ci5,ci4,ti5,ti4,ti11,ti12);
    PM(CH(0,k,4),CH(0,k,1),cr2,ci5);
    PM(CH(0,k,3),CH(0,k,2),cr3,ci4);
    }
  if (ido==1) return;
  for (size_t k=0; k<l1;++k)
    for (size_t i=2, ic=ido-2; i<ido; i+=2, ic-=2)
      {
      T tr2, tr3, tr4, tr5, ti2, ti3, ti4, ti5;
      PM(tr2,tr5,CC(i-1,2,k),CC(ic-1,1,k));
      PM(ti5,ti2,CC(i  ,2,k),CC(ic  ,1,k));
      PM(tr3,tr4,CC(i-1,4,k),CC(ic-1,3,k));
      PM(ti4,ti3,CC(i  ,4,k),CC(ic  ,3,k));
      CH(i-1,k,0)=CC(i-1,0,k)+tr2+tr3;
      CH(i  ,k,0)=CC(i  ,0,k)+ti2+ti3;
      T cr2=CC(i-1,0,k)+tr11*tr2+tr12*tr3;
      T ci2=CC(i  ,0,k)+tr11*ti2+tr12*ti3;
      T cr3=CC(i-1,0,k)+tr12*tr2+tr11*tr3;
      T ci3=CC(i  ,0,k)+tr12*ti2+tr11*ti3;
      T ci4, ci5, cr5, cr4;
      MULPM(cr5,cr4,tr5,tr4,ti11,ti12);
      MULPM(ci5,ci4,ti5,ti4,ti11,ti12);
      T dr2, dr3, dr4, dr5, di2, di3, di4, di5;
      PM(dr4,dr3,cr3,ci4);
      PM(di3,di4,ci3,cr4);
      PM(dr5,dr2,cr2,ci5);
      PM(di2,di5,ci2,cr5);
      MULPM(CH(i,k,1),CH(i-1,k,1),WA(0,i-2),WA(0,i-1),di2,dr2);
      MULPM(CH(i,k,2),CH(i-1,k,2),WA(1,i-2),WA(1,i-1),di3,dr3);
      MULPM(CH(i,k,3),CH(i-1,k,3),WA(2,i-2),WA(2,i-1),di4,dr4);
      MULPM(CH(i,k,4),CH(i-1,k,4),WA(3,i-2),WA(3,i-1),di5,dr5);
      }
  }

template<typename T> void radbg(size_t ido, size_t ip, size_t l1,
  T * POCKETFFT_RESTRICT cc, T * POCKETFFT_RESTRICT ch,
  const T0 * POCKETFFT_RESTRICT wa, const T0 * POCKETFFT_RESTRICT csarr) const
  {
  const size_t cdim=ip;
  size_t ipph=(ip+1)/ 2;
  size_t idl1 = ido*l1;

  auto CC = [cc,ido,cdim](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+cdim*c)]; };
  auto CH = [ch,ido,l1](size_t a, size_t b, size_t c) -> T&
    { return ch[a+ido*(b+l1*c)]; };
  auto C1 = [cc,ido,l1](size_t a, size_t b, size_t c) -> const T&
    { return cc[a+ido*(b+l1*c)]; };
  auto C2 = [cc,idl1](size_t a, size_t b) -> T&
    { return cc[a+idl1*b]; };
  auto CH2 = [ch,idl1](size_t a, size_t b) -> T&
    { return ch[a+idl1*b]; };

  for (size_t k=0; k<l1; ++k)        // 102
    for (size_t i=0; i<ido; ++i)     // 101
      CH(i,k,0) = CC(i,0,k);
  for (size_t j=1, jc=ip-1; j<ipph; ++j, --jc)   // 108
    {
    size_t j2=2*j-1;
    for (size_t k=0; k<l1; ++k)
      {
      CH(0,k,j ) = 2*CC(ido-1,j2,k);
      CH(0,k,jc) = 2*CC(0,j2+1,k);
      }
    }

  if (ido!=1)
    {
    for (size_t j=1, jc=ip-1; j<ipph; ++j,--jc)   // 111
      {
      size_t j2=2*j-1;
      for (size_t k=0; k<l1; ++k)
        for (size_t i=1, ic=ido-i-2; i<=ido-2; i+=2, ic-=2)      // 109
          {
          CH(i  ,k,j ) = CC(i  ,j2+1,k)+CC(ic  ,j2,k);
          CH(i  ,k,jc) = CC(i  ,j2+1,k)-CC(ic  ,j2,k);
          CH(i+1,k,j ) = CC(i+1,j2+1,k)-CC(ic+1,j2,k);
          CH(i+1,k,jc) = CC(i+1,j2+1,k)+CC(ic+1,j2,k);
          }
      }
    }
  for (size_t l=1,lc=ip-1; l<ipph; ++l,--lc)
    {
    for (size_t ik=0; ik<idl1; ++ik)
      {
      C2(ik,l ) = CH2(ik,0)+csarr[2*l]*CH2(ik,1)+csarr[4*l]*CH2(ik,2);
      C2(ik,lc) = csarr[2*l+1]*CH2(ik,ip-1)+csarr[4*l+1]*CH2(ik,ip-2);
      }
    size_t iang=2*l;
    size_t j=3,jc=ip-3;
    for(; j<ipph-3; j+=4,jc-=4)
      {
      iang+=l; if(iang>ip) iang-=ip;
      T0 ar1=csarr[2*iang], ai1=csarr[2*iang+1];
      iang+=l; if(iang>ip) iang-=ip;
      T0 ar2=csarr[2*iang], ai2=csarr[2*iang+1];
      iang+=l; if(iang>ip) iang-=ip;
      T0 ar3=csarr[2*iang], ai3=csarr[2*iang+1];
      iang+=l; if(iang>ip) iang-=ip;
      T0 ar4=csarr[2*iang], ai4=csarr[2*iang+1];
      for (size_t ik=0; ik<idl1; ++ik)
        {
        C2(ik,l ) += ar1*CH2(ik,j )+ar2*CH2(ik,j +1)
                    +ar3*CH2(ik,j +2)+ar4*CH2(ik,j +3);
        C2(ik,lc) += ai1*CH2(ik,jc)+ai2*CH2(ik,jc-1)
                    +ai3*CH2(ik,jc-2)+ai4*CH2(ik,jc-3);
        }
      }
    for(; j<ipph-1; j+=2,jc-=2)
      {
      iang+=l; if(iang>ip) iang-=ip;
      T0 ar1=csarr[2*iang], ai1=csarr[2*iang+1];
      iang+=l; if(iang>ip) iang-=ip;
      T0 ar2=csarr[2*iang], ai2=csarr[2*iang+1];
      for (size_t ik=0; ik<idl1; ++ik)
        {
        C2(ik,l ) += ar1*CH2(ik,j )+ar2*CH2(ik,j +1);
        C2(ik,lc) += ai1*CH2(ik,jc)+ai2*CH2(ik,jc-1);
        }
      }
    for(; j<ipph; ++j,--jc)
      {
      iang+=l; if(iang>ip) iang-=ip;
      T0 war=csarr[2*iang], wai=csarr[2*iang+1];
      for (size_t ik=0; ik<idl1; ++ik)
        {
        C2(ik,l ) += war*CH2(ik,j );
        C2(ik,lc) += wai*CH2(ik,jc);
        }
      }
    }
  for (size_t j=1; j<ipph; ++j)
    for (size_t ik=0; ik<idl1; ++ik)
      CH2(ik,0) += CH2(ik,j);
  for (size_t j=1, jc=ip-1; j<ipph; ++j,--jc)   // 124
    for (size_t k=0; k<l1; ++k)
      PM(CH(0,k,jc),CH(0,k,j),C1(0,k,j),C1(0,k,jc));

  if (ido==1) return;

  for (size_t j=1, jc=ip-1; j<ipph; ++j, --jc)  // 127
    for (size_t k=0; k<l1; ++k)
      for (size_t i=1; i<=ido-2; i+=2)
        {
        CH(i  ,k,j ) = C1(i  ,k,j)-C1(i+1,k,jc);
        CH(i  ,k,jc) = C1(i  ,k,j)+C1(i+1,k,jc);
        CH(i+1,k,j ) = C1(i+1,k,j)+C1(i  ,k,jc);
        CH(i+1,k,jc) = C1(i+1,k,j)-C1(i  ,k,jc);
        }

// All in CH

  for (size_t j=1; j<ip; ++j)
    {
    size_t is = (j-1)*(ido-1);
    for (size_t k=0; k<l1; ++k)
      {
      size_t idij = is;
      for (size_t i=1; i<=ido-2; i+=2)
        {
        T t1=CH(i,k,j), t2=CH(i+1,k,j);
        CH(i  ,k,j) = wa[idij]*t1-wa[idij+1]*t2;
        CH(i+1,k,j) = wa[idij]*t2+wa[idij+1]*t1;
        idij+=2;
        }
      }
    }
  }

    template<typename T> void copy_and_norm(T *c, T *p1, T0 fct) const
      {
      if (p1!=c)
        {
        if (fct!=1.)
          for (size_t i=0; i<length; ++i)
            c[i] = fct*p1[i];
        else
          std::copy_n (p1, length, c);
        }
      else
        if (fct!=1.)
          for (size_t i=0; i<length; ++i)
            c[i] *= fct;
      }

  public:
    template<typename T> void exec(T c[], T0 fct, bool r2hc) const
      {
      if (length==1) { c[0]*=fct; return; }
      size_t nf=fact.size();
      arr<T> ch(length);
      T *p1=c, *p2=ch.data();

      if (r2hc)
        for(size_t k1=0, l1=length; k1<nf;++k1)
          {
          size_t k=nf-k1-1;
          size_t ip=fact[k].fct;
          size_t ido=length / l1;
          l1 /= ip;
          if(ip==4)
            radf4(ido, l1, p1, p2, fact[k].tw);
          else if(ip==2)
            radf2(ido, l1, p1, p2, fact[k].tw);
          else if(ip==3)
            radf3(ido, l1, p1, p2, fact[k].tw);
          else if(ip==5)
            radf5(ido, l1, p1, p2, fact[k].tw);
          else
            { radfg(ido, ip, l1, p1, p2, fact[k].tw, fact[k].tws); std::swap (p1,p2); }
          std::swap (p1,p2);
          }
      else
        for(size_t k=0, l1=1; k<nf; k++)
          {
          size_t ip = fact[k].fct,
                 ido= length/(ip*l1);
          if(ip==4)
            radb4(ido, l1, p1, p2, fact[k].tw);
          else if(ip==2)
            radb2(ido, l1, p1, p2, fact[k].tw);
          else if(ip==3)
            radb3(ido, l1, p1, p2, fact[k].tw);
          else if(ip==5)
            radb5(ido, l1, p1, p2, fact[k].tw);
          else
            radbg(ido, ip, l1, p1, p2, fact[k].tw, fact[k].tws);
          std::swap (p1,p2);
          l1*=ip;
          }

      copy_and_norm(c,p1,fct);
      }

  private:
    void factorize()
      {
      size_t len=length;
      while ((len%4)==0)
        { add_factor(4); len>>=2; }
      if ((len%2)==0)
        {
        len>>=1;
        // factor 2 should be at the front of the factor list
        add_factor(2);
        std::swap(fact[0].fct, fact.back().fct);
        }
      for (size_t divisor=3; divisor*divisor<=len; divisor+=2)
        while ((len%divisor)==0)
          {
          add_factor(divisor);
          len/=divisor;
          }
      if (len>1) add_factor(len);
      }

    size_t twsize() const
      {
      size_t twsz=0, l1=1;
      for (size_t k=0; k<fact.size(); ++k)
        {
        size_t ip=fact[k].fct, ido=length/(l1*ip);
        twsz+=(ip-1)*(ido-1);
        if (ip>5) twsz+=2*ip;
        l1*=ip;
        }
      return twsz;
      }

    void comp_twiddle()
      {
      sincos_2pibyn<T0> twid(length);
      size_t l1=1;
      T0 *ptr=mem.data();
      for (size_t k=0; k<fact.size(); ++k)
        {
        size_t ip=fact[k].fct, ido=length/(l1*ip);
        if (k<fact.size()-1) // last factor doesn't need twiddles
          {
          fact[k].tw=ptr; ptr+=(ip-1)*(ido-1);
          for (size_t j=1; j<ip; ++j)
            for (size_t i=1; i<=(ido-1)/2; ++i)
              {
              fact[k].tw[(j-1)*(ido-1)+2*i-2] = twid[j*l1*i].r;
              fact[k].tw[(j-1)*(ido-1)+2*i-1] = twid[j*l1*i].i;
              }
          }
        if (ip>5) // special factors required by *g functions
          {
          fact[k].tws=ptr; ptr+=2*ip;
          fact[k].tws[0] = 1.;
          fact[k].tws[1] = 0.;
          for (size_t i=2, ic=2*ip-2; i<=ic; i+=2, ic-=2)
            {
            fact[k].tws[i  ] = twid[i/2*(length/ip)].r;
            fact[k].tws[i+1] = twid[i/2*(length/ip)].i;
            fact[k].tws[ic]   = twid[i/2*(length/ip)].r;
            fact[k].tws[ic+1] = -twid[i/2*(length/ip)].i;
            }
          }
        l1*=ip;
        }
      }

  public:
    POCKETFFT_NOINLINE explicit rfftp(size_t length_)
      : length(length_)
      {
      if (length==0) POCKETFFT_THROW(std::runtime_error("zero-length FFT requested"));
      if (length==1) return;
      factorize();
      mem.resize(twsize());
      comp_twiddle();
      }
};

//
// complex Bluestein transforms
//

template<typename T0> class fftblue
  {
  private:
    size_t n, n2;
    cfftp<T0> plan;
    arr<cmplx<T0>> mem;
    cmplx<T0> *bk, *bkf;

    template<bool fwd, typename T> void fft(cmplx<T> c[], T0 fct) const
      {
      arr<cmplx<T>> akf(n2);

      /* initialize a_k and FFT it */
      for (size_t m=0; m<n; ++m)
        special_mul<fwd>(c[m],bk[m],akf[m]);
      auto zero = akf[0]*T0(0);
      for (size_t m=n; m<n2; ++m)
        akf[m]=zero;

      plan.exec (akf.data(),1.,true);

      /* do the convolution */
      akf[0] = akf[0].template special_mul<!fwd>(bkf[0]);
      for (size_t m=1; m<(n2+1)/2; ++m)
        {
        akf[m] = akf[m].template special_mul<!fwd>(bkf[m]);
        akf[n2-m] = akf[n2-m].template special_mul<!fwd>(bkf[m]);
        }
      if ((n2&1)==0)
        akf[n2/2] = akf[n2/2].template special_mul<!fwd>(bkf[n2/2]);

      /* inverse FFT */
      plan.exec (akf.data(),1.,false);

      /* multiply by b_k */
      for (size_t m=0; m<n; ++m)
        c[m] = akf[m].template special_mul<fwd>(bk[m])*fct;
      }

  public:
    POCKETFFT_NOINLINE explicit fftblue(size_t length)
      : n(length), n2(util::good_size_cmplx(n*2-1)), plan(n2), mem(n+n2/2+1),
        bk(mem.data()), bkf(mem.data()+n)
      {
      /* initialize b_k */
      sincos_2pibyn<T0> tmp(2*n);
      bk[0].Set(1, 0);

      size_t coeff=0;
      for (size_t m=1; m<n; ++m)
        {
        coeff+=2*m-1;
        if (coeff>=2*n) coeff-=2*n;
        bk[m] = tmp[coeff];
        }

      /* initialize the zero-padded, Fourier transformed b_k. Add normalisation. */
      arr<cmplx<T0>> tbkf(n2);
      T0 xn2 = T0(1)/T0(n2);
      tbkf[0] = bk[0]*xn2;
      for (size_t m=1; m<n; ++m)
        tbkf[m] = tbkf[n2-m] = bk[m]*xn2;
      for (size_t m=n;m<=(n2-n);++m)
        tbkf[m].Set(0.,0.);
      plan.exec(tbkf.data(),1.,true);
      for (size_t i=0; i<n2/2+1; ++i)
        bkf[i] = tbkf[i];
      }

    template<typename T> void exec(cmplx<T> c[], T0 fct, bool fwd) const
      { fwd ? fft<true>(c,fct) : fft<false>(c,fct); }

    template<typename T> void exec_r(T c[], T0 fct, bool fwd)
      {
      arr<cmplx<T>> tmp(n);
      if (fwd)
        {
        auto zero = T0(0)*c[0];
        for (size_t m=0; m<n; ++m)
          tmp[m].Set(c[m], zero);
        fft<true>(tmp.data(),fct);
        c[0] = tmp[0].r;
        std::copy_n (&tmp[1].r, n-1, &c[1]);
        }
      else
        {
        tmp[0].Set(c[0],c[0]*0);
        std::copy_n (c+1, n-1, &tmp[1].r);
        if ((n&1)==0) tmp[n/2].i=T0(0)*c[0];
        for (size_t m=1; 2*m<n; ++m)
          tmp[n-m].Set(tmp[m].r, -tmp[m].i);
        fft<false>(tmp.data(),fct);
        for (size_t m=0; m<n; ++m)
          c[m] = tmp[m].r;
        }
      }
  };

#ifdef POCKETFFT_RVV
// ---- begin pocketfft_rvv.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// pocketfft_rvv.h - an engine for pocketfft in RISC-V Vector (RVV 1.0) intrinsics
//
// pocketfft_hdronly.h includes this file inside of its namespace detail; programs include only that
// one. The same code runs with vectors of any length from 128 bits on: every loop asks vsetvl how
// many elements it may process.
//
// There are two ways to compile it, and pocketfft_rvv/config.h chooses:
//  - The file is compiled with V (-march=rv64gcv, or a profile that contains it). Needs GCC 14 or
//    clang 17. Such a program needs a CPU with V in any case.
//  - The file is compiled without V (-march=rv64gc, what most Linux distributions use). The
//    functions in this namespace then carry target("arch=+v"), and pocketfft_hdronly.h enters them
//    only if enabled() finds V at run time. So one program runs on CPUs with and without V. Needs
//    Linux, a 64-bit CPU with double precision, and GCC 14 or clang 19.
// With GCC 14, files that include this must not be compiled with -flto: the compiler then fails.
//
// POCKETFFT_NO_RVV leaves the engine out, and so does pocketfft's own POCKETFFT_NO_VECTORS.
//
// Words with a special meaning here (docs/design.md explains the algorithms):
//   line         the numbers of one one-dimensional transform
//   pass         one step of a mixed-radix transform. As everywhere in pocketfft, ip is its radix,
//                l1 the product of the radices before it, and ido = n/(l1*ip)
//   leg          one of the ip inputs or outputs of a butterfly
//   lane         one element of a vector register
//   lock step    transforming several lines together, each of them in a lane of its own
//   row          element number k of all lines that are transformed in lock step
//   split        real and imaginary parts in separate arrays; the opposite is interleaved
//   packed       the format of rows in scratch memory: a vector of real parts, a vector of
//                imaginary parts, the next vector of real parts, and so on

#ifndef POCKETFFT_RVV
#  error "include pocketfft_hdronly.h, not this file"
#endif

namespace rvv
  {
// ---- begin pocketfft_rvv/cpu.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: finds out at run time whether the engine can be used.

// Whether the CPU has the ratified version of V. The kernels of some boards report V for the draft
// 0.7.1, too. There, "ta, ma" are reserved bits, and vtype becomes negative (vill).
POCKETFFT_RVV_TARGET inline bool has_ratified_v()
  {
  long vtype;
  __asm__ volatile("vsetvli %0, zero, e8, m1, ta, ma\n\tcsrr %0, vtype"
                   : "=r"(vtype)
                   :
                   : "vl", "vtype");
  return vtype >= 0;
  }

// Whether the engine is to be used; found out once. pocketfft_hdronly.h asks this before it calls
// anything else in this namespace, so a program compiled without V is safe on a CPU without V.
// The environment variable POCKETFFT_DISABLE_RVV, with any value, selects the scalar code.
inline bool enabled()
  {
  static const bool yes = []()
  {
#if defined(__linux__)
    if (std::getenv("POCKETFFT_DISABLE_RVV")) return false;
    // V is bit 'V' - 'A' of AT_HWCAP. The kernel sets it if this process may use vectors.
    const unsigned long v_bit = 1UL << ('V' - 'A');
    return ((getauxval(AT_HWCAP) & v_bit) != 0) && has_ratified_v();
#else
    return true;  // compiled with V, see config.h: the program needs a CPU with V anyway
#endif
  }();
  return yes;
  }
// ---- end pocketfft_rvv/cpu.h ----
// ---- begin pocketfft_rvv/vectors.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: vector registers of float and double, and the operations on them.

// vsetvl for elements of 64 bits, and the largest vector length. With clang 19 and 20, files that
// are compiled without V do not get these macros from riscv_vector.h, although the builtins behind
// them are there for functions with a target attribute.
#if defined(__clang__) && !defined(__riscv_vsetvl_e64m1)
#  define POCKETFFT_RVV_SETVL_E64(n, log2_lmul) __builtin_rvv_vsetvli(n, 3, log2_lmul)
#  define POCKETFFT_RVV_VLMAX_E64(log2_lmul) __builtin_rvv_vsetvlimax(3, log2_lmul)
#else
#  define POCKETFFT_RVV_SETVL_E64(n, log2_lmul) \
    (log2_lmul == 0 ? __riscv_vsetvl_e64m1(n) : __riscv_vsetvl_e64m2(n))
#  define POCKETFFT_RVV_VLMAX_E64(log2_lmul) \
    (log2_lmul == 0 ? __riscv_vsetvlmax_e64m1() : __riscv_vsetvlmax_e64m2())
#endif
POCKETFFT_RVV_INLINE size_t setvl_e64m1(size_t n) { return POCKETFFT_RVV_SETVL_E64(n, 0); }
POCKETFFT_RVV_INLINE size_t setvl_e64m2(size_t n) { return POCKETFFT_RVV_SETVL_E64(n, 1); }
POCKETFFT_RVV_INLINE size_t setvl_e32m1(size_t n) { return __riscv_vsetvl_e32m1(n); }
POCKETFFT_RVV_INLINE size_t setvl_e32m2(size_t n) { return __riscv_vsetvl_e32m2(n); }
POCKETFFT_RVV_INLINE size_t vlmax_e64m1() { return POCKETFFT_RVV_VLMAX_E64(0); }
POCKETFFT_RVV_INLINE size_t vlmax_e64m2() { return POCKETFFT_RVV_VLMAX_E64(1); }
POCKETFFT_RVV_INLINE size_t vlmax_e32m1() { return __riscv_vsetvlmax_e32m1(); }
POCKETFFT_RVV_INLINE size_t vlmax_e32m2() { return __riscv_vsetvlmax_e32m2(); }
#undef POCKETFFT_RVV_SETVL_E64
#undef POCKETFFT_RVV_VLMAX_E64

// Arithmetic: these intrinsics have the same name for all types.
template<typename T_, typename Vec>
struct vector_arithmetic
  {
  using T = T_;
  using vec = Vec;
  static POCKETFFT_RVV_INLINE vec add(vec a, vec b, size_t vl) { return __riscv_vfadd(a, b, vl); }
  static POCKETFFT_RVV_INLINE vec sub(vec a, vec b, size_t vl) { return __riscv_vfsub(a, b, vl); }
  static POCKETFFT_RVV_INLINE vec mul(vec a, vec b, size_t vl) { return __riscv_vfmul(a, b, vl); }
  static POCKETFFT_RVV_INLINE vec mul(vec a, T b, size_t vl) { return __riscv_vfmul(a, b, vl); }
  // sum + b*c
  static POCKETFFT_RVV_INLINE vec fma(vec sum, vec b, vec c, size_t vl)
    {
    return __riscv_vfmacc(sum, b, c, vl);
    }
  static POCKETFFT_RVV_INLINE vec fma(vec sum, vec b, T c, size_t vl)
    {
    return __riscv_vfmacc(sum, c, b, vl);
    }
  // sum - b*c
  static POCKETFFT_RVV_INLINE vec fms(vec sum, vec b, vec c, size_t vl)
    {
    return __riscv_vfnmsac(sum, b, c, vl);
    }
  static POCKETFFT_RVV_INLINE vec fms(vec sum, vec b, T c, size_t vl)
    {
    return __riscv_vfnmsac(sum, c, b, vl);
    }
  // b*c - sum
  static POCKETFFT_RVV_INLINE vec fmsr(vec sum, vec b, T c, size_t vl)
    {
    return __riscv_vfmsac(sum, c, b, vl);
    }
  };

// vector_ops<T, LMUL>: groups of LMUL registers with elements of type T. vec2 is a pair of them, as
// the segment instructions need it. Strides are in bytes.
template<typename T, size_t LMUL>
struct vector_ops;
// clang-format off
#define POCKETFFT_RVV_VECTOR_OPS(T_, SEW, LMUL) \
template<> struct vector_ops<T_, LMUL>: vector_arithmetic<T_, vfloat##SEW##m##LMUL##_t> \
  { \
  using vec2 = vfloat##SEW##m##LMUL##x2_t; \
  static POCKETFFT_RVV_INLINE size_t vlmax() { return vlmax_e##SEW##m##LMUL(); } \
  static POCKETFFT_RVV_INLINE size_t setvl(size_t n) { return setvl_e##SEW##m##LMUL(n); } \
  static POCKETFFT_RVV_INLINE vec load(const T *p, size_t vl) \
    { return __riscv_vle##SEW##_v_f##SEW##m##LMUL(p, vl); } \
  static POCKETFFT_RVV_INLINE vec load_strided(const T *p, ptrdiff_t stride, size_t vl) \
    { return __riscv_vlse##SEW##_v_f##SEW##m##LMUL(p, stride, vl); } \
  static POCKETFFT_RVV_INLINE vec2 load_interleaved(const T *p, size_t vl) \
    { return __riscv_vlseg2e##SEW##_v_f##SEW##m##LMUL##x2(p, vl); } \
  static POCKETFFT_RVV_INLINE void store(T *p, vec v, size_t vl) \
    { __riscv_vse##SEW(p, v, vl); } \
  static POCKETFFT_RVV_INLINE void store_strided(T *p, ptrdiff_t stride, vec v, size_t vl) \
    { __riscv_vsse##SEW(p, stride, v, vl); } \
  static POCKETFFT_RVV_INLINE void store_interleaved(T *p, vec a, vec b, size_t vl) \
    { __riscv_vsseg2e##SEW(p, __riscv_vcreate_v_f##SEW##m##LMUL##x2(a, b), vl); } \
  static POCKETFFT_RVV_INLINE vec get0(vec2 v) { return __riscv_vget_f##SEW##m##LMUL(v, 0); } \
  static POCKETFFT_RVV_INLINE vec get1(vec2 v) { return __riscv_vget_f##SEW##m##LMUL(v, 1); } \
  static POCKETFFT_RVV_INLINE vec set(T a, size_t vl) \
    { return __riscv_vfmv_v_f_f##SEW##m##LMUL(a, vl); } \
  };
POCKETFFT_RVV_VECTOR_OPS(double, 64, 1)
POCKETFFT_RVV_VECTOR_OPS(double, 64, 2)
POCKETFFT_RVV_VECTOR_OPS(float, 32, 1)
POCKETFFT_RVV_VECTOR_OPS(float, 32, 2)
#undef POCKETFFT_RVV_VECTOR_OPS
// clang-format on

// The number of elements in one register
template<typename T>
POCKETFFT_RVV_TARGET inline size_t lanes_per_register()
  {
  return vector_ops<T, 1>::vlmax();
  }

// std::min() for loops with vector instructions: that one would not be inlined there
POCKETFFT_RVV_INLINE size_t min_size(size_t a, size_t b) { return b < a ? b : a; }

// Products of complex vectors with (c, s), which may be vectors or numbers. They return through
// references, because a struct cannot hold vectors whose length is unknown at compile time.
// (re, im) = (a + i*b) * (c - i*s)
template<typename R, typename Factor>
POCKETFFT_RVV_INLINE void multiply_conj(typename R::vec a, typename R::vec b, Factor c, Factor s,
    typename R::vec &re, typename R::vec &im, size_t vl)
  {
  re = R::fma(R::mul(a, c, vl), b, s, vl);
  im = R::fms(R::mul(b, c, vl), a, s, vl);
  }
// (re, im) = (a + i*b) * (c + i*s)
template<typename R, typename Factor>
POCKETFFT_RVV_INLINE void multiply(typename R::vec a, typename R::vec b, Factor c, Factor s,
    typename R::vec &re, typename R::vec &im, size_t vl)
  {
  re = R::fms(R::mul(a, c, vl), b, s, vl);
  im = R::fma(R::mul(b, c, vl), a, s, vl);
  }
// ---- end pocketfft_rvv/vectors.h ----
// ---- begin pocketfft_rvv/tuning.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the numbers that choose between algorithms and limit sizes.
//
// They come from estimated cycles on four cores (bench/cycles.py, results/cycles.csv; the cost of
// each instruction is in plugins/costs/) and, where the size of caches matters, from a timing
// simulation (bench/gem5/, results/gem5_*.csv). None of them was measured on a board;
// docs/hardware-run-guide.md says how to do that. They change the speed of a transform, and of its
// result at most the last bits.

// Bytes of a row that a strip of columns fills when a long line is transformed as a matrix, and
// that a group of columns of an array with many rows fills. For experiments they can be set on the
// command line, to a multiple of 256 and for all files of a program alike.
#ifndef POCKETFFT_RVV_STRIP_BYTES
#  define POCKETFFT_RVV_STRIP_BYTES 512
#endif
#ifndef POCKETFFT_RVV_GROUP_BYTES
#  define POCKETFFT_RVV_GROUP_BYTES 512
#endif

namespace tuning
  {

// ---- one line by passes ----

// The cost of a pass with strided loads and stores, relative to one with consecutive elements
template<typename T0>
constexpr size_t strided_cost()
  {
  return sizeof(T0) == 8 ? 13 : 14;
  }
constexpr size_t consecutive_cost() { return 8; }

// Largest radix with a butterfly of its own; larger ones use radix_any
constexpr size_t max_own_radix() { return 11; }

// Rough number of cycles per leg and vector of a butterfly
inline double butterfly_cost(size_t ip)
  {
  static const double cost[max_own_radix() + 1] = {0, 0, 4, 7, 6.5, 11, 0, 15, 10, 0, 0, 22};
  return ip > max_own_radix() ? 10 + 0.9 * double(ip) : cost[ip];
  }

// ---- long lines ----

// From so many bytes on, a line of complex numbers is transformed as a matrix. With the scratch
// arrays of the passes it is then four times as large, and no longer fits a typical L2 cache.
constexpr size_t long_line_bytes() { return size_t(1) << 17; }

// The L2 cache that the scratch memory of a long line should fit, if input and output do as well;
// and how much of it the rows of one strip may take. Beyond this, strips are 256 bytes wide.
constexpr size_t small_l2_bytes() { return size_t(1) << 19; }
constexpr size_t max_strip_rows_bytes() { return size_t(1) << 16; }

// ---- lengths with a large prime factor ----

// Longest prime length that is calculated with the sums of the definition. Compared with passes and
// a convolution, the sums stop being faster at about 120 for a plan that is used many times, and at
// about 250 for one that is made for a single transform. For real numbers they take half as long.
constexpr size_t max_prime_complex() { return 180; }
constexpr size_t max_prime_real() { return 249; }

// Cycles per element of the shortest possible convolution for 2^lg <= n < 2^(lg+1) elements: a
// lower limit, which saves the search for a good length in most cases; and what the three
// multiplications cost in addition to the two transforms.
inline double min_convolution_cost(size_t lg) { return double(38 + 13 * lg); }
constexpr double convolution_product_cost() { return 8; }

// Cycles per element of the pass over real numbers for an odd length, with radix ip
inline double real_pass_cost(size_t ip) { return 5 + 0.45 * double(ip); }

// ---- lines in lock step ----

// A prime factor p costs a pass in lock step O(p) per element. Lengths with a larger one are
// transformed line by line, with Bluestein's algorithm.
constexpr size_t max_lock_step_factor() { return 128; }

// Lines that lie one after the other must be transposed before and after passes in lock step, and
// the longer a line is, the better it fills the vectors by itself. So there are limits for the
// length of such lines, and for their number: at least as many as fill one register, or two if a
// line of n real numbers fills this many registers by itself.
constexpr size_t min_lines() { return 8; }
constexpr size_t registers_of_a_long_line() { return 8; }
template<typename T0>
size_t max_real_length()
  {
  return std::max<size_t>(64, 28 * lanes_per_register<T0>());
  }
template<typename T0>
constexpr size_t max_dct_length()
  {
  return 1024 / sizeof(T0);
  }

// ---- memory ----

constexpr size_t cache_line_bytes() { return 64; }

// Scratch memory for the rows of a group of lines. Columns of an array may use the L2 cache,
// because only the first pass goes through all rows. The L1 cache has to hold lines that lie one
// after the other, too, and has to have room left for them.
constexpr size_t max_group_bytes_columns() { return size_t(1) << 21; }
constexpr size_t max_group_bytes_lines() { return size_t(1) << 15; }

// Up to so many rows a group of columns fills 256 bytes of a row, and all its rows fit an L1 cache
// of 64 KiB; with more rows it fills POCKETFFT_RVV_GROUP_BYTES.
constexpr size_t max_rows_of_narrow_group() { return 256; }
constexpr size_t narrow_bytes() { return 256; }

  }  // namespace tuning
// ---- end pocketfft_rvv/tuning.h ----
// ---- begin pocketfft_rvv/constants.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: cosines and sines of the short transforms.

// cos(2 pi k/n) and sin(2 pi k/n) as cos<k>_<n> and sin<k>_<n>
template<typename T>
struct constants
  {
  static constexpr T sqrt_half() { return T(0.707106781186547524400844362104849L); }

  static constexpr T sin1_3() { return T(0.8660254037844386467637231707529362L); }

  static constexpr T cos1_5() { return T(0.3090169943749474241022934171828191L); }
  static constexpr T sin1_5() { return T(0.9510565162951535721164393333793821L); }
  static constexpr T cos2_5() { return T(-0.8090169943749474241022934171828191L); }
  static constexpr T sin2_5() { return T(0.5877852522924731291687059546390728L); }

  static constexpr T cos1_7() { return T(0.6234898018587335305250048840042398L); }
  static constexpr T sin1_7() { return T(0.7818314824680298087084445266740578L); }
  static constexpr T cos2_7() { return T(-0.2225209339563144042889025644967948L); }
  static constexpr T sin2_7() { return T(0.9749279121818236070181316829939312L); }
  static constexpr T cos3_7() { return T(-0.9009688679024191262361023195074451L); }
  static constexpr T sin3_7() { return T(0.433883739117558120475768332848359L); }

  static constexpr T cos1_11() { return T(0.8412535328311811688618116489193677L); }
  static constexpr T sin1_11() { return T(0.5406408174555975821076359543186917L); }
  static constexpr T cos2_11() { return T(0.4154150130018864255292741492296232L); }
  static constexpr T sin2_11() { return T(0.9096319953545183714117153830790285L); }
  static constexpr T cos3_11() { return T(-0.1423148382732851404437926686163697L); }
  static constexpr T sin3_11() { return T(0.9898214418809327323760920377767188L); }
  static constexpr T cos4_11() { return T(-0.6548607339452850640569250724662936L); }
  static constexpr T sin4_11() { return T(0.7557495743542582837740358439723444L); }
  static constexpr T cos5_11() { return T(-0.9594929736144973898903680570663277L); }
  static constexpr T sin5_11() { return T(0.2817325568414296977114179153466169L); }
  };

// The sum of all inputs of a long butterfly is made of partial sums of so many pairs. A single
// running sum of similar numbers would collect rounding errors of one sign.
constexpr size_t pairs_per_partial_sum() { return 16; }
// ---- end pocketfft_rvv/constants.h ----
// ---- begin pocketfft_rvv/access.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: how a butterfly reads its inputs, applies its twiddle factors and writes
// its outputs.

// ---- memory access policies ----

// A butterfly of radix ip reads legs 0..ip-1 and writes legs 0..ip-1. A policy knows where lane 0
// of leg 0 is, the distance between two legs (in elements of T) and how the lanes of one leg are
// spread in memory.
struct leg_offset
  {
  ptrdiff_t o;
  };
template<typename R>
struct in_split  // separate re and im arrays, consecutive lanes
  {
  using T = typename R::T;
  using vec = typename R::vec;
  using tok = leg_offset;
  const T *r, *i;
  ptrdiff_t leg;
  POCKETFFT_RVV_INLINE tok get(ptrdiff_t j, size_t) const { return {j * leg}; }
  POCKETFFT_RVV_INLINE vec re(tok t, size_t vl) const { return R::load(r + t.o, vl); }
  POCKETFFT_RVV_INLINE vec im(tok t, size_t vl) const { return R::load(i + t.o, vl); }
  };
template<typename R>
struct in_split_strided  // separate re and im arrays, lanes bs bytes apart
  {
  using T = typename R::T;
  using vec = typename R::vec;
  using tok = leg_offset;
  const T *r, *i;
  ptrdiff_t leg, bs;
  POCKETFFT_RVV_INLINE tok get(ptrdiff_t j, size_t) const { return {j * leg}; }
  POCKETFFT_RVV_INLINE vec re(tok t, size_t vl) const { return R::load_strided(r + t.o, bs, vl); }
  POCKETFFT_RVV_INLINE vec im(tok t, size_t vl) const { return R::load_strided(i + t.o, bs, vl); }
  };
template<typename R, bool swap>
struct in_interleaved  // interleaved complex numbers, consecutive lanes; swap: exchange re and im
  {
  using T = typename R::T;
  using vec = typename R::vec;
  using tok = typename R::vec2;
  const T *p;
  ptrdiff_t leg;
  POCKETFFT_RVV_INLINE tok get(ptrdiff_t j, size_t vl) const
    {
    return R::load_interleaved(p + j * leg, vl);
    }
  POCKETFFT_RVV_INLINE vec re(tok t, size_t) const { return swap ? R::get1(t) : R::get0(t); }
  POCKETFFT_RVV_INLINE vec im(tok t, size_t) const { return swap ? R::get0(t) : R::get1(t); }
  };
template<typename R>
struct out_split
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *r, *i;
  ptrdiff_t leg;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    R::store(r + j * leg, a, vl);
    R::store(i + j * leg, b, vl);
    }
  };
template<typename R>
struct out_split_strided
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *r, *i;
  ptrdiff_t leg, bs;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    R::store_strided(r + j * leg, bs, a, vl);
    R::store_strided(i + j * leg, bs, b, vl);
    }
  };
template<typename R, bool swap, bool scale>
struct out_interleaved
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *p;
  ptrdiff_t leg;
  T fct;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    if (scale)
      {
      a = R::mul(a, fct, vl);
      b = R::mul(b, fct, vl);
      }
    if (swap)
      R::store_interleaved(p + j * leg, b, a, vl);
    else
      R::store_interleaved(p + j * leg, a, b, vl);
    }
  };

// ---- twiddle policies: write (a + i*b) * conj(w_j) to leg j = 1..ip-1 ----

struct twiddle_none
  {
  template<typename R, typename Out>
  static POCKETFFT_RVV_INLINE void put(
      twiddle_none, const Out &o, ptrdiff_t j, typename R::vec a, typename R::vec b, size_t vl)
    {
    o.put(j, a, b, vl);
    }
  };
// Tables: chunks of twiddle_chunk lanes; in a chunk first the cosines of leg 1, then its sines,
// then leg 2, ... The size of a chunk, a vector of 1024 bits, is the same on every CPU: a plan may
// be used on a core with another vector length than the one that made it.
template<typename T>
constexpr ptrdiff_t twiddle_chunk()
  {
  return ptrdiff_t(128 / sizeof(T));
  }
template<typename T>
struct twiddle_per_lane  // one twiddle per lane
  {
  const T *w;  // leg 1, first lane
  template<typename R, typename Out>
  static POCKETFFT_RVV_INLINE void put(twiddle_per_lane t, const Out &o, ptrdiff_t j,
      typename R::vec a, typename R::vec b, size_t vl)
    {
    typename R::vec x = R::load(t.w + (2 * j - 2) * twiddle_chunk<T>(), vl),
                    y = R::load(t.w + (2 * j - 1) * twiddle_chunk<T>(), vl);
    o.put(j, R::fma(R::mul(a, x, vl), b, y, vl), R::fms(R::mul(b, x, vl), a, y, vl), vl);
    }
  };
template<typename T>
struct twiddle_shared  // the same twiddle for all lanes, read from the table
  {
  const T *w;
  POCKETFFT_RVV_INLINE T cos(ptrdiff_t j) const { return w[(2 * j - 2) * twiddle_chunk<T>()]; }
  POCKETFFT_RVV_INLINE T sin(ptrdiff_t j) const { return w[(2 * j - 1) * twiddle_chunk<T>()]; }
  template<typename R, typename Out>
  static POCKETFFT_RVV_INLINE void put(
      twiddle_shared t, const Out &o, ptrdiff_t j, typename R::vec a, typename R::vec b, size_t vl)
    {
    const T x = t.cos(j), y = t.sin(j);
    o.put(j, R::fma(R::mul(a, x, vl), b, y, vl), R::fms(R::mul(b, x, vl), a, y, vl), vl);
    }
  };
template<typename T, size_t N>
struct twiddle_shared_loaded  // the same, loaded once for several vectors of lanes
  {
  T x[N], y[N];
  template<typename R, typename Out>
  static POCKETFFT_RVV_INLINE void put(const twiddle_shared_loaded &t, const Out &o, ptrdiff_t j,
      typename R::vec a, typename R::vec b, size_t vl)
    {
    o.put(j, R::fma(R::mul(a, t.x[j - 1], vl), b, t.y[j - 1], vl),
        R::fms(R::mul(b, t.x[j - 1], vl), a, t.y[j - 1], vl), vl);
    }
  };

template<typename R_, typename In, typename Out, typename Tw>
struct butterfly_io
  {
  using R = R_;
  using vec = typename R::vec;
  size_t vl;
  In in;
  Out out;
  Tw tw;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b) const
    {
    Tw::template put<R>(tw, out, j, a, b, vl);
    }
  };
// ---- end pocketfft_rvv/access.h ----
// ---- begin pocketfft_rvv/butterflies.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the complex butterflies, one source for each radix.

// ---- butterflies ----

// Forward transform only (the backward one is the forward one with re and im exchanged). All legs
// are read before the first one is written, so a pass may work in place. FFTPACK's decimation in
// frequency: twiddles on the output side. GCC's scheduler moves all loads to the beginning and all
// stores to the end, and starts all sums at the same time. The larger radices have no registers
// left for that. Loads and stores do not move across this.
POCKETFFT_RVV_INLINE void fence()
  {
#if !defined(__clang__)
  __asm__ volatile("" : : : "memory");
#endif
  }
#define POCKETFFT_RVV_READ(v, j)                                  \
  const auto v##_t = c.in.get(j, vl);                             \
  const vec v##r = c.in.re(v##_t, vl), v##i = c.in.im(v##_t, vl); \
  fence()
#define POCKETFFT_RVV_ADD(o, a, b) \
  const vec o##r = R::add(a##r, b##r, vl), o##i = R::add(a##i, b##i, vl)
#define POCKETFFT_RVV_SUB(o, a, b) \
  const vec o##r = R::sub(a##r, b##r, vl), o##i = R::sub(a##i, b##i, vl)
#define POCKETFFT_RVV_SUB_I(o, a, b) \
  const vec o##r = R::add(a##r, b##i, vl), o##i = R::sub(a##i, b##r, vl) /* a - i*b */
#define POCKETFFT_RVV_ADD_I(o, a, b) \
  const vec o##r = R::sub(a##r, b##i, vl), o##i = R::add(a##i, b##r, vl) /* a + i*b */
#define POCKETFFT_RVV_WRITE_FIRST(v) \
  c.out.put(0, v##r, v##i, vl);      \
  fence()
#define POCKETFFT_RVV_WRITE(j, v) \
  c.put(j, v##r, v##i);           \
  fence()

struct radix2
  {
  static constexpr size_t ip = 2, lmul = 2;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_ADD(x, a, b);
    POCKETFFT_RVV_WRITE_FIRST(x);
    POCKETFFT_RVV_SUB(y, a, b);
    POCKETFFT_RVV_WRITE(1, y);
    }
  };
struct radix3
  {
  static constexpr size_t ip = 3, lmul = 2;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T s1 = T(0.8660254037844386467637231707529362L);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(d, 2);
    POCKETFFT_RVV_ADD(s, b, d);
    POCKETFFT_RVV_SUB(t, b, d);
    POCKETFFT_RVV_ADD(x, a, s);
    POCKETFFT_RVV_WRITE_FIRST(x);
    const vec ur = R::fms(ar, sr, T(0.5), vl), ui = R::fms(ai, si, T(0.5), vl);
    const vec vr = R::mul(tr, s1, vl), vi = R::mul(ti, s1, vl);
    POCKETFFT_RVV_SUB_I(y, u, v);
    POCKETFFT_RVV_WRITE(1, y);
    POCKETFFT_RVV_ADD_I(z, u, v);
    POCKETFFT_RVV_WRITE(2, z);
    }
  };
struct radix4
  {
  static constexpr size_t ip = 4, lmul = 2;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(e, 2);
    POCKETFFT_RVV_ADD(p, a, e);
    POCKETFFT_RVV_SUB(q, a, e);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(f, 3);
    POCKETFFT_RVV_ADD(s, b, f);
    POCKETFFT_RVV_SUB(t, b, f);
    POCKETFFT_RVV_ADD(w, p, s);
    POCKETFFT_RVV_WRITE_FIRST(w);
    POCKETFFT_RVV_SUB_I(x, q, t);
    POCKETFFT_RVV_WRITE(1, x);
    POCKETFFT_RVV_SUB(y, p, s);
    POCKETFFT_RVV_WRITE(2, y);
    POCKETFFT_RVV_ADD_I(z, q, t);
    POCKETFFT_RVV_WRITE(3, z);
    }
  };
// odd radices, h = (ip-1)/2: s_j = leg j + leg ip-j, d_j = leg j - leg ip-j,
//   out(u), out(ip-u) = (a + sum_j cos(2 pi u j/ip) s_j) -+ i * sum_j sin(2 pi u j/ip) d_j
struct radix5
  {
  static constexpr size_t ip = 5, lmul = 1;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.3090169943749474241022934171828191L),
                s1 = T(0.9510565162951535721164393333793821L),
                c2 = T(-0.8090169943749474241022934171828191L),
                s2 = T(0.5877852522924731291687059546390728L);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(e, 4);
    POCKETFFT_RVV_ADD(p, b, e);
    POCKETFFT_RVV_SUB(s, b, e);
    POCKETFFT_RVV_READ(f, 2);
    POCKETFFT_RVV_READ(g, 3);
    POCKETFFT_RVV_ADD(q, f, g);
    POCKETFFT_RVV_SUB(t, f, g);
      {
      POCKETFFT_RVV_ADD(x, a, p);
      POCKETFFT_RVV_ADD(y, x, q);
      POCKETFFT_RVV_WRITE_FIRST(y);
      }
#define POCKETFFT_RVV_PAIR(u1, u2, x1, x2, y1, y2)             \
  do                                                           \
    {                                                          \
    const vec ur = R::fma(R::fma(ar, pr, x1, vl), qr, x2, vl), \
              ui = R::fma(R::fma(ai, pi, x1, vl), qi, x2, vl); \
    const vec vr = R::fma(R::mul(sr, y1, vl), tr, y2, vl),     \
              vi = R::fma(R::mul(si, y1, vl), ti, y2, vl);     \
    POCKETFFT_RVV_SUB_I(y, u, v);                              \
    POCKETFFT_RVV_WRITE(u1, y);                                \
    POCKETFFT_RVV_ADD_I(z, u, v);                              \
    POCKETFFT_RVV_WRITE(u2, z);                                \
    } while (0)
    POCKETFFT_RVV_PAIR(1, 4, c1, c2, s1, s2);
    POCKETFFT_RVV_PAIR(2, 3, c2, c1, s2, -s1);
#undef POCKETFFT_RVV_PAIR
    }
  };
struct radix7
  {
  static constexpr size_t ip = 7, lmul = 1;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.6234898018587335305250048840042398L),
                s1 = T(0.7818314824680298087084445266740578L),
                c2 = T(-0.2225209339563144042889025644967948L),
                s2 = T(0.9749279121818236070181316829939312L),
                c3 = T(-0.9009688679024191262361023195074451L),
                s3 = T(0.433883739117558120475768332848359L);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(e, 6);
    POCKETFFT_RVV_ADD(p, b, e);
    POCKETFFT_RVV_SUB(s, b, e);
    POCKETFFT_RVV_READ(f, 2);
    POCKETFFT_RVV_READ(g, 5);
    POCKETFFT_RVV_ADD(q, f, g);
    POCKETFFT_RVV_SUB(t, f, g);
    POCKETFFT_RVV_READ(h, 3);
    POCKETFFT_RVV_READ(k, 4);
    POCKETFFT_RVV_ADD(m, h, k);
    POCKETFFT_RVV_SUB(w, h, k);
      {
      POCKETFFT_RVV_ADD(x, a, p);
      POCKETFFT_RVV_ADD(y, q, m);
      POCKETFFT_RVV_ADD(z, x, y);
      POCKETFFT_RVV_WRITE_FIRST(z);
      }
#define POCKETFFT_RVV_PAIR(u1, u2, x1, x2, x3, y1, y2, y3)                         \
  do                                                                               \
    {                                                                              \
    const vec ur = R::fma(R::fma(R::fma(ar, pr, x1, vl), qr, x2, vl), mr, x3, vl), \
              ui = R::fma(R::fma(R::fma(ai, pi, x1, vl), qi, x2, vl), mi, x3, vl); \
    const vec vr = R::fma(R::fma(R::mul(sr, y1, vl), tr, y2, vl), wr, y3, vl),     \
              vi = R::fma(R::fma(R::mul(si, y1, vl), ti, y2, vl), wi, y3, vl);     \
    POCKETFFT_RVV_SUB_I(y, u, v);                                                  \
    POCKETFFT_RVV_WRITE(u1, y);                                                    \
    POCKETFFT_RVV_ADD_I(z, u, v);                                                  \
    POCKETFFT_RVV_WRITE(u2, z);                                                    \
    } while (0)
    POCKETFFT_RVV_PAIR(1, 6, c1, c2, c3, s1, s2, s3);
    POCKETFFT_RVV_PAIR(2, 5, c2, c3, c1, s2, -s3, -s1);
    POCKETFFT_RVV_PAIR(3, 4, c3, c1, c2, s3, -s1, s2);
#undef POCKETFFT_RVV_PAIR
    }
  };
struct radix8
  {
  static constexpr size_t ip = 8, lmul = 1;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T h = T(0.707106781186547524400844362104849L);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(f, 5);
    POCKETFFT_RVV_ADD(p, b, f);
    POCKETFFT_RVV_SUB(q, b, f);
    POCKETFFT_RVV_READ(d, 3);
    POCKETFFT_RVV_READ(k, 7);
    POCKETFFT_RVV_ADD(s, d, k);
    POCKETFFT_RVV_SUB(t, d, k);
    POCKETFFT_RVV_ADD(b1, p, s);
    POCKETFFT_RVV_SUB(b3, p, s);  // b3 still to be multiplied by -i
    POCKETFFT_RVV_SUB_I(u, q, t);
    POCKETFFT_RVV_ADD_I(v, q, t);
    // b5 = u*(1-i)*h ; b7 = v*(1-i)*h, the latter still to be multiplied by -i
    const vec b5r = R::mul(R::add(ur, ui, vl), h, vl), b5i = R::mul(R::sub(ui, ur, vl), h, vl);
    const vec b7r = R::mul(R::add(vr, vi, vl), h, vl), b7i = R::mul(R::sub(vi, vr, vl), h, vl);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(e, 4);
    POCKETFFT_RVV_ADD(l, a, e);
    POCKETFFT_RVV_SUB(m, a, e);
    POCKETFFT_RVV_READ(g, 2);
    POCKETFFT_RVV_READ(j, 6);
    POCKETFFT_RVV_ADD(n, g, j);
    POCKETFFT_RVV_SUB(w, g, j);
    POCKETFFT_RVV_ADD(a0, l, n);
    POCKETFFT_RVV_SUB(a2, l, n);
    POCKETFFT_RVV_SUB_I(a4, m, w);
    POCKETFFT_RVV_ADD_I(a6, m, w);
      {
      POCKETFFT_RVV_ADD(y, a0, b1);
      POCKETFFT_RVV_WRITE_FIRST(y);
      }
      {
      POCKETFFT_RVV_ADD(y, a4, b5);
      POCKETFFT_RVV_WRITE(1, y);
      }
      {
      POCKETFFT_RVV_SUB_I(y, a2, b3);
      POCKETFFT_RVV_WRITE(2, y);
      }
      {
      POCKETFFT_RVV_SUB_I(y, a6, b7);
      POCKETFFT_RVV_WRITE(3, y);
      }
      {
      POCKETFFT_RVV_SUB(y, a0, b1);
      POCKETFFT_RVV_WRITE(4, y);
      }
      {
      POCKETFFT_RVV_SUB(y, a4, b5);
      POCKETFFT_RVV_WRITE(5, y);
      }
      {
      POCKETFFT_RVV_ADD_I(y, a2, b3);
      POCKETFFT_RVV_WRITE(6, y);
      }
      {
      POCKETFFT_RVV_ADD_I(y, a6, b7);
      POCKETFFT_RVV_WRITE(7, y);
      }
    }
  };
struct radix11
  {
  static constexpr size_t ip = 11, lmul = 1;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.8412535328311811688618116489193677L),
                s1 = T(0.5406408174555975821076359543186917L),
                c2 = T(0.4154150130018864255292741492296232L),
                s2 = T(0.9096319953545183714117153830790285L),
                c3 = T(-0.1423148382732851404437926686163697L),
                s3 = T(0.9898214418809327323760920377767188L),
                c4 = T(-0.6548607339452850640569250724662936L),
                s4 = T(0.7557495743542582837740358439723444L),
                c5 = T(-0.9594929736144973898903680570663277L),
                s5 = T(0.2817325568414296977114179153466169L);
    POCKETFFT_RVV_READ(a, 0);
    POCKETFFT_RVV_READ(b, 1);
    POCKETFFT_RVV_READ(b_, 10);
    POCKETFFT_RVV_ADD(p1, b, b_);
    POCKETFFT_RVV_SUB(d1, b, b_);
    POCKETFFT_RVV_READ(e, 2);
    POCKETFFT_RVV_READ(e_, 9);
    POCKETFFT_RVV_ADD(p2, e, e_);
    POCKETFFT_RVV_SUB(d2, e, e_);
    POCKETFFT_RVV_READ(f, 3);
    POCKETFFT_RVV_READ(f_, 8);
    POCKETFFT_RVV_ADD(p3, f, f_);
    POCKETFFT_RVV_SUB(d3, f, f_);
    POCKETFFT_RVV_READ(g, 4);
    POCKETFFT_RVV_READ(g_, 7);
    POCKETFFT_RVV_ADD(p4, g, g_);
    POCKETFFT_RVV_SUB(d4, g, g_);
    POCKETFFT_RVV_READ(k, 5);
    POCKETFFT_RVV_READ(k_, 6);
    POCKETFFT_RVV_ADD(p5, k, k_);
    POCKETFFT_RVV_SUB(d5, k, k_);
      {
      POCKETFFT_RVV_ADD(x, p1, p2);
      POCKETFFT_RVV_ADD(y, x, p3);
      POCKETFFT_RVV_ADD(z, y, p4);
      POCKETFFT_RVV_ADD(w, z, p5);
      POCKETFFT_RVV_ADD(v, a, w);
      POCKETFFT_RVV_WRITE_FIRST(v);
      }  // the order of real_radix_any
#define POCKETFFT_RVV_PAIR(u1, u2, x1, x2, x3, x4, x5, y1, y2, y3, y4, y5)                         \
  do                                                                                               \
    {                                                                                              \
    const vec ur = R::fma(                                                                         \
        R::fma(R::fma(R::fma(R::fma(ar, p1r, x1, vl), p2r, x2, vl), p3r, x3, vl), p4r, x4, vl),    \
        p5r, x5, vl);                                                                              \
    const vec ui = R::fma(                                                                         \
        R::fma(R::fma(R::fma(R::fma(ai, p1i, x1, vl), p2i, x2, vl), p3i, x3, vl), p4i, x4, vl),    \
        p5i, x5, vl);                                                                              \
    const vec vr =                                                                                 \
        R::fma(R::fma(R::fma(R::fma(R::mul(d1r, y1, vl), d2r, y2, vl), d3r, y3, vl), d4r, y4, vl), \
            d5r, y5, vl);                                                                          \
    const vec vi =                                                                                 \
        R::fma(R::fma(R::fma(R::fma(R::mul(d1i, y1, vl), d2i, y2, vl), d3i, y3, vl), d4i, y4, vl), \
            d5i, y5, vl);                                                                          \
    POCKETFFT_RVV_SUB_I(y, u, v);                                                                  \
    POCKETFFT_RVV_WRITE(u1, y);                                                                    \
    POCKETFFT_RVV_ADD_I(z, u, v);                                                                  \
    POCKETFFT_RVV_WRITE(u2, z);                                                                    \
    } while (0)
    POCKETFFT_RVV_PAIR(1, 10, c1, c2, c3, c4, c5, s1, s2, s3, s4, s5);
    POCKETFFT_RVV_PAIR(2, 9, c2, c4, c5, c3, c1, s2, s4, -s5, -s3, -s1);
    POCKETFFT_RVV_PAIR(3, 8, c3, c5, c2, c1, c4, s3, -s5, -s2, s1, s4);
    POCKETFFT_RVV_PAIR(4, 7, c4, c3, c1, c5, c2, s4, -s3, s1, s5, -s2);
    POCKETFFT_RVV_PAIR(5, 6, c5, c1, c4, c2, c3, s5, -s1, s4, -s2, s3);
#undef POCKETFFT_RVV_PAIR
    }
  };
// any odd radix: the sums and differences go to tmp (4 vectors per pair of legs), then two output
// pairs per sweep over them
template<typename T>
struct radix_any
  {
  static constexpr size_t lmul = 1;
  size_t ip;
  const T *cs;  // cs[2j], cs[2j+1] = cos, sin of 2 pi j/ip
  T *tmp;       // room for 2*(ip-1) vectors
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using vec = typename R::vec;
    const size_t vl = c.vl, h = (ip - 1) / 2;
    POCKETFFT_RVV_READ(a, 0);
    vec xr = ar, xi = ai;
    T *t = tmp;
    for (size_t j = 1; j <= h;)  // the sum of all legs in parts of 16: one running sum of similar
                                 // numbers collects errors of one sign
      {
      vec yr = R::set(T(0), vl), yi = yr;
      for (const size_t e_ = min_size(j + 15, h); j <= e_; ++j, t += 4 * vl)
        {
        POCKETFFT_RVV_READ(b, ptrdiff_t(j));
        POCKETFFT_RVV_READ(e, ptrdiff_t(ip - j));
        POCKETFFT_RVV_ADD(p, b, e);
        POCKETFFT_RVV_SUB(d, b, e);
        R::store(t, pr, vl);
        R::store(t + vl, pi, vl);
        R::store(t + 2 * vl, dr, vl);
        R::store(t + 3 * vl, di, vl);
        yr = R::add(yr, pr, vl);
        yi = R::add(yi, pi, vl);
        }
      xr = R::add(xr, yr, vl);
      xi = R::add(xi, yi, vl);
      }
    POCKETFFT_RVV_WRITE_FIRST(x);
    for (size_t u = 1; u <= h; u += 2)
      {
      const size_t w = (u < h) ? u + 1 : u;  // the last pair is computed twice when h is odd
      size_t ju = u, jw = w;
      t = tmp;
      vec p0r = ar, p0i = ai, q0r = ar, q0i = ai;
      vec sr = R::load(t, vl), si = R::load(t + vl, vl), dr = R::load(t + 2 * vl, vl),
          di = R::load(t + 3 * vl, vl);
      p0r = R::fma(p0r, sr, cs[2 * ju], vl);
      p0i = R::fma(p0i, si, cs[2 * ju], vl);
      q0r = R::fma(q0r, sr, cs[2 * jw], vl);
      q0i = R::fma(q0i, si, cs[2 * jw], vl);
      vec p1r = R::mul(dr, cs[2 * ju + 1], vl), p1i = R::mul(di, cs[2 * ju + 1], vl);
      vec q1r = R::mul(dr, cs[2 * jw + 1], vl), q1i = R::mul(di, cs[2 * jw + 1], vl);
      for (size_t j = 2; j <= h; ++j)
        {
        t += 4 * vl;
        ju += u;
        if (ju >= ip) ju -= ip;
        jw += w;
        if (jw >= ip) jw -= ip;
        sr = R::load(t, vl);
        si = R::load(t + vl, vl);
        dr = R::load(t + 2 * vl, vl);
        di = R::load(t + 3 * vl, vl);
        p0r = R::fma(p0r, sr, cs[2 * ju], vl);
        p0i = R::fma(p0i, si, cs[2 * ju], vl);
        q0r = R::fma(q0r, sr, cs[2 * jw], vl);
        q0i = R::fma(q0i, si, cs[2 * jw], vl);
        p1r = R::fma(p1r, dr, cs[2 * ju + 1], vl);
        p1i = R::fma(p1i, di, cs[2 * ju + 1], vl);
        q1r = R::fma(q1r, dr, cs[2 * jw + 1], vl);
        q1i = R::fma(q1i, di, cs[2 * jw + 1], vl);
        }
        {
        POCKETFFT_RVV_SUB_I(y, p0, p1);
        POCKETFFT_RVV_WRITE(ptrdiff_t(u), y);
        POCKETFFT_RVV_ADD_I(z, p0, p1);
        POCKETFFT_RVV_WRITE(ptrdiff_t(ip - u), z);
        }
      if (w != u)
        {
        POCKETFFT_RVV_SUB_I(y, q0, q1);
        POCKETFFT_RVV_WRITE(ptrdiff_t(w), y);
        POCKETFFT_RVV_ADD_I(z, q0, q1);
        POCKETFFT_RVV_WRITE(ptrdiff_t(ip - w), z);
        }
      }
    }
  };

#undef POCKETFFT_RVV_READ
#undef POCKETFFT_RVV_ADD
#undef POCKETFFT_RVV_SUB
#undef POCKETFFT_RVV_SUB_I
#undef POCKETFFT_RVV_ADD_I
#undef POCKETFFT_RVV_WRITE_FIRST
#undef POCKETFFT_RVV_WRITE
// ---- end pocketfft_rvv/butterflies.h ----
// ---- begin pocketfft_rvv/memory.h ----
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
// ---- end pocketfft_rvv/memory.h ----
// ---- begin pocketfft_rvv/roots.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: roots of unity and tables of them.

// ---- roots of unity ----

// w[2t], w[2t+1] = cos, sin of 2 pi t/n. One octant (or the smallest range the parity of n allows)
// is evaluated, with fdlibm's kernels on [0, pi/4] and an argument in double-double; the rest
// follows by symmetry.
POCKETFFT_RVV_INLINE void store_pair(double *p, vfloat64m2_t a, vfloat64m2_t b, size_t vl)
  {
  __riscv_vsseg2e64_v_f64m2x2(p, __riscv_vcreate_v_f64m2x2(a, b), vl);
  }
POCKETFFT_RVV_INLINE void store_pair(float *p, vfloat64m2_t a, vfloat64m2_t b, size_t vl)
  {
  __riscv_vsseg2e32_v_f32m1x2(p,
      __riscv_vcreate_v_f32m1x2(
          __riscv_vfncvt_f_f_w_f32m1(a, vl), __riscv_vfncvt_f_f_w_f32m1(b, vl)),
      vl);
  }
// p*z + c, a step of Horner's scheme
POCKETFFT_RVV_INLINE vfloat64m2_t horner_step(vfloat64m2_t p, vfloat64m2_t z, double c, size_t vl)
  {
  return __riscv_vfadd_vf_f64m2(__riscv_vfmul_vv_f64m2(p, z, vl), c, vl);
  }
// w[t] = (sc*cos x, ss*sin x), or (ss*sin x, sc*cos x) if swap, with x = (r0+t*step) * (kh+kl) in
// [0, pi/4]
template<typename T0>
POCKETFFT_RVV_TARGET inline void sincos_run(T0 *w, size_t cnt, double r0, double step, double kh,
    double kl, double sc, double ss, bool swap)
  {
  for (size_t t = 0; t < cnt;)
    {
    const size_t vl = setvl_e64m2(cnt - t);
    vfloat64m2_t r = __riscv_vfcvt_f_xu_v_f64m2(__riscv_vid_v_u64m2(vl), vl);
    r = __riscv_vfadd_vf_f64m2(
        __riscv_vfmul_vf_f64m2(r, step, vl), r0 + double(t) * step, vl);  // exact integers
    vfloat64m2_t x = __riscv_vfmul_vf_f64m2(r, kh, vl);
    vfloat64m2_t y = __riscv_vfmacc_vf_f64m2(
        __riscv_vfmsac_vf_f64m2(x, kh, r, vl), kl, r, vl);  // x+y = r*(kh+kl)
    vfloat64m2_t z = __riscv_vfmul_vv_f64m2(x, x, vl), zl = __riscv_vfmsac_vv_f64m2(z, x, x, vl),
                 hz = __riscv_vfmul_vf_f64m2(z, 0.5, vl);
    vfloat64m2_t p = __riscv_vfadd_vf_f64m2(
        __riscv_vfmul_vf_f64m2(z, 1.58969099521155010221e-10, vl), -2.50507602534068634195e-08, vl);
    p = horner_step(p, z, 2.75573137070700676789e-06, vl);
    p = horner_step(p, z, -1.98412698298579493134e-04, vl);
    p = horner_step(p, z, 8.33333333332248946124e-03, vl);
    p = horner_step(p, z, -1.66666666666666324348e-01, vl);
    vfloat64m2_t s = __riscv_vfmacc_vv_f64m2(
        __riscv_vfnmsac_vv_f64m2(y, hz, y, vl), __riscv_vfmul_vv_f64m2(z, x, vl), p, vl);
    s = __riscv_vfadd_vv_f64m2(x, s, vl);
    p = __riscv_vfadd_vf_f64m2(
        __riscv_vfmul_vf_f64m2(z, -1.13596475577881948265e-11, vl), 2.08757232129817482790e-09, vl);
    p = horner_step(p, z, -2.75573143513906633035e-07, vl);
    p = horner_step(p, z, 2.48015872894767294178e-05, vl);
    p = horner_step(p, z, -1.38888888888741095749e-03, vl);
    p = horner_step(p, z, 4.16666666666666019037e-02, vl);
    vfloat64m2_t c = __riscv_vfrsub_vf_f64m2(hz, 1., vl);
    vfloat64m2_t e = __riscv_vfsub_vv_f64m2(__riscv_vfrsub_vf_f64m2(c, 1., vl), hz, vl);
    e = __riscv_vfmacc_vv_f64m2(e, __riscv_vfmul_vv_f64m2(z, z, vl), p, vl);
    e = __riscv_vfnmsac_vf_f64m2(__riscv_vfnmsac_vv_f64m2(e, x, y, vl), 0.5, zl, vl);
    c = __riscv_vfadd_vv_f64m2(c, e, vl);
    c = __riscv_vfmul_vf_f64m2(c, sc, vl);
    s = __riscv_vfmul_vf_f64m2(s, ss, vl);
    if (swap)
      store_pair(w + 2 * t, s, c, vl);
    else
      store_pair(w + 2 * t, c, s, vl);
    t += vl;
    }
  }
// w[t] = (sr*w[c-t].r, si*w[c-t].i) for first <= t <= last, components of the source exchanged if
// swap
template<typename T0>
POCKETFFT_RVV_TARGET inline void mirror_roots(
    T0 *w, size_t first, size_t last, size_t c, T0 sr, T0 si, bool swap)
  {
  using R = vector_ops<T0, 1>;
  const T0 *a = w + 2 * (c - first) + (swap ? 1 : 0), *b = w + 2 * (c - first) + (swap ? 0 : 1);
  const ptrdiff_t bs = -ptrdiff_t(2 * sizeof(T0));
  for (size_t t = 0, vl, cnt = last + 1 - first; t < cnt; t += vl)
    {
    vl = R::setvl(cnt - t);
    R::store_interleaved(w + 2 * (first + t), R::mul(R::load_strided(a - 2 * t, bs, vl), sr, vl),
        R::mul(R::load_strided(b - 2 * t, bs, vl), si, vl), vl);
    }
  }
// entries 0..last of the table for n: w[2t], w[2t+1] = cos, sin of 2 pi m*t/n, m*last <= n
template<typename T0>
void roots_of_unity(T0 *w, size_t n, size_t last, size_t m = 1)
  {
  const double pio4_h = 7.85398163397448278999e-01, pio4_l = 3.06161699786838301793e-17,
               dn = double(n);
  const double kh = pio4_h / dn,
               kl = (std::fma(-kh, dn, pio4_h) + pio4_l) /
      dn;  // pi/(4n): entry t is at r*(kh+kl), r = 8mt
  // evaluated: 0..e; symmetry gives the rest
  size_t e = (m > 1) ? last : std::min(last, (n & 7) == 0 ? n / 8 : (n & 1) == 0 ? n / 4 : n / 2);
  for (size_t o = 0, t = 0; t <= e; ++o)  // octant o: o*n <= 8mt <= (o+1)*n
    {
    const size_t cnt = std::min(((o + 1) * n) / (8 * m), e) + 1 - t;
    if (cnt == 0) continue;
    const bool odd = o & 1;  // angle = o*pi/4 + x or (o+1)*pi/4 - x
    const double r0 = odd ? double((o + 1) * n - 8 * m * t) : double(8 * m * t - o * n),
                 step = 8 * double(m);
    const size_t q = o & 7;
    sincos_run(w + 2 * t, cnt, r0, odd ? -step : step, kh, kl, (q >= 3) && (q <= 6) ? -1. : 1.,
        (q == 2) || (q == 4) || (q == 5) || (q == 7) ? -1. : 1., ((q + 1) & 2) != 0);
    t += cnt;
    }
  if (m > 1) return;
  if ((n & 7) == 0 && e < last)
    {
    const size_t to = std::min(last, n / 4);
    mirror_roots(w, e + 1, to, n / 4, T0(1), T0(1), true);
    e = to;
    }
  if ((n & 1) == 0 && e < last)
    {
    const size_t to = std::min(last, n / 2);
    mirror_roots(w, e + 1, to, n / 2, T0(-1), T0(1), false);
    e = to;
    }
  if (e < last) mirror_roots(w, e + 1, last, n, T0(1), T0(-1), false);
  }

// ---- twiddle tables ----

// Tables of roots of unity with a regular structure are products of two short tables, calculated in
// double precision: with C lanes in a chunk, exp(2 pi i j*(C*q+r)/n) = exp(2 pi i j*r/n) * exp(2 pi
// i j*C*q/n). A plan is often made for one transform only.
POCKETFFT_RVV_INLINE void store_rounded(double *p, vfloat64m2_t a, size_t vl)
  {
  __riscv_vse64_v_f64m2(p, a, vl);
  }
POCKETFFT_RVV_INLINE void store_rounded(float *p, vfloat64m2_t a, size_t vl)
  {
  __riscv_vse32_v_f32m1(p, __riscv_vfncvt_f_f_w_f32m1(a, vl), vl);
  }
// c[l], s[l] = (a[l], b[l]) * (x, y) as complex numbers
template<typename T0>
POCKETFFT_RVV_TARGET void rotate(
    T0 *c, T0 *s, const double *a, const double *b, double x, double y, size_t cnt)
  {
  for (size_t l = 0, vl; l < cnt; l += vl)
    {
    vl = setvl_e64m2(cnt - l);
    const vfloat64m2_t p = __riscv_vle64_v_f64m2(a + l, vl), q = __riscv_vle64_v_f64m2(b + l, vl);
    store_rounded(c + l, __riscv_vfnmsac_vf_f64m2(__riscv_vfmul_vf_f64m2(p, x, vl), y, q, vl), vl);
    store_rounded(s + l, __riscv_vfmacc_vf_f64m2(__riscv_vfmul_vf_f64m2(q, x, vl), y, p, vl), vl);
    }
  }
// roots_of_unity(w, n, last, m) for any m: common factors 2 of m and n are cancelled
template<typename T0>
void reduced_roots_of_unity(T0 *w, size_t n, size_t last, size_t m)
  {
  while (((m | n) & 1) == 0)
    {
    m /= 2;
    n /= 2;
    }
  roots_of_unity(w, n, last, m);
  }
// cos and sin of 2 pi m*j*i/n for the legs first <= j < end and 0 <= i < cnt, m*j*i < n: chunk q of
// leg j at w + q*step + (j-first)*leg, its sines sd further on
template<typename T0>
void root_table(T0 *w, size_t step, size_t leg, size_t sd, size_t n, size_t first, size_t end,
    size_t cnt, size_t m = 1)
  {
  const size_t C = size_t(twiddle_chunk<T0>()), R = std::min(C, cnt), Q = (cnt - 1) / C,
               legs = end - first;
  const size_t na = 2 * ((end - 1) * (R - 1) + 1), nb = 2 * ((end - 1) * Q + 1);
  if (Q == 0)  // one chunk: straight from the table
    {
    scratch_memory<T0> mem;
    T0 *const a = mem.get(na);
    reduced_roots_of_unity(a, n, (end - 1) * (R - 1), m);
    for (size_t j = first; j < end; ++j, w += leg)
      gather_split(w, w + sd, a, ptrdiff_t(2 * j * sizeof(T0)), R);
    return;
    }
  scratch_memory<double> mem;
  double *const a = mem.get(na + nb + 2 * legs * C), *const b = a + na, *const r = b + nb;
  reduced_roots_of_unity(a, n, (end - 1) * (R - 1), m);
  reduced_roots_of_unity(b, n, (end - 1) * Q, C * m);
  for (size_t j = 0; j < legs; ++j)
    gather_split(
        r + 2 * j * C, r + 2 * j * C + C, a, ptrdiff_t(2 * (first + j) * sizeof(double)), R);
  for (size_t q = 0; q <= Q; ++q, w += step)
    for (size_t j = 0; j < legs; ++j)
      {
      const double *e = b + 2 * q * (first + j);
      rotate(w + j * leg, w + j * leg + sd, r + 2 * j * C, r + 2 * j * C + C, e[0], e[1],
          std::min(C, cnt - q * C));
      }
  }
// the table of a pass
template<typename T0>
void pass_twiddles(T0 *w, size_t n, size_t first, size_t end, size_t ido)
  {
  const size_t C = size_t(twiddle_chunk<T0>());
  root_table(w, 2 * (end - first) * C, 2 * C, C, n, first, end, ido);
  }
// ---- end pocketfft_rvv/roots.h ----
// ---- begin pocketfft_rvv/passes.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes over one line, and over several lines in lock step.

// ---- passes ----

using yes = std::true_type;
using no = std::false_type;

// the twiddles of a pass; legs: how many there are per lane
template<typename T0>
struct twiddle_table
  {
  const T0 *w;
  size_t legs;
  static size_t size(size_t legs, size_t ido)
    {
    const size_t C = size_t(twiddle_chunk<T0>());
    return 2 * legs * ((ido + C - 1) & ~(C - 1));
    }
  POCKETFFT_RVV_INLINE const T0 *chunk(size_t i) const
    {
    return w + 2 * legs * i;
    }  // i: first lane of a chunk
  POCKETFFT_RVV_INLINE twiddle_shared<T0> at(size_t i) const
    {
    const size_t k = i & size_t(twiddle_chunk<T0>() - 1);
    return {chunk(i - k) + k};
    }
  };
template<typename BF, typename T>
struct load_twiddles  // fixed radix: load them into registers
  {
  using type = twiddle_shared_loaded<T, BF::ip - 1>;
  static POCKETFFT_RVV_INLINE type get(twiddle_shared<T> t)
    {
    type r;
    for (size_t j = 0; j + 1 < BF::ip; ++j)
      {
      r.x[j] = t.cos(ptrdiff_t(j) + 1);
      r.y[j] = t.sin(ptrdiff_t(j) + 1);
      }
    return r;
    }
  };
template<typename T>
struct load_twiddles<radix_any<T>, T>
  {
  using type = twiddle_shared<T>;
  static POCKETFFT_RVV_INLINE type get(twiddle_shared<T> t) { return t; }
  };

// call fn_(butterfly, arguments...) for the radix ip_; gen_: the radix_any object for radices
// without a butterfly of their own
#define POCKETFFT_RVV_FOR_RADIX(ip_, gen_, fn_, ...) \
  do                                                 \
    switch (ip_)                                     \
      {                                              \
    case 2: fn_(radix2(), __VA_ARGS__); break;       \
    case 3: fn_(radix3(), __VA_ARGS__); break;       \
    case 4: fn_(radix4(), __VA_ARGS__); break;       \
    case 5: fn_(radix5(), __VA_ARGS__); break;       \
    case 7: fn_(radix7(), __VA_ARGS__); break;       \
    case 8: fn_(radix8(), __VA_ARGS__); break;       \
    case 11: fn_(radix11(), __VA_ARGS__); break;     \
    default: fn_(gen_, __VA_ARGS__);                 \
      }                                              \
    while (0)

// ---- passes of a single line: Stockham's order. Input leg j at k + l1*(i + ido*j), output leg j
// at k + l1*(j + ip*i), 0 <= k < l1, ----

// 0 <= i < ido; the twiddles depend on i and j only. From the second pass on the lanes run along k:
// consecutive elements with one and the same twiddle. Segment loads and stores occur in the first
// and last pass only and stay at LMUL 1: larger groups cost more than their share on several cores.
// The price of a register group does not depend on the number of its active lanes, so loops of a
// single vector use one register. cnt: the most lanes that they need at once
template<typename T0>
POCKETFFT_RVV_INLINE bool one_register(size_t cnt)
  {
  return cnt <= vector_ops<T0, 1>::vlmax();
  }
// lanes along the twiddles: at most a chunk of them at once
template<typename T0>
POCKETFFT_RVV_INLINE bool one_register_tw(size_t cnt)
  {
  return one_register<T0>(min_size(cnt, size_t(twiddle_chunk<T0>())));
  }
// first pass (l1 = 1): lanes along i; from interleaved numbers or separate arrays
template<typename R, bool swap>
POCKETFFT_RVV_INLINE in_interleaved<R, swap> lanes_from(const in_interleaved<R, swap> &a, size_t i)
  {
  return {a.p + 2 * i, a.leg};
  }
template<typename R>
POCKETFFT_RVV_INLINE in_split<R> lanes_from(const in_split<R> &a, size_t i)
  {
  return {a.r + i, a.i + i, a.leg};
  }
template<typename T0, typename BF, typename In>
POCKETFFT_RVV_TARGET void pass_first(
    const BF bf, size_t ido, const In in, T0 *qr, T0 *qi, const twiddle_table<T0> tw)
  {
  using R = vector_ops<T0, 1>;
  const size_t C = size_t(twiddle_chunk<T0>());
  const ptrdiff_t bo = ptrdiff_t(bf.ip * sizeof(T0));
  for (size_t i = 0; i < ido; i += C)
    {
    const T0 *w = tw.chunk(i);
    for (size_t l = i, vl, end = min_size(i + C, ido); l < end; l += vl, w += vl)
      {
      vl = R::setvl(end - l);
      const butterfly_io<R, In, out_split_strided<R>, twiddle_per_lane<T0>> c{
          vl, lanes_from(in, l), {qr + bf.ip * l, qi + bf.ip * l, 1, bo}, {w}};
      bf.run(c);
      }
    }
  }
template<typename R, typename T0, typename BF, typename Tw>
POCKETFFT_RVV_INLINE void pass_middle_row(
    const BF bf, size_t ido, size_t l1, const T0 *pr, const T0 *pi, T0 *qr, T0 *qi, const Tw &tw)
  {
  for (size_t k = 0, vl; k < l1; k += vl)
    {
    vl = R::setvl(l1 - k);
    const butterfly_io<R, in_split<R>, out_split<R>, Tw> c{
        vl, {pr + k, pi + k, ptrdiff_t(l1 * ido)}, {qr + k, qi + k, ptrdiff_t(l1)}, tw};
    bf.run(c);
    }
  }
template<typename R, typename T0, typename BF>
POCKETFFT_RVV_INLINE void pass_middle_with(const BF bf, size_t ido, size_t l1, const T0 *pr,
    const T0 *pi, T0 *qr, T0 *qi, const twiddle_table<T0> &tw)
  {
  pass_middle_row<R>(bf, ido, l1, pr, pi, qr, qi, twiddle_none());
  for (size_t i = 1; i < ido; ++i)
    pass_middle_row<R>(bf, ido, l1, pr + l1 * i, pi + l1 * i, qr + l1 * bf.ip * i,
        qi + l1 * bf.ip * i, load_twiddles<BF, T0>::get(tw.at(i)));
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void pass_middle(const BF bf, size_t ido, size_t l1, const T0 *pr,
    const T0 *pi, T0 *qr, T0 *qi, const twiddle_table<T0> tw)
  {
  if ((BF::lmul == 1) || one_register<T0>(l1))
    pass_middle_with<vector_ops<T0, 1>>(bf, ido, l1, pr, pi, qr, qi, tw);
  else
    pass_middle_with<vector_ops<T0, BF::lmul>>(bf, ido, l1, pr, pi, qr, qi, tw);
  }
// inner pass with a k loop much shorter than the vectors: lanes along i, strided
template<typename R, typename T0, typename BF>
POCKETFFT_RVV_INLINE void pass_middle_strided_with(const BF bf, size_t ido, size_t l1, const T0 *pr,
    const T0 *pi, T0 *qr, T0 *qi, const twiddle_table<T0> &tw)
  {
  const size_t C = size_t(twiddle_chunk<T0>());
  const ptrdiff_t bi = ptrdiff_t(l1 * sizeof(T0)), bo = bi * ptrdiff_t(bf.ip);
  for (size_t k = 0; k < l1; ++k, ++pr, ++pi, ++qr, ++qi)
    for (size_t i = 0; i < ido; i += C)
      {
      const T0 *w = tw.chunk(i);
      for (size_t l = i, vl, end = min_size(i + C, ido); l < end; l += vl, w += vl)
        {
        vl = R::setvl(end - l);
        const size_t p = l1 * l, q = p * bf.ip;
        const butterfly_io<R, in_split_strided<R>, out_split_strided<R>, twiddle_per_lane<T0>> c{vl,
            {pr + p, pi + p, ptrdiff_t(l1 * ido), bi}, {qr + q, qi + q, ptrdiff_t(l1), bo}, {w}};
        bf.run(c);
        }
      }
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void pass_middle_strided(const BF bf, size_t ido, size_t l1, const T0 *pr,
    const T0 *pi, T0 *qr, T0 *qi, const twiddle_table<T0> tw)
  {
  if ((BF::lmul == 1) || one_register_tw<T0>(ido))
    pass_middle_strided_with<vector_ops<T0, 1>>(bf, ido, l1, pr, pi, qr, qi, tw);
  else
    pass_middle_strided_with<vector_ops<T0, BF::lmul>>(bf, ido, l1, pr, pi, qr, qi, tw);
  }
// last pass (ido = 1): separate arrays -> interleaved numbers
template<typename T0, typename BF, typename Swap, typename Scale>
POCKETFFT_RVV_TARGET void pass_last(
    const BF bf, Swap, Scale, size_t l1, const T0 *pr, const T0 *pi, T0 *out, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < l1; k += vl)
    {
    vl = R::setvl(l1 - k);
    const butterfly_io<R, in_split<R>, out_interleaved<R, Swap::value, Scale::value>, twiddle_none>
        c{vl, {pr + k, pi + k, ptrdiff_t(l1)}, {out + 2 * k, ptrdiff_t(2 * l1), fct}, {}};
    bf.run(c);
    }
  }

// ---- passes of several lines in lock step ----

// A row holds one element of every line. In scratch memory a row consists of a vector of re parts,
// a vector of im parts, the next vector of re parts, ...; outside it is a run of interleaved
// complex numbers or two runs of real ones. The passes work in place (decimation in frequency,
// depth first); the last one writes the digit-reversed result directly to where it belongs.
template<typename T0>
struct rows_packed
  {
  T0 *s;
  ptrdiff_t leg, row, blk;  // from one leg, butterfly, block of a pass to the next
  size_t swap;  // all bits set: exchange re and im. No bool, for which compilers make two copies of
                // the loops
  rows_packed(T0 *s_, ptrdiff_t leg_, ptrdiff_t row_, ptrdiff_t blk_, bool sw)
      : s(s_), leg(leg_), row(row_), blk(blk_), swap(size_t(0) - size_t(sw))
    {
    }
  template<typename R>
  POCKETFFT_RVV_INLINE in_split<R> in(ptrdiff_t o, size_t l, size_t vl) const
    {
    const T0 *a = s + o + 2 * l;
    return {a + (vl & swap), a + (vl & ~swap), leg};
    }
  template<typename R>
  POCKETFFT_RVV_INLINE out_split<R> out(ptrdiff_t o, size_t l, size_t vl) const
    {
    T0 *a = s + o + 2 * l;
    return {a + (vl & swap), a + (vl & ~swap), leg};
    }
  };
template<typename T0>
struct rows_split
  {
  T0 *r, *i;
  ptrdiff_t leg, row, blk;
  template<typename R>
  POCKETFFT_RVV_INLINE in_split<R> in(ptrdiff_t o, size_t l, size_t) const
    {
    return {r + o + l, i + o + l, leg};
    }
  template<typename R>
  POCKETFFT_RVV_INLINE out_split<R> out(ptrdiff_t o, size_t l, size_t) const
    {
    return {r + o + l, i + o + l, leg};
    }
  };
template<typename T0>
struct rows_interleaved
  {
  const T0 *p;
  ptrdiff_t leg, row, blk;
  template<typename R>
  POCKETFFT_RVV_INLINE in_interleaved<R, false> in(ptrdiff_t o, size_t l, size_t) const
    {
    return {p + o + 2 * l, leg};
    }
  };
// Output 0 of a butterfly goes to p, output j > 0 to q + j*leg: the backward transform is the
// forward one with element k in row n-k, but element 0 stays where it is.
template<typename R, bool scale>
struct out_first_apart
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *p, *q;
  ptrdiff_t leg;
  T fct;
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    if (scale)
      {
      a = R::mul(a, fct, vl);
      b = R::mul(b, fct, vl);
      }
    R::store_interleaved(j == 0 ? p : q + j * leg, a, b, vl);
    }
  };
template<typename T0, bool scale>
struct rows_out
  {
  T0 *p, *q;
  ptrdiff_t leg, row, blk;
  T0 fct;
  template<typename R>
  POCKETFFT_RVV_INLINE out_first_apart<R, scale> out(ptrdiff_t o, size_t l, size_t) const
    {
    return {p + o + 2 * l, q + o + 2 * l, leg, fct};
    }
  };
template<typename R, typename BF, typename P, typename Q, typename Tw>
POCKETFFT_RVV_INLINE void rows_butterfly(
    const BF bf, const P &p, ptrdiff_t po, const Q &q, ptrdiff_t qo, size_t lanes, const Tw &tw)
  {
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const auto in = p.template in<R>(po, l, vl);
    const auto out = q.template out<R>(qo, l, vl);
    const butterfly_io<R, typename std::decay<decltype(in)>::type,
        typename std::decay<decltype(out)>::type, Tw>
        c{vl, in, out, tw};
    bf.run(c);
    }
  }
template<typename T0, typename BF, typename P, typename Q>
POCKETFFT_RVV_TARGET void rows_pass(const BF bf, size_t blocks, size_t ido, const P src,
    const Q dst, size_t lanes, const twiddle_table<T0> tw)
  {
  using R = vector_ops<T0, 1>;
  const P p = src;
  const Q q =
      dst;  // the arguments are in memory; without a copy clang reads them again after every store
  for (size_t b = 0; b < blocks; ++b)
    {
    const ptrdiff_t po = ptrdiff_t(b) * p.blk, qo = ptrdiff_t(b) * q.blk;
    rows_butterfly<R>(bf, p, po, q, qo, lanes, twiddle_none());
    for (size_t i = 1; i < ido; ++i)
      rows_butterfly<R>(bf, p, po + ptrdiff_t(i) * p.row, q, qo + ptrdiff_t(i) * q.row, lanes,
          load_twiddles<BF, T0>::get(tw.at(i)));
    }
  }
// One row of a matrix, scratch format -> a column of the transposed one: element l goes to r[l*bs],
// i[l*bs] (bs in bytes), times exp(-+ i(x + y[l])) with (ca, sa) = cos, sin x and cos y[] at cy,
// sin y[] at sy; + if sg = -1.
template<typename T0>
POCKETFFT_RVV_TARGET void transpose_row(const T0 *z, T0 *r, T0 *i, ptrdiff_t bs, const T0 *cy,
    const T0 *sy, T0 ca, T0 sa, T0 sg, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const V cb = R::load(cy + l, vl), sb = R::load(sy + l, vl), x = R::load(z + 2 * l, vl),
            y = R::load(z + 2 * l + vl, vl);
    const V c = R::fms(R::mul(cb, ca, vl), sb, sa, vl),
            s = R::fma(R::mul(sb, sg * ca, vl), cb, sg * sa, vl);
    R::store_strided(
        bytes_after_v<T0>(r, ptrdiff_t(l) * bs), bs, R::fma(R::mul(x, c, vl), y, s, vl), vl);
    R::store_strided(
        bytes_after_v<T0>(i, ptrdiff_t(l) * bs), bs, R::fms(R::mul(y, c, vl), x, s, vl), vl);
    }
  }
// a row of complex numbers outside, ls bytes apart; 0 is possible, too: one spectrum for all lanes
template<typename T0>
struct complex_row
  {
  T0 *p;
  ptrdiff_t ls;
  template<typename R>
  POCKETFFT_RVV_INLINE void put(size_t l, typename R::vec a, typename R::vec b, size_t vl) const
    {
    if (ls == ptrdiff_t(2 * sizeof(T0)))
      {
      R::store_interleaved(p + 2 * l, a, b, vl);
      return;
      }
    T0 *const q = bytes_after_v<T0>(p, ptrdiff_t(l) * ls);
    R::store_strided(q, ls, a, vl);
    R::store_strided(q + 1, ls, b, vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(size_t l, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    if (ls == ptrdiff_t(2 * sizeof(T0)))
      {
      const auto v = R::load_interleaved(p + 2 * l, vl);
      a = R::get0(v);
      b = R::get1(v);
      return;
      }
    T0 *const q = bytes_after_v<T0>(p, ptrdiff_t(l) * ls);
    a = R::load_strided(q, ls, vl);
    b = R::load_strided(q + 1, ls, vl);
    }
  };
// scratch format -> such a row; factors fr and fi for the re and im parts
template<typename T0, typename X>
POCKETFFT_RVV_TARGET void write_complex_row(const X x, const T0 *z, size_t lanes, T0 fr, T0 fi)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    x.template put<R>(
        l, R::mul(R::load(z + 2 * l, vl), fr, vl), R::mul(R::load(z + 2 * l + vl, vl), fi, vl), vl);
    }
  }
// ---- end pocketfft_rvv/passes.h ----
// ---- begin pocketfft_rvv/complex_plan.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: complex transforms by passes: one line, a long line as a matrix, or
// lines in lock step.

// one line of data: interleaved complex numbers at p or, if p is null, separate re and im arrays
template<typename T0>
struct line_source
  {
  const T0 *p, *r, *i;
  };

// The factors of n in the order of the passes: 8 and 4, odd primes, the largest first, a single 2.
// This gives the second pass over a line as many lanes as possible.
struct radices
  {
  size_t cnt, f[40];  // 3^40 is the largest power of 3 below 2^64
  size_t top;         // the largest one without a butterfly of its own, or 0
  static bool generic(size_t ip) { return ip > tuning::max_own_radix(); }
  explicit radices(size_t n) : cnt(0), top(0)
    {
    size_t e2 = 0;
    while ((n != 0) && ((n & 1) == 0))
      {
      ++e2;
      n >>= 1;
      }
    size_t fours = (e2 == 1) ? 0 : (3 - e2 % 3) % 3;  // 2^e2 = 4^fours * 8^...
    for (size_t e = e2 - 2 * fours; e >= 3; e -= 3)
      f[cnt++] = 8;
    for (; fours > 0; --fours)
      f[cnt++] = 4;
    const size_t odd = cnt;
    for (size_t d = 3; d * d <= n; d += 2)
      while ((n % d) == 0)
        {
        f[cnt++] = d;
        n /= d;
        }
    if (n > 1) f[cnt++] = n;
    if ((cnt > odd) && generic(f[cnt - 1])) top = f[cnt - 1];
    std::reverse(f + odd, f + cnt);
    if (e2 == 1) f[cnt++] = 2;
    if (cnt == 0) f[cnt++] = 1;  // the general butterfly of radix 1 changes nothing
    }
  };

// Complex transform by mixed-radix passes: single lines with Stockham's autosorting passes (out of
// place), lines side by side in place and depth first. The backward transform is computed as the
// forward one with re and im exchanged on both sides.
template<typename T0>
class complex_plan
  {
  private:
  struct pass
    {
    size_t ip, l1, ido;
    bool along_i;  // single line: lanes along i instead of k
    twiddle_table<T0> tw;
    T0 *cs;  // radix without a butterfly of its own: the roots of order ip
    };
  size_t n, np,
      maxgen;  // length, number of passes, largest radix without a butterfly of its own (or 0)
  arr<T0> mem;
  arr<pass> ps;
  // Long lines: no passes but the two plans for the columns and the rows of a matrix. strip: so
  // many of them are transformed together, see line_as_matrix. ta: cos, sin of 2 pi g*strip*k/n for
  // the columns g*strip and the rows k, tb: the same for the columns 0 <= l < strip.
  std::unique_ptr<complex_plan> cols, rws;
  size_t strip;
  T0 *ta, *tb;

  static bool generic(size_t ip) { return radices::generic(ip); }
  // the lanes that the vectors of a loop over cnt elements offer, see one_register
  static size_t lanes(size_t ip, size_t cnt, size_t v1)
    {
    const size_t v = (ip <= 4) && (cnt > v1) ? 2 * v1 : v1;
    return (cnt + v - 1) / v * v;
    }
  // whether the pass is cheaper with strided accesses, because it fills more lanes that way
  static bool lanes_along_i(size_t ip, size_t l1, size_t ido, size_t v1)
    {
    return (l1 > 1) && (ido > 1) &&
        (l1 * lanes(ip, ido, v1) * tuning::strided_cost<T0>() <
            ido * lanes(ip, l1, v1) * tuning::consecutive_cost());
    }

  // the number of rows of the matrix: the largest product of radices up to sqrt(n) that leaves two
  // passes or more for the columns and for the rows, as transform_rows_from_interleaved and
  // transform_rows_from_split need; or 0. m, a product of c radices: the part of those before the
  // q-th.
  size_t split(const radices &f, size_t q = 0, size_t m = 1, size_t c = 0) const
    {
    if (q == f.cnt) return (c >= 2) && (f.cnt >= c + 2) ? m : 0;
    const size_t without = split(f, q + 1, m, c), with = m * f.f[q];
    return (with <= n / with) ? std::max(without, split(f, q + 1, with, c + 1)) : without;
    }

  public:
  // Rough number of cycles of one line, to choose between algorithms: radix by radix what a
  // butterfly costs per element with full vectors, times the lanes that the vectors of the pass
  // offer. lot: as below, the cost is that of all these lines.
  static double line_cost(size_t len, const radices &f, size_t lot = 1)
    {
    const size_t v1 = lanes_per_register<T0>();
    double res = 0;
    size_t l1 = lot;
    for (size_t q = 0; q < f.cnt; ++q)
      {
      const size_t ip = f.f[q], ido = len * lot / (l1 * ip);
      res += double(std::min(l1 * lanes(ip, ido, v1), ido * lanes(ip, l1, v1)) * ip) *
          tuning::butterfly_cost(ip);
      l1 *= ip;
      }
    return res;
    }
  static double line_cost(size_t len) { return line_cost(len, radices(len)); }
  // whether a line is transformed as a matrix
  static bool is_long(size_t len) { return len >= tuning::long_line_bytes() / (2 * sizeof(T0)); }
  // lot: the line functions transform that many lines at once, element m of line b at b + lot*m,
  // before and after (split format). rows: the plan is for the functions rows_... (always possible
  // unless the line is long). Length 0 makes an empty plan.
  explicit complex_plan(size_t length, size_t lot = 1, bool rows = false)
      : n(length), np(0), maxgen(0), strip(0), ta(nullptr), tb(nullptr)
    {
    if (n > 0) make(lot, rows);
    }
  complex_plan(complex_plan &&) = default;
  complex_plan &operator=(complex_plan &&) = default;
  POCKETFFT_NOINLINE ~complex_plan() {
  }  // GCC would put a copy of it, with those of cols and rws inside, in dozens of places

  private:
  void make(size_t lot, bool rows)
    {
    const radices f(n);
    if (is_long(n) && (lot == 1) && !rows)
      if (const size_t n1 = split(f))
        {
        const size_t n2 = n / n1, C = size_t(twiddle_chunk<T0>());
        // Wide strips are easier to prefetch, but double the scratch memory.
        const bool fits_with_arrays = 6 * n * sizeof(T0) < tuning::small_l2_bytes();
        const bool wide_rows_too_large = 4 * n2 * C * sizeof(T0) > tuning::max_strip_rows_bytes();
        strip = fits_with_arrays && wide_rows_too_large
            ? C
            : POCKETFFT_RVV_STRIP_BYTES / tuning::narrow_bytes() * C;
        const size_t g = (n2 + strip - 1) / strip;
        cols.reset(new complex_plan(n1, 1, true));
        rws.reset(new complex_plan(n2, 1, true));
        mem.resize(2 * n1 * (g + strip));
        ta = mem.data();
        tb = ta + 2 * n1 * g;
        root_table(ta, C, 2 * n1, n1, n, 0, g, n1, strip);
        root_table(tb, C, 2 * strip, strip, n, 0, n1, strip);
        return;
        }
    const size_t v1 = lanes_per_register<T0>();
    size_t l1 = 1, sz = 0;
    np = f.cnt;
    maxgen = f.top;
    ps.resize(np);
    for (size_t q = 0; q < np; ++q)
      {
      const size_t ip = f.f[q], ido = n / (l1 * ip);
      ps[q] = {ip, l1 * lot, ido, lanes_along_i(ip, l1 * lot, ido, v1), {nullptr, ip - 1}, nullptr};
      if (ido > 1) sz += twiddle_table<T0>::size(ip - 1, ido);
      if (generic(ip)) sz += 2 * ip;
      l1 *= ip;
      }
    if (sz == 0) return;
    mem.resize(sz);
    T0 *m = mem.data();
    for (size_t q = 0; q < np; ++q)
      {
      pass &p(ps[q]);
      if (p.ido > 1)
        {
        pass_twiddles(m, p.ip * p.ido, 1, p.ip, p.ido);
        p.tw.w = m;
        m += twiddle_table<T0>::size(p.ip - 1, p.ido);
        }
      if (generic(p.ip))
        {
        p.cs = m;
        m += 2 * p.ip;
        roots_of_unity(p.cs, p.ip, p.ip - 1);
        }
      }
    }

  public:
  size_t length() const { return n; }

  // ---- one line ----

  // s: two pairs of scratch arrays (re at s[k], im at s[k]+d, d >= n; what lies between them may be
  // overwritten, too), tmp: line_scratch() elements more. The first pass writes to s[w]. If y is
  // all null the result stays in scratch memory; transform_line() returns the index of the pair
  // that holds it. fct applies to interleaved output only.
  size_t line_scratch() const
    {
    return cols ? std::max(cols->rows_scratch(strip), rws->rows_scratch(strip))
                : 2 * maxgen * lanes_per_register<T0>();
    }
  int transform_line(
      line_source<T0> x, int w, T0 *y, T0 fct, bool fwd, T0 *const s[2], size_t d, T0 *tmp) const
    {
    if (cols) return line_as_matrix(x, w, y, fct, fwd, s, d, tmp);
    if ((np == 1) && (x.p != nullptr))  // the last pass does not read interleaved numbers
      {
      gather_split(s[w], s[w] + d, x.p, ptrdiff_t(2 * sizeof(T0)), n);
      x = {nullptr, s[w], s[w] + d};
      w ^= 1;
      }
    for (size_t q = 0; q + 1 < np; ++q, w ^= 1)
      {
      const pass &p(ps[q]);
      const radix_any<T0> g{p.ip, p.cs, tmp};
      T0 *b = s[w];
      using R = vector_ops<T0, 1>;
      const ptrdiff_t ido = ptrdiff_t(p.ido);
      if (x.p != nullptr)
        {
        if (fwd)
          POCKETFFT_RVV_FOR_RADIX(
              p.ip, g, pass_first, p.ido, (in_interleaved<R, false>{x.p, 2 * ido}), b, b + d, p.tw);
        else
          POCKETFFT_RVV_FOR_RADIX(
              p.ip, g, pass_first, p.ido, (in_interleaved<R, true>{x.p, 2 * ido}), b, b + d, p.tw);
        x.p = nullptr;
        }
      else
        {
        if ((q == 0) && !fwd) std::swap(x.r, x.i);
        if (p.l1 == 1)
          POCKETFFT_RVV_FOR_RADIX(
              p.ip, g, pass_first, p.ido, (in_split<R>{x.r, x.i, ido}), b, b + d, p.tw);
        else if (p.along_i)
          POCKETFFT_RVV_FOR_RADIX(
              p.ip, g, pass_middle_strided, p.ido, p.l1, x.r, x.i, b, b + d, p.tw);
        else
          POCKETFFT_RVV_FOR_RADIX(p.ip, g, pass_middle, p.ido, p.l1, x.r, x.i, b, b + d, p.tw);
        }
      x.r = b;
      x.i = b + d;
      }
    if ((np == 1) && !fwd) std::swap(x.r, x.i);
    const pass &p(ps[np - 1]);
    const radix_any<T0> g{p.ip, p.cs, tmp};
    if (y != nullptr)
      {
      if (!fwd)
        POCKETFFT_RVV_FOR_RADIX(p.ip, g, pass_last, yes(), yes(), p.l1, x.r, x.i, y, fct);
      else if (fct != T0(1))
        POCKETFFT_RVV_FOR_RADIX(p.ip, g, pass_last, no(), yes(), p.l1, x.r, x.i, y, fct);
      else
        POCKETFFT_RVV_FOR_RADIX(p.ip, g, pass_last, no(), no(), p.l1, x.r, x.i, y, fct);
      return -1;
      }
    POCKETFFT_RVV_FOR_RADIX(
        p.ip, g, pass_middle, 1, p.l1, x.r, x.i, s[w] + (fwd ? 0 : d), s[w] + (fwd ? d : 0), p.tw);
    return w;
    }

  bool can_transform_rows() const { return !cols; }

  private:
  // Every pass over a line that is larger than the L2 cache reads and writes all of it in main
  // memory. The four-step algorithm does that only twice: with the line as a matrix of n1 rows and
  // n2 columns, transform the columns (length n1, a strip of them in lock step), multiply element k
  // of column j by exp(-2 pi i j*k/n) and transform the rows (length n2), whose results are the
  // columns of the output. Backward: BWD(x)[k] = FWD(x)[-k]; for rows to scratch memory, exchange
  // re and im on both sides. In between, the matrix is stored in the order in which the second step
  // reads it: a block for each group of rows k, in it for each j the re parts of these rows, then
  // their im parts. In a plain matrix a group would be spread over addresses n1 elements apart,
  // which compete for a few sets of the cache if n1 is a power of two, and which are hard to
  // prefetch.
  int line_as_matrix(
      line_source<T0> x, int w, T0 *y, T0 fct, bool fwd, T0 *const s[2], size_t d, T0 *tmp) const
    {
    const size_t n1 = cols->n, n2 = rws->n;
    T0 *const m = s[w];  // the matrix after the first step
    const T0 *t = ta;
    for (size_t j = 0; j < n2; j += strip, t += 2 * n1)
      {
      const size_t lanes = std::min(strip, n2 - j);
      if (x.p != nullptr)
        cols->transform_rows_from_interleaved(x.p + 2 * j, ptrdiff_t(2 * n2), lanes, tmp);
      else
        cols->transform_rows_from_split(x.r + j, x.i + j, ptrdiff_t(n2), lanes, tmp);
      row_index r(*cols, 0);
      for (size_t k = 0; k < n1; ++k, r.up())
        {
        const size_t o = (fwd || (k == 0)) ? k : n1 - k, group = o - (o & (strip - 1)),
                     rows = std::min(strip, n1 - group);
        T0 *const p = m + 2 * (group * n2 + j * rows) + (o - group);
        const T0 *const y0 = tb + 2 * strip * o;
        transpose_row(tmp + 2 * r.row() * lanes, p, p + rows, ptrdiff_t(2 * rows * sizeof(T0)), y0,
            y0 + strip, t[o], t[n1 + o], fwd ? T0(1) : T0(-1), lanes);
        }
      }
    T0 *yr = s[w ^ 1], *yi = yr + d;  // the result, if it stays in scratch memory
    const bool turned = !fwd && (y == nullptr);
    if (turned) std::swap(yr, yi);
    for (size_t k = 0; k < n1; k += strip)
      {
      const size_t lanes = std::min(strip, n1 - k);
      const ptrdiff_t os = ptrdiff_t(n1);
      const rows_end e = (y != nullptr)
          ? rows_end{rows_end::interleaved, y + 2 * k, nullptr, 2 * os, fct, fwd}
          : rows_end{rows_end::two_runs, yr + k, yi + k, os, T0(1), true};
      const T0 *const p = m + 2 * k * n2;
      rws->transform_rows_from_split(
          p + (turned ? lanes : 0), p + (turned ? 0 : lanes), ptrdiff_t(2 * lanes), lanes, tmp, e);
      }
    return (y != nullptr) ? -1 : (w ^ 1);
    }

  public:
  // ---- lines side by side ----

  // the first pass, from rows elsewhere to scratch memory
  template<typename P>
  void first_rows(const P &in, size_t lanes, T0 *s) const
    {
    const pass &p(ps[0]);
    const radix_any<T0> g{p.ip, p.cs, s + 2 * n * lanes};
    const ptrdiff_t row = ptrdiff_t(2 * lanes);
    POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, 1, p.ido, in,
        rows_packed<T0>{s, ptrdiff_t(p.ido) * row, row, 0, false}, lanes, p.tw);
    }
  // Interleaved: lane l of element m at in + m*is + 2*l and out + m*os + 2*l (strides in elements
  // of T0); in may be out.
  size_t rows_scratch(size_t lanes) const { return 2 * n * lanes + line_scratch(); }
  void transform_rows(const T0 *in, ptrdiff_t is, T0 *out, ptrdiff_t os, size_t lanes, T0 fct,
      bool fwd, T0 *s) const
    {
    const pass &p(ps[0]);
    const rows_interleaved<T0> x{in, ptrdiff_t(p.ido) * is, is, 0};
    if (np > 1)
      {
      first_rows(x, lanes, s);
      rows_rest(1, s, 0, 1, lanes, rows_end{rows_end::interleaved, out, nullptr, os, fct, fwd},
          s + 2 * n * lanes);
      return;
      }
    last_rows(p, radix_any<T0>{p.ip, p.cs, s}, 1, x, out, fwd ? out : out + ptrdiff_t(n) * os,
        fwd ? os : -os, 0, fct, lanes);
    }
  // Forward or backward in scratch memory; element k of the result ends up in scratch row
  // digit_reversed(k), see row_index. tmp: line_scratch() elements
  void transform_rows_in_place(T0 *s, size_t lanes, bool fwd, T0 *tmp) const
    {
    if (n > 1) rows_rest(0, s, 0, 1, lanes, rows_end::in_scratch(fwd), tmp);
    }
  // the same (forward), from rows of interleaved numbers elsewhere, is elements of T0 apart (at
  // least two passes)
  void transform_rows_from_interleaved(const T0 *in, ptrdiff_t is, size_t lanes, T0 *s) const
    {
    first_rows(rows_interleaved<T0>{in, ptrdiff_t(ps[0].ido) * is, is, 0}, lanes, s);
    rows_rest(1, s, 0, 1, lanes, rows_end::in_scratch(true), s + 2 * n * lanes);
    }
  // the same from rows of re parts and rows of im parts
  void transform_rows_from_split(
      const T0 *inr, const T0 *ini, ptrdiff_t is, size_t lanes, T0 *s) const
    {
    transform_rows_from_split(inr, ini, is, lanes, s, rows_end::in_scratch(true));
    }

  private:
  struct rows_end
    {
    enum kind
      {
      interleaved,
      two_runs,
      in_place
      } k;
    T0 *r, *i;
    ptrdiff_t os;
    T0 fct;
    bool fwd;
    static rows_end in_scratch(bool fwd) { return {in_place, nullptr, nullptr, 0, T0(1), fwd}; }
    };
  void transform_rows_from_split(
      const T0 *inr, const T0 *ini, ptrdiff_t is, size_t lanes, T0 *s, const rows_end &e) const
    {
    first_rows(rows_split<const T0>{inr, ini, ptrdiff_t(ps[0].ido) * is, is, 0}, lanes, s);
    if (np > 1) rows_rest(1, s, 0, 1, lanes, e, s + 2 * n * lanes);
    }

  public:
  // backward, from scratch rows in natural order (overwritten) to rows of re parts and rows of im
  // parts
  void transform_rows_to_split(T0 *s, size_t lanes, T0 *outr, T0 *outi, ptrdiff_t os) const
    {
    rows_rest(0, s, 0, 1, lanes, rows_end{rows_end::two_runs, outr, outi, os, T0(1), false},
        s + 2 * n * lanes);
    }
  // walks through the output indices k one by one and knows the row where transform_rows_in_place
  // and transform_rows_from_split left them
  class row_index
    {
    private:
    const pass *ps;
    size_t np, r, dig[40];

    public:
    row_index(const complex_plan &p, size_t k) : ps(p.ps.data()), np(p.np), r(0)
      {
      for (size_t q = 0; q < np; ++q)
        {
        dig[q] = k % ps[q].ip;
        k /= ps[q].ip;
        r += dig[q] * ps[q].ido;
        }
      }
    size_t row() const { return r; }
    void up()
      {
      for (size_t q = 0; q < np; ++q)
        {
        r += ps[q].ido;
        if (++dig[q] < ps[q].ip) return;
        r -= ps[q].ip * ps[q].ido;
        dig[q] = 0;
        }
      }
    void down()
      {
      for (size_t q = 0; q < np; ++q)
        {
        if (dig[q] > 0)
          {
          --dig[q];
          r -= ps[q].ido;
          return;
          }
        dig[q] = ps[q].ip - 1;
        r += dig[q] * ps[q].ido;
        }
      }
    };

  private:
  // The passes from q on. s: the blocks that one butterfly of pass q-1 left behind; block b holds
  // the outputs o + b*st plus multiples of st*blocks.
  void rows_rest(
      size_t q, T0 *s, size_t o, size_t st, size_t lanes, const rows_end &e, T0 *tmp) const
    {
    const pass &p(ps[q]);
    const radix_any<T0> g{p.ip, p.cs, tmp};
    const size_t blocks = (q == 0) ? 1 : ps[q - 1].ip;
    const ptrdiff_t row = ptrdiff_t(2 * lanes), blk = ptrdiff_t(p.ip * p.ido) * row,
                    leg = ptrdiff_t(p.ido) * row;
    const bool sw = (e.k != rows_end::interleaved) && !e.fwd;  // backward: exchange re and im
    if (q + 1 < np)
      {
      for (size_t b = 0; b < blocks; ++b, s += blk)
        {
        POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, 1, p.ido,
            rows_packed<const T0>{s, leg, row, 0, sw}, rows_packed<T0>{s, leg, row, 0, sw}, lanes,
            p.tw);
        rows_rest(q + 1, s, o + b * st, st * blocks, lanes, e, tmp);
        }
      return;
      }
    const ptrdiff_t n1 = ptrdiff_t(n / p.ip);  // distance of the outputs of one butterfly
    if (e.k == rows_end::in_place)
      POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, blocks, 1,
          rows_packed<const T0>{s, leg, row, blk, sw}, rows_packed<T0>{s, leg, row, blk, sw}, lanes,
          p.tw);
    else if (e.k == rows_end::two_runs)
      POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, blocks, 1,
          rows_packed<const T0>{s, leg, row, blk, sw},
          rows_split<T0>{(sw ? e.i : e.r) + ptrdiff_t(o) * e.os,
              (sw ? e.r : e.i) + ptrdiff_t(o) * e.os, n1 * e.os, 0, ptrdiff_t(st) * e.os},
          lanes, p.tw);
    else
      {
      const ptrdiff_t os = e.fwd ? e.os : -e.os, step = ptrdiff_t(st) * os;
      T0 *to = (e.fwd ? e.r : e.r + ptrdiff_t(n) * e.os) + ptrdiff_t(o) * os;
      size_t b = 0;
      if (!e.fwd && (o == 0))
        {
        last_rows(p, g, 1, rows_packed<const T0>{s, leg, row, 0, false}, e.r, to, n1 * os, 0, e.fct,
            lanes);
        b = 1;
        s += blk;
        to += step;
        }
      if (b < blocks)
        last_rows(p, g, blocks - b, rows_packed<const T0>{s, leg, row, blk, false}, to, to, n1 * os,
            step, e.fct, lanes);
      }
    }
  template<typename In>
  void last_rows(const pass &p, const radix_any<T0> &g, size_t blocks, const In &in, T0 *r, T0 *q,
      ptrdiff_t leg, ptrdiff_t blk, T0 fct, size_t lanes) const
    {
    if (fct != T0(1))
      POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, blocks, 1, in,
          (rows_out<T0, true>{r, q, leg, 0, blk, fct}), lanes, p.tw);
    else
      POCKETFFT_RVV_FOR_RADIX(p.ip, g, rows_pass, blocks, 1, in,
          (rows_out<T0, false>{r, q, leg, 0, blk, fct}), lanes, p.tw);
    }
  };

#undef POCKETFFT_RVV_FOR_RADIX
// ---- end pocketfft_rvv/complex_plan.h ----
// ---- begin pocketfft_rvv/bluestein.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: Bluestein's algorithm, for lengths with a large prime factor.

// ---- Bluestein's algorithm for lengths with a large prime factor ----

// X[k] = conj b[k] * sum_j (x[j] conj b[j]) b[k-j], b[k] = exp(pi i k^2/n): a cyclic convolution of
// a more convenient length n2. The backward transform exchanges re and im on both sides.
template<typename R, bool swap, typename P>
struct lanes_interleaved  // interleaved complex numbers
  {
  using V = typename R::vec;
  P p;
  POCKETFFT_RVV_INLINE void get(size_t k, V &a, V &b, size_t vl) const
    {
    const auto v = R::load_interleaved(p + 2 * k, vl);
    a = swap ? R::get1(v) : R::get0(v);
    b = swap ? R::get0(v) : R::get1(v);
    }
  POCKETFFT_RVV_INLINE void put(size_t k, V a, V b, size_t vl) const
    {
    if (swap)
      R::store_interleaved(p + 2 * k, b, a, vl);
    else
      R::store_interleaved(p + 2 * k, a, b, vl);
    }
  };
template<typename R, typename P>
struct lanes_split  // separate arrays
  {
  using V = typename R::vec;
  P r, i;
  POCKETFFT_RVV_INLINE void get(size_t k, V &a, V &b, size_t vl) const
    {
    a = R::load(r + k, vl);
    b = R::load(i + k, vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t k, V a, V b, size_t vl) const
    {
    R::store(r + k, a, vl);
    R::store(i + k, b, vl);
    }
  };
// y[k] = g * x[k] * conj w[k] (or w[k]) for k < cnt; w in split format, wd elements from re to im
template<typename T0, typename Conj, typename X, typename Y>
POCKETFFT_RVV_TARGET void multiply_chirp(
    Conj, const X x, const Y y, const T0 *w, size_t wd, size_t cnt, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t k = 0, vl; k < cnt; k += vl)
    {
    vl = R::setvl(cnt - k);
    V a, b;
    x.get(k, a, b, vl);
    const V c = R::load(w + k, vl), s = R::load(w + wd + k, vl);
    V p = Conj::value ? R::fma(R::mul(a, c, vl), b, s, vl) : R::fms(R::mul(a, c, vl), b, s, vl);
    V q = Conj::value ? R::fms(R::mul(b, c, vl), a, s, vl) : R::fma(R::mul(b, c, vl), a, s, vl);
    if (g != T0(1))
      {
      p = R::mul(p, g, vl);
      q = R::mul(q, g, vl);
      }
    y.put(k, p, q, vl);
    }
  }
template<typename T0>
class bluestein_plan
  {
  private:
  size_t n, d;
  complex_plan<T0> p;
  arr<T0> bk,
      bkf;  // b[k], 0 <= k < n; transform of the extended b, divided by n2; both in split format

  public:
  // The cheapest length n2 >= 2n-1 of the form 2^a * {1, 3, 5, 9, 15}, or 0 if all this is not
  // cheaper than limit; see complex_plan::line_cost()
  static size_t conv_length(size_t n, double limit)
    {
    size_t best = 0, lg = 0;
    while ((n >> lg) > 1)
      ++lg;
    if (limit <= double(n) * tuning::min_convolution_cost(lg))
      return 0;  // no length is cheaper than this: saves the search
    for (size_t f : {size_t(1), size_t(3), size_t(5), size_t(9), size_t(15)})
      {
      size_t len = 16 * f;
      while (len < 2 * n - 1)
        len *= 2;
      const double c = 2 * complex_plan<T0>::line_cost(len) +
          tuning::convolution_product_cost() * double(len + n);
      if (c < limit)
        {
        best = len;
        limit = c;
        }
      }
    return best;
    }
  bluestein_plan(size_t length, size_t conv) : n(length), d(0), p(conv)
    {
    const size_t n2 = p.length();
    d = scratch_distance<T0>(n2);
    arr<T0> w(4 * n);
    scratch_memory<T0> mem;
    T0 *const s = mem.get(scratch_size());
    roots_of_unity(w.data(), 2 * n, 2 * n - 1);
    bk.resize(2 * n);
    bkf.resize(2 * d);
    size_t c = 0;  // k^2 mod 2n
    for (size_t k = 0; k < n; ++k)
      {
      bk[k] = w[2 * c];
      bk[n + k] = w[2 * c + 1];
      c += 2 * k + 1;
      if (c >= 2 * n) c -= 2 * n;
      }
    const T0 g = T0(1) / T0(n2);
    for (size_t k = 0; k < n2; ++k)
      s[k] = s[d + k] = T0(0);
    for (size_t k = 0; k < n; ++k)
      {
      s[k] = bk[k] * g;
      s[d + k] = bk[n + k] * g;
      if (k > 0)
        {
        s[n2 - k] = s[k];
        s[d + n2 - k] = s[d + k];
        }
      }
    T0 *const b[2] = {s, s + 2 * d};
    const T0 *f =
        b[p.transform_line({nullptr, b[0], b[0] + d}, 1, nullptr, T0(1), true, b, d, s + 4 * d)];
    for (size_t k = 0; k < n2; ++k)
      {
      bkf[k] = f[k];
      bkf[d + k] = f[d + k];
      }
    }
  size_t im_distance() const { return d; }
  size_t scratch_size() const { return 4 * d + p.line_scratch(); }
  const T0 *transform(line_source<T0> x, T0 *y, T0 fct, bool fwd, T0 *s) const
    {
    using R = vector_ops<T0, 1>;
    using In = const T0 *;
    using Out = T0 *;
    const size_t n2 = p.length();
    T0 *const b[2] = {s, s + 2 * d}, *tmp = s + 4 * d;
    T0 *const w = s;
    const lanes_split<R, Out> a{w, w + d};
    if (x.p == nullptr)
      multiply_chirp(
          yes(), lanes_split<R, In>{fwd ? x.r : x.i, fwd ? x.i : x.r}, a, bk.data(), n, n, T0(1));
    else if (fwd)
      multiply_chirp(yes(), lanes_interleaved<R, false, In>{x.p}, a, bk.data(), n, n, T0(1));
    else
      multiply_chirp(yes(), lanes_interleaved<R, true, In>{x.p}, a, bk.data(), n, n, T0(1));
    for (size_t k = n; k < n2; ++k)
      w[k] = w[d + k] = T0(0);
    int r = p.transform_line({nullptr, w, w + d}, 1, nullptr, T0(1), true, b, d, tmp);
    const lanes_split<R, Out> f{b[r], b[r] + d};
    multiply_chirp(no(), lanes_split<R, In>{b[r], b[r] + d}, f, bkf.data(), d, n2, T0(1));
    r = p.transform_line({nullptr, b[r], b[r] + d}, r ^ 1, nullptr, T0(1), false, b, d, tmp);
    const lanes_split<R, In> z{b[r], b[r] + d};
    if (y == nullptr)
      {
      const lanes_split<R, Out> o{b[r] + (fwd ? 0 : d), b[r] + (fwd ? d : 0)};
      multiply_chirp(yes(), z, o, bk.data(), n, n, T0(1));
      return b[r];
      }
    if (fwd)
      multiply_chirp(yes(), z, lanes_interleaved<R, false, Out>{y}, bk.data(), n, n, fct);
    else
      multiply_chirp(yes(), z, lanes_interleaved<R, true, Out>{y}, bk.data(), n, n, fct);
    return nullptr;
    }
  };
// ---- end pocketfft_rvv/bluestein.h ----
// ---- begin pocketfft_rvv/prime.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: short prime lengths by the sums of the definition.

// ---- short prime lengths ----

// The sums of the definition: with s_j, d_j = x_j +- x_(n-j) and m = n/2
//   X_k, X_(n-k) = (x_0 + sum_j cos(2 pi jk/n) s_j) -+ i sum_j sin(2 pi jk/n) d_j,   1 <= j, k <=
//   m,
// the product of a matrix and a vector, with the lanes along k: one line alone fills the vectors,
// which the passes above cannot do for such a length. j and k run through the powers g^a and g^b of
// a number g (Rader's order): then jk = g^(a+b), and row a of the matrix is what begins at element
// a of one short table. Real numbers need half of the sums; their way back is the same with 2 X_j.
enum sums_kind
  {
  sums_complex,
  sums_to_half,
  sums_from_half
  };
// w: the table, its sines sd further on. v: re s_j, re d_j and, for complex numbers, im s_j, im
// d_j. y: m elements each of re X_k, im X_k, re X_(n-k), im X_(n-k); of re X_k, im X_k (with the
// factor fi*sg[k]); or of x_k, x_(n-k)
template<sums_kind K, typename T0>
POCKETFFT_RVV_TARGET void prime_sums(
    const T0 *w, size_t sd, const T0 *sg, size_t m, const T0 *v, T0 r0, T0 i0, T0 *y, T0 fct, T0 fi)
  {
  using R = vector_ops<T0, 2>;
  using V = typename R::vec;
  for (size_t k = 0, vl; k < m; k += vl)
    {
    vl = R::setvl(m - k);
    V ar = R::set(r0, vl), ai = R::set(i0, vl), br = R::set(T0(0), vl), bi = br;
    const T0 *c = w + k, *q = v;
    for (size_t j = 0; j < m; ++j, ++c, q += K == sums_complex ? 4 : 2)
      {
      const V x = R::load(c, vl), z = R::load(c + sd, vl);
      ar = R::fma(ar, x, q[0], vl);
      br = R::fma(br, z, q[1], vl);
      if (K == sums_complex)
        {
        ai = R::fma(ai, x, q[2], vl);
        bi = R::fma(bi, z, q[3], vl);
        }
      }
    T0 *const o = y + k;
    if (K == sums_to_half)
      {
      R::store(o, R::mul(ar, fct, vl), vl);
      R::store(o + m, R::mul(R::mul(br, R::load(sg + k, vl), vl), fi, vl), vl);
      }
    else if (K == sums_from_half)
      {
      R::store(o, R::mul(R::sub(ar, br, vl), fct, vl), vl);
      R::store(o + m, R::mul(R::add(ar, br, vl), fct, vl), vl);
      }
    else
      {
      R::store(o, R::mul(R::add(ar, bi, vl), fct, vl), vl);
      R::store(o + m, R::mul(R::sub(ai, br, vl), fct, vl), vl);
      R::store(o + 2 * m, R::mul(R::sub(ar, bi, vl), fct, vl), vl);
      R::store(o + 3 * m, R::mul(R::add(ai, br, vl), fct, vl), vl);
      }
    }
  }
template<typename T0>
class prime_plan
  {
  private:
  static constexpr size_t part =
      16;  // the sum of all elements is made of sums of so many pairs, 1 to m, as in radix_any:
           // then X[0] of a line does not depend on whether it is transformed alone
  size_t n, m;
  arr<T0> w;  // cos and sin of 2 pi g^e/n for 0 <= e < 2m-1; for each k: 1 if it is below n/2, -1
              // otherwise
  uint8_t pos[127], ord[127];  // the order of the j and the k: g^0, ..., g^(m-1) mod n, one of each
                               // pair k, n-k; where to find pair k+1 in it
  size_t sines() const { return 2 * m - 1; }
  const T0 *signs() const { return w.data() + 2 * sines(); }

  public:
  // n: a prime below 256; 0: an empty plan
  explicit prime_plan(size_t length) : n(length), m(n / 2), w(5 * m)
    {
    if (n == 0) return;
    size_t a = 0, t = 1;
    for (size_t g = 2; a < m; ++g)  // until none of g^1, ..., g^(m-1) is 1 or -1
      for (a = 0, t = 1; (a < m) && ((a == 0) || ((t != 1) && (t != n - 1))); ++a)
        {
        pos[a] = uint8_t(t);
        t = t * g % n;
        }
    scratch_memory<T0> mem;
    T0 *const c = mem.get(2 * n);
    roots_of_unity(c, n, n - 1);
    for (size_t e = 0; e < sines(); ++e)  // g^e; t = g^m is 1 or -1
      {
      const size_t k = e < m ? pos[e] : t == 1 ? pos[e - m] : n - pos[e - m];
      w[e] = c[2 * k];
      w[sines() + e] = c[2 * k + 1];
      }
    for (size_t k = 0; k < m; ++k)
      {
      const bool up = pos[k] > m;
      w[2 * sines() + k] = up ? T0(-1) : T0(1);
      ord[(up ? n - pos[k] : pos[k]) - 1] = uint8_t(k);
      }
    }
  bool empty() const { return n == 0; }
  size_t scratch_size() const { return 8 * m; }
  // y: re parts at yr + k*ys, im parts at yi + k*ys; may be x
  void transform(line_source<T0> x, T0 *yr, T0 *yi, ptrdiff_t ys, T0 fct, bool fwd, T0 *s) const
    {
    const ptrdiff_t xs = x.p != nullptr ? 2 : 1;
    const T0 *const xr = x.p != nullptr ? x.p : x.r, *const xi = x.p != nullptr ? x.p + 1 : x.i;
    const T0 r0 = xr[0], i0 = xi[0];
    T0 r = r0, i = i0, *const q = s + 4 * m;
    for (size_t j = 0; j < m;)
      {
      T0 u = 0, v = 0;
      for (const size_t e = std::min(j + part, m); j < e; ++j)
        {
        const size_t k = ord[j];
        T0 *const o = s + 4 * k;
        const ptrdiff_t a = ptrdiff_t(pos[k]) * xs, b = ptrdiff_t(n - pos[k]) * xs;
        const T0 ar = xr[a], ai = xi[a], br = xr[b], bi = xi[b];
        o[0] = ar + br;
        o[1] = ar - br;
        o[2] = ai + bi;
        o[3] = ai - bi;
        u += o[0];
        v += o[2];
        }
      r += u;
      i += v;
      }
    prime_sums<sums_complex>(w.data(), sines(), signs(), m, s, r0, i0, q, fct, fct);
    yr[0] = r * fct;
    yi[0] = i * fct;
    const T0 *const u = q + (fwd ? 0 : 2 * m),
                    *const v = q + (fwd ? 2 * m : 0);  // backward: X_k and X_(n-k) exchanged
    for (size_t k = 0; k < m; ++k)
      {
      const ptrdiff_t a = ptrdiff_t(pos[k]) * ys, b = ptrdiff_t(n - pos[k]) * ys;
      yr[a] = u[k];
      yi[a] = u[m + k];
      yr[b] = v[k];
      yi[b] = v[m + k];
      }
    }
  // real numbers <-> X[k] at x+2*k for 0 < k < n/2, X[0] in x0; see real_even_plan
  void forward(const T0 *in, T0 *x, T0 &x0, T0 fct, bool cj, T0 *s) const
    {
    const T0 r0 = in[0];
    T0 r = r0, *const q = s + 2 * m;
    for (size_t j = 0; j < m;)
      {
      T0 u = 0;
      for (const size_t e = std::min(j + part, m); j < e; ++j)
        {
        const size_t k = ord[j];
        const T0 a = in[pos[k]], b = in[n - pos[k]];
        s[2 * k] = a + b;
        s[2 * k + 1] = a - b;
        u += a + b;
        }
      r += u;
      }
    x0 = r * fct;
    prime_sums<sums_to_half>(w.data(), sines(), signs(), m, s, r0, T0(0), q, fct, cj ? fct : -fct);
    for (size_t k = 0; k < m; ++k)
      {
      T0 *const o = x + 2 * std::min(size_t(pos[k]), n - pos[k]);
      o[0] = q[k];
      o[1] = q[m + k];
      }
    }
  void backward(const T0 *x, T0 x0, T0 *out, T0 fct, bool cj, T0 *s) const
    {
    const T0 g = cj ? T0(-2) : T0(2), *const sg = signs();
    T0 r = x0, *const q = s + 2 * m;
    for (size_t j = 0; j < m;)
      {
      T0 u = 0;
      for (const size_t e = std::min(j + part, m); j < e; ++j)
        {
        const size_t k = ord[j];
        const T0 *const i = x + 2 * (j + 1);
        s[2 * k] = 2 * i[0];
        s[2 * k + 1] = g * i[1] * sg[k];
        u += 2 * i[0];
        }
      r += u;
      }
    out[0] = r * fct;
    prime_sums<sums_from_half>(w.data(), sines(), sg, m, s, x0, T0(0), q, fct, fct);
    for (size_t k = 0; k < m; ++k)
      {
      out[pos[k]] = q[k];
      out[n - pos[k]] = q[m + k];
      }
    }
  };
// ---- end pocketfft_rvv/prime.h ----
// ---- begin pocketfft_rvv/complex_line.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: a complex line of any length, by the cheapest algorithm.

// ---- complex transform of one line of any length ----

template<typename T0>
class complex_line_plan
  {
  private:
  struct way
    {
    bool sums;
    size_t conv;
    };  // the sums of a prime length, a convolution of length conv, or else passes
  complex_plan<T0> mix;
  prime_plan<T0> prime;
  std::unique_ptr<bluestein_plan<T0>> blue;  // one of them is not empty
  size_t d;

  static way best(size_t n)
    {
    const radices f(n);
    if ((f.top != 0) && (f.cnt == 1) && (n <= tuning::max_prime_complex())) return {true, 0};
    return {false,
        f.top == 0 ? 0 : bluestein_plan<T0>::conv_length(n, complex_plan<T0>::line_cost(n, f))};
    }
  complex_line_plan(size_t n, way w)
      : mix((w.sums || (w.conv != 0)) ? 0 : n),
        prime(w.sums ? n : 0),
        blue(w.conv != 0 ? new bluestein_plan<T0>(n, w.conv) : nullptr),
        d(blue ? blue->im_distance() : scratch_distance<T0>(n))
    {
    }

  public:
  // 0 for an empty plan
  explicit complex_line_plan(size_t n) : complex_line_plan(n, n == 0 ? way{false, 0} : best(n)) {}
  complex_line_plan(size_t n, size_t conv)
      : complex_line_plan(n, way{false, conv}) {}  // by a convolution of length conv
  bool empty() const { return d == 0; }
  // the plan for lines side by side, if this one has it
  const complex_plan<T0> *rows_plan() const
    {
    return (blue || !prime.empty() || !mix.can_transform_rows()) ? nullptr : &mix;
    }
  size_t im_distance() const { return d; }
  size_t scratch_size() const
    {
    return blue          ? blue->scratch_size()
        : !prime.empty() ? 2 * d + prime.scratch_size()
                         : 4 * d + mix.line_scratch();
    }
  // y set: the result times fct goes there. Otherwise it stays in scratch memory, without the
  // factor: re parts at the returned address, im parts im_distance() elements further on. The input
  // may be in scratch memory, too: at s and s+im_distance().
  const T0 *transform(line_source<T0> x, T0 *y, T0 fct, bool fwd, T0 *s) const
    {
    if (blue) return blue->transform(x, y, fct, fwd, s);
    if (!prime.empty())
      {
      if (y != nullptr)
        {
        prime.transform(x, y, y + 1, 2, fct, fwd, s + 2 * d);
        return nullptr;
        }
      prime.transform(x, s, s + d, 1, T0(1), fwd, s + 2 * d);
      return s;
      }
    T0 *const b[2] = {s, s + 2 * d};
    const int r = mix.transform_line(x, x.r == s, y, fct, fwd, b, d, s + 4 * d);
    return r < 0 ? nullptr : b[r];
    }
  };
// ---- end pocketfft_rvv/complex_line.h ----
// ---- begin pocketfft_rvv/real_even.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: real transforms of even length.

// ---- real transforms of even length ----

// The transform Z of a + i*b, where a and b are the even and the odd elements of the line and m =
// n/2, contains those of a and b:
//   2 A[k] = Z[k] + conj Z[m-k],   2 i B[k] = Z[k] - conj Z[m-k];   back: Z[k] = A[k] + i B[k],
//   Z[m-k] = conj A[k] + i conj B[k],
// and with w = exp(-2 pi i/n)   X[k] = A[k] + w^k B[k],   X[m-k] = conj(A[k] - w^k B[k]).
// cj: conjugate the spectrum. (c, s) = conj w^k; g is a factor.
template<typename R, bool cj>
struct spectrum_pair
  {
  using V = typename R::vec;
  using T = typename R::T;
  // Z[k], Z[m-k] -> (x, y) = X[k], X[m-k] times 2g; Tw is a vector or a number
  template<typename Tw>
  static POCKETFFT_RVV_INLINE void post(V &zr, V &zi, V &yr, V &yi, Tw c, Tw s, T g, size_t vl)
    {
    V ar = R::add(zr, yr, vl), ai = cj ? R::sub(yi, zi, vl) : R::sub(zi, yi, vl),
      br = R::add(zi, yi, vl), bi = R::sub(yr, zr, vl);
    const V tr = R::fma(R::mul(br, c, vl), bi, s, vl),
            ti = cj ? R::fms(R::mul(br, s, vl), bi, c, vl) : R::fms(R::mul(bi, c, vl), br, s, vl);
    ar = R::mul(ar, g, vl);
    ai = R::mul(ai, g, vl);
    zr = R::fma(ar, tr, g, vl);
    zi = R::fma(ai, ti, g, vl);
    yr = R::fms(ar, tr, g, vl);
    yi = R::fmsr(ai, ti, g, vl);
    }
  // (x, y) = X[k], X[m-k] -> Z[k], Z[m-k] (times 1, for the transform without a factor)
  template<typename Tw>
  static POCKETFFT_RVV_INLINE void pre(V &xr, V &xi, V &yr, V &yi, Tw c, Tw s, size_t vl)
    {
    const V ar = R::add(xr, yr, vl), ai = cj ? R::sub(yi, xi, vl) : R::sub(xi, yi, vl),
            dr = R::sub(xr, yr, vl), di = R::add(xi, yi, vl);
    const V br = cj ? R::fma(R::mul(dr, c, vl), di, s, vl) : R::fms(R::mul(dr, c, vl), di, s, vl);
    const V bi = cj ? R::fms(R::mul(dr, s, vl), di, c, vl) : R::fma(R::mul(dr, s, vl), di, c, vl);
    xr = R::sub(ar, bi, vl);
    xi = R::add(ai, br, vl);
    yr = R::add(ar, bi, vl);
    yi = R::sub(br, ai, vl);
    }
  };

// ---- a line of even length: Z in split format, X interleaved, 0 < k <= m/2 ----

template<typename T0, typename Cj>
POCKETFFT_RVV_TARGET void spectrum_from_half(
    Cj, size_t m, const T0 *zr, const T0 *zi, T0 *x, const T0 *c, const T0 *s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, e = m / 2; k <= e; k += vl)
    {
    vl = R::setvl(e + 1 - k);
    auto ar = R::load(zr + k, vl), ai = R::load(zi + k, vl),
         br = R::load_strided(zr + m - k, back, vl), bi = R::load_strided(zi + m - k, back, vl);
    spectrum_pair<R, Cj::value>::post(
        ar, ai, br, bi, R::load(c + k, vl), R::load(s + k, vl), g, vl);
    R::store_strided(x + 2 * (m - k), 2 * back, br, vl);
    R::store_strided(x + 2 * (m - k) + 1, 2 * back, bi, vl);
    R::store_interleaved(x + 2 * k, ar, ai, vl);
    }
  }
template<typename T0, typename Cj>
POCKETFFT_RVV_TARGET void half_from_spectrum(
    Cj, size_t m, const T0 *x, T0 *zr, T0 *zi, const T0 *c, const T0 *s)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, e = m / 2; k <= e; k += vl)
    {
    vl = R::setvl(e + 1 - k);
    const auto a = R::load_interleaved(x + 2 * k, vl);
    auto ar = R::get0(a), ai = R::get1(a), br = R::load_strided(x + 2 * (m - k), 2 * back, vl),
         bi = R::load_strided(x + 2 * (m - k) + 1, 2 * back, vl);
    spectrum_pair<R, Cj::value>::pre(ar, ai, br, bi, R::load(c + k, vl), R::load(s + k, vl), vl);
    R::store_strided(zr + m - k, back, br, vl);
    R::store_strided(zi + m - k, back, bi, vl);
    R::store(zr + k, ar, vl);
    R::store(zi + k, ai, vl);
    }
  }

// ---- the same for rows; z and y are rows in scratch format ----

template<typename T0>
struct complex_rows
  {
  T0 *p;
  ptrdiff_t st, ls;  // bytes from row to row, from lane to lane
  complex_row<T0> operator()(size_t k) const { return {bytes_after<T0>(p, ptrdiff_t(k) * st), ls}; }
  };
// Two rows of real numbers a, b in place of a row of complex numbers z, for the transforms with
// real results:
//   a = ca*re(z) + sa*im(z), b = sb*re(z) - cb*im(z)   (put),      z = ca*a + sa*b + i(sb*a - cb*b)
//   (get)
template<typename T0>
struct real_row_pair
  {
  T0 *a, *b;
  ptrdiff_t ls;
  T0 ca, sa, cb, sb;
  template<typename R>
  static POCKETFFT_RVV_INLINE typename R::vec ld(const T0 *p, ptrdiff_t l, ptrdiff_t ls, size_t vl)
    {
    return ls == ptrdiff_t(sizeof(T0)) ? R::load(p + l, vl)
                                       : R::load_strided(bytes_after_v<T0>(p, l * ls), ls, vl);
    }
  template<typename R>
  static POCKETFFT_RVV_INLINE void sto(
      T0 *p, ptrdiff_t l, ptrdiff_t ls, typename R::vec v, size_t vl)
    {
    if (ls == ptrdiff_t(sizeof(T0)))
      R::store(p + l, v, vl);
    else
      R::store_strided(bytes_after_v<T0>(p, l * ls), ls, v, vl);
    }
  // b first: if both are the same row, that is a
  template<typename R>
  POCKETFFT_RVV_INLINE void put(size_t l, typename R::vec x, typename R::vec y, size_t vl) const
    {
    sto<R>(b, ptrdiff_t(l), ls, R::fms(R::mul(x, sb, vl), y, cb, vl), vl);
    sto<R>(a, ptrdiff_t(l), ls, R::fma(R::mul(x, ca, vl), y, sa, vl), vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(size_t l, typename R::vec &x, typename R::vec &y, size_t vl) const
    {
    const typename R::vec p = ld<R>(a, ptrdiff_t(l), ls, vl), q = ld<R>(b, ptrdiff_t(l), ls, vl);
    x = R::fma(R::mul(p, ca, vl), q, sa, vl);
    y = R::fms(R::mul(p, sb, vl), q, cb, vl);
    }
  };
template<typename T0, typename Cj, typename X>
POCKETFFT_RVV_TARGET void spectrum_from_half_row(
    Cj, const T0 *z, const T0 *y, const X xk, const X xm, size_t lanes, T0 c, T0 s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    auto ar = R::load(z + 2 * l, vl), ai = R::load(z + 2 * l + vl, vl), br = R::load(y + 2 * l, vl),
         bi = R::load(y + 2 * l + vl, vl);
    spectrum_pair<R, Cj::value>::post(ar, ai, br, bi, c, s, g, vl);
    xk.template put<R>(l, ar, ai, vl);
    xm.template put<R>(l, br, bi, vl);
    }
  }
// X[0] and X[m], which are real, from Z[0], in the way of real_even_plan::forward for one line
template<typename T0, typename X>
POCKETFFT_RVV_TARGET void spectrum_from_half_row0(
    const T0 *z, const X a, const X b, size_t lanes, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const V p = R::load(z + 2 * l, vl), q = R::load(z + 2 * l + vl, vl), o = R::set(T0(0), vl);
    a.template put<R>(l, R::mul(R::add(p, q, vl), g, vl), o, vl);
    b.template put<R>(l, R::mul(R::sub(p, q, vl), g, vl), o, vl);
    }
  }
template<typename T0, typename Cj, typename X>
POCKETFFT_RVV_TARGET void half_from_spectrum_row(
    Cj, const X xk, const X xm, T0 *z, T0 *y, size_t lanes, T0 c, T0 s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V ar, ai, br, bi;
    xk.template get<R>(l, ar, ai, vl);
    xm.template get<R>(l, br, bi, vl);
    ar = R::mul(ar, g, vl);
    ai = R::mul(ai, g, vl);
    br = R::mul(br, g, vl);
    bi = R::mul(bi, g, vl);
    spectrum_pair<R, Cj::value>::pre(ar, ai, br, bi, c, s, vl);
    R::store(z + 2 * l, ar, vl);
    R::store(z + 2 * l + vl, ai, vl);
    R::store(y + 2 * l, br, vl);
    R::store(y + 2 * l + vl, bi, vl);
    }
  }
// Z[0] from X[0] and X[m], which are real
template<typename T0, typename X>
POCKETFFT_RVV_TARGET void half_from_spectrum_row0(const X a, const X b, T0 *z, size_t lanes, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V p, q, o;
    a.template get<R>(l, p, o, vl);
    b.template get<R>(l, q, o, vl);
    p = R::mul(p, g, vl);
    q = R::mul(q, g, vl);
    R::store(z + 2 * l, R::add(p, q, vl), vl);
    R::store(z + 2 * l + vl, R::sub(p, q, vl), vl);
    }
  }
// a row of complex numbers outside <-> scratch format; factors fr and fi for the re and im parts
template<typename T0, typename X>
POCKETFFT_RVV_TARGET void read_complex_row(const X x, T0 *z, size_t lanes, T0 fr, T0 fi)
  {
  using R = vector_ops<T0, 1>;
  using V = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    V a, b;
    x.template get<R>(l, a, b, vl);
    R::store(z + 2 * l, R::mul(a, fr, vl), vl);
    R::store(z + 2 * l + vl, R::mul(b, fi, vl), vl);
    }
  }
// rows of re and im parts, lanes ls bytes apart <-> scratch format
template<typename T0>
POCKETFFT_RVV_TARGET void gather_row(T0 *z, const T0 *r, const T0 *i, ptrdiff_t ls, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t o = ptrdiff_t(l) * ls;
    R::store(z + 2 * l, R::load_strided(bytes_after_v<T0>(r, o), ls, vl), vl);
    R::store(z + 2 * l + vl, R::load_strided(bytes_after_v<T0>(i, o), ls, vl), vl);
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET void scatter_row(T0 *r, T0 *i, ptrdiff_t ls, const T0 *z, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t o = ptrdiff_t(l) * ls;
    R::store_strided(bytes_after_v<T0>(r, o), ls, R::load(z + 2 * l, vl), vl);
    R::store_strided(bytes_after_v<T0>(i, o), ls, R::load(z + 2 * l + vl, vl), vl);
    }
  }

template<typename T0>
class real_even_plan
  {
  private:
  size_t n, m;  // m = n/2
  complex_line_plan<T0> l;
  complex_plan<T0> r;  // complex transforms of length m: for single lines or for rows only, the
                       // other one is empty
  arr<T0> tw;          // cos and then sin of 2 pi k/n, 0 <= k <= m/2

  public:
  // n even. line: for single lines, too
  real_even_plan(size_t length, bool line)
      : n(length), m(n / 2), l(line ? m : 0), r(line ? 0 : m, 1, true), tw(2 * (m / 2 + 1))
    {
    const size_t cnt = m / 2 + 1;
    root_table(tw.data(), size_t(twiddle_chunk<T0>()), 0, cnt, n, 1, 2, cnt);
    }

  // ---- one line. s: scratch_size() elements ----

  size_t scratch_size() const { return l.scratch_size(); }
  // interleaved result X[k] at x+2*k for 0 < k < n/2; the real numbers X[0] and X[n/2] go to x0 and
  // xm
  void forward(const T0 *in, T0 *x, T0 &x0, T0 &xm, T0 fct, bool cj, T0 *s) const
    {
    const T0 *z = l.transform({in, nullptr, nullptr}, nullptr, T0(1), true, s),
             *zi = z + l.im_distance(), *w = tw.data();
    const T0 p = z[0], q = zi[0], g = fct * T0(0.5);
    if (cj)
      spectrum_from_half(yes(), m, z, zi, x, w, w + m / 2 + 1, g);
    else
      spectrum_from_half(no(), m, z, zi, x, w, w + m / 2 + 1, g);
    x0 = (p + q) * fct;
    xm = (p - q) * fct;
    }
  // the unnormalized backward transform to consecutive real numbers; x may overlap with out
  void backward(const T0 *x, T0 x0, T0 xm, T0 *out, T0 fct, bool cj, T0 *s) const
    {
    const T0 *w = tw.data();
    T0 *si = s + l.im_distance();
    if (cj)
      half_from_spectrum(yes(), m, x, s, si, w, w + m / 2 + 1);
    else
      half_from_spectrum(no(), m, x, s, si, w, w + m / 2 + 1);
    s[0] = x0 + xm;
    si[0] = x0 - xm;
    l.transform({nullptr, s, si}, out, fct, false, s);
    }

  // ---- lines side by side: lane l of element j is at in + j*is + l*li, the same for out (strides
  // in bytes); sp(k): row k of the ----

  // spectrum, see complex_rows
  const complex_plan<T0> *rows_plan() const
    {
    return l.empty() ? &r : l.rows_plan();
    }  // null: not possible with this plan
  size_t rows_scratch(size_t lanes) const { return rows_plan()->rows_scratch(lanes); }
  template<typename Sp>
  void forward_rows(const T0 *in, ptrdiff_t is, ptrdiff_t li, const Sp &sp, size_t lanes, T0 fct,
      bool cj, T0 *s) const
    {
    const complex_plan<T0> &c = *rows_plan();
    const ptrdiff_t T = sizeof(T0);
    if ((li == T) && (is % T == 0))
      c.transform_rows_from_split(in, bytes_after<T0>(in, is), 2 * is / T, lanes, s);
    else
      {
      for (size_t j = 0; j < m; ++j)
        gather_row(s + 2 * j * lanes, bytes_after<T0>(in, ptrdiff_t(2 * j) * is),
            bytes_after<T0>(in, ptrdiff_t(2 * j + 1) * is), li, lanes);
      c.transform_rows_in_place(s, lanes, true, s + 2 * m * lanes);
      }
    typename complex_plan<T0>::row_index a(c, 0), b(c, 0);
    const T0 g = fct * T0(0.5), *w = tw.data(), *v = w + m / 2 + 1;
    spectrum_from_half_row0(s, sp(0), sp(m), lanes, fct);
    for (size_t k = 1; k <= m / 2; ++k)
      {
      a.up();
      b.down();
      const T0 *z = s + 2 * a.row() * lanes, *y = s + 2 * b.row() * lanes;
      if (cj)
        spectrum_from_half_row(yes(), z, y, sp(k), sp(m - k), lanes, w[k], v[k], g);
      else
        spectrum_from_half_row(no(), z, y, sp(k), sp(m - k), lanes, w[k], v[k], g);
      }
    }
  template<typename Sp>
  void backward_rows(
      const Sp &sp, T0 *out, ptrdiff_t os, ptrdiff_t lo, size_t lanes, T0 fct, bool cj, T0 *s) const
    {
    const complex_plan<T0> &c = *rows_plan();
    const ptrdiff_t T = sizeof(T0);
    const T0 *w = tw.data(), *v = w + m / 2 + 1;
    for (size_t k = 0; k <= m / 2; ++k)
      {
      T0 *z = s + 2 * k * lanes, *y = s + 2 * (m - k) * lanes;
      if (k == 0)
        half_from_spectrum_row0(sp(k), sp(m - k), z, lanes, fct);
      else if (cj)
        half_from_spectrum_row(yes(), sp(k), sp(m - k), z, y, lanes, w[k], v[k], fct);
      else
        half_from_spectrum_row(no(), sp(k), sp(m - k), z, y, lanes, w[k], v[k], fct);
      }
    if ((lo == T) && (os % T == 0))
      {
      c.transform_rows_to_split(s, lanes, out, bytes_after<T0>(out, os), 2 * os / T);
      return;
      }
    c.transform_rows_in_place(s, lanes, false, s + 2 * m * lanes);
    typename complex_plan<T0>::row_index a(c, 0);
    for (size_t j = 0; j < m; ++j, a.up())
      scatter_row(bytes_after<T0>(out, ptrdiff_t(2 * j) * os),
          bytes_after<T0>(out, ptrdiff_t(2 * j + 1) * os), lo, s + 2 * a.row() * lanes, lanes);
    }
  };
// ---- end pocketfft_rvv/real_even.h ----
// ---- begin pocketfft_rvv/real_odd.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: real transforms of odd length.

// ---- real transforms of odd length n = ip*m ----

// One pass over real numbers (radix ip = 2h+1, the largest prime factor of n), then complex
// transforms of length m for the residues k = 0 and k = h+1 .. 2h modulo ip only: the others are
// the conjugates of these. The way back is the mirror image. A butterfly of the real pass works on
// the sums and differences p, q of the legs j and ip-j and delivers u, v with
//   element k = u -+ i*v (forward) or u +- v (backward) for the pairs of outputs k, ip-k.
struct real_radix3
  {
  static constexpr size_t ip = 3;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using V = typename R::vec;
    using T = typename R::T;
    const size_t vl = c.vl;
    V p, q;
    const V a = c.first();
    c.pair(1, p, q);
    c.sum(R::add(a, p, vl));
    c.put(1, R::fms(a, p, T(0.5), vl), R::mul(q, T(0.8660254037844386467637231707529362L), vl));
    }
  };
struct real_radix5
  {
  static constexpr size_t ip = 5;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using V = typename R::vec;
    using T = typename R::T;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.3090169943749474241022934171828191L),
                s1 = T(0.9510565162951535721164393333793821L),
                c2 = T(-0.8090169943749474241022934171828191L),
                s2 = T(0.5877852522924731291687059546390728L);
    V p1, q1, p2, q2;
    const V a = c.first();
    c.pair(1, p1, q1);
    c.pair(2, p2, q2);
    c.sum(R::add(R::add(a, p1, vl), p2, vl));
    c.put(1, R::fma(R::fma(a, p1, c1, vl), p2, c2, vl), R::fma(R::mul(q1, s1, vl), q2, s2, vl));
    c.put(2, R::fma(R::fma(a, p1, c2, vl), p2, c1, vl), R::fms(R::mul(q1, s2, vl), q2, s1, vl));
    }
  };
struct real_radix7
  {
  static constexpr size_t ip = 7;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using V = typename R::vec;
    using T = typename R::T;
    const size_t vl = c.vl;
    constexpr T c1 = T(0.6234898018587335305250048840042398L),
                s1 = T(0.7818314824680298087084445266740578L),
                c2 = T(-0.2225209339563144042889025644967948L),
                s2 = T(0.9749279121818236070181316829939312L),
                c3 = T(-0.9009688679024191262361023195074451L),
                s3 = T(0.433883739117558120475768332848359L);
    V p1, q1, p2, q2, p3, q3;
    const V a = c.first();
    c.pair(1, p1, q1);
    c.pair(2, p2, q2);
    c.pair(3, p3, q3);
    c.sum(R::add(R::add(a, p1, vl), R::add(p2, p3, vl), vl));
    c.put(1, R::fma(R::fma(R::fma(a, p1, c1, vl), p2, c2, vl), p3, c3, vl),
        R::fma(R::fma(R::mul(q1, s1, vl), q2, s2, vl), q3, s3, vl));
    c.put(2, R::fma(R::fma(R::fma(a, p1, c2, vl), p2, c3, vl), p3, c1, vl),
        R::fms(R::fms(R::mul(q1, s2, vl), q2, s3, vl), q3, s1, vl));
    c.put(3, R::fma(R::fma(R::fma(a, p1, c3, vl), p2, c1, vl), p3, c2, vl),
        R::fma(R::fms(R::mul(q1, s3, vl), q2, s1, vl), q3, s2, vl));
    }
  };
template<typename T0>
struct real_radix_any  // any odd radix; cs: roots of order ip, tmp: room for ip-1 vectors
  {
  size_t ip;
  const T0 *cs;
  T0 *tmp;
  template<typename C>
  POCKETFFT_RVV_INLINE void run(const C &c) const
    {
    using R = typename C::R;
    using V = typename R::vec;
    const size_t vl = c.vl, h = ip / 2;
    const V a = c.first();
    V sum = a;
    for (size_t j = 1; j <= h;)  // in parts of 16, as in radix_any
      {
      V part = R::set(T0(0), vl);
      for (const size_t e = min_size(j + 15, h); j <= e; ++j)
        {
        V p, q;
        c.pair(j, p, q);
        R::store(tmp + (2 * j - 2) * vl, p, vl);
        R::store(tmp + (2 * j - 1) * vl, q, vl);
        part = R::add(part, p, vl);
        }
      sum = R::add(sum, part, vl);
      }
    c.sum(sum);
    for (size_t k = 1; k <= h;
         k += 2)  // two pairs of outputs per sweep over the sums and differences
      {
      const size_t l = (k < h) ? k + 1 : k;  // the last pair is computed twice when h is odd
      size_t jk = k, jl = l;
      V p = R::load(tmp, vl), q = R::load(tmp + vl, vl);
      V u = R::fma(a, p, cs[2 * jk], vl), v = R::mul(q, cs[2 * jk + 1], vl),
        s = R::fma(a, p, cs[2 * jl], vl), t = R::mul(q, cs[2 * jl + 1], vl);
      for (size_t j = 2; j <= h; ++j)
        {
        jk += k;
        if (jk >= ip) jk -= ip;
        jl += l;
        if (jl >= ip) jl -= ip;
        p = R::load(tmp + (2 * j - 2) * vl, vl);
        q = R::load(tmp + (2 * j - 1) * vl, vl);
        u = R::fma(u, p, cs[2 * jk], vl);
        v = R::fma(v, q, cs[2 * jk + 1], vl);
        s = R::fma(s, p, cs[2 * jl], vl);
        t = R::fma(t, q, cs[2 * jl + 1], vl);
        }
      c.put(k, u, v);
      if (l != k) c.put(l, s, t);
      }
    }
  };
// w: exp(2 pi i r*i/n) for the residues r = h+1 .. 2h; leg b of the table and block b > 0 belong to
// r = h+b
template<typename R_>
struct real_first_io  // x: legs m apart; q: element i of block b at b + (h+1)*i
  {
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  size_t vl, h, m;
  const T *x, *w;
  T *qr, *qi;
  POCKETFFT_RVV_INLINE V first() const { return R::load(x, vl); }
  POCKETFFT_RVV_INLINE void pair(size_t j, V &p, V &q) const
    {
    const V a = R::load(x + m * j, vl), b = R::load(x + m * (2 * h + 1 - j), vl);
    p = R::add(a, b, vl);
    q = R::sub(a, b, vl);
    }
  POCKETFFT_RVV_INLINE ptrdiff_t bs() const { return ptrdiff_t((h + 1) * sizeof(T)); }
  POCKETFFT_RVV_INLINE void sum(V a) const
    {
    R::store_strided(qr, bs(), a, vl);
    R::store_strided(qi, bs(), R::set(T(0), vl), vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t k, V u, V v) const
    {
    const size_t b = h + 1 - k;  // output ip-k = u + i*v
    const V c = R::load(w + (2 * ptrdiff_t(b) - 2) * twiddle_chunk<T>(), vl),
            d = R::load(w + (2 * ptrdiff_t(b) - 1) * twiddle_chunk<T>(), vl);
    R::store_strided(qr + b, bs(), R::fma(R::mul(u, c, vl), v, d, vl), vl);
    R::store_strided(qi + b, bs(), R::fms(R::mul(v, c, vl), u, d, vl), vl);
    }
  };
template<typename R_>
struct real_last_io  // p: element i of block b at b + (h+1)*i; x: legs m apart
  {
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  size_t vl, h, m;
  const T *pr, *pi, *w;
  T *x;
  POCKETFFT_RVV_INLINE ptrdiff_t bs() const { return ptrdiff_t((h + 1) * sizeof(T)); }
  POCKETFFT_RVV_INLINE V first() const { return R::load_strided(pr, bs(), vl); }
  POCKETFFT_RVV_INLINE void pair(size_t j, V &p, V &q) const
    {
    const size_t b = h + 1 - j;
    const V r = R::load_strided(pr + b, bs(), vl), s = R::load_strided(pi + b, bs(), vl);
    const V c = R::load(w + (2 * ptrdiff_t(b) - 2) * twiddle_chunk<T>(), vl),
            d = R::load(w + (2 * ptrdiff_t(b) - 1) * twiddle_chunk<T>(), vl);
    p = R::fms(R::mul(r, c, vl), s, d, vl);
    q = R::fma(R::mul(s, c, vl), r, d, vl);
    }
  POCKETFFT_RVV_INLINE void sum(V a) const { R::store(x, a, vl); }
  POCKETFFT_RVV_INLINE void put(size_t k, V u, V v) const
    {
    R::store(x + m * k, R::add(u, v, vl), vl);
    R::store(x + m * (2 * h + 1 - k), R::sub(u, v, vl), vl);
    }
  };
template<typename R, typename T0, typename BF>
POCKETFFT_RVV_INLINE void real_first_with(
    const BF bf, size_t m, const T0 *x, T0 *qr, T0 *qi, const twiddle_table<T0> &tw)
  {
  const size_t h = bf.ip / 2, C = size_t(twiddle_chunk<T0>());
  for (size_t i = 0; i < m; i += C)
    for (size_t l = 0, vl, cnt = min_size(C, m - i); l < cnt; l += vl)
      {
      vl = R::setvl(cnt - l);
      bf.run(real_first_io<R>{
          vl, h, m, x + i + l, tw.chunk(i) + l, qr + (h + 1) * (i + l), qi + (h + 1) * (i + l)});
      }
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void real_first(
    const BF bf, size_t m, const T0 *x, T0 *qr, T0 *qi, const twiddle_table<T0> tw)
  {
  if (one_register_tw<T0>(m))
    real_first_with<vector_ops<T0, 1>>(bf, m, x, qr, qi, tw);
  else
    real_first_with<vector_ops<T0, 2>>(bf, m, x, qr, qi, tw);
  }
template<typename R, typename T0, typename BF>
POCKETFFT_RVV_INLINE void real_last_with(
    const BF bf, size_t m, const T0 *pr, const T0 *pi, T0 *x, const twiddle_table<T0> &tw)
  {
  const size_t h = bf.ip / 2, C = size_t(twiddle_chunk<T0>());
  for (size_t i = 0; i < m; i += C)
    for (size_t l = 0, vl, cnt = min_size(C, m - i); l < cnt; l += vl)
      {
      vl = R::setvl(cnt - l);
      bf.run(real_last_io<R>{
          vl, h, m, pr + (h + 1) * (i + l), pi + (h + 1) * (i + l), tw.chunk(i) + l, x + i + l});
      }
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void real_last(
    const BF bf, size_t m, const T0 *pr, const T0 *pi, T0 *x, const twiddle_table<T0> tw)
  {
  if (one_register_tw<T0>(m))
    real_last_with<vector_ops<T0, 1>>(bf, m, pr, pi, x, tw);
  else
    real_last_with<vector_ops<T0, 2>>(bf, m, pr, pi, x, tw);
  }
// The same for rows. x: one row of leg 0, the other legs leg bytes further on, lanes ls bytes
// apart. q: one row of block 0 in scratch format, the other blocks blk elements further on.
template<typename R_, typename X>
struct real_rows_io
  {
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  size_t vl, h;
  X *x;
  ptrdiff_t leg, ls;
  twiddle_shared<T> w;
  typename std::conditional<std::is_const<X>::value, T, const T>::type *q;
  ptrdiff_t blk;
  POCKETFFT_RVV_INLINE X *row(size_t j) const { return bytes_after_v<T>(x, ptrdiff_t(j) * leg); }
  };
template<typename R_, bool one>
struct real_first_row : real_rows_io<R_, const typename R_::T>  // one: all factors are 1
  {
  using B = real_rows_io<R_, const typename R_::T>;
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  using B::blk;
  using B::h;
  using B::q;
  using B::vl;
  POCKETFFT_RVV_INLINE explicit real_first_row(const B &b) : B(b) {}
  POCKETFFT_RVV_INLINE V get(size_t j) const
    {
    return B::ls == ptrdiff_t(sizeof(T)) ? R::load(B::row(j), vl)
                                         : R::load_strided(B::row(j), B::ls, vl);
    }
  POCKETFFT_RVV_INLINE V first() const { return get(0); }
  POCKETFFT_RVV_INLINE void pair(size_t j, V &p, V &d) const
    {
    const V a = get(j), b = get(2 * h + 1 - j);
    p = R::add(a, b, vl);
    d = R::sub(a, b, vl);
    }
  POCKETFFT_RVV_INLINE void sum(V a) const
    {
    R::store(q, a, vl);
    R::store(q + vl, R::set(T(0), vl), vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t k, V u, V v) const
    {
    const size_t b = h + 1 - k;
    T *o = q + ptrdiff_t(b) * blk;
    if (one)
      {
      R::store(o, u, vl);
      R::store(o + vl, v, vl);
      return;
      }
    const T c = B::w.cos(ptrdiff_t(b)), d = B::w.sin(ptrdiff_t(b));
    R::store(o, R::fma(R::mul(u, c, vl), v, d, vl), vl);
    R::store(o + vl, R::fms(R::mul(v, c, vl), u, d, vl), vl);
    }
  };
template<typename R_, bool one>
struct real_last_row : real_rows_io<R_, typename R_::T>
  {
  using B = real_rows_io<R_, typename R_::T>;
  using R = R_;
  using V = typename R::vec;
  using T = typename R::T;
  using B::blk;
  using B::h;
  using B::q;
  using B::vl;
  POCKETFFT_RVV_INLINE explicit real_last_row(const B &b) : B(b) {}
  POCKETFFT_RVV_INLINE void set(size_t j, V a) const
    {
    if (B::ls == ptrdiff_t(sizeof(T)))
      R::store(B::row(j), a, vl);
    else
      R::store_strided(B::row(j), B::ls, a, vl);
    }
  POCKETFFT_RVV_INLINE V first() const { return R::load(q, vl); }
  POCKETFFT_RVV_INLINE void pair(size_t j, V &p, V &d) const
    {
    const size_t b = h + 1 - j;
    const T *o = q + ptrdiff_t(b) * blk;
    const V r = R::load(o, vl), s = R::load(o + vl, vl);
    if (one)
      {
      p = r;
      d = s;
      return;
      }
    const T c = B::w.cos(ptrdiff_t(b)), t = B::w.sin(ptrdiff_t(b));
    p = R::fms(R::mul(r, c, vl), s, t, vl);
    d = R::fma(R::mul(s, c, vl), r, t, vl);
    }
  POCKETFFT_RVV_INLINE void sum(V a) const { set(0, a); }
  POCKETFFT_RVV_INLINE void put(size_t k, V u, V v) const
    {
    set(k, R::add(u, v, vl));
    set(2 * h + 1 - k, R::sub(u, v, vl));
    }
  };
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void real_first_rows(const BF bf, size_t m, const T0 *x, ptrdiff_t is,
    ptrdiff_t ls, T0 *q, size_t lanes, const twiddle_table<T0> tw)
  {
  using R = vector_ops<T0, 1>;
  for (size_t i = 0; i < m; ++i, x = bytes_after_v<T0>(x, is), q += 2 * lanes)
    for (size_t l = 0, vl; l < lanes; l += vl)
      {
      vl = R::setvl(lanes - l);
      const real_rows_io<R, const T0> c{vl, bf.ip / 2, bytes_after_v<T0>(x, ptrdiff_t(l) * ls),
          ptrdiff_t(m) * is, ls, tw.at(i), q + 2 * l, ptrdiff_t(2 * m * lanes)};
      if (i == 0)
        bf.run(real_first_row<R, true>(c));
      else
        bf.run(real_first_row<R, false>(c));
      }
  }
template<typename T0, typename BF>
POCKETFFT_RVV_TARGET void real_last_rows(const BF bf, size_t m, const T0 *q,
    typename complex_plan<T0>::row_index k, T0 *x, ptrdiff_t os, ptrdiff_t ls, size_t lanes,
    const twiddle_table<T0> tw)
  {
  using R = vector_ops<T0, 1>;
  for (size_t i = 0; i < m; ++i, x = bytes_after_v<T0>(x, os), k.up())
    {
    const T0 *const row = q + 2 * k.row() * lanes;
    for (size_t l = 0, vl; l < lanes; l += vl)
      {
      vl = R::setvl(lanes - l);
      const real_rows_io<R, T0> c{vl, bf.ip / 2, bytes_after_v<T0>(x, ptrdiff_t(l) * ls),
          ptrdiff_t(m) * os, ls, tw.at(i), row + 2 * l, ptrdiff_t(2 * m * lanes)};
      if (i == 0)
        bf.run(real_last_row<R, true>(c));
      else
        bf.run(real_last_row<R, false>(c));
      }
    }
  }
#define POCKETFFT_RVV_FOR_REAL_RADIX(ip_, gen_, fn_, ...) \
  do                                                      \
    switch (ip_)                                          \
      {                                                   \
    case 3: fn_(real_radix3(), __VA_ARGS__); break;       \
    case 5: fn_(real_radix5(), __VA_ARGS__); break;       \
    case 7: fn_(real_radix7(), __VA_ARGS__); break;       \
    default: fn_(gen_, __VA_ARGS__);                      \
      }                                                   \
    while (0)
// (yr, yi)[k*ys] = (g*xr, gi*xi)[k*xs]
template<typename T0>
POCKETFFT_RVV_TARGET void copy_scaled(
    const T0 *xr, const T0 *xi, ptrdiff_t xs, T0 *yr, T0 *yi, ptrdiff_t ys, size_t cnt, T0 g, T0 gi)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t bx = xs * ptrdiff_t(sizeof(T0)), by = ys * ptrdiff_t(sizeof(T0));
  for (size_t k = 0, vl; k < cnt; k += vl)
    {
    vl = R::setvl(cnt - k);
    const auto a = R::mul(R::load_strided(xr + ptrdiff_t(k) * xs, bx, vl), g, vl),
               b = R::mul(R::load_strided(xi + ptrdiff_t(k) * xs, bx, vl), gi, vl);
    R::store_strided(yr + ptrdiff_t(k) * ys, by, a, vl);
    R::store_strided(yi + ptrdiff_t(k) * ys, by, b, vl);
    }
  }
template<typename T0>
class real_odd_plan
  {
  private:
  size_t n, ip, m, h, d;
  complex_plan<T0> c;  // h+1 transforms of length m
  arr<T0> w, cs;
  twiddle_table<T0> tw() const { return {w.data(), h}; }

  public:
  // n odd; p: its largest prime factor, or 1
  real_odd_plan(size_t length, size_t p)
      : n(length),
        ip(p),
        m(n / ip),
        h(ip / 2),
        d(scratch_distance<T0>((h + 1) * m)),
        c(m, h + 1),
        w(m > 1 ? twiddle_table<T0>::size(h, m) : 0),
        cs(ip > 7 ? 2 * ip : 0)
    {
    if (ip > 7) roots_of_unity(cs.data(), ip, ip - 1);  // as in POCKETFFT_RVV_FOR_REAL_RADIX
    if (m > 1) pass_twiddles(w.data(), n, h + 1, ip, m);
    }

  // ---- one line, n not prime. s: scratch_size() elements ----

  size_t scratch_size() const
    {
    return 4 * d + std::max(c.line_scratch(), 4 * h * lanes_per_register<T0>());
    }
  // interleaved result X[k] at x+2*k for 0 < k < n/2, X[0] (real) in x0
  void forward(const T0 *in, T0 *x, T0 &x0, T0 fct, bool cj, T0 *s) const
    {
    T0 *const b[2] = {s, s + 2 * d}, *tmp = s + 4 * d;
    const T0 gi = cj ? -fct : fct;
    const real_radix_any<T0> g{ip, cs.data(), tmp};
    POCKETFFT_RVV_FOR_REAL_RADIX(ip, g, real_first, m, in, s, s + d, tw());
    const T0 *z = b[c.transform_line({nullptr, s, s + d}, 1, nullptr, T0(1), true, b, d, tmp)];
    const ptrdiff_t zs = ptrdiff_t(h + 1), xs = ptrdiff_t(2 * ip);
    x0 = z[0] * fct;
    copy_scaled(z + zs, z + d + zs, zs, x + xs, x + xs + 1, xs, m / 2, fct, gi);
    for (size_t r = h + 1; r < ip; ++r)  // element j is X[r + ip*j]
      {
      const T0 *y = z + (r - h), *u = y + m / 2 * (h + 1);
      T0 *p = x + 2 * r, *q = x + 2 * (ip * (m - 1 - m / 2) + ip - r);
      copy_scaled(y, y + d, zs, p, p + 1, xs, m / 2, fct, gi);
      copy_scaled(
          u, u + d, zs, q, q + 1, -xs, m - m / 2, fct, -gi);  // beyond n/2: X[n-k] = conj X[k]
      }
    }
  // the unnormalized backward transform; x may overlap with out
  void backward(const T0 *x, T0 x0, T0 *out, T0 fct, bool cj, T0 *s) const
    {
    T0 *const b[2] = {s, s + 2 * d}, *tmp = s + 4 * d;
    const T0 f2 = 2 * fct;
    const ptrdiff_t xs = ptrdiff_t(2 * ip);
    s[0] = x0 * fct;
    s[d] = T0(0);
    const size_t L = h + 1;
    const ptrdiff_t ys = ptrdiff_t(L);
    copy_scaled(x + xs, x + xs + 1, xs, s + L, s + d + L, ys, m / 2, fct, cj ? -fct : fct);
    copy_scaled(x + ptrdiff_t(m / 2) * xs, x + ptrdiff_t(m / 2) * xs + 1, -xs, s + L * (m - m / 2),
        s + d + L * (m - m / 2), ys, m / 2, fct, cj ? fct : -fct);
    for (size_t r = h + 1; r < ip; ++r)
      {
      const T0 *p = x + 2 * r, *q = x + 2 * (ip * (m - 1 - m / 2) + ip - r);
      T0 *y = s + (r - h), *u = y + L * (m / 2);
      copy_scaled(p, p + 1, xs, y, y + d, ys, m / 2, f2, cj ? -f2 : f2);
      copy_scaled(q, q + 1, -xs, u, u + d, ys, m - m / 2, f2, cj ? f2 : -f2);
      }
    const T0 *z = b[c.transform_line({nullptr, s, s + d}, 1, nullptr, T0(1), false, b, d, tmp)];
    const real_radix_any<T0> g{ip, cs.data(), tmp};
    POCKETFFT_RVV_FOR_REAL_RADIX(ip, g, real_last, m, z, z + d, out, tw());
    }

  // ---- lines side by side, as in real_even_plan ----

  size_t row_count() const { return (h + 1) * m; }
  size_t rows_scratch(size_t lanes) const
    {
    return 2 * row_count() * lanes + std::max(c.line_scratch(), 2 * h * lanes_per_register<T0>());
    }

  private:
  // Element j of block b is X[r + ip*j], r = 0 or h+b, or the conjugate of X[n-r-ip*j]: what f(row
  // of X, row of scratch memory, sign) needs
  template<typename F>
  void each_row(size_t b, const F &f) const
    {
    const size_t r = b == 0 ? 0 : h + b;
    for (size_t j = 0; j < m; ++j)
      {
      const size_t k = r + ip * j;
      if (2 * k < n)
        f(k, j, false);
      else
        f(n - k, j, true);
      }
    }

  public:
  template<typename Sp>
  void forward_rows(const T0 *in, ptrdiff_t is, ptrdiff_t li, const Sp &sp, size_t lanes, T0 fct,
      bool cj, T0 *s) const
    {
    T0 *const tmp = s + 2 * row_count() * lanes;
    const real_radix_any<T0> g{ip, cs.data(), tmp};
    POCKETFFT_RVV_FOR_REAL_RADIX(ip, g, real_first_rows, m, in, is, li, s, lanes, tw());
    for (size_t b = 0; b <= h; ++b, s += 2 * m * lanes)
      {
      c.transform_rows_in_place(s, lanes, true, tmp);
      typename complex_plan<T0>::row_index a(c, 0);
      each_row(b,
          [&](size_t k, size_t, bool conj)
          {
            if ((b > 0) || !conj)
              write_complex_row(sp(k), s + 2 * a.row() * lanes, lanes, fct,
                  k == 0             ? T0(0)
                      : (conj != cj) ? -fct
                                     : fct);
            a.up();
          });
      }
    }
  template<typename Sp>
  void backward_rows(
      const Sp &sp, T0 *out, ptrdiff_t os, ptrdiff_t lo, size_t lanes, T0 fct, bool cj, T0 *s) const
    {
    T0 *const tmp = s + 2 * row_count() * lanes, *q = s;
    for (size_t b = 0; b <= h; ++b, q += 2 * m * lanes)
      {
      const T0 f = b == 0 ? fct : 2 * fct;
      each_row(b,
          [&](size_t k, size_t j, bool conj) {
            read_complex_row(sp(k), q + 2 * j * lanes, lanes, f,
                k == 0             ? T0(0)
                    : (conj != cj) ? -f
                                   : f);
          });
      c.transform_rows_in_place(q, lanes, false, tmp);
      }
    const real_radix_any<T0> g{ip, cs.data(), tmp};
    POCKETFFT_RVV_FOR_REAL_RADIX(ip, g, real_last_rows, m, s,
        typename complex_plan<T0>::row_index(c, 0), out, os, lo, lanes, tw());
    }
  };

#undef POCKETFFT_RVV_FOR_REAL_RADIX
// ---- end pocketfft_rvv/real_odd.h ----
  }  // namespace rvv

// declared here, defined later in pocketfft_hdronly.h
template<typename T>
class cndarr;
template<typename T>
class ndarr;
template<typename T0>
class pocketfft_c;
template<typename T0>
class pocketfft_r;
template<typename T0>
class T_dct1;
template<typename T0>
class T_dst1;
template<typename T0>
class T_dcst23;
template<typename T0>
class T_dcst4;
struct ExecC2C;
struct ExecDcst;
struct ExecHartley;
struct ExecFHT;
struct ExecR2R;

namespace rvv
  {
// ---- begin pocketfft_rvv/transforms.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: what the classes pocketfft_c and pocketfft_r use.

// ---- plans for the classes pocketfft_c and pocketfft_r ----

template<typename P>
class made_on_first_use  // built by the first thread that needs it
  {
  private:
  mutable std::atomic<P *> p;

  public:
  made_on_first_use() : p(nullptr) {}
  made_on_first_use(made_on_first_use &&o) noexcept : p(o.p.exchange(nullptr)) {}
  made_on_first_use &operator=(made_on_first_use &&o) noexcept
    {
    delete p.exchange(o.p.exchange(nullptr));
    return *this;
    }
  ~made_on_first_use() { delete p.load(); }
  template<typename Make>
  const P &get(const Make &make) const
    {
    P *q = p.load(std::memory_order_acquire);
    if (q == nullptr)
      {
      std::unique_ptr<P> f(make());
      if (p.compare_exchange_strong(q, f.get(), std::memory_order_acq_rel)) q = f.release();
      }
    return *q;
    }
  };
// The general templates are for types without an RVV version, such as long double.
template<typename T0>
struct complex_transform
  {
  explicit complex_transform(size_t) {}
  bool available() const { return false; }
  template<typename T>
  void exec(cmplx<T> *, T0, bool) const
    {
    }
  };
template<typename T0>
struct real_transform
  {
  explicit real_transform(size_t) {}
  bool available() const { return false; }
  template<typename T>
  void exec(T *, T0, bool) const
    {
    }
  };
template<typename T0>
class complex_transform_fp
  {
  private:
  size_t n;
  complex_line_plan<T0> one;
  made_on_first_use<complex_plan<T0>> many;

  public:
  explicit complex_transform_fp(size_t len) : n(len), one(enabled() ? n : 0) {}
  bool available() const { return !one.empty(); }  // false: use scalar code
  const complex_line_plan<T0> &line_plan() const { return one; }
  // lines side by side; null: do them one by one
  const complex_plan<T0> *rows_plan() const
    {
    if (one.rows_plan()) return one.rows_plan();
    return radices(n).top > tuning::max_lock_step_factor()
        ? nullptr
        : &many.get([this]() { return new complex_plan<T0>(n, 1, true); });
    }
  void exec(cmplx<T0> *c, T0 fct, bool fwd) const
    {
    if (n == 1)
      {
      c->r *= fct;
      c->i *= fct;
      return;
      }
    scratch_memory<T0> s;
    one.transform({&c->r, nullptr, nullptr}, &c->r, fct, fwd, s.get(one.scratch_size()));
    }
  };

// Lines one after the other must be transposed for passes in lock step, and the longer they are the
// better they fill vectors themselves: from how many lines of n real numbers on does lock step pay?
// 0: never
template<typename T0>
size_t min_lines_for_lock_step(size_t n, size_t longest)
  {
  const size_t v = lanes_per_register<T0>();
  if (n > longest) return 0;
  return std::max(tuning::min_lines(), n > tuning::registers_of_a_long_line() * v ? 2 * v : v);
  }

template<typename T0>
class real_transform_fp
  {
  private:
  size_t n;
  std::unique_ptr<real_even_plan<T0>> even;
  std::unique_ptr<real_odd_plan<T0>> odd;
  std::unique_ptr<prime_plan<T0>> prime;
  std::unique_ptr<complex_line_plan<T0>> full;  // at most one of them
  made_on_first_use<real_even_plan<T0>> even_rows;
  made_on_first_use<real_odd_plan<T0>> odd_rows;  // if that one cannot do rows
  bool few;  // up to 5 points, by formulas: vectors would hold one or two numbers

  static constexpr T0 c1()
    {
    return T0(0.3090169943749474241022934171828191L);
    }  // cos and sin of 2*pi/5 and 4*pi/5
  static constexpr T0 s1() { return T0(0.9510565162951535721164393333793821L); }
  static constexpr T0 c2() { return T0(-0.8090169943749474241022934171828191L); }
  static constexpr T0 s2() { return T0(0.5877852522924731291687059546390728L); }
  static constexpr T0 s3() { return T0(0.8660254037844386467637231707529362L); }  // sin(2*pi/3)
  void few_forward(const T0 *in, T0 *x, T0 &x0, T0 &xm, T0 f, bool cj) const
    {
    const T0 g = cj ? -f : f, a = in[0], b = n > 1 ? in[1] : T0(0), c = n > 2 ? in[2] : T0(0),
             d = n > 3 ? in[3] : T0(0), e = n > 4 ? in[4] : T0(0);
    if (n == 1)
      x0 = a * f;
    else if (n == 2)
      {
      x0 = (a + b) * f;
      xm = (a - b) * f;
      }
    else if (n == 3)
      {
      const T0 p = b + c;
      x0 = (a + p) * f;
      x[2] = (a - T0(0.5) * p) * f;
      x[3] = s3() * (c - b) * g;
      }
    else if (n == 4)
      {
      const T0 p = a + c, q = b + d;
      x0 = (p + q) * f;
      xm = (p - q) * f;
      x[2] = (a - c) * f;
      x[3] = (d - b) * g;
      }
    else
      {
      const T0 p = b + e, q = c + d, u = e - b, v = d - c;
      x0 = (a + p + q) * f;
      x[2] = (a + c1() * p + c2() * q) * f;
      x[3] = (s1() * u + s2() * v) * g;
      x[4] = (a + c2() * p + c1() * q) * f;
      x[5] = (s2() * u - s1() * v) * g;
      }
    }
  void few_backward(const T0 *x, T0 x0, T0 xm, T0 *out, T0 f, bool cj) const
    {
    const T0 r = n > 2 ? 2 * x[2] : T0(0), i = n > 2 ? (cj ? -2 : 2) * x[3] : T0(0);
    if (n == 1)
      out[0] = x0 * f;
    else if (n == 2)
      {
      out[0] = (x0 + xm) * f;
      out[1] = (x0 - xm) * f;
      }
    else if (n == 3)
      {
      const T0 p = x0 - T0(0.5) * r, q = s3() * i;
      out[0] = (x0 + r) * f;
      out[1] = (p - q) * f;
      out[2] = (p + q) * f;
      }
    else if (n == 4)
      {
      const T0 p = x0 + xm, q = x0 - xm;
      out[0] = (p + r) * f;
      out[1] = (q - i) * f;
      out[2] = (p - r) * f;
      out[3] = (q + i) * f;
      }
    else
      {
      const T0 r2 = 2 * x[4], i2 = (cj ? -2 : 2) * x[5];
      const T0 p = x0 + c1() * r + c2() * r2, u = s1() * i + s2() * i2,
               q = x0 + c2() * r + c1() * r2, v = s2() * i - s1() * i2;
      out[0] = (x0 + r + r2) * f;
      out[1] = (p - u) * f;
      out[2] = (q - v) * f;
      out[3] = (q + v) * f;
      out[4] = (p + u) * f;
      }
    }

  public:
  explicit real_transform_fp(size_t len) : n(len), few(enabled() && (len <= 5))
    {
    if (few || !enabled()) return;
    if ((n & 1) == 0)
      {
      even.reset(new real_even_plan<T0>(n, true));
      return;
      }
    const radices f(n);
    const size_t p = f.f[0];  // the largest prime factor
    // up to 11, a butterfly of the complex transform is faster than the sums
    if ((p == n) && (n <= tuning::max_prime_real()))
      {
      if (f.top == 0)
        full.reset(new complex_line_plan<T0>(n));
      else
        prime.reset(new prime_plan<T0>(n));
      return;
      }
    // a radix costs half as much in the real pass as in a complex transform
    const size_t conv = f.top == 0
        ? 0
        : bluestein_plan<T0>::conv_length(n,
              p == n ? std::numeric_limits<double>::max()
                     : double(n) * tuning::real_pass_cost(p) +
                      complex_plan<T0>::line_cost(n / p, radices(n / p), (p + 1) / 2));
    if (conv == 0)
      odd.reset(new real_odd_plan<T0>(n, p));
    else
      full.reset(new complex_line_plan<T0>(n, conv));
    }
  bool available() const { return few || even || odd || prime || full; }  // false: use scalar code
  // see there; the sums of a prime length fill the vectors with one line
  size_t min_lines(size_t longest) const
    {
    return prime ? 0 : min_lines_for_lock_step<T0>(n, longest);
    }
  // f(plan) with the plan that does lines side by side; false: there is none
  template<typename F>
  bool with_rows_plan(const F &f) const
    {
    const radices r(n);
    if (r.top > tuning::max_lock_step_factor()) return false;
    if (n & 1)
      f(odd ? *odd : odd_rows.get([&]() { return new real_odd_plan<T0>(n, r.f[0]); }));
    else
      f((even && even->rows_plan())
              ? *even
              : even_rows.get([this]() { return new real_even_plan<T0>(n, false); }));
    return true;
    }
  // Single lines, between consecutive real numbers and an interleaved spectrum without its real
  // elements: X[k] at x+2*k for 0 < k < n/2, X[0] in x0, X[n/2] of an even length in xm. x and the
  // real numbers may overlap.
  size_t scratch_size() const
    {
    return few  ? 1
        : even  ? even->scratch_size()
        : odd   ? odd->scratch_size()
        : prime ? prime->scratch_size()
                : full->scratch_size();
    }
  void forward(const T0 *in, T0 *x, T0 &x0, T0 &xm, T0 fct, bool cj, T0 *s) const
    {
    if (few)
      {
      few_forward(in, x, x0, xm, fct, cj);
      return;
      }
    if (even)
      {
      even->forward(in, x, x0, xm, fct, cj, s);
      return;
      }
    if (odd)
      {
      odd->forward(in, x, x0, fct, cj, s);
      return;
      }
    if (prime)
      {
      prime->forward(in, x, x0, fct, cj, s);
      return;
      }
    T0 *si = s + full->im_distance();
    for (size_t k = 0; k < n; ++k)
      {
      s[k] = in[k];
      si[k] = T0(0);
      }
    const T0 *z = full->transform({nullptr, s, si}, nullptr, T0(1), !cj, s),
             *zi = z + full->im_distance();
    x0 = z[0] * fct;
    for (size_t k = 1; 2 * k < n; ++k)
      {
      x[2 * k] = z[k] * fct;
      x[2 * k + 1] = zi[k] * fct;
      }
    }
  void backward(const T0 *x, T0 x0, T0 xm, T0 *out, T0 fct, bool cj, T0 *s) const
    {
    if (few)
      {
      few_backward(x, x0, xm, out, fct, cj);
      return;
      }
    if (even)
      {
      even->backward(x, x0, xm, out, fct, cj, s);
      return;
      }
    if (odd)
      {
      odd->backward(x, x0, out, fct, cj, s);
      return;
      }
    if (prime)
      {
      prime->backward(x, x0, out, fct, cj, s);
      return;
      }
    T0 *si = s + full->im_distance();
    s[0] = x0;
    si[0] = T0(0);
    for (size_t k = 1; 2 * k < n; ++k)
      {
      s[k] = s[n - k] = x[2 * k];
      si[k] = x[2 * k + 1];
      si[n - k] = -x[2 * k + 1];
      }
    const T0 *z = full->transform({nullptr, s, si}, nullptr, T0(1), cj, s);
    for (size_t k = 0; k < n; ++k)
      out[k] = z[k] * fct;
    }
  // FFTPACK's order: X[0], re X[1], im X[1], re X[2], ..., in place
  void exec(T0 *c, T0 fct, bool r2hc) const
    {
    scratch_memory<T0> mem;
    T0 *const s = mem.get(scratch_size());
    T0 xm = T0(0);
    if (r2hc)
      {
      T0 x0;
      forward(c, c - 1, x0, xm, fct, false, s);
      c[0] = x0;
      if ((n & 1) == 0) c[n - 1] = xm;
      }
    else
      backward(c - 1, c[0], ((n & 1) == 0) ? c[n - 1] : T0(0), c, fct, false, s);
    }
  };

template<>
struct complex_transform<double> : complex_transform_fp<double>
  {
  using complex_transform_fp<double>::complex_transform_fp;
  };
template<>
struct complex_transform<float> : complex_transform_fp<float>
  {
  using complex_transform_fp<float>::complex_transform_fp;
  };
template<>
struct real_transform<double> : real_transform_fp<double>
  {
  using real_transform_fp<double>::real_transform_fp;
  };
template<>
struct real_transform<float> : real_transform_fp<float>
  {
  using real_transform_fp<float>::real_transform_fp;
  };
// ---- end pocketfft_rvv/transforms.h ----
// ---- begin pocketfft_rvv/arrays.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the lines of an array: which ones together, by which thread, from where
// to where.

// cnt lines of n elements of E numbers, st bytes from element to element, ls from line to line <->
// consecutive elements, d numbers from line to line. One vector of each line in turn, because
// neighbouring lines share their cache lines.
template<size_t E, typename T0>
POCKETFFT_RVV_TARGET void gather_lines(
    T0 *buf, size_t d, const T0 *p, ptrdiff_t st, ptrdiff_t ls, size_t n, size_t cnt)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < n;
       k += vl, buf += E * vl, p = bytes_after_v<T0>(p, ptrdiff_t(vl) * st))
    {
    vl = R::setvl(n - k);
    const T0 *a = p;
    T0 *o = buf;
    for (size_t q = 0; q < cnt; ++q, a = bytes_after_v<T0>(a, ls), o += d)
      if (E == 1)
        R::store(o, R::load_strided(a, st, vl), vl);
      else
        R::store_interleaved(o, R::load_strided(a, st, vl), R::load_strided(a + 1, st, vl), vl);
    }
  }
template<size_t E, typename T0>
POCKETFFT_RVV_TARGET void scatter_lines(
    T0 *p, ptrdiff_t st, ptrdiff_t ls, const T0 *buf, size_t d, size_t n, size_t cnt)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < n;
       k += vl, buf += E * vl, p = bytes_after_v<T0>(p, ptrdiff_t(vl) * st))
    {
    vl = R::setvl(n - k);
    T0 *a = p;
    const T0 *o = buf;
    for (size_t q = 0; q < cnt; ++q, a = bytes_after_v<T0>(a, ls), o += d)
      {
      if (E == 1)
        {
        R::store_strided(a, st, R::load(o, vl), vl);
        continue;
        }
      const auto v = R::load_interleaved(o, vl);
      R::store_strided(a, st, R::get0(v), vl);
      R::store_strided(a + 1, st, R::get1(v), vl);
      }
    }
  }

// ---- lines of an array ----

inline bool all_multiples_of(size_t unit, std::initializer_list<ptrdiff_t> v)
  {
  for (auto x : v)
    if (x % ptrdiff_t(unit) != 0) return false;
  return true;
  }

// Lines in memory: elements of E numbers (1 real, 2 complex), n per line; st bytes from element to
// element, ls from line to line.
template<typename T0, size_t E>
struct array_lines
  {
  void *p;
  ptrdiff_t st, ls;
  size_t n;
  bool ok;  // all addresses are multiples of sizeof(T0)
  static constexpr ptrdiff_t el = ptrdiff_t(E * sizeof(T0));
  bool consecutive() const { return ok && (st == el); }
  T0 *address(size_t l) const { return bytes_after<T0>(p, ptrdiff_t(l) * ls); }
  // complex<float> at multiples of 8 bytes, which is the rule: each number can be moved as one
  // element of 64 bits
  bool in_one_piece() const
    {
    return ok && (E == 2) && (el == 8) &&
        all_multiples_of(8, {st, ls, ptrdiff_t(reinterpret_cast<uintptr_t>(p) % 8)});
    }
  // cnt lines from l on <-> consecutive elements, line by line d numbers apart
  void gather(T0 *buf, size_t d, size_t l, size_t cnt) const
    {
    if (in_one_piece())
      {
      gather_lines<1>(bytes_after<double>(buf, 0), d / 2,
          bytes_after<const double>(p, ptrdiff_t(l) * ls), st, ls, n, cnt);
      return;
      }
    if (ok)
      {
      gather_lines<E>(buf, d, address(l), st, ls, n, cnt);
      return;
      }
    for (size_t q = 0; q < cnt; ++q)
      for (size_t k = 0; k < n; ++k)
        std::memcpy(static_cast<void *>(buf + q * d + E * k),
            bytes_after<char>(p, ptrdiff_t(l + q) * ls + ptrdiff_t(k) * st), size_t(el));
    }
  void scatter(const T0 *buf, size_t d, size_t l, size_t cnt) const
    {
    if (in_one_piece())
      {
      scatter_lines<1>(bytes_after<double>(p, ptrdiff_t(l) * ls), st, ls,
          bytes_after<const double>(buf, 0), d / 2, n, cnt);
      return;
      }
    if (ok)
      {
      scatter_lines<E>(address(l), st, ls, buf, d, n, cnt);
      return;
      }
    for (size_t q = 0; q < cnt; ++q)
      for (size_t k = 0; k < n; ++k)
        std::memcpy(bytes_after<char>(p, ptrdiff_t(l + q) * ls + ptrdiff_t(k) * st),
            static_cast<const void *>(buf + q * d + E * k), size_t(el));
    }
  };

// ---- multi-dimensional arrays ----

// The lines of an array pair along one axis, as groups of lines at a constant distance from each
// other. How a group is transformed should not depend on the number of threads, or the last bits of
// the result would: the groups are the same for all threads, and a thread that has only a part of
// one knows how large the whole is.
class line_groups
  {
  private:
  struct dim
    {
    size_t n;
    ptrdiff_t i, o;
    size_t pos;
    };
  std::vector<dim> dims;  // the other axes, the one with the smallest strides last
  size_t rem;
  bool parts;  // this thread's lines are less than a vector: groups of its own

  static size_t mag(ptrdiff_t s) { return size_t(s < 0 ? -s : s); }
  static bool smaller(const dim &a, const dim &b)
    {
    return (mag(a.o) != mag(b.o)) ? mag(a.o) < mag(b.o) : mag(a.i) < mag(b.i);
    }

  public:
  ptrdiff_t li, lo;   // distance between the lines of a group (bytes)
  ptrdiff_t oi, oo;   // current group: offset of its first line
  size_t cnt, whole;  // the number of its lines, and of those of the whole group

  template<typename Ain, typename Aout>
  line_groups(const Ain &in, const Aout &out, size_t axis)
      : rem(1), parts(false), oi(0), oo(0), cnt(0), whole(0)
    {
    dims.reserve(in.ndim());
    for (size_t a = 0; a < in.ndim(); ++a)
      if ((a != axis) && (in.shape(a) > 1))
        {
        dims.push_back({in.shape(a), in.stride(a), out.stride(a), 0});
        rem *= in.shape(a);
        }
    for (size_t k = 1; k < dims.size(); ++k)
      for (size_t j = k; (j > 0) && smaller(dims[j - 1], dims[j]); --j)
        std::swap(dims[j - 1], dims[j]);
    for (size_t k = dims.size(); k-- > 1;)  // merge axes that continue each other
      if ((dims[k - 1].i == ptrdiff_t(dims[k].n) * dims[k].i) &&
          (dims[k - 1].o == ptrdiff_t(dims[k].n) * dims[k].o))
        {
        dims[k - 1] = {dims[k - 1].n * dims[k].n, dims[k].i, dims[k].o, 0};
        dims.erase(dims.begin() + ptrdiff_t(k));
        }
    if (dims.empty()) dims.push_back({1, 0, 0, 0});
    li = dims.back().i;
    lo = dims.back().o;
    }
  size_t inner() const { return dims.back().n; }  // the lines that groups are cut from
  // take this thread's share, in units of so many lines of a group (or what is left at the end);
  // false: there are not enough for all
  bool share(size_t unit)
    {
    const size_t nshares = threading::num_threads(), me = threading::thread_id();
    if (nshares < 2) return true;
    const size_t per = (inner() + unit - 1) / unit, units = rem / inner() * per,
                 a = units * me / nshares, b = units * (me + 1) / nshares;
    if ((units < nshares) && (unit > 1)) return false;
    size_t first = a / per * inner() + a % per * unit;
    rem = b / per * inner() + b % per * unit - first;
    for (size_t k = dims.size(); k-- > 0;)
      {
      dim &d(dims[k]);
      d.pos = first % d.n;
      first /= d.n;
      oi += ptrdiff_t(d.pos) * d.i;
      oo += ptrdiff_t(d.pos) * d.o;
      }
    return true;
    }
  size_t per_thread() const
    {
    return (rem + threading::num_threads() - 1) / threading::num_threads();
    }  // before share()
  void share_lines()
    {
    parts = true;
    share(1);
    }
  // the next group of at most limit lines
  bool next(size_t limit)
    {
    dim *d = &dims.back();
    d->pos += cnt;
    oi += ptrdiff_t(cnt) * li;
    oo += ptrdiff_t(cnt) * lo;
    rem -= cnt;
    if (rem == 0) return false;
    for (; d->pos == d->n; --d)
      {
      oi += d[-1].i - ptrdiff_t(d->pos) * d->i;
      oo += d[-1].o - ptrdiff_t(d->pos) * d->o;
      d->pos = 0;
      ++d[-1].pos;
      }
    const size_t q = dims.back().pos, p = q % limit;
    whole = std::min(limit, inner() - (q - p));
    cnt = std::min(rem, parts ? std::min(limit, inner() - q) : whole - p);
    if (parts) whole = inner();
    return true;
    }
  };

// The number of lines in a group, if their transform needs `rows` rows of complex numbers in
// scratch memory. adjacent: the lines lie side by side, as columns do. Then a group fills whole
// cache lines and so much of a row that a page or a cache line is visited only once. Otherwise: 0
// if there is not enough room for one vector of lines.
template<typename T0>
size_t group_size(size_t rows, bool adjacent)
  {
  const size_t v = lanes_per_register<T0>(), number_bytes = 2 * sizeof(T0);
  const size_t widest = adjacent && (rows > tuning::max_rows_of_narrow_group())
      ? POCKETFFT_RVV_GROUP_BYTES
      : tuning::narrow_bytes();
  const size_t room = adjacent
      ? std::max(tuning::cache_line_bytes(), tuning::max_group_bytes_columns() / rows)
      : tuning::max_group_bytes_lines() / rows;
  const size_t lines = std::min(widest, room) / number_bytes / v * v;
  if (lines > 0) return lines;
  return adjacent || (room >= v * number_bytes) ? v : 0;
  }

// f(a, b) for the lines from first to end: from a to b, both consecutive. Lines that are not go
// through buffers, so many at a time that neighbours share the cache lines they come from or go to.
template<typename T0>
struct line_buffers
  {
  arr<T0> in, out;
  };
template<typename T0, size_t E, size_t F, typename Func>
void one_by_one(const array_lines<T0, E> &x, const array_lines<T0, F> &y, size_t first, size_t end,
    line_buffers<T0> &buf, const Func &f)
  {
  const bool cx = x.consecutive(), cy = y.consecutive();
  const size_t dx = scratch_distance<T0>(E * x.n), dy = scratch_distance<T0>(F * y.n);
  const size_t many = (x.ls == x.el) || (y.ls == y.el)
      ? tuning::cache_line_bytes() / sizeof(T0) / std::min(E, F)
      : 1;
  if (!cx && buf.in.size() == 0) buf.in.resize(many * dx);
  if (!cy && buf.out.size() == 0) buf.out.resize(many * dy);
  for (size_t l = first, cnt; l < end; l += cnt)
    {
    cnt = std::min(many, end - l);
    if (!cx) x.gather(buf.in.data(), dx, l, cnt);
    for (size_t q = 0; q < cnt; ++q)
      f(cx ? x.address(l + q) : buf.in.data() + q * dx,
          cy ? y.address(l + q) : buf.out.data() + q * dy);
    if (!cy) y.scatter(buf.out.data(), dy, l, cnt);
    }
  }
// An array pair and the groups of its lines along one axis, at most `most` lines each.
template<typename T0, size_t E, size_t F>
class line_pair
  {
  private:
  char *pi, *po;
  ptrdiff_t si, so;
  size_t n, m;
  line_groups g;
  bool side, alone, slow;  // slow: scalar code has a part in the transform of a single line
  size_t many;  // from how many lines one after the other on they are transposed; 0: never

  static ptrdiff_t rest(const void *p)
    {
    return ptrdiff_t(reinterpret_cast<uintptr_t>(p) % sizeof(T0));
    }
  // Lines side by side are ready for passes in lock step, but have to fill more than half a vector.
  // Lines one after the other must be transposed on both sides, which pays from a certain number
  // on, and if they are long and not slow only with well filled vectors.
  bool lock_step(size_t lines) const
    {
    const size_t v = lanes_per_register<T0>(), lanes = (lines + v - 1) / v * v;
    return !alone &&
        (side ? 2 * lines > v
              : (many != 0) && (lines >= many) &&
                    (slow || (std::max(n, m) <= 8 * v) || (4 * lines > 3 * lanes)));
    }

  public:
  const size_t most;
  // rows: of complex numbers in scratch memory; many_: see above, but at least a vector
  template<typename Ain, typename Aout>
  line_pair(const Ain &in, Aout &out, size_t axis, size_t rows, size_t many_, bool slow_ = false)
      : pi(reinterpret_cast<char *>(in.address())),
        po(reinterpret_cast<char *>(out.address())),
        si(in.stride(axis)),
        so(out.stride(axis)),
        n(in.shape(axis)),
        m(out.shape(axis)),
        g(in, out, axis),
        side((g.li == ptrdiff_t(E * sizeof(T0))) && (g.lo == ptrdiff_t(F * sizeof(T0)))),
        alone(false),
        slow(slow_),
        many(0),
        most(std::max<size_t>(tuning::cache_line_bytes() / sizeof(T0) / std::min(E, F),
            group_size<T0>(rows, side)))  // neighbours share cache lines, see one_by_one
    {
    if ((many_ != 0) && (group_size<T0>(rows, side) >= lanes_per_register<T0>()))
      many = std::max(many_, lanes_per_register<T0>());
    // With fewer vectors of lines than threads all of them get lines: more than half a vector is
    // transformed in lock step, others by themselves.
    if (!g.share(lock_step(std::min(most, g.inner())) ? lanes_per_register<T0>() : 1))
      {
      if (side && (2 * g.per_thread() > lanes_per_register<T0>()))
        g.share_lines();
      else
        {
        alone = true;
        g.share(1);
        }
      }
    }
  bool next() { return g.next(most); }
  size_t cnt() const { return g.cnt; }
  bool adjacent() const { return side; }
  array_lines<T0, E> in() const
    {
    return {pi + g.oi, si, g.li, n, all_multiples_of(sizeof(T0), {si, g.li, rest(pi + g.oi)})};
    }
  array_lines<T0, F> out() const
    {
    return {po + g.oo, so, g.lo, m, all_multiples_of(sizeof(T0), {so, g.lo, rest(po + g.oo)})};
    }
  bool together(size_t min_lines = 1) const
    {
    return (g.whole >= min_lines) && lock_step(g.whole) && in().ok && out().ok;
    }
  // the same for all groups, before the first next()
  template<typename Ain, typename Aout>
  bool all_together(const Ain &x, const Aout &y) const
    {
    bool ok = all_multiples_of(sizeof(T0), {rest(pi), rest(po)});
    for (size_t k = 0; k < x.ndim(); ++k)
      ok = ok && all_multiples_of(sizeof(T0), {x.stride(k), y.stride(k)});
    return ok && lock_step(std::min(most, g.inner()));
    }
  };
// ---- end pocketfft_rvv/arrays.h ----
// ---- begin pocketfft_rvv/nd_complex.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: complex transforms, and transforms between real and complex numbers,
// along one axis of an array.

template<typename T0>
void c2c_lines(const cndarr<cmplx<T0>> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_c<T0> &plan, T0 fct, bool fwd)
  {
  const complex_transform<T0> &v(plan.rvv_plan());
  const complex_line_plan<T0> &c(v.line_plan());
  const size_t n = in.shape(axis), VL = lanes_per_register<T0>();
  scratch_memory<T0> mem;
  line_buffers<T0> buf;
  line_pair<T0, 2, 2> a(in, out, axis, n, n < tuning::registers_of_a_long_line() * VL ? 2 * VL : 0);
  while (a.next())
    {
    const array_lines<T0, 2> x(a.in()), y(a.out());
    const size_t cnt = a.cnt();
    const complex_plan<T0> *r = a.together() ? v.rows_plan() : nullptr;
    if (r != nullptr)
      {
      T0 *const s = mem.get(r->rows_scratch(a.most));
      const T0 *p = x.address(0);
      T0 *q = y.address(0);
      if (a.adjacent())
        {
        r->transform_rows(
            p, x.st / ptrdiff_t(sizeof(T0)), q, y.st / ptrdiff_t(sizeof(T0)), cnt, fct, fwd, s);
        continue;
        }
      for (size_t m = 0; m < n; ++m)
        gather_row(s + 2 * m * cnt, bytes_after<T0>(p, ptrdiff_t(m) * x.st),
            bytes_after<T0>(p, ptrdiff_t(m) * x.st) + 1, x.ls, cnt);
      r->transform_rows_in_place(s, cnt, fwd, s + 2 * n * cnt);
      typename complex_plan<T0>::row_index k(*r, 0);
      for (size_t m = 0; m < n; ++m, k.up())
        write_complex_row(complex_row<T0>{bytes_after<T0>(q, ptrdiff_t(m) * y.st), y.ls},
            s + 2 * k.row() * cnt, cnt, fct, fct);
      continue;
      }
    T0 *const s = mem.get(c.scratch_size());
    one_by_one(x, y, 0, cnt, buf,
        [&](const T0 *p, T0 *q) { c.transform({p, nullptr, nullptr}, q, fct, fwd, s); });
    }
  }
// what the generic functions below do with a plan for lines side by side (a lambda cannot be
// generic in C++11)
template<typename T0>
struct r2c_rows
  {
  const array_lines<T0, 1> &x;
  const array_lines<T0, 2> &y;
  size_t cnt, most;
  T0 fct;
  bool cj;
  scratch_memory<T0> &mem;
  template<typename P>
  void operator()(const P &p) const
    {
    p.forward_rows(x.address(0), x.st, x.ls, complex_rows<T0>{y.address(0), y.st, y.ls}, cnt, fct,
        cj, mem.get(p.rows_scratch(most)));
    }
  };
template<typename T0>
struct c2r_rows
  {
  const array_lines<T0, 2> &x;
  const array_lines<T0, 1> &y;
  size_t cnt, most;
  T0 fct;
  bool cj;
  scratch_memory<T0> &mem;
  template<typename P>
  void operator()(const P &p) const
    {
    p.backward_rows(complex_rows<const T0>{x.address(0), x.st, x.ls}, y.address(0), y.st, y.ls, cnt,
        fct, cj, mem.get(p.rows_scratch(most)));
    }
  };
// real -> complex (fwd: exp(-...)) along one axis
template<typename T0>
void r2c_lines(const cndarr<T0> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  const real_transform<T0> &v(plan.rvv_plan());
  const size_t n = in.shape(axis), h = n / 2;
  scratch_memory<T0> mem;
  line_buffers<T0> buf;
  line_pair<T0, 1, 2> a(in, out, axis, h + 1, v.min_lines(tuning::max_real_length<T0>()));
  while (a.next())
    {
    const array_lines<T0, 1> x(a.in());
    const array_lines<T0, 2> y(a.out());
    const size_t cnt = a.cnt();
    if (a.together((n & 1) != 0 ? 4 : 1) &&
        v.with_rows_plan(r2c_rows<T0>{x, y, cnt, a.most, fct, !fwd, mem}))
      continue;
    T0 *const s = mem.get(v.scratch_size());
    one_by_one(x, y, 0, cnt, buf,
        [&](const T0 *p, T0 *q)
        {
          T0 x0, xm = T0(0);
          v.forward(p, q, x0, xm, fct, !fwd, s);
          q[0] = x0;
          q[1] = T0(0);
          if ((n & 1) == 0)
            {
            q[2 * h] = xm;
            q[2 * h + 1] = T0(0);
            }
        });
    }
  }
template<typename T0>
void c2r_lines(const cndarr<cmplx<T0>> &in, ndarr<T0> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  const real_transform<T0> &v(plan.rvv_plan());
  const size_t n = out.shape(axis), h = n / 2;
  scratch_memory<T0> mem;
  line_buffers<T0> buf;
  line_pair<T0, 2, 1> a(in, out, axis, h + 1, v.min_lines(tuning::max_real_length<T0>()));
  while (a.next())
    {
    const array_lines<T0, 2> x(a.in());
    const array_lines<T0, 1> y(a.out());
    const size_t cnt = a.cnt();
    if (a.together((n & 1) != 0 ? 4 : 1) &&
        v.with_rows_plan(c2r_rows<T0>{x, y, cnt, a.most, fct, fwd, mem}))
      continue;
    T0 *const s = mem.get(v.scratch_size());
    one_by_one(x, y, 0, cnt, buf, [&](const T0 *p, T0 *q)
        { v.backward(p, p[0], ((n & 1) == 0) ? p[2 * h] : T0(0), q, fct, fwd, s); });
    }
  }
// ---- end pocketfft_rvv/nd_complex.h ----
// ---- begin pocketfft_rvv/nd_real.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: transforms with real results along one axis: cosine, sine, Hartley,
// FFTPACK's order.

// ---- transforms with real results: lines side by side ----

// q[l*lq] = g*p[l*lp] (distances in bytes)
template<typename T0>
POCKETFFT_RVV_TARGET void copy_row(T0 *q, ptrdiff_t lq, const T0 *p, ptrdiff_t lp, size_t cnt, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using D = real_row_pair<T0>;
  for (size_t l = 0, vl; l < cnt; l += vl)
    {
    vl = R::setvl(cnt - l);
    typename R::vec v = D::template ld<R>(p, ptrdiff_t(l), lp, vl);
    if (g != T0(1)) v = R::mul(v, g, vl);
    D::template sto<R>(q, ptrdiff_t(l), lq, v, vl);
    }
  }
// A group of lines and what each of the jobs below needs. They are called with a plan for lines
// side by side, see real_transform_fp::rows.
template<typename T0>
struct real_group
  {
  const array_lines<T0, 1> &x, &y;
  size_t cnt, most;
  scratch_memory<T0> &mem, &tmp;
  T0 fct;
  static constexpr ptrdiff_t T = sizeof(T0);
  T0 *in(size_t k) const { return bytes_after<T0>(x.p, ptrdiff_t(k) * x.st); }
  T0 *out(size_t k) const { return bytes_after<T0>(y.p, ptrdiff_t(k) * y.st); }
  // rows of the lines in another order
  T0 *row_memory(size_t n) const { return tmp.get(n * most); }
  void put(T0 *b, size_t j, size_t k, T0 g) const { copy_row(b + j * cnt, T, in(k), x.ls, cnt, g); }
  // the transform of n such rows; sp(k): where row k of the spectrum goes
  template<typename P, typename Sp>
  void forward(const P &p, const T0 *b, const Sp &sp, T0 f) const
    {
    p.forward_rows(b, ptrdiff_t(cnt) * T, T, sp, cnt, f, false, mem.get(p.rows_scratch(most)));
    }
  };
// Types 2 and 3. The line x = (x0, x1, x2, ...) reordered to (x0, x2, ..., x3, x1) has a spectrum V
// with 2 (x cos)[k] - 2i (x cos)[n-k] = exp(-pi i k/2n) V[k]. The sine transform is the cosine
// transform of x0, -x1, x2, -x3, ... in reverse order. Type 3 is type 2 backwards. w: cos(pi
// (i+1)/2n) for 0 <= i < n; c0: factor of element 0 of the spectrum
template<typename T0>
struct dct23_job
  {
  const real_group<T0> &g;
  int type;
  bool cosine;
  const T0 *w;
  T0 c0;
  template<typename P>
  void operator()(const P &p) const
    {
    const size_t n = g.x.n, h = (n + 1) / 2;
    const T0 odd = cosine ? T0(1) : T0(-1);
    T0 *const b = g.row_memory(n);
    const array_lines<T0, 1> &o = type == 2 ? g.y : g.x;  // where the spectrum is
    const auto sp = [&](size_t k) -> real_row_pair<T0>
    {
      const auto row = [&](size_t j)
      { return bytes_after<T0>(o.p, ptrdiff_t(cosine ? j : n - 1 - j) * o.st); };
      if (k == 0) return {row(0), row(0), o.ls, c0, T0(0), T0(0), T0(0)};
      return {row(k), row(n - k), o.ls, w[k - 1], w[n - k - 1], w[k - 1], w[n - k - 1]};
    };
    if (type == 2)
      {
      for (size_t j = 0; j < n; ++j)
        g.put(b, j, j < h ? 2 * j : 2 * (n - 1 - j) + 1, j < h ? T0(1) : odd);
      g.forward(p, b, sp, 2 * g.fct);
      return;
      }
    p.backward_rows(
        sp, b, ptrdiff_t(g.cnt) * g.T, g.T, g.cnt, g.fct, false, g.mem.get(p.rows_scratch(g.most)));
    for (size_t j = 0; j < n; ++j)
      copy_row(g.out(j < h ? 2 * j : 2 * (n - 1 - j) + 1), g.y.ls, b + j * g.cnt, g.T, g.cnt,
          j < h ? T0(1) : odd);
    }
  };
// Type 1: the transform of the line continued to an even (cosine) or odd (sine) sequence of 2(n-1)
// or 2(n+1) numbers
template<typename T0>
struct dct1_job
  {
  const real_group<T0> &g;
  bool cosine, ortho;
  template<typename P>
  void operator()(const P &p) const
    {
    const size_t n = g.x.n, N = cosine ? 2 * (n - 1) : 2 * (n + 1), o = cosine ? 0 : 1;
    const T0 r2 = T0(1.414213562373095048801688724209698L);
    T0 *const b = g.row_memory(N);
    for (size_t k = 0; k < n; ++k)
      {
      const T0 f = ortho && ((k == 0) || (k == n - 1)) ? r2 : T0(1);
      g.put(b, k + o, k, f);
      if (k + o > 0) g.put(b, N - k - o, k, cosine ? f : -f);
      }
    if (!cosine)
      for (size_t l = 0; l < g.cnt; ++l)
        b[l] = b[(n + 1) * g.cnt + l] = T0(0);
    g.forward(
        p, b,
        [&](size_t k) -> real_row_pair<T0>
        {
          if (cosine)
            return {g.out(k), g.out(k), g.y.ls,
                ortho && ((k == 0) || (k == n - 1)) ? r2 / 2 : T0(1), T0(0), T0(0), T0(0)};
          if ((k == 0) || (k == n + 1))
            return {b, b, g.T, T0(0), T0(0), T0(0), T0(0)};  // not wanted: anywhere
          return {g.out(k - 1), g.out(k - 1), g.y.ls, T0(0), T0(-1), T0(0), T0(0)};
        },
        g.fct);
    }
  };
// Type 4, n odd: FFTW's algorithm, see T_dcst4::exec
template<typename T0>
struct dct4_odd_job
  {
  const real_group<T0> &g;
  bool cosine;
  template<typename P>
  void operator()(const P &p) const
    {
    const size_t n = g.x.n, h = n / 2;
    T0 *const b = g.row_memory(n);
    for (size_t i = 0, m = h; i < n; ++i, m += 4)
      {
      const size_t q = m / n, r = (q & 1) != 0 ? n - 1 - m % n : m % n;
      g.put(b, i, cosine ? r : n - 1 - r, (q == 1) || (q == 2) ? T0(-1) : T0(1));
      }
    const auto sg = [](size_t i)
    {
      const T0 r2 = T0(1.414213562373095048801688724209698L);
      return (i & 2) != 0 ? -r2 : r2;
    };
    g.forward(
        p, b,
        [&](size_t k) -> real_row_pair<T0>
        {
          if (k == 0)
            return {g.out(h), g.out(h), g.y.ls, !cosine && ((h & 1) != 0) ? -sg(h + 1) : sg(h + 1),
                T0(0), T0(0), T0(0)};
          const size_t i = (k - 1) / 2, a = (k & 1) != 0 ? i : h + 1 + i,
                       c = (k & 1) != 0 ? n - 1 - i : h - 1 - i;  // two elements of the result
          const T0 f =
              !cosine && ((a & 1) != 0) ? T0(-1) : T0(1);  // a and c are both even or both odd
          return {g.out(a), g.out(c), g.y.ls, f * sg(a + 1), f * sg(a), f * sg(c), f * sg(c + 1)};
        },
        g.fct);
    }
  };
// Type 4, n even: a complex transform of length n/2 between two rotations, see T_dcst4::exec
template<typename T0>
void dct4_even(const real_group<T0> &g, const complex_plan<T0> &p, bool cosine, const cmplx<T0> *w)
  {
  const size_t n = g.x.n, h = n / 2;
  T0 *const s = g.mem.get(p.rows_scratch(g.most));
  const T0 q = cosine ? T0(2) : T0(-2);
  for (size_t i = 0; i < h; ++i)
    {
    const size_t a = 2 * i, b = n - 1 - 2 * i;
    read_complex_row(real_row_pair<T0>{g.in(cosine ? a : b), g.in(cosine ? b : a), g.x.ls, w[i].r,
                         -w[i].i, -w[i].r, w[i].i},
        s + 2 * i * g.cnt, g.cnt, g.fct, g.fct);
    }
  p.transform_rows_in_place(s, g.cnt, true, s + 2 * h * g.cnt);
  typename complex_plan<T0>::row_index r(p, 0);
  for (size_t i = 0; i < h; ++i, r.up())
    write_complex_row(real_row_pair<T0>{g.out(2 * i), g.out(n - 1 - 2 * i), g.y.ls, 2 * w[i].r,
                          -2 * w[i].i, q * w[i].r, -q * w[i].i},
        s + 2 * r.row() * g.cnt, g.cnt, T0(1), T0(1));
  }
// Hartley transforms: X[k] = a + ib gives the elements a+b and a-b, k and n-k for the first kind,
// n-k and k for the second one ("fht"). FFTPACK's order: X[0], re X[1], im X[1], re X[2], ...;
// back: from there. conj: with the conjugate spectrum
struct real_order
  {
  enum kind
    {
    hartley,
    fht,
    fftpack
    } k;
  bool back, conj;
  };
template<typename T0>
struct order_job
  {
  const real_group<T0> &g;
  real_order o;
  template<typename P>
  void operator()(const P &p) const
    {
    const size_t n = g.x.n;
    const bool pack = o.k == real_order::fftpack;
    const array_lines<T0, 1> &z = o.back ? g.x : g.y;
    const auto sp = [&](size_t k) -> real_row_pair<T0>
    {
      const auto row = [&](size_t j) { return bytes_after<T0>(z.p, ptrdiff_t(j) * z.st); };
      if ((k == 0) || (2 * k == n))
        {
        T0 *const r = row(pack && (k > 0) ? n - 1 : k);
        return {r, r, z.ls, T0(1), T0(0), T0(0), T0(0)};
        }
      if (pack) return {row(2 * k - 1), row(2 * k), z.ls, T0(1), T0(0), T0(-1), T0(0)};
      return {row(o.k == real_order::fht ? n - k : k), row(o.k == real_order::fht ? k : n - k),
          z.ls, T0(1), T0(1), T0(1), T0(1)};
    };
    T0 *const s = g.mem.get(p.rows_scratch(g.most));
    if (o.back)
      p.backward_rows(sp, g.out(0), g.y.st, g.y.ls, g.cnt, g.fct, o.conj, s);
    else
      p.forward_rows(g.in(0), g.x.st, g.x.ls, sp, g.cnt, g.fct, o.conj, s);
    }
  };
// f(group) for all lines of an array; false, and nothing done: they are long and one after the
// other, or f cannot do this length. rows: of complex numbers that f needs, in g.mem and g.tmp
// together. All threads get the same answer: there are no more threads than lines
// (util::thread_count), so each of them asks f at least once.
template<typename T0, typename F>
bool transform_in_lock_step(
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, T0 fct, size_t rows, const F &f)
  {
  const size_t n = in.shape(axis);
  if (in.size() == n) return false;  // one line
  scratch_memory<T0> mem, tmp;
  line_pair<T0, 1, 1> a(in, out, axis, rows, n <= tuning::max_dct_length<T0>() ? 8 : 0, true);
  if (!a.all_together(in, out)) return false;
  while (a.next())
    {
    const array_lines<T0, 1> x(a.in()), y(a.out());
    if (!f(real_group<T0>{x, y, a.cnt(), a.most, mem, tmp, fct})) return false;
    }
  return true;
  }

// ---- cosine and sine transforms of types 2 and 3, also line by line ----

// one line: spectrum elements 0 < k < n/2 at v+2*k, w as above
template<typename T0>
POCKETFFT_RVV_TARGET void dct_post(const T0 *v, T0 *y, const T0 *w, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, e = (n - 1) / 2; k <= e; k += vl)
    {
    vl = R::setvl(e + 1 - k);
    const auto z = R::load_interleaved(v + 2 * k, vl);
    const auto c = R::load(w + k - 1, vl), s = R::load_strided(w + n - k - 1, back, vl);
    const auto a = R::fma(R::mul(R::get0(z), c, vl), R::get1(z), s, vl),
               b = R::fms(R::mul(R::get0(z), s, vl), R::get1(z), c, vl);
    if (cosine)
      {
      R::store(y + k, a, vl);
      R::store_strided(y + n - k, back, b, vl);
      }
    else
      {
      R::store_strided(y + n - 1 - k, back, a, vl);
      R::store(y + k - 1, b, vl);
      }
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET void dct_pre(const T0 *x, T0 *v, const T0 *w, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, e = (n - 1) / 2; k <= e; k += vl)
    {
    vl = R::setvl(e + 1 - k);
    const auto a = cosine ? R::load(x + k, vl) : R::load_strided(x + n - 1 - k, back, vl),
               b = cosine ? R::load_strided(x + n - k, back, vl) : R::load(x + k - 1, vl);
    const auto c = R::load(w + k - 1, vl), s = R::load_strided(w + n - k - 1, back, vl);
    R::store_interleaved(
        v + 2 * k, R::fma(R::mul(a, c, vl), b, s, vl), R::fms(R::mul(a, s, vl), b, c, vl), vl);
    }
  }
template<typename T0>
void dct_lines(const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dcst23<T0> &plan, T0 fct,
    bool ortho, int type, bool cosine)
  {
  const real_transform<T0> &v(plan.rvv_fftplan().rvv_plan());
  const T0 *const w = plan.rvv_twiddle();
  const size_t n = in.shape(axis), h = (n + 1) / 2;
  const T0 r2 = T0(1.414213562373095048801688724209698L),
           c0 = !ortho ? T0(1)
      : type == 2      ? r2 / 2
                       : r2,
           g = cosine ? T0(1) : T0(-1);
  scratch_memory<T0> mem, tmp;
  line_buffers<T0> buf;
  line_pair<T0, 1, 1> a(in, out, axis, n, v.min_lines(tuning::max_dct_length<T0>()));
  while (a.next())
    {
    const array_lines<T0, 1> x(a.in()), y(a.out());
    const size_t cnt = a.cnt();
    if (a.together(4) &&
        v.with_rows_plan(
            dct23_job<T0>{real_group<T0>{x, y, cnt, a.most, mem, tmp, fct}, type, cosine, w, c0}))
      continue;
    T0 *const s = mem.get(v.scratch_size()), *const b = tmp.get(2 * n + 2), *const z = b + n;
    one_by_one(x, y, 0, cnt, buf,
        [&](const T0 *p, T0 *q)
        {
          constexpr ptrdiff_t T = sizeof(T0);
          T0 z0, zm = T0(0);
          if (type == 2)
            {
            copy_row(b, T, p, 2 * T, h, T0(1));
            copy_row(b + h, T, p + 2 * (n / 2) - 1, -2 * T, n / 2, g);
            v.forward(b, z, z0, zm, 2 * fct, false, s);
            dct_post(z, q, w, n, cosine);
            q[cosine ? 0 : n - 1] = z0 * c0;
            if ((n & 1) == 0) q[cosine ? n / 2 : n / 2 - 1] = zm * w[n / 2 - 1];
            }
          else
            {
            dct_pre(p, z, w, n, cosine);
            z0 = p[cosine ? 0 : n - 1] * c0;
            if ((n & 1) == 0) zm = p[cosine ? n / 2 : n / 2 - 1] * r2;
            v.backward(z, z0, zm, b, fct, false, s);
            copy_row(q, 2 * T, b, T, h, T0(1));
            copy_row(q + 2 * (n / 2) - 1, -2 * T, b + h, T, n / 2, g);
            }
        });
    }
  }

// ---- type 4 of even length, also line by line ----

// (yr[k*ys], yi[k*yt]) = (g*re, h*im) of (xr[k*xs] + i*xi[k*xt]) * w[k]
template<typename T0>
POCKETFFT_RVV_TARGET void rotate_line(const T0 *xr, ptrdiff_t xs, const T0 *xi, ptrdiff_t xt,
    const cmplx<T0> *w, T0 *yr, ptrdiff_t ys, T0 *yi, ptrdiff_t yt, size_t cnt, T0 g, T0 h)
  {
  using R = vector_ops<T0, 1>;
  using D = real_row_pair<T0>;
  constexpr ptrdiff_t T = sizeof(T0);
  for (size_t l = 0, vl; l < cnt; l += vl)
    {
    vl = R::setvl(cnt - l);
    const auto z = R::load_interleaved(&w[l].r, vl);
    const auto c = R::get0(z), s = R::get1(z);
    const auto a = D::template ld<R>(xr, ptrdiff_t(l), xs * T, vl),
               b = D::template ld<R>(xi, ptrdiff_t(l), xt * T, vl);
    D::template sto<R>(
        yr, ptrdiff_t(l), ys * T, R::mul(R::fms(R::mul(a, c, vl), b, s, vl), g, vl), vl);
    D::template sto<R>(
        yi, ptrdiff_t(l), yt * T, R::mul(R::fma(R::mul(b, c, vl), a, s, vl), h, vl), vl);
    }
  }
template<typename T0>
void dct4_lines(
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dcst4<T0> &plan, T0 fct, bool cosine)
  {
  const complex_transform<T0> &v(plan.rvv_fft()->rvv_plan());
  const complex_line_plan<T0> &c(v.line_plan());
  const cmplx<T0> *const w = plan.rvv_twiddle();
  const size_t n = in.shape(axis), h = n / 2, d = c.im_distance();
  scratch_memory<T0> mem, tmp;
  line_buffers<T0> buf;
  line_pair<T0, 1, 1> a(
      in, out, axis, n, min_lines_for_lock_step<T0>(n, tuning::max_dct_length<T0>() / 2));
  while (a.next())
    {
    const array_lines<T0, 1> x(a.in()), y(a.out());
    const size_t cnt = a.cnt();
    const complex_plan<T0> *r = a.together() ? v.rows_plan() : nullptr;
    if (r != nullptr)
      {
      dct4_even(real_group<T0>{x, y, cnt, a.most, mem, tmp, fct}, *r, cosine, w);
      continue;
      }
    T0 *const s = mem.get(c.scratch_size());
    one_by_one(x, y, 0, cnt, buf,
        [&](const T0 *p, T0 *q)
        {
          if (cosine)
            rotate_line(p, 2, p + n - 1, -2, w, s, 1, s + d, 1, h, fct, fct);
          else
            rotate_line(p + n - 1, -2, p, 2, w, s, 1, s + d, 1, h, fct, fct);
          const T0 *z = c.transform({nullptr, s, s + d}, nullptr, T0(1), true, s);
          rotate_line(z, 1, z + d, 1, w, q, 2, q + n - 1, -2, h, T0(2), cosine ? T0(-2) : T0(2));
        });
    }
  }
// ---- end pocketfft_rvv/nd_real.h ----
// ---- begin pocketfft_rvv/entry.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: entry points for pocketfft_hdronly.h.

// ---- entry points for the drivers in pocketfft_hdronly.h: false = not done, use the general code
// ----

template<typename T>
struct has_vector_code : std::false_type
  {
  };
template<>
struct has_vector_code<double> : std::true_type
  {
  };
template<>
struct has_vector_code<float> : std::true_type
  {
  };
// general_nd: complex transforms and those with real results. The overloads are for the functors of
// pocketfft_hdronly.h; a program may call general_nd with one of its own, which is run line by
// line.
template<typename E>
struct is_reordered_real
    : std::integral_constant<bool,
          std::is_same<E, ExecHartley>::value || std::is_same<E, ExecFHT>::value ||
              std::is_same<E, ExecR2R>::value>
  {
  };
template<typename T0, bool own>
using enable_hook = typename std::enable_if<has_vector_code<T0>::value && own, bool>::type;
template<typename Exec, typename T, typename Plan, typename T0>
bool nd_any(const Exec &, const cndarr<T> &, ndarr<T> &, size_t, const Plan &, T0)
  {
  return false;
  }
template<typename Exec, typename T0>
enable_hook<T0, std::is_same<Exec, ExecC2C>::value> nd_any(const Exec &exec,
    const cndarr<cmplx<T0>> &in, ndarr<cmplx<T0>> &out, size_t axis, const pocketfft_c<T0> &plan,
    T0 fct)
  {
  if (!plan.rvv_plan().available()) return false;
  c2c_lines(in, out, axis, plan, fct, exec.forward);
  return true;
  }
template<typename Exec, typename T0>
enable_hook<T0, std::is_same<Exec, ExecDcst>::value> nd_any(const Exec &exec, const cndarr<T0> &in,
    ndarr<T0> &out, size_t axis, const T_dcst23<T0> &plan, T0 fct)
  {
  if (!plan.rvv_fftplan().rvv_plan().available()) return false;
  dct_lines(in, out, axis, plan, fct, exec.ortho, exec.type, exec.cosine);
  return true;
  }
template<typename Exec, typename T0>
enable_hook<T0, std::is_same<Exec, ExecDcst>::value> nd_any(const Exec &exec, const cndarr<T0> &in,
    ndarr<T0> &out, size_t axis, const T_dct1<T0> &plan, T0 fct)
  {
  const real_transform<T0> &v(plan.rvv_fftplan().rvv_plan());
  return v.available() &&
      transform_in_lock_step(in, out, axis, fct, 2 * in.shape(axis), [&](const real_group<T0> &g)
          { return v.with_rows_plan(dct1_job<T0>{g, true, exec.ortho}); });
  }
template<typename Exec, typename T0>
enable_hook<T0, std::is_same<Exec, ExecDcst>::value> nd_any(
    const Exec &, const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dst1<T0> &plan, T0 fct)
  {
  const real_transform<T0> &v(plan.rvv_fftplan().rvv_plan());
  return v.available() &&
      transform_in_lock_step(in, out, axis, fct, 2 * in.shape(axis),
          [&](const real_group<T0> &g) { return v.with_rows_plan(dct1_job<T0>{g, false, false}); });
  }
template<typename Exec, typename T0>
enable_hook<T0, std::is_same<Exec, ExecDcst>::value> nd_any(const Exec &exec, const cndarr<T0> &in,
    ndarr<T0> &out, size_t axis, const T_dcst4<T0> &plan, T0 fct)
  {
  if (plan.rvv_rfft())
    {
    const real_transform<T0> &v(plan.rvv_rfft()->rvv_plan());
    return v.available() &&
        transform_in_lock_step(in, out, axis, fct, in.shape(axis), [&](const real_group<T0> &g)
            { return v.with_rows_plan(dct4_odd_job<T0>{g, exec.cosine}); });
    }
  if (!plan.rvv_fft()->rvv_plan().available()) return false;
  dct4_lines(in, out, axis, plan, fct, exec.cosine);
  return true;
  }
template<typename Exec, typename T0>
enable_hook<T0, is_reordered_real<Exec>::value> nd_any(const Exec &exec, const cndarr<T0> &in,
    ndarr<T0> &out, size_t axis, const pocketfft_r<T0> &plan, T0 fct)
  {
  const real_transform<T0> &v(plan.rvv_plan());
  return v.available() &&
      transform_in_lock_step(in, out, axis, fct, in.shape(axis) / 2 + 1,
          [&](const real_group<T0> &g)
          { return v.with_rows_plan(order_job<T0>{g, exec.rvv_order()}); });
  }
template<typename T0>
typename std::enable_if<has_vector_code<T0>::value, bool>::type nd_r2c(const cndarr<T0> &in,
    ndarr<cmplx<T0>> &out, size_t axis, const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  if (!plan.rvv_plan().available()) return false;
  r2c_lines(in, out, axis, plan, fct, fwd);
  return true;
  }
template<typename T0>
typename std::enable_if<has_vector_code<T0>::value, bool>::type nd_c2r(const cndarr<cmplx<T0>> &in,
    ndarr<T0> &out, size_t axis, const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  if (!plan.rvv_plan().available()) return false;
  c2r_lines(in, out, axis, plan, fct, fwd);
  return true;
  }
template<typename T0>
typename std::enable_if<!has_vector_code<T0>::value, bool>::type nd_r2c(
    const cndarr<T0> &, ndarr<cmplx<T0>> &, size_t, const pocketfft_r<T0> &, T0, bool)
  {
  return false;
  }
template<typename T0>
typename std::enable_if<!has_vector_code<T0>::value, bool>::type nd_c2r(
    const cndarr<cmplx<T0>> &, ndarr<T0> &, size_t, const pocketfft_r<T0> &, T0, bool)
  {
  return false;
  }
// ---- end pocketfft_rvv/entry.h ----
  }  // namespace rvv

// These were for the files above only. POCKETFFT_RVV, the version, and POCKETFFT_RVV_ABI with its
// parts stay defined, so that a program can ask for them.
#undef POCKETFFT_RVV_DISPATCH
#undef POCKETFFT_RVV_TARGET
#undef POCKETFFT_RVV_INLINE
// ---- end pocketfft_rvv.h ----
#endif

//
// flexible (FFTPACK/Bluestein) complex 1D transform
//

template<typename T0> class pocketfft_c
  {
  private:
    std::unique_ptr<cfftp<T0>> packplan;
    std::unique_ptr<fftblue<T0>> blueplan;
    size_t len;
#ifdef POCKETFFT_RVV
    rvv::complex_transform<T0> vplan; // if it does single lines, the other two stay empty
#endif

  public:
    POCKETFFT_NOINLINE explicit pocketfft_c(size_t length)
      : len(length)
#ifdef POCKETFFT_RVV
      , vplan(length)
#endif
      {
      if (length==0) POCKETFFT_THROW(std::runtime_error("zero-length FFT requested"));
#ifdef POCKETFFT_RVV
      if (vplan.available()) return;
#endif
      size_t tmp = (length<50) ? 0 : util::largest_prime_factor(length);
      if (tmp*tmp <= length)
        {
        packplan=std::unique_ptr<cfftp<T0>>(new cfftp<T0>(length));
        return;
        }
      double comp1 = util::cost_guess(length);
      double comp2 = 2*util::cost_guess(util::good_size_cmplx(2*length-1));
      comp2*=1.5; /* fudge factor that appears to give good overall performance */
      if (comp2<comp1) // use Bluestein
        blueplan=std::unique_ptr<fftblue<T0>>(new fftblue<T0>(length));
      else
        packplan=std::unique_ptr<cfftp<T0>>(new cfftp<T0>(length));
      }

    template<typename T> POCKETFFT_NOINLINE void exec(cmplx<T> c[], T0 fct, bool fwd) const
      {
#ifdef POCKETFFT_RVV
      static_assert(std::is_same<T,T0>::value, "no transforms of vector types with the RVV backend (see POCKETFFT_NO_RVV)");
      if (vplan.available()) { vplan.exec(c,fct,fwd); return; }
#endif
      packplan ? packplan->exec(c,fct,fwd) : blueplan->exec(c,fct,fwd);
      }

    size_t length() const { return len; }
#ifdef POCKETFFT_RVV
    const rvv::complex_transform<T0> &rvv_plan() const { return vplan; }
#endif
  };

//
// flexible (FFTPACK/Bluestein) real-valued 1D transform
//

template<typename T0> class pocketfft_r
  {
  private:
    std::unique_ptr<rfftp<T0>> packplan;
    std::unique_ptr<fftblue<T0>> blueplan;
    size_t len;
#ifdef POCKETFFT_RVV
    rvv::real_transform<T0> vplan; // if it does single lines, the other two stay empty
#endif

  public:
    POCKETFFT_NOINLINE explicit pocketfft_r(size_t length)
      : len(length)
#ifdef POCKETFFT_RVV
      , vplan(length)
#endif
      {
      if (length==0) POCKETFFT_THROW(std::runtime_error("zero-length FFT requested"));
#ifdef POCKETFFT_RVV
      if (vplan.available()) return;
#endif
      size_t tmp = (length<50) ? 0 : util::largest_prime_factor(length);
      if (tmp*tmp <= length)
        {
        packplan=std::unique_ptr<rfftp<T0>>(new rfftp<T0>(length));
        return;
        }
      double comp1 = 0.5*util::cost_guess(length);
      double comp2 = 2*util::cost_guess(util::good_size_cmplx(2*length-1));
      comp2*=1.5; /* fudge factor that appears to give good overall performance */
      if (comp2<comp1) // use Bluestein
        blueplan=std::unique_ptr<fftblue<T0>>(new fftblue<T0>(length));
      else
        packplan=std::unique_ptr<rfftp<T0>>(new rfftp<T0>(length));
      }

    template<typename T> POCKETFFT_NOINLINE void exec(T c[], T0 fct, bool fwd) const
      {
#ifdef POCKETFFT_RVV
      static_assert(std::is_same<T,T0>::value, "no transforms of vector types with the RVV backend (see POCKETFFT_NO_RVV)");
      if (vplan.available()) { vplan.exec(c,fct,fwd); return; }
#endif
      packplan ? packplan->exec(c,fct,fwd) : blueplan->exec_r(c,fct,fwd);
      }

    size_t length() const { return len; }
#ifdef POCKETFFT_RVV
    const rvv::real_transform<T0> &rvv_plan() const { return vplan; }
#endif
  };


//
// sine/cosine transforms
//

template<typename T0> class T_dct1
  {
  private:
    pocketfft_r<T0> fftplan;

  public:
    POCKETFFT_NOINLINE explicit T_dct1(size_t length)
      : fftplan(2*(length-1)) {}

#ifdef POCKETFFT_RVV
    const pocketfft_r<T0> &rvv_fftplan() const { return fftplan; }
#endif

    template<typename T> POCKETFFT_NOINLINE void exec(T c[], T0 fct, bool ortho,
      int /*type*/, bool /*cosine*/) const
      {
      constexpr T0 sqrt2=T0(1.414213562373095048801688724209698L);
      size_t N=fftplan.length(), n=N/2+1;
      if (ortho)
        { c[0]*=sqrt2; c[n-1]*=sqrt2; }
      arr<T> tmp(N);
      tmp[0] = c[0];
      for (size_t i=1; i<n; ++i)
        tmp[i] = tmp[N-i] = c[i];
      fftplan.exec(tmp.data(), fct, true);
      c[0] = tmp[0];
      for (size_t i=1; i<n; ++i)
        c[i] = tmp[2*i-1];
      if (ortho)
        { c[0]*=sqrt2*T0(0.5); c[n-1]*=sqrt2*T0(0.5); }
      }

    size_t length() const { return fftplan.length()/2+1; }
  };

template<typename T0> class T_dst1
  {
  private:
    pocketfft_r<T0> fftplan;

  public:
    POCKETFFT_NOINLINE explicit T_dst1(size_t length)
      : fftplan(2*(length+1)) {}

#ifdef POCKETFFT_RVV
    const pocketfft_r<T0> &rvv_fftplan() const { return fftplan; }
#endif

    template<typename T> POCKETFFT_NOINLINE void exec(T c[], T0 fct,
      bool /*ortho*/, int /*type*/, bool /*cosine*/) const
      {
      size_t N=fftplan.length(), n=N/2-1;
      arr<T> tmp(N);
      tmp[0] = tmp[n+1] = c[0]*0;
      for (size_t i=0; i<n; ++i)
        { tmp[i+1]=c[i]; tmp[N-1-i]=-c[i]; }
      fftplan.exec(tmp.data(), fct, true);
      for (size_t i=0; i<n; ++i)
        c[i] = -tmp[2*i+2];
      }

    size_t length() const { return fftplan.length()/2-1; }
  };

template<typename T0> class T_dcst23
  {
  private:
    pocketfft_r<T0> fftplan;
    std::vector<T0> twiddle;

  public:
    POCKETFFT_NOINLINE explicit T_dcst23(size_t length)
      : fftplan(length), twiddle(length)
      {
      sincos_2pibyn<T0> tw(4*length);
      for (size_t i=0; i<length; ++i)
        twiddle[i] = tw[i+1].r;
      }
#ifdef POCKETFFT_RVV
    const pocketfft_r<T0> &rvv_fftplan() const { return fftplan; }
    const T0 *rvv_twiddle() const { return twiddle.data(); }
#endif

    template<typename T> POCKETFFT_NOINLINE void exec(T c[], T0 fct, bool ortho,
      int type, bool cosine) const
      {
      constexpr T0 sqrt2=T0(1.414213562373095048801688724209698L);
      size_t N=length();
      size_t NS2 = (N+1)/2;
      if (type==2)
        {
        if (!cosine)
          for (size_t k=1; k<N; k+=2)
            c[k] = -c[k];
        c[0] *= 2;
        if ((N&1)==0) c[N-1]*=2;
        for (size_t k=1; k<N-1; k+=2)
          MPINPLACE(c[k+1], c[k]);
        fftplan.exec(c, fct, false);
        for (size_t k=1, kc=N-1; k<NS2; ++k, --kc)
          {
          T t1 = twiddle[k-1]*c[kc]+twiddle[kc-1]*c[k];
          T t2 = twiddle[k-1]*c[k]-twiddle[kc-1]*c[kc];
          c[k] = T0(0.5)*(t1+t2); c[kc]=T0(0.5)*(t1-t2);
          }
        if ((N&1)==0)
          c[NS2] *= twiddle[NS2-1];
        if (!cosine)
          for (size_t k=0, kc=N-1; k<kc; ++k, --kc)
            std::swap(c[k], c[kc]);
        if (ortho)
          cosine ? c[0]*=sqrt2*T0(0.5) : c[N-1]*=sqrt2*T0(0.5);
        }
      else
        {
        if (ortho)
          cosine ? c[0]*=sqrt2 : c[N-1]*=sqrt2;
        if (!cosine)
          for (size_t k=0, kc=N-1; k<NS2; ++k, --kc)
            std::swap(c[k], c[kc]);
        for (size_t k=1, kc=N-1; k<NS2; ++k, --kc)
          {
          T t1=c[k]+c[kc], t2=c[k]-c[kc];
          c[k] = twiddle[k-1]*t2+twiddle[kc-1]*t1;
          c[kc]= twiddle[k-1]*t1-twiddle[kc-1]*t2;
          }
        if ((N&1)==0)
          c[NS2] *= 2*twiddle[NS2-1];
        fftplan.exec(c, fct, true);
        for (size_t k=1; k<N-1; k+=2)
          MPINPLACE(c[k], c[k+1]);
        if (!cosine)
          for (size_t k=1; k<N; k+=2)
            c[k] = -c[k];
        }
      }

    size_t length() const { return fftplan.length(); }
  };

template<typename T0> class T_dcst4
  {
  private:
    size_t N;
    std::unique_ptr<pocketfft_c<T0>> fft;
    std::unique_ptr<pocketfft_r<T0>> rfft;
    arr<cmplx<T0>> C2;

  public:
    POCKETFFT_NOINLINE explicit T_dcst4(size_t length)
      : N(length),
        fft((N&1) ? nullptr : new pocketfft_c<T0>(N/2)),
        rfft((N&1)? new pocketfft_r<T0>(N) : nullptr),
        C2((N&1) ? 0 : N/2)
      {
      if ((N&1)==0)
        {
        sincos_2pibyn<T0> tw(16*N);
        for (size_t i=0; i<N/2; ++i)
          C2[i] = conj(tw[8*i+1]);
        }
      }

#ifdef POCKETFFT_RVV
    const pocketfft_c<T0> *rvv_fft() const { return fft.get(); }
    const pocketfft_r<T0> *rvv_rfft() const { return rfft.get(); }
    const cmplx<T0> *rvv_twiddle() const { return C2.data(); }
#endif

    template<typename T> POCKETFFT_NOINLINE void exec(T c[], T0 fct,
      bool /*ortho*/, int /*type*/, bool cosine) const
      {
      size_t n2 = N/2;
      if (!cosine)
        for (size_t k=0, kc=N-1; k<n2; ++k, --kc)
          std::swap(c[k], c[kc]);
      if (N&1)
        {
        // The following code is derived from the FFTW3 function apply_re11()
        // and is released under the 3-clause BSD license with friendly
        // permission of Matteo Frigo and Steven G. Johnson.

        arr<T> y(N);
        {
        size_t i=0, m=n2;
        for (; m<N; ++i, m+=4)
          y[i] = c[m];
        for (; m<2*N; ++i, m+=4)
          y[i] = -c[2*N-m-1];
        for (; m<3*N; ++i, m+=4)
          y[i] = -c[m-2*N];
        for (; m<4*N; ++i, m+=4)
          y[i] = c[4*N-m-1];
        for (; i<N; ++i, m+=4)
          y[i] = c[m-4*N];
        }
        rfft->exec(y.data(), fct, true);
        {
        auto SGN = [](size_t i)
           {
           constexpr T0 sqrt2=T0(1.414213562373095048801688724209698L);
           return (i&2) ? -sqrt2 : sqrt2;
           };
        c[n2] = y[0]*SGN(n2+1);
        size_t i=0, i1=1, k=1;
        for (; k<n2; ++i, ++i1, k+=2)
          {
          c[i    ] = y[2*k-1]*SGN(i1)     + y[2*k  ]*SGN(i);
          c[N -i1] = y[2*k-1]*SGN(N -i)   - y[2*k  ]*SGN(N -i1);
          c[n2-i1] = y[2*k+1]*SGN(n2-i)   - y[2*k+2]*SGN(n2-i1);
          c[n2+i1] = y[2*k+1]*SGN(n2+i+2) + y[2*k+2]*SGN(n2+i1);
          }
        if (k == n2)
          {
          c[i   ] = y[2*k-1]*SGN(i+1) + y[2*k]*SGN(i);
          c[N-i1] = y[2*k-1]*SGN(i+2) + y[2*k]*SGN(i1);
          }
        }

        // FFTW-derived code ends here
        }
      else
        {
        // even length algorithm from
        // https://www.appletonaudio.com/blog/2013/derivation-of-fast-dct-4-algorithm-based-on-dft/
        arr<cmplx<T>> y(n2);
        for(size_t i=0; i<n2; ++i)
          {
          y[i].Set(c[2*i],c[N-1-2*i]);
          y[i] *= C2[i];
          }
        fft->exec(y.data(), fct, true);
        for(size_t i=0, ic=n2-1; i<n2; ++i, --ic)
          {
          c[2*i  ] =  2*(y[i ].r*C2[i ].r-y[i ].i*C2[i ].i);
          c[2*i+1] = -2*(y[ic].i*C2[ic].r+y[ic].r*C2[ic].i);
          }
        }
      if (!cosine)
        for (size_t k=1; k<N; k+=2)
          c[k] = -c[k];
      }

    size_t length() const { return N; }
  };


//
// multi-D infrastructure
//

template<typename T> std::shared_ptr<T> get_plan(size_t length)
  {
#ifdef POCKETFFT_GET_PLAN
  // plans of the program: this function template returns a new one or one that it has kept
  return POCKETFFT_GET_PLAN<T>(length);
#elif POCKETFFT_CACHE_SIZE==0
  return std::make_shared<T>(length);
#else
  constexpr size_t nmax=POCKETFFT_CACHE_SIZE;
  static std::array<std::shared_ptr<T>, nmax> cache;
  static std::array<size_t, nmax> last_access{{0}};
  static size_t access_counter = 0;
  static std::mutex mut;

  auto find_in_cache = [&]() -> std::shared_ptr<T>
    {
    for (size_t i=0; i<nmax; ++i)
      if (cache[i] && (cache[i]->length()==length))
        {
        // no need to update if this is already the most recent entry
        if (last_access[i]!=access_counter)
          {
          last_access[i] = ++access_counter;
          // Guard against overflow
          if (access_counter == 0)
            last_access.fill(0);
          }
        return cache[i];
        }

    return nullptr;
    };

  {
  std::lock_guard<std::mutex> lock(mut);
  auto p = find_in_cache();
  if (p) return p;
  }
  auto plan = std::make_shared<T>(length);
  {
  std::lock_guard<std::mutex> lock(mut);
  auto p = find_in_cache();
  if (p) return p;

  size_t lru = 0;
  for (size_t i=1; i<nmax; ++i)
    if (last_access[i] < last_access[lru])
      lru = i;

  cache[lru] = plan;
  last_access[lru] = ++access_counter;
  }
  return plan;
#endif
  }

class arr_info
  {
  protected:
    shape_t shp;
    stride_t str;

  public:
    arr_info(shape_t shape_, stride_t stride_)
      : shp(std::move(shape_)), str(std::move(stride_)) {}
    size_t ndim() const { return shp.size(); }
    size_t size() const { return util::prod(shp); }
    const shape_t &shape() const { return shp; }
    size_t shape(size_t i) const { return shp[i]; }
    const stride_t &stride() const { return str; }
    const ptrdiff_t &stride(size_t i) const { return str[i]; }
  };

template<typename T> class cndarr: public arr_info
  {
  protected:
    const char *d;

  public:
    cndarr(const void *data_, const shape_t &shape_, const stride_t &stride_)
      : arr_info(shape_, stride_),
        d(reinterpret_cast<const char *>(data_)) {}
    const T &operator[](ptrdiff_t ofs) const
      { return *reinterpret_cast<const T *>(d+ofs); }
#ifdef POCKETFFT_RVV
    // to test the alignment: from &a[0], which starts as a T&, compilers conclude that it is fine
    uintptr_t address(ptrdiff_t ofs=0) const { return reinterpret_cast<uintptr_t>(d)+size_t(ofs); }
#endif
  };

template<typename T> class ndarr: public cndarr<T>
  {
  public:
    ndarr(void *data_, const shape_t &shape_, const stride_t &stride_)
      : cndarr<T>::cndarr(const_cast<const void *>(data_), shape_, stride_)
      {}
    T &operator[](ptrdiff_t ofs)
      { return *reinterpret_cast<T *>(const_cast<char *>(cndarr<T>::d+ofs)); }
  };

template<size_t N> class multi_iter
  {
  private:
    shape_t pos;
    const arr_info &iarr, &oarr;
    ptrdiff_t p_ii, p_i[N], str_i, p_oi, p_o[N], str_o;
    size_t idim, rem;

    void advance_i()
      {
      for (int i_=int(pos.size())-1; i_>=0; --i_)
        {
        auto i = size_t(i_);
        if (i==idim) continue;
        p_ii += iarr.stride(i);
        p_oi += oarr.stride(i);
        if (++pos[i] < iarr.shape(i))
          return;
        pos[i] = 0;
        p_ii -= ptrdiff_t(iarr.shape(i))*iarr.stride(i);
        p_oi -= ptrdiff_t(oarr.shape(i))*oarr.stride(i);
        }
      }

  public:
    multi_iter(const arr_info &iarr_, const arr_info &oarr_, size_t idim_)
      : pos(iarr_.ndim(), 0), iarr(iarr_), oarr(oarr_), p_ii(0),
        str_i(iarr.stride(idim_)), p_oi(0), str_o(oarr.stride(idim_)),
        idim(idim_), rem(iarr.size()/iarr.shape(idim))
      {
      auto nshares = threading::num_threads();
      if (nshares==1) return;
      if (nshares==0) POCKETFFT_THROW(std::runtime_error("can't run with zero threads"));
      auto myshare = threading::thread_id();
      if (myshare>=nshares) POCKETFFT_THROW(std::runtime_error("impossible share requested"));
      size_t nbase = rem/nshares;
      size_t additional = rem%nshares;
      size_t lo = myshare*nbase + ((myshare<additional) ? myshare : additional);
      size_t hi = lo+nbase+(myshare<additional);
      size_t todo = hi-lo;

      size_t chunk = rem;
      for (size_t i=0; i<pos.size(); ++i)
        {
        if (i==idim) continue;
        chunk /= iarr.shape(i);
        size_t n_advance = lo/chunk;
        pos[i] += n_advance;
        p_ii += ptrdiff_t(n_advance)*iarr.stride(i);
        p_oi += ptrdiff_t(n_advance)*oarr.stride(i);
        lo -= n_advance*chunk;
        }
      rem = todo;
      }
    void advance(size_t n)
      {
      if (rem<n) POCKETFFT_THROW(std::runtime_error("underrun"));
      for (size_t i=0; i<n; ++i)
        {
        p_i[i] = p_ii;
        p_o[i] = p_oi;
        advance_i();
        }
      rem -= n;
      }
    ptrdiff_t iofs(size_t i) const { return p_i[0] + ptrdiff_t(i)*str_i; }
    ptrdiff_t iofs(size_t j, size_t i) const { return p_i[j] + ptrdiff_t(i)*str_i; }
    ptrdiff_t oofs(size_t i) const { return p_o[0] + ptrdiff_t(i)*str_o; }
    ptrdiff_t oofs(size_t j, size_t i) const { return p_o[j] + ptrdiff_t(i)*str_o; }
    size_t length_in() const { return iarr.shape(idim); }
    size_t length_out() const { return oarr.shape(idim); }
    ptrdiff_t stride_in() const { return str_i; }
    ptrdiff_t stride_out() const { return str_o; }
    size_t remaining() const { return rem; }
  };

class simple_iter
  {
  private:
    shape_t pos;
    const arr_info &arr;
    ptrdiff_t p;
    size_t rem;

  public:
    explicit simple_iter(const arr_info &arr_)
      : pos(arr_.ndim(), 0), arr(arr_), p(0), rem(arr_.size()) {}
    void advance()
      {
      --rem;
      for (int i_=int(pos.size())-1; i_>=0; --i_)
        {
        auto i = size_t(i_);
        p += arr.stride(i);
        if (++pos[i] < arr.shape(i))
          return;
        pos[i] = 0;
        p -= ptrdiff_t(arr.shape(i))*arr.stride(i);
        }
      }
    ptrdiff_t ofs() const { return p; }
    size_t remaining() const { return rem; }
  };

class rev_iter
  {
  private:
    shape_t pos;
    const arr_info &arr;
    std::vector<char> rev_axis;
    std::vector<char> rev_jump;
    size_t last_axis, last_size;
    shape_t shp;
    ptrdiff_t p, rp;
    size_t rem;

  public:
    rev_iter(const arr_info &arr_, const shape_t &axes)
      : pos(arr_.ndim(), 0), arr(arr_), rev_axis(arr_.ndim(), 0),
        rev_jump(arr_.ndim(), 1), p(0), rp(0)
      {
      for (auto ax: axes)
        rev_axis[ax]=1;
      last_axis = axes.back();
      last_size = arr.shape(last_axis)/2 + 1;
      shp = arr.shape();
      shp[last_axis] = last_size;
      rem=1;
      for (auto i: shp)
        rem *= i;
      }
    void advance()
      {
      --rem;
      for (int i_=int(pos.size())-1; i_>=0; --i_)
        {
        auto i = size_t(i_);
        p += arr.stride(i);
        if (!rev_axis[i])
          rp += arr.stride(i);
        else
          {
          rp -= arr.stride(i);
          if (rev_jump[i])
            {
            rp += ptrdiff_t(arr.shape(i))*arr.stride(i);
            rev_jump[i] = 0;
            }
          }
        if (++pos[i] < shp[i])
          return;
        pos[i] = 0;
        p -= ptrdiff_t(shp[i])*arr.stride(i);
        if (rev_axis[i])
          {
          rp -= ptrdiff_t(arr.shape(i)-shp[i])*arr.stride(i);
          rev_jump[i] = 1;
          }
        else
          rp -= ptrdiff_t(shp[i])*arr.stride(i);
        }
      }
    ptrdiff_t ofs() const { return p; }
    ptrdiff_t rev_ofs() const { return rp; }
    size_t remaining() const { return rem; }
  };

template<typename T> struct VTYPE {};
template <typename T> using vtype_t = typename VTYPE<T>::type;

#if !defined(POCKETFFT_NO_VECTORS) && !defined(POCKETFFT_RVV)
template<> struct VTYPE<float>
  {
  using type = float __attribute__ ((vector_size (VLEN<float>::val*sizeof(float))));
  };
template<> struct VTYPE<double>
  {
  using type = double __attribute__ ((vector_size (VLEN<double>::val*sizeof(double))));
  };
template<> struct VTYPE<long double>
  {
  using type = long double __attribute__ ((vector_size (VLEN<long double>::val*sizeof(long double))));
  };
#endif

template<typename T> arr<char> alloc_tmp(const shape_t &shape,
  size_t axsize, size_t elemsize)
  {
  auto othersize = util::prod(shape)/axsize;
  auto tmpsize = axsize*((othersize>=VLEN<T>::val) ? VLEN<T>::val : 1);
  return arr<char>(tmpsize*elemsize);
  }
template<typename T> arr<char> alloc_tmp(const shape_t &shape,
  const shape_t &axes, size_t elemsize)
  {
  size_t fullsize=util::prod(shape);
  size_t tmpsize=0;
  for (size_t i=0; i<axes.size(); ++i)
    {
    auto axsize = shape[axes[i]];
    auto othersize = fullsize/axsize;
    auto sz = axsize*((othersize>=VLEN<T>::val) ? VLEN<T>::val : 1);
    if (sz>tmpsize) tmpsize=sz;
    }
  return arr<char>(tmpsize*elemsize);
  }

template <typename T, size_t vlen> void copy_input(const multi_iter<vlen> &it,
  const cndarr<cmplx<T>> &src, cmplx<vtype_t<T>> *POCKETFFT_RESTRICT dst)
  {
  for (size_t i=0; i<it.length_in(); ++i)
    for (size_t j=0; j<vlen; ++j)
      {
      dst[i].r[j] = src[it.iofs(j,i)].r;
      dst[i].i[j] = src[it.iofs(j,i)].i;
      }
  }

template <typename T, size_t vlen> void copy_input(const multi_iter<vlen> &it,
  const cndarr<T> &src, vtype_t<T> *POCKETFFT_RESTRICT dst)
  {
  for (size_t i=0; i<it.length_in(); ++i)
    for (size_t j=0; j<vlen; ++j)
      dst[i][j] = src[it.iofs(j,i)];
  }

template <typename T, size_t vlen> void copy_input(const multi_iter<vlen> &it,
  const cndarr<T> &src, T *POCKETFFT_RESTRICT dst)
  {
  if (dst == &src[it.iofs(0)]) return;  // in-place
  for (size_t i=0; i<it.length_in(); ++i)
    dst[i] = src[it.iofs(i)];
  }

template<typename T, size_t vlen> void copy_output(const multi_iter<vlen> &it,
  const cmplx<vtype_t<T>> *POCKETFFT_RESTRICT src, ndarr<cmplx<T>> &dst)
  {
  for (size_t i=0; i<it.length_out(); ++i)
    for (size_t j=0; j<vlen; ++j)
      dst[it.oofs(j,i)].Set(src[i].r[j],src[i].i[j]);
  }

template<typename T, size_t vlen> void copy_output(const multi_iter<vlen> &it,
  const vtype_t<T> *POCKETFFT_RESTRICT src, ndarr<T> &dst)
  {
  for (size_t i=0; i<it.length_out(); ++i)
    for (size_t j=0; j<vlen; ++j)
      dst[it.oofs(j,i)] = src[i][j];
  }

template<typename T, size_t vlen> void copy_output(const multi_iter<vlen> &it,
  const T *POCKETFFT_RESTRICT src, ndarr<T> &dst)
  {
  if (src == &dst[it.oofs(0)]) return;  // in-place
  for (size_t i=0; i<it.length_out(); ++i)
    dst[it.oofs(i)] = src[i];
  }

template <typename T> struct add_vec { using type = vtype_t<T>; };
template <typename T> struct add_vec<cmplx<T>>
  { using type = cmplx<vtype_t<T>>; };
template <typename T> using add_vec_t = typename add_vec<T>::type;

template<typename Tplan, typename T, typename T0, typename Exec>
POCKETFFT_NOINLINE void general_nd(const cndarr<T> &in, ndarr<T> &out,
  const shape_t &axes, T0 fct, size_t nthreads, const Exec & exec,
  const bool allow_inplace=true)
  {
  std::shared_ptr<Tplan> plan;

  for (size_t iax=0; iax<axes.size(); ++iax)
    {
    size_t len=in.shape(axes[iax]);
    if ((!plan) || (len!=plan->length()))
      plan = get_plan<Tplan>(len);

    threading::thread_map(
      util::thread_count(nthreads, in.shape(), axes[iax], VLEN<T>::val),
      [&] {
        constexpr auto vlen = VLEN<T0>::val;
#ifdef POCKETFFT_RVV
        if (rvv::nd_any(exec, iax==0? in : out, out, axes[iax], *plan, fct)) return;
#endif
        auto storage = alloc_tmp<T0>(in.shape(), len, sizeof(T));
        const auto &tin(iax==0? in : out);
        multi_iter<vlen> it(tin, out, axes[iax]);
#if !defined(POCKETFFT_NO_VECTORS) && !defined(POCKETFFT_RVV)
        if (vlen>1)
          while (it.remaining()>=vlen)
            {
            it.advance(vlen);
            auto tdatav = reinterpret_cast<add_vec_t<T> *>(storage.data());
            exec(it, tin, out, tdatav, *plan, fct);
            }
#endif
        while (it.remaining()>0)
          {
          it.advance(1);
          auto buf = allow_inplace && it.stride_out() == sizeof(T)
#ifdef POCKETFFT_RVV
            && out.address(it.oofs(0))%sizeof(T0) == 0      // vector loads and stores need aligned elements
#endif
            ? &out[it.oofs(0)] : reinterpret_cast<T *>(storage.data());
          exec(it, tin, out, buf, *plan, fct);
          }
      });  // end of parallel region
    fct = T0(1); // factor has been applied, use 1 for remaining axes
    }
  }

struct ExecC2C
  {
  bool forward;

  template <typename T0, typename T, size_t vlen> void operator () (
    const multi_iter<vlen> &it, const cndarr<cmplx<T0>> &in,
    ndarr<cmplx<T0>> &out, T * buf, const pocketfft_c<T0> &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, fct, forward);
    copy_output(it, buf, out);
    }
  };

template <typename T, size_t vlen> void copy_hartley(const multi_iter<vlen> &it,
  const vtype_t<T> *POCKETFFT_RESTRICT src, ndarr<T> &dst)
  {
  for (size_t j=0; j<vlen; ++j)
    dst[it.oofs(j,0)] = src[0][j];
  size_t i=1, i1=1, i2=it.length_out()-1;
  for (i=1; i<it.length_out()-1; i+=2, ++i1, --i2)
    for (size_t j=0; j<vlen; ++j)
      {
        dst[it.oofs(j,i1)] = src[i][j]+src[i+1][j];
        dst[it.oofs(j,i2)] = src[i][j]-src[i+1][j];
      }
  if (i<it.length_out())
    for (size_t j=0; j<vlen; ++j)
      dst[it.oofs(j,i1)] = src[i][j];
  }

template <typename T, size_t vlen> void copy_hartley(const multi_iter<vlen> &it,
  const T *POCKETFFT_RESTRICT src, ndarr<T> &dst)
  {
  dst[it.oofs(0)] = src[0];
  size_t i=1, i1=1, i2=it.length_out()-1;
  for (i=1; i<it.length_out()-1; i+=2, ++i1, --i2)
    {
    dst[it.oofs(i1)] = src[i]+src[i+1];
    dst[it.oofs(i2)] = src[i]-src[i+1];
    }
  if (i<it.length_out())
    dst[it.oofs(i1)] = src[i];
  }

template <typename T, size_t vlen> void copy_FHT(const multi_iter<vlen> &it,
  const vtype_t<T> *POCKETFFT_RESTRICT src, ndarr<T> &dst)
  {
  for (size_t j=0; j<vlen; ++j)
    dst[it.oofs(j,0)] = src[0][j];
  size_t i=1, i1=1, i2=it.length_out()-1;
  for (i=1; i<it.length_out()-1; i+=2, ++i1, --i2)
    for (size_t j=0; j<vlen; ++j)
      {
        dst[it.oofs(j,i1)] = src[i][j]-src[i+1][j];
        dst[it.oofs(j,i2)] = src[i][j]+src[i+1][j];
      }
  if (i<it.length_out())
    for (size_t j=0; j<vlen; ++j)
      dst[it.oofs(j,i1)] = src[i][j];
  }

template <typename T, size_t vlen> void copy_FHT(const multi_iter<vlen> &it,
  const T *POCKETFFT_RESTRICT src, ndarr<T> &dst)
  {
  dst[it.oofs(0)] = src[0];
  size_t i=1, i1=1, i2=it.length_out()-1;
  for (i=1; i<it.length_out()-1; i+=2, ++i1, --i2)
    {
    dst[it.oofs(i1)] = src[i]-src[i+1];
    dst[it.oofs(i2)] = src[i]+src[i+1];
    }
  if (i<it.length_out())
    dst[it.oofs(i1)] = src[i];
  }

struct ExecHartley
  {
#ifdef POCKETFFT_RVV
  rvv::real_order rvv_order() const { return {rvv::real_order::hartley, false, false}; }
#endif
  template <typename T0, typename T, size_t vlen> void operator () (
    const multi_iter<vlen> &it, const cndarr<T0> &in, ndarr<T0> &out,
    T * buf, const pocketfft_r<T0> &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, fct, true);
    copy_hartley(it, buf, out);
    }
  };
struct ExecFHT
  {
#ifdef POCKETFFT_RVV
  rvv::real_order rvv_order() const { return {rvv::real_order::fht, false, false}; }
#endif
  template <typename T0, typename T, size_t vlen> void operator () (
    const multi_iter<vlen> &it, const cndarr<T0> &in, ndarr<T0> &out,
    T * buf, const pocketfft_r<T0> &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, fct, true);
    copy_FHT(it, buf, out);
    }
  };

struct ExecDcst
  {
  bool ortho;
  int type;
  bool cosine;

  template <typename T0, typename T, typename Tplan, size_t vlen>
  void operator () (const multi_iter<vlen> &it, const cndarr<T0> &in,
    ndarr<T0> &out, T * buf, const Tplan &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    plan.exec(buf, fct, ortho, type, cosine);
    copy_output(it, buf, out);
    }
  };

template<typename T> POCKETFFT_NOINLINE void general_r2c(
  const cndarr<T> &in, ndarr<cmplx<T>> &out, size_t axis, bool forward, T fct,
  size_t nthreads)
  {
  auto plan = get_plan<pocketfft_r<T>>(in.shape(axis));
  size_t len=in.shape(axis);
  threading::thread_map(
    util::thread_count(nthreads, in.shape(), axis, VLEN<T>::val),
    [&] {
    constexpr auto vlen = VLEN<T>::val;
#ifdef POCKETFFT_RVV
    if (rvv::nd_r2c(in, out, axis, *plan, fct, forward)) return;
#endif
    auto storage = alloc_tmp<T>(in.shape(), len, sizeof(T));
    multi_iter<vlen> it(in, out, axis);
#if !defined(POCKETFFT_NO_VECTORS) && !defined(POCKETFFT_RVV)
    if (vlen>1)
      while (it.remaining()>=vlen)
        {
        it.advance(vlen);
        auto tdatav = reinterpret_cast<vtype_t<T> *>(storage.data());
        copy_input(it, in, tdatav);
        plan->exec(tdatav, fct, true);
        for (size_t j=0; j<vlen; ++j)
          out[it.oofs(j,0)].Set(tdatav[0][j]);
        size_t i=1, ii=1;
        if (forward)
          for (; i<len-1; i+=2, ++ii)
            for (size_t j=0; j<vlen; ++j)
              out[it.oofs(j,ii)].Set(tdatav[i][j], tdatav[i+1][j]);
        else
          for (; i<len-1; i+=2, ++ii)
            for (size_t j=0; j<vlen; ++j)
              out[it.oofs(j,ii)].Set(tdatav[i][j], -tdatav[i+1][j]);
        if (i<len)
          for (size_t j=0; j<vlen; ++j)
            out[it.oofs(j,ii)].Set(tdatav[i][j]);
        }
#endif
    while (it.remaining()>0)
      {
      it.advance(1);
      auto tdata = reinterpret_cast<T *>(storage.data());
      copy_input(it, in, tdata);
      plan->exec(tdata, fct, true);
      out[it.oofs(0)].Set(tdata[0]);
      size_t i=1, ii=1;
      if (forward)
        for (; i<len-1; i+=2, ++ii)
          out[it.oofs(ii)].Set(tdata[i], tdata[i+1]);
      else
        for (; i<len-1; i+=2, ++ii)
          out[it.oofs(ii)].Set(tdata[i], -tdata[i+1]);
      if (i<len)
        out[it.oofs(ii)].Set(tdata[i]);
      }
    });  // end of parallel region
  }
template<typename T> POCKETFFT_NOINLINE void general_c2r(
  const cndarr<cmplx<T>> &in, ndarr<T> &out, size_t axis, bool forward, T fct,
  size_t nthreads)
  {
  auto plan = get_plan<pocketfft_r<T>>(out.shape(axis));
  size_t len=out.shape(axis);
  threading::thread_map(
    util::thread_count(nthreads, in.shape(), axis, VLEN<T>::val),
    [&] {
      constexpr auto vlen = VLEN<T>::val;
#ifdef POCKETFFT_RVV
      if (rvv::nd_c2r(in, out, axis, *plan, fct, forward)) return;
#endif
      auto storage = alloc_tmp<T>(out.shape(), len, sizeof(T));
      multi_iter<vlen> it(in, out, axis);
#if !defined(POCKETFFT_NO_VECTORS) && !defined(POCKETFFT_RVV)
      if (vlen>1)
        while (it.remaining()>=vlen)
          {
          it.advance(vlen);
          auto tdatav = reinterpret_cast<vtype_t<T> *>(storage.data());
          for (size_t j=0; j<vlen; ++j)
            tdatav[0][j]=in[it.iofs(j,0)].r;
          {
          size_t i=1, ii=1;
          if (forward)
            for (; i<len-1; i+=2, ++ii)
              for (size_t j=0; j<vlen; ++j)
                {
                tdatav[i  ][j] =  in[it.iofs(j,ii)].r;
                tdatav[i+1][j] = -in[it.iofs(j,ii)].i;
                }
          else
            for (; i<len-1; i+=2, ++ii)
              for (size_t j=0; j<vlen; ++j)
                {
                tdatav[i  ][j] = in[it.iofs(j,ii)].r;
                tdatav[i+1][j] = in[it.iofs(j,ii)].i;
                }
          if (i<len)
            for (size_t j=0; j<vlen; ++j)
              tdatav[i][j] = in[it.iofs(j,ii)].r;
          }
          plan->exec(tdatav, fct, false);
          copy_output(it, tdatav, out);
          }
#endif
      while (it.remaining()>0)
        {
        it.advance(1);
        auto tdata = reinterpret_cast<T *>(storage.data());
        tdata[0]=in[it.iofs(0)].r;
        {
        size_t i=1, ii=1;
        if (forward)
          for (; i<len-1; i+=2, ++ii)
            {
            tdata[i  ] =  in[it.iofs(ii)].r;
            tdata[i+1] = -in[it.iofs(ii)].i;
            }
        else
          for (; i<len-1; i+=2, ++ii)
            {
            tdata[i  ] = in[it.iofs(ii)].r;
            tdata[i+1] = in[it.iofs(ii)].i;
            }
        if (i<len)
          tdata[i] = in[it.iofs(ii)].r;
        }
        plan->exec(tdata, fct, false);
        copy_output(it, tdata, out);
        }
    });  // end of parallel region
  }

struct ExecR2R
  {
  bool r2h, forward;
#ifdef POCKETFFT_RVV
  rvv::real_order rvv_order() const { return {rvv::real_order::fftpack, !r2h, r2h!=forward}; }
#endif

  template <typename T0, typename T, size_t vlen> void operator () (
    const multi_iter<vlen> &it, const cndarr<T0> &in, ndarr<T0> &out, T * buf,
    const pocketfft_r<T0> &plan, T0 fct) const
    {
    copy_input(it, in, buf);
    if ((!r2h) && forward)
      for (size_t i=2; i<it.length_out(); i+=2)
        buf[i] = -buf[i];
    plan.exec(buf, fct, r2h);
    if (r2h && (!forward))
      for (size_t i=2; i<it.length_out(); i+=2)
        buf[i] = -buf[i];
    copy_output(it, buf, out);
    }
  };

template<typename T> void c2c(const shape_t &shape, const stride_t &stride_in,
  const stride_t &stride_out, const shape_t &axes, bool forward,
  const std::complex<T> *data_in, std::complex<T> *data_out, T fct,
  size_t nthreads=1)
  {
  if (util::prod(shape)==0) return;
  util::sanity_check(shape, stride_in, stride_out, data_in==data_out, axes);
  cndarr<cmplx<T>> ain(data_in, shape, stride_in);
  ndarr<cmplx<T>> aout(data_out, shape, stride_out);
  general_nd<pocketfft_c<T>>(ain, aout, axes, fct, nthreads, ExecC2C{forward});
  }

template<typename T> void dct(const shape_t &shape,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  int type, const T *data_in, T *data_out, T fct, bool ortho, size_t nthreads=1)
  {
  if ((type<1) || (type>4)) POCKETFFT_THROW(std::invalid_argument("invalid DCT type"));
  if (util::prod(shape)==0) return;
  util::sanity_check(shape, stride_in, stride_out, data_in==data_out, axes);
  cndarr<T> ain(data_in, shape, stride_in);
  ndarr<T> aout(data_out, shape, stride_out);
  const ExecDcst exec{ortho, type, true};
  if (type==1)
    general_nd<T_dct1<T>>(ain, aout, axes, fct, nthreads, exec);
  else if (type==4)
    general_nd<T_dcst4<T>>(ain, aout, axes, fct, nthreads, exec);
  else
    general_nd<T_dcst23<T>>(ain, aout, axes, fct, nthreads, exec);
  }

template<typename T> void dst(const shape_t &shape,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  int type, const T *data_in, T *data_out, T fct, bool ortho, size_t nthreads=1)
  {
  if ((type<1) || (type>4)) POCKETFFT_THROW(std::invalid_argument("invalid DST type"));
  if (util::prod(shape)==0) return;
  util::sanity_check(shape, stride_in, stride_out, data_in==data_out, axes);
  cndarr<T> ain(data_in, shape, stride_in);
  ndarr<T> aout(data_out, shape, stride_out);
  const ExecDcst exec{ortho, type, false};
  if (type==1)
    general_nd<T_dst1<T>>(ain, aout, axes, fct, nthreads, exec);
  else if (type==4)
    general_nd<T_dcst4<T>>(ain, aout, axes, fct, nthreads, exec);
  else
    general_nd<T_dcst23<T>>(ain, aout, axes, fct, nthreads, exec);
  }

template<typename T> void r2c(const shape_t &shape_in,
  const stride_t &stride_in, const stride_t &stride_out, size_t axis,
  bool forward, const T *data_in, std::complex<T> *data_out, T fct,
  size_t nthreads=1)
  {
  if (util::prod(shape_in)==0) return;
  util::sanity_check(shape_in, stride_in, stride_out, false, axis);
  cndarr<T> ain(data_in, shape_in, stride_in);
  shape_t shape_out(shape_in);
  shape_out[axis] = shape_in[axis]/2 + 1;
  ndarr<cmplx<T>> aout(data_out, shape_out, stride_out);
  general_r2c(ain, aout, axis, forward, fct, nthreads);
  }

template<typename T> void r2c(const shape_t &shape_in,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  bool forward, const T *data_in, std::complex<T> *data_out, T fct,
  size_t nthreads=1)
  {
  if (util::prod(shape_in)==0) return;
  util::sanity_check(shape_in, stride_in, stride_out, false, axes);
  r2c(shape_in, stride_in, stride_out, axes.back(), forward, data_in, data_out,
    fct, nthreads);
  if (axes.size()==1) return;

  shape_t shape_out(shape_in);
  shape_out[axes.back()] = shape_in[axes.back()]/2 + 1;
  auto newaxes = shape_t{axes.begin(), --axes.end()};
  c2c(shape_out, stride_out, stride_out, newaxes, forward, data_out, data_out,
    T(1), nthreads);
  }

template<typename T> void c2r(const shape_t &shape_out,
  const stride_t &stride_in, const stride_t &stride_out, size_t axis,
  bool forward, const std::complex<T> *data_in, T *data_out, T fct,
  size_t nthreads=1)
  {
  if (util::prod(shape_out)==0) return;
  util::sanity_check(shape_out, stride_in, stride_out, false, axis);
  shape_t shape_in(shape_out);
  shape_in[axis] = shape_out[axis]/2 + 1;
  cndarr<cmplx<T>> ain(data_in, shape_in, stride_in);
  ndarr<T> aout(data_out, shape_out, stride_out);
  general_c2r(ain, aout, axis, forward, fct, nthreads);
  }

template<typename T> void c2r(const shape_t &shape_out,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  bool forward, const std::complex<T> *data_in, T *data_out, T fct,
  size_t nthreads=1)
  {
  if (util::prod(shape_out)==0) return;
  if (axes.size()==1)
    return c2r(shape_out, stride_in, stride_out, axes[0], forward,
      data_in, data_out, fct, nthreads);
  util::sanity_check(shape_out, stride_in, stride_out, false, axes);
  auto shape_in = shape_out;
  shape_in[axes.back()] = shape_out[axes.back()]/2 + 1;
  auto nval = util::prod(shape_in);
  stride_t stride_inter(shape_in.size());
  stride_inter.back() = sizeof(cmplx<T>);
  for (int i=int(shape_in.size())-2; i>=0; --i)
    stride_inter[size_t(i)] =
      stride_inter[size_t(i+1)]*ptrdiff_t(shape_in[size_t(i+1)]);
  arr<std::complex<T>> tmp(nval);
  auto newaxes = shape_t{axes.begin(), --axes.end()};
  c2c(shape_in, stride_in, stride_inter, newaxes, forward, data_in, tmp.data(),
    T(1), nthreads);
  c2r(shape_out, stride_inter, stride_out, axes.back(), forward,
    tmp.data(), data_out, fct, nthreads);
  }

template<typename T> void r2r_fftpack(const shape_t &shape,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  bool real2hermitian, bool forward, const T *data_in, T *data_out, T fct,
  size_t nthreads=1)
  {
  if (util::prod(shape)==0) return;
  util::sanity_check(shape, stride_in, stride_out, data_in==data_out, axes);
  cndarr<T> ain(data_in, shape, stride_in);
  ndarr<T> aout(data_out, shape, stride_out);
  general_nd<pocketfft_r<T>>(ain, aout, axes, fct, nthreads,
    ExecR2R{real2hermitian, forward});
  }

template<typename T> void r2r_separable_hartley(const shape_t &shape,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  const T *data_in, T *data_out, T fct, size_t nthreads=1)
  {
  if (util::prod(shape)==0) return;
  util::sanity_check(shape, stride_in, stride_out, data_in==data_out, axes);
  cndarr<T> ain(data_in, shape, stride_in);
  ndarr<T> aout(data_out, shape, stride_out);
  general_nd<pocketfft_r<T>>(ain, aout, axes, fct, nthreads, ExecHartley{},
    false);
  }

template<typename T> void r2r_genuine_hartley(const shape_t &shape,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  const T *data_in, T *data_out, T fct, size_t nthreads=1)
  {
  if (util::prod(shape)==0) return;
  if (axes.size()==1)
    return r2r_separable_hartley(shape, stride_in, stride_out, axes, data_in,
      data_out, fct, nthreads);
  util::sanity_check(shape, stride_in, stride_out, data_in==data_out, axes);
  shape_t tshp(shape);
  tshp[axes.back()] = tshp[axes.back()]/2+1;
  arr<std::complex<T>> tdata(util::prod(tshp));
  stride_t tstride(shape.size());
  tstride.back()=sizeof(std::complex<T>);
  for (size_t i=tstride.size()-1; i>0; --i)
    tstride[i-1]=tstride[i]*ptrdiff_t(tshp[i]);
  r2c(shape, stride_in, tstride, axes, true, data_in, tdata.data(), fct, nthreads);
  cndarr<cmplx<T>> atmp(tdata.data(), tshp, tstride);
  ndarr<T> aout(data_out, shape, stride_out);
  simple_iter iin(atmp);
  rev_iter iout(aout, axes);
  while(iin.remaining()>0)
    {
    auto v = atmp[iin.ofs()];
    aout[iout.ofs()] = v.r+v.i;
    aout[iout.rev_ofs()] = v.r-v.i;
    iin.advance(); iout.advance();
    }
  }

template<typename T> void r2r_separable_fht(const shape_t &shape,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  const T *data_in, T *data_out, T fct, size_t nthreads=1)
  {
  if (util::prod(shape)==0) return;
  util::sanity_check(shape, stride_in, stride_out, data_in==data_out, axes);
  cndarr<T> ain(data_in, shape, stride_in);
  ndarr<T> aout(data_out, shape, stride_out);
  general_nd<pocketfft_r<T>>(ain, aout, axes, fct, nthreads, ExecFHT{},
    false);
  }

template<typename T> void r2r_genuine_fht(const shape_t &shape,
  const stride_t &stride_in, const stride_t &stride_out, const shape_t &axes,
  const T *data_in, T *data_out, T fct, size_t nthreads=1)
  {
  if (util::prod(shape)==0) return;
  if (axes.size()==1)
    return r2r_separable_fht(shape, stride_in, stride_out, axes, data_in,
      data_out, fct, nthreads);
  util::sanity_check(shape, stride_in, stride_out, data_in==data_out, axes);
  shape_t tshp(shape);
  tshp[axes.back()] = tshp[axes.back()]/2+1;
  arr<std::complex<T>> tdata(util::prod(tshp));
  stride_t tstride(shape.size());
  tstride.back()=sizeof(std::complex<T>);
  for (size_t i=tstride.size()-1; i>0; --i)
    tstride[i-1]=tstride[i]*ptrdiff_t(tshp[i]);
  r2c(shape, stride_in, tstride, axes, true, data_in, tdata.data(), fct, nthreads);
  cndarr<cmplx<T>> atmp(tdata.data(), tshp, tstride);
  ndarr<T> aout(data_out, shape, stride_out);
  simple_iter iin(atmp);
  rev_iter iout(aout, axes);
  while(iin.remaining()>0)
    {
    auto v = atmp[iin.ofs()];
    aout[iout.ofs()] = v.r-v.i;
    aout[iout.rev_ofs()] = v.r+v.i;
    iin.advance(); iout.advance();
    }
  }

#ifdef POCKETFFT_RVV
} // namespace POCKETFFT_RVV_ABI
#endif
} // namespace detail

using detail::FORWARD;
using detail::BACKWARD;
using detail::shape_t;
using detail::stride_t;
using detail::c2c;
using detail::c2r;
using detail::r2c;
using detail::r2r_fftpack;
using detail::r2r_separable_hartley;
using detail::r2r_genuine_hartley;
using detail::r2r_separable_fht;
using detail::r2r_genuine_fht;
using detail::dct;
using detail::dst;

} // namespace pocketfft

#undef POCKETFFT_NOINLINE
#undef POCKETFFT_RESTRICT

#endif // POCKETFFT_HDRONLY_H
