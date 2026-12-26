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
//
// Functions for one row or one block of rows have the word `inline` as well. It is a hint for GCC,
// which then folds larger functions into their callers at -O3. With few lines, a call takes a part
// of the time that counts.

#undef POCKETFFT_RVV
#undef POCKETFFT_RVV_ABI
#undef POCKETFFT_RVV_MODE
#undef POCKETFFT_RVV_NAME_THREADS
#undef POCKETFFT_RVV_NAME_PLANS
#undef POCKETFFT_RVV_NAME_CACHE
#undef POCKETFFT_RVV_NAME_CACHE_OF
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
// define __riscv_vector as well; they are not enough. clang 17 announces version 0.12 of the
// intrinsics, too, but lacks those that make a pair of vectors.
#    if defined(__riscv_v_intrinsic) && (__riscv_v_intrinsic >= 12000) && \
        defined(__riscv_v_elen_fp) && (__riscv_v_elen_fp >= 64) &&        \
        (!defined(__clang__) || (__clang_major__ >= 18))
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
#    define POCKETFFT_RVV_NAME_CACHE_OF(size) _cache##size
#    define POCKETFFT_RVV_NAME_CACHE(size) POCKETFFT_RVV_NAME_CACHE_OF(size)
#    define POCKETFFT_RVV_NAME_PLANS POCKETFFT_RVV_NAME_CACHE(POCKETFFT_CACHE_SIZE)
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
// With the engine, plans have other members than without. This namespace keeps them apart from
// those of other files or libraries in the same program that were compiled without it, with other
// options, or with another version.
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
// The engine groups lines by itself, and the generic vector code is not compiled. Here, VLEN only
// tells programs from how many lines on one call for all of them pays off; NumPy asks for it.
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

#if defined(POCKETFFT_NO_VECTORS)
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
    arr &operator=(arr &&other) noexcept  // the engine's plans are moved together with pocketfft_c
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
    vlen = 1;  // single lines are vectorized, too: a thread need not have a batch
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
  // Threads of the program: this function calls its second argument with 0, ..., nthreads-1, waits
  // for all of them and passes exceptions on. The calling thread may be one of them, so that it gets
  // its number back at the end.
  POCKETFFT_THREAD_MAP(nthreads, [&f, nthreads](size_t i)
    {
    struct restore_at_end
      {
      size_t id=thread_id(), num=num_threads();
      ~restore_at_end() { thread_id() = id; num_threads() = num; }
      } former;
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
//    clang 18. Such a program needs a CPU with V in any case.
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

// Whether this process may use the engine. The environment variable POCKETFFT_DISABLE_RVV, with any
// value, selects the scalar code.
inline bool can_use_v()
  {
#if defined(__linux__)
  if (std::getenv("POCKETFFT_DISABLE_RVV")) return false;
  // V is bit 'V' - 'A' of AT_HWCAP. The kernel sets it if this process may use vectors.
  const unsigned long v_bit = 1UL << ('V' - 'A');
  return ((getauxval(AT_HWCAP) & v_bit) != 0) && has_ratified_v();
#else
  return true;  // compiled with V, see config.h: the program needs a CPU with V anyway
#endif
  }

// The same, found out only once. pocketfft_hdronly.h asks this before it calls anything else in
// this namespace, so a program compiled without V is safe on a CPU without V.
inline bool enabled()
  {
  static const bool yes = can_use_v();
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

// Whether there are vector instructions for numbers of type T0
template<typename T0>
constexpr bool is_vectorized()
  {
  return std::is_same<T0, double>::value || std::is_same<T0, float>::value;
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
// command line, for all files of a program alike: the first one to a power of two from 256 on, the
// second one to a multiple of 256.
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

// What a convolution for n elements costs, in cycles for as many elements as a register holds.
// First a lower bound for 2^lg <= n < 2^(lg+1): if even this is too much, the search for the best
// length is left out. It has to fit butterfly_cost(). There radix 4 is the cheapest one with 6.5/2
// cycles per factor of 2, which is 13 for the two transforms of 2n elements; 38 is the least that
// comes in addition, at n = 16. Then the three multiplications besides the two transforms.
inline double min_convolution_cost(size_t lg) { return double(38 + 13 * lg); }
constexpr double convolution_product_cost() { return 8; }

// Cycles per element of the pass over real numbers for an odd length, with radix ip
inline double real_pass_cost(size_t ip) { return 5 + 0.45 * double(ip); }

// ---- lines in lock step ----

// A prime factor p costs a pass in lock step O(p) per element. Lengths with a larger one are
// transformed line by line.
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
// The same for type 4 of even length, which is a complex transform of half the length
template<typename T0>
constexpr size_t max_dct4_length()
  {
  return max_dct_length<T0>() / 2;
  }

// Real transforms of odd length and cosine and sine transforms of types 2 and 3 gain less from lock
// step than others. They need so many lines, however these lie.
constexpr size_t min_lines_for_small_gain() { return 4; }

// A vector costs the same however few lines are in it. So lines that lie side by side have to fill
// more than half a vector, and long ones that must be transposed more than three quarters of the
// lanes of all vectors that they need.
constexpr bool fill_half(size_t lines, size_t lanes) { return 2 * lines > lanes; }
constexpr bool fill_three_quarters(size_t lines, size_t lanes) { return 4 * lines > 3 * lanes; }

// ---- memory ----

constexpr size_t cache_line_bytes() { return 64; }

// Addresses at a distance of a multiple of this compete for the same set of an L1 cache. It is the
// size of one way: of 32 KiB with 8 ways, or of 64 KiB with 16.
constexpr size_t cache_way_bytes() { return 4096; }

// Scratch memory that a function has on the stack: enough for one line of 128 complex numbers of
// type double. For such lines malloc would take a good part of the time.
constexpr size_t stack_scratch_bytes() { return 4096; }

// The most scratch memory that a thread keeps for its next transform. It stays allocated until the
// thread ends.
constexpr size_t max_kept_scratch_bytes() { return size_t(1) << 20; }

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
  static constexpr T sqrt2() { return T(1.414213562373095048801688724209698L); }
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
//
// In the vector code R is a class vector_ops<T, LMUL> and vl the number of lanes in use. Distances
// are in elements of T, strides in bytes. A complex vector is a pair of variables such as ar and
// ai, its real and its imaginary part: a struct cannot hold vectors whose length is unknown at
// compile time, and GCC 14 copies the parts of a register tuple back and forth.

// ---- the legs of a butterfly in memory ----

// These classes read or write leg j of a butterfly, a + i*b. They know where lane 0 of leg 0 is and
// the distances to the next leg and the next lane; without lane_distance, lanes are consecutive.
// from_lane(k) is the same without the first k lanes.

// Real and imaginary parts in separate arrays
template<typename R>
struct in_split
  {
  using T = typename R::T;
  using vec = typename R::vec;
  const T *re, *im;
  ptrdiff_t leg_distance;

  POCKETFFT_RVV_INLINE in_split from_lane(size_t k) const { return {re + k, im + k, leg_distance}; }
  POCKETFFT_RVV_INLINE void get(ptrdiff_t j, vec &a, vec &b, size_t vl) const
    {
    a = R::load(re + j * leg_distance, vl);
    b = R::load(im + j * leg_distance, vl);
    }
  };

template<typename R>
struct in_split_strided
  {
  using T = typename R::T;
  using vec = typename R::vec;
  const T *re, *im;
  ptrdiff_t leg_distance, lane_distance;

  POCKETFFT_RVV_INLINE in_split_strided from_lane(size_t k) const
    {
    const ptrdiff_t offset = ptrdiff_t(k) * lane_distance;
    return {re + offset, im + offset, leg_distance, lane_distance};
    }
  POCKETFFT_RVV_INLINE void get(ptrdiff_t j, vec &a, vec &b, size_t vl) const
    {
    const ptrdiff_t stride = lane_distance * ptrdiff_t(sizeof(T));
    a = R::load_strided(re + j * leg_distance, stride, vl);
    b = R::load_strided(im + j * leg_distance, stride, vl);
    }
  };

// Interleaved complex numbers; swap: exchange real and imaginary parts
template<typename R, bool swap>
struct in_interleaved
  {
  using T = typename R::T;
  using vec = typename R::vec;
  const T *p;
  ptrdiff_t leg_distance;

  POCKETFFT_RVV_INLINE in_interleaved from_lane(size_t k) const
    {
    return {p + 2 * k, leg_distance};
    }
  POCKETFFT_RVV_INLINE void get(ptrdiff_t j, vec &a, vec &b, size_t vl) const
    {
    const auto parts = R::load_interleaved(p + j * leg_distance, vl);
    a = swap ? R::get1(parts) : R::get0(parts);
    b = swap ? R::get0(parts) : R::get1(parts);
    }
  };

template<typename R>
struct out_split
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *re, *im;
  ptrdiff_t leg_distance;

  POCKETFFT_RVV_INLINE out_split from_lane(size_t k) const
    {
    return {re + k, im + k, leg_distance};
    }
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    R::store(re + j * leg_distance, a, vl);
    R::store(im + j * leg_distance, b, vl);
    }
  };

template<typename R>
struct out_split_strided
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *re, *im;
  ptrdiff_t leg_distance, lane_distance;

  POCKETFFT_RVV_INLINE out_split_strided from_lane(size_t k) const
    {
    const ptrdiff_t offset = ptrdiff_t(k) * lane_distance;
    return {re + offset, im + offset, leg_distance, lane_distance};
    }
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    const ptrdiff_t stride = lane_distance * ptrdiff_t(sizeof(T));
    R::store_strided(re + j * leg_distance, stride, a, vl);
    R::store_strided(im + j * leg_distance, stride, b, vl);
    }
  };

// scale: multiply by fct
template<typename R, bool swap, bool scale>
struct out_interleaved
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *p;
  ptrdiff_t leg_distance;
  T fct;

  POCKETFFT_RVV_INLINE out_interleaved from_lane(size_t k) const
    {
    return {p + 2 * k, leg_distance, fct};
    }
  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    if (scale)
      {
      a = R::mul(a, fct, vl);
      b = R::mul(b, fct, vl);
      }
    if (swap)
      R::store_interleaved(p + j * leg_distance, b, a, vl);
    else
      R::store_interleaved(p + j * leg_distance, a, b, vl);
    }
  };

// ---- twiddle factors ----

// The outputs j > 0 of a butterfly are multiplied by the conjugates of twiddle factors. A table of
// these consists of chunks of so many lanes: first the cosines of leg 1 for all lanes of the chunk,
// then its sines, then those of leg 2, and so on. The lanes of a chunk fill 128 bytes, a vector of
// 1024 bits, on every CPU: a core may use a plan that another one with other vectors has made.
template<typename T>
constexpr ptrdiff_t twiddle_chunk()
  {
  return ptrdiff_t(128 / sizeof(T));
  }

// These classes multiply output j, a + i*b, by the conjugate of its twiddle factor.

// All factors are 1, as in the butterflies for i = 0.
struct twiddle_none
  {
  template<typename R>
  POCKETFFT_RVV_INLINE void apply(ptrdiff_t, typename R::vec &, typename R::vec &, size_t) const
    {
    }
  };

// Every lane has a factor of its own. w points to lane 0 of leg 1 in a table.
template<typename T>
struct twiddle_per_lane
  {
  const T *w;

  template<typename R>
  POCKETFFT_RVV_INLINE void apply(
      ptrdiff_t j, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    const typename R::vec cosines = R::load(w + (2 * j - 2) * twiddle_chunk<T>(), vl);
    const typename R::vec sines = R::load(w + (2 * j - 1) * twiddle_chunk<T>(), vl);
    multiply_conj<R>(a, b, cosines, sines, a, b, vl);
    }
  };

// All lanes have the same factor, which is read from the table for each vector.
template<typename T>
struct twiddle_shared
  {
  const T *w;

  POCKETFFT_RVV_INLINE T cos(ptrdiff_t j) const { return w[(2 * j - 2) * twiddle_chunk<T>()]; }
  POCKETFFT_RVV_INLINE T sin(ptrdiff_t j) const { return w[(2 * j - 1) * twiddle_chunk<T>()]; }
  template<typename R>
  POCKETFFT_RVV_INLINE void apply(
      ptrdiff_t j, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    multiply_conj<R>(a, b, cos(j), sin(j), a, b, vl);
    }
  };

// The same, read once for several vectors: the factors of the legs 1 to N
template<typename T, size_t N>
struct twiddle_shared_loaded
  {
  T cosines[N], sines[N];

  template<typename R>
  POCKETFFT_RVV_INLINE void apply(
      ptrdiff_t j, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    multiply_conj<R>(a, b, cosines[j - 1], sines[j - 1], a, b, vl);
    }
  };

// ---- what a butterfly works with ----

// Reads, multiplies and writes the legs of a butterfly for vl lanes.
template<typename Ops, typename In, typename Out, typename Twiddles>
struct butterfly_io
  {
  using R = Ops;
  using vec = typename R::vec;
  size_t vl;
  In in;
  Out out;
  Twiddles twiddles;

  // Loads and stores do not move across this. GCC's scheduler moves all loads of a butterfly to its
  // beginning and all stores to its end, and starts all sums at the same time. The larger radices
  // have no registers left for that.
  static POCKETFFT_RVV_INLINE void fence()
    {
#if !defined(__clang__)
    __asm__ volatile("" : : : "memory");
#endif
    }

  // a = input j
  POCKETFFT_RVV_INLINE void read(ptrdiff_t j, vec &ar, vec &ai) const
    {
    in.get(j, ar, ai, vl);
    fence();
    }
  // p = input j + input k, q = input j - input k
  POCKETFFT_RVV_INLINE void read_pair(
      ptrdiff_t j, ptrdiff_t k, vec &pr, vec &pi, vec &qr, vec &qi) const
    {
    vec ar, ai, br, bi;
    read(j, ar, ai);
    read(k, br, bi);
    pr = R::add(ar, br, vl);
    pi = R::add(ai, bi, vl);
    qr = R::sub(ar, br, vl);
    qi = R::sub(ai, bi, vl);
    }

  // output 0 = a; it has no twiddle factor
  POCKETFFT_RVV_INLINE void write_first(vec ar, vec ai) const
    {
    out.put(0, ar, ai, vl);
    fence();
    }
  // output j = a, times its twiddle factor
  POCKETFFT_RVV_INLINE void write(ptrdiff_t j, vec ar, vec ai) const
    {
    twiddles.template apply<R>(j, ar, ai, vl);
    out.put(j, ar, ai, vl);
    fence();
    }
  // output j = u - i*v and output k = u + i*v, times their twiddle factors
  POCKETFFT_RVV_INLINE void write_pair(
      ptrdiff_t j, ptrdiff_t k, vec ur, vec ui, vec vr, vec vi) const
    {
    write(j, R::add(ur, vi, vl), R::sub(ui, vr, vl));
    write(k, R::sub(ur, vi, vl), R::add(ui, vr, vl));
    }
  };
// ---- end pocketfft_rvv/access.h ----
// ---- begin pocketfft_rvv/butterflies.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the complex butterflies, one source for each radix.
//
// They calculate the forward transform; the backward one is the same with real and imaginary parts
// exchanged. All inputs are read before the first output is written, so a pass may work in place.
// The object io is a butterfly_io. lmul is the register group that a pass may use: 2 if that leaves
// enough registers for the variables of the butterfly, otherwise 1.

struct radix2
  {
  static constexpr size_t ip = 2, lmul = 2;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using vec = typename R::vec;
    const size_t vl = io.vl;
    vec ar, ai, br, bi;
    io.read(0, ar, ai);
    io.read(1, br, bi);
    io.write_first(R::add(ar, br, vl), R::add(ai, bi, vl));
    io.write(1, R::sub(ar, br, vl), R::sub(ai, bi, vl));
    }
  };

struct radix4
  {
  static constexpr size_t ip = 4, lmul = 2;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using vec = typename R::vec;
    const size_t vl = io.vl;
    vec pr, pi, qr, qi, sr, si, tr, ti;
    io.read_pair(0, 2, pr, pi, qr, qi);
    io.read_pair(1, 3, sr, si, tr, ti);
    io.write_first(R::add(pr, sr, vl), R::add(pi, si, vl));
    io.write(1, R::add(qr, ti, vl), R::sub(qi, tr, vl));  // q - i*t
    io.write(2, R::sub(pr, sr, vl), R::sub(pi, si, vl));
    io.write(3, R::sub(qr, ti, vl), R::add(qi, tr, vl));  // q + i*t
    }
  };

struct radix8
  {
  static constexpr size_t ip = 8, lmul = 1;

  // With w = exp(-pi i/4) and the transforms e of the even and o of the odd inputs,
  //   output k = e_k + w^k o_k,   output k+4 = e_k - w^k o_k,   0 <= k < 4
  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = io.vl;
    vec pr, pi, qr, qi, sr, si, tr, ti;
    io.read_pair(1, 5, pr, pi, qr, qi);
    io.read_pair(3, 7, sr, si, tr, ti);
    const vec o0r = R::add(pr, sr, vl), o0i = R::add(pi, si, vl);
    const vec o2r = R::sub(pr, sr, vl), o2i = R::sub(pi, si, vl);
    const vec ur = R::add(qr, ti, vl), ui = R::sub(qi, tr, vl);  // q - i*t
    const vec vr = R::sub(qr, ti, vl), vi = R::add(qi, tr, vl);  // q + i*t
    // o1 and o3 contain w = (1-i) * sqrt(1/2). The factor w^2 = -i of o2 and o3 follows at the end.
    constexpr T sqrt_half = constants<T>::sqrt_half();
    const vec o1r = R::mul(R::add(ur, ui, vl), sqrt_half, vl);
    const vec o1i = R::mul(R::sub(ui, ur, vl), sqrt_half, vl);
    const vec o3r = R::mul(R::add(vr, vi, vl), sqrt_half, vl);
    const vec o3i = R::mul(R::sub(vi, vr, vl), sqrt_half, vl);

    io.read_pair(0, 4, pr, pi, qr, qi);
    io.read_pair(2, 6, sr, si, tr, ti);
    const vec e0r = R::add(pr, sr, vl), e0i = R::add(pi, si, vl);
    const vec e2r = R::sub(pr, sr, vl), e2i = R::sub(pi, si, vl);
    const vec e1r = R::add(qr, ti, vl), e1i = R::sub(qi, tr, vl);
    const vec e3r = R::sub(qr, ti, vl), e3i = R::add(qi, tr, vl);

    io.write_first(R::add(e0r, o0r, vl), R::add(e0i, o0i, vl));
    io.write(1, R::add(e1r, o1r, vl), R::add(e1i, o1i, vl));
    io.write(2, R::add(e2r, o2i, vl), R::sub(e2i, o2r, vl));
    io.write(3, R::add(e3r, o3i, vl), R::sub(e3i, o3r, vl));
    io.write(4, R::sub(e0r, o0r, vl), R::sub(e0i, o0i, vl));
    io.write(5, R::sub(e1r, o1r, vl), R::sub(e1i, o1i, vl));
    io.write(6, R::sub(e2r, o2i, vl), R::add(e2i, o2r, vl));
    io.write(7, R::sub(e3r, o3i, vl), R::add(e3i, o3r, vl));
    }
  };

// ---- odd radices ----

// With ip = 2h+1, a = input 0, and the sums p_j = input j + input ip-j and the differences
// q_j = input j - input ip-j for 1 <= j <= h, the outputs k and ip-k are u_k -+ i*v_k with
//   u_k = a + sum_j cos(2 pi jk/ip) p_j,   v_k = sum_j sin(2 pi jk/ip) q_j,   1 <= k <= h.
// c1, s1, c2, ... are cos and sin of 2 pi/ip, 4 pi/ip, ... up to h; beyond that c_(ip-m) = c_m and
// s_(ip-m) = -s_m.

// sum + x*c + y*d + ... for vectors x, y, ... and numbers c, d, ...
template<typename R>
POCKETFFT_RVV_INLINE typename R::vec add_products(size_t, typename R::vec sum)
  {
  return sum;
  }
template<typename R, typename... More>
POCKETFFT_RVV_INLINE typename R::vec add_products(
    size_t vl, typename R::vec sum, typename R::vec x, typename R::T c, More... more)
  {
  return add_products<R>(vl, R::fma(sum, x, c, vl), more...);
  }

// x*c + y*d + ...
template<typename R, typename... More>
POCKETFFT_RVV_INLINE typename R::vec sum_products(
    size_t vl, typename R::vec x, typename R::T c, More... more)
  {
  return add_products<R>(vl, R::mul(x, c, vl), more...);
  }

struct radix3
  {
  static constexpr size_t ip = 3, lmul = 2;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    const size_t vl = io.vl;
    constexpr T s1 = constants<T>::sin1_3();
    vec ar, ai, pr, pi, qr, qi;
    io.read(0, ar, ai);
    io.read_pair(1, 2, pr, pi, qr, qi);
    io.write_first(R::add(ar, pr, vl), R::add(ai, pi, vl));
    const vec ur = R::fms(ar, pr, T(0.5), vl), ui = R::fms(ai, pi, T(0.5), vl);
    io.write_pair(1, 2, ur, ui, R::mul(qr, s1, vl), R::mul(qi, s1, vl));
    }
  };

struct radix5
  {
  static constexpr size_t ip = 5, lmul = 1;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    using K = constants<T>;
    const size_t vl = io.vl;
    constexpr T c1 = K::cos1_5(), c2 = K::cos2_5(), s1 = K::sin1_5(), s2 = K::sin2_5();
    vec ar, ai, p1r, p1i, q1r, q1i, p2r, p2i, q2r, q2i;
    io.read(0, ar, ai);
    io.read_pair(1, 4, p1r, p1i, q1r, q1i);
    io.read_pair(2, 3, p2r, p2i, q2r, q2i);
    const vec xr = R::add(ar, p1r, vl), xi = R::add(ai, p1i, vl);
    io.write_first(R::add(xr, p2r, vl), R::add(xi, p2i, vl));

    const vec u1r = add_products<R>(vl, ar, p1r, c1, p2r, c2);
    const vec u1i = add_products<R>(vl, ai, p1i, c1, p2i, c2);
    const vec v1r = sum_products<R>(vl, q1r, s1, q2r, s2);
    const vec v1i = sum_products<R>(vl, q1i, s1, q2i, s2);
    io.write_pair(1, 4, u1r, u1i, v1r, v1i);
    const vec u2r = add_products<R>(vl, ar, p1r, c2, p2r, c1);
    const vec u2i = add_products<R>(vl, ai, p1i, c2, p2i, c1);
    const vec v2r = sum_products<R>(vl, q1r, s2, q2r, -s1);
    const vec v2i = sum_products<R>(vl, q1i, s2, q2i, -s1);
    io.write_pair(2, 3, u2r, u2i, v2r, v2i);
    }
  };

struct radix7
  {
  static constexpr size_t ip = 7, lmul = 1;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    using K = constants<T>;
    const size_t vl = io.vl;
    constexpr T c1 = K::cos1_7(), c2 = K::cos2_7(), c3 = K::cos3_7();
    constexpr T s1 = K::sin1_7(), s2 = K::sin2_7(), s3 = K::sin3_7();
    vec ar, ai, p1r, p1i, q1r, q1i, p2r, p2i, q2r, q2i, p3r, p3i, q3r, q3i;
    io.read(0, ar, ai);
    io.read_pair(1, 6, p1r, p1i, q1r, q1i);
    io.read_pair(2, 5, p2r, p2i, q2r, q2i);
    io.read_pair(3, 4, p3r, p3i, q3r, q3i);
    const vec xr = R::add(ar, p1r, vl), xi = R::add(ai, p1i, vl);
    const vec yr = R::add(p2r, p3r, vl), yi = R::add(p2i, p3i, vl);
    io.write_first(R::add(xr, yr, vl), R::add(xi, yi, vl));

    const vec u1r = add_products<R>(vl, ar, p1r, c1, p2r, c2, p3r, c3);
    const vec u1i = add_products<R>(vl, ai, p1i, c1, p2i, c2, p3i, c3);
    const vec v1r = sum_products<R>(vl, q1r, s1, q2r, s2, q3r, s3);
    const vec v1i = sum_products<R>(vl, q1i, s1, q2i, s2, q3i, s3);
    io.write_pair(1, 6, u1r, u1i, v1r, v1i);
    const vec u2r = add_products<R>(vl, ar, p1r, c2, p2r, c3, p3r, c1);
    const vec u2i = add_products<R>(vl, ai, p1i, c2, p2i, c3, p3i, c1);
    const vec v2r = sum_products<R>(vl, q1r, s2, q2r, -s3, q3r, -s1);
    const vec v2i = sum_products<R>(vl, q1i, s2, q2i, -s3, q3i, -s1);
    io.write_pair(2, 5, u2r, u2i, v2r, v2i);
    const vec u3r = add_products<R>(vl, ar, p1r, c3, p2r, c1, p3r, c2);
    const vec u3i = add_products<R>(vl, ai, p1i, c3, p2i, c1, p3i, c2);
    const vec v3r = sum_products<R>(vl, q1r, s3, q2r, -s1, q3r, s2);
    const vec v3i = sum_products<R>(vl, q1i, s3, q2i, -s1, q3i, s2);
    io.write_pair(3, 4, u3r, u3i, v3r, v3i);
    }
  };

struct radix11
  {
  static constexpr size_t ip = 11, lmul = 1;

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    using K = constants<T>;
    const size_t vl = io.vl;
    constexpr T c1 = K::cos1_11(), c2 = K::cos2_11(), c3 = K::cos3_11(), c4 = K::cos4_11();
    constexpr T s1 = K::sin1_11(), s2 = K::sin2_11(), s3 = K::sin3_11(), s4 = K::sin4_11();
    constexpr T c5 = K::cos5_11(), s5 = K::sin5_11();
    vec ar, ai, p1r, p1i, p2r, p2i, p3r, p3i, p4r, p4i, p5r, p5i;
    vec q1r, q1i, q2r, q2i, q3r, q3i, q4r, q4i, q5r, q5i;
    io.read(0, ar, ai);
    io.read_pair(1, 10, p1r, p1i, q1r, q1i);
    io.read_pair(2, 9, p2r, p2i, q2r, q2i);
    io.read_pair(3, 8, p3r, p3i, q3r, q3i);
    io.read_pair(4, 7, p4r, p4i, q4r, q4i);
    io.read_pair(5, 6, p5r, p5i, q5r, q5i);
    // The order of the sum is that of real_radix_any, so that element 0 of a spectrum has the same
    // bits, whichever of the two calculates it.
    const vec xr = R::add(p1r, p2r, vl), xi = R::add(p1i, p2i, vl);
    const vec yr = R::add(xr, p3r, vl), yi = R::add(xi, p3i, vl);
    const vec zr = R::add(yr, p4r, vl), zi = R::add(yi, p4i, vl);
    const vec wr = R::add(zr, p5r, vl), wi = R::add(zi, p5i, vl);
    io.write_first(R::add(ar, wr, vl), R::add(ai, wi, vl));

    const vec u1r = add_products<R>(vl, ar, p1r, c1, p2r, c2, p3r, c3, p4r, c4, p5r, c5);
    const vec u1i = add_products<R>(vl, ai, p1i, c1, p2i, c2, p3i, c3, p4i, c4, p5i, c5);
    const vec v1r = sum_products<R>(vl, q1r, s1, q2r, s2, q3r, s3, q4r, s4, q5r, s5);
    const vec v1i = sum_products<R>(vl, q1i, s1, q2i, s2, q3i, s3, q4i, s4, q5i, s5);
    io.write_pair(1, 10, u1r, u1i, v1r, v1i);
    const vec u2r = add_products<R>(vl, ar, p1r, c2, p2r, c4, p3r, c5, p4r, c3, p5r, c1);
    const vec u2i = add_products<R>(vl, ai, p1i, c2, p2i, c4, p3i, c5, p4i, c3, p5i, c1);
    const vec v2r = sum_products<R>(vl, q1r, s2, q2r, s4, q3r, -s5, q4r, -s3, q5r, -s1);
    const vec v2i = sum_products<R>(vl, q1i, s2, q2i, s4, q3i, -s5, q4i, -s3, q5i, -s1);
    io.write_pair(2, 9, u2r, u2i, v2r, v2i);
    const vec u3r = add_products<R>(vl, ar, p1r, c3, p2r, c5, p3r, c2, p4r, c1, p5r, c4);
    const vec u3i = add_products<R>(vl, ai, p1i, c3, p2i, c5, p3i, c2, p4i, c1, p5i, c4);
    const vec v3r = sum_products<R>(vl, q1r, s3, q2r, -s5, q3r, -s2, q4r, s1, q5r, s4);
    const vec v3i = sum_products<R>(vl, q1i, s3, q2i, -s5, q3i, -s2, q4i, s1, q5i, s4);
    io.write_pair(3, 8, u3r, u3i, v3r, v3i);
    const vec u4r = add_products<R>(vl, ar, p1r, c4, p2r, c3, p3r, c1, p4r, c5, p5r, c2);
    const vec u4i = add_products<R>(vl, ai, p1i, c4, p2i, c3, p3i, c1, p4i, c5, p5i, c2);
    const vec v4r = sum_products<R>(vl, q1r, s4, q2r, -s3, q3r, s1, q4r, s5, q5r, -s2);
    const vec v4i = sum_products<R>(vl, q1i, s4, q2i, -s3, q3i, s1, q4i, s5, q5i, -s2);
    io.write_pair(4, 7, u4r, u4i, v4r, v4i);
    const vec u5r = add_products<R>(vl, ar, p1r, c5, p2r, c1, p3r, c4, p4r, c2, p5r, c3);
    const vec u5i = add_products<R>(vl, ai, p1i, c5, p2i, c1, p3i, c4, p4i, c2, p5i, c3);
    const vec v5r = sum_products<R>(vl, q1r, s5, q2r, -s1, q3r, s4, q4r, -s2, q5r, s3);
    const vec v5i = sum_products<R>(vl, q1i, s5, q2i, -s1, q3i, s4, q4i, -s2, q5i, s3);
    io.write_pair(5, 6, u5r, u5i, v5r, v5i);
    }
  };

// Any other odd radix, and 1, which changes nothing. There are not enough registers for the p_j and
// q_j, so they go through scratch memory.
template<typename T>
struct radix_any
  {
  static constexpr size_t lmul = 1;
  size_t ip;
  const T *roots;  // cos and sin of 2 pi j/ip in roots[2*j] and roots[2*j+1], 0 <= j < ip
  T *pairs;        // scratch memory for 2*(ip-1) vectors: p_1, q_1, p_2, q_2, ...

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    const size_t h = ip / 2;
    typename IO::vec ar, ai, sum_r, sum_i;
    io.read(0, ar, ai);
    add_and_store_pairs(io, ar, ai, sum_r, sum_i);
    io.write_first(sum_r, sum_i);
    // Two pairs of outputs in each sweep over the p_j and q_j. If h is odd, the last sweep has the
    // same pair twice. At -O3 GCC 14 calculates it once, but not if min_size() hides the condition.
    for (size_t k = 1; k <= h; k += 2)
      write_pairs(io, ar, ai, k, k < h ? k + 1 : k);
    }

  private:
  // Reads all inputs but a and stores the p_j and q_j. The sum is that of a and all p_j, made of
  // partial sums: see pairs_per_partial_sum().
  template<typename IO, typename vec>
  POCKETFFT_RVV_INLINE void add_and_store_pairs(
      const IO &io, vec ar, vec ai, vec &sum_r, vec &sum_i) const
    {
    using R = typename IO::R;
    constexpr size_t part = pairs_per_partial_sum();
    const size_t vl = io.vl, h = ip / 2;
    T *to = pairs;
    sum_r = ar;
    sum_i = ai;
    size_t j = 1, k = ip - 1;  // two inputs that belong together
    while (j <= h)
      {
      const size_t end = min_size(j + part, h + 1);
      vec partial_r = R::set(T(0), vl), partial_i = partial_r;
      for (; j < end; ++j, --k, to += 4 * vl)
        {
        vec pr, pi, qr, qi;
        io.read_pair(ptrdiff_t(j), ptrdiff_t(k), pr, pi, qr, qi);
        R::store(to, pr, vl);
        R::store(to + vl, pi, vl);
        R::store(to + 2 * vl, qr, vl);
        R::store(to + 3 * vl, qi, vl);
        partial_r = R::add(partial_r, pr, vl);
        partial_i = R::add(partial_i, pi, vl);
        }
      sum_r = R::add(sum_r, partial_r, vl);
      sum_i = R::add(sum_i, partial_i, vl);
      }
    }

  // Calculates u_k and v_k for k = k1 and k = k2, which may be the same, and writes these outputs.
  template<typename IO, typename vec>
  POCKETFFT_RVV_INLINE void write_pairs(const IO &io, vec ar, vec ai, size_t k1, size_t k2) const
    {
    using R = typename IO::R;
    const size_t vl = io.vl, h = ip / 2;
    size_t m1 = k1, m2 = k2;  // j*k1 and j*k2 modulo ip
    const T *from = pairs;
    vec pr = R::load(from, vl), pi = R::load(from + vl, vl);
    vec qr = R::load(from + 2 * vl, vl), qi = R::load(from + 3 * vl, vl);
    vec u1r = R::fma(ar, pr, cos(m1), vl), u1i = R::fma(ai, pi, cos(m1), vl);
    vec u2r = R::fma(ar, pr, cos(m2), vl), u2i = R::fma(ai, pi, cos(m2), vl);
    vec v1r = R::mul(qr, sin(m1), vl), v1i = R::mul(qi, sin(m1), vl);
    vec v2r = R::mul(qr, sin(m2), vl), v2i = R::mul(qi, sin(m2), vl);
    for (size_t j = 2; j <= h; ++j)
      {
      from += 4 * vl;
      m1 += k1;
      if (m1 >= ip) m1 -= ip;
      m2 += k2;
      if (m2 >= ip) m2 -= ip;
      pr = R::load(from, vl);
      pi = R::load(from + vl, vl);
      qr = R::load(from + 2 * vl, vl);
      qi = R::load(from + 3 * vl, vl);
      u1r = R::fma(u1r, pr, cos(m1), vl);
      u1i = R::fma(u1i, pi, cos(m1), vl);
      u2r = R::fma(u2r, pr, cos(m2), vl);
      u2i = R::fma(u2i, pi, cos(m2), vl);
      v1r = R::fma(v1r, qr, sin(m1), vl);
      v1i = R::fma(v1i, qi, sin(m1), vl);
      v2r = R::fma(v2r, qr, sin(m2), vl);
      v2i = R::fma(v2i, qi, sin(m2), vl);
      }
    io.write_pair(ptrdiff_t(k1), ptrdiff_t(ip - k1), u1r, u1i, v1r, v1i);
    if (k2 != k1) io.write_pair(ptrdiff_t(k2), ptrdiff_t(ip - k2), u2r, u2i, v2r, v2i);
    }

  POCKETFFT_RVV_INLINE T cos(size_t j) const { return roots[2 * j]; }
  POCKETFFT_RVV_INLINE T sin(size_t j) const { return roots[2 * j + 1]; }
  };

// ---- the butterfly for a radix ----

// Calls function(butterfly, ...) with the butterfly for this radix; any, a radix_any, if it has
// none of its own. This is a macro because a function template such as pass_first cannot be an
// argument.
#define POCKETFFT_RVV_FOR_RADIX(radix, any, function, ...) \
  do                                                       \
    switch (radix)                                         \
      {                                                    \
    case 2: function(radix2(), __VA_ARGS__); break;        \
    case 3: function(radix3(), __VA_ARGS__); break;        \
    case 4: function(radix4(), __VA_ARGS__); break;        \
    case 5: function(radix5(), __VA_ARGS__); break;        \
    case 7: function(radix7(), __VA_ARGS__); break;        \
    case 8: function(radix8(), __VA_ARGS__); break;        \
    case 11: function(radix11(), __VA_ARGS__); break;      \
    default: function(any, __VA_ARGS__);                   \
      }                                                    \
    while (0)
// ---- end pocketfft_rvv/butterflies.h ----
// ---- begin pocketfft_rvv/memory.h ----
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
// ---- end pocketfft_rvv/memory.h ----
// ---- begin pocketfft_rvv/roots.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: roots of unity and tables of them. Plans are often made for a single
// transform, so this has to be fast. All calculations are in double precision.

// ---- vectors of double, stored as T0 ----

POCKETFFT_RVV_INLINE void store_rounded(double *p, vfloat64m2_t a, size_t vl)
  {
  vector_ops<double, 2>::store(p, a, vl);
  }
POCKETFFT_RVV_INLINE void store_rounded(float *p, vfloat64m2_t a, size_t vl)
  {
  vector_ops<float, 1>::store(p, __riscv_vfncvt_f_f_w_f32m1(a, vl), vl);
  }

POCKETFFT_RVV_INLINE void store_rounded_interleaved(
    double *p, vfloat64m2_t a, vfloat64m2_t b, size_t vl)
  {
  vector_ops<double, 2>::store_interleaved(p, a, b, vl);
  }
POCKETFFT_RVV_INLINE void store_rounded_interleaved(
    float *p, vfloat64m2_t a, vfloat64m2_t b, size_t vl)
  {
  vector_ops<float, 1>::store_interleaved(
      p, __riscv_vfncvt_f_f_w_f32m1(a, vl), __riscv_vfncvt_f_f_w_f32m1(b, vl), vl);
  }

// ---- cosine and sine ----

// sin and cos of x + x_low for 0 <= x <= pi/4, where x_low is what x lacks in precision. Both need
// z + z_low = x*x and half_z = z/2, so these are arguments. The polynomials are those of
// __kernel_sin and __kernel_cos in fdlibm:
//   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//   Developed at SunSoft, a Sun Microsystems, Inc. business.
//   Permission to use, copy, modify, and distribute this software is freely granted, provided that
//   this notice is preserved.

// p*z + c, a step of Horner's scheme
POCKETFFT_RVV_INLINE vfloat64m2_t horner_step(vfloat64m2_t p, vfloat64m2_t z, double c, size_t vl)
  {
  return __riscv_vfadd(__riscv_vfmul(p, z, vl), c, vl);
  }

POCKETFFT_RVV_INLINE vfloat64m2_t kernel_sin(
    vfloat64m2_t x, vfloat64m2_t x_low, vfloat64m2_t z, vfloat64m2_t half_z, size_t vl)
  {
  using R = vector_ops<double, 2>;
  vfloat64m2_t p = R::mul(z, 1.58969099521155010221e-10, vl);
  p = __riscv_vfadd(p, -2.50507602534068634195e-08, vl);
  p = horner_step(p, z, 2.75573137070700676789e-06, vl);
  p = horner_step(p, z, -1.98412698298579493134e-04, vl);
  p = horner_step(p, z, 8.33333333332248946124e-03, vl);
  p = horner_step(p, z, -1.66666666666666324348e-01, vl);
  // x + (x_low - x_low*z/2 + z*x*p)
  vfloat64m2_t rest = R::fms(x_low, half_z, x_low, vl);
  rest = R::fma(rest, R::mul(z, x, vl), p, vl);
  return R::add(x, rest, vl);
  }

POCKETFFT_RVV_INLINE vfloat64m2_t kernel_cos(vfloat64m2_t x, vfloat64m2_t x_low, vfloat64m2_t z,
    vfloat64m2_t z_low, vfloat64m2_t half_z, size_t vl)
  {
  using R = vector_ops<double, 2>;
  vfloat64m2_t p = R::mul(z, -1.13596475577881948265e-11, vl);
  p = __riscv_vfadd(p, 2.08757232129817482790e-09, vl);
  p = horner_step(p, z, -2.75573143513906633035e-07, vl);
  p = horner_step(p, z, 2.48015872894767294178e-05, vl);
  p = horner_step(p, z, -1.38888888888741095749e-03, vl);
  p = horner_step(p, z, 4.16666666666666019037e-02, vl);
  // c + ((1 - c) - z/2 + z*z*p - x*x_low - z_low/2) with c = 1 - z/2, rounded
  const vfloat64m2_t c = __riscv_vfrsub(half_z, 1., vl);
  vfloat64m2_t rest = R::sub(__riscv_vfrsub(c, 1., vl), half_z, vl);
  rest = R::fma(rest, R::mul(z, z, vl), p, vl);
  rest = R::fms(rest, x, x_low, vl);
  rest = R::fms(rest, z_low, 0.5, vl);
  return R::add(c, rest, vl);
  }

// An angle in octant o is o*pi/4 + x if o is even and (o+1)*pi/4 - x if it is odd, with x between 0
// and pi/4. Its cosine is cos_sign * cos(x) and its sine sin_sign * sin(x); if swap, these are its
// sine and its cosine.
struct octant
  {
  double cos_sign, sin_sign;
  bool swap;

  static octant number(size_t o)
    {
    static const octant octants[8] = {{1, 1, false}, {1, 1, true}, {1, -1, true}, {-1, 1, false},
        {-1, -1, false}, {-1, -1, true}, {-1, 1, true}, {1, -1, false}};
    return octants[o % 8];
    }
  };

// ---- roots of unity ----

// Cosine and sine, interleaved, of `count` angles in one octant. The x of angle t is
// (first + t*step) * (unit + unit_low), where unit_low has the bits that unit cannot hold.
template<typename T0>
POCKETFFT_RVV_TARGET void roots_in_octant(T0 *w, size_t count, double first, double step,
    double unit, double unit_low, const octant place)
  {
  using R = vector_ops<double, 2>;
  using vec = R::vec;
  for (size_t t = 0, vl; t < count; t += vl)
    {
    vl = R::setvl(count - t);
    const vec lane = __riscv_vfcvt_f_xu_v_f64m2(__riscv_vid_v_u64m2(vl), vl);
    // first and step are integers, so units is exact.
    const vec units = __riscv_vfadd(R::mul(lane, step, vl), first + double(t) * step, vl);
    const vec x = R::mul(units, unit, vl);
    const vec x_low = R::fma(R::fmsr(x, units, unit, vl), units, unit_low, vl);
    const vec z = R::mul(x, x, vl), half_z = R::mul(z, 0.5, vl);
    const vec z_low = __riscv_vfmsac(z, x, x, vl);
    const vec s = R::mul(kernel_sin(x, x_low, z, half_z, vl), place.sin_sign, vl);
    const vec c = R::mul(kernel_cos(x, x_low, z, z_low, half_z, vl), place.cos_sign, vl);
    if (place.swap)
      store_rounded_interleaved(w + 2 * t, s, c, vl);
    else
      store_rounded_interleaved(w + 2 * t, c, s, vl);
    }
  }

// The entries 0 ... last of roots_of_unity(), each of them calculated
template<typename T0>
void calculate_roots(T0 *w, size_t n, size_t last, size_t m)
  {
  // The angles are multiples of pi/(4n): that of entry t is 8*m*t units, and an octant has n units.
  const double quarter_pi = 7.85398163397448278999e-01, quarter_pi_low = 3.06161699786838301793e-17;
  const double octant_units = double(n), unit = quarter_pi / octant_units;
  const double unit_low =
      (std::fma(-unit, octant_units, quarter_pi) + quarter_pi_low) / octant_units;
  size_t t = 0;
  for (size_t o = 0; t <= last; ++o)
    {
    const size_t end = std::min((o + 1) * n / (8 * m), last) + 1;
    if (end == t) continue;  // no entry in this octant
    const bool odd = (o & 1) != 0;
    const double first = odd ? double((o + 1) * n - 8 * m * t) : double(8 * m * t - o * n);
    const double step = odd ? -8 * double(m) : 8 * double(m);
    roots_in_octant(w + 2 * t, end - t, first, step, unit, unit_low, octant::number(o));
    t = end;
    }
  }

// The entries begin ... last from others: entry t is entry center-t, with cosine and sine exchanged
// if swap, and then multiplied by the signs
template<typename T0>
POCKETFFT_RVV_TARGET void mirror_roots(
    T0 *w, size_t begin, size_t last, size_t center, bool swap, T0 cos_sign, T0 sin_sign)
  {
  using R = vector_ops<T0, 1>;
  const T0 *const source = w + 2 * (center - begin);
  const T0 *const cosines = source + (swap ? 1 : 0), *const sines = source + (swap ? 0 : 1);
  const ptrdiff_t back = -ptrdiff_t(2 * sizeof(T0));
  for (size_t t = 0, vl, count = last + 1 - begin; t < count; t += vl)
    {
    vl = R::setvl(count - t);
    const auto c = R::mul(R::load_strided(cosines - 2 * t, back, vl), cos_sign, vl);
    const auto s = R::mul(R::load_strided(sines - 2 * t, back, vl), sin_sign, vl);
    R::store_interleaved(w + 2 * (begin + t), c, s, vl);
    }
  }

// Entry t is w[2t], w[2t+1] = cos, sin of 2 pi m*t/n, for 0 <= t <= last, where m*last <= n.
template<typename T0>
void roots_of_unity(T0 *w, size_t n, size_t last, size_t m = 1)
  {
  const bool divisible_by_8 = (n & 7) == 0, even = (n & 1) == 0;
  // With m = 1, symmetry saves most of the work: the entries up to an angle of pi/4, pi/2 or pi are
  // calculated, depending on n, and each mirror_roots() doubles the range.
  size_t done = last;
  if (m == 1) done = std::min(last, divisible_by_8 ? n / 8 : even ? n / 4 : n / 2);
  calculate_roots(w, n, done, m);
  if (divisible_by_8 && done < last)
    {
    const size_t next = std::min(last, n / 4);
    mirror_roots(w, done + 1, next, n / 4, true, T0(1), T0(1));
    done = next;
    }
  if (even && done < last)
    {
    const size_t next = std::min(last, n / 2);
    mirror_roots(w, done + 1, next, n / 2, false, T0(-1), T0(1));
    done = next;
    }
  if (done < last) mirror_roots(w, done + 1, last, n, false, T0(1), T0(-1));
  }

// The same table, with the common factors 2 of m and n cancelled: often m becomes 1, and most of
// the entries follow from symmetry.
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

// ---- tables ----

// (cosines + i*sines)[l] = (a + i*b)[l] * (c + i*s) for 0 <= l < count
template<typename T0>
POCKETFFT_RVV_TARGET void rotate(
    T0 *cosines, T0 *sines, const double *a, const double *b, double c, double s, size_t count)
  {
  using R = vector_ops<double, 2>;
  for (size_t l = 0, vl; l < count; l += vl)
    {
    vl = R::setvl(count - l);
    R::vec re, im;
    multiply<R>(R::load(a + l, vl), R::load(b + l, vl), c, s, re, im, vl);
    store_rounded(cosines + l, re, vl);
    store_rounded(sines + l, im, vl);
    }
  }

// Copies root number j*i of an interleaved table for each leg first <= j < end and each lane
// i < lanes: the cosines of leg j to target + (j-first)*leg_distance, its sines sine_distance
// further on.
template<typename T0>
void gather_legs(T0 *target, size_t leg_distance, size_t sine_distance, const T0 *roots,
    size_t first, size_t end, size_t lanes)
  {
  for (size_t j = first; j < end; ++j, target += leg_distance)
    gather_split(target, target + sine_distance, roots, ptrdiff_t(2 * j * sizeof(T0)), lanes);
  }

// Fills a table with cos and sin of 2 pi m*j*i/n for the legs first <= j < end and the lanes
// 0 <= i < lanes, where m*j*i < n. The lanes are in chunks of twiddle_chunk(): the cosines of leg j
// for the lanes of chunk q are at w + q*chunk_distance + (j-first)*leg_distance, and its sines
// sine_distance further on.
template<typename T0>
void root_table(T0 *w, size_t chunk_distance, size_t leg_distance, size_t sine_distance, size_t n,
    size_t first, size_t end, size_t lanes, size_t m = 1)
  {
  const size_t chunk = size_t(twiddle_chunk<T0>()), legs = end - first;
  if (lanes <= chunk)
    {
    const size_t last = (end - 1) * (lanes - 1);
    scratch_memory<T0> memory;
    T0 *const roots = memory.get(2 * (last + 1));
    reduced_roots_of_unity(roots, n, last, m);
    gather_legs(w, leg_distance, sine_distance, roots, first, end, lanes);
    return;
    }
  // Lane i = chunk*q + r of leg j needs root number j*i: the product of root j*r of a fine table
  // and root j*q of a coarse one, whose roots are `chunk` times as far apart. The first chunk has
  // fine roots only, and every chunk is the first one times coarse roots.
  const size_t last_fine = (end - 1) * (chunk - 1);
  const size_t last_coarse = (end - 1) * ((lanes - 1) / chunk);
  scratch_memory<double> memory;
  double *const fine = memory.get(2 * (last_fine + 1) + 2 * (last_coarse + 1) + 2 * legs * chunk);
  double *const coarse = fine + 2 * (last_fine + 1);
  double *const first_chunk = coarse + 2 * (last_coarse + 1);
  reduced_roots_of_unity(fine, n, last_fine, m);
  reduced_roots_of_unity(coarse, n, last_coarse, chunk * m);
  gather_legs(first_chunk, 2 * chunk, chunk, fine, first, end, chunk);
  for (size_t q = 0; q * chunk < lanes; ++q, w += chunk_distance)
    for (size_t j = 0; j < legs; ++j)
      {
      const double *const cosines = first_chunk + 2 * j * chunk;
      const double *const root = coarse + 2 * q * (first + j);
      T0 *const target = w + j * leg_distance;
      rotate(target, target + sine_distance, cosines, cosines + chunk, root[0], root[1],
          std::min(chunk, lanes - q * chunk));
      }
  }

// ---- the twiddle factors of a pass ----

// A table in the format that twiddle_chunk() describes: for each of the ido lanes the factors of
// `legs` legs
template<typename T0>
struct twiddle_table
  {
  const T0 *w;
  size_t legs;

  static size_t size(size_t legs, size_t ido)
    {
    return 2 * legs * round_up(ido, size_t(twiddle_chunk<T0>()));
    }
  // The chunk whose first lane is i
  POCKETFFT_RVV_INLINE const T0 *chunk(size_t i) const { return w + 2 * legs * i; }
  // The factors of lane i
  POCKETFFT_RVV_INLINE twiddle_shared<T0> at(size_t i) const
    {
    const size_t lane = i & size_t(twiddle_chunk<T0>() - 1);
    return {chunk(i - lane) + lane};
    }
  };

// Fills such a table for the legs first <= j < end with cos and sin of 2 pi j*i/n for lane i.
template<typename T0>
void pass_twiddles(T0 *w, size_t n, size_t first, size_t end, size_t ido)
  {
  const size_t chunk = size_t(twiddle_chunk<T0>());
  root_table(w, 2 * (end - first) * chunk, 2 * chunk, chunk, n, first, end, ido);
  }
// ---- end pocketfft_rvv/roots.h ----
// ---- begin pocketfft_rvv/passes.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes over one line, in Stockham's order.
//
// The butterfly for i and k reads leg j at k + l1*(i + ido*j) and writes it to k + l1*(j + ip*i),
// 0 <= i < ido, 0 <= k < l1. Its twiddle factors depend on i and j only. So lanes along k are
// consecutive and have the same factors. Lanes along i are l1 or more elements apart and have
// factors of their own; they are for a small l1, as in the first pass, where it is 1.

// Whether so many lanes fit one register. Then a loop over them uses one, because the price of a
// group of registers does not depend on the number of its active lanes.
template<typename T0>
POCKETFFT_RVV_INLINE bool fits_one_register(size_t lanes)
  {
  return lanes <= vector_ops<T0, 1>::vlmax();
  }

// The same for lanes with twiddle factors of their own, which are done chunk by chunk
template<typename T0>
POCKETFFT_RVV_INLINE bool chunk_fits_one_register(size_t lanes)
  {
  return fits_one_register<T0>(min_size(lanes, size_t(twiddle_chunk<T0>())));
  }

// Twiddle factors for several vectors of lanes: loaded, or left in the table for radix_any, which
// has too many of them
template<typename Butterfly, typename T>
POCKETFFT_RVV_INLINE twiddle_shared_loaded<T, Butterfly::ip - 1> load_twiddles(
    const Butterfly &, twiddle_shared<T> factors)
  {
  twiddle_shared_loaded<T, Butterfly::ip - 1> loaded;
  for (size_t j = 1; j < Butterfly::ip; ++j)
    {
    loaded.cosines[j - 1] = factors.cos(ptrdiff_t(j));
    loaded.sines[j - 1] = factors.sin(ptrdiff_t(j));
    }
  return loaded;
  }
template<typename T>
POCKETFFT_RVV_INLINE twiddle_shared<T> load_twiddles(
    const radix_any<T> &, twiddle_shared<T> factors)
  {
  return factors;
  }

// ---- loops over lanes ----

// All lanes have the same twiddle factors.
template<typename R, typename Butterfly, typename In, typename Out, typename Twiddles>
POCKETFFT_RVV_INLINE void run_lanes(const Butterfly &butterfly, size_t lanes, const In &in,
    const Out &out, const Twiddles &twiddles)
  {
  for (size_t k = 0, vl; k < lanes; k += vl)
    {
    vl = R::setvl(lanes - k);
    butterfly.run(
        butterfly_io<R, In, Out, Twiddles>{vl, in.from_lane(k), out.from_lane(k), twiddles});
    }
  }

// The lanes run along i and have twiddle factors of their own.
template<typename R, typename T0, typename Butterfly, typename In>
POCKETFFT_RVV_INLINE void run_lanes_along_i(const Butterfly &butterfly, size_t ido, const In &in,
    const out_split_strided<R> &out, const twiddle_table<T0> &twiddles)
  {
  const size_t chunk = size_t(twiddle_chunk<T0>());
  for (size_t begin = 0; begin < ido; begin += chunk)
    {
    const T0 *w = twiddles.chunk(begin);
    for (size_t i = begin, vl, end = min_size(begin + chunk, ido); i < end; i += vl, w += vl)
      {
      vl = R::setvl(end - i);
      butterfly.run(butterfly_io<R, In, out_split_strided<R>, twiddle_per_lane<T0>>{
          vl, in.from_lane(i), out.from_lane(i), {w}});
      }
    }
  }

// ---- passes ----

// Interleaved numbers occur only at the two ends of a transform: pass_first can read them, and
// pass_last writes them. These two use single registers for all radices, because several cores
// charge segment loads and stores of a group more than their share.

// The first pass; in: in_interleaved or in_split
template<typename T0, typename Butterfly, typename In>
POCKETFFT_RVV_TARGET void pass_first(const Butterfly butterfly, size_t ido, const In in, T0 *out_re,
    T0 *out_im, const twiddle_table<T0> twiddles)
  {
  using R = vector_ops<T0, 1>;
  const out_split_strided<R> out{out_re, out_im, 1, ptrdiff_t(butterfly.ip)};
  run_lanes_along_i<R>(butterfly, ido, in, out, twiddles);
  }

// A pass between separate arrays, with lanes along k. Those for i begin l1*i elements after those
// for 0 in the input, and l1*ip*i elements in the output. pass_middle_with() uses the registers R,
// and pass_middle() chooses them.
template<typename R, typename T0, typename Butterfly>
POCKETFFT_RVV_INLINE void pass_middle_with(const Butterfly &butterfly, size_t ido, size_t l1,
    const T0 *in_re, const T0 *in_im, T0 *out_re, T0 *out_im, const twiddle_table<T0> &twiddles)
  {
  const in_split<R> in{in_re, in_im, ptrdiff_t(l1 * ido)};
  const out_split<R> out{out_re, out_im, ptrdiff_t(l1)};
  run_lanes<R>(butterfly, l1, in, out, twiddle_none());
  for (size_t i = 1; i < ido; ++i)
    run_lanes<R>(butterfly, l1, in.from_lane(l1 * i), out.from_lane(l1 * butterfly.ip * i),
        load_twiddles(butterfly, twiddles.at(i)));
  }
template<typename T0, typename Butterfly>
POCKETFFT_RVV_TARGET void pass_middle(const Butterfly butterfly, size_t ido, size_t l1,
    const T0 *in_re, const T0 *in_im, T0 *out_re, T0 *out_im, const twiddle_table<T0> twiddles)
  {
  if ((Butterfly::lmul == 1) || fits_one_register<T0>(l1))
    pass_middle_with<vector_ops<T0, 1>>(butterfly, ido, l1, in_re, in_im, out_re, out_im, twiddles);
  else
    pass_middle_with<vector_ops<T0, Butterfly::lmul>>(
        butterfly, ido, l1, in_re, in_im, out_re, out_im, twiddles);
  }

// The same with lanes along i
template<typename R, typename T0, typename Butterfly>
POCKETFFT_RVV_INLINE void pass_middle_strided_with(const Butterfly &butterfly, size_t ido,
    size_t l1, const T0 *in_re, const T0 *in_im, T0 *out_re, T0 *out_im,
    const twiddle_table<T0> &twiddles)
  {
  for (size_t k = 0; k < l1; ++k, ++in_re, ++in_im, ++out_re, ++out_im)
    {
    const in_split_strided<R> in{in_re, in_im, ptrdiff_t(l1 * ido), ptrdiff_t(l1)};
    const out_split_strided<R> out{out_re, out_im, ptrdiff_t(l1), ptrdiff_t(l1 * butterfly.ip)};
    run_lanes_along_i<R>(butterfly, ido, in, out, twiddles);
    }
  }
template<typename T0, typename Butterfly>
POCKETFFT_RVV_TARGET void pass_middle_strided(const Butterfly butterfly, size_t ido, size_t l1,
    const T0 *in_re, const T0 *in_im, T0 *out_re, T0 *out_im, const twiddle_table<T0> twiddles)
  {
  if ((Butterfly::lmul == 1) || chunk_fits_one_register<T0>(ido))
    pass_middle_strided_with<vector_ops<T0, 1>>(
        butterfly, ido, l1, in_re, in_im, out_re, out_im, twiddles);
  else
    pass_middle_strided_with<vector_ops<T0, Butterfly::lmul>>(
        butterfly, ido, l1, in_re, in_im, out_re, out_im, twiddles);
  }

// The last pass, whose ido is 1. swap: exchange real and imaginary parts; scale: multiply by fct
template<bool swap, bool scale, typename T0, typename Butterfly>
POCKETFFT_RVV_TARGET void pass_last(
    const Butterfly butterfly, size_t l1, const T0 *in_re, const T0 *in_im, T0 *out, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  run_lanes<R>(butterfly, l1, in_split<R>{in_re, in_im, ptrdiff_t(l1)},
      out_interleaved<R, swap, scale>{out, ptrdiff_t(2 * l1), fct}, twiddle_none());
  }
// ---- end pocketfft_rvv/passes.h ----
// ---- begin pocketfft_rvv/rows.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes over several lines in lock step. The legs of a butterfly are
// rows here, and its lanes are the lines.

// ---- where the rows are ----

// These classes know the first row of a pass and the distances from one leg, one butterfly (row)
// and one block to the next. in<R>() and out<R>() are the legs of the butterfly at an offset from
// the first one, for vl lanes from `lane` on.

// Packed rows in scratch memory: the imaginary parts of vl lanes are vl elements after the real
// ones.
template<typename T0>
struct rows_packed
  {
  T0 *first;
  ptrdiff_t leg_distance, row_distance, block_distance;
  // All bits are set if real and imaginary parts are to be exchanged. With a bool instead,
  // compilers make two copies of the loops.
  size_t swap_mask;

  rows_packed(T0 *rows, ptrdiff_t leg, ptrdiff_t row, ptrdiff_t block, bool swap)
      : first(rows),
        leg_distance(leg),
        row_distance(row),
        block_distance(block),
        swap_mask(size_t(0) - size_t(swap))
    {
    }
  template<typename R>
  POCKETFFT_RVV_INLINE in_split<R> in(ptrdiff_t offset, size_t lane, size_t vl) const
    {
    const T0 *p = first + offset + 2 * lane;
    return {p + (vl & swap_mask), p + (vl & ~swap_mask), leg_distance};
    }
  template<typename R>
  POCKETFFT_RVV_INLINE out_split<R> out(ptrdiff_t offset, size_t lane, size_t vl) const
    {
    T0 *p = first + offset + 2 * lane;
    return {p + (vl & swap_mask), p + (vl & ~swap_mask), leg_distance};
    }
  };

// Rows of real parts and rows of imaginary parts
template<typename T0>
struct rows_split
  {
  T0 *re, *im;
  ptrdiff_t leg_distance, row_distance, block_distance;

  template<typename R>
  POCKETFFT_RVV_INLINE in_split<R> in(ptrdiff_t offset, size_t lane, size_t) const
    {
    return {re + offset + lane, im + offset + lane, leg_distance};
    }
  template<typename R>
  POCKETFFT_RVV_INLINE out_split<R> out(ptrdiff_t offset, size_t lane, size_t) const
    {
    return {re + offset + lane, im + offset + lane, leg_distance};
    }
  };

// Rows of interleaved numbers that a transform reads
template<typename T0>
struct rows_interleaved_in
  {
  const T0 *first;
  ptrdiff_t leg_distance, row_distance, block_distance;

  template<typename R>
  POCKETFFT_RVV_INLINE in_interleaved<R, false> in(ptrdiff_t offset, size_t lane, size_t) const
    {
    return {first + offset + 2 * lane, leg_distance};
    }
  };

// Rows of interleaved numbers that a transform writes, times fct if `scale`. The backward transform
// is the forward one with element k > 0 in row n-k, but element 0 stays in row 0. That is why
// output 0 of a butterfly has an address of its own; output j > 0 goes to others + j*leg_distance.
template<typename R, bool scale>
struct out_first_apart
  {
  using T = typename R::T;
  using vec = typename R::vec;
  T *first, *others;
  ptrdiff_t leg_distance;
  T fct;

  POCKETFFT_RVV_INLINE void put(ptrdiff_t j, vec a, vec b, size_t vl) const
    {
    T *const p = j == 0 ? first : others + j * leg_distance;
    out_interleaved<R, false, scale>{p, 0, fct}.put(0, a, b, vl);
    }
  };
template<typename T0, bool scale>
struct rows_interleaved_out
  {
  T0 *first, *others;
  ptrdiff_t leg_distance, row_distance, block_distance;
  T0 fct;

  template<typename R>
  POCKETFFT_RVV_INLINE out_first_apart<R, scale> out(ptrdiff_t offset, size_t lane, size_t) const
    {
    return {first + offset + 2 * lane, others + offset + 2 * lane, leg_distance, fct};
    }
  };

// ---- the passes ----

// One butterfly for all lanes. The offsets say which one it is in the source and in the target.
template<typename R, typename Butterfly, typename Source, typename Target, typename Twiddles>
POCKETFFT_RVV_INLINE void rows_butterfly(const Butterfly &butterfly, const Source &source,
    ptrdiff_t source_offset, const Target &target, ptrdiff_t target_offset, size_t lanes,
    const Twiddles &twiddles)
  {
  for (size_t lane = 0, vl; lane < lanes; lane += vl)
    {
    vl = R::setvl(lanes - lane);
    const auto in = source.template in<R>(source_offset, lane, vl);
    const auto out = target.template out<R>(target_offset, lane, vl);
    using In = typename std::decay<decltype(in)>::type;
    using Out = typename std::decay<decltype(out)>::type;
    butterfly.run(butterfly_io<R, In, Out, Twiddles>{vl, in, out, twiddles});
    }
  }

// A pass over `blocks` blocks of ido butterflies. Source and target may be the same rows.
template<typename T0, typename Butterfly, typename Source, typename Target>
POCKETFFT_RVV_TARGET inline void rows_pass(const Butterfly butterfly, size_t blocks, size_t ido,
    const Source source, const Target target, size_t lanes, const twiddle_table<T0> twiddles)
  {
  using R = vector_ops<T0, 1>;
  // The arguments are in memory. Without copies, clang loads them after every store.
  const Source from = source;
  const Target to = target;
  for (size_t b = 0; b < blocks; ++b)
    {
    const ptrdiff_t from_block = ptrdiff_t(b) * from.block_distance;
    const ptrdiff_t to_block = ptrdiff_t(b) * to.block_distance;
    rows_butterfly<R>(butterfly, from, from_block, to, to_block, lanes, twiddle_none());
    for (size_t i = 1; i < ido; ++i)
      rows_butterfly<R>(butterfly, from, from_block + ptrdiff_t(i) * from.row_distance, to,
          to_block + ptrdiff_t(i) * to.row_distance, lanes,
          load_twiddles(butterfly, twiddles.at(i)));
    }
  }
// ---- end pocketfft_rvv/rows.h ----
// ---- begin pocketfft_rvv/radices.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the radices of a length, and what passes with them cost.

// The radices of the passes for n elements, in the order of the passes: 8 and 4, then the odd prime
// factors, the largest first, then a single 2. The second pass over a line has as many lanes as the
// first radix says, so a 2 would be a bad beginning. n = 1 has a pass with radix 1, n = 0 has none.
struct radices
  {
  static constexpr size_t max_count = 40;  // 3^40 is the largest power of 3 below 2^64

  size_t n, count;
  size_t radix[max_count];
  size_t largest_any;  // the largest radix without a butterfly of its own, or 0

  // whether a pass with this radix has to use radix_any
  static bool needs_radix_any(size_t ip) { return ip > tuning::max_own_radix(); }

  explicit radices(size_t length) : n(length), count(0), largest_any(0)
    {
    radix[0] = 1;  // for n = 1: radix_any with radix 1 copies its input
    if (n == 0) return;
    size_t rest = n, twos = 0;
    for (; rest % 2 == 0; rest /= 2)
      ++twos;
    // 2^twos = 8^eights * 4^fours, or a single 2
    const size_t fours = (twos == 1) ? 0 : (3 - twos % 3) % 3;
    const size_t eights = (twos - 2 * fours) / 3;
    for (size_t i = 0; i < eights; ++i)
      radix[count++] = 8;
    for (size_t i = 0; i < fours; ++i)
      radix[count++] = 4;

    const size_t first_odd = count;
    for (size_t p = 3; p * p <= rest; p += 2)
      for (; rest % p == 0; rest /= p)
        radix[count++] = p;
    if (rest > 1) radix[count++] = rest;
    if ((count > first_odd) && needs_radix_any(radix[count - 1])) largest_any = radix[count - 1];
    std::reverse(radix + first_odd, radix + count);

    if (twos == 1) radix[count++] = 2;
    if (n == 1) count = 1;
    }
  };

// ---- estimates, to choose between algorithms ----

// The lanes that a loop over `count` elements pays for in a pass with radix ip. A group of
// registers costs the same however few of its lanes are active. The small radices use groups of two
// registers where one is not enough, see fits_one_register().
inline size_t paid_lanes(size_t ip, size_t count, size_t register_lanes)
  {
  const size_t lmul = (ip <= radix4::ip) && (count > register_lanes) ? radix4::lmul : 1;
  const size_t vector_lanes = lmul * register_lanes;
  return (count + vector_lanes - 1) / vector_lanes * vector_lanes;
  }

// Whether a pass between the first and the last one over a line should have its lanes along i
// instead of k. That takes strided loads and stores, but fills the vectors better if l1 is small.
template<typename T0>
bool strided_is_cheaper(size_t ip, size_t l1, size_t ido, size_t register_lanes)
  {
  return (l1 > 1) && (ido > 1) &&
      (l1 * paid_lanes(ip, ido, register_lanes) * tuning::strided_cost<T0>() <
          ido * paid_lanes(ip, l1, register_lanes) * tuning::consecutive_cost());
  }

// What the passes with these radices over one line cost: a rough number of cycles, multiplied by
// the lanes of a register. batch: the same for so many lines at once, see complex_plan.
template<typename T0>
double passes_cost(const radices &factors, size_t batch = 1)
  {
  const size_t register_lanes = lanes_per_register<T0>();
  double cost = 0;
  size_t l1 = batch;
  for (size_t q = 0; q < factors.count; ++q)
    {
    const size_t ip = factors.radix[q], ido = factors.n * batch / (l1 * ip);
    const size_t lanes = std::min(
        l1 * paid_lanes(ip, ido, register_lanes), ido * paid_lanes(ip, l1, register_lanes));
    cost += double(lanes * ip) * tuning::butterfly_cost(ip);
    l1 *= ip;
    }
  return cost;
  }
// ---- end pocketfft_rvv/radices.h ----
// ---- begin pocketfft_rvv/complex_passes.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the passes of a complex transform with their tables.

template<typename T0>
struct complex_pass
  {
  size_t ip, l1, ido;
  bool strided;                // over a single line: see strided_is_cheaper()
  twiddle_table<T0> twiddles;  // empty in the last pass, whose ido is 1
  const T0 *roots;             // cos, sin of 2 pi j/ip if radix_any does this pass, otherwise null

  // for POCKETFFT_RVV_FOR_RADIX; scratch: complex_passes::butterfly_scratch_size() elements
  radix_any<T0> any_radix(T0 *scratch) const { return {ip, roots, scratch}; }
  };

// The passes of a transform of length n, in their order. Several threads can use them at once, also
// on cores whose vectors have another length than on the core that made the tables.
template<typename T0>
class complex_passes
  {
  private:
  size_t n, count;
  size_t largest_any;  // the largest radix that is left to radix_any, or 0
  arr<complex_pass<T0>> passes;
  arr<T0> tables;

  // elements in the tables of one pass
  static size_t twiddles_size(size_t ip, size_t ido)
    {
    return ido > 1 ? twiddle_table<T0>::size(ip - 1, ido) : 0;
    }
  static size_t roots_size(size_t ip) { return radices::needs_radix_any(ip) ? 2 * ip : 0; }

  // makes the tables of a pass at `table` and returns the end of them
  static T0 *make_tables(complex_pass<T0> &pass, T0 *table)
    {
    const size_t ip = pass.ip, ido = pass.ido;
    if (ido > 1)
      {
      pass_twiddles(table, ip * ido, 1, ip, ido);
      pass.twiddles = {table, ip - 1};
      table += twiddles_size(ip, ido);
      }
    if (radices::needs_radix_any(ip))
      {
      roots_of_unity(table, ip, ip - 1);
      pass.roots = table;
      table += roots_size(ip);
      }
    return table;
    }

  public:
  complex_passes() : n(0), count(0), largest_any(0) {}  // no passes at all

  // batch: see complex_plan
  complex_passes(const radices &factors, size_t batch)
      : n(factors.n), count(factors.count), largest_any(factors.largest_any), passes(count)
    {
    const size_t register_lanes = lanes_per_register<T0>();
    size_t size = 0, l1 = 1;
    for (size_t q = 0; q < count; ++q)
      {
      const size_t ip = factors.radix[q], ido = n / (l1 * ip);
      passes[q] = {ip, l1 * batch, ido, strided_is_cheaper<T0>(ip, l1 * batch, ido, register_lanes),
          {nullptr, ip - 1}, nullptr};
      size += twiddles_size(ip, ido) + roots_size(ip);
      l1 *= ip;
      }
    tables.resize(size);
    T0 *table = tables.data();
    for (size_t q = 0; q < count; ++q)
      table = make_tables(passes[q], table);
    }

  size_t length() const { return n; }
  size_t size() const { return count; }
  const complex_pass<T0> &operator[](size_t q) const { return passes[q]; }
  const complex_pass<T0> &last() const { return passes[count - 1]; }

  // Elements of T0 in scratch memory: for the butterflies, for the packed rows of several lines,
  // and for these rows with the butterflies behind them
  size_t butterfly_scratch_size() const { return 2 * largest_any * lanes_per_register<T0>(); }
  size_t rows_size(size_t lanes) const { return 2 * n * lanes; }
  size_t rows_scratch(size_t lanes) const { return rows_size(lanes) + butterfly_scratch_size(); }
  };
// ---- end pocketfft_rvv/complex_passes.h ----
// ---- begin pocketfft_rvv/stockham.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: one complex line by passes in Stockham's order. They sort the result as
// they go, but do not work in place. The backward transform is the forward one with the real and
// imaginary parts exchanged on both sides.

// One line of complex numbers: interleaved or, if that is null, in separate arrays
template<typename T0>
struct line_source
  {
  const T0 *interleaved, *re, *im;
  };

// Scratch memory for one line. The line goes back and forth between two buffers of 2*im_distance
// elements, all of which may be overwritten. It has up to im_distance complex numbers: the real
// parts are at the beginning of a buffer, the imaginary parts im_distance elements further on.
// Behind the buffers is room for the butterflies, complex_passes::butterfly_scratch_size()
// elements.
template<typename T0>
struct pass_buffers
  {
  T0 *scratch;
  size_t im_distance;

  static size_t size(size_t im_distance, size_t behind) { return 4 * im_distance + behind; }
  T0 *first() const { return scratch; }
  T0 *second() const { return scratch + 2 * im_distance; }
  T0 *for_butterflies() const { return scratch + 4 * im_distance; }

  // a buffer that does not contain the line
  T0 *free_buffer(const line_source<T0> &line) const
    {
    return (line.re == first()) || (line.im == first()) ? second() : first();
    }
  };

// All passes but the last one. Returns the line as that one needs it: in separate arrays, which are
// exchanged for the backward transform. Inlined by force, because a call takes as long as a pass
// over a short line, and compilers cannot know that.
template<typename T0>
inline __attribute__((always_inline)) line_source<T0> stockham_first_passes(
    const complex_passes<T0> &passes, line_source<T0> line, bool fwd, pass_buffers<T0> buffers)
  {
  using R = vector_ops<T0, 1>;
  T0 *const scratch = buffers.for_butterflies();
  if (!fwd) std::swap(line.re, line.im);
  for (size_t q = 0; q + 1 < passes.size(); ++q)
    {
    const complex_pass<T0> &pass(passes[q]);
    const ptrdiff_t leg_distance = ptrdiff_t(pass.ido);  // in the first pass, where l1 is 1
    T0 *const re = buffers.free_buffer(line), *const im = re + buffers.im_distance;
    if (line.interleaved != nullptr)
      {
      if (fwd)
        POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_first, pass.ido,
            (in_interleaved<R, false>{line.interleaved, 2 * leg_distance}), re, im, pass.twiddles);
      else
        POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_first, pass.ido,
            (in_interleaved<R, true>{line.interleaved, 2 * leg_distance}), re, im, pass.twiddles);
      }
    else if (pass.l1 == 1)
      POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_first, pass.ido,
          (in_split<R>{line.re, line.im, leg_distance}), re, im, pass.twiddles);
    else if (pass.strided)
      POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_middle_strided, pass.ido,
          pass.l1, line.re, line.im, re, im, pass.twiddles);
    else
      POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_middle, pass.ido, pass.l1,
          line.re, line.im, re, im, pass.twiddles);
    line = {nullptr, re, im};
    }
  if (line.interleaved == nullptr) return line;
  // The only pass is the last one, which does not read interleaved numbers.
  T0 *const re = buffers.first(), *const im = re + buffers.im_distance;
  gather_split(re, im, line.interleaved, ptrdiff_t(2 * sizeof(T0)), passes.length());
  return fwd ? line_source<T0>{nullptr, re, im} : line_source<T0>{nullptr, im, re};
  }

// The transform of the line to interleaved numbers, multiplied by fct. They may overwrite the line.
// Only forward transforms have a version without the multiplication, because backward ones are
// usually normalized.
template<typename T0>
void stockham_to_interleaved(const complex_passes<T0> &passes, line_source<T0> line, T0 *out,
    T0 fct, bool fwd, pass_buffers<T0> buffers)
  {
  line = stockham_first_passes(passes, line, fwd, buffers);
  const complex_pass<T0> &pass(passes.last());
  T0 *const scratch = buffers.for_butterflies();
  if (!fwd)
    POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), (pass_last<true, true>), pass.l1,
        line.re, line.im, out, fct);
  else if (fct != T0(1))
    POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), (pass_last<false, true>), pass.l1,
        line.re, line.im, out, fct);
  else
    POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), (pass_last<false, false>), pass.l1,
        line.re, line.im, out, fct);
  }

// The transform of the line to one of the buffers, whose address it returns. The line may be in the
// other one.
template<typename T0>
T0 *stockham_to_buffer(
    const complex_passes<T0> &passes, line_source<T0> line, bool fwd, pass_buffers<T0> buffers)
  {
  line = stockham_first_passes(passes, line, fwd, buffers);
  const complex_pass<T0> &pass(passes.last());
  T0 *const scratch = buffers.for_butterflies();
  T0 *const buffer = buffers.free_buffer(line);
  T0 *const re = fwd ? buffer : buffer + buffers.im_distance;
  T0 *const im = fwd ? buffer + buffers.im_distance : buffer;
  POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(scratch), pass_middle, 1, pass.l1, line.re,
      line.im, re, im, pass.twiddles);
  return buffer;
  }
// ---- end pocketfft_rvv/stockham.h ----
// ---- begin pocketfft_rvv/complex_lock_step.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: several complex lines by passes in lock step, one lane for each line.
//
// Decimation in frequency, in place and depth first. A pass with radix ip over n rows leaves ip
// blocks of n/ip rows, each of which is a transform of its own, and the passes after it finish one
// block after the other. So a block that fits a cache stays there until it is done.

// Where the last pass writes the rows of the result
template<typename T0>
struct rows_target
  {
  enum place
    {
    scratch,     // the scratch memory of the passes: packed rows in the order of row_index
    split,       // row k at re + k*row_distance and im + k*row_distance
    interleaved  // row k at re + k*row_distance, multiplied by fct
    };
  place where;
  T0 *re, *im;
  ptrdiff_t row_distance;  // in elements of T0
  T0 fct;

  static rows_target to_scratch() { return {scratch, nullptr, nullptr, 0, T0(1)}; }
  static rows_target to_split(T0 *re, T0 *im, ptrdiff_t row_distance)
    {
    return {split, re, im, row_distance, T0(1)};
    }
  static rows_target to_interleaved(T0 *out, ptrdiff_t row_distance, T0 fct)
    {
    return {interleaved, out, nullptr, row_distance, fct};
    }
  };

// The transform of `lanes` lines. The passes work on packed rows in scratch memory, which has room
// for complex_passes::rows_size(lanes) elements. The input is there, or the first pass reads it
// from elsewhere.
//
// The backward transform is the forward one with the real and imaginary parts exchanged on both
// sides. For an interleaved target it is the forward one with element k > 0 in row n-k instead: one
// instruction loads or stores both parts, so exchanging them would take a second version of the
// loops.
//
// Some functions are inlined by force: a call takes as long as a pass over a few short lines, and
// compilers cannot know that.
template<typename T0>
struct lock_step_transform
  {
  const complex_passes<T0> &passes;
  size_t lanes;
  bool fwd;
  rows_target<T0> target;
  T0 *butterfly_scratch;  // complex_passes::butterfly_scratch_size() elements

  // From the packed rows themselves, which are overwritten
  void from_scratch(T0 *packed) const { passes_from(0, packed, 0, 1); }

  // From rows elsewhere, row m at re + m*row_distance and im + m*row_distance. If there is only one
  // pass, the target must be the scratch memory.
  void from_split(const T0 *re, const T0 *im, ptrdiff_t row_distance, T0 *packed) const
    {
    if (swapped()) std::swap(re, im);
    const ptrdiff_t leg_distance = ptrdiff_t(passes[0].ido) * row_distance;
    first_pass(rows_split<const T0>{re, im, leg_distance, row_distance, 0}, packed);
    }

  // The same from interleaved numbers, row m at in + m*row_distance, for a forward transform or an
  // interleaved target
  void from_interleaved(const T0 *in, ptrdiff_t row_distance, T0 *packed) const
    {
    const ptrdiff_t leg_distance = ptrdiff_t(passes[0].ido) * row_distance;
    first_pass(rows_interleaved_in<T0>{in, leg_distance, row_distance, 0}, packed);
    }

  // The whole transform if there is only one pass: from interleaved numbers to interleaved numbers,
  // without packed rows in between
  inline __attribute__((always_inline)) void in_one_pass(const T0 *in, ptrdiff_t row_distance) const
    {
    const rows_interleaved_in<T0> source{in, row_distance, row_distance, 0};
    pass_to_interleaved(passes[0], 1, source, interleaved_rows(0, 0, 1));
    }

  // Which packed row has element k of the spectrum if the target is the scratch memory. For
  // k = d0 + ip0*(d1 + ip1*(d2 + ...)) it is row d0*ido0 + d1*ido1 + d2*ido2 + ..., with ip and ido
  // of the passes 0, 1, 2 and so on. An object stands for one k and can go to its neighbours.
  class row_index
    {
    private:
    const complex_pass<T0> *passes;
    size_t count, current;
    size_t digits[radices::max_count];

    public:
    row_index(const complex_passes<T0> &all, size_t k)
        : passes(&all[0]), count(all.size()), current(0)
      {
      for (size_t q = 0; q < count; ++q)
        {
        digits[q] = k % passes[q].ip;
        k /= passes[q].ip;
        current += digits[q] * passes[q].ido;
        }
      }

    size_t row() const { return current; }

    // to k+1, or from the last element to the first one
    void up()
      {
      for (size_t q = 0; q < count; ++q)
        {
        current += passes[q].ido;
        if (++digits[q] < passes[q].ip) return;
        current -= passes[q].ip * passes[q].ido;
        digits[q] = 0;
        }
      }

    // to k-1, or from the first element to the last one
    void down()
      {
      for (size_t q = 0; q < count; ++q)
        {
        if (digits[q] > 0)
          {
          --digits[q];
          current -= passes[q].ido;
          return;
          }
        digits[q] = passes[q].ip - 1;
        current += digits[q] * passes[q].ido;
        }
      }
    };

  private:
  // whether the packed rows have real and imaginary parts exchanged
  bool swapped() const { return !fwd && (target.where != rows_target<T0>::interleaved); }

  ptrdiff_t packed_row_distance() const { return ptrdiff_t(2 * lanes); }

  // One pass over `blocks` blocks of ido butterflies
  template<typename Source, typename Result>
  inline __attribute__((always_inline)) void run_pass(const complex_pass<T0> &pass, size_t blocks,
      size_t ido, const Source &source, const Result &result) const
    {
    POCKETFFT_RVV_FOR_RADIX(pass.ip, pass.any_radix(butterfly_scratch), rows_pass, blocks, ido,
        source, result, lanes, pass.twiddles);
    }

  // The first pass from elsewhere to the packed rows, and then the others
  template<typename Source>
  void first_pass(const Source &source, T0 *packed) const
    {
    const complex_pass<T0> &pass(passes[0]);
    const ptrdiff_t row = packed_row_distance(), leg = ptrdiff_t(pass.ido) * row;
    run_pass(pass, 1, pass.ido, source, rows_packed<T0>(packed, leg, row, 0, swapped()));
    if (passes.size() > 1) passes_from(1, packed, 0, 1);
    }

  // The passes from q on, over the blocks that one butterfly of pass q-1 has written. Block b
  // yields the elements first + b*step + i*blocks*step of the spectrum, i = 0, 1, 2, ...
  void passes_from(size_t q, T0 *packed, size_t first, size_t step) const
    {
    const complex_pass<T0> &pass(passes[q]);
    const size_t blocks = (q == 0) ? 1 : passes[q - 1].ip;
    if (q + 1 < passes.size())
      {
      const ptrdiff_t row = packed_row_distance(), leg = ptrdiff_t(pass.ido) * row;
      const bool swap = swapped();
      for (size_t b = 0; b < blocks; ++b, packed += ptrdiff_t(pass.ip) * leg)
        {
        run_pass(pass, 1, pass.ido, rows_packed<const T0>(packed, leg, row, 0, swap),
            rows_packed<T0>(packed, leg, row, 0, swap));
        passes_from(q + 1, packed, first + b * step, blocks * step);
        }
      }
    else
      last_pass(pass, blocks, packed, first, step);
    }

  // The last pass over these blocks, which have ip rows each
  inline __attribute__((always_inline)) void last_pass(
      const complex_pass<T0> &pass, size_t blocks, T0 *packed, size_t first, size_t step) const
    {
    const ptrdiff_t row = packed_row_distance(), block = ptrdiff_t(pass.ip) * row;
    const rows_packed<const T0> source(packed, row, row, block, swapped());
    const size_t leg_step = blocks * step;  // n/ip, from one output of a butterfly to the next
    if (target.where == rows_target<T0>::scratch)
      run_pass(pass, blocks, 1, source, rows_packed<T0>(packed, row, row, block, swapped()));
    else if (target.where == rows_target<T0>::split)
      {
      T0 *re = target.re + ptrdiff_t(first) * target.row_distance;
      T0 *im = target.im + ptrdiff_t(first) * target.row_distance;
      if (swapped()) std::swap(re, im);
      const rows_split<T0> result{re, im, ptrdiff_t(leg_step) * target.row_distance, 0,
          ptrdiff_t(step) * target.row_distance};
      run_pass(pass, blocks, 1, source, result);
      }
    else if (fwd || (first > 0))
      packed_to_interleaved(pass, blocks, source, interleaved_rows(first, step, leg_step));
    else
      {
      // Element 0 is the only one that stays in its row, so block 0 is done by itself.
      packed_to_interleaved(pass, 1, source, interleaved_rows(0, 0, leg_step));
      const rows_packed<const T0> others(packed + block, row, row, block, false);
      if (blocks > 1)
        packed_to_interleaved(pass, blocks - 1, others, interleaved_rows(step, step, leg_step));
      }
    }

  // The rows for interleaved results, if output j of the butterfly for block b is the element
  // first + b*step + j*leg_step of the spectrum. Element k > 0 goes to row k or, in the backward
  // transform, to row n-k.
  rows_interleaved_out<T0, true> interleaved_rows(size_t first, size_t step, size_t leg_step) const
    {
    const size_t first_row = fwd ? first : passes.length() - first;
    const ptrdiff_t next_element = fwd ? target.row_distance : -target.row_distance;
    T0 *const others = target.re + ptrdiff_t(first_row) * target.row_distance;
    T0 *const output0 = first == 0 ? target.re : others;
    return {output0, others, ptrdiff_t(leg_step) * next_element, 0, ptrdiff_t(step) * next_element,
        target.fct};
    }

  // The last pass to these rows; it multiplies only if the factor is not 1.
  template<typename Source>
  inline __attribute__((always_inline)) void pass_to_interleaved(const complex_pass<T0> &pass,
      size_t blocks, const Source &source, const rows_interleaved_out<T0, true> &result) const
    {
    if (result.fct != T0(1))
      run_pass(pass, blocks, 1, source, result);
    else
      run_pass(pass, blocks, 1, source,
          rows_interleaved_out<T0, false>{result.first, result.others, result.leg_distance,
              result.row_distance, result.block_distance, result.fct});
    }

  // The same from packed rows. This one is a call, because last_pass() needs it in three places.
  void packed_to_interleaved(const complex_pass<T0> &pass, size_t blocks,
      const rows_packed<const T0> &source, const rows_interleaved_out<T0, true> &result) const
    {
    pass_to_interleaved(pass, blocks, source, result);
    }
  };

#undef POCKETFFT_RVV_FOR_RADIX
// ---- end pocketfft_rvv/complex_lock_step.h ----
// ---- begin pocketfft_rvv/four_step.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: a long complex line as a matrix, by the four-step algorithm.
//
// Every pass over a line that is larger than the L2 cache reads and writes all of it in main
// memory. This algorithm does so only twice. With n = n1*n2, and x[n2*r + j] in row r and column j
// of the matrix,
//   X[k + n1*l] = sum_j exp(-2 pi i jl/n2) exp(-2 pi i jk/n) sum_r exp(-2 pi i rk/n1) x[n2*r + j].
// The first step transforms the columns, a strip of them in lock step, and multiplies the results
// by the twiddle factors exp(-2 pi i jk/n). The second step transforms the rows, whose results are
// the columns of the output.

// Whether a line of n complex numbers is long enough for this
template<typename T0>
constexpr bool is_long_line(size_t n)
  {
  return n >= tuning::long_line_bytes() / (2 * sizeof(T0));
  }

// The number of rows of the matrix: the largest product of radices up to sqrt(n), with at least two
// radices in it and two left over, because lock_step_transform::from_split() needs two passes. 0 if
// there is none. The search goes through the radices recursively: q is the number of the next one,
// `used` that of the radices in the product so far.
inline size_t rows_of_matrix(
    const radices &factors, size_t q = 0, size_t product = 1, size_t used = 0)
  {
  if (q == factors.count) return (used >= 2) && (factors.count >= used + 2) ? product : 0;
  const size_t without = rows_of_matrix(factors, q + 1, product, used);
  const size_t with = product * factors.radix[q];
  if (with > factors.n / with) return without;
  return std::max(without, rows_of_matrix(factors, q + 1, with, used + 1));
  }

// Writes a packed row of a matrix as a column of its transpose: lane l, times exp(-i*(x + y[l]))
// for a sign of 1 or exp(i*(x + y[l])) for a sign of -1, goes to re and im, both l*stride bytes
// further on. The angles are given by their cosines and sines.
template<typename T0>
POCKETFFT_RVV_TARGET inline void transpose_row(const T0 *packed, T0 *re, T0 *im, ptrdiff_t stride,
    const T0 *cos_y, const T0 *sin_y, T0 cos_x, T0 sin_x, T0 sign, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    vec a = R::load(packed + 2 * l, vl), b = R::load(packed + 2 * l + vl, vl);
    const vec cy = R::load(cos_y + l, vl), sy = R::load(sin_y + l, vl);
    // c = cos(x + y), s = sign * sin(x + y)
    const vec c = R::fms(R::mul(cy, cos_x, vl), sy, sin_x, vl);
    const vec s = R::fma(R::mul(sy, sign * cos_x, vl), cy, sign * sin_x, vl);
    multiply_conj<R>(a, b, c, s, a, b, vl);
    R::store_strided(bytes_after_v<T0>(re, ptrdiff_t(l) * stride), stride, a, vl);
    R::store_strided(bytes_after_v<T0>(im, ptrdiff_t(l) * stride), stride, b, vl);
    }
  }

template<typename T0>
class four_step_plan
  {
  private:
  size_t n1, n2;
  complex_passes<T0> column_passes, row_passes;  // transforms of length n1 and n2
  size_t strip;  // so many columns, then so many rows are transformed together; a power of two
  // The twiddle factor of row k and column j is a product: j = s + t with the first column s of a
  // strip and t < strip. strip_roots has cos, sin of 2 pi sk/n: for each strip the cosines of all
  // rows, then the sines. inner_roots has cos, sin of 2 pi tk/n: for each row the cosines of all t,
  // then the sines.
  arr<T0> strip_roots, inner_roots;

  static size_t strip_width(size_t n, size_t n2)
    {
    static_assert((POCKETFFT_RVV_STRIP_BYTES >= tuning::narrow_bytes()) &&
            ((POCKETFFT_RVV_STRIP_BYTES & (POCKETFFT_RVV_STRIP_BYTES - 1)) == 0),
        "POCKETFFT_RVV_STRIP_BYTES must be a power of two, at least 256");
    // Wide strips are easier to prefetch, but take more scratch memory. If the line, the matrix and
    // the result fit a small L2 cache, that should not push them out.
    const bool line_fits_l2 = 6 * n * sizeof(T0) < tuning::small_l2_bytes();
    const bool wide_is_too_large = n2 * POCKETFFT_RVV_STRIP_BYTES > tuning::max_strip_rows_bytes();
    const size_t bytes =
        line_fits_l2 && wide_is_too_large ? tuning::narrow_bytes() : POCKETFFT_RVV_STRIP_BYTES;
    return bytes / (2 * sizeof(T0));
    }

  // The first step. Returns the matrix, in the buffer that does not contain the line.
  const T0 *transform_columns(
      const line_source<T0> &line, bool fwd, const pass_buffers<T0> &buffers) const
    {
    T0 *const matrix = buffers.free_buffer(line), *const scratch = buffers.for_butterflies();
    for (size_t column = 0; column < n2; column += strip)
      {
      const size_t lanes = std::min(strip, n2 - column);
      const lock_step_transform<T0> transform{column_passes, lanes, true,
          rows_target<T0>::to_scratch(), scratch + column_passes.rows_size(lanes)};
      if (line.interleaved != nullptr)
        transform.from_interleaved(line.interleaved + 2 * column, ptrdiff_t(2 * n2), scratch);
      else
        transform.from_split(line.re + column, line.im + column, ptrdiff_t(n2), scratch);
      store_columns(scratch, column, lanes, fwd, matrix);
      }
    return matrix;
    }

  // Multiplies the results for the columns from `column` on by the twiddle factors and stores them
  // in the matrix. That consists of blocks of `strip` rows, one after the other: for each column
  // the real parts of these rows, then the imaginary parts. So the second step reads it from the
  // beginning to the end. In a plain matrix the rows of a block would be spread over addresses n1
  // elements apart, which compete for a few sets of the cache if n1 is a power of two.
  void store_columns(const T0 *packed, size_t column, size_t lanes, bool fwd, T0 *matrix) const
    {
    const T0 *const strip_cos = strip_roots.data() + 2 * n1 * (column / strip);
    const T0 *const strip_sin = strip_cos + n1;
    typename lock_step_transform<T0>::row_index element(column_passes, 0);
    for (size_t k = 0; k < n1; ++k, element.up())
      {
      // Element k of the forward transform is element n1-k of the backward transform.
      const size_t row = fwd || (k == 0) ? k : n1 - k;
      const size_t block = row & ~(strip - 1), block_rows = std::min(strip, n1 - block);
      T0 *const re = matrix + 2 * (block * n2 + column * block_rows) + (row - block);
      const T0 *const inner_cos = inner_roots.data() + 2 * strip * row;
      transpose_row(packed + 2 * element.row() * lanes, re, re + block_rows,
          ptrdiff_t(2 * block_rows * sizeof(T0)), inner_cos, inner_cos + strip, strip_cos[row],
          strip_sin[row], fwd ? T0(1) : T0(-1), lanes);
      }
    }

  // The second step for the block of rows that begins with this one
  void transform_block(
      const T0 *matrix, size_t row, bool fwd, const rows_target<T0> &target, T0 *scratch) const
    {
    const size_t lanes = std::min(strip, n1 - row);
    const T0 *const re = matrix + 2 * row * n2, *const im = re + lanes;
    const lock_step_transform<T0> transform{
        row_passes, lanes, fwd, target, scratch + row_passes.rows_size(lanes)};
    transform.from_split(re, im, ptrdiff_t(2 * lanes), scratch);
    }

  public:
  // rows: rows_of_matrix() for n
  four_step_plan(size_t n, size_t rows)
      : n1(rows),
        n2(n / rows),
        column_passes(radices(n1), 1),
        row_passes(radices(n2), 1),
        strip(strip_width(n, n2))
    {
    const size_t chunk = size_t(twiddle_chunk<T0>()), strips = (n2 + strip - 1) / strip;
    strip_roots.resize(2 * n1 * strips);
    inner_roots.resize(2 * strip * n1);
    root_table(strip_roots.data(), chunk, 2 * n1, n1, n, 0, strips, n1, strip);
    root_table(inner_roots.data(), chunk, 2 * strip, strip, n, 0, n1, strip);
    }

  // Elements of scratch memory behind the two buffers
  size_t scratch_size() const
    {
    return std::max(column_passes.rows_scratch(strip), row_passes.rows_scratch(strip));
    }

  // The transform in two forms, as in stockham.h. They are not inlined, so that the functions that
  // call them for a long line stay small and fast for short lines.

  POCKETFFT_NOINLINE void to_interleaved(
      const line_source<T0> &line, T0 *out, T0 fct, bool fwd, const pass_buffers<T0> &buffers) const
    {
    const T0 *const matrix = transform_columns(line, fwd, buffers);
    for (size_t row = 0; row < n1; row += strip)
      transform_block(matrix, row, fwd,
          rows_target<T0>::to_interleaved(out + 2 * row, ptrdiff_t(2 * n1), fct),
          buffers.for_butterflies());
    }

  POCKETFFT_NOINLINE T0 *to_buffer(
      const line_source<T0> &line, bool fwd, const pass_buffers<T0> &buffers) const
    {
    const T0 *const matrix = transform_columns(line, fwd, buffers);
    T0 *const re = matrix == buffers.first() ? buffers.second() : buffers.first();
    T0 *const im = re + buffers.im_distance;
    for (size_t row = 0; row < n1; row += strip)
      transform_block(matrix, row, fwd,
          rows_target<T0>::to_split(re + row, im + row, ptrdiff_t(n1)), buffers.for_butterflies());
    return re;
    }
  };
// ---- end pocketfft_rvv/four_step.h ----
// ---- begin pocketfft_rvv/complex_plan.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: complex transforms by mixed-radix passes, as the rest of the engine uses
// them.

// ---- several lines at once ----

// Lines in lock step, see lock_step_transform, or a batch of lines. Distances are in elements of
// T0.
template<typename T0>
class complex_plan : public complex_passes<T0>
  {
  public:
  using row_index = typename lock_step_transform<T0>::row_index;
  using complex_passes<T0>::length;
  using complex_passes<T0>::rows_size;

  complex_plan() = default;  // an empty plan

  // batch: the number of lines for transform_batch(); it does not matter for the other functions
  explicit complex_plan(const radices &factors, size_t batch = 1)
      : complex_passes<T0>(factors, batch)
    {
    }
  explicit complex_plan(size_t n, size_t batch = 1) : complex_plan(radices(n), batch) {}

  // Interleaved numbers: element m of line l is at in + m*in_distance + 2*l, that of the result at
  // out + m*out_distance + 2*l and multiplied by fct. Both may be the same memory. scratch:
  // rows_scratch(lanes) elements. Inlined by force, see lock_step_transform.
  inline __attribute__((always_inline)) void transform_rows(const T0 *in, ptrdiff_t in_distance,
      T0 *out, ptrdiff_t out_distance, size_t lanes, T0 fct, bool fwd, T0 *scratch) const
    {
    const rows_target<T0> target = rows_target<T0>::to_interleaved(out, out_distance, fct);
    const bool one_pass = this->size() == 1;
    if (one_pass)
      lock_step(lanes, fwd, target, scratch).in_one_pass(in, in_distance);
    else
      lock_step(lanes, fwd, target, scratch + rows_size(lanes))
          .from_interleaved(in, in_distance, scratch);
    }

  // Packed rows in scratch memory. Element k of the result is in row row_index(*this, k).row().
  // butterfly_scratch: butterfly_scratch_size() elements
  void transform_rows_in_place(T0 *packed, size_t lanes, bool fwd, T0 *butterfly_scratch) const
    {
    if (length() > 1)
      lock_step(lanes, fwd, rows_target<T0>::to_scratch(), butterfly_scratch).from_scratch(packed);
    }

  // The forward transform with the same result at `scratch`, but from rows of real parts at
  // re + m*row_distance and rows of imaginary parts at im + m*row_distance. scratch:
  // rows_scratch(lanes) elements
  void transform_rows_from_split(
      const T0 *re, const T0 *im, ptrdiff_t row_distance, size_t lanes, T0 *scratch) const
    {
    lock_step(lanes, true, rows_target<T0>::to_scratch(), scratch + rows_size(lanes))
        .from_split(re, im, row_distance, scratch);
    }

  // The backward transform from packed rows in natural order at `scratch`, which are overwritten,
  // to rows of real parts at re + k*row_distance and rows of imaginary parts at
  // im + k*row_distance. scratch: rows_scratch(lanes) elements
  void transform_rows_to_split(
      T0 *scratch, size_t lanes, T0 *re, T0 *im, ptrdiff_t row_distance) const
    {
    lock_step(
        lanes, false, rows_target<T0>::to_split(re, im, row_distance), scratch + rows_size(lanes))
        .from_scratch(scratch);
    }

  // A batch of lines, with element m of line b at b + batch*m of separate arrays. The result goes
  // to one of the buffers, whose address it returns. The lines may be in the other one.
  T0 *transform_batch(const line_source<T0> &lines, bool fwd, const pass_buffers<T0> &buffers) const
    {
    return stockham_to_buffer(*this, lines, fwd, buffers);
    }

  private:
  lock_step_transform<T0> lock_step(
      size_t lanes, bool fwd, const rows_target<T0> &target, T0 *butterfly_scratch) const
    {
    return {*this, lanes, fwd, target, butterfly_scratch};
    }
  };

// ---- one line ----

// One line of any length: by passes in Stockham's order or, if it is long, as a matrix
template<typename T0>
class mixed_radix_plan
  {
  private:
  size_t distance;  // from the real to the imaginary parts of a line in scratch memory
  std::unique_ptr<four_step_plan<T0>> matrix;
  complex_plan<T0> passes;  // empty if there is a matrix

  static four_step_plan<T0> *new_matrix(const radices &factors)
    {
    const size_t rows = rows_of_matrix(factors);
    return rows != 0 ? new four_step_plan<T0>(factors.n, rows) : nullptr;
    }

  public:
  mixed_radix_plan() : distance(0) {}  // an empty plan
  explicit mixed_radix_plan(const radices &factors)
      : distance(scratch_distance<T0>(factors.n)),
        matrix(is_long_line<T0>(factors.n) ? new_matrix(factors) : nullptr),
        passes(matrix ? complex_plan<T0>() : complex_plan<T0>(factors))
    {
    }

  size_t im_distance() const { return distance; }
  size_t scratch_size() const
    {
    return pass_buffers<T0>::size(
        distance, matrix ? matrix->scratch_size() : passes.butterfly_scratch_size());
    }

  // The plan for several lines in lock step, or null if there is a matrix
  const complex_plan<T0> *rows_plan() const { return matrix ? nullptr : &passes; }

  // The transform of the line, multiplied by fct, to interleaved numbers at out, which may be the
  // line itself. scratch: scratch_size() elements
  void transform(const line_source<T0> &line, T0 *out, T0 fct, bool fwd, T0 *scratch) const
    {
    const pass_buffers<T0> buffers{scratch, distance};
    if (matrix)
      matrix->to_interleaved(line, out, fct, fwd, buffers);
    else
      stockham_to_interleaved(passes, line, out, fct, fwd, buffers);
    }

  // The transform to scratch memory. Returns the address of the real parts; the imaginary parts are
  // im_distance() elements behind them. The line may be in scratch memory, too: at `scratch` and
  // scratch + im_distance(), or where another transform has left it.
  T0 *transform_to_scratch(const line_source<T0> &line, bool fwd, T0 *scratch) const
    {
    const pass_buffers<T0> buffers{scratch, distance};
    return matrix ? matrix->to_buffer(line, fwd, buffers)
                  : stockham_to_buffer(passes, line, fwd, buffers);
    }
  };
// ---- end pocketfft_rvv/complex_plan.h ----
// ---- begin pocketfft_rvv/bluestein.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: Bluestein's algorithm, for lengths with a large prime factor.
//
// With the chirp b[k] = exp(pi i k^2/n),
//   X[k] = conj b[k] * sum_j (x[j] conj b[j]) b[k-j].
// The sum is a cyclic convolution of any length from 2n-1 on, so it can have one without large
// factors. The backward transform is the forward one with the real and imaginary parts exchanged on
// both sides.

// out[k] = in[k] * w[k], or in[k] * conj w[k], for 0 <= k < count. in and out are of the classes in
// access.h; the numbers are the lanes of leg 0. They may be the same memory. The imaginary parts of
// w are im_distance elements behind the real parts.
template<bool conj, typename T0, typename In, typename Out>
POCKETFFT_RVV_TARGET void multiply_chirp(
    const In in, const Out out, const T0 *w, size_t im_distance, size_t count)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t k = 0, vl; k < count; k += vl)
    {
    vl = R::setvl(count - k);
    vec re, im;
    in.from_lane(k).get(0, re, im, vl);
    const vec c = R::load(w + k, vl), s = R::load(w + im_distance + k, vl);
    if (conj)
      multiply_conj<R>(re, im, c, s, re, im, vl);
    else
      multiply<R>(re, im, c, s, re, im, vl);
    out.from_lane(k).put(0, re, im, vl);
    }
  }

// re[k] = im[k] = 0 for begin <= k < end
template<typename T0>
POCKETFFT_RVV_TARGET void clear_split(T0 *re, T0 *im, size_t begin, size_t end)
  {
  using R = vector_ops<T0, 2>;
  for (size_t k = begin, vl; k < end; k += vl)
    {
    vl = R::setvl(end - k);
    const typename R::vec zero = R::set(T0(0), vl);
    R::store(re + k, zero, vl);
    R::store(im + k, zero, vl);
    }
  }

template<typename T0>
class bluestein_plan
  {
  private:
  using R = vector_ops<T0, 1>;

  size_t n, convolution_length;
  mixed_radix_plan<T0> convolution;  // the transforms for it
  arr<T0> chirp;                     // b[k] for 0 <= k < n: real parts, then imaginary parts
  // The transform of b[k] for -n < k < n, divided by the length of the convolution. The imaginary
  // parts are im_distance() elements behind the real parts.
  arr<T0> chirp_spectrum;

  void make_chirp()
    {
    arr<T0> roots(4 * n);
    roots_of_unity(roots.data(), 2 * n, 2 * n - 1);
    size_t square = 0;  // k^2 modulo 2n, the period of the chirp
    for (size_t k = 0; k < n; ++k)
      {
      chirp[k] = roots[2 * square];
      chirp[n + k] = roots[2 * square + 1];
      square += 2 * k + 1;
      if (square >= 2 * n) square -= 2 * n;
      }
    }

  void make_chirp_spectrum()
    {
    const size_t distance = im_distance();
    const T0 fct = T0(1) / T0(convolution_length);
    scratch_memory<T0> memory;
    T0 *const re = memory.get(scratch_size()), *const im = re + distance;
    clear_split(re, im, 0, convolution_length);
    for (size_t k = 0; k < n; ++k)
      {
      re[k] = chirp[k] * fct;
      im[k] = chirp[n + k] * fct;
      }
    for (size_t k = 1; k < n; ++k)
      {
      re[convolution_length - k] = re[k];
      im[convolution_length - k] = im[k];
      }
    const T0 *const spectrum = convolution.transform_to_scratch({nullptr, re, im}, true, re);
    for (size_t k = 0; k < convolution_length; ++k)
      {
      chirp_spectrum[k] = spectrum[k];
      chirp_spectrum[distance + k] = spectrum[distance + k];
      }
    }

  // The sums in the formula. Returns the address of their real parts; the imaginary parts are
  // im_distance() elements behind them. For a backward transform they are exchanged.
  T0 *convolve(const line_source<T0> &line, bool fwd, T0 *scratch) const
    {
    const size_t distance = im_distance();
    T0 *const re = scratch, *const im = scratch + distance;
    const out_split<R> product{re, im, 0};
    if (line.interleaved == nullptr)
      multiply_chirp<true>(
          fwd ? in_split<R>{line.re, line.im, 0} : in_split<R>{line.im, line.re, 0}, product,
          chirp.data(), n, n);
    else if (fwd)
      multiply_chirp<true>(
          in_interleaved<R, false>{line.interleaved, 0}, product, chirp.data(), n, n);
    else
      multiply_chirp<true>(
          in_interleaved<R, true>{line.interleaved, 0}, product, chirp.data(), n, n);
    clear_split(re, im, n, convolution_length);
    T0 *const spectrum = convolution.transform_to_scratch({nullptr, re, im}, true, scratch);
    multiply_chirp<false>(in_split<R>{spectrum, spectrum + distance, 0},
        out_split<R>{spectrum, spectrum + distance, 0}, chirp_spectrum.data(), distance,
        convolution_length);
    return convolution.transform_to_scratch(
        {nullptr, spectrum, spectrum + distance}, false, scratch);
    }

  public:
  // ---- the choice of a convolution ----

  // What the transform of n elements costs with a convolution of this length, in the unit of
  // passes_cost()
  static double cost(size_t n, size_t length)
    {
    return 2 * passes_cost<T0>(radices(length)) +
        tuning::convolution_product_cost() * double(length + n);
    }

  // A lower bound of this for any length
  static double min_cost(size_t n)
    {
    size_t log2_n = 0;  // rounded down
    while ((n >> log2_n) > 1)
      ++log2_n;
    return double(n) * tuning::min_convolution_cost(log2_n);
    }

  // The cheapest length of the form 2^a * {1, 3, 5, 9, 15} with a >= 4, or 0 if none of them costs
  // less than the limit
  static size_t cheapest_convolution(size_t n, double limit)
    {
    if (limit <= min_cost(n)) return 0;  // saves the search in most cases
    size_t best = 0;
    for (size_t odd : {size_t(1), size_t(3), size_t(5), size_t(9), size_t(15)})
      {
      size_t length = 16 * odd;
      while (length < 2 * n - 1)
        length *= 2;
      const double estimate = cost(n, length);
      if (estimate < limit)
        {
        best = length;
        limit = estimate;
        }
      }
    return best;
    }

  // ---- the plan, with the functions of mixed_radix_plan ----

  bluestein_plan(size_t line_length, size_t length)
      : n(line_length),
        convolution_length(length),
        convolution(radices(length)),
        chirp(2 * n),
        chirp_spectrum(2 * im_distance())
    {
    make_chirp();
    make_chirp_spectrum();
    }

  size_t im_distance() const { return convolution.im_distance(); }
  size_t scratch_size() const { return convolution.scratch_size(); }

  // These two are not inlined, for the same reason as those of four_step_plan.

  POCKETFFT_NOINLINE void transform(
      const line_source<T0> &line, T0 *out, T0 fct, bool fwd, T0 *scratch) const
    {
    const T0 *const re = convolve(line, fwd, scratch), *const im = re + im_distance();
    const in_split<R> sums{re, im, 0};
    if (fwd)
      multiply_chirp<true>(sums, out_interleaved<R, false, true>{out, 0, fct}, chirp.data(), n, n);
    else
      multiply_chirp<true>(sums, out_interleaved<R, true, true>{out, 0, fct}, chirp.data(), n, n);
    }

  POCKETFFT_NOINLINE T0 *transform_to_scratch(
      const line_source<T0> &line, bool fwd, T0 *scratch) const
    {
    T0 *const re = convolve(line, fwd, scratch), *const im = re + im_distance();
    const out_split<R> result = fwd ? out_split<R>{re, im, 0} : out_split<R>{im, re, 0};
    multiply_chirp<true>(in_split<R>{re, im, 0}, result, chirp.data(), n, n);
    return re;
    }
  };
// ---- end pocketfft_rvv/bluestein.h ----
// ---- begin pocketfft_rvv/prime.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: short prime lengths by the sums of the definition.
//
// With m = (n-1)/2, s_j = x_j + x_(n-j) and d_j = x_j - x_(n-j), for 1 <= j, k <= m:
//   X_k, X_(n-k) = (x_0 + sum_j cos(2 pi jk/n) s_j) -+ i sum_j sin(2 pi jk/n) d_j.
// From half a spectrum back to real numbers it is the same with s_j = 2 re X_j, d_j = 2 im X_j:
//   x_k, x_(n-k) = (X_0 + sum_j cos(2 pi jk/n) s_j) -+ sum_j sin(2 pi jk/n) d_j.
// These are products of matrices and vectors. With the lanes along k one line alone fills the
// vectors, which passes cannot do for such a length. In Rader's order, j and k are powers of a
// number g, j = g^a and k = g^b modulo n. Then jk = g^(a+b), and row a of a matrix is the stretch
// of one short table that begins at element a.

// The numbers for these products
template<typename T0>
struct prime_tables
  {
  size_t m;
  const T0 *cosines, *sines;  // of 2 pi g^e/n for 0 <= e < 2m
  const T0 *signs;            // for each k = g^b: 1 if k < n/2, otherwise -1
  };

enum class prime_sums
  {
  complex_to_complex,
  real_to_half,  // to X_k for 0 < k < n/2; the others are the conjugates of these
  half_to_real
  };

// The sums for all k = g^b, in the order of b, multiplied by fct. pairs: s_j and d_j for all
// j = g^a, in the order of a; of complex numbers re s_j, re d_j, im s_j, im d_j. The results are
// m elements each of
//   complex_to_complex   re X_k, im X_k, re X_(n-k), im X_(n-k)
//   real_to_half         re X_k, im X_k, or with n-k instead of k if that is below n/2. fct_im is
//                        -fct, or fct for the conjugate spectrum.
//   half_to_real         x_k, x_(n-k)
template<prime_sums kind, typename T0>
POCKETFFT_RVV_TARGET void calculate_prime_sums(
    const prime_tables<T0> &tables, const T0 *pairs, T0 re0, T0 im0, T0 *out, T0 fct, T0 fct_im)
  {
  using R = vector_ops<T0, 2>;
  using vec = typename R::vec;
  const size_t m = tables.m;
  for (size_t k = 0, vl; k < m; k += vl)
    {
    vl = R::setvl(m - k);
    vec cos_re = R::set(re0, vl), cos_im = R::set(im0, vl);  // the sums with cosines and s_j
    vec sin_re = R::set(T0(0), vl), sin_im = sin_re;         // the sums with sines and d_j
    const T0 *c_row = tables.cosines + k, *s_row = tables.sines + k, *pair = pairs;
    for (size_t j = 0; j < m; ++j, ++c_row, ++s_row)
      {
      const vec c = R::load(c_row, vl), s = R::load(s_row, vl);
      cos_re = R::fma(cos_re, c, pair[0], vl);
      sin_re = R::fma(sin_re, s, pair[1], vl);
      pair += 2;
      if (kind == prime_sums::complex_to_complex)
        {
        cos_im = R::fma(cos_im, c, pair[0], vl);
        sin_im = R::fma(sin_im, s, pair[1], vl);
        pair += 2;
        }
      }
    T0 *const o = out + k;
    if (kind == prime_sums::complex_to_complex)
      {
      R::store(o, R::mul(R::add(cos_re, sin_im, vl), fct, vl), vl);
      R::store(o + m, R::mul(R::sub(cos_im, sin_re, vl), fct, vl), vl);
      R::store(o + 2 * m, R::mul(R::sub(cos_re, sin_im, vl), fct, vl), vl);
      R::store(o + 3 * m, R::mul(R::add(cos_im, sin_re, vl), fct, vl), vl);
      }
    else if (kind == prime_sums::real_to_half)
      {
      const vec signed_sin = R::mul(sin_re, R::load(tables.signs + k, vl), vl);
      R::store(o, R::mul(cos_re, fct, vl), vl);
      R::store(o + m, R::mul(signed_sin, fct_im, vl), vl);
      }
    else
      {
      R::store(o, R::mul(R::sub(cos_re, sin_re, vl), fct, vl), vl);
      R::store(o + m, R::mul(R::add(cos_re, sin_re, vl), fct, vl), vl);
      }
    }
  }

template<typename T0>
class prime_plan
  {
  private:
  static constexpr size_t max_length = 255;  // the numbers below n are stored in bytes
  static_assert(
      (tuning::max_prime_complex() <= max_length) && (tuning::max_prime_real() <= max_length),
      "prime_plan has no room for such lengths");

  size_t n, m;
  arr<T0> numbers;                    // the arrays of prime_tables, one after the other
  uint8_t powers[max_length / 2];     // g^a modulo n for 0 <= a < m: k or n-k for all 0 < k < n/2
  uint8_t exponents[max_length / 2];  // the a with powers[a] = k or n-k, at k-1

  prime_tables<T0> tables() const
    {
    return {m, numbers.data(), numbers.data() + 2 * m, numbers.data() + 4 * m};
    }

  // Finds the smallest g that has powers of all k or n-k: none of g^1, ..., g^(m-1) is 1 or -1.
  // Returns g^m modulo n, which is.
  size_t find_powers()
    {
    for (size_t g = 2;; ++g)
      {
      size_t a = 0, power = 1;
      do
        {
        powers[a++] = uint8_t(power);
        power = power * g % n;
        } while ((a < m) && (power != 1) && (power != n - 1));
      if (a == m) return power;
      }
    }

  // The sum of element 0 and all pairs. pair(k) returns the sum of pair k+1 and stores what the
  // other sums need. The order and the partial sums are those of radix_any, so that element 0 of
  // a result has the same bits whether a line is alone or one of several in lock step.
  template<typename Number, typename Pair>
  Number sum_of_pairs(Number sum, const Pair &pair) const
    {
    for (size_t k = 0; k < m;)
      {
      Number partial_sum{};
      for (const size_t end = std::min(k + pairs_per_partial_sum(), m); k < end; ++k)
        partial_sum += pair(k);
      sum += partial_sum;
      }
    return sum;
    }

  public:
  prime_plan() : n(0), m(0) {}  // an empty plan

  // length: a prime up to max_length
  explicit prime_plan(size_t length) : n(length), m(n / 2), numbers(5 * m)
    {
    T0 *const cosines = numbers.data(), *const sines = cosines + 2 * m;
    T0 *const signs = cosines + 4 * m;
    const size_t next_power = find_powers();  // 1 or n-1
    scratch_memory<T0> memory;
    T0 *const roots = memory.get(2 * n);
    roots_of_unity(roots, n, n - 1);
    for (size_t a = 0; a < m; ++a)
      {
      const size_t k = powers[a], next_k = next_power == 1 ? k : n - k;  // g^a and g^(m+a)
      cosines[a] = roots[2 * k];
      sines[a] = roots[2 * k + 1];
      cosines[m + a] = roots[2 * next_k];
      sines[m + a] = roots[2 * next_k + 1];
      signs[a] = k <= m ? T0(1) : T0(-1);
      exponents[(k <= m ? k : n - k) - 1] = uint8_t(a);
      }
    }

  bool empty() const { return n == 0; }
  size_t scratch_size() const { return 8 * m; }  // half for the pairs, half for the results

  // The transform of complex numbers, multiplied by fct. Element k of the result goes to
  // out_re + k*out_distance and out_im + k*out_distance, which may be the input.
  void transform(const line_source<T0> &line, T0 *out_re, T0 *out_im, ptrdiff_t out_distance,
      T0 fct, bool fwd, T0 *scratch) const
    {
    const bool interleaved = line.interleaved != nullptr;
    const T0 *const re = interleaved ? line.interleaved : line.re;
    const T0 *const im = interleaved ? line.interleaved + 1 : line.im;
    const size_t in_distance = interleaved ? 2 : 1;
    T0 *const pairs = scratch, *const results = scratch + 4 * m;
    const cmplx<T0> x0(re[0], im[0]);
    const cmplx<T0> sum = sum_of_pairs(x0,
        [&](size_t k)
        {
          const size_t a = exponents[k];
          const size_t j = powers[a] * in_distance, mirrored = (n - powers[a]) * in_distance;
          const cmplx<T0> u(re[j], im[j]), v(re[mirrored], im[mirrored]), s = u + v, d = u - v;
          T0 *const pair = pairs + 4 * a;
          pair[0] = s.r;
          pair[1] = d.r;
          pair[2] = s.i;
          pair[3] = d.i;
          return s;
        });
    calculate_prime_sums<prime_sums::complex_to_complex>(
        tables(), pairs, x0.r, x0.i, results, fct, fct);
    out_re[0] = sum.r * fct;
    out_im[0] = sum.i * fct;
    // The backward transform is the forward one with X_k and X_(n-k) exchanged.
    const T0 *const at_k = fwd ? results : results + 2 * m;
    const T0 *const at_mirrored = fwd ? results + 2 * m : results;
    for (size_t b = 0; b < m; ++b)
      {
      const ptrdiff_t k = ptrdiff_t(powers[b]) * out_distance;
      const ptrdiff_t mirrored = ptrdiff_t(n - powers[b]) * out_distance;
      out_re[k] = at_k[b];
      out_im[k] = at_k[m + b];
      out_re[mirrored] = at_mirrored[b];
      out_im[mirrored] = at_mirrored[m + b];
      }
    }

  // Between n real numbers and the first half of their spectrum, or of its conjugate: X[k] at
  // x + 2*k for 0 < k < n/2, and X[0], which is real, in x0. The real numbers may overlap with x.
  void forward(const T0 *in, T0 *x, T0 &x0, T0 fct, bool conjugate, T0 *scratch) const
    {
    T0 *const pairs = scratch, *const results = scratch + 2 * m;
    const T0 in0 = in[0];
    const T0 sum = sum_of_pairs(in0,
        [&](size_t k)
        {
          const size_t a = exponents[k];
          const T0 u = in[powers[a]], v = in[n - powers[a]];
          pairs[2 * a] = u + v;
          pairs[2 * a + 1] = u - v;
          return u + v;
        });
    x0 = sum * fct;
    calculate_prime_sums<prime_sums::real_to_half>(
        tables(), pairs, in0, T0(0), results, fct, conjugate ? fct : -fct);
    for (size_t b = 0; b < m; ++b)
      {
      const size_t k = std::min<size_t>(powers[b], n - powers[b]);
      x[2 * k] = results[b];
      x[2 * k + 1] = results[m + b];
      }
    }

  void backward(const T0 *x, T0 x0, T0 *out, T0 fct, bool conjugate, T0 *scratch) const
    {
    T0 *const pairs = scratch, *const results = scratch + 2 * m;
    const T0 fct_im = conjugate ? T0(-2) : T0(2), *const signs = tables().signs;
    const T0 sum = sum_of_pairs(x0,
        [&](size_t k)
        {
          const size_t a = exponents[k];
          const T0 s = 2 * x[2 * (k + 1)], d = fct_im * x[2 * (k + 1) + 1] * signs[a];
          pairs[2 * a] = s;
          pairs[2 * a + 1] = d;
          return s;
        });
    out[0] = sum * fct;
    calculate_prime_sums<prime_sums::half_to_real>(tables(), pairs, x0, T0(0), results, fct, fct);
    for (size_t b = 0; b < m; ++b)
      {
      out[powers[b]] = results[b];
      out[n - powers[b]] = results[m + b];
      }
    }
  };
// ---- end pocketfft_rvv/prime.h ----
// ---- begin pocketfft_rvv/complex_line.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: one complex line of any length, by the cheapest algorithm.

template<typename T0>
class complex_line_plan
  {
  private:
  enum algorithm
    {
    by_passes,
    by_sums,        // those of the definition, for a prime length
    by_convolution  // Bluestein's algorithm
    };
  struct choice
    {
    algorithm how;
    size_t convolution_length;  // 0 for the other two
    };

  algorithm how;
  // Only the plan for this algorithm is not empty.
  mixed_radix_plan<T0> passes;
  prime_plan<T0> sums;
  std::unique_ptr<bluestein_plan<T0>> bluestein;
  size_t distance;  // from the real to the imaginary parts of a line in scratch memory

  static choice with_convolution(size_t length)
    {
    return {length != 0 ? by_convolution : by_passes, length};
    }
  static choice cheapest(const radices &factors)
    {
    if (factors.largest_any == 0) return {by_passes, 0};
    if ((factors.count == 1) && (factors.n <= tuning::max_prime_complex())) return {by_sums, 0};
    return with_convolution(
        bluestein_plan<T0>::cheapest_convolution(factors.n, passes_cost<T0>(factors)));
    }

  complex_line_plan(const radices &factors, const choice &chosen)
      : how(chosen.how),
        passes(how == by_passes ? mixed_radix_plan<T0>(factors) : mixed_radix_plan<T0>()),
        sums(how == by_sums ? prime_plan<T0>(factors.n) : prime_plan<T0>()),
        bluestein(how == by_convolution
                ? new bluestein_plan<T0>(factors.n, chosen.convolution_length)
                : nullptr),
        distance(how == by_passes ? passes.im_distance()
                : how == by_sums  ? scratch_distance<T0>(factors.n)
                                  : bluestein->im_distance())
    {
    }
  explicit complex_line_plan(const radices &factors) : complex_line_plan(factors, cheapest(factors))
    {
    }

  public:
  // An empty plan. Even a CPU without V can make it: none of the constructors that run for it asks
  // for the length of a vector register.
  complex_line_plan() : how(by_passes), distance(0) {}

  // The plan for length 0 is empty, too.
  explicit complex_line_plan(size_t n) : complex_line_plan(radices(n)) {}

  // Bluestein's algorithm with a convolution of this length or, if that is 0, passes
  complex_line_plan(size_t n, size_t convolution_length)
      : complex_line_plan(radices(n), with_convolution(convolution_length))
    {
    }

  bool empty() const { return distance == 0; }

  // The plan for several lines in lock step if this one has it, otherwise null
  const complex_plan<T0> *rows_plan() const
    {
    return how == by_passes ? passes.rows_plan() : nullptr;
    }

  size_t im_distance() const { return distance; }
  size_t scratch_size() const
    {
    switch (how)
      {
    case by_sums: return 2 * distance + sums.scratch_size();
    case by_convolution: return bluestein->scratch_size();
    default: return passes.scratch_size();
      }
    }

  // The transform of the line, multiplied by fct, to interleaved numbers at out, which may be the
  // line itself. The line may also be in scratch memory, in separate arrays at `scratch` and
  // scratch + im_distance().
  void transform(const line_source<T0> &line, T0 *out, T0 fct, bool fwd, T0 *scratch) const
    {
    switch (how)
      {
    case by_sums: sums.transform(line, out, out + 1, 2, fct, fwd, scratch + 2 * distance); break;
    case by_convolution: bluestein->transform(line, out, fct, fwd, scratch); break;
    default: passes.transform(line, out, fct, fwd, scratch);
      }
    }

  // The same without a factor, to scratch memory. Returns the address of the real parts; the
  // imaginary parts are im_distance() elements behind them.
  const T0 *transform_to_scratch(const line_source<T0> &line, bool fwd, T0 *scratch) const
    {
    switch (how)
      {
    case by_sums:
      sums.transform(line, scratch, scratch + distance, 1, T0(1), fwd, scratch + 2 * distance);
      return scratch;
    case by_convolution: return bluestein->transform_to_scratch(line, fwd, scratch);
    default: return passes.transform_to_scratch(line, fwd, scratch);
      }
    }
  };
// ---- end pocketfft_rvv/complex_line.h ----
// ---- begin pocketfft_rvv/made_on_first_use.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: an object that is made by the first thread that needs it.

// Plans have parts that most programs never use, and several threads may use a plan at once. If two
// of them make the object at the same time, both take the one that was ready first.
template<typename Object>
class made_on_first_use
  {
  private:
  mutable std::atomic<Object *> object;

  template<typename Make>
  POCKETFFT_NOINLINE const Object &make_now(const Make &make) const
    {
    std::unique_ptr<Object> made(make());
    Object *other = nullptr;
    if (!object.compare_exchange_strong(other, made.get(), std::memory_order_acq_rel))
      return *other;  // that of a faster thread
    return *made.release();
    }

  public:
  made_on_first_use() : object(nullptr) {}
  made_on_first_use(made_on_first_use &&other) noexcept : object(other.object.exchange(nullptr)) {}
  made_on_first_use &operator=(made_on_first_use &&other) noexcept
    {
    delete object.exchange(other.object.exchange(nullptr));
    return *this;
    }
  // No other thread may use the object any more, so this needs no fence.
  ~made_on_first_use() { delete object.load(std::memory_order_relaxed); }

  // Takes a new object in the constructor of a plan, before other threads know the plan.
  const Object &set(Object *made)
    {
    object.store(made, std::memory_order_relaxed);
    return *made;
    }
  // The object, or null if nobody has needed it yet
  const Object *if_made() const { return object.load(std::memory_order_acquire); }
  // The object. If there is none yet, make() returns a pointer to a new one.
  template<typename Make>
  const Object &get(const Make &make) const
    {
    const Object *const present = if_made();
    return present != nullptr ? *present : make_now(make);
    }
  };
// ---- end pocketfft_rvv/made_on_first_use.h ----
// ---- begin pocketfft_rvv/complex_transform.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the complex transforms of one length, for a line by itself and for lines
// in lock step. The class pocketfft_c has one of these objects.

// For other types, such as long double, pocketfft_c uses its scalar code.
template<typename T0, bool vectorized = is_vectorized<T0>()>
class complex_transform
  {
  public:
  explicit complex_transform(size_t) {}
  bool available() const { return false; }
  void exec(cmplx<T0> *, T0, bool) const {}
  };

template<typename T0>
class complex_transform<T0, true>
  {
  private:
  size_t n;
  complex_line_plan<T0> line;                // empty if the CPU has no V
  made_on_first_use<complex_plan<T0>> rows;  // for lines in lock step, if `line` has no such plan

  // Not inline, because it is rarely needed and the radices take a large stack frame.
  POCKETFFT_NOINLINE const complex_plan<T0> *make_rows_plan() const
    {
    const radices factors(n);
    if (factors.largest_any > tuning::max_lock_step_factor()) return nullptr;
    return &rows.get([&]() { return new complex_plan<T0>(factors); });
    }

  public:
  explicit complex_transform(size_t length)
      : n(length), line(enabled() ? complex_line_plan<T0>(n) : complex_line_plan<T0>())
    {
    }

  // False: pocketfft_c has to use its scalar code, and nothing else here may be called.
  bool available() const { return !line.empty(); }

  const complex_line_plan<T0> &line_plan() const { return line; }

  // The plan for lines in lock step. Null: a prime factor of the length is too large for passes,
  // and the lines have to be transformed one by one.
  const complex_plan<T0> *rows_plan() const
    {
    if (line.rows_plan() != nullptr) return line.rows_plan();
    if (rows.if_made() != nullptr) return rows.if_made();
    return make_rows_plan();
    }

  // One line, in place
  void exec(cmplx<T0> *c, T0 fct, bool fwd) const
    {
    if (n == 1)
      {
      c->r *= fct;
      c->i *= fct;
      return;
      }
    scratch_memory<T0> memory;
    T0 *const scratch = memory.get(line.scratch_size());
    line.transform({&c->r, nullptr, nullptr}, &c->r, fct, fwd, scratch);
    }
  };
// ---- end pocketfft_rvv/complex_transform.h ----
// ---- begin pocketfft_rvv/array_rows.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: rows of an array, and how they get into and out of scratch memory.
//
// In an array the numbers in neighbouring lanes of a row are `stride` bytes apart. In scratch
// memory a row is packed: a vector of real parts, a vector of imaginary parts, the next vector of
// real parts, and so on.

// ---- vl lanes of a row, from `lane` on ----

// Real numbers of an array; lane 0 is at `row`. Consecutive ones get the faster instruction.
template<typename R>
POCKETFFT_RVV_INLINE typename R::vec load_lanes(
    const typename R::T *row, size_t lane, ptrdiff_t stride, size_t vl)
  {
  using T = typename R::T;
  if (stride == ptrdiff_t(sizeof(T))) return R::load(row + lane, vl);
  return R::load_strided(bytes_after_v<T>(row, ptrdiff_t(lane) * stride), stride, vl);
  }
template<typename R>
POCKETFFT_RVV_INLINE void store_lanes(
    typename R::T *row, size_t lane, ptrdiff_t stride, typename R::vec v, size_t vl)
  {
  using T = typename R::T;
  if (stride == ptrdiff_t(sizeof(T)))
    R::store(row + lane, v, vl);
  else
    R::store_strided(bytes_after_v<T>(row, ptrdiff_t(lane) * stride), stride, v, vl);
  }

// Complex numbers of a packed row. The vl lanes have to be those of one of its vectors, as they are
// in a loop that begins with lane 0 and asks setvl() for the rest of the row.
template<typename R>
POCKETFFT_RVV_INLINE void load_packed(
    const typename R::T *row, size_t lane, typename R::vec &re, typename R::vec &im, size_t vl)
  {
  re = R::load(row + 2 * lane, vl);
  im = R::load(row + 2 * lane + vl, vl);
  }
template<typename R>
POCKETFFT_RVV_INLINE void store_packed(
    typename R::T *row, size_t lane, typename R::vec re, typename R::vec im, size_t vl)
  {
  R::store(row + 2 * lane, re, vl);
  R::store(row + 2 * lane + vl, im, vl);
  }

// ---- rows of complex numbers in an array ----

// There is a class for each way to store them, complex_row and real_row_pair. Both have the
// functions
//   get<R>(lane, re, im, vl)  and  put<R>(lane, re, im, vl).

// A row of interleaved numbers whose lanes are `stride` bytes apart. With a stride of 0, all lanes
// read the same number. put() and get() are for vl lanes from `lane` on.
template<typename T0>
struct complex_row
  {
  T0 *p;
  ptrdiff_t stride;

  template<typename R>
  POCKETFFT_RVV_INLINE void put(size_t lane, typename R::vec a, typename R::vec b, size_t vl) const
    {
    if (consecutive())
      {
      R::store_interleaved(p + 2 * lane, a, b, vl);
      return;
      }
    T0 *const target = bytes_after_v<T0>(p, ptrdiff_t(lane) * stride);
    R::store_strided(target, stride, a, vl);
    R::store_strided(target + 1, stride, b, vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(
      size_t lane, typename R::vec &a, typename R::vec &b, size_t vl) const
    {
    if (consecutive())
      {
      const auto parts = R::load_interleaved(p + 2 * lane, vl);
      a = R::get0(parts);
      b = R::get1(parts);
      return;
      }
    const T0 *const source = bytes_after_v<T0>(p, ptrdiff_t(lane) * stride);
    a = R::load_strided(source, stride, vl);
    b = R::load_strided(source + 1, stride, vl);
    }

  private:
  POCKETFFT_RVV_INLINE bool consecutive() const { return stride == ptrdiff_t(2 * sizeof(T0)); }
  };

// A function object that returns row k of an array of interleaved complex numbers. Strides are in
// bytes: from one element of a line to the next, and from line to line.
template<typename T0>
struct complex_rows
  {
  T0 *first;
  ptrdiff_t stride, line_stride;

  complex_row<T0> operator()(size_t k) const
    {
    return {bytes_after<T0>(first, ptrdiff_t(k) * stride), line_stride};
    }
  };

// Two rows of real numbers that stand for one of complex numbers, as transforms with real results
// need it. Each of them is a sum of the real and the imaginary parts, with two factors:
//   put:  a = ca*re + sa*im,   b = sb*re - cb*im;
//   get:  re = ca*a + sa*b,    im = sb*a - cb*b.
// a and b are the same row for an element of the spectrum that is a real number: that row gets a.
template<typename T0>
struct real_row_pair
  {
  T0 *a, *b;
  ptrdiff_t stride;
  T0 ca, sa, cb, sb;

  template<typename R>
  POCKETFFT_RVV_INLINE void put(
      size_t lane, typename R::vec re, typename R::vec im, size_t vl) const
    {
    store_lanes<R>(b, lane, stride, R::fms(R::mul(re, sb, vl), im, cb, vl), vl);
    store_lanes<R>(a, lane, stride, R::fma(R::mul(re, ca, vl), im, sa, vl), vl);
    }
  template<typename R>
  POCKETFFT_RVV_INLINE void get(
      size_t lane, typename R::vec &re, typename R::vec &im, size_t vl) const
    {
    const typename R::vec va = load_lanes<R>(a, lane, stride, vl);
    const typename R::vec vb = load_lanes<R>(b, lane, stride, vl);
    re = R::fma(R::mul(va, ca, vl), vb, sa, vl);
    im = R::fms(R::mul(va, sb, vl), vb, cb, vl);
    }
  };

// ---- between an array and scratch memory ----

// A row of complex numbers of an array -> the packed row z, its real parts times fct_re and its
// imaginary parts times fct_im. The way back is write_complex_row().
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET inline void read_complex_row(
    const Row row, T0 *z, size_t lanes, T0 fct_re, T0 fct_im)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    typename R::vec re, im;
    row.template get<R>(l, re, im, vl);
    store_packed<R>(z, l, R::mul(re, fct_re, vl), R::mul(im, fct_im, vl), vl);
    }
  }

// Writes a packed row, its real parts times fct_re and its imaginary parts times fct_im, to a row
// of other memory: an object with put() like complex_row.
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET inline void write_complex_row(
    const Row target, const T0 *packed, size_t lanes, T0 fct_re, T0 fct_im)
  {
  using R = vector_ops<T0, 1>;
  for (size_t lane = 0, vl; lane < lanes; lane += vl)
    {
    vl = R::setvl(lanes - lane);
    const T0 *const re = packed + 2 * lane, *const im = re + vl;
    target.template put<R>(
        lane, R::mul(R::load(re, vl), fct_re, vl), R::mul(R::load(im, vl), fct_im, vl), vl);
    }
  }

// A row of real parts and a row of imaginary parts of an array <-> the packed row z
template<typename T0>
POCKETFFT_RVV_TARGET inline void gather_row(
    T0 *z, const T0 *re, const T0 *im, ptrdiff_t stride, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t offset = ptrdiff_t(l) * stride;
    store_packed<R>(z, l, R::load_strided(bytes_after_v<T0>(re, offset), stride, vl),
        R::load_strided(bytes_after_v<T0>(im, offset), stride, vl), vl);
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET inline void scatter_row(
    T0 *re, T0 *im, ptrdiff_t stride, const T0 *z, size_t lanes)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const ptrdiff_t offset = ptrdiff_t(l) * stride;
    typename R::vec a, b;
    load_packed<R>(z, l, a, b, vl);
    R::store_strided(bytes_after_v<T0>(re, offset), stride, a, vl);
    R::store_strided(bytes_after_v<T0>(im, offset), stride, b, vl);
    }
  }
// ---- end pocketfft_rvv/array_rows.h ----
// ---- begin pocketfft_rvv/real_line.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: transforms of one line of real numbers: what all algorithms for them
// have in common, and those for very short lines, for short prime lengths and for lengths with a
// large prime factor.

// ---- the interface ----

// A transform between n real numbers and the first half of their spectrum. X[0] and, if n is even,
// X[n/2] are real numbers, too. They are arguments of their own, because every caller has them in
// another place. The elements between them are interleaved complex numbers, X[k] at spectrum + 2*k.
// The real numbers and the spectrum may overlap: all input is read before the first result is
// written.
template<typename T0>
class real_line_plan
  {
  public:
  virtual ~real_line_plan() = default;

  // The numbers of T0 that forward() and backward() need as scratch memory
  virtual size_t scratch_size() const = 0;

  // X[k] = fct * sum_j in[j] exp(-2 pi i j*k/n); conj: the conjugates of these. X[0] goes to x0 and
  // X[n/2] to xm, which keeps its value if n is odd.
  virtual void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &xm, T0 fct, bool conj, T0 *scratch) const = 0;

  // out[j] = fct * sum_k X[k] exp(2 pi i j*k/n) for 0 <= k < n, where X[n-k] = conj X[k]; conj: the
  // input has the conjugates of these. xm is not used if n is odd.
  virtual void backward(
      const T0 *spectrum, T0 x0, T0 xm, T0 *out, T0 fct, bool conj, T0 *scratch) const = 0;
  };

// ---- up to five numbers ----

// The spectrum of such a line has at most two complex numbers, which are not worth a vector. These
// functions do what real_line_plan::forward() and backward() do. They are not inline because their
// callers would have to save registers for them, also for all longer lines.
constexpr size_t max_length_of_formulas() { return 5; }

template<typename T0>
POCKETFFT_NOINLINE void forward_by_formula(
    size_t n, const T0 *in, T0 *spectrum, T0 &x0, T0 &xm, T0 fct, bool conj)
  {
  using K = constants<T0>;
  const T0 fct_im = conj ? -fct : fct;
  const T0 a = in[0], b = n > 1 ? in[1] : T0(0), c = n > 2 ? in[2] : T0(0);
  const T0 d = n > 3 ? in[3] : T0(0), e = n > 4 ? in[4] : T0(0);
  if (n == 1)
    x0 = a * fct;
  else if (n == 2)
    {
    x0 = (a + b) * fct;
    xm = (a - b) * fct;
    }
  else if (n == 3)
    {
    const T0 sum = b + c;
    x0 = (a + sum) * fct;
    spectrum[2] = (a - T0(0.5) * sum) * fct;
    spectrum[3] = K::sin1_3() * (c - b) * fct_im;
    }
  else if (n == 4)
    {
    const T0 even = a + c, odd = b + d;
    x0 = (even + odd) * fct;
    xm = (even - odd) * fct;
    spectrum[2] = (a - c) * fct;
    spectrum[3] = (d - b) * fct_im;
    }
  else
    {
    const T0 sum1 = b + e, sum2 = c + d, difference1 = e - b, difference2 = d - c;
    x0 = (a + sum1 + sum2) * fct;
    spectrum[2] = (a + K::cos1_5() * sum1 + K::cos2_5() * sum2) * fct;
    spectrum[3] = (K::sin1_5() * difference1 + K::sin2_5() * difference2) * fct_im;
    spectrum[4] = (a + K::cos2_5() * sum1 + K::cos1_5() * sum2) * fct;
    spectrum[5] = (K::sin2_5() * difference1 - K::sin1_5() * difference2) * fct_im;
    }
  }

template<typename T0>
POCKETFFT_NOINLINE void backward_by_formula(
    size_t n, const T0 *spectrum, T0 x0, T0 xm, T0 *out, T0 fct, bool conj)
  {
  using K = constants<T0>;
  const T0 two = conj ? T0(-2) : T0(2);  // for imaginary parts
  const T0 re1 = n > 2 ? 2 * spectrum[2] : T0(0), im1 = n > 2 ? two * spectrum[3] : T0(0);
  if (n == 1)
    out[0] = x0 * fct;
  else if (n == 2)
    {
    out[0] = (x0 + xm) * fct;
    out[1] = (x0 - xm) * fct;
    }
  else if (n == 3)
    {
    const T0 a = x0 - T0(0.5) * re1, b = K::sin1_3() * im1;
    out[0] = (x0 + re1) * fct;
    out[1] = (a - b) * fct;
    out[2] = (a + b) * fct;
    }
  else if (n == 4)
    {
    const T0 even = x0 + xm, odd = x0 - xm;
    out[0] = (even + re1) * fct;
    out[1] = (odd - im1) * fct;
    out[2] = (even - re1) * fct;
    out[3] = (odd + im1) * fct;
    }
  else
    {
    const T0 re2 = 2 * spectrum[4], im2 = two * spectrum[5];
    const T0 a1 = x0 + K::cos1_5() * re1 + K::cos2_5() * re2;
    const T0 b1 = K::sin1_5() * im1 + K::sin2_5() * im2;
    const T0 a2 = x0 + K::cos2_5() * re1 + K::cos1_5() * re2;
    const T0 b2 = K::sin2_5() * im1 - K::sin1_5() * im2;
    out[0] = (x0 + re1 + re2) * fct;
    out[1] = (a1 - b1) * fct;
    out[2] = (a2 - b2) * fct;
    out[3] = (a2 + b2) * fct;
    out[4] = (a1 + b1) * fct;
    }
  }

// ---- a short prime length: the sums of the definition ----

template<typename T0>
class real_prime_plan final : public real_line_plan<T0>
  {
  private:
  prime_plan<T0> sums;

  public:
  explicit real_prime_plan(size_t length) : sums(length) {}

  size_t scratch_size() const override { return sums.scratch_size(); }
  void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &, T0 fct, bool conj, T0 *scratch) const override
    {
    sums.forward(in, spectrum, x0, fct, conj, scratch);
    }
  void backward(
      const T0 *spectrum, T0 x0, T0, T0 *out, T0 fct, bool conj, T0 *scratch) const override
    {
    sums.backward(spectrum, x0, out, fct, conj, scratch);
    }
  };

// ---- an odd length: a complex transform of the same length ----

template<typename T0>
class real_as_complex_plan final : public real_line_plan<T0>
  {
  private:
  size_t n;
  complex_line_plan<T0> plan;

  public:
  // convolution_length: for Bluestein's algorithm, or 0 for passes
  real_as_complex_plan(size_t length, size_t convolution_length)
      : n(length), plan(n, convolution_length)
    {
    }

  size_t scratch_size() const override { return plan.scratch_size(); }

  void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &, T0 fct, bool conj, T0 *scratch) const override
    {
    T0 *const re = scratch, *const im = scratch + plan.im_distance();
    for (size_t j = 0; j < n; ++j)
      {
      re[j] = in[j];
      im[j] = T0(0);
      }
    // The backward transform of real numbers is the conjugate of the forward one.
    const T0 *const zr = plan.transform_to_scratch({nullptr, re, im}, !conj, scratch);
    const T0 *const zi = zr + plan.im_distance();
    x0 = zr[0] * fct;
    for (size_t k = 1; 2 * k < n; ++k)
      {
      spectrum[2 * k] = zr[k] * fct;
      spectrum[2 * k + 1] = zi[k] * fct;
      }
    }

  void backward(
      const T0 *spectrum, T0 x0, T0, T0 *out, T0 fct, bool conj, T0 *scratch) const override
    {
    T0 *const re = scratch, *const im = scratch + plan.im_distance();
    re[0] = x0;
    im[0] = T0(0);
    for (size_t k = 1; 2 * k < n; ++k)
      {
      re[k] = re[n - k] = spectrum[2 * k];
      im[k] = spectrum[2 * k + 1];
      im[n - k] = -spectrum[2 * k + 1];
      }
    const T0 *const z = plan.transform_to_scratch({nullptr, re, im}, conj, scratch);
    for (size_t j = 0; j < n; ++j)
      out[j] = z[j] * fct;
    }
  };
// ---- end pocketfft_rvv/real_line.h ----
// ---- begin pocketfft_rvv/real_even.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: real transforms of even length, by a complex transform of half the
// length and one more pass over its result.
//
// With m = n/2, a line x is read as m complex numbers z[j] = x[2j] + i x[2j+1]. If A and B are the
// spectra of the even and of the odd elements, that of z is Z = A + i B. Spectra of real numbers
// have A[m-k] = conj A[k], and that separates the two:
//   2 A[k] = Z[k] + conj Z[m-k],    2 i B[k] = Z[k] - conj Z[m-k].
// Combined, they are the spectrum X of the line; with w = exp(-2 pi i/n)
//   X[k] = A[k] + w^k B[k],         X[m-k] = conj(A[k] - w^k B[k]).
// The way back begins with the inverse of this pass, which leads from X to
//   Z[k] = A[k] + i B[k],           Z[m-k] = conj A[k] + i conj B[k].

// ---- the pass over the half transform ----

// Elements k and m-k, in the registers lo and hi. (c, s) is conj w^k, as vectors or as numbers.
// conj: the spectrum is conj X instead of X.
template<typename R, bool conj>
struct spectrum_pair
  {
  using T = typename R::T;
  using vec = typename R::vec;

  // From Z[k] in lo and Z[m-k] in hi to X[k] and X[m-k], both times 2g
  template<typename Factor>
  static POCKETFFT_RVV_INLINE void from_half(
      vec &lo_re, vec &lo_im, vec &hi_re, vec &hi_im, Factor c, Factor s, T g, size_t vl)
    {
    // a = 2 A[k], b = 2 B[k], t = w^k b; with conj, ai and ti have the other sign
    vec ar = R::add(lo_re, hi_re, vl);
    vec ai = conj ? R::sub(hi_im, lo_im, vl) : R::sub(lo_im, hi_im, vl);
    const vec br = R::add(lo_im, hi_im, vl), bi = R::sub(hi_re, lo_re, vl);
    const vec tr = R::fma(R::mul(br, c, vl), bi, s, vl);
    const vec ti =
        conj ? R::fms(R::mul(br, s, vl), bi, c, vl) : R::fms(R::mul(bi, c, vl), br, s, vl);
    ar = R::mul(ar, g, vl);
    ai = R::mul(ai, g, vl);
    lo_re = R::fma(ar, tr, g, vl);
    lo_im = R::fma(ai, ti, g, vl);
    hi_re = R::fms(ar, tr, g, vl);
    hi_im = R::fmsr(ai, ti, g, vl);
    }

  // From X[k] in lo and X[m-k] in hi to 2 Z[k] and 2 Z[m-k], as the unnormalized transform needs
  // them
  template<typename Factor>
  static POCKETFFT_RVV_INLINE void to_half(
      vec &lo_re, vec &lo_im, vec &hi_re, vec &hi_im, Factor c, Factor s, size_t vl)
    {
    // a = 2 A[k], t = w^k b, b = 2 B[k]; with conj, ti has the other sign
    const vec ar = R::add(lo_re, hi_re, vl);
    const vec ai = conj ? R::sub(hi_im, lo_im, vl) : R::sub(lo_im, hi_im, vl);
    const vec tr = R::sub(lo_re, hi_re, vl), ti = R::add(lo_im, hi_im, vl);
    vec br, bi;
    if (conj)
      {
      br = R::fma(R::mul(tr, c, vl), ti, s, vl);
      bi = R::fms(R::mul(tr, s, vl), ti, c, vl);
      }
    else
      {
      br = R::fms(R::mul(tr, c, vl), ti, s, vl);
      bi = R::fma(R::mul(tr, s, vl), ti, c, vl);
      }
    lo_re = R::sub(ar, bi, vl);
    lo_im = R::add(ai, br, vl);
    hi_re = R::add(ar, bi, vl);
    hi_im = R::sub(br, ai, vl);
    }
  };

// ---- the pass for one line ----

// Z in split format <-> X interleaved, for 0 < k < m; c[k] and s[k] are cos and sin of 2 pi k/n.
// g: half of the factor of the transform. For k = m/2 the pair is one element; both stores write
// it.
template<bool conj, typename T0>
POCKETFFT_RVV_TARGET void spectrum_from_half(
    size_t m, const T0 *zr, const T0 *zi, T0 *spectrum, const T0 *c, const T0 *s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = m / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    auto lo_re = R::load(zr + k, vl), lo_im = R::load(zi + k, vl);
    auto hi_re = R::load_strided(zr + m - k, back, vl),
         hi_im = R::load_strided(zi + m - k, back, vl);
    spectrum_pair<R, conj>::from_half(
        lo_re, lo_im, hi_re, hi_im, R::load(c + k, vl), R::load(s + k, vl), g, vl);
    R::store_strided(spectrum + 2 * (m - k), 2 * back, hi_re, vl);
    R::store_strided(spectrum + 2 * (m - k) + 1, 2 * back, hi_im, vl);
    R::store_interleaved(spectrum + 2 * k, lo_re, lo_im, vl);
    }
  }
template<bool conj, typename T0>
POCKETFFT_RVV_TARGET void half_from_spectrum(
    size_t m, const T0 *spectrum, T0 *zr, T0 *zi, const T0 *c, const T0 *s)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = m / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    const auto parts = R::load_interleaved(spectrum + 2 * k, vl);
    auto lo_re = R::get0(parts), lo_im = R::get1(parts);
    auto hi_re = R::load_strided(spectrum + 2 * (m - k), 2 * back, vl),
         hi_im = R::load_strided(spectrum + 2 * (m - k) + 1, 2 * back, vl);
    spectrum_pair<R, conj>::to_half(
        lo_re, lo_im, hi_re, hi_im, R::load(c + k, vl), R::load(s + k, vl), vl);
    R::store_strided(zr + m - k, back, hi_re, vl);
    R::store_strided(zi + m - k, back, hi_im, vl);
    R::store(zr + k, lo_re, vl);
    R::store(zi + k, lo_im, vl);
    }
  }

// ---- the pass for lines in lock step ----

// Rows k and m-k of the half transform, packed at zk and zmk <-> rows k and m-k of the spectrum.
// (c, s) = cos, sin of 2 pi k/n
template<bool conj, typename T0, typename Row>
POCKETFFT_RVV_TARGET inline void spectrum_from_half_row(
    const T0 *zk, const T0 *zmk, const Row xk, const Row xmk, size_t lanes, T0 c, T0 s, T0 g)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    vec lo_re, lo_im, hi_re, hi_im;
    load_packed<R>(zk, l, lo_re, lo_im, vl);
    load_packed<R>(zmk, l, hi_re, hi_im, vl);
    spectrum_pair<R, conj>::from_half(lo_re, lo_im, hi_re, hi_im, c, s, g, vl);
    xk.template put<R>(l, lo_re, lo_im, vl);
    xmk.template put<R>(l, hi_re, hi_im, vl);
    }
  }
template<bool conj, typename T0, typename Row>
POCKETFFT_RVV_TARGET inline void half_from_spectrum_row(
    const Row xk, const Row xmk, T0 *zk, T0 *zmk, size_t lanes, T0 c, T0 s, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    vec lo_re, lo_im, hi_re, hi_im;
    xk.template get<R>(l, lo_re, lo_im, vl);
    xmk.template get<R>(l, hi_re, hi_im, vl);
    lo_re = R::mul(lo_re, fct, vl);
    lo_im = R::mul(lo_im, fct, vl);
    hi_re = R::mul(hi_re, fct, vl);
    hi_im = R::mul(hi_im, fct, vl);
    spectrum_pair<R, conj>::to_half(lo_re, lo_im, hi_re, hi_im, c, s, vl);
    store_packed<R>(zk, l, lo_re, lo_im, vl);
    store_packed<R>(zmk, l, hi_re, hi_im, vl);
    }
  }

// The same for k = 0: X[0] and X[m] are real, the sum and the difference of the two parts of Z[0].
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET void spectrum_from_half_row0(
    const T0 *z0, const Row x0, const Row xm, size_t lanes, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    const vec zero = R::set(T0(0), vl);
    vec zr, zi;
    load_packed<R>(z0, l, zr, zi, vl);
    x0.template put<R>(l, R::mul(R::add(zr, zi, vl), fct, vl), zero, vl);
    xm.template put<R>(l, R::mul(R::sub(zr, zi, vl), fct, vl), zero, vl);
    }
  }
template<typename T0, typename Row>
POCKETFFT_RVV_TARGET void half_from_spectrum_row0(
    const Row x0, const Row xm, T0 *z0, size_t lanes, T0 fct)
  {
  using R = vector_ops<T0, 1>;
  using vec = typename R::vec;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    vec a, b, unused;
    x0.template get<R>(l, a, unused, vl);
    xm.template get<R>(l, b, unused, vl);
    a = R::mul(a, fct, vl);
    b = R::mul(b, fct, vl);
    store_packed<R>(z0, l, R::add(a, b, vl), R::sub(a, b, vl), vl);
    }
  }

// ---- the plan ----

template<typename T0>
class real_even_plan final : public real_line_plan<T0>
  {
  private:
  size_t m;                    // half of the length
  complex_transform<T0> half;  // of length m
  arr<T0> roots;               // cos, then sin of 2 pi k/n for 0 <= k <= m/2

  const T0 *cosines() const { return roots.data(); }
  const T0 *sines() const { return roots.data() + m / 2 + 1; }

  public:
  // length: even
  explicit real_even_plan(size_t length) : m(length / 2), half(m), roots(2 * (m / 2 + 1))
    {
    const size_t count = m / 2 + 1;  // of the cosines, which are followed by as many sines
    root_table(roots.data(), size_t(twiddle_chunk<T0>()), 0, count, length, 1, 2, count);
    }

  // ---- one line ----

  size_t scratch_size() const override { return half.line_plan().scratch_size(); }

  void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &xm, T0 fct, bool conj, T0 *scratch) const override
    {
    const complex_line_plan<T0> &plan = half.line_plan();
    const T0 *const zr = plan.transform_to_scratch({in, nullptr, nullptr}, true, scratch);
    const T0 *const zi = zr + plan.im_distance();
    if (conj)
      spectrum_from_half<true>(m, zr, zi, spectrum, cosines(), sines(), fct * T0(0.5));
    else
      spectrum_from_half<false>(m, zr, zi, spectrum, cosines(), sines(), fct * T0(0.5));
    x0 = (zr[0] + zi[0]) * fct;
    xm = (zr[0] - zi[0]) * fct;
    }

  void backward(
      const T0 *spectrum, T0 x0, T0 xm, T0 *out, T0 fct, bool conj, T0 *scratch) const override
    {
    const complex_line_plan<T0> &plan = half.line_plan();
    T0 *const zr = scratch, *const zi = scratch + plan.im_distance();
    if (conj)
      half_from_spectrum<true>(m, spectrum, zr, zi, cosines(), sines());
    else
      half_from_spectrum<false>(m, spectrum, zr, zi, cosines(), sines());
    zr[0] = x0 + xm;
    zi[0] = x0 - xm;
    plan.transform({nullptr, zr, zi}, out, fct, false, scratch);
    }

  // ---- lines in lock step ----

  // The same transforms for one line in each lane. Element j of line l is at in + j*stride +
  // l*line_stride (in bytes), and the same for out. spectrum(k) is row k of the spectrum for
  // 0 <= k <= m, an object with the functions put() and get() of array_rows.h. The length must not
  // have a prime factor above tuning::max_lock_step_factor().

  // The numbers of T0 that forward_rows() and backward_rows() need as scratch memory
  size_t rows_scratch(size_t lanes) const { return half.rows_plan()->rows_scratch(lanes); }

  template<typename Spectrum>
  void forward_rows(const T0 *in, ptrdiff_t stride, ptrdiff_t line_stride, const Spectrum &spectrum,
      size_t lanes, T0 fct, bool conj, T0 *scratch) const
    {
    const complex_plan<T0> &plan = *half.rows_plan();
    const ptrdiff_t number_bytes = sizeof(T0);
    // Lines side by side need no copy: rows 2j and 2j+1 are the two parts of row j of z.
    if ((line_stride == number_bytes) && (stride % number_bytes == 0))
      plan.transform_rows_from_split(
          in, bytes_after<T0>(in, stride), 2 * stride / number_bytes, lanes, scratch);
    else
      {
      for (size_t j = 0; j < m; ++j)
        gather_row(scratch + 2 * j * lanes, bytes_after<T0>(in, ptrdiff_t(2 * j) * stride),
            bytes_after<T0>(in, ptrdiff_t(2 * j + 1) * stride), line_stride, lanes);
      T0 *const more_scratch = scratch + 2 * m * lanes;
      plan.transform_rows_in_place(scratch, lanes, true, more_scratch);
      }
    // The rows of Z are in digit-reversed order.
    typename complex_plan<T0>::row_index index_k(plan, 0), index_mk(plan, 0);
    const T0 *const c = cosines(), *const s = sines(), g = fct * T0(0.5);
    spectrum_from_half_row0(scratch, spectrum(0), spectrum(m), lanes, fct);
    for (size_t k = 1; k <= m / 2; ++k)
      {
      index_k.up();
      index_mk.down();
      const T0 *const zk = scratch + 2 * index_k.row() * lanes;
      const T0 *const zmk = scratch + 2 * index_mk.row() * lanes;
      if (conj)
        spectrum_from_half_row<true>(zk, zmk, spectrum(k), spectrum(m - k), lanes, c[k], s[k], g);
      else
        spectrum_from_half_row<false>(zk, zmk, spectrum(k), spectrum(m - k), lanes, c[k], s[k], g);
      }
    }

  template<typename Spectrum>
  void backward_rows(const Spectrum &spectrum, T0 *out, ptrdiff_t stride, ptrdiff_t line_stride,
      size_t lanes, T0 fct, bool conj, T0 *scratch) const
    {
    const complex_plan<T0> &plan = *half.rows_plan();
    const T0 *const c = cosines(), *const s = sines();
    half_from_spectrum_row0(spectrum(0), spectrum(m), scratch, lanes, fct);
    for (size_t k = 1; k <= m / 2; ++k)
      {
      T0 *const zk = scratch + 2 * k * lanes, *const zmk = scratch + 2 * (m - k) * lanes;
      if (conj)
        half_from_spectrum_row<true>(spectrum(k), spectrum(m - k), zk, zmk, lanes, c[k], s[k], fct);
      else
        half_from_spectrum_row<false>(
            spectrum(k), spectrum(m - k), zk, zmk, lanes, c[k], s[k], fct);
      }
    const ptrdiff_t number_bytes = sizeof(T0);
    if ((line_stride == number_bytes) && (stride % number_bytes == 0))
      {
      plan.transform_rows_to_split(
          scratch, lanes, out, bytes_after<T0>(out, stride), 2 * stride / number_bytes);
      return;
      }
    T0 *const more_scratch = scratch + 2 * m * lanes;
    plan.transform_rows_in_place(scratch, lanes, false, more_scratch);
    typename complex_plan<T0>::row_index index(plan, 0);
    for (size_t j = 0; j < m; ++j, index.up())
      scatter_row(bytes_after<T0>(out, ptrdiff_t(2 * j) * stride),
          bytes_after<T0>(out, ptrdiff_t(2 * j + 1) * stride), line_stride,
          scratch + 2 * index.row() * lanes, lanes);
    }
  };
// ---- end pocketfft_rvv/real_even.h ----
// ---- begin pocketfft_rvv/real_passes.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the pass between a line of real numbers of odd length and the blocks of
// complex numbers, with its butterflies. real_odd.h explains the algorithm.
//
// ip = 2h+1 is the radix, and the line has ip*m elements. The butterflies i = 0 ... m-1 of the pass
// have the elements i + m*j of the line as legs j, on one side, and element i of all blocks on the
// other.

// ---- butterflies ----

// Both directions have the same butterflies. Their input is a number a and two numbers p_j, q_j for
// each pair j, ip-j of the other legs, 1 <= j <= h. Their output is the sum of a and all p_j, and
// for each pair k, ip-k of the other outputs, 1 <= k <= h, the two numbers
//   u_k = a + sum_j cos(2 pi j*k/ip) p_j,    v_k = sum_j sin(2 pi j*k/ip) q_j.
// The object io reads and writes them. It knows what they are, see real_pass_io.

struct real_radix3
  {
  static constexpr size_t ip = 3;
  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    constexpr T s1 = constants<T>::sin1_3();
    const size_t vl = io.vl;
    const vec a = io.read_first();
    vec p, q;
    io.read_pair(1, p, q);
    io.write_first(R::add(a, p, vl));
    io.write_pair(1, R::fms(a, p, T(0.5), vl), R::mul(q, s1, vl));
    }
  };

struct real_radix5
  {
  static constexpr size_t ip = 5;
  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    constexpr T c1 = constants<T>::cos1_5(), s1 = constants<T>::sin1_5();
    constexpr T c2 = constants<T>::cos2_5(), s2 = constants<T>::sin2_5();
    const size_t vl = io.vl;
    const vec a = io.read_first();
    vec p1, q1, p2, q2;
    io.read_pair(1, p1, q1);
    io.read_pair(2, p2, q2);
    io.write_first(R::add(R::add(a, p1, vl), p2, vl));
    io.write_pair(
        1, R::fma(R::fma(a, p1, c1, vl), p2, c2, vl), R::fma(R::mul(q1, s1, vl), q2, s2, vl));
    io.write_pair(
        2, R::fma(R::fma(a, p1, c2, vl), p2, c1, vl), R::fms(R::mul(q1, s2, vl), q2, s1, vl));
    }
  };

struct real_radix7
  {
  static constexpr size_t ip = 7;
  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using T = typename R::T;
    using vec = typename R::vec;
    constexpr T c1 = constants<T>::cos1_7(), s1 = constants<T>::sin1_7();
    constexpr T c2 = constants<T>::cos2_7(), s2 = constants<T>::sin2_7();
    constexpr T c3 = constants<T>::cos3_7(), s3 = constants<T>::sin3_7();
    const size_t vl = io.vl;
    const vec a = io.read_first();
    vec p1, q1, p2, q2, p3, q3;
    io.read_pair(1, p1, q1);
    io.read_pair(2, p2, q2);
    io.read_pair(3, p3, q3);
    io.write_first(R::add(R::add(a, p1, vl), R::add(p2, p3, vl), vl));
    io.write_pair(1, R::fma(R::fma(R::fma(a, p1, c1, vl), p2, c2, vl), p3, c3, vl),
        R::fma(R::fma(R::mul(q1, s1, vl), q2, s2, vl), q3, s3, vl));
    io.write_pair(2, R::fma(R::fma(R::fma(a, p1, c2, vl), p2, c3, vl), p3, c1, vl),
        R::fms(R::fms(R::mul(q1, s2, vl), q2, s3, vl), q3, s1, vl));
    io.write_pair(3, R::fma(R::fma(R::fma(a, p1, c3, vl), p2, c1, vl), p3, c2, vl),
        R::fma(R::fms(R::mul(q1, s3, vl), q2, s1, vl), q3, s2, vl));
    }
  };

// Any odd radix
template<typename T0>
struct real_radix_any
  {
  size_t ip;
  const T0 *roots;  // cos and sin of 2 pi j/ip in roots[2*j] and roots[2*j+1] for 0 <= j < ip
  T0 *pairs;        // scratch memory for ip-1 vectors: p_1, q_1, p_2, q_2, ...

  template<typename IO>
  POCKETFFT_RVV_INLINE void run(const IO &io) const
    {
    using R = typename IO::R;
    using vec = typename R::vec;
    const size_t vl = io.vl, h = ip / 2;
    const vec a = io.read_first();
    io.write_first(add_and_store_pairs(io, a));
    // Two pairs of outputs in each sweep over the p_j and q_j. If h is odd, the last sweep
    // calculates the same pair twice.
    for (size_t k1 = 1; k1 <= h; k1 += 2)
      {
      const size_t k2 = k1 < h ? k1 + 1 : k1;
      size_t jk1 = k1, jk2 = k2;  // j*k1 and j*k2 modulo ip
      vec p = R::load(pairs, vl), q = R::load(pairs + vl, vl);
      vec u1 = R::fma(a, p, roots[2 * jk1], vl), v1 = R::mul(q, roots[2 * jk1 + 1], vl);
      vec u2 = R::fma(a, p, roots[2 * jk2], vl), v2 = R::mul(q, roots[2 * jk2 + 1], vl);
      for (size_t j = 2; j <= h; ++j)
        {
        jk1 += k1;
        if (jk1 >= ip) jk1 -= ip;
        jk2 += k2;
        if (jk2 >= ip) jk2 -= ip;
        p = R::load(pairs + (2 * j - 2) * vl, vl);
        q = R::load(pairs + (2 * j - 1) * vl, vl);
        u1 = R::fma(u1, p, roots[2 * jk1], vl);
        v1 = R::fma(v1, q, roots[2 * jk1 + 1], vl);
        u2 = R::fma(u2, p, roots[2 * jk2], vl);
        v2 = R::fma(v2, q, roots[2 * jk2 + 1], vl);
        }
      io.write_pair(k1, u1, v1);
      if (k2 != k1) io.write_pair(k2, u2, v2);
      }
    }

  private:
  // Reads all p_j and q_j and stores them in `pairs`. Returns the sum of a and the p_j.
  template<typename IO, typename vec>
  POCKETFFT_RVV_INLINE vec add_and_store_pairs(const IO &io, vec a) const
    {
    using R = typename IO::R;
    const size_t vl = io.vl, h = ip / 2;
    vec sum = a;
    for (size_t j = 1; j <= h;)
      {
      vec partial_sum = R::set(T0(0), vl);
      for (const size_t last = min_size(j + pairs_per_partial_sum() - 1, h); j <= last; ++j)
        {
        vec p, q;
        io.read_pair(j, p, q);
        R::store(pairs + (2 * j - 2) * vl, p, vl);
        R::store(pairs + (2 * j - 1) * vl, q, vl);
        partial_sum = R::add(partial_sum, p, vl);
        }
      sum = R::add(sum, partial_sum, vl);
      }
    return sum;
    }
  };

// ---- where the butterflies read and write ----

// On one side of the pass are the legs of real numbers, on the other one the blocks of complex
// numbers. Both have a class for one line, which has its lanes along i, and one for lines in lock
// step, with a line in each lane. get() and put() are for vl lanes from the one that the object
// points to; from_lane(l) leaves out the lanes before l, and after() goes to another row. Number is
// T0, or const T0 for the input.

// Leg j of one line begins m*j numbers after leg 0.
template<typename R, typename Number>
struct legs_of_line
  {
  using vec = typename R::vec;
  Number *x;
  size_t m;

  POCKETFFT_RVV_INLINE vec get(size_t j, size_t vl) const { return R::load(x + m * j, vl); }
  POCKETFFT_RVV_INLINE void put(size_t j, vec a, size_t vl) const { R::store(x + m * j, a, vl); }
  };

// Leg j of several lines is a row of real numbers. Strides are in bytes.
template<typename R, typename Number>
struct legs_of_rows
  {
  using vec = typename R::vec;
  Number *x;
  ptrdiff_t leg_stride, line_stride;

  POCKETFFT_RVV_INLINE legs_of_rows after(ptrdiff_t bytes) const
    {
    return {bytes_after_v<typename R::T>(x, bytes), leg_stride, line_stride};
    }
  POCKETFFT_RVV_INLINE legs_of_rows from_lane(size_t l) const
    {
    return after(ptrdiff_t(l) * line_stride);
    }
  POCKETFFT_RVV_INLINE vec get(size_t j, size_t vl) const
    {
    return load_lanes<R>(after(ptrdiff_t(j) * leg_stride).x, 0, line_stride, vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t j, vec a, size_t vl) const
    {
    store_lanes<R>(after(ptrdiff_t(j) * leg_stride).x, 0, line_stride, a, vl);
    }
  };

// The blocks of one line are in split format, element i of block b at b + (h+1)*i.
template<typename R, typename Number>
struct blocks_of_line
  {
  using vec = typename R::vec;
  Number *re, *im;
  ptrdiff_t stride;  // (h+1) numbers, in bytes

  POCKETFFT_RVV_INLINE void get(size_t b, vec &a_re, vec &a_im, size_t vl) const
    {
    a_re = R::load_strided(re + b, stride, vl);
    a_im = R::load_strided(im + b, stride, vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t b, vec a_re, vec a_im, size_t vl) const
    {
    R::store_strided(re + b, stride, a_re, vl);
    R::store_strided(im + b, stride, a_im, vl);
    }
  };

// Element i of a block of several lines is a packed row.
template<typename R, typename Number>
struct blocks_of_rows
  {
  using vec = typename R::vec;
  Number *z;
  size_t block_size;  // in numbers

  POCKETFFT_RVV_INLINE blocks_of_rows after(size_t numbers) const
    {
    return {z + numbers, block_size};
    }
  POCKETFFT_RVV_INLINE blocks_of_rows from_lane(size_t l) const { return after(2 * l); }
  POCKETFFT_RVV_INLINE void get(size_t b, vec &a_re, vec &a_im, size_t vl) const
    {
    load_packed<R>(z + b * block_size, 0, a_re, a_im, vl);
    }
  POCKETFFT_RVV_INLINE void put(size_t b, vec a_re, vec a_im, size_t vl) const
    {
    store_packed<R>(z + b * block_size, 0, a_re, a_im, vl);
    }
  };

// The twiddle factor for element i of block b > 0 is (cos, sin) of 2 pi (h+b)*i/n; block 0 has
// none. The lanes of one line have factors of their own, lines in lock step have the same one.
template<typename R>
struct twiddles_of_line
  {
  using T = typename R::T;
  using vec = typename R::vec;
  static constexpr bool all_one = false;
  const T *w;  // in a chunk of the twiddle_table, the cosine of block 1 for lane 0

  POCKETFFT_RVV_INLINE vec cos(size_t b, size_t vl) const
    {
    return R::load(w + ptrdiff_t(2 * b - 2) * twiddle_chunk<T>(), vl);
    }
  POCKETFFT_RVV_INLINE vec sin(size_t b, size_t vl) const
    {
    return R::load(w + ptrdiff_t(2 * b - 1) * twiddle_chunk<T>(), vl);
    }
  };
template<typename R, bool one>
struct twiddles_of_row
  {
  using T = typename R::T;
  static constexpr bool all_one = one;  // for i = 0
  twiddle_shared<T> w;

  POCKETFFT_RVV_INLINE T cos(size_t b, size_t) const { return w.cos(ptrdiff_t(b)); }
  POCKETFFT_RVV_INLINE T sin(size_t b, size_t) const { return w.sin(ptrdiff_t(b)); }
  };

// What the butterflies read and write:
//   forward    a, p_j and q_j are leg 0, the sum and the difference of the legs j and ip-j;
//              the residues k and ip-k get u_k - i v_k and u_k + i v_k, and the latter is stored
//   backward   a is the real number of residue 0, p_j + i q_j the complex one of residue ip-j;
//              the legs k and ip-k get u_k + v_k and u_k - v_k
template<typename Ops, bool forward, typename Legs, typename Blocks, typename Twiddles>
struct real_pass_io;

template<typename Ops, typename Legs, typename Blocks, typename Twiddles>
struct real_pass_io<Ops, true, Legs, Blocks, Twiddles>
  {
  using R = Ops;
  using vec = typename R::vec;
  size_t vl, h;
  Legs legs;
  Blocks blocks;
  Twiddles twiddles;

  POCKETFFT_RVV_INLINE vec read_first() const { return legs.get(0, vl); }
  POCKETFFT_RVV_INLINE void read_pair(size_t j, vec &p, vec &q) const
    {
    const vec a = legs.get(j, vl), b = legs.get(2 * h + 1 - j, vl);
    p = R::add(a, b, vl);
    q = R::sub(a, b, vl);
    }
  POCKETFFT_RVV_INLINE void write_first(vec sum) const
    {
    blocks.put(0, sum, R::set(typename R::T(0), vl), vl);
    }
  POCKETFFT_RVV_INLINE void write_pair(size_t k, vec u, vec v) const
    {
    const size_t b = h + 1 - k;  // the block of residue ip-k
    if (!Twiddles::all_one)
      multiply_conj<R>(u, v, twiddles.cos(b, vl), twiddles.sin(b, vl), u, v, vl);
    blocks.put(b, u, v, vl);
    }
  };

template<typename Ops, typename Legs, typename Blocks, typename Twiddles>
struct real_pass_io<Ops, false, Legs, Blocks, Twiddles>
  {
  using R = Ops;
  using vec = typename R::vec;
  size_t vl, h;
  Legs legs;
  Blocks blocks;
  Twiddles twiddles;

  POCKETFFT_RVV_INLINE vec read_first() const
    {
    vec re, zero;
    blocks.get(0, re, zero, vl);
    return re;
    }
  POCKETFFT_RVV_INLINE void read_pair(size_t j, vec &p, vec &q) const
    {
    const size_t b = h + 1 - j;  // the block of residue ip-j
    blocks.get(b, p, q, vl);
    if (!Twiddles::all_one) multiply<R>(p, q, twiddles.cos(b, vl), twiddles.sin(b, vl), p, q, vl);
    }
  POCKETFFT_RVV_INLINE void write_first(vec sum) const { legs.put(0, sum, vl); }
  POCKETFFT_RVV_INLINE void write_pair(size_t k, vec u, vec v) const
    {
    legs.put(k, R::add(u, v, vl), vl);
    legs.put(2 * h + 1 - k, R::sub(u, v, vl), vl);
    }
  };

// ---- the pass ----

// These are classes with one function, so that real_odd_plan::run_pass() can choose the butterfly
// for all of them. X and Z are T0, or const T0 for the input. Butterflies are passed by value: with
// a reference, compilers read their members again after every store.

// One line, forward from the numbers x to the blocks, backward from the blocks to x
template<bool forward>
struct real_line_pass
  {
  template<typename Butterfly, typename T0, typename X, typename Z>
  static POCKETFFT_RVV_TARGET void run(
      const Butterfly butterfly, size_t m, const twiddle_table<T0> twiddles, X *x, Z *re, Z *im)
    {
    if (chunk_fits_one_register<T0>(m))
      run_with<vector_ops<T0, 1>>(butterfly, m, twiddles, x, re, im);
    else
      run_with<vector_ops<T0, 2>>(butterfly, m, twiddles, x, re, im);
    }

  private:
  template<typename R, typename Butterfly, typename T0, typename X, typename Z>
  static POCKETFFT_RVV_INLINE void run_with(
      const Butterfly butterfly, size_t m, const twiddle_table<T0> &twiddles, X *x, Z *re, Z *im)
    {
    using IO =
        real_pass_io<R, forward, legs_of_line<R, X>, blocks_of_line<R, Z>, twiddles_of_line<R>>;
    const size_t h = butterfly.ip / 2, chunk = size_t(twiddle_chunk<T0>());
    const ptrdiff_t stride = ptrdiff_t((h + 1) * sizeof(T0));
    for (size_t begin = 0; begin < m; begin += chunk)
      {
      const T0 *const w = twiddles.chunk(begin);
      for (size_t i = begin, vl, end = min_size(begin + chunk, m); i < end; i += vl)
        {
        vl = R::setvl(end - i);
        butterfly.run(
            IO{vl, h, {x + i, m}, {re + (h + 1) * i, im + (h + 1) * i, stride}, {w + (i - begin)}});
        }
      }
    }
  };

// Butterflies for several lines in lock step
template<bool forward, typename R, typename Butterfly, typename X, typename Z, typename Twiddles>
POCKETFFT_RVV_INLINE void real_lanes(const Butterfly butterfly, size_t lanes,
    const legs_of_rows<R, X> &legs, const blocks_of_rows<R, Z> &blocks, const Twiddles &twiddles)
  {
  using IO = real_pass_io<R, forward, legs_of_rows<R, X>, blocks_of_rows<R, Z>, Twiddles>;
  for (size_t l = 0, vl; l < lanes; l += vl)
    {
    vl = R::setvl(lanes - l);
    butterfly.run(IO{vl, butterfly.ip / 2, legs.from_lane(l), blocks.from_lane(l), twiddles});
    }
  }

// Several lines, from the numbers x to the blocks at z. Strides are in bytes, from one element of a
// line to the next and from line to line. Element i of a block goes to its packed row i.
struct real_rows_forward
  {
  template<typename Butterfly, typename T0>
  static POCKETFFT_RVV_TARGET void run(const Butterfly butterfly, size_t m,
      const twiddle_table<T0> twiddles, size_t lanes, const T0 *x, ptrdiff_t stride,
      ptrdiff_t line_stride, T0 *z)
    {
    using R = vector_ops<T0, 1>;
    const legs_of_rows<R, const T0> legs{x, ptrdiff_t(m) * stride, line_stride};
    const blocks_of_rows<R, T0> blocks{z, 2 * m * lanes};
    real_lanes<true>(butterfly, lanes, legs, blocks, twiddles_of_row<R, true>{twiddles.at(0)});
    for (size_t i = 1; i < m; ++i)
      real_lanes<true>(butterfly, lanes, legs.after(ptrdiff_t(i) * stride),
          blocks.after(2 * i * lanes), twiddles_of_row<R, false>{twiddles.at(i)});
    }
  };

// Several lines, from the blocks at z to the numbers x. Element i of a block is in the packed row
// where the complex transform of the block has left it.
struct real_rows_backward
  {
  template<typename Butterfly, typename T0>
  static POCKETFFT_RVV_TARGET void run(const Butterfly butterfly, size_t m,
      const twiddle_table<T0> twiddles, size_t lanes, T0 *x, ptrdiff_t stride,
      ptrdiff_t line_stride, const T0 *z, const complex_plan<T0> *transform)
    {
    using R = vector_ops<T0, 1>;
    const legs_of_rows<R, T0> legs{x, ptrdiff_t(m) * stride, line_stride};
    const blocks_of_rows<R, const T0> blocks{z, 2 * m * lanes};
    typename complex_plan<T0>::row_index index(*transform, 0);
    real_lanes<false>(butterfly, lanes, legs, blocks, twiddles_of_row<R, true>{twiddles.at(0)});
    for (size_t i = 1; i < m; ++i)
      {
      index.up();
      real_lanes<false>(butterfly, lanes, legs.after(ptrdiff_t(i) * stride),
          blocks.after(2 * index.row() * lanes), twiddles_of_row<R, false>{twiddles.at(i)});
      }
    }
  };
// ---- end pocketfft_rvv/real_passes.h ----
// ---- begin pocketfft_rvv/real_odd.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: real transforms of odd length, by one pass over real numbers and complex
// transforms of what it leaves.
//
// A pass over real numbers costs half as much as one over complex numbers, so it gets the most
// expensive radix: the length is n = ip*m, and ip = 2h+1 is its largest prime factor. With
// w = exp(-2 pi i/n), the spectrum X of a line x is
//   X[r + ip*k] = sum_i w^(ip*i*k) y_r[i],   where   y_r[i] = w^(r*i) sum_j w^(m*r*j) x[i + m*j]
// for the residues 0 <= r < ip and the legs 0 <= j < ip, with 0 <= i, k < m. The pass calculates
// all y_r, and each of them is then transformed by itself. Because x is real, the residues r and
// ip-r have conjugate results, and one of the two is enough. What is left are h+1 blocks: block 0
// has the residue 0 and block b the residue h+b, for 1 <= b <= h.
//
// The way back is the mirror image: complex transforms of the blocks, then the pass from them to x.

// ---- between the blocks of one line and its spectrum ----

// Complex numbers, the parts of element k at re + k*distance and im + k*distance
template<typename Number>
struct split_numbers
  {
  Number *re, *im;
  ptrdiff_t distance;
  };

// to[k] = from[k], the real parts times fct_re and the imaginary parts times fct_im
template<typename T0>
POCKETFFT_RVV_INLINE void copy_scaled(const split_numbers<const T0> &from,
    const split_numbers<T0> &to, size_t count, T0 fct_re, T0 fct_im)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t from_stride = from.distance * ptrdiff_t(sizeof(T0));
  const ptrdiff_t to_stride = to.distance * ptrdiff_t(sizeof(T0));
  for (size_t k = 0, vl; k < count; k += vl)
    {
    vl = R::setvl(count - k);
    const ptrdiff_t i = ptrdiff_t(k) * from.distance, o = ptrdiff_t(k) * to.distance;
    const auto re = R::load_strided(from.re + i, from_stride, vl);
    const auto im = R::load_strided(from.im + i, from_stride, vl);
    R::store_strided(to.re + o, to_stride, R::mul(re, fct_re, vl), vl);
    R::store_strided(to.im + o, to_stride, R::mul(im, fct_im, vl), vl);
    }
  }

// ---- the plan ----

template<typename T0>
class real_odd_plan final : public real_line_plan<T0>
  {
  private:
  size_t n, ip, m, h;              // n = ip*m, ip = 2h+1
  size_t im_distance;              // from the real to the imaginary parts of the blocks of one line
  complex_plan<T0> transform;      // of a block, and for one line of all blocks at once
  arr<T0> twiddle_factors, roots;  // see twiddles() and run_pass()

  // The numbers in the table of roots, which only real_radix_any needs
  static size_t roots_size(size_t radix) { return radix > real_radix7::ip ? 2 * radix : 0; }

  twiddle_table<T0> twiddles() const { return {twiddle_factors.data(), h}; }

  // Runs one of the classes of real_passes.h with the butterfly of radix ip. vectors: scratch
  // memory for ip-1 of them; args: where the pass reads and writes
  template<typename Pass, typename... Args>
  void run_pass(T0 *vectors, Args... args) const
    {
    switch (ip)
      {
    case 3: Pass::run(real_radix3(), m, twiddles(), args...); break;
    case 5: Pass::run(real_radix5(), m, twiddles(), args...); break;
    case 7: Pass::run(real_radix7(), m, twiddles(), args...); break;
    default: Pass::run(real_radix_any<T0>{ip, roots.data(), vectors}, m, twiddles(), args...);
      }
    }

  // Transforms the blocks of one line, which are at the beginning of the scratch memory. The result
  // is at the returned address, in the same format.
  const T0 *transform_blocks(T0 *scratch, bool fwd) const
    {
    return transform.transform_batch(
        {nullptr, scratch, scratch + im_distance}, fwd, {scratch, im_distance});
    }

  // Element i of a transformed block with residue r is element k = r + ip*i of the spectrum. Beyond
  // n/2 it is the conjugate of X[n-k]. That is so for the elements i >= m/2 of a block b > 0, and
  // for the elements i > m/2 of block 0, which are the conjugates of its others.

  // One line: the elements i, i+1, ... of block b; z points to the blocks.
  template<typename Number>
  POCKETFFT_RVV_INLINE split_numbers<Number> in_block(Number *z, size_t b, size_t i) const
    {
    Number *const re = z + b + (h + 1) * i;
    return {re, re + im_distance, ptrdiff_t(h + 1)};
    }
  // One line: X[k], X[k+step], ... of an interleaved spectrum with X[k] at spectrum + 2*k
  template<typename Number>
  static POCKETFFT_RVV_INLINE split_numbers<Number> in_spectrum(
      Number *spectrum, size_t k, ptrdiff_t step)
    {
    return {spectrum + 2 * k, spectrum + 2 * k + 1, 2 * step};
    }

  // One line: from the transformed blocks to the spectrum, except for X[0], which is real
  POCKETFFT_RVV_INLINE void spectrum_from_blocks(const T0 *z, T0 *spectrum, T0 fct, T0 fct_im) const
    {
    const size_t half = m / 2;
    const ptrdiff_t step = ptrdiff_t(ip);
    copy_scaled<T0>(in_block(z, 0, 1), in_spectrum(spectrum, ip, step), half, fct, fct_im);
    for (size_t b = 1; b <= h; ++b)
      {
      const size_t r = h + b;
      copy_scaled<T0>(in_block(z, b, 0), in_spectrum(spectrum, r, step), half, fct, fct_im);
      copy_scaled<T0>(in_block(z, b, half), in_spectrum(spectrum, n - r - ip * half, -step),
          m - half, fct, -fct_im);
      }
    }
  // The way back. A block b > 0 stands for two residues, r and ip-r, so it counts twice.
  POCKETFFT_RVV_INLINE void blocks_from_spectrum(const T0 *spectrum, T0 *z, T0 fct, T0 fct_im) const
    {
    const size_t half = m / 2;
    const ptrdiff_t step = ptrdiff_t(ip);
    copy_scaled<T0>(in_spectrum(spectrum, ip, step), in_block(z, 0, 1), half, fct, fct_im);
    copy_scaled<T0>(
        in_spectrum(spectrum, ip * half, -step), in_block(z, 0, m - half), half, fct, -fct_im);
    for (size_t b = 1; b <= h; ++b)
      {
      const size_t r = h + b;
      copy_scaled<T0>(in_spectrum(spectrum, r, step), in_block(z, b, 0), half, 2 * fct, 2 * fct_im);
      copy_scaled<T0>(in_spectrum(spectrum, n - r - ip * half, -step), in_block(z, b, half),
          m - half, 2 * fct, -2 * fct_im);
      }
    }

  // Several lines: calls f(i, k, conj_k) for the elements i of block b, one after the other.
  // Element i is X[k], or if conj_k, the conjugate of X[k].
  template<typename F>
  void each_element(size_t b, const F &f) const
    {
    const size_t r = b == 0 ? 0 : h + b, below_half = b == 0 ? m / 2 + 1 : m / 2;
    for (size_t i = 0; i < below_half; ++i)
      f(i, r + ip * i, false);
    for (size_t i = below_half; i < m; ++i)
      f(i, n - r - ip * i, true);
    }
  // The factor for the imaginary part of X[k], if fct is the one for the real part. X[0] is real.
  static T0 imaginary_factor(size_t k, bool conj, T0 fct)
    {
    return k == 0 ? T0(0) : (conj ? -fct : fct);
    }

  // The numbers in the packed rows of one block
  size_t block_size(size_t lanes) const { return 2 * m * lanes; }

  public:
  // length: odd; largest_factor: its largest prime factor, or 1 for length 1
  real_odd_plan(size_t length, size_t largest_factor)
      : n(length),
        ip(largest_factor),
        m(n / ip),
        h(ip / 2),
        im_distance(scratch_distance<T0>((h + 1) * m)),
        transform(m, h + 1),
        twiddle_factors(m > 1 ? twiddle_table<T0>::size(h, m) : 0),
        roots(roots_size(ip))
    {
    if (roots.size() > 0) roots_of_unity(roots.data(), ip, ip - 1);
    if (m > 1) pass_twiddles(twiddle_factors.data(), n, h + 1, ip, m);
    }

  // ---- one line; the length must not be a prime number ----

  // Two buffers for the blocks, and behind them what the complex transform needs or ip-1 vectors of
  // two registers
  size_t scratch_size() const override
    {
    const size_t vectors = 2 * (ip - 1) * lanes_per_register<T0>();
    return 4 * im_distance + std::max(transform.butterfly_scratch_size(), vectors);
    }

  POCKETFFT_RVV_TARGET void forward(
      const T0 *in, T0 *spectrum, T0 &x0, T0 &, T0 fct, bool conj, T0 *scratch) const override
    {
    run_pass<real_line_pass<true>>(scratch + 4 * im_distance, in, scratch, scratch + im_distance);
    const T0 *const z = transform_blocks(scratch, true);
    x0 = z[0] * fct;
    spectrum_from_blocks(z, spectrum, fct, conj ? -fct : fct);
    }

  POCKETFFT_RVV_TARGET void backward(
      const T0 *spectrum, T0 x0, T0, T0 *out, T0 fct, bool conj, T0 *scratch) const override
    {
    scratch[0] = x0 * fct;
    scratch[im_distance] = T0(0);
    blocks_from_spectrum(spectrum, scratch, fct, conj ? -fct : fct);
    const T0 *const z = transform_blocks(scratch, false);
    run_pass<real_line_pass<false>>(scratch + 4 * im_distance, out, z, z + im_distance);
    }

  // ---- lines in lock step, as in real_even_plan ----

  // The packed rows of all blocks, and behind them what the complex transform needs or ip-1 vectors
  // of one register
  size_t rows_scratch(size_t lanes) const
    {
    const size_t vectors = (ip - 1) * lanes_per_register<T0>();
    return (h + 1) * block_size(lanes) + std::max(transform.butterfly_scratch_size(), vectors);
    }

  template<typename Spectrum>
  void forward_rows(const T0 *in, ptrdiff_t stride, ptrdiff_t line_stride, const Spectrum &spectrum,
      size_t lanes, T0 fct, bool conj, T0 *scratch) const
    {
    T0 *const more_scratch = scratch + (h + 1) * block_size(lanes);
    run_pass<real_rows_forward>(more_scratch, lanes, in, stride, line_stride, scratch);
    typename complex_plan<T0>::row_index index(transform, 0);  // begins anew with every block
    for (size_t b = 0; b <= h; ++b)
      {
      T0 *const z = scratch + b * block_size(lanes);
      transform.transform_rows_in_place(z, lanes, true, more_scratch);
      each_element(b,
          [&](size_t, size_t k, bool conj_k)
          {
            if ((b > 0) || !conj_k)  // block 0 has its elements beyond n/2 below n/2, too
              write_complex_row(spectrum(k), z + 2 * index.row() * lanes, lanes, fct,
                  imaginary_factor(k, conj_k != conj, fct));
            index.up();
          });
      }
    }

  template<typename Spectrum>
  void backward_rows(const Spectrum &spectrum, T0 *out, ptrdiff_t stride, ptrdiff_t line_stride,
      size_t lanes, T0 fct, bool conj, T0 *scratch) const
    {
    T0 *const more_scratch = scratch + (h + 1) * block_size(lanes);
    for (size_t b = 0; b <= h; ++b)
      {
      T0 *const z = scratch + b * block_size(lanes);
      const T0 fct_b = b == 0 ? fct : 2 * fct;  // see blocks_from_spectrum()
      each_element(b,
          [&](size_t i, size_t k, bool conj_k)
          {
            read_complex_row(spectrum(k), z + 2 * i * lanes, lanes, fct_b,
                imaginary_factor(k, conj_k != conj, fct_b));
          });
      transform.transform_rows_in_place(z, lanes, false, more_scratch);
      }
    run_pass<real_rows_backward>(
        more_scratch, lanes, out, stride, line_stride, scratch, &transform);
    }
  };
// ---- end pocketfft_rvv/real_odd.h ----
// ---- begin pocketfft_rvv/real_transform.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: the real transforms of one length, for a line by itself and for lines in
// lock step. The class pocketfft_r has one of these objects.

// Lines that lie one after the other must be transposed for passes in lock step, and the longer
// they are, the better they fill the vectors by themselves. This is the number of lines of n real
// numbers from which on lock step pays, or 0 if it never does because n is larger than `longest`.
template<typename T0>
size_t min_lines_for_lock_step(size_t n, size_t longest)
  {
  if (n > longest) return 0;
  const size_t lanes = lanes_per_register<T0>();
  const bool long_line = n > tuning::registers_of_a_long_line() * lanes;
  return std::max(tuning::min_lines(), long_line ? 2 * lanes : lanes);
  }

// For types without vector instructions, such as long double, pocketfft_r uses its scalar code.
template<typename T0, bool vectorized = is_vectorized<T0>()>
class real_transform
  {
  public:
  explicit real_transform(size_t) {}
  bool available() const { return false; }
  void exec(T0 *, T0, bool) const {}
  };

template<typename T0>
class real_transform<T0, true>
  {
  private:
  size_t n;
  bool usable;   // the CPU has V
  bool by_sums;  // `line` is a real_prime_plan

  // One of these two is for lines in lock step, depending on whether the length is even or odd.
  made_on_first_use<real_even_plan<T0>> even;
  made_on_first_use<real_odd_plan<T0>> odd;
  std::unique_ptr<const real_line_plan<T0>> single;  // can do single lines only

  // The fastest plan for a single line: one of the three above, or null for formulas
  const real_line_plan<T0> *line;

  // The length of the convolution for Bluestein's algorithm, or 0 if real_odd_plan is faster. For
  // lengths with a prime factor that has no butterfly of its own; a line of a prime length has no
  // other way than the convolution.
  size_t convolution_length(const radices &factors) const
    {
    const size_t largest = factors.radix[0], m = n / largest;
    if (m == 1)
      return bluestein_plan<T0>::cheapest_convolution(n, std::numeric_limits<double>::max());
    const double pass = double(n) * tuning::real_pass_cost(largest);
    const double blocks = passes_cost<T0>(radices(m), (largest + 1) / 2);
    return bluestein_plan<T0>::cheapest_convolution(n, pass + blocks);
    }

  // Makes the fastest plan for a single line of odd length.
  const real_line_plan<T0> *make_odd_line()
    {
    const radices factors(n);
    const size_t largest = factors.radix[0];
    const bool own_butterflies = factors.largest_any == 0;
    if ((largest == n) && (n <= tuning::max_prime_real()))
      {
      // If there is a butterfly for this length, a complex transform with it is faster than the
      // sums.
      by_sums = !own_butterflies;
      if (by_sums)
        single.reset(new real_prime_plan<T0>(n));
      else
        single.reset(new real_as_complex_plan<T0>(n, 0));
      return single.get();
      }
    const size_t convolution = own_butterflies ? 0 : convolution_length(factors);
    if (convolution == 0) return &odd.set(new real_odd_plan<T0>(n, largest));
    single.reset(new real_as_complex_plan<T0>(n, convolution));
    return single.get();
    }

  public:
  explicit real_transform(size_t length)
      : n(length), usable(enabled()), by_sums(false), line(nullptr)
    {
    if (!usable || (n <= max_length_of_formulas())) return;
    line = n % 2 == 0 ? &even.set(new real_even_plan<T0>(n)) : make_odd_line();
    }

  // False: pocketfft_r has to use its scalar code, and nothing else here may be called.
  bool available() const { return usable; }

  // min_lines_for_lock_step(), but 0 for a prime length: its sums fill the vectors with one line.
  size_t min_lines(size_t longest) const
    {
    return by_sums ? 0 : min_lines_for_lock_step<T0>(n, longest);
    }

  // Calls f(plan) with the plan for lines in lock step, a real_even_plan or a real_odd_plan. False:
  // a prime factor of the length is too large for passes, and the lines have to be transformed one
  // by one.
  template<typename F>
  bool with_rows_plan(const F &f) const
    {
    const radices factors(n);
    if (factors.largest_any > tuning::max_lock_step_factor()) return false;
    if (n % 2 == 0)
      f(even.get([this]() { return new real_even_plan<T0>(n); }));
    else
      f(odd.get([&]() { return new real_odd_plan<T0>(n, factors.radix[0]); }));
    return true;
    }

  // One line, see real_line_plan
  size_t scratch_size() const { return line == nullptr ? 0 : line->scratch_size(); }
  void forward(const T0 *in, T0 *spectrum, T0 &x0, T0 &xm, T0 fct, bool conj, T0 *scratch) const
    {
    if (line == nullptr)
      forward_by_formula(n, in, spectrum, x0, xm, fct, conj);
    else
      line->forward(in, spectrum, x0, xm, fct, conj, scratch);
    }
  void backward(const T0 *spectrum, T0 x0, T0 xm, T0 *out, T0 fct, bool conj, T0 *scratch) const
    {
    if (line == nullptr)
      backward_by_formula(n, spectrum, x0, xm, out, fct, conj);
    else
      line->backward(spectrum, x0, xm, out, fct, conj, scratch);
    }

  // One line in place: from real numbers to the spectrum in FFTPACK's order, X[0], re X[1], im
  // X[1], re X[2] and so on, or back
  void exec(T0 *c, T0 fct, bool fwd) const
    {
    scratch_memory<T0> memory;
    T0 *const scratch = memory.get(scratch_size());
    T0 *const spectrum = c - 1;  // X[k] is at spectrum + 2*k
    T0 x0 = c[0], xm = n % 2 == 0 ? c[n - 1] : T0(0);
    if (!fwd)
      {
      backward(spectrum, x0, xm, c, fct, false, scratch);
      return;
      }
    forward(c, spectrum, x0, xm, fct, false, scratch);
    c[0] = x0;
    if (n % 2 == 0) c[n - 1] = xm;
    }
  };
// ---- end pocketfft_rvv/real_transform.h ----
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
// ---- begin pocketfft_rvv/array_lines.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: lines of an array that have a constant distance from each other, and
// copies of them in consecutive memory.

// Whether an address and some strides in bytes are multiples of `unit`, a power of 2
inline bool is_aligned(size_t unit, const void *address, std::initializer_list<ptrdiff_t> strides)
  {
  size_t bits = size_t(reinterpret_cast<uintptr_t>(address));
  for (ptrdiff_t stride : strides)
    bits |= size_t(stride);
  return bits % unit == 0;
  }

// ---- copies of lines ----

// Copies lines to a buffer. There, the elements of a line are consecutive, and the next line begins
// `distance` numbers further on. An element consists of N numbers; strides are in bytes. One vector
// of each line in turn, because neighbouring lines share their cache lines.
template<size_t N, typename T0>
POCKETFFT_RVV_TARGET void gather_lines(T0 *buffer, size_t distance, const T0 *lines,
    ptrdiff_t stride, ptrdiff_t line_stride, size_t length, size_t count)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < length; k += vl)
    {
    vl = R::setvl(length - k);
    const T0 *from = lines;
    T0 *to = buffer;
    for (size_t line = 0; line < count; ++line)
      {
      if (N == 1)
        R::store(to, R::load_strided(from, stride, vl), vl);
      else
        R::store_interleaved(
            to, R::load_strided(from, stride, vl), R::load_strided(from + 1, stride, vl), vl);
      from = bytes_after_v<T0>(from, line_stride);
      to += distance;
      }
    lines = bytes_after_v<T0>(lines, ptrdiff_t(vl) * stride);
    buffer += N * vl;
    }
  }

// The way back
template<size_t N, typename T0>
POCKETFFT_RVV_TARGET void scatter_lines(T0 *lines, ptrdiff_t stride, ptrdiff_t line_stride,
    const T0 *buffer, size_t distance, size_t length, size_t count)
  {
  using R = vector_ops<T0, 1>;
  for (size_t k = 0, vl; k < length; k += vl)
    {
    vl = R::setvl(length - k);
    const T0 *from = buffer;
    T0 *to = lines;
    for (size_t line = 0; line < count; ++line)
      {
      if (N == 1)
        R::store_strided(to, stride, R::load(from, vl), vl);
      else
        {
        const auto elements = R::load_interleaved(from, vl);
        R::store_strided(to, stride, R::get0(elements), vl);
        R::store_strided(to + 1, stride, R::get1(elements), vl);
        }
      from += distance;
      to = bytes_after_v<T0>(to, line_stride);
      }
    lines = bytes_after_v<T0>(lines, ptrdiff_t(vl) * stride);
    buffer += N * vl;
    }
  }

// Memory for copies of lines
template<typename T0>
struct line_buffer
  {
  arr<T0> memory;
  size_t distance = 0;  // from line to line, in numbers

  // Makes room for `count` lines of so many numbers. All calls for one buffer ask for the same.
  void reserve(size_t count, size_t numbers)
    {
    if (memory.size() != 0) return;
    distance = scratch_distance<T0>(numbers);
    memory.resize(count * distance);
    }
  T0 *line(size_t k) { return memory.data() + k * distance; }
  const T0 *line(size_t k) const { return memory.data() + k * distance; }
  };

// ---- lines of an array ----

// The type of the numbers of which an array element consists
template<typename Element>
struct number_of
  {
  using type = Element;
  };
template<typename T0>
struct number_of<cmplx<T0>>
  {
  using type = T0;
  };

// Lines of an array, with a constant distance from each other. Element is T0 or cmplx<T0>, const
// for input. Strides are in bytes; neither they nor the addresses need be multiples of sizeof(T0).
template<typename Element>
struct array_lines
  {
  using T0 = typename number_of<typename std::remove_const<Element>::type>::type;
  using T = typename std::conditional<std::is_const<Element>::value, const T0, T0>::type;
  using byte = typename std::conditional<std::is_const<Element>::value, const char, char>::type;
  static constexpr ptrdiff_t element_bytes = sizeof(Element);
  static constexpr size_t numbers = sizeof(Element) / sizeof(T0);  // in an element

  byte *first;            // element 0 of line 0
  ptrdiff_t stride;       // from element to element
  ptrdiff_t line_stride;  // from line to line
  size_t length;          // elements of a line

  // where a line begins
  T *line_address(size_t line) const
    {
    return bytes_after<T>(first, ptrdiff_t(line) * line_stride);
    }
  // where row k begins, the elements number k of all lines
  T *row_address(size_t k) const { return bytes_after<T>(first, ptrdiff_t(k) * stride); }
  // the rows begin, begin + step, begin + 2 * step, ...
  array_lines rows(size_t begin, ptrdiff_t step, size_t count) const
    {
    return {first + ptrdiff_t(begin) * stride, step * stride, line_stride, count};
    }

  // whether all numbers are at multiples of their size, as vector instructions need it
  bool aligned() const { return is_aligned(sizeof(T0), first, {stride, line_stride}); }
  bool consecutive() const { return (stride == element_bytes) && aligned(); }
  // as columns are in an array without gaps
  bool side_by_side() const { return line_stride == element_bytes; }

  // copies `count` lines, from line `begin` on, to the first lines of a buffer
  void gather(line_buffer<T0> &buffer, size_t begin, size_t count) const
    {
    T0 *const to = buffer.line(0);
    const size_t distance = buffer.distance;
    if (movable_as_double())
      gather_lines<1>(reinterpret_cast<double *>(to), distance / 2,
          reinterpret_cast<const double *>(line_address(begin)), stride, line_stride, length,
          count);
    else if (aligned())
      gather_lines<numbers>(to, distance, line_address(begin), stride, line_stride, length, count);
    else
      for (size_t line = 0; line < count; ++line)
        for (size_t k = 0; k < length; ++k)
          std::memcpy(to + line * distance + k * numbers, address(begin + line, k), element_bytes);
    }
  // and back
  void scatter(const line_buffer<T0> &buffer, size_t begin, size_t count) const
    {
    const T0 *const from = buffer.line(0);
    const size_t distance = buffer.distance;
    if (movable_as_double())
      scatter_lines<1>(reinterpret_cast<double *>(line_address(begin)), stride, line_stride,
          reinterpret_cast<const double *>(from), distance / 2, length, count);
    else if (aligned())
      scatter_lines<numbers>(
          line_address(begin), stride, line_stride, from, distance, length, count);
    else
      for (size_t line = 0; line < count; ++line)
        for (size_t k = 0; k < length; ++k)
          std::memcpy(
              address(begin + line, k), from + line * distance + k * numbers, element_bytes);
    }

  private:
  // A complex<float> at a multiple of 8 bytes, which is the rule, can be moved like one double.
  bool movable_as_double() const
    {
    return (numbers == 2) && (element_bytes == 8) && is_aligned(8, first, {stride, line_stride});
    }
  byte *address(size_t line, size_t k) const
    {
    return first + ptrdiff_t(line) * line_stride + ptrdiff_t(k) * stride;
    }
  };
// ---- end pocketfft_rvv/array_lines.h ----
// ---- begin pocketfft_rvv/arrays.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: all lines of an input and an output array along one axis. Which of them
// are transformed together, by which thread, and whether in lock step or one by one.

// ---- groups of lines, and the share of a thread ----

// All lines of two arrays along one axis, cut into groups. The lines along the innermost of the
// other axes, a run, have a constant distance from each other; a group is a part of a run.
//
// How a group is transformed should not depend on the number of threads, or the last bits of the
// result would. So the groups are the same for all threads, and a thread that has only a part of
// one knows how large the whole is.
//
// If there are several threads, each of them takes its share first. Then next() goes from group to
// group.
class line_partition
  {
  public:
  struct group
    {
    ptrdiff_t in_offset, out_offset;  // of its first line, in bytes
    size_t count;                     // lines of it that this thread has
    size_t whole;                     // all its lines
    };

  private:
  struct axis
    {
    size_t length;
    ptrdiff_t in_stride, out_stride;  // bytes
    size_t position;                  // of the current group
    };
  std::vector<axis> axes;  // all axes but the one of the transform, the innermost one last
  size_t remaining;        // lines of this thread, from the current group on
  bool own_groups;         // this thread cuts groups from its share only, see share_evenly()
  group current;

  static size_t magnitude(ptrdiff_t stride) { return size_t(stride < 0 ? -stride : stride); }
  // whether neighbours along axis a are closer to each other than along b; the output counts first
  static bool closer(const axis &a, const axis &b)
    {
    const size_t out_a = magnitude(a.out_stride), out_b = magnitude(b.out_stride);
    return out_a != out_b ? out_a < out_b : magnitude(a.in_stride) < magnitude(b.in_stride);
    }
  // An insertion sort: there are few axes, and those with equal strides have to keep their order.
  void sort_axes()
    {
    for (size_t k = 1; k < axes.size(); ++k)
      for (size_t j = k; (j > 0) && closer(axes[j - 1], axes[j]); --j)
        std::swap(axes[j - 1], axes[j]);
    }
  // makes one axis of two where the lines go on at the same distance
  void merge_axes()
    {
    for (size_t k = axes.size(); k-- > 1;)
      {
      const axis outer = axes[k - 1], inner = axes[k];
      const ptrdiff_t length = ptrdiff_t(inner.length);
      if ((outer.in_stride == length * inner.in_stride) &&
          (outer.out_stride == length * inner.out_stride))
        {
        axes[k - 1] = {outer.length * inner.length, inner.in_stride, inner.out_stride, 0};
        axes.erase(axes.begin() + ptrdiff_t(k));
        }
      }
    }
  // moves the current position along an axis
  void move(axis &a, ptrdiff_t steps)
    {
    a.position += size_t(steps);
    current.in_offset += steps * a.in_stride;
    current.out_offset += steps * a.out_stride;
    }

  public:
  // transformed_axis: the one along the lines
  line_partition(const shape_t &shape, const stride_t &in_strides, const stride_t &out_strides,
      size_t transformed_axis)
      : remaining(1), own_groups(false), current{0, 0, 0, 0}
    {
    axes.reserve(shape.size());
    for (size_t a = 0; a < shape.size(); ++a)
      if ((a != transformed_axis) && (shape[a] > 1))
        {
        axes.push_back({shape[a], in_strides[a], out_strides[a], 0});
        remaining *= shape[a];
        }
    sort_axes();
    merge_axes();
    if (axes.empty()) axes.push_back({1, 0, 0, 0});
    }

  // distance between the lines of a group, in bytes
  ptrdiff_t in_line_stride() const { return axes.back().in_stride; }
  ptrdiff_t out_line_stride() const { return axes.back().out_stride; }
  size_t run_length() const { return axes.back().length; }
  const group &current_group() const { return current; }

  // Takes this thread's share of the lines, in units of so many lines of a run or what is left at
  // its end. False, and nothing is done, if there are fewer units than threads.
  bool share(size_t unit)
    {
    const size_t threads = threading::num_threads(), thread = threading::thread_id();
    const size_t run = run_length(), units_per_run = (run + unit - 1) / unit;
    const size_t units = remaining / run * units_per_run;
    if ((units < threads) && (unit > 1)) return false;
    const auto lines_in = [=](size_t first_units)
    { return first_units / units_per_run * run + first_units % units_per_run * unit; };
    size_t first = lines_in(units * thread / threads);
    remaining = lines_in(units * (thread + 1) / threads) - first;
    for (size_t k = axes.size(); k-- > 0;)
      {
      move(axes[k], ptrdiff_t(first % axes[k].length));
      first /= axes[k].length;
      }
    return true;
    }
  // The largest number of lines that a thread would get from share_evenly()
  size_t lines_per_thread() const
    {
    const size_t threads = threading::num_threads();
    return (remaining + threads - 1) / threads;
    }
  // Shares the lines evenly. Each thread cuts groups of its own from them.
  void share_evenly()
    {
    own_groups = true;
    share(1);
    }

  // Moves on to the next group, which has at most `limit` lines. False: there is none.
  bool next(size_t limit)
    {
    if (current.count == remaining) return false;
    remaining -= current.count;
    move(axes.back(), ptrdiff_t(current.count));
    for (size_t k = axes.size() - 1; axes[k].position == axes[k].length; --k)
      {
      move(axes[k], -ptrdiff_t(axes[k].length));
      move(axes[k - 1], 1);
      }
    const size_t position = axes.back().position, left_in_run = run_length() - position;
    if (own_groups)
      {
      current.count = std::min(remaining, std::min(limit, left_in_run));
      current.whole = run_length();  // so that all threads choose the same way
      }
    else
      {
      const size_t before = position % limit;  // lines of the group that another thread has
      current.whole = std::min(limit, left_in_run + before);
      current.count = std::min(remaining, current.whole - before);
      }
    return true;
    }
  };

// The number of lines in a group whose transform in lock step needs so many rows of complex numbers
// in scratch memory. Lines that lie side by side fill whole cache lines, and so much of a row that
// a page or a cache line is visited only once. For other lines, the result is 0 if there is not
// enough room for one vector of them.
template<typename T0>
size_t group_size(size_t scratch_rows, bool side_by_side)
  {
  const size_t lanes = lanes_per_register<T0>(), complex_bytes = 2 * sizeof(T0);
  const size_t widest = side_by_side && (scratch_rows > tuning::max_rows_of_narrow_group())
      ? POCKETFFT_RVV_GROUP_BYTES
      : tuning::narrow_bytes();
  const size_t room = side_by_side
      ? std::max(tuning::cache_line_bytes(), tuning::max_group_bytes_columns() / scratch_rows)
      : tuning::max_group_bytes_lines() / scratch_rows;
  const size_t lines = std::min(widest, room) / complex_bytes / lanes * lanes;
  if (lines > 0) return lines;
  return side_by_side || (room >= lanes * complex_bytes) ? lanes : 0;
  }

// ---- in lock step or one by one ----

// What the choice depends on, apart from the arrays
struct lock_step_conditions
  {
  size_t scratch_rows;    // rows of complex numbers that lock step needs in scratch memory
  size_t min_lines;       // groups with fewer lines are transformed one by one
  size_t min_transposed;  // the same for lines that do not lie side by side; 0: always one by one
  bool slow_lines;        // scalar code has a part in the transform of a single line
  };

// Lines that are transformed together
template<typename In, typename Out>
struct line_group
  {
  array_lines<const In> in;
  array_lines<Out> out;
  size_t count;    // lines
  size_t largest;  // lines of the largest group: scratch memory for so many is enough for all
  bool lock_step;  // whether it pays to transform them in lock step
  };

// So many neighbouring lines share a cache line in the array with the smaller elements.
template<typename In, typename Out>
constexpr size_t lines_per_cache_line()
  {
  return tuning::cache_line_bytes() / (sizeof(In) < sizeof(Out) ? sizeof(In) : sizeof(Out));
  }

// This thread's share of the lines of two arrays, group by group
template<typename In, typename Out>
class line_groups
  {
  private:
  using T0 = typename number_of<Out>::type;
  line_partition partition;
  lock_step_conditions conditions;
  const char *const in_data;
  char *const out_data;
  line_group<In, Out> group;  // the current one
  bool side_by_side;          // the lines, in both arrays
  bool few_lines = false;     // at most half a vector for each thread

  // Whether so many lines fill the vectors well enough for lock step. Lines side by side are ready
  // for it. Others must be transposed on both sides; the longer they are, the better they fill the
  // vectors by themselves.
  bool lock_step_pays(size_t lines) const
    {
    if (few_lines) return false;
    const size_t lanes = lanes_per_register<T0>();
    if (side_by_side) return tuning::fill_half(lines, lanes);
    if ((conditions.min_transposed == 0) || (lines < conditions.min_transposed)) return false;
    const size_t longest = tuning::registers_of_a_long_line() * lanes;
    return conditions.slow_lines || (std::max(group.in.length, group.out.length) <= longest) ||
        tuning::fill_three_quarters(lines, (lines + lanes - 1) / lanes * lanes);
    }

  // The threads share whole vectors of lines, if there are enough. Otherwise all of them get lines
  // nevertheless: more than half a vector is transformed in lock step, fewer lines one by one.
  void share_lines()
    {
    const size_t lanes = lanes_per_register<T0>();
    if (partition.share(all_in_lock_step() ? lanes : 1)) return;
    if (side_by_side && tuning::fill_half(partition.lines_per_thread(), lanes))
      partition.share_evenly();
    else
      {
      few_lines = true;
      partition.share(1);
      }
    }

  public:
  line_groups(
      const cndarr<In> &in, ndarr<Out> &out, size_t axis, const lock_step_conditions &wanted)
      : partition(in.shape(), in.stride(), out.stride(), axis),
        conditions(wanted),
        in_data(in.data()),
        out_data(out.data())
    {
    group.in = {in_data, in.stride(axis), partition.in_line_stride(), in.shape(axis)};
    group.out = {out_data, out.stride(axis), partition.out_line_stride(), out.shape(axis)};
    side_by_side = group.in.side_by_side() && group.out.side_by_side();
    const size_t lanes = lanes_per_register<T0>();
    const size_t lines = group_size<T0>(conditions.scratch_rows, side_by_side);
    if (lines < lanes)
      conditions.min_transposed = 0;
    else if (conditions.min_transposed != 0)
      conditions.min_transposed = std::max(conditions.min_transposed, lanes);
    group.largest = std::max(lines, lines_per_cache_line<In, Out>());  // see one_by_one()
    if (threading::num_threads() > 1) share_lines();
    }

  // whether lock step is the way for the arrays as a whole, if all their numbers are aligned
  bool all_in_lock_step() const
    {
    return lock_step_pays(std::min(group.largest, partition.run_length()));
    }

  // the next group, or null if none is left
  const line_group<In, Out> *next()
    {
    if (!partition.next(group.largest)) return nullptr;
    const line_partition::group &lines = partition.current_group();
    group.in.first = in_data + lines.in_offset;
    group.out.first = out_data + lines.out_offset;
    group.count = lines.count;
    group.lock_step = (lines.whole >= conditions.min_lines) && lock_step_pays(lines.whole) &&
        group.in.aligned() && group.out.aligned();
    return &group;
    }
  };

// ---- all lines of two arrays ----

// Copies of lines that are not consecutive, for one_by_one()
template<typename T0>
struct line_buffers
  {
  line_buffer<T0> in, out;
  };

// Transforms the lines of a group with line(from, to, scratch), where both are consecutive. Lines
// that are not go through buffers, so many at a time that neighbours share the cache lines they
// come from or go to.
template<typename In, typename Out, typename T0, typename Line>
void one_by_one(
    const line_group<In, Out> &group, line_buffers<T0> &buffers, T0 *scratch, const Line &line)
  {
  const array_lines<const In> &in = group.in;
  const array_lines<Out> &out = group.out;
  const bool copy_in = !in.consecutive(), copy_out = !out.consecutive();
  const bool neighbours = in.side_by_side() || out.side_by_side();
  const size_t at_once = neighbours ? lines_per_cache_line<In, Out>() : 1;
  if (copy_in) buffers.in.reserve(at_once, in.length * in.numbers);
  if (copy_out) buffers.out.reserve(at_once, out.length * out.numbers);
  for (size_t begin = 0, count; begin < group.count; begin += count)
    {
    count = std::min(at_once, group.count - begin);
    if (copy_in) in.gather(buffers.in, begin, count);
    for (size_t k = 0; k < count; ++k)
      line(copy_in ? buffers.in.line(k) : in.line_address(begin + k),
          copy_out ? buffers.out.line(k) : out.line_address(begin + k), scratch);
    if (copy_out) out.scatter(buffers.out, begin, count);
    }
  }

// Transforms this thread's share of the lines of two arrays.
//   rows(group)               does a group in lock step; false, and nothing is done, if the length
//                             is not suited for that
//   line(from, to, scratch)   does one line, between consecutive elements, with scratch_size
//   numbers
//                             of scratch memory
template<typename In, typename Out, typename T0, typename Rows, typename Line>
void transform_lines(line_groups<In, Out> &groups, scratch_memory<T0> &memory, size_t scratch_size,
    const Rows &rows, const Line &line)
  {
  line_buffers<T0> buffers;
  while (const line_group<In, Out> *group = groups.next())
    if (!group->lock_step || !rows(*group))
      one_by_one(*group, buffers, memory.get(scratch_size), line);
  }
// ---- end pocketfft_rvv/arrays.h ----
// ---- begin pocketfft_rvv/nd_complex.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: complex transforms, and transforms between real and complex numbers, of
// all lines of an array along one axis. fwd: with exp(-2 pi i jk/n), otherwise with its conjugate.

// ---- complex to complex ----

// A group of lines in lock step. False, and nothing is done, if there is no plan for that.
template<typename T0>
bool c2c_rows(const complex_transform<T0> &transform, const line_group<cmplx<T0>, cmplx<T0>> &group,
    T0 fct, bool fwd, scratch_memory<T0> &memory)
  {
  const complex_plan<T0> *const plan = transform.rows_plan();
  if (plan == nullptr) return false;
  const array_lines<const cmplx<T0>> in = group.in;
  const array_lines<cmplx<T0>> out = group.out;
  const size_t n = in.length, lanes = group.count;
  T0 *const rows = memory.get(plan->rows_scratch(group.largest));
  if (in.side_by_side() && out.side_by_side())
    {
    const ptrdiff_t number_bytes = sizeof(T0);
    plan->transform_rows(in.row_address(0), in.stride / number_bytes, out.row_address(0),
        out.stride / number_bytes, lanes, fct, fwd, rows);
    return true;
    }
  // Other lines have to be transposed on both sides.
  for (size_t k = 0; k < n; ++k)
    gather_row(
        rows + 2 * k * lanes, in.row_address(k), in.row_address(k) + 1, in.line_stride, lanes);
  plan->transform_rows_in_place(rows, lanes, fwd, rows + 2 * n * lanes);
  typename complex_plan<T0>::row_index index(*plan, 0);
  for (size_t k = 0; k < n; ++k, index.up())
    write_complex_row(complex_row<T0>{out.row_address(k), out.line_stride},
        rows + 2 * index.row() * lanes, lanes, fct, fct);
  return true;
  }

template<typename T0>
void c2c_lines(const cndarr<cmplx<T0>> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_c<T0> &plan, T0 fct, bool fwd)
  {
  const complex_transform<T0> &transform = plan.rvv_plan();
  const complex_line_plan<T0> &line_plan = transform.line_plan();
  const size_t n = in.shape(axis), vector_lanes = lanes_per_register<T0>();
  // Short lines are transposed if there are two vectors of them.
  const size_t longest = tuning::registers_of_a_long_line() * vector_lanes;
  const size_t min_transposed = n < longest ? 2 * vector_lanes : 0;
  line_groups<cmplx<T0>, cmplx<T0>> groups(
      in, out, axis, {/*scratch_rows=*/n, /*min_lines=*/1, min_transposed, /*slow_lines=*/false});
  scratch_memory<T0> memory;
  const auto rows = [&](const line_group<cmplx<T0>, cmplx<T0>> &group)
  { return c2c_rows(transform, group, fct, fwd, memory); };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  { line_plan.transform({from, nullptr, nullptr}, to, fct, fwd, scratch); };
  transform_lines(groups, memory, line_plan.scratch_size(), rows, line);
  }

// ---- between real and complex numbers ----

// What to do with a group of lines and a plan for rows: r2c_rows{...}(plan). A function object with
// a template, because a lambda cannot be one in C++11. conj: the spectrum is conjugated.
template<typename T0>
struct r2c_rows
  {
  const line_group<T0, cmplx<T0>> &group;
  T0 fct;
  bool conj;
  scratch_memory<T0> &memory;

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> &in = group.in;
    const array_lines<cmplx<T0>> &out = group.out;
    const complex_rows<T0> spectrum{out.row_address(0), out.stride, out.line_stride};
    plan.forward_rows(in.row_address(0), in.stride, in.line_stride, spectrum, group.count, fct,
        conj, memory.get(plan.rows_scratch(group.largest)));
    }
  };
template<typename T0>
struct c2r_rows
  {
  const line_group<cmplx<T0>, T0> &group;
  T0 fct;
  bool conj;
  scratch_memory<T0> &memory;

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const cmplx<T0>> &in = group.in;
    const array_lines<T0> &out = group.out;
    const complex_rows<const T0> spectrum{in.row_address(0), in.stride, in.line_stride};
    plan.backward_rows(spectrum, out.row_address(0), out.stride, out.line_stride, group.count, fct,
        conj, memory.get(plan.rows_scratch(group.largest)));
    }
  };

// n: the length of the real lines
template<typename T0>
lock_step_conditions conditions_for_real_lines(const real_transform<T0> &transform, size_t n)
  {
  const size_t min_lines = (n & 1) != 0 ? tuning::min_lines_for_small_gain() : 1;
  const size_t min_transposed = transform.min_lines(tuning::max_real_length<T0>());
  return {/*scratch_rows=*/n / 2 + 1, min_lines, min_transposed, /*slow_lines=*/false};
  }

template<typename T0>
void r2c_lines(const cndarr<T0> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  const real_transform<T0> &transform = plan.rvv_plan();
  const size_t n = in.shape(axis);
  line_groups<T0, cmplx<T0>> groups(in, out, axis, conditions_for_real_lines(transform, n));
  scratch_memory<T0> memory;
  const auto rows = [&](const line_group<T0, cmplx<T0>> &group)
  { return transform.with_rows_plan(r2c_rows<T0>{group, fct, !fwd, memory}); };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  {
    T0 first, middle = T0(0);  // X[0] and, for even n, X[n/2] are real
    transform.forward(from, to, first, middle, fct, !fwd, scratch);
    to[0] = first;
    to[1] = T0(0);
    if ((n & 1) == 0)
      {
      to[n] = middle;
      to[n + 1] = T0(0);
      }
  };
  transform_lines(groups, memory, transform.scratch_size(), rows, line);
  }

template<typename T0>
void c2r_lines(const cndarr<cmplx<T0>> &in, ndarr<T0> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  const real_transform<T0> &transform = plan.rvv_plan();
  const size_t n = out.shape(axis);
  line_groups<cmplx<T0>, T0> groups(in, out, axis, conditions_for_real_lines(transform, n));
  scratch_memory<T0> memory;
  const auto rows = [&](const line_group<cmplx<T0>, T0> &group)
  { return transform.with_rows_plan(c2r_rows<T0>{group, fct, fwd, memory}); };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  {
    const T0 middle = (n & 1) == 0 ? from[n] : T0(0);
    transform.backward(from, from[0], middle, to, fct, fwd, scratch);
  };
  transform_lines(groups, memory, transform.scratch_size(), rows, line);
  }
// ---- end pocketfft_rvv/nd_complex.h ----
// ---- begin pocketfft_rvv/nd_real.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: transforms between real arrays, of all lines along one axis: what they
// have in common, Hartley transforms, and spectra in FFTPACK's order. nd_cosine.h has the others.
//
// Each of them is a real or complex transform between two rearrangements of the elements. After it,
// an element of the spectrum becomes two real numbers, which are sums of its real and its imaginary
// part with two factors each. In lock step, the last step of the transform writes these two rows
// instead of a row of the spectrum: a real_row_pair says where they are and has the factors.

// ---- in lock step ----

// to[l * to_stride] = factor * from[l * from_stride] for 0 <= l < count, strides in bytes
template<typename T0>
POCKETFFT_RVV_INLINE void copy_lanes(
    T0 *to, ptrdiff_t to_stride, const T0 *from, ptrdiff_t from_stride, size_t count, T0 factor)
  {
  using R = vector_ops<T0, 1>;
  for (size_t l = 0, vl; l < count; l += vl)
    {
    vl = R::setvl(count - l);
    typename R::vec v = load_lanes<R>(from, l, from_stride, vl);
    if (factor != T0(1)) v = R::mul(v, factor, vl);
    store_lanes<R>(to, l, to_stride, v, vl);
    }
  }
// the same as a function for code without vector instructions
template<typename T0>
POCKETFFT_RVV_TARGET void copy_strided(
    T0 *to, ptrdiff_t to_stride, const T0 *from, ptrdiff_t from_stride, size_t count, T0 factor)
  {
  copy_lanes(to, to_stride, from, from_stride, count, factor);
  }
// row k of `to` = factor * row k of `from`, for all of them
template<typename T0, typename Element>
POCKETFFT_RVV_TARGET void copy_rows(
    const array_lines<T0> &to, const array_lines<Element> &from, size_t lanes, T0 factor)
  {
  char *to_row = to.first;
  const char *from_row = from.first;
  const ptrdiff_t to_stride = to.stride, from_stride = from.stride;
  const ptrdiff_t to_lane = to.line_stride, from_lane = from.line_stride;
  for (size_t rows = to.length; rows > 0; --rows)
    {
    copy_lanes(reinterpret_cast<T0 *>(to_row), to_lane, reinterpret_cast<const T0 *>(from_row),
        from_lane, lanes, factor);
    to_row += to_stride;
    from_row += from_stride;
    }
  }

// What the function objects ..._rows need to transform a group of lines. They are called with a
// plan for rows, and are no lambdas because a lambda cannot be a template in C++11.
template<typename T0>
struct real_group
  {
  const line_group<T0, T0> &lines;
  scratch_memory<T0> &memory;      // for the plan
  scratch_memory<T0> &rearranged;  // see get_rows()

  // Scratch memory for n rows of real numbers. It is lost with the next call.
  array_lines<T0> get_rows(size_t n) const
    {
    char *const first = reinterpret_cast<char *>(rearranged.get(n * lines.largest));
    const ptrdiff_t number_bytes = sizeof(T0);
    return {first, ptrdiff_t(lines.count) * number_bytes, number_bytes, n};
    }

  // The real transform and the way back. spectrum(k) is a real_row_pair for row k of the spectrum.
  template<typename Plan, typename Element, typename Spectrum>
  void forward(const Plan &plan, const array_lines<Element> &from, const Spectrum &spectrum, T0 fct,
      bool conj = false) const
    {
    plan.forward_rows(from.row_address(0), from.stride, from.line_stride, spectrum, lines.count,
        fct, conj, memory.get(plan.rows_scratch(lines.largest)));
    }
  template<typename Plan, typename Spectrum>
  void backward(const Plan &plan, const Spectrum &spectrum, const array_lines<T0> &to, T0 fct,
      bool conj = false) const
    {
    plan.backward_rows(spectrum, to.row_address(0), to.stride, to.line_stride, lines.count, fct,
        conj, memory.get(plan.rows_scratch(lines.largest)));
    }
  };

// whether all numbers of an array are at multiples of their size
template<typename T0>
bool all_aligned(const cndarr<T0> &array)
  {
  bool aligned = is_aligned(sizeof(T0), array.data(), {});
  for (ptrdiff_t stride : array.stride())
    aligned = aligned && (stride % ptrdiff_t(sizeof(T0)) == 0);
  return aligned;
  }

// For transforms that have vector code of their own for lock step only: does all lines of two
// arrays with rows(group), which gets a real_group. False, and nothing is done, if there is only
// one line, if lock step does not pay, or if rows() returns false because the length is not suited
// for it. scratch_rows: see lock_step_conditions. All threads get the same answer: there are not
// more of them than lines (util::thread_count), so that each calls rows().
template<typename T0, typename Rows>
bool transform_in_lock_step(
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, size_t scratch_rows, const Rows &rows)
  {
  const size_t n = in.shape(axis);
  if ((in.size() == n) || !all_aligned(in) || !all_aligned(out)) return false;
  const size_t min_transposed = n <= tuning::max_dct_length<T0>() ? tuning::min_lines() : 0;
  line_groups<T0, T0> groups(
      in, out, axis, {scratch_rows, /*min_lines=*/1, min_transposed, /*slow_lines=*/true});
  if (!groups.all_in_lock_step()) return false;
  scratch_memory<T0> memory, rearranged;
  while (const line_group<T0, T0> *lines = groups.next())
    if (!rows(real_group<T0>{*lines, memory, rearranged})) return false;
  return true;
  }

// ---- spectra as real numbers ----

// How the spectrum X of n real numbers is stored as n real numbers
struct real_order
  {
  enum kind
    {
    hartley,  // re X[k] + im X[k] at k and re X[k] - im X[k] at n-k, for 0 <= k <= n/2
    fht,      // the same with k and n-k exchanged
    fftpack   // X[0], re X[1], im X[1], re X[2], ...
    };
  kind order;
  bool backward;  // from the spectrum to the numbers
  bool conj;      // the spectrum is conjugated
  };

template<typename T0>
struct real_order_rows
  {
  const real_group<T0> &group;
  T0 fct;
  real_order format;

  // row k of the spectrum, which is stored in these lines
  template<typename Element>
  real_row_pair<Element> spectrum_row(const array_lines<Element> &lines, size_t k) const
    {
    const size_t n = lines.length;
    const ptrdiff_t stride = lines.line_stride;
    const T0 one = T0(1), zero = T0(0);
    const bool packed = format.order == real_order::fftpack;
    if ((k == 0) || (2 * k == n))  // a real number
      {
      Element *const row = lines.row_address(packed && (k > 0) ? n - 1 : k);
      return {row, row, stride, one, zero, zero, zero};
      }
    if (packed)
      return {
          lines.row_address(2 * k - 1), lines.row_address(2 * k), stride, one, zero, -one, zero};
    const size_t sum = format.order == real_order::hartley ? k : n - k;
    return {lines.row_address(sum), lines.row_address(n - sum), stride, one, one, one, one};
    }

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> &in = group.lines.in;
    const array_lines<T0> &out = group.lines.out;
    const auto stored_in = [&](size_t k) { return spectrum_row(in, k); };
    const auto stored_out = [&](size_t k) { return spectrum_row(out, k); };
    if (format.backward)
      group.backward(plan, stored_in, out, fct, format.conj);
    else
      group.forward(plan, in, stored_out, fct, format.conj);
    }
  };
// ---- end pocketfft_rvv/nd_real.h ----
// ---- begin pocketfft_rvv/nd_cosine.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: cosine and sine transforms of all lines of an array along one axis.
// x[0], ..., x[n-1] is a line. As everywhere in pocketfft, the results are twice the sums that are
// written here.

// ---- types 2 and 3 ----

// (p, q) = (a*c + b*s, a*s - b*c). This is its own inverse, because c*c + s*s = 1.
template<typename R>
POCKETFFT_RVV_INLINE void reflect(typename R::vec a, typename R::vec b, typename R::vec c,
    typename R::vec s, typename R::vec &p, typename R::vec &q, size_t vl)
  {
  p = R::fma(R::mul(a, c, vl), b, s, vl);
  q = R::fms(R::mul(a, s, vl), b, c, vl);
  }

// C[k] and C[n-k] of one line for 0 < k < n/2, from V[k] at spectrum + 2*k; see dct23
template<typename T0>
POCKETFFT_RVV_TARGET void dct_from_spectrum(
    const T0 *spectrum, T0 *line, const T0 *cosines, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = (n - 1) / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    const auto v = R::load_interleaved(spectrum + 2 * k, vl);
    const auto c = R::load(cosines + k - 1, vl);
    const auto s = R::load_strided(cosines + n - k - 1, back, vl);
    typename R::vec a, b;
    reflect<R>(R::get0(v), R::get1(v), c, s, a, b, vl);
    if (cosine)
      {
      R::store(line + k, a, vl);
      R::store_strided(line + n - k, back, b, vl);
      }
    else
      {
      R::store_strided(line + n - 1 - k, back, a, vl);
      R::store(line + k - 1, b, vl);
      }
    }
  }
template<typename T0>
POCKETFFT_RVV_TARGET void spectrum_from_dct(
    const T0 *line, T0 *spectrum, const T0 *cosines, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t back = -ptrdiff_t(sizeof(T0));
  for (size_t k = 1, vl, last = (n - 1) / 2; k <= last; k += vl)
    {
    vl = R::setvl(last + 1 - k);
    const auto a = cosine ? R::load(line + k, vl) : R::load_strided(line + n - 1 - k, back, vl);
    const auto b = cosine ? R::load_strided(line + n - k, back, vl) : R::load(line + k - 1, vl);
    const auto c = R::load(cosines + k - 1, vl);
    const auto s = R::load_strided(cosines + n - k - 1, back, vl);
    typename R::vec re, im;
    reflect<R>(a, b, c, s, re, im, vl);
    R::store_interleaved(spectrum + 2 * k, re, im, vl);
    }
  }

// Let V be the spectrum of the line in the order x[0] x[2] x[4] ... x[5] x[3] x[1]. Then the sums
// of type 2, C[k] = sum_j x[j] cos(pi k (2j+1)/2n), follow from
//   C[k] - i C[n-k] = exp(-pi i k/2n) V[k].
// For even n, V[n/2] is real, and C[n/2] = cos(pi/4) V[n/2].
// The sine transform is the cosine transform of x[0], -x[1], x[2], -x[3], ... in reverse order.
// Type 3 goes the way back.
template<typename T0>
struct dct23
  {
  const real_transform<T0> &transform;
  size_t n;
  const T0 *cosines;  // cos(pi (i+1)/2n) for 0 <= i < n
  T0 fct;
  T0 factor0;   // C[0] has this factor, too
  bool cosine;  // or sine

  size_t evens() const { return (n + 1) / 2; }  // number of elements at even places of the line
  size_t odds() const { return n / 2; }
  T0 sign_of_odds() const { return cosine ? T0(1) : T0(-1); }
  // the place of C[k]
  size_t place(size_t k) const { return cosine ? k : n - 1 - k; }
  // where C[k] and C[n-k] are, and how to make them from V[k] or V[k] from them
  template<typename Element>
  real_row_pair<Element> spectrum_row(const array_lines<Element> &lines, size_t k) const
    {
    const ptrdiff_t stride = lines.line_stride;
    Element *const a = lines.row_address(place(k));
    if (k == 0) return {a, a, stride, factor0, T0(0), T0(0), T0(0)};
    const T0 c = cosines[k - 1], s = cosines[n - k - 1];
    return {a, lines.row_address(place(n - k)), stride, c, s, c, s};
    }

  // One line of type 2 and one of type 3, both between consecutive numbers. work: 2n+2 numbers,
  // scratch: as many as the real transform needs
  void type2(const T0 *from, T0 *to, T0 *work, T0 *scratch) const
    {
    const ptrdiff_t number_bytes = sizeof(T0);
    T0 *const reordered = work, *const spectrum = work + n;
    copy_strided(reordered, number_bytes, from, 2 * number_bytes, evens(), T0(1));
    copy_strided(reordered + evens(), number_bytes, from + 2 * odds() - 1, -2 * number_bytes,
        odds(), sign_of_odds());
    T0 first, middle = T0(0);
    transform.forward(reordered, spectrum, first, middle, 2 * fct, false, scratch);
    dct_from_spectrum(spectrum, to, cosines, n, cosine);
    to[place(0)] = first * factor0;
    if ((n & 1) == 0) to[place(n / 2)] = middle * cosines[n / 2 - 1];
    }
  void type3(const T0 *from, T0 *to, T0 *work, T0 *scratch) const
    {
    const ptrdiff_t number_bytes = sizeof(T0);
    T0 *const reordered = work, *const spectrum = work + n;
    spectrum_from_dct(from, spectrum, cosines, n, cosine);
    const T0 first = from[place(0)] * factor0;
    const T0 middle = (n & 1) == 0 ? from[place(n / 2)] * constants<T0>::sqrt2() : T0(0);
    transform.backward(spectrum, first, middle, reordered, fct, false, scratch);
    copy_strided(to, 2 * number_bytes, reordered, number_bytes, evens(), T0(1));
    copy_strided(to + 2 * odds() - 1, -2 * number_bytes, reordered + evens(), number_bytes, odds(),
        sign_of_odds());
    }
  };

template<typename T0>
struct dct2_rows
  {
  const dct23<T0> &dct;
  const real_group<T0> &group;

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> in = group.lines.in;
    const array_lines<T0> out = group.lines.out, reordered = group.get_rows(dct.n);
    const size_t evens = dct.evens(), odds = dct.odds(), lanes = group.lines.count;
    copy_rows(reordered.rows(0, 1, evens), in.rows(0, 2, evens), lanes, T0(1));
    copy_rows(
        reordered.rows(evens, 1, odds), in.rows(2 * odds - 1, -2, odds), lanes, dct.sign_of_odds());
    const auto spectrum = [&](size_t k) { return dct.spectrum_row(out, k); };
    group.forward(plan, reordered, spectrum, 2 * dct.fct);
    }
  };
template<typename T0>
struct dct3_rows
  {
  const dct23<T0> &dct;
  const real_group<T0> &group;

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> in = group.lines.in;
    const array_lines<T0> out = group.lines.out, reordered = group.get_rows(dct.n);
    const size_t evens = dct.evens(), odds = dct.odds(), lanes = group.lines.count;
    const auto spectrum = [&](size_t k) { return dct.spectrum_row(in, k); };
    group.backward(plan, spectrum, reordered, dct.fct);
    copy_rows(out.rows(0, 2, evens), reordered.rows(0, 1, evens), lanes, T0(1));
    copy_rows(out.rows(2 * odds - 1, -2, odds), reordered.rows(evens, 1, odds), lanes,
        dct.sign_of_odds());
    }
  };

// exec: an ExecDcst; it says which type, cosine or sine, and whether C[0] has another factor
template<typename Exec, typename T0>
void dct23_lines(const Exec &exec, const cndarr<T0> &in, ndarr<T0> &out, size_t axis,
    const T_dcst23<T0> &plan, T0 fct)
  {
  const real_transform<T0> &transform = plan.rvv_fftplan().rvv_plan();
  const size_t n = in.shape(axis);
  const bool type2 = exec.type == 2;
  const T0 sqrt2 = constants<T0>::sqrt2(), ortho_factor = type2 ? sqrt2 / 2 : sqrt2;
  const dct23<T0> dct{
      transform, n, plan.rvv_twiddle(), fct, exec.ortho ? ortho_factor : T0(1), exec.cosine};
  const size_t min_transposed = transform.min_lines(tuning::max_dct_length<T0>());
  line_groups<T0, T0> groups(in, out, axis,
      {/*scratch_rows=*/n, tuning::min_lines_for_small_gain(), min_transposed,
          /*slow_lines=*/false});
  scratch_memory<T0> memory, rearranged;
  const auto rows = [&](const line_group<T0, T0> &lines)
  {
    const real_group<T0> group{lines, memory, rearranged};
    return type2 ? transform.with_rows_plan(dct2_rows<T0>{dct, group})
                 : transform.with_rows_plan(dct3_rows<T0>{dct, group});
  };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  {
    T0 *const work = rearranged.get(2 * n + 2);
    if (type2)
      dct.type2(from, to, work, scratch);
    else
      dct.type3(from, to, work, scratch);
  };
  transform_lines(groups, memory, transform.scratch_size(), rows, line);
  }

// ---- type 4 of even length ----

// With w[k] = exp(-pi i (8k+1)/8n), the sums D[k] = sum_j x[j] cos(pi (2k+1)(2j+1)/4n) follow from
//   D[2k] - i D[n-1-2k] = w[k] Z[k],   Z the transform of   w[k] (x[2k] + i x[n-1-2k])
// for 0 <= k < n/2. The sine transform is the cosine transform of the line in reverse order, with
// the other sign for D[1], D[3], ...

// one line: the numbers that Z is the transform of, times fct
template<typename T0>
POCKETFFT_RVV_TARGET void dct4_to_complex(
    const T0 *line, size_t n, bool cosine, const cmplx<T0> *w, T0 fct, T0 *re, T0 *im)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t step = cosine ? 2 : -2, stride = step * ptrdiff_t(sizeof(T0));
  const T0 *a = cosine ? line : line + n - 1, *b = cosine ? line + n - 1 : line;
  for (size_t k = 0, vl; k < n / 2; k += vl)
    {
    vl = R::setvl(n / 2 - k);
    const auto root = R::load_interleaved(&w[k].r, vl);
    const auto x = R::load_strided(a, stride, vl), y = R::load_strided(b, -stride, vl);
    typename R::vec p, q;
    multiply<R>(x, y, R::get0(root), R::get1(root), p, q, vl);
    R::store(re + k, R::mul(p, fct, vl), vl);
    R::store(im + k, R::mul(q, fct, vl), vl);
    a += ptrdiff_t(vl) * step;
    b -= ptrdiff_t(vl) * step;
    }
  }
// twice the sums from Z
template<typename T0>
POCKETFFT_RVV_TARGET void dct4_from_complex(
    const T0 *re, const T0 *im, const cmplx<T0> *w, T0 *line, size_t n, bool cosine)
  {
  using R = vector_ops<T0, 1>;
  const ptrdiff_t stride = 2 * sizeof(T0);
  const T0 odd = cosine ? T0(-2) : T0(2);
  for (size_t k = 0, vl; k < n / 2; k += vl)
    {
    vl = R::setvl(n / 2 - k);
    const auto root = R::load_interleaved(&w[k].r, vl);
    typename R::vec p, q;
    multiply<R>(R::load(re + k, vl), R::load(im + k, vl), R::get0(root), R::get1(root), p, q, vl);
    R::store_strided(line + 2 * k, stride, R::mul(p, T0(2), vl), vl);
    R::store_strided(line + n - 1 - 2 * k, -stride, R::mul(q, odd, vl), vl);
    }
  }

// A group of lines in lock step. False, and nothing is done, if there is no plan for that.
template<typename T0>
bool dct4_rows(const complex_transform<T0> &transform, const line_group<T0, T0> &group,
    const cmplx<T0> *w, T0 fct, bool cosine, scratch_memory<T0> &memory)
  {
  const complex_plan<T0> *const plan = transform.rows_plan();
  if (plan == nullptr) return false;
  const array_lines<const T0> in = group.in;
  const array_lines<T0> out = group.out;
  const size_t n = in.length, lanes = group.count;
  T0 *const rows = memory.get(plan->rows_scratch(group.largest));
  for (size_t k = 0; k < n / 2; ++k)
    {
    const size_t a = 2 * k, b = n - 1 - 2 * k;
    const real_row_pair<const T0> pair{in.row_address(cosine ? a : b),
        in.row_address(cosine ? b : a), in.line_stride, w[k].r, -w[k].i, -w[k].r, w[k].i};
    read_complex_row(pair, rows + 2 * k * lanes, lanes, fct, fct);
    }
  plan->transform_rows_in_place(rows, lanes, true, rows + n * lanes);
  typename complex_plan<T0>::row_index index(*plan, 0);
  const T0 odd = cosine ? T0(2) : T0(-2);
  for (size_t k = 0; k < n / 2; ++k, index.up())
    {
    const real_row_pair<T0> pair{out.row_address(2 * k), out.row_address(n - 1 - 2 * k),
        out.line_stride, 2 * w[k].r, -2 * w[k].i, odd * w[k].r, -odd * w[k].i};
    write_complex_row(pair, rows + 2 * index.row() * lanes, lanes, T0(1), T0(1));
    }
  return true;
  }

template<typename T0>
void dct4_lines(
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dcst4<T0> &plan, T0 fct, bool cosine)
  {
  const complex_transform<T0> &transform = plan.rvv_fft()->rvv_plan();
  const complex_line_plan<T0> &line_plan = transform.line_plan();
  const cmplx<T0> *const w = plan.rvv_twiddle();
  const size_t n = in.shape(axis), im_distance = line_plan.im_distance();
  const size_t min_transposed = min_lines_for_lock_step<T0>(n, tuning::max_dct4_length<T0>());
  line_groups<T0, T0> groups(
      in, out, axis, {/*scratch_rows=*/n, /*min_lines=*/1, min_transposed, /*slow_lines=*/false});
  scratch_memory<T0> memory;
  const auto rows = [&](const line_group<T0, T0> &group)
  { return dct4_rows(transform, group, w, fct, cosine, memory); };
  const auto line = [&](const T0 *from, T0 *to, T0 *scratch)
  {
    T0 *const re = scratch, *const im = scratch + im_distance;
    dct4_to_complex(from, n, cosine, w, fct, re, im);
    const T0 *const spectrum = line_plan.transform_to_scratch({nullptr, re, im}, true, scratch);
    dct4_from_complex(spectrum, spectrum + im_distance, w, to, n, cosine);
  };
  transform_lines(groups, memory, line_plan.scratch_size(), rows, line);
  }

// ---- type 1 and type 4 of odd length: in lock step only ----

// Type 1: the real transform of one period of the line, which goes on as the cosines or sines do:
//   x[0] x[1] ... x[n-1] ... x[2] x[1]                 2(n-1) numbers for the cosine transform,
//   0 x[0] x[1] ... x[n-1] 0 -x[n-1] ... -x[1] -x[0]   2(n+1) numbers for the sine transform.
// The second spectrum is imaginary; its elements 1 to n, with the other sign, are the result.
// ortho: the first and the last element have other factors, in the cosine transform only.
template<typename T0>
struct dct1_rows
  {
  const real_group<T0> &group;
  T0 fct;
  bool cosine, ortho;

  array_lines<T0> cosine_period() const
    {
    const array_lines<const T0> &in = group.lines.in;
    const size_t last = in.length - 1, lanes = group.lines.count;
    const array_lines<T0> period = group.get_rows(2 * last);
    copy_rows(period.rows(0, 1, last + 1), in, lanes, T0(1));
    copy_rows(period.rows(last + 1, 1, last - 1), in.rows(last - 1, -1, last - 1), lanes, T0(1));
    if (ortho)
      copy_rows(period.rows(0, ptrdiff_t(last), 2), in.rows(0, ptrdiff_t(last), 2), lanes,
          constants<T0>::sqrt2());
    return period;
    }
  array_lines<T0> sine_period() const
    {
    const array_lines<const T0> &in = group.lines.in;
    const size_t n = in.length, lanes = group.lines.count;
    const array_lines<T0> period = group.get_rows(2 * (n + 1));
    std::fill_n(period.row_address(0), lanes, T0(0));
    copy_rows(period.rows(1, 1, n), in, lanes, T0(1));
    std::fill_n(period.row_address(n + 1), lanes, T0(0));
    copy_rows(period.rows(n + 2, 1, n), in.rows(n - 1, -1, n), lanes, T0(-1));
    return period;
    }

  // Element k of the spectrum gives one row of the result.
  real_row_pair<T0> spectrum_row(const array_lines<T0> &period, size_t k) const
    {
    const array_lines<T0> &out = group.lines.out;
    const size_t n = out.length;
    if (cosine)
      {
      const bool at_an_end = (k == 0) || (k == n - 1);
      const T0 factor = ortho && at_an_end ? constants<T0>::sqrt2() / 2 : T0(1);
      T0 *const row = out.row_address(k);
      return {row, row, out.line_stride, factor, T0(0), T0(0), T0(0)};
      }
    if ((k == 0) || (k == n + 1))  // not wanted: to a row that has been read already
      {
      T0 *const row = period.row_address(0);
      return {row, row, period.line_stride, T0(0), T0(0), T0(0), T0(0)};
      }
    T0 *const row = out.row_address(k - 1);
    return {row, row, out.line_stride, T0(0), T0(-1), T0(0), T0(0)};
    }

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<T0> period = cosine ? cosine_period() : sine_period();
    const auto spectrum = [&](size_t k) { return spectrum_row(period, k); };
    group.forward(plan, period, spectrum, fct);
    }
  };

// Type 4 of odd length: FFTW's algorithm, see T_dcst4::exec. With h = n/2, let R be the spectrum of
// x[h], x[h+4], x[h+8], ..., where the line goes on beyond its end as the cosines do:
// x[n+j] = -x[n-1-j], x[2n+j] = -x[j]. Then two of the sums follow from each R[k]:
//   D[a] = re(exp(-pi i (2a+1)/4) R[k])   and   D[b] = re(exp(pi i (2b+1)/4) R[k]).
// The sine transform is the cosine transform of the line in reverse order, with the other sign for
// D[1], D[3], ...
template<typename T0>
struct dct4_odd_rows
  {
  const real_group<T0> &group;
  T0 fct;
  bool cosine;

  // twice the sums that follow from R[k]
  real_row_pair<T0> spectrum_row(const array_lines<T0> &out, size_t k) const
    {
    const size_t n = out.length, h = n / 2, i = (k - 1) / 2;
    const size_t a = k == 0 ? h : (k & 1) != 0 ? i : h + 1 + i;
    const size_t b = k == 0 ? h : (k & 1) != 0 ? n - 1 - i : h - 1 - i;
    // 2 sin(pi (2j+1)/4); for j+1 it is 2 cos(pi (2j+1)/4), and for j+2 it has the other sign
    const T0 r = constants<T0>::sqrt2(), twice_sin[4] = {r, r, -r, -r};
    const size_t turn = !cosine && ((a & 1) != 0) ? 2 : 0;  // a and b are both even or both odd
    const auto factor = [&](size_t j) { return twice_sin[(j + turn) & 3]; };
    T0 *const row_a = out.row_address(a), *const row_b = out.row_address(b);
    if (k == 0) return {row_a, row_b, out.line_stride, factor(a + 1), T0(0), T0(0), T0(0)};
    return {row_a, row_b, out.line_stride, factor(a + 1), factor(a), factor(b), factor(b + 1)};
    }

  template<typename Plan>
  void operator()(const Plan &plan) const
    {
    const array_lines<const T0> in = group.lines.in;
    const size_t n = in.length, lanes = group.lines.count;
    const array_lines<T0> out = group.lines.out, reordered = group.get_rows(n);
    // The continued line repeats itself after 4n elements. Each quarter is the line or its mirror
    // image, with one of the two signs.
    for (size_t j = 0, m = n / 2, count; j < n; j += count, m += 4 * count)
      {
      const size_t quarter = m / n, k = m % n;
      count = std::min(n - j, (n - 1 - k) / 4 + 1);
      const T0 sign = (quarter == 1) || (quarter == 2) ? T0(-1) : T0(1);
      const bool reverse = ((quarter & 1) != 0) == cosine;
      copy_rows(reordered.rows(j, 1, count),
          in.rows(reverse ? n - 1 - k : k, reverse ? -4 : 4, count), lanes, sign);
      }
    const auto spectrum = [&](size_t k) { return spectrum_row(out, k); };
    group.forward(plan, reordered, spectrum, fct);
    }
  };
// ---- end pocketfft_rvv/nd_cosine.h ----
// ---- begin pocketfft_rvv/entry.h ----
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: what pocketfft_hdronly.h calls to transform the lines of an array along
// one axis: transform_axis in general_nd, r2c_axis in general_r2c, c2r_axis in general_c2r.
//
// Every thread calls these functions. They do its share of the lines and return true, or they do
// nothing and return false; then the code that follows in pocketfft_hdronly.h has to do it. That is
// so on a CPU without V, for types without vector instructions, for functors of the program, and
// for some transforms between real arrays, see transform_in_lock_step().

// bool, for functions that exist only for these types and if a condition holds
template<typename T0, bool condition = true>
using bool_if = typename std::enable_if<is_vectorized<T0>() && condition, bool>::type;

// ---- general_nd ----

// A functor of the program, or a type without vector instructions. The overloads below are for the
// functors of pocketfft_hdronly.h and the plans that these use.
template<typename Exec, typename T, typename Plan, typename T0>
bool transform_axis(const Exec &, const cndarr<T> &, ndarr<T> &, size_t, const Plan &, T0)
  {
  return false;
  }

template<typename Exec, typename T0>
bool_if<T0, std::is_same<Exec, ExecC2C>::value> transform_axis(const Exec &exec,
    const cndarr<cmplx<T0>> &in, ndarr<cmplx<T0>> &out, size_t axis, const pocketfft_c<T0> &plan,
    T0 fct)
  {
  if (!plan.rvv_plan().available()) return false;
  c2c_lines(in, out, axis, plan, fct, exec.forward);
  return true;
  }

template<typename Exec, typename T0>
bool_if<T0, std::is_same<Exec, ExecDcst>::value> transform_axis(const Exec &exec,
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dct1<T0> &plan, T0 fct)
  {
  const real_transform<T0> &transform = plan.rvv_fftplan().rvv_plan();
  const auto rows = [&](const real_group<T0> &group)
  { return transform.with_rows_plan(dct1_rows<T0>{group, fct, /*cosine=*/true, exec.ortho}); };
  return transform.available() && transform_in_lock_step(in, out, axis, 2 * in.shape(axis), rows);
  }

template<typename Exec, typename T0>
bool_if<T0, std::is_same<Exec, ExecDcst>::value> transform_axis(
    const Exec &, const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dst1<T0> &plan, T0 fct)
  {
  const real_transform<T0> &transform = plan.rvv_fftplan().rvv_plan();
  const auto rows = [&](const real_group<T0> &group) {
    return transform.with_rows_plan(dct1_rows<T0>{group, fct, /*cosine=*/false, /*ortho=*/false});
  };
  return transform.available() && transform_in_lock_step(in, out, axis, 2 * in.shape(axis), rows);
  }

template<typename Exec, typename T0>
bool_if<T0, std::is_same<Exec, ExecDcst>::value> transform_axis(const Exec &exec,
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dcst23<T0> &plan, T0 fct)
  {
  if (!plan.rvv_fftplan().rvv_plan().available()) return false;
  dct23_lines(exec, in, out, axis, plan, fct);
  return true;
  }

template<typename Exec, typename T0>
bool_if<T0, std::is_same<Exec, ExecDcst>::value> transform_axis(const Exec &exec,
    const cndarr<T0> &in, ndarr<T0> &out, size_t axis, const T_dcst4<T0> &plan, T0 fct)
  {
  if (plan.rvv_fft())  // even length
    {
    if (!plan.rvv_fft()->rvv_plan().available()) return false;
    dct4_lines(in, out, axis, plan, fct, exec.cosine);
    return true;
    }
  const real_transform<T0> &transform = plan.rvv_rfft()->rvv_plan();
  const auto rows = [&](const real_group<T0> &group)
  { return transform.with_rows_plan(dct4_odd_rows<T0>{group, fct, exec.cosine}); };
  return transform.available() && transform_in_lock_step(in, out, axis, in.shape(axis), rows);
  }

// The functors whose spectra are real numbers, and in which order. ExecR2R is defined later, so
// that only a template can ask for its members.
template<typename Exec>
struct has_real_spectrum
    : std::integral_constant<bool,
          std::is_same<Exec, ExecHartley>::value || std::is_same<Exec, ExecFHT>::value ||
              std::is_same<Exec, ExecR2R>::value>
  {
  };
inline real_order order_of(const ExecHartley &)
  {
  return {real_order::hartley, /*backward=*/false, /*conj=*/false};
  }
inline real_order order_of(const ExecFHT &)
  {
  return {real_order::fht, /*backward=*/false, /*conj=*/false};
  }
template<typename Exec>
real_order order_of(const Exec &exec)
  {
  return {real_order::fftpack, /*backward=*/!exec.r2h, /*conj=*/exec.r2h != exec.forward};
  }

template<typename Exec, typename T0>
bool_if<T0, has_real_spectrum<Exec>::value> transform_axis(const Exec &exec, const cndarr<T0> &in,
    ndarr<T0> &out, size_t axis, const pocketfft_r<T0> &plan, T0 fct)
  {
  const real_transform<T0> &transform = plan.rvv_plan();
  const auto rows = [&](const real_group<T0> &group)
  { return transform.with_rows_plan(real_order_rows<T0>{group, fct, order_of(exec)}); };
  return transform.available() &&
      transform_in_lock_step(in, out, axis, in.shape(axis) / 2 + 1, rows);
  }

// ---- general_r2c and general_c2r ----

template<typename T0>
bool_if<T0> r2c_axis(const cndarr<T0> &in, ndarr<cmplx<T0>> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  if (!plan.rvv_plan().available()) return false;
  r2c_lines(in, out, axis, plan, fct, fwd);
  return true;
  }
template<typename T0>
bool_if<T0> c2r_axis(const cndarr<cmplx<T0>> &in, ndarr<T0> &out, size_t axis,
    const pocketfft_r<T0> &plan, T0 fct, bool fwd)
  {
  if (!plan.rvv_plan().available()) return false;
  c2r_lines(in, out, axis, plan, fct, fwd);
  return true;
  }

// types without vector instructions
template<typename T0>
using scalar_only = typename std::enable_if<!is_vectorized<T0>(), bool>::type;
template<typename T0>
scalar_only<T0> r2c_axis(
    const cndarr<T0> &, ndarr<cmplx<T0>> &, size_t, const pocketfft_r<T0> &, T0, bool)
  {
  return false;
  }
template<typename T0>
scalar_only<T0> c2r_axis(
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
    rvv::complex_transform<T0> rvvplan;  // where it is available, the other two stay empty
#endif

  public:
    POCKETFFT_NOINLINE explicit pocketfft_c(size_t length)
      : len(length)
#ifdef POCKETFFT_RVV
      , rvvplan(length)
#endif
      {
      if (length==0) POCKETFFT_THROW(std::runtime_error("zero-length FFT requested"));
#ifdef POCKETFFT_RVV
      if (rvvplan.available()) return;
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
      static_assert(std::is_same<T,T0>::value,
        "no transforms of vector types with the RVV engine; see POCKETFFT_NO_RVV");
      if (rvvplan.available()) { rvvplan.exec(c,fct,fwd); return; }
#endif
      packplan ? packplan->exec(c,fct,fwd) : blueplan->exec(c,fct,fwd);
      }

    size_t length() const { return len; }
#ifdef POCKETFFT_RVV
    const rvv::complex_transform<T0> &rvv_plan() const { return rvvplan; }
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
    rvv::real_transform<T0> rvvplan;  // where it is available, the other two stay empty
#endif

  public:
    POCKETFFT_NOINLINE explicit pocketfft_r(size_t length)
      : len(length)
#ifdef POCKETFFT_RVV
      , rvvplan(length)
#endif
      {
      if (length==0) POCKETFFT_THROW(std::runtime_error("zero-length FFT requested"));
#ifdef POCKETFFT_RVV
      if (rvvplan.available()) return;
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
      static_assert(std::is_same<T,T0>::value,
        "no transforms of vector types with the RVV engine; see POCKETFFT_NO_RVV");
      if (rvvplan.available()) { rvvplan.exec(c,fct,fwd); return; }
#endif
      packplan ? packplan->exec(c,fct,fwd) : blueplan->exec_r(c,fct,fwd);
      }

    size_t length() const { return len; }
#ifdef POCKETFFT_RVV
    const rvv::real_transform<T0> &rvv_plan() const { return rvvplan; }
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
#ifdef POCKETFFT_RVV
    const pocketfft_r<T0> &rvv_fftplan() const { return fftplan; }
#endif
  };

template<typename T0> class T_dst1
  {
  private:
    pocketfft_r<T0> fftplan;

  public:
    POCKETFFT_NOINLINE explicit T_dst1(size_t length)
      : fftplan(2*(length+1)) {}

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
#ifdef POCKETFFT_RVV
    const pocketfft_r<T0> &rvv_fftplan() const { return fftplan; }
#endif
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
#ifdef POCKETFFT_RVV
    const pocketfft_r<T0> &rvv_fftplan() const { return fftplan; }
    const T0 *rvv_twiddle() const { return twiddle.data(); }
#endif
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
#ifdef POCKETFFT_RVV
    const pocketfft_c<T0> *rvv_fft() const { return fft.get(); }
    const pocketfft_r<T0> *rvv_rfft() const { return rfft.get(); }
    const cmplx<T0> *rvv_twiddle() const { return C2.data(); }
#endif
  };


//
// multi-D infrastructure
//

template<typename T> std::shared_ptr<T> get_plan(size_t length)
  {
#ifdef POCKETFFT_GET_PLAN
  // Plans of the program: this function template returns a new one or one that it has kept.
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
    // &a[0] starts with a reference, which must not refer to a misaligned element
    const char *data() const { return d; }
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
#ifdef POCKETFFT_RVV
    char *data() { return const_cast<char *>(cndarr<T>::d); }
#endif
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
        if (rvv::transform_axis(exec, iax==0? in : out, out, axes[iax], *plan, fct)) return;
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
#ifdef POCKETFFT_RVV
          // vector loads and stores need aligned elements
          const bool inplace = allow_inplace && it.stride_out() == sizeof(T)
            && rvv::is_aligned(sizeof(T0), out.data()+it.oofs(0), {});
          auto buf = inplace ? &out[it.oofs(0)] : reinterpret_cast<T *>(storage.data());
#else
          auto buf = allow_inplace && it.stride_out() == sizeof(T) ?
            &out[it.oofs(0)] : reinterpret_cast<T *>(storage.data());
#endif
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
    if (rvv::r2c_axis(in, out, axis, *plan, fct, forward)) return;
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
      if (rvv::c2r_axis(in, out, axis, *plan, fct, forward)) return;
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
