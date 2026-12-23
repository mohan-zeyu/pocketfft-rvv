// nd_check.cpp - randomised test of the array drivers: every public transform on random shapes, axes and memory layouts,
// against the scalar code in double precision.
//
//   $CXX -O2 -DND_REFERENCE -DPOCKETFFT_NAMESPACE=pocketfft_ref -DPOCKETFFT_NO_RVV -DPOCKETFFT_NO_VECTORS -c nd_check.cpp -o ref.o
//   $CXX -O2 -march=rv64gcv nd_check.cpp ref.o -o nd_check
//   nd_check [cases] [seed]        exit status 1 if a case exceeds the tolerance, writes outside its output or lets one line
//                                  influence another
//
// Layouts: contiguous, padded, axes in any order (Fortran order included), negative strides, strides of odd multiples of the
// element, inputs with stride 0 (one line for all), misaligned bases, in place where the interface allows it.
// The results must not depend on the number of threads as long as each of them has a vector full of lines.
#include "pocketfft_hdronly.h"
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
using std::size_t; using std::ptrdiff_t;
typedef std::vector<size_t> shape; typedef std::vector<ptrdiff_t> strides;

// The reference: the scalar code in double precision, in the same file but compiled on its own (-DND_REFERENCE) under another
// namespace, so that it is built once and shared by all configurations of the code under test.
namespace reference {
typedef std::complex<double> Z;
void c2c(const shape &, const strides &, const strides &, const shape &, bool, const Z *, Z *, double);
void r2c(const shape &, const strides &, const strides &, const shape &, bool, const double *, Z *, double);
void c2r(const shape &, const strides &, const strides &, const shape &, bool, const Z *, double *, double);
void dct(const shape &, const strides &, const strides &, const shape &, int, const double *, double *, double, bool);
void dst(const shape &, const strides &, const strides &, const shape &, int, const double *, double *, double, bool);
void r2r_fftpack(const shape &, const strides &, const strides &, const shape &, bool, bool, const double *, double *, double);
void r2r_separable_hartley(const shape &, const strides &, const strides &, const shape &, const double *, double *, double);
void r2r_separable_fht(const shape &, const strides &, const strides &, const shape &, const double *, double *, double);
}
#ifdef ND_REFERENCE
namespace reference {
#define SH const shape &s, const strides &i, const strides &o, const shape &a
void c2c(SH, bool f, const Z *x, Z *y, double c) { POCKETFFT_NAMESPACE::c2c(s, i, o, a, f, x, y, c); }
void r2c(SH, bool f, const double *x, Z *y, double c) { POCKETFFT_NAMESPACE::r2c(s, i, o, a, f, x, y, c); }
void c2r(SH, bool f, const Z *x, double *y, double c) { POCKETFFT_NAMESPACE::c2r(s, i, o, a, f, x, y, c); }
void dct(SH, int t, const double *x, double *y, double c, bool g) { POCKETFFT_NAMESPACE::dct(s, i, o, a, t, x, y, c, g); }
void dst(SH, int t, const double *x, double *y, double c, bool g) { POCKETFFT_NAMESPACE::dst(s, i, o, a, t, x, y, c, g); }
void r2r_fftpack(SH, bool h, bool f, const double *x, double *y, double c) { POCKETFFT_NAMESPACE::r2r_fftpack(s, i, o, a, h, f, x, y, c); }
void r2r_separable_hartley(SH, const double *x, double *y, double c) { POCKETFFT_NAMESPACE::r2r_separable_hartley(s, i, o, a, x, y, c); }
void r2r_separable_fht(SH, const double *x, double *y, double c) { POCKETFFT_NAMESPACE::r2r_separable_fht(s, i, o, a, x, y, c); }
#undef SH
}
#else

static uint64_t lcg = 1;
static uint64_t rnd64() { lcg = lcg*6364136223846793005ULL + 1442695040888963407ULL; return lcg>>20; }
static size_t below(size_t n) { return size_t(rnd64()%n); }
static double val() { return double(int64_t(rnd64()&0xffffffffULL))/4294967296.*2-1; }

// A memory layout for an array of a given shape: strides in bytes, offset of the first element, bytes needed.
struct layout { strides st; size_t ofs, bytes; std::string name; };
static layout make_layout(const shape &shp, size_t el, int kind)
  {
  const size_t nd=shp.size();
  std::vector<size_t> order(nd); std::iota(order.begin(), order.end(), size_t(0));        // order[last] = fastest
  if (kind==1) std::reverse(order.begin(), order.end());                                    // Fortran order
  if (kind==2) for (size_t i=nd; i>1; --i) std::swap(order[i-1], order[below(i)]);          // any order
  layout l; l.st.resize(nd); l.ofs = 0;
  ptrdiff_t cur = ptrdiff_t(el)*((kind==3) ? ptrdiff_t(1+below(3)) : 1);
  for (size_t k=nd; k-->0; )
    {
    const size_t a=order[k];
    const bool neg = (kind==4) && below(2);
    l.st[a] = neg ? -cur : cur;
    if (neg) l.ofs += size_t(cur)*(shp[a]-1);
    cur *= ptrdiff_t(shp[a]+((kind>=2) ? below(3) : 0));
    }
  l.bytes = size_t(cur);
  if (below(6)==0) { const size_t shift=1+below(15); l.ofs += shift; l.bytes += shift; }      // no alignment at all
  static const char *nm[] = {"C", "F", "any", "spaced", "neg"}; l.name = nm[kind];
  return l;
  }
template<typename F> static void walk(const shape &shp, const strides &st, F f)     // calls f(byte offset) in C order
  {
  shape pos(shp.size(), 0); size_t n=1; for (auto s: shp) n*=s;
  for (size_t i=0; i<n; ++i)
    {
    ptrdiff_t o=0; for (size_t k=0; k<shp.size(); ++k) o += ptrdiff_t(pos[k])*st[k];
    f(o);
    for (size_t k=shp.size(); k-->0; ) { if (++pos[k]<shp[k]) break; pos[k]=0; }
    }
  }
// Sometimes the input repeats itself along an axis, as broadcast arrays do.
static void repeat(layout &l)
  { if (below(5)==0) { ptrdiff_t &st = l.st[below(l.st.size())]; if (st>0) { st = 0; l.name += " broadcast"; } } }
template<typename E> static std::vector<E> pack(const char *base, const layout &l, const shape &shp)
  { std::vector<E> r; walk(shp, l.st, [&](ptrdiff_t o) { E e; memcpy(&e, base+l.ofs+o, sizeof(E)); r.push_back(e); }); return r; }
template<typename E> static void unpack(const std::vector<E> &v, char *base, const layout &l, const shape &shp)
  { size_t i=0; walk(shp, l.st, [&](ptrdiff_t o) { memcpy(base+l.ofs+o, &v[i++], sizeof(E)); }); }
static strides cstrides(const shape &shp, size_t el)
  { strides s(shp.size()); ptrdiff_t c=ptrdiff_t(el); for (size_t k=shp.size(); k-->0; ) { s[k]=c; c*=ptrdiff_t(shp[k]); } return s; }

template<typename T> struct tname; template<> struct tname<float> { static const char *s() { return "float"; } }; template<> struct tname<double> { static const char *s() { return "double"; } };
static double worst[2] = {0,0}; static size_t failures=0, done=0;

// bytes of the output buffer outside the output array that were changed
static size_t strays(const std::vector<char> &out, const layout &l, const shape &shp, size_t el)
  {
  std::vector<char> used(out.size(), 0);
  walk(shp, l.st, [&](ptrdiff_t o) { for (size_t b=0; b<el; ++b) used[size_t(ptrdiff_t(l.ofs)+o)+b]=1; });
  size_t res=0;
  for (size_t i=0; i<out.size(); ++i) if (!used[i] && out[i]!=char(0x5a)) ++res;
  return res;
  }
// el: bytes per output element (a complex number or a real one)
template<typename E, typename D> static void compare(const std::string &what, const std::vector<E> &got, const std::vector<D> &ref, const std::vector<char> &out,
  const layout &l, const shape &shp, size_t el, bool isdouble)
  {
  double e=0, s=0; for (size_t i=0; i<got.size(); ++i) { const D x(got[i]); e += std::norm(x-ref[i]); s += std::norm(ref[i]); }
  const double r = s>0 ? std::sqrt(e/s) : std::sqrt(e), tol = isdouble ? 4e-15 : 2e-6;
  worst[isdouble] = std::max(worst[isdouble], r);
  const size_t stray = strays(out, l, shp, el);
  if (!(r<=tol) || stray) { ++failures; printf("FAIL %s: relative error %.3g, %zu stray bytes\n", what.c_str(), r, stray); }
  ++done;
  }
template<typename T> static void one_case(size_t len_limit)
  {
  typedef std::complex<T> C; typedef std::complex<double> Z;
  // shape: up to 4 axes, one of them long
  const size_t nd=1+below(4); shape shp(nd); size_t tot=1;
  const size_t big=below(nd);
  for (size_t a=0; a<nd; ++a) { shp[a] = (a==big) ? 1+below(below(3)==0 ? len_limit : 40) : 1+below(below(2) ? 4 : 20); if (tot*shp[a]>20000) shp[a]=1+below(3); tot*=shp[a]; }
  shape axes; std::vector<size_t> ord(nd); std::iota(ord.begin(), ord.end(), size_t(0));
  for (size_t i=nd; i>1; --i) std::swap(ord[i-1], ord[below(i)]);
  const size_t na=1+below(nd); axes.assign(ord.begin(), ord.begin()+ptrdiff_t(na));
  const int kind=int(below(7));   // 0,1 c2c  2 r2c  3 c2r  4 dct  5 dst  6 fftpack/hartley
  const bool fwd=below(2); const double fct = below(2) ? 1. : 0.125*double(1+below(7));
  const int li=int(below(5)), lo=int(below(5));
  std::string what = std::string(tname<T>::s())+" kind "+std::to_string(kind)+(fwd ? " fwd" : " bwd")+" shape";
  for (auto s: shp) what += " "+std::to_string(s);
  what += " axes";
  for (auto a: axes) what += " "+std::to_string(a);
  shape shc(shp); shc[axes.back()] = shp[axes.back()]/2+1;
  const size_t nthreads = below(8)==0 ? 3 : 1;
  if (kind<=1)
    {
    layout a=make_layout(shp, sizeof(C), li), b=make_layout(shp, sizeof(C), lo); const bool inplace=below(3)==0; if (inplace) b=a; else repeat(a);
    what += " in "+a.name+" out "+(inplace ? "=in" : b.name);
    std::vector<C> x(tot); for (auto &v: x) v=C(T(val()),T(val()));
    std::vector<char> in(a.bytes, 0x5a), out(b.bytes, 0x5a); unpack(x, in.data(), a, shp); std::vector<char> &o = inplace ? in : out;
    x = pack<C>(in.data(), a, shp); std::vector<Z> r(x.begin(), x.end());
    pocketfft::c2c(shp, a.st, b.st, axes, fwd, reinterpret_cast<const C *>(in.data()+a.ofs), reinterpret_cast<C *>(o.data()+b.ofs), T(fct), nthreads);
    const strides cs=cstrides(shp, sizeof(Z)); reference::c2c(shp, cs, cs, axes, fwd, r.data(), r.data(), fct);
    compare(what, pack<C>(o.data(), b, shp), r, o, b, shp, sizeof(C), sizeof(T)==8);
    }
  else if (kind==2)
    {
    layout a=make_layout(shp, sizeof(T), li), b=make_layout(shc, sizeof(C), lo); repeat(a); what += " in "+a.name+" out "+b.name;
    size_t tc=1; for (auto s: shc) tc*=s;
    std::vector<T> x(tot); std::vector<Z> r(tc); for (auto &v: x) v=T(val());
    std::vector<char> in(a.bytes, 0x5a), out(b.bytes, 0x5a); unpack(x, in.data(), a, shp);
    x = pack<T>(in.data(), a, shp); std::vector<double> xd(x.begin(), x.end());
    pocketfft::r2c(shp, a.st, b.st, axes, fwd, reinterpret_cast<const T *>(in.data()+a.ofs), reinterpret_cast<C *>(out.data()+b.ofs), T(fct), nthreads);
    reference::r2c(shp, cstrides(shp, 8), cstrides(shc, 16), axes, fwd, xd.data(), r.data(), fct);
    compare(what, pack<C>(out.data(), b, shc), r, out, b, shc, sizeof(C), sizeof(T)==8);
    }
  else if (kind==3)
    {
    layout a=make_layout(shc, sizeof(C), li), b=make_layout(shp, sizeof(T), lo); repeat(a); what += " in "+a.name+" out "+b.name;
    size_t tc=1; for (auto s: shc) tc*=s;
    std::vector<C> x(tc); std::vector<double> r(tot); for (auto &v: x) v=C(T(val()),T(val()));
    std::vector<char> in(a.bytes, 0x5a), out(b.bytes, 0x5a); unpack(x, in.data(), a, shc);
    x = pack<C>(in.data(), a, shc); std::vector<Z> xd(x.begin(), x.end());
    pocketfft::c2r(shp, a.st, b.st, axes, fwd, reinterpret_cast<const C *>(in.data()+a.ofs), reinterpret_cast<T *>(out.data()+b.ofs), T(fct), nthreads);
    reference::c2r(shp, cstrides(shc, 16), cstrides(shp, 8), axes, fwd, xd.data(), r.data(), fct);
    std::vector<T> g=pack<T>(out.data(), b, shp); std::vector<Z> rz(r.begin(), r.end()); compare(what, std::vector<C>(g.begin(), g.end()), rz, out, b, shp, sizeof(T), sizeof(T)==8);
    }
  else
    {
    int type=1+int(below(4)); const bool ortho=below(2);
    if ((kind<=5) && (type==1) && (kind==4)) for (auto a: axes) if (shp[a]<2) type=2;
    layout a=make_layout(shp, sizeof(T), li), b=make_layout(shp, sizeof(T), lo); const bool inplace=below(3)==0; if (inplace) b=a; else repeat(a);
    what += " type "+std::to_string(type)+(ortho ? " ortho" : "")+" in "+a.name+" out "+(inplace ? "=in" : b.name);
    std::vector<T> x(tot); for (auto &v: x) v=T(val());
    std::vector<char> in(a.bytes, 0x5a), out(b.bytes, 0x5a); unpack(x, in.data(), a, shp); std::vector<char> &o = inplace ? in : out;
    x = pack<T>(in.data(), a, shp); std::vector<double> r(x.begin(), x.end());
    const T *pi=reinterpret_cast<const T *>(in.data()+a.ofs); T *po=reinterpret_cast<T *>(o.data()+b.ofs); const strides cs=cstrides(shp, 8);
    if (kind==4) { pocketfft::dct(shp, a.st, b.st, axes, type, pi, po, T(fct), ortho, nthreads); reference::dct(shp, cs, cs, axes, type, r.data(), r.data(), fct, ortho); }
    else if (kind==5) { pocketfft::dst(shp, a.st, b.st, axes, type, pi, po, T(fct), ortho, nthreads); reference::dst(shp, cs, cs, axes, type, r.data(), r.data(), fct, ortho); }
    else if (type<3) { pocketfft::r2r_fftpack(shp, a.st, b.st, axes, type==1, fwd, pi, po, T(fct), nthreads); reference::r2r_fftpack(shp, cs, cs, axes, type==1, fwd, r.data(), r.data(), fct); }
    else if (type==3) { pocketfft::r2r_separable_fht(shp, a.st, b.st, axes, pi, po, T(fct), nthreads); reference::r2r_separable_fht(shp, cs, cs, axes, r.data(), r.data(), fct); }
    else { pocketfft::r2r_separable_hartley(shp, a.st, b.st, axes, pi, po, T(fct), nthreads); reference::r2r_separable_hartley(shp, cs, cs, axes, r.data(), r.data(), fct); }
    std::vector<T> g=pack<T>(o.data(), b, shp); std::vector<Z> rz(r.begin(), r.end()); compare(what, std::vector<C>(g.begin(), g.end()), rz, o, b, shp, sizeof(T), sizeof(T)==8);
    }
  }
// Every line for itself: a line full of NaN next to the others must not change a single bit of their results.
template<typename T> static void isolation_case(size_t len_limit)
  {
  typedef std::complex<T> C;
  const int kind=int(below(3));                                       // c2c, r2c, c2r
  const size_t n=2+below(len_limit), howmany=2+below(40), bad=below(howmany);
  const bool side=below(2), fwd=below(2);                             // lines side by side or one after another
  const shape shp = side ? shape{n, howmany} : shape{howmany, n}, ax{size_t(side ? 0 : 1)};
  shape shc(shp); shc[ax[0]] = n/2+1;
  const shape &si = kind==2 ? shc : shp, &so = kind==1 ? shc : shp;
  const size_t ei = kind==1 ? sizeof(T) : sizeof(C), eo = kind==2 ? sizeof(T) : sizeof(C);
  const size_t bi = si[0]*si[1]*ei, bo = so[0]*so[1]*eo;
  std::vector<T> x(bi/sizeof(T)), a(bo/sizeof(T)), b(a);
  for (auto &v: x) v = T(val());
  auto run = [&](std::vector<T> &y)
    {
    const void *i=x.data(); void *o=y.data(); const strides s1=cstrides(si, ei), s2=cstrides(so, eo);
    if (kind==0)      pocketfft::c2c(shp, s1, s2, ax, fwd, static_cast<const C *>(i), static_cast<C *>(o), T(1));
    else if (kind==1) pocketfft::r2c(shp, s1, s2, ax, fwd, static_cast<const T *>(i), static_cast<C *>(o), T(1));
    else              pocketfft::c2r(shp, s1, s2, ax, fwd, static_cast<const C *>(i), static_cast<T *>(o), T(1));
    };
  run(a);
  const size_t ti=ei/sizeof(T), to=eo/sizeof(T);
  for (size_t k=0; k<si[ax[0]]; ++k) for (size_t c=0; c<ti; ++c) x[(side ? k*howmany+bad : bad*si[1]+k)*ti+c] = std::numeric_limits<T>::quiet_NaN();
  run(b);
  size_t changed=0;
  for (size_t l=0; l<howmany; ++l) if (l!=bad)
    for (size_t k=0; k<so[ax[0]]; ++k) { const size_t e=(side ? k*howmany+l : l*so[1]+k)*to; if (memcmp(&a[e], &b[e], eo)!=0) ++changed; }
  if (changed) { ++failures; printf("FAIL %s isolation kind %d n %zu lines %zu %s: %zu elements changed\n", tname<T>::s(), kind, n, howmany, side ? "side by side" : "one after another", changed); }
  ++done;
  }
// The same result, bit for bit, from any number of threads.
template<typename T> static void threads_case(size_t len_limit)
  {
  typedef std::complex<T> C;
#ifdef POCKETFFT_RVV
  const size_t vl = pocketfft::detail::rvv::enabled() ? pocketfft::detail::rvv::vlmax1<T>() : 1;
#else
  const size_t vl = 1;
#endif
  const size_t n=1+below(below(3)==0 ? len_limit : 40), howmany=5*vl+below(3*vl+20); const bool side=below(2); const int kind=int(below(4));   // c2c, r2c, c2r, dct
  const shape shp = side ? shape{n, howmany} : shape{howmany, n}, ax{size_t(side ? 0 : 1)};
  shape shc(shp); shc[ax[0]] = n/2+1;
  std::vector<T> x(2*n*howmany), a(2*(n+2)*howmany), b; for (auto &v: x) v = T(val());
  for (size_t t=1; t<=5; ++t)
    {
    b.assign(a.size(), T(0));
    const C *ci=reinterpret_cast<const C *>(x.data()); C *co=reinterpret_cast<C *>(b.data());
    if (kind==0)      pocketfft::c2c(shp, cstrides(shp, sizeof(C)), cstrides(shp, sizeof(C)), ax, true, ci, co, T(1), t);
    else if (kind==1) pocketfft::r2c(shp, cstrides(shp, sizeof(T)), cstrides(shc, sizeof(C)), ax, true, x.data(), co, T(1), t);
    else if (kind==2) pocketfft::c2r(shp, cstrides(shc, sizeof(C)), cstrides(shp, sizeof(T)), ax, false, ci, b.data(), T(1), t);
    else              pocketfft::dct(shp, cstrides(shp, sizeof(T)), cstrides(shp, sizeof(T)), ax, 2+int(n&1), x.data(), b.data(), T(1), false, t);
    if (t==1) a = b;
    else if (memcmp(a.data(), b.data(), a.size()*sizeof(T))!=0)
      { ++failures; printf("FAIL %s kind %d n %zu lines %zu %s: other bits with %zu threads\n", tname<T>::s(), kind, n, howmany, side ? "side by side" : "one after another", t); break; }
    }
  ++done;
  }
int main(int argc, char **argv)
  {
  const size_t cases = argc>1 ? strtoull(argv[1], 0, 10) : 400; lcg = argc>2 ? strtoull(argv[2], 0, 10)*0x9E3779B97F4A7C15ULL+1 : 1;
  for (size_t i=0; i<cases; ++i)
    {
    const size_t lim = (i%64<2) ? 6000 : (i%8<2) ? 600 : 130;
    if (i%16==7) isolation_case<double>(lim);
    else if (i%16==8) isolation_case<float>(lim);
    else if (i%32==3) threads_case<double>(lim);
    else if (i%32==4) threads_case<float>(lim);
    else if (i&1) one_case<double>(lim);
    else one_case<float>(lim);
    }
#ifdef POCKETFFT_RVV
  const char *path = pocketfft::detail::rvv::enabled() ? "RVV" : "scalar (RVV compiled in, not used)";
#else
  const char *path = "no RVV";
#endif
  printf("nd_check: %zu cases, %zu failed, worst relative error double %.3g float %.3g, path %s\n", done, failures, worst[1], worst[0], path);
  return failures!=0;
  }
#endif
