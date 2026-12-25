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

template<typename T0>
struct has_vector_code : std::integral_constant<bool,
                             std::is_same<T0, double>::value || std::is_same<T0, float>::value>
  {
  };
// bool, for functions that exist only for these types and if a condition holds
template<typename T0, bool condition = true>
using bool_if = typename std::enable_if<has_vector_code<T0>::value && condition, bool>::type;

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
using scalar_only = typename std::enable_if<!has_vector_code<T0>::value, bool>::type;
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
