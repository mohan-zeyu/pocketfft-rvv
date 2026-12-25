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
