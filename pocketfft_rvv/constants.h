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
