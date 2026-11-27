#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#define HWY_ALIGN_MAX alignas(64)
#define HWY_NAMESPACE N_Portable

namespace hwy::N_Portable {

template <typename T>
struct ScalableTag {};

struct alignas(32) Vec4u64 {
  std::array<uint64_t, 4> v{};
};

struct Mask4u64 {
  std::array<bool, 4> m{};
};

inline constexpr size_t Lanes(ScalableTag<uint64_t>) noexcept { return 4; }

inline Vec4u64 Load(ScalableTag<uint64_t>, const uint64_t* p) noexcept {
  return Vec4u64{{p[0], p[1], p[2], p[3]}};
}

inline void Store(const Vec4u64& x, ScalableTag<uint64_t>, uint64_t* p) noexcept {
  for (size_t i = 0; i < 4; ++i) p[i] = x.v[i];
}

inline Vec4u64 Set(ScalableTag<uint64_t>, uint64_t val) noexcept {
  return Vec4u64{{val, val, val, val}};
}

inline Vec4u64 Zero(ScalableTag<uint64_t>) noexcept {
  return Vec4u64{{0, 0, 0, 0}};
}

inline Vec4u64 Iota(ScalableTag<uint64_t>, uint64_t first) noexcept {
  return Vec4u64{{first, first + 1, first + 2, first + 3}};
}

inline Vec4u64 And(const Vec4u64& a, const Vec4u64& b) noexcept {
  return Vec4u64{{a.v[0] & b.v[0], a.v[1] & b.v[1], a.v[2] & b.v[2], a.v[3] & b.v[3]}};
}

inline Vec4u64 Or(const Vec4u64& a, const Vec4u64& b) noexcept {
  return Vec4u64{{a.v[0] | b.v[0], a.v[1] | b.v[1], a.v[2] | b.v[2], a.v[3] | b.v[3]}};
}

inline Vec4u64 Xor(const Vec4u64& a, const Vec4u64& b) noexcept {
  return Vec4u64{{a.v[0] ^ b.v[0], a.v[1] ^ b.v[1], a.v[2] ^ b.v[2], a.v[3] ^ b.v[3]}};
}

// Highway AndNot(not_a, b) = (~not_a) & b (matches x86 VPANDN / ARM BIC)
inline Vec4u64 AndNot(const Vec4u64& not_a, const Vec4u64& b) noexcept {
  return Vec4u64{
      {(~not_a.v[0]) & b.v[0], (~not_a.v[1]) & b.v[1], (~not_a.v[2]) & b.v[2], (~not_a.v[3]) & b.v[3]}};
}

inline Vec4u64 Add(const Vec4u64& a, const Vec4u64& b) noexcept {
  return Vec4u64{{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}};
}

inline Vec4u64 Sub(const Vec4u64& a, const Vec4u64& b) noexcept {
  return Vec4u64{{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]}};
}

inline Vec4u64 Mul(const Vec4u64& a, const Vec4u64& b) noexcept {
  return Vec4u64{{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]}};
}

inline Mask4u64 Ne(const Vec4u64& a, const Vec4u64& b) noexcept {
  return Mask4u64{{a.v[0] != b.v[0], a.v[1] != b.v[1], a.v[2] != b.v[2], a.v[3] != b.v[3]}};
}

inline Mask4u64 Ge(const Vec4u64& a, const Vec4u64& b) noexcept {
  return Mask4u64{{a.v[0] >= b.v[0], a.v[1] >= b.v[1], a.v[2] >= b.v[2], a.v[3] >= b.v[3]}};
}

inline Vec4u64 IfThenElseZero(const Mask4u64& mask, const Vec4u64& yes) noexcept {
  return Vec4u64{{mask.m[0] ? yes.v[0] : 0ULL, mask.m[1] ? yes.v[1] : 0ULL,
                  mask.m[2] ? yes.v[2] : 0ULL, mask.m[3] ? yes.v[3] : 0ULL}};
}

inline bool AllFalse(ScalableTag<uint64_t>, const Mask4u64& mask) noexcept {
  return !mask.m[0] && !mask.m[1] && !mask.m[2] && !mask.m[3];
}

}  // namespace hwy::N_Portable
