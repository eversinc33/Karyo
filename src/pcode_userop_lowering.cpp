#include <karyo/llvm_compat.hpp>
#include <karyo/pcode_lowering.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Intrinsics.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace karyo {

namespace {

enum class PureUseropKind : uint8_t {
  None = 0,
  SwapBytes,
  PackedAdd,
  PackedSub,
  PackedSatAddSigned,
  PackedSatAddUnsigned,
  PackedSatSubSigned,
  PackedSatSubUnsigned,
  PackedPackSigned,
  PackedPackUnsigned,
  PackedAvg,
  PackedMinSigned,
  PackedMinUnsigned,
  PackedMaxSigned,
  PackedMaxUnsigned,
  PackedCmpEq,
  PackedCmpGtSigned,
  PackedMulLow,
  PackedMulHighSigned,
  PackedMulHighUnsigned,
  PackedMulEvenSigned,
  PackedMulEvenUnsigned,
  PackedMulHighRoundSigned,
  PackedMaddWd,
  PackedMaddUbsw,
  PackedSadBw,
  PackedHAdd,
  PackedHSub,
  PackedHAddSatSigned,
  PackedHSubSatSigned,
  PackedSign,
  PackedUnpackLow,
  PackedUnpackHigh,
  PackedAbs1,  // unary (src)
  PackedAbs2,  // binary (dst_ignored, src)
  Pshufb,
  MoveMask,        // arity 1 (VEX) or 2 (SSE: dst_ignored, src)
  PackedExt,       // pmovsx* / pmovzx*: arity 1 (VEX) or 2 (SSE: dst_ignored, src)
  PackedShufImm,   // pshufhw / pshuflw / vpshufd: arity 2 (VEX) or 3 (SSE)
  PackedBlendImm,  // pblendw / vpblendd / blendps / blendpd: arity 3 (src1, src2, imm)
  PackedBlendVar,  // pblendvb / blendvps / blendvpd: arity 3 (src1, src2, mask)
};

enum class ShufImmMode : uint8_t {
  None = 0,
  LowWords,
  HighWords,
  Dwords,
};

struct PureUseropInfo {
  PureUseropKind kind = PureUseropKind::None;
  unsigned arity = 0;
  unsigned lane_bits = 0;
  unsigned aux_bits =
      0;  // dst_lane_bits for PackedExt, ShufImmMode for PackedShufImm, or repeat_per_128 for PackedBlendImm
  bool is_signed = false;
};

PureUseropInfo classify_pure_pcode_userop(llvm::StringRef userop_name) {
  if (userop_name == "swap_bytes" || userop_name == "bswap" || userop_name == "BSWAP") {
    return {PureUseropKind::SwapBytes, 1, 0, 0, false};
  }

  // Strip optional VEX prefix/suffix (`v..._avx` / `v..._avx2`). Reject AVX-512 names since
  // masked forms carry additional writemask operands.
  llvm::StringRef stem = userop_name;
  bool is_vex = false;
  if (stem.ends_with("_avx2")) {
    stem = stem.drop_back(5);
    if (stem.starts_with("v")) stem = stem.drop_front(1);
    is_vex = true;
  } else if (stem.ends_with("_avx")) {
    stem = stem.drop_back(4);
    if (stem.starts_with("v")) stem = stem.drop_front(1);
    is_vex = true;
  }

  // Packed wrap add/sub.
  if (stem == "paddb") return {PureUseropKind::PackedAdd, 2, 8, 0, false};
  if (stem == "paddw") return {PureUseropKind::PackedAdd, 2, 16, 0, false};
  if (stem == "paddd") return {PureUseropKind::PackedAdd, 2, 32, 0, false};
  if (stem == "paddq") return {PureUseropKind::PackedAdd, 2, 64, 0, false};
  if (stem == "psubb") return {PureUseropKind::PackedSub, 2, 8, 0, false};
  if (stem == "psubw") return {PureUseropKind::PackedSub, 2, 16, 0, false};
  if (stem == "psubd") return {PureUseropKind::PackedSub, 2, 32, 0, false};
  if (stem == "psubq") return {PureUseropKind::PackedSub, 2, 64, 0, false};

  // Packed saturating add/sub.
  if (stem == "paddsb") return {PureUseropKind::PackedSatAddSigned, 2, 8, 0, true};
  if (stem == "paddsw") return {PureUseropKind::PackedSatAddSigned, 2, 16, 0, true};
  if (stem == "paddusb") return {PureUseropKind::PackedSatAddUnsigned, 2, 8, 0, false};
  if (stem == "paddusw") return {PureUseropKind::PackedSatAddUnsigned, 2, 16, 0, false};
  if (stem == "psubsb") return {PureUseropKind::PackedSatSubSigned, 2, 8, 0, true};
  if (stem == "psubsw") return {PureUseropKind::PackedSatSubSigned, 2, 16, 0, true};
  if (stem == "psubusb") return {PureUseropKind::PackedSatSubUnsigned, 2, 8, 0, false};
  if (stem == "psubusw") return {PureUseropKind::PackedSatSubUnsigned, 2, 16, 0, false};

  // Packed saturate-and-pack.
  if (stem == "packsswb") return {PureUseropKind::PackedPackSigned, 2, 16, 8, true};
  if (stem == "packssdw") return {PureUseropKind::PackedPackSigned, 2, 32, 16, true};
  if (stem == "packuswb") return {PureUseropKind::PackedPackUnsigned, 2, 16, 8, false};
  if (stem == "packusdw") return {PureUseropKind::PackedPackUnsigned, 2, 32, 16, false};

  // Packed unsigned rounding average.
  if (stem == "pavgb") return {PureUseropKind::PackedAvg, 2, 8, 0, false};
  if (stem == "pavgw") return {PureUseropKind::PackedAvg, 2, 16, 0, false};

  // Packed min/max.
  if (stem == "pminsb") return {PureUseropKind::PackedMinSigned, 2, 8, 0, true};
  if (stem == "pminsw") return {PureUseropKind::PackedMinSigned, 2, 16, 0, true};
  if (stem == "pminsd") return {PureUseropKind::PackedMinSigned, 2, 32, 0, true};
  if (stem == "pminub") return {PureUseropKind::PackedMinUnsigned, 2, 8, 0, false};
  if (stem == "pminuw") return {PureUseropKind::PackedMinUnsigned, 2, 16, 0, false};
  if (stem == "pminud") return {PureUseropKind::PackedMinUnsigned, 2, 32, 0, false};
  if (stem == "pmaxsb") return {PureUseropKind::PackedMaxSigned, 2, 8, 0, true};
  if (stem == "pmaxsw") return {PureUseropKind::PackedMaxSigned, 2, 16, 0, true};
  if (stem == "pmaxsd") return {PureUseropKind::PackedMaxSigned, 2, 32, 0, true};
  if (stem == "pmaxub") return {PureUseropKind::PackedMaxUnsigned, 2, 8, 0, false};
  if (stem == "pmaxuw") return {PureUseropKind::PackedMaxUnsigned, 2, 16, 0, false};
  if (stem == "pmaxud") return {PureUseropKind::PackedMaxUnsigned, 2, 32, 0, false};

  // Packed compare equal / signed greater-than.
  if (stem == "pcmpeqb") return {PureUseropKind::PackedCmpEq, 2, 8, 0, false};
  if (stem == "pcmpeqw") return {PureUseropKind::PackedCmpEq, 2, 16, 0, false};
  if (stem == "pcmpeqd") return {PureUseropKind::PackedCmpEq, 2, 32, 0, false};
  if (stem == "pcmpeqq") return {PureUseropKind::PackedCmpEq, 2, 64, 0, false};
  if (stem == "pcmpgtb") return {PureUseropKind::PackedCmpGtSigned, 2, 8, 0, true};
  if (stem == "pcmpgtw") return {PureUseropKind::PackedCmpGtSigned, 2, 16, 0, true};
  if (stem == "pcmpgtd") return {PureUseropKind::PackedCmpGtSigned, 2, 32, 0, true};
  if (stem == "pcmpgtq") return {PureUseropKind::PackedCmpGtSigned, 2, 64, 0, true};

  // Packed multiply / multiply-add / SAD.
  if (stem == "pmulld") return {PureUseropKind::PackedMulLow, 2, 32, 0, false};
  if (stem == "pmullw") return {PureUseropKind::PackedMulLow, 2, 16, 0, false};
  if (stem == "pmulhw") return {PureUseropKind::PackedMulHighSigned, 2, 16, 0, true};
  if (stem == "pmulhuw") return {PureUseropKind::PackedMulHighUnsigned, 2, 16, 0, false};
  if (stem == "pmuldq") return {PureUseropKind::PackedMulEvenSigned, 2, 32, 64, true};
  if (stem == "pmuludq") return {PureUseropKind::PackedMulEvenUnsigned, 2, 32, 64, false};
  if (stem == "pmulhrsw") return {PureUseropKind::PackedMulHighRoundSigned, 2, 16, 0, true};
  if (stem == "pmaddwd") return {PureUseropKind::PackedMaddWd, 2, 16, 32, true};
  if (stem == "pmaddubsw") return {PureUseropKind::PackedMaddUbsw, 2, 8, 16, true};
  if (stem == "psadbw") return {PureUseropKind::PackedSadBw, 2, 8, 64, false};

  // Packed horizontal add/sub.
  if (stem == "phaddw") return {PureUseropKind::PackedHAdd, 2, 16, 0, false};
  if (stem == "phaddd") return {PureUseropKind::PackedHAdd, 2, 32, 0, false};
  if (stem == "phaddsw") return {PureUseropKind::PackedHAddSatSigned, 2, 16, 0, true};
  if (stem == "phsubw") return {PureUseropKind::PackedHSub, 2, 16, 0, false};
  if (stem == "phsubd") return {PureUseropKind::PackedHSub, 2, 32, 0, false};
  if (stem == "phsubsw") return {PureUseropKind::PackedHSubSatSigned, 2, 16, 0, true};

  // Packed sign.
  if (stem == "psignb") return {PureUseropKind::PackedSign, 2, 8, 0, true};
  if (stem == "psignw") return {PureUseropKind::PackedSign, 2, 16, 0, true};
  if (stem == "psignd") return {PureUseropKind::PackedSign, 2, 32, 0, true};

  // Packed unpack / interleave.
  if (stem == "punpcklbw") return {PureUseropKind::PackedUnpackLow, 2, 8, 0, false};
  if (stem == "punpcklwd") return {PureUseropKind::PackedUnpackLow, 2, 16, 0, false};
  if (stem == "punpckldq") return {PureUseropKind::PackedUnpackLow, 2, 32, 0, false};
  if (stem == "punpcklqdq") return {PureUseropKind::PackedUnpackLow, 2, 64, 0, false};
  if (stem == "punpckhbw") return {PureUseropKind::PackedUnpackHigh, 2, 8, 0, false};
  if (stem == "punpckhwd") return {PureUseropKind::PackedUnpackHigh, 2, 16, 0, false};
  if (stem == "punpckhdq") return {PureUseropKind::PackedUnpackHigh, 2, 32, 0, false};
  if (stem == "punpckhqdq") return {PureUseropKind::PackedUnpackHigh, 2, 64, 0, false};

  // Packed abs / byte shuffle.
  if (stem == "pabsb")
    return {is_vex ? PureUseropKind::PackedAbs1 : PureUseropKind::PackedAbs2, is_vex ? 1u : 2u, 8, 0, true};
  if (stem == "pabsw")
    return {is_vex ? PureUseropKind::PackedAbs1 : PureUseropKind::PackedAbs2, is_vex ? 1u : 2u, 16, 0, true};
  if (stem == "pabsd")
    return {is_vex ? PureUseropKind::PackedAbs1 : PureUseropKind::PackedAbs2, is_vex ? 1u : 2u, 32, 0, true};
  if (stem == "pshufb") return {PureUseropKind::Pshufb, 2, 8, 0, false};

  // Move sign-bit mask.
  if (stem == "pmovmskb") return {PureUseropKind::MoveMask, is_vex ? 1u : 2u, 8, 0, false};
  if (stem == "movmskps") return {PureUseropKind::MoveMask, is_vex ? 1u : 2u, 32, 0, false};
  if (stem == "movmskpd") return {PureUseropKind::MoveMask, is_vex ? 1u : 2u, 64, 0, false};

  // Packed sign/zero extend.
  if (stem == "pmovsxbw") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 8, 16, true};
  if (stem == "pmovsxbd") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 8, 32, true};
  if (stem == "pmovsxbq") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 8, 64, true};
  if (stem == "pmovsxwd") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 16, 32, true};
  if (stem == "pmovsxwq") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 16, 64, true};
  if (stem == "pmovsxdq") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 32, 64, true};
  if (stem == "pmovzxbw") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 8, 16, false};
  if (stem == "pmovzxbd") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 8, 32, false};
  if (stem == "pmovzxbq") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 8, 64, false};
  if (stem == "pmovzxwd") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 16, 32, false};
  if (stem == "pmovzxwq") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 16, 64, false};
  if (stem == "pmovzxdq") return {PureUseropKind::PackedExt, is_vex ? 1u : 2u, 32, 64, false};

  // Packed immediate word/dword shuffle.
  if (stem == "pshuflw") {
    return {PureUseropKind::PackedShufImm, is_vex ? 2u : 3u, 16, static_cast<unsigned>(ShufImmMode::LowWords), false};
  }
  if (stem == "pshufhw") {
    return {PureUseropKind::PackedShufImm, is_vex ? 2u : 3u, 16, static_cast<unsigned>(ShufImmMode::HighWords), false};
  }
  if (stem == "pshufd" && is_vex) {
    return {PureUseropKind::PackedShufImm, 2u, 32, static_cast<unsigned>(ShufImmMode::Dwords), false};
  }

  // Packed immediate blend.
  if (stem == "pblendw") return {PureUseropKind::PackedBlendImm, 3u, 16u, 1u, false};
  if (stem == "pblendd") return {PureUseropKind::PackedBlendImm, 3u, 32u, 0u, false};
  if (stem == "blendps") return {PureUseropKind::PackedBlendImm, 3u, 32u, 0u, false};
  if (stem == "blendpd") return {PureUseropKind::PackedBlendImm, 3u, 64u, 0u, false};

  // Packed variable-mask blend.
  if (stem == "pblendvb") return {PureUseropKind::PackedBlendVar, 3u, 8u, 0u, false};
  if (stem == "blendvps") return {PureUseropKind::PackedBlendVar, 3u, 32u, 0u, false};
  if (stem == "blendvpd") return {PureUseropKind::PackedBlendVar, 3u, 64u, 0u, false};

  return {};
}

llvm::Value* extract_lane(llvm::IRBuilder<>& builder, llvm::Value* vec, unsigned lane_idx, unsigned lane_bits) {
  auto* ity = llvm::cast<llvm::IntegerType>(vec->getType());
  auto* lane_ty = llvm::Type::getIntNTy(builder.getContext(), lane_bits);
  const unsigned shift = lane_idx * lane_bits;
  llvm::Value* shifted = (shift == 0) ? vec : builder.CreateLShr(vec, llvm::ConstantInt::get(ity, shift));
  return (ity->getBitWidth() == lane_bits) ? shifted : builder.CreateTrunc(shifted, lane_ty);
}

llvm::Value* insert_lane(llvm::IRBuilder<>& builder, llvm::Value* acc, llvm::Value* lane_val, unsigned lane_idx,
                         unsigned lane_bits, llvm::IntegerType* total_ty) {
  const unsigned shift = lane_idx * lane_bits;
  llvm::Value* ext = (lane_val->getType() == total_ty) ? lane_val : builder.CreateZExt(lane_val, total_ty);
  llvm::Value* placed = (shift == 0) ? ext : builder.CreateShl(ext, llvm::ConstantInt::get(total_ty, shift));
  return acc ? builder.CreateOr(acc, placed) : placed;
}

llvm::Value* sat_signed_to_signed(llvm::IRBuilder<>& builder, llvm::Value* wide_val, unsigned dst_bits) {
  auto* wty = llvm::cast<llvm::IntegerType>(wide_val->getType());
  auto* dty = llvm::Type::getIntNTy(builder.getContext(), dst_bits);
  const int64_t hi = (int64_t{1} << (dst_bits - 1u)) - 1;
  const int64_t lo = -(int64_t{1} << (dst_bits - 1u));
  llvm::Value* c_hi = llvm::ConstantInt::getSigned(wty, hi);
  llvm::Value* c_lo = llvm::ConstantInt::getSigned(wty, lo);
  llvm::Value* v = builder.CreateSelect(builder.CreateICmpSGT(wide_val, c_hi), c_hi, wide_val);
  v = builder.CreateSelect(builder.CreateICmpSLT(v, c_lo), c_lo, v);
  return builder.CreateTrunc(v, dty);
}

llvm::Value* sat_signed_to_unsigned(llvm::IRBuilder<>& builder, llvm::Value* wide_val, unsigned dst_bits) {
  auto* wty = llvm::cast<llvm::IntegerType>(wide_val->getType());
  auto* dty = llvm::Type::getIntNTy(builder.getContext(), dst_bits);
  const int64_t hi = (int64_t{1} << dst_bits) - 1;
  llvm::Value* c_zero = llvm::ConstantInt::getSigned(wty, 0);
  llvm::Value* c_hi = llvm::ConstantInt::getSigned(wty, hi);
  llvm::Value* v = builder.CreateSelect(builder.CreateICmpSLT(wide_val, c_zero), c_zero, wide_val);
  v = builder.CreateSelect(builder.CreateICmpSGT(v, c_hi), c_hi, v);
  return builder.CreateTrunc(v, dty);
}

uint64_t read_lane_u64(const uint8_t* buf, unsigned byte_off, unsigned lb) {
  uint64_t v = 0;
  std::memcpy(&v, buf + byte_off, lb);
  return v;
}

void write_lane_u64(uint8_t* buf, unsigned byte_off, unsigned lb, uint64_t v) {
  std::memcpy(buf + byte_off, &v, lb);
}

int64_t sext_u64(uint64_t v, unsigned bits) {
  if (bits >= 64) return static_cast<int64_t>(v);
  const uint64_t sign = uint64_t{1} << (bits - 1u);
  const uint64_t mask = (uint64_t{1} << bits) - 1u;
  return static_cast<int64_t>(((v & mask) ^ sign) - sign);
}

uint64_t clamp_s_to_s(int64_t v, unsigned dst_bits) {
  const int64_t hi = (int64_t{1} << (dst_bits - 1u)) - 1;
  const int64_t lo = -(int64_t{1} << (dst_bits - 1u));
  if (v > hi) v = hi;
  if (v < lo) v = lo;
  return static_cast<uint64_t>(v) & ((uint64_t{1} << dst_bits) - 1u);
}

uint64_t clamp_s_to_u(int64_t v, unsigned dst_bits) {
  const int64_t hi = (int64_t{1} << dst_bits) - 1;
  if (v < 0) v = 0;
  if (v > hi) v = hi;
  return static_cast<uint64_t>(v);
}

llvm::Value* lower_swap_bytes(llvm::IRBuilder<>& builder, llvm::Value* val, uint32_t out_bytes) {
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(val ? val->getType() : nullptr);
  if (!ity || out_bytes == 0 || ity->getBitWidth() != out_bytes * 8u) return nullptr;
  if (out_bytes == 1) return val;
  if ((out_bytes == 2 || out_bytes == 4 || out_bytes == 8) && builder.GetInsertBlock() &&
      builder.GetInsertBlock()->getModule()) {
    llvm::Function* fn =
        llvm_compat::get_or_insert_intrinsic(builder.GetInsertBlock()->getModule(), llvm::Intrinsic::bswap, {ity});
    return builder.CreateCall(fn, {val});
  }
  auto* i8_ty = llvm::Type::getInt8Ty(builder.getContext());
  llvm::Value* acc = nullptr;
  for (uint32_t bi = 0; bi < out_bytes; ++bi) {
    const unsigned src_shift = (out_bytes - 1u - bi) * 8u;
    llvm::Value* s = (src_shift == 0) ? val : builder.CreateLShr(val, llvm::ConstantInt::get(ity, src_shift));
    llvm::Value* ext = builder.CreateZExt(builder.CreateTrunc(s, i8_ty), ity);
    llvm::Value* placed = (bi == 0) ? ext : builder.CreateShl(ext, llvm::ConstantInt::get(ity, bi * 8u));
    acc = acc ? builder.CreateOr(acc, placed) : placed;
  }
  return acc;
}

llvm::Value* lower_packed_binary(llvm::IRBuilder<>& builder, PureUseropInfo info, llvm::Value* lhs, llvm::Value* rhs,
                                 uint32_t out_bytes) {
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(lhs ? lhs->getType() : nullptr);
  if (!ity || !rhs || rhs->getType() != ity || ity->getBitWidth() != out_bytes * 8u) return nullptr;
  const unsigned total_bits = ity->getBitWidth();
  const unsigned lb = info.lane_bits;
  if (lb == 0 || total_bits < lb || (total_bits % lb) != 0) return nullptr;
  const unsigned lanes = total_bits / lb;
  auto* lane_ty = llvm::Type::getIntNTy(builder.getContext(), lb);
  llvm::Value* acc = nullptr;

  switch (info.kind) {
    case PureUseropKind::PackedAdd:
    case PureUseropKind::PackedSub:
    case PureUseropKind::PackedSatAddSigned:
    case PureUseropKind::PackedSatAddUnsigned:
    case PureUseropKind::PackedSatSubSigned:
    case PureUseropKind::PackedSatSubUnsigned:
    case PureUseropKind::PackedAvg:
    case PureUseropKind::PackedMinSigned:
    case PureUseropKind::PackedMinUnsigned:
    case PureUseropKind::PackedMaxSigned:
    case PureUseropKind::PackedMaxUnsigned:
    case PureUseropKind::PackedCmpEq:
    case PureUseropKind::PackedCmpGtSigned:
    case PureUseropKind::PackedMulLow:
    case PureUseropKind::PackedMulHighSigned:
    case PureUseropKind::PackedMulHighUnsigned:
    case PureUseropKind::PackedMulHighRoundSigned:
    case PureUseropKind::PackedSign: {
      for (unsigned i = 0; i < lanes; ++i) {
        llvm::Value* la = extract_lane(builder, lhs, i, lb);
        llvm::Value* lbv = extract_lane(builder, rhs, i, lb);
        llvm::Value* lr = nullptr;
        switch (info.kind) {
          case PureUseropKind::PackedAdd:
            lr = builder.CreateAdd(la, lbv);
            break;
          case PureUseropKind::PackedSub:
            lr = builder.CreateSub(la, lbv);
            break;
          case PureUseropKind::PackedSatAddSigned: {
            auto* wty = llvm::Type::getIntNTy(builder.getContext(), lb * 2u);
            lr = sat_signed_to_signed(builder,
                                      builder.CreateAdd(builder.CreateSExt(la, wty), builder.CreateSExt(lbv, wty)), lb);
            break;
          }
          case PureUseropKind::PackedSatSubSigned: {
            auto* wty = llvm::Type::getIntNTy(builder.getContext(), lb * 2u);
            lr = sat_signed_to_signed(builder,
                                      builder.CreateSub(builder.CreateSExt(la, wty), builder.CreateSExt(lbv, wty)), lb);
            break;
          }
          case PureUseropKind::PackedSatAddUnsigned: {
            auto* wty = llvm::Type::getIntNTy(builder.getContext(), lb * 2u);
            llvm::Value* sum = builder.CreateAdd(builder.CreateZExt(la, wty), builder.CreateZExt(lbv, wty));
            llvm::Value* umax = llvm::ConstantInt::get(wty, (uint64_t{1} << lb) - 1u);
            lr = builder.CreateTrunc(builder.CreateSelect(builder.CreateICmpUGT(sum, umax), umax, sum), lane_ty);
            break;
          }
          case PureUseropKind::PackedSatSubUnsigned: {
            llvm::Value* zero = llvm::ConstantInt::get(lane_ty, 0);
            lr = builder.CreateSelect(builder.CreateICmpULT(la, lbv), zero, builder.CreateSub(la, lbv));
            break;
          }
          case PureUseropKind::PackedAvg: {
            auto* wty = llvm::Type::getIntNTy(builder.getContext(), lb * 2u);
            llvm::Value* s = builder.CreateAdd(builder.CreateZExt(la, wty), builder.CreateZExt(lbv, wty));
            s = builder.CreateAdd(s, llvm::ConstantInt::get(wty, 1));
            lr = builder.CreateTrunc(builder.CreateLShr(s, llvm::ConstantInt::get(wty, 1)), lane_ty);
            break;
          }
          case PureUseropKind::PackedMinSigned:
            lr = builder.CreateSelect(builder.CreateICmpSLT(la, lbv), la, lbv);
            break;
          case PureUseropKind::PackedMinUnsigned:
            lr = builder.CreateSelect(builder.CreateICmpULT(la, lbv), la, lbv);
            break;
          case PureUseropKind::PackedMaxSigned:
            lr = builder.CreateSelect(builder.CreateICmpSGT(la, lbv), la, lbv);
            break;
          case PureUseropKind::PackedMaxUnsigned:
            lr = builder.CreateSelect(builder.CreateICmpUGT(la, lbv), la, lbv);
            break;
          case PureUseropKind::PackedCmpEq:
            lr = builder.CreateSExt(builder.CreateICmpEQ(la, lbv), lane_ty);
            break;
          case PureUseropKind::PackedCmpGtSigned:
            lr = builder.CreateSExt(builder.CreateICmpSGT(la, lbv), lane_ty);
            break;
          case PureUseropKind::PackedMulLow:
            lr = builder.CreateMul(la, lbv);
            break;
          case PureUseropKind::PackedMulHighSigned:
          case PureUseropKind::PackedMulHighUnsigned: {
            auto* wty = llvm::Type::getIntNTy(builder.getContext(), lb * 2u);
            const bool is_s = (info.kind == PureUseropKind::PackedMulHighSigned);
            llvm::Value* wa = is_s ? builder.CreateSExt(la, wty) : builder.CreateZExt(la, wty);
            llvm::Value* wb = is_s ? builder.CreateSExt(lbv, wty) : builder.CreateZExt(lbv, wty);
            lr = builder.CreateTrunc(builder.CreateLShr(builder.CreateMul(wa, wb), llvm::ConstantInt::get(wty, lb)),
                                     lane_ty);
            break;
          }
          case PureUseropKind::PackedMulHighRoundSigned: {
            auto* i32_ty = llvm::Type::getInt32Ty(builder.getContext());
            llvm::Value* prod = builder.CreateMul(builder.CreateSExt(la, i32_ty), builder.CreateSExt(lbv, i32_ty));
            llvm::Value* shifted = builder.CreateAdd(builder.CreateAShr(prod, llvm::ConstantInt::get(i32_ty, 14)),
                                                     llvm::ConstantInt::get(i32_ty, 1));
            lr = builder.CreateTrunc(builder.CreateLShr(shifted, llvm::ConstantInt::get(i32_ty, 1)), lane_ty);
            break;
          }
          case PureUseropKind::PackedSign: {
            llvm::Value* zero = llvm::ConstantInt::get(lane_ty, 0);
            llvm::Value* neg_a = builder.CreateSub(zero, la);
            llvm::Value* non_neg = builder.CreateSelect(builder.CreateICmpEQ(lbv, zero), zero, la);
            lr = builder.CreateSelect(builder.CreateICmpSLT(lbv, zero), neg_a, non_neg);
            break;
          }
          default:
            return nullptr;
        }
        acc = insert_lane(builder, acc, lr, i, lb, ity);
      }
      return acc;
    }

    case PureUseropKind::PackedPackSigned:
    case PureUseropKind::PackedPackUnsigned: {
      if (out_bytes != 8 && out_bytes != 16 && out_bytes != 32) return nullptr;
      const unsigned blk_bits = (out_bytes == 32) ? 128u : total_bits;
      const unsigned num_blks = total_bits / blk_bits;
      const unsigned src_lanes_per_blk = blk_bits / lb;
      const unsigned dst_bits = info.aux_bits;
      const bool dst_signed = (info.kind == PureUseropKind::PackedPackSigned);
      for (unsigned b = 0; b < num_blks; ++b) {
        for (unsigned half = 0; half < 2; ++half) {
          llvm::Value* src_vec = (half == 0) ? lhs : rhs;
          for (unsigned i = 0; i < src_lanes_per_blk; ++i) {
            llvm::Value* sv = extract_lane(builder, src_vec, b * src_lanes_per_blk + i, lb);
            llvm::Value* dv = dst_signed ? sat_signed_to_signed(builder, sv, dst_bits)
                                         : sat_signed_to_unsigned(builder, sv, dst_bits);
            const unsigned dst_idx = b * (2u * src_lanes_per_blk) + half * src_lanes_per_blk + i;
            acc = insert_lane(builder, acc, dv, dst_idx, dst_bits, ity);
          }
        }
      }
      return acc;
    }

    case PureUseropKind::PackedMulEvenSigned:
    case PureUseropKind::PackedMulEvenUnsigned: {
      if ((total_bits % 64u) != 0) return nullptr;
      const unsigned q_lanes = total_bits / 64u;
      auto* i64_ty = llvm::Type::getInt64Ty(builder.getContext());
      const bool is_s = (info.kind == PureUseropKind::PackedMulEvenSigned);
      for (unsigned i = 0; i < q_lanes; ++i) {
        llvm::Value* la = extract_lane(builder, lhs, 2u * i, 32u);
        llvm::Value* lbv = extract_lane(builder, rhs, 2u * i, 32u);
        llvm::Value* wa = is_s ? builder.CreateSExt(la, i64_ty) : builder.CreateZExt(la, i64_ty);
        llvm::Value* wb = is_s ? builder.CreateSExt(lbv, i64_ty) : builder.CreateZExt(lbv, i64_ty);
        acc = insert_lane(builder, acc, builder.CreateMul(wa, wb), i, 64u, ity);
      }
      return acc;
    }

    case PureUseropKind::PackedMaddWd: {
      if ((total_bits % 32u) != 0) return nullptr;
      const unsigned d_lanes = total_bits / 32u;
      auto* i32_ty = llvm::Type::getInt32Ty(builder.getContext());
      for (unsigned i = 0; i < d_lanes; ++i) {
        llvm::Value* a0 = builder.CreateSExt(extract_lane(builder, lhs, 2u * i, 16u), i32_ty);
        llvm::Value* b0 = builder.CreateSExt(extract_lane(builder, rhs, 2u * i, 16u), i32_ty);
        llvm::Value* a1 = builder.CreateSExt(extract_lane(builder, lhs, 2u * i + 1u, 16u), i32_ty);
        llvm::Value* b1 = builder.CreateSExt(extract_lane(builder, rhs, 2u * i + 1u, 16u), i32_ty);
        llvm::Value* sum = builder.CreateAdd(builder.CreateMul(a0, b0), builder.CreateMul(a1, b1));
        acc = insert_lane(builder, acc, sum, i, 32u, ity);
      }
      return acc;
    }

    case PureUseropKind::PackedMaddUbsw: {
      if ((total_bits % 16u) != 0) return nullptr;
      const unsigned w_lanes = total_bits / 16u;
      auto* i32_ty = llvm::Type::getInt32Ty(builder.getContext());
      for (unsigned i = 0; i < w_lanes; ++i) {
        llvm::Value* a0 = builder.CreateZExt(extract_lane(builder, lhs, 2u * i, 8u), i32_ty);
        llvm::Value* b0 = builder.CreateSExt(extract_lane(builder, rhs, 2u * i, 8u), i32_ty);
        llvm::Value* a1 = builder.CreateZExt(extract_lane(builder, lhs, 2u * i + 1u, 8u), i32_ty);
        llvm::Value* b1 = builder.CreateSExt(extract_lane(builder, rhs, 2u * i + 1u, 8u), i32_ty);
        llvm::Value* sum = builder.CreateAdd(builder.CreateMul(a0, b0), builder.CreateMul(a1, b1));
        acc = insert_lane(builder, acc, sat_signed_to_signed(builder, sum, 16u), i, 16u, ity);
      }
      return acc;
    }

    case PureUseropKind::PackedSadBw: {
      if ((total_bits % 64u) != 0) return nullptr;
      const unsigned q_lanes = total_bits / 64u;
      auto* i16_ty = llvm::Type::getInt16Ty(builder.getContext());
      auto* i64_ty = llvm::Type::getInt64Ty(builder.getContext());
      for (unsigned q = 0; q < q_lanes; ++q) {
        llvm::Value* qsum = nullptr;
        for (unsigned j = 0; j < 8u; ++j) {
          llvm::Value* a = builder.CreateZExt(extract_lane(builder, lhs, q * 8u + j, 8u), i16_ty);
          llvm::Value* b = builder.CreateZExt(extract_lane(builder, rhs, q * 8u + j, 8u), i16_ty);
          llvm::Value* diff =
              builder.CreateSelect(builder.CreateICmpUGE(a, b), builder.CreateSub(a, b), builder.CreateSub(b, a));
          qsum = qsum ? builder.CreateAdd(qsum, diff) : diff;
        }
        acc = insert_lane(builder, acc, builder.CreateZExt(qsum, i64_ty), q, 64u, ity);
      }
      return acc;
    }

    case PureUseropKind::PackedHAdd:
    case PureUseropKind::PackedHSub:
    case PureUseropKind::PackedHAddSatSigned:
    case PureUseropKind::PackedHSubSatSigned: {
      if (out_bytes != 8 && out_bytes != 16 && out_bytes != 32) return nullptr;
      const unsigned blk_bits = (out_bytes == 32) ? 128u : total_bits;
      const unsigned num_blks = total_bits / blk_bits;
      const unsigned lanes_per_blk = blk_bits / lb;
      const unsigned half_lanes = lanes_per_blk / 2u;
      const bool is_sub = (info.kind == PureUseropKind::PackedHSub || info.kind == PureUseropKind::PackedHSubSatSigned);
      const bool is_sat =
          (info.kind == PureUseropKind::PackedHAddSatSigned || info.kind == PureUseropKind::PackedHSubSatSigned);
      auto* wty = is_sat ? llvm::Type::getIntNTy(builder.getContext(), lb * 2u) : lane_ty;
      for (unsigned b = 0; b < num_blks; ++b) {
        for (unsigned half = 0; half < 2u; ++half) {
          llvm::Value* src_vec = (half == 0) ? lhs : rhs;
          for (unsigned i = 0; i < half_lanes; ++i) {
            llvm::Value* e0 = extract_lane(builder, src_vec, b * lanes_per_blk + 2u * i, lb);
            llvm::Value* e1 = extract_lane(builder, src_vec, b * lanes_per_blk + 2u * i + 1u, lb);
            llvm::Value* r = nullptr;
            if (is_sat) {
              llvm::Value* w0 = builder.CreateSExt(e0, wty);
              llvm::Value* w1 = builder.CreateSExt(e1, wty);
              r = sat_signed_to_signed(builder, is_sub ? builder.CreateSub(w0, w1) : builder.CreateAdd(w0, w1), lb);
            } else {
              r = is_sub ? builder.CreateSub(e0, e1) : builder.CreateAdd(e0, e1);
            }
            acc = insert_lane(builder, acc, r, b * lanes_per_blk + half * half_lanes + i, lb, ity);
          }
        }
      }
      return acc;
    }

    case PureUseropKind::PackedUnpackLow:
    case PureUseropKind::PackedUnpackHigh: {
      if (out_bytes != 8 && out_bytes != 16 && out_bytes != 32) return nullptr;
      const unsigned blk_bits = (out_bytes == 32) ? 128u : total_bits;
      const unsigned num_blks = total_bits / blk_bits;
      const unsigned lanes_per_blk = blk_bits / lb;
      const unsigned half_lanes = lanes_per_blk / 2u;
      const unsigned base_off = (info.kind == PureUseropKind::PackedUnpackHigh) ? half_lanes : 0u;
      for (unsigned b = 0; b < num_blks; ++b) {
        for (unsigned i = 0; i < half_lanes; ++i) {
          llvm::Value* la = extract_lane(builder, lhs, b * lanes_per_blk + base_off + i, lb);
          llvm::Value* lbv = extract_lane(builder, rhs, b * lanes_per_blk + base_off + i, lb);
          acc = insert_lane(builder, acc, la, b * lanes_per_blk + 2u * i, lb, ity);
          acc = insert_lane(builder, acc, lbv, b * lanes_per_blk + 2u * i + 1u, lb, ity);
        }
      }
      return acc;
    }

    default:
      return nullptr;
  }
}

llvm::Value* lower_packed_abs(llvm::IRBuilder<>& builder, llvm::Value* src, unsigned lane_bits) {
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(src ? src->getType() : nullptr);
  if (!ity) return nullptr;
  const unsigned total_bits = ity->getBitWidth();
  if (lane_bits == 0 || total_bits < lane_bits || (total_bits % lane_bits) != 0) return nullptr;
  const unsigned lanes = total_bits / lane_bits;
  auto* lane_ty = llvm::Type::getIntNTy(builder.getContext(), lane_bits);
  llvm::Value* zero = llvm::ConstantInt::get(lane_ty, 0);
  llvm::Value* acc = nullptr;
  for (unsigned i = 0; i < lanes; ++i) {
    llvm::Value* lane = extract_lane(builder, src, i, lane_bits);
    llvm::Value* is_neg = builder.CreateICmpSLT(lane, zero);
    llvm::Value* abs_lane = builder.CreateSelect(is_neg, builder.CreateSub(zero, lane), lane);
    acc = insert_lane(builder, acc, abs_lane, i, lane_bits, ity);
  }
  return acc;
}

llvm::Value* lower_pshufb(llvm::IRBuilder<>& builder, llvm::Value* src, llvm::Value* ctrl, uint32_t out_bytes) {
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(src ? src->getType() : nullptr);
  if (!ity || !ctrl || ctrl->getType() != ity || ity->getBitWidth() != out_bytes * 8u) return nullptr;
  if (out_bytes != 8 && out_bytes != 16 && out_bytes != 32) return nullptr;
  const uint32_t lane_bytes = (out_bytes == 8) ? 8u : 16u;
  const uint32_t lane_mask = lane_bytes - 1u;
  const uint32_t num_lanes = out_bytes / lane_bytes;
  auto* i8_ty = llvm::Type::getInt8Ty(builder.getContext());
  auto* lane_ty = llvm::Type::getIntNTy(builder.getContext(), lane_bytes * 8u);
  llvm::Value* zero_i8 = llvm::ConstantInt::get(i8_ty, 0);
  llvm::Value* acc = nullptr;
  for (uint32_t l = 0; l < num_lanes; ++l) {
    llvm::Value* src_lane = extract_lane(builder, src, l, lane_bytes * 8u);
    for (uint32_t b = 0; b < lane_bytes; ++b) {
      const uint32_t out_byte_idx = l * lane_bytes + b;
      llvm::Value* c_byte = extract_lane(builder, ctrl, out_byte_idx, 8u);
      llvm::Value* is_zero = builder.CreateICmpSLT(c_byte, zero_i8);
      llvm::Value* idx = builder.CreateAnd(c_byte, llvm::ConstantInt::get(i8_ty, lane_mask));
      llvm::Value* sh_amt = builder.CreateShl(builder.CreateZExt(idx, lane_ty), llvm::ConstantInt::get(lane_ty, 3));
      llvm::Value* picked = builder.CreateTrunc(builder.CreateLShr(src_lane, sh_amt), i8_ty);
      llvm::Value* byte_res = builder.CreateSelect(is_zero, zero_i8, picked);
      acc = insert_lane(builder, acc, byte_res, out_byte_idx, 8u, ity);
    }
  }
  return acc;
}

llvm::Value* lower_movemask(llvm::IRBuilder<>& builder, llvm::Value* src, unsigned lane_bits, uint32_t out_bytes) {
  auto* sty = llvm::dyn_cast_or_null<llvm::IntegerType>(src ? src->getType() : nullptr);
  if (!sty || lane_bits == 0 || (sty->getBitWidth() % lane_bits) != 0) return nullptr;
  const unsigned lanes = sty->getBitWidth() / lane_bits;
  const unsigned out_bits = out_bytes * 8u;
  if (lanes == 0 || lanes > 64u || lanes > out_bits) return nullptr;
  auto* dty = llvm::Type::getIntNTy(builder.getContext(), out_bits);
  auto* i1_ty = llvm::Type::getInt1Ty(builder.getContext());
  llvm::Value* acc = nullptr;
  for (unsigned i = 0; i < lanes; ++i) {
    const unsigned msb = (i + 1u) * lane_bits - 1u;
    llvm::Value* bit = builder.CreateTrunc(builder.CreateLShr(src, llvm::ConstantInt::get(sty, msb)), i1_ty);
    llvm::Value* ext = builder.CreateZExt(bit, dty);
    llvm::Value* placed = (i == 0) ? ext : builder.CreateShl(ext, llvm::ConstantInt::get(dty, i));
    acc = acc ? builder.CreateOr(acc, placed) : placed;
  }
  return acc ? acc : llvm::ConstantInt::get(dty, 0);
}

llvm::Value* lower_packed_ext(llvm::IRBuilder<>& builder, llvm::Value* src, unsigned src_lane_bits,
                              unsigned dst_lane_bits, bool is_signed, uint32_t out_bytes) {
  auto* sty = llvm::dyn_cast_or_null<llvm::IntegerType>(src ? src->getType() : nullptr);
  const unsigned out_bits = out_bytes * 8u;
  if (!sty || src_lane_bits == 0 || dst_lane_bits <= src_lane_bits || (out_bits % dst_lane_bits) != 0) return nullptr;
  const unsigned out_lanes = out_bits / dst_lane_bits;
  if (sty->getBitWidth() < out_lanes * src_lane_bits) return nullptr;
  auto* dty = llvm::Type::getIntNTy(builder.getContext(), out_bits);
  auto* dst_lane_ty = llvm::Type::getIntNTy(builder.getContext(), dst_lane_bits);
  llvm::Value* acc = nullptr;
  for (unsigned i = 0; i < out_lanes; ++i) {
    llvm::Value* sv = extract_lane(builder, src, i, src_lane_bits);
    llvm::Value* dv = is_signed ? builder.CreateSExt(sv, dst_lane_ty) : builder.CreateZExt(sv, dst_lane_ty);
    acc = insert_lane(builder, acc, dv, i, dst_lane_bits, dty);
  }
  return acc;
}

llvm::Value* lower_packed_shuf_imm(llvm::IRBuilder<>& builder, llvm::Value* src, llvm::Value* imm_val,
                                   unsigned lane_bits, ShufImmMode mode, uint32_t out_bytes) {
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(src ? src->getType() : nullptr);
  auto* imty = llvm::dyn_cast_or_null<llvm::IntegerType>(imm_val ? imm_val->getType() : nullptr);
  if (!ity || !imty || imty->getBitWidth() < 8u || ity->getBitWidth() != out_bytes * 8u) return nullptr;
  if (out_bytes != 16 && out_bytes != 32) return nullptr;
  const unsigned num_blks = out_bytes / 16u;
  const unsigned lanes_per_blk = 128u / lane_bits;
  const unsigned shuf_base = (mode == ShufImmMode::HighWords) ? 4u : 0u;
  const unsigned shuf_end = shuf_base + 4u;
  auto* ci_imm = llvm::dyn_cast<llvm::ConstantInt>(imm_val);
  auto* i2_ty = llvm::Type::getIntNTy(builder.getContext(), 2);
  llvm::Value* acc = nullptr;
  for (unsigned b = 0; b < num_blks; ++b) {
    llvm::Value* src_group[4]{};
    for (unsigned k = 0; k < 4u; ++k) {
      src_group[k] = extract_lane(builder, src, b * lanes_per_blk + shuf_base + k, lane_bits);
    }
    for (unsigned j = 0; j < lanes_per_blk; ++j) {
      llvm::Value* elem = nullptr;
      if (j < shuf_base || j >= shuf_end) {
        elem = extract_lane(builder, src, b * lanes_per_blk + j, lane_bits);
      } else {
        const unsigned slot = j - shuf_base;
        if (ci_imm != nullptr) {
          const unsigned sel = static_cast<unsigned>((ci_imm->getZExtValue() >> (2u * slot)) & 3u);
          elem = src_group[sel];
        } else {
          llvm::Value* sel = builder.CreateTrunc(
              (slot == 0) ? imm_val : builder.CreateLShr(imm_val, llvm::ConstantInt::get(imty, 2u * slot)), i2_ty);
          llvm::Value* v01 = builder.CreateSelect(builder.CreateICmpEQ(sel, llvm::ConstantInt::get(i2_ty, 0)),
                                                  src_group[0], src_group[1]);
          llvm::Value* v23 = builder.CreateSelect(builder.CreateICmpEQ(sel, llvm::ConstantInt::get(i2_ty, 2)),
                                                  src_group[2], src_group[3]);
          elem = builder.CreateSelect(builder.CreateICmpULT(sel, llvm::ConstantInt::get(i2_ty, 2)), v01, v23);
        }
      }
      acc = insert_lane(builder, acc, elem, b * lanes_per_blk + j, lane_bits, ity);
    }
  }
  return acc;
}

llvm::Value* lower_packed_blend_imm(llvm::IRBuilder<>& builder, llvm::Value* src1, llvm::Value* src2,
                                    llvm::Value* imm_val, unsigned lane_bits, bool repeat_per_128, uint32_t out_bytes) {
  if (out_bytes != 16 && out_bytes != 32) return nullptr;
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(src1 ? src1->getType() : nullptr);
  auto* imty = llvm::dyn_cast_or_null<llvm::IntegerType>(imm_val ? imm_val->getType() : nullptr);
  if (!ity || !src2 || src2->getType() != ity || !imty || imty->getBitWidth() < 8u ||
      ity->getBitWidth() != out_bytes * 8u) {
    return nullptr;
  }
  const unsigned total_bits = ity->getBitWidth();
  if (lane_bits == 0 || (total_bits % lane_bits) != 0) return nullptr;
  const unsigned lanes = total_bits / lane_bits;
  const unsigned lanes_per_128 = 128u / lane_bits;
  if (repeat_per_128) {
    if (lanes_per_128 == 0 || lanes_per_128 > 8u) return nullptr;
  } else {
    if (lanes > 8u) return nullptr;
  }

  auto* ci_imm = llvm::dyn_cast<llvm::ConstantInt>(imm_val);
  auto* i1_ty = llvm::Type::getInt1Ty(builder.getContext());
  llvm::Value* acc = nullptr;
  for (unsigned j = 0; j < lanes; ++j) {
    const unsigned bit_idx = repeat_per_128 ? (j % lanes_per_128) : j;
    llvm::Value* lane1 = extract_lane(builder, src1, j, lane_bits);
    llvm::Value* lane2 = extract_lane(builder, src2, j, lane_bits);
    llvm::Value* chosen = nullptr;
    if (ci_imm != nullptr) {
      chosen = ci_imm->getValue()[bit_idx] ? lane2 : lane1;
    } else {
      llvm::Value* shifted =
          (bit_idx == 0) ? imm_val : builder.CreateLShr(imm_val, llvm::ConstantInt::get(imty, bit_idx));
      llvm::Value* bit = builder.CreateTrunc(shifted, i1_ty);
      chosen = builder.CreateSelect(bit, lane2, lane1);
    }
    acc = insert_lane(builder, acc, chosen, j, lane_bits, ity);
  }
  return acc;
}

llvm::Value* lower_packed_blend_var(llvm::IRBuilder<>& builder, llvm::Value* src1, llvm::Value* src2, llvm::Value* mask,
                                    unsigned lane_bits, uint32_t out_bytes) {
  if (out_bytes != 16 && out_bytes != 32) return nullptr;
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(src1 ? src1->getType() : nullptr);
  if (!ity || !src2 || src2->getType() != ity || !mask || mask->getType() != ity ||
      ity->getBitWidth() != out_bytes * 8u) {
    return nullptr;
  }
  const unsigned total_bits = ity->getBitWidth();
  if (lane_bits == 0 || total_bits < lane_bits || (total_bits % lane_bits) != 0) return nullptr;
  const unsigned lanes = total_bits / lane_bits;
  auto* lane_ty = llvm::Type::getIntNTy(builder.getContext(), lane_bits);
  llvm::Value* zero = llvm::ConstantInt::get(lane_ty, 0);
  llvm::Value* acc = nullptr;
  for (unsigned j = 0; j < lanes; ++j) {
    llvm::Value* lane1 = extract_lane(builder, src1, j, lane_bits);
    llvm::Value* lane2 = extract_lane(builder, src2, j, lane_bits);
    llvm::Value* m = extract_lane(builder, mask, j, lane_bits);
    llvm::Value* is_neg = builder.CreateICmpSLT(m, zero);
    llvm::Value* chosen = builder.CreateSelect(is_neg, lane2, lane1);
    acc = insert_lane(builder, acc, chosen, j, lane_bits, ity);
  }
  return acc;
}

}  // namespace

unsigned pure_pcode_userop_arity(llvm::StringRef userop_name) {
  return classify_pure_pcode_userop(userop_name).arity;
}

bool pure_pcode_userop_supports_widths(llvm::StringRef userop_name, llvm::ArrayRef<uint32_t> arg_bytes,
                                       uint32_t out_bytes) {
  if (out_bytes == 0 || out_bytes > 64) return false;
  const PureUseropInfo info = classify_pure_pcode_userop(userop_name);
  if (info.kind == PureUseropKind::None || arg_bytes.size() != info.arity) return false;
  for (uint32_t b : arg_bytes) {
    if (b == 0 || b > 64) return false;
  }

  switch (info.kind) {
    case PureUseropKind::MoveMask: {
      const uint32_t src_sz = arg_bytes[info.arity - 1u];
      const unsigned lb = info.lane_bits / 8u;
      if (lb == 0 || (src_sz % lb) != 0) return false;
      const unsigned lanes = src_sz / lb;
      return lanes > 0 && lanes <= 64u && lanes <= out_bytes * 8u;
    }
    case PureUseropKind::PackedExt: {
      const uint32_t src_sz = arg_bytes[info.arity - 1u];
      const unsigned src_lb = info.lane_bits / 8u;
      const unsigned dst_lb = info.aux_bits / 8u;
      if (src_lb == 0 || dst_lb <= src_lb || (out_bytes % dst_lb) != 0) return false;
      const unsigned out_lanes = out_bytes / dst_lb;
      return src_sz >= out_lanes * src_lb;
    }
    case PureUseropKind::PackedShufImm: {
      const uint32_t src_sz = arg_bytes[info.arity - 2u];
      const uint32_t imm_sz = arg_bytes[info.arity - 1u];
      return (out_bytes == 16 || out_bytes == 32) && src_sz == out_bytes && imm_sz >= 1u;
    }
    case PureUseropKind::PackedBlendImm: {
      if ((out_bytes != 16 && out_bytes != 32) || arg_bytes[0] != out_bytes || arg_bytes[1] != out_bytes ||
          arg_bytes[2] < 1u) {
        return false;
      }
      const unsigned lb = info.lane_bits / 8u;
      if (lb == 0 || (out_bytes % lb) != 0) return false;
      if (info.aux_bits != 0) {
        const unsigned lanes_per_128 = 16u / lb;
        return lanes_per_128 > 0 && lanes_per_128 <= 8u;
      }
      return (out_bytes / lb) <= 8u;
    }
    default:
      break;
  }

  for (uint32_t b : arg_bytes) {
    if (b != out_bytes) return false;
  }
  const unsigned total_bits = out_bytes * 8u;
  switch (info.kind) {
    case PureUseropKind::SwapBytes:
      return true;
    case PureUseropKind::Pshufb:
      return out_bytes == 8 || out_bytes == 16 || out_bytes == 32;
    case PureUseropKind::PackedBlendVar:
      return (out_bytes == 16 || out_bytes == 32) && info.lane_bits != 0 && total_bits >= info.lane_bits &&
             (total_bits % info.lane_bits) == 0;
    case PureUseropKind::PackedAbs1:
    case PureUseropKind::PackedAbs2:
      return info.lane_bits != 0 && total_bits >= info.lane_bits && (total_bits % info.lane_bits) == 0;
    case PureUseropKind::PackedPackSigned:
    case PureUseropKind::PackedPackUnsigned:
    case PureUseropKind::PackedHAdd:
    case PureUseropKind::PackedHSub:
    case PureUseropKind::PackedHAddSatSigned:
    case PureUseropKind::PackedHSubSatSigned:
    case PureUseropKind::PackedUnpackLow:
    case PureUseropKind::PackedUnpackHigh:
      return (out_bytes == 8 || out_bytes == 16 || out_bytes == 32) && info.lane_bits != 0 &&
             (total_bits % info.lane_bits) == 0;
    case PureUseropKind::PackedMulEvenSigned:
    case PureUseropKind::PackedMulEvenUnsigned:
    case PureUseropKind::PackedSadBw:
      return (total_bits % 64u) == 0;
    case PureUseropKind::PackedMaddWd:
      return (total_bits % 32u) == 0;
    case PureUseropKind::PackedMaddUbsw:
      return (total_bits % 16u) == 0;
    case PureUseropKind::None:
      return false;
    default:
      return info.lane_bits != 0 && total_bits >= info.lane_bits && (total_bits % info.lane_bits) == 0;
  }
}

bool is_pure_pcode_userop(llvm::StringRef userop_name) {
  return classify_pure_pcode_userop(userop_name).kind != PureUseropKind::None;
}

llvm::Value* try_lower_pure_pcode_userop(llvm::IRBuilder<>& builder, llvm::StringRef userop_name,
                                         llvm::ArrayRef<llvm::Value*> args, uint32_t out_bytes) {
  if (out_bytes == 0 || out_bytes > 64) return nullptr;
  const PureUseropInfo info = classify_pure_pcode_userop(userop_name);
  if (info.kind == PureUseropKind::None || args.size() != info.arity) return nullptr;
  for (unsigned i = 0; i < info.arity; ++i) {
    if (!args[i] || !llvm::isa<llvm::IntegerType>(args[i]->getType())) return nullptr;
  }

  switch (info.kind) {
    case PureUseropKind::MoveMask:
      return lower_movemask(builder, args[info.arity - 1u], info.lane_bits, out_bytes);
    case PureUseropKind::PackedExt:
      return lower_packed_ext(builder, args[info.arity - 1u], info.lane_bits, info.aux_bits, info.is_signed, out_bytes);
    case PureUseropKind::PackedShufImm:
      return lower_packed_shuf_imm(builder, args[info.arity - 2u], args[info.arity - 1u], info.lane_bits,
                                   static_cast<ShufImmMode>(info.aux_bits), out_bytes);
    case PureUseropKind::PackedBlendImm:
      return lower_packed_blend_imm(builder, args[0], args[1], args[2], info.lane_bits, info.aux_bits != 0, out_bytes);
    default:
      break;
  }

  const unsigned out_bits = out_bytes * 8u;
  for (unsigned i = 0; i < info.arity; ++i) {
    if (llvm::cast<llvm::IntegerType>(args[i]->getType())->getBitWidth() != out_bits) return nullptr;
  }
  switch (info.kind) {
    case PureUseropKind::SwapBytes:
      return lower_swap_bytes(builder, args[0], out_bytes);
    case PureUseropKind::PackedAbs1:
      return lower_packed_abs(builder, args[0], info.lane_bits);
    case PureUseropKind::PackedAbs2:
      return lower_packed_abs(builder, args[1], info.lane_bits);
    case PureUseropKind::Pshufb:
      return lower_pshufb(builder, args[0], args[1], out_bytes);
    case PureUseropKind::PackedBlendVar:
      return lower_packed_blend_var(builder, args[0], args[1], args[2], info.lane_bits, out_bytes);
    case PureUseropKind::None:
      return nullptr;
    default:
      return lower_packed_binary(builder, info, args[0], args[1], out_bytes);
  }
}

bool eval_pure_pcode_userop(llvm::StringRef userop_name, const uint8_t* in0, uint8_t in0_sz, const uint8_t* in1,
                            uint8_t in1_sz, uint8_t* out, uint8_t out_sz, const uint8_t* in2, uint8_t in2_sz) {
  if (out == nullptr || out_sz == 0 || out_sz > 64) return false;
  const PureUseropInfo info = classify_pure_pcode_userop(userop_name);
  if (info.kind == PureUseropKind::None) return false;
  if (in0 == nullptr || in0_sz == 0) return false;
  if (info.arity >= 2 && (in1 == nullptr || in1_sz == 0)) return false;
  if (info.arity >= 3 && (in2 == nullptr || in2_sz == 0)) return false;

  uint8_t tmp[64]{};

  // Width-changing userops (MoveMask, PackedExt, PackedShufImm, PackedBlendImm).
  if (info.kind == PureUseropKind::MoveMask) {
    const uint8_t* src = (info.arity == 1) ? in0 : in1;
    const uint8_t src_sz = (info.arity == 1) ? in0_sz : in1_sz;
    const unsigned lb = info.lane_bits / 8u;
    if (lb == 0 || (src_sz % lb) != 0) return false;
    const unsigned lanes = src_sz / lb;
    if (lanes == 0 || lanes > 64u || lanes > static_cast<unsigned>(out_sz) * 8u) return false;
    uint64_t mask = 0;
    for (unsigned i = 0; i < lanes; ++i) {
      if ((src[(i + 1u) * lb - 1u] & 0x80u) != 0) {
        mask |= (uint64_t{1} << i);
      }
    }
    write_lane_u64(tmp, 0, std::min<unsigned>(out_sz, 8u), mask);
    std::memcpy(out, tmp, out_sz);
    return true;
  }
  if (info.kind == PureUseropKind::PackedExt) {
    const uint8_t* src = (info.arity == 1) ? in0 : in1;
    const uint8_t src_sz = (info.arity == 1) ? in0_sz : in1_sz;
    const unsigned src_lb = info.lane_bits / 8u;
    const unsigned dst_lb = info.aux_bits / 8u;
    if (src_lb == 0 || dst_lb <= src_lb || (out_sz % dst_lb) != 0) return false;
    const unsigned out_lanes = out_sz / dst_lb;
    if (src_sz < out_lanes * src_lb) return false;
    for (unsigned i = 0; i < out_lanes; ++i) {
      const uint64_t sv = read_lane_u64(src, i * src_lb, src_lb);
      const uint64_t dv = info.is_signed ? static_cast<uint64_t>(sext_u64(sv, info.lane_bits)) : sv;
      write_lane_u64(tmp, i * dst_lb, dst_lb, dv);
    }
    std::memcpy(out, tmp, out_sz);
    return true;
  }
  if (info.kind == PureUseropKind::PackedShufImm) {
    const uint8_t* src = (info.arity == 2) ? in0 : in1;
    const uint8_t src_sz = (info.arity == 2) ? in0_sz : in1_sz;
    const uint8_t* imm = (info.arity == 2) ? in1 : in2;
    if (src_sz != out_sz || (out_sz != 16 && out_sz != 32)) return false;
    const unsigned lb = info.lane_bits / 8u;
    const unsigned num_blks = out_sz / 16u;
    const unsigned lanes_per_blk = 16u / lb;
    const auto mode = static_cast<ShufImmMode>(info.aux_bits);
    const unsigned shuf_base = (mode == ShufImmMode::HighWords) ? 4u : 0u;
    const unsigned shuf_end = shuf_base + 4u;
    const uint8_t imm8 = imm[0];
    for (unsigned b = 0; b < num_blks; ++b) {
      for (unsigned j = 0; j < lanes_per_blk; ++j) {
        unsigned src_idx = j;
        if (j >= shuf_base && j < shuf_end) {
          src_idx = shuf_base + ((imm8 >> (2u * (j - shuf_base))) & 3u);
        }
        std::memcpy(tmp + (b * lanes_per_blk + j) * lb, src + (b * lanes_per_blk + src_idx) * lb, lb);
      }
    }
    std::memcpy(out, tmp, out_sz);
    return true;
  }
  if (info.kind == PureUseropKind::PackedBlendImm) {
    if (in0_sz != out_sz || in1_sz != out_sz || (out_sz != 16 && out_sz != 32)) return false;
    const unsigned lb = info.lane_bits / 8u;
    if (lb == 0 || (out_sz % lb) != 0) return false;
    const unsigned lanes = out_sz / lb;
    const unsigned lanes_per_128 = 16u / lb;
    const bool repeat_per_128 = (info.aux_bits != 0);
    if (repeat_per_128) {
      if (lanes_per_128 == 0 || lanes_per_128 > 8u) return false;
    } else {
      if (lanes > 8u) return false;
    }
    const uint8_t imm8 = in2[0];
    for (unsigned j = 0; j < lanes; ++j) {
      const unsigned bit_idx = repeat_per_128 ? (j % lanes_per_128) : j;
      const uint8_t* src = ((imm8 >> bit_idx) & 1u) != 0 ? in1 : in0;
      write_lane_u64(tmp, j * lb, lb, read_lane_u64(src, j * lb, lb));
    }
    std::memcpy(out, tmp, out_sz);
    return true;
  }

  // Same-width ops.
  if (in0_sz != out_sz) return false;
  if (info.arity >= 2 && in1_sz != out_sz) return false;
  if (info.arity >= 3 && in2_sz != out_sz) return false;

  const unsigned lb = info.lane_bits / 8u;

  switch (info.kind) {
    case PureUseropKind::SwapBytes: {
      for (uint8_t bi = 0; bi < out_sz; ++bi) {
        tmp[bi] = in0[out_sz - 1u - bi];
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedAdd:
    case PureUseropKind::PackedSub:
    case PureUseropKind::PackedSatAddSigned:
    case PureUseropKind::PackedSatAddUnsigned:
    case PureUseropKind::PackedSatSubSigned:
    case PureUseropKind::PackedSatSubUnsigned:
    case PureUseropKind::PackedAvg:
    case PureUseropKind::PackedMinSigned:
    case PureUseropKind::PackedMinUnsigned:
    case PureUseropKind::PackedMaxSigned:
    case PureUseropKind::PackedMaxUnsigned:
    case PureUseropKind::PackedCmpEq:
    case PureUseropKind::PackedCmpGtSigned:
    case PureUseropKind::PackedMulLow:
    case PureUseropKind::PackedMulHighSigned:
    case PureUseropKind::PackedMulHighUnsigned:
    case PureUseropKind::PackedMulHighRoundSigned:
    case PureUseropKind::PackedSign: {
      if (lb == 0 || (out_sz % lb) != 0) return false;
      for (unsigned off = 0; off < out_sz; off += lb) {
        const uint64_t a = read_lane_u64(in0, off, lb);
        const uint64_t b = read_lane_u64(in1, off, lb);
        uint64_t r = 0;
        switch (info.kind) {
          case PureUseropKind::PackedAdd:
            r = a + b;
            break;
          case PureUseropKind::PackedSub:
            r = a - b;
            break;
          case PureUseropKind::PackedSatAddSigned:
            r = clamp_s_to_s(sext_u64(a, info.lane_bits) + sext_u64(b, info.lane_bits), info.lane_bits);
            break;
          case PureUseropKind::PackedSatSubSigned:
            r = clamp_s_to_s(sext_u64(a, info.lane_bits) - sext_u64(b, info.lane_bits), info.lane_bits);
            break;
          case PureUseropKind::PackedSatAddUnsigned: {
            const uint64_t umax = (uint64_t{1} << info.lane_bits) - 1u;
            const uint64_t sum = a + b;
            r = (sum > umax) ? umax : sum;
            break;
          }
          case PureUseropKind::PackedSatSubUnsigned:
            r = (a > b) ? (a - b) : 0u;
            break;
          case PureUseropKind::PackedAvg:
            r = (a + b + 1u) >> 1u;
            break;
          case PureUseropKind::PackedMinSigned:
            r = (sext_u64(a, info.lane_bits) < sext_u64(b, info.lane_bits)) ? a : b;
            break;
          case PureUseropKind::PackedMinUnsigned:
            r = (a < b) ? a : b;
            break;
          case PureUseropKind::PackedMaxSigned:
            r = (sext_u64(a, info.lane_bits) > sext_u64(b, info.lane_bits)) ? a : b;
            break;
          case PureUseropKind::PackedMaxUnsigned:
            r = (a > b) ? a : b;
            break;
          case PureUseropKind::PackedCmpEq:
            r = (a == b) ? ~uint64_t{0} : 0u;
            break;
          case PureUseropKind::PackedCmpGtSigned:
            r = (sext_u64(a, info.lane_bits) > sext_u64(b, info.lane_bits)) ? ~uint64_t{0} : 0u;
            break;
          case PureUseropKind::PackedMulLow:
            r = a * b;
            break;
          case PureUseropKind::PackedMulHighSigned: {
            const int32_t prod = static_cast<int32_t>(sext_u64(a, 16)) * static_cast<int32_t>(sext_u64(b, 16));
            r = static_cast<uint32_t>(prod) >> 16u;
            break;
          }
          case PureUseropKind::PackedMulHighUnsigned:
            r = (static_cast<uint32_t>(a) * static_cast<uint32_t>(b)) >> 16u;
            break;
          case PureUseropKind::PackedMulHighRoundSigned: {
            const int32_t prod = static_cast<int32_t>(sext_u64(a, 16)) * static_cast<int32_t>(sext_u64(b, 16));
            const int32_t shifted = (prod >> 14) + 1;
            r = (static_cast<uint32_t>(shifted) >> 1u) & 0xFFFFu;
            break;
          }
          case PureUseropKind::PackedSign: {
            const int64_t sb = sext_u64(b, info.lane_bits);
            r = (sb < 0) ? (uint64_t{0} - a) : ((sb == 0) ? 0u : a);
            break;
          }
          default:
            return false;
        }
        write_lane_u64(tmp, off, lb, r);
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedPackSigned:
    case PureUseropKind::PackedPackUnsigned: {
      if (out_sz != 8 && out_sz != 16 && out_sz != 32) return false;
      const unsigned blk_bytes = (out_sz == 32) ? 16u : out_sz;
      const unsigned num_blks = out_sz / blk_bytes;
      const unsigned src_lanes_per_blk = blk_bytes / lb;
      const unsigned dst_lb = info.aux_bits / 8u;
      const bool dst_signed = (info.kind == PureUseropKind::PackedPackSigned);
      for (unsigned b = 0; b < num_blks; ++b) {
        for (unsigned half = 0; half < 2u; ++half) {
          const uint8_t* src_vec = (half == 0) ? in0 : in1;
          for (unsigned i = 0; i < src_lanes_per_blk; ++i) {
            const int64_t sv = sext_u64(read_lane_u64(src_vec, b * blk_bytes + i * lb, lb), info.lane_bits);
            const uint64_t dv = dst_signed ? clamp_s_to_s(sv, info.aux_bits) : clamp_s_to_u(sv, info.aux_bits);
            const unsigned dst_off = b * blk_bytes + (half * src_lanes_per_blk + i) * dst_lb;
            write_lane_u64(tmp, dst_off, dst_lb, dv);
          }
        }
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedMulEvenSigned:
    case PureUseropKind::PackedMulEvenUnsigned: {
      if ((out_sz % 8u) != 0) return false;
      const bool is_s = (info.kind == PureUseropKind::PackedMulEvenSigned);
      for (unsigned off = 0; off < out_sz; off += 8u) {
        const uint64_t a = read_lane_u64(in0, off, 4u);
        const uint64_t b = read_lane_u64(in1, off, 4u);
        const uint64_t prod = is_s ? static_cast<uint64_t>(sext_u64(a, 32) * sext_u64(b, 32)) : (a * b);
        write_lane_u64(tmp, off, 8u, prod);
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedMaddWd: {
      if ((out_sz % 4u) != 0) return false;
      for (unsigned off = 0; off < out_sz; off += 4u) {
        const int32_t a0 = static_cast<int32_t>(sext_u64(read_lane_u64(in0, off, 2u), 16));
        const int32_t b0 = static_cast<int32_t>(sext_u64(read_lane_u64(in1, off, 2u), 16));
        const int32_t a1 = static_cast<int32_t>(sext_u64(read_lane_u64(in0, off + 2u, 2u), 16));
        const int32_t b1 = static_cast<int32_t>(sext_u64(read_lane_u64(in1, off + 2u, 2u), 16));
        const uint32_t sum = static_cast<uint32_t>(static_cast<int64_t>(a0) * b0 + static_cast<int64_t>(a1) * b1);
        write_lane_u64(tmp, off, 4u, sum);
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedMaddUbsw: {
      if ((out_sz % 2u) != 0) return false;
      for (unsigned off = 0; off < out_sz; off += 2u) {
        const int64_t p0 = static_cast<int64_t>(in0[off]) * static_cast<int64_t>(static_cast<int8_t>(in1[off]));
        const int64_t p1 =
            static_cast<int64_t>(in0[off + 1u]) * static_cast<int64_t>(static_cast<int8_t>(in1[off + 1u]));
        write_lane_u64(tmp, off, 2u, clamp_s_to_s(p0 + p1, 16u));
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedSadBw: {
      if ((out_sz % 8u) != 0) return false;
      for (unsigned off = 0; off < out_sz; off += 8u) {
        uint64_t sum = 0;
        for (unsigned j = 0; j < 8u; ++j) {
          const uint8_t a = in0[off + j];
          const uint8_t b = in1[off + j];
          sum += (a >= b) ? static_cast<uint64_t>(a - b) : static_cast<uint64_t>(b - a);
        }
        write_lane_u64(tmp, off, 8u, sum);
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedHAdd:
    case PureUseropKind::PackedHSub:
    case PureUseropKind::PackedHAddSatSigned:
    case PureUseropKind::PackedHSubSatSigned: {
      if (out_sz != 8 && out_sz != 16 && out_sz != 32) return false;
      const unsigned blk_bytes = (out_sz == 32) ? 16u : out_sz;
      const unsigned num_blks = out_sz / blk_bytes;
      const unsigned lanes_per_blk = blk_bytes / lb;
      const unsigned half_lanes = lanes_per_blk / 2u;
      const bool is_sub = (info.kind == PureUseropKind::PackedHSub || info.kind == PureUseropKind::PackedHSubSatSigned);
      const bool is_sat =
          (info.kind == PureUseropKind::PackedHAddSatSigned || info.kind == PureUseropKind::PackedHSubSatSigned);
      for (unsigned b = 0; b < num_blks; ++b) {
        for (unsigned half = 0; half < 2u; ++half) {
          const uint8_t* src_vec = (half == 0) ? in0 : in1;
          for (unsigned i = 0; i < half_lanes; ++i) {
            const uint64_t e0 = read_lane_u64(src_vec, b * blk_bytes + (2u * i) * lb, lb);
            const uint64_t e1 = read_lane_u64(src_vec, b * blk_bytes + (2u * i + 1u) * lb, lb);
            uint64_t r = 0;
            if (is_sat) {
              const int64_t s0 = sext_u64(e0, info.lane_bits);
              const int64_t s1 = sext_u64(e1, info.lane_bits);
              r = clamp_s_to_s(is_sub ? (s0 - s1) : (s0 + s1), info.lane_bits);
            } else {
              r = is_sub ? (e0 - e1) : (e0 + e1);
            }
            write_lane_u64(tmp, b * blk_bytes + (half * half_lanes + i) * lb, lb, r);
          }
        }
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedUnpackLow:
    case PureUseropKind::PackedUnpackHigh: {
      if (out_sz != 8 && out_sz != 16 && out_sz != 32) return false;
      const unsigned blk_bytes = (out_sz == 32) ? 16u : out_sz;
      const unsigned num_blks = out_sz / blk_bytes;
      const unsigned lanes_per_blk = blk_bytes / lb;
      const unsigned half_lanes = lanes_per_blk / 2u;
      const unsigned base_off = (info.kind == PureUseropKind::PackedUnpackHigh) ? half_lanes : 0u;
      for (unsigned b = 0; b < num_blks; ++b) {
        for (unsigned i = 0; i < half_lanes; ++i) {
          const unsigned soff = b * blk_bytes + (base_off + i) * lb;
          std::memcpy(tmp + b * blk_bytes + (2u * i) * lb, in0 + soff, lb);
          std::memcpy(tmp + b * blk_bytes + (2u * i + 1u) * lb, in1 + soff, lb);
        }
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedAbs1:
    case PureUseropKind::PackedAbs2: {
      const uint8_t* src = (info.kind == PureUseropKind::PackedAbs1) ? in0 : in1;
      if (lb == 0 || (out_sz % lb) != 0) return false;
      for (unsigned off = 0; off < out_sz; off += lb) {
        const uint64_t u = read_lane_u64(src, off, lb);
        const int64_t s = sext_u64(u, info.lane_bits);
        write_lane_u64(tmp, off, lb, (s < 0) ? (uint64_t{0} - u) : u);
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::Pshufb: {
      if (out_sz != 8 && out_sz != 16 && out_sz != 32) return false;
      const uint8_t lane_bytes = (out_sz == 8) ? 8u : 16u;
      const uint8_t mask = lane_bytes - 1u;
      for (uint8_t base = 0; base < out_sz; base += lane_bytes) {
        for (uint8_t bi = 0; bi < lane_bytes; ++bi) {
          const uint8_t ctrl = in1[base + bi];
          tmp[base + bi] = (ctrl & 0x80u) ? 0u : in0[base + (ctrl & mask)];
        }
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedBlendVar: {
      if (out_sz != 16 && out_sz != 32) return false;
      if (lb == 0 || (out_sz % lb) != 0) return false;
      const unsigned lanes = out_sz / lb;
      for (unsigned j = 0; j < lanes; ++j) {
        const bool take_src2 = (in2[(j + 1u) * lb - 1u] & 0x80u) != 0;
        const uint8_t* src = take_src2 ? in1 : in0;
        write_lane_u64(tmp, j * lb, lb, read_lane_u64(src, j * lb, lb));
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::None:
      return false;
    default:
      return false;
  }
  return false;
}

}  // namespace karyo
