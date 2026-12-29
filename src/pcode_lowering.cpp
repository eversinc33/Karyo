#include <karyo/intrinsics.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/APSInt.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/Support/MathExtras.h>

#include <opcodes.hh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace karyo {

SpecialInsnKind classify_special_insn(const InstructionInfo& di) {
  if (di.mnemonic == "int3" || di.mnemonic == "ud2" || di.mnemonic == "hlt") {
    return SpecialInsnKind::Trap;
  }
  if (di.mnemonic == "int" && di.operands.size() == 1 && di.operands[0].type == "imm" && di.operands[0].imm == 0x29) {
    return SpecialInsnKind::FastFail;
  }
  if (di.mnemonic == "cpuid") return SpecialInsnKind::Cpuid;
  if (di.mnemonic == "rdtsc") return SpecialInsnKind::Rdtsc;
  if (di.mnemonic == "rdtscp") return SpecialInsnKind::Rdtscp;
  if (di.mnemonic == "mfence") return SpecialInsnKind::Mfence;
  if (di.mnemonic == "lfence") return SpecialInsnKind::Lfence;
  if (di.mnemonic == "sfence") return SpecialInsnKind::Sfence;
  if (di.mnemonic == "endbr64" || di.mnemonic == "endbr32" || di.mnemonic == "incsspq" || di.mnemonic == "incsspd") {
    return SpecialInsnKind::ShadowStackNoop;
  }
  return SpecialInsnKind::None;
}

bool is_benign_pcode_userop(llvm::StringRef userop_name) {
  return userop_name == "PAUSE";
}

bool try_lower_pcode_fence_userop(llvm::IRBuilder<>& builder, llvm::StringRef userop_name) {
  if (userop_name == "MFENCE") {
    builder.CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
    return true;
  }
  if (userop_name == "LFENCE") {
    builder.CreateFence(llvm::AtomicOrdering::Acquire);
    return true;
  }
  if (userop_name == "SFENCE") {
    builder.CreateFence(llvm::AtomicOrdering::Release);
    return true;
  }
  return false;
}

bool is_fastfail_pcode_userop(llvm::StringRef userop_name, const PCodeOp& op) {
  return userop_name == "swi" && op.inputs.size() >= 2 && op.inputs[1].space == VarnodeSpace::Const &&
         op.inputs[1].offset == 0x29;
}

namespace {

enum class PureUseropKind : uint8_t {
  None = 0,
  SwapBytes,
  PackedMulLow,
  PackedMulHighSigned,
  PackedMulHighUnsigned,
  PackedAbs1,  // unary (src)
  PackedAbs2,  // binary (dst_ignored, src)
  Pshufb,
};

struct PureUseropInfo {
  PureUseropKind kind = PureUseropKind::None;
  unsigned arity = 0;
  unsigned lane_bits = 0;
};

PureUseropInfo classify_pure_pcode_userop(llvm::StringRef userop_name) {
  if (userop_name == "swap_bytes" || userop_name == "bswap" || userop_name == "BSWAP") {
    return {PureUseropKind::SwapBytes, 1, 0};
  }
  if (userop_name == "pmulld" || userop_name == "pmulld_avx" || userop_name == "pmulld_avx2" ||
      userop_name == "vpmulld_avx" || userop_name == "vpmulld_avx2") {
    return {PureUseropKind::PackedMulLow, 2, 32};
  }
  if (userop_name == "pmullw" || userop_name == "pmullw_avx" || userop_name == "pmullw_avx2" ||
      userop_name == "vpmullw_avx" || userop_name == "vpmullw_avx2") {
    return {PureUseropKind::PackedMulLow, 2, 16};
  }
  if (userop_name == "pmulhw" || userop_name == "pmulhw_avx" || userop_name == "pmulhw_avx2" ||
      userop_name == "vpmulhw_avx" || userop_name == "vpmulhw_avx2") {
    return {PureUseropKind::PackedMulHighSigned, 2, 16};
  }
  if (userop_name == "pmulhuw" || userop_name == "pmulhuw_avx" || userop_name == "pmulhuw_avx2" ||
      userop_name == "vpmulhuw_avx" || userop_name == "vpmulhuw_avx2") {
    return {PureUseropKind::PackedMulHighUnsigned, 2, 16};
  }
  if (userop_name == "pabsb") return {PureUseropKind::PackedAbs2, 2, 8};
  if (userop_name == "pabsw") return {PureUseropKind::PackedAbs2, 2, 16};
  if (userop_name == "pabsd") return {PureUseropKind::PackedAbs2, 2, 32};
  if (userop_name == "vpabsb_avx" || userop_name == "vpabsb_avx2") return {PureUseropKind::PackedAbs1, 1, 8};
  if (userop_name == "vpabsw_avx" || userop_name == "vpabsw_avx2") return {PureUseropKind::PackedAbs1, 1, 16};
  if (userop_name == "vpabsd_avx" || userop_name == "vpabsd_avx2") return {PureUseropKind::PackedAbs1, 1, 32};
  if (userop_name == "pshufb" || userop_name == "vpshufb_avx" || userop_name == "vpshufb_avx2") {
    return {PureUseropKind::Pshufb, 2, 8};
  }
  return {};
}

llvm::Value* lower_swap_bytes(llvm::IRBuilder<>& builder, llvm::Value* val, uint32_t out_bytes) {
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(val ? val->getType() : nullptr);
  if (!ity || out_bytes == 0 || ity->getBitWidth() != out_bytes * 8u) return nullptr;
  if (out_bytes == 1) return val;
  if ((out_bytes == 2 || out_bytes == 4 || out_bytes == 8) && builder.GetInsertBlock() &&
      builder.GetInsertBlock()->getModule()) {
    llvm::Function* fn =
        llvm::Intrinsic::getDeclaration(builder.GetInsertBlock()->getModule(), llvm::Intrinsic::bswap, {ity});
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

llvm::Value* lower_packed_int_mul(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs, unsigned lane_bits,
                                  bool high_half, bool is_signed) {
  auto* ity = llvm::dyn_cast_or_null<llvm::IntegerType>(lhs ? lhs->getType() : nullptr);
  if (!ity || !rhs || rhs->getType() != ity) return nullptr;
  const unsigned total_bits = ity->getBitWidth();
  if (lane_bits == 0 || total_bits < lane_bits || (total_bits % lane_bits) != 0) return nullptr;
  const unsigned lanes = total_bits / lane_bits;
  auto* lane_ty = llvm::Type::getIntNTy(builder.getContext(), lane_bits);
  auto* wide_ty = high_half ? llvm::Type::getIntNTy(builder.getContext(), lane_bits * 2u) : lane_ty;
  llvm::Value* acc = nullptr;
  for (unsigned i = 0; i < lanes; ++i) {
    const unsigned shift = i * lane_bits;
    llvm::Value* a = (shift == 0) ? lhs : builder.CreateLShr(lhs, llvm::ConstantInt::get(ity, shift));
    llvm::Value* b = (shift == 0) ? rhs : builder.CreateLShr(rhs, llvm::ConstantInt::get(ity, shift));
    llvm::Value* la = builder.CreateTrunc(a, lane_ty);
    llvm::Value* lb = builder.CreateTrunc(b, lane_ty);
    llvm::Value* lane_res = nullptr;
    if (high_half) {
      llvm::Value* wa = is_signed ? builder.CreateSExt(la, wide_ty) : builder.CreateZExt(la, wide_ty);
      llvm::Value* wb = is_signed ? builder.CreateSExt(lb, wide_ty) : builder.CreateZExt(lb, wide_ty);
      llvm::Value* prod = builder.CreateMul(wa, wb);
      lane_res = builder.CreateTrunc(builder.CreateLShr(prod, llvm::ConstantInt::get(wide_ty, lane_bits)), lane_ty);
    } else {
      lane_res = builder.CreateMul(la, lb);
    }
    llvm::Value* ext = builder.CreateZExt(lane_res, ity);
    llvm::Value* placed = (shift == 0) ? ext : builder.CreateShl(ext, llvm::ConstantInt::get(ity, shift));
    acc = acc ? builder.CreateOr(acc, placed) : placed;
  }
  return acc;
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
    const unsigned shift = i * lane_bits;
    llvm::Value* v = (shift == 0) ? src : builder.CreateLShr(src, llvm::ConstantInt::get(ity, shift));
    llvm::Value* lane = builder.CreateTrunc(v, lane_ty);
    llvm::Value* is_neg = builder.CreateICmpSLT(lane, zero);
    llvm::Value* abs_lane = builder.CreateSelect(is_neg, builder.CreateSub(zero, lane), lane);
    llvm::Value* ext = builder.CreateZExt(abs_lane, ity);
    llvm::Value* placed = (shift == 0) ? ext : builder.CreateShl(ext, llvm::ConstantInt::get(ity, shift));
    acc = acc ? builder.CreateOr(acc, placed) : placed;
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
    const uint32_t lane_bit_off = l * lane_bytes * 8u;
    llvm::Value* src_lane_wide =
        (lane_bit_off == 0) ? src : builder.CreateLShr(src, llvm::ConstantInt::get(ity, lane_bit_off));
    llvm::Value* src_lane = builder.CreateTrunc(src_lane_wide, lane_ty);
    for (uint32_t b = 0; b < lane_bytes; ++b) {
      const uint32_t out_byte_idx = l * lane_bytes + b;
      const uint32_t bit_pos = out_byte_idx * 8u;
      llvm::Value* c_shifted = (bit_pos == 0) ? ctrl : builder.CreateLShr(ctrl, llvm::ConstantInt::get(ity, bit_pos));
      llvm::Value* c_byte = builder.CreateTrunc(c_shifted, i8_ty);
      llvm::Value* is_zero = builder.CreateICmpSLT(c_byte, zero_i8);
      llvm::Value* idx = builder.CreateAnd(c_byte, llvm::ConstantInt::get(i8_ty, lane_mask));
      llvm::Value* sh_amt = builder.CreateShl(builder.CreateZExt(idx, lane_ty), llvm::ConstantInt::get(lane_ty, 3));
      llvm::Value* picked = builder.CreateTrunc(builder.CreateLShr(src_lane, sh_amt), i8_ty);
      llvm::Value* byte_res = builder.CreateSelect(is_zero, zero_i8, picked);
      llvm::Value* ext = builder.CreateZExt(byte_res, ity);
      llvm::Value* placed = (bit_pos == 0) ? ext : builder.CreateShl(ext, llvm::ConstantInt::get(ity, bit_pos));
      acc = acc ? builder.CreateOr(acc, placed) : placed;
    }
  }
  return acc;
}

const llvm::fltSemantics* ieee_fp_semantics(uint8_t sz_bytes) {
  if (sz_bytes == 4) return &llvm::APFloat::IEEEsingle();
  if (sz_bytes == 8) return &llvm::APFloat::IEEEdouble();
  if (sz_bytes == 10) return &llvm::APFloat::x87DoubleExtended();
  return nullptr;
}

llvm::APInt load_le_apint(const uint8_t* p, uint8_t sz_bytes) {
  const unsigned bits = static_cast<unsigned>(sz_bytes) * 8u;
  uint64_t words[8]{};
  const unsigned num_words = (static_cast<unsigned>(sz_bytes) + 7u) / 8u;
  std::memcpy(words, p, sz_bytes);
  return llvm::APInt(bits, llvm::ArrayRef<uint64_t>(words, num_words));
}

void store_le_apint(const llvm::APInt& v, uint8_t* out, uint8_t sz_bytes) {
  std::memset(out, 0, sz_bytes);
  const uint64_t* raw = v.getRawData();
  const size_t avail = static_cast<size_t>(v.getNumWords()) * sizeof(uint64_t);
  std::memcpy(out, raw, std::min<size_t>(sz_bytes, avail));
}

bool load_apfloat(const uint8_t* p, uint8_t sz_bytes, llvm::APFloat& out) {
  const llvm::fltSemantics* sem = ieee_fp_semantics(sz_bytes);
  if (!sem || p == nullptr) return false;
  out = llvm::APFloat(*sem, load_le_apint(p, sz_bytes));
  return true;
}

void store_apfloat(const llvm::APFloat& v, uint8_t* out, uint8_t sz_bytes) {
  store_le_apint(v.bitcastToAPInt(), out, sz_bytes);
}

}  // namespace

unsigned pure_pcode_userop_arity(llvm::StringRef userop_name) {
  return classify_pure_pcode_userop(userop_name).arity;
}

bool is_boolean_pcode_op(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_EQUAL:
    case ghidra::CPUI_INT_NOTEQUAL:
    case ghidra::CPUI_INT_LESS:
    case ghidra::CPUI_INT_LESSEQUAL:
    case ghidra::CPUI_INT_SLESS:
    case ghidra::CPUI_INT_SLESSEQUAL:
    case ghidra::CPUI_INT_CARRY:
    case ghidra::CPUI_INT_SCARRY:
    case ghidra::CPUI_INT_SBORROW:
    case ghidra::CPUI_BOOL_NEGATE:
    case ghidra::CPUI_BOOL_AND:
    case ghidra::CPUI_BOOL_OR:
    case ghidra::CPUI_BOOL_XOR:
    case ghidra::CPUI_FLOAT_EQUAL:
    case ghidra::CPUI_FLOAT_NOTEQUAL:
    case ghidra::CPUI_FLOAT_LESS:
    case ghidra::CPUI_FLOAT_LESSEQUAL:
    case ghidra::CPUI_FLOAT_NAN:
      return true;
    default:
      return false;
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
  const unsigned out_bits = out_bytes * 8u;
  for (unsigned i = 0; i < info.arity; ++i) {
    auto* ai = llvm::dyn_cast_or_null<llvm::IntegerType>(args[i] ? args[i]->getType() : nullptr);
    if (!ai || ai->getBitWidth() != out_bits) return nullptr;
  }
  switch (info.kind) {
    case PureUseropKind::SwapBytes:
      return lower_swap_bytes(builder, args[0], out_bytes);
    case PureUseropKind::PackedMulLow:
      return lower_packed_int_mul(builder, args[0], args[1], info.lane_bits, /*high_half=*/false, /*is_signed=*/false);
    case PureUseropKind::PackedMulHighSigned:
      return lower_packed_int_mul(builder, args[0], args[1], info.lane_bits, /*high_half=*/true, /*is_signed=*/true);
    case PureUseropKind::PackedMulHighUnsigned:
      return lower_packed_int_mul(builder, args[0], args[1], info.lane_bits, /*high_half=*/true, /*is_signed=*/false);
    case PureUseropKind::PackedAbs1:
      return lower_packed_abs(builder, args[0], info.lane_bits);
    case PureUseropKind::PackedAbs2:
      return lower_packed_abs(builder, args[1], info.lane_bits);
    case PureUseropKind::Pshufb:
      return lower_pshufb(builder, args[0], args[1], out_bytes);
    case PureUseropKind::None:
      return nullptr;
  }
  return nullptr;
}

bool eval_pure_pcode_userop(llvm::StringRef userop_name, const uint8_t* in0, uint8_t in0_sz, const uint8_t* in1,
                            uint8_t in1_sz, uint8_t* out, uint8_t out_sz) {
  if (out == nullptr || out_sz == 0 || out_sz > 64) return false;
  const PureUseropInfo info = classify_pure_pcode_userop(userop_name);
  if (info.kind == PureUseropKind::None) return false;
  if (in0 == nullptr || in0_sz != out_sz) return false;
  if (info.arity == 2 && (in1 == nullptr || in1_sz != out_sz)) return false;

  switch (info.kind) {
    case PureUseropKind::SwapBytes: {
      uint8_t tmp[64]{};
      for (uint8_t bi = 0; bi < out_sz; ++bi) {
        tmp[bi] = in0[out_sz - 1u - bi];
      }
      std::memcpy(out, tmp, out_sz);
      return true;
    }
    case PureUseropKind::PackedMulLow: {
      const uint8_t lb = static_cast<uint8_t>(info.lane_bits / 8u);
      if (lb == 0 || (out_sz % lb) != 0) return false;
      for (uint8_t off = 0; off < out_sz; off += lb) {
        uint64_t a = 0;
        uint64_t b = 0;
        std::memcpy(&a, in0 + off, lb);
        std::memcpy(&b, in1 + off, lb);
        const uint64_t p = a * b;
        std::memcpy(out + off, &p, lb);
      }
      return true;
    }
    case PureUseropKind::PackedMulHighSigned:
    case PureUseropKind::PackedMulHighUnsigned: {
      if (info.lane_bits != 16 || (out_sz % 2u) != 0) return false;
      const bool is_signed = (info.kind == PureUseropKind::PackedMulHighSigned);
      for (uint8_t off = 0; off < out_sz; off += 2u) {
        uint16_t a_u = 0;
        uint16_t b_u = 0;
        std::memcpy(&a_u, in0 + off, 2);
        std::memcpy(&b_u, in1 + off, 2);
        uint16_t hi = 0;
        if (is_signed) {
          const int32_t prod =
              static_cast<int32_t>(static_cast<int16_t>(a_u)) * static_cast<int32_t>(static_cast<int16_t>(b_u));
          hi = static_cast<uint16_t>(static_cast<uint32_t>(prod) >> 16u);
        } else {
          const uint32_t prod = static_cast<uint32_t>(a_u) * static_cast<uint32_t>(b_u);
          hi = static_cast<uint16_t>(prod >> 16u);
        }
        std::memcpy(out + off, &hi, 2);
      }
      return true;
    }
    case PureUseropKind::PackedAbs1:
    case PureUseropKind::PackedAbs2: {
      const uint8_t* src = (info.kind == PureUseropKind::PackedAbs1) ? in0 : in1;
      const uint8_t lb = static_cast<uint8_t>(info.lane_bits / 8u);
      if (lb == 0 || (out_sz % lb) != 0) return false;
      for (uint8_t off = 0; off < out_sz; off += lb) {
        if (lb == 1) {
          const int8_t v = static_cast<int8_t>(src[off]);
          out[off] = static_cast<uint8_t>(v < 0 ? static_cast<uint8_t>(0u - static_cast<uint8_t>(v))
                                                : static_cast<uint8_t>(v));
        } else if (lb == 2) {
          int16_t v = 0;
          std::memcpy(&v, src + off, 2);
          const uint16_t r = (v < 0) ? static_cast<uint16_t>(0u - static_cast<uint16_t>(v)) : static_cast<uint16_t>(v);
          std::memcpy(out + off, &r, 2);
        } else if (lb == 4) {
          int32_t v = 0;
          std::memcpy(&v, src + off, 4);
          const uint32_t r = (v < 0) ? static_cast<uint32_t>(0u - static_cast<uint32_t>(v)) : static_cast<uint32_t>(v);
          std::memcpy(out + off, &r, 4);
        } else {
          return false;
        }
      }
      return true;
    }
    case PureUseropKind::Pshufb: {
      if (out_sz != 8 && out_sz != 16 && out_sz != 32) return false;
      uint8_t tmp[32]{};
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
    case PureUseropKind::None:
      return false;
  }
  return false;
}

bool eval_pure_pcode_float_op(uint32_t opcode, const uint8_t* in0, uint8_t in0_sz, const uint8_t* in1, uint8_t in1_sz,
                              uint8_t* out, uint8_t out_sz) {
  if (in0 == nullptr || out == nullptr || in0_sz == 0 || out_sz == 0) return false;
  const auto opc = static_cast<ghidra::OpCode>(opcode);

  switch (opc) {
    case ghidra::CPUI_FLOAT_INT2FLOAT: {
      const llvm::fltSemantics* dst_sem = ieee_fp_semantics(out_sz);
      if (!dst_sem || in0_sz > 64) return false;
      const llvm::APInt si = load_le_apint(in0, in0_sz);
      llvm::APFloat dst(*dst_sem);
      dst.convertFromAPInt(si, /*IsSigned=*/true, llvm::APFloat::rmNearestTiesToEven);
      store_apfloat(dst, out, out_sz);
      return true;
    }
    case ghidra::CPUI_FLOAT_FLOAT2FLOAT: {
      llvm::APFloat a(0.0);
      const llvm::fltSemantics* dst_sem = ieee_fp_semantics(out_sz);
      if (!dst_sem || !load_apfloat(in0, in0_sz, a)) return false;
      bool loses_info = false;
      a.convert(*dst_sem, llvm::APFloat::rmNearestTiesToEven, &loses_info);
      store_apfloat(a, out, out_sz);
      return true;
    }
    case ghidra::CPUI_FLOAT_TRUNC: {
      llvm::APFloat a(0.0);
      const llvm::fltSemantics* src_sem = ieee_fp_semantics(in0_sz);
      if (!src_sem || !load_apfloat(in0, in0_sz, a) || out_sz > 8) return false;
      const unsigned obits = static_cast<unsigned>(out_sz) * 8u;
      const llvm::APInt min_i = llvm::APInt::getSignedMinValue(obits);
      llvm::APFloat min_f(*src_sem);
      min_f.convertFromAPInt(min_i, /*IsSigned=*/true, llvm::APFloat::rmNearestTiesToEven);
      llvm::APFloat max_excl_f = min_f;
      max_excl_f.changeSign();
      llvm::APInt res_i = min_i;
      if (a.isFinite() && a.compare(min_f) == llvm::APFloat::cmpGreaterThan &&
          a.compare(max_excl_f) == llvm::APFloat::cmpLessThan) {
        bool is_exact = false;
        llvm::APSInt out_aps(obits, /*isUnsigned=*/false);
        const auto status = a.convertToInteger(out_aps, llvm::APFloat::rmTowardZero, &is_exact);
        if ((status & llvm::APFloat::opInvalidOp) == 0) {
          res_i = out_aps;
        }
      }
      store_le_apint(res_i, out, out_sz);
      return true;
    }
    case ghidra::CPUI_FLOAT_CEIL:
    case ghidra::CPUI_FLOAT_FLOOR:
    case ghidra::CPUI_FLOAT_ROUND:
    case ghidra::CPUI_FLOAT_NEG:
    case ghidra::CPUI_FLOAT_ABS: {
      if (in0_sz != out_sz) return false;
      llvm::APFloat a(0.0);
      if (!load_apfloat(in0, in0_sz, a)) return false;
      if (opc == ghidra::CPUI_FLOAT_CEIL) a.roundToIntegral(llvm::APFloat::rmTowardPositive);
      else if (opc == ghidra::CPUI_FLOAT_FLOOR) a.roundToIntegral(llvm::APFloat::rmTowardNegative);
      else if (opc == ghidra::CPUI_FLOAT_ROUND) a.roundToIntegral(llvm::APFloat::rmNearestTiesToEven);
      else if (opc == ghidra::CPUI_FLOAT_NEG) a.changeSign();
      else a.clearSign();
      store_apfloat(a, out, out_sz);
      return true;
    }
    case ghidra::CPUI_FLOAT_SQRT: {
      if (in0_sz != out_sz) return false;
      if (out_sz == 4) {
        float f = 0.0f;
        std::memcpy(&f, in0, 4);
        f = std::sqrt(f);
        std::memcpy(out, &f, 4);
        return true;
      }
      if (out_sz == 8) {
        double d = 0.0;
        std::memcpy(&d, in0, 8);
        d = std::sqrt(d);
        std::memcpy(out, &d, 8);
        return true;
      }
      if (out_sz == 10) {
        llvm::APFloat a(0.0);
        if (!load_apfloat(in0, 10, a)) return false;
        if (a.isNaN()) {
          store_apfloat(llvm::APFloat::getQNaN(llvm::APFloat::x87DoubleExtended()), out, 10);
          return true;
        }
        if (a.isZero()) {
          store_apfloat(a, out, 10);
          return true;
        }
        if (a.isNegative()) {
          store_apfloat(llvm::APFloat::getQNaN(llvm::APFloat::x87DoubleExtended()), out, 10);
          return true;
        }
        if (a.isInfinity()) {
          store_apfloat(a, out, 10);
          return true;
        }
        if constexpr (std::numeric_limits<long double>::digits == 64 && sizeof(long double) >= 10) {
          long double ld = 0.0L;
          std::memcpy(&ld, in0, 10);
          ld = std::sqrt(ld);
          std::memcpy(out, &ld, 10);
          return true;
        }
        int exp = 0;
        llvm::APFloat m = llvm::frexp(a, exp, llvm::APFloat::rmNearestTiesToEven);
        if ((exp & 1) != 0) {
          m = llvm::scalbn(m, 1, llvm::APFloat::rmNearestTiesToEven);
          --exp;
        }
        llvm::APFloat d_ap = m;
        bool loses = false;
        d_ap.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &loses);
        llvm::APFloat x(std::sqrt(d_ap.convertToDouble()));
        x.convert(llvm::APFloat::x87DoubleExtended(), llvm::APFloat::rmNearestTiesToEven, &loses);
        llvm::APFloat half(0.5);
        half.convert(llvm::APFloat::x87DoubleExtended(), llvm::APFloat::rmNearestTiesToEven, &loses);
        for (int iter = 0; iter < 3; ++iter) {
          llvm::APFloat q = m;
          q.divide(x, llvm::APFloat::rmNearestTiesToEven);
          x.add(q, llvm::APFloat::rmNearestTiesToEven);
          x.multiply(half, llvm::APFloat::rmNearestTiesToEven);
        }
        x = llvm::scalbn(x, exp / 2, llvm::APFloat::rmNearestTiesToEven);
        store_apfloat(x, out, 10);
        return true;
      }
      return false;
    }
    case ghidra::CPUI_FLOAT_ADD:
    case ghidra::CPUI_FLOAT_SUB:
    case ghidra::CPUI_FLOAT_MULT:
    case ghidra::CPUI_FLOAT_DIV: {
      if (in1 == nullptr || in0_sz != in1_sz || in0_sz != out_sz) return false;
      llvm::APFloat a(0.0);
      llvm::APFloat b(0.0);
      if (!load_apfloat(in0, in0_sz, a) || !load_apfloat(in1, in1_sz, b)) return false;
      if (opc == ghidra::CPUI_FLOAT_ADD) a.add(b, llvm::APFloat::rmNearestTiesToEven);
      else if (opc == ghidra::CPUI_FLOAT_SUB) a.subtract(b, llvm::APFloat::rmNearestTiesToEven);
      else if (opc == ghidra::CPUI_FLOAT_MULT) a.multiply(b, llvm::APFloat::rmNearestTiesToEven);
      else a.divide(b, llvm::APFloat::rmNearestTiesToEven);
      store_apfloat(a, out, out_sz);
      return true;
    }
    case ghidra::CPUI_FLOAT_EQUAL:
    case ghidra::CPUI_FLOAT_NOTEQUAL:
    case ghidra::CPUI_FLOAT_LESS:
    case ghidra::CPUI_FLOAT_LESSEQUAL:
    case ghidra::CPUI_FLOAT_NAN: {
      llvm::APFloat a(0.0);
      if (!load_apfloat(in0, in0_sz, a)) return false;
      bool res = false;
      if (opc == ghidra::CPUI_FLOAT_NAN) {
        res = a.isNaN();
      } else {
        if (in1 == nullptr || in1_sz != in0_sz) return false;
        llvm::APFloat b(0.0);
        if (!load_apfloat(in1, in1_sz, b)) return false;
        const auto cmp = a.compare(b);
        if (opc == ghidra::CPUI_FLOAT_EQUAL) res = (cmp == llvm::APFloat::cmpEqual);
        else if (opc == ghidra::CPUI_FLOAT_NOTEQUAL) res = (cmp != llvm::APFloat::cmpEqual);
        else if (opc == ghidra::CPUI_FLOAT_LESS) res = (cmp == llvm::APFloat::cmpLessThan);
        else res = (cmp == llvm::APFloat::cmpLessThan || cmp == llvm::APFloat::cmpEqual);
      }
      std::memset(out, 0, out_sz);
      out[0] = res ? 1u : 0u;
      return true;
    }
    default:
      return false;
  }
}

llvm::Value* emit_x86_cpuid_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, llvm::Value* eax_in,
                                      llvm::Value* ecx_in) {
  auto cpuid_fn = intrinsics::get_or_insert_x86_cpuid(mod);
  return builder.CreateCall(cpuid_fn, {coerce_pcode_int(builder, eax_in, 32), coerce_pcode_int(builder, ecx_in, 32)});
}

llvm::Value* emit_x86_rdtsc_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod) {
  return builder.CreateCall(intrinsics::get_or_insert_x86_rdtsc(mod), {});
}

llvm::Value* emit_x86_rdtscp_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod) {
  return builder.CreateCall(intrinsics::get_or_insert_x86_rdtscp(mod), {});
}

llvm::Value* emit_x86_sys_insn_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch, VA insn_va) {
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  llvm::Type* iptr_ty = llvm::Type::getIntNTy(builder.getContext(), ptr_bits);
  return builder.CreateCall(intrinsics::get_or_insert_x86_sys_insn(mod, ptr_bits),
                            {llvm::ConstantInt::get(iptr_ty, insn_va)});
}

void emit_fastfail_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch, llvm::Value* code_val) {
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  llvm::Value* cv = coerce_pcode_int(builder, code_val, ptr_bits);
  auto ff_fn = intrinsics::get_or_insert_fastfail(mod, ptr_bits);
  auto* ff_call = builder.CreateCall(ff_fn, {cv});
  ff_call->setDoesNotReturn();
  builder.CreateUnreachable();
}

void emit_trap_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod) {
  llvm::Function* trap_fn = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::trap);
  builder.CreateCall(trap_fn);
  builder.CreateUnreachable();
}

llvm::Value* emit_caller_stack_slot_ptr(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch,
                                        uint64_t rel_from_entry_sp, llvm::Value* cached_aora_base) {
  llvm::LLVMContext& ctx = builder.getContext();
  llvm::Type* ptr0_ty = llvm::PointerType::get(ctx, 0);
  llvm::Type* iptr_ty = llvm::Type::getIntNTy(ctx, arch_ptr_size(arch) * 8);
  llvm::Value* base_p = cached_aora_base;
  if (!base_p) {
    llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::addressofreturnaddress, {ptr0_ty});
    base_p = builder.CreateCall(fn_aora, {});
  }
  llvm::Value* base_i = builder.CreatePtrToInt(base_p, iptr_ty);
  llvm::Value* arg_i = builder.CreateAdd(base_i, llvm::ConstantInt::get(iptr_ty, rel_from_entry_sp));
  return builder.CreateIntToPtr(arg_i, ptr0_ty);
}

std::vector<VarnodeByteSlot> merge_varnode_byte_intervals(std::vector<VarnodeByteSlot> raw) {
  raw.erase(std::remove_if(raw.begin(), raw.end(), [](const VarnodeByteSlot& s) { return s.size == 0; }), raw.end());
  if (raw.empty()) return {};
  std::sort(raw.begin(), raw.end(), [](const VarnodeByteSlot& a, const VarnodeByteSlot& b) {
    if (a.offset != b.offset) return a.offset < b.offset;
    return a.size > b.size;
  });
  std::vector<VarnodeByteSlot> out;
  out.push_back(std::move(raw[0]));
  for (size_t i = 1; i < raw.size(); ++i) {
    VarnodeByteSlot& cur = out.back();
    const uint64_t cur_end = cur.offset + cur.size;
    const uint64_t nxt_end = raw[i].offset + raw[i].size;
    if (raw[i].offset < cur_end) {
      cur.size = static_cast<uint32_t>(std::max(cur_end, nxt_end) - cur.offset);
      if (cur.hint.empty()) cur.hint = std::move(raw[i].hint);
    } else {
      out.push_back(std::move(raw[i]));
    }
  }
  return out;
}

llvm::Value* coerce_pcode_int(llvm::IRBuilder<>& builder, llvm::Value* val, unsigned target_bits) {
  unsigned cur = val->getType()->getIntegerBitWidth();
  if (cur == target_bits) return val;
  auto* dst = llvm::Type::getIntNTy(builder.getContext(), target_bits);
  return (cur < target_bits) ? builder.CreateZExt(val, dst) : builder.CreateTrunc(val, dst);
}

namespace {

llvm::Type* ieee_fp_type(llvm::LLVMContext& ctx, uint32_t sz_bytes) {
  if (sz_bytes == 4) return llvm::Type::getFloatTy(ctx);
  if (sz_bytes == 8) return llvm::Type::getDoubleTy(ctx);
  if (sz_bytes == 10) return llvm::Type::getX86_FP80Ty(ctx);
  return nullptr;
}

llvm::Value* int_bits_to_fp(llvm::IRBuilder<>& builder, llvm::Value* v, uint32_t sz_bytes) {
  llvm::Type* fty = ieee_fp_type(builder.getContext(), sz_bytes);
  if (!fty) return nullptr;
  return builder.CreateBitCast(coerce_pcode_int(builder, v, sz_bytes * 8), fty);
}

llvm::BasicBlock* create_div_trap_block(llvm::Module& mod, llvm::Function* fn, llvm::BasicBlock* insert_before,
                                        llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs) {
  auto* trap_bb = llvm::BasicBlock::Create(mod.getContext(), "div_trap", fn, insert_before);
  llvm::IRBuilder<> tb(trap_bb);
  llvm::Function* trap_fn = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::trap);
  tb.CreateCall(trap_fn);
  tb.CreateUnreachable();
  if (created_bbs) created_bbs->push_back(trap_bb);
  return trap_bb;
}

llvm::Value* emit_guarded_div_rem(llvm::IRBuilder<>& builder, llvm::Module& mod, llvm::Type* out_ty,
                                  llvm::Value* defined, bool is_signed, bool is_rem, llvm::Value* a, llvm::Value* b,
                                  llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs) {
  llvm::BasicBlock* cur_bb = builder.GetInsertBlock();
  llvm::Function* fn = cur_bb->getParent();
  auto* cdef = llvm::dyn_cast<llvm::ConstantInt>(defined);
  if (cdef && cdef->isZero()) {
    llvm::Function* trap_fn = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::trap);
    builder.CreateCall(trap_fn);
    builder.CreateUnreachable();
    auto* dead_cont = llvm::BasicBlock::Create(mod.getContext(), "div_dead_cont", fn, cur_bb->getNextNode());
    if (created_bbs) created_bbs->push_back(dead_cont);
    builder.SetInsertPoint(dead_cont);
    return llvm::ConstantInt::get(out_ty, 0);
  }
  auto* ok_bb = llvm::BasicBlock::Create(mod.getContext(), "div_ok", fn, cur_bb->getNextNode());
  if (created_bbs) created_bbs->push_back(ok_bb);
  auto* trap_bb = create_div_trap_block(mod, fn, ok_bb->getNextNode(), created_bbs);
  builder.CreateCondBr(defined, ok_bb, trap_bb);
  builder.SetInsertPoint(ok_bb);
  if (is_signed) {
    return is_rem ? builder.CreateSRem(a, b) : builder.CreateSDiv(a, b);
  }
  return is_rem ? builder.CreateURem(a, b) : builder.CreateUDiv(a, b);
}

}  // namespace

bool is_pure_int_pcode_op(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_ADD:
    case ghidra::CPUI_INT_SUB:
    case ghidra::CPUI_INT_MULT:
    case ghidra::CPUI_INT_AND:
    case ghidra::CPUI_INT_OR:
    case ghidra::CPUI_INT_XOR:
    case ghidra::CPUI_INT_LEFT:
    case ghidra::CPUI_INT_RIGHT:
    case ghidra::CPUI_INT_SRIGHT:
    case ghidra::CPUI_INT_2COMP:
    case ghidra::CPUI_INT_NEGATE:
    case ghidra::CPUI_INT_ZEXT:
    case ghidra::CPUI_INT_SEXT:
    case ghidra::CPUI_INT_EQUAL:
    case ghidra::CPUI_INT_NOTEQUAL:
    case ghidra::CPUI_INT_LESS:
    case ghidra::CPUI_INT_LESSEQUAL:
    case ghidra::CPUI_INT_SLESS:
    case ghidra::CPUI_INT_SLESSEQUAL:
    case ghidra::CPUI_INT_CARRY:
    case ghidra::CPUI_INT_SCARRY:
    case ghidra::CPUI_INT_SBORROW:
    case ghidra::CPUI_BOOL_NEGATE:
    case ghidra::CPUI_BOOL_AND:
    case ghidra::CPUI_BOOL_OR:
    case ghidra::CPUI_BOOL_XOR:
    case ghidra::CPUI_SUBPIECE:
    case ghidra::CPUI_PIECE:
    case ghidra::CPUI_POPCOUNT:
    case ghidra::CPUI_LZCOUNT:
      return true;
    default:
      return false;
  }
}

bool is_speculatable_pure_pcode_op(uint32_t opcode) {
  if (is_pure_int_pcode_op(opcode)) return true;
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_FLOAT_INT2FLOAT:
    case ghidra::CPUI_FLOAT_FLOAT2FLOAT:
    case ghidra::CPUI_FLOAT_NEG:
    case ghidra::CPUI_FLOAT_ABS:
    case ghidra::CPUI_FLOAT_SQRT:
    case ghidra::CPUI_FLOAT_ADD:
    case ghidra::CPUI_FLOAT_SUB:
    case ghidra::CPUI_FLOAT_MULT:
    case ghidra::CPUI_FLOAT_DIV:
    case ghidra::CPUI_FLOAT_EQUAL:
    case ghidra::CPUI_FLOAT_NOTEQUAL:
    case ghidra::CPUI_FLOAT_LESS:
    case ghidra::CPUI_FLOAT_LESSEQUAL:
    case ghidra::CPUI_FLOAT_NAN:
      return true;
    default:
      return false;
  }
}

llvm::Value* lower_pure_pcode_op(llvm::IRBuilder<>& builder, llvm::Module& mod, uint32_t opcode,
                                 llvm::ArrayRef<llvm::Value*> inputs, uint32_t out_bytes, uint64_t aux_bytes,
                                 llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs) {
  if (out_bytes == 0 || inputs.empty()) return nullptr;
  llvm::LLVMContext& ctx = builder.getContext();
  const unsigned out_bits = out_bytes * 8;
  auto* out_ty = llvm::Type::getIntNTy(ctx, out_bits);
  const auto opc = static_cast<ghidra::OpCode>(opcode);

  auto bin_operands = [&]() -> std::pair<llvm::Value*, llvm::Value*> {
    llvm::Value* a = coerce_pcode_int(builder, inputs[0], out_bits);
    llvm::Value* b = coerce_pcode_int(builder, inputs[1], out_bits);
    return {a, b};
  };

  auto cmp_int = [&](llvm::CmpInst::Predicate pred) -> llvm::Value* {
    if (inputs.size() < 2) return nullptr;
    llvm::Value* a = inputs[0];
    llvm::Value* b = coerce_pcode_int(builder, inputs[1], a->getType()->getIntegerBitWidth());
    return builder.CreateZExt(builder.CreateICmp(pred, a, b), out_ty);
  };

  switch (opc) {
    case ghidra::CPUI_INT_ADD:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateAdd(a, b);
      }
    case ghidra::CPUI_INT_SUB:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateSub(a, b);
      }
    case ghidra::CPUI_INT_MULT:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateMul(a, b);
      }
    case ghidra::CPUI_INT_DIV:
    case ghidra::CPUI_INT_REM:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        const bool is_rem = (opc == ghidra::CPUI_INT_REM);
        if (auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b)) {
          if (is_udiv_defined(cb->getValue())) {
            return is_rem ? builder.CreateURem(a, b) : builder.CreateUDiv(a, b);
          }
          return emit_guarded_div_rem(builder, mod, out_ty, builder.getFalse(), /*is_signed=*/false, is_rem, a, b,
                                      created_bbs);
        }
        llvm::Value* defined = emit_udiv_defined(builder, b);
        return emit_guarded_div_rem(builder, mod, out_ty, defined, /*is_signed=*/false, is_rem, a, b, created_bbs);
      }
    case ghidra::CPUI_INT_SDIV:
    case ghidra::CPUI_INT_SREM:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        const bool is_rem = (opc == ghidra::CPUI_INT_SREM);
        if (auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b)) {
          if (cb->getValue().isZero()) {
            return emit_guarded_div_rem(builder, mod, out_ty, builder.getFalse(), /*is_signed=*/true, is_rem, a, b,
                                        created_bbs);
          }
          if (!cb->getValue().isAllOnes()) {
            return is_rem ? builder.CreateSRem(a, b) : builder.CreateSDiv(a, b);
          }
          if (auto* ca = llvm::dyn_cast<llvm::ConstantInt>(a)) {
            if (!is_sdiv_defined(ca->getValue(), cb->getValue())) {
              return emit_guarded_div_rem(builder, mod, out_ty, builder.getFalse(), /*is_signed=*/true, is_rem, a, b,
                                          created_bbs);
            }
            return is_rem ? builder.CreateSRem(a, b) : builder.CreateSDiv(a, b);
          }
        }
        llvm::Value* defined = emit_sdiv_defined(builder, a, b);
        return emit_guarded_div_rem(builder, mod, out_ty, defined, /*is_signed=*/true, is_rem, a, b, created_bbs);
      }
    case ghidra::CPUI_INT_AND:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateAnd(a, b);
      }
    case ghidra::CPUI_INT_OR:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        if (llvm::Value* fsh = try_fold_funnel_shift_or(builder, a, b)) {
          return fsh;
        }
        return builder.CreateOr(a, b);
      }
    case ghidra::CPUI_INT_XOR:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateXor(a, b);
      }

    case ghidra::CPUI_INT_LEFT:
      if (inputs.size() < 2) return nullptr;
      {
        llvm::Value* a = coerce_pcode_int(builder, inputs[0], out_bits);
        llvm::Value* b = inputs[1];
        return emit_pcode_shl(builder, a, b);
      }
    case ghidra::CPUI_INT_RIGHT:
      if (inputs.size() < 2) return nullptr;
      {
        llvm::Value* a = coerce_pcode_int(builder, inputs[0], out_bits);
        llvm::Value* b = inputs[1];
        return emit_pcode_lshr(builder, a, b);
      }
    case ghidra::CPUI_INT_SRIGHT:
      if (inputs.size() < 2) return nullptr;
      {
        llvm::Value* a = coerce_pcode_int(builder, inputs[0], out_bits);
        llvm::Value* b = inputs[1];
        return emit_pcode_ashr(builder, a, b);
      }

    case ghidra::CPUI_INT_2COMP:
      return builder.CreateNeg(coerce_pcode_int(builder, inputs[0], out_bits));
    case ghidra::CPUI_INT_NEGATE:
      return builder.CreateNot(coerce_pcode_int(builder, inputs[0], out_bits));
    case ghidra::CPUI_INT_ZEXT:
      return builder.CreateZExtOrTrunc(inputs[0], out_ty);
    case ghidra::CPUI_INT_SEXT:
      return builder.CreateSExtOrTrunc(inputs[0], out_ty);

    case ghidra::CPUI_INT_EQUAL:
      return cmp_int(llvm::CmpInst::ICMP_EQ);
    case ghidra::CPUI_INT_NOTEQUAL:
      return cmp_int(llvm::CmpInst::ICMP_NE);
    case ghidra::CPUI_INT_LESS:
      return cmp_int(llvm::CmpInst::ICMP_ULT);
    case ghidra::CPUI_INT_LESSEQUAL:
      return cmp_int(llvm::CmpInst::ICMP_ULE);
    case ghidra::CPUI_INT_SLESS:
      return cmp_int(llvm::CmpInst::ICMP_SLT);
    case ghidra::CPUI_INT_SLESSEQUAL:
      return cmp_int(llvm::CmpInst::ICMP_SLE);

    case ghidra::CPUI_INT_CARRY:
    case ghidra::CPUI_INT_SCARRY:
    case ghidra::CPUI_INT_SBORROW: {
      if (inputs.size() < 2) return nullptr;
      llvm::Value* a = inputs[0];
      unsigned bw = a->getType()->getIntegerBitWidth();
      llvm::Value* b = coerce_pcode_int(builder, inputs[1], bw);
      llvm::Intrinsic::ID iid = (opc == ghidra::CPUI_INT_CARRY)
                                    ? llvm::Intrinsic::uadd_with_overflow
                                    : (opc == ghidra::CPUI_INT_SCARRY ? llvm::Intrinsic::sadd_with_overflow
                                                                      : llvm::Intrinsic::ssub_with_overflow);
      auto* ov = builder.CreateBinaryIntrinsic(iid, a, b);
      return builder.CreateZExt(builder.CreateExtractValue(ov, 1), out_ty);
    }

    case ghidra::CPUI_BOOL_NEGATE: {
      llvm::Value* a = inputs[0];
      llvm::Value* z = builder.CreateICmpEQ(a, llvm::ConstantInt::get(a->getType(), 0));
      return builder.CreateZExt(z, out_ty);
    }
    case ghidra::CPUI_BOOL_AND:
    case ghidra::CPUI_BOOL_OR:
    case ghidra::CPUI_BOOL_XOR: {
      if (inputs.size() < 2) return nullptr;
      llvm::Value* a = builder.CreateICmpNE(inputs[0], llvm::ConstantInt::get(inputs[0]->getType(), 0));
      llvm::Value* b = builder.CreateICmpNE(inputs[1], llvm::ConstantInt::get(inputs[1]->getType(), 0));
      llvm::Value* res = (opc == ghidra::CPUI_BOOL_AND)
                             ? builder.CreateAnd(a, b)
                             : (opc == ghidra::CPUI_BOOL_OR ? builder.CreateOr(a, b) : builder.CreateXor(a, b));
      return builder.CreateZExt(res, out_ty);
    }

    case ghidra::CPUI_SUBPIECE: {
      llvm::Value* v = inputs[0];
      if (aux_bytes > 0) {
        const unsigned in_bits = v->getType()->getIntegerBitWidth();
        const uint64_t in_bytes_ceil = (static_cast<uint64_t>(in_bits) + 7u) / 8u;
        if (aux_bytes >= in_bytes_ceil || aux_bytes * 8 >= in_bits) {
          return llvm::ConstantInt::get(out_ty, 0);
        }
        v = builder.CreateLShr(v, llvm::ConstantInt::get(v->getType(), aux_bytes * 8));
      }
      return coerce_pcode_int(builder, v, out_bits);
    }

    case ghidra::CPUI_PIECE: {
      if (inputs.size() < 2) return nullptr;
      const uint64_t out_bytes_ceil = (static_cast<uint64_t>(out_bits) + 7u) / 8u;
      const unsigned lo_bits = (aux_bytes >= out_bytes_ceil) ? out_bits : static_cast<unsigned>(aux_bytes * 8);
      return emit_pcode_piece(builder, inputs[0], inputs[1], out_bits, lo_bits);
    }

    case ghidra::CPUI_POPCOUNT: {
      llvm::Value* pc = builder.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, inputs[0]);
      return coerce_pcode_int(builder, pc, out_bits);
    }

    case ghidra::CPUI_LZCOUNT: {
      llvm::Function* ctlz = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::ctlz, {inputs[0]->getType()});
      llvm::Value* lz = builder.CreateCall(ctlz, {inputs[0], llvm::ConstantInt::getFalse(ctx)});
      return coerce_pcode_int(builder, lz, out_bits);
    }

    case ghidra::CPUI_FLOAT_INT2FLOAT: {
      llvm::Type* fty = ieee_fp_type(ctx, out_bytes);
      if (!fty) return nullptr;
      return builder.CreateBitCast(builder.CreateSIToFP(inputs[0], fty), out_ty);
    }
    case ghidra::CPUI_FLOAT_FLOAT2FLOAT: {
      uint32_t in_bytes = inputs[0]->getType()->getIntegerBitWidth() / 8;
      llvm::Value* sf = int_bits_to_fp(builder, inputs[0], in_bytes);
      llvm::Type* dst_fty = ieee_fp_type(ctx, out_bytes);
      if (!sf || !dst_fty) return nullptr;
      llvm::Value* df = (out_bytes > in_bytes)   ? builder.CreateFPExt(sf, dst_fty)
                        : (out_bytes < in_bytes) ? builder.CreateFPTrunc(sf, dst_fty)
                                                 : sf;
      return builder.CreateBitCast(df, out_ty);
    }
    case ghidra::CPUI_FLOAT_TRUNC: {
      uint32_t in_bytes = inputs[0]->getType()->getIntegerBitWidth() / 8;
      llvm::Value* sf = int_bits_to_fp(builder, inputs[0], in_bytes);
      if (!sf) return nullptr;
      const llvm::APInt min_i = llvm::APInt::getSignedMinValue(out_bits);
      llvm::APFloat min_f(sf->getType()->getFltSemantics());
      min_f.convertFromAPInt(min_i, /*IsSigned=*/true, llvm::APFloat::rmNearestTiesToEven);
      llvm::APFloat max_excl_f = min_f;
      max_excl_f.changeSign();
      if (!min_f.isFinite() || !max_excl_f.isFinite()) {
        return builder.CreateFPToSI(sf, out_ty);
      }
      llvm::Value* gt_min = builder.CreateFCmpOGT(sf, llvm::ConstantFP::get(sf->getType(), min_f));
      llvm::Value* lt_max = builder.CreateFCmpOLT(sf, llvm::ConstantFP::get(sf->getType(), max_excl_f));
      llvm::Value* in_range = builder.CreateAnd(gt_min, lt_max);
      llvm::Value* safe_sf = builder.CreateSelect(in_range, sf, llvm::ConstantFP::get(sf->getType(), 0.0));
      llvm::Value* int_min_c = llvm::ConstantInt::get(out_ty, min_i);
      return builder.CreateSelect(in_range, builder.CreateFPToSI(safe_sf, out_ty), int_min_c);
    }
    case ghidra::CPUI_FLOAT_CEIL:
    case ghidra::CPUI_FLOAT_FLOOR:
    case ghidra::CPUI_FLOAT_ROUND: {
      llvm::Type* fty = ieee_fp_type(ctx, out_bytes);
      llvm::Value* fv = int_bits_to_fp(builder, inputs[0], out_bytes);
      if (!fty || !fv) return nullptr;
      if (out_bytes == 10) {
        auto* asm_ty = llvm::FunctionType::get(fty, {fty}, false);
        auto* frndint_asm = llvm::InlineAsm::get(asm_ty, "frndint", "={st},0", /*hasSideEffects=*/false);
        llvm::Value* nearest = builder.CreateCall(frndint_asm, {fv});
        if (opc == ghidra::CPUI_FLOAT_FLOOR) {
          llvm::Value* is_gt = builder.CreateFCmpOGT(nearest, fv);
          nearest = builder.CreateSelect(is_gt, builder.CreateFSub(nearest, llvm::ConstantFP::get(fty, 1.0)), nearest);
        } else if (opc == ghidra::CPUI_FLOAT_CEIL) {
          llvm::Value* is_lt = builder.CreateFCmpOLT(nearest, fv);
          nearest = builder.CreateSelect(is_lt, builder.CreateFAdd(nearest, llvm::ConstantFP::get(fty, 1.0)), nearest);
        }
        return builder.CreateBitCast(nearest, out_ty);
      }
      if (out_bytes != 4 && out_bytes != 8) return nullptr;
      const uint64_t sign_mask = uint64_t{1} << (out_bits - 1);
      const uint64_t mag_mask = sign_mask - 1ULL;
      llvm::Value* bits = coerce_pcode_int(builder, inputs[0], out_bits);
      llvm::Value* sign_c = llvm::ConstantInt::get(out_ty, sign_mask);
      llvm::Value* mag_c = llvm::ConstantInt::get(out_ty, mag_mask);
      llvm::Value* sign = builder.CreateAnd(bits, sign_c);
      llvm::Value* abs_bits = builder.CreateAnd(bits, mag_c);
      llvm::Value* abs_f = builder.CreateBitCast(abs_bits, fty);
      llvm::Constant* two_p_f =
          (out_bytes == 4) ? llvm::ConstantFP::get(fty, 8388608.0f) : llvm::ConstantFP::get(fty, 4503599627370496.0);
      llvm::Value* two_p_bits = builder.CreateBitCast(two_p_f, out_ty);
      llvm::Value* needs_round = builder.CreateFCmpOLT(abs_f, two_p_f);
      llvm::Value* signed_two_p = builder.CreateBitCast(builder.CreateOr(two_p_bits, sign), fty);
      llvm::Value* nearest_raw = builder.CreateFSub(builder.CreateFAdd(fv, signed_two_p), signed_two_p);
      auto copysign_bits = [&](llvm::Value* v_fp) -> llvm::Value* {
        llvm::Value* v_bits = builder.CreateAnd(builder.CreateBitCast(v_fp, out_ty), mag_c);
        return builder.CreateBitCast(builder.CreateOr(v_bits, sign), fty);
      };
      llvm::Value* nearest = copysign_bits(nearest_raw);
      llvm::Value* res_f = nearest;
      if (opc == ghidra::CPUI_FLOAT_FLOOR) {
        llvm::Value* is_gt = builder.CreateFCmpOGT(nearest, fv);
        llvm::Value* fl =
            builder.CreateSelect(is_gt, builder.CreateFSub(nearest, llvm::ConstantFP::get(fty, 1.0)), nearest);
        res_f = builder.CreateSelect(needs_round, fl, fv);
      } else if (opc == ghidra::CPUI_FLOAT_CEIL) {
        llvm::Value* is_lt = builder.CreateFCmpOLT(nearest, fv);
        llvm::Value* cl = builder.CreateSelect(
            is_lt, copysign_bits(builder.CreateFAdd(nearest, llvm::ConstantFP::get(fty, 1.0))), nearest);
        res_f = builder.CreateSelect(needs_round, cl, fv);
      } else {
        res_f = builder.CreateSelect(needs_round, nearest, fv);
      }
      return builder.CreateBitCast(res_f, out_ty);
    }
    case ghidra::CPUI_FLOAT_NEG:
    case ghidra::CPUI_FLOAT_ABS:
    case ghidra::CPUI_FLOAT_SQRT: {
      llvm::Type* fty = ieee_fp_type(ctx, out_bytes);
      llvm::Value* fv = int_bits_to_fp(builder, inputs[0], out_bytes);
      if (!fty || !fv) return nullptr;
      llvm::Value* r = nullptr;
      if (opc == ghidra::CPUI_FLOAT_NEG) {
        r = builder.CreateFNeg(fv);
      } else {
        llvm::Intrinsic::ID iid = (opc == ghidra::CPUI_FLOAT_ABS) ? llvm::Intrinsic::fabs : llvm::Intrinsic::sqrt;
        llvm::Function* fn = llvm::Intrinsic::getDeclaration(&mod, iid, {fty});
        r = builder.CreateCall(fn, {fv});
      }
      return builder.CreateBitCast(r, out_ty);
    }
    case ghidra::CPUI_FLOAT_ADD:
    case ghidra::CPUI_FLOAT_SUB:
    case ghidra::CPUI_FLOAT_MULT:
    case ghidra::CPUI_FLOAT_DIV: {
      if (inputs.size() < 2) return nullptr;
      llvm::Value* a = int_bits_to_fp(builder, inputs[0], out_bytes);
      llvm::Value* b = int_bits_to_fp(builder, inputs[1], out_bytes);
      if (!a || !b) return nullptr;
      llvm::Value* r = nullptr;
      if (opc == ghidra::CPUI_FLOAT_ADD) r = builder.CreateFAdd(a, b);
      else if (opc == ghidra::CPUI_FLOAT_SUB) r = builder.CreateFSub(a, b);
      else if (opc == ghidra::CPUI_FLOAT_MULT) r = builder.CreateFMul(a, b);
      else r = builder.CreateFDiv(a, b);
      return builder.CreateBitCast(r, out_ty);
    }
    case ghidra::CPUI_FLOAT_EQUAL:
    case ghidra::CPUI_FLOAT_NOTEQUAL:
    case ghidra::CPUI_FLOAT_LESS:
    case ghidra::CPUI_FLOAT_LESSEQUAL:
    case ghidra::CPUI_FLOAT_NAN: {
      uint32_t in_bytes = inputs[0]->getType()->getIntegerBitWidth() / 8;
      llvm::Value* a = int_bits_to_fp(builder, inputs[0], in_bytes);
      llvm::Value* b = (opc == ghidra::CPUI_FLOAT_NAN)
                           ? a
                           : (inputs.size() >= 2 ? int_bits_to_fp(builder, inputs[1], in_bytes) : nullptr);
      if (!a || !b) return nullptr;
      llvm::CmpInst::Predicate pred = llvm::CmpInst::FCMP_OEQ;
      if (opc == ghidra::CPUI_FLOAT_NOTEQUAL) pred = llvm::CmpInst::FCMP_UNE;
      else if (opc == ghidra::CPUI_FLOAT_LESS) pred = llvm::CmpInst::FCMP_OLT;
      else if (opc == ghidra::CPUI_FLOAT_LESSEQUAL) pred = llvm::CmpInst::FCMP_OLE;
      else if (opc == ghidra::CPUI_FLOAT_NAN) pred = llvm::CmpInst::FCMP_UNO;
      return builder.CreateZExt(builder.CreateFCmp(pred, a, b), out_ty);
    }

    default:
      return nullptr;
  }
}

std::optional<uint64_t> eval_pure_pcode_op(uint32_t opcode, uint64_t a, unsigned a_bits, uint64_t b, unsigned b_bits,
                                           unsigned out_bits, uint64_t aux_bytes) {
  if (a_bits == 0 || a_bits > 64 || b_bits > 64 || out_bits == 0 || out_bits > 64) {
    return std::nullopt;
  }
  auto mask_w = [](uint64_t v, unsigned w) -> uint64_t { return (w >= 64) ? v : (v & ((uint64_t{1} << w) - 1u)); };
  const uint64_t am_in = mask_w(a, a_bits);
  const uint64_t bm_in = (b_bits == 0) ? 0u : mask_w(b, b_bits);
  const uint64_t am_out = mask_w(am_in, out_bits);
  const uint64_t bm_out = mask_w(bm_in, out_bits);
  const auto opc = static_cast<ghidra::OpCode>(opcode);

  switch (opc) {
    case ghidra::CPUI_INT_ADD:
      if (b_bits == 0) return std::nullopt;
      return mask_w(am_out + bm_out, out_bits);
    case ghidra::CPUI_INT_SUB:
      if (b_bits == 0) return std::nullopt;
      return mask_w(am_out - bm_out, out_bits);
    case ghidra::CPUI_INT_MULT:
      if (b_bits == 0) return std::nullopt;
      return mask_w(am_out * bm_out, out_bits);
    case ghidra::CPUI_INT_DIV:
      if (b_bits == 0 || !is_udiv_defined(bm_out, out_bits)) return std::nullopt;
      return mask_w(am_out / bm_out, out_bits);
    case ghidra::CPUI_INT_REM:
      if (b_bits == 0 || !is_udiv_defined(bm_out, out_bits)) return std::nullopt;
      return mask_w(am_out % bm_out, out_bits);
    case ghidra::CPUI_INT_SDIV: {
      if (b_bits == 0 || !is_sdiv_defined(am_out, bm_out, out_bits)) return std::nullopt;
      return llvm::APInt(out_bits, am_out).sdiv(llvm::APInt(out_bits, bm_out)).getZExtValue();
    }
    case ghidra::CPUI_INT_SREM: {
      if (b_bits == 0 || !is_sdiv_defined(am_out, bm_out, out_bits)) return std::nullopt;
      return llvm::APInt(out_bits, am_out).srem(llvm::APInt(out_bits, bm_out)).getZExtValue();
    }
    case ghidra::CPUI_INT_AND:
      if (b_bits == 0) return std::nullopt;
      return mask_w(am_out & bm_out, out_bits);
    case ghidra::CPUI_INT_OR:
      if (b_bits == 0) return std::nullopt;
      return mask_w(am_out | bm_out, out_bits);
    case ghidra::CPUI_INT_XOR:
      if (b_bits == 0) return std::nullopt;
      return mask_w(am_out ^ bm_out, out_bits);

    case ghidra::CPUI_INT_LEFT:
      if (b_bits == 0) return std::nullopt;
      return eval_pcode_shl(llvm::APInt(out_bits, am_out), llvm::APInt(b_bits, bm_in)).getZExtValue();
    case ghidra::CPUI_INT_RIGHT:
      if (b_bits == 0) return std::nullopt;
      return eval_pcode_lshr(llvm::APInt(out_bits, am_out), llvm::APInt(b_bits, bm_in)).getZExtValue();
    case ghidra::CPUI_INT_SRIGHT:
      if (b_bits == 0) return std::nullopt;
      return eval_pcode_ashr(llvm::APInt(out_bits, am_out), llvm::APInt(b_bits, bm_in)).getZExtValue();

    case ghidra::CPUI_INT_2COMP:
      return mask_w(uint64_t{0} - am_out, out_bits);
    case ghidra::CPUI_INT_NEGATE:
      return mask_w(~am_out, out_bits);
    case ghidra::CPUI_INT_ZEXT:
      return am_out;
    case ghidra::CPUI_INT_SEXT:
      return llvm::APInt(a_bits, am_in).sextOrTrunc(out_bits).getZExtValue();

    case ghidra::CPUI_INT_EQUAL:
      if (b_bits == 0) return std::nullopt;
      return (am_in == mask_w(bm_in, a_bits)) ? 1u : 0u;
    case ghidra::CPUI_INT_NOTEQUAL:
      if (b_bits == 0) return std::nullopt;
      return (am_in != mask_w(bm_in, a_bits)) ? 1u : 0u;
    case ghidra::CPUI_INT_LESS:
      if (b_bits == 0) return std::nullopt;
      return (am_in < mask_w(bm_in, a_bits)) ? 1u : 0u;
    case ghidra::CPUI_INT_LESSEQUAL:
      if (b_bits == 0) return std::nullopt;
      return (am_in <= mask_w(bm_in, a_bits)) ? 1u : 0u;
    case ghidra::CPUI_INT_SLESS:
      if (b_bits == 0) return std::nullopt;
      return llvm::APInt(a_bits, am_in).slt(llvm::APInt(a_bits, mask_w(bm_in, a_bits))) ? 1u : 0u;
    case ghidra::CPUI_INT_SLESSEQUAL:
      if (b_bits == 0) return std::nullopt;
      return llvm::APInt(a_bits, am_in).sle(llvm::APInt(a_bits, mask_w(bm_in, a_bits))) ? 1u : 0u;

    case ghidra::CPUI_INT_CARRY: {
      if (b_bits == 0) return std::nullopt;
      bool ov = false;
      (void)llvm::APInt(a_bits, am_in).uadd_ov(llvm::APInt(a_bits, mask_w(bm_in, a_bits)), ov);
      return ov ? 1u : 0u;
    }
    case ghidra::CPUI_INT_SCARRY: {
      if (b_bits == 0) return std::nullopt;
      bool ov = false;
      (void)llvm::APInt(a_bits, am_in).sadd_ov(llvm::APInt(a_bits, mask_w(bm_in, a_bits)), ov);
      return ov ? 1u : 0u;
    }
    case ghidra::CPUI_INT_SBORROW: {
      if (b_bits == 0) return std::nullopt;
      bool ov = false;
      (void)llvm::APInt(a_bits, am_in).ssub_ov(llvm::APInt(a_bits, mask_w(bm_in, a_bits)), ov);
      return ov ? 1u : 0u;
    }

    case ghidra::CPUI_BOOL_NEGATE:
      return (am_in == 0) ? 1u : 0u;
    case ghidra::CPUI_BOOL_AND:
      if (b_bits == 0) return std::nullopt;
      return (am_in != 0 && bm_in != 0) ? 1u : 0u;
    case ghidra::CPUI_BOOL_OR:
      if (b_bits == 0) return std::nullopt;
      return (am_in != 0 || bm_in != 0) ? 1u : 0u;
    case ghidra::CPUI_BOOL_XOR:
      if (b_bits == 0) return std::nullopt;
      return ((am_in != 0) != (bm_in != 0)) ? 1u : 0u;

    case ghidra::CPUI_SUBPIECE: {
      if (aux_bytes >= 8 || aux_bytes * 8 >= a_bits) return uint64_t{0};
      return mask_w(am_in >> (aux_bytes * 8), out_bits);
    }
    case ghidra::CPUI_PIECE: {
      if (b_bits == 0) return std::nullopt;
      const unsigned lo_bits = (aux_bytes >= 8) ? 64u : static_cast<unsigned>(aux_bytes * 8);
      return eval_pcode_piece(llvm::APInt(a_bits, am_in), llvm::APInt(b_bits, bm_in), out_bits, lo_bits).getZExtValue();
    }
    case ghidra::CPUI_POPCOUNT:
      return mask_w(static_cast<uint64_t>(llvm::APInt(a_bits, am_in).popcount()), out_bits);
    case ghidra::CPUI_LZCOUNT:
      return mask_w(static_cast<uint64_t>(llvm::APInt(a_bits, am_in).countLeadingZeros()), out_bits);

    default:
      return std::nullopt;
  }
}

std::optional<llvm::APInt> eval_pure_pcode_op_apint(uint32_t opcode, const llvm::APInt& a,
                                                    const std::optional<llvm::APInt>& b, unsigned out_bits,
                                                    uint64_t aux_bytes) {
  const unsigned a_bits = a.getBitWidth();
  const unsigned b_bits = b ? b->getBitWidth() : 0u;
  if (a_bits == 0 || a_bits > 512 || b_bits > 512 || out_bits == 0 || out_bits > 512) {
    return std::nullopt;
  }
  const llvm::APInt am_out = a.zextOrTrunc(out_bits);
  const auto bm_out = [&]() -> llvm::APInt { return b->zextOrTrunc(out_bits); };
  const auto bm_in_a = [&]() -> llvm::APInt { return b->zextOrTrunc(a_bits); };
  const auto opc = static_cast<ghidra::OpCode>(opcode);

  switch (opc) {
    case ghidra::CPUI_INT_ADD:
      if (!b) return std::nullopt;
      return am_out + bm_out();
    case ghidra::CPUI_INT_SUB:
      if (!b) return std::nullopt;
      return am_out - bm_out();
    case ghidra::CPUI_INT_MULT:
      if (!b) return std::nullopt;
      return am_out * bm_out();
    case ghidra::CPUI_INT_DIV: {
      if (!b) return std::nullopt;
      const llvm::APInt d = bm_out();
      if (d.isZero()) return std::nullopt;
      return am_out.udiv(d);
    }
    case ghidra::CPUI_INT_REM: {
      if (!b) return std::nullopt;
      const llvm::APInt d = bm_out();
      if (d.isZero()) return std::nullopt;
      return am_out.urem(d);
    }
    case ghidra::CPUI_INT_SDIV: {
      if (!b) return std::nullopt;
      const llvm::APInt d = bm_out();
      if (d.isZero() || (am_out.isMinSignedValue() && d.isAllOnes())) return std::nullopt;
      return am_out.sdiv(d);
    }
    case ghidra::CPUI_INT_SREM: {
      if (!b) return std::nullopt;
      const llvm::APInt d = bm_out();
      if (d.isZero() || (am_out.isMinSignedValue() && d.isAllOnes())) return std::nullopt;
      return am_out.srem(d);
    }
    case ghidra::CPUI_INT_AND:
      if (!b) return std::nullopt;
      return am_out & bm_out();
    case ghidra::CPUI_INT_OR:
      if (!b) return std::nullopt;
      return am_out | bm_out();
    case ghidra::CPUI_INT_XOR:
      if (!b) return std::nullopt;
      return am_out ^ bm_out();

    case ghidra::CPUI_INT_LEFT:
      if (!b) return std::nullopt;
      return eval_pcode_shl(am_out, *b);
    case ghidra::CPUI_INT_RIGHT:
      if (!b) return std::nullopt;
      return eval_pcode_lshr(am_out, *b);
    case ghidra::CPUI_INT_SRIGHT:
      if (!b) return std::nullopt;
      return eval_pcode_ashr(am_out, *b);

    case ghidra::CPUI_INT_2COMP:
      return -am_out;
    case ghidra::CPUI_INT_NEGATE:
      return ~am_out;
    case ghidra::CPUI_INT_ZEXT:
      return am_out;
    case ghidra::CPUI_INT_SEXT:
      return a.sextOrTrunc(out_bits);

    case ghidra::CPUI_INT_EQUAL:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, (a == bm_in_a()) ? 1u : 0u);
    case ghidra::CPUI_INT_NOTEQUAL:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, (a != bm_in_a()) ? 1u : 0u);
    case ghidra::CPUI_INT_LESS:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, a.ult(bm_in_a()) ? 1u : 0u);
    case ghidra::CPUI_INT_LESSEQUAL:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, a.ule(bm_in_a()) ? 1u : 0u);
    case ghidra::CPUI_INT_SLESS:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, a.slt(bm_in_a()) ? 1u : 0u);
    case ghidra::CPUI_INT_SLESSEQUAL:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, a.sle(bm_in_a()) ? 1u : 0u);

    case ghidra::CPUI_INT_CARRY: {
      if (!b) return std::nullopt;
      bool ov = false;
      (void)a.uadd_ov(bm_in_a(), ov);
      return llvm::APInt(out_bits, ov ? 1u : 0u);
    }
    case ghidra::CPUI_INT_SCARRY: {
      if (!b) return std::nullopt;
      bool ov = false;
      (void)a.sadd_ov(bm_in_a(), ov);
      return llvm::APInt(out_bits, ov ? 1u : 0u);
    }
    case ghidra::CPUI_INT_SBORROW: {
      if (!b) return std::nullopt;
      bool ov = false;
      (void)a.ssub_ov(bm_in_a(), ov);
      return llvm::APInt(out_bits, ov ? 1u : 0u);
    }

    case ghidra::CPUI_BOOL_NEGATE:
      return llvm::APInt(out_bits, a.isZero() ? 1u : 0u);
    case ghidra::CPUI_BOOL_AND:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, (!a.isZero() && !b->isZero()) ? 1u : 0u);
    case ghidra::CPUI_BOOL_OR:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, (!a.isZero() || !b->isZero()) ? 1u : 0u);
    case ghidra::CPUI_BOOL_XOR:
      if (!b) return std::nullopt;
      return llvm::APInt(out_bits, ((!a.isZero()) != (!b->isZero())) ? 1u : 0u);

    case ghidra::CPUI_SUBPIECE: {
      if (aux_bytes >= 64 || aux_bytes * 8u >= a_bits) {
        return llvm::APInt::getZero(out_bits);
      }
      return a.lshr(static_cast<unsigned>(aux_bytes * 8u)).zextOrTrunc(out_bits);
    }
    case ghidra::CPUI_PIECE: {
      if (!b) return std::nullopt;
      const unsigned lo_bits = (aux_bytes >= 64) ? 512u : static_cast<unsigned>(aux_bytes * 8u);
      return eval_pcode_piece(a, *b, out_bits, lo_bits);
    }
    case ghidra::CPUI_POPCOUNT:
      return llvm::APInt(out_bits, static_cast<uint64_t>(a.popcount()));
    case ghidra::CPUI_LZCOUNT:
      return llvm::APInt(out_bits, static_cast<uint64_t>(a.countLeadingZeros()));

    default:
      return std::nullopt;
  }
}

void eliminate_dead_pcode_ops(std::vector<PCodeInsn*>& insns, const std::unordered_set<uint64_t>& flag_offsets,
                              bool flags_live_at_exit) {
  if (insns.empty()) return;

  // Detect instructions containing intra-instruction control flow (e.g. SHL r, cl; BSF/BSR; CMOVcc; REP*).
  // A linear backward scan cannot soundly kill flags or temporaries across conditional/looping
  // intra-instruction paths.
  std::vector<bool> insn_has_intra_cf(insns.size(), false);
  for (size_t i = 0; i < insns.size(); ++i) {
    const PCodeInsn* insn = insns[i];
    if (!insn) continue;
    for (const auto& op : insn->ops) {
      auto opc = static_cast<ghidra::OpCode>(op.opcode);
      if (opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) {
        if (!op.inputs.empty() && (op.inputs[0].space == VarnodeSpace::Const || op.inputs[0].offset == insn->va ||
                                   op.inputs[0].offset == insn->va + insn->length)) {
          insn_has_intra_cf[i] = true;
          break;
        }
      }
    }
  }

  struct FlatOp {
    size_t insn_idx;
    size_t op_idx;
    PCodeOp* op;
  };
  std::vector<FlatOp> flat;
  for (size_t i = 0; i < insns.size(); ++i) {
    if (!insns[i]) continue;
    for (size_t j = 0; j < insns[i]->ops.size(); ++j) {
      flat.push_back({i, j, &insns[i]->ops[j]});
    }
  }
  if (flat.empty()) return;

  std::vector<bool> keep(flat.size(), true);

  std::unordered_set<uint64_t> live_flags;
  if (flags_live_at_exit) {
    live_flags = flag_offsets;
  }
  std::unordered_set<uint64_t> live_unique_bytes;

  auto is_pure_op = [](uint32_t opc) {
    switch (static_cast<ghidra::OpCode>(opc)) {
      case ghidra::CPUI_LOAD:
      case ghidra::CPUI_STORE:
      case ghidra::CPUI_BRANCH:
      case ghidra::CPUI_CBRANCH:
      case ghidra::CPUI_BRANCHIND:
      case ghidra::CPUI_INT_DIV:
      case ghidra::CPUI_INT_SDIV:
      case ghidra::CPUI_INT_REM:
      case ghidra::CPUI_INT_SREM:
      case ghidra::CPUI_CALL:
      case ghidra::CPUI_CALLIND:
      case ghidra::CPUI_CALLOTHER:
      case ghidra::CPUI_RETURN:
        return false;
      default:
        return true;
    }
  };

  size_t prev_insn_idx = insns.size();
  for (int idx = static_cast<int>(flat.size()) - 1; idx >= 0; --idx) {
    const size_t cur_insn = flat[idx].insn_idx;
    if (cur_insn != prev_insn_idx) {
      // SLEIGH Unique temporaries are instruction-local.
      live_unique_bytes.clear();
      prev_insn_idx = cur_insn;
    }

    const PCodeOp& op = *flat[idx].op;
    const auto opc = static_cast<ghidra::OpCode>(op.opcode);

    if (opc == ghidra::CPUI_CALL || opc == ghidra::CPUI_CALLIND || opc == ghidra::CPUI_CALLOTHER) {
      // Conservatively assume callees and userops may read incoming flags.
      live_flags.insert(flag_offsets.begin(), flag_offsets.end());
    }

    bool dead = false;
    if (!insn_has_intra_cf[cur_insn] && is_pure_op(op.opcode) && op.output.has_value()) {
      const auto& out = *op.output;
      if (out.space == VarnodeSpace::Register && out.size > 0) {
        bool all_flag_bytes = true;
        bool any_live_flag = false;
        for (uint32_t b = 0; b < out.size; ++b) {
          if (!flag_offsets.contains(out.offset + b)) {
            all_flag_bytes = false;
            break;
          }
          if (live_flags.contains(out.offset + b)) {
            any_live_flag = true;
          }
        }
        if (all_flag_bytes) {
          if (!any_live_flag) {
            dead = true;
          } else {
            for (uint32_t b = 0; b < out.size; ++b) {
              live_flags.erase(out.offset + b);
            }
          }
        }
      } else if (out.space == VarnodeSpace::Unique) {
        bool any_live = false;
        for (uint32_t b = 0; b < out.size; ++b) {
          if (live_unique_bytes.contains(out.offset + b)) {
            any_live = true;
            break;
          }
        }
        if (!any_live) {
          dead = true;
        } else {
          for (uint32_t b = 0; b < out.size; ++b) {
            live_unique_bytes.erase(out.offset + b);
          }
        }
      }
    }

    if (dead) {
      keep[idx] = false;
      continue;
    }

    for (const auto& in : op.inputs) {
      if (in.space == VarnodeSpace::Register) {
        for (uint32_t b = 0; b < in.size; ++b) {
          if (flag_offsets.contains(in.offset + b)) {
            live_flags.insert(in.offset + b);
          }
        }
      } else if (in.space == VarnodeSpace::Unique) {
        for (uint32_t b = 0; b < in.size; ++b) {
          live_unique_bytes.insert(in.offset + b);
        }
      }
    }
  }

  std::vector<std::vector<PCodeOp>> filtered(insns.size());
  std::vector<std::vector<size_t>> old_to_new(insns.size());
  for (size_t i = 0; i < insns.size(); ++i) {
    if (!insns[i]) continue;
    filtered[i].reserve(insns[i]->ops.size());
    old_to_new[i].assign(insns[i]->ops.size() + 1, 0);
  }
  for (size_t k = 0; k < flat.size(); ++k) {
    const size_t i = flat[k].insn_idx;
    const size_t j = flat[k].op_idx;
    old_to_new[i][j] = filtered[i].size();
    if (keep[k]) {
      filtered[i].push_back(std::move(*flat[k].op));
    }
  }
  for (size_t i = 0; i < insns.size(); ++i) {
    if (!insns[i]) continue;
    old_to_new[i][insns[i]->ops.size()] = filtered[i].size();
  }

  // Remap relative intra-instruction Const branch deltas to the compacted op indices.
  for (size_t k = 0; k < flat.size(); ++k) {
    if (!keep[k]) continue;
    const size_t i = flat[k].insn_idx;
    const size_t old_j = flat[k].op_idx;
    const size_t new_j = old_to_new[i][old_j];
    PCodeOp& op = filtered[i][new_j];
    auto opc = static_cast<ghidra::OpCode>(op.opcode);
    if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !op.inputs.empty() &&
        op.inputs[0].space == VarnodeSpace::Const) {
      int64_t rel = sext_pcode_rel(op.inputs[0]);
      int64_t old_target = static_cast<int64_t>(old_j) + rel;
      if (old_target >= 0 && old_target <= static_cast<int64_t>(insns[i]->ops.size())) {
        int64_t new_target = static_cast<int64_t>(old_to_new[i][static_cast<size_t>(old_target)]);
        op.inputs[0].offset = static_cast<uint64_t>(new_target - static_cast<int64_t>(new_j));
        op.inputs[0].size = 8;
      }
    }
  }

  for (size_t i = 0; i < insns.size(); ++i) {
    if (!insns[i]) continue;
    insns[i]->ops = std::move(filtered[i]);
  }
}

void eliminate_dead_pcode_ops(PCodeBlock& block, const std::unordered_set<uint64_t>& flag_offsets,
                              bool flags_live_at_exit) {
  std::vector<PCodeInsn*> ptrs;
  ptrs.reserve(block.insns.size());
  for (auto& insn : block.insns) {
    ptrs.push_back(&insn);
  }
  eliminate_dead_pcode_ops(ptrs, flag_offsets, flags_live_at_exit);
}

LockedAtomicPlan analyze_locked_atomic(const PCodeInsn& pinsn, const SleighEngine& sleigh) {
  LockedAtomicPlan plan;
  bool has_lock = false;
  bool has_unlock = false;
  bool has_branch = false;
  std::vector<size_t> loads;
  std::vector<size_t> stores;
  const auto& ops = pinsn.ops;
  for (size_t k = 0; k < ops.size(); ++k) {
    const auto kopc = static_cast<ghidra::OpCode>(ops[k].opcode);
    if (kopc == ghidra::CPUI_CALLOTHER && !ops[k].inputs.empty()) {
      const std::string unm = sleigh.userop_name(static_cast<uint32_t>(ops[k].inputs[0].offset));
      if (unm == "LOCK") has_lock = true;
      else if (unm == "UNLOCK") has_unlock = true;
    } else if (kopc == ghidra::CPUI_BRANCH || kopc == ghidra::CPUI_CBRANCH) {
      has_branch = true;
    } else if (kopc == ghidra::CPUI_LOAD) {
      loads.push_back(k);
    } else if (kopc == ghidra::CPUI_STORE) {
      stores.push_back(k);
    }
  }
  if (!has_lock || !has_unlock || stores.size() != 1 || loads.empty()) return plan;

  const size_t st_idx = stores[0];
  const auto& st_op = ops[st_idx];
  if (st_op.inputs.size() < 3) return plan;
  const uint32_t sz = st_op.inputs[2].size;
  if (sz != 1 && sz != 2 && sz != 4 && sz != 8) return plan;
  for (size_t ld_idx : loads) {
    if (ops[ld_idx].inputs.size() < 2 || !ops[ld_idx].output || ops[ld_idx].output->size != sz) return plan;
  }

  auto latest_def = [&](size_t before_idx, const PCodeVarnode& vn) -> int {
    if (vn.space != VarnodeSpace::Unique) return -1;
    for (size_t k = before_idx; k > 0; --k) {
      if (ops[k - 1].output && *ops[k - 1].output == vn) return static_cast<int>(k - 1);
    }
    return -1;
  };
  struct ResolvedCopy {
    int def_idx = -1;
    PCodeVarnode root{};
    size_t read_idx = 0;
  };
  auto resolve_copies = [&](size_t before_idx, PCodeVarnode vn) -> ResolvedCopy {
    int def_idx = -1;
    size_t read_idx = before_idx;
    for (int depth = 0; depth < 8; ++depth) {
      def_idx = latest_def(read_idx, vn);
      if (def_idx < 0) break;
      if (ops[def_idx].opcode == ghidra::CPUI_COPY && ops[def_idx].inputs.size() == 1) {
        read_idx = static_cast<size_t>(def_idx);
        vn = ops[def_idx].inputs[0];
        continue;
      }
      break;
    }
    return {def_idx, vn, read_idx};
  };
  auto varnode_written_between = [&](size_t lo, size_t hi, const PCodeVarnode& vn) -> bool {
    if (vn.space == VarnodeSpace::Const) return false;
    for (size_t k = lo; k < hi; ++k) {
      if (ops[k].output && ops[k].output->space == vn.space && ops[k].output->offset < vn.offset + vn.size &&
          vn.offset < ops[k].output->offset + ops[k].output->size) {
        return true;
      }
    }
    return false;
  };
  auto reg_written_between = [&](size_t lo, size_t hi, const PCodeVarnode& reg) -> bool {
    if (reg.space != VarnodeSpace::Register) return false;
    return varnode_written_between(lo, hi, reg);
  };
  auto same_addr = [&](size_t ld_idx) -> bool {
    const PCodeVarnode& ld_a = ops[ld_idx].inputs[1];
    const PCodeVarnode& st_a = st_op.inputs[1];
    const size_t lo = std::min(ld_idx, st_idx);
    const size_t hi = std::max(ld_idx, st_idx);
    if (ld_a == st_a && !varnode_written_between(lo, hi, ld_a)) {
      return true;
    }
    const ResolvedCopy ld_rc = resolve_copies(ld_idx, ld_a);
    const ResolvedCopy st_rc = resolve_copies(st_idx, st_a);
    if (ld_rc.def_idx >= 0 && ld_rc.def_idx == st_rc.def_idx) {
      return true;
    }
    if (ld_rc.def_idx < 0 && st_rc.def_idx < 0 && ld_rc.root == st_rc.root &&
        !varnode_written_between(std::min(ld_rc.read_idx, st_rc.read_idx), std::max(ld_rc.read_idx, st_rc.read_idx),
                                 ld_rc.root)) {
      return true;
    }
    return false;
  };
  for (size_t ld_idx : loads) {
    if (!same_addr(ld_idx)) return plan;
  }

  if (!has_branch) {
    for (size_t ld_idx : loads) {
      if (ld_idx < st_idx) plan.pre_store_loads.push_back(ld_idx);
      else plan.post_store_loads.push_back(ld_idx);
    }
    if (plan.pre_store_loads.empty()) return plan;
    plan.first_load_idx = loads.front();
    plan.store_idx = st_idx;
    plan.width_bytes = sz;

    auto is_pre_load = [&](size_t before_idx, const PCodeVarnode& vn) -> bool {
      const ResolvedCopy rc = resolve_copies(before_idx, vn);
      return rc.def_idx >= 0 && plan.has_pre_store_load(static_cast<size_t>(rc.def_idx));
    };
    auto is_early_rhs = [&](size_t before_idx, const PCodeVarnode& vn, PCodeVarnode& out_rhs) -> bool {
      const ResolvedCopy rc = resolve_copies(before_idx, vn);
      if (rc.def_idx < 0) {
        if (rc.root.space == VarnodeSpace::Const ||
            (rc.root.space == VarnodeSpace::Register &&
             !reg_written_between(std::min(plan.first_load_idx, rc.read_idx),
                                  std::max(plan.first_load_idx, rc.read_idx), rc.root))) {
          out_rhs = rc.root;
          return true;
        }
        return false;
      }
      if (static_cast<size_t>(rc.def_idx) < plan.first_load_idx &&
          !plan.has_pre_store_load(static_cast<size_t>(rc.def_idx)) &&
          !varnode_written_between(static_cast<size_t>(rc.def_idx) + 1, std::max(rc.read_idx, plan.first_load_idx),
                                   rc.root)) {
        out_rhs = rc.root;
        return true;
      }
      return false;
    };

    const ResolvedCopy val_rc = resolve_copies(st_idx, st_op.inputs[2]);
    if (val_rc.def_idx < 0) {
      PCodeVarnode rhs_vn;
      if (is_early_rhs(st_idx, st_op.inputs[2], rhs_vn)) {
        plan.kind = LockedAtomicKind::Rmw;
        plan.rmw_op = llvm::AtomicRMWInst::Xchg;
        plan.rmw_rhs = rhs_vn;
        return plan;
      }
      return {};
    }

    const auto& dop = ops[static_cast<size_t>(val_rc.def_idx)];
    const auto dopc = static_cast<ghidra::OpCode>(dop.opcode);
    if (dop.inputs.size() >= 2) {
      auto match_op = [&](llvm::AtomicRMWInst::BinOp bop, bool commutative) -> bool {
        PCodeVarnode rhs_vn;
        if (is_pre_load(static_cast<size_t>(val_rc.def_idx), dop.inputs[0]) &&
            is_early_rhs(static_cast<size_t>(val_rc.def_idx), dop.inputs[1], rhs_vn)) {
          plan.kind = LockedAtomicKind::Rmw;
          plan.rmw_op = bop;
          plan.rmw_rhs = rhs_vn;
          return true;
        }
        if (commutative && is_pre_load(static_cast<size_t>(val_rc.def_idx), dop.inputs[1]) &&
            is_early_rhs(static_cast<size_t>(val_rc.def_idx), dop.inputs[0], rhs_vn)) {
          plan.kind = LockedAtomicKind::Rmw;
          plan.rmw_op = bop;
          plan.rmw_rhs = rhs_vn;
          return true;
        }
        return false;
      };
      switch (dopc) {
        case ghidra::CPUI_INT_ADD:
          if (match_op(llvm::AtomicRMWInst::Add, true)) return plan;
          break;
        case ghidra::CPUI_INT_SUB:
          if (match_op(llvm::AtomicRMWInst::Sub, false)) return plan;
          break;
        case ghidra::CPUI_INT_AND:
          if (match_op(llvm::AtomicRMWInst::And, true)) return plan;
          break;
        case ghidra::CPUI_INT_OR:
          if (match_op(llvm::AtomicRMWInst::Or, true)) return plan;
          break;
        case ghidra::CPUI_INT_XOR:
          if (match_op(llvm::AtomicRMWInst::Xor, true)) return plan;
          break;
        default:
          break;
      }
    }
    return {};
  }

  // Pattern B: LOCK CMPXCHG (single LOAD before CBRANCH comparing expected reg, single STORE inside arm).
  if (loads.size() == 1 && loads[0] < st_idx) {
    const size_t ld_idx = loads[0];
    bool found_cmp = false;
    bool found_cbranch = false;
    PCodeVarnode expected_vn;
    for (size_t k = ld_idx + 1; k < st_idx; ++k) {
      const auto kopc = static_cast<ghidra::OpCode>(ops[k].opcode);
      if ((kopc == ghidra::CPUI_INT_SUB || kopc == ghidra::CPUI_INT_EQUAL) && ops[k].inputs.size() == 2) {
        const ResolvedCopy rc0 = resolve_copies(k, ops[k].inputs[0]);
        const ResolvedCopy rc1 = resolve_copies(k, ops[k].inputs[1]);
        if (rc1.def_idx == static_cast<int>(ld_idx) && rc0.root.space == VarnodeSpace::Register &&
            rc0.root.size == sz && !reg_written_between(ld_idx, k, rc0.root)) {
          found_cmp = true;
          expected_vn = rc0.root;
        } else if (rc0.def_idx == static_cast<int>(ld_idx) && rc1.root.space == VarnodeSpace::Register &&
                   rc1.root.size == sz && !reg_written_between(ld_idx, k, rc1.root)) {
          found_cmp = true;
          expected_vn = rc1.root;
        }
      } else if (kopc == ghidra::CPUI_CBRANCH) {
        found_cbranch = true;
      }
    }
    const ResolvedCopy des_rc = resolve_copies(st_idx, st_op.inputs[2]);
    if (found_cmp && found_cbranch && des_rc.def_idx < 0 &&
        (des_rc.root.space == VarnodeSpace::Const ||
         (des_rc.root.space == VarnodeSpace::Register && !reg_written_between(ld_idx, st_idx, des_rc.root)))) {
      plan.kind = LockedAtomicKind::CmpXchg;
      plan.width_bytes = sz;
      plan.first_load_idx = ld_idx;
      plan.store_idx = st_idx;
      plan.cmp_expected = expected_vn;
      plan.cmp_desired = des_rc.root;
      return plan;
    }
  }
  return {};
}

llvm::Value* compute_atomic_rmw_new_val(llvm::IRBuilder<>& builder, llvm::AtomicRMWInst::BinOp op, llvm::Value* old_val,
                                        llvm::Value* rhs_val) {
  switch (op) {
    case llvm::AtomicRMWInst::Add:
      return builder.CreateAdd(old_val, rhs_val);
    case llvm::AtomicRMWInst::Sub:
      return builder.CreateSub(old_val, rhs_val);
    case llvm::AtomicRMWInst::And:
      return builder.CreateAnd(old_val, rhs_val);
    case llvm::AtomicRMWInst::Or:
      return builder.CreateOr(old_val, rhs_val);
    case llvm::AtomicRMWInst::Xor:
      return builder.CreateXor(old_val, rhs_val);
    default:
      return rhs_val;
  }
}

}  // namespace karyo
