#include <karyo/x86_semantics.hpp>

#include <llvm/IR/Constants.h>

namespace karyo {

llvm::APInt eval_pcode_shl(const llvm::APInt& lhs, const llvm::APInt& rhs) {
  const unsigned bw = lhs.getBitWidth();
  if (!is_shift_count_defined(rhs, bw)) {
    return llvm::APInt(bw, 0);
  }
  return lhs.shl(static_cast<unsigned>(rhs.getLimitedValue(bw)));
}

llvm::APInt eval_pcode_lshr(const llvm::APInt& lhs, const llvm::APInt& rhs) {
  const unsigned bw = lhs.getBitWidth();
  if (!is_shift_count_defined(rhs, bw)) {
    return llvm::APInt(bw, 0);
  }
  return lhs.lshr(static_cast<unsigned>(rhs.getLimitedValue(bw)));
}

llvm::APInt eval_pcode_ashr(const llvm::APInt& lhs, const llvm::APInt& rhs) {
  const unsigned bw = lhs.getBitWidth();
  if (!is_shift_count_defined(rhs, bw)) {
    return lhs.isNegative() ? llvm::APInt::getAllOnes(bw) : llvm::APInt(bw, 0);
  }
  return lhs.ashr(static_cast<unsigned>(rhs.getLimitedValue(bw)));
}

llvm::Value* emit_pcode_shl(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs) {
  auto* ty = lhs->getType();
  const unsigned bw = ty->getIntegerBitWidth();
  auto* zero = llvm::ConstantInt::get(ty, 0);
  if (auto* cr = llvm::dyn_cast<llvm::ConstantInt>(rhs)) {
    if (!is_shift_count_defined(cr->getValue(), bw)) return zero;
    if (cr->isZero()) return lhs;
    return builder.CreateShl(lhs, cr);
  }
  auto* in_range = builder.CreateICmpULT(rhs, llvm::ConstantInt::get(ty, bw));
  auto* safe_rhs = builder.CreateSelect(in_range, rhs, zero);
  return builder.CreateSelect(in_range, builder.CreateShl(lhs, safe_rhs), zero);
}

llvm::Value* emit_pcode_lshr(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs) {
  auto* ty = lhs->getType();
  const unsigned bw = ty->getIntegerBitWidth();
  auto* zero = llvm::ConstantInt::get(ty, 0);
  if (auto* cr = llvm::dyn_cast<llvm::ConstantInt>(rhs)) {
    if (!is_shift_count_defined(cr->getValue(), bw)) return zero;
    if (cr->isZero()) return lhs;
    return builder.CreateLShr(lhs, cr);
  }
  auto* in_range = builder.CreateICmpULT(rhs, llvm::ConstantInt::get(ty, bw));
  auto* safe_rhs = builder.CreateSelect(in_range, rhs, zero);
  return builder.CreateSelect(in_range, builder.CreateLShr(lhs, safe_rhs), zero);
}

llvm::Value* emit_pcode_ashr(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs) {
  auto* ty = lhs->getType();
  const unsigned bw = ty->getIntegerBitWidth();
  if (auto* cr = llvm::dyn_cast<llvm::ConstantInt>(rhs)) {
    unsigned clamped = clamped_ashr_count(cr->getValue().getLimitedValue(bw), bw);
    if (clamped == 0u) return lhs;
    return builder.CreateAShr(lhs, llvm::ConstantInt::get(ty, clamped));
  }
  auto* zero = llvm::ConstantInt::get(ty, 0);
  auto* in_range = builder.CreateICmpULT(rhs, llvm::ConstantInt::get(ty, bw));
  auto* safe_rhs = builder.CreateSelect(in_range, rhs, zero);
  auto* sign_fill = (bw > 1u) ? builder.CreateAShr(lhs, llvm::ConstantInt::get(ty, bw - 1u)) : lhs;
  return builder.CreateSelect(in_range, builder.CreateAShr(lhs, safe_rhs), sign_fill);
}

llvm::APInt eval_pcode_piece(const llvm::APInt& hi, const llvm::APInt& lo, unsigned out_bits, unsigned lo_bits) {
  if (lo_bits == 0u) {
    return hi.zextOrTrunc(out_bits);
  }
  llvm::APInt lo_masked = lo.zextOrTrunc(out_bits) & piece_low_mask(out_bits, lo_bits);
  if (lo_bits >= out_bits) {
    return lo_masked;
  }
  llvm::APInt hi_shifted = hi.zextOrTrunc(out_bits).shl(lo_bits);
  return hi_shifted | lo_masked;
}

llvm::Value* emit_pcode_piece(llvm::IRBuilder<>& builder, llvm::Value* hi, llvm::Value* lo, unsigned out_bits,
                              unsigned lo_bits) {
  auto* out_ty = llvm::Type::getIntNTy(builder.getContext(), out_bits);
  if (lo_bits == 0u) {
    return builder.CreateZExtOrTrunc(hi, out_ty);
  }
  llvm::Value* lo_ext = builder.CreateZExtOrTrunc(lo, out_ty);
  if (lo->getType()->getIntegerBitWidth() > lo_bits && lo_bits < out_bits) {
    lo_ext = builder.CreateAnd(lo_ext, llvm::ConstantInt::get(out_ty, piece_low_mask(out_bits, lo_bits)));
  }
  if (lo_bits >= out_bits) {
    return lo_ext;
  }
  llvm::Value* hi_ext = builder.CreateZExtOrTrunc(hi, out_ty);
  llvm::Value* hi_shifted = builder.CreateShl(hi_ext, llvm::ConstantInt::get(out_ty, lo_bits));
  return builder.CreateOr(hi_shifted, lo_ext);
}

llvm::Value* emit_udiv_defined(llvm::IRBuilder<>& builder, llvm::Value* rhs) {
  auto* ty = rhs->getType();
  return builder.CreateICmpNE(rhs, llvm::ConstantInt::get(ty, 0));
}

llvm::Value* emit_sdiv_defined(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs) {
  auto* ty = rhs->getType();
  const unsigned bw = ty->getIntegerBitWidth();
  llvm::Value* nz = builder.CreateICmpNE(rhs, llvm::ConstantInt::get(ty, 0));
  llvm::Value* is_min = builder.CreateICmpEQ(lhs, llvm::ConstantInt::get(ty, llvm::APInt::getSignedMinValue(bw)));
  llvm::Value* is_neg1 = builder.CreateICmpEQ(rhs, llvm::ConstantInt::get(ty, llvm::APInt::getAllOnes(bw)));
  llvm::Value* not_ovf = builder.CreateNot(builder.CreateAnd(is_min, is_neg1));
  return builder.CreateAnd(nz, not_ovf);
}

}  // namespace karyo
