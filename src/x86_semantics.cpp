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
  const unsigned rhs_bw = rhs->getType()->getIntegerBitWidth();
  auto* zero = llvm::ConstantInt::get(ty, 0);
  if (auto* cr = llvm::dyn_cast<llvm::ConstantInt>(rhs)) {
    if (!is_shift_count_defined(cr->getValue(), bw)) return zero;
    if (cr->isZero()) return lhs;
    return builder.CreateShl(lhs, llvm::ConstantInt::get(ty, cr->getValue().getZExtValue()));
  }
  const unsigned cmp_bw = std::max(bw, rhs_bw);
  auto* cmp_ty = llvm::Type::getIntNTy(builder.getContext(), cmp_bw);
  llvm::Value* rhs_cmp = (rhs_bw == cmp_bw) ? rhs : builder.CreateZExt(rhs, cmp_ty);
  llvm::Value* in_range = builder.CreateICmpULT(rhs_cmp, llvm::ConstantInt::get(cmp_ty, bw));
  llvm::Value* rhs_lhs = (rhs_bw == bw) ? rhs : builder.CreateZExtOrTrunc(rhs, ty);
  llvm::Value* safe_rhs = builder.CreateSelect(in_range, rhs_lhs, zero);
  return builder.CreateSelect(in_range, builder.CreateShl(lhs, safe_rhs), zero);
}

llvm::Value* emit_pcode_lshr(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs) {
  auto* ty = lhs->getType();
  const unsigned bw = ty->getIntegerBitWidth();
  const unsigned rhs_bw = rhs->getType()->getIntegerBitWidth();
  auto* zero = llvm::ConstantInt::get(ty, 0);
  if (auto* cr = llvm::dyn_cast<llvm::ConstantInt>(rhs)) {
    if (!is_shift_count_defined(cr->getValue(), bw)) return zero;
    if (cr->isZero()) return lhs;
    return builder.CreateLShr(lhs, llvm::ConstantInt::get(ty, cr->getValue().getZExtValue()));
  }
  const unsigned cmp_bw = std::max(bw, rhs_bw);
  auto* cmp_ty = llvm::Type::getIntNTy(builder.getContext(), cmp_bw);
  llvm::Value* rhs_cmp = (rhs_bw == cmp_bw) ? rhs : builder.CreateZExt(rhs, cmp_ty);
  llvm::Value* in_range = builder.CreateICmpULT(rhs_cmp, llvm::ConstantInt::get(cmp_ty, bw));
  llvm::Value* rhs_lhs = (rhs_bw == bw) ? rhs : builder.CreateZExtOrTrunc(rhs, ty);
  llvm::Value* safe_rhs = builder.CreateSelect(in_range, rhs_lhs, zero);
  return builder.CreateSelect(in_range, builder.CreateLShr(lhs, safe_rhs), zero);
}

llvm::Value* emit_pcode_ashr(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs) {
  auto* ty = lhs->getType();
  const unsigned bw = ty->getIntegerBitWidth();
  const unsigned rhs_bw = rhs->getType()->getIntegerBitWidth();
  llvm::Value* sign_fill = (bw > 1u) ? builder.CreateAShr(lhs, llvm::ConstantInt::get(ty, bw - 1u)) : lhs;
  if (auto* cr = llvm::dyn_cast<llvm::ConstantInt>(rhs)) {
    if (!is_shift_count_defined(cr->getValue(), bw)) return sign_fill;
    if (cr->isZero()) return lhs;
    return builder.CreateAShr(lhs, llvm::ConstantInt::get(ty, cr->getValue().getZExtValue()));
  }
  const unsigned cmp_bw = std::max(bw, rhs_bw);
  auto* cmp_ty = llvm::Type::getIntNTy(builder.getContext(), cmp_bw);
  llvm::Value* rhs_cmp = (rhs_bw == cmp_bw) ? rhs : builder.CreateZExt(rhs, cmp_ty);
  llvm::Value* in_range = builder.CreateICmpULT(rhs_cmp, llvm::ConstantInt::get(cmp_ty, bw));
  llvm::Value* rhs_lhs = (rhs_bw == bw) ? rhs : builder.CreateZExtOrTrunc(rhs, ty);
  llvm::Value* safe_rhs = builder.CreateSelect(in_range, rhs_lhs, llvm::ConstantInt::get(ty, 0));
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

namespace {

constexpr std::array<X86ImpliedFlag, 1> kCF0 = {{{"CF", 0}}};
constexpr std::array<X86ImpliedFlag, 1> kCF1 = {{{"CF", 1}}};
constexpr std::array<X86ImpliedFlag, 1> kPF0 = {{{"PF", 0}}};
constexpr std::array<X86ImpliedFlag, 1> kPF1 = {{{"PF", 1}}};
constexpr std::array<X86ImpliedFlag, 1> kZF0 = {{{"ZF", 0}}};
constexpr std::array<X86ImpliedFlag, 1> kZF1 = {{{"ZF", 1}}};
constexpr std::array<X86ImpliedFlag, 1> kSF0 = {{{"SF", 0}}};
constexpr std::array<X86ImpliedFlag, 1> kSF1 = {{{"SF", 1}}};
constexpr std::array<X86ImpliedFlag, 1> kOF0 = {{{"OF", 0}}};
constexpr std::array<X86ImpliedFlag, 1> kOF1 = {{{"OF", 1}}};
constexpr std::array<X86ImpliedFlag, 2> kCF0ZF0 = {{{"CF", 0}, {"ZF", 0}}};

struct SetccSpec {
  std::string_view mnemonic;
  std::span<const X86ImpliedFlag> when_true;
  std::span<const X86ImpliedFlag> when_false;
};

constexpr std::array<SetccSpec, 30> kSetccTable = {{
    {"seto", kOF1, kOF0},   {"setno", kOF0, kOF1},  {"setb", kCF1, kCF0},  {"setc", kCF1, kCF0},
    {"setnae", kCF1, kCF0}, {"setae", kCF0, kCF1},  {"setnb", kCF0, kCF1}, {"setnc", kCF0, kCF1},
    {"sete", kZF1, kZF0},   {"setz", kZF1, kZF0},   {"setne", kZF0, kZF1}, {"setnz", kZF0, kZF1},
    {"setbe", {}, kCF0ZF0}, {"setna", {}, kCF0ZF0}, {"seta", kCF0ZF0, {}}, {"setnbe", kCF0ZF0, {}},
    {"sets", kSF1, kSF0},   {"setns", kSF0, kSF1},  {"setp", kPF1, kPF0},  {"setpe", kPF1, kPF0},
    {"setnp", kPF0, kPF1},  {"setpo", kPF0, kPF1},  {"setl", {}, {}},      {"setnge", {}, {}},
    {"setge", {}, {}},      {"setnl", {}, {}},      {"setle", {}, kZF0},   {"setng", {}, kZF0},
    {"setg", kZF0, {}},     {"setnle", kZF0, {}},
}};

const SetccSpec* lookup_setcc(std::string_view mnemonic) {
  for (const auto& entry : kSetccTable) {
    if (detail::ascii_iequals(mnemonic, entry.mnemonic)) {
      return &entry;
    }
  }
  return nullptr;
}

}  // namespace

bool is_x86_setcc_mnemonic(std::string_view mnemonic) {
  return lookup_setcc(mnemonic) != nullptr;
}

std::span<const X86ImpliedFlag> x86_setcc_implied_flags(std::string_view mnemonic, bool taken) {
  const SetccSpec* spec = lookup_setcc(mnemonic);
  if (!spec) return {};
  return taken ? spec->when_true : spec->when_false;
}

}  // namespace karyo
