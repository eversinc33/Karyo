#include <karyo/x86_semantics.hpp>

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>

#include <bit>

namespace karyo {

namespace {

bool is_shift_count_provably_in_range(const llvm::Value* rhs, unsigned bw) {
  if (bw == 0u || !rhs) return false;
  const llvm::Value* v = rhs;
  while (const auto* z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    v = z->getOperand(0);
  }
  if (!v->getType()->isIntegerTy()) return false;
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return ci->getValue().ult(bw);
  }
  const unsigned vbw = v->getType()->getIntegerBitWidth();
  if (vbw < 64u && (uint64_t{1} << vbw) <= bw) {
    return true;
  }
  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getOpcode() == llvm::Instruction::And) {
    if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && c0->getValue().ult(bw)) {
      return true;
    }
    if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->getValue().ult(bw)) {
      return true;
    }
  }
  return false;
}

llvm::Value* strip_zext(llvm::Value* v) {
  for (unsigned steps = 0; steps < 16u; ++steps) {
    auto* z = llvm::dyn_cast<llvm::ZExtInst>(v);
    if (!z) break;
    v = z->getOperand(0);
  }
  return v;
}

struct MaskedCountInfo {
  llvm::Value* narrow_cnt = nullptr;
  llvm::Value* base = nullptr;
  bool is_full_mod_mask = false;
};

bool extract_masked_count(llvm::Value* v, unsigned bw, MaskedCountInfo& out) {
  if (!v || bw < 4u || (bw & (bw - 1u)) != 0u) return false;
  const unsigned log2_bw = static_cast<unsigned>(std::countr_zero(bw));
  llvm::Value* u = strip_zext(v);
  if (!u->getType()->isIntegerTy()) return false;
  out.narrow_cnt = u;
  out.base = u;
  out.is_full_mod_mask = false;

  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(u); bo && bo->getOpcode() == llvm::Instruction::And) {
    llvm::Value* x = nullptr;
    const llvm::ConstantInt* c = nullptr;
    if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
      x = bo->getOperand(0);
      c = c1;
    } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
      x = bo->getOperand(1);
      c = c0;
    }
    if (c && c->getValue().ult(bw)) {
      if (c->getValue().getLimitedValue() == bw - 1u) {
        out.is_full_mod_mask = true;
        llvm::Value* b = x;
        llvm::SmallPtrSet<const llvm::Value*, 8> visited;
        for (unsigned steps = 0; steps < 16u && visited.insert(b).second; ++steps) {
          if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(b)) {
            b = tr->getOperand(0);
          } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(b);
                     ze && ze->getOperand(0)->getType()->getIntegerBitWidth() >= log2_bw) {
            b = ze->getOperand(0);
          } else {
            break;
          }
        }
        out.base = b;
      }
      return true;
    }
  }

  const unsigned ubw = u->getType()->getIntegerBitWidth();
  if (ubw < 64u && (uint64_t{1} << ubw) <= bw) {
    out.is_full_mod_mask = (ubw == log2_bw);
    return true;
  }
  return false;
}

bool counts_equivalent(const MaskedCountInfo& a, const MaskedCountInfo& b) {
  if (a.narrow_cnt == b.narrow_cnt) return true;
  return a.is_full_mod_mask && b.is_full_mod_mask && a.base == b.base;
}

bool match_fwd_shift(llvm::Value* v, unsigned bw, bool is_shl, llvm::Value*& out_val, MaskedCountInfo& out_cnt) {
  const unsigned expected_opc = is_shl ? llvm::Instruction::Shl : llvm::Instruction::LShr;
  // Direct unguarded shift with provably in-range count.
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getOpcode() == expected_opc) {
    if (extract_masked_count(bo->getOperand(1), bw, out_cnt)) {
      out_val = bo->getOperand(0);
      return true;
    }
    return false;
  }
  // Guarded emit_pcode_shl/lshr form: select(ult(c, bw), shift(val, select(ult(c, bw), c, 0)), 0).
  auto* sel = llvm::dyn_cast<llvm::SelectInst>(v);
  if (!sel) return false;
  auto* false_ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
  if (!false_ci || !false_ci->isZero()) return false;
  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(sel->getTrueValue());
  if (!bo || bo->getOpcode() != expected_opc) return false;
  auto* icmp = llvm::dyn_cast<llvm::ICmpInst>(sel->getCondition());
  if (!icmp) return false;
  llvm::ICmpInst::Predicate pred = icmp->getPredicate();
  llvm::Value* cmp_lhs = icmp->getOperand(0);
  llvm::Value* cmp_rhs = icmp->getOperand(1);
  if (llvm::isa<llvm::ConstantInt>(cmp_lhs) && !llvm::isa<llvm::ConstantInt>(cmp_rhs)) {
    std::swap(cmp_lhs, cmp_rhs);
    pred = icmp->getSwappedPredicate();
  }
  auto* cmp_bw = llvm::dyn_cast<llvm::ConstantInt>(cmp_rhs);
  if (pred != llvm::ICmpInst::ICMP_ULT || !cmp_bw || cmp_bw->getValue().getLimitedValue() != bw) return false;
  MaskedCountInfo cmp_cnt;
  if (!extract_masked_count(cmp_lhs, bw, cmp_cnt)) return false;

  llvm::Value* sh_amt = bo->getOperand(1);
  if (auto* amt_sel = llvm::dyn_cast<llvm::SelectInst>(sh_amt); amt_sel && amt_sel->getCondition() == icmp) {
    sh_amt = amt_sel->getTrueValue();
  }
  MaskedCountInfo amt_cnt;
  if (!extract_masked_count(sh_amt, bw, amt_cnt) || !counts_equivalent(cmp_cnt, amt_cnt)) return false;
  out_val = bo->getOperand(0);
  out_cnt = cmp_cnt;
  return true;
}

bool match_rev_shift(llvm::Value* v, unsigned bw, bool is_shl, const MaskedCountInfo& fwd_cnt, llvm::Value*& out_val) {
  auto* sel = llvm::dyn_cast<llvm::SelectInst>(v);
  if (!sel) return false;

  bool zero_when_cond_true = false;
  llvm::Value* active_arm = nullptr;
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue()); ci && ci->isZero()) {
    zero_when_cond_true = true;
    active_arm = sel->getFalseValue();
  } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue()); ci && ci->isZero()) {
    zero_when_cond_true = false;
    active_arm = sel->getTrueValue();
  } else {
    return false;
  }

  const unsigned expected_opc = is_shl ? llvm::Instruction::Shl : llvm::Instruction::LShr;
  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(active_arm);
  if (!bo || bo->getOpcode() != expected_opc) return false;

  auto* icmp = llvm::dyn_cast<llvm::ICmpInst>(sel->getCondition());
  if (!icmp) return false;

  auto matches_cnt = [&](llvm::Value* candidate) -> bool {
    MaskedCountInfo ci;
    return extract_masked_count(candidate, bw, ci) && counts_equivalent(fwd_cnt, ci);
  };
  auto matches_bw_minus_cnt = [&](llvm::Value* candidate) -> bool {
    llvm::Value* u = strip_zext(candidate);
    auto* sub = llvm::dyn_cast<llvm::BinaryOperator>(u);
    if (!sub || sub->getOpcode() != llvm::Instruction::Sub) return false;
    auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(sub->getOperand(0));
    if (!c0 || c0->getValue().getLimitedValue() != bw) return false;
    return matches_cnt(sub->getOperand(1));
  };

  llvm::ICmpInst::Predicate pred = icmp->getPredicate();
  llvm::Value* cmp_lhs = icmp->getOperand(0);
  llvm::Value* cmp_rhs = icmp->getOperand(1);
  if (llvm::isa<llvm::ConstantInt>(cmp_lhs) && !llvm::isa<llvm::ConstantInt>(cmp_rhs)) {
    std::swap(cmp_lhs, cmp_rhs);
    pred = icmp->getSwappedPredicate();
  }
  auto* cmp_c = llvm::dyn_cast<llvm::ConstantInt>(cmp_rhs);
  if (!cmp_c) return false;

  bool cond_ok = false;
  if (cmp_c->isZero()) {
    if (pred == llvm::ICmpInst::ICMP_EQ && zero_when_cond_true && matches_cnt(cmp_lhs)) cond_ok = true;
    if (pred == llvm::ICmpInst::ICMP_NE && !zero_when_cond_true && matches_cnt(cmp_lhs)) cond_ok = true;
  } else if (cmp_c->getValue().getLimitedValue() == bw) {
    if (pred == llvm::ICmpInst::ICMP_ULT && !zero_when_cond_true && matches_bw_minus_cnt(cmp_lhs)) cond_ok = true;
    if (pred == llvm::ICmpInst::ICMP_UGE && zero_when_cond_true && matches_bw_minus_cnt(cmp_lhs)) cond_ok = true;
    if (pred == llvm::ICmpInst::ICMP_EQ && zero_when_cond_true && matches_bw_minus_cnt(cmp_lhs)) cond_ok = true;
    if (pred == llvm::ICmpInst::ICMP_NE && !zero_when_cond_true && matches_bw_minus_cnt(cmp_lhs)) cond_ok = true;
  }
  if (!cond_ok) return false;

  llvm::Value* rev_amt = strip_zext(bo->getOperand(1));
  if (auto* amt_sel = llvm::dyn_cast<llvm::SelectInst>(rev_amt); amt_sel && amt_sel->getCondition() == icmp) {
    rev_amt = zero_when_cond_true ? amt_sel->getFalseValue() : amt_sel->getTrueValue();
  }
  if (!matches_bw_minus_cnt(rev_amt)) return false;

  out_val = bo->getOperand(0);
  return true;
}

bool same_value_or_trunc(llvm::Value* x, llvm::Value* y) {
  if (x == y) return true;
  auto* tx = llvm::dyn_cast<llvm::TruncInst>(x);
  auto* ty = llvm::dyn_cast<llvm::TruncInst>(y);
  return tx && ty && tx->getType() == ty->getType() && tx->getOperand(0) == ty->getOperand(0);
}

}  // namespace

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
  if (is_shift_count_provably_in_range(rhs, bw)) {
    llvm::Value* rhs_lhs = (rhs_bw == bw) ? rhs : builder.CreateZExtOrTrunc(rhs, ty);
    return builder.CreateShl(lhs, rhs_lhs);
  }
  const unsigned cmp_bw = std::max(bw, rhs_bw);
  auto* cmp_ty = llvm::Type::getIntNTy(builder.getContext(), cmp_bw);
  llvm::Value* rhs_cmp = (rhs_bw == cmp_bw) ? rhs : builder.CreateZExt(rhs, cmp_ty);
  llvm::Value* in_range = builder.CreateICmpULT(rhs_cmp, llvm::ConstantInt::get(cmp_ty, bw));
  llvm::Value* rhs_lhs = (cmp_bw == bw) ? rhs_cmp : builder.CreateZExtOrTrunc(rhs, ty);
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
  if (is_shift_count_provably_in_range(rhs, bw)) {
    llvm::Value* rhs_lhs = (rhs_bw == bw) ? rhs : builder.CreateZExtOrTrunc(rhs, ty);
    return builder.CreateLShr(lhs, rhs_lhs);
  }
  const unsigned cmp_bw = std::max(bw, rhs_bw);
  auto* cmp_ty = llvm::Type::getIntNTy(builder.getContext(), cmp_bw);
  llvm::Value* rhs_cmp = (rhs_bw == cmp_bw) ? rhs : builder.CreateZExt(rhs, cmp_ty);
  llvm::Value* in_range = builder.CreateICmpULT(rhs_cmp, llvm::ConstantInt::get(cmp_ty, bw));
  llvm::Value* rhs_lhs = (cmp_bw == bw) ? rhs_cmp : builder.CreateZExtOrTrunc(rhs, ty);
  llvm::Value* safe_rhs = builder.CreateSelect(in_range, rhs_lhs, zero);
  return builder.CreateSelect(in_range, builder.CreateLShr(lhs, safe_rhs), zero);
}

llvm::Value* emit_pcode_ashr(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs) {
  auto* ty = lhs->getType();
  const unsigned bw = ty->getIntegerBitWidth();
  const unsigned rhs_bw = rhs->getType()->getIntegerBitWidth();
  if (auto* cr = llvm::dyn_cast<llvm::ConstantInt>(rhs)) {
    if (!is_shift_count_defined(cr->getValue(), bw)) {
      return (bw > 1u) ? builder.CreateAShr(lhs, llvm::ConstantInt::get(ty, bw - 1u)) : lhs;
    }
    if (cr->isZero()) return lhs;
    return builder.CreateAShr(lhs, llvm::ConstantInt::get(ty, cr->getValue().getZExtValue()));
  }
  if (is_shift_count_provably_in_range(rhs, bw)) {
    llvm::Value* rhs_lhs = (rhs_bw == bw) ? rhs : builder.CreateZExtOrTrunc(rhs, ty);
    return builder.CreateAShr(lhs, rhs_lhs);
  }
  llvm::Value* sign_fill = (bw > 1u) ? builder.CreateAShr(lhs, llvm::ConstantInt::get(ty, bw - 1u)) : lhs;
  const unsigned cmp_bw = std::max(bw, rhs_bw);
  auto* cmp_ty = llvm::Type::getIntNTy(builder.getContext(), cmp_bw);
  llvm::Value* rhs_cmp = (rhs_bw == cmp_bw) ? rhs : builder.CreateZExt(rhs, cmp_ty);
  llvm::Value* in_range = builder.CreateICmpULT(rhs_cmp, llvm::ConstantInt::get(cmp_ty, bw));
  llvm::Value* rhs_lhs = (cmp_bw == bw) ? rhs_cmp : builder.CreateZExtOrTrunc(rhs, ty);
  llvm::Value* safe_rhs = builder.CreateSelect(in_range, rhs_lhs, llvm::ConstantInt::get(ty, 0));
  return builder.CreateSelect(in_range, builder.CreateAShr(lhs, safe_rhs), sign_fill);
}

llvm::Value* try_fold_funnel_shift_or(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs,
                                      const llvm::Instruction* ctx_inst, const llvm::DominatorTree* dt) {
  if (!lhs || !rhs || !lhs->getType()->isIntegerTy() || lhs->getType() != rhs->getType()) return nullptr;
  auto* ty = lhs->getType();
  const unsigned bw = ty->getIntegerBitWidth();
  if (bw < 4u || bw > 128u || (bw & (bw - 1u)) != 0u) return nullptr;

  auto try_pair = [&](llvm::Value* a_cand, llvm::Value* b_cand) -> llvm::Value* {
    // 1. fshl(A, B, cnt): a_cand = shl(A, cnt), b_cand = select(cnt == 0, 0, lshr(B, bw - cnt))
    {
      llvm::Value *a = nullptr, *b = nullptr;
      MaskedCountInfo cnt;
      if (match_fwd_shift(a_cand, bw, /*is_shl=*/true, a, cnt) &&
          match_rev_shift(b_cand, bw, /*is_shl=*/false, cnt, b)) {
        if (same_value_or_trunc(a, b)) {
          b = a;
        } else if (!llvm::isGuaranteedNotToBePoison(b, /*AC=*/nullptr, ctx_inst, dt)) {
          b = builder.CreateFreeze(b, "fsh.frz");
        }
        llvm::Value* raw_cnt = cnt.is_full_mod_mask ? cnt.base : cnt.narrow_cnt;
        llvm::Value* cnt_w = (raw_cnt->getType() == ty) ? raw_cnt : builder.CreateZExtOrTrunc(raw_cnt, ty);
        return builder.CreateIntrinsic(ty, llvm::Intrinsic::fshl, {a, b, cnt_w});
      }
    }
    // 2. fshr(A, B, cnt): a_cand = lshr(B, cnt), b_cand = select(cnt == 0, 0, shl(A, bw - cnt))
    {
      llvm::Value *a = nullptr, *b = nullptr;
      MaskedCountInfo cnt;
      if (match_fwd_shift(a_cand, bw, /*is_shl=*/false, b, cnt) &&
          match_rev_shift(b_cand, bw, /*is_shl=*/true, cnt, a)) {
        if (same_value_or_trunc(a, b)) {
          a = b;
        } else if (!llvm::isGuaranteedNotToBePoison(a, /*AC=*/nullptr, ctx_inst, dt)) {
          a = builder.CreateFreeze(a, "fsh.frz");
        }
        llvm::Value* raw_cnt = cnt.is_full_mod_mask ? cnt.base : cnt.narrow_cnt;
        llvm::Value* cnt_w = (raw_cnt->getType() == ty) ? raw_cnt : builder.CreateZExtOrTrunc(raw_cnt, ty);
        return builder.CreateIntrinsic(ty, llvm::Intrinsic::fshr, {a, b, cnt_w});
      }
    }
    return nullptr;
  };

  if (llvm::Value* res = try_pair(lhs, rhs)) return res;
  return try_pair(rhs, lhs);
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
