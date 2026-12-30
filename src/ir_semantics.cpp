#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <climits>
#include <functional>
#include <limits>

namespace karyo::ir {

namespace {

std::optional<llvm::APInt> eval_binary_op_impl(unsigned opc, const llvm::APInt& a, const llvm::APInt& b,
                                               bool* saw_overshift, unsigned max_bits) {
  unsigned bw = a.getBitWidth();
  if (bw == 0 || (max_bits > 0 && bw > max_bits) || b.getBitWidth() != bw) return std::nullopt;
  switch (opc) {
    case llvm::Instruction::Add:
      return a + b;
    case llvm::Instruction::Sub:
      return a - b;
    case llvm::Instruction::Mul:
      return a * b;
    case llvm::Instruction::UDiv:
      if (!is_udiv_defined(b)) return std::nullopt;
      return a.udiv(b);
    case llvm::Instruction::SDiv:
      if (!is_sdiv_defined(a, b)) return std::nullopt;
      return a.sdiv(b);
    case llvm::Instruction::URem:
      if (!is_udiv_defined(b)) return std::nullopt;
      return a.urem(b);
    case llvm::Instruction::SRem:
      if (!is_sdiv_defined(a, b)) return std::nullopt;
      return a.srem(b);
    case llvm::Instruction::And:
      return a & b;
    case llvm::Instruction::Or:
      return a | b;
    case llvm::Instruction::Xor:
      return a ^ b;
    case llvm::Instruction::Shl:
      if (!is_shift_count_defined(b, bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.shl(b);
    case llvm::Instruction::LShr:
      if (!is_shift_count_defined(b, bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.lshr(b);
    case llvm::Instruction::AShr:
      if (!is_shift_count_defined(b, bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.ashr(b);
    default:
      return std::nullopt;
  }
}

std::optional<llvm::APInt> eval_cast_op_impl(unsigned opc, const llvm::APInt& src, unsigned dst_bits,
                                             unsigned max_bits) {
  unsigned src_bits = src.getBitWidth();
  if (src_bits == 0 || dst_bits == 0 || (max_bits > 0 && (src_bits > max_bits || dst_bits > max_bits))) {
    return std::nullopt;
  }
  switch (opc) {
    case llvm::Instruction::ZExt:
      if (dst_bits < src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.zext(dst_bits);
    case llvm::Instruction::SExt:
      if (dst_bits < src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.sext(dst_bits);
    case llvm::Instruction::Trunc:
      if (dst_bits > src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.trunc(dst_bits);
    case llvm::Instruction::PtrToInt:
    case llvm::Instruction::IntToPtr:
      return src.zextOrTrunc(dst_bits);
    case llvm::Instruction::BitCast:
      if (dst_bits != src_bits) return std::nullopt;
      return src;
    default:
      return std::nullopt;
  }
}

bool flag_bool_is_poison_enabled(const llvm::IntrinsicInst& intr, unsigned arg_idx,
                                 bool* out_definitely_true = nullptr) {
  if (out_definitely_true) *out_definitely_true = false;
  if (intr.arg_size() <= arg_idx) return true;
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(intr.getArgOperand(arg_idx))) {
    const bool is_one = ci->isOne();
    if (out_definitely_true) *out_definitely_true = is_one;
    return is_one;
  }
  return true;
}

}  // namespace

bool has_poison_flags_violated(const llvm::BinaryOperator& bo, const llvm::APInt& a, const llvm::APInt& b,
                               const llvm::APInt& res) {
  if (const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(&bo); pdo && pdo->isDisjoint()) {
    if ((a & b) != 0) return true;
  }
  const unsigned opc = bo.getOpcode();
  if (const auto* ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(&bo)) {
    bool ov = false;
    if (ob->hasNoUnsignedWrap()) {
      switch (opc) {
        case llvm::Instruction::Add:
          (void)a.uadd_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Sub:
          if (a.ult(b)) return true;
          break;
        case llvm::Instruction::Mul:
          (void)a.umul_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Shl:
          if (b.uge(a.getBitWidth())) return false;
          if (res.lshr(b) != a) return true;
          break;
        default:
          break;
      }
    }
    if (ob->hasNoSignedWrap()) {
      switch (opc) {
        case llvm::Instruction::Add:
          (void)a.sadd_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Sub:
          (void)a.ssub_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Mul:
          (void)a.smul_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Shl:
          if (b.uge(a.getBitWidth())) return false;
          if (res.ashr(b) != a) return true;
          break;
        default:
          break;
      }
    }
  }
  if (const auto* peo = llvm::dyn_cast<llvm::PossiblyExactOperator>(&bo); peo && peo->isExact()) {
    switch (opc) {
      case llvm::Instruction::UDiv:
        if (b.isZero()) return false;
        if (!a.urem(b).isZero()) return true;
        break;
      case llvm::Instruction::SDiv:
        if (b.isZero()) return false;
        if (!a.srem(b).isZero()) return true;
        break;
      case llvm::Instruction::LShr:
      case llvm::Instruction::AShr:
        if (b.uge(a.getBitWidth())) return false;
        if (res.shl(b) != a) return true;
        break;
      default:
        break;
    }
  }
  return false;
}

bool has_cast_poison_flags(const llvm::CastInst& ci) {
  if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(&ci); nni && nni->hasNonNeg()) {
    return true;
  }
  if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(&ci)) {
    return trunc->hasNoUnsignedWrap() || trunc->hasNoSignedWrap();
  }
  return false;
}

std::optional<llvm::APInt> eval_binary_inst(const llvm::BinaryOperator& bo, const llvm::APInt& a, const llvm::APInt& b,
                                            bool* saw_overshift, unsigned max_bits) {
  auto res = eval_binary_op_impl(bo.getOpcode(), a, b, saw_overshift, max_bits);
  if (!res || has_poison_flags_violated(bo, a, b, *res)) return std::nullopt;
  return res;
}

std::optional<llvm::APInt> eval_cast_inst(const llvm::CastInst& ci, const llvm::APInt& src, unsigned dst_bits,
                                          unsigned max_bits) {
  if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(&ci); nni && nni->hasNonNeg()) {
    if (src.isNegative()) return std::nullopt;
  }
  auto res = eval_cast_op_impl(ci.getOpcode(), src, dst_bits, max_bits);
  if (!res) return std::nullopt;
  if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(&ci)) {
    unsigned src_bits = src.getBitWidth();
    if (trunc->hasNoUnsignedWrap() && res->zext(src_bits) != src) return std::nullopt;
    if (trunc->hasNoSignedWrap() && res->sext(src_bits) != src) return std::nullopt;
  }
  return res;
}

bool eval_icmp_op(llvm::CmpInst::Predicate pred, const llvm::APInt& a, const llvm::APInt& b) {
  return llvm::ICmpInst::compare(a, b, pred);
}

llvm::KnownBits eval_binary_known_bits(const llvm::BinaryOperator& bo, const llvm::KnownBits& lhs,
                                       const llvm::KnownBits& rhs, bool& out_may_be_poison) {
  out_may_be_poison = false;
  const unsigned bw = lhs.getBitWidth();
  if (bw == 0 || rhs.getBitWidth() != bw || lhs.hasConflict() || rhs.hasConflict()) {
    out_may_be_poison = true;
    return llvm::KnownBits(bw > 0 ? bw : 1);
  }

  llvm::KnownBits kb(bw);
  const unsigned opc = bo.getOpcode();
  switch (opc) {
    case llvm::Instruction::And:
      kb = lhs & rhs;
      break;
    case llvm::Instruction::Or:
      if (const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(&bo); pdo && pdo->isDisjoint()) {
        if (!llvm::KnownBits::haveNoCommonBitsSet(lhs, rhs)) out_may_be_poison = true;
      }
      kb = lhs | rhs;
      break;
    case llvm::Instruction::Xor:
      kb = lhs ^ rhs;
      break;
    case llvm::Instruction::Add: {
      if (bo.hasNoUnsignedWrap()) {
        bool ov = false;
        (void)lhs.getMaxValue().uadd_ov(rhs.getMaxValue(), ov);
        if (ov) out_may_be_poison = true;
      }
      if (bo.hasNoSignedWrap()) {
        bool ov_lo = false;
        bool ov_hi = false;
        (void)lhs.getSignedMinValue().sadd_ov(rhs.getSignedMinValue(), ov_lo);
        (void)lhs.getSignedMaxValue().sadd_ov(rhs.getSignedMaxValue(), ov_hi);
        if (ov_lo || ov_hi) out_may_be_poison = true;
      }
      kb = llvm::KnownBits::computeForAddSub(/*Add=*/true, /*NSW=*/false, /*NUW=*/false, lhs, rhs);
      break;
    }
    case llvm::Instruction::Sub: {
      if (bo.hasNoUnsignedWrap() && lhs.getMinValue().ult(rhs.getMaxValue())) {
        out_may_be_poison = true;
      }
      if (bo.hasNoSignedWrap()) {
        bool ov_lo = false;
        bool ov_hi = false;
        (void)lhs.getSignedMinValue().ssub_ov(rhs.getSignedMaxValue(), ov_lo);
        (void)lhs.getSignedMaxValue().ssub_ov(rhs.getSignedMinValue(), ov_hi);
        if (ov_lo || ov_hi) out_may_be_poison = true;
      }
      kb = llvm::KnownBits::computeForAddSub(/*Add=*/false, /*NSW=*/false, /*NUW=*/false, lhs, rhs);
      break;
    }
    case llvm::Instruction::Mul: {
      if (bo.hasNoUnsignedWrap()) {
        bool ov = false;
        (void)lhs.getMaxValue().umul_ov(rhs.getMaxValue(), ov);
        if (ov) out_may_be_poison = true;
      }
      if (bo.hasNoSignedWrap()) {
        const llvm::APInt a_lo = lhs.getSignedMinValue();
        const llvm::APInt a_hi = lhs.getSignedMaxValue();
        const llvm::APInt b_lo = rhs.getSignedMinValue();
        const llvm::APInt b_hi = rhs.getSignedMaxValue();
        bool ov0 = false;
        bool ov1 = false;
        bool ov2 = false;
        bool ov3 = false;
        (void)a_lo.smul_ov(b_lo, ov0);
        (void)a_lo.smul_ov(b_hi, ov1);
        (void)a_hi.smul_ov(b_lo, ov2);
        (void)a_hi.smul_ov(b_hi, ov3);
        if (ov0 || ov1 || ov2 || ov3) out_may_be_poison = true;
      }
      kb = llvm::KnownBits::mul(lhs, rhs);
      break;
    }
    case llvm::Instruction::Shl:
    case llvm::Instruction::LShr:
    case llvm::Instruction::AShr: {
      const llvm::APInt min_sh = rhs.getMinValue();
      const llvm::APInt max_sh = rhs.getMaxValue();
      if (min_sh.uge(bw)) {
        out_may_be_poison = true;
        return llvm::KnownBits(bw);
      }
      if (max_sh.uge(bw)) {
        out_may_be_poison = true;
      } else {
        const unsigned max_amt = static_cast<unsigned>(max_sh.getZExtValue());
        if (opc == llvm::Instruction::Shl) {
          if (bo.hasNoUnsignedWrap() && lhs.countMinLeadingZeros() < max_amt) out_may_be_poison = true;
          if (bo.hasNoSignedWrap() && lhs.countMinSignBits() <= max_amt) out_may_be_poison = true;
        } else if (const auto* peo = llvm::dyn_cast<llvm::PossiblyExactOperator>(&bo); peo && peo->isExact()) {
          if (lhs.countMinTrailingZeros() < max_amt) out_may_be_poison = true;
        }
      }
      if (opc == llvm::Instruction::Shl) {
        kb = llvm::KnownBits::shl(lhs, rhs, /*NUW=*/false, /*NSW=*/false, /*ShAmtNonZero=*/false);
      } else if (opc == llvm::Instruction::LShr) {
        kb = llvm::KnownBits::lshr(lhs, rhs, /*ShAmtNonZero=*/false, /*Exact=*/false);
      } else {
        kb = llvm::KnownBits::ashr(lhs, rhs, /*ShAmtNonZero=*/false, /*Exact=*/false);
      }
      break;
    }
    case llvm::Instruction::UDiv:
    case llvm::Instruction::SDiv:
    case llvm::Instruction::URem:
    case llvm::Instruction::SRem: {
      if (rhs.isZero()) {
        out_may_be_poison = true;
        return llvm::KnownBits(bw);
      }
      if (!rhs.isNonZero()) out_may_be_poison = true;
      if (opc == llvm::Instruction::SDiv || opc == llvm::Instruction::SRem) {
        if (lhs.isConstant() && lhs.getConstant().isMinSignedValue() && rhs.isAllOnes()) {
          out_may_be_poison = true;
          return llvm::KnownBits(bw);
        }
        if (lhs.getSignedMinValue().isMinSignedValue() && rhs.Zero.isZero()) {
          out_may_be_poison = true;
        }
      }
      if (const auto* peo = llvm::dyn_cast<llvm::PossiblyExactOperator>(&bo); peo && peo->isExact()) {
        out_may_be_poison = true;
      }
      if (opc == llvm::Instruction::UDiv) {
        kb = llvm::KnownBits::udiv(lhs, rhs, /*Exact=*/false);
      } else if (opc == llvm::Instruction::SDiv) {
        kb = llvm::KnownBits::sdiv(lhs, rhs, /*Exact=*/false);
      } else if (opc == llvm::Instruction::URem) {
        kb = llvm::KnownBits::urem(lhs, rhs);
      } else {
        kb = llvm::KnownBits::srem(lhs, rhs);
      }
      break;
    }
    default:
      out_may_be_poison = true;
      return llvm::KnownBits(bw);
  }

  if (kb.hasConflict()) {
    out_may_be_poison = true;
    kb.resetAll();
  }
  return kb;
}

std::optional<llvm::KnownBits> eval_cast_known_bits(const llvm::CastInst& ci, const llvm::KnownBits& src,
                                                    unsigned dst_bits, bool& out_may_be_poison) {
  out_may_be_poison = false;
  const unsigned src_bits = src.getBitWidth();
  if (src_bits == 0 || dst_bits == 0 || src.hasConflict()) {
    out_may_be_poison = true;
    return std::nullopt;
  }
  if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(&ci); nni && nni->hasNonNeg()) {
    if (!src.isNonNegative()) out_may_be_poison = true;
  }
  switch (ci.getOpcode()) {
    case llvm::Instruction::ZExt:
      if (dst_bits <= src_bits) {
        out_may_be_poison = true;
        return std::nullopt;
      }
      return src.zext(dst_bits);
    case llvm::Instruction::SExt:
      if (dst_bits <= src_bits) {
        out_may_be_poison = true;
        return std::nullopt;
      }
      return src.sext(dst_bits);
    case llvm::Instruction::Trunc:
      if (dst_bits >= src_bits) {
        out_may_be_poison = true;
        return std::nullopt;
      }
      if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(&ci)) {
        if (trunc->hasNoUnsignedWrap() && src.countMinLeadingZeros() < src_bits - dst_bits) {
          out_may_be_poison = true;
        }
        if (trunc->hasNoSignedWrap() && src.countMinSignBits() < src_bits - dst_bits + 1) {
          out_may_be_poison = true;
        }
      }
      return src.trunc(dst_bits);
    case llvm::Instruction::BitCast:
      if (dst_bits != src_bits) {
        out_may_be_poison = true;
        return std::nullopt;
      }
      return src;
    default:
      out_may_be_poison = true;
      return std::nullopt;
  }
}

std::optional<bool> eval_icmp_known_bits(llvm::CmpInst::Predicate pred, const llvm::KnownBits& lhs,
                                         const llvm::KnownBits& rhs) {
  if (lhs.getBitWidth() == 0 || lhs.getBitWidth() != rhs.getBitWidth() || lhs.hasConflict() || rhs.hasConflict()) {
    return std::nullopt;
  }
  switch (pred) {
    case llvm::ICmpInst::ICMP_EQ:
      return llvm::KnownBits::eq(lhs, rhs);
    case llvm::ICmpInst::ICMP_NE:
      return llvm::KnownBits::ne(lhs, rhs);
    case llvm::ICmpInst::ICMP_UGT:
      return llvm::KnownBits::ugt(lhs, rhs);
    case llvm::ICmpInst::ICMP_UGE:
      return llvm::KnownBits::uge(lhs, rhs);
    case llvm::ICmpInst::ICMP_ULT:
      return llvm::KnownBits::ult(lhs, rhs);
    case llvm::ICmpInst::ICMP_ULE:
      return llvm::KnownBits::ule(lhs, rhs);
    case llvm::ICmpInst::ICMP_SGT:
      return llvm::KnownBits::sgt(lhs, rhs);
    case llvm::ICmpInst::ICMP_SGE:
      return llvm::KnownBits::sge(lhs, rhs);
    case llvm::ICmpInst::ICMP_SLT:
      return llvm::KnownBits::slt(lhs, rhs);
    case llvm::ICmpInst::ICMP_SLE:
      return llvm::KnownBits::sle(lhs, rhs);
    default:
      return std::nullopt;
  }
}

bool is_overflow_intrinsic(const llvm::IntrinsicInst* ii) {
  return ii && is_overflow_intrinsic(ii->getIntrinsicID());
}

unsigned scalar_intrinsic_value_arity(const llvm::IntrinsicInst* ii) {
  if (!ii || !ii->getType()->isIntegerTy()) return 0;
  const auto id = ii->getIntrinsicID();
  const unsigned data_args = scalar_intrinsic_data_args(id);
  if (data_args == 0) return 0;
  const unsigned expected_args =
      (id == llvm::Intrinsic::ctlz || id == llvm::Intrinsic::cttz || id == llvm::Intrinsic::abs) ? 2u : data_args;
  return ii->arg_size() == expected_args ? data_args : 0u;
}

std::optional<llvm::APInt> eval_overflow_extract(const llvm::ExtractValueInst& ev, const llvm::APInt& a,
                                                 const llvm::APInt& b) {
  if (ev.getNumIndices() != 1 || a.getBitWidth() != b.getBitWidth() || a.getBitWidth() == 0) {
    return std::nullopt;
  }
  unsigned idx = ev.getIndices()[0];
  if (idx > 1) return std::nullopt;
  const auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev.getAggregateOperand());
  if (!intr || intr->arg_size() < 2) return std::nullopt;

  bool ovf = false;
  const auto id = intr->getIntrinsicID();
  llvm::APInt r(a.getBitWidth(), 0);
  if (id == llvm::Intrinsic::uadd_with_overflow) r = a.uadd_ov(b, ovf);
  else if (id == llvm::Intrinsic::sadd_with_overflow) r = a.sadd_ov(b, ovf);
  else if (id == llvm::Intrinsic::usub_with_overflow) r = a.usub_ov(b, ovf);
  else if (id == llvm::Intrinsic::ssub_with_overflow) r = a.ssub_ov(b, ovf);
  else if (id == llvm::Intrinsic::umul_with_overflow) r = a.umul_ov(b, ovf);
  else if (id == llvm::Intrinsic::smul_with_overflow) r = a.smul_ov(b, ovf);
  else return std::nullopt;
  return (idx == 0) ? r : llvm::APInt(1, ovf ? 1 : 0);
}

std::optional<llvm::APInt> eval_scalar_intrinsic(const llvm::IntrinsicInst& intr, const llvm::APInt& a,
                                                 const llvm::APInt* b, const llvm::APInt* c,
                                                 bool* out_poison_flag_violated) {
  if (out_poison_flag_violated) *out_poison_flag_violated = false;
  const unsigned bw = a.getBitWidth();
  if (bw == 0) return std::nullopt;
  switch (intr.getIntrinsicID()) {
    case llvm::Intrinsic::ctpop:
      return llvm::APInt(bw, a.popcount());
    case llvm::Intrinsic::ctlz: {
      bool definite_poison = false;
      if (a.isZero() && flag_bool_is_poison_enabled(intr, 1, &definite_poison)) {
        if (out_poison_flag_violated) *out_poison_flag_violated = definite_poison;
        return std::nullopt;
      }
      return llvm::APInt(bw, a.countl_zero());
    }
    case llvm::Intrinsic::cttz: {
      bool definite_poison = false;
      if (a.isZero() && flag_bool_is_poison_enabled(intr, 1, &definite_poison)) {
        if (out_poison_flag_violated) *out_poison_flag_violated = definite_poison;
        return std::nullopt;
      }
      return llvm::APInt(bw, a.countr_zero());
    }
    case llvm::Intrinsic::bswap:
      if (bw % 16 != 0) return std::nullopt;
      return a.byteSwap();
    case llvm::Intrinsic::bitreverse:
      return a.reverseBits();
    case llvm::Intrinsic::smin:
    case llvm::Intrinsic::smax:
    case llvm::Intrinsic::umin:
    case llvm::Intrinsic::umax:
    case llvm::Intrinsic::sadd_sat:
    case llvm::Intrinsic::uadd_sat:
    case llvm::Intrinsic::ssub_sat:
    case llvm::Intrinsic::usub_sat: {
      if (!b || b->getBitWidth() != bw) return std::nullopt;
      const auto id = intr.getIntrinsicID();
      if (id == llvm::Intrinsic::smin) return a.slt(*b) ? a : *b;
      if (id == llvm::Intrinsic::smax) return a.sgt(*b) ? a : *b;
      if (id == llvm::Intrinsic::umin) return a.ult(*b) ? a : *b;
      if (id == llvm::Intrinsic::umax) return a.ugt(*b) ? a : *b;
      if (id == llvm::Intrinsic::sadd_sat) return a.sadd_sat(*b);
      if (id == llvm::Intrinsic::uadd_sat) return a.uadd_sat(*b);
      return (id == llvm::Intrinsic::ssub_sat) ? a.ssub_sat(*b) : a.usub_sat(*b);
    }
    case llvm::Intrinsic::abs: {
      bool definite_poison = false;
      if (a.isMinSignedValue() && flag_bool_is_poison_enabled(intr, 1, &definite_poison)) {
        if (out_poison_flag_violated) *out_poison_flag_violated = definite_poison;
        return std::nullopt;
      }
      return a.isNegative() ? -a : a;
    }
    case llvm::Intrinsic::fshl:
    case llvm::Intrinsic::fshr: {
      if (!b || !c || b->getBitWidth() != bw || c->getBitWidth() != bw) return std::nullopt;
      unsigned amt = static_cast<unsigned>(c->urem(llvm::APInt(bw, bw)).getZExtValue());
      llvm::APInt wide = (a.zext(2 * bw).shl(bw)) | b->zext(2 * bw);
      if (intr.getIntrinsicID() == llvm::Intrinsic::fshl) {
        return wide.shl(amt).extractBits(bw, bw);
      }
      return wide.lshr(amt).extractBits(bw, 0);
    }
    default:
      return std::nullopt;
  }
}

llvm::DenseSet<const llvm::Value*> collect_freeze_cone(const llvm::Function& F) {
  llvm::DenseSet<const llvm::Value*> cone;
  std::vector<const llvm::Value*> work;
  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(&I)) {
        if (const llvm::Value* op = fr->getOperand(0); cone.insert(op).second) {
          work.push_back(op);
        }
      }
    }
  }
  while (!work.empty()) {
    const llvm::Value* v = work.back();
    work.pop_back();
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      for (const llvm::Value* op : inst->operands()) {
        if (cone.insert(op).second) work.push_back(op);
      }
    }
  }
  return cone;
}

std::optional<VA> instruction_va(const llvm::Instruction& I) {
  const llvm::Module* mod = I.getModule();
  if (!mod) return std::nullopt;
  const unsigned kind = mod->getContext().getMDKindID(intrinsics::kMdVa);
  if (const auto* md = I.getMetadata(kind); md && md->getNumOperands() >= 1) {
    if (const auto* cam = llvm::dyn_cast<llvm::ConstantAsMetadata>(md->getOperand(0))) {
      if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue());
          ci && ci->getValue().getActiveBits() <= 64) {
        return ci->getZExtValue();
      }
    }
  }
  return std::nullopt;
}

std::optional<VA> block_entry_va(const llvm::BasicBlock& BB) {
  for (const auto& I : BB) {
    if (llvm::isa<llvm::PHINode>(&I)) continue;
    if (auto va = instruction_va(I)) return va;
  }
  return std::nullopt;
}

llvm::APInt gep_offset_apint(const llvm::DataLayout& dl, const llvm::Value* ptr) {
  return llvm::APInt(dl.getIndexTypeSizeInBits(ptr->getType()), 0);
}

const llvm::Value* unwrap_inttoptr_operand(const llvm::Value* v) {
  if (const auto* itp = llvm::dyn_cast_or_null<llvm::IntToPtrInst>(v)) {
    return itp->getOperand(0);
  }
  if (const auto* ce = llvm::dyn_cast_or_null<llvm::ConstantExpr>(v);
      ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
    return ce->getOperand(0);
  }
  return nullptr;
}

llvm::Value* unwrap_inttoptr_operand(llvm::Value* v) {
  return const_cast<llvm::Value*>(unwrap_inttoptr_operand(static_cast<const llvm::Value*>(v)));
}

std::optional<VA> extract_const_inttoptr_va(const llvm::Value* v, Arch arch) {
  if (!llvm::isa_and_nonnull<llvm::ConstantExpr>(v)) return std::nullopt;
  if (const llvm::Value* iv = unwrap_inttoptr_operand(v)) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(iv); ci && ci->getValue().getActiveBits() <= 64) {
      return mask_va(ci->getZExtValue(), arch);
    }
  }
  return std::nullopt;
}

namespace {

std::optional<VA> extract_const_target_va_impl(const llvm::Value* ptr_val, const llvm::DataLayout& dl, Arch arch,
                                               unsigned depth) {
  if (!ptr_val || depth > 16) return std::nullopt;
  if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(ptr_val)) {
    return extract_const_target_va_impl(bc->getOperand(0), dl, arch, depth + 1);
  }
  if (const llvm::Value* iv = unwrap_inttoptr_operand(ptr_val)) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(iv); ci && ci->getValue().getActiveBits() <= 64) {
      return mask_va(ci->getZExtValue(), arch);
    }
    return std::nullopt;
  }
  if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_val)) {
    if (auto base = extract_const_target_va_impl(gep->getPointerOperand(), dl, arch, depth + 1)) {
      llvm::APInt ap_off = gep_offset_apint(dl, gep);
      if (gep->accumulateConstantOffset(dl, ap_off) && ap_off.isSignedIntN(64)) {
        return mask_va(*base + static_cast<uint64_t>(ap_off.getSExtValue()), arch);
      }
    }
  }
  return std::nullopt;
}

}  // namespace

std::optional<VA> extract_const_target_va(const llvm::Value* ptr_val, const llvm::DataLayout& dl, Arch arch) {
  return extract_const_target_va_impl(ptr_val, dl, arch, 0);
}

llvm::Value* unwrap_target_int_offset(llvm::Value* ptr_op, const llvm::DataLayout& dl, int64_t& extra_const) {
  extra_const = 0;
  std::optional<llvm::APInt> acc;
  while (auto* gep = llvm::dyn_cast_or_null<llvm::GEPOperator>(ptr_op)) {
    const unsigned idx_bits = dl.getIndexTypeSizeInBits(gep->getType());
    if (idx_bits == 0 || idx_bits > 64) return nullptr;
    llvm::APInt ap(idx_bits, 0);
    if (!gep->accumulateConstantOffset(dl, ap)) return nullptr;
    if (!acc) {
      acc = ap;
    } else if (acc->getBitWidth() != idx_bits) {
      return nullptr;
    } else {
      *acc += ap;
    }
    ptr_op = gep->getPointerOperand();
  }
  if (acc) extra_const = acc->getSExtValue();
  return unwrap_inttoptr_operand(ptr_op);
}

llvm::Value* get_mem_ptr_if_as(llvm::Instruction* inst, unsigned addrspace, bool skip_volatile_atomic) {
  auto check = [&](llvm::Value* ptr, unsigned as, bool va) {
    return (as == addrspace && !(skip_volatile_atomic && va)) ? ptr : nullptr;
  };
  if (auto* ld = llvm::dyn_cast_or_null<llvm::LoadInst>(inst))
    return check(ld->getPointerOperand(), ld->getPointerAddressSpace(), ld->isVolatile() || ld->isAtomic());
  if (auto* st = llvm::dyn_cast_or_null<llvm::StoreInst>(inst))
    return check(st->getPointerOperand(), st->getPointerAddressSpace(), st->isVolatile() || st->isAtomic());
  if (auto* rmw = llvm::dyn_cast_or_null<llvm::AtomicRMWInst>(inst))
    return check(rmw->getPointerOperand(), rmw->getPointerAddressSpace(), true);
  if (auto* cx = llvm::dyn_cast_or_null<llvm::AtomicCmpXchgInst>(inst))
    return check(cx->getPointerOperand(), cx->getPointerAddressSpace(), true);
  return nullptr;
}

const llvm::DenseSet<const llvm::BasicBlock*>& CfgReachabilityCache::non_empty_reachable_bbs(
    const llvm::BasicBlock* start) {
  auto it = cache_.find(start);
  if (it != cache_.end()) return it->second;
  llvm::DenseSet<const llvm::BasicBlock*> reach;
  std::vector<const llvm::BasicBlock*> work;
  for (const llvm::BasicBlock* succ : llvm::successors(start)) {
    if (succ && reach.insert(succ).second) work.push_back(succ);
  }
  while (!work.empty()) {
    const llvm::BasicBlock* cur = work.back();
    work.pop_back();
    for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
      if (succ && reach.insert(succ).second) work.push_back(succ);
    }
  }
  return cache_.emplace(start, std::move(reach)).first->second;
}

bool CfgReachabilityCache::can_reach_inst(const llvm::Instruction* src, const llvm::Instruction* dst) {
  if (!src || !dst || !src->getParent() || !dst->getParent()) return false;
  const llvm::BasicBlock* sbb = src->getParent();
  const llvm::BasicBlock* dbb = dst->getParent();
  if (sbb == dbb && src->comesBefore(dst)) return true;
  return non_empty_reachable_bbs(sbb).contains(dbb);
}

namespace {

void refine_range_from_edge(const llvm::Value* v, const llvm::BasicBlock* pred, const llvm::BasicBlock* succ,
                            llvm::ConstantRange& r, bool strict_noundef = false) {
  if (!v || !pred || !succ || r.isEmptySet() || llvm::isa<llvm::UndefValue>(v)) return;
  const auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
  if (!br || !br->isConditional()) return;
  if (strict_noundef && !llvm::isGuaranteedNotToBeUndef(v, /*AC=*/nullptr, br)) return;
  const llvm::BasicBlock* tbb = br->getSuccessor(0);
  const llvm::BasicBlock* fbb = br->getSuccessor(1);
  if (tbb == fbb) return;
  bool edge_true = false;
  if (tbb == succ) edge_true = true;
  else if (fbb == succ) edge_true = false;
  else return;

  const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
  if (!ic) return;
  llvm::CmpInst::Predicate pred_op = edge_true ? ic->getPredicate() : ic->getInversePredicate();
  const llvm::ConstantInt* ci = nullptr;
  if (ic->getOperand(0) == v) {
    ci = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1));
  } else if (ic->getOperand(1) == v) {
    ci = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(0));
    pred_op = llvm::CmpInst::getSwappedPredicate(pred_op);
  }
  if (!ci || ci->getBitWidth() != r.getBitWidth()) return;
  llvm::ConstantRange allowed = llvm::ConstantRange::makeAllowedICmpRegion(pred_op, ci->getValue());
  llvm::ConstantRange inter = r.intersectWith(allowed, llvm::ConstantRange::Unsigned);
  if (!inter.isEmptySet()) {
    r = inter;
  }
}

void refine_range_from_single_pred_chain(const llvm::Value* v, const llvm::BasicBlock* ctx_bb, llvm::ConstantRange& r,
                                         bool strict_noundef = false) {
  if (!ctx_bb || r.isEmptySet()) return;
  const llvm::BasicBlock* cur = ctx_bb;
  llvm::SmallPtrSet<const llvm::BasicBlock*, 8> seen;
  seen.insert(cur);
  for (unsigned hop = 0; hop < 6; ++hop) {
    const llvm::BasicBlock* pred = cur->getSinglePredecessor();
    if (!pred || !seen.insert(pred).second) break;
    refine_range_from_edge(v, pred, cur, r, strict_noundef);
    cur = pred;
  }
}

bool match_const_step_of_phi(const llvm::Value* step_v, const llvm::PHINode* phi, int64_t& out_delta) {
  const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(step_v);
  if (!bo) return false;
  if (bo->getOpcode() == llvm::Instruction::Add) {
    const llvm::ConstantInt* ci = nullptr;
    if (bo->getOperand(0) == phi) ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
    else if (bo->getOperand(1) == phi) ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
    if (!ci || ci->getBitWidth() > 64) return false;
    int64_t d = ci->getValue().getSExtValue();
    if (d == 0 || d == INT64_MIN) return false;
    out_delta = d;
    return true;
  }
  if (bo->getOpcode() == llvm::Instruction::Sub && bo->getOperand(0) == phi) {
    const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
    if (!ci || ci->getBitWidth() > 64) return false;
    int64_t raw = ci->getValue().getSExtValue();
    if (raw == 0 || raw == INT64_MIN) return false;
    out_delta = -raw;
    return true;
  }
  return false;
}

bool match_countdown_step(const llvm::Value* next_v, const llvm::PHINode*& out_kphi, unsigned& out_kbits) {
  if (!next_v || !next_v->getType()->isIntegerTy()) return false;
  const unsigned bw = next_v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return false;

  // Form A: plain `add %kphi, -1` or `sub %kphi, 1`
  auto try_plain_dec = [&](const llvm::Value* v, uint64_t mask, unsigned kbits) -> bool {
    const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (!bo) return false;
    if (bo->getOpcode() == llvm::Instruction::Add) {
      for (unsigned i = 0; i < 2; ++i) {
        const auto* kp = llvm::dyn_cast<llvm::PHINode>(bo->getOperand(i));
        const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1 - i));
        if (kp && ci && ci->getBitWidth() == bw && (ci->getZExtValue() & mask) == mask) {
          out_kphi = kp;
          out_kbits = kbits;
          return true;
        }
      }
    } else if (bo->getOpcode() == llvm::Instruction::Sub) {
      const auto* kp = llvm::dyn_cast<llvm::PHINode>(bo->getOperand(0));
      const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
      if (kp && ci && ci->getBitWidth() == bw && (ci->getZExtValue() & mask) == 1ULL) {
        out_kphi = kp;
        out_kbits = kbits;
        return true;
      }
    }
    return false;
  };

  const uint64_t full_mask = (bw == 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
  if (try_plain_dec(next_v, full_mask, bw)) return true;

  // Form B: masked low-k-bit countdown `and (add %kphi, M), M` where M = (1<<k) - 1
  if (const auto* and_bo = llvm::dyn_cast<llvm::BinaryOperator>(next_v);
      and_bo && and_bo->getOpcode() == llvm::Instruction::And) {
    for (unsigned i = 0; i < 2; ++i) {
      const auto* mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(i));
      if (!mci || mci->getBitWidth() != bw) continue;
      uint64_t mask = mci->getZExtValue();
      if (mask == 0 || (mask & (mask + 1ULL)) != 0) continue;  // Must be contiguous low bits (2^k - 1)
      unsigned kbits = static_cast<unsigned>(llvm::popcount(mask));
      if (kbits == 0 || kbits >= bw) continue;
      if (try_plain_dec(and_bo->getOperand(1 - i), mask, kbits)) return true;
    }
  }
  return false;
}

std::optional<llvm::ConstantRange> try_bound_single_latch_affine_phi(const llvm::PHINode* phi,
                                                                     const llvm::DataLayout& dl, unsigned depth,
                                                                     llvm::DenseSet<const llvm::Value*>* visiting,
                                                                     bool strict_noundef) {
  if (depth == 0 || phi->getNumIncomingValues() != 2) return std::nullopt;
  const llvm::BasicBlock* L = phi->getParent();
  if (!L) return std::nullopt;
  const unsigned bw = phi->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return std::nullopt;

  // Identify preheader edge P -> L and self-loop backedge L -> L.
  const llvm::BasicBlock* P = nullptr;
  llvm::Value* init_v = nullptr;
  llvm::Value* step_v = nullptr;
  for (unsigned i = 0; i < 2; ++i) {
    const llvm::BasicBlock* bb = phi->getIncomingBlock(i);
    if (bb == L) {
      step_v = phi->getIncomingValue(i);
    } else {
      P = bb;
      init_v = phi->getIncomingValue(i);
    }
  }
  if (!P || !init_v || !step_v || P == L) return std::nullopt;

  int64_t delta = 0;
  if (!match_const_step_of_phi(step_v, phi, delta)) return std::nullopt;

  // Match self-loop exit terminator: exit when K_next == 0.
  const auto* br = llvm::dyn_cast<llvm::BranchInst>(L->getTerminator());
  if (!br || !br->isConditional()) return std::nullopt;
  const llvm::BasicBlock* tbb = br->getSuccessor(0);
  const llvm::BasicBlock* fbb = br->getSuccessor(1);
  if ((tbb == L) == (fbb == L)) return std::nullopt;
  const bool continue_on_true = (tbb == L);

  const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
  if (!ic) return std::nullopt;
  llvm::CmpInst::Predicate pred_op = ic->getPredicate();
  const llvm::Value* cmp_lhs = nullptr;
  if (const auto* z = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1)); z && z->isZero()) {
    cmp_lhs = ic->getOperand(0);
  } else if (const auto* z = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(0)); z && z->isZero()) {
    cmp_lhs = ic->getOperand(1);
    pred_op = llvm::CmpInst::getSwappedPredicate(pred_op);
  } else {
    return std::nullopt;
  }
  const bool exits_when_zero = (pred_op == llvm::CmpInst::ICMP_EQ && !continue_on_true) ||
                               (pred_op == llvm::CmpInst::ICMP_NE && continue_on_true);
  if (!exits_when_zero) return std::nullopt;

  const llvm::PHINode* kphi = nullptr;
  unsigned kbits = 0;
  if (!match_countdown_step(cmp_lhs, kphi, kbits)) return std::nullopt;
  if (!kphi || kphi->getParent() != L || kphi->getNumIncomingValues() != 2) return std::nullopt;

  llvm::Value* k_init = nullptr;
  llvm::Value* k_back = nullptr;
  for (unsigned i = 0; i < 2; ++i) {
    if (kphi->getIncomingBlock(i) == L) k_back = kphi->getIncomingValue(i);
    else if (kphi->getIncomingBlock(i) == P) k_init = kphi->getIncomingValue(i);
  }
  if (!k_init || k_back != cmp_lhs) return std::nullopt;
  if (strict_noundef) {
    const llvm::Instruction* p_term = P->getTerminator();
    if (!p_term || !llvm::isGuaranteedNotToBeUndef(k_init, /*AC=*/nullptr, p_term) ||
        !llvm::isGuaranteedNotToBeUndef(cmp_lhs, /*AC=*/nullptr, br)) {
      return std::nullopt;
    }
  }

  llvm::ConstantRange r_k = compute_value_range_native(k_init, dl, depth - 1, visiting, P, strict_noundef);
  refine_range_from_edge(k_init, P, L, r_k, strict_noundef);
  if (r_k.getBitWidth() > kbits) {
    r_k = r_k.truncate(kbits);
  }
  if (r_k.isEmptySet() || r_k.isFullSet() || r_k.isWrappedSet()) return std::nullopt;
  // Soundness: require K_init (mod 2^kbits) >= 1 so the countdown cannot wrap 0 -> 2^k - 1.
  if (r_k.getUnsignedMin().isZero()) return std::nullopt;
  const uint64_t k_max = r_k.getUnsignedMax().getZExtValue();
  const uint64_t max_backedges = k_max - 1ULL;

  llvm::ConstantRange r_init = compute_value_range_native(init_v, dl, depth - 1, visiting, P, strict_noundef);
  refine_range_from_edge(init_v, P, L, r_init, strict_noundef);
  if (r_init.isEmptySet() || r_init.isFullSet() || r_init.isWrappedSet()) return std::nullopt;

  const uint64_t init_lo = r_init.getUnsignedMin().getZExtValue();
  const uint64_t init_hi = r_init.getUnsignedMax().getZExtValue();
  const uint64_t max_val = (bw == 64) ? ~0ULL : ((1ULL << bw) - 1ULL);

  uint64_t out_lo = init_lo;
  uint64_t out_hi = init_hi;
  if (delta > 0) {
    const __uint128_t span = static_cast<__uint128_t>(max_backedges) * static_cast<__uint128_t>(delta);
    const __uint128_t hi128 = static_cast<__uint128_t>(init_hi) + span;
    if (hi128 > max_val) return std::nullopt;
    out_hi = static_cast<uint64_t>(hi128);
  } else {
    const uint64_t abs_d = static_cast<uint64_t>(-delta);
    const __uint128_t span = static_cast<__uint128_t>(max_backedges) * static_cast<__uint128_t>(abs_d);
    if (span > static_cast<__uint128_t>(init_lo)) return std::nullopt;
    out_lo = static_cast<uint64_t>(static_cast<__uint128_t>(init_lo) - span);
  }

  if (out_lo == 0 && out_hi == max_val) {
    return llvm::ConstantRange::getFull(bw);
  }
  return llvm::ConstantRange::getNonEmpty(llvm::APInt(bw, out_lo), llvm::APInt(bw, out_hi) + 1);
}

}  // namespace

llvm::ConstantRange compute_value_range_native(llvm::Value* v, const llvm::DataLayout& dl, unsigned depth,
                                               llvm::DenseSet<const llvm::Value*>* visiting,
                                               const llvm::BasicBlock* ctx_bb, bool strict_noundef) {
  if (!v || !v->getType()->isIntegerTy()) return llvm::ConstantRange::getFull(64);
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0) return llvm::ConstantRange::getFull(64);
  if (bw > 64) return llvm::ConstantRange::getFull(bw);
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return llvm::ConstantRange(ci->getValue());
  }
  if (llvm::isa<llvm::UndefValue>(v)) {
    return llvm::ConstantRange::getFull(bw);
  }

  llvm::DenseSet<const llvm::Value*> local_visiting;
  if (!visiting) visiting = &local_visiting;
  if (!visiting->insert(v).second) {
    return llvm::ConstantRange::getFull(bw);
  }
  struct VisitGuard {
    llvm::DenseSet<const llvm::Value*>* set;
    const llvm::Value* val;
    ~VisitGuard() { set->erase(val); }
  } guard{visiting, v};

  llvm::ConstantRange base_r = llvm::ConstantRange::getFull(bw);
  if (!strict_noundef || llvm::isGuaranteedNotToBeUndef(v)) {
    llvm::KnownBits kb = llvm::computeKnownBits(v, dl);
    base_r = llvm::ConstantRange::fromKnownBits(kb, /*isSigned=*/false);
    if (base_r.isEmptySet()) base_r = llvm::ConstantRange::getFull(bw);
  }
  if (depth == 0) {
    refine_range_from_single_pred_chain(v, ctx_bb, base_r, strict_noundef);
    return base_r;
  }

  llvm::ConstantRange rec_r = llvm::ConstantRange::getFull(bw);
  if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
    if (ctx_bb != nullptr) {
      if (auto bounded = try_bound_single_latch_affine_phi(phi, dl, depth, visiting, strict_noundef)) {
        rec_r = *bounded;
      }
    }
    if (rec_r.isFullSet() && phi->getNumIncomingValues() > 0) {
      llvm::ConstantRange acc = llvm::ConstantRange::getEmpty(bw);
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        const llvm::BasicBlock* pred = phi->getIncomingBlock(i);
        llvm::Value* in_v = phi->getIncomingValue(i);
        const llvm::BasicBlock* in_ctx = ctx_bb ? pred : nullptr;
        llvm::ConstantRange in_r = compute_value_range_native(in_v, dl, depth - 1, visiting, in_ctx, strict_noundef);
        if (ctx_bb != nullptr) {
          refine_range_from_edge(in_v, pred, phi->getParent(), in_r, strict_noundef);
        }
        acc = acc.unionWith(in_r);
        if (acc.isFullSet()) break;
      }
      if (!acc.isEmptySet()) rec_r = acc;
    }
  } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    llvm::ConstantRange rt =
        compute_value_range_native(sel->getTrueValue(), dl, depth - 1, visiting, ctx_bb, strict_noundef);
    llvm::ConstantRange rf =
        compute_value_range_native(sel->getFalseValue(), dl, depth - 1, visiting, ctx_bb, strict_noundef);
    if (!rt.isEmptySet() && !rf.isEmptySet()) {
      rec_r = rt.unionWith(rf);
    }
  } else if (auto* zext = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    if (zext->getSrcTy()->isIntegerTy() && zext->getSrcTy()->getIntegerBitWidth() < bw) {
      llvm::ConstantRange rs =
          compute_value_range_native(zext->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      if (!rs.isEmptySet()) rec_r = rs.zeroExtend(bw);
    }
  } else if (auto* sext = llvm::dyn_cast<llvm::SExtInst>(v)) {
    if (sext->getSrcTy()->isIntegerTy() && sext->getSrcTy()->getIntegerBitWidth() < bw) {
      llvm::ConstantRange rs =
          compute_value_range_native(sext->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      if (!rs.isEmptySet()) rec_r = rs.signExtend(bw);
    }
  } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
    if (tr->getSrcTy()->isIntegerTy() && tr->getSrcTy()->getIntegerBitWidth() > bw) {
      llvm::ConstantRange rs =
          compute_value_range_native(tr->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      if (!rs.isEmptySet()) rec_r = rs.truncate(bw);
    }
  } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bo->getOpcode() == llvm::Instruction::And) {
      llvm::ConstantRange r0 =
          compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      llvm::ConstantRange r1 =
          compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        llvm::APInt amax = r0.getUnsignedMax();
        llvm::APInt bmax = r1.getUnsignedMax();
        llvm::APInt hi = amax.ult(bmax) ? amax : bmax;
        llvm::ConstantRange bound = llvm::ConstantRange::getNonEmpty(llvm::APInt(bw, 0), hi + 1);
        llvm::ConstantRange banded = r0.binaryAnd(r1).intersectWith(bound, llvm::ConstantRange::Unsigned);
        rec_r = banded.isEmptySet() ? bound : banded;

        // Exact narrowing when masking a contiguous interval [lo, hi] with low-k-bit mask M
        // and both endpoints share the same upper bits (lo >> k == hi >> k).
        auto try_tight_low_mask = [&](const llvm::ConstantRange& src, const llvm::ConstantRange& mask_r) {
          const llvm::APInt* mc = mask_r.getSingleElement();
          if (!mc || src.isEmptySet() || src.isFullSet() || src.isWrappedSet()) return;
          uint64_t mask = mc->getZExtValue();
          if (mask == 0 || (mask & (mask + 1ULL)) != 0) return;
          unsigned k = static_cast<unsigned>(llvm::popcount(mask));
          if (k == 0 || k >= bw) return;
          llvm::APInt lo = src.getUnsignedMin();
          llvm::APInt hi_v = src.getUnsignedMax();
          if (lo.lshr(k) == hi_v.lshr(k)) {
            llvm::APInt ml = lo & *mc;
            llvm::APInt mh = hi_v & *mc;
            llvm::ConstantRange exact = llvm::ConstantRange::getNonEmpty(ml, mh + 1);
            llvm::ConstantRange narrowed = rec_r.intersectWith(exact, llvm::ConstantRange::Unsigned);
            if (!narrowed.isEmptySet()) rec_r = narrowed;
          }
        };
        try_tight_low_mask(r0, r1);
        try_tight_low_mask(r1, r0);
      }
    } else if (bo->getOpcode() == llvm::Instruction::Or) {
      llvm::ConstantRange r0 =
          compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      llvm::ConstantRange r1 =
          compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        llvm::APInt amin = r0.getUnsignedMin();
        llvm::APInt bmin = r1.getUnsignedMin();
        llvm::APInt lo = amin.ugt(bmin) ? amin : bmin;
        llvm::APInt hi = r0.getUnsignedMax().uadd_sat(r1.getUnsignedMax());
        llvm::ConstantRange bound = llvm::ConstantRange::getNonEmpty(lo, hi + 1);
        llvm::ConstantRange bored = r0.binaryOr(r1).intersectWith(bound, llvm::ConstantRange::Unsigned);
        rec_r = bored.isEmptySet() ? bound : bored;
      }
    } else if (bo->getOpcode() == llvm::Instruction::URem) {
      if (auto* divisor = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          divisor && divisor->getBitWidth() == bw && !divisor->isZero()) {
        rec_r = llvm::ConstantRange(llvm::APInt(bw, 0), divisor->getValue());
      }
    } else if (bo->getOpcode() == llvm::Instruction::Add) {
      llvm::ConstantRange r0 =
          compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      llvm::ConstantRange r1 =
          compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        rec_r = r0.add(r1);
      }
    } else if (bo->getOpcode() == llvm::Instruction::Sub) {
      llvm::ConstantRange r0 =
          compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      llvm::ConstantRange r1 =
          compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        rec_r = r0.sub(r1);
      }
    } else if (bo->getOpcode() == llvm::Instruction::Mul) {
      llvm::ConstantRange r0 =
          compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      llvm::ConstantRange r1 =
          compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting, ctx_bb, strict_noundef);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        rec_r = r0.multiply(r1);
      }
    } else if (bo->getOpcode() == llvm::Instruction::Shl) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        llvm::ConstantRange r0 =
            compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
        if (!r0.isEmptySet()) {
          rec_r = r0.shl(llvm::ConstantRange(sh->getValue()));
          llvm::APInt factor = llvm::APInt::getOneBitSet(bw, static_cast<unsigned>(sh->getZExtValue()));
          llvm::ConstantRange mul_r = r0.multiply(llvm::ConstantRange(factor));
          if (!mul_r.isEmptySet()) {
            llvm::ConstantRange inter = rec_r.intersectWith(mul_r);
            if (!inter.isEmptySet()) rec_r = inter;
          }
        }
      }
    } else if (bo->getOpcode() == llvm::Instruction::LShr) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        llvm::ConstantRange r0 =
            compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
        if (!r0.isEmptySet()) {
          rec_r = r0.lshr(llvm::ConstantRange(sh->getValue()));
        }
      }
    } else if (bo->getOpcode() == llvm::Instruction::AShr) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        llvm::ConstantRange r0 =
            compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting, ctx_bb, strict_noundef);
        if (!r0.isEmptySet()) {
          rec_r = r0.ashr(llvm::ConstantRange(sh->getValue()));
        }
      }
    }
  }
  if (rec_r.isEmptySet()) rec_r = llvm::ConstantRange::getFull(bw);
  llvm::ConstantRange merged = base_r.intersectWith(rec_r);
  if (merged.isEmptySet()) merged = llvm::ConstantRange::getFull(bw);
  refine_range_from_single_pred_chain(v, ctx_bb, merged, strict_noundef);
  return merged;
}

bool try_compute_unsigned_bounds(llvm::Value* v, const llvm::DataLayout& dl, uint64_t& out_lo, uint64_t& out_hi,
                                 unsigned depth) {
  if (!v || !v->getType()->isIntegerTy()) return false;
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return false;
  llvm::ConstantRange r = compute_value_range_native(v, dl, depth);
  if (r.isEmptySet() || r.isWrappedSet()) return false;
  out_lo = r.getUnsignedMin().getZExtValue();
  out_hi = r.getUnsignedMax().getZExtValue();
  return true;
}

llvm::ConstantRange compute_value_range64(llvm::Value* v, const llvm::DataLayout& dl, Arch arch, unsigned depth) {
  if (!v || !v->getType()->isIntegerTy()) return llvm::ConstantRange::getFull(64);
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return llvm::ConstantRange::getFull(64);
  llvm::ConstantRange r = compute_value_range_native(v, dl, depth);
  if (r.isEmptySet()) return llvm::ConstantRange::getFull(64);
  if (bw < 64) {
    r = (arch == Arch::X86 && bw == 32) ? r.signExtend(64) : r.zeroExtend(64);
  }
  return r;
}

void TargetWriteSummary::UnknownWriteReach::record(const llvm::Instruction* inst) {
  if (!inst) return;
  if (const llvm::BasicBlock* bb = inst->getParent()) {
    first_write_in_bb.try_emplace(bb, inst);
  }
}

void TargetWriteSummary::UnknownWriteReach::finalize() {
  if (first_write_in_bb.empty()) return;
  llvm::SmallVector<const llvm::BasicBlock*, 32> work;
  for (const auto& [w_bb, _] : first_write_in_bb) {
    for (const llvm::BasicBlock* succ : llvm::successors(w_bb)) {
      if (succ && strict_pred_has_write.insert(succ).second) {
        work.push_back(succ);
      }
    }
  }
  while (!work.empty()) {
    const llvm::BasicBlock* cur = work.pop_back_val();
    for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
      if (succ && strict_pred_has_write.insert(succ).second) {
        work.push_back(succ);
      }
    }
  }
}

bool TargetWriteSummary::UnknownWriteReach::has_preceding_write(const llvm::Instruction* inst) const {
  if (first_write_in_bb.empty() || !inst) return false;
  const llvm::BasicBlock* bb = inst->getParent();
  if (!bb) return false;
  if (strict_pred_has_write.contains(bb)) return true;
  auto it = first_write_in_bb.find(bb);
  return it != first_write_in_bb.end() && it->second->comesBefore(inst);
}

TargetWriteSummary TargetWriteSummary::collect(const llvm::Function& F, Arch arch) {
  TargetWriteSummary summary;
  summary.arch = arch;
  const llvm::DataLayout& dl = F.getParent()->getDataLayout();

  bool has_target_addrspace_cast = false;
  std::unordered_set<const llvm::Value*> casted_target_ptrs;
  std::vector<const llvm::Value*> cast_work;
  auto seed_cast = [&](const llvm::Value* v) {
    if (v && casted_target_ptrs.insert(v).second) cast_work.push_back(v);
  };
  auto seed_cast_source = [&](const llvm::Value* src) {
    if (!src) return;
    seed_cast(src);
    const llvm::Value* base = src->stripPointerCastsAndAliases();
    unsigned steps = 0;
    while (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
      if (++steps > 64) break;
      seed_cast(base);
      base = gep->getPointerOperand()->stripPointerCastsAndAliases();
    }
    seed_cast(base);
  };
  std::unordered_set<const llvm::ConstantExpr*> visited_ces;
  auto scan_constant_expr = [&](const llvm::ConstantExpr* root) {
    std::vector<const llvm::ConstantExpr*> ce_work;
    ce_work.push_back(root);
    while (!ce_work.empty()) {
      const llvm::ConstantExpr* ce = ce_work.back();
      ce_work.pop_back();
      if (!visited_ces.insert(ce).second) continue;
      if (ce->getOpcode() == llvm::Instruction::AddrSpaceCast) {
        auto* src_pty = llvm::dyn_cast<llvm::PointerType>(ce->getOperand(0)->getType());
        auto* dst_pty = llvm::dyn_cast<llvm::PointerType>(ce->getType());
        if ((src_pty && src_pty->getAddressSpace() == kTargetAS) ||
            (dst_pty && dst_pty->getAddressSpace() == kTargetAS)) {
          has_target_addrspace_cast = true;
          seed_cast(ce);
          if (dst_pty && dst_pty->getAddressSpace() == kTargetAS) {
            seed_cast_source(ce->getOperand(0));
          }
        }
      } else if (ce->getOpcode() == llvm::Instruction::PtrToInt) {
        if (auto* src_pty = llvm::dyn_cast<llvm::PointerType>(ce->getOperand(0)->getType());
            src_pty && src_pty->getAddressSpace() == kTargetAS) {
          has_target_addrspace_cast = true;
        }
      }
      for (const llvm::Value* ce_op : ce->operands()) {
        if (const auto* sub_ce = llvm::dyn_cast<llvm::ConstantExpr>(ce_op)) {
          ce_work.push_back(sub_ce);
        }
      }
    }
  };
  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastInst>(&I)) {
        if (asc->getSrcAddressSpace() == kTargetAS || asc->getDestAddressSpace() == kTargetAS) {
          has_target_addrspace_cast = true;
          seed_cast(asc);
          if (asc->getDestAddressSpace() == kTargetAS) {
            seed_cast_source(asc->getOperand(0));
          }
        }
      } else if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(&I)) {
        if (pti->getPointerAddressSpace() == kTargetAS) {
          has_target_addrspace_cast = true;
        }
      }
      for (const llvm::Value* op : I.operands()) {
        if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(op)) {
          scan_constant_expr(ce);
        }
      }
    }
  }
  while (!cast_work.empty()) {
    const llvm::Value* cur = cast_work.back();
    cast_work.pop_back();
    for (const llvm::User* u : cur->users()) {
      if (llvm::isa<llvm::GEPOperator>(u) || llvm::isa<llvm::BitCastOperator>(u) ||
          llvm::isa<llvm::AddrSpaceCastOperator>(u) || llvm::isa<llvm::FreezeInst>(u) || llvm::isa<llvm::PHINode>(u) ||
          llvm::isa<llvm::SelectInst>(u)) {
        seed_cast(u);
      }
    }
  }
  auto may_originate_from_target_as = [&](const llvm::Value* ptr) -> bool {
    if (!ptr || !has_target_addrspace_cast) return false;
    if (casted_target_ptrs.contains(ptr)) return true;
    const llvm::Value* base = ptr->stripPointerCastsAndAliases();
    unsigned steps = 0;
    while (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
      if (++steps > 64) return true;
      base = gep->getPointerOperand()->stripPointerCastsAndAliases();
    }
    if (casted_target_ptrs.contains(base)) return true;
    return !llvm::isa<llvm::AllocaInst>(base);
  };
  auto is_pure_local_alloca_ptr = [&](const llvm::Value* arg) -> bool {
    if (!arg) return false;
    const auto* pty = llvm::dyn_cast<llvm::PointerType>(arg->getType());
    if (!pty || pty->getAddressSpace() == kTargetAS) return false;
    if (may_originate_from_target_as(arg)) return false;
    const llvm::Value* base = arg->stripPointerCastsAndAliases();
    unsigned steps = 0;
    while (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
      if (++steps > 64 || gep->getPointerAddressSpace() == kTargetAS) return false;
      base = gep->getPointerOperand()->stripPointerCastsAndAliases();
    }
    if (casted_target_ptrs.contains(base)) return false;
    const auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
    return ai && ai->getAddressSpace() != kTargetAS;
  };
  auto type_contains_pointer = [](auto&& self, const llvm::Type* ty, unsigned depth) -> bool {
    if (!ty || depth > 8) return true;
    if (ty->isPtrOrPtrVectorTy()) return true;
    if (const auto* arr = llvm::dyn_cast<llvm::ArrayType>(ty)) {
      return self(self, arr->getElementType(), depth + 1);
    }
    if (const auto* st = llvm::dyn_cast<llvm::StructType>(ty)) {
      if (st->isOpaque()) return true;
      for (const llvm::Type* ety : st->elements()) {
        if (self(self, ety, depth + 1)) return true;
      }
      return false;
    }
    return false;
  };
  auto record_unknown_write = [&](const llvm::Instruction* inst, bool affects_const_overlay) {
    summary.unknown_writes.push_back(inst);
    summary.unknown_reach.record(inst);
    if (affects_const_overlay) {
      summary.const_overlay_unknown_writes.push_back(inst);
      summary.const_overlay_unknown_reach.record(inst);
    }
  };

  auto record_typed_target_write = [&](const llvm::Instruction* inst, const llvm::Value* ptr, unsigned ptr_as,
                                       llvm::Type* val_ty) {
    if (ptr_as != kTargetAS) {
      if (may_originate_from_target_as(ptr)) {
        record_unknown_write(inst, /*affects_const_overlay=*/true);
      }
      return;
    }
    if (auto w_va = extract_const_target_va(ptr, dl, arch)) {
      const llvm::TypeSize w_ts = dl.getTypeStoreSize(val_ty);
      if (w_ts.isScalable() || w_ts.getFixedValue() == 0) {
        record_unknown_write(inst, /*affects_const_overlay=*/true);
      } else {
        summary.const_writes.push_back({inst, *w_va, w_ts.getFixedValue()});
        summary.const_write_reach.record(inst);
      }
    } else {
      record_unknown_write(inst, /*affects_const_overlay=*/true);
    }
  };

  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        record_typed_target_write(&I, si->getPointerOperand(), si->getPointerAddressSpace(),
                                  si->getValueOperand()->getType());
        continue;
      }
      if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
        record_typed_target_write(&I, rmw->getPointerOperand(), rmw->getPointerAddressSpace(),
                                  rmw->getValOperand()->getType());
        continue;
      }
      if (const auto* cmpx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
        record_typed_target_write(&I, cmpx->getPointerOperand(), cmpx->getPointerAddressSpace(),
                                  cmpx->getNewValOperand()->getType());
        continue;
      }
      if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
        if (cb->doesNotAccessMemory() || cb->onlyReadsMemory() || cb->onlyAccessesInaccessibleMemory()) continue;
        if (const auto* mi = llvm::dyn_cast<llvm::AnyMemIntrinsic>(cb)) {
          if (mi->getDestAddressSpace() != kTargetAS) {
            if (may_originate_from_target_as(mi->getRawDest())) {
              record_unknown_write(&I, /*affects_const_overlay=*/true);
            }
            continue;
          }
          if (const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(mi->getLength());
              len_ci && len_ci->getValue().getActiveBits() <= 64) {
            const uint64_t len = len_ci->getZExtValue();
            if (len == 0) continue;
            if (auto w_va = extract_const_target_va(mi->getRawDest(), dl, arch)) {
              summary.const_writes.push_back({&I, *w_va, len});
              summary.const_write_reach.record(&I);
              continue;
            }
          }
          record_unknown_write(&I, /*affects_const_overlay=*/true);
          continue;
        }
        if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
          if (ii->isLifetimeStartOrEnd()) continue;
        }
        if (const auto* callee = cb->getCalledFunction()) {
          const llvm::StringRef name = callee->getName();
          if (name == intrinsics::kJumpIndirect) continue;
          if ((name == intrinsics::kSymKeepArena || name == intrinsics::kSymKeepCloneArena) && cb->arg_size() == 1 &&
              is_pure_local_alloca_ptr(cb->getArgOperand(0))) {
            continue;
          }
          if (name == intrinsics::kClobberRange && cb->arg_size() >= 1 &&
              is_pure_local_alloca_ptr(cb->getArgOperand(0))) {
            continue;
          }
        }
        if (!cb->isInlineAsm() && cb->onlyAccessesArgMemory()) {
          bool all_local_allocas = true;
          for (const llvm::Value* arg : cb->args()) {
            if (arg->getType()->isPointerTy()) {
              if (!is_pure_local_alloca_ptr(arg)) {
                all_local_allocas = false;
                break;
              }
            } else if (type_contains_pointer(type_contains_pointer, arg->getType(), 0)) {
              all_local_allocas = false;
              break;
            }
          }
          if (all_local_allocas) continue;
        }
        const bool preserves_const_overlay =
            !cb->isInlineAsm() && cb->hasFnAttr(intrinsics::kAttrPreservesConstOverlay);
        record_unknown_write(&I, /*affects_const_overlay=*/!preserves_const_overlay);
      }
    }
  }

  summary.unknown_reach.finalize();
  summary.const_overlay_unknown_reach.finalize();
  summary.const_write_reach.finalize();

  constexpr size_t kMaxPrecomputedConstWriteBBs = 256;
  for (const ConstWrite& cw : summary.const_writes) {
    const llvm::BasicBlock* w_bb = cw.inst->getParent();
    if (!w_bb || summary.const_write_succ_bbs.contains(w_bb)) continue;
    if (summary.const_write_succ_bbs.size() >= kMaxPrecomputedConstWriteBBs) break;
    llvm::DenseSet<const llvm::BasicBlock*> reach;
    llvm::SmallVector<const llvm::BasicBlock*, 32> work;
    for (const llvm::BasicBlock* succ : llvm::successors(w_bb)) {
      if (succ && reach.insert(succ).second) work.push_back(succ);
    }
    while (!work.empty()) {
      const llvm::BasicBlock* cur = work.pop_back_val();
      for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
        if (succ && reach.insert(succ).second) work.push_back(succ);
      }
    }
    summary.const_write_succ_bbs.emplace(w_bb, std::move(reach));
  }
  return summary;
}

bool TargetWriteSummary::may_alias_any(VA load_va, uint64_t load_bytes) const {
  if (!unknown_writes.empty()) return true;
  for (const auto& cw : const_writes) {
    if (ranges_overlap(cw.va, cw.bytes, load_va, load_bytes)) return true;
  }
  return false;
}

bool TargetWriteSummary::has_preceding_unknown_write(const llvm::Instruction* load_inst, bool for_const_overlay) const {
  return for_const_overlay ? const_overlay_unknown_reach.has_preceding_write(load_inst)
                           : unknown_reach.has_preceding_write(load_inst);
}

bool TargetWriteSummary::has_preceding_const_write(const llvm::Instruction* load_inst) const {
  return const_write_reach.has_preceding_write(load_inst);
}

bool TargetWriteSummary::write_may_precede(const llvm::Instruction* write_inst,
                                           const llvm::Instruction* load_inst) const {
  if (!write_inst || !load_inst) return false;
  const llvm::BasicBlock* w_bb = write_inst->getParent();
  const llvm::BasicBlock* l_bb = load_inst->getParent();
  if (!w_bb || !l_bb) return false;
  if (w_bb == l_bb && write_inst->comesBefore(load_inst)) return true;
  if (auto it = const_write_succ_bbs.find(w_bb); it != const_write_succ_bbs.end()) {
    return it->second.contains(l_bb);
  }
  llvm::DenseSet<const llvm::BasicBlock*> seen;
  llvm::SmallVector<const llvm::BasicBlock*, 32> work;
  for (const llvm::BasicBlock* succ : llvm::successors(w_bb)) {
    if (succ == l_bb) return true;
    if (succ && seen.insert(succ).second) work.push_back(succ);
  }
  while (!work.empty()) {
    const llvm::BasicBlock* cur = work.pop_back_val();
    for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
      if (succ == l_bb) return true;
      if (succ && seen.insert(succ).second) work.push_back(succ);
    }
  }
  return false;
}

bool TargetWriteSummary::ranges_overlap(VA a_va, uint64_t a_bytes, VA b_va, uint64_t b_bytes) const {
  if (a_bytes == 0 || b_bytes == 0) return false;
  if (arch == Arch::X86) {
    constexpr uint64_t kMax32 = 0xFFFFFFFFULL;
    a_va &= kMax32;
    b_va &= kMax32;
    if (a_bytes > kMax32 || b_bytes > kMax32) return true;
    auto split32 = [](VA va, uint64_t bytes, std::pair<VA, VA> out[2]) -> int {
      VA end = va + bytes - 1;
      if (end <= 0xFFFFFFFFULL) {
        out[0] = {va, end};
        return 1;
      }
      out[0] = {va, 0xFFFFFFFFULL};
      out[1] = {0ULL, end & 0xFFFFFFFFULL};
      return 2;
    };
    std::pair<VA, VA> sa[2], sb[2];
    int na = split32(a_va, a_bytes, sa);
    int nb = split32(b_va, b_bytes, sb);
    for (int i = 0; i < na; ++i) {
      for (int j = 0; j < nb; ++j) {
        if (sa[i].first <= sb[j].second && sb[j].first <= sa[i].second) return true;
      }
    }
    return false;
  }
  VA a_end = (UINT64_MAX - a_va < a_bytes - 1) ? UINT64_MAX : (a_va + a_bytes - 1);
  VA b_end = (UINT64_MAX - b_va < b_bytes - 1) ? UINT64_MAX : (b_va + b_bytes - 1);
  return a_va <= b_end && b_va <= a_end;
}

bool TargetWriteSummary::may_alias(const llvm::Instruction* load_inst, VA load_va, uint64_t load_bytes) const {
  if (load_bytes == 0) return false;
  if (has_preceding_unknown_write(load_inst, /*for_const_overlay=*/false)) return true;
  if (!has_preceding_const_write(load_inst)) return false;
  for (const auto& cw : const_writes) {
    if (ranges_overlap(load_va, load_bytes, cw.va, cw.bytes) && write_may_precede(cw.inst, load_inst)) {
      return true;
    }
  }
  return false;
}

bool TargetWriteSummary::may_alias_const_overlay(const llvm::Instruction* load_inst, VA load_va, uint64_t load_bytes,
                                                 bool trust_const) const {
  if (load_bytes == 0) return false;
  if (!trust_const && has_preceding_unknown_write(load_inst, /*for_const_overlay=*/true)) return true;
  if (!has_preceding_const_write(load_inst)) return false;
  for (const auto& cw : const_writes) {
    if (ranges_overlap(load_va, load_bytes, cw.va, cw.bytes) && write_may_precede(cw.inst, load_inst)) {
      return true;
    }
  }
  return false;
}

bool is_full_width_ptrtoint(const llvm::Value* v, const llvm::DataLayout& dl) {
  const auto* pti = llvm::dyn_cast_or_null<llvm::PtrToIntOperator>(v);
  return pti && pti->getType()->isIntegerTy() &&
         pti->getType()->getIntegerBitWidth() == dl.getPointerSizeInBits(pti->getPointerAddressSpace());
}

AllocaProvenancePlan analyze_alloca_provenance(const llvm::Value* val, const llvm::AllocaInst* base_alloca,
                                               const llvm::Value* base_int, const llvm::DataLayout& dl,
                                               const AllocaProvenanceOptions& opts) {
  AllocaProvenancePlan plan;
  if (!val || !base_alloca) return plan;
  const unsigned alloca_ptr_bits = dl.getPointerSizeInBits(base_alloca->getAddressSpace());

  auto is_base = [&](const llvm::Value* v) -> bool { return v && (v == base_alloca || (base_int && v == base_int)); };

  struct CallerWriteRange {
    int64_t lo = 0;
    uint64_t sz = 0;
  };
  bool caller_writes_scanned = false;
  bool has_unknown_alloca_write = false;
  std::vector<CallerWriteRange> alloca_writes;

  auto ensure_caller_writes_scanned = [&]() {
    if (caller_writes_scanned) return;
    caller_writes_scanned = true;
    struct TrackItem {
      const llvm::Value* v = nullptr;
      bool is_ptr = true;
      bool const_ok = true;
      int64_t off = 0;
    };
    llvm::DenseMap<const llvm::Value*, std::pair<bool, int64_t>> seen_state;
    std::vector<TrackItem> pwork{{base_alloca, true, true, 0}};
    seen_state[base_alloca] = {true, 0};

    auto push_state = [&](const llvm::Value* v, bool is_ptr, bool const_ok, int64_t off) {
      auto it = seen_state.find(v);
      if (it == seen_state.end()) {
        seen_state[v] = {const_ok, off};
        pwork.push_back(TrackItem{v, is_ptr, const_ok, off});
      } else if (it->second.first && (!const_ok || it->second.second != off)) {
        it->second = {false, 0};
        pwork.push_back(TrackItem{v, is_ptr, false, 0});
      }
    };

    auto record_write = [&](bool const_ok, int64_t lo, uint64_t sz) {
      if (!const_ok || sz == 0) {
        has_unknown_alloca_write = true;
        return;
      }
      alloca_writes.push_back(CallerWriteRange{lo, sz});
    };

    while (!pwork.empty() && !has_unknown_alloca_write) {
      TrackItem cur = pwork.back();
      pwork.pop_back();
      for (const llvm::User* u : cur.v->users()) {
        if (!cur.is_ptr) {
          if (const auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(u)) {
            const bool ptr_ok = cur.const_ok && itp->getType()->isPointerTy() &&
                                dl.getPointerSizeInBits(itp->getType()->getPointerAddressSpace()) == alloca_ptr_bits;
            push_state(itp, /*is_ptr=*/true, ptr_ok, ptr_ok ? cur.off : 0);
          } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(u);
                     ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
            const bool ptr_ok = cur.const_ok && ce->getType()->isPointerTy() &&
                                dl.getPointerSizeInBits(ce->getType()->getPointerAddressSpace()) == alloca_ptr_bits;
            push_state(ce, /*is_ptr=*/true, ptr_ok, ptr_ok ? cur.off : 0);
          } else if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(u)) {
            const auto opc = bo->getOpcode();
            const llvm::ConstantInt* ci = nullptr;
            bool is_sub = false;
            if (opc == llvm::Instruction::Add) {
              if (bo->getOperand(0) == cur.v) ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
              else if (bo->getOperand(1) == cur.v) ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
            } else if (opc == llvm::Instruction::Sub && bo->getOperand(0) == cur.v) {
              ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
              is_sub = true;
            }
            bool next_ok = false;
            int64_t next_off = 0;
            if (cur.const_ok && bo->getType()->isIntegerTy(alloca_ptr_bits) && ci && ci->getValue().isSignedIntN(64)) {
              const int64_t cval = ci->getSExtValue();
              next_ok = is_sub ? !__builtin_sub_overflow(cur.off, cval, &next_off)
                               : !__builtin_add_overflow(cur.off, cval, &next_off);
              if (next_ok && alloca_ptr_bits == 32 && (next_off < INT32_MIN || next_off > INT32_MAX)) {
                next_ok = false;
              }
            }
            push_state(bo, /*is_ptr=*/false, next_ok, next_off);
          } else if (llvm::isa<llvm::CastInst>(u) || llvm::isa<llvm::FreezeInst>(u) || llvm::isa<llvm::PHINode>(u) ||
                     llvm::isa<llvm::SelectInst>(u)) {
            push_state(u, /*is_ptr=*/false, false, 0);
          } else if (llvm::isa<llvm::CmpInst>(u)) {
            continue;
          } else {
            has_unknown_alloca_write = true;
          }
          continue;
        }

        if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(u)) {
          if (gep->getPointerOperand() != cur.v) {
            has_unknown_alloca_write = true;
            break;
          }
          bool next_ok = false;
          int64_t next_off = 0;
          if (cur.const_ok) {
            llvm::APInt ap = gep_offset_apint(dl, gep);
            int64_t sum = 0;
            if (gep->accumulateConstantOffset(dl, ap) && ap.isSignedIntN(64) &&
                !__builtin_add_overflow(cur.off, ap.getSExtValue(), &sum)) {
              if (alloca_ptr_bits != 32 || (sum >= INT32_MIN && sum <= INT32_MAX)) {
                next_ok = true;
                next_off = sum;
              }
            }
          }
          push_state(gep, /*is_ptr=*/true, next_ok, next_off);
        } else if (llvm::isa<llvm::BitCastOperator>(u)) {
          push_state(u, /*is_ptr=*/true, cur.const_ok, cur.off);
        } else if (llvm::isa<llvm::FreezeInst>(u)) {
          push_state(u, /*is_ptr=*/true, false, 0);
        } else if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(u)) {
          const bool ptr_ok = cur.const_ok && asc->getType()->isPointerTy() &&
                              dl.getPointerSizeInBits(asc->getType()->getPointerAddressSpace()) == alloca_ptr_bits;
          push_state(asc, /*is_ptr=*/true, ptr_ok, ptr_ok ? cur.off : 0);
        } else if (llvm::isa<llvm::PHINode>(u) || llvm::isa<llvm::SelectInst>(u)) {
          push_state(u, /*is_ptr=*/true, false, 0);
        } else if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(u)) {
          if (is_full_width_ptrtoint(pti, dl)) {
            push_state(pti, /*is_ptr=*/false, cur.const_ok, cur.off);
          } else {
            push_state(pti, /*is_ptr=*/false, false, 0);
          }
        } else if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(u)) {
          if (st->getPointerOperand() == cur.v && st->getValueOperand() != cur.v) {
            const llvm::TypeSize sz = dl.getTypeStoreSize(st->getValueOperand()->getType());
            record_write(cur.const_ok && !sz.isScalable(), cur.off, sz.isScalable() ? 0 : sz.getFixedValue());
          } else {
            has_unknown_alloca_write = true;
          }
        } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(u)) {
          const llvm::TypeSize sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
          record_write(
              rmw->getPointerOperand() == cur.v && rmw->getValOperand() != cur.v && cur.const_ok && !sz.isScalable(),
              cur.off, sz.isScalable() ? 0 : sz.getFixedValue());
        } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(u)) {
          const llvm::TypeSize sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
          record_write(
              cx->getPointerOperand() == cur.v && cx->getNewValOperand() != cur.v && cur.const_ok && !sz.isScalable(),
              cur.off, sz.isScalable() ? 0 : sz.getFixedValue());
        } else if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(u)) {
          if (mi->getRawDest() == cur.v) {
            const auto* clen = llvm::dyn_cast<llvm::ConstantInt>(mi->getLength());
            if (cur.const_ok && clen && clen->getValue().getActiveBits() <= 64) {
              record_write(true, cur.off, clen->getZExtValue());
            } else {
              has_unknown_alloca_write = true;
            }
          }
        } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(u)) {
          if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
            if (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end) {
              continue;
            }
          }
          if (const llvm::Function* cf = cb->getCalledFunction();
              (cf && cf->getName() == intrinsics::kSymKeepArena) || (cb->onlyReadsMemory() && cb->use_empty())) {
            continue;
          }
          has_unknown_alloca_write = true;
        } else if (llvm::isa<llvm::LoadInst>(u) || llvm::isa<llvm::CmpInst>(u)) {
          continue;
        } else {
          has_unknown_alloca_write = true;
        }
      }
    }
  };

  auto is_clean_caller_frame_load = [&](const llvm::LoadInst* ld) -> bool {
    if (!opts.caller_frame_min_offset || !ld || ld->isVolatile()) return false;
    llvm::APInt loff = gep_offset_apint(dl, ld->getPointerOperand());
    const llvm::Value* lbase =
        ld->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, loff, /*AllowNonInbounds=*/true);
    if (lbase != base_alloca || !loff.isSignedIntN(64)) return false;
    const int64_t load_lo = loff.getSExtValue();
    if (load_lo < *opts.caller_frame_min_offset) return false;
    const llvm::TypeSize lsz = dl.getTypeStoreSize(ld->getType());
    if (lsz.isScalable() || lsz.getFixedValue() == 0) return false;
    const uint64_t load_bytes = lsz.getFixedValue();
    if (load_bytes > static_cast<uint64_t>(INT64_MAX)) return false;
    int64_t load_hi = 0;
    if (__builtin_add_overflow(load_lo, static_cast<int64_t>(load_bytes), &load_hi)) return false;
    if (alloca_ptr_bits == 32 && (load_lo < INT32_MIN || load_hi > static_cast<int64_t>(INT32_MAX) + 1)) {
      return false;
    }

    ensure_caller_writes_scanned();
    if (has_unknown_alloca_write) return false;
    for (const CallerWriteRange& w : alloca_writes) {
      if (w.sz > static_cast<uint64_t>(INT64_MAX)) return false;
      int64_t w_hi = 0;
      if (__builtin_add_overflow(w.lo, static_cast<int64_t>(w.sz), &w_hi)) return false;
      if (alloca_ptr_bits == 32 && (w.lo < INT32_MIN || w_hi > static_cast<int64_t>(INT32_MAX) + 1)) {
        return false;
      }
      if (load_lo < w_hi && w.lo < load_hi) return false;
    }
    return true;
  };

  std::unordered_map<const llvm::Value*, bool> ref_memo;
  auto may_ref_base = [&](const llvm::Value* root) -> bool {
    if (auto it = ref_memo.find(root); it != ref_memo.end()) return it->second;
    std::unordered_set<const llvm::Value*> seen;
    std::vector<const llvm::Value*> work{root};
    bool found = false;
    while (!work.empty()) {
      const llvm::Value* cur = work.back();
      work.pop_back();
      if (!cur || !seen.insert(cur).second) continue;
      if (is_base(cur)) {
        found = true;
        break;
      }
      if (llvm::isa<llvm::ConstantInt>(cur)) {
        continue;
      }
      if (opts.max_bounded_offset > 0 && cur->getType()->isIntegerTy() && cur->getType()->getIntegerBitWidth() <= 64) {
        const unsigned bw = cur->getType()->getIntegerBitWidth();
        llvm::ConstantRange r = compute_value_range_native(const_cast<llvm::Value*>(cur), dl, 6);
        if (!r.isEmptySet() && !r.isFullSet()) {
          const bool unsigned_ok =
              !r.isWrappedSet() && !r.getSignedMin().isNegative() && r.getUnsignedMax().ule(opts.max_bounded_offset);
          const uint64_t bound = std::min<uint64_t>(opts.max_bounded_offset, uint64_t{1} << 24);
          const int64_t sbound = static_cast<int64_t>(bound);
          const bool signed_ok = bw >= 32 && !r.isSignWrappedSet() && r.getSignedMin().getSExtValue() >= -sbound &&
                                 r.getSignedMax().getSExtValue() <= sbound;
          if (unsigned_ok || signed_ok) {
            continue;
          }
        }
      }
      if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
        work.push_back(pti->getPointerOperand());
      } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        work.push_back(gep->getPointerOperand());
        for (const llvm::Use& idx_u : gep->indices()) {
          if (!llvm::isa<llvm::ConstantInt>(idx_u.get())) {
            work.push_back(idx_u.get());
          }
        }
      } else if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(cur)) {
        if (is_clean_caller_frame_load(ld)) {
          continue;
        }
        found = true;
        break;
      } else if (llvm::isa<llvm::AtomicRMWInst>(cur) || llvm::isa<llvm::AtomicCmpXchgInst>(cur) ||
                 llvm::isa<llvm::VAArgInst>(cur)) {
        found = true;
        break;
      } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(cur)) {
        if (cb->isInlineAsm()) {
          found = true;
          break;
        }
        const llvm::Function* cf = cb->getCalledFunction();
        if (cf && cf->getName() == intrinsics::kEntryReg) {
          continue;
        }
        if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
          const auto id = ii->getIntrinsicID();
          if (id == llvm::Intrinsic::frameaddress || id == llvm::Intrinsic::addressofreturnaddress ||
              id == llvm::Intrinsic::sponentry || id == llvm::Intrinsic::stacksave) {
            found = true;
            break;
          }
        }
        if (cb->doesNotAccessMemory()) {
          if (!cf) work.push_back(cb->getCalledOperand());
          for (const llvm::Value* arg : cb->args()) {
            work.push_back(arg);
          }
          continue;
        }
        found = true;
        break;
      } else if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
        for (const llvm::Value* op : inst->operands()) {
          if (llvm::isa<llvm::Instruction>(op) || llvm::isa<llvm::Operator>(op)) {
            work.push_back(op);
          }
        }
      } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
        for (const llvm::Value* op : ce->operands()) {
          work.push_back(op);
        }
      }
    }
    ref_memo[root] = found;
    return found;
  };

  auto gep_indices_valid = [&](const llvm::GEPOperator* gep) -> bool {
    const unsigned ptr_idx_bits = dl.getIndexSizeInBits(gep->getPointerAddressSpace());
    int64_t const_bytes = 0;
    for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
      llvm::Value* idx = gti.getOperand();
      if (gti.isStruct()) {
        const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx);
        llvm::StructType* st = gti.getStructTypeOrNull();
        if (!ci || !st || ci->getValue().getActiveBits() > 64 || ci->getZExtValue() >= st->getNumElements()) {
          return false;
        }
        const uint64_t elem_off = dl.getStructLayout(st)->getElementOffset(static_cast<unsigned>(ci->getZExtValue()));
        if (elem_off > static_cast<uint64_t>(INT64_MAX) ||
            __builtin_add_overflow(const_bytes, static_cast<int64_t>(elem_off), &const_bytes)) {
          return false;
        }
      } else {
        llvm::Type* ety = gti.getIndexedType();
        if (!ety || !ety->isSized()) return false;
        const llvm::TypeSize tsz = dl.getTypeAllocSize(ety);
        if (tsz.isScalable()) return false;
        const uint64_t elem_sz = tsz.getFixedValue();
        if (elem_sz > static_cast<uint64_t>(INT64_MAX)) return false;
        if (!idx->getType()->isIntegerTy()) return false;
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
          llvm::APInt idx_ext = ci->getValue().sextOrTrunc(ptr_idx_bits);
          if (!idx_ext.isSignedIntN(64)) return false;
          int64_t scaled = 0;
          if (__builtin_mul_overflow(idx_ext.getSExtValue(), static_cast<int64_t>(elem_sz), &scaled)) return false;
          if (__builtin_add_overflow(const_bytes, scaled, &const_bytes)) return false;
        } else if (may_ref_base(idx)) {
          return false;
        }
      }
    }
    return true;
  };

  enum class Prov : uint8_t { NonBase = 0, Derived = 1, Cycle = 2 };
  std::unordered_map<const llvm::Value*, Prov> memo;
  llvm::DenseMap<const llvm::Value*, unsigned> active_depth;

  std::function<Prov(const llvm::Value*, unsigned, unsigned&)> check = [&](const llvm::Value* cur, unsigned depth,
                                                                           unsigned& out_min_cycle_depth) -> Prov {
    if (!cur || depth > 24) return Prov::NonBase;
    if (!cur->getType()->isIntegerTy() && !cur->getType()->isPointerTy()) return Prov::NonBase;
    if (is_base(cur)) return Prov::Derived;
    if (auto it = memo.find(cur); it != memo.end()) return it->second;
    if (auto ait = active_depth.find(cur); ait != active_depth.end()) {
      if (!llvm::isa<llvm::PHINode>(cur)) return Prov::NonBase;
      out_min_cycle_depth = std::min(out_min_cycle_depth, ait->second);
      return Prov::Cycle;
    }
    active_depth[cur] = depth;

    unsigned sub_min_cycle_depth = UINT_MAX;
    Prov res = Prov::NonBase;
    if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
      if (is_full_width_ptrtoint(pti, dl)) {
        res = check(pti->getPointerOperand(), depth + 1, sub_min_cycle_depth);
      }
    } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      if (gep_indices_valid(gep)) {
        res = check(gep->getPointerOperand(), depth + 1, sub_min_cycle_depth);
      }
    } else if (const auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
      if (itp->getType()->isPointerTy() && itp->getOperand(0)->getType()->isIntegerTy(alloca_ptr_bits) &&
          dl.getPointerSizeInBits(itp->getType()->getPointerAddressSpace()) == alloca_ptr_bits) {
        res = check(itp->getOperand(0), depth + 1, sub_min_cycle_depth);
      }
    } else if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
      if (asc->getType()->isPointerTy() && asc->getOperand(0)->getType()->isPointerTy() &&
          dl.getPointerSizeInBits(asc->getSrcAddressSpace()) == alloca_ptr_bits &&
          dl.getPointerSizeInBits(asc->getDestAddressSpace()) == alloca_ptr_bits) {
        res = check(asc->getOperand(0), depth + 1, sub_min_cycle_depth);
      }
    } else if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      res = check(bc->getOperand(0), depth + 1, sub_min_cycle_depth);
    } else if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
      auto opc = ci->getOpcode();
      if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
          ci->getOperand(0)->getType()->isIntegerTy() &&
          ci->getOperand(0)->getType()->getIntegerBitWidth() >= alloca_ptr_bits) {
        res = check(ci->getOperand(0), depth + 1, sub_min_cycle_depth);
      }
    } else if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      auto opc = bo->getOpcode();
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      bool is_add_like = (opc == llvm::Instruction::Add) ||
                         (opc == llvm::Instruction::Or && (llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint() ||
                                                           llvm::haveNoCommonBitsSet(op0, op1, dl)));
      if (is_add_like) {
        unsigned c0 = UINT_MAX;
        Prov p0 = check(op0, depth + 1, c0);
        if (p0 != Prov::NonBase && !may_ref_base(op1)) {
          res = p0;
          sub_min_cycle_depth = std::min(sub_min_cycle_depth, c0);
          plan.rhs_is_base[bo] = false;
        } else {
          unsigned c1 = UINT_MAX;
          Prov p1 = check(op1, depth + 1, c1);
          if (p1 != Prov::NonBase && !may_ref_base(op0)) {
            res = p1;
            sub_min_cycle_depth = std::min(sub_min_cycle_depth, c1);
            plan.rhs_is_base[bo] = true;
          }
        }
      } else if (opc == llvm::Instruction::Sub) {
        unsigned c0 = UINT_MAX;
        Prov p0 = check(op0, depth + 1, c0);
        if (p0 != Prov::NonBase && !may_ref_base(op1)) {
          res = p0;
          sub_min_cycle_depth = std::min(sub_min_cycle_depth, c0);
          plan.rhs_is_base[bo] = false;
        }
      } else if (opc == llvm::Instruction::And) {
        auto try_align = [&](const llvm::Value* ptr_side, const llvm::Value* mask_side, bool rhs_base) -> Prov {
          const auto* cm = llvm::dyn_cast<llvm::ConstantInt>(mask_side);
          if (!cm || cm->getBitWidth() > 64) return Prov::NonBase;
          llvm::APInt inv = ~cm->getValue();
          if (inv.ule(63) && (inv + 1).isPowerOf2() && base_alloca->getAlign().value() >= (inv.getZExtValue() + 1)) {
            unsigned c = UINT_MAX;
            Prov p = check(ptr_side, depth + 1, c);
            if (p != Prov::NonBase) {
              sub_min_cycle_depth = std::min(sub_min_cycle_depth, c);
              plan.rhs_is_base[bo] = rhs_base;
            }
            return p;
          }
          return Prov::NonBase;
        };
        res = try_align(op0, op1, false);
        if (res == Prov::NonBase) {
          res = try_align(op1, op0, true);
        }
      }
    } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      if (!sel->getCondition()->getType()->isIntegerTy(1)) {
        res = Prov::NonBase;
      } else {
        unsigned ct = UINT_MAX;
        Prov pt = check(sel->getTrueValue(), depth + 1, ct);
        if (pt != Prov::NonBase) {
          unsigned cf = UINT_MAX;
          Prov pf = check(sel->getFalseValue(), depth + 1, cf);
          if (pf != Prov::NonBase) {
            sub_min_cycle_depth = std::min(ct, cf);
            res = (pt == Prov::Derived || pf == Prov::Derived) ? Prov::Derived : Prov::Cycle;
          }
        }
      }
    } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      if (phi->getNumIncomingValues() > 0) {
        bool any_nonbase = false;
        bool any_derived = false;
        unsigned cphi = UINT_MAX;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          unsigned ci_depth = UINT_MAX;
          Prov pi = check(phi->getIncomingValue(i), depth + 1, ci_depth);
          if (pi == Prov::NonBase) {
            any_nonbase = true;
            break;
          }
          cphi = std::min(cphi, ci_depth);
          if (pi == Prov::Derived) any_derived = true;
        }
        if (!any_nonbase) {
          sub_min_cycle_depth = cphi;
          res = any_derived ? Prov::Derived : Prov::Cycle;
        }
      }
    }

    active_depth.erase(cur);
    if (res == Prov::Cycle && sub_min_cycle_depth >= depth) {
      res = Prov::NonBase;
    }
    out_min_cycle_depth = std::min(out_min_cycle_depth, sub_min_cycle_depth);
    if (res == Prov::NonBase || sub_min_cycle_depth >= depth) {
      memo[cur] = res;
    }
    return res;
  };

  unsigned root_min_cycle_depth = UINT_MAX;
  plan.derived = (check(val, 0, root_min_cycle_depth) == Prov::Derived);
  return plan;
}

bool must_derive_from_alloca(const llvm::Value* val, const llvm::AllocaInst* base_alloca, const llvm::Value* base_int,
                             const llvm::DataLayout& dl, const AllocaProvenanceOptions& opts) {
  return analyze_alloca_provenance(val, base_alloca, base_int, dl, opts).derived;
}

std::optional<std::pair<VA, VA>> read_image_bounds(const llvm::Module& mod) {
  const auto* nmd = mod.getNamedMetadata(intrinsics::kMdImageBounds);
  if (!nmd || nmd->getNumOperands() == 0) return std::nullopt;
  const auto* node = nmd->getOperand(0);
  if (!node || node->getNumOperands() < 2) return std::nullopt;
  const auto* c0 = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node->getOperand(0));
  const auto* c1 = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node->getOperand(1));
  if (c0 && c1 && c1->getZExtValue() > c0->getZExtValue()) {
    return std::make_pair(c0->getZExtValue(), c1->getZExtValue());
  }
  return std::nullopt;
}

}  // namespace karyo::ir
