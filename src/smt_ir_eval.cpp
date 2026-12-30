#include <karyo/ir_semantics.hpp>
#include <karyo/smt_ir_eval.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <cstdint>

namespace karyo {

namespace {

smt::Expr guard_ub_op(const SmtIREvalContext& eval_ctx, const smt::Expr& defined, const smt::Expr& total_res,
                      unsigned bw) {
  if (eval_ctx.on_ub) {
    return eval_ctx.on_ub(defined, total_res, bw);
  }
  return smt::ite(defined, total_res, eval_ctx.fresh_sym("ub", bw));
}

unsigned resolve_type_bw(const llvm::Value* v, const llvm::Type* ty, const SmtIREvalContext& eval_ctx) {
  if (auto bw = smt_fixed_type_bits(ty, eval_ctx.ptr_bits)) {
    return *bw;
  }
  if (eval_ctx.on_unsound) {
    eval_ctx.on_unsound(v, "Unsupported or scalable LLVM type in Bitwuzla IR evaluator");
  }
  return eval_ctx.ptr_bits;
}

}  // namespace

std::optional<unsigned> smt_fixed_type_bits(const llvm::Type* ty, uint32_t ptr_bits) {
  if (!ty) return std::nullopt;
  if (ty->isIntegerTy()) return ty->getIntegerBitWidth();
  if (ty->isPointerTy()) return ptr_bits;
  if (ty->isFloatingPointTy()) {
    unsigned bits = static_cast<unsigned>(ty->getPrimitiveSizeInBits().getFixedValue());
    return bits > 0 ? std::optional<unsigned>(bits) : std::nullopt;
  }
  if (auto* fvt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    auto elem_bits = smt_fixed_type_bits(fvt->getElementType(), ptr_bits);
    if (!elem_bits) return std::nullopt;
    uint64_t total = static_cast<uint64_t>(fvt->getNumElements()) * (*elem_bits);
    if (total == 0 || total > 65536) return std::nullopt;
    return static_cast<unsigned>(total);
  }
  return std::nullopt;
}

smt::Expr smt_bv_from_apint(smt::Context& ctx, const llvm::APInt& ap) {
  unsigned bw = ap.getBitWidth();
  if (bw <= 64) {
    return ctx.bv_val(ap.getZExtValue(), bw);
  }
  smt::Expr res = ctx.bv_val(ap.extractBitsAsZExtValue(64, 0), 64);
  unsigned pos = 64;
  while (pos < bw) {
    unsigned chunk = std::min<unsigned>(64, bw - pos);
    smt::Expr hi = ctx.bv_val(ap.extractBitsAsZExtValue(chunk, pos), chunk);
    res = smt::concat(hi, res);
    pos += chunk;
  }
  return res;
}

std::optional<smt::Expr> smt_eval_icmp_predicate(llvm::CmpInst::Predicate pred, const smt::Expr& a,
                                                 const smt::Expr& b) {
  switch (pred) {
    case llvm::CmpInst::ICMP_EQ:
      return a == b;
    case llvm::CmpInst::ICMP_NE:
      return a != b;
    case llvm::CmpInst::ICMP_UGT:
      return smt::ugt(a, b);
    case llvm::CmpInst::ICMP_UGE:
      return smt::uge(a, b);
    case llvm::CmpInst::ICMP_ULT:
      return smt::ult(a, b);
    case llvm::CmpInst::ICMP_ULE:
      return smt::ule(a, b);
    case llvm::CmpInst::ICMP_SGT:
      return smt::sgt(a, b);
    case llvm::CmpInst::ICMP_SGE:
      return smt::sge(a, b);
    case llvm::CmpInst::ICMP_SLT:
      return smt::slt(a, b);
    case llvm::CmpInst::ICMP_SLE:
      return smt::sle(a, b);
    default:
      return std::nullopt;
  }
}

SmtEvalResult smt_eval_pure_value(const llvm::Value* v, const SmtIREvalContext& eval_ctx) {
  if (!v) return SmtEvalResult::make_unsupported("Null LLVM value");

  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return SmtEvalResult::make_ok(smt_bv_from_apint(eval_ctx.ctx, ci->getValue()));
  }
  if (auto* cfp = llvm::dyn_cast<llvm::ConstantFP>(v)) {
    return SmtEvalResult::make_ok(smt_bv_from_apint(eval_ctx.ctx, cfp->getValueAPF().bitcastToAPInt()));
  }
  if (auto* caz = llvm::dyn_cast<llvm::ConstantAggregateZero>(v)) {
    if (auto bw = smt_fixed_type_bits(caz->getType(), eval_ctx.ptr_bits)) {
      return SmtEvalResult::make_ok(smt_bv_from_apint(eval_ctx.ctx, llvm::APInt::getZero(*bw)));
    }
    return SmtEvalResult::make_unsupported("Unsupported ConstantAggregateZero type");
  }
  if (auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(v)) {
    const unsigned n = cdv->getNumElements();
    if (n == 0) return SmtEvalResult::make_unsupported("Empty ConstantDataVector");
    SmtEvalResult first = smt_eval_pure_value(cdv->getElementAsConstant(0), eval_ctx);
    if (!first.ok()) return first;
    smt::Expr acc = *first.expr;
    for (unsigned i = 1; i < n; ++i) {
      SmtEvalResult elem = smt_eval_pure_value(cdv->getElementAsConstant(i), eval_ctx);
      if (!elem.ok()) return elem;
      acc = smt::concat(*elem.expr, acc);
    }
    return SmtEvalResult::make_ok(std::move(acc));
  }
  if (auto* cv = llvm::dyn_cast<llvm::ConstantVector>(v)) {
    const unsigned n = cv->getNumOperands();
    if (n == 0) return SmtEvalResult::make_unsupported("Empty ConstantVector");
    SmtEvalResult first = smt_eval_pure_value(cv->getOperand(0), eval_ctx);
    if (!first.ok()) return first;
    smt::Expr acc = *first.expr;
    for (unsigned i = 1; i < n; ++i) {
      SmtEvalResult elem = smt_eval_pure_value(cv->getOperand(i), eval_ctx);
      if (!elem.ok()) return elem;
      acc = smt::concat(*elem.expr, acc);
    }
    return SmtEvalResult::make_ok(std::move(acc));
  }
  if (llvm::isa<llvm::PoisonValue>(v)) {
    if (eval_ctx.on_poison) {
      eval_ctx.on_poison(v, "Poison value encountered in Bitwuzla IR evaluator");
    }
    unsigned bw = resolve_type_bw(v, v->getType(), eval_ctx);
    return SmtEvalResult::make_ok(eval_ctx.fresh_sym("poison", bw));
  }
  if (llvm::isa<llvm::UndefValue>(v)) {
    unsigned bw = resolve_type_bw(v, v->getType(), eval_ctx);
    return SmtEvalResult::make_ok(eval_ctx.fresh_sym("undef", bw));
  }
  if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
    if ((ce->getOpcode() == llvm::Instruction::IntToPtr || ce->getOpcode() == llvm::Instruction::PtrToInt) &&
        !ce->getType()->isVectorTy()) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
        if (auto dst_bw = smt_fixed_type_bits(ce->getType(), eval_ctx.ptr_bits)) {
          return SmtEvalResult::make_ok(smt_bv_from_apint(eval_ctx.ctx, ci->getValue().zextOrTrunc(*dst_bw)));
        }
      }
    }
  }
  return SmtEvalResult::make_unsupported();
}

SmtEvalResult smt_eval_pure_instruction(const llvm::Instruction* inst, const SmtIREvalContext& eval_ctx) {
  if (!inst) return SmtEvalResult::make_unsupported("Null LLVM instruction");
  smt::Context& ctx = eval_ctx.ctx;

  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
    const unsigned opc = bo->getOpcode();
    const bool is_int_vec_bitwise =
        (opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) &&
        llvm::isa<llvm::FixedVectorType>(bo->getType()) &&
        llvm::cast<llvm::FixedVectorType>(bo->getType())->getElementType()->isIntegerTy();
    if (!bo->getType()->isIntegerTy() && !is_int_vec_bitwise) {
      return SmtEvalResult::make_unsupported(std::string("Unsupported non-integer BinaryOperator: ") +
                                             bo->getOpcodeName());
    }
    smt::Expr a = eval_ctx.eval_operand(bo->getOperand(0));
    smt::Expr b = eval_ctx.eval_operand(bo->getOperand(1));
    unsigned bw = a.bw();
    smt::Expr res;
    smt::Expr defined = ctx.bool_val(true);
    bool need_guard = false;
    switch (opc) {
      case llvm::Instruction::Add:
        res = a + b;
        break;
      case llvm::Instruction::Sub:
        res = a - b;
        break;
      case llvm::Instruction::Mul:
        res = a * b;
        break;
      case llvm::Instruction::UDiv:
        res = smt::udiv(a, b);
        defined = (b != ctx.bv_val(0, bw));
        need_guard = true;
        break;
      case llvm::Instruction::SDiv: {
        smt::Expr smin = smt_bv_from_apint(ctx, llvm::APInt::getSignedMinValue(bw));
        smt::Expr neg1 = smt_bv_from_apint(ctx, llvm::APInt::getAllOnes(bw));
        res = smt::sdiv(a, b);
        defined = (b != ctx.bv_val(0, bw)) && !(a == smin && b == neg1);
        need_guard = true;
        break;
      }
      case llvm::Instruction::URem:
        res = smt::urem(a, b);
        defined = (b != ctx.bv_val(0, bw));
        need_guard = true;
        break;
      case llvm::Instruction::SRem: {
        smt::Expr smin = smt_bv_from_apint(ctx, llvm::APInt::getSignedMinValue(bw));
        smt::Expr neg1 = smt_bv_from_apint(ctx, llvm::APInt::getAllOnes(bw));
        res = smt::srem(a, b);
        defined = (b != ctx.bv_val(0, bw)) && !(a == smin && b == neg1);
        need_guard = true;
        break;
      }
      case llvm::Instruction::Shl:
        res = smt::shl(a, b);
        defined = smt::ult(b, smt_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        need_guard = true;
        break;
      case llvm::Instruction::LShr:
        res = smt::lshr(a, b);
        defined = smt::ult(b, smt_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        need_guard = true;
        break;
      case llvm::Instruction::AShr:
        res = smt::ashr(a, b);
        defined = smt::ult(b, smt_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        need_guard = true;
        break;
      case llvm::Instruction::And:
        res = a & b;
        break;
      case llvm::Instruction::Or:
        res = a | b;
        break;
      case llvm::Instruction::Xor:
        res = a ^ b;
        break;
      default:
        return SmtEvalResult::make_unsupported(std::string("Unsupported BinaryOperator: ") + bo->getOpcodeName());
    }

    if (const auto* ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(bo)) {
      if (ob->hasNoUnsignedWrap()) {
        switch (opc) {
          case llvm::Instruction::Add:
            defined = defined && !smt::uadd_overflows(a, b);
            need_guard = true;
            break;
          case llvm::Instruction::Sub:
            defined = defined && !smt::usub_overflows(a, b);
            need_guard = true;
            break;
          case llvm::Instruction::Mul:
            defined = defined && !smt::umul_overflows(a, b);
            need_guard = true;
            break;
          case llvm::Instruction::Shl:
            defined = defined && (smt::lshr(res, b) == a);
            need_guard = true;
            break;
          default:
            break;
        }
      }
      if (ob->hasNoSignedWrap()) {
        switch (opc) {
          case llvm::Instruction::Add:
            defined = defined && !smt::sadd_overflows(a, b);
            need_guard = true;
            break;
          case llvm::Instruction::Sub:
            defined = defined && !smt::ssub_overflows(a, b);
            need_guard = true;
            break;
          case llvm::Instruction::Mul:
            defined = defined && !smt::smul_overflows(a, b);
            need_guard = true;
            break;
          case llvm::Instruction::Shl:
            defined = defined && (smt::ashr(res, b) == a);
            need_guard = true;
            break;
          default:
            break;
        }
      }
    }
    if (const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo); pdo && pdo->isDisjoint()) {
      defined = defined && ((a & b) == ctx.bv_val(0, bw));
      need_guard = true;
    }
    if (const auto* peo = llvm::dyn_cast<llvm::PossiblyExactOperator>(bo); peo && peo->isExact()) {
      switch (opc) {
        case llvm::Instruction::UDiv:
          defined = defined && (smt::urem(a, b) == ctx.bv_val(0, bw));
          need_guard = true;
          break;
        case llvm::Instruction::SDiv:
          defined = defined && (smt::srem(a, b) == ctx.bv_val(0, bw));
          need_guard = true;
          break;
        case llvm::Instruction::LShr:
        case llvm::Instruction::AShr:
          defined = defined && (smt::shl(res, b) == a);
          need_guard = true;
          break;
        default:
          break;
      }
    }
    if (need_guard) {
      return SmtEvalResult::make_ok(guard_ub_op(eval_ctx, defined, res, bw));
    }
    return SmtEvalResult::make_ok(res);
  }

  if (auto* ci = llvm::dyn_cast<llvm::CastInst>(inst)) {
    auto opc = ci->getOpcode();
    const llvm::Type* src_ty = ci->getSrcTy();
    const llvm::Type* dst_ty = ci->getDestTy();
    const auto src_bits_opt = smt_fixed_type_bits(src_ty, eval_ctx.ptr_bits);
    const auto dst_bits_opt = smt_fixed_type_bits(dst_ty, eval_ctx.ptr_bits);
    const bool is_supported_cast =
        src_bits_opt && dst_bits_opt &&
        (((opc == llvm::Instruction::Trunc || opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
          src_ty->isIntegerTy() && dst_ty->isIntegerTy()) ||
         (opc == llvm::Instruction::PtrToInt && src_ty->isPointerTy() && dst_ty->isIntegerTy()) ||
         (opc == llvm::Instruction::IntToPtr && src_ty->isIntegerTy() && dst_ty->isPointerTy()) ||
         (opc == llvm::Instruction::BitCast && *src_bits_opt == *dst_bits_opt));
    if (!is_supported_cast) {
      return SmtEvalResult::make_unsupported(std::string("Unsupported CastInst: ") + ci->getOpcodeName());
    }
    smt::Expr s = eval_ctx.eval_operand(ci->getOperand(0));
    unsigned sbw = s.bw();
    unsigned dbw = *dst_bits_opt;
    smt::Expr res = s;
    if (opc == llvm::Instruction::Trunc && dbw < sbw) {
      res = s.extract(dbw - 1, 0);
    } else if (opc == llvm::Instruction::ZExt && dbw > sbw) {
      res = smt::zext(s, dbw - sbw);
    } else if (opc == llvm::Instruction::SExt && dbw > sbw) {
      res = smt::sext(s, dbw - sbw);
    } else if (dbw < sbw) {
      res = s.extract(dbw - 1, 0);
    } else if (dbw > sbw) {
      res = smt::zext(s, dbw - sbw);
    }

    smt::Expr defined = ctx.bool_val(true);
    bool need_guard = false;
    if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(ci); nni && nni->hasNonNeg()) {
      defined = defined && (s.extract(sbw - 1, sbw - 1) == ctx.bv_val(0, 1));
      need_guard = true;
    }
    if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(ci); trunc && dbw < sbw) {
      if (trunc->hasNoUnsignedWrap()) {
        defined = defined && (smt::zext(res, sbw - dbw) == s);
        need_guard = true;
      }
      if (trunc->hasNoSignedWrap()) {
        defined = defined && (smt::sext(res, sbw - dbw) == s);
        need_guard = true;
      }
    }
    if (need_guard) {
      return SmtEvalResult::make_ok(guard_ub_op(eval_ctx, defined, res, dbw));
    }
    return SmtEvalResult::make_ok(res);
  }

  if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
    if (!ic->getType()->isIntegerTy(1) || !ic->getOperand(0)->getType()->isIntOrPtrTy()) {
      return SmtEvalResult::make_unsupported("Vector or non-scalar ICmpInst not supported");
    }
    smt::Expr a = eval_ctx.eval_operand(ic->getOperand(0));
    smt::Expr b = eval_ctx.eval_operand(ic->getOperand(1));
    std::optional<smt::Expr> cond_b = smt_eval_icmp_predicate(ic->getPredicate(), a, b);
    if (!cond_b) {
      return SmtEvalResult::make_unsupported("Unsupported ICmp predicate");
    }
    return SmtEvalResult::make_ok(smt::ite(*cond_b, ctx.bv_val(1, 1), ctx.bv_val(0, 1)));
  }

  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
    if (!sel->getCondition()->getType()->isIntegerTy(1) || !sel->getType()->isIntOrPtrTy()) {
      return SmtEvalResult::make_unsupported("Vector or non-scalar SelectInst not supported");
    }
    smt::Expr c = eval_ctx.eval_operand(sel->getCondition());
    smt::Expr tv = eval_ctx.eval_operand(sel->getTrueValue());
    smt::Expr fv = eval_ctx.eval_operand(sel->getFalseValue());
    return SmtEvalResult::make_ok(smt::ite(c == ctx.bv_val(1, 1), tv, fv));
  }

  if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
    if (!fi->getType()->isIntOrPtrTy()) {
      return SmtEvalResult::make_unsupported("Non-scalar FreezeInst not supported");
    }
    const llvm::Value* op = fi->getOperand(0);
    if (llvm::isa<llvm::PoisonValue>(op) || llvm::isa<llvm::UndefValue>(op)) {
      unsigned bw = resolve_type_bw(fi, fi->getType(), eval_ctx);
      return SmtEvalResult::make_ok(eval_ctx.fresh_sym("freeze", bw));
    }
    return SmtEvalResult::make_ok(eval_ctx.eval_operand(op));
  }

  if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(inst)) {
    auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
    if (!intr || ev->getNumIndices() != 1 || !ev->getType()->isIntegerTy() || intr->arg_size() < 2 ||
        !intr->getArgOperand(0)->getType()->isIntegerTy() || !intr->getArgOperand(1)->getType()->isIntegerTy()) {
      return SmtEvalResult::make_unsupported("Unsupported ExtractValueInst");
    }
    unsigned idx = ev->getIndices()[0];
    if (idx != 0 && idx != 1) {
      return SmtEvalResult::make_unsupported("Unsupported ExtractValueInst index");
    }
    llvm::Intrinsic::ID iid = intr->getIntrinsicID();
    if (!ir::is_overflow_intrinsic(iid)) {
      return SmtEvalResult::make_unsupported("Unsupported overflow intrinsic");
    }
    smt::Expr a = eval_ctx.eval_operand(intr->getArgOperand(0));
    smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
    if (idx == 0) {
      switch (iid) {
        case llvm::Intrinsic::uadd_with_overflow:
        case llvm::Intrinsic::sadd_with_overflow:
          return SmtEvalResult::make_ok(a + b);
        case llvm::Intrinsic::usub_with_overflow:
        case llvm::Intrinsic::ssub_with_overflow:
          return SmtEvalResult::make_ok(a - b);
        case llvm::Intrinsic::umul_with_overflow:
        case llvm::Intrinsic::smul_with_overflow:
          return SmtEvalResult::make_ok(a * b);
        default:
          return SmtEvalResult::make_unsupported("Unsupported overflow intrinsic");
      }
    }
    smt::Expr ov_b = ctx.bool_val(false);
    switch (iid) {
      case llvm::Intrinsic::uadd_with_overflow:
        ov_b = smt::uadd_overflows(a, b);
        break;
      case llvm::Intrinsic::sadd_with_overflow:
        ov_b = smt::sadd_overflows(a, b);
        break;
      case llvm::Intrinsic::usub_with_overflow:
        ov_b = smt::usub_overflows(a, b);
        break;
      case llvm::Intrinsic::ssub_with_overflow:
        ov_b = smt::ssub_overflows(a, b);
        break;
      case llvm::Intrinsic::umul_with_overflow:
        ov_b = smt::umul_overflows(a, b);
        break;
      case llvm::Intrinsic::smul_with_overflow:
        ov_b = smt::smul_overflows(a, b);
        break;
      default:
        return SmtEvalResult::make_unsupported("Unsupported overflow intrinsic");
    }
    return SmtEvalResult::make_ok(smt::ite(ov_b, ctx.bv_val(1, 1), ctx.bv_val(0, 1)));
  }

  if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
    if (intr->arg_size() == 0 || !intr->getType()->isIntegerTy() || !intr->getArgOperand(0)->getType()->isIntegerTy()) {
      return SmtEvalResult::make_unsupported();
    }
    const llvm::Intrinsic::ID iid = intr->getIntrinsicID();
    const unsigned arg0_bw = intr->getArgOperand(0)->getType()->getIntegerBitWidth();
    switch (iid) {
      case llvm::Intrinsic::bswap:
        if (arg0_bw % 16 != 0) return SmtEvalResult::make_unsupported("Unsupported bswap bitwidth");
        break;
      case llvm::Intrinsic::bitreverse:
      case llvm::Intrinsic::ctpop:
      case llvm::Intrinsic::ctlz:
      case llvm::Intrinsic::cttz:
        break;
      case llvm::Intrinsic::fshl:
      case llvm::Intrinsic::fshr:
        if (intr->arg_size() < 3) return SmtEvalResult::make_unsupported("Malformed funnel-shift intrinsic");
        break;
      case llvm::Intrinsic::smin:
      case llvm::Intrinsic::smax:
      case llvm::Intrinsic::umin:
      case llvm::Intrinsic::umax:
      case llvm::Intrinsic::sadd_sat:
      case llvm::Intrinsic::uadd_sat:
      case llvm::Intrinsic::ssub_sat:
      case llvm::Intrinsic::usub_sat:
      case llvm::Intrinsic::abs:
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed scalar arithmetic intrinsic");
        break;
      default:
        return SmtEvalResult::make_unsupported();
    }
    smt::Expr a = eval_ctx.eval_operand(intr->getArgOperand(0));
    unsigned bw = a.bw();

    switch (iid) {
      case llvm::Intrinsic::bswap: {
        if (bw % 16 != 0) return SmtEvalResult::make_unsupported("Unsupported bswap bitwidth");
        unsigned bytes = bw / 8;
        smt::Expr swp = a.extract(bytes * 8 - 1, (bytes - 1) * 8);
        for (int b_i = static_cast<int>(bytes) - 2; b_i >= 0; --b_i) {
          swp = smt::concat(a.extract(b_i * 8 + 7, b_i * 8), swp);
        }
        return SmtEvalResult::make_ok(swp);
      }
      case llvm::Intrinsic::bitreverse: {
        smt::Expr rev = a.extract(0, 0);
        for (unsigned k = 1; k < bw; ++k) {
          rev = smt::concat(rev, a.extract(k, k));
        }
        return SmtEvalResult::make_ok(rev);
      }
      case llvm::Intrinsic::ctpop: {
        if (bw == 1) return SmtEvalResult::make_ok(a);
        smt::Expr sum = ctx.bv_val(0, bw);
        for (unsigned k = 0; k < bw; ++k) {
          sum = sum + smt::zext(a.extract(k, k), bw - 1);
        }
        return SmtEvalResult::make_ok(sum);
      }
      case llvm::Intrinsic::ctlz: {
        smt::Expr res_lz = ctx.bv_val(bw, bw);
        for (unsigned k = 0; k < bw; ++k) {
          res_lz = smt::ite(a.extract(k, k) == ctx.bv_val(1, 1), ctx.bv_val(bw - 1 - k, bw), res_lz);
        }
        if (intr->arg_size() >= 2) {
          smt::Expr izp = eval_ctx.eval_operand(intr->getArgOperand(1));
          smt::Expr defined = ((izp == ctx.bv_val(0, 1)) || (a != ctx.bv_val(0, bw))).simplify();
          if (!defined.is_true()) {
            return SmtEvalResult::make_ok(guard_ub_op(eval_ctx, defined, res_lz, bw));
          }
        }
        return SmtEvalResult::make_ok(res_lz);
      }
      case llvm::Intrinsic::cttz: {
        smt::Expr res_tz = ctx.bv_val(bw, bw);
        for (int k = static_cast<int>(bw) - 1; k >= 0; --k) {
          res_tz = smt::ite(a.extract(k, k) == ctx.bv_val(1, 1), ctx.bv_val(k, bw), res_tz);
        }
        if (intr->arg_size() >= 2) {
          smt::Expr izp = eval_ctx.eval_operand(intr->getArgOperand(1));
          smt::Expr defined = ((izp == ctx.bv_val(0, 1)) || (a != ctx.bv_val(0, bw))).simplify();
          if (!defined.is_true()) {
            return SmtEvalResult::make_ok(guard_ub_op(eval_ctx, defined, res_tz, bw));
          }
        }
        return SmtEvalResult::make_ok(res_tz);
      }
      case llvm::Intrinsic::fshl: {
        if (intr->arg_size() < 3) return SmtEvalResult::make_unsupported("Malformed fshl intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        smt::Expr s = eval_ctx.eval_operand(intr->getArgOperand(2));
        smt::Expr amt = smt::urem(s, smt_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        smt::Expr wide = smt::concat(a, b);
        smt::Expr wide_amt = smt::zext(amt, bw);
        smt::Expr shifted = smt::shl(wide, wide_amt);
        return SmtEvalResult::make_ok(shifted.extract(2 * bw - 1, bw));
      }
      case llvm::Intrinsic::fshr: {
        if (intr->arg_size() < 3) return SmtEvalResult::make_unsupported("Malformed fshr intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        smt::Expr s = eval_ctx.eval_operand(intr->getArgOperand(2));
        smt::Expr amt = smt::urem(s, smt_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        smt::Expr wide = smt::concat(a, b);
        smt::Expr wide_amt = smt::zext(amt, bw);
        smt::Expr shifted = smt::lshr(wide, wide_amt);
        return SmtEvalResult::make_ok(shifted.extract(bw - 1, 0));
      }
      case llvm::Intrinsic::smin: {
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed smin intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return SmtEvalResult::make_ok(smt::ite(smt::slt(a, b), a, b));
      }
      case llvm::Intrinsic::smax: {
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed smax intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return SmtEvalResult::make_ok(smt::ite(smt::sgt(a, b), a, b));
      }
      case llvm::Intrinsic::umin: {
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed umin intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return SmtEvalResult::make_ok(smt::ite(smt::ult(a, b), a, b));
      }
      case llvm::Intrinsic::umax: {
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed umax intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return SmtEvalResult::make_ok(smt::ite(smt::ugt(a, b), a, b));
      }
      case llvm::Intrinsic::sadd_sat:
      case llvm::Intrinsic::ssub_sat: {
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed signed sat intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        smt::Expr wa = smt::sext(a, 1);
        smt::Expr wb = smt::sext(b, 1);
        smt::Expr wres = (iid == llvm::Intrinsic::sadd_sat) ? (wa + wb) : (wa - wb);
        smt::Expr smax = smt_bv_from_apint(ctx, llvm::APInt::getSignedMaxValue(bw).sext(bw + 1));
        smt::Expr smin = smt_bv_from_apint(ctx, llvm::APInt::getSignedMinValue(bw).sext(bw + 1));
        smt::Expr clamped = smt::ite(smt::sgt(wres, smax), smax, smt::ite(smt::slt(wres, smin), smin, wres));
        return SmtEvalResult::make_ok(clamped.extract(bw - 1, 0));
      }
      case llvm::Intrinsic::uadd_sat: {
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed uadd_sat intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        smt::Expr wa = smt::zext(a, 1);
        smt::Expr wb = smt::zext(b, 1);
        smt::Expr wsum = wa + wb;
        smt::Expr umax = smt_bv_from_apint(ctx, llvm::APInt::getAllOnes(bw));
        return SmtEvalResult::make_ok(
            smt::ite(wsum.extract(bw, bw) == ctx.bv_val(1, 1), umax, wsum.extract(bw - 1, 0)));
      }
      case llvm::Intrinsic::usub_sat: {
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed usub_sat intrinsic");
        smt::Expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return SmtEvalResult::make_ok(smt::ite(smt::ult(a, b), ctx.bv_val(0, bw), a - b));
      }
      case llvm::Intrinsic::abs: {
        if (intr->arg_size() < 2) return SmtEvalResult::make_unsupported("Malformed abs intrinsic");
        smt::Expr zero = ctx.bv_val(0, bw);
        smt::Expr res_abs = smt::ite(smt::slt(a, zero), zero - a, a);
        smt::Expr iimp = eval_ctx.eval_operand(intr->getArgOperand(1));
        smt::Expr smin = smt_bv_from_apint(ctx, llvm::APInt::getSignedMinValue(bw));
        smt::Expr defined = ((iimp == ctx.bv_val(0, 1)) || (a != smin)).simplify();
        if (!defined.is_true()) {
          return SmtEvalResult::make_ok(guard_ub_op(eval_ctx, defined, res_abs, bw));
        }
        return SmtEvalResult::make_ok(res_abs);
      }
      default:
        return SmtEvalResult::make_unsupported();
    }
  }

  return SmtEvalResult::make_unsupported(std::string("Unsupported instruction: ") + inst->getOpcodeName());
}

}  // namespace karyo
