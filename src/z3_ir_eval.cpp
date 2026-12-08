#include <karyo/z3_ir_eval.hpp>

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

z3::expr guard_ub_op(const Z3IREvalContext& eval_ctx, const z3::expr& defined, const z3::expr& total_res, unsigned bw) {
  if (eval_ctx.on_ub) {
    return eval_ctx.on_ub(defined, total_res, bw);
  }
  return z3::ite(defined, total_res, eval_ctx.fresh_sym("ub", bw));
}

unsigned resolve_type_bw(const llvm::Value* v, const llvm::Type* ty, const Z3IREvalContext& eval_ctx) {
  if (auto bw = z3_fixed_type_bits(ty, eval_ctx.ptr_bits)) {
    return *bw;
  }
  if (eval_ctx.on_unsound) {
    eval_ctx.on_unsound(v, "Unsupported or scalable LLVM type in Z3 IR evaluator");
  }
  return eval_ctx.ptr_bits;
}

}  // namespace

std::optional<unsigned> z3_fixed_type_bits(const llvm::Type* ty, uint32_t ptr_bits) {
  if (!ty) return std::nullopt;
  if (ty->isIntegerTy()) return ty->getIntegerBitWidth();
  if (ty->isPointerTy()) return ptr_bits;
  if (ty->isFloatingPointTy()) {
    unsigned bits = static_cast<unsigned>(ty->getPrimitiveSizeInBits().getFixedValue());
    return bits > 0 ? std::optional<unsigned>(bits) : std::nullopt;
  }
  if (auto* fvt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    auto elem_bits = z3_fixed_type_bits(fvt->getElementType(), ptr_bits);
    if (!elem_bits) return std::nullopt;
    uint64_t total = static_cast<uint64_t>(fvt->getNumElements()) * (*elem_bits);
    if (total == 0 || total > 65536) return std::nullopt;
    return static_cast<unsigned>(total);
  }
  return std::nullopt;
}

z3::expr z3_bv_from_apint(z3::context& ctx, const llvm::APInt& ap) {
  unsigned bw = ap.getBitWidth();
  if (bw <= 64) {
    return ctx.bv_val(ap.getZExtValue(), bw);
  }
  z3::expr res = ctx.bv_val(ap.extractBitsAsZExtValue(64, 0), 64);
  unsigned pos = 64;
  while (pos < bw) {
    unsigned chunk = std::min<unsigned>(64, bw - pos);
    z3::expr hi = ctx.bv_val(ap.extractBitsAsZExtValue(chunk, pos), chunk);
    res = z3::concat(hi, res);
    pos += chunk;
  }
  return res;
}

Z3EvalResult z3_eval_pure_value(const llvm::Value* v, const Z3IREvalContext& eval_ctx) {
  if (!v) return Z3EvalResult::make_unsupported("Null LLVM value");

  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return Z3EvalResult::make_ok(z3_bv_from_apint(eval_ctx.ctx, ci->getValue()));
  }
  if (llvm::isa<llvm::PoisonValue>(v)) {
    if (eval_ctx.on_poison) {
      eval_ctx.on_poison(v, "Poison value encountered in Z3 IR evaluator");
    }
    unsigned bw = resolve_type_bw(v, v->getType(), eval_ctx);
    return Z3EvalResult::make_ok(eval_ctx.fresh_sym("poison", bw));
  }
  if (llvm::isa<llvm::UndefValue>(v)) {
    unsigned bw = resolve_type_bw(v, v->getType(), eval_ctx);
    return Z3EvalResult::make_ok(eval_ctx.fresh_sym("undef", bw));
  }
  if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
    if ((ce->getOpcode() == llvm::Instruction::IntToPtr || ce->getOpcode() == llvm::Instruction::PtrToInt) &&
        !ce->getType()->isVectorTy()) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
        if (auto dst_bw = z3_fixed_type_bits(ce->getType(), eval_ctx.ptr_bits)) {
          return Z3EvalResult::make_ok(z3_bv_from_apint(eval_ctx.ctx, ci->getValue().zextOrTrunc(*dst_bw)));
        }
      }
    }
  }
  return Z3EvalResult::make_unsupported();
}

Z3EvalResult z3_eval_pure_instruction(const llvm::Instruction* inst, const Z3IREvalContext& eval_ctx) {
  if (!inst) return Z3EvalResult::make_unsupported("Null LLVM instruction");
  z3::context& ctx = eval_ctx.ctx;

  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
    if (!bo->getType()->isIntegerTy()) {
      return Z3EvalResult::make_unsupported(std::string("Unsupported non-integer BinaryOperator: ") +
                                            bo->getOpcodeName());
    }
    z3::expr a = eval_ctx.eval_operand(bo->getOperand(0));
    z3::expr b = eval_ctx.eval_operand(bo->getOperand(1));
    unsigned bw = a.get_sort().bv_size();
    z3::expr res(ctx);
    z3::expr defined = ctx.bool_val(true);
    bool need_guard = false;
    const unsigned opc = bo->getOpcode();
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
        res = z3::udiv(a, b);
        defined = (b != ctx.bv_val(0, bw));
        need_guard = true;
        break;
      case llvm::Instruction::SDiv: {
        z3::expr smin = z3_bv_from_apint(ctx, llvm::APInt::getSignedMinValue(bw));
        z3::expr neg1 = z3_bv_from_apint(ctx, llvm::APInt::getAllOnes(bw));
        res = a / b;
        defined = (b != ctx.bv_val(0, bw)) && !(a == smin && b == neg1);
        need_guard = true;
        break;
      }
      case llvm::Instruction::URem:
        res = z3::urem(a, b);
        defined = (b != ctx.bv_val(0, bw));
        need_guard = true;
        break;
      case llvm::Instruction::SRem: {
        z3::expr smin = z3_bv_from_apint(ctx, llvm::APInt::getSignedMinValue(bw));
        z3::expr neg1 = z3_bv_from_apint(ctx, llvm::APInt::getAllOnes(bw));
        res = z3::srem(a, b);
        defined = (b != ctx.bv_val(0, bw)) && !(a == smin && b == neg1);
        need_guard = true;
        break;
      }
      case llvm::Instruction::Shl:
        res = z3::shl(a, b);
        defined = z3::ult(b, z3_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        need_guard = true;
        break;
      case llvm::Instruction::LShr:
        res = z3::lshr(a, b);
        defined = z3::ult(b, z3_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        need_guard = true;
        break;
      case llvm::Instruction::AShr:
        res = z3::ashr(a, b);
        defined = z3::ult(b, z3_bv_from_apint(ctx, llvm::APInt(bw, bw)));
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
        return Z3EvalResult::make_unsupported(std::string("Unsupported BinaryOperator: ") + bo->getOpcodeName());
    }

    if (const auto* ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(bo)) {
      if (ob->hasNoUnsignedWrap()) {
        switch (opc) {
          case llvm::Instruction::Add:
            defined = defined && z3::bvadd_no_overflow(a, b, /*is_signed=*/false);
            need_guard = true;
            break;
          case llvm::Instruction::Sub:
            defined = defined && z3::bvsub_no_underflow(a, b, /*is_signed=*/false);
            need_guard = true;
            break;
          case llvm::Instruction::Mul:
            defined = defined && z3::bvmul_no_overflow(a, b, /*is_signed=*/false);
            need_guard = true;
            break;
          case llvm::Instruction::Shl:
            defined = defined && (z3::lshr(res, b) == a);
            need_guard = true;
            break;
          default:
            break;
        }
      }
      if (ob->hasNoSignedWrap()) {
        switch (opc) {
          case llvm::Instruction::Add:
            defined = defined && z3::bvadd_no_overflow(a, b, /*is_signed=*/true) && z3::bvadd_no_underflow(a, b);
            need_guard = true;
            break;
          case llvm::Instruction::Sub:
            defined = defined && z3::bvsub_no_overflow(a, b) && z3::bvsub_no_underflow(a, b, /*is_signed=*/true);
            need_guard = true;
            break;
          case llvm::Instruction::Mul:
            defined = defined && z3::bvmul_no_overflow(a, b, /*is_signed=*/true) && z3::bvmul_no_underflow(a, b);
            need_guard = true;
            break;
          case llvm::Instruction::Shl:
            defined = defined && (z3::ashr(res, b) == a);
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
          defined = defined && (z3::urem(a, b) == ctx.bv_val(0, bw));
          need_guard = true;
          break;
        case llvm::Instruction::SDiv:
          defined = defined && (z3::srem(a, b) == ctx.bv_val(0, bw));
          need_guard = true;
          break;
        case llvm::Instruction::LShr:
        case llvm::Instruction::AShr:
          defined = defined && (z3::shl(res, b) == a);
          need_guard = true;
          break;
        default:
          break;
      }
    }
    if (need_guard) {
      return Z3EvalResult::make_ok(guard_ub_op(eval_ctx, defined, res, bw));
    }
    return Z3EvalResult::make_ok(res);
  }

  if (auto* ci = llvm::dyn_cast<llvm::CastInst>(inst)) {
    auto opc = ci->getOpcode();
    const llvm::Type* src_ty = ci->getSrcTy();
    const llvm::Type* dst_ty = ci->getDestTy();
    const auto src_bits_opt = z3_fixed_type_bits(src_ty, eval_ctx.ptr_bits);
    const auto dst_bits_opt = z3_fixed_type_bits(dst_ty, eval_ctx.ptr_bits);
    const bool is_supported_cast =
        src_bits_opt && dst_bits_opt &&
        (((opc == llvm::Instruction::Trunc || opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
          src_ty->isIntegerTy() && dst_ty->isIntegerTy()) ||
         (opc == llvm::Instruction::PtrToInt && src_ty->isPointerTy() && dst_ty->isIntegerTy()) ||
         (opc == llvm::Instruction::IntToPtr && src_ty->isIntegerTy() && dst_ty->isPointerTy()) ||
         (opc == llvm::Instruction::BitCast && *src_bits_opt == *dst_bits_opt));
    if (!is_supported_cast) {
      return Z3EvalResult::make_unsupported(std::string("Unsupported CastInst: ") + ci->getOpcodeName());
    }
    z3::expr s = eval_ctx.eval_operand(ci->getOperand(0));
    unsigned sbw = s.get_sort().bv_size();
    unsigned dbw = *dst_bits_opt;
    z3::expr res = s;
    if (opc == llvm::Instruction::Trunc && dbw < sbw) {
      res = s.extract(dbw - 1, 0);
    } else if (opc == llvm::Instruction::ZExt && dbw > sbw) {
      res = z3::zext(s, dbw - sbw);
    } else if (opc == llvm::Instruction::SExt && dbw > sbw) {
      res = z3::sext(s, dbw - sbw);
    } else if (dbw < sbw) {
      res = s.extract(dbw - 1, 0);
    } else if (dbw > sbw) {
      res = z3::zext(s, dbw - sbw);
    }

    z3::expr defined = ctx.bool_val(true);
    bool need_guard = false;
    if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(ci); nni && nni->hasNonNeg()) {
      defined = defined && (s.extract(sbw - 1, sbw - 1) == ctx.bv_val(0, 1));
      need_guard = true;
    }
    if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(ci); trunc && dbw < sbw) {
      if (trunc->hasNoUnsignedWrap()) {
        defined = defined && (z3::zext(res, sbw - dbw) == s);
        need_guard = true;
      }
      if (trunc->hasNoSignedWrap()) {
        defined = defined && (z3::sext(res, sbw - dbw) == s);
        need_guard = true;
      }
    }
    if (need_guard) {
      return Z3EvalResult::make_ok(guard_ub_op(eval_ctx, defined, res, dbw));
    }
    return Z3EvalResult::make_ok(res);
  }

  if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
    if (!ic->getType()->isIntegerTy(1) || !ic->getOperand(0)->getType()->isIntOrPtrTy()) {
      return Z3EvalResult::make_unsupported("Vector or non-scalar ICmpInst not supported");
    }
    z3::expr a = eval_ctx.eval_operand(ic->getOperand(0));
    z3::expr b = eval_ctx.eval_operand(ic->getOperand(1));
    z3::expr cond_b(ctx);
    switch (ic->getPredicate()) {
      case llvm::CmpInst::ICMP_EQ:
        cond_b = (a == b);
        break;
      case llvm::CmpInst::ICMP_NE:
        cond_b = (a != b);
        break;
      case llvm::CmpInst::ICMP_UGT:
        cond_b = z3::ugt(a, b);
        break;
      case llvm::CmpInst::ICMP_UGE:
        cond_b = z3::uge(a, b);
        break;
      case llvm::CmpInst::ICMP_ULT:
        cond_b = z3::ult(a, b);
        break;
      case llvm::CmpInst::ICMP_ULE:
        cond_b = z3::ule(a, b);
        break;
      case llvm::CmpInst::ICMP_SGT:
        cond_b = (a > b);
        break;
      case llvm::CmpInst::ICMP_SGE:
        cond_b = (a >= b);
        break;
      case llvm::CmpInst::ICMP_SLT:
        cond_b = (a < b);
        break;
      case llvm::CmpInst::ICMP_SLE:
        cond_b = (a <= b);
        break;
      default:
        return Z3EvalResult::make_unsupported("Unsupported ICmp predicate");
    }
    return Z3EvalResult::make_ok(z3::ite(cond_b, ctx.bv_val(1, 1), ctx.bv_val(0, 1)));
  }

  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
    if (!sel->getCondition()->getType()->isIntegerTy(1) || !sel->getType()->isIntOrPtrTy()) {
      return Z3EvalResult::make_unsupported("Vector or non-scalar SelectInst not supported");
    }
    z3::expr c = eval_ctx.eval_operand(sel->getCondition());
    z3::expr tv = eval_ctx.eval_operand(sel->getTrueValue());
    z3::expr fv = eval_ctx.eval_operand(sel->getFalseValue());
    return Z3EvalResult::make_ok(z3::ite(c == ctx.bv_val(1, 1), tv, fv));
  }

  if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
    if (!fi->getType()->isIntOrPtrTy()) {
      return Z3EvalResult::make_unsupported("Non-scalar FreezeInst not supported");
    }
    const llvm::Value* op = fi->getOperand(0);
    if (llvm::isa<llvm::PoisonValue>(op) || llvm::isa<llvm::UndefValue>(op)) {
      unsigned bw = resolve_type_bw(fi, fi->getType(), eval_ctx);
      return Z3EvalResult::make_ok(eval_ctx.fresh_sym("freeze", bw));
    }
    return Z3EvalResult::make_ok(eval_ctx.eval_operand(op));
  }

  if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(inst)) {
    auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
    if (!intr || ev->getNumIndices() != 1 || !ev->getType()->isIntegerTy() || intr->arg_size() < 2 ||
        !intr->getArgOperand(0)->getType()->isIntegerTy() || !intr->getArgOperand(1)->getType()->isIntegerTy()) {
      return Z3EvalResult::make_unsupported("Unsupported ExtractValueInst");
    }
    unsigned idx = ev->getIndices()[0];
    if (idx != 0 && idx != 1) {
      return Z3EvalResult::make_unsupported("Unsupported ExtractValueInst index");
    }
    llvm::Intrinsic::ID iid = intr->getIntrinsicID();
    const bool is_supported_ovf =
        (iid == llvm::Intrinsic::uadd_with_overflow || iid == llvm::Intrinsic::sadd_with_overflow ||
         iid == llvm::Intrinsic::usub_with_overflow || iid == llvm::Intrinsic::ssub_with_overflow ||
         iid == llvm::Intrinsic::umul_with_overflow || iid == llvm::Intrinsic::smul_with_overflow);
    if (!is_supported_ovf) {
      return Z3EvalResult::make_unsupported("Unsupported overflow intrinsic");
    }
    z3::expr a = eval_ctx.eval_operand(intr->getArgOperand(0));
    z3::expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
    if (idx == 0) {
      switch (iid) {
        case llvm::Intrinsic::uadd_with_overflow:
        case llvm::Intrinsic::sadd_with_overflow:
          return Z3EvalResult::make_ok(a + b);
        case llvm::Intrinsic::usub_with_overflow:
        case llvm::Intrinsic::ssub_with_overflow:
          return Z3EvalResult::make_ok(a - b);
        case llvm::Intrinsic::umul_with_overflow:
        case llvm::Intrinsic::smul_with_overflow:
          return Z3EvalResult::make_ok(a * b);
        default:
          return Z3EvalResult::make_unsupported("Unsupported overflow intrinsic");
      }
    }
    z3::expr ov_b = ctx.bool_val(false);
    switch (iid) {
      case llvm::Intrinsic::uadd_with_overflow:
        ov_b = !z3::bvadd_no_overflow(a, b, /*is_signed=*/false);
        break;
      case llvm::Intrinsic::sadd_with_overflow:
        ov_b = !z3::bvadd_no_overflow(a, b, /*is_signed=*/true) || !z3::bvadd_no_underflow(a, b);
        break;
      case llvm::Intrinsic::usub_with_overflow:
        ov_b = !z3::bvsub_no_underflow(a, b, /*is_signed=*/false);
        break;
      case llvm::Intrinsic::ssub_with_overflow:
        ov_b = !z3::bvsub_no_overflow(a, b) || !z3::bvsub_no_underflow(a, b, /*is_signed=*/true);
        break;
      case llvm::Intrinsic::umul_with_overflow:
        ov_b = !z3::bvmul_no_overflow(a, b, /*is_signed=*/false);
        break;
      case llvm::Intrinsic::smul_with_overflow:
        ov_b = !z3::bvmul_no_overflow(a, b, /*is_signed=*/true) || !z3::bvmul_no_underflow(a, b);
        break;
      default:
        return Z3EvalResult::make_unsupported("Unsupported overflow intrinsic");
    }
    return Z3EvalResult::make_ok(z3::ite(ov_b, ctx.bv_val(1, 1), ctx.bv_val(0, 1)));
  }

  if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
    if (intr->arg_size() == 0 || !intr->getType()->isIntegerTy() || !intr->getArgOperand(0)->getType()->isIntegerTy()) {
      return Z3EvalResult::make_unsupported();
    }
    const llvm::Intrinsic::ID iid = intr->getIntrinsicID();
    const unsigned arg0_bw = intr->getArgOperand(0)->getType()->getIntegerBitWidth();
    switch (iid) {
      case llvm::Intrinsic::bswap:
        if (arg0_bw % 16 != 0) return Z3EvalResult::make_unsupported("Unsupported bswap bitwidth");
        break;
      case llvm::Intrinsic::bitreverse:
      case llvm::Intrinsic::ctpop:
      case llvm::Intrinsic::ctlz:
      case llvm::Intrinsic::cttz:
        break;
      case llvm::Intrinsic::fshl:
      case llvm::Intrinsic::fshr:
        if (intr->arg_size() < 3) return Z3EvalResult::make_unsupported("Malformed funnel-shift intrinsic");
        break;
      case llvm::Intrinsic::smin:
      case llvm::Intrinsic::smax:
      case llvm::Intrinsic::umin:
      case llvm::Intrinsic::umax:
      case llvm::Intrinsic::abs:
        if (intr->arg_size() < 2) return Z3EvalResult::make_unsupported("Malformed scalar arithmetic intrinsic");
        break;
      default:
        return Z3EvalResult::make_unsupported();
    }
    z3::expr a = eval_ctx.eval_operand(intr->getArgOperand(0));
    unsigned bw = a.get_sort().bv_size();

    switch (iid) {
      case llvm::Intrinsic::bswap: {
        if (bw % 16 != 0) return Z3EvalResult::make_unsupported("Unsupported bswap bitwidth");
        unsigned bytes = bw / 8;
        z3::expr swp = a.extract(bytes * 8 - 1, (bytes - 1) * 8);
        for (int b_i = static_cast<int>(bytes) - 2; b_i >= 0; --b_i) {
          swp = z3::concat(a.extract(b_i * 8 + 7, b_i * 8), swp);
        }
        return Z3EvalResult::make_ok(swp);
      }
      case llvm::Intrinsic::bitreverse: {
        z3::expr rev = a.extract(0, 0);
        for (unsigned k = 1; k < bw; ++k) {
          rev = z3::concat(rev, a.extract(k, k));
        }
        return Z3EvalResult::make_ok(rev);
      }
      case llvm::Intrinsic::ctpop: {
        if (bw == 1) return Z3EvalResult::make_ok(a);
        z3::expr sum = ctx.bv_val(0, bw);
        for (unsigned k = 0; k < bw; ++k) {
          sum = sum + z3::zext(a.extract(k, k), bw - 1);
        }
        return Z3EvalResult::make_ok(sum);
      }
      case llvm::Intrinsic::ctlz: {
        z3::expr res_lz = ctx.bv_val(bw, bw);
        for (unsigned k = 0; k < bw; ++k) {
          res_lz = z3::ite(a.extract(k, k) == ctx.bv_val(1, 1), ctx.bv_val(bw - 1 - k, bw), res_lz);
        }
        if (intr->arg_size() >= 2) {
          z3::expr izp = eval_ctx.eval_operand(intr->getArgOperand(1));
          z3::expr defined = ((izp == ctx.bv_val(0, 1)) || (a != ctx.bv_val(0, bw))).simplify();
          if (!defined.is_true()) {
            return Z3EvalResult::make_ok(guard_ub_op(eval_ctx, defined, res_lz, bw));
          }
        }
        return Z3EvalResult::make_ok(res_lz);
      }
      case llvm::Intrinsic::cttz: {
        z3::expr res_tz = ctx.bv_val(bw, bw);
        for (int k = static_cast<int>(bw) - 1; k >= 0; --k) {
          res_tz = z3::ite(a.extract(k, k) == ctx.bv_val(1, 1), ctx.bv_val(k, bw), res_tz);
        }
        if (intr->arg_size() >= 2) {
          z3::expr izp = eval_ctx.eval_operand(intr->getArgOperand(1));
          z3::expr defined = ((izp == ctx.bv_val(0, 1)) || (a != ctx.bv_val(0, bw))).simplify();
          if (!defined.is_true()) {
            return Z3EvalResult::make_ok(guard_ub_op(eval_ctx, defined, res_tz, bw));
          }
        }
        return Z3EvalResult::make_ok(res_tz);
      }
      case llvm::Intrinsic::fshl: {
        if (intr->arg_size() < 3) return Z3EvalResult::make_unsupported("Malformed fshl intrinsic");
        z3::expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        z3::expr s = eval_ctx.eval_operand(intr->getArgOperand(2));
        z3::expr amt = z3::urem(s, z3_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        z3::expr wide = z3::concat(a, b);
        z3::expr wide_amt = z3::zext(amt, bw);
        z3::expr shifted = z3::shl(wide, wide_amt);
        return Z3EvalResult::make_ok(shifted.extract(2 * bw - 1, bw));
      }
      case llvm::Intrinsic::fshr: {
        if (intr->arg_size() < 3) return Z3EvalResult::make_unsupported("Malformed fshr intrinsic");
        z3::expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        z3::expr s = eval_ctx.eval_operand(intr->getArgOperand(2));
        z3::expr amt = z3::urem(s, z3_bv_from_apint(ctx, llvm::APInt(bw, bw)));
        z3::expr wide = z3::concat(a, b);
        z3::expr wide_amt = z3::zext(amt, bw);
        z3::expr shifted = z3::lshr(wide, wide_amt);
        return Z3EvalResult::make_ok(shifted.extract(bw - 1, 0));
      }
      case llvm::Intrinsic::smin: {
        if (intr->arg_size() < 2) return Z3EvalResult::make_unsupported("Malformed smin intrinsic");
        z3::expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return Z3EvalResult::make_ok(z3::ite(a < b, a, b));
      }
      case llvm::Intrinsic::smax: {
        if (intr->arg_size() < 2) return Z3EvalResult::make_unsupported("Malformed smax intrinsic");
        z3::expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return Z3EvalResult::make_ok(z3::ite(a > b, a, b));
      }
      case llvm::Intrinsic::umin: {
        if (intr->arg_size() < 2) return Z3EvalResult::make_unsupported("Malformed umin intrinsic");
        z3::expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return Z3EvalResult::make_ok(z3::ite(z3::ult(a, b), a, b));
      }
      case llvm::Intrinsic::umax: {
        if (intr->arg_size() < 2) return Z3EvalResult::make_unsupported("Malformed umax intrinsic");
        z3::expr b = eval_ctx.eval_operand(intr->getArgOperand(1));
        return Z3EvalResult::make_ok(z3::ite(z3::ugt(a, b), a, b));
      }
      case llvm::Intrinsic::abs: {
        if (intr->arg_size() < 2) return Z3EvalResult::make_unsupported("Malformed abs intrinsic");
        z3::expr zero = ctx.bv_val(0, bw);
        z3::expr res_abs = z3::ite(a < zero, zero - a, a);
        z3::expr iimp = eval_ctx.eval_operand(intr->getArgOperand(1));
        z3::expr smin = z3_bv_from_apint(ctx, llvm::APInt::getSignedMinValue(bw));
        z3::expr defined = ((iimp == ctx.bv_val(0, 1)) || (a != smin)).simplify();
        if (!defined.is_true()) {
          return Z3EvalResult::make_ok(guard_ub_op(eval_ctx, defined, res_abs, bw));
        }
        return Z3EvalResult::make_ok(res_abs);
      }
      default:
        return Z3EvalResult::make_unsupported();
    }
  }

  return Z3EvalResult::make_unsupported(std::string("Unsupported instruction: ") + inst->getOpcodeName());
}

}  // namespace karyo
