#include "cone_eval.hpp"

#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>

#include <functional>

namespace karyo::passes {

namespace {

bool is_division(unsigned opc) {
  return opc == llvm::Instruction::UDiv || opc == llvm::Instruction::SDiv || opc == llvm::Instruction::URem ||
         opc == llvm::Instruction::SRem;
}

}  // namespace

// Tracks whether the evaluated result could carry `poison` or `undef` (`may_be_poison`) while validating flag-checked
// arithmetic (`nsw`, `nuw`, `exact`, `disjoint`) and casts (`nneg`, `nuw`, `nsw`). `poison` marks an expression that is
// poison for certain; it is set only where no value results.
std::optional<llvm::APInt> try_eval_under_env(llvm::Value* root, const llvm::DenseMap<llvm::Value*, llvm::APInt>& env,
                                              bool* out_may_be_poison, bool* out_poison) {
  if (out_may_be_poison) *out_may_be_poison = false;
  if (out_poison) *out_poison = false;
  if (!root || !root->getType()->isIntegerTy() || root->getType()->getIntegerBitWidth() > ir::kMaxFiniteEvalBits) {
    return std::nullopt;
  }
  struct EvalRes {
    std::optional<llvm::APInt> val;
    bool may_be_poison = false;
    bool poison = false;
  };
  const EvalRes kPoison{std::nullopt, true, true};
  llvm::DenseMap<llvm::Value*, EvalRes> memo;
  unsigned steps = 0;
  unsigned max_steps = 96;

  std::function<EvalRes(llvm::Value*)> eval = [&](llvm::Value* v) -> EvalRes {
    if (!v || !v->getType()->isIntegerTy() || v->getType()->getIntegerBitWidth() > ir::kMaxFiniteEvalBits) {
      return {std::nullopt, true};
    }
    if (auto it = env.find(v); it != env.end()) return {it->second, false};
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return {ci->getValue(), false};
    if (auto it = memo.find(v); it != memo.end()) return it->second;
    if (++steps > max_steps) return {std::nullopt, true};
    if (llvm::isa<llvm::PoisonValue>(v)) {
      memo[v] = kPoison;
      return kPoison;
    }

    EvalRes res{std::nullopt, true};
    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      EvalRes op = eval(fr->getOperand(0));
      if (op.val && !op.may_be_poison) {
        res = {op.val, false};
      } else {
        res = {std::nullopt, false};
      }
    } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      unsigned dst_bw = ci->getType()->getIntegerBitWidth();
      EvalRes src = eval(ci->getOperand(0));
      if (src.poison) {
        res = kPoison;
      } else if (src.val) {
        if (auto cv = ir::eval_cast_inst(*ci, *src.val, dst_bw)) {
          res = {cv, src.may_be_poison};
        } else if (ir::has_cast_poison_flags(*ci)) {
          res = kPoison;
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      EvalRes c = eval(sel->getCondition());
      if (c.poison) {
        res = kPoison;
      } else if (c.val) {
        EvalRes arm = c.val->isOne() ? eval(sel->getTrueValue()) : eval(sel->getFalseValue());
        res = arm.poison ? kPoison : EvalRes{arm.val, c.may_be_poison || arm.may_be_poison};
      } else {
        if (steps >= max_steps && max_steps < 128) max_steps = std::min<unsigned>(128, steps + 16);
        EvalRes tv = eval(sel->getTrueValue());
        EvalRes fv = eval(sel->getFalseValue());
        if (!tv.poison && !fv.poison && tv.val && fv.val && *tv.val == *fv.val) {
          res = {tv.val, c.may_be_poison || tv.may_be_poison || fv.may_be_poison};
        }
      }
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      if (ic->getOperand(0)->getType()->isIntegerTy()) {
        EvalRes lhs = eval(ic->getOperand(0));
        EvalRes rhs = eval(ic->getOperand(1));
        if (lhs.poison || rhs.poison) {
          res = kPoison;
        } else if (lhs.val && rhs.val && lhs.val->getBitWidth() == rhs.val->getBitWidth()) {
          res = {llvm::APInt(1, ir::eval_icmp_op(ic->getPredicate(), *lhs.val, *rhs.val) ? 1 : 0),
                 lhs.may_be_poison || rhs.may_be_poison};
        }
      }
    } else if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(v)) {
      auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
      if (ir::is_overflow_intrinsic(ii)) {
        EvalRes lhs = eval(ii->getArgOperand(0));
        EvalRes rhs = eval(ii->getArgOperand(1));
        if (lhs.poison || rhs.poison) {
          res = kPoison;
        } else if (lhs.val && rhs.val) {
          if (auto r = ir::eval_overflow_extract(*ev, *lhs.val, *rhs.val)) {
            res = {r, lhs.may_be_poison || rhs.may_be_poison};
          }
        }
      }
    } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      const unsigned arity = ir::scalar_intrinsic_value_arity(ii);
      if (arity >= 1) {
        EvalRes a0 = eval(ii->getArgOperand(0));
        EvalRes a1 = (arity >= 2) ? eval(ii->getArgOperand(1)) : EvalRes{};
        EvalRes a2 = (arity >= 3) ? eval(ii->getArgOperand(2)) : EvalRes{};
        if (a0.poison || (arity >= 2 && a1.poison) || (arity >= 3 && a2.poison)) {
          res = kPoison;
        } else if (a0.val && (arity < 2 || a1.val) && (arity < 3 || a2.val)) {
          const llvm::APInt* b_ptr = (arity >= 2) ? &*a1.val : nullptr;
          const llvm::APInt* c_ptr = (arity >= 3) ? &*a2.val : nullptr;
          bool poison_flag_violated = false;
          if (auto iv = ir::eval_scalar_intrinsic(*ii, *a0.val, b_ptr, c_ptr, &poison_flag_violated)) {
            const bool may_p = a0.may_be_poison || (arity >= 2 && a1.may_be_poison) || (arity >= 3 && a2.may_be_poison);
            res = {iv, may_p};
          } else if (poison_flag_violated) {
            res = kPoison;
          }
        }
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      unsigned bw = bo->getType()->getIntegerBitWidth();
      unsigned opc = bo->getOpcode();
      const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
      const bool is_disjoint = (pdo && pdo->isDisjoint());
      EvalRes lhs = eval(bo->getOperand(0));
      EvalRes rhs = eval(bo->getOperand(1));
      auto other_may_poison = [](const EvalRes& er, const llvm::Value* op) -> bool {
        return er.val ? er.may_be_poison : !llvm::isGuaranteedNotToBeUndefOrPoison(op);
      };
      if (lhs.poison || rhs.poison) {
        // a division with a poison operand may be immediate UB rather than poison: left unknown
        if (!is_division(opc)) res = kPoison;
      } else if (lhs.val && (((opc == llvm::Instruction::And || opc == llvm::Instruction::Mul) && lhs.val->isZero()) ||
                             (opc == llvm::Instruction::Or && !is_disjoint && lhs.val->isAllOnes()))) {
        llvm::APInt cval = (opc == llvm::Instruction::Or) ? llvm::APInt::getAllOnes(bw) : llvm::APInt::getZero(bw);
        res = {cval, lhs.may_be_poison || other_may_poison(rhs, bo->getOperand(1))};
      } else if (rhs.val && (((opc == llvm::Instruction::And || opc == llvm::Instruction::Mul) && rhs.val->isZero()) ||
                             (opc == llvm::Instruction::Or && !is_disjoint && rhs.val->isAllOnes()))) {
        llvm::APInt cval = (opc == llvm::Instruction::Or) ? llvm::APInt::getAllOnes(bw) : llvm::APInt::getZero(bw);
        res = {cval, rhs.may_be_poison || other_may_poison(lhs, bo->getOperand(0))};
      } else if (lhs.val && rhs.val) {
        if (auto bv = ir::eval_binary_inst(*bo, *lhs.val, *rhs.val)) {
          res = {bv, lhs.may_be_poison || rhs.may_be_poison};
        } else if (!is_division(opc)) {
          // the operands are known and within the evaluator's widths: only a violated flag or an out-of-range shift is
          // left, both poison (a division may also be immediate UB, which is not treated as poison here)
          res = kPoison;
        }
      }
    }
    memo[v] = res;
    return res;
  };
  EvalRes out = eval(root);
  if (out_may_be_poison) *out_may_be_poison = out.may_be_poison;
  if (out_poison) *out_poison = out.poison;
  return out.val;
}

std::optional<llvm::APInt> try_eval_under_const(llvm::Value* root, llvm::Value* bound_var, const llvm::APInt& bound_val,
                                                bool* out_may_be_poison, bool* out_poison) {
  llvm::DenseMap<llvm::Value*, llvm::APInt> env;
  env.try_emplace(bound_var, bound_val);
  return try_eval_under_env(root, env, out_may_be_poison, out_poison);
}

bool is_provably_not_undef_or_poison(llvm::Value* root, const llvm::Instruction* ctx_inst,
                                     const llvm::DominatorTree& DT) {
  if (!root || !ctx_inst) return false;
  if (llvm::isGuaranteedNotToBeUndefOrPoison(root, /*AC=*/nullptr, ctx_inst, &DT)) return true;

  struct WorkItem {
    llvm::Value* val = nullptr;
    bool crossed_phi = false;
  };
  llvm::SmallVector<WorkItem, 16> work{{root, false}};
  llvm::DenseMap<const llvm::Value*, uint8_t> seen_mask;
  seen_mask[root] = 1u;
  constexpr size_t kMaxNodes = 32;

  while (!work.empty()) {
    const WorkItem item = work.pop_back_val();
    llvm::Value* cur = item.val;
    const llvm::Instruction* query_ctx = nullptr;
    if (!item.crossed_phi) {
      if (cur == root) {
        query_ctx = ctx_inst;
      } else if (const auto* ci = llvm::dyn_cast<llvm::Instruction>(cur); ci && DT.dominates(ci, ctx_inst)) {
        query_ctx = ctx_inst;
      }
    }
    if (llvm::isGuaranteedNotToBeUndefOrPoison(cur, /*AC=*/nullptr, query_ctx, &DT)) continue;

    auto push_dep = [&](llvm::Value* dep, bool next_crossed_phi) -> bool {
      if (!dep) return false;
      const uint8_t bit = next_crossed_phi ? 2u : 1u;
      auto it = seen_mask.find(dep);
      if (it != seen_mask.end()) {
        if ((it->second & bit) != 0u) return true;
        it->second |= bit;
        work.push_back({dep, next_crossed_phi});
        return true;
      }
      if (seen_mask.size() >= kMaxNodes) return false;
      seen_mask[dep] = bit;
      work.push_back({dep, next_crossed_phi});
      return true;
    };

    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      if (!phi->getParent() || !DT.isReachableFromEntry(phi->getParent())) return false;
      bool any_reachable = false;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        llvm::BasicBlock* ib = phi->getIncomingBlock(i);
        if (!ib || !DT.isReachableFromEntry(ib)) continue;
        any_reachable = true;
        if (!push_dep(phi->getIncomingValue(i), /*next_crossed_phi=*/true)) return false;
      }
      if (!any_reachable) return false;
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur)) {
      if (!push_dep(ic->getOperand(0), item.crossed_phi) || !push_dep(ic->getOperand(1), item.crossed_phi)) {
        return false;
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      const unsigned opc = bo->getOpcode();
      if (ir::extract_binop_flags(bo) != ir::kEvalNone) return false;
      if (opc != llvm::Instruction::Add && opc != llvm::Instruction::Sub && opc != llvm::Instruction::Mul &&
          opc != llvm::Instruction::And && opc != llvm::Instruction::Or && opc != llvm::Instruction::Xor) {
        return false;
      }
      if (!push_dep(bo->getOperand(0), item.crossed_phi) || !push_dep(bo->getOperand(1), item.crossed_phi)) {
        return false;
      }
    } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
      const unsigned opc = ci->getOpcode();
      if (ir::extract_cast_flags(ci) != ir::kEvalNone) return false;
      if (opc != llvm::Instruction::ZExt && opc != llvm::Instruction::SExt && opc != llvm::Instruction::Trunc) {
        return false;
      }
      if (!push_dep(ci->getOperand(0), item.crossed_phi)) return false;
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      if (!push_dep(sel->getCondition(), item.crossed_phi) || !push_dep(sel->getTrueValue(), item.crossed_phi) ||
          !push_dep(sel->getFalseValue(), item.crossed_phi)) {
        return false;
      }
    } else {
      return false;
    }
  }
  return true;
}

llvm::Value* strip_bool_nots(llvm::Value* cond, bool& out_flipped) {
  using namespace llvm::PatternMatch;
  out_flipped = false;
  for (unsigned depth = 0; depth < 4 && cond; ++depth) {
    llvm::Value* inner = nullptr;
    if (match(cond, m_Not(m_Value(inner)))) {
      cond = inner;
      out_flipped = !out_flipped;
    } else {
      break;
    }
  }
  return cond;
}

}  // namespace karyo::passes
