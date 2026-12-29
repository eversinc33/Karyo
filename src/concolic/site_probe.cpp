#include "site_mem_bundle.hpp"
#include "site_probe.hpp"
#include "state.hpp"

#include <karyo/alloca_analysis.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::concolic {

namespace {

constexpr size_t kMaxDecompArms = 16;

struct EvalArmVal {
  llvm::APInt val;
  bool is_stack_ptr = false;
};

const llvm::Value* strip_not_i1(const llvm::Value* v, bool& out_inv) {
  out_inv = false;
  while (v) {
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getOpcode() == llvm::Instruction::Xor) {
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->isOne()) {
        out_inv = !out_inv;
        v = op0;
        continue;
      }
      if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->isOne()) {
        out_inv = !out_inv;
        v = op1;
        continue;
      }
    }
    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      const auto pred = ic->getPredicate();
      if (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE) {
        const llvm::Value* op0 = ic->getOperand(0);
        const llvm::Value* op1 = ic->getOperand(1);
        const llvm::Value* inner = nullptr;
        const llvm::ConstantInt* ci = nullptr;
        if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->getBitWidth() == 1) {
          inner = op0;
          ci = c1;
        } else if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->getBitWidth() == 1) {
          inner = op1;
          ci = c0;
        }
        if (inner && ci) {
          const bool is_eq = (pred == llvm::ICmpInst::ICMP_EQ);
          const bool is_true = ci->isOne();
          if (is_eq != is_true) {
            out_inv = !out_inv;
          }
          v = inner;
          continue;
        }
      }
    }
    break;
  }
  return v;
}

bool cond_cone_has_undef_or_poison(const llvm::Value* root) {
  if (!root) return true;
  constexpr size_t kMaxNodes = 512;
  llvm::SmallVector<const llvm::Value*, 32> wl;
  llvm::DenseSet<const llvm::Value*> visited;
  wl.push_back(root);
  visited.insert(root);

  while (!wl.empty()) {
    const llvm::Value* v = wl.pop_back_val();
    if (!v || llvm::isa<llvm::UndefValue>(v)) return true;
    if (llvm::isa<llvm::FreezeInst>(v)) continue;

    auto push_op = [&](const llvm::Value* op) -> bool {
      if (!op || llvm::isa<llvm::UndefValue>(op)) return false;
      if (visited.insert(op).second) {
        if (visited.size() > kMaxNodes) return false;
        wl.push_back(op);
      }
      return true;
    };

    if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      for (const llvm::Value* op : ce->operands()) {
        if (!push_op(op)) return true;
      }
      continue;
    }
    if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      if (!ii->mayReadOrWriteMemory()) {
        for (const llvm::Value* arg : ii->args()) {
          if (!push_op(arg)) return true;
        }
      }
      continue;
    }
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (llvm::isa<llvm::BinaryOperator>(inst) || llvm::isa<llvm::UnaryOperator>(inst) ||
          llvm::isa<llvm::CastInst>(inst) || llvm::isa<llvm::ICmpInst>(inst) || llvm::isa<llvm::SelectInst>(inst) ||
          llvm::isa<llvm::ExtractValueInst>(inst) || llvm::isa<llvm::InsertValueInst>(inst) ||
          llvm::isa<llvm::GetElementPtrInst>(inst)) {
        for (const llvm::Value* op : inst->operands()) {
          if (!push_op(op)) return true;
        }
      } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
        for (const llvm::Value* iv : phi->incoming_values()) {
          if (!push_op(iv)) return true;
        }
      }
    }
  }
  return false;
}

struct BoolAtom {
  enum class Kind : uint8_t { I1, Bit0, SignBit };
  Kind kind = Kind::I1;
  const llvm::Value* base = nullptr;
  bool inv = false;
};

bool is_bit0_mask_or_sign_lshr(const llvm::Value* v) {
  const auto* bo = llvm::dyn_cast_or_null<llvm::BinaryOperator>(v);
  if (!bo || !bo->getType()->isIntegerTy()) return false;
  const unsigned bw = bo->getType()->getIntegerBitWidth();
  if (bo->getOpcode() == llvm::Instruction::And) {
    if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->isOne()) return true;
    if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && c0->isOne()) return true;
    return false;
  }
  if (bo->getOpcode() == llvm::Instruction::LShr && bw >= 2 &&
      !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(bo))) {
    if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
        c1 && c1->getValue() == llvm::APInt(c1->getBitWidth(), bw - 1)) {
      return true;
    }
  }
  return false;
}

const llvm::Value* strip_bit0_source(const llvm::Value* v, bool& inv) {
  for (int steps = 0; steps < 16 && v; ++steps) {
    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::FreezeInst>(v)) break;
    if (const auto* op = llvm::dyn_cast<llvm::Operator>(v); op && llvm::canCreateUndefOrPoison(op)) break;
    if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
      v = tr->getOperand(0);
      continue;
    }
    if (llvm::isa<llvm::ZExtInst>(v) || llvm::isa<llvm::SExtInst>(v)) {
      v = llvm::cast<llvm::CastInst>(v)->getOperand(0);
      continue;
    }
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      const auto opc = bo->getOpcode();
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0);
      const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1);
      if (opc == llvm::Instruction::And) {
        if (c1 && c1->getValue()[0]) {
          v = op0;
          continue;
        }
        if (c0 && c0->getValue()[0]) {
          v = op1;
          continue;
        }
      } else if (opc == llvm::Instruction::Or) {
        if (c1 && !c1->getValue()[0]) {
          v = op0;
          continue;
        }
        if (c0 && !c0->getValue()[0]) {
          v = op1;
          continue;
        }
      } else if (opc == llvm::Instruction::Xor) {
        if (c1) {
          if (c1->getValue()[0]) inv = !inv;
          v = op0;
          continue;
        }
        if (c0) {
          if (c0->getValue()[0]) inv = !inv;
          v = op1;
          continue;
        }
      }
    }
    break;
  }
  return v;
}

std::optional<BoolAtom> canonicalize_bool_atom(const llvm::Value* v, int depth = 0) {
  if (!v || depth > 8 || llvm::isa<llvm::UndefValue>(v)) return std::nullopt;

  if (v->getType()->isIntegerTy(1)) {
    bool inv = false;
    const llvm::Value* base = strip_not_i1(v, inv);
    if (!base || llvm::isa<llvm::UndefValue>(base)) return std::nullopt;

    if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(base);
        tr && !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(tr))) {
      const llvm::Value* src = strip_bit0_source(tr->getOperand(0), inv);
      if (!src || llvm::isa<llvm::UndefValue>(src)) return std::nullopt;
      if (src->getType()->isIntegerTy(1)) {
        auto inner = canonicalize_bool_atom(src, depth + 1);
        if (!inner) return std::nullopt;
        if (inv) inner->inv = !inner->inv;
        return inner;
      }
      return BoolAtom{BoolAtom::Kind::Bit0, src, inv};
    }

    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(base)) {
      const llvm::Value* op0 = ic->getOperand(0);
      const llvm::Value* op1 = ic->getOperand(1);
      if (llvm::isa<llvm::UndefValue>(op0) || llvm::isa<llvm::UndefValue>(op1)) return std::nullopt;
      auto pred = ic->getPredicate();
      const llvm::Value* lhs = op0;
      const auto* rhs_ci = llvm::dyn_cast<llvm::ConstantInt>(op1);
      if (!rhs_ci) {
        if (const auto* lhs_ci = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
          lhs = op1;
          rhs_ci = lhs_ci;
          pred = llvm::CmpInst::getSwappedPredicate(pred);
        }
      }
      if (rhs_ci) {
        if (rhs_ci->isZero()) {
          if (pred == llvm::ICmpInst::ICMP_SLT) return BoolAtom{BoolAtom::Kind::SignBit, lhs, inv};
          if (pred == llvm::ICmpInst::ICMP_SGE) return BoolAtom{BoolAtom::Kind::SignBit, lhs, !inv};
          if (pred == llvm::ICmpInst::ICMP_NE || pred == llvm::ICmpInst::ICMP_EQ) {
            const bool flip = (pred == llvm::ICmpInst::ICMP_EQ);
            if (is_bit0_mask_or_sign_lshr(lhs)) {
              if (auto inner = canonicalize_bool_atom(lhs, depth + 1)) {
                if (inv != flip) inner->inv = !inner->inv;
                return inner;
              }
            }
            if (const auto* ext = llvm::dyn_cast<llvm::CastInst>(lhs);
                ext && (llvm::isa<llvm::ZExtInst>(ext) || llvm::isa<llvm::SExtInst>(ext)) &&
                !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(ext)) &&
                ext->getOperand(0)->getType()->isIntegerTy(1)) {
              if (auto inner = canonicalize_bool_atom(ext->getOperand(0), depth + 1)) {
                if (inv != flip) inner->inv = !inner->inv;
                return inner;
              }
            }
          }
        } else if (rhs_ci->isOne() && (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE)) {
          const bool flip = (pred == llvm::ICmpInst::ICMP_NE);
          if (is_bit0_mask_or_sign_lshr(lhs)) {
            if (auto inner = canonicalize_bool_atom(lhs, depth + 1)) {
              if (inv != flip) inner->inv = !inner->inv;
              return inner;
            }
          }
          if (const auto* ze = llvm::dyn_cast<llvm::ZExtInst>(lhs);
              ze && !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(ze)) &&
              ze->getOperand(0)->getType()->isIntegerTy(1)) {
            if (auto inner = canonicalize_bool_atom(ze->getOperand(0), depth + 1)) {
              if (inv != flip) inner->inv = !inner->inv;
              return inner;
            }
          }
        }
      }
    }
    return BoolAtom{BoolAtom::Kind::I1, base, inv};
  }

  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getType()->isIntegerTy()) {
    const unsigned bw = bo->getType()->getIntegerBitWidth();
    if (bo->getOpcode() == llvm::Instruction::And) {
      const llvm::Value* other = nullptr;
      if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->isOne()) {
        other = bo->getOperand(0);
      } else if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && c0->isOne()) {
        other = bo->getOperand(1);
      }
      if (other) {
        bool inv = false;
        const llvm::Value* src = strip_bit0_source(other, inv);
        if (!src || llvm::isa<llvm::UndefValue>(src)) return std::nullopt;
        if (src->getType()->isIntegerTy(1)) {
          auto inner = canonicalize_bool_atom(src, depth + 1);
          if (!inner) return std::nullopt;
          if (inv) inner->inv = !inner->inv;
          return inner;
        }
        return BoolAtom{BoolAtom::Kind::Bit0, src, inv};
      }
    } else if (bo->getOpcode() == llvm::Instruction::LShr && bw >= 2 &&
               !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(bo))) {
      if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          c1 && c1->getValue() == llvm::APInt(c1->getBitWidth(), bw - 1)) {
        const llvm::Value* src = bo->getOperand(0);
        if (!src || llvm::isa<llvm::UndefValue>(src)) return std::nullopt;
        return BoolAtom{BoolAtom::Kind::SignBit, src, false};
      }
    }
  }
  return std::nullopt;
}

std::optional<bool> match_cond_polarity(const llvm::Value* query, const llvm::Value* assumed, bool assumed_taken) {
  auto qa = canonicalize_bool_atom(query);
  auto aa = canonicalize_bool_atom(assumed);
  if (!qa || !aa) return std::nullopt;
  if (qa->kind == aa->kind && qa->base == aa->base) {
    return (qa->inv == aa->inv) ? assumed_taken : !assumed_taken;
  }
  if (qa->kind == BoolAtom::Kind::I1 && aa->kind == BoolAtom::Kind::I1) {
    if (const auto* qi = llvm::dyn_cast<llvm::ICmpInst>(qa->base)) {
      if (const auto* ai = llvm::dyn_cast<llvm::ICmpInst>(aa->base)) {
        if (llvm::isa<llvm::UndefValue>(qi->getOperand(0)) || llvm::isa<llvm::UndefValue>(qi->getOperand(1))) {
          return std::nullopt;
        }
        const auto qp = qi->getPredicate();
        const auto ap = ai->getPredicate();
        if (qi->getOperand(0) == ai->getOperand(0) && qi->getOperand(1) == ai->getOperand(1)) {
          if (qp == ap) return (qa->inv == aa->inv) ? assumed_taken : !assumed_taken;
          if (qp == llvm::CmpInst::getInversePredicate(ap))
            return (qa->inv != aa->inv) ? assumed_taken : !assumed_taken;
        } else if (qi->getOperand(0) == ai->getOperand(1) && qi->getOperand(1) == ai->getOperand(0)) {
          const auto sap = llvm::CmpInst::getSwappedPredicate(ap);
          if (qp == sap) return (qa->inv == aa->inv) ? assumed_taken : !assumed_taken;
          if (qp == llvm::CmpInst::getInversePredicate(sap)) {
            return (qa->inv != aa->inv) ? assumed_taken : !assumed_taken;
          }
        }
      }
    }
  }
  return std::nullopt;
}

struct TargetArm {
  llvm::APInt val;
  std::vector<std::pair<const llvm::Value*, bool>> conds;
  const llvm::BasicBlock* phi_bb = nullptr;
  const llvm::BasicBlock* phi_pred = nullptr;
};

std::optional<bool> eval_cond_under_arm(const llvm::Value* cond, const TargetArm& arm) {
  std::optional<bool> res;
  for (const auto& [acond, ataken] : arm.conds) {
    if (auto m = match_cond_polarity(cond, acond, ataken)) {
      if (res.has_value() && *res != *m) return std::nullopt;
      res = *m;
    }
  }
  return res;
}

const llvm::Value* lookup_phi_incoming_for_arm(const llvm::PHINode* phi, const TargetArm& arm) {
  if (!phi || !arm.phi_bb || phi->getParent() != arm.phi_bb || !arm.phi_pred) return nullptr;
  const llvm::Value* chosen = nullptr;
  for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
    if (phi->getIncomingBlock(i) == arm.phi_pred) {
      const llvm::Value* iv = phi->getIncomingValue(i);
      if (chosen && chosen != iv) return nullptr;
      chosen = iv;
    }
  }
  return chosen;
}

struct ArmEvalCtx {
  const llvm::AllocaInst* cstack = nullptr;
  VA stack_base = 0;
  unsigned ptr_bits = 64;
  const llvm::DataLayout& dl;
  const TargetArm* arm = nullptr;
  llvm::DenseMap<const llvm::Value*, std::optional<EvalArmVal>> memo[2];
  llvm::SmallPtrSet<const llvm::Value*, 32> visiting[2];
  unsigned steps = 0;
  bool budget_hit = false;

  ArmEvalCtx(const llvm::AllocaInst* cs, VA sb, unsigned pb, const llvm::DataLayout& d, const TargetArm* a)
      : cstack(cs), stack_base(sb), ptr_bits(pb), dl(d), arm(a) {}
};

std::optional<EvalArmVal> eval_expr_under_arm(const llvm::Value* v, ArmEvalCtx& ctx, int depth, bool under_freeze);

std::optional<bool> eval_select_cond_under_arm(const llvm::Value* cond, ArmEvalCtx& ctx, int depth, bool under_freeze) {
  if (!cond || !cond->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(cond)) return std::nullopt;
  if (const auto* cci = llvm::dyn_cast<llvm::ConstantInt>(cond)) return cci->isOne();
  if (under_freeze && !llvm::isGuaranteedNotToBeUndefOrPoison(cond)) return std::nullopt;
  if (ctx.arm) {
    if (auto taken = eval_cond_under_arm(cond, *ctx.arm)) return taken;
  }
  if (auto cv = eval_expr_under_arm(cond, ctx, depth + 1, under_freeze)) {
    if (!cv->is_stack_ptr && cv->val.getBitWidth() == 1) return cv->val.isOne();
  }
  return std::nullopt;
}

std::optional<VA> resolve_probed_ptr_val(const llvm::Value* ptr, ArmEvalCtx& ctx, int depth, bool under_freeze) {
  if (!ptr || !ctx.cstack || depth > 8) return std::nullopt;
  const uint64_t ptr_mask = (ctx.ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ctx.ptr_bits) - 1u);
  llvm::APInt ap_off = ir::gep_offset_apint(ctx.dl, ptr);
  const llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(ctx.dl, ap_off, true);
  if (base == ctx.cstack) {
    return (ctx.stack_base + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask;
  }
  if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(base)) {
    auto taken = eval_select_cond_under_arm(sel->getCondition(), ctx, depth + 1, under_freeze);
    if (!taken) return std::nullopt;
    if (auto br =
            resolve_probed_ptr_val(*taken ? sel->getTrueValue() : sel->getFalseValue(), ctx, depth + 1, under_freeze)) {
      return (*br + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask;
    }
    return std::nullopt;
  }
  if (ctx.arm) {
    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(base)) {
      if (const llvm::Value* iv = lookup_phi_incoming_for_arm(phi, *ctx.arm)) {
        if (auto br = resolve_probed_ptr_val(iv, ctx, depth + 1, under_freeze)) {
          return (*br + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask;
        }
      }
    }
  }
  return std::nullopt;
}

std::optional<EvalArmVal> eval_expr_under_arm(const llvm::Value* v, ArmEvalCtx& ctx, int depth, bool under_freeze) {
  if (!v || llvm::isa<llvm::UndefValue>(v)) return std::nullopt;
  if (depth > 32) {
    ctx.budget_hit = true;
    return std::nullopt;
  }

  const size_t mode = under_freeze ? 1u : 0u;
  if (auto mit = ctx.memo[mode].find(v); mit != ctx.memo[mode].end()) {
    return mit->second;
  }
  if (!ctx.visiting[mode].insert(v).second) {
    return std::nullopt;
  }
  if (ctx.steps >= 256) {
    ctx.budget_hit = true;
    ctx.visiting[mode].erase(v);
    return std::nullopt;
  }
  ++ctx.steps;

  auto finish = [&](std::optional<EvalArmVal> res) -> std::optional<EvalArmVal> {
    ctx.visiting[mode].erase(v);
    if (!ctx.budget_hit) {
      ctx.memo[mode][v] = res;
    }
    return res;
  };

  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    const unsigned bw = ci->getBitWidth();
    if (bw < 1 || bw > ir::kMaxFiniteEvalBits) return finish(std::nullopt);
    return finish(EvalArmVal{ci->getValue(), false});
  }

  if (const auto* pto = llvm::dyn_cast<llvm::PtrToIntOperator>(v)) {
    if (!ir::is_full_width_ptrtoint(v, ctx.dl)) return finish(std::nullopt);
    if (auto va = resolve_probed_ptr_val(pto->getPointerOperand(), ctx, 0, under_freeze)) {
      return finish(EvalArmVal{llvm::APInt(ctx.ptr_bits, *va), true});
    }
    return finish(std::nullopt);
  }

  if (ctx.arm && v->getType()->isIntegerTy() && (v->getType()->isIntegerTy(1) || is_bit0_mask_or_sign_lshr(v))) {
    const unsigned bw = v->getType()->getIntegerBitWidth();
    if (bw >= 1 && bw <= ir::kMaxFiniteEvalBits && (!under_freeze || llvm::isGuaranteedNotToBeUndefOrPoison(v))) {
      if (auto taken = eval_cond_under_arm(v, *ctx.arm)) {
        return finish(EvalArmVal{llvm::APInt(bw, *taken ? 1u : 0u), false});
      }
    }
  }

  if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    auto taken = eval_select_cond_under_arm(sel->getCondition(), ctx, depth + 1, under_freeze);
    if (!taken) return finish(std::nullopt);
    return finish(
        eval_expr_under_arm(*taken ? sel->getTrueValue() : sel->getFalseValue(), ctx, depth + 1, under_freeze));
  }

  if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
    if (!ctx.arm) return finish(std::nullopt);
    const llvm::Value* iv = lookup_phi_incoming_for_arm(phi, *ctx.arm);
    if (!iv) return finish(std::nullopt);
    return finish(eval_expr_under_arm(iv, ctx, depth + 1, under_freeze));
  }

  if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
    const bool child_under_freeze = under_freeze || !llvm::isGuaranteedNotToBeUndefOrPoison(fr->getOperand(0));
    return finish(eval_expr_under_arm(fr->getOperand(0), ctx, depth + 1, child_under_freeze));
  }

  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (!bo->getType()->isIntegerTy()) return finish(std::nullopt);
    const unsigned bw = bo->getType()->getIntegerBitWidth();
    if (bw < 1 || bw > ir::kMaxFiniteEvalBits) return finish(std::nullopt);
    auto lhs = eval_expr_under_arm(bo->getOperand(0), ctx, depth + 1, under_freeze);
    if (!lhs) return finish(std::nullopt);
    auto rhs = eval_expr_under_arm(bo->getOperand(1), ctx, depth + 1, under_freeze);
    if (!rhs) return finish(std::nullopt);
    if (lhs->val.getBitWidth() != bw || rhs->val.getBitWidth() != bw) return finish(std::nullopt);
    if (lhs->is_stack_ptr || rhs->is_stack_ptr) {
      if (bw != ctx.ptr_bits || (lhs->is_stack_ptr && rhs->is_stack_ptr)) return finish(std::nullopt);
      const auto opc = bo->getOpcode();
      const bool is_disjoint_or = opc == llvm::Instruction::Or && llvm::isa<llvm::PossiblyDisjointInst>(bo) &&
                                  llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint();
      const bool allowed = (opc == llvm::Instruction::Add) || is_disjoint_or ||
                           (opc == llvm::Instruction::Sub && lhs->is_stack_ptr && !rhs->is_stack_ptr);
      if (!allowed) return finish(std::nullopt);
      auto res = ir::eval_binary_inst(*bo, lhs->val, rhs->val);
      if (!res) return finish(std::nullopt);
      return finish(EvalArmVal{*res, true});
    }
    auto res = ir::eval_binary_inst(*bo, lhs->val, rhs->val);
    if (!res) return finish(std::nullopt);
    return finish(EvalArmVal{*res, false});
  }

  if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
    if (!ci->getDestTy()->isIntegerTy()) return finish(std::nullopt);
    const unsigned dst_bw = ci->getDestTy()->getIntegerBitWidth();
    if (dst_bw < 1 || dst_bw > ir::kMaxFiniteEvalBits) return finish(std::nullopt);
    auto src = eval_expr_under_arm(ci->getOperand(0), ctx, depth + 1, under_freeze);
    if (!src || src->is_stack_ptr) return finish(std::nullopt);
    auto res = ir::eval_cast_inst(*ci, src->val, dst_bw);
    if (!res) return finish(std::nullopt);
    return finish(EvalArmVal{*res, false});
  }

  if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
    if (!ic->getType()->isIntegerTy(1)) return finish(std::nullopt);
    auto lhs = eval_expr_under_arm(ic->getOperand(0), ctx, depth + 1, under_freeze);
    if (!lhs || lhs->is_stack_ptr) return finish(std::nullopt);
    auto rhs = eval_expr_under_arm(ic->getOperand(1), ctx, depth + 1, under_freeze);
    if (!rhs || rhs->is_stack_ptr) return finish(std::nullopt);
    if (lhs->val.getBitWidth() != rhs->val.getBitWidth()) return finish(std::nullopt);
    const bool b = ir::eval_icmp_op(ic->getPredicate(), lhs->val, rhs->val);
    return finish(EvalArmVal{llvm::APInt(1, b ? 1 : 0), false});
  }

  if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
    const unsigned data_args = ir::scalar_intrinsic_value_arity(ii);
    if (data_args == 0) return finish(std::nullopt);
    const unsigned dst_bw = ii->getType()->getIntegerBitWidth();
    if (dst_bw < 1 || dst_bw > ir::kMaxFiniteEvalBits) return finish(std::nullopt);
    auto a0 = eval_expr_under_arm(ii->getArgOperand(0), ctx, depth + 1, under_freeze);
    if (!a0 || a0->is_stack_ptr) return finish(std::nullopt);
    std::optional<EvalArmVal> a1, a2;
    if (data_args >= 2) {
      a1 = eval_expr_under_arm(ii->getArgOperand(1), ctx, depth + 1, under_freeze);
      if (!a1 || a1->is_stack_ptr) return finish(std::nullopt);
    }
    if (data_args >= 3) {
      a2 = eval_expr_under_arm(ii->getArgOperand(2), ctx, depth + 1, under_freeze);
      if (!a2 || a2->is_stack_ptr) return finish(std::nullopt);
    }
    auto res = ir::eval_scalar_intrinsic(*ii, a0->val, a1 ? &a1->val : nullptr, a2 ? &a2->val : nullptr);
    if (!res || res->getBitWidth() != dst_bw) return finish(std::nullopt);
    return finish(EvalArmVal{*res, false});
  }

  return finish(std::nullopt);
}

}  // namespace

static bool decompose_target_expr(const llvm::Value* target_expr, const llvm::DataLayout& dl, unsigned ptr_bits,
                                  std::vector<TargetArm>& out_arms, const llvm::DominatorTree* caller_dt = nullptr) {
  out_arms.clear();
  if (!target_expr || !target_expr->getType()->isIntegerTy()) return false;

  std::unique_ptr<llvm::DominatorTree> owned_dt;
  const llvm::DominatorTree* dt = caller_dt;
  auto get_dt = [&](const llvm::BasicBlock* bb) -> const llvm::DominatorTree* {
    if (dt) return dt;
    if (!bb) return nullptr;
    const llvm::Function* fn = bb->getParent();
    if (!fn || fn->isDeclaration() || fn->empty()) return nullptr;
    owned_dt = std::make_unique<llvm::DominatorTree>(*const_cast<llvm::Function*>(fn));
    dt = owned_dt.get();
    return dt;
  };

  std::vector<const llvm::Value*> conds;
  const llvm::BasicBlock* phi_bb = nullptr;
  std::vector<const llvm::BasicBlock*> phi_preds;
  llvm::DenseSet<const llvm::Value*> succeeded;
  std::vector<const llvm::Value*> succeeded_log;
  llvm::DenseSet<const llvm::Value*> in_stack;
  unsigned visit_steps = 0;
  unsigned step_limit = 256;
  unsigned spec_rollback_steps = 0;

  auto matches_existing_cond = [&](const llvm::Value* atom_v) -> bool {
    if (!atom_v || llvm::isa<llvm::UndefValue>(atom_v)) return false;
    for (const llvm::Value* existing : conds) {
      if (match_cond_polarity(atom_v, existing, true).has_value()) {
        return true;
      }
    }
    return false;
  };

  auto try_add_cond = [&](const llvm::Value* atom_v) -> bool {
    if (!atom_v || llvm::isa<llvm::UndefValue>(atom_v) || cond_cone_has_undef_or_poison(atom_v)) return false;
    if (!canonicalize_bool_atom(atom_v).has_value()) return false;
    if (matches_existing_cond(atom_v)) return true;
    if (conds.size() >= 4) return false;
    conds.push_back(atom_v);
    return true;
  };

  auto collect_arm_splits = [&](auto& self, const llvm::Value* v, int depth) -> bool {
    if (!v || depth > 24 || llvm::isa<llvm::UndefValue>(v)) return false;
    if (succeeded.contains(v)) return true;
    if (in_stack.contains(v) || visit_steps >= step_limit) return false;
    ++visit_steps;
    in_stack.insert(v);

    auto commit = [&](bool ok) -> bool {
      in_stack.erase(v);
      if (ok && succeeded.insert(v).second) {
        succeeded_log.push_back(v);
      }
      return ok;
    };

    const bool is_bool_candidate = v->getType()->isIntegerTy(1) || is_bit0_mask_or_sign_lshr(v);
    if (is_bool_candidate && matches_existing_cond(v)) {
      return commit(true);
    }

    auto try_descend_or_atom = [&](auto&& descend) -> bool {
      if (!is_bool_candidate) return descend();
      if (spec_rollback_steps >= 128) {
        return try_add_cond(v);
      }
      const size_t saved_conds = conds.size();
      const llvm::BasicBlock* saved_phi_bb = phi_bb;
      const size_t saved_phi_preds = phi_preds.size();
      const size_t saved_succ_log = succeeded_log.size();
      const unsigned saved_steps = visit_steps;
      const unsigned saved_limit = step_limit;
      const unsigned spec_cap = std::min<unsigned>(48u, 128u - spec_rollback_steps);
      step_limit = std::min<unsigned>(saved_limit, saved_steps + spec_cap);
      const bool ok = descend();
      step_limit = saved_limit;
      if (ok) return true;
      spec_rollback_steps += (visit_steps - saved_steps);
      visit_steps = saved_steps;
      conds.resize(saved_conds);
      phi_bb = saved_phi_bb;
      phi_preds.resize(saved_phi_preds);
      while (succeeded_log.size() > saved_succ_log) {
        succeeded.erase(succeeded_log.back());
        succeeded_log.pop_back();
      }
      return try_add_cond(v);
    };

    if (llvm::isa<llvm::ConstantInt>(v)) return commit(true);

    if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      const llvm::Value* cond = sel->getCondition();
      if (!cond || !cond->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(cond)) return commit(false);
      if (const auto* cci = llvm::dyn_cast<llvm::ConstantInt>(cond)) {
        return commit(self(self, cci->isOne() ? sel->getTrueValue() : sel->getFalseValue(), depth + 1));
      }
      return commit(try_descend_or_atom([&]() {
        return self(self, cond, depth + 1) && self(self, sel->getTrueValue(), depth + 1) &&
               self(self, sel->getFalseValue(), depth + 1);
      }));
    }

    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      const unsigned n_inc = phi->getNumIncomingValues();
      if (n_inc == 0) return commit(false);
      const llvm::BasicBlock* bb = phi->getParent();
      if (phi_bb && bb != phi_bb) {
        return commit(is_bool_candidate && try_add_cond(v));
      }
      if (!phi_bb) {
        const llvm::DominatorTree* cur_dt = get_dt(bb);
        if (!cur_dt || !karyo::is_lockstep_safe_block(bb, *cur_dt)) {
          return commit(is_bool_candidate && try_add_cond(v));
        }
      }
      return commit(try_descend_or_atom([&]() -> bool {
        std::vector<const llvm::BasicBlock*> pred_order;
        std::unordered_map<const llvm::BasicBlock*, const llvm::Value*> pred_vals;
        for (unsigned i = 0; i < n_inc; ++i) {
          const llvm::BasicBlock* pred = phi->getIncomingBlock(i);
          const llvm::Value* iv = phi->getIncomingValue(i);
          if (!pred || !iv) return false;
          auto [it, ins] = pred_vals.emplace(pred, iv);
          if (ins) {
            pred_order.push_back(pred);
          } else if (it->second != iv) {
            return false;
          }
        }
        if (pred_order.size() > kMaxDecompArms) return false;
        if (!phi_bb) {
          phi_bb = phi->getParent();
          phi_preds = pred_order;
        } else {
          if (pred_order.size() != phi_preds.size()) return false;
          for (const llvm::BasicBlock* p : phi_preds) {
            if (!pred_vals.contains(p)) return false;
          }
        }
        for (const llvm::BasicBlock* p : pred_order) {
          if (!self(self, pred_vals.at(p), depth + 1)) return false;
        }
        return true;
      }));
    }

    if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      if (fr->getType()->isIntegerTy(1) && !llvm::isGuaranteedNotToBeUndefOrPoison(fr->getOperand(0))) {
        return commit(try_add_cond(fr));
      }
      return commit(try_descend_or_atom([&]() { return self(self, fr->getOperand(0), depth + 1); }));
    }

    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      return commit(try_descend_or_atom(
          [&]() { return self(self, bo->getOperand(0), depth + 1) && self(self, bo->getOperand(1), depth + 1); }));
    }

    if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      return commit(try_descend_or_atom([&]() { return self(self, ci->getOperand(0), depth + 1); }));
    }

    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      return commit(try_descend_or_atom(
          [&]() { return self(self, ic->getOperand(0), depth + 1) && self(self, ic->getOperand(1), depth + 1); }));
    }

    if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      const unsigned data_args = ir::scalar_intrinsic_value_arity(ii);
      if (data_args == 0) {
        return commit(is_bool_candidate && try_add_cond(v));
      }
      return commit(try_descend_or_atom([&]() {
        for (unsigned i = 0; i < data_args; ++i) {
          if (!self(self, ii->getArgOperand(i), depth + 1)) return false;
        }
        return true;
      }));
    }

    return commit(is_bool_candidate && try_add_cond(v));
  };

  if (!collect_arm_splits(collect_arm_splits, target_expr, 0)) return false;

  const size_t n_conds = conds.size();
  const size_t phi_arm_count = phi_bb ? phi_preds.size() : 1u;
  if (phi_arm_count == 0 || n_conds > 4) return false;
  if (phi_arm_count * (size_t{1} << n_conds) > kMaxDecompArms) return false;

  for (size_t pi = 0; pi < phi_arm_count; ++pi) {
    for (size_t mask = 0; mask < (size_t{1} << n_conds); ++mask) {
      TargetArm arm;
      if (phi_bb) {
        arm.phi_bb = phi_bb;
        arm.phi_pred = phi_preds[pi];
      }
      arm.conds.reserve(n_conds);
      for (size_t ci = 0; ci < n_conds; ++ci) {
        arm.conds.emplace_back(conds[ci], ((mask >> ci) & 1u) != 0);
      }
      ArmEvalCtx ctx{nullptr, 0, ptr_bits, dl, &arm};
      auto res = eval_expr_under_arm(target_expr, ctx, /*depth=*/0, /*under_freeze=*/false);
      if (!res || res->is_stack_ptr || res->val.getBitWidth() > 64) {
        out_arms.clear();
        return false;
      }
      arm.val = res->val;
      out_arms.push_back(std::move(arm));
    }
  }
  return !out_arms.empty();
}

bool collect_exec_finite_targets(llvm::Value* target_expr, const llvm::DataLayout& dl, unsigned ptr_bits,
                                 const OverlayMap& overlay, const std::vector<std::pair<VA, VA>>& exec_ranges,
                                 VA sentinel_va, const std::unordered_map<VA, IATImportBinding>& synth_imports,
                                 std::vector<VA>& out_vas, const llvm::DominatorTree* caller_dt) {
  std::vector<VA> raw;
  FiniteDomainOptions fd_opts;
  fd_opts.strict_01 = true;
  fd_opts.max_leaves = 14;
  fd_opts.max_targets = 64;
  fd_opts.reject_undef_poison_freeze = true;
  fd_opts.dt = caller_dt;
  FiniteTargets ft = collect_finite_targets(target_expr, fd_opts);
  if (ft.is_proven()) {
    raw.reserve(ft.values.size());
    for (const llvm::APInt& ap : ft.values) {
      if (ap.getActiveBits() > 64) return false;
      raw.push_back(static_cast<VA>(ap.getZExtValue()));
    }
  } else {
    std::vector<TargetArm> arms;
    if (!decompose_target_expr(target_expr, dl, ptr_bits, arms, caller_dt) || arms.empty()) return false;
    const uint64_t ptr_mask = (ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ptr_bits) - 1u);
    raw.reserve(arms.size());
    for (const TargetArm& arm : arms) {
      if (arm.val.getBitWidth() > 64) return false;
      raw.push_back(static_cast<VA>(arm.val.getZExtValue()) & ptr_mask);
    }
  }
  for (VA va : raw) {
    const bool valid = (va == sentinel_va) || synth_imports.contains(va) ||
                       (in_va_ranges(va, exec_ranges) && overlay.is_mapped(va, 1));
    if (!valid) {
      out_vas.clear();
      return false;
    }
    out_vas.push_back(va);
  }
  return !out_vas.empty();
}

void probe_site_state_from_func(const EvalWalkEnv& env, EvalWalk& walk, const llvm::Function& cfn,
                                const std::unordered_set<uint64_t>& probe_sids,
                                const std::unordered_map<std::string, uint64_t>& bname_to_sid,
                                const std::unordered_set<uint64_t>* gpr_probe_sids,
                                const std::unordered_map<uint64_t, std::vector<VA>>* planned_targets_by_sid,
                                const FrozenSiteSnapshotMap* frozen_snapshots, SiteProbeStats* stats) {
  if (probe_sids.empty() || cfn.empty()) return;

  const llvm::DataLayout& cdl = cfn.getParent()->getDataLayout();
  const llvm::AllocaInst* cstack = nullptr;
  const int sidx = env.stack_alloca_idx();
  const bool has_stack_arena = (sidx >= 0 && static_cast<size_t>(sidx) < env.arenas().size());
  const std::string stk_name = has_stack_arena ? (env.arenas()[static_cast<size_t>(sidx)].name.empty()
                                                      ? ("karyo_arena_" + std::to_string(sidx))
                                                      : sanitize_ident(env.arenas()[static_cast<size_t>(sidx)].name))
                                               : std::string();
  VA cstack_base = has_stack_arena ? env.arenas()[static_cast<size_t>(sidx)].base_va : env.opts().stack_base;
  uint64_t cstack_size = has_stack_arena ? env.arenas()[static_cast<size_t>(sidx)].size : 0;

  auto find_entry_alloca = [&](llvm::StringRef name) -> const llvm::AllocaInst* {
    if (name.empty()) return nullptr;
    for (const llvm::Instruction& I : cfn.getEntryBlock()) {
      if (const auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == name) {
        return ai;
      }
    }
    return nullptr;
  };

  if (auto lfm = ir::get_local_frame_meta(cfn, cfn.getParent());
      lfm && lfm->stack_base == env.opts().stack_base && lfm->stack_top == env.opts().stack_top) {
    const uint64_t expected_sz = lfm->frame_hi - lfm->frame_lo;
    auto try_match = [&](llvm::StringRef cand) -> const llvm::AllocaInst* {
      const llvm::AllocaInst* ai = find_entry_alloca(cand);
      if (!ai || !ai->isStaticAlloca()) return nullptr;
      llvm::TypeSize tsz = cdl.getTypeAllocSize(ai->getAllocatedType());
      if (!tsz.isScalable() && tsz.getFixedValue() == expected_sz) return ai;
      return nullptr;
    };
    const llvm::AllocaInst* frame_ai = nullptr;
    if (!lfm->alloca_name.empty()) {
      frame_ai = try_match(lfm->alloca_name);
    } else {
      frame_ai = try_match("karyo_cstack_frame");
      if (!frame_ai && !stk_name.empty()) frame_ai = try_match(stk_name);
    }
    if (frame_ai) {
      cstack = frame_ai;
      cstack_base = lfm->frame_lo;
      cstack_size = expected_sz;
    }
  }
  if (!cstack && !stk_name.empty()) {
    cstack = find_entry_alloca(stk_name);
    if (cstack && cstack_size == 0) {
      llvm::TypeSize tsz = cdl.getTypeAllocSize(cstack->getAllocatedType());
      if (!tsz.isScalable()) cstack_size = tsz.getFixedValue();
    }
  }
  const uint32_t sp_off = env.layout().sp_off();
  const uint32_t pb = env.ptr_bytes();
  const unsigned ptr_bits = env.ptr_bits();

  struct ProbedVal {
    bool valid = true;
    std::optional<std::pair<VA, bool>> val;
    uint32_t seen_count = 0;
  };
  struct ProbedMem {
    bool initialized = false;
    uint32_t seen_count = 0;
    std::map<int64_t, uint8_t> bytes;
  };
  std::unordered_map<uint64_t, uint32_t> site_instance_count;
  std::unordered_map<uint64_t, ProbedVal> probed_rsp;
  std::map<std::pair<uint64_t, uint32_t>, ProbedVal> probed_regs;
  std::unordered_map<uint64_t, bool> site_decomp_ok;
  std::map<std::pair<uint64_t, VA>, uint32_t> target_arm_count;
  std::map<std::tuple<uint64_t, VA, uint32_t>, ProbedVal> probed_case_regs;
  std::unordered_map<uint64_t, ProbedMem> probed_mem;
  const uint64_t ptr_mask = (ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ptr_bits) - 1u);

  auto resolve_call_sid = [&](const llvm::CallInst* call) -> uint64_t {
    uint64_t sid = get_jump_indirect_site_id(call);
    if (sid == 0) {
      const std::string bn = get_site_md_bname(call);
      if (auto it = bname_to_sid.find(bn); it != bname_to_sid.end()) {
        sid = it->second;
      }
    }
    return sid;
  };

  auto eval_bundle_reg = [&](const llvm::Value* v, const TargetArm* arm) -> std::optional<std::pair<VA, bool>> {
    if (!v) return std::nullopt;
    ArmEvalCtx aeval{cstack, cstack_base, ptr_bits, cdl, arm};
    auto res = eval_expr_under_arm(v, aeval, /*depth=*/0, /*under_freeze=*/false);
    if (!res) return std::nullopt;
    const unsigned bw = res->val.getBitWidth();
    if (bw == 0 || bw > 64) return std::nullopt;
    const VA va = static_cast<VA>(res->val.getZExtValue()) & ptr_mask;
    if (res->is_stack_ptr && (bw != ptr_bits || !env.is_local_stack_va(va))) {
      return std::nullopt;
    }
    return std::make_pair(va, res->is_stack_ptr);
  };

  auto record_probed = [](ProbedVal& entry, const std::optional<std::pair<VA, bool>>& res) {
    if (!entry.valid) return;
    if (!res) {
      entry.valid = false;
      entry.val.reset();
    } else if (!entry.val.has_value()) {
      entry.val = *res;
      ++entry.seen_count;
    } else if (*entry.val != *res) {
      entry.valid = false;
      entry.val.reset();
    } else {
      ++entry.seen_count;
    }
  };

  // Strictly fail-closed check: returns `true` ONLY when `root` is provably an irreducible symbolic
  // leaf (`Argument`, `Undef`/`Poison`, `@karyo.intrinsic.entry_reg`/`clobber_reg`, opaque external
  // call) or a single-leaf bijection (`add`/`sub`/`xor` with a `ConstantInt`). Anything else
  // (`xor %x, %x`, `LoadInst`, `PHINode`, `SelectInst`, LLVM intrinsics, etc.) returns `false` so
  // `resume()` soundly falls back to `last_raw_lift_`.
  auto is_provably_irreducible_sym = [](const llvm::Value* root) -> bool {
    const llvm::Value* cur = root;
    for (unsigned depth = 0; depth < 8 && cur != nullptr; ++depth) {
      if (llvm::isa<llvm::Argument>(cur) || llvm::isa<llvm::UndefValue>(cur)) return true;
      if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(cur)) {
        if (const llvm::Function* cf = ci->getCalledFunction()) {
          const intrinsics::Kind k = intrinsics::classify(cf->getName());
          if (k == intrinsics::Kind::EntryReg || k == intrinsics::Kind::ClobberReg) return true;
          if (!cf->isIntrinsic() && cf->isDeclaration() && !cf->getName().starts_with(intrinsics::kKaryoPrefix)) {
            return true;
          }
        }
        return false;
      }
      if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
        const auto opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor) {
          const bool c0 = llvm::isa<llvm::ConstantInt>(bo->getOperand(0));
          const bool c1 = llvm::isa<llvm::ConstantInt>(bo->getOperand(1));
          if (c0 != c1) {
            cur = c0 ? bo->getOperand(1) : bo->getOperand(0);
            continue;
          }
        }
        return false;
      }
      return false;
    }
    return false;
  };

  std::unordered_map<uint64_t, uint32_t> rsp_bundle_instance_count;
  std::unordered_map<uint64_t, uint32_t> regs_bundle_instance_count;
  std::unordered_map<uint64_t, uint32_t> mem_bundle_instance_count;
  ProbedMemBundleMap probed_bundle_mem;
  const bool probe_mem_bundles = has_mem_key_exprs(env.opts()) || (gpr_probe_sids && !gpr_probe_sids->empty());
  std::optional<llvm::DominatorTree> cfn_dt;
  for (const llvm::BasicBlock& cbb : cfn) {
    for (const llvm::Instruction& I : cbb) {
      const auto* call = llvm::dyn_cast<llvm::CallInst>(&I);
      if (!call) continue;

      const uint64_t sid = resolve_call_sid(call);
      if (sid == 0 || !probe_sids.contains(sid)) continue;
      ++site_instance_count[sid];

      const auto rsp_bundle = call->getOperandBundle(intrinsics::kBundleSiteRsp);
      if (rsp_bundle) {
        ++rsp_bundle_instance_count[sid];
        ProbedVal& entry = probed_rsp[sid];
        if (entry.valid) {
          if (rsp_bundle->Inputs.size() != 1) {
            entry.valid = false;
            entry.val.reset();
          } else {
            record_probed(entry, eval_bundle_reg(rsp_bundle->Inputs[0].get(), nullptr));
          }
        }
      }

      if (probe_mem_bundles && probe_site_mem_bundle_call(call, sid, cdl, probed_bundle_mem)) {
        ++mem_bundle_instance_count[sid];
      }

      const auto regs_bundle = call->getOperandBundle(intrinsics::kBundleSiteRegs);
      if (gpr_probe_sids && gpr_probe_sids->contains(sid)) {
        if (regs_bundle && (regs_bundle->Inputs.size() % 2) == 0) {
          ++regs_bundle_instance_count[sid];
          std::unordered_set<uint32_t> seen_coffs_in_call;
          for (size_t idx = 0; idx + 1 < regs_bundle->Inputs.size(); idx += 2) {
            const auto* off_ci = llvm::dyn_cast<llvm::ConstantInt>(regs_bundle->Inputs[idx].get());
            if (!off_ci || off_ci->getBitWidth() > 32) continue;
            const uint32_t coff = static_cast<uint32_t>(off_ci->getZExtValue());
            ProbedVal& entry = probed_regs[{sid, coff}];
            if (!seen_coffs_in_call.insert(coff).second) {
              entry.valid = false;
              entry.val.reset();
              continue;
            }
            const auto res = eval_bundle_reg(regs_bundle->Inputs[idx + 1].get(), nullptr);
            if (!res && stats && !is_provably_irreducible_sym(regs_bundle->Inputs[idx + 1].get())) {
              stats->unrecovered_gpr_may_fold_in_raw.insert(sid);
            }
            record_probed(entry, res);
          }
        }

        auto [dit, _] = site_decomp_ok.try_emplace(sid, true);
        if (dit->second) {
          const llvm::Value* target_expr = nullptr;
          if (call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect &&
              call->arg_size() >= 1) {
            target_expr = call->getArgOperand(0);
          } else if (!call->getCalledFunction()) {
            const WalkNode* sn = walk.find_site_node(sid);
            if (sn && sn->term.open_site && sn->term.open_site->xfer_kind == WalkIndirectXferKind::TailCall) {
              target_expr = ir::unwrap_inttoptr_operand(call->getCalledOperand());
            }
          }
          std::vector<TargetArm> arms;
          if (target_expr && !cfn_dt.has_value()) {
            cfn_dt.emplace(const_cast<llvm::Function&>(cfn));
          }
          if (!target_expr || !decompose_target_expr(target_expr, cdl, ptr_bits, arms, &*cfn_dt) || arms.empty()) {
            dit->second = false;
          } else {
            for (const TargetArm& arm : arms) {
              const VA target_va = arm.val.getZExtValue() & ptr_mask;
              ++target_arm_count[{sid, target_va}];
              if (rsp_bundle) {
                ProbedVal& r_entry = probed_case_regs[{sid, target_va, sp_off}];
                if (rsp_bundle->Inputs.size() != 1) {
                  r_entry.valid = false;
                  r_entry.val.reset();
                } else {
                  record_probed(r_entry, eval_bundle_reg(rsp_bundle->Inputs[0].get(), &arm));
                }
              }
              if (regs_bundle && (regs_bundle->Inputs.size() % 2) == 0) {
                std::unordered_set<uint32_t> seen_coffs_in_arm;
                for (size_t idx = 0; idx + 1 < regs_bundle->Inputs.size(); idx += 2) {
                  const auto* off_ci = llvm::dyn_cast<llvm::ConstantInt>(regs_bundle->Inputs[idx].get());
                  if (!off_ci || off_ci->getBitWidth() > 32) continue;
                  const uint32_t coff = static_cast<uint32_t>(off_ci->getZExtValue());
                  ProbedVal& c_entry = probed_case_regs[{sid, target_va, coff}];
                  if (!seen_coffs_in_arm.insert(coff).second) {
                    c_entry.valid = false;
                    c_entry.val.reset();
                    continue;
                  }
                  record_probed(c_entry, eval_bundle_reg(regs_bundle->Inputs[idx + 1].get(), &arm));
                }
              }
            }
          }
        }
      }
    }
  }

  if (stats) {
    for (const auto& [sid, total_insts] : site_instance_count) {
      if (total_insts == 0) continue;
      if (auto it = rsp_bundle_instance_count.find(sid);
          it != rsp_bundle_instance_count.end() && it->second == total_insts) {
        stats->sites_with_all_rsp_bundles.insert(sid);
      }
      if (auto it = regs_bundle_instance_count.find(sid);
          it != regs_bundle_instance_count.end() && it->second == total_insts) {
        stats->sites_with_all_regs_bundles.insert(sid);
      }
      if (auto it = mem_bundle_instance_count.find(sid);
          it != mem_bundle_instance_count.end() && it->second == total_insts) {
        stats->sites_with_all_mem_bundles.insert(sid);
      }
    }
    for (const auto& [key, pv] : probed_regs) {
      const uint64_t sid = key.first;
      auto sit = site_instance_count.find(sid);
      if (sit != site_instance_count.end() && pv.valid && pv.seen_count < sit->second) {
        stats->unrecovered_gpr_may_fold_in_raw.insert(sid);
      }
    }
  }

  const bool probe_cstack_mem =
      (cstack != nullptr) && ((gpr_probe_sids != nullptr && !gpr_probe_sids->empty()) || has_mem_key_exprs(env.opts()));
  if (probe_cstack_mem && !site_instance_count.empty()) {
    ir::TrackedAllocasContext tctx;
    tctx.collect(const_cast<llvm::Function&>(cfn), cdl);
    auto* cstack_mut = const_cast<llvm::AllocaInst*>(cstack);
    const bool cstack_tracked = tctx.tracked.contains(cstack_mut);
    bool cstack_escaped = !cstack_tracked;
    if (cstack_tracked) {
      llvm::SmallVector<const llvm::Value*, 32> ptr_wl{cstack};
      llvm::DenseSet<const llvm::Value*> ptr_seen{cstack};
      while (!ptr_wl.empty() && !cstack_escaped) {
        const llvm::Value* p = ptr_wl.pop_back_val();
        for (const llvm::User* u : p->users()) {
          if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(u)) {
            if (gep->getPointerOperand() != p || ptr_seen.size() >= 2048) {
              cstack_escaped = true;
              break;
            }
            if (ptr_seen.insert(u).second) ptr_wl.push_back(u);
          } else if (llvm::isa<llvm::BitCastOperator>(u) || llvm::isa<llvm::AddrSpaceCastOperator>(u)) {
            if (ptr_seen.size() >= 2048) {
              cstack_escaped = true;
              break;
            }
            if (ptr_seen.insert(u).second) ptr_wl.push_back(u);
          } else if (llvm::isa<llvm::LoadInst>(u) || llvm::isa<llvm::LifetimeIntrinsic>(u) ||
                     llvm::isa<llvm::DbgInfoIntrinsic>(u) || llvm::isa<llvm::CmpInst>(u)) {
            continue;
          } else if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(u)) {
            if (si->getPointerOperand() != p || si->getValueOperand() == p) {
              cstack_escaped = true;
              break;
            }
          } else if (const auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
            if (msi->getRawDest() != p) {
              cstack_escaped = true;
              break;
            }
          } else if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(u)) {
            llvm::SmallVector<const llvm::Value*, 32> int_wl{pti};
            llvm::DenseSet<const llvm::Value*> int_seen{pti};
            while (!int_wl.empty() && !cstack_escaped) {
              const llvm::Value* iv = int_wl.pop_back_val();
              for (const llvm::Use& use : iv->uses()) {
                const llvm::User* iu = use.getUser();
                if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(iu)) {
                  const llvm::Function* cal = cb->getCalledFunction();
                  if (cal && cal->getName() == intrinsics::kJumpIndirect && cb->isBundleOperand(&use)) {
                    const llvm::StringRef tag = cb->getOperandBundleForOperand(use.getOperandNo()).getTagName();
                    if (tag == intrinsics::kBundleSiteRet || tag == intrinsics::kBundleSiteRsp ||
                        tag == intrinsics::kBundleSiteRegs || tag == intrinsics::kBundleSiteMem) {
                      continue;
                    }
                  }
                  cstack_escaped = true;
                  break;
                }
                if (llvm::isa<llvm::ICmpInst>(iu)) {
                  continue;
                }
                if (llvm::isa<llvm::IntToPtrInst>(iu)) {
                  cstack_escaped = true;
                  break;
                }
                if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(iu)) {
                  if (ce->getOpcode() == llvm::Instruction::IntToPtr || int_seen.size() >= 256) {
                    cstack_escaped = true;
                    break;
                  }
                  if (int_seen.insert(iu).second) int_wl.push_back(iu);
                } else if (llvm::isa<llvm::BinaryOperator>(iu) || llvm::isa<llvm::CastInst>(iu) ||
                           llvm::isa<llvm::SelectInst>(iu) || llvm::isa<llvm::PHINode>(iu) ||
                           llvm::isa<llvm::FreezeInst>(iu)) {
                  if (int_seen.size() >= 256) {
                    cstack_escaped = true;
                    break;
                  }
                  if (int_seen.insert(iu).second) int_wl.push_back(iu);
                } else {
                  cstack_escaped = true;
                  break;
                }
              }
            }
          } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(u)) {
            const llvm::Function* cal = cb->getCalledFunction();
            if (!cal ||
                (cal->getName() != intrinsics::kSymKeepArena && cal->getName() != intrinsics::kSymKeepCloneArena &&
                 cal->getName() != intrinsics::kClobberRange)) {
              cstack_escaped = true;
              break;
            }
          } else {
            cstack_escaped = true;
            break;
          }
        }
      }
    }

    using ByteMap = std::map<int64_t, uint8_t>;
    auto erase_bmap_range = [](ByteMap& bm, int64_t lo, uint64_t len) {
      if (len == 0) return;
      if (lo < 0) {
        bm.clear();
        return;
      }
      auto it = bm.lower_bound(lo);
      if (static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - lo) < len) {
        bm.erase(it, bm.end());
        return;
      }
      const int64_t hi = lo + static_cast<int64_t>(len);
      bm.erase(it, bm.lower_bound(hi));
    };
    auto resolve_cstack_const_off = [&](const llvm::Value* ptr, int64_t& out_off) -> bool {
      llvm::AllocaInst* ai = nullptr;
      return ptr && tctx.resolve_ptr(const_cast<llvm::Value*>(ptr), cdl, ai, out_off) && ai == cstack;
    };
    auto ptr_may_alias_cstack = [&](const llvm::Value* ptr, std::optional<uint64_t> access_bytes) -> bool {
      if (!ptr || !ptr->getType()->isPointerTy()) return false;
      if (ptr->getType()->getPointerAddressSpace() == kTargetAS) {
        const llvm::Value* uo = llvm::getUnderlyingObject(ptr, 32);
        if ((llvm::isa<llvm::AllocaInst>(uo) && uo != cstack) || llvm::isa<llvm::GlobalValue>(uo)) return false;
        if (access_bytes && *access_bytes > 0 && cstack_size > 0 &&
            cstack_base <= std::numeric_limits<VA>::max() - cstack_size) {
          if (auto opt_va = ir::extract_const_target_va(ptr, cdl, env.arch())) {
            const VA sva = *opt_va;
            const uint64_t w = *access_bytes;
            if (sva <= std::numeric_limits<VA>::max() - w &&
                (sva + w <= cstack_base || sva >= cstack_base + cstack_size)) {
              return false;
            }
          }
        }
        return true;
      }
      if (!ir::ptr_may_alias_escaped_alloca(ptr, cstack, cdl, /*address_bits_exposed=*/true,
                                            /*mem_escaped=*/true)) {
        return false;
      }
      if (!cstack_escaped) {
        return tctx.find_underlying(const_cast<llvm::Value*>(ptr)) == cstack;
      }
      return true;
    };

    llvm::ReversePostOrderTraversal<const llvm::Function*> rpot(&cfn);
    llvm::DenseMap<const llvm::BasicBlock*, ByteMap> exit_bytes;
    llvm::DenseSet<const llvm::BasicBlock*> visited;

    for (const llvm::BasicBlock* cbb_ptr : rpot) {
      const llvm::BasicBlock& cbb = *cbb_ptr;
      const bool is_entry_bb = (&cbb == &cfn.getEntryBlock());
      ByteMap bmap;

      if (!is_entry_bb) {
        llvm::SmallVector<const llvm::BasicBlock*, 8> preds;
        for (const llvm::BasicBlock* p : llvm::predecessors(&cbb)) {
          preds.push_back(p);
        }
        std::sort(preds.begin(), preds.end());
        preds.erase(std::unique(preds.begin(), preds.end()), preds.end());

        if (preds.size() == 1 && visited.contains(preds[0])) {
          bmap = exit_bytes[preds[0]];
        } else if (preds.size() > 1 && preds.size() <= 16) {
          bool all_visited = true;
          for (const llvm::BasicBlock* p : preds) {
            if (!visited.contains(p)) {
              all_visited = false;
              break;
            }
          }
          if (all_visited) {
            const ByteMap& first = exit_bytes[preds[0]];
            for (const auto& [off, byte_val] : first) {
              bool all_match = true;
              for (size_t pi = 1; pi < preds.size(); ++pi) {
                const ByteMap& pm = exit_bytes[preds[pi]];
                auto it = pm.find(off);
                if (it == pm.end() || it->second != byte_val) {
                  all_match = false;
                  break;
                }
              }
              if (all_match) {
                bmap.emplace(off, byte_val);
              }
            }
          }
        }
      }

      auto is_padding_free_zero_ty = [](const llvm::Type* ty, auto& self, unsigned depth) -> bool {
        if (!ty || depth > 8) return false;
        if (const auto* it = llvm::dyn_cast<llvm::IntegerType>(ty)) {
          return it->getBitWidth() > 0 && (it->getBitWidth() % 8) == 0;
        }
        if (const auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
          const auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType());
          return et && et->getBitWidth() > 0 && (et->getBitWidth() % 8) == 0;
        }
        if (const auto* at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
          return self(at->getElementType(), self, depth + 1);
        }
        return false;
      };

      for (const llvm::Instruction& I : cbb) {
        if (const auto* call = llvm::dyn_cast<llvm::CallInst>(&I)) {
          const uint64_t sid = resolve_call_sid(call);
          if (sid != 0 && probe_sids.contains(sid)) {
            ProbedMem& pm = probed_mem[sid];
            if (!pm.initialized) {
              pm.bytes = bmap;
              pm.initialized = true;
              pm.seen_count = 1;
            } else {
              for (auto it = pm.bytes.begin(); it != pm.bytes.end();) {
                auto bit = bmap.find(it->first);
                if (bit == bmap.end() || bit->second != it->second) {
                  it = pm.bytes.erase(it);
                } else {
                  ++it;
                }
              }
              ++pm.seen_count;
            }
          }
        }

        if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          const llvm::Value* ptr = si->getPointerOperand();
          const llvm::Value* val = si->getValueOperand();
          const llvm::TypeSize tsz = cdl.getTypeStoreSize(val->getType());
          const std::optional<uint64_t> acc_w = (!tsz.isScalable() && tsz.getFixedValue() > 0)
                                                    ? std::optional<uint64_t>(tsz.getFixedValue())
                                                    : std::nullopt;
          int64_t off = 0;
          if (resolve_cstack_const_off(ptr, off)) {
            if (acc_w && off >= 0) {
              const uint64_t w = *acc_w;
              if (!si->isVolatile() && !si->isAtomic() && cdl.isLittleEndian() && w <= 16) {
                const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(val);
                const bool is_zero_store = (ci && ci->isZero()) || llvm::isa<llvm::ConstantAggregateZero>(val);
                if (is_entry_bb && is_zero_store) {
                  // Entry-block zero stores may originate from InstCombine lowering a synthetic
                  // entry zero-memset; erase rather than fabricating concrete zeros for unwritten slots.
                  erase_bmap_range(bmap, off, w);
                } else if (ci && ci->getBitWidth() == w * 8) {
                  const llvm::APInt& apv = ci->getValue();
                  for (uint64_t k = 0; k < w; ++k) {
                    if (off <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(k)) {
                      bmap[off + static_cast<int64_t>(k)] =
                          static_cast<uint8_t>(apv.extractBitsAsZExtValue(8, static_cast<unsigned>(k * 8)));
                    }
                  }
                } else if (llvm::isa<llvm::ConstantAggregateZero>(val) &&
                           is_padding_free_zero_ty(val->getType(), is_padding_free_zero_ty, 0)) {
                  for (uint64_t k = 0; k < w; ++k) {
                    if (off <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(k)) {
                      bmap[off + static_cast<int64_t>(k)] = 0;
                    }
                  }
                } else {
                  erase_bmap_range(bmap, off, w);
                }
              } else if (!si->isVolatile() && !si->isAtomic()) {
                erase_bmap_range(bmap, off, w);
              } else {
                bmap.clear();
              }
            } else {
              bmap.clear();
            }
          } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(ptr->stripPointerCasts())) {
            int64_t off_t = 0, off_f = 0;
            if (!si->isVolatile() && !si->isAtomic() && acc_w && resolve_cstack_const_off(sel->getTrueValue(), off_t) &&
                resolve_cstack_const_off(sel->getFalseValue(), off_f)) {
              erase_bmap_range(bmap, off_t, *acc_w);
              erase_bmap_range(bmap, off_f, *acc_w);
            } else if (ptr_may_alias_cstack(sel->getTrueValue(), acc_w) ||
                       ptr_may_alias_cstack(sel->getFalseValue(), acc_w)) {
              bmap.clear();
            }
          } else if (ptr_may_alias_cstack(ptr, acc_w)) {
            bmap.clear();
          }
        } else if (const auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&I)) {
          const llvm::Value* dest = msi->getRawDest();
          const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
          const bool has_const_len = (len_ci && len_ci->getBitWidth() <= 64);
          const uint64_t len = has_const_len ? len_ci->getZExtValue() : 0;
          const std::optional<uint64_t> acc_w = has_const_len ? std::optional<uint64_t>(len) : std::nullopt;
          int64_t off = 0;
          if (resolve_cstack_const_off(dest, off)) {
            if (is_entry_bb) {
              if (has_const_len) {
                erase_bmap_range(bmap, off, len);
              } else {
                bmap.clear();
              }
            } else if (!msi->isVolatile() && has_const_len && len <= 256 && off >= 0) {
              if (const auto* val_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue());
                  val_ci && val_ci->getBitWidth() == 8) {
                const uint8_t fill = static_cast<uint8_t>(val_ci->getZExtValue());
                for (uint64_t k = 0; k < len; ++k) {
                  if (off <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(k)) {
                    bmap[off + static_cast<int64_t>(k)] = fill;
                  }
                }
              } else {
                erase_bmap_range(bmap, off, len);
              }
            } else if (!msi->isVolatile() && has_const_len) {
              erase_bmap_range(bmap, off, len);
            } else {
              bmap.clear();
            }
          } else if (ptr_may_alias_cstack(dest, acc_w)) {
            bmap.clear();
          }
        } else if (const auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(&I)) {
          const llvm::Value* dest = mti->getRawDest();
          const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(mti->getLength());
          const bool has_const_len = (len_ci && len_ci->getBitWidth() <= 64);
          const std::optional<uint64_t> acc_w =
              has_const_len ? std::optional<uint64_t>(len_ci->getZExtValue()) : std::nullopt;
          int64_t off = 0;
          if (resolve_cstack_const_off(dest, off)) {
            if (has_const_len && !mti->isVolatile()) {
              erase_bmap_range(bmap, off, len_ci->getZExtValue());
            } else {
              bmap.clear();
            }
          } else if (ptr_may_alias_cstack(dest, acc_w)) {
            bmap.clear();
          }
        } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          const llvm::Value* ptr = rmw->getPointerOperand();
          const llvm::TypeSize tsz = cdl.getTypeStoreSize(rmw->getValOperand()->getType());
          const std::optional<uint64_t> acc_w = (!tsz.isScalable() && tsz.getFixedValue() > 0)
                                                    ? std::optional<uint64_t>(tsz.getFixedValue())
                                                    : std::nullopt;
          if (ptr_may_alias_cstack(ptr, acc_w)) {
            bmap.clear();
          }
        } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
          const llvm::Value* ptr = cx->getPointerOperand();
          const llvm::TypeSize tsz = cdl.getTypeStoreSize(cx->getNewValOperand()->getType());
          const std::optional<uint64_t> acc_w = (!tsz.isScalable() && tsz.getFixedValue() > 0)
                                                    ? std::optional<uint64_t>(tsz.getFixedValue())
                                                    : std::nullopt;
          if (ptr_may_alias_cstack(ptr, acc_w)) {
            bmap.clear();
          }
        } else if (llvm::isa<llvm::FenceInst>(&I)) {
          if (cstack_escaped) bmap.clear();
        } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
          if (llvm::isa<llvm::DbgInfoIntrinsic>(cb)) {
            continue;
          }
          if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
              ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                     ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end)) {
            if (ii->arg_size() >= 2) {
              const llvm::Value* ptr = ii->getArgOperand(1);
              const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(0));
              int64_t off = 0;
              if (resolve_cstack_const_off(ptr, off)) {
                if (len_ci && len_ci->getBitWidth() <= 64 && !len_ci->isNegative()) {
                  erase_bmap_range(bmap, off, len_ci->getZExtValue());
                } else {
                  bmap.clear();
                }
              } else if (llvm::getUnderlyingObject(ptr, 32) == cstack) {
                bmap.clear();
              }
            } else {
              bmap.clear();
            }
            continue;
          }
          const llvm::Function* cal = cb->getCalledFunction();
          if (cal && cal->getName() == intrinsics::kClobberRange) {
            if (cb->arg_size() >= 2) {
              const llvm::Value* ptr = cb->getArgOperand(0);
              const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(cb->getArgOperand(1));
              const bool has_const_len = (len_ci && len_ci->getBitWidth() <= 64 && !len_ci->isNegative());
              const std::optional<uint64_t> acc_w =
                  has_const_len ? std::optional<uint64_t>(len_ci->getZExtValue()) : std::nullopt;
              int64_t off = 0;
              if (resolve_cstack_const_off(ptr, off)) {
                if (has_const_len && len_ci->getZExtValue() <= 4096) {
                  erase_bmap_range(bmap, off, len_ci->getZExtValue());
                } else {
                  bmap.clear();
                }
              } else if (ptr_may_alias_cstack(ptr, acc_w)) {
                bmap.clear();
              }
            } else {
              bmap.clear();
            }
            continue;
          }
          if (cal &&
              (cal->getName() == intrinsics::kJumpIndirect || cal->getName() == intrinsics::kEntryReg ||
               cal->getName() == intrinsics::kSymKeepArena || cal->getName() == intrinsics::kSymKeepCloneArena)) {
            continue;
          }
          if (cb->doesNotAccessMemory() || cb->onlyReadsMemory() || cb->onlyAccessesInaccessibleMemory()) {
            continue;
          }
          if (cstack_escaped) {
            bmap.clear();
          } else {
            for (const llvm::Value* arg : cb->args()) {
              if (arg->getType()->isPointerTy() && ptr_may_alias_cstack(arg, std::nullopt)) {
                bmap.clear();
                break;
              }
            }
          }
        }
      }

      exit_bytes[cbb_ptr] = std::move(bmap);
      visited.insert(cbb_ptr);
    }
  }

  std::map<uint64_t, std::pair<VA, bool>> valid_site_rsp;
  for (const auto& [sid, entry] : probed_rsp) {
    if (!entry.valid || !entry.val.has_value() || entry.seen_count != site_instance_count[sid]) continue;
    if (entry.val->second && !env.is_local_stack_va(entry.val->first)) continue;
    const WalkNode* sn = walk.find_site_node(sid);
    if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(sp_off, pb).has_value()) {
      valid_site_rsp.emplace(sid, *entry.val);
    }
  }

  std::map<uint64_t, std::vector<std::pair<uint32_t, std::pair<VA, bool>>>> valid_site_regs;
  for (const auto& [key, entry] : probed_regs) {
    const auto [sid, coff] = key;
    if (!entry.valid || !entry.val.has_value() || entry.seen_count != site_instance_count[sid]) continue;
    if (entry.val->second && !env.is_local_stack_va(entry.val->first)) continue;
    const WalkNode* sn = walk.find_site_node(sid);
    if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
      valid_site_regs[sid].emplace_back(coff, *entry.val);
    }
  }

  std::map<std::pair<uint64_t, VA>, std::vector<std::pair<uint32_t, std::pair<VA, bool>>>> valid_case_regs;
  for (const auto& [key, entry] : probed_case_regs) {
    const auto [sid, target_va, coff] = key;
    auto dit = site_decomp_ok.find(sid);
    if (dit == site_decomp_ok.end() || !dit->second) continue;
    auto tit = target_arm_count.find({sid, target_va});
    if (tit == target_arm_count.end() || tit->second == 0) continue;
    if (!entry.valid || !entry.val.has_value() || entry.seen_count != tit->second) continue;
    if (entry.val->second && !env.is_local_stack_va(entry.val->first)) continue;
    const WalkNode* sn = walk.find_site_node(sid);
    if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
      valid_case_regs[{sid, target_va}].emplace_back(coff, *entry.val);
    }
  }

  std::map<uint64_t, std::map<VA, uint8_t>> valid_site_mem;
  if (probe_cstack_mem && env.opts().fresh_stack && env.opts().stack_base < env.opts().stack_top) {
    const VA local_lo = env.opts().stack_base;
    const VA local_hi = env.opts().stack_top;
    for (const auto& [sid, pm] : probed_mem) {
      if (!pm.initialized || pm.seen_count == 0 || pm.seen_count != site_instance_count[sid]) continue;
      const WalkNode* sn = walk.find_site_node(sid);
      if (!sn || !sn->term.open_site) continue;
      const EvalState& snap = sn->term.open_site->state_snapshot;
      std::map<VA, uint8_t> recovered;
      for (const auto& [off, byte_val] : pm.bytes) {
        if (off < 0) continue;
        const uint64_t uoff = static_cast<uint64_t>(off);
        if (cstack_size > 0 && uoff >= cstack_size) continue;
        if (cstack_base > std::numeric_limits<VA>::max() - uoff) continue;
        const VA va = cstack_base + uoff;
        if (!env.is_local_stack_va(va)) continue;
        if (va < local_lo || va >= local_hi) continue;
        if (snap.read_known_mem(va, 1).has_value()) continue;
        recovered.emplace(va, byte_val);
      }
      if (!recovered.empty()) {
        valid_site_mem.emplace(sid, std::move(recovered));
      }
    }
  }
  finalize_probed_mem_bundle(walk, probed_bundle_mem, site_instance_count, valid_site_mem);

  std::unordered_map<uint64_t, std::unordered_set<uint32_t>> ancestors_cache;
  auto get_ancestors = [&](uint64_t sid, uint32_t nid) -> const std::unordered_set<uint32_t>& {
    auto [it, ins] = ancestors_cache.try_emplace(sid);
    if (ins) {
      it->second = walk.collect_ancestors(nid);
    }
    return it->second;
  };

  std::optional<uint32_t> vpc_reg_coff;
  if (const auto& vpc_expr = env.opts().node_key.vpc_expr;
      vpc_expr && vpc_expr->kind == StateExprKind::Reg && (vpc_expr->byte_width == 0 || vpc_expr->byte_width >= pb)) {
    if (auto loc = env.layout().find_reg(vpc_expr->reg_name); loc && loc->second == pb) {
      vpc_reg_coff = loc->first;
    }
  }
  std::unordered_map<uint32_t, std::vector<uint32_t>> key_expr_reg_indices;
  for (uint32_t kidx = 0; kidx < env.opts().node_key.key_exprs.size(); ++kidx) {
    const auto& ke = env.opts().node_key.key_exprs[kidx];
    if (ke && ke->kind == StateExprKind::Reg && (ke->byte_width == 0 || ke->byte_width >= pb)) {
      if (auto loc = env.layout().find_reg(ke->reg_name); loc && loc->second == pb) {
        key_expr_reg_indices[loc->first].push_back(kidx);
      }
    }
  }

  // Evaluate ancestor compatibility strictly against untouched pre-probe `state_snapshot`
  // (using `frozen_snapshots` across sequential probe passes) so tentatively-probed constants
  // from earlier passes or the current pass can never conflict with `anc.key.base` and vacate
  // `compat` (which would bypass the cycle-closing invariant guard).
  auto collect_compat_ancs = [&](uint64_t sid, const WalkOpenIndirect& site,
                                 const std::unordered_set<uint32_t>& ancestors, VA target_va) -> std::vector<uint32_t> {
    std::vector<uint32_t> compat;
    const auto& nk = env.opts().node_key;
    const EvalState* snap_state = &site.state_snapshot;
    const WalkPathMeta* snap_meta = &site.meta_snapshot;
    if (frozen_snapshots) {
      if (auto fit = frozen_snapshots->find(sid); fit != frozen_snapshots->end()) {
        snap_state = &fit->second.state;
        snap_meta = &fit->second.meta;
      }
    }
    EvalStateView base_view(*snap_state, *snap_meta, env.overlay(), env.layout(), env.opts(), env.arenas(), 0);
    const VA target_vpc = nk.vpc_expr ? base_view.eval(*nk.vpc_expr).value_or(0) : 0;
    std::vector<std::optional<uint64_t>> base_key_vals;
    if (!nk.key_exprs.empty()) {
      base_key_vals.reserve(nk.key_exprs.size());
      for (const auto& ke : nk.key_exprs) {
        base_key_vals.push_back(ke ? base_view.eval(*ke) : std::nullopt);
      }
    }
    const auto& nodes = walk.nodes();
    for (uint32_t anc_id : ancestors) {
      if (anc_id >= nodes.size() || nodes[anc_id].dead) continue;
      const WalkNode& anc = nodes[anc_id];
      if (anc.addr != target_va) continue;
      if (anc.key.base.vpc != 0 && target_vpc != 0 && anc.key.base.vpc != target_vpc) {
        continue;
      }
      bool conflict = false;
      for (const auto& [rcoff, rval] : anc.key.base.reg_range_vals) {
        if (auto kv = snap_state->read_known_reg(rcoff, pb); kv && *kv != rval) {
          conflict = true;
          break;
        }
      }
      if (!conflict && !base_key_vals.empty()) {
        for (const auto& [kidx, kval] : anc.key.base.key_expr_vals) {
          if (kidx < base_key_vals.size() && base_key_vals[kidx].has_value() && *base_key_vals[kidx] != kval) {
            conflict = true;
            break;
          }
        }
      }
      if (!conflict) {
        compat.push_back(anc_id);
      }
    }
    return compat;
  };

  auto matches_compat_anc_invariant_reg = [&](const std::vector<uint32_t>& compat_ancs, uint32_t coff, VA val) -> bool {
    if (compat_ancs.empty()) return false;
    const auto& nodes = walk.nodes();
    for (uint32_t anc_id : compat_ancs) {
      const WalkNode& anc = nodes[anc_id];
      bool matched =
          vpc_reg_coff.has_value() && coff == *vpc_reg_coff && anc.key.base.vpc != 0 && anc.key.base.vpc == val;
      if (!matched) {
        if (auto anc_val = anc.entry_state.read_known_reg(coff, pb); anc_val && *anc_val == val) {
          matched = true;
        }
      }
      if (!matched) {
        for (const auto& [rcoff, rval] : anc.key.base.reg_range_vals) {
          if (rcoff == coff && rval == val) {
            matched = true;
            break;
          }
        }
      }
      if (!matched) return false;
    }
    return true;
  };

  auto is_distinct_node_key_reg = [&](const std::vector<uint32_t>& compat_ancs, uint32_t coff, VA val) -> bool {
    const VA masked_val = val & ptr_mask;
    const auto& nk = env.opts().node_key;
    const auto& nodes = walk.nodes();
    if (vpc_reg_coff.has_value() && coff == *vpc_reg_coff && masked_val != 0 &&
        std::all_of(compat_ancs.begin(), compat_ancs.end(),
                    [&](uint32_t anc_id) { return nodes[anc_id].key.base.vpc != masked_val; })) {
      return true;
    }
    if (auto kit = key_expr_reg_indices.find(coff); kit != key_expr_reg_indices.end()) {
      const bool all_distinct = std::all_of(compat_ancs.begin(), compat_ancs.end(), [&](uint32_t anc_id) {
        const auto& akv = nodes[anc_id].key.base.key_expr_vals;
        return std::any_of(kit->second.begin(), kit->second.end(), [&](uint32_t kidx) {
          return std::none_of(akv.begin(), akv.end(),
                              [&](const auto& p) { return p.first == kidx && p.second == masked_val; });
        });
      });
      if (all_distinct) return true;
    }
    if (!nk.hash_regs_in_ranges.empty() && coff != sp_off && in_va_ranges(masked_val, nk.hash_regs_in_ranges)) {
      const bool all_distinct = std::all_of(compat_ancs.begin(), compat_ancs.end(), [&](uint32_t anc_id) {
        const auto& rrv = nodes[anc_id].key.base.reg_range_vals;
        return std::none_of(rrv.begin(), rrv.end(),
                            [&](const auto& p) { return p.first == coff && p.second == masked_val; });
      });
      if (all_distinct) return true;
    }
    return false;
  };

  auto allows_compat_anc_reg_recovery = [&](const std::vector<uint32_t>& compat_ancs, uint32_t coff, VA val) -> bool {
    if (matches_compat_anc_invariant_reg(compat_ancs, coff, val)) return true;
    // Allow full-width `ConcolicNodeKey` registers (`vpc_expr`, `key_exprs`, `hash_regs_in_ranges`)
    // only when `masked_val` differs from every compatible ancestor on that key slot, guaranteeing
    // a distinct successor `NodeKey` instead of closing a cycle back to any ancestor.
    return is_distinct_node_key_reg(compat_ancs, coff, val);
  };

  // Returns true iff `anc_id` carries a concrete `ConcolicNodeKey` slot for `coff` that strictly
  // contradicts `masked_val` (failing closed whenever `anc_id` has a widened/absent key slot).
  auto anc_has_conflicting_concrete_key = [&](uint32_t anc_id, uint32_t coff, VA masked_val) -> bool {
    const WalkNode& anc = walk.nodes()[anc_id];
    const auto& nk = env.opts().node_key;
    if (vpc_reg_coff.has_value() && coff == *vpc_reg_coff && masked_val != 0 && anc.key.base.vpc != 0 &&
        anc.key.base.vpc != masked_val) {
      return true;
    }
    if (auto kit = key_expr_reg_indices.find(coff); kit != key_expr_reg_indices.end()) {
      const auto& akv = anc.key.base.key_expr_vals;
      for (uint32_t kidx : kit->second) {
        for (const auto& [ak, av] : akv) {
          if (ak == kidx && av != masked_val) return true;
        }
      }
    }
    if (!nk.hash_regs_in_ranges.empty() && coff != sp_off && in_va_ranges(masked_val, nk.hash_regs_in_ranges)) {
      for (const auto& [rcoff, rval] : anc.key.base.reg_range_vals) {
        if (rcoff == coff && rval != masked_val) return true;
      }
      if (auto known_v = anc.entry_state.read_known_reg(coff, pb); known_v && (*known_v & ptr_mask) != masked_val) {
        return true;
      }
    }
    return false;
  };

  auto filter_compat_by_keys = [&](const std::vector<uint32_t>& compat_ancs,
                                   const std::vector<std::pair<uint32_t, VA>>& rec_keys) -> std::vector<uint32_t> {
    if (compat_ancs.empty() || rec_keys.empty()) return compat_ancs;
    std::vector<uint32_t> rem;
    rem.reserve(compat_ancs.size());
    for (uint32_t anc_id : compat_ancs) {
      const bool separated = std::any_of(rec_keys.begin(), rec_keys.end(), [&](const auto& kv) {
        return anc_has_conflicting_concrete_key(anc_id, kv.first, kv.second);
      });
      if (!separated) rem.push_back(anc_id);
    }
    return rem;
  };

  auto matches_compat_anc_invariant_mem_byte = [&](const std::vector<uint32_t>& compat_ancs, VA va,
                                                   uint8_t byte_val) -> bool {
    if (compat_ancs.empty()) return false;
    const auto& nodes = walk.nodes();
    for (uint32_t anc_id : compat_ancs) {
      const WalkNode& anc = nodes[anc_id];
      auto anc_b = anc.entry_state.read_known_mem(va, 1);
      if (!anc_b || static_cast<uint8_t>(*anc_b & 0xFFu) != byte_val) {
        return false;
      }
    }
    return true;
  };

  std::set<uint64_t> state_recovery_sids;
  for (const auto& [sid, _] : valid_site_rsp)
    state_recovery_sids.insert(sid);
  for (const auto& [sid, _] : valid_site_regs)
    state_recovery_sids.insert(sid);
  for (const auto& [sid, _] : valid_site_mem)
    state_recovery_sids.insert(sid);

  // Precompute compatible cycle ancestors from untouched pre-recovery snapshots before any
  // `recover_site_*` call mutates `site.state_snapshot`.
  std::map<std::pair<uint64_t, VA>, std::vector<uint32_t>> compat_by_site_target;
  auto precompute_compat = [&](uint64_t sid, VA target_va) {
    if (compat_by_site_target.contains({sid, target_va})) return;
    const WalkNode* sn = walk.find_site_node(sid);
    if (!sn || !sn->term.open_site) return;
    const std::unordered_set<uint32_t>& ancestors = get_ancestors(sid, sn->id);
    compat_by_site_target.emplace(std::make_pair(sid, target_va),
                                  collect_compat_ancs(sid, *sn->term.open_site, ancestors, target_va));
  };
  if (planned_targets_by_sid) {
    for (uint64_t sid : state_recovery_sids) {
      if (auto tit = planned_targets_by_sid->find(sid); tit != planned_targets_by_sid->end()) {
        for (VA tva : tit->second) {
          precompute_compat(sid, tva);
        }
      }
    }
  }
  for (const auto& [key, _] : valid_case_regs) {
    precompute_compat(key.first, key.second);
  }

  std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, VA>>> recovered_site_keys;
  for (uint64_t sid : state_recovery_sids) {
    const WalkNode* sn = walk.find_site_node(sid);
    if (!sn || !sn->term.open_site) continue;
    const std::map<VA, uint8_t>* eff_mem = nullptr;
    if (auto mit = valid_site_mem.find(sid); mit != valid_site_mem.end()) {
      eff_mem = &mit->second;
    }
    bool any_target_compat = false;
    std::vector<uint32_t> all_compat_ancs;
    if (planned_targets_by_sid) {
      if (auto tit = planned_targets_by_sid->find(sid); tit != planned_targets_by_sid->end()) {
        for (VA tva : tit->second) {
          if (auto cit = compat_by_site_target.find({sid, tva});
              cit != compat_by_site_target.end() && !cit->second.empty()) {
            any_target_compat = true;
            all_compat_ancs.insert(all_compat_ancs.end(), cit->second.begin(), cit->second.end());
          }
        }
      }
    }
    // Pass 1: recover distinct full-width `NodeKey` registers first and prune any ancestor whose
    // concrete `NodeKey` strictly contradicts a recovered key register (so distinct VM instructions
    // sharing a native handler do not block `RSP`, rolling keys, or memory recovery).
    std::vector<std::pair<uint32_t, VA>> rec_keys;
    if (any_target_compat) {
      if (auto rit = valid_site_regs.find(sid); rit != valid_site_regs.end()) {
        for (const auto& [coff, pr] : rit->second) {
          if (!is_distinct_node_key_reg(all_compat_ancs, coff, pr.first)) continue;
          if (!sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
            if (walk.recover_site_reg(sid, coff, pr.first, pr.second)) {
              rec_keys.emplace_back(coff, pr.first & ptr_mask);
            }
          }
        }
      }
      if (!rec_keys.empty()) {
        all_compat_ancs = filter_compat_by_keys(all_compat_ancs, rec_keys);
        any_target_compat = !all_compat_ancs.empty();
        recovered_site_keys.emplace(sid, std::move(rec_keys));
      }
    }
    if (auto sp_it = valid_site_rsp.find(sid); sp_it != valid_site_rsp.end()) {
      if (!any_target_compat || matches_compat_anc_invariant_reg(all_compat_ancs, sp_off, sp_it->second.first)) {
        if (!sn->term.open_site->state_snapshot.read_known_reg(sp_off, pb).has_value()) {
          walk.recover_site_rsp(sid, sp_it->second.first, sp_it->second.second);
        }
      } else if (stats) {
        stats->rsp_blocked_by_compat.insert(sid);
      }
    }
    if (auto rit = valid_site_regs.find(sid); rit != valid_site_regs.end()) {
      for (const auto& [coff, pr] : rit->second) {
        if (any_target_compat && !allows_compat_anc_reg_recovery(all_compat_ancs, coff, pr.first)) {
          continue;
        }
        if (!sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
          walk.recover_site_reg(sid, coff, pr.first, pr.second);
        }
      }
    }
    if (eff_mem) {
      recover_probed_site_mem_bytes(env, walk, sid, *eff_mem, any_target_compat, all_compat_ancs,
                                    matches_compat_anc_invariant_mem_byte);
    }
  }

  for (const auto& [key, case_regs_vec] : valid_case_regs) {
    const auto [sid, target_va] = key;
    const WalkNode* sn = walk.find_site_node(sid);
    if (!sn || !sn->term.open_site) continue;
    auto cit = compat_by_site_target.find({sid, target_va});
    std::vector<uint32_t> compat = (cit != compat_by_site_target.end()) ? cit->second : std::vector<uint32_t>{};
    if (!compat.empty()) {
      if (auto skit = recovered_site_keys.find(sid); skit != recovered_site_keys.end()) {
        compat = filter_compat_by_keys(compat, skit->second);
      }
    }
    if (!compat.empty()) {
      std::vector<std::pair<uint32_t, VA>> case_keys;
      for (const auto& [coff, pr] : case_regs_vec) {
        if (!is_distinct_node_key_reg(compat, coff, pr.first)) continue;
        if (!sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
          if (walk.recover_site_case_reg(sid, target_va, coff, pr.first, pr.second)) {
            case_keys.emplace_back(coff, pr.first & ptr_mask);
          }
        }
      }
      if (!case_keys.empty()) {
        compat = filter_compat_by_keys(compat, case_keys);
      }
    }
    for (const auto& [coff, pr] : case_regs_vec) {
      if (!compat.empty() && !allows_compat_anc_reg_recovery(compat, coff, pr.first)) {
        continue;
      }
      if (!sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
        walk.recover_site_case_reg(sid, target_va, coff, pr.first, pr.second);
      }
    }
  }
}

}  // namespace karyo::concolic
