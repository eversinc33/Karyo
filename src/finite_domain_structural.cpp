#include "finite_domain_internal.hpp"

#include <llvm/ADT/DenseMap.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Value.h>

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace karyo {

namespace {

using finite_domain_detail::combine_and;
using finite_domain_detail::is_supported_scalar_intrinsic;
using finite_domain_detail::kMaxEvalBits;
using finite_domain_detail::populate_constants;
using finite_domain_detail::sort_and_dedup;

}  // namespace

FiniteTargets collect_finite_targets(const llvm::Value* root, const FiniteDomainOptions& opts) {
  FiniteTargets out;
  if (!root) return out;

  bool saw_cycle = false;
  bool saw_cap = false;
  if (root->getType()->isIntegerTy()) {
    FiniteTargets cone = eval_boolean_cone(root, opts.strict_01, opts.max_leaves, opts.max_targets,
                                           opts.reject_undef_poison_freeze, opts.dt);
    if (cone.certainty == DomainCertainty::Proven) {
      return cone;
    }
    if (cone.certainty == DomainCertainty::CycleAssumed) {
      saw_cycle = true;
    }
    if (cone.hit_cap) {
      saw_cap = true;
    }
  }

  if (!opts.allow_structural_fallback) {
    out.certainty = saw_cycle ? DomainCertainty::CycleAssumed : DomainCertainty::NotProven;
    out.hit_cap = saw_cap;
    return out;
  }

  if (opts.reject_undef_poison_freeze && has_undef_poison_or_freeze(root)) {
    return out;
  }

  struct StructuralRes {
    std::vector<llvm::APInt> values;
    DomainCertainty certainty = DomainCertainty::NotProven;
    bool hit_cap = false;
  };

  using EnvMap = llvm::DenseMap<const llvm::Value*, llvm::APInt>;
  using MemoMap = std::unordered_map<const llvm::Value*, StructuralRes>;

  constexpr size_t kMaxEnvBindings = 8;
  constexpr unsigned kMaxCondWalkDepth = 6;
  constexpr uint32_t kMaxEnvScopes = 64;

  const uint32_t max_targets = opts.max_targets == 0 ? 64u : opts.max_targets;
  std::unordered_set<const llvm::Value*> visiting;
  MemoMap root_memo;
  uint32_t env_scopes_used = 0;

  auto is_safe_binding_var = [&](const llvm::Value* v, const llvm::Instruction* ctx_inst) -> bool {
    if (!v || llvm::isa<llvm::Constant>(v) || !v->getType()->isIntegerTy()) return false;
    const unsigned bw = v->getType()->getIntegerBitWidth();
    if (bw == 0 || bw > kMaxEvalBits) return false;
    const llvm::DominatorTree* safe_dt =
        (opts.dt && ctx_inst && ctx_inst->getParent() && opts.dt->isReachableFromEntry(ctx_inst->getParent()))
            ? opts.dt
            : nullptr;
    return llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, ctx_inst, safe_dt);
  };

  auto extract_cond_bindings = [&](const llvm::SelectInst* ctx_sel, const llvm::Value* cond, bool want_true,
                                   const EnvMap& base_env, EnvMap& out_env, bool& out_added, bool& out_contradiction) {
    out_env = base_env;
    out_added = false;
    out_contradiction = false;

    auto add_binding = [&](const llvm::Value* var, const llvm::APInt& val) {
      if (out_contradiction || !is_safe_binding_var(var, ctx_sel)) return;
      if (var->getType()->getIntegerBitWidth() != val.getBitWidth()) return;
      if (auto it = out_env.find(var); it != out_env.end()) {
        if (it->second != val) {
          out_contradiction = true;
        }
        return;
      }
      if (out_env.size() >= kMaxEnvBindings) return;
      out_env.try_emplace(var, val);
      out_added = true;
    };

    std::function<void(const llvm::Value*, bool, unsigned)> walk = [&](const llvm::Value* c, bool wt, unsigned cdepth) {
      if (!c || cdepth > kMaxCondWalkDepth || out_contradiction) return;
      if (!c->getType()->isIntegerTy(1)) return;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(c)) {
        if (ci->isOne() != wt) out_contradiction = true;
        return;
      }
      if (llvm::isa<llvm::UndefValue>(c) || llvm::isa<llvm::PoisonValue>(c) || llvm::isa<llvm::FreezeInst>(c)) {
        return;
      }
      add_binding(c, llvm::APInt(1, wt ? 1 : 0));
      if (out_contradiction) return;

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(c)) {
        const unsigned opc = bo->getOpcode();
        if (opc == llvm::Instruction::Xor) {
          if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->isOne()) {
            walk(bo->getOperand(0), !wt, cdepth + 1);
            return;
          }
          if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && c0->isOne()) {
            walk(bo->getOperand(1), !wt, cdepth + 1);
            return;
          }
        } else if (opc == llvm::Instruction::And) {
          if (wt) {
            walk(bo->getOperand(0), true, cdepth + 1);
            walk(bo->getOperand(1), true, cdepth + 1);
          }
          return;
        } else if (opc == llvm::Instruction::Or) {
          if (!wt) {
            walk(bo->getOperand(0), false, cdepth + 1);
            walk(bo->getOperand(1), false, cdepth + 1);
          }
          return;
        }
      } else if (auto* sc_sel = llvm::dyn_cast<llvm::SelectInst>(c)) {
        if (!sc_sel->getCondition()->getType()->isIntegerTy(1)) return;
        const auto* st_ci = llvm::dyn_cast<llvm::ConstantInt>(sc_sel->getTrueValue());
        const auto* sf_ci = llvm::dyn_cast<llvm::ConstantInt>(sc_sel->getFalseValue());
        if (wt) {
          if (sf_ci && sf_ci->isZero()) {
            walk(sc_sel->getCondition(), true, cdepth + 1);
            walk(sc_sel->getTrueValue(), true, cdepth + 1);
          } else if (st_ci && st_ci->isZero()) {
            walk(sc_sel->getCondition(), false, cdepth + 1);
            walk(sc_sel->getFalseValue(), true, cdepth + 1);
          }
        } else {
          if (st_ci && st_ci->isOne()) {
            walk(sc_sel->getCondition(), false, cdepth + 1);
            walk(sc_sel->getFalseValue(), false, cdepth + 1);
          } else if (sf_ci && sf_ci->isOne()) {
            walk(sc_sel->getCondition(), true, cdepth + 1);
            walk(sc_sel->getTrueValue(), false, cdepth + 1);
          }
        }
        return;
      } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(c)) {
        if (!ic->isEquality() || !ic->getOperand(0)->getType()->isIntegerTy()) return;
        const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(0));
        const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1));
        if (c0 && c1) {
          if (c0->getBitWidth() == c1->getBitWidth() &&
              ir::eval_icmp_op(ic->getPredicate(), c0->getValue(), c1->getValue()) != wt) {
            out_contradiction = true;
          }
          return;
        }
        const llvm::Value* var = nullptr;
        const llvm::ConstantInt* k_ci = nullptr;
        if (c1 && !llvm::isa<llvm::Constant>(ic->getOperand(0))) {
          var = ic->getOperand(0);
          k_ci = c1;
        } else if (c0 && !llvm::isa<llvm::Constant>(ic->getOperand(1))) {
          var = ic->getOperand(1);
          k_ci = c0;
        }
        if (!var || !k_ci) return;
        const bool implies_eq = (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ && wt) ||
                                (ic->getPredicate() == llvm::ICmpInst::ICMP_NE && !wt);
        if (implies_eq) {
          add_binding(var, k_ci->getValue());
          if (!out_contradiction && var->getType()->isIntegerTy(1)) {
            walk(var, k_ci->isOne(), cdepth + 1);
          }
        } else if (var->getType()->isIntegerTy(1)) {
          const bool var_val = !k_ci->isOne();
          add_binding(var, llvm::APInt(1, var_val ? 1 : 0));
          if (!out_contradiction) {
            walk(var, var_val, cdepth + 1);
          }
        }
      }
    };

    walk(cond, want_true, 0);
  };

  auto get_module = [&](const llvm::Value* cur) -> const llvm::Module* {
    if (const auto* inst = llvm::dyn_cast_or_null<llvm::Instruction>(cur)) {
      if (const llvm::Module* mod = inst->getModule()) return mod;
    }
    if (const auto* rinst = llvm::dyn_cast_or_null<llvm::Instruction>(root)) {
      if (const llvm::Module* mod = rinst->getModule()) return mod;
    }
    return nullptr;
  };
  auto get_ptr_bits = [&](const llvm::Value* cur, llvm::Type* ptr_ty) -> unsigned {
    if (const llvm::Module* mod = get_module(cur)) {
      return mod->getDataLayout().getPointerSizeInBits(ptr_ty->getPointerAddressSpace());
    }
    return 64;
  };

  std::function<StructuralRes(const llvm::Value*, uint32_t, const EnvMap&, MemoMap&)> rec =
      [&](const llvm::Value* cur, uint32_t depth, const EnvMap& env, MemoMap& memo) -> StructuralRes {
    StructuralRes res;
    if (!cur || depth > opts.max_depth) return res;
    if (auto mit = memo.find(cur); mit != memo.end()) {
      return mit->second;
    }

    if (llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur)) {
      memo[cur] = res;
      return res;
    }
    if (auto eit = env.find(cur); eit != env.end()) {
      res.values.push_back(eit->second);
      res.certainty = DomainCertainty::Proven;
      memo[cur] = res;
      return res;
    }
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
      if (ci->getBitWidth() > 0 && ci->getBitWidth() <= kMaxEvalBits) {
        res.values.push_back(ci->getValue());
        res.certainty = DomainCertainty::Proven;
      }
      memo[cur] = res;
      return res;
    }
    if (cur->getType()->isIntegerTy(1)) {
      if (!env.empty()) {
        if (!visiting.insert(cur).second) {
          res.certainty = DomainCertainty::CycleAssumed;
          return res;
        }
        bool resolved_singleton = false;
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur);
            ic && ic->getOperand(0)->getType()->isIntegerTy() &&
            ic->getOperand(0)->getType()->getIntegerBitWidth() <= kMaxEvalBits) {
          StructuralRes lhs = rec(ic->getOperand(0), depth + 1, env, memo);
          StructuralRes rhs = rec(ic->getOperand(1), depth + 1, env, memo);
          if (lhs.certainty == DomainCertainty::Proven && rhs.certainty == DomainCertainty::Proven &&
              lhs.values.size() == 1 && rhs.values.size() == 1 &&
              lhs.values[0].getBitWidth() == rhs.values[0].getBitWidth()) {
            const bool cmp = ir::eval_icmp_op(ic->getPredicate(), lhs.values[0], rhs.values[0]);
            res.values.push_back(llvm::APInt(1, cmp ? 1 : 0));
            res.certainty = DomainCertainty::Proven;
            resolved_singleton = true;
          }
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
          const unsigned opc = bo->getOpcode();
          if (opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
            StructuralRes lhs = rec(bo->getOperand(0), depth + 1, env, memo);
            StructuralRes rhs = rec(bo->getOperand(1), depth + 1, env, memo);
            if (lhs.certainty == DomainCertainty::Proven && rhs.certainty == DomainCertainty::Proven &&
                lhs.values.size() == 1 && rhs.values.size() == 1) {
              if (auto v = ir::eval_binary_inst(*bo, lhs.values[0], rhs.values[0])) {
                res.values.push_back(*v);
                res.certainty = DomainCertainty::Proven;
                resolved_singleton = true;
              }
            }
          }
        } else if (auto* sel_i1 = llvm::dyn_cast<llvm::SelectInst>(cur);
                   sel_i1 && sel_i1->getCondition()->getType()->isIntegerTy(1)) {
          StructuralRes sc = rec(sel_i1->getCondition(), depth + 1, env, memo);
          if (sc.certainty == DomainCertainty::Proven && sc.values.size() == 1) {
            const llvm::Value* chosen = sc.values[0].isOne() ? sel_i1->getTrueValue() : sel_i1->getFalseValue();
            StructuralRes arm = rec(chosen, depth + 1, env, memo);
            if (arm.certainty == DomainCertainty::Proven && arm.values.size() == 1) {
              res.values.push_back(arm.values[0]);
              res.certainty = DomainCertainty::Proven;
              resolved_singleton = true;
            }
          }
        }
        visiting.erase(cur);
        if (resolved_singleton) {
          memo[cur] = res;
          return res;
        }
      }
      res.values.push_back(llvm::APInt(1, 0));
      res.values.push_back(llvm::APInt(1, 1));
      res.certainty = DomainCertainty::Proven;
      memo[cur] = res;
      return res;
    }
    if (!visiting.insert(cur).second) {
      res.certainty = DomainCertainty::CycleAssumed;
      return res;
    }

    auto normalize_itp_res = [&](StructuralRes& r, const llvm::Value* node, llvm::Type* ptr_ty) {
      if (r.certainty != DomainCertainty::Proven) return;
      unsigned ptr_bits = get_ptr_bits(node, ptr_ty);
      for (llvm::APInt& ap : r.values) {
        if (ap.getBitWidth() != ptr_bits) {
          ap = ap.zextOrTrunc(ptr_bits);
        }
      }
    };

    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
      res = rec(itp->getOperand(0), depth + 1, env, memo);
      normalize_itp_res(res, cur, itp->getType());
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
        res = rec(ce->getOperand(0), depth + 1, env, memo);
        normalize_itp_res(res, cur, ce->getType());
      } else if (ce->getOpcode() == llvm::Instruction::ZExt) {
        res = rec(ce->getOperand(0), depth + 1, env, memo);
        if (res.certainty == DomainCertainty::Proven && ce->getType()->isIntegerTy()) {
          unsigned dst_bits = ce->getType()->getIntegerBitWidth();
          for (llvm::APInt& ap : res.values) {
            if (ap.getBitWidth() < dst_bits) {
              ap = ap.zext(dst_bits);
            }
          }
        }
      } else if (ce->getOpcode() == llvm::Instruction::BitCast) {
        if (ce->getType()->isIntegerTy() && ce->getOperand(0)->getType()->isIntegerTy() &&
            ce->getType()->getIntegerBitWidth() == ce->getOperand(0)->getType()->getIntegerBitWidth()) {
          res = rec(ce->getOperand(0), depth + 1, env, memo);
        } else if (ce->getType()->isPointerTy() && ce->getOperand(0)->getType()->isPointerTy()) {
          res = rec(ce->getOperand(0), depth + 1, env, memo);
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      bool true_dead = false;
      bool false_dead = false;
      EnvMap true_env;
      EnvMap false_env;
      bool true_added = false;
      bool false_added = false;
      const llvm::Value* cond = sel->getCondition();

      if (cond->getType()->isIntegerTy(1)) {
        if (!env.empty()) {
          StructuralRes cres = rec(cond, depth + 1, env, memo);
          if (cres.certainty == DomainCertainty::Proven && cres.values.size() == 1) {
            if (cres.values[0].isOne()) {
              false_dead = true;
            } else {
              true_dead = true;
            }
          }
        }
        if (!true_dead) {
          extract_cond_bindings(sel, cond, /*want_true=*/true, env, true_env, true_added, true_dead);
        }
        if (!false_dead) {
          extract_cond_bindings(sel, cond, /*want_true=*/false, env, false_env, false_added, false_dead);
        }
      }

      auto eval_arm = [&](const llvm::Value* arm, const EnvMap& arm_env, bool added) -> StructuralRes {
        if (added && env_scopes_used < kMaxEnvScopes) {
          ++env_scopes_used;
          MemoMap arm_memo;
          return rec(arm, depth + 1, arm_env, arm_memo);
        }
        return rec(arm, depth + 1, env, memo);
      };

      if (true_dead && false_dead) {
        res.certainty = DomainCertainty::NotProven;
      } else if (true_dead) {
        res = eval_arm(sel->getFalseValue(), false_env, false_added);
      } else if (false_dead) {
        res = eval_arm(sel->getTrueValue(), true_env, true_added);
      } else {
        StructuralRes t = eval_arm(sel->getTrueValue(), true_env, true_added);
        StructuralRes f = eval_arm(sel->getFalseValue(), false_env, false_added);
        res.values.insert(res.values.end(), t.values.begin(), t.values.end());
        res.values.insert(res.values.end(), f.values.begin(), f.values.end());
        res.certainty = combine_and(t.certainty, f.certainty);
        res.hit_cap = t.hit_cap || f.hit_cap;
      }
    } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      if (phi->getNumIncomingValues() > max_targets) {
        res.hit_cap = true;
      } else if (phi->getNumIncomingValues() > 0) {
        // Filter `env` across PHI merges so bindings defined in the PHI's own block or loop body
        // are never carried into values from previous loop iterations.
        EnvMap phi_env;
        bool phi_env_changed = false;
        if (!env.empty()) {
          const llvm::BasicBlock* phi_bb = phi->getParent();
          const bool phi_bb_reachable = opts.dt && phi_bb && opts.dt->isReachableFromEntry(phi_bb);
          for (const auto& [k, v] : env) {
            bool keep = llvm::isa<llvm::Argument>(k);
            if (!keep && phi_bb_reachable) {
              if (const auto* ki = llvm::dyn_cast<llvm::Instruction>(k);
                  ki && ki->getParent() && opts.dt->properlyDominates(ki->getParent(), phi_bb)) {
                keep = true;
              }
            }
            if (keep) {
              phi_env.try_emplace(k, v);
            } else {
              phi_env_changed = true;
            }
          }
        }
        const EnvMap& active_env = phi_env_changed ? phi_env : env;
        MemoMap filtered_memo;
        MemoMap& active_memo = phi_env_changed ? (phi_env.empty() ? root_memo : filtered_memo) : memo;

        DomainCertainty cert = DomainCertainty::Proven;
        bool phi_hit_cap = false;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          StructuralRes sub = rec(phi->getIncomingValue(i), depth + 1, active_env, active_memo);
          res.values.insert(res.values.end(), sub.values.begin(), sub.values.end());
          cert = combine_and(cert, sub.certainty);
          phi_hit_cap = phi_hit_cap || sub.hit_cap;
          if (res.values.size() > static_cast<size_t>(max_targets) * 2) {
            cert = DomainCertainty::NotProven;
            phi_hit_cap = true;
            break;
          }
        }
        res.certainty = cert;
        res.hit_cap = phi_hit_cap;
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      if (cur->getType()->isIntegerTy() && cur->getType()->getIntegerBitWidth() <= kMaxEvalBits) {
        unsigned cur_bits = cur->getType()->getIntegerBitWidth();
        auto opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
            opc == llvm::Instruction::Or || opc == llvm::Instruction::And || opc == llvm::Instruction::Mul ||
            opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr ||
            opc == llvm::Instruction::UDiv || opc == llvm::Instruction::SDiv || opc == llvm::Instruction::URem ||
            opc == llvm::Instruction::SRem) {
          StructuralRes la = rec(bo->getOperand(0), depth + 1, env, memo);
          StructuralRes rb = rec(bo->getOperand(1), depth + 1, env, memo);
          DomainCertainty cert = combine_and(la.certainty, rb.certainty);
          const bool single_side = (la.values.size() == 1 || rb.values.size() == 1);
          const bool within_cap =
              !la.values.empty() && !rb.values.empty() && (la.values.size() <= max_targets / rb.values.size());
          if (cert == DomainCertainty::Proven && !la.values.empty() && !rb.values.empty() && single_side &&
              within_cap) {
            bool any_invalid = false;
            for (const llvm::APInt& x : la.values) {
              for (const llvm::APInt& y : rb.values) {
                if (auto v = ir::eval_binary_inst(*bo, x, y)) {
                  res.values.push_back(*v);
                } else {
                  any_invalid = true;
                  break;
                }
              }
              if (any_invalid) break;
            }
            if (any_invalid) {
              res.values.clear();
              res.certainty = DomainCertainty::NotProven;
            } else {
              res.certainty = DomainCertainty::Proven;
            }
          } else {
            res.certainty =
                (cert == DomainCertainty::CycleAssumed) ? DomainCertainty::CycleAssumed : DomainCertainty::NotProven;
            res.hit_cap = la.hit_cap || rb.hit_cap || (cert == DomainCertainty::Proven && single_side && !within_cap);
          }
        }
        // Fallback for `x & const_mask` when the masked operand is opaque: every concrete result
        // must be one of the `2^popcount(mask)` submasks of `mask`.
        if (res.certainty != DomainCertainty::Proven && opc == llvm::Instruction::And) {
          auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
          auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          auto* mask_c = c1 ? c1 : c0;
          if (mask_c) {
            const llvm::APInt& mv = mask_c->getValue();
            const unsigned pc = mv.popcount();
            if (pc == 1) {
              res.values.clear();
              res.values.push_back(llvm::APInt(cur_bits, 0));
              res.values.push_back(mv);
              res.certainty = DomainCertainty::Proven;
              res.hit_cap = false;
            } else if (pc >= 2 && pc <= 4 && mv.getActiveBits() <= 64 && (uint32_t{1} << pc) <= max_targets) {
              res.values.clear();
              const uint64_t m = mv.getZExtValue();
              uint64_t sub = m;
              while (true) {
                res.values.push_back(llvm::APInt(cur_bits, sub));
                if (sub == 0) break;
                sub = (sub - 1u) & m;
              }
              res.certainty = DomainCertainty::Proven;
              res.hit_cap = false;
            } else if (pc >= 2 && pc <= 4 && mv.getActiveBits() <= 64 && (uint32_t{1} << pc) > max_targets) {
              res.hit_cap = true;
            }
          }
        }
      }
    } else if (auto* ci_cast = llvm::dyn_cast<llvm::CastInst>(cur)) {
      if ((ci_cast->getOpcode() == llvm::Instruction::ZExt || ci_cast->getOpcode() == llvm::Instruction::SExt ||
           ci_cast->getOpcode() == llvm::Instruction::Trunc) &&
          ci_cast->getSrcTy()->isIntegerTy() && ci_cast->getType()->isIntegerTy()) {
        unsigned dst_bits = ci_cast->getType()->getIntegerBitWidth();
        unsigned src_bits = ci_cast->getSrcTy()->getIntegerBitWidth();
        if (dst_bits > 0 && dst_bits <= kMaxEvalBits && src_bits > 0 && src_bits <= kMaxEvalBits) {
          StructuralRes sub = rec(ci_cast->getOperand(0), depth + 1, env, memo);
          bool any_invalid = false;
          for (const llvm::APInt& x : sub.values) {
            if (x.getBitWidth() == src_bits) {
              if (auto v = ir::eval_cast_inst(*ci_cast, x, dst_bits)) {
                res.values.push_back(*v);
              } else {
                any_invalid = true;
                break;
              }
            }
          }
          if (any_invalid) {
            res.values.clear();
            res.certainty = DomainCertainty::NotProven;
          } else {
            res.certainty = sub.certainty;
            res.hit_cap = sub.hit_cap;
          }
        }
      }
    } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cur)) {
      unsigned arity = 0;
      if (is_supported_scalar_intrinsic(ii, arity)) {
        const bool is_self_funnel = (arity == 3) && (ii->getArgOperand(0) == ii->getArgOperand(1));
        StructuralRes a0 = rec(ii->getArgOperand(0), depth + 1, env, memo);
        StructuralRes a1;
        StructuralRes a2;
        DomainCertainty cert = a0.certainty;
        bool any_cap = a0.hit_cap;
        if (arity >= 2 && !is_self_funnel) {
          a1 = rec(ii->getArgOperand(1), depth + 1, env, memo);
          cert = combine_and(cert, a1.certainty);
          any_cap = any_cap || a1.hit_cap;
        }
        if (arity == 3) {
          a2 = rec(ii->getArgOperand(2), depth + 1, env, memo);
          cert = combine_and(cert, a2.certainty);
          any_cap = any_cap || a2.hit_cap;
        }

        const size_t n0 = a0.values.size();
        const size_t n1 = (arity >= 2 && !is_self_funnel) ? a1.values.size() : 1u;
        const size_t n2 = (arity == 3) ? a2.values.size() : 1u;
        const unsigned multi_cnt = (n0 > 1 ? 1u : 0u) + (n1 > 1 ? 1u : 0u) + (n2 > 1 ? 1u : 0u);
        const bool non_empty = (n0 > 0) && (n1 > 0) && (n2 > 0);
        const bool within_cap = non_empty && (n0 <= max_targets) && (n1 <= max_targets) && (n2 <= max_targets);

        if (cert == DomainCertainty::Proven && non_empty && multi_cnt <= 1 && within_cap) {
          bool any_invalid = false;
          for (const llvm::APInt& x : a0.values) {
            if (arity == 1) {
              if (auto v = ir::eval_scalar_intrinsic(*ii, x)) {
                res.values.push_back(*v);
              } else {
                any_invalid = true;
                break;
              }
            } else if (arity == 2) {
              for (const llvm::APInt& y : a1.values) {
                if (auto v = ir::eval_scalar_intrinsic(*ii, x, &y)) {
                  res.values.push_back(*v);
                } else {
                  any_invalid = true;
                  break;
                }
              }
              if (any_invalid) break;
            } else if (is_self_funnel) {
              for (const llvm::APInt& z : a2.values) {
                if (auto v = ir::eval_scalar_intrinsic(*ii, x, &x, &z)) {
                  res.values.push_back(*v);
                } else {
                  any_invalid = true;
                  break;
                }
              }
              if (any_invalid) break;
            } else {
              for (const llvm::APInt& y : a1.values) {
                for (const llvm::APInt& z : a2.values) {
                  if (auto v = ir::eval_scalar_intrinsic(*ii, x, &y, &z)) {
                    res.values.push_back(*v);
                  } else {
                    any_invalid = true;
                    break;
                  }
                }
                if (any_invalid) break;
              }
              if (any_invalid) break;
            }
          }
          if (any_invalid) {
            res.values.clear();
            res.certainty = DomainCertainty::NotProven;
          } else {
            res.certainty = DomainCertainty::Proven;
          }
        } else {
          res.certainty =
              (cert == DomainCertainty::CycleAssumed) ? DomainCertainty::CycleAssumed : DomainCertainty::NotProven;
          res.hit_cap = any_cap || (cert == DomainCertainty::Proven && multi_cnt <= 1 && !within_cap);
        }
      }
    } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(cur)) {
      const llvm::Module* mod = get_module(cur);
      const bool endian_ok = !mod || mod->getDataLayout().isLittleEndian();
      if (opts.overlay && endian_ok && !li->isVolatile() && !li->isAtomic() &&
          li->getPointerAddressSpace() == kTargetAS && li->getType()->isIntegerTy()) {
        unsigned bw = li->getType()->getIntegerBitWidth();
        if (bw == 32 || bw == 64) {
          StructuralRes ptrs = rec(li->getPointerOperand(), depth + 1, env, memo);
          bool all_const = !ptrs.values.empty();
          for (const llvm::APInt& pva_ap : ptrs.values) {
            if (pva_ap.getActiveBits() <= 64) {
              VA pva = static_cast<VA>(pva_ap.getZExtValue());
              if (opts.may_alias_target_write && !opts.may_alias_target_write(pva, bw / 8)) {
                if (auto loaded = opts.overlay->read_const_uint(pva, bw / 8)) {
                  res.values.push_back(llvm::APInt(bw, *loaded));
                  continue;
                }
              }
            }
            all_const = false;
          }
          if (all_const) {
            res.certainty = ptrs.certainty;
            res.hit_cap = ptrs.hit_cap;
          } else {
            res.certainty = (ptrs.certainty == DomainCertainty::CycleAssumed) ? DomainCertainty::CycleAssumed
                                                                              : DomainCertainty::NotProven;
            res.hit_cap = ptrs.hit_cap;
          }
        }
      }
    }

    visiting.erase(cur);
    sort_and_dedup(res.values);
    if (res.values.size() > max_targets) {
      res.values.clear();
      res.certainty = DomainCertainty::NotProven;
      res.hit_cap = true;
    } else if (res.values.empty() && res.certainty == DomainCertainty::Proven) {
      res.certainty = DomainCertainty::NotProven;
    }

    if (res.certainty != DomainCertainty::CycleAssumed || visiting.empty()) {
      memo[cur] = res;
    }
    return res;
  };

  EnvMap empty_env;
  StructuralRes sres = rec(root, 0, empty_env, root_memo);
  out.values = std::move(sres.values);
  out.certainty = sres.certainty;
  out.hit_cap = sres.hit_cap || (saw_cap && sres.certainty != DomainCertainty::Proven);
  if (out.certainty == DomainCertainty::Proven) {
    out.hit_cap = false;
  }
  if (out.certainty == DomainCertainty::NotProven && saw_cycle) {
    out.certainty = DomainCertainty::CycleAssumed;
  }
  populate_constants(out, root);
  return out;
}

}  // namespace karyo
