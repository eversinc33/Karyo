#include "branch_cond_prop_internal.hpp"
#include "cone_eval.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Transforms/Utils/Local.h>

#include <bit>
#include <functional>
#include <memory>
#include <optional>
#include <utility>

namespace karyo::passes::bcp_detail {

using namespace llvm::PatternMatch;

// Simplify a value under dominating path equality bindings `env`:
// - If the full expression evaluates to a constant `APInt`, return that `ConstantInt`
//   (unless `allow_poison` is false, e.g. for `FreezeInst`, and evaluation may carry poison).
// - Otherwise, unwind `select` arms and algebraic identity operations whose other operand
//   evaluates to an identity element (`+ 0`, `- 0`, `| 0`, `^ 0`, `* 1`, `& -1`, `<< 0`, `>> 0`),
//   always returning an existing dominating `Value*` without emitting new instructions.
llvm::Value* try_simplify_under_env(llvm::Value* root, const llvm::DenseMap<llvm::Value*, llvm::APInt>& env,
                                    bool allow_poison) {
  if (!root || llvm::isa<llvm::Constant>(root) || !root->getType()->isIntegerTy() ||
      root->getType()->getIntegerBitWidth() > 128) {
    return nullptr;
  }
  bool ev_poison = false;
  if (auto c = passes::try_eval_under_env(root, env, &ev_poison)) {
    if (!allow_poison && ev_poison) return nullptr;
    return llvm::ConstantInt::get(root->getType(), *c);
  }
  llvm::Value* cur = root;
  bool stepped = false;
  for (int depth = 0; depth < 16; ++depth) {
    llvm::Value* next = nullptr;
    bool step_poison = false;
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      bool cond_poison = false;
      if (auto c = passes::try_eval_under_env(sel->getCondition(), env, &cond_poison)) {
        next = c->isOne() ? sel->getTrueValue() : sel->getFalseValue();
        step_poison = cond_poison;
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      unsigned opc = bo->getOpcode();
      llvm::Value *op0 = bo->getOperand(0), *op1 = bo->getOperand(1);
      bool id_poison = false;
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
        if (auto r = passes::try_eval_under_env(op1, env, &id_poison); r && r->isZero()) {
          next = op0;
          step_poison = id_poison;
        } else if (auto l = passes::try_eval_under_env(op0, env, &id_poison); l && l->isZero()) {
          next = op1;
          step_poison = id_poison;
        }
      } else if (opc == llvm::Instruction::Sub || opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr ||
                 opc == llvm::Instruction::AShr) {
        if (auto r = passes::try_eval_under_env(op1, env, &id_poison); r && r->isZero()) {
          next = op0;
          step_poison = id_poison;
        }
      } else if (opc == llvm::Instruction::Mul) {
        if (auto r = passes::try_eval_under_env(op1, env, &id_poison); r && r->isOne()) {
          next = op0;
          step_poison = id_poison;
        } else if (auto l = passes::try_eval_under_env(op0, env, &id_poison); l && l->isOne()) {
          next = op1;
          step_poison = id_poison;
        }
      } else if (opc == llvm::Instruction::And) {
        if (auto r = passes::try_eval_under_env(op1, env, &id_poison); r && r->isAllOnes()) {
          next = op0;
          step_poison = id_poison;
        } else if (auto l = passes::try_eval_under_env(op0, env, &id_poison); l && l->isAllOnes()) {
          next = op1;
          step_poison = id_poison;
        }
      }
    }
    if (!next || next == cur || (!allow_poison && step_poison)) break;
    cur = next;
    stepped = true;
    bool cur_poison = false;
    if (auto cv = passes::try_eval_under_env(cur, env, &cur_poison)) {
      if (!allow_poison && cur_poison) return nullptr;
      return llvm::ConstantInt::get(cur->getType(), *cv);
    }
  }
  return stepped ? cur : nullptr;
}

// Shared helper: unwind a non-integer `SelectInst` (pointer/float/vector/aggregate) whose `i1`
// condition evaluates to a constant under `env`, verifying poison safety and SSA dominance at
// `ctx_inst`.
llvm::Value* unwind_non_int_select_under_env(llvm::Value* op, const llvm::Instruction* ctx_inst,
                                             const llvm::DenseMap<llvm::Value*, llvm::APInt>& env,
                                             const llvm::DominatorTree& DT, bool allow_poison) {
  if (!op || !ctx_inst || !llvm::isa<llvm::SelectInst>(op)) return nullptr;
  llvm::Value* cur = op;
  bool stepped = false;
  for (int depth = 0; depth < 8; ++depth) {
    auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur);
    if (!sel || sel == ctx_inst || !sel->getCondition()->getType()->isIntegerTy(1)) break;
    bool cond_poison = false;
    auto c = passes::try_eval_under_env(sel->getCondition(), env, &cond_poison);
    if (!c || (!allow_poison && cond_poison)) break;
    llvm::Value* arm = c->isOne() ? sel->getTrueValue() : sel->getFalseValue();
    if (!arm || arm == cur) break;
    if (auto* arm_i = llvm::dyn_cast<llvm::Instruction>(arm); arm_i && !DT.dominates(arm_i, ctx_inst)) break;
    cur = arm;
    stepped = true;
  }
  return stepped ? cur : nullptr;
}

// Extracts bounded scalar/boolean implied equalities that hold whenever `cond == want_true`,
// invoking `bind_fn(var, val)` for each inferred binding. Traverses `not`, `trunc` of `{0, 1}`
// values (without `nuw`/`nsw`), `icmp eq/ne`, `zext i1` (without `nneg`), and when `allow_compound`
// is true also `and` (`want_true`), `or` (`!want_true`), and logical `select` forms. Never looks
// through `FreezeInst` or binds `Constant`/`UndefValue`/`PoisonValue`.
void extract_implied_equalities(llvm::Value* cond, bool want_true, const llvm::DataLayout& dl,
                                const std::function<void(llvm::Value*, const llvm::APInt&)>& bind_fn,
                                bool allow_compound) {
  const unsigned max_depth = allow_compound ? 6u : 4u;

  auto safe_bind = [&](llvm::Value* var, const llvm::APInt& val) {
    if (!var || llvm::isa<llvm::Constant>(var) || llvm::isa<llvm::UndefValue>(var) ||
        llvm::isa<llvm::PoisonValue>(var) || !var->getType()->isIntegerTy()) {
      return;
    }
    const unsigned bw = var->getType()->getIntegerBitWidth();
    if (bw == 0 || bw > ir::kMaxFiniteEvalBits || bw != val.getBitWidth()) return;
    bind_fn(var, val);
  };

  std::function<void(llvm::Value*, bool, unsigned)> walk = [&](llvm::Value* c, bool wt, unsigned depth) {
    if (!c || depth > max_depth || !c->getType()->isIntegerTy(1)) return;
    if (llvm::isa<llvm::Constant>(c) || llvm::isa<llvm::UndefValue>(c) || llvm::isa<llvm::PoisonValue>(c) ||
        llvm::isa<llvm::FreezeInst>(c)) {
      return;
    }
    safe_bind(c, llvm::APInt(1, wt ? 1 : 0));

    llvm::Value* inner = nullptr;
    if (match(c, m_Not(m_Value(inner)))) {
      walk(inner, !wt, depth + 1);
      return;
    }

    if (allow_compound) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(c)) {
        const unsigned opc = bo->getOpcode();
        if (opc == llvm::Instruction::And && wt) {
          walk(bo->getOperand(0), true, depth + 1);
          walk(bo->getOperand(1), true, depth + 1);
        } else if (opc == llvm::Instruction::Or && !wt) {
          walk(bo->getOperand(0), false, depth + 1);
          walk(bo->getOperand(1), false, depth + 1);
        }
        return;
      }

      if (auto* sc_sel = llvm::dyn_cast<llvm::SelectInst>(c)) {
        if (!sc_sel->getCondition()->getType()->isIntegerTy(1)) return;
        const auto* st_ci = llvm::dyn_cast<llvm::ConstantInt>(sc_sel->getTrueValue());
        const auto* sf_ci = llvm::dyn_cast<llvm::ConstantInt>(sc_sel->getFalseValue());
        if (wt) {
          if (sf_ci && sf_ci->isZero()) {
            walk(sc_sel->getCondition(), true, depth + 1);
            walk(sc_sel->getTrueValue(), true, depth + 1);
          } else if (st_ci && st_ci->isZero()) {
            walk(sc_sel->getCondition(), false, depth + 1);
            walk(sc_sel->getFalseValue(), true, depth + 1);
          }
        } else {
          if (st_ci && st_ci->isOne()) {
            walk(sc_sel->getCondition(), false, depth + 1);
            walk(sc_sel->getFalseValue(), false, depth + 1);
          } else if (sf_ci && sf_ci->isOne()) {
            walk(sc_sel->getCondition(), true, depth + 1);
            walk(sc_sel->getTrueValue(), false, depth + 1);
          }
        }
        return;
      }
    }

    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(c); tr && !tr->hasNoUnsignedWrap() && !tr->hasNoSignedWrap()) {
      llvm::Value* src = tr->getOperand(0);
      if (is_bool01_val(src, dl)) {
        safe_bind(src, llvm::APInt(src->getType()->getIntegerBitWidth(), wt ? 1 : 0));
      }
      return;
    }

    if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(c);
        ic && ic->isEquality() && ic->getOperand(0)->getType()->isIntegerTy()) {
      llvm::Value* x = nullptr;
      const llvm::APInt* k = nullptr;
      if (match(ic->getOperand(1), m_APInt(k)) && !llvm::isa<llvm::Constant>(ic->getOperand(0))) {
        x = ic->getOperand(0);
      } else if (match(ic->getOperand(0), m_APInt(k)) && !llvm::isa<llvm::Constant>(ic->getOperand(1))) {
        x = ic->getOperand(1);
      }
      if (!x || !k) return;

      const bool implies_eq = (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ && wt) ||
                              (ic->getPredicate() == llvm::ICmpInst::ICMP_NE && !wt);
      if (implies_eq) {
        safe_bind(x, *k);
        if (x->getType()->isIntegerTy(1)) {
          walk(x, k->isOne(), depth + 1);
        } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(x);
                   ze && ze->getSrcTy()->isIntegerTy(1) && !ze->hasNonNeg() && (k->isZero() || k->isOne())) {
          walk(ze->getOperand(0), k->isOne(), depth + 1);
        }
      } else if (x->getType()->isIntegerTy(1)) {
        const bool xv = !k->isOne();
        safe_bind(x, llvm::APInt(1, xv ? 1 : 0));
        walk(x, xv, depth + 1);
      } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(x);
                 ze && ze->getSrcTy()->isIntegerTy(1) && !ze->hasNonNeg() && (k->isZero() || k->isOne())) {
        const bool xv = !k->isOne();
        safe_bind(x, llvm::APInt(x->getType()->getIntegerBitWidth(), xv ? 1 : 0));
        walk(ze->getOperand(0), xv, depth + 1);
      } else if (is_bool01_val(x, dl) && (k->isZero() || k->isOne())) {
        const bool xv = (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ) ? (k->isOne() == wt) : (k->isOne() != wt);
        safe_bind(x, llvm::APInt(x->getType()->getIntegerBitWidth(), xv ? 1 : 0));
      } else {
        const llvm::APInt* mask = nullptr;
        if (match(x, m_c_And(m_Value(), m_APInt(mask))) && mask->isPowerOf2()) {
          if (k->isZero()) {
            safe_bind(x, *mask);
          } else if (*k == *mask) {
            safe_bind(x, llvm::APInt(mask->getBitWidth(), 0));
          }
        }
      }
    }
  };

  walk(cond, want_true, 0);
}

// Verifies `undef` safety of a branch/switch boolean cone before binding `bkt.implied_consts` or
// pushing a truth-table scope:
// - Rejects whenever multiple distinct leaf values share a potentially-`undef` canonical key and
//   any colliding leaf instruction escapes `cone_set`,
// - Rejects whenever a potentially-`undef` leaf feeds multiple instructions in `cone_set` (or
//   `cone_set` contains a non-constant `SelectInst`) unless `is_cone_undef_exclusive` holds.
bool is_term_cone_undef_safe(const llvm::Value* root, const llvm::Instruction* term,
                             const BooleanConeImplications& imps, const llvm::DominatorTree& DT) {
  llvm::DenseSet<const llvm::Value*> cone_set;
  cone_set.reserve(imps.internal_insts.size() * 2);
  for (const llvm::Instruction* inst : imps.internal_insts) {
    cone_set.insert(inst);
  }

  llvm::DenseMap<uint32_t, llvm::SmallVector<const llvm::Value*, 2>> leaves_by_bit;
  for (const auto& [lv, bit] : imps.leaf_nodes) {
    if (lv) leaves_by_bit[bit].push_back(lv);
  }

  bool needs_full_exclusivity = cone_has_nonconst_select(imps.internal_insts);
  for (const auto& [bit, lvs] : leaves_by_bit) {
    const llvm::Value* key = (bit < imps.leaf_keys.size()) ? imps.leaf_keys[bit] : nullptr;
    const bool key_not_undef = key && llvm::isGuaranteedNotToBeUndef(key, nullptr, term, &DT);
    if (lvs.size() >= 2 && !key_not_undef) {
      for (const llvm::Value* lv : lvs) {
        if (const auto* li = llvm::dyn_cast<llvm::Instruction>(lv)) {
          for (const llvm::User* u : li->users()) {
            if (!cone_set.contains(u)) return false;
          }
        }
      }
      needs_full_exclusivity = true;
    }
    if (!needs_full_exclusivity) {
      for (const llvm::Value* lv : lvs) {
        if (llvm::isGuaranteedNotToBeUndef(lv, nullptr, term, &DT)) continue;
        unsigned cone_uses = 0;
        for (const llvm::User* u : lv->users()) {
          if (cone_set.contains(u) && ++cone_uses >= 2) {
            needs_full_exclusivity = true;
            break;
          }
        }
        if (needs_full_exclusivity) break;
      }
    }
  }
  if (!needs_full_exclusivity) return true;
  return is_cone_undef_exclusive(root, term, imps.leaf_nodes, imps.leaf_keys, imps.internal_insts, DT);
}

// Verifies `undef`-duplication soundness when evaluating `target` (consumed at `(user_inst, user_op_idx)`)
// under `eq_env`: either every bound variable in `eq_env` is guaranteed not to be `undef` at `user_inst`,
// or every intermediate instruction in `target`'s evaluation cone that depends on a potentially-`undef`
// bound variable has all of its reachable uses exclusively within that cone and `(user_inst, user_op_idx)`.
// When `cfg_reach` is provided, uses in blocks that are strictly CFG-disjoint from `user_inst`
// (neither can reach the other, e.g., mutually exclusive `switch`/`br` arms) are ignored.
bool is_undef_sound_for_cone(llvm::Value* target, llvm::Instruction* user_inst, unsigned user_op_idx,
                             const llvm::DenseMap<llvm::Value*, llvm::APInt>& eq_env, const llvm::DominatorTree& DT,
                             const llvm::DenseSet<const llvm::Value*>* known_noundef,
                             ir::CfgReachabilityCache* cfg_reach) {
  auto is_not_undef = [&](const llvm::Value* v) {
    return (known_noundef && known_noundef->contains(v)) || llvm::isGuaranteedNotToBeUndef(v, nullptr, user_inst, &DT);
  };
  bool any_maybe_undef = false;
  for (const auto& [k, _] : eq_env) {
    if (!is_not_undef(k)) {
      any_maybe_undef = true;
      break;
    }
  }
  if (!any_maybe_undef) return true;
  if (!target || llvm::isa<llvm::Constant>(target) || eq_env.contains(target)) return true;

  constexpr unsigned kMaxWalk = 96;
  llvm::DenseMap<llvm::Value*, bool> dep_map;
  llvm::DenseSet<const llvm::Value*> visited_insts;
  llvm::SmallVector<llvm::Instruction*, 32> postorder_insts;
  llvm::DenseSet<llvm::Value*> active;
  unsigned steps = 0;
  bool hit_cap = false;

  std::function<bool(llvm::Value*)> visit = [&](llvm::Value* v) -> bool {
    if (!v || llvm::isa<llvm::Constant>(v)) return false;
    if (eq_env.contains(v)) {
      return !is_not_undef(v);
    }
    if (auto it = dep_map.find(v); it != dep_map.end()) return it->second;
    if (!active.insert(v).second || ++steps > kMaxWalk) {
      hit_cap = true;
      return true;
    }
    bool dep = false;
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      visited_insts.insert(inst);
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
        if (auto c = passes::try_eval_under_env(sel->getCondition(), eq_env)) {
          dep |= visit(sel->getCondition());
          dep |= visit(c->isOne() ? sel->getTrueValue() : sel->getFalseValue());
        } else {
          bool tp = false, fp = false;
          auto tv = passes::try_eval_under_env(sel->getTrueValue(), eq_env, nullptr, &tp);
          auto fv = passes::try_eval_under_env(sel->getFalseValue(), eq_env, nullptr, &fp);
          if (!tp && !fp && tv && fv && *tv == *fv) {
            dep |= visit(sel->getTrueValue());
            dep |= visit(sel->getFalseValue());
          } else {
            dep |= visit(sel->getCondition());
            dep |= visit(sel->getTrueValue());
            dep |= visit(sel->getFalseValue());
          }
        }
      } else if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(inst)) {
        if (auto* ov = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand()); ir::is_overflow_intrinsic(ov)) {
          if (auto oit = dep_map.find(ov); oit != dep_map.end()) {
            dep |= oit->second;
          } else {
            visited_insts.insert(ov);
            bool ov_dep = false;
            if (ov->arg_size() >= 2) {
              ov_dep |= visit(ov->getArgOperand(0));
              ov_dep |= visit(ov->getArgOperand(1));
            }
            dep_map[ov] = ov_dep;
            postorder_insts.push_back(ov);
            dep |= ov_dep;
          }
        }
      } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
        const unsigned arity = ir::scalar_intrinsic_value_arity(ii);
        for (unsigned a = 0; a < arity; ++a) {
          dep |= visit(ii->getArgOperand(a));
        }
      } else if (llvm::isa<llvm::BinaryOperator>(inst) || llvm::isa<llvm::CastInst>(inst) ||
                 llvm::isa<llvm::ICmpInst>(inst) || llvm::isa<llvm::FreezeInst>(inst)) {
        for (llvm::Value* op : inst->operands()) {
          dep |= visit(op);
        }
      }
      postorder_insts.push_back(inst);
    }
    active.erase(v);
    dep_map[v] = dep;
    return dep;
  };

  visit(target);
  if (hit_cap) return false;

  auto is_cfg_disjoint_use = [&](const llvm::Use& U) -> bool {
    if (!cfg_reach || !user_inst || !user_inst->getParent()) return false;
    const auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
    if (!ui || !ui->getParent()) return false;
    const llvm::BasicBlock* cur_bb = user_inst->getParent();
    if (const auto* uphi = llvm::dyn_cast<llvm::PHINode>(ui)) {
      const llvm::BasicBlock* inc_bb = uphi->getIncomingBlock(U);
      if (!inc_bb || inc_bb == cur_bb) return false;
      return !cfg_reach->non_empty_reachable_bbs(inc_bb).contains(cur_bb) &&
             !cfg_reach->non_empty_reachable_bbs(cur_bb).contains(inc_bb);
    }
    if (ui->getParent() == cur_bb) return false;
    return !cfg_reach->can_reach_inst(ui, user_inst) && !cfg_reach->can_reach_inst(user_inst, ui);
  };

  for (llvm::Instruction* w : postorder_insts) {
    if (!dep_map.lookup(w)) continue;
    for (const llvm::Use& U : w->uses()) {
      const llvm::User* usr = U.getUser();
      if (visited_insts.contains(usr)) continue;
      if (usr == user_inst && U.getOperandNo() == user_op_idx) continue;
      if (is_cfg_disjoint_use(U)) continue;
      return false;
    }
  }
  return true;
}

}  // namespace karyo::passes::bcp_detail

namespace karyo::passes {

namespace {

using namespace llvm::PatternMatch;

using bcp_detail::can_replace_inst_with_undef_risk;
using bcp_detail::collect_strict_poison_deps;
using bcp_detail::extract_implied_equalities;
using bcp_detail::is_bool01_val;
using bcp_detail::is_cone_undef_exclusive;
using bcp_detail::is_term_cone_undef_safe;
using bcp_detail::is_undef_sound_for_cone;
using bcp_detail::try_simplify_under_env;
using bcp_detail::unwind_non_int_select_under_env;

static bool bcp_is_single_edge(const llvm::BasicBlockEdge& edge) {
  unsigned count = 0;
  for (const llvm::BasicBlock* s : llvm::successors(edge.getStart())) {
    if (s == edge.getEnd()) ++count;
  }
  return count == 1;
}

uint32_t propagate_dominating_bools(llvm::Function& F, llvm::DominatorTree& DT, const llvm::DataLayout& dl) {
  uint32_t changes = 0;

  auto propagate_bit0_on_edge = [&](llvm::Value* x, bool val, const llvm::BasicBlockEdge& edge) {
    if (!bcp_is_single_edge(edge) || !x || llvm::isa<llvm::Constant>(x) || !x->getType()->isIntegerTy()) return;
    auto replace_01 = [&](llvm::Value* v01, bool v) {
      if (!v01 || llvm::isa<llvm::Constant>(v01) || !v01->getType()->isIntegerTy()) return;
      llvm::Constant* c = llvm::ConstantInt::get(v01->getType(), v ? 1 : 0);
      changes += llvm::replaceDominatedUsesWith(v01, c, DT, edge);
    };
    if (is_bool01_val(x, dl)) {
      replace_01(x, val);
    }
    llvm::SmallVector<llvm::User*, 8> x_users(x->users().begin(), x->users().end());
    for (llvm::User* u : x_users) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(u); bo && bo->getOpcode() == llvm::Instruction::And) {
        if (match(bo, m_c_And(m_Specific(x), m_SpecificInt(1)))) {
          replace_01(bo, val);
        }
      } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(u); tr && tr->getType()->isIntegerTy(1)) {
        replace_01(tr, val);
      }
    }
  };

  auto propagate_selects_on_edge = [&](llvm::Value* bcond, bool bval, const llvm::BasicBlockEdge& edge) {
    if (!bcp_is_single_edge(edge) || !bcond || llvm::isa<llvm::Constant>(bcond) || !bcond->getType()->isIntegerTy(1)) {
      return;
    }
    llvm::SmallVector<llvm::User*, 8> b_users(bcond->users().begin(), bcond->users().end());
    for (llvm::User* u : b_users) {
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(u); sel && sel->getCondition() == bcond) {
        llvm::Value* arm = bval ? sel->getTrueValue() : sel->getFalseValue();
        changes += llvm::replaceDominatedUsesWith(sel, arm, DT, edge);
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(u); bo && match(bo, m_Not(m_Specific(bcond)))) {
        llvm::SmallVector<llvm::User*, 4> n_users(bo->users().begin(), bo->users().end());
        for (llvm::User* nu : n_users) {
          if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(nu); sel && sel->getCondition() == bo) {
            llvm::Value* arm = (!bval) ? sel->getTrueValue() : sel->getFalseValue();
            changes += llvm::replaceDominatedUsesWith(sel, arm, DT, edge);
          }
        }
      }
    }
  };

  auto propagate_bool_on_edge = [&](llvm::Value* cond, bool is_true, const llvm::BasicBlockEdge& edge) {
    if (!bcp_is_single_edge(edge) || !cond || llvm::isa<llvm::Constant>(cond)) return;
    propagate_bit0_on_edge(cond, is_true, edge);
    propagate_selects_on_edge(cond, is_true, edge);
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(cond)) {
      propagate_bit0_on_edge(tr->getOperand(0), is_true, edge);
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cond); ic && ic->isEquality()) {
      llvm::Value* x = nullptr;
      const llvm::APInt* c = nullptr;
      if (match(ic->getOperand(1), m_APInt(c))) {
        x = ic->getOperand(0);
      } else if (match(ic->getOperand(0), m_APInt(c))) {
        x = ic->getOperand(1);
      }
      if (x && x->getType()->isIntegerTy()) {
        if (!llvm::isa<llvm::Constant>(x) && ((ic->getPredicate() == llvm::ICmpInst::ICMP_EQ && is_true) ||
                                              (ic->getPredicate() == llvm::ICmpInst::ICMP_NE && !is_true))) {
          changes += llvm::replaceDominatedUsesWith(x, llvm::ConstantInt::get(x->getType(), *c), DT, edge);
        }
        unsigned xbw = x->getType()->getIntegerBitWidth();
        if (xbw > 1 && is_bool01_val(x, dl) && (c->isZero() || c->isOne())) {
          bool x_is_one =
              (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ) ? (c->isOne() == is_true) : (c->isOne() != is_true);
          propagate_bit0_on_edge(x, x_is_one, edge);
        }
      }
    }
  };

  llvm::ReversePostOrderTraversal<llvm::Function*> rpot(&F);
  for (llvm::BasicBlock* BB : rpot) {
    if (auto* br = llvm::dyn_cast<llvm::BranchInst>(BB->getTerminator()); br && br->isConditional()) {
      if (br->getSuccessor(0) != br->getSuccessor(1)) {
        propagate_bool_on_edge(br->getCondition(), true, llvm::BasicBlockEdge(BB, br->getSuccessor(0)));
        propagate_bool_on_edge(br->getCondition(), false, llvm::BasicBlockEdge(BB, br->getSuccessor(1)));
      }
    } else if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(BB->getTerminator());
               sw && sw->getCondition()->getType()->isIntegerTy()) {
      llvm::Value* sw_c = sw->getCondition();
      unsigned bw = sw_c->getType()->getIntegerBitWidth();
      if (bw == 1) {
        for (const auto& ci : sw->cases()) {
          propagate_bool_on_edge(sw_c, ci.getCaseValue()->isOne(), llvm::BasicBlockEdge(BB, ci.getCaseSuccessor()));
        }
      } else if (is_bool01_val(sw_c, dl)) {
        for (const auto& ci : sw->cases()) {
          if (ci.getCaseValue()->isZero() || ci.getCaseValue()->isOne()) {
            propagate_bit0_on_edge(sw_c, ci.getCaseValue()->isOne(), llvm::BasicBlockEdge(BB, ci.getCaseSuccessor()));
          }
        }
      }
    }
  }

  // Fold any `select` instructions whose `i1` condition became constant after edge propagation.
  llvm::SmallVector<llvm::SelectInst*, 8> dead_sels;
  for (auto& BB : F) {
    for (auto& I : BB) {
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getCondition())) {
          sel->replaceAllUsesWith(ci->isOne() ? sel->getTrueValue() : sel->getFalseValue());
          dead_sels.push_back(sel);
          ++changes;
        }
      }
    }
  }
  for (llvm::SelectInst* sel : dead_sels) {
    sel->eraseFromParent();
  }
  return changes;
}

void extract_compound_equalities_map(llvm::Value* cond, bool want_true, const llvm::DataLayout& dl,
                                     llvm::DenseMap<llvm::Value*, llvm::APInt>& out_env) {
  constexpr size_t kMaxEqBindings = 8;
  extract_implied_equalities(
      cond, want_true, dl,
      [&](llvm::Value* var, const llvm::APInt& val) {
        if (out_env.contains(var) || out_env.size() >= kMaxEqBindings) return;
        out_env.try_emplace(var, val);
      },
      /*allow_compound=*/true);
}

// Records the direct condition of a taken conditional branch (`br i1 %cond`) as guaranteed not
// to be `undef` or `poison` (because `br i1 undef/poison` is immediate UB). Intentionally does
// NOT recurse through `not`/`and`/`or`, since those ops can yield a concrete bit from `undef`.
void collect_edge_guaranteed_noundef(llvm::Value* cond, llvm::DenseSet<const llvm::Value*>& out,
                                     llvm::SmallVectorImpl<const llvm::Value*>* added = nullptr) {
  if (!cond || llvm::isa<llvm::Constant>(cond) || !cond->getType()->isIntegerTy(1)) return;
  if (out.insert(cond).second && added) {
    added->push_back(cond);
  }
}

// Dominator-tree scoped path-sensitive specialization powered by exact finite-boolean cone
// implication (`analyze_boolean_cone_implications`): for any dominating `switch` or conditional
// `br`, infers every scalar node in its 0/1-leaf cone that is invariant on the taken destination
// bucket (regardless of how arithmetic/selects were reassociated) plus direct equality bindings,
// specializes dominated integer operands and non-integer `SelectInst` operands down the dominator
// subtree, and folds downstream `ICmpInst`/`TruncInst(..., i1)` entailed by active truth-table masks.
uint32_t specialize_under_dominating_conditions(llvm::Function& F, const llvm::DominatorTree& DT,
                                                const llvm::DataLayout& dl) {
  if (F.empty() || !DT.getRootNode()) return 0;
  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  uint32_t changes = 0;
  llvm::DenseMap<llvm::Value*, llvm::APInt> env;
  llvm::DenseMap<llvm::Value*, llvm::APInt> strict_env;

  struct UndoEntry {
    llvm::Value* key = nullptr;
    std::optional<llvm::APInt> prev;
  };

  auto bind_into = [](llvm::DenseMap<llvm::Value*, llvm::APInt>& target_env, llvm::Value* v, const llvm::APInt& val,
                      llvm::SmallVectorImpl<UndoEntry>& undo) {
    if (!v || llvm::isa<llvm::Constant>(v) || !v->getType()->isIntegerTy()) return;
    if (v->getType()->getIntegerBitWidth() != val.getBitWidth()) return;
    auto it = target_env.find(v);
    if (it != target_env.end()) {
      if (it->second == val) return;
      undo.push_back({v, it->second});
      it->second = val;
    } else {
      undo.push_back({v, std::nullopt});
      target_env.try_emplace(v, val);
    }
  };

  auto record_bool = [&](llvm::DenseMap<llvm::Value*, llvm::APInt>& target_env, llvm::Value* cond, bool is_true,
                         llvm::SmallVectorImpl<UndoEntry>& undo) {
    extract_implied_equalities(
        cond, is_true, dl, [&](llvm::Value* v, const llvm::APInt& ap) { bind_into(target_env, v, ap, undo); },
        /*allow_compound=*/false);
  };

  struct CachedTermImps {
    BooleanConeImplications imps;
    llvm::DenseMap<llvm::BasicBlock*, uint32_t> succ_bucket;
    llvm::DenseSet<const llvm::Value*> strict_deps;
    bool cone_undef_exclusive = false;
  };
  llvm::DenseMap<llvm::BasicBlock*, std::unique_ptr<CachedTermImps>> term_imp_cache;

  auto get_term_imps = [&](llvm::BasicBlock* pred) -> const CachedTermImps& {
    auto& slot = term_imp_cache[pred];
    if (slot) return *slot;
    slot = std::make_unique<CachedTermImps>();

    if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(pred->getTerminator());
        sw && sw->getCondition()->getType()->isIntegerTy() && !llvm::isa<llvm::Constant>(sw->getCondition())) {
      uint32_t next_id = 0;
      auto bucket_of = [&](llvm::BasicBlock* dst) -> uint32_t {
        auto [it, inserted] = slot->succ_bucket.try_emplace(dst, next_id);
        if (inserted) ++next_id;
        return it->second;
      };
      uint32_t def_bucket = bucket_of(sw->getDefaultDest());
      llvm::SmallVector<std::pair<llvm::APInt, uint32_t>, 16> case_buckets;
      case_buckets.reserve(sw->getNumCases());
      for (const auto& ci : sw->cases()) {
        case_buckets.emplace_back(ci.getCaseValue()->getValue(), bucket_of(ci.getCaseSuccessor()));
      }
      slot->imps = analyze_boolean_cone_implications(
          sw->getCondition(), next_id,
          [&](const llvm::APInt& out_v) -> int32_t {
            for (const auto& [cv, bid] : case_buckets) {
              if (out_v == cv) return static_cast<int32_t>(bid);
            }
            return static_cast<int32_t>(def_bucket);
          },
          /*max_leaves=*/12, &DT);
      if (slot->imps.is_proven()) {
        slot->strict_deps = collect_strict_poison_deps(sw->getCondition());
        slot->cone_undef_exclusive = is_term_cone_undef_safe(sw->getCondition(), sw, slot->imps, DT);
      }
    } else if (auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
               br && br->isConditional() && br->getSuccessor(0) != br->getSuccessor(1) &&
               !llvm::isa<llvm::Constant>(br->getCondition())) {
      slot->succ_bucket[br->getSuccessor(1)] = 0;
      slot->succ_bucket[br->getSuccessor(0)] = 1;
      slot->imps = analyze_boolean_cone_implications(
          br->getCondition(), 2, [](const llvm::APInt& out_v) -> int32_t { return out_v.isOne() ? 1 : 0; },
          /*max_leaves=*/12, &DT);
      if (slot->imps.is_proven()) {
        slot->strict_deps = collect_strict_poison_deps(br->getCondition());
        slot->cone_undef_exclusive = is_term_cone_undef_safe(br->getCondition(), br, slot->imps, DT);
      }
    }
    return *slot;
  };

  struct TruthTableScope {
    const std::vector<const llvm::Value*>* leaf_keys = nullptr;
    const std::vector<std::pair<const llvm::Value*, uint32_t>>* pred_leaf_nodes = nullptr;
    const llvm::DenseSet<const llvm::Value*>* strict_deps = nullptr;
    uint16_t active_row_mask = 0;
  };
  constexpr size_t kMaxTtScopes = 4;
  llvm::SmallVector<TruthTableScope, 4> tt_scopes;
  llvm::DenseSet<const llvm::Value*> known_noundef;
  ir::CfgReachabilityCache cfg_reach;

  llvm::SmallVector<llvm::Instruction*, 16> dead_insts;
  llvm::DenseSet<const llvm::Instruction*> dead_set;
  auto mark_dead = [&](llvm::Instruction* I) {
    if (dead_set.insert(I).second) dead_insts.push_back(I);
  };

  struct DfsFrame {
    const llvm::DomTreeNode* node = nullptr;
    llvm::DomTreeNode::const_iterator child_it{};
    bool entered = false;
    bool pushed_tt = false;
    llvm::SmallVector<UndoEntry, 8> undo;
    llvm::SmallVector<UndoEntry, 8> strict_undo;
    llvm::SmallVector<const llvm::Value*, 4> noundef_undo;
    explicit DfsFrame(const llvm::DomTreeNode* n) : node(n), child_it(n->begin()) {}
  };

  std::vector<DfsFrame> workstack;
  if (const llvm::DomTreeNode* root = DT.getRootNode()) {
    workstack.emplace_back(root);
  }

  while (!workstack.empty()) {
    DfsFrame& frame = workstack.back();
    if (!frame.entered) {
      frame.entered = true;
      llvm::BasicBlock* BB = frame.node->getBlock();
      auto& undo = frame.undo;
      auto& strict_undo = frame.strict_undo;
      auto& noundef_undo = frame.noundef_undo;
      bool& pushed_tt = frame.pushed_tt;

      if (llvm::BasicBlock* pred = BB->getUniquePredecessor()) {
        llvm::Instruction* pred_term = pred->getTerminator();
        if (auto* br = llvm::dyn_cast<llvm::BranchInst>(pred_term);
            br && br->isConditional() && br->getSuccessor(0) != br->getSuccessor(1)) {
          collect_edge_guaranteed_noundef(br->getCondition(), known_noundef, &noundef_undo);
        } else if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(pred_term);
                   sw && sw->getCondition() && !llvm::isa<llvm::Constant>(sw->getCondition())) {
          if (known_noundef.insert(sw->getCondition()).second) {
            noundef_undo.push_back(sw->getCondition());
          }
        }

        // 1. Exact finite-boolean cone implications (covers switches including default/multi-case
        //    destinations as well as arbitrary boolean-cone conditional branches).
        const CachedTermImps& ci = get_term_imps(pred);
        if (ci.imps.is_proven() && ci.cone_undef_exclusive) {
          if (auto bit = ci.succ_bucket.find(BB); bit != ci.succ_bucket.end() && bit->second < ci.imps.buckets.size()) {
            const BooleanConeBucket& bkt = ci.imps.buckets[bit->second];
            if (bkt.reachable) {
              for (const auto& [cv, ap] : bkt.implied_consts) {
                auto* mv = const_cast<llvm::Value*>(cv);
                bind_into(env, mv, ap, undo);
                if (ap.getBitWidth() == 1) {
                  record_bool(env, mv, ap.isOne(), undo);
                }
                if (ci.strict_deps.contains(cv) || llvm::isGuaranteedNotToBePoison(cv, nullptr, pred_term, &DT)) {
                  bind_into(strict_env, mv, ap, strict_undo);
                  if (ap.getBitWidth() == 1) {
                    record_bool(strict_env, mv, ap.isOne(), strict_undo);
                  }
                }
              }
              if (ci.imps.has_truth_table && ci.imps.leaf_keys.size() >= 2 && tt_scopes.size() < kMaxTtScopes) {
                const uint32_t k = static_cast<uint32_t>(ci.imps.leaf_keys.size());
                const uint32_t num_rows = uint32_t{1} << k;
                const uint16_t full_mask = static_cast<uint16_t>((uint32_t{1} << num_rows) - 1u);
                const uint16_t mask = static_cast<uint16_t>(bkt.active_row_mask & full_mask);
                const unsigned active_rows = std::popcount(mask);
                if (active_rows >= 2u && active_rows < num_rows) {
                  tt_scopes.push_back({&ci.imps.leaf_keys, &ci.imps.leaf_nodes, &ci.strict_deps, mask});
                  pushed_tt = true;
                }
              }
            }
          }
        }

        // 2. Direct single-edge equality bindings for non-boolean-cone branches/switches.
        llvm::BasicBlockEdge edge(pred, BB);
        if (bcp_is_single_edge(edge)) {
          if (auto* br = llvm::dyn_cast<llvm::BranchInst>(pred_term);
              br && br->isConditional() && !llvm::isa<llvm::Constant>(br->getCondition())) {
            record_bool(env, br->getCondition(), BB == br->getSuccessor(0), undo);
            record_bool(strict_env, br->getCondition(), BB == br->getSuccessor(0), strict_undo);
          } else if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(pred_term);
                     sw && sw->getCondition()->getType()->isIntegerTy() &&
                     !llvm::isa<llvm::Constant>(sw->getCondition()) && sw->getDefaultDest() != BB) {
            for (const auto& swc : sw->cases()) {
              if (swc.getCaseSuccessor() == BB) {
                bind_into(env, sw->getCondition(), swc.getCaseValue()->getValue(), undo);
                bind_into(strict_env, sw->getCondition(), swc.getCaseValue()->getValue(), strict_undo);
                if (sw->getCondition()->getType()->isIntegerTy(1)) {
                  record_bool(env, sw->getCondition(), swc.getCaseValue()->isOne(), undo);
                  record_bool(strict_env, sw->getCondition(), swc.getCaseValue()->isOne(), strict_undo);
                }
                break;
              }
            }
          }
        }
      }

      if (!env.empty() || !tt_scopes.empty()) {
        llvm::DenseMap<llvm::Value*, llvm::Value*> bb_cache;
        llvm::DenseMap<llvm::Value*, llvm::Value*> bb_cache_nonpoison;
        for (llvm::Instruction& I : *BB) {
          if (llvm::isa<llvm::PHINode>(&I)) continue;
          const bool forbid_poison_rewrite = llvm::isa<llvm::FreezeInst>(&I) || freeze_cone.contains(&I);
          const auto& active_env = forbid_poison_rewrite ? strict_env : env;
          if (!active_env.empty()) {
            auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
            auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
            for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
              if (sw_inst && oi >= 1) continue;
              if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
                continue;
              }
              llvm::Value* op = I.getOperand(oi);
              if (!op || llvm::isa<llvm::Constant>(op)) continue;

              if (op->getType()->isIntegerTy()) {
                if (op->getType()->getIntegerBitWidth() > 128) continue;
                auto& active_cache = forbid_poison_rewrite ? bb_cache_nonpoison : bb_cache;
                llvm::Value* repl = nullptr;
                if (auto it = active_cache.find(op); it != active_cache.end()) {
                  repl = it->second;
                } else {
                  repl = try_simplify_under_env(op, active_env, /*allow_poison=*/!forbid_poison_rewrite);
                  active_cache.try_emplace(op, repl);
                }
                if (repl && repl != op &&
                    is_undef_sound_for_cone(op, &I, oi, active_env, DT, &known_noundef, &cfg_reach)) {
                  I.setOperand(oi, repl);
                  ++changes;
                }
              } else if (llvm::isa<llvm::SelectInst>(op)) {
                llvm::Value* repl =
                    unwind_non_int_select_under_env(op, &I, active_env, DT, /*allow_poison=*/!forbid_poison_rewrite);
                if (repl && repl != op &&
                    is_undef_sound_for_cone(op, &I, oi, active_env, DT, &known_noundef, &cfg_reach)) {
                  I.setOperand(oi, repl);
                  ++changes;
                }
              }
            }
          }
          if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getCondition())) {
              sel->replaceAllUsesWith(ci->isOne() ? sel->getTrueValue() : sel->getFalseValue());
              mark_dead(sel);
              ++changes;
              continue;
            }
          }

          // Truth-table-restricted entailment for downstream `ICmpInst` and `TruncInst(..., i1)`.
          if (!tt_scopes.empty() && !I.use_empty() && I.getType()->isIntegerTy(1) &&
              (llvm::isa<llvm::ICmpInst>(&I) || llvm::isa<llvm::TruncInst>(&I))) {
            for (auto sit = tt_scopes.rbegin(); sit != tt_scopes.rend(); ++sit) {
              RestrictedConeEval ev = eval_boolean_cone_on_mask(&I, *sit->leaf_keys, sit->active_row_mask, &DT);
              if (!ev.constant || ev.constant->getBitWidth() != 1) continue;
              if (!is_cone_undef_exclusive(&I, &I, ev.leaf_nodes, *sit->leaf_keys, ev.internal_insts, DT,
                                           sit->pred_leaf_nodes)) {
                continue;
              }
              if (forbid_poison_rewrite) {
                bool poison_safe = true;
                for (const auto& [lv, _] : ev.leaf_nodes) {
                  if (!sit->strict_deps->contains(lv) && !llvm::isGuaranteedNotToBePoison(lv, nullptr, &I, &DT)) {
                    poison_safe = false;
                    break;
                  }
                }
                if (!poison_safe) continue;
              }
              I.replaceAllUsesWith(llvm::ConstantInt::get(I.getType(), *ev.constant));
              mark_dead(&I);
              ++changes;
              break;
            }
          }
        }
      }
    }

    if (frame.child_it != frame.node->end()) {
      const llvm::DomTreeNode* child = *frame.child_it++;
      workstack.emplace_back(child);
      continue;
    }

    if (frame.pushed_tt) {
      tt_scopes.pop_back();
    }
    for (const llvm::Value* v : frame.noundef_undo) {
      known_noundef.erase(v);
    }
    for (auto it = frame.strict_undo.rbegin(); it != frame.strict_undo.rend(); ++it) {
      if (it->prev) {
        strict_env[it->key] = *it->prev;
      } else {
        strict_env.erase(it->key);
      }
    }
    for (auto it = frame.undo.rbegin(); it != frame.undo.rend(); ++it) {
      if (it->prev) {
        env[it->key] = *it->prev;
      } else {
        env.erase(it->key);
      }
    }
    workstack.pop_back();
  }
  for (auto it = dead_insts.rbegin(); it != dead_insts.rend(); ++it) {
    if ((*it)->use_empty()) {
      (*it)->eraseFromParent();
    }
  }
  return changes;
}

// Specializes `PHINode` incoming values along single-edge conditional branches (`br i1 %cond`)
// using the branch arm's implied equality/boolean-cone environment, covering both 1-block
// self-loop backedges and multi-predecessor merge edges while checking SSA dominance at
// `Pred->getTerminator()`, `undef` cone exclusivity, and `freeze_cone` poison safety.
uint32_t specialize_cond_branch_phi_edges(llvm::Function& F, const llvm::DominatorTree& DT,
                                          const llvm::DataLayout& dl) {
  if (F.empty()) return 0;
  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  uint32_t changes = 0;

  for (llvm::BasicBlock& Pred : F) {
    if (!DT.isReachableFromEntry(&Pred)) continue;
    auto* br = llvm::dyn_cast<llvm::BranchInst>(Pred.getTerminator());
    if (!br || !br->isConditional()) continue;
    llvm::BasicBlock* t_succ = br->getSuccessor(0);
    llvm::BasicBlock* f_succ = br->getSuccessor(1);
    if (t_succ == f_succ) continue;
    llvm::Value* cond = br->getCondition();
    if (!cond || llvm::isa<llvm::Constant>(cond) || !cond->getType()->isIntegerTy(1)) continue;

    const bool t_has_phis = !t_succ->phis().empty();
    const bool f_has_phis = !f_succ->phis().empty();
    if (!t_has_phis && !f_has_phis) continue;

    BooleanConeImplications imps = analyze_boolean_cone_implications(
        cond, 2, [](const llvm::APInt& out_v) -> int32_t { return out_v.isOne() ? 1 : 0; }, /*max_leaves=*/12, &DT);
    const bool imps_undef_safe = imps.is_proven() && is_term_cone_undef_safe(cond, br, imps, DT);
    const llvm::DenseSet<const llvm::Value*> strict_deps =
        imps_undef_safe ? collect_strict_poison_deps(cond) : llvm::DenseSet<const llvm::Value*>{};

    const std::pair<llvm::BasicBlock*, bool> arms[2] = {{t_succ, true}, {f_succ, false}};
    for (const auto& [succ, branch_val] : arms) {
      if (succ->phis().empty()) continue;
      if (!bcp_is_single_edge(llvm::BasicBlockEdge(&Pred, succ))) continue;

      llvm::DenseMap<llvm::Value*, llvm::APInt> edge_env;
      llvm::DenseMap<llvm::Value*, llvm::APInt> strict_edge_env;
      llvm::DenseSet<const llvm::Value*> edge_noundef;
      collect_edge_guaranteed_noundef(cond, edge_noundef);
      constexpr size_t kMaxEdgeBindings = 32;
      auto make_binder = [](llvm::DenseMap<llvm::Value*, llvm::APInt>& target) {
        return [&target](llvm::Value* v, const llvm::APInt& val) {
          if (!v || llvm::isa<llvm::Constant>(v) || !v->getType()->isIntegerTy()) return;
          if (v->getType()->getIntegerBitWidth() != val.getBitWidth()) return;
          if (target.size() >= kMaxEdgeBindings && !target.contains(v)) return;
          target.try_emplace(v, val);
        };
      };
      auto bind_edge = make_binder(edge_env);
      auto bind_strict = make_binder(strict_edge_env);

      if (imps_undef_safe && imps.buckets.size() == 2) {
        const BooleanConeBucket& bkt = imps.buckets[branch_val ? 1 : 0];
        if (bkt.reachable) {
          for (const auto& [cv, ap] : bkt.implied_consts) {
            auto* mv = const_cast<llvm::Value*>(cv);
            bind_edge(mv, ap);
            if (ap.getBitWidth() == 1) {
              extract_implied_equalities(mv, ap.isOne(), dl, bind_edge, /*allow_compound=*/false);
            }
            if (strict_deps.contains(cv) || llvm::isGuaranteedNotToBePoison(cv, nullptr, br, &DT)) {
              bind_strict(mv, ap);
              if (ap.getBitWidth() == 1) {
                extract_implied_equalities(mv, ap.isOne(), dl, bind_strict, /*allow_compound=*/false);
              }
            }
          }
        }
      }
      extract_implied_equalities(cond, branch_val, dl, bind_edge, /*allow_compound=*/false);
      extract_implied_equalities(cond, branch_val, dl, bind_strict, /*allow_compound=*/false);
      if (edge_env.empty()) continue;

      for (llvm::PHINode& phi : succ->phis()) {
        int idx = phi.getBasicBlockIndex(&Pred);
        if (idx < 0) continue;
        const unsigned inc_idx = static_cast<unsigned>(idx);
        const unsigned op_idx = llvm::PHINode::getOperandNumForIncomingValue(inc_idx);
        llvm::Value* inc = phi.getIncomingValue(inc_idx);
        if (!inc || inc == &phi || llvm::isa<llvm::Constant>(inc)) continue;

        const bool forbid_poison = freeze_cone.contains(&phi);
        const auto& active_env = forbid_poison ? strict_edge_env : edge_env;
        if (active_env.empty()) continue;

        llvm::Value* repl = nullptr;
        if (inc->getType()->isIntegerTy() && inc->getType()->getIntegerBitWidth() <= 128) {
          repl = try_simplify_under_env(inc, active_env, /*allow_poison=*/!forbid_poison);
        } else if (llvm::isa<llvm::SelectInst>(inc)) {
          repl = unwind_non_int_select_under_env(inc, br, active_env, DT, /*allow_poison=*/!forbid_poison);
        }
        if (!repl || repl == inc) continue;
        if (!is_undef_sound_for_cone(inc, &phi, op_idx, active_env, DT, &edge_noundef)) continue;
        if (auto* ri = llvm::dyn_cast<llvm::Instruction>(repl); ri && !DT.dominates(ri, br)) continue;

        phi.setIncomingValue(inc_idx, repl);
        ++changes;
      }
    }
  }
  return changes;
}

// Collapse correlated boolean logic under implied equalities (including `(x == C) && (f(x) == f(C))`
// and `(x != C) || (f(x) != f(C))`) across `and`/`or` on `i1`, widened `and`/`or` on `zext i1`, and
// poison-safe logical `select` forms (`select a, b, false` / `select a, true, b`), preserving strict
// `undef`, `poison`, and `freeze_cone` soundness.
uint32_t fold_implied_eq_logic(llvm::Function& F, const llvm::DominatorTree& DT, const llvm::DataLayout& dl,
                               const llvm::DenseSet<const llvm::Value*>& freeze_cone) {
  uint32_t changes = 0;
  llvm::SmallVector<llvm::Instruction*, 16> dead;
  llvm::DenseSet<const llvm::Instruction*> dead_set;
  auto mark_dead = [&](llvm::Instruction* inst) {
    if (dead_set.insert(inst).second) dead.push_back(inst);
  };

  auto match_eq_or_ne_const = [](llvm::Value* v, bool want_eq) -> bool {
    auto* ic = llvm::dyn_cast_or_null<llvm::ICmpInst>(v);
    if (!ic) return false;
    const auto want_pred = want_eq ? llvm::ICmpInst::ICMP_EQ : llvm::ICmpInst::ICMP_NE;
    if (ic->getPredicate() != want_pred || !ic->getOperand(0)->getType()->isIntegerTy()) return false;
    if (ic->getOperand(0)->getType()->getIntegerBitWidth() > 64) return false;
    const bool op0_c = llvm::isa<llvm::ConstantInt>(ic->getOperand(0));
    const bool op1_c = llvm::isa<llvm::ConstantInt>(ic->getOperand(1));
    return (op0_c != op1_c) &&
           !(op0_c ? llvm::isa<llvm::Constant>(ic->getOperand(1)) : llvm::isa<llvm::Constant>(ic->getOperand(0)));
  };

  for (auto& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (I.use_empty()) continue;
      const bool forbid_poison = freeze_cone.contains(&I);

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          bo && (bo->getOpcode() == llvm::Instruction::And || bo->getOpcode() == llvm::Instruction::Or)) {
        const bool is_and = (bo->getOpcode() == llvm::Instruction::And);
        const bool is_disjoint = !is_and && llvm::isa<llvm::PossiblyDisjointInst>(bo) &&
                                 llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint();
        if (forbid_poison && is_disjoint) continue;

        if (bo->getType()->isIntegerTy(1)) {
          for (unsigned side = 0; side < 2; ++side) {
            llvm::Value* guard = bo->getOperand(side);
            llvm::Value* other = bo->getOperand(1 - side);
            if (llvm::isa<llvm::Constant>(guard) || llvm::isa<llvm::Constant>(other)) continue;
            llvm::DenseMap<llvm::Value*, llvm::APInt> eq_env;
            extract_compound_equalities_map(guard, /*want_true=*/is_and, dl, eq_env);
            if (eq_env.empty()) continue;
            bool ev_poison = false;
            bool ev_is_poison = false;
            auto ev = passes::try_eval_under_env(other, eq_env, &ev_poison, &ev_is_poison);
            if (!ev || ev_is_poison) continue;
            if (!is_undef_sound_for_cone(other, bo, 1 - side, eq_env, DT)) continue;

            const bool collapses_to_guard = is_and ? ev->isOne() : ev->isZero();
            const bool is_implied_cmp_pair = collapses_to_guard && !ev_poison && match_eq_or_ne_const(guard, is_and) &&
                                             match_eq_or_ne_const(other, is_and);
            if (forbid_poison && !is_implied_cmp_pair) {
              if (ev_poison || !llvm::isGuaranteedNotToBePoison(other, nullptr, bo, &DT)) continue;
              if (!collapses_to_guard && !llvm::isGuaranteedNotToBePoison(guard, nullptr, bo, &DT)) continue;
            }
            llvm::Value* repl = collapses_to_guard ? guard
                                                   : (is_and ? llvm::ConstantInt::getFalse(bo->getType())
                                                             : llvm::ConstantInt::getTrue(bo->getType()));
            if (collapses_to_guard && !is_implied_cmp_pair &&
                !can_replace_inst_with_undef_risk(bo, llvm::isGuaranteedNotToBeUndef(guard, nullptr, bo, &DT), DT)) {
              continue;
            }
            bo->replaceAllUsesWith(repl);
            mark_dead(bo);
            ++changes;
            break;
          }
        } else if (bo->getType()->isIntegerTy() && bo->getType()->getIntegerBitWidth() > 1) {
          auto* z0 = llvm::dyn_cast<llvm::ZExtInst>(bo->getOperand(0));
          auto* z1 = llvm::dyn_cast<llvm::ZExtInst>(bo->getOperand(1));
          if (z0 && z1 && z0->getSrcTy()->isIntegerTy(1) && z1->getSrcTy()->isIntegerTy(1) && !z0->hasNonNeg() &&
              !z1->hasNonNeg()) {
            llvm::ZExtInst* zs[2] = {z0, z1};
            for (unsigned side = 0; side < 2; ++side) {
              llvm::ZExtInst* guard_z = zs[side];
              llvm::ZExtInst* other_z = zs[1 - side];
              llvm::Value* guard_b = guard_z->getOperand(0);
              llvm::Value* other_b = other_z->getOperand(0);
              if (llvm::isa<llvm::Constant>(guard_b) || llvm::isa<llvm::Constant>(other_b)) continue;
              llvm::DenseMap<llvm::Value*, llvm::APInt> eq_env;
              extract_compound_equalities_map(guard_b, /*want_true=*/is_and, dl, eq_env);
              if (eq_env.empty()) continue;
              bool ev_poison = false;
              bool ev_is_poison = false;
              auto ev = passes::try_eval_under_env(other_b, eq_env, &ev_poison, &ev_is_poison);
              if (!ev || ev_is_poison) continue;
              if (!is_undef_sound_for_cone(other_z, bo, 1 - side, eq_env, DT)) continue;

              const bool collapses_to_guard = is_and ? ev->isOne() : ev->isZero();
              const bool is_implied_cmp_pair = collapses_to_guard && !ev_poison &&
                                               match_eq_or_ne_const(guard_b, is_and) &&
                                               match_eq_or_ne_const(other_b, is_and);
              if (forbid_poison && !is_implied_cmp_pair) {
                if (ev_poison || !llvm::isGuaranteedNotToBePoison(other_z, nullptr, bo, &DT)) continue;
                if (!collapses_to_guard && !llvm::isGuaranteedNotToBePoison(guard_z, nullptr, bo, &DT)) continue;
              }
              llvm::Value* repl = collapses_to_guard ? static_cast<llvm::Value*>(guard_z)
                                                     : llvm::ConstantInt::get(bo->getType(), is_and ? 0 : 1);
              if (collapses_to_guard && !is_implied_cmp_pair &&
                  !can_replace_inst_with_undef_risk(bo, llvm::isGuaranteedNotToBeUndef(guard_z, nullptr, bo, &DT),
                                                    DT)) {
                continue;
              }
              bo->replaceAllUsesWith(repl);
              mark_dead(bo);
              ++changes;
              break;
            }
          }
        }
        continue;
      }

      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I); sel && sel->getType()->isIntegerTy(1) &&
                                                            sel->getCondition()->getType()->isIntegerTy(1) &&
                                                            !llvm::isa<llvm::Constant>(sel->getCondition())) {
        const auto* t_ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
        const auto* f_ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
        const bool is_log_and = (f_ci && f_ci->isZero() && !llvm::isa<llvm::Constant>(sel->getTrueValue()));
        const bool is_log_or = (t_ci && t_ci->isOne() && !llvm::isa<llvm::Constant>(sel->getFalseValue()));
        if (!is_log_and && !is_log_or) continue;

        llvm::Value* a = sel->getCondition();
        llvm::Value* b = is_log_and ? sel->getTrueValue() : sel->getFalseValue();
        const unsigned b_op_idx = is_log_and ? 1u : 2u;
        bool folded_logical = false;

        // Side 0: `guard = a` (the select condition), evaluate arm `b`.
        {
          llvm::DenseMap<llvm::Value*, llvm::APInt> eq_env;
          extract_compound_equalities_map(a, /*want_true=*/is_log_and, dl, eq_env);
          if (!eq_env.empty()) {
            bool ev_poison = false;
            bool ev_is_poison = false;
            if (auto ev = passes::try_eval_under_env(b, eq_env, &ev_poison, &ev_is_poison);
                ev && !ev_is_poison && is_undef_sound_for_cone(b, sel, b_op_idx, eq_env, DT)) {
              const bool collapses_to_a = is_log_and ? ev->isOne() : ev->isZero();
              bool ok = true;
              if (collapses_to_a && !llvm::isGuaranteedNotToBeUndef(a, nullptr, sel, &DT) &&
                  !passes::is_provably_not_undef_or_poison(a, sel, DT)) {
                ok = false;
              }
              if (ok && forbid_poison) {
                if (ev_poison) ok = false;
                if (!collapses_to_a && !llvm::isGuaranteedNotToBePoison(a, nullptr, sel, &DT)) ok = false;
              }
              if (ok) {
                llvm::Value* repl = collapses_to_a ? a
                                                   : (is_log_and ? llvm::ConstantInt::getFalse(sel->getType())
                                                                 : llvm::ConstantInt::getTrue(sel->getType()));
                sel->replaceAllUsesWith(repl);
                mark_dead(sel);
                ++changes;
                folded_logical = true;
              }
            }
          }
        }

        // Side 1: `guard = b` (the select arm), evaluate condition `a`.
        // Replacing a short-circuit `select` with its arm `b` requires proving `b` cannot introduce
        // `undef` or `poison` that `a` would have masked (e.g. when `a` contains `freeze`).
        if (!folded_logical) {
          llvm::DenseMap<llvm::Value*, llvm::APInt> eq_env;
          extract_compound_equalities_map(b, /*want_true=*/is_log_and, dl, eq_env);
          if (!eq_env.empty()) {
            bool ev_poison = false;
            bool ev_is_poison = false;
            if (auto ev = passes::try_eval_under_env(a, eq_env, &ev_poison, &ev_is_poison);
                ev && !ev_is_poison && is_undef_sound_for_cone(a, sel, /*user_op_idx=*/0u, eq_env, DT)) {
              const bool collapses_to_b = is_log_and ? ev->isOne() : ev->isZero();
              bool ok = true;
              if (collapses_to_b) {
                const bool b_defined = passes::is_provably_not_undef_or_poison(b, sel, DT);
                if (!b_defined) {
                  if (!llvm::isGuaranteedNotToBeUndef(b, nullptr, sel, &DT)) {
                    ok = false;
                  }
                  if (ok && !llvm::isGuaranteedNotToBePoison(b, nullptr, sel, &DT) && !llvm::impliesPoison(b, a)) {
                    ok = false;
                  }
                }
                if (ok && forbid_poison &&
                    (ev_poison || (!b_defined && !llvm::isGuaranteedNotToBePoison(a, nullptr, sel, &DT)))) {
                  ok = false;
                }
              } else if (forbid_poison) {
                if (ev_poison || !llvm::isGuaranteedNotToBePoison(a, nullptr, sel, &DT) ||
                    !llvm::isGuaranteedNotToBePoison(b, nullptr, sel, &DT)) {
                  ok = false;
                }
              }
              if (ok) {
                llvm::Value* repl = collapses_to_b ? b
                                                   : (is_log_and ? llvm::ConstantInt::getFalse(sel->getType())
                                                                 : llvm::ConstantInt::getTrue(sel->getType()));
                sel->replaceAllUsesWith(repl);
                mark_dead(sel);
                ++changes;
              }
            }
          }
        }
      }
    }
  }
  for (auto it = dead.rbegin(); it != dead.rend(); ++it) {
    if ((*it)->use_empty()) (*it)->eraseFromParent();
  }
  return changes;
}

// Fold `SelectInst` arms under equalities implied by the select condition:
// - trivial identical-arm elimination
// - full constant evaluation & zero-cost algebraic/select unwinding
// - bounded recursive partial folding (depth <= 4 across `add`/`sub`/`xor`, pure `fshl`/`fshr`
//   with constant shift, and depth 1 for `or`/`and`), unwinding nested correlated `SelectInst`s
//   and constructing fresh flag-free ops at `sel` without mutating shared instructions in-place.
uint32_t fold_select_arms_under_cond_eqs(llvm::Function& F, const llvm::DominatorTree& DT, const llvm::DataLayout& dl,
                                         const llvm::DenseSet<const llvm::Value*>& freeze_cone) {
  uint32_t changes = 0;
  llvm::SmallVector<llvm::Instruction*, 16> dead;
  llvm::DenseSet<const llvm::Instruction*> dead_set;
  auto mark_dead = [&](llvm::Instruction* inst) {
    if (dead_set.insert(inst).second) dead.push_back(inst);
  };

  struct PartialPlanNode {
    llvm::Value* leaf = nullptr;
    bool changed = false;
    bool has_undef_val_leaf = false;
    bool has_maybe_undef_leaf = false;
    bool used_sel_or_rot = false;
    llvm::Instruction::BinaryOps opc = llvm::Instruction::Add;
    llvm::Intrinsic::ID intr_id = llvm::Intrinsic::not_intrinsic;
    llvm::Value* intr_amt = nullptr;
    int lhs_idx = -1;
    int rhs_idx = -1;
  };

  for (auto& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (I.use_empty()) continue;
      auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!sel || !sel->getCondition()->getType()->isIntegerTy(1)) continue;
      const bool forbid_poison = freeze_cone.contains(sel);

      if (sel->getTrueValue() == sel->getFalseValue() &&
          (!forbid_poison || llvm::isGuaranteedNotToBePoison(sel->getCondition(), nullptr, sel, &DT))) {
        sel->replaceAllUsesWith(sel->getTrueValue());
        mark_dead(sel);
        ++changes;
        continue;
      }

      if (!sel->getType()->isIntegerTy() || sel->getType()->getIntegerBitWidth() > ir::kMaxFiniteEvalBits) continue;
      if (llvm::isa<llvm::Constant>(sel->getCondition())) continue;

      auto simplify_select_arm = [&](bool is_true_arm) {
        const unsigned arm_op_idx = is_true_arm ? 1u : 2u;
        llvm::Value* arm = is_true_arm ? sel->getTrueValue() : sel->getFalseValue();
        if (!arm || llvm::isa<llvm::Constant>(arm)) return;

        llvm::DenseMap<llvm::Value*, llvm::APInt> eq_env;
        extract_compound_equalities_map(sel->getCondition(), is_true_arm, dl, eq_env);
        if (eq_env.empty()) return;

        // (a) Full constant fold or zero-cost algebraic/select unwind.
        if (llvm::Value* simp = try_simplify_under_env(arm, eq_env, /*allow_poison=*/!forbid_poison);
            simp && simp != arm && is_undef_sound_for_cone(arm, sel, arm_op_idx, eq_env, DT)) {
          if (auto* si = llvm::dyn_cast<llvm::Instruction>(simp); !si || DT.dominates(si, sel)) {
            if (is_true_arm) {
              sel->setTrueValue(simp);
            } else {
              sel->setFalseValue(simp);
            }
            ++changes;
            return;
          }
        }

        // (b) Bounded recursive partial arm folding (depth <= 4 across `add`/`sub`/`xor`,
        //     pure `fshl`/`fshr` with constant shift, and top-level `or`/`and`), unwinding
        //     nested correlated `SelectInst`s and emitting fresh flag-free ops at `sel`.
        const unsigned bw = sel->getType()->getIntegerBitWidth();
        if (bw <= 1) return;

        bool all_env_noundef = true;
        for (const auto& [k, _] : eq_env) {
          if (!passes::is_provably_not_undef_or_poison(k, sel, DT)) {
            all_env_noundef = false;
            break;
          }
        }
        bool sel_cond_flipped = false;
        llvm::Value* sel_base_cond = ir::strip_bool_nots(sel->getCondition(), sel_cond_flipped);
        auto single_user_is = [](const llvm::Value* v, const llvm::Instruction* usr) {
          for (const llvm::User* u : v->users()) {
            if (u != usr) return false;
          }
          return true;
        };

        llvm::SmallVector<PartialPlanNode, 16> nodes;
        std::function<int(llvm::Value*, unsigned, bool, llvm::Instruction*, unsigned, bool)> plan_partial =
            [&](llvm::Value* v, unsigned depth, bool chain_excl, llvm::Instruction* parent_inst, unsigned parent_op_idx,
                bool same_arg_rot) -> int {
          auto push_leaf = [&](llvm::Value* lv, bool chg, bool sel_or_rot = false) -> int {
            const bool is_undef_val = !chg && lv && llvm::isa<llvm::UndefValue>(lv);
            const bool may_undef = !chg && lv && !llvm::isGuaranteedNotToBeUndef(lv, nullptr, sel, &DT);
            int idx = static_cast<int>(nodes.size());
            nodes.push_back(PartialPlanNode{lv, chg, is_undef_val, may_undef, sel_or_rot, llvm::Instruction::Add,
                                            llvm::Intrinsic::not_intrinsic, nullptr, -1, -1});
            return idx;
          };
          if (!v || llvm::isa<llvm::Constant>(v)) return push_leaf(v, false);
          const bool v_excl = chain_excl && (v->hasOneUse() || (same_arg_rot && single_user_is(v, parent_inst)));
          if (depth > 0) {
            bool may_p = false, is_p = false;
            if (auto ev = passes::try_eval_under_env(v, eq_env, &may_p, &is_p); ev && !may_p && !is_p) {
              if (all_env_noundef || (v_excl && is_undef_sound_for_cone(v, parent_inst, parent_op_idx, eq_env, DT))) {
                return push_leaf(llvm::ConstantInt::get(v->getType(), *ev), true);
              }
            }
            if (auto* sub_sel = llvm::dyn_cast<llvm::SelectInst>(v);
                sub_sel && sub_sel->getCondition()->getType()->isIntegerTy(1)) {
              bool c_may_p = false, c_is_p = false;
              if (auto cv = passes::try_eval_under_env(sub_sel->getCondition(), eq_env, &c_may_p, &c_is_p);
                  cv && !c_is_p) {
                bool sub_flipped = false;
                llvm::Value* sub_base = ir::strip_bool_nots(sub_sel->getCondition(), sub_flipped);
                const bool poison_ok =
                    !forbid_poison ||
                    (!c_may_p && (sub_base == sel_base_cond ||
                                  llvm::isGuaranteedNotToBePoison(sub_sel->getCondition(), nullptr, sel, &DT)));
                llvm::Value* chosen = cv->isOne() ? sub_sel->getTrueValue() : sub_sel->getFalseValue();
                const bool chosen_safe =
                    chosen && (v_excl || llvm::isGuaranteedNotToBeUndef(chosen, nullptr, sel, &DT));
                const bool undef_ok =
                    chosen_safe && (all_env_noundef || (v_excl && is_undef_sound_for_cone(sub_sel->getCondition(),
                                                                                          sub_sel, 0, eq_env, DT)));
                if (poison_ok && undef_ok) {
                  if (auto* ci = llvm::dyn_cast<llvm::Instruction>(chosen); !ci || DT.dominates(ci, sel)) {
                    return push_leaf(chosen, true, /*sel_or_rot=*/true);
                  }
                }
              }
            }
          }
          if (depth < 4) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getType() == sel->getType()) {
              const unsigned opc = bo->getOpcode();
              const bool allowed_op =
                  (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor) ||
                  (depth == 0 && (opc == llvm::Instruction::Or || opc == llvm::Instruction::And));
              if (allowed_op && (all_env_noundef || v_excl)) {
                const int li = plan_partial(bo->getOperand(0), depth + 1, v_excl, bo, 0, false);
                const int ri = plan_partial(bo->getOperand(1), depth + 1, v_excl, bo, 1, false);
                const bool sub_chg = nodes[li].changed || nodes[ri].changed;
                const bool sub_uval = nodes[li].has_undef_val_leaf || nodes[ri].has_undef_val_leaf;
                const bool sub_undef = nodes[li].has_maybe_undef_leaf || nodes[ri].has_maybe_undef_leaf;
                const bool sub_sr = nodes[li].used_sel_or_rot || nodes[ri].used_sel_or_rot;
                if (sub_chg && (v_excl || (!sub_uval && (!sub_sr || !sub_undef)))) {
                  int idx = static_cast<int>(nodes.size());
                  nodes.push_back(PartialPlanNode{nullptr, true, sub_uval, sub_undef, sub_sr, bo->getOpcode(),
                                                  llvm::Intrinsic::not_intrinsic, nullptr, li, ri});
                  return idx;
                }
              }
            } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v);
                       ii && ii->getType() == sel->getType() && ii->arg_size() == 3 &&
                       (ii->getIntrinsicID() == llvm::Intrinsic::fshl ||
                        ii->getIntrinsicID() == llvm::Intrinsic::fshr) &&
                       llvm::isa<llvm::ConstantInt>(ii->getArgOperand(2))) {
              if (all_env_noundef || v_excl) {
                const bool same_arg = (ii->getArgOperand(0) == ii->getArgOperand(1));
                const int li = plan_partial(ii->getArgOperand(0), depth + 1, v_excl, ii, 0, same_arg);
                const int ri = same_arg ? li : plan_partial(ii->getArgOperand(1), depth + 1, v_excl, ii, 1, false);
                const bool sub_chg = nodes[li].changed || nodes[ri].changed;
                const bool sub_uval = nodes[li].has_undef_val_leaf || nodes[ri].has_undef_val_leaf;
                const bool sub_undef = nodes[li].has_maybe_undef_leaf || nodes[ri].has_maybe_undef_leaf;
                if (sub_chg && (v_excl || !sub_undef)) {
                  int idx = static_cast<int>(nodes.size());
                  nodes.push_back(PartialPlanNode{nullptr, true, sub_uval, sub_undef, /*used_sel_or_rot=*/true,
                                                  llvm::Instruction::Add, ii->getIntrinsicID(), ii->getArgOperand(2),
                                                  li, ri});
                  return idx;
                }
              }
            }
          }
          return push_leaf(v, false);
        };

        const int root_idx = plan_partial(arm, 0, /*chain_excl=*/true, sel, arm_op_idx, false);
        if (!nodes[static_cast<size_t>(root_idx)].changed) return;

        llvm::IRBuilder<> B(sel);
        std::function<llvm::Value*(int)> materialize = [&](int idx) -> llvm::Value* {
          const PartialPlanNode& n = nodes[static_cast<size_t>(idx)];
          if (n.leaf) return n.leaf;
          llvm::Value* lv = materialize(n.lhs_idx);
          llvm::Value* rv = (n.rhs_idx == n.lhs_idx) ? lv : materialize(n.rhs_idx);
          if (n.intr_id != llvm::Intrinsic::not_intrinsic) {
            return B.CreateIntrinsic(sel->getType(), n.intr_id, {lv, rv, n.intr_amt}, nullptr, "bcp.part");
          }
          return B.CreateBinOp(n.opc, lv, rv, "bcp.part");
        };
        llvm::Value* new_arm = materialize(root_idx);
        if (!new_arm || new_arm == arm) return;

        if (is_true_arm) {
          sel->setTrueValue(new_arm);
        } else {
          sel->setFalseValue(new_arm);
        }
        if (auto* arm_i = llvm::dyn_cast<llvm::Instruction>(arm); arm_i && arm_i->use_empty()) {
          mark_dead(arm_i);
        }
        ++changes;
      };

      simplify_select_arm(/*is_true_arm=*/true);
      simplify_select_arm(/*is_true_arm=*/false);

      if (sel->getTrueValue() == sel->getFalseValue() &&
          (!forbid_poison || llvm::isGuaranteedNotToBePoison(sel->getCondition(), nullptr, sel, &DT))) {
        sel->replaceAllUsesWith(sel->getTrueValue());
        mark_dead(sel);
        ++changes;
      }
    }
  }
  for (auto it = dead.rbegin(); it != dead.rend(); ++it) {
    if ((*it)->use_empty()) (*it)->eraseFromParent();
  }
  return changes;
}

uint32_t fold_correlated_bool_ops(llvm::Function& F, const llvm::DominatorTree& DT, const llvm::DataLayout& dl) {
  if (F.empty()) return 0;
  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  uint32_t changes = fold_implied_eq_logic(F, DT, dl, freeze_cone);
  changes += fold_select_arms_under_cond_eqs(F, DT, dl, freeze_cone);
  return changes;
}

// Intra-block correlated constant evaluation driven by sibling constant-arm `SelectInst`s and
// 1-arm / 2-arm diamond `PHINode`s (plus compound implied equalities of their condition),
// simplifying downstream `SelectInst` arms, hoisting correlated 2-arm diamond pure slices into
// predecessors, and folding correlated `i1` `and`/`or`/logical-`select` ops under strict `undef`
// and `freeze_cone` guards.
uint32_t fold_correlated_selects_and_diamond_phis(llvm::Function& F, const llvm::DominatorTree& DT,
                                                  const llvm::DataLayout& dl) {
  if (F.empty()) return 0;
  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  uint32_t changes = 0;

  llvm::SmallVector<llvm::Instruction*, 16> dead;
  llvm::DenseSet<const llvm::Instruction*> dead_set;
  auto mark_dead = [&](llvm::Instruction* I) {
    if (dead_set.insert(I).second) dead.push_back(I);
  };

  struct CondEnvs {
    llvm::DenseMap<llvm::Value*, llvm::APInt> env_true;
    llvm::DenseMap<llvm::Value*, llvm::APInt> env_false;
    llvm::DenseSet<const llvm::Value*> noundef_true;
    llvm::DenseSet<const llvm::Value*> noundef_false;
    bool eq_merged = false;
    bool has_correlated_true = false;
    bool has_correlated_false = false;
  };

  for (llvm::BasicBlock& BB : F) {
    if (!DT.isReachableFromEntry(&BB) || BB.getFirstInsertionPt() == BB.end()) continue;

    llvm::DenseMap<llvm::Value*, CondEnvs> cond_map;
    llvm::DenseSet<const llvm::Value*> diamond_noundef;

    auto ensure_cond_envs = [&](llvm::Value* base_cond) -> CondEnvs& {
      CondEnvs& ce = cond_map[base_cond];
      if (!ce.eq_merged) {
        ce.eq_merged = true;
        extract_compound_equalities_map(base_cond, /*want_true=*/true, dl, ce.env_true);
        extract_compound_equalities_map(base_cond, /*want_true=*/false, dl, ce.env_false);
        ce.noundef_true.insert(base_cond);
        ce.noundef_false.insert(base_cond);
      }
      return ce;
    };

    // 1. Seed from 1-arm (`direct_p -> {BB, side_p}`) and 2-arm (`root_p -> {P0, P1} -> BB`)
    //    diamond PHIs.
    struct TwoArmDiamond {
      llvm::Value* base_c = nullptr;
      llvm::BasicBlock* p_true = nullptr;
      llvm::BasicBlock* p_false = nullptr;
    };
    std::optional<TwoArmDiamond> two_arm;
    {
      llvm::SmallVector<llvm::BasicBlock*, 4> preds;
      for (llvm::BasicBlock* P : llvm::predecessors(&BB)) {
        preds.push_back(P);
      }
      if (preds.size() == 2 && preds[0] != preds[1] && !BB.phis().empty()) {
        auto seed_diamond_phis = [&](llvm::Value* raw_cond, llvm::BasicBlock* p_raw_true, llvm::BasicBlock* p_raw_false,
                                     bool record_two_arm) {
          if (!raw_cond || llvm::isa<llvm::Constant>(raw_cond) || !raw_cond->getType()->isIntegerTy(1)) return;
          bool flipped = false;
          llvm::Value* base_c = ir::strip_bool_nots(raw_cond, flipped);
          if (!base_c || llvm::isa<llvm::Constant>(base_c) || !base_c->getType()->isIntegerTy(1)) return;
          if (base_c == raw_cond) diamond_noundef.insert(base_c);

          llvm::BasicBlock* p_base_true = flipped ? p_raw_false : p_raw_true;
          llvm::BasicBlock* p_base_false = flipped ? p_raw_true : p_raw_false;
          if (record_two_arm) {
            two_arm = TwoArmDiamond{base_c, p_base_true, p_base_false};
            ensure_cond_envs(base_c);
          }
          for (llvm::PHINode& phi : BB.phis()) {
            if (!phi.getType()->isIntegerTy() || phi.getType()->getIntegerBitWidth() > ir::kMaxFiniteEvalBits) {
              continue;
            }
            if (phi.getBasicBlockIndex(p_base_true) < 0 || phi.getBasicBlockIndex(p_base_false) < 0) continue;
            if (auto* tci = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValueForBlock(p_base_true))) {
              CondEnvs& ce = ensure_cond_envs(base_c);
              ce.env_true.try_emplace(&phi, tci->getValue());
              ce.noundef_true.insert(&phi);
              ce.has_correlated_true = true;
            }
            if (auto* fci = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValueForBlock(p_base_false))) {
              CondEnvs& ce = ensure_cond_envs(base_c);
              ce.env_false.try_emplace(&phi, fci->getValue());
              ce.noundef_false.insert(&phi);
              ce.has_correlated_false = true;
            }
          }
        };

        auto try_one_arm = [&](llvm::BasicBlock* direct_p, llvm::BasicBlock* side_p) -> bool {
          if (!DT.isReachableFromEntry(direct_p) || !DT.isReachableFromEntry(side_p)) return false;
          if (side_p == &BB || side_p->getSinglePredecessor() != direct_p) return false;
          auto* sbr = llvm::dyn_cast<llvm::BranchInst>(side_p->getTerminator());
          if (!sbr || !sbr->isUnconditional() || sbr->getSuccessor(0) != &BB) return false;
          auto* dbr = llvm::dyn_cast<llvm::BranchInst>(direct_p->getTerminator());
          if (!dbr || !dbr->isConditional()) return false;
          llvm::BasicBlock* s0 = dbr->getSuccessor(0);
          llvm::BasicBlock* s1 = dbr->getSuccessor(1);
          if (s0 == s1) return false;
          if (!((s0 == &BB && s1 == side_p) || (s1 == &BB && s0 == side_p))) return false;
          seed_diamond_phis(dbr->getCondition(), (s0 == &BB) ? direct_p : side_p, (s0 == &BB) ? side_p : direct_p,
                            /*record_two_arm=*/false);
          return true;
        };
        if (!try_one_arm(preds[0], preds[1]) && !try_one_arm(preds[1], preds[0])) {
          llvm::BasicBlock* p0 = preds[0];
          llvm::BasicBlock* p1 = preds[1];
          llvm::BasicBlock* root_p = p0->getSinglePredecessor();
          if (root_p && p1->getSinglePredecessor() == root_p && p0 != &BB && p1 != &BB &&
              DT.isReachableFromEntry(root_p)) {
            auto* b0 = llvm::dyn_cast<llvm::BranchInst>(p0->getTerminator());
            auto* b1 = llvm::dyn_cast<llvm::BranchInst>(p1->getTerminator());
            auto* rbr = llvm::dyn_cast<llvm::BranchInst>(root_p->getTerminator());
            if (b0 && b0->isUnconditional() && b0->getSuccessor(0) == &BB && b1 && b1->isUnconditional() &&
                b1->getSuccessor(0) == &BB && rbr && rbr->isConditional()) {
              llvm::BasicBlock* s0 = rbr->getSuccessor(0);
              llvm::BasicBlock* s1 = rbr->getSuccessor(1);
              if ((s0 == p0 && s1 == p1) || (s0 == p1 && s1 == p0)) {
                seed_diamond_phis(rbr->getCondition(), s0, s1, /*record_two_arm=*/true);
              }
            }
          }
        }
      }
    }

    auto is_cond_safe_at = [&](llvm::Value* base_c, const llvm::Instruction* ctx_inst) -> bool {
      return diamond_noundef.contains(base_c) ||
             llvm::isGuaranteedNotToBeUndefOrPoison(base_c, /*AC=*/nullptr, ctx_inst, &DT);
    };

    auto try_hoist_two_arm_select = [&](llvm::SelectInst* sel, bool forbid_poison) -> bool {
      if (!two_arm || !sel->getType()->isIntegerTy() || sel->getType()->getIntegerBitWidth() > ir::kMaxFiniteEvalBits) {
        return false;
      }
      if (!is_cond_safe_at(two_arm->base_c, sel)) return false;
      auto cit = cond_map.find(two_arm->base_c);
      if (cit == cond_map.end()) return false;
      const CondEnvs& ce = cit->second;

      bool mp_t = false, ip_t = false, mp_f = false, ip_f = false;
      auto ct = passes::try_eval_under_env(sel->getCondition(), ce.env_true, &mp_t, &ip_t);
      auto cf = passes::try_eval_under_env(sel->getCondition(), ce.env_false, &mp_f, &ip_f);
      if (!ct || !cf || ip_t || ip_f || *ct == *cf) return false;
      if (forbid_poison && (mp_t || mp_f || !llvm::isGuaranteedNotToBePoison(sel->getCondition(), nullptr, sel, &DT))) {
        return false;
      }
      if (!is_undef_sound_for_cone(sel->getCondition(), sel, 0, ce.env_true, DT, &ce.noundef_true) ||
          !is_undef_sound_for_cone(sel->getCondition(), sel, 0, ce.env_false, DT, &ce.noundef_false)) {
        return false;
      }

      llvm::Value* arm_t = ct->isOne() ? sel->getTrueValue() : sel->getFalseValue();
      llvm::Value* arm_f = cf->isOne() ? sel->getTrueValue() : sel->getFalseValue();
      auto is_hoistable_op = [](const llvm::Instruction* I) -> bool {
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
          const unsigned opc = bo->getOpcode();
          return opc != llvm::Instruction::SDiv && opc != llvm::Instruction::UDiv && opc != llvm::Instruction::SRem &&
                 opc != llvm::Instruction::URem;
        }
        if (auto* ci = llvm::dyn_cast<llvm::CastInst>(I)) {
          return ci->getSrcTy()->isIntegerTy() && ci->getDestTy()->isIntegerTy();
        }
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(I)) {
          return ic->getOperand(0)->getType()->isIntegerTy();
        }
        if (auto* si = llvm::dyn_cast<llvm::SelectInst>(I)) {
          return si->getType()->isIntegerTy() && si->getCondition()->getType()->isIntegerTy(1);
        }
        if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(I)) {
          const auto id = ii->getIntrinsicID();
          return id == llvm::Intrinsic::fshl || id == llvm::Intrinsic::fshr || id == llvm::Intrinsic::bswap ||
                 id == llvm::Intrinsic::bitreverse || id == llvm::Intrinsic::ctpop;
        }
        return false;
      };

      constexpr size_t kMaxHoistSlice = 32;
      auto collect_slice = [&](llvm::Value* root, llvm::BasicBlock* dst_pred,
                               llvm::SmallVectorImpl<llvm::Instruction*>& order, bool& uses_bb_phi) -> bool {
        llvm::DenseSet<llvm::Instruction*> visited;
        llvm::SmallVector<llvm::Instruction*, 16> stk;
        if (auto* ri = llvm::dyn_cast<llvm::Instruction>(root)) {
          if (ri->getParent() == &BB) {
            stk.push_back(ri);
          } else if (!DT.dominates(ri, dst_pred->getTerminator())) {
            return false;
          }
        }
        while (!stk.empty()) {
          llvm::Instruction* cur = stk.pop_back_val();
          if (!visited.insert(cur).second) continue;
          if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
            if (phi->getBasicBlockIndex(dst_pred) < 0) return false;
            uses_bb_phi = true;
            continue;
          }
          if (!is_hoistable_op(cur) || visited.size() > kMaxHoistSlice) return false;
          for (llvm::Value* op : cur->operands()) {
            if (auto* oi = llvm::dyn_cast<llvm::Instruction>(op)) {
              if (oi->getParent() == &BB) {
                stk.push_back(oi);
              } else if (!DT.dominates(oi, dst_pred->getTerminator())) {
                return false;
              }
            }
          }
        }
        bool slice_exclusive = true;
        for (llvm::Instruction& inst : BB) {
          if (!visited.contains(&inst) || llvm::isa<llvm::PHINode>(&inst)) continue;
          order.push_back(&inst);
          for (const llvm::User* u : inst.users()) {
            const auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
            if (!ui || (!visited.contains(ui) && ui != sel)) {
              slice_exclusive = false;
            }
          }
        }
        // Guard against `undef` duplication: non-`noundef` external operands must not be cloned
        // alongside escaping slice instructions, and non-Instruction potentially-`undef` PHI
        // incoming values (e.g. `UndefValue`, non-`noundef` `Argument`) require single PHI use
        // within an exclusive slice.
        for (llvm::Instruction* orig : order) {
          for (llvm::Value* op : orig->operands()) {
            if (auto* phi = llvm::dyn_cast<llvm::PHINode>(op); phi && phi->getParent() == &BB) {
              llvm::Value* inc = phi->getIncomingValueForBlock(dst_pred);
              if (!llvm::isGuaranteedNotToBeUndef(inc, nullptr, dst_pred->getTerminator(), &DT) &&
                  !llvm::isa<llvm::Instruction>(inc)) {
                if (!slice_exclusive || !phi->hasOneUse()) return false;
              }
            } else if (const auto* oi = llvm::dyn_cast<llvm::Instruction>(op); !oi || !visited.contains(oi)) {
              if (!llvm::isGuaranteedNotToBeUndef(op, nullptr, dst_pred->getTerminator(), &DT) && !slice_exclusive) {
                return false;
              }
            }
          }
        }
        if (auto* rphi = llvm::dyn_cast<llvm::PHINode>(root); rphi && rphi->getParent() == &BB) {
          llvm::Value* inc = rphi->getIncomingValueForBlock(dst_pred);
          if (!llvm::isGuaranteedNotToBeUndef(inc, nullptr, dst_pred->getTerminator(), &DT) &&
              !llvm::isa<llvm::Instruction>(inc) && !rphi->hasOneUse()) {
            return false;
          }
        }
        return true;
      };

      llvm::SmallVector<llvm::Instruction*, 16> slice_t, slice_f;
      bool uses_phi = false;
      if (!collect_slice(arm_t, two_arm->p_true, slice_t, uses_phi) ||
          !collect_slice(arm_f, two_arm->p_false, slice_f, uses_phi) || !uses_phi) {
        return false;
      }

      auto emit_slice = [&](llvm::Value* root, llvm::BasicBlock* dst_pred,
                            const llvm::SmallVectorImpl<llvm::Instruction*>& order) -> llvm::Value* {
        llvm::DenseMap<llvm::Value*, llvm::Value*> vmap;
        for (llvm::PHINode& phi : BB.phis()) {
          if (phi.getBasicBlockIndex(dst_pred) >= 0) {
            vmap[&phi] = phi.getIncomingValueForBlock(dst_pred);
          }
        }
        llvm::Instruction* ins_pt = dst_pred->getTerminator();
        for (llvm::Instruction* orig : order) {
          llvm::Instruction* cloned = orig->clone();
          cloned->dropPoisonGeneratingFlags();
          for (unsigned oi = 0; oi < cloned->getNumOperands(); ++oi) {
            if (auto vit = vmap.find(cloned->getOperand(oi)); vit != vmap.end()) {
              cloned->setOperand(oi, vit->second);
            }
          }
          cloned->insertBefore(ins_pt);
          vmap[orig] = cloned;
        }
        if (auto vit = vmap.find(root); vit != vmap.end()) return vit->second;
        return root;
      };

      llvm::Value* val_t = emit_slice(arm_t, two_arm->p_true, slice_t);
      llvm::Value* val_f = emit_slice(arm_f, two_arm->p_false, slice_f);
      auto* new_phi = llvm::PHINode::Create(sel->getType(), 2, "bcp.dphi", &*BB.begin());
      new_phi->addIncoming(val_t, two_arm->p_true);
      new_phi->addIncoming(val_f, two_arm->p_false);
      sel->replaceAllUsesWith(new_phi);
      mark_dead(sel);
      ++changes;
      return true;
    };

    // 2. Single forward pass over `BB`: simplify each consumer using strictly preceding sibling
    //    `SelectInst`s / diamond `PHINode`s, then record any constant-arm `SelectInst`.
    for (llvm::Instruction& I : BB) {
      if (llvm::isa<llvm::PHINode>(&I) || I.use_empty()) continue;
      const bool forbid_poison = llvm::isa<llvm::FreezeInst>(&I) || freeze_cone.contains(&I);

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          bo && bo->getType()->isIntegerTy(1) &&
          (bo->getOpcode() == llvm::Instruction::And || bo->getOpcode() == llvm::Instruction::Or)) {
        const bool is_and = (bo->getOpcode() == llvm::Instruction::And);
        const bool is_disjoint = !is_and && llvm::isa<llvm::PossiblyDisjointInst>(bo) &&
                                 llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint();
        if (forbid_poison && is_disjoint) continue;

        for (unsigned side = 0; side < 2; ++side) {
          llvm::Value* guard = bo->getOperand(side);
          llvm::Value* other = bo->getOperand(1 - side);
          if (llvm::isa<llvm::Constant>(guard) || llvm::isa<llvm::Constant>(other)) continue;
          bool flipped = false;
          llvm::Value* base_c = ir::strip_bool_nots(guard, flipped);
          auto it = cond_map.find(base_c);
          if (it == cond_map.end() || !is_cond_safe_at(base_c, bo)) continue;

          const bool want_base_true = (is_and != flipped);
          const CondEnvs& ce = it->second;
          if (!(want_base_true ? ce.has_correlated_true : ce.has_correlated_false)) continue;
          const auto& eq_env = want_base_true ? ce.env_true : ce.env_false;
          const auto& known_nd = want_base_true ? ce.noundef_true : ce.noundef_false;

          bool ev_poison = false;
          auto ev = passes::try_eval_under_env(other, eq_env, &ev_poison);
          if (!ev) continue;
          if (!is_undef_sound_for_cone(other, bo, 1 - side, eq_env, DT, &known_nd)) continue;

          const bool collapses_to_guard = is_and ? ev->isOne() : ev->isZero();
          if (forbid_poison) {
            if (ev_poison || !llvm::isGuaranteedNotToBePoison(other, nullptr, bo, &DT)) continue;
          }
          llvm::Value* repl = collapses_to_guard ? guard
                                                 : (is_and ? llvm::ConstantInt::getFalse(bo->getType())
                                                           : llvm::ConstantInt::getTrue(bo->getType()));
          bo->replaceAllUsesWith(repl);
          mark_dead(bo);
          ++changes;
          break;
        }
        continue;
      }

      auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!sel || !sel->getCondition()->getType()->isIntegerTy(1) || llvm::isa<llvm::Constant>(sel->getCondition())) {
        continue;
      }
      if (try_hoist_two_arm_select(sel, forbid_poison)) {
        continue;
      }

      bool flipped = false;
      llvm::Value* base_c = ir::strip_bool_nots(sel->getCondition(), flipped);
      if (!base_c || llvm::isa<llvm::Constant>(base_c) || !base_c->getType()->isIntegerTy(1)) continue;
      if (!is_cond_safe_at(base_c, sel)) continue;

      bool erased_sel = false;
      if (auto it = cond_map.find(base_c); it != cond_map.end()) {
        const CondEnvs& ce = it->second;

        auto simplify_arm = [&](bool is_true_arm) {
          const unsigned arm_op_idx = is_true_arm ? 1u : 2u;
          llvm::Value* arm = is_true_arm ? sel->getTrueValue() : sel->getFalseValue();
          if (!arm || llvm::isa<llvm::Constant>(arm)) return;
          const bool want_base_true = (is_true_arm != flipped);
          if (!(want_base_true ? ce.has_correlated_true : ce.has_correlated_false)) return;
          const auto& arm_env = want_base_true ? ce.env_true : ce.env_false;
          const auto& known_nd = want_base_true ? ce.noundef_true : ce.noundef_false;

          llvm::Value* simp = nullptr;
          if (arm->getType()->isIntegerTy() && arm->getType()->getIntegerBitWidth() <= ir::kMaxFiniteEvalBits) {
            simp = try_simplify_under_env(arm, arm_env, /*allow_poison=*/!forbid_poison);
          } else if (llvm::isa<llvm::SelectInst>(arm)) {
            simp = unwind_non_int_select_under_env(arm, sel, arm_env, DT, /*allow_poison=*/!forbid_poison);
          }
          if (!simp || simp == arm) return;
          if (auto* si = llvm::dyn_cast<llvm::Instruction>(simp); si && !DT.dominates(si, sel)) return;
          if (!is_undef_sound_for_cone(arm, sel, arm_op_idx, arm_env, DT, &known_nd)) return;

          if (is_true_arm) {
            sel->setTrueValue(simp);
          } else {
            sel->setFalseValue(simp);
          }
          ++changes;
        };

        simplify_arm(/*is_true_arm=*/true);
        simplify_arm(/*is_true_arm=*/false);

        if (sel->getTrueValue() == sel->getFalseValue()) {
          sel->replaceAllUsesWith(sel->getTrueValue());
          mark_dead(sel);
          erased_sel = true;
          ++changes;
        } else if (sel->getType()->isIntegerTy(1)) {
          auto* t_ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
          auto* f_ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
          if (t_ci && f_ci) {
            if (t_ci->isOne() && f_ci->isZero()) {
              sel->replaceAllUsesWith(sel->getCondition());
              mark_dead(sel);
              erased_sel = true;
              ++changes;
            }
          }
        }
      }

      if (!erased_sel && sel->getType()->isIntegerTy() &&
          sel->getType()->getIntegerBitWidth() <= ir::kMaxFiniteEvalBits) {
        if (auto* t_ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue())) {
          CondEnvs& ce = ensure_cond_envs(base_c);
          if (!flipped) {
            ce.env_true.try_emplace(sel, t_ci->getValue());
            ce.noundef_true.insert(sel);
            ce.has_correlated_true = true;
          } else {
            ce.env_false.try_emplace(sel, t_ci->getValue());
            ce.noundef_false.insert(sel);
            ce.has_correlated_false = true;
          }
        }
        if (auto* f_ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue())) {
          CondEnvs& ce = ensure_cond_envs(base_c);
          if (!flipped) {
            ce.env_false.try_emplace(sel, f_ci->getValue());
            ce.noundef_false.insert(sel);
            ce.has_correlated_false = true;
          } else {
            ce.env_true.try_emplace(sel, f_ci->getValue());
            ce.noundef_true.insert(sel);
            ce.has_correlated_true = true;
          }
        }
      }
    }
  }

  for (auto it = dead.rbegin(); it != dead.rend(); ++it) {
    if ((*it)->use_empty()) (*it)->eraseFromParent();
  }
  return changes;
}

}  // namespace

uint32_t propagate_branch_conditions(llvm::Module& mod, llvm::FunctionAnalysisManager* fam) {
  uint32_t total = 0;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  for (auto& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;
    std::optional<llvm::DominatorTree> local_dt;
    llvm::DominatorTree* dt = nullptr;
    if (fam) {
      dt = &fam->getResult<llvm::DominatorTreeAnalysis>(F);
    } else {
      local_dt.emplace(F);
      dt = &*local_dt;
    }
    bool cfg_changed = false;
    if (uint32_t lowered = bcp_detail::lower_select_tree_switches(F, ctx, *dt); lowered > 0) {
      total += lowered;
      dt->recalculate(F);
      cfg_changed = true;
    }
    total += bcp_detail::fold_narrow_domain_icmps(F, ctx, *dt);
    total += bcp_detail::simplify_boolean_cone_branches(F, ctx, *dt, dl);
    total += bcp_detail::specialize_phi_loop_exits(F, *dt, dl);
    if (uint32_t threaded = bcp_detail::thread_correlated_diamonds(F, ctx, *dt); threaded > 0) {
      total += threaded;
      cfg_changed = true;
    }
    if (uint32_t peeled = bcp_detail::thread_preheader_branches(F, ctx, *dt); peeled > 0) {
      total += peeled;
      cfg_changed = true;
    }
    bool sink_cfg_changed = false;
    total += bcp_detail::lower_dead_sink_stores(F, dl, *dt, sink_cfg_changed);
    if (sink_cfg_changed) {
      cfg_changed = true;
      total += bcp_detail::thread_correlated_diamonds(F, ctx, *dt);
    }
    total += bcp_detail::sink_pure_to_single_pred_succ(F, *dt);
    total += propagate_dominating_bools(F, *dt, dl);
    const uint32_t spec_changes = specialize_under_dominating_conditions(F, *dt, dl);
    total += spec_changes;
    if (spec_changes > 0) {
      total += bcp_detail::fold_narrow_domain_icmps(F, ctx, *dt);
    }
    total += specialize_cond_branch_phi_edges(F, *dt, dl);
    total += bcp_detail::specialize_phi_loop_exits(F, *dt, dl);
    total += fold_correlated_bool_ops(F, *dt, dl);
    total += fold_correlated_selects_and_diamond_phis(F, *dt, dl);
    if (fam && cfg_changed) {
      fam->invalidate(F, llvm::PreservedAnalyses::none());
    }
  }
  return total;
}

}  // namespace karyo::passes
