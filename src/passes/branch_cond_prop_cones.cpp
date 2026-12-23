#include "branch_cond_prop_internal.hpp"
#include "cone_eval.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/ir_semantics.hpp>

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
#include <llvm/IR/PatternMatch.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Transforms/Utils/Local.h>

#include <algorithm>
#include <bit>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace karyo::passes::bcp_detail {

using namespace llvm::PatternMatch;

namespace {

struct SelTreeNode {
  llvm::BasicBlock* leaf_bb = nullptr;
  llvm::Value* cond = nullptr;
  std::unique_ptr<SelTreeNode> t_br;
  std::unique_ptr<SelTreeNode> f_br;
};

llvm::BasicBlock* lookup_switch_dest(llvm::SwitchInst* sw, llvm::ConstantInt* ci) {
  auto it = sw->findCaseValue(ci);
  return (it == sw->case_default()) ? sw->getDefaultDest() : it->getCaseSuccessor();
}

bool is_total_unary_int_intrinsic(const llvm::Value* v) {
  const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v);
  if (!ii || ii->arg_size() != 1 || !ii->getType()->isIntegerTy()) return false;
  const auto id = ii->getIntrinsicID();
  return id == llvm::Intrinsic::bswap || id == llvm::Intrinsic::bitreverse;
}

std::unique_ptr<SelTreeNode> build_select_tree(llvm::Value* v, llvm::SwitchInst* sw, unsigned depth, unsigned& leaves,
                                               llvm::SmallVectorImpl<const llvm::IntrinsicInst*>& unary_xforms) {
  if (!v || depth > 4 || leaves > 16) return nullptr;
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    if (++leaves > 16) return nullptr;
    llvm::APInt mapped = ci->getValue();
    for (auto it = unary_xforms.rbegin(); it != unary_xforms.rend(); ++it) {
      auto ev = ir::eval_scalar_intrinsic(**it, mapped);
      if (!ev) return nullptr;
      mapped = std::move(*ev);
    }
    auto* mapped_ci = llvm::ConstantInt::get(sw->getContext(), mapped);
    auto node = std::make_unique<SelTreeNode>();
    node->leaf_bb = lookup_switch_dest(sw, mapped_ci);
    return node;
  }
  if (is_total_unary_int_intrinsic(v)) {
    auto* ii = llvm::cast<llvm::IntrinsicInst>(v);
    unary_xforms.push_back(ii);
    auto res = build_select_tree(ii->getArgOperand(0), sw, depth + 1, leaves, unary_xforms);
    unary_xforms.pop_back();
    return res;
  }
  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    if (!sel->getCondition()->getType()->isIntegerTy(1)) return nullptr;
    auto tb = build_select_tree(sel->getTrueValue(), sw, depth + 1, leaves, unary_xforms);
    auto fb = build_select_tree(sel->getFalseValue(), sw, depth + 1, leaves, unary_xforms);
    if (!tb || !fb) return nullptr;
    if (tb->leaf_bb && fb->leaf_bb && tb->leaf_bb == fb->leaf_bb) return tb;
    auto node = std::make_unique<SelTreeNode>();
    node->cond = sel->getCondition();
    node->t_br = std::move(tb);
    node->f_br = std::move(fb);
    return node;
  }
  if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v); ze && ze->getSrcTy()->isIntegerTy(1)) {
    auto* ity = llvm::cast<llvm::IntegerType>(ze->getType());
    auto tb = build_select_tree(llvm::ConstantInt::get(ity, 1), sw, depth + 1, leaves, unary_xforms);
    auto fb = build_select_tree(llvm::ConstantInt::get(ity, 0), sw, depth + 1, leaves, unary_xforms);
    if (!tb || !fb) return nullptr;
    if (tb->leaf_bb && fb->leaf_bb && tb->leaf_bb == fb->leaf_bb) return tb;
    auto node = std::make_unique<SelTreeNode>();
    node->cond = ze->getOperand(0);
    node->t_br = std::move(tb);
    node->f_br = std::move(fb);
    return node;
  }
  if (auto* se = llvm::dyn_cast<llvm::SExtInst>(v); se && se->getSrcTy()->isIntegerTy(1)) {
    auto* ity = llvm::cast<llvm::IntegerType>(se->getType());
    auto tb = build_select_tree(llvm::ConstantInt::getAllOnesValue(ity), sw, depth + 1, leaves, unary_xforms);
    auto fb = build_select_tree(llvm::ConstantInt::get(ity, 0), sw, depth + 1, leaves, unary_xforms);
    if (!tb || !fb) return nullptr;
    if (tb->leaf_bb && fb->leaf_bb && tb->leaf_bb == fb->leaf_bb) return tb;
    auto node = std::make_unique<SelTreeNode>();
    node->cond = se->getOperand(0);
    node->t_br = std::move(tb);
    node->f_br = std::move(fb);
    return node;
  }
  return nullptr;
}

bool is_simple_scalar_leaf(const llvm::Value* v) {
  if (!v) return false;
  if (llvm::isa<llvm::Argument>(v) || llvm::isa<llvm::LoadInst>(v) || llvm::isa<llvm::CallBase>(v) ||
      llvm::isa<llvm::PHINode>(v)) {
    return true;
  }
  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bo->getOpcode() == llvm::Instruction::And) {
      const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
      const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
      if ((c0 && c0->isOne()) || (c1 && c1->isOne())) return true;
    } else if (bo->getOpcode() == llvm::Instruction::LShr && !bo->isExact()) {
      if (const auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && bo->getType()->isIntegerTy() && sh->equalsInt(bo->getType()->getIntegerBitWidth() - 1)) {
        return true;
      }
    }
  }
  return false;
}

bool is_already_simple_branch_cond(llvm::Value* cond) {
  if (!cond || llvm::isa<llvm::Constant>(cond)) return true;
  llvm::Value* cur = cond;
  for (unsigned unwrap = 0; unwrap < 4; ++unwrap) {
    llvm::Value* inner = nullptr;
    if (match(cur, m_Not(m_Value(inner)))) {
      cur = inner;
    } else {
      break;
    }
  }
  if (llvm::isa<llvm::Constant>(cur) || llvm::isa<llvm::Argument>(cur) || llvm::isa<llvm::LoadInst>(cur) ||
      llvm::isa<llvm::CallBase>(cur) || llvm::isa<llvm::PHINode>(cur)) {
    return true;
  }
  if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(cur)) {
    llvm::Value* src = tr->getOperand(0);
    return src->getType()->isIntegerTy(1) || is_simple_scalar_leaf(src);
  }
  if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur)) {
    llvm::Value* lhs = ic->getOperand(0);
    llvm::Value* rhs = ic->getOperand(1);
    llvm::Value* non_const = nullptr;
    if (llvm::isa<llvm::ConstantInt>(rhs) && !llvm::isa<llvm::Constant>(lhs)) {
      non_const = lhs;
    } else if (llvm::isa<llvm::ConstantInt>(lhs) && !llvm::isa<llvm::Constant>(rhs)) {
      non_const = rhs;
    }
    if (non_const && is_simple_scalar_leaf(non_const)) {
      return true;
    }
  }
  return false;
}

// When a boolean-cone branch condition contains non-constant `SelectInst`s, verifies whether a
// potentially-`undef` candidate `mv` still has an unshielded path to `root` that can flip `root`
// (proving `br i1 root` already triggers UB on `mv`'s leaf being `undef`):
// 1. Structural forward reachability from `mv`'s sub-cone to `root`, blocking `(SelectInst, op 0)`,
//    untaken constant `SelectInst` arms, `FreezeInst`, and constant nodes (`b0 == b1` or `KnownBits`).
// 2. Constructive coherent witness via `try_eval_under_env`: for every assignment to the remaining
//    leaves, checks whether one of the two coherent `SelectInst`-condition bit outcomes (`sel_b` in
//    `{0, 1}`) pins all `target_bit`-dependent `SelectInst`s to concrete, `target_bit`-independent
//    arm values while `root` still differs between `target_bit = 0` and `target_bit = 1`.
bool has_unshielded_undef_path_to_root(const llvm::Value* mv, llvm::Value* root, const BooleanConeImplications& imps,
                                       const llvm::DenseMap<const llvm::Value*, llvm::APInt>& b0_map,
                                       const llvm::DenseMap<const llvm::Value*, llvm::APInt>& b1_map,
                                       const llvm::DataLayout& dl) {
  if (!mv || !root || !imps.has_truth_table) return false;
  if (mv == root) return true;

  llvm::DenseSet<const llvm::Instruction*> cone_set(imps.internal_insts.begin(), imps.internal_insts.end());
  llvm::DenseSet<const llvm::Value*> sub_cone;
  llvm::SmallVector<const llvm::Value*, 16> back_work;
  sub_cone.insert(mv);
  back_work.push_back(mv);
  while (!back_work.empty()) {
    const llvm::Value* cur = back_work.pop_back_val();
    if (const auto* ci = llvm::dyn_cast<llvm::Instruction>(cur); ci && cone_set.contains(ci)) {
      for (const llvm::Value* op : ci->operands()) {
        if (op && !llvm::isa<llvm::Constant>(op) && sub_cone.insert(op).second) {
          back_work.push_back(op);
        }
      }
    }
  }

  auto is_cone_constant = [&](const llvm::Instruction* ui) -> bool {
    if (auto it0 = b0_map.find(ui), it1 = b1_map.find(ui);
        it0 != b0_map.end() && it1 != b1_map.end() && it0->second == it1->second) {
      return true;
    }
    if (ui->getType()->isIntegerTy() && ui->getType()->getIntegerBitWidth() <= ir::kMaxFiniteEvalBits &&
        llvm::computeKnownBits(ui, dl).isConstant()) {
      return true;
    }
    return false;
  };

  llvm::DenseSet<const llvm::Value*> fwd_seen;
  llvm::SmallVector<const llvm::Value*, 32> fwd_work;
  for (const llvm::Value* sv : sub_cone) {
    if (fwd_seen.insert(sv).second) fwd_work.push_back(sv);
  }
  bool structurally_reachable = false;
  while (!fwd_work.empty()) {
    const llvm::Value* cur = fwd_work.pop_back_val();
    for (const llvm::Use& U : cur->uses()) {
      const auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
      if (!ui || !cone_set.contains(ui)) continue;
      if (llvm::isa<llvm::FreezeInst>(ui)) continue;
      if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(ui)) {
        if (U.getOperandNo() == 0) continue;
        if (const auto* cci = llvm::dyn_cast<llvm::ConstantInt>(sel->getCondition())) {
          const unsigned taken_op = cci->isOne() ? 1u : 2u;
          if (U.getOperandNo() != taken_op) continue;
        }
      }
      if (is_cone_constant(ui)) continue;
      if (ui == root) {
        structurally_reachable = true;
        break;
      }
      if (fwd_seen.insert(ui).second) fwd_work.push_back(ui);
    }
    if (structurally_reachable) break;
  }
  if (!structurally_reachable) return false;

  // Identify the unique boolean leaf bit underlying `mv`'s sub-cone.
  const uint32_t k = static_cast<uint32_t>(imps.leaf_keys.size());
  if (k == 0 || k > 4) return false;
  std::optional<uint32_t> target_bit;
  for (const auto& [lv, bit] : imps.leaf_nodes) {
    if (!sub_cone.contains(lv)) continue;
    if (target_bit && *target_bit != bit) return false;
    target_bit = bit;
  }
  if (!target_bit || *target_bit >= k) return false;

  llvm::SmallVector<llvm::SelectInst*, 4> sels;
  for (const llvm::Instruction* inst : imps.internal_insts) {
    if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst);
        sel && !llvm::isa<llvm::Constant>(sel->getCondition())) {
      if (!sel->getType()->isIntegerTy() || sel->getType()->getIntegerBitWidth() > ir::kMaxFiniteEvalBits) {
        return false;
      }
      if (sels.size() >= 4) return false;
      sels.push_back(const_cast<llvm::SelectInst*>(sel));
    }
  }
  if (sels.empty()) return true;

  auto bind_leaves = [&](llvm::DenseMap<llvm::Value*, llvm::APInt>& env, uint32_t mask) {
    for (const auto& [lv, bit] : imps.leaf_nodes) {
      if (!lv || !lv->getType()->isIntegerTy()) continue;
      const uint64_t bv = (mask >> bit) & 1u;
      env[const_cast<llvm::Value*>(lv)] = llvm::APInt(lv->getType()->getIntegerBitWidth(), bv);
    }
  };

  const uint32_t num_rows = uint32_t{1} << k;
  const uint32_t tbit_mask = uint32_t{1} << *target_bit;
  for (uint32_t other_mask = 0; other_mask < num_rows; ++other_mask) {
    if ((other_mask & tbit_mask) != 0) continue;

    llvm::DenseMap<llvm::Value*, llvm::APInt> base_env0;
    llvm::DenseMap<llvm::Value*, llvm::APInt> base_env1;
    bind_leaves(base_env0, other_mask);
    bind_leaves(base_env1, other_mask | tbit_mask);

    bool found_witness = false;
    for (uint32_t sel_b = 0; sel_b < 2 && !found_witness; ++sel_b) {
      llvm::DenseMap<llvm::Value*, llvm::APInt> env0 = base_env0;
      llvm::DenseMap<llvm::Value*, llvm::APInt> env1 = base_env1;

      bool ok = true;
      for (llvm::SelectInst* sel : sels) {
        bool cp0 = false, cp1 = false;
        auto c0 = passes::try_eval_under_env(sel->getCondition(), env0, &cp0);
        auto c1 = passes::try_eval_under_env(sel->getCondition(), env1, &cp1);
        if (!c0 || !c1 || cp0 || cp1) {
          ok = false;
          break;
        }
        bool base_invariant = false;
        if (*c0 == *c1) {
          bool bcp0 = false, bcp1 = false;
          auto bc0 = passes::try_eval_under_env(sel->getCondition(), base_env0, &bcp0);
          auto bc1 = passes::try_eval_under_env(sel->getCondition(), base_env1, &bcp1);
          base_invariant = bc0 && bc1 && !bcp0 && !bcp1 && (*bc0 == *bc1) && (*bc0 == *c0);
        }
        if (base_invariant) {
          // Condition is genuinely invariant wrt `target_bit` (even before pinning earlier
          // selects): `sel` unconditionally takes this arm without freezing `target_bit`.
          llvm::Value* arm = c0->isOne() ? sel->getTrueValue() : sel->getFalseValue();
          bool ap0 = false, ap1 = false;
          auto av0 = passes::try_eval_under_env(arm, env0, &ap0);
          auto av1 = passes::try_eval_under_env(arm, env1, &ap1);
          if (!av0 || !av1 || ap0 || ap1) {
            ok = false;
            break;
          }
          env0[sel] = *av0;
          env1[sel] = *av1;
        } else {
          // Condition depends on `target_bit` (directly or via an earlier pinned select):
          // evaluate coherently under `sel_b` and require the chosen arm to be concrete
          // (`*av0 == *av1`) so correlated condition/arm SSA values cannot leak unreachable
          // arm values across `env0`/`env1`.
          const bool take_true = (sel_b ? *c1 : *c0).isOne();
          llvm::Value* arm = take_true ? sel->getTrueValue() : sel->getFalseValue();
          bool ap0 = false, ap1 = false;
          auto av0 = passes::try_eval_under_env(arm, env0, &ap0);
          auto av1 = passes::try_eval_under_env(arm, env1, &ap1);
          if (!av0 || !av1 || ap0 || ap1 || (*av0 != *av1)) {
            ok = false;
            break;
          }
          env0[sel] = *av0;
          env1[sel] = *av0;
        }
      }
      if (!ok) continue;

      bool p0 = false, p1 = false;
      auto r0 = passes::try_eval_under_env(root, env0, &p0);
      auto r1 = passes::try_eval_under_env(root, env1, &p1);
      if (r0 && r1 && !p0 && !p1 && (*r0 != *r1)) {
        found_witness = true;
      }
    }
    if (!found_witness) return false;
  }
  return true;
}

// Synthesizes a canonical minimal single-minterm (`and` chain) or single-maxterm (`or` chain)
// expression for a proven 2..4-leaf boolean cone whose truth table has Hamming weight `1` or
// `2^k - 1`, only when the synthesized expression has strictly fewer instructions than the
// existing cone (guaranteeing termination and zero ping-pong).
llvm::Value* try_synthesize_minterm_or_maxterm(const BooleanConeImplications& imps,
                                               const llvm::DenseSet<const llvm::Value*>& strict_deps,
                                               bool orig_guaranteed_not_undef, llvm::Instruction* insert_before,
                                               const llvm::DominatorTree& DT, bool forbid_poison,
                                               bool allow_swap_polarity, bool& out_swapped) {
  out_swapped = false;
  if (!imps.has_truth_table || imps.buckets.size() != 2) return nullptr;
  const uint32_t k = static_cast<uint32_t>(imps.leaf_keys.size());
  if (k < 2 || k > 4) return nullptr;

  const uint32_t num_rows = uint32_t{1} << k;
  const uint16_t full_mask = static_cast<uint16_t>((uint32_t{1} << num_rows) - 1u);
  const uint16_t t_mask = static_cast<uint16_t>(imps.buckets[1].active_row_mask & full_mask);
  const unsigned hw = std::popcount(t_mask);
  const bool is_minterm = (hw == 1u);
  const bool is_maxterm = (hw == num_rows - 1u);
  if (!is_minterm && !is_maxterm) return nullptr;

  if (forbid_poison) {
    for (const auto& [lv, _] : imps.leaf_nodes) {
      if (!strict_deps.contains(lv) && !llvm::isGuaranteedNotToBePoison(lv, nullptr, insert_before, &DT)) {
        return nullptr;
      }
    }
  }

  llvm::SmallVector<llvm::Value*, 4> chosen(k, nullptr);
  for (const auto& [cv, bit] : imps.leaf_nodes) {
    if (bit >= k || !cv || llvm::isa<llvm::Constant>(cv) || !cv->getType()->isIntegerTy()) continue;
    auto* mv = const_cast<llvm::Value*>(cv);
    if (auto* vi = llvm::dyn_cast<llvm::Instruction>(mv); vi && !DT.dominates(vi, insert_before)) continue;
    if (!mv->getType()->isIntegerTy(1) && is_provably_boolean(mv) != DomainCertainty::Proven) continue;

    const bool is_strict = strict_deps.contains(mv);
    if (!is_strict && !llvm::isGuaranteedNotToBeUndefOrPoison(mv, nullptr, insert_before, &DT)) continue;

    llvm::Value*& slot = chosen[bit];
    if (!slot) {
      slot = mv;
    } else {
      const bool cur_i1 = slot->getType()->isIntegerTy(1);
      const bool new_i1 = mv->getType()->isIntegerTy(1);
      const bool cur_strict = strict_deps.contains(slot);
      if ((new_i1 && !cur_i1) || (new_i1 == cur_i1 && is_strict && !cur_strict)) {
        slot = mv;
      }
    }
  }
  const bool cone_select_freezes = cone_has_nonconst_select(imps.internal_insts);
  bool all_chosen_not_undef = true;
  for (uint32_t j = 0; j < k; ++j) {
    if (!chosen[j]) return nullptr;
    if (!llvm::isGuaranteedNotToBeUndef(chosen[j], nullptr, nullptr, &DT)) {
      all_chosen_not_undef = false;
    }
  }

  // Never replace a guaranteed-non-`undef` (or non-constant-`select`-shielded) expression with a
  // potentially-`undef` synthesis.
  if (!all_chosen_not_undef && (orig_guaranteed_not_undef || cone_select_freezes)) {
    return nullptr;
  }

  // Under `forbid_poison`, verify no sibling leaf sharing a canonical bit with `chosen[bit]`
  // carries poison that would be dropped when selecting `chosen[bit]`.
  if (forbid_poison) {
    for (const auto& [lv, bit] : imps.leaf_nodes) {
      if (bit < k && lv == chosen[bit]) continue;
      if (!llvm::isGuaranteedNotToBePoison(lv, nullptr, insert_before, &DT)) {
        return nullptr;
      }
    }
  }

  const uint32_t dist_row = is_minterm
                                ? static_cast<uint32_t>(std::countr_zero(t_mask))
                                : static_cast<uint32_t>(std::countr_zero(static_cast<uint16_t>((~t_mask) & full_mask)));

  auto eval_cost = [&](bool as_and) -> uint32_t {
    uint32_t cost = k - 1;
    for (uint32_t j = 0; j < k; ++j) {
      const bool row_bit = ((dist_row >> j) & 1u) != 0;
      const bool positive = as_and ? row_bit : !row_bit;
      if (chosen[j]->getType()->isIntegerTy(1)) {
        if (!positive) ++cost;
      } else {
        ++cost;
      }
    }
    return cost;
  };

  const bool direct_as_and = is_minterm;
  uint32_t best_cost = eval_cost(direct_as_and);
  bool use_and = direct_as_and;
  bool swapped = false;

  if (allow_swap_polarity) {
    const uint32_t alt_cost = eval_cost(!direct_as_and);
    if (alt_cost < best_cost) {
      best_cost = alt_cost;
      use_and = !direct_as_and;
      swapped = true;
    }
  }

  if (best_cost >= imps.cone_inst_count) return nullptr;

  llvm::IRBuilder<> B(insert_before);
  llvm::Value* acc = nullptr;
  for (uint32_t j = 0; j < k; ++j) {
    const bool row_bit = ((dist_row >> j) & 1u) != 0;
    const bool positive = use_and ? row_bit : !row_bit;
    llvm::Value* lit = nullptr;
    if (chosen[j]->getType()->isIntegerTy(1)) {
      lit = positive ? chosen[j] : B.CreateNot(chosen[j], "bcp.not");
    } else {
      lit = B.CreateICmp(positive ? llvm::ICmpInst::ICMP_NE : llvm::ICmpInst::ICMP_EQ, chosen[j],
                         llvm::ConstantInt::get(chosen[j]->getType(), 0), "bcp.lit");
    }
    if (!acc) {
      acc = lit;
    } else {
      acc = use_and ? B.CreateAnd(acc, lit, "bcp.and") : B.CreateOr(acc, lit, "bcp.or");
    }
  }
  out_swapped = swapped;
  return acc;
}

// Returns true if `v` is a provably bounded narrow-domain integer leaf (`zext`/`sext` from `i1..i8`,
// or `and` with a constant mask of popcount `1..8`, guarding all-ones masks against `undef`).
bool is_narrow_domain_leaf(llvm::Value* v, const llvm::Instruction* ctx_inst, const llvm::DominatorTree& DT) {
  if (!v || !v->getType()->isIntegerTy()) return false;
  const unsigned dst_bw = v->getType()->getIntegerBitWidth();
  if (dst_bw == 0 || dst_bw > 64) return false;
  if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    const unsigned src_bw = ze->getSrcTy()->getIntegerBitWidth();
    return src_bw >= 1 && src_bw <= 8 && !llvm::isa<llvm::Constant>(ze->getOperand(0));
  }
  if (auto* se = llvm::dyn_cast<llvm::SExtInst>(v)) {
    const unsigned src_bw = se->getSrcTy()->getIntegerBitWidth();
    return src_bw >= 1 && src_bw <= 8 && !llvm::isa<llvm::Constant>(se->getOperand(0));
  }
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getOpcode() == llvm::Instruction::And) {
    llvm::Value* other = nullptr;
    const llvm::APInt* mask = nullptr;
    if (match(bo, m_c_And(m_Value(other), m_APInt(mask))) && !llvm::isa<llvm::Constant>(other)) {
      const unsigned pc = mask->popcount();
      if (pc >= 1 && pc <= 8) {
        if (mask->isAllOnes() && !llvm::isGuaranteedNotToBeUndef(v, /*AC=*/nullptr, ctx_inst, &DT)) {
          return false;
        }
        return true;
      }
    }
  }
  return false;
}

bool enumerate_narrow_leaf_domain(llvm::Value* leaf, llvm::SmallVectorImpl<llvm::APInt>& out_domain) {
  out_domain.clear();
  if (!leaf || !leaf->getType()->isIntegerTy()) return false;
  const unsigned dst_bw = leaf->getType()->getIntegerBitWidth();
  if (dst_bw == 0 || dst_bw > 64) return false;
  if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(leaf)) {
    const unsigned k = ze->getSrcTy()->getIntegerBitWidth();
    if (k < 1 || k > 8) return false;
    const uint32_t count = uint32_t{1} << k;
    out_domain.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      out_domain.emplace_back(dst_bw, i);
    }
    return true;
  }
  if (auto* se = llvm::dyn_cast<llvm::SExtInst>(leaf)) {
    const unsigned k = se->getSrcTy()->getIntegerBitWidth();
    if (k < 1 || k > 8) return false;
    const uint32_t count = uint32_t{1} << k;
    out_domain.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      out_domain.push_back(llvm::APInt(k, i).sext(dst_bw));
    }
    return true;
  }
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(leaf); bo && bo->getOpcode() == llvm::Instruction::And) {
    const llvm::APInt* mask = nullptr;
    llvm::Value* other = nullptr;
    if (!match(bo, m_c_And(m_Value(other), m_APInt(mask)))) return false;
    const unsigned pc = mask->popcount();
    if (pc < 1 || pc > 8) return false;
    const uint64_t mask_u64 = mask->getZExtValue();
    out_domain.reserve(uint32_t{1} << pc);
    for (uint64_t s = mask_u64;; s = (s - 1) & mask_u64) {
      out_domain.emplace_back(dst_bw, s);
      if (s == 0) break;
    }
    return out_domain.size() >= 2 && out_domain.size() <= 256;
  }
  return false;
}

// Simplifies non-trivial `trunc iN %expr to i1` instructions (`N <= 128`) whose proven boolean cone
// collapses to a constant `true`/`false`, a single dominating `i1` leaf (or its `not`), or a
// strictly smaller canonical minterm/maxterm (`2 <= k <= 4` leaves), respecting `freeze_cone`,
// `strict_deps`, and `undef` exclusivity.
uint32_t simplify_boolean_cone_truncs(llvm::Function& F, llvm::LLVMContext& ctx, const llvm::DominatorTree& DT) {
  if (F.empty()) return 0;
  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  llvm::SmallVector<llvm::TruncInst*, 16> work;
  for (llvm::BasicBlock& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    for (llvm::Instruction& I : BB) {
      auto* tr = llvm::dyn_cast<llvm::TruncInst>(&I);
      if (!tr || !tr->getType()->isIntegerTy(1) || tr->use_empty()) continue;
      llvm::Value* src = tr->getOperand(0);
      if (!src || llvm::isa<llvm::Constant>(src) || !src->getType()->isIntegerTy()) continue;
      if (src->getType()->getIntegerBitWidth() > ir::kMaxFiniteEvalBits || is_simple_scalar_leaf(src)) continue;
      work.push_back(tr);
    }
  }

  uint32_t changes = 0;
  llvm::SmallVector<llvm::TruncInst*, 16> dead;
  for (llvm::TruncInst* tr : work) {
    if (tr->use_empty()) continue;
    BooleanConeImplications imps = analyze_boolean_cone_implications(
        tr, 2, [](const llvm::APInt& v) -> int32_t { return v.isOne() ? 1 : 0; }, /*max_leaves=*/4, &DT);
    if (!imps.is_proven() || imps.buckets.size() != 2 || !imps.has_truth_table || imps.cone_inst_count == 0) {
      continue;
    }

    bool all_leaves_not_undef = true;
    for (const auto& [lv, _] : imps.leaf_nodes) {
      if (!llvm::isGuaranteedNotToBeUndef(lv, nullptr, tr, &DT)) {
        all_leaves_not_undef = false;
      }
    }
    if (!is_cone_undef_exclusive(tr, tr, imps.leaf_nodes, imps.leaf_keys, imps.internal_insts, DT)) continue;

    const bool forbid_poison = freeze_cone.contains(tr);
    const llvm::DenseSet<const llvm::Value*> strict_deps = collect_strict_poison_deps(tr);
    const BooleanConeBucket& b0 = imps.buckets[0];
    const BooleanConeBucket& b1 = imps.buckets[1];

    if ((!b1.reachable && b0.reachable) || (!b0.reachable && b1.reachable)) {
      if (forbid_poison) {
        bool all_non_poison = true;
        for (const auto& [lv, _] : imps.leaf_nodes) {
          if (!llvm::isGuaranteedNotToBePoison(lv, nullptr, tr, &DT)) {
            all_non_poison = false;
            break;
          }
        }
        if (!all_non_poison) continue;
      }
      tr->replaceAllUsesWith(llvm::ConstantInt::getBool(ctx, b1.reachable));
      dead.push_back(tr);
      ++changes;
      continue;
    }
    if (!b0.reachable || !b1.reachable) continue;

    llvm::DenseMap<const llvm::Value*, llvm::APInt> b0_map;
    b0_map.reserve(b0.implied_consts.size());
    for (const auto& [cv, ap] : b0.implied_consts) {
      b0_map.try_emplace(cv, ap);
    }

    const bool tr_cone_has_select = cone_has_nonconst_select(imps.internal_insts);
    const bool tr_guaranteed_not_undef = llvm::isGuaranteedNotToBeUndef(tr, nullptr, tr, &DT) || tr_cone_has_select;
    llvm::Value* best_i1 = nullptr;
    bool best_inverted = false;
    for (const auto& [cv, c1] : b1.implied_consts) {
      if (!cv || cv == tr || llvm::isa<llvm::Constant>(cv) || !cv->getType()->isIntegerTy(1)) continue;
      if (!strict_deps.contains(cv)) continue;
      auto it0 = b0_map.find(cv);
      if (it0 == b0_map.end()) continue;
      const llvm::APInt& c0 = it0->second;
      const bool zero_to_one = c0.isZero() && c1.isOne();
      const bool one_to_zero = c0.isOne() && c1.isZero();
      if (!zero_to_one && !one_to_zero) continue;
      if (one_to_zero && imps.cone_inst_count <= 1) continue;

      auto* mv = const_cast<llvm::Value*>(cv);
      if (auto* vi = llvm::dyn_cast<llvm::Instruction>(mv); vi && !DT.dominates(vi, tr)) continue;

      const bool mv_not_undef = llvm::isGuaranteedNotToBeUndef(mv, nullptr, tr, &DT);
      if (tr_guaranteed_not_undef && !mv_not_undef) continue;
      if (!can_replace_inst_with_undef_risk(tr, mv_not_undef, DT)) continue;

      if (forbid_poison) {
        bool other_poison_safe = true;
        for (const auto& [lv, _] : imps.leaf_nodes) {
          if (lv == cv) continue;
          if (!llvm::isGuaranteedNotToBePoison(lv, nullptr, tr, &DT)) {
            other_poison_safe = false;
            break;
          }
        }
        if (!other_poison_safe) continue;
      }

      if (!best_i1 || (best_inverted && !one_to_zero)) {
        best_i1 = mv;
        best_inverted = one_to_zero;
      }
    }

    if (best_i1) {
      llvm::Value* repl = best_i1;
      if (best_inverted) {
        llvm::IRBuilder<> B(tr);
        repl = B.CreateNot(best_i1, "bcp.not");
      }
      tr->replaceAllUsesWith(repl);
      dead.push_back(tr);
      ++changes;
      continue;
    }

    if (!can_replace_inst_with_undef_risk(tr, all_leaves_not_undef, DT)) continue;
    bool swapped = false;
    if (llvm::Value* synth = try_synthesize_minterm_or_maxterm(imps, strict_deps, tr_guaranteed_not_undef, tr, DT,
                                                               forbid_poison, /*allow_swap_polarity=*/false, swapped)) {
      tr->replaceAllUsesWith(synth);
      dead.push_back(tr);
      ++changes;
    }
  }

  for (llvm::TruncInst* tr : dead) {
    if (tr->use_empty()) tr->eraseFromParent();
  }
  return changes;
}

}  // namespace

bool is_bool01_val(llvm::Value* x, const llvm::DataLayout& dl) {
  if (!x || !x->getType()->isIntegerTy()) return false;
  unsigned bw = x->getType()->getIntegerBitWidth();
  if (bw == 1) return true;
  if (llvm::computeKnownBits(x, dl).countMinLeadingZeros() >= bw - 1) return true;
  return is_provably_boolean(x) == DomainCertainty::Proven;
}

// Lower `switch` instructions whose condition is a small pure `select` tree (or `zext`/`sext`
// of `i1`, optionally wrapped in total unary intrinsics like `bswap`/`bitreverse`) with constant
// leaves into a `br i1` decision tree while preserving PHI multiplicities.
uint32_t lower_select_tree_switches(llvm::Function& F, llvm::LLVMContext& ctx, const llvm::DominatorTree& DT) {
  if (F.empty()) return 0;

  llvm::SmallVector<llvm::SwitchInst*, 8> work_sw;
  for (auto& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(BB.getTerminator())) {
      llvm::Value* cond = sw->getCondition();
      for (unsigned unwrap = 0; unwrap < 4 && is_total_unary_int_intrinsic(cond); ++unwrap) {
        cond = llvm::cast<llvm::IntrinsicInst>(cond)->getArgOperand(0);
      }
      if (llvm::isa<llvm::SelectInst>(cond) ||
          (llvm::isa<llvm::ZExtInst>(cond) && llvm::cast<llvm::ZExtInst>(cond)->getSrcTy()->isIntegerTy(1)) ||
          (llvm::isa<llvm::SExtInst>(cond) && llvm::cast<llvm::SExtInst>(cond)->getSrcTy()->isIntegerTy(1))) {
        work_sw.push_back(sw);
      }
    }
  }

  uint32_t lowered = 0;
  for (llvm::SwitchInst* sw : work_sw) {
    unsigned leaves = 0;
    llvm::SmallVector<const llvm::IntrinsicInst*, 4> unary_xforms;
    auto root = build_select_tree(sw->getCondition(), sw, 0, leaves, unary_xforms);
    if (!root) continue;

    llvm::BasicBlock* orig_bb = sw->getParent();
    llvm::DenseMap<llvm::BasicBlock*, unsigned> old_succ_counts;
    for (unsigned i = 0; i < sw->getNumSuccessors(); ++i) {
      old_succ_counts[sw->getSuccessor(i)] += 1;
    }

    llvm::DenseMap<llvm::BasicBlock*, llvm::SmallVector<std::pair<llvm::PHINode*, llvm::Value*>, 8>> saved_phis;
    for (const auto& [succ, _] : old_succ_counts) {
      auto& vec = saved_phis[succ];
      for (llvm::PHINode& phi : succ->phis()) {
        int idx = phi.getBasicBlockIndex(orig_bb);
        if (idx >= 0) {
          vec.emplace_back(&phi, phi.getIncomingValue(static_cast<unsigned>(idx)));
        }
      }
    }

    sw->eraseFromParent();

    llvm::SmallVector<std::pair<llvm::BasicBlock*, llvm::BasicBlock*>, 8> new_edges;
    unsigned split_idx = 0;
    std::function<void(llvm::BasicBlock*, const SelTreeNode*)> emit_node = [&](llvm::BasicBlock* cur_bb,
                                                                               const SelTreeNode* node) {
      llvm::IRBuilder<> B(cur_bb);
      if (node->leaf_bb) {
        B.CreateBr(node->leaf_bb);
        new_edges.emplace_back(cur_bb, node->leaf_bb);
        return;
      }
      auto materialize_child = [&](const SelTreeNode* child) -> llvm::BasicBlock* {
        if (child->leaf_bb) {
          new_edges.emplace_back(cur_bb, child->leaf_bb);
          return child->leaf_bb;
        }
        llvm::BasicBlock* mid =
            llvm::BasicBlock::Create(ctx, orig_bb->getName() + ".swsel." + std::to_string(split_idx++), &F);
        emit_node(mid, child);
        return mid;
      };
      llvm::BasicBlock* t_dst = materialize_child(node->t_br.get());
      llvm::BasicBlock* f_dst = materialize_child(node->f_br.get());
      B.CreateCondBr(node->cond, t_dst, f_dst);
    };
    emit_node(orig_bb, root.get());

    llvm::DenseMap<llvm::BasicBlock*, unsigned> new_from_orig;
    for (const auto& [pred_bb, succ_bb] : new_edges) {
      if (pred_bb == orig_bb) {
        new_from_orig[succ_bb] += 1;
      } else if (auto it = saved_phis.find(succ_bb); it != saved_phis.end()) {
        for (const auto& [phi, val] : it->second) {
          phi->addIncoming(val, pred_bb);
        }
      }
    }
    for (const auto& [succ_bb, old_cnt] : old_succ_counts) {
      unsigned keep_cnt = new_from_orig.lookup(succ_bb);
      auto it = saved_phis.find(succ_bb);
      if (it == saved_phis.end()) continue;
      if (keep_cnt < old_cnt) {
        unsigned to_remove = old_cnt - keep_cnt;
        for (const auto& [phi, _] : it->second) {
          for (unsigned r = 0; r < to_remove; ++r) {
            int idx = phi->getBasicBlockIndex(orig_bb);
            if (idx >= 0) {
              phi->removeIncomingValue(static_cast<unsigned>(idx), /*DeletePHIIfEmpty=*/false);
            }
          }
          if (phi->getNumIncomingValues() == 0) {
            phi->replaceAllUsesWith(llvm::PoisonValue::get(phi->getType()));
            phi->eraseFromParent();
          }
        }
      } else if (keep_cnt > old_cnt) {
        unsigned to_add = keep_cnt - old_cnt;
        for (const auto& [phi, val] : it->second) {
          for (unsigned a = 0; a < to_add; ++a) {
            phi->addIncoming(val, orig_bb);
          }
        }
      }
    }
    ++lowered;
  }
  return lowered;
}

// Collects values in `root`'s def-use cone whose poison unconditionally propagates to `root`.
// Any replacement drawn from this set cannot introduce UB when `root` was non-poison.
llvm::DenseSet<const llvm::Value*> collect_strict_poison_deps(const llvm::Value* root) {
  llvm::DenseSet<const llvm::Value*> strict;
  if (!root) return strict;
  llvm::SmallVector<const llvm::Value*, 32> work;
  strict.insert(root);
  work.push_back(root);
  constexpr size_t kMaxWalk = 512;
  auto enqueue = [&](const llvm::Value* v) {
    if (v && !llvm::isa<llvm::Constant>(v) && strict.size() < kMaxWalk && strict.insert(v).second) {
      work.push_back(v);
    }
  };
  while (!work.empty()) {
    const llvm::Value* cur = work.pop_back_val();
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      enqueue(bo->getOperand(0));
      enqueue(bo->getOperand(1));
    } else if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur)) {
      enqueue(ic->getOperand(0));
      enqueue(ic->getOperand(1));
    } else if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
      const unsigned opc = ci->getOpcode();
      if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc ||
          opc == llvm::Instruction::BitCast) {
        enqueue(ci->getOperand(0));
      }
    } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      enqueue(sel->getCondition());
      if (const auto* cond_ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getCondition())) {
        enqueue(cond_ci->isOne() ? sel->getTrueValue() : sel->getFalseValue());
      } else if (sel->getTrueValue() == sel->getFalseValue()) {
        enqueue(sel->getTrueValue());
      }
    }
  }
  return strict;
}

// Returns true iff replacing `orig` with a value whose `isGuaranteedNotToBeUndef` status is
// `repl_guaranteed_not_undef` cannot introduce `undef`-driven UB or multi-use `undef` desync.
bool can_replace_inst_with_undef_risk(const llvm::Instruction* orig, bool repl_guaranteed_not_undef,
                                      const llvm::DominatorTree& DT) {
  if (repl_guaranteed_not_undef) return true;
  if (!orig || llvm::isGuaranteedNotToBeUndef(orig, nullptr, orig, &DT)) return false;
  if (!orig->hasOneUse()) return false;
  const llvm::Use& U = *orig->use_begin();
  const llvm::User* usr = U.getUser();
  if (!usr) return false;
  if (llvm::isa<llvm::BranchInst>(usr) || llvm::isa<llvm::SwitchInst>(usr) || llvm::isa<llvm::IndirectBrInst>(usr) ||
      llvm::isa<llvm::LoadInst>(usr) || llvm::isa<llvm::AtomicRMWInst>(usr) ||
      llvm::isa<llvm::AtomicCmpXchgInst>(usr) || llvm::isa<llvm::ResumeInst>(usr)) {
    return false;
  }
  if (llvm::isa<llvm::StoreInst>(usr)) {
    if (U.getOperandNo() == 1) return false;
  }
  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(usr)) {
    const unsigned opc = bo->getOpcode();
    if (U.getOperandNo() == 1 && (opc == llvm::Instruction::UDiv || opc == llvm::Instruction::SDiv ||
                                  opc == llvm::Instruction::URem || opc == llvm::Instruction::SRem)) {
      return false;
    }
  }
  if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(usr)) {
    if (!cb->isArgOperand(&U)) return false;
    if (cb->paramHasAttr(cb->getArgOperandNo(&U), llvm::Attribute::NoUndef)) return false;
  }
  if (llvm::isa<llvm::ReturnInst>(usr)) {
    if (orig->getFunction() && orig->getFunction()->hasRetAttribute(llvm::Attribute::NoUndef)) {
      return false;
    }
  }
  return true;
}

// Returns true iff collapsing/rewriting the boolean cone rooted at `root` (evaluated at `ctx_inst`)
// is sound with respect to LLVM `undef`:
// - Every potentially-`undef` internal instruction (other than `root`) has all uses inside `internal_insts`.
// - If multiple distinct leaf values share the same canonical bit-0 key whose root value may be
//   `undef`, every such colliding instruction leaf has all uses inside `internal_insts`.
// - When `pred_leaf_nodes` is provided (cross-block truth-table entailment), any leaf value of `root`
//   that differs from `pred`'s leaf value(s) for a potentially-`undef` basis key must have all uses
//   inside `internal_insts`.
// - When `exclusive_root_user` is provided (e.g., `br` in `simplify_boolean_cone_branches` which
//   rewrites only `br->setCondition(...)` instead of `replaceAllUsesWith`), a potentially-`undef`
//   `root` must also have all of its users inside `internal_insts` or equal to `exclusive_root_user`.
bool is_cone_undef_exclusive(const llvm::Value* root, const llvm::Instruction* ctx_inst,
                             const std::vector<std::pair<const llvm::Value*, uint32_t>>& leaf_nodes,
                             const std::vector<const llvm::Value*>& leaf_keys,
                             const std::vector<const llvm::Instruction*>& internal_insts, const llvm::DominatorTree& DT,
                             const std::vector<std::pair<const llvm::Value*, uint32_t>>* pred_leaf_nodes,
                             const llvm::Instruction* exclusive_root_user) {
  llvm::DenseSet<const llvm::Value*> cone_set;
  cone_set.reserve(internal_insts.size() * 2);
  for (const llvm::Instruction* inst : internal_insts) {
    cone_set.insert(inst);
  }

  llvm::DenseMap<uint32_t, llvm::SmallVector<const llvm::Value*, 2>> leaves_by_bit;
  for (const auto& [lv, bit] : leaf_nodes) {
    if (lv) leaves_by_bit[bit].push_back(lv);
  }

  llvm::DenseSet<const llvm::Value*> maybe_undef;
  for (const auto& [bit, lvs] : leaves_by_bit) {
    const llvm::Value* key = (bit < leaf_keys.size()) ? leaf_keys[bit] : nullptr;
    const bool key_not_undef = key && llvm::isGuaranteedNotToBeUndef(key, nullptr, ctx_inst, &DT);

    // Distinct leaf instructions collapsed onto the same potentially-`undef` canonical key can
    // evaluate to independent concrete bits; none may be observed outside `cone_set`.
    if (lvs.size() >= 2 && !key_not_undef) {
      for (const llvm::Value* lv : lvs) {
        maybe_undef.insert(lv);
        if (const auto* li = llvm::dyn_cast<llvm::Instruction>(lv)) {
          for (const llvm::User* u : li->users()) {
            if (!cone_set.contains(u)) return false;
          }
        }
      }
    }

    for (const llvm::Value* lv : lvs) {
      if (!llvm::isGuaranteedNotToBeUndef(lv, nullptr, ctx_inst, &DT)) {
        maybe_undef.insert(lv);
      }
      // Cross-block entailment: if `lv` is a distinct instruction from `pred`'s leaf(s) for a
      // potentially-`undef` basis key, `lv` can take an independent concrete bit from `pred`.
      if (pred_leaf_nodes && !key_not_undef) {
        bool matches_pred_leaf = false;
        for (const auto& [plv, pbit] : *pred_leaf_nodes) {
          if (pbit == bit && plv == lv) {
            matches_pred_leaf = true;
            break;
          }
        }
        if (!matches_pred_leaf) {
          maybe_undef.insert(lv);
          if (const auto* li = llvm::dyn_cast<llvm::Instruction>(lv)) {
            for (const llvm::User* u : li->users()) {
              if (!cone_set.contains(u)) return false;
            }
          }
        }
      }
    }
  }
  if (maybe_undef.empty()) return true;

  for (const llvm::Instruction* inst : internal_insts) {
    bool deps_undef = false;
    for (const llvm::Value* op : inst->operands()) {
      if (maybe_undef.contains(op)) {
        deps_undef = true;
        break;
      }
    }
    if (!deps_undef) continue;
    maybe_undef.insert(inst);
    if (inst == root) {
      if (!exclusive_root_user) continue;
      for (const llvm::User* u : inst->users()) {
        if (!cone_set.contains(u) && u != exclusive_root_user) return false;
      }
      continue;
    }
    for (const llvm::User* u : inst->users()) {
      if (!cone_set.contains(u)) return false;
    }
  }
  return true;
}

// Returns true iff `internal_insts` contains any `SelectInst` with a non-constant condition
// (which can turn an `undef` condition into a concrete arm value).
bool cone_has_nonconst_select(const std::vector<const llvm::Instruction*>& internal_insts) {
  for (const llvm::Instruction* inst : internal_insts) {
    if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst);
        sel && !llvm::isa<llvm::Constant>(sel->getCondition())) {
      return true;
    }
  }
  return false;
}

// Exhaustively evaluates pure, poison-free, non-`freeze` integer expressions (`<= 64` bits)
// driven by a single narrow-domain leaf `L` (domain size `2..256`) inside `icmp eq/ne lhs, C`,
// folding unsatisfiable/tautological compares to constants and unique-hit compares to `icmp eq/ne L, w`.
uint32_t fold_narrow_domain_icmps(llvm::Function& F, llvm::LLVMContext& ctx, const llvm::DominatorTree& DT) {
  if (F.empty()) return 0;

  struct LeafWalkRes {
    enum Kind : uint8_t { Invalid, ConstOnly, SingleLeaf } kind = Invalid;
    llvm::Value* leaf = nullptr;
    bool saw_select = false;
  };

  auto find_single_leaf = [&](llvm::Value* lhs, const llvm::Instruction* cmp, bool stop_at_inner_bounded,
                              bool& out_saw_select) -> llvm::Value* {
    out_saw_select = false;
    constexpr unsigned kMaxDepth = 24;
    constexpr unsigned kMaxInternalNodes = 64;
    llvm::DenseMap<llvm::Value*, LeafWalkRes> memo;
    llvm::DenseSet<llvm::Value*> active;
    unsigned visited_internal = 0;

    auto merge = [](LeafWalkRes a, LeafWalkRes b) -> LeafWalkRes {
      if (a.kind == LeafWalkRes::Invalid || b.kind == LeafWalkRes::Invalid) return {};
      if (a.kind == LeafWalkRes::ConstOnly) return {b.kind, b.leaf, a.saw_select || b.saw_select};
      if (b.kind == LeafWalkRes::ConstOnly) return {a.kind, a.leaf, a.saw_select || b.saw_select};
      if (a.leaf != b.leaf) return {};
      return {LeafWalkRes::SingleLeaf, a.leaf, a.saw_select || b.saw_select};
    };

    std::function<LeafWalkRes(llvm::Value*, unsigned)> walk = [&](llvm::Value* v, unsigned depth) -> LeafWalkRes {
      if (!v || depth > kMaxDepth) return {};
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        if (ci->getBitWidth() > 64) return {};
        return {LeafWalkRes::ConstOnly, nullptr, false};
      }
      if (llvm::isa<llvm::Constant>(v) || llvm::isa<llvm::FreezeInst>(v)) return {};
      if (!v->getType()->isIntegerTy() || v->getType()->getIntegerBitWidth() > 64) return {};
      if (auto it = memo.find(v); it != memo.end()) return it->second;

      const bool is_leaf_cand = (v != lhs) && is_narrow_domain_leaf(v, cmp, DT);
      if (is_leaf_cand && stop_at_inner_bounded) {
        LeafWalkRes r{LeafWalkRes::SingleLeaf, v, false};
        memo[v] = r;
        return r;
      }
      if (!active.insert(v).second) return {};
      auto finish = [&](LeafWalkRes r) -> LeafWalkRes {
        active.erase(v);
        memo[v] = r;
        return r;
      };
      if (visited_internal >= kMaxInternalNodes) {
        if (!stop_at_inner_bounded && is_leaf_cand) {
          return finish({LeafWalkRes::SingleLeaf, v, false});
        }
        return finish({});
      }
      ++visited_internal;

      LeafWalkRes res{};
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        const unsigned opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Mul ||
            opc == llvm::Instruction::Xor || opc == llvm::Instruction::Or || opc == llvm::Instruction::And ||
            opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) {
          res = merge(walk(bo->getOperand(0), depth + 1), walk(bo->getOperand(1), depth + 1));
        }
      } else if (llvm::isa<llvm::ZExtInst>(v) || llvm::isa<llvm::SExtInst>(v) || llvm::isa<llvm::TruncInst>(v)) {
        auto* ci = llvm::cast<llvm::CastInst>(v);
        if (ci->getSrcTy()->isIntegerTy() && ci->getSrcTy()->getIntegerBitWidth() <= 64) {
          res = walk(ci->getOperand(0), depth + 1);
        }
      } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
        if (ic->getOperand(0)->getType()->isIntegerTy() && ic->getOperand(0)->getType()->getIntegerBitWidth() <= 64) {
          res = merge(walk(ic->getOperand(0), depth + 1), walk(ic->getOperand(1), depth + 1));
        }
      } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
        if (!llvm::isa<llvm::Constant>(sel->getCondition()) && sel->getCondition()->getType()->isIntegerTy(1)) {
          LeafWalkRes rc = walk(sel->getCondition(), depth + 1);
          // Require the select condition itself to depend on the single leaf so constant-evaluated
          // conditions cannot hide poison in an untaken arm or bypass leaf poison propagation.
          if (rc.kind == LeafWalkRes::SingleLeaf) {
            LeafWalkRes rt = walk(sel->getTrueValue(), depth + 1);
            LeafWalkRes rf = walk(sel->getFalseValue(), depth + 1);
            res = merge(rc, merge(rt, rf));
            if (res.kind != LeafWalkRes::Invalid) {
              res.saw_select = true;
            }
          }
        }
      } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
        const unsigned arity = ir::scalar_intrinsic_value_arity(ii);
        if (arity > 0) {
          res = {LeafWalkRes::ConstOnly, nullptr, false};
          for (unsigned a = 0; a < arity && res.kind != LeafWalkRes::Invalid; ++a) {
            res = merge(res, walk(ii->getArgOperand(a), depth + 1));
          }
        }
      }

      if (!stop_at_inner_bounded && is_leaf_cand && res.kind == LeafWalkRes::Invalid) {
        res = {LeafWalkRes::SingleLeaf, v, false};
      }
      return finish(res);
    };

    LeafWalkRes root_res = walk(lhs, 0);
    if (root_res.kind != LeafWalkRes::SingleLeaf || !root_res.leaf || root_res.leaf == lhs) {
      return nullptr;
    }
    out_saw_select = root_res.saw_select;
    return root_res.leaf;
  };

  llvm::SmallVector<llvm::ICmpInst*, 32> work;
  for (llvm::BasicBlock& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    for (llvm::Instruction& I : BB) {
      if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I); ic && ic->isEquality() && !ic->use_empty()) {
        work.push_back(ic);
      }
    }
  }

  uint32_t changes = 0;
  for (llvm::ICmpInst* orig_cmp : work) {
    llvm::ICmpInst* cur_cmp = orig_cmp;
    for (unsigned round = 0; round < 4 && cur_cmp && !cur_cmp->use_empty(); ++round) {
      if (!cur_cmp->isEquality() || !cur_cmp->getOperand(0)->getType()->isIntegerTy()) break;
      const unsigned bw = cur_cmp->getOperand(0)->getType()->getIntegerBitWidth();
      if (bw <= 1 || bw > 64) break;

      llvm::Value* lhs = nullptr;
      llvm::ConstantInt* rhs_c = nullptr;
      if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(cur_cmp->getOperand(1));
          c1 && !llvm::isa<llvm::Constant>(cur_cmp->getOperand(0))) {
        lhs = cur_cmp->getOperand(0);
        rhs_c = c1;
      } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(cur_cmp->getOperand(0));
                 c0 && !llvm::isa<llvm::Constant>(cur_cmp->getOperand(1))) {
        lhs = cur_cmp->getOperand(1);
        rhs_c = c0;
      } else {
        break;
      }

      llvm::ICmpInst* next_cmp = nullptr;
      bool rewrote = false;
      llvm::Value* tried_leaf = nullptr;

      for (bool stop_inner : {true, false}) {
        bool saw_select = false;
        llvm::Value* leaf = find_single_leaf(lhs, cur_cmp, stop_inner, saw_select);
        if (!leaf || leaf == tried_leaf) continue;
        tried_leaf = leaf;

        llvm::SmallVector<llvm::APInt, 256> domain;
        if (!enumerate_narrow_leaf_domain(leaf, domain)) continue;

        llvm::DenseMap<llvm::Value*, llvm::APInt> env;
        uint32_t hits = 0;
        llvm::APInt last_hit(leaf->getType()->getIntegerBitWidth(), 0);
        bool eval_ok = true;
        for (const llvm::APInt& v : domain) {
          env[leaf] = v;
          bool may_poison = false;
          bool is_poison = false;
          auto res = passes::try_eval_under_env(lhs, env, &may_poison, &is_poison);
          if (!res || may_poison || is_poison) {
            eval_ok = false;
            break;
          }
          if (*res == rhs_c->getValue()) {
            ++hits;
            last_hit = v;
          }
        }
        if (!eval_ok) continue;

        const bool is_eq = (cur_cmp->getPredicate() == llvm::ICmpInst::ICMP_EQ);
        if (hits == 0) {
          cur_cmp->replaceAllUsesWith(llvm::ConstantInt::getBool(ctx, !is_eq));
          cur_cmp->eraseFromParent();
          ++changes;
          rewrote = true;
          break;
        }
        if (hits == domain.size()) {
          cur_cmp->replaceAllUsesWith(llvm::ConstantInt::getBool(ctx, is_eq));
          cur_cmp->eraseFromParent();
          ++changes;
          rewrote = true;
          break;
        }
        if (hits == 1) {
          if (auto* li = llvm::dyn_cast<llvm::Instruction>(leaf); li && !DT.dominates(li, cur_cmp)) continue;
          if (saw_select && !llvm::isGuaranteedNotToBeUndef(leaf, /*AC=*/nullptr, cur_cmp, &DT)) continue;
          llvm::IRBuilder<> B(cur_cmp);
          auto* repl = llvm::cast<llvm::ICmpInst>(
              B.CreateICmp(cur_cmp->getPredicate(), leaf, llvm::ConstantInt::get(leaf->getType(), last_hit)));
          cur_cmp->replaceAllUsesWith(repl);
          cur_cmp->eraseFromParent();
          ++changes;
          rewrote = true;
          next_cmp = repl;
          break;
        }
      }
      if (!rewrote) break;
      cur_cmp = next_cmp;
    }
  }
  return changes;
}

// Simplifies conditional branches whose condition is a finite boolean-cone expression
// (for example, `icmp eq (add (mul %b01, C1), (select (%b01 == 0), C2, C3)), T`) back to
// a constant, an equivalent dominating `{0, 1}` condition, or a strictly smaller canonical
// minterm/maxterm (`and`/`or` chain over 2..4 leaves) so downstream edge propagation and
// specialization see the underlying boolean predicate directly.
uint32_t simplify_boolean_cone_branches(llvm::Function& F, llvm::LLVMContext& ctx, const llvm::DominatorTree& DT,
                                        const llvm::DataLayout& dl) {
  if (F.empty()) return 0;

  uint32_t changes = simplify_boolean_cone_truncs(F, ctx, DT);

  auto classify_tier = [&](const llvm::Value* v) -> int {
    if (v->getType()->isIntegerTy(1)) {
      if (llvm::isa<llvm::Argument>(v) || llvm::isa<llvm::LoadInst>(v) || llvm::isa<llvm::CallBase>(v) ||
          llvm::isa<llvm::PHINode>(v)) {
        return 0;
      }
      if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
        const llvm::Value* src = tr->getOperand(0);
        if (src->getType()->isIntegerTy(1) || is_provably_boolean(src) == DomainCertainty::Proven) {
          return 0;
        }
      }
      if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
        const llvm::Value* lhs = ic->getOperand(0);
        const llvm::Value* rhs = ic->getOperand(1);
        const llvm::Value* nc = nullptr;
        if (llvm::isa<llvm::ConstantInt>(rhs) && !llvm::isa<llvm::Constant>(lhs)) {
          nc = lhs;
        } else if (llvm::isa<llvm::ConstantInt>(lhs) && !llvm::isa<llvm::Constant>(rhs)) {
          nc = rhs;
        }
        if (nc && (is_simple_scalar_leaf(nc) ||
                   (nc->getType()->isIntegerTy() &&
                    (nc->getType()->isIntegerTy(1) || is_provably_boolean(nc) == DomainCertainty::Proven)))) {
          return 1;
        }
        return 4;
      }
      return 3;
    }
    if (is_simple_scalar_leaf(v)) return 2;
    return 5;
  };

  for (llvm::BasicBlock& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!br || !br->isConditional() || br->getSuccessor(0) == br->getSuccessor(1)) continue;
    llvm::Value* cond = br->getCondition();
    if (!cond || !cond->getType()->isIntegerTy(1) || is_already_simple_branch_cond(cond)) continue;

    BooleanConeImplications imps = analyze_boolean_cone_implications(
        cond, 2, [](const llvm::APInt& v) -> int32_t { return v.isOne() ? 1 : 0; }, /*max_leaves=*/12, &DT);
    if (!imps.is_proven() || imps.buckets.size() != 2) continue;
    if (!is_cone_undef_exclusive(cond, br, imps.leaf_nodes, imps.leaf_keys, imps.internal_insts, DT,
                                 /*pred_leaf_nodes=*/nullptr, /*exclusive_root_user=*/br)) {
      continue;
    }

    const BooleanConeBucket& b0 = imps.buckets[0];
    const BooleanConeBucket& b1 = imps.buckets[1];
    if (!b1.reachable && b0.reachable) {
      br->setCondition(llvm::ConstantInt::getFalse(ctx));
      ++changes;
      continue;
    }
    if (!b0.reachable && b1.reachable) {
      br->setCondition(llvm::ConstantInt::getTrue(ctx));
      ++changes;
      continue;
    }
    if (!b0.reachable || !b1.reachable) continue;

    const llvm::DenseSet<const llvm::Value*> strict_deps = collect_strict_poison_deps(cond);
    const bool has_nonconst_select = cone_has_nonconst_select(imps.internal_insts);
    llvm::DenseMap<const llvm::Value*, llvm::APInt> b0_map;
    b0_map.reserve(b0.implied_consts.size());
    for (const auto& [cv, ap] : b0.implied_consts) {
      b0_map.try_emplace(cv, ap);
    }
    llvm::DenseMap<const llvm::Value*, llvm::APInt> b1_map;
    if (has_nonconst_select) {
      b1_map.reserve(b1.implied_consts.size());
      for (const auto& [cv, ap] : b1.implied_consts) {
        b1_map.try_emplace(cv, ap);
      }
    }

    llvm::Value* best = nullptr;
    int best_tier = 100;
    bool best_c1_is_zero = false;
    for (const auto& [cv, c1] : b1.implied_consts) {
      if (!cv || cv == cond || llvm::isa<llvm::Constant>(cv) || !cv->getType()->isIntegerTy()) continue;
      if (!strict_deps.contains(cv)) continue;
      auto it0 = b0_map.find(cv);
      if (it0 == b0_map.end()) continue;
      const llvm::APInt& c0 = it0->second;
      if (c0.getBitWidth() != c1.getBitWidth() || c0 == c1) continue;
      const bool zero_to_one = c0.isZero() && c1.isOne();
      const bool one_to_zero = c0.isOne() && c1.isZero();
      if (!zero_to_one && !one_to_zero) continue;
      if (!cv->getType()->isIntegerTy(1) &&
          (!is_simple_scalar_leaf(cv) || is_provably_boolean(cv) != DomainCertainty::Proven)) {
        continue;
      }

      auto* mv = const_cast<llvm::Value*>(cv);
      if (auto* vi = llvm::dyn_cast<llvm::Instruction>(mv); vi && !DT.dominates(vi, br)) continue;
      if (has_nonconst_select && !llvm::isGuaranteedNotToBeUndef(mv, nullptr, br, &DT) &&
          !has_unshielded_undef_path_to_root(mv, cond, imps, b0_map, b1_map, dl)) {
        continue;
      }

      const int tier = classify_tier(mv);
      const bool better = !best || tier < best_tier || (tier == best_tier && best_c1_is_zero && !one_to_zero);
      if (better) {
        best = mv;
        best_tier = tier;
        best_c1_is_zero = one_to_zero;
      }
    }

    if (best) {
      if (best->getType()->isIntegerTy(1)) {
        br->setCondition(best);
        if (best_c1_is_zero) {
          br->swapSuccessors();
        }
      } else {
        llvm::IRBuilder<> B(br);
        llvm::Value* new_cmp = B.CreateICmp(best_c1_is_zero ? llvm::ICmpInst::ICMP_EQ : llvm::ICmpInst::ICMP_NE, best,
                                            llvm::ConstantInt::get(best->getType(), 0), "bcp.cond");
        br->setCondition(new_cmp);
      }
      ++changes;
      continue;
    }

    bool swapped = false;
    if (llvm::Value* synth = try_synthesize_minterm_or_maxterm(imps, strict_deps, /*orig_guaranteed_not_undef=*/false,
                                                               br, DT, /*forbid_poison=*/false,
                                                               /*allow_swap_polarity=*/true, swapped)) {
      br->setCondition(synth);
      if (swapped) {
        br->swapSuccessors();
      }
      ++changes;
    }
  }
  return changes;
}

// Sink pure, speculatively-safe, non-memory-reading instructions into single-predecessor
// successors when every use is dominated by that successor.
uint32_t sink_pure_to_single_pred_succ(llvm::Function& F, const llvm::DominatorTree& DT) {
  if (F.empty()) return 0;
  uint32_t moved = 0;
  llvm::ReversePostOrderTraversal<llvm::Function*> rpot(&F);
  for (llvm::BasicBlock* BB : rpot) {
    llvm::Instruction* term = BB->getTerminator();
    if (!term || term->getNumSuccessors() < 2) continue;
    llvm::SmallVector<llvm::BasicBlock*, 4> cand_succs;
    for (llvm::BasicBlock* succ : llvm::successors(BB)) {
      if (succ != BB && succ->getSinglePredecessor() == BB &&
          std::find(cand_succs.begin(), cand_succs.end(), succ) == cand_succs.end()) {
        cand_succs.push_back(succ);
      }
    }
    if (cand_succs.empty()) continue;

    llvm::SmallVector<llvm::Instruction*, 32> rev_insts;
    for (auto it = BB->rbegin(); it != BB->rend(); ++it) {
      llvm::Instruction* I = &*it;
      if (!I->isTerminator() && !llvm::isa<llvm::PHINode>(I)) {
        rev_insts.push_back(I);
      }
    }
    for (llvm::Instruction* I : rev_insts) {
      if (I->use_empty() || I->isEHPad() || llvm::isa<llvm::AllocaInst>(I) || I->mayHaveSideEffects() ||
          I->mayReadFromMemory() || !llvm::isSafeToSpeculativelyExecute(I)) {
        continue;
      }
      llvm::BasicBlock* sink_target = nullptr;
      for (llvm::BasicBlock* succ : cand_succs) {
        bool all_in_succ = true;
        for (const llvm::Use& U : I->uses()) {
          auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
          if (!ui) {
            all_in_succ = false;
            break;
          }
          llvm::BasicBlock* use_bb = ui->getParent();
          if (auto* phi = llvm::dyn_cast<llvm::PHINode>(ui)) {
            use_bb = phi->getIncomingBlock(U);
          }
          if (!DT.dominates(succ, use_bb)) {
            all_in_succ = false;
            break;
          }
        }
        if (all_in_succ) {
          sink_target = succ;
          break;
        }
      }
      if (sink_target && !sink_target->isEHPad() && sink_target->getFirstInsertionPt() != sink_target->end()) {
        I->moveBefore(*sink_target, sink_target->getFirstInsertionPt());
        ++moved;
      }
    }
  }
  return moved;
}

}  // namespace karyo::passes::bcp_detail
