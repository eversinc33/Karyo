#include "smt_internal.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/smt.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/smt_ir_eval.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo {

using namespace smt_detail;

namespace {

constexpr size_t kMaxConditionInsts = 256;
constexpr unsigned kMaxUndecidedQueries = 3;
constexpr size_t kMaxRefutingSolvers = 8;
constexpr size_t kMaxCompoundThresholdInputs = 6;

constexpr std::array<llvm::CmpInst::Predicate, 10> kAllPredicates = {
    llvm::CmpInst::ICMP_EQ,  llvm::CmpInst::ICMP_NE,  llvm::CmpInst::ICMP_ULT, llvm::CmpInst::ICMP_ULE,
    llvm::CmpInst::ICMP_UGT, llvm::CmpInst::ICMP_UGE, llvm::CmpInst::ICMP_SLT, llvm::CmpInst::ICMP_SLE,
    llvm::CmpInst::ICMP_SGT, llvm::CmpInst::ICMP_SGE,
};
constexpr std::array<llvm::CmpInst::Predicate, 4> kZeroPredicates = {
    llvm::CmpInst::ICMP_EQ,
    llvm::CmpInst::ICMP_NE,
    llvm::CmpInst::ICMP_SLT,
    llvm::CmpInst::ICMP_SGE,
};

struct OperandPair {
  const llvm::Value* lhs = nullptr;
  const llvm::Value* rhs = nullptr;
  bool against_zero = false;
  const llvm::ConstantInt* lhs_offset = nullptr;
  const llvm::ConstantInt* rhs_offset = nullptr;
  bool allow_reach_guards = true;
};

bool is_undef_or_poison(const llvm::Value* v) {
  return !v || llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v);
}

bool is_condition_inst(const llvm::Value* v) {
  if (!v || !v->getType()->isIntegerTy()) return false;
  if (llvm::isa<llvm::BinaryOperator>(v) || llvm::isa<llvm::ICmpInst>(v) || llvm::isa<llvm::SelectInst>(v)) {
    return true;
  }
  const auto* cast = llvm::dyn_cast<llvm::CastInst>(v);
  return cast && cast->getSrcTy()->isIntegerTy();
}

bool dominates_anchor(const llvm::Value* v, const llvm::Instruction* anchor, const llvm::DominatorTree& DT) {
  if (!v || !anchor) return false;
  if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
    return inst->getFunction() == anchor->getFunction() && inst != anchor && DT.dominates(inst, anchor);
  }
  if (const auto* arg = llvm::dyn_cast<llvm::Argument>(v)) {
    return arg->getParent() == anchor->getFunction();
  }
  return llvm::isa<llvm::ConstantInt>(v);
}

using MergeRegionCache = llvm::DenseMap<const llvm::PHINode*, std::optional<AcyclicMergeRegion>>;

const std::optional<AcyclicMergeRegion>& get_merge_region(const llvm::PHINode* phi, const llvm::DominatorTree& DT,
                                                          MergeRegionCache& cache) {
  auto [it, inserted] = cache.try_emplace(phi, std::nullopt);
  if (inserted && phi && phi->getType()->isIntegerTy() && phi->getType()->getIntegerBitWidth() <= 64) {
    it->second = collect_acyclic_merge_region(*phi, DT);
  }
  return it->second;
}

/// Returns true iff `v == poison` guarantees that either `cond` or a conditional branch condition
/// strictly dominating `br` evaluates to `poison` (so execution already triggers immediate UB
/// whenever `v` is poison). `FreezeInst` never propagates poison, `SelectInst` propagates poison
/// only from its condition operand, and an acyclic merge `PHINode` propagates poison only when
/// every reachable incoming value is poisoned.
bool must_propagate_poison_to_ub(const llvm::Value* v, const llvm::SmallPtrSetImpl<const llvm::Value*>& ub_sinks,
                                 const std::vector<const llvm::Instruction*>& topo_insts,
                                 const MergeRegionCache& merge_regions) {
  if (ub_sinks.contains(v)) return true;
  llvm::SmallPtrSet<const llvm::Value*, 32> poisoned;
  poisoned.insert(v);
  for (const llvm::Instruction* inst : topo_insts) {
    if (llvm::isa<llvm::FreezeInst>(inst)) continue;
    bool prop = false;
    if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
      prop = poisoned.contains(sel->getCondition());
    } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
      if (auto mit = merge_regions.find(phi);
          mit != merge_regions.end() && mit->second && !mit->second->inc_edges.empty()) {
        prop = true;
        for (const auto& [ibb, inc] : mit->second->inc_edges) {
          (void)ibb;
          if (!poisoned.contains(inc)) {
            prop = false;
            break;
          }
        }
      }
    } else if (llvm::isa<llvm::BinaryOperator>(inst) || llvm::isa<llvm::CastInst>(inst) ||
               llvm::isa<llvm::ICmpInst>(inst)) {
      for (const llvm::Use& op : inst->operands()) {
        if (poisoned.contains(op.get())) {
          prop = true;
          break;
        }
      }
    }
    if (prop) poisoned.insert(inst);
  }
  for (const llvm::Value* sink : ub_sinks) {
    if (poisoned.contains(sink)) return true;
  }
  return false;
}

bool safe_to_evaluate_at_anchor(const llvm::Value* v, const llvm::SmallPtrSetImpl<const llvm::Value*>& ub_sinks,
                                const llvm::Instruction* anchor, const llvm::DominatorTree& DT,
                                const std::vector<const llvm::Instruction*>& topo_insts,
                                const MergeRegionCache& merge_regions) {
  if (llvm::isa<llvm::ConstantInt>(v)) return true;
  if (llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, anchor, &DT)) return true;
  return must_propagate_poison_to_ub(v, ub_sinks, topo_insts, merge_regions);
}

/// Collects the operands of `v` that `ConeOfInfluenceBuilder::eval_cone` recursively expands
/// (binary ops, casts, icmps, selects, GEPs, extractvalue over overflow intrinsics, pure scalar
/// intrinsics, acyclic merge PHIs, and non-region CFG-acyclic PHIs). Returns false if `v` is
/// treated as a leaf (or `FreezeInst`).
bool collect_smt_expanded_operands(const llvm::Value* v, llvm::SmallVectorImpl<const llvm::Value*>& out,
                                   const llvm::DominatorTree& DT, MergeRegionCache& merge_regions) {
  if (!v || llvm::isa<llvm::Constant>(v) || llvm::isa<llvm::FreezeInst>(v)) return false;
  if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
    const auto& reg = get_merge_region(phi, DT, merge_regions);
    if (reg) {
      for (const auto& [ibb, inc] : reg->inc_edges) {
        (void)ibb;
        out.push_back(inc);
      }
      for (const llvm::BasicBlock* u : reg->topo) {
        const auto* ubr = llvm::cast<llvm::BranchInst>(u->getTerminator());
        if (ubr->isConditional() && ubr->getSuccessor(0) != ubr->getSuccessor(1)) {
          out.push_back(ubr->getCondition());
        }
      }
      return true;
    }
    if (phi->getType()->isIntegerTy() && phi->getType()->getIntegerBitWidth() <= 64 &&
        phi->getNumIncomingValues() > 0 && phi->getNumIncomingValues() <= 16) {
      llvm::SmallVector<const llvm::Value*, 8> uniq_inc;
      if (is_cfg_acyclic_phi(*phi, &uniq_inc)) {
        for (const llvm::Value* inc : uniq_inc) {
          out.push_back(inc);
        }
        return true;
      }
    }
    return false;
  }
  if (llvm::isa<llvm::BinaryOperator>(v) || llvm::isa<llvm::ICmpInst>(v) || llvm::isa<llvm::SelectInst>(v) ||
      llvm::isa<llvm::CastInst>(v) || llvm::isa<llvm::GEPOperator>(v)) {
    const auto* usr = llvm::cast<llvm::User>(v);
    for (const llvm::Use& op : usr->operands()) {
      out.push_back(op.get());
    }
    return true;
  }
  if (const auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(v)) {
    if (const auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand())) {
      for (const llvm::Use& arg : intr->args()) {
        out.push_back(arg.get());
      }
      return true;
    }
    return false;
  }
  if (const auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
    for (const llvm::Use& arg : intr->args()) {
      out.push_back(arg.get());
    }
    return true;
  }
  return false;
}

/// Collects all non-constant leaf values (plus visited `PHINode`s) reached by expanding `roots`
/// through `collect_smt_expanded_operands` and `FreezeInst` operands. When `stop_at_freezes` is
/// null (collecting guard leaves), every visited `FreezeInst` is recorded in `out_leaves` and its
/// operand is traversed; when non-null (collecting pair leaves), a `FreezeInst` already present in
/// `*stop_at_freezes` is the exact same frozen value and stops traversal, whereas any other
/// `FreezeInst` traverses its operand so distinct freezes or frozen-vs-unfrozen pairs are caught.
void collect_expanded_leaves(const llvm::SmallVectorImpl<const llvm::Value*>& roots, const llvm::DominatorTree& DT,
                             MergeRegionCache& merge_regions, llvm::SmallPtrSetImpl<const llvm::Value*>& out_leaves,
                             bool& out_overflow,
                             const llvm::SmallPtrSetImpl<const llvm::Value*>* stop_at_freezes = nullptr) {
  llvm::SmallPtrSet<const llvm::Value*, 32> visited;
  llvm::SmallPtrSet<const llvm::Value*, 32> in_stack;
  size_t seen = 0;
  out_overflow = false;

  auto dfs = [&](auto& self, const llvm::Value* v) -> void {
    if (out_overflow || !v || llvm::isa<llvm::Constant>(v)) return;
    if (in_stack.contains(v)) {
      out_overflow = true;
      return;
    }
    if (!visited.insert(v).second) return;
    if (++seen > kMaxConditionInsts) {
      out_overflow = true;
      return;
    }
    if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      if (stop_at_freezes && stop_at_freezes->contains(fi)) return;
      if (!stop_at_freezes) {
        out_leaves.insert(fi);
      }
      in_stack.insert(v);
      self(self, fi->getOperand(0));
      in_stack.erase(v);
      return;
    }
    if (llvm::isa<llvm::PHINode>(v)) {
      out_leaves.insert(v);
    }
    in_stack.insert(v);
    llvm::SmallVector<const llvm::Value*, 4> ops;
    if (collect_smt_expanded_operands(v, ops, DT, merge_regions)) {
      for (const llvm::Value* op : ops) {
        self(self, op);
        if (out_overflow) break;
      }
    } else {
      out_leaves.insert(v);
    }
    in_stack.erase(v);
  };
  for (const llvm::Value* root : roots) {
    dfs(dfs, root);
    if (out_overflow) return;
  }
}

/// Returns true iff `(lhs, rhs)` contains any possibly-`undef` leaf that also appears in
/// `guard_leaves` (or fails closed when `guard_overflow` / pair expansion overflows and a
/// possibly-`undef` leaf exists in `(lhs, rhs)`).
bool pair_shares_possible_undef_with_roots(const llvm::Value* lhs, const llvm::Value* rhs,
                                           const llvm::Instruction* anchor, const llvm::DominatorTree& DT,
                                           MergeRegionCache& merge_regions,
                                           const llvm::SmallPtrSetImpl<const llvm::Value*>& guard_leaves,
                                           bool guard_overflow) {
  if (!guard_overflow && guard_leaves.empty()) return false;
  llvm::SmallVector<const llvm::Value*, 2> roots;
  if (lhs) roots.push_back(lhs);
  if (rhs) roots.push_back(rhs);
  llvm::SmallPtrSet<const llvm::Value*, 16> pair_leaves;
  llvm::SmallPtrSet<const llvm::Value*, 1> empty_freezes;
  bool pair_overflow = false;
  collect_expanded_leaves(roots, DT, merge_regions, pair_leaves, pair_overflow,
                          guard_overflow ? &empty_freezes : &guard_leaves);
  if (pair_overflow) return true;
  for (const llvm::Value* leaf : pair_leaves) {
    if (llvm::isGuaranteedNotToBeUndefOrPoison(leaf, /*AC=*/nullptr, anchor, &DT)) continue;
    if (guard_overflow || guard_leaves.contains(leaf)) return true;
  }
  return false;
}

/// Checks whether evaluating the replacement `icmp` over `(lhs, rhs)` reads any potentially-`undef`
/// leaf more than once along paths expanded by `eval_cone` (either shared between `lhs` and `rhs`,
/// duplicated inside `lhs` or `rhs` alone, or split across distinct `FreezeInst`s / frozen vs
/// unfrozen uses). Fails closed (returns true) on `undef`/`poison`, cycles, or budget overflow.
bool pair_has_duplicate_possible_undef(const llvm::Value* lhs, const llvm::Value* rhs, const llvm::Instruction* anchor,
                                       const llvm::DominatorTree& DT, MergeRegionCache& merge_regions) {
  std::vector<const llvm::Value*> topo;
  llvm::SmallPtrSet<const llvm::Value*, 32> visited;
  llvm::SmallPtrSet<const llvm::Value*, 32> in_stack;
  size_t seen = 0;
  bool overflow = false;

  auto dfs = [&](auto& self, const llvm::Value* v) -> void {
    if (overflow || !v) return;
    if (is_undef_or_poison(v)) {
      overflow = true;
      return;
    }
    if (llvm::isa<llvm::Constant>(v)) return;
    if (in_stack.contains(v)) {
      overflow = true;
      return;
    }
    if (!visited.insert(v).second) return;
    if (++seen > kMaxConditionInsts) {
      overflow = true;
      return;
    }
    in_stack.insert(v);
    if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      if (!llvm::isa<llvm::Constant>(fi->getOperand(0))) {
        self(self, fi->getOperand(0));
      }
      in_stack.erase(v);
      if (overflow) return;
      topo.push_back(v);
      return;
    }
    llvm::SmallVector<const llvm::Value*, 4> ops;
    if (collect_smt_expanded_operands(v, ops, DT, merge_regions)) {
      for (const llvm::Value* op : ops) {
        self(self, op);
        if (overflow) {
          in_stack.erase(v);
          return;
        }
      }
    }
    in_stack.erase(v);
    topo.push_back(v);
  };
  dfs(dfs, lhs);
  dfs(dfs, rhs);
  if (overflow) return true;

  std::unordered_map<const llvm::Value*, uint8_t> uses;
  auto add_use = [&](const llvm::Value* v, uint8_t n) {
    if (!v || llvm::isa<llvm::Constant>(v)) return;
    uint8_t& slot = uses[v];
    slot = static_cast<uint8_t>(std::min<unsigned>(2u, static_cast<unsigned>(slot) + n));
  };
  add_use(lhs, 1);
  add_use(rhs, 1);

  for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
    const llvm::Value* cur = *it;
    auto uit = uses.find(cur);
    if (uit == uses.end() || uit->second == 0) continue;
    const uint8_t u = uit->second;
    if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
      // A single `FreezeInst` reads its operand once regardless of how many times `fi` is reused,
      // whereas two distinct `FreezeInst`s (or `fi` + an unfrozen use) each contribute 1 -> >= 2.
      if (!llvm::isa<llvm::Constant>(fi->getOperand(0))) {
        add_use(fi->getOperand(0), 1);
      }
      continue;
    }
    if (llvm::isa<llvm::PHINode>(cur) && u >= 2 &&
        !llvm::isGuaranteedNotToBeUndefOrPoison(cur, /*AC=*/nullptr, anchor, &DT)) {
      return true;
    }
    llvm::SmallVector<const llvm::Value*, 4> ops;
    if (collect_smt_expanded_operands(cur, ops, DT, merge_regions)) {
      for (const llvm::Value* op : ops) {
        add_use(op, u);
      }
    } else if (u >= 2 && !llvm::isGuaranteedNotToBeUndefOrPoison(cur, /*AC=*/nullptr, anchor, &DT)) {
      return true;
    }
  }
  return false;
}

bool matches_candidate_operand(const llvm::Value* ic_op, const llvm::Value* cand, unsigned bits, unsigned full_bits) {
  if (bits == full_bits) return ic_op == cand;
  if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(ic_op)) {
    return tr->getOperand(0) == cand && tr->getType()->isIntegerTy(bits);
  }
  if (const auto* ic_ci = llvm::dyn_cast<llvm::ConstantInt>(ic_op)) {
    if (const auto* cand_ci = llvm::dyn_cast<llvm::ConstantInt>(cand)) {
      return ic_ci->getBitWidth() == bits && cand_ci->getValue().trunc(bits) == ic_ci->getValue();
    }
  }
  return false;
}

bool is_noop_replacement(const llvm::Instruction* cond, const llvm::Value* lhs, const llvm::Value* rhs, unsigned bits,
                         unsigned full_bits, const llvm::ConstantInt* lhs_offset, const llvm::ConstantInt* rhs_offset) {
  if (lhs_offset || rhs_offset) return false;
  const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cond);
  if (!ic) return false;
  const llvm::Value* ic0 = ic->getOperand(0);
  const llvm::Value* ic1 = ic->getOperand(1);
  // Wrapping `cond`'s own direct operands in narrower `trunc`s (or swapping predicates over the
  // same direct operands) never eliminates `ic0`/`ic1` and causes cascading narrowing / oscillation.
  if ((ic0 == lhs && ic1 == rhs) || (ic0 == rhs && ic1 == lhs)) {
    return true;
  }
  if (llvm::isa<llvm::ConstantInt>(ic1) && llvm::isa<llvm::ConstantInt>(rhs) && ic0 == lhs) return true;
  if (llvm::isa<llvm::ConstantInt>(ic1) && llvm::isa<llvm::ConstantInt>(lhs) && ic0 == rhs) return true;
  if (llvm::isa<llvm::ConstantInt>(ic0) && llvm::isa<llvm::ConstantInt>(rhs) && ic1 == lhs) return true;
  if (llvm::isa<llvm::ConstantInt>(ic0) && llvm::isa<llvm::ConstantInt>(lhs) && ic1 == rhs) return true;
  // Also skip replacing an already-truncated `icmp` over `(lhs, rhs)` (or `(v, C1)` vs `(v, C2)`)
  // at the same width.
  if ((matches_candidate_operand(ic0, lhs, bits, full_bits) && matches_candidate_operand(ic1, rhs, bits, full_bits)) ||
      (matches_candidate_operand(ic0, rhs, bits, full_bits) && matches_candidate_operand(ic1, lhs, bits, full_bits))) {
    return true;
  }
  auto is_const_w = [bits](const llvm::Value* v) {
    const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v);
    return ci && ci->getBitWidth() == bits;
  };
  if (is_const_w(ic1) && llvm::isa<llvm::ConstantInt>(rhs) && matches_candidate_operand(ic0, lhs, bits, full_bits)) {
    return true;
  }
  if (is_const_w(ic1) && llvm::isa<llvm::ConstantInt>(lhs) && matches_candidate_operand(ic0, rhs, bits, full_bits)) {
    return true;
  }
  if (is_const_w(ic0) && llvm::isa<llvm::ConstantInt>(rhs) && matches_candidate_operand(ic1, lhs, bits, full_bits)) {
    return true;
  }
  if (is_const_w(ic0) && llvm::isa<llvm::ConstantInt>(lhs) && matches_candidate_operand(ic1, rhs, bits, full_bits)) {
    return true;
  }
  return false;
}

bool is_noop_replacement(const llvm::Instruction* cond, const llvm::Value* lhs, unsigned bits,
                         std::optional<uint64_t> rhs_const_u64) {
  if (!rhs_const_u64) return false;
  const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cond);
  if (!ic) return false;
  const llvm::Value* ic0 = ic->getOperand(0);
  const llvm::Value* ic1 = ic->getOperand(1);
  if (llvm::isa<llvm::ConstantInt>(ic1) && ic0 == lhs) return true;
  if (llvm::isa<llvm::ConstantInt>(ic0) && ic1 == lhs) return true;
  auto is_const_w = [bits](const llvm::Value* v) {
    const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v);
    return ci && ci->getBitWidth() == bits;
  };
  if (is_const_w(ic1) && matches_candidate_operand(ic0, lhs, bits, bits)) return true;
  if (is_const_w(ic0) && matches_candidate_operand(ic1, lhs, bits, bits)) return true;
  return false;
}

/// Returns true iff `cond` is already a 2-instruction relational `icmp (add/sub lhs, C1), C2`,
/// preventing non-simplifying / oscillating rewrites of modular range checks.
bool is_noop_range_replacement(const llvm::Instruction* cond, const llvm::Value* lhs, unsigned bits) {
  const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cond);
  if (!ic || !ic->isRelational()) return false;
  const llvm::Value* op = nullptr;
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1)); ci && ci->getBitWidth() == bits) {
    op = ic->getOperand(0);
  } else if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(0)); ci && ci->getBitWidth() == bits) {
    op = ic->getOperand(1);
  } else {
    return false;
  }
  const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(op);
  if (!bo || !bo->getType()->isIntegerTy(bits)) return false;
  if (bo->getOpcode() == llvm::Instruction::Add) {
    return (bo->getOperand(0) == lhs && llvm::isa<llvm::ConstantInt>(bo->getOperand(1))) ||
           (bo->getOperand(1) == lhs && llvm::isa<llvm::ConstantInt>(bo->getOperand(0)));
  }
  if (bo->getOpcode() == llvm::Instruction::Sub) {
    return bo->getOperand(0) == lhs && llvm::isa<llvm::ConstantInt>(bo->getOperand(1));
  }
  return false;
}

/// Collects the dominating `BranchInst`/`SwitchInst` condition values along up to 16 `idom` hops
/// from `site_bb`, matching `ConeOfInfluenceBuilder::collect_dominating_guards`.
void collect_dom_guard_roots(const llvm::BasicBlock& site_bb, const llvm::DominatorTree& DT,
                             llvm::SmallVectorImpl<const llvm::Value*>& out) {
  const llvm::DomTreeNode* node = DT.getNode(&site_bb);
  for (int hop = 0; hop < 16 && node && node->getIDom(); ++hop) {
    const llvm::BasicBlock* dom_bb = node->getIDom()->getBlock();
    if (const auto* dbr = llvm::dyn_cast<llvm::BranchInst>(dom_bb->getTerminator())) {
      if (dbr->isConditional() && dbr->getSuccessor(0) != dbr->getSuccessor(1)) {
        out.push_back(dbr->getCondition());
      }
    } else if (const auto* dsw = llvm::dyn_cast<llvm::SwitchInst>(dom_bb->getTerminator())) {
      if (dsw->getCondition()->getType()->isIntegerTy()) {
        out.push_back(dsw->getCondition());
      }
    }
    node = node->getIDom();
  }
}

struct ThresholdInput {
  const llvm::Value* value = nullptr;
  bool allow_reach_guards = true;
};

/// Collects the integer instructions computing `cond` in topological (operand-before-user) order
/// (including bounded acyclic merge PHIs and their diamond branch guards) and the candidate pairs
/// worth comparing: `icmp` operands, subtraction operands (including constant additions as negated
/// subtractions and `a + ~b` as `a - b - 1`), the same with a constant-folded `+ d` offset
/// restored (`C - v == ~(v + ~C)`), and each input/sum/difference against zero.
/// Returns false when the cone exceeds `kMaxConditionInsts`.
bool collect_operand_pairs(const llvm::Instruction* cond, const llvm::Instruction* anchor,
                           const llvm::DominatorTree& DT, size_t& inst_count, std::vector<OperandPair>& pairs,
                           std::vector<ThresholdInput>& threshold_inputs) {
  // Post-order DFS gives operand-before-user topological order across the condition DAG.
  std::vector<const llvm::Instruction*> topo_insts;
  std::vector<const llvm::Value*> inputs;
  llvm::SmallPtrSet<const llvm::Value*, 32> visited;
  llvm::SmallPtrSet<const llvm::Value*, 16> ub_sinks;
  llvm::SmallVector<const llvm::Value*, 8> merge_phi_roots;
  ub_sinks.insert(cond);
  MergeRegionCache merge_regions;
  size_t seen_insts = 0;
  bool limit_hit = false;

  auto dfs = [&](auto& self, const llvm::Value* v) -> void {
    if (limit_hit || !visited.insert(v).second) return;
    if (const auto* phi = llvm::dyn_cast_or_null<llvm::PHINode>(v)) {
      const auto& reg = get_merge_region(phi, DT, merge_regions);
      if (reg) {
        merge_phi_roots.push_back(phi);
        if (!phi->getType()->isIntegerTy(1) && dominates_anchor(phi, anchor, DT)) {
          inputs.push_back(phi);
        }
        if (++seen_insts > kMaxConditionInsts) {
          limit_hit = true;
          return;
        }
        for (const auto& [ibb, inc] : reg->inc_edges) {
          (void)ibb;
          self(self, inc);
          if (limit_hit) return;
        }
        for (const llvm::BasicBlock* u : reg->topo) {
          const auto* ubr = llvm::cast<llvm::BranchInst>(u->getTerminator());
          if (ubr->isConditional() && ubr->getSuccessor(0) != ubr->getSuccessor(1)) {
            const llvm::Value* gcond = ubr->getCondition();
            if (!llvm::isa<llvm::Constant>(gcond) && DT.properlyDominates(u, anchor->getParent())) {
              ub_sinks.insert(gcond);
            }
            self(self, gcond);
            if (limit_hit) return;
          }
        }
        topo_insts.push_back(phi);
        return;
      }
      if (phi->getType()->isIntegerTy() && phi->getType()->getIntegerBitWidth() <= 64 &&
          phi->getNumIncomingValues() > 0 && phi->getNumIncomingValues() <= 16 && is_cfg_acyclic_phi(*phi)) {
        merge_phi_roots.push_back(phi);
      }
    }
    if (!is_condition_inst(v)) {
      if (v && v->getType()->isIntegerTy() && !llvm::isa<llvm::Constant>(v) && dominates_anchor(v, anchor, DT)) {
        inputs.push_back(v);
      }
      return;
    }
    const auto* inst = llvm::cast<llvm::Instruction>(v);
    if (++seen_insts > kMaxConditionInsts) {
      limit_hit = true;
      return;
    }
    for (const llvm::Use& op : inst->operands()) {
      self(self, op.get());
      if (limit_hit) return;
    }
    topo_insts.push_back(inst);
  };
  dfs(dfs, cond);
  if (limit_hit) return false;
  inst_count = topo_insts.size();

  llvm::SmallPtrSet<const llvm::Value*, 32> merge_phi_leaves;
  bool merge_phi_overflow = false;
  if (!merge_phi_roots.empty()) {
    collect_expanded_leaves(merge_phi_roots, DT, merge_regions, merge_phi_leaves, merge_phi_overflow);
  }

  llvm::SmallVector<const llvm::Value*, 16> dom_guard_roots;
  collect_dom_guard_roots(*anchor->getParent(), DT, dom_guard_roots);
  llvm::SmallPtrSet<const llvm::Value*, 32> dom_guard_leaves;
  bool dom_guard_overflow = false;
  if (!dom_guard_roots.empty()) {
    collect_expanded_leaves(dom_guard_roots, DT, merge_regions, dom_guard_leaves, dom_guard_overflow);
  }

  // Filter `inputs` down to values safe to evaluate unconditionally at `anchor` without introducing poison.
  std::erase_if(inputs, [&](const llvm::Value* v) {
    return v == cond || v->getType()->isIntegerTy(1) ||
           !safe_to_evaluate_at_anchor(v, ub_sinks, anchor, DT, topo_insts, merge_regions);
  });
  llvm::SmallPtrSet<const llvm::Value*, 16> seen_threshold_inputs;
  auto try_add_threshold_input = [&](const llvm::Value* v) -> bool {
    if (!v || v == cond || !v->getType()->isIntegerTy() || v->getType()->isIntegerTy(1)) return false;
    if (v->getType()->getIntegerBitWidth() > 64) return false;
    if (seen_threshold_inputs.contains(v)) return false;
    if (!dominates_anchor(v, anchor, DT)) return false;
    if (!safe_to_evaluate_at_anchor(v, ub_sinks, anchor, DT, topo_insts, merge_regions)) return false;
    if (pair_has_duplicate_possible_undef(v, nullptr, anchor, DT, merge_regions)) return false;
    if (pair_shares_possible_undef_with_roots(v, nullptr, anchor, DT, merge_regions, merge_phi_leaves,
                                              merge_phi_overflow)) {
      return false;
    }
    const bool allow_reach = !pair_shares_possible_undef_with_roots(v, nullptr, anchor, DT, merge_regions,
                                                                    dom_guard_leaves, dom_guard_overflow);
    seen_threshold_inputs.insert(v);
    threshold_inputs.push_back({v, allow_reach});
    return true;
  };
  for (const llvm::Value* v : inputs) {
    try_add_threshold_input(v);
  }

  // Also collect dominating compound integer subexpressions (`sub`/`add`/`xor`, width <= 64) used
  // multiple times in the cone or feeding limb splits (`trunc`/`lshr`/`ashr`) as threshold/range
  // stand-in inputs.
  llvm::DenseMap<const llvm::Value*, unsigned> cone_use_count;
  llvm::SmallPtrSet<const llvm::Value*, 16> feeds_limb_split;
  for (const llvm::Instruction* inst : topo_insts) {
    const bool is_limb_op = llvm::isa<llvm::TruncInst>(inst) ||
                            (llvm::isa<llvm::BinaryOperator>(inst) && (inst->getOpcode() == llvm::Instruction::LShr ||
                                                                       inst->getOpcode() == llvm::Instruction::AShr));
    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
      if (auto mit = merge_regions.find(phi); mit != merge_regions.end() && mit->second) {
        for (const auto& [ibb, inc] : mit->second->inc_edges) {
          (void)ibb;
          ++cone_use_count[inc];
        }
        for (const llvm::BasicBlock* u : mit->second->topo) {
          const auto* ubr = llvm::cast<llvm::BranchInst>(u->getTerminator());
          if (ubr->isConditional() && ubr->getSuccessor(0) != ubr->getSuccessor(1)) {
            ++cone_use_count[ubr->getCondition()];
          }
        }
      }
      continue;
    }
    for (const llvm::Use& op : inst->operands()) {
      ++cone_use_count[op.get()];
      if (is_limb_op && op.getOperandNo() == 0) {
        feeds_limb_split.insert(op.get());
      }
    }
  }
  size_t compound_added = 0;
  for (const llvm::Instruction* inst : topo_insts) {
    if (compound_added >= kMaxCompoundThresholdInputs) break;
    const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
    if (!bo) continue;
    const unsigned opc = bo->getOpcode();
    if (opc != llvm::Instruction::Sub && opc != llvm::Instruction::Add && opc != llvm::Instruction::Xor) continue;
    if (cone_use_count.lookup(bo) < 2 && !feeds_limb_split.contains(bo)) continue;
    // Skip constant-shifted copies of an already-tracked threshold input (`add/sub x, C`), since
    // modular boundary discovery on `x` already subsumes linear constant shifts.
    if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub) {
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      if ((llvm::isa<llvm::ConstantInt>(op1) && seen_threshold_inputs.contains(op0)) ||
          (opc == llvm::Instruction::Add && llvm::isa<llvm::ConstantInt>(op0) && seen_threshold_inputs.contains(op1))) {
        continue;
      }
    }
    if (try_add_threshold_input(bo)) ++compound_added;
  }

  auto push_pair = [&](const llvm::Value* lhs, const llvm::Value* rhs, bool against_zero,
                       const llvm::ConstantInt* lhs_off = nullptr, const llvm::ConstantInt* rhs_off = nullptr) {
    if (is_undef_or_poison(lhs) || is_undef_or_poison(rhs)) return;
    if (lhs == cond || rhs == cond) return;
    if (!lhs->getType()->isIntegerTy() || lhs->getType() != rhs->getType()) return;
    if (lhs->getType()->isIntegerTy(1)) return;
    if (lhs == rhs) return;
    if (!dominates_anchor(lhs, anchor, DT) || !dominates_anchor(rhs, anchor, DT)) return;
    if (!safe_to_evaluate_at_anchor(lhs, ub_sinks, anchor, DT, topo_insts, merge_regions) ||
        !safe_to_evaluate_at_anchor(rhs, ub_sinks, anchor, DT, topo_insts, merge_regions)) {
      return;
    }
    if (pair_has_duplicate_possible_undef(lhs, rhs, anchor, DT, merge_regions)) return;
    if (pair_shares_possible_undef_with_roots(lhs, rhs, anchor, DT, merge_regions, merge_phi_leaves,
                                              merge_phi_overflow)) {
      return;
    }
    for (const OperandPair& ex : pairs) {
      if (ex.lhs == lhs && ex.rhs == rhs && ex.lhs_offset == lhs_off && ex.rhs_offset == rhs_off) return;
      if (!against_zero && !ex.against_zero && ex.lhs == rhs && ex.rhs == lhs && ex.lhs_offset == rhs_off &&
          ex.rhs_offset == lhs_off) {
        return;
      }
    }
    const bool allow_reach = !pair_shares_possible_undef_with_roots(lhs, rhs, anchor, DT, merge_regions,
                                                                    dom_guard_leaves, dom_guard_overflow);
    pairs.push_back({lhs, rhs, against_zero, lhs_off, rhs_off, allow_reach});
  };

  std::vector<const llvm::Value*> zero_tested = inputs;
  auto zero_test = [&](const llvm::Value* v) {
    if (!v || v == cond || !v->getType()->isIntegerTy() || v->getType()->isIntegerTy(1) ||
        llvm::isa<llvm::Constant>(v) || !dominates_anchor(v, anchor, DT)) {
      return;
    }
    if (!safe_to_evaluate_at_anchor(v, ub_sinks, anchor, DT, topo_insts, merge_regions)) return;
    if (std::find(zero_tested.begin(), zero_tested.end(), v) == zero_tested.end()) {
      zero_tested.push_back(v);
    }
  };

  // `C - v` is `~(v + d)` with `d = -1 - C`: constant folding leaves it behind when the compared
  // value was `v + d` and that sum no longer exists.
  std::vector<std::pair<const llvm::Value*, const llvm::ConstantInt*>> folded_sums;
  for (const llvm::Instruction* inst : topo_insts) {
    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
      const llvm::Value* a = ic->getOperand(0);
      const llvm::Value* b = ic->getOperand(1);
      if (!llvm::isa<llvm::Constant>(a) || !llvm::isa<llvm::Constant>(b)) push_pair(a, b, false);
      zero_test(a);
      zero_test(b);
      continue;
    }
    const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
    if (!bo || (bo->getOpcode() != llvm::Instruction::Sub && bo->getOpcode() != llvm::Instruction::Add)) continue;
    const llvm::Value* a = bo->getOperand(0);
    const llvm::Value* b = bo->getOperand(1);
    if (bo->getOpcode() == llvm::Instruction::Sub) {
      if (!llvm::isa<llvm::Constant>(a) || !llvm::isa<llvm::Constant>(b)) push_pair(a, b, false);
      if (const auto* c = llvm::dyn_cast<llvm::ConstantInt>(a);
          c && !llvm::isa<llvm::Constant>(b) && !c->isMinusOne()) {
        folded_sums.emplace_back(b,
                                 llvm::cast<llvm::ConstantInt>(llvm::ConstantInt::get(c->getType(), ~c->getValue())));
      }
    } else if (const auto* c = llvm::dyn_cast<llvm::ConstantInt>(b); c && !llvm::isa<llvm::Constant>(a)) {
      push_pair(a, llvm::ConstantInt::get(c->getType(), -c->getValue()), false);
    } else if (const llvm::Value* negated = nullptr;
               llvm::PatternMatch::match(a, llvm::PatternMatch::m_Not(llvm::PatternMatch::m_Value(negated)))) {
      push_pair(b, negated, false);
    } else if (llvm::PatternMatch::match(b, llvm::PatternMatch::m_Not(llvm::PatternMatch::m_Value(negated)))) {
      push_pair(a, negated, false);
    }
    zero_test(a);
    zero_test(b);
    zero_test(bo);
  }
  const size_t plain_pairs = pairs.size();
  for (const auto& [v, d] : folded_sums) {
    auto shifted = [&](const llvm::Value* other) -> const llvm::Value* {
      const auto* c = llvm::dyn_cast<llvm::ConstantInt>(other);
      return c ? llvm::ConstantInt::get(c->getType(), c->getValue() + d->getValue()) : other;
    };
    for (size_t i = 0; i < plain_pairs; ++i) {
      const OperandPair p = pairs[i];
      if (p.lhs == v) push_pair(v, shifted(p.rhs), false, d, nullptr);
      if (p.rhs == v) push_pair(shifted(p.lhs), v, false, nullptr, d);
    }
  }
  for (const llvm::Value* v : zero_tested) {
    push_pair(v, llvm::ConstantInt::get(v->getType(), 0), true);
  }
  return true;
}

struct BranchWorkItem {
  const llvm::BasicBlock* bb = nullptr;
  const llvm::BranchInst* br = nullptr;
  const llvm::Instruction* target_cond = nullptr;
  const llvm::Instruction* cond = nullptr;
  std::vector<OperandPair> pairs;
  std::vector<ThresholdInput> threshold_inputs;
};

struct BranchMatchResult {
  const llvm::BranchInst* branch = nullptr;
  const llvm::Instruction* target_cond = nullptr;
  llvm::CmpInst::Predicate predicate = llvm::CmpInst::ICMP_EQ;
  const llvm::Value* lhs = nullptr;
  const llvm::Value* rhs = nullptr;
  unsigned bits = 0;
  const llvm::ConstantInt* lhs_offset = nullptr;
  const llvm::ConstantInt* rhs_offset = nullptr;
  std::optional<uint64_t> threshold_lhs_offset_u64;
  std::optional<uint64_t> threshold_rhs_u64;
};

std::optional<BranchMatchResult> prove_branch_work_item(const BranchWorkItem& item, smt::Context& ctx,
                                                        ConeOfInfluenceBuilder& coi, uint64_t& next_stand_in_id,
                                                        uint32_t check_ms) {
  ConeSliceResult slice = coi.slice_value_at(*item.bb, item.cond, /*resolve_guarded_const_loads=*/false);
  if (slice.saw_poison || slice.timed_out || slice.hit_depth_limit) return std::nullopt;
  smt::Expr orig = slice.value == ctx.bv_val(1, 1);

  struct ConcreteWitness {
    ConcreteTermEnv env;
    ConcreteTermMemo memo;
    bool orig_val = false;
  };
  bool reach_witnessed = false;
  std::vector<ConcreteWitness> concrete_witnesses;
  {
    std::vector<bitwuzla::Term> leaves;
    if (collect_concrete_term_leaves({slice.reach.term(), slice.ub.term(), orig.term()}, leaves)) {
      std::vector<ConcreteTermEnv> samples = make_concrete_term_samples(leaves, 24);
      concrete_witnesses.reserve(16);
      for (ConcreteTermEnv& env : samples) {
        ConcreteTermMemo memo;
        const std::optional<bool> reach_v = eval_concrete_bool(slice.reach.term(), env, &memo);
        if (!reach_v || !*reach_v) continue;
        reach_witnessed = true;
        const std::optional<bool> ub_v = eval_concrete_bool(slice.ub.term(), env, &memo);
        if (!ub_v) continue;
        if (*ub_v) {
          // UB is demonstrably reachable under `reach` -> refuse to rewrite this branch.
          return std::nullopt;
        }
        if (concrete_witnesses.size() < 16) {
          const std::optional<bool> orig_v = eval_concrete_bool(orig.term(), env, &memo);
          if (orig_v) {
            concrete_witnesses.push_back({std::move(env), std::move(memo), *orig_v});
          }
        }
        if (slice.ub.is_false() && concrete_witnesses.size() >= 16) break;
      }
    }
  }

  // Verify dominating guards are satisfiable (skip dead blocks) and that the original cone is free
  // of undefined results on every path that reaches `br`.
  const bool need_reach_check = !slice.reach.is_true() && !reach_witnessed;
  const bool need_ub_check = !slice.ub.is_false();
  if (need_reach_check || need_ub_check) {
    smt::Solver s_guard(ctx, check_ms, smt::ModelMode::Disabled);
    if (!slice.reach.is_true()) {
      s_guard.add(slice.reach);
    }
    if (need_reach_check && s_guard.check() != smt::Result::SAT) {
      return std::nullopt;
    }
    if (need_ub_check) {
      s_guard.add(slice.ub);
      if (s_guard.check() != smt::Result::UNSAT) {
        return std::nullopt;
      }
    }
  }

  // Concrete witnesses and counterexamples from earlier refuted candidates eliminate most wrong
  // guesses without invoking the SAT solver again.
  std::optional<bool> uncond_ub_clean;
  auto ensure_uncond_ub_clean = [&]() -> bool {
    if (uncond_ub_clean.has_value()) return *uncond_ub_clean;
    if (slice.ub.is_false()) {
      uncond_ub_clean = true;
      return true;
    }
    smt::Solver s_ub(ctx, check_ms, smt::ModelMode::Disabled);
    s_ub.add(slice.ub);
    uncond_ub_clean = (s_ub.check() == smt::Result::UNSAT);
    return *uncond_ub_clean;
  };

  std::vector<std::unique_ptr<smt::Solver>> refuting_inputs;
  unsigned undecided = 0;
  auto proven_equal = [&](const smt::Expr& guess, const std::optional<smt::Expr>& differs_with_stand_ins,
                          bool use_reach) {
    if (!item.br && !use_reach && !ensure_uncond_ub_clean()) return false;
    for (const ConcreteWitness& w : concrete_witnesses) {
      const std::optional<bool> gv = eval_concrete_bool(guess.term(), w.env, /*memo=*/nullptr, &w.memo);
      if (gv && *gv != w.orig_val) return false;
    }
    smt::Expr differs = orig != guess;
    for (const auto& refuted : refuting_inputs) {
      if (refuted->value(differs).is_true()) return false;
    }
    if (differs_with_stand_ins) {
      smt::Solver s(ctx, check_ms, smt::ModelMode::Disabled);
      s.add(*differs_with_stand_ins);
      if (s.check() == smt::Result::UNSAT) return true;
    }
    const smt::ModelMode mode = (use_reach && refuting_inputs.size() < kMaxRefutingSolvers) ? smt::ModelMode::Enabled
                                                                                            : smt::ModelMode::Disabled;
    auto s = std::make_unique<smt::Solver>(ctx, check_ms, mode);
    s->add(use_reach ? (slice.reach && differs) : differs);
    const smt::Result r = s->check();
    if (r == smt::Result::UNSAT) return true;
    if (r == smt::Result::SAT) {
      if (mode == smt::ModelMode::Enabled) refuting_inputs.push_back(std::move(s));
    } else {
      ++undecided;
    }
    return false;
  };

  std::optional<BranchMatchResult> match;
  auto try_width = [&](unsigned bits) {
    if (bits == 0) return false;
    for (const OperandPair& pair : item.pairs) {
      const unsigned full_bits = pair.lhs->getType()->getIntegerBitWidth();
      if (bits > full_bits) continue;
      std::optional<smt::Expr> a = coi.eval_in_slice(pair.lhs);
      std::optional<smt::Expr> b = coi.eval_in_slice(pair.rhs);
      if (!a || !b || a->bw() != full_bits || b->bw() != full_bits) continue;

      // First abstract compound operands (such as `rcx + rdx` in `r8 - (rcx + rdx)`) with fresh
      // stand-in variables: universal equality over the stand-ins implies equality for the real
      // expressions and avoids relating duplicate copies inside Bitwuzla.
      std::unordered_map<bitwuzla::Term, bitwuzla::Term> stand_ins;
      smt::Expr a_free = *a;
      smt::Expr b_free = *b;
      const bool same_ab = smt::same(*a, *b);
      if (a->has_operands()) {
        a_free = ctx.bv_const("__karyo_cmp_lhs_" + std::to_string(next_stand_in_id++), full_bits);
        stand_ins.emplace(a->term(), a_free.term());
        if (same_ab) b_free = a_free;
      }
      if (b->has_operands() && !same_ab) {
        b_free = ctx.bv_const("__karyo_cmp_rhs_" + std::to_string(next_stand_in_id++), full_bits);
        stand_ins.emplace(b->term(), b_free.term());
      }
      std::optional<smt::Expr> orig_free;
      if (!stand_ins.empty()) orig_free = smt::substitute(orig, stand_ins);
      auto add_offset = [&](smt::Expr& e, const llvm::ConstantInt* offset) {
        if (offset) e = e + smt_bv_from_apint(ctx, offset->getValue());
      };
      add_offset(*a, pair.lhs_offset);
      add_offset(a_free, pair.lhs_offset);
      add_offset(*b, pair.rhs_offset);
      add_offset(b_free, pair.rhs_offset);
      if (bits < full_bits) {
        a = a->extract(bits - 1, 0);
        b = b->extract(bits - 1, 0);
        a_free = a_free.extract(bits - 1, 0);
        b_free = b_free.extract(bits - 1, 0);
      }
      const llvm::CmpInst::Predicate* first = pair.against_zero ? kZeroPredicates.data() : kAllPredicates.data();
      const llvm::CmpInst::Predicate* last =
          first + (pair.against_zero ? kZeroPredicates.size() : kAllPredicates.size());
      for (const llvm::CmpInst::Predicate* pred = first; pred != last; ++pred) {
        if (is_noop_replacement(item.cond, pair.lhs, pair.rhs, bits, full_bits, pair.lhs_offset, pair.rhs_offset)) {
          continue;
        }
        std::optional<smt::Expr> guess = smt_eval_icmp_predicate(*pred, *a, *b);
        if (!guess) continue;
        std::optional<smt::Expr> differs_free;
        if (orig_free) {
          if (std::optional<smt::Expr> guess_free = smt_eval_icmp_predicate(*pred, a_free, b_free)) {
            differs_free = (*orig_free != *guess_free);
          }
        }
        if (proven_equal(*guess, differs_free, pair.allow_reach_guards)) {
          match = BranchMatchResult{item.br, item.target_cond, *pred,           pair.lhs,     pair.rhs,
                                    bits,    pair.lhs_offset,  pair.rhs_offset, std::nullopt, std::nullopt};
          return true;
        }
        if (undecided > kMaxUndecidedQueries) return true;
      }
    }
    return false;
  };

  std::vector<unsigned> widths{32u, 16u, 8u};
  unsigned widest = 0;
  for (const OperandPair& pair : item.pairs) {
    const unsigned w = pair.lhs->getType()->getIntegerBitWidth();
    widest = std::max(widest, w);
    if (std::find(widths.begin(), widths.end(), w) == widths.end()) widths.push_back(w);
  }
  std::erase_if(widths, [&](unsigned w) { return w == 0 || w > widest; });
  std::sort(widths.rbegin(), widths.rend());
  for (unsigned bits : widths) {
    if (try_width(bits)) break;
  }
  if (match) return match;
  if (undecided > kMaxUndecidedQueries) return std::nullopt;

  // A condition that flips at a single threshold of an input `in` (going up from 0 or INT_MIN)
  // is a 1-boundary comparison, while one flipping at exactly two points `{t0, t1}` is a modular
  // range check `(in - t0) ult/uge (t1 - t0)` (or `eq`/`ne` when `span == 1`). Compound subexpressions
  // are abstracted with a fresh Bitwuzla stand-in for transition discovery and universal proofs.
  for (const ThresholdInput& tin : item.threshold_inputs) {
    const llvm::Value* in = tin.value;
    std::optional<smt::Expr> a = coi.eval_in_slice(in);
    if (!a || a->bw() == 0 || a->bw() > 64) continue;
    const unsigned bw = a->bw();
    const bool single_noop = is_noop_replacement(item.cond, in, bw, uint64_t{0});
    const bool range_noop = single_noop || is_noop_range_replacement(item.cond, in, bw);
    if (single_noop && range_noop) continue;

    const bool is_compound = a->has_operands();
    smt::Expr a_query = *a;
    smt::Expr orig_query = orig;
    if (is_compound) {
      a_query = ctx.bv_const("__karyo_thr_" + std::to_string(next_stand_in_id++), bw);
      orig_query = smt::substitute(orig, {{a->term(), a_query.term()}});
    }

    const smt::Expr below = smt::substitute(orig_query, {{a_query.term(), (a_query - ctx.bv_val(1, bw)).term()}});
    const smt::Expr reach_query = (is_compound && tin.allow_reach_guards && !slice.reach.is_true())
                                      ? smt::substitute(slice.reach, {{a->term(), a_query.term()}})
                                      : slice.reach;
    smt::Solver changes(ctx, check_ms, smt::ModelMode::Enabled);
    changes.add(tin.allow_reach_guards ? (reach_query && orig_query != below) : (orig_query != below));

    std::vector<uint64_t> transitions;
    transitions.reserve(3);
    bool more_than_two = false;
    // Unsigned and signed order change at zero and at the lowest negative number too.
    for (unsigned tries = 0; tries < 3; ++tries) {
      const smt::Result cr = changes.check();
      if (cr == smt::Result::UNSAT) break;
      if (cr != smt::Result::SAT) {
        ++undecided;
        break;
      }
      const std::optional<uint64_t> at = changes.value(a_query).as_u64();
      if (!at) break;
      if (tries == 2) more_than_two = true;
      transitions.push_back(*at);
      const smt::Expr bound = ctx.bv_val(*at, bw);
      changes.add(a_query != bound);
      if (!single_noop) {
        for (llvm::CmpInst::Predicate pred :
             {llvm::CmpInst::ICMP_UGE, llvm::CmpInst::ICMP_ULT, llvm::CmpInst::ICMP_SGE, llvm::CmpInst::ICMP_SLT}) {
          if (is_noop_replacement(item.cond, in, bw, *at)) continue;
          std::optional<smt::Expr> guess = smt_eval_icmp_predicate(pred, *a, bound);
          if (!guess) continue;
          std::optional<smt::Expr> differs_free;
          if (is_compound) {
            if (std::optional<smt::Expr> gf = smt_eval_icmp_predicate(pred, a_query, bound)) {
              differs_free = (orig_query != *gf);
            }
          }
          if (!proven_equal(*guess, differs_free, tin.allow_reach_guards)) continue;
          return BranchMatchResult{item.br,
                                   item.target_cond,
                                   pred,
                                   in,
                                   /*rhs=*/nullptr,
                                   bw,
                                   /*lhs_offset=*/nullptr,
                                   /*rhs_offset=*/nullptr,
                                   /*threshold_lhs_offset_u64=*/std::nullopt,
                                   *at};
        }
        if (undecided > kMaxUndecidedQueries) return std::nullopt;
      }
    }
    if (undecided > kMaxUndecidedQueries) return std::nullopt;

    if (!more_than_two && transitions.size() == 2 && transitions[0] != transitions[1]) {
      llvm::APInt t0(bw, transitions[0]);
      llvm::APInt t1(bw, transitions[1]);
      llvm::APInt span_01 = t1 - t0;
      const llvm::APInt span_10 = t0 - t1;
      if (span_10.ult(span_01) || (span_10 == span_01 && t1.ult(t0))) {
        std::swap(t0, t1);
        span_01 = span_10;
      }
      if (span_01.isOne()) {
        if (!single_noop && !is_noop_replacement(item.cond, in, bw, t0.getZExtValue())) {
          const smt::Expr bound = smt_bv_from_apint(ctx, t0);
          for (llvm::CmpInst::Predicate pred : {llvm::CmpInst::ICMP_EQ, llvm::CmpInst::ICMP_NE}) {
            std::optional<smt::Expr> guess = smt_eval_icmp_predicate(pred, *a, bound);
            if (!guess) continue;
            std::optional<smt::Expr> differs_free;
            if (is_compound) {
              if (std::optional<smt::Expr> gf = smt_eval_icmp_predicate(pred, a_query, bound)) {
                differs_free = (orig_query != *gf);
              }
            }
            if (!proven_equal(*guess, differs_free, tin.allow_reach_guards)) continue;
            return BranchMatchResult{item.br,
                                     item.target_cond,
                                     pred,
                                     in,
                                     /*rhs=*/nullptr,
                                     bw,
                                     /*lhs_offset=*/nullptr,
                                     /*rhs_offset=*/nullptr,
                                     /*threshold_lhs_offset_u64=*/std::nullopt,
                                     t0.getZExtValue()};
          }
          if (undecided > kMaxUndecidedQueries) return std::nullopt;
        }
      } else if (!range_noop && !span_01.isZero()) {
        const llvm::APInt neg_t0 = -t0;
        const smt::Expr shifted = neg_t0.isZero() ? *a : (*a + smt_bv_from_apint(ctx, neg_t0));
        const smt::Expr shifted_q = neg_t0.isZero() ? a_query : (a_query + smt_bv_from_apint(ctx, neg_t0));
        const smt::Expr span_bv = smt_bv_from_apint(ctx, span_01);
        for (llvm::CmpInst::Predicate pred : {llvm::CmpInst::ICMP_ULT, llvm::CmpInst::ICMP_UGE}) {
          std::optional<smt::Expr> guess = smt_eval_icmp_predicate(pred, shifted, span_bv);
          if (!guess) continue;
          std::optional<smt::Expr> differs_free;
          if (is_compound) {
            if (std::optional<smt::Expr> gf = smt_eval_icmp_predicate(pred, shifted_q, span_bv)) {
              differs_free = (orig_query != *gf);
            }
          }
          if (!proven_equal(*guess, differs_free, tin.allow_reach_guards)) continue;
          std::optional<uint64_t> lhs_off_opt;
          if (!neg_t0.isZero()) lhs_off_opt = neg_t0.getZExtValue();
          return BranchMatchResult{item.br,
                                   item.target_cond,
                                   pred,
                                   in,
                                   /*rhs=*/nullptr,
                                   bw,
                                   /*lhs_offset=*/nullptr,
                                   /*rhs_offset=*/nullptr,
                                   lhs_off_opt,
                                   span_01.getZExtValue()};
        }
        if (undecided > kMaxUndecidedQueries) return std::nullopt;
      }
    }
  }
  return std::nullopt;
}

bool find_branch_comparisons_in_func(const llvm::Function& F, Arch arch, const OverlayMap* overlay, uint32_t timeout_ms,
                                     uint32_t max_loop_iters, std::vector<BranchComparison>& found) {
  llvm::DominatorTree DT(*const_cast<llvm::Function*>(&F));
  const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch);
  const uint32_t check_ms = std::max<uint32_t>(1u, timeout_ms);

  llvm::SmallPtrSet<const llvm::Value*, 32> branch_conds;
  for (const auto& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    if (const auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator()); br && br->isConditional()) {
      branch_conds.insert(br->getCondition());
    }
  }
  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  llvm::SmallPtrSet<const llvm::Instruction*, 32> queued_non_branch;

  // Collect candidate operand pairs and threshold inputs on the main thread so all LLVMContext
  // constant creation (`llvm::ConstantInt::get`) happens single-threaded.
  std::vector<BranchWorkItem> items;
  for (const auto& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    if (const auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator()); br && br->isConditional()) {
      if (const auto* cond = llvm::dyn_cast<llvm::Instruction>(br->getCondition())) {
        size_t inst_count = 0;
        std::vector<OperandPair> pairs;
        std::vector<ThresholdInput> threshold_inputs;
        const size_t min_insts = llvm::isa<llvm::PHINode>(cond) ? 2u : 3u;
        if (collect_operand_pairs(cond, br, DT, inst_count, pairs, threshold_inputs) && inst_count >= min_insts) {
          items.push_back({&BB, br, /*target_cond=*/nullptr, cond, std::move(pairs), std::move(threshold_inputs)});
        }
      }
    }

    for (const auto& I : BB) {
      if (!I.getType()->isIntegerTy(1)) continue;
      if (!is_condition_inst(&I) && !llvm::isa<llvm::PHINode>(&I)) continue;
      if (branch_conds.contains(&I) || freeze_cone.contains(&I) || queued_non_branch.contains(&I)) continue;

      bool feeds_target_user = false;
      for (const llvm::Use& u : I.uses()) {
        const llvm::User* usr = u.getUser();
        if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(usr)) {
          if (u.getOperandNo() == 0 && sel->getCondition() == &I) {
            feeds_target_user = true;
            break;
          }
        } else if (llvm::isa<llvm::ZExtInst>(usr) || llvm::isa<llvm::SExtInst>(usr)) {
          feeds_target_user = true;
          break;
        } else if (const auto* ret = llvm::dyn_cast<llvm::ReturnInst>(usr)) {
          if (ret->getReturnValue() == &I) {
            feeds_target_user = true;
            break;
          }
        }
      }
      if (!feeds_target_user) continue;

      size_t inst_count = 0;
      std::vector<OperandPair> pairs;
      std::vector<ThresholdInput> threshold_inputs;
      const size_t min_insts = llvm::isa<llvm::PHINode>(&I) ? 3u : 4u;
      if (collect_operand_pairs(&I, &I, DT, inst_count, pairs, threshold_inputs) && inst_count >= min_insts) {
        queued_non_branch.insert(&I);
        items.push_back({&BB, /*br=*/nullptr, /*target_cond=*/&I, &I, std::move(pairs), std::move(threshold_inputs)});
      }
    }
  }
  if (items.empty()) return true;

  std::vector<std::optional<BranchMatchResult>> results(items.size());
  std::atomic<size_t> next_idx{0};
  std::atomic<bool> smt_failed{false};

  auto worker = [&]() {
    try {
      smt::Context ctx;
      ConeOfInfluenceBuilder coi(ctx, F, arch, DT, target_writes, overlay, max_loop_iters);
      uint64_t next_stand_in_id = 0;
      while (!smt_failed.load(std::memory_order_relaxed)) {
        const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= items.size()) break;
        results[idx] = prove_branch_work_item(items[idx], ctx, coi, next_stand_in_id, check_ms);
      }
    } catch (const smt::Exception&) {
      smt_failed.store(true, std::memory_order_relaxed);
    }
  };

  run_parallel_smt_workers(items.size(), F, DT, worker);

  if (smt_failed.load(std::memory_order_relaxed)) return false;

  // Materialize threshold/range constants on the main thread in exact original deterministic order.
  for (const std::optional<BranchMatchResult>& r : results) {
    if (!r) continue;
    const llvm::ConstantInt* lhs_off = r->lhs_offset;
    if (r->threshold_lhs_offset_u64) {
      lhs_off = llvm::cast<llvm::ConstantInt>(
          llvm::ConstantInt::get(r->lhs->getType(), llvm::APInt(r->bits, *r->threshold_lhs_offset_u64)));
    }
    const llvm::Value* rhs = r->rhs;
    if (r->threshold_rhs_u64) {
      rhs = llvm::ConstantInt::get(r->lhs->getType(), llvm::APInt(r->bits, *r->threshold_rhs_u64));
    }
    found.push_back({r->branch, r->predicate, r->lhs, rhs, r->bits, lhs_off, r->rhs_offset, r->target_cond});
  }
  return true;
}

}  // namespace

std::vector<BranchComparison> SmtEngine::find_branch_comparisons(const llvm::Module& mod, Arch arch,
                                                                 const OverlayMap* overlay, uint32_t timeout_ms,
                                                                 uint32_t max_loop_iters) {
  std::vector<BranchComparison> found;
  try {
    for (const llvm::Function& F : mod) {
      if (F.isDeclaration() || F.empty()) continue;
      if (!find_branch_comparisons_in_func(F, arch, overlay, timeout_ms, max_loop_iters, found)) {
        return {};
      }
    }
    return found;
  } catch (const smt::Exception&) {
    return {};
  }
}

}  // namespace karyo
