#include "alloca_analysis.hpp"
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
#include <llvm/Support/KnownBits.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/SSAUpdater.h>
#include <llvm/Transforms/Utils/ValueMapper.h>

#include <algorithm>
#include <bit>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace karyo {

namespace {

using namespace llvm::PatternMatch;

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

bool is_bool01_val(llvm::Value* x, const llvm::DataLayout& dl) {
  if (!x || !x->getType()->isIntegerTy()) return false;
  unsigned bw = x->getType()->getIntegerBitWidth();
  if (bw == 1) return true;
  if (llvm::computeKnownBits(x, dl).countMinLeadingZeros() >= bw - 1) return true;
  return is_provably_boolean(x) == DomainCertainty::Proven;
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
                             const std::vector<std::pair<const llvm::Value*, uint32_t>>* pred_leaf_nodes = nullptr,
                             const llvm::Instruction* exclusive_root_user = nullptr) {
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

uint32_t propagate_dominating_bools(llvm::Function& F, llvm::DominatorTree& DT, const llvm::DataLayout& dl) {
  uint32_t changes = 0;

  auto propagate_bit0_on_edge = [&](llvm::Value* x, bool val, const llvm::BasicBlockEdge& edge) {
    if (!edge.isSingleEdge() || !x || llvm::isa<llvm::Constant>(x) || !x->getType()->isIntegerTy()) return;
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
    if (!edge.isSingleEdge() || !bcond || llvm::isa<llvm::Constant>(bcond) || !bcond->getType()->isIntegerTy(1)) {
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
    if (!edge.isSingleEdge() || !cond || llvm::isa<llvm::Constant>(cond)) return;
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

// Simplify a value under dominating path equality bindings `env`:
// - If the full expression evaluates to a constant `APInt`, return that `ConstantInt`
//   (unless `allow_poison` is false, e.g. for `FreezeInst`, and evaluation may carry poison).
// - Otherwise, unwind `select` arms and algebraic identity operations whose other operand
//   evaluates to an identity element (`+ 0`, `- 0`, `| 0`, `^ 0`, `* 1`, `& -1`, `<< 0`, `>> 0`),
//   always returning an existing dominating `Value*` without emitting new instructions.
llvm::Value* try_simplify_under_env(llvm::Value* root, const llvm::DenseMap<llvm::Value*, llvm::APInt>& env,
                                    bool allow_poison = true) {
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
      }
    }
  };

  walk(cond, want_true, 0);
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
                             const llvm::DenseSet<const llvm::Value*>* known_noundef = nullptr,
                             ir::CfgReachabilityCache* cfg_reach = nullptr) {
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
        dep |= visit(sel->getCondition());
        if (auto c = passes::try_eval_under_env(sel->getCondition(), eq_env)) {
          dep |= visit(c->isOne() ? sel->getTrueValue() : sel->getFalseValue());
        } else {
          dep |= visit(sel->getTrueValue());
          dep |= visit(sel->getFalseValue());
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

  std::function<void(const llvm::DomTreeNode*)> dfs = [&](const llvm::DomTreeNode* node) {
    llvm::BasicBlock* BB = node->getBlock();
    llvm::SmallVector<UndoEntry, 16> undo;
    llvm::SmallVector<UndoEntry, 16> strict_undo;
    llvm::SmallVector<const llvm::Value*, 4> noundef_undo;
    bool pushed_tt = false;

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
      if (edge.isSingleEdge()) {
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

    for (const llvm::DomTreeNode* child : node->children()) {
      dfs(child);
    }

    if (pushed_tt) {
      tt_scopes.pop_back();
    }
    for (const llvm::Value* v : noundef_undo) {
      known_noundef.erase(v);
    }
    for (auto it = strict_undo.rbegin(); it != strict_undo.rend(); ++it) {
      if (it->prev) {
        strict_env[it->key] = *it->prev;
      } else {
        strict_env.erase(it->key);
      }
    }
    for (auto it = undo.rbegin(); it != undo.rend(); ++it) {
      if (it->prev) {
        env[it->key] = *it->prev;
      } else {
        env.erase(it->key);
      }
    }
  };

  dfs(DT.getRootNode());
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
      if (!llvm::BasicBlockEdge(&Pred, succ).isSingleEdge()) continue;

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
// - bounded recursive partial folding (depth <= 3 across `add`/`sub`/`xor`, depth 1 for `or`/`and`)
//   constructing fresh flag-free binary ops at `sel` without mutating shared instructions in-place.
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
    llvm::Instruction::BinaryOps opc = llvm::Instruction::Add;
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

        // (b) Bounded recursive partial arm folding (depth <= 3 across `add`/`sub`/`xor`, plus
        //     top-level `or`/`and`), emitting new flag-free binops at `sel` without mutating shared IR.
        const unsigned bw = sel->getType()->getIntegerBitWidth();
        if (bw <= 1) return;

        bool all_env_noundef = true;
        for (const auto& [k, _] : eq_env) {
          if (!passes::is_provably_not_undef_or_poison(k, sel, DT)) {
            all_env_noundef = false;
            break;
          }
        }

        llvm::SmallVector<PartialPlanNode, 16> nodes;
        std::function<int(llvm::Value*, unsigned, bool, llvm::Instruction*, unsigned)> plan_partial =
            [&](llvm::Value* v, unsigned depth, bool chain_excl, llvm::Instruction* parent_inst,
                unsigned parent_op_idx) -> int {
          auto push_leaf = [&](llvm::Value* lv, bool chg) -> int {
            int idx = static_cast<int>(nodes.size());
            nodes.push_back(PartialPlanNode{lv, chg, llvm::Instruction::Add, -1, -1});
            return idx;
          };
          if (!v || llvm::isa<llvm::Constant>(v)) return push_leaf(v, false);
          if (depth > 0) {
            bool may_p = false;
            bool is_p = false;
            if (auto ev = passes::try_eval_under_env(v, eq_env, &may_p, &is_p); ev && !may_p && !is_p) {
              if (all_env_noundef ||
                  (chain_excl && is_undef_sound_for_cone(v, parent_inst, parent_op_idx, eq_env, DT))) {
                return push_leaf(llvm::ConstantInt::get(v->getType(), *ev), true);
              }
            }
          }
          if (depth < 3) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getType() == sel->getType()) {
              const unsigned opc = bo->getOpcode();
              const bool allowed_op =
                  (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor) ||
                  (depth == 0 && (opc == llvm::Instruction::Or || opc == llvm::Instruction::And));
              if (allowed_op && (all_env_noundef || (chain_excl && bo->hasOneUse()))) {
                const bool next_excl = chain_excl && bo->hasOneUse();
                const int li = plan_partial(bo->getOperand(0), depth + 1, next_excl, bo, 0);
                const int ri = plan_partial(bo->getOperand(1), depth + 1, next_excl, bo, 1);
                if (nodes[static_cast<size_t>(li)].changed || nodes[static_cast<size_t>(ri)].changed) {
                  int idx = static_cast<int>(nodes.size());
                  nodes.push_back(PartialPlanNode{nullptr, true, bo->getOpcode(), li, ri});
                  return idx;
                }
              }
            }
          }
          return push_leaf(v, false);
        };

        const int root_idx = plan_partial(arm, 0, /*chain_excl=*/true, sel, arm_op_idx);
        if (!nodes[static_cast<size_t>(root_idx)].changed) return;

        llvm::IRBuilder<> B(sel);
        std::function<llvm::Value*(int)> materialize = [&](int idx) -> llvm::Value* {
          const PartialPlanNode& n = nodes[static_cast<size_t>(idx)];
          if (n.leaf) return n.leaf;
          llvm::Value* lv = materialize(n.lhs_idx);
          llvm::Value* rv = materialize(n.rhs_idx);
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

// Lowers non-volatile, non-atomic `addrspace(0)` stores through `select i1 %cond, ptr %p1, ptr %p2`
// when one arm (or both) targets a provably dead, in-bounds slice of an unescaped static entry
// alloca: erases both-dead stores outright and lowers single-dead stores into a guarded branch
// `if (%cond) store V, %real_ptr`, inserting `freeze` on potentially-`undef` conditions.
uint32_t lower_dead_sink_stores(llvm::Function& F, const llvm::DataLayout& dl, llvm::DominatorTree& DT,
                                bool& out_cfg_changed) {
  out_cfg_changed = false;
  if (F.empty()) return 0;

  passes::AllocaAnalysisOptions opts;
  opts.require_constant_offsets = false;
  opts.allow_phi_select = true;
  opts.allow_mixed_phi_select = true;
  opts.allow_clobber_range = true;
  opts.allow_mem_transfer = false;
  opts.check_access_in_bounds = false;

  llvm::DenseMap<const llvm::AllocaInst*, passes::AllocaSummary> summaries;
  for (llvm::Instruction& I : F.getEntryBlock()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->isStaticAlloca() && ai->getAddressSpace() == 0) {
      summaries.try_emplace(ai, passes::analyze_static_alloca(ai, dl, opts));
    }
  }
  if (summaries.empty()) return 0;

  auto ranges_overlap = [](uint64_t a_off, uint64_t a_sz, uint64_t b_off, uint64_t b_sz) -> bool {
    if (a_sz == 0 || b_sz == 0) return false;
    return (a_off <= b_off) ? (b_off - a_off < a_sz) : (a_off - b_off < b_sz);
  };

  auto is_dead_local_sink = [&](llvm::Value* ptr, uint64_t store_size) -> bool {
    if (!ptr || store_size == 0 || !ptr->getType()->isPointerTy() || ptr->getType()->getPointerAddressSpace() != 0) {
      return false;
    }
    llvm::APInt off = ir::gep_offset_apint(dl, ptr);
    llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
    auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(base);
    if (!ai) return false;
    auto it = summaries.find(ai);
    if (it == summaries.end()) return false;
    const passes::AllocaSummary& summary = it->second;
    if (summary.escaped || !summary.mem_transfers.empty()) return false;
    if (off.getBitWidth() == 0 || (off.getBitWidth() > 64 && !off.isSignedIntN(64))) return false;
    const int64_t soff = off.getSExtValue();
    if (soff < 0) return false;
    const uint64_t uoff = static_cast<uint64_t>(soff);
    if (store_size > summary.alloc_bytes || uoff > summary.alloc_bytes - store_size) return false;
    for (const passes::AllocaByteUse& ld : summary.loads) {
      if (!ld.has_const_offset) return false;
      if (ranges_overlap(ld.offset, ld.size, uoff, store_size)) return false;
    }
    for (const passes::AllocaByteUse& cr : summary.clobber_ranges) {
      if (!cr.has_const_offset) return false;
      if (ranges_overlap(cr.offset, cr.size, uoff, store_size)) return false;
    }
    return true;
  };

  llvm::SmallVector<llvm::StoreInst*, 16> work;
  for (llvm::BasicBlock& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    for (llvm::Instruction& I : BB) {
      auto* st = llvm::dyn_cast<llvm::StoreInst>(&I);
      if (!st || st->isVolatile() || st->isAtomic() || st->getPointerAddressSpace() != 0) continue;
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(st->getPointerOperand());
          sel && sel->getCondition()->getType()->isIntegerTy(1)) {
        work.push_back(st);
      }
    }
  }
  if (work.empty()) return 0;

  constexpr uint32_t kMaxSplitsPerFunc = 64;
  uint32_t changes = 0;
  uint32_t splits = 0;
  for (llvm::StoreInst* st : work) {
    llvm::BasicBlock* orig_bb = st->getParent();
    if (!orig_bb || !DT.isReachableFromEntry(orig_bb)) continue;
    auto* sel = llvm::dyn_cast<llvm::SelectInst>(st->getPointerOperand());
    if (!sel || !sel->getCondition()->getType()->isIntegerTy(1)) continue;
    llvm::TypeSize tsz = dl.getTypeStoreSize(st->getValueOperand()->getType());
    if (tsz.isScalable() || tsz.getFixedValue() == 0) continue;
    const uint64_t store_size = tsz.getFixedValue();

    const bool t_dead = is_dead_local_sink(sel->getTrueValue(), store_size);
    const bool f_dead = is_dead_local_sink(sel->getFalseValue(), store_size);
    if (!t_dead && !f_dead) continue;

    // Case A: Both arms are provably dead in-bounds local sinks (poison cond was immediate UB).
    if (t_dead && f_dead) {
      st->eraseFromParent();
      if (sel->use_empty()) sel->eraseFromParent();
      ++changes;
      continue;
    }

    // Case B: Exactly one arm is a dead local sink and the other is `real_ptr`.
    const bool real_on_true = f_dead;
    llvm::Value* real_ptr = real_on_true ? sel->getTrueValue() : sel->getFalseValue();
    llvm::Value* br_cond = sel->getCondition();

    if (llvm::isa<llvm::PoisonValue>(br_cond)) {
      st->eraseFromParent();
      if (sel->use_empty()) sel->eraseFromParent();
      ++changes;
      continue;
    }
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(br_cond)) {
      if (ci->isOne() == real_on_true) {
        st->setOperand(1, real_ptr);
      } else {
        st->eraseFromParent();
      }
      if (sel->use_empty()) sel->eraseFromParent();
      ++changes;
      continue;
    }

    if (splits >= kMaxSplitsPerFunc) continue;

    // Check if `br_cond` unconditionally feeds a conditional branch with zero intervening
    // side-effecting, memory-accessing, throwing, or diverging instructions (either at the end of
    // `orig_bb` or in a single-predecessor unconditional successor `cont`), in which case
    // `br_cond == undef` is already immediate UB and no `freeze` is needed.
    auto is_pure_post_store_chain = [](llvm::BasicBlock::iterator begin, llvm::BasicBlock::iterator end) -> bool {
      for (auto it = begin; it != end; ++it) {
        if (llvm::isa<llvm::PHINode>(&*it)) continue;
        if (it->mayHaveSideEffects() || it->mayReadOrWriteMemory() || it->mayThrow() ||
            !llvm::isGuaranteedToTransferExecutionToSuccessor(&*it)) {
          return false;
        }
      }
      return true;
    };
    llvm::BasicBlock* merge_cont_bb = nullptr;
    bool cond_ub_guarded_by_term = false;
    {
      llvm::Instruction* term = orig_bb->getTerminator();
      if (term && is_pure_post_store_chain(std::next(st->getIterator()), term->getIterator())) {
        if (auto* tbr = llvm::dyn_cast<llvm::BranchInst>(term); tbr && tbr->isConditional() &&
                                                                tbr->getSuccessor(0) != tbr->getSuccessor(1) &&
                                                                tbr->getCondition() == br_cond) {
          cond_ub_guarded_by_term = true;
        } else if (auto* ubr = llvm::dyn_cast<llvm::BranchInst>(term); ubr && ubr->isUnconditional()) {
          llvm::BasicBlock* cont = ubr->getSuccessor(0);
          if (cont && cont != orig_bb && cont->getSinglePredecessor() == orig_bb && !cont->hasAddressTaken() &&
              !cont->isEHPad()) {
            llvm::Instruction* cterm = cont->getTerminator();
            if (auto* cbr = llvm::dyn_cast_or_null<llvm::BranchInst>(cterm);
                cbr && cbr->isConditional() && cbr->getSuccessor(0) != cbr->getSuccessor(1) &&
                is_pure_post_store_chain(cont->begin(), cterm->getIterator())) {
              llvm::Value* ccond = cbr->getCondition();
              if (auto* cphi = llvm::dyn_cast<llvm::PHINode>(ccond);
                  cphi && cphi->getParent() == cont && cphi->getNumIncomingValues() == 1) {
                ccond = cphi->getIncomingValue(0);
              }
              if (ccond == br_cond) {
                cond_ub_guarded_by_term = true;
                merge_cont_bb = cont;
              }
            }
          }
        }
      }
    }

    if (!cond_ub_guarded_by_term && !llvm::isGuaranteedNotToBeUndef(br_cond, /*AC=*/nullptr, st, &DT)) {
      llvm::IRBuilder<> FB(st);
      br_cond = FB.CreateFreeze(br_cond, "sink.frz");
    }

    // Preserve the entry-block static-alloca invariant before splitting `F.getEntryBlock()`.
    if (orig_bb == &F.getEntryBlock()) {
      llvm::SmallVector<llvm::AllocaInst*, 8> trailing_static_allocas;
      for (auto it = std::next(st->getIterator()), end = orig_bb->end(); it != end; ++it) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&*it); ai && ai->isStaticAlloca()) {
          trailing_static_allocas.push_back(ai);
        }
      }
      auto insert_it = orig_bb->getFirstNonPHIIt();
      for (llvm::AllocaInst* ai : trailing_static_allocas) {
        ai->moveBefore(*orig_bb, insert_it);
      }
    }

    llvm::BasicBlock* join_bb = orig_bb->splitBasicBlock(st, orig_bb->getName() + ".sinkjoin");
    llvm::BasicBlock* store_bb = llvm::BasicBlock::Create(F.getContext(), orig_bb->getName() + ".sinkst", &F, join_bb);
    llvm::IRBuilder<> SB(store_bb);
    passes::clone_mem_inst_with_ptr(st, real_ptr, SB);
    SB.CreateBr(join_bb);

    llvm::Instruction* old_br = orig_bb->getTerminator();
    llvm::IRBuilder<> OB(old_br);
    OB.CreateCondBr(br_cond, real_on_true ? store_bb : join_bb, real_on_true ? join_bb : store_bb);
    old_br->eraseFromParent();

    st->eraseFromParent();
    if (sel->use_empty()) sel->eraseFromParent();
    if (merge_cont_bb && merge_cont_bb->getSinglePredecessor() == join_bb) {
      llvm::MergeBlockIntoPredecessor(merge_cont_bb);
    }
    DT.recalculate(F);
    out_cfg_changed = true;
    ++splits;
    ++changes;
  }
  return changes;
}

// Specializes acyclic loop-exit dominator subtrees when a 2-predecessor natural loop header `H`
// branches on a `phi i1 [init_b, %Pre], [%back_cond, %Back]` (or its `not`): `ExitBB` (the
// successor never taken on `init_b`) is reachable only via `Back -> H` with `%back_cond == !init_b`.
// Evaluates sibling PHI backedge values under the `Back`-iteration environment and propagates the
// resulting `H`-exit values and `%bphi` constant into `ExitBB`'s dominator subtree without crossing
// iteration boundaries or violating SSA dominance, `undef`, or `freeze_cone` soundness.
uint32_t specialize_phi_loop_exits(llvm::Function& F, const llvm::DominatorTree& DT, const llvm::DataLayout& dl) {
  if (F.empty() || !DT.getRootNode()) return 0;
  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  ir::CfgReachabilityCache cfg_reach;
  uint32_t changes = 0;

  llvm::SmallVector<llvm::Instruction*, 16> dead_insts;
  llvm::DenseSet<const llvm::Instruction*> dead_set;
  auto mark_dead = [&](llvm::Instruction* I) {
    if (dead_set.insert(I).second) dead_insts.push_back(I);
  };

  for (llvm::BasicBlock& H : F) {
    if (!DT.isReachableFromEntry(&H)) continue;
    auto* br = llvm::dyn_cast<llvm::BranchInst>(H.getTerminator());
    if (!br || !br->isConditional()) continue;
    llvm::BasicBlock* s0 = br->getSuccessor(0);
    llvm::BasicBlock* s1 = br->getSuccessor(1);
    if (s0 == s1) continue;

    llvm::SmallVector<llvm::BasicBlock*, 4> preds;
    for (llvm::BasicBlock* P : llvm::predecessors(&H)) {
      preds.push_back(P);
    }
    if (preds.size() != 2 || preds[0] == preds[1]) continue;

    llvm::BasicBlock* Pre = nullptr;
    llvm::BasicBlock* Back = nullptr;
    if (DT.dominates(&H, preds[0]) && !DT.dominates(&H, preds[1])) {
      Back = preds[0];
      Pre = preds[1];
    } else if (DT.dominates(&H, preds[1]) && !DT.dominates(&H, preds[0])) {
      Back = preds[1];
      Pre = preds[0];
    } else {
      continue;
    }
    if (!DT.isReachableFromEntry(Pre) || !DT.isReachableFromEntry(Back) || !Back->getTerminator()) continue;

    llvm::Value* br_cond = br->getCondition();
    bool cond_flipped = false;
    llvm::Value* base_cond = br_cond;
    if (llvm::Value* inner = nullptr; match(base_cond, m_Not(m_Value(inner)))) {
      base_cond = inner;
      cond_flipped = true;
    }
    auto* bphi = llvm::dyn_cast<llvm::PHINode>(base_cond);
    if (!bphi || bphi->getParent() != &H || !bphi->getType()->isIntegerTy(1) || bphi->getNumIncomingValues() != 2) {
      continue;
    }
    if (bphi->getBasicBlockIndex(Pre) < 0 || bphi->getBasicBlockIndex(Back) < 0) continue;

    auto* init_ci = llvm::dyn_cast<llvm::ConstantInt>(bphi->getIncomingValueForBlock(Pre));
    llvm::Value* back_cond = bphi->getIncomingValueForBlock(Back);
    if (!init_ci || !back_cond || llvm::isa<llvm::Constant>(back_cond) || !back_cond->getType()->isIntegerTy(1)) {
      continue;
    }

    const bool init_b = init_ci->isOne();
    const bool exit_bool = !init_b;
    const bool init_takes_s0 = (init_b != cond_flipped);
    llvm::BasicBlock* ExitBB = init_takes_s0 ? s1 : s0;
    if (!ExitBB || ExitBB == &H || ExitBB->getSinglePredecessor() != &H) continue;
    if (!DT.dominates(&H, ExitBB) || DT.dominates(ExitBB, &H)) continue;
    if (cfg_reach.non_empty_reachable_bbs(ExitBB).contains(&H)) continue;
    const llvm::DomTreeNode* exit_node = DT.getNode(ExitBB);
    if (!exit_node) continue;

    // 1. Build `back_env` / `strict_back_env` for the final `Back` iteration (`back_cond == exit_bool`).
    llvm::DenseMap<llvm::Value*, llvm::APInt> back_env;
    llvm::DenseMap<llvm::Value*, llvm::APInt> strict_back_env;
    llvm::DenseSet<const llvm::Value*> back_noundef;
    // Only when `br i1 %bphi` branches directly on `%bphi` (unflipped) does the exiting
    // `Back -> H` edge guarantee `back_cond` itself is non-undef/non-poison; sub-operands of
    // compound `back_cond` expressions (`and`/`or`/`not`) are intentionally NOT assumed noundef.
    if (!cond_flipped) {
      back_noundef.insert(back_cond);
    }

    constexpr size_t kMaxBindings = 48;
    auto make_binder = [](llvm::DenseMap<llvm::Value*, llvm::APInt>& target) {
      return [&target](llvm::Value* v, const llvm::APInt& val) {
        if (!v || llvm::isa<llvm::Constant>(v) || !v->getType()->isIntegerTy()) return;
        if (v->getType()->getIntegerBitWidth() != val.getBitWidth()) return;
        if (target.size() >= kMaxBindings && !target.contains(v)) return;
        target.try_emplace(v, val);
      };
    };
    auto bind_back = make_binder(back_env);
    auto bind_strict_back = make_binder(strict_back_env);

    BooleanConeImplications imps = analyze_boolean_cone_implications(
        back_cond, 2, [](const llvm::APInt& out_v) -> int32_t { return out_v.isOne() ? 1 : 0; }, /*max_leaves=*/12,
        &DT);
    if (imps.is_proven() && imps.buckets.size() == 2 &&
        is_term_cone_undef_safe(back_cond, Back->getTerminator(), imps, DT)) {
      const llvm::DenseSet<const llvm::Value*> strict_deps = collect_strict_poison_deps(back_cond);
      const BooleanConeBucket& bkt = imps.buckets[exit_bool ? 1 : 0];
      if (bkt.reachable) {
        for (const auto& [cv, ap] : bkt.implied_consts) {
          auto* mv = const_cast<llvm::Value*>(cv);
          bind_back(mv, ap);
          if (ap.getBitWidth() == 1) {
            extract_implied_equalities(mv, ap.isOne(), dl, bind_back, /*allow_compound=*/true);
          }
          if (strict_deps.contains(cv) || llvm::isGuaranteedNotToBePoison(cv, nullptr, Back->getTerminator(), &DT)) {
            bind_strict_back(mv, ap);
            if (ap.getBitWidth() == 1) {
              extract_implied_equalities(mv, ap.isOne(), dl, bind_strict_back, /*allow_compound=*/true);
            }
          }
        }
      }
    }
    extract_implied_equalities(back_cond, exit_bool, dl, bind_back, /*allow_compound=*/true);
    extract_implied_equalities(back_cond, exit_bool, dl, bind_strict_back, /*allow_compound=*/true);

    // 2. Build `exit_env` / `strict_exit_env` for the exiting visit to `H` (`H -> ExitBB`).
    auto is_loop_invariant = [&](const llvm::Value* v) -> bool {
      if (!v) return false;
      if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        return DT.properlyDominates(inst->getParent(), &H);
      }
      return true;
    };

    llvm::DenseMap<llvm::Value*, llvm::APInt> exit_env;
    llvm::DenseMap<llvm::Value*, llvm::APInt> strict_exit_env;
    llvm::DenseMap<llvm::Value*, llvm::Value*> exit_val_alias;
    llvm::DenseMap<llvm::Value*, llvm::Value*> strict_exit_val_alias;
    llvm::DenseSet<const llvm::Value*> exit_noundef;

    auto bind_exit = make_binder(exit_env);
    auto bind_strict_exit = make_binder(strict_exit_env);

    bind_exit(bphi, llvm::APInt(1, exit_bool ? 1 : 0));
    bind_strict_exit(bphi, llvm::APInt(1, exit_bool ? 1 : 0));
    if (!cond_flipped) exit_noundef.insert(bphi);
    if (br_cond != bphi) {
      const bool exit_br_val = (ExitBB == s0);
      bind_exit(br_cond, llvm::APInt(1, exit_br_val ? 1 : 0));
      bind_strict_exit(br_cond, llvm::APInt(1, exit_br_val ? 1 : 0));
      exit_noundef.insert(br_cond);
    }
    for (const auto& [k, ap] : back_env) {
      if (is_loop_invariant(k)) bind_exit(k, ap);
    }
    for (const auto& [k, ap] : strict_back_env) {
      if (is_loop_invariant(k)) bind_strict_exit(k, ap);
    }
    for (const llvm::Value* v : back_noundef) {
      if (is_loop_invariant(v)) exit_noundef.insert(v);
    }

    // Evaluate each sibling PHI's `Back`-edge value under `back_env` / `strict_back_env`.
    for (llvm::PHINode& phi : H.phis()) {
      if (&phi == bphi) continue;
      int back_idx_i = phi.getBasicBlockIndex(Back);
      if (back_idx_i < 0) continue;
      const unsigned back_idx = static_cast<unsigned>(back_idx_i);
      const unsigned back_op_idx = llvm::PHINode::getOperandNumForIncomingValue(back_idx);
      llvm::Value* back_v = phi.getIncomingValue(back_idx);
      if (!back_v || back_v == &phi) continue;

      auto uses_maybe_undef_bound_var = [&](llvm::Value* expr,
                                            const llvm::DenseMap<llvm::Value*, llvm::APInt>& b_env) -> bool {
        llvm::SmallVector<llvm::Value*, 16> stk{expr};
        llvm::DenseSet<llvm::Value*> seen;
        unsigned steps = 0;
        while (!stk.empty() && ++steps <= 96) {
          llvm::Value* cur = stk.pop_back_val();
          if (!cur || llvm::isa<llvm::Constant>(cur) || !seen.insert(cur).second) continue;
          if (b_env.contains(cur)) {
            if (!back_noundef.contains(cur) &&
                !passes::is_provably_not_undef_or_poison(cur, Back->getTerminator(), DT)) {
              return true;
            }
            continue;
          }
          if (auto* ci = llvm::dyn_cast<llvm::Instruction>(cur)) {
            for (llvm::Value* op : ci->operands()) {
              stk.push_back(op);
            }
          }
        }
        return steps > 96;
      };

      // When a PHI's backedge evaluation relies on a potentially-`undef` bound variable, verify
      // that every observation of `phi` on the exiting `H -> ExitBB` path occurs strictly inside
      // `ExitBB`'s dominator subtree (directly or via a `SelectInst` in `H` conditioned on `bphi`
      // whose exit arm is `phi`) and will be consistently replaced without partial `freeze` desync.
      auto phi_uses_safe_for_exit_undef = [&](bool is_strict_pass) -> bool {
        if (!is_strict_pass && freeze_cone.contains(&phi) && !strict_exit_env.contains(&phi) &&
            !strict_exit_val_alias.contains(&phi)) {
          return false;
        }
        const auto& reach_from_exit = cfg_reach.non_empty_reachable_bbs(ExitBB);
        llvm::SmallVector<llvm::Value*, 8> work{&phi};
        llvm::DenseSet<const llvm::Value*> seen{&phi};
        while (!work.empty()) {
          llvm::Value* cur = work.pop_back_val();
          for (const llvm::Use& U : cur->uses()) {
            auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
            if (!ui || !ui->getParent()) return false;
            const llvm::BasicBlock* ubb = ui->getParent();
            if (!DT.isReachableFromEntry(ubb)) continue;
            if (const auto* uphi = llvm::dyn_cast<llvm::PHINode>(ui)) {
              const llvm::BasicBlock* inc_bb = uphi->getIncomingBlock(U);
              if (!inc_bb || !DT.isReachableFromEntry(inc_bb)) continue;
              if (ubb == ExitBB && inc_bb == &H) continue;
              if (DT.dominates(ExitBB, ubb) && DT.dominates(ExitBB, inc_bb)) continue;
              if (inc_bb != &H && inc_bb != ExitBB && !reach_from_exit.contains(inc_bb)) continue;
              return false;
            }
            if (DT.dominates(ExitBB, ubb)) continue;
            if (ubb == &H) {
              if (auto* hsel = llvm::dyn_cast<llvm::SelectInst>(ui)) {
                llvm::Value* sc = hsel->getCondition();
                bool sc_flipped = false;
                if (llvm::Value* inner = nullptr; match(sc, m_Not(m_Value(inner)))) {
                  sc = inner;
                  sc_flipped = true;
                }
                if (sc == bphi) {
                  const bool exit_takes_true = (exit_bool != sc_flipped);
                  const unsigned exit_arm_op = exit_takes_true ? 1u : 2u;
                  if (U.getOperandNo() != exit_arm_op) continue;
                  if (seen.size() >= 8) return false;
                  if (seen.insert(hsel).second) work.push_back(hsel);
                  continue;
                }
              }
              return false;
            }
            if (ubb != ExitBB && !reach_from_exit.contains(ubb)) continue;
            return false;
          }
        }
        return true;
      };

      auto eval_phi_back =
          [&](const llvm::DenseMap<llvm::Value*, llvm::APInt>& b_env, llvm::DenseMap<llvm::Value*, llvm::APInt>& e_env,
              llvm::DenseMap<llvm::Value*, llvm::Value*>& e_alias, bool allow_poison, bool record_noundef) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(back_v)) {
              if (ci->getBitWidth() <= ir::kMaxFiniteEvalBits) {
                e_env.try_emplace(&phi, ci->getValue());
                if (record_noundef) exit_noundef.insert(&phi);
              }
              return;
            }
            if (llvm::isa<llvm::Constant>(back_v)) {
              if (!llvm::isa<llvm::UndefValue>(back_v)) {
                e_alias.try_emplace(&phi, back_v);
              }
              return;
            }
            if (b_env.empty()) {
              if (is_loop_invariant(back_v)) {
                e_alias.try_emplace(&phi, back_v);
              }
              return;
            }
            llvm::Value* simp = nullptr;
            if (back_v->getType()->isIntegerTy() && back_v->getType()->getIntegerBitWidth() <= ir::kMaxFiniteEvalBits) {
              simp = try_simplify_under_env(back_v, b_env, allow_poison);
            } else if (llvm::isa<llvm::SelectInst>(back_v)) {
              simp = unwind_non_int_select_under_env(back_v, Back->getTerminator(), b_env, DT, allow_poison);
            }
            if (!simp) {
              if (is_loop_invariant(back_v)) {
                e_alias.try_emplace(&phi, back_v);
              }
              return;
            }
            if (!is_undef_sound_for_cone(back_v, &phi, back_op_idx, b_env, DT, &back_noundef)) return;
            if (uses_maybe_undef_bound_var(back_v, b_env) &&
                !phi_uses_safe_for_exit_undef(/*is_strict_pass=*/!allow_poison)) {
              return;
            }
            if (auto* sci = llvm::dyn_cast<llvm::ConstantInt>(simp)) {
              e_env.try_emplace(&phi, sci->getValue());
              if (record_noundef) exit_noundef.insert(&phi);
            } else if (!llvm::isa<llvm::UndefValue>(simp) && is_loop_invariant(simp)) {
              e_alias.try_emplace(&phi, simp);
            }
          };

      eval_phi_back(strict_back_env, strict_exit_env, strict_exit_val_alias, /*allow_poison=*/false,
                    /*record_noundef=*/false);
      eval_phi_back(back_env, exit_env, exit_val_alias, /*allow_poison=*/true, /*record_noundef=*/true);
    }

    // 3. Specialize instructions in `DT.getNode(ExitBB)`'s dominator subtree.
    llvm::SmallVector<const llvm::DomTreeNode*, 16> work{exit_node};
    while (!work.empty()) {
      const llvm::DomTreeNode* cur_node = work.pop_back_val();
      llvm::BasicBlock* SubBB = cur_node->getBlock();
      for (const llvm::DomTreeNode* child : cur_node->children()) {
        work.push_back(child);
      }

      for (llvm::Instruction& I : *SubBB) {
        const bool forbid_poison = llvm::isa<llvm::FreezeInst>(&I) || freeze_cone.contains(&I);
        const auto& active_env = forbid_poison ? strict_exit_env : exit_env;
        const auto& active_alias = forbid_poison ? strict_exit_val_alias : exit_val_alias;
        if (active_env.empty() && active_alias.empty()) continue;

        auto* phi_i = llvm::dyn_cast<llvm::PHINode>(&I);
        auto* sw_i = llvm::dyn_cast<llvm::SwitchInst>(&I);
        auto* intr_i = llvm::dyn_cast<llvm::IntrinsicInst>(&I);

        const unsigned num_ops = phi_i ? phi_i->getNumIncomingValues() : I.getNumOperands();
        for (unsigned idx = 0; idx < num_ops; ++idx) {
          unsigned oi = idx;
          const llvm::Instruction* dom_ctx = &I;
          if (phi_i) {
            llvm::BasicBlock* inc_bb = phi_i->getIncomingBlock(idx);
            if (!inc_bb) continue;
            if (SubBB == ExitBB) {
              if (inc_bb != &H) continue;
            } else if (!DT.dominates(ExitBB, inc_bb)) {
              continue;
            }
            oi = llvm::PHINode::getOperandNumForIncomingValue(idx);
            dom_ctx = inc_bb->getTerminator();
            if (!dom_ctx) continue;
          } else {
            if (sw_i && oi >= 1) continue;
            if (intr_i && oi < intr_i->arg_size() && intr_i->paramHasAttr(oi, llvm::Attribute::ImmArg)) continue;
          }

          llvm::Value* op = I.getOperand(oi);
          if (!op || op == &I || llvm::isa<llvm::Constant>(op)) continue;

          llvm::Value* repl = nullptr;
          if (auto ait = active_alias.find(op); ait != active_alias.end()) {
            repl = ait->second;
          } else if (op->getType()->isIntegerTy() && op->getType()->getIntegerBitWidth() <= ir::kMaxFiniteEvalBits &&
                     !active_env.empty()) {
            repl = try_simplify_under_env(op, active_env, /*allow_poison=*/!forbid_poison);
            if (repl) {
              if (auto ait = active_alias.find(repl); ait != active_alias.end()) {
                repl = ait->second;
              }
            }
          } else if (llvm::isa<llvm::SelectInst>(op) && !active_env.empty()) {
            repl = unwind_non_int_select_under_env(op, dom_ctx, active_env, DT, /*allow_poison=*/!forbid_poison);
            if (repl) {
              if (auto ait = active_alias.find(repl); ait != active_alias.end()) {
                repl = ait->second;
              }
            }
          }

          if (!repl || repl == op) continue;
          if (auto* ri = llvm::dyn_cast<llvm::Instruction>(repl)) {
            if (ri == &I || !DT.dominates(ri, dom_ctx)) continue;
          }
          if (!active_alias.contains(op) &&
              !is_undef_sound_for_cone(op, &I, oi, active_env, DT, &exit_noundef, &cfg_reach)) {
            continue;
          }

          I.setOperand(oi, repl);
          ++changes;
        }

        if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getCondition())) {
            sel->replaceAllUsesWith(ci->isOne() ? sel->getTrueValue() : sel->getFalseValue());
            mark_dead(sel);
            ++changes;
          }
        }
      }
    }
  }

  for (auto it = dead_insts.rbegin(); it != dead_insts.rend(); ++it) {
    if ((*it)->use_empty()) (*it)->eraseFromParent();
  }
  return changes;
}

// Intra-block correlated constant evaluation driven by sibling constant-arm `SelectInst`s and
// 1-arm diamond `PHINode`s (plus compound implied equalities of their condition), simplifying
// downstream `SelectInst` arms and correlated `i1` `and`/`or`/logical-`select` ops under strict
// `undef` and `freeze_cone` guards.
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

    // 1. Seed from 1-arm diamond PHIs (`direct_p` branches on `cond` to `{BB, side_p}`, where
    //    `side_p->getSinglePredecessor() == direct_p` and `side_p` jumps unconditionally to `BB`).
    {
      llvm::SmallVector<llvm::BasicBlock*, 4> preds;
      for (llvm::BasicBlock* P : llvm::predecessors(&BB)) {
        preds.push_back(P);
      }
      if (preds.size() == 2 && preds[0] != preds[1] && !BB.phis().empty()) {
        auto try_diamond = [&](llvm::BasicBlock* direct_p, llvm::BasicBlock* side_p) {
          if (!DT.isReachableFromEntry(direct_p) || !DT.isReachableFromEntry(side_p)) return;
          if (side_p == &BB || side_p->getSinglePredecessor() != direct_p) return;
          auto* sbr = llvm::dyn_cast<llvm::BranchInst>(side_p->getTerminator());
          if (!sbr || !sbr->isUnconditional() || sbr->getSuccessor(0) != &BB) return;
          auto* dbr = llvm::dyn_cast<llvm::BranchInst>(direct_p->getTerminator());
          if (!dbr || !dbr->isConditional()) return;
          llvm::BasicBlock* s0 = dbr->getSuccessor(0);
          llvm::BasicBlock* s1 = dbr->getSuccessor(1);
          if (s0 == s1) return;
          if (!((s0 == &BB && s1 == side_p) || (s1 == &BB && s0 == side_p))) return;

          llvm::Value* raw_cond = dbr->getCondition();
          if (!raw_cond || llvm::isa<llvm::Constant>(raw_cond) || !raw_cond->getType()->isIntegerTy(1)) return;
          bool flipped = false;
          llvm::Value* base_c = passes::strip_bool_nots(raw_cond, flipped);
          if (!base_c || llvm::isa<llvm::Constant>(base_c) || !base_c->getType()->isIntegerTy(1)) return;
          // Only when `br i1 raw_cond` branches directly on `base_c` (no stripped `not`s, even
          // an even number like `xor(xor(%c, true), true)`) is `undef`/`poison` on `base_c`
          // immediate UB, guaranteeing `base_c` is non-undef/non-poison at `BB`.
          if (base_c == raw_cond) diamond_noundef.insert(base_c);

          const bool direct_is_base_true = ((s0 == &BB) != flipped);
          for (llvm::PHINode& phi : BB.phis()) {
            if (!phi.getType()->isIntegerTy() || phi.getType()->getIntegerBitWidth() > ir::kMaxFiniteEvalBits) {
              continue;
            }
            if (phi.getBasicBlockIndex(direct_p) < 0 || phi.getBasicBlockIndex(side_p) < 0) continue;
            if (auto* dci = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValueForBlock(direct_p))) {
              CondEnvs& ce = ensure_cond_envs(base_c);
              if (direct_is_base_true) {
                ce.env_true.try_emplace(&phi, dci->getValue());
                ce.noundef_true.insert(&phi);
                ce.has_correlated_true = true;
              } else {
                ce.env_false.try_emplace(&phi, dci->getValue());
                ce.noundef_false.insert(&phi);
                ce.has_correlated_false = true;
              }
            }
            if (auto* sci = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValueForBlock(side_p))) {
              CondEnvs& ce = ensure_cond_envs(base_c);
              if (!direct_is_base_true) {
                ce.env_true.try_emplace(&phi, sci->getValue());
                ce.noundef_true.insert(&phi);
                ce.has_correlated_true = true;
              } else {
                ce.env_false.try_emplace(&phi, sci->getValue());
                ce.noundef_false.insert(&phi);
                ce.has_correlated_false = true;
              }
            }
          }
        };
        try_diamond(preds[0], preds[1]);
        try_diamond(preds[1], preds[0]);
      }
    }

    auto is_cond_safe_at = [&](llvm::Value* base_c, const llvm::Instruction* ctx_inst) -> bool {
      return diamond_noundef.contains(base_c) ||
             llvm::isGuaranteedNotToBeUndefOrPoison(base_c, /*AC=*/nullptr, ctx_inst, &DT);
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
          llvm::Value* base_c = passes::strip_bool_nots(guard, flipped);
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

      bool flipped = false;
      llvm::Value* base_c = passes::strip_bool_nots(sel->getCondition(), flipped);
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

llvm::SmallVector<std::pair<llvm::BranchInst*, bool>, 8> collect_cond_branches(llvm::Value* cond,
                                                                               const llvm::Function* fn) {
  llvm::SmallVector<std::pair<llvm::BranchInst*, bool>, 8> out;
  if (!cond || !fn || llvm::isa<llvm::Constant>(cond)) return out;
  auto scan_users = [&](llvm::Value* v, bool flip) {
    if (!v || llvm::isa<llvm::Constant>(v)) return;
    for (llvm::User* u : v->users()) {
      if (auto* br = llvm::dyn_cast<llvm::BranchInst>(u); br && br->getFunction() == fn && br->isConditional() &&
                                                          br->getCondition() == v &&
                                                          br->getSuccessor(0) != br->getSuccessor(1)) {
        out.emplace_back(br, flip);
      }
    }
  };
  scan_users(cond, false);
  llvm::Value* inner = nullptr;
  if (match(cond, m_Not(m_Value(inner)))) {
    scan_users(inner, true);
  }
  for (llvm::User* u : cond->users()) {
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(u);
        bo && bo->getFunction() == fn && match(bo, m_Not(m_Specific(cond)))) {
      scan_users(bo, true);
    }
  }
  return out;
}

bool can_duplicate_block_for_threading(llvm::BasicBlock& BB, unsigned max_insts, unsigned& out_inst_cnt) {
  unsigned inst_cnt = 0;
  for (auto& I : BB) {
    if (llvm::isa<llvm::AllocaInst>(&I) || I.isEHPad() || llvm::isa<llvm::CallBrInst>(&I) || I.getType()->isTokenTy()) {
      return false;
    }
    if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
      if (cb->cannotDuplicate() || cb->isConvergent()) {
        return false;
      }
    }
    if (++inst_cnt > max_insts) {
      return false;
    }
  }
  out_inst_cnt = inst_cnt;
  return true;
}

std::optional<bool> resolve_pred_branch_dir(llvm::BasicBlock* BB, llvm::BasicBlock* P, llvm::PHINode* cond_phi,
                                            const llvm::SmallVectorImpl<std::pair<llvm::BranchInst*, bool>>& cond_brs,
                                            const llvm::DominatorTree& DT) {
  if (cond_phi) {
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cond_phi->getIncomingValueForBlock(P))) {
      return ci->isOne();
    }
    return std::nullopt;
  }
  for (const auto& [cbr, flip] : cond_brs) {
    llvm::BasicBlock* B = cbr->getParent();
    if (B == BB) continue;
    llvm::BasicBlock* st = cbr->getSuccessor(0);
    llvm::BasicBlock* sf = cbr->getSuccessor(1);
    if ((P == B && BB == st) || DT.dominates(llvm::BasicBlockEdge(B, st), P)) {
      return !flip;
    }
    if ((P == B && BB == sf) || DT.dominates(llvm::BasicBlockEdge(B, sf), P)) {
      return flip;
    }
  }
  return std::nullopt;
}

llvm::BasicBlock* clone_threaded_block(llvm::BasicBlock* src_bb,
                                       const llvm::SmallVectorImpl<llvm::BasicBlock*>& side_preds,
                                       llvm::BasicBlock* dst_bb, const std::string& suffix, llvm::Function& F,
                                       llvm::LLVMContext& ctx, llvm::ValueToValueMapTy& vmap) {
  llvm::BasicBlock* nb = llvm::BasicBlock::Create(ctx, src_bb->getName() + suffix, &F, src_bb);
  llvm::IRBuilder<> B(nb);
  for (llvm::PHINode& phi : src_bb->phis()) {
    if (side_preds.size() == 1) {
      vmap[&phi] = phi.getIncomingValueForBlock(side_preds[0]);
    } else {
      llvm::PHINode* nphi = B.CreatePHI(phi.getType(), side_preds.size(), phi.getName());
      for (llvm::BasicBlock* P : side_preds) {
        nphi->addIncoming(phi.getIncomingValueForBlock(P), P);
      }
      vmap[&phi] = nphi;
    }
  }
  for (llvm::Instruction& I : *src_bb) {
    if (llvm::isa<llvm::PHINode>(&I) || I.isTerminator()) continue;
    llvm::Instruction* ci = I.clone();
    ci->setName(I.getName());
    B.Insert(ci);
    vmap[&I] = ci;
  }
  B.CreateBr(dst_bb);
  for (llvm::Instruction& I : *nb) {
    if (llvm::isa<llvm::PHINode>(&I)) continue;
    llvm::RemapInstruction(&I, vmap, llvm::RF_NoModuleLevelChanges | llvm::RF_IgnoreMissingLocals);
  }
  for (llvm::BasicBlock* P : side_preds) {
    P->getTerminator()->replaceSuccessorWith(src_bb, nb);
  }
  return nb;
}

// Split correlated merge diamonds `br c -> (P_T, P_F) -> M -> br c -> (T2, F2)` whose body
// exceeds LLVM JumpThreading's small duplication threshold, separating the true/false paths
// cleanly while preserving SSA via `SSAUpdater`.
uint32_t thread_correlated_diamonds(llvm::Function& F, llvm::LLVMContext& ctx, llvm::DominatorTree& DT) {
  if (F.empty()) return 0;
  constexpr unsigned kMaxBlockInsts = 96;
  constexpr unsigned kMaxSplitsPerRun = 64;

  uint32_t threaded = 0;
  for (unsigned iter = 0; iter < kMaxSplitsPerRun; ++iter) {
    llvm::BasicBlock* target_m = nullptr;
    llvm::SmallVector<llvm::BasicBlock*, 4> true_preds;
    llvm::SmallVector<llvm::BasicBlock*, 4> false_preds;

    for (auto& BB : F) {
      if (&BB == &F.getEntryBlock() || !DT.isReachableFromEntry(&BB) || BB.hasAddressTaken()) continue;
      auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
      if (!br || !br->isConditional()) continue;
      llvm::BasicBlock* t_dst = br->getSuccessor(0);
      llvm::BasicBlock* f_dst = br->getSuccessor(1);
      if (t_dst == f_dst || t_dst == &BB || f_dst == &BB) continue;

      unsigned inst_cnt = 0;
      if (!can_duplicate_block_for_threading(BB, kMaxBlockInsts, inst_cnt)) continue;

      llvm::SmallVector<llvm::BasicBlock*, 4> preds;
      llvm::DenseSet<llvm::BasicBlock*> pred_seen;
      bool dup_or_self = false;
      for (llvm::BasicBlock* P : llvm::predecessors(&BB)) {
        if (P == &BB || !DT.isReachableFromEntry(P) || DT.dominates(&BB, P) || !pred_seen.insert(P).second) {
          dup_or_self = true;
          break;
        }
        preds.push_back(P);
      }
      if (dup_or_self || preds.size() < 2) continue;

      llvm::Value* cond = br->getCondition();
      if (!cond || llvm::isa<llvm::Constant>(cond)) continue;
      auto* cond_phi = llvm::dyn_cast<llvm::PHINode>(cond);
      if (cond_phi && cond_phi->getParent() != &BB) cond_phi = nullptr;
      auto cond_brs =
          cond_phi ? llvm::SmallVector<std::pair<llvm::BranchInst*, bool>, 8>{} : collect_cond_branches(cond, &F);

      true_preds.clear();
      false_preds.clear();
      bool all_known = true;
      for (llvm::BasicBlock* P : preds) {
        std::optional<bool> known = resolve_pred_branch_dir(&BB, P, cond_phi, cond_brs, DT);
        if (!known) {
          all_known = false;
          break;
        }
        if (*known) {
          true_preds.push_back(P);
        } else {
          false_preds.push_back(P);
        }
      }
      if (all_known && !true_preds.empty() && !false_preds.empty()) {
        target_m = &BB;
        break;
      }
    }

    if (!target_m) break;

    auto* br = llvm::cast<llvm::BranchInst>(target_m->getTerminator());
    llvm::BasicBlock* t_dst = br->getSuccessor(0);
    llvm::BasicBlock* f_dst = br->getSuccessor(1);

    llvm::ValueToValueMapTy vmap_t, vmap_f;
    llvm::BasicBlock* m_t = clone_threaded_block(target_m, true_preds, t_dst, ".thT", F, ctx, vmap_t);
    llvm::BasicBlock* m_f = clone_threaded_block(target_m, false_preds, f_dst, ".thF", F, ctx, vmap_f);

    // Detach `target_m` from `t_dst`/`f_dst` before running `SSAUpdater` so predecessor
    // walks from downstream blocks only traverse `m_t` and `m_f`.
    br->eraseFromParent();
    new llvm::UnreachableInst(ctx, target_m);

    auto update_succ_phis = [&](llvm::BasicBlock* succ, llvm::BasicBlock* new_pred,
                                const llvm::ValueToValueMapTy& vmap) {
      for (llvm::PHINode& phi : succ->phis()) {
        for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
          if (phi.getIncomingBlock(i) == target_m) {
            phi.setIncomingBlock(i, new_pred);
            llvm::Value* iv = phi.getIncomingValue(i);
            if (auto it = vmap.find(iv); it != vmap.end() && it->second) {
              phi.setIncomingValue(i, it->second);
            }
          }
        }
      }
    };
    update_succ_phis(t_dst, m_t, vmap_t);
    update_succ_phis(f_dst, m_f, vmap_f);

    // Rewrite any values defined in `target_m` that are still used in reachable downstream blocks.
    for (llvm::Instruction& I : *target_m) {
      if (I.getType()->isVoidTy() || I.use_empty()) continue;
      llvm::SmallVector<llvm::Use*, 8> ext_uses;
      llvm::SmallVector<llvm::Use*, 4> unreach_uses;
      for (llvm::Use& U : I.uses()) {
        auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
        if (ui && ui->getParent() == target_m) continue;
        if (ui && !DT.isReachableFromEntry(ui->getParent())) {
          unreach_uses.push_back(&U);
          continue;
        }
        ext_uses.push_back(&U);
      }
      for (llvm::Use* U : unreach_uses) {
        U->set(llvm::PoisonValue::get(I.getType()));
      }
      if (ext_uses.empty()) continue;
      llvm::Value* vt = vmap_t.lookup(&I);
      llvm::Value* vf = vmap_f.lookup(&I);
      if (!vt || !vf) continue;
      llvm::SSAUpdater updater;
      updater.Initialize(I.getType(), I.getName());
      updater.AddAvailableValue(m_t, vt);
      updater.AddAvailableValue(m_f, vf);
      for (llvm::Use* U : ext_uses) {
        updater.RewriteUse(*U);
      }
    }

    while (!target_m->empty()) {
      llvm::Instruction& last = target_m->back();
      if (!last.getType()->isVoidTy()) {
        last.replaceAllUsesWith(llvm::PoisonValue::get(last.getType()));
      }
      last.eraseFromParent();
    }
    target_m->eraseFromParent();
    DT.recalculate(F);
    ++threaded;
  }
  return threaded;
}

// Peel acyclic preheader edges whose incoming condition value is constant away from loop headers
// (or partial merges) while preserving CFG reducibility, bounding cloned instructions, and
// repairing all external and backedge PHI SSA uses via `SSAUpdater`.
uint32_t thread_preheader_branches(llvm::Function& F, llvm::LLVMContext& ctx, llvm::DominatorTree& DT) {
  if (F.empty()) return 0;
  constexpr unsigned kMaxBlockInsts = 96;
  constexpr unsigned kMaxSplitsPerRun = 64;
  constexpr unsigned kMaxClonedInstsPerFn = 1024;

  uint32_t peeled = 0;
  unsigned total_cloned_insts = 0;
  for (unsigned iter = 0; iter < kMaxSplitsPerRun; ++iter) {
    ir::CfgReachabilityCache cfg_reach;
    llvm::BasicBlock* target_hdr = nullptr;
    llvm::SmallVector<llvm::BasicBlock*, 4> peel_preds;
    llvm::SmallVector<llvm::BasicBlock*, 4> rem_preds;
    bool chosen_dir = false;
    bool chosen_all_rem_opposite = false;
    unsigned chosen_inst_cnt = 0;

    for (auto& Header : F) {
      if (&Header == &F.getEntryBlock() || !DT.isReachableFromEntry(&Header) || Header.hasAddressTaken()) continue;
      auto* br = llvm::dyn_cast<llvm::BranchInst>(Header.getTerminator());
      if (!br || !br->isConditional()) continue;
      llvm::BasicBlock* t_dst = br->getSuccessor(0);
      llvm::BasicBlock* f_dst = br->getSuccessor(1);
      if (t_dst == f_dst || t_dst == &Header || f_dst == &Header) continue;

      llvm::Value* cond = br->getCondition();
      if (!cond || llvm::isa<llvm::Constant>(cond)) continue;

      unsigned inst_cnt = 0;
      if (!can_duplicate_block_for_threading(Header, kMaxBlockInsts, inst_cnt)) continue;
      if (total_cloned_insts + inst_cnt > kMaxClonedInstsPerFn) continue;

      llvm::SmallVector<llvm::BasicBlock*, 8> preds;
      llvm::DenseSet<llvm::BasicBlock*> pred_seen;
      bool bad_preds = false;
      for (llvm::BasicBlock* P : llvm::predecessors(&Header)) {
        if (P == &Header || !DT.isReachableFromEntry(P) || !pred_seen.insert(P).second) {
          bad_preds = true;
          break;
        }
        preds.push_back(P);
      }
      if (bad_preds || preds.size() < 2) continue;

      auto* cond_phi = llvm::dyn_cast<llvm::PHINode>(cond);
      if (cond_phi && cond_phi->getParent() != &Header) cond_phi = nullptr;
      auto cond_brs =
          cond_phi ? llvm::SmallVector<std::pair<llvm::BranchInst*, bool>, 8>{} : collect_cond_branches(cond, &F);

      llvm::SmallVector<std::optional<bool>, 8> pred_dirs;
      pred_dirs.reserve(preds.size());
      bool any_known = false;
      for (llvm::BasicBlock* P : preds) {
        std::optional<bool> d = resolve_pred_branch_dir(&Header, P, cond_phi, cond_brs, DT);
        if (d.has_value()) any_known = true;
        pred_dirs.push_back(d);
      }
      if (!any_known) continue;

      const auto& reach_from_hdr = cfg_reach.non_empty_reachable_bbs(&Header);

      bool found_dir = false;
      for (bool known_dir : {false, true}) {
        peel_preds.clear();
        rem_preds.clear();
        bool header_in_loop = false;
        bool all_rem_in_loop = true;
        bool all_rem_opposite = true;

        for (size_t i = 0; i < preds.size(); ++i) {
          llvm::BasicBlock* P = preds[i];
          const bool p_in_loop = reach_from_hdr.contains(P);
          if (!p_in_loop && pred_dirs[i].has_value() && *pred_dirs[i] == known_dir) {
            peel_preds.push_back(P);
          } else {
            rem_preds.push_back(P);
            if (p_in_loop) {
              header_in_loop = true;
            } else {
              all_rem_in_loop = false;
            }
            if (!pred_dirs[i].has_value() || *pred_dirs[i] != !known_dir) {
              all_rem_opposite = false;
            }
          }
        }
        if (peel_preds.empty() || rem_preds.empty()) continue;

        llvm::BasicBlock* known_succ = known_dir ? t_dst : f_dst;
        llvm::BasicBlock* other_succ = known_dir ? f_dst : t_dst;

        if (header_in_loop) {
          const bool known_reaches_hdr = cfg_reach.non_empty_reachable_bbs(known_succ).contains(&Header);
          const bool other_reaches_hdr = cfg_reach.non_empty_reachable_bbs(other_succ).contains(&Header);
          const bool allow_zero_trip_bypass = !known_reaches_hdr;
          const bool allow_loop_rotation = all_rem_in_loop && !other_reaches_hdr;
          bool allow_first_iter_flag = false;
          if (all_rem_opposite) {
            if (!other_reaches_hdr) {
              allow_first_iter_flag = true;
            } else if (all_rem_in_loop) {
              // Compute the remaining loop SCC containing `Header` after folding `Header -> other_succ`
              // and verify `known_succ` enters that SCC at most at one distinct block.
              llvm::DenseSet<const llvm::BasicBlock*> from_other;
              llvm::SmallVector<const llvm::BasicBlock*, 16> work;
              from_other.insert(&Header);
              if (from_other.insert(other_succ).second) {
                work.push_back(other_succ);
              }
              while (!work.empty()) {
                const llvm::BasicBlock* cur = work.pop_back_val();
                for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
                  if (succ == &Header) continue;
                  if (from_other.insert(succ).second) {
                    work.push_back(succ);
                  }
                }
              }
              llvm::DenseSet<const llvm::BasicBlock*> rem_scc;
              rem_scc.insert(&Header);
              for (const llvm::BasicBlock* B : from_other) {
                if (B != &Header && cfg_reach.non_empty_reachable_bbs(B).contains(&Header)) {
                  rem_scc.insert(B);
                }
              }
              llvm::DenseSet<const llvm::BasicBlock*> visited;
              llvm::DenseSet<const llvm::BasicBlock*> scc_entries;
              work.clear();
              visited.insert(known_succ);
              work.push_back(known_succ);
              while (!work.empty()) {
                const llvm::BasicBlock* cur = work.pop_back_val();
                if (rem_scc.contains(cur)) {
                  scc_entries.insert(cur);
                  if (scc_entries.size() > 1) break;
                  continue;
                }
                for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
                  if (visited.insert(succ).second) {
                    work.push_back(succ);
                  }
                }
              }
              allow_first_iter_flag = (scc_entries.size() <= 1);
            }
          }
          if (!allow_zero_trip_bypass && !allow_loop_rotation && !allow_first_iter_flag) {
            continue;
          }
        }

        target_hdr = &Header;
        chosen_dir = known_dir;
        chosen_all_rem_opposite = all_rem_opposite;
        chosen_inst_cnt = inst_cnt;
        found_dir = true;
        break;
      }
      if (found_dir) break;
    }

    if (!target_hdr) break;

    auto* br = llvm::cast<llvm::BranchInst>(target_hdr->getTerminator());
    llvm::BasicBlock* t_dst = br->getSuccessor(0);
    llvm::BasicBlock* f_dst = br->getSuccessor(1);
    llvm::BasicBlock* known_succ = chosen_dir ? t_dst : f_dst;
    llvm::BasicBlock* other_succ = chosen_dir ? f_dst : t_dst;

    llvm::ValueToValueMapTy vmap_peel;
    llvm::BasicBlock* header_peel =
        clone_threaded_block(target_hdr, peel_preds, known_succ, ".peel", F, ctx, vmap_peel);

    for (llvm::PHINode& phi : target_hdr->phis()) {
      for (llvm::BasicBlock* P : peel_preds) {
        int idx = phi.getBasicBlockIndex(P);
        if (idx >= 0) {
          phi.removeIncomingValue(static_cast<unsigned>(idx), /*DeletePHIIfEmpty=*/false);
        }
      }
    }

    if (chosen_all_rem_opposite) {
      llvm::IRBuilder<> HB(br);
      HB.CreateBr(other_succ);
      br->eraseFromParent();
      for (llvm::PHINode& phi : known_succ->phis()) {
        for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
          if (phi.getIncomingBlock(i) == target_hdr) {
            phi.setIncomingBlock(i, header_peel);
            llvm::Value* iv = phi.getIncomingValue(i);
            if (auto it = vmap_peel.find(iv); it != vmap_peel.end() && it->second) {
              phi.setIncomingValue(i, it->second);
            }
          }
        }
      }
    } else {
      for (llvm::PHINode& phi : known_succ->phis()) {
        const unsigned orig_n = phi.getNumIncomingValues();
        for (unsigned i = 0; i < orig_n; ++i) {
          if (phi.getIncomingBlock(i) == target_hdr) {
            llvm::Value* iv = phi.getIncomingValue(i);
            if (auto it = vmap_peel.find(iv); it != vmap_peel.end() && it->second) {
              iv = it->second;
            }
            phi.addIncoming(iv, header_peel);
          }
        }
      }
    }

    // Recompute reachability on the updated CFG before rewriting SSA uses so dead cycles
    // (such as zero-trip bypassed loops) are skipped and then cleanly deleted.
    DT.recalculate(F);

    llvm::SmallVector<llvm::Instruction*, 32> header_defs;
    for (llvm::Instruction& I : *target_hdr) {
      if (!I.getType()->isVoidTy() && !I.use_empty()) {
        header_defs.push_back(&I);
      }
    }
    for (llvm::Instruction* def : header_defs) {
      llvm::SmallVector<llvm::Use*, 8> ext_uses;
      for (llvm::Use& U : def->uses()) {
        auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
        if (!ui) continue;
        if (!DT.isReachableFromEntry(ui->getParent())) continue;
        if (auto* uphi = llvm::dyn_cast<llvm::PHINode>(ui)) {
          llvm::BasicBlock* inc_bb = uphi->getIncomingBlock(U);
          if (!DT.isReachableFromEntry(inc_bb) || inc_bb == target_hdr) continue;
          ext_uses.push_back(&U);
          continue;
        }
        if (ui->getParent() == target_hdr || ui->getParent() == header_peel) continue;
        ext_uses.push_back(&U);
      }
      if (ext_uses.empty()) continue;
      llvm::Value* vp = vmap_peel.lookup(def);
      if (!vp) continue;
      llvm::SSAUpdater updater;
      updater.Initialize(def->getType(), def->getName());
      updater.AddAvailableValue(target_hdr, def);
      updater.AddAvailableValue(header_peel, vp);
      for (llvm::Use* U : ext_uses) {
        updater.RewriteUse(*U);
      }
    }

    if (llvm::removeUnreachableBlocks(F)) {
      DT.recalculate(F);
    }
    total_cloned_insts += chosen_inst_cnt;
    ++peeled;
  }
  return peeled;
}

}  // namespace

namespace passes {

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
    if (uint32_t lowered = lower_select_tree_switches(F, ctx, *dt); lowered > 0) {
      total += lowered;
      dt->recalculate(F);
      cfg_changed = true;
    }
    total += fold_narrow_domain_icmps(F, ctx, *dt);
    total += simplify_boolean_cone_branches(F, ctx, *dt, dl);
    total += specialize_phi_loop_exits(F, *dt, dl);
    if (uint32_t threaded = thread_correlated_diamonds(F, ctx, *dt); threaded > 0) {
      total += threaded;
      cfg_changed = true;
    }
    if (uint32_t peeled = thread_preheader_branches(F, ctx, *dt); peeled > 0) {
      total += peeled;
      cfg_changed = true;
    }
    bool sink_cfg_changed = false;
    total += lower_dead_sink_stores(F, dl, *dt, sink_cfg_changed);
    if (sink_cfg_changed) {
      cfg_changed = true;
      total += thread_correlated_diamonds(F, ctx, *dt);
    }
    total += sink_pure_to_single_pred_succ(F, *dt);
    total += propagate_dominating_bools(F, *dt, dl);
    const uint32_t spec_changes = specialize_under_dominating_conditions(F, *dt, dl);
    total += spec_changes;
    if (spec_changes > 0) {
      total += fold_narrow_domain_icmps(F, ctx, *dt);
    }
    total += specialize_cond_branch_phi_edges(F, *dt, dl);
    total += specialize_phi_loop_exits(F, *dt, dl);
    total += fold_correlated_bool_ops(F, *dt, dl);
    total += fold_correlated_selects_and_diamond_phis(F, *dt, dl);
    if (fam && cfg_changed) {
      fam->invalidate(F, llvm::PreservedAnalyses::none());
    }
  }
  return total;
}

}  // namespace passes

}  // namespace karyo
