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
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/SSAUpdater.h>
#include <llvm/Transforms/Utils/ValueMapper.h>

#include <algorithm>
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
    return src->getType()->isIntegerTy(1) || is_provably_boolean(src) == DomainCertainty::Proven;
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
    if (non_const) {
      if (llvm::isa<llvm::Argument>(non_const) || llvm::isa<llvm::LoadInst>(non_const) ||
          llvm::isa<llvm::CallBase>(non_const) || llvm::isa<llvm::PHINode>(non_const)) {
        return true;
      }
      if (non_const->getType()->isIntegerTy() &&
          (non_const->getType()->isIntegerTy(1) || is_provably_boolean(non_const) == DomainCertainty::Proven)) {
        return true;
      }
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

// Simplifies conditional branches whose condition is a finite boolean-cone expression
// (for example, `icmp eq (add (mul %b01, C1), (select (%b01 == 0), C2, C3)), T`) back to
// a constant or an equivalent dominating `{0, 1}` condition so downstream edge propagation
// and specialization see the underlying boolean predicate directly.
uint32_t simplify_boolean_cone_branches(llvm::Function& F, llvm::LLVMContext& ctx, const llvm::DominatorTree& DT) {
  if (F.empty()) return 0;

  auto is_simple_scalar_leaf = [](const llvm::Value* v) -> bool {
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
  };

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

  uint32_t changes = 0;
  for (llvm::BasicBlock& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!br || !br->isConditional() || br->getSuccessor(0) == br->getSuccessor(1)) continue;
    llvm::Value* cond = br->getCondition();
    if (!cond || !cond->getType()->isIntegerTy(1) || is_already_simple_branch_cond(cond)) continue;

    BooleanConeImplications imps = analyze_boolean_cone_implications(
        cond, 2, [](const llvm::APInt& v) -> int32_t { return v.isOne() ? 1 : 0; }, /*max_leaves=*/12, &DT);
    if (!imps.is_proven() || imps.buckets.size() != 2) continue;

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
    llvm::DenseMap<const llvm::Value*, llvm::APInt> b0_map;
    b0_map.reserve(b0.implied_consts.size());
    for (const auto& [cv, ap] : b0.implied_consts) {
      b0_map.try_emplace(cv, ap);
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
      if (!cv->getType()->isIntegerTy(1) && is_provably_boolean(cv) != DomainCertainty::Proven) continue;

      auto* mv = const_cast<llvm::Value*>(cv);
      if (auto* vi = llvm::dyn_cast<llvm::Instruction>(mv); vi && !DT.dominates(vi, br)) continue;

      const int tier = classify_tier(mv);
      const bool better = !best || tier < best_tier || (tier == best_tier && best_c1_is_zero && !one_to_zero);
      if (better) {
        best = mv;
        best_tier = tier;
        best_c1_is_zero = one_to_zero;
      }
    }

    if (!best) continue;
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

// Dominator-tree scoped path-sensitive specialization powered by exact finite-boolean cone
// implication (`analyze_boolean_cone_implications`): for any dominating `switch` or conditional
// `br`, infers every scalar node in its 0/1-leaf cone that is invariant on the taken destination
// bucket (regardless of how arithmetic/selects were reassociated) plus direct equality bindings,
// and specializes dominated operands down the dominator subtree.
uint32_t specialize_under_dominating_conditions(llvm::Function& F, const llvm::DominatorTree& DT,
                                                const llvm::DataLayout& dl) {
  if (F.empty() || !DT.getRootNode()) return 0;
  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  uint32_t changes = 0;
  llvm::DenseMap<llvm::Value*, llvm::APInt> env;

  struct UndoEntry {
    llvm::Value* key = nullptr;
    std::optional<llvm::APInt> prev;
  };

  auto bind = [&](llvm::Value* v, const llvm::APInt& val, llvm::SmallVectorImpl<UndoEntry>& undo) {
    if (!v || llvm::isa<llvm::Constant>(v) || !v->getType()->isIntegerTy()) return;
    if (v->getType()->getIntegerBitWidth() != val.getBitWidth()) return;
    auto it = env.find(v);
    if (it != env.end()) {
      if (it->second == val) return;
      undo.push_back({v, it->second});
      it->second = val;
    } else {
      undo.push_back({v, std::nullopt});
      env.try_emplace(v, val);
    }
  };

  std::function<void(llvm::Value*, bool, llvm::SmallVectorImpl<UndoEntry>&, unsigned)> record_bool =
      [&](llvm::Value* cond, bool is_true, llvm::SmallVectorImpl<UndoEntry>& undo, unsigned depth) {
        if (!cond || llvm::isa<llvm::Constant>(cond) || depth > 4) return;
        if (cond->getType()->isIntegerTy(1)) {
          bind(cond, llvm::APInt(1, is_true ? 1 : 0), undo);
        }
        llvm::Value* inner = nullptr;
        if (match(cond, m_Not(m_Value(inner)))) {
          record_bool(inner, !is_true, undo, depth + 1);
          return;
        }
        if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(cond); tr && tr->getType()->isIntegerTy(1)) {
          llvm::Value* src = tr->getOperand(0);
          if (is_bool01_val(src, dl)) {
            bind(src, llvm::APInt(src->getType()->getIntegerBitWidth(), is_true ? 1 : 0), undo);
          }
          return;
        }
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cond); ic && ic->isEquality()) {
          llvm::Value* x = nullptr;
          const llvm::APInt* c = nullptr;
          if (match(ic->getOperand(1), m_APInt(c))) {
            x = ic->getOperand(0);
          } else if (match(ic->getOperand(0), m_APInt(c))) {
            x = ic->getOperand(1);
          }
          if (x && x->getType()->isIntegerTy() && !llvm::isa<llvm::Constant>(x)) {
            if ((ic->getPredicate() == llvm::ICmpInst::ICMP_EQ && is_true) ||
                (ic->getPredicate() == llvm::ICmpInst::ICMP_NE && !is_true)) {
              bind(x, *c, undo);
            } else if (is_bool01_val(x, dl) && (c->isZero() || c->isOne())) {
              bool x_is_one =
                  (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ) ? (c->isOne() == is_true) : (c->isOne() != is_true);
              bind(x, llvm::APInt(x->getType()->getIntegerBitWidth(), x_is_one ? 1 : 0), undo);
            }
          }
        }
      };

  struct CachedTermImps {
    BooleanConeImplications imps;
    llvm::DenseMap<llvm::BasicBlock*, uint32_t> succ_bucket;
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
    } else if (auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
               br && br->isConditional() && br->getSuccessor(0) != br->getSuccessor(1) &&
               !llvm::isa<llvm::Constant>(br->getCondition())) {
      slot->succ_bucket[br->getSuccessor(1)] = 0;
      slot->succ_bucket[br->getSuccessor(0)] = 1;
      slot->imps = analyze_boolean_cone_implications(
          br->getCondition(), 2, [](const llvm::APInt& out_v) -> int32_t { return out_v.isOne() ? 1 : 0; },
          /*max_leaves=*/12, &DT);
    }
    return *slot;
  };

  llvm::SmallVector<llvm::SelectInst*, 16> dead_sels;
  std::function<void(const llvm::DomTreeNode*)> dfs = [&](const llvm::DomTreeNode* node) {
    llvm::BasicBlock* BB = node->getBlock();
    llvm::SmallVector<UndoEntry, 16> undo;

    if (llvm::BasicBlock* pred = BB->getUniquePredecessor()) {
      // 1. Exact finite-boolean cone implications (covers switches including default/multi-case
      //    destinations as well as arbitrary boolean-cone conditional branches).
      const CachedTermImps& ci = get_term_imps(pred);
      if (ci.imps.is_proven()) {
        if (auto bit = ci.succ_bucket.find(BB); bit != ci.succ_bucket.end() && bit->second < ci.imps.buckets.size()) {
          const BooleanConeBucket& bkt = ci.imps.buckets[bit->second];
          if (bkt.reachable) {
            for (const auto& [cv, ap] : bkt.implied_consts) {
              auto* mv = const_cast<llvm::Value*>(cv);
              bind(mv, ap, undo);
              if (ap.getBitWidth() == 1) {
                record_bool(mv, ap.isOne(), undo, 0);
              }
            }
          }
        }
      }

      // 2. Direct single-edge equality bindings for non-boolean-cone branches/switches.
      llvm::BasicBlockEdge edge(pred, BB);
      if (edge.isSingleEdge()) {
        if (auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
            br && br->isConditional() && !llvm::isa<llvm::Constant>(br->getCondition())) {
          record_bool(br->getCondition(), BB == br->getSuccessor(0), undo, 0);
        } else if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(pred->getTerminator());
                   sw && sw->getCondition()->getType()->isIntegerTy() &&
                   !llvm::isa<llvm::Constant>(sw->getCondition()) && sw->getDefaultDest() != BB) {
          for (const auto& swc : sw->cases()) {
            if (swc.getCaseSuccessor() == BB) {
              bind(sw->getCondition(), swc.getCaseValue()->getValue(), undo);
              if (sw->getCondition()->getType()->isIntegerTy(1)) {
                record_bool(sw->getCondition(), swc.getCaseValue()->isOne(), undo, 0);
              }
              break;
            }
          }
        }
      }
    }

    if (!env.empty()) {
      llvm::DenseMap<llvm::Value*, llvm::Value*> bb_cache;
      llvm::DenseMap<llvm::Value*, llvm::Value*> bb_cache_nonpoison;
      for (llvm::Instruction& I : *BB) {
        if (llvm::isa<llvm::PHINode>(&I)) continue;
        const bool forbid_poison_rewrite = llvm::isa<llvm::FreezeInst>(&I) || freeze_cone.contains(&I);
        auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
        auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
        for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
          if (sw_inst && oi >= 1) continue;
          if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
            continue;
          }
          llvm::Value* op = I.getOperand(oi);
          if (!op || llvm::isa<llvm::Constant>(op) || !op->getType()->isIntegerTy() ||
              op->getType()->getIntegerBitWidth() > 128) {
            continue;
          }
          auto& active_cache = forbid_poison_rewrite ? bb_cache_nonpoison : bb_cache;
          llvm::Value* repl = nullptr;
          if (auto it = active_cache.find(op); it != active_cache.end()) {
            repl = it->second;
          } else {
            repl = try_simplify_under_env(op, env, /*allow_poison=*/!forbid_poison_rewrite);
            active_cache.try_emplace(op, repl);
          }
          if (repl && repl != op) {
            I.setOperand(oi, repl);
            ++changes;
          }
        }
        if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getCondition())) {
            sel->replaceAllUsesWith(ci->isOne() ? sel->getTrueValue() : sel->getFalseValue());
            if (std::find(dead_sels.begin(), dead_sels.end(), sel) == dead_sels.end()) {
              dead_sels.push_back(sel);
            }
            ++changes;
          }
        }
      }
    }

    for (const llvm::DomTreeNode* child : node->children()) {
      dfs(child);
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
  for (llvm::SelectInst* sel : dead_sels) {
    if (sel->use_empty()) {
      sel->eraseFromParent();
    }
  }
  return changes;
}

// Simplify correlated intra-block boolean expressions:
// - `and (icmp eq x, K), rhs` -> fold `rhs` under `x = K`
// - `or  (icmp ne x, K), rhs` -> fold `rhs` under `x = K`
// - `select (icmp eq/ne x, K), t, f` -> fold the implied arm under `x = K`
uint32_t fold_correlated_bool_ops(llvm::Function& F) {
  uint32_t changes = 0;
  auto match_eq_const = [](llvm::Value* v, llvm::ICmpInst::Predicate want_pred, llvm::Value*& out_x,
                           const llvm::APInt*& out_k) -> bool {
    auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v);
    if (!ic || ic->getPredicate() != want_pred || !ic->getOperand(0)->getType()->isIntegerTy()) return false;
    if (match(ic->getOperand(1), m_APInt(out_k)) && !llvm::isa<llvm::Constant>(ic->getOperand(0))) {
      out_x = ic->getOperand(0);
      return true;
    }
    if (match(ic->getOperand(0), m_APInt(out_k)) && !llvm::isa<llvm::Constant>(ic->getOperand(1))) {
      out_x = ic->getOperand(1);
      return true;
    }
    return false;
  };

  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  llvm::SmallVector<llvm::Instruction*, 16> dead;
  for (auto& BB : F) {
    for (auto& I : BB) {
      const bool forbid_poison = freeze_cone.contains(&I);
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I); bo && bo->getType()->isIntegerTy(1)) {
        if (bo->getOpcode() == llvm::Instruction::And) {
          for (unsigned side = 0; side < 2; ++side) {
            llvm::Value* x = nullptr;
            const llvm::APInt* k = nullptr;
            llvm::Value* guard = bo->getOperand(side);
            llvm::Value* other = bo->getOperand(1 - side);
            if (!match_eq_const(guard, llvm::ICmpInst::ICMP_EQ, x, k)) continue;
            bool ev_poison = false;
            if (auto ev = passes::try_eval_under_const(other, x, *k, &ev_poison); ev && !(forbid_poison && ev_poison)) {
              llvm::Value* repl = ev->isOne() ? guard : llvm::ConstantInt::getFalse(bo->getType());
              bo->replaceAllUsesWith(repl);
              dead.push_back(bo);
              ++changes;
              break;
            }
          }
        } else if (bo->getOpcode() == llvm::Instruction::Or) {
          for (unsigned side = 0; side < 2; ++side) {
            llvm::Value* x = nullptr;
            const llvm::APInt* k = nullptr;
            llvm::Value* guard = bo->getOperand(side);
            llvm::Value* other = bo->getOperand(1 - side);
            if (!match_eq_const(guard, llvm::ICmpInst::ICMP_NE, x, k)) continue;
            bool ev_poison = false;
            if (auto ev = passes::try_eval_under_const(other, x, *k, &ev_poison); ev && !(forbid_poison && ev_poison)) {
              llvm::Value* repl = ev->isZero() ? guard : llvm::ConstantInt::getTrue(bo->getType());
              bo->replaceAllUsesWith(repl);
              dead.push_back(bo);
              ++changes;
              break;
            }
          }
        }
      } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I);
                 sel && sel->getCondition()->getType()->isIntegerTy(1)) {
        llvm::Value* x = nullptr;
        const llvm::APInt* k = nullptr;
        if (match_eq_const(sel->getCondition(), llvm::ICmpInst::ICMP_EQ, x, k) &&
            !llvm::isa<llvm::Constant>(sel->getTrueValue())) {
          bool ev_poison = false;
          if (auto ev = passes::try_eval_under_const(sel->getTrueValue(), x, *k, &ev_poison);
              ev && !(forbid_poison && ev_poison)) {
            sel->setTrueValue(llvm::ConstantInt::get(sel->getType(), *ev));
            ++changes;
          }
        } else if (match_eq_const(sel->getCondition(), llvm::ICmpInst::ICMP_NE, x, k) &&
                   !llvm::isa<llvm::Constant>(sel->getFalseValue())) {
          bool ev_poison = false;
          if (auto ev = passes::try_eval_under_const(sel->getFalseValue(), x, *k, &ev_poison);
              ev && !(forbid_poison && ev_poison)) {
            sel->setFalseValue(llvm::ConstantInt::get(sel->getType(), *ev));
            ++changes;
          }
        }
      }
    }
  }
  for (llvm::Instruction* d : dead) {
    if (d->use_empty()) d->eraseFromParent();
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
    total += simplify_boolean_cone_branches(F, ctx, *dt);
    if (uint32_t threaded = thread_correlated_diamonds(F, ctx, *dt); threaded > 0) {
      total += threaded;
      cfg_changed = true;
    }
    if (uint32_t peeled = thread_preheader_branches(F, ctx, *dt); peeled > 0) {
      total += peeled;
      cfg_changed = true;
    }
    total += sink_pure_to_single_pred_succ(F, *dt);
    total += propagate_dominating_bools(F, *dt, dl);
    total += specialize_under_dominating_conditions(F, *dt, dl);
    total += fold_correlated_bool_ops(F);
    if (fam && cfg_changed) {
      fam->invalidate(F, llvm::PreservedAnalyses::none());
    }
  }
  return total;
}

}  // namespace passes

}  // namespace karyo
