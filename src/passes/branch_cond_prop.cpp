#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Transforms/Utils/Local.h>

#include <algorithm>
#include <functional>
#include <memory>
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

std::unique_ptr<SelTreeNode> build_select_tree(llvm::Value* v, llvm::SwitchInst* sw, unsigned depth, unsigned& leaves) {
  if (!v || depth > 4 || leaves > 16) return nullptr;
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    if (++leaves > 16) return nullptr;
    auto node = std::make_unique<SelTreeNode>();
    node->leaf_bb = lookup_switch_dest(sw, ci);
    return node;
  }
  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    if (!sel->getCondition()->getType()->isIntegerTy(1)) return nullptr;
    auto tb = build_select_tree(sel->getTrueValue(), sw, depth + 1, leaves);
    auto fb = build_select_tree(sel->getFalseValue(), sw, depth + 1, leaves);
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
    auto tb = build_select_tree(llvm::ConstantInt::get(ity, 1), sw, depth + 1, leaves);
    auto fb = build_select_tree(llvm::ConstantInt::get(ity, 0), sw, depth + 1, leaves);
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
    auto tb = build_select_tree(llvm::ConstantInt::getAllOnesValue(ity), sw, depth + 1, leaves);
    auto fb = build_select_tree(llvm::ConstantInt::get(ity, 0), sw, depth + 1, leaves);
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
// of `i1`) with constant leaves into a `br i1` decision tree while preserving PHI multiplicities.
uint32_t lower_select_tree_switches(llvm::Function& F, llvm::LLVMContext& ctx) {
  if (F.empty()) return 0;
  llvm::DominatorTree DT(F);

  llvm::SmallVector<llvm::SwitchInst*, 8> work_sw;
  for (auto& BB : F) {
    if (!DT.isReachableFromEntry(&BB)) continue;
    if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(BB.getTerminator())) {
      llvm::Value* cond = sw->getCondition();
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
    auto root = build_select_tree(sw->getCondition(), sw, 0, leaves);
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
      if (sink_target) {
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
    if (!edge.isSingleEdge() || !x || !x->getType()->isIntegerTy()) return;
    auto replace_01 = [&](llvm::Value* v01, bool v) {
      if (!v01 || !v01->getType()->isIntegerTy()) return;
      llvm::Constant* c = llvm::ConstantInt::get(v01->getType(), v ? 1 : 0);
      changes += llvm::replaceDominatedUsesWith(v01, c, DT, edge);
    };
    unsigned xbw = x->getType()->getIntegerBitWidth();
    if (xbw == 1 || llvm::computeKnownBits(x, dl).countMinLeadingZeros() >= xbw - 1) {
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
    if (!edge.isSingleEdge() || !bcond || !bcond->getType()->isIntegerTy(1)) return;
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
    if (!edge.isSingleEdge()) return;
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
        unsigned xbw = x->getType()->getIntegerBitWidth();
        if (xbw > 1 && llvm::computeKnownBits(x, dl).countMinLeadingZeros() >= xbw - 1 && (c->isZero() || c->isOne())) {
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
      } else if (llvm::computeKnownBits(sw_c, dl).countMinLeadingZeros() >= bw - 1) {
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

}  // namespace

namespace passes {

uint32_t propagate_branch_conditions(llvm::Module& mod) {
  uint32_t total = 0;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  for (auto& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;
    total += lower_select_tree_switches(F, ctx);
    llvm::DominatorTree DT(F);
    total += sink_pure_to_single_pred_succ(F, DT);
    total += propagate_dominating_bools(F, DT, dl);
  }
  return total;
}

}  // namespace passes

}  // namespace karyo
