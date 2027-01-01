#include <karyo/llvm_compat.hpp>
#include "branch_cond_prop_internal.hpp"
#include "cone_eval.hpp"

#include <karyo/alloca_analysis.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/SSAUpdater.h>
#include <llvm/Transforms/Utils/ValueMapper.h>

#include <optional>
#include <string>
#include <utility>

namespace karyo::passes::bcp_detail {

using namespace llvm::PatternMatch;

namespace {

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

}  // namespace

// Lowers non-volatile, non-atomic `addrspace(0)` stores through `select i1 %cond, ptr %p1, ptr %p2`
// when one arm (or both) targets a provably dead, in-bounds slice of an unescaped static entry
// alloca: erases both-dead stores outright and lowers single-dead stores into a guarded branch
// `if (%cond) store V, %real_ptr`, inserting `freeze` on potentially-`undef` conditions.
uint32_t lower_dead_sink_stores(llvm::Function& F, const llvm::DataLayout& dl, llvm::DominatorTree& DT,
                                bool& out_cfg_changed) {
  out_cfg_changed = false;
  if (F.empty()) return 0;

  ir::AllocaAnalysisOptions opts;
  opts.require_constant_offsets = false;
  opts.allow_phi_select = true;
  opts.allow_mixed_phi_select = true;
  opts.allow_clobber_range = true;
  opts.allow_mem_transfer = false;
  opts.check_access_in_bounds = false;

  llvm::DenseMap<const llvm::AllocaInst*, ir::AllocaSummary> summaries;
  for (llvm::Instruction& I : F.getEntryBlock()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->isStaticAlloca() && ai->getAddressSpace() == 0) {
      summaries.try_emplace(ai, ir::analyze_static_alloca(ai, dl, opts));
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
    const ir::AllocaSummary& summary = it->second;
    if (summary.escaped || !summary.mem_transfers.empty()) return false;
    if (off.getBitWidth() == 0 || (off.getBitWidth() > 64 && !off.isSignedIntN(64))) return false;
    const int64_t soff = off.getSExtValue();
    if (soff < 0) return false;
    const uint64_t uoff = static_cast<uint64_t>(soff);
    if (store_size > summary.alloc_bytes || uoff > summary.alloc_bytes - store_size) return false;
    for (const ir::AllocaByteUse& ld : summary.loads) {
      if (!ld.has_const_offset) return false;
      if (ranges_overlap(ld.offset, ld.size, uoff, store_size)) return false;
    }
    for (const ir::AllocaByteUse& cr : summary.clobber_ranges) {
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
    if (!DT.isReachableFromEntry(Pre) || !DT.isReachableFromEntry(Back) || !llvm_compat::get_terminator_or_null(Back)) continue;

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

}  // namespace karyo::passes::bcp_detail
