#include "cone_eval.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_compat.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PatternMatch.h>

#include <algorithm>
#include <deque>
#include <functional>
#include <optional>
#include <queue>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::passes {

namespace {

using namespace llvm::PatternMatch;

// Canonicalizes groups of 2-predecessor natural loop-header PHIs whose backedge values are
// `select i1 %c, V_t, V_f`, `zext i1 %c`, or `binop(select i1 %c, C1, C2), K` sharing a single
// guaranteed-non-undef/non-poison condition `%c` (up to `not`) into one shared `i1` PHI plus
// header `select`s.
uint32_t canonicalize_correlated_select_phis(llvm::Function& F, const llvm::DominatorTree& DT) {
  uint32_t canonicalized = 0;

  for (auto& H : F) {
    if (!DT.isReachableFromEntry(&H) || H.isEHPad() || H.getFirstInsertionPt() == H.end()) continue;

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

    llvm::Instruction* hdr_insert = &*H.getFirstInsertionPt();
    auto dominates_header_noundef = [&](llvm::Value* v) -> bool {
      if (!v || llvm::isa<llvm::UndefValue>(v)) return false;
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        if (!DT.properlyDominates(inst->getParent(), &H)) return false;
      }
      return llvm::isGuaranteedNotToBeUndef(v, /*AC=*/nullptr, hdr_insert, &DT);
    };

    // Index any existing canonical `i1` PHIs in `H`: maps `(base_cond, pre_bool)` -> `(phi, inverted)`.
    using GroupKey = std::pair<llvm::Value*, unsigned>;
    llvm::DenseMap<GroupKey, std::pair<llvm::PHINode*, bool>> existing_bphis;
    for (llvm::PHINode& phi : H.phis()) {
      if (!phi.getType()->isIntegerTy(1) || phi.getNumIncomingValues() != 2) continue;
      if (phi.getBasicBlockIndex(Pre) < 0 || phi.getBasicBlockIndex(Back) < 0) continue;
      auto* pre_ci = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValueForBlock(Pre));
      llvm::Value* back_v = phi.getIncomingValueForBlock(Back);
      if (!pre_ci || !back_v || llvm::isa<llvm::Constant>(back_v)) continue;
      bool flipped = false;
      llvm::Value* base_c = ir::strip_bool_nots(back_v, flipped);
      if (!base_c || llvm::isa<llvm::Constant>(base_c) || !base_c->getType()->isIntegerTy(1)) continue;
      const unsigned eff_pre_bool = (pre_ci->isOne() ^ flipped) ? 1u : 0u;
      existing_bphis.try_emplace(GroupKey{base_c, eff_pre_bool}, std::make_pair(&phi, flipped));
    }

    struct MatchedPhi {
      llvm::PHINode* phi = nullptr;
      llvm::Value* pre_val = nullptr;
      llvm::Value* other_val = nullptr;
    };
    llvm::DenseMap<GroupKey, llvm::SmallVector<MatchedPhi, 4>> groups;
    llvm::SmallVector<GroupKey, 4> group_order;

    auto extract_back_select = [&](llvm::Value* back_v, llvm::Value*& out_cond, llvm::Value*& out_vt,
                                   llvm::Value*& out_vf) -> bool {
      if (!back_v) return false;
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(back_v)) {
        if (!sel->getCondition()->getType()->isIntegerTy(1)) return false;
        out_cond = sel->getCondition();
        out_vt = sel->getTrueValue();
        out_vf = sel->getFalseValue();
        return true;
      }
      if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(back_v);
          ze && ze->getSrcTy()->isIntegerTy(1) && !ze->hasNonNeg() && ze->getType()->isIntegerTy()) {
        out_cond = ze->getOperand(0);
        out_vt = llvm::ConstantInt::get(ze->getType(), 1);
        out_vf = llvm::ConstantInt::get(ze->getType(), 0);
        return true;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(back_v);
          bo && bo->getType()->isIntegerTy() && bo->getType()->getIntegerBitWidth() <= ir::kMaxFiniteEvalBits) {
        const unsigned opc = bo->getOpcode();
        const bool is_add_like =
            (opc == llvm::Instruction::Add) ||
            (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
        const bool is_sub = (opc == llvm::Instruction::Sub);
        if (!is_add_like && !is_sub) return false;
        llvm::SelectInst* sel = nullptr;
        llvm::ConstantInt* kci = nullptr;
        bool sel_on_lhs = true;
        if (auto* s0 = llvm::dyn_cast<llvm::SelectInst>(bo->getOperand(0))) {
          if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            sel = s0;
            kci = c1;
            sel_on_lhs = true;
          }
        } else if (auto* s1 = llvm::dyn_cast<llvm::SelectInst>(bo->getOperand(1))) {
          if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            sel = s1;
            kci = c0;
            sel_on_lhs = false;
          }
        }
        if (!sel || !kci || !sel->getCondition()->getType()->isIntegerTy(1)) return false;
        auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
        auto* c2 = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
        if (!c1 || !c2) return false;
        auto r1 = sel_on_lhs ? ir::eval_binary_inst(*bo, c1->getValue(), kci->getValue())
                             : ir::eval_binary_inst(*bo, kci->getValue(), c1->getValue());
        auto r2 = sel_on_lhs ? ir::eval_binary_inst(*bo, c2->getValue(), kci->getValue())
                             : ir::eval_binary_inst(*bo, kci->getValue(), c2->getValue());
        if (!r1 || !r2) return false;
        out_cond = sel->getCondition();
        out_vt = llvm::ConstantInt::get(bo->getType(), *r1);
        out_vf = llvm::ConstantInt::get(bo->getType(), *r2);
        return true;
      }
      return false;
    };

    for (llvm::PHINode& phi : H.phis()) {
      llvm::Type* ty = phi.getType();
      if (ty->isIntegerTy(1)) continue;
      if (!ty->isIntegerTy() && !ty->isPointerTy()) continue;
      if (phi.getNumIncomingValues() != 2) continue;
      if (phi.getBasicBlockIndex(Pre) < 0 || phi.getBasicBlockIndex(Back) < 0) continue;

      llvm::Value* pre_v = phi.getIncomingValueForBlock(Pre);
      llvm::Value* back_v = phi.getIncomingValueForBlock(Back);
      if (!dominates_header_noundef(pre_v)) continue;

      llvm::Value *raw_cond = nullptr, *vt = nullptr, *vf = nullptr;
      if (!extract_back_select(back_v, raw_cond, vt, vf)) continue;

      bool flipped = false;
      llvm::Value* base_c = ir::strip_bool_nots(raw_cond, flipped);
      if (!base_c || llvm::isa<llvm::Constant>(base_c) || !base_c->getType()->isIntegerTy(1)) continue;
      if (auto* ci = llvm::dyn_cast<llvm::Instruction>(base_c); ci && !DT.dominates(ci, Back->getTerminator())) {
        continue;
      }
      if (!is_provably_not_undef_or_poison(base_c, Back->getTerminator(), DT)) continue;

      llvm::Value* val_when_true = flipped ? vf : vt;
      llvm::Value* val_when_false = flipped ? vt : vf;
      if (val_when_true == val_when_false) continue;

      bool pre_bool = false;
      llvm::Value* other_val = nullptr;
      if (val_when_false == pre_v) {
        pre_bool = false;
        other_val = val_when_true;
      } else if (val_when_true == pre_v) {
        pre_bool = true;
        other_val = val_when_false;
      } else {
        continue;
      }
      if (!dominates_header_noundef(other_val)) continue;

      GroupKey key{base_c, pre_bool ? 1u : 0u};
      auto [it, inserted] = groups.try_emplace(key);
      if (inserted) group_order.push_back(key);
      it->second.push_back(MatchedPhi{&phi, pre_v, other_val});
    }

    for (const GroupKey& key : group_order) {
      auto& items = groups[key];
      auto existing_it = existing_bphis.find(key);
      const bool has_existing = (existing_it != existing_bphis.end());
      if (!has_existing && items.size() < 2) continue;

      llvm::PHINode* bphi = nullptr;
      bool bphi_inverted = false;
      const bool key_pre_bool = (key.second != 0u);
      if (has_existing) {
        bphi = existing_it->second.first;
        bphi_inverted = existing_it->second.second;
      } else {
        llvm::IRBuilder<> PB(&*H.begin());
        bphi = PB.CreatePHI(llvm::Type::getInt1Ty(F.getContext()), 2, "corr.cond");
        bphi->addIncoming(llvm::ConstantInt::getBool(F.getContext(), key_pre_bool), Pre);
        bphi->addIncoming(key.first, Back);
      }

      llvm::IRBuilder<> SB(&*H.getFirstInsertionPt());
      const bool pre_is_true_arm = key_pre_bool ^ bphi_inverted;
      for (const MatchedPhi& m : items) {
        llvm::Value* sel = pre_is_true_arm ? SB.CreateSelect(bphi, m.pre_val, m.other_val, m.phi->getName() + ".sel")
                                           : SB.CreateSelect(bphi, m.other_val, m.pre_val, m.phi->getName() + ".sel");
        m.phi->replaceAllUsesWith(sel);
        m.phi->eraseFromParent();
        ++canonicalized;
      }
    }
  }
  return canonicalized;
}

}  // namespace

uint32_t cleanup_partial_regs(llvm::Module& mod) {
  using namespace llvm::PatternMatch;
  uint32_t simplified = 0;

  std::deque<llvm::Instruction*> worklist;
  std::unordered_set<llvm::Instruction*> in_wl;
  auto push_inst = [&](llvm::Instruction* inst) {
    if (inst && in_wl.insert(inst).second) {
      worklist.push_back(inst);
    }
  };

  for (auto& F : mod) {
    if (F.isDeclaration()) continue;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (llvm::isa<llvm::TruncInst>(&I) ||
            (llvm::isa<llvm::BinaryOperator>(&I) && I.getOpcode() == llvm::Instruction::Or)) {
          push_inst(&I);
        }
      }
    }
  }

  while (!worklist.empty()) {
    llvm::Instruction* I = worklist.front();
    worklist.pop_front();
    in_wl.erase(I);

    llvm::IRBuilder<> B(I);
    llvm::Value* rep = nullptr;

    // Pattern 1: trunc_iM(or(and(X, C_mask), Z)) where low M bits of C_mask are 0 -> trunc_iM(Z)
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(I); tr && tr->getDestTy()->isIntegerTy()) {
      unsigned dst_bits = tr->getDestTy()->getIntegerBitWidth();
      llvm::Value *x = nullptr, *z = nullptr;
      const llvm::APInt* c_mask = nullptr;
      llvm::Value* src = tr->getOperand(0);
      if ((match(src, m_Or(m_And(m_Value(x), m_APInt(c_mask)), m_Value(z))) ||
           match(src, m_Or(m_Value(z), m_And(m_Value(x), m_APInt(c_mask))))) &&
          c_mask->trunc(dst_bits).isZero()) {
        rep = B.CreateTruncOrBitCast(z, tr->getDestTy());
      }
    }

    // Pattern 2: dead narrower partial write overwritten by wider partial write:
    // or(and(or(and(X, C1), V1), C2), V2) where C2 clears all bits that ~C1 allowed V1 to set,
    // i.e., (~C1 & C2) == 0 and V1 only touches ~C1 (verified via zext/and).
    if (!rep) {
      llvm::Value *inner_or = nullptr, *v2 = nullptr;
      const llvm::APInt* c2 = nullptr;
      if (match(I, m_c_Or(m_And(m_Value(inner_or), m_APInt(c2)), m_Value(v2)))) {
        llvm::Value *x = nullptr, *v1 = nullptr, *v1_inner = nullptr;
        const llvm::APInt* c1 = nullptr;
        if (match(inner_or, m_c_Or(m_And(m_Value(x), m_APInt(c1)), m_Value(v1)))) {
          llvm::APInt written1 = ~(*c1);
          bool v1_bounded = false;
          if (match(v1, m_ZExt(m_Value(v1_inner))) && v1_inner->getType()->isIntegerTy()) {
            unsigned w = v1_inner->getType()->getIntegerBitWidth();
            if (w < c1->getBitWidth() && llvm::APInt::getLowBitsSet(c1->getBitWidth(), w).isSubsetOf(written1)) {
              v1_bounded = true;
            }
          }
          if (v1_bounded && (written1 & (*c2)).isZero()) {
            llvm::Value* new_and = B.CreateAnd(x, llvm::ConstantInt::get(I->getType(), *c2));
            rep = B.CreateOr(new_and, v2);
          }
        }
      }
    }

    // Pattern 3: canonicalize guarded variable-count rotate/funnel-shift OR idioms
    // (from SLEIGH ROL/ROR/SHLD/SHRD lowering) into poison-free llvm.fshl / llvm.fshr.
    if (!rep) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(I); bo && bo->getOpcode() == llvm::Instruction::Or) {
        rep = try_fold_funnel_shift_or(B, bo->getOperand(0), bo->getOperand(1), I);
      }
    }

    if (rep) {
      for (llvm::User* u : I->users()) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui != I) {
          push_inst(ui);
        }
      }
      if (auto* ri = llvm::dyn_cast<llvm::Instruction>(rep)) {
        push_inst(ri);
      }
      I->replaceAllUsesWith(rep);
      I->eraseFromParent();
      ++simplified;
    }
  }
  return simplified;
}

uint32_t cleanup_split_phis(llvm::Module& mod, llvm::FunctionAnalysisManager* fam) {
  constexpr uint64_t kLow32Mask = 0xFFFFFFFFULL;
  constexpr uint64_t kHigh32Mask = 0xFFFFFFFF00000000ULL;  // KARYO-ALLOW: high 32-bit lane bitmask
  constexpr size_t kMaxClosedPhiSet = 64;
  constexpr unsigned kMaxCleanupIters = 256;

  auto match_masked = [](llvm::Value* v, llvm::Value*& base, uint64_t& mask) -> bool {
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      if (bo->getOpcode() == llvm::Instruction::And) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          if (ci->getBitWidth() <= 64) {
            base = bo->getOperand(0);
            mask = ci->getZExtValue();
            return true;
          }
        }
      }
    }
    return false;
  };

  auto match_bit_recombine = [&](llvm::Value* v, llvm::Value*& a, llvm::Value*& b) -> bool {
    auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (!bo || bo->getOpcode() != llvm::Instruction::Or) return false;
    auto* ty = bo->getType();
    if (!ty->isIntegerTy()) return false;
    unsigned bw = ty->getIntegerBitWidth();
    if (bw != 32 && bw != 64) return false;
    uint64_t full_mask = (bw == 64) ? ~0ULL : kLow32Mask;

    llvm::Value *b0 = nullptr, *b1 = nullptr;
    uint64_t m0 = 0, m1 = 0;
    if (match_masked(bo->getOperand(0), b0, m0) && match_masked(bo->getOperand(1), b1, m1) &&
        ((m0 | m1) == full_mask) && ((m0 & m1) == 0)) {
      a = b0;
      b = b1;
      return true;
    }
    if (bw == 64) {
      for (int side = 0; side < 2; ++side) {
        llvm::Value* op_a = bo->getOperand(side);
        llvm::Value* op_b = bo->getOperand(1 - side);
        if (match_masked(op_a, b0, m0) && m0 == kHigh32Mask) {
          if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(op_b)) {
            if (ze->getOperand(0)->getType()->isIntegerTy(32)) {
              a = b0;
              b = ze->getOperand(0);
              return true;
            }
          }
        }
      }
    }
    return false;
  };

  auto simplify_paired_lo_hi = [&](llvm::Function& F, llvm::DominatorTree& DT) -> bool {
    for (auto& bb : F) {
      if (!DT.isReachableFromEntry(&bb)) continue;
      for (auto& I : bb) {
        auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
        if (!bo || bo->getOpcode() != llvm::Instruction::Or || !bo->getType()->isIntegerTy()) {
          continue;
        }
        const unsigned bw = bo->getType()->getIntegerBitWidth();
        if (bw < 2 || bw > 64) continue;
        const uint64_t full_mask = (bw == 64) ? ~uint64_t{0} : ((uint64_t{1} << bw) - 1ULL);

        for (int side = 0; side < 2; ++side) {
          llvm::Value* lo_base = nullptr;
          uint64_t lo_mask = 0;
          if (!match_masked(bo->getOperand(side), lo_base, lo_mask)) continue;
          lo_mask &= full_mask;
          if (lo_mask == 0 || lo_mask == full_mask) continue;
          const uint64_t hi_mask = full_mask ^ lo_mask;
          llvm::Value* hi_val = bo->getOperand(1 - side);

          if (auto* p_lo = llvm::dyn_cast<llvm::PHINode>(lo_base)) {
            if (auto* p_hi = llvm::dyn_cast<llvm::PHINode>(hi_val)) {
              if (p_lo->getParent() == p_hi->getParent() &&
                  p_lo->getNumIncomingValues() == p_hi->getNumIncomingValues()) {
                bool all_match = true;
                for (unsigned i = 0; i < p_lo->getNumIncomingValues(); ++i) {
                  llvm::BasicBlock* inc_bb = p_lo->getIncomingBlock(i);
                  llvm::Value* v_lo = p_lo->getIncomingValue(i);
                  llvm::Value* v_hi = p_hi->getIncomingValueForBlock(inc_bb);
                  if (!v_hi) {
                    all_match = false;
                    break;
                  }
                  auto* c_lo = llvm::dyn_cast<llvm::ConstantInt>(v_lo);
                  auto* c_hi = llvm::dyn_cast<llvm::ConstantInt>(v_hi);
                  if (c_lo && c_hi &&
                      (c_hi->getZExtValue() & full_mask) == ((c_lo->getZExtValue() & full_mask) & hi_mask)) {
                    continue;
                  }
                  llvm::Value* h_base = nullptr;
                  uint64_t h_mask = 0;
                  if (match_masked(v_hi, h_base, h_mask) && (h_mask & full_mask) == hi_mask && h_base == v_lo) {
                    continue;
                  }
                  all_match = false;
                  break;
                }
                if (all_match) {
                  bo->replaceAllUsesWith(p_lo);
                  bo->eraseFromParent();
                  return true;
                }
              }
            }
          }

          if (auto* s_hi = llvm::dyn_cast<llvm::SelectInst>(hi_val)) {
            if (auto* p_lo = llvm::dyn_cast<llvm::PHINode>(lo_base)) {
              if (p_lo->getNumIncomingValues() == 2 && DT.isReachableFromEntry(p_lo->getParent())) {
                llvm::SelectInst* s_lo = nullptr;
                llvm::BasicBlock* init_bb = nullptr;
                llvm::BasicBlock* back_bb = nullptr;
                for (unsigned i = 0; i < 2; ++i) {
                  llvm::Value* inc = p_lo->getIncomingValue(i);
                  llvm::BasicBlock* inc_bb = p_lo->getIncomingBlock(i);
                  if (inc == bo) {
                    back_bb = inc_bb;
                  } else if (auto* sl = llvm::dyn_cast<llvm::SelectInst>(inc)) {
                    s_lo = sl;
                    init_bb = inc_bb;
                  }
                }
                llvm::BasicBlock* header = p_lo->getParent();
                bool valid_loop_merge = false;
                if (back_bb != nullptr && init_bb != nullptr && s_lo != nullptr &&
                    s_lo->getCondition() == s_hi->getCondition() && DT.dominates(header, back_bb) &&
                    !DT.dominates(header, init_bb) && s_lo->getParent() != header && DT.dominates(s_lo, p_lo) &&
                    DT.dominates(s_lo, bo)) {
                  // Compute the natural loop for backedge back_bb -> header:
                  // {header} U {B : B can reach back_bb without passing through header}.
                  std::unordered_set<llvm::BasicBlock*> loop_blocks;
                  loop_blocks.insert(header);
                  if (back_bb != header) {
                    std::queue<llvm::BasicBlock*> work;
                    loop_blocks.insert(back_bb);
                    work.push(back_bb);
                    while (!work.empty()) {
                      llvm::BasicBlock* cur = work.front();
                      work.pop();
                      for (llvm::BasicBlock* pred : llvm::predecessors(cur)) {
                        if (loop_blocks.insert(pred).second) {
                          work.push(pred);
                        }
                      }
                    }
                  }
                  auto is_loop_invariant = [&](llvm::Value* v) -> bool {
                    auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
                    if (!inst) return true;
                    return !loop_blocks.contains(inst->getParent()) && DT.dominates(inst, header);
                  };
                  valid_loop_merge = loop_blocks.contains(back_bb) && !loop_blocks.contains(init_bb) &&
                                     is_loop_invariant(s_lo) && is_loop_invariant(s_lo->getCondition()) &&
                                     is_loop_invariant(s_lo->getTrueValue());
                }
                if (valid_loop_merge) {
                  llvm::Value* ht_base = nullptr;
                  uint64_t ht_mask = 0;
                  auto* c_lof = llvm::dyn_cast<llvm::ConstantInt>(s_lo->getFalseValue());
                  auto* c_hif = llvm::dyn_cast<llvm::ConstantInt>(s_hi->getFalseValue());
                  if (match_masked(s_hi->getTrueValue(), ht_base, ht_mask) && (ht_mask & full_mask) == hi_mask &&
                      ht_base == s_lo->getTrueValue() && c_lof && c_hif &&
                      ((c_lof->getZExtValue() & full_mask) & hi_mask) == 0 &&
                      ((c_hif->getZExtValue() & full_mask) & lo_mask) == 0) {
                    uint64_t full_c = ((c_hif->getZExtValue() | c_lof->getZExtValue()) & full_mask);
                    llvm::IRBuilder<> ib(s_lo);
                    llvm::Value* merged = ib.CreateSelect(s_lo->getCondition(), s_lo->getTrueValue(),
                                                          llvm::ConstantInt::get(bo->getType(), full_c));
                    bo->replaceAllUsesWith(merged);
                    bo->eraseFromParent();
                    if (p_lo->hasOneUse()) {
                      p_lo->replaceAllUsesWith(merged);
                      p_lo->eraseFromParent();
                    }
                    return true;
                  }
                }
              }
            }
          }
        }
      }
    }
    return false;
  };

  auto collapse_closed_split_phis = [&](llvm::Function& F, llvm::DominatorTree& DT) -> bool {
    auto dominates = [&](llvm::Value* V, llvm::Instruction* I) -> bool {
      if (llvm::isa<llvm::Constant>(V) || llvm::isa<llvm::Argument>(V)) return true;
      if (auto* vi = llvm::dyn_cast<llvm::Instruction>(V)) return DT.dominates(vi, I);
      return false;
    };

    for (auto& bb : F) {
      if (!DT.isReachableFromEntry(&bb)) continue;
      for (auto& I : bb) {
        auto* phi = llvm::dyn_cast<llvm::PHINode>(&I);
        if (!phi || phi->getNumIncomingValues() == 0) continue;
        llvm::Type* phi_ty = phi->getType();
        const bool is_int = phi_ty->isIntegerTy();
        const bool is_ptr = phi_ty->isPointerTy();
        if (!is_int && !is_ptr) continue;
        const bool allow_bit_recombine =
            is_int && (phi_ty->getIntegerBitWidth() == 32 || phi_ty->getIntegerBitWidth() == 64);

        llvm::SmallVector<llvm::Value*, 4> cands;
        auto add_cand = [&](llvm::Value* v) {
          if (!v || v == phi || v->getType() != phi_ty || llvm::isa<llvm::UndefValue>(v)) return;
          if (std::find(cands.begin(), cands.end(), v) == cands.end()) cands.push_back(v);
        };
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          llvm::Value* inc = phi->getIncomingValue(i);
          if (!llvm::isa<llvm::PHINode>(inc)) add_cand(inc);
          if (allow_bit_recombine) {
            llvm::Value *a = nullptr, *b = nullptr;
            if (match_bit_recombine(inc, a, b)) {
              if (!llvm::isa<llvm::PHINode>(a)) add_cand(a);
              if (!llvm::isa<llvm::PHINode>(b)) add_cand(b);
            }
          }
        }

        for (llvm::Value* V : cands) {
          if (!dominates(V, phi)) continue;
          std::set<llvm::Value*> S;
          std::deque<llvm::Value*> q;
          S.insert(phi);
          q.push_back(phi);
          bool ok = true;

          auto is_root = [&](llvm::Value* u) -> bool {
            if (u == V) return true;
            if (allow_bit_recombine) {
              if (auto* ti = llvm::dyn_cast<llvm::TruncInst>(u)) {
                if (ti->getOperand(0) == V) return true;
              }
              if (auto* ti = llvm::dyn_cast<llvm::TruncInst>(V)) {
                if (ti->getOperand(0) == u) return true;
              }
            }
            return false;
          };

          while (!q.empty() && ok) {
            llvm::Value* cur = q.front();
            q.pop_front();
            if (is_root(cur)) continue;
            auto* inst = llvm::dyn_cast<llvm::Instruction>(cur);
            if (!inst || !dominates(V, inst)) {
              ok = false;
              break;
            }
            if (auto* p = llvm::dyn_cast<llvm::PHINode>(inst)) {
              for (unsigned i = 0; i < p->getNumIncomingValues(); ++i) {
                llvm::Value* inc = p->getIncomingValue(i);
                if (!is_root(inc) && S.insert(inc).second) q.push_back(inc);
              }
            } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
              for (llvm::Value* arm : {sel->getTrueValue(), sel->getFalseValue()}) {
                if (!is_root(arm) && S.insert(arm).second) q.push_back(arm);
              }
            } else if (allow_bit_recombine) {
              llvm::Value *a = nullptr, *b = nullptr;
              if (match_bit_recombine(inst, a, b)) {
                if (!is_root(a) && S.insert(a).second) q.push_back(a);
                if (!is_root(b) && S.insert(b).second) q.push_back(b);
              } else {
                ok = false;
                break;
              }
            } else {
              ok = false;
              break;
            }
            if (S.size() > kMaxClosedPhiSet) {
              ok = false;
              break;
            }
          }

          if (ok) {
            phi->replaceAllUsesWith(V);
            phi->eraseFromParent();
            return true;
          }
        }
      }
    }
    return false;
  };

  uint32_t total = 0;
  for (auto& F : mod) {
    if (F.isDeclaration()) continue;
    std::optional<llvm::DominatorTree> local_dt;
    llvm::DominatorTree* dt = nullptr;
    if (fam) {
      dt = &fam->getResult<llvm::DominatorTreeAnalysis>(F);
    } else {
      local_dt.emplace(F);
      dt = &*local_dt;
    }
    bool progress = true;
    unsigned iter = 0;
    while (progress && ++iter < kMaxCleanupIters) {
      progress = false;
      if (uint32_t canon = canonicalize_correlated_select_phis(F, *dt); canon > 0) {
        total += canon;
        progress = true;
      }
      if (simplify_paired_lo_hi(F, *dt) || collapse_closed_split_phis(F, *dt)) {
        ++total;
        progress = true;
      }
    }
  }
  return total;
}

}  // namespace karyo::passes
