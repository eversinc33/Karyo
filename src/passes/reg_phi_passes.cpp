#include <karyo/llvm_passes.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PatternMatch.h>

#include <deque>
#include <optional>
#include <queue>
#include <set>
#include <unordered_set>
#include <vector>

namespace karyo::passes {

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
        if (!bo || bo->getOpcode() != llvm::Instruction::Or || !bo->getType()->isIntegerTy(64)) {
          continue;
        }
        llvm::Value* lo_base = nullptr;
        uint64_t lo_mask = 0;
        llvm::Value* hi_val = nullptr;
        if (match_masked(bo->getOperand(0), lo_base, lo_mask) && lo_mask == kLow32Mask) {
          hi_val = bo->getOperand(1);
        } else if (match_masked(bo->getOperand(1), lo_base, lo_mask) && lo_mask == kLow32Mask) {
          hi_val = bo->getOperand(0);
        } else {
          continue;
        }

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
                if (c_lo && c_hi && c_hi->getZExtValue() == (c_lo->getZExtValue() & kHigh32Mask)) {
                  continue;
                }
                llvm::Value* h_base = nullptr;
                uint64_t h_mask = 0;
                if (match_masked(v_hi, h_base, h_mask) && h_mask == kHigh32Mask && h_base == v_lo) {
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
                if (match_masked(s_hi->getTrueValue(), ht_base, ht_mask) && ht_mask == kHigh32Mask &&
                    ht_base == s_lo->getTrueValue() && c_lof && c_hif && (c_lof->getZExtValue() & kHigh32Mask) == 0 &&
                    (c_hif->getZExtValue() & kLow32Mask) == 0) {
                  uint64_t full_c = c_hif->getZExtValue() | c_lof->getZExtValue();
                  llvm::IRBuilder<> ib(s_lo);
                  llvm::Value* merged =
                      ib.CreateSelect(s_lo->getCondition(), s_lo->getTrueValue(), ib.getInt64(full_c));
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
      if (simplify_paired_lo_hi(F, *dt) || collapse_closed_split_phis(F, *dt)) {
        ++total;
        progress = true;
      }
    }
  }
  return total;
}

}  // namespace karyo::passes
