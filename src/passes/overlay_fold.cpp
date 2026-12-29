#include "overlay_fold_internal.hpp"
#include <karyo/alloca_analysis.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APFloat.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <vector>

namespace karyo::passes {

namespace {

llvm::Constant* read_overlay_const_value(const OverlayMap& overlay, const ir::TargetWriteSummary& target_writes,
                                         const llvm::LoadInst* li, VA va, Arch arch, llvm::LLVMContext& ctx,
                                         bool trust_const) {
  llvm::Type* lty = li->getType();
  if (auto* int_ty = llvm::dyn_cast<llvm::IntegerType>(lty)) {
    const unsigned bits = int_ty->getBitWidth();
    if (bits == 8 || bits == 16 || bits == 32 || bits == 64) {
      if (target_writes.may_alias_const_overlay(li, va, bits / 8, trust_const)) return nullptr;
      auto val = overlay.read_const_uint(va, bits / 8);
      if (!val) return nullptr;
      return llvm::ConstantInt::get(int_ty, *val, false);
    }
    if (bits == 128) {
      if (target_writes.may_alias_const_overlay(li, va, 16, trust_const)) return nullptr;
      const VA hi_va = (arch == Arch::X86) ? ((va + 8) & 0xFFFFFFFFULL) : (va + 8);
      auto lo = overlay.read_const_uint(va, 8);
      auto hi = overlay.read_const_uint(hi_va, 8);
      if (!lo || !hi) return nullptr;
      uint64_t words[2] = {*lo, *hi};
      return llvm::ConstantInt::get(ctx, llvm::APInt(128, words));
    }
    return nullptr;
  }
  if (lty->isFloatTy()) {
    if (target_writes.may_alias_const_overlay(li, va, 4, trust_const)) return nullptr;
    auto val = overlay.read_const_uint(va, 4);
    if (!val) return nullptr;
    llvm::APFloat apf(llvm::APFloat::IEEEsingle(), llvm::APInt(32, static_cast<uint32_t>(*val)));
    return llvm::ConstantFP::get(ctx, apf);
  }
  if (lty->isDoubleTy()) {
    if (target_writes.may_alias_const_overlay(li, va, 8, trust_const)) return nullptr;
    auto val = overlay.read_const_uint(va, 8);
    if (!val) return nullptr;
    llvm::APFloat apf(llvm::APFloat::IEEEdouble(), llvm::APInt(64, *val));
    return llvm::ConstantFP::get(ctx, apf);
  }
  return nullptr;
}

std::optional<VA> extract_select_arm_va(const llvm::Value* arm, const llvm::DataLayout& dl, Arch arch) {
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(arm)) {
    if (ci->getValue().getActiveBits() > 64) return std::nullopt;
    return ir::mask_va(ci->getZExtValue(), arch);
  }
  if (arm->getType()->isPointerTy() && arm->getType()->getPointerAddressSpace() == kTargetAS) {
    return ir::extract_const_target_va(arm, dl, arch);
  }
  return std::nullopt;
}

// Resolves `arm` to an exact in-bounds constant byte offset inside a static entry `addrspace(0)`
// `AllocaInst` with no lifetime intrinsics, cross-checked against `ir::analyze_alloca_provenance`.
bool resolve_const_static_alloca_arm(llvm::Value* arm, const llvm::DataLayout& dl, uint64_t load_bytes,
                                     llvm::AllocaInst*& out_ai, uint64_t& out_off) {
  out_ai = nullptr;
  out_off = 0;
  if (!arm || load_bytes == 0) return false;
  const unsigned local_ptr_bits = dl.getPointerSizeInBits(ir::kLocalAS);
  if (local_ptr_bits != 32 && local_ptr_bits != 64) return false;

  struct WalkRes {
    llvm::AllocaInst* ai = nullptr;
    llvm::APInt off;
  };

  std::function<std::optional<WalkRes>(llvm::Value*, unsigned)> walk = [&](llvm::Value* cur,
                                                                           unsigned depth) -> std::optional<WalkRes> {
    if (!cur || depth > 12) return std::nullopt;
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(cur)) {
      if (ai->isStaticAlloca() && ai->getAddressSpace() == ir::kLocalAS) {
        return WalkRes{ai, llvm::APInt::getZero(local_ptr_bits)};
      }
      return std::nullopt;
    }
    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      if (dl.getPointerSizeInBits(gep->getPointerAddressSpace()) != local_ptr_bits) return std::nullopt;
      llvm::APInt gap = ir::gep_offset_apint(dl, gep);
      if (!gep->accumulateConstantOffset(dl, gap)) return std::nullopt;
      auto sub = walk(gep->getPointerOperand(), depth + 1);
      if (!sub) return std::nullopt;
      sub->off += gap.sextOrTrunc(local_ptr_bits);
      return sub;
    }
    if (auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      return walk(bc->getOperand(0), depth + 1);
    }
    if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
      if (dl.getPointerSizeInBits(asc->getSrcAddressSpace()) != local_ptr_bits ||
          dl.getPointerSizeInBits(asc->getDestAddressSpace()) != local_ptr_bits) {
        return std::nullopt;
      }
      return walk(asc->getOperand(0), depth + 1);
    }
    if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
      if (!ir::is_full_width_ptrtoint(pti, dl) || !pti->getType()->isIntegerTy(local_ptr_bits)) return std::nullopt;
      return walk(pti->getPointerOperand(), depth + 1);
    }
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
      if (!itp->getOperand(0)->getType()->isIntegerTy(local_ptr_bits) ||
          dl.getPointerSizeInBits(itp->getAddressSpace()) != local_ptr_bits) {
        return std::nullopt;
      }
      return walk(itp->getOperand(0), depth + 1);
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur); bo && bo->getType()->isIntegerTy(local_ptr_bits)) {
      const unsigned opc = bo->getOpcode();
      const bool is_add_like =
          (opc == llvm::Instruction::Add) ||
          (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
      if (is_add_like) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          if (auto sub = walk(bo->getOperand(0), depth + 1)) {
            sub->off += ci->getValue();
            return sub;
          }
        } else if (auto* ci0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
          if (auto sub = walk(bo->getOperand(1), depth + 1)) {
            sub->off += ci0->getValue();
            return sub;
          }
        }
      } else if (opc == llvm::Instruction::Sub) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          if (auto sub = walk(bo->getOperand(0), depth + 1)) {
            sub->off -= ci->getValue();
            return sub;
          }
        }
      }
    }
    return std::nullopt;
  };

  auto res = walk(arm, 0);
  if (!res || !res->ai) return false;
  llvm::AllocaInst* ai = res->ai;
  std::optional<llvm::TypeSize> asz = ai->getAllocationSize(dl);
  if (!asz || asz->isScalable()) return false;
  const uint64_t alloc_sz = asz->getFixedValue();
  const uint64_t max_signed = (local_ptr_bits == 32) ? static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
                                                     : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (alloc_sz == 0 || alloc_sz > max_signed || load_bytes > alloc_sz) return false;

  const int64_t soff = res->off.getSExtValue();
  if (soff < 0 || static_cast<uint64_t>(soff) > alloc_sz - load_bytes) return false;
  if (ir::alloca_has_lifetime_intrinsics(ai)) return false;
  if (!ir::analyze_alloca_provenance(arm, ai, nullptr, dl).derived) return false;

  out_ai = ai;
  out_off = static_cast<uint64_t>(soff);
  return true;
}

// Extracts 1 or 2 concrete target VAs from a loop-invariant base integer expression
// (`ConstantInt`, `SelectInst` of 2 `ConstantInt`s, optionally wrapped in constant `add`/`or disjoint`).
bool extract_invariant_base_vas(llvm::Value* base_v, const llvm::BasicBlock* loop_bb, Arch arch,
                                llvm::SmallVectorImpl<VA>& out_vas, unsigned depth = 0) {
  const unsigned ptr_bits = (arch == Arch::X86) ? 32u : 64u;
  if (!base_v || !base_v->getType()->isIntegerTy(ptr_bits) || depth > 4) return false;
  if (auto* inst = llvm::dyn_cast<llvm::Instruction>(base_v); inst && inst->getParent() == loop_bb) {
    return false;
  }
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(base_v)) {
    if (ci->getValue().getActiveBits() > 64) return false;
    out_vas.push_back(ir::mask_va(ci->getZExtValue(), arch));
    return true;
  }
  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(base_v)) {
    auto* tci = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
    auto* fci = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
    if (!tci || !fci || tci->getValue().getActiveBits() > 64 || fci->getValue().getActiveBits() > 64) return false;
    out_vas.push_back(ir::mask_va(tci->getZExtValue(), arch));
    out_vas.push_back(ir::mask_va(fci->getZExtValue(), arch));
    return true;
  }
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(base_v)) {
    const unsigned opc = bo->getOpcode();
    const bool is_add = (opc == llvm::Instruction::Add);
    const bool is_disjoint_or =
        (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
    if (is_add || is_disjoint_or) {
      llvm::Value* inner = nullptr;
      llvm::ConstantInt* c = nullptr;
      if ((c = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)))) {
        inner = bo->getOperand(0);
      } else if ((c = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)))) {
        inner = bo->getOperand(1);
      }
      if (inner && c && c->getValue().getActiveBits() <= 64) {
        const uint64_t delta = c->getZExtValue();
        llvm::SmallVector<VA, 2> sub;
        if (!extract_invariant_base_vas(inner, loop_bb, arch, sub, depth + 1)) return false;
        for (VA v : sub) {
          if (is_disjoint_or && (v & delta) != 0) return false;
          out_vas.push_back(ir::mask_va(is_disjoint_or ? (v | delta) : (v + delta), arch));
        }
        return true;
      }
    }
  }
  return false;
}

// Soundly folds single-block constant-overlay NUL-scan (`strlen`) self-loops whose base is either
// a constant target VA or a loop-invariant 2-const `select` (optionally offset by a constant) where
// every arm has the exact same constant NUL offset `nul_off >= max_init` with no aliasing writes.
uint32_t fold_const_overlay_nul_scan_loops(llvm::Function& F, Arch arch, const OverlayMap& overlay,
                                           const ir::TargetWriteSummary& target_writes, bool trust_const,
                                           bool& out_cfg_changed) {
  constexpr uint64_t kMaxScanBytes = 256;
  const uint64_t va_mask = (arch == Arch::X86) ? 0xFFFFFFFFULL : ~uint64_t{0};
  const unsigned ptr_bits = (arch == Arch::X86) ? 32u : 64u;
  uint32_t folded = 0;

  for (llvm::BasicBlock& BB : F) {
    auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!br || !br->isConditional()) continue;
    llvm::BasicBlock* succ0 = br->getSuccessor(0);
    llvm::BasicBlock* succ1 = br->getSuccessor(1);
    if ((succ0 == &BB) == (succ1 == &BB)) continue;
    llvm::BasicBlock* exit_bb = (succ0 == &BB) ? succ1 : succ0;
    const bool exit_on_true = (succ0 == exit_bb);

    auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
    if (!cmp || cmp->getParent() != &BB) continue;
    const auto pred = cmp->getPredicate();
    const bool cmp_eq_zero = (pred == llvm::ICmpInst::ICMP_EQ);
    const bool cmp_ne_zero = (pred == llvm::ICmpInst::ICMP_NE);
    if (!cmp_eq_zero && !cmp_ne_zero) continue;
    // Loop must exit when loaded byte == 0 and continue to `BB` when loaded byte != 0.
    if (exit_on_true != cmp_eq_zero) continue;

    llvm::LoadInst* ld = nullptr;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1)); ci && ci->isZero()) {
      ld = llvm::dyn_cast<llvm::LoadInst>(cmp->getOperand(0));
    } else if (auto* ci0 = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(0)); ci0 && ci0->isZero()) {
      ld = llvm::dyn_cast<llvm::LoadInst>(cmp->getOperand(1));
    }
    if (!ld || ld->getParent() != &BB || ld->isVolatile() || ld->isAtomic() || !ld->getType()->isIntegerTy(8) ||
        ld->getPointerAddressSpace() != kTargetAS) {
      continue;
    }

    // Require exactly one PHI in `BB` (the step-+1 counter).
    llvm::PHINode* phi = nullptr;
    bool bad_phi = false;
    for (llvm::PHINode& p : BB.phis()) {
      if (phi) {
        bad_phi = true;
        break;
      }
      phi = &p;
    }
    if (bad_phi || !phi || !phi->getType()->isIntegerTy(ptr_bits) || phi->getNumIncomingValues() < 2) continue;

    // Identify back-edge `%nxt = add %phi, 1` and validate all non-self incoming `init` bounds.
    llvm::BinaryOperator* nxt = nullptr;
    uint64_t min_init = std::numeric_limits<uint64_t>::max();
    uint64_t max_init = 0;
    bool init_ok = true;
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
      llvm::Value* inc_v = phi->getIncomingValue(i);
      if (inc_bb == &BB) {
        auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inc_v);
        if (!bo || bo->getParent() != &BB || bo->getOpcode() != llvm::Instruction::Add) {
          init_ok = false;
          break;
        }
        auto is_phi_plus_1 = [&](llvm::Value* a, llvm::Value* b) {
          if (a != phi) return false;
          auto* c = llvm::dyn_cast<llvm::ConstantInt>(b);
          return c && c->isOne();
        };
        if (!is_phi_plus_1(bo->getOperand(0), bo->getOperand(1)) &&
            !is_phi_plus_1(bo->getOperand(1), bo->getOperand(0))) {
          init_ok = false;
          break;
        }
        nxt = bo;
      } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inc_v)) {
        if (ci->getValue().getActiveBits() > 64 || ci->getZExtValue() > kMaxScanBytes) {
          init_ok = false;
          break;
        }
        const uint64_t v = ci->getZExtValue();
        min_init = std::min(min_init, v);
        max_init = std::max(max_init, v);
      } else if (auto* zx = llvm::dyn_cast<llvm::ZExtInst>(inc_v); zx && zx->getSrcTy()->isIntegerTy(1)) {
        min_init = std::min(min_init, uint64_t{0});
        max_init = std::max(max_init, uint64_t{1});
      } else {
        init_ok = false;
        break;
      }
    }
    if (!init_ok || !nxt || min_init > max_init) continue;

    // Match pointer `inttoptr (add %phi, %base)` or `gep i8, (inttoptr %base), %phi`.
    llvm::Value* base_v = nullptr;
    llvm::Instruction* ptr_inst = nullptr;
    llvm::Instruction* addr_inst = nullptr;
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ld->getPointerOperand()); itp && itp->getParent() == &BB) {
      ptr_inst = itp;
      if (auto* add = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
          add && add->getParent() == &BB && add->getOpcode() == llvm::Instruction::Add) {
        addr_inst = add;
        if (add->getOperand(0) == phi) base_v = add->getOperand(1);
        else if (add->getOperand(1) == phi) base_v = add->getOperand(0);
      }
    } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ld->getPointerOperand());
               gep && gep->getParent() == &BB && gep->getSourceElementType()->isIntegerTy(8) &&
               gep->getNumIndices() == 1 && gep->getOperand(1) == phi) {
      ptr_inst = gep;
      if (auto* base_itp = llvm::dyn_cast<llvm::IntToPtrInst>(gep->getPointerOperand())) {
        base_v = base_itp->getOperand(0);
        if (base_itp->getParent() == &BB) addr_inst = base_itp;
      } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(gep->getPointerOperand());
                 ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
        base_v = ce->getOperand(0);
      }
    }
    if (!base_v) continue;

    // Reject if `BB` has any other side effects or external uses beyond `%phi` and `%nxt`.
    bool bb_clean = true;
    for (llvm::Instruction& I : BB) {
      if (&I == phi || &I == nxt || &I == addr_inst || &I == ptr_inst || &I == ld || &I == cmp || &I == br) {
        if (&I != phi && &I != nxt) {
          for (const llvm::User* U : I.users()) {
            const auto* ui = llvm::dyn_cast<llvm::Instruction>(U);
            if (!ui || ui->getParent() != &BB) {
              bb_clean = false;
              break;
            }
          }
        }
        if (!bb_clean) break;
        continue;
      }
      if (I.mayHaveSideEffects() || I.mayReadFromMemory()) {
        bb_clean = false;
        break;
      }
      for (const llvm::User* U : I.users()) {
        const auto* ui = llvm::dyn_cast<llvm::Instruction>(U);
        if (!ui || ui->getParent() != &BB) {
          bb_clean = false;
          break;
        }
      }
      if (!bb_clean) break;
    }
    if (!bb_clean) continue;

    llvm::SmallVector<VA, 2> base_vas;
    if (!extract_invariant_base_vas(base_v, &BB, arch, base_vas) || base_vas.empty()) continue;

    // Scan each constant-overlay arm for the first NUL byte >= `min_init`; all arms must agree
    // on the exact same `nul_off >= max_init` with no wrap and no aliasing writes.
    std::optional<uint64_t> common_nul;
    bool all_ok = true;
    for (VA bva : base_vas) {
      std::optional<uint64_t> found_nul;
      for (uint64_t off = min_init; off <= kMaxScanBytes; ++off) {
        if (bva > va_mask - off) {
          all_ok = false;
          break;
        }
        auto byte_v = overlay.read_const_uint(bva + off, 1);
        if (!byte_v) {
          all_ok = false;
          break;
        }
        if (*byte_v == 0) {
          found_nul = off;
          break;
        }
      }
      if (!all_ok || !found_nul || *found_nul < max_init) {
        all_ok = false;
        break;
      }
      if (target_writes.may_alias_const_overlay(ld, bva + min_init, (*found_nul - min_init) + 1, trust_const)) {
        all_ok = false;
        break;
      }
      if (!common_nul) common_nul = *found_nul;
      else if (*common_nul != *found_nul) {
        all_ok = false;
        break;
      }
    }
    if (!all_ok || !common_nul) continue;

    const uint64_t nul_off = *common_nul;
    auto* c_phi = llvm::ConstantInt::get(phi->getType(), nul_off, false);
    auto* c_nxt = llvm::ConstantInt::get(nxt->getType(), (nul_off + 1) & va_mask, false);
    phi->replaceUsesWithIf(c_phi, [&](llvm::Use& U) {
      auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
      return !ui || ui->getParent() != &BB;
    });
    nxt->replaceUsesWithIf(c_nxt, [&](llvm::Use& U) {
      auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
      return !ui || ui->getParent() != &BB;
    });

    llvm::IRBuilder<> B(br);
    B.CreateBr(exit_bb);
    br->eraseFromParent();
    // Drop dead instructions inside `BB` in reverse order.
    llvm::SmallVector<llvm::Instruction*, 8> dead_insns;
    for (llvm::Instruction& I : BB) {
      if (!I.isTerminator()) dead_insns.push_back(&I);
    }
    for (auto it = dead_insns.rbegin(); it != dead_insns.rend(); ++it) {
      (*it)->replaceAllUsesWith(llvm::PoisonValue::get((*it)->getType()));
      (*it)->eraseFromParent();
    }
    out_cfg_changed = true;
    ++folded;
  }

  return folded;
}

}  // namespace

uint32_t fold_overlay_constants_in_func(llvm::Function& F, Arch arch, const OverlayMap& overlay, bool trust_const,
                                        bool* out_cfg_changed) {
  if (out_cfg_changed) *out_cfg_changed = false;
  if (F.isDeclaration() || F.empty()) return 0;
  llvm::Module* mod = F.getParent();
  if (!mod || !mod->getDataLayout().isLittleEndian()) return 0;
  uint32_t folded = 0;
  bool any_cfg_changed = false;
  llvm::LLVMContext& ctx = mod->getContext();
  const llvm::DataLayout& dl = mod->getDataLayout();
  const unsigned va_md_kind = ctx.getMDKindID(intrinsics::kMdVa);
  constexpr unsigned kMaxDiamondSplitsPerFn = 256;

  {
    std::optional<llvm::DominatorTree> DT;
    auto ensure_dt = [&]() -> llvm::DominatorTree& {
      if (!DT) DT.emplace(F);
      return *DT;
    };

    unsigned splits_in_fn = 0;
    while (true) {
      ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch);
      if (const uint32_t nul_folded =
              fold_const_overlay_nul_scan_loops(F, arch, overlay, target_writes, trust_const, any_cfg_changed);
          nul_folded > 0) {
        folded += nul_folded;
        if (DT) DT->recalculate(F);
        continue;
      }
      std::vector<llvm::LoadInst*> to_erase;

      struct DiamondCand {
        llvm::LoadInst* li = nullptr;
        llvm::Value* cond = nullptr;
        llvm::Constant* c_const = nullptr;
        llvm::Value* other_arm = nullptr;
        bool const_is_true = false;
        bool cond_safe_for_br = false;
      };
      std::optional<DiamondCand> diamond_cand;

      for (auto& BB : F) {
        for (auto& I : BB) {
          auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
          if (!li || li->isVolatile() || li->isAtomic()) continue;
          if (li->getPointerAddressSpace() != kTargetAS) continue;
          if (!trust_const && target_writes.has_preceding_unknown_write(li, /*for_const_overlay=*/true)) continue;

          auto va = ir::extract_const_target_va(li->getPointerOperand(), dl, arch);
          if (va) {
            if (llvm::Constant* cval =
                    read_overlay_const_value(overlay, target_writes, li, *va, arch, ctx, trust_const)) {
              li->replaceAllUsesWith(cval);
              to_erase.push_back(li);
              ++folded;
            }
            continue;
          }

          // A read from `inttoptr(select(c, A, B))` or `select(c, ptr_A, ptr_B)`:
          // - Both constant overlay arms -> in-place constant/select fold.
          // - Exactly one constant overlay arm -> in-place static-alloca select fold (zero CFG split)
          //   or guarded 1-arm diamond CFG split so the non-constant arm is never speculatively loaded.
          llvm::SelectInst* choice = llvm::dyn_cast<llvm::SelectInst>(li->getPointerOperand());
          llvm::IntToPtrInst* itp_wrapper = nullptr;
          if (!choice) {
            if (auto* cast = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand())) {
              choice = llvm::dyn_cast<llvm::SelectInst>(cast->getOperand(0));
              itp_wrapper = cast;
            }
          }
          if (!choice || !choice->getCondition()->getType()->isIntegerTy(1)) {
            // General finite-boolean-cone target VA folding: if the unwrapped integer address is
            // proven by `eval_boolean_cone` to take 1 or 2 concrete values (e.g. `sub -6, select(c, A, B)`),
            // fold directly using at most a single use of `int_va` (`icmp eq int_va, v0`), avoiding
            // any condition duplication or `undef` correlation hazard.
            int64_t extra_const = 0;
            llvm::Value* int_va = ir::unwrap_target_int_offset(li->getPointerOperand(), dl, extra_const);
            if (!int_va || !int_va->getType()->isIntegerTy() || int_va->getType()->getIntegerBitWidth() > 64) {
              continue;
            }
            const unsigned ibw = int_va->getType()->getIntegerBitWidth();
            llvm::DominatorTree& dt = ensure_dt();
            FiniteTargets ft = eval_boolean_cone(int_va, /*strict_01=*/true, /*max_leaves=*/4, /*max_targets=*/2,
                                                 /*reject_undef_poison_freeze=*/true, &dt, li);
            if (!ft.is_proven() || ft.values.empty() || ft.values.size() > 2) continue;
            if (ft.values.size() == 1) {
              const VA va0 = ir::mask_va(ft.values[0].getZExtValue() + static_cast<uint64_t>(extra_const), arch);
              if (llvm::Constant* c0 =
                      read_overlay_const_value(overlay, target_writes, li, va0, arch, ctx, trust_const)) {
                li->replaceAllUsesWith(c0);
                to_erase.push_back(li);
                ++folded;
              }
              continue;
            }
            const VA va0 = ir::mask_va(ft.values[0].getZExtValue() + static_cast<uint64_t>(extra_const), arch);
            const VA va1 = ir::mask_va(ft.values[1].getZExtValue() + static_cast<uint64_t>(extra_const), arch);
            llvm::Constant* c0 = read_overlay_const_value(overlay, target_writes, li, va0, arch, ctx, trust_const);
            llvm::Constant* c1 = read_overlay_const_value(overlay, target_writes, li, va1, arch, ctx, trust_const);
            if (c0 && c1) {
              if (c0 == c1) {
                li->replaceAllUsesWith(c0);
              } else {
                if (llvm::isa<llvm::UndefValue>(int_va) && !llvm::isa<llvm::PoisonValue>(int_va)) continue;
                bool int_va_safe = llvm::isGuaranteedNotToBeUndef(int_va, /*AC=*/nullptr, li, &dt);
                if (!int_va_safe) {
                  // When `int_va` may be `undef`, only allow reading it in `icmp eq` if every
                  // wrapper instruction between `int_va` and `li` is single-use in `li`'s block,
                  // so erasing `li` leaves no sibling user sharing the unwrapped pointer.
                  bool chain_ok = true;
                  llvm::Value* cur = li->getPointerOperand();
                  while (cur != int_va) {
                    auto* inst = llvm::dyn_cast<llvm::Instruction>(cur);
                    if (!inst || !inst->hasOneUse() || inst->getParent() != li->getParent()) {
                      chain_ok = false;
                      break;
                    }
                    if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(inst)) {
                      cur = gep->getPointerOperand();
                    } else if (llvm::isa<llvm::IntToPtrInst>(inst) || llvm::isa<llvm::BitCastInst>(inst) ||
                               llvm::isa<llvm::AddrSpaceCastInst>(inst)) {
                      cur = inst->getOperand(0);
                    } else {
                      chain_ok = false;
                      break;
                    }
                  }
                  int_va_safe = chain_ok;
                }
                if (!int_va_safe) continue;
                llvm::IRBuilder<> B(li);
                auto* v0_ci = llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, ibw), ft.values[0]);
                llvm::Value* is_v0 = B.CreateICmpEQ(int_va, v0_ci);
                li->replaceAllUsesWith(B.CreateSelect(is_v0, c0, c1));
              }
              to_erase.push_back(li);
              ++folded;
            }
            continue;
          }
          if (choice->getType()->isIntegerTy() && choice->getType()->getIntegerBitWidth() > 64) continue;

          auto va_true = extract_select_arm_va(choice->getTrueValue(), dl, arch);
          auto va_false = extract_select_arm_va(choice->getFalseValue(), dl, arch);
          llvm::Constant* c_true =
              va_true ? read_overlay_const_value(overlay, target_writes, li, *va_true, arch, ctx, trust_const)
                      : nullptr;
          llvm::Constant* c_false =
              va_false ? read_overlay_const_value(overlay, target_writes, li, *va_false, arch, ctx, trust_const)
                       : nullptr;

          if (c_true && c_false) {
            if (c_true == c_false) {
              li->replaceAllUsesWith(c_true);
            } else {
              // Do not duplicate a literal or potentially-`undef` select condition across distinct
              // users of `choice`, which would break pointer-value correlation (`poison` is fine
              // since the load is UB).
              llvm::Value* cond = choice->getCondition();
              if (llvm::isa<llvm::UndefValue>(cond) && !llvm::isa<llvm::PoisonValue>(cond)) continue;
              const bool choice_single_user =
                  itp_wrapper ? (choice->hasOneUse() && itp_wrapper->hasOneUse()) : choice->hasOneUse();
              const bool same_bb_single_user = choice_single_user && (choice->getParent() == li->getParent());
              if (!same_bb_single_user && !llvm::isGuaranteedNotToBeUndef(cond, /*AC=*/nullptr, li, &ensure_dt())) {
                // Correlate directly on `%choice` via `icmp eq %choice, true_arm` when both arms
                // are concrete distinct constants (guaranteed distinct since `c_true != c_false`),
                // preserving exact pointer-value correlation even if `%cond` is `undef`.
                auto* t_const = llvm::dyn_cast<llvm::Constant>(choice->getTrueValue());
                auto* f_const = llvm::dyn_cast<llvm::Constant>(choice->getFalseValue());
                if (!t_const || !f_const || !llvm::isGuaranteedNotToBeUndefOrPoison(t_const) ||
                    !llvm::isGuaranteedNotToBeUndefOrPoison(f_const) || t_const == f_const) {
                  continue;
                }
                llvm::IRBuilder<> B(li);
                llvm::Value* is_t = B.CreateICmpEQ(choice, t_const);
                li->replaceAllUsesWith(B.CreateSelect(is_t, c_true, c_false));
              } else {
                li->replaceAllUsesWith(llvm::SelectInst::Create(cond, c_true, c_false, "", li->getIterator()));
              }
            }
            to_erase.push_back(li);
            ++folded;
            continue;
          }

          if (!c_true && !c_false) continue;

          const bool const_is_true = (c_true != nullptr);
          llvm::Constant* c_const = const_is_true ? c_true : c_false;
          llvm::Value* other_arm = const_is_true ? choice->getFalseValue() : choice->getTrueValue();
          llvm::Value* cond = choice->getCondition();

          if (auto* cci = llvm::dyn_cast<llvm::ConstantInt>(cond)) {
            if (cci->isOne() == const_is_true) {
              li->replaceAllUsesWith(c_const);
              to_erase.push_back(li);
              ++folded;
            }
            continue;
          }
          if (llvm::isa<llvm::UndefValue>(cond) && !llvm::isa<llvm::PoisonValue>(cond)) continue;
          if (llvm::isa<llvm::Constant>(cond)) continue;

          llvm::DominatorTree& dt = ensure_dt();
          if (!dt.isReachableFromEntry(&BB)) continue;

          const bool choice_single_user =
              itp_wrapper ? (choice->hasOneUse() && itp_wrapper->hasOneUse()) : choice->hasOneUse();
          const bool same_bb_single_user = choice_single_user && (choice->getParent() == li->getParent());
          if (!same_bb_single_user && !llvm::isGuaranteedNotToBeUndef(cond, /*AC=*/nullptr, li, &dt)) {
            continue;
          }

          // Fast in-place path (zero CFG split) when the non-constant arm is an exact in-bounds
          // constant offset into a live static entry `addrspace(0)` alloca.
          const llvm::TypeSize load_tsz = dl.getTypeStoreSize(li->getType());
          llvm::AllocaInst* target_ai = nullptr;
          uint64_t target_off = 0;
          if (!load_tsz.isScalable() && load_tsz.getFixedValue() > 0 &&
              resolve_const_static_alloca_arm(other_arm, dl, load_tsz.getFixedValue(), target_ai, target_off)) {
            llvm::IRBuilder<> B(li);
            auto* i8_ty = llvm::Type::getInt8Ty(ctx);
            const unsigned idx_bits = dl.getIndexSizeInBits(target_ai->getAddressSpace());
            llvm::Value* gep =
                (target_off == 0)
                    ? static_cast<llvm::Value*>(target_ai)
                    : B.CreateInBoundsGEP(i8_ty, target_ai,
                                          llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_bits), target_off),
                                          "ov.alloca");
            auto* alloca_ld = B.CreateAlignedLoad(li->getType(), gep, llvm::Align(1), /*isVolatile=*/false, "ov.ld");
            if (auto* md = li->getMetadata(va_md_kind)) {
              alloca_ld->setMetadata(va_md_kind, md);
            }
            llvm::Value* sel_val = const_is_true ? B.CreateSelect(cond, c_const, alloca_ld, "ov.sel")
                                                 : B.CreateSelect(cond, alloca_ld, c_const, "ov.sel");
            li->replaceAllUsesWith(sel_val);
            to_erase.push_back(li);
            ++folded;
            continue;
          }

          // General 1-arm diamond CFG-split path: defer one split per pass iteration so CFG
          // mutation never invalidates iterators or `TargetWriteSummary`.
          if (!diamond_cand && splits_in_fn < kMaxDiamondSplitsPerFn) {
            if (BB.isEHPad() || llvm::isa<llvm::CatchSwitchInst>(BB.getTerminator())) continue;
            bool has_later_alloca = false;
            if (&BB == &F.getEntryBlock()) {
              for (auto it = std::next(li->getIterator()), end = BB.end(); it != end; ++it) {
                if (llvm::isa<llvm::AllocaInst>(&*it)) {
                  has_later_alloca = true;
                  break;
                }
              }
            }
            if (has_later_alloca) continue;
            const bool cond_safe_for_br = llvm::isGuaranteedNotToBeUndefOrPoison(cond, /*AC=*/nullptr, li, &dt);
            diamond_cand = DiamondCand{li, cond, c_const, other_arm, const_is_true, cond_safe_for_br};
          }
        }
      }

      if (!to_erase.empty()) {
        for (auto* li : to_erase) {
          li->eraseFromParent();
        }
        // Re-scan before applying any deferred diamond split so erased loads (which could have
        // been referenced by `diamond_cand->other_arm` from a later-ordered dominating block) are
        // never dereferenced after deletion, and newly folded constant arms can collapse in-place.
        continue;
      }

      if (!diamond_cand) break;

      llvm::LoadInst* li = diamond_cand->li;
      llvm::BasicBlock* orig_bb = li->getParent();
      llvm::BasicBlock* join_bb = orig_bb->splitBasicBlock(li, orig_bb->getName() + ".ovjoin");
      llvm::BasicBlock* load_bb = llvm::BasicBlock::Create(ctx, orig_bb->getName() + ".ovload", &F, join_bb);

      {
        llvm::IRBuilder<> LB(load_bb);
        llvm::Value* other_ptr = diamond_cand->other_arm;
        if (!other_ptr->getType()->isPointerTy()) {
          other_ptr = LB.CreateIntToPtr(other_ptr, li->getPointerOperand()->getType(), "ov.ptr");
        }
        auto* other_ld = LB.CreateAlignedLoad(li->getType(), other_ptr, li->getAlign(), /*isVolatile=*/false, "ov.ld");
        if (auto* md = li->getMetadata(va_md_kind)) {
          other_ld->setMetadata(va_md_kind, md);
        }
        LB.CreateBr(join_bb);

        llvm::Instruction* old_br = orig_bb->getTerminator();
        llvm::IRBuilder<> OB(old_br);
        llvm::Value* br_cond = diamond_cand->cond;
        if (!diamond_cand->cond_safe_for_br) {
          br_cond = OB.CreateFreeze(br_cond, "ov.cond.fr");
        }
        OB.CreateCondBr(br_cond, diamond_cand->const_is_true ? join_bb : load_bb,
                        diamond_cand->const_is_true ? load_bb : join_bb);
        old_br->eraseFromParent();

        llvm::IRBuilder<> JB(&*join_bb->begin());
        auto* phi = JB.CreatePHI(li->getType(), 2, "ov.val");
        phi->addIncoming(diamond_cand->c_const, orig_bb);
        phi->addIncoming(other_ld, load_bb);
        li->replaceAllUsesWith(phi);
        li->eraseFromParent();
      }

      ensure_dt().recalculate(F);
      any_cfg_changed = true;
      ++folded;
      ++splits_in_fn;
    }
  }

  if (out_cfg_changed) *out_cfg_changed = any_cfg_changed;
  return folded;
}

uint32_t fold_overlay_constants(llvm::Module& mod, Arch arch, const OverlayMap& overlay, bool trust_const,
                                bool* out_cfg_changed) {
  if (out_cfg_changed) *out_cfg_changed = false;
  if (!mod.getDataLayout().isLittleEndian()) return 0;
  uint32_t total = 0;
  bool any_cfg = false;
  for (auto& F : mod) {
    bool fn_cfg = false;
    total += fold_overlay_constants_in_func(F, arch, overlay, trust_const, &fn_cfg);
    any_cfg |= fn_cfg;
  }
  if (out_cfg_changed) *out_cfg_changed = any_cfg;
  return total;
}

}  // namespace karyo::passes
