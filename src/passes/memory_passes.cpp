#include "alloca_analysis.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/Hashing.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <deque>
#include <limits>
#include <optional>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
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
  if (alloca_has_lifetime_intrinsics(ai)) return false;
  if (!ir::analyze_alloca_provenance(arm, ai, nullptr, dl).derived) return false;

  out_ai = ai;
  out_off = static_cast<uint64_t>(soff);
  return true;
}

}  // namespace

uint32_t fold_overlay_constants(llvm::Module& mod, Arch arch, const OverlayMap& overlay, bool trust_const,
                                bool* out_cfg_changed) {
  if (out_cfg_changed) *out_cfg_changed = false;
  if (!mod.getDataLayout().isLittleEndian()) return 0;
  uint32_t folded = 0;
  bool any_cfg_changed = false;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  const unsigned va_md_kind = ctx.getMDKindID(intrinsics::kMdVa);
  constexpr unsigned kMaxDiamondSplitsPerFn = 256;

  for (auto& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;
    std::optional<llvm::DominatorTree> DT;
    auto ensure_dt = [&]() -> llvm::DominatorTree& {
      if (!DT) DT.emplace(F);
      return *DT;
    };

    unsigned splits_in_fn = 0;
    while (true) {
      ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch);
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
          if (!choice || !choice->getCondition()->getType()->isIntegerTy(1)) continue;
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
                continue;
              }
              li->replaceAllUsesWith(llvm::SelectInst::Create(cond, c_true, c_false, "", li->getIterator()));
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

uint32_t promote_stack(llvm::Module& mod, Arch arch) {
  uint32_t promoted = 0;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  const unsigned ptr_bits = arch_ptr_size(arch) * 8;
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto add_mod = [ptr_bits](int64_t a, int64_t b) -> int64_t {
    llvm::APInt lhs(ptr_bits, static_cast<uint64_t>(a), /*isSigned=*/true);
    llvm::APInt rhs(ptr_bits, static_cast<uint64_t>(b), /*isSigned=*/true);
    return (lhs + rhs).getSExtValue();
  };
  auto sub_mod = [ptr_bits](int64_t a, int64_t b) -> int64_t {
    llvm::APInt lhs(ptr_bits, static_cast<uint64_t>(a), /*isSigned=*/true);
    llvm::APInt rhs(ptr_bits, static_cast<uint64_t>(b), /*isSigned=*/true);
    return (lhs - rhs).getSExtValue();
  };

  for (auto& F : mod) {
    if (F.isDeclaration()) continue;

    llvm::AllocaInst* stack_alloca = nullptr;
    uint64_t stack_size = 0;
    for (auto& I : F.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getName().starts_with(intrinsics::kStackAllocaPrefix)) {
          if (auto* arr = llvm::dyn_cast<llvm::ArrayType>(ai->getAllocatedType())) {
            stack_alloca = ai;
            stack_size = arr->getNumElements();
            break;
          }
        }
      }
    }
    if (!stack_alloca || stack_size == 0) continue;

    struct OffInfo {
      int64_t off = 0;
      uint64_t align_req = 0;
    };
    std::unordered_map<llvm::Value*, std::optional<OffInfo>> memo;
    std::unordered_set<llvm::Value*> visiting;
    uint64_t required_stack_align = 0;

    auto and_used_in_nonmem_check = [&](llvm::BinaryOperator* and_inst) -> bool {
      std::vector<llvm::Instruction*> work{and_inst};
      std::unordered_set<llvm::Instruction*> seen{and_inst};
      while (!work.empty()) {
        llvm::Instruction* cur = work.back();
        work.pop_back();
        for (llvm::User* u : cur->users()) {
          if (llvm::isa<llvm::ICmpInst>(u)) return true;
          if (auto* ubo = llvm::dyn_cast<llvm::BinaryOperator>(u)) {
            auto opc = ubo->getOpcode();
            if (opc == llvm::Instruction::Sub) {
              if (!(ubo->getOperand(0) == cur && llvm::isa<llvm::ConstantInt>(ubo->getOperand(1)))) {
                return true;
              }
              if (seen.insert(ubo).second) work.push_back(ubo);
            } else if (opc == llvm::Instruction::Add) {
              if ((ubo->getOperand(0) == cur && llvm::isa<llvm::ConstantInt>(ubo->getOperand(1))) ||
                  (ubo->getOperand(1) == cur && llvm::isa<llvm::ConstantInt>(ubo->getOperand(0)))) {
                if (seen.insert(ubo).second) work.push_back(ubo);
              }
            }
          }
        }
      }
      return false;
    };

    std::function<std::optional<OffInfo>(llvm::Value*)> resolve_off = [&](llvm::Value* val) -> std::optional<OffInfo> {
      if (auto it = memo.find(val); it != memo.end()) return it->second;
      if (!visiting.insert(val).second) return std::nullopt;

      std::optional<OffInfo> res;
      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(val)) {
        if (ir::is_full_width_ptrtoint(pti, dl) && pti->getType()->isIntegerTy(ptr_bits)) {
          llvm::Value* ptr = pti->getPointerOperand();
          llvm::APInt ap_off = ir::gep_offset_apint(dl, ptr);
          llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, ap_off, true);
          if (base == stack_alloca) {
            res = OffInfo{ap_off.sextOrTrunc(ptr_bits).getSExtValue(), 0};
          }
        }
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(val); bo && bo->getType()->isIntegerTy(ptr_bits)) {
        if (bo->getOpcode() == llvm::Instruction::Add) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            if (auto lhs = resolve_off(bo->getOperand(0))) {
              res = OffInfo{add_mod(lhs->off, ci->getSExtValue()), lhs->align_req};
            }
          } else if (auto* ci0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            if (auto rhs = resolve_off(bo->getOperand(1))) {
              res = OffInfo{add_mod(rhs->off, ci0->getSExtValue()), rhs->align_req};
            }
          }
        } else if (bo->getOpcode() == llvm::Instruction::Sub) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            if (auto lhs = resolve_off(bo->getOperand(0))) {
              res = OffInfo{sub_mod(lhs->off, ci->getSExtValue()), lhs->align_req};
            }
          }
        } else if (bo->getOpcode() == llvm::Instruction::And) {
          auto try_align = [&](llvm::Value* base_v, llvm::Value* mask_v) {
            auto* ci = llvm::dyn_cast<llvm::ConstantInt>(mask_v);
            if (!ci) return;
            const llvm::APInt& mask_ap = ci->getValue();
            if (!mask_ap.isNegative()) return;
            llvm::APInt align_ap = -mask_ap;
            if (!align_ap.isPowerOf2() || align_ap.ult(8) || align_ap.ugt(64)) return;
            uint64_t align = align_ap.getZExtValue();
            if (and_used_in_nonmem_check(bo)) return;
            if (auto lhs = resolve_off(base_v)) {
              llvm::APInt lhs_ap(ptr_bits, static_cast<uint64_t>(lhs->off), /*isSigned=*/true);
              int64_t aligned_off = (lhs_ap & mask_ap).getSExtValue();
              res = OffInfo{aligned_off, std::max(lhs->align_req, align)};
            }
          };
          try_align(bo->getOperand(0), bo->getOperand(1));
          if (!res) try_align(bo->getOperand(1), bo->getOperand(0));
        }
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(val); phi && phi->getType()->isIntegerTy(ptr_bits)) {
        std::optional<OffInfo> common;
        bool ok = phi->getNumIncomingValues() > 0;
        for (unsigned i = 0; i < phi->getNumIncomingValues() && ok; ++i) {
          llvm::Value* inc = phi->getIncomingValue(i);
          if (inc == phi) continue;
          auto sub = resolve_off(inc);
          if (!sub) {
            ok = false;
          } else if (!common) {
            common = *sub;
          } else if (common->off != sub->off) {
            ok = false;
          } else {
            common->align_req = std::max(common->align_req, sub->align_req);
          }
        }
        if (ok && common) res = common;
      }

      visiting.erase(val);
      memo[val] = res;
      return res;
    };

    auto extract_stack_ptr_off = [&](llvm::Value* ptr_op) -> std::optional<OffInfo> {
      if (!ptr_op || !ptr_op->getType()->isPointerTy() ||
          dl.getPointerSizeInBits(ptr_op->getType()->getPointerAddressSpace()) != ptr_bits) {
        return std::nullopt;
      }
      int64_t extra = 0;
      llvm::Value* addr = ir::unwrap_target_int_offset(ptr_op, dl, extra);
      if (!addr) return std::nullopt;
      if (auto base_info = resolve_off(addr)) {
        return OffInfo{add_mod(base_info->off, extra), base_info->align_req};
      }
      return std::nullopt;
    };

    constexpr int64_t kEntryStackOff = static_cast<int64_t>(kLiftedEntryStackOff);
    const uint64_t max_signed_ptr = (ptr_bits == 32) ? static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
                                                     : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

    // Fail closed across the function if any stack-derived target-AS access straddles 0,
    // overflows the local stack buffer from below `kEntryStackOff`, or wraps ambiguously
    // across the signed pointer-width half-space boundary.
    bool has_ambiguous_stack_wrap = false;
    auto check_access_wrap = [&](llvm::Value* ptr_op, uint64_t access_sz) {
      if (has_ambiguous_stack_wrap || !ptr_op || access_sz == 0) return;
      auto info = extract_stack_ptr_off(ptr_op);
      if (!info) return;
      if (info->off < 0) {
        const uint64_t dist_to_zero = 0ULL - static_cast<uint64_t>(info->off);
        if (dist_to_zero < access_sz) has_ambiguous_stack_wrap = true;
      } else {
        const uint64_t uoff = static_cast<uint64_t>(info->off);
        if (access_sz > max_signed_ptr || uoff > max_signed_ptr - access_sz) {
          has_ambiguous_stack_wrap = true;
        } else if (info->off < kEntryStackOff && uoff + access_sz > stack_size) {
          has_ambiguous_stack_wrap = true;
        }
      }
    };
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
          llvm::TypeSize tsz = dl.getTypeStoreSize(li->getType());
          if (!tsz.isScalable()) check_access_wrap(li->getPointerOperand(), tsz.getFixedValue());
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && si->getPointerAddressSpace() == kTargetAS) {
          llvm::TypeSize tsz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          if (!tsz.isScalable()) check_access_wrap(si->getPointerOperand(), tsz.getFixedValue());
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && rmw->getPointerAddressSpace() == kTargetAS) {
          llvm::TypeSize tsz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
          if (!tsz.isScalable()) check_access_wrap(rmw->getPointerOperand(), tsz.getFixedValue());
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && cx->getPointerAddressSpace() == kTargetAS) {
          llvm::TypeSize tsz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
          if (!tsz.isScalable()) check_access_wrap(cx->getPointerOperand(), tsz.getFixedValue());
        } else if (auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(&I)) {
          auto* clen = llvm::dyn_cast<llvm::ConstantInt>(mi->getLength());
          const bool has_const_len = clen && clen->getValue().getActiveBits() <= 64;
          const uint64_t len = has_const_len ? clen->getZExtValue() : 0;
          if (mi->getDestAddressSpace() == kTargetAS) {
            if (has_const_len) {
              check_access_wrap(mi->getRawDest(), len);
            } else if (extract_stack_ptr_off(mi->getRawDest()).has_value()) {
              has_ambiguous_stack_wrap = true;
            }
          }
          if (auto* mt = llvm::dyn_cast<llvm::MemTransferInst>(mi); mt && mt->getSourceAddressSpace() == kTargetAS) {
            if (has_const_len) {
              check_access_wrap(mt->getRawSource(), len);
            } else if (extract_stack_ptr_off(mt->getRawSource()).has_value()) {
              has_ambiguous_stack_wrap = true;
            }
          }
        }
        if (has_ambiguous_stack_wrap) break;
      }
      if (has_ambiguous_stack_wrap) break;
    }
    if (has_ambiguous_stack_wrap) continue;
    const bool is_raw_state_abi =
        F.hasFnAttribute(intrinsics::kAttrRawStateAbi) && F.arg_size() >= 1 && F.getArg(0)->getType()->isPointerTy();

    auto get_promotable_mem_access = [&](llvm::Instruction& I, uint64_t* access_sz_out = nullptr) -> llvm::Value* {
      if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
          li && li->getPointerAddressSpace() == kTargetAS && !li->isVolatile() && !li->isAtomic()) {
        if (access_sz_out) *access_sz_out = dl.getTypeStoreSize(li->getType());
        return li->getPointerOperand();
      }
      if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I);
          si && si->getPointerAddressSpace() == kTargetAS && !si->isVolatile() && !si->isAtomic()) {
        if (access_sz_out) *access_sz_out = dl.getTypeStoreSize(si->getValueOperand()->getType());
        return si->getPointerOperand();
      }
      if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
          rmw && rmw->getPointerAddressSpace() == kTargetAS && !rmw->isVolatile()) {
        if (access_sz_out) *access_sz_out = dl.getTypeStoreSize(rmw->getValOperand()->getType());
        return rmw->getPointerOperand();
      }
      if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
          cx && cx->getPointerAddressSpace() == kTargetAS && !cx->isVolatile()) {
        if (access_sz_out) *access_sz_out = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
        return cx->getPointerOperand();
      }
      return nullptr;
    };

    // Determine the minimum unaligned stack offset so aligned-frame accesses are only promoted
    // when their worst-case alignment range cannot overlap any unaligned slot or caller frame.
    int64_t min_unaligned_off = kEntryStackOff;
    for (auto& BB : F) {
      for (auto& I : BB) {
        llvm::Value* ptr_op = get_promotable_mem_access(I);
        if (!ptr_op) continue;
        if (auto info = extract_stack_ptr_off(ptr_op)) {
          if (info->align_req == 0 && info->off >= 0) {
            min_unaligned_off = std::min(min_unaligned_off, info->off);
          }
        } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) {
          if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
              bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub)) {
            const unsigned max_side = (bo->getOpcode() == llvm::Instruction::Sub) ? 1u : 2u;
            for (unsigned side = 0; side < max_side; ++side) {
              if (auto o = resolve_off(bo->getOperand(side));
                  o && o->align_req == 0 && o->off >= 0 && o->off < kEntryStackOff) {
                min_unaligned_off = std::min(min_unaligned_off, o->off);
              }
            }
          }
        }
      }
    }

    struct AlignedRange {
      int64_t lo = 0;
      int64_t hi = 0;
    };
    std::vector<AlignedRange> unsafe_aligned_ranges;
    auto is_aligned_access_safe = [&](const OffInfo& info, uint64_t access_sz) -> bool {
      if (info.align_req == 0) return true;
      int64_t align_i = static_cast<int64_t>(info.align_req);
      if (info.off < align_i || access_sz == 0 || access_sz > stack_size) return false;
      int64_t end_off = 0;
      if (__builtin_add_overflow(info.off, static_cast<int64_t>(access_sz), &end_off)) return false;
      if (static_cast<uint64_t>(end_off) > stack_size) return false;
      int64_t align_hi = 0;
      if (__builtin_add_overflow(info.off, align_i, &align_hi)) return false;
      return end_off < min_unaligned_off && align_hi <= min_unaligned_off;
    };
    for (auto& BB : F) {
      for (auto& I : BB) {
        uint64_t access_sz = 0;
        llvm::Value* ptr_op = get_promotable_mem_access(I, &access_sz);
        if (!ptr_op) continue;
        if (auto info = extract_stack_ptr_off(ptr_op); info && info->align_req > 0) {
          if (!is_aligned_access_safe(*info, access_sz)) {
            int64_t align_i = static_cast<int64_t>(info->align_req);
            int64_t lo = 0;
            if (!__builtin_sub_overflow(info->off, align_i, &lo)) {
              lo = std::max<int64_t>(0, lo);
            }
            int64_t hi = std::numeric_limits<int64_t>::max();
            int64_t tmp_hi = 0;
            if (!__builtin_add_overflow(info->off, align_i, &tmp_hi) &&
                access_sz <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
                !__builtin_add_overflow(tmp_hi, static_cast<int64_t>(access_sz), &hi)) {
              // Exact non-overflowing upper bound in `hi`.
            } else {
              hi = std::numeric_limits<int64_t>::max();
            }
            unsafe_aligned_ranges.push_back(AlignedRange{lo, hi});
          }
        }
      }
    }
    auto overlaps_unsafe_aligned = [&](int64_t off, uint64_t sz) -> bool {
      if (unsafe_aligned_ranges.empty()) return false;
      int64_t hi = 0;
      if (__builtin_add_overflow(off, static_cast<int64_t>(sz), &hi)) return true;
      for (const auto& r : unsafe_aligned_ranges) {
        if (off < r.hi && r.lo < hi) return true;
      }
      return false;
    };

    // Pre-scan positive-offset local stores (`>= kEntryStackOff`, e.g., Win64 home/shadow space spills)
    // and compute DominatorTree so caller stack arguments are only treated as local spills when
    // dominating stores cover the full loaded byte range.
    llvm::DominatorTree DT(F);
    struct PosStore {
      llvm::Instruction* si;
      int64_t off;
      uint64_t sz;
    };
    std::vector<PosStore> pos_stores;
    for (auto& BB : F) {
      for (auto& I : BB) {
        llvm::Value* ptr_op = nullptr;
        uint64_t sz = 0;
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I);
            si && si->getPointerAddressSpace() == kTargetAS && !si->isVolatile() && !si->isAtomic()) {
          ptr_op = si->getPointerOperand();
          sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && rmw->getPointerAddressSpace() == kTargetAS && !rmw->isVolatile()) {
          ptr_op = rmw->getPointerOperand();
          sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && cx->getPointerAddressSpace() == kTargetAS && !cx->isVolatile()) {
          ptr_op = cx->getPointerOperand();
          sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
        }
        if (ptr_op) {
          if (auto info = extract_stack_ptr_off(ptr_op)) {
            if (info->align_req == 0 && info->off >= kEntryStackOff) {
              pos_stores.push_back(PosStore{&I, info->off, sz});
            }
          }
        }
      }
    }
    auto has_dominating_local_store = [&](llvm::Instruction* user, int64_t load_off, uint64_t load_sz) -> bool {
      for (uint64_t b = 0; b < load_sz; ++b) {
        int64_t byte_off = load_off + static_cast<int64_t>(b);
        bool covered = false;
        for (const auto& ps : pos_stores) {
          if (ps.si != user && byte_off >= ps.off && byte_off < ps.off + static_cast<int64_t>(ps.sz) &&
              DT.dominates(ps.si, user)) {
            covered = true;
            break;
          }
        }
        if (!covered) return false;
      }
      return load_sz > 0;
    };

    auto is_callee_shadow_space = [&](int64_t off, uint64_t sz) -> bool {
      if (is_raw_state_abi || arch != Arch::X86_64 || sz == 0) return false;
      int64_t end_off = 0;
      if (__builtin_add_overflow(off, static_cast<int64_t>(sz), &end_off)) return false;
      return off >= kEntryStackOff + 8 && end_off <= kEntryStackOff + 0x28;
    };

    // Any caller-stack byte (`>= kEntryStackOff`) outside Win64 callee shadow space written by a
    // local store, any byte read without a dominating local store, plus the transitive closure of
    // overlapping positive-offset stores must stay in `caller_frame_base` (`addrspace(0)`) so
    // caller memory is preserved and overlapping accesses never split across two bases.
    std::unordered_set<int64_t> caller_frame_bytes;
    for (const auto& ps : pos_stores) {
      if (!is_callee_shadow_space(ps.off, ps.sz)) {
        for (uint64_t b = 0; b < ps.sz; ++b) {
          caller_frame_bytes.insert(ps.off + static_cast<int64_t>(b));
        }
      }
    }
    for (auto& BB : F) {
      for (auto& I : BB) {
        llvm::Value* ptr_op = nullptr;
        uint64_t access_sz = 0;
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
          ptr_op = li->getPointerOperand();
          access_sz = dl.getTypeStoreSize(li->getType());
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && rmw->getPointerAddressSpace() == kTargetAS && !rmw->isVolatile()) {
          ptr_op = rmw->getPointerOperand();
          access_sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && cx->getPointerAddressSpace() == kTargetAS && !cx->isVolatile()) {
          ptr_op = cx->getPointerOperand();
          access_sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
        }
        if (!ptr_op) continue;
        auto info = extract_stack_ptr_off(ptr_op);
        if (info && info->align_req == 0 && info->off >= kEntryStackOff &&
            (!is_callee_shadow_space(info->off, access_sz) || !has_dominating_local_store(&I, info->off, access_sz))) {
          for (uint64_t b = 0; b < access_sz; ++b) {
            caller_frame_bytes.insert(info->off + static_cast<int64_t>(b));
          }
        }
      }
    }
    bool cf_changed = true;
    while (cf_changed) {
      cf_changed = false;
      for (const auto& ps : pos_stores) {
        bool overlaps = false;
        for (uint64_t b = 0; b < ps.sz; ++b) {
          if (caller_frame_bytes.contains(ps.off + static_cast<int64_t>(b))) {
            overlaps = true;
            break;
          }
        }
        if (overlaps) {
          for (uint64_t b = 0; b < ps.sz; ++b) {
            if (caller_frame_bytes.insert(ps.off + static_cast<int64_t>(b)).second) {
              cf_changed = true;
            }
          }
        }
      }
    }
    auto overlaps_caller_frame = [&](int64_t off, uint64_t sz) -> bool {
      for (uint64_t b = 0; b < sz; ++b) {
        if (caller_frame_bytes.contains(off + static_cast<int64_t>(b))) return true;
      }
      return false;
    };

    llvm::Value* caller_frame_base = nullptr;
    auto get_caller_frame_base = [&]() -> llvm::Value* {
      if (caller_frame_base) return caller_frame_base;
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
      llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::addressofreturnaddress,
                                                                {llvm::PointerType::get(ctx, 0)});
      caller_frame_base = eb.CreateCall(fn_aora, {}, "caller_sp_base");
      return caller_frame_base;
    };
    llvm::Value* raw_state_entry_sp = nullptr;
    auto get_raw_state_entry_sp = [&]() -> llvm::Value* {
      if (raw_state_entry_sp) return raw_state_entry_sp;
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
      auto* iptr_ty = llvm::Type::getIntNTy(ctx, arch_ptr_size(arch) * 8);
      llvm::Value* slot = eb.CreateInBoundsGEP(iptr_ty, F.getArg(0),
                                               llvm::ConstantInt::get(iptr_ty, sp_state_slot(arch)), "raw_sp_slot");
      raw_state_entry_sp = eb.CreateLoad(iptr_ty, slot, "raw_entry_sp");
      return raw_state_entry_sp;
    };
    auto emit_caller_stack_ptr = [&](llvm::IRBuilder<>& B, uint64_t rel) -> llvm::Value* {
      if (is_raw_state_abi) {
        auto* iptr_ty = llvm::Type::getIntNTy(ctx, arch_ptr_size(arch) * 8);
        llvm::Value* sp = get_raw_state_entry_sp();
        llvm::Value* addr = (rel == 0) ? sp : B.CreateAdd(sp, llvm::ConstantInt::get(iptr_ty, rel));
        return B.CreateIntToPtr(addr, llvm::PointerType::get(ctx, kTargetAS));
      }
      return emit_caller_stack_slot_ptr(B, mod, arch, rel, get_caller_frame_base());
    };

    auto dyn_stack_offset_in_bounds = [&](int64_t base_off, llvm::Value* dyn_idx, bool is_sub,
                                          uint64_t access_sz) -> bool {
      if (base_off < 0 || access_sz == 0 || access_sz > stack_size) return false;
      llvm::ConstantRange dyn_r = ir::compute_value_range64(dyn_idx, dl, arch, 8);
      if (dyn_r.isEmptySet() || dyn_r.isFullSet()) return false;
      llvm::ConstantRange base_r(llvm::APInt(64, static_cast<uint64_t>(base_off)));
      llvm::ConstantRange full_r = is_sub ? base_r.sub(dyn_r) : base_r.add(dyn_r);
      if (full_r.isEmptySet() || full_r.isFullSet() || full_r.isWrappedSet() || full_r.getSignedMin().isNegative()) {
        return false;
      }
      if (full_r.getUnsignedMax().ugt(stack_size - access_sz)) return false;
      if (!caller_frame_bytes.empty()) {
        uint64_t local_limit = static_cast<uint64_t>(kEntryStackOff);
        if (access_sz > local_limit || full_r.getUnsignedMax().ugt(local_limit - access_sz)) return false;
      }
      return true;
    };

    std::vector<llvm::Instruction*> to_erase;
    std::unordered_set<llvm::Instruction*> skipped_unbounded;
    auto proven_off_align = [](uint64_t off, uint64_t max_align) -> llvm::Align {
      const uint64_t cap = std::bit_floor(std::max<uint64_t>(1, max_align));
      if (off == 0) return llvm::Align(cap);
      const uint64_t low_bit = uint64_t{1} << std::countr_zero(off);
      return llvm::Align(std::min<uint64_t>(cap, low_bit));
    };
    auto resolve_atomic_dst = [&](llvm::IRBuilder<>& B, llvm::Instruction* inst, llvm::Value* ptr_op,
                                  uint64_t access_sz, llvm::Align& out_align) -> llvm::Value* {
      auto info = extract_stack_ptr_off(ptr_op);
      if (!info) return nullptr;
      if (access_sz == 0 || info->off < 0 || !is_aligned_access_safe(*info, access_sz) ||
          overlaps_unsafe_aligned(info->off, access_sz)) {
        skipped_unbounded.insert(inst);
        return nullptr;
      }
      if (info->align_req == 0 && info->off >= kEntryStackOff &&
          (!is_callee_shadow_space(info->off, access_sz) || !has_dominating_local_store(inst, info->off, access_sz) ||
           overlaps_caller_frame(info->off, access_sz))) {
        const uint64_t rel = static_cast<uint64_t>(info->off - kEntryStackOff);
        out_align = proven_off_align(rel, std::min<uint64_t>(access_sz, arch_ptr_size(arch)));
        return emit_caller_stack_ptr(B, rel);
      }
      if (info->off >= 0 && static_cast<uint64_t>(info->off) + access_sz <= stack_size) {
        out_align = proven_off_align(static_cast<uint64_t>(info->off), access_sz);
        required_stack_align = std::max(required_stack_align, std::max<uint64_t>(info->align_req, out_align.value()));
        return B.CreateInBoundsGEP(i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(ctx), info->off));
      }
      return nullptr;
    };
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic()) continue;
          uint64_t access_sz = dl.getTypeStoreSize(li->getType());
          auto info = extract_stack_ptr_off(li->getPointerOperand());
          if (!info) {
            // Dynamic indexed local stack load: `inttoptr(add/sub(stack_base_off, dyn_idx))`
            if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand())) {
              if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                  bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub)) {
                const bool is_sub = (bo->getOpcode() == llvm::Instruction::Sub);
                std::optional<OffInfo> base_info;
                llvm::Value* dyn_idx = nullptr;
                if (auto o0 = resolve_off(bo->getOperand(0));
                    o0 && o0->align_req == 0 && o0->off >= 0 && o0->off < kEntryStackOff) {
                  base_info = o0;
                  dyn_idx = bo->getOperand(1);
                } else if (!is_sub) {
                  if (auto o1 = resolve_off(bo->getOperand(1));
                      o1 && o1->align_req == 0 && o1->off >= 0 && o1->off < kEntryStackOff) {
                    base_info = o1;
                    dyn_idx = bo->getOperand(0);
                  }
                }
                if (base_info && dyn_idx) {
                  if (unsafe_aligned_ranges.empty() &&
                      dyn_stack_offset_in_bounds(base_info->off, dyn_idx, is_sub, access_sz)) {
                    llvm::IRBuilder<> B(li);
                    auto* i64_ty = llvm::Type::getInt64Ty(ctx);
                    llvm::Value* idx64 = (arch == Arch::X86) ? B.CreateSExtOrTrunc(dyn_idx, i64_ty)
                                                             : B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                    llvm::Value* full_off = is_sub ? B.CreateSub(llvm::ConstantInt::get(i64_ty, base_info->off), idx64)
                                                   : B.CreateAdd(llvm::ConstantInt::get(i64_ty, base_info->off), idx64);
                    llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca, full_off);
                    auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
                    if (auto* md = li->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
                      new_li->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
                    }
                    li->replaceAllUsesWith(new_li);
                    to_erase.push_back(li);
                    ++promoted;
                  } else {
                    skipped_unbounded.insert(li);
                  }
                }
              }
            }
            continue;
          }
          if (info->off < 0) continue;
          if (!is_aligned_access_safe(*info, access_sz) || overlaps_unsafe_aligned(info->off, access_sz)) {
            skipped_unbounded.insert(li);
            continue;
          }

          // Caller stack arguments (`[esp + 4..]` on x86, `[rsp + 0x28..]` on x64) not locally spilled:
          // bind via `ptrtoint(@llvm.addressofreturnaddress()) + rel_off` -> `ptr` (addrspace(0)) so
          // host stack accesses stay in addrspace(0) while avoiding BasicAA OOB assumptions on the
          // return-address slot.
          if (info->align_req == 0 && info->off >= kEntryStackOff &&
              (!is_callee_shadow_space(info->off, access_sz) || !has_dominating_local_store(li, info->off, access_sz) ||
               overlaps_caller_frame(info->off, access_sz))) {
            llvm::IRBuilder<> B(li);
            llvm::Value* arg_ptr = emit_caller_stack_ptr(B, static_cast<uint64_t>(info->off - kEntryStackOff));
            auto* new_li = B.CreateAlignedLoad(li->getType(), arg_ptr, li->getAlign(), false);
            if (auto* md = li->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_li->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
            continue;
          }

          if (static_cast<uint64_t>(info->off) + access_sz > stack_size) continue;

          if (info->align_req > 0) required_stack_align = std::max(required_stack_align, info->align_req);
          llvm::IRBuilder<> B(li);
          llvm::Value* gep =
              B.CreateInBoundsGEP(i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(ctx), info->off));
          auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
          if (auto* md = li->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
            new_li->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
          }
          li->replaceAllUsesWith(new_li);
          to_erase.push_back(li);
          ++promoted;
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          uint64_t access_sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          auto info = extract_stack_ptr_off(si->getPointerOperand());
          if (info && (!is_aligned_access_safe(*info, access_sz) || overlaps_unsafe_aligned(info->off, access_sz))) {
            skipped_unbounded.insert(si);
            continue;
          }
          if (info && info->align_req == 0 && info->off >= kEntryStackOff &&
              (!is_callee_shadow_space(info->off, access_sz) || overlaps_caller_frame(info->off, access_sz))) {
            llvm::IRBuilder<> B(si);
            llvm::Value* arg_ptr = emit_caller_stack_ptr(B, static_cast<uint64_t>(info->off - kEntryStackOff));
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), arg_ptr, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_si->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            to_erase.push_back(si);
            ++promoted;
            continue;
          }
          if (info && info->off >= 0 && static_cast<uint64_t>(info->off) + access_sz <= stack_size) {
            if (info->align_req > 0) required_stack_align = std::max(required_stack_align, info->align_req);
            llvm::IRBuilder<> B(si);
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca,
                                                   llvm::ConstantInt::get(llvm::Type::getInt64Ty(ctx), info->off));
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_si->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            to_erase.push_back(si);
            ++promoted;
            continue;
          }
          // Dynamic indexed local stack store: `inttoptr(add/sub(stack_base_off, dyn_idx))`
          // (e.g. `mov [rsp + rcx], al` inside XOR string-decryptor loops after __chkstk).
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(si->getPointerOperand())) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub)) {
              const bool is_sub = (bo->getOpcode() == llvm::Instruction::Sub);
              std::optional<OffInfo> base_info;
              llvm::Value* dyn_idx = nullptr;
              if (auto o0 = resolve_off(bo->getOperand(0));
                  o0 && o0->align_req == 0 && o0->off >= 0 && o0->off < kEntryStackOff) {
                base_info = o0;
                dyn_idx = bo->getOperand(1);
              } else if (!is_sub) {
                if (auto o1 = resolve_off(bo->getOperand(1));
                    o1 && o1->align_req == 0 && o1->off >= 0 && o1->off < kEntryStackOff) {
                  base_info = o1;
                  dyn_idx = bo->getOperand(0);
                }
              }
              if (base_info && dyn_idx) {
                if (unsafe_aligned_ranges.empty() &&
                    dyn_stack_offset_in_bounds(base_info->off, dyn_idx, is_sub, access_sz)) {
                  llvm::IRBuilder<> B(si);
                  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
                  llvm::Value* idx64 =
                      (arch == Arch::X86) ? B.CreateSExtOrTrunc(dyn_idx, i64_ty) : B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                  llvm::Value* full_off = is_sub ? B.CreateSub(llvm::ConstantInt::get(i64_ty, base_info->off), idx64)
                                                 : B.CreateAdd(llvm::ConstantInt::get(i64_ty, base_info->off), idx64);
                  llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca, full_off);
                  auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
                  if (auto* md = si->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
                    new_si->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
                  }
                  to_erase.push_back(si);
                  ++promoted;
                } else {
                  skipped_unbounded.insert(si);
                }
              }
            }
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          if (rmw->getPointerAddressSpace() != kTargetAS || rmw->isVolatile()) continue;
          llvm::IRBuilder<> B(rmw);
          const uint64_t access_sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
          llvm::Align eff_align(1);
          if (llvm::Value* dst_ptr = resolve_atomic_dst(B, rmw, rmw->getPointerOperand(), access_sz, eff_align)) {
            auto* new_rmw = B.CreateAtomicRMW(rmw->getOperation(), dst_ptr, rmw->getValOperand(), eff_align,
                                              rmw->getOrdering(), rmw->getSyncScopeID());
            if (auto* md = rmw->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_rmw->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            rmw->replaceAllUsesWith(new_rmw);
            to_erase.push_back(rmw);
            ++promoted;
          }
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
          if (cx->getPointerAddressSpace() != kTargetAS || cx->isVolatile()) continue;
          llvm::IRBuilder<> B(cx);
          const uint64_t access_sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
          llvm::Align eff_align(1);
          if (llvm::Value* dst_ptr = resolve_atomic_dst(B, cx, cx->getPointerOperand(), access_sz, eff_align)) {
            auto* new_cx =
                B.CreateAtomicCmpXchg(dst_ptr, cx->getCompareOperand(), cx->getNewValOperand(), eff_align,
                                      cx->getSuccessOrdering(), cx->getFailureOrdering(), cx->getSyncScopeID());
            if (auto* md = cx->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_cx->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            cx->replaceAllUsesWith(new_cx);
            to_erase.push_back(cx);
            ++promoted;
          }
        }
      }
    }

    for (auto* inst : to_erase)
      inst->eraseFromParent();

    auto may_reach_caller_frame = [&](llvm::Value* root) -> bool {
      std::unordered_set<llvm::Value*> seen;
      std::vector<llvm::Value*> work{root};
      while (!work.empty()) {
        llvm::Value* cur = work.back();
        work.pop_back();
        if (!cur || !seen.insert(cur).second) continue;
        if (auto o = resolve_off(cur)) {
          if (o->off >= kEntryStackOff) return true;
          continue;
        }
        if (auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
          work.push_back(ci->getOperand(0));
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
          work.push_back(bo->getOperand(0));
          work.push_back(bo->getOperand(1));
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
          work.push_back(sel->getTrueValue());
          work.push_back(sel->getFalseValue());
        } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
          for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            work.push_back(phi->getIncomingValue(i));
          }
        }
      }
      return false;
    };

    // Ensure any remaining dynamic `addrspace(1)` loads/stores provably derived from
    // `stack_alloca` within `[0, kEntryStackOff - access_sz]` on every path are rebound to
    // `addrspace(0)` without tainting caller frames or unbounded offsets.
    std::unordered_map<llvm::Value*, std::optional<llvm::ConstantRange>> range_memo;
    std::unordered_set<llvm::Value*> range_visiting;
    std::function<std::optional<llvm::ConstantRange>(llvm::Value*)> compute_stack_offset_range =
        [&](llvm::Value* cur) -> std::optional<llvm::ConstantRange> {
      if (!cur) return std::nullopt;
      if (auto it = range_memo.find(cur); it != range_memo.end()) return it->second;
      if (!range_visiting.insert(cur).second) return std::nullopt;

      std::optional<llvm::ConstantRange> res;
      if (auto o = resolve_off(cur)) {
        if (o->align_req == 0 && o->off >= 0 && static_cast<uint64_t>(o->off) < stack_size) {
          res = llvm::ConstantRange(llvm::APInt(64, static_cast<uint64_t>(o->off)));
        }
      } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
        auto opc = ci->getOpcode();
        if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
            ci->getOperand(0)->getType()->isIntegerTy() && ci->getOperand(0)->getType()->getIntegerBitWidth() >= 32) {
          res = compute_stack_offset_range(ci->getOperand(0));
        }
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur); bo && bo->getType()->isIntegerTy(ptr_bits)) {
        auto opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add) {
          llvm::Value* op0 = bo->getOperand(0);
          llvm::Value* op1 = bo->getOperand(1);
          auto r0 = compute_stack_offset_range(op0);
          auto r1 = compute_stack_offset_range(op1);
          if (r0 && !r1) {
            llvm::ConstantRange step = ir::compute_value_range64(op1, dl, arch, 8);
            if (!step.isEmptySet() && !step.isFullSet()) res = r0->add(step);
          } else if (r1 && !r0) {
            llvm::ConstantRange step = ir::compute_value_range64(op0, dl, arch, 8);
            if (!step.isEmptySet() && !step.isFullSet()) res = r1->add(step);
          }
        } else if (opc == llvm::Instruction::Sub) {
          auto r0 = compute_stack_offset_range(bo->getOperand(0));
          auto r1 = compute_stack_offset_range(bo->getOperand(1));
          if (r0 && !r1) {
            llvm::ConstantRange step = ir::compute_value_range64(bo->getOperand(1), dl, arch, 8);
            if (!step.isEmptySet() && !step.isFullSet()) res = r0->sub(step);
          }
        }
      } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
        auto rt = compute_stack_offset_range(sel->getTrueValue());
        auto rf = compute_stack_offset_range(sel->getFalseValue());
        if (rt && rf) res = rt->unionWith(*rf);
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
        if (phi->getNumIncomingValues() > 0) {
          llvm::ConstantRange acc(64, false);
          bool ok = true;
          for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            auto ri = compute_stack_offset_range(phi->getIncomingValue(i));
            if (!ri) {
              ok = false;
              break;
            }
            acc = acc.unionWith(*ri);
          }
          if (ok && !acc.isEmptySet()) res = acc;
        }
      }

      if (res && (res->isEmptySet() || res->isFullSet() || res->isWrappedSet() || res->getSignedMin().isNegative())) {
        res = std::nullopt;
      }
      range_visiting.erase(cur);
      range_memo[cur] = res;
      return res;
    };

    auto derives_from_stack = [&](llvm::Value* v, uint64_t access_sz) -> bool {
      if (!unsafe_aligned_ranges.empty() || !caller_frame_bytes.empty() || access_sz == 0 || access_sz > stack_size ||
          access_sz > static_cast<uint64_t>(kEntryStackOff)) {
        return false;
      }
      if (may_reach_caller_frame(v) || !ir::must_derive_from_alloca(v, stack_alloca, nullptr, dl)) {
        return false;
      }
      auto rng = compute_stack_offset_range(v);
      if (!rng) return false;
      uint64_t max_end = std::min<uint64_t>(stack_size, static_cast<uint64_t>(kEntryStackOff));
      return access_sz <= max_end && rng->getUnsignedMax().ule(max_end - access_sz);
    };
    auto* ptr0_ty = llvm::PointerType::get(ctx, 0);
    std::vector<llvm::Instruction*> cross_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
          if (li->isVolatile() || li->isAtomic() || skipped_unbounded.contains(li)) continue;
          uint64_t access_sz = dl.getTypeStoreSize(li->getType());
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0), access_sz)) {
            llvm::IRBuilder<> B(li);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            auto* new_li = B.CreateAlignedLoad(li->getType(), p0, li->getAlign(), false);
            if (auto* md = li->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_li->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            li->replaceAllUsesWith(new_li);
            cross_erase.push_back(li);
            ++promoted;
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && si->getPointerAddressSpace() == kTargetAS) {
          if (si->isVolatile() || si->isAtomic() || skipped_unbounded.contains(si)) continue;
          uint64_t access_sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(si->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0), access_sz)) {
            llvm::IRBuilder<> B(si);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), p0, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_si->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            cross_erase.push_back(si);
            ++promoted;
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && rmw->getPointerAddressSpace() == kTargetAS) {
          if (rmw->isVolatile() || skipped_unbounded.contains(rmw)) continue;
          uint64_t access_sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(rmw->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0), access_sz)) {
            llvm::IRBuilder<> B(rmw);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            required_stack_align = std::max(required_stack_align, rmw->getAlign().value());
            auto* new_rmw = B.CreateAtomicRMW(rmw->getOperation(), p0, rmw->getValOperand(), rmw->getAlign(),
                                              rmw->getOrdering(), rmw->getSyncScopeID());
            if (auto* md = rmw->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_rmw->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            rmw->replaceAllUsesWith(new_rmw);
            cross_erase.push_back(rmw);
            ++promoted;
          }
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && cx->getPointerAddressSpace() == kTargetAS) {
          if (cx->isVolatile() || skipped_unbounded.contains(cx)) continue;
          uint64_t access_sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cx->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0), access_sz)) {
            llvm::IRBuilder<> B(cx);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            required_stack_align = std::max(required_stack_align, cx->getAlign().value());
            auto* new_cx =
                B.CreateAtomicCmpXchg(p0, cx->getCompareOperand(), cx->getNewValOperand(), cx->getAlign(),
                                      cx->getSuccessOrdering(), cx->getFailureOrdering(), cx->getSyncScopeID());
            if (auto* md = cx->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_cx->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            cx->replaceAllUsesWith(new_cx);
            cross_erase.push_back(cx);
            ++promoted;
          }
        }
      }
    }
    for (auto* inst : cross_erase) {
      inst->eraseFromParent();
    }
    if (required_stack_align > stack_alloca->getAlign().value()) {
      stack_alloca->setAlignment(llvm::Align(required_stack_align));
    }
  }
  return promoted;
}

uint32_t promote_memory_arena(llvm::Module& mod, Arch arch, VA base_va, uint32_t size, const std::string& alloca_name,
                              bool zero_init, bool assume_isolated) {
  if (size == 0) return 0;
  uint32_t promoted = 0;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  const unsigned ptr_bits = arch_ptr_size(arch) * 8;
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);

  for (auto& F : mod) {
    if (F.isDeclaration()) continue;

    llvm::AllocaInst* arena_alloca = nullptr;
    for (auto& I : F.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getName() == alloca_name) {
          if (dl.getTypeAllocSize(ai->getAllocatedType()) >= size) {
            arena_alloca = ai;
          }
          break;
        }
      }
    }
    auto get_or_create_arena_alloca = [&]() -> llvm::AllocaInst* {
      if (arena_alloca) return arena_alloca;
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().begin());
      auto* arr_ty = llvm::ArrayType::get(i8_ty, size);
      arena_alloca = eb.CreateAlloca(arr_ty, nullptr, alloca_name);
      arena_alloca->setAlignment(llvm::Align(16));
      if (zero_init) {
        auto ins_pt = F.getEntryBlock().getFirstInsertionPt();
        while (ins_pt != F.getEntryBlock().end() && llvm::isa<llvm::AllocaInst>(&*ins_pt)) {
          ++ins_pt;
        }
        llvm::IRBuilder<> init_b(&F.getEntryBlock(), ins_pt);
        init_b.CreateMemSet(arena_alloca, llvm::ConstantInt::get(i8_ty, 0), size, llvm::Align(16));
      }
      return arena_alloca;
    };

    auto mask_va = [&](uint64_t v) -> uint64_t {
      return (arch == Arch::X86) ? (v & static_cast<uint64_t>(~uint32_t{0})) : v;
    };
    const uint64_t base_masked = mask_va(base_va);

    auto compute_addr_rel_range = [&](llvm::Value* int_v, int64_t extra_const, uint64_t shift_base_va,
                                      llvm::ConstantRange& out_rel) -> bool {
      if (!int_v || !int_v->getType()->isIntegerTy()) return false;
      unsigned bw = int_v->getType()->getIntegerBitWidth();
      if (bw == 0 || bw > 64) return false;
      llvm::ConstantRange r = ir::compute_value_range_native(int_v, dl, 12);
      if (r.isEmptySet() || r.isFullSet()) return false;
      if (bw < ptr_bits) r = r.zeroExtend(ptr_bits);
      else if (bw > ptr_bits) r = r.truncate(ptr_bits);
      if (extra_const != 0) {
        r = r.add(llvm::ConstantRange(llvm::APInt(ptr_bits, static_cast<uint64_t>(extra_const))));
      }
      out_rel = r.sub(llvm::ConstantRange(llvm::APInt(ptr_bits, mask_va(shift_base_va))));
      return !out_rel.isEmptySet() && !out_rel.isFullSet() && !out_rel.isWrappedSet();
    };

    auto match_arena_int = [&](llvm::Value* int_v, int64_t extra_const, uint64_t access_sz,
                               llvm::IRBuilder<>* B) -> llvm::Value* {
      if (!int_v || !int_v->getType()->isIntegerTy() || access_sz == 0 || access_sz > size) return nullptr;
      unsigned bw = int_v->getType()->getIntegerBitWidth();
      if (bw == 0 || bw > 64) return nullptr;

      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(int_v)) {
        uint64_t raw = ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
        uint64_t va = mask_va(raw + static_cast<uint64_t>(extra_const));
        if (va >= base_masked && (va - base_masked) <= size - access_sz) {
          return llvm::ConstantInt::get(i64_ty, va - base_masked);
        }
        return nullptr;
      }

      llvm::ConstantRange rel_r(ptr_bits, false);
      if (!compute_addr_rel_range(int_v, extra_const, base_va, rel_r)) return nullptr;
      if (rel_r.getUnsignedMax().ugt(size - access_sz)) return nullptr;

      if (!B) return int_v;  // Dry-run probe: do not emit IR
      llvm::Value* eff_int = (bw == ptr_bits) ? int_v : B->CreateZExtOrTrunc(int_v, iptr_ty);
      uint64_t eff_base = mask_va(base_masked - static_cast<uint64_t>(extra_const));
      llvm::Value* rel_ptr =
          (eff_base == 0) ? eff_int : B->CreateSub(eff_int, llvm::ConstantInt::get(iptr_ty, eff_base));
      return (rel_ptr->getType() == i64_ty) ? rel_ptr : B->CreateZExt(rel_ptr, i64_ty);
    };

    auto may_alias_int = [&](llvm::Value* int_v, int64_t extra_const, uint64_t access_sz) -> bool {
      if (!int_v || access_sz == 0) return true;
      uint64_t span = 0;
      if (__builtin_add_overflow(static_cast<uint64_t>(size), access_sz - 1, &span)) return true;
      if (ptr_bits == 32 && span >= (1ULL << 32)) return true;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(int_v); ci && ci->getValue().getActiveBits() <= 64) {
        uint64_t raw = ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
        uint64_t va = mask_va(raw + static_cast<uint64_t>(extra_const));
        uint64_t lo_base = mask_va(base_masked - (access_sz - 1));
        uint64_t dist = mask_va(va - lo_base);
        return dist < span;
      }
      llvm::ConstantRange shifted(ptr_bits, false);
      if (!compute_addr_rel_range(int_v, extra_const, base_va - (access_sz - 1), shifted)) return true;
      return !shifted.getUnsignedMin().uge(span);
    };

    auto may_alias_ptr = [&](llvm::Value* ptr_op, uint64_t access_sz) -> bool {
      int64_t extra_const = 0;
      llvm::Value* int_v = ir::unwrap_target_int_offset(ptr_op, dl, extra_const);
      return may_alias_int(int_v, extra_const, access_sz);
    };

    auto match_arena_offset = [&](llvm::Value* ptr_op, uint64_t access_sz, llvm::IRBuilder<>& B) -> llvm::Value* {
      int64_t extra_const = 0;
      llvm::Value* int_v = ir::unwrap_target_int_offset(ptr_op, dl, extra_const);
      return match_arena_int(int_v, extra_const, access_sz, &B);
    };

    struct SelectPtrSplit {
      llvm::WeakTrackingVH cond;
      llvm::WeakTrackingVH t_int;
      int64_t t_extra = 0;
      bool t_in = false;
      llvm::WeakTrackingVH f_int;
      int64_t f_extra = 0;
      bool f_in = false;
    };

    auto match_select_ptr = [&](llvm::Value* ptr_op, uint64_t sz, SelectPtrSplit& out) -> bool {
      int64_t extra_const = 0;
      llvm::Value* int_v = ir::unwrap_target_int_offset(ptr_op, dl, extra_const);
      if (auto* sel = llvm::dyn_cast_or_null<llvm::SelectInst>(int_v);
          sel && sel->getCondition()->getType()->isIntegerTy(1)) {
        bool t_in = match_arena_int(sel->getTrueValue(), extra_const, sz, nullptr) != nullptr;
        bool f_in = match_arena_int(sel->getFalseValue(), extra_const, sz, nullptr) != nullptr;
        if (t_in || f_in) {
          out = SelectPtrSplit{sel->getCondition(),  sel->getTrueValue(), extra_const, t_in,
                               sel->getFalseValue(), extra_const,         f_in};
          return true;
        }
      }
      llvm::APInt outer_extra_ap(ptr_bits, 0);
      llvm::Value* cur = ptr_op;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        llvm::APInt ap = ir::gep_offset_apint(dl, gep);
        if (!gep->accumulateConstantOffset(dl, ap)) return false;
        outer_extra_ap += ap.sextOrTrunc(ptr_bits);
        cur = gep->getPointerOperand();
      }
      if (auto* psel = llvm::dyn_cast<llvm::SelectInst>(cur); psel && psel->getCondition()->getType()->isIntegerTy(1)) {
        int64_t te = 0;
        int64_t fe = 0;
        llvm::Value* ti = ir::unwrap_target_int_offset(psel->getTrueValue(), dl, te);
        llvm::Value* fi = ir::unwrap_target_int_offset(psel->getFalseValue(), dl, fe);
        if (ti && fi) {
          te = (llvm::APInt(ptr_bits, static_cast<uint64_t>(te), /*isSigned=*/true) + outer_extra_ap).getSExtValue();
          fe = (llvm::APInt(ptr_bits, static_cast<uint64_t>(fe), /*isSigned=*/true) + outer_extra_ap).getSExtValue();
          bool t_in = match_arena_int(ti, te, sz, nullptr) != nullptr;
          bool f_in = match_arena_int(fi, fe, sz, nullptr) != nullptr;
          if (t_in || f_in) {
            out = SelectPtrSplit{psel->getCondition(), ti, te, t_in, fi, fe, f_in};
            return true;
          }
        }
      }
      return false;
    };

    // Phase 1: Dry-run classification of all candidate accesses before mutating IR.
    std::vector<llvm::LoadInst*> loads_to_promote;
    std::vector<llvm::StoreInst*> stores_to_promote;
    std::vector<std::pair<llvm::LoadInst*, SelectPtrSplit>> select_loads_to_split;
    std::vector<std::pair<llvm::StoreInst*, SelectPtrSplit>> select_stores_to_split;
    std::unordered_set<const llvm::Instruction*> handled_mem;

    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic()) continue;
          uint64_t sz = dl.getTypeStoreSize(li->getType());
          int64_t extra_const = 0;
          llvm::Value* int_v = ir::unwrap_target_int_offset(li->getPointerOperand(), dl, extra_const);
          if (match_arena_int(int_v, extra_const, sz, nullptr) != nullptr) {
            loads_to_promote.push_back(li);
            handled_mem.insert(li);
          } else {
            SelectPtrSplit sp;
            if (match_select_ptr(li->getPointerOperand(), sz, sp)) {
              select_loads_to_split.emplace_back(li, sp);
              handled_mem.insert(li);
            }
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          int64_t extra_const = 0;
          llvm::Value* int_v = ir::unwrap_target_int_offset(si->getPointerOperand(), dl, extra_const);
          if (match_arena_int(int_v, extra_const, sz, nullptr) != nullptr) {
            stores_to_promote.push_back(si);
            handled_mem.insert(si);
          } else {
            SelectPtrSplit sp;
            if (match_select_ptr(si->getPointerOperand(), sz, sp)) {
              select_stores_to_split.emplace_back(si, sp);
              handled_mem.insert(si);
            }
          }
        }
      }
    }

    if (loads_to_promote.empty() && stores_to_promote.empty() && select_loads_to_split.empty() &&
        select_stores_to_split.empty()) {
      continue;
    }

    // Check fail-closed alias safety when `!assume_isolated`.
    if (!assume_isolated) {
      bool existing_alloca_has_write = false;
      if (arena_alloca) {
        std::unordered_set<const llvm::Value*> seen_a{arena_alloca};
        std::vector<const llvm::Value*> work_a{arena_alloca};
        while (!work_a.empty() && !existing_alloca_has_write) {
          const llvm::Value* cur = work_a.back();
          work_a.pop_back();
          for (const llvm::User* u : cur->users()) {
            if (llvm::isa<llvm::GEPOperator>(u) || llvm::isa<llvm::BitCastInst>(u)) {
              if (seen_a.insert(u).second) work_a.push_back(u);
            } else if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(u)) {
              if (ld->getPointerOperand() != cur) existing_alloca_has_write = true;
            } else if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u)) {
              if (ii->isLifetimeStartOrEnd()) continue;
              if (const auto* msi = llvm::dyn_cast<llvm::MemSetInst>(ii);
                  msi && msi->getRawDest() == arena_alloca && msi->getParent() == &F.getEntryBlock()) {
                if (const auto* vci = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue()); vci && vci->isZero()) {
                  if (const auto* lci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
                      lci && lci->getBitWidth() <= 64 && lci->getZExtValue() == size) {
                    continue;
                  }
                }
              }
              existing_alloca_has_write = true;
            } else {
              existing_alloca_has_write = true;
            }
          }
        }
      }

      const bool has_arena_write =
          existing_alloca_has_write || !stores_to_promote.empty() || !select_stores_to_split.empty();
      bool abort_func = false;

      for (const auto& [li, sp] : select_loads_to_split) {
        uint64_t sz = dl.getTypeStoreSize(li->getType());
        if (has_arena_write && ((!sp.t_in && may_alias_int(sp.t_int, sp.t_extra, sz)) ||
                                (!sp.f_in && may_alias_int(sp.f_int, sp.f_extra, sz)))) {
          abort_func = true;
          break;
        }
      }
      for (const auto& [si, sp] : select_stores_to_split) {
        if (abort_func) break;
        uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
        if ((!sp.t_in && may_alias_int(sp.t_int, sp.t_extra, sz)) ||
            (!sp.f_in && may_alias_int(sp.f_int, sp.f_extra, sz))) {
          abort_func = true;
          break;
        }
      }

      for (auto& BB : F) {
        if (abort_func) break;
        for (auto& I : BB) {
          if (handled_mem.contains(&I)) continue;
          if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            if (li->getPointerAddressSpace() == kTargetAS && (li->isVolatile() || li->isAtomic() || has_arena_write) &&
                may_alias_ptr(li->getPointerOperand(), dl.getTypeStoreSize(li->getType()))) {
              abort_func = true;
              break;
            }
          } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
            if (si->getPointerAddressSpace() == kTargetAS &&
                may_alias_ptr(si->getPointerOperand(), dl.getTypeStoreSize(si->getValueOperand()->getType()))) {
              abort_func = true;
              break;
            }
          } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
            if (rmw->getPointerAddressSpace() == kTargetAS &&
                may_alias_ptr(rmw->getPointerOperand(), dl.getTypeStoreSize(rmw->getValOperand()->getType()))) {
              abort_func = true;
              break;
            }
          } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
            if (cx->getPointerAddressSpace() == kTargetAS &&
                may_alias_ptr(cx->getPointerOperand(), dl.getTypeStoreSize(cx->getNewValOperand()->getType()))) {
              abort_func = true;
              break;
            }
          } else if (auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(&I)) {
            bool dest_as1 = (mi->getDestAddressSpace() == kTargetAS);
            bool src_as1 = false;
            if (auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(mi)) {
              src_as1 = (mti->getSourceAddressSpace() == kTargetAS);
            }
            if (dest_as1 || (src_as1 && has_arena_write)) {
              abort_func = true;
              break;
            }
          } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
            if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
              if (ii->isLifetimeStartOrEnd()) continue;
            }
            if (auto* cf = cb->getCalledFunction(); cf && cf->getName() == intrinsics::kSymKeepArena) continue;
            if (auto* cf = cb->getCalledFunction();
                cf && cf->getName() == intrinsics::kClobberRange && cb->arg_size() >= 1) {
              llvm::Value* base = cb->getArgOperand(0)->stripPointerCasts();
              while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base))
                base = gep->getPointerOperand()->stripPointerCasts();
              if (llvm::isa<llvm::AllocaInst>(base) && base != arena_alloca) continue;
              abort_func = true;
              break;
            }
            if (!cb->doesNotAccessMemory() && !cb->onlyAccessesInaccessibleMemory() &&
                (!cb->onlyReadsMemory() || has_arena_write)) {
              abort_func = true;
              break;
            }
          }
        }
      }

      if (abort_func) continue;
    }

    // Phase 2: Execute validated promotions & select splits.
    for (llvm::LoadInst* li : loads_to_promote) {
      uint64_t sz = dl.getTypeStoreSize(li->getType());
      llvm::IRBuilder<> B(li);
      llvm::Value* rel_off = match_arena_offset(li->getPointerOperand(), sz, B);
      if (!rel_off) continue;
      llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, get_or_create_arena_alloca(), rel_off);
      auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
      li->replaceAllUsesWith(new_li);
      li->eraseFromParent();
      ++promoted;
    }
    for (llvm::StoreInst* si : stores_to_promote) {
      uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
      llvm::IRBuilder<> B(si);
      llvm::Value* rel_off = match_arena_offset(si->getPointerOperand(), sz, B);
      if (!rel_off) continue;
      llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, get_or_create_arena_alloca(), rel_off);
      B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
      si->eraseFromParent();
      ++promoted;
    }

    // Split mixed/predicated `select` loads so in-arena arms use `addrspace(0)` (unlocking SROA)
    // while out-of-arena arms stay in `addrspace(1)`.
    for (auto& [li, sp] : select_loads_to_split) {
      llvm::Value* cond = sp.cond;
      llvm::Value* t_int = sp.t_int;
      llvm::Value* f_int = sp.f_int;
      if (!cond || !t_int || !f_int) continue;
      uint64_t sz = dl.getTypeStoreSize(li->getType());
      llvm::BasicBlock* orig_bb = li->getParent();
      llvm::BasicBlock* merge_bb = orig_bb->splitBasicBlock(li, orig_bb->getName() + ".asel.merge");
      llvm::BasicBlock* t_bb = llvm::BasicBlock::Create(ctx, "asel.t", &F, merge_bb);
      llvm::BasicBlock* f_bb = llvm::BasicBlock::Create(ctx, "asel.f", &F, merge_bb);
      orig_bb->getTerminator()->eraseFromParent();
      llvm::IRBuilder<> ob(orig_bb);
      ob.CreateCondBr(cond, t_bb, f_bb);

      auto emit_arm = [&](llvm::BasicBlock* arm_bb, llvm::Value* arm_int, int64_t arm_extra) -> llvm::Value* {
        llvm::IRBuilder<> ab(arm_bb);
        llvm::Value* loaded = nullptr;
        if (llvm::Value* rel_off = match_arena_int(arm_int, arm_extra, sz, &ab)) {
          llvm::Value* gep = ab.CreateInBoundsGEP(i8_ty, get_or_create_arena_alloca(), rel_off);
          loaded = ab.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
        } else {
          llvm::Value* addr = (arm_int->getType() == iptr_ty) ? arm_int : ab.CreateZExtOrTrunc(arm_int, iptr_ty);
          if (arm_extra != 0) {
            addr = ab.CreateAdd(addr, llvm::ConstantInt::get(iptr_ty, static_cast<uint64_t>(arm_extra)));
          }
          llvm::Value* ptr = ab.CreateIntToPtr(addr, llvm::PointerType::get(ctx, kTargetAS));
          loaded = ab.CreateAlignedLoad(li->getType(), ptr, li->getAlign(), false);
        }
        ab.CreateBr(merge_bb);
        return loaded;
      };

      llvm::Value* t_val = emit_arm(t_bb, t_int, sp.t_extra);
      llvm::Value* f_val = emit_arm(f_bb, f_int, sp.f_extra);
      llvm::IRBuilder<> mb(li);
      llvm::PHINode* phi = mb.CreatePHI(li->getType(), 2, "asel.val");
      phi->addIncoming(t_val, t_bb);
      phi->addIncoming(f_val, f_bb);
      li->replaceAllUsesWith(phi);
      li->eraseFromParent();
      ++promoted;
    }

    // Split mixed/predicated `select` stores symmetrically so in-arena arms emit constant
    // `addrspace(0)` GEPs (avoiding arena escape via `ptrtoint` or dynamic GEPs).
    for (auto& [si, sp] : select_stores_to_split) {
      llvm::Value* cond = sp.cond;
      llvm::Value* t_int = sp.t_int;
      llvm::Value* f_int = sp.f_int;
      if (!cond || !t_int || !f_int) continue;
      uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
      llvm::BasicBlock* orig_bb = si->getParent();
      llvm::BasicBlock* merge_bb = orig_bb->splitBasicBlock(si, orig_bb->getName() + ".assel.merge");
      llvm::BasicBlock* t_bb = llvm::BasicBlock::Create(ctx, "assel.t", &F, merge_bb);
      llvm::BasicBlock* f_bb = llvm::BasicBlock::Create(ctx, "assel.f", &F, merge_bb);
      orig_bb->getTerminator()->eraseFromParent();
      llvm::IRBuilder<> ob(orig_bb);
      ob.CreateCondBr(cond, t_bb, f_bb);

      auto emit_store_arm = [&](llvm::BasicBlock* arm_bb, llvm::Value* arm_int, int64_t arm_extra) {
        llvm::IRBuilder<> ab(arm_bb);
        if (llvm::Value* rel_off = match_arena_int(arm_int, arm_extra, sz, &ab)) {
          llvm::Value* gep = ab.CreateInBoundsGEP(i8_ty, get_or_create_arena_alloca(), rel_off);
          ab.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
        } else {
          llvm::Value* addr = (arm_int->getType() == iptr_ty) ? arm_int : ab.CreateZExtOrTrunc(arm_int, iptr_ty);
          if (arm_extra != 0) {
            addr = ab.CreateAdd(addr, llvm::ConstantInt::get(iptr_ty, static_cast<uint64_t>(arm_extra)));
          }
          llvm::Value* ptr = ab.CreateIntToPtr(addr, llvm::PointerType::get(ctx, kTargetAS));
          ab.CreateAlignedStore(si->getValueOperand(), ptr, si->getAlign(), false);
        }
        ab.CreateBr(merge_bb);
      };

      emit_store_arm(t_bb, t_int, sp.t_extra);
      emit_store_arm(f_bb, f_int, sp.f_extra);
      si->eraseFromParent();
      ++promoted;
    }
  }
  return promoted;
}

namespace {

struct ByteVal {
  bool is_const = false;
  uint8_t cbyte = 0;
  llvm::Value* src = nullptr;
  uint8_t src_byte = 0;
  int16_t src_lane = -1;
  uint8_t load_src_bytes = 0;
};

bool byte_val_eq(const ByteVal& a, const ByteVal& b) {
  return a.is_const == b.is_const && a.cbyte == b.cbyte && a.src == b.src && a.src_byte == b.src_byte &&
         a.src_lane == b.src_lane && a.load_src_bytes == b.load_src_bytes;
}

unsigned byte_width_of(llvm::Type* t) {
  if (auto* it = llvm::dyn_cast<llvm::IntegerType>(t)) {
    if ((it->getBitWidth() % 8) == 0 && it->getBitWidth() > 0 && it->getBitWidth() <= 128) {
      return it->getBitWidth() / 8;
    }
  } else if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
    if (auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType())) {
      unsigned tot = et->getBitWidth() * vt->getNumElements();
      if ((et->getBitWidth() % 8) == 0 && tot > 0 && tot <= 128) return tot / 8;
    }
  }
  return 0;
}

unsigned exact_int_store_bytes(llvm::Type* t, const llvm::DataLayout& dl) {
  auto* it = llvm::dyn_cast_or_null<llvm::IntegerType>(t);
  if (!it) return 0;
  const unsigned bw = it->getBitWidth();
  if (bw != 8 && bw != 16 && bw != 32 && bw != 64 && bw != 128) return 0;
  const llvm::TypeSize tsz = dl.getTypeStoreSize(it);
  if (tsz.isScalable() || tsz.getFixedValue() != bw / 8) return 0;
  return bw / 8;
}

void write_val_bytes(std::map<int64_t, ByteVal>& bmap, int64_t off, llvm::Value* val, unsigned w,
                     size_t max_tracked_bytes, uint8_t load_src_bytes = 0) {
  if (load_src_bytes > 0) {
    if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(val->getType())) {
      unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
      unsigned elem_bytes = w / num_elems;
      for (unsigned e = 0; e < num_elems; ++e) {
        for (unsigned b = 0; b < elem_bytes; ++b) {
          bmap[off + static_cast<int64_t>(e * elem_bytes + b)] =
              ByteVal{false, 0, val, static_cast<uint8_t>(b), static_cast<int16_t>(e), load_src_bytes};
        }
      }
    } else {
      for (unsigned k = 0; k < w; ++k) {
        bmap[off + static_cast<int64_t>(k)] = ByteVal{false, 0, val, static_cast<uint8_t>(k), -1, load_src_bytes};
      }
    }
  } else if (llvm::isa<llvm::ConstantAggregateZero>(val)) {
    for (unsigned k = 0; k < w; ++k) {
      bmap[off + static_cast<int64_t>(k)] = ByteVal{true, 0, nullptr, 0, -1, 0};
    }
  } else if (auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(val)) {
    unsigned num_elems = cdv->getNumElements();
    unsigned elem_bytes = w / num_elems;
    for (unsigned e = 0; e < num_elems; ++e) {
      llvm::APInt ev = cdv->getElementAsAPInt(e);
      for (unsigned b = 0; b < elem_bytes; ++b) {
        uint8_t byte_v = static_cast<uint8_t>(ev.lshr(b * 8).trunc(8).getZExtValue());
        bmap[off + static_cast<int64_t>(e * elem_bytes + b)] = ByteVal{true, byte_v, nullptr, 0, -1, 0};
      }
    }
  } else if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(val->getType())) {
    unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
    unsigned elem_bytes = w / num_elems;
    for (unsigned e = 0; e < num_elems; ++e) {
      for (unsigned b = 0; b < elem_bytes; ++b) {
        bmap[off + static_cast<int64_t>(e * elem_bytes + b)] =
            ByteVal{false, 0, val, static_cast<uint8_t>(b), static_cast<int16_t>(e), 0};
      }
    }
  } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(val)) {
    const llvm::APInt& cv = ci->getValue();
    for (unsigned k = 0; k < w; ++k) {
      uint8_t byte_v = static_cast<uint8_t>(cv.lshr(k * 8).trunc(8).getZExtValue());
      bmap[off + static_cast<int64_t>(k)] = ByteVal{true, byte_v, nullptr, 0, -1, 0};
    }
  } else {
    for (unsigned k = 0; k < w; ++k) {
      bmap[off + static_cast<int64_t>(k)] = ByteVal{false, 0, val, static_cast<uint8_t>(k), -1, 0};
    }
  }
  if (bmap.size() > max_tracked_bytes) bmap.clear();
}

void fill_val_byte_array(llvm::Value* val, unsigned w, std::array<ByteVal, 16>& out_bytes, uint8_t load_src_bytes = 0) {
  if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(val->getType())) {
    unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
    unsigned elem_bytes = w / num_elems;
    for (unsigned e = 0; e < num_elems; ++e) {
      for (unsigned b = 0; b < elem_bytes; ++b) {
        out_bytes[e * elem_bytes + b] =
            ByteVal{false, 0, val, static_cast<uint8_t>(b), static_cast<int16_t>(e), load_src_bytes};
      }
    }
  } else {
    for (unsigned k = 0; k < w; ++k) {
      out_bytes[k] = ByteVal{false, 0, val, static_cast<uint8_t>(k), -1, load_src_bytes};
    }
  }
}

// A byte originating from a wide load unit (`load_src_bytes > 1`) can only be reused inside a
// scalar read that consumes the entire contiguous `load_src_bytes` unit intact. Slicing or mixing
// partial wide-load bytes after a partial overwrite would amplify poison from overwritten/unread
// sibling bytes.
bool bytes_safe_for_scalar_read(const std::array<ByteVal, 16>& bytes, unsigned start_byte, unsigned num_bytes) {
  unsigned k = 0;
  while (k < num_bytes) {
    const ByteVal& cur = bytes[start_byte + k];
    if (cur.load_src_bytes <= 1) {
      ++k;
      continue;
    }
    const unsigned unit = cur.load_src_bytes;
    if (cur.is_const || cur.src == nullptr || cur.src_byte != 0 || k + unit > num_bytes) return false;
    for (unsigned j = 0; j < unit; ++j) {
      const ByteVal& bj = bytes[start_byte + k + j];
      if (bj.is_const || bj.src != cur.src || bj.src_lane != cur.src_lane || bj.load_src_bytes != unit ||
          bj.src_byte != j) {
        return false;
      }
    }
    k += unit;
  }
  return true;
}

bool bytes_safe_for_type_read(const std::array<ByteVal, 16>& bytes, llvm::Type* ty, unsigned w) {
  if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    const unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
    const unsigned elem_bytes = w / num_elems;
    for (unsigned e = 0; e < num_elems; ++e) {
      if (!bytes_safe_for_scalar_read(bytes, e * elem_bytes, elem_bytes)) return false;
    }
    return true;
  }
  return bytes_safe_for_scalar_read(bytes, 0, w);
}

bool load_has_poison_generating_metadata(const llvm::LoadInst* li) {
  llvm::SmallVector<std::pair<unsigned, llvm::MDNode*>, 4> mds;
  li->getAllMetadata(mds);
  const unsigned va_kind = li->getContext().getMDKindID(intrinsics::kMdVa);
  for (const auto& [kind, node] : mds) {
    (void)node;
    if (kind == llvm::LLVMContext::MD_dbg || kind == va_kind) continue;
    return true;
  }
  return false;
}

bool read_known_bytes_from_map(const std::map<int64_t, ByteVal>& bmap, int64_t off, unsigned w,
                               std::array<ByteVal, 16>& out_bytes, bool allow_negative) {
  if (w == 0 || w > 16) return false;
  if (!allow_negative && off < 0) return false;
  if (off > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(w)) return false;
  for (unsigned k = 0; k < w; ++k) {
    auto bit = bmap.find(off + static_cast<int64_t>(k));
    if (bit == bmap.end()) return false;
    out_bytes[k] = bit->second;
  }
  return true;
}

llvm::Value* reconstruct_int_from_bytes(llvm::LLVMContext& ctx, llvm::IRBuilder<>& ir,
                                        const std::array<ByteVal, 16>& bytes, unsigned start_byte, unsigned num_bytes) {
  unsigned bits = num_bytes * 8;
  auto* dst_ty = llvm::Type::getIntNTy(ctx, bits);
  llvm::APInt const_acc(bits, 0);
  llvm::Value* dyn_acc = nullptr;
  unsigned k = 0;
  while (k < num_bytes) {
    const ByteVal& cur_b = bytes[start_byte + k];
    if (cur_b.is_const) {
      const_acc |= llvm::APInt(bits, cur_b.cbyte).shl(k * 8);
      ++k;
      continue;
    }
    llvm::Value* src = cur_b.src;
    int16_t src_lane = cur_b.src_lane;
    unsigned src_start = cur_b.src_byte;
    unsigned run = 1;
    while (k + run < num_bytes && !bytes[start_byte + k + run].is_const && bytes[start_byte + k + run].src == src &&
           bytes[start_byte + k + run].src_lane == src_lane &&
           bytes[start_byte + k + run].src_byte == src_start + run) {
      ++run;
    }
    // Extract vector lanes via extractelement rather than bitcasting the whole vector,
    // because whole-vector bitcast becomes poison if any sibling lane is poison.
    llvm::Value* piece = (src_lane >= 0) ? ir.CreateExtractElement(src, static_cast<uint64_t>(src_lane)) : src;
    if (src_start > 0) {
      piece = ir.CreateLShr(piece, llvm::ConstantInt::get(piece->getType(), src_start * 8));
    }
    auto* run_ty = llvm::Type::getIntNTy(ctx, run * 8);
    if (piece->getType() != run_ty) {
      piece = ir.CreateTrunc(piece, run_ty);
    }
    if (piece->getType() != dst_ty) {
      piece = ir.CreateZExt(piece, dst_ty);
    }
    if (k > 0) {
      piece = ir.CreateShl(piece, llvm::ConstantInt::get(dst_ty, k * 8));
    }
    dyn_acc = dyn_acc ? ir.CreateOr(dyn_acc, piece) : piece;
    k += run;
  }
  if (!dyn_acc) {
    return llvm::ConstantInt::get(ctx, const_acc);
  }
  if (!const_acc.isZero()) {
    return ir.CreateOr(dyn_acc, llvm::ConstantInt::get(ctx, const_acc));
  }
  return dyn_acc;
}

struct SymbolicAs1Ptr {
  llvm::Value* base = nullptr;
  int64_t offset = 0;
  uint64_t align_mask = 0;
};

/// Decomposes an `addrspace(1)` pointer into `{base, offset, align_mask}` by peeling constant-offset
/// GEPs, bitcasts, `inttoptr`, `add`/`sub`/disjoint `or` by constants, full-width `ptrtoint` on
/// `addrspace(1)`, and optional trailing alignment `and X, -A` (`A` power of 2 in `[2, 64]`).
/// Rejects constant addresses, `undef`/`poison`, and offsets outside `[-2^29, 2^29]` so disjoint
/// ranges `[off1, off1+w1)` and `[off2, off2+w2)` (`w <= 16`) can never wrap modulo `2^32` or `2^64`.
std::optional<SymbolicAs1Ptr> decompose_symbolic_as1_ptr(llvm::Value* ptr, const llvm::DataLayout& dl, Arch arch) {
  if (!ptr || !ptr->getType()->isPointerTy() || ptr->getType()->getPointerAddressSpace() != kTargetAS) {
    return std::nullopt;
  }
  if (!dl.isLittleEndian()) return std::nullopt;
  const unsigned ptr_bits = (arch == Arch::X86) ? 32u : 64u;
  if (dl.getPointerSizeInBits(kTargetAS) != ptr_bits || dl.getIndexSizeInBits(kTargetAS) != ptr_bits) {
    return std::nullopt;
  }

  llvm::APInt acc(ptr_bits, 0);
  llvm::Value* cur = ptr;
  constexpr unsigned kMaxDepth = 16;

  for (unsigned depth = 0; depth < kMaxDepth && cur; ++depth) {
    if (cur->getType()->isPointerTy()) {
      if (cur->getType()->getPointerAddressSpace() != kTargetAS) break;
      if (auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
        cur = bc->getOperand(0);
        continue;
      }
      if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
        if (asc->getSrcAddressSpace() == kTargetAS && asc->getDestAddressSpace() == kTargetAS) {
          cur = asc->getOperand(0);
          continue;
        }
        break;
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        if (gep->getPointerAddressSpace() != kTargetAS ||
            dl.getIndexSizeInBits(gep->getPointerAddressSpace()) != ptr_bits) {
          break;
        }
        llvm::APInt gap = ir::gep_offset_apint(dl, gep);
        if (!gep->accumulateConstantOffset(dl, gap)) break;
        acc += gap.sextOrTrunc(ptr_bits);
        cur = gep->getPointerOperand();
        continue;
      }
      if (llvm::Value* int_op = ir::unwrap_inttoptr_operand(cur)) {
        if (int_op->getType()->isIntegerTy(ptr_bits)) {
          cur = int_op;
          continue;
        }
      }
      break;
    }

    if (cur->getType()->isIntegerTy(ptr_bits)) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
        const unsigned opc = bo->getOpcode();
        const bool is_add_like =
            (opc == llvm::Instruction::Add) ||
            (opc == llvm::Instruction::Or && (llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint() ||
                                              llvm::haveNoCommonBitsSet(bo->getOperand(0), bo->getOperand(1), dl)));
        if (is_add_like) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            acc += ci->getValue();
            cur = bo->getOperand(0);
            continue;
          }
          if (auto* ci0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            acc += ci0->getValue();
            cur = bo->getOperand(1);
            continue;
          }
        } else if (opc == llvm::Instruction::Sub) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            acc -= ci->getValue();
            cur = bo->getOperand(0);
            continue;
          }
        }
      } else if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
        if (ir::is_full_width_ptrtoint(pti, dl) && pti->getPointerAddressSpace() == kTargetAS) {
          cur = pti->getPointerOperand();
          continue;
        }
      }
    }
    break;
  }

  uint64_t align_mask = 0;
  if (auto* bo = llvm::dyn_cast_or_null<llvm::BinaryOperator>(cur);
      bo && bo->getOpcode() == llvm::Instruction::And && bo->getType()->isIntegerTy(ptr_bits)) {
    auto match_align = [&](llvm::Value* base_v, llvm::Value* mask_v) -> bool {
      auto* ci = llvm::dyn_cast<llvm::ConstantInt>(mask_v);
      if (!ci || ci->getBitWidth() != ptr_bits) return false;
      const llvm::APInt inv = ~ci->getValue();
      if (inv.isZero() || inv.ugt(63)) return false;
      const uint64_t align_val = inv.getZExtValue() + 1;
      if ((align_val & (align_val - 1)) != 0) return false;
      cur = base_v;
      align_mask = align_val;
      return true;
    };
    if (!match_align(bo->getOperand(0), bo->getOperand(1))) {
      (void)match_align(bo->getOperand(1), bo->getOperand(0));
    }
  }

  if (!cur || llvm::isa<llvm::Constant>(cur) || llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur)) {
    return std::nullopt;
  }

  constexpr int64_t kMaxSymOffset = (int64_t{1} << 29);
  constexpr int64_t kMaxAccessBytes = 16;
  const int64_t soff = acc.getSExtValue();
  if (soff <= -kMaxSymOffset || soff >= kMaxSymOffset) return std::nullopt;
  if (arch == Arch::X86) {
    const int64_t abs_off = (soff < 0) ? -soff : soff;
    if (abs_off + kMaxAccessBytes >= (int64_t{1} << 30)) return std::nullopt;
  }
  return SymbolicAs1Ptr{cur, soff, align_mask};
}

/// Strictly intra-block same-symbolic-base `addrspace(1)` store-to-load forwarding and
/// poison-safe load-to-load CSE. Invalidates all other symbolic bases on any store to a
/// different base, and clears all bases on unknown stores, atomics, volatiles, fences,
/// memory intrinsics, or memory-accessing calls.
uint32_t forward_same_base_as1_loads(llvm::Module& mod) {
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;
  const unsigned as1_bits = dl.getPointerSizeInBits(kTargetAS);
  if (as1_bits != 32 && as1_bits != 64) return 0;
  const Arch arch = (as1_bits == 32) ? Arch::X86 : Arch::X86_64;

  struct SymBaseKey {
    llvm::Value* base = nullptr;
    uint64_t align_mask = 0;
    bool operator==(const SymBaseKey& o) const = default;
  };
  struct SymBaseKeyHash {
    size_t operator()(const SymBaseKey& k) const noexcept {
      return static_cast<size_t>(llvm::hash_combine(k.base, k.align_mask));
    }
  };
  struct SymBaseEntry {
    llvm::Value* rep_ptr = nullptr;
    std::map<int64_t, ByteVal> bytes;
  };

  constexpr size_t kMaxTrackedBases = 32;
  constexpr size_t kMaxTrackedBytesPerBase = 256;

  uint32_t forwarded = 0;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    llvm::DominatorTree DT(fn);
    TrackedAllocasContext tctx;
    tctx.collect(fn, dl);
    std::vector<llvm::LoadInst*> to_erase;

    for (llvm::BasicBlock& bb : fn) {
      if (!DT.isReachableFromEntry(&bb)) continue;
      std::unordered_set<llvm::AllocaInst*> currently_escaped;
      std::unordered_set<llvm::AllocaInst*> currently_mem_escaped;
      std::unordered_set<llvm::AllocaInst*> currently_bits_exposed;
      if (!tctx.tracked.empty()) {
        for (const auto& [ai, bset] : tctx.escaped_on_entry) {
          if (bset.contains(&bb)) currently_escaped.insert(ai);
        }
        for (const auto& [ai, bset] : tctx.mem_escaped_on_entry) {
          if (bset.contains(&bb)) currently_mem_escaped.insert(ai);
        }
        for (const auto& [ai, bset] : tctx.bits_exposed_on_entry) {
          if (bset.contains(&bb)) currently_bits_exposed.insert(ai);
        }
      }

      std::unordered_map<SymBaseKey, SymBaseEntry, SymBaseKeyHash> tracked;

      auto invalidate_for_as0_alloca = [&](llvm::AllocaInst* ai) {
        if (!ai || !currently_escaped.contains(ai)) return;
        const bool exposed = currently_bits_exposed.contains(ai);
        const bool mem_esc = currently_mem_escaped.contains(ai);
        for (auto it = tracked.begin(); it != tracked.end();) {
          if (!it->second.rep_ptr || ptr_may_alias_escaped_alloca(it->second.rep_ptr, ai, dl, exposed, mem_esc)) {
            it = tracked.erase(it);
          } else {
            ++it;
          }
        }
      };

      for (llvm::Instruction& inst : bb) {
        if (!tctx.tracked.empty()) {
          for (const auto& [ai, eset] : tctx.escapes) {
            if (eset.contains(&inst)) currently_escaped.insert(ai);
          }
          for (const auto& [ai, eset] : tctx.mem_escapes) {
            if (eset.contains(&inst)) currently_mem_escaped.insert(ai);
          }
          for (const auto& [ai, eset] : tctx.bits_exposed_escapes) {
            if (eset.contains(&inst)) currently_bits_exposed.insert(ai);
          }
        }

        if (llvm::isa<llvm::AtomicRMWInst>(&inst) || llvm::isa<llvm::AtomicCmpXchgInst>(&inst) ||
            llvm::isa<llvm::FenceInst>(&inst)) {
          tracked.clear();
          continue;
        }

        if (auto* mi = llvm::dyn_cast<llvm::AnyMemIntrinsic>(&inst)) {
          if (!mi->isVolatile() && mi->getDestAddressSpace() == ir::kLocalAS) {
            if (auto* uai = tctx.find_underlying(mi->getRawDest()); uai && !currently_escaped.contains(uai)) {
              continue;
            }
          }
          tracked.clear();
          continue;
        }

        if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
          if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb); ii && ii->isLifetimeStartOrEnd()) {
            if (ii->arg_size() >= 2) {
              if (auto* uai = tctx.find_underlying(ii->getArgOperand(1)); uai && !currently_escaped.contains(uai)) {
                continue;
              }
            }
            tracked.clear();
            continue;
          }
          if (llvm::Function* cf = cb->getCalledFunction()) {
            const llvm::StringRef nm = cf->getName();
            if (nm == intrinsics::kEntryReg) continue;
            if (nm == intrinsics::kClobberRange && cb->arg_size() >= 1) {
              if (auto* uai = tctx.find_underlying(cb->getArgOperand(0)); uai && !currently_escaped.contains(uai)) {
                continue;
              }
              tracked.clear();
              continue;
            }
          }
          if (!cb->doesNotAccessMemory() && !cb->onlyAccessesInaccessibleMemory()) {
            tracked.clear();
          }
          continue;
        }

        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          if (si->isVolatile() || si->isAtomic()) {
            tracked.clear();
            continue;
          }
          const unsigned ptr_as = si->getPointerAddressSpace();
          if (ptr_as != kTargetAS) {
            if (ptr_as == ir::kLocalAS) {
              if (auto* uai = tctx.find_underlying(si->getPointerOperand())) {
                invalidate_for_as0_alloca(uai);
                continue;
              }
            }
            tracked.clear();
            continue;
          }

          auto dec = decompose_symbolic_as1_ptr(si->getPointerOperand(), dl, arch);
          if (!dec) {
            tracked.clear();
            continue;
          }
          const SymBaseKey key{dec->base, dec->align_mask};
          // Two distinct symbolic bases may alias at runtime: invalidate all other bases.
          for (auto it = tracked.begin(); it != tracked.end();) {
            if (!(it->first == key)) it = tracked.erase(it);
            else ++it;
          }

          llvm::Value* sval = si->getValueOperand();
          const unsigned sw = exact_int_store_bytes(sval->getType(), dl);
          if (sw > 0) {
            auto& entry = tracked[key];
            entry.rep_ptr = si->getPointerOperand();
            write_val_bytes(entry.bytes, dec->offset, sval, sw, kMaxTrackedBytesPerBase);
            if (entry.bytes.empty()) tracked.erase(key);
          } else {
            const llvm::TypeSize tsz = dl.getTypeStoreSize(sval->getType());
            auto it = tracked.find(key);
            if (it != tracked.end()) {
              if (!tsz.isScalable() && tsz.getFixedValue() > 0 && tsz.getFixedValue() <= 64) {
                const int64_t lo = dec->offset;
                const int64_t hi = dec->offset + static_cast<int64_t>(tsz.getFixedValue());
                it->second.bytes.erase(it->second.bytes.lower_bound(lo), it->second.bytes.lower_bound(hi));
                if (it->second.bytes.empty()) tracked.erase(it);
              } else {
                tracked.erase(it);
              }
            }
          }
          continue;
        }

        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          if (li->isVolatile() || li->isAtomic()) {
            tracked.clear();
            continue;
          }
          if (li->getPointerAddressSpace() != kTargetAS) continue;
          const unsigned lw = exact_int_store_bytes(li->getType(), dl);
          if (lw == 0) continue;

          auto dec = decompose_symbolic_as1_ptr(li->getPointerOperand(), dl, arch);
          if (!dec) continue;
          const SymBaseKey key{dec->base, dec->align_mask};
          auto it = tracked.find(key);
          if (it != tracked.end()) {
            std::array<ByteVal, 16> bytes{};
            if (read_known_bytes_from_map(it->second.bytes, dec->offset, lw, bytes, /*allow_negative=*/true) &&
                bytes_safe_for_scalar_read(bytes, 0, lw)) {
              llvm::IRBuilder<> ir(li);
              llvm::Value* repl = reconstruct_int_from_bytes(ctx, ir, bytes, 0, lw);
              if (repl != li) {
                li->replaceAllUsesWith(repl);
                to_erase.push_back(li);
                ++forwarded;
                continue;
              }
            }
          }

          if (load_has_poison_generating_metadata(li)) continue;
          if (it == tracked.end() && tracked.size() >= kMaxTrackedBases) continue;
          // Preserve strictly stronger store/constant bytes (`load_src_bytes <= 1`) rather than
          // replacing them with a weaker wide load entry (`load_src_bytes > 1`) on a miss.
          if (it != tracked.end() && lw > 1) {
            bool has_stronger_bytes = false;
            for (unsigned k = 0; k < lw; ++k) {
              auto bit = it->second.bytes.find(dec->offset + static_cast<int64_t>(k));
              if (bit != it->second.bytes.end() && bit->second.load_src_bytes <= 1) {
                has_stronger_bytes = true;
                break;
              }
            }
            if (has_stronger_bytes) continue;
          }
          auto& entry = tracked[key];
          entry.rep_ptr = li->getPointerOperand();
          write_val_bytes(entry.bytes, dec->offset, li, lw, kMaxTrackedBytesPerBase,
                          /*load_src_bytes=*/static_cast<uint8_t>(lw));
          if (entry.bytes.empty()) tracked.erase(key);
          continue;
        }

        if (inst.mayWriteToMemory()) {
          tracked.clear();
        }
      }
    }

    for (llvm::LoadInst* li : to_erase) {
      li->eraseFromParent();
    }
  }
  return forwarded;
}

}  // namespace

uint32_t forward_alloca_loads(llvm::Module& mod) {
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;

  using BlockByteState = std::unordered_map<llvm::AllocaInst*, std::map<int64_t, ByteVal>>;
  constexpr size_t kMaxTrackedBytesPerAlloca = 4096;
  constexpr unsigned kMaxFixpointVisitsPerBlock = 8;

  auto states_equal = [&](const BlockByteState& a, const BlockByteState& b) -> bool {
    if (a.size() != b.size()) return false;
    for (const auto& [ai, ma] : a) {
      auto it = b.find(ai);
      if (it == b.end() || it->second.size() != ma.size()) return false;
      for (const auto& [off, bv] : ma) {
        auto bit = it->second.find(off);
        if (bit == it->second.end() || !byte_val_eq(bit->second, bv)) return false;
      }
    }
    return true;
  };

  auto intersect_into = [&](BlockByteState& dst, const BlockByteState& other) {
    for (auto ait = dst.begin(); ait != dst.end();) {
      auto oit = other.find(ait->first);
      if (oit == other.end()) {
        ait = dst.erase(ait);
        continue;
      }
      auto& dm = ait->second;
      const auto& om = oit->second;
      for (auto bit = dm.begin(); bit != dm.end();) {
        auto obit = om.find(bit->first);
        if (obit == om.end() || !byte_val_eq(bit->second, obit->second)) {
          bit = dm.erase(bit);
        } else {
          ++bit;
        }
      }
      if (dm.empty()) ait = dst.erase(ait);
      else ++ait;
    }
  };

  auto normalize_state = [&](BlockByteState& st) {
    for (auto ait = st.begin(); ait != st.end();) {
      if (ait->second.empty() || ait->second.size() > kMaxTrackedBytesPerAlloca) {
        ait = st.erase(ait);
      } else {
        ++ait;
      }
    }
  };

  auto write_alloca_bytes = [&](std::map<int64_t, ByteVal>& bmap, int64_t off, llvm::Value* val, unsigned w,
                                uint8_t load_src_bytes = 0) {
    write_val_bytes(bmap, off, val, w, kMaxTrackedBytesPerAlloca, load_src_bytes);
  };

  auto read_known_bytes = [&](const BlockByteState& st, llvm::AllocaInst* ai, int64_t off, unsigned w,
                              std::array<ByteVal, 16>& out_bytes) -> bool {
    auto sit = st.find(ai);
    if (sit == st.end()) return false;
    return read_known_bytes_from_map(sit->second, off, w, out_bytes, /*allow_negative=*/false);
  };

  auto reconstruct_int = [&](llvm::IRBuilder<>& ir, const std::array<ByteVal, 16>& bytes, unsigned start_byte,
                             unsigned num_bytes) -> llvm::Value* {
    return reconstruct_int_from_bytes(ctx, ir, bytes, start_byte, num_bytes);
  };

  struct PendingStoreRewrite {
    llvm::StoreInst* si = nullptr;
    llvm::FreezeInst* fr = nullptr;
    llvm::Value* cond = nullptr;
    llvm::AllocaInst* ai_t = nullptr;
    int64_t off_t = 0;
    llvm::AllocaInst* ai_f = nullptr;
    int64_t off_f = 0;
    bool is_same_slot = false;
    bool must_rewrite_if_forwarded = false;
  };

  uint32_t forwarded = 0;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    TrackedAllocasContext tctx;
    tctx.collect(fn, dl);
    if (tctx.tracked.empty()) continue;

    llvm::DominatorTree DT(fn);
    llvm::DenseMap<const llvm::AllocaInst*, bool> lifetime_cache;
    auto cached_has_lifetime = [&](const llvm::AllocaInst* ai) -> bool {
      auto [it, inserted] = lifetime_cache.try_emplace(ai, false);
      if (inserted) it->second = alloca_has_lifetime_intrinsics(ai);
      return it->second;
    };
    std::vector<llvm::BasicBlock*> rpo_blocks;
    llvm::DenseMap<llvm::BasicBlock*, size_t> rpo_idx;
    {
      llvm::ReversePostOrderTraversal<llvm::Function*> rpot(&fn);
      for (llvm::BasicBlock* bbp : rpot) {
        rpo_idx[bbp] = rpo_blocks.size();
        rpo_blocks.push_back(bbp);
      }
    }

    auto filter_strictly_dominated = [&](BlockByteState& st, llvm::BasicBlock* bb) {
      for (auto ait = st.begin(); ait != st.end();) {
        auto& bmap = ait->second;
        for (auto bit = bmap.begin(); bit != bmap.end();) {
          if (!bit->second.is_const) {
            if (auto* def_i = llvm::dyn_cast<llvm::Instruction>(bit->second.src);
                def_i && !DT.properlyDominates(def_i->getParent(), bb)) {
              bit = bmap.erase(bit);
              continue;
            }
          }
          ++bit;
        }
        if (bmap.empty()) ait = st.erase(ait);
        else ++ait;
      }
    };

    std::vector<llvm::LoadInst*> to_erase;
    std::vector<llvm::Instruction*> speculative_insts;
    std::vector<PendingStoreRewrite> pending_store_rewrites;
    llvm::DenseMap<llvm::Value*, llvm::Value*> load_replacements;
    uint32_t fn_forwarded = 0;

    auto resolve_live_val = [&](llvm::Value* v) -> llvm::Value* {
      unsigned hops = 0;
      while (v && hops < 64) {
        auto it = load_replacements.find(v);
        if (it == load_replacements.end() || it->second == v) break;
        v = it->second;
        ++hops;
      }
      return v;
    };

    auto remap_state_replacements = [&](BlockByteState& st) {
      if (load_replacements.empty()) return;
      for (auto& [ai, bmap] : st) {
        for (auto& [off, bv] : bmap) {
          if (bv.is_const) continue;
          llvm::Value* live = resolve_live_val(bv.src);
          bv.src = live;
          if (llvm::isa<llvm::ConstantAggregateZero>(live)) {
            bv = ByteVal{true, 0, nullptr, 0, -1};
          } else if (bv.src_lane < 0) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(live)) {
              const uint8_t byte_v = static_cast<uint8_t>(ci->getValue().lshr(bv.src_byte * 8).trunc(8).getZExtValue());
              bv = ByteVal{true, byte_v, nullptr, 0, -1};
            }
          } else if (auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(live)) {
            if (static_cast<unsigned>(bv.src_lane) < cdv->getNumElements()) {
              const llvm::APInt ev = cdv->getElementAsAPInt(static_cast<unsigned>(bv.src_lane));
              const uint8_t byte_v = static_cast<uint8_t>(ev.lshr(bv.src_byte * 8).trunc(8).getZExtValue());
              bv = ByteVal{true, byte_v, nullptr, 0, -1};
            }
          }
        }
      }
    };

    struct AssumedCond {
      llvm::Value* cond = nullptr;
      bool is_true = false;
    };

    auto match_assumed_cond = [](llvm::Value* c, const AssumedCond& a, bool& out_taken) -> bool {
      if (!c || !a.cond) return false;
      if (c == a.cond) {
        out_taken = a.is_true;
        return true;
      }
      using namespace llvm::PatternMatch;
      if (match(c, m_Not(m_Specific(a.cond))) || match(a.cond, m_Not(m_Specific(c)))) {
        out_taken = !a.is_true;
        return true;
      }
      return false;
    };

    auto should_specialize_block_edges = [&](llvm::BasicBlock* bbp) -> llvm::BranchInst* {
      auto* br = llvm::dyn_cast<llvm::BranchInst>(bbp->getTerminator());
      if (!br || !br->isConditional()) return nullptr;
      if (br->getSuccessor(0) == br->getSuccessor(1)) return nullptr;
      llvm::Value* br_cond = br->getCondition();
      if (!llvm::isGuaranteedNotToBeUndefOrPoison(br_cond, /*AC=*/nullptr, br, &DT)) return nullptr;
      const AssumedCond probe{br_cond, true};
      for (llvm::Instruction& inst : *bbp) {
        auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst);
        if (!si || si->isVolatile() || si->isAtomic()) continue;
        llvm::AllocaInst* ai = nullptr;
        int64_t off = 0;
        if (tctx.resolve_ptr(si->getPointerOperand(), dl, ai, off)) continue;
        auto bsp = try_resolve_binary_select_ptr(si->getPointerOperand(), dl, tctx, bbp);
        if (!bsp || bsp->ai_t->getAddressSpace() != si->getPointerAddressSpace() ||
            bsp->ai_f->getAddressSpace() != si->getPointerAddressSpace()) {
          continue;
        }
        bool take_true = false;
        if (match_assumed_cond(bsp->cond, probe, take_true) &&
            llvm::isGuaranteedNotToBeUndefOrPoison(bsp->cond, /*AC=*/nullptr, si, &DT)) {
          return br;
        }
      }
      return nullptr;
    };

    auto run_block = [&](llvm::BasicBlock& bb, BlockByteState& state, bool emit_rewrites,
                         std::optional<AssumedCond> assumed = std::nullopt) {
      std::unordered_set<llvm::AllocaInst*> currently_escaped;
      for (const auto& [ai, bset] : tctx.escaped_on_entry) {
        if (bset.contains(&bb)) currently_escaped.insert(ai);
      }
      std::unordered_set<llvm::AllocaInst*> currently_mem_escaped;
      for (const auto& [ai, bset] : tctx.mem_escaped_on_entry) {
        if (bset.contains(&bb)) currently_mem_escaped.insert(ai);
      }
      std::unordered_set<llvm::AllocaInst*> currently_bits_exposed;
      for (const auto& [ai, bset] : tctx.bits_exposed_on_entry) {
        if (bset.contains(&bb)) currently_bits_exposed.insert(ai);
      }

      auto erase_alloca_interval = [&](llvm::AllocaInst* ai, int64_t lo, int64_t hi_excl) {
        if (lo < hi_excl) {
          auto sit = state.find(ai);
          if (sit != state.end()) {
            sit->second.erase(sit->second.lower_bound(lo), sit->second.lower_bound(hi_excl));
          }
        }
      };

      auto erase_alloca_range_or_clear = [&](llvm::AllocaInst* ai, int64_t off, uint64_t len) {
        if (!alloca_range_in_index_bounds(ai, off, len, dl)) {
          state[ai].clear();
          return;
        }
        auto sit = state.find(ai);
        if (sit == state.end()) return;
        auto& bmap = sit->second;
        for (uint64_t k = 0; k < len; ++k) {
          bmap.erase(off + static_cast<int64_t>(k));
        }
      };

      auto invalidate_alloca_range = [&](llvm::Instruction* ctx_inst, llvm::Value* ptr, llvm::Value* len_v) {
        auto* len_ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(len_v);
        const bool has_valid_len = len_ci && len_ci->getValue().getActiveBits() <= 64 && !len_ci->isMinusOne() &&
                                   len_ci->getZExtValue() <= 4096;
        llvm::AllocaInst* ai = nullptr;
        int64_t off = 0;
        if (!tctx.resolve_ptr(ptr, dl, ai, off)) {
          llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
          if (collect_bounded_ptr_targets(ptr, dl, tctx, targets, 0, 0, &DT)) {
            for (const auto& [tai, toff] : targets) {
              if (has_valid_len) {
                erase_alloca_range_or_clear(tai, toff, len_ci->getZExtValue());
              } else {
                state[tai].clear();
              }
            }
            return;
          }
          if (auto* uai = tctx.find_underlying(ptr)) {
            int64_t lo = 0;
            int64_t hi_excl = 0;
            if (has_valid_len && len_ci->getZExtValue() > 0 &&
                resolve_alloca_gep_byte_range(ptr, uai, dl, len_ci->getZExtValue(), lo, hi_excl, &bb)) {
              erase_alloca_interval(uai, lo, hi_excl);
            } else {
              state[uai].clear();
            }
          } else {
            if (has_valid_len && len_ci->getZExtValue() > 0) {
              if (auto proven = resolve_proven_as1_alloca_byte_range(ptr, len_ci->getZExtValue(), tctx, dl, ctx_inst,
                                                                     &DT, &lifetime_cache)) {
                erase_alloca_interval(proven->ai, proven->lo, proven->hi_excl);
                return;
              }
            }
            for (llvm::AllocaInst* eai : currently_escaped) {
              if (ptr_may_alias_escaped_alloca(ptr, eai, dl, currently_bits_exposed.contains(eai),
                                               currently_mem_escaped.contains(eai))) {
                state[eai].clear();
              }
            }
          }
          return;
        }
        if (!has_valid_len) {
          state[ai].clear();
          return;
        }
        erase_alloca_range_or_clear(ai, off, len_ci->getZExtValue());
      };

      auto can_hoist_arm_load = [&](llvm::AllocaInst* arm_ai, int64_t arm_off, unsigned sw) -> bool {
        if (!arm_ai || !arm_ai->isStaticAlloca() || arm_off < 0 || sw == 0) return false;
        std::optional<llvm::TypeSize> asz = arm_ai->getAllocationSize(dl);
        if (!asz || asz->isScalable()) return false;
        const uint64_t alloc_bytes = asz->getFixedValue();
        if (sw > alloc_bytes || static_cast<uint64_t>(arm_off) > alloc_bytes - sw) return false;
        if (!alloca_range_in_index_bounds(arm_ai, arm_off, sw, dl)) return false;
        return !cached_has_lifetime(arm_ai);
      };

      auto has_subsequent_in_block_consumer = [&](llvm::StoreInst* si, llvm::AllocaInst* arm_ai, int64_t arm_off,
                                                  unsigned sw, llvm::Type* store_ty) -> bool {
        const int64_t arm_hi = arm_off + static_cast<int64_t>(sw);
        const bool is_vec_store = llvm::isa<llvm::FixedVectorType>(store_ty);
        bool scan_esc = currently_escaped.contains(arm_ai);
        bool scan_mem_esc = currently_mem_escaped.contains(arm_ai);
        bool scan_bits_exp = currently_bits_exposed.contains(arm_ai);
        const auto esc_it = tctx.escapes.find(arm_ai);
        const auto mem_esc_it = tctx.mem_escapes.find(arm_ai);
        const auto bits_exp_it = tctx.bits_exposed_escapes.find(arm_ai);

        auto load_matches_slot = [&](llvm::AllocaInst* lai, int64_t loff, unsigned lw, llvm::Type* lty) -> bool {
          if (lai != arm_ai || loff < 0 || lw == 0) return false;
          if (is_vec_store) {
            return loff == arm_off && lw == sw && lty == store_ty;
          }
          if (!llvm::isa<llvm::IntegerType>(lty)) return false;
          const int64_t lhi = loff + static_cast<int64_t>(lw);
          // A hoisted scalar load has unit width `sw`, so it can only feed a subsequent load
          // that consumes `[arm_off, arm_hi)` intact without sub-slicing.
          if (loff > arm_off || lhi < arm_hi) return false;
          if (loff == arm_off && lhi == arm_hi) return true;
          auto sit = state.find(arm_ai);
          if (sit == state.end()) return false;
          std::array<ByteVal, 16> probe{};
          for (unsigned j = 0; j < lw; ++j) {
            const int64_t b = loff + static_cast<int64_t>(j);
            if (b >= arm_off && b < arm_hi) {
              probe[j] = ByteVal{false, 0, si, static_cast<uint8_t>(b - arm_off), -1, static_cast<uint8_t>(sw)};
            } else {
              auto bit = sit->second.find(b);
              if (bit == sit->second.end()) return false;
              probe[j] = bit->second;
            }
          }
          return bytes_safe_for_scalar_read(probe, 0, lw);
        };

        constexpr unsigned kMaxLookahead = 128;
        unsigned steps = 0;
        for (auto it = std::next(si->getIterator()), end = bb.end(); it != end && steps < kMaxLookahead;
             ++it, ++steps) {
          llvm::Instruction& next_i = *it;
          if (esc_it != tctx.escapes.end() && esc_it->second.contains(&next_i)) scan_esc = true;
          if (mem_esc_it != tctx.mem_escapes.end() && mem_esc_it->second.contains(&next_i)) scan_mem_esc = true;
          if (bits_exp_it != tctx.bits_exposed_escapes.end() && bits_exp_it->second.contains(&next_i)) {
            scan_bits_exp = true;
          }

          if (auto* nli = llvm::dyn_cast<llvm::LoadInst>(&next_i)) {
            if (nli->isAtomic()) {
              if (scan_esc) return false;
              continue;
            }
            if (nli->isVolatile()) continue;
            const unsigned lw = byte_width_of(nli->getType());
            if (lw == 0) continue;
            llvm::AllocaInst* lai = nullptr;
            int64_t loff = 0;
            if (tctx.resolve_ptr(nli->getPointerOperand(), dl, lai, loff)) {
              if (load_matches_slot(lai, loff, lw, nli->getType())) return true;
            } else if (llvm::isa<llvm::IntegerType>(nli->getType())) {
              if (auto nbsp = try_resolve_binary_select_ptr(nli->getPointerOperand(), dl, tctx, &bb);
                  nbsp && nbsp->ai_t->getAddressSpace() == nli->getPointerAddressSpace() &&
                  nbsp->ai_f->getAddressSpace() == nli->getPointerAddressSpace()) {
                if (load_matches_slot(nbsp->ai_t, nbsp->off_t, lw, nli->getType()) ||
                    load_matches_slot(nbsp->ai_f, nbsp->off_f, lw, nli->getType())) {
                  return true;
                }
              }
            }
            continue;
          }

          if (auto* nsi = llvm::dyn_cast<llvm::StoreInst>(&next_i)) {
            llvm::AllocaInst* nai = nullptr;
            int64_t noff = 0;
            if (tctx.resolve_ptr(nsi->getPointerOperand(), dl, nai, noff)) {
              if (nai != arm_ai) continue;
              const unsigned nw = (nsi->isVolatile() || nsi->isAtomic())
                                      ? 0
                                      : alloca_access_bytes(nsi->getValueOperand()->getType(), dl, 4096);
              if (nw == 0 || noff < 0 || noff > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(nw)) {
                return false;
              }
              if (noff < arm_hi && noff + static_cast<int64_t>(nw) > arm_off) return false;
              continue;
            }
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            const unsigned nbytes = (nsi->isVolatile() || nsi->isAtomic())
                                        ? 0
                                        : alloca_access_bytes(nsi->getValueOperand()->getType(), dl, 4096);
            if (collect_bounded_ptr_targets(nsi->getPointerOperand(), dl, tctx, targets, 0, 0, &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (tai != arm_ai) continue;
                if (nbytes == 0 || toff < 0 ||
                    toff > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(nbytes) ||
                    (toff < arm_hi && toff + static_cast<int64_t>(nbytes) > arm_off)) {
                  return false;
                }
              }
              continue;
            }
            if (auto* uai = tctx.find_underlying(nsi->getPointerOperand())) {
              if (uai != arm_ai) continue;
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (nbytes > 0 &&
                  resolve_alloca_gep_byte_range(nsi->getPointerOperand(), uai, dl, nbytes, lo, hi_excl, &bb)) {
                if (lo < arm_hi && hi_excl > arm_off) return false;
                continue;
              }
              return false;
            }
            if (nbytes > 0) {
              if (auto proven = resolve_proven_as1_alloca_byte_range(nsi->getPointerOperand(), nbytes, tctx, dl, nsi,
                                                                     &DT, &lifetime_cache)) {
                if (proven->ai != arm_ai) continue;
                if (proven->lo < arm_hi && proven->hi_excl > arm_off) return false;
                continue;
              }
            }
            if (scan_esc &&
                ptr_may_alias_escaped_alloca(nsi->getPointerOperand(), arm_ai, dl, scan_bits_exp, scan_mem_esc)) {
              return false;
            }
            continue;
          }

          if (llvm::isa<llvm::AnyMemIntrinsic>(&next_i) || llvm::isa<llvm::AtomicRMWInst>(&next_i) ||
              llvm::isa<llvm::AtomicCmpXchgInst>(&next_i) || llvm::isa<llvm::FenceInst>(&next_i)) {
            return false;
          }

          if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&next_i)) {
            if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb); ii && ii->isLifetimeStartOrEnd()) {
              return false;
            }
            if (llvm::Function* cal_f = cb->getCalledFunction();
                cal_f && cal_f->getName() == intrinsics::kClobberRange) {
              return false;
            }
            if (scan_esc && !cb->doesNotAccessMemory() && !cb->onlyReadsMemory() &&
                !cb->onlyAccessesInaccessibleMemory()) {
              return false;
            }
          }
        }
        return false;
      };

      for (llvm::Instruction& inst : bb) {
        for (const auto& [ai, eset] : tctx.escapes) {
          if (eset.contains(&inst)) currently_escaped.insert(ai);
        }
        for (const auto& [ai, eset] : tctx.mem_escapes) {
          if (eset.contains(&inst)) currently_mem_escaped.insert(ai);
        }
        for (const auto& [ai, eset] : tctx.bits_exposed_escapes) {
          if (eset.contains(&inst)) currently_bits_exposed.insert(ai);
        }

        if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
          if (!llvm::isa<llvm::MemSetInst>(cb)) {
            auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
            if (ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                       ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end)) {
              if (ii->arg_size() >= 2) {
                invalidate_alloca_range(ii, ii->getArgOperand(1), ii->getArgOperand(0));
              }
              continue;
            }
            if (llvm::Function* cal_f = cb->getCalledFunction();
                cal_f && cal_f->getName() == intrinsics::kClobberRange && cb->arg_size() >= 2) {
              invalidate_alloca_range(cb, cb->getArgOperand(0), cb->getArgOperand(1));
              continue;
            }
            if (!cb->doesNotAccessMemory() && !cb->onlyReadsMemory() && !cb->onlyAccessesInaccessibleMemory()) {
              for (llvm::AllocaInst* eai : currently_escaped)
                state[eai].clear();
            }
          }
        }
        if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (tctx.resolve_ptr(rmw->getPointerOperand(), dl, ai, off)) {
            state[ai].clear();
          } else if (auto* uai = tctx.find_underlying(rmw->getPointerOperand())) {
            state[uai].clear();
          } else {
            for (llvm::AllocaInst* eai : currently_escaped) {
              if (ptr_may_alias_escaped_alloca(rmw->getPointerOperand(), eai, dl, currently_bits_exposed.contains(eai),
                                               currently_mem_escaped.contains(eai))) {
                state[eai].clear();
              }
            }
          }
          continue;
        }
        if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (tctx.resolve_ptr(cx->getPointerOperand(), dl, ai, off)) {
            state[ai].clear();
          } else if (auto* uai = tctx.find_underlying(cx->getPointerOperand())) {
            state[uai].clear();
          } else {
            for (llvm::AllocaInst* eai : currently_escaped) {
              if (ptr_may_alias_escaped_alloca(cx->getPointerOperand(), eai, dl, currently_bits_exposed.contains(eai),
                                               currently_mem_escaped.contains(eai))) {
                state[eai].clear();
              }
            }
          }
          continue;
        }
        if (llvm::isa<llvm::FenceInst>(&inst)) {
          for (llvm::AllocaInst* eai : currently_escaped)
            state[eai].clear();
          continue;
        }
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!tctx.resolve_ptr(si->getPointerOperand(), dl, ai, off)) {
            llvm::Value* sval = si->getValueOperand();
            if (!emit_rewrites && assumed.has_value() && !si->isVolatile() && !si->isAtomic()) {
              if (auto bsp = try_resolve_binary_select_ptr(si->getPointerOperand(), dl, tctx, &bb);
                  bsp && bsp->ai_t->getAddressSpace() == si->getPointerAddressSpace() &&
                  bsp->ai_f->getAddressSpace() == si->getPointerAddressSpace()) {
                bool take_true = false;
                if (llvm::isGuaranteedNotToBeUndefOrPoison(bsp->cond, /*AC=*/nullptr, si, &DT) &&
                    match_assumed_cond(bsp->cond, *assumed, take_true)) {
                  llvm::AllocaInst* arm_ai = take_true ? bsp->ai_t : bsp->ai_f;
                  int64_t arm_off = take_true ? bsp->off_t : bsp->off_f;
                  const unsigned edge_sw = byte_width_of(sval->getType());
                  if (edge_sw == 0 || !alloca_range_in_index_bounds(arm_ai, arm_off, edge_sw, dl)) {
                    state[arm_ai].clear();
                  } else {
                    write_alloca_bytes(state[arm_ai], arm_off, sval, edge_sw);
                  }
                  continue;
                }
              }
            }
            const unsigned sw =
                (!si->isVolatile() && !si->isAtomic() &&
                 (llvm::isa<llvm::IntegerType>(sval->getType()) || llvm::isa<llvm::FixedVectorType>(sval->getType())))
                    ? byte_width_of(sval->getType())
                    : 0;
            const llvm::TypeSize sval_tsz =
                (sw > 0) ? dl.getTypeStoreSize(sval->getType()) : llvm::TypeSize::getFixed(0);
            if (sw > 0 && !sval_tsz.isScalable() && sval_tsz.getFixedValue() == sw) {
              if (auto bsp = try_resolve_binary_select_ptr(si->getPointerOperand(), dl, tctx, &bb);
                  bsp && bsp->ai_t->getAddressSpace() == si->getPointerAddressSpace() &&
                  bsp->ai_f->getAddressSpace() == si->getPointerAddressSpace()) {
                const bool cond_noundef = llvm::isGuaranteedNotToBeUndefOrPoison(bsp->cond, /*AC=*/nullptr, si, &DT);
                // When multiple selects share a condition that may be `undef`, cross-term offsets are
                // only eliminable if the entire select/GEP chain is single-use within this block so
                // Phase 2 can rewrite `si`'s pointer without desynchronizing other users.
                if (bsp->num_selects == 1 || cond_noundef || bsp->chain_single_use) {
                  const bool same_slot = (bsp->ai_t == bsp->ai_f && bsp->off_t == bsp->off_f);
                  if (same_slot && alloca_range_in_index_bounds(bsp->ai_t, bsp->off_t, sw, dl)) {
                    if (emit_rewrites && bsp->num_selects > 1 && !cond_noundef) {
                      pending_store_rewrites.push_back(PendingStoreRewrite{
                          si, /*fr=*/nullptr, bsp->cond, bsp->ai_t, bsp->off_t, bsp->ai_t, bsp->off_t,
                          /*is_same_slot=*/true, /*must_rewrite_if_forwarded=*/true});
                    }
                    write_alloca_bytes(state[bsp->ai_t], bsp->off_t, sval, sw);
                    continue;
                  }
                  const bool disjoint =
                      (bsp->ai_t != bsp->ai_f) || (alloca_range_in_index_bounds(bsp->ai_t, bsp->off_t, sw, dl) &&
                                                   alloca_range_in_index_bounds(bsp->ai_f, bsp->off_f, sw, dl) &&
                                                   (bsp->off_t + static_cast<int64_t>(sw) <= bsp->off_f ||
                                                    bsp->off_f + static_cast<int64_t>(sw) <= bsp->off_t));
                  if (emit_rewrites && disjoint && (cond_noundef || bsp->chain_single_use)) {
                    std::array<ByteVal, 16> t_prev{};
                    std::array<ByteVal, 16> f_prev{};
                    bool t_ok = alloca_range_in_index_bounds(bsp->ai_t, bsp->off_t, sw, dl) &&
                                read_known_bytes(state, bsp->ai_t, bsp->off_t, sw, t_prev) &&
                                bytes_safe_for_type_read(t_prev, sval->getType(), sw);
                    bool f_ok = alloca_range_in_index_bounds(bsp->ai_f, bsp->off_f, sw, dl) &&
                                read_known_bytes(state, bsp->ai_f, bsp->off_f, sw, f_prev) &&
                                bytes_safe_for_type_read(f_prev, sval->getType(), sw);

                    llvm::IRBuilder<> B(si);
                    auto record_if_inst = [&](llvm::Value* v) {
                      if (auto* vi = llvm::dyn_cast<llvm::Instruction>(v)) {
                        speculative_insts.push_back(vi);
                      }
                    };
                    auto try_hoist_arm = [&](llvm::AllocaInst* arm_ai, int64_t arm_off,
                                             std::array<ByteVal, 16>& prev_out) -> bool {
                      if (!can_hoist_arm_load(arm_ai, arm_off, sw)) return false;
                      if (!has_subsequent_in_block_consumer(si, arm_ai, arm_off, sw, sval->getType())) return false;
                      llvm::Value* ptr = arm_ai;
                      if (arm_off > 0) {
                        const unsigned idx_bits = dl.getIndexTypeSizeInBits(arm_ai->getType());
                        ptr = B.CreateInBoundsGEP(llvm::Type::getInt8Ty(ctx), arm_ai,
                                                  llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_bits),
                                                                         static_cast<uint64_t>(arm_off)),
                                                  "hoist.gep");
                        record_if_inst(ptr);
                      }
                      auto* hoisted = B.CreateAlignedLoad(sval->getType(), ptr, llvm::Align(1), /*isVolatile=*/false,
                                                          "hoist.prior");
                      record_if_inst(hoisted);
                      unsigned unit_bytes = sw;
                      if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(sval->getType())) {
                        unit_bytes = sw / static_cast<unsigned>(vt->getNumElements());
                      }
                      fill_val_byte_array(hoisted, sw, prev_out, static_cast<uint8_t>(unit_bytes));
                      return true;
                    };
                    if (!t_ok) t_ok = try_hoist_arm(bsp->ai_t, bsp->off_t, t_prev);
                    if (!f_ok) f_ok = try_hoist_arm(bsp->ai_f, bsp->off_f, f_prev);

                    if (t_ok || f_ok) {
                      llvm::Value* fc = bsp->cond;
                      if (!cond_noundef) {
                        auto* fr = llvm::cast<llvm::FreezeInst>(B.CreateFreeze(bsp->cond));
                        fc = fr;
                        pending_store_rewrites.push_back(PendingStoreRewrite{
                            si, fr, bsp->cond, bsp->ai_t, bsp->off_t, bsp->ai_f, bsp->off_f,
                            /*is_same_slot=*/false, /*must_rewrite_if_forwarded=*/(bsp->num_selects > 1)});
                      }
                      auto update_scalar_slice = [&](std::map<int64_t, ByteVal>& bmap, int64_t base_off,
                                                     const std::array<ByteVal, 16>& prev_bytes, unsigned prev_base,
                                                     llvm::Value* scalar_val, unsigned slice_bytes, bool is_true_arm) {
                        unsigned k = 0;
                        while (k < slice_bytes) {
                          // Partition prior bytes into maximal homogeneous runs so independent values
                          // are never merged via `or`, preventing cross-value poison contamination.
                          const ByteVal& first = prev_bytes[prev_base + k];
                          unsigned run = 1;
                          if (first.is_const) {
                            while (k + run < slice_bytes && prev_bytes[prev_base + k + run].is_const)
                              ++run;
                          } else {
                            while (k + run < slice_bytes && !prev_bytes[prev_base + k + run].is_const &&
                                   prev_bytes[prev_base + k + run].src == first.src &&
                                   prev_bytes[prev_base + k + run].src_lane == first.src_lane &&
                                   prev_bytes[prev_base + k + run].load_src_bytes == first.load_src_bytes &&
                                   prev_bytes[prev_base + k + run].src_byte == first.src_byte + run) {
                              ++run;
                            }
                          }
                          auto* run_ty = llvm::Type::getIntNTy(ctx, run * 8);
                          llvm::Value* prev_slice = nullptr;
                          if (first.is_const) {
                            llvm::APInt acc(run * 8, 0);
                            for (unsigned j = 0; j < run; ++j) {
                              acc |= llvm::APInt(run * 8, prev_bytes[prev_base + k + j].cbyte).shl(j * 8);
                            }
                            prev_slice = llvm::ConstantInt::get(ctx, acc);
                          } else {
                            llvm::Value* p = first.src;
                            if (first.src_lane >= 0) {
                              p = B.CreateExtractElement(p, static_cast<uint64_t>(first.src_lane));
                              record_if_inst(p);
                            }
                            if (first.src_byte > 0) {
                              p = B.CreateLShr(p, llvm::ConstantInt::get(p->getType(), first.src_byte * 8));
                              record_if_inst(p);
                            }
                            if (p->getType() != run_ty) {
                              p = B.CreateTrunc(p, run_ty);
                              record_if_inst(p);
                            }
                            prev_slice = p;
                          }
                          llvm::Value* val_slice = scalar_val;
                          if (k > 0) {
                            val_slice = B.CreateLShr(val_slice, llvm::ConstantInt::get(val_slice->getType(), k * 8));
                            record_if_inst(val_slice);
                          }
                          if (val_slice->getType() != run_ty) {
                            val_slice = B.CreateTrunc(val_slice, run_ty);
                            record_if_inst(val_slice);
                          }
                          llvm::Value* sel_v = B.CreateSelect(fc, is_true_arm ? val_slice : prev_slice,
                                                              is_true_arm ? prev_slice : val_slice);
                          record_if_inst(sel_v);
                          const uint8_t out_load_bytes = (first.load_src_bytes > 1) ? first.load_src_bytes : 0;
                          write_alloca_bytes(bmap, base_off + static_cast<int64_t>(k), sel_v, run, out_load_bytes);
                          k += run;
                        }
                      };
                      auto update_arm = [&](llvm::AllocaInst* arm_ai, int64_t arm_off,
                                            const std::array<ByteVal, 16>& prev_bytes, bool is_true_arm) {
                        auto& bmap = state[arm_ai];
                        if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(sval->getType())) {
                          const unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
                          const unsigned elem_bytes = sw / num_elems;
                          bool whole_same_vec =
                              !prev_bytes[0].is_const && prev_bytes[0].src && prev_bytes[0].src->getType() == vt;
                          for (unsigned e = 0; e < num_elems && whole_same_vec; ++e) {
                            for (unsigned b = 0; b < elem_bytes; ++b) {
                              const ByteVal& bv = prev_bytes[e * elem_bytes + b];
                              if (bv.is_const || bv.src != prev_bytes[0].src ||
                                  bv.src_lane != static_cast<int16_t>(e) ||
                                  bv.load_src_bytes != prev_bytes[0].load_src_bytes || bv.src_byte != b) {
                                whole_same_vec = false;
                                break;
                              }
                            }
                          }
                          if (whole_same_vec) {
                            llvm::Value* sel_v = B.CreateSelect(fc, is_true_arm ? sval : prev_bytes[0].src,
                                                                is_true_arm ? prev_bytes[0].src : sval);
                            record_if_inst(sel_v);
                            const uint8_t out_load_bytes =
                                (prev_bytes[0].load_src_bytes > 1) ? prev_bytes[0].load_src_bytes : 0;
                            write_alloca_bytes(bmap, arm_off, sel_v, sw, out_load_bytes);
                            return;
                          }
                          for (unsigned e = 0; e < num_elems; ++e) {
                            llvm::Value* lane_val = B.CreateExtractElement(sval, uint64_t{e});
                            record_if_inst(lane_val);
                            update_scalar_slice(bmap, arm_off + static_cast<int64_t>(e * elem_bytes), prev_bytes,
                                                e * elem_bytes, lane_val, elem_bytes, is_true_arm);
                          }
                          return;
                        }
                        update_scalar_slice(bmap, arm_off, prev_bytes, 0, sval, sw, is_true_arm);
                      };
                      if (t_ok) update_arm(bsp->ai_t, bsp->off_t, t_prev, true);
                      else erase_alloca_range_or_clear(bsp->ai_t, bsp->off_t, sw);
                      if (f_ok) update_arm(bsp->ai_f, bsp->off_f, f_prev, false);
                      else erase_alloca_range_or_clear(bsp->ai_f, bsp->off_f, sw);
                      continue;
                    }
                  }
                  if (emit_rewrites && bsp->num_selects > 1 && !cond_noundef) {
                    pending_store_rewrites.push_back(
                        PendingStoreRewrite{si, /*fr=*/nullptr, bsp->cond, bsp->ai_t, bsp->off_t, bsp->ai_f, bsp->off_f,
                                            /*is_same_slot=*/false, /*must_rewrite_if_forwarded=*/true});
                  }
                  erase_alloca_range_or_clear(bsp->ai_t, bsp->off_t, sw);
                  erase_alloca_range_or_clear(bsp->ai_f, bsp->off_f, sw);
                  continue;
                }
              }
            }
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            const unsigned store_bytes = (si->isVolatile() || si->isAtomic())
                                             ? 0
                                             : alloca_access_bytes(si->getValueOperand()->getType(), dl, 4096);
            if (collect_bounded_ptr_targets(si->getPointerOperand(), dl, tctx, targets, 0, 0, &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (store_bytes > 0) {
                  erase_alloca_range_or_clear(tai, toff, store_bytes);
                } else {
                  state[tai].clear();
                }
              }
            } else if (auto* uai = tctx.find_underlying(si->getPointerOperand())) {
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (store_bytes > 0 &&
                  resolve_alloca_gep_byte_range(si->getPointerOperand(), uai, dl, store_bytes, lo, hi_excl, &bb)) {
                erase_alloca_interval(uai, lo, hi_excl);
              } else {
                state[uai].clear();
              }
            } else if (store_bytes > 0 && si->getPointerAddressSpace() == kTargetAS) {
              if (auto proven = resolve_proven_as1_alloca_byte_range(si->getPointerOperand(), store_bytes, tctx, dl, si,
                                                                     &DT, &lifetime_cache)) {
                erase_alloca_interval(proven->ai, proven->lo, proven->hi_excl);
              } else {
                for (llvm::AllocaInst* eai : currently_escaped) {
                  if (ptr_may_alias_escaped_alloca(si->getPointerOperand(), eai, dl,
                                                   currently_bits_exposed.contains(eai),
                                                   currently_mem_escaped.contains(eai))) {
                    state[eai].clear();
                  }
                }
              }
            } else {
              // Store through an arbitrary/addrspace(1) pointer may alias any currently-escaped alloca.
              for (llvm::AllocaInst* eai : currently_escaped) {
                if (ptr_may_alias_escaped_alloca(si->getPointerOperand(), eai, dl, currently_bits_exposed.contains(eai),
                                                 currently_mem_escaped.contains(eai))) {
                  state[eai].clear();
                }
              }
            }
            continue;
          }
          llvm::Value* val = si->getValueOperand();
          unsigned w = byte_width_of(val->getType());
          if (si->isVolatile() || si->isAtomic() || off < 0 || w == 0 ||
              off > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(w)) {
            state[ai].clear();
            continue;
          }
          write_alloca_bytes(state[ai], off, val, w);
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!tctx.resolve_ptr(msi->getRawDest(), dl, ai, off)) {
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
            const bool has_valid_len =
                !msi->isVolatile() && clen && clen->getValue().getActiveBits() <= 64 && clen->getZExtValue() <= 4096;
            if (collect_bounded_ptr_targets(msi->getRawDest(), dl, tctx, targets, 0, 0, &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (has_valid_len) {
                  erase_alloca_range_or_clear(tai, toff, clen->getZExtValue());
                } else {
                  state[tai].clear();
                }
              }
            } else if (auto* uai = tctx.find_underlying(msi->getRawDest())) {
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (has_valid_len && clen->getZExtValue() > 0 &&
                  resolve_alloca_gep_byte_range(msi->getRawDest(), uai, dl, clen->getZExtValue(), lo, hi_excl, &bb)) {
                erase_alloca_interval(uai, lo, hi_excl);
              } else {
                state[uai].clear();
              }
            } else if (has_valid_len && clen->getZExtValue() > 0 && msi->getDestAddressSpace() == kTargetAS) {
              if (auto proven = resolve_proven_as1_alloca_byte_range(msi->getRawDest(), clen->getZExtValue(), tctx, dl,
                                                                     msi, &DT, &lifetime_cache)) {
                erase_alloca_interval(proven->ai, proven->lo, proven->hi_excl);
              } else {
                for (llvm::AllocaInst* eai : currently_escaped) {
                  if (ptr_may_alias_escaped_alloca(msi->getRawDest(), eai, dl, currently_bits_exposed.contains(eai),
                                                   currently_mem_escaped.contains(eai))) {
                    state[eai].clear();
                  }
                }
              }
            } else {
              for (llvm::AllocaInst* eai : currently_escaped) {
                if (ptr_may_alias_escaped_alloca(msi->getRawDest(), eai, dl, currently_bits_exposed.contains(eai),
                                                 currently_mem_escaped.contains(eai))) {
                  state[eai].clear();
                }
              }
            }
            continue;
          }
          if (msi->isVolatile()) {
            state[ai].clear();
            continue;
          }
          auto* cval = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue());
          auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
          if (!cval || !clen || off < 0 || clen->getValue().getActiveBits() > 64 || clen->getZExtValue() > 4096) {
            state[ai].clear();
            continue;
          }
          uint64_t len = clen->getZExtValue();
          if (static_cast<uint64_t>(off) > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - len) {
            state[ai].clear();
            continue;
          }
          uint8_t fill = static_cast<uint8_t>(cval->getZExtValue());
          auto& bmap = state[ai];
          for (uint64_t k = 0; k < len; ++k) {
            bmap[off + static_cast<int64_t>(k)] = ByteVal{true, fill, nullptr, 0, -1};
          }
          if (bmap.size() > kMaxTrackedBytesPerAlloca) bmap.clear();
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          if (li->isAtomic()) {
            for (llvm::AllocaInst* eai : currently_escaped) {
              if (ptr_may_alias_escaped_alloca(li->getPointerOperand(), eai, dl, currently_bits_exposed.contains(eai),
                                               currently_mem_escaped.contains(eai))) {
                state[eai].clear();
              }
            }
            continue;
          }
          if (!emit_rewrites || li->isVolatile()) continue;
          unsigned w = byte_width_of(li->getType());
          if (w == 0) continue;
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!tctx.resolve_ptr(li->getPointerOperand(), dl, ai, off)) {
            if (!llvm::isa<llvm::IntegerType>(li->getType())) continue;
            auto bsp = try_resolve_binary_select_ptr(li->getPointerOperand(), dl, tctx, &bb);
            if (!bsp || bsp->ai_t->getAddressSpace() != li->getPointerAddressSpace() ||
                bsp->ai_f->getAddressSpace() != li->getPointerAddressSpace()) {
              continue;
            }
            const bool cond_noundef = llvm::isGuaranteedNotToBeUndefOrPoison(bsp->cond, /*AC=*/nullptr, li, &DT);
            if (bsp->num_selects > 1 && !cond_noundef && !bsp->chain_single_use) continue;
            std::array<ByteVal, 16> t_bytes{};
            if (!alloca_range_in_index_bounds(bsp->ai_t, bsp->off_t, w, dl) ||
                !read_known_bytes(state, bsp->ai_t, bsp->off_t, w, t_bytes) ||
                !bytes_safe_for_scalar_read(t_bytes, 0, w)) {
              continue;
            }
            if (bsp->ai_t == bsp->ai_f && bsp->off_t == bsp->off_f) {
              llvm::IRBuilder<> ir(li);
              llvm::Value* repl = reconstruct_int(ir, t_bytes, 0, w);
              load_replacements[li] = repl;
              li->replaceAllUsesWith(repl);
              to_erase.push_back(li);
              ++fn_forwarded;
              ++forwarded;
              continue;
            }
            if (!cond_noundef && !bsp->chain_single_use) continue;
            std::array<ByteVal, 16> f_bytes{};
            if (!alloca_range_in_index_bounds(bsp->ai_f, bsp->off_f, w, dl) ||
                !read_known_bytes(state, bsp->ai_f, bsp->off_f, w, f_bytes) ||
                !bytes_safe_for_scalar_read(f_bytes, 0, w)) {
              continue;
            }
            llvm::IRBuilder<> ir(li);
            llvm::Value* val_t = reconstruct_int(ir, t_bytes, 0, w);
            llvm::Value* val_f = reconstruct_int(ir, f_bytes, 0, w);
            llvm::Value* repl = ir.CreateSelect(bsp->cond, val_t, val_f);
            load_replacements[li] = repl;
            li->replaceAllUsesWith(repl);
            to_erase.push_back(li);
            ++fn_forwarded;
            ++forwarded;
            continue;
          }
          std::array<ByteVal, 16> bytes{};
          if (!read_known_bytes(state, ai, off, w, bytes) || !bytes_safe_for_type_read(bytes, li->getType(), w)) {
            continue;
          }

          llvm::IRBuilder<> ir(li);
          llvm::Value* repl = nullptr;
          if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(li->getType())) {
            unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
            unsigned elem_bytes = w / num_elems;
            repl = llvm::PoisonValue::get(vt);
            for (unsigned e = 0; e < num_elems; ++e) {
              llvm::Value* lane = reconstruct_int(ir, bytes, e * elem_bytes, elem_bytes);
              repl = ir.CreateInsertElement(repl, lane, uint64_t{e});
            }
          } else {
            repl = reconstruct_int(ir, bytes, 0, w);
          }
          load_replacements[li] = repl;
          li->replaceAllUsesWith(repl);
          to_erase.push_back(li);
          ++fn_forwarded;
          ++forwarded;
        }
      }
    };

    // Phase 1: Read-only monotonic forward dataflow fixpoint across reachable blocks (including loops).
    llvm::DenseMap<llvm::BasicBlock*, BlockByteState> in_states;
    llvm::DenseMap<llvm::BasicBlock*, BlockByteState> exit_states;
    llvm::DenseMap<std::pair<llvm::BasicBlock*, llvm::BasicBlock*>, BlockByteState> edge_states;
    llvm::DenseSet<std::pair<llvm::BasicBlock*, llvm::BasicBlock*>> specialized_edges;
    llvm::DenseMap<llvm::BasicBlock*, unsigned> visit_count;
    llvm::DenseSet<llvm::BasicBlock*> analyzed;
    std::set<std::pair<size_t, llvm::BasicBlock*>> worklist;

    auto get_pred_out_state = [&](llvm::BasicBlock* pred, llvm::BasicBlock* succ) -> const BlockByteState* {
      const std::pair<llvm::BasicBlock*, llvm::BasicBlock*> edge_key{pred, succ};
      if (specialized_edges.contains(edge_key)) {
        auto eit = edge_states.find(edge_key);
        return (eit != edge_states.end()) ? &eit->second : nullptr;
      }
      auto pit = exit_states.find(pred);
      return (pit != exit_states.end()) ? &pit->second : nullptr;
    };

    if (!rpo_blocks.empty()) {
      worklist.emplace(0, rpo_blocks[0]);
    }
    while (!worklist.empty()) {
      auto it = worklist.begin();
      llvm::BasicBlock* bbp = it->second;
      worklist.erase(it);

      const bool was_analyzed = analyzed.contains(bbp);
      const unsigned visits = ++visit_count[bbp];

      BlockByteState in_st;
      if (visits <= kMaxFixpointVisitsPerBlock) {
        llvm::SmallVector<llvm::BasicBlock*, 8> analyzed_preds;
        bool too_many_preds = false;
        for (llvm::BasicBlock* p : llvm::predecessors(bbp)) {
          if (!DT.isReachableFromEntry(p)) continue;
          if (analyzed.contains(p)) {
            if (analyzed_preds.size() >= 32) {
              too_many_preds = true;
              break;
            }
            analyzed_preds.push_back(p);
          }
        }
        if (!too_many_preds && !analyzed_preds.empty()) {
          if (const BlockByteState* p0 = get_pred_out_state(analyzed_preds[0], bbp)) {
            in_st = *p0;
            filter_strictly_dominated(in_st, bbp);
            for (size_t pi = 1; pi < analyzed_preds.size() && !in_st.empty(); ++pi) {
              const BlockByteState* pi_st = get_pred_out_state(analyzed_preds[pi], bbp);
              if (!pi_st) {
                in_st.clear();
                break;
              }
              intersect_into(in_st, *pi_st);
            }
          }
        }
      }
      if (was_analyzed) {
        if (auto oit = in_states.find(bbp); oit != in_states.end()) {
          intersect_into(in_st, oit->second);
        } else {
          in_st.clear();
        }
        if (auto oit = in_states.find(bbp);
            (oit == in_states.end() && in_st.empty()) || (oit != in_states.end() && states_equal(in_st, oit->second))) {
          continue;
        }
      }
      if (in_st.empty()) in_states.erase(bbp);
      else in_states[bbp] = in_st;

      llvm::BranchInst* spec_br = should_specialize_block_edges(bbp);
      BlockByteState base_in;
      if (spec_br) {
        base_in = in_st;
      }

      BlockByteState out_st = std::move(in_st);
      run_block(*bbp, out_st, /*emit_rewrites=*/false);
      normalize_state(out_st);
      if (was_analyzed) {
        if (auto oit = exit_states.find(bbp); oit != exit_states.end()) {
          intersect_into(out_st, oit->second);
        } else {
          out_st.clear();
        }
      }

      bool exit_changed = !was_analyzed;
      if (was_analyzed) {
        auto oit = exit_states.find(bbp);
        exit_changed = (oit == exit_states.end()) ? !out_st.empty() : !states_equal(out_st, oit->second);
      }
      if (out_st.empty()) exit_states.erase(bbp);
      else exit_states[bbp] = std::move(out_st);
      analyzed.insert(bbp);

      if (spec_br) {
        for (unsigned succ_idx = 0; succ_idx < 2; ++succ_idx) {
          llvm::BasicBlock* succ = spec_br->getSuccessor(succ_idx);
          const std::pair<llvm::BasicBlock*, llvm::BasicBlock*> edge_key{bbp, succ};
          BlockByteState est = base_in;
          run_block(*bbp, est, /*emit_rewrites=*/false, AssumedCond{spec_br->getCondition(), succ_idx == 0});
          normalize_state(est);
          const bool had_edge = specialized_edges.contains(edge_key);
          auto old_eit = edge_states.find(edge_key);
          if (was_analyzed && had_edge) {
            if (old_eit != edge_states.end()) {
              intersect_into(est, old_eit->second);
            } else {
              est.clear();
            }
          }
          bool edge_changed = !was_analyzed || !had_edge;
          if (was_analyzed && had_edge) {
            edge_changed = (old_eit == edge_states.end()) ? !est.empty() : !states_equal(est, old_eit->second);
          }
          specialized_edges.insert(edge_key);
          if (est.empty()) edge_states.erase(edge_key);
          else edge_states[edge_key] = std::move(est);
          if (edge_changed) {
            if (auto rit = rpo_idx.find(succ); rit != rpo_idx.end()) {
              worklist.emplace(rit->second, succ);
            }
          }
        }
      } else if (exit_changed) {
        for (llvm::BasicBlock* succ : llvm::successors(bbp)) {
          if (auto rit = rpo_idx.find(succ); rit != rpo_idx.end()) {
            worklist.emplace(rit->second, succ);
          }
        }
      }
    }

    // Phase 2: Single rewrite pass over all reachable blocks using converged entry states.
    for (llvm::BasicBlock* bbp : rpo_blocks) {
      BlockByteState state;
      if (auto iit = in_states.find(bbp); iit != in_states.end()) {
        state = iit->second;
        remap_state_replacements(state);
      }
      run_block(*bbp, state, /*emit_rewrites=*/true);
    }

    // Function-wide cleanup after all Phase 2 blocks finish so no live `in_states` entry
    // or cross-block `speculative_inst` ever dangles during rewriting.
    for (llvm::LoadInst* li : to_erase)
      li->eraseFromParent();
    for (auto it = speculative_insts.rbegin(); it != speculative_insts.rend(); ++it) {
      if ((*it)->use_empty()) {
        (*it)->eraseFromParent();
      }
    }
    llvm::Type* i8_ty = llvm::Type::getInt8Ty(ctx);
    for (const PendingStoreRewrite& psr : pending_store_rewrites) {
      if (psr.is_same_slot) {
        if (fn_forwarded > 0) {
          llvm::IRBuilder<> B(psr.si);
          const unsigned idx_bits = dl.getIndexTypeSizeInBits(psr.ai_t->getType());
          llvm::Value* exact_ptr = B.CreateGEP(
              i8_ty, psr.ai_t,
              llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_bits), static_cast<uint64_t>(psr.off_t)));
          psr.si->setOperand(1, exact_ptr);
        }
        continue;
      }
      const bool need_rewrite = (psr.fr && !psr.fr->use_empty()) || (psr.must_rewrite_if_forwarded && fn_forwarded > 0);
      if (need_rewrite) {
        llvm::IRBuilder<> B(psr.si);
        llvm::FreezeInst* fr = psr.fr ? psr.fr : llvm::cast<llvm::FreezeInst>(B.CreateFreeze(psr.cond));
        const unsigned idx_t_bits = dl.getIndexTypeSizeInBits(psr.ai_t->getType());
        const unsigned idx_f_bits = dl.getIndexTypeSizeInBits(psr.ai_f->getType());
        llvm::Value* gep_t = B.CreateGEP(
            i8_ty, psr.ai_t,
            llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_t_bits), static_cast<uint64_t>(psr.off_t)));
        llvm::Value* gep_f = B.CreateGEP(
            i8_ty, psr.ai_f,
            llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_f_bits), static_cast<uint64_t>(psr.off_f)));
        llvm::Value* sel_ptr = B.CreateSelect(fr, gep_t, gep_f);
        psr.si->setOperand(1, sel_ptr);
      } else if (psr.fr) {
        psr.fr->eraseFromParent();
      }
    }
  }
  forwarded += forward_same_base_as1_loads(mod);
  return forwarded;
}

uint32_t eliminate_dead_alloca_stores(llvm::Module& mod) {
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;

  constexpr size_t kMaxTrackedBytes = 16384;
  struct DeadByteState {
    bool all_dead = false;
    std::unordered_set<int64_t> bytes;

    void mark_all_live() {
      all_dead = false;
      bytes.clear();
    }
    void mark_all_dead() {
      all_dead = true;
      bytes.clear();
    }
    bool is_range_all_dead(int64_t off, uint64_t len) const {
      if (len == 0) return true;
      if (all_dead) {
        if (bytes.empty()) return true;
        for (uint64_t k = 0; k < len; ++k) {
          if (bytes.contains(off + static_cast<int64_t>(k))) return false;
        }
        return true;
      }
      for (uint64_t k = 0; k < len; ++k) {
        if (!bytes.contains(off + static_cast<int64_t>(k))) return false;
      }
      return true;
    }
    void mark_range_dead(int64_t off, uint64_t len) {
      if (all_dead) {
        if (bytes.empty()) return;
        for (uint64_t k = 0; k < len; ++k) {
          bytes.erase(off + static_cast<int64_t>(k));
        }
      } else {
        if (bytes.size() >= kMaxTrackedBytes) return;
        for (uint64_t k = 0; k < len; ++k) {
          bytes.insert(off + static_cast<int64_t>(k));
          if (bytes.size() >= kMaxTrackedBytes) break;
        }
      }
    }
    void mark_range_live(int64_t off, uint64_t len) {
      if (all_dead) {
        if (bytes.size() + len > kMaxTrackedBytes) {
          mark_all_live();
          return;
        }
        for (uint64_t k = 0; k < len; ++k) {
          bytes.insert(off + static_cast<int64_t>(k));
        }
      } else {
        for (uint64_t k = 0; k < len; ++k) {
          bytes.erase(off + static_cast<int64_t>(k));
        }
      }
    }
    void intersect_with(const DeadByteState& other) {
      if (other.all_dead) {
        if (all_dead) {
          if (bytes.size() + other.bytes.size() > kMaxTrackedBytes) {
            mark_all_live();
            return;
          }
          bytes.insert(other.bytes.begin(), other.bytes.end());
        } else {
          for (int64_t live_b : other.bytes) {
            bytes.erase(live_b);
          }
        }
        return;
      }
      if (all_dead) {
        std::unordered_set<int64_t> next;
        for (int64_t db : other.bytes) {
          if (!bytes.contains(db)) next.insert(db);
        }
        all_dead = false;
        bytes = std::move(next);
        return;
      }
      for (auto it = bytes.begin(); it != bytes.end();) {
        if (!other.bytes.contains(*it)) {
          it = bytes.erase(it);
        } else {
          ++it;
        }
      }
    }
  };

  uint32_t eliminated = 0;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    TrackedAllocasContext tctx;
    tctx.collect(fn, dl);
    if (tctx.tracked.empty()) continue;

    llvm::DominatorTree DT(fn);
    llvm::DenseMap<const llvm::AllocaInst*, bool> lifetime_cache;
    using BlockDeadMap = std::unordered_map<llvm::AllocaInst*, DeadByteState>;
    llvm::DenseMap<llvm::BasicBlock*, BlockDeadMap> entry_states;
    llvm::DenseSet<llvm::BasicBlock*> visited_bbs;

    for (llvm::BasicBlock* bbp : llvm::post_order(&fn)) {
      llvm::BasicBlock& bb = *bbp;
      BlockDeadMap state;
      const llvm::Instruction* term = bb.getTerminator();
      if (llvm::isa_and_nonnull<llvm::ReturnInst>(term)) {
        for (llvm::AllocaInst* ai : tctx.ordered) {
          state[ai].mark_all_dead();
        }
      } else if (term && !llvm::isa<llvm::UnreachableInst>(term)) {
        llvm::SmallVector<llvm::BasicBlock*, 8> succs(llvm::succ_begin(&bb), llvm::succ_end(&bb));
        bool can_join = !succs.empty() && succs.size() <= 8;
        if (can_join) {
          for (llvm::BasicBlock* sbb : succs) {
            if (!visited_bbs.contains(sbb)) {
              can_join = false;
              break;
            }
          }
        }
        if (can_join) {
          auto it0 = entry_states.find(succs[0]);
          if (it0 != entry_states.end()) {
            for (const auto& [ai, d0] : it0->second) {
              if (!d0.all_dead && d0.bytes.empty()) continue;
              DeadByteState joined = d0;
              bool ok = true;
              for (size_t si = 1; si < succs.size(); ++si) {
                auto sits = entry_states.find(succs[si]);
                if (sits == entry_states.end()) {
                  ok = false;
                  break;
                }
                auto ait = sits->second.find(ai);
                if (ait == sits->second.end()) {
                  ok = false;
                  break;
                }
                joined.intersect_with(ait->second);
                if (!joined.all_dead && joined.bytes.empty()) {
                  ok = false;
                  break;
                }
              }
              if (ok) state.emplace(ai, std::move(joined));
            }
          }
        }
      }

      std::vector<llvm::Instruction*> insts;
      insts.reserve(bb.size());
      for (llvm::Instruction& inst : bb) {
        insts.push_back(&inst);
      }

      auto compute_first_idx = [&](const auto& on_entry_map, const auto& inst_map) {
        std::unordered_map<llvm::AllocaInst*, size_t> first_idx;
        for (llvm::AllocaInst* ai : tctx.ordered) {
          auto oit = on_entry_map.find(ai);
          if (oit != on_entry_map.end() && oit->second.contains(&bb)) {
            first_idx[ai] = 0;
            continue;
          }
          auto eit = inst_map.find(ai);
          if (eit == inst_map.end() || eit->second.empty()) continue;
          for (size_t idx = 0; idx < insts.size(); ++idx) {
            if (eit->second.contains(insts[idx])) {
              first_idx[ai] = idx;
              break;
            }
          }
        }
        return first_idx;
      };
      std::unordered_map<llvm::AllocaInst*, size_t> first_esc_idx =
          compute_first_idx(tctx.escaped_on_entry, tctx.escapes);
      std::unordered_map<llvm::AllocaInst*, size_t> first_mem_esc_idx =
          compute_first_idx(tctx.mem_escaped_on_entry, tctx.mem_escapes);
      std::unordered_map<llvm::AllocaInst*, size_t> first_bits_exposed_idx =
          compute_first_idx(tctx.bits_exposed_on_entry, tctx.bits_exposed_escapes);

      auto mark_escaped_all = [&](size_t idx) {
        for (const auto& [ai, esc_i] : first_esc_idx) {
          if (idx >= esc_i) state[ai].mark_all_live();
        }
      };
      auto mark_escaped_if_aliases = [&](llvm::Value* ptr, size_t idx) {
        for (const auto& [ai, esc_i] : first_esc_idx) {
          if (idx >= esc_i) {
            auto bit = first_bits_exposed_idx.find(ai);
            const bool exposed = (bit != first_bits_exposed_idx.end() && idx >= bit->second);
            auto mit = first_mem_esc_idx.find(ai);
            const bool mem_esc = (mit != first_mem_esc_idx.end() && idx >= mit->second);
            if (ptr_may_alias_escaped_alloca(ptr, ai, dl, exposed, mem_esc)) {
              state[ai].mark_all_live();
            }
          }
        }
      };
      auto mark_ptr_read_barrier = [&](llvm::Instruction* ctx_inst, llvm::Value* ptr, llvm::Value* len_v, size_t idx) {
        auto* len_ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(len_v);
        const bool has_valid_len = len_ci && len_ci->getValue().getActiveBits() <= 64 && len_ci->getZExtValue() <= 4096;
        llvm::AllocaInst* ai = nullptr;
        int64_t off = 0;
        if (tctx.resolve_ptr(ptr, dl, ai, off)) {
          if (has_valid_len && alloca_range_in_index_bounds(ai, off, len_ci->getZExtValue(), dl)) {
            state[ai].mark_range_live(off, len_ci->getZExtValue());
          } else {
            state[ai].mark_all_live();
          }
          return;
        }
        llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
        if (collect_bounded_ptr_targets(ptr, dl, tctx, targets, /*extra_off=*/0, /*depth=*/0, &DT)) {
          for (const auto& [tai, toff] : targets) {
            if (has_valid_len && alloca_range_in_index_bounds(tai, toff, len_ci->getZExtValue(), dl)) {
              state[tai].mark_range_live(toff, len_ci->getZExtValue());
            } else {
              state[tai].mark_all_live();
            }
          }
          return;
        }
        if (auto* uai = tctx.find_underlying(ptr)) {
          int64_t lo = 0;
          int64_t hi_excl = 0;
          if (has_valid_len && len_ci->getZExtValue() > 0 &&
              resolve_alloca_gep_byte_range(ptr, uai, dl, len_ci->getZExtValue(), lo, hi_excl, &bb) &&
              static_cast<uint64_t>(hi_excl - lo) <= 4096) {
            if (lo < hi_excl) {
              state[uai].mark_range_live(lo, static_cast<uint64_t>(hi_excl - lo));
            }
          } else {
            state[uai].mark_all_live();
          }
          return;
        }
        if (has_valid_len && len_ci->getZExtValue() > 0) {
          if (auto proven = resolve_proven_as1_alloca_byte_range(ptr, len_ci->getZExtValue(), tctx, dl, ctx_inst, &DT,
                                                                 &lifetime_cache)) {
            if (static_cast<uint64_t>(proven->hi_excl - proven->lo) <= 4096) {
              state[proven->ai].mark_range_live(proven->lo, static_cast<uint64_t>(proven->hi_excl - proven->lo));
            } else {
              state[proven->ai].mark_all_live();
            }
            return;
          }
        }
        mark_escaped_if_aliases(ptr, idx);
      };

      std::vector<llvm::Instruction*> to_erase;
      for (size_t idx = insts.size(); idx-- > 0;) {
        llvm::Instruction* inst = insts[idx];

        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!tctx.resolve_ptr(si->getPointerOperand(), dl, ai, off)) {
            if (si->isAtomic()) {
              llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
              if (collect_bounded_ptr_targets(si->getPointerOperand(), dl, tctx, targets, /*extra_off=*/0, /*depth=*/0,
                                              &DT)) {
                for (const auto& [tai, toff] : targets) {
                  state[tai].mark_all_live();
                }
              } else if (auto* uai = tctx.find_underlying(si->getPointerOperand())) {
                state[uai].mark_all_live();
              } else {
                mark_escaped_if_aliases(si->getPointerOperand(), idx);
              }
            }
          } else if (si->isVolatile() || si->isAtomic()) {
            if (si->isAtomic()) state[ai].mark_all_live();
          } else {
            unsigned w = alloca_access_bytes(si->getValueOperand()->getType(), dl, 128);
            if (off >= 0 && w > 0 && off <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(w)) {
              DeadByteState& dst = state[ai];
              if (dst.is_range_all_dead(off, w)) {
                to_erase.push_back(si);
                ++eliminated;
              } else {
                dst.mark_range_dead(off, w);
              }
            } else {
              state[ai].mark_all_live();
            }
          }
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (tctx.resolve_ptr(msi->getRawDest(), dl, ai, off) && !msi->isVolatile()) {
            auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
            if (clen && off >= 0 && clen->getValue().getActiveBits() <= 64 && clen->getZExtValue() <= 4096) {
              uint64_t len = clen->getZExtValue();
              if (len <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - static_cast<uint64_t>(off)) {
                DeadByteState& dst = state[ai];
                if (dst.is_range_all_dead(off, len)) {
                  to_erase.push_back(msi);
                  ++eliminated;
                } else {
                  dst.mark_range_dead(off, len);
                }
              }
            }
          }
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (tctx.resolve_ptr(li->getPointerOperand(), dl, ai, off)) {
            if (li->isVolatile() || li->isAtomic()) {
              state[ai].mark_all_live();
            } else {
              unsigned w = alloca_access_bytes(li->getType(), dl, 4096);
              if (w > 0 && alloca_range_in_index_bounds(ai, off, w, dl)) {
                state[ai].mark_range_live(off, w);
              } else {
                state[ai].mark_all_live();
              }
            }
          } else {
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            const unsigned w = (li->isVolatile() || li->isAtomic()) ? 0 : alloca_access_bytes(li->getType(), dl, 4096);
            if (collect_bounded_ptr_targets(li->getPointerOperand(), dl, tctx, targets, /*extra_off=*/0, /*depth=*/0,
                                            &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (w > 0 && alloca_range_in_index_bounds(tai, toff, w, dl)) {
                  state[tai].mark_range_live(toff, w);
                } else {
                  state[tai].mark_all_live();
                }
              }
            } else if (auto* uai = tctx.find_underlying(li->getPointerOperand())) {
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (w > 0 && resolve_alloca_gep_byte_range(li->getPointerOperand(), uai, dl, w, lo, hi_excl, &bb) &&
                  static_cast<uint64_t>(hi_excl - lo) <= 4096) {
                if (lo < hi_excl) {
                  state[uai].mark_range_live(lo, static_cast<uint64_t>(hi_excl - lo));
                }
              } else {
                state[uai].mark_all_live();
              }
            } else if (w > 0 && li->getPointerAddressSpace() == kTargetAS) {
              if (auto proven = resolve_proven_as1_alloca_byte_range(li->getPointerOperand(), w, tctx, dl, li, &DT,
                                                                     &lifetime_cache)) {
                if (static_cast<uint64_t>(proven->hi_excl - proven->lo) <= 4096) {
                  state[proven->ai].mark_range_live(proven->lo, static_cast<uint64_t>(proven->hi_excl - proven->lo));
                } else {
                  state[proven->ai].mark_all_live();
                }
              } else {
                mark_escaped_if_aliases(li->getPointerOperand(), idx);
              }
            } else {
              mark_escaped_if_aliases(li->getPointerOperand(), idx);
            }
          }
        } else if (auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(inst)) {
          if (mti->isVolatile()) {
            if (auto* dai = tctx.find_underlying(mti->getRawDest())) state[dai].mark_all_live();
            if (auto* sai = tctx.find_underlying(mti->getRawSource())) state[sai].mark_all_live();
            mark_escaped_all(idx);
          } else {
            mark_ptr_read_barrier(mti, mti->getRawSource(), mti->getLength(), idx);
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(inst)) {
          if (auto* uai = tctx.find_underlying(rmw->getPointerOperand())) {
            state[uai].mark_all_live();
          } else {
            mark_escaped_if_aliases(rmw->getPointerOperand(), idx);
          }
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(inst)) {
          if (auto* uai = tctx.find_underlying(cx->getPointerOperand())) {
            state[uai].mark_all_live();
          } else {
            mark_escaped_if_aliases(cx->getPointerOperand(), idx);
          }
        } else if (llvm::isa<llvm::FenceInst>(inst)) {
          mark_escaped_all(idx);
        } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(inst)) {
          auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
          if (ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                     ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end)) {
            continue;
          }
          llvm::Function* cal_f = cb->getCalledFunction();
          if (cal_f && cal_f->getName() == intrinsics::kClobberRange && cb->arg_size() >= 2) {
            mark_ptr_read_barrier(cb, cb->getArgOperand(0), cb->getArgOperand(1), idx);
          } else if (cb->mayReadFromMemory() && !cb->onlyAccessesInaccessibleMemory()) {
            for (const llvm::Use& arg : cb->args()) {
              if (auto* uai = tctx.find_underlying(arg.get())) {
                state[uai].mark_all_live();
              }
            }
            mark_escaped_all(idx);
          }
        }

        // If `inst` itself escapes `ai`, all stores above `inst` are live up to `inst`
        // (`ret` ends `ai`'s lifetime and cannot read stack bytes afterward).
        if (!llvm::isa<llvm::ReturnInst>(inst)) {
          for (const auto& [ai, eset] : tctx.escapes) {
            if (eset.contains(inst)) {
              state[ai].mark_all_live();
            }
          }
        }
      }

      for (llvm::Instruction* di : to_erase) {
        di->eraseFromParent();
      }
      if (!state.empty()) {
        for (auto it = state.begin(); it != state.end();) {
          if (!it->second.all_dead && it->second.bytes.empty()) {
            it = state.erase(it);
          } else {
            ++it;
          }
        }
        if (!state.empty()) {
          entry_states.try_emplace(&bb, std::move(state));
        }
      }
      visited_bbs.insert(&bb);
    }
  }
  return eliminated;
}

}  // namespace karyo::passes
