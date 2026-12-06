#include "pass_utils.hpp"

#include <karyo/llvm_lifter.hpp>

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <cstring>
#include <deque>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo {

using passes::compute_value_range64;
using passes::extract_const_target_va;
using passes::kLocalAS;
using passes::kTargetAS;
using passes::TargetWriteSummary;

uint32_t LiftedModule::fold_overlay_constants(const OverlayMap& overlay) {
  uint32_t folded = 0;
  std::vector<llvm::LoadInst*> to_erase;

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    TargetWriteSummary target_writes = TargetWriteSummary::collect(F, arch_);
    for (auto& BB : F) {
      for (auto& I : BB) {
        auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
        if (!li || li->isVolatile() || li->isAtomic()) continue;
        if (li->getPointerAddressSpace() != kTargetAS) continue;

        auto va = extract_const_target_va(li->getPointerOperand(), arch_);
        if (!va) continue;

        llvm::Type* lty = li->getType();
        if (auto* int_ty = llvm::dyn_cast<llvm::IntegerType>(lty)) {
          unsigned bits = int_ty->getBitWidth();
          if (bits == 8 || bits == 16 || bits == 32 || bits == 64) {
            if (target_writes.may_alias(li, *va, bits / 8)) continue;
            auto val = overlay.read_const_uint(*va, bits / 8);
            if (!val) continue;
            li->replaceAllUsesWith(llvm::ConstantInt::get(int_ty, *val, false));
            to_erase.push_back(li);
            ++folded;
          } else if (bits == 128) {
            if (target_writes.may_alias(li, *va, 16)) continue;
            auto lo = overlay.read_const_uint(*va, 8);
            auto hi = overlay.read_const_uint(*va + 8, 8);
            if (!lo || !hi) continue;
            uint64_t words[2] = {*lo, *hi};
            llvm::APInt ap(128, words);
            li->replaceAllUsesWith(llvm::ConstantInt::get(*ctx_, ap));
            to_erase.push_back(li);
            ++folded;
          }
        } else if (lty->isFloatTy()) {
          if (target_writes.may_alias(li, *va, 4)) continue;
          auto val = overlay.read_const_uint(*va, 4);
          if (!val) continue;
          llvm::APFloat apf(llvm::APFloat::IEEEsingle(), llvm::APInt(32, static_cast<uint32_t>(*val)));
          li->replaceAllUsesWith(llvm::ConstantFP::get(*ctx_, apf));
          to_erase.push_back(li);
          ++folded;
        } else if (lty->isDoubleTy()) {
          if (target_writes.may_alias(li, *va, 8)) continue;
          auto val = overlay.read_const_uint(*va, 8);
          if (!val) continue;
          llvm::APFloat apf(llvm::APFloat::IEEEdouble(), llvm::APInt(64, *val));
          li->replaceAllUsesWith(llvm::ConstantFP::get(*ctx_, apf));
          to_erase.push_back(li);
          ++folded;
        }
      }
    }
  }

  for (auto* li : to_erase) {
    li->eraseFromParent();
  }
  return folded;
}

uint32_t LiftedModule::promote_stack() {
  uint32_t promoted = 0;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;

    llvm::AllocaInst* stack_alloca = nullptr;
    uint64_t stack_size = 0;
    for (auto& I : F.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getName().starts_with("karyo_stack")) {  // KARYO-ALLOW: LLVM IR alloca name prefix check
          if (auto* arr = llvm::dyn_cast<llvm::ArrayType>(ai->getAllocatedType())) {
            stack_alloca = ai;
            stack_size = arr->getNumElements();
            break;
          }
        }
      }
    }
    if (!stack_alloca || stack_size == 0) continue;

    std::unordered_map<llvm::Value*, std::optional<int64_t>> memo;
    std::unordered_set<llvm::Value*> visiting;

    std::function<std::optional<int64_t>(llvm::Value*)> resolve_off = [&](llvm::Value* val) -> std::optional<int64_t> {
      if (auto it = memo.find(val); it != memo.end()) return it->second;
      if (!visiting.insert(val).second) return std::nullopt;

      std::optional<int64_t> res;
      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(val)) {
        llvm::Value* ptr = pti->getPointerOperand();
        llvm::APInt ap_off(64, 0);
        llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, ap_off, true);
        if (base == stack_alloca) {
          res = ap_off.getSExtValue();
        }
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(val)) {
        if (bo->getOpcode() == llvm::Instruction::Add) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            if (auto lhs = resolve_off(bo->getOperand(0))) res = *lhs + ci->getSExtValue();
          } else if (auto* ci0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            if (auto rhs = resolve_off(bo->getOperand(1))) res = *rhs + ci0->getSExtValue();
          }
        } else if (bo->getOpcode() == llvm::Instruction::Sub) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            if (auto lhs = resolve_off(bo->getOperand(0))) res = *lhs - ci->getSExtValue();
          }
        }
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(val)) {
        std::optional<int64_t> common;
        bool ok = phi->getNumIncomingValues() > 0;
        for (unsigned i = 0; i < phi->getNumIncomingValues() && ok; ++i) {
          llvm::Value* inc = phi->getIncomingValue(i);
          if (inc == phi) continue;
          auto sub = resolve_off(inc);
          if (!sub) {
            ok = false;
          } else if (!common) {
            common = *sub;
          } else if (*common != *sub) {
            ok = false;
          }
        }
        if (ok && common) res = common;
      }

      visiting.erase(val);
      memo[val] = res;
      return res;
    };

    auto extract_stack_ptr_off = [&](llvm::Value* ptr_op) -> std::optional<int64_t> {
      int64_t extra = 0;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_op)) {
        llvm::APInt ap(64, 0);
        if (!gep->accumulateConstantOffset(dl, ap)) return std::nullopt;
        extra += ap.getSExtValue();
        ptr_op = gep->getPointerOperand();
      }
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) {
        if (auto base_off = resolve_off(itp->getOperand(0))) {
          return *base_off + extra;
        }
      }
      return std::nullopt;
    };

    constexpr int64_t kEntryStackOff = 61440;
    const int64_t ptr_bytes = (arch_ == Arch::X86_64) ? 8 : 4;

    // Pre-scan positive-offset local stores (`>= kEntryStackOff`, e.g., Win64 home/shadow space spills)
    // and compute DominatorTree so caller stack arguments are only treated as local spills when
    // dominating stores cover the full loaded byte range.
    llvm::DominatorTree DT(F);
    struct PosStore {
      llvm::StoreInst* si;
      int64_t off;
      uint64_t sz;
    };
    std::vector<PosStore> pos_stores;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          if (auto off = extract_stack_ptr_off(si->getPointerOperand())) {
            if (*off >= kEntryStackOff) {
              uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
              pos_stores.push_back(PosStore{si, *off, sz});
            }
          }
        }
      }
    }
    auto has_dominating_local_store = [&](llvm::LoadInst* li, int64_t load_off, uint64_t load_sz) -> bool {
      for (uint64_t b = 0; b < load_sz; ++b) {
        int64_t byte_off = load_off + static_cast<int64_t>(b);
        bool covered = false;
        for (const auto& ps : pos_stores) {
          if (byte_off >= ps.off && byte_off < ps.off + static_cast<int64_t>(ps.sz) && DT.dominates(ps.si, li)) {
            covered = true;
            break;
          }
        }
        if (!covered) return false;
      }
      return load_sz > 0;
    };

    // Any caller-stack byte (`>= kEntryStackOff + ptr_bytes`) read by a load without a dominating
    // local store must stay in `caller_frame_base` (`addrspace(1)`) for all overlapping loads and
    // stores so conditional caller-stack stores are not split across `stack_alloca` and caller RAM.
    std::unordered_set<int64_t> caller_frame_bytes;
    for (auto& BB : F) {
      for (auto& I : BB) {
        auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
        if (!li || li->getPointerAddressSpace() != kTargetAS) continue;
        uint64_t access_sz = dl.getTypeStoreSize(li->getType());
        auto off = extract_stack_ptr_off(li->getPointerOperand());
        if (off && *off >= kEntryStackOff + ptr_bytes && !has_dominating_local_store(li, *off, access_sz)) {
          for (uint64_t b = 0; b < access_sz; ++b) {
            caller_frame_bytes.insert(*off + static_cast<int64_t>(b));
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
      llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(mod_.get(), llvm::Intrinsic::addressofreturnaddress,
                                                                {llvm::PointerType::get(*ctx_, 0)});
      caller_frame_base = eb.CreateCall(fn_aora, {}, "caller_sp_base");
      return caller_frame_base;
    };

    auto dyn_stack_offset_in_bounds = [&](int64_t base_off, llvm::Value* dyn_idx, uint64_t access_sz) -> bool {
      if (base_off < 0 || access_sz == 0 || access_sz > stack_size) return false;
      llvm::ConstantRange dyn_r = compute_value_range64(dyn_idx, dl, arch_, 8);
      llvm::ConstantRange full_r = dyn_r.add(llvm::ConstantRange(llvm::APInt(64, static_cast<uint64_t>(base_off))));
      if (full_r.isEmptySet() || full_r.isFullSet() || full_r.isWrappedSet()) return false;
      if (full_r.getUnsignedMax().ugt(stack_size - access_sz)) return false;
      if (!caller_frame_bytes.empty()) {
        uint64_t local_limit = static_cast<uint64_t>(kEntryStackOff + ptr_bytes);
        if (access_sz > local_limit || full_r.getUnsignedMax().ugt(local_limit - access_sz)) return false;
      }
      return true;
    };

    std::vector<llvm::Instruction*> to_erase;
    std::unordered_set<llvm::Instruction*> skipped_unbounded;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic()) continue;
          uint64_t access_sz = dl.getTypeStoreSize(li->getType());
          auto off = extract_stack_ptr_off(li->getPointerOperand());
          if (!off) {
            // Dynamic indexed local stack load: `inttoptr(add(stack_base_off, dyn_idx))`
            if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand())) {
              if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                  bo && bo->getOpcode() == llvm::Instruction::Add) {
                std::optional<int64_t> base_off;
                llvm::Value* dyn_idx = nullptr;
                if (auto o0 = resolve_off(bo->getOperand(0)); o0 && *o0 >= 0 && *o0 < kEntryStackOff) {
                  base_off = o0;
                  dyn_idx = bo->getOperand(1);
                } else if (auto o1 = resolve_off(bo->getOperand(1)); o1 && *o1 >= 0 && *o1 < kEntryStackOff) {
                  base_off = o1;
                  dyn_idx = bo->getOperand(0);
                }
                if (base_off && dyn_idx) {
                  if (dyn_stack_offset_in_bounds(*base_off, dyn_idx, access_sz)) {
                    llvm::IRBuilder<> B(li);
                    auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
                    llvm::Value* idx64 = (arch_ == Arch::X86) ? B.CreateSExtOrTrunc(dyn_idx, i64_ty)
                                                              : B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                    llvm::Value* full_off = B.CreateAdd(llvm::ConstantInt::get(i64_ty, *base_off), idx64);
                    llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca, full_off);
                    auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
                    if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
                      new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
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
          if (*off < 0) continue;

          // Caller stack arguments (`[esp + 4..]` on x86, `[rsp + 0x28..]` on x64) not locally spilled:
          // bind via `ptrtoint(@llvm.addressofreturnaddress()) + rel_off` -> `ptr` (addrspace(0)) so
          // host stack accesses stay in addrspace(0) while avoiding BasicAA OOB assumptions on the
          // return-address slot.
          if (*off >= kEntryStackOff + ptr_bytes &&
              (!has_dominating_local_store(li, *off, access_sz) || overlaps_caller_frame(*off, access_sz))) {
            llvm::IRBuilder<> B(li);
            auto* iptr_ty = (arch_ == Arch::X86_64) ? llvm::Type::getInt64Ty(*ctx_) : llvm::Type::getInt32Ty(*ctx_);
            llvm::Value* base_p = get_caller_frame_base();
            llvm::Value* base_int = B.CreatePtrToInt(base_p, iptr_ty, "caller_sp_int");
            llvm::Value* arg_int = B.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty, *off - kEntryStackOff));
            llvm::Value* arg_ptr = B.CreateIntToPtr(arg_int, llvm::PointerType::get(*ctx_, 0));
            auto* new_li = B.CreateAlignedLoad(li->getType(), arg_ptr, li->getAlign(), false);
            if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
            continue;
          }

          if (static_cast<uint64_t>(*off) + access_sz > stack_size) continue;

          llvm::IRBuilder<> B(li);
          llvm::Value* gep =
              B.CreateInBoundsGEP(i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), *off));
          auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
          if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
            new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
          }
          li->replaceAllUsesWith(new_li);
          to_erase.push_back(li);
          ++promoted;
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          uint64_t access_sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          auto off = extract_stack_ptr_off(si->getPointerOperand());
          if (off && *off >= kEntryStackOff + ptr_bytes && overlaps_caller_frame(*off, access_sz)) {
            llvm::IRBuilder<> B(si);
            auto* iptr_ty = (arch_ == Arch::X86_64) ? llvm::Type::getInt64Ty(*ctx_) : llvm::Type::getInt32Ty(*ctx_);
            llvm::Value* base_p = get_caller_frame_base();
            llvm::Value* base_int = B.CreatePtrToInt(base_p, iptr_ty, "caller_sp_int");
            llvm::Value* arg_int = B.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty, *off - kEntryStackOff));
            llvm::Value* arg_ptr = B.CreateIntToPtr(arg_int, llvm::PointerType::get(*ctx_, 0));
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), arg_ptr, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            to_erase.push_back(si);
            ++promoted;
            continue;
          }
          if (off && *off >= 0 && static_cast<uint64_t>(*off) + access_sz <= stack_size) {
            llvm::IRBuilder<> B(si);
            llvm::Value* gep =
                B.CreateInBoundsGEP(i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), *off));
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            to_erase.push_back(si);
            ++promoted;
            continue;
          }
          // Dynamic indexed local stack store: `inttoptr(add(stack_base_off, dyn_idx))`
          // (e.g. `mov [rsp + rcx], al` inside XOR string-decryptor loops after __chkstk).
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(si->getPointerOperand())) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                bo && bo->getOpcode() == llvm::Instruction::Add) {
              std::optional<int64_t> base_off;
              llvm::Value* dyn_idx = nullptr;
              if (auto o0 = resolve_off(bo->getOperand(0)); o0 && *o0 >= 0 && *o0 < kEntryStackOff) {
                base_off = o0;
                dyn_idx = bo->getOperand(1);
              } else if (auto o1 = resolve_off(bo->getOperand(1)); o1 && *o1 >= 0 && *o1 < kEntryStackOff) {
                base_off = o1;
                dyn_idx = bo->getOperand(0);
              }
              if (base_off && dyn_idx) {
                if (dyn_stack_offset_in_bounds(*base_off, dyn_idx, access_sz)) {
                  llvm::IRBuilder<> B(si);
                  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
                  llvm::Value* idx64 = (arch_ == Arch::X86) ? B.CreateSExtOrTrunc(dyn_idx, i64_ty)
                                                            : B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                  llvm::Value* full_off = B.CreateAdd(llvm::ConstantInt::get(i64_ty, *base_off), idx64);
                  llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca, full_off);
                  auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
                  if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
                    new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
                  }
                  to_erase.push_back(si);
                  ++promoted;
                } else {
                  skipped_unbounded.insert(si);
                }
              }
            }
          }
        }
      }
    }

    for (auto* inst : to_erase)
      inst->eraseFromParent();

    // Ensure any remaining dynamic `addrspace(1)` loads/stores derived from `stack_alloca`
    // (e.g. PHI-based `rep stosb` pointers) are rebound to `addrspace(0)` so `stack_alloca`
    // is never split across `addrspace(0)` and `addrspace(1)`.
    auto derives_from_stack = [&](llvm::Value* v) -> bool {
      std::unordered_set<llvm::Value*> seen;
      std::vector<llvm::Value*> work{v};
      while (!work.empty()) {
        llvm::Value* cur = work.back();
        work.pop_back();
        if (!cur || !seen.insert(cur).second) continue;
        if (cur == stack_alloca) return true;
        if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
          llvm::APInt ap_off(64, 0);
          if (pti->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, ap_off, true) == stack_alloca) {
            return true;
          }
        } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
          if (llvm::isa<llvm::LoadInst>(inst) || llvm::isa<llvm::CallBase>(inst)) continue;
          for (llvm::Value* op : inst->operands()) {
            if (llvm::isa<llvm::Instruction>(op) || llvm::isa<llvm::Operator>(op)) {
              work.push_back(op);
            }
          }
        }
      }
      return false;
    };
    auto* ptr0_ty = llvm::PointerType::get(*ctx_, 0);
    std::vector<llvm::Instruction*> cross_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
          if (li->isVolatile() || li->isAtomic() || skipped_unbounded.contains(li)) continue;
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0))) {
            llvm::IRBuilder<> B(li);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            auto* new_li = B.CreateAlignedLoad(li->getType(), p0, li->getAlign(), false);
            if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            li->replaceAllUsesWith(new_li);
            cross_erase.push_back(li);
            ++promoted;
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && si->getPointerAddressSpace() == kTargetAS) {
          if (si->isVolatile() || si->isAtomic() || skipped_unbounded.contains(si)) continue;
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(si->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0))) {
            llvm::IRBuilder<> B(si);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), p0, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            cross_erase.push_back(si);
            ++promoted;
          }
        }
      }
    }
    for (auto* inst : cross_erase) {
      inst->eraseFromParent();
    }
  }
  return promoted;
}

uint32_t LiftedModule::promote_memory_arena(VA base_va, uint32_t size, const std::string& alloca_name, bool zero_init) {
  if (size == 0) return 0;
  uint32_t promoted = 0;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);

  for (auto& F : *mod_) {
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
    if (!arena_alloca) {
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().begin());
      auto* arr_ty = llvm::ArrayType::get(i8_ty, size);
      arena_alloca = eb.CreateAlloca(arr_ty, nullptr, alloca_name);
      arena_alloca->setAlignment(llvm::Align(16));
      if (zero_init) {
        eb.CreateMemSet(arena_alloca, llvm::ConstantInt::get(i8_ty, 0), size, llvm::Align(16));
      }
    }

    auto match_arena_int = [&](llvm::Value* int_v, int64_t extra_const, uint64_t access_sz,
                               llvm::IRBuilder<>* B) -> llvm::Value* {
      if (!int_v || access_sz > size) return nullptr;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(int_v)) {
        if (ci->getValue().getActiveBits() > 64) return nullptr;
        uint64_t va = ci->getZExtValue() + static_cast<uint64_t>(extra_const);
        if (va >= base_va && (va - base_va) <= size - access_sz) {
          return llvm::ConstantInt::get(i64_ty, va - base_va);
        }
        return nullptr;
      }

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(int_v)) {
        bool is_add = (bo->getOpcode() == llvm::Instruction::Add);
        bool is_disjoint_or = (bo->getOpcode() == llvm::Instruction::Or) &&
                              llvm::haveNoCommonBitsSet(bo->getOperand(0), bo->getOperand(1), dl);
        if (is_add || is_disjoint_or) {
          for (unsigned side = 0; side < 2; ++side) {
            if (auto* c_base = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(side));
                c_base && c_base->getValue().getActiveBits() <= 64) {
              uint64_t bva = c_base->getZExtValue() + static_cast<uint64_t>(extra_const);
              if (bva >= base_va && (bva - base_va) < size) {
                llvm::Value* dyn_part = bo->getOperand(1 - side);
                uint64_t base_rel = bva - base_va;
                llvm::ConstantRange dyn_r = compute_value_range64(dyn_part, dl, arch_, 8);
                llvm::ConstantRange full_r = dyn_r.add(llvm::ConstantRange(llvm::APInt(64, base_rel)));
                // Provably in-bounds: every runtime offset + access_sz fits within [0, size].
                if (full_r.isEmptySet() || full_r.isFullSet() || full_r.isWrappedSet() ||
                    full_r.getUnsignedMax().ugt(size - access_sz)) {
                  continue;
                }
                if (!B) return dyn_part;  // Dry-run probe: do not emit IR
                if (dyn_part->getType() != i64_ty) {
                  dyn_part = (arch_ == Arch::X86) ? B->CreateSExtOrTrunc(dyn_part, i64_ty)
                                                  : B->CreateZExtOrTrunc(dyn_part, i64_ty);
                }
                return base_rel == 0 ? dyn_part : B->CreateAdd(dyn_part, llvm::ConstantInt::get(i64_ty, base_rel));
              }
            }
          }
        }
      }
      return nullptr;
    };

    auto unwrap_target_int = [&](llvm::Value* ptr_op, int64_t& extra_const) -> llvm::Value* {
      extra_const = 0;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_op)) {
        llvm::APInt ap(64, 0);
        if (!gep->accumulateConstantOffset(dl, ap)) return nullptr;
        extra_const += ap.getSExtValue();
        ptr_op = gep->getPointerOperand();
      }
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) return itp->getOperand(0);
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr_op)) {
        if (ce->getOpcode() == llvm::Instruction::IntToPtr) return ce->getOperand(0);
      }
      return nullptr;
    };

    auto match_arena_offset = [&](llvm::Value* ptr_op, uint64_t access_sz, llvm::IRBuilder<>& B) -> llvm::Value* {
      int64_t extra_const = 0;
      llvm::Value* int_v = unwrap_target_int(ptr_op, extra_const);
      return match_arena_int(int_v, extra_const, access_sz, &B);
    };

    struct SelectPtrSplit {
      llvm::Value* cond = nullptr;
      llvm::Value* t_int = nullptr;
      int64_t t_extra = 0;
      llvm::Value* f_int = nullptr;
      int64_t f_extra = 0;
    };

    auto match_select_ptr = [&](llvm::Value* ptr_op, uint64_t sz, SelectPtrSplit& out) -> bool {
      int64_t extra_const = 0;
      llvm::Value* int_v = unwrap_target_int(ptr_op, extra_const);
      if (auto* sel = llvm::dyn_cast_or_null<llvm::SelectInst>(int_v);
          sel && sel->getCondition()->getType()->isIntegerTy(1)) {
        bool t_in = match_arena_int(sel->getTrueValue(), extra_const, sz, nullptr) != nullptr;
        bool f_in = match_arena_int(sel->getFalseValue(), extra_const, sz, nullptr) != nullptr;
        if (t_in || f_in) {
          out =
              SelectPtrSplit{sel->getCondition(), sel->getTrueValue(), extra_const, sel->getFalseValue(), extra_const};
          return true;
        }
      }
      int64_t outer_extra = 0;
      llvm::Value* cur = ptr_op;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        llvm::APInt ap(64, 0);
        if (!gep->accumulateConstantOffset(dl, ap)) return false;
        outer_extra += ap.getSExtValue();
        cur = gep->getPointerOperand();
      }
      if (auto* psel = llvm::dyn_cast<llvm::SelectInst>(cur); psel && psel->getCondition()->getType()->isIntegerTy(1)) {
        int64_t te = 0;
        int64_t fe = 0;
        llvm::Value* ti = unwrap_target_int(psel->getTrueValue(), te);
        llvm::Value* fi = unwrap_target_int(psel->getFalseValue(), fe);
        if (ti && fi) {
          te += outer_extra;
          fe += outer_extra;
          bool t_in = match_arena_int(ti, te, sz, nullptr) != nullptr;
          bool f_in = match_arena_int(fi, fe, sz, nullptr) != nullptr;
          if (t_in || f_in) {
            out = SelectPtrSplit{psel->getCondition(), ti, te, fi, fe};
            return true;
          }
        }
      }
      return false;
    };

    std::vector<llvm::Instruction*> to_erase;
    std::vector<llvm::LoadInst*> select_loads_to_split;
    std::vector<llvm::StoreInst*> select_stores_to_split;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic()) continue;
          uint64_t sz = dl.getTypeStoreSize(li->getType());
          llvm::IRBuilder<> B(li);
          if (llvm::Value* rel_off = match_arena_offset(li->getPointerOperand(), sz, B)) {
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
            auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
          } else {
            SelectPtrSplit sp;
            if (match_select_ptr(li->getPointerOperand(), sz, sp)) {
              select_loads_to_split.push_back(li);
            }
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          llvm::IRBuilder<> B(si);
          if (llvm::Value* rel_off = match_arena_offset(si->getPointerOperand(), sz, B)) {
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
            B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
            to_erase.push_back(si);
            ++promoted;
          } else {
            SelectPtrSplit sp;
            if (match_select_ptr(si->getPointerOperand(), sz, sp)) {
              select_stores_to_split.push_back(si);
            }
          }
        }
      }
    }
    for (auto* inst : to_erase)
      inst->eraseFromParent();

    // Split mixed/predicated `select` loads so in-arena arms use `addrspace(0)` (unlocking SROA)
    // while out-of-arena arms stay in `addrspace(1)`.
    for (llvm::LoadInst* li : select_loads_to_split) {
      uint64_t sz = dl.getTypeStoreSize(li->getType());
      SelectPtrSplit sp;
      if (!match_select_ptr(li->getPointerOperand(), sz, sp)) continue;
      llvm::BasicBlock* orig_bb = li->getParent();
      llvm::BasicBlock* merge_bb = orig_bb->splitBasicBlock(li, orig_bb->getName() + ".asel.merge");
      llvm::BasicBlock* t_bb = llvm::BasicBlock::Create(*ctx_, "asel.t", &F, merge_bb);
      llvm::BasicBlock* f_bb = llvm::BasicBlock::Create(*ctx_, "asel.f", &F, merge_bb);
      orig_bb->getTerminator()->eraseFromParent();
      llvm::IRBuilder<> ob(orig_bb);
      ob.CreateCondBr(sp.cond, t_bb, f_bb);

      auto emit_arm = [&](llvm::BasicBlock* arm_bb, llvm::Value* arm_int, int64_t arm_extra) -> llvm::Value* {
        llvm::IRBuilder<> ab(arm_bb);
        llvm::Value* loaded = nullptr;
        if (llvm::Value* rel_off = match_arena_int(arm_int, arm_extra, sz, &ab)) {
          llvm::Value* gep = ab.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
          loaded = ab.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
        } else {
          llvm::Value* addr = arm_int;
          if (arm_extra != 0) {
            addr = ab.CreateAdd(addr, llvm::ConstantInt::get(addr->getType(), static_cast<uint64_t>(arm_extra)));
          }
          llvm::Value* ptr = ab.CreateIntToPtr(addr, llvm::PointerType::get(*ctx_, kTargetAS));
          loaded = ab.CreateAlignedLoad(li->getType(), ptr, li->getAlign(), false);
        }
        ab.CreateBr(merge_bb);
        return loaded;
      };

      llvm::Value* t_val = emit_arm(t_bb, sp.t_int, sp.t_extra);
      llvm::Value* f_val = emit_arm(f_bb, sp.f_int, sp.f_extra);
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
    for (llvm::StoreInst* si : select_stores_to_split) {
      uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
      SelectPtrSplit sp;
      if (!match_select_ptr(si->getPointerOperand(), sz, sp)) continue;
      llvm::BasicBlock* orig_bb = si->getParent();
      llvm::BasicBlock* merge_bb = orig_bb->splitBasicBlock(si, orig_bb->getName() + ".assel.merge");
      llvm::BasicBlock* t_bb = llvm::BasicBlock::Create(*ctx_, "assel.t", &F, merge_bb);
      llvm::BasicBlock* f_bb = llvm::BasicBlock::Create(*ctx_, "assel.f", &F, merge_bb);
      orig_bb->getTerminator()->eraseFromParent();
      llvm::IRBuilder<> ob(orig_bb);
      ob.CreateCondBr(sp.cond, t_bb, f_bb);

      auto emit_store_arm = [&](llvm::BasicBlock* arm_bb, llvm::Value* arm_int, int64_t arm_extra) {
        llvm::IRBuilder<> ab(arm_bb);
        if (llvm::Value* rel_off = match_arena_int(arm_int, arm_extra, sz, &ab)) {
          llvm::Value* gep = ab.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
          ab.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
        } else {
          llvm::Value* addr = arm_int;
          if (arm_extra != 0) {
            addr = ab.CreateAdd(addr, llvm::ConstantInt::get(addr->getType(), static_cast<uint64_t>(arm_extra)));
          }
          llvm::Value* ptr = ab.CreateIntToPtr(addr, llvm::PointerType::get(*ctx_, kTargetAS));
          ab.CreateAlignedStore(si->getValueOperand(), ptr, si->getAlign(), false);
        }
        ab.CreateBr(merge_bb);
      };

      emit_store_arm(t_bb, sp.t_int, sp.t_extra);
      emit_store_arm(f_bb, sp.f_int, sp.f_extra);
      si->eraseFromParent();
      ++promoted;
    }
  }
  return promoted;
}

uint32_t LiftedModule::forward_alloca_loads() {
  if (!mod_) return 0;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  if (!dl.isLittleEndian()) return 0;

  auto collect_escapes = [](llvm::AllocaInst* ai) -> std::unordered_set<llvm::Instruction*> {
    std::unordered_set<llvm::Instruction*> escapes;
    std::vector<llvm::Value*> work{ai};
    std::unordered_set<llvm::Value*> seen{ai};
    while (!work.empty()) {
      llvm::Value* cur = work.back();
      work.pop_back();
      for (llvm::Use& u : cur->uses()) {
        llvm::User* usr = u.getUser();
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          if (seen.insert(gep).second) work.push_back(gep);
        } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
          if (seen.insert(bc).second) work.push_back(bc);
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(usr)) {
          if (li->getPointerOperand() != cur) escapes.insert(li);
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          if (si->getPointerOperand() != cur || si->getValueOperand() == cur) escapes.insert(si);
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
          if (msi->getRawDest() != cur) escapes.insert(msi);
        } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(usr)) {
          auto id = ii->getIntrinsicID();
          if (id != llvm::Intrinsic::lifetime_start && id != llvm::Intrinsic::lifetime_end) {
            escapes.insert(ii);
          }
        } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(usr)) {
          escapes.insert(inst);
        } else {
          // ConstantExpr or non-instruction use: treat as escaped from entry.
          escapes.insert(ai);
        }
      }
    }
    return escapes;
  };

  auto byte_width_of = [](llvm::Type* t) -> unsigned {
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
  };

  struct ByteVal {
    bool is_const = false;
    uint8_t cbyte = 0;
    llvm::Value* src = nullptr;
    uint8_t src_byte = 0;
  };

  uint32_t forwarded = 0;
  for (llvm::Function& fn : *mod_) {
    if (fn.isDeclaration() || fn.empty()) continue;

    std::unordered_set<llvm::AllocaInst*> tracked;
    std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::Instruction*>> alloca_escapes;
    std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::BasicBlock*>> escaped_on_entry;
    for (llvm::Instruction& inst : fn.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
        auto escs = collect_escapes(ai);
        if (escs.contains(ai)) continue;  // ConstantExpr / unknown escape from entry
        tracked.insert(ai);
        if (!escs.empty()) {
          // BFS from successors of each escaping instruction's block to find all blocks
          // where `ai` is already escaped upon block entry.
          std::unordered_set<llvm::BasicBlock*> esc_entry;
          std::deque<llvm::BasicBlock*> q;
          for (llvm::Instruction* e : escs) {
            for (llvm::BasicBlock* succ : llvm::successors(e->getParent())) {
              if (esc_entry.insert(succ).second) q.push_back(succ);
            }
          }
          while (!q.empty()) {
            llvm::BasicBlock* cur_bb = q.front();
            q.pop_front();
            for (llvm::BasicBlock* succ : llvm::successors(cur_bb)) {
              if (esc_entry.insert(succ).second) q.push_back(succ);
            }
          }
          alloca_escapes[ai] = std::move(escs);
          escaped_on_entry[ai] = std::move(esc_entry);
        }
      }
    }
    if (tracked.empty()) continue;

    auto resolve_ptr = [&](llvm::Value* ptr, llvm::AllocaInst*& out_ai, int64_t& out_off) -> bool {
      llvm::APInt off(dl.getIndexTypeSizeInBits(ptr->getType()), 0);
      llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
      if (!ai || !tracked.contains(ai)) return false;
      out_ai = ai;
      out_off = off.getSExtValue();
      return true;
    };

    auto find_underlying_tracked = [&](llvm::Value* ptr) -> llvm::AllocaInst* {
      llvm::Value* base = ptr->stripPointerCastsAndAliases();
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
        base = gep->getPointerOperand()->stripPointerCastsAndAliases();
      }
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
      return (ai && tracked.contains(ai)) ? ai : nullptr;
    };

    for (llvm::BasicBlock& bb : fn) {
      std::unordered_map<llvm::AllocaInst*, std::map<int64_t, ByteVal>> state;
      std::unordered_set<llvm::AllocaInst*> currently_escaped;
      for (const auto& [ai, bset] : escaped_on_entry) {
        if (bset.contains(&bb)) currently_escaped.insert(ai);
      }
      std::vector<llvm::LoadInst*> to_erase;

      for (llvm::Instruction& inst : bb) {
        // Flip any alloca whose escaping instruction executes here.
        for (const auto& [ai, eset] : alloca_escapes) {
          if (eset.contains(&inst)) currently_escaped.insert(ai);
        }
        if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
          if (!llvm::isa<llvm::MemSetInst>(cb)) {
            auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
            bool is_lifetime = ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                                      ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end);
            if (!is_lifetime && !cb->doesNotAccessMemory() && !cb->onlyReadsMemory()) {
              for (llvm::AllocaInst* eai : currently_escaped)
                state[eai].clear();
            }
          }
        }
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!resolve_ptr(si->getPointerOperand(), ai, off)) {
            if (auto* uai = find_underlying_tracked(si->getPointerOperand())) {
              state[uai].clear();
            } else {
              // Store through an arbitrary/addrspace(1) pointer may alias any currently-escaped alloca.
              for (llvm::AllocaInst* eai : currently_escaped)
                state[eai].clear();
            }
            continue;
          }
          llvm::Value* val = si->getValueOperand();
          unsigned w = byte_width_of(val->getType());
          if (si->isVolatile() || si->isAtomic() || off < 0 || w == 0) {
            state[ai].clear();
            continue;
          }
          auto& bmap = state[ai];
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(val)) {
            const llvm::APInt& cv = ci->getValue();
            for (unsigned k = 0; k < w; ++k) {
              uint8_t byte_v = static_cast<uint8_t>(cv.lshr(k * 8).trunc(8).getZExtValue());
              bmap[off + k] = ByteVal{true, byte_v, nullptr, 0};
            }
          } else {
            for (unsigned k = 0; k < w; ++k) {
              bmap[off + k] = ByteVal{false, 0, val, static_cast<uint8_t>(k)};
            }
          }
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!resolve_ptr(msi->getRawDest(), ai, off)) {
            if (auto* uai = find_underlying_tracked(msi->getRawDest())) state[uai].clear();
            continue;
          }
          auto* cval = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue());
          auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
          if (!cval || !clen || off < 0 || clen->getZExtValue() > 4096) {
            state[ai].clear();
            continue;
          }
          uint8_t fill = static_cast<uint8_t>(cval->getZExtValue());
          uint64_t len = clen->getZExtValue();
          auto& bmap = state[ai];
          for (uint64_t k = 0; k < len; ++k) {
            bmap[off + static_cast<int64_t>(k)] = ByteVal{true, fill, nullptr, 0};
          }
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          if (li->isVolatile() || li->isAtomic()) continue;
          unsigned w = byte_width_of(li->getType());
          if (w == 0) continue;
          unsigned bits = w * 8;
          auto* wide_ity = llvm::Type::getIntNTy(*ctx_, bits);
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!resolve_ptr(li->getPointerOperand(), ai, off) || off < 0) continue;
          auto sit = state.find(ai);
          if (sit == state.end()) continue;
          const auto& bmap = sit->second;
          bool all_known = true;
          std::array<ByteVal, 16> bytes{};
          for (unsigned k = 0; k < w; ++k) {
            auto bit = bmap.find(off + k);
            if (bit == bmap.end()) {
              all_known = false;
              break;
            }
            bytes[k] = bit->second;
          }
          if (!all_known) continue;

          llvm::IRBuilder<> ir(li);
          llvm::APInt const_acc(bits, 0);
          llvm::Value* dyn_acc = nullptr;
          unsigned k = 0;
          while (k < w) {
            if (bytes[k].is_const) {
              const_acc |= llvm::APInt(bits, bytes[k].cbyte).shl(k * 8);
              ++k;
              continue;
            }
            llvm::Value* src = bytes[k].src;
            unsigned src_start = bytes[k].src_byte;
            unsigned run = 1;
            while (k + run < w && !bytes[k + run].is_const && bytes[k + run].src == src &&
                   bytes[k + run].src_byte == src_start + run) {
              ++run;
            }
            llvm::Value* piece = src;
            if (piece->getType()->isVectorTy()) {
              unsigned sbits = static_cast<unsigned>(dl.getTypeSizeInBits(piece->getType()).getFixedValue());
              piece = ir.CreateBitCast(piece, llvm::Type::getIntNTy(*ctx_, sbits));
            }
            if (src_start > 0) {
              piece = ir.CreateLShr(piece, llvm::ConstantInt::get(piece->getType(), src_start * 8));
            }
            auto* run_ty = llvm::Type::getIntNTy(*ctx_, run * 8);
            if (piece->getType() != run_ty) {
              piece = ir.CreateTrunc(piece, run_ty);
            }
            if (piece->getType() != wide_ity) {
              piece = ir.CreateZExt(piece, wide_ity);
            }
            if (k > 0) {
              piece = ir.CreateShl(piece, llvm::ConstantInt::get(wide_ity, k * 8));
            }
            dyn_acc = dyn_acc ? ir.CreateOr(dyn_acc, piece) : piece;
            k += run;
          }

          llvm::Value* repl = nullptr;
          if (!dyn_acc) {
            repl = llvm::ConstantInt::get(*ctx_, const_acc);
          } else if (!const_acc.isZero()) {
            repl = ir.CreateOr(dyn_acc, llvm::ConstantInt::get(*ctx_, const_acc));
          } else {
            repl = dyn_acc;
          }
          if (li->getType()->isVectorTy()) {
            repl = ir.CreateBitCast(repl, li->getType());
          }
          li->replaceAllUsesWith(repl);
          to_erase.push_back(li);
          ++forwarded;
        }
      }
      for (llvm::LoadInst* li : to_erase)
        li->eraseFromParent();
    }
  }
  return forwarded;
}

namespace passes {

uint32_t localize_stack_frame_in_module(llvm::Module& mod, Arch arch) {
  auto* nmd = mod.getNamedMetadata("karyo.local_frame");
  if (!nmd || nmd->getNumOperands() == 0) return 0;
  auto* md = nmd->getOperand(0);
  if (!md || md->getNumOperands() < 5) return 0;

  auto get_u64 = [](const llvm::MDOperand& op, uint64_t& out) -> bool {
    if (auto* cam = llvm::dyn_cast_or_null<llvm::ConstantAsMetadata>(op.get())) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue()); ci && ci->getBitWidth() <= 64) {
        out = ci->getZExtValue();
        return true;
      }
    }
    return false;
  };
  VA stack_base = 0, stack_top = 0, frame_lo = 0, frame_hi = 0;
  if (!get_u64(md->getOperand(0), stack_base) || !get_u64(md->getOperand(1), stack_top) ||
      !get_u64(md->getOperand(2), frame_lo) || !get_u64(md->getOperand(3), frame_hi)) {
    return 0;
  }
  auto* name_mds = llvm::dyn_cast_or_null<llvm::MDString>(md->getOperand(4).get());
  if (!name_mds || stack_base >= stack_top) return 0;
  std::string alloca_name = name_mds->getString().str();

  llvm::LLVMContext& ctx = mod.getContext();
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* ptr0_ty = llvm::PointerType::get(ctx, 0);
  const uint64_t ptr_mask = (ptr_bits == 32) ? 0xFFFFFFFFULL : ~0ULL;

  auto update_md = [&](VA new_lo, VA new_hi, const std::string& new_name) {
    nmd->clearOperands();
    auto* c_sb = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, stack_base));
    auto* c_st = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, stack_top));
    auto* c_lo = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, new_lo));
    auto* c_hi = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, new_hi));
    auto* s_nm = llvm::MDString::get(ctx, new_name);
    nmd->addOperand(llvm::MDNode::get(ctx, {c_sb, c_st, c_lo, c_hi, s_nm}));
  };

  auto is_neg_stack_const_user = [](const llvm::Instruction& inst) -> bool {
    unsigned opc = inst.getOpcode();
    return opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Select ||
           opc == llvm::Instruction::PHI;
  };

  llvm::Function* fn = nullptr;
  for (auto& F : mod) {
    if (!F.isDeclaration() && !F.empty()) {
      fn = &F;
      break;
    }
  }
  if (!fn) return 0;

  std::set<VA> live_stack_vas;
  for (auto& BB : *fn) {
    for (auto& I : BB) {
      auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
      auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
      for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
        if (sw_inst && oi >= 2) continue;
        if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
          continue;
        }
        llvm::Value* opv = I.getOperand(oi);
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(opv)) {
          if (ci->getBitWidth() == ptr_bits) {
            uint64_t v = ci->getZExtValue();
            if (v >= stack_base && v < stack_top) {
              live_stack_vas.insert(v);
            } else if (is_neg_stack_const_user(I)) {
              uint64_t neg_v = (0ULL - v) & ptr_mask;
              if (neg_v >= stack_base && neg_v < stack_top) {
                live_stack_vas.insert(neg_v);
              }
            }
          }
        } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(opv)) {
          if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
              uint64_t v = ci->getZExtValue();
              if (v >= stack_base && v < stack_top) {
                live_stack_vas.insert(v);
              }
            }
          }
        }
      }
    }
  }

  auto find_entry_alloca = [&](llvm::StringRef nm) -> llvm::AllocaInst* {
    if (nm.empty()) return nullptr;
    for (auto& I : fn->getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == nm) {
        return ai;
      }
    }
    return nullptr;
  };

  llvm::AllocaInst* frame_alloca = nullptr;
  if (!alloca_name.empty()) {
    frame_alloca = find_entry_alloca(alloca_name);
  }
  if (!frame_alloca && live_stack_vas.empty()) {
    return 0;
  }

  uint32_t changes = 0;

  if (!frame_alloca) {
    // Reuse a live stack arena alloca whenever it covers all surviving synthetic stack VAs
    // so stack accesses are never split across two distinct allocas.
    if (alloca_name.empty() && frame_hi > frame_lo) {
      llvm::AllocaInst* live_stk = find_entry_alloca("karyo_cstack");
      if (!live_stk) live_stk = find_entry_alloca("stack");
      if (live_stk && *live_stack_vas.begin() >= frame_lo && *live_stack_vas.rbegin() < frame_hi) {
        frame_alloca = live_stk;
        alloca_name = frame_alloca->getName().str();
        update_md(frame_lo, frame_hi, alloca_name);
      }
    }
    if (!frame_alloca) {
      llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().getFirstInsertionPt());
      frame_lo = (*live_stack_vas.begin()) & ~0xFULL;
      VA min_hi = ((*live_stack_vas.rbegin()) + 64ULL + 0xFULL) & ~0xFULL;
      frame_hi = std::max<VA>(stack_top, min_hi);
      auto* frame_ty = llvm::ArrayType::get(i8_ty, frame_hi - frame_lo);
      frame_alloca = eb.CreateAlloca(frame_ty, nullptr, "karyo_local_frame");
      frame_alloca->setAlignment(llvm::Align(16));
      alloca_name = frame_alloca->getName().str();
      update_md(frame_lo, frame_hi, alloca_name);
      ++changes;
    }
  } else if (!live_stack_vas.empty() && (*live_stack_vas.begin() < frame_lo || *live_stack_vas.rbegin() >= frame_hi)) {
    // Grow an existing local frame alloca cleanly if post-optimization unfolded a wider stack offset.
    VA new_lo = std::min<VA>(frame_lo, (*live_stack_vas.begin()) & ~0xFULL);
    VA min_hi = ((*live_stack_vas.rbegin()) + 64ULL + 0xFULL) & ~0xFULL;
    VA new_hi = std::max<VA>({frame_hi, stack_top, min_hi});
    std::vector<llvm::Instruction*> dead_lifetimes;
    for (llvm::User* u : frame_alloca->users()) {
      if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u)) {
        auto id = ii->getIntrinsicID();
        if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) {
          dead_lifetimes.push_back(ii);
        }
      }
    }
    for (llvm::Instruction* dl_inst : dead_lifetimes) {
      dl_inst->eraseFromParent();
    }
    llvm::IRBuilder<> eb(frame_alloca);
    auto* new_alloca = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, new_hi - new_lo), nullptr, "karyo_local_frame");
    new_alloca->setAlignment(llvm::Align(16));
    llvm::Value* shifted =
        (new_lo < frame_lo) ? eb.CreateInBoundsGEP(i8_ty, new_alloca, llvm::ConstantInt::get(i64_ty, frame_lo - new_lo))
                            : static_cast<llvm::Value*>(new_alloca);
    frame_alloca->replaceAllUsesWith(shifted);
    new_alloca->takeName(frame_alloca);
    frame_alloca->eraseFromParent();
    frame_alloca = new_alloca;
    frame_lo = new_lo;
    frame_hi = new_hi;
    alloca_name = frame_alloca->getName().str();
    update_md(frame_lo, frame_hi, alloca_name);
    ++changes;
  }

  llvm::Instruction* frame_base_inst = nullptr;
  for (llvm::User* u : frame_alloca->users()) {
    if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(u);
        pti && pti->getParent() == &fn->getEntryBlock() && pti->getType() == iptr_ty) {
      frame_base_inst = pti;
      break;
    }
  }

  std::unordered_set<llvm::Instruction*> generated_frame_insts;
  if (frame_base_inst) generated_frame_insts.insert(frame_base_inst);

  auto get_frame_base_int = [&]() -> llvm::Value* {
    if (frame_base_inst) return frame_base_inst;
    llvm::IRBuilder<> eb(frame_alloca->getNextNode());
    frame_base_inst = llvm::cast<llvm::Instruction>(eb.CreatePtrToInt(frame_alloca, iptr_ty, "local_frame_base"));
    generated_frame_insts.insert(frame_base_inst);
    return frame_base_inst;
  };

  std::unordered_map<VA, llvm::Value*> stk_int_vals;
  auto get_stk_int = [&](VA sva) -> llvm::Value* {
    if (auto it = stk_int_vals.find(sva); it != stk_int_vals.end()) return it->second;
    llvm::Value* base_v = get_frame_base_int();
    llvm::IRBuilder<> eb(llvm::cast<llvm::Instruction>(base_v)->getNextNode());
    llvm::Value* val =
        (sva == frame_lo) ? base_v : eb.CreateAdd(base_v, llvm::ConstantInt::get(iptr_ty, sva - frame_lo));
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(val)) generated_frame_insts.insert(inst);
    stk_int_vals[sva] = val;
    return val;
  };

  std::unordered_map<VA, llvm::Value*> neg_stk_int_vals;
  auto get_neg_stk_int = [&](VA sva) -> llvm::Value* {
    if (auto it = neg_stk_int_vals.find(sva); it != neg_stk_int_vals.end()) return it->second;
    llvm::Value* base_v = get_frame_base_int();
    llvm::IRBuilder<> eb(llvm::cast<llvm::Instruction>(base_v)->getNextNode());
    // Rewrite `-sva` as `(frame_lo - sva) - frame_base_int` so `sva_a + (-sva_b)` cancels `frame_base_int`.
    llvm::Value* val = eb.CreateSub(llvm::ConstantInt::get(iptr_ty, frame_lo - sva), base_v);
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(val)) generated_frame_insts.insert(inst);
    neg_stk_int_vals[sva] = val;
    return val;
  };

  if (!live_stack_vas.empty()) {
    llvm::IRBuilder<> eb(frame_alloca->getNextNode());
    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : *fn) {
      for (auto& I : BB) {
        if (generated_frame_insts.contains(&I)) continue;
        // Rewrite direct ConstantExpr::IntToPtr loads/stores (in either addrspace(0) or addrspace(1))
        // into `addrspace(0)` GEPs on `frame_alloca`.
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ld->getPointerOperand());
              ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
              VA v = ci->getZExtValue();
              if (live_stack_vas.contains(v)) {
                llvm::IRBuilder<> B(ld);
                llvm::Value* gep =
                    B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                auto* nld = B.CreateAlignedLoad(ld->getType(), gep, ld->getAlign(), ld->isVolatile());
                ld->replaceAllUsesWith(nld);
                to_erase.push_back(ld);
                ++changes;
                continue;
              }
            }
          }
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(st->getPointerOperand());
              ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
              VA v = ci->getZExtValue();
              if (live_stack_vas.contains(v)) {
                llvm::IRBuilder<> B(st);
                llvm::Value* gep =
                    B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                B.CreateAlignedStore(st->getValueOperand(), gep, st->getAlign(), st->isVolatile());
                to_erase.push_back(st);
                ++changes;
                continue;
              }
            }
          }
        }

        auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
        auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
        for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
          if (sw_inst && oi >= 2) continue;
          if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
            continue;
          }
          llvm::Value* opv = I.getOperand(oi);
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(opv)) {
            if (ci->getBitWidth() == ptr_bits) {
              VA v = ci->getZExtValue();
              if (live_stack_vas.contains(v)) {
                llvm::Value* repl = get_stk_int(v);
                if (&I != repl) {
                  I.setOperand(oi, repl);
                  ++changes;
                }
              } else if (is_neg_stack_const_user(I)) {
                VA neg_v = (0ULL - v) & ptr_mask;
                if (live_stack_vas.contains(neg_v)) {
                  llvm::Value* repl = get_neg_stk_int(neg_v);
                  if (&I != repl) {
                    I.setOperand(oi, repl);
                    ++changes;
                  }
                }
              }
            }
          } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(opv)) {
            if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
                VA v = ci->getZExtValue();
                if (live_stack_vas.contains(v)) {
                  llvm::Value* gep =
                      eb.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                  if (gep->getType() == ce->getType()) {
                    I.setOperand(oi, gep);
                  } else {
                    I.setOperand(oi, eb.CreateIntToPtr(get_stk_int(v), ce->getType()));
                  }
                  ++changes;
                }
              }
            }
          }
        }
      }
    }
    for (llvm::Instruction* dead : to_erase) {
      dead->eraseFromParent();
    }
  }

  // Convert any `addrspace(1)` loads/stores whose pointer is derived from `frame_alloca` /
  // `frame_base_int` (including GEP or Select wrappers) into `addrspace(0)` loads/stores.
  auto derives_from_frame = [&](llvm::Value* v) -> bool {
    std::unordered_set<llvm::Value*> seen;
    std::vector<llvm::Value*> work{v};
    while (!work.empty()) {
      llvm::Value* cur = work.back();
      work.pop_back();
      if (!cur || !seen.insert(cur).second) continue;
      if (cur == frame_alloca || (frame_base_inst && cur == frame_base_inst)) return true;
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
        if (llvm::isa<llvm::LoadInst>(inst) || llvm::isa<llvm::CallBase>(inst)) continue;
        for (llvm::Value* op : inst->operands()) {
          if (llvm::isa<llvm::Instruction>(op) || llvm::isa<llvm::Operator>(op)) {
            work.push_back(op);
          }
        }
      }
    }
    return false;
  };
  auto rewrite_as1_ptr_to_as0 = [&](llvm::Value* ptr_op, llvm::IRBuilder<>& B, auto& self, int depth) -> llvm::Value* {
    if (!ptr_op || depth > 12) return nullptr;
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) {
      if (derives_from_frame(itp->getOperand(0))) {
        return B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
      }
      return nullptr;
    }
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr_op); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
        VA v = ci->getZExtValue();
        if (v >= frame_lo && v < frame_hi) {
          return B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
        }
      }
      return nullptr;
    }
    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_op)) {
      llvm::Value* base0 = self(gep->getPointerOperand(), B, self, depth + 1);
      if (!base0) return nullptr;
      llvm::SmallVector<llvm::Value*, 4> idxs(gep->idx_begin(), gep->idx_end());
      return B.CreateGEP(gep->getSourceElementType(), base0, idxs);
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(ptr_op)) {
      llvm::Value* t0 = self(sel->getTrueValue(), B, self, depth + 1);
      llvm::Value* f0 = self(sel->getFalseValue(), B, self, depth + 1);
      if (t0 && f0) {
        return B.CreateSelect(sel->getCondition(), t0, f0);
      }
      return nullptr;
    }
    return nullptr;
  };

  std::vector<llvm::Instruction*> as_erase;
  for (auto& BB : *fn) {
    for (auto& I : BB) {
      if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I); ld && ld->getPointerAddressSpace() == kTargetAS) {
        llvm::IRBuilder<> B(ld);
        if (llvm::Value* p0 = rewrite_as1_ptr_to_as0(ld->getPointerOperand(), B, rewrite_as1_ptr_to_as0, 0)) {
          auto* nld = B.CreateAlignedLoad(ld->getType(), p0, ld->getAlign(), ld->isVolatile());
          ld->replaceAllUsesWith(nld);
          as_erase.push_back(ld);
          ++changes;
        }
      } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I); st && st->getPointerAddressSpace() == kTargetAS) {
        llvm::IRBuilder<> B(st);
        if (llvm::Value* p0 = rewrite_as1_ptr_to_as0(st->getPointerOperand(), B, rewrite_as1_ptr_to_as0, 0)) {
          B.CreateAlignedStore(st->getValueOperand(), p0, st->getAlign(), st->isVolatile());
          as_erase.push_back(st);
          ++changes;
        }
      }
    }
  }
  for (llvm::Instruction* dead : as_erase) {
    dead->eraseFromParent();
  }
  return changes;
}

}  // namespace passes

uint32_t LiftedModule::localize_stack_frame() {
  if (!mod_) return 0;
  return passes::localize_stack_frame_in_module(*mod_, arch_);
}

}  // namespace karyo
