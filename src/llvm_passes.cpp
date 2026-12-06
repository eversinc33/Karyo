#include <karyo/cobra_mba.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/z3_engine.hpp>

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
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/Local.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace karyo {

namespace {

constexpr unsigned kLocalAS = 0;   // Promotable registers, stack allocas, VM context
constexpr unsigned kTargetAS = 1;  // Target PE virtual memory (RAM / overlays)

llvm::ConstantRange compute_value_range_native(llvm::Value* v, const llvm::DataLayout& dl, unsigned depth) {
  if (!v || !v->getType()->isIntegerTy()) return llvm::ConstantRange::getFull(64);
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return llvm::ConstantRange::getFull(64);
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return llvm::ConstantRange(ci->getValue());
  }

  llvm::KnownBits kb = llvm::computeKnownBits(v, dl);
  llvm::ConstantRange base_r = llvm::ConstantRange::fromKnownBits(kb, /*isSigned=*/false);
  if (depth == 0) return base_r;

  llvm::ConstantRange rec_r = llvm::ConstantRange::getFull(bw);
  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    rec_r = compute_value_range_native(sel->getTrueValue(), dl, depth - 1)
                .unionWith(compute_value_range_native(sel->getFalseValue(), dl, depth - 1));
  } else if (auto* zext = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    if (zext->getSrcTy()->isIntegerTy() && zext->getSrcTy()->getIntegerBitWidth() < bw) {
      rec_r = compute_value_range_native(zext->getOperand(0), dl, depth - 1).zeroExtend(bw);
    }
  } else if (auto* sext = llvm::dyn_cast<llvm::SExtInst>(v)) {
    if (sext->getSrcTy()->isIntegerTy() && sext->getSrcTy()->getIntegerBitWidth() < bw) {
      rec_r = compute_value_range_native(sext->getOperand(0), dl, depth - 1).signExtend(bw);
    }
  } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bo->getOpcode() == llvm::Instruction::And) {
      const llvm::ConstantInt* mask = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
      if (!mask) mask = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
      if (mask && mask->getBitWidth() == bw && !mask->isMaxValue(false)) {
        rec_r = llvm::ConstantRange(llvm::APInt(bw, 0), mask->getValue() + 1);
      }
    } else if (bo->getOpcode() == llvm::Instruction::URem) {
      if (auto* divisor = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          divisor && divisor->getBitWidth() == bw && !divisor->isZero()) {
        rec_r = llvm::ConstantRange(llvm::APInt(bw, 0), divisor->getValue());
      }
    } else if (bo->getOpcode() == llvm::Instruction::Add) {
      rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1)
                  .add(compute_value_range_native(bo->getOperand(1), dl, depth - 1));
    } else if (bo->getOpcode() == llvm::Instruction::Sub) {
      rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1)
                  .sub(compute_value_range_native(bo->getOperand(1), dl, depth - 1));
    } else if (bo->getOpcode() == llvm::Instruction::Mul) {
      rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1)
                  .multiply(compute_value_range_native(bo->getOperand(1), dl, depth - 1));
    } else if (bo->getOpcode() == llvm::Instruction::Shl) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1).shl(llvm::ConstantRange(sh->getValue()));
      }
    } else if (bo->getOpcode() == llvm::Instruction::LShr) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1).lshr(llvm::ConstantRange(sh->getValue()));
      }
    }
  }
  llvm::ConstantRange merged = base_r.intersectWith(rec_r);
  return merged.isEmptySet() ? llvm::ConstantRange::getFull(bw) : merged;
}

llvm::ConstantRange compute_value_range64(llvm::Value* v, const llvm::DataLayout& dl, Arch arch, unsigned depth = 8) {
  if (!v || !v->getType()->isIntegerTy()) return llvm::ConstantRange::getFull(64);
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return llvm::ConstantRange::getFull(64);
  llvm::ConstantRange r = compute_value_range_native(v, dl, depth);
  if (r.isEmptySet()) return llvm::ConstantRange::getFull(64);
  if (bw < 64) {
    r = (arch == Arch::X86) ? r.signExtend(64) : r.zeroExtend(64);
  }
  return r;
}

// Trim whitespace helper
std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

// Resolve a constant target address from an addrspace(1) pointer operand
std::optional<VA> extract_const_target_va(const llvm::Value* ptr_val, Arch arch = Arch::X86_64) {
  auto mask_va = [arch](uint64_t v) -> VA { return (arch == Arch::X86) ? (v & 0xFFFFFFFFULL) : v; };
  if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr_val)) {
    if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
      if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0));
          ci && ci->getValue().getActiveBits() <= 64) {
        return mask_va(ci->getZExtValue());
      }
    }
  }
  if (const auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_val)) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0));
        ci && ci->getValue().getActiveBits() <= 64) {
      return mask_va(ci->getZExtValue());
    }
  }
  if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_val)) {
    if (auto base = extract_const_target_va(gep->getPointerOperand(), arch)) {
      if (gep->getNumIndices() == 1) {
        if (const auto* idx = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1)); idx && idx->getBitWidth() <= 64) {
          llvm::Type* src_ty = gep->getSourceElementType();
          if (src_ty->isIntegerTy(8)) {
            return mask_va(*base + static_cast<uint64_t>(idx->getSExtValue()));
          }
        }
      }
    }
  }
  return std::nullopt;
}

// Summarizes all instructions in a function that may write to target virtual
// memory (addrspace(1)), enabling sound CFG-order alias queries before folding overlay loads.
struct TargetWriteSummary {
  struct ConstWrite {
    const llvm::Instruction* inst;
    VA va;
    uint64_t bytes;
  };

  std::vector<const llvm::Instruction*> unknown_writes;
  std::vector<ConstWrite> const_writes;
  mutable std::unordered_map<const llvm::BasicBlock*, std::unordered_set<const llvm::BasicBlock*>> pred_cache;

  static TargetWriteSummary collect(const llvm::Function& F, Arch arch) {
    TargetWriteSummary summary;
    const llvm::DataLayout& dl = F.getParent()->getDataLayout();
    for (const auto& BB : F) {
      for (const auto& I : BB) {
        if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS) continue;
          if (auto s_va = extract_const_target_va(si->getPointerOperand(), arch)) {
            uint64_t s_bytes = dl.getTypeStoreSize(si->getValueOperand()->getType());
            if (s_bytes == 0) {
              summary.unknown_writes.push_back(&I);
            } else {
              summary.const_writes.push_back({&I, *s_va, s_bytes});
            }
          } else {
            summary.unknown_writes.push_back(&I);
          }
          continue;
        }
        if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          if (rmw->getPointerAddressSpace() == kTargetAS) {
            summary.unknown_writes.push_back(&I);
          }
          continue;
        }
        if (const auto* cmpx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
          if (cmpx->getPointerAddressSpace() == kTargetAS) {
            summary.unknown_writes.push_back(&I);
          }
          continue;
        }
        if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
          if (cb->doesNotAccessMemory() || cb->onlyReadsMemory()) continue;
          if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(cb)) {
            if (mi->getDestAddressSpace() != kTargetAS) continue;
            summary.unknown_writes.push_back(&I);
            continue;
          }
          if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
            if (ii->isLifetimeStartOrEnd()) continue;
          }
          if (const auto* callee = cb->getCalledFunction()) {
            if (callee->getName() == "karyo.jump_indirect") continue;
          }
          summary.unknown_writes.push_back(&I);
        }
      }
    }
    return summary;
  }

  const std::unordered_set<const llvm::BasicBlock*>& strict_predecessors(const llvm::BasicBlock* bb) const {
    auto it = pred_cache.find(bb);
    if (it != pred_cache.end()) return it->second;
    auto& reach = pred_cache[bb];
    std::queue<const llvm::BasicBlock*> q;
    for (const llvm::BasicBlock* p : llvm::predecessors(bb)) {
      if (reach.insert(p).second) q.push(p);
    }
    while (!q.empty()) {
      const llvm::BasicBlock* cur = q.front();
      q.pop();
      for (const llvm::BasicBlock* p : llvm::predecessors(cur)) {
        if (reach.insert(p).second) q.push(p);
      }
    }
    return reach;
  }

  bool write_may_precede(const llvm::Instruction* write_inst, const llvm::Instruction* load_inst) const {
    const llvm::BasicBlock* w_bb = write_inst->getParent();
    const llvm::BasicBlock* l_bb = load_inst->getParent();
    if (w_bb == l_bb && write_inst->comesBefore(load_inst)) return true;
    return strict_predecessors(l_bb).count(w_bb) > 0;
  }

  bool may_alias(const llvm::Instruction* load_inst, VA load_va, uint64_t load_bytes) const {
    if (unknown_writes.empty() && const_writes.empty()) return false;
    if (load_bytes == 0) return false;
    for (const llvm::Instruction* w : unknown_writes) {
      if (write_may_precede(w, load_inst)) return true;
    }
    VA load_end = (UINT64_MAX - load_va < load_bytes - 1) ? UINT64_MAX : (load_va + load_bytes - 1);
    for (const auto& cw : const_writes) {
      VA w_end = (UINT64_MAX - cw.va < cw.bytes - 1) ? UINT64_MAX : (cw.va + cw.bytes - 1);
      if (load_va <= w_end && cw.va <= load_end && write_may_precede(cw.inst, load_inst)) {
        return true;
      }
    }
    return false;
  }
};

}  // namespace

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

uint32_t LiftedModule::cleanup_partial_regs() {
  using namespace llvm::PatternMatch;
  uint32_t simplified = 0;

  std::deque<llvm::Instruction*> worklist;
  std::unordered_set<llvm::Instruction*> in_wl;
  auto push_inst = [&](llvm::Instruction* inst) {
    if (inst && in_wl.insert(inst).second) {
      worklist.push_back(inst);
    }
  };

  for (auto& F : *mod_) {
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

std::vector<DispatcherInfo> LiftedModule::find_dispatchers() const {
  std::vector<DispatcherInfo> results;
  for (const auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    for (const auto& BB : F) {
      for (const auto& phi : BB.phis()) {
        if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
        DispatcherInfo info;
        info.block_name = BB.hasName() ? BB.getName().str() : "";
        info.pred_count = phi.getNumIncomingValues();
        info.succ_count = BB.getTerminator()->getNumSuccessors();
        info.has_switch = llvm::isa<llvm::SwitchInst>(BB.getTerminator());
        info.state_phis.push_back(phi.hasName() ? phi.getName().str() : "");
        results.push_back(info);
        break;
      }
    }
  }
  return results;
}

uint32_t LiftedModule::specialize_paths(const PathSpecializeOptions& opts, const OverlayMap* overlay) {
  uint32_t total_bypassed = 0;

  // Hoist PassBuilder + analysis managers once so repeated specialization iterations
  // reuse the parsed cleanup pipeline instead of rebuilding LLVM pass infrastructure.
  llvm::PassBuilder PB;
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  llvm::ModulePassManager cleanup_mpm;
  if (auto err =
          PB.parsePassPipeline(cleanup_mpm, "function(mem2reg,simplifycfg,instcombine<no-verify-fixpoint>,adce)")) {
    llvm::consumeError(std::move(err));
  }

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    uint32_t bb_idx = 0;
    for (auto& BB : F) {
      if (!BB.hasName()) {
        BB.setName("bb_" + std::to_string(bb_idx++));
      } else {
        bb_idx++;
      }
      uint32_t phi_idx = 0;
      for (auto& phi : BB.phis()) {
        if (!phi.hasName()) {
          phi.setName("state_phi_" + std::to_string(phi_idx++));
        } else {
          phi_idx++;
        }
      }
    }
  }

  auto eval_binop = [](unsigned opc, const llvm::APInt& a, const llvm::APInt& b) -> std::optional<llvm::APInt> {
    switch (opc) {
      case llvm::Instruction::Add:
        return a + b;
      case llvm::Instruction::Sub:
        return a - b;
      case llvm::Instruction::Mul:
        return a * b;
      case llvm::Instruction::And:
        return a & b;
      case llvm::Instruction::Or:
        return a | b;
      case llvm::Instruction::Xor:
        return a ^ b;
      case llvm::Instruction::Shl:
        return a.shl(b);
      case llvm::Instruction::LShr:
        return a.lshr(b);
      case llvm::Instruction::AShr:
        return a.ashr(b);
      default:
        return std::nullopt;
    }
  };

  auto eval_dispatch = [&](llvm::BasicBlock* disp_bb, llvm::PHINode* state_phi, const llvm::APInt& state_val,
                           const TargetWriteSummary& target_writes,
                           llvm::BasicBlock* pred_bb = nullptr) -> llvm::BasicBlock* {
    std::unordered_map<llvm::Value*, llvm::APInt> env;
    std::unordered_map<llvm::AllocaInst*, llvm::APInt> alloca_env;
    env[state_phi] = state_val;

    if (pred_bb != nullptr) {
      llvm::BasicBlock* mid_bb = nullptr;
      if (auto* pbr = llvm::dyn_cast<llvm::BranchInst>(pred_bb->getTerminator())) {
        if (pbr->isUnconditional() && pbr->getSuccessor(0) != disp_bb) {
          mid_bb = pbr->getSuccessor(0);
        }
      }
      for (auto& other_phi : disp_bb->phis()) {
        if (&other_phi == state_phi) continue;
        int bidx = other_phi.getBasicBlockIndex(pred_bb);
        if (bidx >= 0) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(other_phi.getIncomingValue(bidx))) {
            env[&other_phi] = ci->getValue();
          }
        } else if (mid_bb != nullptr) {
          int midx = other_phi.getBasicBlockIndex(mid_bb);
          if (midx >= 0) {
            llvm::Value* mv = other_phi.getIncomingValue(midx);
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(mv)) {
              env[&other_phi] = ci->getValue();
            } else if (auto* mphi = llvm::dyn_cast<llvm::PHINode>(mv)) {
              if (mphi->getParent() == mid_bb) {
                int sidx = mphi->getBasicBlockIndex(pred_bb);
                if (sidx >= 0) {
                  if (auto* sci = llvm::dyn_cast<llvm::ConstantInt>(mphi->getIncomingValue(sidx))) {
                    env[&other_phi] = sci->getValue();
                  }
                }
              }
            }
          }
        }
      }

      auto scan_stores = [&](llvm::BasicBlock* b) {
        for (auto& pi : *b) {
          if (llvm::isa<llvm::CallBase>(&pi)) {
            alloca_env.clear();
          } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&pi)) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(si->getPointerOperand())) {
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(si->getValueOperand())) {
                alloca_env[ai] = ci->getValue();
              } else {
                alloca_env.erase(ai);
              }
            } else if (si->getPointerAddressSpace() == kLocalAS) {
              const llvm::Value* uo = llvm::getUnderlyingObject(si->getPointerOperand());
              if (auto* uai = llvm::dyn_cast_or_null<llvm::AllocaInst>(uo)) {
                alloca_env.erase(const_cast<llvm::AllocaInst*>(uai));
              } else {
                alloca_env.clear();
              }
            }
          }
        }
      };
      if (llvm::BasicBlock* sp = pred_bb->getSinglePredecessor()) {
        scan_stores(sp);
      }
      scan_stores(pred_bb);
    }

    auto get_val = [&](llvm::Value* v) -> std::optional<llvm::APInt> {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return ci->getValue();
      if (auto it = env.find(v); it != env.end()) return it->second;
      return std::nullopt;
    };

    auto resolve_target_ptr_va = [&](llvm::Value* ptr) -> std::optional<VA> {
      auto mask_va = [this](uint64_t v) -> VA { return (arch_ == Arch::X86) ? (v & 0xFFFFFFFFULL) : v; };
      if (auto va = extract_const_target_va(ptr, arch_)) return va;
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
        if (auto v = get_val(itp->getOperand(0))) return mask_va(v->getZExtValue());
      }
      if (auto v = get_val(ptr)) return mask_va(v->getZExtValue());
      return std::nullopt;
    };

    llvm::BasicBlock* cur = disp_bb;
    for (uint32_t step = 0; step < opts.max_hops && cur != nullptr; ++step) {
      if (cur != disp_bb) {
        bool pure_dispatch = true;
        for (auto& I : *cur) {
          if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            if (li->getPointerAddressSpace() == kLocalAS && llvm::isa<llvm::AllocaInst>(li->getPointerOperand())) {
              continue;
            }
            if (li->getPointerAddressSpace() == kTargetAS && overlay != nullptr && !li->isVolatile() &&
                !li->isAtomic() && li->getType()->isIntegerTy()) {
              if (auto va = resolve_target_ptr_va(li->getPointerOperand())) {
                uint32_t bsz = cur->getDataLayout().getTypeStoreSize(li->getType());
                if (bsz > 0 && bsz <= 8 && !target_writes.may_alias(li, *va, bsz)) {
                  if (auto r = overlay->read_const_uint(*va, bsz)) {
                    env[&I] = llvm::APInt(bsz * 8, *r);
                    continue;
                  }
                }
              }
            }
            pure_dispatch = false;
            break;
          }
          if (llvm::isa<llvm::PHINode>(&I) || llvm::isa<llvm::StoreInst>(&I) || llvm::isa<llvm::CallBase>(&I) ||
              llvm::isa<llvm::ReturnInst>(&I)) {
            pure_dispatch = false;
            break;
          }
        }
        if (!pure_dispatch) {
          return cur;
        }
      }

      bool all_insts_evaluated = true;
      for (auto& I : *cur) {
        if (llvm::isa<llvm::PHINode>(&I) || I.isTerminator()) continue;
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() == kLocalAS) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(li->getPointerOperand())) {
              if (auto it = alloca_env.find(ai); it != alloca_env.end()) {
                if (li->getType()->isIntegerTy() && li->getType()->getIntegerBitWidth() == it->second.getBitWidth()) {
                  env[&I] = it->second;
                  continue;
                }
              }
            }
          }
          if (li->getPointerAddressSpace() == kTargetAS && overlay != nullptr && !li->isVolatile() && !li->isAtomic() &&
              li->getType()->isIntegerTy()) {
            if (auto va = resolve_target_ptr_va(li->getPointerOperand())) {
              uint32_t bsz = cur->getDataLayout().getTypeStoreSize(li->getType());
              if (bsz > 0 && bsz <= 8 && !target_writes.may_alias(li, *va, bsz)) {
                if (auto r = overlay->read_const_uint(*va, bsz)) {
                  env[&I] = llvm::APInt(bsz * 8, *r);
                  continue;
                }
              }
            }
          }
          if (cur == disp_bb) return nullptr;
          return cur;
        } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(&I)) {
          if (auto v = get_val(itp->getOperand(0))) {
            env[&I] = *v;
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
          auto lhs = get_val(ic->getOperand(0));
          auto rhs = get_val(ic->getOperand(1));
          if (lhs && rhs) {
            bool r = llvm::ICmpInst::compare(*lhs, *rhs, ic->getPredicate());
            env[&I] = llvm::APInt(1, r ? 1 : 0);
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          auto lhs = get_val(bo->getOperand(0));
          auto rhs = get_val(bo->getOperand(1));
          if (lhs && rhs) {
            if (auto r = eval_binop(bo->getOpcode(), *lhs, *rhs)) {
              env[&I] = *r;
            } else {
              all_insts_evaluated = false;
            }
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
          auto c = get_val(sel->getCondition());
          auto tv = get_val(sel->getTrueValue());
          auto fv = get_val(sel->getFalseValue());
          if (c && tv && fv) {
            env[&I] = c->isOne() ? *tv : *fv;
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(&I)) {
          if (auto v = get_val(ze->getOperand(0))) {
            env[&I] = v->zext(ze->getDestTy()->getIntegerBitWidth());
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* se = llvm::dyn_cast<llvm::SExtInst>(&I)) {
          if (auto v = get_val(se->getOperand(0))) {
            env[&I] = v->sext(se->getDestTy()->getIntegerBitWidth());
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(&I)) {
          if (auto v = get_val(tr->getOperand(0))) {
            env[&I] = v->trunc(tr->getDestTy()->getIntegerBitWidth());
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&I)) {
          bool ok_ev = false;
          if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand())) {
            if (intr->arg_size() >= 2) {
              auto a = get_val(intr->getArgOperand(0));
              auto b = get_val(intr->getArgOperand(1));
              if (a && b) {
                bool ov = false;
                llvm::APInt res_ap(a->getBitWidth(), 0);
                ok_ev = true;
                switch (intr->getIntrinsicID()) {
                  case llvm::Intrinsic::uadd_with_overflow:
                    res_ap = a->uadd_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::sadd_with_overflow:
                    res_ap = a->sadd_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::usub_with_overflow:
                    res_ap = a->usub_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::ssub_with_overflow:
                    res_ap = a->ssub_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::umul_with_overflow:
                    res_ap = a->umul_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::smul_with_overflow:
                    res_ap = a->smul_ov(*b, ov);
                    break;
                  default:
                    ok_ev = false;
                    break;
                }
                if (ok_ev) {
                  env[&I] = (ev->getIndices()[0] == 0) ? res_ap : llvm::APInt(1, ov ? 1 : 0);
                }
              }
            }
          }
          if (!ok_ev) all_insts_evaluated = false;
        } else if (cur == disp_bb) {
          return nullptr;
        } else {
          return cur;
        }
      }

      if (cur != disp_bb) {
        if (!all_insts_evaluated) return cur;
        for (auto& I : *cur) {
          if (I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui->getParent() != cur) {
              return cur;
            }
          }
        }
      }

      llvm::Instruction* term = cur->getTerminator();
      if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
        auto cond = get_val(sw->getCondition());
        if (!cond) return cur == disp_bb ? nullptr : cur;
        auto* ci = llvm::ConstantInt::get(*ctx_, *cond);
        auto case_it = sw->findCaseValue(ci);
        llvm::BasicBlock* next = (case_it == sw->case_default()) ? sw->getDefaultDest() : case_it->getCaseSuccessor();
        if (next == disp_bb) return nullptr;
        if (!next->phis().empty()) return cur == disp_bb ? nullptr : cur;
        cur = next;
      } else if (auto* br = llvm::dyn_cast<llvm::BranchInst>(term)) {
        if (br->isUnconditional()) {
          llvm::BasicBlock* succ = br->getSuccessor(0);
          if (succ == disp_bb) return cur == disp_bb ? nullptr : cur;
          if (!succ->phis().empty()) return cur == disp_bb ? nullptr : cur;
          if (all_insts_evaluated &&
              cur->sizeWithoutDebug() == 1 + std::distance(cur->phis().begin(), cur->phis().end())) {
            cur = succ;
            continue;
          }
          return cur == disp_bb ? nullptr : cur;
        }
        auto cond = get_val(br->getCondition());
        if (!cond) return cur == disp_bb ? nullptr : cur;
        llvm::BasicBlock* next = cond->isOne() ? br->getSuccessor(0) : br->getSuccessor(1);
        if (next == disp_bb) return nullptr;
        if (!next->phis().empty()) return cur == disp_bb ? nullptr : cur;
        cur = next;
      } else {
        return cur == disp_bb ? nullptr : cur;
      }
    }
    return nullptr;
  };

  struct ExprNode {
    bool is_select = false;
    llvm::APInt val;
    llvm::Value* cond = nullptr;
    std::shared_ptr<ExprNode> t_branch;
    std::shared_ptr<ExprNode> f_branch;
  };

  std::function<std::shared_ptr<ExprNode>(unsigned, const std::shared_ptr<ExprNode>&, const std::shared_ptr<ExprNode>&,
                                          uint32_t&)>
      apply_binop = [&](unsigned op, const std::shared_ptr<ExprNode>& lhs, const std::shared_ptr<ExprNode>& rhs,
                        uint32_t& leaf_count) -> std::shared_ptr<ExprNode> {
    if (!lhs || !rhs) return nullptr;
    if (!lhs->is_select && !rhs->is_select) {
      leaf_count++;
      if (leaf_count > 8) return nullptr;
      llvm::APInt res;
      unsigned bits = std::max(lhs->val.getBitWidth(), rhs->val.getBitWidth());
      llvm::APInt lval = lhs->val;
      if (lval.getBitWidth() < bits) lval = lval.zext(bits);
      else if (lval.getBitWidth() > bits) lval = lval.trunc(bits);

      llvm::APInt rval = rhs->val;
      if (rval.getBitWidth() < bits) rval = rval.zext(bits);
      else if (rval.getBitWidth() > bits) rval = rval.trunc(bits);
      switch (op) {
        case llvm::Instruction::Add:
          res = lval + rval;
          break;
        case llvm::Instruction::Sub:
          res = lval - rval;
          break;
        case llvm::Instruction::Xor:
          res = lval ^ rval;
          break;
        case llvm::Instruction::And:
          res = lval & rval;
          break;
        case llvm::Instruction::Or:
          res = lval | rval;
          break;
        case llvm::Instruction::Mul:
          res = lval * rval;
          break;
        case llvm::Instruction::Shl:
          res = lval.shl(rval.getZExtValue());
          break;
        case llvm::Instruction::LShr:
          res = lval.lshr(rval.getZExtValue());
          break;
        case llvm::Instruction::AShr:
          res = lval.ashr(rval.getZExtValue());
          break;
        default:
          return nullptr;
      }
      return std::make_shared<ExprNode>(ExprNode{false, res, nullptr, nullptr, nullptr});
    }
    if (lhs->is_select) {
      auto tb = apply_binop(op, lhs->t_branch, rhs, leaf_count);
      auto fb = apply_binop(op, lhs->f_branch, rhs, leaf_count);
      if (!tb || !fb) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), lhs->cond, tb, fb});
    } else {
      auto tb = apply_binop(op, lhs, rhs->t_branch, leaf_count);
      auto fb = apply_binop(op, lhs, rhs->f_branch, leaf_count);
      if (!tb || !fb) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), rhs->cond, tb, fb});
    }
  };

  std::function<std::shared_ptr<ExprNode>(llvm::Value*, uint32_t, uint32_t&, llvm::BasicBlock*)> eval_inc_expr =
      [&](llvm::Value* v, uint32_t depth, uint32_t& leaf_count,
          llvm::BasicBlock* cur_disp_bb) -> std::shared_ptr<ExprNode> {
    if (depth > 6 || leaf_count >= 8) return nullptr;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      leaf_count++;
      if (leaf_count > 8) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{false, ci->getValue(), nullptr, nullptr, nullptr});
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      unsigned op = bo->getOpcode();
      if (op == llvm::Instruction::Add || op == llvm::Instruction::Sub || op == llvm::Instruction::Xor ||
          op == llvm::Instruction::And || op == llvm::Instruction::Or || op == llvm::Instruction::Mul ||
          op == llvm::Instruction::Shl || op == llvm::Instruction::LShr || op == llvm::Instruction::AShr) {
        auto l = eval_inc_expr(bo->getOperand(0), depth + 1, leaf_count, cur_disp_bb);
        auto r = eval_inc_expr(bo->getOperand(1), depth + 1, leaf_count, cur_disp_bb);
        return apply_binop(op, l, r, leaf_count);
      }
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      if (llvm::isa<llvm::PHINode>(sel->getCondition())) return nullptr;
      if (auto* ci_inst = llvm::dyn_cast<llvm::Instruction>(sel->getCondition())) {
        if (ci_inst->getParent() == cur_disp_bb) return nullptr;
      }
      auto tv = eval_inc_expr(sel->getTrueValue(), depth + 1, leaf_count, cur_disp_bb);
      auto fv = eval_inc_expr(sel->getFalseValue(), depth + 1, leaf_count, cur_disp_bb);
      if (tv && fv) {
        return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), sel->getCondition(), tv, fv});
      }
    }
    if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
      if (auto sub = eval_inc_expr(ze->getOperand(0), depth + 1, leaf_count, cur_disp_bb)) {
        unsigned dst_bits = ze->getType()->getIntegerBitWidth();
        std::function<std::shared_ptr<ExprNode>(const std::shared_ptr<ExprNode>&)> trans =
            [&](const std::shared_ptr<ExprNode>& n) -> std::shared_ptr<ExprNode> {
          if (!n) return nullptr;
          if (!n->is_select) {
            return std::make_shared<ExprNode>(ExprNode{false, n->val.zext(dst_bits), nullptr, nullptr, nullptr});
          }
          return std::make_shared<ExprNode>(
              ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
        };
        return trans(sub);
      }
    }
    if (auto* se = llvm::dyn_cast<llvm::SExtInst>(v)) {
      if (auto sub = eval_inc_expr(se->getOperand(0), depth + 1, leaf_count, cur_disp_bb)) {
        unsigned dst_bits = se->getType()->getIntegerBitWidth();
        std::function<std::shared_ptr<ExprNode>(const std::shared_ptr<ExprNode>&)> trans =
            [&](const std::shared_ptr<ExprNode>& n) -> std::shared_ptr<ExprNode> {
          if (!n) return nullptr;
          if (!n->is_select) {
            return std::make_shared<ExprNode>(ExprNode{false, n->val.sext(dst_bits), nullptr, nullptr, nullptr});
          }
          return std::make_shared<ExprNode>(
              ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
        };
        return trans(sub);
      }
    }
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
      if (auto sub = eval_inc_expr(tr->getOperand(0), depth + 1, leaf_count, cur_disp_bb)) {
        unsigned dst_bits = tr->getType()->getIntegerBitWidth();
        std::function<std::shared_ptr<ExprNode>(const std::shared_ptr<ExprNode>&)> trans =
            [&](const std::shared_ptr<ExprNode>& n) -> std::shared_ptr<ExprNode> {
          if (!n) return nullptr;
          if (!n->is_select) {
            return std::make_shared<ExprNode>(ExprNode{false, n->val.trunc(dst_bits), nullptr, nullptr, nullptr});
          }
          return std::make_shared<ExprNode>(
              ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
        };
        return trans(sub);
      }
    }
    return nullptr;
  };

  struct DecisionNode {
    llvm::BasicBlock* leaf_target = nullptr;
    llvm::Value* cond = nullptr;
    std::shared_ptr<DecisionNode> true_br;
    std::shared_ptr<DecisionNode> false_br;
  };

  std::function<std::shared_ptr<DecisionNode>(llvm::BasicBlock*, llvm::PHINode*, llvm::Value*, llvm::BasicBlock*,
                                              const TargetWriteSummary&)>
      resolve_decision_tree = [&](llvm::BasicBlock* dbb, llvm::PHINode* dphi, llvm::Value* inc,
                                  llvm::BasicBlock* pred_bb,
                                  const TargetWriteSummary& target_writes) -> std::shared_ptr<DecisionNode> {
    uint32_t leaf_c = 0;
    auto expr = eval_inc_expr(inc, 0, leaf_c, dbb);
    if (!expr) return nullptr;

    std::function<std::shared_ptr<DecisionNode>(const std::shared_ptr<ExprNode>&)> convert =
        [&](const std::shared_ptr<ExprNode>& en) -> std::shared_ptr<DecisionNode> {
      if (!en) return nullptr;
      if (!en->is_select) {
        llvm::BasicBlock* dst = eval_dispatch(dbb, dphi, en->val, target_writes, pred_bb);
        if (!dst || dst == dbb) return nullptr;
        return std::make_shared<DecisionNode>(DecisionNode{dst, nullptr, nullptr, nullptr});
      }
      auto dt = convert(en->t_branch);
      auto df = convert(en->f_branch);
      if (!dt || !df) return nullptr;
      if (dt->leaf_target && dt->leaf_target == df->leaf_target) {
        return dt;
      }
      return std::make_shared<DecisionNode>(DecisionNode{nullptr, en->cond, dt, df});
    };
    return convert(expr);
  };

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;

    bool fn_changed = true;
    uint32_t iter_count = 0;
    while (fn_changed && iter_count < opts.max_iters) {
      fn_changed = false;
      iter_count++;

      {
        std::vector<std::pair<llvm::Instruction*, unsigned>> crit_edges;
        for (auto& BB : F) {
          llvm::Instruction* term = BB.getTerminator();
          if (term->getNumSuccessors() > 1) {
            for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
              if (!term->getSuccessor(s)->phis().empty()) {
                crit_edges.emplace_back(term, s);
              }
            }
          }
        }
        llvm::CriticalEdgeSplittingOptions ceso;
        for (auto& [term, s] : crit_edges) {
          llvm::SplitCriticalEdge(term, s, ceso);
        }
      }

      const TargetWriteSummary target_writes = TargetWriteSummary::collect(F, arch_);

      llvm::BasicBlock* found_disp = nullptr;
      llvm::PHINode* found_phi = nullptr;
      llvm::BasicBlock* opt_merge_pred = nullptr;
      llvm::PHINode* opt_sub_phi = nullptr;

      for (auto& BB : F) {
        if (!opts.target_blocks.empty()) {
          bool match_tb = false;
          for (const auto& tb : opts.target_blocks) {
            if (BB.getName() == tb) {
              match_tb = true;
              break;
            }
          }
          if (!match_tb) continue;
        }

        for (auto& phi : BB.phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
          if (!opts.state_phis.empty()) {
            bool match_sp = false;
            for (const auto& sp : opts.state_phis) {
              if (phi.getName() == sp) {
                match_sp = true;
                break;
              }
            }
            if (!match_sp) continue;
          }

          bool used_in_bb = false;
          for (llvm::User* u : phi.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (ui->getParent() == &BB) {
                used_in_bb = true;
                break;
              }
            }
          }
          if (!used_in_bb) continue;

          bool resolves_any = false;
          for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
            llvm::Value* inc = phi.getIncomingValue(i);
            llvm::BasicBlock* pred = phi.getIncomingBlock(i);
            auto* pbr = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
            if (!pbr || !pbr->isUnconditional() || pbr->getSuccessor(0) != &BB) continue;

            if (resolve_decision_tree(&BB, &phi, inc, pred, target_writes) != nullptr) {
              resolves_any = true;
              break;
            }
          }

          if (resolves_any) {
            found_disp = &BB;
            found_phi = &phi;
            break;
          } else {
            // Case A check
            for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
              llvm::Value* inc = phi.getIncomingValue(i);
              llvm::BasicBlock* pred = phi.getIncomingBlock(i);
              auto* pbr = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
              if (!pbr || !pbr->isUnconditional() || pbr->getSuccessor(0) != &BB) continue;

              if (auto* sp = llvm::dyn_cast<llvm::PHINode>(inc)) {
                if (sp->getParent() == pred && pred != &BB && sp->getNumIncomingValues() >= 2 &&
                    pred->sizeWithoutDebug() <= 16) {
                  bool has_call = false;
                  for (auto& I : *pred) {
                    if (llvm::isa<llvm::CallBase>(&I)) {
                      has_call = true;
                      break;
                    }
                  }
                  if (!has_call) {
                    for (unsigned k = 0; k < sp->getNumIncomingValues(); ++k) {
                      llvm::BasicBlock* sub_pred = sp->getIncomingBlock(k);
                      auto* sub_br = llvm::dyn_cast<llvm::BranchInst>(sub_pred->getTerminator());
                      if (sub_br && sub_br->isUnconditional() && sub_br->getSuccessor(0) == pred) {
                        if (resolve_decision_tree(&BB, &phi, sp->getIncomingValue(k), sub_pred, target_writes) !=
                            nullptr) {
                          found_disp = &BB;
                          found_phi = &phi;
                          opt_merge_pred = pred;
                          opt_sub_phi = sp;
                          break;
                        }
                      }
                    }
                  }
                }
              }
              if (opt_merge_pred) break;
            }
            if (found_disp) break;
          }
        }
        if (found_disp) break;
      }

      if (!found_disp || !found_phi) break;

      if (opt_merge_pred && opt_sub_phi) {
        std::vector<llvm::PHINode*> to_demote;
        for (auto& bbb : F) {
          for (auto& p : bbb.phis()) {
            if (&p != found_phi && &p != opt_sub_phi) {
              to_demote.push_back(&p);
            }
          }
        }
        for (auto* p : to_demote) {
          llvm::DemotePHIToStack(p);
        }
        std::vector<llvm::Instruction*> escaping_in_merge;
        for (auto& I : *opt_merge_pred) {
          if (I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (ui->getParent() != opt_merge_pred) {
                escaping_in_merge.push_back(&I);
                break;
              }
            }
          }
        }
        for (auto* ei : escaping_in_merge) {
          llvm::DemoteRegToStack(*ei, false);
        }

        std::vector<std::pair<llvm::BasicBlock*, llvm::Value*>> resolvable_edges;
        for (unsigned k = 0; k < opt_sub_phi->getNumIncomingValues(); ++k) {
          llvm::BasicBlock* spred = opt_sub_phi->getIncomingBlock(k);
          auto* sub_br = llvm::dyn_cast<llvm::BranchInst>(spred->getTerminator());
          if (sub_br && sub_br->isUnconditional() && sub_br->getSuccessor(0) == opt_merge_pred) {
            llvm::Value* sinc = opt_sub_phi->getIncomingValue(k);
            if (resolve_decision_tree(found_disp, found_phi, sinc, spred, target_writes) != nullptr) {
              resolvable_edges.push_back({spred, sinc});
            }
          }
        }

        for (auto& [spred, sinc] : resolvable_edges) {
          llvm::ValueToValueMapTy vmap;
          llvm::BasicBlock* opt_clone = llvm::CloneBasicBlock(opt_merge_pred, vmap, ".spec.merge", &F);
          for (auto& I : *opt_clone) {
            llvm::RemapInstruction(&I, vmap);
          }
          if (auto it = vmap.find(opt_sub_phi); it != vmap.end()) {
            if (auto* cloned_phi = llvm::dyn_cast<llvm::PHINode>(it->second)) {
              cloned_phi->replaceAllUsesWith(sinc);
              cloned_phi->eraseFromParent();
            }
          }
          spred->getTerminator()->setSuccessor(0, opt_clone);
          found_phi->addIncoming(sinc, opt_clone);
        }

        for (auto& [spred, sinc] : resolvable_edges) {
          opt_sub_phi->removeIncomingValue(spred, false);
        }
        if (opt_sub_phi->getNumIncomingValues() == 0) {
          opt_sub_phi->eraseFromParent();
        }

        llvm::EliminateUnreachableBlocks(F);
        run_passes("mem2reg,simplifycfg,instcombine,adce");
        fn_changed = true;
        continue;
      }

      struct RedirectPlan {
        llvm::BasicBlock* pred;
        std::shared_ptr<DecisionNode> tree;
      };
      std::vector<RedirectPlan> plans;

      for (unsigned i = 0; i < found_phi->getNumIncomingValues(); ++i) {
        llvm::BasicBlock* pred = found_phi->getIncomingBlock(i);
        auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
        if (!br || !br->isUnconditional() || br->getSuccessor(0) != found_disp) continue;

        llvm::Value* inc = found_phi->getIncomingValue(i);
        if (auto tree = resolve_decision_tree(found_disp, found_phi, inc, pred, target_writes)) {
          plans.push_back({pred, tree});
        }
      }

      if (plans.empty()) break;

      std::vector<llvm::PHINode*> all_phis;
      for (auto& BB : F) {
        for (auto& phi : BB.phis()) {
          all_phis.push_back(&phi);
        }
      }
      for (auto* p : all_phis) {
        llvm::DemotePHIToStack(p);
      }

      {
        std::unordered_map<llvm::BasicBlock*, std::unordered_set<llvm::Instruction*>> needed_per_bb;
        for (auto& I : *found_disp) {
          if (I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (ui->getParent() != found_disp) {
                llvm::BasicBlock* ubb = ui->getParent();
                std::queue<llvm::Instruction*> q;
                q.push(&I);
                while (!q.empty()) {
                  llvm::Instruction* cur_i = q.front();
                  q.pop();
                  if (!needed_per_bb[ubb].insert(cur_i).second) continue;
                  for (llvm::Value* op : cur_i->operands()) {
                    if (auto* op_i = llvm::dyn_cast<llvm::Instruction>(op)) {
                      if (op_i->getParent() == found_disp) q.push(op_i);
                    }
                  }
                }
              }
            }
          }
        }

        for (auto& [ubb, needed] : needed_per_bb) {
          llvm::Instruction* insert_before = &*ubb->getFirstInsertionPt();
          std::unordered_map<llvm::Value*, llvm::Value*> vmap;
          for (auto& I : *found_disp) {
            if (!needed.contains(&I)) continue;
            llvm::Instruction* cloned = I.clone();
            for (unsigned op_idx = 0; op_idx < cloned->getNumOperands(); ++op_idx) {
              if (auto it = vmap.find(cloned->getOperand(op_idx)); it != vmap.end()) {
                cloned->setOperand(op_idx, it->second);
              }
            }
            cloned->insertBefore(insert_before);
            vmap[&I] = cloned;
          }
          for (auto& I : *found_disp) {
            auto it = vmap.find(&I);
            if (it == vmap.end()) continue;
            std::vector<llvm::Use*> uses_in_ubb;
            for (llvm::Use& use : I.uses()) {
              if (auto* ui = llvm::dyn_cast<llvm::Instruction>(use.getUser())) {
                if (ui->getParent() == ubb && !needed.contains(ui)) {
                  bool is_clone = false;
                  for (auto& [orig_k, cl_v] : vmap) {
                    if (cl_v == ui) {
                      is_clone = true;
                      break;
                    }
                  }
                  if (!is_clone) uses_in_ubb.push_back(&use);
                }
              }
            }
            for (llvm::Use* u : uses_in_ubb) {
              u->set(it->second);
            }
          }
        }
      }

      for (const auto& p : plans) {
        p.pred->getTerminator()->eraseFromParent();
        std::function<void(llvm::BasicBlock*, const std::shared_ptr<DecisionNode>&)> emit_decision =
            [&](llvm::BasicBlock* cur_bb, const std::shared_ptr<DecisionNode>& dn) {
              if (dn->leaf_target) {
                llvm::IRBuilder<> B(cur_bb);
                B.CreateBr(dn->leaf_target);
                return;
              }
              llvm::BasicBlock* t_bb = dn->true_br->leaf_target ? dn->true_br->leaf_target
                                                                : llvm::BasicBlock::Create(*ctx_, "spec.true", &F);
              llvm::BasicBlock* f_bb = dn->false_br->leaf_target ? dn->false_br->leaf_target
                                                                 : llvm::BasicBlock::Create(*ctx_, "spec.false", &F);
              llvm::IRBuilder<> B(cur_bb);
              B.CreateCondBr(dn->cond, t_bb, f_bb);
              if (!dn->true_br->leaf_target) emit_decision(t_bb, dn->true_br);
              if (!dn->false_br->leaf_target) emit_decision(f_bb, dn->false_br);
            };
        emit_decision(p.pred, p.tree);
        ++total_bypassed;
        fn_changed = true;
      }

      llvm::EliminateUnreachableBlocks(F);
      MAM.clear();
      FAM.clear();
      LAM.clear();
      CGAM.clear();
      cleanup_mpm.run(*mod_, MAM);
    }
  }

  return total_bypassed;
}

uint32_t LiftedModule::simplify_mba() {
  using namespace llvm::PatternMatch;
  uint32_t total = 0;

  auto same_pair = [](llvm::Value* a, llvm::Value* b, llvm::Value* c, llvm::Value* d) {
    return (a == c && b == d) || (a == d && b == c);
  };

  auto match_2x = [](llvm::Value* v, llvm::Value*& inner) -> bool {
    if (match(v, m_Shl(m_Value(inner), m_SpecificInt(1)))) return true;
    if (match(v, m_c_Mul(m_Value(inner), m_SpecificInt(2)))) return true;
    llvm::Value *x = nullptr, *y = nullptr;
    if (match(v, m_Add(m_Value(x), m_Value(y))) && x == y) {
      inner = x;
      return true;
    }
    return false;
  };

  auto mod_inverse_odd = [](const llvm::APInt& a) -> llvm::APInt {
    unsigned bw = a.getBitWidth();
    llvm::APInt inv(bw, 1);
    llvm::APInt two(bw, 2);
    for (unsigned bits = 1; bits < bw; bits *= 2) {
      inv = inv * (two - a * inv);
    }
    return inv;
  };

  // Match `v == out_x * out_a + out_b (mod 2^w)` with odd `out_a` (a unit in Z/2^wZ).
  auto match_odd_affine = [](llvm::Value* v, llvm::Value*& out_x, llvm::APInt& out_a, llvm::APInt& out_b) -> bool {
    if (!v || !v->getType()->isIntegerTy()) return false;
    unsigned bw = v->getType()->getIntegerBitWidth();
    if (bw < 2 || bw > 128) return false;
    llvm::Value* x = nullptr;
    const llvm::APInt *c = nullptr, *k = nullptr;
    if (match(v, m_c_Mul(m_Value(x), m_APInt(c))) && c->getLoBits(1).isOne() && !c->isOne()) {
      out_x = x;
      out_a = *c;
      out_b = llvm::APInt::getZero(bw);
      return true;
    }
    if (match(v, m_c_Add(m_c_Mul(m_Value(x), m_APInt(c)), m_APInt(k))) && c->getLoBits(1).isOne()) {
      out_x = x;
      out_a = *c;
      out_b = *k;
      return true;
    }
    if (match(v, m_Sub(m_c_Mul(m_Value(x), m_APInt(c)), m_APInt(k))) && c->getLoBits(1).isOne()) {
      out_x = x;
      out_a = *c;
      out_b = -(*k);
      return true;
    }
    if (match(v, m_Sub(m_APInt(k), m_c_Mul(m_Value(x), m_APInt(c)))) && c->getLoBits(1).isOne()) {
      out_x = x;
      out_a = -(*c);
      out_b = *k;
      return true;
    }
    return false;
  };

  std::deque<llvm::Instruction*> worklist;
  std::unordered_set<llvm::Instruction*> in_wl;
  auto push_inst = [&](llvm::Instruction* inst) {
    if (!inst) return;
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
      unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
          opc == llvm::Instruction::Or || opc == llvm::Instruction::And) {
        if (in_wl.insert(inst).second) {
          worklist.push_back(inst);
        }
      }
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
      if (ic->isEquality()) {
        if (in_wl.insert(inst).second) {
          worklist.push_back(inst);
        }
      }
    } else if (llvm::isa<llvm::SwitchInst>(inst)) {
      if (in_wl.insert(inst).second) {
        worklist.push_back(inst);
      }
    } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(inst)) {
      if (tr->getType()->isIntegerTy(1)) {
        if (in_wl.insert(inst).second) {
          worklist.push_back(inst);
        }
      }
    }
  };

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    for (auto& BB : F) {
      for (auto& I : BB) {
        push_inst(&I);
      }
    }
  }

  while (!worklist.empty()) {
    llvm::Instruction* I = worklist.front();
    worklist.pop_front();
    in_wl.erase(I);

    llvm::Value *lhs = nullptr, *rhs = nullptr;
    llvm::Value* replacement = nullptr;
    llvm::IRBuilder<> B(I);

    // Pattern 1 & 2: associative add-tree matching (resilient to LLVM Reassociate/-O2)
    // Handles (x ^ y) + ... + 2*(x & y) -> (x + y) + ...
    // and     (x | y) + ... + (x & y)   -> (x + y) + ...
    if (llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Add) {
      std::vector<llvm::Value*> terms;
      std::function<void(llvm::Value*, bool)> collect = [&](llvm::Value* v, bool is_root) {
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
          if (bo->getOpcode() == llvm::Instruction::Add && (is_root || bo->hasOneUse())) {
            collect(bo->getOperand(0), false);
            collect(bo->getOperand(1), false);
            return;
          }
        }
        terms.push_back(v);
      };
      collect(I, true);

      bool matched_pair = false;
      for (size_t i = 0; i < terms.size() && !matched_pair; ++i) {
        for (size_t j = 0; j < terms.size() && !matched_pair; ++j) {
          if (i == j) continue;
          llvm::Value *x = nullptr, *y = nullptr, *inner = nullptr, *a = nullptr, *b = nullptr;
          bool is_xor_2and = match(terms[i], m_Xor(m_Value(x), m_Value(y))) && match_2x(terms[j], inner) &&
                             match(inner, m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b);
          bool is_or_and = !is_xor_2and && match(terms[i], m_Or(m_Value(x), m_Value(y))) &&
                           match(terms[j], m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b);
          if (is_xor_2and || is_or_and) {
            llvm::Value* acc = B.CreateAdd(x, y);
            for (size_t k = 0; k < terms.size(); ++k) {
              if (k == i || k == j) continue;
              acc = B.CreateAdd(acc, terms[k]);
            }
            replacement = acc;
            matched_pair = true;
          }
        }
      }
    }

    // Pattern 3: sub-based linear MBA identities
    if (!replacement && match(I, m_Sub(m_Value(lhs), m_Value(rhs)))) {
      llvm::Value *x = nullptr, *y = nullptr, *inner = nullptr, *a = nullptr, *b = nullptr;
      // (x | y) - (x & y) == x ^ y
      if (match(lhs, m_Or(m_Value(x), m_Value(y))) && match(rhs, m_And(m_Value(a), m_Value(b))) &&
          same_pair(x, y, a, b)) {
        replacement = B.CreateXor(x, y);
      }
      // 2*(x | y) - (x ^ y) == x + y
      else if (match_2x(lhs, inner) && match(inner, m_Or(m_Value(x), m_Value(y))) &&
               match(rhs, m_Xor(m_Value(a), m_Value(b))) && same_pair(x, y, a, b)) {
        replacement = B.CreateAdd(x, y);
      }
      // (x + y) - 2*(x & y) == x ^ y
      else if (match(lhs, m_Add(m_Value(x), m_Value(y))) && match_2x(rhs, inner) &&
               match(inner, m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b)) {
        replacement = B.CreateXor(x, y);
      }
      // (x ^ y) - 2*(~x & y) == x - y
      else if (match(lhs, m_Xor(m_Value(x), m_Value(y))) && match_2x(rhs, inner) &&
               match(inner, m_c_And(m_Not(m_Value(a)), m_Value(b))) && same_pair(x, y, a, b)) {
        replacement = B.CreateSub(a, b);
      }
    }

    // Pattern 4: Disjoint-OR / XOR & two's-complement mask identities
    // 4a. ((x & c2) | c3) ^ (x & c1) -> (x & (c1 ^ c2)) ^ c3  when (c2 & c3) == 0
    if (!replacement && llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Xor) {
      llvm::Value *op0 = I->getOperand(0), *op1 = I->getOperand(1);
      const llvm::APInt *c1 = nullptr, *c2 = nullptr;
      // Also fold (v ^ c1) ^ c2 -> v ^ (c1 ^ c2)
      llvm::Value* v_inner = nullptr;
      if (match(op0, m_Xor(m_Value(v_inner), m_APInt(c1))) && match(op1, m_APInt(c2))) {
        replacement = B.CreateXor(v_inner, llvm::ConstantInt::get(I->getType(), *c1 ^ *c2));
      } else {
        auto try_or_xor = [&](llvm::Value* or_side, llvm::Value* and_side) -> llvm::Value* {
          llvm::Value *x1 = nullptr, *x2 = nullptr;
          const llvm::APInt *m1 = nullptr, *m2 = nullptr, *k3 = nullptr;
          if (match(or_side, m_c_Or(m_And(m_Value(x2), m_APInt(m2)), m_APInt(k3))) &&
              match(and_side, m_And(m_Value(x1), m_APInt(m1))) && x1 == x2 && (*m2 & *k3).isZero()) {
            llvm::Value* merged_and = B.CreateAnd(x1, llvm::ConstantInt::get(I->getType(), *m1 ^ *m2));
            return B.CreateXor(merged_and, llvm::ConstantInt::get(I->getType(), *k3));
          }
          return nullptr;
        };
        replacement = try_or_xor(op0, op1);
        if (!replacement) replacement = try_or_xor(op1, op0);
      }
    }

    // 4b. ((x & m) ^ c1) | c2 -> (x & m) ^ (c1 | c2)  when (m & c2) == 0
    if (!replacement && llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Or) {
      llvm::Value* x = nullptr;
      const llvm::APInt *m = nullptr, *c1 = nullptr, *c2 = nullptr;
      if (match(I, m_c_Or(m_Xor(m_And(m_Value(x), m_APInt(m)), m_APInt(c1)), m_APInt(c2))) && (*m & *c2).isZero()) {
        llvm::Value* xm = B.CreateAnd(x, llvm::ConstantInt::get(I->getType(), *m));
        replacement = B.CreateXor(xm, llvm::ConstantInt::get(I->getType(), *c1 | *c2));
      }
    }

    // Pattern 4d: Odd-affine modular inverse in equality comparisons, switches, and LSB extraction.
    // Because any odd constant `a` is a unit in Z/2^wZ:
    //   (x * a + b) == C  <=>  x == (C - b) * a^{-1}   (exact mod 2^w, no overflow assumptions)
    //   (x * a) & 1       ==   x & 1
    if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(I)) {
      llvm::Value* x = nullptr;
      llvm::APInt a, b;
      if (match_odd_affine(sw->getCondition(), x, a, b)) {
        llvm::APInt inv_a = mod_inverse_odd(a);
        sw->setCondition(x);
        for (auto& ci : sw->cases()) {
          llvm::APInt new_c = (ci.getCaseValue()->getValue() - b) * inv_a;
          ci.setValue(llvm::ConstantInt::get(*ctx_, new_c));
        }
        push_inst(sw);
        ++total;
      }
      continue;
    }

    if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(I)) {
      if (ic->isEquality() && ic->getOperand(0)->getType()->isIntegerTy()) {
        llvm::Value* x = nullptr;
        llvm::APInt a, b;
        const llvm::APInt* rhs_c = nullptr;
        if (match(ic->getOperand(1), m_APInt(rhs_c)) && match_odd_affine(ic->getOperand(0), x, a, b)) {
          llvm::APInt inv_a = mod_inverse_odd(a);
          replacement = B.CreateICmp(ic->getPredicate(), x, llvm::ConstantInt::get(x->getType(), (*rhs_c - b) * inv_a));
        } else if (match(ic->getOperand(0), m_APInt(rhs_c)) && match_odd_affine(ic->getOperand(1), x, a, b)) {
          llvm::APInt inv_a = mod_inverse_odd(a);
          replacement = B.CreateICmp(ic->getPredicate(), x, llvm::ConstantInt::get(x->getType(), (*rhs_c - b) * inv_a));
        }
      }
    } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(I)) {
      if (tr->getType()->isIntegerTy(1)) {
        llvm::Value* x = nullptr;
        const llvm::APInt* c = nullptr;
        if (match(tr->getOperand(0), m_c_Mul(m_Value(x), m_APInt(c))) && c->getLoBits(1).isOne()) {
          replacement = B.CreateTrunc(x, tr->getType());
        }
      }
    }

    // 4c. ((c - y) & m) -> (((y + ~c) & m) ^ m) when c < 0 (VMProtect NOR/NAND ~add idiom),
    // (((z & mask2) + k) & m) -> ((z + k) & m) when ~mask2 = 2^b - 1 and (k & ~mask2) == 0 && (m & ~mask2) == 0,
    // and ((x * c_odd) & 1) -> (x & 1).
    if (!replacement && llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::And) {
      llvm::Value *y = nullptr, *z = nullptr, *x = nullptr;
      const llvm::APInt *c = nullptr, *m = nullptr, *mask2 = nullptr, *k = nullptr;
      if (match(I, m_And(m_Sub(m_APInt(c), m_Value(y)), m_APInt(m))) && c->isNegative()) {
        llvm::APInt not_c = ~(*c);
        llvm::Value* add_v = B.CreateAdd(y, llvm::ConstantInt::get(I->getType(), not_c));
        llvm::Value* masked = B.CreateAnd(add_v, llvm::ConstantInt::get(I->getType(), *m));
        replacement = B.CreateXor(masked, llvm::ConstantInt::get(I->getType(), *m));
      } else if (match(I, m_And(m_Add(m_And(m_Value(z), m_APInt(mask2)), m_APInt(k)), m_APInt(m)))) {
        llvm::APInt inv_m2 = ~(*mask2);
        if ((inv_m2 + 1).isPowerOf2() && (*k & inv_m2).isZero() && (*m & inv_m2).isZero()) {
          llvm::Value* add_v = B.CreateAdd(z, llvm::ConstantInt::get(I->getType(), *k));
          replacement = B.CreateAnd(add_v, llvm::ConstantInt::get(I->getType(), *m));
        }
      } else if (match(I, m_c_And(m_c_Mul(m_Value(x), m_APInt(c)), m_SpecificInt(1))) && c->getLoBits(1).isOne()) {
        replacement = B.CreateAnd(x, llvm::ConstantInt::get(I->getType(), 1));
      }
    }

    if (replacement) {
      for (llvm::User* u : I->users()) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui != I) {
          push_inst(ui);
        }
      }
      if (auto* ri = llvm::dyn_cast<llvm::Instruction>(replacement)) {
        push_inst(ri);
      }
      I->replaceAllUsesWith(replacement);
      I->eraseFromParent();
      ++total;
      continue;
    }

    // Patterns 5, 6, 7: Ring-linear cancellation, disjoint-mask recombination,
    // and select-add cancellation on scalar integer add/sub trees.
    if (I->getType()->isIntegerTy() &&
        (I->getOpcode() == llvm::Instruction::Add || I->getOpcode() == llvm::Instruction::Sub)) {
      unsigned bw = I->getType()->getIntegerBitWidth();
      llvm::Type* ity = I->getType();

      struct LinearForm {
        std::vector<std::pair<llvm::Value*, llvm::APInt>> terms;
        llvm::APInt const_term;
        bool had_duplicate_var = false;
      };

      auto collect_linear = [&](llvm::Value* root, bool allow_multi_use_root) -> LinearForm {
        LinearForm lf;
        lf.const_term = llvm::APInt::getZero(bw);
        std::vector<std::pair<llvm::Value*, llvm::APInt>> raw;

        std::function<void(llvm::Value*, llvm::APInt, int)> walk = [&](llvm::Value* v, llvm::APInt coeff, int depth) {
          if (coeff.isZero()) return;
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            lf.const_term += coeff * ci->getValue();
            return;
          }
          if (depth < 8 && raw.size() < 24) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
              bool expandable =
                  (depth == 0 && allow_multi_use_root) || bo->hasOneUse() || bo->getOpcode() == llvm::Instruction::Mul;
              if (expandable && bo->getOpcode() == llvm::Instruction::Add) {
                walk(bo->getOperand(0), coeff, depth + 1);
                walk(bo->getOperand(1), coeff, depth + 1);
                return;
              }
              if (expandable && bo->getOpcode() == llvm::Instruction::Sub) {
                walk(bo->getOperand(0), coeff, depth + 1);
                walk(bo->getOperand(1), -coeff, depth + 1);
                return;
              }
              if (bo->getOpcode() == llvm::Instruction::Mul) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
                  walk(bo->getOperand(0), coeff * ci->getValue(), depth + 1);
                  return;
                }
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
                  walk(bo->getOperand(1), coeff * ci->getValue(), depth + 1);
                  return;
                }
              }
            }
          }
          raw.emplace_back(v, coeff);
        };
        walk(root, llvm::APInt(bw, 1), 0);

        for (auto& [val, coeff] : raw) {
          bool found = false;
          for (auto& [ev, ec] : lf.terms) {
            if (ev == val) {
              ec += coeff;
              lf.had_duplicate_var = true;
              found = true;
              break;
            }
          }
          if (!found) {
            lf.terms.emplace_back(val, coeff);
          }
        }
        return lf;
      };

      auto build_linear = [&](const LinearForm& lf) -> llvm::Value* {
        llvm::Value* acc = nullptr;
        auto add_term = [&](llvm::Value* v, const llvm::APInt& coeff) {
          if (coeff.isZero()) return;
          if (coeff.isOne()) {
            acc = acc ? B.CreateAdd(acc, v) : v;
          } else if (coeff.isAllOnes()) {
            acc = acc ? B.CreateSub(acc, v) : B.CreateNeg(v);
          } else {
            llvm::Value* prod = B.CreateMul(v, llvm::ConstantInt::get(ity, coeff));
            acc = acc ? B.CreateAdd(acc, prod) : prod;
          }
        };
        // Emit positive-coefficient terms first so `a - b` is preferred over `(-b) + a`.
        for (const auto& [v, c] : lf.terms) {
          if (!c.isZero() && !c.isAllOnes()) add_term(v, c);
        }
        for (const auto& [v, c] : lf.terms) {
          if (c.isAllOnes()) add_term(v, c);
        }
        if (!lf.const_term.isZero()) {
          llvm::Value* cv = llvm::ConstantInt::get(ity, lf.const_term);
          acc = acc ? B.CreateAdd(acc, cv) : cv;
        }
        if (!acc) {
          acc = llvm::ConstantInt::get(ity, 0);
        }
        return acc;
      };

      LinearForm lf = collect_linear(I, true);

      // Pattern 5: Ring-linear cancellation (e.g. x*C + x*(-C) -> 0, (x*C + K) + x*(-C) -> K).
      if (lf.had_duplicate_var) {
        size_t nonzero_vars = 0;
        for (const auto& [v, c] : lf.terms) {
          if (!c.isZero()) ++nonzero_vars;
        }
        // Only rewrite when combining duplicates actually simplified at least one variable term.
        if (nonzero_vars < lf.terms.size() || lf.terms.size() == 1) {
          replacement = build_linear(lf);
        }
      }

      // Pattern 6: Disjoint-mask recombination: (X & m1) + (X & m2) -> X & (m1 | m2) when (m1 & m2) == 0.
      if (!replacement && lf.terms.size() >= 2) {
        bool merged_mask = false;
        for (size_t i = 0; i < lf.terms.size() && !merged_mask; ++i) {
          if (lf.terms[i].second.isZero()) continue;
          llvm::Value* x1 = nullptr;
          const llvm::APInt* m1 = nullptr;
          if (!match(lf.terms[i].first, m_And(m_Value(x1), m_APInt(m1)))) continue;
          for (size_t j = i + 1; j < lf.terms.size() && !merged_mask; ++j) {
            if (lf.terms[j].second != lf.terms[i].second) continue;
            llvm::Value* x2 = nullptr;
            const llvm::APInt* m2 = nullptr;
            if (!match(lf.terms[j].first, m_And(m_Value(x2), m_APInt(m2)))) continue;
            if (x1 == x2 && (*m1 & *m2).isZero()) {
              llvm::APInt combined = *m1 | *m2;
              llvm::Value* merged_v =
                  combined.isAllOnes() ? x1 : B.CreateAnd(x1, llvm::ConstantInt::get(ity, combined));
              lf.terms[i].first = merged_v;
              lf.terms[j].second = llvm::APInt::getZero(bw);
              merged_mask = true;
            }
          }
        }
        if (merged_mask) {
          replacement = build_linear(lf);
        }
      }

      // Pattern 7a: Recombine pairs of same-condition (or inverted-condition) SelectInst terms
      // in a linear form, eliminating the select completely when both arms evaluate to the same
      // linear expression (e.g. `select(c, a, b) + select(c, 0, a - b) -> a`), or merging two
      // single-use selects when at least one arm cancels a variable term.
      if (!replacement && lf.terms.size() >= 2) {
        auto normalize_terms = [](LinearForm& form) {
          form.terms.erase(
              std::remove_if(form.terms.begin(), form.terms.end(), [](const auto& kv) { return kv.second.isZero(); }),
              form.terms.end());
        };
        auto linear_forms_equal = [](const LinearForm& a, const LinearForm& b) -> bool {
          if (a.const_term != b.const_term || a.terms.size() != b.terms.size()) return false;
          for (const auto& [av, ac] : a.terms) {
            bool matched = false;
            for (const auto& [bv, bc] : b.terms) {
              if (av == bv && ac == bc) {
                matched = true;
                break;
              }
            }
            if (!matched) return false;
          }
          return true;
        };
        auto combine_scaled_arms = [&](llvm::Value* a, const llvm::APInt& ca, llvm::Value* b,
                                       const llvm::APInt& cb) -> std::pair<LinearForm, bool> {
          LinearForm la = collect_linear(a, true);
          LinearForm lb = collect_linear(b, true);
          LinearForm out;
          out.const_term = ca * la.const_term + cb * lb.const_term;
          for (const auto& [av, ac] : la.terms) {
            llvm::APInt sc = ca * ac;
            if (!sc.isZero()) out.terms.emplace_back(av, sc);
          }
          bool cancelled = false;
          for (const auto& [bv, bc] : lb.terms) {
            llvm::APInt sc = cb * bc;
            if (sc.isZero()) continue;
            bool found = false;
            for (auto& [ov, oc] : out.terms) {
              if (ov == bv) {
                oc += sc;
                if (oc.isZero()) cancelled = true;
                found = true;
                break;
              }
            }
            if (!found) {
              out.terms.emplace_back(bv, sc);
            }
          }
          normalize_terms(out);
          return {std::move(out), cancelled};
        };

        for (size_t i = 0; i < lf.terms.size() && !replacement; ++i) {
          if (lf.terms[i].second.isZero()) continue;
          auto* s0 = llvm::dyn_cast<llvm::SelectInst>(lf.terms[i].first);
          if (!s0 || !s0->getCondition()->getType()->isIntegerTy(1)) continue;
          for (size_t j = i + 1; j < lf.terms.size() && !replacement; ++j) {
            if (lf.terms[j].second.isZero()) continue;
            auto* s1 = llvm::dyn_cast<llvm::SelectInst>(lf.terms[j].first);
            if (!s1 || !s1->getCondition()->getType()->isIntegerTy(1)) continue;
            llvm::Value* c0 = s0->getCondition();
            llvm::Value* c1 = s1->getCondition();
            bool inverted = false;
            if (c0 != c1) {
              if (match(c1, m_Not(m_Specific(c0))) || match(c0, m_Not(m_Specific(c1)))) {
                inverted = true;
              } else {
                continue;
              }
            }
            llvm::Value* t1 = inverted ? s1->getFalseValue() : s1->getTrueValue();
            llvm::Value* f1 = inverted ? s1->getTrueValue() : s1->getFalseValue();
            auto [lf_true, c_true] =
                combine_scaled_arms(s0->getTrueValue(), lf.terms[i].second, t1, lf.terms[j].second);
            auto [lf_false, c_false] =
                combine_scaled_arms(s0->getFalseValue(), lf.terms[i].second, f1, lf.terms[j].second);

            if (linear_forms_equal(lf_true, lf_false)) {
              lf.terms[i].second = llvm::APInt::getZero(bw);
              lf.terms[j].second = llvm::APInt::getZero(bw);
              lf.const_term += lf_true.const_term;
              for (const auto& [tv, tc] : lf_true.terms) {
                bool found = false;
                for (auto& [ev, ec] : lf.terms) {
                  if (ev == tv) {
                    ec += tc;
                    found = true;
                    break;
                  }
                }
                if (!found) lf.terms.emplace_back(tv, tc);
              }
              replacement = build_linear(lf);
            } else if (s0->hasOneUse() && s1->hasOneUse() && (c_true || c_false)) {
              llvm::Value* merged_sel = B.CreateSelect(c0, build_linear(lf_true), build_linear(lf_false));
              lf.terms[i].first = merged_sel;
              lf.terms[i].second = llvm::APInt(bw, 1);
              lf.terms[j].second = llvm::APInt::getZero(bw);
              replacement = build_linear(lf);
            }
          }
        }
      }

      // Pattern 7b: Distribute Add/Sub into a single-use Select when at least one arm cancels a variable term.
      if (!replacement) {
        auto try_select_cancel = [&](llvm::Value* sel_v, llvm::Value* other_v, bool sub_other,
                                     bool other_minus_sel) -> llvm::Value* {
          auto* si = llvm::dyn_cast<llvm::SelectInst>(sel_v);
          if (!si || !si->hasOneUse()) return nullptr;
          LinearForm lf_other = collect_linear(other_v, true);
          if (lf_other.terms.empty()) return nullptr;

          auto check_arm = [&](llvm::Value* arm_v, LinearForm& out_lf) -> bool {
            LinearForm lf_arm = collect_linear(arm_v, true);
            out_lf.const_term = llvm::APInt::getZero(bw);
            if (other_minus_sel) {
              out_lf.const_term = lf_other.const_term - lf_arm.const_term;
            } else if (sub_other) {
              out_lf.const_term = lf_arm.const_term - lf_other.const_term;
            } else {
              out_lf.const_term = lf_arm.const_term + lf_other.const_term;
            }
            out_lf.terms = lf_arm.terms;
            if (other_minus_sel) {
              for (auto& [v, c] : out_lf.terms)
                c = -c;
            }
            bool cancelled = false;
            for (const auto& [ov, oc] : lf_other.terms) {
              llvm::APInt add_c = sub_other ? -oc : oc;
              bool found = false;
              for (auto& [av, ac] : out_lf.terms) {
                if (av == ov) {
                  ac += add_c;
                  if (ac.isZero()) cancelled = true;
                  found = true;
                  break;
                }
              }
              if (!found) {
                out_lf.terms.emplace_back(ov, add_c);
              }
            }
            return cancelled;
          };

          LinearForm lf_true, lf_false;
          bool c_true = check_arm(si->getTrueValue(), lf_true);
          bool c_false = check_arm(si->getFalseValue(), lf_false);
          if (!c_true && !c_false) return nullptr;

          llvm::Value* new_t = build_linear(lf_true);
          llvm::Value* new_f = build_linear(lf_false);
          return B.CreateSelect(si->getCondition(), new_t, new_f);
        };

        llvm::Value* op0 = I->getOperand(0);
        llvm::Value* op1 = I->getOperand(1);
        if (I->getOpcode() == llvm::Instruction::Add) {
          replacement = try_select_cancel(op0, op1, false, false);
          if (!replacement) replacement = try_select_cancel(op1, op0, false, false);
        } else {
          replacement = try_select_cancel(op0, op1, true, false);
          if (!replacement) replacement = try_select_cancel(op1, op0, false, true);
        }
      }

      // Pattern 8: Boolean linear interpolation -> SelectInst:
      //   a + (b - a) * bit01  -> select(bit01 != 0, b, a)
      //   a - (a - b) * bit01  -> select(bit01 != 0, b, a)
      //   C0 + C1 * bit01      -> select(bit01 != 0, C0 + C1, C0)
      if (!replacement && bw >= 8) {
        const llvm::DataLayout& dl = mod_->getDataLayout();
        auto is_bool01 = [&](llvm::Value* v) -> bool {
          if (!v || !v->getType()->isIntegerTy(bw) || llvm::isa<llvm::Constant>(v)) return false;
          if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
            if (ze->getSrcTy()->isIntegerTy(1)) return true;
          }
          llvm::KnownBits kb = llvm::computeKnownBits(v, dl);
          return kb.countMinLeadingZeros() >= bw - 1;
        };
        auto to_i1 = [&](llvm::Value* v) -> llvm::Value* {
          if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
            if (ze->getSrcTy()->isIntegerTy(1)) return ze->getOperand(0);
          }
          return B.CreateTrunc(v, B.getInt1Ty());
        };
        auto try_bool_lerp = [&](llvm::Value* mul_v, llvm::Value* base_v, bool is_sub_mul) -> llvm::Value* {
          auto* mbo = llvm::dyn_cast<llvm::BinaryOperator>(mul_v);
          if (!mbo || mbo->getOpcode() != llvm::Instruction::Mul) return nullptr;
          llvm::Value* bit_v = nullptr;
          llvm::Value* delta_v = nullptr;
          if (is_bool01(mbo->getOperand(0))) {
            bit_v = mbo->getOperand(0);
            delta_v = mbo->getOperand(1);
          } else if (is_bool01(mbo->getOperand(1))) {
            bit_v = mbo->getOperand(1);
            delta_v = mbo->getOperand(0);
          } else {
            return nullptr;
          }

          LinearForm lf_base = collect_linear(base_v, true);
          LinearForm lf_delta = collect_linear(delta_v, true);
          LinearForm lf_true = lf_base;
          lf_true.const_term =
              is_sub_mul ? (lf_base.const_term - lf_delta.const_term) : (lf_base.const_term + lf_delta.const_term);
          bool cancelled_var = false;
          for (const auto& [dv, dc] : lf_delta.terms) {
            llvm::APInt add_c = is_sub_mul ? -dc : dc;
            bool found = false;
            for (auto& [bv, bc] : lf_true.terms) {
              if (bv == dv) {
                bc += add_c;
                if (bc.isZero()) cancelled_var = true;
                found = true;
                break;
              }
            }
            if (!found) {
              lf_true.terms.emplace_back(dv, add_c);
            }
          }
          bool both_const = lf_base.terms.empty() && lf_delta.terms.empty();
          if (both_const && !bit_v->hasOneUse()) {
            bool feeds_mem = false;
            for (const llvm::User* u : I->users()) {
              if (llvm::isa<llvm::IntToPtrInst>(u) || llvm::isa<llvm::GetElementPtrInst>(u) ||
                  llvm::isa<llvm::LoadInst>(u) || llvm::isa<llvm::StoreInst>(u)) {
                feeds_mem = true;
                break;
              }
            }
            if (!feeds_mem) both_const = false;
          }
          bool cancelled_const_base =
              lf_base.terms.empty() && !lf_base.const_term.isZero() && lf_true.const_term.isZero();
          if (!cancelled_var && !both_const && !cancelled_const_base) return nullptr;

          llvm::Value* cond = to_i1(bit_v);
          llvm::Value* true_arm = build_linear(lf_true);
          return B.CreateSelect(cond, true_arm, base_v);
        };

        llvm::Value* op0 = I->getOperand(0);
        llvm::Value* op1 = I->getOperand(1);
        if (I->getOpcode() == llvm::Instruction::Add) {
          replacement = try_bool_lerp(op0, op1, false);
          if (!replacement) replacement = try_bool_lerp(op1, op0, false);
        } else {
          replacement = try_bool_lerp(op1, op0, true);
        }
      }

      if (replacement) {
        for (llvm::User* u : I->users()) {
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui != I) {
            push_inst(ui);
          }
        }
        if (auto* ri = llvm::dyn_cast<llvm::Instruction>(replacement)) {
          push_inst(ri);
        }
        I->replaceAllUsesWith(replacement);
        I->eraseFromParent();
        ++total;
      }
    }
  }

  // Propagate dominating `{0, 1}` branch/switch conditions (`trunc x to i1`, `icmp eq/ne x, 0/1`)
  // onto correlated `{0, 1}` values (`x` when known `{0, 1}`, `and x, 1`, `trunc x to i1`) along
  // dominated single CFG edges.
  const llvm::DataLayout& dl = mod_->getDataLayout();
  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    llvm::DominatorTree DT(F);
    auto propagate_bit0_on_edge = [&](llvm::Value* x, bool val, const llvm::BasicBlockEdge& edge) {
      if (!edge.isSingleEdge() || !x || !x->getType()->isIntegerTy()) return;
      auto replace_01 = [&](llvm::Value* v01, bool v) {
        if (!v01 || !v01->getType()->isIntegerTy()) return;
        llvm::Constant* c = llvm::ConstantInt::get(v01->getType(), v ? 1 : 0);
        total += llvm::replaceDominatedUsesWith(v01, c, DT, edge);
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

    auto propagate_bool_on_edge = [&](llvm::Value* cond, bool is_true, const llvm::BasicBlockEdge& edge) {
      if (!edge.isSingleEdge()) return;
      propagate_bit0_on_edge(cond, is_true, edge);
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
          if (xbw > 1 && llvm::computeKnownBits(x, dl).countMinLeadingZeros() >= xbw - 1 &&
              (c->isZero() || c->isOne())) {
            bool x_is_one =
                (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ) ? (c->isOne() == is_true) : (c->isOne() != is_true);
            propagate_bit0_on_edge(x, x_is_one, edge);
          }
        }
      }
    };

    for (auto& BB : F) {
      if (auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator()); br && br->isConditional()) {
        if (br->getSuccessor(0) != br->getSuccessor(1)) {
          propagate_bool_on_edge(br->getCondition(), true, llvm::BasicBlockEdge(&BB, br->getSuccessor(0)));
          propagate_bool_on_edge(br->getCondition(), false, llvm::BasicBlockEdge(&BB, br->getSuccessor(1)));
        }
      } else if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(BB.getTerminator());
                 sw && sw->getCondition()->getType()->isIntegerTy()) {
        llvm::Value* sw_c = sw->getCondition();
        unsigned bw = sw_c->getType()->getIntegerBitWidth();
        if (bw == 1) {
          for (const auto& ci : sw->cases()) {
            propagate_bool_on_edge(sw_c, ci.getCaseValue()->isOne(), llvm::BasicBlockEdge(&BB, ci.getCaseSuccessor()));
          }
        } else if (llvm::computeKnownBits(sw_c, dl).countMinLeadingZeros() >= bw - 1) {
          for (const auto& ci : sw->cases()) {
            if (ci.getCaseValue()->isZero() || ci.getCaseValue()->isOne()) {
              propagate_bit0_on_edge(sw_c, ci.getCaseValue()->isOne(),
                                     llvm::BasicBlockEdge(&BB, ci.getCaseSuccessor()));
            }
          }
        }
      }
    }
  }
  // Finite-set multi-constant lattice propagation (bounded set size <= 8) across loop PHIs
  // and selects: proves invariants such as loop-carried odd/even bitmasks that single-constant
  // SCCP drops to Top when a PHI takes 2+ distinct constants sharing identical low bits.
  auto fold_finite_set_constants = [](llvm::Function& F) -> uint32_t {
    if (F.empty()) return 0;
    llvm::DenseSet<llvm::BasicBlock*> reachable;
    std::vector<llvm::BasicBlock*> order;
    {
      std::queue<llvm::BasicBlock*> q;
      q.push(&F.getEntryBlock());
      reachable.insert(&F.getEntryBlock());
      while (!q.empty()) {
        llvm::BasicBlock* bb = q.front();
        q.pop();
        order.push_back(bb);
        for (llvm::BasicBlock* succ : llvm::successors(bb)) {
          if (reachable.insert(succ).second) q.push(succ);
        }
      }
    }

    static constexpr uint8_t kFiniteSetMax = 8;
    struct FiniteSet {
      enum Kind : uint8_t { Bot = 0, Set = 1, Top = 2 } kind = Bot;
      uint8_t count = 0;
      uint64_t vals[kFiniteSetMax] = {};

      static FiniteSet make_top() {
        FiniteSet s;
        s.kind = Top;
        return s;
      }
      static FiniteSet make_const(uint64_t v) {
        FiniteSet s;
        s.kind = Set;
        s.count = 1;
        s.vals[0] = v;
        return s;
      }
      bool is_const(uint64_t v) const { return kind == Set && count == 1 && vals[0] == v; }
      bool insert(uint64_t v) {
        if (kind == Top) return false;
        for (uint8_t i = 0; i < count; ++i) {
          if (vals[i] == v) return false;
        }
        if (count == kFiniteSetMax) {
          kind = Top;
          count = 0;
          return true;
        }
        vals[count++] = v;
        kind = Set;
        return true;
      }
      bool join(const FiniteSet& o) {
        if (o.kind == Bot || kind == Top) return false;
        if (o.kind == Top) {
          kind = Top;
          count = 0;
          return true;
        }
        bool ch = false;
        for (uint8_t i = 0; i < o.count; ++i) {
          ch |= insert(o.vals[i]);
        }
        return ch;
      }
    };

    auto mask_bw = [](uint64_t v, unsigned bw) -> uint64_t { return (bw >= 64) ? v : (v & ((1ULL << bw) - 1ULL)); };
    auto sext_bw = [](uint64_t v, unsigned bw) -> int64_t {
      if (bw >= 64) return static_cast<int64_t>(v);
      uint64_t shift = 64 - bw;
      return static_cast<int64_t>(v << shift) >> shift;
    };
    auto is_tracked_int = [](llvm::Type* ty) -> bool {
      return ty && ty->isIntegerTy() && ty->getIntegerBitWidth() >= 1 && ty->getIntegerBitWidth() <= 64;
    };

    llvm::DenseMap<llvm::Instruction*, FiniteSet> lat;
    std::deque<llvm::Instruction*> fwl;
    llvm::DenseSet<llvm::Instruction*> in_fwl;
    auto push_f = [&](llvm::Instruction* inst) {
      if (!inst || !reachable.contains(inst->getParent()) || !is_tracked_int(inst->getType())) return;
      if (in_fwl.insert(inst).second) fwl.push_back(inst);
    };

    for (llvm::BasicBlock* bb : order) {
      for (llvm::Instruction& I : *bb) {
        if (is_tracked_int(I.getType())) {
          lat[&I] = FiniteSet{};
          push_f(&I);
        }
      }
    }

    auto get_val = [&](llvm::Value* v) -> FiniteSet {
      if (!v || !is_tracked_int(v->getType())) return FiniteSet::make_top();
      unsigned bw = v->getType()->getIntegerBitWidth();
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        return FiniteSet::make_const(mask_bw(ci->getZExtValue(), bw));
      }
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        auto it = lat.find(inst);
        return (it != lat.end()) ? it->second : FiniteSet::make_top();
      }
      return FiniteSet::make_top();
    };

    auto eval_inst = [&](llvm::Instruction* I) -> FiniteSet {
      unsigned bw = I->getType()->getIntegerBitWidth();
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(I)) {
        FiniteSet out;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          if (!reachable.contains(phi->getIncomingBlock(i))) continue;
          out.join(get_val(phi->getIncomingValue(i)));
          if (out.kind == FiniteSet::Top) return out;
        }
        return out;
      }
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(I)) {
        FiniteSet c = get_val(sel->getCondition());
        if (c.kind == FiniteSet::Bot) return FiniteSet{};
        if (c.kind == FiniteSet::Set && c.count == 1) {
          return (c.vals[0] & 1ULL) ? get_val(sel->getTrueValue()) : get_val(sel->getFalseValue());
        }
        FiniteSet out = get_val(sel->getTrueValue());
        out.join(get_val(sel->getFalseValue()));
        return out;
      }
      if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(I)) {
        return get_val(fr->getOperand(0));
      }
      if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(I)) {
        FiniteSet s = get_val(tr->getOperand(0));
        if (s.kind != FiniteSet::Set) return s;
        FiniteSet out;
        for (uint8_t i = 0; i < s.count; ++i)
          out.insert(mask_bw(s.vals[i], bw));
        return out;
      }
      if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(I)) {
        FiniteSet s = get_val(ze->getOperand(0));
        if (s.kind != FiniteSet::Set) return s;
        unsigned sbw = ze->getOperand(0)->getType()->getIntegerBitWidth();
        FiniteSet out;
        for (uint8_t i = 0; i < s.count; ++i)
          out.insert(mask_bw(s.vals[i], sbw));
        return out;
      }
      if (auto* se = llvm::dyn_cast<llvm::SExtInst>(I)) {
        FiniteSet s = get_val(se->getOperand(0));
        if (s.kind != FiniteSet::Set) return s;
        unsigned sbw = se->getOperand(0)->getType()->getIntegerBitWidth();
        FiniteSet out;
        for (uint8_t i = 0; i < s.count; ++i)
          out.insert(mask_bw(static_cast<uint64_t>(sext_bw(s.vals[i], sbw)), bw));
        return out;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
        FiniteSet s0 = get_val(bo->getOperand(0));
        FiniteSet s1 = get_val(bo->getOperand(1));
        unsigned opc = bo->getOpcode();
        uint64_t all_ones = mask_bw(~0ULL, bw);
        if ((opc == llvm::Instruction::And || opc == llvm::Instruction::Mul) && (s0.is_const(0) || s1.is_const(0))) {
          return FiniteSet::make_const(0);
        }
        if (opc == llvm::Instruction::Or && (s0.is_const(all_ones) || s1.is_const(all_ones))) {
          return FiniteSet::make_const(all_ones);
        }
        if (s0.kind == FiniteSet::Bot || s1.kind == FiniteSet::Bot) return FiniteSet{};
        if (s0.kind == FiniteSet::Top || s1.kind == FiniteSet::Top) return FiniteSet::make_top();
        if (static_cast<unsigned>(s0.count) * s1.count > 16) return FiniteSet::make_top();
        FiniteSet out;
        for (uint8_t i = 0; i < s0.count; ++i) {
          for (uint8_t j = 0; j < s1.count; ++j) {
            uint64_t a = s0.vals[i], b = s1.vals[j], r = 0;
            switch (opc) {
              case llvm::Instruction::Add:
                r = mask_bw(a + b, bw);
                break;
              case llvm::Instruction::Sub:
                r = mask_bw(a - b, bw);
                break;
              case llvm::Instruction::Mul:
                r = mask_bw(a * b, bw);
                break;
              case llvm::Instruction::And:
                r = mask_bw(a & b, bw);
                break;
              case llvm::Instruction::Or:
                r = mask_bw(a | b, bw);
                break;
              case llvm::Instruction::Xor:
                r = mask_bw(a ^ b, bw);
                break;
              case llvm::Instruction::Shl:
                if (b >= bw) return FiniteSet::make_top();
                r = mask_bw(a << b, bw);
                break;
              case llvm::Instruction::LShr:
                if (b >= bw) return FiniteSet::make_top();
                r = mask_bw(a >> b, bw);
                break;
              case llvm::Instruction::AShr:
                if (b >= bw) return FiniteSet::make_top();
                r = mask_bw(static_cast<uint64_t>(sext_bw(a, bw) >> b), bw);
                break;
              default:
                return FiniteSet::make_top();
            }
            out.insert(r);
            if (out.kind == FiniteSet::Top) return out;
          }
        }
        return out;
      }
      if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(I)) {
        if (!is_tracked_int(ic->getOperand(0)->getType())) return FiniteSet::make_top();
        unsigned obw = ic->getOperand(0)->getType()->getIntegerBitWidth();
        FiniteSet s0 = get_val(ic->getOperand(0));
        FiniteSet s1 = get_val(ic->getOperand(1));
        if (s0.kind == FiniteSet::Bot || s1.kind == FiniteSet::Bot) return FiniteSet{};
        if (s0.kind == FiniteSet::Top || s1.kind == FiniteSet::Top) return FiniteSet::make_top();
        if (static_cast<unsigned>(s0.count) * s1.count > 16) return FiniteSet::make_top();
        FiniteSet out;
        for (uint8_t i = 0; i < s0.count; ++i) {
          for (uint8_t j = 0; j < s1.count; ++j) {
            bool cmp =
                llvm::ICmpInst::compare(llvm::APInt(obw, s0.vals[i]), llvm::APInt(obw, s1.vals[j]), ic->getPredicate());
            out.insert(cmp ? 1ULL : 0ULL);
          }
        }
        return out;
      }
      return FiniteSet::make_top();
    };

    while (!fwl.empty()) {
      llvm::Instruction* I = fwl.front();
      fwl.pop_front();
      in_fwl.erase(I);
      FiniteSet next = eval_inst(I);
      if (lat[I].join(next)) {
        for (llvm::User* u : I->users()) {
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) push_f(ui);
        }
      }
    }

    uint32_t folded = 0;
    std::vector<llvm::Instruction*> to_erase;
    for (llvm::BasicBlock* bb : order) {
      for (llvm::Instruction& I : *bb) {
        auto it = lat.find(&I);
        if (it == lat.end() || it->second.kind != FiniteSet::Set || it->second.count != 1) continue;
        if (I.mayHaveSideEffects()) continue;
        llvm::Constant* c = llvm::ConstantInt::get(I.getType(), it->second.vals[0]);
        I.replaceAllUsesWith(c);
        to_erase.push_back(&I);
        ++folded;
      }
    }
    for (llvm::Instruction* dead : to_erase) {
      if (dead->use_empty()) dead->eraseFromParent();
    }
    return folded;
  };

  for (auto& F : *mod_) {
    if (!F.isDeclaration()) {
      total += fold_finite_set_constants(F);
    }
  }
  return total;
}

uint32_t LiftedModule::simplify_mba_cobra(bool verify_z3, uint32_t max_vars, uint32_t min_ast_size,
                                          uint32_t total_timeout_ms, uint32_t max_exprs) {
  return CoBRAEngine::simplify_module(*this, verify_z3, max_vars, min_ast_size, total_timeout_ms, max_exprs);
}

uint32_t LiftedModule::fold_opaque_predicates(const OverlayMap* overlay, uint32_t timeout_ms) {
  return Z3Engine::fold_opaque_predicates(*this, overlay, timeout_ms);
}

uint32_t LiftedModule::resolve_indirect_branches(const OverlayMap* overlay, uint32_t max_targets, uint32_t timeout_ms) {
  return Z3Engine::resolve_in_module_indirect_branches(*this, overlay, max_targets, timeout_ms);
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

uint32_t LiftedModule::cleanup_split_phis() {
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
      for (auto& I : bb) {
        auto* phi = llvm::dyn_cast<llvm::PHINode>(&I);
        if (!phi || !phi->getType()->isIntegerTy()) continue;
        unsigned bw = phi->getType()->getIntegerBitWidth();
        if (bw != 32 && bw != 64) continue;

        llvm::SmallVector<llvm::Value*, 4> cands;
        auto add_cand = [&](llvm::Value* v) {
          if (!v || v == phi || v->getType() != phi->getType()) return;
          if (std::find(cands.begin(), cands.end(), v) == cands.end()) cands.push_back(v);
        };
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          llvm::Value* inc = phi->getIncomingValue(i);
          if (!llvm::isa<llvm::PHINode>(inc)) add_cand(inc);
          llvm::Value *a = nullptr, *b = nullptr;
          if (match_bit_recombine(inc, a, b)) {
            if (!llvm::isa<llvm::PHINode>(a)) add_cand(a);
            if (!llvm::isa<llvm::PHINode>(b)) add_cand(b);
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
            if (auto* ti = llvm::dyn_cast<llvm::TruncInst>(u)) {
              if (ti->getOperand(0) == V) return true;
            }
            if (auto* ti = llvm::dyn_cast<llvm::TruncInst>(V)) {
              if (ti->getOperand(0) == u) return true;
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
            } else {
              llvm::Value *a = nullptr, *b = nullptr;
              if (match_bit_recombine(inst, a, b)) {
                if (!is_root(a) && S.insert(a).second) q.push_back(a);
                if (!is_root(b) && S.insert(b).second) q.push_back(b);
              } else {
                ok = false;
                break;
              }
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
  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    llvm::DominatorTree DT(F);
    bool progress = true;
    unsigned iter = 0;
    while (progress && ++iter < kMaxCleanupIters) {
      progress = false;
      DT.recalculate(F);
      if (simplify_paired_lo_hi(F, DT) || collapse_closed_split_phis(F, DT)) {
        ++total;
        progress = true;
      }
    }
  }
  return total;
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

IRMetrics LiftedModule::run_passes(const std::string& pipeline, const OverlayMap* overlay) {
  if (pipeline.empty()) return metrics();

  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;

  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  register_karyo_passes(PB, *this, overlay);

  // If the caller already passed structured NewPM syntax (contains '(' or ')'), parse directly.
  if (pipeline.find('(') != std::string::npos || pipeline.find(')') != std::string::npos) {
    llvm::ModulePassManager MPM;
    if (auto err = PB.parsePassPipeline(MPM, pipeline)) {
      throw std::runtime_error("Invalid LLVM pass pipeline '" + pipeline + "': " + llvm::toString(std::move(err)));
    }
    MPM.run(*mod_, MAM);
  } else {
    // Split flat comma-separated pipeline into module-level items (Karyo PassInfoMixin passes,
    // `default<O*>`, and LLVM module passes) and function-level pass groups wrapped in `function(...)`.
    std::vector<std::string> tokens;
    {
      std::stringstream ss(pipeline);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        if (!tok.empty()) tokens.push_back(tok);
      }
    }

    auto is_module_level = [&](const std::string& tok) -> bool {
      if (is_karyo_pass_name(tok)) return true;
      if (tok.starts_with("default<")) return true;  // KARYO-ALLOW: LLVM pipeline prefix
      llvm::FunctionPassManager probe_fpm;
      if (auto err = PB.parsePassPipeline(probe_fpm, tok)) {
        llvm::consumeError(std::move(err));
        return true;
      }
      return false;
    };

    std::vector<std::string> module_elems;
    std::vector<std::string> pending_fn;
    auto flush_fn = [&]() {
      if (pending_fn.empty()) return;
      std::string group = "function(";
      for (size_t i = 0; i < pending_fn.size(); ++i) {
        if (i > 0) group += ",";
        group += pending_fn[i];
      }
      group += ")";
      module_elems.push_back(std::move(group));
      pending_fn.clear();
    };

    for (const auto& tok : tokens) {
      std::string norm = (tok == "instcombine") ? "instcombine<max-iterations=4>" : tok;
      if (is_module_level(norm)) {
        flush_fn();
        module_elems.push_back(std::move(norm));
      } else {
        pending_fn.push_back(std::move(norm));
      }
    }
    flush_fn();

    if (!module_elems.empty()) {
      std::string joined;
      for (size_t i = 0; i < module_elems.size(); ++i) {
        if (i > 0) joined += ",";
        joined += module_elems[i];
      }
      llvm::ModulePassManager MPM;
      if (auto err = PB.parsePassPipeline(MPM, joined)) {
        throw std::runtime_error("Invalid LLVM pass pipeline '" + joined + "': " + llvm::toString(std::move(err)));
      }
      MPM.run(*mod_, MAM);
    }
  }

  return metrics();
}

}  // namespace karyo
