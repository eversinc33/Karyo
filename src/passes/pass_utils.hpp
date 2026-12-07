#pragma once

#include <karyo/llvm_lifter.hpp>

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/KnownBits.h>

#include <cstdint>
#include <optional>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo::passes {

inline constexpr unsigned kLocalAS = 0;   // Promotable registers, stack allocas, VM context
inline constexpr unsigned kTargetAS = 1;  // Target PE virtual memory (RAM / overlays)

inline llvm::ConstantRange compute_value_range_native(llvm::Value* v, const llvm::DataLayout& dl, unsigned depth) {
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

inline llvm::ConstantRange compute_value_range64(llvm::Value* v, const llvm::DataLayout& dl, Arch arch,
                                                 unsigned depth = 8) {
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

inline std::optional<VA> extract_const_inttoptr_va(const llvm::Value* v) {
  if (const auto* ce = llvm::dyn_cast_or_null<llvm::ConstantExpr>(v);
      ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0));
        ci && ci->getValue().getActiveBits() <= 64) {
      return ci->getZExtValue();
    }
  }
  return std::nullopt;
}

inline llvm::Value* unwrap_target_int_offset(llvm::Value* ptr_op, const llvm::DataLayout& dl, int64_t& extra_const) {
  extra_const = 0;
  while (auto* gep = llvm::dyn_cast_or_null<llvm::GEPOperator>(ptr_op)) {
    llvm::APInt ap(64, 0);
    if (!gep->accumulateConstantOffset(dl, ap)) return nullptr;
    extra_const += ap.getSExtValue();
    ptr_op = gep->getPointerOperand();
  }
  if (auto* itp = llvm::dyn_cast_or_null<llvm::IntToPtrInst>(ptr_op)) return itp->getOperand(0);
  if (auto* ce = llvm::dyn_cast_or_null<llvm::ConstantExpr>(ptr_op)) {
    if (ce->getOpcode() == llvm::Instruction::IntToPtr) return ce->getOperand(0);
  }
  return nullptr;
}

inline llvm::Value* get_mem_ptr_if_as(llvm::Instruction* inst, unsigned addrspace, bool skip_volatile_atomic = false) {
  if (auto* ld = llvm::dyn_cast_or_null<llvm::LoadInst>(inst)) {
    if (ld->getPointerAddressSpace() != addrspace) return nullptr;
    if (skip_volatile_atomic && (ld->isVolatile() || ld->isAtomic())) return nullptr;
    return ld->getPointerOperand();
  }
  if (auto* st = llvm::dyn_cast_or_null<llvm::StoreInst>(inst)) {
    if (st->getPointerAddressSpace() != addrspace) return nullptr;
    if (skip_volatile_atomic && (st->isVolatile() || st->isAtomic())) return nullptr;
    return st->getPointerOperand();
  }
  return nullptr;
}

inline bool clone_mem_inst_with_ptr(llvm::Instruction* mem_inst, llvm::Value* new_ptr, llvm::IRBuilder<>& B) {
  if (auto* ld = llvm::dyn_cast_or_null<llvm::LoadInst>(mem_inst)) {
    auto* nld = B.CreateAlignedLoad(ld->getType(), new_ptr, ld->getAlign(), ld->isVolatile());
    ld->replaceAllUsesWith(nld);
    return true;
  }
  if (auto* st = llvm::dyn_cast_or_null<llvm::StoreInst>(mem_inst)) {
    B.CreateAlignedStore(st->getValueOperand(), new_ptr, st->getAlign(), st->isVolatile());
    return true;
  }
  return false;
}

inline std::optional<VA> extract_const_target_va(const llvm::Value* ptr_val, Arch arch = Arch::X86_64) {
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

/// Summarizes all instructions in a function that may write to target virtual memory
/// (`addrspace(1)`), enabling sound CFG-order alias queries before folding overlay loads.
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

/// Rewrites surviving synthetic concolic stack VAs (recorded in `!karyo.local_frame`)
/// and frame-derived `addrspace(1)` loads/stores onto a local `addrspace(0)` frame alloca.
uint32_t localize_stack_frame_in_module(llvm::Module& mod, Arch arch);

}  // namespace karyo::passes
