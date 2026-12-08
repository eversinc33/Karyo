#pragma once

#include <karyo/intrinsics.hpp>
#include "pass_utils.hpp"

#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace karyo::passes {

struct AllocaAnalysisOptions {
  bool require_constant_offsets = true;
  bool allow_clobber_range = false;
  bool allow_phi_select = false;
  bool allow_mem_transfer = false;
  bool check_access_in_bounds = true;
};

struct AllocaByteUse {
  llvm::Instruction* inst = nullptr;
  uint64_t offset = 0;
  uint64_t size = 0;
  bool has_const_offset = false;
};

struct AllocaSummary {
  llvm::AllocaInst* alloca_inst = nullptr;
  uint64_t alloc_bytes = 0;
  bool escaped = false;
  std::vector<llvm::Value*> ptr_values;
  std::vector<llvm::Instruction*> ptr_ops;
  std::vector<AllocaByteUse> loads;
  std::vector<AllocaByteUse> stores;
  std::vector<AllocaByteUse> memsets;
  std::vector<AllocaByteUse> clobber_ranges;
  std::vector<llvm::Instruction*> lifetimes;
  std::vector<llvm::Instruction*> mem_transfers;
};

/// Analyzes pointer uses of a static `AllocaInst` and classifies escape status and byte-range accesses.
inline AllocaSummary analyze_static_alloca(llvm::AllocaInst* ai, const llvm::DataLayout& dl,
                                           const AllocaAnalysisOptions& opts = {}) {
  AllocaSummary summary;
  summary.alloca_inst = ai;
  if (!ai || !ai->isStaticAlloca()) {
    summary.escaped = true;
    return summary;
  }

  std::optional<llvm::TypeSize> asz = ai->getAllocationSize(dl);
  if (!asz || asz->isScalable()) {
    summary.escaped = true;
    return summary;
  }
  summary.alloc_bytes = asz->getFixedValue();

  auto resolve_const_off = [&](llvm::Value* ptr, uint64_t& out_off) -> bool {
    llvm::APInt off = gep_offset_apint(dl, ptr);
    llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
    if (base != ai) return false;
    if (off.getBitWidth() > 64 && !off.isSignedIntN(64)) return false;
    int64_t soff = off.getSExtValue();
    if (soff < 0) return false;
    out_off = static_cast<uint64_t>(soff);
    return true;
  };

  auto in_bounds = [&](uint64_t off, uint64_t sz) -> bool {
    return sz <= summary.alloc_bytes && off <= summary.alloc_bytes - sz;
  };

  std::vector<llvm::Value*> work{ai};
  llvm::DenseSet<llvm::Value*> seen;
  seen.insert(ai);
  summary.ptr_values.push_back(ai);

  while (!work.empty() && !summary.escaped) {
    llvm::Value* cur = work.back();
    work.pop_back();

    for (llvm::Use& u : cur->uses()) {
      llvm::User* usr = u.getUser();
      if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
        if (gep->getPointerOperand() != cur || u.getOperandNo() != 0) {
          summary.escaped = true;
          break;
        }
        if (opts.require_constant_offsets) {
          llvm::APInt gap = gep_offset_apint(dl, gep);
          if (!gep->accumulateConstantOffset(dl, gap)) {
            summary.escaped = true;
            break;
          }
        }
        if (seen.insert(gep).second) {
          work.push_back(gep);
          summary.ptr_values.push_back(gep);
          summary.ptr_ops.push_back(gep);
        }
      } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
        if (seen.insert(bc).second) {
          work.push_back(bc);
          summary.ptr_values.push_back(bc);
          summary.ptr_ops.push_back(bc);
        }
      } else if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastInst>(usr)) {
        if (asc->getSrcAddressSpace() != asc->getDestAddressSpace()) {
          summary.escaped = true;
          break;
        }
        if (seen.insert(asc).second) {
          work.push_back(asc);
          summary.ptr_values.push_back(asc);
          summary.ptr_ops.push_back(asc);
        }
      } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(usr)) {
        if (!opts.allow_phi_select || u.getOperandNo() == 0) {
          summary.escaped = true;
          break;
        }
        if (seen.insert(sel).second) {
          work.push_back(sel);
          summary.ptr_values.push_back(sel);
          summary.ptr_ops.push_back(sel);
        }
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(usr)) {
        if (!opts.allow_phi_select) {
          summary.escaped = true;
          break;
        }
        if (seen.insert(phi).second) {
          work.push_back(phi);
          summary.ptr_values.push_back(phi);
          summary.ptr_ops.push_back(phi);
        }
      } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(usr)) {
        if (ld->isVolatile() || ld->isAtomic() || ld->getPointerOperand() != cur) {
          summary.escaped = true;
          break;
        }
        llvm::TypeSize tsz = dl.getTypeStoreSize(ld->getType());
        if (tsz.isScalable()) {
          summary.escaped = true;
          break;
        }
        uint64_t sz = tsz.getFixedValue();
        uint64_t off = 0;
        bool has_off = resolve_const_off(cur, off);
        if (has_off && opts.check_access_in_bounds && !in_bounds(off, sz)) {
          summary.escaped = true;
          break;
        }
        if (opts.require_constant_offsets && !has_off) {
          summary.escaped = true;
          break;
        }
        summary.loads.push_back({ld, has_off ? off : 0, sz, has_off});
      } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(usr)) {
        if (st->isVolatile() || st->isAtomic() || st->getPointerOperand() != cur || st->getValueOperand() == cur) {
          summary.escaped = true;
          break;
        }
        llvm::TypeSize tsz = dl.getTypeStoreSize(st->getValueOperand()->getType());
        if (tsz.isScalable()) {
          summary.escaped = true;
          break;
        }
        uint64_t sz = tsz.getFixedValue();
        uint64_t off = 0;
        bool has_off = resolve_const_off(cur, off);
        if (has_off && opts.check_access_in_bounds && !in_bounds(off, sz)) {
          summary.escaped = true;
          break;
        }
        if (opts.require_constant_offsets && !has_off) {
          summary.escaped = true;
          break;
        }
        summary.stores.push_back({st, has_off ? off : 0, sz, has_off});
      } else if (auto* ms = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
        if (ms->isVolatile() || ms->getRawDest() != cur || u.getOperandNo() != 0) {
          summary.escaped = true;
          break;
        }
        auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(ms->getLength());
        bool has_const_len = len_ci && len_ci->getValue().getActiveBits() <= 64;
        uint64_t len = has_const_len ? len_ci->getZExtValue() : 0;
        uint64_t off = 0;
        bool has_off = has_const_len && resolve_const_off(cur, off);
        if (has_off && len > std::numeric_limits<uint64_t>::max() - off) {
          has_off = false;
        }
        if (has_off && opts.check_access_in_bounds && !in_bounds(off, len)) {
          summary.escaped = true;
          break;
        }
        if (opts.require_constant_offsets && !has_off) {
          summary.escaped = true;
          break;
        }
        summary.memsets.push_back({ms, has_off ? off : 0, has_const_len ? len : 0, has_off});
      } else if (auto* mt = llvm::dyn_cast<llvm::MemTransferInst>(usr)) {
        if (!opts.allow_mem_transfer || mt->isVolatile() || (mt->getRawSource() != cur && mt->getRawDest() != cur)) {
          summary.escaped = true;
          break;
        }
        summary.mem_transfers.push_back(mt);
      } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(usr)) {
        auto id = ii->getIntrinsicID();
        if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) {
          summary.lifetimes.push_back(ii);
        } else {
          summary.escaped = true;
          break;
        }
      } else if (auto* call = llvm::dyn_cast<llvm::CallInst>(usr)) {
        llvm::Function* cal_f = call->getCalledFunction();
        if (opts.allow_clobber_range && cal_f && cal_f->getName() == intrinsics::kClobberRange &&
            call->arg_size() >= 2 && call->getArgOperand(0) == cur && u.getOperandNo() == 0) {
          auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
          const bool has_const_len = len_ci && len_ci->getValue().getActiveBits() <= 64;
          const uint64_t len = has_const_len ? len_ci->getZExtValue() : 0;
          uint64_t off = 0;
          bool has_off = has_const_len && resolve_const_off(cur, off);
          if (has_off && len > std::numeric_limits<uint64_t>::max() - off) {
            has_off = false;
          }
          if (has_off && opts.check_access_in_bounds && !in_bounds(off, len)) {
            summary.escaped = true;
            break;
          }
          if (opts.require_constant_offsets && !has_off) {
            summary.escaped = true;
            break;
          }
          summary.clobber_ranges.push_back({call, has_off ? off : 0, len, has_off});
        } else {
          summary.escaped = true;
          break;
        }
      } else {
        summary.escaped = true;
        break;
      }
    }
  }

  if (!summary.escaped && opts.allow_phi_select) {
    auto is_alloca_or_undef = [&](const llvm::Value* v) -> bool {
      return llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v) || seen.contains(v);
    };
    for (llvm::Instruction* pi : summary.ptr_ops) {
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(pi)) {
        if (!is_alloca_or_undef(sel->getTrueValue()) || !is_alloca_or_undef(sel->getFalseValue())) {
          summary.escaped = true;
          break;
        }
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(pi)) {
        for (const llvm::Value* inc : phi->incoming_values()) {
          if (!is_alloca_or_undef(inc)) {
            summary.escaped = true;
            break;
          }
        }
        if (summary.escaped) break;
      }
    }
  }

  return summary;
}

}  // namespace karyo::passes
