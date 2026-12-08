#pragma once

#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>

#include <cstdint>
#include <limits>
#include <unordered_set>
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
    llvm::APInt off = ir::gep_offset_apint(dl, ptr);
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
          llvm::APInt gap = ir::gep_offset_apint(dl, gep);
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

/// Returns a byte-size when `ty` is a non-scalable scalar integer or fixed vector up to 16 bytes,
/// or 0 otherwise (treating stores of larger/aggregate types conservatively as escaping).
inline unsigned alloca_forwardable_store_bytes(const llvm::Type* ty, const llvm::DataLayout& dl) {
  if (!ty) return 0;
  if (const auto* it = llvm::dyn_cast<llvm::IntegerType>(ty)) {
    if ((it->getBitWidth() % 8) == 0 && it->getBitWidth() > 0 && it->getBitWidth() <= 128) {
      return it->getBitWidth() / 8;
    }
    return 0;
  }
  if (const auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    if (const auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType())) {
      unsigned tot = et->getBitWidth() * vt->getNumElements();
      if ((et->getBitWidth() % 8) == 0 && tot > 0 && tot <= 128) return tot / 8;
    }
    return 0;
  }
  llvm::TypeSize tsz = dl.getTypeStoreSize(const_cast<llvm::Type*>(ty));
  if (!tsz.isScalable() && tsz.getFixedValue() > 0 && tsz.getFixedValue() <= 16) {
    return static_cast<unsigned>(tsz.getFixedValue());
  }
  return 0;
}

/// Collects flow-sensitive escape instructions for `ai` (tracking pointer derivations as well as
/// `ptrtoint` values spilled back into `ai` and reloaded later along reachable CFG paths).
/// If a non-instruction / ConstantExpr use escapes globally, `ai` itself is included in the set.
inline std::unordered_set<llvm::Instruction*> collect_alloca_escape_points(
    llvm::AllocaInst* ai, const llvm::DataLayout& dl, ir::CfgReachabilityCache* cfg_reach_cache = nullptr) {
  struct ConstLoad {
    llvm::LoadInst* li = nullptr;
    int64_t lo = 0;
    int64_t hi = 0;
  };
  std::vector<ConstLoad> const_loads;
  std::vector<llvm::LoadInst*> dyn_loads;
  {
    std::vector<llvm::Value*> scan_work{ai};
    std::unordered_set<llvm::Value*> scan_seen{ai};
    while (!scan_work.empty()) {
      llvm::Value* cur = scan_work.back();
      scan_work.pop_back();
      for (llvm::User* usr : cur->users()) {
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          if (scan_seen.insert(gep).second) scan_work.push_back(gep);
        } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
          if (scan_seen.insert(bc).second) scan_work.push_back(bc);
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(usr); li && li->getPointerOperand() == cur) {
          llvm::APInt off = ir::gep_offset_apint(dl, li->getPointerOperand());
          llvm::Value* base = li->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, off, true);
          llvm::TypeSize lsz = dl.getTypeStoreSize(li->getType());
          if (base == ai && !lsz.isScalable() && lsz.getFixedValue() > 0) {
            int64_t lo = off.getSExtValue();
            int64_t hi = lo + static_cast<int64_t>(lsz.getFixedValue());
            const_loads.push_back(ConstLoad{li, lo, hi});
          } else {
            dyn_loads.push_back(li);
          }
        }
      }
    }
  }

  ir::CfgReachabilityCache owned_cfg_reach;
  ir::CfgReachabilityCache& cfg_reach = cfg_reach_cache ? *cfg_reach_cache : owned_cfg_reach;

  std::unordered_set<llvm::Instruction*> escapes;
  std::vector<llvm::Value*> ptr_work{ai};
  std::unordered_set<llvm::Value*> ptr_seen{ai};
  std::vector<llvm::Value*> int_work;
  std::unordered_set<llvm::Value*> int_seen;

  auto push_int = [&](llvm::Value* v) {
    if (int_seen.insert(v).second) int_work.push_back(v);
  };

  auto handle_int_store = [&](llvm::StoreInst* si) {
    llvm::Value* ptr = si->getPointerOperand();
    llvm::APInt off(dl.getIndexTypeSizeInBits(ptr->getType()), 0);
    llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
    unsigned store_sz = alloca_forwardable_store_bytes(si->getValueOperand()->getType(), dl);
    if (base != ai || store_sz == 0) {
      escapes.insert(si);
      return;
    }
    int64_t s_lo = off.getSExtValue();
    int64_t s_hi = s_lo + static_cast<int64_t>(store_sz);
    for (llvm::LoadInst* dl_inst : dyn_loads) {
      if (cfg_reach.can_reach_inst(si, dl_inst)) {
        push_int(dl_inst);
      }
    }
    for (const ConstLoad& cl : const_loads) {
      if (cl.lo < s_hi && cl.hi > s_lo && cfg_reach.can_reach_inst(si, cl.li)) {
        push_int(cl.li);
      }
    }
  };

  while (!ptr_work.empty() || !int_work.empty()) {
    while (!ptr_work.empty()) {
      llvm::Value* cur = ptr_work.back();
      ptr_work.pop_back();
      for (llvm::Use& u : cur->uses()) {
        llvm::User* usr = u.getUser();
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          if (ptr_seen.insert(gep).second) ptr_work.push_back(gep);
        } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
          if (ptr_seen.insert(bc).second) ptr_work.push_back(bc);
        } else if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(usr)) {
          push_int(pti);
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(usr)) {
          if (li->getPointerOperand() != cur) escapes.insert(li);
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          if (si->getValueOperand() == cur) {
            handle_int_store(si);
          } else if (si->getPointerOperand() != cur) {
            escapes.insert(si);
          }
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
          if (msi->getRawDest() != cur) escapes.insert(msi);
        } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(usr)) {
          auto id = ii->getIntrinsicID();
          if (id != llvm::Intrinsic::lifetime_start && id != llvm::Intrinsic::lifetime_end) {
            escapes.insert(ii);
          }
        } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(usr)) {
          llvm::Function* cal_f = ci->getCalledFunction();
          if (!(cal_f && cal_f->getName() == intrinsics::kClobberRange && ci->arg_size() >= 2 &&
                ci->getArgOperand(0) == cur && u.getOperandNo() == 0)) {
            escapes.insert(ci);
          }
        } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(usr)) {
          escapes.insert(inst);
        } else {
          // ConstantExpr or non-instruction use: treat as escaped from entry.
          escapes.insert(ai);
        }
      }
    }
    while (!int_work.empty()) {
      llvm::Value* cur = int_work.back();
      int_work.pop_back();
      for (llvm::Use& u : cur->uses()) {
        llvm::User* usr = u.getUser();
        if (llvm::isa<llvm::ICmpInst>(usr)) {
          continue;
        }
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(usr)) {
          push_int(bo);
        } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(usr)) {
          auto opc = ci->getOpcode();
          if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc ||
              opc == llvm::Instruction::BitCast) {
            push_int(ci);
          } else {
            escapes.insert(ci);
          }
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(usr)) {
          push_int(sel);
        } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(usr)) {
          push_int(phi);
        } else if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(usr)) {
          push_int(fr);
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          if (si->getValueOperand() == cur) {
            handle_int_store(si);
          } else {
            escapes.insert(si);
          }
        } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(usr)) {
          escapes.insert(inst);
        } else {
          escapes.insert(ai);
        }
      }
    }
  }
  return escapes;
}

}  // namespace karyo::passes
