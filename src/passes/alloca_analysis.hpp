#pragma once

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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

inline bool checked_add_i64(int64_t a, int64_t b, int64_t& out) {
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
      (b < 0 && a < std::numeric_limits<int64_t>::min() - b)) {
    return false;
  }
  out = a + b;
  return true;
}

inline bool alloca_range_in_index_bounds(const llvm::AllocaInst* ai, int64_t off, uint64_t len,
                                         const llvm::DataLayout& dl) {
  if (off < 0) return false;
  if (len > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - static_cast<uint64_t>(off)) return false;
  const unsigned idx_bits = dl.getIndexTypeSizeInBits(ai->getType());
  if (idx_bits == 0 || idx_bits > 64) return false;
  if (idx_bits < 64) {
    const uint64_t max_idx = (uint64_t{1} << (idx_bits - 1)) - 1;
    if (static_cast<uint64_t>(off) > max_idx || len > max_idx - static_cast<uint64_t>(off)) return false;
  }
  return true;
}

/// Returns true if static `AllocaInst` `ai` is referenced by any `lifetime.start`/`lifetime.end`
/// intrinsic, or if the enclosing function contains any lifetime intrinsic whose pointer argument
/// cannot be proven to belong to a distinct `AllocaInst`.
inline bool alloca_has_lifetime_intrinsics(const llvm::AllocaInst* ai) {
  if (!ai || !ai->getFunction()) return true;
  llvm::SmallVector<const llvm::Value*, 16> work{ai};
  llvm::DenseSet<const llvm::Value*> seen;
  seen.insert(ai);
  constexpr size_t kMaxVisited = 256;
  while (!work.empty()) {
    const llvm::Value* cur = work.pop_back_val();
    for (const llvm::User* u : cur->users()) {
      if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u)) {
        if (ii->isLifetimeStartOrEnd()) return true;
      } else if (llvm::isa<llvm::GEPOperator>(u) || llvm::isa<llvm::BitCastOperator>(u) ||
                 llvm::isa<llvm::AddrSpaceCastOperator>(u) || llvm::isa<llvm::SelectInst>(u) ||
                 llvm::isa<llvm::PHINode>(u) || llvm::isa<llvm::FreezeInst>(u)) {
        if (seen.size() >= kMaxVisited) return true;
        if (seen.insert(u).second) work.push_back(u);
      }
    }
  }
  for (const llvm::BasicBlock& BB : *ai->getFunction()) {
    for (const llvm::Instruction& I : BB) {
      const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
      if (!ii || !ii->isLifetimeStartOrEnd()) continue;
      if (ii->arg_size() < 2) return true;
      const llvm::Value* base = ii->getArgOperand(1)->stripPointerCastsAndAliases();
      const auto* other_ai = llvm::dyn_cast<llvm::AllocaInst>(base);
      if (!other_ai || other_ai == ai) return true;
    }
  }
  return false;
}

/// Accumulates the signed/modular byte-offset range of `gep` into `acc` (of width `W`).
/// Returns `false` on unsupported aggregate indices, overflow, or unbounded/full ranges.
inline bool accumulate_gep_byte_range(const llvm::GEPOperator* gep, const llvm::DataLayout& dl, unsigned W,
                                      const llvm::BasicBlock* ctx_bb, llvm::ConstantRange& acc,
                                      const llvm::Instruction* strict_ctx_inst = nullptr,
                                      const llvm::DominatorTree* strict_dt = nullptr) {
  if (!gep || W == 0 || W > 64) return false;
  const uint64_t signed_limit = (W == 64) ? (uint64_t{1} << 63) : (uint64_t{1} << (W - 1));
  for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
    const llvm::Value* idx = gti.getOperand();
    if (gti.isStruct()) {
      const auto* ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(idx);
      llvm::StructType* st = gti.getStructTypeOrNull();
      if (!ci || !st || ci->getValue().getActiveBits() > 64 || ci->getZExtValue() >= st->getNumElements()) {
        return false;
      }
      const uint64_t elem_off = dl.getStructLayout(st)->getElementOffset(static_cast<unsigned>(ci->getZExtValue()));
      if (elem_off >= signed_limit) return false;
      acc = acc.add(llvm::ConstantRange(llvm::APInt(W, elem_off)));
      if (acc.isEmptySet() || acc.isFullSet()) return false;
      continue;
    }

    llvm::Type* ety = gti.getIndexedType();
    if (!ety || !ety->isSized()) return false;
    const llvm::TypeSize tsz = dl.getTypeAllocSize(ety);
    if (tsz.isScalable()) return false;
    const uint64_t elem_sz = tsz.getFixedValue();
    if (elem_sz >= signed_limit) return false;
    if (!idx || !idx->getType()->isIntegerTy()) return false;

    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
      const llvm::APInt iv = ci->getValue().sextOrTrunc(W);
      const llvm::APInt delta = iv * llvm::APInt(W, elem_sz);
      acc = acc.add(llvm::ConstantRange(delta));
      if (acc.isEmptySet() || acc.isFullSet()) return false;
      continue;
    }

    if (elem_sz == 0) return false;
    const unsigned idx_bw = idx->getType()->getIntegerBitWidth();
    if (idx_bw == 0 || idx_bw > 64) return false;
    const llvm::BasicBlock* safe_ctx_bb = nullptr;
    if (strict_ctx_inst && strict_dt) {
      if (llvm::isGuaranteedNotToBeUndefOrPoison(idx, /*AC=*/nullptr, strict_ctx_inst, strict_dt)) {
        safe_ctx_bb = strict_ctx_inst->getParent();
      }
    } else if (!has_undef_poison_or_freeze(idx) || llvm::isa<llvm::FreezeInst>(idx)) {
      safe_ctx_bb = ctx_bb;
    }
    const bool strict_noundef = (strict_ctx_inst != nullptr && strict_dt != nullptr);
    llvm::ConstantRange r =
        ir::compute_value_range_native(const_cast<llvm::Value*>(idx), dl, 8, nullptr, safe_ctx_bb, strict_noundef);
    if (r.isEmptySet() || r.isFullSet()) return false;
    r = r.sextOrTrunc(W);
    if (r.isEmptySet() || r.isFullSet()) return false;
    r = r.multiply(llvm::ConstantRange(llvm::APInt(W, elem_sz)));
    if (r.isEmptySet() || r.isFullSet()) return false;
    acc = acc.add(r);
    if (acc.isEmptySet() || acc.isFullSet()) return false;
  }
  return true;
}

/// Computes a conservative non-negative byte interval `[out_lo, out_hi_excl)` within static
/// alloca `uai` that may be accessed by an `access_sz`-byte memory operation through `ptr`.
/// Uses exact pointer-index-width `ConstantRange` arithmetic across GEP chains without peeling
/// `freeze` or crossing address spaces. Returns `true` when bounded (with `out_lo == out_hi_excl == 0`
/// if the access is strictly at negative offsets before byte 0); returns `false` on unbounded or
/// wrapping ranges. If `out_raw_smin` is non-null, writes the unclamped signed minimum byte offset.
inline bool resolve_alloca_gep_byte_range(const llvm::Value* ptr, const llvm::AllocaInst* uai,
                                          const llvm::DataLayout& dl, uint64_t access_sz, int64_t& out_lo,
                                          int64_t& out_hi_excl, const llvm::BasicBlock* ctx_bb = nullptr,
                                          int64_t* out_raw_smin = nullptr) {
  if (!ptr || !uai || !ptr->getType()->isPointerTy() || !uai->isStaticAlloca()) return false;
  if (access_sz == 0 || access_sz > 4096) return false;
  const unsigned W = dl.getIndexTypeSizeInBits(uai->getType());
  if (W == 0 || W > 64) return false;
  const unsigned uai_as = uai->getAddressSpace();
  if (ptr->getType()->getPointerAddressSpace() != uai_as) return false;

  std::optional<llvm::TypeSize> asz = uai->getAllocationSize(dl);
  if (!asz || asz->isScalable()) return false;
  const uint64_t alloc_bytes = asz->getFixedValue();
  if (alloc_bytes == 0 || !alloca_range_in_index_bounds(uai, 0, alloc_bytes, dl)) return false;

  llvm::SmallVector<const llvm::GEPOperator*, 8> geps;
  const llvm::Value* cur = ptr;
  unsigned depth = 0;
  while (cur != uai) {
    if (++depth > 64) return false;
    if (!cur || !cur->getType()->isPointerTy() || cur->getType()->getPointerAddressSpace() != uai_as ||
        dl.getIndexTypeSizeInBits(cur->getType()) != W) {
      return false;
    }
    if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      cur = bc->getOperand(0);
    } else if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
      if (asc->getSrcAddressSpace() != asc->getDestAddressSpace()) return false;
      cur = asc->getOperand(0);
    } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      geps.push_back(gep);
      cur = gep->getPointerOperand();
    } else {
      return false;
    }
  }

  llvm::ConstantRange acc(llvm::APInt(W, 0));
  for (auto it = geps.rbegin(); it != geps.rend(); ++it) {
    if (!accumulate_gep_byte_range(*it, dl, W, ctx_bb, acc)) return false;
  }

  if (acc.isEmptySet() || acc.isFullSet() || acc.isSignWrappedSet()) return false;
  const int64_t smin = acc.getSignedMin().getSExtValue();
  const int64_t smax = acc.getSignedMax().getSExtValue();
  int64_t hi_excl = 0;
  if (!checked_add_i64(smax, static_cast<int64_t>(access_sz), hi_excl)) return false;
  if (W < 64 && hi_excl > static_cast<int64_t>((uint64_t{1} << (W - 1)) - 1)) return false;
  if (out_raw_smin) *out_raw_smin = smin;
  if (hi_excl <= 0) {
    out_lo = 0;
    out_hi_excl = 0;
    return true;
  }
  out_lo = std::max<int64_t>(0, smin);
  out_hi_excl = hi_excl;
  return true;
}

/// Returns true iff `inst` is an equality `ICmpInst` comparing `ai` (or an in-bounds constant
/// offset within `ai`, optionally via a single full-width `ptrtoint`) against null/zero when
/// null pointers are invalid in `ai`'s address space.
inline bool is_pure_non_escaping_alloca_null_check(const llvm::Instruction* inst, const llvm::AllocaInst* ai,
                                                   const llvm::DataLayout& dl) {
  if (!inst || !ai || !ai->isStaticAlloca() || !ai->getFunction()) return false;
  if (llvm::NullPointerIsDefined(ai->getFunction(), ai->getAddressSpace())) return false;
  std::optional<llvm::TypeSize> asz = ai->getAllocationSize(dl);
  if (!asz || asz->isScalable()) return false;
  const uint64_t alloc_bytes = asz->getFixedValue();
  if (alloc_bytes == 0) return false;

  const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst);
  if (!ic || !ic->isEquality()) return false;

  auto is_null_or_zero = [](const llvm::Value* v) -> bool {
    if (llvm::isa<llvm::ConstantPointerNull>(v)) return true;
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return ci->isZero();
    return false;
  };

  const llvm::Value* op0 = ic->getOperand(0);
  const llvm::Value* op1 = ic->getOperand(1);
  const llvm::Value* other = nullptr;
  if (is_null_or_zero(op0) && !is_null_or_zero(op1)) {
    other = op1;
  } else if (is_null_or_zero(op1) && !is_null_or_zero(op0)) {
    other = op0;
  } else {
    return false;
  }

  if (other->getType()->isIntegerTy()) {
    if (!ir::is_full_width_ptrtoint(other, dl)) return false;
    other = llvm::cast<llvm::PtrToIntOperator>(other)->getPointerOperand();
  }
  if (!other->getType()->isPointerTy()) return false;
  if (other->getType()->getPointerAddressSpace() != ai->getAddressSpace()) return false;

  llvm::APInt off = ir::gep_offset_apint(dl, other);
  const llvm::Value* base = other->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
  if (base != ai) return false;
  if (off.getBitWidth() == 0 || (off.getBitWidth() > 64 && !off.isSignedIntN(64))) return false;
  const int64_t soff = off.getSExtValue();
  if (soff < 0 || static_cast<uint64_t>(soff) >= alloc_bytes) return false;
  return alloca_range_in_index_bounds(ai, soff, 1, dl);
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
  std::unordered_set<llvm::LoadInst*> const_loads_seen;
  std::vector<llvm::LoadInst*> dyn_loads;
  std::unordered_set<llvm::LoadInst*> dyn_loads_seen;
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
          int64_t lo = 0;
          int64_t hi = 0;
          if (base == ai && !lsz.isScalable() && lsz.getFixedValue() > 0 &&
              lsz.getFixedValue() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
              off.getBitWidth() > 0 && (off.getBitWidth() <= 64 || off.isSignedIntN(64)) &&
              alloca_range_in_index_bounds(ai, off.getSExtValue(), lsz.getFixedValue(), dl) &&
              checked_add_i64(off.getSExtValue(), static_cast<int64_t>(lsz.getFixedValue()), hi)) {
            lo = off.getSExtValue();
            if (const_loads_seen.insert(li).second) {
              const_loads.push_back(ConstLoad{li, lo, hi});
            }
          } else if (!const_loads_seen.contains(li) && dyn_loads_seen.insert(li).second) {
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
  std::vector<llvm::StoreInst*> self_int_stores;
  std::unordered_set<llvm::StoreInst*> self_int_stores_seen;

  auto push_int = [&](llvm::Value* v) {
    if (int_seen.insert(v).second) int_work.push_back(v);
  };
  auto propagate_reload = [&](llvm::LoadInst* li) {
    push_int(li);
    if (li->getType()->isPointerTy() && ptr_seen.insert(li).second) {
      ptr_work.push_back(li);
    }
  };
  auto record_self_int_store = [&](llvm::StoreInst* si) {
    if (self_int_stores_seen.insert(si).second) {
      self_int_stores.push_back(si);
    }
  };

  auto handle_int_store = [&](llvm::StoreInst* si) {
    llvm::Value* ptr = si->getPointerOperand();
    llvm::APInt off = ir::gep_offset_apint(dl, ptr);
    llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
    unsigned store_sz = alloca_forwardable_store_bytes(si->getValueOperand()->getType(), dl);
    int64_t s_lo = 0;
    int64_t s_hi = 0;
    const bool valid_const_self = (base == ai && !si->isVolatile() && !si->isAtomic() && store_sz > 0 &&
                                   off.getBitWidth() > 0 && (off.getBitWidth() <= 64 || off.isSignedIntN(64)) &&
                                   alloca_range_in_index_bounds(ai, off.getSExtValue(), store_sz, dl) &&
                                   checked_add_i64(off.getSExtValue(), static_cast<int64_t>(store_sz), s_hi));
    if (!valid_const_self) {
      escapes.insert(si);
      // Only propagate reloads of `ai` when the store's target pointer may alias `ai` (e.g. a
      // dynamic GEP on `ai`, an `inttoptr`, or a non-forwardable store into `ai` itself), never
      // when storing to a provably disjoint `AllocaInst`, `GlobalValue`, or `Argument`.
      bool may_write_ai = (base == ai);
      if (!may_write_ai) {
        const llvm::Value* ubase = ptr->stripPointerCastsAndAliases();
        while (auto* ugep = llvm::dyn_cast<llvm::GEPOperator>(ubase)) {
          ubase = ugep->getPointerOperand()->stripPointerCastsAndAliases();
        }
        may_write_ai = !(ubase != ai && (llvm::isa<llvm::AllocaInst>(ubase) || llvm::isa<llvm::GlobalValue>(ubase) ||
                                         llvm::isa<llvm::ConstantPointerNull>(ubase) ||
                                         llvm::isa<llvm::Argument>(ubase) || llvm::isa<llvm::UndefValue>(ubase)));
      }
      if (may_write_ai) {
        record_self_int_store(si);
        for (llvm::LoadInst* dl_inst : dyn_loads) {
          if (cfg_reach.can_reach_inst(si, dl_inst)) {
            propagate_reload(dl_inst);
          }
        }
        for (const ConstLoad& cl : const_loads) {
          if (cfg_reach.can_reach_inst(si, cl.li)) {
            propagate_reload(cl.li);
          }
        }
      }
      return;
    }
    s_lo = off.getSExtValue();
    record_self_int_store(si);
    for (llvm::LoadInst* dl_inst : dyn_loads) {
      if (cfg_reach.can_reach_inst(si, dl_inst)) {
        propagate_reload(dl_inst);
      }
    }
    for (const ConstLoad& cl : const_loads) {
      if (cl.lo < s_hi && cl.hi > s_lo && cfg_reach.can_reach_inst(si, cl.li)) {
        propagate_reload(cl.li);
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
          if (li->getPointerOperand() != cur) {
            escapes.insert(li);
          } else if (!const_loads_seen.contains(li) && dyn_loads_seen.insert(li).second) {
            dyn_loads.push_back(li);
            for (llvm::StoreInst* self_si : self_int_stores) {
              if (cfg_reach.can_reach_inst(self_si, li)) {
                propagate_reload(li);
                break;
              }
            }
          }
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
        } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(usr)) {
          if (!is_pure_non_escaping_alloca_null_check(ic, ai, dl)) {
            escapes.insert(ic);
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
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(usr)) {
          if (bo->isIntDivRem()) escapes.insert(bo);
          push_int(bo);
        } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(usr)) {
          auto opc = ci->getOpcode();
          if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc ||
              opc == llvm::Instruction::BitCast) {
            push_int(ci);
          } else if (opc == llvm::Instruction::IntToPtr) {
            escapes.insert(ci);
            if (ptr_seen.insert(ci).second) ptr_work.push_back(ci);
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
        } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(usr)) {
          if (!is_pure_non_escaping_alloca_null_check(ic, ai, dl)) {
            escapes.insert(ic);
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

/// Returns true if an escape instruction can directly expose address bits of `ai` into control
/// flow or opaque values (e.g. `icmp`, `br`, `switch`, `udiv`/`sdiv`, calls), enabling an unrelated
/// `inttoptr` expression to alias `ai` without data-flow provenance from `ai`.
inline bool is_address_bits_exposed_escape(const llvm::Instruction* inst) {
  if (!inst) return true;
  if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(inst)) {
    return si->isVolatile() || si->isAtomic();
  }
  return !llvm::isa<llvm::IntToPtrInst>(inst);
}

/// Collects instructions where address bits of `ai` may become exposed to control flow or
/// comparisons—including direct bit-exposing escapes and any reachable calls or reloaded-value
/// comparisons/branches/divisions/calls downstream of an escaping `StoreInst`.
inline std::unordered_set<llvm::Instruction*> collect_address_bits_exposed_points(
    llvm::AllocaInst* ai, const std::unordered_set<llvm::Instruction*>& escapes, ir::CfgReachabilityCache& cfg_reach) {
  std::unordered_set<llvm::Instruction*> exposed;
  std::vector<llvm::StoreInst*> store_escapes;
  for (llvm::Instruction* e : escapes) {
    if (is_address_bits_exposed_escape(e)) {
      exposed.insert(e);
    } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(e)) {
      store_escapes.push_back(si);
    }
  }
  if (store_escapes.empty() || !ai || !ai->getFunction()) return exposed;

  auto reachable_from_store = [&](const llvm::Instruction* inst) -> bool {
    for (llvm::StoreInst* si : store_escapes) {
      if (cfg_reach.can_reach_inst(si, inst)) return true;
    }
    return false;
  };

  auto scan_reloaded_value = [&](llvm::Instruction* root) {
    if (root->use_empty()) return;
    constexpr size_t kMaxFwdWork = 256;
    std::vector<llvm::Value*> work{root};
    llvm::DenseSet<llvm::Value*> seen;
    seen.insert(root);
    while (!work.empty()) {
      llvm::Value* cur = work.back();
      work.pop_back();
      for (llvm::Use& u : cur->uses()) {
        llvm::User* usr = u.getUser();
        auto* ui = llvm::dyn_cast<llvm::Instruction>(usr);
        if (!ui) {
          exposed.insert(root);
          return;
        }
        if (llvm::isa<llvm::ICmpInst>(ui) || llvm::isa<llvm::FCmpInst>(ui) || llvm::isa<llvm::BranchInst>(ui) ||
            llvm::isa<llvm::SwitchInst>(ui) || llvm::isa<llvm::IndirectBrInst>(ui) || llvm::isa<llvm::CallBase>(ui)) {
          exposed.insert(ui);
          continue;
        }
        if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(ui); sel && u.getOperandNo() == 0) {
          exposed.insert(sel);
          continue;
        }
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(ui); bo && bo->isIntDivRem()) {
          exposed.insert(bo);
        }
        if (llvm::isa<llvm::LoadInst>(ui) || llvm::isa<llvm::StoreInst>(ui) || llvm::isa<llvm::ReturnInst>(ui) ||
            llvm::isa<llvm::AtomicRMWInst>(ui) || llvm::isa<llvm::AtomicCmpXchgInst>(ui)) {
          continue;
        }
        if (seen.insert(ui).second) {
          if (seen.size() > kMaxFwdWork) {
            exposed.insert(root);
            return;
          }
          work.push_back(ui);
        }
      }
    }
  };

  for (llvm::BasicBlock& bb : *ai->getFunction()) {
    for (llvm::Instruction& inst : bb) {
      if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
        if (llvm::isa<llvm::MemSetInst>(cb) || cb->doesNotAccessMemory() || cb->onlyAccessesInaccessibleMemory()) {
          continue;
        }
        if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
          const auto id = ii->getIntrinsicID();
          if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) continue;
        }
        if (llvm::Function* cf = cb->getCalledFunction()) {
          const llvm::StringRef nm = cf->getName();
          if (nm == intrinsics::kClobberRange || nm == intrinsics::kEntryReg) continue;
        }
        if (reachable_from_store(cb)) exposed.insert(cb);
      } else if (llvm::isa<llvm::LoadInst>(&inst) || llvm::isa<llvm::AtomicRMWInst>(&inst) ||
                 llvm::isa<llvm::AtomicCmpXchgInst>(&inst)) {
        if (!inst.use_empty() && reachable_from_store(&inst)) {
          scan_reloaded_value(&inst);
        }
      }
    }
  }
  return exposed;
}

/// Returns true if memory access through `ptr` may alias an already-escaped local stack alloca `ai`.
/// Rejects disjoint segment spaces, other entry allocas/globals/arguments, bounded pure `IntToPtr`
/// derivations, and (when `!address_bits_exposed && !mem_escaped`) loads whose pointer provenance
/// cannot alias `ai`. Fails closed whenever `address_bits_exposed` is set or `mem_escaped` blocks
/// trusting memory loads.
inline bool ptr_may_alias_escaped_alloca(const llvm::Value* ptr, const llvm::AllocaInst* ai, const llvm::DataLayout& dl,
                                         bool address_bits_exposed = false, bool mem_escaped = true) {
  (void)dl;
  if (!ptr || !ptr->getType()->isPointerTy()) return true;
  const unsigned as = ptr->getType()->getPointerAddressSpace();
  if (as == 256 || as == 257) return false;

  const bool ai_may_be_null =
      (!ai || !ai->getFunction() || llvm::NullPointerIsDefined(ai->getFunction(), ai->getAddressSpace()));

  const llvm::Value* base = ptr->stripPointerCastsAndAliases();
  while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
    base = gep->getPointerOperand()->stripPointerCastsAndAliases();
  }
  if (base == ai) return true;
  if (llvm::isa<llvm::AllocaInst>(base) || llvm::isa<llvm::GlobalValue>(base) || llvm::isa<llvm::Argument>(base) ||
      llvm::isa<llvm::UndefValue>(base)) {
    return false;
  }
  if (llvm::isa<llvm::ConstantPointerNull>(base)) {
    return ai_may_be_null;
  }

  if (address_bits_exposed || ai_may_be_null) return true;

  auto is_inttoptr_op = [](const llvm::Value* v) -> const llvm::Operator* {
    if (auto* op = llvm::dyn_cast<llvm::Operator>(v); op && op->getOpcode() == llvm::Instruction::IntToPtr) {
      return op;
    }
    return nullptr;
  };
  const llvm::Operator* itp = is_inttoptr_op(base);
  const bool allow_load_or_mux = !mem_escaped && (llvm::isa<llvm::LoadInst>(base) ||
                                                  llvm::isa<llvm::SelectInst>(base) || llvm::isa<llvm::PHINode>(base));
  if (!itp && !allow_load_or_mux) return true;

  auto is_pure_bit_intrinsic = [](llvm::Intrinsic::ID id) -> bool {
    switch (id) {
      case llvm::Intrinsic::bswap:
      case llvm::Intrinsic::bitreverse:
      case llvm::Intrinsic::ctpop:
      case llvm::Intrinsic::ctlz:
      case llvm::Intrinsic::cttz:
      case llvm::Intrinsic::fshl:
      case llvm::Intrinsic::fshr:
      case llvm::Intrinsic::umin:
      case llvm::Intrinsic::umax:
      case llvm::Intrinsic::smin:
      case llvm::Intrinsic::smax:
      case llvm::Intrinsic::abs:
      case llvm::Intrinsic::uadd_sat:
      case llvm::Intrinsic::usub_sat:
      case llvm::Intrinsic::sadd_sat:
      case llvm::Intrinsic::ssub_sat:
      case llvm::Intrinsic::uadd_with_overflow:
      case llvm::Intrinsic::usub_with_overflow:
      case llvm::Intrinsic::sadd_with_overflow:
      case llvm::Intrinsic::ssub_with_overflow:
      case llvm::Intrinsic::umul_with_overflow:
      case llvm::Intrinsic::smul_with_overflow:
        return true;
      default:
        return false;
    }
  };

  constexpr size_t kMaxWork = 64;
  const llvm::Value* start_val = itp ? itp->getOperand(0) : base;
  std::vector<const llvm::Value*> work{start_val};
  llvm::DenseSet<const llvm::Value*> seen;
  seen.insert(start_val);

  while (!work.empty()) {
    if (seen.size() > kMaxWork) return true;
    const llvm::Value* cur = work.back();
    work.pop_back();

    if (cur == ai) return true;
    if (llvm::isa<llvm::ConstantInt>(cur) || llvm::isa<llvm::ConstantAggregateZero>(cur) ||
        llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::Argument>(cur) || llvm::isa<llvm::AllocaInst>(cur) ||
        llvm::isa<llvm::GlobalValue>(cur) || llvm::isa<llvm::ConstantPointerNull>(cur)) {
      continue;
    }
    auto push_val = [&](const llvm::Value* v) -> bool {
      if (seen.insert(v).second) {
        if (seen.size() > kMaxWork) return false;
        work.push_back(v);
      }
      return true;
    };
    if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(cur)) {
      if (mem_escaped || ld->isVolatile()) return true;
      const unsigned ld_as = ld->getPointerAddressSpace();
      if (ld_as == 256 || ld_as == 257) continue;
      if (!push_val(ld->getPointerOperand())) return true;
      continue;
    }
    if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
      if (!push_val(pti->getPointerOperand())) return true;
      continue;
    }
    if (auto* cb = llvm::dyn_cast<llvm::CallBase>(cur)) {
      if (const llvm::Function* cf = cb->getCalledFunction()) {
        if (cf->getName() == intrinsics::kEntryReg) continue;
        if (is_pure_bit_intrinsic(cf->getIntrinsicID())) {
          for (const llvm::Value* arg : cb->args()) {
            if (!push_val(arg)) return true;
          }
          continue;
        }
      }
      return true;
    }
    if (llvm::isa<llvm::BinaryOperator>(cur) || llvm::isa<llvm::UnaryOperator>(cur) || llvm::isa<llvm::CastInst>(cur) ||
        llvm::isa<llvm::SelectInst>(cur) || llvm::isa<llvm::PHINode>(cur) || llvm::isa<llvm::ICmpInst>(cur) ||
        llvm::isa<llvm::ExtractElementInst>(cur) || llvm::isa<llvm::InsertElementInst>(cur) ||
        llvm::isa<llvm::ShuffleVectorInst>(cur) || llvm::isa<llvm::GEPOperator>(cur) ||
        llvm::isa<llvm::BitCastOperator>(cur) || llvm::isa<llvm::AddrSpaceCastOperator>(cur)) {
      const auto* op_node = llvm::cast<llvm::User>(cur);
      for (const llvm::Value* opv : op_node->operands()) {
        if (!push_val(opv)) return true;
      }
      continue;
    }
    if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur); ce && ce->getNumOperands() > 0) {
      for (const llvm::Value* opv : ce->operands()) {
        if (!push_val(opv)) return true;
      }
      continue;
    }
    return true;
  }
  return false;
}

inline unsigned alloca_access_bytes(llvm::Type* t, const llvm::DataLayout& dl, unsigned max_bytes) {
  llvm::TypeSize tsz = dl.getTypeStoreSize(t);
  if (tsz.isScalable()) return 0;
  uint64_t b = tsz.getFixedValue();
  if (b == 0 || b > max_bytes) return 0;
  return static_cast<unsigned>(b);
}

struct TrackedAllocasContext {
  std::vector<llvm::AllocaInst*> ordered;
  std::unordered_set<llvm::AllocaInst*> tracked;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::Instruction*>> escapes;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::BasicBlock*>> escaped_on_entry;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::Instruction*>> mem_escapes;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::BasicBlock*>> mem_escaped_on_entry;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::Instruction*>> bits_exposed_escapes;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::BasicBlock*>> bits_exposed_on_entry;

  void collect(llvm::Function& fn, const llvm::DataLayout& dl) {
    AllocaAnalysisOptions alloca_opts;
    alloca_opts.require_constant_offsets = false;
    alloca_opts.allow_clobber_range = false;
    alloca_opts.allow_phi_select = false;
    alloca_opts.allow_mem_transfer = false;
    alloca_opts.check_access_in_bounds = false;

    auto compute_reachable_on_entry = [](const std::unordered_set<llvm::Instruction*>& escs) {
      std::unordered_set<llvm::BasicBlock*> on_entry;
      std::deque<llvm::BasicBlock*> q;
      for (llvm::Instruction* e : escs) {
        for (llvm::BasicBlock* succ : llvm::successors(e->getParent())) {
          if (on_entry.insert(succ).second) q.push_back(succ);
        }
      }
      while (!q.empty()) {
        llvm::BasicBlock* cur_bb = q.front();
        q.pop_front();
        for (llvm::BasicBlock* succ : llvm::successors(cur_bb)) {
          if (on_entry.insert(succ).second) q.push_back(succ);
        }
      }
      return on_entry;
    };

    ir::CfgReachabilityCache escape_cfg_reach;
    for (llvm::Instruction& inst : fn.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst); ai && ai->isStaticAlloca()) {
        AllocaSummary summary = analyze_static_alloca(ai, dl, alloca_opts);
        if (!summary.escaped) {
          tracked.insert(ai);
          ordered.push_back(ai);
          continue;
        }
        auto escs = collect_alloca_escape_points(ai, dl, &escape_cfg_reach);
        if (escs.contains(ai)) continue;  // ConstantExpr / unknown escape from entry
        tracked.insert(ai);
        ordered.push_back(ai);
        if (!escs.empty()) {
          std::unordered_set<llvm::Instruction*> mem_escs;
          for (llvm::Instruction* e : escs) {
            if (!llvm::isa<llvm::IntToPtrInst>(e)) {
              mem_escs.insert(e);
            }
          }
          std::unordered_set<llvm::Instruction*> exposed_escs =
              collect_address_bits_exposed_points(ai, escs, escape_cfg_reach);
          escaped_on_entry[ai] = compute_reachable_on_entry(escs);
          escapes[ai] = std::move(escs);
          if (!mem_escs.empty()) {
            mem_escaped_on_entry[ai] = compute_reachable_on_entry(mem_escs);
            mem_escapes[ai] = std::move(mem_escs);
          }
          if (!exposed_escs.empty()) {
            bits_exposed_on_entry[ai] = compute_reachable_on_entry(exposed_escs);
            bits_exposed_escapes[ai] = std::move(exposed_escs);
          }
        }
      }
    }
  }

  bool resolve_ptr(llvm::Value* ptr, const llvm::DataLayout& dl, llvm::AllocaInst*& out_ai, int64_t& out_off) const {
    llvm::APInt off = ir::gep_offset_apint(dl, ptr);
    llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
    if (off.getBitWidth() == 0 || (off.getBitWidth() > 64 && !off.isSignedIntN(64))) return false;
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
    if (!ai || !tracked.contains(ai)) return false;
    out_ai = ai;
    out_off = off.getSExtValue();
    return true;
  }

  llvm::AllocaInst* find_underlying(llvm::Value* ptr) const {
    llvm::Value* base = ptr->stripPointerCastsAndAliases();
    while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
      base = gep->getPointerOperand()->stripPointerCastsAndAliases();
    }
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
    return (ai && tracked.contains(ai)) ? ai : nullptr;
  }
};

/// Resolves bounded `select` trees (with scalar `i1` conditions) and bounded dynamic-index GEPs
/// over pointer casts and constant-offset GEPs into a finite list of tracked
/// `(AllocaInst*, byte_offset)` targets.
/// Does not peel `freeze` because freezing a poisoned select or GEP can yield an arbitrary address.
inline bool collect_bounded_ptr_targets(llvm::Value* ptr, const llvm::DataLayout& dl, const TrackedAllocasContext& tctx,
                                        llvm::SmallVectorImpl<std::pair<llvm::AllocaInst*, int64_t>>& out,
                                        int64_t extra_off = 0, unsigned depth = 0,
                                        const llvm::DominatorTree* dt = nullptr) {
  constexpr unsigned kMaxDepth = 6;
  constexpr size_t kMaxTargets = 16;
  constexpr unsigned kMaxSteps = 128;

  unsigned steps = 0;
  bool saw_bounded_dynamic = false;
  auto visit = [&](auto& self, llvm::Value* cur, int64_t acc_off, unsigned cur_depth) -> bool {
    if (!cur || !cur->getType()->isPointerTy() || cur_depth > kMaxDepth || ++steps > kMaxSteps) return false;

    llvm::APInt step_ap = ir::gep_offset_apint(dl, cur);
    llvm::Value* base = cur->stripAndAccumulateConstantOffsets(dl, step_ap, /*AllowNonInbounds=*/true);
    if (step_ap.getBitWidth() == 0 || (step_ap.getBitWidth() > 64 && !step_ap.isSignedIntN(64))) return false;
    int64_t next_off = 0;
    if (!checked_add_i64(acc_off, step_ap.getSExtValue(), next_off)) return false;

    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(base)) {
      if (!sel->getCondition()->getType()->isIntegerTy(1)) return false;
      saw_bounded_dynamic = true;
      return self(self, sel->getTrueValue(), next_off, cur_depth + 1) &&
             self(self, sel->getFalseValue(), next_off, cur_depth + 1);
    }

    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
      if (!gep->getType()->isPointerTy() || !gep->getPointerOperand()->getType()->isPointerTy()) return false;
      const unsigned ptr_idx_bits = dl.getIndexSizeInBits(gep->getPointerAddressSpace());
      if (ptr_idx_bits == 0 || ptr_idx_bits > 64) return false;

      llvm::SmallVector<int64_t, 16> cand_offs{next_off};
      bool gep_has_dynamic = false;
      for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
        llvm::Value* idx = gti.getOperand();
        if (gti.isStruct()) {
          auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx);
          llvm::StructType* st = gti.getStructTypeOrNull();
          if (!ci || !st || ci->getValue().getActiveBits() > 64 || ci->getZExtValue() >= st->getNumElements()) {
            return false;
          }
          const uint64_t elem_off = dl.getStructLayout(st)->getElementOffset(static_cast<unsigned>(ci->getZExtValue()));
          if (elem_off > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
          for (int64_t& off_v : cand_offs) {
            if (!checked_add_i64(off_v, static_cast<int64_t>(elem_off), off_v)) return false;
          }
          continue;
        }

        llvm::Type* ety = gti.getIndexedType();
        if (!ety || !ety->isSized()) return false;
        const llvm::TypeSize tsz = dl.getTypeAllocSize(ety);
        if (tsz.isScalable()) return false;
        const uint64_t elem_sz = tsz.getFixedValue();
        if (elem_sz > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        if (!idx || !idx->getType()->isIntegerTy()) return false;

        auto scale_idx = [&](const llvm::APInt& raw_idx, int64_t& scaled_out) -> bool {
          llvm::APInt idx_ext = raw_idx.sextOrTrunc(ptr_idx_bits);
          if (!idx_ext.isSignedIntN(64)) return false;
          return !__builtin_mul_overflow(idx_ext.getSExtValue(), static_cast<int64_t>(elem_sz), &scaled_out);
        };

        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
          int64_t scaled = 0;
          if (!scale_idx(ci->getValue(), scaled)) return false;
          for (int64_t& off_v : cand_offs) {
            if (!checked_add_i64(off_v, scaled, off_v)) return false;
          }
          continue;
        }

        if (elem_sz == 0) return false;

        FiniteDomainOptions fd_opts;
        fd_opts.strict_01 = true;
        fd_opts.max_leaves = 4;
        fd_opts.max_targets = static_cast<uint32_t>(kMaxTargets);
        fd_opts.max_depth = 8;
        fd_opts.reject_undef_poison_freeze = true;
        fd_opts.allow_structural_fallback = true;
        fd_opts.dt = dt;

        llvm::SmallVector<llvm::APInt, 16> idx_vals;
        FiniteTargets ft = collect_finite_targets(idx, fd_opts);
        if (ft.is_proven()) {
          if (ft.values.size() > kMaxTargets) return false;
          for (const llvm::APInt& ap : ft.values) {
            idx_vals.push_back(ap);
          }
        } else {
          const unsigned idx_bw = idx->getType()->getIntegerBitWidth();
          if (idx_bw == 0 || idx_bw > 64 || has_undef_poison_or_freeze(idx)) return false;
          llvm::KnownBits kb = llvm::computeKnownBits(idx, dl);
          if (kb.hasConflict()) return false;
          llvm::APInt unknown = ~(kb.Zero | kb.One);
          const unsigned unk_cnt = unknown.popcount();
          if (unk_cnt > 4) return false;
          unsigned unk_pos[4] = {};
          unsigned pos_i = 0;
          for (unsigned b = 0; b < idx_bw && pos_i < unk_cnt; ++b) {
            if (unknown[b]) unk_pos[pos_i++] = b;
          }
          const unsigned combos = 1u << unk_cnt;
          if (combos > kMaxTargets) return false;
          for (unsigned mask = 0; mask < combos; ++mask) {
            llvm::APInt v = kb.One;
            for (unsigned bi = 0; bi < unk_cnt; ++bi) {
              if (mask & (1u << bi)) v.setBit(unk_pos[bi]);
            }
            idx_vals.push_back(std::move(v));
          }
        }

        if (idx_vals.empty()) return false;
        llvm::SmallVector<int64_t, 16> next_offs;
        for (int64_t base_c : cand_offs) {
          for (const llvm::APInt& ap : idx_vals) {
            int64_t scaled = 0;
            if (!scale_idx(ap, scaled)) return false;
            int64_t combined = 0;
            if (!checked_add_i64(base_c, scaled, combined)) return false;
            if (std::find(next_offs.begin(), next_offs.end(), combined) == next_offs.end()) {
              if (next_offs.size() >= kMaxTargets) return false;
              next_offs.push_back(combined);
            }
          }
        }
        cand_offs = std::move(next_offs);
        gep_has_dynamic = true;
      }

      if (!gep_has_dynamic || cand_offs.empty()) return false;
      saw_bounded_dynamic = true;
      for (int64_t coff : cand_offs) {
        if (!self(self, gep->getPointerOperand(), coff, cur_depth + 1)) return false;
      }
      return true;
    }

    llvm::AllocaInst* ai = nullptr;
    int64_t base_off = 0;
    if (!tctx.resolve_ptr(base, dl, ai, base_off)) return false;
    int64_t final_off = 0;
    if (!checked_add_i64(base_off, next_off, final_off)) return false;
    if (!alloca_range_in_index_bounds(ai, final_off, 0, dl)) return false;

    const std::pair<llvm::AllocaInst*, int64_t> entry{ai, final_off};
    if (std::find(out.begin(), out.end(), entry) == out.end()) {
      if (out.size() >= kMaxTargets) return false;
      out.push_back(entry);
    }
    return true;
  };

  out.clear();
  if (!visit(visit, ptr, extra_off, depth) || !saw_bounded_dynamic || out.empty()) {
    out.clear();
    return false;
  }
  return true;
}

struct BinarySelectPtr {
  llvm::Value* cond = nullptr;
  llvm::AllocaInst* ai_t = nullptr;
  int64_t off_t = 0;
  llvm::AllocaInst* ai_f = nullptr;
  int64_t off_f = 0;
  unsigned num_selects = 0;
  bool chain_single_use = false;
};

/// Resolves a pointer expression built from a single scalar `i1` condition `cond` across
/// `select i1 cond, ptr_t, ptr_f` and/or nested GEPs with constant/`select i1 cond, C_t, C_f`
/// indices into exact tracked `(ai_t, off_t)` and `(ai_f, off_f)` targets using modular
/// pointer-index-width arithmetic. Rejects `UndefValue` (including `PoisonValue`) conditions.
/// When `ctx_bb` is non-null, `chain_single_use` is true iff every `SelectInst` encountered
/// and every intermediate pointer instruction at or downstream of a `SelectInst` lives in
/// `ctx_bb` and has `hasOneUse()`.
inline std::optional<BinarySelectPtr> try_resolve_binary_select_ptr(llvm::Value* ptr, const llvm::DataLayout& dl,
                                                                    const TrackedAllocasContext& tctx,
                                                                    const llvm::BasicBlock* ctx_bb = nullptr) {
  if (!ptr || !ptr->getType()->isPointerTy()) return std::nullopt;
  const unsigned ptr_idx_bits = dl.getIndexTypeSizeInBits(ptr->getType());
  if (ptr_idx_bits == 0 || ptr_idx_bits > 64) return std::nullopt;

  llvm::Value* cond = nullptr;
  unsigned num_selects = 0;
  bool selects_single_use = (ctx_bb != nullptr);
  bool chain_walk_ok = (ctx_bb != nullptr);
  llvm::SmallVector<llvm::Value*, 16> chain_nodes;
  size_t last_select_node_idx = 0;

  auto check_single_use_in_bb = [&](llvm::Value* v) -> bool {
    auto* inst = llvm::dyn_cast_or_null<llvm::Instruction>(v);
    return inst && inst->getParent() == ctx_bb && inst->hasOneUse();
  };
  auto compute_chain_single_use = [&]() -> bool {
    if (!selects_single_use || !chain_walk_ok || num_selects == 0) return false;
    for (size_t i = 0; i <= last_select_node_idx && i < chain_nodes.size(); ++i) {
      if (!check_single_use_in_bb(chain_nodes[i])) return false;
    }
    return true;
  };

  llvm::APInt delta_t(ptr_idx_bits, 0);
  llvm::APInt delta_f(ptr_idx_bits, 0);
  llvm::Value* cur = ptr;

  for (unsigned step = 0; step < 8; ++step) {
    if (!cur || !cur->getType()->isPointerTy() || dl.getIndexTypeSizeInBits(cur->getType()) != ptr_idx_bits) {
      return std::nullopt;
    }
    llvm::APInt const_step = ir::gep_offset_apint(dl, cur);
    llvm::Value* base = cur->stripAndAccumulateConstantOffsets(dl, const_step, /*AllowNonInbounds=*/true);
    if (!base || !base->getType()->isPointerTy() || dl.getIndexTypeSizeInBits(base->getType()) != ptr_idx_bits) {
      return std::nullopt;
    }
    if (chain_walk_ok) {
      llvm::Value* w = cur;
      unsigned hops = 0;
      while (w != base && hops < 32) {
        chain_nodes.push_back(w);
        if (auto* gep_w = llvm::dyn_cast<llvm::GetElementPtrInst>(w)) {
          w = gep_w->getPointerOperand();
        } else if (auto* bc_w = llvm::dyn_cast<llvm::BitCastInst>(w)) {
          w = bc_w->getOperand(0);
        } else if (auto* asc_w = llvm::dyn_cast<llvm::AddrSpaceCastInst>(w)) {
          w = asc_w->getOperand(0);
        } else {
          chain_walk_ok = false;
          break;
        }
        ++hops;
      }
      if (w != base) chain_walk_ok = false;
    }
    const llvm::APInt cstep_w = const_step.sextOrTrunc(ptr_idx_bits);
    delta_t += cstep_w;
    delta_f += cstep_w;

    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(base)) {
      llvm::Value* c = sel->getCondition();
      if (!c->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(c)) return std::nullopt;
      if (cond && cond != c) return std::nullopt;
      cond = c;
      ++num_selects;
      if (selects_single_use && !check_single_use_in_bb(sel)) selects_single_use = false;
      chain_nodes.push_back(sel);
      last_select_node_idx = chain_nodes.size() - 1;

      llvm::AllocaInst* ai_t = nullptr;
      llvm::AllocaInst* ai_f = nullptr;
      int64_t bt = 0;
      int64_t bf = 0;
      if (!tctx.resolve_ptr(sel->getTrueValue(), dl, ai_t, bt) ||
          !tctx.resolve_ptr(sel->getFalseValue(), dl, ai_f, bf)) {
        return std::nullopt;
      }
      if (dl.getIndexTypeSizeInBits(ai_t->getType()) != ptr_idx_bits ||
          dl.getIndexTypeSizeInBits(ai_f->getType()) != ptr_idx_bits) {
        return std::nullopt;
      }
      const llvm::APInt ft_ap = llvm::APInt(ptr_idx_bits, static_cast<uint64_t>(bt), /*isSigned=*/true) + delta_t;
      const llvm::APInt ff_ap = llvm::APInt(ptr_idx_bits, static_cast<uint64_t>(bf), /*isSigned=*/true) + delta_f;
      const int64_t off_t = ft_ap.getSExtValue();
      const int64_t off_f = ff_ap.getSExtValue();
      if (!alloca_range_in_index_bounds(ai_t, off_t, 0, dl) || !alloca_range_in_index_bounds(ai_f, off_f, 0, dl)) {
        return std::nullopt;
      }
      return BinarySelectPtr{cond, ai_t, off_t, ai_f, off_f, num_selects, compute_chain_single_use()};
    }

    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
      if (!gep->getPointerOperand()->getType()->isPointerTy() ||
          dl.getIndexTypeSizeInBits(gep->getPointerOperand()->getType()) != ptr_idx_bits) {
        return std::nullopt;
      }
      bool gep_saw_select = false;
      for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
        llvm::Value* idx = gti.getOperand();
        if (gti.isStruct()) {
          auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx);
          llvm::StructType* st = gti.getStructTypeOrNull();
          if (!ci || !st || ci->getValue().getActiveBits() > 64 || ci->getZExtValue() >= st->getNumElements()) {
            return std::nullopt;
          }
          const uint64_t elem_off = dl.getStructLayout(st)->getElementOffset(static_cast<unsigned>(ci->getZExtValue()));
          const llvm::APInt eo(ptr_idx_bits, elem_off);
          delta_t += eo;
          delta_f += eo;
          continue;
        }
        llvm::Type* ety = gti.getIndexedType();
        if (!ety || !ety->isSized()) return std::nullopt;
        const llvm::TypeSize tsz = dl.getTypeAllocSize(ety);
        if (tsz.isScalable()) return std::nullopt;
        const llvm::APInt elem_sz(ptr_idx_bits, tsz.getFixedValue());
        if (!idx || !idx->getType()->isIntegerTy()) return std::nullopt;

        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
          const llvm::APInt scaled = ci->getValue().sextOrTrunc(ptr_idx_bits) * elem_sz;
          delta_t += scaled;
          delta_f += scaled;
          continue;
        }
        if (auto* isel = llvm::dyn_cast<llvm::SelectInst>(idx)) {
          llvm::Value* c = isel->getCondition();
          if (!c->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(c)) return std::nullopt;
          if (cond && cond != c) return std::nullopt;
          auto* ct = llvm::dyn_cast<llvm::ConstantInt>(isel->getTrueValue());
          auto* cf = llvm::dyn_cast<llvm::ConstantInt>(isel->getFalseValue());
          if (!ct || !cf) return std::nullopt;
          cond = c;
          ++num_selects;
          if (selects_single_use && !check_single_use_in_bb(isel)) selects_single_use = false;
          gep_saw_select = true;
          delta_t += ct->getValue().sextOrTrunc(ptr_idx_bits) * elem_sz;
          delta_f += cf->getValue().sextOrTrunc(ptr_idx_bits) * elem_sz;
          continue;
        }
        return std::nullopt;
      }
      if (!gep_saw_select) return std::nullopt;
      chain_nodes.push_back(gep);
      last_select_node_idx = chain_nodes.size() - 1;
      cur = gep->getPointerOperand();
      continue;
    }

    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base)) {
      if (!cond || !tctx.tracked.contains(ai) || dl.getIndexTypeSizeInBits(ai->getType()) != ptr_idx_bits) {
        return std::nullopt;
      }
      const int64_t off_t = delta_t.getSExtValue();
      const int64_t off_f = delta_f.getSExtValue();
      if (!alloca_range_in_index_bounds(ai, off_t, 0, dl) || !alloca_range_in_index_bounds(ai, off_f, 0, dl)) {
        return std::nullopt;
      }
      return BinarySelectPtr{cond, ai, off_t, ai, off_f, num_selects, compute_chain_single_use()};
    }

    return std::nullopt;
  }
  return std::nullopt;
}

struct ProvenAllocaTargetRange {
  llvm::AllocaInst* ai = nullptr;
  int64_t lo = 0;
  int64_t hi_excl = 0;
};

/// Proves whether an `addrspace(1)` pointer `ptr` strictly derives from a single tracked static
/// entry `AllocaInst` (every control-flow arm derived from `ai` without base cancellation or mixed
/// external arms) AND whether an `access_sz`-byte access through `ptr` stays strictly within
/// `[0, alloc_bytes]` without wrapping or lifetime reuse. Fails closed (`std::nullopt`) otherwise.
inline std::optional<ProvenAllocaTargetRange> resolve_proven_as1_alloca_byte_range(
    const llvm::Value* ptr, uint64_t access_sz, const TrackedAllocasContext& tctx, const llvm::DataLayout& dl,
    const llvm::Instruction* ctx_inst = nullptr, const llvm::DominatorTree* dt = nullptr,
    llvm::DenseMap<const llvm::AllocaInst*, bool>* lifetime_cache = nullptr) {
  if (!ptr || !ptr->getType()->isPointerTy() || ptr->getType()->getPointerAddressSpace() != kTargetAS) {
    return std::nullopt;
  }
  if (access_sz == 0 || access_sz > 4096) return std::nullopt;
  const unsigned W = dl.getPointerSizeInBits(kTargetAS);
  if ((W != 32 && W != 64) || dl.getIndexSizeInBits(kTargetAS) != W) return std::nullopt;

  auto has_lifetime = [&](const llvm::AllocaInst* ai) -> bool {
    if (!lifetime_cache) return alloca_has_lifetime_intrinsics(ai);
    auto [it, inserted] = lifetime_cache->try_emplace(ai, false);
    if (inserted) it->second = alloca_has_lifetime_intrinsics(ai);
    return it->second;
  };

  auto eval_nonbase_range = [&](const llvm::Value* v) -> std::optional<llvm::ConstantRange> {
    if (!v || !v->getType()->isIntegerTy(W)) return std::nullopt;
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      return llvm::ConstantRange(ci->getValue());
    }
    const llvm::BasicBlock* safe_ctx_bb = nullptr;
    if (ctx_inst && dt && llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, ctx_inst, dt)) {
      safe_ctx_bb = ctx_inst->getParent();
    }
    llvm::ConstantRange r = ir::compute_value_range_native(const_cast<llvm::Value*>(v), dl, 8, nullptr, safe_ctx_bb,
                                                           /*strict_noundef=*/true);
    if (r.isEmptySet() || r.isFullSet()) return std::nullopt;
    return r;
  };

  for (llvm::AllocaInst* ai : tctx.ordered) {
    if (!ai || !ai->isStaticAlloca() || !tctx.escapes.contains(ai)) continue;
    if (dl.getPointerSizeInBits(ai->getAddressSpace()) != W || dl.getIndexTypeSizeInBits(ai->getType()) != W) {
      continue;
    }
    std::optional<llvm::TypeSize> asz = ai->getAllocationSize(dl);
    if (!asz || asz->isScalable()) continue;
    const uint64_t alloc_bytes = asz->getFixedValue();
    if (alloc_bytes == 0 || access_sz > alloc_bytes || !alloca_range_in_index_bounds(ai, 0, alloc_bytes, dl)) {
      continue;
    }
    if (has_lifetime(ai)) continue;

    ir::AllocaProvenancePlan plan = ir::analyze_alloca_provenance(ptr, ai, /*base_int=*/nullptr, dl);
    if (!plan.derived) continue;

    llvm::DenseSet<const llvm::Value*> visiting;
    std::function<std::optional<llvm::ConstantRange>(const llvm::Value*, unsigned)> compute_off =
        [&](const llvm::Value* cur, unsigned depth) -> std::optional<llvm::ConstantRange> {
      if (!cur || depth > 24) return std::nullopt;
      if (cur == ai) return llvm::ConstantRange(llvm::APInt(W, 0));
      if (!visiting.insert(cur).second) return std::nullopt;
      struct Guard {
        llvm::DenseSet<const llvm::Value*>& set;
        const llvm::Value* key;
        ~Guard() { set.erase(key); }
      } g{visiting, cur};

      if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
        return compute_off(bc->getOperand(0), depth + 1);
      }
      if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
        if (!asc->getType()->isPointerTy() || !asc->getOperand(0)->getType()->isPointerTy() ||
            dl.getPointerSizeInBits(asc->getSrcAddressSpace()) != W ||
            dl.getPointerSizeInBits(asc->getDestAddressSpace()) != W) {
          return std::nullopt;
        }
        return compute_off(asc->getOperand(0), depth + 1);
      }
      if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
        if (!ir::is_full_width_ptrtoint(pti, dl) || !pti->getType()->isIntegerTy(W)) return std::nullopt;
        return compute_off(pti->getPointerOperand(), depth + 1);
      }
      if (const auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
        if (!itp->getType()->isPointerTy() || !itp->getOperand(0)->getType()->isIntegerTy(W) ||
            dl.getPointerSizeInBits(itp->getAddressSpace()) != W) {
          return std::nullopt;
        }
        return compute_off(itp->getOperand(0), depth + 1);
      }
      if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        if (!gep->getType()->isPointerTy() || !gep->getPointerOperand()->getType()->isPointerTy() ||
            dl.getIndexTypeSizeInBits(gep->getType()) != W ||
            dl.getIndexTypeSizeInBits(gep->getPointerOperand()->getType()) != W) {
          return std::nullopt;
        }
        auto base_r = compute_off(gep->getPointerOperand(), depth + 1);
        if (!base_r) return std::nullopt;
        llvm::ConstantRange acc = *base_r;
        if (!accumulate_gep_byte_range(gep, dl, W, /*ctx_bb=*/nullptr, acc, ctx_inst, dt)) return std::nullopt;
        return acc;
      }
      if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
        if (!bo->getType()->isIntegerTy(W)) return std::nullopt;
        auto pit = plan.rhs_is_base.find(bo);
        if (pit == plan.rhs_is_base.end()) return std::nullopt;
        const bool rhs_base = pit->second;
        const llvm::Value* base_op = rhs_base ? bo->getOperand(1) : bo->getOperand(0);
        const llvm::Value* other_op = rhs_base ? bo->getOperand(0) : bo->getOperand(1);
        const unsigned opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Or) {
          auto br = compute_off(base_op, depth + 1);
          auto orng = eval_nonbase_range(other_op);
          if (!br || !orng) return std::nullopt;
          llvm::ConstantRange res = br->add(*orng);
          if (res.isEmptySet() || res.isFullSet()) return std::nullopt;
          return res;
        }
        if (opc == llvm::Instruction::Sub && !rhs_base) {
          auto br = compute_off(base_op, depth + 1);
          auto orng = eval_nonbase_range(other_op);
          if (!br || !orng) return std::nullopt;
          llvm::ConstantRange res = br->sub(*orng);
          if (res.isEmptySet() || res.isFullSet()) return std::nullopt;
          return res;
        }
        if (opc == llvm::Instruction::And) {
          const auto* cm = llvm::dyn_cast<llvm::ConstantInt>(other_op);
          if (!cm || cm->getBitWidth() != W) return std::nullopt;
          const llvm::APInt inv = ~cm->getValue();
          if (inv.isZero() || inv.ugt(63) || !(inv + 1).isPowerOf2() ||
              ai->getAlign().value() < (inv.getZExtValue() + 1)) {
            return std::nullopt;
          }
          auto br = compute_off(base_op, depth + 1);
          if (!br || br->isEmptySet() || br->isFullSet() || br->isSignWrappedSet()) return std::nullopt;
          const llvm::APInt lo_ap = br->getSignedMin() & cm->getValue();
          const llvm::APInt hi_ap = br->getSignedMax() & cm->getValue();
          if (hi_ap.isMaxSignedValue()) return std::nullopt;
          llvm::ConstantRange res = llvm::ConstantRange::getNonEmpty(lo_ap, hi_ap + 1);
          if (res.isEmptySet() || res.isFullSet() || res.isSignWrappedSet()) return std::nullopt;
          return res;
        }
        return std::nullopt;
      }
      if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
        auto rt = compute_off(sel->getTrueValue(), depth + 1);
        auto rf = compute_off(sel->getFalseValue(), depth + 1);
        if (!rt || !rf) return std::nullopt;
        llvm::ConstantRange u = rt->unionWith(*rf);
        if (u.isEmptySet() || u.isFullSet()) return std::nullopt;
        return u;
      }
      if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
        const unsigned n = phi->getNumIncomingValues();
        if (n == 0 || n > 16) return std::nullopt;
        llvm::ConstantRange acc = llvm::ConstantRange::getEmpty(W);
        for (unsigned i = 0; i < n; ++i) {
          auto ir = compute_off(phi->getIncomingValue(i), depth + 1);
          if (!ir) return std::nullopt;
          acc = acc.unionWith(*ir);
          if (acc.isEmptySet() || acc.isFullSet()) return std::nullopt;
        }
        return acc;
      }
      return std::nullopt;
    };

    auto acc = compute_off(ptr, 0);
    if (!acc || acc->isEmptySet() || acc->isFullSet() || acc->isSignWrappedSet()) {
      return std::nullopt;
    }
    const int64_t smin = acc->getSignedMin().getSExtValue();
    const int64_t smax = acc->getSignedMax().getSExtValue();
    int64_t hi_excl = 0;
    if (smin < 0 || !checked_add_i64(smax, static_cast<int64_t>(access_sz), hi_excl)) {
      return std::nullopt;
    }
    if (static_cast<uint64_t>(hi_excl) > alloc_bytes ||
        !alloca_range_in_index_bounds(ai, smin, static_cast<uint64_t>(hi_excl - smin), dl)) {
      return std::nullopt;
    }
    return ProvenAllocaTargetRange{ai, smin, hi_excl};
  }
  return std::nullopt;
}

}  // namespace karyo::passes
