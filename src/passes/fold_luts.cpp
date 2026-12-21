#include "fold_luts_internal.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/lut_synth.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Transforms/Utils/Local.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace karyo::passes {

namespace fold_luts_detail {

/// Returns true iff `fr` is the unique canonical entry-block `freeze(%arg)` registered in `fc`.
/// Unwrapping ONLY this canonical entry freeze (never a non-entry freeze or a second distinct
/// `freeze(%arg)`) guarantees that any rewrite going through `resize_to_width`/`get_or_freeze_input`
/// re-emits `fr` rather than unfrozen `%arg` or a different `freeze`.
bool is_canonical_entry_arg_freeze(const llvm::FreezeInst* fr, const FreezeCache* fc) {
  if (!fr || !fc) return false;
  auto* arg = llvm::dyn_cast<llvm::Argument>(fr->getOperand(0));
  if (!arg) return false;
  auto it = fc->frozen.find(arg);
  return it != fc->frozen.end() && static_cast<llvm::Value*>(it->second) == fr;
}

uint32_t BitOriginTracker::alloc_slot() {
  if (!free_slots_.empty()) {
    const uint32_t idx = free_slots_.back();
    free_slots_.pop_back();
    return idx;
  }
  const uint32_t idx = static_cast<uint32_t>(pool_.size());
  pool_.emplace_back();
  return idx;
}

void BitOriginTracker::erase_memo(const llvm::Value* v) {
  auto it = memo_.find(v);
  if (it != memo_.end()) {
    free_slots_.push_back(it->second);
    memo_.erase(it);
  }
}

void BitOriginTracker::invalidate_known_bits_users(const llvm::Value* v) {
  if (!v || memo_.empty()) return;
  llvm::SmallVector<const llvm::Value*, 32> work;
  llvm::SmallPtrSet<const llvm::Value*, 32> seen;
  erase_memo(v);
  seen.insert(v);
  work.push_back(v);
  for (size_t i = 0; i < work.size(); ++i) {
    const llvm::Value* cur = work[i];
    for (const llvm::User* u : cur->users()) {
      if (memo_.contains(u) && seen.insert(u).second) {
        erase_memo(u);
        work.push_back(u);
      }
    }
  }
}

void BitOriginTracker::invalidate_users(const llvm::Value* root) {
  if (!root || (memo_.empty() && known_defined_.empty())) return;
  inv_best_hops_.clear();
  inv_work_.clear();
  inv_best_hops_[root] = 0;
  inv_work_.push_back({root, 0});
  for (size_t head = 0; head < inv_work_.size(); ++head) {
    const auto [cur, hops] = inv_work_[head];
    auto bit = inv_best_hops_.find(cur);
    if (bit != inv_best_hops_.end() && hops > bit->second) continue;

    const bool was_cached = memo_.contains(cur) || known_defined_.contains(cur);
    if (was_cached) {
      erase_memo(cur);
      known_defined_.erase(cur);
    }
    const uint8_t cur_hops = was_cached ? 0 : hops;
    if (cur_hops >= 25) continue;
    const uint8_t next_hops = static_cast<uint8_t>(cur_hops + 1);

    for (const llvm::User* u : cur->users()) {
      const auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
      if (!ui) continue;
      const bool ui_cached = memo_.contains(ui) || known_defined_.contains(ui);
      if (!ui_cached &&
          (!ui->getType()->isIntegerTy() || llvm::isa<llvm::LoadInst>(ui) || llvm::isa<llvm::StoreInst>(ui) ||
           (llvm::isa<llvm::CallBase>(ui) && !llvm::isa<llvm::IntrinsicInst>(ui)) ||
           llvm::isa<llvm::IntToPtrInst>(ui) || llvm::isa<llvm::GetElementPtrInst>(ui))) {
        continue;
      }
      auto [uit, ins] = inv_best_hops_.try_emplace(ui, next_hops);
      if (ins || next_hops < uit->second) {
        uit->second = next_hops;
        inv_work_.push_back({ui, next_hops});
      }
    }
  }
}

const BitVector64& BitOriginTracker::of(const llvm::Value* v, unsigned depth, bool* hit_limit) {
  return of_impl(v, depth, hit_limit, last_scratch_);
}

const BitVector64& BitOriginTracker::of_impl(const llvm::Value* v, unsigned depth, bool* hit_limit,
                                             BitVector64& scratch) {
  if (!v || !v->getType()->isIntegerTy()) {
    static const BitVector64 kEmpty{};
    return kEmpty;
  }
  const unsigned full = v->getType()->getIntegerBitWidth();
  if (full == 0 || full > 64) {
    fill_opaque(v, scratch);
    return scratch;
  }
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    scratch = {};
    const uint64_t val = ci->getZExtValue();
    for (unsigned i = 0; i < full; ++i) {
      scratch[i] = {nullptr, static_cast<unsigned>((val >> i) & 1u)};
    }
    return scratch;
  }
  if (auto it = memo_.find(v); it != memo_.end()) return pool_[it->second];
  if (depth > kMaxOriginDepth || !visiting_.insert(v).second) {
    if (hit_limit) *hit_limit = true;
    fill_opaque(v, scratch);
    return scratch;
  }
  bool child_limited = false;
  const uint32_t slot = alloc_slot();
  pool_[slot] = {};
  compute_into(v, depth, child_limited, pool_[slot]);
  visiting_.erase(v);
  if (child_limited) {
    if (hit_limit) *hit_limit = true;
    scratch = pool_[slot];
    free_slots_.push_back(slot);
    return scratch;
  }
  memo_.try_emplace(v, slot);
  return pool_[slot];
}

void BitOriginTracker::fill_opaque(const llvm::Value* v, BitVector64& out) const {
  out = {};
  if (!v || !v->getType()->isIntegerTy()) return;
  const unsigned w = std::min(64u, v->getType()->getIntegerBitWidth());
  for (unsigned i = 0; i < w; ++i) {
    out[i] = {v, i};
  }
  const lut::LutKnownBits* kb_ptr = nullptr;
  if (auto kbit = known_bits_.find(v); kbit != known_bits_.end()) {
    kb_ptr = &kbit->second;
  } else if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
    if (auto kbit = known_bits_.find(fr->getOperand(0));
        kbit != known_bits_.end() && llvm::isa<llvm::LoadInst>(fr->getOperand(0))) {
      kb_ptr = &kbit->second;
    }
  }
  if (kb_ptr) {
    const lut::LutKnownBits& kb = *kb_ptr;
    for (unsigned i = 0; i < w; ++i) {
      if ((kb.known_zero >> i) & 1u) {
        out[i] = {nullptr, 0u};
      } else if ((kb.known_one >> i) & 1u) {
        out[i] = {nullptr, 1u};
      }
    }
    return;
  }
  if (dl_ && llvm::isa<llvm::Instruction>(v) && !llvm::isa<llvm::FreezeInst>(v) && !llvm::isa<llvm::UndefValue>(v) &&
      !llvm::isa<llvm::PoisonValue>(v) && v->getType()->getIntegerBitWidth() <= 64) {
    const llvm::ConstantRange cr =
        ir::compute_value_range_native(const_cast<llvm::Value*>(v), *dl_, 8, nullptr, nullptr);
    if (!cr.isEmptySet() && !cr.isFullSet() && !cr.isWrappedSet()) {
      const uint64_t lo = cr.getUnsignedMin().getZExtValue();
      const uint64_t hi = cr.getUnsignedMax().getZExtValue();
      if (lo == hi) {
        for (unsigned i = 0; i < w; ++i) {
          out[i] = {nullptr, static_cast<unsigned>((lo >> i) & 1u)};
        }
      } else {
        const unsigned active = (hi == 0) ? 0u : static_cast<unsigned>(std::bit_width(hi));
        for (unsigned i = active; i < w; ++i) {
          out[i] = {nullptr, 0u};
        }
      }
    }
  }
}

void BitOriginTracker::compute_into(const llvm::Value* v, unsigned depth, bool& child_limited, BitVector64& out) {
  if (!v || !v->getType()->isIntegerTy()) return;
  const unsigned full = v->getType()->getIntegerBitWidth();
  if (full == 0 || full > 64) {
    fill_opaque(v, out);
    return;
  }

  if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
    fill_opaque(v, out);
    return;
  }

  const auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
  if (!inst) {
    fill_opaque(v, out);
    return;
  }

  if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
    if (is_known_defined(fr->getOperand(0), known_defined_) || is_canonical_entry_arg_freeze(fr, frozen_cache_)) {
      BitVector64 sub_scratch;
      out = of_impl(fr->getOperand(0), depth + 1, &child_limited, sub_scratch);
      return;
    }
    fill_opaque(v, out);
    return;
  }

  if (llvm::isa<llvm::TruncInst>(inst) || llvm::isa<llvm::ZExtInst>(inst)) {
    const llvm::Value* src_v = inst->getOperand(0);
    if (!src_v->getType()->isIntegerTy() || src_v->getType()->getIntegerBitWidth() > 64) {
      fill_opaque(v, out);
      return;
    }
    BitVector64 sub_scratch;
    const BitVector64& src = of_impl(src_v, depth + 1, &child_limited, sub_scratch);
    for (unsigned i = 0; i < full; ++i) {
      out[i] = src[i];
    }
    return;
  }

  if (llvm::isa<llvm::SExtInst>(inst)) {
    const llvm::Value* src_v = inst->getOperand(0);
    if (!src_v->getType()->isIntegerTy()) {
      fill_opaque(v, out);
      return;
    }
    const unsigned src_bw = src_v->getType()->getIntegerBitWidth();
    if (src_bw == 0 || src_bw > 64) {
      fill_opaque(v, out);
      return;
    }
    BitVector64 sub_scratch;
    const BitVector64& src = of_impl(src_v, depth + 1, &child_limited, sub_scratch);
    for (unsigned i = 0; i < full; ++i) {
      out[i] = (i < src_bw) ? src[i] : src[src_bw - 1u];
    }
    return;
  }

  if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
    const auto iid = ii->getIntrinsicID();
    if (iid == llvm::Intrinsic::fshl || iid == llvm::Intrinsic::fshr) {
      const auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(2));
      if (amt_ci && amt_ci->getValue().getActiveBits() <= 32) {
        const unsigned s = static_cast<unsigned>(amt_ci->getZExtValue()) % full;
        BitVector64 scratch_a;
        BitVector64 scratch_b;
        const BitVector64& a = of_impl(ii->getArgOperand(0), depth + 1, &child_limited, scratch_a);
        const BitVector64& b = of_impl(ii->getArgOperand(1), depth + 1, &child_limited, scratch_b);
        for (unsigned i = 0; i < full; ++i) {
          if (iid == llvm::Intrinsic::fshl) {
            out[i] = (i >= s) ? a[i - s] : b[full - s + i];
          } else {
            out[i] = (i + s < full) ? b[i + s] : a[i + s - full];
          }
        }
        return;
      }
    }
    fill_opaque(v, out);
    return;
  }

  const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
  if (!bo) {
    fill_opaque(v, out);
    return;
  }

  const unsigned opc = bo->getOpcode();
  if (opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) {
    const auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
    if (!amt_ci || amt_ci->getValue().uge(full)) {
      fill_opaque(v, out);
      return;
    }
    const unsigned amt = static_cast<unsigned>(amt_ci->getZExtValue());
    BitVector64 sub_scratch;
    const BitVector64& src = of_impl(bo->getOperand(0), depth + 1, &child_limited, sub_scratch);
    for (unsigned i = 0; i < full; ++i) {
      if (opc == llvm::Instruction::Shl) {
        out[i] = (i >= amt) ? src[i - amt] : BitOrigin{nullptr, 0};
      } else if (opc == llvm::Instruction::LShr) {
        out[i] = (i + amt < full) ? src[i + amt] : BitOrigin{nullptr, 0};
      } else {
        out[i] = (i + amt < full) ? src[i + amt] : src[full - 1u];
      }
    }
    return;
  }

  if (opc == llvm::Instruction::And || opc == llvm::Instruction::Or) {
    const bool is_and = (opc == llvm::Instruction::And);
    bool lim_a = false;
    bool lim_b = false;
    BitVector64 scratch_a;
    BitVector64 scratch_b;
    const BitVector64& a = of_impl(bo->getOperand(0), depth + 1, &lim_a, scratch_a);
    const BitVector64& b = of_impl(bo->getOperand(1), depth + 1, &lim_b, scratch_b);
    const BitOrigin absorb{nullptr, is_and ? 0u : 1u, false};
    const BitOrigin neutral{nullptr, is_and ? 1u : 0u, false};
    bool used_a = false;
    bool used_b = false;
    for (unsigned i = 0; i < full; ++i) {
      if (a[i] == absorb || b[i] == absorb) {
        out[i] = absorb;
      } else if (a[i] == neutral) {
        out[i] = b[i];
        used_b = true;
      } else if (b[i] == neutral || a[i] == b[i]) {
        out[i] = a[i];
        used_a = true;
      } else if (!a[i].is_const() && a[i].base == b[i].base && a[i].bit_idx == b[i].bit_idx &&
                 a[i].inverted != b[i].inverted) {
        out[i] = absorb;
      } else {
        if (lim_a || lim_b) child_limited = true;
        fill_opaque(v, out);
        return;
      }
    }
    if ((used_a && lim_a) || (used_b && lim_b)) child_limited = true;
    return;
  }

  if (opc == llvm::Instruction::Xor) {
    const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
    const llvm::Value* sub = bo->getOperand(0);
    if (!ci) {
      ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
      sub = bo->getOperand(1);
    }
    if (ci && ci->getValue().getActiveBits() <= 64) {
      const uint64_t mask = ci->getZExtValue();
      BitVector64 sub_scratch;
      const BitVector64& src = of_impl(sub, depth + 1, &child_limited, sub_scratch);
      for (unsigned i = 0; i < full; ++i) {
        const bool flip = ((mask >> i) & 1u) != 0;
        if (src[i].is_const()) {
          out[i] = {nullptr, flip ? (1u - src[i].bit_idx) : src[i].bit_idx, false};
        } else {
          out[i] = {src[i].base, src[i].bit_idx, flip ? !src[i].inverted : src[i].inverted};
        }
      }
      return;
    }
    fill_opaque(v, out);
    return;
  }

  if (opc == llvm::Instruction::Add) {
    bool lim_a = false;
    bool lim_b = false;
    BitVector64 scratch_a;
    BitVector64 scratch_b;
    const BitVector64& a = of_impl(bo->getOperand(0), depth + 1, &lim_a, scratch_a);
    const BitVector64& b = of_impl(bo->getOperand(1), depth + 1, &lim_b, scratch_b);
    const BitOrigin zero{nullptr, 0u};
    for (unsigned i = 0; i < full; ++i) {
      if (a[i] == zero) {
        out[i] = b[i];
      } else if (b[i] == zero) {
        out[i] = a[i];
      } else {
        if (lim_a || lim_b) child_limited = true;
        fill_opaque(v, out);
        return;
      }
    }
    if (lim_a || lim_b) child_limited = true;
    return;
  }

  fill_opaque(v, out);
}

bool dominates_inst(const llvm::Value* v, const llvm::Instruction* user, const llvm::DominatorTree& dt) {
  if (!v) return false;
  if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
    return inst->getFunction() == user->getFunction() && dt.dominates(inst, user);
  }
  if (const auto* arg = llvm::dyn_cast<llvm::Argument>(v)) {
    return arg->getParent() == user->getFunction();
  }
  return llvm::isa<llvm::ConstantInt>(v);
}

/// Context-insensitive memoized check proving `v` cannot be `undef` or `poison` anywhere it dominates,
/// even across deep (>6) flag-free chains synthesized by multi-digit carry/borrow LUT folds.
bool is_known_defined(const llvm::Value* v, llvm::SmallPtrSetImpl<const llvm::Value*>& known_defined, unsigned depth) {
  if (!v) return false;
  if (known_defined.contains(v)) return true;
  if (llvm::isGuaranteedNotToBeUndefOrPoison(v)) {
    known_defined.insert(v);
    return true;
  }
  if (depth >= 24) return false;

  if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
    if (inst->hasPoisonGeneratingAnnotations()) return false;
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
      if (const auto* ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(bo);
          ob && (ob->hasNoUnsignedWrap() || ob->hasNoSignedWrap())) {
        return false;
      }
      if (const auto* pe = llvm::dyn_cast<llvm::PossiblyExactOperator>(bo); pe && pe->isExact()) return false;
      if (const auto* pd = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo); pd && pd->isDisjoint()) return false;
      const unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) {
        const auto* amt = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
        if (!amt || amt->getValue().uge(bo->getType()->getIntegerBitWidth())) return false;
      } else if (opc != llvm::Instruction::Add && opc != llvm::Instruction::Sub && opc != llvm::Instruction::Mul &&
                 opc != llvm::Instruction::And && opc != llvm::Instruction::Or && opc != llvm::Instruction::Xor) {
        return false;
      }
      if (is_known_defined(bo->getOperand(0), known_defined, depth + 1) &&
          is_known_defined(bo->getOperand(1), known_defined, depth + 1)) {
        known_defined.insert(v);
        return true;
      }
      return false;
    }
    if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(inst)) {
      if (ir::has_cast_poison_flags(*ci)) return false;
      if (!llvm::isa<llvm::TruncInst>(ci) && !llvm::isa<llvm::ZExtInst>(ci) && !llvm::isa<llvm::SExtInst>(ci)) {
        return false;
      }
      if (is_known_defined(ci->getOperand(0), known_defined, depth + 1)) {
        known_defined.insert(v);
        return true;
      }
      return false;
    }
    if (llvm::isa<llvm::ICmpInst>(inst) || llvm::isa<llvm::SelectInst>(inst)) {
      for (const llvm::Value* op : inst->operands()) {
        if (!is_known_defined(op, known_defined, depth + 1)) return false;
      }
      known_defined.insert(v);
      return true;
    }
  }
  return false;
}

/// Returns a guaranteed non-undef/non-poison version of `v` dominating `ctx_inst`, reusing a single
/// hoisted `freeze` at `v`'s definition when safe so multi-lane LUT folds share one frozen base SSA value.
llvm::Value* get_or_freeze_input(llvm::IRBuilder<>& B, llvm::Value* v, const llvm::Instruction* ctx_inst,
                                 const llvm::DominatorTree& dt, FreezeCache& frozen_cache) {
  if (is_known_defined(v, frozen_cache.known_defined)) {
    return v;
  }
  if (auto it = frozen_cache.frozen.find(v); it != frozen_cache.frozen.end()) {
    if (llvm::Value* existing = it->second) {
      const auto* existing_inst = llvm::dyn_cast<llvm::Instruction>(existing);
      if (!existing_inst || !ctx_inst || dt.dominates(existing_inst, ctx_inst)) {
        return existing;
      }
      // Cached freeze does not dominate `ctx_inst`: emit a local dominating freeze at `B` without
      // corrupting the cache entry.
      llvm::Value* local_fr = B.CreateFreeze(v);
      frozen_cache.known_defined.insert(local_fr);
      return local_fr;
    }
    frozen_cache.frozen.erase(it);
  }
  llvm::Value* fr = nullptr;
  if (auto* arg = llvm::dyn_cast<llvm::Argument>(v)) {
    llvm::BasicBlock& entry = arg->getParent()->getEntryBlock();
    llvm::BasicBlock::iterator ip = entry.getFirstNonPHIOrDbgOrAlloca();
    if (ip != entry.end()) {
      llvm::IRBuilder<> def_b(&entry, ip);
      fr = def_b.CreateFreeze(v);
      const auto* fr_inst = llvm::dyn_cast<llvm::Instruction>(fr);
      if (!fr_inst || !ctx_inst || dt.dominates(fr_inst, ctx_inst)) {
        frozen_cache.frozen.try_emplace(v, fr);
      } else {
        // Entry insertion point fell after `ctx_inst` (e.g. `ctx_inst` is an alloca/prologue inst):
        // drop the unreachable hoisted freeze and materialize directly at `B`.
        if (auto* fi = llvm::dyn_cast<llvm::Instruction>(fr)) fi->eraseFromParent();
        fr = B.CreateFreeze(v);
      }
    } else {
      fr = B.CreateFreeze(v);
    }
  } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v); inst && !inst->isTerminator()) {
    llvm::BasicBlock* bb = inst->getParent();
    llvm::BasicBlock::iterator ip = (llvm::isa<llvm::PHINode>(inst) || inst->isEHPad())
                                        ? bb->getFirstInsertionPt()
                                        : std::next(inst->getIterator());
    if (ip != bb->end()) {
      llvm::IRBuilder<> def_b(bb, ip);
      fr = def_b.CreateFreeze(v);
      const auto* fr_inst = llvm::dyn_cast<llvm::Instruction>(fr);
      if (!fr_inst || !ctx_inst || dt.dominates(fr_inst, ctx_inst)) {
        frozen_cache.frozen.try_emplace(v, fr);
      } else {
        if (auto* fi = llvm::dyn_cast<llvm::Instruction>(fr)) fi->eraseFromParent();
        fr = B.CreateFreeze(v);
      }
    } else {
      fr = B.CreateFreeze(v);
    }
  } else {
    fr = B.CreateFreeze(v);
  }
  frozen_cache.known_defined.insert(fr);
  return fr;
}

}  // namespace fold_luts_detail

namespace {

using namespace fold_luts_detail;
using lut::low_mask;

constexpr unsigned kMaxFixpointRounds = 16;

/// Computes backward demanded-bit masks `(dem_hi, dem_lo)` for `fshl(hi, lo, s)` / `fshr(hi, lo, s)`.
inline std::pair<uint64_t, uint64_t> fsh_demanded_bits(bool is_fshl, unsigned bw, unsigned s, uint64_t out_dem) {
  const uint64_t full = low_mask(bw);
  const uint64_t dem = out_dem & full;
  if (s == 0) {
    return is_fshl ? std::pair{dem, uint64_t{0}} : std::pair{uint64_t{0}, dem};
  }
  if (is_fshl) {
    return {(dem >> s) & full, ((dem & low_mask(s)) << (bw - s)) & full};
  }
  return {(dem >> (bw - s)) & low_mask(s), (dem << s) & full};
}

/// One bounded input extracted from an SSA value `val` (`(val >> src_lo) & mask(width)` for a
/// bit-slice leaf, or bounded range / sparse finite domain).
struct LutInput : lut::LutDomain {
  llvm::Value* val = nullptr;
  unsigned src_lo = 0;
};

struct LutTable {
  llvm::Instruction* root = nullptr;
  unsigned out_bits = 0;
  llvm::SmallVector<LutInput, lut::kMaxLutInputs> inputs;
  /// Flattened table values in row-major order over `inputs` (`inputs[0]` outermost, last innermost).
  std::vector<uint64_t> values;
};

enum class CutMode : uint8_t {
  Shallow,               // Cut unfolded inner LUT loads and multi-var/select leaves.
  ThroughUnfoldedLoads,  // Walk through unfolded inner LUT loads, still cutting multi-var/select leaves.
  Deep,                  // Expand both unfolded inner LUT loads and multi-var/select leaves.
};

struct CachedFiniteTarget {
  bool proven = false;
  uint32_t epoch = 0;
  std::vector<uint64_t> values;
};

/// Compositional multi-load LUT cone analyzer.
/// Walks backward from `root_inst` (a constant-overlay `addrspace(1)` `LoadInst` or an `ICmpInst`
/// consuming one) through pure integer ops, `inttoptr`/`gep` address arithmetic, and inner
/// non-volatile constant-overlay `addrspace(1)` `LoadInst`s down to 0..4 bounded leaf inputs
/// (deduplicating repeated slices of the same SSA value), then evaluates the DAG over the full
/// Cartesian product using `karyo::ir`'s shared semantics and `OverlayMap`.
std::optional<LutTable> analyze_lut_cone(
    llvm::Instruction* root_inst, Arch arch, const OverlayMap& overlay, const ir::TargetWriteSummary& target_writes,
    llvm::ArrayRef<ir::TargetWriteSummary::ConstWrite> const_overlay_writes, const llvm::DataLayout& dl,
    const llvm::DominatorTree& dt, BitOriginTracker& tracker, FreezeCache& frozen_cache,
    llvm::DenseMap<const llvm::Value*, CachedFiniteTarget>& finite_target_cache, uint32_t rewrite_epoch,
    uint32_t max_combos, CutMode cut_mode = CutMode::Shallow, bool expand_hi_slices = false,
    bool* out_took_unfolded_load_cut = nullptr, bool* out_took_multivar_cut = nullptr,
    bool* out_took_hi_slice_cut = nullptr,
    const llvm::DenseMap<const llvm::LoadInst*, LutTable>* unfolded_tables = nullptr, bool trust_const = false) {
  constexpr unsigned kMaxConeDepth = 48;
  constexpr size_t kMaxConeNodes = 160;
  constexpr unsigned kMaxInnerLoads = 10;
  constexpr unsigned kMaxLeafBits = 16;

  unsigned out_bits = 0;
  const bool root_is_load = llvm::isa_and_nonnull<llvm::LoadInst>(root_inst);
  if (auto* root_li = llvm::dyn_cast_or_null<llvm::LoadInst>(root_inst)) {
    if (root_li->isVolatile() || root_li->isAtomic() || root_li->getPointerAddressSpace() != kTargetAS) {
      return std::nullopt;
    }
    auto* root_ty = llvm::dyn_cast<llvm::IntegerType>(root_li->getType());
    if (!root_ty) return std::nullopt;
    out_bits = root_ty->getBitWidth();
    if (out_bits != 8 && out_bits != 16 && out_bits != 32 && out_bits != 64) return std::nullopt;
    if (!trust_const && target_writes.has_preceding_unknown_write(root_li, /*for_const_overlay=*/true)) {
      return std::nullopt;
    }
  } else if (auto* root_ic = llvm::dyn_cast_or_null<llvm::ICmpInst>(root_inst)) {
    if (!root_ic->getType()->isIntegerTy(1) || !root_ic->getOperand(0)->getType()->isIntegerTy()) {
      return std::nullopt;
    }
    const unsigned op_bw = root_ic->getOperand(0)->getType()->getIntegerBitWidth();
    if (op_bw == 0 || op_bw > 64) return std::nullopt;
    out_bits = 1;
  } else {
    return std::nullopt;
  }

  const unsigned ptr_bits = dl.getPointerSizeInBits(kTargetAS);
  const unsigned ptr_idx_bits = dl.getIndexSizeInBits(kTargetAS);
  if (ptr_bits == 0 || ptr_bits > 64 || ptr_idx_bits == 0 || ptr_idx_bits > 64) return std::nullopt;
  const uint64_t addr_max = (arch == Arch::X86) ? ir::low_mask_u64(32) : std::numeric_limits<uint64_t>::max();

  auto is_eligible_load = [&](const llvm::LoadInst* li) -> bool {
    if (!li || li->isVolatile() || li->isAtomic() || li->getPointerAddressSpace() != kTargetAS) return false;
    auto* ity = llvm::dyn_cast<llvm::IntegerType>(li->getType());
    if (!ity) return false;
    const unsigned bw = ity->getBitWidth();
    if (bw != 8 && bw != 16 && bw != 32 && bw != 64) return false;
    if (!trust_const && target_writes.has_preceding_unknown_write(li, /*for_const_overlay=*/true)) return false;
    return li == root_inst || dominates_inst(li, root_inst, dt);
  };

  llvm::DenseMap<const llvm::Value*, bool> inner_load_memo;
  auto has_reachable_inner_load = [&](auto&& self, const llvm::Value* v, unsigned depth) -> bool {
    if (!v || depth > 32) return false;
    if (auto it = inner_load_memo.find(v); it != inner_load_memo.end()) return it->second;
    if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
      const bool ok = (li != root_inst) && is_eligible_load(li) &&
                      !ir::extract_const_target_va(li->getPointerOperand(), dl, arch).has_value();
      inner_load_memo[v] = ok;
      return ok;
    }
    if (llvm::isa<llvm::Constant>(v) || llvm::isa<llvm::Argument>(v) || llvm::isa<llvm::PHINode>(v)) {
      inner_load_memo[v] = false;
      return false;
    }
    inner_load_memo[v] = false;  // break cycles pessimistically
    bool found = false;
    if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      found = self(self, fr->getOperand(0), depth + 1);
    } else if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      found = self(self, bo->getOperand(0), depth + 1) || self(self, bo->getOperand(1), depth + 1);
    } else if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      found = self(self, ci->getOperand(0), depth + 1);
    } else if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      found = self(self, ic->getOperand(0), depth + 1) || self(self, ic->getOperand(1), depth + 1);
    } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      found = self(self, sel->getCondition(), depth + 1) || self(self, sel->getTrueValue(), depth + 1) ||
              self(self, sel->getFalseValue(), depth + 1);
    } else if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      const auto iid = ii->getIntrinsicID();
      if (iid == llvm::Intrinsic::fshl || iid == llvm::Intrinsic::fshr) {
        found = self(self, ii->getArgOperand(0), depth + 1) || self(self, ii->getArgOperand(1), depth + 1) ||
                self(self, ii->getArgOperand(2), depth + 1);
      }
    } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
      for (unsigned i = 1; i < gep->getNumOperands() && !found; ++i) {
        found = self(self, gep->getOperand(i), depth + 1);
      }
    }
    inner_load_memo[v] = found;
    return found;
  };

  enum class ConeKind : uint8_t {
    Const,
    SliceLeaf,
    RangeLeaf,
    BinOp,
    Cast,
    ICmp,
    Select,
    ScalarIntrinsic,
    GepDyn,
    Load,
  };

  struct SliceRun {
    unsigned leaf_idx = 0;
    unsigned src_lo = 0;
    unsigned width = 0;
    unsigned shift_in_val = 0;
    uint64_t inv_mask = 0;
  };

  struct ConeNode {
    ConeKind kind = ConeKind::Const;
    const llvm::Value* val = nullptr;
    unsigned bw = 0;
    unsigned src_bw = 0;
    unsigned opc = 0;
    uint8_t eval_flags = 0;
    llvm::CmpInst::Predicate icmp_pred = llvm::CmpInst::BAD_ICMP_PREDICATE;
    bool is_fshl = false;
    uint64_t const_u64 = 0;
    int child[3] = {-1, -1, -1};
    unsigned leaf_idx = 0;
    uint64_t const_bits = 0;
    llvm::SmallVector<SliceRun, 2> slice_runs;
    VA gep_base = 0;
    uint64_t gep_stride = 0;
    uint32_t cw_begin = 0;
    uint32_t cw_end = 0;
  };

  using NodeKey = std::pair<const llvm::Value*, uint64_t>;
  llvm::SmallVector<ConeNode, 64> nodes;
  llvm::SmallVector<LutInput, lut::kMaxLutInputs> leaves;
  llvm::DenseMap<NodeKey, int> val_to_node;
  llvm::SmallVector<NodeKey, 64> inserted_keys;
  llvm::SmallPtrSet<const llvm::Value*, 32> visiting;
  unsigned inner_loads = 0;

  struct Checkpoint {
    size_t nodes_sz;
    llvm::SmallVector<LutInput, lut::kMaxLutInputs> leaves_snap;
    size_t keys_sz;
    unsigned inner_loads;
  };
  auto save = [&]() -> Checkpoint { return {nodes.size(), leaves, inserted_keys.size(), inner_loads}; };
  auto restore = [&](const Checkpoint& cp) {
    nodes.resize(cp.nodes_sz);
    leaves = cp.leaves_snap;
    while (inserted_keys.size() > cp.keys_sz) {
      val_to_node.erase(inserted_keys.back());
      inserted_keys.pop_back();
    }
    inner_loads = cp.inner_loads;
  };

  auto add_node = [&](const llvm::Value* key, uint64_t dem_key, ConeNode n) -> int {
    if (nodes.size() >= kMaxConeNodes) return -1;
    const int idx = static_cast<int>(nodes.size());
    nodes.push_back(std::move(n));
    if (key) {
      const NodeKey nk{key, dem_key};
      auto [it, ins] = val_to_node.try_emplace(nk, idx);
      if (ins) inserted_keys.push_back(nk);
    }
    return idx;
  };

  auto register_slice_leaf = [&](const llvm::Value* base, unsigned src_lo, unsigned width) -> int {
    const unsigned b_hi = src_lo + width;
    int merge_idx = -1;
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != base) continue;
      if (leaves[i].is_full_slice && leaves[i].src_lo == src_lo && leaves[i].width == width) {
        return static_cast<int>(i);
      }
      // Reject mixing bit-slice and non-slice range leaves on the same SSA value.
      if (!leaves[i].is_full_slice) return -1;
      const unsigned a_lo = leaves[i].src_lo;
      const unsigned a_hi = a_lo + leaves[i].width;
      const unsigned u_lo = std::min(a_lo, src_lo);
      const unsigned u_hi = std::max(a_hi, b_hi);
      const unsigned u_w = u_hi - u_lo;
      const bool overlaps = (a_lo < b_hi && src_lo < a_hi);
      // Merge overlapping slices (or pack disjoint slices of the same base within 8 bits only
      // when the input cap would otherwise overflow) into one enclosing slice leaf.
      if (overlaps || (leaves.size() >= lut::kMaxLutInputs && u_w <= 8)) {
        if (u_w > kMaxLeafBits || merge_idx >= 0) return -1;
        merge_idx = static_cast<int>(i);
      }
    }
    if (merge_idx >= 0) {
      LutInput& li = leaves[static_cast<size_t>(merge_idx)];
      const unsigned u_lo = std::min(li.src_lo, src_lo);
      const unsigned u_hi = std::max(li.src_lo + li.width, b_hi);
      const unsigned u_w = u_hi - u_lo;
      // Verify the widened hull does not collide with any other slice leaf on `base`.
      for (size_t i = 0; i < leaves.size(); ++i) {
        if (static_cast<int>(i) == merge_idx || leaves[i].val != base) continue;
        const unsigned o_lo = leaves[i].src_lo;
        const unsigned o_hi = o_lo + leaves[i].width;
        if (o_lo < u_hi && u_lo < o_hi) return -1;
      }
      li.src_lo = u_lo;
      li.width = u_w;
      li.max_val = (uint64_t{1} << u_w) - 1u;
      return merge_idx;
    }
    if (leaves.size() >= lut::kMaxLutInputs) return -1;
    LutInput in;
    in.val = const_cast<llvm::Value*>(base);
    in.src_lo = src_lo;
    in.width = width;
    in.min_val = 0;
    in.max_val = (uint64_t{1} << width) - 1u;
    in.is_full_slice = true;
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(in);
    return idx;
  };

  auto register_bounded_slice_leaf = [&](const llvm::Value* base, unsigned src_lo, unsigned width, uint64_t lo,
                                         uint64_t hi) -> int {
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != base) continue;
      if (!leaves[i].is_full_slice && leaves[i].sparse_vals.empty() && leaves[i].src_lo == src_lo &&
          leaves[i].width == width && leaves[i].min_val == lo && leaves[i].max_val == hi) {
        return static_cast<int>(i);
      }
      return -1;
    }
    if (leaves.size() >= lut::kMaxLutInputs) return -1;
    LutInput in;
    in.val = const_cast<llvm::Value*>(base);
    in.src_lo = src_lo;
    in.width = width;
    in.min_val = lo;
    in.max_val = hi;
    in.is_full_slice = false;
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(in);
    return idx;
  };

  auto register_sparse_slice_leaf = [&](const llvm::Value* base, unsigned src_lo, unsigned width,
                                        std::vector<uint64_t> svals) -> int {
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != base) continue;
      if (!leaves[i].is_full_slice && leaves[i].src_lo == src_lo && leaves[i].width == width &&
          leaves[i].sparse_vals == svals) {
        return static_cast<int>(i);
      }
      return -1;
    }
    if (leaves.size() >= lut::kMaxLutInputs || svals.size() < 2) return -1;
    LutInput in;
    in.val = const_cast<llvm::Value*>(base);
    in.src_lo = src_lo;
    in.width = width;
    in.min_val = svals.front();
    in.max_val = svals.back();
    in.is_full_slice = false;
    in.sparse_vals = std::move(svals);
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(std::move(in));
    return idx;
  };

  auto register_range_leaf = [&](llvm::Value* v, uint64_t lo, uint64_t hi) -> int {
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != v) continue;
      if (!leaves[i].is_full_slice && leaves[i].sparse_vals.empty() && leaves[i].min_val == lo &&
          leaves[i].max_val == hi) {
        return static_cast<int>(i);
      }
      return -1;
    }
    if (leaves.size() >= lut::kMaxLutInputs) return -1;
    LutInput in;
    in.val = v;
    in.src_lo = 0;
    in.width = v->getType()->getIntegerBitWidth();
    in.min_val = lo;
    in.max_val = hi;
    in.is_full_slice = (lo == 0 && hi == low_mask(in.width));
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(in);
    return idx;
  };

  auto register_sparse_leaf = [&](llvm::Value* v, std::vector<uint64_t> svals) -> int {
    return register_sparse_slice_leaf(v, 0, v->getType()->getIntegerBitWidth(), std::move(svals));
  };

  auto visit_ptr = [&](auto&& self_ptr, auto&& self_int, llvm::Value* ptr, unsigned depth) -> int {
    if (!ptr || depth > kMaxConeDepth) return -1;
    if (auto cva = ir::extract_const_target_va(ptr, dl, arch)) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.bw = ptr_bits;
      n.const_u64 = *cva & ir::low_mask_u64(ptr_bits);
      return add_node(nullptr, 0, std::move(n));
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(ptr)) {
      const int cc = self_int(self_int, sel->getCondition(), depth + 1, 1);
      const int ct = (cc >= 0) ? self_ptr(self_ptr, self_int, sel->getTrueValue(), depth + 1) : -1;
      const int cf = (ct >= 0) ? self_ptr(self_ptr, self_int, sel->getFalseValue(), depth + 1) : -1;
      if (cc >= 0 && ct >= 0 && cf >= 0) {
        ConeNode n;
        n.kind = ConeKind::Select;
        n.val = sel;
        n.bw = ptr_bits;
        n.child[0] = cc;
        n.child[1] = ct;
        n.child[2] = cf;
        return add_node(nullptr, 0, std::move(n));
      }
      return -1;
    }
    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr)) {
      if (gep->getPointerAddressSpace() != kTargetAS) return -1;
      auto base_va = ir::extract_const_target_va(gep->getPointerOperand(), dl, arch);
      if (!base_va) return -1;
      llvm::Type* cur_ty = gep->getSourceElementType();
      uint64_t const_off = 0;
      llvm::Value* dyn_idx = nullptr;
      uint64_t dyn_stride = 0;
      for (unsigned i = 1; i < gep->getNumOperands(); ++i) {
        llvm::Value* op = gep->getOperand(i);
        uint64_t elem_sz = 0;
        if (i == 1) {
          if (!cur_ty->isSized() || cur_ty->isScalableTy()) return -1;
          elem_sz = dl.getTypeAllocSize(cur_ty).getFixedValue();
        } else if (auto* arr_ty = llvm::dyn_cast<llvm::ArrayType>(cur_ty)) {
          cur_ty = arr_ty->getElementType();
          if (!cur_ty->isSized() || cur_ty->isScalableTy()) return -1;
          elem_sz = dl.getTypeAllocSize(cur_ty).getFixedValue();
        } else if (auto* st_ty = llvm::dyn_cast<llvm::StructType>(cur_ty)) {
          if (st_ty->isOpaque() || !st_ty->isSized()) return -1;
          auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op);
          if (!ci || ci->getValue().getActiveBits() > 32) return -1;
          const unsigned fidx = static_cast<unsigned>(ci->getZExtValue());
          if (fidx >= st_ty->getNumElements()) return -1;
          const_off += dl.getStructLayout(st_ty)->getElementOffset(fidx);
          cur_ty = st_ty->getElementType(fidx);
          continue;
        } else {
          return -1;
        }
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op)) {
          if (ci->getValue().getSignificantBits() > 64) return -1;
          const_off += static_cast<uint64_t>(ci->getSExtValue()) * elem_sz;
        } else {
          if (dyn_idx || elem_sz == 0) return -1;
          dyn_idx = op;
          dyn_stride = elem_sz;
        }
      }
      if (!dyn_idx || !dyn_idx->getType()->isIntegerTy()) return -1;
      const unsigned idx_bw = dyn_idx->getType()->getIntegerBitWidth();
      if (idx_bw == 0 || idx_bw > ptr_idx_bits) return -1;
      const int idx_n = self_int(self_int, dyn_idx, depth + 1, low_mask(idx_bw));
      if (idx_n < 0) return -1;
      ConeNode n;
      n.kind = ConeKind::GepDyn;
      n.val = gep;
      n.bw = ptr_bits;
      n.child[0] = idx_n;
      n.gep_base = ir::mask_va(*base_va + const_off, arch);
      n.gep_stride = dyn_stride;
      return add_node(nullptr, 0, std::move(n));
    }
    llvm::Value* int_addr = ir::unwrap_inttoptr_operand(ptr);
    if (!int_addr || !int_addr->getType()->isIntegerTy(ptr_bits)) return -1;
    return self_int(self_int, int_addr, depth + 1, low_mask(ptr_bits));
  };

  auto visit_int = [&](auto&& self, llvm::Value* v, unsigned depth, uint64_t demanded) -> int {
    if (!v || depth > kMaxConeDepth || nodes.size() >= kMaxConeNodes) return -1;
    if (!v->getType()->isIntegerTy()) return -1;
    const unsigned bw = v->getType()->getIntegerBitWidth();
    if (bw == 0 || bw > 64) return -1;
    const uint64_t full_mask = low_mask(bw);
    const uint64_t dem = demanded & full_mask;
    if (auto it = val_to_node.find({v, dem}); it != val_to_node.end()) return it->second;
    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) return -1;

    if (dem == 0 && v != root_inst) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.val = v;
      n.bw = bw;
      n.const_u64 = 0;
      return add_node(v, dem, std::move(n));
    }

    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.val = v;
      n.bw = bw;
      n.const_u64 = ci->getZExtValue() & full_mask;
      return add_node(v, dem, std::move(n));
    }

    if (!visiting.insert(v).second) return -1;
    struct VisitPop {
      llvm::SmallPtrSet<const llvm::Value*, 32>& s;
      const llvm::Value* k;
      ~VisitPop() { s.erase(k); }
    } pop{visiting, v};

    const bool cut_unfolded_loads = (cut_mode == CutMode::Shallow);
    const bool cut_multivar = (cut_mode != CutMode::Deep);

    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      if (is_known_defined(fr->getOperand(0), frozen_cache.known_defined) ||
          is_canonical_entry_arg_freeze(fr, &frozen_cache)) {
        return self(self, fr->getOperand(0), depth + 1, dem);
      }
      // A constant-overlay `addrspace(1)` `LoadInst` always yields concrete defined bytes once
      // verified against `OverlayMap`, so `freeze(load)` is semantically identical to `load`.
      if (auto* fli = llvm::dyn_cast<llvm::LoadInst>(fr->getOperand(0));
          fli && is_eligible_load(fli) && inner_loads < kMaxInnerLoads &&
          !ir::extract_const_target_va(fli->getPointerOperand(), dl, arch).has_value()) {
        if (cut_unfolded_loads && unfolded_tables && unfolded_tables->contains(fli)) {
          if (out_took_unfolded_load_cut) *out_took_unfolded_load_cut = true;
        } else {
          const Checkpoint cp = save();
          ++inner_loads;
          const int ptr_n = visit_ptr(visit_ptr, self, fli->getPointerOperand(), depth + 1);
          if (ptr_n >= 0) {
            ConeNode n;
            n.kind = ConeKind::Load;
            n.val = fli;
            n.bw = bw;
            n.child[0] = ptr_n;
            const int id = add_node(v, dem, std::move(n));
            if (id >= 0) return id;
          }
          restore(cp);
        }
      }
    }

    // Inner constant-overlay `addrspace(1)` LoadInst (or `root_inst` itself).
    if (auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
      if (li != root_inst && cut_unfolded_loads && unfolded_tables && unfolded_tables->contains(li)) {
        if (out_took_unfolded_load_cut) *out_took_unfolded_load_cut = true;
      } else if (li == root_inst || (is_eligible_load(li) && inner_loads < kMaxInnerLoads &&
                                     !ir::extract_const_target_va(li->getPointerOperand(), dl, arch).has_value())) {
        const Checkpoint cp = save();
        if (li != root_inst) ++inner_loads;
        const int ptr_n = visit_ptr(visit_ptr, self, li->getPointerOperand(), depth + 1);
        if (ptr_n >= 0) {
          ConeNode n;
          n.kind = ConeKind::Load;
          n.val = li;
          n.bw = bw;
          n.child[0] = ptr_n;
          const int id = add_node(v, dem, std::move(n));
          if (id >= 0) return id;
        }
        restore(cp);
      }
      // Fall through: an `i8` non-LUT runtime load can still be a bounded leaf below.
    }

    // Check if the demanded bits of `v` decompose cleanly via `BitOriginTracker` into constant bits
    // plus 1..4 bounded bit-slice runs (e.g. a single nibble slice or `fshl(nibble | 16, wide, 4)`
    // or an unmasked shift like `lshr %x, 8` whose outer mask only demands its low 4 bits).
    struct RawSliceRun {
      const llvm::Value* base = nullptr;
      unsigned src_lo = 0;
      unsigned width = 0;
      unsigned shift_in_v = 0;
      uint64_t inv_mask = 0;
    };
    struct SliceDecomp {
      bool is_const = false;
      bool is_valid = false;
      uint64_t const_bits = 0;
      llvm::SmallVector<RawSliceRun, 2> runs;
    };
    SliceDecomp sd;
    if (v != root_inst) {
      const BitVector64& bv = tracker.of(v);
      uint64_t cbits = 0;
      bool ok = true;
      for (unsigned pos = 0; pos < bw;) {
        if (((dem >> pos) & 1u) == 0) {
          ++pos;
          continue;
        }
        if (bv[pos].is_const()) {
          if (bv[pos].bit_idx != 0) cbits |= (uint64_t{1} << pos);
          ++pos;
          continue;
        }
        const llvm::Value* base = bv[pos].base;
        if (!base || llvm::isa<llvm::UndefValue>(base) || llvm::isa<llvm::PoisonValue>(base) ||
            !base->getType()->isIntegerTy() || base->getType()->getIntegerBitWidth() > 64 ||
            !dominates_inst(base, root_inst, dt)) {
          ok = false;
          break;
        }
        const unsigned slo = bv[pos].bit_idx;
        unsigned w = 1;
        uint64_t imask = bv[pos].inverted ? uint64_t{1} : uint64_t{0};
        while (pos + w < bw && ((dem >> (pos + w)) & 1u) != 0 && bv[pos + w].base == base &&
               bv[pos + w].bit_idx == slo + w) {
          if (bv[pos + w].inverted && w < 64) imask |= (uint64_t{1} << w);
          ++w;
        }
        if (w > kMaxLeafBits || sd.runs.size() >= 4) {
          ok = false;
          break;
        }
        sd.runs.push_back(RawSliceRun{base, slo, w, pos, imask});
        pos += w;
      }
      if (ok && sd.runs.empty()) {
        sd.is_const = true;
        sd.const_bits = cbits;
      } else if (ok && !sd.runs.empty()) {
        sd.is_valid = true;
        sd.const_bits = cbits;
      }
    }

    if (sd.is_const) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.val = v;
      n.bw = bw;
      n.const_u64 = sd.const_bits & full_mask;
      return add_node(v, dem, std::move(n));
    }

    // Determine whether `r.base` is a walkable expression whose full value was carried into `v`
    // (walk through so correlated inputs deduplicate), vs. a genuine leaf boundary (`i1` predicate,
    // shifted high carry/borrow or multi-operand arithmetic/bitwise cut when `cut_multivar` is
    // active, or opaque non-arithmetic value).
    // Check inner-load reachability on `r.base` (not `v`), since `BitOriginTracker` already proved
    // all demanded bits of `v` depend exclusively on `r.base`.
    auto should_stop_at_slice = [&]() -> bool {
      if (!sd.is_valid || sd.runs.size() != 1) return false;
      const RawSliceRun& r = sd.runs[0];
      const llvm::LoadInst* base_load = llvm::dyn_cast<llvm::LoadInst>(r.base);
      if (!base_load) {
        if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(r.base)) {
          base_load = llvm::dyn_cast<llvm::LoadInst>(fr->getOperand(0));
        }
      }
      if (cut_unfolded_loads && unfolded_tables && base_load && unfolded_tables->contains(base_load)) {
        if (out_took_unfolded_load_cut) *out_took_unfolded_load_cut = true;
        return true;
      }
      if (has_reachable_inner_load(has_reachable_inner_load, r.base, 0)) return false;
      if (llvm::isa<llvm::PHINode>(r.base)) return false;
      if (llvm::isa<llvm::SelectInst>(r.base)) {
        return r.base->getType()->isIntegerTy(1);
      }
      if (llvm::isa<llvm::ICmpInst>(r.base)) return true;
      auto base_active_bits = [&]() -> unsigned {
        const BitVector64& base_bv = tracker.of(r.base);
        const unsigned base_w = std::min(64u, r.base->getType()->getIntegerBitWidth());
        unsigned active = 0;
        for (unsigned i = 0; i < base_w; ++i) {
          if (!base_bv[i].is_const() || base_bv[i].bit_idx != 0) active = i + 1;
        }
        return active;
      };
      if (const auto* rbo = llvm::dyn_cast<llvm::BinaryOperator>(r.base)) {
        const unsigned ropc = rbo->getOpcode();
        const bool is_multivar =
            !llvm::isa<llvm::Constant>(rbo->getOperand(0)) && !llvm::isa<llvm::Constant>(rbo->getOperand(1));
        if (ropc == llvm::Instruction::And || ropc == llvm::Instruction::Or || ropc == llvm::Instruction::Xor) {
          if (r.base->getType()->isIntegerTy(1)) return true;
          if (cut_multivar && is_multivar && r.width <= 8) {
            if (out_took_multivar_cut) *out_took_multivar_cut = true;
            return true;
          }
          return false;
        }
        if (ropc == llvm::Instruction::Add || ropc == llvm::Instruction::Sub || ropc == llvm::Instruction::Mul) {
          if (r.src_lo > 0) {
            if (!expand_hi_slices) {
              if (out_took_hi_slice_cut) *out_took_hi_slice_cut = true;
              return true;
            }
            return false;
          }
          if (cut_multivar && r.width <= 8 &&
              (is_multivar ||
               ((ropc == llvm::Instruction::Add || ropc == llvm::Instruction::Sub) && r.width < base_active_bits()))) {
            if (out_took_multivar_cut) *out_took_multivar_cut = true;
            return true;
          }
          return false;
        }
      }
      if (!llvm::isa<llvm::BinaryOperator>(r.base)) return true;
      if (r.base == v) return false;
      return r.src_lo > 0 || r.width < base_active_bits();
    };

    auto try_emit_slice_decomp = [&]() -> int {
      if (!sd.is_valid) return -1;
      const Checkpoint scp = save();
      ConeNode n;
      n.kind = ConeKind::SliceLeaf;
      n.val = v;
      n.bw = bw;
      n.const_bits = sd.const_bits;
      for (const RawSliceRun& r : sd.runs) {
        int lidx = -1;
        // If `r.base` (or `freeze(load)`) is an already-evaluated unfolded LUT load in this round,
        // tighten this slice leaf directly to its exact reachable value set instead of widening to
        // bit-level `known_zero/known_one` masks.
        const llvm::LoadInst* base_load = llvm::dyn_cast<llvm::LoadInst>(r.base);
        if (!base_load) {
          if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(r.base)) {
            base_load = llvm::dyn_cast<llvm::LoadInst>(fr->getOperand(0));
          }
        }
        if (unfolded_tables && base_load && r.src_lo < 64) {
          if (auto uit = unfolded_tables->find(base_load);
              uit != unfolded_tables->end() && !uit->second.values.empty()) {
            const uint64_t rmask = low_mask(r.width);
            std::vector<uint64_t> svals;
            svals.reserve(uit->second.values.size());
            for (uint64_t pv : uit->second.values) {
              svals.push_back((pv >> r.src_lo) & rmask);
            }
            std::sort(svals.begin(), svals.end());
            svals.erase(std::unique(svals.begin(), svals.end()), svals.end());
            if (svals.size() == 1) {
              n.const_bits |= ((svals[0] ^ r.inv_mask) << r.shift_in_v);
              continue;
            }
            const uint64_t full_span = (r.width < 64) ? (uint64_t{1} << r.width) : 0;
            if (full_span == 0 || svals.size() < full_span) {
              if (svals.back() - svals.front() + 1u == svals.size()) {
                lidx = register_bounded_slice_leaf(r.base, r.src_lo, r.width, svals.front(), svals.back());
              } else if (svals.size() <= 16) {
                lidx = register_sparse_slice_leaf(r.base, r.src_lo, r.width, std::move(svals));
              }
            }
          }
        }
        // If `r.base` has a provably tighter unsigned range `[lo, hi]` with no active bits above
        // `r.src_lo + r.width`, narrow the slice leaf to `[lo >> src_lo, hi >> src_lo]` so
        // unreachable out-of-range states are excluded from the table.
        if (lidx < 0 && r.src_lo + r.width < 64 && llvm::isa<llvm::Instruction>(r.base) &&
            !llvm::isa<llvm::FreezeInst>(r.base)) {
          const llvm::ConstantRange cr =
              ir::compute_value_range_native(const_cast<llvm::Value*>(r.base), dl, 10, nullptr, root_inst->getParent());
          if (!cr.isEmptySet() && !cr.isFullSet() && !cr.isWrappedSet()) {
            const uint64_t lo = cr.getUnsignedMin().getZExtValue();
            const uint64_t hi = cr.getUnsignedMax().getZExtValue();
            if (hi <= low_mask(r.src_lo + r.width)) {
              const uint64_t s_lo = lo >> r.src_lo;
              const uint64_t s_hi = hi >> r.src_lo;
              if (s_lo == s_hi) {
                n.const_bits |= ((s_lo ^ r.inv_mask) << r.shift_in_v);
                continue;
              }
              if (s_lo > 0 || s_hi < low_mask(r.width)) {
                lidx = register_bounded_slice_leaf(r.base, r.src_lo, r.width, s_lo, s_hi);
              }
            }
          }
        }
        if (lidx < 0) {
          lidx = register_slice_leaf(r.base, r.src_lo, r.width);
        }
        if (lidx < 0) {
          restore(scp);
          return -1;
        }
        n.slice_runs.push_back(SliceRun{static_cast<unsigned>(lidx), r.src_lo, r.width, r.shift_in_v, r.inv_mask});
      }
      if (n.slice_runs.empty()) {
        n.kind = ConeKind::Const;
        n.const_u64 = n.const_bits & full_mask;
      }
      const int id = add_node(v, dem, std::move(n));
      if (id < 0) restore(scp);
      return id;
    };

    // If `v` is already a clean single bounded bit-slice with no inner LUT load underneath, stop here
    // so identical slices across the cone deduplicate onto one canonical leaf.
    if (should_stop_at_slice()) {
      const int sid = try_emit_slice_decomp();
      if (sid >= 0) return sid;
    }

    auto try_sparse_phi_select_leaf = [&](bool* out_is_const = nullptr) -> int {
      if (v == root_inst || !dominates_inst(v, root_inst, dt) ||
          (!llvm::isa<llvm::PHINode>(v) && !llvm::isa<llvm::SelectInst>(v))) {
        return -1;
      }
      std::vector<uint64_t> svals;
      bool cache_hit = false;
      if (auto cit = finite_target_cache.find(v); cit != finite_target_cache.end()) {
        if (cit->second.proven) {
          svals = cit->second.values;
          cache_hit = true;
        } else if (cit->second.epoch == rewrite_epoch) {
          return -1;
        }
      }
      if (!cache_hit) {
        bool touched_overlay = false;
        FiniteDomainOptions fd_opts;
        fd_opts.max_targets = 16;
        fd_opts.max_depth = 12;
        // Conditions of constant-armed `select`s frequently depend on hoisted `freeze` inputs;
        // `collect_finite_targets` still rejects `undef`/`poison` data arms and cycles, and
        // `leaf_uncond` + `get_or_freeze_input` preserve poison/undef refinement at rewrite time.
        fd_opts.reject_undef_poison_freeze = false;
        fd_opts.overlay = &overlay;
        fd_opts.dt = &dt;
        fd_opts.may_alias_target_write = [&](VA va, uint64_t sz) {
          touched_overlay = true;
          return target_writes.may_alias_const_overlay(root_inst, va, sz, trust_const);
        };
        const FiniteTargets ft = collect_finite_targets(v, fd_opts);
        bool valid = ft.is_proven() && !ft.values.empty() && ft.values.size() <= 16;
        if (valid) {
          svals.reserve(ft.values.size());
          for (const llvm::APInt& ap : ft.values) {
            if (ap.getBitWidth() > 64) {
              valid = false;
              break;
            }
            svals.push_back(ap.getZExtValue());
          }
        }
        if (!touched_overlay) {
          CachedFiniteTarget entry;
          entry.proven = valid;
          entry.epoch = rewrite_epoch;
          if (valid) entry.values = svals;
          finite_target_cache[v] = std::move(entry);
        }
        if (!valid || svals.empty()) return -1;
      }
      if (svals.size() == 1) {
        ConeNode n;
        n.kind = ConeKind::Const;
        n.val = v;
        n.bw = bw;
        n.const_u64 = svals[0] & full_mask;
        const int cid = add_node(v, dem, std::move(n));
        if (cid >= 0 && out_is_const) *out_is_const = true;
        return cid;
      }
      const Checkpoint scp = save();
      // If the proven finite set is an exact power-of-two contiguous range `[0, 2^k - 1]`,
      // register it as a full `k`-bit slice leaf so full-slice synthesizers apply directly.
      const size_t sz = svals.size();
      if ((sz & (sz - 1u)) == 0 && svals.front() == 0 && svals.back() == sz - 1u) {
        const unsigned k = static_cast<unsigned>(std::countr_zero(sz));
        if (k >= 1 && k <= kMaxLeafBits && k <= bw) {
          const int lidx = register_slice_leaf(v, 0, k);
          if (lidx >= 0) {
            ConeNode n;
            n.kind = ConeKind::SliceLeaf;
            n.val = v;
            n.bw = bw;
            n.const_bits = 0;
            n.slice_runs.push_back(SliceRun{static_cast<unsigned>(lidx), 0, k, 0, 0});
            const int sid = add_node(v, dem, std::move(n));
            if (sid >= 0) return sid;
          }
          restore(scp);
        }
      }
      const int lidx = register_sparse_leaf(v, std::move(svals));
      if (lidx >= 0) {
        ConeNode n;
        n.kind = ConeKind::RangeLeaf;
        n.val = v;
        n.bw = bw;
        n.leaf_idx = static_cast<unsigned>(lidx);
        const int rid = add_node(v, dem, std::move(n));
        if (rid >= 0) return rid;
      }
      restore(scp);
      return -1;
    };

    auto try_range_leaf = [&](uint64_t max_span, bool* out_is_const = nullptr) -> int {
      if (v == root_inst || !dominates_inst(v, root_inst, dt)) return -1;
      const llvm::ConstantRange cr = ir::compute_value_range_native(v, dl, 10, nullptr, root_inst->getParent());
      if (cr.isEmptySet() || cr.isFullSet() || cr.isWrappedSet()) return -1;
      const uint64_t lo = cr.getUnsignedMin().getZExtValue();
      const uint64_t hi = cr.getUnsignedMax().getZExtValue();
      if (hi < lo || (hi - lo) >= max_span || (hi - lo) >= max_combos) return -1;
      if (hi == lo) {
        ConeNode n;
        n.kind = ConeKind::Const;
        n.val = v;
        n.bw = bw;
        n.const_u64 = lo & full_mask;
        const int cid = add_node(v, dem, std::move(n));
        if (cid >= 0 && out_is_const) *out_is_const = true;
        return cid;
      }
      const Checkpoint rcp = save();
      // Exact power-of-two `[0, 2^k - 1]` range upgrades to a full `k`-bit `SliceLeaf` so
      // full-slice synthesizers apply directly.
      if (lo == 0 && hi != std::numeric_limits<uint64_t>::max()) {
        const uint64_t span = hi + 1u;
        if ((span & (span - 1u)) == 0) {
          const unsigned k = static_cast<unsigned>(std::countr_zero(span));
          if (k >= 1 && k <= kMaxLeafBits && k <= bw) {
            const int lidx = register_slice_leaf(v, 0, k);
            if (lidx >= 0) {
              ConeNode n;
              n.kind = ConeKind::SliceLeaf;
              n.val = v;
              n.bw = bw;
              n.const_bits = 0;
              n.slice_runs.push_back(SliceRun{static_cast<unsigned>(lidx), 0, k, 0, 0});
              const int sid = add_node(v, dem, std::move(n));
              if (sid >= 0) return sid;
            }
            restore(rcp);
          }
        }
      }
      const int lidx = register_range_leaf(v, lo, hi);
      if (lidx >= 0) {
        ConeNode n;
        n.kind = ConeKind::RangeLeaf;
        n.val = v;
        n.bw = bw;
        n.leaf_idx = static_cast<unsigned>(lidx);
        const int rid = add_node(v, dem, std::move(n));
        if (rid >= 0) return rid;
      }
      restore(rcp);
      return -1;
    };

    // In shallow-cut mode, cut `select` trees (no inner loads) with a small proven finite set or
    // tight unsigned range into a compact leaf before expanding their condition/arm chains. When
    // the `select` has non-constant data arms (e.g. `select %c, (%x + 41), (%x + 33)`), mark
    // `out_took_multivar_cut` so deep fallback can expand it if cutting severs input correlations.
    auto is_const_armed_select_tree = [](auto&& self, const llvm::Value* sv, unsigned d) -> bool {
      if (llvm::isa<llvm::ConstantInt>(sv)) return true;
      if (d > 8) return false;
      if (const auto* s = llvm::dyn_cast<llvm::SelectInst>(sv)) {
        return self(self, s->getTrueValue(), d + 1) && self(self, s->getFalseValue(), d + 1);
      }
      return false;
    };
    const bool select_reaches_load =
        (v != root_inst) && llvm::isa<llvm::SelectInst>(v) && has_reachable_inner_load(has_reachable_inner_load, v, 0);
    if (llvm::isa<llvm::SelectInst>(v) && !select_reaches_load) {
      const bool const_armed = is_const_armed_select_tree(is_const_armed_select_tree, v, 0);
      if (cut_multivar || const_armed) {
        bool is_const = false;
        const int sid = try_sparse_phi_select_leaf(&is_const);
        if (sid >= 0) {
          if (!const_armed && !is_const && out_took_multivar_cut) *out_took_multivar_cut = true;
          return sid;
        }
      }
      if (cut_multivar && !const_armed) {
        bool is_const = false;
        const int rid = try_range_leaf(16u, &is_const);
        if (rid >= 0) {
          if (!is_const && out_took_multivar_cut) *out_took_multivar_cut = true;
          return rid;
        }
      }
    }

    // Try walking through pure integer interior ops with exact backward demanded-bits propagation
    // (saving a checkpoint so if an inner load turns out not to be a LUT we can still fall back to
    // treating `v` as a single bit-slice leaf).
    const Checkpoint cp = save();
    int interior_id = -1;
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      uint64_t dem0 = full_mask;
      uint64_t dem1 = full_mask;
      const unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::And) {
        dem0 = dem;
        dem1 = dem;
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          dem0 = dem & c1->getZExtValue();
        } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
          dem1 = dem & c0->getZExtValue();
        }
      } else if (opc == llvm::Instruction::Or) {
        dem0 = dem;
        dem1 = dem;
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          dem0 = dem & ~c1->getZExtValue();
        } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
          dem1 = dem & ~c0->getZExtValue();
        }
      } else if (opc == llvm::Instruction::Xor) {
        dem0 = dem;
        dem1 = dem;
      } else if (opc == llvm::Instruction::Shl) {
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(c1->getZExtValue());
          dem0 = (amt < 64) ? (dem >> amt) : 0;
        }
      } else if (opc == llvm::Instruction::LShr) {
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(c1->getZExtValue());
          dem0 = (amt < 64) ? ((dem << amt) & full_mask) : 0;
        }
      } else if (opc == llvm::Instruction::AShr) {
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(c1->getZExtValue());
          dem0 = (amt < 64) ? ((dem << amt) & full_mask) : 0;
          if ((dem & ~low_mask(bw - amt)) != 0) dem0 |= (uint64_t{1} << (bw - 1u));
        }
      } else if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Mul) {
        const unsigned hi_bits = static_cast<unsigned>(std::bit_width(dem));
        const uint64_t lo_m = low_mask(hi_bits);
        dem0 = lo_m;
        dem1 = lo_m;
      }
      const int c0 = self(self, bo->getOperand(0), depth + 1, dem0);
      const int c1 = (c0 >= 0) ? self(self, bo->getOperand(1), depth + 1, dem1) : -1;
      if (c0 >= 0 && c1 >= 0) {
        ConeNode n;
        n.kind = ConeKind::BinOp;
        n.val = bo;
        n.bw = bw;
        n.opc = opc;
        n.eval_flags = ir::extract_binop_flags(bo);
        n.child[0] = c0;
        n.child[1] = c1;
        interior_id = add_node(v, dem, std::move(n));
      }
    } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      if (llvm::isa<llvm::TruncInst>(ci) || llvm::isa<llvm::ZExtInst>(ci) || llvm::isa<llvm::SExtInst>(ci)) {
        const unsigned src_bw = ci->getSrcTy()->getIntegerBitWidth();
        if (src_bw > 0 && src_bw <= 64) {
          uint64_t dem0 = low_mask(src_bw);
          if (llvm::isa<llvm::TruncInst>(ci) || llvm::isa<llvm::ZExtInst>(ci)) {
            dem0 = dem & low_mask(src_bw);
          } else if (llvm::isa<llvm::SExtInst>(ci)) {
            dem0 = dem & low_mask(src_bw);
            if ((dem & ~low_mask(src_bw)) != 0) dem0 |= (uint64_t{1} << (src_bw - 1u));
          }
          const int c0 = self(self, ci->getOperand(0), depth + 1, dem0);
          if (c0 >= 0) {
            ConeNode n;
            n.kind = ConeKind::Cast;
            n.val = ci;
            n.bw = bw;
            n.src_bw = src_bw;
            n.opc = ci->getOpcode();
            n.eval_flags = ir::extract_cast_flags(ci);
            n.child[0] = c0;
            interior_id = add_node(v, dem, std::move(n));
          }
        }
      }
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v); ic && ic->getOperand(0)->getType()->isIntegerTy()) {
      const unsigned op_bw = ic->getOperand(0)->getType()->getIntegerBitWidth();
      if (op_bw > 0 && op_bw <= 64) {
        const uint64_t op_mask = low_mask(op_bw);
        const int c0 = self(self, ic->getOperand(0), depth + 1, op_mask);
        const int c1 = (c0 >= 0) ? self(self, ic->getOperand(1), depth + 1, op_mask) : -1;
        if (c0 >= 0 && c1 >= 0) {
          ConeNode n;
          n.kind = ConeKind::ICmp;
          n.val = ic;
          n.bw = 1;
          n.icmp_pred = ic->getPredicate();
          n.child[0] = c0;
          n.child[1] = c1;
          interior_id = add_node(v, dem, std::move(n));
        }
      }
    } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      const auto iid = ii->getIntrinsicID();
      if (iid == llvm::Intrinsic::fshl || iid == llvm::Intrinsic::fshr) {
        uint64_t dem0 = full_mask;
        uint64_t dem1 = full_mask;
        if (auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(2));
            amt_ci && amt_ci->getValue().getActiveBits() <= 32) {
          const unsigned s = static_cast<unsigned>(amt_ci->getZExtValue()) % bw;
          std::tie(dem0, dem1) = fsh_demanded_bits(iid == llvm::Intrinsic::fshl, bw, s, dem);
        }
        const int c0 = self(self, ii->getArgOperand(0), depth + 1, dem0);
        const int c1 = (c0 >= 0) ? self(self, ii->getArgOperand(1), depth + 1, dem1) : -1;
        const int c2 = (c1 >= 0) ? self(self, ii->getArgOperand(2), depth + 1, full_mask) : -1;
        if (c0 >= 0 && c1 >= 0 && c2 >= 0) {
          ConeNode n;
          n.kind = ConeKind::ScalarIntrinsic;
          n.val = ii;
          n.bw = bw;
          n.is_fshl = (iid == llvm::Intrinsic::fshl);
          n.child[0] = c0;
          n.child[1] = c1;
          n.child[2] = c2;
          interior_id = add_node(v, dem, std::move(n));
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v); sel && !select_reaches_load) {
      const int cc = self(self, sel->getCondition(), depth + 1, 1);
      const int ct = (cc >= 0) ? self(self, sel->getTrueValue(), depth + 1, dem) : -1;
      const int cf = (ct >= 0) ? self(self, sel->getFalseValue(), depth + 1, dem) : -1;
      if (cc >= 0 && ct >= 0 && cf >= 0) {
        ConeNode n;
        n.kind = ConeKind::Select;
        n.val = sel;
        n.bw = bw;
        n.child[0] = cc;
        n.child[1] = ct;
        n.child[2] = cf;
        interior_id = add_node(v, dem, std::move(n));
      }
    }
    if (interior_id >= 0) return interior_id;
    restore(cp);

    // Fallback 1: exact finite-set leaf for `PHINode`/`SelectInst` (via single-owner
    // `collect_finite_targets`, e.g. `{0, 1, 64}` or `{384, 416}`). Checked before dense
    // `BitOriginTracker` slice decomposition so sparse PHIs with `hi < 256` are not widened into
    // `2^active`-entry dense ranges containing unreachable garbage addresses.
    if (const int sid = try_sparse_phi_select_leaf(); sid >= 0) {
      return sid;
    }

    // Fallback 2: bounded bit-slice decomposition (single or multi-run, e.g. `fshl(nibble | 16, wide, 4)`).
    if (sd.is_valid) {
      const int sid = try_emit_slice_decomp();
      if (sid >= 0) return sid;
    }

    // Fallback 3: bounded contiguous range leaf (`compute_value_range_native`).
    if (const int rid = try_range_leaf(uint64_t{1} << kMaxLeafBits); rid >= 0) {
      return rid;
    }

    return -1;
  };

  const int root_node = visit_int(visit_int, root_inst, 0, low_mask(out_bits));
  if (root_node < 0) return std::nullopt;
  if (!root_is_load && inner_loads == 0) return std::nullopt;

  // Compute which cone nodes flow unconditionally into `root_node` (not only through a `select`
  // true/false arm). Any leaf that is NOT unconditionally used in `root_inst` must be provably
  // defined so unselected-arm poison/undef cannot become unconditional in the rewrite.
  llvm::SmallVector<bool, 64> uncond_node(nodes.size(), false);
  llvm::SmallVector<int, 32> uncond_wl{root_node};
  uncond_node[root_node] = true;
  while (!uncond_wl.empty()) {
    const int ni = uncond_wl.pop_back_val();
    const ConeNode& n = nodes[ni];
    const int max_c =
        (n.kind == ConeKind::Select) ? 1 : 3;  // `select` condition is unconditional; arms are conditional
    for (int ci = 0; ci < max_c; ++ci) {
      if (n.child[ci] >= 0 && !uncond_node[n.child[ci]]) {
        uncond_node[n.child[ci]] = true;
        uncond_wl.push_back(n.child[ci]);
      }
    }
  }
  llvm::SmallVector<bool, lut::kMaxLutInputs> leaf_uncond(leaves.size(), false);
  for (size_t ni = 0; ni < nodes.size(); ++ni) {
    if (!uncond_node[ni]) continue;
    if (nodes[ni].kind == ConeKind::SliceLeaf) {
      for (const SliceRun& sr : nodes[ni].slice_runs) {
        leaf_uncond[sr.leaf_idx] = true;
      }
    } else if (nodes[ni].kind == ConeKind::RangeLeaf) {
      leaf_uncond[nodes[ni].leaf_idx] = true;
    }
  }
  for (size_t li_idx = 0; li_idx < leaves.size(); ++li_idx) {
    if (!leaf_uncond[li_idx] && !is_known_defined(leaves[li_idx].val, frozen_cache.known_defined)) {
      return std::nullopt;
    }
  }

  uint64_t total_combos = 1;
  for (const LutInput& in : leaves) {
    const uint64_t span = in.domain_size();
    if (span == 0 || span > max_combos || total_combos > max_combos / span) return std::nullopt;
    total_combos *= span;
  }

  LutTable tbl;
  tbl.root = root_inst;
  tbl.out_bits = out_bits;
  tbl.inputs = std::move(leaves);
  tbl.values.resize(static_cast<size_t>(total_combos));

  const size_t num_inputs = tbl.inputs.size();
  llvm::SmallVector<uint64_t, lut::kMaxLutInputs> spans(num_inputs, 1);
  llvm::SmallVector<uint64_t, lut::kMaxLutInputs> coord_idx(num_inputs, 0);
  llvm::SmallVector<uint64_t, lut::kMaxLutInputs> cur(num_inputs, 0);
  for (size_t i = 0; i < num_inputs; ++i) {
    spans[i] = tbl.inputs[i].domain_size();
    cur[i] = tbl.inputs[i].domain_val(0);
  }
  llvm::SmallVector<uint64_t, 64> vals(nodes.size(), 0);
  std::vector<ir::TargetWriteSummary::ConstWrite> load_preceding_writes;
  if (!const_overlay_writes.empty()) {
    for (size_t ni = 0; ni < nodes.size(); ++ni) {
      if (nodes[ni].kind == ConeKind::Load) {
        const auto* li = llvm::cast<llvm::LoadInst>(nodes[ni].val);
        nodes[ni].cw_begin = static_cast<uint32_t>(load_preceding_writes.size());
        if (target_writes.has_preceding_const_write(li)) {
          for (const auto& cw : const_overlay_writes) {
            if (target_writes.write_may_precede(cw.inst, li)) {
              load_preceding_writes.push_back(cw);
            }
          }
        }
        nodes[ni].cw_end = static_cast<uint32_t>(load_preceding_writes.size());
      }
    }
  }
  OverlayMap::ConstSpanCursor cursor;
  const uint64_t ptr_idx_mask = ir::low_mask_u64(ptr_idx_bits);
  const uint64_t out_mask = ir::low_mask_u64(out_bits);

  for (uint64_t flat = 0; flat < total_combos; ++flat) {
    for (size_t ni = 0; ni < nodes.size(); ++ni) {
      const ConeNode& n = nodes[ni];
      switch (n.kind) {
        case ConeKind::Const:
          vals[ni] = n.const_u64;
          break;
        case ConeKind::SliceLeaf: {
          uint64_t raw = n.const_bits;
          for (const SliceRun& sr : n.slice_runs) {
            const unsigned sub_sh = sr.src_lo - tbl.inputs[sr.leaf_idx].src_lo;
            const uint64_t sub_v = (cur[sr.leaf_idx] >> sub_sh) & ir::low_mask_u64(sr.width);
            raw |= (sub_v ^ sr.inv_mask) << sr.shift_in_val;
          }
          vals[ni] = raw & ir::low_mask_u64(n.bw);
          break;
        }
        case ConeKind::RangeLeaf:
          vals[ni] = cur[n.leaf_idx] & ir::low_mask_u64(n.bw);
          break;
        case ConeKind::BinOp: {
          auto r = ir::eval_binary_u64(n.opc, n.eval_flags, n.bw, vals[n.child[0]], vals[n.child[1]]);
          if (!r) return std::nullopt;
          vals[ni] = *r;
          break;
        }
        case ConeKind::Cast: {
          auto r = ir::eval_cast_u64(n.opc, n.eval_flags, n.src_bw, n.bw, vals[n.child[0]]);
          if (!r) return std::nullopt;
          vals[ni] = *r;
          break;
        }
        case ConeKind::ICmp: {
          const bool c = ir::eval_icmp_u64(n.icmp_pred, nodes[n.child[0]].bw, vals[n.child[0]], vals[n.child[1]]);
          vals[ni] = c ? 1u : 0u;
          break;
        }
        case ConeKind::Select:
          vals[ni] = (vals[n.child[0]] & 1u) ? vals[n.child[1]] : vals[n.child[2]];
          break;
        case ConeKind::ScalarIntrinsic:
          vals[ni] = ir::eval_fsh_u64(n.is_fshl, n.bw, vals[n.child[0]], vals[n.child[1]], vals[n.child[2]]);
          break;
        case ConeKind::GepDyn: {
          const uint64_t ext_idx = ir::sext_u64(vals[n.child[0]], nodes[n.child[0]].bw) & ptr_idx_mask;
          const VA va = ir::mask_va(n.gep_base + ext_idx * n.gep_stride, arch);
          vals[ni] = va;
          break;
        }
        case ConeKind::Load: {
          const uint64_t bytes = n.bw / 8;
          const VA va = ir::mask_va(vals[n.child[0]], arch);
          if (bytes > 1 && va > addr_max - (bytes - 1)) return std::nullopt;
          for (uint32_t cwi = n.cw_begin; cwi < n.cw_end; ++cwi) {
            const auto& cw = load_preceding_writes[cwi];
            if (target_writes.ranges_overlap(va, bytes, cw.va, cw.bytes)) {
              return std::nullopt;
            }
          }
          auto cval = overlay.read_const_uint_cached(va, bytes, cursor);
          if (!cval) return std::nullopt;
          vals[ni] = *cval & ir::low_mask_u64(n.bw);
          break;
        }
      }
    }
    tbl.values[static_cast<size_t>(flat)] = vals[root_node] & out_mask;

    if (flat + 1 < total_combos) {
      for (int i = static_cast<int>(num_inputs) - 1; i >= 0; --i) {
        const size_t ui = static_cast<size_t>(i);
        if (++coord_idx[ui] < spans[ui]) {
          cur[ui] = tbl.inputs[ui].domain_val(coord_idx[ui]);
          break;
        }
        coord_idx[ui] = 0;
        cur[ui] = tbl.inputs[ui].domain_val(0);
      }
    }
  }

  return tbl;
}

/// Emits `(freeze(val) >> src_lo)` truncated/zexted to `target_bits`.
/// Always freezes inputs not guaranteed defined so replacing a concrete constant-memory `LoadInst`
/// never introduces unfrozen `undef` into multi-use consumers or branches.
llvm::Value* emit_input_slice(llvm::IRBuilder<>& B, const LutInput& in, unsigned target_bits,
                              const llvm::Instruction* ctx_inst, const llvm::DominatorTree& dt,
                              FreezeCache& frozen_cache) {
  llvm::Value* v = get_or_freeze_input(B, in.val, ctx_inst, dt, frozen_cache);
  const unsigned src_bits = v->getType()->getIntegerBitWidth();
  if (in.src_lo > 0) {
    v = B.CreateLShr(v, llvm::ConstantInt::get(v->getType(), in.src_lo));
  }
  llvm::Type* slice_ty = B.getIntNTy(in.width);
  if (in.width < src_bits) {
    v = B.CreateTrunc(v, slice_ty);
  } else if (in.width > src_bits) {
    v = B.CreateZExt(v, slice_ty);
  }
  llvm::Type* dst_ty = B.getIntNTy(target_bits);
  const unsigned cur_bits = v->getType()->getIntegerBitWidth();
  if (cur_bits < target_bits) {
    v = B.CreateZExt(v, dst_ty);
  } else if (cur_bits > target_bits) {
    v = B.CreateTrunc(v, dst_ty);
  }
  return v;
}

lut::LutSpec to_lut_spec(const LutTable& tbl) {
  lut::LutSpec spec;
  spec.out_bits = tbl.out_bits;
  spec.inputs.reserve(tbl.inputs.size());
  for (const LutInput& in : tbl.inputs) {
    spec.inputs.push_back(in);
  }
  spec.values = tbl.values;
  return spec;
}

llvm::CmpInst::Predicate to_llvm_pred(lut::CmpPred p) {
  switch (p) {
    case lut::CmpPred::Eq:
      return llvm::CmpInst::ICMP_EQ;
    case lut::CmpPred::Ne:
      return llvm::CmpInst::ICMP_NE;
    case lut::CmpPred::ULt:
      return llvm::CmpInst::ICMP_ULT;
    case lut::CmpPred::ULe:
      return llvm::CmpInst::ICMP_ULE;
    case lut::CmpPred::UGt:
      return llvm::CmpInst::ICMP_UGT;
    case lut::CmpPred::UGe:
      return llvm::CmpInst::ICMP_UGE;
    case lut::CmpPred::SLt:
      return llvm::CmpInst::ICMP_SLT;
    case lut::CmpPred::SLe:
      return llvm::CmpInst::ICMP_SLE;
    case lut::CmpPred::SGt:
      return llvm::CmpInst::ICMP_SGT;
    case lut::CmpPred::SGe:
      return llvm::CmpInst::ICMP_SGE;
  }
  return llvm::CmpInst::ICMP_EQ;
}

/// Lowers an IR-agnostic `karyo::lut::Expr` to LLVM IR at `B`, freezing inputs via `emit_input_slice`.
llvm::Value* lower_lut_expr(const lut::Expr& expr, const LutTable& tbl, llvm::IRBuilder<>& B,
                            const llvm::DominatorTree& dt, FreezeCache& frozen_cache,
                            llvm::ArrayRef<llvm::Value*> override_inputs = {},
                            const llvm::Instruction* ctx_inst = nullptr) {
  if (expr.empty() || expr.root >= expr.nodes.size()) return nullptr;
  const llvm::Instruction* freeze_ctx = ctx_inst ? ctx_inst : tbl.root;
  llvm::SmallVector<llvm::Value*, 32> vals(expr.nodes.size(), nullptr);
  for (size_t i = 0; i < expr.nodes.size(); ++i) {
    const lut::ExprNode& n = expr.nodes[i];
    llvm::Type* ty = B.getIntNTy(n.bits);
    switch (n.kind) {
      case lut::ExprNode::Kind::Const:
        vals[i] = llvm::ConstantInt::get(ty, n.imm);
        break;
      case lut::ExprNode::Kind::Input: {
        const size_t idx = static_cast<size_t>(n.imm);
        if (idx < override_inputs.size() && override_inputs[idx] != nullptr) {
          llvm::Value* ov = override_inputs[idx];
          const unsigned cur_bits = ov->getType()->getIntegerBitWidth();
          if (cur_bits < n.bits) {
            vals[i] = B.CreateZExt(ov, ty);
          } else if (cur_bits > n.bits) {
            vals[i] = B.CreateTrunc(ov, ty);
          } else {
            vals[i] = ov;
          }
        } else {
          vals[i] = emit_input_slice(B, tbl.inputs[idx], n.bits, freeze_ctx, dt, frozen_cache);
        }
        break;
      }
      case lut::ExprNode::Kind::Add:
        vals[i] = B.CreateAdd(vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::Sub:
        vals[i] = B.CreateSub(vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::Mul:
        vals[i] = B.CreateMul(vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::Neg:
        vals[i] = B.CreateNeg(vals[n.a]);
        break;
      case lut::ExprNode::Kind::And:
        vals[i] = B.CreateAnd(vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::Or:
        vals[i] = B.CreateOr(vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::Xor:
        vals[i] = B.CreateXor(vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::Not:
        vals[i] = B.CreateNot(vals[n.a]);
        break;
      case lut::ExprNode::Kind::Shl:
        vals[i] = B.CreateShl(vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::LShr:
        vals[i] = B.CreateLShr(vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::ZExt:
        vals[i] = B.CreateZExt(vals[n.a], ty);
        break;
      case lut::ExprNode::Kind::Trunc:
        vals[i] = B.CreateTrunc(vals[n.a], ty);
        break;
      case lut::ExprNode::Kind::ICmp:
        vals[i] = B.CreateICmp(to_llvm_pred(n.pred), vals[n.a], vals[n.b]);
        break;
      case lut::ExprNode::Kind::Select:
        vals[i] = B.CreateSelect(vals[n.a], vals[n.b], vals[n.c]);
        break;
    }
  }
  return vals[expr.root];
}

/// Computes the union of bits of `v` actually demanded by all its transitive bit-movement users.
/// Any user with poison-generating flags (`nuw`/`nsw`/`exact`/`nneg`/`disjoint`) conservatively
/// demands all bits so changing upper bits cannot introduce poison.
uint64_t compute_demanded_bits_by_users(const llvm::Value* v, unsigned depth = 0) {
  if (!v || !v->getType()->isIntegerTy()) return ~uint64_t{0};
  const unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return ~uint64_t{0};
  const uint64_t full = low_mask(bw);
  if (depth > 8) return full;
  uint64_t union_dem = 0;
  for (const llvm::User* u : v->users()) {
    if (const auto* zext = llvm::dyn_cast<llvm::ZExtInst>(u)) {
      if (zext->hasNonNeg()) return full;
      union_dem |= compute_demanded_bits_by_users(zext, depth + 1) & full;
    } else if (const auto* sext = llvm::dyn_cast<llvm::SExtInst>(u)) {
      if (sext->getType()->getIntegerBitWidth() > 64) return full;
      const uint64_t udem = compute_demanded_bits_by_users(sext, depth + 1);
      union_dem |= udem & full;
      if ((udem & ~full) != 0) union_dem |= (uint64_t{1} << (bw - 1u));
    } else if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(u)) {
      if (ir::has_cast_poison_flags(*tr)) return full;
      const unsigned dbw = tr->getType()->getIntegerBitWidth();
      union_dem |= compute_demanded_bits_by_users(tr, depth + 1) & low_mask(dbw) & full;
    } else if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(u)) {
      union_dem |= compute_demanded_bits_by_users(fr, depth + 1) & full;
    } else if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(u)) {
      const unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::And) {
        const llvm::Value* other = (bo->getOperand(0) == v) ? bo->getOperand(1) : bo->getOperand(0);
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(other); ci && ci->getBitWidth() <= 64) {
          union_dem |= compute_demanded_bits_by_users(bo, depth + 1) & ci->getZExtValue() & full;
        } else {
          union_dem |= compute_demanded_bits_by_users(bo, depth + 1) & full;
        }
      } else if (opc == llvm::Instruction::Or) {
        if (const auto* pd = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo); pd && pd->isDisjoint()) return full;
        const llvm::Value* other = (bo->getOperand(0) == v) ? bo->getOperand(1) : bo->getOperand(0);
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(other); ci && ci->getBitWidth() <= 64) {
          union_dem |= compute_demanded_bits_by_users(bo, depth + 1) & ~ci->getZExtValue() & full;
        } else {
          union_dem |= compute_demanded_bits_by_users(bo, depth + 1) & full;
        }
      } else if (opc == llvm::Instruction::Xor) {
        union_dem |= compute_demanded_bits_by_users(bo, depth + 1) & full;
      } else if (opc == llvm::Instruction::Shl && bo->getOperand(0) == v) {
        if (const auto* ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(bo);
            ob && (ob->hasNoUnsignedWrap() || ob->hasNoSignedWrap())) {
          return full;
        }
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); ci && ci->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(ci->getZExtValue());
          const uint64_t udem = compute_demanded_bits_by_users(bo, depth + 1);
          union_dem |= ((amt < 64) ? (udem >> amt) : 0) & full;
        } else {
          return full;
        }
      } else if (opc == llvm::Instruction::LShr && bo->getOperand(0) == v) {
        if (const auto* pe = llvm::dyn_cast<llvm::PossiblyExactOperator>(bo); pe && pe->isExact()) return full;
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); ci && ci->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(ci->getZExtValue());
          const uint64_t udem = compute_demanded_bits_by_users(bo, depth + 1);
          union_dem |= ((amt < 64) ? (udem << amt) : 0) & full;
        } else {
          return full;
        }
      } else if (opc == llvm::Instruction::AShr && bo->getOperand(0) == v) {
        if (const auto* pe = llvm::dyn_cast<llvm::PossiblyExactOperator>(bo); pe && pe->isExact()) return full;
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); ci && ci->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(ci->getZExtValue());
          const uint64_t udem = compute_demanded_bits_by_users(bo, depth + 1);
          uint64_t d = ((amt < 64) ? (udem << amt) : 0) & full;
          if ((udem & ~low_mask(bw - amt)) != 0) d |= (uint64_t{1} << (bw - 1u));
          union_dem |= d;
        } else {
          return full;
        }
      } else {
        return full;
      }
    } else if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u)) {
      const auto iid = ii->getIntrinsicID();
      if ((iid == llvm::Intrinsic::fshl || iid == llvm::Intrinsic::fshr) &&
          (ii->getArgOperand(0) == v || ii->getArgOperand(1) == v) && ii->getArgOperand(2) != v) {
        if (const auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(2));
            amt_ci && amt_ci->getValue().getActiveBits() <= 32) {
          const unsigned s = static_cast<unsigned>(amt_ci->getZExtValue()) % bw;
          const uint64_t udem = compute_demanded_bits_by_users(ii, depth + 1) & full;
          const auto [d0, d1] = fsh_demanded_bits(iid == llvm::Intrinsic::fshl, bw, s, udem);
          if (ii->getArgOperand(0) == v) union_dem |= d0;
          if (ii->getArgOperand(1) == v) union_dem |= d1;
        } else {
          return full;
        }
      } else {
        return full;
      }
    } else {
      return full;
    }
    if (union_dem == full) return full;
  }
  return union_dem;
}

llvm::Value* synthesize_lut(const LutTable& tbl, llvm::IRBuilder<>& B, const llvm::DominatorTree& dt,
                            FreezeCache& frozen_cache, uint64_t demanded_mask = ~uint64_t{0}) {
  const lut::LutSpec spec = to_lut_spec(tbl);
  auto expr = lut::synthesize_masked(spec, demanded_mask);
  if (!expr) return nullptr;
  return lower_lut_expr(*expr, tbl, B, dt, frozen_cache);
}

/// Attempts Myhill-Nerode permuted state-chain collapse when an unfolded LUT `cons_tbl` takes an
/// unfolded table load `prod_li` as one of its inputs: partitions `prod_li` into behavioral
/// equivalence classes (2..4 classes) and synthesizes both producer-class and reduced consumer.
llvm::Value* try_synthesize_state_chain(const LutTable& cons_tbl,
                                        const llvm::DenseMap<const llvm::LoadInst*, LutTable>& unfolded_tables,
                                        llvm::IRBuilder<>& B, const llvm::DominatorTree& dt, FreezeCache& frozen_cache,
                                        uint64_t demanded_mask) {
  if (cons_tbl.inputs.size() < 2) return nullptr;
  const lut::LutSpec cons_spec = to_lut_spec(cons_tbl);

  for (size_t ax = 0; ax < cons_tbl.inputs.size(); ++ax) {
    const LutInput& in = cons_tbl.inputs[ax];
    llvm::Value* base_v = in.val;
    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(base_v)) base_v = fr->getOperand(0);
    auto* prod_li = llvm::dyn_cast<llvm::LoadInst>(base_v);
    if (!prod_li) continue;
    auto pit = unfolded_tables.find(prod_li);
    if (pit == unfolded_tables.end()) continue;
    const LutTable& prod_tbl = pit->second;

    // Verify all inputs of `prod_tbl` dominate `cons_tbl.root`.
    bool prod_dom = true;
    for (const LutInput& pin : prod_tbl.inputs) {
      if (!dominates_inst(pin.val, cons_tbl.root, dt)) {
        prod_dom = false;
        break;
      }
    }
    if (!prod_dom) continue;

    const lut::StatePartition part = lut::partition_state_axis(cons_spec, ax);
    if (part.num_classes < 2 || part.num_classes > 4) continue;

    // Map every concrete output value of `prod_tbl` (sliced the same way `in` slices `prod_li`)
    // into its Myhill-Nerode class id `0..part.num_classes-1`.
    const lut::LutDomain& cons_dom = cons_spec.inputs[ax];
    const uint64_t dom_sz = cons_dom.domain_size();
    const unsigned class_bits = std::max(1u, static_cast<unsigned>(std::bit_width(part.num_classes - 1u)));

    lut::LutSpec mapped_prod = to_lut_spec(prod_tbl);
    mapped_prod.out_bits = class_bits;
    bool all_mapped = true;
    for (uint64_t& pv : mapped_prod.values) {
      const uint64_t sliced = (in.src_lo < 64) ? ((pv >> in.src_lo) & low_mask(in.width)) : 0;
      uint64_t didx = dom_sz;
      if (cons_dom.sparse_vals.empty()) {
        if (cons_dom.is_full_slice) {
          if (sliced < dom_sz) didx = sliced;
        } else if (sliced >= cons_dom.min_val && sliced <= cons_dom.max_val) {
          didx = sliced - cons_dom.min_val;
        }
      } else {
        auto it = std::lower_bound(cons_dom.sparse_vals.begin(), cons_dom.sparse_vals.end(), sliced);
        if (it != cons_dom.sparse_vals.end() && *it == sliced) {
          didx = static_cast<uint64_t>(it - cons_dom.sparse_vals.begin());
        }
      }
      if (didx >= dom_sz) {
        all_mapped = false;
        break;
      }
      pv = part.idx_to_class[static_cast<size_t>(didx)];
    }
    if (!all_mapped) continue;

    const lut::LutSpec proj_cons = lut::project_state_axis(cons_spec, ax, part);
    auto prod_expr = lut::synthesize(mapped_prod);
    if (!prod_expr) continue;
    auto cons_expr = lut::synthesize_masked(proj_cons, demanded_mask);
    if (!cons_expr) continue;

    llvm::Value* clean_state = lower_lut_expr(*prod_expr, prod_tbl, B, dt, frozen_cache, {}, cons_tbl.root);
    if (!clean_state) continue;
    llvm::SmallVector<llvm::Value*, lut::kMaxLutInputs> overrides(cons_tbl.inputs.size(), nullptr);
    overrides[ax] = clean_state;
    return lower_lut_expr(*cons_expr, cons_tbl, B, dt, frozen_cache, overrides, cons_tbl.root);
  }
  return nullptr;
}

/// Folds direct pure bit-movement users of `li` whose bit-origins are 100% constant (e.g.
/// `(%load << 8) & 0xFFF000` or `%load & -16` when every entry of `li` fits in `0..15`).
template <typename OnReplace>
uint32_t fold_const_known_bit_users(llvm::LoadInst* li, BitOriginTracker& tracker,
                                    llvm::SmallVectorImpl<llvm::WeakTrackingVH>& erased, OnReplace&& on_replace) {
  uint32_t folded = 0;
  llvm::SmallVector<llvm::Instruction*, 16> wl;
  llvm::SmallPtrSet<llvm::Instruction*, 32> seen;
  for (llvm::User* u : li->users()) {
    if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
      if (seen.insert(ui).second) wl.push_back(ui);
    }
  }
  while (!wl.empty()) {
    llvm::Instruction* cur = wl.pop_back_val();
    if (cur->use_empty() || !cur->getType()->isIntegerTy()) continue;
    const unsigned bw = cur->getType()->getIntegerBitWidth();
    if (bw == 0 || bw > 64) continue;
    const bool is_bit_op =
        llvm::isa<llvm::ZExtInst>(cur) || llvm::isa<llvm::SExtInst>(cur) || llvm::isa<llvm::TruncInst>(cur) ||
        llvm::isa<llvm::FreezeInst>(cur) ||
        (llvm::isa<llvm::BinaryOperator>(cur) &&
         (cur->getOpcode() == llvm::Instruction::And || cur->getOpcode() == llvm::Instruction::Or ||
          cur->getOpcode() == llvm::Instruction::Xor || cur->getOpcode() == llvm::Instruction::Shl ||
          cur->getOpcode() == llvm::Instruction::LShr || cur->getOpcode() == llvm::Instruction::AShr));
    if (!is_bit_op) continue;
    const BitVector64& bv = tracker.of(cur);
    uint64_t cval = 0;
    bool all_const = true;
    for (unsigned pos = 0; pos < bw; ++pos) {
      if (!bv[pos].is_const()) {
        all_const = false;
        break;
      }
      if (bv[pos].bit_idx != 0) cval |= (uint64_t{1} << pos);
    }
    if (all_const) {
      on_replace(cur);
      tracker.invalidate_users(cur);
      cur->replaceAllUsesWith(llvm::ConstantInt::get(cur->getType(), cval));
      erased.push_back(cur);
      ++folded;
      continue;
    }
    for (llvm::User* nu : cur->users()) {
      if (auto* nui = llvm::dyn_cast<llvm::Instruction>(nu)) {
        if (seen.insert(nui).second) wl.push_back(nui);
      }
    }
  }
  return folded;
}

}  // namespace

uint32_t fold_luts(llvm::Module& mod, Arch arch, const OverlayMap* overlay, uint32_t max_combos,
                   const llvm::DenseSet<const llvm::LoadInst*>* demand_loads, bool trust_const) {
  using namespace fold_luts_detail;
  if (!mod.getDataLayout().isLittleEndian() || max_combos == 0) return 0;
  const llvm::DataLayout& dl = mod.getDataLayout();
  uint32_t total_folded = 0;

  for (llvm::Function& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;
    llvm::DominatorTree dt(F);

    // Maintain one canonical `FreezeCache` per function (reusing existing dominating `freeze`
    // instructions across rounds and repeated calls so `freeze(%arg)` never duplicates).
    // Only pre-register a `freeze` if it sits immediately in the prologue / right after its def
    // before any real consumer so it strictly dominates every use of `op`.
    FreezeCache frozen_cache;
    auto is_prologue_entry_freeze = [](const llvm::FreezeInst* fr, const llvm::BasicBlock& entry) -> bool {
      for (const llvm::Instruction& prev : entry) {
        if (&prev == fr) return true;
        if (!llvm::isa<llvm::PHINode>(&prev) && !llvm::isa<llvm::AllocaInst>(&prev) &&
            !llvm::isa<llvm::DbgInfoIntrinsic>(&prev) && !llvm::isa<llvm::FreezeInst>(&prev)) {
          return false;
        }
      }
      return false;
    };
    auto is_immediate_def_freeze = [](const llvm::FreezeInst* fr, const llvm::Instruction* op_i) -> bool {
      if (op_i->getParent() != fr->getParent()) return false;
      for (auto it = std::next(op_i->getIterator()), end = op_i->getParent()->end(); it != end; ++it) {
        if (&*it == fr) return true;
        if (!llvm::isa<llvm::PHINode>(&*it) && !llvm::isa<llvm::DbgInfoIntrinsic>(&*it) &&
            !llvm::isa<llvm::FreezeInst>(&*it)) {
          return false;
        }
      }
      return false;
    };
    for (llvm::BasicBlock& BB : F) {
      if (!dt.isReachableFromEntry(&BB)) continue;
      for (llvm::Instruction& I : BB) {
        if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(&I)) {
          llvm::Value* op = fr->getOperand(0);
          if (llvm::isa<llvm::Argument>(op) && &BB == &F.getEntryBlock() && is_prologue_entry_freeze(fr, BB)) {
            frozen_cache.frozen.try_emplace(op, fr);
            frozen_cache.known_defined.insert(fr);
          } else if (auto* op_i = llvm::dyn_cast<llvm::Instruction>(op); op_i && !llvm::isa<llvm::LoadInst>(op_i) &&
                                                                         !llvm::isa<llvm::ICmpInst>(op_i) &&
                                                                         is_immediate_def_freeze(fr, op_i)) {
            frozen_cache.frozen.try_emplace(op, fr);
            frozen_cache.known_defined.insert(fr);
          }
        }
      }
    }

    llvm::DenseMap<const llvm::LoadInst*, LutTable> unfolded_tables;
    llvm::DenseMap<const llvm::LoadInst*, lut::LutKnownBits> unfolded_known_bits;
    llvm::DenseMap<const llvm::LoadInst*, uint64_t> prev_user_dem;
    llvm::DenseSet<const llvm::LoadInst*> dirty_loads;
    bool all_loads_dirty = true;

    for (unsigned round = 0; round < kMaxFixpointRounds; ++round) {
      uint32_t round_folded = 0;
      uint32_t cmp_folded = 0;
      llvm::DenseSet<const llvm::LoadInst*> next_dirty_loads;
      bool next_all_dirty = false;
      BitOriginTracker tracker(&dl, &frozen_cache);

      if (overlay) {
        const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch);
        std::vector<ir::TargetWriteSummary::ConstWrite> const_overlay_writes;
        for (const auto& cw : target_writes.const_writes) {
          if (overlay->has_any_constant_overlap(cw.va, cw.bytes, arch)) {
            const_overlay_writes.push_back(cw);
          }
        }

        std::vector<llvm::WeakTrackingVH> load_vhs;
        llvm::SmallPtrSet<const llvm::LoadInst*, 32> live_loads;
        llvm::ReversePostOrderTraversal<llvm::Function*> rpot(&F);
        for (llvm::BasicBlock* BB : rpot) {
          if (!dt.isReachableFromEntry(BB)) continue;
          for (llvm::Instruction& I : *BB) {
            auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
            if (!li || li->isVolatile() || li->isAtomic() || li->getPointerAddressSpace() != kTargetAS) continue;
            if (demand_loads && !demand_loads->contains(li)) continue;
            auto* ity = llvm::dyn_cast<llvm::IntegerType>(li->getType());
            if (!ity) continue;
            const unsigned bw = ity->getBitWidth();
            if (bw != 8 && bw != 16 && bw != 32 && bw != 64) continue;
            if (!trust_const && target_writes.has_preceding_unknown_write(li, /*for_const_overlay=*/true)) continue;
            load_vhs.push_back(li);
            live_loads.insert(li);
          }
        }

        if (all_loads_dirty) {
          unfolded_tables.clear();
          unfolded_known_bits.clear();
          prev_user_dem.clear();
          dirty_loads.clear();
        } else {
          llvm::SmallVector<const llvm::LoadInst*, 16> to_drop;
          for (const auto& kv : unfolded_tables) {
            if (!live_loads.contains(kv.first) || dirty_loads.contains(kv.first)) {
              to_drop.push_back(kv.first);
            }
          }
          for (const llvm::LoadInst* k : to_drop) {
            unfolded_tables.erase(k);
            unfolded_known_bits.erase(k);
            prev_user_dem.erase(k);
          }
          to_drop.clear();
          for (const auto& kv : unfolded_known_bits) {
            if (!live_loads.contains(kv.first) || dirty_loads.contains(kv.first)) {
              to_drop.push_back(kv.first);
            }
          }
          for (const llvm::LoadInst* k : to_drop) {
            unfolded_known_bits.erase(k);
            prev_user_dem.erase(k);
          }
          to_drop.clear();
          for (const auto& kv : prev_user_dem) {
            if (!live_loads.contains(kv.first) || dirty_loads.contains(kv.first)) {
              to_drop.push_back(kv.first);
            }
          }
          for (const llvm::LoadInst* k : to_drop) {
            prev_user_dem.erase(k);
          }
          for (llvm::WeakTrackingVH& vh : load_vhs) {
            auto* li = llvm::dyn_cast_or_null<llvm::LoadInst>(static_cast<llvm::Value*>(vh));
            if (!li) continue;
            auto pdit = prev_user_dem.find(li);
            if (pdit == prev_user_dem.end()) continue;
            const uint64_t user_dem = compute_demanded_bits_by_users(li);
            if (pdit->second != user_dem) {
              unfolded_tables.erase(li);
              unfolded_known_bits.erase(li);
              prev_user_dem.erase(pdit);
              dirty_loads.insert(li);
            }
          }
          for (const auto& kv : unfolded_known_bits) {
            tracker.set_known_bits_initial(kv.first, kv.second);
          }
        }

        llvm::DenseMap<const llvm::Value*, CachedFiniteTarget> finite_target_cache;
        uint32_t rewrite_epoch = 0;
        llvm::SmallPtrSet<const llvm::LoadInst*, 32> visited_this_round;
        llvm::SmallVector<const llvm::Value*, 64> dirty_wl;
        llvm::DenseSet<const llvm::Value*> dirty_seen;
        constexpr size_t kMaxDirtyVisit = 512;

        auto mark_forward_dirty_on_rewrite = [&](const llvm::Value* root_val) {
          if (next_all_dirty || !root_val) return;
          dirty_wl.clear();
          dirty_seen.clear();
          dirty_seen.insert(root_val);
          dirty_wl.push_back(root_val);
          while (!dirty_wl.empty()) {
            const llvm::Value* cur = dirty_wl.pop_back_val();
            if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(cur)) {
              next_dirty_loads.insert(li);
            }
            for (const llvm::User* u : cur->users()) {
              const auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
              if (!ui) continue;
              if (llvm::isa<llvm::BranchInst>(ui) || llvm::isa<llvm::SwitchInst>(ui) ||
                  llvm::isa<llvm::StoreInst>(ui)) {
                next_all_dirty = true;
                next_dirty_loads.clear();
                return;
              }
              if (dirty_seen.insert(ui).second) {
                if (dirty_seen.size() >= kMaxDirtyVisit) {
                  next_all_dirty = true;
                  next_dirty_loads.clear();
                  return;
                }
                dirty_wl.push_back(ui);
              }
            }
          }
        };

        auto mark_downstream_loads_dirty = [&](const llvm::LoadInst* src_li) {
          if (next_all_dirty || !src_li) return;
          dirty_wl.clear();
          dirty_seen.clear();
          dirty_seen.insert(src_li);
          dirty_wl.push_back(src_li);
          while (!dirty_wl.empty()) {
            const llvm::Value* cur = dirty_wl.pop_back_val();
            if (cur != src_li) {
              if (const auto* dli = llvm::dyn_cast<llvm::LoadInst>(cur)) {
                if (round > 0 || visited_this_round.contains(dli)) {
                  next_dirty_loads.insert(dli);
                }
              }
            }
            for (const llvm::User* u : cur->users()) {
              const auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
              if (ui && dirty_seen.insert(ui).second) {
                if (dirty_seen.size() >= kMaxDirtyVisit) {
                  next_all_dirty = true;
                  next_dirty_loads.clear();
                  return;
                }
                dirty_wl.push_back(ui);
              }
            }
          }
        };

        // Analyze `root` as a single bounded LUT cone using hierarchical cut-based synthesis:
        // 1. `CutMode::Shallow`: cut both unfolded inner LUT loads and multi-operand/select leaves
        //    so earlier stages stay minimal-fanin and state-chain fusion sees direct producer loads.
        // 2. `CutMode::ThroughUnfoldedLoads`: walk through unfolded permutation inner loads while
        //    still preserving multi-operand word-level arithmetic (e.g. `add i64 %a, %b`) as atomic
        //    slice leaves rather than splitting them into low-bit modulo wraparound.
        // 3. `CutMode::Deep`: expand multi-operand/select leaves when correlations require it, and
        //    only expand shifted arithmetic high-slices (`r.src_lo > 0`) when earlier tiers failed
        //    to map any table.
        auto try_synthesize_root = [&](llvm::Instruction* root, llvm::IRBuilder<>& B, uint64_t dem_mask,
                                       std::optional<LutTable>& out_best) -> llvm::Value* {
          bool took_unfolded_load_cut = false;
          bool took_multivar_cut = false;
          bool took_hi_slice_cut = false;
          auto tbl = analyze_lut_cone(root, arch, *overlay, target_writes, const_overlay_writes, dl, dt, tracker,
                                      frozen_cache, finite_target_cache, rewrite_epoch, max_combos, CutMode::Shallow,
                                      /*expand_hi_slices=*/false, &took_unfolded_load_cut, &took_multivar_cut,
                                      &took_hi_slice_cut, &unfolded_tables, trust_const);
          if (tbl) {
            if (llvm::Value* rep = synthesize_lut(*tbl, B, dt, frozen_cache, dem_mask)) {
              return rep;
            }
          }
          if (took_unfolded_load_cut) {
            auto mid_tbl = analyze_lut_cone(root, arch, *overlay, target_writes, const_overlay_writes, dl, dt, tracker,
                                            frozen_cache, finite_target_cache, rewrite_epoch, max_combos,
                                            CutMode::ThroughUnfoldedLoads, /*expand_hi_slices=*/false, nullptr,
                                            &took_multivar_cut, &took_hi_slice_cut, &unfolded_tables, trust_const);
            if (mid_tbl) {
              if (llvm::Value* rep = synthesize_lut(*mid_tbl, B, dt, frozen_cache, dem_mask)) {
                return rep;
              }
              if (!tbl) tbl = std::move(mid_tbl);
            }
          }
          if (took_multivar_cut) {
            auto deep_tbl = analyze_lut_cone(root, arch, *overlay, target_writes, const_overlay_writes, dl, dt, tracker,
                                             frozen_cache, finite_target_cache, rewrite_epoch, max_combos,
                                             CutMode::Deep, /*expand_hi_slices=*/false, nullptr, nullptr,
                                             &took_hi_slice_cut, &unfolded_tables, trust_const);
            if (deep_tbl) {
              if (llvm::Value* rep = synthesize_lut(*deep_tbl, B, dt, frozen_cache, dem_mask)) {
                return rep;
              }
              if (!tbl) tbl = std::move(deep_tbl);
            }
          }
          if (!tbl && took_hi_slice_cut) {
            auto hi_tbl =
                analyze_lut_cone(root, arch, *overlay, target_writes, const_overlay_writes, dl, dt, tracker,
                                 frozen_cache, finite_target_cache, rewrite_epoch, max_combos, CutMode::Deep,
                                 /*expand_hi_slices=*/true, nullptr, nullptr, nullptr, &unfolded_tables, trust_const);
            if (hi_tbl) {
              if (llvm::Value* rep = synthesize_lut(*hi_tbl, B, dt, frozen_cache, dem_mask)) {
                return rep;
              }
              tbl = std::move(hi_tbl);
            }
          }
          if (tbl) out_best = std::move(*tbl);
          return nullptr;
        };

        auto replace_and_drop_freezes = [&](llvm::Instruction* orig, llvm::Value* rep,
                                            llvm::SmallVectorImpl<llvm::WeakTrackingVH>& dead) {
          mark_forward_dirty_on_rewrite(orig);
          finite_target_cache.erase(orig);
          ++rewrite_epoch;
          frozen_cache.frozen.erase(orig);
          frozen_cache.known_defined.erase(orig);
          frozen_cache.known_defined.insert(rep);
          tracker.invalidate_users(orig);
          orig->replaceAllUsesWith(rep);
          llvm::SmallVector<llvm::FreezeInst*, 4> redundant_freezes;
          for (llvm::User* u : rep->users()) {
            if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(u)) redundant_freezes.push_back(fr);
          }
          for (llvm::FreezeInst* fr : redundant_freezes) {
            mark_forward_dirty_on_rewrite(fr);
            finite_target_cache.erase(fr);
            ++rewrite_epoch;
            frozen_cache.known_defined.erase(fr);
            tracker.invalidate_users(fr);
            fr->replaceAllUsesWith(rep);
            dead.push_back(fr);
          }
        };

        auto on_known_bit_replace = [&](llvm::Instruction* cur) {
          mark_forward_dirty_on_rewrite(cur);
          finite_target_cache.erase(cur);
          ++rewrite_epoch;
        };

        llvm::SmallVector<llvm::WeakTrackingVH, 32> erased;

        // Forward RPO pass: fold earlier stages first so downstream carry stages see clean
        // `add`-defined 1-bit carries instead of over-inlining across stage boundaries.
        for (llvm::WeakTrackingVH& vh : load_vhs) {
          auto* li = llvm::dyn_cast_or_null<llvm::LoadInst>(static_cast<llvm::Value*>(vh));
          if (!li || li->use_empty()) continue;
          visited_this_round.insert(li);
          const bool skip_analysis = !all_loads_dirty && !dirty_loads.contains(li) && prev_user_dem.contains(li);
          if (skip_analysis) {
            if (unfolded_known_bits.contains(li)) {
              round_folded += fold_const_known_bit_users(li, tracker, erased, on_known_bit_replace);
            }
            continue;
          }
          const uint64_t user_dem = compute_demanded_bits_by_users(li);
          llvm::IRBuilder<> B(li);
          std::optional<LutTable> best_tbl;
          llvm::Value* rep = try_synthesize_root(li, B, user_dem, best_tbl);
          if (!rep && best_tbl) {
            rep = try_synthesize_state_chain(*best_tbl, unfolded_tables, B, dt, frozen_cache, user_dem);
          }
          if (!rep) {
            prev_user_dem[li] = user_dem;
            if (best_tbl) {
              const lut::LutKnownBits kb = lut::analyze_known_bits(best_tbl->values, best_tbl->out_bits);
              if (kb.known_zero != 0 || kb.known_one != 0) {
                unfolded_known_bits[li] = kb;
                tracker.set_known_bits(li, kb);
                round_folded += fold_const_known_bit_users(li, tracker, erased, on_known_bit_replace);
              } else {
                unfolded_known_bits.erase(li);
                tracker.erase_known_bits(li);
              }
              unfolded_tables.insert_or_assign(li, std::move(*best_tbl));
              mark_downstream_loads_dirty(li);
            } else {
              unfolded_tables.erase(li);
              unfolded_known_bits.erase(li);
              tracker.erase_known_bits(li);
            }
            continue;
          }
          unfolded_tables.erase(li);
          unfolded_known_bits.erase(li);
          prev_user_dem.erase(li);
          tracker.erase_known_bits(li);
          replace_and_drop_freezes(li, rep, erased);
          erased.push_back(li);
          ++round_folded;
        }

        // Fold `ICmpInst` consumers of unfolded permuted S-box loads (e.g. `icmp eq (%sbox & 31), 16`
        // collapsing directly to a clean comparison without needing to invert the bijective S-box).
        if (!unfolded_tables.empty()) {
          std::vector<llvm::ICmpInst*> cmp_cands;
          llvm::SmallPtrSet<llvm::ICmpInst*, 32> seen_cmps;
          for (llvm::WeakTrackingVH& vh : load_vhs) {
            auto* li = llvm::dyn_cast_or_null<llvm::LoadInst>(static_cast<llvm::Value*>(vh));
            if (!li || !unfolded_tables.contains(li) || li->use_empty()) continue;
            llvm::SmallVector<std::pair<llvm::Instruction*, unsigned>, 16> wl;
            llvm::SmallPtrSet<llvm::Instruction*, 32> seen_u;
            for (llvm::User* u : li->users()) {
              if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && seen_u.insert(ui).second) {
                wl.push_back({ui, 0});
              }
            }
            while (!wl.empty()) {
              auto [cur, d] = wl.pop_back_val();
              if (!dt.isReachableFromEntry(cur->getParent()) || cur->use_empty()) continue;
              if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur)) {
                if (seen_cmps.insert(ic).second) cmp_cands.push_back(ic);
                continue;
              }
              if (d >= 6) continue;
              const bool walk_fwd =
                  llvm::isa<llvm::CastInst>(cur) || llvm::isa<llvm::FreezeInst>(cur) ||
                  llvm::isa<llvm::SelectInst>(cur) ||
                  (llvm::isa<llvm::BinaryOperator>(cur) &&
                   (cur->getOpcode() == llvm::Instruction::And || cur->getOpcode() == llvm::Instruction::Or ||
                    cur->getOpcode() == llvm::Instruction::Xor || cur->getOpcode() == llvm::Instruction::Shl ||
                    cur->getOpcode() == llvm::Instruction::LShr || cur->getOpcode() == llvm::Instruction::AShr ||
                    cur->getOpcode() == llvm::Instruction::Add || cur->getOpcode() == llvm::Instruction::Sub)) ||
                  (llvm::isa<llvm::IntrinsicInst>(cur) &&
                   (llvm::cast<llvm::IntrinsicInst>(cur)->getIntrinsicID() == llvm::Intrinsic::fshl ||
                    llvm::cast<llvm::IntrinsicInst>(cur)->getIntrinsicID() == llvm::Intrinsic::fshr));
              if (!walk_fwd) continue;
              for (llvm::User* nu : cur->users()) {
                if (auto* nui = llvm::dyn_cast<llvm::Instruction>(nu); nui && seen_u.insert(nui).second) {
                  wl.push_back({nui, d + 1});
                }
              }
            }
          }

          for (llvm::ICmpInst* ic : cmp_cands) {
            if (ic->use_empty()) continue;
            llvm::IRBuilder<> B(ic);
            std::optional<LutTable> best_tbl;
            llvm::Value* rep = try_synthesize_root(ic, B, /*dem_mask=*/1, best_tbl);
            if (!rep && best_tbl) {
              rep = try_synthesize_state_chain(*best_tbl, unfolded_tables, B, dt, frozen_cache, /*demanded_mask=*/1);
            }
            if (!rep) continue;

            replace_and_drop_freezes(ic, rep, erased);
            erased.push_back(ic);
            ++cmp_folded;
            ++round_folded;
          }
        }

        finite_target_cache.clear();
        for (llvm::WeakTrackingVH& vh : erased) {
          if (auto* li = llvm::dyn_cast_or_null<llvm::Instruction>(static_cast<llvm::Value*>(vh))) {
            llvm::RecursivelyDeleteTriviallyDeadInstructions(li);
          }
        }
      }

      // Reset `tracker` after load/bitwise rewrites so lane & comparison fusion see synthesized ops cleanly.
      uint32_t fusion_folded = fuse_bit_parallel_ops(F, dt, frozen_cache);
      tracker.clear();
      fusion_folded += fuse_digit_lanes(F, dt, tracker, frozen_cache);
      tracker.clear();
      fusion_folded += collapse_slice_reductions(F, dt, tracker, frozen_cache);
      tracker.clear();
      fusion_folded += fuse_digit_equalities(F, dt, tracker, frozen_cache);
      round_folded += fusion_folded;

      total_folded += round_folded;
      if (round_folded == 0) break;
      if (overlay) {
        if (cmp_folded > 0 || fusion_folded > 0 || next_all_dirty) {
          all_loads_dirty = true;
          dirty_loads.clear();
        } else {
          all_loads_dirty = false;
          dirty_loads = std::move(next_dirty_loads);
        }
      }
    }
  }

  return total_folded;
}

}  // namespace karyo::passes
