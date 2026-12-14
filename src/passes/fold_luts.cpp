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
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo::passes {

namespace {

constexpr unsigned kMaxOriginDepth = 64;
constexpr unsigned kMaxFixpointRounds = 16;

struct FreezeCache {
  llvm::DenseMap<llvm::Value*, llvm::WeakTrackingVH> frozen;
  llvm::SmallPtrSet<const llvm::Value*, 32> known_defined;
};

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

bool is_known_defined(const llvm::Value* v, llvm::SmallPtrSetImpl<const llvm::Value*>& known_defined,
                      unsigned depth = 0);

/// Origin of a single bit: bit `bit_idx` of SSA value `base` (optionally inverted), or constant bit
/// `bit_idx` (0/1) when `base == nullptr`.
struct BitOrigin {
  const llvm::Value* base = nullptr;
  unsigned bit_idx = 0;
  bool inverted = false;

  bool is_const() const { return base == nullptr; }
  bool operator==(const BitOrigin&) const = default;
};

using BitVector64 = std::array<BitOrigin, 64>;

/// Read-only bit-origin tracker across pure integer bit-movement ops (`ConstantInt`, `Trunc`,
/// `ZExt`, `And`, `Or`, disjoint `Add`, constant `Shl`/`LShr`). Never mutates IR or creates PHIs.
class BitOriginTracker {
 public:
  explicit BitOriginTracker(const llvm::DataLayout* dl = nullptr, const FreezeCache* frozen_cache = nullptr)
      : dl_(dl), frozen_cache_(frozen_cache) {}
  void clear_memo() {
    memo_.clear();
    known_defined_.clear();
  }
  void clear() {
    memo_.clear();
    known_defined_.clear();
    known_bits_.clear();
  }
  void set_known_bits(const llvm::Value* v, const lut::LutKnownBits& kb) {
    known_bits_[v] = kb;
    memo_.clear();
  }
  void erase_known_bits(const llvm::Value* v) { known_bits_.erase(v); }

  BitVector64 of(const llvm::Value* v, unsigned depth = 0, bool* hit_limit = nullptr) {
    if (!v || !v->getType()->isIntegerTy()) return {};
    const unsigned full = v->getType()->getIntegerBitWidth();
    if (full == 0 || full > 64) return opaque(v);
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      BitVector64 out{};
      const uint64_t val = ci->getZExtValue();
      for (unsigned i = 0; i < full; ++i) {
        out[i] = {nullptr, static_cast<unsigned>((val >> i) & 1u)};
      }
      return out;
    }
    if (auto it = memo_.find(v); it != memo_.end()) return it->second;
    if (depth > kMaxOriginDepth || !visiting_.insert(v).second) {
      if (hit_limit) *hit_limit = true;
      return opaque(v);
    }
    bool child_limited = false;
    BitVector64 res = compute(v, depth, child_limited);
    visiting_.erase(v);
    if (child_limited) {
      if (hit_limit) *hit_limit = true;
    } else {
      memo_.try_emplace(v, res);
    }
    return res;
  }

 private:
  BitVector64 opaque(const llvm::Value* v) const {
    BitVector64 out{};
    if (!v || !v->getType()->isIntegerTy()) return out;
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
      return out;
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
    return out;
  }

  BitVector64 compute(const llvm::Value* v, unsigned depth, bool& child_limited) {
    BitVector64 out{};
    if (!v || !v->getType()->isIntegerTy()) return out;
    const unsigned full = v->getType()->getIntegerBitWidth();
    if (full == 0 || full > 64) return opaque(v);

    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
      return opaque(v);
    }

    const auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (!inst) return opaque(v);

    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
      if (is_known_defined(fr->getOperand(0), known_defined_) || is_canonical_entry_arg_freeze(fr, frozen_cache_)) {
        return of(fr->getOperand(0), depth + 1, &child_limited);
      }
      return opaque(v);
    }

    if (llvm::isa<llvm::TruncInst>(inst) || llvm::isa<llvm::ZExtInst>(inst)) {
      const llvm::Value* src_v = inst->getOperand(0);
      if (!src_v->getType()->isIntegerTy() || src_v->getType()->getIntegerBitWidth() > 64) return opaque(v);
      const BitVector64 src = of(src_v, depth + 1, &child_limited);
      for (unsigned i = 0; i < full; ++i) {
        out[i] = src[i];
      }
      return out;
    }

    if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
      const auto iid = ii->getIntrinsicID();
      if (iid == llvm::Intrinsic::fshl || iid == llvm::Intrinsic::fshr) {
        const auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(2));
        if (amt_ci && amt_ci->getValue().getActiveBits() <= 32) {
          const unsigned s = static_cast<unsigned>(amt_ci->getZExtValue()) % full;
          const BitVector64 a = of(ii->getArgOperand(0), depth + 1, &child_limited);
          const BitVector64 b = of(ii->getArgOperand(1), depth + 1, &child_limited);
          for (unsigned i = 0; i < full; ++i) {
            if (iid == llvm::Intrinsic::fshl) {
              out[i] = (i >= s) ? a[i - s] : b[full - s + i];
            } else {
              out[i] = (i + s < full) ? b[i + s] : a[i + s - full];
            }
          }
          return out;
        }
      }
      return opaque(v);
    }

    const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
    if (!bo) return opaque(v);

    const unsigned opc = bo->getOpcode();
    if (opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr) {
      const auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
      if (!amt_ci || amt_ci->getValue().uge(full)) return opaque(v);
      const unsigned amt = static_cast<unsigned>(amt_ci->getZExtValue());
      const BitVector64 src = of(bo->getOperand(0), depth + 1, &child_limited);
      for (unsigned i = 0; i < full; ++i) {
        if (opc == llvm::Instruction::Shl) {
          out[i] = (i >= amt) ? src[i - amt] : BitOrigin{nullptr, 0};
        } else {
          out[i] = (i + amt < full) ? src[i + amt] : BitOrigin{nullptr, 0};
        }
      }
      return out;
    }

    if (opc == llvm::Instruction::And || opc == llvm::Instruction::Or) {
      const bool is_and = (opc == llvm::Instruction::And);
      bool lim_a = false;
      bool lim_b = false;
      const BitVector64 a = of(bo->getOperand(0), depth + 1, &lim_a);
      const BitVector64 b = of(bo->getOperand(1), depth + 1, &lim_b);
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
          return opaque(v);
        }
      }
      if ((used_a && lim_a) || (used_b && lim_b)) child_limited = true;
      return out;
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
        const BitVector64 src = of(sub, depth + 1, &child_limited);
        for (unsigned i = 0; i < full; ++i) {
          const bool flip = ((mask >> i) & 1u) != 0;
          if (src[i].is_const()) {
            out[i] = {nullptr, flip ? (1u - src[i].bit_idx) : src[i].bit_idx, false};
          } else {
            out[i] = {src[i].base, src[i].bit_idx, flip ? !src[i].inverted : src[i].inverted};
          }
        }
        return out;
      }
      return opaque(v);
    }

    if (opc == llvm::Instruction::Add) {
      // Addition is exact bitwise OR when at every bit position at least one operand is const 0.
      bool lim_a = false;
      bool lim_b = false;
      const BitVector64 a = of(bo->getOperand(0), depth + 1, &lim_a);
      const BitVector64 b = of(bo->getOperand(1), depth + 1, &lim_b);
      const BitOrigin zero{nullptr, 0u};
      for (unsigned i = 0; i < full; ++i) {
        if (a[i] == zero) {
          out[i] = b[i];
        } else if (b[i] == zero) {
          out[i] = a[i];
        } else {
          if (lim_a || lim_b) child_limited = true;
          return opaque(v);
        }
      }
      if (lim_a || lim_b) child_limited = true;
      return out;
    }

    return opaque(v);
  }

  const llvm::DataLayout* dl_ = nullptr;
  const FreezeCache* frozen_cache_ = nullptr;
  llvm::DenseMap<const llvm::Value*, BitVector64> memo_;
  llvm::DenseMap<const llvm::Value*, lut::LutKnownBits> known_bits_;
  llvm::SmallPtrSet<const llvm::Value*, 32> visiting_;
  llvm::SmallPtrSet<const llvm::Value*, 32> known_defined_;
};

using lut::low_mask;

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

/// One bounded input extracted from an SSA value `val` (`(val >> src_lo) & mask(width)` for a
/// bit-slice leaf, or bounded range / sparse finite domain).
struct LutInput : lut::LutDomain {
  llvm::Value* val = nullptr;
  unsigned src_lo = 0;
};

struct LutTable {
  llvm::Instruction* root = nullptr;
  unsigned out_bits = 0;
  llvm::SmallVector<LutInput, 3> inputs;
  /// Flattened table values in row-major order over `inputs` (`inputs[0]` outermost, last innermost).
  std::vector<uint64_t> values;
};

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

/// Compositional multi-load LUT cone analyzer.
/// Walks backward from `root_inst` (a constant-overlay `addrspace(1)` `LoadInst` or an `ICmpInst`
/// consuming one) through pure integer ops, `inttoptr`/`gep` address arithmetic, and inner
/// non-volatile constant-overlay `addrspace(1)` `LoadInst`s down to 0..3 bounded leaf inputs
/// (deduplicating repeated slices of the same SSA value), then evaluates the DAG over the full
/// Cartesian product using `karyo::ir`'s shared semantics and `OverlayMap`.
std::optional<LutTable> analyze_lut_cone(llvm::Instruction* root_inst, Arch arch, const OverlayMap& overlay,
                                         const ir::TargetWriteSummary& target_writes, const llvm::DataLayout& dl,
                                         const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                                         FreezeCache& frozen_cache, uint32_t max_combos) {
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
  const uint64_t addr_max = (arch == Arch::X86) ? 0xFFFFFFFFULL : std::numeric_limits<uint64_t>::max();

  auto is_eligible_load = [&](const llvm::LoadInst* li) -> bool {
    if (!li || li->isVolatile() || li->isAtomic() || li->getPointerAddressSpace() != kTargetAS) return false;
    auto* ity = llvm::dyn_cast<llvm::IntegerType>(li->getType());
    if (!ity) return false;
    const unsigned bw = ity->getBitWidth();
    if (bw != 8 && bw != 16 && bw != 32 && bw != 64) return false;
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
    llvm::APInt const_val;
    int child[3] = {-1, -1, -1};
    unsigned leaf_idx = 0;
    uint64_t const_bits = 0;
    llvm::SmallVector<SliceRun, 2> slice_runs;
    VA gep_base = 0;
    uint64_t gep_stride = 0;
  };

  using NodeKey = std::pair<const llvm::Value*, uint64_t>;
  llvm::SmallVector<ConeNode, 64> nodes;
  llvm::SmallVector<LutInput, 3> leaves;
  llvm::DenseMap<NodeKey, int> val_to_node;
  llvm::SmallVector<NodeKey, 64> inserted_keys;
  llvm::SmallPtrSet<const llvm::Value*, 32> visiting;
  unsigned inner_loads = 0;

  struct Checkpoint {
    size_t nodes_sz;
    llvm::SmallVector<LutInput, 3> leaves_snap;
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
      // when the 3-input cap would otherwise overflow) into one enclosing slice leaf.
      if (overlaps || (leaves.size() >= 3 && u_w <= 8)) {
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
    if (leaves.size() >= 3) return -1;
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
    if (leaves.size() >= 3) return -1;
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

  auto register_range_leaf = [&](llvm::Value* v, uint64_t lo, uint64_t hi) -> int {
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != v) continue;
      if (!leaves[i].is_full_slice && leaves[i].sparse_vals.empty() && leaves[i].min_val == lo &&
          leaves[i].max_val == hi) {
        return static_cast<int>(i);
      }
      return -1;
    }
    if (leaves.size() >= 3) return -1;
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
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != v) continue;
      if (!leaves[i].is_full_slice && leaves[i].sparse_vals == svals) {
        return static_cast<int>(i);
      }
      return -1;
    }
    if (leaves.size() >= 3 || svals.size() < 2) return -1;
    LutInput in;
    in.val = v;
    in.src_lo = 0;
    in.width = v->getType()->getIntegerBitWidth();
    in.min_val = svals.front();
    in.max_val = svals.back();
    in.is_full_slice = false;
    in.sparse_vals = std::move(svals);
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(std::move(in));
    return idx;
  };

  auto visit_ptr = [&](auto&& self_ptr, auto&& self_int, llvm::Value* ptr, unsigned depth) -> int {
    if (!ptr || depth > kMaxConeDepth) return -1;
    if (auto cva = ir::extract_const_target_va(ptr, dl, arch)) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.bw = ptr_bits;
      n.const_val = llvm::APInt(ptr_bits, *cva);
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
      n.const_val = llvm::APInt(bw, 0);
      return add_node(v, dem, std::move(n));
    }

    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.val = v;
      n.bw = bw;
      n.const_val = ci->getValue();
      return add_node(v, dem, std::move(n));
    }

    if (!visiting.insert(v).second) return -1;
    struct VisitPop {
      llvm::SmallPtrSet<const llvm::Value*, 32>& s;
      const llvm::Value* k;
      ~VisitPop() { s.erase(k); }
    } pop{visiting, v};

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

    // Inner constant-overlay `addrspace(1)` LoadInst (or `root_inst` itself).
    if (auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
      if (li == root_inst || (is_eligible_load(li) && inner_loads < kMaxInnerLoads &&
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
      const BitVector64 bv = tracker.of(v);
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
      n.const_val = llvm::APInt(bw, sd.const_bits);
      return add_node(v, dem, std::move(n));
    }

    const bool reaches_load = (v != root_inst) && has_reachable_inner_load(has_reachable_inner_load, v, 0);

    // Determine whether `r.base` is a walkable expression whose full value was carried into `v`
    // (walk through so correlated inputs deduplicate), vs. a genuine leaf boundary (`i1` predicate,
    // shifted high carry/borrow slice of arithmetic, or opaque non-arithmetic value).
    auto should_stop_at_slice = [&]() -> bool {
      if (!sd.is_valid || sd.runs.size() != 1 || reaches_load) return false;
      const RawSliceRun& r = sd.runs[0];
      if (llvm::isa<llvm::PHINode>(r.base) || llvm::isa<llvm::SelectInst>(r.base)) return false;
      if (llvm::isa<llvm::ICmpInst>(r.base)) return true;
      if (const auto* rbo = llvm::dyn_cast<llvm::BinaryOperator>(r.base)) {
        const unsigned ropc = rbo->getOpcode();
        if (ropc == llvm::Instruction::And || ropc == llvm::Instruction::Or || ropc == llvm::Instruction::Xor) {
          return r.base->getType()->isIntegerTy(1);
        }
        if (ropc == llvm::Instruction::Add || ropc == llvm::Instruction::Sub || ropc == llvm::Instruction::Mul) {
          return r.src_lo > 0;
        }
      }
      if (!llvm::isa<llvm::BinaryOperator>(r.base)) return true;
      if (r.base == v) return false;
      const BitVector64 base_bv = tracker.of(r.base);
      const unsigned base_w = std::min(64u, r.base->getType()->getIntegerBitWidth());
      unsigned base_active = 0;
      for (unsigned i = 0; i < base_w; ++i) {
        if (!base_bv[i].is_const() || base_bv[i].bit_idx != 0) base_active = i + 1;
      }
      return r.src_lo > 0 || r.width < base_active;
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
        // If `r.base` has a provably tighter unsigned range `[lo, hi]` with no active bits above
        // `r.src_lo + r.width`, narrow the slice leaf to `[lo >> src_lo, hi >> src_lo]` so
        // unreachable out-of-range states are excluded from the table.
        if (r.src_lo + r.width < 64 && llvm::isa<llvm::Instruction>(r.base) && !llvm::isa<llvm::FreezeInst>(r.base)) {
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
        n.const_val = llvm::APInt(bw, n.const_bits & full_mask);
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

    auto try_sparse_phi_select_leaf = [&]() -> int {
      if (v == root_inst || !dominates_inst(v, root_inst, dt) ||
          (!llvm::isa<llvm::PHINode>(v) && !llvm::isa<llvm::SelectInst>(v))) {
        return -1;
      }
      FiniteDomainOptions fd_opts;
      fd_opts.max_targets = 16;
      fd_opts.max_depth = 12;
      // Conditions of constant-armed `select`s frequently depend on hoisted `freeze` inputs;
      // `collect_finite_targets` still rejects `undef`/`poison` data arms and cycles, and
      // `leaf_uncond` + `get_or_freeze_input` preserve poison/undef refinement at rewrite time.
      fd_opts.reject_undef_poison_freeze = false;
      fd_opts.overlay = &overlay;
      fd_opts.dt = &dt;
      fd_opts.may_alias_target_write = [&](VA va, uint64_t sz) { return target_writes.may_alias(root_inst, va, sz); };
      const FiniteTargets ft = collect_finite_targets(v, fd_opts);
      if (!ft.is_proven() || ft.values.empty() || ft.values.size() > 16) return -1;
      std::vector<uint64_t> svals;
      for (const llvm::APInt& ap : ft.values) {
        if (ap.getBitWidth() > 64) return -1;
        svals.push_back(ap.getZExtValue());
      }
      if (svals.empty()) return -1;
      if (svals.size() == 1) {
        ConeNode n;
        n.kind = ConeKind::Const;
        n.val = v;
        n.bw = bw;
        n.const_val = llvm::APInt(bw, svals[0]);
        return add_node(v, dem, std::move(n));
      }
      // If the proven finite set is an exact power-of-two contiguous range `[0, 2^k - 1]`,
      // register it as a full `k`-bit slice leaf so full-slice synthesizers apply directly.
      const size_t sz = svals.size();
      if ((sz & (sz - 1u)) == 0 && svals.front() == 0 && svals.back() == sz - 1u) {
        const unsigned k = static_cast<unsigned>(std::countr_zero(sz));
        if (k >= 1 && k <= kMaxLeafBits) {
          const int lidx = register_slice_leaf(v, 0, k);
          if (lidx >= 0) {
            ConeNode n;
            n.kind = ConeKind::SliceLeaf;
            n.val = v;
            n.bw = bw;
            n.const_bits = 0;
            n.slice_runs.push_back(SliceRun{static_cast<unsigned>(lidx), 0, k, 0, 0});
            return add_node(v, dem, std::move(n));
          }
        }
      }
      const int lidx = register_sparse_leaf(v, std::move(svals));
      if (lidx < 0) return -1;
      ConeNode n;
      n.kind = ConeKind::RangeLeaf;
      n.val = v;
      n.bw = bw;
      n.leaf_idx = static_cast<unsigned>(lidx);
      return add_node(v, dem, std::move(n));
    };

    // Cut constant-armed `select` trees (no inner loads) into a compact sparse leaf before
    // expanding their condition chains.
    if (!reaches_load && llvm::isa<llvm::SelectInst>(v)) {
      const int sid = try_sparse_phi_select_leaf();
      if (sid >= 0) return sid;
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
          n.child[0] = c0;
          n.child[1] = c1;
          n.child[2] = c2;
          interior_id = add_node(v, dem, std::move(n));
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v); sel && !reaches_load) {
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
    if (v != root_inst && dominates_inst(v, root_inst, dt)) {
      const llvm::ConstantRange cr = ir::compute_value_range_native(v, dl, 10, nullptr, root_inst->getParent());
      if (!cr.isEmptySet() && !cr.isFullSet() && !cr.isWrappedSet()) {
        const uint64_t lo = cr.getUnsignedMin().getZExtValue();
        const uint64_t hi = cr.getUnsignedMax().getZExtValue();
        if (hi >= lo && (hi - lo) < (uint64_t{1} << kMaxLeafBits) && (hi - lo) < max_combos) {
          const int lidx = register_range_leaf(v, lo, hi);
          if (lidx >= 0) {
            ConeNode n;
            n.kind = ConeKind::RangeLeaf;
            n.val = v;
            n.bw = bw;
            n.leaf_idx = static_cast<unsigned>(lidx);
            return add_node(v, dem, std::move(n));
          }
        }
      }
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
  llvm::SmallVector<bool, 3> leaf_uncond(leaves.size(), false);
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

  llvm::SmallVector<uint64_t, 3> cur(tbl.inputs.size(), 0);
  llvm::SmallVector<llvm::APInt, 64> vals(nodes.size());

  for (uint64_t flat = 0; flat < total_combos; ++flat) {
    uint64_t rem = flat;
    for (int i = static_cast<int>(tbl.inputs.size()) - 1; i >= 0; --i) {
      const uint64_t span = tbl.inputs[i].domain_size();
      cur[i] = tbl.inputs[i].domain_val(rem % span);
      rem /= span;
    }

    for (size_t ni = 0; ni < nodes.size(); ++ni) {
      const ConeNode& n = nodes[ni];
      switch (n.kind) {
        case ConeKind::Const:
          vals[ni] = n.const_val;
          break;
        case ConeKind::SliceLeaf: {
          uint64_t raw = n.const_bits;
          for (const SliceRun& sr : n.slice_runs) {
            const unsigned sub_sh = sr.src_lo - tbl.inputs[sr.leaf_idx].src_lo;
            const uint64_t sub_v = (cur[sr.leaf_idx] >> sub_sh) & low_mask(sr.width);
            raw |= (sub_v ^ sr.inv_mask) << sr.shift_in_val;
          }
          vals[ni] = llvm::APInt(n.bw, raw & low_mask(n.bw));
          break;
        }
        case ConeKind::RangeLeaf:
          vals[ni] = llvm::APInt(n.bw, cur[n.leaf_idx]);
          break;
        case ConeKind::BinOp: {
          const auto* bo = llvm::cast<llvm::BinaryOperator>(n.val);
          auto r = ir::eval_binary_inst(*bo, vals[n.child[0]], vals[n.child[1]]);
          if (!r) return std::nullopt;
          vals[ni] = std::move(*r);
          break;
        }
        case ConeKind::Cast: {
          const auto* ci = llvm::cast<llvm::CastInst>(n.val);
          auto r = ir::eval_cast_inst(*ci, vals[n.child[0]], n.bw);
          if (!r) return std::nullopt;
          vals[ni] = std::move(*r);
          break;
        }
        case ConeKind::ICmp: {
          const auto* ic = llvm::cast<llvm::ICmpInst>(n.val);
          const bool c = ir::eval_icmp_op(ic->getPredicate(), vals[n.child[0]], vals[n.child[1]]);
          vals[ni] = llvm::APInt(1, c ? 1u : 0u);
          break;
        }
        case ConeKind::Select:
          vals[ni] = vals[n.child[0]].isOne() ? vals[n.child[1]] : vals[n.child[2]];
          break;
        case ConeKind::ScalarIntrinsic: {
          const auto* ii = llvm::cast<llvm::IntrinsicInst>(n.val);
          auto r = ir::eval_scalar_intrinsic(*ii, vals[n.child[0]], &vals[n.child[1]], &vals[n.child[2]]);
          if (!r) return std::nullopt;
          vals[ni] = std::move(*r);
          break;
        }
        case ConeKind::GepDyn: {
          const uint64_t ext_idx = static_cast<uint64_t>(vals[n.child[0]].sextOrTrunc(ptr_idx_bits).getZExtValue());
          const VA va = ir::mask_va(n.gep_base + ext_idx * n.gep_stride, arch);
          vals[ni] = llvm::APInt(ptr_bits, va);
          break;
        }
        case ConeKind::Load: {
          const auto* li = llvm::cast<llvm::LoadInst>(n.val);
          const uint64_t bytes = n.bw / 8;
          const VA va = ir::mask_va(vals[n.child[0]].getZExtValue(), arch);
          if (bytes > 1 && va > addr_max - (bytes - 1)) return std::nullopt;
          if (target_writes.may_alias(li, va, bytes)) return std::nullopt;
          auto cval = overlay.read_const_uint(va, bytes);
          if (!cval) return std::nullopt;
          vals[ni] = llvm::APInt(n.bw, *cval & low_mask(n.bw));
          break;
        }
      }
    }
    tbl.values[static_cast<size_t>(flat)] = vals[root_node].getZExtValue() & low_mask(out_bits);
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
    llvm::SmallVector<llvm::Value*, 3> overrides(cons_tbl.inputs.size(), nullptr);
    overrides[ax] = clean_state;
    return lower_lut_expr(*cons_expr, cons_tbl, B, dt, frozen_cache, overrides, cons_tbl.root);
  }
  return nullptr;
}

/// Folds direct pure bit-movement users of `li` whose bit-origins are 100% constant (e.g.
/// `(%load << 8) & 0xFFF000` or `%load & -16` when every entry of `li` fits in `0..15`).
uint32_t fold_const_known_bit_users(llvm::LoadInst* li, BitOriginTracker& tracker,
                                    llvm::SmallVectorImpl<llvm::WeakTrackingVH>& erased) {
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
    const bool is_bit_op = llvm::isa<llvm::ZExtInst>(cur) || llvm::isa<llvm::TruncInst>(cur) ||
                           llvm::isa<llvm::FreezeInst>(cur) ||
                           (llvm::isa<llvm::BinaryOperator>(cur) &&
                            (cur->getOpcode() == llvm::Instruction::And || cur->getOpcode() == llvm::Instruction::Or ||
                             cur->getOpcode() == llvm::Instruction::Xor || cur->getOpcode() == llvm::Instruction::Shl ||
                             cur->getOpcode() == llvm::Instruction::LShr));
    if (!is_bit_op) continue;
    const BitVector64 bv = tracker.of(cur);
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
      cur->replaceAllUsesWith(llvm::ConstantInt::get(cur->getType(), cval));
      erased.push_back(cur);
      tracker.clear_memo();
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

// ---------------------------------------------------------------------------
// Radix-agnostic multi-digit lane fusion (bitwise, carry/borrow ripple, equality)
// ---------------------------------------------------------------------------

struct LaneTerm {
  llvm::Value* expr = nullptr;
  unsigned shift = 0;
  unsigned width = 0;
};

/// Collects disjoint shifted lane terms combined by `or` / `add` into `root` (e.g.
/// `zext(lane0) | (zext(lane1) << d) | ...`). Returns false if lanes overlap or don't cleanly
/// cover `[0, total_bits)`.
bool collect_disjoint_lanes(llvm::Value* root, std::vector<LaneTerm>& out) {
  if (!root || !root->getType()->isIntegerTy()) return false;
  const unsigned full_w = root->getType()->getIntegerBitWidth();
  if (full_w != 8 && full_w != 16 && full_w != 32 && full_w != 64) return false;

  std::vector<std::pair<llvm::Value*, uint64_t>> work{{root, low_mask(full_w)}};
  llvm::SmallPtrSet<llvm::Value*, 32> seen;
  while (!work.empty()) {
    auto [v, cur_mask] = work.back();
    work.pop_back();
    if (!v || !v->getType()->isIntegerTy()) return false;
    const unsigned vw = v->getType()->getIntegerBitWidth();
    if (vw == 0 || vw > 64) return false;
    cur_mask &= low_mask(vw);
    if (cur_mask == 0) continue;
    if (!seen.insert(v).second) return false;

    if (auto* zext = llvm::dyn_cast<llvm::ZExtInst>(v)) {
      llvm::Value* sub = zext->getOperand(0);
      if (sub->getType()->isIntegerTy() && sub->getType()->getIntegerBitWidth() <= 64) {
        if (auto* sbo = llvm::dyn_cast<llvm::BinaryOperator>(sub);
            sbo && (sbo->getOpcode() == llvm::Instruction::Or || sbo->getOpcode() == llvm::Instruction::Add ||
                    sbo->getOpcode() == llvm::Instruction::And)) {
          work.push_back({sub, cur_mask & low_mask(sub->getType()->getIntegerBitWidth())});
          if (work.size() > 64) return false;
          continue;
        }
      }
    }

    if (auto* and_bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
        and_bo && and_bo->getOpcode() == llvm::Instruction::And) {
      auto* mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(1));
      llvm::Value* sub = and_bo->getOperand(0);
      if (!mci) {
        mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(0));
        sub = and_bo->getOperand(1);
      }
      if (mci && mci->getValue().getActiveBits() <= 64) {
        const uint64_t next_mask = cur_mask & mci->getZExtValue();
        if (auto* sbo = llvm::dyn_cast<llvm::BinaryOperator>(sub);
            sbo && (sbo->getOpcode() == llvm::Instruction::Or ||
                    (sbo->getOpcode() == llvm::Instruction::Add && ((next_mask + 1u) & next_mask) == 0))) {
          work.push_back({sub, next_mask});
          if (work.size() > 64) return false;
          continue;
        }
      }
    }

    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
        bo && (bo->getOpcode() == llvm::Instruction::Or ||
               (bo->getOpcode() == llvm::Instruction::Add && ((cur_mask + 1u) & cur_mask) == 0))) {
      work.push_back({bo->getOperand(0), cur_mask});
      work.push_back({bo->getOperand(1), cur_mask});
      if (work.size() > 64) return false;
      continue;
    }

    // Invariant: `(v & cur_mask) == ((cur & keep_mask) << shift)` with `keep_mask <= low_mask(bitwidth(cur))`.
    unsigned shift = 0;
    uint64_t keep_mask = cur_mask;
    llvm::Value* cur = v;
    for (unsigned peel = 0; peel < 12; ++peel) {
      if (auto* zext = llvm::dyn_cast<llvm::ZExtInst>(cur)) {
        llvm::Value* sub = zext->getOperand(0);
        if (!sub->getType()->isIntegerTy() || sub->getType()->getIntegerBitWidth() > 64) break;
        keep_mask &= low_mask(sub->getType()->getIntegerBitWidth());
        cur = sub;
        continue;
      }
      if (auto* and_bo = llvm::dyn_cast<llvm::BinaryOperator>(cur);
          and_bo && and_bo->getOpcode() == llvm::Instruction::And) {
        auto* mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(1));
        llvm::Value* sub = and_bo->getOperand(0);
        if (!mci) {
          mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(0));
          sub = and_bo->getOperand(1);
        }
        if (mci && mci->getValue().getActiveBits() <= 64) {
          keep_mask &= mci->getZExtValue();
          cur = sub;
          continue;
        }
      }
      if (auto* shl = llvm::dyn_cast<llvm::BinaryOperator>(cur); shl && shl->getOpcode() == llvm::Instruction::Shl) {
        const unsigned cur_w = cur->getType()->getIntegerBitWidth();
        auto* ci = llvm::dyn_cast<llvm::ConstantInt>(shl->getOperand(1));
        if (ci && ci->getValue().ult(cur_w)) {
          const unsigned amt = static_cast<unsigned>(ci->getZExtValue());
          if (shift + amt < full_w) {
            shift += amt;
            keep_mask >>= amt;
            cur = shl->getOperand(0);
            continue;
          }
        }
      }
      break;
    }
    if (keep_mask == 0 || ((keep_mask + 1u) & keep_mask) != 0) return false;
    const unsigned lane_w = static_cast<unsigned>(std::popcount(keep_mask));
    if (lane_w == 0 || lane_w >= full_w || shift + lane_w > full_w) return false;
    out.push_back({cur, shift, lane_w});
  }

  if (out.size() < 2) return false;
  std::sort(out.begin(), out.end(), [](const LaneTerm& a, const LaneTerm& b) { return a.shift < b.shift; });
  const unsigned d = out[0].width;
  if (d != 2 && d != 4 && d != 8 && d != 16) return false;
  if (out.size() * d != full_w) return false;
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i].width != d || out[i].shift != i * d) return false;
  }
  return true;
}

struct BitSliceMatch {
  const llvm::Value* base = nullptr;
  unsigned shift = 0;
  bool inverted = false;
};

/// Extracts a contiguous `d`-bit slice `(base >> shift) & mask_d` (or its bitwise complement when
/// `allow_inverted` is true) from the low `d` bits of `v` using `tracker`.
std::optional<BitSliceMatch> extract_bit_slice(llvm::Value* v, unsigned d, bool allow_inverted,
                                               BitOriginTracker& tracker) {
  if (!v || !v->getType()->isIntegerTy() || d == 0 || d > 64 || v->getType()->getIntegerBitWidth() < d) {
    return std::nullopt;
  }
  const BitVector64 bv = tracker.of(v);
  const llvm::Value* base = bv[0].base;
  const bool inv = bv[0].inverted;
  if (!base || (inv && !allow_inverted) || llvm::isa<llvm::UndefValue>(base) || llvm::isa<llvm::PoisonValue>(base)) {
    return std::nullopt;
  }
  const unsigned shift = bv[0].bit_idx;
  for (unsigned i = 1; i < d; ++i) {
    if (bv[i].base != base || bv[i].inverted != inv || bv[i].bit_idx != shift + i) return std::nullopt;
  }
  return BitSliceMatch{base, shift, inv};
}

/// Checks whether `v` equals the `d`-bit slice `(base >> expected_shift) & mask_d` using `tracker`.
bool matches_bit_slice(llvm::Value* v, unsigned expected_shift, unsigned d, BitOriginTracker& tracker,
                       const llvm::Value*& out_base) {
  auto m = extract_bit_slice(v, d, /*allow_inverted=*/false, tracker);
  if (!m || m->shift != expected_shift) return false;
  out_base = m->base;
  return true;
}

/// Returns true iff all bits `[d, bitwidth(v))` of `v` are provably constant zero.
bool has_zero_bits_above(llvm::Value* v, unsigned d, BitOriginTracker& tracker) {
  if (!v || !v->getType()->isIntegerTy()) return false;
  const unsigned w = v->getType()->getIntegerBitWidth();
  if (w == 0 || w > 64 || d > w) return false;
  const BitVector64 bv = tracker.of(v);
  for (unsigned i = d; i < w; ++i) {
    if (!bv[i].is_const() || bv[i].bit_idx != 0) return false;
  }
  return true;
}

/// Checks whether `v` is the exact zero-extended `d`-bit slice `(base >> expected_shift) & mask_d`
/// with every bit at or above `d` provably zero.
bool matches_exact_zero_ext_slice(llvm::Value* v, unsigned expected_shift, unsigned d, BitOriginTracker& tracker,
                                  const llvm::Value*& out_base) {
  return matches_bit_slice(v, expected_shift, d, tracker, out_base) && has_zero_bits_above(v, d, tracker);
}

/// Unwraps a `d`-bit masked/truncated wrapper around a `BinaryOperator` without discarding any bit
/// within `[0, d)`.
llvm::BinaryOperator* unwrap_lane_binop(llvm::Value* v, unsigned d) {
  if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v); tr && tr->getType()->isIntegerTy(d)) {
    v = tr->getOperand(0);
  }
  if (auto* z = llvm::dyn_cast<llvm::ZExtInst>(v); z && z->getOperand(0)->getType()->getIntegerBitWidth() >= d) {
    v = z->getOperand(0);
  }
  if (auto* and_bo = llvm::dyn_cast<llvm::BinaryOperator>(v); and_bo && and_bo->getOpcode() == llvm::Instruction::And) {
    auto* mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(1));
    llvm::Value* sub = and_bo->getOperand(0);
    if (!mci) {
      mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(0));
      sub = and_bo->getOperand(1);
    }
    if (mci && mci->getValue().getActiveBits() <= 64 && mci->getZExtValue() == low_mask(d)) {
      v = sub;
    }
  }
  return llvm::dyn_cast<llvm::BinaryOperator>(v);
}

llvm::Value* resize_to_width(llvm::IRBuilder<>& B, llvm::Value* v, unsigned target_bits,
                             const llvm::Instruction* ctx_inst, const llvm::DominatorTree& dt, bool need_freeze,
                             FreezeCache& frozen_cache) {
  if ((need_freeze || frozen_cache.frozen.contains(v)) &&
      !llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, ctx_inst, &dt)) {
    v = get_or_freeze_input(B, v, ctx_inst, dt, frozen_cache);
  }
  const unsigned w = v->getType()->getIntegerBitWidth();
  if (w == target_bits) return v;
  llvm::Type* dst = B.getIntNTy(target_bits);
  return (w < target_bits) ? B.CreateZExt(v, dst) : B.CreateTrunc(v, dst);
}

/// Verifies that replacing `root` with a wide expression reading `read_bases` cannot break LLVM
/// `undef` correlation with live outside users of interior instructions in `root`'s cone.
/// When every base is defined (or only accessed through a defined boundary such as a canonical
/// hoisted `freeze`), returns true; otherwise requires every non-root interior instruction in the
/// backward cone from `root` (stopping at `read_bases ∪ extra_stop_leaves` and defined values)
/// to have all of its users inside the cone.
bool can_safely_reread_bases(const llvm::Instruction* root, llvm::ArrayRef<const llvm::Value*> read_bases,
                             llvm::ArrayRef<const llvm::Value*> extra_stop_leaves, const llvm::DominatorTree& dt,
                             FreezeCache& frozen_cache) {
  llvm::SmallPtrSet<const llvm::Value*, 8> undef_bases;
  for (const llvm::Value* b : read_bases) {
    if (!b) continue;
    if (!is_known_defined(b, frozen_cache.known_defined) &&
        !llvm::isGuaranteedNotToBeUndefOrPoison(b, /*AC=*/nullptr, root, &dt)) {
      undef_bases.insert(b);
    }
  }
  if (undef_bases.empty()) return true;

  llvm::SmallPtrSet<const llvm::Value*, 8> stop;
  for (const llvm::Value* b : read_bases) {
    if (b) stop.insert(b);
  }
  for (const llvm::Value* s : extra_stop_leaves) {
    if (s) stop.insert(s);
  }

  llvm::SmallPtrSet<const llvm::Instruction*, 32> cone;
  llvm::SmallVector<const llvm::Instruction*, 32> wl;
  cone.insert(root);
  wl.push_back(root);
  bool touches_raw_undef_base = false;
  while (!wl.empty()) {
    const llvm::Instruction* cur = wl.pop_back_val();
    for (const llvm::Value* op : cur->operands()) {
      if (undef_bases.contains(op)) {
        touches_raw_undef_base = true;
        continue;
      }
      if (stop.contains(op)) continue;
      const auto* op_i = llvm::dyn_cast<llvm::Instruction>(op);
      if (!op_i) continue;
      if (is_known_defined(op_i, frozen_cache.known_defined) ||
          llvm::isGuaranteedNotToBeUndefOrPoison(op_i, /*AC=*/nullptr, root, &dt)) {
        continue;
      }
      if (cone.size() >= 512) return false;
      if (cone.insert(op_i).second) wl.push_back(op_i);
    }
  }
  if (!touches_raw_undef_base) return true;

  for (const llvm::Instruction* inst : cone) {
    if (inst == root) continue;
    // Never sink a raw unfrozen `undef` read across basic blocks (e.g. from preheader into loop).
    if (inst->getParent() != root->getParent()) return false;
    for (const llvm::User* u : inst->users()) {
      const auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
      if (!ui || !cone.contains(ui)) return false;
    }
  }
  return true;
}

/// Matched `d`-bit digit operand: `(base >> shift) & mask_d`, `~((base >> shift) & mask_d)`, or
/// a constant `d`-bit digit (`base == nullptr`).
struct DigitOperand {
  const llvm::Value* base = nullptr;
  bool inverted = false;
  uint64_t const_digit = 0;

  bool is_const() const { return base == nullptr; }
  bool same_source(const DigitOperand& o) const { return base == o.base && inverted == o.inverted; }
};

/// Matches `v` as a `d`-bit digit slice `x`, inverted slice `~x`, or constant digit (`allow_const`).
/// When `require_zero_ext` is true, also proves all bits `[d, bitwidth(v))` are constant zero.
bool match_digit_operand(llvm::Value* v, unsigned expected_shift, unsigned d, bool require_zero_ext, bool allow_const,
                         BitOriginTracker& tracker, DigitOperand& out) {
  if (!v || !v->getType()->isIntegerTy() || v->getType()->getIntegerBitWidth() < d) return false;
  const uint64_t d_mask = low_mask(d);
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    if (!allow_const || ci->getValue().getActiveBits() > 64) return false;
    const uint64_t val = ci->getZExtValue();
    if (require_zero_ext && (val & ~d_mask) != 0) return false;
    out = {nullptr, false, val & d_mask};
    return true;
  }
  if (auto m = extract_bit_slice(v, d, /*allow_inverted=*/true, tracker);
      m && m->shift == expected_shift && (!require_zero_ext || has_zero_bits_above(v, d, tracker))) {
    out = {m->base, m->inverted, 0};
    return true;
  }
  return false;
}

/// Collapses disjoint-slice zero/all-ones reductions (`(x_0 | x_1 | ... | x_{K-1}) == 0` ->
/// `x == 0`, `(x_0 & x_1 & ... & x_{K-1}) == mask_d` -> `x == -1`) across `d in {2, 4, 8, 16}`.
uint32_t collapse_slice_reductions(llvm::Function& F, const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                                   FreezeCache& frozen_cache) {
  uint32_t folded = 0;
  std::vector<llvm::ICmpInst*> icmp_cands;
  for (auto& BB : F) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I);
          ic && (ic->getPredicate() == llvm::CmpInst::ICMP_EQ || ic->getPredicate() == llvm::CmpInst::ICMP_NE) &&
          ic->getOperand(0)->getType()->isIntegerTy()) {
        icmp_cands.push_back(ic);
      }
    }
  }

  llvm::SmallVector<llvm::WeakTrackingVH, 64> cmp_handles;
  for (llvm::ICmpInst* ic : icmp_cands)
    cmp_handles.push_back(ic);

  for (llvm::WeakTrackingVH& vh : cmp_handles) {
    auto* ic = llvm::dyn_cast_or_null<llvm::ICmpInst>(static_cast<llvm::Value*>(vh));
    if (!ic || ic->use_empty()) continue;
    auto* rhs_ci = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1));
    if (!rhs_ci || rhs_ci->getValue().getActiveBits() > 64) continue;
    const uint64_t cmp_c = rhs_ci->getZExtValue();
    llvm::Value* lhs = ic->getOperand(0);
    const unsigned bw = lhs->getType()->getIntegerBitWidth();
    if (bw == 0 || bw > 64) continue;

    // Peel an optional outer `and tree, low_mask(d)` and determine reduction op (`Or` vs `And`).
    unsigned d = bw;
    bool has_outer_mask = false;
    if (auto* abo = llvm::dyn_cast<llvm::BinaryOperator>(lhs); abo && abo->getOpcode() == llvm::Instruction::And) {
      auto* mci = llvm::dyn_cast<llvm::ConstantInt>(abo->getOperand(1));
      llvm::Value* sub = abo->getOperand(0);
      if (!mci) {
        mci = llvm::dyn_cast<llvm::ConstantInt>(abo->getOperand(0));
        sub = abo->getOperand(1);
      }
      if (mci && mci->getValue().getActiveBits() <= 64) {
        const uint64_t m = mci->getZExtValue();
        if (m != 0 && ((m + 1u) & m) == 0) {
          d = static_cast<unsigned>(std::popcount(m));
          lhs = sub;
          has_outer_mask = true;
        }
      }
    }
    auto* root_bo = llvm::dyn_cast<llvm::BinaryOperator>(lhs);
    if (!root_bo) continue;
    const unsigned ropc = root_bo->getOpcode();
    if (!has_outer_mask && ropc == llvm::Instruction::And && cmp_c != 0 && ((cmp_c + 1u) & cmp_c) == 0) {
      const unsigned cand_d = static_cast<unsigned>(std::popcount(cmp_c));
      if ((cand_d == 2 || cand_d == 4 || cand_d == 8 || cand_d == 16) &&
          has_zero_bits_above(root_bo, cand_d, tracker)) {
        d = cand_d;
      }
    }
    const bool is_or_zero = (ropc == llvm::Instruction::Or && cmp_c == 0);
    const bool is_and_ones = (ropc == llvm::Instruction::And && d <= 16 && cmp_c == low_mask(d));
    if (!is_or_zero && !is_and_ones) continue;

    // Flatten the associative `Or` / `And` tree.
    std::vector<llvm::Value*> leaves;
    std::vector<llvm::Value*> work{root_bo};
    llvm::SmallPtrSet<llvm::Value*, 32> seen;
    bool ok = true;
    while (!work.empty() && ok) {
      llvm::Value* cur = work.back();
      work.pop_back();
      if (!seen.insert(cur).second) {
        ok = false;
        break;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur); bo && bo->getOpcode() == ropc) {
        work.push_back(bo->getOperand(0));
        work.push_back(bo->getOperand(1));
        if (work.size() > 64) ok = false;
        continue;
      }
      if (is_and_ones) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur);
            ci && ci->getValue().getActiveBits() <= 64 && (ci->getZExtValue() & low_mask(d)) == low_mask(d)) {
          continue;
        }
      }
      leaves.push_back(cur);
    }
    if (!ok || leaves.size() < 2) continue;

    // Infer digit width `d` if there was no outer mask (from active low bits of leaf 0).
    if (!has_outer_mask && is_or_zero) {
      const BitVector64 bv0 = tracker.of(leaves[0]);
      unsigned active = 0;
      for (unsigned i = 0; i < bw; ++i) {
        if (!bv0[i].is_const() || bv0[i].bit_idx != 0) active = i + 1;
      }
      d = active;
    }
    if (d != 2 && d != 4 && d != 8 && d != 16) continue;
    const unsigned full_w = static_cast<unsigned>(leaves.size()) * d;
    if (full_w != 8 && full_w != 16 && full_w != 32 && full_w != 64) continue;

    const llvm::Value* base = nullptr;
    bool inv = false;
    std::vector<unsigned> shifts;
    shifts.reserve(leaves.size());
    for (llvm::Value* lf : leaves) {
      auto m = extract_bit_slice(lf, d, /*allow_inverted=*/true, tracker);
      if (!m) {
        ok = false;
        break;
      }
      if (!base) {
        base = m->base;
        inv = m->inverted;
      } else if (m->base != base || m->inverted != inv) {
        ok = false;
        break;
      }
      if (is_or_zero && !has_outer_mask && !has_zero_bits_above(lf, d, tracker)) {
        ok = false;
        break;
      }
      shifts.push_back(m->shift);
    }
    if (!ok || !base || base->getType()->getIntegerBitWidth() < full_w || !dominates_inst(base, ic, dt)) continue;

    std::sort(shifts.begin(), shifts.end());
    for (size_t i = 0; i < shifts.size(); ++i) {
      if (shifts[i] != i * d) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    if (!can_safely_reread_bases(ic, {base}, {}, dt, frozen_cache)) continue;

    llvm::IRBuilder<> B(ic);
    llvm::Value* av =
        resize_to_width(B, const_cast<llvm::Value*>(base), full_w, ic, dt, /*need_freeze=*/false, frozen_cache);
    const bool expect_all_ones = (is_or_zero ? inv : !inv);
    llvm::Value* rhs_wide = llvm::ConstantInt::get(B.getIntNTy(full_w), expect_all_ones ? low_mask(full_w) : 0);
    ic->replaceAllUsesWith(B.CreateICmp(ic->getPredicate(), av, rhs_wide));
    llvm::RecursivelyDeleteTriviallyDeadInstructions(ic);
    tracker.clear();
    ++folded;
  }

  return folded;
}

/// Fuses arbitrary (including mixed-width and De-Morgan) bit-parallel Boolean expressions over
/// <= 3 dominating wide bases (`W in {8, 16, 32, 64}`) into minimal wide scalar ops using exact
/// per-bit 3-variable truth tables (`BitTT`). Handles non-uniform nibble/byte/word reassembly
/// (e.g. `~(a ^ b)`, `a ^ b ^ c`, `(a & ~b) | (~a & b)`) without requiring uniform lane widths.
uint32_t fuse_bit_parallel_ops(llvm::Function& F, const llvm::DominatorTree& dt, FreezeCache& frozen_cache) {
  constexpr uint8_t kConstBit = 255;
  struct BitTT {
    uint8_t bit_pos = 255;
    uint8_t tt = 0;  // 8-bit truth table over (x0, x1, x2): bit (x0 + 2*x1 + 4*x2)
  };
  using BitTTVec = std::array<BitTT, 64>;
  static constexpr std::array<uint8_t, 3> kVarTT = {0xAAu, 0xCCu, 0xF0u};

  auto norm_bit = [](uint8_t pos, uint8_t tt) -> BitTT {
    if (tt == 0x00u || tt == 0xFFu) return {kConstBit, tt};
    return {pos, tt};
  };

  // Check if a 1..3-variable truth table `tt` has a clean single-read-per-variable wide scalar
  // lowering. Returns op count (0 if unsupported).
  auto tt_op_cost = [](unsigned num_vars, uint8_t tt) -> unsigned {
    if (num_vars == 1) return (tt == 0xAAu || tt == 0x55u) ? 1u : 0u;
    if (num_vars == 2) {
      switch (tt) {
        case 0x88u:  // a & b
        case 0xEEu:  // a | b
        case 0x66u:  // a ^ b
          return 1u;
        case 0x77u:  // ~(a & b)
        case 0x11u:  // ~(a | b)
        case 0x99u:  // ~(a ^ b)
        case 0x22u:  // a & ~b
        case 0x44u:  // ~a & b
        case 0xBBu:  // a | ~b
        case 0xDDu:  // ~a | b
          return 2u;
        default:
          return 0u;
      }
    }
    if (num_vars == 3) {
      switch (tt) {
        case 0x96u:  // a ^ b ^ c
        case 0x80u:  // a & b & c
        case 0xFEu:  // a | b | c
          return 2u;
        case 0x69u:  // ~(a ^ b ^ c)
        case 0x7Fu:  // ~(a & b & c)
        case 0x01u:  // ~(a | b | c)
          return 3u;
        default:
          return 0u;
      }
    }
    return 0u;
  };

  std::vector<llvm::BinaryOperator*> roots;
  for (auto& BB : F) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          bo &&
          (bo->getOpcode() == llvm::Instruction::Or || bo->getOpcode() == llvm::Instruction::Add ||
           bo->getOpcode() == llvm::Instruction::Xor || bo->getOpcode() == llvm::Instruction::And) &&
          bo->getType()->isIntegerTy()) {
        const unsigned w = bo->getType()->getIntegerBitWidth();
        if (w == 8 || w == 16 || w == 32 || w == 64) roots.push_back(bo);
      }
    }
  }
  std::reverse(roots.begin(), roots.end());
  llvm::SmallVector<llvm::WeakTrackingVH, 64> handles;
  handles.reserve(roots.size());
  for (llvm::BinaryOperator* r : roots)
    handles.push_back(r);

  uint32_t fused = 0;
  for (llvm::WeakTrackingVH& vh : handles) {
    auto* root = llvm::dyn_cast_or_null<llvm::BinaryOperator>(static_cast<llvm::Value*>(vh));
    if (!root || root->use_empty()) continue;
    const unsigned full_w = root->getType()->getIntegerBitWidth();

    llvm::SmallVector<llvm::Value*, 3> bases;
    llvm::DenseMap<const llvm::Value*, BitTTVec> memo;
    llvm::SmallVector<const llvm::Value*, 64> memo_keys;
    llvm::SmallPtrSet<const llvm::Value*, 32> visiting;
    unsigned cone_insts = 0;
    bool aborted = false;

    struct EvalCheckpoint {
      unsigned cone = 0;
      size_t bases_sz = 0;
      size_t memo_keys_sz = 0;
    };
    auto save_cp = [&]() -> EvalCheckpoint { return {cone_insts, bases.size(), memo_keys.size()}; };
    auto restore_cp = [&](const EvalCheckpoint& cp) {
      cone_insts = cp.cone;
      bases.resize(cp.bases_sz);
      while (memo_keys.size() > cp.memo_keys_sz) {
        memo.erase(memo_keys.back());
        memo_keys.pop_back();
      }
    };

    auto make_leaf = [&](llvm::Value* v) -> std::optional<BitTTVec> {
      if (!v || !v->getType()->isIntegerTy() || llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
        return std::nullopt;
      }
      const unsigned vw = v->getType()->getIntegerBitWidth();
      if (vw < full_w || vw > 64 || !dominates_inst(v, root, dt)) return std::nullopt;
      unsigned idx = 0;
      for (; idx < bases.size(); ++idx) {
        if (bases[idx] == v) break;
      }
      if (idx == bases.size()) {
        if (bases.size() >= 3) return std::nullopt;
        bases.push_back(v);
      }
      BitTTVec out{};
      for (unsigned i = 0; i < vw; ++i) {
        out[i] = {static_cast<uint8_t>(i), kVarTT[idx]};
      }
      return out;
    };

    auto eval = [&](auto&& self, llvm::Value* v, unsigned depth) -> std::optional<BitTTVec> {
      if (aborted || !v || !v->getType()->isIntegerTy()) return std::nullopt;
      const unsigned vw = v->getType()->getIntegerBitWidth();
      if (vw == 0 || vw > 64) return std::nullopt;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        BitTTVec out{};
        const uint64_t val = ci->getZExtValue();
        for (unsigned i = 0; i < vw; ++i) {
          out[i] = {kConstBit, ((val >> i) & 1u) ? uint8_t{0xFFu} : uint8_t{0x00u}};
        }
        return out;
      }
      if (auto it = memo.find(v); it != memo.end()) return it->second;
      if (depth > 48 || cone_insts > 256 || !visiting.insert(v).second) {
        aborted = true;
        return std::nullopt;
      }

      auto finish = [&](std::optional<BitTTVec> res) -> std::optional<BitTTVec> {
        visiting.erase(v);
        if (res && memo.try_emplace(v, *res).second) {
          memo_keys.push_back(v);
        }
        return res;
      };

      auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
      if (!inst) return finish(make_leaf(v));

      const EvalCheckpoint cp = save_cp();
      auto fail = [&]() -> std::optional<BitTTVec> {
        restore_cp(cp);
        return finish(std::nullopt);
      };
      auto fallback_leaf = [&]() -> std::optional<BitTTVec> {
        restore_cp(cp);
        return finish(make_leaf(v));
      };

      if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
        if (is_canonical_entry_arg_freeze(fr, &frozen_cache) ||
            llvm::isGuaranteedNotToBeUndefOrPoison(fr->getOperand(0), nullptr, fr, &dt)) {
          ++cone_insts;
          auto res = self(self, fr->getOperand(0), depth + 1);
          if (!res) return fail();
          return finish(res);
        }
        if (vw >= full_w && dominates_inst(fr, root, dt)) return finish(make_leaf(fr));
        return fail();
      }

      if (llvm::isa<llvm::TruncInst>(inst) || llvm::isa<llvm::ZExtInst>(inst)) {
        ++cone_insts;
        llvm::Value* sub = inst->getOperand(0);
        auto src = self(self, sub, depth + 1);
        if (!src) return fail();
        BitTTVec out{};
        for (unsigned i = 0; i < vw; ++i)
          out[i] = (*src)[i];
        return finish(out);
      }

      if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
        const auto iid = ii->getIntrinsicID();
        if (iid == llvm::Intrinsic::fshl || iid == llvm::Intrinsic::fshr) {
          if (auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(2));
              amt_ci && amt_ci->getValue().getActiveBits() <= 32) {
            ++cone_insts;
            const unsigned s = static_cast<unsigned>(amt_ci->getZExtValue()) % vw;
            auto a = self(self, ii->getArgOperand(0), depth + 1);
            auto b = self(self, ii->getArgOperand(1), depth + 1);
            if (!a || !b) return fail();
            BitTTVec out{};
            for (unsigned i = 0; i < vw; ++i) {
              if (iid == llvm::Intrinsic::fshl) {
                out[i] = (i >= s) ? (*a)[i - s] : (*b)[vw - s + i];
              } else {
                out[i] = (i + s < vw) ? (*b)[i + s] : (*a)[i + s - vw];
              }
            }
            return finish(out);
          }
        }
        return finish(make_leaf(v));
      }

      auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
      if (!bo) return finish(make_leaf(v));
      const unsigned opc = bo->getOpcode();

      if (opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr) {
        auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
        if (!amt_ci || amt_ci->getValue().uge(vw)) return finish(make_leaf(v));
        ++cone_insts;
        const unsigned amt = static_cast<unsigned>(amt_ci->getZExtValue());
        auto src = self(self, bo->getOperand(0), depth + 1);
        if (!src) return fail();
        BitTTVec out{};
        for (unsigned i = 0; i < vw; ++i) {
          if (opc == llvm::Instruction::Shl) {
            out[i] = (i >= amt) ? (*src)[i - amt] : BitTT{kConstBit, 0x00u};
          } else {
            out[i] = (i + amt < vw) ? (*src)[i + amt] : BitTT{kConstBit, 0x00u};
          }
        }
        return finish(out);
      }

      if (opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
        auto a = self(self, bo->getOperand(0), depth + 1);
        auto b = self(self, bo->getOperand(1), depth + 1);
        if (!a || !b) return fail();
        BitTTVec out{};
        for (unsigned i = 0; i < vw; ++i) {
          const BitTT& ai = (*a)[i];
          const BitTT& bi = (*b)[i];
          if (opc == llvm::Instruction::And) {
            if (ai.tt == 0x00u || bi.tt == 0x00u) {
              out[i] = {kConstBit, 0x00u};
            } else if (ai.tt == 0xFFu) {
              out[i] = bi;
            } else if (bi.tt == 0xFFu) {
              out[i] = ai;
            } else if (ai.bit_pos != bi.bit_pos) {
              return fallback_leaf();
            } else {
              out[i] = norm_bit(ai.bit_pos, static_cast<uint8_t>(ai.tt & bi.tt));
            }
          } else if (opc == llvm::Instruction::Or) {
            if (ai.tt == 0xFFu || bi.tt == 0xFFu) {
              out[i] = {kConstBit, 0xFFu};
            } else if (ai.tt == 0x00u) {
              out[i] = bi;
            } else if (bi.tt == 0x00u) {
              out[i] = ai;
            } else if (ai.bit_pos != bi.bit_pos) {
              return fallback_leaf();
            } else {
              out[i] = norm_bit(ai.bit_pos, static_cast<uint8_t>(ai.tt | bi.tt));
            }
          } else {
            if (ai.tt == 0x00u) {
              out[i] = bi;
            } else if (bi.tt == 0x00u) {
              out[i] = ai;
            } else if (ai.tt == 0xFFu) {
              out[i] = norm_bit(bi.bit_pos, static_cast<uint8_t>(~bi.tt));
            } else if (bi.tt == 0xFFu) {
              out[i] = norm_bit(ai.bit_pos, static_cast<uint8_t>(~ai.tt));
            } else if (ai.bit_pos != bi.bit_pos) {
              return fallback_leaf();
            } else {
              out[i] = norm_bit(ai.bit_pos, static_cast<uint8_t>(ai.tt ^ bi.tt));
            }
          }
        }
        ++cone_insts;
        return finish(out);
      }

      if (opc == llvm::Instruction::Add) {
        // Non-root `Add` with bit-disjoint operands acts as bitwise OR; otherwise treat as leaf.
        auto a = self(self, bo->getOperand(0), depth + 1);
        auto b = self(self, bo->getOperand(1), depth + 1);
        if (a && b) {
          BitTTVec out{};
          bool disjoint = true;
          for (unsigned i = 0; i < vw; ++i) {
            if ((*a)[i].tt == 0x00u) {
              out[i] = (*b)[i];
            } else if ((*b)[i].tt == 0x00u) {
              out[i] = (*a)[i];
            } else {
              disjoint = false;
              break;
            }
          }
          if (disjoint) {
            ++cone_insts;
            return finish(out);
          }
        }
        if (aborted) return fail();
        return fallback_leaf();
      }

      return finish(make_leaf(v));
    };

    auto res_opt = eval(eval, root, 0);
    if (!res_opt || aborted || cone_insts < 2 || bases.empty()) continue;
    const BitTTVec& res = *res_opt;

    llvm::SmallVector<const llvm::Value*, 3> all_bases_const(bases.begin(), bases.end());
    if (!can_safely_reread_bases(root, all_bases_const, {}, dt, frozen_cache)) continue;

    // Verify every bit `i in [0, full_w)` has `bit_pos == i` and matches `ref_tt` up to per-bit
    // inversion (`flip_mask`), OR all bits are constant.
    bool all_const = true;
    uint64_t const_val = 0;
    for (unsigned i = 0; i < full_w; ++i) {
      if (res[i].bit_pos != kConstBit) {
        all_const = false;
        break;
      }
      if (res[i].tt == 0xFFu) const_val |= (uint64_t{1} << i);
    }
    if (all_const) {
      root->replaceAllUsesWith(llvm::ConstantInt::get(root->getType(), const_val));
      llvm::RecursivelyDeleteTriviallyDeadInstructions(root);
      ++fused;
      continue;
    }

    uint8_t ref_tt = res[0].tt;
    if (res[0].bit_pos != 0) continue;
    uint64_t flip_mask = 0;
    bool uniform = true;
    for (unsigned i = 1; i < full_w; ++i) {
      if (res[i].bit_pos != i) {
        uniform = false;
        break;
      }
      if (res[i].tt == ref_tt) continue;
      if (res[i].tt == static_cast<uint8_t>(~ref_tt)) {
        flip_mask |= (uint64_t{1} << i);
        continue;
      }
      uniform = false;
      break;
    }
    if (!uniform) continue;

    // Prefer the polarity with fewer flipped bits (so all-inverted becomes `~f` with `flip_mask == 0`).
    if (static_cast<unsigned>(std::popcount(flip_mask)) > full_w / 2u) {
      ref_tt = static_cast<uint8_t>(~ref_tt);
      flip_mask = (~flip_mask) & low_mask(full_w);
    }

    // Compact unused variables from `bases` and remap `ref_tt` onto `[0, active_bases.size())`.
    llvm::SmallVector<llvm::Value*, 3> active_bases;
    llvm::SmallVector<unsigned, 3> old_var_of;
    auto depends_on = [](uint8_t tt, unsigned var) -> bool {
      const unsigned stride = 1u << var;
      for (unsigned m = 0; m < 8; ++m) {
        if ((m & stride) == 0 && (((tt >> m) & 1u) != ((tt >> (m | stride)) & 1u))) return true;
      }
      return false;
    };
    for (unsigned v_idx = 0; v_idx < bases.size(); ++v_idx) {
      if (depends_on(ref_tt, v_idx)) {
        active_bases.push_back(bases[v_idx]);
        old_var_of.push_back(v_idx);
      }
    }
    uint8_t compact_tt = 0;
    for (unsigned m = 0; m < 8; ++m) {
      unsigned old_m = 0;
      for (unsigned k = 0; k < active_bases.size(); ++k) {
        if ((m >> k) & 1u) old_m |= (1u << old_var_of[k]);
      }
      if ((ref_tt >> old_m) & 1u) compact_tt |= static_cast<uint8_t>(1u << m);
    }

    const unsigned op_cost = tt_op_cost(static_cast<unsigned>(active_bases.size()), compact_tt);
    if (op_cost == 0) continue;
    unsigned total_cost = op_cost + (flip_mask != 0 ? 1u : 0u);
    for (llvm::Value* b : active_bases) {
      if (b->getType()->getIntegerBitWidth() != full_w) ++total_cost;
    }
    if (total_cost >= cone_insts) continue;

    // Emit the minimal single-read-per-variable wide expression at `root`.
    // Freeze when replacing `root` directly with bare `active_bases[0]` (no intervening
    // instruction) and `root` has multiple uses or a cross-block use (e.g. inside a loop).
    const bool bare_identity = (active_bases.size() == 1 && compact_tt == 0xAAu && flip_mask == 0 &&
                                active_bases[0]->getType()->getIntegerBitWidth() == full_w);
    const llvm::Instruction* single_user =
        root->hasOneUse() ? llvm::dyn_cast<llvm::Instruction>(*root->user_begin()) : nullptr;
    const bool need_freeze = bare_identity && (!single_user || single_user->getParent() != root->getParent());
    llvm::IRBuilder<> B(root);
    llvm::SmallVector<llvm::Value*, 3> vals;
    for (llvm::Value* b : active_bases) {
      vals.push_back(resize_to_width(B, b, full_w, root, dt, need_freeze, frozen_cache));
    }
    llvm::Value* rep = nullptr;
    if (active_bases.size() == 1) {
      rep = (compact_tt == 0xAAu) ? vals[0] : B.CreateNot(vals[0]);
    } else if (active_bases.size() == 2) {
      switch (compact_tt) {
        case 0x88u:
          rep = B.CreateAnd(vals[0], vals[1]);
          break;
        case 0xEEu:
          rep = B.CreateOr(vals[0], vals[1]);
          break;
        case 0x66u:
          rep = B.CreateXor(vals[0], vals[1]);
          break;
        case 0x77u:
          rep = B.CreateNot(B.CreateAnd(vals[0], vals[1]));
          break;
        case 0x11u:
          rep = B.CreateNot(B.CreateOr(vals[0], vals[1]));
          break;
        case 0x99u:
          rep = B.CreateNot(B.CreateXor(vals[0], vals[1]));
          break;
        case 0x22u:
          rep = B.CreateAnd(vals[0], B.CreateNot(vals[1]));
          break;
        case 0x44u:
          rep = B.CreateAnd(B.CreateNot(vals[0]), vals[1]);
          break;
        case 0xBBu:
          rep = B.CreateOr(vals[0], B.CreateNot(vals[1]));
          break;
        case 0xDDu:
          rep = B.CreateOr(B.CreateNot(vals[0]), vals[1]);
          break;
        default:
          break;
      }
    } else if (active_bases.size() == 3) {
      switch (compact_tt) {
        case 0x96u:
          rep = B.CreateXor(B.CreateXor(vals[0], vals[1]), vals[2]);
          break;
        case 0x69u:
          rep = B.CreateNot(B.CreateXor(B.CreateXor(vals[0], vals[1]), vals[2]));
          break;
        case 0x80u:
          rep = B.CreateAnd(B.CreateAnd(vals[0], vals[1]), vals[2]);
          break;
        case 0x7Fu:
          rep = B.CreateNot(B.CreateAnd(B.CreateAnd(vals[0], vals[1]), vals[2]));
          break;
        case 0xFEu:
          rep = B.CreateOr(B.CreateOr(vals[0], vals[1]), vals[2]);
          break;
        case 0x01u:
          rep = B.CreateNot(B.CreateOr(B.CreateOr(vals[0], vals[1]), vals[2]));
          break;
        default:
          break;
      }
    }
    if (!rep) continue;
    if (flip_mask != 0) {
      rep = B.CreateXor(rep, llvm::ConstantInt::get(B.getIntNTy(full_w), flip_mask));
    }
    root->replaceAllUsesWith(rep);
    llvm::RecursivelyDeleteTriviallyDeadInstructions(root);
    ++fused;
  }

  return fused;
}

/// Fuses multi-digit reassembled carry/borrow ripple chains (`add`/`sub`, including complemented
/// and constant operands) across arbitrary digit width `d in {2, 4, 8, 16}` into wide scalar ops.
uint32_t fuse_digit_lanes(llvm::Function& F, const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                          FreezeCache& frozen_cache) {
  uint32_t fused = 0;
  std::vector<llvm::Instruction*> candidates;
  for (auto& BB : F) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          bo && (bo->getOpcode() == llvm::Instruction::Or || bo->getOpcode() == llvm::Instruction::Add) &&
          bo->getType()->isIntegerTy()) {
        const unsigned w = bo->getType()->getIntegerBitWidth();
        if (w == 8 || w == 16 || w == 32 || w == 64) {
          candidates.push_back(bo);
        }
      }
    }
  }

  // Process bottom-up (largest/final reassembly instructions first) so outer roots fuse cleanly.
  std::reverse(candidates.begin(), candidates.end());
  llvm::SmallVector<llvm::WeakTrackingVH, 32> cand_handles;
  cand_handles.reserve(candidates.size());
  for (llvm::Instruction* c : candidates)
    cand_handles.push_back(c);

  auto record_dead = [&](llvm::Instruction* r) {
    llvm::RecursivelyDeleteTriviallyDeadInstructions(r);
    tracker.clear();
  };

  for (llvm::WeakTrackingVH& vh : cand_handles) {
    auto* root = llvm::dyn_cast_or_null<llvm::Instruction>(static_cast<llvm::Value*>(vh));
    if (!root || root->use_empty()) continue;
    std::vector<LaneTerm> lanes;
    if (!collect_disjoint_lanes(root, lanes)) continue;
    const unsigned full_w = root->getType()->getIntegerBitWidth();
    const unsigned d = lanes[0].width;

    llvm::SmallPtrSet<const llvm::Value*, 8> known_1bit_flags;
    auto is_proven_1bit = [&](llvm::Value* v) -> bool {
      return v && (known_1bit_flags.contains(v) || has_zero_bits_above(v, 1, tracker));
    };

    // Peels `zext` unconditionally, and peels `trunc` ONLY when the pre-trunc value is already
    // proven to hold a 1-bit `{0, 1}` flag (so `same_flag_value` never conflates a truncated
    // 1-bit carry with an unmasked wider value).
    auto unwrap_flag_preserving = [&](llvm::Value* v) -> llvm::Value* {
      while (v) {
        if (auto* z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
          v = z->getOperand(0);
        } else if (auto* t = llvm::dyn_cast<llvm::TruncInst>(v); t && is_proven_1bit(t->getOperand(0))) {
          v = t->getOperand(0);
        } else {
          break;
        }
      }
      return v;
    };

    // Peels outer `zext`/`trunc` wrappers around a candidate carry/borrow expression whose inner
    // producer (`lshr sum, d` / `select 1, 0` / `icmp`) is immediately verified to be in `{0, 1}`.
    auto unwrap_candidate_flag = [](llvm::Value* v) -> llvm::Value* {
      while (v) {
        if (auto* z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
          v = z->getOperand(0);
        } else if (auto* t = llvm::dyn_cast<llvm::TruncInst>(v)) {
          v = t->getOperand(0);
        } else {
          break;
        }
      }
      return v;
    };

    auto same_flag_value = [&](llvm::Value* x, llvm::Value* y) -> bool {
      llvm::Value* ux = unwrap_flag_preserving(x);
      llvm::Value* uy = unwrap_flag_preserving(y);
      if (ux == uy) return true;
      auto* lx = llvm::dyn_cast<llvm::BinaryOperator>(ux);
      auto* ly = llvm::dyn_cast<llvm::BinaryOperator>(uy);
      if (lx && ly && lx->getOpcode() == llvm::Instruction::LShr && ly->getOpcode() == llvm::Instruction::LShr) {
        return lx->getOperand(0) == ly->getOperand(0) && lx->getOperand(1) == ly->getOperand(1) &&
               (is_known_defined(lx->getOperand(0), frozen_cache.known_defined) ||
                llvm::isGuaranteedNotToBeUndefOrPoison(lx->getOperand(0), nullptr, root, &dt) ||
                (lx->hasOneUse() && ly->hasOneUse()));
      }
      return false;
    };

    // --- Carry-ripple addition (`[~]x + ([~]y | C) [+ cin0]`) ---
    {
      auto flatten_add_terms = [](llvm::BinaryOperator* bo, llvm::SmallVectorImpl<llvm::Value*>& terms) -> bool {
        if (!bo || bo->getOpcode() != llvm::Instruction::Add) return false;
        terms.push_back(bo->getOperand(0));
        terms.push_back(bo->getOperand(1));
        for (size_t i = 0; i < terms.size();) {
          if (auto* sub = llvm::dyn_cast<llvm::BinaryOperator>(terms[i]);
              sub && sub->getOpcode() == llvm::Instruction::Add && terms.size() < 3) {
            terms[i] = sub->getOperand(0);
            terms.push_back(sub->getOperand(1));
          } else {
            ++i;
          }
        }
        return terms.size() >= 2 && terms.size() <= 3;
      };

      // Matches a flattened add expression against expected `(op_a, op_b_or_const, expect_cin_opt)`.
      // When `b_is_const` is true, `op_b` is a constant digit (omitted when 0), and `out_const_digit`
      // receives the matched digit.
      auto match_expected_add = [&](llvm::BinaryOperator* bo, unsigned shift, bool require_zero_ext,
                                    const DigitOperand& expect_a, const DigitOperand& expect_b, bool b_is_const,
                                    std::optional<uint64_t> expect_const_digit, llvm::Value* expect_cin,
                                    bool require_cin, llvm::Value*& out_cin, uint64_t& out_const_digit) -> bool {
        llvm::SmallVector<llvm::Value*, 4> terms;
        if (!flatten_add_terms(bo, terms)) return false;

        // Try matching each term as `A`, `B` (or const digit), and `cin`.
        auto try_assign = [&](int idx_a, int idx_b, int idx_c) -> bool {
          DigitOperand da;
          if (!match_digit_operand(terms[static_cast<size_t>(idx_a)], shift, d, require_zero_ext, false, tracker, da) ||
              !da.same_source(expect_a)) {
            return false;
          }
          uint64_t cdig = 0;
          if (b_is_const) {
            if (idx_b >= 0) {
              DigitOperand db;
              if (!match_digit_operand(terms[static_cast<size_t>(idx_b)], shift, d, require_zero_ext, true, tracker,
                                       db) ||
                  !db.is_const()) {
                return false;
              }
              cdig = db.const_digit;
            }
            if (expect_const_digit && cdig != *expect_const_digit) return false;
          } else {
            if (idx_b < 0) return false;
            DigitOperand db;
            if (!match_digit_operand(terms[static_cast<size_t>(idx_b)], shift, d, require_zero_ext, false, tracker,
                                     db) ||
                !db.same_source(expect_b)) {
              return false;
            }
          }
          llvm::Value* cin_v = (idx_c >= 0) ? terms[static_cast<size_t>(idx_c)] : nullptr;
          if (require_cin && !cin_v) return false;
          if (cin_v && require_zero_ext && !is_proven_1bit(cin_v)) return false;
          if (expect_cin) {
            if (!cin_v || !same_flag_value(cin_v, expect_cin)) return false;
          } else if (!require_cin && cin_v) {
            return false;
          }
          out_cin = cin_v;
          out_const_digit = cdig;
          return true;
        };

        const int n = static_cast<int>(terms.size());
        if (n == 2) {
          if (b_is_const) {
            // Either `A + const_digit` (no cin) or `A + cin` (const_digit == 0).
            if (require_cin || expect_cin) {
              if (try_assign(0, -1, 1) || try_assign(1, -1, 0)) return true;
            } else {
              if (try_assign(0, 1, -1) || try_assign(1, 0, -1)) return true;
            }
          } else {
            if (!require_cin && !expect_cin) {
              if (try_assign(0, 1, -1) || try_assign(1, 0, -1)) return true;
            }
          }
          return false;
        }
        // `n == 3`: try all 6 permutations of `(idx_a, idx_b, idx_c)`.
        for (int ia = 0; ia < 3; ++ia) {
          for (int ib = 0; ib < 3; ++ib) {
            if (ib == ia) continue;
            const int ic = 3 - ia - ib;
            if (try_assign(ia, ib, ic)) return true;
          }
        }
        return false;
      };

      auto is_carry_of = [&](llvm::Value* cin, unsigned prev_shift, const DigitOperand& expect_a,
                             const DigitOperand& expect_b, bool b_is_const, uint64_t prev_const_digit,
                             llvm::Value* expect_prev_cin) -> bool {
        if (!cin) return false;
        llvm::Value* c = unwrap_candidate_flag(cin);
        if (auto* and1 = llvm::dyn_cast<llvm::BinaryOperator>(c); and1 && and1->getOpcode() == llvm::Instruction::And) {
          auto* m1 = llvm::dyn_cast<llvm::ConstantInt>(and1->getOperand(1));
          llvm::Value* sub = and1->getOperand(0);
          if (!m1) {
            m1 = llvm::dyn_cast<llvm::ConstantInt>(and1->getOperand(0));
            sub = and1->getOperand(1);
          }
          if (m1 && m1->isOne()) c = unwrap_candidate_flag(sub);
        }
        auto accept_carry = [&]() -> bool {
          known_1bit_flags.insert(cin);
          known_1bit_flags.insert(c);
          return true;
        };
        auto check_carry_sum = [&](llvm::Value* sum_v) -> bool {
          if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(sum_v);
              fr && llvm::isGuaranteedNotToBeUndefOrPoison(fr->getOperand(0), nullptr, fr, &dt)) {
            sum_v = fr->getOperand(0);
          }
          auto* add_bo = llvm::dyn_cast<llvm::BinaryOperator>(sum_v);
          if (!add_bo || add_bo->getType()->getIntegerBitWidth() < d + 1u) return false;
          llvm::Value* dummy_cin = nullptr;
          uint64_t dummy_cdig = 0;
          return match_expected_add(add_bo, prev_shift, /*require_zero_ext=*/true, expect_a, expect_b, b_is_const,
                                    b_is_const ? std::optional<uint64_t>(prev_const_digit) : std::nullopt,
                                    expect_prev_cin, /*require_cin=*/(expect_prev_cin != nullptr), dummy_cin,
                                    dummy_cdig);
        };
        // Pattern 1: `lshr (a + b [+ prev_cin]), d`
        if (auto* lshr = llvm::dyn_cast<llvm::BinaryOperator>(c);
            lshr && lshr->getOpcode() == llvm::Instruction::LShr) {
          auto* amt = llvm::dyn_cast<llvm::ConstantInt>(lshr->getOperand(1));
          if (!amt || amt->getValue() != d) return false;
          return check_carry_sum(lshr->getOperand(0)) && accept_carry();
        }
        // Pattern 2: `select (icmp uge/ugt (a + b [+ prev_cin]), 2^d / 2^d-1), 1, 0` or bare `icmp`.
        llvm::Value* cmp_v = c;
        if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(c)) {
          auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
          auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
          if (!ct || !cf || !ct->isOne() || !cf->isZero()) return false;
          cmp_v = sel->getCondition();
        }
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cmp_v)) {
          auto* lim = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1));
          if (lim && lim->getValue().getActiveBits() <= 64) {
            const uint64_t lv = lim->getZExtValue();
            const uint64_t pow_d = uint64_t{1} << d;
            if ((ic->getPredicate() == llvm::CmpInst::ICMP_UGE && lv == pow_d) ||
                (ic->getPredicate() == llvm::CmpInst::ICMP_UGT && lv == pow_d - 1u)) {
              return check_carry_sum(ic->getOperand(0)) && accept_carry();
            }
            // Pattern 3: `icmp ne (and sum, 2^d), 0` or `icmp eq (and sum, 2^d), 2^d`
            // (exact bit `d` test when `sum` is a sum of two zero-extended `d`-bit digits + optional 1-bit cin).
            if ((ic->getPredicate() == llvm::CmpInst::ICMP_NE && lv == 0) ||
                (ic->getPredicate() == llvm::CmpInst::ICMP_EQ && lv == pow_d)) {
              if (auto* and_bo = llvm::dyn_cast<llvm::BinaryOperator>(ic->getOperand(0));
                  and_bo && and_bo->getOpcode() == llvm::Instruction::And) {
                auto* mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(1));
                llvm::Value* sub = and_bo->getOperand(0);
                if (!mci) {
                  mci = llvm::dyn_cast<llvm::ConstantInt>(and_bo->getOperand(0));
                  sub = and_bo->getOperand(1);
                }
                if (mci && mci->getValue().getActiveBits() <= 64 && mci->getZExtValue() == pow_d) {
                  if (check_carry_sum(sub)) return accept_carry();
                }
              }
            }
            // InstCombine canonicalizes `(a_k + C) >= 2^d` to `a_k >= 2^d - C` / `a_k > 2^d - C - 1`
            // and `((~a_k) + C) >= 2^d` to `a_k < C` / `a_k <= C - 1` when `expect_prev_cin == nullptr`.
            if (b_is_const && !expect_prev_cin && prev_const_digit > 0 && prev_const_digit < pow_d) {
              DigitOperand da;
              if (match_digit_operand(ic->getOperand(0), prev_shift, d, /*require_zero_ext=*/true, false, tracker,
                                      da) &&
                  da.base == expect_a.base) {
                if (da.inverted == expect_a.inverted) {
                  const uint64_t thr = pow_d - prev_const_digit;
                  if ((ic->getPredicate() == llvm::CmpInst::ICMP_UGE && lv == thr) ||
                      (ic->getPredicate() == llvm::CmpInst::ICMP_UGT && lv == thr - 1u)) {
                    return accept_carry();
                  }
                } else {
                  if ((ic->getPredicate() == llvm::CmpInst::ICMP_ULT && lv == prev_const_digit) ||
                      (ic->getPredicate() == llvm::CmpInst::ICMP_ULE && lv == prev_const_digit - 1u)) {
                    return accept_carry();
                  }
                }
              }
            }
          }
        }
        return false;
      };

      // Extract candidate `(op_a, op_b, b_is_const, const_b0, cin0)` from lane 0.
      struct AddSeed {
        DigitOperand a;
        DigitOperand b;
        bool b_is_const = false;
        uint64_t const_b0 = 0;
        llvm::Value* cin0 = nullptr;
      };
      llvm::SmallVector<AddSeed, 4> seeds;
      if (llvm::BinaryOperator* bo0 = unwrap_lane_binop(lanes[0].expr, d)) {
        llvm::SmallVector<llvm::Value*, 4> t0;
        if (flatten_add_terms(bo0, t0)) {
          if (t0.size() == 2) {
            DigitOperand d0, d1;
            const bool m0 = match_digit_operand(t0[0], 0, d, false, true, tracker, d0);
            const bool m1 = match_digit_operand(t0[1], 0, d, false, true, tracker, d1);
            if (m0 && m1) {
              if (!d0.is_const() && !d1.is_const()) {
                seeds.push_back({d0, d1, false, 0, nullptr});
              } else if (!d0.is_const() && d1.is_const() && d1.const_digit != 0) {
                seeds.push_back({d0, {}, true, d1.const_digit, nullptr});
              } else if (d0.is_const() && !d1.is_const() && d0.const_digit != 0) {
                seeds.push_back({d1, {}, true, d0.const_digit, nullptr});
              }
            }
          } else if (t0.size() == 3) {
            for (int ic = 0; ic < 3; ++ic) {
              const int ia = (ic + 1) % 3;
              const int ib = (ic + 2) % 3;
              DigitOperand da, db;
              if (match_digit_operand(t0[static_cast<size_t>(ia)], 0, d, false, false, tracker, da) &&
                  match_digit_operand(t0[static_cast<size_t>(ib)], 0, d, false, false, tracker, db)) {
                llvm::Value* c0 = t0[static_cast<size_t>(ic)];
                const bool c0_is_one = llvm::isa<llvm::ConstantInt>(c0) && llvm::cast<llvm::ConstantInt>(c0)->isOne();
                const bool c0_is_bit = !llvm::isa<llvm::ConstantInt>(c0) && dominates_inst(c0, root, dt) &&
                                       has_zero_bits_above(c0, 1, tracker);
                if (c0_is_one || c0_is_bit) {
                  seeds.push_back({da, db, false, 0, c0});
                  break;
                }
              }
            }
          }
        }
      }

      bool fused_add = false;
      for (const AddSeed& seed : seeds) {
        if (!seed.a.base || seed.a.base->getType()->getIntegerBitWidth() < full_w ||
            !dominates_inst(seed.a.base, root, dt)) {
          continue;
        }
        if (!seed.b_is_const && (!seed.b.base || seed.b.base->getType()->getIntegerBitWidth() < full_w ||
                                 !dominates_inst(seed.b.base, root, dt))) {
          continue;
        }
        known_1bit_flags.clear();
        if (seed.cin0) known_1bit_flags.insert(seed.cin0);
        bool all_ok = true;
        llvm::Value* prev_cin = seed.cin0;
        uint64_t prev_cdig = seed.const_b0;
        uint64_t full_const_b = seed.const_b0;
        for (size_t i = 1; i < lanes.size() && all_ok; ++i) {
          llvm::BinaryOperator* boi = unwrap_lane_binop(lanes[i].expr, d);
          llvm::Value* cin_i = nullptr;
          uint64_t cdig_i = 0;
          if (!boi ||
              !match_expected_add(boi, lanes[i].shift, /*require_zero_ext=*/false, seed.a, seed.b, seed.b_is_const,
                                  std::nullopt, nullptr, /*require_cin=*/true, cin_i, cdig_i) ||
              !is_carry_of(cin_i, lanes[i - 1].shift, seed.a, seed.b, seed.b_is_const, prev_cdig, prev_cin)) {
            all_ok = false;
            break;
          }
          if (seed.b_is_const) full_const_b |= (cdig_i << lanes[i].shift);
          prev_cin = cin_i;
          prev_cdig = cdig_i;
        }
        if (all_ok) {
          llvm::SmallVector<const llvm::Value*, 2> read_bases{seed.a.base};
          if (!seed.b_is_const) read_bases.push_back(seed.b.base);
          llvm::SmallVector<const llvm::Value*, 1> extra_stops;
          if (seed.cin0) extra_stops.push_back(seed.cin0);
          if (!can_safely_reread_bases(root, read_bases, extra_stops, dt, frozen_cache)) continue;
          llvm::IRBuilder<> B(root);
          const bool same_ab = (!seed.b_is_const && seed.a.base == seed.b.base);
          llvm::Value* base_av =
              resize_to_width(B, const_cast<llvm::Value*>(seed.a.base), full_w, root, dt, same_ab, frozen_cache);
          llvm::Value* av = seed.a.inverted ? B.CreateNot(base_av) : base_av;
          llvm::Value* bv = nullptr;
          if (seed.b_is_const) {
            bv = llvm::ConstantInt::get(B.getIntNTy(full_w), full_const_b & low_mask(full_w));
          } else {
            llvm::Value* base_bv = same_ab ? base_av
                                           : resize_to_width(B, const_cast<llvm::Value*>(seed.b.base), full_w, root, dt,
                                                             /*need_freeze=*/false, frozen_cache);
            bv = seed.b.inverted ? B.CreateNot(base_bv) : base_bv;
          }
          llvm::Value* rep = B.CreateAdd(av, bv);
          if (seed.cin0) {
            llvm::Value* cv = resize_to_width(B, seed.cin0, full_w, root, dt, /*need_freeze=*/false, frozen_cache);
            rep = B.CreateAdd(rep, cv);
          }
          root->replaceAllUsesWith(rep);
          record_dead(root);
          ++fused;
          fused_add = true;
          break;
        }
      }
      if (fused_add) continue;
    }

    // --- Borrow-ripple subtraction (`x - y`) ---
    {
      known_1bit_flags.clear();
      auto match_sub_lane = [&](llvm::Value* expr, unsigned shift, const llvm::Value*& out_a, const llvm::Value*& out_b,
                                llvm::Value*& out_bin) -> bool {
        llvm::BinaryOperator* bo = unwrap_lane_binop(expr, d);
        if (!bo || bo->getOpcode() != llvm::Instruction::Sub) return false;
        const llvm::Value* ba = nullptr;
        const llvm::Value* bb = nullptr;
        if (matches_bit_slice(bo->getOperand(0), shift, d, tracker, ba) &&
            matches_bit_slice(bo->getOperand(1), shift, d, tracker, bb)) {
          out_a = ba;
          out_b = bb;
          out_bin = nullptr;
          return true;
        }
        // `(a_k - b_k) - bin` or `(a_k - bin) - b_k`
        if (auto* inner = llvm::dyn_cast<llvm::BinaryOperator>(bo->getOperand(0));
            inner && inner->getOpcode() == llvm::Instruction::Sub) {
          if (matches_bit_slice(inner->getOperand(0), shift, d, tracker, ba) &&
              matches_bit_slice(inner->getOperand(1), shift, d, tracker, bb)) {
            out_a = ba;
            out_b = bb;
            out_bin = bo->getOperand(1);
            return true;
          }
          if (matches_bit_slice(inner->getOperand(0), shift, d, tracker, ba) &&
              matches_bit_slice(bo->getOperand(1), shift, d, tracker, bb)) {
            out_a = ba;
            out_b = bb;
            out_bin = inner->getOperand(1);
            return true;
          }
        }
        return false;
      };

      auto is_borrow_of = [&](llvm::Value* bin, unsigned prev_shift, const llvm::Value* expect_a,
                              const llvm::Value* expect_b, llvm::Value* expect_prev_bin) -> bool {
        if (!bin) return false;
        llvm::Value* b = unwrap_candidate_flag(bin);
        auto accept_borrow = [&]() -> bool {
          known_1bit_flags.insert(bin);
          known_1bit_flags.insert(b);
          return true;
        };
        if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(b)) {
          auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
          auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
          if (!ct || !cf || !ct->isOne() || !cf->isZero()) return false;
          b = sel->getCondition();
        }
        auto* ic = llvm::dyn_cast<llvm::ICmpInst>(b);
        if (!ic || ic->getPredicate() != llvm::CmpInst::ICMP_ULT) return false;
        const llvm::Value* pa = nullptr;
        const llvm::Value* pb = nullptr;
        if (!matches_exact_zero_ext_slice(ic->getOperand(0), prev_shift, d, tracker, pa) || pa != expect_a) {
          return false;
        }
        if (!expect_prev_bin) {
          return matches_exact_zero_ext_slice(ic->getOperand(1), prev_shift, d, tracker, pb) && pb == expect_b &&
                 accept_borrow();
        }
        // `a <u (b + prev_bin)` at width >= `d + 1` so `b + prev_bin` never wraps.
        if (ic->getOperand(1)->getType()->getIntegerBitWidth() < d + 1u) return false;
        auto* rhs_add = llvm::dyn_cast<llvm::BinaryOperator>(ic->getOperand(1));
        if (!rhs_add || rhs_add->getOpcode() != llvm::Instruction::Add) return false;
        for (int side = 0; side < 2; ++side) {
          if (matches_exact_zero_ext_slice(rhs_add->getOperand(side), prev_shift, d, tracker, pb) && pb == expect_b &&
              is_proven_1bit(rhs_add->getOperand(1 - side)) &&
              same_flag_value(rhs_add->getOperand(1 - side), expect_prev_bin)) {
            return accept_borrow();
          }
        }
        return false;
      };

      const llvm::Value* base_a = nullptr;
      const llvm::Value* base_b = nullptr;
      llvm::Value* bin0 = nullptr;
      if (match_sub_lane(lanes[0].expr, 0, base_a, base_b, bin0) && !bin0 &&
          base_a->getType()->getIntegerBitWidth() >= full_w && base_b->getType()->getIntegerBitWidth() >= full_w &&
          dominates_inst(base_a, root, dt) && dominates_inst(base_b, root, dt)) {
        bool all_ok = true;
        llvm::Value* prev_bin = nullptr;
        for (size_t i = 1; i < lanes.size() && all_ok; ++i) {
          const llvm::Value* a_i = nullptr;
          const llvm::Value* b_i = nullptr;
          llvm::Value* bin_i = nullptr;
          if (!match_sub_lane(lanes[i].expr, lanes[i].shift, a_i, b_i, bin_i) || a_i != base_a || b_i != base_b ||
              !is_borrow_of(bin_i, lanes[i - 1].shift, base_a, base_b, prev_bin)) {
            all_ok = false;
            break;
          }
          prev_bin = bin_i;
        }
        if (all_ok && can_safely_reread_bases(root, {base_a, base_b}, {}, dt, frozen_cache)) {
          llvm::IRBuilder<> B(root);
          const bool same_ab = (base_a == base_b);
          llvm::Value* av =
              resize_to_width(B, const_cast<llvm::Value*>(base_a), full_w, root, dt, same_ab, frozen_cache);
          llvm::Value* bv = same_ab ? av
                                    : resize_to_width(B, const_cast<llvm::Value*>(base_b), full_w, root, dt,
                                                      /*need_freeze=*/false, frozen_cache);
          root->replaceAllUsesWith(B.CreateSub(av, bv));
          record_dead(root);
          ++fused;
          continue;
        }
      }
    }
  }

  return fused;
}

/// Collapses multi-digit equality/inequality chains (`(a_0 == b_0) & (a_1 == b_1) & ...` or
/// `(a_0 != b_0) | (a_1 != b_1) | ...`) covering all `K` consecutive `d`-bit slices of two wide
/// dominating values `[0, W)` (`W in {8, 16, 32, 64}`) into one `icmp eq/ne iW`.
uint32_t fuse_digit_equalities(llvm::Function& F, const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                               FreezeCache& frozen_cache) {
  uint32_t fused = 0;
  std::vector<llvm::BinaryOperator*> roots;
  for (auto& BB : F) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          bo && bo->getType()->isIntegerTy(1) &&
          (bo->getOpcode() == llvm::Instruction::And || bo->getOpcode() == llvm::Instruction::Or)) {
        roots.push_back(bo);
      }
    }
  }
  std::reverse(roots.begin(), roots.end());
  llvm::SmallVector<llvm::WeakTrackingVH, 32> root_handles;
  root_handles.reserve(roots.size());
  for (llvm::BinaryOperator* r : roots)
    root_handles.push_back(r);

  for (llvm::WeakTrackingVH& vh : root_handles) {
    auto* root = llvm::dyn_cast_or_null<llvm::BinaryOperator>(static_cast<llvm::Value*>(vh));
    if (!root || root->use_empty()) continue;
    const unsigned opc = root->getOpcode();
    const llvm::CmpInst::Predicate want_pred =
        (opc == llvm::Instruction::And) ? llvm::CmpInst::ICMP_EQ : llvm::CmpInst::ICMP_NE;

    std::vector<llvm::ICmpInst*> cmps;
    std::vector<llvm::Value*> work{root};
    llvm::SmallPtrSet<llvm::Value*, 32> seen;
    bool ok = true;
    while (!work.empty() && ok) {
      llvm::Value* cur = work.back();
      work.pop_back();
      if (!seen.insert(cur).second) {
        ok = false;
        break;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur); bo && bo->getOpcode() == opc) {
        work.push_back(bo->getOperand(0));
        work.push_back(bo->getOperand(1));
        if (work.size() > 64) ok = false;
        continue;
      }
      if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur); ic && ic->getPredicate() == want_pred) {
        cmps.push_back(ic);
        continue;
      }
      ok = false;
    }
    if (!ok || cmps.size() < 2) continue;

    // Every compare must compare matching `d`-bit integer slices of either the same pair
    // `(base_a, base_b)` OR one base `base_a` against per-digit constants `const_k`.
    if (!cmps[0]->getOperand(0)->getType()->isIntegerTy()) continue;
    const unsigned d = cmps[0]->getOperand(0)->getType()->getIntegerBitWidth();
    if (d != 2 && d != 4 && d != 8 && d != 16) continue;
    const unsigned full_w = static_cast<unsigned>(cmps.size()) * d;
    if (full_w != 8 && full_w != 16 && full_w != 32 && full_w != 64) continue;

    const llvm::Value* base_a = nullptr;
    const llvm::Value* base_b = nullptr;
    bool rhs_is_const = false;
    uint64_t full_const = 0;
    std::vector<unsigned> shifts;
    shifts.reserve(cmps.size());

    auto extract_exact_slice = [&](llvm::Value* v, const llvm::Value*& base, unsigned& shift) -> bool {
      if (!v->getType()->isIntegerTy(d)) return false;
      auto m = extract_bit_slice(v, d, /*allow_inverted=*/false, tracker);
      if (!m) return false;
      base = m->base;
      shift = m->shift;
      return true;
    };

    for (llvm::ICmpInst* ic : cmps) {
      llvm::Value* op0 = ic->getOperand(0);
      llvm::Value* op1 = ic->getOperand(1);
      auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0);
      auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1);
      if (c0 && c1) {
        ok = false;
        break;
      }
      if (c0 || c1) {
        llvm::Value* var_op = c0 ? op1 : op0;
        llvm::ConstantInt* c_op = c0 ? c0 : c1;
        const llvm::Value* a = nullptr;
        unsigned sa = 0;
        if (!extract_exact_slice(var_op, a, sa) || sa + d > full_w) {
          ok = false;
          break;
        }
        if (!base_a) {
          base_a = a;
          rhs_is_const = true;
        } else if (!rhs_is_const || a != base_a) {
          ok = false;
          break;
        }
        full_const |= ((c_op->getZExtValue() & low_mask(d)) << sa);
        shifts.push_back(sa);
        continue;
      }
      const llvm::Value* a = nullptr;
      const llvm::Value* b = nullptr;
      unsigned sa = 0, sb = 0;
      if (rhs_is_const || !extract_exact_slice(op0, a, sa) || !extract_exact_slice(op1, b, sb) || sa != sb) {
        ok = false;
        break;
      }
      if (!base_a) {
        base_a = a;
        base_b = b;
      } else if (!((a == base_a && b == base_b) || (a == base_b && b == base_a))) {
        ok = false;
        break;
      }
      shifts.push_back(sa);
    }
    if (!ok || !base_a || base_a->getType()->getIntegerBitWidth() < full_w || !dominates_inst(base_a, root, dt)) {
      continue;
    }
    if (!rhs_is_const &&
        (!base_b || base_b->getType()->getIntegerBitWidth() < full_w || !dominates_inst(base_b, root, dt))) {
      continue;
    }

    std::sort(shifts.begin(), shifts.end());
    for (size_t i = 0; i < shifts.size(); ++i) {
      if (shifts[i] != i * d) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;

    llvm::SmallVector<const llvm::Value*, 2> read_bases{base_a};
    if (!rhs_is_const) read_bases.push_back(base_b);
    if (!can_safely_reread_bases(root, read_bases, {}, dt, frozen_cache)) continue;

    llvm::IRBuilder<> B(root);
    const bool same_ab = (!rhs_is_const && base_a == base_b);
    llvm::Value* av = resize_to_width(B, const_cast<llvm::Value*>(base_a), full_w, root, dt, same_ab, frozen_cache);
    llvm::Value* bv = rhs_is_const ? llvm::ConstantInt::get(B.getIntNTy(full_w), full_const & low_mask(full_w))
                                   : (same_ab ? av
                                              : resize_to_width(B, const_cast<llvm::Value*>(base_b), full_w, root, dt,
                                                                /*need_freeze=*/false, frozen_cache));
    root->replaceAllUsesWith(B.CreateICmp(want_pred, av, bv));
    llvm::RecursivelyDeleteTriviallyDeadInstructions(root);
    tracker.clear();
    ++fused;
  }

  return fused;
}

}  // namespace

uint32_t fold_luts(llvm::Module& mod, Arch arch, const OverlayMap* overlay, uint32_t max_combos) {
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

    for (unsigned round = 0; round < kMaxFixpointRounds; ++round) {
      uint32_t round_folded = 0;
      BitOriginTracker tracker(&dl, &frozen_cache);

      if (overlay) {
        const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch);
        std::vector<llvm::WeakTrackingVH> load_vhs;
        llvm::ReversePostOrderTraversal<llvm::Function*> rpot(&F);
        for (llvm::BasicBlock* BB : rpot) {
          if (!dt.isReachableFromEntry(BB)) continue;
          for (llvm::Instruction& I : *BB) {
            if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) load_vhs.push_back(li);
          }
        }

        // Analyze `root` as a single bounded LUT cone and attempt synthesis (falling back to
        // `out_best` for Myhill-Nerode state-chain collapse and known-bit propagation).
        auto try_synthesize_root = [&](llvm::Instruction* root, llvm::IRBuilder<>& B, uint64_t dem_mask,
                                       std::optional<LutTable>& out_best) -> llvm::Value* {
          auto tbl = analyze_lut_cone(root, arch, *overlay, target_writes, dl, dt, tracker, frozen_cache, max_combos);
          if (!tbl) return nullptr;
          if (llvm::Value* rep = synthesize_lut(*tbl, B, dt, frozen_cache, dem_mask)) {
            return rep;
          }
          out_best = std::move(*tbl);
          return nullptr;
        };

        auto replace_and_drop_freezes = [&](llvm::Instruction* orig, llvm::Value* rep,
                                            llvm::SmallVectorImpl<llvm::WeakTrackingVH>& dead) {
          frozen_cache.frozen.erase(orig);
          frozen_cache.known_defined.erase(orig);
          frozen_cache.known_defined.insert(rep);
          orig->replaceAllUsesWith(rep);
          llvm::SmallVector<llvm::FreezeInst*, 4> redundant_freezes;
          for (llvm::User* u : rep->users()) {
            if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(u)) redundant_freezes.push_back(fr);
          }
          for (llvm::FreezeInst* fr : redundant_freezes) {
            frozen_cache.known_defined.erase(fr);
            fr->replaceAllUsesWith(rep);
            dead.push_back(fr);
          }
        };

        llvm::SmallVector<llvm::WeakTrackingVH, 32> erased;

        // Forward RPO pass: fold earlier stages first so downstream carry stages see clean
        // `add`-defined 1-bit carries instead of over-inlining across stage boundaries.
        llvm::DenseMap<const llvm::LoadInst*, LutTable> unfolded_tables;
        for (llvm::WeakTrackingVH& vh : load_vhs) {
          auto* li = llvm::dyn_cast_or_null<llvm::LoadInst>(static_cast<llvm::Value*>(vh));
          if (!li || li->use_empty()) continue;
          const uint64_t user_dem = compute_demanded_bits_by_users(li);
          llvm::IRBuilder<> B(li);
          std::optional<LutTable> best_tbl;
          llvm::Value* rep = try_synthesize_root(li, B, user_dem, best_tbl);
          if (!rep && best_tbl) {
            rep = try_synthesize_state_chain(*best_tbl, unfolded_tables, B, dt, frozen_cache, user_dem);
          }
          if (!rep) {
            if (best_tbl) {
              const lut::LutKnownBits kb = lut::analyze_known_bits(best_tbl->values, best_tbl->out_bits);
              if (kb.known_zero != 0 || kb.known_one != 0) {
                tracker.set_known_bits(li, kb);
                round_folded += fold_const_known_bit_users(li, tracker, erased);
              }
              unfolded_tables.try_emplace(li, std::move(*best_tbl));
            }
            continue;
          }
          replace_and_drop_freezes(li, rep, erased);
          tracker.erase_known_bits(li);
          tracker.clear_memo();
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
                    cur->getOpcode() == llvm::Instruction::LShr || cur->getOpcode() == llvm::Instruction::Add ||
                    cur->getOpcode() == llvm::Instruction::Sub)) ||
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
            tracker.clear_memo();
            erased.push_back(ic);
            ++round_folded;
          }
        }

        for (llvm::WeakTrackingVH& vh : erased) {
          if (auto* li = llvm::dyn_cast_or_null<llvm::Instruction>(static_cast<llvm::Value*>(vh))) {
            llvm::RecursivelyDeleteTriviallyDeadInstructions(li);
          }
        }
      }

      // Reset `tracker` after load/bitwise rewrites so lane & comparison fusion see synthesized ops cleanly.
      round_folded += fuse_bit_parallel_ops(F, dt, frozen_cache);
      tracker.clear();
      round_folded += fuse_digit_lanes(F, dt, tracker, frozen_cache);
      tracker.clear();
      round_folded += collapse_slice_reductions(F, dt, tracker, frozen_cache);
      tracker.clear();
      round_folded += fuse_digit_equalities(F, dt, tracker, frozen_cache);

      total_folded += round_folded;
      if (round_folded == 0) break;
    }
  }

  return total_folded;
}

}  // namespace karyo::passes
