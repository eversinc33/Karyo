#include "fold_luts_internal.hpp"

#include <karyo/lut_synth.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Transforms/Utils/Local.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace karyo::passes::fold_luts_detail {

namespace {

using lut::low_mask;

// ---------------------------------------------------------------------------
// Radix-agnostic multi-digit lane fusion (bitwise, carry/borrow ripple, equality)
// ---------------------------------------------------------------------------

struct LaneTerm {
  llvm::Value* expr = nullptr;
  unsigned shift = 0;
  unsigned width = 0;
};

/// Returns true iff `a` and `b` have no overlapping potentially-1 bits within `mask` (so
/// `(a + b) & mask == (a | b) & mask` whenever `mask` is a contiguous low mask `2^k - 1`).
bool are_bits_disjoint_in_mask(llvm::Value* a, llvm::Value* b, uint64_t mask, BitOriginTracker& tracker) {
  if (!a || !b || !a->getType()->isIntegerTy() || !b->getType()->isIntegerTy()) return false;
  const unsigned aw = a->getType()->getIntegerBitWidth();
  const unsigned bw = b->getType()->getIntegerBitWidth();
  if (aw == 0 || aw > 64 || bw == 0 || bw > 64) return false;
  const BitVector64 ba = tracker.of(a);
  const BitVector64 bb = tracker.of(b);
  const unsigned lim = std::min<unsigned>(64u, std::max(aw, bw));
  for (unsigned i = 0; i < lim; ++i) {
    if (((mask >> i) & 1u) == 0) continue;
    const bool az = (i >= aw) || (ba[i].is_const() && ba[i].bit_idx == 0);
    const bool bz = (i >= bw) || (bb[i].is_const() && bb[i].bit_idx == 0);
    if (!az && !bz) return false;
  }
  return true;
}

/// Collects disjoint shifted lane terms combined by `or` / disjoint `add` into `root` (e.g.
/// `zext(lane0) | (zext(lane1) << d) | ...`). Returns false if lanes overlap or don't cleanly
/// cover `[0, total_bits)`.
bool collect_disjoint_lanes(llvm::Value* root, BitOriginTracker& tracker, std::vector<LaneTerm>& out) {
  if (!root || !root->getType()->isIntegerTy()) return false;
  const unsigned full_w = root->getType()->getIntegerBitWidth();
  if (full_w != 8 && full_w != 16 && full_w != 32 && full_w != 64) return false;

  auto is_disjoint_add_in_mask = [&](llvm::BinaryOperator* bo, uint64_t mask) -> bool {
    return bo->getOpcode() == llvm::Instruction::Add && ((mask + 1u) & mask) == 0 &&
           are_bits_disjoint_in_mask(bo->getOperand(0), bo->getOperand(1), mask, tracker);
  };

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
        const uint64_t sub_mask = cur_mask & low_mask(sub->getType()->getIntegerBitWidth());
        if (auto* sbo = llvm::dyn_cast<llvm::BinaryOperator>(sub);
            sbo && (sbo->getOpcode() == llvm::Instruction::Or || sbo->getOpcode() == llvm::Instruction::And ||
                    is_disjoint_add_in_mask(sbo, sub_mask))) {
          work.push_back({sub, sub_mask});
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
            sbo && (sbo->getOpcode() == llvm::Instruction::Or || is_disjoint_add_in_mask(sbo, next_mask))) {
          work.push_back({sub, next_mask});
          if (work.size() > 64) return false;
          continue;
        }
      }
    }

    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
        bo && (bo->getOpcode() == llvm::Instruction::Or || is_disjoint_add_in_mask(bo, cur_mask))) {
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

/// Proves `v` cannot be `undef` or `poison` at `ctx_inst` (including non-overflowing `add nuw/nsw`
/// carry sums) and returns a sound unsigned upper bound `<= low_mask(bitwidth(v))`. Fails closed on
/// all non-`Add` poison-generating flags (`disjoint`, `nneg`, `exact`, `trunc`/`shl`/`sub` wraps).
std::optional<uint64_t> prove_defined_max_u64(const llvm::Value* v, const llvm::Instruction* ctx_inst,
                                              const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                                              FreezeCache& frozen_cache, unsigned depth = 0) {
  if (!v || !v->getType()->isIntegerTy() || depth > 6) return std::nullopt;
  const unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return std::nullopt;
  const uint64_t full = low_mask(bw);

  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return ci->getZExtValue() & full;
  }

  auto tracker_upper_bound = [&]() -> uint64_t {
    const BitVector64 bv = tracker.of(v);
    uint64_t ub = 0;
    for (unsigned i = 0; i < bw; ++i) {
      if (!bv[i].is_const() || bv[i].bit_idx != 0) ub |= (uint64_t{1} << i);
    }
    return ub;
  };

  if (is_known_defined(v, frozen_cache.known_defined) ||
      llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, ctx_inst, &dt)) {
    return tracker_upper_bound();
  }

  if (llvm::isa<llvm::FreezeInst>(v)) {
    return tracker_upper_bound();
  }
  if (const auto* z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    if (z->hasNonNeg()) return std::nullopt;
    return prove_defined_max_u64(z->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1);
  }
  if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
    if (tr->hasNoUnsignedWrap() || tr->hasNoSignedWrap()) return std::nullopt;
    auto sb = prove_defined_max_u64(tr->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1);
    if (!sb) return std::nullopt;
    return (*sb <= full) ? *sb : full;
  }
  if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
    if (!prove_defined_max_u64(ic->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1) ||
        !prove_defined_max_u64(ic->getOperand(1), ctx_inst, dt, tracker, frozen_cache, depth + 1)) {
      return std::nullopt;
    }
    return 1u;
  }
  if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    if (!prove_defined_max_u64(sel->getCondition(), ctx_inst, dt, tracker, frozen_cache, depth + 1)) {
      return std::nullopt;
    }
    auto bt = prove_defined_max_u64(sel->getTrueValue(), ctx_inst, dt, tracker, frozen_cache, depth + 1);
    auto bf = prove_defined_max_u64(sel->getFalseValue(), ctx_inst, dt, tracker, frozen_cache, depth + 1);
    if (!bt || !bf) return std::nullopt;
    return std::max(*bt, *bf);
  }
  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    const unsigned opc = bo->getOpcode();
    if (opc == llvm::Instruction::Add) {
      auto b0 = prove_defined_max_u64(bo->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1);
      auto b1 = prove_defined_max_u64(bo->getOperand(1), ctx_inst, dt, tracker, frozen_cache, depth + 1);
      if (!b0 || !b1) return std::nullopt;
      const bool no_u_ov = (*b0 <= full - *b1);
      if (bo->hasNoUnsignedWrap() && !no_u_ov) return std::nullopt;
      if (bo->hasNoSignedWrap()) {
        if (bw < 2) return std::nullopt;
        const uint64_t s_max = low_mask(bw - 1u);
        if (*b0 > s_max || *b1 > s_max || *b0 > s_max - *b1) return std::nullopt;
      }
      return no_u_ov ? (*b0 + *b1) : full;
    }
    if (opc == llvm::Instruction::Sub) {
      if (bo->hasNoUnsignedWrap() || bo->hasNoSignedWrap()) return std::nullopt;
      if (!prove_defined_max_u64(bo->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1) ||
          !prove_defined_max_u64(bo->getOperand(1), ctx_inst, dt, tracker, frozen_cache, depth + 1)) {
        return std::nullopt;
      }
      return full;
    }
    if (opc == llvm::Instruction::And) {
      auto b0 = prove_defined_max_u64(bo->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1);
      auto b1 = prove_defined_max_u64(bo->getOperand(1), ctx_inst, dt, tracker, frozen_cache, depth + 1);
      if (!b0 || !b1) return std::nullopt;
      return std::min(*b0, *b1);
    }
    if (opc == llvm::Instruction::Xor) {
      if (!prove_defined_max_u64(bo->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1) ||
          !prove_defined_max_u64(bo->getOperand(1), ctx_inst, dt, tracker, frozen_cache, depth + 1)) {
        return std::nullopt;
      }
      return tracker_upper_bound();
    }
    if (opc == llvm::Instruction::Or) {
      if (const auto* pd = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo); pd && pd->isDisjoint()) {
        return std::nullopt;
      }
      if (!prove_defined_max_u64(bo->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1) ||
          !prove_defined_max_u64(bo->getOperand(1), ctx_inst, dt, tracker, frozen_cache, depth + 1)) {
        return std::nullopt;
      }
      return tracker_upper_bound();
    }
    if (opc == llvm::Instruction::LShr) {
      if (bo->isExact()) return std::nullopt;
      auto* amt = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
      if (!amt || amt->getValue().uge(bw)) return std::nullopt;
      auto b0 = prove_defined_max_u64(bo->getOperand(0), ctx_inst, dt, tracker, frozen_cache, depth + 1);
      if (!b0) return std::nullopt;
      return *b0 >> static_cast<unsigned>(amt->getZExtValue());
    }
  }
  return std::nullopt;
}

bool is_proven_no_poison_freeze(const llvm::FreezeInst* fr, const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                                FreezeCache& frozen_cache) {
  if (!fr) return false;
  return prove_defined_max_u64(fr->getOperand(0), fr, dt, tracker, frozen_cache).has_value();
}

}  // namespace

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
    if (!collect_disjoint_lanes(root, tracker, lanes)) continue;
    const unsigned full_w = root->getType()->getIntegerBitWidth();
    const unsigned d = lanes[0].width;

    auto peel_proven_freeze = [&](llvm::Value* v) -> llvm::Value* {
      while (auto* fr = llvm::dyn_cast_or_null<llvm::FreezeInst>(v)) {
        if (!is_proven_no_poison_freeze(fr, dt, tracker, frozen_cache)) break;
        v = fr->getOperand(0);
      }
      return v;
    };

    llvm::SmallPtrSet<const llvm::Value*, 8> known_1bit_flags;
    auto is_proven_1bit = [&](llvm::Value* v) -> bool {
      return v && (known_1bit_flags.contains(v) || has_zero_bits_above(v, 1, tracker));
    };

    // Peels `zext` and proven-defined `freeze` unconditionally, and peels `trunc` ONLY when the
    // pre-trunc value is already proven to hold a 1-bit `{0, 1}` flag (so `same_flag_value` never
    // conflates a truncated 1-bit carry with an unmasked wider value).
    auto unwrap_flag_preserving = [&](llvm::Value* v) -> llvm::Value* {
      while (v) {
        if (auto* z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
          v = z->getOperand(0);
        } else if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v);
                   fr && is_proven_no_poison_freeze(fr, dt, tracker, frozen_cache)) {
          v = fr->getOperand(0);
        } else if (auto* t = llvm::dyn_cast<llvm::TruncInst>(v); t && is_proven_1bit(t->getOperand(0))) {
          v = t->getOperand(0);
        } else {
          break;
        }
      }
      return v;
    };

    // Peels outer `zext`/`trunc`/proven-defined `freeze` wrappers around a candidate carry/borrow
    // expression whose inner producer (`lshr sum, d` / `select 1, 0` / `icmp`) is immediately
    // verified to be in `{0, 1}`.
    auto unwrap_candidate_flag = [&](llvm::Value* v) -> llvm::Value* {
      while (v) {
        if (auto* z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
          v = z->getOperand(0);
        } else if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v);
                   fr && is_proven_no_poison_freeze(fr, dt, tracker, frozen_cache)) {
          v = fr->getOperand(0);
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
        llvm::Value* ox = peel_proven_freeze(lx->getOperand(0));
        llvm::Value* oy = peel_proven_freeze(ly->getOperand(0));
        return ox == oy && lx->getOperand(1) == ly->getOperand(1) &&
               (prove_defined_max_u64(ox, root, dt, tracker, frozen_cache).has_value() ||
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

      struct SignedTerm {
        llvm::Value* val = nullptr;
        bool neg = false;
      };

      // Mod-`2^d` signed linear flattener for lane outputs (`require_zero_ext == false` ONLY):
      // expands `Add` / `Sub` / proven-defined `FreezeInst` into `<= 3` non-constant signed terms
      // plus a `d`-bit constant accumulator `out_const` (mod `2^d`).
      auto flatten_mod_d_linear = [&](llvm::Value* expr, llvm::SmallVectorImpl<SignedTerm>& non_consts,
                                      uint64_t& out_const) -> bool {
        const uint64_t d_mask = low_mask(d);
        out_const = 0;
        llvm::SmallVector<SignedTerm, 8> wl;
        wl.push_back({peel_proven_freeze(expr), false});
        unsigned steps = 0;
        while (!wl.empty()) {
          if (++steps > 16) return false;
          auto [cur_raw, neg] = wl.pop_back_val();
          llvm::Value* cur = peel_proven_freeze(cur_raw);
          if (!cur || !cur->getType()->isIntegerTy() || cur->getType()->getIntegerBitWidth() < d) return false;
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
            if (ci->getValue().getActiveBits() > 64) return false;
            const uint64_t cv = ci->getZExtValue() & d_mask;
            out_const = (neg ? (out_const - cv) : (out_const + cv)) & d_mask;
            continue;
          }
          if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur);
              bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub)) {
            const bool rhs_neg = (bo->getOpcode() == llvm::Instruction::Sub) ? !neg : neg;
            wl.push_back({bo->getOperand(1), rhs_neg});
            wl.push_back({bo->getOperand(0), neg});
            continue;
          }
          if (non_consts.size() >= 3) return false;
          non_consts.push_back({cur, neg});
        }
        return !non_consts.empty();
      };

      // Matches a flattened add expression against expected `(op_a, op_b_or_const, expect_cin_opt)`.
      // When `b_is_const` is true, `op_b` is a constant digit (omitted when 0), and `out_const_digit`
      // receives the matched digit. When `require_zero_ext` is false, also supports mod-`2^d`
      // `Add`/`Sub`/defined-`FreezeInst` canonicalizations via `-s == (~s) + 1 (mod 2^d)`.
      auto match_expected_add = [&](llvm::BinaryOperator* bo, unsigned shift, bool require_zero_ext,
                                    const DigitOperand& expect_a, const DigitOperand& expect_b, bool b_is_const,
                                    std::optional<uint64_t> expect_const_digit, llvm::Value* expect_cin,
                                    bool require_cin, llvm::Value*& out_cin, uint64_t& out_const_digit) -> bool {
        if (require_zero_ext) {
          llvm::SmallVector<llvm::Value*, 4> terms;
          if (!flatten_add_terms(bo, terms)) return false;

          auto try_assign = [&](int idx_a, int idx_b, int idx_c) -> bool {
            DigitOperand da;
            if (!match_digit_operand(terms[static_cast<size_t>(idx_a)], shift, d, true, false, tracker, da) ||
                !da.same_source(expect_a)) {
              return false;
            }
            uint64_t cdig = 0;
            if (b_is_const) {
              if (idx_b >= 0) {
                DigitOperand db;
                if (!match_digit_operand(terms[static_cast<size_t>(idx_b)], shift, d, true, true, tracker, db) ||
                    !db.is_const()) {
                  return false;
                }
                cdig = db.const_digit;
              }
              if (expect_const_digit && cdig != *expect_const_digit) return false;
            } else {
              if (idx_b < 0) return false;
              DigitOperand db;
              if (!match_digit_operand(terms[static_cast<size_t>(idx_b)], shift, d, true, false, tracker, db) ||
                  !db.same_source(expect_b)) {
                return false;
              }
            }
            llvm::Value* cin_v = (idx_c >= 0) ? terms[static_cast<size_t>(idx_c)] : nullptr;
            if (require_cin && !cin_v) return false;
            if (cin_v && !is_proven_1bit(cin_v)) return false;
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
              if (require_cin || expect_cin) {
                if (try_assign(0, -1, 1) || try_assign(1, -1, 0)) return true;
              } else {
                if (try_assign(0, 1, -1) || try_assign(1, 0, -1)) return true;
              }
            } else if (!require_cin && !expect_cin) {
              if (try_assign(0, 1, -1) || try_assign(1, 0, -1)) return true;
            }
            return false;
          }
          for (int ia = 0; ia < 3; ++ia) {
            for (int ib = 0; ib < 3; ++ib) {
              if (ib == ia) continue;
              const int ic = 3 - ia - ib;
              if (try_assign(ia, ib, ic)) return true;
            }
          }
          return false;
        }

        // Mod-`2^d` lane matching (`require_zero_ext == false`): allow `Add`/`Sub`/proven-defined `Freeze`.
        llvm::SmallVector<SignedTerm, 4> non_consts;
        uint64_t const_acc = 0;
        if (!flatten_mod_d_linear(bo, non_consts, const_acc)) return false;
        const uint64_t d_mask = low_mask(d);

        auto match_signed_digit = [&](const SignedTerm& st, const DigitOperand& expect, uint64_t& c_adj) -> bool {
          DigitOperand dm;
          if (!match_digit_operand(st.val, shift, d, /*require_zero_ext=*/false, /*allow_const=*/false, tracker, dm)) {
            return false;
          }
          if (st.neg) {
            dm.inverted = !dm.inverted;
            c_adj = (c_adj + 1u) & d_mask;
          }
          return dm.same_source(expect);
        };

        const int n = static_cast<int>(non_consts.size());
        if (b_is_const) {
          // Expect `A [+ cin] + cdig` (`n == 1` without cin, `n == 2` with positive cin).
          if (require_cin || expect_cin) {
            if (n != 2) return false;
            for (int ia = 0; ia < 2; ++ia) {
              const int ic = 1 - ia;
              if (non_consts[static_cast<size_t>(ic)].neg) continue;
              uint64_t cdig = const_acc;
              if (!match_signed_digit(non_consts[static_cast<size_t>(ia)], expect_a, cdig)) continue;
              if (expect_const_digit && cdig != *expect_const_digit) continue;
              llvm::Value* cin_v = non_consts[static_cast<size_t>(ic)].val;
              if (expect_cin && !same_flag_value(cin_v, expect_cin)) continue;
              out_cin = cin_v;
              out_const_digit = cdig;
              return true;
            }
            return false;
          }
          if (n != 1) return false;
          uint64_t cdig = const_acc;
          if (!match_signed_digit(non_consts[0], expect_a, cdig)) return false;
          if (expect_const_digit && cdig != *expect_const_digit) return false;
          out_cin = nullptr;
          out_const_digit = cdig;
          return true;
        }

        // Non-constant `B`: expect `A + B [+ cin]` with `const_acc` canceling to 0 (mod `2^d`).
        if (require_cin || expect_cin) {
          if (n != 3) return false;
          for (int ia = 0; ia < 3; ++ia) {
            for (int ib = 0; ib < 3; ++ib) {
              if (ib == ia) continue;
              const int ic = 3 - ia - ib;
              if (non_consts[static_cast<size_t>(ic)].neg) continue;
              uint64_t c_rem = const_acc;
              if (!match_signed_digit(non_consts[static_cast<size_t>(ia)], expect_a, c_rem)) continue;
              if (!match_signed_digit(non_consts[static_cast<size_t>(ib)], expect_b, c_rem)) continue;
              if (c_rem != 0) continue;
              llvm::Value* cin_v = non_consts[static_cast<size_t>(ic)].val;
              if (expect_cin && !same_flag_value(cin_v, expect_cin)) continue;
              out_cin = cin_v;
              out_const_digit = 0;
              return true;
            }
          }
          return false;
        }
        if (n != 2) return false;
        for (int ia = 0; ia < 2; ++ia) {
          const int ib = 1 - ia;
          uint64_t c_rem = const_acc;
          if (!match_signed_digit(non_consts[static_cast<size_t>(ia)], expect_a, c_rem)) continue;
          if (!match_signed_digit(non_consts[static_cast<size_t>(ib)], expect_b, c_rem)) continue;
          if (c_rem != 0) continue;
          out_cin = nullptr;
          out_const_digit = 0;
          return true;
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
          sum_v = peel_proven_freeze(sum_v);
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
            // At exact width `d` and `C == 2^(d-1)`, InstCombine further folds to signed sign-bit
            // comparisons (`icmp slt iD x, 0` / `icmp sge iD x, 0` / `icmp sgt iD x, -1`).
            if (b_is_const && !expect_prev_cin && prev_const_digit > 0 && prev_const_digit < pow_d) {
              DigitOperand da;
              if (match_digit_operand(ic->getOperand(0), prev_shift, d, /*require_zero_ext=*/true, false, tracker,
                                      da) &&
                  da.base == expect_a.base) {
                const uint64_t half_d = uint64_t{1} << (d - 1u);
                const bool exact_d_width = (ic->getOperand(0)->getType()->getIntegerBitWidth() == d);
                if (da.inverted == expect_a.inverted) {
                  const uint64_t thr = pow_d - prev_const_digit;
                  if ((ic->getPredicate() == llvm::CmpInst::ICMP_UGE && lv == thr) ||
                      (ic->getPredicate() == llvm::CmpInst::ICMP_UGT && lv == thr - 1u) ||
                      (exact_d_width && prev_const_digit == half_d && ic->getPredicate() == llvm::CmpInst::ICMP_SLT &&
                       lim->isZero())) {
                    return accept_carry();
                  }
                } else {
                  if ((ic->getPredicate() == llvm::CmpInst::ICMP_ULT && lv == prev_const_digit) ||
                      (ic->getPredicate() == llvm::CmpInst::ICMP_ULE && lv == prev_const_digit - 1u) ||
                      (exact_d_width && prev_const_digit == half_d &&
                       ((ic->getPredicate() == llvm::CmpInst::ICMP_SGE && lim->isZero()) ||
                        (ic->getPredicate() == llvm::CmpInst::ICMP_SGT && lim->isMinusOne())))) {
                    return accept_carry();
                  }
                }
              }
            }
          }
        }
        return false;
      };

      // Extract candidate `(op_a, op_b, b_is_const, const_b0, cin0, lane0_xor_fixup)` from lane 0.
      struct AddSeed {
        DigitOperand a;
        DigitOperand b;
        bool b_is_const = false;
        uint64_t const_b0 = 0;
        llvm::Value* cin0 = nullptr;
        uint64_t lane0_xor_fixup = 0;
      };
      llvm::SmallVector<AddSeed, 4> seeds;
      llvm::BinaryOperator* bo0 = unwrap_lane_binop(peel_proven_freeze(lanes[0].expr), d);
      if (!bo0 && lanes[0].expr) {
        if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(lanes[0].expr); tr && tr->getType()->isIntegerTy(d)) {
          bo0 = llvm::dyn_cast<llvm::BinaryOperator>(peel_proven_freeze(tr->getOperand(0)));
        }
      }
      if (bo0) {
        llvm::SmallVector<SignedTerm, 4> nc0;
        uint64_t c0_acc = 0;
        if (flatten_mod_d_linear(bo0, nc0, c0_acc)) {
          const uint64_t d_mask = low_mask(d);
          if (nc0.size() == 1) {
            DigitOperand d0;
            if (match_digit_operand(nc0[0].val, 0, d, false, false, tracker, d0)) {
              uint64_t cdig = c0_acc;
              if (nc0[0].neg) {
                d0.inverted = !d0.inverted;
                cdig = (cdig + 1u) & d_mask;
              }
              if (cdig != 0) seeds.push_back({d0, {}, true, cdig, nullptr, 0});
            }
          } else if (nc0.size() == 2) {
            DigitOperand d0, d1;
            const bool m0 = match_digit_operand(nc0[0].val, 0, d, false, false, tracker, d0);
            const bool m1 = match_digit_operand(nc0[1].val, 0, d, false, false, tracker, d1);
            if (m0 && m1) {
              uint64_t c_rem = c0_acc;
              if (nc0[0].neg) {
                d0.inverted = !d0.inverted;
                c_rem = (c_rem + 1u) & d_mask;
              }
              if (nc0[1].neg) {
                d1.inverted = !d1.inverted;
                c_rem = (c_rem + 1u) & d_mask;
              }
              if (c_rem == 0) {
                seeds.push_back({d0, d1, false, 0, nullptr, 0});
              } else if (c_rem == 1u) {
                llvm::Value* one_v = llvm::ConstantInt::get(bo0->getType(), 1u);
                seeds.push_back({d0, d1, false, 0, one_v, 0});
              }
            }
          } else if (nc0.size() == 3) {
            for (int ic = 0; ic < 3; ++ic) {
              if (nc0[static_cast<size_t>(ic)].neg) continue;
              const int ia = (ic + 1) % 3;
              const int ib = (ic + 2) % 3;
              DigitOperand da, db;
              if (match_digit_operand(nc0[static_cast<size_t>(ia)].val, 0, d, false, false, tracker, da) &&
                  match_digit_operand(nc0[static_cast<size_t>(ib)].val, 0, d, false, false, tracker, db)) {
                uint64_t c_rem = c0_acc;
                if (nc0[static_cast<size_t>(ia)].neg) {
                  da.inverted = !da.inverted;
                  c_rem = (c_rem + 1u) & d_mask;
                }
                if (nc0[static_cast<size_t>(ib)].neg) {
                  db.inverted = !db.inverted;
                  c_rem = (c_rem + 1u) & d_mask;
                }
                if (c_rem != 0) continue;
                llvm::Value* c0 = nc0[static_cast<size_t>(ic)].val;
                const bool c0_is_bit = !llvm::isa<llvm::ConstantInt>(c0) && dominates_inst(c0, root, dt) &&
                                       has_zero_bits_above(c0, 1, tracker);
                if (c0_is_bit) {
                  seeds.push_back({da, db, false, 0, c0, 0});
                  break;
                }
              }
            }
          }
        }
      }

      // Constant-hoisted Lane 0 (`(x_0 + 2^(d-1)) mod 2^d == x_0 ^ 2^(d-1)` and
      // `((~x_0) + 2^(d-1)) mod 2^d == x_0 ^ (2^(d-1) - 1)`): InstCombine can simplify Lane 0 to
      // `x_0 ^ m` (or bare `x_0` when `^ m` is hoisted into an outer `xor`). Emit the exact
      // compensating low-`d`-bit `xor` mask on the fused output.
      if (seeds.empty() && lanes[0].expr && lanes[0].expr->getType()->isIntegerTy() &&
          lanes[0].expr->getType()->getIntegerBitWidth() >= d) {
        const BitVector64 bv0 = tracker.of(lanes[0].expr);
        const llvm::Value* base0 = bv0[0].base;
        if (base0 && !llvm::isa<llvm::UndefValue>(base0) && !llvm::isa<llvm::PoisonValue>(base0) &&
            bv0[0].bit_idx == 0) {
          uint64_t m = bv0[0].inverted ? 1u : 0u;
          bool ok0 = true;
          for (unsigned bit = 1; bit < d; ++bit) {
            if (bv0[bit].base != base0 || bv0[bit].bit_idx != bit) {
              ok0 = false;
              break;
            }
            if (bv0[bit].inverted) m |= (uint64_t{1} << bit);
          }
          if (ok0) {
            const uint64_t half_d = uint64_t{1} << (d - 1u);
            seeds.push_back({DigitOperand{base0, false, 0}, {}, true, half_d, nullptr, m ^ half_d});
            seeds.push_back({DigitOperand{base0, true, 0}, {}, true, half_d, nullptr, m ^ (half_d - 1u)});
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
          llvm::BinaryOperator* boi = unwrap_lane_binop(peel_proven_freeze(lanes[i].expr), d);
          if (!boi && lanes[i].expr) {
            if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(lanes[i].expr); tr && tr->getType()->isIntegerTy(d)) {
              boi = llvm::dyn_cast<llvm::BinaryOperator>(peel_proven_freeze(tr->getOperand(0)));
            }
          }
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
          if (seed.lane0_xor_fixup != 0) {
            rep = B.CreateXor(rep, llvm::ConstantInt::get(B.getIntNTy(full_w), seed.lane0_xor_fixup));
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

}  // namespace karyo::passes::fold_luts_detail
