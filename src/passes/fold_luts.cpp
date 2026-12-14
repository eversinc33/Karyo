#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Support/KnownBits.h>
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

constexpr unsigned kMaxOriginDepth = 32;
constexpr unsigned kMaxFixpointRounds = 8;

/// Origin of a single bit: bit `bit_idx` of SSA value `base`, or constant bit `bit_idx` (0/1)
/// when `base == nullptr`.
struct BitOrigin {
  const llvm::Value* base = nullptr;
  unsigned bit_idx = 0;

  bool is_const() const { return base == nullptr; }
  bool operator==(const BitOrigin&) const = default;
};

using BitVector64 = std::array<BitOrigin, 64>;

/// Read-only bit-origin tracker across pure integer bit-movement ops (`ConstantInt`, `Trunc`,
/// `ZExt`, `And`, `Or`, disjoint `Add`, constant `Shl`/`LShr`). Never mutates IR or creates PHIs.
class BitOriginTracker {
 public:
  BitOriginTracker() = default;
  void clear() { memo_.clear(); }

  BitVector64 of(const llvm::Value* v, unsigned depth = 0) {
    if (auto it = memo_.find(v); it != memo_.end()) return it->second;
    if (depth > kMaxOriginDepth || !visiting_.insert(v).second) {
      return opaque(v);
    }
    BitVector64 res = compute(v, depth);
    visiting_.erase(v);
    memo_.try_emplace(v, res);
    return res;
  }

 private:
  static BitVector64 opaque(const llvm::Value* v) {
    BitVector64 out{};
    if (!v || !v->getType()->isIntegerTy()) return out;
    const unsigned w = std::min(64u, v->getType()->getIntegerBitWidth());
    for (unsigned i = 0; i < w; ++i) {
      out[i] = {v, i};
    }
    return out;
  }

  BitVector64 compute(const llvm::Value* v, unsigned depth) {
    BitVector64 out{};
    if (!v || !v->getType()->isIntegerTy()) return out;
    const unsigned full = v->getType()->getIntegerBitWidth();
    if (full == 0 || full > 64) return opaque(v);

    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
      return opaque(v);
    }
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      const uint64_t val = ci->getZExtValue();
      for (unsigned i = 0; i < full; ++i) {
        out[i] = {nullptr, static_cast<unsigned>((val >> i) & 1u)};
      }
      return out;
    }

    const auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (!inst) return opaque(v);

    if (llvm::isa<llvm::TruncInst>(inst) || llvm::isa<llvm::ZExtInst>(inst)) {
      const llvm::Value* src_v = inst->getOperand(0);
      if (!src_v->getType()->isIntegerTy() || src_v->getType()->getIntegerBitWidth() > 64) return opaque(v);
      const BitVector64 src = of(src_v, depth + 1);
      for (unsigned i = 0; i < full; ++i) {
        out[i] = src[i];
      }
      return out;
    }

    const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
    if (!bo) return opaque(v);

    const unsigned opc = bo->getOpcode();
    if (opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr) {
      const auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
      if (!amt_ci || amt_ci->getValue().uge(full)) return opaque(v);
      const unsigned amt = static_cast<unsigned>(amt_ci->getZExtValue());
      const BitVector64 src = of(bo->getOperand(0), depth + 1);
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
      const BitVector64 a = of(bo->getOperand(0), depth + 1);
      const BitVector64 b = of(bo->getOperand(1), depth + 1);
      const BitOrigin absorb{nullptr, is_and ? 0u : 1u};
      const BitOrigin neutral{nullptr, is_and ? 1u : 0u};
      for (unsigned i = 0; i < full; ++i) {
        if (a[i] == absorb || b[i] == absorb) {
          out[i] = absorb;
        } else if (a[i] == neutral) {
          out[i] = b[i];
        } else if (b[i] == neutral || a[i] == b[i]) {
          out[i] = a[i];
        } else {
          return opaque(v);
        }
      }
      return out;
    }

    if (opc == llvm::Instruction::Add) {
      // Addition is exact bitwise OR when at every bit position at least one operand is const 0.
      const BitVector64 a = of(bo->getOperand(0), depth + 1);
      const BitVector64 b = of(bo->getOperand(1), depth + 1);
      const BitOrigin zero{nullptr, 0u};
      for (unsigned i = 0; i < full; ++i) {
        if (a[i] == zero) {
          out[i] = b[i];
        } else if (b[i] == zero) {
          out[i] = a[i];
        } else {
          return opaque(v);
        }
      }
      return out;
    }

    return opaque(v);
  }

  llvm::DenseMap<const llvm::Value*, BitVector64> memo_;
  llvm::SmallPtrSet<const llvm::Value*, 32> visiting_;
};

inline uint64_t low_mask(unsigned bits) {
  return (bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1u);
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

/// One bounded bit-slice input extracted from an SSA value `val` (`(val >> src_lo) & mask(width)`),
/// contributing at bit position `offset_shift` (or multiplicative stride `stride`) in a LUT address.
struct LutInput {
  llvm::Value* val = nullptr;
  unsigned src_lo = 0;
  unsigned width = 0;  // 1..16
  unsigned offset_shift = 0;
  uint64_t min_val = 0;  // inclusive (0 for full bit-slice)
  uint64_t max_val = 0;  // inclusive ((1<<width)-1 for full bit-slice)
  bool is_full_slice = true;
};

struct LutTable {
  llvm::LoadInst* load = nullptr;
  unsigned out_bits = 0;
  llvm::SmallVector<LutInput, 3> inputs;
  /// Flattened table values in row-major order over `inputs` (`inputs[0]` outermost, last innermost).
  std::vector<uint64_t> values;
};

/// Decomposes a non-volatile `addrspace(1)` `LoadInst` pointer into `base_va + stride * index_val`
/// (or `base_va + byte_offset_val`). Returns `{base_va, index_val, stride}` on success.
std::optional<std::tuple<VA, llvm::Value*, uint64_t>> match_base_plus_index(llvm::Value* ptr,
                                                                            const llvm::DataLayout& dl, Arch arch) {
  if (!ptr) return std::nullopt;

  // Pattern 1: GEP from a constant `addrspace(1)` base pointer with a single dynamic index.
  if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr)) {
    if (gep->getPointerAddressSpace() != kTargetAS) return std::nullopt;
    auto base_va = ir::extract_const_target_va(gep->getPointerOperand(), dl, arch);
    if (!base_va) return std::nullopt;

    llvm::Type* cur_ty = gep->getSourceElementType();
    uint64_t const_off = 0;
    llvm::Value* dyn_idx = nullptr;
    uint64_t dyn_stride = 0;
    for (unsigned i = 1; i < gep->getNumOperands(); ++i) {
      llvm::Value* op = gep->getOperand(i);
      uint64_t elem_sz = 0;
      if (i == 1) {
        if (!cur_ty->isSized() || cur_ty->isScalableTy()) return std::nullopt;
        elem_sz = dl.getTypeAllocSize(cur_ty).getFixedValue();
      } else if (auto* arr_ty = llvm::dyn_cast<llvm::ArrayType>(cur_ty)) {
        cur_ty = arr_ty->getElementType();
        if (!cur_ty->isSized() || cur_ty->isScalableTy()) return std::nullopt;
        elem_sz = dl.getTypeAllocSize(cur_ty).getFixedValue();
      } else if (auto* st_ty = llvm::dyn_cast<llvm::StructType>(cur_ty)) {
        if (st_ty->isOpaque() || !st_ty->isSized()) return std::nullopt;
        auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op);
        if (!ci || ci->getValue().getActiveBits() > 32) return std::nullopt;
        const unsigned fidx = static_cast<unsigned>(ci->getZExtValue());
        if (fidx >= st_ty->getNumElements()) return std::nullopt;
        const uint64_t foff = dl.getStructLayout(st_ty)->getElementOffset(fidx);
        const_off += foff;
        cur_ty = st_ty->getElementType(fidx);
        continue;
      } else {
        return std::nullopt;
      }

      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op)) {
        if (ci->getValue().getSignificantBits() > 64) return std::nullopt;
        const_off += static_cast<uint64_t>(ci->getSExtValue()) * elem_sz;
      } else {
        if (dyn_idx || elem_sz == 0) return std::nullopt;
        dyn_idx = op;
        dyn_stride = elem_sz;
      }
    }
    if (!dyn_idx || !dyn_idx->getType()->isIntegerTy()) return std::nullopt;
    const unsigned idx_bits = dyn_idx->getType()->getIntegerBitWidth();
    const unsigned ptr_idx_bits = dl.getIndexSizeInBits(kTargetAS);
    if (idx_bits == 0 || idx_bits > ptr_idx_bits) return std::nullopt;
    // Narrow GEP indices are sign-extended by LLVM; only treat them as unsigned when provably non-negative.
    if (idx_bits < ptr_idx_bits && !llvm::computeKnownBits(dyn_idx, dl).isNonNegative()) {
      return std::nullopt;
    }
    const VA adj_base = ir::mask_va(*base_va + const_off, arch);
    return std::make_tuple(adj_base, dyn_idx, dyn_stride);
  }

  // Pattern 2: `inttoptr(base_va + offset)` or `inttoptr(base_va | offset)` (when disjoint).
  llvm::Value* int_addr = ir::unwrap_inttoptr_operand(ptr);
  const unsigned ptr_bits = dl.getPointerSizeInBits(kTargetAS);
  if (!int_addr || !int_addr->getType()->isIntegerTy(ptr_bits)) {
    return std::nullopt;
  }

  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(int_addr);
  if (!bo) return std::nullopt;
  const unsigned opc = bo->getOpcode();
  if (opc != llvm::Instruction::Add && opc != llvm::Instruction::Or) return std::nullopt;

  llvm::ConstantInt* base_ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
  llvm::Value* offset = bo->getOperand(1);
  if (!base_ci) {
    base_ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
    offset = bo->getOperand(0);
  }
  if (!base_ci || llvm::isa<llvm::Constant>(offset)) return std::nullopt;
  if (base_ci->getValue().getActiveBits() > 64) return std::nullopt;

  if (opc == llvm::Instruction::Or) {
    // Only treat `or base, offset` as `base + offset` when disjointness is provable.
    bool disjoint = false;
    if (auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo); pdo && pdo->isDisjoint()) {
      disjoint = true;
    } else {
      const llvm::KnownBits kb = llvm::computeKnownBits(offset, dl);
      if ((base_ci->getValue() & ~kb.Zero).isZero()) {
        disjoint = true;
      }
    }
    if (!disjoint) return std::nullopt;
  }

  return std::make_tuple(ir::mask_va(base_ci->getZExtValue(), arch), offset, uint64_t{1});
}

/// Attempts to recognize `li` as a provably-bounded constant-overlay LUT load (1 to 3 inputs,
/// Cartesian product size <= `max_combos`, zero aliasing writes, 100% constant-backed entries).
std::optional<LutTable> analyze_lut_load(llvm::LoadInst* li, Arch arch, const OverlayMap& overlay,
                                         const ir::TargetWriteSummary& target_writes, const llvm::DataLayout& dl,
                                         const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                                         uint32_t max_combos) {
  if (!li || li->isVolatile() || li->isAtomic()) return std::nullopt;
  if (li->getPointerAddressSpace() != kTargetAS) return std::nullopt;
  auto* int_ty = llvm::dyn_cast<llvm::IntegerType>(li->getType());
  if (!int_ty) return std::nullopt;
  const unsigned out_bits = int_ty->getBitWidth();
  if (out_bits != 8 && out_bits != 16 && out_bits != 32 && out_bits != 64) return std::nullopt;
  const uint64_t out_bytes = out_bits / 8;

  auto base_idx = match_base_plus_index(li->getPointerOperand(), dl, arch);
  if (!base_idx) return std::nullopt;
  auto [base_va, idx_val, stride] = *base_idx;

  // Unwrap constant multiply stride (`mul idx, C`) when `stride == 1` and `mul` operates at full
  // target pointer/index width (narrow `mul` wraps modulo 2^idx_bits before GEP sign-extension).
  const unsigned ptr_bits = dl.getPointerSizeInBits(kTargetAS);
  const unsigned ptr_idx_bits = dl.getIndexSizeInBits(kTargetAS);
  if (stride == 1 && ptr_bits == ptr_idx_bits) {
    if (auto* mbo = llvm::dyn_cast<llvm::BinaryOperator>(idx_val);
        mbo && mbo->getOpcode() == llvm::Instruction::Mul && mbo->getType()->isIntegerTy(ptr_bits)) {
      llvm::ConstantInt* sc = llvm::dyn_cast<llvm::ConstantInt>(mbo->getOperand(1));
      llvm::Value* sub = mbo->getOperand(0);
      if (!sc) {
        sc = llvm::dyn_cast<llvm::ConstantInt>(mbo->getOperand(0));
        sub = mbo->getOperand(1);
      }
      if (sc && sc->getValue().getActiveBits() <= 64 && sc->getZExtValue() > 0 && !llvm::isa<llvm::Constant>(sub)) {
        stride = sc->getZExtValue();
        idx_val = sub;
      }
    }
  }

  // First try bit-slice decomposition of `idx_val` (handles arbitrary packed 1D/2D/3D LUT indices).
  const BitVector64 bits = tracker.of(idx_val);
  uint64_t const_offset_bits = 0;
  llvm::SmallVector<LutInput, 4> slices;
  bool bit_decomp_ok = true;

  for (unsigned pos = 0; pos < 64;) {
    if (bits[pos].is_const()) {
      if (bits[pos].bit_idx != 0) const_offset_bits |= (uint64_t{1} << pos);
      ++pos;
      continue;
    }
    const llvm::Value* src_base = bits[pos].base;
    if (!src_base || llvm::isa<llvm::UndefValue>(src_base) || llvm::isa<llvm::PoisonValue>(src_base) ||
        !src_base->getType()->isIntegerTy() || src_base->getType()->getIntegerBitWidth() > 64 ||
        !dominates_inst(src_base, li, dt)) {
      bit_decomp_ok = false;
      break;
    }
    const unsigned src_lo = bits[pos].bit_idx;
    unsigned width = 1;
    while (pos + width < 64 && bits[pos + width].base == src_base && bits[pos + width].bit_idx == src_lo + width) {
      ++width;
    }
    if (width > 16 || slices.size() >= 3) {
      bit_decomp_ok = false;
      break;
    }
    LutInput in;
    in.val = const_cast<llvm::Value*>(src_base);
    in.src_lo = src_lo;
    in.width = width;
    in.offset_shift = pos;
    in.min_val = 0;
    in.max_val = (uint64_t{1} << width) - 1u;
    in.is_full_slice = true;
    slices.push_back(in);
    pos += width;
  }

  // Reject overlapping bit-slices of the same SSA value (their bits would be correlated, not independent).
  if (bit_decomp_ok) {
    for (size_t i = 0; i < slices.size(); ++i) {
      for (size_t j = i + 1; j < slices.size(); ++j) {
        if (slices[i].val != slices[j].val) continue;
        const unsigned a_lo = slices[i].src_lo;
        const unsigned a_hi = a_lo + slices[i].width;
        const unsigned b_lo = slices[j].src_lo;
        const unsigned b_hi = b_lo + slices[j].width;
        if (a_lo < b_hi && b_lo < a_hi) {
          bit_decomp_ok = false;
          break;
        }
      }
      if (!bit_decomp_ok) break;
    }
  }

  auto try_load_table = [&](llvm::SmallVector<LutInput, 3> inputs, uint64_t fixed_off,
                            uint64_t elem_stride) -> std::optional<LutTable> {
    if (inputs.empty()) return std::nullopt;
    uint64_t total_combos = 1;
    for (const LutInput& in : inputs) {
      const uint64_t span = (in.max_val - in.min_val) + 1u;
      if (span == 0 || span > max_combos || total_combos > max_combos / span) return std::nullopt;
      total_combos *= span;
    }

    LutTable tbl;
    tbl.load = li;
    tbl.out_bits = out_bits;
    tbl.inputs = std::move(inputs);
    tbl.values.resize(static_cast<size_t>(total_combos));

    const uint64_t addr_max = (arch == Arch::X86) ? 0xFFFFFFFFULL : std::numeric_limits<uint64_t>::max();
    llvm::SmallVector<uint64_t, 3> cur(tbl.inputs.size(), 0);
    for (uint64_t flat = 0; flat < total_combos; ++flat) {
      uint64_t rem = flat;
      for (int i = static_cast<int>(tbl.inputs.size()) - 1; i >= 0; --i) {
        const uint64_t span = (tbl.inputs[i].max_val - tbl.inputs[i].min_val) + 1u;
        cur[i] = tbl.inputs[i].min_val + (rem % span);
        rem /= span;
      }

      uint64_t raw_idx = fixed_off;
      for (size_t i = 0; i < tbl.inputs.size(); ++i) {
        if (tbl.inputs[i].offset_shift >= 64) return std::nullopt;
        raw_idx |= (cur[i] << tbl.inputs[i].offset_shift);
      }
      // Compute `va = base_va + raw_idx * elem_stride` cleanly with arch masking and end-of-space check.
      const uint64_t byte_off = raw_idx * elem_stride;
      const VA va = ir::mask_va(base_va + byte_off, arch);
      if (out_bytes > 1 && va > addr_max - (out_bytes - 1)) return std::nullopt;
      if (target_writes.may_alias(li, va, out_bytes)) return std::nullopt;
      auto cval = overlay.read_const_uint(va, out_bytes);
      if (!cval) return std::nullopt;
      tbl.values[static_cast<size_t>(flat)] = *cval & low_mask(out_bits);
    }
    return tbl;
  };

  if (bit_decomp_ok && !slices.empty()) {
    // Order slices canonically by descending bit-offset (outermost = highest bit field) so
    // `table[(a << d) | b]` presents `inputs = {a, b}` naturally.
    std::sort(slices.begin(), slices.end(),
              [](const LutInput& x, const LutInput& y) { return x.offset_shift > y.offset_shift; });
    llvm::SmallVector<LutInput, 3> ins;
    for (const auto& s : slices)
      ins.push_back(s);
    if (auto tbl = try_load_table(std::move(ins), const_offset_bits, stride)) {
      return tbl;
    }
  }

  // Fallback for non-bit-sliced bounded 1D indices (e.g. `urem %x, 5` or `select %c, 0, 3`):
  // use `ir::compute_value_range_native` to prove exact unsigned bounds `[lo, hi]`.
  if (!llvm::isa<llvm::Constant>(idx_val) && !llvm::isa<llvm::UndefValue>(idx_val) &&
      !llvm::isa<llvm::PoisonValue>(idx_val) && idx_val->getType()->isIntegerTy() &&
      idx_val->getType()->getIntegerBitWidth() <= 64 && dominates_inst(idx_val, li, dt)) {
    const llvm::ConstantRange cr = ir::compute_value_range_native(idx_val, dl, 12, nullptr, li->getParent());
    if (!cr.isEmptySet() && !cr.isFullSet() && !cr.isWrappedSet()) {
      const uint64_t lo = cr.getUnsignedMin().getZExtValue();
      const uint64_t hi = cr.getUnsignedMax().getZExtValue();
      if (hi >= lo && (hi - lo) < max_combos) {
        const unsigned need_w = (hi == 0) ? 1u : static_cast<unsigned>(std::bit_width(hi));
        if (need_w <= 16) {
          LutInput in;
          in.val = idx_val;
          in.src_lo = 0;
          in.width = idx_val->getType()->getIntegerBitWidth();
          in.offset_shift = 0;
          in.min_val = lo;
          in.max_val = hi;
          in.is_full_slice = (lo == 0 && hi == low_mask(in.width));
          llvm::SmallVector<LutInput, 3> ins{in};
          if (auto tbl = try_load_table(std::move(ins), 0, stride)) {
            return tbl;
          }
        }
      }
    }
  }

  return std::nullopt;
}

struct FreezeCache {
  llvm::DenseMap<llvm::Value*, llvm::Value*> frozen;
  llvm::SmallPtrSet<const llvm::Value*, 32> known_defined;
};

/// Context-insensitive memoized check proving `v` cannot be `undef` or `poison` anywhere it dominates,
/// even across deep (>6) flag-free chains synthesized by multi-digit carry/borrow LUT folds.
bool is_known_defined(const llvm::Value* v, llvm::SmallPtrSetImpl<const llvm::Value*>& known_defined,
                      unsigned depth = 0) {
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
llvm::Value* get_or_freeze_input(llvm::IRBuilder<>& B, llvm::Value* v, FreezeCache& frozen_cache) {
  if (is_known_defined(v, frozen_cache.known_defined)) {
    return v;
  }
  if (auto it = frozen_cache.frozen.find(v); it != frozen_cache.frozen.end()) {
    return it->second;
  }
  llvm::Value* fr = nullptr;
  if (auto* arg = llvm::dyn_cast<llvm::Argument>(v)) {
    llvm::BasicBlock& entry = arg->getParent()->getEntryBlock();
    llvm::BasicBlock::iterator ip = entry.getFirstNonPHIOrDbgOrAlloca();
    if (ip != entry.end()) {
      llvm::IRBuilder<> def_b(&entry, ip);
      fr = def_b.CreateFreeze(v);
      frozen_cache.frozen.try_emplace(v, fr);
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
      frozen_cache.frozen.try_emplace(v, fr);
    } else {
      fr = B.CreateFreeze(v);
    }
  } else {
    fr = B.CreateFreeze(v);
  }
  frozen_cache.known_defined.insert(fr);
  return fr;
}

/// Emits `(freeze(val) >> src_lo)` truncated/zexted to `target_bits`.
/// Always freezes inputs not guaranteed defined so replacing a concrete constant-memory `LoadInst`
/// never introduces unfrozen `undef` into multi-use consumers or branches.
llvm::Value* emit_input_slice(llvm::IRBuilder<>& B, const LutInput& in, unsigned target_bits,
                              const llvm::Instruction* ctx_inst, const llvm::DominatorTree& dt,
                              FreezeCache& frozen_cache) {
  llvm::Value* v = get_or_freeze_input(B, in.val, frozen_cache);
  const unsigned src_bits = v->getType()->getIntegerBitWidth();
  if (in.src_lo > 0) {
    v = B.CreateLShr(v, llvm::ConstantInt::get(v->getType(), in.src_lo));
  }
  llvm::Type* slice_ty = B.getIntNTy(in.width);
  if (in.is_full_slice && in.width < src_bits) {
    v = B.CreateTrunc(v, slice_ty);
  } else if (in.is_full_slice && in.width > src_bits) {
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

llvm::Value* emit_bool_2(llvm::IRBuilder<>& B, uint8_t tt4, llvm::Value* a, llvm::Value* b) {
  llvm::Type* ty = a->getType();
  switch (tt4 & 0xFu) {
    case 0x0:
      return llvm::ConstantInt::get(ty, 0);
    case 0x1:  // ~(a | b)
      return B.CreateNot(B.CreateOr(a, b));
    case 0x2:  // ~a & b
      return B.CreateAnd(B.CreateNot(a), b);
    case 0x3:  // ~a
      return B.CreateNot(a);
    case 0x4:  // a & ~b
      return B.CreateAnd(a, B.CreateNot(b));
    case 0x5:  // ~b
      return B.CreateNot(b);
    case 0x6:  // a ^ b
      return B.CreateXor(a, b);
    case 0x7:  // ~(a & b)
      return B.CreateNot(B.CreateAnd(a, b));
    case 0x8:  // a & b
      return B.CreateAnd(a, b);
    case 0x9:  // ~(a ^ b)
      return B.CreateNot(B.CreateXor(a, b));
    case 0xA:  // b
      return b;
    case 0xB:  // ~a | b
      return B.CreateOr(B.CreateNot(a), b);
    case 0xC:  // a
      return a;
    case 0xD:  // a | ~b
      return B.CreateOr(a, B.CreateNot(b));
    case 0xE:  // a | b
      return B.CreateOr(a, b);
    case 0xF:
      return llvm::ConstantInt::getAllOnesValue(ty);
    default:
      return nullptr;
  }
}

/// Wraps a `core_bits`-wide computed value into `out_bits` with constant upper bits `hi_bits`.
llvm::Value* widen_with_const_hi(llvm::IRBuilder<>& B, llvm::Value* core, unsigned out_bits, uint64_t hi_bits) {
  const unsigned core_bits = core->getType()->getIntegerBitWidth();
  llvm::Type* out_ty = B.getIntNTy(out_bits);
  llvm::Value* res = core;
  if (core_bits < out_bits) {
    res = B.CreateZExt(res, out_ty);
  } else if (core_bits > out_bits) {
    res = B.CreateTrunc(res, out_ty);
  }
  const uint64_t hi_mask = low_mask(out_bits) & ~low_mask(core_bits);
  if ((hi_bits & hi_mask) != 0) {
    res = B.CreateOr(res, llvm::ConstantInt::get(out_ty, hi_bits & hi_mask));
  }
  return res;
}

/// Synthesizes an exact 1-input LUT expression (verified across 100% of domain entries).
llvm::Value* synthesize_1d(const LutTable& tbl, llvm::IRBuilder<>& B, const llvm::DominatorTree& dt,
                           FreezeCache& frozen_cache) {
  const LutInput& in = tbl.inputs[0];
  const uint64_t lo = in.min_val;
  const uint64_t hi = in.max_val;
  const uint64_t n = (hi - lo) + 1u;
  const uint64_t out_mask = low_mask(tbl.out_bits);
  llvm::Type* out_ty = B.getIntNTy(tbl.out_bits);

  // 1. Constant table.
  const uint64_t first = tbl.values[0];
  if (std::all_of(tbl.values.begin(), tbl.values.end(), [&](uint64_t v) { return v == first; })) {
    return llvm::ConstantInt::get(out_ty, first);
  }

  // 2. Full bit-slice affine mod 2^d (or mod 2^out_bits): `k * x + c0`.
  if (in.is_full_slice && n >= 2) {
    const unsigned d = in.width;
    const uint64_t d_mask = low_mask(d);

    // 2a. Full-width affine `(k * zext(x) + c0) & out_mask`.
    {
      const uint64_t c0 = tbl.values[0];
      const uint64_t k = (tbl.values[1] - c0) & out_mask;
      bool ok = true;
      for (uint64_t x = 0; x < n; ++x) {
        if (((k * x + c0) & out_mask) != tbl.values[static_cast<size_t>(x)]) {
          ok = false;
          break;
        }
      }
      if (ok) {
        llvm::Value* xv = emit_input_slice(B, in, tbl.out_bits, tbl.load, dt, frozen_cache);
        llvm::Value* res = xv;
        if (k == 0) {
          res = llvm::ConstantInt::get(out_ty, c0);
        } else {
          if (k == out_mask) {
            res = B.CreateNeg(xv);
          } else if (k != 1) {
            res = B.CreateMul(xv, llvm::ConstantInt::get(out_ty, k));
          }
          if (c0 != 0) res = B.CreateAdd(res, llvm::ConstantInt::get(out_ty, c0));
        }
        return res;
      }
    }

    // 2b. Narrow `d`-bit affine + constant upper bits (`out_bits > d`).
    if (tbl.out_bits > d) {
      const uint64_t hi_mask = out_mask & ~d_mask;
      const uint64_t hi_bits = tbl.values[0] & hi_mask;
      const uint64_t c0 = tbl.values[0] & d_mask;
      const uint64_t k = (tbl.values[1] - c0) & d_mask;
      bool ok = true;
      for (uint64_t x = 0; x < n; ++x) {
        const uint64_t v = tbl.values[static_cast<size_t>(x)];
        if ((v & hi_mask) != hi_bits || ((k * x + c0) & d_mask) != (v & d_mask)) {
          ok = false;
          break;
        }
      }
      if (ok) {
        llvm::Value* xv = emit_input_slice(B, in, d, tbl.load, dt, frozen_cache);
        llvm::Type* d_ty = B.getIntNTy(d);
        llvm::Value* core = xv;
        if (k == d_mask) {
          core = B.CreateNeg(xv);
        } else if (k != 1) {
          core = B.CreateMul(xv, llvm::ConstantInt::get(d_ty, k));
        }
        if (c0 != 0) core = B.CreateAdd(core, llvm::ConstantInt::get(d_ty, c0));
        return widen_with_const_hi(B, core, tbl.out_bits, hi_bits);
      }
    }

    // 2c. Exact unary bitwise mask/xor: `(x ^ m) & mask | or_m` (specifically `x ^ c`, `x & c`, `x | c`).
    {
      const uint64_t c_xor = tbl.values[0];
      bool is_xor = true;
      for (uint64_t x = 0; x < n; ++x) {
        if (((x ^ c_xor) & out_mask) != tbl.values[static_cast<size_t>(x)]) {
          is_xor = false;
          break;
        }
      }
      if (is_xor) {
        llvm::Value* xv = emit_input_slice(B, in, tbl.out_bits, tbl.load, dt, frozen_cache);
        return B.CreateXor(xv, llvm::ConstantInt::get(out_ty, c_xor));
      }

      // Check `((x & and_m) | or_m) ^ xor_m` (bit-by-bit independent constant/copy/invert):
      // Each output bit j is either constant 0, constant 1, bit j of x, or ~bit j of x.
      uint64_t copy_mask = 0;
      uint64_t inv_mask = 0;
      uint64_t set1_mask = 0;
      bool bit_indep = true;
      for (unsigned j = 0; j < tbl.out_bits; ++j) {
        bool all_zero = true, all_one = true, eq_xj = (j < d), eq_nxj = (j < d);
        for (uint64_t x = 0; x < n; ++x) {
          const bool out_b = ((tbl.values[static_cast<size_t>(x)] >> j) & 1u) != 0;
          const bool in_b = (j < d) && (((x >> j) & 1u) != 0);
          if (out_b) all_zero = false;
          if (!out_b) all_one = false;
          if (eq_xj && out_b != in_b) eq_xj = false;
          if (eq_nxj && out_b == in_b) eq_nxj = false;
        }
        if (all_zero) continue;
        if (all_one) {
          set1_mask |= (uint64_t{1} << j);
        } else if (eq_xj) {
          copy_mask |= (uint64_t{1} << j);
        } else if (eq_nxj) {
          inv_mask |= (uint64_t{1} << j);
        } else {
          bit_indep = false;
          break;
        }
      }
      if (bit_indep) {
        llvm::Value* xv = emit_input_slice(B, in, tbl.out_bits, tbl.load, dt, frozen_cache);
        const uint64_t keep = copy_mask | inv_mask;
        llvm::Value* res = (keep == low_mask(d)) ? xv : B.CreateAnd(xv, llvm::ConstantInt::get(out_ty, keep));
        if (inv_mask != 0) res = B.CreateXor(res, llvm::ConstantInt::get(out_ty, inv_mask));
        if (set1_mask != 0) res = B.CreateOr(res, llvm::ConstantInt::get(out_ty, set1_mask));
        return res;
      }
    }
  }

  // 3. Collect unique values to recognize 2-value predicates (`icmp` / bit-test) or tiny select trees.
  llvm::SmallVector<std::pair<uint64_t, uint64_t>, 8> val_counts;
  for (uint64_t v : tbl.values) {
    bool found = false;
    for (auto& [val, cnt] : val_counts) {
      if (val == v) {
        ++cnt;
        found = true;
        break;
      }
    }
    if (!found) {
      if (val_counts.size() >= 8) {
        val_counts.clear();
        break;
      }
      val_counts.emplace_back(v, 1u);
    }
  }

  if (val_counts.size() == 2) {
    const uint64_t v0 = val_counts[0].first;
    const uint64_t v1 = val_counts[1].first;
    const unsigned cmp_bits = in.is_full_slice ? in.width : in.val->getType()->getIntegerBitWidth();

    // 3a. Single `icmp` predicate on `x` against a transition point `t`.
    llvm::SmallVector<uint64_t, 4> transitions;
    transitions.push_back(lo);
    transitions.push_back(hi);
    for (uint64_t i = 1; i < n; ++i) {
      if (tbl.values[static_cast<size_t>(i)] != tbl.values[static_cast<size_t>(i - 1)]) {
        transitions.push_back(lo + i);
        if (transitions.size() >= 8) break;
      }
    }
    static constexpr std::array<llvm::CmpInst::Predicate, 10> kPreds = {
        llvm::CmpInst::ICMP_EQ,  llvm::CmpInst::ICMP_NE,  llvm::CmpInst::ICMP_ULT, llvm::CmpInst::ICMP_ULE,
        llvm::CmpInst::ICMP_UGT, llvm::CmpInst::ICMP_UGE, llvm::CmpInst::ICMP_SLT, llvm::CmpInst::ICMP_SLE,
        llvm::CmpInst::ICMP_SGT, llvm::CmpInst::ICMP_SGE,
    };
    for (uint64_t t : transitions) {
      const llvm::APInt ap_t(cmp_bits, t);
      for (llvm::CmpInst::Predicate pred : kPreds) {
        bool ok = true;
        for (uint64_t i = 0; i < n; ++i) {
          const bool c = ir::eval_icmp_op(pred, llvm::APInt(cmp_bits, lo + i), ap_t);
          if ((c ? v1 : v0) != tbl.values[static_cast<size_t>(i)]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          llvm::Value* xv = emit_input_slice(B, in, cmp_bits, tbl.load, dt, frozen_cache);
          llvm::Value* cmp = B.CreateICmp(pred, xv, llvm::ConstantInt::get(B.getIntNTy(cmp_bits), ap_t));
          return B.CreateSelect(cmp, llvm::ConstantInt::get(out_ty, v1), llvm::ConstantInt::get(out_ty, v0));
        }
      }
    }

    // 3b. Single bit-mask test `(x & mask) == 0` -> `select(..., v1, v0)` or `(v0, v1)`.
    if (in.is_full_slice) {
      uint64_t zero_for_v1 = low_mask(in.width);
      uint64_t zero_for_v0 = low_mask(in.width);
      for (uint64_t i = 0; i < n; ++i) {
        const uint64_t x = lo + i;
        if (tbl.values[static_cast<size_t>(i)] == v1) {
          zero_for_v1 &= ~x;
        } else {
          zero_for_v0 &= ~x;
        }
      }
      for (auto [mask, match_val, other_val] :
           {std::make_tuple(zero_for_v1, v1, v0), std::make_tuple(zero_for_v0, v0, v1)}) {
        if (mask == 0) continue;
        bool ok = true;
        for (uint64_t i = 0; i < n; ++i) {
          const bool c = (((lo + i) & mask) == 0);
          if ((c ? match_val : other_val) != tbl.values[static_cast<size_t>(i)]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          llvm::Value* xv = emit_input_slice(B, in, cmp_bits, tbl.load, dt, frozen_cache);
          llvm::Type* cty = B.getIntNTy(cmp_bits);
          llvm::Value* masked = B.CreateAnd(xv, llvm::ConstantInt::get(cty, mask));
          llvm::Value* cmp = B.CreateICmpEQ(masked, llvm::ConstantInt::get(cty, 0));
          return B.CreateSelect(cmp, llvm::ConstantInt::get(out_ty, match_val),
                                llvm::ConstantInt::get(out_ty, other_val));
        }
      }
    }
  }

  // 4. Tiny decision-tree (`select` chain) when there are at most 4 non-default entries.
  if (!val_counts.empty()) {
    auto maj_it = std::max_element(val_counts.begin(), val_counts.end(),
                                   [](const auto& a, const auto& b) { return a.second < b.second; });
    const uint64_t def_val = maj_it->first;
    const uint64_t non_def = n - maj_it->second;
    if (non_def >= 1 && non_def <= 4) {
      const unsigned cmp_bits = in.is_full_slice ? in.width : in.val->getType()->getIntegerBitWidth();
      llvm::Value* xv = emit_input_slice(B, in, cmp_bits, tbl.load, dt, frozen_cache);
      llvm::Type* cty = B.getIntNTy(cmp_bits);
      llvm::Value* acc = llvm::ConstantInt::get(out_ty, def_val);
      for (uint64_t i = 0; i < n; ++i) {
        const uint64_t v = tbl.values[static_cast<size_t>(i)];
        if (v == def_val) continue;
        llvm::Value* eq = B.CreateICmpEQ(xv, llvm::ConstantInt::get(cty, lo + i));
        acc = B.CreateSelect(eq, llvm::ConstantInt::get(out_ty, v), acc);
      }
      return acc;
    }
  }

  return nullptr;
}

/// Synthesizes an exact 2-input LUT expression (verified across 100% of Cartesian product entries).
llvm::Value* synthesize_2d(const LutTable& tbl, llvm::IRBuilder<>& B, const llvm::DominatorTree& dt,
                           FreezeCache& frozen_cache) {
  const LutInput& in_a = tbl.inputs[0];
  const LutInput& in_b = tbl.inputs[1];
  if (!in_a.is_full_slice || !in_b.is_full_slice) return nullptr;
  const uint64_t na = uint64_t{1} << in_a.width;
  const uint64_t nb = uint64_t{1} << in_b.width;
  const uint64_t out_mask = low_mask(tbl.out_bits);
  llvm::Type* out_ty = B.getIntNTy(tbl.out_bits);

  auto at = [&](uint64_t a, uint64_t b) -> uint64_t { return tbl.values[static_cast<size_t>(a * nb + b)]; };

  // 0. Constant table.
  const uint64_t first = at(0, 0);
  if (std::all_of(tbl.values.begin(), tbl.values.end(), [&](uint64_t v) { return v == first; })) {
    return llvm::ConstantInt::get(out_ty, first);
  }

  // 1. Equal-width bit-parallel Boolean truth table (all 16 2-input bitwise ops across arbitrary width `d`).
  if (in_a.width == in_b.width) {
    const unsigned d = in_a.width;
    const uint64_t d_mask = low_mask(d);
    const uint64_t hi_mask = out_mask & ~d_mask;
    const uint64_t hi_bits = at(0, 0) & hi_mask;

    const uint8_t tt4 = static_cast<uint8_t>(((at(0, 0) & 1u) << 0) | ((at(0, 1) & 1u) << 1) | ((at(1, 0) & 1u) << 2) |
                                             ((at(1, 1) & 1u) << 3));
    bool bw_ok = true;
    for (uint64_t a = 0; a < na && bw_ok; ++a) {
      for (uint64_t b = 0; b < nb; ++b) {
        const uint64_t v = at(a, b);
        if ((v & hi_mask) != hi_bits) {
          bw_ok = false;
          break;
        }
        uint64_t expect = 0;
        for (unsigned bit = 0; bit < d; ++bit) {
          const unsigned idx2 = static_cast<unsigned>((((a >> bit) & 1u) << 1) | ((b >> bit) & 1u));
          if ((tt4 >> idx2) & 1u) expect |= (uint64_t{1} << bit);
        }
        if ((v & d_mask) != expect) {
          bw_ok = false;
          break;
        }
      }
    }
    if (bw_ok) {
      llvm::Value* av = emit_input_slice(B, in_a, d, tbl.load, dt, frozen_cache);
      llvm::Value* bv = emit_input_slice(B, in_b, d, tbl.load, dt, frozen_cache);
      llvm::Value* core = emit_bool_2(B, tt4, av, bv);
      return widen_with_const_hi(B, core, tbl.out_bits, hi_bits);
    }
  }

  // 2. Exact affine linear combination `(ka * a + kb * b + c0)` (full `out_bits` or narrow `d` bits).
  {
    const uint64_t c0 = at(0, 0);
    const uint64_t ka = (at(1, 0) - c0) & out_mask;
    const uint64_t kb = (at(0, 1) - c0) & out_mask;
    bool full_lin = true;
    for (uint64_t a = 0; a < na && full_lin; ++a) {
      for (uint64_t b = 0; b < nb; ++b) {
        if (((ka * a + kb * b + c0) & out_mask) != at(a, b)) {
          full_lin = false;
          break;
        }
      }
    }
    if (full_lin) {
      auto emit_term = [&](llvm::Value* v, uint64_t coeff) -> llvm::Value* {
        if (coeff == 0) return nullptr;
        if (coeff == 1) return v;
        if (coeff == out_mask) return B.CreateNeg(v);
        return B.CreateMul(v, llvm::ConstantInt::get(out_ty, coeff));
      };
      llvm::Value* av = (ka != 0) ? emit_input_slice(B, in_a, tbl.out_bits, tbl.load, dt, frozen_cache) : nullptr;
      llvm::Value* bv = (kb != 0) ? emit_input_slice(B, in_b, tbl.out_bits, tbl.load, dt, frozen_cache) : nullptr;
      llvm::Value* res = nullptr;
      if (av && bv && ka == 1 && kb == out_mask) {
        res = B.CreateSub(av, bv);
      } else if (av && bv && kb == 1 && ka == out_mask) {
        res = B.CreateSub(bv, av);
      } else {
        llvm::Value* ta = av ? emit_term(av, ka) : nullptr;
        llvm::Value* tb = bv ? emit_term(bv, kb) : nullptr;
        if (ta && tb) {
          res = B.CreateAdd(ta, tb);
        } else {
          res = ta ? ta : (tb ? tb : llvm::ConstantInt::get(out_ty, 0));
        }
      }
      if (c0 != 0) res = B.CreateAdd(res, llvm::ConstantInt::get(out_ty, c0));
      return res;
    }

    const unsigned d = std::max(in_a.width, in_b.width);
    if (tbl.out_bits > d) {
      const uint64_t d_mask = low_mask(d);
      const uint64_t hi_mask = out_mask & ~d_mask;
      const uint64_t hi_bits = at(0, 0) & hi_mask;
      const uint64_t c0_d = at(0, 0) & d_mask;
      const uint64_t ka_d = (at(1, 0) - c0_d) & d_mask;
      const uint64_t kb_d = (at(0, 1) - c0_d) & d_mask;
      bool narrow_lin = true;
      for (uint64_t a = 0; a < na && narrow_lin; ++a) {
        for (uint64_t b = 0; b < nb; ++b) {
          const uint64_t v = at(a, b);
          if ((v & hi_mask) != hi_bits || ((ka_d * a + kb_d * b + c0_d) & d_mask) != (v & d_mask)) {
            narrow_lin = false;
            break;
          }
        }
      }
      if (narrow_lin) {
        llvm::Type* d_ty = B.getIntNTy(d);
        auto emit_term = [&](llvm::Value* v, uint64_t coeff) -> llvm::Value* {
          if (coeff == 0) return nullptr;
          if (coeff == 1) return v;
          if (coeff == d_mask) return B.CreateNeg(v);
          return B.CreateMul(v, llvm::ConstantInt::get(d_ty, coeff));
        };
        llvm::Value* av = (ka_d != 0) ? emit_input_slice(B, in_a, d, tbl.load, dt, frozen_cache) : nullptr;
        llvm::Value* bv = (kb_d != 0) ? emit_input_slice(B, in_b, d, tbl.load, dt, frozen_cache) : nullptr;
        llvm::Value* core = nullptr;
        if (av && bv && ka_d == 1 && kb_d == d_mask) {
          core = B.CreateSub(av, bv);
        } else if (av && bv && kb_d == 1 && ka_d == d_mask) {
          core = B.CreateSub(bv, av);
        } else {
          llvm::Value* ta = av ? emit_term(av, ka_d) : nullptr;
          llvm::Value* tb = bv ? emit_term(bv, kb_d) : nullptr;
          if (ta && tb) {
            core = B.CreateAdd(ta, tb);
          } else {
            core = ta ? ta : (tb ? tb : llvm::ConstantInt::get(d_ty, 0));
          }
        }
        if (c0_d != 0) core = B.CreateAdd(core, llvm::ConstantInt::get(d_ty, c0_d));
        return widen_with_const_hi(B, core, tbl.out_bits, hi_bits);
      }
    }
  }

  // 3. Equal-width carry-out, borrow-out, product, and 2-input `icmp` predicates.
  if (in_a.width == in_b.width) {
    const unsigned d = in_a.width;
    const uint64_t d_mask = low_mask(d);

    // 3a. Product: `(a * b)` full, `(a * b) & d_mask`, or high-digit `(a * b) >> d`.
    {
      bool prod_full = true, prod_lo = true, prod_hi = true;
      for (uint64_t a = 0; a < na && (prod_full || prod_lo || prod_hi); ++a) {
        for (uint64_t b = 0; b < nb; ++b) {
          const uint64_t v = at(a, b);
          const uint64_t p = a * b;
          if ((p & out_mask) != v) prod_full = false;
          if ((p & d_mask) != v) prod_lo = false;
          if (((p >> d) & out_mask) != v) prod_hi = false;
        }
      }
      if (prod_full) {
        llvm::Value* av = emit_input_slice(B, in_a, tbl.out_bits, tbl.load, dt, frozen_cache);
        llvm::Value* bv = emit_input_slice(B, in_b, tbl.out_bits, tbl.load, dt, frozen_cache);
        return B.CreateMul(av, bv);
      }
      if (prod_lo) {
        llvm::Value* av = emit_input_slice(B, in_a, d, tbl.load, dt, frozen_cache);
        llvm::Value* bv = emit_input_slice(B, in_b, d, tbl.load, dt, frozen_cache);
        return widen_with_const_hi(B, B.CreateMul(av, bv), tbl.out_bits, 0);
      }
      if (prod_hi) {
        const unsigned wide = std::max(tbl.out_bits, d * 2u);
        llvm::Value* av = emit_input_slice(B, in_a, wide, tbl.load, dt, frozen_cache);
        llvm::Value* bv = emit_input_slice(B, in_b, wide, tbl.load, dt, frozen_cache);
        llvm::Value* hi_part = B.CreateLShr(B.CreateMul(av, bv), llvm::ConstantInt::get(B.getIntNTy(wide), d));
        return widen_with_const_hi(B, hi_part, tbl.out_bits, 0);
      }
    }

    // 3b. 2-value tables: carry-out `(a + b + c) >> d` or 2-input `icmp pred a, b`.
    uint64_t v0 = first;
    std::optional<uint64_t> v1;
    bool two_vals = true;
    for (uint64_t v : tbl.values) {
      if (v == v0) continue;
      if (!v1) {
        v1 = v;
      } else if (v != *v1) {
        two_vals = false;
        break;
      }
    }
    if (two_vals && v1) {
      // Carry out of `a + b + c` (c in {0, 1}).
      for (uint64_t cin : {uint64_t{0}, uint64_t{1}}) {
        for (auto [vt, vf] : {std::pair{*v1, v0}, std::pair{v0, *v1}}) {
          bool ok = true;
          for (uint64_t a = 0; a < na && ok; ++a) {
            for (uint64_t b = 0; b < nb; ++b) {
              const bool carry = ((a + b + cin) >= na);
              if ((carry ? vt : vf) != at(a, b)) {
                ok = false;
                break;
              }
            }
          }
          if (ok) {
            const unsigned wide = std::max(tbl.out_bits, d + 1u);
            llvm::Type* wty = B.getIntNTy(wide);
            llvm::Value* av = emit_input_slice(B, in_a, wide, tbl.load, dt, frozen_cache);
            llvm::Value* bv = emit_input_slice(B, in_b, wide, tbl.load, dt, frozen_cache);
            llvm::Value* sum = B.CreateAdd(av, bv);
            if (cin != 0) sum = B.CreateAdd(sum, llvm::ConstantInt::get(wty, cin));
            llvm::Value* cmp = B.CreateICmpUGE(sum, llvm::ConstantInt::get(wty, na));
            return B.CreateSelect(cmp, llvm::ConstantInt::get(out_ty, vt), llvm::ConstantInt::get(out_ty, vf));
          }
        }
      }

      // All 10 `ICmp` predicates on `(a, b)` (covers borrow `a <u b`, equality `a == b`, etc.).
      // Prefer `(vt = 1, vf = 0)` so boolean flag tables emit canonical `zext i1 (icmp ...)`.
      uint64_t cmp_vt = *v1;
      uint64_t cmp_vf = v0;
      if (v0 == 1 && *v1 == 0) {
        cmp_vt = 1;
        cmp_vf = 0;
      }
      static constexpr std::array<llvm::CmpInst::Predicate, 10> kPreds = {
          llvm::CmpInst::ICMP_EQ,  llvm::CmpInst::ICMP_NE,  llvm::CmpInst::ICMP_ULT, llvm::CmpInst::ICMP_ULE,
          llvm::CmpInst::ICMP_UGT, llvm::CmpInst::ICMP_UGE, llvm::CmpInst::ICMP_SLT, llvm::CmpInst::ICMP_SLE,
          llvm::CmpInst::ICMP_SGT, llvm::CmpInst::ICMP_SGE,
      };
      for (llvm::CmpInst::Predicate pred : kPreds) {
        bool ok = true;
        for (uint64_t a = 0; a < na && ok; ++a) {
          for (uint64_t b = 0; b < nb; ++b) {
            const bool c = ir::eval_icmp_op(pred, llvm::APInt(d, a), llvm::APInt(d, b));
            if ((c ? cmp_vt : cmp_vf) != at(a, b)) {
              ok = false;
              break;
            }
          }
        }
        if (ok) {
          llvm::Value* av = emit_input_slice(B, in_a, d, tbl.load, dt, frozen_cache);
          llvm::Value* bv = emit_input_slice(B, in_b, d, tbl.load, dt, frozen_cache);
          llvm::Value* cmp = B.CreateICmp(pred, av, bv);
          if (cmp_vt == 1 && cmp_vf == 0) {
            return B.CreateZExt(cmp, out_ty);
          }
          return B.CreateSelect(cmp, llvm::ConstantInt::get(out_ty, cmp_vt), llvm::ConstantInt::get(out_ty, cmp_vf));
        }
      }
    }
  }

  // 4. Asymmetric `(1-bit carry/flag, d-bit digit)` carry-out: `(k * digit + cin + c0) >> d`.
  auto try_carry_mul_const = [&](const LutInput& flag_in, const LutInput& dig_in, bool flag_first) -> llvm::Value* {
    if (flag_in.width != 1 || dig_in.width < 2) return nullptr;
    const unsigned d = dig_in.width;
    const uint64_t nd = uint64_t{1} << d;
    auto val_fc = [&](uint64_t f, uint64_t x) -> uint64_t { return flag_first ? at(f, x) : at(x, f); };

    // Try `val(f, x) == ((k * x + f + c0) >> d)` for small constants `k in [1, 16]`, `c0 in [0, 1]`.
    for (uint64_t k = 1; k <= 16; ++k) {
      for (uint64_t c0 : {uint64_t{0}, uint64_t{1}}) {
        bool ok = true;
        for (uint64_t f = 0; f < 2 && ok; ++f) {
          for (uint64_t x = 0; x < nd; ++x) {
            if ((((k * x + f + c0) >> d) & out_mask) != val_fc(f, x)) {
              ok = false;
              break;
            }
          }
        }
        if (ok) {
          const unsigned wide = std::max(tbl.out_bits, d + 5u);
          llvm::Type* wty = B.getIntNTy(wide);
          llvm::Value* fv = emit_input_slice(B, flag_in, wide, tbl.load, dt, frozen_cache);
          llvm::Value* dv = emit_input_slice(B, dig_in, wide, tbl.load, dt, frozen_cache);
          llvm::Value* acc = (k == 1) ? dv : B.CreateMul(dv, llvm::ConstantInt::get(wty, k));
          acc = B.CreateAdd(acc, fv);
          if (c0 != 0) acc = B.CreateAdd(acc, llvm::ConstantInt::get(wty, c0));
          llvm::Value* hi_part = B.CreateLShr(acc, llvm::ConstantInt::get(wty, d));
          return widen_with_const_hi(B, hi_part, tbl.out_bits, 0);
        }
      }
    }
    return nullptr;
  };
  if (llvm::Value* v = try_carry_mul_const(in_a, in_b, true)) return v;
  if (llvm::Value* v = try_carry_mul_const(in_b, in_a, false)) return v;

  return nullptr;
}

/// Synthesizes an exact 3-input LUT expression (verified across 100% of Cartesian product entries).
llvm::Value* synthesize_3d(const LutTable& tbl, llvm::IRBuilder<>& B, const llvm::DominatorTree& dt,
                           FreezeCache& frozen_cache) {
  const LutInput& i0 = tbl.inputs[0];
  const LutInput& i1 = tbl.inputs[1];
  const LutInput& i2 = tbl.inputs[2];
  if (!i0.is_full_slice || !i1.is_full_slice || !i2.is_full_slice) return nullptr;

  const uint64_t n0 = uint64_t{1} << i0.width;
  const uint64_t n1 = uint64_t{1} << i1.width;
  const uint64_t n2 = uint64_t{1} << i2.width;
  const uint64_t out_mask = low_mask(tbl.out_bits);
  llvm::Type* out_ty = B.getIntNTy(tbl.out_bits);

  auto at = [&](uint64_t x0, uint64_t x1, uint64_t x2) -> uint64_t {
    return tbl.values[static_cast<size_t>((x0 * n1 + x1) * n2 + x2)];
  };

  // 0. Constant table.
  const uint64_t first = at(0, 0, 0);
  if (std::all_of(tbl.values.begin(), tbl.values.end(), [&](uint64_t v) { return v == first; })) {
    return llvm::ConstantInt::get(out_ty, first);
  }

  // 1. Full adder / full subtractor (one 1-bit carry/borrow input + two `d`-bit digit inputs).
  auto try_add_sub_3d = [&](int c_pos, int a_pos, int b_pos) -> llvm::Value* {
    const LutInput& in_c = tbl.inputs[static_cast<size_t>(c_pos)];
    const LutInput& in_a = tbl.inputs[static_cast<size_t>(a_pos)];
    const LutInput& in_b = tbl.inputs[static_cast<size_t>(b_pos)];
    if (in_c.width != 1 || in_a.width != in_b.width || in_a.width < 2) return nullptr;
    const unsigned d = in_a.width;
    const uint64_t nd = uint64_t{1} << d;
    const uint64_t d_mask = low_mask(d);
    const uint64_t hi_mask = out_mask & ~d_mask;
    const uint64_t hi_bits = first & hi_mask;

    auto val_cab = [&](uint64_t c, uint64_t a, uint64_t b) -> uint64_t {
      uint64_t coords[3];
      coords[c_pos] = c;
      coords[a_pos] = a;
      coords[b_pos] = b;
      return at(coords[0], coords[1], coords[2]);
    };

    // 1a. Full add: `a + b + cin` (full `out_bits`, narrow `d` bits, or carry-out `(a+b+cin) >> d`).
    bool add_full = true, add_lo = true, add_carry = true;
    for (uint64_t c = 0; c < 2 && (add_full || add_lo || add_carry); ++c) {
      for (uint64_t a = 0; a < nd && (add_full || add_lo || add_carry); ++a) {
        for (uint64_t b = 0; b < nd; ++b) {
          const uint64_t v = val_cab(c, a, b);
          const uint64_t s = a + b + c;
          if ((s & out_mask) != v) add_full = false;
          if ((v & hi_mask) != hi_bits || (s & d_mask) != (v & d_mask)) add_lo = false;
          if (((s >> d) & out_mask) != v) add_carry = false;
        }
      }
    }
    if (add_full) {
      llvm::Value* av = emit_input_slice(B, in_a, tbl.out_bits, tbl.load, dt, frozen_cache);
      llvm::Value* bv = emit_input_slice(B, in_b, tbl.out_bits, tbl.load, dt, frozen_cache);
      llvm::Value* cv = emit_input_slice(B, in_c, tbl.out_bits, tbl.load, dt, frozen_cache);
      return B.CreateAdd(B.CreateAdd(av, bv), cv);
    }
    if (add_lo) {
      llvm::Value* av = emit_input_slice(B, in_a, d, tbl.load, dt, frozen_cache);
      llvm::Value* bv = emit_input_slice(B, in_b, d, tbl.load, dt, frozen_cache);
      llvm::Value* cv = emit_input_slice(B, in_c, d, tbl.load, dt, frozen_cache);
      return widen_with_const_hi(B, B.CreateAdd(B.CreateAdd(av, bv), cv), tbl.out_bits, hi_bits);
    }
    if (add_carry) {
      const unsigned wide = std::max(tbl.out_bits, d + 1u);
      llvm::Type* wty = B.getIntNTy(wide);
      llvm::Value* av = emit_input_slice(B, in_a, wide, tbl.load, dt, frozen_cache);
      llvm::Value* bv = emit_input_slice(B, in_b, wide, tbl.load, dt, frozen_cache);
      llvm::Value* cv = emit_input_slice(B, in_c, wide, tbl.load, dt, frozen_cache);
      llvm::Value* s = B.CreateAdd(B.CreateAdd(av, bv), cv);
      return widen_with_const_hi(B, B.CreateLShr(s, llvm::ConstantInt::get(wty, d)), tbl.out_bits, 0);
    }

    // 1b. Full sub: `a - b - bin` (narrow `d` bits, or borrow-out `(a < b + bin)`).
    bool sub_lo = true, sub_borrow = true;
    for (uint64_t c = 0; c < 2 && (sub_lo || sub_borrow); ++c) {
      for (uint64_t a = 0; a < nd && (sub_lo || sub_borrow); ++a) {
        for (uint64_t b = 0; b < nd; ++b) {
          const uint64_t v = val_cab(c, a, b);
          const uint64_t diff = (a - b - c) & d_mask;
          const uint64_t borrow = (a < b + c) ? 1u : 0u;
          if ((v & hi_mask) != hi_bits || diff != (v & d_mask)) sub_lo = false;
          if (borrow != v) sub_borrow = false;
        }
      }
    }
    if (sub_lo) {
      llvm::Value* av = emit_input_slice(B, in_a, d, tbl.load, dt, frozen_cache);
      llvm::Value* bv = emit_input_slice(B, in_b, d, tbl.load, dt, frozen_cache);
      llvm::Value* cv = emit_input_slice(B, in_c, d, tbl.load, dt, frozen_cache);
      return widen_with_const_hi(B, B.CreateSub(B.CreateSub(av, bv), cv), tbl.out_bits, hi_bits);
    }
    if (sub_borrow) {
      const unsigned wide = std::max(tbl.out_bits, d + 1u);
      llvm::Value* av = emit_input_slice(B, in_a, wide, tbl.load, dt, frozen_cache);
      llvm::Value* bv = emit_input_slice(B, in_b, wide, tbl.load, dt, frozen_cache);
      llvm::Value* cv = emit_input_slice(B, in_c, wide, tbl.load, dt, frozen_cache);
      llvm::Value* cmp = B.CreateICmpULT(av, B.CreateAdd(bv, cv));
      return B.CreateZExt(cmp, out_ty);
    }

    // 1c. Mux: `select(c, a, b)` or `select(c, b, a)`.
    bool mux_ab = true, mux_ba = true;
    for (uint64_t c = 0; c < 2 && (mux_ab || mux_ba); ++c) {
      for (uint64_t a = 0; a < nd && (mux_ab || mux_ba); ++a) {
        for (uint64_t b = 0; b < nd; ++b) {
          const uint64_t v = val_cab(c, a, b);
          if ((c ? a : b) != v) mux_ab = false;
          if ((c ? b : a) != v) mux_ba = false;
        }
      }
    }
    if (mux_ab || mux_ba) {
      llvm::Value* cv = emit_input_slice(B, in_c, 1, tbl.load, dt, frozen_cache);
      llvm::Value* av = emit_input_slice(B, in_a, tbl.out_bits, tbl.load, dt, frozen_cache);
      llvm::Value* bv = emit_input_slice(B, in_b, tbl.out_bits, tbl.load, dt, frozen_cache);
      return B.CreateSelect(cv, mux_ab ? av : bv, mux_ab ? bv : av);
    }
    return nullptr;
  };

  for (auto [cp, ap, bp] : {std::tuple{0, 1, 2}, std::tuple{0, 2, 1}, std::tuple{2, 0, 1}, std::tuple{2, 1, 0},
                            std::tuple{1, 0, 2}, std::tuple{1, 2, 0}}) {
    if (llvm::Value* v = try_add_sub_3d(cp, ap, bp)) return v;
  }

  // 2. Bit-parallel 3-input Boolean truth table when `i0.width == i1.width == i2.width == d`
  //    via exact Shannon expansion `(~x0 & f0(x1, x2)) | (x0 & f1(x1, x2))`.
  if (i0.width == i1.width && i1.width == i2.width) {
    const unsigned d = i0.width;
    const uint64_t d_mask = low_mask(d);
    const uint64_t hi_mask = out_mask & ~d_mask;
    const uint64_t hi_bits = first & hi_mask;

    uint8_t tt8 = 0;
    for (unsigned idx3 = 0; idx3 < 8; ++idx3) {
      const uint64_t x0 = (idx3 >> 2) & 1u;
      const uint64_t x1 = (idx3 >> 1) & 1u;
      const uint64_t x2 = idx3 & 1u;
      if (at(x0, x1, x2) & 1u) tt8 |= static_cast<uint8_t>(1u << idx3);
    }
    bool ok = true;
    for (uint64_t x0 = 0; x0 < n0 && ok; ++x0) {
      for (uint64_t x1 = 0; x1 < n1 && ok; ++x1) {
        for (uint64_t x2 = 0; x2 < n2; ++x2) {
          const uint64_t v = at(x0, x1, x2);
          if ((v & hi_mask) != hi_bits) {
            ok = false;
            break;
          }
          uint64_t expect = 0;
          for (unsigned bit = 0; bit < d; ++bit) {
            const unsigned idx3 =
                static_cast<unsigned>((((x0 >> bit) & 1u) << 2) | (((x1 >> bit) & 1u) << 1) | ((x2 >> bit) & 1u));
            if ((tt8 >> idx3) & 1u) expect |= (uint64_t{1} << bit);
          }
          if ((v & d_mask) != expect) {
            ok = false;
            break;
          }
        }
      }
    }
    if (ok) {
      const uint8_t f0 = tt8 & 0xFu;
      const uint8_t f1 = (tt8 >> 4) & 0xFu;
      llvm::Value* v0 = emit_input_slice(B, i0, d, tbl.load, dt, frozen_cache);
      llvm::Value* v1 = emit_input_slice(B, i1, d, tbl.load, dt, frozen_cache);
      llvm::Value* v2 = emit_input_slice(B, i2, d, tbl.load, dt, frozen_cache);
      llvm::Value* core = nullptr;
      if (f0 == f1) {
        core = emit_bool_2(B, f0, v1, v2);
      } else if (f1 == static_cast<uint8_t>((~f0) & 0xFu)) {
        core = B.CreateXor(v0, emit_bool_2(B, f0, v1, v2));
      } else {
        llvm::Value* lo_fn = emit_bool_2(B, f0, v1, v2);
        llvm::Value* hi_fn = emit_bool_2(B, f1, v1, v2);
        core = B.CreateOr(B.CreateAnd(B.CreateNot(v0), lo_fn), B.CreateAnd(v0, hi_fn));
      }
      return widen_with_const_hi(B, core, tbl.out_bits, hi_bits);
    }
  }

  return nullptr;
}

llvm::Value* synthesize_lut(const LutTable& tbl, llvm::IRBuilder<>& B, const llvm::DominatorTree& dt,
                            FreezeCache& frozen_cache) {
  if (tbl.inputs.size() == 1) return synthesize_1d(tbl, B, dt, frozen_cache);
  if (tbl.inputs.size() == 2) return synthesize_2d(tbl, B, dt, frozen_cache);
  if (tbl.inputs.size() == 3) return synthesize_3d(tbl, B, dt, frozen_cache);
  return nullptr;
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

  std::vector<llvm::Value*> work{root};
  llvm::SmallPtrSet<llvm::Value*, 32> seen;
  while (!work.empty()) {
    llvm::Value* v = work.back();
    work.pop_back();
    if (!seen.insert(v).second) return false;

    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
        bo && (bo->getOpcode() == llvm::Instruction::Or || bo->getOpcode() == llvm::Instruction::Add)) {
      work.push_back(bo->getOperand(0));
      work.push_back(bo->getOperand(1));
      if (work.size() > 64) return false;
      continue;
    }

    unsigned shift = 0;
    llvm::Value* cur = v;
    if (auto* shl = llvm::dyn_cast<llvm::BinaryOperator>(cur); shl && shl->getOpcode() == llvm::Instruction::Shl) {
      auto* ci = llvm::dyn_cast<llvm::ConstantInt>(shl->getOperand(1));
      if (!ci || ci->getValue().uge(full_w)) return false;
      shift = static_cast<unsigned>(ci->getZExtValue());
      cur = shl->getOperand(0);
    }

    unsigned lane_w = cur->getType()->getIntegerBitWidth();
    for (unsigned peel = 0; peel < 8; ++peel) {
      if (auto* zext = llvm::dyn_cast<llvm::ZExtInst>(cur)) {
        cur = zext->getOperand(0);
        lane_w = std::min(lane_w, cur->getType()->getIntegerBitWidth());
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
          const uint64_t m = mci->getZExtValue();
          if (m != 0 && ((m + 1u) & m) == 0) {
            lane_w = std::min(lane_w, static_cast<unsigned>(std::popcount(m)));
            cur = sub;
            continue;
          }
        }
      }
      break;
    }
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

/// Checks whether `v` equals the `d`-bit slice `(base >> expected_shift) & mask_d` using `tracker`.
bool matches_bit_slice(llvm::Value* v, unsigned expected_shift, unsigned d, BitOriginTracker& tracker,
                       const llvm::Value*& out_base) {
  if (!v || !v->getType()->isIntegerTy() || v->getType()->getIntegerBitWidth() < d) return false;
  const BitVector64 bv = tracker.of(v);
  const llvm::Value* base = bv[0].base;
  if (!base || llvm::isa<llvm::UndefValue>(base) || llvm::isa<llvm::PoisonValue>(base) ||
      bv[0].bit_idx != expected_shift) {
    return false;
  }
  for (unsigned i = 1; i < d; ++i) {
    if (bv[i].base != base || bv[i].bit_idx != expected_shift + i) return false;
  }
  out_base = base;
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
                             const llvm::Instruction* ctx_inst, const llvm::DominatorTree& dt, bool need_freeze) {
  if (need_freeze && !llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, ctx_inst, &dt)) {
    v = B.CreateFreeze(v);
  }
  const unsigned w = v->getType()->getIntegerBitWidth();
  if (w == target_bits) return v;
  llvm::Type* dst = B.getIntNTy(target_bits);
  return (w < target_bits) ? B.CreateZExt(v, dst) : B.CreateTrunc(v, dst);
}

/// Fuses multi-digit reassembled bitwise ops (`and`/`or`/`xor`/`not`) and carry/borrow ripple
/// chains (`add`/`sub`) across arbitrary digit width `d in {2, 4, 8, 16}` into wide scalar ops.
uint32_t fuse_digit_lanes(llvm::Function& F, const llvm::DominatorTree& dt, BitOriginTracker& tracker) {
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

    // --- Fusion A: Bitwise lane fusion (`and`, `or`, `xor`, unary `not`) ---
    {
      llvm::BinaryOperator* first_bo = unwrap_lane_binop(lanes[0].expr, d);
      if (first_bo) {
        const unsigned opc = first_bo->getOpcode();
        if (opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
          const llvm::Value* base_a = nullptr;
          const llvm::Value* base_b = nullptr;
          bool is_unary_not = false;

          // Check unary `xor slice, mask_d` (`~x`).
          if (opc == llvm::Instruction::Xor) {
            auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(first_bo->getOperand(1));
            llvm::Value* sub = first_bo->getOperand(0);
            if (!c1) {
              c1 = llvm::dyn_cast<llvm::ConstantInt>(first_bo->getOperand(0));
              sub = first_bo->getOperand(1);
            }
            if (c1 && c1->getValue().getActiveBits() <= 64 && (c1->getZExtValue() & low_mask(d)) == low_mask(d) &&
                matches_bit_slice(sub, 0, d, tracker, base_a) && base_a->getType()->getIntegerBitWidth() >= full_w) {
              bool all_ok = dominates_inst(base_a, root, dt);
              for (size_t i = 1; i < lanes.size() && all_ok; ++i) {
                llvm::BinaryOperator* bo = unwrap_lane_binop(lanes[i].expr, d);
                if (!bo || bo->getOpcode() != llvm::Instruction::Xor) {
                  all_ok = false;
                  break;
                }
                auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
                llvm::Value* s = bo->getOperand(0);
                if (!ci) {
                  ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
                  s = bo->getOperand(1);
                }
                const llvm::Value* bi = nullptr;
                if (!ci || ci->getValue().getActiveBits() > 64 || (ci->getZExtValue() & low_mask(d)) != low_mask(d) ||
                    !matches_bit_slice(s, lanes[i].shift, d, tracker, bi) || bi != base_a) {
                  all_ok = false;
                }
              }
              if (all_ok) {
                is_unary_not = true;
                llvm::IRBuilder<> B(root);
                llvm::Value* av =
                    resize_to_width(B, const_cast<llvm::Value*>(base_a), full_w, root, dt, /*need_freeze=*/false);
                root->replaceAllUsesWith(B.CreateNot(av));
                record_dead(root);
                ++fused;
                continue;
              }
            }
          }

          // Binary `and`/`or`/`xor` of two wide values `base_a`, `base_b`.
          if (!is_unary_not && matches_bit_slice(first_bo->getOperand(0), 0, d, tracker, base_a) &&
              matches_bit_slice(first_bo->getOperand(1), 0, d, tracker, base_b) &&
              base_a->getType()->getIntegerBitWidth() >= full_w && base_b->getType()->getIntegerBitWidth() >= full_w &&
              dominates_inst(base_a, root, dt) && dominates_inst(base_b, root, dt)) {
            bool all_ok = true;
            for (size_t i = 1; i < lanes.size() && all_ok; ++i) {
              llvm::BinaryOperator* bo = unwrap_lane_binop(lanes[i].expr, d);
              if (!bo || bo->getOpcode() != opc) {
                all_ok = false;
                break;
              }
              const llvm::Value* a_i = nullptr;
              const llvm::Value* b_i = nullptr;
              const bool direct = matches_bit_slice(bo->getOperand(0), lanes[i].shift, d, tracker, a_i) &&
                                  matches_bit_slice(bo->getOperand(1), lanes[i].shift, d, tracker, b_i) &&
                                  a_i == base_a && b_i == base_b;
              const bool swapped = !direct && matches_bit_slice(bo->getOperand(0), lanes[i].shift, d, tracker, b_i) &&
                                   matches_bit_slice(bo->getOperand(1), lanes[i].shift, d, tracker, a_i) &&
                                   a_i == base_a && b_i == base_b;
              if (!direct && !swapped) all_ok = false;
            }
            if (all_ok) {
              llvm::IRBuilder<> B(root);
              const bool same_ab = (base_a == base_b);
              llvm::Value* av = resize_to_width(B, const_cast<llvm::Value*>(base_a), full_w, root, dt, same_ab);
              llvm::Value* bv =
                  same_ab ? av : resize_to_width(B, const_cast<llvm::Value*>(base_b), full_w, root, dt, false);
              llvm::Value* rep = B.CreateBinOp(static_cast<llvm::Instruction::BinaryOps>(opc), av, bv);
              root->replaceAllUsesWith(rep);
              record_dead(root);
              ++fused;
              continue;
            }
          }
        }
      }
    }

    auto unwrap_zext_trunc = [](llvm::Value* v) -> llvm::Value* {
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
      llvm::Value* ux = unwrap_zext_trunc(x);
      llvm::Value* uy = unwrap_zext_trunc(y);
      if (ux == uy) return true;
      auto* lx = llvm::dyn_cast<llvm::BinaryOperator>(ux);
      auto* ly = llvm::dyn_cast<llvm::BinaryOperator>(uy);
      if (lx && ly && lx->getOpcode() == llvm::Instruction::LShr && ly->getOpcode() == llvm::Instruction::LShr) {
        return lx->getOperand(0) == ly->getOperand(0) && lx->getOperand(1) == ly->getOperand(1);
      }
      return false;
    };

    // --- Fusion B: Carry-ripple addition (`x + y`) ---
    // Match lane 0 = `(x_0 + y_0)` and lane k = `(x_k + y_k + carry_k)` where `carry_k` is the
    // exact unsigned carry-out `((x_{k-1} + y_{k-1} + carry_{k-1}) >> d)` or `icmp uge sum, 2^d`
    // computed on provably zero-extended `d`-bit slices at width >= `d + 1`.
    {
      auto match_add_op = [&](llvm::BinaryOperator* bo, unsigned shift, bool require_zero_ext,
                              const llvm::Value*& out_a, const llvm::Value*& out_b, llvm::Value*& out_cin) -> bool {
        if (!bo || bo->getOpcode() != llvm::Instruction::Add) return false;
        auto check_slice = [&](llvm::Value* op, const llvm::Value*& base) -> bool {
          return require_zero_ext ? matches_exact_zero_ext_slice(op, shift, d, tracker, base)
                                  : matches_bit_slice(op, shift, d, tracker, base);
        };
        const llvm::Value* ba = nullptr;
        const llvm::Value* bb = nullptr;
        // 2-operand `a_k + b_k` (lane 0 without carry-in).
        if (check_slice(bo->getOperand(0), ba) && check_slice(bo->getOperand(1), bb)) {
          out_a = ba;
          out_b = bb;
          out_cin = nullptr;
          return true;
        }
        // 3-operand `(x + y) + z` in any association where two terms are `d`-bit slices and one is `cin`.
        for (int side = 0; side < 2; ++side) {
          auto* inner = llvm::dyn_cast<llvm::BinaryOperator>(bo->getOperand(side));
          llvm::Value* outer_other = bo->getOperand(1 - side);
          if (!inner || inner->getOpcode() != llvm::Instruction::Add) continue;
          if (check_slice(inner->getOperand(0), ba) && check_slice(inner->getOperand(1), bb)) {
            out_a = ba;
            out_b = bb;
            out_cin = outer_other;
            return true;
          }
          if (check_slice(outer_other, ba)) {
            if (check_slice(inner->getOperand(0), bb)) {
              out_a = ba;
              out_b = bb;
              out_cin = inner->getOperand(1);
              return true;
            }
            if (check_slice(inner->getOperand(1), bb)) {
              out_a = ba;
              out_b = bb;
              out_cin = inner->getOperand(0);
              return true;
            }
          }
        }
        return false;
      };

      auto is_carry_of = [&](llvm::Value* cin, unsigned prev_shift, const llvm::Value* expect_a,
                             const llvm::Value* expect_b, llvm::Value* expect_prev_cin) -> bool {
        if (!cin) return false;
        llvm::Value* c = unwrap_zext_trunc(cin);
        auto check_carry_sum = [&](llvm::Value* sum_v) -> bool {
          auto* add_bo = llvm::dyn_cast<llvm::BinaryOperator>(sum_v);
          if (!add_bo || add_bo->getType()->getIntegerBitWidth() < d + 1u) return false;
          const llvm::Value* pa = nullptr;
          const llvm::Value* pb = nullptr;
          llvm::Value* pcin = nullptr;
          if (!match_add_op(add_bo, prev_shift, /*require_zero_ext=*/true, pa, pb, pcin)) return false;
          const bool ab_match = (pa == expect_a && pb == expect_b) || (pa == expect_b && pb == expect_a);
          if (!ab_match) return false;
          if (!expect_prev_cin) return pcin == nullptr;
          return pcin && same_flag_value(pcin, expect_prev_cin);
        };
        // Pattern 1: `lshr (a + b [+ prev_cin]), d`
        if (auto* lshr = llvm::dyn_cast<llvm::BinaryOperator>(c);
            lshr && lshr->getOpcode() == llvm::Instruction::LShr) {
          auto* amt = llvm::dyn_cast<llvm::ConstantInt>(lshr->getOperand(1));
          if (!amt || amt->getValue() != d) return false;
          return check_carry_sum(lshr->getOperand(0));
        }
        // Pattern 2: `select (icmp uge (a + b [+ prev_cin]), 2^d), 1, 0` or bare `icmp uge`.
        llvm::Value* cmp_v = c;
        if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(c)) {
          auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
          auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
          if (!ct || !cf || !ct->isOne() || !cf->isZero()) return false;
          cmp_v = sel->getCondition();
        }
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cmp_v); ic && ic->getPredicate() == llvm::CmpInst::ICMP_UGE) {
          auto* lim = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1));
          if (!lim || lim->getValue().getActiveBits() > 64 || lim->getZExtValue() != (uint64_t{1} << d)) return false;
          return check_carry_sum(ic->getOperand(0));
        }
        return false;
      };

      const llvm::Value* base_a = nullptr;
      const llvm::Value* base_b = nullptr;
      llvm::Value* cin0 = nullptr;
      if (match_add_op(unwrap_lane_binop(lanes[0].expr, d), 0, /*require_zero_ext=*/false, base_a, base_b, cin0) &&
          !cin0 && base_a->getType()->getIntegerBitWidth() >= full_w &&
          base_b->getType()->getIntegerBitWidth() >= full_w && dominates_inst(base_a, root, dt) &&
          dominates_inst(base_b, root, dt)) {
        bool all_ok = true;
        llvm::Value* prev_cin = nullptr;
        for (size_t i = 1; i < lanes.size() && all_ok; ++i) {
          const llvm::Value* a_i = nullptr;
          const llvm::Value* b_i = nullptr;
          llvm::Value* cin_i = nullptr;
          if (!match_add_op(unwrap_lane_binop(lanes[i].expr, d), lanes[i].shift, /*require_zero_ext=*/false, a_i, b_i,
                            cin_i)) {
            all_ok = false;
            break;
          }
          const bool ab_match = (a_i == base_a && b_i == base_b) || (a_i == base_b && b_i == base_a);
          if (!ab_match || !is_carry_of(cin_i, lanes[i - 1].shift, base_a, base_b, prev_cin)) {
            all_ok = false;
            break;
          }
          prev_cin = cin_i;
        }
        if (all_ok) {
          llvm::IRBuilder<> B(root);
          const bool same_ab = (base_a == base_b);
          llvm::Value* av = resize_to_width(B, const_cast<llvm::Value*>(base_a), full_w, root, dt, same_ab);
          llvm::Value* bv =
              same_ab ? av : resize_to_width(B, const_cast<llvm::Value*>(base_b), full_w, root, dt, false);
          root->replaceAllUsesWith(B.CreateAdd(av, bv));
          record_dead(root);
          ++fused;
          continue;
        }
      }
    }

    // --- Fusion C: Borrow-ripple subtraction (`x - y`) ---
    {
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
        llvm::Value* b = unwrap_zext_trunc(bin);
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
          return matches_exact_zero_ext_slice(ic->getOperand(1), prev_shift, d, tracker, pb) && pb == expect_b;
        }
        // `a <u (b + prev_bin)` at width >= `d + 1` so `b + prev_bin` never wraps.
        if (ic->getOperand(1)->getType()->getIntegerBitWidth() < d + 1u) return false;
        auto* rhs_add = llvm::dyn_cast<llvm::BinaryOperator>(ic->getOperand(1));
        if (!rhs_add || rhs_add->getOpcode() != llvm::Instruction::Add) return false;
        for (int side = 0; side < 2; ++side) {
          if (matches_exact_zero_ext_slice(rhs_add->getOperand(side), prev_shift, d, tracker, pb) && pb == expect_b &&
              same_flag_value(rhs_add->getOperand(1 - side), expect_prev_bin)) {
            return true;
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
        if (all_ok) {
          llvm::IRBuilder<> B(root);
          const bool same_ab = (base_a == base_b);
          llvm::Value* av = resize_to_width(B, const_cast<llvm::Value*>(base_a), full_w, root, dt, same_ab);
          llvm::Value* bv =
              same_ab ? av : resize_to_width(B, const_cast<llvm::Value*>(base_b), full_w, root, dt, false);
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
uint32_t fuse_digit_equalities(llvm::Function& F, const llvm::DominatorTree& dt, BitOriginTracker& tracker) {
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

    // Every compare must compare matching `d`-bit integer slices of the same pair `(base_a, base_b)`.
    if (!cmps[0]->getOperand(0)->getType()->isIntegerTy()) continue;
    const unsigned d = cmps[0]->getOperand(0)->getType()->getIntegerBitWidth();
    if (d != 2 && d != 4 && d != 8 && d != 16) continue;
    const unsigned full_w = static_cast<unsigned>(cmps.size()) * d;
    if (full_w != 8 && full_w != 16 && full_w != 32 && full_w != 64) continue;

    const llvm::Value* base_a = nullptr;
    const llvm::Value* base_b = nullptr;
    std::vector<unsigned> shifts;
    shifts.reserve(cmps.size());

    auto extract_slice = [&](llvm::Value* v, const llvm::Value*& base, unsigned& shift) -> bool {
      if (!v->getType()->isIntegerTy(d)) return false;
      const BitVector64 bv = tracker.of(v);
      if (!bv[0].base || llvm::isa<llvm::UndefValue>(bv[0].base) || llvm::isa<llvm::PoisonValue>(bv[0].base)) {
        return false;
      }
      base = bv[0].base;
      shift = bv[0].bit_idx;
      for (unsigned i = 1; i < d; ++i) {
        if (bv[i].base != base || bv[i].bit_idx != shift + i) return false;
      }
      return true;
    };

    for (llvm::ICmpInst* ic : cmps) {
      const llvm::Value* a = nullptr;
      const llvm::Value* b = nullptr;
      unsigned sa = 0, sb = 0;
      if (!extract_slice(ic->getOperand(0), a, sa) || !extract_slice(ic->getOperand(1), b, sb) || sa != sb) {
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
    if (!ok || !base_a || !base_b || base_a->getType()->getIntegerBitWidth() < full_w ||
        base_b->getType()->getIntegerBitWidth() < full_w || !dominates_inst(base_a, root, dt) ||
        !dominates_inst(base_b, root, dt)) {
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

    llvm::IRBuilder<> B(root);
    const bool same_ab = (base_a == base_b);
    llvm::Value* av = resize_to_width(B, const_cast<llvm::Value*>(base_a), full_w, root, dt, same_ab);
    llvm::Value* bv = same_ab ? av : resize_to_width(B, const_cast<llvm::Value*>(base_b), full_w, root, dt, false);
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

    for (unsigned round = 0; round < kMaxFixpointRounds; ++round) {
      uint32_t round_folded = 0;
      BitOriginTracker tracker;

      if (overlay) {
        const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch);
        std::vector<llvm::LoadInst*> loads;
        for (llvm::BasicBlock& BB : F) {
          if (!dt.isReachableFromEntry(&BB)) continue;
          for (llvm::Instruction& I : BB) {
            if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) loads.push_back(li);
          }
        }
        FreezeCache frozen_cache;
        llvm::SmallVector<llvm::WeakTrackingVH, 32> erased;
        for (llvm::LoadInst* li : loads) {
          if (li->use_empty()) continue;
          auto tbl = analyze_lut_load(li, arch, *overlay, target_writes, dl, dt, tracker, max_combos);
          if (!tbl) continue;
          llvm::IRBuilder<> B(li);
          llvm::Value* rep = synthesize_lut(*tbl, B, dt, frozen_cache);
          if (!rep) continue;
          frozen_cache.known_defined.insert(rep);
          li->replaceAllUsesWith(rep);
          tracker.clear();
          erased.push_back(li);
          ++round_folded;
        }
        for (llvm::WeakTrackingVH& vh : erased) {
          if (auto* li = llvm::dyn_cast_or_null<llvm::Instruction>(static_cast<llvm::Value*>(vh))) {
            llvm::RecursivelyDeleteTriviallyDeadInstructions(li);
          }
        }
      }

      // Rebuild BitOriginTracker after any load rewrites so lane fusion sees synthesized ops cleanly.
      BitOriginTracker lane_tracker;
      round_folded += fuse_digit_lanes(F, dt, lane_tracker);
      BitOriginTracker eq_tracker;
      round_folded += fuse_digit_equalities(F, dt, eq_tracker);

      total_folded += round_folded;
      if (round_folded == 0) break;
    }
  }

  return total_folded;
}

}  // namespace karyo::passes
