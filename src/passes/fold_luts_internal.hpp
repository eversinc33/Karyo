#pragma once

#include <karyo/ir_semantics.hpp>
#include <karyo/lut_synth.hpp>

#include <llvm/ADT/ArrayRef.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/ValueHandle.h>

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

namespace karyo {
class OverlayMap;
}  // namespace karyo

namespace karyo::passes::fold_luts_detail {

inline constexpr unsigned kMaxOriginDepth = 64;

struct FreezeCache {
  llvm::DenseMap<llvm::Value*, llvm::WeakTrackingVH> frozen;
  llvm::SmallPtrSet<const llvm::Value*, 32> known_defined;
};

/// Returns true iff `fr` is the unique canonical entry-block `freeze(%arg)` in `fc`.
bool is_canonical_entry_arg_freeze(const llvm::FreezeInst* fr, const FreezeCache* fc);
/// Memoized check proving `v` cannot be `undef` or `poison` anywhere it dominates.
bool is_known_defined(const llvm::Value* v, llvm::SmallPtrSetImpl<const llvm::Value*>& known_defined,
                      unsigned depth = 0);
/// Returns true iff `v` dominates `user` within the same function (or is a `ConstantInt`).
bool dominates_inst(const llvm::Value* v, const llvm::Instruction* user, const llvm::DominatorTree& dt);
/// Returns a non-undef/non-poison version of `v` dominating `ctx_inst`, reusing hoisted freezes.
llvm::Value* get_or_freeze_input(llvm::IRBuilder<>& B, llvm::Value* v, const llvm::Instruction* ctx_inst,
                                 const llvm::DominatorTree& dt, FreezeCache& frozen_cache);

/// Origin of a bit: bit `bit_idx` of `base` (optionally inverted), or constant bit when `base == nullptr`.
struct BitOrigin {
  const llvm::Value* base = nullptr;
  unsigned bit_idx = 0;
  bool inverted = false;
  bool is_const() const { return base == nullptr; }
  bool operator==(const BitOrigin&) const = default;
};

using BitVector64 = std::array<BitOrigin, 64>;

/// Read-only bit-origin tracker across pure integer bit-movement ops. Never mutates IR or creates PHIs.
class BitOriginTracker {
 public:
  explicit BitOriginTracker(const llvm::DataLayout* dl = nullptr, const FreezeCache* frozen_cache = nullptr)
      : dl_(dl), frozen_cache_(frozen_cache) {}
  void clear() {
    memo_.clear();
    pool_.clear();
    free_slots_.clear();
    known_defined_.clear();
    known_bits_.clear();
  }
  void invalidate_users(const llvm::Value* root);
  void invalidate_known_bits_users(const llvm::Value* v);
  void set_known_bits(const llvm::Value* v, const lut::LutKnownBits& kb) {
    known_bits_[v] = kb;
    invalidate_known_bits_users(v);
  }
  void set_known_bits_initial(const llvm::Value* v, const lut::LutKnownBits& kb) { known_bits_[v] = kb; }
  void erase_known_bits(const llvm::Value* v) {
    if (known_bits_.erase(v)) invalidate_known_bits_users(v);
  }
  // Returned reference may alias internal scratch storage and is invalidated by the next `of()` call.
  const BitVector64& of(const llvm::Value* v, unsigned depth = 0, bool* hit_limit = nullptr);

 private:
  uint32_t alloc_slot();
  void erase_memo(const llvm::Value* v);
  const BitVector64& of_impl(const llvm::Value* v, unsigned depth, bool* hit_limit, BitVector64& scratch);
  void fill_opaque(const llvm::Value* v, BitVector64& out) const;
  void compute_into(const llvm::Value* v, unsigned depth, bool& child_limited, BitVector64& out);

  const llvm::DataLayout* dl_ = nullptr;
  const FreezeCache* frozen_cache_ = nullptr;
  llvm::DenseMap<const llvm::Value*, uint32_t> memo_;
  std::deque<BitVector64> pool_;
  std::vector<uint32_t> free_slots_;
  BitVector64 last_scratch_{};
  llvm::DenseMap<const llvm::Value*, lut::LutKnownBits> known_bits_;
  llvm::SmallPtrSet<const llvm::Value*, 32> visiting_;
  llvm::SmallPtrSet<const llvm::Value*, 32> known_defined_;
  llvm::DenseMap<const llvm::Value*, uint8_t> inv_best_hops_;
  llvm::SmallVector<std::pair<const llvm::Value*, uint8_t>, 64> inv_work_;
};

/// Multi-digit & bit-parallel fusion sub-passes (implemented in `fold_luts_fusion.cpp`).
uint32_t collapse_slice_reductions(llvm::Function& F, const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                                   FreezeCache& frozen_cache);
uint32_t fuse_bit_parallel_ops(llvm::Function& F, const llvm::DominatorTree& dt, FreezeCache& frozen_cache);
uint32_t fuse_digit_lanes(llvm::Function& F, const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                          FreezeCache& frozen_cache);
uint32_t fuse_digit_equalities(llvm::Function& F, const llvm::DominatorTree& dt, BitOriginTracker& tracker,
                               FreezeCache& frozen_cache);

/// One bounded input extracted from `val` (bit-slice leaf, range, or sparse finite domain).
struct LutInput : lut::LutDomain {
  llvm::Value* val = nullptr;
  unsigned src_lo = 0;
};
struct LutTable {
  llvm::Instruction* root = nullptr;
  unsigned out_bits = 0;
  llvm::SmallVector<LutInput, lut::kMaxLutInputs> inputs;
  std::vector<uint64_t> values;
};
enum class CutMode : uint8_t { Shallow, ThroughUnfoldedLoads, Deep };
struct CachedFiniteTarget {
  bool proven = false;
  uint32_t epoch = 0;
  std::vector<uint64_t> values;
};
/// Backward demanded-bit masks `(dem_hi, dem_lo)` for `fshl`/`fshr` (`fold_luts_analysis.cpp`).
std::pair<uint64_t, uint64_t> fsh_demanded_bits(bool is_fshl, unsigned bw, unsigned s, uint64_t out_dem);
/// Compositional multi-load LUT cone analyzer (`fold_luts_analysis.cpp`).
std::optional<LutTable> analyze_lut_cone(
    llvm::Instruction* root_inst, Arch arch, const OverlayMap& overlay, const ir::TargetWriteSummary& target_writes,
    llvm::ArrayRef<ir::TargetWriteSummary::ConstWrite> const_overlay_writes, const llvm::DataLayout& dl,
    const llvm::DominatorTree& dt, BitOriginTracker& tracker, FreezeCache& frozen_cache,
    llvm::DenseMap<const llvm::Value*, CachedFiniteTarget>& finite_target_cache, uint32_t rewrite_epoch,
    uint32_t max_combos, CutMode cut_mode = CutMode::Shallow, bool expand_hi_slices = false,
    bool* out_took_unfolded_load_cut = nullptr, bool* out_took_multivar_cut = nullptr,
    bool* out_took_hi_slice_cut = nullptr,
    const llvm::DenseMap<const llvm::LoadInst*, LutTable>* unfolded_tables = nullptr, bool trust_const = false);

}  // namespace karyo::passes::fold_luts_detail
