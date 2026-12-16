#pragma once

#include <karyo/lut_synth.hpp>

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
#include <utility>
#include <vector>

namespace karyo::passes::fold_luts_detail {

inline constexpr unsigned kMaxOriginDepth = 64;

struct FreezeCache {
  llvm::DenseMap<llvm::Value*, llvm::WeakTrackingVH> frozen;
  llvm::SmallPtrSet<const llvm::Value*, 32> known_defined;
};

/// Returns true iff `fr` is the unique canonical entry-block `freeze(%arg)` registered in `fc`.
bool is_canonical_entry_arg_freeze(const llvm::FreezeInst* fr, const FreezeCache* fc);

/// Context-insensitive memoized check proving `v` cannot be `undef` or `poison` anywhere it dominates.
bool is_known_defined(const llvm::Value* v, llvm::SmallPtrSetImpl<const llvm::Value*>& known_defined,
                      unsigned depth = 0);

/// Returns true iff `v` dominates `user` within the same function (or is a `ConstantInt`).
bool dominates_inst(const llvm::Value* v, const llvm::Instruction* user, const llvm::DominatorTree& dt);

/// Returns a guaranteed non-undef/non-poison version of `v` dominating `ctx_inst`, reusing a single
/// hoisted `freeze` at `v`'s definition when safe.
llvm::Value* get_or_freeze_input(llvm::IRBuilder<>& B, llvm::Value* v, const llvm::Instruction* ctx_inst,
                                 const llvm::DominatorTree& dt, FreezeCache& frozen_cache);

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
/// `ZExt`, `SExt`, `And`, `Or`, disjoint `Add`, constant `Shl`/`LShr`/`AShr`). Never mutates IR
/// or creates PHIs.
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
    if (known_bits_.erase(v)) {
      invalidate_known_bits_users(v);
    }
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

}  // namespace karyo::passes::fold_luts_detail
