#pragma once

#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <llvm/ADT/APInt.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace llvm {
class BasicBlock;
class ConstantInt;
class DominatorTree;
class Instruction;
class Value;
}  // namespace llvm

namespace karyo {

/// Tri-state certainty for static finite-domain and boolean-domain proofs.
/// Only `Proven` may be treated as a complete, sound domain for pruning switch
/// defaults or closing indirect jump targets.
enum class DomainCertainty : uint8_t {
  Proven,
  NotProven,
  CycleAssumed,
};

/// Result of static finite-target evaluation on an LLVM IR value.
struct FiniteTargets {
  /// Sorted, deduplicated concrete values (arbitrary bitwidth via APInt).
  std::vector<llvm::APInt> values;
  /// Matching LLVM ConstantInt* pointers (parallel to `values`, populated when
  /// the evaluated root has an integer type).
  std::vector<llvm::ConstantInt*> constants;
  DomainCertainty certainty = DomainCertainty::NotProven;
  /// True iff a `max_targets` or `max_leaves` cap caused truncation or clearing.
  bool hit_cap = false;

  bool is_proven() const { return certainty == DomainCertainty::Proven && !values.empty(); }
};

/// Configuration for `collect_finite_targets`.
struct FiniteDomainOptions {
  /// Require leaf variables in the boolean-cone evaluator to be provably in `{0, 1}`.
  bool strict_01 = true;
  /// Maximum number of boolean leaf variables for lockstep cone evaluation (clamped to 14).
  uint32_t max_leaves = 14;
  /// Maximum number of distinct concrete target values to collect.
  uint32_t max_targets = 64;
  /// Maximum recursion depth for structural PHI/Select/Load target collection.
  uint32_t max_depth = 16;
  /// Reject expressions whose def-use cone contains `undef`, `poison`, or `freeze`.
  bool reject_undef_poison_freeze = false;
  /// Allow structural fallback (`PHINode`, `SelectInst`, `BinaryOperator`, `CastInst`,
  /// `IntToPtr`, and constant `OverlayMap` `LoadInst`) when boolean-cone evaluation
  /// does not prove a finite domain.
  bool allow_structural_fallback = true;
  /// Optional overlay for resolving constant `addrspace(1)` loads (e.g. jump tables).
  const OverlayMap* overlay = nullptr;
  /// Optional alias predicate for `overlay` loads: returns true if the enclosing function
  /// may write to `[va, va + size_bytes)`.
  std::function<bool(VA, uint64_t)> may_alias_target_write;
  /// Optional precomputed DominatorTree for the enclosing function.
  const llvm::DominatorTree* dt = nullptr;
};

/// Returns true if the def-use cone rooted at `root` contains `undef`, `poison`, or `freeze`
/// (or exceeds the traversal budget).
bool has_undef_poison_or_freeze(const llvm::Value* root);

/// Tri-state classifier for whether `v` (scalar integer or `<2 x iN>` vector) is
/// provably restricted to `{0, 1}`.
/// Returns `CycleAssumed` if proving `{0, 1}` required assuming a cyclic PHI/value,
/// `Proven` only when completely acyclic and proven, and `NotProven` otherwise.
DomainCertainty is_provably_boolean(const llvm::Value* v);

/// Exact lockstep boolean-domain cone evaluator over `{0, 1}` leaves (scalar & `<2 x iN>`) and
/// lockstep same-block `PHINode`s, supporting integer bitwidths up to 128 bits via `llvm::APInt`.
/// When `reject_undef_poison_freeze` is true and `undef_ctx_inst` is provided, also rejects
/// cones where any canonical leaf reachable along >1 DAG path from `root` is not guaranteed
/// non-`undef` at `undef_ctx_inst`.
FiniteTargets eval_boolean_cone(const llvm::Value* root, bool strict_01 = true, uint32_t max_leaves = 14,
                                uint32_t max_targets = 0, bool reject_undef_poison_freeze = false,
                                const llvm::DominatorTree* dt = nullptr,
                                const llvm::Instruction* undef_ctx_inst = nullptr);

/// Per-bucket exact implications produced by `analyze_boolean_cone_implications`.
struct BooleanConeBucket {
  /// True iff at least one 0/1 leaf assignment evaluated into this bucket.
  bool reachable = false;
  /// Every non-constant scalar integer `Value*` in the cone whose evaluated value was
  /// identical across every assignment landing in this bucket.
  std::vector<std::pair<const llvm::Value*, llvm::APInt>> implied_consts;
  /// When `BooleanConeImplications::has_truth_table` is true, bit `r` (`0 <= r < (1 << k)`)
  /// is set iff leaf assignment `r` evaluated into this bucket.
  uint16_t active_row_mask = 0;
};

/// Result of partitioning a 0/1-leaf boolean cone's output space into equivalence buckets.
struct BooleanConeImplications {
  DomainCertainty certainty = DomainCertainty::NotProven;
  std::vector<BooleanConeBucket> buckets;
  /// True iff the proven cone is phi-free and has `k <= 4` canonical boolean leaves,
  /// in which case each bucket's `active_row_mask` is populated.
  bool has_truth_table = false;
  /// Canonical bit-0 correlation keys (one per leaf bit `0..k-1`), populated whenever proven.
  std::vector<const llvm::Value*> leaf_keys;
  /// Proven `{0, 1}` leaf values in the cone paired with their leaf bit index `0..k-1`,
  /// populated whenever proven.
  std::vector<std::pair<const llvm::Value*, uint32_t>> leaf_nodes;
  /// Internal (non-leaf, non-constant) instructions strictly inside the evaluated cone,
  /// populated whenever proven.
  std::vector<const llvm::Instruction*> internal_insts;
  /// Count of internal non-leaf instructions in the evaluated cone.
  uint32_t cone_inst_count = 0;

  bool is_proven() const { return certainty == DomainCertainty::Proven; }
};

/// Result of evaluating a phi-free `{0, 1}`-leaf boolean cone over a subset of truth-table rows.
struct RestrictedConeEval {
  /// Defined constant iff every active row evaluated without poison/overshift to this exact value.
  std::optional<llvm::APInt> constant;
  /// Proven `{0, 1}` leaf values used by the evaluated expression's cone, paired with their
  /// matched index in `basis_leaf_keys`.
  std::vector<std::pair<const llvm::Value*, uint32_t>> leaf_nodes;
  /// Internal (non-leaf, non-constant) instructions in the evaluated expression's cone.
  std::vector<const llvm::Instruction*> internal_insts;
};

/// Exact finite-boolean implication analysis over a strict `{0, 1}`-leaf cone rooted at `root`.
/// Evaluates `root` over all `2^k` (`k <= max_leaves`, clamped to 12) assignments and maps each
/// output into a bucket index `[0, num_buckets)` via `classify_output` (indices outside
/// `[0, num_buckets)` are ignored). For each bucket, records reachability and every non-constant
/// scalar node in the cone that is invariant across all satisfying assignments.
///
/// Fails closed (`NotProven` / `CycleAssumed`) if `root` contains `undef`/`poison`/`freeze`,
/// depends on non-boolean leaves, touches a cycle, or triggers an out-of-range shift.
BooleanConeImplications analyze_boolean_cone_implications(
    const llvm::Value* root, uint32_t num_buckets, const std::function<int32_t(const llvm::APInt&)>& classify_output,
    uint32_t max_leaves = 12, const llvm::DominatorTree* dt = nullptr);

/// Evaluates a strict `{0, 1}`-leaf phi-free boolean cone `expr` over ONLY the truth-table rows
/// whose bit is set in `active_row_mask` (with respect to `basis_leaf_keys`, `size <= 4`).
/// Returns `constant` iff `expr`'s canonical leaf keys are a subset of `basis_leaf_keys`,
/// `expr` contains no unsafe `undef`/`poison`/`freeze`, triggers no poison-flag violations or
/// overshifts on any active row, and produces the identical concrete value on every active row.
RestrictedConeEval eval_boolean_cone_on_mask(const llvm::Value* expr,
                                             const std::vector<const llvm::Value*>& basis_leaf_keys,
                                             uint16_t active_row_mask, const llvm::DominatorTree* dt = nullptr);

/// Returns true iff lockstep predecessor correlation across `PHINode`s in `bb` is sound:
/// `bb` must be reachable from entry, must not lie on any reachable CFG cycle (reducible or
/// irreducible, bounded by an internal traversal cap), and no `PHINode` in `bb` may transitively
/// depend on another `PHINode` in `bb`.
bool is_lockstep_safe_block(const llvm::BasicBlock* bb, const llvm::DominatorTree& dt);

/// Unified static finite-target evaluator combining:
/// 1. Optional `undef`/`poison`/`freeze` rejection,
/// 2. Lockstep boolean-domain cone evaluation (correlated scalar & `<2 x iN>` expressions),
/// 3. Structural finite-set evaluation (`ConstantInt`, `i1`, `IntToPtr`/`ConstantExpr`,
///    `SelectInst` with bounded `noundef`-guarded condition-implied equality bindings,
///    `PHINode`, small-popcount-mask `And`, scalar-x-set `BinaryOperator` via checked
///    `ir_semantics` arithmetic/bitwise/shift/div/rem ops, `CastInst`, scalar bit/integer
///    `IntrinsicInst` via `eval_scalar_intrinsic`, and constant `addrspace(1)`
///    `OverlayMap` `LoadInst`).
///
/// Never returns `DomainCertainty::Proven` if a cycle was assumed or encountered.
FiniteTargets collect_finite_targets(const llvm::Value* root, const FiniteDomainOptions& opts = {});

}  // namespace karyo
