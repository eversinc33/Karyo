#pragma once

#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <llvm/ADT/APInt.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace llvm {
class ConstantInt;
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
};

/// Returns true if the def-use cone rooted at `root` contains `undef`, `poison`, or `freeze`
/// (or exceeds the traversal budget).
bool has_undef_poison_or_freeze(const llvm::Value* root);

/// Tri-state classifier for whether `v` (scalar integer or `<2 x iN>` vector) is
/// provably restricted to `{0, 1}`.
/// Returns `CycleAssumed` if proving `{0, 1}` required assuming a cyclic PHI/value,
/// `Proven` only when completely acyclic and proven, and `NotProven` otherwise.
DomainCertainty is_provably_boolean(const llvm::Value* v);

/// Exact lockstep boolean-domain cone evaluator over `{0, 1}` leaves (scalar & `<2 x iN>`),
/// supporting integer bitwidths up to 128 bits via `llvm::APInt`.
FiniteTargets eval_boolean_cone(const llvm::Value* root, bool strict_01 = true, uint32_t max_leaves = 14,
                                uint32_t max_targets = 0);

/// Unified static finite-target evaluator combining:
/// 1. Optional `undef`/`poison`/`freeze` rejection,
/// 2. Lockstep boolean-domain cone evaluation (correlated scalar & `<2 x iN>` expressions),
/// 3. Structural finite-set evaluation (`ConstantInt`, `i1`, `IntToPtr`/`ConstantExpr`,
///    `SelectInst`, `PHINode`, single-bit-mask `And`, scalar-x-set `BinaryOperator`,
///    `CastInst`, and constant `addrspace(1)` `OverlayMap` `LoadInst`).
///
/// Never returns `DomainCertainty::Proven` if a cycle was assumed or encountered.
FiniteTargets collect_finite_targets(const llvm::Value* root, const FiniteDomainOptions& opts = {});

}  // namespace karyo
