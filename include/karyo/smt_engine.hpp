#pragma once

#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <llvm/IR/InstrTypes.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace llvm {
class BranchInst;
class CallInst;
class ConstantInt;
class Instruction;
class Module;
class Value;
}  // namespace llvm

namespace karyo {

enum class EquivStatus : uint8_t {
  Proven = 0,
  CounterexampleFound = 1,
  Unknown = 2,
};

inline const char* equiv_status_name(EquivStatus s) {
  switch (s) {
    case EquivStatus::Proven:
      return "smt_proven";
    case EquivStatus::CounterexampleFound:
      return "counterexample_found";
    default:
      return "unknown";
  }
}

struct EquivOptions {
  uint32_t fuzz_rounds = 64;
  uint32_t timeout_ms = 5000;
  uint32_t max_loop_iters = 4;
  const OverlayMap* overlay = nullptr;
};

struct EquivResult {
  EquivStatus status = EquivStatus::Unknown;
  bool equivalent = false;
  bool fuzz_passed = false;
  std::map<std::string, uint64_t> counterexample;
  std::string reason;
};

struct IndirectTargetSet {
  VA insn_va = 0;
  std::string block_name;
  std::vector<VA> targets;
  bool complete = false;
};

struct EnumeratedIndirectSite {
  const llvm::CallInst* call = nullptr;
  IndirectTargetSet target_set;
};

struct OpaqueBranchDecision {
  const llvm::BranchInst* branch = nullptr;
  bool always_true = false;
};

/// A conditional branch or standalone `i1` predicate whose condition is proven equal to a single
/// `icmp predicate lhs, rhs`. A non-null offset is added to its operand first (wrapping, no
/// nsw/nuw), and both operands are truncated to `bits` when `bits` is narrower than their integer
/// type. When `branch != nullptr`, the pass rewrites `branch->setCondition(cmp)`; when
/// `branch == nullptr && target_cond != nullptr`, the pass rewrites all uses of `target_cond`.
struct BranchComparison {
  const llvm::BranchInst* branch = nullptr;
  llvm::CmpInst::Predicate predicate = llvm::CmpInst::ICMP_EQ;
  const llvm::Value* lhs = nullptr;
  const llvm::Value* rhs = nullptr;
  unsigned bits = 0;
  const llvm::ConstantInt* lhs_offset = nullptr;
  const llvm::ConstantInt* rhs_offset = nullptr;
  const llvm::Instruction* target_cond = nullptr;
};

/// LLVM IR -> Bitwuzla bitvector/array translator, fuzz-then-prove equivalence verifier,
/// opaque predicate eliminator, and indirect jump target enumerator.
class SmtEngine {
 public:
  /// Proves or refutes semantic equivalence between two lifted LLVM modules
  /// using fast concrete random/edge-case fuzzing followed by exact Bitwuzla bitvector solving.
  static EquivResult verify_equiv(const LiftedModule& mod_a, const LiftedModule& mod_b, const EquivOptions& opts = {});

  /// Queries Bitwuzla on every conditional branch in `mod` under exact path reachability constraints
  /// and returns provably constant branches (AlwaysTrue / AlwaysFalse) without mutating IR.
  static std::vector<OpaqueBranchDecision> find_opaque_predicates(const llvm::Module& mod, Arch arch,
                                                                  const OverlayMap* overlay = nullptr,
                                                                  uint32_t timeout_ms = 1000,
                                                                  uint32_t max_loop_iters = 4);

  /// Finds conditional branches (and non-branch `i1` predicates feeding `select`/`zext`/`sext`/`ret`)
  /// whose condition cone is proven by Bitwuzla (under exact path reachability and zero-UB constraints)
  /// equal to a single integer comparison (including 2-boundary modular range checks and compound
  /// operand stand-ins). Does not mutate IR.
  static std::vector<BranchComparison> find_branch_comparisons(const llvm::Module& mod, Arch arch,
                                                               const OverlayMap* overlay = nullptr,
                                                               uint32_t timeout_ms = 1000, uint32_t max_loop_iters = 4);

  /// Enumerates up to `max_targets` feasible target VAs for every `@karyo.jump_indirect`
  /// call in `mod` (keyed by `CallInst*` for downstream passes), without mutating IR.
  static std::vector<EnumeratedIndirectSite> enumerate_indirect_sites(const llvm::Module& mod, Arch arch,
                                                                      const OverlayMap* overlay = nullptr,
                                                                      uint32_t max_targets = 32,
                                                                      uint32_t timeout_ms = 1500,
                                                                      uint32_t max_loop_iters = 4);

  /// Enumerates up to `max_targets` feasible target VAs for every `@karyo.jump_indirect`
  /// call in `mod` using Bitwuzla model enumeration seeded with `OverlayMap` constants.
  static std::vector<IndirectTargetSet> enumerate_indirect_targets(const LiftedModule& mod,
                                                                   const OverlayMap* overlay = nullptr,
                                                                   uint32_t max_targets = 32,
                                                                   uint32_t timeout_ms = 1500,
                                                                   uint32_t max_loop_iters = 4);

  /// Proves via Bitwuzla whether the integer return value of single-block pure function `fn`
  /// in `mod` unconditionally equals `candidate` (with optional per-argument finite domain
  /// constraints), without mutating IR. Fails closed (`false`) on UB, poison, unsupported ops,
  /// counterexamples, or solver timeout.
  static bool prove_pure_return_constant(const llvm::Module& mod, const llvm::Function& fn, uint64_t candidate,
                                         const std::vector<std::vector<uint64_t>>& arg_domains = {},
                                         uint32_t timeout_ms = 50);
};

}  // namespace karyo
