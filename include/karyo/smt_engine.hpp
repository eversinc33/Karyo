#pragma once

#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace llvm {
class BranchInst;
class CallInst;
class Module;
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
};

}  // namespace karyo
