#pragma once

#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace llvm {
class Module;
}  // namespace llvm

namespace karyo::ir {

/// Read-only stall diagnostic for a single open `@karyo.jump_indirect` or `@karyo.call_indirect` site.
struct IndirectSiteBlocker {
  uint64_t site_id = 0;
  std::string block_name;
  VA insn_va = 0;
  std::string xfer_kind;  // "jmp" | "call" | "ret" | "tail_call"
  std::string target_ssa_name;
  /// Blocker category:
  /// "resolved_const" | "symbolic_arg_dependent" | "blocked_by_unknown_write" |
  /// "blocked_by_mutable_memory" | "dispatch_key_widened" | "finite_domain_overflow" |
  /// "blocked_by_call_return" | "unclassified_symbolic"
  std::string reason;
  std::string detail;
  std::string suggestion;
  std::vector<std::string> blocking_sources;
  std::vector<VA> blocking_vas;
  std::vector<VA> candidate_targets;
  uint32_t cone_depth = 0;
  uint32_t cone_nodes = 0;
};

/// Slices every open `@karyo.jump_indirect` and `@karyo.call_indirect` site in `mod` (or only
/// `filter_site_id` when non-zero) and classifies why its target address did not statically resolve.
std::vector<IndirectSiteBlocker> diagnose_indirect_sites(const llvm::Module& mod, Arch arch,
                                                         const OverlayMap* overlay = nullptr,
                                                         uint64_t filter_site_id = 0);

/// Contiguous cluster of `addrspace(1)` global memory accesses observed in a lifted module.
struct GlobalMemoryCluster {
  VA base_va = 0;
  VA end_va = 0;  // exclusive
  uint64_t size_bytes = 0;
  std::string region_name;
  /// "constant" | "mutable" | "volatile" | "unmapped"
  std::string mutability;
  /// "readonly_table" | "arena_candidate" | "atomic_lock" | "shared_global"
  std::string classification;
  uint32_t load_count = 0;
  uint32_t store_count = 0;
  uint32_t atomic_count = 0;
  uint32_t distinct_offsets = 0;
  bool has_dynamic_offset = false;
  bool escapes_to_call = false;
  bool written_before_read = false;
  bool restored_or_zeroed_on_exit = false;
  std::string suggestion;
};

/// Clusters constant and base+offset `addrspace(1)` memory operations (`load`, `store`, `cmpxchg`,
/// `atomicrmw`, `memcpy`/`memset`) into contiguous VA ranges and classifies arena/lock/table candidates.
std::vector<GlobalMemoryCluster> inspect_global_memory(const llvm::Module& mod, Arch arch,
                                                       const OverlayMap* overlay = nullptr,
                                                       uint64_t cluster_gap_bytes = 64);

/// Representative surviving `addrspace(1)` load inside a `ResidualLoadGroup`.
struct ResidualLoadExample {
  std::string block_name;
  std::string ssa_name;
  VA insn_va = 0;
  uint32_t load_bits = 0;
  std::optional<VA> const_va;
  std::string detail;
};

/// Aggregate bucket of surviving `addrspace(1)` loads sharing the same root-cause failure reason.
struct ResidualLoadGroup {
  /// Failure reason:
  /// "arg_or_global_deref" | "aliased_by_unknown_write" | "aliased_by_const_write" |
  /// "phi_ptr" | "non_const_overlay" | "unmapped_const_va" | "cone_too_wide" |
  /// "volatile_or_atomic" | "dynamic_base_unknown" | "synth_or_table_unfolded"
  std::string reason;
  uint32_t count = 0;
  std::string suggestion;
  std::vector<std::string> blockers;
  std::vector<ResidualLoadExample> examples;
};

/// Summary of all surviving `addrspace(1)` loads in a lifted module grouped by failure reason.
struct ResidualLoadReport {
  uint32_t total_target_loads = 0;
  std::vector<ResidualLoadGroup> groups;
};

/// Inspects every surviving `addrspace(1)` `LoadInst` in `mod` and classifies why it was not folded.
ResidualLoadReport diagnose_residual_loads(const llvm::Module& mod, Arch arch, const OverlayMap* overlay = nullptr,
                                           size_t max_examples = 8);

}  // namespace karyo::ir
