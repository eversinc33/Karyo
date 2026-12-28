#pragma once

#include "eval_walk.hpp"

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstrTypes.h>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llvm {
class AllocaInst;
class CallInst;
class DataLayout;
}  // namespace llvm

namespace karyo::concolic {

/// Precomputed non-overlapping `(VA, byte_width)` slots eligible for `"karyo.mem"` operand bundles.
struct SiteMemBundlePlan {
  std::vector<std::pair<VA, uint32_t>> key_slots;
  std::vector<std::pair<VA, uint32_t>> arena_slots;
};

/// Unanimous constant byte value tracked across all live instances of an open site.
struct ProbedMemByte {
  bool valid = true;
  std::optional<uint8_t> val;
  uint32_t seen_count = 0;
};
using ProbedMemBundleMap = std::map<std::pair<uint64_t, VA>, ProbedMemByte>;

/// Returns true iff `[va, va + len)` is contained in a fixed-address `StateExpr::Mem` slot of
/// `env.opts().node_key` (`vpc_expr` or `key_exprs`) outside the synthetic stack frame.
bool is_fixed_mem_key_range(const EvalWalkEnv& env, VA va, uint64_t len);

/// Collects fixed-address `StateExpr::mem` key slots and active non-stack `MemoryArena` slots.
SiteMemBundlePlan collect_site_mem_bundle_slots(const EvalWalkEnv& env, const EvalWalk& walk,
                                                const std::vector<uint32_t>& rpo);

/// Appends a `"karyo.mem"` operand bundle loading currently-opaque key/arena slots at `site`.
void append_site_mem_bundle(const EvalWalkEnv& env, const WalkOpenIndirect& site, const SiteMemBundlePlan& plan,
                            const std::vector<llvm::AllocaInst*>& arena_allocas, llvm::IRBuilder<>& ir,
                            llvm::SmallVectorImpl<llvm::OperandBundleDef>& bundles);

/// Probes constant `"karyo.mem"` bundle triples on `call` for open site `sid`.
bool probe_site_mem_bundle_call(const llvm::CallInst* call, uint64_t sid, const llvm::DataLayout& dl,
                                ProbedMemBundleMap& out_bytes);

/// Finalizes unanimous `"karyo.mem"` bytes into per-site maps (failing closed on conflicts with
/// existing `cstack` bytes and skipping already-concrete snapshot bytes).
void finalize_probed_mem_bundle(const EvalWalk& walk, const ProbedMemBundleMap& probed,
                                const std::unordered_map<uint64_t, uint32_t>& site_instance_count,
                                std::map<uint64_t, std::map<VA, uint8_t>>& out_valid_mem);

/// Recovers validated memory bytes into `walk` for `sid`, respecting compatible cycle ancestors
/// while permitting distinct full-width memory-backed `vpc_expr`/`key_exprs` recovery.
void recover_probed_site_mem_bytes(
    const EvalWalkEnv& env, EvalWalk& walk, uint64_t sid, const std::map<VA, uint8_t>& bytes, bool any_target_compat,
    const std::vector<uint32_t>& all_compat_ancs,
    const std::function<bool(const std::vector<uint32_t>&, VA, uint8_t)>& matches_compat_byte);

}  // namespace karyo::concolic
