#pragma once

#include "eval_walk.hpp"

#include <karyo/concolic_explorer.hpp>
#include <karyo/iat_binding.hpp>

#include <llvm/ADT/APInt.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llvm {
class BasicBlock;
class CallInst;
class DataLayout;
class DominatorTree;
class Function;
class Value;
}  // namespace llvm

namespace karyo::concolic {

/// Frozen pre-probe snapshot of an open indirect site's state and path metadata.
struct FrozenSiteSnapshot {
  EvalState state;
  WalkPathMeta meta;
};
using FrozenSiteSnapshotMap = std::unordered_map<uint64_t, FrozenSiteSnapshot>;

/// Returns true iff `e` contains any `StateExprKind::Mem` node (bounded depth).
bool has_mem_state_expr(const std::shared_ptr<StateExpr>& e, int depth = 0);

/// Returns true iff `opts.node_key` references any memory-backed state expression.
bool has_mem_key_exprs(const ConcolicOptions& opts);

/// Returns true iff `call` is followed only by side-effect-free instructions and a return.
bool is_ret_like_tail(const llvm::CallInst* call);

/// Reads the block name stored in `!karyo.site` metadata on `call`, or empty.
std::string get_site_md_bname(const llvm::CallInst* call);

/// Strips boolean negations (`xor i1 x, 1` / `icmp eq/ne x, 0/1`), setting `out_inv`.
const llvm::Value* strip_not_i1(const llvm::Value* v, bool& out_inv);

/// Returns true iff the SSA cone of `root` may produce undef or poison before a `FreezeInst`.
bool cond_cone_has_undef_or_poison(const llvm::Value* root);

/// Reads the constant `site_id` operand of a `__karyo_jump_indirect` call, or 0.
uint64_t get_jump_indirect_site_id(const llvm::CallInst* call);

/// Collects validated executable, sentinel, or synthetic-import target VAs for `target_expr`.
bool collect_exec_finite_targets(llvm::Value* target_expr, const llvm::DataLayout& dl, unsigned ptr_bits,
                                 const OverlayMap& overlay, const std::vector<std::pair<VA, VA>>& exec_ranges,
                                 VA sentinel_va, const std::unordered_map<VA, IATImportBinding>& synth_imports,
                                 std::vector<VA>& out_vas, const llvm::DominatorTree* caller_dt = nullptr);

/// Summary of which sites were observed with live bundles in a probed module, used to avoid
/// redundant `last_raw_lift_` cloning when caller-supplied `resume_module` already resolved them.
struct SiteProbeStats {
  std::unordered_set<uint64_t> sites_with_all_rsp_bundles;
  std::unordered_set<uint64_t> sites_with_all_regs_bundles;
  std::unordered_set<uint64_t> sites_with_all_mem_bundles;
  std::unordered_set<uint64_t> rsp_blocked_by_compat;
  std::unordered_set<uint64_t> unrecovered_gpr_may_fold_in_raw;
};

/// Probes constant RSP, optional GPRs, per-arm case GPRs, and reaching cstack bytes from `cfn`.
void probe_site_state_from_func(const EvalWalkEnv& env, EvalWalk& walk, const llvm::Function& cfn,
                                const std::unordered_set<uint64_t>& probe_sids,
                                const std::unordered_map<std::string, uint64_t>& bname_to_sid,
                                const std::unordered_set<uint64_t>* gpr_probe_sids = nullptr,
                                const std::unordered_map<uint64_t, std::vector<VA>>* planned_targets_by_sid = nullptr,
                                const FrozenSiteSnapshotMap* frozen_snapshots = nullptr,
                                SiteProbeStats* stats = nullptr);

}  // namespace karyo::concolic
