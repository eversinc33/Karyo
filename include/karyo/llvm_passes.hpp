#pragma once

#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_lifter.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Passes/PassBuilder.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llvm {
class AllocaInst;
class BasicBlock;
class Function;
class IRBuilderBase;
class LoadInst;
class SwitchInst;
class Value;
}  // namespace llvm

namespace karyo {

struct FiniteTargets;

namespace passes {

/// Replaces `addrspace(1)` loads from constant addresses (and 2-const or mixed 1-const/1-non-const
/// `select` pointers) backed by `overlay` with `ConstantInt`/`ConstantFP`s, in-place static-alloca
/// selects, or guarded 1-arm diamond loads. When `trust_const` is true, assumes dynamic target-memory
/// writes and unmarked calls do not modify `Constant`-marked overlay regions while still failing
/// closed on static-VA overlapping writes. If `out_cfg_changed` is non-null, sets `*out_cfg_changed`
/// to true iff any CFG edge was created.
uint32_t fold_overlay_constants(llvm::Module& mod, Arch arch, const OverlayMap& overlay, bool trust_const = false,
                                bool* out_cfg_changed = nullptr);

/// Synthesizes provably-bounded constant-overlay LUT cones (single-load, compositional multi-load,
/// `ICmp`-rooted S-box consumers, and Myhill-Nerode permuted state-chains over 0..3 inputs) into
/// direct arithmetic/bitwise/select IR and fuses bit-parallel Boolean trees, multi-digit
/// carry/borrow ripple chains, slice reductions, and equality chains into wide scalar operations.
/// When `demand_loads` is non-null, only `addrspace(1)` loads in `*demand_loads` are analyzed.
/// When `trust_const` is true, assumes dynamic target-memory writes and unmarked calls do not modify
/// `Constant`-marked overlay regions while still failing closed on static-VA overlapping writes.
uint32_t fold_luts(llvm::Module& mod, Arch arch, const OverlayMap* overlay = nullptr, uint32_t max_combos = 65536,
                   const llvm::DenseSet<const llvm::LoadInst*>* demand_loads = nullptr, bool trust_const = false);

/// Promotes constant-offset RSP/ESP (`karyo_stack`) accesses from `addrspace(1)` to `addrspace(0)`.
uint32_t promote_stack(llvm::Module& mod, Arch arch);

/// Promotes target-memory (`addrspace(1)`) loads/stores/RMWs within `[base_va, base_va + size)` into a local alloca.
uint32_t promote_memory_arena(llvm::Module& mod, Arch arch, VA base_va, uint32_t size,
                              const std::string& alloca_name = "karyo_arena", bool zero_init = false,
                              bool assume_isolated = false, bool thread_private = false);

/// Sound escape-aware intra-block byte-granular store-to-load forwarding for non-escaping allocas.
uint32_t forward_alloca_loads(llvm::Module& mod);
/// Sound post-order byte-granular dead store elimination for static allocas (including escaped frames).
uint32_t eliminate_dead_alloca_stores(llvm::Module& mod);
/// Sound backward-reachability pass eliminating unescaped allocas in closed dead cycles.
uint32_t eliminate_dead_allocas(llvm::Module& mod);
/// Rewrites surviving synthetic concolic stack VAs and frame-derived `addrspace(1)` accesses onto a local stack alloca.
uint32_t localize_stack_frame(llvm::Module& mod, Arch arch);
/// Lowers non-volatile integer `atomicrmw`s on static `addrspace(0)` alloca `ai` when thread-private or
/// unescaped/fence-free.
uint32_t lower_private_alloca_atomic_rmws(llvm::Function& fn, llvm::AllocaInst* ai, bool force_thread_private = false);

/// Configuration for single-function stack-frame compaction (`compact_stack_frame_in_func`).
struct StackCompactionOptions {
  std::string target_alloca_name;
  std::optional<VA> arena_base;
  std::optional<VA> stack_top;
  const std::vector<llvm::WeakVH>* call_ret_push_stores = nullptr;
};

/// Result of single-function stack-frame compaction (`compact_stack_frame_in_func`).
struct StackCompactionResult {
  bool changed = false;
  llvm::AllocaInst* new_frame_alloca = nullptr;
  uint64_t esc_lo = 0;
  uint64_t esc_sz = 0;
};

/// Partitions and compacts a static byte-array stack-frame alloca in `fn` into a tight escaped
/// frame (`%karyo_cstack_frame`) and an unescaped private slice (`%karyo_cstack_priv`), eliding
/// dead self-stores and dead call return-address pushes while failing closed on unbounded escapes.
StackCompactionResult compact_stack_frame_in_func(llvm::Function& fn, Arch arch,
                                                  const StackCompactionOptions& opts = {});

/// Runs stack-frame compaction across all defined functions in `mod`, honoring and updating
/// `!karyo.local_frame` metadata (module-level or per-function) when present.
uint32_t compact_stack_frame(llvm::Module& mod, Arch arch);

/// Rewrites `addrspace(1)` loads/stores in `fn` whose pointer is provably derived from `base_alloca`
/// into `addrspace(0)` GEPs off `base_alloca`, returning the number of rewritten instructions.
uint32_t attach_provenance_alloca_accesses(llvm::Function& fn, llvm::AllocaInst* base_alloca, Arch arch,
                                           const ir::AllocaProvenanceOptions& opts = {});

/// Simplifies redundant x86 partial-register bitmask insert/extract chains (`AL`/`AX`/`EAX`).
uint32_t cleanup_partial_regs(llvm::Module& mod);

/// Collapses split 32/64-bit masked PHIs & Selects left behind after SROA on partial-register writes.
uint32_t cleanup_split_phis(llvm::Module& mod, llvm::FunctionAnalysisManager* fam = nullptr);

/// Discovers control-flow-flattening dispatcher hubs (high fan-in state PHIs + switches).
std::vector<DispatcherInfo> find_dispatchers(const llvm::Module& mod);

/// Specializes paths across dispatchers, peels constant-entry `@karyo.jump_indirect` loops, and restores SSA.
uint32_t specialize_paths(llvm::Module& mod, Arch arch, const PathSpecializeOptions& opts = {},
                          const OverlayMap* overlay = nullptr, bool* cfg_mutated = nullptr);

/// CFG-preserving algebraic peepholes collapsing linear, disjoint-mask, odd-affine, and select-linear MBAs.
uint32_t simplify_mba(llvm::Module& mod);

/// Lowers switches on pure select trees of constants into branch trees, sinks pure single-successor
/// chains, and propagates dominating `{0, 1}` branch/switch conditions & correlated selects.
uint32_t propagate_branch_conditions(llvm::Module& mod, llvm::FunctionAnalysisManager* fam = nullptr);

/// Runs bounded finite-set (<= 8 constants) forward lattice propagation across PHIs, selects,
/// casts, arithmetic, and comparisons to fold multi-constant invariants.
uint32_t propagate_finite_sets(llvm::Module& mod);

/// Folds an `i1` xor (or `icmp eq/ne i1`) of x86 sign and overflow flags back into one signed compare where proven:
/// two predicates of one value with constant offsets (decided exactly over the points where either can change), or
/// the sign of `a - b` against `ssub.with.overflow(a, b)`'s overflow bit (`a <s b`).
uint32_t fold_flag_compares(llvm::Module& mod);

/// Runs Trail of Bits' CoBRA 36-pass MBA solver across all functions in `mod`.
uint32_t simplify_mba_cobra(llvm::Module& mod, bool verify_smt = true, uint32_t max_vars = 16,
                            uint32_t min_ast_size = 3, uint32_t total_timeout_ms = 0, uint32_t max_exprs = 0);

/// Folds provably constant conditional branches into unconditional jumps via Bitwuzla.
uint32_t fold_opaque_predicates(llvm::Module& mod, Arch arch, const OverlayMap* overlay = nullptr,
                                uint32_t timeout_ms = 1000, uint32_t max_loop_iters = 4);

/// Replaces obfuscated branch conditions that Bitwuzla proves equal to a single integer comparison
/// with that comparison (and simplifies 2-case `unreachable`-default switches to conditional branches).
/// If `cfg_changed` is non-null, sets `*cfg_changed` to true iff any CFG edge was modified.
uint32_t recover_branch_comparisons(llvm::Module& mod, Arch arch, const OverlayMap* overlay = nullptr,
                                    uint32_t timeout_ms = 1000, bool* cfg_changed = nullptr);

/// Converts `@karyo.jump_indirect` calls whose enumerated SMT targets exist in `mod` into `SwitchInst`s.
uint32_t resolve_indirect_branches(llvm::Module& mod, Arch arch, const OverlayMap* overlay = nullptr,
                                   uint32_t max_targets = 32, uint32_t timeout_ms = 1500);

/// Splits wide `i128` / `<2 x i64>` loads and stores on non-escaping `addrspace(0)` allocas
/// that also have narrow integer accesses into `i64` pairs.
uint32_t split_overlapping_allocas(llvm::Module& mod);

/// Scalarizes small non-escaping aggregate static allocas (`<= max_bytes`) with constant-offset
/// byte-granular accesses into per-byte `i8` allocas.
uint32_t scalarize_small_byte_allocas(llvm::Module& mod, uint64_t max_bytes = 128);

/// Runs `split_overlapping_allocas`, 2-arm constant-offset `select ptr` access lowering,
/// `split_non_aliasing_alloca_slices` (with optional opt-in `assume_isolated_slots`), and
/// `scalarize_small_byte_allocas`.
uint32_t scalarize_allocas(llvm::Module& mod, uint64_t max_bytes = 128, bool assume_isolated_slots = false);

/// Erases `@karyo.intrinsic.clobber_range` barriers on non-escaping static allocas when no
/// load on that alloca overlaps the barrier's byte range.
uint32_t prune_dead_clobber_ranges(llvm::Module& mod);

/// Returns true iff `sw`'s condition is provably covered by explicit case values of `sw`.
bool is_switch_provably_covered(llvm::SwitchInst* sw, FiniteTargets* out_targets = nullptr);

/// Redirects `sw`'s unreachable default destination onto an existing case arm (or collapses
/// a single-case switch to an unconditional branch).
bool prune_switch_default(llvm::SwitchInst* sw, std::optional<llvm::APInt> fallback_case_val = std::nullopt);

/// Prunes unreachable default edges from all provably covered switches in `mod`.
uint32_t prune_covered_switches(llvm::Module& mod);

/// Rewrites constant-folded `call inttoptr (<VA> to ptr)(...)` calls into named `@sub_<va>`
/// calls and records them in `!karyo.extern_syms`. If `va_ranges` is non-empty, restricts to those ranges.
uint32_t canonicalize_constant_calls(llvm::Module& mod, const std::vector<std::pair<VA, VA>>& va_ranges = {});

/// Erases unused timing/serialization intrinsic calls (`@karyo.x86.rdtsc`, `@karyo.x86.rdtscp`,
/// `@karyo.x86.cpuid`) whose return values (including any dead `extractvalue` projections) have no uses.
/// Live timing/CPUID calls are preserved intact so LLVM GVN never CSEs distinct timestamps.
uint32_t strip_dead_timing(llvm::Module& mod);

/// Strips internal `"karyo.ret"`, `"karyo.rsp"`, `"karyo.regs"`, and `"karyo.mem"` operand bundles
/// from all call instructions in `mod`. Returns the number of call instructions rewritten.
uint32_t strip_site_bundles(llvm::Module& mod);

/// Replaces live `@karyo.jump_indirect` and `@karyo.intrinsic.unexplored` calls (and optionally
/// `@karyo.intrinsic.clobber_reg.*` calls when `zero_clobber_regs` is true) with external preview
/// stub calls for decompiler inspection, tagging `mod` with `!karyo.preview_stubbed` whenever any
/// site is rewritten so production COFF codegen and binary patching refuse the tainted IR.
/// If `out_cfg_changed` is non-null, sets `*out_cfg_changed` to true iff any CFG-terminating site
/// (`jump_indirect` or `unexplored`) was stubbed.
uint32_t stub_open_sites_for_preview(llvm::Module& mod, bool zero_clobber_regs = false,
                                     bool* out_cfg_changed = nullptr);

/// Clones a `LoadInst`, `StoreInst`, `AtomicRMWInst`, or `AtomicCmpXchgInst` targeting `new_ptr`,
/// preserving alignment, atomicity, volatility, and metadata (and replacing uses for value-producing ops).
bool clone_mem_inst_with_ptr(llvm::Instruction* mem_inst, llvm::Value* new_ptr, llvm::IRBuilderBase& B);

/// Configuration for extracting an isolated single-entry basic-block region into a standalone module.
struct RegionSliceOptions {
  std::string func_name;
  bool capture_live_outs = true;
};

/// Describes one live-in parameter synthesized on an extracted region function.
struct RegionLiveIn {
  uint32_t arg_index = 0;
  std::string arg_name;
  const llvm::Value* orig_value = nullptr;
};

/// Result of extracting a single-entry basic-block region via `extract_block_region`.
struct RegionSliceResult {
  std::unique_ptr<LiftedModule> module;
  std::vector<RegionLiveIn> live_ins;
  std::optional<uint32_t> entry_edge_arg_index;
};

/// Extracts a single-entry basic-block region of `src_fn` into an independent `LiftedModule`
/// without mutating `src_fn`, promoting live-in SSA values to conservative parameters,
/// remapping external globals/callees, and optionally anchoring live-out values on exit stubs.
RegionSliceResult extract_block_region(const llvm::Function& src_fn, Arch arch, VA entry_va, VA image_lo, VA image_hi,
                                       llvm::ArrayRef<const llvm::BasicBlock*> blocks,
                                       const llvm::BasicBlock* entry_bb = nullptr, const RegionSliceOptions& opts = {});

/// String-named overload of `extract_block_region` resolving blocks by display name or slot.
RegionSliceResult extract_block_region(const llvm::Function& src_fn, Arch arch, VA entry_va, VA image_lo, VA image_hi,
                                       const std::vector<std::string>& block_names, const std::string& entry_block = "",
                                       const RegionSliceOptions& opts = {});

/// Options configuring the greatest-fixpoint Hoare loop-invariant prover (`prove_loop_invariants`).
struct LoopInvariantOptions {
  std::string probe_pipeline;
  uint32_t max_loop_blocks = 16;
  uint32_t max_iters = 8;
  uint32_t max_function_rounds = 4;
};

/// Proves inductive natural-loop header PHI invariants via greatest-fixpoint single-iteration
/// region probes and replaces each proven invariant PHI with its entry value.
uint32_t prove_loop_invariants(llvm::Module& mod, Arch arch, const OverlayMap* overlay = nullptr,
                               const LoopInvariantOptions& opts = {});

}  // namespace passes

struct OverlayFoldPass : llvm::PassInfoMixin<OverlayFoldPass> {
  Arch arch = Arch::X86_64;
  const OverlayMap* overlay = nullptr;
  bool trust_const = false;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    bool cfg_changed = false;
    if (!overlay || passes::fold_overlay_constants(mod, arch, *overlay, trust_const, &cfg_changed) == 0) {
      return llvm::PreservedAnalyses::all();
    }
    if (cfg_changed) return llvm::PreservedAnalyses::none();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct FoldLutsPass : llvm::PassInfoMixin<FoldLutsPass> {
  Arch arch = Arch::X86_64;
  const OverlayMap* overlay = nullptr;
  uint32_t max_combos = 65536;
  bool trust_const = false;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::fold_luts(mod, arch, overlay, max_combos, nullptr, trust_const) == 0) {
      return llvm::PreservedAnalyses::all();
    }
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct StackPromotePass : llvm::PassInfoMixin<StackPromotePass> {
  Arch arch = Arch::X86_64;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::promote_stack(mod, arch) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct PartialRegCleanupPass : llvm::PassInfoMixin<PartialRegCleanupPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::cleanup_partial_regs(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct PathSpecializePass : llvm::PassInfoMixin<PathSpecializePass> {
  Arch arch = Arch::X86_64;
  const OverlayMap* overlay = nullptr;
  uint32_t max_hops = 24;
  uint32_t max_iters = 64;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    PathSpecializeOptions opts;
    opts.max_hops = max_hops;
    opts.max_iters = max_iters;
    bool mutated = false;
    uint32_t bypassed = passes::specialize_paths(mod, arch, opts, overlay, &mutated);
    if (bypassed == 0 && !mutated) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct MBASimplifyPass : llvm::PassInfoMixin<MBASimplifyPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::simplify_mba(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct BranchCondPropPass : llvm::PassInfoMixin<BranchCondPropPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager& mam) {
    auto& fam = mam.getResult<llvm::FunctionAnalysisManagerModuleProxy>(mod).getManager();
    if (passes::propagate_branch_conditions(mod, &fam) == 0) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct FiniteSetPropPass : llvm::PassInfoMixin<FiniteSetPropPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::propagate_finite_sets(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct FlagCompareFoldPass : llvm::PassInfoMixin<FlagCompareFoldPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::fold_flag_compares(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct CoBRAMBAPass : llvm::PassInfoMixin<CoBRAMBAPass> {
  bool verify_smt = true;
  uint32_t max_vars = 16;
  uint32_t min_ast_size = 3;
  uint32_t total_timeout_ms = 0;
  uint32_t max_exprs = 0;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&);
};

struct SmtOpaquePredPass : llvm::PassInfoMixin<SmtOpaquePredPass> {
  Arch arch = Arch::X86_64;
  const OverlayMap* overlay = nullptr;
  uint32_t timeout_ms = 1000;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::fold_opaque_predicates(mod, arch, overlay, timeout_ms) == 0) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct SmtBranchCmpPass : llvm::PassInfoMixin<SmtBranchCmpPass> {
  Arch arch = Arch::X86_64;
  const OverlayMap* overlay = nullptr;
  uint32_t timeout_ms = 1000;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    bool cfg_changed = false;
    if (passes::recover_branch_comparisons(mod, arch, overlay, timeout_ms, &cfg_changed) == 0) {
      return llvm::PreservedAnalyses::all();
    }
    if (cfg_changed) return llvm::PreservedAnalyses::none();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct SmtIndirectBrPass : llvm::PassInfoMixin<SmtIndirectBrPass> {
  Arch arch = Arch::X86_64;
  const OverlayMap* overlay = nullptr;
  uint32_t max_targets = 32;
  uint32_t timeout_ms = 1500;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::resolve_indirect_branches(mod, arch, overlay, max_targets, timeout_ms) == 0)
      return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct CleanupSplitPhisPass : llvm::PassInfoMixin<CleanupSplitPhisPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager& mam) {
    auto& fam = mam.getResult<llvm::FunctionAnalysisManagerModuleProxy>(mod).getManager();
    if (passes::cleanup_split_phis(mod, &fam) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct ForwardAllocaLoadsPass : llvm::PassInfoMixin<ForwardAllocaLoadsPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::forward_alloca_loads(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct DeadAllocaStoresPass : llvm::PassInfoMixin<DeadAllocaStoresPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::eliminate_dead_alloca_stores(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct DeadAllocaPass : llvm::PassInfoMixin<DeadAllocaPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::eliminate_dead_allocas(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct LocalizeStackFramePass : llvm::PassInfoMixin<LocalizeStackFramePass> {
  Arch arch = Arch::X86_64;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::localize_stack_frame(mod, arch) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct CompactStackFramePass : llvm::PassInfoMixin<CompactStackFramePass> {
  Arch arch = Arch::X86_64;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::compact_stack_frame(mod, arch) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct ScalarizeAllocasPass : llvm::PassInfoMixin<ScalarizeAllocasPass> {
  uint64_t max_bytes = 128;
  bool assume_isolated_slots = false;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::scalarize_allocas(mod, max_bytes, assume_isolated_slots) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct PruneDeadClobberRangesPass : llvm::PassInfoMixin<PruneDeadClobberRangesPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::prune_dead_clobber_ranges(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct PruneCoveredSwitchesPass : llvm::PassInfoMixin<PruneCoveredSwitchesPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::prune_covered_switches(mod) == 0) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct CanonicalizeConstantCallsPass : llvm::PassInfoMixin<CanonicalizeConstantCallsPass> {
  std::vector<std::pair<VA, VA>> va_ranges;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::canonicalize_constant_calls(mod, va_ranges) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct StripDeadTimingPass : llvm::PassInfoMixin<StripDeadTimingPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::strip_dead_timing(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct StripSiteBundlesPass : llvm::PassInfoMixin<StripSiteBundlesPass> {
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::strip_site_bundles(mod) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct StubOpenSitesForPreviewPass : llvm::PassInfoMixin<StubOpenSitesForPreviewPass> {
  bool zero_clobber_regs = false;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    bool cfg_changed = false;
    if (passes::stub_open_sites_for_preview(mod, zero_clobber_regs, &cfg_changed) == 0) {
      return llvm::PreservedAnalyses::all();
    }
    if (cfg_changed) return llvm::PreservedAnalyses::none();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct ProveLoopInvariantsPass : llvm::PassInfoMixin<ProveLoopInvariantsPass> {
  Arch arch = Arch::X86_64;
  const OverlayMap* overlay = nullptr;
  uint32_t max_loop_blocks = 16;
  uint32_t max_iters = 8;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    passes::LoopInvariantOptions opts;
    opts.max_loop_blocks = max_loop_blocks;
    opts.max_iters = max_iters;
    if (passes::prove_loop_invariants(mod, arch, overlay, opts) == 0) {
      return llvm::PreservedAnalyses::all();
    }
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

namespace detail {

inline bool parse_pass_params(llvm::StringRef name, llvm::StringRef& base_out,
                              llvm::SmallVectorImpl<std::pair<llvm::StringRef, llvm::StringRef>>& kv_out) {
  kv_out.clear();
  size_t lt = name.find('<');
  if (lt == llvm::StringRef::npos) {
    if (name.contains('>')) return false;
    base_out = name;
    return true;
  }
  if (!name.ends_with(">")) return false;
  base_out = name.slice(0, lt);
  llvm::StringRef body = name.slice(lt + 1, name.size() - 1);
  if (body.empty() || body.ends_with(";") || body.contains('<') || body.contains('>')) return false;
  while (!body.empty()) {
    auto [item, rest] = body.split(';');
    body = rest;
    size_t eq = item.find('=');
    if (eq == llvm::StringRef::npos) return false;
    llvm::StringRef k = item.slice(0, eq);
    llvm::StringRef v = item.slice(eq + 1, item.size());
    if (k.empty() || v.empty() || v.contains('=')) return false;
    kv_out.emplace_back(k, v);
  }
  return true;
}

}  // namespace detail

/// Returns true if `name` is a registered Karyo module-level `PassInfoMixin` pass name.
inline bool is_karyo_pass_name(llvm::StringRef name) {
  llvm::StringRef base = name.split('<').first;
  return base == "overlay_fold" || base == "fold_luts" || base == "stack_promote" || base == "partial_reg_cleanup" ||
         base == "path_specialize" || base == "mba_simplify" || base == "branch_cond_prop" ||
         base == "finite_set_prop" || base == "flag_compare_fold" || base == "cobra_mba" || base == "smt_opaque_pred" ||
         base == "smt_branch_cmp" || base == "smt_indirect_br" || base == "cleanup_split_phis" ||
         base == "forward_alloca_loads" || base == "dead_alloca_stores" || base == "dead_alloca" ||
         base == "localize_stack_frame" || base == "compact_stack_frame" || base == "scalarize_allocas" ||
         base == "prune_dead_clobber_ranges" || base == "prune_covered_switches" ||
         base == "canonicalize_constant_calls" || base == "strip_dead_timing" || base == "strip_site_bundles" ||
         base == "stub_open_sites_for_preview" || base == "prove_loop_invariants";
}

/// Register all Karyo `PassInfoMixin` passes on an LLVM `PassBuilder` so they compose natively
/// with standard LLVM NewPM pipelines and share cached `ModuleAnalysisManager`/`FunctionAnalysisManager`
/// analyses.
inline void register_karyo_passes(llvm::PassBuilder& pb, Arch arch, const OverlayMap* overlay = nullptr) {
  pb.registerPipelineParsingCallback([arch, overlay](llvm::StringRef name, llvm::ModulePassManager& mpm,
                                                     llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
    llvm::StringRef base;
    llvm::SmallVector<std::pair<llvm::StringRef, llvm::StringRef>, 8> params;
    if (!detail::parse_pass_params(name, base, params)) {
      return false;
    }

    if (base == "overlay_fold") {
      OverlayFoldPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "trust_const") {
          if (v == "1") {
            pass.trust_const = true;
          } else if (v == "0") {
            pass.trust_const = false;
          } else {
            return false;
          }
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "fold_luts") {
      FoldLutsPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "max_combos") {
          if (v.getAsInteger(10, pass.max_combos) || pass.max_combos == 0) return false;
        } else if (k == "trust_const") {
          if (v == "1") {
            pass.trust_const = true;
          } else if (v == "0") {
            pass.trust_const = false;
          } else {
            return false;
          }
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "stack_promote") {
      if (!params.empty()) return false;
      mpm.addPass(StackPromotePass{{}, arch});
      return true;
    }
    if (base == "partial_reg_cleanup") {
      if (!params.empty()) return false;
      mpm.addPass(PartialRegCleanupPass{});
      return true;
    }
    if (base == "path_specialize") {
      PathSpecializePass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "max_hops") {
          if (v.getAsInteger(10, pass.max_hops)) return false;
        } else if (k == "max_iters") {
          if (v.getAsInteger(10, pass.max_iters)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "mba_simplify") {
      if (!params.empty()) return false;
      mpm.addPass(MBASimplifyPass{});
      return true;
    }
    if (base == "branch_cond_prop") {
      if (!params.empty()) return false;
      mpm.addPass(BranchCondPropPass{});
      return true;
    }
    if (base == "finite_set_prop") {
      if (!params.empty()) return false;
      mpm.addPass(FiniteSetPropPass{});
      return true;
    }
    if (base == "flag_compare_fold") {
      if (!params.empty()) return false;
      mpm.addPass(FlagCompareFoldPass{});
      return true;
    }
    if (base == "cobra_mba") {
      CoBRAMBAPass pass{};
      for (const auto& [k, v] : params) {
        if (k == "verify_smt") {
          if (v == "1") {
            pass.verify_smt = true;
          } else if (v == "0") {
            pass.verify_smt = false;
          } else {
            return false;
          }
        } else if (k == "max_vars") {
          if (v.getAsInteger(10, pass.max_vars)) return false;
        } else if (k == "min_ast_size") {
          if (v.getAsInteger(10, pass.min_ast_size)) return false;
        } else if (k == "total_timeout_ms") {
          if (v.getAsInteger(10, pass.total_timeout_ms)) return false;
        } else if (k == "max_exprs") {
          if (v.getAsInteger(10, pass.max_exprs)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "smt_opaque_pred") {
      SmtOpaquePredPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "timeout_ms") {
          if (v.getAsInteger(10, pass.timeout_ms)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "smt_branch_cmp") {
      SmtBranchCmpPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "timeout_ms") {
          if (v.getAsInteger(10, pass.timeout_ms)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "smt_indirect_br") {
      SmtIndirectBrPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "max_targets") {
          if (v.getAsInteger(10, pass.max_targets)) return false;
        } else if (k == "timeout_ms") {
          if (v.getAsInteger(10, pass.timeout_ms)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "cleanup_split_phis") {
      if (!params.empty()) return false;
      mpm.addPass(CleanupSplitPhisPass{});
      return true;
    }
    if (base == "forward_alloca_loads") {
      if (!params.empty()) return false;
      mpm.addPass(ForwardAllocaLoadsPass{});
      return true;
    }
    if (base == "dead_alloca_stores") {
      if (!params.empty()) return false;
      mpm.addPass(DeadAllocaStoresPass{});
      return true;
    }
    if (base == "dead_alloca") {
      if (!params.empty()) return false;
      mpm.addPass(DeadAllocaPass{});
      return true;
    }
    if (base == "localize_stack_frame") {
      if (!params.empty()) return false;
      mpm.addPass(LocalizeStackFramePass{{}, arch});
      return true;
    }
    if (base == "compact_stack_frame") {
      if (!params.empty()) return false;
      mpm.addPass(CompactStackFramePass{{}, arch});
      return true;
    }
    if (base == "scalarize_allocas") {
      ScalarizeAllocasPass pass{};
      for (const auto& [k, v] : params) {
        if (k == "max_bytes") {
          if (v.getAsInteger(10, pass.max_bytes)) return false;
        } else if (k == "assume_isolated_slots") {
          if (v == "1") {
            pass.assume_isolated_slots = true;
          } else if (v == "0") {
            pass.assume_isolated_slots = false;
          } else {
            return false;
          }
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "prune_dead_clobber_ranges") {
      if (!params.empty()) return false;
      mpm.addPass(PruneDeadClobberRangesPass{});
      return true;
    }
    if (base == "prune_covered_switches") {
      if (!params.empty()) return false;
      mpm.addPass(PruneCoveredSwitchesPass{});
      return true;
    }
    if (base == "canonicalize_constant_calls") {
      if (!params.empty()) return false;
      mpm.addPass(CanonicalizeConstantCallsPass{});
      return true;
    }
    if (base == "strip_dead_timing") {
      if (!params.empty()) return false;
      mpm.addPass(StripDeadTimingPass{});
      return true;
    }
    if (base == "strip_site_bundles") {
      if (!params.empty()) return false;
      mpm.addPass(StripSiteBundlesPass{});
      return true;
    }
    if (base == "stub_open_sites_for_preview") {
      StubOpenSitesForPreviewPass pass{};
      for (const auto& [k, v] : params) {
        if (k == "zero_clobber_regs") {
          if (v == "1") {
            pass.zero_clobber_regs = true;
          } else if (v == "0") {
            pass.zero_clobber_regs = false;
          } else {
            return false;
          }
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "prove_loop_invariants") {
      ProveLoopInvariantsPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "max_loop_blocks") {
          if (v.getAsInteger(10, pass.max_loop_blocks) || pass.max_loop_blocks == 0) return false;
        } else if (k == "max_iters") {
          if (v.getAsInteger(10, pass.max_iters) || pass.max_iters == 0) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    return false;
  });
}

/// Metadata for a dynamically loaded LLVM New PassManager pass plugin (`.so`).
struct PassPluginInfo {
  std::string path;
  std::string name;
  std::string version;
};

/// Load an LLVM 19 New PassManager pass plugin shared library exporting `llvmGetPassPluginInfo()`
/// and register it process-wide so its passes and analyses compose natively in `LiftedModule::run_passes`.
/// Idempotent per canonical library path; throws `std::runtime_error` on load failure.
PassPluginInfo load_pass_plugin(const std::string& path);

/// Return metadata for all currently loaded LLVM pass plugins in load order.
std::vector<PassPluginInfo> loaded_pass_plugins();

}  // namespace karyo
