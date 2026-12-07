#pragma once

#include <karyo/llvm_lifter.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llvm {
class SwitchInst;
}  // namespace llvm

namespace karyo {

struct FiniteTargets;

namespace passes {

/// Replaces `addrspace(1)` loads from constant addresses backed by `overlay` with `ConstantInt`s.
uint32_t fold_overlay_constants(llvm::Module& mod, Arch arch, const OverlayMap& overlay);

/// Promotes constant-offset RSP/ESP (`karyo_stack`) accesses from `addrspace(1)` to `addrspace(0)`.
uint32_t promote_stack(llvm::Module& mod, Arch arch);

/// Promotes target-memory (`addrspace(1)`) loads/stores within `[base_va, base_va + size)` into a local alloca.
uint32_t promote_memory_arena(llvm::Module& mod, Arch arch, VA base_va, uint32_t size,
                              const std::string& alloca_name = "karyo_arena", bool zero_init = false);

inline uint32_t promote_vm_context(llvm::Module& mod, Arch arch, VA ctx_base_va, uint32_t ctx_size = 256) {
  return promote_memory_arena(mod, arch, ctx_base_va, ctx_size, "karyo_vm_ctx", /*zero_init=*/false);
}

/// Sound escape-aware intra-block byte-granular store-to-load forwarding for non-escaping allocas.
uint32_t forward_alloca_loads(llvm::Module& mod);

/// Sound backward-reachability pass eliminating unescaped allocas in closed dead cycles.
uint32_t eliminate_dead_allocas(llvm::Module& mod);

/// Rewrites surviving synthetic concolic stack VAs (recorded in `!karyo.local_frame`)
/// and frame-derived `addrspace(1)` accesses onto a local `addrspace(0)` stack frame alloca.
uint32_t localize_stack_frame(llvm::Module& mod, Arch arch);

/// Simplifies redundant x86 partial-register bitmask insert/extract chains (`AL`/`AX`/`EAX`).
uint32_t cleanup_partial_regs(llvm::Module& mod);

/// Collapses split 32/64-bit masked PHIs & Selects left behind after SROA on partial-register writes.
uint32_t cleanup_split_phis(llvm::Module& mod, llvm::FunctionAnalysisManager* fam = nullptr);

/// Discovers control-flow-flattening dispatcher hubs (high fan-in state PHIs + switches).
std::vector<DispatcherInfo> find_dispatchers(const llvm::Module& mod);

/// Specializes execution paths across flattened dispatchers and restores valid SSA dominance.
uint32_t specialize_paths(llvm::Module& mod, Arch arch, const PathSpecializeOptions& opts = {},
                          const OverlayMap* overlay = nullptr);

/// CFG-preserving algebraic peepholes collapsing linear, disjoint-mask, odd-affine, and select-linear MBAs.
uint32_t simplify_mba(llvm::Module& mod);

/// Lowers switches on pure select trees of constants into branch trees, sinks pure single-successor
/// chains, and propagates dominating `{0, 1}` branch/switch conditions & correlated selects.
uint32_t propagate_branch_conditions(llvm::Module& mod, llvm::FunctionAnalysisManager* fam = nullptr);

/// Runs bounded finite-set (<= 8 constants) forward lattice propagation across PHIs, selects,
/// casts, arithmetic, and comparisons to fold multi-constant invariants.
uint32_t propagate_finite_sets(llvm::Module& mod);

/// Runs Trail of Bits' CoBRA 36-pass MBA solver across all functions in `lm`.
uint32_t simplify_mba_cobra(LiftedModule& lm, bool verify_z3 = true, uint32_t max_vars = 16, uint32_t min_ast_size = 3,
                            uint32_t total_timeout_ms = 0, uint32_t max_exprs = 0);

/// Folds provably constant conditional branches into unconditional jumps via Z3.
uint32_t fold_opaque_predicates(LiftedModule& lm, const OverlayMap* overlay = nullptr, uint32_t timeout_ms = 1000);

/// Converts `@karyo.jump_indirect` calls whose enumerated Z3 targets exist in `lm` into `SwitchInst`s.
uint32_t resolve_indirect_branches(LiftedModule& lm, const OverlayMap* overlay = nullptr, uint32_t max_targets = 32,
                                   uint32_t timeout_ms = 1500);

/// Splits wide `i128` / `<2 x i64>` loads and stores on non-escaping `addrspace(0)` allocas
/// that also have narrow integer accesses into `i64` pairs.
uint32_t split_overlapping_allocas(llvm::Module& mod);

/// Scalarizes small non-escaping aggregate static allocas (`<= max_bytes`) with constant-offset
/// byte-granular accesses into per-byte `i8` allocas.
uint32_t scalarize_small_byte_allocas(llvm::Module& mod, uint64_t max_bytes = 128);

/// Runs `split_overlapping_allocas` followed by `scalarize_small_byte_allocas`.
uint32_t scalarize_allocas(llvm::Module& mod, uint64_t max_bytes = 128);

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
/// calls and records them in `!karyo.extern_syms`.
uint32_t canonicalize_constant_calls(llvm::Module& mod, const std::vector<std::pair<VA, VA>>& va_ranges = {});

}  // namespace passes

struct OverlayFoldPass : llvm::PassInfoMixin<OverlayFoldPass> {
  Arch arch = Arch::X86_64;
  const OverlayMap* overlay = nullptr;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (!overlay || passes::fold_overlay_constants(mod, arch, *overlay) == 0) return llvm::PreservedAnalyses::all();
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
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::specialize_paths(mod, arch, {}, overlay) == 0) return llvm::PreservedAnalyses::all();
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

struct CoBRAMBAPass : llvm::PassInfoMixin<CoBRAMBAPass> {
  LiftedModule* lm = nullptr;
  bool verify_z3 = true;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || passes::simplify_mba_cobra(*lm, verify_z3) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct Z3OpaquePredPass : llvm::PassInfoMixin<Z3OpaquePredPass> {
  LiftedModule* lm = nullptr;
  const OverlayMap* overlay = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || passes::fold_opaque_predicates(*lm, overlay) == 0) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct Z3IndirectBrPass : llvm::PassInfoMixin<Z3IndirectBrPass> {
  LiftedModule* lm = nullptr;
  const OverlayMap* overlay = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || passes::resolve_indirect_branches(*lm, overlay) == 0) return llvm::PreservedAnalyses::all();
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

struct ScalarizeAllocasPass : llvm::PassInfoMixin<ScalarizeAllocasPass> {
  uint64_t max_bytes = 128;
  llvm::PreservedAnalyses run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
    if (passes::scalarize_allocas(mod, max_bytes) == 0) return llvm::PreservedAnalyses::all();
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

/// Returns true if `name` is a registered Karyo module-level `PassInfoMixin` pass name.
inline bool is_karyo_pass_name(llvm::StringRef name) {
  return name == "overlay_fold" || name == "stack_promote" || name == "partial_reg_cleanup" ||
         name == "path_specialize" || name == "mba_simplify" || name == "branch_cond_prop" ||
         name == "finite_set_prop" || name == "cobra_mba" || name == "cobra-simplify" || name == "z3_opaque_pred" ||
         name == "z3_indirect_br" || name == "cleanup_split_phis" || name == "forward_alloca_loads" ||
         name == "dead_alloca" || name == "localize_stack_frame" || name == "scalarize_allocas" ||
         name == "prune_dead_clobber_ranges" || name == "prune_covered_switches" ||
         name == "canonicalize_constant_calls";
}

/// Register all Karyo `PassInfoMixin` passes on an LLVM `PassBuilder` so they compose natively
/// with standard LLVM NewPM pipelines and share cached `ModuleAnalysisManager`/`FunctionAnalysisManager`
/// analyses.
inline void register_karyo_passes(llvm::PassBuilder& pb, LiftedModule& lm, const OverlayMap* overlay = nullptr) {
  Arch arch = lm.arch();
  pb.registerPipelineParsingCallback([&lm, arch, overlay](llvm::StringRef name, llvm::ModulePassManager& mpm,
                                                          llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
    if (name == "overlay_fold") {
      mpm.addPass(OverlayFoldPass{{}, arch, overlay});
      return true;
    }
    if (name == "stack_promote") {
      mpm.addPass(StackPromotePass{{}, arch});
      return true;
    }
    if (name == "partial_reg_cleanup") {
      mpm.addPass(PartialRegCleanupPass{});
      return true;
    }
    if (name == "path_specialize") {
      mpm.addPass(PathSpecializePass{{}, arch, overlay});
      return true;
    }
    if (name == "mba_simplify") {
      mpm.addPass(MBASimplifyPass{});
      return true;
    }
    if (name == "branch_cond_prop") {
      mpm.addPass(BranchCondPropPass{});
      return true;
    }
    if (name == "finite_set_prop") {
      mpm.addPass(FiniteSetPropPass{});
      return true;
    }
    if (name == "cobra_mba" || name == "cobra-simplify") {
      mpm.addPass(CoBRAMBAPass{{}, &lm, /*verify_z3=*/true});
      return true;
    }
    if (name == "z3_opaque_pred") {
      mpm.addPass(Z3OpaquePredPass{{}, &lm, overlay});
      return true;
    }
    if (name == "z3_indirect_br") {
      mpm.addPass(Z3IndirectBrPass{{}, &lm, overlay});
      return true;
    }
    if (name == "cleanup_split_phis") {
      mpm.addPass(CleanupSplitPhisPass{});
      return true;
    }
    if (name == "forward_alloca_loads") {
      mpm.addPass(ForwardAllocaLoadsPass{});
      return true;
    }
    if (name == "dead_alloca") {
      mpm.addPass(DeadAllocaPass{});
      return true;
    }
    if (name == "localize_stack_frame") {
      mpm.addPass(LocalizeStackFramePass{{}, arch});
      return true;
    }
    if (name == "scalarize_allocas") {
      mpm.addPass(ScalarizeAllocasPass{});
      return true;
    }
    if (name == "prune_dead_clobber_ranges") {
      mpm.addPass(PruneDeadClobberRangesPass{});
      return true;
    }
    if (name == "prune_covered_switches") {
      mpm.addPass(PruneCoveredSwitchesPass{});
      return true;
    }
    if (name == "canonicalize_constant_calls") {
      mpm.addPass(CanonicalizeConstantCallsPass{});
      return true;
    }
    return false;
  });
}

}  // namespace karyo
