#pragma once

#include <karyo/llvm_lifter.hpp>

#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

namespace karyo {

struct OverlayFoldPass : llvm::PassInfoMixin<OverlayFoldPass> {
  LiftedModule* lm = nullptr;
  const OverlayMap* overlay = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || !overlay) return llvm::PreservedAnalyses::all();
    if (lm->fold_overlay_constants(*overlay) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct StackPromotePass : llvm::PassInfoMixin<StackPromotePass> {
  LiftedModule* lm = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->promote_stack() == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct PartialRegCleanupPass : llvm::PassInfoMixin<PartialRegCleanupPass> {
  LiftedModule* lm = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->cleanup_partial_regs() == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct PathSpecializePass : llvm::PassInfoMixin<PathSpecializePass> {
  LiftedModule* lm = nullptr;
  const OverlayMap* overlay = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->specialize_paths({}, overlay) == 0) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct MBASimplifyPass : llvm::PassInfoMixin<MBASimplifyPass> {
  LiftedModule* lm = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->simplify_mba() == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct BranchCondPropPass : llvm::PassInfoMixin<BranchCondPropPass> {
  LiftedModule* lm = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->propagate_branch_conditions() == 0) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct FiniteSetPropPass : llvm::PassInfoMixin<FiniteSetPropPass> {
  LiftedModule* lm = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->propagate_finite_sets() == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct CoBRAMBAPass : llvm::PassInfoMixin<CoBRAMBAPass> {
  LiftedModule* lm = nullptr;
  bool verify_z3 = true;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->simplify_mba_cobra(verify_z3) == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct Z3OpaquePredPass : llvm::PassInfoMixin<Z3OpaquePredPass> {
  LiftedModule* lm = nullptr;
  const OverlayMap* overlay = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->fold_opaque_predicates(overlay) == 0) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct Z3IndirectBrPass : llvm::PassInfoMixin<Z3IndirectBrPass> {
  LiftedModule* lm = nullptr;
  const OverlayMap* overlay = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->resolve_indirect_branches(overlay) == 0) return llvm::PreservedAnalyses::all();
    return llvm::PreservedAnalyses::none();
  }
};

struct CleanupSplitPhisPass : llvm::PassInfoMixin<CleanupSplitPhisPass> {
  LiftedModule* lm = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->cleanup_split_phis() == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct ForwardAllocaLoadsPass : llvm::PassInfoMixin<ForwardAllocaLoadsPass> {
  LiftedModule* lm = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->forward_alloca_loads() == 0) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

struct LocalizeStackFramePass : llvm::PassInfoMixin<LocalizeStackFramePass> {
  LiftedModule* lm = nullptr;
  llvm::PreservedAnalyses run(llvm::Module&, llvm::ModuleAnalysisManager&) {
    if (!lm || lm->localize_stack_frame() == 0) return llvm::PreservedAnalyses::all();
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
         name == "localize_stack_frame";
}

/// Register all Karyo `PassInfoMixin` passes on an LLVM `PassBuilder` so they compose natively
/// with standard LLVM NewPM pipelines and share cached `ModuleAnalysisManager`/`FunctionAnalysisManager`
/// analyses.
inline void register_karyo_passes(llvm::PassBuilder& pb, LiftedModule& lm, const OverlayMap* overlay = nullptr) {
  pb.registerPipelineParsingCallback([&lm, overlay](llvm::StringRef name, llvm::ModulePassManager& mpm,
                                                    llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
    if (name == "overlay_fold") {
      mpm.addPass(OverlayFoldPass{{}, &lm, overlay});
      return true;
    }
    if (name == "stack_promote") {
      mpm.addPass(StackPromotePass{{}, &lm});
      return true;
    }
    if (name == "partial_reg_cleanup") {
      mpm.addPass(PartialRegCleanupPass{{}, &lm});
      return true;
    }
    if (name == "path_specialize") {
      mpm.addPass(PathSpecializePass{{}, &lm, overlay});
      return true;
    }
    if (name == "mba_simplify") {
      mpm.addPass(MBASimplifyPass{{}, &lm});
      return true;
    }
    if (name == "branch_cond_prop") {
      mpm.addPass(BranchCondPropPass{{}, &lm});
      return true;
    }
    if (name == "finite_set_prop") {
      mpm.addPass(FiniteSetPropPass{{}, &lm});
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
      mpm.addPass(CleanupSplitPhisPass{{}, &lm});
      return true;
    }
    if (name == "forward_alloca_loads") {
      mpm.addPass(ForwardAllocaLoadsPass{{}, &lm});
      return true;
    }
    if (name == "localize_stack_frame") {
      mpm.addPass(LocalizeStackFramePass{{}, &lm});
      return true;
    }
    return false;
  });
}

}  // namespace karyo
