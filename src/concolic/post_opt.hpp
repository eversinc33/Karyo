#pragma once

#include "state.hpp"

#include <karyo/concolic_explorer.hpp>
#include <karyo/iat_binding.hpp>

#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ValueHandle.h>

#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::concolic {

/// Outputs produced by standalone post-exploration IR optimization.
struct PostOptResult {
  std::unordered_map<std::string, VA> auto_bound_syms;
  std::unordered_set<std::string> resolved_sentinel_sites;
  std::vector<ConcolicUnresolvedSite> unresolved_sites;
};

/// Read-only inputs for standalone post-exploration IR optimization.
/// Keeps `ConcolicPostOptimizer` decoupled from `ExplorerSession` so optimizing an output
/// `LiftedModule` clone never mutates live exploration state or arenas.
struct PostOptContext {
  LiftedModule& lm;
  std::string func_name;
  Arch arch = Arch::X86_64;
  const OverlayMap& overlay;
  const ConcolicOptions& opts;
  std::vector<MemoryArenaSpec> arenas;
  int stack_alloca_idx = -1;
  const std::unordered_map<VA, IATImportBinding>& iat_imports;
  std::function<std::optional<CallEffect>(VA)> classify_external_target;
  const std::unordered_map<std::string, VA>& existing_bound_syms;
};

/// Standalone post-exploration IR lowering & optimization pipeline (`RegsOnly` and 3-round `Full`).
class ConcolicPostOptimizer {
 public:
  explicit ConcolicPostOptimizer(PostOptContext ctx);

  /// Promotes `%karyo_regs` to readable SSA while keeping arena allocas anchored.
  PostOptResult run_regs_only();

  /// Runs the full 3-round SROA, arena/sub-buffer attachment, overlay folding, stack frame
  /// remapping, and Round-3 (`O3` or `opts.post_opt.pipeline`) optimization pipeline.
  PostOptResult run_full();

 private:
  struct SubBuffer {
    int parent_aidx = -1;
    VA lo = 0;
    VA hi = 0;
    llvm::WeakVH alloca_inst;

    llvm::AllocaInst* live_alloca() const {
      auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(alloca_inst);
      return (ai && ai->getParent()) ? ai : nullptr;
    }
  };

  llvm::AllocaInst* live_arena_alloca(size_t idx) const;
  std::vector<SubBuffer> precarve_ext_stack_subbuffers();
  void attach_induction_loops_to_subbuffers(const std::vector<SubBuffer>& subs);
  std::pair<bool, uint64_t> attach_dynamic_accesses_to_arenas(const std::vector<SubBuffer>& subs);
  void compact_dynamic_stack_arena(uint64_t min_dyn_off);
  void remap_ext_stack_helpers_and_frame();
  bool resolve_folded_constant_indirect_calls();

  PostOptContext ctx_;
  uint32_t ptr_bytes_ = 8;
  uint32_t ptr_bits_ = 64;
  llvm::LLVMContext* lctx_ = nullptr;
  llvm::Module* mod_ = nullptr;
  llvm::Function* fn_ = nullptr;
  std::vector<llvm::WeakVH> arena_allocas_;
  PostOptResult result_;
};

}  // namespace karyo::concolic
