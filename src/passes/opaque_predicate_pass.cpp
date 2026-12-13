#include <karyo/intrinsics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <vector>

namespace karyo::passes {

uint32_t fold_opaque_predicates(llvm::Module& mod, Arch arch, const OverlayMap* overlay, uint32_t timeout_ms,
                                uint32_t max_loop_iters) {
  std::vector<OpaqueBranchDecision> decisions =
      SmtEngine::find_opaque_predicates(mod, arch, overlay, timeout_ms, max_loop_iters);
  if (decisions.empty()) return 0;

  const unsigned va_md_kind = mod.getContext().getMDKindID(intrinsics::kMdVa);
  uint32_t folded = 0;
  for (const auto& dec : decisions) {
    auto* br = const_cast<llvm::BranchInst*>(dec.branch);
    if (!br || !br->isConditional()) continue;
    llvm::BasicBlock* parent_bb = br->getParent();
    if (!parent_bb) continue;

    llvm::BasicBlock* live_succ = dec.always_true ? br->getSuccessor(0) : br->getSuccessor(1);
    llvm::BasicBlock* dead_succ = dec.always_true ? br->getSuccessor(1) : br->getSuccessor(0);

    // Unconditionally drop one incoming PHI slot from `dead_succ` even when `live_succ == dead_succ`.
    dead_succ->removePredecessor(parent_bb, /*KeepOneInputPHIs=*/true);

    llvm::IRBuilder<> builder(br);
    llvm::BranchInst* new_br = builder.CreateBr(live_succ);
    if (llvm::MDNode* va_md = br->getMetadata(va_md_kind)) {
      new_br->setMetadata(va_md_kind, va_md);
    }
    br->eraseFromParent();
    ++folded;
  }
  return folded;
}

}  // namespace karyo::passes
