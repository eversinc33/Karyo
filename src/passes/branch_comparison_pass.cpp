#include <karyo/intrinsics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Transforms/Utils/Local.h>

#include <iterator>
#include <vector>

namespace karyo::passes {

uint32_t recover_branch_comparisons(llvm::Module& mod, Arch arch, const OverlayMap* overlay, uint32_t timeout_ms,
                                    bool* cfg_changed) {
  if (cfg_changed) *cfg_changed = false;

  const unsigned va_md_kind = mod.getContext().getMDKindID(intrinsics::kMdVa);

  // A 2-case switch whose distinct default block begins immediately with `unreachable` (UB on any
  // other value) lowers directly to a conditional branch on whether the condition equals case 0.
  uint32_t switches = 0;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration()) continue;
    for (llvm::BasicBlock& bb : fn) {
      auto* sw = llvm::dyn_cast<llvm::SwitchInst>(bb.getTerminator());
      if (!sw || sw->getNumCases() != 2) continue;
      llvm::BasicBlock* def_dest = sw->getDefaultDest();
      if (!llvm::isa<llvm::UnreachableInst>(def_dest->getFirstNonPHIOrDbg())) continue;
      const auto first = sw->case_begin();
      const auto second = std::next(first);
      llvm::BasicBlock* if_first = first->getCaseSuccessor();
      llvm::BasicBlock* otherwise = second->getCaseSuccessor();
      if (if_first == otherwise || def_dest == if_first || def_dest == otherwise) continue;

      llvm::IRBuilder<> builder(sw);
      llvm::Value* is_first = builder.CreateICmpEQ(sw->getCondition(), first->getCaseValue());
      def_dest->removePredecessor(&bb, /*KeepOneInputPHIs=*/true);
      auto* new_br = builder.CreateCondBr(is_first, if_first, otherwise);
      if (llvm::MDNode* va_md = sw->getMetadata(va_md_kind)) {
        new_br->setMetadata(va_md_kind, va_md);
      }
      sw->eraseFromParent();
      ++switches;
    }
  }
  if (switches > 0 && cfg_changed) *cfg_changed = true;

  std::vector<BranchComparison> found = SmtEngine::find_branch_comparisons(mod, arch, overlay, timeout_ms);
  if (found.empty()) return switches;

  std::vector<llvm::WeakTrackingVH> old_conditions;
  uint32_t rewritten = 0;
  for (const BranchComparison& c : found) {
    if (!c.branch || !c.lhs || !c.rhs) continue;
    auto* br = const_cast<llvm::BranchInst*>(c.branch);
    auto* lhs = const_cast<llvm::Value*>(c.lhs);
    auto* rhs = const_cast<llvm::Value*>(c.rhs);
    if (!lhs->getType()->isIntegerTy() || lhs->getType() != rhs->getType()) continue;
    const unsigned full_bits = lhs->getType()->getIntegerBitWidth();
    if (c.bits == 0 || c.bits > full_bits) continue;

    llvm::IRBuilder<> builder(br);
    if (c.lhs_offset) lhs = builder.CreateAdd(lhs, const_cast<llvm::ConstantInt*>(c.lhs_offset));
    if (c.rhs_offset) rhs = builder.CreateAdd(rhs, const_cast<llvm::ConstantInt*>(c.rhs_offset));
    if (c.bits < full_bits) {
      llvm::Type* narrow = builder.getIntNTy(c.bits);
      lhs = builder.CreateTrunc(lhs, narrow);
      rhs = builder.CreateTrunc(rhs, narrow);
    }
    llvm::Value* cmp = builder.CreateICmp(c.predicate, lhs, rhs);

    llvm::Value* old_cond = br->getCondition();
    if (auto* old_inst = llvm::dyn_cast<llvm::Instruction>(old_cond)) {
      if (auto* cmp_inst = llvm::dyn_cast<llvm::Instruction>(cmp)) {
        if (llvm::MDNode* va_md = old_inst->getMetadata(va_md_kind)) cmp_inst->setMetadata(va_md_kind, va_md);
      }
    }
    br->setCondition(cmp);
    old_conditions.emplace_back(old_cond);
    ++rewritten;
  }

  for (llvm::WeakTrackingVH& vh : old_conditions) {
    if (vh) llvm::RecursivelyDeleteTriviallyDeadInstructions(vh);
  }
  return switches + rewritten;
}

}  // namespace karyo::passes
