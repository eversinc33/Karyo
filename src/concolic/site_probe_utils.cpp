#include "site_probe.hpp"

#include <karyo/intrinsics.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Metadata.h>

namespace karyo::concolic {

bool has_mem_state_expr(const std::shared_ptr<StateExpr>& e, int depth) {
  if (!e || depth > 32) return false;
  if (e->kind == StateExprKind::Mem) return true;
  return has_mem_state_expr(e->lhs, depth + 1) || has_mem_state_expr(e->rhs, depth + 1);
}

bool has_mem_key_exprs(const ConcolicOptions& opts) {
  const auto& nk = opts.node_key;
  if (has_mem_state_expr(nk.vpc_expr)) return true;
  for (const auto& ke : nk.key_exprs) {
    if (has_mem_state_expr(ke)) return true;
  }
  return false;
}

bool is_ret_like_tail(const llvm::CallInst* call) {
  const llvm::BasicBlock* pbb = call->getParent();
  if (!pbb) return false;
  for (const llvm::Instruction* cur = call->getNextNode(); cur != nullptr; cur = cur->getNextNode()) {
    if (llvm::isa<llvm::ReturnInst>(cur)) return true;
    if (auto* br = llvm::dyn_cast<llvm::BranchInst>(cur)) {
      if (!br->isUnconditional()) return false;
      const llvm::BasicBlock* dst = br->getSuccessor(0);
      for (const auto& di : *dst) {
        if (!llvm::isa<llvm::PHINode>(&di) && !llvm::isa<llvm::ReturnInst>(&di)) return false;
      }
      return llvm::isa<llvm::ReturnInst>(dst->getTerminator());
    }
    if (cur->mayHaveSideEffects() || cur->mayReadOrWriteMemory()) return false;
  }
  return false;
}

std::string get_site_md_bname(const llvm::CallInst* call) {
  if (!call) return {};
  if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
    if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
      return mds->getString().str();
    }
  }
  return {};
}

uint64_t get_jump_indirect_site_id(const llvm::CallInst* call) {
  if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != intrinsics::kJumpIndirect ||
      call->arg_size() < 3) {
    return 0;
  }
  if (auto* csid = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2)); csid && csid->getBitWidth() <= 64) {
    return csid->getZExtValue();
  }
  return 0;
}

}  // namespace karyo::concolic
