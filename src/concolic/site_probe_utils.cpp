#include "site_probe.hpp"

#include <karyo/intrinsics.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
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

const llvm::Value* strip_not_i1(const llvm::Value* v, bool& out_inv) {
  out_inv = false;
  while (v) {
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getOpcode() == llvm::Instruction::Xor) {
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->isOne()) {
        out_inv = !out_inv;
        v = op0;
        continue;
      }
      if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->isOne()) {
        out_inv = !out_inv;
        v = op1;
        continue;
      }
    }
    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      const auto pred = ic->getPredicate();
      if (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE) {
        const llvm::Value* op0 = ic->getOperand(0);
        const llvm::Value* op1 = ic->getOperand(1);
        const llvm::Value* inner = nullptr;
        const llvm::ConstantInt* ci = nullptr;
        if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->getBitWidth() == 1) {
          inner = op0;
          ci = c1;
        } else if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->getBitWidth() == 1) {
          inner = op1;
          ci = c0;
        }
        if (inner && ci) {
          if ((pred == llvm::ICmpInst::ICMP_EQ) != ci->isOne()) out_inv = !out_inv;
          v = inner;
          continue;
        }
      }
    }
    break;
  }
  return v;
}

bool cond_cone_has_undef_or_poison(const llvm::Value* root) {
  if (!root) return true;
  constexpr size_t kMaxNodes = 512;
  llvm::SmallVector<const llvm::Value*, 32> wl;
  llvm::DenseSet<const llvm::Value*> visited;
  wl.push_back(root);
  visited.insert(root);

  while (!wl.empty()) {
    const llvm::Value* v = wl.pop_back_val();
    if (!v || llvm::isa<llvm::UndefValue>(v)) return true;
    if (llvm::isa<llvm::FreezeInst>(v)) continue;

    auto push_op = [&](const llvm::Value* op) -> bool {
      if (!op || llvm::isa<llvm::UndefValue>(op)) return false;
      if (visited.insert(op).second) {
        if (visited.size() > kMaxNodes) return false;
        wl.push_back(op);
      }
      return true;
    };

    if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      for (const llvm::Value* op : ce->operands()) {
        if (!push_op(op)) return true;
      }
      continue;
    }
    if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      if (!ii->mayReadOrWriteMemory()) {
        for (const llvm::Value* arg : ii->args()) {
          if (!push_op(arg)) return true;
        }
      }
      continue;
    }
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (llvm::isa<llvm::BinaryOperator>(inst) || llvm::isa<llvm::UnaryOperator>(inst) ||
          llvm::isa<llvm::CastInst>(inst) || llvm::isa<llvm::ICmpInst>(inst) || llvm::isa<llvm::SelectInst>(inst) ||
          llvm::isa<llvm::ExtractValueInst>(inst) || llvm::isa<llvm::InsertValueInst>(inst) ||
          llvm::isa<llvm::GetElementPtrInst>(inst)) {
        for (const llvm::Value* op : inst->operands()) {
          if (!push_op(op)) return true;
        }
      } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
        for (const llvm::Value* iv : phi->incoming_values()) {
          if (!push_op(iv)) return true;
        }
      }
    }
  }
  return false;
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
