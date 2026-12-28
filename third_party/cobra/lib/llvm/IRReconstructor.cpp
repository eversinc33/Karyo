#include "IRReconstructor.h"
#include "MBADetector.h"
#include "cobra/core/Expr.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Value.h"

#include <cstdint>
#include <vector>

namespace cobra {

namespace {

uint32_t ResolveLeafIndex(uint32_t var_index, const std::vector<uint32_t> &var_map) {
  return var_map.empty() ? var_index : var_map[var_index];
}

void CountLeafUses(const Expr &expr, const std::vector<uint32_t> &var_map,
                   llvm::DenseMap<uint32_t, uint32_t> &use_counts) {
  if (expr.kind == Expr::Kind::kVariable) {
    ++use_counts[ResolveLeafIndex(expr.var_index, var_map)];
    return;
  }
  for (const auto &child : expr.children) {
    if (child != nullptr) {
      CountLeafUses(*child, var_map, use_counts);
    }
  }
}

llvm::Value *ReconstructIrImpl(const Expr &expr, const MBACandidate &candidate, llvm::IRBuilder<> &builder,
                               const std::vector<uint32_t> &var_map,
                               const llvm::DenseMap<uint32_t, llvm::Value *> &materialized_leaves) {
  auto *int_ty = builder.getIntNTy(candidate.bitwidth);

  switch (expr.kind) {
    case Expr::Kind::kConstant:
      return llvm::ConstantInt::get(int_ty, expr.constant_val);

    case Expr::Kind::kVariable: {
      const uint32_t leaf_idx = ResolveLeafIndex(expr.var_index, var_map);
      auto it = materialized_leaves.find(leaf_idx);
      if (it != materialized_leaves.end()) {
        return it->second;
      }
      llvm::Value *lv = candidate.leaf_values[leaf_idx];
      if (lv->getType() != int_ty) {
        lv = builder.CreateZExtOrTrunc(lv, int_ty, "cobra.leaf");
      }
      return lv;
    }

    case Expr::Kind::kAdd: {
      if (expr.children[1]->kind == Expr::Kind::kNeg) {
        auto *lhs = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
        auto *rhs = ReconstructIrImpl(*expr.children[1]->children[0], candidate, builder, var_map, materialized_leaves);
        return builder.CreateSub(lhs, rhs, "cobra.sub");
      }
      if (expr.children[0]->kind == Expr::Kind::kNeg) {
        auto *lhs = ReconstructIrImpl(*expr.children[1], candidate, builder, var_map, materialized_leaves);
        auto *rhs = ReconstructIrImpl(*expr.children[0]->children[0], candidate, builder, var_map, materialized_leaves);
        return builder.CreateSub(lhs, rhs, "cobra.sub");
      }
      auto *lhs = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
      auto *rhs = ReconstructIrImpl(*expr.children[1], candidate, builder, var_map, materialized_leaves);
      return builder.CreateAdd(lhs, rhs, "cobra.add");
    }
    case Expr::Kind::kMul: {
      auto *lhs = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
      auto *rhs = ReconstructIrImpl(*expr.children[1], candidate, builder, var_map, materialized_leaves);
      return builder.CreateMul(lhs, rhs, "cobra.mul");
    }
    case Expr::Kind::kAnd: {
      auto *lhs = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
      auto *rhs = ReconstructIrImpl(*expr.children[1], candidate, builder, var_map, materialized_leaves);
      return builder.CreateAnd(lhs, rhs, "cobra.and");
    }
    case Expr::Kind::kOr: {
      auto *lhs = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
      auto *rhs = ReconstructIrImpl(*expr.children[1], candidate, builder, var_map, materialized_leaves);
      return builder.CreateOr(lhs, rhs, "cobra.or");
    }
    case Expr::Kind::kXor: {
      auto *lhs = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
      auto *rhs = ReconstructIrImpl(*expr.children[1], candidate, builder, var_map, materialized_leaves);
      return builder.CreateXor(lhs, rhs, "cobra.xor");
    }
    case Expr::Kind::kNot: {
      auto *operand = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
      auto *neg_one = llvm::ConstantInt::getAllOnesValue(int_ty);
      return builder.CreateXor(operand, neg_one, "cobra.not");
    }
    case Expr::Kind::kNeg: {
      auto *operand = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
      return builder.CreateNeg(operand, "cobra.neg");
    }
    case Expr::Kind::kShr: {
      auto *operand = ReconstructIrImpl(*expr.children[0], candidate, builder, var_map, materialized_leaves);
      auto *amount = llvm::ConstantInt::get(int_ty, expr.constant_val);
      return builder.CreateLShr(operand, amount, "cobra.shr");
    }
  }
  return nullptr;  // unreachable
}

}  // namespace

llvm::Value *ReconstructIr(const Expr &expr, const MBACandidate &candidate, llvm::IRBuilder<> &builder,
                           const std::vector<uint32_t> &var_map, const llvm::DominatorTree *dt) {
  auto *int_ty = builder.getIntNTy(candidate.bitwidth);

  llvm::DenseMap<uint32_t, uint32_t> use_counts;
  CountLeafUses(expr, var_map, use_counts);

  // Materialize leaves in deterministic leaf-index order so emitted freeze /
  // zext / trunc instructions have a stable IR order.
  llvm::DenseMap<uint32_t, llvm::Value *> materialized_leaves;
  for (uint32_t idx = 0; idx < static_cast<uint32_t>(candidate.leaf_values.size()); ++idx) {
    auto it = use_counts.find(idx);
    if (it == use_counts.end() || it->second == 0) {
      continue;
    }
    llvm::Value *lv = candidate.leaf_values[idx];
    if (it->second > 1 && !llvm::isGuaranteedNotToBeUndef(lv, /*AC=*/nullptr, candidate.root, dt)) {
      lv = builder.CreateFreeze(lv, "cobra.frz");
    }
    if (lv->getType() != int_ty) {
      lv = builder.CreateZExtOrTrunc(lv, int_ty, "cobra.leaf");
    }
    materialized_leaves[idx] = lv;
  }

  return ReconstructIrImpl(expr, candidate, builder, var_map, materialized_leaves);
}

namespace {

uint32_t CountExprIrOps(const Expr &expr) {
  switch (expr.kind) {
    case Expr::Kind::kConstant:
    case Expr::Kind::kVariable:
      return 0;
    case Expr::Kind::kAdd:
      if (expr.children[1]->kind == Expr::Kind::kNeg) {
        return 1 + CountExprIrOps(*expr.children[0]) + CountExprIrOps(*expr.children[1]->children[0]);
      }
      if (expr.children[0]->kind == Expr::Kind::kNeg) {
        return 1 + CountExprIrOps(*expr.children[1]) + CountExprIrOps(*expr.children[0]->children[0]);
      }
      return 1 + CountExprIrOps(*expr.children[0]) + CountExprIrOps(*expr.children[1]);
    case Expr::Kind::kMul:
    case Expr::Kind::kAnd:
    case Expr::Kind::kOr:
    case Expr::Kind::kXor:
      return 1 + CountExprIrOps(*expr.children[0]) + CountExprIrOps(*expr.children[1]);
    case Expr::Kind::kNot:
    case Expr::Kind::kNeg:
    case Expr::Kind::kShr:
      return 1 + CountExprIrOps(*expr.children[0]);
  }
  return 0;
}

}  // namespace

uint32_t CountReconstructedIrOps(const Expr &expr, const MBACandidate &candidate, const std::vector<uint32_t> &var_map,
                                 const llvm::DominatorTree *dt) {
  uint32_t ops = CountExprIrOps(expr);
  llvm::DenseMap<uint32_t, uint32_t> use_counts;
  CountLeafUses(expr, var_map, use_counts);

  for (const auto &[leaf_idx, count] : use_counts) {
    if (count == 0) {
      continue;
    }
    llvm::Value *lv = candidate.leaf_values[leaf_idx];
    if (count > 1 && !llvm::isGuaranteedNotToBeUndef(lv, /*AC=*/nullptr, candidate.root, dt)) {
      ++ops;
    }
    if (lv->getType()->getIntegerBitWidth() != candidate.bitwidth) {
      ++ops;
    }
  }
  return ops;
}

}  // namespace cobra
