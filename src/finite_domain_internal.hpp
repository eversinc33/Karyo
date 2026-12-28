#pragma once

#include <karyo/finite_domain.hpp>
#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Value.h>

#include <algorithm>
#include <vector>

namespace karyo::finite_domain_detail {

inline constexpr unsigned kMaxEvalBits = ir::kMaxFiniteEvalBits;

inline DomainCertainty combine_and(DomainCertainty a, DomainCertainty b) {
  if (a == DomainCertainty::NotProven || b == DomainCertainty::NotProven) {
    return DomainCertainty::NotProven;
  }
  if (a == DomainCertainty::CycleAssumed || b == DomainCertainty::CycleAssumed) {
    return DomainCertainty::CycleAssumed;
  }
  return DomainCertainty::Proven;
}

inline bool apint_less(const llvm::APInt& a, const llvm::APInt& b) {
  if (a.getBitWidth() != b.getBitWidth()) {
    return a.getBitWidth() < b.getBitWidth();
  }
  return a.ult(b);
}

inline bool apint_equal(const llvm::APInt& a, const llvm::APInt& b) {
  return a.getBitWidth() == b.getBitWidth() && a == b;
}

inline void sort_and_dedup(std::vector<llvm::APInt>& vals) {
  std::sort(vals.begin(), vals.end(), apint_less);
  vals.erase(std::unique(vals.begin(), vals.end(), apint_equal), vals.end());
}

inline void populate_constants(FiniteTargets& out, const llvm::Value* root) {
  out.constants.clear();
  if (!root) return;
  auto* int_ty = llvm::dyn_cast<llvm::IntegerType>(root->getType());
  if (!int_ty) return;
  out.constants.reserve(out.values.size());
  for (const llvm::APInt& ap : out.values) {
    if (ap.getBitWidth() == int_ty->getBitWidth()) {
      out.constants.push_back(llvm::ConstantInt::get(int_ty->getContext(), ap));
    }
  }
}

inline bool is_supported_scalar_intrinsic(const llvm::IntrinsicInst* ii, unsigned& out_arity) {
  out_arity = ir::scalar_intrinsic_value_arity(ii);
  if (out_arity == 0 || !ii->getType()->isIntegerTy()) return false;
  const unsigned bw = ii->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > kMaxEvalBits) return false;
  for (unsigned i = 0; i < out_arity; ++i) {
    if (ii->getArgOperand(i)->getType() != ii->getType()) return false;
  }
  return true;
}

}  // namespace karyo::finite_domain_detail
