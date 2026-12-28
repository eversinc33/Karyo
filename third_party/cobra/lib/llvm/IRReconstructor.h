#pragma once

#include "MBADetector.h"
#include "cobra/core/Expr.h"

#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Value.h"

#include <cstdint>
#include <vector>

namespace cobra {

// Convert a simplified Expr tree back to LLVM IR instructions.
// var_map remaps simplified variable indices to original leaf indices
// (needed when aux variable elimination reduced the variable set).
// If empty, identity mapping is assumed.
// Any leaf referenced more than once in `expr` that is not guaranteed
// non-undef at `candidate.root` is frozen once and reused so reconstruction
// never introduces undef-duplication miscompilations.
llvm::Value *ReconstructIr(const Expr &expr, const MBACandidate &candidate, llvm::IRBuilder<> &builder,
                           const std::vector<uint32_t> &var_map = {}, const llvm::DominatorTree *dt = nullptr);

// Count the exact number of LLVM IR instructions `ReconstructIr` will emit for
// `expr` (including materialized freeze and zext/trunc casts).
uint32_t CountReconstructedIrOps(const Expr &expr, const MBACandidate &candidate,
                                 const std::vector<uint32_t> &var_map = {}, const llvm::DominatorTree *dt = nullptr);

}  // namespace cobra
