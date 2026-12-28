#pragma once

#include "cobra/core/Expr.h"
#include "cobra/core/Simplifier.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "llvm/ADT/DenseSet.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Value.h"

namespace cobra {

struct MBACandidate {
  llvm::Instruction *root;
  std::vector<llvm::Value *> leaf_values;
  std::vector<std::string> var_names;
  std::vector<uint64_t> sig;
  uint32_t bitwidth;
  std::unique_ptr<Expr> expr;
  Evaluator evaluator;
  std::vector<std::vector<std::unique_ptr<Expr>>> phi_arm_groups;
  std::vector<llvm::Instruction *> tree_insts;
};

// Returns true if `inst` is an integer instruction eligible to be the root of
// an MBA candidate tree (arithmetic/bitwise op or trunc from <= 64-bit int).
bool IsEligibleMbaRoot(const llvm::Instruction &inst);

// Extract a single MBA candidate rooted at `root`.
// - Enforces instruction count, AST node budget, and `max_vars` leaf caps.
// - Skips pure add/sub/shl trees that contain no bitwise ops or multiplies.
// - Ignores dead users in `dead_insts` when determining external uses.
// - When `scoped_peel` is true, performs fixpoint external-user peeling so any
//   internal node (other than `root`) with a live user outside the cone becomes
//   a leaf, isolating embedded MBAs inside larger functions while keeping
//   internal DAG diamonds intact.
// - If `out_had_peeled` is non-null, sets it to true iff peeling removed at
//   least one node from the discovered cone.
std::optional<MBACandidate> ExtractMbaCandidate(llvm::Instruction &root, const llvm::DominatorTree &dt,
                                                uint32_t min_ast_size, uint32_t max_vars, bool scoped_peel,
                                                const llvm::DenseSet<llvm::Instruction *> &dead_insts,
                                                bool *out_had_peeled = nullptr);

}  // namespace cobra
