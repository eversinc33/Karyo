#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Value.h>

#include <cstdint>

namespace karyo::passes::mba_detail {

// Returns the multiplicative inverse of odd `a` modulo `2^a.getBitWidth()`.
llvm::APInt mod_inverse_odd(const llvm::APInt& a);

// Recombines 2-limb split-carry ADD+ADC patterns (constant-offset and general `x + y`)
// for arbitrary integer bitwidth W >= 2 and split width 1 <= K < W into plain `add iW`.
llvm::Value* try_simplify_split_carry_add(llvm::Instruction* I, const llvm::DataLayout& dl, llvm::IRBuilder<>& B);

// Recombines 2-limb split constant multiplies for arbitrary width `2 <= W <= 128`.
llvm::Value* try_simplify_split_mul(llvm::Instruction* I, const llvm::DataLayout& dl, const llvm::DominatorTree& DT,
                                    llvm::IRBuilder<>& B, bool* out_created_freeze = nullptr);

// Dominator-scoped associative/commutative/idempotent CSE for plain `or i1` and `and i1` trees.
uint32_t cse_assoc_i1_logic(llvm::Function& F, const llvm::DominatorTree& DT);

// Un-encodes natural-loop affine induction variables stepped by a large constant `|STEP| > 64`.
uint32_t unencode_odd_mul_loop_ivs(llvm::Function& F, const llvm::DominatorTree& DT);

}  // namespace karyo::passes::mba_detail
