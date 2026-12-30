#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Value.h>

#include <cstdint>
#include <utility>

namespace karyo::passes::mba_detail {

// Returns the multiplicative inverse of odd `a` modulo `2^a.getBitWidth()`.
llvm::APInt mod_inverse_odd(const llvm::APInt& a);

// Matches `v == (base << shift_k)` via `shl`, `mul` by power-of-2 > 1, or `add x, x` (`shift_k == 1`).
// When `root_bb` / `peel_set` are non-null, restricts matches to `root_bb` outside `peel_set`.
bool match_shift_factor(llvm::Value* v, unsigned bw, const llvm::BasicBlock* root_bb, llvm::Value*& base,
                        unsigned& shift_k, const llvm::SmallPtrSetImpl<const llvm::Instruction*>* peel_set = nullptr);

// Emits (`B != nullptr`) or dry-run counts (`B == nullptr`) `const_term + sum(c_i * v_i)`
// with zero poison flags and <= 1 use per leaf.
llvm::Value* emit_or_count_affine(llvm::ArrayRef<std::pair<llvm::Value*, llvm::APInt>> terms,
                                  const llvm::APInt& const_term, llvm::Type* ity, llvm::IRBuilder<>* B,
                                  unsigned& out_ops);

// Matches `cand == ~base` via direct bitwise NOT, `x - 1 == ~(-x)`, or `(~K) - x == ~(x + K)`.
bool is_not_of(llvm::Value* cand, llvm::Value* base, llvm::Value** shared_var = nullptr,
               bool* prefer_keep_base = nullptr);

// Exact 2-level stratified Zhou / SiMBA linear-MBA solver (arbitrary integer widths 2..128).
llvm::Value* try_simplify_stratified_linear_mba(llvm::Instruction* I, const llvm::DominatorTree& DT,
                                                const llvm::DenseSet<const llvm::Value*>& freeze_cone,
                                                llvm::IRBuilder<>& B, bool* out_created_freeze = nullptr);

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
