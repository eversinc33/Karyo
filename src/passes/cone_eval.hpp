#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/Value.h>

#include <optional>

namespace llvm {
class DominatorTree;
class Instruction;
}  // namespace llvm

namespace karyo::passes {

/// Returns true iff `root` is provably neither `undef` nor `poison` at `ctx_inst`, extending
/// `llvm::isGuaranteedNotToBeUndefOrPoison` coinductively across reachable `PHINode` cycles of
/// total, flag-free scalar instructions (`add`/`sub`/`mul`/`and`/`or`/`xor`, `icmp`, `select`,
/// `zext`/`sext`/`trunc`) while switching to context-insensitive queries once a `PHINode` is crossed.
bool is_provably_not_undef_or_poison(llvm::Value* root, const llvm::Instruction* ctx_inst,
                                     const llvm::DominatorTree& DT);

/// Strips up to 4 outer boolean `not` (`xor i1 %x, true`) wrappers from `cond`, returning the
/// underlying value and setting `out_flipped` to the parity of stripped negations.
llvm::Value* strip_bool_nots(llvm::Value* cond, bool& out_flipped);

/// Evaluates a pure integer/boolean SSA expression under bindings `env` (values standing for SSA values), through
/// constants, `freeze`, casts, `select`, `icmp`, binary operators, scalar integer intrinsics (`fshl`, `fshr`,
/// `bswap`, `bitreverse`, `ctlz`, `cttz`, `ctpop`, `abs`, `{s,u}{min,max}`), and the fields of
/// `{s,u}{add,sub,mul}.with.overflow`, all by `ir_semantics.hpp`'s shared evaluator. Returns the value when it is
/// determined.
/// - `out_may_be_poison`: the value returned may carry `poison` or `undef` (an absorbing operation whose other operand
///   is unknown, or a chosen `select` arm that may).
/// - `out_poison`: no value is returned because the expression is `poison` under `env` for certain: a violated
///   poison flag of a non-division operation (`nsw`, `nuw`, `disjoint`, an `exact` shift), of a cast (`nneg`,
///   `trunc nuw/nsw`), or of a scalar intrinsic (`ctlz`/`cttz` of `0` or `abs` of `INT_MIN` with poison-flag `true`),
///   or an out-of-range shift, on operands whose values are known, or a `poison` constant, reaching
///   the root through operations that propagate it (divisions, which may be immediate UB instead, never report it).
std::optional<llvm::APInt> try_eval_under_env(llvm::Value* root, const llvm::DenseMap<llvm::Value*, llvm::APInt>& env,
                                              bool* out_may_be_poison = nullptr, bool* out_poison = nullptr);

/// `try_eval_under_env` with the single binding `bound_var = bound_val`.
std::optional<llvm::APInt> try_eval_under_const(llvm::Value* root, llvm::Value* bound_var, const llvm::APInt& bound_val,
                                                bool* out_may_be_poison = nullptr, bool* out_poison = nullptr);

}  // namespace karyo::passes
