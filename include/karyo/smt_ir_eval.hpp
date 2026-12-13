#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Value.h>
#include <karyo/smt.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace karyo {

/// Returns the fixed bit-width of an integer, pointer, floating-point, or fixed-vector LLVM type,
/// or `std::nullopt` for scalable, aggregate, or void types.
std::optional<unsigned> smt_fixed_type_bits(const llvm::Type* ty, uint32_t ptr_bits);

/// Converts an arbitrary-width `llvm::APInt` to an exact Bitwuzla bitvector constant.
smt::Expr smt_bv_from_apint(smt::Context& ctx, const llvm::APInt& ap);

/// Lowers an integer `llvm::CmpInst::Predicate` on equal-width bitvector operands into a Bitwuzla
/// Boolean expression, returning `std::nullopt` for non-integer predicates.
std::optional<smt::Expr> smt_eval_icmp_predicate(llvm::CmpInst::Predicate pred, const smt::Expr& a, const smt::Expr& b);

/// Result of lowering a pure LLVM value or instruction into a Bitwuzla bitvector expression.
struct SmtEvalResult {
  enum class Kind : uint8_t {
    Ok = 0,
    Unsupported = 1,
  };

  Kind kind = Kind::Unsupported;
  std::optional<smt::Expr> expr;
  std::string reason;

  bool ok() const { return kind == Kind::Ok && expr.has_value(); }

  static SmtEvalResult make_ok(smt::Expr e) {
    SmtEvalResult r;
    r.kind = Kind::Ok;
    r.expr = std::move(e);
    return r;
  }

  static SmtEvalResult make_unsupported(std::string why = {}) {
    SmtEvalResult r;
    r.kind = Kind::Unsupported;
    r.reason = std::move(why);
    return r;
  }
};

/// Environment and policy callbacks for lowering pure LLVM expressions into Bitwuzla bitvectors.
struct SmtIREvalContext {
  smt::Context& ctx;
  uint32_t ptr_bits = 64;

  /// Resolves an operand `const llvm::Value*` to its Bitwuzla bitvector expression.
  std::function<smt::Expr(const llvm::Value*)> eval_operand;

  /// Allocates a fresh unconstrained Bitwuzla bitvector symbol of width `bw` with name prefix `prefix`.
  std::function<smt::Expr(const char* prefix, unsigned bw)> fresh_sym;

  /// Guards an operation with definedness predicate `defined` (false => UB/poison).
  /// `total_res` is the total Bitwuzla expression when `defined` holds.
  std::function<smt::Expr(const smt::Expr& defined, const smt::Expr& total_res, unsigned bw)> on_ub;

  /// Notifies the caller when a `PoisonValue` is evaluated.
  std::function<void(const llvm::Value*, const std::string& reason)> on_poison;

  /// Optional callback invoked when an unsupported type or construct is encountered.
  std::function<void(const llvm::Value*, const std::string& reason)> on_unsound;
};

/// Evaluates `ConstantInt`, `PoisonValue`, `UndefValue`, and scalar `IntToPtr`/`PtrToInt`
/// `ConstantExpr` values into Bitwuzla bitvector expressions.
SmtEvalResult smt_eval_pure_value(const llvm::Value* v, const SmtIREvalContext& eval_ctx);

/// Evaluates pure scalar/integer LLVM instructions (`BinaryOperator`, `CastInst`, `ICmpInst`,
/// `SelectInst`, `FreezeInst`, `ExtractValueInst` over overflow intrinsics, and pure scalar
/// integer `IntrinsicInst`s) into Bitwuzla bitvector expressions.
SmtEvalResult smt_eval_pure_instruction(const llvm::Instruction* inst, const SmtIREvalContext& eval_ctx);

}  // namespace karyo
