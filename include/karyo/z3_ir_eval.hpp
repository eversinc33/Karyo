#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Value.h>
#include <z3++.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace karyo {

/// Returns the fixed bit-width of an integer, pointer, floating-point, or fixed-vector LLVM type,
/// or `std::nullopt` for scalable, aggregate, or void types.
std::optional<unsigned> z3_fixed_type_bits(const llvm::Type* ty, uint32_t ptr_bits);

/// Converts an arbitrary-width `llvm::APInt` to an exact Z3 bitvector constant.
z3::expr z3_bv_from_apint(z3::context& ctx, const llvm::APInt& ap);

/// Result of lowering a pure LLVM value or instruction into a Z3 bitvector expression.
struct Z3EvalResult {
  enum class Kind : uint8_t {
    Ok = 0,
    Unsupported = 1,
  };

  Kind kind = Kind::Unsupported;
  std::optional<z3::expr> expr;
  std::string reason;

  bool ok() const { return kind == Kind::Ok && expr.has_value(); }

  static Z3EvalResult make_ok(z3::expr e) {
    Z3EvalResult r;
    r.kind = Kind::Ok;
    r.expr = std::move(e);
    return r;
  }

  static Z3EvalResult make_unsupported(std::string why = {}) {
    Z3EvalResult r;
    r.kind = Kind::Unsupported;
    r.reason = std::move(why);
    return r;
  }
};

/// Environment and policy callbacks for lowering pure LLVM expressions into Z3 bitvectors.
struct Z3IREvalContext {
  z3::context& ctx;
  uint32_t ptr_bits = 64;

  /// Resolves an operand `const llvm::Value*` to its Z3 bitvector expression.
  std::function<z3::expr(const llvm::Value*)> eval_operand;

  /// Allocates a fresh unconstrained Z3 bitvector symbol of width `bw` with name prefix `prefix`.
  std::function<z3::expr(const char* prefix, unsigned bw)> fresh_sym;

  /// Guards an operation with definedness predicate `defined` (false => UB/poison).
  /// `total_res` is the total Z3 expression when `defined` holds.
  std::function<z3::expr(const z3::expr& defined, const z3::expr& total_res, unsigned bw)> on_ub;

  /// Notifies the caller when a `PoisonValue` is evaluated.
  std::function<void(const llvm::Value*, const std::string& reason)> on_poison;

  /// Optional callback invoked when an unsupported type or construct is encountered.
  std::function<void(const llvm::Value*, const std::string& reason)> on_unsound;
};

/// Evaluates `ConstantInt`, `PoisonValue`, `UndefValue`, and scalar `IntToPtr`/`PtrToInt`
/// `ConstantExpr` values into Z3 bitvector expressions.
Z3EvalResult z3_eval_pure_value(const llvm::Value* v, const Z3IREvalContext& eval_ctx);

/// Evaluates pure scalar/integer LLVM instructions (`BinaryOperator`, `CastInst`, `ICmpInst`,
/// `SelectInst`, `FreezeInst`, `ExtractValueInst` over overflow intrinsics, and pure scalar
/// integer `IntrinsicInst`s) into Z3 bitvector expressions.
Z3EvalResult z3_eval_pure_instruction(const llvm::Instruction* inst, const Z3IREvalContext& eval_ctx);

}  // namespace karyo
