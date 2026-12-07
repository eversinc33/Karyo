#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>

#include <optional>

namespace karyo::passes {

inline constexpr unsigned kMaxEvalBits = 128;

/// Evaluates an integer binary operator on `APInt` operands up to `kMaxEvalBits`.
/// Returns `std::nullopt` on unsupported opcodes, division/remainder UB, or overshifts
/// (recording overshifts in `saw_overshift` when provided).
inline std::optional<llvm::APInt> eval_binary_op(unsigned opc, const llvm::APInt& a, const llvm::APInt& b,
                                                 bool* saw_overshift = nullptr) {
  unsigned bw = a.getBitWidth();
  if (bw == 0 || bw > kMaxEvalBits || b.getBitWidth() != bw) return std::nullopt;
  switch (opc) {
    case llvm::Instruction::Add:
      return a + b;
    case llvm::Instruction::Sub:
      return a - b;
    case llvm::Instruction::Mul:
      return a * b;
    case llvm::Instruction::UDiv:
      if (b.isZero()) return std::nullopt;
      return a.udiv(b);
    case llvm::Instruction::SDiv:
      if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes())) return std::nullopt;
      return a.sdiv(b);
    case llvm::Instruction::URem:
      if (b.isZero()) return std::nullopt;
      return a.urem(b);
    case llvm::Instruction::SRem:
      if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes())) return std::nullopt;
      return a.srem(b);
    case llvm::Instruction::And:
      return a & b;
    case llvm::Instruction::Or:
      return a | b;
    case llvm::Instruction::Xor:
      return a ^ b;
    case llvm::Instruction::Shl:
      if (b.uge(bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.shl(b);
    case llvm::Instruction::LShr:
      if (b.uge(bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.lshr(b);
    case llvm::Instruction::AShr:
      if (b.uge(bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.ashr(b);
    default:
      return std::nullopt;
  }
}

/// Evaluates `ZExt`, `SExt`, or `Trunc` on an `APInt` up to `kMaxEvalBits`.
inline std::optional<llvm::APInt> eval_cast_op(unsigned opc, const llvm::APInt& src, unsigned dst_bits) {
  unsigned src_bits = src.getBitWidth();
  if (src_bits == 0 || src_bits > kMaxEvalBits || dst_bits == 0 || dst_bits > kMaxEvalBits) {
    return std::nullopt;
  }
  switch (opc) {
    case llvm::Instruction::ZExt:
      if (dst_bits < src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.zext(dst_bits);
    case llvm::Instruction::SExt:
      if (dst_bits < src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.sext(dst_bits);
    case llvm::Instruction::Trunc:
      if (dst_bits > src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.trunc(dst_bits);
    default:
      return std::nullopt;
  }
}

/// Evaluates an integer comparison predicate on equal-width `APInt` operands.
inline bool eval_icmp_op(llvm::CmpInst::Predicate pred, const llvm::APInt& a, const llvm::APInt& b) {
  return llvm::ICmpInst::compare(a, b, pred);
}

}  // namespace karyo::passes
