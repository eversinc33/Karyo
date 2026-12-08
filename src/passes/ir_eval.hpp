#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Operator.h>

#include <optional>
#include <vector>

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

/// Returns `true` if `bo` carries poison-generating flags (`nsw`, `nuw`, `exact`, or `disjoint`)
/// violated by `(a, b) -> res`.
inline bool has_poison_flags_violated(const llvm::BinaryOperator& bo, const llvm::APInt& a, const llvm::APInt& b,
                                      const llvm::APInt& res) {
  if (const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(&bo); pdo && pdo->isDisjoint()) {
    if ((a & b) != 0) return true;
  }
  const unsigned opc = bo.getOpcode();
  if (const auto* ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(&bo)) {
    bool ov = false;
    if (ob->hasNoUnsignedWrap()) {
      switch (opc) {
        case llvm::Instruction::Add:
          (void)a.uadd_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Sub:
          if (a.ult(b)) return true;
          break;
        case llvm::Instruction::Mul:
          (void)a.umul_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Shl:
          if (b.uge(a.getBitWidth())) return false;
          if (res.lshr(b) != a) return true;
          break;
        default:
          break;
      }
    }
    if (ob->hasNoSignedWrap()) {
      switch (opc) {
        case llvm::Instruction::Add:
          (void)a.sadd_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Sub:
          (void)a.ssub_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Mul:
          (void)a.smul_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Shl:
          if (b.uge(a.getBitWidth())) return false;
          if (res.ashr(b) != a) return true;
          break;
        default:
          break;
      }
    }
  }
  if (const auto* peo = llvm::dyn_cast<llvm::PossiblyExactOperator>(&bo); peo && peo->isExact()) {
    switch (opc) {
      case llvm::Instruction::UDiv:
        if (b.isZero()) return false;
        if (!a.urem(b).isZero()) return true;
        break;
      case llvm::Instruction::SDiv:
        if (b.isZero()) return false;
        if (!a.srem(b).isZero()) return true;
        break;
      case llvm::Instruction::LShr:
      case llvm::Instruction::AShr:
        if (b.uge(a.getBitWidth())) return false;
        if (res.shl(b) != a) return true;
        break;
      default:
        break;
    }
  }
  return false;
}

/// Evaluates `BinaryOperator` on concrete operands, returning `std::nullopt` on UB, overshift,
/// or violated poison-generating flags (`nsw`, `nuw`, `exact`, `disjoint`).
inline std::optional<llvm::APInt> eval_binary_inst_checked(const llvm::BinaryOperator& bo, const llvm::APInt& a,
                                                           const llvm::APInt& b, bool* saw_overshift = nullptr) {
  auto res = eval_binary_op(bo.getOpcode(), a, b, saw_overshift);
  if (!res || has_poison_flags_violated(bo, a, b, *res)) return std::nullopt;
  return res;
}

/// Evaluates `ZExt`, `SExt`, or `Trunc` `CastInst`, returning `std::nullopt` if cast poison flags
/// (`nneg`, `nuw`, `nsw`) are violated.
inline std::optional<llvm::APInt> eval_cast_inst_checked(const llvm::CastInst& ci, const llvm::APInt& src,
                                                         unsigned dst_bits) {
  if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(&ci); nni && nni->hasNonNeg()) {
    if (src.isNegative()) return std::nullopt;
  }
  auto res = eval_cast_op(ci.getOpcode(), src, dst_bits);
  if (!res) return std::nullopt;
  if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(&ci)) {
    unsigned src_bits = src.getBitWidth();
    if (trunc->hasNoUnsignedWrap() && res->zext(src_bits) != src) return std::nullopt;
    if (trunc->hasNoSignedWrap() && res->sext(src_bits) != src) return std::nullopt;
  }
  return res;
}

/// Collects all values in `F` that reach any `FreezeInst` operand (walking dataflow edges
/// backwards). Simplifications that may introduce or strip `poison`/`undef` must not alter
/// instructions in this cone.
inline llvm::DenseSet<const llvm::Value*> collect_freeze_cone(const llvm::Function& F) {
  llvm::DenseSet<const llvm::Value*> cone;
  std::vector<const llvm::Value*> work;
  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(&I)) {
        if (const llvm::Value* op = fr->getOperand(0); cone.insert(op).second) {
          work.push_back(op);
        }
      }
    }
  }
  while (!work.empty()) {
    const llvm::Value* v = work.back();
    work.pop_back();
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      for (const llvm::Value* op : inst->operands()) {
        if (cone.insert(op).second) work.push_back(op);
      }
    }
  }
  return cone;
}

}  // namespace karyo::passes
