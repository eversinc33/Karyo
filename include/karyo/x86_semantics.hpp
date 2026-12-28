#pragma once

#include <karyo/types.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Value.h>

#include <algorithm>
#include <cstdint>
#include <span>
#include <string_view>

namespace karyo {

/// Classification of how a sub-register write updates its canonical parent register.
enum class SubRegWritePolicy : uint8_t {
  /// Write spans the entire parent register at byte offset 0.
  FullReplace,
  /// Write replaces the low portion and zeroes all upper bits (x86-64 32-bit GPR writes).
  ZeroExtendFull,
  /// Write modifies only its byte range and preserves surrounding bits (8/16-bit, AH..DH, sub-vector).
  PreserveOuter,
};

/// Detailed update plan for writing a sub-register into its canonical parent register.
struct SubRegWritePlan {
  SubRegWritePolicy policy = SubRegWritePolicy::PreserveOuter;
  uint32_t parent_bytes = 0;
  uint32_t write_bytes = 0;
  uint32_t byte_offset = 0;
  uint32_t bit_shift = 0;
  uint32_t bit_width = 0;
  uint32_t zero_hi_byte_offset = 0;
  uint32_t zero_hi_bytes = 0;
};

/// Returns true iff `sleigh_offset` is the base SLEIGH register offset of an x86-64 64-bit GPR.
inline constexpr bool is_x64_gpr_offset(uint64_t sleigh_offset) {
  for (const auto& reg : kX64GprLayout) {
    if (reg.sleigh_offset == sleigh_offset) return true;
  }
  return false;
}

/// Determines the architectural sub-register write policy for writing `write_bytes` at
/// `byte_offset` inside a `parent_bytes`-wide canonical register.
inline constexpr SubRegWritePolicy classify_subreg_write(Arch arch, bool parent_is_gpr, uint32_t parent_bytes,
                                                         uint32_t byte_offset, uint32_t write_bytes) {
  if (byte_offset == 0 && write_bytes == parent_bytes) {
    return SubRegWritePolicy::FullReplace;
  }
  if (arch == Arch::X86_64 && parent_is_gpr && parent_bytes == 8 && byte_offset == 0 && write_bytes == 4) {
    return SubRegWritePolicy::ZeroExtendFull;
  }
  return SubRegWritePolicy::PreserveOuter;
}

/// Builds a complete `SubRegWritePlan` describing how a sub-register write updates its parent.
inline constexpr SubRegWritePlan plan_subreg_write(Arch arch, bool parent_is_gpr, uint32_t parent_bytes,
                                                   uint32_t byte_offset, uint32_t write_bytes) {
  SubRegWritePlan plan;
  plan.policy = classify_subreg_write(arch, parent_is_gpr, parent_bytes, byte_offset, write_bytes);
  plan.parent_bytes = parent_bytes;
  plan.write_bytes = write_bytes;
  plan.byte_offset = byte_offset;
  plan.bit_shift = byte_offset * 8u;
  plan.bit_width = write_bytes * 8u;
  if (plan.policy == SubRegWritePolicy::ZeroExtendFull) {
    plan.zero_hi_byte_offset = write_bytes;
    plan.zero_hi_bytes = parent_bytes - write_bytes;
  }
  return plan;
}

/// Bitmask covering bits `[bit_shift, bit_shift + write_bits)` within a `parent_bits`-wide register.
inline llvm::APInt subreg_write_bit_mask(unsigned parent_bits, unsigned bit_shift, unsigned write_bits) {
  return llvm::APInt::getBitsSet(parent_bits, bit_shift, bit_shift + write_bits);
}

/// Returns the architectural x86 shift-count mask (`0x3F` for 64-bit operands, `0x1F` otherwise).
inline constexpr uint64_t x86_shift_count_mask(unsigned bit_width) {
  return (bit_width == 64u) ? 0x3FULL : 0x1FULL;
}

/// Masks a shift count according to x86 architectural rules.
inline constexpr uint64_t mask_x86_shift_count(uint64_t count, unsigned bit_width) {
  return count & x86_shift_count_mask(bit_width);
}

/// Returns true iff `count` is in the LLVM defined shift range `[0, bit_width)`.
inline constexpr bool is_shift_count_defined(uint64_t count, unsigned bit_width) {
  return count < static_cast<uint64_t>(bit_width);
}

/// Returns true iff `count` is in the LLVM defined shift range `[0, bit_width)`.
inline bool is_shift_count_defined(const llvm::APInt& count, unsigned bit_width) {
  return count.ult(bit_width);
}

/// Clamps an arithmetic right-shift count to `[0, bit_width - 1]` for sign-bit saturation.
inline constexpr unsigned clamped_ashr_count(uint64_t count, unsigned bit_width) {
  if (bit_width == 0u) return 0u;
  return is_shift_count_defined(count, bit_width) ? static_cast<unsigned>(count) : (bit_width - 1u);
}

/// Evaluates P-Code logical left shift (`CPUI_INT_LEFT`), returning 0 when `rhs >= bit_width`.
llvm::APInt eval_pcode_shl(const llvm::APInt& lhs, const llvm::APInt& rhs);

/// Evaluates P-Code logical right shift (`CPUI_INT_RIGHT`), returning 0 when `rhs >= bit_width`.
llvm::APInt eval_pcode_lshr(const llvm::APInt& lhs, const llvm::APInt& rhs);

/// Evaluates P-Code arithmetic right shift (`CPUI_INT_SRIGHT`), saturating to sign fill when `rhs >= bit_width`.
llvm::APInt eval_pcode_ashr(const llvm::APInt& lhs, const llvm::APInt& rhs);

/// Emits poison-free LLVM IR for P-Code `CPUI_INT_LEFT` (returns 0 when `rhs >= bit_width`).
llvm::Value* emit_pcode_shl(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs);

/// Emits poison-free LLVM IR for P-Code `CPUI_INT_RIGHT` (returns 0 when `rhs >= bit_width`).
llvm::Value* emit_pcode_lshr(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs);

/// Emits poison-free LLVM IR for P-Code `CPUI_INT_SRIGHT` (saturates to sign fill when `rhs >= bit_width`).
llvm::Value* emit_pcode_ashr(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs);

/// Attempts to fold a bitwise OR of complementary guarded/masked shifts
/// (`(A << c) | select(c == 0, 0, B >> (W - c))` or its right-shift mirror)
/// into a single poison-free `llvm.fshl` / `llvm.fshr` intrinsic. Returns `nullptr` if not matched.
llvm::Value* try_fold_funnel_shift_or(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs,
                                      const llvm::Instruction* ctx_inst = nullptr,
                                      const llvm::DominatorTree* dt = nullptr);

/// Returns the bitmask isolating the low `min(lo_bits, out_bits)` bits for `CPUI_PIECE`.
inline llvm::APInt piece_low_mask(unsigned out_bits, unsigned lo_bits) {
  return llvm::APInt::getLowBitsSet(out_bits, std::min(out_bits, lo_bits));
}

/// Evaluates `CPUI_PIECE(hi, lo)` with `lo` masked to `lo_bits` and output truncated/extended to `out_bits`.
llvm::APInt eval_pcode_piece(const llvm::APInt& hi, const llvm::APInt& lo, unsigned out_bits, unsigned lo_bits);

/// Emits poison-free LLVM IR for `CPUI_PIECE(hi, lo)`, masking `lo` to `lo_bits` before ORing with `hi << lo_bits`.
llvm::Value* emit_pcode_piece(llvm::IRBuilder<>& builder, llvm::Value* hi, llvm::Value* lo, unsigned out_bits,
                              unsigned lo_bits);

/// Returns true iff unsigned division/remainder by `rhs` at `bit_width` (1..64) is defined (`rhs != 0`).
inline constexpr bool is_udiv_defined(uint64_t rhs, unsigned bit_width = 64u) {
  if (bit_width == 0u || bit_width > 64u) return false;
  const uint64_t mask = (bit_width == 64u) ? ~uint64_t{0} : ((uint64_t{1} << bit_width) - 1u);
  return (rhs & mask) != 0u;
}

/// Returns true iff signed division/remainder `lhs / rhs` at `bit_width` (1..64) is defined
/// (`rhs != 0` and not `INT_MIN / -1`).
inline constexpr bool is_sdiv_defined(uint64_t lhs, uint64_t rhs, unsigned bit_width = 64u) {
  if (bit_width == 0u || bit_width > 64u) return false;
  const uint64_t mask = (bit_width == 64u) ? ~uint64_t{0} : ((uint64_t{1} << bit_width) - 1u);
  const uint64_t lhs_m = lhs & mask;
  const uint64_t rhs_m = rhs & mask;
  if (rhs_m == 0u) return false;
  const uint64_t int_min = uint64_t{1} << (bit_width - 1u);
  return !(lhs_m == int_min && rhs_m == mask);
}

/// Returns true iff unsigned division/remainder by `rhs` is defined (`rhs != 0`).
inline bool is_udiv_defined(const llvm::APInt& rhs) {
  return !rhs.isZero();
}

/// Returns true iff signed division/remainder `lhs / rhs` is defined (`rhs != 0 && !(lhs == INT_MIN && rhs == -1)`).
inline bool is_sdiv_defined(const llvm::APInt& lhs, const llvm::APInt& rhs) {
  return !rhs.isZero() && !(lhs.isMinSignedValue() && rhs.isAllOnes());
}

/// Emits an `i1` LLVM predicate checking `rhs != 0`.
llvm::Value* emit_udiv_defined(llvm::IRBuilder<>& builder, llvm::Value* rhs);

/// Emits an `i1` LLVM predicate checking `rhs != 0 && !(lhs == INT_MIN && rhs == -1)`.
llvm::Value* emit_sdiv_defined(llvm::IRBuilder<>& builder, llvm::Value* lhs, llvm::Value* rhs);

/// Computes the byte storage width for a value of `bits` bits, rounding up for non-byte-multiple widths.
inline constexpr unsigned bit_width_to_byte_size(unsigned bits) {
  return (bits + 7u) / 8u;
}

/// Concrete architectural status-flag assignment implied by a taken/untaken conditional instruction.
struct X86ImpliedFlag {
  const char* name = nullptr;
  uint8_t value = 0;
};

/// Returns true iff `mnemonic` is an x86 / x86-64 `SETcc` conditional byte-set mnemonic
/// (excluding non-conditional `set*` instructions such as CET `setssbsy`).
bool is_x86_setcc_mnemonic(std::string_view mnemonic);

/// Returns the concrete EFLAGS/RFLAGS assignments implied when `SETcc` `mnemonic`
/// evaluates to `taken` (`true` -> byte 1, `false` -> byte 0).
std::span<const X86ImpliedFlag> x86_setcc_implied_flags(std::string_view mnemonic, bool taken);

}  // namespace karyo
