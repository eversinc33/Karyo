#pragma once

#include <karyo/sleigh_engine.hpp>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Value.h>

#include <cstdint>

namespace karyo {

/// Sign-extend a `VarnodeSpace::Const` relative P-Code branch offset (which SLEIGH may encode as
/// 4 bytes on x86/x86-64) to a signed 64-bit P-Code op index delta.
int64_t sext_pcode_rel(const PCodeVarnode& vn);

/// Coerce an integer LLVM value to `target_bits` via ZExt or Trunc (no-op if already matching).
llvm::Value* coerce_pcode_int(llvm::IRBuilder<>& builder, llvm::Value* val, unsigned target_bits);

/// Lower a pure (non-memory, non-CFG) SLEIGH P-Code opcode to LLVM IR.
/// Handles `CPUI_INT_*`, `CPUI_BOOL_*`, `CPUI_POPCOUNT`, `CPUI_LZCOUNT`, `CPUI_SUBPIECE`,
/// `CPUI_PIECE`, and IEEE-754 32/64-bit `CPUI_FLOAT_*` operations.
///
/// For `CPUI_SUBPIECE`, pass `inputs = {in0}` and `aux_bytes = low_byte_offset`.
/// For `CPUI_PIECE`, pass `inputs = {hi, lo}` and `aux_bytes = lo_size_bytes`.
///
/// Returns `nullptr` if the opcode or operand width is not handled as a pure op (e.g., 80-bit
/// x87 float fallback or memory/control-flow ops).
llvm::Value* lower_pure_pcode_op(llvm::IRBuilder<>& builder, llvm::Module& mod, uint32_t opcode,
                                 llvm::ArrayRef<llvm::Value*> inputs, uint32_t out_bytes, uint64_t aux_bytes = 0);

}  // namespace karyo
