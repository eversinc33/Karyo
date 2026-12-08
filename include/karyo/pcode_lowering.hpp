#pragma once

#include <karyo/disasm.hpp>
#include <karyo/sleigh_engine.hpp>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Value.h>

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace karyo {

enum class SpecialInsnKind : uint8_t {
  None = 0,
  Cpuid = 1,
  Rdtsc = 2,
  Rdtscp = 3,
  Trap = 4,
  SysInsn = 5,
  FastFail = 6,
  ShadowStackNoop = 7,
};

/// Classify special x86 instructions handled at instruction granularity rather than generic P-Code.
SpecialInsnKind classify_special_insn(const InstructionInfo& di);

bool is_benign_pcode_userop(llvm::StringRef userop_name);
bool is_fastfail_pcode_userop(llvm::StringRef userop_name, const PCodeOp& op);

llvm::Value* emit_x86_cpuid_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, llvm::Value* eax_in,
                                      llvm::Value* ecx_in);
llvm::Value* emit_x86_rdtsc_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod);
llvm::Value* emit_x86_rdtscp_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod);
llvm::Value* emit_x86_sys_insn_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch, VA insn_va);
void emit_fastfail_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch, llvm::Value* code_val);

/// Computes an `addrspace(0)` pointer to a caller stack slot at byte offset `rel_from_entry_sp`
/// above `@llvm.addressofreturnaddress()`.
llvm::Value* emit_caller_stack_slot_ptr(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch,
                                        uint64_t rel_from_entry_sp, llvm::Value* cached_aora_base = nullptr);

/// Contiguous byte-interval slot merged from potentially overlapping `(offset, size)` varnode accesses.
struct VarnodeByteSlot {
  uint64_t offset = 0;
  uint32_t size = 0;
  std::string hint;
};

/// Merges overlapping `[offset, offset + size)` varnode intervals into sorted disjoint slots.
std::vector<VarnodeByteSlot> merge_varnode_byte_intervals(std::vector<VarnodeByteSlot> raw);

/// Sign-extend a `VarnodeSpace::Const` relative P-Code branch offset (which SLEIGH may encode as
/// 4 bytes on x86/x86-64) to a signed 64-bit P-Code op index delta.
int64_t sext_pcode_rel(const PCodeVarnode& vn);

/// Coerce an integer LLVM value to `target_bits` via ZExt or Trunc (no-op if already matching).
llvm::Value* coerce_pcode_int(llvm::IRBuilder<>& builder, llvm::Value* val, unsigned target_bits);

/// Eliminates dead flag-register writes and dead instruction-local `Unique` temporaries across a
/// sequence of P-Code instructions in a basic block, remapping any relative intra-instruction
/// `Const` branch offsets.
///
/// Keeps `CPUI_LOAD`, `CPUI_STORE`, control-flow ops, and all ops within instructions containing
/// intra-instruction control flow (e.g. `SHL r, cl`, `CMOVcc`, `REP*`). Conservatively marks all
/// `flag_offsets` live across `CPUI_CALL`, `CPUI_CALLIND`, and `CPUI_CALLOTHER`.
void eliminate_dead_pcode_ops(std::vector<PCodeInsn*>& insns, const std::unordered_set<uint64_t>& flag_offsets,
                              bool flags_live_at_exit);

/// Convenience overload eliminating dead flag writes and `Unique` temporaries in a `PCodeBlock`.
void eliminate_dead_pcode_ops(PCodeBlock& block, const std::unordered_set<uint64_t>& flag_offsets,
                              bool flags_live_at_exit);

/// Lower a pure (non-memory, non-CFG) SLEIGH P-Code opcode to LLVM IR.
/// Handles `CPUI_INT_*`, `CPUI_BOOL_*`, `CPUI_POPCOUNT`, `CPUI_LZCOUNT`, `CPUI_SUBPIECE`,
/// `CPUI_PIECE`, and IEEE-754 32/64-bit `CPUI_FLOAT_*` operations.
///
/// For `CPUI_SUBPIECE`, pass `inputs = {in0}` and `aux_bytes = low_byte_offset`.
/// For `CPUI_PIECE`, pass `inputs = {hi, lo}` and `aux_bytes = lo_size_bytes`.
///
/// For division/remainder with a symbolic or faulting divisor, inserts explicit `@llvm.trap()`
/// control-flow blocks into the enclosing function and advances `builder` to the live continuation
/// block; any newly created `BasicBlock`s are appended to `created_bbs` when provided.
///
/// Returns `nullptr` if the opcode or operand width is not handled as a pure op (e.g., 80-bit
/// x87 float fallback or memory/control-flow ops).
llvm::Value* lower_pure_pcode_op(llvm::IRBuilder<>& builder, llvm::Module& mod, uint32_t opcode,
                                 llvm::ArrayRef<llvm::Value*> inputs, uint32_t out_bytes, uint64_t aux_bytes = 0,
                                 llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs = nullptr);

}  // namespace karyo
