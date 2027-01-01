#pragma once

#include <karyo/disasm.hpp>
#include <karyo/pcode_normalize.hpp>
#include <karyo/sleigh_engine.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Value.h>

#include <cstdint>
#include <optional>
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
  Mfence = 8,
  Lfence = 9,
  Sfence = 10,
};

/// Classify special x86 instructions handled at instruction granularity rather than generic P-Code.
SpecialInsnKind classify_special_insn(const InstructionInfo& di);

bool is_benign_pcode_userop(llvm::StringRef userop_name);
bool try_lower_pcode_fence_userop(llvm::IRBuilder<>& builder, llvm::StringRef userop_name);
bool is_fastfail_pcode_userop(llvm::StringRef userop_name, const PCodeOp& op);
/// Returns true iff `userop_name` is a recognized pure value-producing `CPUI_CALLOTHER`
/// (e.g. `swap_bytes`/`bswap` or packed integer SSE2/SSSE3/SSE4/AVX/AVX2 SIMD userops).
bool is_pure_pcode_userop(llvm::StringRef userop_name);
/// Returns expected operand count (1..3) for recognized pure `CPUI_CALLOTHER` userops, or 0.
unsigned pure_pcode_userop_arity(llvm::StringRef userop_name);
/// Returns true iff `userop_name` is a recognized pure `CPUI_CALLOTHER` userop that supports
/// lowering and concrete evaluation for the given operand byte widths (`arg_bytes`) and output width (`out_bytes`).
bool pure_pcode_userop_supports_widths(llvm::StringRef userop_name, llvm::ArrayRef<uint32_t> arg_bytes,
                                       uint32_t out_bytes);
/// Lowers pure value-producing x86 SLEIGH `CPUI_CALLOTHER` userops into scalar integer LLVM IR.
/// Returns `nullptr` if `userop_name` or the operand/result widths are not recognized.
llvm::Value* try_lower_pure_pcode_userop(llvm::IRBuilder<>& builder, llvm::StringRef userop_name,
                                         llvm::ArrayRef<llvm::Value*> args, uint32_t out_bytes);
/// Single-owner concrete evaluator for recognized pure `CPUI_CALLOTHER` userops on little-endian
/// byte buffers (1..64 bytes). Returns true iff `userop_name` and operand/output widths are supported.
bool eval_pure_pcode_userop(llvm::StringRef userop_name, const uint8_t* in0, uint8_t in0_sz, const uint8_t* in1,
                            uint8_t in1_sz, uint8_t* out, uint8_t out_sz, const uint8_t* in2 = nullptr,
                            uint8_t in2_sz = 0);

/// Single-owner concrete evaluator for IEEE-754 32-bit, 64-bit, and 80-bit x87 `CPUI_FLOAT_*`
/// opcodes on little-endian byte buffers. Matches `lower_pure_pcode_op` semantics.
bool eval_pure_pcode_float_op(uint32_t opcode, const uint8_t* in0, uint8_t in0_sz, const uint8_t* in1, uint8_t in1_sz,
                              uint8_t* out, uint8_t out_sz);

/// Returns true iff `opcode` is a SLEIGH P-Code opcode whose semantic output is always boolean `{0, 1}`.
bool is_boolean_pcode_op(uint32_t opcode);

/// Returns true iff `opcode` is a pure, total, non-trapping integer/boolean/bit P-Code opcode
/// lowered into pure bitvector LLVM IR by `lower_pure_pcode_op` (excludes divisions and floats).
bool is_pure_int_pcode_op(uint32_t opcode);

/// Returns true iff `lower_pure_pcode_op` lowers `opcode` into pure, non-trapping, non-CFG-splitting,
/// non-inline-asm LLVM IR that is safe to hoist to the nearest common dominator of its operands.
/// Fail-closed allowlist kept in lockstep with `lower_pure_pcode_op`.
bool is_speculatable_pure_pcode_op(uint32_t opcode);

/// Single-owner concrete evaluator for pure P-Code integer/boolean/bit opcodes on <=64-bit inputs.
/// Matches `lower_pure_pcode_op` on constant inputs, returning `std::nullopt` on faulting divisions
/// (`b == 0` or signed `INT_MIN / -1`), floats (`CPUI_FLOAT_*`), invalid widths (`0` or `> 64`),
/// or non-pure opcodes.
std::optional<uint64_t> eval_pure_pcode_op(uint32_t opcode, uint64_t a, unsigned a_bits, uint64_t b, unsigned b_bits,
                                           unsigned out_bits, uint64_t aux_bytes = 0);

/// Arbitrary-width (1..512-bit) single-owner concrete evaluator for pure P-Code integer/boolean/bit opcodes.
/// Matches `lower_pure_pcode_op` on constant inputs, returning `std::nullopt` on faulting divisions
/// (`b == 0` or signed `INT_MIN / -1`), floats (`CPUI_FLOAT_*`), invalid widths, or non-pure opcodes.
std::optional<llvm::APInt> eval_pure_pcode_op_apint(uint32_t opcode, const llvm::APInt& a,
                                                    const std::optional<llvm::APInt>& b, unsigned out_bits,
                                                    uint64_t aux_bytes = 0);

llvm::Value* emit_x86_cpuid_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, llvm::Value* eax_in,
                                      llvm::Value* ecx_in);
llvm::Value* emit_x86_rdtsc_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod);
llvm::Value* emit_x86_rdtscp_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod);
llvm::Value* emit_x86_sys_insn_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch, VA insn_va);
void emit_fastfail_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch, llvm::Value* code_val);
void emit_trap_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod);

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

enum class LockedAtomicKind : uint8_t {
  None = 0,
  Rmw = 1,
  CmpXchg = 2,
};

struct LockedAtomicPlan {
  LockedAtomicKind kind = LockedAtomicKind::None;
  llvm::AtomicRMWInst::BinOp rmw_op = llvm::AtomicRMWInst::Xchg;
  uint32_t width_bytes = 0;
  size_t first_load_idx = 0;
  size_t store_idx = 0;
  llvm::SmallVector<size_t, 4> pre_store_loads;
  llvm::SmallVector<size_t, 4> post_store_loads;
  PCodeVarnode rmw_rhs{};
  PCodeVarnode cmp_expected{};
  PCodeVarnode cmp_desired{};

  bool has_pre_store_load(size_t idx) const {
    return std::find(pre_store_loads.begin(), pre_store_loads.end(), idx) != pre_store_loads.end();
  }
  bool has_post_store_load(size_t idx) const {
    return std::find(post_store_loads.begin(), post_store_loads.end(), idx) != post_store_loads.end();
  }
};

/// Recognizes SLEIGH `LOCK ... UNLOCK` atomic RMW (`add`/`sub`/`and`/`or`/`xor`/`xadd`/`xchg`)
/// and `cmpxchg` sequences within a single P-Code instruction.
LockedAtomicPlan analyze_locked_atomic(const PCodeInsn& pinsn, const SleighEngine& sleigh);

/// Computes the new memory value produced by an atomic RMW operation (`old_val op rhs_val`).
llvm::Value* compute_atomic_rmw_new_val(llvm::IRBuilder<>& builder, llvm::AtomicRMWInst::BinOp op, llvm::Value* old_val,
                                        llvm::Value* rhs_val);

}  // namespace karyo
