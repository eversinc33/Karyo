#pragma once

#include <llvm/ADT/StringRef.h>
#include <llvm/IR/DerivedTypes.h>

namespace llvm {
class Module;
class Type;
}  // namespace llvm

namespace karyo::intrinsics {

/// Classification of Karyo IR intrinsics and x86 instruction placeholders.
enum class Kind {
  None,
  Unexplored,
  EntryReg,
  ClobberReg,
  ClobberRange,
  DivFault,
  FastFail,
  Swi,
  JumpIndirect,
  CallIndirect,
  X86Cpuid,
  X86Rdtsc,
  X86Rdtscp,
  X86SysInsn,
  X86Userop,
};

/// Handling policy for an intrinsic when emitting native COFF objects.
enum class CoffPolicy {
  None,
  Reject,
  StripAtCodegen,
  LowerToInlineAsm,
  LowerToTrap,
  LinkRuntimeStub,
};

/// Handling policy for an intrinsic during Z3 translation.
enum class Z3Policy {
  None,
  IndirectJump,
  PureEntryUF,
  FreshPerInvocation,
  InvalidateMemory,
  PureIntrinsic,
  UnsoundSideEffect,
};

/// Faulting division/remainder operation represented by a `DivFault` intrinsic.
enum class DivFaultOp {
  UDiv,
  URem,
  SDiv,
  SRem,
};

inline constexpr llvm::StringLiteral kUnexplored("karyo.intrinsic.unexplored");
inline constexpr llvm::StringLiteral kEntryReg("karyo.intrinsic.entry_reg");
inline constexpr llvm::StringLiteral kClobberRegPrefix("karyo.intrinsic.clobber_reg");
inline constexpr llvm::StringLiteral kClobberRange("karyo.intrinsic.clobber_range");
inline constexpr llvm::StringLiteral kDivFaultPrefix("karyo.intrinsic.div_fault");
inline constexpr llvm::StringLiteral kFastFail("karyo.intrinsic.fastfail");
inline constexpr llvm::StringLiteral kSwi("karyo.intrinsic.swi");

inline constexpr llvm::StringLiteral kJumpIndirect("karyo.jump_indirect");
inline constexpr llvm::StringLiteral kCallIndirect("karyo.call_indirect");

inline constexpr llvm::StringLiteral kX86Cpuid("karyo.x86.cpuid");
inline constexpr llvm::StringLiteral kX86Rdtsc("karyo.x86.rdtsc");
inline constexpr llvm::StringLiteral kX86Rdtscp("karyo.x86.rdtscp");
inline constexpr llvm::StringLiteral kX86SysInsn("karyo.x86.sys_insn");
inline constexpr llvm::StringLiteral kX86UseropPrefix("karyo.x86.userop.");

inline constexpr llvm::StringLiteral kIntrinsicPrefix("karyo.intrinsic.");
inline constexpr llvm::StringLiteral kX86Prefix("karyo.x86.");

inline constexpr llvm::StringLiteral kSymVaPrefix("__karyo_va_");
inline constexpr llvm::StringLiteral kSymIatPrefix("__karyo_iat_");
inline constexpr llvm::StringLiteral kSymExtStackWrite("__karyo_ext_stack_write");
inline constexpr llvm::StringLiteral kSymExtStackRead("__karyo_ext_stack_read");
inline constexpr llvm::StringLiteral kSymKeepSubbuf("__karyo_keep_subbuf");
inline constexpr llvm::StringLiteral kSymKeepCloneArena("__karyo_keep_clone_arena");
inline constexpr llvm::StringLiteral kSymRspProbe("__karyo_rsp_probe");
inline constexpr llvm::StringLiteral kStackAllocaPrefix("karyo_stack");

inline constexpr llvm::StringLiteral kMdLocalFrame("karyo.local_frame");
inline constexpr llvm::StringLiteral kMdImageBounds("karyo.image_bounds");
inline constexpr llvm::StringLiteral kMdExternSyms("karyo.extern_syms");
inline constexpr llvm::StringLiteral kMdSite("karyo.site");
inline constexpr llvm::StringLiteral kMdRspSite("karyo.rsp_site");
inline constexpr llvm::StringLiteral kMdVa("karyo.va");
inline constexpr llvm::StringLiteral kAttrRawStateAbi("karyo.raw_state_abi");

/// Classifies an LLVM function or symbol name into its Karyo intrinsic `Kind`.
Kind classify(llvm::StringRef name);

/// Returns the COFF codegen policy for `k`.
CoffPolicy coff_policy(Kind k);

/// Returns the Z3 symbolic modeling policy for `k`.
Z3Policy z3_policy(Kind k);

/// Returns true iff live calls to `name` must be rejected before COFF codegen.
bool is_forbidden_in_coff(llvm::StringRef name);

/// Gets or inserts `@karyo.intrinsic.div_fault.<op>.i<bits>` with pure, non-throwing attributes.
llvm::FunctionCallee get_or_insert_div_fault(llvm::Module& mod, llvm::Type* out_ty, DivFaultOp op);

/// Gets or inserts `@karyo.intrinsic.clobber_reg.i<bits>` with `(i32, i64) -> i<bits>`.
llvm::FunctionCallee get_or_insert_clobber_reg(llvm::Module& mod, unsigned bits);

/// Gets or inserts `@karyo.intrinsic.clobber_range` with `(ptr, i64) -> void`.
llvm::FunctionCallee get_or_insert_clobber_range(llvm::Module& mod);

/// Gets or inserts `@karyo.intrinsic.entry_reg` with `(i32) -> i<ptr_bits>`.
llvm::FunctionCallee get_or_insert_entry_reg(llvm::Module& mod, unsigned ptr_bits);

/// Gets or inserts `@karyo.intrinsic.unexplored` with `(i<ptr_bits>) -> void` (`noreturn`).
llvm::FunctionCallee get_or_insert_unexplored(llvm::Module& mod, unsigned ptr_bits);

/// Gets or inserts `@karyo.jump_indirect` with `(i<ptr_bits>, i<ptr_bits>, i64) -> void`.
llvm::FunctionCallee get_or_insert_jump_indirect(llvm::Module& mod, unsigned ptr_bits);

/// Gets or inserts `@karyo.call_indirect` with `(i<ptr_bits>, i<ptr_bits>, i<ptr_bits>, i<ptr_bits>, i<ptr_bits>) ->
/// i<ptr_bits>`.
llvm::FunctionCallee get_or_insert_call_indirect(llvm::Module& mod, unsigned ptr_bits);

/// Gets or inserts `@karyo.intrinsic.fastfail` with `(i<ptr_bits>) -> void` (`noreturn`).
llvm::FunctionCallee get_or_insert_fastfail(llvm::Module& mod, unsigned ptr_bits);

/// Gets or inserts `@karyo.intrinsic.swi` with `(i<ptr_bits>) -> void`.
llvm::FunctionCallee get_or_insert_swi(llvm::Module& mod, unsigned ptr_bits);

/// Lowers all `@karyo.intrinsic.div_fault.*` calls in `mod` into conditional or unconditional
/// `@llvm.trap()` blocks and removes dead `div_fault` declarations. Returns true if `mod` changed.
bool lower_div_faults_to_traps(llvm::Module& mod);

}  // namespace karyo::intrinsics
