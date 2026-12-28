#pragma once

#include <llvm/ADT/ArrayRef.h>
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
  FastFail,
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
  LinkRuntimeStub,
};

/// Handling policy for an intrinsic during SMT translation.
enum class SmtPolicy {
  None,
  IndirectJump,
  PureEntryUF,
  FreshPerInvocation,
  InvalidateMemory,
  UnsoundSideEffect,
};

inline constexpr llvm::StringLiteral kUnexplored("karyo.intrinsic.unexplored");
inline constexpr llvm::StringLiteral kEntryReg("karyo.intrinsic.entry_reg");
inline constexpr llvm::StringLiteral kClobberRegPrefix("karyo.intrinsic.clobber_reg");
inline constexpr llvm::StringLiteral kClobberRange("karyo.intrinsic.clobber_range");
inline constexpr llvm::StringLiteral kFastFail("karyo.intrinsic.fastfail");

inline constexpr llvm::StringLiteral kJumpIndirect("karyo.jump_indirect");
inline constexpr llvm::StringLiteral kCallIndirect("karyo.call_indirect");

inline constexpr llvm::StringLiteral kX86Cpuid("karyo.x86.cpuid");
inline constexpr llvm::StringLiteral kX86Rdtsc("karyo.x86.rdtsc");
inline constexpr llvm::StringLiteral kX86Rdtscp("karyo.x86.rdtscp");
inline constexpr llvm::StringLiteral kX86SysInsn("karyo.x86.sys_insn");
inline constexpr llvm::StringLiteral kX86UseropPrefix("karyo.x86.userop.");

inline constexpr llvm::StringLiteral kKaryoPrefix("karyo.");
inline constexpr llvm::StringLiteral kIntrinsicPrefix("karyo.intrinsic.");
inline constexpr llvm::StringLiteral kX86Prefix("karyo.x86.");

inline constexpr llvm::StringLiteral kSymVaPrefix("__karyo_va_");
inline constexpr llvm::StringLiteral kSymIatPrefix("__karyo_iat_");
inline constexpr llvm::StringLiteral kSymKeepArena("__karyo_keep_arena");
inline constexpr llvm::StringLiteral kSymKeepCloneArena("__karyo_keep_clone_arena");
inline constexpr llvm::StringLiteral kSymOpenSitePrefix("__karyo_open_site_");
inline constexpr llvm::StringLiteral kSymUnexploredPrefix("__karyo_unexplored_");
inline constexpr llvm::StringLiteral kStackAllocaPrefix("karyo_stack");

inline constexpr llvm::StringLiteral kBundleSiteRet("karyo.ret");
inline constexpr llvm::StringLiteral kBundleSiteRsp("karyo.rsp");
inline constexpr llvm::StringLiteral kBundleSiteRegs("karyo.regs");
inline constexpr llvm::StringLiteral kBundleSiteMem("karyo.mem");

inline constexpr llvm::StringLiteral kMdLocalFrame("karyo.local_frame");
inline constexpr llvm::StringLiteral kMdImageBounds("karyo.image_bounds");
inline constexpr llvm::StringLiteral kMdRelocVas("karyo.reloc_vas");
inline constexpr llvm::StringLiteral kMdExternSyms("karyo.extern_syms");
inline constexpr llvm::StringLiteral kMdSite("karyo.site");
inline constexpr llvm::StringLiteral kMdPreviewStubbed("karyo.preview_stubbed");
inline constexpr llvm::StringLiteral kMdTraceSlice("karyo.trace_slice");
inline constexpr llvm::StringLiteral kMdCustomAbiCall("karyo.custom_abi_call");
inline constexpr llvm::StringLiteral kMdCallSp("karyo.call_sp");
inline constexpr llvm::StringLiteral kMdVa("karyo.va");
inline constexpr llvm::StringLiteral kAttrRawStateAbi("karyo.raw_state_abi");
inline constexpr llvm::StringLiteral kAttrEntryFunc("karyo.entry_func");
inline constexpr llvm::StringLiteral kAttrPreservesConstOverlay("karyo.preserves_const_overlay");

/// Classifies an LLVM function or symbol name into its Karyo intrinsic `Kind`.
Kind classify(llvm::StringRef name);

/// Returns the COFF codegen policy for `k`.
CoffPolicy coff_policy(Kind k);

/// Returns the SMT symbolic modeling policy for `k`.
SmtPolicy smt_policy(Kind k);

/// Returns true iff live calls to `name` must be rejected before COFF codegen.
bool is_forbidden_in_coff(llvm::StringRef name);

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

/// Gets or inserts `@karyo.x86.cpuid` with `(i32, i32) -> { i32, i32, i32, i32 }`.
llvm::FunctionCallee get_or_insert_x86_cpuid(llvm::Module& mod);

/// Gets or inserts `@karyo.x86.rdtsc` with `() -> i64`.
llvm::FunctionCallee get_or_insert_x86_rdtsc(llvm::Module& mod);

/// Gets or inserts `@karyo.x86.rdtscp` with `() -> { i32, i32, i32 }`.
llvm::FunctionCallee get_or_insert_x86_rdtscp(llvm::Module& mod);

/// Gets or inserts `@karyo.x86.sys_insn` with `(i<ptr_bits>) -> i<ptr_bits>`.
llvm::FunctionCallee get_or_insert_x86_sys_insn(llvm::Module& mod, unsigned ptr_bits);

/// Gets or inserts `@karyo.x86.userop.<userop_name>` (disambiguated by signature if needed).
llvm::FunctionCallee get_or_insert_x86_userop(llvm::Module& mod, llvm::StringRef userop_name, llvm::Type* ret_ty,
                                              llvm::ArrayRef<llvm::Type*> arg_tys);

}  // namespace karyo::intrinsics
