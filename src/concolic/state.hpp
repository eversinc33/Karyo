#pragma once

#include <karyo/concolic_explorer.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/pcode_lowering.hpp>

#include <llvm/IR/CallingConv.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace llvm {
class LLVMContext;
class Type;
}  // namespace llvm

namespace karyo::concolic {

inline constexpr uint64_t kFnv1aOffset = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

inline constexpr int kMaxCallArity = 32;
inline constexpr uint32_t kMaxStdcallPopBytes = static_cast<uint32_t>(kMaxCallArity) * 4u;

std::string to_upper_ascii(std::string s);
std::string sanitize_ident(const std::string& s);
bool in_va_ranges(VA va, const std::vector<std::pair<VA, VA>>& ranges);

struct CompactReg {
  std::string name;
  uint64_t sleigh_off = 0;
  uint32_t size = 0;
  uint32_t compact_off = 0;
};

struct CallFrame {
  VA ret_va = 0;
  VA sp_at_push = 0;
  bool operator==(const CallFrame&) const = default;
};

struct CachedInsn {
  InstructionInfo dis;
  SpecialInsnKind special = SpecialInsnKind::None;
  bool is_setcc = false;
  PCodeInsn pcode;
  LockedAtomicPlan atomic_plan;
};

struct CachedBlock {
  VA start_va = 0;
  std::vector<CachedInsn> insns;
  bool valid = false;
  bool has_indirect_transfer = false;
};

/// Returns the LLVM return type for a call boundary (`i64` for 64-bit returns on x86).
llvm::Type* resolve_call_ret_ty(Arch arch, uint32_t ret_bits, llvm::LLVMContext& ctx, llvm::Type* iptr_ty);

/// Returns the number of register arguments (`ECX`/`EDX`) for an x86 LLVM calling convention.
using ir::x86_cc_reg_arg_count;

/// Returns true iff `cc` is an x86-32 callee-cleanup calling convention (`stdcall`/`thiscall`/`fastcall`).
bool is_x86_callee_cleanup_cc(llvm::CallingConv::ID cc);

/// Maps an `X86CallingConv` hint to its initial LLVM calling convention and register-arg count.
void map_x86_calling_conv(X86CallingConv eff_cc, llvm::CallingConv::ID auto_fallback_cc, uint32_t& io_stdcall_pop,
                          llvm::CallingConv::ID& out_cc, int& out_reg_arg_count);

/// Reconciles an x86-32 `i32` argument count `io_arity` against known `stdcall_pop` cleanup bytes
/// (or a callee-cleanup convention with `stdcall_pop == 0` when `io_arity < 0`). Returns true iff
/// `io_arity` was determined from `stdcall_pop` / callee-cleanup rules.
bool reconcile_x86_stack_pop_arity(llvm::CallingConv::ID llvm_cc, uint32_t stdcall_pop, int x86_reg_arg_count,
                                   int& io_arity);

/// Finalizes x86 `stdcall` stack cleanup bytes or `Auto` -> `X86_StdCall` promotion for a known `arity`.
void finalize_x86_calling_conv(X86CallingConv eff_cc, int arity, bool allow_synth_pop, uint32_t& io_stdcall_pop,
                               llvm::CallingConv::ID& io_cc, int x86_reg_arg_count);

/// Fills unspecified `win32_abi_db` / COFF `@N` ABI defaults (`arity`, `calling_conv`, `stdcall_pop_bytes`,
/// `is_variadic`, and `is_noreturn` when `arity < 0`) on an explicit `CallEffect` after stripping any
/// `__karyo_iat_` prefix, without overwriting caller-specified `arity`, `calling_conv`, or `stdcall_pop_bytes`.
void apply_default_win32_abi_to_explicit_effect(Arch arch, CallEffect& eff);

}  // namespace karyo::concolic
