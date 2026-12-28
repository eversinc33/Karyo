#pragma once

#include <karyo/types.hpp>

#include <llvm/IR/CallingConv.h>
#include <llvm/IR/IRBuilder.h>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace llvm {
class CallInst;
class Function;
class FunctionType;
class LLVMContext;
class Type;
class Value;
}  // namespace llvm

namespace karyo {

inline constexpr size_t kMaxAbiParams = 34;

struct AbiParamSlot {
  uint32_t param_index = 0;
  AbiValKind kind = AbiValKind::Gpr;
  bool in_reg = false;
  std::string reg_name;       // "RCX", "XMM0", "ECX", etc. when `in_reg == true`
  bool llvm_inreg = false;    // true for x86 FastCall/VectorCall ECX/EDX register params
  uint32_t byte_size = 0;     // 4, 8, or 16
  uint64_t stack_offset = 0;  // relative to RSP/ESP at entry or call site (includes return-addr slot)
};

struct AbiRetSlot {
  AbiValKind kind = AbiValKind::Gpr;
  std::string reg_lo;      // "RAX", "EAX", "XMM0", or "" (Void)
  std::string reg_hi;      // "EDX" for x86 Gpr64, else ""
  uint32_t byte_size = 0;  // 0 (Void), 4, 8, or 16
};

struct ResolvedAbiLayout {
  Arch arch = Arch::X86_64;
  CallingConv calling_conv = CallingConv::Auto;
  llvm::CallingConv::ID llvm_cc = llvm::CallingConv::C;
  std::vector<AbiParamSlot> params;
  AbiRetSlot ret;
  uint32_t stack_arg_bytes = 0;  // total stack bytes for stack-passed params (callee pop for x86 callee-cleanup)
};

/// Validates `(arch, cc, params, ret, is_variadic)` against the LLVM 19 Windows MSVC ABI rules.
/// Throws `std::invalid_argument` on any unsupported or illegal combination.
void validate_abi_signature(Arch arch, CallingConv cc, std::span<const AbiValKind> params, AbiValKind ret,
                            bool is_variadic = false, bool strict_x64_cc = true);

/// Resolves exact register/stack slot assignments, `inreg` flags, and x86 callee-cleanup bytes
/// matching LLVM 19's `x86_64-pc-windows-msvc` and `i386-pc-windows-msvc` backends.
ResolvedAbiLayout resolve_abi_layout(Arch arch, CallingConv cc, std::span<const AbiValKind> params, AbiValKind ret,
                                     bool is_variadic = false, bool strict_x64_cc = true);

/// Returns the canonical LLVM IR type for `kind` on `arch`.
llvm::Type* abi_val_kind_to_llvm_type(Arch arch, AbiValKind kind, llvm::LLVMContext& ctx);

/// Returns the bit width of `kind` on `arch` (`0` for `Void`, `32`, `64`, or `128`).
uint32_t abi_val_kind_bits(Arch arch, AbiValKind kind);

/// Returns the byte width of `kind` on `arch` (`0` for `Void`, `4`, `8`, or `16`).
uint32_t abi_val_kind_bytes(Arch arch, AbiValKind kind);

/// Returns true iff `kind` is passed/returned in an XMM register (`F32`, `F64`, `Vec128`).
inline bool is_xmm_abi_kind(AbiValKind kind) {
  return kind == AbiValKind::F32 || kind == AbiValKind::F64 || kind == AbiValKind::Vec128;
}

/// Builds the LLVM `FunctionType` for `layout` (or variadic `ret(...)` when `is_variadic`).
llvm::FunctionType* build_abi_function_type(const ResolvedAbiLayout& layout, llvm::LLVMContext& ctx,
                                            bool is_variadic = false);

/// Coerces an integer `Value` (`iN`) to the canonical LLVM type for `kind` (`bitcast` for FP/vec,
/// `ZExtOrTrunc` for integer kinds).
llvm::Value* bitcast_int_to_abi_val(llvm::IRBuilder<>& ir, llvm::Value* int_val, Arch arch, AbiValKind kind);

/// Coerces a canonical LLVM ABI `Value` (`iN`/`float`/`double`/`<2 x i64>`) to its raw integer
/// bit representation (`i32`/`i64`/`i128`).
llvm::Value* bitcast_abi_val_to_int(llvm::IRBuilder<>& ir, llvm::Value* abi_val, Arch arch, AbiValKind kind);

/// Applies `layout.llvm_cc` and per-parameter `Attribute::InReg` attributes to `fn`.
void apply_abi_attrs_to_function(llvm::Function& fn, const ResolvedAbiLayout& layout);

/// Applies `layout.llvm_cc` and per-parameter `Attribute::InReg` attributes to `ci`.
void apply_abi_attrs_to_call(llvm::CallInst& ci, const ResolvedAbiLayout& layout);

}  // namespace karyo
