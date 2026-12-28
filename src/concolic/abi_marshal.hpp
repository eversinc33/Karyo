#pragma once

#include <karyo/abi_spec.hpp>
#include <karyo/concolic_explorer.hpp>

#include <llvm/IR/IRBuilder.h>

#include <string>

namespace llvm {
class Argument;
class CallInst;
class Function;
class Module;
class Value;
}  // namespace llvm

namespace karyo::concolic {

struct WalkCall;

/// Computes the canonical entry-function ABI layout for concolic exploration:
/// - When `opts.abi.is_custom()` is true, validates & resolves `opts.abi` (requiring `opts.fresh_stack`
///   whenever stack-passed parameters are present).
/// - Otherwise derives the default Win64 / Win32 layout, mapping Win64 `symbolic_regs` `XMM0..3` slots
///   (when the paired GPR is absent) to `AbiValKind::F64` so the lifted LLVM signature matches the register.
ResolvedAbiLayout compute_entry_abi_layout(Arch arch, const ConcolicOptions& opts);

/// Creates the entry `llvm::Function` with its resolved parameter/return types, calling convention,
/// per-parameter `InReg` attributes, `karyo.entry_func`, and canonical parameter names.
llvm::Function* create_entry_function(llvm::Module& mod, const std::string& func_name, const ResolvedAbiLayout& layout);

/// Converts an entry `llvm::Argument` of `kind` (`iN`/`float`/`double`/`<2 x i64>`) into an
/// `i<target_bits>` integer value suitable for P-Code SSA lowering.
llvm::Value* emit_entry_arg_as_int(llvm::IRBuilder<>& ir, llvm::Argument* arg, Arch arch, AbiValKind kind,
                                   unsigned target_bits);

/// Coerces an integer SSA value to `ret_kind`'s canonical LLVM type (or `nullptr` for `Void`).
llvm::Value* coerce_int_for_abi_ret(llvm::IRBuilder<>& ir, llvm::Value* raw_int, Arch arch, AbiValKind ret_kind);

/// Emits `ret void` or coerces `raw_int` to `ret_kind` and emits `ret <val>`.
void emit_abi_return(llvm::IRBuilder<>& ir, llvm::Value* raw_int, Arch arch, AbiValKind ret_kind);

/// Resolves the `ResolvedAbiLayout` for a recorded `WalkCall`.
ResolvedAbiLayout resolve_walk_call_layout(Arch arch, const WalkCall& wc);

/// Copies calling convention and per-parameter `Attribute::InReg` from an existing declaration onto `ci`.
void apply_existing_decl_attrs(llvm::CallInst& ci, const llvm::Function& fdecl);

/// Returns true iff `cc` on `arch` is a valid calling convention for `CallEffect::calling_conv` -> `llvm::CallingConv`.
CallingConv llvm_cc_to_calling_conv(llvm::CallingConv::ID cc);

}  // namespace karyo::concolic
