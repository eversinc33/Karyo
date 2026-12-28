#include "abi_marshal.hpp"

#include "eval_walk.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/pcode_lowering.hpp>

#include <llvm/IR/Attributes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace karyo::concolic {

CallingConv llvm_cc_to_calling_conv(llvm::CallingConv::ID cc) {
  switch (cc) {
    case llvm::CallingConv::X86_StdCall:
      return CallingConv::StdCall;
    case llvm::CallingConv::X86_ThisCall:
      return CallingConv::ThisCall;
    case llvm::CallingConv::X86_FastCall:
      return CallingConv::FastCall;
    case llvm::CallingConv::X86_VectorCall:
      return CallingConv::VectorCall;
    case llvm::CallingConv::C:
    default:
      return CallingConv::Cdecl;
  }
}

ResolvedAbiLayout compute_entry_abi_layout(Arch arch, const ConcolicOptions& opts) {
  if (opts.abi.is_custom()) {
    ResolvedAbiLayout layout =
        resolve_abi_layout(arch, opts.abi.calling_conv, opts.abi.params, opts.abi.ret.value_or(AbiValKind::Gpr));
    if (!opts.fresh_stack) {
      for (const AbiParamSlot& p : layout.params) {
        if (!p.in_reg) {
          throw std::invalid_argument(
              "ConcolicOptions: FuncAbiSpec with stack-passed parameters requires fresh_stack=true");
        }
      }
    }
    return layout;
  }

  if (arch == Arch::X86_64) {
    const uint32_t win64_argc = opts.symbolic_regs.empty() ? std::min<uint32_t>(opts.num_args, 4u) : 4u;
    std::vector<AbiValKind> params(win64_argc, AbiValKind::Gpr);
    if (!opts.symbolic_regs.empty()) {
      std::unordered_set<std::string> sym_set;
      for (const std::string& sr : opts.symbolic_regs) {
        sym_set.insert(to_upper_ascii(sr));
      }
      static constexpr std::array<const char*, 4> kGprs = {"RCX", "RDX", "R8", "R9"};
      static constexpr std::array<const char*, 4> kXmms = {"XMM0", "XMM1", "XMM2", "XMM3"};
      for (uint32_t k = 0; k < 4; ++k) {
        if (sym_set.contains(kXmms[k]) && !sym_set.contains(kGprs[k])) {
          params[k] = AbiValKind::F64;
        }
      }
    }
    return resolve_abi_layout(arch, CallingConv::Auto, params, AbiValKind::Gpr);
  }

  if (opts.num_args == 0 && opts.symbolic_regs.empty()) {
    return resolve_abi_layout(arch, CallingConv::Auto, {}, AbiValKind::Gpr);
  }
  std::vector<AbiValKind> params(2, AbiValKind::Gpr);
  return resolve_abi_layout(arch, CallingConv::FastCall, params, AbiValKind::Gpr);
}

llvm::Function* create_entry_function(llvm::Module& mod, const std::string& func_name,
                                      const ResolvedAbiLayout& layout) {
  llvm::LLVMContext& ctx = mod.getContext();
  llvm::FunctionType* fty = build_abi_function_type(layout, ctx);
  llvm::Function* fn = llvm::Function::Create(fty, llvm::Function::ExternalLinkage, func_name, mod);
  fn->addFnAttr(intrinsics::kAttrEntryFunc);
  apply_abi_attrs_to_function(*fn, layout);

  for (const AbiParamSlot& p : layout.params) {
    if (p.param_index >= fn->arg_size()) break;
    if (p.in_reg) {
      std::string nm = p.reg_name;
      for (char& c : nm) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
      }
      fn->getArg(p.param_index)->setName(nm);
    } else {
      fn->getArg(p.param_index)->setName("arg_stk_" + std::to_string(p.param_index));
    }
  }
  return fn;
}

llvm::Value* emit_entry_arg_as_int(llvm::IRBuilder<>& ir, llvm::Argument* arg, Arch arch, AbiValKind kind,
                                   unsigned target_bits) {
  llvm::Value* raw_int = bitcast_abi_val_to_int(ir, arg, arch, kind);
  return coerce_pcode_int(ir, raw_int, target_bits);
}

llvm::Value* coerce_int_for_abi_ret(llvm::IRBuilder<>& ir, llvm::Value* raw_int, Arch arch, AbiValKind ret_kind) {
  if (ret_kind == AbiValKind::Void) return nullptr;
  const uint32_t bits = abi_val_kind_bits(arch, ret_kind);
  llvm::Value* coerced = coerce_pcode_int(ir, raw_int, bits);
  return bitcast_int_to_abi_val(ir, coerced, arch, ret_kind);
}

void emit_abi_return(llvm::IRBuilder<>& ir, llvm::Value* raw_int, Arch arch, AbiValKind ret_kind) {
  if (ret_kind == AbiValKind::Void) {
    ir.CreateRetVoid();
    return;
  }
  ir.CreateRet(coerce_int_for_abi_ret(ir, raw_int, arch, ret_kind));
}

ResolvedAbiLayout resolve_walk_call_layout(Arch arch, const WalkCall& wc) {
  std::vector<AbiValKind> params = wc.param_kinds;
  if (params.size() != wc.arguments.size()) {
    params.assign(wc.arguments.size(), AbiValKind::Gpr);
  }
  const CallingConv cc = llvm_cc_to_calling_conv(wc.llvm_cc);
  return resolve_abi_layout(arch, cc, params, wc.ret_kind, wc.is_variadic, /*strict_x64_cc=*/false);
}

void apply_existing_decl_attrs(llvm::CallInst& ci, const llvm::Function& fdecl) {
  if (fdecl.getCallingConv() != llvm::CallingConv::C) {
    ci.setCallingConv(fdecl.getCallingConv());
  }
  const unsigned n = static_cast<unsigned>(std::min<size_t>(ci.arg_size(), fdecl.arg_size()));
  for (unsigned ai = 0; ai < n; ++ai) {
    if (fdecl.hasParamAttribute(ai, llvm::Attribute::InReg)) {
      ci.addParamAttr(ai, llvm::Attribute::InReg);
    }
  }
}

}  // namespace karyo::concolic
