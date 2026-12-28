#include <karyo/abi_spec.hpp>

#include <llvm/IR/Attributes.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Type.h>

#include <array>
#include <stdexcept>
#include <string>

namespace karyo {

namespace {

constexpr std::array<const char*, 4> kWin64GprRegs = {"RCX", "RDX", "R8", "R9"};
constexpr std::array<const char*, 6> kXmmArgRegs = {"XMM0", "XMM1", "XMM2", "XMM3", "XMM4", "XMM5"};
constexpr std::array<const char*, 2> kX86GprRegs = {"ECX", "EDX"};

llvm::CallingConv::ID to_llvm_cc(Arch arch, CallingConv cc, bool strict_x64_cc) {
  if (arch == Arch::X86_64) {
    switch (cc) {
      case CallingConv::Auto:
      case CallingConv::Cdecl:
        return llvm::CallingConv::C;
      case CallingConv::VectorCall:
        return llvm::CallingConv::X86_VectorCall;
      case CallingConv::StdCall:
      case CallingConv::ThisCall:
      case CallingConv::FastCall:
        if (strict_x64_cc) {
          throw std::invalid_argument("StdCall/ThisCall/FastCall calling conventions are only valid on x86-32");
        }
        return llvm::CallingConv::C;
    }
  }
  switch (cc) {
    case CallingConv::Auto:
    case CallingConv::Cdecl:
      return llvm::CallingConv::C;
    case CallingConv::StdCall:
      return llvm::CallingConv::X86_StdCall;
    case CallingConv::ThisCall:
      return llvm::CallingConv::X86_ThisCall;
    case CallingConv::FastCall:
      return llvm::CallingConv::X86_FastCall;
    case CallingConv::VectorCall:
      return llvm::CallingConv::X86_VectorCall;
  }
  return llvm::CallingConv::C;
}

}  // namespace

uint32_t abi_val_kind_bits(Arch arch, AbiValKind kind) {
  switch (kind) {
    case AbiValKind::Gpr:
      return arch_ptr_size(arch) * 8u;
    case AbiValKind::Gpr64:
      return 64u;
    case AbiValKind::F32:
      return 32u;
    case AbiValKind::F64:
      return 64u;
    case AbiValKind::Vec128:
      return 128u;
    case AbiValKind::Void:
      return 0u;
  }
  return arch_ptr_size(arch) * 8u;
}

uint32_t abi_val_kind_bytes(Arch arch, AbiValKind kind) {
  return abi_val_kind_bits(arch, kind) / 8u;
}

llvm::Type* abi_val_kind_to_llvm_type(Arch arch, AbiValKind kind, llvm::LLVMContext& ctx) {
  switch (kind) {
    case AbiValKind::Gpr:
      return llvm::Type::getIntNTy(ctx, arch_ptr_size(arch) * 8u);
    case AbiValKind::Gpr64:
      return llvm::Type::getInt64Ty(ctx);
    case AbiValKind::F32:
      return llvm::Type::getFloatTy(ctx);
    case AbiValKind::F64:
      return llvm::Type::getDoubleTy(ctx);
    case AbiValKind::Vec128:
      return llvm::FixedVectorType::get(llvm::Type::getInt64Ty(ctx), 2);
    case AbiValKind::Void:
      return llvm::Type::getVoidTy(ctx);
  }
  return llvm::Type::getIntNTy(ctx, arch_ptr_size(arch) * 8u);
}

void validate_abi_signature(Arch arch, CallingConv cc, std::span<const AbiValKind> params, AbiValKind ret,
                            bool is_variadic, bool strict_x64_cc) {
  if (params.size() > kMaxAbiParams) {
    throw std::invalid_argument("ABI parameter count exceeds maximum (" + std::to_string(kMaxAbiParams) + ")");
  }
  (void)to_llvm_cc(arch, cc, strict_x64_cc);

  if (cc == CallingConv::VectorCall && is_variadic) {
    throw std::invalid_argument("CallingConv::VectorCall cannot be variadic");
  }

  if (ret == AbiValKind::Gpr64 && arch != Arch::X86) {
    throw std::invalid_argument("AbiValKind::Gpr64 (EDX:EAX) is only valid on x86-32");
  }
  if (arch == Arch::X86 && cc != CallingConv::VectorCall && (ret == AbiValKind::F32 || ret == AbiValKind::F64)) {
    throw std::invalid_argument(
        "x86-32 F32/F64 return values require CallingConv::VectorCall (x87 ST0 ABI is not supported)");
  }

  uint32_t x86_xmm_count = 0;
  for (size_t i = 0; i < params.size(); ++i) {
    const AbiValKind pk = params[i];
    if (pk == AbiValKind::Void) {
      throw std::invalid_argument("AbiValKind::Void is not valid as a parameter type");
    }
    if (pk == AbiValKind::Gpr64) {
      throw std::invalid_argument("AbiValKind::Gpr64 is only valid as a return type");
    }
    if (arch == Arch::X86_64) {
      if (pk == AbiValKind::Vec128) {
        if (cc != CallingConv::VectorCall) {
          throw std::invalid_argument(
              "On Win64 standard ABI (ccc), __m128 parameters are passed by pointer in GPR (use AbiValKind::Gpr), "
              "or use CallingConv::VectorCall for direct XMM0..XMM5 vector parameters");
        }
        if (i >= 6) {
          throw std::invalid_argument(
              "On Win64 VectorCall, direct Vec128 parameters are only supported in positional slots 0..5 "
              "(slot >= 6 is passed by pointer on the stack; use AbiValKind::Gpr)");
        }
      }
    } else {
      if (cc != CallingConv::VectorCall && (pk == AbiValKind::F32 || pk == AbiValKind::F64)) {
        throw std::invalid_argument(
            "x86-32 F32/F64 parameters require CallingConv::VectorCall (x87 stack/ST0 ABI is not supported)");
      }
      if (cc == CallingConv::VectorCall && is_xmm_abi_kind(pk)) {
        if (pk == AbiValKind::Vec128 && x86_xmm_count >= 6) {
          throw std::invalid_argument(
              "On x86-32 VectorCall, direct Vec128 parameters are only supported in the first 6 XMM slots "
              "(7th+ Vec128 is passed by 4-byte stack pointer; use AbiValKind::Gpr)");
        }
        ++x86_xmm_count;
      }
    }
  }
}

ResolvedAbiLayout resolve_abi_layout(Arch arch, CallingConv cc, std::span<const AbiValKind> params, AbiValKind ret,
                                     bool is_variadic, bool strict_x64_cc) {
  validate_abi_signature(arch, cc, params, ret, is_variadic, strict_x64_cc);

  ResolvedAbiLayout layout;
  layout.arch = arch;
  layout.calling_conv = cc;
  layout.llvm_cc = to_llvm_cc(arch, cc, strict_x64_cc);

  // Return slot
  layout.ret.kind = ret;
  layout.ret.byte_size = abi_val_kind_bytes(arch, ret);
  switch (ret) {
    case AbiValKind::Void:
      break;
    case AbiValKind::Gpr:
      layout.ret.reg_lo = (arch == Arch::X86_64) ? "RAX" : "EAX";
      break;
    case AbiValKind::Gpr64:
      layout.ret.reg_lo = "EAX";
      layout.ret.reg_hi = "EDX";
      break;
    case AbiValKind::F32:
    case AbiValKind::F64:
    case AbiValKind::Vec128:
      layout.ret.reg_lo = "XMM0";
      break;
  }

  layout.params.reserve(params.size());

  if (arch == Arch::X86_64) {
    const bool is_vc = (cc == CallingConv::VectorCall);
    for (size_t i = 0; i < params.size(); ++i) {
      const AbiValKind pk = params[i];
      AbiParamSlot slot;
      slot.param_index = static_cast<uint32_t>(i);
      slot.kind = pk;
      slot.byte_size = abi_val_kind_bytes(arch, pk);

      if (i < 4) {
        slot.in_reg = true;
        slot.reg_name = is_xmm_abi_kind(pk) ? kXmmArgRegs[i] : kWin64GprRegs[i];
      } else if (is_vc && i < 6 && is_xmm_abi_kind(pk)) {
        slot.in_reg = true;
        slot.reg_name = kXmmArgRegs[i];
      } else {
        slot.in_reg = false;
        slot.stack_offset = 0x28ULL + static_cast<uint64_t>(i - 4) * 8ULL;
      }
      layout.params.push_back(std::move(slot));
    }
    if (params.size() > 4) {
      layout.stack_arg_bytes = static_cast<uint32_t>((params.size() - 4) * 8u);
    }
    return layout;
  }

  // x86-32 layout
  const bool is_vc = (cc == CallingConv::VectorCall);
  uint32_t gpr_reg_limit = 0;
  bool gpr_needs_inreg = false;
  if (is_vc || cc == CallingConv::FastCall) {
    gpr_reg_limit = 2;
    gpr_needs_inreg = true;
  } else if (cc == CallingConv::ThisCall) {
    gpr_reg_limit = 1;
    gpr_needs_inreg = false;
  }

  const uint32_t xmm_reg_limit = is_vc ? 6u : 3u;
  uint32_t gpr_used = 0;
  uint32_t xmm_used = 0;
  uint32_t running_stack_bytes = 0;

  for (size_t i = 0; i < params.size(); ++i) {
    const AbiValKind pk = params[i];
    AbiParamSlot slot;
    slot.param_index = static_cast<uint32_t>(i);
    slot.kind = pk;
    slot.byte_size = abi_val_kind_bytes(arch, pk);

    if (pk == AbiValKind::Gpr) {
      if (gpr_used < gpr_reg_limit) {
        slot.in_reg = true;
        slot.reg_name = kX86GprRegs[gpr_used];
        slot.llvm_inreg = gpr_needs_inreg;
        ++gpr_used;
      } else {
        slot.in_reg = false;
        slot.stack_offset = 4ULL + static_cast<uint64_t>(running_stack_bytes);
        running_stack_bytes += 4u;
      }
    } else {
      // F32 / F64 (vectorcall only) or Vec128 (vectorcall 0..5, non-vectorcall 0..2 + 16B-aligned stack)
      if (xmm_used < xmm_reg_limit) {
        slot.in_reg = true;
        slot.reg_name = kXmmArgRegs[xmm_used];
        ++xmm_used;
      } else {
        slot.in_reg = false;
        if (pk == AbiValKind::Vec128) {
          running_stack_bytes = (running_stack_bytes + 15u) & ~15u;
        }
        slot.stack_offset = 4ULL + static_cast<uint64_t>(running_stack_bytes);
        running_stack_bytes += slot.byte_size;
      }
    }
    layout.params.push_back(std::move(slot));
  }

  layout.stack_arg_bytes = running_stack_bytes;
  return layout;
}

llvm::FunctionType* build_abi_function_type(const ResolvedAbiLayout& layout, llvm::LLVMContext& ctx, bool is_variadic) {
  llvm::Type* ret_ty = abi_val_kind_to_llvm_type(layout.arch, layout.ret.kind, ctx);
  if (is_variadic) {
    return llvm::FunctionType::get(ret_ty, /*isVarArg=*/true);
  }
  std::vector<llvm::Type*> param_tys;
  param_tys.reserve(layout.params.size());
  for (const AbiParamSlot& p : layout.params) {
    param_tys.push_back(abi_val_kind_to_llvm_type(layout.arch, p.kind, ctx));
  }
  return llvm::FunctionType::get(ret_ty, param_tys, /*isVarArg=*/false);
}

llvm::Value* bitcast_int_to_abi_val(llvm::IRBuilder<>& ir, llvm::Value* int_val, Arch arch, AbiValKind kind) {
  llvm::LLVMContext& ctx = ir.getContext();
  llvm::Type* dst_ty = abi_val_kind_to_llvm_type(arch, kind, ctx);
  if (kind == AbiValKind::Void) return nullptr;
  const uint32_t bits = abi_val_kind_bits(arch, kind);
  auto* ity = llvm::Type::getIntNTy(ctx, bits);
  llvm::Value* v = int_val;
  if (!v->getType()->isIntegerTy()) {
    const unsigned src_bits = static_cast<unsigned>(v->getType()->getPrimitiveSizeInBits().getFixedValue());
    v = ir.CreateBitCast(v, llvm::Type::getIntNTy(ctx, src_bits));
  }
  if (v->getType()->getIntegerBitWidth() != bits) {
    v = ir.CreateZExtOrTrunc(v, ity);
  }
  if (dst_ty == ity) return v;
  return ir.CreateBitCast(v, dst_ty);
}

llvm::Value* bitcast_abi_val_to_int(llvm::IRBuilder<>& ir, llvm::Value* abi_val, Arch arch, AbiValKind kind) {
  if (kind == AbiValKind::Void) return nullptr;
  llvm::LLVMContext& ctx = ir.getContext();
  const uint32_t bits = abi_val_kind_bits(arch, kind);
  auto* ity = llvm::Type::getIntNTy(ctx, bits);
  if (abi_val->getType() == ity) return abi_val;
  if (abi_val->getType()->isIntegerTy()) {
    return ir.CreateZExtOrTrunc(abi_val, ity);
  }
  return ir.CreateBitCast(abi_val, ity);
}

void apply_abi_attrs_to_function(llvm::Function& fn, const ResolvedAbiLayout& layout) {
  if (layout.llvm_cc != llvm::CallingConv::C) {
    fn.setCallingConv(layout.llvm_cc);
  }
  for (const AbiParamSlot& p : layout.params) {
    if (p.llvm_inreg && p.param_index < fn.arg_size()) {
      fn.addParamAttr(p.param_index, llvm::Attribute::InReg);
    }
  }
}

void apply_abi_attrs_to_call(llvm::CallInst& ci, const ResolvedAbiLayout& layout) {
  if (layout.llvm_cc != llvm::CallingConv::C) {
    ci.setCallingConv(layout.llvm_cc);
  }
  for (const AbiParamSlot& p : layout.params) {
    if (p.llvm_inreg && p.param_index < ci.arg_size()) {
      ci.addParamAttr(p.param_index, llvm::Attribute::InReg);
    }
  }
}

}  // namespace karyo
