#include <karyo/intrinsics.hpp>

#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/ModRef.h>

#include <cassert>
#include <string>

namespace karyo::intrinsics {

Kind classify(llvm::StringRef name) {
  if (name == kUnexplored) return Kind::Unexplored;
  if (name.starts_with(kEntryReg)) return Kind::EntryReg;
  if (name.starts_with(kClobberRegPrefix)) return Kind::ClobberReg;
  if (name == kClobberRange) return Kind::ClobberRange;
  if (name == kFastFail) return Kind::FastFail;
  if (name == kJumpIndirect) return Kind::JumpIndirect;
  if (name == kCallIndirect) return Kind::CallIndirect;
  if (name == kX86Cpuid) return Kind::X86Cpuid;
  if (name == kX86Rdtsc) return Kind::X86Rdtsc;
  if (name == kX86Rdtscp) return Kind::X86Rdtscp;
  if (name == kX86SysInsn) return Kind::X86SysInsn;
  if (name.starts_with(kX86UseropPrefix)) return Kind::X86Userop;
  return Kind::None;
}

CoffPolicy coff_policy(Kind k) {
  switch (k) {
    case Kind::None:
      return CoffPolicy::None;
    case Kind::Unexplored:
    case Kind::EntryReg:
    case Kind::ClobberReg:
    case Kind::JumpIndirect:
    case Kind::X86SysInsn:
    case Kind::X86Userop:
      return CoffPolicy::Reject;
    case Kind::ClobberRange:
      return CoffPolicy::StripAtCodegen;
    case Kind::X86Cpuid:
    case Kind::X86Rdtsc:
    case Kind::X86Rdtscp:
      return CoffPolicy::LowerToInlineAsm;
    case Kind::CallIndirect:
    case Kind::FastFail:
      return CoffPolicy::LinkRuntimeStub;
  }
  return CoffPolicy::None;
}

SmtPolicy smt_policy(Kind k) {
  switch (k) {
    case Kind::None:
      return SmtPolicy::None;
    case Kind::JumpIndirect:
      return SmtPolicy::IndirectJump;
    case Kind::EntryReg:
      return SmtPolicy::PureEntryUF;
    case Kind::ClobberReg:
      return SmtPolicy::FreshPerInvocation;
    case Kind::ClobberRange:
      return SmtPolicy::InvalidateMemory;
    case Kind::Unexplored:
    case Kind::FastFail:
    case Kind::X86Cpuid:
    case Kind::X86Rdtsc:
    case Kind::X86Rdtscp:
    case Kind::X86SysInsn:
    case Kind::X86Userop:
    case Kind::CallIndirect:
      return SmtPolicy::UnsoundSideEffect;
  }
  return SmtPolicy::None;
}

bool is_forbidden_in_coff(llvm::StringRef name) {
  const Kind k = classify(name);
  if (coff_policy(k) == CoffPolicy::Reject) return true;
  return k == Kind::None && (name.starts_with(kIntrinsicPrefix) || name.starts_with(kX86Prefix));
}

llvm::FunctionCallee get_or_insert_clobber_reg(llvm::Module& mod, unsigned bits) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* clob_ty = llvm::Type::getIntNTy(ctx, bits);
  auto* fn_ty = llvm::FunctionType::get(clob_ty, {llvm::Type::getInt32Ty(ctx), llvm::Type::getInt64Ty(ctx)}, false);
  std::string fn_name = std::string(kClobberRegPrefix) + ".i" + std::to_string(bits);
  auto fn_cal = mod.getOrInsertFunction(fn_name, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    // Model clobber_reg as reading inaccessible state so DCE can remove unused clobbers
    // while LICM/GVN cannot hoist or CSE live clobbers past calls that may modify state.
    fdecl->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::Ref));
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_clobber_range(llvm::Module& mod) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* ptr0_ty = llvm::PointerType::get(ctx, 0);
  auto* fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {ptr0_ty, llvm::Type::getInt64Ty(ctx)}, false);
  auto fn_cal = mod.getOrInsertFunction(kClobberRange, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setMemoryEffects(llvm::MemoryEffects::argMemOnly(llvm::ModRefInfo::Mod));
    fdecl->addParamAttr(0, llvm::Attribute::WriteOnly);
#if LLVM_VERSION_MAJOR >= 21
    fdecl->addParamAttr(0, llvm::Attribute::getWithCaptureInfo(ctx, llvm::CaptureInfo::none()));
#else
    fdecl->addParamAttr(0, llvm::Attribute::NoCapture);
#endif
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_entry_reg(llvm::Module& mod, unsigned ptr_bits) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* fn_ty = llvm::FunctionType::get(iptr_ty, {llvm::Type::getInt32Ty(ctx)}, false);
  auto fn_cal = mod.getOrInsertFunction(kEntryReg, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setDoesNotAccessMemory();
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_unexplored(llvm::Module& mod, unsigned ptr_bits) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {iptr_ty}, false);
  auto fn_cal = mod.getOrInsertFunction(kUnexplored, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setDoesNotReturn();
    fdecl->setDoesNotThrow();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_jump_indirect(llvm::Module& mod, unsigned ptr_bits) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* fn_ty =
      llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {iptr_ty, iptr_ty, llvm::Type::getInt64Ty(ctx)}, false);
  return mod.getOrInsertFunction(kJumpIndirect, fn_ty);
}

llvm::FunctionCallee get_or_insert_call_indirect(llvm::Module& mod, unsigned ptr_bits) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* fn_ty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty, iptr_ty, iptr_ty, iptr_ty}, false);
  return mod.getOrInsertFunction(kCallIndirect, fn_ty);
}

llvm::FunctionCallee get_or_insert_fastfail(llvm::Module& mod, unsigned ptr_bits) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {iptr_ty}, false);
  auto fn_cal = mod.getOrInsertFunction(kFastFail, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setDoesNotReturn();
    fdecl->setDoesNotThrow();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_x86_cpuid(llvm::Module& mod) {
  llvm::LLVMContext& ctx = mod.getContext();
  llvm::Type* i32_ty = llvm::Type::getInt32Ty(ctx);
  auto* ret_ty = llvm::StructType::get(ctx, {i32_ty, i32_ty, i32_ty, i32_ty});
  auto* fn_ty = llvm::FunctionType::get(ret_ty, {i32_ty, i32_ty}, false);
  auto fn_cal = mod.getOrInsertFunction(kX86Cpuid, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    // Accesses only inaccessible hardware state: never clobbers IR memory (`alloca`/globals/addrspace(1)),
    // while preventing GVN/CSE/LICM/DCE from merging, hoisting, or silently deleting distinct calls.
    fdecl->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef));
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_x86_rdtsc(llvm::Module& mod) {
  auto* fn_ty = llvm::FunctionType::get(llvm::Type::getInt64Ty(mod.getContext()), {}, false);
  auto fn_cal = mod.getOrInsertFunction(kX86Rdtsc, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef));
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_x86_rdtscp(llvm::Module& mod) {
  llvm::LLVMContext& ctx = mod.getContext();
  llvm::Type* i32_ty = llvm::Type::getInt32Ty(ctx);
  auto* ret_ty = llvm::StructType::get(ctx, {i32_ty, i32_ty, i32_ty});
  auto* fn_ty = llvm::FunctionType::get(ret_ty, {}, false);
  auto fn_cal = mod.getOrInsertFunction(kX86Rdtscp, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef));
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_x86_sys_insn(llvm::Module& mod, unsigned ptr_bits) {
  llvm::Type* iptr_ty = llvm::Type::getIntNTy(mod.getContext(), ptr_bits);
  auto* fn_ty = llvm::FunctionType::get(iptr_ty, {iptr_ty}, false);
  return mod.getOrInsertFunction(kX86SysInsn, fn_ty);
}

llvm::FunctionCallee get_or_insert_x86_userop(llvm::Module& mod, llvm::StringRef userop_name, llvm::Type* ret_ty,
                                              llvm::ArrayRef<llvm::Type*> arg_tys) {
  std::string fn_name = kX86UseropPrefix.str() + userop_name.str();
  auto* fn_ty = llvm::FunctionType::get(ret_ty, arg_tys, false);
  if (auto* existing = mod.getFunction(fn_name); existing && existing->getFunctionType() != fn_ty) {
    fn_name += ".r" + std::to_string(ret_ty->isVoidTy() ? 0u : ret_ty->getIntegerBitWidth());
    for (llvm::Type* at : arg_tys) {
      fn_name += "_a" + std::to_string(at->isIntegerTy() ? at->getIntegerBitWidth() : 0u);
    }
  }
  return mod.getOrInsertFunction(fn_name, fn_ty);
}

}  // namespace karyo::intrinsics
