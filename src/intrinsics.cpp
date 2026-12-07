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

namespace {

llvm::StringLiteral div_fault_op_name(DivFaultOp op) {
  switch (op) {
    case DivFaultOp::UDiv:
      return "udiv";
    case DivFaultOp::URem:
      return "urem";
    case DivFaultOp::SDiv:
      return "sdiv";
    case DivFaultOp::SRem:
      return "srem";
  }
  return "udiv";
}

llvm::BasicBlock* create_div_trap_block(llvm::Module& mod, llvm::Function* fn, llvm::BasicBlock* insert_before) {
  auto* trap_bb = llvm::BasicBlock::Create(mod.getContext(), "div_trap", fn, insert_before);
  llvm::IRBuilder<> tb(trap_bb);
  llvm::Function* trap_fn = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::trap);
  tb.CreateCall(trap_fn);
  tb.CreateUnreachable();
  return trap_bb;
}

}  // namespace

Kind classify(llvm::StringRef name) {
  if (name == kUnexplored) return Kind::Unexplored;
  if (name.starts_with(kEntryReg)) return Kind::EntryReg;
  if (name.starts_with(kClobberRegPrefix)) return Kind::ClobberReg;
  if (name == kClobberRange) return Kind::ClobberRange;
  if (name.starts_with(kDivFaultPrefix)) return Kind::DivFault;
  if (name == kFastFail) return Kind::FastFail;
  if (name == kSwi || name.starts_with("karyo.intrinsic.swi.")) return Kind::Swi;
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
    case Kind::DivFault:
      return CoffPolicy::LowerToTrap;
    case Kind::CallIndirect:
    case Kind::FastFail:
    case Kind::Swi:
      return CoffPolicy::LinkRuntimeStub;
  }
  return CoffPolicy::None;
}

Z3Policy z3_policy(Kind k) {
  switch (k) {
    case Kind::None:
      return Z3Policy::None;
    case Kind::JumpIndirect:
      return Z3Policy::IndirectJump;
    case Kind::EntryReg:
      return Z3Policy::PureEntryUF;
    case Kind::ClobberReg:
      return Z3Policy::FreshPerInvocation;
    case Kind::ClobberRange:
      return Z3Policy::InvalidateMemory;
    case Kind::DivFault:
      return Z3Policy::PureIntrinsic;
    case Kind::Unexplored:
    case Kind::FastFail:
    case Kind::Swi:
    case Kind::X86Cpuid:
    case Kind::X86Rdtsc:
    case Kind::X86Rdtscp:
    case Kind::X86SysInsn:
    case Kind::X86Userop:
    case Kind::CallIndirect:
      return Z3Policy::UnsoundSideEffect;
  }
  return Z3Policy::None;
}

bool is_forbidden_in_coff(llvm::StringRef name) {
  return coff_policy(classify(name)) == CoffPolicy::Reject;
}

llvm::FunctionCallee get_or_insert_div_fault(llvm::Module& mod, llvm::Type* out_ty, DivFaultOp op) {
  assert(out_ty != nullptr && out_ty->isIntegerTy() && "div_fault requires an integer output type");
  unsigned bits = out_ty->getIntegerBitWidth();
  std::string fn_name =
      std::string(kDivFaultPrefix) + "." + std::string(div_fault_op_name(op)) + ".i" + std::to_string(bits);
  auto* fn_ty = llvm::FunctionType::get(out_ty, {out_ty, out_ty}, false);
  auto fn_cal = mod.getOrInsertFunction(fn_name, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setDoesNotAccessMemory();
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return fn_cal;
}

llvm::FunctionCallee get_or_insert_clobber_reg(llvm::Module& mod, unsigned bits) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* clob_ty = llvm::Type::getIntNTy(ctx, bits);
  auto* fn_ty = llvm::FunctionType::get(clob_ty, {llvm::Type::getInt32Ty(ctx), llvm::Type::getInt64Ty(ctx)}, false);
  std::string fn_name = std::string(kClobberRegPrefix) + ".i" + std::to_string(bits);
  auto fn_cal = mod.getOrInsertFunction(fn_name, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setDoesNotAccessMemory();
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
    fdecl->addParamAttr(0, llvm::Attribute::NoCapture);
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

llvm::FunctionCallee get_or_insert_swi(llvm::Module& mod, unsigned ptr_bits) {
  llvm::LLVMContext& ctx = mod.getContext();
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {iptr_ty}, false);
  return mod.getOrInsertFunction(kSwi, fn_ty);
}

bool lower_div_faults_to_traps(llvm::Module& mod) {
  llvm::SmallVector<llvm::CallInst*, 16> calls;
  for (llvm::Function& fn : mod) {
    if (classify(fn.getName()) != Kind::DivFault) continue;
    for (llvm::User* user : fn.users()) {
      if (auto* ci = llvm::dyn_cast<llvm::CallInst>(user)) {
        calls.push_back(ci);
      }
    }
  }

  bool changed = false;
  for (llvm::CallInst* fault_call : calls) {
    llvm::SelectInst* matching_select = nullptr;
    llvm::Value* ok_val = nullptr;
    bool fault_on_true = false;
    if (fault_call->hasOneUse()) {
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(*fault_call->user_begin())) {
        if (sel->getParent() == fault_call->getParent() && sel->getCondition()->getType()->isIntegerTy(1)) {
          if (sel->getFalseValue() == fault_call && sel->getTrueValue() != fault_call) {
            matching_select = sel;
            ok_val = sel->getTrueValue();
            fault_on_true = false;
          } else if (sel->getTrueValue() == fault_call && sel->getFalseValue() != fault_call) {
            matching_select = sel;
            ok_val = sel->getFalseValue();
            fault_on_true = true;
          }
        }
      }
    }

    if (matching_select != nullptr) {
      llvm::BasicBlock* orig_bb = matching_select->getParent();
      llvm::Function* fn = orig_bb->getParent();
      llvm::BasicBlock* ok_bb = orig_bb->splitBasicBlock(matching_select, "div_ok");
      llvm::BasicBlock* trap_bb = create_div_trap_block(mod, fn, ok_bb);

      llvm::Instruction* old_term = orig_bb->getTerminator();
      llvm::IRBuilder<> br_b(old_term);
      if (fault_on_true) {
        br_b.CreateCondBr(matching_select->getCondition(), trap_bb, ok_bb);
      } else {
        br_b.CreateCondBr(matching_select->getCondition(), ok_bb, trap_bb);
      }
      old_term->eraseFromParent();

      matching_select->replaceAllUsesWith(ok_val);
      matching_select->eraseFromParent();
      fault_call->eraseFromParent();
      changed = true;
      continue;
    }

    llvm::BasicBlock* orig_bb = fault_call->getParent();
    llvm::Function* fn = orig_bb->getParent();
    llvm::BasicBlock* cont_bb = orig_bb->splitBasicBlock(fault_call, "div_cont");
    llvm::BasicBlock* trap_bb = create_div_trap_block(mod, fn, cont_bb);

    cont_bb->removePredecessor(orig_bb);
    llvm::Instruction* old_term = orig_bb->getTerminator();
    llvm::IRBuilder<> br_b(old_term);
    br_b.CreateBr(trap_bb);
    old_term->eraseFromParent();

    if (!fault_call->getType()->isVoidTy() && !fault_call->use_empty()) {
      fault_call->replaceAllUsesWith(llvm::PoisonValue::get(fault_call->getType()));
    }
    fault_call->eraseFromParent();
    changed = true;
  }

  llvm::SmallVector<llvm::Function*, 8> dead_decls;
  for (llvm::Function& fn : mod) {
    if (classify(fn.getName()) == Kind::DivFault && fn.isDeclaration() && fn.use_empty()) {
      dead_decls.push_back(&fn);
    }
  }
  for (llvm::Function* fn : dead_decls) {
    fn->eraseFromParent();
    changed = true;
  }

  return changed;
}

}  // namespace karyo::intrinsics
