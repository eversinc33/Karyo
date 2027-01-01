#pragma once

#include <llvm/ADT/ArrayRef.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Intrinsics.h>

namespace llvm {
class Function;
class Instruction;
class Module;
class Type;
}  // namespace llvm

namespace karyo::llvm_compat {

inline llvm::Instruction* get_terminator_or_null(llvm::BasicBlock* bb) {
  if (!bb) return nullptr;
#if LLVM_VERSION_MAJOR >= 23
  return bb->getTerminatorOrNull();
#else
  return bb->getTerminator();
#endif
}

inline const llvm::Instruction* get_terminator_or_null(const llvm::BasicBlock* bb) {
  if (!bb) return nullptr;
#if LLVM_VERSION_MAJOR >= 23
  return bb->getTerminatorOrNull();
#else
  return bb->getTerminator();
#endif
}

inline llvm::Function* get_or_insert_intrinsic(llvm::Module* mod, llvm::Intrinsic::ID id,
                                               llvm::ArrayRef<llvm::Type*> tys = {}) {
#if LLVM_VERSION_MAJOR >= 20
  return llvm::Intrinsic::getOrInsertDeclaration(mod, id, tys);
#else
  return llvm::Intrinsic::getDeclaration(mod, id, tys);
#endif
}

inline llvm::Value* lifetime_ptr_arg(const llvm::CallBase* cb) {
  if (!cb) return nullptr;
#if LLVM_VERSION_MAJOR >= 21
  return cb->arg_size() >= 1 ? cb->getArgOperand(0) : nullptr;
#else
  return cb->arg_size() >= 2 ? cb->getArgOperand(1) : nullptr;
#endif
}

inline llvm::Value* lifetime_size_arg(const llvm::CallBase* cb) {
  if (!cb) return nullptr;
#if LLVM_VERSION_MAJOR >= 21
  return nullptr;
#else
  return cb->arg_size() >= 2 ? cb->getArgOperand(0) : nullptr;
#endif
}

}  // namespace karyo::llvm_compat
