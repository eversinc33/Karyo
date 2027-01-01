#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/TargetParser/Triple.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace llvm {
class CallInst;
class ConstantInt;
class Instruction;
class Type;
class Value;
}  // namespace llvm

namespace karyo::llvm_compat {

inline llvm::APInt apint_trunc_u64(unsigned bw, uint64_t val) {
  if (bw < 64) {
    val &= (uint64_t{1} << bw) - 1ULL;
  }
  return llvm::APInt(bw, val);
}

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

inline size_t bb_size_without_debug(const llvm::BasicBlock* bb) {
  if (!bb) return 0;
#if LLVM_VERSION_MAJOR >= 20
  return bb->size();
#else
  return bb->sizeWithoutDebug();
#endif
}

template <typename EdgeT>
inline bool is_single_edge(const EdgeT& edge) {
  unsigned count = 0;
  for (const llvm::BasicBlock* s : llvm::successors(edge.getStart())) {
    if (s == edge.getEnd()) ++count;
  }
  return count == 1;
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
  if (cb->arg_size() >= 2) return cb->getArgOperand(1);
  if (cb->arg_size() == 1) return cb->getArgOperand(0);
  return nullptr;
}

inline llvm::Value* lifetime_size_arg(const llvm::CallBase* cb) {
  if (!cb) return nullptr;
  return cb->arg_size() >= 2 ? cb->getArgOperand(0) : nullptr;
}

template <typename BuilderT>
inline llvm::CallInst* create_lifetime_start(BuilderT& b, llvm::Value* ptr, llvm::ConstantInt* sz = nullptr) {
#if LLVM_VERSION_MAJOR >= 22
  (void)sz;
  return b.CreateLifetimeStart(ptr);
#else
  return b.CreateLifetimeStart(ptr, sz);
#endif
}

template <typename BuilderT>
inline llvm::CallInst* create_lifetime_end(BuilderT& b, llvm::Value* ptr, llvm::ConstantInt* sz = nullptr) {
#if LLVM_VERSION_MAJOR >= 22
  (void)sz;
  return b.CreateLifetimeEnd(ptr);
#else
  return b.CreateLifetimeEnd(ptr, sz);
#endif
}

inline void add_nocapture_param_attr(llvm::Function& fn, unsigned arg_no) {
#if LLVM_VERSION_MAJOR >= 21
  fn.addParamAttr(arg_no, llvm::Attribute::getWithCaptureInfo(fn.getContext(), llvm::CaptureInfo::none()));
#else
  fn.addParamAttr(arg_no, llvm::Attribute::NoCapture);
#endif
}

inline void set_target_triple(llvm::Module& mod, llvm::StringRef triple_str) {
#if LLVM_VERSION_MAJOR >= 21
  mod.setTargetTriple(llvm::Triple(triple_str));
#else
  mod.setTargetTriple(triple_str);
#endif
}

inline std::string get_target_triple_str(const llvm::Module& mod) {
#if LLVM_VERSION_MAJOR >= 21
  return mod.getTargetTriple().str();
#else
  return mod.getTargetTriple();
#endif
}

inline llvm::KnownBits compute_known_bits(const llvm::Value* v, const llvm::DataLayout& dl,
                                          llvm::AssumptionCache* ac = nullptr, const llvm::Instruction* cxt_i = nullptr,
                                          const llvm::DominatorTree* dt = nullptr, unsigned depth = 0) {
#if LLVM_VERSION_MAJOR >= 21
  return llvm::computeKnownBits(v, dl, ac, cxt_i, dt, /*UseInstrInfo=*/true, depth);
#else
  return llvm::computeKnownBits(v, dl, depth, ac, cxt_i, dt);
#endif
}

}  // namespace karyo::llvm_compat
