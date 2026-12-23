#pragma once

#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <cstdint>
#include <string>

namespace karyo::passes {

inline bool is_supported_region_terminator(const llvm::Instruction* term) {
  return term && (llvm::isa<llvm::BranchInst>(term) || llvm::isa<llvm::SwitchInst>(term) ||
                  llvm::isa<llvm::ReturnInst>(term) || llvm::isa<llvm::UnreachableInst>(term));
}

inline bool is_passable_value_type(const llvm::Type* ty) {
  return ty && ty->isFirstClassType() && !ty->isTokenTy() && !ty->isMetadataTy() && !ty->isLabelTy();
}

inline std::string pick_unique_global_name(const llvm::Module& mod, const std::string& base) {
  if (!base.empty() && mod.getNamedValue(base) == nullptr) {
    return base;
  }
  const std::string stem = base.empty() ? "region" : base;
  for (uint32_t suffix = 0;; ++suffix) {
    std::string cand = stem + "." + std::to_string(suffix);
    if (mod.getNamedValue(cand) == nullptr) {
      return cand;
    }
  }
}

}  // namespace karyo::passes
