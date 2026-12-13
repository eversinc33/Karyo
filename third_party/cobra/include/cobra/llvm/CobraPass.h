#pragma once

#include "llvm/IR/PassManager.h"
#include <cstdint>

namespace cobra {

uint32_t RunCobraOnFunction(llvm::Function &f, uint32_t max_vars = 16, uint32_t min_ast_size = 3,
                            bool verify_smt = true, uint32_t total_timeout_ms = 0, uint32_t max_exprs = 0);

class CobraPass : public llvm::PassInfoMixin<CobraPass> {
 public:
  explicit CobraPass(uint32_t max_vars = 16, uint32_t min_ast_size = 3, bool verify_smt = true)
      : max_vars_(max_vars), min_ast_size_(min_ast_size), verify_smt_(verify_smt) {}

  // NOLINTNEXTLINE(readability-identifier-naming) - LLVM PassInfoMixin requires 'run'
  llvm::PreservedAnalyses run(llvm::Function &f, llvm::FunctionAnalysisManager &am);

  static bool isRequired() { return false; }  // NOLINT(readability-identifier-naming) - LLVM interface

 private:
  uint32_t max_vars_;
  uint32_t min_ast_size_;
  bool verify_smt_;
};

}  // namespace cobra
