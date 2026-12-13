#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llvm {
class Module;
}  // namespace llvm

namespace karyo {

struct CoBRASimplifyResult {
  bool simplified = false;
  bool verified = false;
  bool smt_proven = false;
  bool spot_checked = false;
  std::string input_expr;
  std::string output_expr;
  std::string semantic_class;
  uint32_t bitwidth = 64;
  std::vector<std::string> variables;
  std::vector<std::string> active_variables;
  std::string reason;
};

class CoBRAEngine {
 public:
  /// Simplify a standalone MBA expression string (`1..64` bits) via Trail of Bits' CoBRA
  /// 36-pass orchestrator, gated by full-width randomized probing and optional Bitwuzla proof.
  static CoBRASimplifyResult simplify_expression(const std::string& expr, uint32_t bitwidth = 64,
                                                 bool verify_smt = true, uint32_t max_vars = 16,
                                                 uint32_t smt_timeout_ms = 1500);

  /// Simplify MBA expression trees across all functions in `mod` using CoBRA's LLVM IR
  /// detector, 36-pass solver, and Bitwuzla equivalence proof gate. Returns count of simplified roots.
  static uint32_t simplify_module(llvm::Module& mod, bool verify_smt = true, uint32_t max_vars = 16,
                                  uint32_t min_ast_size = 3, uint32_t total_timeout_ms = 0, uint32_t max_exprs = 0);
};

}  // namespace karyo
