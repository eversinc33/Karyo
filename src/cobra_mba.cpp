#include <karyo/cobra_mba.hpp>

#include "ExprParser.h"
#include "cobra/core/Classification.h"
#include "cobra/core/Classifier.h"
#include "cobra/core/Expr.h"
#include "cobra/core/ExprUtils.h"
#include "cobra/core/SignatureChecker.h"
#include "cobra/core/Simplifier.h"
#include "cobra/llvm/CobraPass.h"
#ifdef COBRA_HAS_SMT
#include "cobra/verify/SmtVerifier.h"
#endif

#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

#include <exception>

namespace karyo {

namespace {

void run_module_cleanup_pipeline(llvm::Module& mod, llvm::StringRef pipeline) {
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  llvm::ModulePassManager MPM;
  if (auto err = PB.parsePassPipeline(MPM, pipeline)) {
    llvm::consumeError(std::move(err));
    return;
  }
  MPM.run(mod, MAM);
}

const char* semantic_class_str(cobra::SemanticClass cls) {
  switch (cls) {
    case cobra::SemanticClass::kLinear:
      return "linear";
    case cobra::SemanticClass::kSemilinear:
      return "semilinear";
    case cobra::SemanticClass::kPolynomial:
      return "polynomial";
    case cobra::SemanticClass::kNonPolynomial:
      return "mixed_nonpolynomial";
  }
  return "unknown";
}

}  // namespace

CoBRASimplifyResult CoBRAEngine::simplify_expression(const std::string& expr, uint32_t bitwidth, bool verify_smt,
                                                     uint32_t max_vars, uint32_t smt_timeout_ms) {
  CoBRASimplifyResult out;
  out.input_expr = expr;
  out.bitwidth = bitwidth;

  if (bitwidth == 0 || bitwidth > 64) {
    out.reason = "Bitwidth must be between 1 and 64";
    return out;
  }

  auto parsed = cobra::ParseToAst(expr, bitwidth);
  if (!parsed.has_value()) {
    out.reason = parsed.error().message;
    return out;
  }

  const auto& vars = parsed.value().vars;
  out.variables = vars;
  const auto num_vars = static_cast<uint32_t>(vars.size());
  if (num_vars > max_vars) {
    out.reason =
        "Variable count (" + std::to_string(num_vars) + ") exceeds max_vars (" + std::to_string(max_vars) + ")";
    return out;
  }

  if (max_vars > 20) max_vars = 20;
  if (num_vars > max_vars) {
    out.reason = "Expression exceeds max_vars limit";
    return out;
  }

  auto folded = cobra::FoldConstantBitwise(std::move(parsed.value().expr), bitwidth);
  auto cls = cobra::ClassifyStructural(*folded);
  out.semantic_class = semantic_class_str(cls.semantic);

  const size_t sig_len = size_t{1} << num_vars;
  std::vector<uint64_t> sig(sig_len);
  std::vector<uint64_t> var_values(num_vars);
  for (size_t i = 0; i < sig_len; ++i) {
    for (uint32_t v = 0; v < num_vars; ++v) {
      var_values[v] = (i >> v) & 1ULL;
    }
    sig[i] = cobra::EvalExpr(*folded, var_values, bitwidth);
  }

  cobra::Options opts{.bitwidth = bitwidth, .max_vars = max_vars, .spot_check = true};
  opts.evaluator = cobra::Evaluator::FromExpr(*folded, bitwidth, cobra::EvaluatorTraceKind::kCliOriginalAst);

  auto result = cobra::Simplify(sig, vars, folded.get(), opts);
  if (!result.has_value()) {
    out.reason = result.error().message;
    return out;
  }

  const auto& outcome = result.value();
  if (outcome.kind == cobra::SimplifyOutcome::Kind::kError) {
    out.reason = outcome.diag.reason;
    return out;
  }
  if (outcome.kind == cobra::SimplifyOutcome::Kind::kUnchangedUnsupported) {
    out.output_expr = cobra::Render(*outcome.expr, vars, bitwidth);
    out.active_variables = vars;
    out.reason = outcome.diag.reason;
    return out;
  }

  std::vector<uint32_t> var_map;
  if (outcome.real_vars.size() < vars.size()) {
    var_map = cobra::BuildVarSupport(vars, outcome.real_vars);
  }

  auto fw = cobra::FullWidthCheck(*folded, num_vars, *outcome.expr, var_map, bitwidth);
  if (!fw.passed) {
    out.reason = "Failed full-width randomized equivalence check";
    return out;
  }
  out.spot_checked = true;

  if (verify_smt) {
#ifdef COBRA_HAS_SMT
    auto smt_expr = cobra::CloneExpr(*outcome.expr);
    if (!var_map.empty()) {
      cobra::RemapVarIndices(*smt_expr, var_map);
    }
    cobra::SmtVerifyResult smt_res;
    try {
      smt_res = cobra::SmtVerifyExprs(*folded, *smt_expr, vars, bitwidth, smt_timeout_ms);
    } catch (const std::exception& e) {
      out.verified = false;
      out.smt_proven = false;
      out.simplified = false;
      out.reason = std::string("Bitwuzla equivalence verification failed: ") + e.what();
      return out;
    }
    if (smt_res.equivalent) {
      out.smt_proven = true;
      out.verified = true;
    } else if (!smt_res.timed_out) {
      out.verified = false;
      out.smt_proven = false;
      out.simplified = false;
      out.reason = "Bitwuzla equivalence counterexample: " + smt_res.counterexample;
      return out;
    } else if (num_vars > 0 && static_cast<uint64_t>(num_vars) * bitwidth <= 20) {
      // Exhaustive proof over all 2^(num_vars * bitwidth) inputs (<= 1,048,576 states in <5ms)
      const uint64_t total_states = 1ULL << (num_vars * bitwidth);
      const uint64_t mask = (bitwidth >= 64) ? UINT64_MAX : ((1ULL << bitwidth) - 1ULL);
      std::vector<uint64_t> in_vals(num_vars);
      for (uint64_t s = 0; s < total_states; ++s) {
        for (uint32_t v = 0; v < num_vars; ++v) {
          in_vals[v] = (s >> (v * bitwidth)) & mask;
        }
        if (cobra::EvalExpr(*folded, in_vals, bitwidth) != cobra::EvalExpr(*smt_expr, in_vals, bitwidth)) {
          out.spot_checked = false;
          out.verified = false;
          out.smt_proven = false;
          out.simplified = false;
          out.reason = "Exhaustive equivalence check found counterexample";
          return out;
        }
      }
      out.smt_proven = true;
      out.verified = true;
    } else {
      // Bitwuzla timed out on wide non-linear expression: run extended 256-vector corner + random check
      // to catch concrete mismatches, but fail closed (verified=false, simplified=false).
      const uint64_t mask = (bitwidth >= 64) ? UINT64_MAX : ((1ULL << bitwidth) - 1ULL);
      const uint64_t corners[] = {0ULL,
                                  1ULL,
                                  2ULL,
                                  mask,
                                  mask >> 1,
                                  (mask >> 1) + 1ULL,
                                  0x5555555555555555ULL & mask,
                                  0xAAAAAAAAAAAAAAAAULL & mask};
      uint64_t seed = 0x9E3779B97F4A7C15ULL;
      auto next_u64 = [&]() {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        return (seed * 0x2545F4914F6CDD1DULL) & mask;
      };
      std::vector<uint64_t> in_vals(num_vars);
      for (uint32_t t = 0; t < 256; ++t) {
        for (uint32_t v = 0; v < num_vars; ++v) {
          in_vals[v] = (t < 64) ? corners[(t + v * 3) & 7] : next_u64();
        }
        uint64_t lhs_v = cobra::EvalExpr(*folded, in_vals, bitwidth);
        uint64_t rhs_v = cobra::EvalExpr(*smt_expr, in_vals, bitwidth);
        if (lhs_v != rhs_v) {
          out.spot_checked = false;
          out.verified = false;
          out.smt_proven = false;
          out.simplified = false;
          out.reason = "Extended full-width equivalence check failed after Bitwuzla timeout";
          return out;
        }
      }
      out.verified = false;
      out.smt_proven = false;
      out.simplified = false;
      out.reason = "Bitwuzla equivalence proof timed out after passing full-width spot check";
      return out;
    }
#else
    (void)smt_timeout_ms;
    out.verified = false;
    out.smt_proven = false;
    out.simplified = false;
    out.reason = "Bitwuzla verification requested but CoBRA was built without Bitwuzla support";
    return out;
#endif
  }

  out.simplified = true;
  out.active_variables = outcome.real_vars;
  out.output_expr = cobra::Render(*outcome.expr, outcome.real_vars, bitwidth);
  if (out.smt_proven) {
    out.reason = "Simplified and Bitwuzla-proven equivalent";
  } else {
    out.reason = "Simplified and spot-checked (Bitwuzla verification disabled)";
  }
  return out;
}

uint32_t CoBRAEngine::simplify_module(llvm::Module& mod, bool verify_smt, uint32_t max_vars, uint32_t min_ast_size,
                                      uint32_t total_timeout_ms, uint32_t max_exprs) {
  // Normalize common subexpressions (e.g. duplicate ZExt/SExt leaves) before tree extraction.
  run_module_cleanup_pipeline(mod, "function(early-cse,instcombine<max-iterations=8;no-verify-fixpoint>)");

  uint32_t total = 0;
  for (auto& F : mod) {
    if (F.isDeclaration()) continue;
    total += cobra::RunCobraOnFunction(F, max_vars, min_ast_size, verify_smt, total_timeout_ms, max_exprs);
  }
  if (total > 0) {
    run_module_cleanup_pipeline(mod, "function(instcombine<max-iterations=8;no-verify-fixpoint>,dce)");
  }
  return total;
}

}  // namespace karyo
