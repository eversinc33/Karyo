#include "cobra/llvm/CobraPass.h"
#include "IRReconstructor.h"
#include "MBADetector.h"
#include "cobra/core/Classifier.h"
#include "cobra/core/Expr.h"
#include "cobra/core/ExprCost.h"
#include "cobra/core/ExprUtils.h"
#include "cobra/core/SignatureChecker.h"
#include "cobra/core/Simplifier.h"
#ifdef COBRA_HAS_SMT
#include "cobra/verify/SmtVerifier.h"
#endif

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Analysis.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Compiler.h"
#if LLVM_VERSION_MAJOR >= 22
#include "llvm/Plugins/PassPlugin.h"
#else
#include "llvm/Passes/PassPlugin.h"
#endif

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace cobra {

uint32_t RunCobraOnFunction(llvm::Function &f, uint32_t max_vars, uint32_t min_ast_size, bool verify_smt,
                            uint32_t total_timeout_ms, uint32_t max_exprs) {
  uint32_t simplified_count = 0;
  uint32_t processed_exprs = 0;
  const auto start_tp = std::chrono::steady_clock::now();

  auto candidates = DetectMbaCandidates(f, min_ast_size, max_vars);

  for (auto &cand : candidates) {
    if (max_exprs > 0 && processed_exprs >= max_exprs) {
      break;
    }
    uint32_t check_timeout_ms = 5000;
    if (total_timeout_ms > 0) {
      auto elapsed =
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_tp).count();
      if (elapsed >= static_cast<int64_t>(total_timeout_ms)) {
        break;
      }
      const int64_t rem = static_cast<int64_t>(total_timeout_ms) - elapsed;
      check_timeout_ms = static_cast<uint32_t>(std::min<int64_t>(5000, std::max<int64_t>(1, rem)));
    }
    if (cand.expr == nullptr) {
      continue;
    }
    ++processed_exprs;

    auto folded_orig = FoldConstantBitwise(CloneExpr(*cand.expr), cand.bitwidth);

    Options opts{.bitwidth = cand.bitwidth, .max_vars = max_vars, .spot_check = true, .evaluator = cand.evaluator};

    auto result = Simplify(cand.sig, cand.var_names, folded_orig.get(), opts);
    if (!result.has_value()) {
      continue;
    }
    if (result.value().kind != SimplifyOutcome::Kind::kSimplified) {
      continue;
    }

    auto original_cost = ComputeCost(*cand.expr);
    auto simplified_cost = ComputeCost(*result.value().expr);
    if (!IsBetter(simplified_cost.cost, original_cost.cost)) {
      continue;
    }

    // Build variable index map for aux var elimination.
    std::vector<uint32_t> var_map;
    const auto &real_vars = result.value().real_vars;
    if (real_vars.size() < cand.var_names.size()) {
      var_map = BuildVarSupport(cand.var_names, real_vars);
    }

    // Full-width random probe check (guards {0,1}-only CoB reconstructions)
    auto fw = FullWidthCheck(*cand.expr, static_cast<uint32_t>(cand.var_names.size()), *result.value().expr, var_map,
                             cand.bitwidth);
    if (!fw.passed) {
      continue;
    }

#ifdef COBRA_HAS_SMT
    if (verify_smt) {
      bool phi_arms_ok = true;
      for (const auto &group : cand.phi_arm_groups) {
        if (group.size() < 2) {
          continue;
        }
        for (size_t k = 1; k < group.size(); ++k) {
          auto phi_smt = SmtVerifyExprs(*group[0], *group[k], cand.var_names, cand.bitwidth, check_timeout_ms);
          if (!phi_smt.equivalent) {
            phi_arms_ok = false;
            break;
          }
        }
        if (!phi_arms_ok) {
          break;
        }
      }
      if (!phi_arms_ok) {
        continue;
      }
      auto smt_simpl = CloneExpr(*result.value().expr);
      if (!var_map.empty()) {
        RemapVarIndices(*smt_simpl, var_map);
      }
      auto smt_res = SmtVerifyExprs(*cand.expr, *smt_simpl, cand.var_names, cand.bitwidth, check_timeout_ms);
      if (!smt_res.equivalent) {
        // Fail closed on both counterexample and Bitwuzla timeout when verify_smt is enabled
        continue;
      }
    }
#else
    if (verify_smt) {
      continue;
    }
#endif

    llvm::IRBuilder<> builder(cand.root);
    auto *new_val = ReconstructIr(*result.value().expr, cand, builder, var_map);
    if (new_val == nullptr) {
      continue;
    }

    cand.root->replaceAllUsesWith(new_val);
    ++simplified_count;
  }

  if (simplified_count > 0) {
    bool erased = true;
    while (erased) {
      erased = false;
      for (auto &bb : f) {
        llvm::SmallVector<llvm::Instruction *, 16> dead;
        for (auto &inst : bb) {
          if (inst.use_empty() && !inst.isTerminator() && !inst.mayHaveSideEffects()) {
            dead.push_back(&inst);
          }
        }
        for (auto *inst : dead) {
          inst->eraseFromParent();
          erased = true;
        }
      }
    }
  }

  return simplified_count;
}

llvm::PreservedAnalyses CobraPass::run(llvm::Function &f, llvm::FunctionAnalysisManager & /*AM*/) {
  uint32_t n = RunCobraOnFunction(f, max_vars_, min_ast_size_, verify_smt_);
  return (n > 0) ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
}

}  // namespace cobra
