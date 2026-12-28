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

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Analysis.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Compiler.h"
#if LLVM_VERSION_MAJOR >= 22
#include "llvm/Plugins/PassPlugin.h"
#else
#include "llvm/Passes/PassPlugin.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace cobra {

namespace {

// Compute the closed set of instructions in `cand.tree_insts` that become dead
// when `cand.root` is replaced (ignoring users already in `already_dead`).
void CollectNewlyDeadTree(const MBACandidate &cand, const llvm::DenseSet<llvm::Instruction *> &already_dead,
                          llvm::DenseSet<llvm::Instruction *> &newly_dead) {
  newly_dead.insert(cand.root);
  bool changed = true;
  while (changed) {
    changed = false;
    for (llvm::Instruction *ti : cand.tree_insts) {
      if (newly_dead.contains(ti) || already_dead.contains(ti)) {
        continue;
      }
      bool all_dead = true;
      for (llvm::User *usr : ti->users()) {
        auto *ui = llvm::dyn_cast<llvm::Instruction>(usr);
        if (ui == nullptr || (!newly_dead.contains(ui) && !already_dead.contains(ui))) {
          all_dead = false;
          break;
        }
      }
      if (all_dead) {
        newly_dead.insert(ti);
        changed = true;
      }
    }
  }
}

void MarkDeadTree(const MBACandidate &cand, llvm::DenseSet<llvm::Instruction *> &dead_insts) {
  llvm::DenseSet<llvm::Instruction *> newly_dead;
  CollectNewlyDeadTree(cand, dead_insts, newly_dead);
  for (llvm::Instruction *ti : newly_dead) {
    dead_insts.insert(ti);
  }
}

uint32_t CountDeadIfReplaced(const MBACandidate &cand, const llvm::DenseSet<llvm::Instruction *> &dead_insts,
                             uint32_t &out_dead_nonconst_muls) {
  llvm::DenseSet<llvm::Instruction *> newly_dead;
  CollectNewlyDeadTree(cand, dead_insts, newly_dead);
  out_dead_nonconst_muls = 0;
  for (llvm::Instruction *ti : newly_dead) {
    if (ti->getOpcode() == llvm::Instruction::Mul && !llvm::isa<llvm::ConstantInt>(ti->getOperand(0)) &&
        !llvm::isa<llvm::ConstantInt>(ti->getOperand(1))) {
      ++out_dead_nonconst_muls;
    }
  }
  return static_cast<uint32_t>(newly_dead.size());
}

}  // namespace

uint32_t RunCobraOnFunction(llvm::Function &f, uint32_t max_vars, uint32_t min_ast_size, bool verify_smt,
                            uint32_t total_timeout_ms, uint32_t max_exprs) {
  if (f.empty() || max_vars == 0) {
    return 0;
  }

  uint32_t simplified_count = 0;
  uint32_t processed_exprs = 0;
  bool timed_out = false;
  const auto start_tp = std::chrono::steady_clock::now();

  llvm::DominatorTree dt(f);
  llvm::DenseSet<llvm::Instruction *> dead_insts;

  // Snapshot eligible root instructions in post-order (uses before defs) with
  // reverse intra-block order so mutating IR before `cand.root` never
  // invalidates iterators or re-visits newly reconstructed instructions.
  llvm::SmallVector<llvm::Instruction *, 64> worklist;
  for (auto *bb : post_order(&f)) {
    for (auto &inst : llvm::reverse(*bb)) {
      if (IsEligibleMbaRoot(inst)) {
        worklist.push_back(&inst);
      }
    }
  }

  auto check_budget = [&](uint32_t &check_timeout_ms) -> bool {
    if (max_exprs > 0 && processed_exprs >= max_exprs) {
      return false;
    }
    check_timeout_ms = 5000;
    if (total_timeout_ms > 0) {
      const auto elapsed =
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_tp).count();
      if (elapsed >= static_cast<int64_t>(total_timeout_ms)) {
        timed_out = true;
        return false;
      }
      const int64_t rem = static_cast<int64_t>(total_timeout_ms) - elapsed;
      check_timeout_ms = static_cast<uint32_t>(std::min<int64_t>(5000, std::max<int64_t>(1, rem)));
    }
    return true;
  };

  auto try_simplify_candidate = [&](MBACandidate &cand) -> bool {
    if (cand.expr == nullptr) {
      return false;
    }
    uint32_t check_timeout_ms = 5000;
    if (!check_budget(check_timeout_ms)) {
      return false;
    }
    ++processed_exprs;

    auto folded_orig = FoldConstantBitwise(CloneExpr(*cand.expr), cand.bitwidth);
    const uint32_t simplify_timeout_ms = (total_timeout_ms > 0) ? std::min<uint32_t>(250u, check_timeout_ms) : 250u;
    Options opts{.bitwidth = cand.bitwidth,
                 .max_vars = max_vars,
                 .spot_check = true,
                 .evaluator = cand.evaluator,
                 .timeout_ms = simplify_timeout_ms};

    auto result = Simplify(cand.sig, cand.var_names, folded_orig.get(), opts);
    if (!result.has_value()) {
      return false;
    }
    if (result.value().kind != SimplifyOutcome::Kind::kSimplified) {
      return false;
    }

    // Build variable index map for aux var elimination.
    std::vector<uint32_t> var_map;
    const auto &real_vars = result.value().real_vars;
    if (real_vars.size() < cand.var_names.size()) {
      var_map = BuildVarSupport(cand.var_names, real_vars);
    }

    // Gate on net LLVM IR instruction reduction (accounting for shared nodes
    // that remain live via external users, as well as any emitted freeze/cast
    // instructions) so shared-DAG rewrites never bloat the function.
    uint32_t dead_nonconst_muls = 0;
    const uint32_t dead_if_replaced = CountDeadIfReplaced(cand, dead_insts, dead_nonconst_muls);
    const uint32_t new_ir_ops = CountReconstructedIrOps(*result.value().expr, cand, var_map, &dt);
    const auto simplified_cost = ComputeCost(*result.value().expr);
    if (new_ir_ops > dead_if_replaced ||
        (new_ir_ops == dead_if_replaced && simplified_cost.cost.nonlinear_mul_count >= dead_nonconst_muls)) {
      return false;
    }

    // Full-width random probe check (guards {0,1}-only CoB reconstructions)
    auto fw = FullWidthCheck(*cand.expr, static_cast<uint32_t>(cand.var_names.size()), *result.value().expr, var_map,
                             cand.bitwidth);
    if (!fw.passed) {
      return false;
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
        return false;
      }
      auto smt_simpl = CloneExpr(*result.value().expr);
      if (!var_map.empty()) {
        RemapVarIndices(*smt_simpl, var_map);
      }
      auto smt_res = SmtVerifyExprs(*cand.expr, *smt_simpl, cand.var_names, cand.bitwidth, check_timeout_ms);
      if (!smt_res.equivalent) {
        // Fail closed on both counterexample and Bitwuzla timeout when verify_smt is enabled
        return false;
      }
    }
#else
    if (verify_smt) {
      return false;
    }
#endif

    llvm::IRBuilder<> builder(cand.root);
    auto *new_val = ReconstructIr(*result.value().expr, cand, builder, var_map, &dt);
    if (new_val == nullptr || new_val == cand.root) {
      return false;
    }

    cand.root->replaceAllUsesWith(new_val);
    MarkDeadTree(cand, dead_insts);
    ++simplified_count;
    return true;
  };

  auto is_already_dead = [&](llvm::Instruction *inst) -> bool {
    if (dead_insts.contains(inst)) {
      return true;
    }
    for (llvm::User *usr : inst->users()) {
      auto *ui = llvm::dyn_cast<llvm::Instruction>(usr);
      if (ui == nullptr || !dead_insts.contains(ui)) {
        return false;
      }
    }
    dead_insts.insert(inst);
    return true;
  };

  for (llvm::Instruction *inst : worklist) {
    if (is_already_dead(inst)) {
      continue;
    }
    uint32_t unused_timeout = 0;
    if (!check_budget(unused_timeout)) {
      break;
    }

    // Tier 1: external-user peeled cone isolates embedded MBAs inside larger
    // functions while keeping internal DAG diamonds intact.
    bool had_peeled = false;
    if (auto peeled =
            ExtractMbaCandidate(*inst, dt, min_ast_size, max_vars, /*scoped_peel=*/true, dead_insts, &had_peeled)) {
      if (try_simplify_candidate(*peeled)) {
        continue;
      }
    }

    // Tier 2: only fall back to the unpeeled bounded tree when peeling actually
    // removed nodes (e.g. a shared sub-expression of an MBA that also has an
    // external user). If nothing was peeled, Tier 2 would extract the same tree.
    if (had_peeled && !timed_out && (max_exprs == 0 || processed_exprs < max_exprs)) {
      if (auto full = ExtractMbaCandidate(*inst, dt, min_ast_size, max_vars, /*scoped_peel=*/false, dead_insts)) {
        try_simplify_candidate(*full);
      }
    }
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
