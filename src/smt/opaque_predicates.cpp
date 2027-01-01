#include <karyo/llvm_compat.hpp>
#include "smt_internal.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/smt_ir_eval.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <karyo/smt.hpp>

#include <algorithm>
#include <atomic>
#include <optional>
#include <string_view>
#include <vector>

namespace karyo {

using namespace smt_detail;

std::vector<OpaqueBranchDecision> SmtEngine::find_opaque_predicates(const llvm::Module& mod, Arch arch,
                                                                    const OverlayMap* overlay, uint32_t timeout_ms,
                                                                    uint32_t max_loop_iters) {
  const llvm::Function* F = find_main_func(mod);
  if (!F) return {};

  try {
    llvm::DominatorTree DT(*const_cast<llvm::Function*>(F));
    const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(*F, arch);
    const uint32_t check_ms = std::max<uint32_t>(1u, timeout_ms);

    struct BranchCand {
      const llvm::BasicBlock* bb = nullptr;
      const llvm::BranchInst* br = nullptr;
    };
    std::vector<BranchCand> cands;
    for (const auto& BB : *F) {
      if (!DT.isReachableFromEntry(&BB)) continue;
      const auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
      if (!br || !br->isConditional()) continue;
      if (llvm::isa<llvm::ConstantInt>(br->getCondition())) continue;
      cands.push_back({&BB, br});
    }
    if (cands.empty()) return {};

    auto prove_candidate = [&](const BranchCand& cand, smt::Context& ctx,
                               ConeOfInfluenceBuilder& coi) -> std::optional<OpaqueBranchDecision> {
      ConeSliceResult slice =
          coi.slice_value_at(*cand.bb, cand.br->getCondition(), /*resolve_guarded_const_loads=*/false);
      if (slice.saw_poison || slice.timed_out) return std::nullopt;

      smt::Expr cond = (slice.value == ctx.bv_val(1, 1)).simplify();

      bool reach_witnessed = false;
      bool saw_true = false;
      bool saw_false = false;
      {
        std::vector<bitwuzla::Term> leaves;
        if (collect_concrete_term_leaves({slice.reach.term(), slice.ub.term(), cond.term()}, leaves)) {
          const std::vector<ConcreteTermEnv> samples = make_concrete_term_samples(leaves, 24);
          for (const ConcreteTermEnv& env : samples) {
            ConcreteTermMemo memo;
            const std::optional<bool> reach_v = eval_concrete_bool(slice.reach.term(), env, &memo);
            if (!reach_v || !*reach_v) continue;
            reach_witnessed = true;
            const std::optional<bool> ub_v = eval_concrete_bool(slice.ub.term(), env, &memo);
            if (!ub_v) continue;
            if (*ub_v) {
              // UB is demonstrably reachable under `reach` -> refuse to fold.
              return std::nullopt;
            }
            const std::optional<bool> cond_v = eval_concrete_bool(cond.term(), env, &memo);
            if (!cond_v) continue;
            if (*cond_v) {
              saw_true = true;
            } else {
              saw_false = true;
            }
            if (saw_true && saw_false) {
              // Demonstrably non-opaque under `reach && !ub` -> skip Bitwuzla.
              return std::nullopt;
            }
          }
        }
      }

      const bool reach_known_sat = slice.reach.is_true() || reach_witnessed;
      const bool need_ub_check = !slice.ub.is_false();
      if (reach_known_sat && !need_ub_check) {
        if (!saw_false && cond.is_true()) return OpaqueBranchDecision{cand.br, /*always_true=*/true};
        if (!saw_true && cond.is_false()) return OpaqueBranchDecision{cand.br, /*always_true=*/false};
      }

      smt::Solver solver(ctx, check_ms, smt::ModelMode::Disabled);
      if (!slice.reach.is_true()) {
        solver.add(slice.reach);
      }

      // Verify dominating guards themselves are satisfiable (skip dead blocks).
      if (!reach_known_sat) {
        if (solver.check() != smt::Result::SAT) return std::nullopt;
      }

      // Refuse to fold if UB (div/rem/shift/poison flags) is reachable in the condition cone under `reach`.
      if (need_ub_check) {
        solver.push();
        solver.add(slice.ub);
        const bool ub_unsat = (solver.check() == smt::Result::UNSAT);
        solver.pop();
        if (!ub_unsat) return std::nullopt;
      }

      // Check if `cond == false` is UNSAT under `reach` -> AlwaysTrue.
      if (!saw_false) {
        if (cond.is_true()) return OpaqueBranchDecision{cand.br, /*always_true=*/true};
        solver.push();
        solver.add(!cond);
        const bool always_true = (solver.check() == smt::Result::UNSAT);
        solver.pop();
        if (always_true) return OpaqueBranchDecision{cand.br, /*always_true=*/true};
      }

      // Check if `cond == true` is UNSAT under `reach` -> AlwaysFalse.
      if (!saw_true) {
        if (cond.is_false()) return OpaqueBranchDecision{cand.br, /*always_true=*/false};
        solver.push();
        solver.add(cond);
        const bool always_false = (solver.check() == smt::Result::UNSAT);
        solver.pop();
        if (always_false) return OpaqueBranchDecision{cand.br, /*always_true=*/false};
      }

      return std::nullopt;
    };

    std::vector<std::optional<OpaqueBranchDecision>> results(cands.size());
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> smt_failed{false};

    auto worker = [&]() {
      try {
        smt::Context ctx;
        ConeOfInfluenceBuilder coi(ctx, *F, arch, DT, target_writes, overlay, max_loop_iters);
        while (!smt_failed.load(std::memory_order_relaxed)) {
          const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= cands.size()) break;
          results[idx] = prove_candidate(cands[idx], ctx, coi);
        }
      } catch (const smt::Exception&) {
        smt_failed.store(true, std::memory_order_relaxed);
      }
    };

    run_parallel_smt_workers(cands.size(), *F, DT, worker);

    if (smt_failed.load(std::memory_order_relaxed)) return {};

    std::vector<OpaqueBranchDecision> actions;
    actions.reserve(cands.size());
    for (const auto& r : results) {
      if (r) actions.push_back(*r);
    }
    return actions;
  } catch (const smt::Exception&) {
    return {};
  }
}

bool SmtEngine::prove_pure_return_constant(const llvm::Module& mod, const llvm::Function& fn, uint64_t candidate,
                                           const std::vector<std::vector<uint64_t>>& arg_domains, uint32_t timeout_ms) {
  if (fn.isDeclaration() || fn.size() != 1) return false;
  const llvm::BasicBlock& bb = fn.getEntryBlock();
  const auto* ret = llvm::dyn_cast_or_null<llvm::ReturnInst>(llvm_compat::get_terminator_or_null(&bb));
  if (!ret || !ret->getReturnValue()) return false;
  const auto* ret_ty = llvm::dyn_cast<llvm::IntegerType>(ret->getReturnValue()->getType());
  if (!ret_ty || ret_ty->getBitWidth() == 0 || ret_ty->getBitWidth() > 64) return false;

  try {
    smt::Context ctx;
    std::unordered_map<const llvm::Value*, smt::Expr> env;
    smt::Expr domain_guard = ctx.bool_val(true);
    unsigned sym_id = 0;

    unsigned arg_idx = 0;
    for (const llvm::Argument& arg : fn.args()) {
      const auto* aty = llvm::dyn_cast<llvm::IntegerType>(arg.getType());
      if (!aty || aty->getBitWidth() == 0 || aty->getBitWidth() > 64) return false;
      const unsigned abw = aty->getBitWidth();
      smt::Expr asym = ctx.bv_const(("a_" + std::to_string(arg_idx)).c_str(), abw);
      env.emplace(&arg, asym);
      if (arg_idx < arg_domains.size() && !arg_domains[arg_idx].empty()) {
        smt::Expr allowed = ctx.bool_val(false);
        for (uint64_t dv : arg_domains[arg_idx]) {
          allowed = allowed || (asym == ctx.bv_val(dv, abw));
        }
        domain_guard = domain_guard && allowed;
      }
      ++arg_idx;
    }

    bool unsound = false;
    bool cur_eval_saw_undef = false;
    llvm::DenseSet<const llvm::Value*> undef_tainted;
    llvm::DenseSet<const llvm::Value*> undef_read_once;
    smt::Expr ub = ctx.bool_val(false);

    const unsigned dl_ptr_bits = mod.getDataLayout().getPointerSizeInBits(kTargetAS);
    const uint32_t eval_ptr_bits = (dl_ptr_bits == 32u || dl_ptr_bits == 64u) ? dl_ptr_bits : 64u;
    SmtIREvalContext eval_ctx{ctx, eval_ptr_bits, {}, {}, {}, {}, {}};
    eval_ctx.fresh_sym = [&](const char* prefix, unsigned bw) -> smt::Expr {
      if (std::string_view(prefix) == "undef") {
        cur_eval_saw_undef = true;
      }
      return ctx.bv_const((std::string(prefix) + "_" + std::to_string(sym_id++)).c_str(), bw);
    };
    eval_ctx.on_ub = [&](const smt::Expr& defined, const smt::Expr& total_res, unsigned /*bw*/) -> smt::Expr {
      ub = ub || !defined;
      return total_res;
    };
    eval_ctx.on_poison = [&](const llvm::Value*, const std::string&) { unsound = true; };
    eval_ctx.on_unsound = [&](const llvm::Value*, const std::string&) { unsound = true; };
    eval_ctx.eval_operand = [&](const llvm::Value* v) -> smt::Expr {
      if (undef_tainted.contains(v)) {
        cur_eval_saw_undef = true;
        if (!undef_read_once.insert(v).second) {
          unsound = true;
        }
      }
      if (auto it = env.find(v); it != env.end()) return it->second;
      SmtEvalResult pv = smt_eval_pure_value(v, eval_ctx);
      if (pv.ok()) return *pv.expr;
      unsound = true;
      return ctx.bv_val(0, 1);
    };

    for (const llvm::Instruction& I : bb) {
      if (&I == ret) break;
      if (const auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        if (ir::is_overflow_intrinsic(intr->getIntrinsicID())) continue;
      }
      cur_eval_saw_undef = false;
      SmtEvalResult res = smt_eval_pure_instruction(&I, eval_ctx);
      if (unsound || !res.ok()) return false;
      if (!llvm::isa<llvm::FreezeInst>(&I) && cur_eval_saw_undef && !I.getType()->isVoidTy()) {
        undef_tainted.insert(&I);
      }
      cur_eval_saw_undef = false;
      env.insert_or_assign(&I, std::move(*res.expr));
    }

    cur_eval_saw_undef = false;
    smt::Expr ret_e = eval_ctx.eval_operand(ret->getReturnValue());
    if (unsound) return false;

    const unsigned rbw = ret_ty->getBitWidth();
    smt::Solver solver(ctx, std::max<uint32_t>(1u, timeout_ms), smt::ModelMode::Disabled);
    solver.add(domain_guard && (ub || (ret_e != ctx.bv_val(candidate, rbw))));
    return solver.check() == smt::Result::UNSAT;
  } catch (const smt::Exception&) {
    return false;
  }
}

}  // namespace karyo
