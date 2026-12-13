#include "smt_internal.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <karyo/smt.hpp>

#include <algorithm>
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

    smt::Context ctx;
    const uint32_t check_ms = std::max<uint32_t>(1u, timeout_ms);

    ConeOfInfluenceBuilder coi(ctx, *F, arch, DT, target_writes, overlay, max_loop_iters);
    std::vector<OpaqueBranchDecision> actions;

    for (const auto& BB : *F) {
      if (!DT.isReachableFromEntry(&BB)) continue;
      const auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
      if (!br || !br->isConditional()) continue;
      if (llvm::isa<llvm::ConstantInt>(br->getCondition())) continue;

      ConeSliceResult slice = coi.slice_value_at(BB, br->getCondition(), /*resolve_guarded_const_loads=*/false);
      if (slice.saw_poison || slice.timed_out) continue;

      smt::Expr cond = (slice.value == ctx.bv_val(1, 1)).simplify();

      // Verify dominating guards themselves are satisfiable (skip dead blocks)
      if (!slice.reach.is_true()) {
        smt::Solver s_reach(ctx, check_ms, smt::ModelMode::Disabled);
        s_reach.add(slice.reach);
        if (s_reach.check() != smt::Result::SAT) continue;
      }

      // Refuse to fold if UB (div/rem/shift/poison flags) is reachable in the condition cone under `reach`
      if (!slice.ub.is_false()) {
        smt::Solver s_ub(ctx, check_ms, smt::ModelMode::Disabled);
        s_ub.add(slice.reach && slice.ub);
        if (s_ub.check() != smt::Result::UNSAT) continue;
      }

      // Check if `cond == false` is UNSAT under `reach` -> AlwaysTrue!
      {
        smt::Solver s_false(ctx, check_ms, smt::ModelMode::Disabled);
        s_false.add(slice.reach && !cond);
        if (s_false.check() == smt::Result::UNSAT) {
          actions.push_back({br, /*always_true=*/true});
          continue;
        }
      }

      // Check if `cond == true` is UNSAT under `reach` -> AlwaysFalse!
      {
        smt::Solver s_true(ctx, check_ms, smt::ModelMode::Disabled);
        s_true.add(slice.reach && cond);
        if (s_true.check() == smt::Result::UNSAT) {
          actions.push_back({br, /*always_true=*/false});
          continue;
        }
      }
    }

    return actions;
  } catch (const smt::Exception&) {
    return {};
  }
}

}  // namespace karyo
