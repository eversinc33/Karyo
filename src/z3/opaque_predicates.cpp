#include "z3_internal.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/z3_engine.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <z3++.h>

#include <algorithm>
#include <vector>

namespace karyo {

using namespace z3_detail;

std::vector<OpaqueBranchDecision> Z3Engine::find_opaque_predicates(const llvm::Module& mod, Arch arch,
                                                                   const OverlayMap* overlay, uint32_t timeout_ms,
                                                                   uint32_t max_loop_iters) {
  const llvm::Function* F = find_main_func(mod);
  if (!F) return {};

  try {
    llvm::DominatorTree DT(*const_cast<llvm::Function*>(F));
    const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(*F, arch);

    z3::context ctx;
    z3::params p(ctx);
    p.set("timeout", std::min<uint32_t>(timeout_ms, 250u));

    ConeOfInfluenceBuilder coi(ctx, *F, arch, DT, target_writes, overlay, max_loop_iters);
    std::vector<OpaqueBranchDecision> actions;

    for (const auto& BB : *F) {
      if (!DT.isReachableFromEntry(&BB)) continue;
      const auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
      if (!br || !br->isConditional()) continue;
      if (llvm::isa<llvm::ConstantInt>(br->getCondition())) continue;

      ConeSliceResult slice = coi.slice_value_at(BB, br->getCondition(), /*resolve_guarded_const_loads=*/false);
      if (slice.saw_poison || slice.timed_out) continue;

      z3::expr cond = (slice.value == ctx.bv_val(1, 1)).simplify();

      // Verify dominating guards themselves are satisfiable (skip dead blocks)
      if (!slice.reach.is_true()) {
        z3::solver s_reach(ctx);
        s_reach.set(p);
        s_reach.add(slice.reach);
        if (s_reach.check() != z3::sat) continue;
      }

      // Refuse to fold if UB (div/rem/shift/poison flags) is reachable in the condition cone under `reach`
      if (!slice.ub.is_false()) {
        z3::solver s_ub(ctx);
        s_ub.set(p);
        s_ub.add(slice.reach && slice.ub);
        if (s_ub.check() != z3::unsat) continue;
      }

      // Check if `cond == false` is UNSAT under `reach` -> AlwaysTrue!
      {
        z3::solver s_false(ctx);
        s_false.set(p);
        s_false.add(slice.reach && !cond);
        if (s_false.check() == z3::unsat) {
          actions.push_back({br, /*always_true=*/true});
          continue;
        }
      }

      // Check if `cond == true` is UNSAT under `reach` -> AlwaysFalse!
      {
        z3::solver s_true(ctx);
        s_true.set(p);
        s_true.add(slice.reach && cond);
        if (s_true.check() == z3::unsat) {
          actions.push_back({br, /*always_true=*/false});
          continue;
        }
      }
    }

    return actions;
  } catch (const z3::exception&) {
    return {};
  }
}

}  // namespace karyo
