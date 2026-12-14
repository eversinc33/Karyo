#include "smt_internal.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/smt_ir_eval.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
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

bool SmtEngine::prove_pure_return_constant(const llvm::Module& mod, const llvm::Function& fn, uint64_t candidate,
                                           const std::vector<std::vector<uint64_t>>& arg_domains, uint32_t timeout_ms) {
  if (fn.isDeclaration() || fn.size() != 1) return false;
  const llvm::BasicBlock& bb = fn.getEntryBlock();
  const auto* ret = llvm::dyn_cast_or_null<llvm::ReturnInst>(bb.getTerminator());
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
    smt::Expr ub = ctx.bool_val(false);

    const unsigned dl_ptr_bits = mod.getDataLayout().getPointerSizeInBits(kTargetAS);
    const uint32_t eval_ptr_bits = (dl_ptr_bits == 32u || dl_ptr_bits == 64u) ? dl_ptr_bits : 64u;
    SmtIREvalContext eval_ctx{ctx, eval_ptr_bits, {}, {}, {}, {}, {}};
    eval_ctx.fresh_sym = [&](const char* prefix, unsigned bw) -> smt::Expr {
      return ctx.bv_const((std::string(prefix) + "_" + std::to_string(sym_id++)).c_str(), bw);
    };
    eval_ctx.on_ub = [&](const smt::Expr& defined, const smt::Expr& total_res, unsigned /*bw*/) -> smt::Expr {
      ub = ub || !defined;
      return total_res;
    };
    eval_ctx.on_poison = [&](const llvm::Value*, const std::string&) { unsound = true; };
    eval_ctx.on_unsound = [&](const llvm::Value*, const std::string&) { unsound = true; };
    eval_ctx.eval_operand = [&](const llvm::Value* v) -> smt::Expr {
      if (auto it = env.find(v); it != env.end()) return it->second;
      SmtEvalResult pv = smt_eval_pure_value(v, eval_ctx);
      if (pv.ok()) return *pv.expr;
      unsound = true;
      return ctx.bv_val(0, 1);
    };

    for (const llvm::Instruction& I : bb) {
      if (&I == ret) break;
      if (const auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        if (is_overflow_intrinsic(intr->getIntrinsicID())) continue;
      }
      SmtEvalResult res = smt_eval_pure_instruction(&I, eval_ctx);
      if (unsound || !res.ok()) return false;
      env.insert_or_assign(&I, std::move(*res.expr));
    }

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
