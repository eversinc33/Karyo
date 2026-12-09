#include "z3_internal.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/z3_engine.hpp>
#include <karyo/z3_ir_eval.hpp>

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <z3++.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo {

using namespace z3_detail;

namespace {

std::vector<EnumeratedIndirectSite> enumerate_indirect_targets_for_func(const llvm::Function& F, Arch arch,
                                                                        const OverlayMap* overlay, uint32_t max_targets,
                                                                        uint32_t timeout_ms, uint32_t max_loop_iters) {
  std::vector<const llvm::CallInst*> all_sites;
  for (const auto& BB : F) {
    for (const auto& I : BB) {
      auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
      if (!ci || !ci->getCalledFunction() || ci->getCalledFunction()->getName() != intrinsics::kJumpIndirect ||
          ci->arg_size() < 1) {
        continue;
      }
      all_sites.push_back(ci);
    }
  }
  if (all_sites.empty()) return {};

  const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch);
  FiniteDomainOptions fd_opts;
  fd_opts.strict_01 = true;
  fd_opts.max_leaves = 14;
  fd_opts.max_targets = max_targets;
  fd_opts.max_depth = 12;
  fd_opts.reject_undef_poison_freeze = true;
  fd_opts.overlay = overlay;
  fd_opts.may_alias_target_write = [&target_writes](VA pva, uint64_t bytes) {
    return target_writes.may_alias_any(pva, bytes);
  };

  auto extract_site_insn_va = [](const llvm::CallInst* ci) -> VA {
    if (ci->arg_size() >= 2) {
      if (auto* va_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(1))) {
        return static_cast<VA>(va_ci->getZExtValue());
      }
    }
    return 0;
  };

  std::unordered_map<const llvm::CallInst*, IndirectTargetSet> static_results;
  std::unordered_set<const llvm::CallInst*> statically_complete_sites;
  for (const llvm::CallInst* ci : all_sites) {
    VA insn_va = extract_site_insn_va(ci);

    FiniteTargets ft = collect_finite_targets(ci->getArgOperand(0), fd_opts);
    bool complete = ft.is_proven();
    std::vector<VA> ir_targets;
    ir_targets.reserve(ft.values.size());
    for (const llvm::APInt& ap : ft.values) {
      if (ap.getActiveBits() <= 64) {
        ir_targets.push_back(static_cast<VA>(ap.getZExtValue()));
      } else {
        complete = false;
      }
    }
    if (!ir_targets.empty()) {
      std::sort(ir_targets.begin(), ir_targets.end());
      ir_targets.erase(std::unique(ir_targets.begin(), ir_targets.end()), ir_targets.end());
      if (ir_targets.size() <= max_targets) {
        IndirectTargetSet tset;
        tset.insn_va = insn_va;
        tset.block_name = ci->getParent()->getName().str();
        tset.targets = std::move(ir_targets);
        tset.complete = complete;
        if (complete) statically_complete_sites.insert(ci);
        static_results.emplace(ci, std::move(tset));
      }
    }
  }

  // If every `@karyo.jump_indirect` call site in F is already completely resolved via static IR, return directly.
  if (statically_complete_sites.size() == all_sites.size()) {
    std::vector<EnumeratedIndirectSite> out;
    out.reserve(all_sites.size());
    for (const llvm::CallInst* ci : all_sites) {
      out.push_back({ci, std::move(static_results.at(ci))});
    }
    return out;
  }

  bool sym_complete_base = false;
  std::unordered_map<const llvm::CallInst*, IndirectTargetSet> z3_results;
  try {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max<uint32_t>(1u, timeout_ms));
    z3::context ctx;
    Z3Translator translator(ctx, arch, overlay);
    SymFunctionResult sym = translator.translate(F, max_loop_iters, /*arg_keys=*/nullptr, deadline);

    sym_complete_base = sym.sound && !sym.timed_out;
    if (sym_complete_base && !sym.truncated.is_false()) {
      uint32_t rem_ms = remaining_budget_ms(deadline);
      if (rem_ms == 0) {
        sym_complete_base = false;
      } else {
        z3::solver trunc_s(ctx);
        z3::params tp(ctx);
        tp.set("timeout", rem_ms);
        trunc_s.set(tp);
        translator.add_init_constraints(trunc_s);
        trunc_s.add(sym.truncated);
        if (trunc_s.check() != z3::unsat) {
          sym_complete_base = false;
        }
      }
    }
    if (sym_complete_base && !sym.ub_triggered.is_false()) {
      uint32_t rem_ms = remaining_budget_ms(deadline);
      if (rem_ms == 0) {
        sym_complete_base = false;
      } else {
        z3::solver ub_s(ctx);
        z3::params up(ctx);
        up.set("timeout", rem_ms);
        ub_s.set(up);
        translator.add_init_constraints(ub_s);
        ub_s.add(sym.ub_triggered);
        if (ub_s.check() != z3::unsat) {
          sym_complete_base = false;
        }
      }
    }

    // Merge loop-unrolled IndirectJumpSites by exact CallInst identity and enforce a single shared
    // wall-clock budget (`timeout_ms`) across translation, side-condition checks, and all sites.
    if (!sym.timed_out) {
      for (const auto& site : sym.indirect_jumps) {
        if (!site.call || statically_complete_sites.contains(site.call)) continue;
        auto [it, inserted] = z3_results.try_emplace(site.call);
        IndirectTargetSet& tset = it->second;
        if (inserted) {
          tset.insn_va = site.insn_va;
          tset.block_name = site.block_name;
          tset.complete = sym_complete_base;
        }

        if (remaining_budget_ms(deadline) == 0) {
          tset.complete = false;
          continue;
        }

        z3::solver solver(ctx);
        translator.add_init_constraints(solver);
        solver.add(site.reach);
        for (VA existing : tset.targets) {
          solver.add(site.target != ctx.bv_val(existing, site.target.get_sort().bv_size()));
        }

        bool site_exhausted = false;
        for (uint32_t k = static_cast<uint32_t>(tset.targets.size()); k <= max_targets; ++k) {
          uint32_t rem_ms = remaining_budget_ms(deadline);
          if (rem_ms == 0) break;
          z3::params p(ctx);
          p.set("timeout", rem_ms);
          solver.set(p);

          auto res = solver.check();
          if (res == z3::unsat) {
            site_exhausted = true;
            break;
          }
          if (res != z3::sat) {
            break;
          }
          if (k == max_targets) {
            // At least one more target exists beyond max_targets.
            break;
          }
          z3::model mdl = solver.get_model();
          z3::expr tv = mdl.eval(site.target, /*model_completion=*/true);
          uint64_t val = 0;
          if (!tv.is_numeral_u64(val)) break;
          tset.targets.push_back(static_cast<VA>(val));
          solver.add(site.target != ctx.bv_val(val, site.target.get_sort().bv_size()));
        }
        if (!site_exhausted) {
          tset.complete = false;
        }

        std::sort(tset.targets.begin(), tset.targets.end());
        tset.targets.erase(std::unique(tset.targets.begin(), tset.targets.end()), tset.targets.end());
      }
    }
  } catch (const z3::exception&) {
    sym_complete_base = false;
    for (auto& [_, tset] : z3_results) {
      tset.complete = false;
    }
  }

  // Produce one authoritative IndirectTargetSet per CallInst in deterministic program order.
  std::vector<EnumeratedIndirectSite> out;
  out.reserve(all_sites.size());
  for (const llvm::CallInst* ci : all_sites) {
    if (statically_complete_sites.contains(ci)) {
      out.push_back({ci, std::move(static_results.at(ci))});
      continue;
    }
    if (auto zit = z3_results.find(ci); zit != z3_results.end()) {
      IndirectTargetSet tset = std::move(zit->second);
      if (!tset.complete) {
        if (auto sit = static_results.find(ci); sit != static_results.end()) {
          for (VA sv : sit->second.targets) {
            if (tset.targets.size() >= max_targets) break;
            if (std::find(tset.targets.begin(), tset.targets.end(), sv) == tset.targets.end()) {
              tset.targets.push_back(sv);
            }
          }
          std::sort(tset.targets.begin(), tset.targets.end());
          tset.targets.erase(std::unique(tset.targets.begin(), tset.targets.end()), tset.targets.end());
        }
      }
      out.push_back({ci, std::move(tset)});
      continue;
    }
    if (!sym_complete_base) {
      if (auto sit = static_results.find(ci); sit != static_results.end()) {
        out.push_back({ci, std::move(sit->second)});
      } else {
        IndirectTargetSet tset;
        tset.insn_va = extract_site_insn_va(ci);
        tset.block_name = ci->getParent()->getName().str();
        tset.complete = false;
        out.push_back({ci, std::move(tset)});
      }
    }
  }

  return out;
}

}  // namespace

std::vector<EnumeratedIndirectSite> Z3Engine::enumerate_indirect_sites(const llvm::Module& mod, Arch arch,
                                                                       const OverlayMap* overlay, uint32_t max_targets,
                                                                       uint32_t timeout_ms, uint32_t max_loop_iters) {
  const llvm::Function* F = find_main_func(mod);
  if (!F) return {};
  try {
    return enumerate_indirect_targets_for_func(*F, arch, overlay, max_targets, timeout_ms, max_loop_iters);
  } catch (const z3::exception&) {
    return {};
  }
}

std::vector<IndirectTargetSet> Z3Engine::enumerate_indirect_targets(const LiftedModule& mod, const OverlayMap* overlay,
                                                                    uint32_t max_targets, uint32_t timeout_ms,
                                                                    uint32_t max_loop_iters) {
  auto sites = enumerate_indirect_sites(mod.module(), mod.arch(), overlay, max_targets, timeout_ms, max_loop_iters);
  std::vector<IndirectTargetSet> out;
  out.reserve(sites.size());
  for (auto& site : sites) {
    out.push_back(std::move(site.target_set));
  }
  return out;
}

}  // namespace karyo
