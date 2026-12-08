#include "z3_internal.hpp"
#include "../passes/pass_utils.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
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

struct EnumeratedIndirectSite {
  const llvm::CallInst* call = nullptr;
  IndirectTargetSet target_set;
};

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

  const passes::TargetWriteSummary target_writes = passes::TargetWriteSummary::collect(F, arch);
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

  std::unordered_map<const llvm::CallInst*, IndirectTargetSet> static_results;
  std::unordered_set<const llvm::CallInst*> statically_complete_sites;
  for (const llvm::CallInst* ci : all_sites) {
    VA insn_va = 0;
    if (ci->arg_size() >= 2) {
      if (auto* va_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(1))) {
        insn_va = static_cast<VA>(va_ci->getZExtValue());
      }
    }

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
    z3::context ctx;
    Z3Translator translator(ctx, arch, overlay);
    SymFunctionResult sym = translator.translate(F, max_loop_iters);

    sym_complete_base = sym.sound;
    if (sym_complete_base && !sym.truncated.is_false()) {
      z3::solver trunc_s(ctx);
      z3::params tp(ctx);
      tp.set("timeout", std::max<uint32_t>(1u, timeout_ms));
      trunc_s.set(tp);
      translator.add_init_constraints(trunc_s);
      trunc_s.add(sym.truncated);
      if (trunc_s.check() != z3::unsat) {
        sym_complete_base = false;
      }
    }
    if (sym_complete_base && !sym.ub_triggered.is_false()) {
      z3::solver ub_s(ctx);
      z3::params up(ctx);
      up.set("timeout", std::max<uint32_t>(1u, timeout_ms));
      ub_s.set(up);
      translator.add_init_constraints(ub_s);
      ub_s.add(sym.ub_triggered);
      if (ub_s.check() != z3::unsat) {
        sym_complete_base = false;
      }
    }

    // Merge loop-unrolled IndirectJumpSites by exact CallInst identity and enforce a total
    // wall-clock budget (`timeout_ms`) across the target enumeration loop.
    for (const auto& site : sym.indirect_jumps) {
      if (!site.call || statically_complete_sites.contains(site.call)) continue;
      auto [it, inserted] = z3_results.try_emplace(site.call);
      IndirectTargetSet& tset = it->second;
      if (inserted) {
        tset.insn_va = site.insn_va;
        tset.block_name = site.block_name;
        tset.complete = sym_complete_base;
      }

      auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
      z3::solver solver(ctx);
      translator.add_init_constraints(solver);
      solver.add(site.reach);
      for (VA existing : tset.targets) {
        solver.add(site.target != ctx.bv_val(existing, site.target.get_sort().bv_size()));
      }

      bool site_exhausted = false;
      for (uint32_t k = static_cast<uint32_t>(tset.targets.size()); k <= max_targets; ++k) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        auto rem_ms =
            static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        z3::params p(ctx);
        p.set("timeout", std::max<uint32_t>(1u, rem_ms));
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
      }
    }
  }

  return out;
}

}  // namespace

std::vector<IndirectTargetSet> Z3Engine::enumerate_indirect_targets(const LiftedModule& mod, const OverlayMap* overlay,
                                                                    uint32_t max_targets, uint32_t timeout_ms,
                                                                    uint32_t max_loop_iters) {
  std::vector<IndirectTargetSet> out;
  const llvm::Function* F = find_main_func(mod.module());
  if (!F) return out;

  try {
    auto sites = enumerate_indirect_targets_for_func(*F, mod.arch(), overlay, max_targets, timeout_ms, max_loop_iters);
    out.reserve(sites.size());
    for (auto& site : sites) {
      out.push_back(std::move(site.target_set));
    }
  } catch (const z3::exception&) {
    out.clear();
  }
  return out;
}

uint32_t Z3Engine::resolve_in_module_indirect_branches(llvm::Module& mod, Arch arch, const OverlayMap* overlay,
                                                       uint32_t max_targets, uint32_t timeout_ms) {
  llvm::Function* F = find_main_func_mut(mod);
  if (!F) return 0;

  std::vector<EnumeratedIndirectSite> sites;
  try {
    sites = enumerate_indirect_targets_for_func(*F, arch, overlay, max_targets, timeout_ms, /*max_loop_iters=*/4);
  } catch (const z3::exception&) {
    return 0;
  }
  if (sites.empty()) return 0;

  // Map `bb_<hex>` -> BasicBlock*
  std::unordered_map<VA, llvm::BasicBlock*> va_blocks;
  for (auto& BB : *F) {
    llvm::StringRef nm = BB.getName();
    if (nm.starts_with("bb_")) {  // KARYO-ALLOW: Karyo lifted block name prefix
      uint64_t bva = 0;
      if (!nm.drop_front(3).getAsInteger(16, bva)) {
        va_blocks[static_cast<VA>(bva)] = &BB;
      }
    }
  }

  // Collect all planned rewrites before mutating `F` so block creation never invalidates iterators.
  struct PlannedRewrite {
    llvm::CallInst* jmp_call = nullptr;
    llvm::BasicBlock* bb = nullptr;
    std::vector<std::pair<VA, llvm::BasicBlock*>> matched;
  };
  std::vector<PlannedRewrite> plan;
  std::unordered_set<llvm::BasicBlock*> planned_bbs;

  for (const auto& site : sites) {
    const auto& tset = site.target_set;
    if (!tset.complete || tset.targets.empty()) continue;

    auto* jmp_call = const_cast<llvm::CallInst*>(site.call);
    if (!jmp_call || jmp_call->arg_size() < 1) continue;
    llvm::BasicBlock* bb = jmp_call->getParent();
    if (!bb || planned_bbs.contains(bb)) continue;

    llvm::Value* target_val = jmp_call->getArgOperand(0);
    if (!llvm::isa<llvm::IntegerType>(target_val->getType())) continue;

    std::vector<std::pair<VA, llvm::BasicBlock*>> matched;
    matched.reserve(tset.targets.size());
    bool all_matched = true;
    for (VA t : tset.targets) {
      auto it = va_blocks.find(t);
      if (it == va_blocks.end() || it->second == &F->getEntryBlock()) {
        all_matched = false;
        break;
      }
      matched.emplace_back(t, it->second);
    }
    if (!all_matched) continue;

    planned_bbs.insert(bb);
    plan.push_back({jmp_call, bb, std::move(matched)});
  }

  uint32_t resolved = 0;
  for (const auto& rw : plan) {
    llvm::BasicBlock* bb = rw.bb;
    llvm::CallInst* jmp_call = rw.jmp_call;
    llvm::Value* target_val = jmp_call->getArgOperand(0);
    auto* int_ty = llvm::cast<llvm::IntegerType>(target_val->getType());

    // Always use a dedicated unreachable default arm rather than redirecting unlisted values
    // to an arbitrary old successor.
    llvm::BasicBlock* def_dest = llvm::BasicBlock::Create(F->getContext(), bb->getName() + ".ind_default", F);
    {
      llvm::IRBuilder<> db(def_dest);
      db.CreateUnreachable();
    }

    std::set<llvm::BasicBlock*> matched_bbs;
    for (const auto& [_, dest_bb] : rw.matched) {
      matched_bbs.insert(dest_bb);
    }

    bool need_dom = false;
    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        if (phi.getBasicBlockIndex(bb) < 0 && dest_bb != bb) {
          need_dom = true;
          break;
        }
      }
      if (need_dom) break;
    }
    std::optional<llvm::DominatorTree> DT;
    if (need_dom) DT.emplace(*F);

    std::unordered_map<llvm::PHINode*, llvm::Value*> saved_incoming;
    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        int idx = phi.getBasicBlockIndex(bb);
        if (idx >= 0) {
          saved_incoming[&phi] = phi.getIncomingValue(static_cast<unsigned>(idx));
        } else if (dest_bb == bb) {
          saved_incoming[&phi] = &phi;
        } else {
          llvm::Value* unique_val = nullptr;
          bool ambiguous = false;
          for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
            llvm::Value* iv = phi.getIncomingValue(k);
            if (llvm::isa<llvm::UndefValue>(iv)) continue;
            if (!unique_val) {
              unique_val = iv;
            } else if (unique_val != iv) {
              ambiguous = true;
              break;
            }
          }
          bool dom_ok = unique_val && !ambiguous &&
                        (llvm::isa<llvm::Constant>(unique_val) || llvm::isa<llvm::Argument>(unique_val) ||
                         (DT && DT->dominates(unique_val, jmp_call)));
          saved_incoming[&phi] = dom_ok ? unique_val : llvm::UndefValue::get(phi.getType());
        }
      }
    }

    if (auto* term = bb->getTerminator()) {
      std::set<llvm::BasicBlock*> old_succs;
      for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
        llvm::BasicBlock* succ = term->getSuccessor(s);
        if (!matched_bbs.contains(succ)) old_succs.insert(succ);
      }
      for (llvm::BasicBlock* os : old_succs) {
        os->removePredecessor(bb);
      }
    }

    // Erase all instructions after `jmp_call` (up to & including the old terminator), then `jmp_call`.
    std::vector<llvm::Instruction*> to_erase;
    for (auto it = std::next(jmp_call->getIterator()); it != bb->end(); ++it) {
      to_erase.push_back(&*it);
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->dropAllReferences();
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->eraseFromParent();
    }
    jmp_call->eraseFromParent();

    llvm::IRBuilder<> B(bb);
    auto* sw = B.CreateSwitch(target_val, def_dest, static_cast<unsigned>(rw.matched.size()));
    for (const auto& [tva, dest_bb] : rw.matched) {
      sw->addCase(llvm::ConstantInt::get(int_ty, tva), dest_bb);
    }

    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        if (phi.getBasicBlockIndex(bb) < 0) {
          llvm::Value* v = saved_incoming.count(&phi) ? saved_incoming[&phi] : llvm::UndefValue::get(phi.getType());
          phi.addIncoming(v, bb);
        }
      }
    }

    ++resolved;
  }
  return resolved;
}

}  // namespace karyo
