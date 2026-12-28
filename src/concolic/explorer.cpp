#include "eval_lift.hpp"
#include "eval_walk.hpp"
#include "post_opt.hpp"
#include "site_probe.hpp"
#include "state.hpp"

#include <karyo/concolic_explorer.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <algorithm>
#include <atomic>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::concolic {

namespace {

bool run_llvm_pipeline(llvm::Module& m, const char* pipeline) {
  llvm::PassBuilder pb;
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);
  llvm::ModulePassManager mpm;
  if (auto err = pb.parsePassPipeline(mpm, pipeline)) {
    llvm::consumeError(std::move(err));
    return false;
  }
  mpm.run(m, mam);
  return true;
}

void run_fast_clone_opt(llvm::Module& m, Arch arch, const OverlayMap& overlay, bool allow_alloca_fwd) {
  if (allow_alloca_fwd) {
    passes::forward_alloca_loads(m);
    passes::eliminate_dead_alloca_stores(m);
  }
  passes::fold_overlay_constants(m, arch, overlay);

  constexpr const char* kFastClonePasses =
      "function(simplifycfg,sroa,early-cse,instcombine<max-iterations=8;no-verify-fixpoint>,adce,sroa,sccp,gvn,"
      "correlated-propagation,simplifycfg)";
  if (!run_llvm_pipeline(m, kFastClonePasses)) {
    llvm::PassBuilder pb;
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O1).run(m, mam);
  }

  if (passes::fold_overlay_constants(m, arch, overlay) > 0) {
    constexpr const char* kPostFoldPasses =
        "function(sccp,instcombine<max-iterations=8;no-verify-fixpoint>,simplifycfg)";
    run_llvm_pipeline(m, kPostFoldPasses);
  }
}

bool has_const_overlay_region(const OverlayMap& overlay) {
  for (const OverlayRegion& r : overlay.regions()) {
    if (r.mutability == MemoryMutability::Constant && !r.data.empty()) return true;
  }
  return false;
}

bool has_as1_int_load(const llvm::Function& F) {
  for (const llvm::BasicBlock& bb : F) {
    for (const llvm::Instruction& inst : bb) {
      const auto* li = llvm::dyn_cast<llvm::LoadInst>(&inst);
      if (!li || li->isVolatile() || li->isAtomic() || li->getPointerAddressSpace() != kTargetAS) continue;
      const auto* ity = llvm::dyn_cast<llvm::IntegerType>(li->getType());
      if (!ity) continue;
      const unsigned bw = ity->getBitWidth();
      if (bw == 8 || bw == 16 || bw == 32 || bw == 64) return true;
    }
  }
  return false;
}

bool collect_open_site_demand_loads(const llvm::Function& cfn, llvm::DenseSet<const llvm::LoadInst*>& out_loads) {
  out_loads.clear();
  llvm::SmallVector<const llvm::Value*, 64> wl;
  llvm::DenseSet<const llvm::Value*> seen;
  llvm::DenseSet<const llvm::AllocaInst*> seen_allocas;

  auto push_val = [&](const llvm::Value* v) {
    if (v && seen.insert(v).second) wl.push_back(v);
  };

  bool found_site = false;
  for (const llvm::BasicBlock& bb : cfn) {
    for (const llvm::Instruction& inst : bb) {
      const auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!call) continue;
      const bool is_ji = call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect;
      const bool is_ind_tail = !call->getCalledFunction() && is_ret_like_tail(call);
      if (!is_ji && !is_ind_tail) continue;
      found_site = true;
      if (is_ji && call->arg_size() >= 1) {
        push_val(call->getArgOperand(0));
      } else if (is_ind_tail) {
        push_val(call->getCalledOperand());
      }
      if (auto rsp_b = call->getOperandBundle(intrinsics::kBundleSiteRsp)) {
        for (const llvm::Use& u : rsp_b->Inputs)
          push_val(u.get());
      }
      if (auto regs_b = call->getOperandBundle(intrinsics::kBundleSiteRegs)) {
        for (size_t i = 1; i < regs_b->Inputs.size(); i += 2)
          push_val(regs_b->Inputs[i].get());
      }
      if (auto mem_b = call->getOperandBundle(intrinsics::kBundleSiteMem)) {
        for (size_t i = 2; i < mem_b->Inputs.size(); i += 3)
          push_val(mem_b->Inputs[i].get());
      }
    }
  }
  if (!found_site) return true;

  while (!wl.empty()) {
    const llvm::Value* v = wl.pop_back_val();
    if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
      if (li->getPointerAddressSpace() == kTargetAS) {
        out_loads.insert(li);
      } else if (li->getPointerAddressSpace() == 0) {
        const llvm::Value* base = llvm::getUnderlyingObject(li->getPointerOperand(), 32);
        const auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(base);
        if (!ai) return false;
        if (seen_allocas.insert(ai).second) {
          llvm::SmallVector<const llvm::Value*, 32> ptr_wl;
          llvm::DenseSet<const llvm::Value*> ptr_seen;
          ptr_wl.push_back(ai);
          ptr_seen.insert(ai);
          while (!ptr_wl.empty()) {
            const llvm::Value* p = ptr_wl.pop_back_val();
            for (const llvm::User* u : p->users()) {
              if (llvm::isa<llvm::LoadInst>(u) || llvm::isa<llvm::LifetimeIntrinsic>(u) ||
                  llvm::isa<llvm::DbgInfoIntrinsic>(u)) {
                continue;
              }
              if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(u)) {
                if (st->getPointerOperand() == p) {
                  push_val(st->getValueOperand());
                  push_val(st->getPointerOperand());
                } else {
                  return false;
                }
              } else if (const auto* ms = llvm::dyn_cast<llvm::MemSetInst>(u)) {
                if (ms->getDest() == p) {
                  push_val(ms->getValue());
                  push_val(ms->getLength());
                } else {
                  return false;
                }
              } else if (llvm::isa<llvm::GetElementPtrInst>(u) || llvm::isa<llvm::BitCastOperator>(u) ||
                         llvm::isa<llvm::AddrSpaceCastOperator>(u) || llvm::isa<llvm::PHINode>(u) ||
                         llvm::isa<llvm::SelectInst>(u)) {
                if (ptr_seen.insert(u).second) ptr_wl.push_back(u);
              } else {
                return false;
              }
            }
          }
        }
      }
      push_val(li->getPointerOperand());
      continue;
    }
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      for (const llvm::Value* op : inst->operands())
        push_val(op);
      continue;
    }
    if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      for (const llvm::Value* op : ce->operands())
        push_val(op);
    }
  }
  return true;
}

void run_lut_clone_opt(llvm::Module& m, llvm::Function& cfn, Arch arch, const OverlayMap& overlay,
                       bool allow_alloca_fwd) {
  if (allow_alloca_fwd) {
    passes::forward_alloca_loads(m);
    passes::eliminate_dead_alloca_stores(m);
  }
  passes::fold_overlay_constants(m, arch, overlay);
  run_llvm_pipeline(m, "function(sroa,early-cse,instsimplify,dse,adce,simplifycfg)");
  if (cfn.size() <= 512 && passes::scalarize_small_byte_allocas(m) > 0) {
    passes::fold_overlay_constants(m, arch, overlay);
    run_llvm_pipeline(m, "function(sroa,early-cse,instsimplify,dse,adce,simplifycfg)");
  }
  passes::simplify_mba(m);
  passes::fold_overlay_constants(m, arch, overlay);

  auto run_scoped_fold_luts = [&]() -> uint32_t {
    llvm::DenseSet<const llvm::LoadInst*> demand_loads;
    const bool scoped = collect_open_site_demand_loads(cfn, demand_loads);
    if (scoped && demand_loads.empty()) return 0;
    return passes::fold_luts(m, arch, &overlay, 65536, scoped ? &demand_loads : nullptr);
  };

  // `passes::fold_luts` already runs an internal fixpoint loop; run one pre-GVN pass to fold raw
  // table lookups before GVN/InstCombine can sink addresses into PHIs, then up to two post-GVN
  // passes for lookups exposed by algebraic simplification.
  if (run_scoped_fold_luts() > 0) {
    run_llvm_pipeline(m, "function(early-cse,instsimplify,dse,adce,simplifycfg)");
    passes::simplify_mba(m);
    passes::fold_overlay_constants(m, arch, overlay);
  }

  run_llvm_pipeline(m,
                    "function(early-cse,dse,adce,instcombine<max-iterations=8;no-verify-fixpoint>,sccp,gvn,"
                    "correlated-propagation,simplifycfg)");
  passes::simplify_mba(m);
  passes::propagate_branch_conditions(m);
  passes::propagate_finite_sets(m);
  passes::fold_overlay_constants(m, arch, overlay);

  for (int round = 0; round < 2; ++round) {
    const uint32_t folded = run_scoped_fold_luts();
    const uint32_t folded_ov = passes::fold_overlay_constants(m, arch, overlay);
    if (folded == 0 && folded_ov == 0) break;
    run_llvm_pipeline(m,
                      "function(early-cse,dse,adce,instcombine<max-iterations=8;no-verify-fixpoint>,sccp,gvn,"
                      "simplifycfg)");
  }
}

bool anchor_dynamic_store_arenas_in_clone(llvm::Module& cloned, llvm::Function& cfn, Arch arch,
                                          const std::vector<MemoryArenaSpec>& arenas, int stack_alloca_idx) {
  bool has_non_stack_arena = false;
  for (size_t i = 0; i < arenas.size(); ++i) {
    if (static_cast<int>(i) != stack_alloca_idx && arenas[i].size > 0) {
      has_non_stack_arena = true;
      break;
    }
  }
  if (!has_non_stack_arena) return false;

  const llvm::DataLayout& dl = cloned.getDataLayout();
  bool anchor_all_non_stack = false;
  std::vector<uint8_t> anchor_arena(arenas.size(), 0);

  auto mark_as1_write = [&](const llvm::Value* ptr, std::optional<uint64_t> access_bytes) {
    if (anchor_all_non_stack) return;
    auto opt_va = ptr ? ir::extract_const_target_va(ptr, dl, arch) : std::nullopt;
    if (!opt_va || !access_bytes || *access_bytes == 0) {
      anchor_all_non_stack = true;
      return;
    }
    const VA va = ir::mask_va(*opt_va, arch);
    const uint64_t len = *access_bytes;
    if (std::numeric_limits<VA>::max() - va < len || (arch == Arch::X86 && va + len > (uint64_t{1} << 32))) {
      anchor_all_non_stack = true;
      return;
    }
    const VA w_hi = va + len;
    for (size_t i = 0; i < arenas.size(); ++i) {
      if (static_cast<int>(i) == stack_alloca_idx || arenas[i].size == 0) continue;
      const VA a_lo = ir::mask_va(arenas[i].base_va, arch);
      const uint64_t a_sz = arenas[i].size;
      if (std::numeric_limits<VA>::max() - a_lo < a_sz || (arch == Arch::X86 && a_lo + a_sz > (uint64_t{1} << 32))) {
        anchor_arena[i] = 1;
        continue;
      }
      const VA a_hi = a_lo + a_sz;
      if (va < a_hi && a_lo < w_hi) {
        anchor_arena[i] = 1;
      }
    }
  };

  auto type_store_bytes = [&](llvm::Type* ty) -> std::optional<uint64_t> {
    const llvm::TypeSize tsz = dl.getTypeStoreSize(ty);
    if (tsz.isScalable() || tsz.getFixedValue() == 0) return std::nullopt;
    return tsz.getFixedValue();
  };

  for (const llvm::BasicBlock& bb : cfn) {
    for (const llvm::Instruction& inst : bb) {
      if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        if (st->getPointerAddressSpace() == kTargetAS) {
          mark_as1_write(st->getPointerOperand(), type_store_bytes(st->getValueOperand()->getType()));
        }
      } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
        if (rmw->getPointerAddressSpace() == kTargetAS) {
          mark_as1_write(rmw->getPointerOperand(), type_store_bytes(rmw->getValOperand()->getType()));
        }
      } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&inst)) {
        if (cx->getPointerAddressSpace() == kTargetAS) {
          mark_as1_write(cx->getPointerOperand(), type_store_bytes(cx->getNewValOperand()->getType()));
        }
      } else if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(&inst)) {
        if (mi->getDestAddressSpace() == kTargetAS) {
          std::optional<uint64_t> len_opt;
          if (const auto* lci = llvm::dyn_cast<llvm::ConstantInt>(mi->getLength());
              lci && lci->getBitWidth() <= 64 && lci->getZExtValue() > 0) {
            len_opt = lci->getZExtValue();
          }
          mark_as1_write(mi->getRawDest(), len_opt);
        }
      } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
        if (llvm::isa<llvm::DbgInfoIntrinsic>(cb) || llvm::isa<llvm::LifetimeIntrinsic>(cb)) continue;
        if (cb->doesNotAccessMemory() || cb->onlyReadsMemory() || cb->onlyAccessesInaccessibleMemory()) continue;
        if (const llvm::Function* cal = cb->getCalledFunction()) {
          const llvm::StringRef name = cal->getName();
          if (name == intrinsics::kJumpIndirect || name == intrinsics::kEntryReg ||
              name.starts_with(intrinsics::kClobberRegPrefix) || name == intrinsics::kClobberRange ||
              name == intrinsics::kUnexplored || name == intrinsics::kFastFail || name == intrinsics::kSymKeepArena ||
              name == intrinsics::kSymKeepCloneArena || name == intrinsics::kX86Cpuid ||
              name == intrinsics::kX86Rdtsc || name == intrinsics::kX86Rdtscp) {
            continue;
          }
        }
        anchor_all_non_stack = true;
      }
      if (anchor_all_non_stack) break;
    }
    if (anchor_all_non_stack) break;
  }

  bool any_marked = anchor_all_non_stack;
  if (!any_marked) {
    for (uint8_t m : anchor_arena) {
      if (m) {
        any_marked = true;
        break;
      }
    }
  }
  if (!any_marked) return false;

  bool anchored_any = false;
  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned.getContext()),
                                          {llvm::PointerType::get(cloned.getContext(), 0)}, false);
  auto keep_fn = cloned.getOrInsertFunction(intrinsics::kSymKeepCloneArena, keep_ty);
  for (llvm::Instruction& inst : cfn.getEntryBlock()) {
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (!ai) continue;
    for (size_t i = 0; i < arenas.size(); ++i) {
      if (static_cast<int>(i) == stack_alloca_idx || arenas[i].size == 0) continue;
      if (!anchor_all_non_stack && !anchor_arena[i]) continue;
      const std::string aname =
          arenas[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(arenas[i].name);
      if (ai->getName() == aname) {
        llvm::IRBuilder<> kb(ai->getNextNode());
        kb.CreateCall(keep_fn, {ai});
        anchored_any = true;
        break;
      }
    }
  }
  return anchored_any;
}

std::string resolve_compact_reg_name(const EvalRegLayout& layout, uint64_t compact_off) {
  for (const auto& cr : layout.compact_regs()) {
    if (cr.compact_off == compact_off) return cr.name;
  }
  for (const auto& cr : layout.compact_regs()) {
    if (compact_off >= cr.compact_off && compact_off < cr.compact_off + cr.size) return cr.name;
  }
  std::ostringstream oss;
  oss << "reg_0x" << std::hex << compact_off;
  return oss.str();
}

ConcolicWalkProfile build_walk_profile(const EvalWalk& walk, const EvalWalkEnv& env, const ConcolicReport& rep,
                                       const std::vector<uint8_t>& reachable, bool hit_refine_block_cap) {
  ConcolicWalkProfile profile;

  std::unordered_set<VA> unknown_vas;
  std::unordered_set<std::string> unknown_syms;
  for (const UnknownApiDiagnostic& diag : rep.unknown_apis) {
    if (diag.synth_va != 0) unknown_vas.insert(diag.synth_va);
    if (diag.iat_va != 0) unknown_vas.insert(diag.iat_va);
    if (!diag.name.empty()) {
      unknown_syms.insert(diag.name);
      unknown_syms.insert(intrinsics::kSymIatPrefix.str() + diag.name);
      if (!diag.dll.empty()) {
        unknown_syms.insert(diag.dll + "!" + diag.name);
      }
    }
  }

  struct LoopHeaderAgg {
    uint32_t revisit_count = 0;
    std::set<std::string> widened_regs;
    std::unordered_set<uint64_t> widened_mem_slots;
  };

  std::unordered_map<VA, WalkHotVa> hot_by_va;
  std::unordered_map<VA, LoopHeaderAgg> loop_by_va;
  std::map<std::pair<VA, std::string>, WalkExternalCallSummary> call_by_key;

  for (const WalkNode& n : walk.nodes()) {
    if (n.dead || n.id >= reachable.size() || !reachable[n.id] || walk.is_pending(n.id)) continue;
    ++profile.total_live_nodes;

    auto& hv = hot_by_va[n.addr];
    hv.va = n.addr;
    ++hv.node_count;
    hv.total_revisits += n.revisit_count;
    hv.max_splits = std::max(hv.max_splits, n.key.base.split_id);
    hv.is_loop_header = hv.is_loop_header || n.is_loop_header;

    if (n.is_loop_header) {
      ++profile.loop_header_count;
      auto& la = loop_by_va[n.addr];
      la.revisit_count += n.revisit_count;
      for (const WalkMerge& m : n.merges) {
        if (!m.memory) {
          la.widened_regs.insert(resolve_compact_reg_name(env.layout(), m.at));
        } else {
          la.widened_mem_slots.insert(m.at);
        }
      }
    }

    if (n.call.has_value()) {
      const WalkCall& wc = *n.call;
      const auto key = std::make_pair(wc.target_va, wc.symbol);
      auto [cit, inserted] = call_by_key.try_emplace(key);
      WalkExternalCallSummary& cs = cit->second;
      if (inserted) {
        cs.target_va = wc.target_va;
        cs.symbol_name = wc.symbol;
        cs.abi_known = true;
        cs.preserves_const_overlay = true;
      }
      ++cs.call_count;
      cs.preserves_const_overlay = cs.preserves_const_overlay && (!wc.is_indirect && !wc.clobber_constant_memory);
      if ((wc.target_va != 0 && unknown_vas.contains(wc.target_va)) ||
          (!wc.symbol.empty() && unknown_syms.contains(wc.symbol))) {
        cs.abi_known = false;
      }
    }
  }

  auto pick_best_va = [&](auto metric) -> VA {
    bool found = false;
    VA best_va = 0;
    uint64_t best_val = 0;
    for (const auto& [va, hv] : hot_by_va) {
      const uint64_t val = static_cast<uint64_t>(metric(hv));
      if (!found || val > best_val || (val == best_val && va < best_va)) {
        found = true;
        best_va = va;
        best_val = val;
      }
    }
    return best_va;
  };

  if (rep.max_nodes_hits > 0) {
    profile.budget_hit = "max_nodes";
    profile.budget_hit_va = pick_best_va([](const WalkHotVa& hv) { return hv.node_count; });
  } else if (rep.revisit_cap_hits > 0) {
    profile.budget_hit = "max_node_revisits";
    profile.budget_hit_va = pick_best_va([](const WalkHotVa& hv) { return hv.total_revisits; });
  } else if (rep.split_cap_hits > 0) {
    profile.budget_hit = "max_node_splits";
    profile.budget_hit_va = pick_best_va([](const WalkHotVa& hv) { return hv.max_splits; });
  } else if (hit_refine_block_cap) {
    profile.budget_hit = "max_refine_blocks";
  }

  profile.hot_vas.reserve(hot_by_va.size());
  for (auto& [_, hv] : hot_by_va) {
    profile.hot_vas.push_back(hv);
  }
  std::sort(profile.hot_vas.begin(), profile.hot_vas.end(), [](const WalkHotVa& a, const WalkHotVa& b) {
    const uint64_t sa = static_cast<uint64_t>(a.node_count) + a.total_revisits;
    const uint64_t sb = static_cast<uint64_t>(b.node_count) + b.total_revisits;
    if (sa != sb) return sa > sb;
    return a.va < b.va;
  });
  constexpr size_t kMaxHotVas = 24;
  if (profile.hot_vas.size() > kMaxHotVas) {
    profile.hot_vas.resize(kMaxHotVas);
  }

  profile.loop_headers.reserve(loop_by_va.size());
  for (auto& [va, la] : loop_by_va) {
    WalkLoopHeaderInfo info;
    info.va = va;
    info.revisit_count = la.revisit_count;
    info.widened_regs.assign(la.widened_regs.begin(), la.widened_regs.end());
    info.widened_stack_slots = static_cast<uint32_t>(la.widened_mem_slots.size());
    profile.loop_headers.push_back(std::move(info));
  }
  std::sort(profile.loop_headers.begin(), profile.loop_headers.end(),
            [](const WalkLoopHeaderInfo& a, const WalkLoopHeaderInfo& b) {
              if (a.revisit_count != b.revisit_count) return a.revisit_count > b.revisit_count;
              return a.va < b.va;
            });

  profile.external_calls.reserve(call_by_key.size());
  for (auto& [_, cs] : call_by_key) {
    profile.external_calls.push_back(std::move(cs));
  }
  std::sort(profile.external_calls.begin(), profile.external_calls.end(),
            [](const WalkExternalCallSummary& a, const WalkExternalCallSummary& b) {
              if (a.call_count != b.call_count) return a.call_count > b.call_count;
              if (a.target_va != b.target_va) return a.target_va < b.target_va;
              return a.symbol_name < b.symbol_name;
            });

  return profile;
}

uint64_t compute_overlay_fingerprint(const OverlayMap& ov) {
  uint64_t h = kFnv1aOffset;
  h ^= ov.layer_count();
  h *= kFnv1aPrime;
  for (const auto& r : ov.regions()) {
    h ^= r.va;
    h *= kFnv1aPrime;
    h ^= r.data.size();
    h *= kFnv1aPrime;
    h ^= static_cast<uint64_t>(r.mutability);
    h *= kFnv1aPrime;
    for (uint8_t b : r.data) {
      h ^= b;
      h *= kFnv1aPrime;
    }
  }
  return h;
}

}  // namespace

/// Session owning pure-P-Code exploration (`EvalWalkEnv` + `EvalWalk`), direct-SSA lifting,
/// optional SMT/LLVM finite-domain refinement rounds, incremental `resume()`, and report assembly.
class ExplorerSession {
 public:
  using BlockCacheMap = EvalWalkEnv::BlockCacheMap;

  ExplorerSession(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh, OverlayMap overlay,
                  ConcolicOptions opts, BlockCacheMap& shared_block_cache)
      : env_(std::make_unique<EvalWalkEnv>(image, disasm, sleigh, std::move(overlay), std::move(opts),
                                           shared_block_cache)) {
    fname_ = env_->opts().func_name;
    if (fname_.empty()) {
      std::ostringstream oss;
      oss << "sub_" << std::hex << env_->opts().entry_va;
      fname_ = oss.str();
    }
    walk_ = std::make_unique<EvalWalk>(*env_);
  }

  VA entry_va() const { return env_->opts().entry_va; }
  const FuncAbiSpec& abi() const { return env_->opts().abi; }

  void rebind_host(SleighEngine& sleigh, BlockCacheMap& shared_block_cache) {
    env_->rebind_host(sleigh, shared_block_cache);
  }

  ConcolicReport run(std::shared_ptr<ConcolicSession> self_sess) {
    hit_refine_block_cap_ = false;
    walk_->clear_dirty_nodes();
    walk_->run();
    run_indirect_refinement_rounds();
    return build_report(std::move(self_sess));
  }

  ConcolicReport resume(const OverlayMap& overlay, const ConcolicResumeOptions& resume_opts,
                        std::shared_ptr<ConcolicSession> self_sess) {
    hit_refine_block_cap_ = false;
    walk_->clear_dirty_nodes();
    env_->update_for_resume(overlay, resume_opts.updated_options);
    if (resume_opts.updated_options) {
      walk_->clear_declared_extern_sigs();
    }

    // 0. Prune explicitly dead sites before planning expansions.
    bool pruned_any = false;
    if (!resume_opts.prune_dead_sites.empty()) {
      for (uint64_t sid : resume_opts.prune_dead_sites) {
        if (resume_opts.site_targets.contains(sid)) continue;
        if (last_raw_lift_) {
          auto bit = last_raw_lift_->site_id_to_bname.find(sid);
          if (bit != last_raw_lift_->site_id_to_bname.end() && resume_opts.site_targets_by_name.contains(bit->second)) {
            continue;
          }
        }
        if (walk_->prune_site(sid)) pruned_any = true;
      }
    }

    struct PlannedExpansion {
      std::vector<VA> targets;
      bool keep_open_for_force = false;
      bool allow_deferred = false;
    };
    std::map<uint64_t, PlannedExpansion> planned;
    std::unordered_set<uint64_t> pending_rsp_sids;

    auto add_planned_vas = [&](uint64_t sid, const std::vector<VA>& vas, bool keep_open_force, bool allow_def) {
      if (vas.empty() || !walk_->find_site_node(sid)) return;
      auto& ent = planned[sid];
      ent.keep_open_for_force = ent.keep_open_for_force || keep_open_force;
      ent.allow_deferred = ent.allow_deferred || allow_def;
      for (VA v : vas) {
        if (std::find(ent.targets.begin(), ent.targets.end(), v) == ent.targets.end()) {
          ent.targets.push_back(v);
        }
      }
      pending_rsp_sids.insert(sid);
    };

    // Plan 0: Explicit per-site target injection (`site_targets` / `site_targets_by_name`).
    for (const auto& [sid, vas] : resume_opts.site_targets) {
      add_planned_vas(sid, vas, /*keep_open_force=*/false, /*allow_def=*/true);
    }
    for (const auto& [bname, vas] : resume_opts.site_targets_by_name) {
      if (auto it = last_bname_to_site_id_.find(bname); it != last_bname_to_site_id_.end()) {
        add_planned_vas(it->second, vas, /*keep_open_force=*/false, /*allow_def=*/true);
      }
    }

    // Un-deferred sites: resume paused deferred sites whose target was removed from `defer_vas`.
    if (resume_opts.updated_options) {
      for (const WalkNode& n : walk_->nodes()) {
        if (n.dead || walk_->is_pending(n.id) || !n.term.open_site) continue;
        const WalkOpenIndirect& site = *n.term.open_site;
        if (site.target_kind != "deferred" || planned.contains(site.site_id)) continue;
        if (auto c = walk_->graph().constant_of(site.target_val)) {
          if (!env_->opts().call_boundary.defer_vas.contains(*c)) {
            add_planned_vas(site.site_id, {*c}, /*keep_open_force=*/false, /*allow_def=*/true);
          }
        }
      }
    }

    // Plan 1: Open sites matched by updated `force_succ[insn_va]` entries.
    for (const WalkNode& n : walk_->nodes()) {
      if (n.dead || walk_->is_pending(n.id) || !n.term.open_site) continue;
      const WalkOpenIndirect& site = *n.term.open_site;
      if (site.xfer_kind == WalkIndirectXferKind::TailCall || site.target_kind == "deferred" ||
          planned.contains(site.site_id)) {
        continue;
      }
      auto fit = env_->opts().call_boundary.force_succ.find(site.insn_va);
      if (fit == env_->opts().call_boundary.force_succ.end() || fit->second.empty()) continue;
      std::vector<VA> new_vas;
      for (VA va : fit->second) {
        if (!site.forced_cases.contains(va) && std::find(new_vas.begin(), new_vas.end(), va) == new_vas.end()) {
          new_vas.push_back(va);
        }
      }
      if (!new_vas.empty()) {
        add_planned_vas(site.site_id, new_vas, /*keep_open_force=*/true, /*allow_def=*/false);
      }
    }

    // Plan 2: Harvest finite targets folded in user-supplied `resume_opts.resume_module`.
    if (const LiftedModule* cleaned = resume_opts.resume_module.get()) {
      auto is_eligible = [&](uint64_t sid) -> bool {
        const WalkNode* sn = walk_->find_site_node(sid);
        return sn && sn->term.open_site && sn->term.open_site->target_kind != "deferred" && !planned.contains(sid);
      };
      std::unordered_map<uint64_t, std::pair<bool, std::vector<VA>>> per_site;
      for (const llvm::Function& cfn : cleaned->module()) {
        if (cfn.isDeclaration()) continue;
        std::optional<llvm::DominatorTree> cfn_dt;
        for (const llvm::BasicBlock& cbb : cfn) {
          for (const llvm::Instruction& inst : cbb) {
            auto* call = const_cast<llvm::CallInst*>(llvm::dyn_cast<llvm::CallInst>(&inst));
            if (!call) continue;

            llvm::Value* target_expr = nullptr;
            bool is_ji = false;
            VA ji_insn_va = 0;
            uint64_t ji_site_id = 0;
            bool is_ind_tail = false;

            if (call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect) {
              is_ji = true;
              target_expr = call->getArgOperand(0);
              if (call->arg_size() >= 2) {
                if (auto* cva = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1))) {
                  ji_insn_va = cva->getZExtValue();
                }
              }
              ji_site_id = get_jump_indirect_site_id(call);
            } else if (!call->getCalledFunction() && is_ret_like_tail(call)) {
              if (llvm::Value* iv = ir::unwrap_inttoptr_operand(call->getCalledOperand())) {
                is_ind_tail = true;
                target_expr = iv;
              }
            }
            if (!target_expr) continue;

            std::vector<uint64_t> matched_sids;
            const std::string md_bn = get_site_md_bname(call);
            if (ji_site_id != 0) {
              if (is_eligible(ji_site_id)) {
                matched_sids.push_back(ji_site_id);
              } else {
                continue;
              }
            } else if (!md_bn.empty()) {
              if (auto it = last_bname_to_site_id_.find(md_bn);
                  it != last_bname_to_site_id_.end() && is_eligible(it->second)) {
                matched_sids.push_back(it->second);
              } else {
                continue;
              }
            } else {
              if (is_ji && ji_insn_va != 0) {
                uint64_t unique_sid = 0;
                bool unique_is_non_switch = false;
                size_t total_at_va = 0;
                for (const WalkNode& n : walk_->nodes()) {
                  if (n.dead || walk_->is_pending(n.id) || !n.term.open_site) continue;
                  const WalkOpenIndirect& s = *n.term.open_site;
                  if (s.xfer_kind != WalkIndirectXferKind::TailCall && s.insn_va == ji_insn_va) {
                    ++total_at_va;
                    unique_sid = s.site_id;
                    unique_is_non_switch = (n.term.kind != WalkTerminator::Kind::Switch);
                  }
                }
                if (total_at_va == 1 && unique_is_non_switch && is_eligible(unique_sid)) {
                  matched_sids.push_back(unique_sid);
                }
              } else if (is_ind_tail) {
                uint64_t unique_sid = 0;
                size_t total_tail = 0;
                for (const WalkNode& n : walk_->nodes()) {
                  if (n.dead || walk_->is_pending(n.id) || !n.term.open_site) continue;
                  const WalkOpenIndirect& s = *n.term.open_site;
                  if (s.xfer_kind == WalkIndirectXferKind::TailCall) {
                    ++total_tail;
                    unique_sid = s.site_id;
                  }
                }
                if (total_tail == 1 && is_eligible(unique_sid)) {
                  matched_sids.push_back(unique_sid);
                }
              }
            }
            if (matched_sids.empty()) continue;

            if (!cfn_dt.has_value()) {
              cfn_dt.emplace(const_cast<llvm::Function&>(cfn));
            }
            std::vector<VA> exec_tgts;
            const bool finite_ok = collect_exec_finite_targets(
                target_expr, cleaned->module().getDataLayout(), env_->ptr_bits(), env_->overlay(), env_->exec_ranges(),
                env_->opts().sentinel_va, env_->synth_imports(), exec_tgts, &*cfn_dt);
            for (uint64_t sid : matched_sids) {
              auto [pit, _] = per_site.try_emplace(sid, true, std::vector<VA>{});
              auto& entry = pit->second;
              if (!entry.first) continue;
              if (finite_ok) {
                entry.second.insert(entry.second.end(), exec_tgts.begin(), exec_tgts.end());
              } else {
                entry.first = false;
                entry.second.clear();
              }
            }
          }
        }
      }
      for (auto& [sid, pr] : per_site) {
        if (!pr.first || pr.second.empty()) continue;
        std::sort(pr.second.begin(), pr.second.end());
        pr.second.erase(std::unique(pr.second.begin(), pr.second.end()), pr.second.end());
        add_planned_vas(sid, pr.second, /*keep_open_force=*/false, /*allow_def=*/false);
      }
    }

    // Recover constant RSP (and opt-in constant GPRs / arena/key memory via `recover_regs` /
    // `"karyo.mem"` / shadow-stack slots) from `"karyo.rsp"` / `"karyo.regs"` / `"karyo.mem"`
    // operand bundles and reaching stack stores: first from
    // caller-supplied `resume_module` (if it retains internal site bundles), then via a fast
    // coalesced clone pass on `last_raw_lift_`. Skipped when `probe_resume_ir_state` is false.
    if (resume_opts.probe_resume_ir_state) {
      std::unordered_set<uint64_t> gpr_probe_sids;
      std::unordered_map<uint64_t, std::vector<VA>> planned_targets_by_sid;
      bool want_mem_recovery = false;
      for (uint64_t sid : pending_rsp_sids) {
        if (env_->opts().indirect.recover_regs) {
          gpr_probe_sids.insert(sid);
        }
        if (!want_mem_recovery) {
          if (const WalkNode* sn = walk_->find_site_node(sid); sn && sn->term.open_site) {
            if (site_needs_mem_recovery(*sn->term.open_site)) {
              want_mem_recovery = true;
            }
          }
        }
        if (auto pit = planned.find(sid); pit != planned.end()) {
          planned_targets_by_sid[sid] = pit->second.targets;
        }
      }
      const FrozenSiteSnapshotMap frozen_snaps = snapshot_open_sites(pending_rsp_sids);
      SiteProbeStats resume_stats;
      bool resume_has_as1_load = false;
      const bool probed_resume_mod =
          (env_->opts().indirect.recover_rsp_on_resume || !gpr_probe_sids.empty() || want_mem_recovery) &&
          resume_opts.resume_module && !pending_rsp_sids.empty();
      if (probed_resume_mod) {
        for (const llvm::Function& cfn : resume_opts.resume_module->module()) {
          if (!cfn.isDeclaration()) {
            if (!resume_has_as1_load && has_as1_int_load(cfn)) resume_has_as1_load = true;
            probe_site_state_from_func(*env_, *walk_, cfn, pending_rsp_sids, last_bname_to_site_id_,
                                       gpr_probe_sids.empty() ? nullptr : &gpr_probe_sids, &planned_targets_by_sid,
                                       &frozen_snaps, &resume_stats);
          }
        }
      }
      // Skip expensive `last_raw_lift_` cloning for sites whose live bundles were completely probed
      // in caller-supplied `resume_module` and have no remaining foldable recovery work (never skip
      // after `pruned_any`, and only trust irreducible-symbolic GPR leaves when `resume_module`
      // already ran `Full` opt with an unchanged overlay and no pending LUT loads).
      std::unordered_set<uint64_t> fallback_sids;
      std::unordered_set<uint64_t> fallback_gpr_sids;
      if (!probed_resume_mod || pruned_any) {
        fallback_sids = pending_rsp_sids;
        fallback_gpr_sids = gpr_probe_sids;
      } else {
        const uint32_t sp_off = env_->layout().sp_off();
        const uint32_t pb = env_->ptr_bytes();
        const bool want_rsp = env_->opts().indirect.recover_rsp_on_resume;
        const bool want_gprs = env_->opts().indirect.recover_regs;
        const bool has_mem_keys = has_mem_key_exprs(env_->opts());
        const bool overlay_unchanged = (compute_overlay_fingerprint(env_->overlay()) == last_overlay_fp_);
        const bool lut_may_fold =
            env_->opts().indirect.refine_fold_luts && has_const_overlay_region(env_->overlay()) && resume_has_as1_load;
        const bool can_trust_irreducible_sym = last_report_full_opt_ && overlay_unchanged && !lut_may_fold;
        for (uint64_t sid : pending_rsp_sids) {
          const WalkNode* sn = walk_->find_site_node(sid);
          if (!sn || !sn->term.open_site) continue;
          const WalkOpenIndirect& site = *sn->term.open_site;
          const bool had_rsp_bundle = resume_stats.sites_with_all_rsp_bundles.contains(sid);
          const bool had_regs_bundle = resume_stats.sites_with_all_regs_bundles.contains(sid);
          const bool had_mem_bundle = resume_stats.sites_with_all_mem_bundles.contains(sid);
          if (!had_rsp_bundle && !had_regs_bundle && !had_mem_bundle) {
            fallback_sids.insert(sid);
            if (gpr_probe_sids.contains(sid)) fallback_gpr_sids.insert(sid);
            continue;
          }
          const bool still_needs_rsp =
              want_rsp && !site.state_snapshot.read_known_reg(sp_off, pb).has_value() &&
              (!had_rsp_bundle || !overlay_unchanged || !resume_stats.rsp_blocked_by_compat.contains(sid));
          const bool still_needs_gpr = want_gprs && gpr_probe_sids.contains(sid) &&
                                       (!site.sym_gpr_vals.empty() || still_needs_rsp) &&
                                       (!had_regs_bundle || !can_trust_irreducible_sym ||
                                        resume_stats.unrecovered_gpr_may_fold_in_raw.contains(sid));
          const bool still_needs_mem = (want_gprs || has_mem_keys) && site_needs_mem_recovery(site);
          if (still_needs_rsp || still_needs_gpr || still_needs_mem) {
            fallback_sids.insert(sid);
            if (still_needs_gpr) fallback_gpr_sids.insert(sid);
          }
        }
      }
      if (!fallback_sids.empty()) {
        recover_constant_state_for_sites(fallback_sids, fallback_gpr_sids, pruned_any, &planned_targets_by_sid,
                                         &frozen_snaps);
      }
    }

    // Inject planned targets (recording ancestors for cycle-closing switch preservation).
    std::vector<PendingCycleSwitch> pending_cycles;
    bool any_expanded = false;
    for (const auto& [sid, plan] : planned) {
      if (inject_validated_targets(sid, plan.targets, plan.keep_open_for_force, plan.allow_deferred,
                                   plan.keep_open_for_force ? nullptr : &pending_cycles)) {
        any_expanded = true;
      }
    }

    if (any_expanded || walk_->has_pending_work()) {
      walk_->continue_run();
      finalize_pending_cycles(pending_cycles);
      run_indirect_refinement_rounds(/*allow_state_recovery=*/resume_opts.probe_resume_ir_state);
    }
    return build_report(std::move(self_sess));
  }

 private:
  struct PendingCycleSwitch {
    uint64_t site_id = 0;
    uint32_t site_node_id = 0;
    std::unordered_set<uint32_t> ancestors;
    std::vector<uint32_t> added_case_nodes;
  };

  FrozenSiteSnapshotMap snapshot_open_sites(const std::unordered_set<uint64_t>& sids) const {
    FrozenSiteSnapshotMap out;
    out.reserve(sids.size());
    for (uint64_t sid : sids) {
      if (const WalkNode* sn = walk_->find_site_node(sid); sn && sn->term.open_site) {
        out.emplace(sid, FrozenSiteSnapshot{sn->term.open_site->state_snapshot, sn->term.open_site->meta_snapshot});
      }
    }
    return out;
  }

  FrozenSiteSnapshotMap snapshot_all_open_sites() const {
    FrozenSiteSnapshotMap out;
    for (const WalkNode& wn : walk_->nodes()) {
      if (!wn.dead && wn.term.open_site) {
        out.emplace(wn.term.open_site->site_id,
                    FrozenSiteSnapshot{wn.term.open_site->state_snapshot, wn.term.open_site->meta_snapshot});
      }
    }
    return out;
  }

  bool targets_valid_for_site(const WalkOpenIndirect& site, const std::vector<VA>& targets) const {
    if (targets.empty()) return false;
    const auto& opts = env_->opts();
    const bool is_call_xfer = (site.xfer_kind == WalkIndirectXferKind::Call);
    const bool is_tail_call = (site.xfer_kind == WalkIndirectXferKind::TailCall);
    if (!is_call_xfer) {
      for (VA va : targets) {
        const bool ok = (va == opts.sentinel_va) || env_->synth_imports().contains(va) ||
                        opts.call_boundary.callee_effects.contains(va) || opts.call_boundary.noop_vas.contains(va) ||
                        env_->is_exec_code_va(va);
        if (!ok) return false;
      }
    }
    if (is_tail_call) {
      for (VA va : targets) {
        CallEffect dummy;
        if (env_->classify_transfer(site.state_snapshot, site.meta_snapshot, true, va, /*is_call_or_jmp_out=*/false,
                                    dummy, site.insn_va, /*record_auto_bound=*/false) != WalkTargetKind::InternalCode) {
          return false;
        }
      }
    }
    return true;
  }

  bool inject_validated_targets(uint64_t site_id, const std::vector<VA>& targets, bool keep_open_for_force,
                                bool allow_deferred, std::vector<PendingCycleSwitch>* pending_cycles) {
    WalkNode* node = walk_->find_site_node(site_id);
    if (!node || !node->term.open_site) return false;
    const WalkOpenIndirect& site = *node->term.open_site;
    const bool was_deferred = (site.target_kind == "deferred");
    if (!allow_deferred && was_deferred) return false;
    if (!targets_valid_for_site(site, targets)) return false;

    const uint32_t site_nid = node->id;
    const bool is_call_xfer = (site.xfer_kind == WalkIndirectXferKind::Call);
    const bool check_cycle =
        !keep_open_for_force && !is_call_xfer && !walk_->graph().constant_of(site.target_val).has_value();

    std::unordered_set<uint32_t> ancestors;
    std::unordered_set<uint32_t> before_cases;
    if (check_cycle && pending_cycles) {
      ancestors = walk_->collect_ancestors(site_nid);
      for (const WalkSwitchCase& sc : node->term.cases) {
        before_cases.insert(sc.target_node);
      }
    }

    const bool keep_open = keep_open_for_force || (check_cycle && pending_cycles != nullptr);
    const bool injected = walk_->inject_site_targets(site_id, targets, /*keep_open_default=*/keep_open,
                                                     /*bypass_defer=*/allow_deferred && was_deferred);
    if (!injected) return false;

    if (check_cycle && pending_cycles) {
      const WalkNode* updated = walk_->find_site_node(site_id);
      if (updated && updated->term.kind == WalkTerminator::Kind::Switch && updated->term.open_site) {
        std::vector<uint32_t> added;
        for (const WalkSwitchCase& sc : updated->term.cases) {
          if (!before_cases.contains(sc.target_node)) {
            added.push_back(sc.target_node);
          }
        }
        pending_cycles->push_back(PendingCycleSwitch{site_id, site_nid, std::move(ancestors), std::move(added)});
      }
    }
    return true;
  }

  void finalize_pending_cycles(const std::vector<PendingCycleSwitch>& pending_cycles) {
    for (const PendingCycleSwitch& pc : pending_cycles) {
      const WalkNode* node = walk_->find_site_node(pc.site_id);
      if (!node || node->term.kind != WalkTerminator::Kind::Switch || !node->term.open_site) continue;
      bool closes_cycle = false;
      for (uint32_t cnode : pc.added_case_nodes) {
        if (walk_->node_reaches_any(cnode, pc.ancestors)) {
          closes_cycle = true;
          break;
        }
      }
      if (!closes_cycle) {
        walk_->close_open_switch_default(pc.site_id);
      }
    }
  }

  bool site_needs_mem_recovery(const WalkOpenIndirect& site) const {
    const auto& opts = env_->opts();
    const auto& nk = opts.node_key;
    if (nk.custom_key_fn && opts.indirect.recover_regs) return true;
    const bool check_vpc = has_mem_state_expr(nk.vpc_expr);
    bool check_any_ke = false;
    for (const auto& ke : nk.key_exprs) {
      if (has_mem_state_expr(ke)) {
        check_any_ke = true;
        break;
      }
    }
    if (!check_vpc && !check_any_ke) return false;
    EvalStateView view(site.state_snapshot, site.meta_snapshot, env_->overlay(), env_->layout(), opts, env_->arenas(),
                       site.insn_va);
    if (check_vpc && !view.eval(*nk.vpc_expr).has_value()) return true;
    for (const auto& ke : nk.key_exprs) {
      if (has_mem_state_expr(ke) && !view.eval(*ke).has_value()) return true;
    }
    return false;
  }

  void recover_constant_state_for_sites(
      const std::unordered_set<uint64_t>& candidate_sids, const std::unordered_set<uint64_t>& gpr_candidate_sids,
      bool force_relift, const std::unordered_map<uint64_t, std::vector<VA>>* planned_targets_by_sid = nullptr,
      const FrozenSiteSnapshotMap* caller_frozen = nullptr) {
    const bool want_rsp = env_->opts().indirect.recover_rsp_on_resume;
    const bool want_gprs = env_->opts().indirect.recover_regs && !gpr_candidate_sids.empty();
    const bool has_mem_keys = has_mem_key_exprs(env_->opts());
    const bool want_mem = has_mem_keys || (want_gprs && env_->opts().node_key.custom_key_fn != nullptr);
    if ((!want_rsp && !want_gprs && !want_mem) || candidate_sids.empty()) return;
    const uint32_t sp_off = env_->layout().sp_off();
    const uint32_t pb = env_->ptr_bytes();

    std::unordered_set<uint64_t> probe_sids;
    std::unordered_set<uint64_t> active_gpr_sids;
    for (uint64_t sid : candidate_sids) {
      const WalkNode* n = walk_->find_site_node(sid);
      if (!n || !n->term.open_site) continue;
      const WalkOpenIndirect& site = *n->term.open_site;
      const bool needs_rsp = want_rsp && !site.state_snapshot.read_known_reg(sp_off, pb).has_value();
      const bool needs_gpr = want_gprs && gpr_candidate_sids.contains(sid) && (!site.sym_gpr_vals.empty() || needs_rsp);
      const bool needs_mem = (want_gprs || has_mem_keys) && site_needs_mem_recovery(site);
      if (needs_rsp || needs_gpr || needs_mem) probe_sids.insert(sid);
      if (needs_gpr) active_gpr_sids.insert(sid);
    }
    if (probe_sids.empty()) return;

    std::optional<FrozenSiteSnapshotMap> local_frozen;
    const FrozenSiteSnapshotMap* frozen_ptr = caller_frozen;
    if (!frozen_ptr) {
      local_frozen = snapshot_open_sites(probe_sids);
      frozen_ptr = &*local_frozen;
    }

    if (!last_raw_lift_ || !last_raw_lift_->module || force_relift) {
      last_raw_lift_ = lift_eval_walk(*walk_, fname_, /*attach_site_bundles=*/true);
      rebuild_bname_map();
    }
    // Consume `last_raw_lift_->module` in-place (preserving `site_id_to_bname` for `build_report()`,
    // which always performs a fresh lift) instead of deep-cloning 10k-35k raw blocks before `simplifycfg`.
    std::unique_ptr<LiftedModule> work_lm = std::move(last_raw_lift_->module);
    last_raw_lift_->call_ret_push_stores.clear();
    llvm::Module& work_mod = work_lm->module();
    auto* cfn = work_mod.getFunction(fname_);
    if (!cfn) return;

    run_llvm_pipeline(work_mod, "function(simplifycfg)");
    const uint32_t max_refine = env_->opts().indirect.max_refine_blocks;
    if (max_refine > 0 && cfn->size() > max_refine) {
      hit_refine_block_cap_ = true;
      return;
    }

    // Only snapshot the already-`simplifycfg`'d module if a second LUT-folding pass may run.
    std::unique_ptr<llvm::Module> lut_cloned;
    if (env_->opts().indirect.refine_fold_luts && has_const_overlay_region(env_->overlay()) && has_as1_int_load(*cfn)) {
      lut_cloned = llvm::CloneModule(work_mod);
    }

    const bool has_anchored_arenas =
        anchor_dynamic_store_arenas_in_clone(work_mod, *cfn, env_->arch(), env_->arenas(), env_->stack_alloca_idx());
    run_fast_clone_opt(work_mod, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
    if (cfn->size() <= 512 && passes::scalarize_small_byte_allocas(work_mod) > 0) {
      run_fast_clone_opt(work_mod, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
    }

    probe_site_state_from_func(*env_, *walk_, *cfn, probe_sids, last_bname_to_site_id_,
                               active_gpr_sids.empty() ? nullptr : &active_gpr_sids, planned_targets_by_sid,
                               frozen_ptr);

    if (lut_cloned && has_as1_int_load(*cfn)) {
      bool needs_lut_probe = !active_gpr_sids.empty();
      if (!needs_lut_probe) {
        for (uint64_t sid : probe_sids) {
          const WalkNode* n = walk_->find_site_node(sid);
          if (n && n->term.open_site &&
              (!n->term.open_site->state_snapshot.read_known_reg(sp_off, pb).has_value() ||
               site_needs_mem_recovery(*n->term.open_site))) {
            needs_lut_probe = true;
            break;
          }
        }
      }
      if (needs_lut_probe) {
        if (auto* lut_cfn = lut_cloned->getFunction(fname_)) {
          const bool lut_anchored = anchor_dynamic_store_arenas_in_clone(*lut_cloned, *lut_cfn, env_->arch(),
                                                                         env_->arenas(), env_->stack_alloca_idx());
          run_lut_clone_opt(*lut_cloned, *lut_cfn, env_->arch(), env_->overlay(),
                            /*allow_alloca_fwd=*/!lut_anchored);
          probe_site_state_from_func(*env_, *walk_, *lut_cfn, probe_sids, last_bname_to_site_id_,
                                     active_gpr_sids.empty() ? nullptr : &active_gpr_sids, planned_targets_by_sid,
                                     frozen_ptr);
        }
      }
    }
  }

  bool has_auto_resolvable_open_site() const {
    for (const WalkNode& n : walk_->nodes()) {
      if (!n.dead && !walk_->is_pending(n.id) && n.term.open_site && n.term.open_site->target_kind != "deferred") {
        return true;
      }
    }
    return false;
  }

  void run_indirect_refinement_rounds(bool allow_state_recovery = true) {
    const auto& ind = env_->opts().indirect;
    if (ind.max_rounds == 0 || (!ind.finite_domain && !ind.use_smt)) return;

    for (uint32_t round = 0; round < ind.max_rounds; ++round) {
      if (!has_auto_resolvable_open_site() || walk_->nodes_emitted() >= env_->opts().budgets.max_nodes) {
        break;
      }

      const FrozenSiteSnapshotMap round_frozen_snaps =
          allow_state_recovery ? snapshot_all_open_sites() : FrozenSiteSnapshotMap{};

      EvalLiftResult lifted = lift_eval_walk(*walk_, fname_, /*attach_site_bundles=*/true);
      llvm::Module& raw_mod = lifted.module->module();
      llvm::Function* raw_fn = raw_mod.getFunction(fname_);
      if (!raw_fn) break;

      std::unordered_map<std::string, uint64_t> bname_to_sid;
      for (const auto& [sid, bn] : lifted.site_id_to_bname) {
        bname_to_sid[bn] = sid;
      }

      auto scan_sites_in_func = [&](llvm::Function& f, std::map<uint64_t, std::vector<VA>>& out_resolved,
                                    bool& out_any_unresolved) {
        out_resolved.clear();
        out_any_unresolved = false;
        const llvm::DataLayout& dl = f.getParent()->getDataLayout();
        std::optional<llvm::DominatorTree> f_dt;
        std::unordered_map<uint64_t, std::pair<bool, std::vector<VA>>> per_site;
        for (llvm::BasicBlock& cbb : f) {
          for (llvm::Instruction& inst : cbb) {
            auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
            if (!call) continue;
            uint64_t sid = get_jump_indirect_site_id(call);
            if (sid == 0) {
              const std::string bn = get_site_md_bname(call);
              if (auto it = bname_to_sid.find(bn); it != bname_to_sid.end()) sid = it->second;
            }
            if (sid == 0) continue;
            const WalkNode* sn = walk_->find_site_node(sid);
            if (!sn || !sn->term.open_site || sn->term.open_site->target_kind == "deferred") continue;

            llvm::Value* target_expr = nullptr;
            if (call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect) {
              target_expr = call->getArgOperand(0);
            } else if (sn->term.open_site->xfer_kind == WalkIndirectXferKind::TailCall && !call->getCalledFunction()) {
              target_expr = ir::unwrap_inttoptr_operand(call->getCalledOperand());
            }
            if (!target_expr) continue;

            auto [pit, _] = per_site.try_emplace(sid, true, std::vector<VA>{});
            auto& entry = pit->second;
            if (!entry.first) continue;
            if (!f_dt.has_value()) {
              f_dt.emplace(f);
            }
            std::vector<VA> exec_tgts;
            if (collect_exec_finite_targets(target_expr, dl, env_->ptr_bits(), env_->overlay(), env_->exec_ranges(),
                                            env_->opts().sentinel_va, env_->synth_imports(), exec_tgts, &*f_dt)) {
              entry.second.insert(entry.second.end(), exec_tgts.begin(), exec_tgts.end());
            } else {
              entry.first = false;
              entry.second.clear();
              out_any_unresolved = true;
            }
          }
        }
        for (auto& [sid, pr] : per_site) {
          if (!pr.first || pr.second.empty()) {
            out_any_unresolved = true;
            continue;
          }
          std::sort(pr.second.begin(), pr.second.end());
          pr.second.erase(std::unique(pr.second.begin(), pr.second.end()), pr.second.end());
          out_resolved[sid] = std::move(pr.second);
        }
      };

      std::map<uint64_t, std::vector<VA>> resolved_by_sid;
      std::unique_ptr<llvm::Module> opt_cloned;
      llvm::Function* opt_cfn = nullptr;

      // 1. LLVM-level finite-domain fallback (catches expressions simplified by LLVM SROA/GVN/SCCP).
      if (ind.finite_domain) {
        auto cloned = llvm::CloneModule(raw_mod);
        if (auto* cfn = cloned->getFunction(fname_)) {
          run_llvm_pipeline(*cloned, "function(simplifycfg)");
          if (ind.max_refine_blocks == 0 || cfn->size() <= ind.max_refine_blocks) {
            const bool has_anchored_arenas = anchor_dynamic_store_arenas_in_clone(
                *cloned, *cfn, env_->arch(), env_->arenas(), env_->stack_alloca_idx());
            run_fast_clone_opt(*cloned, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
            if (cfn->size() <= 512 && passes::scalarize_small_byte_allocas(*cloned) > 0) {
              run_fast_clone_opt(*cloned, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
            }

            bool any_unresolved = false;
            scan_sites_in_func(*cfn, resolved_by_sid, any_unresolved);
            opt_cloned = std::move(cloned);
            opt_cfn = cfn;

            if (ind.refine_fold_luts && has_const_overlay_region(env_->overlay()) && has_as1_int_load(*cfn) &&
                (resolved_by_sid.empty() || any_unresolved || (ind.recover_regs && !resolved_by_sid.empty()))) {
              // Probe fast-resolved sites on `*cfn` before replacing `opt_cloned` with the LUT clone.
              if (allow_state_recovery && !resolved_by_sid.empty()) {
                std::unordered_set<uint64_t> fast_sids;
                std::unordered_set<uint64_t> fast_gpr_sids;
                std::unordered_map<uint64_t, std::vector<VA>> fast_planned;
                for (const auto& [sid, vas] : resolved_by_sid) {
                  fast_sids.insert(sid);
                  if (ind.recover_regs) fast_gpr_sids.insert(sid);
                  fast_planned[sid] = vas;
                }
                probe_site_state_from_func(*env_, *walk_, *cfn, fast_sids, bname_to_sid,
                                           fast_gpr_sids.empty() ? nullptr : &fast_gpr_sids, &fast_planned,
                                           &round_frozen_snaps);
              }
              auto lut_cloned = llvm::CloneModule(raw_mod);
              if (auto* lut_cfn = lut_cloned->getFunction(fname_)) {
                run_llvm_pipeline(*lut_cloned, "function(simplifycfg)");
                if (ind.max_refine_blocks == 0 || lut_cfn->size() <= ind.max_refine_blocks) {
                  const bool lut_anchored = anchor_dynamic_store_arenas_in_clone(
                      *lut_cloned, *lut_cfn, env_->arch(), env_->arenas(), env_->stack_alloca_idx());
                  run_lut_clone_opt(*lut_cloned, *lut_cfn, env_->arch(), env_->overlay(),
                                    /*allow_alloca_fwd=*/!lut_anchored);
                  std::map<uint64_t, std::vector<VA>> lut_resolved;
                  bool lut_any_unresolved = false;
                  scan_sites_in_func(*lut_cfn, lut_resolved, lut_any_unresolved);
                  for (auto& [sid, vas] : lut_resolved) {
                    resolved_by_sid[sid] = std::move(vas);
                  }
                  opt_cloned = std::move(lut_cloned);
                  opt_cfn = lut_cfn;
                } else {
                  hit_refine_block_cap_ = true;
                }
              }
            }
          } else {
            hit_refine_block_cap_ = true;
          }
        }
      }

      // 2. Explicit opt-in Bitwuzla SMT enumeration when finite-domain made no progress.
      if (resolved_by_sid.empty() && ind.use_smt && raw_mod.getFunction(intrinsics::kJumpIndirect) != nullptr &&
          raw_fn->size() <= ind.smt_max_blocks) {
        auto tsets = SmtEngine::enumerate_indirect_targets(*lifted.module, &env_->overlay(), /*max_targets=*/32,
                                                           ind.smt_timeout_ms);
        for (auto& ts : tsets) {
          if (!ts.complete || ts.targets.empty()) continue;
          if (auto it = bname_to_sid.find(ts.block_name); it != bname_to_sid.end()) {
            resolved_by_sid[it->second] = std::move(ts.targets);
          }
        }
      }

      if (allow_state_recovery && !resolved_by_sid.empty() && opt_cfn) {
        std::unordered_set<uint64_t> resolved_sids;
        std::unordered_set<uint64_t> gpr_sids;
        std::unordered_map<uint64_t, std::vector<VA>> planned_targets_by_sid;
        resolved_sids.reserve(resolved_by_sid.size());
        for (const auto& [sid, vas] : resolved_by_sid) {
          resolved_sids.insert(sid);
          if (ind.recover_regs) {
            gpr_sids.insert(sid);
          }
          planned_targets_by_sid[sid] = vas;
        }
        probe_site_state_from_func(*env_, *walk_, *opt_cfn, resolved_sids, bname_to_sid,
                                   gpr_sids.empty() ? nullptr : &gpr_sids, &planned_targets_by_sid,
                                   &round_frozen_snaps);
      }

      std::vector<PendingCycleSwitch> round_cycles;
      bool expanded_any = false;
      for (const auto& [sid, vas] : resolved_by_sid) {
        if (inject_validated_targets(sid, vas, /*keep_open_for_force=*/false, /*allow_deferred=*/false,
                                     &round_cycles)) {
          expanded_any = true;
        }
      }
      if (!expanded_any) {
        if (walk_->nodes_emitted() < env_->opts().budgets.max_nodes && walk_->revisit_cap_hits() == 0 &&
            walk_->split_cap_hits() == 0 && !walk_->has_pending_work()) {
          bool all_open_sites_covered = true;
          std::vector<uint64_t> closable_switch_sids;
          for (const WalkNode& wn : walk_->nodes()) {
            if (wn.dead) continue;
            if (wn.term.kind == WalkTerminator::Kind::Unexplored) {
              all_open_sites_covered = false;
              break;
            }
            if (!wn.term.open_site) continue;
            const WalkOpenIndirect& os = *wn.term.open_site;
            if (wn.term.kind != WalkTerminator::Kind::Switch || os.target_kind == "deferred") {
              all_open_sites_covered = false;
              break;
            }
            auto rit = resolved_by_sid.find(os.site_id);
            if (rit == resolved_by_sid.end() || rit->second.empty()) {
              all_open_sites_covered = false;
              break;
            }
            for (VA va : rit->second) {
              if (!os.forced_cases.contains(va)) {
                all_open_sites_covered = false;
                break;
              }
            }
            if (!all_open_sites_covered) break;
            closable_switch_sids.push_back(os.site_id);
          }
          if (all_open_sites_covered) {
            for (uint64_t sid : closable_switch_sids) {
              walk_->close_open_switch_default(sid);
            }
          }
        }
        break;
      }
      walk_->continue_run();
      finalize_pending_cycles(round_cycles);
    }
  }

  void rebuild_bname_map() {
    last_bname_to_site_id_.clear();
    if (!last_raw_lift_) return;
    for (const auto& [sid, bn] : last_raw_lift_->site_id_to_bname) {
      last_bname_to_site_id_[bn] = sid;
    }
  }

  ConcolicReport build_report(std::shared_ptr<ConcolicSession> self_sess) {
    last_raw_lift_ = lift_eval_walk(*walk_, fname_, /*attach_site_bundles=*/true);
    rebuild_bname_map();

    const Arch arch = env_->arch();
    const auto& opts = env_->opts();
    std::unique_ptr<LiftedModule> out_lm = std::move(last_raw_lift_->module);
    std::vector<llvm::WeakVH> ret_push_stores = std::move(last_raw_lift_->call_ret_push_stores);
    last_raw_lift_->call_ret_push_stores.clear();

    std::unordered_set<std::string> opt_resolved_sentinel_sites;
    std::unordered_set<std::string> opt_partial_sentinel_sites;
    std::vector<ConcolicUnresolvedSite> opt_unresolved_sites;

    if (opts.post_opt.level == ConcolicOptLevel::None) {
      ret_push_stores.clear();
      if (!opts.post_opt.keep_site_bundles) {
        passes::strip_site_bundles(out_lm->module());
      }
    } else {
      EvalState empty_st(env_->layout().total_bytes());
      WalkPathMeta empty_meta;
      PostOptContext pctx{
          *out_lm,
          fname_,
          arch,
          env_->overlay(),
          opts,
          env_->arenas(),
          env_->stack_alloca_idx(),
          env_->iat_imports(),
          env_->synth_imports(),
          [&](VA target) -> std::optional<CallEffect> {
            CallEffect eff;
            WalkTargetKind kind = env_->classify_transfer(empty_st, empty_meta, /*has_target=*/true, target,
                                                          /*is_call_or_jmp_out=*/true, eff, /*site_pc=*/0,
                                                          /*record_auto_bound=*/false, /*bypass_defer=*/false,
                                                          /*record_unknown_api=*/true);
            if (kind != WalkTargetKind::ExternalCall || eff.symbol_name.empty()) return std::nullopt;
            return eff;
          },
          env_->auto_bound_syms(),
          std::move(ret_push_stores),
      };
      ret_push_stores.clear();
      ConcolicPostOptimizer optimizer(std::move(pctx));
      PostOptResult opt_res;
      if (opts.post_opt.level == ConcolicOptLevel::RegsOnly) {
        opt_res = optimizer.run_regs_only();
      } else if (opts.post_opt.level == ConcolicOptLevel::Minimal) {
        opt_res = optimizer.run_minimal();
      } else {
        opt_res = optimizer.run_full();
      }
      for (const auto& [sym, va] : opt_res.auto_bound_syms) {
        env_->record_auto_bound_symbol(sym, va);
      }
      opt_resolved_sentinel_sites = std::move(opt_res.resolved_sentinel_sites);
      opt_partial_sentinel_sites = std::move(opt_res.partial_sentinel_sites);
      opt_unresolved_sites = std::move(opt_res.unresolved_sites);
    }

    // Collect reachable live `WalkNode`s from entry.
    const auto& nodes = walk_->nodes();
    std::vector<uint8_t> reachable(nodes.size(), 0);
    if (!nodes.empty() && walk_->entry_node_id() < nodes.size() && !nodes[walk_->entry_node_id()].dead) {
      std::deque<uint32_t> q;
      reachable[walk_->entry_node_id()] = 1;
      q.push_back(walk_->entry_node_id());
      while (!q.empty()) {
        const uint32_t cur = q.front();
        q.pop_front();
        for (uint32_t s : walk_->live_node_successors(cur)) {
          if (!reachable[s]) {
            reachable[s] = 1;
            q.push_back(s);
          }
        }
      }
    }

    ConcolicReport out;
    out.nodes_emitted = walk_->nodes_emitted();
    out.unique_vstates = walk_->unique_vstates();
    out.external_calls = walk_->external_calls();
    out.merge_widens = walk_->merge_widens();
    out.fastfails = walk_->fastfails();
    out.split_cap_hits = walk_->split_cap_hits();
    out.revisit_cap_hits = walk_->revisit_cap_hits();
    out.max_nodes_hits = walk_->max_nodes_hits();
    out.vip_symbolized = walk_->vip_symbolized();
    out.first_vip_lost_va = walk_->first_vip_lost_va();
    out.first_rsp_lost_va = walk_->first_rsp_lost_va();
    out.resolved_indirect = walk_->resolved_indirect();
    for (const UnknownApiDiagnostic& diag : env_->unknown_apis()) {
      auto cit = opts.call_boundary.callee_effects.find(diag.synth_va);
      if (cit == opts.call_boundary.callee_effects.end() || !is_call_effect_abi_resolved(arch, cit->second)) {
        out.unknown_apis.push_back(diag);
      }
    }
    out.unresolved_sites.insert(out.unresolved_sites.end(), opt_unresolved_sites.begin(), opt_unresolved_sites.end());

    // Build architectural `places` and collapsed architectural `edges`.
    std::vector<uint32_t> arch_nids;
    for (uint32_t nid = 0; nid < nodes.size(); ++nid) {
      if (reachable[nid] && !nodes[nid].dead && nodes[nid].key.is_block_entry()) {
        arch_nids.push_back(nid);
      }
    }
    std::sort(arch_nids.begin(), arch_nids.end(),
              [&](uint32_t a, uint32_t b) { return nodes[a].key.base < nodes[b].key.base; });

    std::unordered_map<uint32_t, uint32_t> nid_to_place;
    out.places.reserve(arch_nids.size());
    for (uint32_t nid : arch_nids) {
      const uint32_t pidx = static_cast<uint32_t>(out.places.size());
      nid_to_place[nid] = pidx;
      const ConcolicNodeKey& nk = nodes[nid].key.base;
      out.places.push_back(
          ConcolicNodeInfo{nk.addr, nk.vpc, nk.rsp, nk.state_hash, nk.split_id, nodes[nid].revisit_count});
    }
    out.unique_nodes = static_cast<uint32_t>(out.places.size());

    for (uint32_t src_nid : arch_nids) {
      const uint32_t src_idx = nid_to_place.at(src_nid);
      std::set<uint32_t> dst_indices;
      std::deque<uint32_t> eq;
      std::unordered_set<uint32_t> vis_syn;
      for (uint32_t s : walk_->live_node_successors(src_nid)) {
        if (auto dit = nid_to_place.find(s); dit != nid_to_place.end()) {
          dst_indices.insert(dit->second);
        } else if (vis_syn.insert(s).second) {
          eq.push_back(s);
        }
      }
      while (!eq.empty()) {
        const uint32_t cur = eq.front();
        eq.pop_front();
        for (uint32_t s : walk_->live_node_successors(cur)) {
          if (auto dit = nid_to_place.find(s); dit != nid_to_place.end()) {
            dst_indices.insert(dit->second);
          } else if (vis_syn.insert(s).second) {
            eq.push_back(s);
          }
        }
      }
      for (uint32_t dst_idx : dst_indices) {
        out.edges.emplace_back(src_idx, dst_idx);
      }
    }

    // Reconcile live exits, unexplored leaves, open indirect sites, and ret_sites against post-opt sentinel folding.
    uint32_t live_exits = 0;
    std::unordered_map<uint64_t, std::string> sid_to_bname = last_raw_lift_->site_id_to_bname;
    std::unordered_set<std::string> opt_sentinel_ret_recorded;
    std::set<std::tuple<VA, VA, std::string>> recorded_max_nodes;

    for (uint32_t nid = 0; nid < nodes.size(); ++nid) {
      if (!reachable[nid] || nodes[nid].dead) continue;
      const WalkNode& n = nodes[nid];
      if (walk_->is_pending(nid)) {
        out.unresolved_sites.push_back(ConcolicUnresolvedSite{n.addr, n.key.base.vpc, "max_nodes_cap"});
        recorded_max_nodes.emplace(n.addr, n.key.base.vpc, "max_nodes_cap");
        continue;
      }
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++live_exits;
      } else if (n.term.kind == WalkTerminator::Kind::Unexplored) {
        const VA uva = n.term.unexplored_va ? n.term.unexplored_va : n.addr;
        const std::string kind = n.term.unexplored_reason.empty() ? "unexplored" : n.term.unexplored_reason;
        out.unresolved_sites.push_back(ConcolicUnresolvedSite{uva, n.key.base.vpc, kind});
        if (kind == "max_nodes_cap") {
          recorded_max_nodes.emplace(uva, n.key.base.vpc, kind);
        }
      }
      if (n.term.open_site) {
        const WalkOpenIndirect& site = *n.term.open_site;
        const bool is_tail = (site.xfer_kind == WalkIndirectXferKind::TailCall);
        const std::string bname = sid_to_bname.contains(site.site_id) ? sid_to_bname.at(site.site_id) : std::string{};
        const bool fully_opt_sentinel = !is_tail && !bname.empty() && opt_resolved_sentinel_sites.contains(bname);
        const bool partially_opt_sentinel = !is_tail && !bname.empty() && opt_partial_sentinel_sites.contains(bname);
        if (fully_opt_sentinel || partially_opt_sentinel) {
          ++live_exits;
        }
        if (!fully_opt_sentinel) {
          out.unresolved_sites.push_back(
              ConcolicUnresolvedSite{site.block_va, n.key.base.vpc, is_tail ? "call_indirect" : "jump_indirect"});
          const std::string ssa_nm = last_raw_lift_->site_id_to_ssa.contains(site.site_id)
                                         ? last_raw_lift_->site_id_to_ssa.at(site.site_id)
                                         : std::string{};
          const std::string preview = last_raw_lift_->site_id_to_preview.contains(site.site_id)
                                          ? last_raw_lift_->site_id_to_preview.at(site.site_id)
                                          : std::string{};
          out.jump_indirect_sites.push_back(JumpIndirectSiteInfo{
              site.site_id, bname, site.insn_va, site.block_va, n.key.base.vpc, n.key.base.rsp, n.key.base.state_hash,
              walk_xfer_kind_str(site.xfer_kind), ssa_nm, site.target_kind, site.two_vals, preview});
        }
      }

      for (const WalkRetSite& rec : n.ret_sites) {
        const std::string bname =
            (rec.site_id != 0 && sid_to_bname.contains(rec.site_id)) ? sid_to_bname.at(rec.site_id) : std::string{};
        if (!bname.empty() && opt_resolved_sentinel_sites.contains(bname)) {
          opt_sentinel_ret_recorded.insert(bname);
          out.ret_sites.push_back(ConcolicRetSite{rec.ret_va, rec.from_vpc, rec.meta.rsp_at_ret,
                                                  rec.meta.stack_top_delta, "vm_exit_sentinel", opts.sentinel_va, ""});
          continue;
        }
        if (!bname.empty() && opt_partial_sentinel_sites.contains(bname)) {
          opt_sentinel_ret_recorded.insert(bname);
          out.ret_sites.push_back(ConcolicRetSite{rec.ret_va, rec.from_vpc, rec.meta.rsp_at_ret,
                                                  rec.meta.stack_top_delta, "vm_exit_sentinel", opts.sentinel_va, ""});
        }
        const std::string preview = (rec.site_id != 0 && last_raw_lift_->site_id_to_preview.contains(rec.site_id))
                                        ? last_raw_lift_->site_id_to_preview.at(rec.site_id)
                                        : std::string{};
        out.ret_sites.push_back(ConcolicRetSite{rec.ret_va, rec.from_vpc, rec.meta.rsp_at_ret, rec.meta.stack_top_delta,
                                                rec.outcome, rec.target_va, preview});
      }
    }

    for (const ConcolicUnresolvedSite& u : walk_->max_nodes_unresolved()) {
      if (!recorded_max_nodes.contains(std::make_tuple(u.block_va, u.vpc, u.kind))) {
        out.unresolved_sites.push_back(u);
      }
    }

    for (uint32_t nid = 0; nid < nodes.size(); ++nid) {
      if (!reachable[nid] || nodes[nid].dead || !nodes[nid].term.open_site) continue;
      const WalkNode& n = nodes[nid];
      const WalkOpenIndirect& site = *n.term.open_site;
      if (site.xfer_kind == WalkIndirectXferKind::TailCall) continue;
      const std::string bname = sid_to_bname.contains(site.site_id) ? sid_to_bname.at(site.site_id) : std::string{};
      if (!bname.empty() &&
          (opt_resolved_sentinel_sites.contains(bname) || opt_partial_sentinel_sites.contains(bname)) &&
          !opt_sentinel_ret_recorded.contains(bname)) {
        out.ret_sites.push_back(ConcolicRetSite{site.insn_va, n.key.base.vpc,
                                                n.key.base.rsp ? std::optional<VA>(n.key.base.rsp) : std::nullopt,
                                                std::nullopt, "vm_exit_sentinel", opts.sentinel_va, ""});
      }
    }

    out.vm_exits = live_exits;
    std::sort(out.jump_indirect_sites.begin(), out.jump_indirect_sites.end(),
              [](const JumpIndirectSiteInfo& a, const JumpIndirectSiteInfo& b) { return a.site_id < b.site_id; });

    // Promote x86 entry function to `stdcall` / `fastcall` with stack args when every `vm_exit_sentinel`
    // agrees on a positive 4-byte-aligned `stack_top_delta` (skipped when custom `FuncAbiSpec` is set).
    if (arch == Arch::X86 && opts.fresh_stack && !opts.abi.is_custom() && out.vm_exits > 0) {
      std::optional<uint32_t> consistent_pop;
      bool pop_ok = true;
      uint32_t exit_count = 0;
      for (const auto& rs : out.ret_sites) {
        if (rs.outcome != "vm_exit_sentinel") continue;
        ++exit_count;
        if (!rs.stack_top_delta || *rs.stack_top_delta <= 0 || (*rs.stack_top_delta % 4) != 0 ||
            static_cast<uint64_t>(*rs.stack_top_delta) > kMaxStdcallPopBytes) {
          pop_ok = false;
          break;
        }
        const uint32_t pop_b = static_cast<uint32_t>(*rs.stack_top_delta);
        if (!consistent_pop) {
          consistent_pop = pop_b;
        } else if (*consistent_pop != pop_b) {
          pop_ok = false;
          break;
        }
      }
      if (pop_ok && consistent_pop && exit_count > 0 && exit_count == out.vm_exits) {
        llvm::Module& om = out_lm->module();
        if (llvm::Function* old_fn = om.getFunction(fname_);
            old_fn && !old_fn->isDeclaration() && old_fn->use_empty()) {
          const size_t orig_args = old_fn->arg_size();
          if (orig_args == 0 || orig_args == 2) {
            llvm::LLVMContext& oc = om.getContext();
            auto* i32_ty = llvm::Type::getInt32Ty(oc);
            const uint32_t extra_stack_args = *consistent_pop / 4u;
            std::vector<llvm::Type*> new_params(orig_args + extra_stack_args, i32_ty);
            auto* new_fty = llvm::FunctionType::get(old_fn->getReturnType(), new_params, false);
            const std::string orig_name = old_fn->getName().str();
            old_fn->setName("");
            llvm::Function* new_fn = llvm::Function::Create(new_fty, old_fn->getLinkage(), orig_name, &om);
            new_fn->setCallingConv(orig_args == 2 ? llvm::CallingConv::X86_FastCall : llvm::CallingConv::X86_StdCall);
            new_fn->addFnAttrs(llvm::AttrBuilder(oc, old_fn->getAttributes().getFnAttrs()));
            new_fn->addRetAttrs(llvm::AttrBuilder(oc, old_fn->getAttributes().getRetAttrs()));
            for (size_t ai = 0; ai < orig_args; ++ai) {
              old_fn->getArg(ai)->replaceAllUsesWith(new_fn->getArg(ai));
              new_fn->getArg(ai)->setName(old_fn->getArg(ai)->getName());
              if (orig_args == 2) new_fn->addParamAttr(ai, llvm::Attribute::InReg);
            }
            for (uint32_t si = 0; si < extra_stack_args; ++si) {
              new_fn->getArg(orig_args + si)->setName("stack_pop_" + std::to_string(si));
            }
            new_fn->splice(new_fn->end(), old_fn);
            old_fn->eraseFromParent();
          }
        }
      }
    }

    // Map live reachable dirty `WalkNode`s to surviving LLVM basic block names in `out_lm`
    // after `post_opt` (walking backwards over live `incoming` edges when `simplifycfg` merged
    // or eliminated a dirty block).
    if (llvm::Function* out_fn = out_lm->module().getFunction(fname_); out_fn && !out_fn->empty()) {
      std::unordered_set<std::string> surviving_bbs;
      surviving_bbs.reserve(out_fn->size());
      for (const llvm::BasicBlock& bb : *out_fn) {
        if (!bb.getName().empty()) {
          surviving_bbs.insert(bb.getName().str());
        }
      }
      const std::string entry_bb_name = out_fn->getEntryBlock().getName().str();
      std::set<std::string> dirty_bb_set;
      const auto& nid_to_bname = last_raw_lift_->node_id_to_bname;

      for (uint32_t nid : walk_->dirty_nodes()) {
        if (nid >= nodes.size() || nodes[nid].dead || !reachable[nid]) continue;
        if (nid == walk_->entry_node_id() && !entry_bb_name.empty()) {
          dirty_bb_set.insert(entry_bb_name);
        }
        if (nodes[nid].term.open_site) {
          if (auto sit = last_raw_lift_->site_id_to_bname.find(nodes[nid].term.open_site->site_id);
              sit != last_raw_lift_->site_id_to_bname.end() && surviving_bbs.contains(sit->second)) {
            dirty_bb_set.insert(sit->second);
          }
        }
        if (auto bit = nid_to_bname.find(nid); bit != nid_to_bname.end() && surviving_bbs.contains(bit->second)) {
          dirty_bb_set.insert(bit->second);
          continue;
        }
        std::deque<uint32_t> bq;
        std::unordered_set<uint32_t> vis;
        bq.push_back(nid);
        vis.insert(nid);
        while (!bq.empty()) {
          const uint32_t cur = bq.front();
          bq.pop_front();
          bool reached_entry_pred = (cur == walk_->entry_node_id());
          for (const WalkIncoming& inc : nodes[cur].incoming) {
            if (inc.from_node == EvalWalk::kSyntheticEntryPred) {
              reached_entry_pred = true;
              continue;
            }
            const uint32_t pred = inc.from_node;
            if (pred >= nodes.size() || nodes[pred].dead || !reachable[pred]) continue;
            if (auto pbit = nid_to_bname.find(pred);
                pbit != nid_to_bname.end() && surviving_bbs.contains(pbit->second)) {
              dirty_bb_set.insert(pbit->second);
              continue;
            }
            if (vis.insert(pred).second) {
              bq.push_back(pred);
            }
          }
          if (reached_entry_pred && !entry_bb_name.empty()) {
            dirty_bb_set.insert(entry_bb_name);
          }
        }
      }
      out.dirty_blocks.assign(dirty_bb_set.begin(), dirty_bb_set.end());
    }

    last_report_full_opt_ = (env_->opts().post_opt.level == ConcolicOptLevel::Full);
    last_overlay_fp_ = compute_overlay_fingerprint(env_->overlay());
    out.walk_profile = build_walk_profile(*walk_, *env_, out, reachable, hit_refine_block_cap_);
    out.module = std::move(out_lm);
    out.session = std::move(self_sess);
    return out;
  }

  std::unique_ptr<EvalWalkEnv> env_;
  std::unique_ptr<EvalWalk> walk_;
  std::string fname_;
  std::optional<EvalLiftResult> last_raw_lift_;
  std::unordered_map<std::string, uint64_t> last_bname_to_site_id_;
  bool hit_refine_block_cap_ = false;
  bool last_report_full_opt_ = false;
  uint64_t last_overlay_fp_ = 0;
};

}  // namespace karyo::concolic

namespace karyo {

struct ConcolicSession {
  std::unique_ptr<concolic::ExplorerSession> impl;
  std::atomic<bool> consumed{false};
};

struct ConcolicExplorer::Impl {
  std::unordered_map<VA, std::shared_ptr<const concolic::CachedBlock>> block_cache;
  uint64_t overlay_fp = 0;

  void sync_overlay(const OverlayMap& ov) {
    const uint64_t fp = concolic::compute_overlay_fingerprint(ov);
    if (fp != overlay_fp) {
      block_cache.clear();
      overlay_fp = fp;
    }
  }
};

ConcolicExplorer::ConcolicExplorer(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh)
    : image_(image), disasm_(disasm), sleigh_(sleigh), impl_(std::make_unique<Impl>()) {}

ConcolicExplorer::~ConcolicExplorer() = default;

void ConcolicExplorer::clear_cache() {
  impl_->block_cache.clear();
  impl_->overlay_fp = 0;
}

size_t ConcolicExplorer::cached_block_count() const {
  return impl_->block_cache.size();
}

ConcolicReport ConcolicExplorer::explore(const OverlayMap& overlay, const ConcolicOptions& opts) {
  if (opts.entry_va == 0) {
    throw std::invalid_argument("ConcolicExplorer::explore requires a non-zero entry_va");
  }
  impl_->sync_overlay(overlay);
  auto sess = std::make_shared<ConcolicSession>();
  sess->impl = std::make_unique<concolic::ExplorerSession>(image_, disasm_, sleigh_, overlay, opts, impl_->block_cache);
  return sess->impl->run(sess);
}

ConcolicReport ConcolicExplorer::resume(const OverlayMap& overlay, std::shared_ptr<ConcolicSession> session,
                                        const ConcolicResumeOptions& resume_opts) {
  if (!session || session->consumed.exchange(true) || !session->impl) {
    throw std::invalid_argument(
        "ConcolicExplorer::resume: session is null or was already consumed by a prior resume call");
  }
  if (resume_opts.updated_options && resume_opts.updated_options->entry_va != 0 &&
      resume_opts.updated_options->entry_va != session->impl->entry_va()) {
    session->consumed.store(false);
    throw std::invalid_argument("ConcolicExplorer::resume: updated_options.entry_va does not match session entry_va");
  }
  if (resume_opts.updated_options && resume_opts.updated_options->abi != session->impl->abi()) {
    session->consumed.store(false);
    throw std::invalid_argument("ConcolicExplorer::resume: updated_options.abi does not match session abi");
  }
  impl_->sync_overlay(overlay);
  auto next_sess = std::make_shared<ConcolicSession>();
  next_sess->impl = std::move(session->impl);
  next_sess->impl->rebind_host(sleigh_, impl_->block_cache);
  return next_sess->impl->resume(overlay, resume_opts, next_sess);
}

std::vector<ConcolicReport> ConcolicExplorer::explore_batch(const OverlayMap& overlay,
                                                            const std::vector<ConcolicOptions>& batch_opts) {
  for (const auto& opts : batch_opts) {
    if (opts.entry_va == 0) {
      throw std::invalid_argument("ConcolicExplorer::explore_batch requires non-zero entry_va");
    }
  }
  impl_->sync_overlay(overlay);
  const size_t n = batch_opts.size();
  std::vector<ConcolicReport> out(n);
  if (n <= 1) {
    if (n == 1) {
      out[0] = explore(overlay, batch_opts[0]);
    }
    return out;
  }

  const unsigned hw = std::thread::hardware_concurrency();
  const size_t num_workers = std::min<size_t>(n, std::min<size_t>(4, hw ? hw : 4));
  std::vector<std::unordered_map<VA, std::shared_ptr<const concolic::CachedBlock>>> worker_caches(num_workers);
  for (size_t w = 0; w < num_workers; ++w) {
    worker_caches[w] = impl_->block_cache;
  }

  std::atomic<size_t> next_idx{0};
  std::exception_ptr first_err;
  std::mutex err_mu;
  std::vector<std::thread> threads;
  threads.reserve(num_workers);

  for (size_t w = 0; w < num_workers; ++w) {
    threads.emplace_back([&, w]() {
      try {
        SleighEngine worker_sleigh(image_.arch());
        auto& wcache = worker_caches[w];
        while (true) {
          const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= n) break;
          auto sess = std::make_shared<ConcolicSession>();
          sess->impl = std::make_unique<concolic::ExplorerSession>(image_, disasm_, worker_sleigh, overlay,
                                                                   batch_opts[idx], wcache);
          out[idx] = sess->impl->run(sess);
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
    });
  }
  for (auto& t : threads)
    t.join();
  if (first_err) std::rethrow_exception(first_err);

  for (auto& wcache : worker_caches) {
    for (auto& [va, cb] : wcache) {
      impl_->block_cache.try_emplace(va, std::move(cb));
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (out[i].session && out[i].session->impl) {
      out[i].session->impl->rebind_host(sleigh_, impl_->block_cache);
    }
  }
  return out;
}

}  // namespace karyo
