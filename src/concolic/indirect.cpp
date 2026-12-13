#include "post_opt.hpp"
#include "session.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <algorithm>
#include <deque>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace karyo::concolic {

namespace {

void run_fast_clone_opt(llvm::Module& m) {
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
  constexpr const char* kFastClonePasses =
      "function(simplifycfg,sroa,early-cse,instcombine<max-iterations=4>,adce,sroa,sccp,gvn,"
      "correlated-propagation,simplifycfg)";
  if (auto err = pb.parsePassPipeline(mpm, kFastClonePasses)) {
    llvm::consumeError(std::move(err));
    pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O1).run(m, mam);
  } else {
    mpm.run(m, mam);
  }
}

void anchor_dynamic_store_arenas_in_clone(llvm::Module& cloned, llvm::Function& cfn,
                                          const std::vector<MemoryArenaSpec>& arenas, int stack_alloca_idx) {
  bool has_dyn_store = false;
  for (const llvm::BasicBlock& bb : cfn) {
    for (const llvm::Instruction& inst : bb) {
      if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        if (st->getPointerAddressSpace() == kTargetAS && !llvm::isa<llvm::Constant>(st->getPointerOperand())) {
          has_dyn_store = true;
          break;
        }
      }
    }
    if (has_dyn_store) break;
  }
  if (!has_dyn_store) return;

  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned.getContext()),
                                          {llvm::PointerType::get(cloned.getContext(), 0)}, false);
  auto keep_fn = cloned.getOrInsertFunction(intrinsics::kSymKeepCloneArena, keep_ty);
  for (llvm::Instruction& inst : cfn.getEntryBlock()) {
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (!ai) continue;
    for (size_t i = 0; i < arenas.size(); ++i) {
      if (static_cast<int>(i) == stack_alloca_idx || arenas[i].size == 0) continue;
      std::string aname =
          arenas[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(arenas[i].name);
      if (ai->getName() == aname) {
        llvm::IRBuilder<> kb(ai->getNextNode());
        kb.CreateCall(keep_fn, {ai});
        break;
      }
    }
  }
}

std::optional<std::pair<VA, bool>> resolve_probed_rsp(llvm::Value* v, const llvm::AllocaInst* cstack, VA stack_base,
                                                      const llvm::DataLayout& dl, int depth = 0) {
  if (!v || depth > 8) return std::nullopt;
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v); ci && ci->getBitWidth() <= 64) {
    return std::make_pair(ci->getZExtValue(), false);
  }
  if (!cstack) return std::nullopt;
  if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v)) {
    if (!ir::is_full_width_ptrtoint(pti, dl)) return std::nullopt;
    llvm::APInt ap_off = ir::gep_offset_apint(dl, pti->getPointerOperand());
    llvm::Value* base = pti->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, ap_off, true);
    if (base == cstack) {
      return std::make_pair(stack_base + static_cast<uint64_t>(ap_off.getSExtValue()), true);
    }
    return std::nullopt;
  }
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bo->getOpcode() == llvm::Instruction::Add) {
      for (unsigned side = 0; side < 2; ++side) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(side)); ci && ci->getBitWidth() <= 64) {
          if (auto base_r = resolve_probed_rsp(bo->getOperand(1 - side), cstack, stack_base, dl, depth + 1);
              base_r && base_r->second) {
            return std::make_pair(base_r->first + static_cast<uint64_t>(ci->getSExtValue()), true);
          }
        }
      }
    } else if (bo->getOpcode() == llvm::Instruction::Sub) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); ci && ci->getBitWidth() <= 64) {
        if (auto base_r = resolve_probed_rsp(bo->getOperand(0), cstack, stack_base, dl, depth + 1);
            base_r && base_r->second) {
          return std::make_pair(base_r->first - static_cast<uint64_t>(ci->getSExtValue()), true);
        }
      }
    }
  }
  return std::nullopt;
}

bool collect_exec_finite_targets(llvm::Value* target_expr, const OverlayMap& overlay,
                                 const std::vector<std::pair<VA, VA>>& exec_ranges, VA sentinel_va,
                                 const std::unordered_map<VA, IATImportBinding>& synth_imports,
                                 std::vector<VA>& out_vas) {
  FiniteDomainOptions fd_opts;
  fd_opts.strict_01 = true;
  fd_opts.max_leaves = 14;
  fd_opts.max_targets = 64;
  fd_opts.reject_undef_poison_freeze = true;
  FiniteTargets ft = collect_finite_targets(target_expr, fd_opts);
  if (!ft.is_proven()) return false;

  std::vector<VA> raw;
  raw.reserve(ft.values.size());
  for (const llvm::APInt& ap : ft.values) {
    if (ap.getActiveBits() > 64) return false;
    raw.push_back(static_cast<VA>(ap.getZExtValue()));
  }
  for (VA va : raw) {
    bool valid = (va == sentinel_va) || synth_imports.contains(va) ||
                 (in_va_ranges(va, exec_ranges) && overlay.is_mapped(va, 1));
    if (!valid) {
      out_vas.clear();
      return false;
    }
    out_vas.push_back(va);
  }
  return !out_vas.empty();
}

bool is_ret_like_tail(const llvm::CallInst* call) {
  const llvm::BasicBlock* pbb = call->getParent();
  if (!pbb) return false;
  for (const llvm::Instruction* cur = call->getNextNode(); cur != nullptr; cur = cur->getNextNode()) {
    if (llvm::isa<llvm::ReturnInst>(cur)) return true;
    if (auto* br = llvm::dyn_cast<llvm::BranchInst>(cur)) {
      if (!br->isUnconditional()) return false;
      const llvm::BasicBlock* dst = br->getSuccessor(0);
      for (const auto& di : *dst) {
        if (!llvm::isa<llvm::PHINode>(&di) && !llvm::isa<llvm::ReturnInst>(&di)) return false;
      }
      return llvm::isa<llvm::ReturnInst>(dst->getTerminator());
    }
    if (cur->mayHaveSideEffects() || cur->mayReadOrWriteMemory()) return false;
  }
  return false;
}

}  // namespace

void ExplorerSession::recover_constant_rsp_for_sites(const std::unordered_set<std::string>& candidate_sites) {
  if (!opts_.indirect.recover_rsp_on_resume || candidate_sites.empty() || out_fn_->size() > 8192) return;
  auto rsp_it = reg_by_name_.find(sp_reg_name_);
  if (rsp_it == reg_by_name_.end()) return;
  auto [rsp_coff, rsp_sz] = rsp_it->second;

  std::unordered_set<std::string> probe_sites;
  for (const std::string& bname : candidate_sites) {
    auto sit = indirect_sites_.find(bname);
    if (sit != indirect_sites_.end() && !sit->second.st.reg_known.known(rsp_coff, rsp_sz)) {
      probe_sites.insert(bname);
    }
  }
  if (probe_sites.empty()) return;

  auto cloned = llvm::CloneModule(*mod_);
  auto* cfn = cloned->getFunction(out_fn_->getName());
  if (!cfn) return;
  llvm::AllocaInst* cregs = nullptr;
  llvm::AllocaInst* cstack = nullptr;
  std::string stk_name;
  if (stack_alloca_idx_ >= 0 && static_cast<size_t>(stack_alloca_idx_) < arenas_.size()) {
    stk_name = arenas_[stack_alloca_idx_].name.empty() ? ("karyo_arena_" + std::to_string(stack_alloca_idx_))
                                                       : sanitize_ident(arenas_[stack_alloca_idx_].name);
  }
  for (auto& I : cfn->getEntryBlock()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
      if (ai->getName() == "karyo_regs") {
        cregs = ai;
      } else if (!stk_name.empty() && ai->getName() == stk_name) {
        cstack = ai;
      }
    }
  }
  if (!cregs) return;

  if (opts_.memory.symbolic_store_invalidates_stack) {
    anchor_dynamic_store_arenas_in_clone(*cloned, *cfn, arenas_, stack_alloca_idx_);
  }

  auto* ciptr_ty = llvm::Type::getIntNTy(cloned->getContext(), ptr_bits_);
  auto* probe_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned->getContext()), {ciptr_ty}, false);
  auto probe_fn = cloned->getOrInsertFunction(intrinsics::kSymRspProbe, probe_ty);
  for (auto& cbb : *cfn) {
    for (auto& I : cbb) {
      auto* call = llvm::dyn_cast<llvm::CallInst>(&I);
      if (!call) continue;
      auto* md = call->getMetadata(intrinsics::kMdSite);
      if (!md || md->getNumOperands() < 1) continue;
      auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0));
      if (!mds) continue;
      std::string bname = mds->getString().str();
      if (!probe_sites.contains(bname)) continue;
      llvm::IRBuilder<> pb(call);
      auto* gep = pb.CreateInBoundsGEP(pb.getInt8Ty(), cregs, pb.getInt64(rsp_coff));
      auto* ld = pb.CreateLoad(ciptr_ty, gep);
      auto* pcall = pb.CreateCall(probe_fn, {ld});
      pcall->setMetadata(intrinsics::kMdRspSite,
                         llvm::MDNode::get(cloned->getContext(), llvm::MDString::get(cloned->getContext(), bname)));
    }
  }

  run_fast_clone_opt(*cloned);

  const VA cstack_base = (stack_alloca_idx_ >= 0 && static_cast<size_t>(stack_alloca_idx_) < arenas_.size())
                             ? arenas_[stack_alloca_idx_].base_va
                             : opts_.stack_base;
  const llvm::DataLayout& cdl = cloned->getDataLayout();
  std::unordered_map<std::string, std::pair<bool, std::optional<std::pair<VA, bool>>>> probed;
  for (auto& cbb : *cfn) {
    for (auto& I : cbb) {
      auto* call = llvm::dyn_cast<llvm::CallInst>(&I);
      if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != intrinsics::kSymRspProbe) {
        continue;
      }
      auto* md = call->getMetadata(intrinsics::kMdRspSite);
      if (!md || md->getNumOperands() < 1) continue;
      auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0));
      if (!mds) continue;
      auto& entry = probed[mds->getString().str()];
      if (!entry.second.has_value() && !entry.first) entry.first = true;
      if (!entry.first) continue;
      auto res_rsp = resolve_probed_rsp(call->getArgOperand(0), cstack, cstack_base, cdl);
      if (!res_rsp) {
        entry.first = false;
        entry.second.reset();
        continue;
      }
      if (!entry.second.has_value()) {
        entry.second = *res_rsp;
      } else if (*entry.second != *res_rsp) {
        entry.first = false;
        entry.second.reset();
      }
    }
  }
  for (const auto& [bname, pr] : probed) {
    if (!pr.first || !pr.second.has_value()) continue;
    auto sit = indirect_sites_.find(bname);
    if (sit == indirect_sites_.end()) continue;
    VA val = pr.second->first;
    bool from_stack = pr.second->second;
    llvm::APInt rsp_ap(rsp_sz * 8, val);
    store_le_apint(sit->second.st.regs.data() + rsp_coff, rsp_ap, rsp_sz);
    sit->second.st.reg_known.mark(rsp_coff, rsp_sz, true);
    erase_overlapping_twoval(sit->second.st.reg_twoval, rsp_coff, rsp_sz);
    erase_overlapping_range(sit->second.st.reg_stack_ptr, rsp_coff, rsp_sz);
    if (opts_.fresh_stack && from_stack) {
      sit->second.st.reg_stack_ptr[rsp_coff] = {rsp_sz, 1};
    }
    if (opts_.fresh_stack) {
      sit->second.st.reg_stack_taint.mark(rsp_coff, rsp_sz, from_stack || is_local_stack_va(val));
    }
  }
}

ConcolicReport ExplorerSession::resume(const OverlayMap& overlay, const ConcolicResumeOptions& resume_opts,
                                       std::shared_ptr<ConcolicSession> self_sess) {
  overlay_ = overlay;
  summary_cache_.clear();
  leaf_inline_cache_.clear();
  if (resume_opts.updated_options) {
    const ConcolicOptions& u = *resume_opts.updated_options;
    opts_.call_boundary = u.call_boundary;
    opts_.node_key = u.node_key;
    opts_.budgets = u.budgets;
    opts_.post_opt = u.post_opt;
    opts_.fork_policy = u.fork_policy;
    opts_.memory.writable_image_unknown = u.memory.writable_image_unknown;
    opts_.memory.symbolic_store_invalidates_writable = u.memory.symbolic_store_invalidates_writable;
    opts_.memory.symbolic_store_invalidates_stack = u.memory.symbolic_store_invalidates_stack;
    opts_.indirect = u.indirect;
    opts_.concrete_tsc = u.concrete_tsc;
    opts_.concrete_cpuid = u.concrete_cpuid;
  }

  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  std::unordered_set<std::string> pending_rsp_sites;

  if (!resume_opts.prune_dead_sites.empty()) {
    prune_dead_sites_and_peel(resume_opts.prune_dead_sites, resume_opts.site_targets, resume_opts.site_targets_by_name);
  }

  // Plan 0: Direct per-site target injection (`site_targets` / `site_targets_by_name`).
  std::vector<IndirectTargetSet> direct_tsets;
  std::unordered_set<std::string> plan0_bnames;
  if (!resume_opts.site_targets.empty() || !resume_opts.site_targets_by_name.empty()) {
    std::map<std::string, std::vector<VA>> merged_by_bn;
    std::map<std::string, std::unordered_set<VA>> seen_by_bn;
    auto merge_site = [&](const std::string& bn, const std::vector<VA>& vas) {
      if (vas.empty() || !indirect_sites_.contains(bn)) return;
      auto& dst = merged_by_bn[bn];
      auto& seen = seen_by_bn[bn];
      for (VA v : vas) {
        if (seen.insert(v).second) dst.push_back(v);
      }
    };
    for (const auto& [sid, vas] : resume_opts.site_targets) {
      if (auto it = site_id_to_bname_.find(sid); it != site_id_to_bname_.end()) {
        merge_site(it->second, vas);
      }
    }
    for (const auto& [bn, vas] : resume_opts.site_targets_by_name) {
      merge_site(bn, vas);
    }
    for (auto& [bn, vas] : merged_by_bn) {
      if (vas.empty()) continue;
      pending_rsp_sites.insert(bn);
      plan0_bnames.insert(bn);
      IndirectTargetSet ts;
      ts.block_name = bn;
      ts.insn_va = indirect_sites_[bn].insn_va;
      ts.targets = std::move(vas);
      ts.complete = true;
      direct_tsets.push_back(std::move(ts));
    }
  }

  // If `updated_options` removed a previously-deferred VA from `defer_vas`, resume those
  // paused deferred sites unless already explicitly scheduled in Plan 0.
  if (resume_opts.updated_options) {
    for (const auto& [bn, site] : indirect_sites_) {
      if (site.target_kind != "deferred" || plan0_bnames.contains(bn)) continue;
      llvm::Value* tv = site.target_expr ? site.target_expr : (site.call ? site.call->getArgOperand(0) : nullptr);
      auto* ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(tv);
      if (!ci) continue;
      VA tgt_va = ci->getZExtValue();
      if (opts_.call_boundary.defer_vas.contains(tgt_va)) continue;
      pending_rsp_sites.insert(bn);
      plan0_bnames.insert(bn);
      IndirectTargetSet ts;
      ts.block_name = bn;
      ts.insn_va = site.insn_va;
      ts.targets = {tgt_va};
      ts.complete = true;
      direct_tsets.push_back(std::move(ts));
    }
  }

  // Plan 1: Identify open `indirect_sites_` matched by updated `force_succ[insn_va]` entries.
  std::vector<std::string> force_keys;
  std::unordered_set<std::string> plan1_bnames;
  for (const auto& [bname, site] : indirect_sites_) {
    if (site.is_tail_call() || site.target_kind == "deferred" || plan0_bnames.contains(bname)) continue;
    auto fit = opts_.call_boundary.force_succ.find(site.insn_va);
    if (fit == opts_.call_boundary.force_succ.end() || fit->second.empty()) continue;
    bool has_new =
        std::any_of(fit->second.begin(), fit->second.end(), [&](VA va) { return !site.forced_cases.contains(va); });
    if (has_new) {
      force_keys.push_back(bname);
      plan1_bnames.insert(bname);
      pending_rsp_sites.insert(bname);
    }
  }

  // Plan 2: Harvest finite indirect jump & indirect call+ret targets folded in `resume_opts.resume_module`.
  auto is_already_planned = [&](const std::string& bn) {
    auto it = indirect_sites_.find(bn);
    return plan0_bnames.contains(bn) || plan1_bnames.contains(bn) ||
           (it != indirect_sites_.end() && it->second.target_kind == "deferred");
  };
  std::vector<IndirectTargetSet> resume_tsets;
  if (const LiftedModule* cleaned = resume_opts.resume_module.get()) {
    std::unordered_map<std::string, std::pair<bool, std::vector<VA>>> per_site;
    for (const llvm::Function& cfn : cleaned->module()) {
      if (cfn.isDeclaration()) continue;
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
            if (call->arg_size() >= 3) {
              if (auto* csid = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2))) {
                ji_site_id = csid->getZExtValue();
              }
            }
          } else if (!call->getCalledFunction() && is_ret_like_tail(call)) {
            if (llvm::Value* iv = ir::unwrap_inttoptr_operand(call->getCalledOperand())) {
              is_ind_tail = true;
              target_expr = iv;
            }
          }
          if (!target_expr) continue;

          std::vector<std::string> matched_bnames;
          // Prefer metadata-proof explicit `site_id` operand first.
          if (ji_site_id != 0) {
            if (auto id_it = site_id_to_bname_.find(ji_site_id); id_it != site_id_to_bname_.end()) {
              if (indirect_sites_.contains(id_it->second) && !is_already_planned(id_it->second)) {
                matched_bnames.push_back(id_it->second);
              }
            }
          }
          if (matched_bnames.empty()) {
            if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
              if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
                std::string bn = mds->getString().str();
                if (indirect_sites_.contains(bn) && !is_already_planned(bn)) {
                  matched_bnames.push_back(bn);
                }
              }
            }
          }
          if (matched_bnames.empty()) {
            size_t tail_site_count = 0;
            for (const auto& [bn, s] : indirect_sites_) {
              if (s.is_tail_call() && !is_already_planned(bn)) ++tail_site_count;
            }
            for (const auto& [bn, s] : indirect_sites_) {
              if (is_already_planned(bn)) continue;
              if (is_ji && !s.is_tail_call() && s.parent_sw == nullptr && ji_insn_va != 0 && s.insn_va == ji_insn_va) {
                matched_bnames.push_back(bn);
              } else if (is_ind_tail && s.is_tail_call() && tail_site_count == 1) {
                matched_bnames.push_back(bn);
              }
            }
          }
          if (matched_bnames.empty()) continue;

          std::vector<VA> exec_tgts;
          bool finite_ok = collect_exec_finite_targets(target_expr, overlay_, exec_ranges_, opts_.sentinel_va,
                                                       synth_imports_, exec_tgts);
          for (const std::string& bn : matched_bnames) {
            auto& entry = per_site[bn];
            if (entry.second.empty() && !entry.first) entry.first = true;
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

    for (auto& [bn, pr] : per_site) {
      if (!pr.first || pr.second.empty()) continue;
      std::sort(pr.second.begin(), pr.second.end());
      pr.second.erase(std::unique(pr.second.begin(), pr.second.end()), pr.second.end());
      pending_rsp_sites.insert(bn);
      IndirectTargetSet its;
      its.block_name = bn;
      its.insn_va = indirect_sites_[bn].insn_va;
      its.targets = std::move(pr.second);
      its.complete = true;
      resume_tsets.push_back(std::move(its));
    }
  }

  // Recover constant RSP only for sites actually scheduled to expand in this resume call.
  recover_constant_rsp_for_sites(pending_rsp_sites);

  bool any_expanded = false;
  std::vector<PendingCycleSwitch> pending_cycles;
  if (!direct_tsets.empty() && expand_target_sets(direct_tsets, &pending_cycles, /*allow_deferred=*/true)) {
    any_expanded = true;
  }

  // Apply `force_succ` expansions (preserving open SwitchInst default fallback).
  for (const auto& bname : force_keys) {
    auto sit = indirect_sites_.find(bname);
    if (sit == indirect_sites_.end() || sit->second.is_tail_call() || sit->second.target_kind == "deferred") continue;
    auto fit = opts_.call_boundary.force_succ.find(sit->second.insn_va);
    if (fit == opts_.call_boundary.force_succ.end() || fit->second.empty()) continue;

    std::vector<VA> new_vas;
    std::unordered_set<VA> dedup;
    for (VA va : fit->second) {
      if (!sit->second.forced_cases.contains(va) && dedup.insert(va).second) {
        new_vas.push_back(va);
      }
    }
    if (new_vas.empty()) continue;

    auto emit_forced_case = [&](const std::string& base_nm, const NodeKey& fnk, VA insn_va_x,
                                const ConcolicState& base_st, IndirectXferKind xfer_kind_x, VA call_next_x,
                                const std::optional<RetSiteMeta>& ret_meta_x, VA tgt_va) -> llvm::BasicBlock* {
      llvm::BasicBlock* case_bb =
          llvm::BasicBlock::Create(*ctx_, base_nm + ".fcase_" + std::to_string(tgt_va), out_fn_);
      node_fork_bbs_[fnk].push_back(case_bb);
      llvm::IRBuilder<> cb(case_bb);
      SymVal case_sv{llvm::ConstantInt::get(iptr_ty, tgt_va), llvm::APInt(ptr_bits_, tgt_va)};
      ExecStep cs;
      cs.dst_bb = case_bb;
      cs.cur_insn_va = insn_va_x;
      cs.cur_insn_next_va = call_next_x;
      cs.st = base_st;
      cs.st.branch_tag = 0;
      handle_control_transfer(cs, case_sv, xfer_kind_x, fnk, cb, ret_meta_x);
      return case_bb;
    };

    if (sit->second.parent_sw != nullptr) {
      llvm::SwitchInst* sw = sit->second.parent_sw;
      NodeKey fnk = sit->second.from_nk;
      VA insn_va_x = sit->second.insn_va;
      ConcolicState base_st = sit->second.st;
      IndirectXferKind xfer_kind_x = sit->second.xfer_kind;
      VA call_next_x = sit->second.call_next_va;
      std::optional<RetSiteMeta> ret_meta_x = sit->second.ret_meta;
      std::string base_nm = sit->second.base_bb_name;
      for (VA v : new_vas) {
        sit->second.forced_cases.insert(v);
      }
      for (VA tgt_va : new_vas) {
        llvm::BasicBlock* case_bb =
            emit_forced_case(base_nm, fnk, insn_va_x, base_st, xfer_kind_x, call_next_x, ret_meta_x, tgt_va);
        sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
      }
      any_expanded = true;
    } else {
      JumpIndirectSite site = std::move(sit->second);
      site_id_to_bname_.erase(site.site_id);
      indirect_sites_.erase(sit);
      erase_ret_sites_for_site_bname(bname);
      llvm::BasicBlock* bb = site.bb;
      llvm::CallInst* jcall = site.call;
      llvm::Value* target_val = site.target_expr ? site.target_expr : jcall->getArgOperand(0);
      erase_from_inst_to_block_end(bb, jcall);

      std::string base_nm = bb->getName().str();
      std::vector<std::pair<VA, llvm::BasicBlock*>> cases;
      cases.reserve(new_vas.size());
      for (VA tgt_va : new_vas) {
        cases.emplace_back(tgt_va, emit_forced_case(base_nm, site.from_nk, site.insn_va, site.st, site.xfer_kind,
                                                    site.call_next_va, site.ret_meta, tgt_va));
      }
      create_open_indirect_switch_from_cases(bb, target_val, site.insn_va, site.xfer_kind, site.from_nk, site.st, cases,
                                             site.target_kind, site.two_vals, site.call_next_va, site.ret_meta);
      any_expanded = true;
    }
  }

  if (!resume_tsets.empty() && expand_target_sets(resume_tsets, &pending_cycles)) {
    any_expanded = true;
  }

  if (!pending_cycles.empty()) {
    drain_worklist_only();
    finalize_pending_cycle_switches(pending_cycles);
  }
  drain_worklist_and_resolve_indirect(/*allow_resolution=*/any_expanded);
  return build_report(std::move(self_sess));
}

void ExplorerSession::finalize_pending_cycle_switches(const std::vector<PendingCycleSwitch>& pending_cycles) {
  for (const auto& pcs : pending_cycles) {
    auto sit = indirect_sites_.find(pcs.def_bname);
    if (sit == indirect_sites_.end()) continue;
    llvm::BasicBlock* def_bb = sit->second.bb;
    llvm::Value* orig_def_v = pcs.def_bb;
    if (!orig_def_v || orig_def_v != def_bb) {
      continue;
    }
    llvm::DenseSet<const llvm::BasicBlock*> live_ancestors;
    for (const llvm::WeakVH& avh : pcs.ancestors) {
      if (auto* abb = llvm::dyn_cast_or_null<llvm::BasicBlock>(static_cast<llvm::Value*>(avh))) {
        live_ancestors.insert(abb);
      }
    }
    bool closes_cycle = false;
    if (!live_ancestors.empty() && !pcs.case_bbs.empty()) {
      llvm::DenseSet<const llvm::BasicBlock*> vis;
      std::deque<const llvm::BasicBlock*> q;
      for (const llvm::WeakVH& cvh : pcs.case_bbs) {
        if (auto* cbb = llvm::dyn_cast_or_null<llvm::BasicBlock>(static_cast<llvm::Value*>(cvh))) {
          if (vis.insert(cbb).second) q.push_back(cbb);
        }
      }
      while (!q.empty() && !closes_cycle) {
        const llvm::BasicBlock* cur = q.front();
        q.pop_front();
        if (!cur->getTerminator()) continue;
        for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
          if (succ == def_bb) continue;
          if (live_ancestors.contains(succ)) {
            closes_cycle = true;
            break;
          }
          if (vis.insert(succ).second) q.push_back(succ);
        }
      }
    }
    if (closes_cycle) continue;

    llvm::SwitchInst* sw = sit->second.parent_sw;
    NodeKey fnk = sit->second.from_nk;
    site_id_to_bname_.erase(sit->second.site_id);
    indirect_sites_.erase(sit);
    erase_ret_sites_for_site_bname(pcs.def_bname);

    if (!pcs.was_existing_sw && sw && sw->getNumCases() == 1) {
      llvm::BasicBlock* parent_bb = sw->getParent();
      llvm::BasicBlock* only_case = sw->case_begin()->getCaseSuccessor();
      sw->eraseFromParent();
      llvm::IRBuilder<> pb(parent_bb);
      pb.CreateBr(only_case);
      if (auto fit = node_fork_bbs_.find(fnk); fit != node_fork_bbs_.end()) {
        fit->second.erase(std::remove(fit->second.begin(), fit->second.end(), def_bb), fit->second.end());
      }
      if (!def_bb->empty()) {
        erase_from_inst_to_block_end(def_bb, &def_bb->front());
      }
      def_bb->eraseFromParent();
    } else {
      if (!def_bb->empty()) {
        erase_from_inst_to_block_end(def_bb, &def_bb->front());
      }
      llvm::IRBuilder<> dfb(def_bb);
      emit_trap_terminator(dfb);
    }
  }
}

bool ExplorerSession::expand_target_sets(const std::vector<IndirectTargetSet>& tsets,
                                         std::vector<PendingCycleSwitch>* pending_cycles, bool allow_deferred) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  bool expanded = false;
  for (const auto& tset : tsets) {
    if (!tset.complete || tset.targets.empty()) continue;
    auto sit = indirect_sites_.find(tset.block_name);
    if (sit == indirect_sites_.end()) continue;
    if (!allow_deferred && sit->second.target_kind == "deferred") continue;
    if (!sit->second.is_call_xfer()) {
      bool all_valid = std::all_of(tset.targets.begin(), tset.targets.end(), [&](VA va) {
        return va == opts_.sentinel_va || synth_imports_.contains(va) ||
               opts_.call_boundary.callee_effects.contains(va) || opts_.call_boundary.noop_vas.contains(va) ||
               (in_va_ranges(va, exec_ranges_) && overlay_.is_mapped(va, 1));
      });
      if (!all_valid) continue;
    }

    if (sit->second.is_tail_call()) {
      // Only convert a speculative tail-call into internal CFG edges when every target classifies
      // as InternalCode (e.g. VM1 -> VM2 transition via `popfq; ret`).
      bool all_internal = std::all_of(tset.targets.begin(), tset.targets.end(), [&](VA va) {
        CallEffect dummy_eff;
        return classify_target(sit->second.st, true, va, /*is_call_or_jmp_out=*/false, dummy_eff) ==
               TargetKind::InternalCode;
      });
      if (!all_internal) continue;
    }

    JumpIndirectSite site = std::move(sit->second);
    const bool site_was_deferred = (site.target_kind == "deferred");
    site_id_to_bname_.erase(site.site_id);
    indirect_sites_.erase(sit);
    {
      auto& saved = expanded_node_targets_[site.from_nk];
      for (VA tva : tset.targets) {
        if (std::find(saved.begin(), saved.end(), tva) == saved.end()) {
          saved.push_back(tva);
        }
      }
    }
    if (!site.is_tail_call() && site.insn_va != 0) {
      auto& dst_vec = rep_.resolved_indirect[site.insn_va];
      for (VA tva : tset.targets) {
        if (std::find(dst_vec.begin(), dst_vec.end(), tva) == dst_vec.end()) {
          dst_vec.push_back(tva);
        }
      }
    }
    llvm::BasicBlock* bb = site.bb;
    llvm::CallInst* jcall = site.call;
    llvm::Value* target_val = site.target_expr ? site.target_expr : jcall->getArgOperand(0);
    const IndirectXferKind eff_kind =
        site.is_tail_call() ? (site.ret_meta ? IndirectXferKind::Ret : IndirectXferKind::Jmp) : site.xfer_kind;

    auto emit_case_transfer = [&](llvm::BasicBlock* target_bb, VA tgt_va, llvm::IRBuilder<>& cb) {
      ConcolicState case_st = site.st;
      case_st.branch_tag = 0;
      SymVal case_sv{llvm::ConstantInt::get(iptr_ty, tgt_va), llvm::APInt(ptr_bits_, tgt_va)};
      ExecStep cs;
      cs.dst_bb = target_bb;
      cs.cur_insn_va = site.insn_va;
      cs.cur_insn_next_va = site.is_call_xfer() ? site.call_next_va : 0;
      cs.st = std::move(case_st);
      handle_control_transfer(cs, case_sv, eff_kind, site.from_nk, cb, site.ret_meta,
                              /*bypass_defer=*/allow_deferred && site_was_deferred);
    };

    auto collect_ancestors = [&](const llvm::BasicBlock* start) {
      llvm::DenseSet<const llvm::BasicBlock*> anc;
      std::deque<const llvm::BasicBlock*> bq;
      anc.insert(start);
      bq.push_back(start);
      while (!bq.empty()) {
        const llvm::BasicBlock* cur = bq.front();
        bq.pop_front();
        for (const llvm::BasicBlock* pred : llvm::predecessors(cur)) {
          if (anc.insert(pred).second) bq.push_back(pred);
        }
      }
      return anc;
    };
    const bool check_cycle = !site.is_call_xfer() && !llvm::isa<llvm::ConstantInt>(target_val);
    const llvm::DenseSet<const llvm::BasicBlock*> ancestors =
        check_cycle ? collect_ancestors(bb) : llvm::DenseSet<const llvm::BasicBlock*>{};
    auto case_closes_cycle = [&](const llvm::BasicBlock* case_bb) -> bool {
      if (ancestors.empty()) return false;
      for (const llvm::BasicBlock* succ : llvm::successors(case_bb)) {
        if (ancestors.contains(succ)) return true;
      }
      return false;
    };

    if (site.parent_sw != nullptr) {
      std::vector<VA> newly_added;
      for (VA tgt_va : tset.targets) {
        if (!site.forced_cases.contains(tgt_va)) newly_added.push_back(tgt_va);
      }
      bool closed_cycle = false;
      std::vector<llvm::BasicBlock*> added_bbs;
      for (VA tgt_va : newly_added) {
        site.forced_cases.insert(tgt_va);
        std::string cname =
            (site.base_bb_name.empty() ? bb->getName().str() : site.base_bb_name) + ".case_" + std::to_string(tgt_va);
        llvm::BasicBlock* case_bb = llvm::BasicBlock::Create(*ctx_, cname, out_fn_);
        node_fork_bbs_[site.from_nk].push_back(case_bb);
        llvm::IRBuilder<> cb(case_bb);
        emit_case_transfer(case_bb, tgt_va, cb);
        if (case_closes_cycle(case_bb)) closed_cycle = true;
        added_bbs.push_back(case_bb);
        site.parent_sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
      }
      if (pending_cycles && check_cycle) {
        site_id_to_bname_[site.site_id] = tset.block_name;
        indirect_sites_[tset.block_name] = std::move(site);
        std::vector<llvm::WeakVH> case_vhs;
        case_vhs.reserve(added_bbs.size());
        for (llvm::BasicBlock* cbb : added_bbs)
          case_vhs.emplace_back(cbb);
        std::vector<llvm::WeakVH> anc_vhs;
        anc_vhs.reserve(ancestors.size());
        for (const llvm::BasicBlock* abb : ancestors)
          anc_vhs.emplace_back(const_cast<llvm::BasicBlock*>(abb));
        pending_cycles->push_back(
            {tset.block_name, llvm::WeakVH(bb), std::move(case_vhs), std::move(anc_vhs), /*was_existing_sw=*/true});
        expanded = true;
        continue;
      }
      if (closed_cycle) {
        site_id_to_bname_[site.site_id] = tset.block_name;
        indirect_sites_[tset.block_name] = std::move(site);
        expanded = true;
        continue;
      }
      // Closing an open SwitchInst default block once no new CFG cycle is introduced.
      erase_ret_sites_for_site_bname(tset.block_name);
      if (!bb->empty()) {
        erase_from_inst_to_block_end(bb, &bb->front());
      }
      llvm::IRBuilder<> dfb(bb);
      emit_trap_terminator(dfb);
      expanded = true;
      continue;
    }

    if (site.is_tail_call() && rep_.external_calls > 0) {
      --rep_.external_calls;
    }
    erase_ret_sites_for_site_bname(tset.block_name);
    erase_from_inst_to_block_end(bb, jcall);

    if (tset.targets.size() == 1 && !check_cycle) {
      llvm::IRBuilder<> sb(bb);
      emit_case_transfer(bb, tset.targets[0], sb);
    } else {
      std::string base_nm = bb->getName().str();
      std::vector<std::pair<VA, llvm::BasicBlock*>> cases;
      std::vector<llvm::BasicBlock*> added_bbs;
      cases.reserve(tset.targets.size());
      bool closed_cycle = false;
      for (VA tgt_va : tset.targets) {
        llvm::BasicBlock* case_bb =
            llvm::BasicBlock::Create(*ctx_, base_nm + ".case_" + std::to_string(tgt_va), out_fn_);
        node_fork_bbs_[site.from_nk].push_back(case_bb);
        llvm::IRBuilder<> cb(case_bb);
        emit_case_transfer(case_bb, tgt_va, cb);
        if (case_closes_cycle(case_bb)) closed_cycle = true;
        added_bbs.push_back(case_bb);
        cases.emplace_back(tgt_va, case_bb);
      }

      if (pending_cycles && check_cycle) {
        llvm::SwitchInst* sw =
            create_open_indirect_switch_from_cases(bb, target_val, site.insn_va, eff_kind, site.from_nk, site.st, cases,
                                                   site.target_kind, site.two_vals, site.call_next_va, site.ret_meta);
        llvm::BasicBlock* def_dest = sw->getDefaultDest();
        std::string def_bname = def_dest->getName().str();
        std::vector<llvm::WeakVH> case_vhs;
        case_vhs.reserve(added_bbs.size());
        for (llvm::BasicBlock* cbb : added_bbs)
          case_vhs.emplace_back(cbb);
        std::vector<llvm::WeakVH> anc_vhs;
        anc_vhs.reserve(ancestors.size());
        for (const llvm::BasicBlock* abb : ancestors)
          anc_vhs.emplace_back(const_cast<llvm::BasicBlock*>(abb));
        pending_cycles->push_back({std::move(def_bname), llvm::WeakVH(def_dest), std::move(case_vhs),
                                   std::move(anc_vhs), /*was_existing_sw=*/false});
      } else if (closed_cycle) {
        create_open_indirect_switch_from_cases(bb, target_val, site.insn_va, eff_kind, site.from_nk, site.st, cases,
                                               site.target_kind, site.two_vals, site.call_next_va, site.ret_meta);
      } else if (cases.size() == 1) {
        llvm::IRBuilder<> sb(bb);
        sb.CreateBr(cases[0].second);
      } else {
        llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, base_nm + ".swdef", out_fn_);
        node_fork_bbs_[site.from_nk].push_back(def_bb);
        llvm::IRBuilder<> dfb(def_bb);
        emit_trap_terminator(dfb);

        llvm::IRBuilder<> sb(bb);
        llvm::SwitchInst* sw = sb.CreateSwitch(target_val, def_bb, cases.size());
        for (const auto& [tgt_va, case_bb] : cases) {
          sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
        }
      }
    }
    expanded = true;
  }
  return expanded;
}

std::vector<IndirectTargetSet> ExplorerSession::resolve_indirect_sites_finite_domain() {
  std::vector<IndirectTargetSet> tsets;
  auto cloned = llvm::CloneModule(*mod_);
  if (auto* cfn = cloned->getFunction(out_fn_->getName())) {
    if (opts_.memory.symbolic_store_invalidates_stack) {
      anchor_dynamic_store_arenas_in_clone(*cloned, *cfn, arenas_, stack_alloca_idx_);
    }

    run_fast_clone_opt(*cloned);
    if (out_fn_->size() <= 512 && passes::scalarize_small_byte_allocas(*cloned) > 0) {
      run_fast_clone_opt(*cloned);
    }

    std::unordered_map<std::string, std::pair<bool, std::vector<VA>>> per_site;
    for (llvm::BasicBlock& cbb : *cfn) {
      for (llvm::Instruction& inst : cbb) {
        auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!call) continue;
        auto* md = call->getMetadata(intrinsics::kMdSite);
        if (!md || md->getNumOperands() < 1) continue;
        auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0));
        if (!mds) continue;
        std::string bname = mds->getString().str();
        auto sit_it = indirect_sites_.find(bname);
        if (sit_it == indirect_sites_.end() || sit_it->second.target_kind == "deferred") continue;

        llvm::Value* target_expr = nullptr;
        if (call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect) {
          target_expr = call->getArgOperand(0);
        } else if (sit_it->second.is_tail_call() && !call->getCalledFunction()) {
          target_expr = ir::unwrap_inttoptr_operand(call->getCalledOperand());
        }
        if (!target_expr) continue;

        auto& entry = per_site[bname];
        if (entry.second.empty() && !entry.first) entry.first = true;
        if (!entry.first) continue;
        std::vector<VA> exec_tgts;
        if (collect_exec_finite_targets(target_expr, overlay_, exec_ranges_, opts_.sentinel_va, synth_imports_,
                                        exec_tgts)) {
          entry.second.insert(entry.second.end(), exec_tgts.begin(), exec_tgts.end());
        } else {
          entry.first = false;
          entry.second.clear();
        }
      }
    }
    for (auto& [bname, pr] : per_site) {
      if (!pr.first || pr.second.empty()) continue;
      std::sort(pr.second.begin(), pr.second.end());
      pr.second.erase(std::unique(pr.second.begin(), pr.second.end()), pr.second.end());
      IndirectTargetSet its;
      its.block_name = bname;
      its.targets = std::move(pr.second);
      its.complete = true;
      tsets.push_back(std::move(its));
    }
  }
  return tsets;
}

void ExplorerSession::drain_worklist_and_resolve_indirect(bool allow_resolution) {
  drain_worklist_only();
  if (!allow_resolution || opts_.indirect.max_rounds == 0 ||
      (!opts_.indirect.finite_domain && !opts_.indirect.use_smt)) {
    return;
  }

  for (uint32_t round = 0; round < opts_.indirect.max_rounds; ++round) {
    if (indirect_sites_.empty() || out_fn_->size() > 16384 || rep_.nodes_emitted >= opts_.budgets.max_nodes) {
      break;
    }
    const bool has_auto_resolvable = std::any_of(indirect_sites_.begin(), indirect_sites_.end(),
                                                 [](const auto& kv) { return kv.second.target_kind != "deferred"; });
    if (!has_auto_resolvable) {
      break;
    }

    std::vector<IndirectTargetSet> tsets;
    if (opts_.indirect.finite_domain) {
      tsets = resolve_indirect_sites_finite_domain();
    }

    // Explicit opt-in SMT indirect-target enumeration when finite-domain expansion made no progress.
    if (tsets.empty() && opts_.indirect.use_smt && mod_->getFunction(intrinsics::kJumpIndirect) != nullptr &&
        out_fn_->size() <= opts_.indirect.smt_max_blocks) {
      tsets =
          SmtEngine::enumerate_indirect_targets(*raw_lm_, &overlay_, /*max_targets=*/32, opts_.indirect.smt_timeout_ms);
    }

    std::vector<PendingCycleSwitch> round_cycles;
    if (!expand_target_sets(tsets, &round_cycles)) break;
    drain_worklist_only();
    finalize_pending_cycle_switches(round_cycles);
  }
}

}  // namespace karyo::concolic
