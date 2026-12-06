#include "post_opt.hpp"
#include "session.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/z3_engine.hpp>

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
      "function(simplifycfg,sroa,early-cse,instcombine<no-verify-fixpoint>,sccp,gvn,"
      "correlated-propagation,simplifycfg)";
  if (auto err = pb.parsePassPipeline(mpm, kFastClonePasses)) {
    llvm::consumeError(std::move(err));
    pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O1).run(m, mam);
  } else {
    mpm.run(m, mam);
  }
}

void anchor_dynamic_store_arenas_in_clone(llvm::Module& cloned, llvm::Function& cfn,
                                          const std::vector<MemoryArenaSpec>& arenas, uint32_t ptr_bits) {
  if (arenas.empty()) return;
  bool has_dyn_as1_store = false;
  for (llvm::BasicBlock& cbb : cfn) {
    for (llvm::Instruction& inst : cbb) {
      if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst);
          st && st->getPointerAddressSpace() == kTargetAS && !llvm::isa<llvm::Constant>(st->getPointerOperand())) {
        has_dyn_as1_store = true;
        break;
      }
    }
    if (has_dyn_as1_store) break;
  }
  if (!has_dyn_as1_store) return;

  std::vector<bool> anchor_arena(arenas.size(), false);
  for (llvm::BasicBlock& cbb : cfn) {
    for (llvm::Instruction& inst : cbb) {
      for (llvm::Value* op : inst.operands()) {
        auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op);
        if (!ci || ci->getBitWidth() != ptr_bits) continue;
        VA va = ci->getZExtValue();
        for (size_t i = 0; i < arenas.size(); ++i) {
          if (!anchor_arena[i] && arenas[i].size > 0 && va >= arenas[i].base_va &&
              va < arenas[i].base_va + arenas[i].size) {
            anchor_arena[i] = true;
          }
        }
      }
    }
  }

  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned.getContext()),
                                          {llvm::PointerType::get(cloned.getContext(), 0)}, false);
  auto keep_fn = cloned.getOrInsertFunction("__karyo_keep_clone_arena", keep_ty);
  for (llvm::Instruction& inst : cfn.getEntryBlock()) {
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (!ai) continue;
    for (size_t i = 0; i < arenas.size(); ++i) {
      if (!anchor_arena[i] || arenas[i].size == 0) continue;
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

bool collect_exec_finite_targets(llvm::Value* target_expr, const OverlayMap& overlay,
                                 const std::vector<std::pair<VA, VA>>& exec_ranges, std::vector<VA>& out_vas) {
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
    if (in_va_ranges(va, exec_ranges) && overlay.is_mapped(va, 1)) {
      out_vas.push_back(va);
    }
  }
  return true;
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
  if (!opts_.recover_rsp_on_resume || candidate_sites.empty() || out_fn_->size() > 8192) return;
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
  for (auto& I : cfn->getEntryBlock()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == "karyo_regs") {
      cregs = ai;
      break;
    }
  }
  if (!cregs) return;

  if (opts_.symbolic_store_invalidates_stack) {
    anchor_dynamic_store_arenas_in_clone(*cloned, *cfn, arenas_, ptr_bits_);
  }

  auto* ciptr_ty = llvm::Type::getIntNTy(cloned->getContext(), ptr_bits_);
  auto* probe_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned->getContext()), {ciptr_ty}, false);
  auto probe_fn = cloned->getOrInsertFunction("__karyo_rsp_probe", probe_ty);
  for (auto& cbb : *cfn) {
    std::string bname = cbb.getName().str();
    if (!probe_sites.contains(bname)) continue;
    llvm::IRBuilder<> pb(cbb.getTerminator());
    auto* gep = pb.CreateInBoundsGEP(pb.getInt8Ty(), cregs, pb.getInt64(rsp_coff));
    auto* ld = pb.CreateLoad(ciptr_ty, gep);
    auto* pcall = pb.CreateCall(probe_fn, {ld});
    pcall->setMetadata("karyo.rsp_site",
                       llvm::MDNode::get(cloned->getContext(), llvm::MDString::get(cloned->getContext(), bname)));
  }

  run_fast_clone_opt(*cloned);

  for (auto& cbb : *cfn) {
    for (auto& I : cbb) {
      auto* call = llvm::dyn_cast<llvm::CallInst>(&I);
      if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != "__karyo_rsp_probe") {
        continue;
      }
      auto* md = call->getMetadata("karyo.rsp_site");
      if (!md || md->getNumOperands() < 1) continue;
      auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0));
      auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
      if (!mds || !ci) continue;
      auto sit = indirect_sites_.find(mds->getString().str());
      if (sit == indirect_sites_.end()) continue;
      llvm::APInt rsp_ap(rsp_sz * 8, ci->getZExtValue());
      store_le_apint(sit->second.st.regs.data() + rsp_coff, rsp_ap, rsp_sz);
      sit->second.st.reg_known.mark(rsp_coff, rsp_sz, true);
    }
  }
}

ConcolicReport ExplorerSession::resume(OverlayMap new_overlay, const ConcolicOptions& new_opts,
                                       std::shared_ptr<ConcolicSession> self_sess) {
  overlay_ = std::move(new_overlay);
  summary_cache_.clear();
  opts_.call_boundary = new_opts.call_boundary;
  opts_.node_key = new_opts.node_key;
  opts_.max_nodes = new_opts.max_nodes;
  opts_.max_node_revisits = new_opts.max_node_revisits;
  opts_.max_node_splits = new_opts.max_node_splits;
  opts_.max_concrete_loop_iters = new_opts.max_concrete_loop_iters;
  opts_.optimize = new_opts.optimize;
  opts_.opt_level = new_opts.opt_level;
  opts_.opt_pipeline = new_opts.opt_pipeline;
  opts_.run_cobra_mba = new_opts.run_cobra_mba;
  opts_.fork_on_setcc = new_opts.fork_on_setcc;
  opts_.writable_image_unknown = new_opts.writable_image_unknown;
  opts_.symbolic_store_invalidates_writable = new_opts.symbolic_store_invalidates_writable;
  opts_.symbolic_store_invalidates_stack = new_opts.symbolic_store_invalidates_stack;
  opts_.resolve_indirect_finite_domain = new_opts.resolve_indirect_finite_domain;
  opts_.max_indirect_resolve_rounds = new_opts.max_indirect_resolve_rounds;
  opts_.resolve_indirect_z3 = new_opts.resolve_indirect_z3;
  opts_.z3_indirect_timeout_ms = new_opts.z3_indirect_timeout_ms;
  opts_.z3_indirect_max_blocks = new_opts.z3_indirect_max_blocks;
  opts_.recover_rsp_on_resume = new_opts.recover_rsp_on_resume;
  opts_.auto_noop_security_cookie = new_opts.auto_noop_security_cookie;
  opts_.speculative_indirect_tail_calls = new_opts.speculative_indirect_tail_calls;
  opts_.attach_dynamic_arena_accesses = new_opts.attach_dynamic_arena_accesses;

  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  std::unordered_set<std::string> pending_rsp_sites;

  // Plan 0: Direct per-site target injection (`site_targets` / `site_targets_by_name`).
  std::vector<IndirectTargetSet> direct_tsets;
  if (!new_opts.site_targets.empty() || !new_opts.site_targets_by_name.empty()) {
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
    for (const auto& [sid, vas] : new_opts.site_targets) {
      if (auto it = site_id_to_bname_.find(sid); it != site_id_to_bname_.end()) {
        merge_site(it->second, vas);
      }
    }
    for (const auto& [bn, vas] : new_opts.site_targets_by_name) {
      merge_site(bn, vas);
    }
    for (auto& [bn, vas] : merged_by_bn) {
      if (vas.empty()) continue;
      pending_rsp_sites.insert(bn);
      IndirectTargetSet ts;
      ts.block_name = bn;
      ts.insn_va = indirect_sites_[bn].from_nk.addr;
      ts.targets = std::move(vas);
      ts.complete = true;
      direct_tsets.push_back(std::move(ts));
    }
  }

  // Plan 1: Identify open `indirect_sites_` matched by updated `force_succ` entries.
  std::vector<std::string> force_keys;
  for (const auto& [bname, site] : indirect_sites_) {
    if (site.is_tail_call) continue;
    auto fit = opts_.call_boundary.force_succ.find(site.from_nk.addr);
    if (fit == opts_.call_boundary.force_succ.end() || fit->second.empty()) continue;
    bool has_new =
        std::any_of(fit->second.begin(), fit->second.end(), [&](VA va) { return !site.forced_cases.contains(va); });
    if (has_new) {
      force_keys.push_back(bname);
      pending_rsp_sites.insert(bname);
    }
  }

  // Plan 2: Harvest finite indirect jump & indirect call+ret targets folded in `new_opts.resume_module`.
  std::vector<IndirectTargetSet> resume_tsets;
  if (const LiftedModule* cleaned = new_opts.resume_module.get()) {
    std::unordered_map<std::string, std::pair<bool, std::vector<VA>>> per_site;
    for (const llvm::Function& cfn : cleaned->module()) {
      if (cfn.isDeclaration()) continue;
      for (const llvm::BasicBlock& cbb : cfn) {
        for (const llvm::Instruction& inst : cbb) {
          auto* call = const_cast<llvm::CallInst*>(llvm::dyn_cast<llvm::CallInst>(&inst));
          if (!call) continue;

          llvm::Value* target_expr = nullptr;
          bool is_ji = false;
          VA ji_from_va = 0;
          uint64_t ji_site_id = 0;
          bool is_ind_tail = false;

          if (call->getCalledFunction() && call->getCalledFunction()->getName() == "karyo.jump_indirect") {
            is_ji = true;
            target_expr = call->getArgOperand(0);
            if (call->arg_size() >= 2) {
              if (auto* cva = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1))) {
                ji_from_va = cva->getZExtValue();
              }
            }
            if (call->arg_size() >= 3) {
              if (auto* csid = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2))) {
                ji_site_id = csid->getZExtValue();
              }
            }
          } else if (!call->getCalledFunction() && is_ret_like_tail(call)) {
            llvm::Value* callee = call->getCalledOperand();
            if (llvm::Operator::getOpcode(callee) == llvm::Instruction::IntToPtr) {
              is_ind_tail = true;
              target_expr = llvm::cast<llvm::Operator>(callee)->getOperand(0);
            }
          }
          if (!target_expr) continue;

          std::vector<std::string> matched_bnames;
          // Prefer metadata-proof explicit `site_id` operand first.
          if (ji_site_id != 0) {
            if (auto id_it = site_id_to_bname_.find(ji_site_id); id_it != site_id_to_bname_.end()) {
              if (auto sit = indirect_sites_.find(id_it->second);
                  sit != indirect_sites_.end() && !opts_.call_boundary.force_succ.contains(sit->second.from_nk.addr)) {
                matched_bnames.push_back(id_it->second);
              }
            }
          }
          if (matched_bnames.empty()) {
            if (auto* md = call->getMetadata("karyo.site"); md && md->getNumOperands() >= 1) {
              if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
                std::string bn = mds->getString().str();
                if (auto sit = indirect_sites_.find(bn);
                    sit != indirect_sites_.end() &&
                    !opts_.call_boundary.force_succ.contains(sit->second.from_nk.addr)) {
                  matched_bnames.push_back(bn);
                }
              }
            }
          }
          if (matched_bnames.empty()) {
            size_t tail_site_count = 0;
            for (const auto& [_, s] : indirect_sites_) {
              if (s.is_tail_call && !opts_.call_boundary.force_succ.contains(s.from_nk.addr)) ++tail_site_count;
            }
            for (const auto& [bn, s] : indirect_sites_) {
              if (opts_.call_boundary.force_succ.contains(s.from_nk.addr)) continue;
              if (is_ji && !s.is_tail_call && s.parent_sw == nullptr && ji_from_va != 0 &&
                  s.from_nk.addr == ji_from_va) {
                matched_bnames.push_back(bn);
              } else if (is_ind_tail && s.is_tail_call && tail_site_count == 1) {
                matched_bnames.push_back(bn);
              }
            }
          }
          if (matched_bnames.empty()) continue;

          std::vector<VA> exec_tgts;
          bool finite_ok = collect_exec_finite_targets(target_expr, overlay_, exec_ranges_, exec_tgts);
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
      its.targets = std::move(pr.second);
      its.complete = true;
      resume_tsets.push_back(std::move(its));
    }
  }

  // Recover constant RSP only for sites actually scheduled to expand in this resume call.
  recover_constant_rsp_for_sites(pending_rsp_sites);

  bool any_expanded = false;
  if (!direct_tsets.empty() && expand_target_sets(direct_tsets)) {
    any_expanded = true;
  }

  // Apply `force_succ` expansions (preserving open SwitchInst default fallback).
  for (const auto& bname : force_keys) {
    auto sit = indirect_sites_.find(bname);
    if (sit == indirect_sites_.end() || sit->second.is_tail_call) continue;
    auto fit = opts_.call_boundary.force_succ.find(sit->second.from_nk.addr);
    if (fit == opts_.call_boundary.force_succ.end() || fit->second.empty()) continue;

    std::vector<VA> new_vas;
    std::unordered_set<VA> dedup;
    for (VA va : fit->second) {
      if (!sit->second.forced_cases.contains(va) && dedup.insert(va).second) {
        new_vas.push_back(va);
      }
    }
    if (new_vas.empty()) continue;

    if (sit->second.parent_sw != nullptr) {
      llvm::SwitchInst* sw = sit->second.parent_sw;
      NodeKey fnk = sit->second.from_nk;
      ConcolicState base_st = sit->second.st;
      bool is_call_x = sit->second.is_call_xfer;
      std::string base_nm = sit->second.base_bb_name;
      for (VA v : new_vas) {
        sit->second.forced_cases.insert(v);
      }
      for (VA tgt_va : new_vas) {
        llvm::BasicBlock* case_bb =
            llvm::BasicBlock::Create(*ctx_, base_nm + ".fcase_" + std::to_string(tgt_va), out_fn_);
        node_fork_bbs_[fnk].push_back(case_bb);
        llvm::IRBuilder<> cb(case_bb);
        SymVal case_sv{llvm::ConstantInt::get(iptr_ty, tgt_va), llvm::APInt(ptr_bits_, tgt_va)};
        ExecStep cs;
        cs.dst_bb = case_bb;
        cs.st = base_st;
        handle_control_transfer(cs, case_sv, is_call_x, fnk, cb);
        sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
      }
      any_expanded = true;
    } else {
      JumpIndirectSite site = std::move(sit->second);
      indirect_sites_.erase(sit);
      llvm::BasicBlock* bb = site.bb;
      llvm::CallInst* jcall = site.call;
      llvm::Value* target_val = site.target_expr ? site.target_expr : jcall->getArgOperand(0);
      if (auto* term = bb->getTerminator()) term->eraseFromParent();
      jcall->eraseFromParent();

      std::string base_nm = bb->getName().str();
      llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, base_nm + ".fswdef", out_fn_);
      node_fork_bbs_[site.from_nk].push_back(def_bb);

      llvm::IRBuilder<> sb(bb);
      llvm::SwitchInst* sw = sb.CreateSwitch(target_val, def_bb, new_vas.size());

      {
        llvm::IRBuilder<> dfb(def_bb);
        auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
        uint64_t sid = next_site_id_++;
        auto* jty = llvm::FunctionType::get(dfb.getVoidTy(), {iptr_ty, iptr_ty, i64_ty}, false);
        auto jfn = mod_->getOrInsertFunction("karyo.jump_indirect", jty);
        auto* def_jcall = dfb.CreateCall(
            jfn, {target_val, llvm::ConstantInt::get(iptr_ty, site.from_nk.addr), llvm::ConstantInt::get(i64_ty, sid)});
        std::string def_bname = def_bb->getName().str();
        def_jcall->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, def_bname)));
        JumpIndirectSite def_site;
        def_site.site_id = sid;
        def_site.call = def_jcall;
        def_site.target_expr = target_val;
        def_site.bb = def_bb;
        def_site.from_nk = site.from_nk;
        def_site.st = site.st;
        def_site.is_tail_call = false;
        def_site.is_call_xfer = site.is_call_xfer;
        def_site.parent_sw = sw;
        def_site.base_bb_name = base_nm;
        def_site.forced_cases.insert(new_vas.begin(), new_vas.end());
        site_id_to_bname_[sid] = def_bname;
        indirect_sites_[def_bname] = std::move(def_site);

        ExecStep ds;
        ds.dst_bb = def_bb;
        ds.st = site.st;
        dfb.CreateRet(load_reg_arg(ds, ret_reg_name_.c_str(), dfb));
      }

      for (VA tgt_va : new_vas) {
        llvm::BasicBlock* case_bb =
            llvm::BasicBlock::Create(*ctx_, base_nm + ".fcase_" + std::to_string(tgt_va), out_fn_);
        node_fork_bbs_[site.from_nk].push_back(case_bb);
        llvm::IRBuilder<> cb(case_bb);
        SymVal case_sv{llvm::ConstantInt::get(iptr_ty, tgt_va), llvm::APInt(ptr_bits_, tgt_va)};
        ExecStep cs;
        cs.dst_bb = case_bb;
        cs.st = site.st;
        handle_control_transfer(cs, case_sv, site.is_call_xfer, site.from_nk, cb);
        sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
      }
      any_expanded = true;
    }
  }

  if (!resume_tsets.empty() && expand_target_sets(resume_tsets)) {
    any_expanded = true;
  }

  drain_worklist_and_resolve_indirect(/*allow_resolution=*/any_expanded);
  return build_report(std::move(self_sess));
}

bool ExplorerSession::expand_target_sets(const std::vector<IndirectTargetSet>& tsets) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  bool expanded = false;
  for (const auto& tset : tsets) {
    if (!tset.complete || tset.targets.empty()) continue;
    auto sit = indirect_sites_.find(tset.block_name);
    if (sit == indirect_sites_.end()) continue;
    if (!sit->second.is_call_xfer) {
      bool all_exec = std::all_of(tset.targets.begin(), tset.targets.end(),
                                  [&](VA va) { return in_va_ranges(va, exec_ranges_) && overlay_.is_mapped(va, 1); });
      if (!all_exec) continue;
    }

    if (sit->second.is_tail_call) {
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
    indirect_sites_.erase(sit);
    {
      auto& saved = expanded_node_targets_[site.from_nk];
      for (VA tva : tset.targets) {
        if (std::find(saved.begin(), saved.end(), tva) == saved.end()) {
          saved.push_back(tva);
        }
      }
    }
    if (!site.is_tail_call && site.from_nk.addr != 0) {
      auto& dst_vec = rep_.resolved_indirect[site.from_nk.addr];
      for (VA tva : tset.targets) {
        if (std::find(dst_vec.begin(), dst_vec.end(), tva) == dst_vec.end()) {
          dst_vec.push_back(tva);
        }
      }
    }
    llvm::BasicBlock* bb = site.bb;
    llvm::CallInst* jcall = site.call;
    llvm::Value* target_val = site.target_expr ? site.target_expr : jcall->getArgOperand(0);

    auto emit_case_transfer = [&](llvm::BasicBlock* target_bb, VA tgt_va, llvm::IRBuilder<>& cb) {
      if (site.is_call_xfer) {
        SymVal case_sv{llvm::ConstantInt::get(iptr_ty, tgt_va), llvm::APInt(ptr_bits_, tgt_va)};
        ExecStep cs;
        cs.dst_bb = target_bb;
        cs.st = site.st;
        handle_control_transfer(cs, case_sv, /*is_call=*/true, site.from_nk, cb);
      } else {
        enqueue_target(site.from_nk, tgt_va, site.st, cb);
      }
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
    const bool check_cycle = !site.is_call_xfer && !llvm::isa<llvm::ConstantInt>(target_val);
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
      for (VA tgt_va : newly_added) {
        site.forced_cases.insert(tgt_va);
        std::string cname =
            (site.base_bb_name.empty() ? bb->getName().str() : site.base_bb_name) + ".case_" + std::to_string(tgt_va);
        llvm::BasicBlock* case_bb = llvm::BasicBlock::Create(*ctx_, cname, out_fn_);
        node_fork_bbs_[site.from_nk].push_back(case_bb);
        llvm::IRBuilder<> cb(case_bb);
        emit_case_transfer(case_bb, tgt_va, cb);
        if (case_closes_cycle(case_bb)) closed_cycle = true;
        site.parent_sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
      }
      if (closed_cycle) {
        // Adding a new loop back-edge introduces new loop PHIs that can expose additional
        // targets on subsequent iterations; keep `.fswdef` open until a forward/fixed round.
        indirect_sites_[tset.block_name] = std::move(site);
        expanded = true;
        continue;
      }
      // Closing an open SwitchInst default block once no new CFG cycle is introduced.
      while (!bb->empty()) {
        llvm::Instruction* last = &bb->back();
        if (!last->getType()->isVoidTy()) {
          last->replaceAllUsesWith(llvm::PoisonValue::get(last->getType()));
        }
        last->eraseFromParent();
      }
      llvm::IRBuilder<> dfb(bb);
      dfb.CreateRet(llvm::ConstantInt::get(iptr_ty, 0));
      expanded = true;
      continue;
    }

    if (site.is_tail_call) {
      if (rep_.external_calls > 0) --rep_.external_calls;
      if (rep_.vm_exits > 0) --rep_.vm_exits;
      while (!bb->empty()) {
        llvm::Instruction* last = &bb->back();
        bool done = (last == jcall);
        if (!last->getType()->isVoidTy()) {
          last->replaceAllUsesWith(llvm::PoisonValue::get(last->getType()));
        }
        last->eraseFromParent();
        if (done) break;
      }
    } else {
      if (auto* term = bb->getTerminator()) term->eraseFromParent();
      jcall->eraseFromParent();
    }

    if (tset.targets.size() == 1 && !check_cycle) {
      llvm::IRBuilder<> sb(bb);
      emit_case_transfer(bb, tset.targets[0], sb);
    } else {
      std::string base_nm = bb->getName().str();
      std::vector<std::pair<VA, llvm::BasicBlock*>> cases;
      cases.reserve(tset.targets.size());
      bool closed_cycle = false;
      for (VA tgt_va : tset.targets) {
        llvm::BasicBlock* case_bb =
            llvm::BasicBlock::Create(*ctx_, base_nm + ".case_" + std::to_string(tgt_va), out_fn_);
        node_fork_bbs_[site.from_nk].push_back(case_bb);
        llvm::IRBuilder<> cb(case_bb);
        emit_case_transfer(case_bb, tgt_va, cb);
        if (case_closes_cycle(case_bb)) closed_cycle = true;
        cases.emplace_back(tgt_va, case_bb);
      }

      llvm::IRBuilder<> sb(bb);
      if (closed_cycle) {
        // Expanding a target that actually closes a CFG back-edge creates new loop PHIs
        // even when the loop header's concolic state is already widened. Keep an open default
        // `@karyo.jump_indirect` so loop-exit targets exposed by the new PHIs are not sealed off.
        auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
        llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, base_nm + ".fswdef", out_fn_);
        node_fork_bbs_[site.from_nk].push_back(def_bb);
        llvm::SwitchInst* sw = sb.CreateSwitch(target_val, def_bb, cases.size());
        for (const auto& [tgt_va, case_bb] : cases) {
          sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
        }

        llvm::IRBuilder<> dfb(def_bb);
        uint64_t sid = next_site_id_++;
        auto* jty = llvm::FunctionType::get(llvm::Type::getVoidTy(*ctx_), {iptr_ty, iptr_ty, i64_ty}, false);
        auto jfn = mod_->getOrInsertFunction("karyo.jump_indirect", jty);
        auto* def_jcall = dfb.CreateCall(
            jfn, {target_val, llvm::ConstantInt::get(iptr_ty, site.from_nk.addr), llvm::ConstantInt::get(i64_ty, sid)});
        std::string def_bname = def_bb->getName().str();
        def_jcall->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, def_bname)));

        JumpIndirectSite def_site;
        def_site.site_id = sid;
        def_site.call = def_jcall;
        def_site.target_expr = target_val;
        def_site.bb = def_bb;
        def_site.from_nk = site.from_nk;
        def_site.st = site.st;
        def_site.is_tail_call = false;
        def_site.is_call_xfer = site.is_call_xfer;
        def_site.two_vals = site.two_vals;
        def_site.parent_sw = sw;
        def_site.base_bb_name = base_nm;
        def_site.forced_cases.insert(tset.targets.begin(), tset.targets.end());
        site_id_to_bname_[sid] = def_bname;
        indirect_sites_[def_bname] = std::move(def_site);

        ExecStep ds;
        ds.dst_bb = def_bb;
        ds.st = site.st;
        dfb.CreateRet(load_reg_arg(ds, ret_reg_name_.c_str(), dfb));
      } else if (cases.size() == 1) {
        sb.CreateBr(cases[0].second);
      } else {
        llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, base_nm + ".swdef", out_fn_);
        node_fork_bbs_[site.from_nk].push_back(def_bb);
        llvm::IRBuilder<> dfb(def_bb);
        dfb.CreateRet(llvm::ConstantInt::get(iptr_ty, 0));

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
    if (opts_.symbolic_store_invalidates_stack) {
      anchor_dynamic_store_arenas_in_clone(*cloned, *cfn, arenas_, ptr_bits_);
    }

    run_fast_clone_opt(*cloned);
    if (out_fn_->size() <= 512 && ConcolicPostOptimizer::scalarize_small_byte_allocas(*cfn)) {
      run_fast_clone_opt(*cloned);
    }

    std::unordered_map<std::string, std::pair<bool, std::vector<VA>>> per_site;
    for (llvm::BasicBlock& cbb : *cfn) {
      for (llvm::Instruction& inst : cbb) {
        auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!call) continue;
        auto* md = call->getMetadata("karyo.site");
        if (!md || md->getNumOperands() < 1) continue;
        auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0));
        if (!mds) continue;
        std::string bname = mds->getString().str();
        auto sit_it = indirect_sites_.find(bname);
        if (sit_it == indirect_sites_.end()) continue;

        llvm::Value* target_expr = nullptr;
        if (call->getCalledFunction() && call->getCalledFunction()->getName() == "karyo.jump_indirect") {
          target_expr = call->getArgOperand(0);
        } else if (sit_it->second.is_tail_call && !call->getCalledFunction()) {
          llvm::Value* callee = call->getCalledOperand();
          if (llvm::Operator::getOpcode(callee) == llvm::Instruction::IntToPtr) {
            target_expr = llvm::cast<llvm::Operator>(callee)->getOperand(0);
          }
        }
        if (!target_expr) continue;

        auto& entry = per_site[bname];
        if (entry.second.empty() && !entry.first) entry.first = true;
        if (!entry.first) continue;
        std::vector<VA> exec_tgts;
        if (collect_exec_finite_targets(target_expr, overlay_, exec_ranges_, exec_tgts)) {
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
  if (!allow_resolution || opts_.max_indirect_resolve_rounds == 0 ||
      (!opts_.resolve_indirect_finite_domain && !opts_.resolve_indirect_z3)) {
    return;
  }

  for (uint32_t round = 0; round < opts_.max_indirect_resolve_rounds; ++round) {
    if (indirect_sites_.empty() || out_fn_->size() > 16384 || rep_.nodes_emitted >= opts_.max_nodes) {
      break;
    }

    std::vector<IndirectTargetSet> tsets;
    if (opts_.resolve_indirect_finite_domain) {
      tsets = resolve_indirect_sites_finite_domain();
    }

    // Explicit opt-in Z3 SMT indirect-target enumeration when finite-domain expansion made no progress.
    if (tsets.empty() && opts_.resolve_indirect_z3 && mod_->getFunction("karyo.jump_indirect") != nullptr &&
        out_fn_->size() <= opts_.z3_indirect_max_blocks) {
      tsets =
          Z3Engine::enumerate_indirect_targets(*raw_lm_, &overlay_, /*max_targets=*/32, opts_.z3_indirect_timeout_ms);
    }

    if (!expand_target_sets(tsets)) break;
    drain_worklist_only();
  }
}

}  // namespace karyo::concolic
