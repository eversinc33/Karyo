#include "post_opt.hpp"
#include "session.hpp"

#include <karyo/emulator.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/z3_engine.hpp>

#include "opcodes.hh"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace karyo::concolic {

ExplorerSession::ExplorerSession(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh, OverlayMap overlay,
                                 ConcolicOptions opts, BlockCacheMap& shared_block_cache)
    : image_(image),
      disasm_(disasm),
      sleigh_(&sleigh),
      overlay_(std::move(overlay)),
      opts_(std::move(opts)),
      arch_(image.arch()),
      ptr_bytes_(arch_ptr_size(image.arch())),
      ptr_bits_(arch_ptr_size(image.arch()) * 8),
      block_cache_(&shared_block_cache) {
  opts_.normalize_for_arch(arch_);
  opts_.resume_session.reset();
  opts_.resume_module.reset();
  init_registers();
  init_iat_and_bounds();
}

llvm::AllocaInst* ExplorerSession::live_arena_alloca(size_t idx) const {
  if (idx >= arena_allocas_.size()) return nullptr;
  auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(arena_allocas_[idx]);
  return (ai && ai->getParent()) ? ai : nullptr;
}

llvm::Value* ExplorerSession::emit_clobber_reg_value(uint32_t reg_off, uint32_t sz, uint64_t clobber_site_id,
                                                     llvm::IRBuilder<>& ir) {
  unsigned bits = sz * 8;
  auto* clob_ty = llvm::Type::getIntNTy(*ctx_, bits);
  std::string fn_name = "karyo.intrinsic.clobber_reg.i" + std::to_string(bits);
  auto* fn_ty = llvm::FunctionType::get(clob_ty, {ir.getInt32Ty(), ir.getInt64Ty()}, false);
  auto fn_cal = mod_->getOrInsertFunction(fn_name, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setDoesNotAccessMemory();
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return ir.CreateCall(fn_cal, {ir.getInt32(reg_off), ir.getInt64(clobber_site_id)});
}

ConcolicReport ExplorerSession::run(std::shared_ptr<ConcolicSession> self_sess) {
  fname_ = opts_.func_name;
  if (fname_.empty()) {
    std::ostringstream oss;
    oss << "sub_" << std::hex << opts_.entry_va;
    fname_ = oss.str();
  }

  raw_lm_ = std::make_unique<LiftedModule>(arch_, fname_, opts_.entry_va);
  raw_lm_->set_image_bounds(image_lo_, image_hi_);
  ctx_ = &raw_lm_->context();
  mod_ = &raw_lm_->module();

  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);

  // Build standard Karyo ABI signature so PEPatcher & Z3Engine & verify_by_emulation work seamlessly
  llvm::FunctionType* fty = nullptr;
  if (arch_ == Arch::X86_64) {
    fty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty, iptr_ty, iptr_ty}, false);
  } else if (opts_.num_args == 0 && opts_.symbolic_regs.empty()) {
    fty = llvm::FunctionType::get(iptr_ty, {}, false);
  } else {
    fty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty}, false);
  }
  out_fn_ = llvm::Function::Create(fty, llvm::Function::ExternalLinkage, fname_, *mod_);
  out_fn_->addFnAttr("no-stack-arg-probe");
  if (arch_ == Arch::X86_64) {
    out_fn_->getArg(0)->setName("rcx");
    out_fn_->getArg(1)->setName("rdx");
    out_fn_->getArg(2)->setName("r8");
    out_fn_->getArg(3)->setName("r9");
  } else if (out_fn_->arg_size() == 2) {
    out_fn_->getArg(0)->setName("ecx");
    out_fn_->getArg(1)->setName("edx");
  }

  entry_bb_ = llvm::BasicBlock::Create(*ctx_, "entry", out_fn_);
  llvm::IRBuilder<> eb(entry_bb_);

  auto* reg_arr_ty = llvm::ArrayType::get(i8_ty, reg_buf_size_);
  out_regs_ = eb.CreateAlloca(reg_arr_ty, nullptr, "karyo_regs");
  out_regs_->setAlignment(llvm::Align(16));
  eb.CreateMemSet(out_regs_, eb.getInt8(0), reg_buf_size_, llvm::Align(16));

  // Setup promotable memory arenas (user-defined + synthetic concolic stack)
  arenas_ = opts_.arenas;
  stack_arena_end_ = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
  if (opts_.fresh_stack && opts_.stack_base < stack_arena_end_) {
    bool has_stack = false;
    for (const auto& a : arenas_) {
      if (opts_.stack_base >= a.base_va && stack_arena_end_ <= a.base_va + a.size) {
        has_stack = true;
        break;
      }
    }
    if (!has_stack) {
      arenas_.push_back(MemoryArenaSpec{"karyo_cstack", opts_.stack_base, stack_arena_end_ - opts_.stack_base});
    }
  }

  arena_allocas_.assign(arenas_.size(), llvm::WeakVH());
  for (size_t i = 0; i < arenas_.size(); ++i) {
    if (arenas_[i].size == 0) continue;
    auto* aty = llvm::ArrayType::get(i8_ty, arenas_[i].size);
    std::string aname =
        arenas_[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(arenas_[i].name);
    auto* ai = eb.CreateAlloca(aty, nullptr, aname);
    ai->setAlignment(llvm::Align(16));
    eb.CreateMemSet(ai, eb.getInt8(0), arenas_[i].size, llvm::Align(16));
    arena_allocas_[i] = ai;
    if (aname == "karyo_cstack" || aname == "stack") {
      stack_alloca_idx_ = static_cast<int>(i);
    }
  }

  // Seed initial architectural state (concrete + symbolic ABI arguments)
  ConcolicState init_st = build_initial_state(eb);

  VA init_vpc = eval_vpc(init_st);
  uint64_t init_rsp = track_rsp_for(opts_.entry_va, init_st);
  NodeKey root_key = make_node_key(init_st, opts_.entry_va, init_vpc, init_rsp, 0);

  auto* root_bb = create_node_bb(root_key);
  node_bb_[root_key] = root_bb;
  node_entry_state_[root_key] = std::move(init_st);
  eb.CreateBr(root_bb);

  worklist_.push_back(root_key);
  in_queue_.insert(root_key);

  drain_worklist_and_resolve_indirect(/*allow_resolution=*/true);
  return build_report(std::move(self_sess));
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
  opts_.resolve_indirect_z3 = new_opts.resolve_indirect_z3;
  opts_.z3_indirect_timeout_ms = new_opts.z3_indirect_timeout_ms;
  opts_.z3_indirect_max_blocks = new_opts.z3_indirect_max_blocks;
  opts_.attach_dynamic_arena_accesses = new_opts.attach_dynamic_arena_accesses;

  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  bool any_expanded = false;

  // Helper to recover newly-constant RSP in `site.st` via a lightweight probe on `raw_lm_`
  auto recover_constant_rsp_for_sites = [&]() {
    auto rsp_it = reg_by_name_.find(sp_reg_name_);
    if (rsp_it == reg_by_name_.end()) return;
    auto [rsp_coff, rsp_sz] = rsp_it->second;
    bool need_probe = false;
    for (const auto& [_, s] : indirect_sites_) {
      if (!s.st.reg_known.known(rsp_coff, rsp_sz)) {
        need_probe = true;
        break;
      }
    }
    if (!need_probe || out_fn_->size() > 8192) return;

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

    auto* ciptr_ty = llvm::Type::getIntNTy(cloned->getContext(), ptr_bits_);
    auto* probe_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned->getContext()), {ciptr_ty}, false);
    auto probe_fn = cloned->getOrInsertFunction("__karyo_rsp_probe", probe_ty);
    for (auto& cbb : *cfn) {
      std::string bname = cbb.getName().str();
      auto sit = indirect_sites_.find(bname);
      if (sit == indirect_sites_.end() || sit->second.st.reg_known.known(rsp_coff, rsp_sz)) continue;
      llvm::IRBuilder<> pb(cbb.getTerminator());
      auto* gep = pb.CreateInBoundsGEP(pb.getInt8Ty(), cregs, pb.getInt64(rsp_coff));
      auto* ld = pb.CreateLoad(ciptr_ty, gep);
      auto* pcall = pb.CreateCall(probe_fn, {ld});
      pcall->setMetadata("karyo.rsp_site",
                         llvm::MDNode::get(cloned->getContext(), llvm::MDString::get(cloned->getContext(), bname)));
    }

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
    pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2).run(*cloned, mam);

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
  };

  recover_constant_rsp_for_sites();

  // 0. Direct per-site target injection (`site_targets` / `site_targets_by_name`).
  //    1 target -> direct branch (no SwitchInst, no `.fswdef`); >=2 targets -> closed SwitchInst.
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
    std::vector<IndirectTargetSet> direct_tsets;
    for (auto& [bn, vas] : merged_by_bn) {
      if (vas.empty()) continue;
      IndirectTargetSet ts;
      ts.block_name = bn;
      ts.insn_va = indirect_sites_[bn].from_nk.addr;
      ts.targets = std::move(vas);
      ts.complete = true;
      direct_tsets.push_back(std::move(ts));
    }
    if (!direct_tsets.empty() && expand_target_sets(direct_tsets)) {
      any_expanded = true;
    }
  }

  // 1. Expand open `indirect_sites_` matched by updated `force_succ` entries
  std::vector<std::string> init_keys;
  init_keys.reserve(indirect_sites_.size());
  for (const auto& [k, _] : indirect_sites_) {
    init_keys.push_back(k);
  }
  for (const auto& bname : init_keys) {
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

  // 2. Harvest finite indirect jump & indirect call+ret targets folded in `new_opts.resume_module`
  if (const LiftedModule* cleaned = new_opts.resume_module.get()) {
    auto is_ret_like_tail = [](llvm::CallInst* call) -> bool {
      llvm::BasicBlock* pbb = call->getParent();
      if (!pbb) return false;
      for (const llvm::Instruction* cur = call->getNextNode(); cur != nullptr; cur = cur->getNextNode()) {
        if (llvm::isa<llvm::ReturnInst>(cur)) return true;
        if (auto* br = llvm::dyn_cast<llvm::BranchInst>(cur)) {
          if (!br->isUnconditional()) return false;
          llvm::BasicBlock* dst = br->getSuccessor(0);
          for (const auto& di : *dst) {
            if (!llvm::isa<llvm::PHINode>(&di) && !llvm::isa<llvm::ReturnInst>(&di)) return false;
          }
          return llvm::isa<llvm::ReturnInst>(dst->getTerminator());
        }
        if (cur->mayHaveSideEffects() || cur->mayReadOrWriteMemory()) return false;
      }
      return false;
    };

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
          // Prefer metadata-proof explicit `site_id` operand first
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

          FiniteDomainOptions fd_opts;
          fd_opts.strict_01 = true;
          fd_opts.max_leaves = 14;
          fd_opts.max_targets = 64;
          fd_opts.reject_undef_poison_freeze = true;
          FiniteTargets ft = collect_finite_targets(target_expr, fd_opts);
          bool finite_ok = ft.is_proven();
          std::vector<VA> raw_tgts;
          if (finite_ok) {
            raw_tgts.reserve(ft.values.size());
            for (const llvm::APInt& ap : ft.values) {
              if (ap.getActiveBits() > 64) {
                finite_ok = false;
                raw_tgts.clear();
                break;
              }
              raw_tgts.push_back(static_cast<VA>(ap.getZExtValue()));
            }
          }
          for (const std::string& bn : matched_bnames) {
            auto& entry = per_site[bn];
            if (entry.second.empty() && !entry.first) entry.first = true;
            if (!entry.first) continue;
            if (finite_ok) {
              for (VA va : raw_tgts) {
                if (in_va_ranges(va, exec_ranges_) && overlay_.is_mapped(va, 1)) {
                  entry.second.push_back(va);
                }
              }
            } else {
              entry.first = false;
              entry.second.clear();
            }
          }
        }
      }
    }

    std::vector<IndirectTargetSet> tsets;
    for (auto& [bn, pr] : per_site) {
      if (!pr.first || pr.second.empty()) continue;
      std::sort(pr.second.begin(), pr.second.end());
      pr.second.erase(std::unique(pr.second.begin(), pr.second.end()), pr.second.end());
      IndirectTargetSet its;
      its.block_name = bn;
      its.targets = std::move(pr.second);
      its.complete = true;
      tsets.push_back(std::move(its));
    }
    if (expand_target_sets(tsets)) {
      any_expanded = true;
    }
  }

  drain_worklist_and_resolve_indirect(/*allow_resolution=*/any_expanded);
  return build_report(std::move(self_sess));
}

void ExplorerSession::drain_worklist_only() {
  max_nodes_unresolved_.clear();
  while (!worklist_.empty() && rep_.nodes_emitted < opts_.max_nodes) {
    NodeKey nk = worklist_.front();
    worklist_.pop_front();
    in_queue_.erase(nk);
    if (nk.vpc != 0) seen_vpcs_.insert(nk.vpc);
    emit_node(nk);
  }
  if (!worklist_.empty() && rep_.nodes_emitted >= opts_.max_nodes) {
    ++rep_.max_nodes_hits;
    for (const NodeKey& nk : worklist_) {
      max_nodes_unresolved_.push_back(ConcolicUnresolvedSite{nk.addr, nk.vpc, "max_nodes_cap"});
      if (auto it = node_bb_.find(nk); it != node_bb_.end() && !it->second->getTerminator()) {
        llvm::IRBuilder<> tb(it->second);
        emit_unexplored_terminator(nk.addr, tb);
      }
    }
  }
  rep_.unique_vstates = static_cast<uint32_t>(seen_vpcs_.size());

  // Seal any remaining unvisited placeholder blocks with a non-returning unexplored marker.
  for (auto& BB : *out_fn_) {
    if (!BB.getTerminator()) {
      VA bb_va = 0;
      for (const auto& [nk, nbb] : node_bb_) {
        if (nbb == &BB) {
          bb_va = nk.addr;
          break;
        }
      }
      llvm::IRBuilder<> tb(&BB);
      emit_unexplored_terminator(bb_va, tb);
    }
  }
  if (auto* unexp = mod_->getFunction("karyo.intrinsic.unexplored"); unexp && unexp->use_empty()) {
    unexp->eraseFromParent();
  }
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

    if (tset.targets.size() == 1) {
      llvm::IRBuilder<> sb(bb);
      emit_case_transfer(bb, tset.targets[0], sb);
    } else {
      llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, bb->getName().str() + ".swdef", out_fn_);
      node_fork_bbs_[site.from_nk].push_back(def_bb);
      llvm::IRBuilder<> dfb(def_bb);
      dfb.CreateRet(llvm::ConstantInt::get(iptr_ty, 0));

      llvm::IRBuilder<> sb(bb);
      llvm::SwitchInst* sw = sb.CreateSwitch(target_val, def_bb, tset.targets.size());
      for (VA tgt_va : tset.targets) {
        llvm::BasicBlock* case_bb =
            llvm::BasicBlock::Create(*ctx_, bb->getName().str() + ".case_" + std::to_string(tgt_va), out_fn_);
        node_fork_bbs_[site.from_nk].push_back(case_bb);
        llvm::IRBuilder<> cb(case_bb);
        emit_case_transfer(case_bb, tgt_va, cb);
        sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
      }
    }
    expanded = true;
  }
  return expanded;
}

std::vector<IndirectTargetSet> ExplorerSession::resolve_indirect_sites_finite_domain() {
  std::vector<IndirectTargetSet> tsets;
  auto run_fast_clone_opt = [&](llvm::Module& m) {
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
  };
  auto cloned = llvm::CloneModule(*mod_);
  if (auto* cfn = cloned->getFunction(out_fn_->getName())) {
    // When symbolic stores may alias local arenas (`symbolic_store_invalidates_stack`), anchor
    // any arena whose address constant appears alongside a dynamic `addrspace(1)` store so
    // fast-clone SROA never folds stale pre-store arena loads across dynamic stack writes.
    std::vector<llvm::WeakVH> clone_anchors;
    if (opts_.symbolic_store_invalidates_stack && !arenas_.empty()) {
      bool has_dyn_as1_store = false;
      for (llvm::BasicBlock& cbb : *cfn) {
        for (llvm::Instruction& inst : cbb) {
          if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst);
              st && st->getPointerAddressSpace() == kTargetAS && !llvm::isa<llvm::Constant>(st->getPointerOperand())) {
            has_dyn_as1_store = true;
            break;
          }
        }
        if (has_dyn_as1_store) break;
      }
      if (has_dyn_as1_store) {
        std::vector<bool> anchor_arena(arenas_.size(), false);
        for (llvm::BasicBlock& cbb : *cfn) {
          for (llvm::Instruction& inst : cbb) {
            for (llvm::Value* op : inst.operands()) {
              auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op);
              if (!ci || ci->getBitWidth() != ptr_bits_) continue;
              VA va = ci->getZExtValue();
              for (size_t i = 0; i < arenas_.size(); ++i) {
                if (!anchor_arena[i] && arenas_[i].size > 0 && va >= arenas_[i].base_va &&
                    va < arenas_[i].base_va + arenas_[i].size) {
                  anchor_arena[i] = true;
                }
              }
            }
          }
        }
        auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned->getContext()),
                                                {llvm::PointerType::get(cloned->getContext(), 0)}, false);
        auto keep_fn = cloned->getOrInsertFunction("__karyo_keep_clone_arena", keep_ty);
        for (llvm::Instruction& inst : cfn->getEntryBlock()) {
          auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
          if (!ai) continue;
          for (size_t i = 0; i < arenas_.size(); ++i) {
            if (!anchor_arena[i] || arenas_[i].size == 0) continue;
            std::string aname =
                arenas_[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(arenas_[i].name);
            if (ai->getName() == aname) {
              llvm::IRBuilder<> kb(ai->getNextNode());
              clone_anchors.push_back(kb.CreateCall(keep_fn, {ai}));
              break;
            }
          }
        }
      }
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
        FiniteDomainOptions fd_opts;
        fd_opts.strict_01 = true;
        fd_opts.max_leaves = 14;
        fd_opts.max_targets = 64;
        fd_opts.reject_undef_poison_freeze = true;
        FiniteTargets ft = collect_finite_targets(target_expr, fd_opts);
        bool finite_ok = ft.is_proven();
        std::vector<VA> tgts;
        if (finite_ok) {
          tgts.reserve(ft.values.size());
          for (const llvm::APInt& ap : ft.values) {
            if (ap.getActiveBits() > 64) {
              finite_ok = false;
              tgts.clear();
              break;
            }
            tgts.push_back(static_cast<VA>(ap.getZExtValue()));
          }
        }
        if (finite_ok) {
          for (VA va : tgts) {
            if (in_va_ranges(va, exec_ranges_) && overlay_.is_mapped(va, 1)) {
              entry.second.push_back(va);
            }
          }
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
  if (!allow_resolution || (!opts_.resolve_indirect_finite_domain && !opts_.resolve_indirect_z3)) {
    return;
  }

  for (int round = 0; round < 128; ++round) {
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

ConcolicReport ExplorerSession::build_report(std::shared_ptr<ConcolicSession> self_sess) {
  if (!auto_bound_syms_.empty()) {
    auto* nmd = mod_->getOrInsertNamedMetadata("karyo.extern_syms");
    nmd->clearOperands();
    auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
    for (const auto& [sym, va] : auto_bound_syms_) {
      llvm::Metadata* ops[2] = {llvm::MDString::get(*ctx_, sym),
                                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))};
      nmd->addOperand(llvm::MDNode::get(*ctx_, ops));
    }
  }

  auto out_lm = LiftedModule::from_bitcode(raw_lm_->to_bitcode(), arch_, opts_.entry_va);
  opt_resolved_sentinel_sites_.clear();
  opt_unresolved_sites_.clear();
  const bool do_regs_only = (opts_.opt_level == "regs_only");
  const bool do_full_opt = opts_.optimize && opts_.opt_level != "none" && !do_regs_only;
  if (do_full_opt || do_regs_only) {
    ConcolicState empty_st;
    empty_st.regs.assign(reg_buf_size_, 0);
    empty_st.reg_known = KnownSet(reg_buf_size_);
    PostOptContext pctx{
        *out_lm,
        fname_,
        arch_,
        overlay_,
        opts_,
        arenas_,
        stack_alloca_idx_,
        iat_imports_,
        [&](VA target) -> std::optional<CallEffect> {
          CallEffect eff;
          TargetKind kind = classify_target(empty_st, /*has_target=*/true, target, /*is_call_or_jmp_out=*/true, eff);
          if (kind != TargetKind::ExternalCall || eff.symbol_name.empty()) return std::nullopt;
          return eff;
        },
        auto_bound_syms_,
        opt_resolved_sentinel_sites_,
        opt_unresolved_sites_,
    };
    ConcolicPostOptimizer optimizer(std::move(pctx));
    if (do_regs_only) {
      optimizer.run_regs_only();
    } else {
      optimizer.run_full();
    }
  }

  ConcolicReport out;
  out.module = std::move(out_lm);
  out.nodes_emitted = rep_.nodes_emitted;
  out.unique_nodes = static_cast<uint32_t>(node_bb_.size());
  out.unique_vstates = static_cast<uint32_t>(seen_vpcs_.size());
  out.external_calls = rep_.external_calls;
  out.vm_exits = rep_.vm_exits;
  out.merge_widens = rep_.merge_widens;
  out.fastfails = rep_.fastfails;
  out.split_cap_hits = rep_.split_cap_hits;
  out.revisit_cap_hits = rep_.revisit_cap_hits;
  out.max_nodes_hits = rep_.max_nodes_hits;
  out.vip_symbolized = rep_.vip_symbolized;
  out.first_vip_lost_va = rep_.first_vip_lost_va;
  out.first_rsp_lost_va = rep_.first_rsp_lost_va;
  out.resolved_indirect = rep_.resolved_indirect;
  out.unresolved_sites = rep_.unresolved_sites;
  out.unresolved_sites.insert(out.unresolved_sites.end(), max_nodes_unresolved_.begin(), max_nodes_unresolved_.end());
  out.unresolved_sites.insert(out.unresolved_sites.end(), opt_unresolved_sites_.begin(), opt_unresolved_sites_.end());
  for (const auto& [bname, site] : indirect_sites_) {
    if (!site.is_tail_call && opt_resolved_sentinel_sites_.contains(bname)) {
      ++out.vm_exits;
      continue;
    }
    out.unresolved_sites.push_back(ConcolicUnresolvedSite{site.from_nk.addr, site.from_nk.vpc,
                                                          site.is_tail_call ? "call_indirect" : "jump_indirect"});
    std::string ssa_nm;
    std::string expr_prev;
    if (site.target_expr) {
      {
        llvm::raw_string_ostream rso(ssa_nm);
        site.target_expr->printAsOperand(rso, /*PrintType=*/false);
        rso.flush();
      }
      {
        llvm::raw_string_ostream rso(expr_prev);
        site.target_expr->print(rso);
        rso.flush();
        while (!expr_prev.empty() && expr_prev.front() == ' ')
          expr_prev.erase(expr_prev.begin());
        if (expr_prev.size() > 160) expr_prev.resize(160);
      }
    }
    out.jump_indirect_sites.push_back(JumpIndirectSiteInfo{site.site_id, bname, site.from_nk.addr, site.from_nk.vpc,
                                                           site.from_nk.rsp, site.from_nk.state_hash, site.is_call_xfer,
                                                           site.is_tail_call, std::move(ssa_nm), site.target_kind,
                                                           site.two_vals, std::move(expr_prev)});
  }
  // Release Python callback closures held in `opts_` so ConcolicSession never creates a
  // reference cycle with caller-owned ConcolicResult/Project objects (`resume()` supplies fresh callbacks).
  opts_.node_key.custom_key_fn = {};
  opts_.call_boundary.custom_call_fn = {};
  opts_.call_boundary.custom_call_effect_fn = {};
  std::sort(out.jump_indirect_sites.begin(), out.jump_indirect_sites.end(),
            [](const JumpIndirectSiteInfo& a, const JumpIndirectSiteInfo& b) { return a.site_id < b.site_id; });
  out.ret_sites = rep_.ret_sites;

  std::map<NodeKey, uint32_t> nk_to_idx;
  out.places.reserve(node_bb_.size());
  for (const auto& [nk, _] : node_bb_) {
    uint32_t idx = static_cast<uint32_t>(out.places.size());
    nk_to_idx[nk] = idx;
    uint32_t rev = 0;
    if (auto rit = node_revisits_.find(nk); rit != node_revisits_.end()) rev = rit->second;
    out.places.push_back(ConcolicNodeInfo{nk.addr, nk.vpc, nk.rsp, nk.state_hash, nk.split_id, rev});
  }
  for (const auto& [src_nk, dst_set] : outgoing_edges_) {
    auto sit = nk_to_idx.find(src_nk);
    if (sit == nk_to_idx.end()) continue;
    for (const auto& dst_nk : dst_set) {
      auto dit = nk_to_idx.find(dst_nk);
      if (dit != nk_to_idx.end()) {
        out.edges.emplace_back(sit->second, dit->second);
      }
    }
  }
  out.session = std::move(self_sess);
  return out;
}

void ExplorerSession::init_registers() {
  auto add_reg = [&](const std::string& nm, uint32_t align = 8) {
    auto vn = sleigh_->register_varnode(nm);
    if (!vn) return;
    reg_buf_size_ = (reg_buf_size_ + align - 1) & ~(align - 1);
    uint32_t coff = reg_buf_size_;
    reg_buf_size_ += vn->size;
    compact_regs_.push_back(CompactReg{nm, vn->offset, vn->size, coff});
    reg_by_name_[to_upper_ascii(nm)] = {coff, vn->size};
  };

  if (arch_ == Arch::X86_64) {
    for (const char* r : state_gpr_order(Arch::X86_64)) {
      add_reg(r, 8);
      if (auto it = reg_by_name_.find(r); it != reg_by_name_.end()) {
        gpr64_compact_offs_.insert(it->second.first);
      }
    }
    for (const char* r : {ip_reg_name(Arch::X86_64), "GS_OFFSET", "FS_OFFSET", "rflags"}) {
      add_reg(r, 8);
    }
    for (uint32_t xi = 0; xi < X86SimdLayout::kMaxZmmRegs; ++xi) {
      std::string zmm_nm = "ZMM" + std::to_string(xi);
      std::string ymm_nm = "YMM" + std::to_string(xi);
      std::string xmm_nm = "XMM" + std::to_string(xi);
      if (sleigh_->register_varnode(zmm_nm)) {
        add_reg(zmm_nm.c_str(), X86SimdLayout::kZmmWidthBytes);
        if (auto it = reg_by_name_.find(zmm_nm); it != reg_by_name_.end()) {
          reg_by_name_[ymm_nm] = {it->second.first, X86SimdLayout::kYmmWidthBytes};
          reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
        }
      } else if (xi < X86SimdLayout::kMaxYmmRegs && sleigh_->register_varnode(ymm_nm)) {
        add_reg(ymm_nm.c_str(), X86SimdLayout::kYmmWidthBytes);
        if (auto it = reg_by_name_.find(ymm_nm); it != reg_by_name_.end()) {
          reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
        }
      } else if (xi < X86SimdLayout::kMaxYmmRegs) {
        add_reg(xmm_nm.c_str(), X86SimdLayout::kXmmWidthBytes);
      }
    }
    // Common sub-register aliases for `read_reg` / `initial_regs`
    auto alias_low = [&](const char* sub, const char* full, uint32_t sz, uint32_t delta = 0) {
      auto it = reg_by_name_.find(full);
      if (it != reg_by_name_.end()) reg_by_name_[sub] = {it->second.first + delta, sz};
    };
    alias_low("EAX", "RAX", 4);
    alias_low("AX", "RAX", 2);
    alias_low("AL", "RAX", 1);
    alias_low("AH", "RAX", 1, 1);
    alias_low("EBX", "RBX", 4);
    alias_low("ECX", "RCX", 4);
    alias_low("EDX", "RDX", 4);
    alias_low("ESI", "RSI", 4);
    alias_low("EDI", "RDI", 4);
    alias_low("EBP", "RBP", 4);
    alias_low("ESP", "RSP", 4);
    alias_low("R8D", "R8", 4);
    alias_low("R9D", "R9", 4);
    alias_low("R10D", "R10", 4);
    alias_low("R11D", "R11", 4);
    alias_low("R12D", "R12", 4);
    alias_low("R13D", "R13", 4);
    alias_low("R14D", "R14", 4);
    alias_low("R15D", "R15", 4);
  } else {
    for (const char* r : state_gpr_order(Arch::X86)) {
      add_reg(r, 4);
    }
    for (const char* r : {ip_reg_name(Arch::X86), "FS_OFFSET", "GS_OFFSET", "eflags"}) {
      add_reg(r, 4);
    }
    for (uint32_t xi = 0; xi < X86SimdLayout::kMaxX86VecRegs; ++xi) {
      std::string zmm_nm = "ZMM" + std::to_string(xi);
      std::string ymm_nm = "YMM" + std::to_string(xi);
      std::string xmm_nm = "XMM" + std::to_string(xi);
      if (sleigh_->register_varnode(zmm_nm)) {
        add_reg(zmm_nm.c_str(), X86SimdLayout::kZmmWidthBytes);
        if (auto it = reg_by_name_.find(zmm_nm); it != reg_by_name_.end()) {
          reg_by_name_[ymm_nm] = {it->second.first, X86SimdLayout::kYmmWidthBytes};
          reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
        }
      } else if (sleigh_->register_varnode(ymm_nm)) {
        add_reg(ymm_nm.c_str(), X86SimdLayout::kYmmWidthBytes);
        if (auto it = reg_by_name_.find(ymm_nm); it != reg_by_name_.end()) {
          reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
        }
      } else {
        add_reg(xmm_nm.c_str(), X86SimdLayout::kXmmWidthBytes);
      }
    }
  }
  for (uint32_t si = 0; si < X86SimdLayout::kX87RegCount; ++si) {
    std::string st_nm = "ST" + std::to_string(si);
    if (sleigh_->register_varnode(st_nm)) {
      add_reg(st_nm.c_str(), X86SimdLayout::kX87WidthBytes);
    }
  }

  for (const char* fl : kX86AllFlagNames) {
    add_reg(fl, 1);
    if (is_x86_core_status_flag(fl)) {
      if (auto vn = sleigh_->register_varnode(fl)) {
        flag_sleigh_offsets_.insert(vn->offset);
      }
    }
  }

  // Reserve extra space for any rare on-demand SLEIGH register varnodes (e.g. x87/AVX-512/CR/DR)
  dynamic_reg_cursor_ = (reg_buf_size_ + 15) & ~15u;
  reg_buf_size_ = dynamic_reg_cursor_ + 2048;

  sp_reg_name_ = sp_reg_name(arch_);
  ret_reg_name_ = ret_reg_name(arch_);
}

void ExplorerSession::init_iat_and_bounds() {
  populate_iat_bindings(image_, synth_imports_, iat_imports_);

  image_lo_ = image_.image_base();
  image_hi_ = image_.image_end();
  for (const auto& sec : image_.sections()) {
    uint64_t end = sec.va + std::max<uint64_t>(sec.virtual_size, sec.raw_size);
    end = (end + 0xFFFULL) & ~0xFFFULL;
    if (has_perm(sec.perm, MemPerm::Exec)) {
      exec_ranges_.emplace_back(sec.va, end);
    }
  }
}

uint32_t ExplorerSession::resolve_reg_compact_off(uint64_t sleigh_off, uint32_t size) {
  for (const auto& cr : compact_regs_) {
    if (sleigh_off >= cr.sleigh_off && (sleigh_off + size) <= (cr.sleigh_off + cr.size)) {
      return cr.compact_off + static_cast<uint32_t>(sleigh_off - cr.sleigh_off);
    }
  }
  for (const auto& dr : dyn_regs_) {
    if (sleigh_off >= dr.sleigh_off && (sleigh_off + size) <= (dr.sleigh_off + dr.size)) {
      return dr.compact_off + static_cast<uint32_t>(sleigh_off - dr.sleigh_off);
    }
    if (sleigh_off < (dr.sleigh_off + dr.size) && dr.sleigh_off < (sleigh_off + size)) {
      throw std::runtime_error("ConcolicExplorer partially overlapping dynamic register access (sleigh_off=" +
                               std::to_string(sleigh_off) + ", size=" + std::to_string(size) + ")");
    }
  }
  uint32_t off = dynamic_reg_cursor_;
  if (size > reg_buf_size_ || off > reg_buf_size_ - size) {
    throw std::runtime_error("ConcolicExplorer register buffer exhausted (sleigh_off=" + std::to_string(sleigh_off) +
                             ", size=" + std::to_string(size) + ")");
  }
  dynamic_reg_cursor_ += size;
  dyn_regs_.push_back(CompactReg{"", sleigh_off, size, off});
  return off;
}

ConcolicState ExplorerSession::build_initial_state(llvm::IRBuilder<>& eb) {
  ConcolicState st;
  st.regs.assign(reg_buf_size_, 0);
  st.reg_known = KnownSet(reg_buf_size_);
  st.reg_known.mark(0, reg_buf_size_, true);
  st.reg_stack_taint = KnownSet(reg_buf_size_);

  auto* i8_ty = eb.getInt8Ty();
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);

  auto set_concrete_reg = [&](const std::string& nm, uint64_t v) {
    auto it = reg_by_name_.find(to_upper_ascii(nm));
    if (it == reg_by_name_.end()) return;
    auto [off, sz] = it->second;
    if (sz > 8) return;
    llvm::APInt ap(sz * 8, v);
    store_le_apint(st.regs.data() + off, ap, sz);
    st.reg_known.mark(off, sz, true);
    bool is_stk = opts_.fresh_stack && sz == ptr_bytes_ && v >= opts_.stack_base && v < stack_arena_end_;
    st.reg_stack_taint.mark(off, sz, is_stk);
    auto* rty = llvm::Type::getIntNTy(*ctx_, sz * 8);
    eb.CreateStore(llvm::ConstantInt::get(rty, ap), eb.CreateInBoundsGEP(i8_ty, out_regs_, eb.getInt64(off)));
  };

  if (opts_.fresh_stack) {
    set_concrete_reg(sp_reg_name_, opts_.stack_top);
    // Push sentinel return address at `[stack_top]`
    for (uint32_t b = 0; b < ptr_bytes_; ++b) {
      uint8_t byte_v = static_cast<uint8_t>((opts_.sentinel_va >> (b * 8)) & 0xFF);
      st.mem_ov.set(opts_.stack_top + b, byte_v);
    }
    if (stack_alloca_idx_ >= 0 &&
        opts_.stack_top + ptr_bytes_ <= arenas_[stack_alloca_idx_].base_va + arenas_[stack_alloca_idx_].size) {
      uint64_t rel = opts_.stack_top - arenas_[stack_alloca_idx_].base_va;
      eb.CreateStore(llvm::ConstantInt::get(iptr_ty, opts_.sentinel_va),
                     eb.CreateInBoundsGEP(i8_ty, arena_allocas_[stack_alloca_idx_], eb.getInt64(rel)));
    }
  }

  if (opts_.teb_base != 0) {
    set_concrete_reg(arch_ == Arch::X86_64 ? "GS_OFFSET" : "FS_OFFSET", opts_.teb_base);
  }

  for (const auto& [rname, rval] : opts_.initial_regs) {
    set_concrete_reg(rname, rval);
  }

  // Mark symbolic input registers & bind LLVM function arguments
  std::vector<std::string> sym_regs = opts_.symbolic_regs;
  if (sym_regs.empty()) {
    if (arch_ == Arch::X86_64) {
      static const char* kDef64[4] = {"RCX", "RDX", "R8", "R9"};
      for (uint32_t i = 0; i < std::min<uint32_t>(opts_.num_args, 4); ++i) {
        sym_regs.emplace_back(kDef64[i]);
      }
    } else {
      static const char* kDef32[2] = {"ECX", "EDX"};
      for (uint32_t i = 0; i < std::min<uint32_t>(opts_.num_args, 2); ++i) {
        sym_regs.emplace_back(kDef32[i]);
      }
    }
  }

  std::unordered_set<std::string> explicit_init_or_arg;
  for (const auto& [rname, _] : opts_.initial_regs) {
    explicit_init_or_arg.insert(to_upper_ascii(rname));
  }
  explicit_init_or_arg.insert(sp_reg_name_);
  explicit_init_or_arg.insert("GS_OFFSET");
  explicit_init_or_arg.insert("FS_OFFSET");

  auto bind_arg_reg = [&](const char* rname, unsigned arg_idx) {
    auto it = reg_by_name_.find(rname);
    if (it == reg_by_name_.end() || arg_idx >= out_fn_->arg_size()) return;
    explicit_init_or_arg.insert(rname);
    auto [off, sz] = it->second;
    st.reg_known.mark(off, sz, false);
    llvm::Value* arg_v = out_fn_->getArg(arg_idx);
    if (sz > ptr_bytes_) {
      arg_v = eb.CreateZExt(arg_v, llvm::Type::getIntNTy(*ctx_, sz * 8));
    }
    eb.CreateStore(arg_v, eb.CreateInBoundsGEP(i8_ty, out_regs_, eb.getInt64(off)));
  };

  auto seed_entry_sym_reg = [&](const std::string& up, uint32_t reg_id) {
    auto it = reg_by_name_.find(up);
    if (it == reg_by_name_.end()) return;
    auto [off, sz] = it->second;
    st.reg_known.mark(off, sz, false);
    auto* rty = llvm::Type::getIntNTy(*ctx_, sz * 8);
    auto* fn_ty = llvm::FunctionType::get(iptr_ty, {eb.getInt32Ty()}, false);
    auto fn_cal = mod_->getOrInsertFunction("karyo.intrinsic.entry_reg", fn_ty);
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
      fdecl->setDoesNotAccessMemory();
      fdecl->setDoesNotThrow();
      fdecl->setWillReturn();
    }
    llvm::Value* ev = eb.CreateCall(fn_cal, {eb.getInt32(reg_id)});
    if (sz > ptr_bytes_) {
      ev = eb.CreateZExt(ev, rty);
    } else if (sz < ptr_bytes_) {
      ev = eb.CreateTrunc(ev, rty);
    }
    eb.CreateStore(ev, eb.CreateInBoundsGEP(i8_ty, out_regs_, eb.getInt64(off)));
  };

  uint32_t sym_id_seq = 100;
  for (const auto& sr : sym_regs) {
    std::string up = to_upper_ascii(sr);
    if (arch_ == Arch::X86_64) {
      if (up == "RCX" || up == "XMM0") {
        bind_arg_reg(up.c_str(), 0);
        continue;
      }
      if (up == "RDX" || up == "XMM1") {
        bind_arg_reg(up.c_str(), 1);
        continue;
      }
      if (up == "R8" || up == "XMM2") {
        bind_arg_reg(up.c_str(), 2);
        continue;
      }
      if (up == "R9" || up == "XMM3") {
        bind_arg_reg(up.c_str(), 3);
        continue;
      }
    } else {
      if (up == "ECX") {
        bind_arg_reg("ECX", 0);
        continue;
      }
      if (up == "EDX") {
        bind_arg_reg("EDX", 1);
        continue;
      }
    }
    explicit_init_or_arg.insert(up);
    seed_entry_sym_reg(up, ++sym_id_seq);
  }

  if (opts_.symbolic_non_arg_regs) {
    uint32_t gpr_idx = 0;
    for (const char* r : state_gpr_order(arch_)) {
      if (std::string_view(r) == sp_reg_name_) continue;
      ++gpr_idx;
      if (!explicit_init_or_arg.contains(r)) {
        seed_entry_sym_reg(r, gpr_idx);
      }
    }
    for (const char* fl : kX86CoreStatusFlags) {
      if (!explicit_init_or_arg.contains(fl)) {
        seed_entry_sym_reg(fl, ++sym_id_seq);
      }
    }
  }

  if (opts_.fresh_stack && opts_.symbolic_caller_stack_args) {
    VA caller_lo = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
    VA caller_hi = opts_.stack_top + (arch_ == Arch::X86_64 ? 0xA8ULL : 0x44ULL);
    for (VA a = caller_lo; a < caller_hi; ++a) {
      st.mem_ov.set(a, SymMemOverlay::kCleanSym);
    }
  }

  return st;
}

std::optional<uint64_t> ExplorerSession::read_reg_u64(const ConcolicState& st, const std::string& nm) const {
  auto it = reg_by_name_.find(to_upper_ascii(nm));
  if (it == reg_by_name_.end()) return std::nullopt;
  auto [off, sz] = it->second;
  if (sz > 8 || !st.reg_known.known(off, sz)) return std::nullopt;
  return load_le_apint(st.regs.data() + off, sz).getZExtValue();
}

bool ExplorerSession::is_writable_unknown(const ConcolicState& st) const {
  return opts_.writable_image_unknown || (opts_.symbolic_store_invalidates_writable && st.writable_image_invalidated);
}

void ExplorerSession::invalidate_writable_image(ConcolicState& st) const {
  st.writable_image_invalidated = true;
  st.mem_ov.invalidate_if([&](VA va) {
    if (opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL) {
      return false;
    }
    if (find_arena_index(va, 1) >= 0) return false;
    MemoryMutability mut = MemoryMutability::Mutable;
    if (overlay_.read_byte(va, &mut) && mut == MemoryMutability::Constant) return false;
    return true;
  });
  for (auto it = st.mem_twoval.begin(); it != st.mem_twoval.end();) {
    VA va = it->first;
    bool is_stack = opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL;
    if (!is_stack && find_arena_index(va, 1) < 0) {
      it = st.mem_twoval.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = st.mem_iat_slot.begin(); it != st.mem_iat_slot.end();) {
    VA va = it->first;
    bool is_stack = opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL;
    if (!is_stack && find_arena_index(va, 1) < 0) {
      it = st.mem_iat_slot.erase(it);
    } else {
      ++it;
    }
  }
}

bool ExplorerSession::may_alias_local_stack(llvm::Value* addr_ir, const ConcolicState& st) const {
  if (!opts_.fresh_stack) return false;
  return concolic::may_alias_local_stack(addr_ir, st, opts_.stack_base, stack_arena_end_, out_regs_,
                                         mod_->getDataLayout());
}

void ExplorerSession::invalidate_non_arena_mem_ov(ConcolicState& st, bool invalidate_stack) const {
  st.mem_ov.invalidate_if([&](VA va) {
    if (opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL) {
      if (invalidate_stack && va < opts_.stack_top) return true;
      return false;
    }
    if (find_arena_index(va, 1) >= 0) return false;
    MemoryMutability mut = MemoryMutability::Mutable;
    if (overlay_.read_byte(va, &mut) && mut == MemoryMutability::Constant) return false;
    return true;
  });
}

bool ExplorerSession::read_concrete_mem(VA va, uint32_t size, const ConcolicState& st, llvm::APInt& out) const {
  if (size == 0 || size > 16) return false;
  llvm::APInt acc(size * 8, 0);
  for (uint32_t i = 0; i < size; ++i) {
    VA bva = va + i;
    int16_t ov = st.mem_ov.get(bva);
    uint8_t b = 0;
    if (ov != SymMemOverlay::kAbsent) {
      if (ov < 0) return false;
      b = static_cast<uint8_t>(ov);
    } else {
      if (opts_.teb_base != 0 && bva >= opts_.teb_base && bva < opts_.teb_base + 0x2000 &&
          !overlay_.is_mapped(bva, 1)) {
        return false;
      }
      MemoryMutability mut = MemoryMutability::Mutable;
      auto mb = overlay_.read_byte(bva, &mut);
      if (!mb || mut == MemoryMutability::Volatile) return false;
      if (mut == MemoryMutability::Mutable &&
          (opts_.writable_image_unknown || (opts_.symbolic_store_invalidates_writable &&
                                            st.writable_image_invalidated && find_arena_index(bva, 1) < 0))) {
        return false;
      }
      b = *mb;
    }
    acc |= (llvm::APInt(size * 8, b) << (i * 8));
  }
  out = std::move(acc);
  return true;
}

void ExplorerSession::read_partial_concrete_mem(VA va, uint32_t size, const ConcolicState& st, uint16_t& out_mask,
                                                std::array<uint8_t, 16>& out_bytes) const {
  out_mask = 0;
  if (size == 0 || size > 16) return;
  for (uint32_t i = 0; i < size; ++i) {
    VA bva = va + i;
    int16_t ov = st.mem_ov.get(bva);
    if (ov != SymMemOverlay::kAbsent) {
      if (ov >= 0) {
        out_mask |= static_cast<uint16_t>(1u << i);
        out_bytes[i] = static_cast<uint8_t>(ov);
      }
    } else {
      if (opts_.teb_base != 0 && bva >= opts_.teb_base && bva < opts_.teb_base + 0x2000 &&
          !overlay_.is_mapped(bva, 1)) {
        continue;
      }
      MemoryMutability mut = MemoryMutability::Mutable;
      auto mb = overlay_.read_byte(bva, &mut);
      if (!mb || mut == MemoryMutability::Volatile) continue;
      if (mut == MemoryMutability::Mutable &&
          (opts_.writable_image_unknown || (opts_.symbolic_store_invalidates_writable &&
                                            st.writable_image_invalidated && find_arena_index(bva, 1) < 0))) {
        continue;
      }
      out_mask |= static_cast<uint16_t>(1u << i);
      out_bytes[i] = *mb;
    }
  }
}

VA ExplorerSession::eval_vpc(const ConcolicState& st) const {
  if (!opts_.node_key.vpc_expr) return 0;
  StateViewImpl view(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                     opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                     opts_.symbolic_store_invalidates_writable);
  return view.eval(*opts_.node_key.vpc_expr).value_or(0);
}

uint64_t ExplorerSession::track_rsp_for(VA next_addr, const ConcolicState& st) const {
  bool track = opts_.node_key.track_rsp_always || in_va_ranges(next_addr, opts_.node_key.track_rsp_in_ranges);
  if (!track) return 0;
  return read_reg_u64(st, sp_reg_name_).value_or(0);
}

bool ExplorerSession::agrees_on_code_ptr_regs(const ConcolicState& prev, const ConcolicState& st) const {
  for (const auto& cr : compact_regs_) {
    if (cr.size != ptr_bytes_ || flag_sleigh_offsets_.contains(cr.sleigh_off)) continue;
    if (cr.compact_off + ptr_bytes_ > prev.reg_known.size() || cr.compact_off + ptr_bytes_ > st.reg_known.size()) {
      continue;
    }
    bool pk = prev.reg_known.known(cr.compact_off, ptr_bytes_);
    bool sk = st.reg_known.known(cr.compact_off, ptr_bytes_);
    if (!pk && !sk) continue;
    VA pv = pk ? load_le_apint(prev.regs.data() + cr.compact_off, ptr_bytes_).getZExtValue() : 0;
    VA sv = sk ? load_le_apint(st.regs.data() + cr.compact_off, ptr_bytes_).getZExtValue() : 0;
    bool p_code = pk && in_va_ranges(pv, exec_ranges_) && overlay_.is_mapped(pv, 1);
    bool s_code = sk && in_va_ranges(sv, exec_ranges_) && overlay_.is_mapped(sv, 1);
    if ((p_code || s_code) && (pk != sk || pv != sv)) return false;
  }
  return true;
}

bool ExplorerSession::agrees_on_full_concrete_state(const ConcolicState& prev, const ConcolicState& st) const {
  for (const auto& cr : compact_regs_) {
    if (flag_sleigh_offsets_.contains(cr.sleigh_off)) continue;
    if (cr.compact_off + cr.size > prev.reg_known.size() || cr.compact_off + cr.size > st.reg_known.size()) continue;
    for (uint32_t i = 0; i < cr.size; ++i) {
      uint32_t off = cr.compact_off + i;
      bool pk = prev.reg_known.known(off, 1);
      bool sk = st.reg_known.known(off, 1);
      if (pk != sk || (pk && prev.regs[off] != st.regs[off])) return false;
    }
  }
  if (!prev.mem_ov.concrete_bytes_equal(st.mem_ov)) return false;
  return true;
}

bool ExplorerSession::states_equal(const ConcolicState& a, const ConcolicState& b) {
  if (a.mem_ov != b.mem_ov || a.writable_image_invalidated != b.writable_image_invalidated ||
      a.stack_addr_escaped != b.stack_addr_escaped || a.reg_stack_taint != b.reg_stack_taint ||
      a.reg_twoval != b.reg_twoval || a.mem_twoval != b.mem_twoval || a.reg_iat_slot != b.reg_iat_slot ||
      a.mem_iat_slot != b.mem_iat_slot || a.branch_tag != b.branch_tag) {
    return false;
  }
  if (a.reg_known.size() != b.reg_known.size()) return false;
  for (size_t i = 0; i < a.reg_known.size(); ++i) {
    bool ak = a.reg_known.known(i, 1);
    bool bk = b.reg_known.known(i, 1);
    if (ak != bk || (ak && a.regs[i] != b.regs[i])) return false;
  }
  return true;
}

NodeKey ExplorerSession::make_node_key(const ConcolicState& st, VA next_addr, VA cur_vpc, uint64_t rsp_key,
                                       uint32_t split_id = 0) const {
  NodeKey nk;
  nk.addr = next_addr;
  nk.vpc = cur_vpc;
  nk.rsp = rsp_key;
  nk.split_id = split_id;

  StateViewImpl view(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                     opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                     opts_.symbolic_store_invalidates_writable);
  uint64_t h = kFnv1aOffset;

  bool in_disp = (opts_.node_key.vpc_expr && cur_vpc == 0) || in_va_ranges(next_addr, opts_.node_key.dispatcher_ranges);

  auto rsp_opt = read_reg_u64(st, sp_reg_name_);
  if (in_disp && rsp_opt && opts_.node_key.dispatcher_stack_window > 0 && *rsp_opt >= opts_.stack_base &&
      *rsp_opt <= stack_arena_end_) {
    uint64_t rsp = *rsp_opt;
    uint64_t hi = std::min<uint64_t>(rsp + opts_.node_key.dispatcher_stack_window, opts_.stack_top);
    uint64_t aligned = (rsp + (ptr_bytes_ - 1)) & ~static_cast<uint64_t>(ptr_bytes_ - 1);
    for (uint64_t a = aligned; a <= hi; a += ptr_bytes_) {
      if (auto v = view.read_mem(a, ptr_bytes_)) {
        bool keep = opts_.node_key.dispatcher_stack_value_ranges.empty()
                        ? (*v >= image_lo_ && *v < image_hi_)
                        : in_va_ranges(*v, opts_.node_key.dispatcher_stack_value_ranges);
        if (keep) {
          nk.disp_stack_vals.emplace_back(a, *v);
          h ^= a;
          h *= kFnv1aPrime;
          h ^= *v;
          h *= kFnv1aPrime;
        }
      }
    }
  } else {
    if (opts_.node_key.hash_tos_in_vm_ranges && rsp_opt) {
      if (auto tos = view.read_mem(*rsp_opt, ptr_bytes_)) {
        bool is_exec_code =
            (in_va_ranges(*tos, exec_ranges_) && overlay_.is_mapped(*tos, 1)) ||
            (!opts_.call_boundary.vm_ranges.empty() && in_va_ranges(*tos, opts_.call_boundary.vm_ranges));
        if (is_exec_code) {
          nk.has_tos = true;
          nk.tos = *tos;
          h ^= *tos;
          h *= kFnv1aPrime;
        }
      }
    }
    for (uint32_t idx = 0; idx < opts_.node_key.key_exprs.size(); ++idx) {
      const auto& ke = opts_.node_key.key_exprs[idx];
      if (!ke) continue;
      if (auto kv = view.eval(*ke)) {
        nk.key_expr_vals.emplace_back(idx, *kv);
        h ^= *kv;
        h *= kFnv1aPrime;
      }
    }
  }

  if (st.branch_tag != 0) {
    nk.branch_tag = st.branch_tag;
    h ^= static_cast<uint64_t>(st.branch_tag) * 0x9e3779b97f4a7c15ULL;
    h *= kFnv1aPrime;
  }

  if (!opts_.node_key.hash_regs_in_ranges.empty()) {
    for (const auto& cr : compact_regs_) {
      if (cr.size != ptr_bytes_ || cr.name == sp_reg_name_) continue;
      if (cr.compact_off + ptr_bytes_ > st.reg_known.size()) continue;
      if (!st.reg_known.known(cr.compact_off, ptr_bytes_)) continue;
      VA rv = load_le_apint(st.regs.data() + cr.compact_off, ptr_bytes_).getZExtValue();
      if (in_va_ranges(rv, opts_.node_key.hash_regs_in_ranges)) {
        nk.reg_range_vals.emplace_back(cr.compact_off, rv);
        h ^= (static_cast<uint64_t>(cr.compact_off) << 48) ^ rv;
        h *= kFnv1aPrime;
      }
    }
  }

  if (opts_.node_key.custom_key_fn) {
    h = opts_.node_key.custom_key_fn(view, next_addr, h);
    nk.has_custom_key = true;
    nk.custom_key = h;
  }
  nk.state_hash = h;
  return nk;
}

llvm::BasicBlock* ExplorerSession::create_node_bb(const NodeKey& nk) {
  std::ostringstream ss;
  ss << "bb_" << std::hex << nk.addr << "_" << nk.vpc << "_" << (nk.rsp & 0xFFFF) << "_" << (nk.state_hash & 0xFFFF);
  return llvm::BasicBlock::Create(*ctx_, ss.str(), out_fn_);
}

const CachedBlock& ExplorerSession::get_or_lift_block(VA start_va) {
  auto it = block_cache_->find(start_va);
  if (it != block_cache_->end()) return *it->second;

  auto cb_ptr = std::make_shared<CachedBlock>();
  CachedBlock& cb = *cb_ptr;
  cb.start_va = start_va;
  VA cur = start_va;
  constexpr size_t kMaxBlockInsns = 256;

  for (size_t i = 0; i < kMaxBlockInsns; ++i) {
    // Stop on 4-zero-byte padding (`00 00 00 00` -> `add [rax], al` runway)
    if (auto u32 = overlay_.read_uint(cur, 4); u32 && *u32 == 0) {
      break;
    }
    auto di = disasm_.decode_one(overlay_, cur);
    if (!di || di->length == 0) break;

    CachedInsn ci;
    ci.dis = *di;
    if (di->mnemonic == "int3" || di->mnemonic == "ud2" || di->mnemonic == "hlt") {
      ci.special = SpecialInsnKind::Trap;
      cb.insns.push_back(std::move(ci));
      break;
    }
    if (di->mnemonic == "int" && di->operands.size() == 1 && di->operands[0].type == "imm" &&
        di->operands[0].imm == 0x29) {
      ci.special = SpecialInsnKind::FastFail;
      cb.insns.push_back(std::move(ci));
      break;
    }
    if (di->mnemonic == "cpuid") {
      ci.special = SpecialInsnKind::Cpuid;
    } else if (di->mnemonic == "rdtsc") {
      ci.special = SpecialInsnKind::Rdtsc;
    } else if (di->mnemonic == "rdtscp") {
      ci.special = SpecialInsnKind::Rdtscp;
    } else if (di->mnemonic == "endbr64" || di->mnemonic == "endbr32" || di->mnemonic == "incsspq" ||
               di->mnemonic == "incsspd" || di->mnemonic == "rdsspq" || di->mnemonic == "rdsspd") {
      ci.pcode.va = cur;
      ci.pcode.length = di->length;
    } else {
      if (di->operands.size() == 1 && is_x86_setcc_mnemonic(di->mnemonic)) {
        ci.is_setcc = true;
      }
      try {
        ci.pcode = sleigh_->lift_insn(overlay_, cur);
      } catch (const std::exception&) {
        if (di->is_branch || di->is_call || di->is_ret) {
          ci.special = SpecialInsnKind::Trap;
          cb.insns.push_back(std::move(ci));
          break;
        }
        ci.special = SpecialInsnKind::SysInsn;
        ci.pcode.va = cur;
        ci.pcode.length = di->length;
      }
    }

    bool term = di->is_branch || di->is_call || di->is_ret;
    cur += di->length;
    cb.insns.push_back(std::move(ci));
    if (term) break;
  }

  // Intra-block dead-flag & dead-unique elimination.
  // In VMs, `push reg; ret` dispatches to another handler expecting flags preserved unless
  // overwritten, so conservatively assume flags are live at block exit.
  if (!cb.insns.empty()) {
    std::vector<PCodeInsn*> pcode_insns;
    pcode_insns.reserve(cb.insns.size());
    for (auto& ci : cb.insns) {
      if (ci.special == SpecialInsnKind::None) {
        pcode_insns.push_back(&ci.pcode);
      }
    }
    eliminate_dead_pcode_ops(pcode_insns, flag_sleigh_offsets_, /*flags_live_at_exit=*/true);
    for (const auto& ci : cb.insns) {
      for (const auto& op : ci.pcode.ops) {
        auto opc = static_cast<ghidra::OpCode>(op.opcode);
        if (opc == ghidra::CPUI_BRANCHIND || opc == ghidra::CPUI_RETURN) {
          cb.has_indirect_transfer = true;
          break;
        }
      }
      if (cb.has_indirect_transfer) break;
    }
    cb.valid = true;
  }

  return *block_cache_->emplace(start_va, std::move(cb_ptr)).first->second;
}

int ExplorerSession::find_arena_index(VA va, uint32_t sz) const {
  for (size_t i = 0; i < arenas_.size(); ++i) {
    if (arena_allocas_[i] && va >= arenas_[i].base_va && (va - arenas_[i].base_va) + sz <= arenas_[i].size) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

void ExplorerSession::emit_unexplored_terminator(VA target_addr, llvm::IRBuilder<>& ir) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto* uty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty}, false);
  auto ufn = mod_->getOrInsertFunction("karyo.intrinsic.unexplored", uty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ufn.getCallee())) {
    fdecl->setDoesNotReturn();
    fdecl->setDoesNotThrow();
  }
  auto* ucall = ir.CreateCall(ufn, {llvm::ConstantInt::get(iptr_ty, target_addr)});
  ucall->setDoesNotReturn();
  ir.CreateUnreachable();
}

void ExplorerSession::emit_unexplored_cap_leaf(const NodeKey& from_nk, VA next_addr, VA next_vpc, const char* reason,
                                               llvm::IRBuilder<>& ir) {
  llvm::BasicBlock* ubb = llvm::BasicBlock::Create(*ctx_, "cap_" + std::string(reason), out_fn_);
  node_fork_bbs_[from_nk].push_back(ubb);
  ir.CreateBr(ubb);
  llvm::IRBuilder<> ub(ubb);
  emit_unexplored_terminator(next_addr, ub);
  rep_.unresolved_sites.push_back(ConcolicUnresolvedSite{next_addr, next_vpc, reason});
}

void ExplorerSession::enqueue_target(const NodeKey& from_nk, VA next_addr, const ConcolicState& st,
                                     llvm::IRBuilder<>& ir) {
  VA next_vpc = eval_vpc(st);
  if (from_nk.vpc != 0 && next_vpc == 0) {
    rep_.vip_symbolized = true;
    if (rep_.first_vip_lost_va == 0) rep_.first_vip_lost_va = from_nk.addr;
  }
  uint64_t next_rsp = track_rsp_for(next_addr, st);
  bool rsp_tracked = opts_.node_key.track_rsp_always || in_va_ranges(next_addr, opts_.node_key.track_rsp_in_ranges);
  if (rsp_tracked && from_nk.rsp != 0 && next_rsp == 0 && rep_.first_rsp_lost_va == 0) {
    rep_.first_rsp_lost_va = from_nk.addr;
  }
  NodeKey tk = make_node_key(st, next_addr, next_vpc, next_rsp, 0);

  const bool in_disp_node =
      (opts_.node_key.vpc_expr && next_vpc == 0) || in_va_ranges(next_addr, opts_.node_key.dispatcher_ranges);

  // Guard dispatcher / indirect-transfer blocks against destructive widening:
  // if `st` disagrees with an existing split on any concrete control-flow dependency
  // (regs/mem read by the block, or `vpc`/`key_exprs`), route `st` to a fresh split so
  // neither path widens `VIP` or an indirect jump target to symbolic!
  auto preserves_key_exprs = [&](const ConcolicState& prev, const ConcolicState& cand_merged) -> bool {
    if (opts_.node_key.vpc_expr && eval_vpc(prev) != 0 && eval_vpc(cand_merged) == 0) {
      return false;
    }
    if (!in_disp_node) {
      StateViewImpl pv(prev, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown, &arenas_,
                       opts_.symbolic_store_invalidates_writable);
      StateViewImpl mv(cand_merged, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown, &arenas_,
                       opts_.symbolic_store_invalidates_writable);
      for (const auto& ke : opts_.node_key.key_exprs) {
        if (!ke) continue;
        if (pv.eval(*ke).has_value() && !mv.eval(*ke).has_value()) return false;
      }
    }
    return true;
  };

  // Check if all control-flow dependencies of split 0 are completely concrete in `st`
  // and split 0 took no symbolic branch (e.g. a concrete table-relocation or init loop):
  // grant `max_concrete_loop_iters` even outside `dispatcher_ranges`.
  bool is_concrete_loop = false;
  NodeKey base_tk = tk;
  base_tk.split_id = 0;
  if (auto dit = node_cf_deps_.find(base_tk); dit != node_cf_deps_.end() && !dit->second.had_symbolic_branch &&
                                              (!dit->second.regs.empty() || !dit->second.mems.empty())) {
    is_concrete_loop = true;
    for (const auto& [coff, sz] : dit->second.regs) {
      if (!st.reg_known.known(coff, sz)) {
        is_concrete_loop = false;
        break;
      }
    }
    if (is_concrete_loop) {
      for (const auto& [mva, sz] : dit->second.mems) {
        llvm::APInt sv;
        if (!read_concrete_mem(mva, sz, st, sv)) {
          is_concrete_loop = false;
          break;
        }
      }
    }
  }

  auto is_concrete_loop_reentry = [&]() -> bool {
    if (!is_concrete_loop || opts_.max_concrete_loop_iters == 0) return false;
    if (!node_bb_.contains(base_tk)) return false;
    if (from_nk.addr == next_addr || from_nk.split_id > 0) return true;
    // Bounded reachability from `base_tk` to `from_nk` detects multi-block concrete loop
    // back-edges while avoiding splitting acyclic diamond merges.
    std::vector<NodeKey> q;
    std::set<NodeKey> vis;
    q.push_back(base_tk);
    vis.insert(base_tk);
    constexpr size_t kMaxBfsNodes = 128;
    for (size_t qi = 0; qi < q.size() && vis.size() <= kMaxBfsNodes; ++qi) {
      auto oit = outgoing_edges_.find(q[qi]);
      if (oit == outgoing_edges_.end()) continue;
      for (const auto& nxt : oit->second) {
        if (nxt == from_nk) return true;
        if (vis.insert(nxt).second) {
          q.push_back(nxt);
        }
      }
    }
    return false;
  };

  const bool track_block_deps = in_disp_node || get_or_lift_block(next_addr).has_indirect_transfer;
  const bool allow_split = track_block_deps || is_concrete_loop_reentry();
  bool split_capped = false;
  if (opts_.max_node_revisits > 0 && allow_split) {
    auto agrees_on_deps = [&](const NodeKey& cand) -> bool {
      const ConcolicState& prev = node_entry_state_.at(cand);
      if (in_disp_node && !opts_.node_key.key_exprs.empty()) {
        StateViewImpl pv(prev, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown, &arenas_,
                         opts_.symbolic_store_invalidates_writable);
        StateViewImpl sv(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown, &arenas_,
                         opts_.symbolic_store_invalidates_writable);
        for (const auto& ke : opts_.node_key.key_exprs) {
          if (!ke) continue;
          auto pkv = pv.eval(*ke);
          if (!pkv) continue;
          auto skv = sv.eval(*ke);
          if (!skv || *pkv != *skv) return false;
        }
      }
      auto dit = node_cf_deps_.find(cand);
      if (cand.split_id == 0 || dit == node_cf_deps_.end()) {
        if (!opts_.node_key.vpc_expr) {
          return agrees_on_full_concrete_state(prev, st);
        }
        if (!agrees_on_code_ptr_regs(prev, st)) return false;
        if (dit == node_cf_deps_.end()) return true;
      }
      for (const auto& [coff, sz] : dit->second.regs) {
        if (!prev.reg_known.known(coff, sz)) continue;
        if (!st.reg_known.known(coff, sz)) return false;
        if (std::memcmp(prev.regs.data() + coff, st.regs.data() + coff, sz) != 0) return false;
      }
      for (const auto& [mva, sz] : dit->second.mems) {
        llvm::APInt pv, sv;
        if (!read_concrete_mem(mva, sz, prev, pv)) continue;
        if (!read_concrete_mem(mva, sz, st, sv) || pv != sv) return false;
      }
      return true;
    };

    const uint32_t max_splits =
        is_concrete_loop ? std::max(opts_.max_node_splits, opts_.max_concrete_loop_iters) : opts_.max_node_splits;
    bool found = false;
    for (uint32_t sid = 0; sid < max_splits; ++sid) {
      tk.split_id = sid;
      if (!node_bb_.contains(tk) || agrees_on_deps(tk)) {
        found = true;
        break;
      }
    }
    if (!found) {
      // Soundness: NEVER wire back to concrete `split_id = 0`! Route into a dedicated widened
      // generalist slot `split_id = max_splits` if key_exprs survive, or mark `@karyo.intrinsic.unexplored`.
      tk.split_id = max_splits;
      split_capped = true;
    }
  }

  auto read_state_reg_u64 = [&](const ConcolicState& st_in, uint32_t off, uint32_t sz) -> std::optional<uint64_t> {
    if (sz == 0 || sz > 8 || !st_in.reg_known.known(off, sz)) return std::nullopt;
    return load_le_apint(st_in.regs.data() + off, sz).getZExtValue();
  };
  auto read_state_mem_u64 = [&](const ConcolicState& st_in, VA va, uint32_t sz) -> std::optional<uint64_t> {
    llvm::APInt ap;
    if (sz == 0 || sz > 8 || !read_concrete_mem(va, sz, st_in, ap)) return std::nullopt;
    return ap.getZExtValue();
  };
  auto join_states = [&](ConcolicState& dst, const ConcolicState& src) {
    // Join reg_twoval and mem_twoval using the lattice Concrete(c) <= TwoVal{v0,v1} <= Top.
    // Preserve `origin_id` only when every surviving entry of that origin has the exact same
    // join provenance (either both sides identical, or one side concrete matching a single
    // consistent outcome across all entries of that origin); otherwise strip `origin_id` to 0.
    enum class OriginJoinKind : uint8_t {
      BothSame = 0,
      DstTvSrcConst0 = 1,
      DstTvSrcConst1 = 2,
      SrcTvDstConst0 = 3,
      SrcTvDstConst1 = 4,
      Invalid = 5,
    };
    std::unordered_map<uint64_t, OriginJoinKind> origin_join_status;
    auto record_origin_join = [&](uint64_t oid, OriginJoinKind kind) {
      if (oid == 0) return;
      auto [it, ins] = origin_join_status.emplace(oid, kind);
      if (!ins && it->second != kind) {
        it->second = OriginJoinKind::Invalid;
      }
    };

    std::map<uint32_t, std::pair<uint32_t, TwoVal>> new_reg_tv;
    for (const auto& [off, ent] : dst.reg_twoval) {
      auto [sz, tv] = ent;
      if (auto sit = src.reg_twoval.find(off); sit != src.reg_twoval.end() && sit->second.first == sz) {
        const TwoVal& stv = sit->second.second;
        if (stv == tv) {
          new_reg_tv[off] = ent;
          record_origin_join(tv.origin_id, OriginJoinKind::BothSame);
        } else if (stv.v0 == tv.v0 && stv.v1 == tv.v1 && stv.bits == tv.bits) {
          new_reg_tv[off] = {sz, tv.strip_origin()};
        }
      } else if (auto sc = read_state_reg_u64(src, off, sz); sc && (*sc == tv.v0 || *sc == tv.v1)) {
        new_reg_tv[off] = ent;
        if (tv.origin_id != 0) {
          bool out = (*sc == tv.val_for(true));
          record_origin_join(tv.origin_id, out ? OriginJoinKind::DstTvSrcConst1 : OriginJoinKind::DstTvSrcConst0);
        }
      }
    }
    for (const auto& [off, ent] : src.reg_twoval) {
      if (new_reg_tv.contains(off)) continue;
      auto [sz, tv] = ent;
      if (auto dc = read_state_reg_u64(dst, off, sz); dc && (*dc == tv.v0 || *dc == tv.v1)) {
        new_reg_tv[off] = ent;
        if (tv.origin_id != 0) {
          bool out = (*dc == tv.val_for(true));
          record_origin_join(tv.origin_id, out ? OriginJoinKind::SrcTvDstConst1 : OriginJoinKind::SrcTvDstConst0);
        }
      }
    }

    std::map<VA, std::pair<uint32_t, TwoVal>> new_mem_tv;
    for (const auto& [va, ent] : dst.mem_twoval) {
      auto [sz, tv] = ent;
      if (auto sit = src.mem_twoval.find(va); sit != src.mem_twoval.end() && sit->second.first == sz) {
        const TwoVal& stv = sit->second.second;
        if (stv == tv) {
          new_mem_tv[va] = ent;
          record_origin_join(tv.origin_id, OriginJoinKind::BothSame);
        } else if (stv.v0 == tv.v0 && stv.v1 == tv.v1 && stv.bits == tv.bits) {
          new_mem_tv[va] = {sz, tv.strip_origin()};
        }
      } else if (auto sc = read_state_mem_u64(src, va, sz); sc && (*sc == tv.v0 || *sc == tv.v1)) {
        new_mem_tv[va] = ent;
        if (tv.origin_id != 0) {
          bool out = (*sc == tv.val_for(true));
          record_origin_join(tv.origin_id, out ? OriginJoinKind::DstTvSrcConst1 : OriginJoinKind::DstTvSrcConst0);
        }
      }
    }
    for (const auto& [va, ent] : src.mem_twoval) {
      if (new_mem_tv.contains(va)) continue;
      auto [sz, tv] = ent;
      if (auto dc = read_state_mem_u64(dst, va, sz); dc && (*dc == tv.v0 || *dc == tv.v1)) {
        new_mem_tv[va] = ent;
        if (tv.origin_id != 0) {
          bool out = (*dc == tv.val_for(true));
          record_origin_join(tv.origin_id, out ? OriginJoinKind::SrcTvDstConst1 : OriginJoinKind::SrcTvDstConst0);
        }
      }
    }

    for (auto& [off, ent] : new_reg_tv) {
      uint64_t oid = ent.second.origin_id;
      if (oid != 0) {
        auto it = origin_join_status.find(oid);
        if (it == origin_join_status.end() || it->second == OriginJoinKind::Invalid) {
          ent.second = ent.second.strip_origin();
        }
      }
    }
    for (auto& [va, ent] : new_mem_tv) {
      uint64_t oid = ent.second.origin_id;
      if (oid != 0) {
        auto it = origin_join_status.find(oid);
        if (it == origin_join_status.end() || it->second == OriginJoinKind::Invalid) {
          ent.second = ent.second.strip_origin();
        }
      }
    }
    if (opts_.fresh_stack) {
      size_t n = std::max(dst.reg_stack_taint.size(), src.reg_stack_taint.size());
      for (size_t i = 0; i < n; ++i) {
        if (src.reg_stack_taint.any(i, 1)) {
          dst.reg_stack_taint.mark(i, 1, true);
        }
      }
    }
    for (size_t i = 0; i < dst.reg_known.size(); ++i) {
      if (dst.reg_known.known(i, 1) && (!src.reg_known.known(i, 1) || dst.regs[i] != src.regs[i])) {
        dst.reg_known.mark(i, 1, false);
      }
    }
    dst.mem_ov.merge_from(src.mem_ov, overlay_,
                          opts_.symbolic_store_invalidates_writable && dst.writable_image_invalidated,
                          opts_.symbolic_store_invalidates_writable && src.writable_image_invalidated,
                          opts_.writable_image_unknown, &arenas_);
    dst.reg_twoval = std::move(new_reg_tv);
    dst.mem_twoval = std::move(new_mem_tv);
    for (auto it = dst.reg_iat_slot.begin(); it != dst.reg_iat_slot.end();) {
      auto sit = src.reg_iat_slot.find(it->first);
      if (sit == src.reg_iat_slot.end() || sit->second != it->second) {
        it = dst.reg_iat_slot.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = dst.mem_iat_slot.begin(); it != dst.mem_iat_slot.end();) {
      auto sit = src.mem_iat_slot.find(it->first);
      if (sit == src.mem_iat_slot.end() || sit->second != it->second) {
        it = dst.mem_iat_slot.erase(it);
      } else {
        ++it;
      }
    }
    dst.writable_image_invalidated = dst.writable_image_invalidated || src.writable_image_invalidated;
    dst.stack_addr_escaped = dst.stack_addr_escaped || src.stack_addr_escaped;
  };

  if (split_capped && !node_bb_.contains(tk)) {
    // Seed generalist widened slot by joining split 0's entry state with `st` so the loop
    // counter immediately widens to symbolic rather than starting concrete!
    NodeKey split0 = tk;
    split0.split_id = 0;
    if (auto s0_it = node_entry_state_.find(split0); s0_it != node_entry_state_.end()) {
      ConcolicState test_merged = s0_it->second;
      join_states(test_merged, st);
      if (!preserves_key_exprs(s0_it->second, test_merged)) {
        ++rep_.split_cap_hits;
        emit_unexplored_cap_leaf(from_nk, next_addr, next_vpc, "split_cap", ir);
        return;
      }
      incoming_edges_[tk][split0] = s0_it->second;
    }
  }

  auto& edge_map = incoming_edges_[tk];
  bool had_prev_edge = false;
  ConcolicState prev_edge_st;
  if (auto existing = edge_map.find(from_nk); existing != edge_map.end()) {
    had_prev_edge = true;
    prev_edge_st = existing->second;
    // Join multiple intra-node forks from the same `from_nk` instead of overwriting
    join_states(existing->second, st);
  } else {
    edge_map[from_nk] = st;
  }
  auto rollback_edge = [&]() {
    if (had_prev_edge) {
      edge_map[from_nk] = std::move(prev_edge_st);
    } else {
      outgoing_edges_[from_nk].erase(tk);
      edge_map.erase(from_nk);
    }
  };
  outgoing_edges_[from_nk].insert(tk);

  // Compute abstract join over all live incoming edges
  auto& edges = incoming_edges_[tk];
  ConcolicState merged = edges.begin()->second;
  for (auto it = std::next(edges.begin()); it != edges.end(); ++it) {
    const ConcolicState& es = it->second;
    join_states(merged, es);
    if (merged.branch_tag != es.branch_tag) merged.branch_tag = 0;
  }

  auto bb_it = node_bb_.find(tk);
  if (bb_it == node_bb_.end()) {
    llvm::BasicBlock* nbb = create_node_bb(tk);
    node_bb_[tk] = nbb;
    node_entry_state_[tk] = std::move(merged);
    if (in_queue_.insert(tk).second) worklist_.push_back(tk);
    ir.CreateBr(nbb);
  } else {
    ConcolicState& prev = node_entry_state_[tk];
    bool changed = !states_equal(prev, merged);
    if (changed) {
      if (!preserves_key_exprs(prev, merged)) {
        ++rep_.revisit_cap_hits;
        rollback_edge();
        emit_unexplored_cap_leaf(from_nk, next_addr, next_vpc, "key_widened", ir);
        return;
      }
      if (node_revisits_[tk] < opts_.max_node_revisits) {
        prev = std::move(merged);
        ++node_revisits_[tk];
        ++rep_.merge_widens;
        if (in_queue_.insert(tk).second) worklist_.push_back(tk);
      } else {
        ++rep_.revisit_cap_hits;
        rollback_edge();
        emit_unexplored_cap_leaf(from_nk, next_addr, next_vpc, "revisit_cap", ir);
        return;
      }
    }
    ir.CreateBr(bb_it->second);
  }
}

}  // namespace karyo::concolic

namespace karyo {

namespace {

uint64_t compute_overlay_fingerprint(const OverlayMap& ov) {
  uint64_t h = concolic::kFnv1aOffset;
  h ^= ov.layer_count();
  h *= concolic::kFnv1aPrime;
  for (const auto& r : ov.regions()) {
    h ^= r.va;
    h *= concolic::kFnv1aPrime;
    h ^= r.data.size();
    h *= concolic::kFnv1aPrime;
    h ^= static_cast<uint64_t>(r.mutability);
    h *= concolic::kFnv1aPrime;
    for (uint8_t b : r.data) {
      h ^= b;
      h *= concolic::kFnv1aPrime;
    }
  }
  return h;
}

}  // namespace

struct ConcolicSession {
  std::unique_ptr<concolic::ExplorerSession> impl;
  std::atomic<bool> consumed{false};
};

struct ConcolicExplorer::Impl {
  std::unordered_map<VA, std::shared_ptr<const concolic::CachedBlock>> block_cache;
  uint64_t overlay_fp = 0;

  void sync_overlay(const OverlayMap& ov) {
    uint64_t fp = compute_overlay_fingerprint(ov);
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
  impl_->sync_overlay(overlay);
  if (opts.resume_session) {
    if (opts.resume_session->consumed.exchange(true) || !opts.resume_session->impl) {
      throw std::invalid_argument(
          "ConcolicExplorer::explore: resume_from session was already consumed by a prior resume call");
    }
    VA prev_va = opts.resume_session->impl->entry_va();
    if (opts.entry_va != 0 && opts.entry_va != prev_va) {
      opts.resume_session->consumed.store(false);
      throw std::invalid_argument("ConcolicExplorer::explore: entry_va does not match resumed session entry_va");
    }
    auto next_sess = std::make_shared<ConcolicSession>();
    next_sess->impl = std::move(opts.resume_session->impl);
    next_sess->impl->rebind_host(sleigh_, impl_->block_cache);
    return next_sess->impl->resume(overlay, opts, next_sess);
  }
  if (opts.entry_va == 0) {
    throw std::invalid_argument("ConcolicExplorer::explore requires a non-zero entry_va");
  }
  auto sess = std::make_shared<ConcolicSession>();
  sess->impl = std::make_unique<concolic::ExplorerSession>(image_, disasm_, sleigh_, overlay, opts, impl_->block_cache);
  return sess->impl->run(sess);
}

std::vector<ConcolicReport> ConcolicExplorer::explore_batch(const OverlayMap& overlay,
                                                            const std::vector<ConcolicOptions>& batch_opts) {
  for (const auto& opts : batch_opts) {
    if (opts.entry_va == 0 && !opts.resume_session) {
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

  unsigned hw = std::thread::hardware_concurrency();
  size_t num_workers = std::min<size_t>(n, std::min<size_t>(4, hw ? hw : 4));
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
          size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= n) break;
          if (batch_opts[idx].resume_session) {
            if (batch_opts[idx].resume_session->consumed.exchange(true) || !batch_opts[idx].resume_session->impl) {
              throw std::invalid_argument("ConcolicExplorer::explore_batch: resume_from session was already consumed");
            }
            auto next_sess = std::make_shared<ConcolicSession>();
            next_sess->impl = std::move(batch_opts[idx].resume_session->impl);
            next_sess->impl->rebind_host(worker_sleigh, wcache);
            out[idx] = next_sess->impl->resume(overlay, batch_opts[idx], next_sess);
          } else {
            auto sess = std::make_shared<ConcolicSession>();
            sess->impl = std::make_unique<concolic::ExplorerSession>(image_, disasm_, worker_sleigh, overlay,
                                                                     batch_opts[idx], wcache);
            out[idx] = sess->impl->run(sess);
          }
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
