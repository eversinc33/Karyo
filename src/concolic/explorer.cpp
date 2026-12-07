#include "post_opt.hpp"
#include "session.hpp"

#include <karyo/emulator.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include "opcodes.hh"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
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
    if (aname != "karyo_cstack" && aname != "stack") {
      VA a_lo = arenas_[i].base_va;
      VA a_hi = a_lo + arenas_[i].size;
      std::map<VA, uint8_t> init_bytes;
      for (const auto& reg : overlay_.regions()) {
        if (reg.data.empty()) continue;
        VA r_lo = reg.va;
        VA r_hi = reg.va + reg.data.size();
        VA o_lo = std::max(a_lo, r_lo);
        VA o_hi = std::min(a_hi, r_hi);
        for (VA va = o_lo; va < o_hi; ++va) {
          init_bytes[va] = reg.data[static_cast<size_t>(va - r_lo)];
        }
      }
      for (const auto& [va, byte_v] : init_bytes) {
        if (byte_v == 0) continue;
        auto* gep = eb.CreateInBoundsGEP(i8_ty, ai, eb.getInt64(va - a_lo));
        eb.CreateStore(eb.getInt8(byte_v), gep);
      }
    }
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
  if (worklist_.empty()) {
    prune_unreachable_nodes();
  }
  if (auto* unexp = mod_->getFunction("karyo.intrinsic.unexplored"); unexp && unexp->use_empty()) {
    unexp->eraseFromParent();
  }
}

void ExplorerSession::prune_unreachable_nodes() {
  if (!out_fn_ || !entry_bb_) return;

  llvm::DenseSet<llvm::BasicBlock*> reachable_bbs;
  std::deque<llvm::BasicBlock*> bq;
  reachable_bbs.insert(entry_bb_);
  bq.push_back(entry_bb_);
  while (!bq.empty()) {
    llvm::BasicBlock* cur = bq.front();
    bq.pop_front();
    for (llvm::BasicBlock* succ : llvm::successors(cur)) {
      if (reachable_bbs.insert(succ).second) {
        bq.push_back(succ);
      }
    }
  }

  std::vector<NodeKey> dead_nodes;
  for (const auto& [nk, bb] : node_bb_) {
    if (!reachable_bbs.contains(bb)) {
      dead_nodes.push_back(nk);
    }
  }

  std::vector<llvm::BasicBlock*> dead_bbs;
  llvm::DenseSet<llvm::BasicBlock*> dead_bb_set;
  for (llvm::BasicBlock& bb : *out_fn_) {
    if (!reachable_bbs.contains(&bb)) {
      dead_bbs.push_back(&bb);
      dead_bb_set.insert(&bb);
    }
  }
  if (dead_nodes.empty() && dead_bbs.empty()) return;

  for (llvm::BasicBlock* dbb : dead_bbs) {
    std::string bn = dbb->getName().str();
    if (auto sit = indirect_sites_.find(bn); sit != indirect_sites_.end()) {
      site_id_to_bname_.erase(sit->second.site_id);
      indirect_sites_.erase(sit);
    }
  }

  for (const NodeKey& nk : dead_nodes) {
    if (auto oit = outgoing_edges_.find(nk); oit != outgoing_edges_.end()) {
      for (const NodeKey& succ : oit->second) {
        if (auto iit = incoming_edges_.find(succ); iit != incoming_edges_.end()) {
          iit->second.erase(nk);
        }
      }
      outgoing_edges_.erase(oit);
    }
    if (auto iit = incoming_edges_.find(nk); iit != incoming_edges_.end()) {
      for (const auto& [pred, _] : iit->second) {
        if (auto oit = outgoing_edges_.find(pred); oit != outgoing_edges_.end()) {
          oit->second.erase(nk);
        }
      }
      incoming_edges_.erase(iit);
    }
    node_bb_.erase(nk);
    node_fork_bbs_.erase(nk);
    node_cf_deps_.erase(nk);
    node_entry_state_.erase(nk);
    node_revisits_.erase(nk);
    expanded_node_targets_.erase(nk);
  }
  if (!dead_nodes.empty()) {
    std::set<NodeKey> dead_nk_set(dead_nodes.begin(), dead_nodes.end());
    for (auto it = indirect_sites_.begin(); it != indirect_sites_.end();) {
      if (dead_nk_set.contains(it->second.from_nk)) {
        site_id_to_bname_.erase(it->second.site_id);
        it = indirect_sites_.erase(it);
      } else {
        ++it;
      }
    }
  }

  for (auto& [_, fvec] : node_fork_bbs_) {
    fvec.erase(std::remove_if(fvec.begin(), fvec.end(), [&](llvm::BasicBlock* bb) { return dead_bb_set.contains(bb); }),
               fvec.end());
  }

  for (llvm::BasicBlock* dbb : dead_bbs) {
    for (llvm::BasicBlock* succ : llvm::successors(dbb)) {
      if (reachable_bbs.contains(succ)) {
        succ->removePredecessor(dbb);
      }
    }
  }
  for (llvm::BasicBlock* dbb : dead_bbs) {
    while (!dbb->empty()) {
      llvm::Instruction& inst = dbb->back();
      if (!inst.getType()->isVoidTy()) {
        inst.replaceAllUsesWith(llvm::PoisonValue::get(inst.getType()));
      }
      inst.eraseFromParent();
    }
  }
  for (llvm::BasicBlock* dbb : dead_bbs) {
    dbb->eraseFromParent();
  }
  if (auto* jfn = mod_->getFunction("karyo.jump_indirect"); jfn && jfn->use_empty()) {
    jfn->eraseFromParent();
  }
}

void ExplorerSession::prune_dead_sites_and_peel(const std::unordered_set<uint64_t>& dead_sids,
                                                const std::unordered_map<uint64_t, std::vector<VA>>& skip_targets,
                                                const std::unordered_map<std::string, std::vector<VA>>& skip_names) {
  if (dead_sids.empty() || !out_fn_ || !entry_bb_) return;

  llvm::DenseSet<llvm::BasicBlock*> dead_set;
  std::deque<llvm::BasicBlock*> work;

  auto seal_block_unreachable = [&](llvm::BasicBlock* bb) {
    if (llvm::Instruction* term = bb->getTerminator()) {
      llvm::SmallVector<llvm::BasicBlock*, 4> succs(llvm::successors(bb));
      for (llvm::BasicBlock* s : succs) {
        s->removePredecessor(bb);
      }
      term->eraseFromParent();
    }
    new llvm::UnreachableInst(*ctx_, bb);
  };

  for (uint64_t sid : dead_sids) {
    if (skip_targets.contains(sid)) continue;
    auto bn_it = site_id_to_bname_.find(sid);
    if (bn_it == site_id_to_bname_.end()) continue;
    std::string bname = bn_it->second;
    if (skip_names.contains(bname)) continue;
    auto sit = indirect_sites_.find(bname);
    if (sit == indirect_sites_.end()) {
      site_id_to_bname_.erase(bn_it);
      continue;
    }
    llvm::BasicBlock* bb = sit->second.bb;
    llvm::CallInst* call = sit->second.call;
    bool is_tail = sit->second.is_tail_call;
    site_id_to_bname_.erase(bn_it);
    indirect_sites_.erase(sit);
    if (is_tail) {
      if (rep_.external_calls > 0) --rep_.external_calls;
      if (rep_.vm_exits > 0) --rep_.vm_exits;
    }
    if (!bb || bb == entry_bb_) continue;

    seal_block_unreachable(bb);
    if (call && call->getParent() == bb) {
      if (!call->getType()->isVoidTy()) {
        call->replaceAllUsesWith(llvm::PoisonValue::get(call->getType()));
      }
      call->eraseFromParent();
    }
    if (dead_set.insert(bb).second) {
      work.push_back(bb);
    }
  }
  if (dead_set.empty()) return;

  // Iteratively peel predecessor branches/switches whose outgoing targets are proven dead.
  while (!work.empty()) {
    llvm::BasicBlock* dbb = work.front();
    work.pop_front();
    llvm::SmallVector<llvm::BasicBlock*, 8> preds;
    llvm::DenseSet<llvm::BasicBlock*> seen_p;
    for (llvm::BasicBlock* p : llvm::predecessors(dbb)) {
      if (p && p != dbb && !dead_set.contains(p) && seen_p.insert(p).second) {
        preds.push_back(p);
      }
    }
    for (llvm::BasicBlock* p : preds) {
      llvm::Instruction* term = p->getTerminator();
      if (!term) continue;
      if (auto* br = llvm::dyn_cast<llvm::BranchInst>(term)) {
        if (br->isUnconditional()) {
          if (dead_set.contains(br->getSuccessor(0)) && p != entry_bb_) {
            seal_block_unreachable(p);
            if (dead_set.insert(p).second) work.push_back(p);
          }
        } else {
          llvm::BasicBlock* t_bb = br->getSuccessor(0);
          llvm::BasicBlock* f_bb = br->getSuccessor(1);
          bool t_dead = dead_set.contains(t_bb);
          bool f_dead = dead_set.contains(f_bb);
          if (t_dead && f_dead) {
            if (p != entry_bb_) {
              seal_block_unreachable(p);
              if (dead_set.insert(p).second) work.push_back(p);
            }
          } else if (t_dead) {
            t_bb->removePredecessor(p);
            br->eraseFromParent();
            llvm::BranchInst::Create(f_bb, p);
          } else if (f_dead) {
            f_bb->removePredecessor(p);
            br->eraseFromParent();
            llvm::BranchInst::Create(t_bb, p);
          }
        }
      } else if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
        llvm::SmallVector<llvm::ConstantInt*, 8> dead_cases;
        for (const auto& ci : sw->cases()) {
          if (dead_set.contains(ci.getCaseSuccessor())) {
            dead_cases.push_back(ci.getCaseValue());
          }
        }
        for (llvm::ConstantInt* cv : dead_cases) {
          auto cit = sw->findCaseValue(cv);
          if (cit != sw->case_default()) {
            cit->getCaseSuccessor()->removePredecessor(p);
            sw->removeCase(cit);
          }
        }
        bool def_dead = dead_set.contains(sw->getDefaultDest());
        if (def_dead && sw->getNumCases() == 0) {
          if (p != entry_bb_) {
            seal_block_unreachable(p);
            if (dead_set.insert(p).second) work.push_back(p);
          }
        } else if (def_dead && sw->getNumCases() == 1) {
          llvm::BasicBlock* live_dst = sw->case_begin()->getCaseSuccessor();
          sw->getDefaultDest()->removePredecessor(p);
          sw->eraseFromParent();
          llvm::BranchInst::Create(live_dst, p);
        }
      }
    }
  }

  prune_unreachable_nodes();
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

bool ExplorerSession::may_alias_local_stack(llvm::Value* addr_ir, const ExecStep& s) const {
  if (!opts_.fresh_stack) return false;
  if (s.block_stack_taint != s.st.reg_stack_taint) {
    ConcolicState tmp = s.st;
    tmp.reg_stack_taint = s.block_stack_taint;
    return concolic::may_alias_local_stack(addr_ir, tmp, opts_.stack_base, stack_arena_end_, out_regs_,
                                           mod_->getDataLayout());
  }
  return concolic::may_alias_local_stack(addr_ir, s.st, opts_.stack_base, stack_arena_end_, out_regs_,
                                         mod_->getDataLayout());
}

void ExplorerSession::invalidate_non_arena_mem_ov(ConcolicState& st, bool invalidate_stack) const {
  st.mem_ov.invalidate_if([&](VA va) {
    if (opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL) {
      return false;
    }
    if (find_arena_index(va, 1) >= 0) return false;
    MemoryMutability mut = MemoryMutability::Mutable;
    if (overlay_.read_byte(va, &mut) && mut == MemoryMutability::Constant) return false;
    return true;
  });
  if (invalidate_stack && opts_.fresh_stack) {
    if (opts_.stack_base < opts_.stack_top) {
      st.mem_ov.invalidate_range(opts_.stack_base, opts_.stack_top, SymMemOverlay::kDirtySym, /*mark_absent=*/false);
    }
    const VA home_lo = opts_.stack_top + ptr_bytes_;
    if (home_lo < stack_arena_end_) {
      st.mem_ov.invalidate_range(home_lo, stack_arena_end_, SymMemOverlay::kDirtySym, /*mark_absent=*/false);
    }
  }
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
                     opts_.symbolic_store_invalidates_writable, 0);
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
      a.mem_iat_slot != b.mem_iat_slot || a.branch_tag != b.branch_tag || a.call_stack != b.call_stack) {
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
                     opts_.symbolic_store_invalidates_writable, next_addr);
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
    if (opts_.node_key.hash_call_stack) {
      std::vector<VA> active_frames;
      for (const auto& frame : st.call_stack) {
        if (frame.sp_at_push != 0) {
          if (rsp_opt && *rsp_opt > frame.sp_at_push) continue;
          auto slot_val = view.read_mem(frame.sp_at_push, ptr_bytes_);
          if (!slot_val || *slot_val != frame.ret_va) continue;
        }
        active_frames.push_back(frame.ret_va);
      }
      if (!active_frames.empty()) {
        nk.call_stack = std::move(active_frames);
        for (VA frame_ret : nk.call_stack) {
          h ^= frame_ret;
          h *= kFnv1aPrime;
        }
      } else if (rsp_opt) {
        if (auto tos = view.read_mem(*rsp_opt, ptr_bytes_)) {
          bool is_exec_code =
              (in_va_ranges(*tos, exec_ranges_) && overlay_.is_mapped(*tos, 1)) ||
              (!opts_.call_boundary.internal_ranges.empty() && in_va_ranges(*tos, opts_.call_boundary.internal_ranges));
          if (is_exec_code) {
            nk.has_tos = true;
            nk.tos = *tos;
            h ^= *tos;
            h *= kFnv1aPrime;
          }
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

void ExplorerSession::enqueue_target(const NodeKey& from_nk, VA next_addr, const ConcolicState& st_in,
                                     llvm::IRBuilder<>& ir) {
  ConcolicState st_pruned;
  const ConcolicState* st_ptr = &st_in;
  if (!st_in.call_stack.empty()) {
    auto cur_rsp = read_reg_u64(st_in, sp_reg_name_);
    StateViewImpl view(st_in, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                       opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                       opts_.symbolic_store_invalidates_writable, next_addr);
    auto frame_dead = [&](const CallFrame& frame) -> bool {
      if (frame.sp_at_push == 0) return false;
      if (cur_rsp && *cur_rsp > frame.sp_at_push) return true;
      auto slot_val = view.read_mem(frame.sp_at_push, ptr_bytes_);
      return !slot_val || *slot_val != frame.ret_va;
    };
    bool any_dead = false;
    for (const auto& frame : st_in.call_stack) {
      if (frame_dead(frame)) {
        any_dead = true;
        break;
      }
    }
    if (any_dead) {
      st_pruned = st_in;
      st_pruned.call_stack.erase(std::remove_if(st_pruned.call_stack.begin(), st_pruned.call_stack.end(), frame_dead),
                                 st_pruned.call_stack.end());
      st_ptr = &st_pruned;
    }
  }
  const ConcolicState& st = *st_ptr;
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
    auto is_orphaned_own_succ = [&](const NodeKey& cand) -> bool {
      if (!reemit_prev_outgoing_ || !reemit_prev_outgoing_->contains(cand)) return false;
      auto eit = incoming_edges_.find(cand);
      return eit != incoming_edges_.end() && eit->second.empty();
    };
    bool found = false;
    for (uint32_t sid = 0; sid < max_splits; ++sid) {
      tk.split_id = sid;
      if (!node_bb_.contains(tk) || agrees_on_deps(tk) || is_orphaned_own_succ(tk)) {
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

  const StateJoinContext jctx{
      overlay_,
      arenas_,
      opts_.teb_base,
      opts_.fresh_stack,
      opts_.writable_image_unknown,
      opts_.symbolic_store_invalidates_writable,
  };

  if (split_capped && !node_bb_.contains(tk)) {
    // Seed generalist widened slot by joining split 0's entry state with `st` so the loop
    // counter immediately widens to symbolic rather than starting concrete!
    NodeKey split0 = tk;
    split0.split_id = 0;
    if (auto s0_it = node_entry_state_.find(split0); s0_it != node_entry_state_.end()) {
      ConcolicState test_merged = s0_it->second;
      join_concolic_states(test_merged, st, jctx);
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
    join_concolic_states(existing->second, st, jctx);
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
    join_concolic_states(merged, it->second, jctx, /*merge_branch_tag=*/true);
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
