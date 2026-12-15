#include "smt_internal.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/smt_ir_eval.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <vector>

namespace karyo::smt_detail {

std::optional<smt::Expr> smt_eval_gep(const llvm::GEPOperator* gep, const llvm::DataLayout& dl, smt::Context& ctx,
                                      uint32_t ptr_bits, const std::function<smt::Expr(const llvm::Value*)>& eval_op,
                                      std::string* err_out) {
  if (!gep || gep->getType()->isVectorTy() || gep->getSourceElementType()->isScalableTy()) {
    if (err_out) *err_out = "Vector or scalable GEP not supported in Bitwuzla";
    return std::nullopt;
  }
  smt::Expr base = eval_op(gep->getPointerOperand());
  llvm::APInt const_off = ir::gep_offset_apint(dl, gep);
  if (gep->accumulateConstantOffset(dl, const_off)) {
    return (base + smt_bv_from_apint(ctx, const_off.sextOrTrunc(ptr_bits))).simplify();
  }

  smt::Expr acc = base;
  llvm::Type* cur_ty = gep->getSourceElementType();
  for (unsigned op_i = 1; op_i < gep->getNumOperands(); ++op_i) {
    smt::Expr idx = eval_op(gep->getOperand(op_i));
    unsigned ibw = idx.bw();
    if (ibw < ptr_bits) idx = smt::sext(idx, ptr_bits - ibw);
    if (ibw > ptr_bits) idx = idx.extract(ptr_bits - 1, 0);
    if (op_i == 1) {
      uint64_t elem_sz = dl.getTypeAllocSize(cur_ty);
      acc = acc + idx * ctx.bv_val(elem_sz, ptr_bits);
    } else if (auto* arr_ty = llvm::dyn_cast<llvm::ArrayType>(cur_ty)) {
      cur_ty = arr_ty->getElementType();
      uint64_t elem_sz = dl.getTypeAllocSize(cur_ty);
      acc = acc + idx * ctx.bv_val(elem_sz, ptr_bits);
    } else if (auto* vec_ty = llvm::dyn_cast<llvm::VectorType>(cur_ty)) {
      cur_ty = vec_ty->getElementType();
      uint64_t elem_sz = dl.getTypeAllocSize(cur_ty);
      acc = acc + idx * ctx.bv_val(elem_sz, ptr_bits);
    } else if (auto* st_ty = llvm::dyn_cast<llvm::StructType>(cur_ty)) {
      auto* idx_ci = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(op_i));
      if (!idx_ci || idx_ci->getValue().getActiveBits() > 32) {
        if (err_out) *err_out = "Invalid struct field index in dynamic GEP";
        return std::nullopt;
      }
      uint64_t field_idx = idx_ci->getZExtValue();
      if (field_idx >= st_ty->getNumElements()) {
        if (err_out) *err_out = "Out-of-bounds struct field index in dynamic GEP";
        return std::nullopt;
      }
      uint64_t field_off = dl.getStructLayout(st_ty)->getElementOffset(static_cast<unsigned>(field_idx));
      if (field_off != 0) {
        acc = acc + ctx.bv_val(field_off, ptr_bits);
      }
      cur_ty = st_ty->getElementType(static_cast<unsigned>(field_idx));
    } else {
      if (err_out) *err_out = "Unsupported aggregate type in dynamic GEP";
      return std::nullopt;
    }
  }
  return acc.simplify();
}

std::optional<AcyclicMergeRegion> collect_acyclic_merge_region(const llvm::PHINode& phi,
                                                               const llvm::DominatorTree& DT) {
  constexpr size_t kMaxMergeRegionBlocks = 16;
  constexpr size_t kMaxMergeIncoming = 8;

  const llvm::BasicBlock* phi_bb = phi.getParent();
  if (!phi_bb) return std::nullopt;
  const llvm::DomTreeNode* dtn = DT.getNode(phi_bb);
  if (!dtn || !dtn->getIDom()) return std::nullopt;
  const llvm::BasicBlock* idom_bb = dtn->getIDom()->getBlock();
  if (!idom_bb || idom_bb == phi_bb) return std::nullopt;

  AcyclicMergeRegion region;
  region.idom_bb = idom_bb;
  llvm::SmallDenseMap<const llvm::BasicBlock*, const llvm::Value*, kMaxMergeIncoming> seen_inc;
  for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
    const llvm::BasicBlock* ibb = phi.getIncomingBlock(i);
    const llvm::Value* inc = phi.getIncomingValue(i);
    if (!ibb || !DT.isReachableFromEntry(ibb)) continue;
    if (ibb == phi_bb) return std::nullopt;
    if (auto it = seen_inc.find(ibb); it != seen_inc.end()) {
      if (it->second != inc) return std::nullopt;
      continue;
    }
    if (region.inc_edges.size() >= kMaxMergeIncoming) return std::nullopt;
    seen_inc.try_emplace(ibb, inc);
    region.inc_edges.emplace_back(ibb, inc);
  }
  if (region.inc_edges.empty()) return std::nullopt;

  llvm::SmallPtrSet<const llvm::BasicBlock*, kMaxMergeRegionBlocks> in_region;
  llvm::SmallVector<const llvm::BasicBlock*, kMaxMergeRegionBlocks> wl;
  for (const auto& [ibb, _] : region.inc_edges) {
    if (in_region.insert(ibb).second) wl.push_back(ibb);
  }
  while (!wl.empty()) {
    const llvm::BasicBlock* cur = wl.pop_back_val();
    if (cur == phi_bb || !DT.dominates(idom_bb, cur)) return std::nullopt;
    if (in_region.size() > kMaxMergeRegionBlocks) return std::nullopt;
    if (cur == idom_bb) continue;
    for (const llvm::BasicBlock* pred : llvm::predecessors(cur)) {
      if (!DT.isReachableFromEntry(pred)) continue;
      if (pred == phi_bb) return std::nullopt;
      if (in_region.insert(pred).second) {
        if (in_region.size() > kMaxMergeRegionBlocks) return std::nullopt;
        wl.push_back(pred);
      }
    }
  }
  if (!in_region.contains(idom_bb)) return std::nullopt;

  llvm::SmallDenseMap<const llvm::BasicBlock*, unsigned, kMaxMergeRegionBlocks> indeg;
  for (const llvm::BasicBlock* u : in_region) {
    indeg[u] = 0;
  }
  for (const llvm::BasicBlock* u : in_region) {
    const auto* br = llvm::dyn_cast<llvm::BranchInst>(u->getTerminator());
    if (!br) return std::nullopt;
    const unsigned nsucc = br->getNumSuccessors();
    for (unsigned si = 0; si < nsucc; ++si) {
      const llvm::BasicBlock* succ = br->getSuccessor(si);
      if (si == 1 && succ == br->getSuccessor(0)) continue;
      if (succ == idom_bb) return std::nullopt;
      if (in_region.contains(succ)) {
        ++indeg[succ];
      } else if (succ != phi_bb) {
        region.has_side_exit = true;
      }
    }
  }

  llvm::SmallVector<const llvm::BasicBlock*, kMaxMergeRegionBlocks> ready;
  for (const llvm::BasicBlock* u : in_region) {
    if (indeg[u] == 0) ready.push_back(u);
  }
  if (ready.size() != 1 || ready[0] != idom_bb) return std::nullopt;

  while (!ready.empty()) {
    const llvm::BasicBlock* u = ready.pop_back_val();
    region.topo.push_back(u);
    const auto* br = llvm::cast<llvm::BranchInst>(u->getTerminator());
    const unsigned nsucc = br->getNumSuccessors();
    for (unsigned si = 0; si < nsucc; ++si) {
      const llvm::BasicBlock* succ = br->getSuccessor(si);
      if (si == 1 && succ == br->getSuccessor(0)) continue;
      if (in_region.contains(succ)) {
        if (--indeg[succ] == 0) ready.push_back(succ);
      }
    }
  }
  if (region.topo.size() != in_region.size()) return std::nullopt;
  return region;
}

bool is_cfg_acyclic_phi(const llvm::PHINode& phi, llvm::SmallVectorImpl<const llvm::Value*>* out_uniq_inc) {
  const llvm::BasicBlock* phi_bb = phi.getParent();
  if (!phi_bb) return false;
  llvm::SmallPtrSet<const llvm::BasicBlock*, 16> inc_bbs;
  llvm::SmallVector<const llvm::Value*, 8> uniq_inc;
  for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
    const llvm::BasicBlock* ibb = phi.getIncomingBlock(i);
    if (!ibb || ibb == phi_bb) return false;
    inc_bbs.insert(ibb);
    const llvm::Value* inc = phi.getIncomingValue(i);
    if (std::find(uniq_inc.begin(), uniq_inc.end(), inc) == uniq_inc.end()) {
      if (uniq_inc.size() >= 8) return false;
      uniq_inc.push_back(inc);
    }
  }
  if (uniq_inc.empty()) return false;

  llvm::SmallPtrSet<const llvm::BasicBlock*, 32> bb_seen;
  llvm::SmallVector<const llvm::BasicBlock*, 32> bb_wl;
  for (const llvm::BasicBlock* succ : llvm::successors(phi_bb)) {
    if (bb_seen.insert(succ).second) bb_wl.push_back(succ);
  }
  while (!bb_wl.empty()) {
    const llvm::BasicBlock* cur_bb = bb_wl.pop_back_val();
    if (inc_bbs.contains(cur_bb)) return false;
    if (bb_seen.size() > 256) return false;
    for (const llvm::BasicBlock* succ : llvm::successors(cur_bb)) {
      if (bb_seen.insert(succ).second) bb_wl.push_back(succ);
    }
  }

  for (const llvm::Value* inc : uniq_inc) {
    llvm::SmallPtrSet<const llvm::Value*, 32> seen;
    llvm::SmallVector<const llvm::Value*, 16> wl{inc};
    while (!wl.empty()) {
      const llvm::Value* cur = wl.pop_back_val();
      if (cur == &phi) return false;
      if (!seen.insert(cur).second) continue;
      if (seen.size() > 256) return false;
      if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
        for (const llvm::Use& u : inst->operands()) {
          if (llvm::isa<llvm::Instruction>(u.get())) wl.push_back(u.get());
        }
      }
    }
  }

  if (out_uniq_inc) {
    out_uniq_inc->assign(uniq_inc.begin(), uniq_inc.end());
  }
  return true;
}

ConeOfInfluenceBuilder::ConeOfInfluenceBuilder(smt::Context& ctx, const llvm::Function& F, Arch arch,
                                               const llvm::DominatorTree& DT,
                                               const ir::TargetWriteSummary& target_writes, const OverlayMap* overlay,
                                               uint32_t max_loop_iters)
    : ctx_(ctx),
      F_(F),
      arch_(arch),
      ptr_bits_(arch_ptr_size(arch) * 8),
      DT_(DT),
      target_writes_(target_writes),
      overlay_(overlay),
      max_loop_iters_(max_loop_iters),
      active_reach_(ctx.bool_val(true)),
      cone_ub_(ctx.bool_val(false)) {}

smt::Expr ConeOfInfluenceBuilder::get_leaf_bv(const llvm::Value* v, unsigned bw) {
  auto it = sym_leaves_.find(v);
  if (it != sym_leaves_.end()) return it->second;
  std::string nm = "coi_leaf_" + std::to_string(next_sym_id_++);
  smt::Expr e = ctx_.bv_const(nm, bw);
  sym_leaves_.emplace(v, e);
  return e;
}

unsigned ConeOfInfluenceBuilder::cone_type_bw(const llvm::Type* ty) {
  if (auto bw = smt_fixed_type_bits(ty, ptr_bits_)) return *bw;
  saw_poison_ = true;
  return ptr_bits_;
}

bool ConeOfInfluenceBuilder::deadline_expired() const {
  return deadline_.has_value() && std::chrono::steady_clock::now() >= *deadline_;
}

std::optional<smt::Expr> ConeOfInfluenceBuilder::try_resolve_guarded_const_load(const llvm::LoadInst* li, unsigned v_bw,
                                                                                int depth) {
  if (!overlay_ || !resolve_guarded_const_loads_ || load_resolve_depth_ >= 2 || max_load_addrs_ == 0) {
    return std::nullopt;
  }
  if (deadline_expired()) {
    timed_out_ = true;
    return std::nullopt;
  }

  const uint64_t load_bytes = v_bw / 8;
  ++load_resolve_depth_;
  smt::Expr ptr_e = eval_cone(li->getPointerOperand(), depth + 1).simplify();
  --load_resolve_depth_;

  if (saw_poison_ || timed_out_) return std::nullopt;
  if (ptr_e.bw() != ptr_bits_) {
    unsigned pbw = ptr_e.bw();
    ptr_e = (pbw < ptr_bits_) ? smt::zext(ptr_e, ptr_bits_ - pbw) : ptr_e.extract(ptr_bits_ - 1, 0);
  }

  if (const std::optional<uint64_t> single_va = ptr_e.as_u64()) {
    if (!target_writes_.may_alias_any(*single_va, load_bytes)) {
      if (auto cval = overlay_->read_const_uint(*single_va, load_bytes)) {
        return ctx_.bv_val(*cval, v_bw);
      }
    }
    return std::nullopt;
  }

  // Build current reachability constraint (dominating guards + any PHI invariants discovered so far).
  smt::Expr cur_reach = active_reach_;
  for (const auto& inv : phi_invariants_) {
    cur_reach = cur_reach && inv;
  }
  cur_reach = cur_reach.simplify();

  smt::Solver s(ctx_);
  s.add(cur_reach);
  std::vector<std::pair<VA, uint64_t>> entries;
  bool exhausted = false;

  for (uint32_t k = 0; k <= max_load_addrs_; ++k) {
    uint32_t check_ms = 250u;
    if (deadline_.has_value()) {
      uint32_t rem = remaining_budget_ms(*deadline_);
      if (rem == 0) {
        timed_out_ = true;
        return std::nullopt;
      }
      check_ms = std::min<uint32_t>(rem, 250u);
    }
    s.set_timeout(check_ms);

    auto res = s.check();
    if (res == smt::Result::UNSAT) {
      exhausted = true;
      break;
    }
    if (res != smt::Result::SAT) {
      return std::nullopt;
    }
    if (k == max_load_addrs_) {
      return std::nullopt;
    }
    const std::optional<uint64_t> addr = s.value(ptr_e).as_u64();
    if (!addr) return std::nullopt;
    if (target_writes_.may_alias_any(*addr, load_bytes)) return std::nullopt;
    auto cval = overlay_->read_const_uint(*addr, load_bytes);
    if (!cval) return std::nullopt;
    entries.emplace_back(static_cast<VA>(*addr), *cval);
    s.add(ptr_e != ctx_.bv_val(*addr, ptr_bits_));
  }

  if (!exhausted || entries.empty()) {
    return std::nullopt;
  }

  smt::Expr tbl_val = ctx_.bv_val(entries.back().second, v_bw);
  for (int i = static_cast<int>(entries.size()) - 2; i >= 0; --i) {
    tbl_val =
        smt::ite(ptr_e == ctx_.bv_val(entries[i].first, ptr_bits_), ctx_.bv_val(entries[i].second, v_bw), tbl_val);
  }
  return tbl_val.simplify();
}

std::optional<smt::Expr> ConeOfInfluenceBuilder::try_eval_acyclic_merge_phi(const llvm::PHINode* phi, unsigned v_bw,
                                                                            int depth, bool& out_any_opaque) {
  auto region = collect_acyclic_merge_region(*phi, DT_);
  if (!region) return std::nullopt;

  const llvm::BasicBlock* phi_bb = phi->getParent();
  const size_t saved_inv_sz = phi_invariants_.size();
  auto saved_constrained = constrained_phis_;
  auto saved_memo = cone_memo_;
  const bool saved_track = track_ub_;
  const bool saved_poison = saw_poison_;
  const bool saved_depth = hit_depth_limit_;
  const bool saved_undef = cone_sub_undef_;
  const bool saved_opaque = cone_has_opaque_leaf_;

  in_progress_phis_.insert(phi);

  bool ok = true;
  bool any_opaque = false;
  llvm::SmallPtrSet<const llvm::BasicBlock*, 16> in_region(region->topo.begin(), region->topo.end());
  std::unordered_map<const llvm::BasicBlock*, smt::Expr> path_to;
  std::unordered_map<const llvm::BasicBlock*, smt::Expr> edge_to_phi;
  path_to.emplace(region->idom_bb, ctx_.bool_val(true));

  auto add_path = [&](std::unordered_map<const llvm::BasicBlock*, smt::Expr>& dst, const llvm::BasicBlock* key,
                      const smt::Expr& cond) {
    auto it = dst.find(key);
    if (it == dst.end()) {
      dst.emplace(key, cond);
    } else {
      it->second = (it->second || cond).simplify();
    }
  };

  for (const llvm::BasicBlock* u : region->topo) {
    if (deadline_expired()) {
      timed_out_ = true;
      ok = false;
      break;
    }
    auto pit = path_to.find(u);
    if (pit == path_to.end()) continue;
    const smt::Expr p_u = pit->second.simplify();
    if (p_u.is_false()) continue;

    const auto* br = llvm::cast<llvm::BranchInst>(u->getTerminator());
    if (!br->isConditional() || br->getSuccessor(0) == br->getSuccessor(1)) {
      const llvm::BasicBlock* succ = br->getSuccessor(0);
      if (succ == phi_bb) {
        add_path(edge_to_phi, u, p_u);
      } else if (in_region.contains(succ)) {
        add_path(path_to, succ, p_u);
      }
      continue;
    }

    cone_ub_ = ctx_.bool_val(false);
    track_ub_ = true;
    saw_poison_ = false;
    hit_depth_limit_ = false;
    cone_sub_undef_ = false;
    cone_has_opaque_leaf_ = false;
    smt::Expr c = eval_cone(br->getCondition(), depth + 1);
    if (cone_has_opaque_leaf_) any_opaque = true;
    const smt::Expr gub = cone_ub_.simplify();
    bool ub_clean = gub.is_false();
    if (!ub_clean && !timed_out_ && !saw_poison_ && !hit_depth_limit_ && !cone_sub_undef_ && c.bw() == 1) {
      smt::Solver s_gub(ctx_, 50, smt::ModelMode::Disabled);
      for (const auto& inv : phi_invariants_) {
        s_gub.add(inv);
      }
      s_gub.add(p_u);
      s_gub.add(gub);
      ub_clean = (s_gub.check() == smt::Result::UNSAT);
    }
    if (timed_out_ || saw_poison_ || hit_depth_limit_ || cone_sub_undef_ || !ub_clean || c.bw() != 1) {
      ok = false;
      break;
    }

    const smt::Expr t_cond = (p_u && (c == ctx_.bv_val(1, 1))).simplify();
    const smt::Expr f_cond = (p_u && (c == ctx_.bv_val(0, 1))).simplify();
    const llvm::BasicBlock* t_bb = br->getSuccessor(0);
    const llvm::BasicBlock* f_bb = br->getSuccessor(1);
    if (t_bb == phi_bb) {
      add_path(edge_to_phi, u, t_cond);
    } else if (in_region.contains(t_bb)) {
      add_path(path_to, t_bb, t_cond);
    }
    if (f_bb == phi_bb) {
      add_path(edge_to_phi, u, f_cond);
    } else if (in_region.contains(f_bb)) {
      add_path(path_to, f_bb, f_cond);
    }
  }

  struct LiveArm {
    smt::Expr cond;
    smt::Expr val;
  };
  std::vector<LiveArm> live_arms;
  if (ok) {
    live_arms.reserve(region->inc_edges.size());
    for (const auto& [ibb, inc] : region->inc_edges) {
      if (deadline_expired()) {
        timed_out_ = true;
        ok = false;
        break;
      }
      auto eit = edge_to_phi.find(ibb);
      if (eit == edge_to_phi.end()) continue;
      const smt::Expr arm_cond = eit->second.simplify();
      if (arm_cond.is_false()) continue;

      cone_ub_ = ctx_.bool_val(false);
      track_ub_ = true;
      saw_poison_ = false;
      hit_depth_limit_ = false;
      cone_sub_undef_ = false;
      cone_has_opaque_leaf_ = false;
      smt::Expr ie = eval_cone(inc, depth + 1);
      if (cone_has_opaque_leaf_) any_opaque = true;
      const smt::Expr iub = cone_ub_.simplify();
      bool ub_clean = iub.is_false();
      if (!ub_clean && !timed_out_ && !saw_poison_ && !hit_depth_limit_ && !cone_sub_undef_ && ie.bw() == v_bw) {
        smt::Solver s_iub(ctx_, 50, smt::ModelMode::Disabled);
        for (const auto& inv : phi_invariants_) {
          s_iub.add(inv);
        }
        s_iub.add(arm_cond);
        s_iub.add(iub);
        ub_clean = (s_iub.check() == smt::Result::UNSAT);
      }
      if (timed_out_ || saw_poison_ || hit_depth_limit_ || cone_sub_undef_ || !ub_clean || ie.bw() != v_bw) {
        ok = false;
        break;
      }
      live_arms.push_back(LiveArm{arm_cond, std::move(ie)});
    }
  }

  in_progress_phis_.erase(phi);
  cone_ub_ = ctx_.bool_val(false);
  track_ub_ = saved_track;
  saw_poison_ = saved_poison;
  hit_depth_limit_ = saved_depth;
  cone_sub_undef_ = saved_undef;
  cone_has_opaque_leaf_ = saved_opaque;

  if (!ok || live_arms.empty()) {
    phi_invariants_.resize(saved_inv_sz);
    constrained_phis_ = std::move(saved_constrained);
    cone_memo_ = std::move(saved_memo);
    return std::nullopt;
  }

  const bool phi_doms_site = (site_bb_ != nullptr) && DT_.dominates(phi_bb, site_bb_);
  const bool use_last_as_else = !region->has_side_exit || phi_doms_site;
  if (region->has_side_exit && phi_doms_site) {
    smt::Expr any_arm = live_arms[0].cond;
    for (size_t i = 1; i < live_arms.size(); ++i) {
      any_arm = any_arm || live_arms[i].cond;
    }
    any_arm = any_arm.simplify();
    if (!any_arm.is_true()) {
      phi_invariants_.push_back(std::move(any_arm));
    }
  }
  if (!use_last_as_else) {
    any_opaque = true;
  }

  smt::Expr expr = use_last_as_else ? live_arms.back().val : get_leaf_bv(phi, v_bw);
  const size_t n_cond = use_last_as_else ? (live_arms.size() - 1) : live_arms.size();
  for (size_t i = n_cond; i-- > 0;) {
    expr = smt::ite(live_arms[i].cond, live_arms[i].val, expr);
  }
  out_any_opaque = any_opaque;
  return expr.simplify();
}

smt::Expr ConeOfInfluenceBuilder::eval_cone(const llvm::Value* v, int depth) {
  const bool prev_undef = cone_sub_undef_;
  const bool prev_opaque = cone_has_opaque_leaf_;
  const smt::Expr prev_ub = cone_ub_;
  cone_sub_undef_ = false;
  cone_has_opaque_leaf_ = false;
  cone_ub_ = ctx_.bool_val(false);
  auto finish = [&](smt::Expr result, bool cache) -> smt::Expr {
    const bool self_undef = cone_sub_undef_;
    const bool self_opaque = cone_has_opaque_leaf_;
    const smt::Expr self_ub = cone_ub_.simplify();
    cone_sub_undef_ = prev_undef || self_undef;
    cone_has_opaque_leaf_ = prev_opaque || self_opaque;
    if (track_ub_ && !self_ub.is_false()) {
      cone_ub_ = (prev_ub || self_ub).simplify();
    } else {
      cone_ub_ = prev_ub;
    }
    if (cache && !self_undef && !saw_poison_ && !timed_out_ && !hit_depth_limit_) {
      cone_memo_.emplace(v, ConeMemoEntry{result, self_ub, self_opaque});
    }
    return result;
  };

  if (deadline_expired()) {
    timed_out_ = true;
    return finish(get_leaf_bv(v, cone_type_bw(v->getType())), /*cache=*/false);
  }

  SmtIREvalContext eval_ctx{
      ctx_,
      ptr_bits_,
      /*eval_operand=*/[&](const llvm::Value* op) -> smt::Expr { return eval_cone(op, cur_depth_ + 1); },
      /*fresh_sym=*/
      [&](const char* prefix, unsigned bw) -> smt::Expr {
        if (std::string_view(prefix) == "undef") {
          cone_sub_undef_ = true;
        }
        std::string nm = std::string("coi_") + prefix + "_" + std::to_string(next_sym_id_++);
        return ctx_.bv_const(nm, bw);
      },
      /*on_ub=*/
      [&](const smt::Expr& defined, const smt::Expr& total_res, unsigned bw) -> smt::Expr {
        if (track_ub_) {
          smt::Expr neg_def = (!defined).simplify();
          if (!neg_def.is_false()) {
            cone_ub_ = (cone_ub_ || neg_def).simplify();
          }
        }
        std::string nm = "coi_ub_" + std::to_string(next_sym_id_++);
        return smt::ite(defined, total_res, ctx_.bv_const(nm, bw));
      },
      /*on_poison=*/
      [&](const llvm::Value*, const std::string&) { saw_poison_ = true; },
      /*on_unsound=*/
      [&](const llvm::Value*, const std::string&) { saw_poison_ = true; },
  };

  if (SmtEvalResult pv = smt_eval_pure_value(v, eval_ctx); pv.ok()) {
    return finish(*pv.expr, /*cache=*/false);
  }

  if (auto mit = cone_memo_.find(v); mit != cone_memo_.end()) {
    if (track_ub_ && !mit->second.ub.is_false()) {
      cone_ub_ = (cone_ub_ || mit->second.ub).simplify();
    }
    if (mit->second.has_opaque_leaf) {
      cone_has_opaque_leaf_ = true;
    }
    return finish(mit->second.value, /*cache=*/false);
  }

  unsigned v_bw = cone_type_bw(v->getType());
  if (depth > 48) {
    hit_depth_limit_ = true;
    return finish(get_leaf_bv(v, v_bw), /*cache=*/false);
  }

  if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
    const llvm::DataLayout& dl = F_.getParent()->getDataLayout();
    int prev_depth = cur_depth_;
    cur_depth_ = depth;
    auto gep_res =
        smt_eval_gep(gep, dl, ctx_, ptr_bits_, [&](const llvm::Value* op) { return eval_cone(op, cur_depth_ + 1); });
    cur_depth_ = prev_depth;
    if (gep_res) {
      return finish(*gep_res, /*cache=*/true);
    }
    cone_has_opaque_leaf_ = true;
    return finish(get_leaf_bv(v, v_bw), /*cache=*/true);
  }

  if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
    if (in_progress_phis_.contains(phi)) {
      hit_depth_limit_ = true;
      return finish(get_leaf_bv(phi, v_bw), /*cache=*/false);
    }
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      const llvm::Value* inc = phi->getIncomingValue(i);
      if (llvm::isa<llvm::PoisonValue>(inc)) {
        saw_poison_ = true;
        return finish(get_leaf_bv(phi, v_bw), /*cache=*/false);
      }
      if (llvm::isa<llvm::UndefValue>(inc)) {
        cone_sub_undef_ = true;
        std::string nm = "coi_phi_undef_" + std::to_string(next_sym_id_++);
        return finish(ctx_.bv_const(nm, v_bw), /*cache=*/false);
      }
    }
    smt::Expr leaf = get_leaf_bv(phi, v_bw);
    bool phi_defined_by_inv = false;
    if (phi->getType()->isIntegerTy() && v_bw <= 64 && phi->getNumIncomingValues() > 0 &&
        phi->getNumIncomingValues() <= 16 && constrained_phis_.insert(phi).second) {
      if (depth < 24) {
        bool any_opaque = false;
        if (auto exact = try_eval_acyclic_merge_phi(phi, v_bw, depth, any_opaque)) {
          if (any_opaque && !llvm::isGuaranteedNotToBeUndefOrPoison(phi, /*AC=*/nullptr, /*CtxI=*/nullptr, &DT_)) {
            cone_has_opaque_leaf_ = true;
          }
          return finish(*exact, /*cache=*/true);
        }
        if (timed_out_) {
          return finish(leaf, /*cache=*/false);
        }
      }
      constexpr size_t kMaxPhiConstSet = 16;
      auto add_unique = [](std::vector<llvm::APInt>& dst, const llvm::APInt& val) -> bool {
        for (const auto& existing : dst) {
          if (existing == val) return false;
        }
        dst.push_back(val);
        return true;
      };

      std::function<bool(const llvm::Value*, const llvm::APInt&, std::vector<llvm::APInt>&, int)> eval_phi_step =
          [&](const llvm::Value* expr, const llvm::APInt& phi_val, std::vector<llvm::APInt>& out_vals,
              int eval_depth) -> bool {
        if (!expr || eval_depth > 16 || !expr->getType()->isIntegerTy()) return false;
        if (expr == phi) {
          add_unique(out_vals, phi_val);
          return out_vals.size() <= kMaxPhiConstSet;
        }
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(expr)) {
          add_unique(out_vals, ci->getValue());
          return out_vals.size() <= kMaxPhiConstSet;
        }
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(expr)) {
          std::vector<llvm::APInt> lhs_vals;
          std::vector<llvm::APInt> rhs_vals;
          if (!eval_phi_step(bo->getOperand(0), phi_val, lhs_vals, eval_depth + 1) ||
              !eval_phi_step(bo->getOperand(1), phi_val, rhs_vals, eval_depth + 1)) {
            return false;
          }
          for (const auto& a : lhs_vals) {
            for (const auto& b : rhs_vals) {
              auto r = ir::eval_binary_inst(*bo, a, b);
              if (!r) return false;
              add_unique(out_vals, *r);
              if (out_vals.size() > kMaxPhiConstSet) return false;
            }
          }
          return !out_vals.empty();
        }
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(expr)) {
          if (!ic->getType()->isIntegerTy(1) || !ic->getOperand(0)->getType()->isIntegerTy()) return false;
          std::vector<llvm::APInt> lhs_vals;
          std::vector<llvm::APInt> rhs_vals;
          if (!eval_phi_step(ic->getOperand(0), phi_val, lhs_vals, eval_depth + 1) ||
              !eval_phi_step(ic->getOperand(1), phi_val, rhs_vals, eval_depth + 1)) {
            return false;
          }
          for (const auto& a : lhs_vals) {
            for (const auto& b : rhs_vals) {
              bool cmp = ir::eval_icmp_op(ic->getPredicate(), a, b);
              add_unique(out_vals, llvm::APInt(1, cmp ? 1 : 0));
            }
          }
          return !out_vals.empty();
        }
        if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(expr)) {
          if (!sel->getCondition()->getType()->isIntegerTy(1)) return false;
          std::vector<llvm::APInt> cond_vals;
          bool cond_known = eval_phi_step(sel->getCondition(), phi_val, cond_vals, eval_depth + 1);
          if (!cond_known && !llvm::isGuaranteedNotToBeUndefOrPoison(sel->getCondition())) return false;
          bool take_true = !cond_known;
          bool take_false = !cond_known;
          if (cond_known) {
            for (const auto& cv : cond_vals) {
              if (cv.isOne()) take_true = true;
              if (cv.isZero()) take_false = true;
            }
          }
          if (take_true && !eval_phi_step(sel->getTrueValue(), phi_val, out_vals, eval_depth + 1)) return false;
          if (take_false && !eval_phi_step(sel->getFalseValue(), phi_val, out_vals, eval_depth + 1)) return false;
          return !out_vals.empty() && out_vals.size() <= kMaxPhiConstSet;
        }
        if (auto* ci = llvm::dyn_cast<llvm::CastInst>(expr)) {
          if (!ci->getSrcTy()->isIntegerTy() || !ci->getDestTy()->isIntegerTy()) return false;
          std::vector<llvm::APInt> src_vals;
          if (!eval_phi_step(ci->getOperand(0), phi_val, src_vals, eval_depth + 1)) return false;
          unsigned dbw = ci->getDestTy()->getIntegerBitWidth();
          for (const auto& sv : src_vals) {
            auto r = ir::eval_cast_inst(*ci, sv, dbw);
            if (!r) return false;
            add_unique(out_vals, *r);
            if (out_vals.size() > kMaxPhiConstSet) return false;
          }
          return !out_vals.empty();
        }
        return false;
      };

      std::vector<llvm::APInt> const_set;
      std::vector<const llvm::Value*> back_edges;
      bool init_ok = true;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        const llvm::Value* inc = phi->getIncomingValue(i);
        if (inc == phi) continue;
        const llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
        if (DT_.dominates(phi->getParent(), inc_bb)) {
          back_edges.push_back(inc);
        } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inc)) {
          add_unique(const_set, ci->getValue());
        } else {
          init_ok = false;
        }
      }

      bool closed = false;
      if (init_ok && !const_set.empty() && const_set.size() <= kMaxPhiConstSet) {
        if (back_edges.empty()) {
          closed = true;
        } else if (max_loop_iters_ > 0) {
          bool step_ok = true;
          for (uint32_t iter = 0; iter < max_loop_iters_ && step_ok; ++iter) {
            std::vector<llvm::APInt> next_vals;
            for (const auto& cur_v : const_set) {
              for (const llvm::Value* be : back_edges) {
                if (!eval_phi_step(be, cur_v, next_vals, 0)) {
                  step_ok = false;
                  break;
                }
              }
              if (!step_ok) break;
            }
            if (!step_ok) break;
            bool any_added = false;
            for (const auto& nv : next_vals) {
              if (add_unique(const_set, nv)) any_added = true;
              if (const_set.size() > kMaxPhiConstSet) {
                step_ok = false;
                break;
              }
            }
            if (!step_ok) break;
            if (!any_added) {
              closed = true;
              break;
            }
          }
          if (step_ok && !closed) {
            bool all_contained = true;
            for (const auto& cur_v : const_set) {
              std::vector<llvm::APInt> check_vals;
              for (const llvm::Value* be : back_edges) {
                if (!eval_phi_step(be, cur_v, check_vals, 0)) {
                  all_contained = false;
                  break;
                }
              }
              if (!all_contained) break;
              for (const auto& cv : check_vals) {
                bool found = false;
                for (const auto& existing : const_set) {
                  if (existing == cv) {
                    found = true;
                    break;
                  }
                }
                if (!found) {
                  all_contained = false;
                  break;
                }
              }
              if (!all_contained) break;
            }
            closed = all_contained;
          }
        }
      }

      if (closed && !const_set.empty()) {
        smt::Expr disj = (leaf == smt_bv_from_apint(ctx_, const_set[0]));
        for (size_t i = 1; i < const_set.size(); ++i) {
          disj = disj || (leaf == smt_bv_from_apint(ctx_, const_set[i]));
        }
        phi_invariants_.push_back(disj.simplify());
        phi_defined_by_inv = true;
      } else if (back_edges.empty() && depth < 24) {
        // Non-constant acyclic merge PHI: verify true CFG acyclicity (no incoming block is
        // reachable from `phi`'s block, rejecting both reducible and irreducible loops), verify no
        // def-use cycle through any PHI reaches `phi` (including mutual recursion), and require
        // every unique incoming expression to evaluate cleanly without UB/poison/undef.
        llvm::SmallVector<const llvm::Value*, 8> uniq_inc;
        if (is_cfg_acyclic_phi(*phi, &uniq_inc)) {
          const size_t saved_inv_sz = phi_invariants_.size();
          auto saved_constrained = constrained_phis_;
          auto saved_memo = cone_memo_;
          const bool saved_track = track_ub_;
          const bool saved_poison = saw_poison_;
          const bool saved_depth = hit_depth_limit_;
          const bool saved_undef = cone_sub_undef_;

          in_progress_phis_.insert(phi);
          std::vector<smt::Expr> inc_exprs;
          inc_exprs.reserve(uniq_inc.size());
          bool all_clean = true;
          bool any_arm_opaque = false;
          for (const llvm::Value* inc : uniq_inc) {
            cone_ub_ = ctx_.bool_val(false);
            track_ub_ = true;
            saw_poison_ = false;
            hit_depth_limit_ = false;
            cone_sub_undef_ = false;
            cone_has_opaque_leaf_ = false;
            smt::Expr ie = eval_cone(inc, depth + 1);
            if (cone_has_opaque_leaf_) any_arm_opaque = true;
            const smt::Expr iub = cone_ub_.simplify();
            bool ub_clean = iub.is_false();
            if (!ub_clean && !timed_out_ && !saw_poison_ && !hit_depth_limit_ && !cone_sub_undef_ && ie.bw() == v_bw) {
              smt::Solver s_iub(ctx_, 50, smt::ModelMode::Disabled);
              for (const auto& inv : phi_invariants_) {
                s_iub.add(inv);
              }
              s_iub.add(iub);
              ub_clean = (s_iub.check() == smt::Result::UNSAT);
            }
            if (timed_out_ || saw_poison_ || hit_depth_limit_ || cone_sub_undef_ || !ub_clean || ie.bw() != v_bw) {
              all_clean = false;
              break;
            }
            inc_exprs.push_back(std::move(ie));
          }
          in_progress_phis_.erase(phi);
          cone_ub_ = ctx_.bool_val(false);
          cone_has_opaque_leaf_ = false;
          track_ub_ = saved_track;
          saw_poison_ = saved_poison;
          hit_depth_limit_ = saved_depth;
          cone_sub_undef_ = saved_undef;
          if (all_clean && !inc_exprs.empty()) {
            smt::Expr disj = (leaf == inc_exprs[0]);
            for (size_t i = 1; i < inc_exprs.size(); ++i) {
              disj = disj || (leaf == inc_exprs[i]);
            }
            phi_invariants_.push_back(disj.simplify());
            phi_defined_by_inv = !any_arm_opaque;
          } else {
            phi_invariants_.resize(saved_inv_sz);
            constrained_phis_ = std::move(saved_constrained);
            cone_memo_ = std::move(saved_memo);
          }
        }
      }
    }
    if (!phi_defined_by_inv && !llvm::isGuaranteedNotToBeUndefOrPoison(phi, /*AC=*/nullptr, /*CtxI=*/nullptr, &DT_)) {
      cone_has_opaque_leaf_ = true;
    }
    return finish(leaf, /*cache=*/true);
  }

  if (auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
    if (overlay_ && !li->isVolatile() && !li->isAtomic() && li->getType()->isIntegerTy() &&
        li->getPointerAddressSpace() == kTargetAS && (v_bw == 8 || v_bw == 16 || v_bw == 32 || v_bw == 64)) {
      const uint64_t load_bytes = v_bw / 8;
      if (auto load_va = ir::extract_const_target_va(li->getPointerOperand(), F_.getParent()->getDataLayout(), arch_)) {
        if (!target_writes_.may_alias_any(*load_va, load_bytes)) {
          if (auto cval = overlay_->read_const_uint(*load_va, load_bytes)) {
            return finish(ctx_.bv_val(*cval, v_bw), /*cache=*/true);
          }
        }
      } else if (auto guarded = try_resolve_guarded_const_load(li, v_bw, depth)) {
        return finish(*guarded, /*cache=*/true);
      }
    }
    if (!llvm::isGuaranteedNotToBeUndefOrPoison(li, /*AC=*/nullptr, /*CtxI=*/nullptr, &DT_)) {
      cone_has_opaque_leaf_ = true;
    }
    return finish(get_leaf_bv(v, v_bw), /*cache=*/true);
  }

  if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(v)) {
    if (!fi->getType()->isIntOrPtrTy()) {
      saw_poison_ = true;
      return finish(get_leaf_bv(v, v_bw), /*cache=*/false);
    }
    const llvm::Value* op = fi->getOperand(0);
    if (llvm::isa<llvm::PoisonValue>(op) || llvm::isa<llvm::UndefValue>(op) || llvm::isa<llvm::LoadInst>(op) ||
        llvm::isa<llvm::CallBase>(op)) {
      return finish(get_leaf_bv(fi, v_bw), /*cache=*/true);
    }
    if (!llvm::isa<llvm::Argument>(op) && !llvm::isGuaranteedNotToBeUndefOrPoison(op, /*AC=*/nullptr, fi, &DT_)) {
      // Evaluate `op` in an isolated poison/UB scope: `freeze` absorbs poison/undef into an
      // arbitrary fixed value (`leaf(fi)`) rather than propagating poison to the outer cone.
      const size_t saved_inv_sz = phi_invariants_.size();
      auto saved_constrained = constrained_phis_;
      auto saved_memo = cone_memo_;
      const bool saved_track = track_ub_;
      const bool saved_poison = saw_poison_;
      const bool saved_depth = hit_depth_limit_;
      const bool saved_undef = cone_sub_undef_;

      cone_ub_ = ctx_.bool_val(false);
      track_ub_ = true;
      saw_poison_ = false;
      hit_depth_limit_ = false;
      cone_sub_undef_ = false;
      cone_has_opaque_leaf_ = false;
      smt::Expr inner = eval_cone(op, depth + 1);
      const smt::Expr inner_ub = cone_ub_.simplify();
      const bool inner_bad = timed_out_ || saw_poison_ || hit_depth_limit_ || cone_sub_undef_ ||
                             cone_has_opaque_leaf_ || inner.bw() != v_bw;

      // `freeze` absorbs inner poison into `leaf(fi)` so its own `self_ub` and `self_opaque` are always `false`.
      cone_ub_ = ctx_.bool_val(false);
      cone_has_opaque_leaf_ = false;
      track_ub_ = saved_track;
      saw_poison_ = saved_poison;
      hit_depth_limit_ = saved_depth;
      cone_sub_undef_ = saved_undef;

      if (!inner_bad && inner_ub.is_false()) {
        // `op` is proven free of UB/poison/undef: `freeze(op) == op` identically.
        return finish(inner, /*cache=*/true);
      }
      if (!inner_bad) {
        // Check if `op`'s cone contains any immediate-UB div/rem (which `freeze` cannot absorb);
        // otherwise `freeze(op) == ite(inner_ub, leaf(fi), op)` is exact for poison flags/overshifts.
        bool has_div_rem = false;
        llvm::SmallPtrSet<const llvm::Value*, 32> seen;
        llvm::SmallVector<const llvm::Value*, 16> wl{op};
        while (!wl.empty() && !has_div_rem) {
          const llvm::Value* cur = wl.pop_back_val();
          if (!seen.insert(cur).second) continue;
          if (seen.size() > 1024) {
            has_div_rem = true;
            break;
          }
          if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
            const unsigned opc = inst->getOpcode();
            if (opc == llvm::Instruction::UDiv || opc == llvm::Instruction::SDiv || opc == llvm::Instruction::URem ||
                opc == llvm::Instruction::SRem) {
              has_div_rem = true;
              break;
            }
            if (llvm::isa<llvm::PHINode>(inst) || llvm::isa<llvm::FreezeInst>(inst)) continue;
            for (const llvm::Use& u : inst->operands()) {
              if (llvm::isa<llvm::Instruction>(u.get())) wl.push_back(u.get());
            }
          }
        }
        if (!has_div_rem) {
          return finish(smt::ite(inner_ub, get_leaf_bv(fi, v_bw), inner).simplify(), /*cache=*/true);
        }
      }
      phi_invariants_.resize(saved_inv_sz);
      constrained_phis_ = std::move(saved_constrained);
      cone_memo_ = std::move(saved_memo);
      return finish(get_leaf_bv(fi, v_bw), /*cache=*/true);
    }
  }

  if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
    int prev_depth = cur_depth_;
    cur_depth_ = depth;
    SmtEvalResult pure_res = smt_eval_pure_instruction(inst, eval_ctx);
    cur_depth_ = prev_depth;
    if (pure_res.ok()) {
      if (llvm::isa<llvm::FreezeInst>(inst)) {
        cone_sub_undef_ = false;
        cone_has_opaque_leaf_ = false;
      }
      return finish(*pure_res.expr, /*cache=*/true);
    }
  }

  if (!llvm::isa<llvm::Argument>(v) && !llvm::isa<llvm::FreezeInst>(v) &&
      !llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, /*CtxI=*/nullptr, &DT_)) {
    cone_has_opaque_leaf_ = true;
  }
  return finish(get_leaf_bv(v, v_bw), /*cache=*/true);
}

smt::Expr ConeOfInfluenceBuilder::collect_dominating_guards(const llvm::BasicBlock& site_bb) {
  smt::Expr reach = ctx_.bool_val(true);
  const llvm::DomTreeNode* node = DT_.getNode(&site_bb);
  for (int hop = 0; hop < 16 && node && node->getIDom(); ++hop) {
    if (deadline_expired()) {
      timed_out_ = true;
      break;
    }
    const llvm::BasicBlock* dom_bb = node->getIDom()->getBlock();

    auto try_add_guard_expr = [&](const llvm::Value* cond_val, const std::function<smt::Expr(const smt::Expr&)>& mk) {
      const size_t saved_inv_sz = phi_invariants_.size();
      auto saved_constrained = constrained_phis_;
      auto saved_memo = cone_memo_;
      const smt::Expr saved_cone_ub = cone_ub_;
      cone_ub_ = ctx_.bool_val(false);
      track_ub_ = true;
      saw_poison_ = false;
      hit_depth_limit_ = false;
      smt::Expr dcond = eval_cone(cond_val, 0);
      track_ub_ = false;
      smt::Expr guard_ub = cone_ub_.simplify();
      cone_ub_ = saved_cone_ub;
      if (!saw_poison_ && !timed_out_ && !hit_depth_limit_ && guard_ub.is_false()) {
        reach = reach && mk(dcond);
      } else {
        hit_depth_limit_ = false;
        phi_invariants_.erase(phi_invariants_.begin() + static_cast<std::ptrdiff_t>(saved_inv_sz),
                              phi_invariants_.end());
        constrained_phis_ = std::move(saved_constrained);
        cone_memo_ = std::move(saved_memo);
      }
    };

    if (const auto* dbr = llvm::dyn_cast<llvm::BranchInst>(dom_bb->getTerminator())) {
      if (dbr->isConditional() && dbr->getSuccessor(0) != dbr->getSuccessor(1)) {
        bool take_true_edge = DT_.dominates(llvm::BasicBlockEdge(dom_bb, dbr->getSuccessor(0)), &site_bb);
        bool take_false_edge =
            !take_true_edge && DT_.dominates(llvm::BasicBlockEdge(dom_bb, dbr->getSuccessor(1)), &site_bb);
        if (take_true_edge || take_false_edge) {
          try_add_guard_expr(dbr->getCondition(),
                             [&](const smt::Expr& c) { return c == ctx_.bv_val(take_true_edge ? 1u : 0u, 1); });
        }
      }
    } else if (const auto* dsw = llvm::dyn_cast<llvm::SwitchInst>(dom_bb->getTerminator())) {
      if (dsw->getCondition()->getType()->isIntegerTy()) {
        const llvm::BasicBlock* def_dest = dsw->getDefaultDest();
        const llvm::BasicBlock* matched_succ = nullptr;
        std::optional<llvm::APInt> matched_val;
        uint32_t dom_case_hits = 0;
        for (const auto& cs : dsw->cases()) {
          const llvm::BasicBlock* csucc = cs.getCaseSuccessor();
          if (DT_.dominates(llvm::BasicBlockEdge(dom_bb, csucc), &site_bb)) {
            matched_succ = csucc;
            matched_val = cs.getCaseValue()->getValue();
            ++dom_case_hits;
          }
        }
        if (dom_case_hits == 1 && matched_succ && matched_succ != def_dest) {
          uint32_t edges_to_succ = 0;
          for (const auto& cs : dsw->cases()) {
            if (cs.getCaseSuccessor() == matched_succ) ++edges_to_succ;
          }
          if (edges_to_succ == 1) {
            try_add_guard_expr(dsw->getCondition(),
                               [&](const smt::Expr& c) { return c == smt_bv_from_apint(ctx_, *matched_val); });
          }
        } else if (dom_case_hits == 0 && dsw->getNumCases() > 0 && dsw->getNumCases() <= 16 &&
                   DT_.dominates(llvm::BasicBlockEdge(dom_bb, def_dest), &site_bb)) {
          bool case_shares_default = false;
          for (const auto& cs : dsw->cases()) {
            if (cs.getCaseSuccessor() == def_dest) {
              case_shares_default = true;
              break;
            }
          }
          if (!case_shares_default) {
            try_add_guard_expr(dsw->getCondition(), [&](const smt::Expr& c) {
              smt::Expr conj = ctx_.bool_val(true);
              for (const auto& cs : dsw->cases()) {
                conj = conj && (c != smt_bv_from_apint(ctx_, cs.getCaseValue()->getValue()));
              }
              return conj;
            });
          }
        }
      }
    }

    node = node->getIDom();
  }
  return reach;
}

ConeSliceResult ConeOfInfluenceBuilder::slice_value_at(const llvm::BasicBlock& site_bb, const llvm::Value* target_val,
                                                       bool resolve_guarded_const_loads, uint32_t max_load_addrs,
                                                       std::optional<std::chrono::steady_clock::time_point> deadline) {
  ConeSliceResult res(ctx_);
  phi_invariants_.clear();
  constrained_phis_.clear();
  in_progress_phis_.clear();
  cone_memo_.clear();
  saw_poison_ = false;
  timed_out_ = false;
  hit_depth_limit_ = false;
  cone_sub_undef_ = false;
  cone_has_opaque_leaf_ = false;
  cone_ub_ = ctx_.bool_val(false);
  active_reach_ = ctx_.bool_val(true);
  deadline_ = deadline;
  site_bb_ = &site_bb;
  resolve_guarded_const_loads_ = false;
  max_load_addrs_ = max_load_addrs;
  load_resolve_depth_ = 0;

  smt::Expr reach_guards = collect_dominating_guards(site_bb);
  if (timed_out_) {
    res.timed_out = true;
    return res;
  }

  active_reach_ = reach_guards;
  resolve_guarded_const_loads_ = resolve_guarded_const_loads;
  saw_poison_ = false;
  hit_depth_limit_ = false;
  cone_ub_ = ctx_.bool_val(false);
  track_ub_ = true;

  res.value = eval_cone(target_val, 0);
  track_ub_ = false;
  resolve_guarded_const_loads_ = false;
  res.saw_poison = saw_poison_;
  res.timed_out = timed_out_;
  res.hit_depth_limit = hit_depth_limit_;
  res.ub = cone_ub_.simplify();

  smt::Expr full_reach = reach_guards;
  for (const auto& inv : phi_invariants_) {
    full_reach = full_reach && inv;
  }
  res.reach = full_reach.simplify();
  return res;
}

std::optional<smt::Expr> ConeOfInfluenceBuilder::eval_in_slice(const llvm::Value* v) {
  if (!v) return std::nullopt;
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return smt_bv_from_apint(ctx_, ci->getValue());
  }
  auto mit = cone_memo_.find(v);
  if (mit == cone_memo_.end() || !mit->second.ub.is_false()) return std::nullopt;
  return mit->second.value;
}

}  // namespace karyo::smt_detail
