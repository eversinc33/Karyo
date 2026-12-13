#include "smt_internal.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/smt_ir_eval.hpp>

#include <llvm/Analysis/ValueTracking.h>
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

smt::Expr ConeOfInfluenceBuilder::eval_cone(const llvm::Value* v, int depth) {
  const bool prev_undef = cone_sub_undef_;
  cone_sub_undef_ = false;
  auto finish = [&](smt::Expr result, bool cache) -> smt::Expr {
    const bool self_undef = cone_sub_undef_;
    cone_sub_undef_ = prev_undef || self_undef;
    if (cache && !self_undef && !saw_poison_ && !timed_out_ && !hit_depth_limit_) {
      cone_memo_.emplace(v, result);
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
    return finish(mit->second, /*cache=*/false);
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
    return finish(get_leaf_bv(v, v_bw), /*cache=*/true);
  }

  if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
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
    if (phi->getType()->isIntegerTy() && v_bw <= 64 && phi->getNumIncomingValues() > 0 &&
        phi->getNumIncomingValues() <= 16 && constrained_phis_.insert(phi).second) {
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
          break;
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
      }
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
    return finish(get_leaf_bv(v, v_bw), /*cache=*/true);
  }

  if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(v)) {
    if (!fi->getType()->isIntOrPtrTy()) {
      saw_poison_ = true;
      return finish(get_leaf_bv(v, v_bw), /*cache=*/false);
    }
    const llvm::Value* op = fi->getOperand(0);
    if (!llvm::isa<llvm::Argument>(op) && !llvm::isGuaranteedNotToBeUndefOrPoison(op, /*AC=*/nullptr, fi, &DT_)) {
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
      }
      return finish(*pure_res.expr, /*cache=*/true);
    }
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
        cone_memo_.clear();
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
  cone_memo_.clear();
  saw_poison_ = false;
  timed_out_ = false;
  hit_depth_limit_ = false;
  cone_sub_undef_ = false;
  cone_ub_ = ctx_.bool_val(false);
  active_reach_ = ctx_.bool_val(true);
  deadline_ = deadline;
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
  if (mit == cone_memo_.end()) return std::nullopt;
  return mit->second;
}

}  // namespace karyo::smt_detail
