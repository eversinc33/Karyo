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

uint32_t Z3Engine::fold_opaque_predicates(llvm::Module& mod, Arch arch, const OverlayMap* overlay, uint32_t timeout_ms,
                                          uint32_t max_loop_iters) {
  llvm::Function* F = find_main_func_mut(mod);
  if (!F) return 0;

  try {
    llvm::DominatorTree DT(*F);
    const passes::TargetWriteSummary target_writes = passes::TargetWriteSummary::collect(*F, arch);
    const uint32_t ptr_bits = (arch == Arch::X86_64) ? 64 : 32;

    z3::context ctx;
    z3::params p(ctx);
    p.set("timeout", std::min<uint32_t>(timeout_ms, 250u));

    std::unordered_map<const llvm::Value*, z3::expr> sym_leaves;
    uint32_t next_sym_id = 0;
    bool saw_poison = false;

    auto get_leaf_bv = [&](const llvm::Value* v, unsigned bw) -> z3::expr {
      auto it = sym_leaves.find(v);
      if (it != sym_leaves.end()) return it->second;
      std::string nm = "op_leaf_" + std::to_string(next_sym_id++);
      z3::expr e = ctx.bv_const(nm.c_str(), bw);
      sym_leaves.emplace(v, e);
      return e;
    };

    std::unordered_map<const llvm::Value*, z3::expr> cone_memo;
    std::vector<z3::expr> phi_invariants;
    std::unordered_set<const llvm::PHINode*> constrained_phis;
    z3::expr cone_ub = ctx.bool_val(false);
    bool track_ub = false;

    auto cone_type_bw = [&](const llvm::Type* ty) -> unsigned {
      if (auto bw = z3_fixed_type_bits(ty, ptr_bits)) return *bw;
      saw_poison = true;
      return ptr_bits;
    };

    int cur_depth = 0;
    bool cone_sub_undef = false;
    std::function<z3::expr(const llvm::Value*, int)> eval_cone;
    Z3IREvalContext cone_eval_ctx{
        ctx,
        ptr_bits,
        /*eval_operand=*/[&](const llvm::Value* op) -> z3::expr { return eval_cone(op, cur_depth + 1); },
        /*fresh_sym=*/
        [&](const char* prefix, unsigned bw) -> z3::expr {
          if (std::string_view(prefix) == "undef") {
            cone_sub_undef = true;
          }
          std::string nm = std::string("op_") + prefix + "_" + std::to_string(next_sym_id++);
          return ctx.bv_const(nm.c_str(), bw);
        },
        /*on_ub=*/
        [&](const z3::expr& defined, const z3::expr& total_res, unsigned bw) -> z3::expr {
          if (track_ub) {
            z3::expr neg_def = (!defined).simplify();
            if (!neg_def.is_false()) {
              cone_ub = (cone_ub || neg_def).simplify();
            }
          }
          std::string nm = "op_ub_" + std::to_string(next_sym_id++);
          return z3::ite(defined, total_res, ctx.bv_const(nm.c_str(), bw));
        },
        /*on_poison=*/
        [&](const llvm::Value*, const std::string&) { saw_poison = true; },
        /*on_unsound=*/
        [&](const llvm::Value*, const std::string&) { saw_poison = true; },
    };

    eval_cone = [&](const llvm::Value* v, int depth) -> z3::expr {
      const bool prev_undef = cone_sub_undef;
      cone_sub_undef = false;
      auto finish = [&](z3::expr result, bool cache) -> z3::expr {
        const bool self_undef = cone_sub_undef;
        cone_sub_undef = prev_undef || self_undef;
        if (cache && !self_undef) {
          cone_memo.emplace(v, result);
        }
        return result;
      };

      if (Z3EvalResult pv = z3_eval_pure_value(v, cone_eval_ctx); pv.ok()) {
        return finish(*pv.expr, /*cache=*/false);
      }

      if (auto mit = cone_memo.find(v); mit != cone_memo.end()) {
        return finish(mit->second, /*cache=*/false);
      }

      unsigned v_bw = cone_type_bw(v->getType());
      if (depth > 48) {
        return finish(get_leaf_bv(v, v_bw), /*cache=*/false);
      }

      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        z3::expr leaf = get_leaf_bv(phi, v_bw);
        if (phi->getType()->isIntegerTy() && v_bw <= 64 && phi->getNumIncomingValues() > 0 &&
            phi->getNumIncomingValues() <= 16 && constrained_phis.insert(phi).second) {
          constexpr size_t kMaxPhiConstSet = 16;
          auto add_unique = [](std::vector<llvm::APInt>& dst, const llvm::APInt& val) -> bool {
            for (const auto& existing : dst) {
              if (existing == val) return false;
            }
            dst.push_back(val);
            return true;
          };

          // Concrete pure-integer evaluator for back-edge transition expressions of `phi`.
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
                  unsigned bw = a.getBitWidth();
                  llvm::APInt r(bw, 0);
                  switch (bo->getOpcode()) {
                    case llvm::Instruction::Add:
                      r = a + b;
                      break;
                    case llvm::Instruction::Sub:
                      r = a - b;
                      break;
                    case llvm::Instruction::Mul:
                      r = a * b;
                      break;
                    case llvm::Instruction::UDiv:
                      if (b.isZero()) return false;
                      r = a.udiv(b);
                      break;
                    case llvm::Instruction::SDiv:
                      if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes())) return false;
                      r = a.sdiv(b);
                      break;
                    case llvm::Instruction::URem:
                      if (b.isZero()) return false;
                      r = a.urem(b);
                      break;
                    case llvm::Instruction::SRem:
                      if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes())) return false;
                      r = a.srem(b);
                      break;
                    case llvm::Instruction::Shl:
                      if (b.uge(bw)) return false;
                      r = a.shl(b);
                      break;
                    case llvm::Instruction::LShr:
                      if (b.uge(bw)) return false;
                      r = a.lshr(b);
                      break;
                    case llvm::Instruction::AShr:
                      if (b.uge(bw)) return false;
                      r = a.ashr(b);
                      break;
                    case llvm::Instruction::And:
                      r = a & b;
                      break;
                    case llvm::Instruction::Or:
                      r = a | b;
                      break;
                    case llvm::Instruction::Xor:
                      r = a ^ b;
                      break;
                    default:
                      return false;
                  }
                  add_unique(out_vals, r);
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
                  bool cmp = llvm::ICmpInst::compare(a, b, ic->getPredicate());
                  add_unique(out_vals, llvm::APInt(1, cmp ? 1 : 0));
                }
              }
              return !out_vals.empty();
            }
            if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(expr)) {
              if (!sel->getCondition()->getType()->isIntegerTy(1)) return false;
              std::vector<llvm::APInt> cond_vals;
              bool cond_known = eval_phi_step(sel->getCondition(), phi_val, cond_vals, eval_depth + 1);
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
                llvm::APInt r = sv;
                switch (ci->getOpcode()) {
                  case llvm::Instruction::Trunc:
                    r = sv.trunc(dbw);
                    break;
                  case llvm::Instruction::ZExt:
                    r = sv.zext(dbw);
                    break;
                  case llvm::Instruction::SExt:
                    r = sv.sext(dbw);
                    break;
                  case llvm::Instruction::BitCast:
                    if (sv.getBitWidth() != dbw) return false;
                    break;
                  default:
                    return false;
                }
                add_unique(out_vals, r);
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
            if (DT.dominates(phi->getParent(), inc_bb)) {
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
            } else if (max_loop_iters > 0) {
              bool step_ok = true;
              for (uint32_t iter = 0; iter < max_loop_iters && step_ok; ++iter) {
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
              // Verify inductive closure of `const_set` after exhausting expansion iterations.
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
            z3::expr disj = (leaf == z3_bv_from_apint(ctx, const_set[0]));
            for (size_t i = 1; i < const_set.size(); ++i) {
              disj = disj || (leaf == z3_bv_from_apint(ctx, const_set[i]));
            }
            phi_invariants.push_back(disj.simplify());
          }
        }
        return finish(leaf, /*cache=*/true);
      }

      if (auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
        if (overlay && !li->isVolatile() && !li->isAtomic() && li->getType()->isIntegerTy() &&
            li->getPointerAddressSpace() == kTargetAS && (v_bw == 8 || v_bw == 16 || v_bw == 32 || v_bw == 64)) {
          const llvm::Value* p_op = li->getPointerOperand();
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p_op)) {
            p_op = itp->getOperand(0);
          } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(p_op)) {
            if (ce->getOpcode() == llvm::Instruction::IntToPtr) p_op = ce->getOperand(0);
          }
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(p_op)) {
            if (ci->getBitWidth() <= 64) {
              const VA load_va = static_cast<VA>(ci->getZExtValue());
              const uint64_t load_bytes = v_bw / 8;
              if (!target_writes.may_alias_any(load_va, load_bytes)) {
                if (auto cval = overlay->read_const_uint(load_va, load_bytes)) {
                  z3::expr ce_val = ctx.bv_val(*cval, v_bw);
                  return finish(ce_val, /*cache=*/true);
                }
              }
            }
          }
        }
        return finish(get_leaf_bv(v, v_bw), /*cache=*/true);
      }

      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        int prev_depth = cur_depth;
        cur_depth = depth;
        Z3EvalResult pure_res = z3_eval_pure_instruction(inst, cone_eval_ctx);
        cur_depth = prev_depth;
        if (pure_res.ok()) {
          if (llvm::isa<llvm::FreezeInst>(inst)) {
            // `freeze` anchors any incoming `undef` to one consistent symbolic value.
            cone_sub_undef = false;
          }
          return finish(*pure_res.expr, /*cache=*/true);
        }
      }

      return finish(get_leaf_bv(v, v_bw), /*cache=*/true);
    };

    struct FoldAction {
      llvm::BranchInst* br;
      bool always_true;
    };
    std::vector<FoldAction> actions;

    for (auto& BB : *F) {
      if (!DT.isReachableFromEntry(&BB)) continue;
      auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
      if (!br || !br->isConditional()) continue;
      if (llvm::isa<llvm::ConstantInt>(br->getCondition())) continue;

      phi_invariants.clear();
      constrained_phis.clear();
      cone_memo.clear();
      saw_poison = false;
      cone_ub = ctx.bool_val(false);
      track_ub = true;

      z3::expr cond_bv = eval_cone(br->getCondition(), 0);
      track_ub = false;
      if (saw_poison) continue;
      z3::expr cond = (cond_bv == ctx.bv_val(1, 1)).simplify();

      // Collect sound dominating edge conditions up the immediate-dominator tree
      z3::expr reach = ctx.bool_val(true);
      llvm::DomTreeNode* node = DT.getNode(&BB);
      for (int hop = 0; hop < 16 && node && node->getIDom(); ++hop) {
        llvm::BasicBlock* dom_bb = node->getIDom()->getBlock();
        if (auto* dbr = llvm::dyn_cast<llvm::BranchInst>(dom_bb->getTerminator())) {
          if (dbr->isConditional() && dbr->getSuccessor(0) != dbr->getSuccessor(1)) {
            if (DT.dominates(llvm::BasicBlockEdge(dom_bb, dbr->getSuccessor(0)), &BB)) {
              saw_poison = false;
              z3::expr dcond = eval_cone(dbr->getCondition(), 0);
              if (!saw_poison) {
                reach = reach && (dcond == ctx.bv_val(1, 1));
              } else {
                cone_memo.clear();
              }
            } else if (DT.dominates(llvm::BasicBlockEdge(dom_bb, dbr->getSuccessor(1)), &BB)) {
              saw_poison = false;
              z3::expr dcond = eval_cone(dbr->getCondition(), 0);
              if (!saw_poison) {
                reach = reach && (dcond == ctx.bv_val(0, 1));
              } else {
                cone_memo.clear();
              }
            }
          }
        }
        node = node->getIDom();
      }
      for (const auto& inv : phi_invariants) {
        reach = reach && inv;
      }
      reach = reach.simplify();

      // Verify dominating guards themselves are satisfiable (skip dead blocks)
      if (!reach.is_true()) {
        z3::solver s_reach(ctx);
        s_reach.set(p);
        s_reach.add(reach);
        if (s_reach.check() != z3::sat) continue;
      }

      // Refuse to fold if UB (div/rem/shift) is reachable in the condition cone under `reach`
      if (!cone_ub.is_false()) {
        z3::solver s_ub(ctx);
        s_ub.set(p);
        s_ub.add(reach && cone_ub);
        if (s_ub.check() != z3::unsat) continue;
      }

      // Check if `cond == false` is UNSAT under `reach` -> AlwaysTrue!
      {
        z3::solver s_false(ctx);
        s_false.set(p);
        s_false.add(reach && !cond);
        if (s_false.check() == z3::unsat) {
          actions.push_back({br, /*always_true=*/true});
          continue;
        }
      }

      // Check if `cond == true` is UNSAT under `reach` -> AlwaysFalse!
      {
        z3::solver s_true(ctx);
        s_true.set(p);
        s_true.add(reach && cond);
        if (s_true.check() == z3::unsat) {
          actions.push_back({br, /*always_true=*/false});
          continue;
        }
      }
    }

    uint32_t folded = 0;
    for (const auto& act : actions) {
      llvm::BasicBlock* parent_bb = act.br->getParent();
      llvm::BasicBlock* live_succ = act.always_true ? act.br->getSuccessor(0) : act.br->getSuccessor(1);
      llvm::BasicBlock* dead_succ = act.always_true ? act.br->getSuccessor(1) : act.br->getSuccessor(0);

      if (live_succ != dead_succ) {
        dead_succ->removePredecessor(parent_bb);
      }
      llvm::IRBuilder<> B(act.br);
      B.CreateBr(live_succ);
      act.br->eraseFromParent();
      ++folded;
    }

    return folded;
  } catch (const z3::exception&) {
    return 0;
  }
}

}  // namespace karyo
