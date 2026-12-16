#include "eval_lift.hpp"
#include "eval_walk.hpp"
#include "post_opt.hpp"
#include "state.hpp"

#include <karyo/concolic_explorer.hpp>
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
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <algorithm>
#include <atomic>
#include <deque>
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
      "function(simplifycfg,sroa,early-cse,instcombine<max-iterations=4>,adce,sroa,sccp,gvn,"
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
    constexpr const char* kPostFoldPasses = "function(sccp,instcombine<max-iterations=4>,simplifycfg)";
    run_llvm_pipeline(m, kPostFoldPasses);
  }
}

bool anchor_dynamic_store_arenas_in_clone(llvm::Module& cloned, llvm::Function& cfn,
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
  if (!has_dyn_store) return false;

  bool anchored_any = false;
  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned.getContext()),
                                          {llvm::PointerType::get(cloned.getContext(), 0)}, false);
  auto keep_fn = cloned.getOrInsertFunction(intrinsics::kSymKeepCloneArena, keep_ty);
  for (llvm::Instruction& inst : cfn.getEntryBlock()) {
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (!ai) continue;
    for (size_t i = 0; i < arenas.size(); ++i) {
      if (static_cast<int>(i) == stack_alloca_idx || arenas[i].size == 0) continue;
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

constexpr size_t kMaxDecompArms = 16;
constexpr int kMaxSelectDecompDepth = 4;
constexpr int kMaxTotalDecompDepth = 10;

struct TargetArm {
  llvm::APInt val;
  std::vector<std::pair<const llvm::Value*, bool>> conds;
  std::vector<std::pair<const llvm::BasicBlock*, const llvm::BasicBlock*>> phi_edges;
};

const llvm::Value* strip_not_i1(const llvm::Value* v, bool& out_inv) {
  out_inv = false;
  while (v) {
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getOpcode() == llvm::Instruction::Xor) {
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->isOne()) {
        out_inv = !out_inv;
        v = op0;
        continue;
      }
      if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->isOne()) {
        out_inv = !out_inv;
        v = op1;
        continue;
      }
    }
    break;
  }
  return v;
}

std::optional<bool> match_cond_polarity(const llvm::Value* query, const llvm::Value* assumed, bool assumed_taken) {
  bool q_inv = false;
  bool a_inv = false;
  const llvm::Value* q_base = strip_not_i1(query, q_inv);
  const llvm::Value* a_base = strip_not_i1(assumed, a_inv);
  if (!q_base || !a_base || llvm::isa<llvm::UndefValue>(q_base) || llvm::isa<llvm::UndefValue>(a_base)) {
    return std::nullopt;
  }
  if (q_base == a_base) {
    return (q_inv == a_inv) ? assumed_taken : !assumed_taken;
  }
  if (const auto* qi = llvm::dyn_cast<llvm::ICmpInst>(q_base)) {
    if (const auto* ai = llvm::dyn_cast<llvm::ICmpInst>(a_base)) {
      if (llvm::isa<llvm::UndefValue>(qi->getOperand(0)) || llvm::isa<llvm::UndefValue>(qi->getOperand(1))) {
        return std::nullopt;
      }
      const auto qp = qi->getPredicate();
      const auto ap = ai->getPredicate();
      if (qi->getOperand(0) == ai->getOperand(0) && qi->getOperand(1) == ai->getOperand(1)) {
        if (qp == ap) return (q_inv == a_inv) ? assumed_taken : !assumed_taken;
        if (qp == llvm::CmpInst::getInversePredicate(ap)) return (q_inv != a_inv) ? assumed_taken : !assumed_taken;
      } else if (qi->getOperand(0) == ai->getOperand(1) && qi->getOperand(1) == ai->getOperand(0)) {
        const auto sap = llvm::CmpInst::getSwappedPredicate(ap);
        if (qp == sap) return (q_inv == a_inv) ? assumed_taken : !assumed_taken;
        if (qp == llvm::CmpInst::getInversePredicate(sap)) return (q_inv != a_inv) ? assumed_taken : !assumed_taken;
      }
    }
  }
  return std::nullopt;
}

std::optional<bool> eval_cond_under_arm(const llvm::Value* cond, const TargetArm& arm) {
  std::optional<bool> res;
  for (const auto& [acond, ataken] : arm.conds) {
    if (auto m = match_cond_polarity(cond, acond, ataken)) {
      if (res.has_value() && *res != *m) return std::nullopt;
      res = *m;
    }
  }
  return res;
}

bool add_cond_assumption(TargetArm& arm, const llvm::Value* cond, bool taken) {
  for (const auto& [acond, ataken] : arm.conds) {
    if (auto m = match_cond_polarity(cond, acond, ataken)) {
      return *m == taken;
    }
  }
  arm.conds.emplace_back(cond, taken);
  return true;
}

bool decompose_target_expr(const llvm::Value* v, int select_depth, int total_depth, std::vector<TargetArm>& out_arms) {
  if (!v || total_depth > kMaxTotalDecompDepth || llvm::isa<llvm::UndefValue>(v)) return false;

  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    if (ci->getBitWidth() > 64) return false;
    out_arms.push_back(TargetArm{ci->getValue(), {}, {}});
    return true;
  }

  if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    if (select_depth >= kMaxSelectDecompDepth) return false;
    const llvm::Value* cond = sel->getCondition();
    if (!cond || !cond->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(cond)) return false;
    if (const auto* cci = llvm::dyn_cast<llvm::ConstantInt>(cond)) {
      return decompose_target_expr(cci->isOne() ? sel->getTrueValue() : sel->getFalseValue(), select_depth,
                                   total_depth + 1, out_arms);
    }
    std::vector<TargetArm> t_arms;
    std::vector<TargetArm> f_arms;
    if (!decompose_target_expr(sel->getTrueValue(), select_depth + 1, total_depth + 1, t_arms)) return false;
    if (!decompose_target_expr(sel->getFalseValue(), select_depth + 1, total_depth + 1, f_arms)) return false;
    auto append_arms = [&](std::vector<TargetArm>& arms, bool taken) -> bool {
      for (auto& arm : arms) {
        if (!add_cond_assumption(arm, cond, taken)) continue;
        if (out_arms.size() >= kMaxDecompArms) return false;
        out_arms.push_back(std::move(arm));
      }
      return true;
    };
    return append_arms(t_arms, true) && append_arms(f_arms, false) && !out_arms.empty();
  }

  if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
    if (!phi->getType()->isIntegerTy() || phi->getType()->getIntegerBitWidth() > 64) return false;
    const unsigned n_inc = phi->getNumIncomingValues();
    if (n_inc == 0 || n_inc > kMaxDecompArms) return false;
    const llvm::BasicBlock* bb_phi = phi->getParent();
    std::vector<const llvm::BasicBlock*> pred_order;
    std::unordered_map<const llvm::BasicBlock*, llvm::APInt> pred_vals;
    for (unsigned i = 0; i < n_inc; ++i) {
      const llvm::BasicBlock* pred = phi->getIncomingBlock(i);
      const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(phi->getIncomingValue(i));
      if (!pred || !ci || ci->getBitWidth() > 64) return false;
      auto [it, ins] = pred_vals.emplace(pred, ci->getValue());
      if (ins) {
        pred_order.push_back(pred);
      } else if (it->second != ci->getValue()) {
        return false;
      }
    }
    if (pred_order.size() > kMaxDecompArms) return false;
    for (const llvm::BasicBlock* pred : pred_order) {
      TargetArm arm;
      arm.val = pred_vals.at(pred);
      arm.phi_edges.emplace_back(bb_phi, pred);
      out_arms.push_back(std::move(arm));
    }
    return !out_arms.empty();
  }

  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    const auto opc = bo->getOpcode();
    if (opc != llvm::Instruction::Add && opc != llvm::Instruction::Sub && opc != llvm::Instruction::Or &&
        opc != llvm::Instruction::Xor) {
      return false;
    }
    if (!bo->getType()->isIntegerTy() || bo->getType()->getIntegerBitWidth() > 64) return false;
    const llvm::Value* op0 = bo->getOperand(0);
    const llvm::Value* op1 = bo->getOperand(1);
    const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0);
    const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1);
    std::vector<TargetArm> sub_arms;
    bool const_on_lhs = false;
    llvm::APInt cval;
    if (c1 && c1->getBitWidth() <= 64) {
      cval = c1->getValue();
      if (!decompose_target_expr(op0, select_depth, total_depth + 1, sub_arms)) return false;
    } else if (c0 && c0->getBitWidth() <= 64) {
      const_on_lhs = true;
      cval = c0->getValue();
      if (!decompose_target_expr(op1, select_depth, total_depth + 1, sub_arms)) return false;
    } else {
      return false;
    }
    for (auto& arm : sub_arms) {
      auto res = const_on_lhs ? ir::eval_binary_inst(*bo, cval, arm.val) : ir::eval_binary_inst(*bo, arm.val, cval);
      if (!res) return false;
      arm.val = *res;
      out_arms.push_back(std::move(arm));
    }
    return !out_arms.empty();
  }

  if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
    const auto opc = ci->getOpcode();
    if (opc != llvm::Instruction::ZExt && opc != llvm::Instruction::SExt && opc != llvm::Instruction::Trunc) {
      return false;
    }
    if (!ci->getSrcTy()->isIntegerTy() || !ci->getDestTy()->isIntegerTy()) return false;
    const unsigned dst_bits = ci->getDestTy()->getIntegerBitWidth();
    if (dst_bits == 0 || dst_bits > 64) return false;
    std::vector<TargetArm> sub_arms;
    if (!decompose_target_expr(ci->getOperand(0), select_depth, total_depth + 1, sub_arms)) return false;
    for (auto& arm : sub_arms) {
      auto res = ir::eval_cast_inst(*ci, arm.val, dst_bits);
      if (!res) return false;
      arm.val = *res;
      out_arms.push_back(std::move(arm));
    }
    return !out_arms.empty();
  }

  return false;
}

const llvm::Value* lookup_phi_incoming_for_arm(const llvm::PHINode* phi, const TargetArm& arm) {
  if (!phi) return nullptr;
  const llvm::BasicBlock* bb_phi = phi->getParent();
  const llvm::BasicBlock* pred_bb = nullptr;
  for (const auto& [b, p] : arm.phi_edges) {
    if (b == bb_phi) {
      pred_bb = p;
      break;
    }
  }
  if (!pred_bb) return nullptr;
  const llvm::Value* chosen = nullptr;
  for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
    if (phi->getIncomingBlock(i) == pred_bb) {
      const llvm::Value* iv = phi->getIncomingValue(i);
      if (chosen && chosen != iv) return nullptr;
      chosen = iv;
    }
  }
  return chosen;
}

std::optional<std::pair<VA, bool>> resolve_probed_ptr_val(const llvm::Value* ptr, const llvm::AllocaInst* cstack,
                                                          VA stack_base, unsigned ptr_bits, const llvm::DataLayout& dl,
                                                          const TargetArm* arm, int depth) {
  if (!ptr || !cstack || depth > 8) return std::nullopt;
  const uint64_t ptr_mask = (ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ptr_bits) - 1u);
  llvm::APInt ap_off = ir::gep_offset_apint(dl, ptr);
  const llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, ap_off, true);
  if (base == cstack) {
    return std::make_pair((stack_base + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask, true);
  }
  if (!arm) return std::nullopt;
  if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(base)) {
    const llvm::Value* cond = sel->getCondition();
    if (!cond || !cond->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(cond)) return std::nullopt;
    std::optional<bool> taken;
    if (const auto* cci = llvm::dyn_cast<llvm::ConstantInt>(cond)) taken = cci->isOne();
    else taken = eval_cond_under_arm(cond, *arm);
    if (!taken) return std::nullopt;
    if (auto br = resolve_probed_ptr_val(*taken ? sel->getTrueValue() : sel->getFalseValue(), cstack, stack_base,
                                         ptr_bits, dl, arm, depth + 1)) {
      return std::make_pair((br->first + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask, br->second);
    }
    return std::nullopt;
  }
  if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(base)) {
    if (const llvm::Value* iv = lookup_phi_incoming_for_arm(phi, *arm)) {
      if (auto br = resolve_probed_ptr_val(iv, cstack, stack_base, ptr_bits, dl, arm, depth + 1)) {
        return std::make_pair((br->first + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask, br->second);
      }
    }
  }
  return std::nullopt;
}

std::optional<std::pair<VA, bool>> resolve_probed_reg_val(const llvm::Value* v, const llvm::AllocaInst* cstack,
                                                          VA stack_base, unsigned ptr_bits, const llvm::DataLayout& dl,
                                                          int depth = 0, const TargetArm* arm = nullptr) {
  if (!v || depth > 8) return std::nullopt;
  const uint64_t ptr_mask = (ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ptr_bits) - 1u);
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v); ci && ci->getBitWidth() <= 64) {
    return std::make_pair(ci->getZExtValue() & ptr_mask, false);
  }
  if (arm) {
    if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      const llvm::Value* cond = sel->getCondition();
      if (!cond || !cond->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(cond)) return std::nullopt;
      std::optional<bool> taken;
      if (const auto* cci = llvm::dyn_cast<llvm::ConstantInt>(cond)) taken = cci->isOne();
      else taken = eval_cond_under_arm(cond, *arm);
      if (!taken) return std::nullopt;
      return resolve_probed_reg_val(*taken ? sel->getTrueValue() : sel->getFalseValue(), cstack, stack_base, ptr_bits,
                                    dl, depth + 1, arm);
    }
    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      if (const llvm::Value* iv = lookup_phi_incoming_for_arm(phi, *arm)) {
        return resolve_probed_reg_val(iv, cstack, stack_base, ptr_bits, dl, depth + 1, arm);
      }
      return std::nullopt;
    }
  }
  if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v)) {
    if (!cstack || !ir::is_full_width_ptrtoint(pti, dl)) return std::nullopt;
    return resolve_probed_ptr_val(pti->getPointerOperand(), cstack, stack_base, ptr_bits, dl, arm, depth + 1);
  }
  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    const bool is_add_or_disjoint =
        bo->getOpcode() == llvm::Instruction::Add ||
        (bo->getOpcode() == llvm::Instruction::Or && llvm::isa<llvm::PossiblyDisjointInst>(bo) &&
         llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
    if (is_add_or_disjoint) {
      for (unsigned side = 0; side < 2; ++side) {
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(side)); ci && ci->getBitWidth() <= 64) {
          if (auto base_r =
                  resolve_probed_reg_val(bo->getOperand(1 - side), cstack, stack_base, ptr_bits, dl, depth + 1, arm);
              base_r && (base_r->second || arm != nullptr)) {
            return std::make_pair((base_r->first + static_cast<uint64_t>(ci->getSExtValue())) & ptr_mask,
                                  base_r->second);
          }
          return std::nullopt;
        }
      }
      if (arm) {
        auto lhs = resolve_probed_reg_val(bo->getOperand(0), cstack, stack_base, ptr_bits, dl, depth + 1, arm);
        auto rhs = resolve_probed_reg_val(bo->getOperand(1), cstack, stack_base, ptr_bits, dl, depth + 1, arm);
        if (lhs && rhs && !(lhs->second && rhs->second)) {
          return std::make_pair((lhs->first + rhs->first) & ptr_mask, lhs->second || rhs->second);
        }
      }
    } else if (bo->getOpcode() == llvm::Instruction::Sub) {
      if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); ci && ci->getBitWidth() <= 64) {
        if (auto base_r = resolve_probed_reg_val(bo->getOperand(0), cstack, stack_base, ptr_bits, dl, depth + 1, arm);
            base_r && (base_r->second || arm != nullptr)) {
          return std::make_pair((base_r->first - static_cast<uint64_t>(ci->getSExtValue())) & ptr_mask, base_r->second);
        }
      } else if (arm) {
        auto lhs = resolve_probed_reg_val(bo->getOperand(0), cstack, stack_base, ptr_bits, dl, depth + 1, arm);
        auto rhs = resolve_probed_reg_val(bo->getOperand(1), cstack, stack_base, ptr_bits, dl, depth + 1, arm);
        if (lhs && rhs && !rhs->second) {
          return std::make_pair((lhs->first - rhs->first) & ptr_mask, lhs->second);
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
    const bool valid = (va == sentinel_va) || synth_imports.contains(va) ||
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

std::string get_site_md_bname(const llvm::CallInst* call) {
  if (!call) return {};
  if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
    if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
      return mds->getString().str();
    }
  }
  return {};
}

uint64_t get_jump_indirect_site_id(const llvm::CallInst* call) {
  if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != intrinsics::kJumpIndirect ||
      call->arg_size() < 3) {
    return 0;
  }
  if (auto* csid = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2)); csid && csid->getBitWidth() <= 64) {
    return csid->getZExtValue();
  }
  return 0;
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

  void rebind_host(SleighEngine& sleigh, BlockCacheMap& shared_block_cache) {
    env_->rebind_host(sleigh, shared_block_cache);
  }

  ConcolicReport run(std::shared_ptr<ConcolicSession> self_sess) {
    walk_->run();
    run_indirect_refinement_rounds();
    return build_report(std::move(self_sess));
  }

  ConcolicReport resume(const OverlayMap& overlay, const ConcolicResumeOptions& resume_opts,
                        std::shared_ptr<ConcolicSession> self_sess) {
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
            if (ji_site_id != 0 && is_eligible(ji_site_id)) {
              matched_sids.push_back(ji_site_id);
            }
            if (matched_sids.empty()) {
              const std::string md_bn = get_site_md_bname(call);
              if (!md_bn.empty()) {
                if (auto it = last_bname_to_site_id_.find(md_bn);
                    it != last_bname_to_site_id_.end() && is_eligible(it->second)) {
                  matched_sids.push_back(it->second);
                }
              }
            }
            if (matched_sids.empty()) {
              size_t tail_count = 0;
              for (const WalkNode& n : walk_->nodes()) {
                if (!n.dead && n.term.open_site && n.term.open_site->xfer_kind == WalkIndirectXferKind::TailCall &&
                    is_eligible(n.term.open_site->site_id)) {
                  ++tail_count;
                }
              }
              for (const WalkNode& n : walk_->nodes()) {
                if (n.dead || walk_->is_pending(n.id) || !n.term.open_site || !is_eligible(n.term.open_site->site_id)) {
                  continue;
                }
                const WalkOpenIndirect& s = *n.term.open_site;
                if (is_ji && s.xfer_kind != WalkIndirectXferKind::TailCall &&
                    n.term.kind != WalkTerminator::Kind::Switch && ji_insn_va != 0 && s.insn_va == ji_insn_va) {
                  matched_sids.push_back(s.site_id);
                } else if (is_ind_tail && s.xfer_kind == WalkIndirectXferKind::TailCall && tail_count == 1) {
                  matched_sids.push_back(s.site_id);
                }
              }
            }
            if (matched_sids.empty()) continue;

            std::vector<VA> exec_tgts;
            const bool finite_ok =
                collect_exec_finite_targets(target_expr, env_->overlay(), env_->exec_ranges(), env_->opts().sentinel_va,
                                            env_->synth_imports(), exec_tgts);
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

    // Recover constant RSP (and opt-in constant GPRs via `recover_regs`) from `"karyo.rsp"` /
    // `"karyo.regs"` operand bundles: first from caller-supplied `resume_module` (if it retains
    // internal site bundles), then via a fast coalesced clone pass on `last_raw_lift_`.
    std::unordered_set<uint64_t> gpr_probe_sids;
    if (env_->opts().indirect.recover_regs) {
      for (uint64_t sid : pending_rsp_sids) {
        auto pit = planned.find(sid);
        if (pit != planned.end() && !is_direct_cycle_closing(sid, pit->second.targets)) {
          gpr_probe_sids.insert(sid);
        }
      }
    }
    if ((env_->opts().indirect.recover_rsp_on_resume || !gpr_probe_sids.empty()) && resume_opts.resume_module &&
        !pending_rsp_sids.empty()) {
      for (const llvm::Function& cfn : resume_opts.resume_module->module()) {
        if (!cfn.isDeclaration()) {
          probe_site_state_from_func(cfn, pending_rsp_sids, last_bname_to_site_id_,
                                     gpr_probe_sids.empty() ? nullptr : &gpr_probe_sids);
        }
      }
    }
    recover_constant_state_for_sites(pending_rsp_sids, gpr_probe_sids, pruned_any);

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
      run_indirect_refinement_rounds();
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

  bool is_direct_cycle_closing(uint64_t sid, const std::vector<VA>& targets) const {
    const WalkNode* sn = walk_->find_site_node(sid);
    if (!sn) return false;
    const std::unordered_set<uint32_t> ancestors = walk_->collect_ancestors(sn->id);
    const auto& nodes = walk_->nodes();
    for (uint32_t anc : ancestors) {
      if (anc >= nodes.size() || nodes[anc].dead) continue;
      for (VA t : targets) {
        if (nodes[anc].addr == t) return true;
      }
    }
    return false;
  }

  void probe_site_state_from_func(const llvm::Function& cfn, const std::unordered_set<uint64_t>& probe_sids,
                                  const std::unordered_map<std::string, uint64_t>& bname_to_sid,
                                  const std::unordered_set<uint64_t>* gpr_probe_sids = nullptr) {
    if (probe_sids.empty() || cfn.empty()) return;

    const llvm::AllocaInst* cstack = nullptr;
    const int sidx = env_->stack_alloca_idx();
    if (sidx >= 0 && static_cast<size_t>(sidx) < env_->arenas().size()) {
      const auto& sar = env_->arenas()[static_cast<size_t>(sidx)];
      const std::string stk_name =
          sar.name.empty() ? ("karyo_arena_" + std::to_string(sidx)) : sanitize_ident(sar.name);
      for (const llvm::Instruction& I : cfn.getEntryBlock()) {
        if (const auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == stk_name) {
          cstack = ai;
          break;
        }
      }
    }
    const VA cstack_base = (sidx >= 0 && static_cast<size_t>(sidx) < env_->arenas().size())
                               ? env_->arenas()[static_cast<size_t>(sidx)].base_va
                               : env_->opts().stack_base;
    const llvm::DataLayout& cdl = cfn.getParent()->getDataLayout();
    const uint32_t sp_off = env_->layout().sp_off();
    const uint32_t pb = env_->ptr_bytes();

    struct ProbedVal {
      bool valid = true;
      std::optional<std::pair<VA, bool>> val;
      uint32_t seen_count = 0;
    };
    std::unordered_map<uint64_t, uint32_t> site_instance_count;
    std::unordered_map<uint64_t, ProbedVal> probed_rsp;
    std::map<std::pair<uint64_t, uint32_t>, ProbedVal> probed_regs;
    std::unordered_map<uint64_t, bool> site_decomp_ok;
    std::map<std::pair<uint64_t, VA>, uint32_t> target_arm_count;
    std::map<std::tuple<uint64_t, VA, uint32_t>, ProbedVal> probed_case_regs;
    const uint64_t ptr_mask = (env_->ptr_bits() >= 64) ? ~uint64_t{0} : ((uint64_t{1} << env_->ptr_bits()) - 1u);

    auto record_probed = [](ProbedVal& entry, const std::optional<std::pair<VA, bool>>& res) {
      if (!entry.valid) return;
      if (!res) {
        entry.valid = false;
        entry.val.reset();
      } else if (!entry.val.has_value()) {
        entry.val = *res;
        ++entry.seen_count;
      } else if (*entry.val != *res) {
        entry.valid = false;
        entry.val.reset();
      } else {
        ++entry.seen_count;
      }
    };

    for (const llvm::BasicBlock& cbb : cfn) {
      for (const llvm::Instruction& I : cbb) {
        const auto* call = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!call) continue;

        uint64_t sid = get_jump_indirect_site_id(call);
        if (sid == 0) {
          const std::string bn = get_site_md_bname(call);
          if (auto it = bname_to_sid.find(bn); it != bname_to_sid.end()) {
            sid = it->second;
          }
        }
        if (sid == 0 || !probe_sids.contains(sid)) continue;
        ++site_instance_count[sid];

        const auto rsp_bundle = call->getOperandBundle(intrinsics::kBundleSiteRsp);
        if (rsp_bundle) {
          ProbedVal& entry = probed_rsp[sid];
          if (entry.valid) {
            if (rsp_bundle->Inputs.size() != 1) {
              entry.valid = false;
              entry.val.reset();
            } else {
              record_probed(entry, resolve_probed_reg_val(rsp_bundle->Inputs[0].get(), cstack, cstack_base,
                                                          env_->ptr_bits(), cdl));
            }
          }
        }

        const auto regs_bundle = call->getOperandBundle(intrinsics::kBundleSiteRegs);
        if (gpr_probe_sids && gpr_probe_sids->contains(sid)) {
          if (regs_bundle && (regs_bundle->Inputs.size() % 2) == 0) {
            std::unordered_set<uint32_t> seen_coffs_in_call;
            for (size_t idx = 0; idx + 1 < regs_bundle->Inputs.size(); idx += 2) {
              const auto* off_ci = llvm::dyn_cast<llvm::ConstantInt>(regs_bundle->Inputs[idx].get());
              if (!off_ci || off_ci->getBitWidth() > 32) continue;
              const uint32_t coff = static_cast<uint32_t>(off_ci->getZExtValue());
              ProbedVal& entry = probed_regs[{sid, coff}];
              if (!seen_coffs_in_call.insert(coff).second) {
                entry.valid = false;
                entry.val.reset();
                continue;
              }
              record_probed(entry, resolve_probed_reg_val(regs_bundle->Inputs[idx + 1].get(), cstack, cstack_base,
                                                          env_->ptr_bits(), cdl));
            }
          }

          auto [dit, _] = site_decomp_ok.try_emplace(sid, true);
          if (dit->second) {
            const llvm::Value* target_expr = nullptr;
            if (call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect &&
                call->arg_size() >= 1) {
              target_expr = call->getArgOperand(0);
            } else if (!call->getCalledFunction()) {
              const WalkNode* sn = walk_->find_site_node(sid);
              if (sn && sn->term.open_site && sn->term.open_site->xfer_kind == WalkIndirectXferKind::TailCall) {
                target_expr = ir::unwrap_inttoptr_operand(call->getCalledOperand());
              }
            }
            std::vector<TargetArm> arms;
            if (!target_expr || !decompose_target_expr(target_expr, 0, 0, arms) || arms.empty()) {
              dit->second = false;
            } else {
              for (const TargetArm& arm : arms) {
                const VA target_va = arm.val.getZExtValue() & ptr_mask;
                ++target_arm_count[{sid, target_va}];
                if (rsp_bundle) {
                  ProbedVal& r_entry = probed_case_regs[{sid, target_va, sp_off}];
                  if (rsp_bundle->Inputs.size() != 1) {
                    r_entry.valid = false;
                    r_entry.val.reset();
                  } else {
                    record_probed(r_entry, resolve_probed_reg_val(rsp_bundle->Inputs[0].get(), cstack, cstack_base,
                                                                  env_->ptr_bits(), cdl, 0, &arm));
                  }
                }
                if (regs_bundle && (regs_bundle->Inputs.size() % 2) == 0) {
                  std::unordered_set<uint32_t> seen_coffs_in_arm;
                  for (size_t idx = 0; idx + 1 < regs_bundle->Inputs.size(); idx += 2) {
                    const auto* off_ci = llvm::dyn_cast<llvm::ConstantInt>(regs_bundle->Inputs[idx].get());
                    if (!off_ci || off_ci->getBitWidth() > 32) continue;
                    const uint32_t coff = static_cast<uint32_t>(off_ci->getZExtValue());
                    ProbedVal& c_entry = probed_case_regs[{sid, target_va, coff}];
                    if (!seen_coffs_in_arm.insert(coff).second) {
                      c_entry.valid = false;
                      c_entry.val.reset();
                      continue;
                    }
                    record_probed(c_entry, resolve_probed_reg_val(regs_bundle->Inputs[idx + 1].get(), cstack,
                                                                  cstack_base, env_->ptr_bits(), cdl, 0, &arm));
                  }
                }
              }
            }
          }
        }
      }
    }

    for (const auto& [sid, entry] : probed_rsp) {
      if (!entry.valid || !entry.val.has_value() || entry.seen_count != site_instance_count[sid]) continue;
      const WalkNode* sn = walk_->find_site_node(sid);
      if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(sp_off, pb).has_value()) {
        walk_->recover_site_rsp(sid, entry.val->first, entry.val->second);
      }
    }

    for (const auto& [key, entry] : probed_regs) {
      const auto [sid, coff] = key;
      if (!entry.valid || !entry.val.has_value() || entry.seen_count != site_instance_count[sid]) continue;
      const WalkNode* sn = walk_->find_site_node(sid);
      if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
        walk_->recover_site_reg(sid, coff, entry.val->first, entry.val->second);
      }
    }

    for (const auto& [key, entry] : probed_case_regs) {
      const auto [sid, target_va, coff] = key;
      auto dit = site_decomp_ok.find(sid);
      if (dit == site_decomp_ok.end() || !dit->second) continue;
      auto tit = target_arm_count.find({sid, target_va});
      if (tit == target_arm_count.end() || tit->second == 0) continue;
      if (!entry.valid || !entry.val.has_value() || entry.seen_count != tit->second) continue;
      const WalkNode* sn = walk_->find_site_node(sid);
      if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
        walk_->recover_site_case_reg(sid, target_va, coff, entry.val->first, entry.val->second);
      }
    }
  }

  void recover_constant_state_for_sites(const std::unordered_set<uint64_t>& candidate_sids,
                                        const std::unordered_set<uint64_t>& gpr_candidate_sids, bool force_relift) {
    const bool want_rsp = env_->opts().indirect.recover_rsp_on_resume;
    const bool want_gprs = env_->opts().indirect.recover_regs && !gpr_candidate_sids.empty();
    if ((!want_rsp && !want_gprs) || candidate_sids.empty()) return;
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
      if (needs_rsp || needs_gpr) probe_sids.insert(sid);
      if (needs_gpr) active_gpr_sids.insert(sid);
    }
    if (probe_sids.empty()) return;

    if (!last_raw_lift_ || force_relift) {
      last_raw_lift_ = lift_eval_walk(*walk_, fname_, /*attach_site_bundles=*/true);
      rebuild_bname_map();
    }
    llvm::Module& raw_mod = last_raw_lift_->module->module();
    llvm::Function* raw_fn = raw_mod.getFunction(fname_);
    if (!raw_fn) return;

    auto cloned = llvm::CloneModule(raw_mod);
    auto* cfn = cloned->getFunction(fname_);
    if (!cfn) return;

    run_llvm_pipeline(*cloned, "function(simplifycfg)");
    const uint32_t max_refine = env_->opts().indirect.max_refine_blocks;
    if (max_refine > 0 && cfn->size() > max_refine) return;

    bool has_anchored_arenas = false;
    if (env_->opts().memory.symbolic_store_invalidates_stack) {
      has_anchored_arenas =
          anchor_dynamic_store_arenas_in_clone(*cloned, *cfn, env_->arenas(), env_->stack_alloca_idx());
    }
    run_fast_clone_opt(*cloned, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
    if (cfn->size() <= 512 && passes::scalarize_small_byte_allocas(*cloned) > 0) {
      run_fast_clone_opt(*cloned, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
    }

    probe_site_state_from_func(*cfn, probe_sids, last_bname_to_site_id_,
                               active_gpr_sids.empty() ? nullptr : &active_gpr_sids);
  }

  bool has_auto_resolvable_open_site() const {
    for (const WalkNode& n : walk_->nodes()) {
      if (!n.dead && !walk_->is_pending(n.id) && n.term.open_site && n.term.open_site->target_kind != "deferred") {
        return true;
      }
    }
    return false;
  }

  void run_indirect_refinement_rounds() {
    const auto& ind = env_->opts().indirect;
    if (ind.max_rounds == 0 || (!ind.finite_domain && !ind.use_smt)) return;

    for (uint32_t round = 0; round < ind.max_rounds; ++round) {
      if (!has_auto_resolvable_open_site() || walk_->nodes_emitted() >= env_->opts().budgets.max_nodes) {
        break;
      }

      EvalLiftResult lifted = lift_eval_walk(*walk_, fname_, /*attach_site_bundles=*/true);
      llvm::Module& raw_mod = lifted.module->module();
      llvm::Function* raw_fn = raw_mod.getFunction(fname_);
      if (!raw_fn) break;

      std::unordered_map<std::string, uint64_t> bname_to_sid;
      for (const auto& [sid, bn] : lifted.site_id_to_bname) {
        bname_to_sid[bn] = sid;
      }

      std::map<uint64_t, std::vector<VA>> resolved_by_sid;
      std::unique_ptr<llvm::Module> opt_cloned;
      llvm::Function* opt_cfn = nullptr;

      // 1. LLVM-level finite-domain fallback (catches expressions simplified by LLVM SROA/GVN/SCCP).
      if (ind.finite_domain) {
        auto cloned = llvm::CloneModule(raw_mod);
        if (auto* cfn = cloned->getFunction(fname_)) {
          run_llvm_pipeline(*cloned, "function(simplifycfg)");
          if (ind.max_refine_blocks == 0 || cfn->size() <= ind.max_refine_blocks) {
            bool has_anchored_arenas = false;
            if (env_->opts().memory.symbolic_store_invalidates_stack) {
              has_anchored_arenas =
                  anchor_dynamic_store_arenas_in_clone(*cloned, *cfn, env_->arenas(), env_->stack_alloca_idx());
            }
            run_fast_clone_opt(*cloned, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
            if (cfn->size() <= 512 && passes::scalarize_small_byte_allocas(*cloned) > 0) {
              run_fast_clone_opt(*cloned, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
            }

            std::unordered_map<uint64_t, std::pair<bool, std::vector<VA>>> per_site;
            for (llvm::BasicBlock& cbb : *cfn) {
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
                } else if (sn->term.open_site->xfer_kind == WalkIndirectXferKind::TailCall &&
                           !call->getCalledFunction()) {
                  target_expr = ir::unwrap_inttoptr_operand(call->getCalledOperand());
                }
                if (!target_expr) continue;

                auto [pit, _] = per_site.try_emplace(sid, true, std::vector<VA>{});
                auto& entry = pit->second;
                if (!entry.first) continue;
                std::vector<VA> exec_tgts;
                if (collect_exec_finite_targets(target_expr, env_->overlay(), env_->exec_ranges(),
                                                env_->opts().sentinel_va, env_->synth_imports(), exec_tgts)) {
                  entry.second.insert(entry.second.end(), exec_tgts.begin(), exec_tgts.end());
                } else {
                  entry.first = false;
                  entry.second.clear();
                }
              }
            }
            for (auto& [sid, pr] : per_site) {
              if (!pr.first || pr.second.empty()) continue;
              std::sort(pr.second.begin(), pr.second.end());
              pr.second.erase(std::unique(pr.second.begin(), pr.second.end()), pr.second.end());
              resolved_by_sid[sid] = std::move(pr.second);
            }
            opt_cloned = std::move(cloned);
            opt_cfn = cfn;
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

      if (!resolved_by_sid.empty() && opt_cfn) {
        std::unordered_set<uint64_t> resolved_sids;
        std::unordered_set<uint64_t> gpr_sids;
        resolved_sids.reserve(resolved_by_sid.size());
        for (const auto& [sid, vas] : resolved_by_sid) {
          resolved_sids.insert(sid);
          if (ind.recover_regs && !is_direct_cycle_closing(sid, vas)) {
            gpr_sids.insert(sid);
          }
        }
        probe_site_state_from_func(*opt_cfn, resolved_sids, bname_to_sid, gpr_sids.empty() ? nullptr : &gpr_sids);
      }

      std::vector<PendingCycleSwitch> round_cycles;
      bool expanded_any = false;
      for (const auto& [sid, vas] : resolved_by_sid) {
        if (inject_validated_targets(sid, vas, /*keep_open_for_force=*/false, /*allow_deferred=*/false,
                                     &round_cycles)) {
          expanded_any = true;
        }
      }
      if (!expanded_any) break;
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
    auto out_lm = LiftedModule::from_bitcode(last_raw_lift_->module->to_bitcode(), arch, opts.entry_va);

    std::unordered_set<std::string> opt_resolved_sentinel_sites;
    std::unordered_set<std::string> opt_partial_sentinel_sites;
    std::vector<ConcolicUnresolvedSite> opt_unresolved_sites;

    if (opts.post_opt.level == ConcolicOptLevel::None) {
      strip_internal_site_bundles(out_lm->module());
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
      };
      ConcolicPostOptimizer optimizer(std::move(pctx));
      PostOptResult opt_res;
      if (opts.post_opt.level == ConcolicOptLevel::RegsOnly) {
        opt_res = optimizer.run_regs_only();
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
    // agrees on a positive 4-byte-aligned `stack_top_delta`.
    if (arch == Arch::X86 && opts.fresh_stack && out.vm_exits > 0) {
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

    out.module = std::move(out_lm);
    out.session = std::move(self_sess);
    return out;
  }

  std::unique_ptr<EvalWalkEnv> env_;
  std::unique_ptr<EvalWalk> walk_;
  std::string fname_;
  std::optional<EvalLiftResult> last_raw_lift_;
  std::unordered_map<std::string, uint64_t> last_bname_to_site_id_;
};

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
    const uint64_t fp = compute_overlay_fingerprint(ov);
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
