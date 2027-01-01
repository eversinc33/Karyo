#include "overlay_fold_internal.hpp"
#include <karyo/alloca_analysis.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_compat.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/Analysis/AssumptionCache.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/LoopPeel.h>
#include <llvm/Transforms/Utils/LoopSimplify.h>
#include <llvm/Transforms/Utils/LoopUtils.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <queue>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo::passes {

std::vector<DispatcherInfo> find_dispatchers(const llvm::Module& mod) {
  std::vector<DispatcherInfo> results;
  for (const auto& F : mod) {
    if (F.isDeclaration()) continue;
    for (const auto& BB : F) {
      for (const auto& phi : BB.phis()) {
        if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
        DispatcherInfo info;
        info.block_name = BB.hasName() ? BB.getName().str() : "";
        info.pred_count = phi.getNumIncomingValues();
        info.succ_count = BB.getTerminator()->getNumSuccessors();
        info.has_switch = llvm::isa<llvm::SwitchInst>(BB.getTerminator());
        info.state_phis.push_back(phi.hasName() ? phi.getName().str() : "");
        results.push_back(info);
        break;
      }
    }
  }
  return results;
}

uint32_t specialize_paths(llvm::Module& mod, Arch arch, const PathSpecializeOptions& opts, const OverlayMap* overlay,
                          bool* cfg_mutated) {
  if (cfg_mutated) *cfg_mutated = false;
  uint32_t total_bypassed = 0;
  llvm::LLVMContext& ctx = mod.getContext();

  // Hoist PassBuilder + analysis managers once so repeated specialization iterations
  // reuse the parsed cleanup pipeline instead of rebuilding LLVM pass infrastructure.
  llvm::PassBuilder PB;
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  llvm::ModulePassManager cleanup_mpm;
  if (auto err = PB.parsePassPipeline(
          cleanup_mpm, "function(mem2reg,simplifycfg,instcombine<max-iterations=8;no-verify-fixpoint>,adce)")) {
    llvm::consumeError(std::move(err));
  }
  llvm::FunctionPassManager peel_cleanup_fpm;
  if (auto err = PB.parsePassPipeline(
          peel_cleanup_fpm, "mem2reg,simplifycfg,instcombine<max-iterations=8;no-verify-fixpoint>,simplifycfg,adce")) {
    llvm::consumeError(std::move(err));
  }

  // Cap recursively suffixed local SSA/alloca/BB names (e.g. `.reg2mem`, `.reload`, `.spec.merge`)
  // well below LLVM's 1024-byte ValueSymbolTable truncation limit so repeated specialization
  // iterations never collide on IR text round-trips.
  auto cap_local_names = [&](llvm::Function& F) {
    constexpr size_t kMaxLocalNameLen = 96;
    constexpr size_t kRootPrefixLen = 48;
    std::string protected_alloca;
    if (auto lfm = ir::get_local_frame_meta(F, &mod)) {
      protected_alloca = lfm->alloca_name;
    }
    auto is_protected_bb = [&](llvm::StringRef nm) {
      return std::any_of(opts.target_blocks.begin(), opts.target_blocks.end(),
                         [&](const std::string& tb) { return nm == tb; });
    };
    auto is_protected_phi = [&](llvm::StringRef nm) {
      return std::any_of(opts.state_phis.begin(), opts.state_phis.end(),
                         [&](const std::string& sp) { return nm == sp; });
    };
    for (auto& BB : F) {
      if (BB.getName().size() > kMaxLocalNameLen && !is_protected_bb(BB.getName())) {
        llvm::StringRef root = BB.getName().split('.').first.take_front(kRootPrefixLen);
        const std::string owned_root = root.empty() ? std::string("bb") : root.str();
        BB.setName(owned_root);
      }
      for (auto& I : BB) {
        if (I.getType()->isVoidTy() || I.getName().size() <= kMaxLocalNameLen) continue;
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I);
            ai && !protected_alloca.empty() && ai->getName() == protected_alloca) {
          continue;
        }
        if (llvm::isa<llvm::PHINode>(&I) && is_protected_phi(I.getName())) continue;
        llvm::StringRef root = I.getName().split('.').first.take_front(kRootPrefixLen);
        const std::string owned_root = root.empty() ? std::string("v") : root.str();
        I.setName(owned_root);
      }
    }
  };

  auto ensure_names = [](llvm::Function& F) {
    uint32_t bb_idx = 0;
    for (auto& BB : F) {
      if (!BB.hasName()) {
        BB.setName("bb_" + std::to_string(bb_idx++));
      } else {
        bb_idx++;
      }
      uint32_t phi_idx = 0;
      for (auto& phi : BB.phis()) {
        if (!phi.hasName()) {
          phi.setName("state_phi_" + std::to_string(phi_idx++));
        } else {
          phi_idx++;
        }
      }
    }
  };

  // Binary/cast/icmp/overflow evaluation delegates to karyo::ir::eval_*.

  auto eval_dispatch = [&](llvm::BasicBlock* disp_bb, llvm::PHINode* state_phi, const llvm::APInt& state_val,
                           const ir::TargetWriteSummary& target_writes,
                           llvm::BasicBlock* pred_bb = nullptr) -> llvm::BasicBlock* {
    std::unordered_map<llvm::Value*, llvm::APInt> env;
    std::unordered_map<llvm::AllocaInst*, llvm::APInt> alloca_env;
    env[state_phi] = state_val;

    if (pred_bb != nullptr) {
      llvm::BasicBlock* mid_bb = nullptr;
      if (auto* pbr = llvm::dyn_cast<llvm::BranchInst>(pred_bb->getTerminator())) {
        if (pbr->isUnconditional() && pbr->getSuccessor(0) != disp_bb) {
          mid_bb = pbr->getSuccessor(0);
        }
      }
      for (auto& other_phi : disp_bb->phis()) {
        if (&other_phi == state_phi) continue;
        int bidx = other_phi.getBasicBlockIndex(pred_bb);
        if (bidx >= 0) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(other_phi.getIncomingValue(bidx))) {
            env[&other_phi] = ci->getValue();
          }
        } else if (mid_bb != nullptr) {
          int midx = other_phi.getBasicBlockIndex(mid_bb);
          if (midx >= 0) {
            llvm::Value* mv = other_phi.getIncomingValue(midx);
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(mv)) {
              env[&other_phi] = ci->getValue();
            } else if (auto* mphi = llvm::dyn_cast<llvm::PHINode>(mv)) {
              if (mphi->getParent() == mid_bb) {
                int sidx = mphi->getBasicBlockIndex(pred_bb);
                if (sidx >= 0) {
                  if (auto* sci = llvm::dyn_cast<llvm::ConstantInt>(mphi->getIncomingValue(sidx))) {
                    env[&other_phi] = sci->getValue();
                  }
                }
              }
            }
          }
        }
      }

      auto scan_stores = [&](llvm::BasicBlock* b) {
        for (auto& pi : *b) {
          if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&pi)) {
            if (cb->mayWriteToMemory() || cb->mayHaveSideEffects()) {
              alloca_env.clear();
            }
          } else if (llvm::isa<llvm::AtomicRMWInst>(&pi) || llvm::isa<llvm::AtomicCmpXchgInst>(&pi)) {
            alloca_env.clear();
          } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&pi)) {
            if (si->getPointerAddressSpace() == kTargetAS) {
              alloca_env.clear();
            } else if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(si->getPointerOperand())) {
              if (!si->isVolatile() && !si->isAtomic()) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(si->getValueOperand())) {
                  alloca_env[ai] = ci->getValue();
                } else {
                  alloca_env.erase(ai);
                }
              } else {
                alloca_env.erase(ai);
              }
            } else if (si->getPointerAddressSpace() == ir::kLocalAS) {
              const llvm::Value* uo = llvm::getUnderlyingObject(si->getPointerOperand());
              if (auto* uai = llvm::dyn_cast_or_null<llvm::AllocaInst>(uo)) {
                alloca_env.erase(const_cast<llvm::AllocaInst*>(uai));
              } else {
                alloca_env.clear();
              }
            }
          }
        }
      };
      if (llvm::BasicBlock* sp = pred_bb->getSinglePredecessor()) {
        scan_stores(sp);
      }
      scan_stores(pred_bb);
      if (mid_bb != nullptr) {
        scan_stores(mid_bb);
      }
    }

    auto get_val = [&](llvm::Value* v) -> std::optional<llvm::APInt> {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return ci->getValue();
      if (auto it = env.find(v); it != env.end()) return it->second;
      return std::nullopt;
    };

    const unsigned ptr_bits = arch_ptr_size(arch) * 8;
    const llvm::DataLayout& dl = disp_bb->getModule()->getDataLayout();
    auto resolve_target_ptr_va = [&](llvm::Value* ptr) -> std::optional<VA> {
      auto mask_ptr = [ptr_bits](const llvm::APInt& ap) -> VA { return ap.zextOrTrunc(ptr_bits).getZExtValue(); };
      if (auto va = ir::extract_const_target_va(ptr, dl, arch)) return va;
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
        if (auto v = get_val(itp->getOperand(0))) return mask_ptr(*v);
      }
      if (auto v = get_val(ptr)) return mask_ptr(*v);
      return std::nullopt;
    };

    auto try_eval_overlay_load = [&](llvm::BasicBlock* bb, llvm::LoadInst* li) -> std::optional<llvm::APInt> {
      if (!overlay || li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic() ||
          !li->getType()->isIntegerTy()) {
        return std::nullopt;
      }
      const llvm::DataLayout& dl = bb->getDataLayout();
      if (!dl.isLittleEndian()) return std::nullopt;
      uint64_t bsz = dl.getTypeStoreSize(li->getType());
      unsigned bit_w = li->getType()->getIntegerBitWidth();
      if (bsz == 0 || bsz > 8 || bit_w == 0 || bit_w > bsz * 8) return std::nullopt;
      if (auto va = resolve_target_ptr_va(li->getPointerOperand())) {
        if (!target_writes.may_alias(li, *va, bsz)) {
          if (auto r = overlay->read_const_uint(*va, bsz)) {
            return llvm::APInt(static_cast<unsigned>(bsz * 8), *r).zextOrTrunc(bit_w);
          }
        }
      }
      return std::nullopt;
    };

    llvm::BasicBlock* cur = disp_bb;
    for (uint32_t step = 0; step < opts.max_hops && cur != nullptr; ++step) {
      if (cur != disp_bb) {
        bool pure_dispatch = true;
        for (auto& I : *cur) {
          if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            if (li->getPointerAddressSpace() == ir::kLocalAS && !li->isVolatile() && !li->isAtomic() &&
                llvm::isa<llvm::AllocaInst>(li->getPointerOperand())) {
              continue;
            }
            if (auto r = try_eval_overlay_load(cur, li)) {
              env[&I] = *r;
              continue;
            }
            pure_dispatch = false;
            break;
          }
          if (llvm::isa<llvm::PHINode>(&I) || llvm::isa<llvm::StoreInst>(&I) || llvm::isa<llvm::CallBase>(&I) ||
              llvm::isa<llvm::ReturnInst>(&I) || llvm::isa<llvm::AtomicRMWInst>(&I) ||
              llvm::isa<llvm::AtomicCmpXchgInst>(&I)) {
            pure_dispatch = false;
            break;
          }
        }
        if (!pure_dispatch) {
          return cur;
        }
      }

      bool all_insts_evaluated = true;
      for (auto& I : *cur) {
        if (llvm::isa<llvm::PHINode>(&I) || I.isTerminator()) continue;
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() == ir::kLocalAS && !li->isVolatile() && !li->isAtomic()) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(li->getPointerOperand())) {
              if (auto it = alloca_env.find(ai); it != alloca_env.end()) {
                if (li->getType()->isIntegerTy() && li->getType()->getIntegerBitWidth() == it->second.getBitWidth()) {
                  env[&I] = it->second;
                  continue;
                }
              }
            }
          }
          if (auto r = try_eval_overlay_load(cur, li)) {
            env[&I] = *r;
            continue;
          }
          if (cur == disp_bb) return nullptr;
          return cur;
        } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(&I)) {
          if (auto v = get_val(itp->getOperand(0))) {
            env[&I] = v->zextOrTrunc(ptr_bits);
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
          auto lhs = get_val(ic->getOperand(0));
          auto rhs = get_val(ic->getOperand(1));
          if (lhs && rhs && lhs->getBitWidth() == rhs->getBitWidth()) {
            bool r = ir::eval_icmp_op(ic->getPredicate(), *lhs, *rhs);
            env[&I] = llvm::APInt(1, r ? 1 : 0);
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          auto lhs = get_val(bo->getOperand(0));
          auto rhs = get_val(bo->getOperand(1));
          if (lhs && rhs) {
            if (auto r = ir::eval_binary_inst(*bo, *lhs, *rhs)) {
              env[&I] = *r;
            } else {
              all_insts_evaluated = false;
            }
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
          auto c = get_val(sel->getCondition());
          auto tv = get_val(sel->getTrueValue());
          auto fv = get_val(sel->getFalseValue());
          if (c && tv && fv && c->getBitWidth() == 1) {
            env[&I] = c->isOne() ? *tv : *fv;
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(&I);
                   ci &&
                   (llvm::isa<llvm::ZExtInst>(ci) || llvm::isa<llvm::SExtInst>(ci) || llvm::isa<llvm::TruncInst>(ci)) &&
                   ci->getSrcTy()->isIntegerTy() && ci->getDestTy()->isIntegerTy()) {
          if (auto v = get_val(ci->getOperand(0))) {
            if (auto r = ir::eval_cast_inst(*ci, *v, ci->getDestTy()->getIntegerBitWidth())) {
              env[&I] = *r;
            } else {
              all_insts_evaluated = false;
            }
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&I)) {
          bool ok_ev = false;
          if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
              intr && intr->arg_size() >= 2) {
            auto a = get_val(intr->getArgOperand(0));
            auto b = get_val(intr->getArgOperand(1));
            if (a && b) {
              if (auto r = ir::eval_overflow_extract(*ev, *a, *b)) {
                env[&I] = *r;
                ok_ev = true;
              }
            }
          }
          if (!ok_ev) all_insts_evaluated = false;
        } else if (cur == disp_bb) {
          return nullptr;
        } else {
          return cur;
        }
      }

      if (cur != disp_bb) {
        if (!all_insts_evaluated) return cur;
        for (auto& I : *cur) {
          if (I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui->getParent() != cur) {
              return cur;
            }
          }
        }
      }

      llvm::Instruction* term = cur->getTerminator();
      if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
        auto cond = get_val(sw->getCondition());
        if (!cond || cond->getBitWidth() != sw->getCondition()->getType()->getIntegerBitWidth()) {
          return cur == disp_bb ? nullptr : cur;
        }
        auto* ci = llvm::ConstantInt::get(ctx, *cond);
        auto case_it = sw->findCaseValue(ci);
        llvm::BasicBlock* next = (case_it == sw->case_default()) ? sw->getDefaultDest() : case_it->getCaseSuccessor();
        if (next == disp_bb) return nullptr;
        if (!next->phis().empty()) return cur == disp_bb ? nullptr : cur;
        cur = next;
      } else if (auto* br = llvm::dyn_cast<llvm::BranchInst>(term)) {
        if (br->isUnconditional()) {
          llvm::BasicBlock* succ = br->getSuccessor(0);
          if (succ == disp_bb) return cur == disp_bb ? nullptr : cur;
          if (!succ->phis().empty()) return cur == disp_bb ? nullptr : cur;
          if (all_insts_evaluated &&
              llvm_compat::bb_size_without_debug(cur) ==
                  1 + static_cast<size_t>(std::distance(cur->phis().begin(), cur->phis().end()))) {
            cur = succ;
            continue;
          }
          return cur == disp_bb ? nullptr : cur;
        }
        auto cond = get_val(br->getCondition());
        if (!cond || cond->getBitWidth() != 1) return cur == disp_bb ? nullptr : cur;
        llvm::BasicBlock* next = cond->isOne() ? br->getSuccessor(0) : br->getSuccessor(1);
        if (next == disp_bb) return nullptr;
        if (!next->phis().empty()) return cur == disp_bb ? nullptr : cur;
        cur = next;
      } else {
        return cur == disp_bb ? nullptr : cur;
      }
    }
    return nullptr;
  };

  struct ExprNode {
    bool is_select = false;
    llvm::APInt val;
    llvm::Value* cond = nullptr;
    std::shared_ptr<ExprNode> t_branch;
    std::shared_ptr<ExprNode> f_branch;
  };

  std::function<std::shared_ptr<ExprNode>(const llvm::BinaryOperator&, const std::shared_ptr<ExprNode>&,
                                          const std::shared_ptr<ExprNode>&, uint32_t&)>
      apply_binop = [&](const llvm::BinaryOperator& bo, const std::shared_ptr<ExprNode>& lhs,
                        const std::shared_ptr<ExprNode>& rhs, uint32_t& leaf_count) -> std::shared_ptr<ExprNode> {
    if (!lhs || !rhs) return nullptr;
    if (!lhs->is_select && !rhs->is_select) {
      leaf_count++;
      if (leaf_count > 8) return nullptr;
      unsigned bits = std::max(lhs->val.getBitWidth(), rhs->val.getBitWidth());
      llvm::APInt lval = lhs->val;
      if (lval.getBitWidth() < bits) lval = lval.zext(bits);
      else if (lval.getBitWidth() > bits) lval = lval.trunc(bits);

      llvm::APInt rval = rhs->val;
      if (rval.getBitWidth() < bits) rval = rval.zext(bits);
      else if (rval.getBitWidth() > bits) rval = rval.trunc(bits);
      auto res = ir::eval_binary_inst(bo, lval, rval);
      if (!res) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{false, *res, nullptr, nullptr, nullptr});
    }
    if (lhs->is_select) {
      auto tb = apply_binop(bo, lhs->t_branch, rhs, leaf_count);
      auto fb = apply_binop(bo, lhs->f_branch, rhs, leaf_count);
      if (!tb || !fb) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), lhs->cond, tb, fb});
    } else {
      auto tb = apply_binop(bo, lhs, rhs->t_branch, leaf_count);
      auto fb = apply_binop(bo, lhs, rhs->f_branch, leaf_count);
      if (!tb || !fb) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), rhs->cond, tb, fb});
    }
  };

  std::function<std::shared_ptr<ExprNode>(llvm::Value*, uint32_t, uint32_t&, llvm::BasicBlock*)> eval_inc_expr =
      [&](llvm::Value* v, uint32_t depth, uint32_t& leaf_count,
          llvm::BasicBlock* cur_disp_bb) -> std::shared_ptr<ExprNode> {
    if (!v || !v->getType()->isIntegerTy() || depth > 6 || leaf_count >= 8) return nullptr;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      leaf_count++;
      if (leaf_count > 8) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{false, ci->getValue(), nullptr, nullptr, nullptr});
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      unsigned op = bo->getOpcode();
      if (op == llvm::Instruction::Add || op == llvm::Instruction::Sub || op == llvm::Instruction::Xor ||
          op == llvm::Instruction::And || op == llvm::Instruction::Or || op == llvm::Instruction::Mul ||
          op == llvm::Instruction::Shl || op == llvm::Instruction::LShr || op == llvm::Instruction::AShr) {
        auto l = eval_inc_expr(bo->getOperand(0), depth + 1, leaf_count, cur_disp_bb);
        auto r = eval_inc_expr(bo->getOperand(1), depth + 1, leaf_count, cur_disp_bb);
        return apply_binop(*bo, l, r, leaf_count);
      }
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      if (!sel->getCondition()->getType()->isIntegerTy(1)) return nullptr;
      if (llvm::isa<llvm::PHINode>(sel->getCondition())) return nullptr;
      if (auto* ci_inst = llvm::dyn_cast<llvm::Instruction>(sel->getCondition())) {
        if (ci_inst->getParent() == cur_disp_bb) return nullptr;
      }
      auto tv = eval_inc_expr(sel->getTrueValue(), depth + 1, leaf_count, cur_disp_bb);
      auto fv = eval_inc_expr(sel->getFalseValue(), depth + 1, leaf_count, cur_disp_bb);
      if (tv && fv) {
        return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), sel->getCondition(), tv, fv});
      }
    }
    if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v);
        ci && (llvm::isa<llvm::ZExtInst>(ci) || llvm::isa<llvm::SExtInst>(ci) || llvm::isa<llvm::TruncInst>(ci))) {
      if (!ci->getOperand(0)->getType()->isIntegerTy()) return nullptr;
      if (auto sub = eval_inc_expr(ci->getOperand(0), depth + 1, leaf_count, cur_disp_bb)) {
        unsigned dst_bits = ci->getType()->getIntegerBitWidth();
        std::function<std::shared_ptr<ExprNode>(const std::shared_ptr<ExprNode>&)> trans =
            [&](const std::shared_ptr<ExprNode>& n) -> std::shared_ptr<ExprNode> {
          if (!n) return nullptr;
          if (!n->is_select) {
            auto r = ir::eval_cast_inst(*ci, n->val, dst_bits);
            if (!r) return nullptr;
            return std::make_shared<ExprNode>(ExprNode{false, *r, nullptr, nullptr, nullptr});
          }
          auto tb = trans(n->t_branch);
          auto fb = trans(n->f_branch);
          if (!tb || !fb) return nullptr;
          return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), n->cond, tb, fb});
        };
        return trans(sub);
      }
    }
    return nullptr;
  };

  struct DecisionNode {
    llvm::BasicBlock* leaf_target = nullptr;
    llvm::Value* cond = nullptr;
    std::shared_ptr<DecisionNode> true_br;
    std::shared_ptr<DecisionNode> false_br;
  };

  std::function<std::shared_ptr<DecisionNode>(llvm::BasicBlock*, llvm::PHINode*, llvm::Value*, llvm::BasicBlock*,
                                              const ir::TargetWriteSummary&)>
      resolve_decision_tree = [&](llvm::BasicBlock* dbb, llvm::PHINode* dphi, llvm::Value* inc,
                                  llvm::BasicBlock* pred_bb,
                                  const ir::TargetWriteSummary& target_writes) -> std::shared_ptr<DecisionNode> {
    uint32_t leaf_c = 0;
    auto expr = eval_inc_expr(inc, 0, leaf_c, dbb);
    if (!expr) return nullptr;

    std::function<std::shared_ptr<DecisionNode>(const std::shared_ptr<ExprNode>&)> convert =
        [&](const std::shared_ptr<ExprNode>& en) -> std::shared_ptr<DecisionNode> {
      if (!en) return nullptr;
      if (!en->is_select) {
        llvm::BasicBlock* dst = eval_dispatch(dbb, dphi, en->val, target_writes, pred_bb);
        if (!dst || dst == dbb) return nullptr;
        return std::make_shared<DecisionNode>(DecisionNode{dst, nullptr, nullptr, nullptr});
      }
      auto dt = convert(en->t_branch);
      auto df = convert(en->f_branch);
      if (!dt || !df) return nullptr;
      if (dt->leaf_target && dt->leaf_target == df->leaf_target) {
        return dt;
      }
      return std::make_shared<DecisionNode>(DecisionNode{nullptr, en->cond, dt, df});
    };
    return convert(expr);
  };

  auto bb_calls_jump_indirect = [](const llvm::BasicBlock* BB) -> bool {
    if (!BB) return false;
    for (const auto& I : *BB) {
      if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
        if (const llvm::Function* cf = ci->getCalledFunction(); cf && cf->getName() == intrinsics::kJumpIndirect) {
          return true;
        }
      }
    }
    return false;
  };

  // Peel 1 iteration of small innermost natural loops that enter with constant header PHI values
  // and exit to (or contain) `@karyo.jump_indirect` (e.g. cycle-closing `.fswdef` VM dispatch
  // loops). Peeling via LCSSA + `llvm::peelLoop` is semantics-preserving and exposes constant
  // iteration 0 to per-function `OverlayFold` / `InstCombine` / `SimplifyCFG` without mutating
  // unrelated functions in `mod`.
  auto peel_constant_entry_indirect_loops = [&](llvm::Function& F) -> uint32_t {
    if (!opts.target_blocks.empty() || !opts.state_phis.empty() || opts.max_iters == 0) return 0;
    constexpr size_t kMaxLoopBlocks = 16;
    constexpr size_t kMaxLoopInsts = 512;
    const uint32_t max_peel_rounds = std::min<uint32_t>(opts.max_iters, overlay ? 8u : 1u);
    uint32_t peeled_total = 0;
    std::vector<llvm::WeakVH> exhausted_headers;
    auto is_exhausted = [&](const llvm::BasicBlock* bb) -> bool {
      for (const llvm::WeakVH& vh : exhausted_headers) {
        if (static_cast<llvm::Value*>(vh) == bb) return true;
      }
      return false;
    };
    auto collect_entry_const_phis = [](const llvm::Loop* L) -> std::vector<llvm::APInt> {
      std::vector<llvm::APInt> entry_consts;
      const llvm::BasicBlock* hdr = L->getHeader();
      if (!hdr) return entry_consts;
      for (const llvm::PHINode& phi : hdr->phis()) {
        if (!phi.getType()->isIntegerTy()) continue;
        const llvm::ConstantInt* common_entry_ci = nullptr;
        bool entry_ok = true;
        bool has_entry_edge = false;
        for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
          if (L->contains(phi.getIncomingBlock(i))) continue;
          has_entry_edge = true;
          const auto* eci = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValue(i));
          if (!eci) {
            entry_ok = false;
            break;
          }
          if (!common_entry_ci) {
            common_entry_ci = eci;
          } else if (common_entry_ci->getValue() != eci->getValue()) {
            entry_ok = false;
            break;
          }
        }
        if (!entry_ok || !has_entry_edge || !common_entry_ci) continue;
        bool has_distinct_backedge = false;
        for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
          if (!L->contains(phi.getIncomingBlock(i))) continue;
          const auto* bci = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValue(i));
          if (!bci || bci->getValue() != common_entry_ci->getValue()) {
            has_distinct_backedge = true;
            break;
          }
        }
        if (has_distinct_backedge) {
          entry_consts.push_back(common_entry_ci->getValue());
        }
      }
      return entry_consts;
    };
    auto apint_vecs_equal = [](const std::vector<llvm::APInt>& a, const std::vector<llvm::APInt>& b) -> bool {
      if (a.size() != b.size()) return false;
      for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].getBitWidth() != b[i].getBitWidth() || a[i] != b[i]) return false;
      }
      return true;
    };
    auto is_splittable_term = [](const llvm::Instruction* term) -> bool {
      return term && (llvm::isa<llvm::BranchInst>(term) || llvm::isa<llvm::SwitchInst>(term));
    };

    for (uint32_t round = 0; round < max_peel_rounds; ++round) {
      FAM.clear(F, F.getName());
      auto& DT = FAM.getResult<llvm::DominatorTreeAnalysis>(F);
      auto& LI = FAM.getResult<llvm::LoopAnalysis>(F);
      auto& AC = FAM.getResult<llvm::AssumptionAnalysis>(F);
      auto& SE = FAM.getResult<llvm::ScalarEvolutionAnalysis>(F);

      llvm::Loop* target_loop = nullptr;
      std::vector<llvm::APInt> pre_entry_consts;
      for (llvm::Loop* L : LI.getLoopsInPreorder()) {
        if (!L || !L->isInnermost()) continue;
        llvm::BasicBlock* hdr = L->getHeader();
        if (!hdr || is_exhausted(hdr) || hdr->hasAddressTaken()) continue;
        if (L->getBlocks().size() > kMaxLoopBlocks || !L->isSafeToClone()) continue;

        bool safe_loop = true;
        for (llvm::BasicBlock* pred : llvm::predecessors(hdr)) {
          if (!L->contains(pred) && !is_splittable_term(pred->getTerminator())) {
            safe_loop = false;
            break;
          }
        }
        if (!safe_loop) continue;

        size_t inst_count = 0;
        bool has_ji = false;
        for (llvm::BasicBlock* BB : L->getBlocks()) {
          if (BB->hasAddressTaken() || !is_splittable_term(BB->getTerminator())) {
            safe_loop = false;
            break;
          }
          for (const llvm::Instruction& I : *BB) {
            if (llvm::isa<llvm::AllocaInst>(&I)) {
              safe_loop = false;
              break;
            }
          }
          if (!safe_loop) break;
          inst_count += llvm_compat::bb_size_without_debug(BB);
          if (inst_count > kMaxLoopInsts) break;
          if (!has_ji && bb_calls_jump_indirect(BB)) has_ji = true;
        }
        if (!safe_loop || inst_count > kMaxLoopInsts) continue;

        llvm::SmallVector<llvm::BasicBlock*, 8> exits;
        L->getExitBlocks(exits);
        for (llvm::BasicBlock* EBB : exits) {
          if (EBB->isEHPad()) {
            safe_loop = false;
            break;
          }
          if (!has_ji && bb_calls_jump_indirect(EBB)) has_ji = true;
        }
        if (!safe_loop || !has_ji) continue;

        std::vector<llvm::APInt> entry_consts = collect_entry_const_phis(L);
        if (entry_consts.empty()) continue;

        target_loop = L;
        pre_entry_consts = std::move(entry_consts);
        break;
      }
      if (!target_loop) break;

      llvm::WeakVH hdr_vh(target_loop->getHeader());
      if (llvm::simplifyLoop(target_loop, &DT, &LI, &SE, &AC, nullptr, /*PreserveLCSSA=*/false)) {
        if (cfg_mutated) *cfg_mutated = true;
      }
      if (!target_loop->getLoopPreheader() || !llvm::canPeel(target_loop)) {
        exhausted_headers.push_back(hdr_vh);
        continue;
      }
      llvm::Loop* top_loop = target_loop;
      while (top_loop->getParentLoop())
        top_loop = top_loop->getParentLoop();
      if (llvm::formLCSSARecursively(*top_loop, DT, &LI, &SE)) {
        if (cfg_mutated) *cfg_mutated = true;
      }

      cap_local_names(F);
      llvm::ValueToValueMapTy vmap;
      auto peel_one = [&](auto* lp) -> bool {
#if LLVM_VERSION_MAJOR >= 21
        using RetT = decltype(llvm::peelLoop(lp, /*PeelCount=*/1, /*PeelLast=*/false, &LI, &SE, DT, &AC,
                                             /*PreserveLCSSA=*/true, vmap));
        if constexpr (std::is_void_v<RetT>) {
          llvm::peelLoop(lp, /*PeelCount=*/1, /*PeelLast=*/false, &LI, &SE, DT, &AC, /*PreserveLCSSA=*/true, vmap);
          return true;
        } else {
          return llvm::peelLoop(lp, /*PeelCount=*/1, /*PeelLast=*/false, &LI, &SE, DT, &AC, /*PreserveLCSSA=*/true,
                                vmap);
        }
#else
        return llvm::peelLoop(lp, /*PeelCount=*/1, &LI, &SE, DT, &AC, /*PreserveLCSSA=*/true, vmap);
#endif
      };
      if (!peel_one(target_loop)) {
        exhausted_headers.push_back(hdr_vh);
        continue;
      }

      ++peeled_total;
      if (cfg_mutated) *cfg_mutated = true;
      llvm::EliminateUnreachableBlocks(F);
      FAM.clear(F, F.getName());
      peel_cleanup_fpm.run(F, FAM);
      uint32_t folded_in_f = 0;
      if (overlay) {
        bool ov_cfg = false;
        folded_in_f = fold_overlay_constants_in_func(F, arch, *overlay, /*trust_const=*/false, &ov_cfg);
        if (ov_cfg && cfg_mutated) *cfg_mutated = true;
        if (folded_in_f > 0) {
          FAM.clear(F, F.getName());
          peel_cleanup_fpm.run(F, FAM);
        }
      }
      cap_local_names(F);

      // Only continue peeling a surviving loop past round 0 if overlay folding actually made
      // concrete progress in `F` AND the loop's non-loop constant entry PHI tuple changed.
      if (round + 1 < max_peel_rounds) {
        auto* live_hdr = llvm::dyn_cast_or_null<llvm::BasicBlock>(static_cast<llvm::Value*>(hdr_vh));
        if (live_hdr && live_hdr->getParent() == &F) {
          FAM.clear(F, F.getName());
          auto& post_li = FAM.getResult<llvm::LoopAnalysis>(F);
          llvm::Loop* post_l = post_li.getLoopFor(live_hdr);
          if (post_l && post_l->getHeader() == live_hdr) {
            const std::vector<llvm::APInt> post_consts = collect_entry_const_phis(post_l);
            if (folded_in_f == 0 || apint_vecs_equal(post_consts, pre_entry_consts)) {
              exhausted_headers.push_back(hdr_vh);
            }
          }
        }
      }
    }
    return peeled_total;
  };

  for (auto& F : mod) {
    if (F.isDeclaration()) continue;
    total_bypassed += peel_constant_entry_indirect_loops(F);

    auto has_unclonable_external_use = [](llvm::BasicBlock* dbb) -> bool {
      std::unordered_set<llvm::Instruction*> visited;
      for (auto& I : *dbb) {
        if (llvm::isa<llvm::PHINode>(&I) || I.isTerminator()) continue;
        bool used_outside = false;
        for (llvm::User* u : I.users()) {
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui->getParent() != dbb) {
            used_outside = true;
            break;
          }
        }
        if (!used_outside) continue;
        std::queue<llvm::Instruction*> q;
        q.push(&I);
        while (!q.empty()) {
          llvm::Instruction* cur_i = q.front();
          q.pop();
          if (!visited.insert(cur_i).second) continue;
          if (cur_i->mayReadOrWriteMemory() || cur_i->mayHaveSideEffects() || llvm::isa<llvm::AllocaInst>(cur_i)) {
            return true;
          }
          for (llvm::Value* op : cur_i->operands()) {
            if (auto* op_i = llvm::dyn_cast<llvm::Instruction>(op)) {
              if (op_i->getParent() == dbb && !llvm::isa<llvm::PHINode>(op_i)) {
                q.push(op_i);
              }
            }
          }
        }
      }
      return false;
    };

    auto find_candidate_dispatcher = [&](const ir::TargetWriteSummary& target_writes, bool require_uncond_pred,
                                         llvm::BasicBlock*& found_disp, llvm::PHINode*& found_phi,
                                         llvm::BasicBlock*& opt_merge_pred, llvm::PHINode*& opt_sub_phi) -> bool {
      found_disp = nullptr;
      found_phi = nullptr;
      opt_merge_pred = nullptr;
      opt_sub_phi = nullptr;

      for (auto& BB : F) {
        if (!opts.target_blocks.empty()) {
          bool match_tb = false;
          for (const auto& tb : opts.target_blocks) {
            if (BB.getName() == tb) {
              match_tb = true;
              break;
            }
          }
          if (!match_tb) continue;
        }
        if (has_unclonable_external_use(&BB)) continue;

        for (auto& phi : BB.phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
          if (!opts.state_phis.empty()) {
            bool match_sp = false;
            for (const auto& sp : opts.state_phis) {
              if (phi.getName() == sp) {
                match_sp = true;
                break;
              }
            }
            if (!match_sp) continue;
          }

          bool used_in_bb = false;
          for (llvm::User* u : phi.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (ui->getParent() == &BB) {
                used_in_bb = true;
                break;
              }
            }
          }
          if (!used_in_bb) continue;

          auto is_splittable_pred_term = [](llvm::Instruction* term, bool require_uncond, llvm::BasicBlock* target) {
            if (!term) return false;
            if (auto* br = llvm::dyn_cast<llvm::BranchInst>(term)) {
              if (require_uncond) return br->isUnconditional() && br->getSuccessor(0) == target;
              return llvm::is_contained(br->successors(), target);
            }
            if (!require_uncond) {
              if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
                for (unsigned s = 0; s < sw->getNumSuccessors(); ++s) {
                  if (sw->getSuccessor(s) == target) return true;
                }
              }
            }
            return false;
          };

          bool resolves_any = false;
          for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
            llvm::Value* inc = phi.getIncomingValue(i);
            llvm::BasicBlock* pred = phi.getIncomingBlock(i);
            if (!is_splittable_pred_term(pred->getTerminator(), require_uncond_pred, &BB)) continue;

            if (resolve_decision_tree(&BB, &phi, inc, pred, target_writes) != nullptr) {
              resolves_any = true;
              break;
            }
          }

          if (resolves_any) {
            found_disp = &BB;
            found_phi = &phi;
            return true;
          } else {
            for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
              llvm::Value* inc = phi.getIncomingValue(i);
              llvm::BasicBlock* pred = phi.getIncomingBlock(i);
              if (!is_splittable_pred_term(pred->getTerminator(), require_uncond_pred, &BB)) continue;

              if (auto* sp = llvm::dyn_cast<llvm::PHINode>(inc)) {
                if (sp->getParent() == pred && pred != &BB && sp->getNumIncomingValues() >= 2 &&
                    llvm_compat::bb_size_without_debug(pred) <= 16) {
                  bool has_call = false;
                  for (auto& I : *pred) {
                    if (llvm::isa<llvm::CallBase>(&I)) {
                      has_call = true;
                      break;
                    }
                  }
                  if (!has_call) {
                    for (unsigned k = 0; k < sp->getNumIncomingValues(); ++k) {
                      llvm::BasicBlock* sub_pred = sp->getIncomingBlock(k);
                      if (!is_splittable_pred_term(sub_pred->getTerminator(), require_uncond_pred, pred)) {
                        continue;
                      }
                      if (resolve_decision_tree(&BB, &phi, sp->getIncomingValue(k), sub_pred, target_writes) !=
                          nullptr) {
                        found_disp = &BB;
                        found_phi = &phi;
                        opt_merge_pred = pred;
                        opt_sub_phi = sp;
                        return true;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      return false;
    };

    bool fn_changed = true;
    uint32_t iter_count = 0;
    bool names_ensured = false;
    while (fn_changed && iter_count < opts.max_iters) {
      fn_changed = false;
      iter_count++;

      const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch);
      if (!names_ensured && (!opts.target_blocks.empty() || !opts.state_phis.empty())) {
        ensure_names(F);
        names_ensured = true;
      }

      llvm::BasicBlock* found_disp = nullptr;
      llvm::PHINode* found_phi = nullptr;
      llvm::BasicBlock* opt_merge_pred = nullptr;
      llvm::PHINode* opt_sub_phi = nullptr;
      if (!find_candidate_dispatcher(target_writes, /*require_uncond_pred=*/false, found_disp, found_phi,
                                     opt_merge_pred, opt_sub_phi)) {
        break;
      }

      if (!names_ensured) {
        ensure_names(F);
        names_ensured = true;
      }

      {
        std::vector<std::pair<llvm::Instruction*, unsigned>> crit_edges;
        for (auto& BB : F) {
          llvm::Instruction* term = BB.getTerminator();
          if (term->getNumSuccessors() > 1) {
            for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
              if (!term->getSuccessor(s)->phis().empty()) {
                crit_edges.emplace_back(term, s);
              }
            }
          }
        }
        llvm::CriticalEdgeSplittingOptions ceso;
        for (auto& [term, s] : crit_edges) {
          if (llvm::SplitCriticalEdge(term, s, ceso) != nullptr && cfg_mutated) {
            *cfg_mutated = true;
          }
        }
      }

      if (!find_candidate_dispatcher(target_writes, /*require_uncond_pred=*/true, found_disp, found_phi, opt_merge_pred,
                                     opt_sub_phi)) {
        break;
      }

      if (opt_merge_pred && opt_sub_phi) {
        cap_local_names(F);
        std::vector<llvm::PHINode*> to_demote;
        for (auto& bbb : F) {
          for (auto& p : bbb.phis()) {
            if (&p != found_phi && &p != opt_sub_phi) {
              to_demote.push_back(&p);
            }
          }
        }
        for (auto* p : to_demote) {
          llvm::DemotePHIToStack(p);
        }
        std::vector<llvm::Instruction*> escaping_in_merge;
        for (auto& I : *opt_merge_pred) {
          if (I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (ui->getParent() != opt_merge_pred) {
                escaping_in_merge.push_back(&I);
                break;
              }
            }
          }
        }
        for (auto* ei : escaping_in_merge) {
          llvm::DemoteRegToStack(*ei, false);
        }

        std::vector<std::pair<llvm::BasicBlock*, llvm::Value*>> resolvable_edges;
        for (unsigned k = 0; k < opt_sub_phi->getNumIncomingValues(); ++k) {
          llvm::BasicBlock* spred = opt_sub_phi->getIncomingBlock(k);
          auto* sub_br = llvm::dyn_cast<llvm::BranchInst>(spred->getTerminator());
          if (sub_br && sub_br->isUnconditional() && sub_br->getSuccessor(0) == opt_merge_pred) {
            llvm::Value* sinc = opt_sub_phi->getIncomingValue(k);
            if (resolve_decision_tree(found_disp, found_phi, sinc, spred, target_writes) != nullptr) {
              resolvable_edges.push_back({spred, sinc});
            }
          }
        }

        for (auto& [spred, sinc] : resolvable_edges) {
          llvm::ValueToValueMapTy vmap;
          llvm::BasicBlock* opt_clone = llvm::CloneBasicBlock(opt_merge_pred, vmap, ".spec.merge", &F);
          for (auto& I : *opt_clone) {
            llvm::RemapInstruction(&I, vmap, llvm::RF_NoModuleLevelChanges | llvm::RF_IgnoreMissingLocals);
          }
          if (auto it = vmap.find(opt_sub_phi); it != vmap.end()) {
            if (auto* cloned_phi = llvm::dyn_cast<llvm::PHINode>(it->second)) {
              cloned_phi->replaceAllUsesWith(sinc);
              cloned_phi->eraseFromParent();
            }
          }
          spred->getTerminator()->setSuccessor(0, opt_clone);
          found_phi->addIncoming(sinc, opt_clone);
        }

        for (auto& [spred, sinc] : resolvable_edges) {
          opt_sub_phi->removeIncomingValue(spred, false);
        }
        if (opt_sub_phi->getNumIncomingValues() == 0 && opt_sub_phi->use_empty()) {
          opt_sub_phi->eraseFromParent();
        }

        llvm::EliminateUnreachableBlocks(F);
        MAM.clear();
        FAM.clear();
        LAM.clear();
        CGAM.clear();
        cleanup_mpm.run(mod, MAM);
        if (cfg_mutated) *cfg_mutated = true;
        fn_changed = true;
        continue;
      }

      struct RedirectPlan {
        llvm::BasicBlock* pred;
        std::shared_ptr<DecisionNode> tree;
      };
      std::vector<RedirectPlan> plans;

      for (unsigned i = 0; i < found_phi->getNumIncomingValues(); ++i) {
        llvm::BasicBlock* pred = found_phi->getIncomingBlock(i);
        auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
        if (!br || !br->isUnconditional() || br->getSuccessor(0) != found_disp) continue;

        llvm::Value* inc = found_phi->getIncomingValue(i);
        if (auto tree = resolve_decision_tree(found_disp, found_phi, inc, pred, target_writes)) {
          plans.push_back({pred, tree});
        }
      }

      if (plans.empty()) break;

      cap_local_names(F);
      std::vector<llvm::PHINode*> all_phis;
      for (auto& BB : F) {
        for (auto& phi : BB.phis()) {
          all_phis.push_back(&phi);
        }
      }
      std::unordered_set<llvm::AllocaInst*> demoted_allocas;
      for (auto* p : all_phis) {
        if (llvm::AllocaInst* ai = llvm::DemotePHIToStack(p)) {
          demoted_allocas.insert(ai);
          if (cfg_mutated) *cfg_mutated = true;
        }
      }

      // Compute the intra-dispatcher slice feeding instructions used outside `found_disp`.
      // Instead of sinking demoted PHI reloads into downstream blocks (which breaks when a loop
      // revisits a predecessor of `found_disp`), materialize each escaping value into an entry
      // spill slot at its original computation site in `found_disp` and at the end of each
      // bypassed predecessor before redirecting.
      std::vector<llvm::Instruction*> escaping_insts;
      std::unordered_set<llvm::Instruction*> slice_set;
      for (auto& I : *found_disp) {
        if (I.isTerminator()) continue;
        bool used_outside = false;
        for (llvm::User* u : I.users()) {
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui->getParent() != found_disp) {
            used_outside = true;
            break;
          }
        }
        if (!used_outside) continue;
        escaping_insts.push_back(&I);
        std::queue<llvm::Instruction*> q;
        q.push(&I);
        while (!q.empty()) {
          llvm::Instruction* cur_i = q.front();
          q.pop();
          if (!slice_set.insert(cur_i).second) continue;
          for (llvm::Value* op : cur_i->operands()) {
            if (auto* op_i = llvm::dyn_cast<llvm::Instruction>(op); op_i && op_i->getParent() == found_disp) {
              q.push(op_i);
            }
          }
        }
      }

      std::vector<llvm::Instruction*> slice_order;
      bool slice_clonable = true;
      for (auto& I : *found_disp) {
        if (!slice_set.contains(&I)) continue;
        bool is_demoted_reload = false;
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(li->getPointerOperand())) {
            is_demoted_reload = demoted_allocas.contains(ai);
          }
        }
        if (!is_demoted_reload &&
            (I.mayReadOrWriteMemory() || I.mayHaveSideEffects() || llvm::isa<llvm::AllocaInst>(&I))) {
          slice_clonable = false;
          break;
        }
        slice_order.push_back(&I);
      }

      if (!escaping_insts.empty() && !slice_clonable) {
        break;
      }

      if (!escaping_insts.empty()) {
        std::unordered_map<llvm::Instruction*, llvm::AllocaInst*> spill_slots;
        llvm::Instruction* alloca_pt = &*F.getEntryBlock().getFirstInsertionPt();
        for (llvm::Instruction* E : escaping_insts) {
          llvm::IRBuilder<> AB(alloca_pt);
          spill_slots[E] = AB.CreateAlloca(E->getType(), nullptr, E->getName() + ".spill");
        }

        // Collect external uses BEFORE inserting the dispatcher's own spill stores.
        std::vector<std::tuple<llvm::Instruction*, llvm::Instruction*, llvm::Use*>> ext_uses;
        for (llvm::Instruction* E : escaping_insts) {
          for (llvm::Use& use : E->uses()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(use.getUser()); ui && ui->getParent() != found_disp) {
              ext_uses.emplace_back(E, ui, &use);
            }
          }
        }

        for (llvm::Instruction* E : escaping_insts) {
          llvm::IRBuilder<> SB(E->getNextNode());
          SB.CreateStore(E, spill_slots[E]);
        }

        std::unordered_map<llvm::Instruction*, std::unordered_map<llvm::Instruction*, llvm::LoadInst*>>
            reloaded_for_user;
        for (auto& [E, ui, use_ptr] : ext_uses) {
          auto& user_map = reloaded_for_user[ui];
          auto it = user_map.find(E);
          if (it == user_map.end()) {
            llvm::IRBuilder<> LB(ui);
            llvm::LoadInst* ld = LB.CreateLoad(E->getType(), spill_slots[E], E->getName() + ".reload");
            it = user_map.emplace(E, ld).first;
          }
          use_ptr->set(it->second);
        }

        std::unordered_set<llvm::BasicBlock*> cloned_preds;
        for (const auto& p : plans) {
          if (!cloned_preds.insert(p.pred).second) continue;
          llvm::Instruction* pred_term = p.pred->getTerminator();
          std::unordered_map<llvm::Value*, llvm::Value*> vmap;
          for (llvm::Instruction* orig_i : slice_order) {
            llvm::Instruction* cloned = orig_i->clone();
            for (unsigned op_idx = 0; op_idx < cloned->getNumOperands(); ++op_idx) {
              if (auto vit = vmap.find(cloned->getOperand(op_idx)); vit != vmap.end()) {
                cloned->setOperand(op_idx, vit->second);
              }
            }
            cloned->insertBefore(pred_term);
            vmap[orig_i] = cloned;
            if (auto sit = spill_slots.find(orig_i); sit != spill_slots.end()) {
              llvm::IRBuilder<> PB(pred_term);
              PB.CreateStore(cloned, sit->second);
            }
          }
        }
      }

      for (const auto& p : plans) {
        p.pred->getTerminator()->eraseFromParent();
        std::function<void(llvm::BasicBlock*, const std::shared_ptr<DecisionNode>&)> emit_decision =
            [&](llvm::BasicBlock* cur_bb, const std::shared_ptr<DecisionNode>& dn) {
              if (dn->leaf_target) {
                llvm::IRBuilder<> B(cur_bb);
                B.CreateBr(dn->leaf_target);
                return;
              }
              llvm::BasicBlock* t_bb =
                  dn->true_br->leaf_target ? dn->true_br->leaf_target : llvm::BasicBlock::Create(ctx, "spec.true", &F);
              llvm::BasicBlock* f_bb = dn->false_br->leaf_target ? dn->false_br->leaf_target
                                                                 : llvm::BasicBlock::Create(ctx, "spec.false", &F);
              llvm::IRBuilder<> B(cur_bb);
              B.CreateCondBr(dn->cond, t_bb, f_bb);
              if (!dn->true_br->leaf_target) emit_decision(t_bb, dn->true_br);
              if (!dn->false_br->leaf_target) emit_decision(f_bb, dn->false_br);
            };
        emit_decision(p.pred, p.tree);
        ++total_bypassed;
        if (cfg_mutated) *cfg_mutated = true;
        fn_changed = true;
      }

      llvm::EliminateUnreachableBlocks(F);
      MAM.clear();
      FAM.clear();
      LAM.clear();
      CGAM.clear();
      cleanup_mpm.run(mod, MAM);
      cap_local_names(F);
    }
    if (fn_changed) {
      cap_local_names(F);
    }
  }

  return total_bypassed;
}

}  // namespace karyo::passes
