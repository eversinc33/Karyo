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

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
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

bool has_mem_state_expr(const std::shared_ptr<StateExpr>& e, int depth = 0) {
  if (!e || depth > 32) return false;
  if (e->kind == StateExprKind::Mem) return true;
  return has_mem_state_expr(e->lhs, depth + 1) || has_mem_state_expr(e->rhs, depth + 1);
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

bool is_ret_like_tail(const llvm::CallInst* call);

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
                    "function(early-cse,dse,adce,instcombine<max-iterations=4>,sccp,gvn,"
                    "correlated-propagation,simplifycfg)");
  passes::simplify_mba(m);
  passes::propagate_branch_conditions(m);
  passes::propagate_finite_sets(m);
  passes::fold_overlay_constants(m, arch, overlay);

  for (int round = 0; round < 2; ++round) {
    const uint32_t folded = run_scoped_fold_luts();
    const uint32_t folded_ov = passes::fold_overlay_constants(m, arch, overlay);
    if (folded == 0 && folded_ov == 0) break;
    run_llvm_pipeline(m, "function(early-cse,dse,adce,instcombine<max-iterations=4>,sccp,gvn,simplifycfg)");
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

constexpr size_t kMaxDecompArms = 16;

struct TargetArm {
  llvm::APInt val;
  std::vector<std::pair<const llvm::Value*, bool>> conds;
  const llvm::BasicBlock* phi_bb = nullptr;
  const llvm::BasicBlock* phi_pred = nullptr;
};

struct EvalArmVal {
  llvm::APInt val;
  bool is_stack_ptr = false;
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
    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      const auto pred = ic->getPredicate();
      if (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE) {
        const llvm::Value* op0 = ic->getOperand(0);
        const llvm::Value* op1 = ic->getOperand(1);
        const llvm::Value* inner = nullptr;
        const llvm::ConstantInt* ci = nullptr;
        if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->getBitWidth() == 1) {
          inner = op0;
          ci = c1;
        } else if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->getBitWidth() == 1) {
          inner = op1;
          ci = c0;
        }
        if (inner && ci) {
          const bool is_eq = (pred == llvm::ICmpInst::ICMP_EQ);
          const bool is_true = ci->isOne();
          if (is_eq != is_true) {
            out_inv = !out_inv;
          }
          v = inner;
          continue;
        }
      }
    }
    break;
  }
  return v;
}

bool cond_cone_has_undef_or_poison(const llvm::Value* root) {
  if (!root) return true;
  constexpr size_t kMaxNodes = 512;
  llvm::SmallVector<const llvm::Value*, 32> wl;
  llvm::DenseSet<const llvm::Value*> visited;
  wl.push_back(root);
  visited.insert(root);

  while (!wl.empty()) {
    const llvm::Value* v = wl.pop_back_val();
    if (!v || llvm::isa<llvm::UndefValue>(v)) return true;
    if (llvm::isa<llvm::FreezeInst>(v)) continue;

    auto push_op = [&](const llvm::Value* op) -> bool {
      if (!op || llvm::isa<llvm::UndefValue>(op)) return false;
      if (visited.insert(op).second) {
        if (visited.size() > kMaxNodes) return false;
        wl.push_back(op);
      }
      return true;
    };

    if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      for (const llvm::Value* op : ce->operands()) {
        if (!push_op(op)) return true;
      }
      continue;
    }
    if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      if (!ii->mayReadOrWriteMemory()) {
        for (const llvm::Value* arg : ii->args()) {
          if (!push_op(arg)) return true;
        }
      }
      continue;
    }
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (llvm::isa<llvm::BinaryOperator>(inst) || llvm::isa<llvm::UnaryOperator>(inst) ||
          llvm::isa<llvm::CastInst>(inst) || llvm::isa<llvm::ICmpInst>(inst) || llvm::isa<llvm::SelectInst>(inst) ||
          llvm::isa<llvm::ExtractValueInst>(inst) || llvm::isa<llvm::InsertValueInst>(inst) ||
          llvm::isa<llvm::GetElementPtrInst>(inst)) {
        for (const llvm::Value* op : inst->operands()) {
          if (!push_op(op)) return true;
        }
      } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
        for (const llvm::Value* iv : phi->incoming_values()) {
          if (!push_op(iv)) return true;
        }
      }
    }
  }
  return false;
}

struct BoolAtom {
  enum class Kind : uint8_t { I1, Bit0, SignBit };
  Kind kind = Kind::I1;
  const llvm::Value* base = nullptr;
  bool inv = false;
};

bool is_bit0_mask_or_sign_lshr(const llvm::Value* v) {
  const auto* bo = llvm::dyn_cast_or_null<llvm::BinaryOperator>(v);
  if (!bo || !bo->getType()->isIntegerTy()) return false;
  const unsigned bw = bo->getType()->getIntegerBitWidth();
  if (bo->getOpcode() == llvm::Instruction::And) {
    if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->isOne()) return true;
    if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && c0->isOne()) return true;
    return false;
  }
  if (bo->getOpcode() == llvm::Instruction::LShr && bw >= 2 &&
      !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(bo))) {
    if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
        c1 && c1->getValue() == llvm::APInt(c1->getBitWidth(), bw - 1)) {
      return true;
    }
  }
  return false;
}

const llvm::Value* strip_bit0_source(const llvm::Value* v, bool& inv) {
  for (int steps = 0; steps < 16 && v; ++steps) {
    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::FreezeInst>(v)) break;
    if (const auto* op = llvm::dyn_cast<llvm::Operator>(v); op && llvm::canCreateUndefOrPoison(op)) break;
    if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
      v = tr->getOperand(0);
      continue;
    }
    if (llvm::isa<llvm::ZExtInst>(v) || llvm::isa<llvm::SExtInst>(v)) {
      v = llvm::cast<llvm::CastInst>(v)->getOperand(0);
      continue;
    }
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      const auto opc = bo->getOpcode();
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0);
      const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1);
      if (opc == llvm::Instruction::And) {
        if (c1 && c1->getValue()[0]) {
          v = op0;
          continue;
        }
        if (c0 && c0->getValue()[0]) {
          v = op1;
          continue;
        }
      } else if (opc == llvm::Instruction::Or) {
        if (c1 && !c1->getValue()[0]) {
          v = op0;
          continue;
        }
        if (c0 && !c0->getValue()[0]) {
          v = op1;
          continue;
        }
      } else if (opc == llvm::Instruction::Xor) {
        if (c1) {
          if (c1->getValue()[0]) inv = !inv;
          v = op0;
          continue;
        }
        if (c0) {
          if (c0->getValue()[0]) inv = !inv;
          v = op1;
          continue;
        }
      }
    }
    break;
  }
  return v;
}

std::optional<BoolAtom> canonicalize_bool_atom(const llvm::Value* v, int depth = 0) {
  if (!v || depth > 8 || llvm::isa<llvm::UndefValue>(v)) return std::nullopt;

  if (v->getType()->isIntegerTy(1)) {
    bool inv = false;
    const llvm::Value* base = strip_not_i1(v, inv);
    if (!base || llvm::isa<llvm::UndefValue>(base)) return std::nullopt;

    if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(base);
        tr && !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(tr))) {
      const llvm::Value* src = strip_bit0_source(tr->getOperand(0), inv);
      if (!src || llvm::isa<llvm::UndefValue>(src)) return std::nullopt;
      if (src->getType()->isIntegerTy(1)) {
        auto inner = canonicalize_bool_atom(src, depth + 1);
        if (!inner) return std::nullopt;
        if (inv) inner->inv = !inner->inv;
        return inner;
      }
      return BoolAtom{BoolAtom::Kind::Bit0, src, inv};
    }

    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(base)) {
      const llvm::Value* op0 = ic->getOperand(0);
      const llvm::Value* op1 = ic->getOperand(1);
      if (llvm::isa<llvm::UndefValue>(op0) || llvm::isa<llvm::UndefValue>(op1)) return std::nullopt;
      auto pred = ic->getPredicate();
      const llvm::Value* lhs = op0;
      const auto* rhs_ci = llvm::dyn_cast<llvm::ConstantInt>(op1);
      if (!rhs_ci) {
        if (const auto* lhs_ci = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
          lhs = op1;
          rhs_ci = lhs_ci;
          pred = llvm::CmpInst::getSwappedPredicate(pred);
        }
      }
      if (rhs_ci) {
        if (rhs_ci->isZero()) {
          if (pred == llvm::ICmpInst::ICMP_SLT) return BoolAtom{BoolAtom::Kind::SignBit, lhs, inv};
          if (pred == llvm::ICmpInst::ICMP_SGE) return BoolAtom{BoolAtom::Kind::SignBit, lhs, !inv};
          if (pred == llvm::ICmpInst::ICMP_NE || pred == llvm::ICmpInst::ICMP_EQ) {
            const bool flip = (pred == llvm::ICmpInst::ICMP_EQ);
            if (is_bit0_mask_or_sign_lshr(lhs)) {
              if (auto inner = canonicalize_bool_atom(lhs, depth + 1)) {
                if (inv != flip) inner->inv = !inner->inv;
                return inner;
              }
            }
            if (const auto* ext = llvm::dyn_cast<llvm::CastInst>(lhs);
                ext && (llvm::isa<llvm::ZExtInst>(ext) || llvm::isa<llvm::SExtInst>(ext)) &&
                !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(ext)) &&
                ext->getOperand(0)->getType()->isIntegerTy(1)) {
              if (auto inner = canonicalize_bool_atom(ext->getOperand(0), depth + 1)) {
                if (inv != flip) inner->inv = !inner->inv;
                return inner;
              }
            }
          }
        } else if (rhs_ci->isOne() && (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE)) {
          const bool flip = (pred == llvm::ICmpInst::ICMP_NE);
          if (is_bit0_mask_or_sign_lshr(lhs)) {
            if (auto inner = canonicalize_bool_atom(lhs, depth + 1)) {
              if (inv != flip) inner->inv = !inner->inv;
              return inner;
            }
          }
          if (const auto* ze = llvm::dyn_cast<llvm::ZExtInst>(lhs);
              ze && !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(ze)) &&
              ze->getOperand(0)->getType()->isIntegerTy(1)) {
            if (auto inner = canonicalize_bool_atom(ze->getOperand(0), depth + 1)) {
              if (inv != flip) inner->inv = !inner->inv;
              return inner;
            }
          }
        }
      }
    }
    return BoolAtom{BoolAtom::Kind::I1, base, inv};
  }

  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getType()->isIntegerTy()) {
    const unsigned bw = bo->getType()->getIntegerBitWidth();
    if (bo->getOpcode() == llvm::Instruction::And) {
      const llvm::Value* other = nullptr;
      if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->isOne()) {
        other = bo->getOperand(0);
      } else if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && c0->isOne()) {
        other = bo->getOperand(1);
      }
      if (other) {
        bool inv = false;
        const llvm::Value* src = strip_bit0_source(other, inv);
        if (!src || llvm::isa<llvm::UndefValue>(src)) return std::nullopt;
        if (src->getType()->isIntegerTy(1)) {
          auto inner = canonicalize_bool_atom(src, depth + 1);
          if (!inner) return std::nullopt;
          if (inv) inner->inv = !inner->inv;
          return inner;
        }
        return BoolAtom{BoolAtom::Kind::Bit0, src, inv};
      }
    } else if (bo->getOpcode() == llvm::Instruction::LShr && bw >= 2 &&
               !llvm::canCreateUndefOrPoison(llvm::cast<llvm::Operator>(bo))) {
      if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          c1 && c1->getValue() == llvm::APInt(c1->getBitWidth(), bw - 1)) {
        const llvm::Value* src = bo->getOperand(0);
        if (!src || llvm::isa<llvm::UndefValue>(src)) return std::nullopt;
        return BoolAtom{BoolAtom::Kind::SignBit, src, false};
      }
    }
  }
  return std::nullopt;
}

std::optional<bool> match_cond_polarity(const llvm::Value* query, const llvm::Value* assumed, bool assumed_taken) {
  auto qa = canonicalize_bool_atom(query);
  auto aa = canonicalize_bool_atom(assumed);
  if (!qa || !aa) return std::nullopt;
  if (qa->kind == aa->kind && qa->base == aa->base) {
    return (qa->inv == aa->inv) ? assumed_taken : !assumed_taken;
  }
  if (qa->kind == BoolAtom::Kind::I1 && aa->kind == BoolAtom::Kind::I1) {
    if (const auto* qi = llvm::dyn_cast<llvm::ICmpInst>(qa->base)) {
      if (const auto* ai = llvm::dyn_cast<llvm::ICmpInst>(aa->base)) {
        if (llvm::isa<llvm::UndefValue>(qi->getOperand(0)) || llvm::isa<llvm::UndefValue>(qi->getOperand(1))) {
          return std::nullopt;
        }
        const auto qp = qi->getPredicate();
        const auto ap = ai->getPredicate();
        if (qi->getOperand(0) == ai->getOperand(0) && qi->getOperand(1) == ai->getOperand(1)) {
          if (qp == ap) return (qa->inv == aa->inv) ? assumed_taken : !assumed_taken;
          if (qp == llvm::CmpInst::getInversePredicate(ap))
            return (qa->inv != aa->inv) ? assumed_taken : !assumed_taken;
        } else if (qi->getOperand(0) == ai->getOperand(1) && qi->getOperand(1) == ai->getOperand(0)) {
          const auto sap = llvm::CmpInst::getSwappedPredicate(ap);
          if (qp == sap) return (qa->inv == aa->inv) ? assumed_taken : !assumed_taken;
          if (qp == llvm::CmpInst::getInversePredicate(sap)) {
            return (qa->inv != aa->inv) ? assumed_taken : !assumed_taken;
          }
        }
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

const llvm::Value* lookup_phi_incoming_for_arm(const llvm::PHINode* phi, const TargetArm& arm) {
  if (!phi || !arm.phi_bb || phi->getParent() != arm.phi_bb || !arm.phi_pred) return nullptr;
  const llvm::Value* chosen = nullptr;
  for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
    if (phi->getIncomingBlock(i) == arm.phi_pred) {
      const llvm::Value* iv = phi->getIncomingValue(i);
      if (chosen && chosen != iv) return nullptr;
      chosen = iv;
    }
  }
  return chosen;
}

struct ArmEvalCtx {
  const llvm::AllocaInst* cstack = nullptr;
  VA stack_base = 0;
  unsigned ptr_bits = 64;
  const llvm::DataLayout& dl;
  const TargetArm* arm = nullptr;
  llvm::DenseMap<const llvm::Value*, std::optional<EvalArmVal>> memo[2];
  llvm::SmallPtrSet<const llvm::Value*, 32> visiting[2];
  unsigned steps = 0;
  bool budget_hit = false;

  ArmEvalCtx(const llvm::AllocaInst* cs, VA sb, unsigned pb, const llvm::DataLayout& d, const TargetArm* a)
      : cstack(cs), stack_base(sb), ptr_bits(pb), dl(d), arm(a) {}
};

std::optional<EvalArmVal> eval_expr_under_arm(const llvm::Value* v, ArmEvalCtx& ctx, int depth, bool under_freeze);

std::optional<bool> eval_select_cond_under_arm(const llvm::Value* cond, ArmEvalCtx& ctx, int depth, bool under_freeze) {
  if (!cond || !cond->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(cond)) return std::nullopt;
  if (const auto* cci = llvm::dyn_cast<llvm::ConstantInt>(cond)) return cci->isOne();
  if (under_freeze && !llvm::isGuaranteedNotToBeUndefOrPoison(cond)) return std::nullopt;
  if (ctx.arm) {
    if (auto taken = eval_cond_under_arm(cond, *ctx.arm)) return taken;
  }
  if (auto cv = eval_expr_under_arm(cond, ctx, depth + 1, under_freeze)) {
    if (!cv->is_stack_ptr && cv->val.getBitWidth() == 1) return cv->val.isOne();
  }
  return std::nullopt;
}

std::optional<VA> resolve_probed_ptr_val(const llvm::Value* ptr, ArmEvalCtx& ctx, int depth, bool under_freeze) {
  if (!ptr || !ctx.cstack || depth > 8) return std::nullopt;
  const uint64_t ptr_mask = (ctx.ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ctx.ptr_bits) - 1u);
  llvm::APInt ap_off = ir::gep_offset_apint(ctx.dl, ptr);
  const llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(ctx.dl, ap_off, true);
  if (base == ctx.cstack) {
    return (ctx.stack_base + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask;
  }
  if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(base)) {
    auto taken = eval_select_cond_under_arm(sel->getCondition(), ctx, depth + 1, under_freeze);
    if (!taken) return std::nullopt;
    if (auto br =
            resolve_probed_ptr_val(*taken ? sel->getTrueValue() : sel->getFalseValue(), ctx, depth + 1, under_freeze)) {
      return (*br + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask;
    }
    return std::nullopt;
  }
  if (ctx.arm) {
    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(base)) {
      if (const llvm::Value* iv = lookup_phi_incoming_for_arm(phi, *ctx.arm)) {
        if (auto br = resolve_probed_ptr_val(iv, ctx, depth + 1, under_freeze)) {
          return (*br + static_cast<uint64_t>(ap_off.getSExtValue())) & ptr_mask;
        }
      }
    }
  }
  return std::nullopt;
}

unsigned scalar_intrinsic_data_args(llvm::Intrinsic::ID id) {
  switch (id) {
    case llvm::Intrinsic::ctpop:
    case llvm::Intrinsic::bswap:
    case llvm::Intrinsic::bitreverse:
    case llvm::Intrinsic::ctlz:
    case llvm::Intrinsic::cttz:
    case llvm::Intrinsic::abs:
      return 1;
    case llvm::Intrinsic::smin:
    case llvm::Intrinsic::smax:
    case llvm::Intrinsic::umin:
    case llvm::Intrinsic::umax:
      return 2;
    case llvm::Intrinsic::fshl:
    case llvm::Intrinsic::fshr:
      return 3;
    default:
      return 0;
  }
}

std::optional<EvalArmVal> eval_expr_under_arm(const llvm::Value* v, ArmEvalCtx& ctx, int depth, bool under_freeze) {
  if (!v || llvm::isa<llvm::UndefValue>(v)) return std::nullopt;
  if (depth > 32) {
    ctx.budget_hit = true;
    return std::nullopt;
  }

  const size_t mode = under_freeze ? 1u : 0u;
  if (auto mit = ctx.memo[mode].find(v); mit != ctx.memo[mode].end()) {
    return mit->second;
  }
  if (!ctx.visiting[mode].insert(v).second) {
    return std::nullopt;
  }
  if (ctx.steps >= 256) {
    ctx.budget_hit = true;
    ctx.visiting[mode].erase(v);
    return std::nullopt;
  }
  ++ctx.steps;

  auto finish = [&](std::optional<EvalArmVal> res) -> std::optional<EvalArmVal> {
    ctx.visiting[mode].erase(v);
    if (!ctx.budget_hit) {
      ctx.memo[mode][v] = res;
    }
    return res;
  };

  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    const unsigned bw = ci->getBitWidth();
    if (bw < 1 || bw > ir::kMaxFiniteEvalBits) return finish(std::nullopt);
    return finish(EvalArmVal{ci->getValue(), false});
  }

  if (const auto* pto = llvm::dyn_cast<llvm::PtrToIntOperator>(v)) {
    if (!ir::is_full_width_ptrtoint(v, ctx.dl)) return finish(std::nullopt);
    if (auto va = resolve_probed_ptr_val(pto->getPointerOperand(), ctx, 0, under_freeze)) {
      return finish(EvalArmVal{llvm::APInt(ctx.ptr_bits, *va), true});
    }
    return finish(std::nullopt);
  }

  if (ctx.arm && v->getType()->isIntegerTy() && (v->getType()->isIntegerTy(1) || is_bit0_mask_or_sign_lshr(v))) {
    const unsigned bw = v->getType()->getIntegerBitWidth();
    if (bw >= 1 && bw <= ir::kMaxFiniteEvalBits && (!under_freeze || llvm::isGuaranteedNotToBeUndefOrPoison(v))) {
      if (auto taken = eval_cond_under_arm(v, *ctx.arm)) {
        return finish(EvalArmVal{llvm::APInt(bw, *taken ? 1u : 0u), false});
      }
    }
  }

  if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    auto taken = eval_select_cond_under_arm(sel->getCondition(), ctx, depth + 1, under_freeze);
    if (!taken) return finish(std::nullopt);
    return finish(
        eval_expr_under_arm(*taken ? sel->getTrueValue() : sel->getFalseValue(), ctx, depth + 1, under_freeze));
  }

  if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
    if (!ctx.arm) return finish(std::nullopt);
    const llvm::Value* iv = lookup_phi_incoming_for_arm(phi, *ctx.arm);
    if (!iv) return finish(std::nullopt);
    return finish(eval_expr_under_arm(iv, ctx, depth + 1, under_freeze));
  }

  if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
    const bool child_under_freeze = under_freeze || !llvm::isGuaranteedNotToBeUndefOrPoison(fr->getOperand(0));
    return finish(eval_expr_under_arm(fr->getOperand(0), ctx, depth + 1, child_under_freeze));
  }

  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (!bo->getType()->isIntegerTy()) return finish(std::nullopt);
    const unsigned bw = bo->getType()->getIntegerBitWidth();
    if (bw < 1 || bw > ir::kMaxFiniteEvalBits) return finish(std::nullopt);
    auto lhs = eval_expr_under_arm(bo->getOperand(0), ctx, depth + 1, under_freeze);
    if (!lhs) return finish(std::nullopt);
    auto rhs = eval_expr_under_arm(bo->getOperand(1), ctx, depth + 1, under_freeze);
    if (!rhs) return finish(std::nullopt);
    if (lhs->val.getBitWidth() != bw || rhs->val.getBitWidth() != bw) return finish(std::nullopt);
    if (lhs->is_stack_ptr || rhs->is_stack_ptr) {
      if (bw != ctx.ptr_bits || (lhs->is_stack_ptr && rhs->is_stack_ptr)) return finish(std::nullopt);
      const auto opc = bo->getOpcode();
      const bool is_disjoint_or = opc == llvm::Instruction::Or && llvm::isa<llvm::PossiblyDisjointInst>(bo) &&
                                  llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint();
      const bool allowed = (opc == llvm::Instruction::Add) || is_disjoint_or ||
                           (opc == llvm::Instruction::Sub && lhs->is_stack_ptr && !rhs->is_stack_ptr);
      if (!allowed) return finish(std::nullopt);
      auto res = ir::eval_binary_inst(*bo, lhs->val, rhs->val);
      if (!res) return finish(std::nullopt);
      return finish(EvalArmVal{*res, true});
    }
    auto res = ir::eval_binary_inst(*bo, lhs->val, rhs->val);
    if (!res) return finish(std::nullopt);
    return finish(EvalArmVal{*res, false});
  }

  if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
    if (!ci->getDestTy()->isIntegerTy()) return finish(std::nullopt);
    const unsigned dst_bw = ci->getDestTy()->getIntegerBitWidth();
    if (dst_bw < 1 || dst_bw > ir::kMaxFiniteEvalBits) return finish(std::nullopt);
    auto src = eval_expr_under_arm(ci->getOperand(0), ctx, depth + 1, under_freeze);
    if (!src || src->is_stack_ptr) return finish(std::nullopt);
    auto res = ir::eval_cast_inst(*ci, src->val, dst_bw);
    if (!res) return finish(std::nullopt);
    return finish(EvalArmVal{*res, false});
  }

  if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
    if (!ic->getType()->isIntegerTy(1)) return finish(std::nullopt);
    auto lhs = eval_expr_under_arm(ic->getOperand(0), ctx, depth + 1, under_freeze);
    if (!lhs || lhs->is_stack_ptr) return finish(std::nullopt);
    auto rhs = eval_expr_under_arm(ic->getOperand(1), ctx, depth + 1, under_freeze);
    if (!rhs || rhs->is_stack_ptr) return finish(std::nullopt);
    if (lhs->val.getBitWidth() != rhs->val.getBitWidth()) return finish(std::nullopt);
    const bool b = ir::eval_icmp_op(ic->getPredicate(), lhs->val, rhs->val);
    return finish(EvalArmVal{llvm::APInt(1, b ? 1 : 0), false});
  }

  if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
    if (!ii->getType()->isIntegerTy()) return finish(std::nullopt);
    const unsigned dst_bw = ii->getType()->getIntegerBitWidth();
    if (dst_bw < 1 || dst_bw > ir::kMaxFiniteEvalBits) return finish(std::nullopt);
    const unsigned data_args = scalar_intrinsic_data_args(ii->getIntrinsicID());
    if (data_args == 0 || ii->arg_size() < data_args) return finish(std::nullopt);
    auto a0 = eval_expr_under_arm(ii->getArgOperand(0), ctx, depth + 1, under_freeze);
    if (!a0 || a0->is_stack_ptr) return finish(std::nullopt);
    std::optional<EvalArmVal> a1, a2;
    if (data_args >= 2) {
      a1 = eval_expr_under_arm(ii->getArgOperand(1), ctx, depth + 1, under_freeze);
      if (!a1 || a1->is_stack_ptr) return finish(std::nullopt);
    }
    if (data_args >= 3) {
      a2 = eval_expr_under_arm(ii->getArgOperand(2), ctx, depth + 1, under_freeze);
      if (!a2 || a2->is_stack_ptr) return finish(std::nullopt);
    }
    auto res = ir::eval_scalar_intrinsic(*ii, a0->val, a1 ? &a1->val : nullptr, a2 ? &a2->val : nullptr);
    if (!res || res->getBitWidth() != dst_bw) return finish(std::nullopt);
    return finish(EvalArmVal{*res, false});
  }

  return finish(std::nullopt);
}

bool decompose_target_expr(const llvm::Value* target_expr, const llvm::DataLayout& dl, unsigned ptr_bits,
                           std::vector<TargetArm>& out_arms, const llvm::DominatorTree* caller_dt = nullptr) {
  out_arms.clear();
  if (!target_expr || !target_expr->getType()->isIntegerTy()) return false;

  std::unique_ptr<llvm::DominatorTree> owned_dt;
  const llvm::DominatorTree* dt = caller_dt;
  auto get_dt = [&](const llvm::BasicBlock* bb) -> const llvm::DominatorTree* {
    if (dt) return dt;
    if (!bb) return nullptr;
    const llvm::Function* fn = bb->getParent();
    if (!fn || fn->isDeclaration() || fn->empty()) return nullptr;
    owned_dt = std::make_unique<llvm::DominatorTree>(*const_cast<llvm::Function*>(fn));
    dt = owned_dt.get();
    return dt;
  };

  std::vector<const llvm::Value*> conds;
  const llvm::BasicBlock* phi_bb = nullptr;
  std::vector<const llvm::BasicBlock*> phi_preds;
  llvm::DenseSet<const llvm::Value*> succeeded;
  std::vector<const llvm::Value*> succeeded_log;
  llvm::DenseSet<const llvm::Value*> in_stack;
  unsigned visit_steps = 0;
  unsigned step_limit = 256;
  unsigned spec_rollback_steps = 0;

  auto matches_existing_cond = [&](const llvm::Value* atom_v) -> bool {
    if (!atom_v || llvm::isa<llvm::UndefValue>(atom_v)) return false;
    for (const llvm::Value* existing : conds) {
      if (match_cond_polarity(atom_v, existing, true).has_value()) {
        return true;
      }
    }
    return false;
  };

  auto try_add_cond = [&](const llvm::Value* atom_v) -> bool {
    if (!atom_v || llvm::isa<llvm::UndefValue>(atom_v) || cond_cone_has_undef_or_poison(atom_v)) return false;
    if (!canonicalize_bool_atom(atom_v).has_value()) return false;
    if (matches_existing_cond(atom_v)) return true;
    if (conds.size() >= 4) return false;
    conds.push_back(atom_v);
    return true;
  };

  auto collect_arm_splits = [&](auto& self, const llvm::Value* v, int depth) -> bool {
    if (!v || depth > 24 || llvm::isa<llvm::UndefValue>(v)) return false;
    if (succeeded.contains(v)) return true;
    if (in_stack.contains(v) || visit_steps >= step_limit) return false;
    ++visit_steps;
    in_stack.insert(v);

    auto commit = [&](bool ok) -> bool {
      in_stack.erase(v);
      if (ok && succeeded.insert(v).second) {
        succeeded_log.push_back(v);
      }
      return ok;
    };

    const bool is_bool_candidate = v->getType()->isIntegerTy(1) || is_bit0_mask_or_sign_lshr(v);
    if (is_bool_candidate && matches_existing_cond(v)) {
      return commit(true);
    }

    auto try_descend_or_atom = [&](auto&& descend) -> bool {
      if (!is_bool_candidate) return descend();
      if (spec_rollback_steps >= 128) {
        return try_add_cond(v);
      }
      const size_t saved_conds = conds.size();
      const llvm::BasicBlock* saved_phi_bb = phi_bb;
      const size_t saved_phi_preds = phi_preds.size();
      const size_t saved_succ_log = succeeded_log.size();
      const unsigned saved_steps = visit_steps;
      const unsigned saved_limit = step_limit;
      const unsigned spec_cap = std::min<unsigned>(48u, 128u - spec_rollback_steps);
      step_limit = std::min<unsigned>(saved_limit, saved_steps + spec_cap);
      const bool ok = descend();
      step_limit = saved_limit;
      if (ok) return true;
      spec_rollback_steps += (visit_steps - saved_steps);
      visit_steps = saved_steps;
      conds.resize(saved_conds);
      phi_bb = saved_phi_bb;
      phi_preds.resize(saved_phi_preds);
      while (succeeded_log.size() > saved_succ_log) {
        succeeded.erase(succeeded_log.back());
        succeeded_log.pop_back();
      }
      return try_add_cond(v);
    };

    if (llvm::isa<llvm::ConstantInt>(v)) return commit(true);

    if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      const llvm::Value* cond = sel->getCondition();
      if (!cond || !cond->getType()->isIntegerTy(1) || llvm::isa<llvm::UndefValue>(cond)) return commit(false);
      if (const auto* cci = llvm::dyn_cast<llvm::ConstantInt>(cond)) {
        return commit(self(self, cci->isOne() ? sel->getTrueValue() : sel->getFalseValue(), depth + 1));
      }
      return commit(try_descend_or_atom([&]() {
        return self(self, cond, depth + 1) && self(self, sel->getTrueValue(), depth + 1) &&
               self(self, sel->getFalseValue(), depth + 1);
      }));
    }

    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      const unsigned n_inc = phi->getNumIncomingValues();
      if (n_inc == 0) return commit(false);
      const llvm::BasicBlock* bb = phi->getParent();
      if (phi_bb && bb != phi_bb) {
        return commit(is_bool_candidate && try_add_cond(v));
      }
      if (!phi_bb) {
        const llvm::DominatorTree* cur_dt = get_dt(bb);
        if (!cur_dt || !karyo::is_lockstep_safe_block(bb, *cur_dt)) {
          return commit(is_bool_candidate && try_add_cond(v));
        }
      }
      return commit(try_descend_or_atom([&]() -> bool {
        std::vector<const llvm::BasicBlock*> pred_order;
        std::unordered_map<const llvm::BasicBlock*, const llvm::Value*> pred_vals;
        for (unsigned i = 0; i < n_inc; ++i) {
          const llvm::BasicBlock* pred = phi->getIncomingBlock(i);
          const llvm::Value* iv = phi->getIncomingValue(i);
          if (!pred || !iv) return false;
          auto [it, ins] = pred_vals.emplace(pred, iv);
          if (ins) {
            pred_order.push_back(pred);
          } else if (it->second != iv) {
            return false;
          }
        }
        if (pred_order.size() > kMaxDecompArms) return false;
        if (!phi_bb) {
          phi_bb = phi->getParent();
          phi_preds = pred_order;
        } else {
          if (pred_order.size() != phi_preds.size()) return false;
          for (const llvm::BasicBlock* p : phi_preds) {
            if (!pred_vals.contains(p)) return false;
          }
        }
        for (const llvm::BasicBlock* p : pred_order) {
          if (!self(self, pred_vals.at(p), depth + 1)) return false;
        }
        return true;
      }));
    }

    if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      if (fr->getType()->isIntegerTy(1) && !llvm::isGuaranteedNotToBeUndefOrPoison(fr->getOperand(0))) {
        return commit(try_add_cond(fr));
      }
      return commit(try_descend_or_atom([&]() { return self(self, fr->getOperand(0), depth + 1); }));
    }

    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      return commit(try_descend_or_atom(
          [&]() { return self(self, bo->getOperand(0), depth + 1) && self(self, bo->getOperand(1), depth + 1); }));
    }

    if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      return commit(try_descend_or_atom([&]() { return self(self, ci->getOperand(0), depth + 1); }));
    }

    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      return commit(try_descend_or_atom(
          [&]() { return self(self, ic->getOperand(0), depth + 1) && self(self, ic->getOperand(1), depth + 1); }));
    }

    if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      const unsigned data_args = scalar_intrinsic_data_args(ii->getIntrinsicID());
      if (data_args == 0 || ii->arg_size() < data_args) {
        return commit(is_bool_candidate && try_add_cond(v));
      }
      return commit(try_descend_or_atom([&]() {
        for (unsigned i = 0; i < data_args; ++i) {
          if (!self(self, ii->getArgOperand(i), depth + 1)) return false;
        }
        return true;
      }));
    }

    return commit(is_bool_candidate && try_add_cond(v));
  };

  if (!collect_arm_splits(collect_arm_splits, target_expr, 0)) return false;

  const size_t n_conds = conds.size();
  const size_t phi_arm_count = phi_bb ? phi_preds.size() : 1u;
  if (phi_arm_count == 0 || n_conds > 4) return false;
  if (phi_arm_count * (size_t{1} << n_conds) > kMaxDecompArms) return false;

  for (size_t pi = 0; pi < phi_arm_count; ++pi) {
    for (size_t mask = 0; mask < (size_t{1} << n_conds); ++mask) {
      TargetArm arm;
      if (phi_bb) {
        arm.phi_bb = phi_bb;
        arm.phi_pred = phi_preds[pi];
      }
      arm.conds.reserve(n_conds);
      for (size_t ci = 0; ci < n_conds; ++ci) {
        arm.conds.emplace_back(conds[ci], ((mask >> ci) & 1u) != 0);
      }
      ArmEvalCtx ctx{nullptr, 0, ptr_bits, dl, &arm};
      auto res = eval_expr_under_arm(target_expr, ctx, /*depth=*/0, /*under_freeze=*/false);
      if (!res || res->is_stack_ptr || res->val.getBitWidth() > 64) {
        out_arms.clear();
        return false;
      }
      arm.val = res->val;
      out_arms.push_back(std::move(arm));
    }
  }
  return !out_arms.empty();
}

bool collect_exec_finite_targets(llvm::Value* target_expr, const llvm::DataLayout& dl, unsigned ptr_bits,
                                 const OverlayMap& overlay, const std::vector<std::pair<VA, VA>>& exec_ranges,
                                 VA sentinel_va, const std::unordered_map<VA, IATImportBinding>& synth_imports,
                                 std::vector<VA>& out_vas, const llvm::DominatorTree* caller_dt = nullptr) {
  std::vector<VA> raw;
  FiniteDomainOptions fd_opts;
  fd_opts.strict_01 = true;
  fd_opts.max_leaves = 14;
  fd_opts.max_targets = 64;
  fd_opts.reject_undef_poison_freeze = true;
  fd_opts.dt = caller_dt;
  FiniteTargets ft = collect_finite_targets(target_expr, fd_opts);
  if (ft.is_proven()) {
    raw.reserve(ft.values.size());
    for (const llvm::APInt& ap : ft.values) {
      if (ap.getActiveBits() > 64) return false;
      raw.push_back(static_cast<VA>(ap.getZExtValue()));
    }
  } else {
    std::vector<TargetArm> arms;
    if (!decompose_target_expr(target_expr, dl, ptr_bits, arms, caller_dt) || arms.empty()) return false;
    const uint64_t ptr_mask = (ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ptr_bits) - 1u);
    raw.reserve(arms.size());
    for (const TargetArm& arm : arms) {
      if (arm.val.getBitWidth() > 64) return false;
      raw.push_back(static_cast<VA>(arm.val.getZExtValue()) & ptr_mask);
    }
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

    // Recover constant RSP (and opt-in constant GPRs via `recover_regs` / shadow-stack slots)
    // from `"karyo.rsp"` / `"karyo.regs"` operand bundles and reaching stack stores: first from
    // caller-supplied `resume_module` (if it retains internal site bundles), then via a fast
    // coalesced clone pass on `last_raw_lift_`.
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
    if ((env_->opts().indirect.recover_rsp_on_resume || !gpr_probe_sids.empty() || want_mem_recovery) &&
        resume_opts.resume_module && !pending_rsp_sids.empty()) {
      for (const llvm::Function& cfn : resume_opts.resume_module->module()) {
        if (!cfn.isDeclaration()) {
          probe_site_state_from_func(cfn, pending_rsp_sids, last_bname_to_site_id_,
                                     gpr_probe_sids.empty() ? nullptr : &gpr_probe_sids, &planned_targets_by_sid);
        }
      }
    }
    recover_constant_state_for_sites(pending_rsp_sids, gpr_probe_sids, pruned_any, &planned_targets_by_sid);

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

  bool has_mem_key_exprs() const {
    const auto& nk = env_->opts().node_key;
    if (has_mem_state_expr(nk.vpc_expr)) return true;
    for (const auto& ke : nk.key_exprs) {
      if (has_mem_state_expr(ke)) return true;
    }
    return false;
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

  void probe_site_state_from_func(
      const llvm::Function& cfn, const std::unordered_set<uint64_t>& probe_sids,
      const std::unordered_map<std::string, uint64_t>& bname_to_sid,
      const std::unordered_set<uint64_t>* gpr_probe_sids = nullptr,
      const std::unordered_map<uint64_t, std::vector<VA>>* planned_targets_by_sid = nullptr) {
    if (probe_sids.empty() || cfn.empty()) return;

    const llvm::DataLayout& cdl = cfn.getParent()->getDataLayout();
    const llvm::AllocaInst* cstack = nullptr;
    const int sidx = env_->stack_alloca_idx();
    const bool has_stack_arena = (sidx >= 0 && static_cast<size_t>(sidx) < env_->arenas().size());
    const std::string stk_name = has_stack_arena
                                     ? (env_->arenas()[static_cast<size_t>(sidx)].name.empty()
                                            ? ("karyo_arena_" + std::to_string(sidx))
                                            : sanitize_ident(env_->arenas()[static_cast<size_t>(sidx)].name))
                                     : std::string();
    VA cstack_base = has_stack_arena ? env_->arenas()[static_cast<size_t>(sidx)].base_va : env_->opts().stack_base;
    uint64_t cstack_size = has_stack_arena ? env_->arenas()[static_cast<size_t>(sidx)].size : 0;

    auto find_entry_alloca = [&](llvm::StringRef name) -> const llvm::AllocaInst* {
      if (name.empty()) return nullptr;
      for (const llvm::Instruction& I : cfn.getEntryBlock()) {
        if (const auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == name) {
          return ai;
        }
      }
      return nullptr;
    };

    const llvm::MDNode* local_frame_md = cfn.getMetadata(intrinsics::kMdLocalFrame);
    if (!local_frame_md) {
      if (const auto* nmd = cfn.getParent()->getNamedMetadata(intrinsics::kMdLocalFrame);
          nmd && nmd->getNumOperands() > 0) {
        local_frame_md = nmd->getOperand(0);
      }
    }
    if (local_frame_md && local_frame_md->getNumOperands() >= 5) {
      const llvm::MDNode* md = local_frame_md;
      auto get_u64 = [](const llvm::MDOperand& op, uint64_t& out) -> bool {
        if (const auto* cam = llvm::dyn_cast_or_null<llvm::ConstantAsMetadata>(op.get())) {
          if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue()); ci && ci->getBitWidth() <= 64) {
            out = ci->getZExtValue();
            return true;
          }
        }
        return false;
      };
      VA md_stack_base = 0, md_stack_top = 0, frame_lo = 0, frame_hi = 0;
      const auto* name_mds = llvm::dyn_cast_or_null<llvm::MDString>(md->getOperand(4).get());
      if (name_mds && get_u64(md->getOperand(0), md_stack_base) && get_u64(md->getOperand(1), md_stack_top) &&
          get_u64(md->getOperand(2), frame_lo) && get_u64(md->getOperand(3), frame_hi) &&
          md_stack_base == env_->opts().stack_base && md_stack_top == env_->opts().stack_top &&
          md_stack_base < md_stack_top && frame_hi > frame_lo) {
        const uint64_t expected_sz = frame_hi - frame_lo;
        auto try_match = [&](llvm::StringRef cand) -> const llvm::AllocaInst* {
          const llvm::AllocaInst* ai = find_entry_alloca(cand);
          if (!ai || !ai->isStaticAlloca()) return nullptr;
          llvm::TypeSize tsz = cdl.getTypeAllocSize(ai->getAllocatedType());
          if (!tsz.isScalable() && tsz.getFixedValue() == expected_sz) return ai;
          return nullptr;
        };
        const llvm::StringRef alloca_name = name_mds->getString();
        const llvm::AllocaInst* frame_ai = nullptr;
        if (!alloca_name.empty()) {
          frame_ai = try_match(alloca_name);
        } else {
          frame_ai = try_match("karyo_cstack_frame");
          if (!frame_ai && !stk_name.empty()) frame_ai = try_match(stk_name);
        }
        if (frame_ai) {
          cstack = frame_ai;
          cstack_base = frame_lo;
          cstack_size = expected_sz;
        }
      }
    }
    if (!cstack && !stk_name.empty()) {
      cstack = find_entry_alloca(stk_name);
      if (cstack && cstack_size == 0) {
        llvm::TypeSize tsz = cdl.getTypeAllocSize(cstack->getAllocatedType());
        if (!tsz.isScalable()) cstack_size = tsz.getFixedValue();
      }
    }
    const uint32_t sp_off = env_->layout().sp_off();
    const uint32_t pb = env_->ptr_bytes();
    const unsigned ptr_bits = env_->ptr_bits();

    struct ProbedVal {
      bool valid = true;
      std::optional<std::pair<VA, bool>> val;
      uint32_t seen_count = 0;
    };
    struct ProbedMem {
      bool initialized = false;
      uint32_t seen_count = 0;
      std::map<int64_t, uint8_t> bytes;
    };
    std::unordered_map<uint64_t, uint32_t> site_instance_count;
    std::unordered_map<uint64_t, ProbedVal> probed_rsp;
    std::map<std::pair<uint64_t, uint32_t>, ProbedVal> probed_regs;
    std::unordered_map<uint64_t, bool> site_decomp_ok;
    std::map<std::pair<uint64_t, VA>, uint32_t> target_arm_count;
    std::map<std::tuple<uint64_t, VA, uint32_t>, ProbedVal> probed_case_regs;
    std::unordered_map<uint64_t, ProbedMem> probed_mem;
    const uint64_t ptr_mask = (ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ptr_bits) - 1u);

    auto resolve_call_sid = [&](const llvm::CallInst* call) -> uint64_t {
      uint64_t sid = get_jump_indirect_site_id(call);
      if (sid == 0) {
        const std::string bn = get_site_md_bname(call);
        if (auto it = bname_to_sid.find(bn); it != bname_to_sid.end()) {
          sid = it->second;
        }
      }
      return sid;
    };

    auto eval_bundle_reg = [&](const llvm::Value* v, const TargetArm* arm) -> std::optional<std::pair<VA, bool>> {
      if (!v) return std::nullopt;
      ArmEvalCtx aeval{cstack, cstack_base, ptr_bits, cdl, arm};
      auto res = eval_expr_under_arm(v, aeval, /*depth=*/0, /*under_freeze=*/false);
      if (!res) return std::nullopt;
      const unsigned bw = res->val.getBitWidth();
      if (bw == 0 || bw > 64) return std::nullopt;
      const VA va = static_cast<VA>(res->val.getZExtValue()) & ptr_mask;
      if (res->is_stack_ptr && (bw != ptr_bits || !env_->is_local_stack_va(va))) {
        return std::nullopt;
      }
      return std::make_pair(va, res->is_stack_ptr);
    };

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

    std::optional<llvm::DominatorTree> cfn_dt;
    for (const llvm::BasicBlock& cbb : cfn) {
      for (const llvm::Instruction& I : cbb) {
        const auto* call = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!call) continue;

        const uint64_t sid = resolve_call_sid(call);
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
              record_probed(entry, eval_bundle_reg(rsp_bundle->Inputs[0].get(), nullptr));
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
              record_probed(entry, eval_bundle_reg(regs_bundle->Inputs[idx + 1].get(), nullptr));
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
            if (target_expr && !cfn_dt.has_value()) {
              cfn_dt.emplace(const_cast<llvm::Function&>(cfn));
            }
            if (!target_expr || !decompose_target_expr(target_expr, cdl, ptr_bits, arms, &*cfn_dt) || arms.empty()) {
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
                    record_probed(r_entry, eval_bundle_reg(rsp_bundle->Inputs[0].get(), &arm));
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
                    record_probed(c_entry, eval_bundle_reg(regs_bundle->Inputs[idx + 1].get(), &arm));
                  }
                }
              }
            }
          }
        }
      }
    }

    const bool probe_cstack_mem =
        (cstack != nullptr) && ((gpr_probe_sids != nullptr && !gpr_probe_sids->empty()) || has_mem_key_exprs());
    if (probe_cstack_mem && !site_instance_count.empty()) {
      bool cstack_escaped = false;
      {
        llvm::SmallVector<const llvm::Value*, 32> ptr_wl{cstack};
        llvm::DenseSet<const llvm::Value*> ptr_seen{cstack};
        while (!ptr_wl.empty() && !cstack_escaped) {
          const llvm::Value* p = ptr_wl.pop_back_val();
          for (const llvm::User* u : p->users()) {
            if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(u)) {
              if (gep->getPointerOperand() != p || ptr_seen.size() >= 2048) {
                cstack_escaped = true;
                break;
              }
              if (ptr_seen.insert(u).second) ptr_wl.push_back(u);
            } else if (llvm::isa<llvm::BitCastOperator>(u) || llvm::isa<llvm::AddrSpaceCastOperator>(u)) {
              if (ptr_seen.size() >= 2048) {
                cstack_escaped = true;
                break;
              }
              if (ptr_seen.insert(u).second) ptr_wl.push_back(u);
            } else if (llvm::isa<llvm::LoadInst>(u) || llvm::isa<llvm::LifetimeIntrinsic>(u) ||
                       llvm::isa<llvm::DbgInfoIntrinsic>(u) || llvm::isa<llvm::CmpInst>(u)) {
              continue;
            } else if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(u)) {
              if (si->getPointerOperand() != p || si->getValueOperand() == p) {
                cstack_escaped = true;
                break;
              }
            } else if (const auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
              if (msi->getRawDest() != p) {
                cstack_escaped = true;
                break;
              }
            } else if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(u)) {
              llvm::SmallVector<const llvm::Value*, 32> int_wl{pti};
              llvm::DenseSet<const llvm::Value*> int_seen{pti};
              while (!int_wl.empty() && !cstack_escaped) {
                const llvm::Value* iv = int_wl.pop_back_val();
                for (const llvm::Use& use : iv->uses()) {
                  const llvm::User* iu = use.getUser();
                  if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(iu)) {
                    const llvm::Function* cal = cb->getCalledFunction();
                    if (cal && cal->getName() == intrinsics::kJumpIndirect && cb->isBundleOperand(&use)) {
                      const llvm::StringRef tag = cb->getOperandBundleForOperand(use.getOperandNo()).getTagName();
                      if (tag == intrinsics::kBundleSiteRet || tag == intrinsics::kBundleSiteRsp ||
                          tag == intrinsics::kBundleSiteRegs) {
                        continue;
                      }
                    }
                    cstack_escaped = true;
                    break;
                  }
                  if (llvm::isa<llvm::ICmpInst>(iu)) {
                    continue;
                  }
                  if (llvm::isa<llvm::IntToPtrInst>(iu)) {
                    cstack_escaped = true;
                    break;
                  }
                  if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(iu)) {
                    if (ce->getOpcode() == llvm::Instruction::IntToPtr || int_seen.size() >= 256) {
                      cstack_escaped = true;
                      break;
                    }
                    if (int_seen.insert(iu).second) int_wl.push_back(iu);
                  } else if (llvm::isa<llvm::BinaryOperator>(iu) || llvm::isa<llvm::CastInst>(iu) ||
                             llvm::isa<llvm::SelectInst>(iu) || llvm::isa<llvm::PHINode>(iu) ||
                             llvm::isa<llvm::FreezeInst>(iu)) {
                    if (int_seen.size() >= 256) {
                      cstack_escaped = true;
                      break;
                    }
                    if (int_seen.insert(iu).second) int_wl.push_back(iu);
                  } else {
                    cstack_escaped = true;
                    break;
                  }
                }
              }
            } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(u)) {
              const llvm::Function* cal = cb->getCalledFunction();
              if (!cal ||
                  (cal->getName() != intrinsics::kSymKeepArena && cal->getName() != intrinsics::kSymKeepCloneArena &&
                   cal->getName() != intrinsics::kClobberRange)) {
                cstack_escaped = true;
                break;
              }
            } else {
              cstack_escaped = true;
              break;
            }
          }
        }
      }

      using ByteMap = std::map<int64_t, uint8_t>;
      auto erase_bmap_range = [](ByteMap& bm, int64_t lo, uint64_t len) {
        if (len == 0) return;
        if (lo < 0) {
          bm.clear();
          return;
        }
        auto it = bm.lower_bound(lo);
        if (static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - lo) < len) {
          bm.erase(it, bm.end());
          return;
        }
        const int64_t hi = lo + static_cast<int64_t>(len);
        bm.erase(it, bm.lower_bound(hi));
      };
      auto resolve_cstack_const_off = [&](const llvm::Value* ptr, int64_t& out_off) -> bool {
        if (!ptr) return false;
        llvm::APInt ap = ir::gep_offset_apint(cdl, ptr);
        const llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(cdl, ap, /*AllowNonInbounds=*/true);
        if (base != cstack || !ap.isSignedIntN(64)) return false;
        out_off = ap.getSExtValue();
        return true;
      };
      auto is_other_static_alloca = [&](const llvm::Value* ptr) -> bool {
        if (!ptr) return false;
        const llvm::Value* base = llvm::getUnderlyingObject(ptr, 32);
        const auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(base);
        return ai != nullptr && ai->isStaticAlloca() && ai != cstack;
      };

      llvm::ReversePostOrderTraversal<const llvm::Function*> rpot(&cfn);
      llvm::DenseMap<const llvm::BasicBlock*, ByteMap> exit_bytes;
      llvm::DenseSet<const llvm::BasicBlock*> visited;

      for (const llvm::BasicBlock* cbb_ptr : rpot) {
        const llvm::BasicBlock& cbb = *cbb_ptr;
        const bool is_entry_bb = (&cbb == &cfn.getEntryBlock());
        ByteMap bmap;

        if (!is_entry_bb) {
          llvm::SmallVector<const llvm::BasicBlock*, 8> preds;
          for (const llvm::BasicBlock* p : llvm::predecessors(&cbb)) {
            preds.push_back(p);
          }
          std::sort(preds.begin(), preds.end());
          preds.erase(std::unique(preds.begin(), preds.end()), preds.end());

          if (preds.size() == 1 && visited.contains(preds[0])) {
            bmap = exit_bytes[preds[0]];
          } else if (preds.size() > 1 && preds.size() <= 16) {
            bool all_visited = true;
            for (const llvm::BasicBlock* p : preds) {
              if (!visited.contains(p)) {
                all_visited = false;
                break;
              }
            }
            if (all_visited) {
              const ByteMap& first = exit_bytes[preds[0]];
              for (const auto& [off, byte_val] : first) {
                bool all_match = true;
                for (size_t pi = 1; pi < preds.size(); ++pi) {
                  const ByteMap& pm = exit_bytes[preds[pi]];
                  auto it = pm.find(off);
                  if (it == pm.end() || it->second != byte_val) {
                    all_match = false;
                    break;
                  }
                }
                if (all_match) {
                  bmap.emplace(off, byte_val);
                }
              }
            }
          }
        }

        auto is_padding_free_zero_ty = [](const llvm::Type* ty, auto& self, unsigned depth) -> bool {
          if (!ty || depth > 8) return false;
          if (const auto* it = llvm::dyn_cast<llvm::IntegerType>(ty)) {
            return it->getBitWidth() > 0 && (it->getBitWidth() % 8) == 0;
          }
          if (const auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
            const auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType());
            return et && et->getBitWidth() > 0 && (et->getBitWidth() % 8) == 0;
          }
          if (const auto* at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
            return self(at->getElementType(), self, depth + 1);
          }
          return false;
        };

        auto is_provably_disjoint_from_cstack = [&](const llvm::Value* ptr,
                                                    std::optional<uint64_t> access_bytes) -> bool {
          if (!ptr || !ptr->getType()->isPointerTy()) return false;
          if (is_other_static_alloca(ptr)) return true;
          if (llvm::isa<llvm::GlobalVariable>(llvm::getUnderlyingObject(ptr, 32))) return true;
          if (access_bytes && *access_bytes > 0 && cstack_size > 0 &&
              cstack_base <= std::numeric_limits<VA>::max() - cstack_size) {
            if (auto opt_va = ir::extract_const_target_va(ptr, cdl, env_->arch())) {
              const VA sva = *opt_va;
              const uint64_t w = *access_bytes;
              if (sva <= std::numeric_limits<VA>::max() - w &&
                  (sva + w <= cstack_base || sva >= cstack_base + cstack_size)) {
                return true;
              }
            }
          }
          return false;
        };

        auto ptr_may_alias_cstack = [&](const llvm::Value* ptr, std::optional<uint64_t> access_bytes) -> bool {
          if (!ptr || !ptr->getType()->isPointerTy()) return false;
          if (llvm::getUnderlyingObject(ptr, 32) == cstack) return true;
          if (is_provably_disjoint_from_cstack(ptr, access_bytes)) return false;
          return cstack_escaped || ptr->getType()->getPointerAddressSpace() == kTargetAS;
        };

        for (const llvm::Instruction& I : cbb) {
          if (const auto* call = llvm::dyn_cast<llvm::CallInst>(&I)) {
            const uint64_t sid = resolve_call_sid(call);
            if (sid != 0 && probe_sids.contains(sid)) {
              ProbedMem& pm = probed_mem[sid];
              if (!pm.initialized) {
                pm.bytes = bmap;
                pm.initialized = true;
                pm.seen_count = 1;
              } else {
                for (auto it = pm.bytes.begin(); it != pm.bytes.end();) {
                  auto bit = bmap.find(it->first);
                  if (bit == bmap.end() || bit->second != it->second) {
                    it = pm.bytes.erase(it);
                  } else {
                    ++it;
                  }
                }
                ++pm.seen_count;
              }
            }
          }

          if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
            const llvm::Value* ptr = si->getPointerOperand();
            const llvm::Value* val = si->getValueOperand();
            const llvm::TypeSize tsz = cdl.getTypeStoreSize(val->getType());
            const std::optional<uint64_t> acc_w = (!tsz.isScalable() && tsz.getFixedValue() > 0)
                                                      ? std::optional<uint64_t>(tsz.getFixedValue())
                                                      : std::nullopt;
            int64_t off = 0;
            if (resolve_cstack_const_off(ptr, off)) {
              if (acc_w && off >= 0) {
                const uint64_t w = *acc_w;
                if (!si->isVolatile() && !si->isAtomic() && cdl.isLittleEndian() && w <= 16) {
                  const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(val);
                  const bool is_zero_store = (ci && ci->isZero()) || llvm::isa<llvm::ConstantAggregateZero>(val);
                  if (is_entry_bb && is_zero_store) {
                    // Entry-block zero stores may originate from InstCombine lowering a synthetic
                    // entry zero-memset; erase rather than fabricating concrete zeros for unwritten slots.
                    erase_bmap_range(bmap, off, w);
                  } else if (ci && ci->getBitWidth() == w * 8) {
                    const llvm::APInt& apv = ci->getValue();
                    for (uint64_t k = 0; k < w; ++k) {
                      if (off <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(k)) {
                        bmap[off + static_cast<int64_t>(k)] =
                            static_cast<uint8_t>(apv.extractBitsAsZExtValue(8, static_cast<unsigned>(k * 8)));
                      }
                    }
                  } else if (llvm::isa<llvm::ConstantAggregateZero>(val) &&
                             is_padding_free_zero_ty(val->getType(), is_padding_free_zero_ty, 0)) {
                    for (uint64_t k = 0; k < w; ++k) {
                      if (off <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(k)) {
                        bmap[off + static_cast<int64_t>(k)] = 0;
                      }
                    }
                  } else {
                    erase_bmap_range(bmap, off, w);
                  }
                } else if (!si->isVolatile() && !si->isAtomic()) {
                  erase_bmap_range(bmap, off, w);
                } else {
                  bmap.clear();
                }
              } else {
                bmap.clear();
              }
            } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(ptr->stripPointerCasts())) {
              int64_t off_t = 0, off_f = 0;
              if (!si->isVolatile() && !si->isAtomic() && acc_w &&
                  resolve_cstack_const_off(sel->getTrueValue(), off_t) &&
                  resolve_cstack_const_off(sel->getFalseValue(), off_f)) {
                erase_bmap_range(bmap, off_t, *acc_w);
                erase_bmap_range(bmap, off_f, *acc_w);
              } else if (ptr_may_alias_cstack(sel->getTrueValue(), acc_w) ||
                         ptr_may_alias_cstack(sel->getFalseValue(), acc_w)) {
                bmap.clear();
              }
            } else if (ptr_may_alias_cstack(ptr, acc_w)) {
              bmap.clear();
            }
          } else if (const auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&I)) {
            const llvm::Value* dest = msi->getRawDest();
            const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
            const bool has_const_len = (len_ci && len_ci->getBitWidth() <= 64);
            const uint64_t len = has_const_len ? len_ci->getZExtValue() : 0;
            const std::optional<uint64_t> acc_w = has_const_len ? std::optional<uint64_t>(len) : std::nullopt;
            int64_t off = 0;
            if (resolve_cstack_const_off(dest, off)) {
              if (is_entry_bb) {
                if (has_const_len) {
                  erase_bmap_range(bmap, off, len);
                } else {
                  bmap.clear();
                }
              } else if (!msi->isVolatile() && has_const_len && len <= 256 && off >= 0) {
                if (const auto* val_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue());
                    val_ci && val_ci->getBitWidth() == 8) {
                  const uint8_t fill = static_cast<uint8_t>(val_ci->getZExtValue());
                  for (uint64_t k = 0; k < len; ++k) {
                    if (off <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(k)) {
                      bmap[off + static_cast<int64_t>(k)] = fill;
                    }
                  }
                } else {
                  erase_bmap_range(bmap, off, len);
                }
              } else if (!msi->isVolatile() && has_const_len) {
                erase_bmap_range(bmap, off, len);
              } else {
                bmap.clear();
              }
            } else if (ptr_may_alias_cstack(dest, acc_w)) {
              bmap.clear();
            }
          } else if (const auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(&I)) {
            const llvm::Value* dest = mti->getRawDest();
            const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(mti->getLength());
            const bool has_const_len = (len_ci && len_ci->getBitWidth() <= 64);
            const std::optional<uint64_t> acc_w =
                has_const_len ? std::optional<uint64_t>(len_ci->getZExtValue()) : std::nullopt;
            int64_t off = 0;
            if (resolve_cstack_const_off(dest, off)) {
              if (has_const_len && !mti->isVolatile()) {
                erase_bmap_range(bmap, off, len_ci->getZExtValue());
              } else {
                bmap.clear();
              }
            } else if (ptr_may_alias_cstack(dest, acc_w)) {
              bmap.clear();
            }
          } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
            const llvm::Value* ptr = rmw->getPointerOperand();
            const llvm::TypeSize tsz = cdl.getTypeStoreSize(rmw->getValOperand()->getType());
            const std::optional<uint64_t> acc_w = (!tsz.isScalable() && tsz.getFixedValue() > 0)
                                                      ? std::optional<uint64_t>(tsz.getFixedValue())
                                                      : std::nullopt;
            if (ptr_may_alias_cstack(ptr, acc_w)) {
              bmap.clear();
            }
          } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
            const llvm::Value* ptr = cx->getPointerOperand();
            const llvm::TypeSize tsz = cdl.getTypeStoreSize(cx->getNewValOperand()->getType());
            const std::optional<uint64_t> acc_w = (!tsz.isScalable() && tsz.getFixedValue() > 0)
                                                      ? std::optional<uint64_t>(tsz.getFixedValue())
                                                      : std::nullopt;
            if (ptr_may_alias_cstack(ptr, acc_w)) {
              bmap.clear();
            }
          } else if (llvm::isa<llvm::FenceInst>(&I)) {
            if (cstack_escaped) bmap.clear();
          } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
            if (llvm::isa<llvm::DbgInfoIntrinsic>(cb)) {
              continue;
            }
            if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
                ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                       ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end)) {
              if (ii->arg_size() >= 2) {
                const llvm::Value* ptr = ii->getArgOperand(1);
                const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(0));
                int64_t off = 0;
                if (resolve_cstack_const_off(ptr, off)) {
                  if (len_ci && len_ci->getBitWidth() <= 64 && !len_ci->isNegative()) {
                    erase_bmap_range(bmap, off, len_ci->getZExtValue());
                  } else {
                    bmap.clear();
                  }
                } else if (llvm::getUnderlyingObject(ptr, 32) == cstack) {
                  bmap.clear();
                }
              } else {
                bmap.clear();
              }
              continue;
            }
            const llvm::Function* cal = cb->getCalledFunction();
            if (cal && cal->getName() == intrinsics::kClobberRange) {
              if (cb->arg_size() >= 2) {
                const llvm::Value* ptr = cb->getArgOperand(0);
                const auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(cb->getArgOperand(1));
                const bool has_const_len = (len_ci && len_ci->getBitWidth() <= 64 && !len_ci->isNegative());
                const std::optional<uint64_t> acc_w =
                    has_const_len ? std::optional<uint64_t>(len_ci->getZExtValue()) : std::nullopt;
                int64_t off = 0;
                if (resolve_cstack_const_off(ptr, off)) {
                  if (has_const_len && len_ci->getZExtValue() <= 4096) {
                    erase_bmap_range(bmap, off, len_ci->getZExtValue());
                  } else {
                    bmap.clear();
                  }
                } else if (ptr_may_alias_cstack(ptr, acc_w)) {
                  bmap.clear();
                }
              } else {
                bmap.clear();
              }
              continue;
            }
            if (cal &&
                (cal->getName() == intrinsics::kJumpIndirect || cal->getName() == intrinsics::kEntryReg ||
                 cal->getName() == intrinsics::kSymKeepArena || cal->getName() == intrinsics::kSymKeepCloneArena)) {
              continue;
            }
            if (cb->doesNotAccessMemory() || cb->onlyReadsMemory() || cb->onlyAccessesInaccessibleMemory()) {
              continue;
            }
            if (cstack_escaped) {
              bmap.clear();
            } else {
              for (const llvm::Value* arg : cb->args()) {
                if (arg->getType()->isPointerTy() && ptr_may_alias_cstack(arg, std::nullopt)) {
                  bmap.clear();
                  break;
                }
              }
            }
          }
        }

        exit_bytes[cbb_ptr] = std::move(bmap);
        visited.insert(cbb_ptr);
      }
    }

    for (const auto& [sid, entry] : probed_rsp) {
      if (!entry.valid || !entry.val.has_value() || entry.seen_count != site_instance_count[sid]) continue;
      if (entry.val->second && !env_->is_local_stack_va(entry.val->first)) continue;
      const WalkNode* sn = walk_->find_site_node(sid);
      if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(sp_off, pb).has_value()) {
        walk_->recover_site_rsp(sid, entry.val->first, entry.val->second);
      }
    }

    std::map<uint64_t, std::vector<std::pair<uint32_t, std::pair<VA, bool>>>> valid_site_regs;
    for (const auto& [key, entry] : probed_regs) {
      const auto [sid, coff] = key;
      if (!entry.valid || !entry.val.has_value() || entry.seen_count != site_instance_count[sid]) continue;
      if (entry.val->second && !env_->is_local_stack_va(entry.val->first)) continue;
      const WalkNode* sn = walk_->find_site_node(sid);
      if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
        valid_site_regs[sid].emplace_back(coff, *entry.val);
      }
    }

    std::map<std::pair<uint64_t, VA>, std::vector<std::pair<uint32_t, std::pair<VA, bool>>>> valid_case_regs;
    for (const auto& [key, entry] : probed_case_regs) {
      const auto [sid, target_va, coff] = key;
      auto dit = site_decomp_ok.find(sid);
      if (dit == site_decomp_ok.end() || !dit->second) continue;
      auto tit = target_arm_count.find({sid, target_va});
      if (tit == target_arm_count.end() || tit->second == 0) continue;
      if (!entry.valid || !entry.val.has_value() || entry.seen_count != tit->second) continue;
      if (entry.val->second && !env_->is_local_stack_va(entry.val->first)) continue;
      const WalkNode* sn = walk_->find_site_node(sid);
      if (sn && sn->term.open_site && !sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
        valid_case_regs[{sid, target_va}].emplace_back(coff, *entry.val);
      }
    }

    std::map<uint64_t, std::map<VA, uint8_t>> valid_site_mem;
    if (probe_cstack_mem && env_->opts().fresh_stack && env_->opts().stack_base < env_->opts().stack_top) {
      const VA local_lo = env_->opts().stack_base;
      const VA local_hi = env_->opts().stack_top;
      for (const auto& [sid, pm] : probed_mem) {
        if (!pm.initialized || pm.seen_count == 0 || pm.seen_count != site_instance_count[sid]) continue;
        const WalkNode* sn = walk_->find_site_node(sid);
        if (!sn || !sn->term.open_site) continue;
        const EvalState& snap = sn->term.open_site->state_snapshot;
        std::map<VA, uint8_t> recovered;
        for (const auto& [off, byte_val] : pm.bytes) {
          if (off < 0) continue;
          const uint64_t uoff = static_cast<uint64_t>(off);
          if (cstack_size > 0 && uoff >= cstack_size) continue;
          if (cstack_base > std::numeric_limits<VA>::max() - uoff) continue;
          const VA va = cstack_base + uoff;
          if (!env_->is_local_stack_va(va)) continue;
          if (va < local_lo || va >= local_hi) continue;
          if (snap.read_known_mem(va, 1).has_value()) continue;
          recovered.emplace(va, byte_val);
        }
        if (!recovered.empty()) {
          valid_site_mem.emplace(sid, std::move(recovered));
        }
      }
    }

    std::unordered_map<uint64_t, std::unordered_set<uint32_t>> ancestors_cache;
    auto get_ancestors = [&](uint64_t sid, uint32_t nid) -> const std::unordered_set<uint32_t>& {
      auto [it, ins] = ancestors_cache.try_emplace(sid);
      if (ins) {
        it->second = walk_->collect_ancestors(nid);
      }
      return it->second;
    };

    auto build_eff_regs = [&](const WalkOpenIndirect& site, uint64_t sid,
                              std::optional<VA> target_va) -> std::unordered_map<uint32_t, VA> {
      std::unordered_map<uint32_t, VA> eff_regs;
      for (const auto& cr : env_->layout().compact_regs()) {
        if (cr.size != pb) continue;
        if (auto kv = site.state_snapshot.read_known_reg(cr.compact_off, pb)) {
          eff_regs[cr.compact_off] = *kv;
        }
      }
      if (auto sit = valid_site_regs.find(sid); sit != valid_site_regs.end()) {
        for (const auto& [coff, pr] : sit->second) {
          eff_regs.try_emplace(coff, pr.first);
        }
      }
      if (target_va.has_value()) {
        if (auto oit = site.per_case_recovered_regs.find(*target_va); oit != site.per_case_recovered_regs.end()) {
          for (const auto& ov : oit->second) {
            eff_regs[ov.compact_off] = ov.value;
          }
        }
        if (auto cit = valid_case_regs.find({sid, *target_va}); cit != valid_case_regs.end()) {
          for (const auto& [coff, pr] : cit->second) {
            if (!site.state_snapshot.read_known_reg(coff, pb).has_value()) {
              eff_regs[coff] = pr.first;
            }
          }
        }
      }
      return eff_regs;
    };

    struct EffRegStateView final : public ConcolicStateView {
      const EvalStateView& base;
      const EvalRegLayout& layout;
      const std::unordered_map<uint32_t, VA>& eff_regs;
      const std::map<VA, uint8_t>* eff_mem;
      uint32_t ptr_bytes;
      EffRegStateView(const EvalStateView& b, const EvalRegLayout& l, const std::unordered_map<uint32_t, VA>& er,
                      const std::map<VA, uint8_t>* em, uint32_t p)
          : base(b), layout(l), eff_regs(er), eff_mem(em), ptr_bytes(p) {}
      std::optional<uint64_t> read_reg(const std::string& name) const override {
        if (auto loc = layout.find_reg(name)) {
          if (loc->second == ptr_bytes) {
            if (auto it = eff_regs.find(loc->first); it != eff_regs.end()) return it->second;
          } else if (loc->second > 0 && loc->second < ptr_bytes) {
            for (const auto& [coff, val] : eff_regs) {
              if (loc->first >= coff && loc->first + loc->second <= coff + ptr_bytes) {
                const uint32_t shift = (loc->first - coff) * 8u;
                const uint64_t mask = (loc->second >= 8u) ? ~uint64_t{0} : ((uint64_t{1} << (loc->second * 8u)) - 1u);
                return (val >> shift) & mask;
              }
            }
          }
        }
        return base.read_reg(name);
      }
      std::optional<uint64_t> read_mem(VA va, uint32_t size) const override {
        if (size == 0 || size > 8 || std::numeric_limits<VA>::max() - va < size - 1) {
          return base.read_mem(va, size);
        }
        if (!eff_mem || eff_mem->empty()) {
          return base.read_mem(va, size);
        }
        uint64_t val = 0;
        for (uint32_t k = 0; k < size; ++k) {
          uint8_t byte_val = 0;
          if (auto b = base.read_mem(va + k, 1)) {
            byte_val = static_cast<uint8_t>(*b & 0xFFu);
          } else if (auto it = eff_mem->find(va + k); it != eff_mem->end()) {
            byte_val = it->second;
          } else {
            return std::nullopt;
          }
          val |= static_cast<uint64_t>(byte_val) << (k * 8u);
        }
        return val;
      }
    };

    std::optional<uint32_t> vpc_reg_coff;
    if (const auto& vpc_expr = env_->opts().node_key.vpc_expr; vpc_expr && vpc_expr->kind == StateExprKind::Reg) {
      if (auto loc = env_->layout().find_reg(vpc_expr->reg_name); loc && loc->second == pb) {
        vpc_reg_coff = loc->first;
      }
    }

    auto collect_compat_ancs = [&](const WalkOpenIndirect& site, const std::unordered_set<uint32_t>& ancestors,
                                   VA target_va, const std::unordered_map<uint32_t, VA>& eff_regs,
                                   const std::map<VA, uint8_t>* eff_mem) -> std::vector<uint32_t> {
      std::vector<uint32_t> compat;
      const auto& nk = env_->opts().node_key;
      EvalStateView base_view(site.state_snapshot, site.meta_snapshot, env_->overlay(), env_->layout(), env_->opts(),
                              env_->arenas(), 0);
      EffRegStateView eff_view(base_view, env_->layout(), eff_regs, eff_mem, pb);
      const VA target_vpc = nk.vpc_expr ? eff_view.eval(*nk.vpc_expr).value_or(0) : 0;
      std::vector<std::optional<uint64_t>> eff_key_vals;
      if (!nk.key_exprs.empty()) {
        eff_key_vals.reserve(nk.key_exprs.size());
        for (const auto& ke : nk.key_exprs) {
          eff_key_vals.push_back(ke ? eff_view.eval(*ke) : std::nullopt);
        }
      }
      const auto& nodes = walk_->nodes();
      for (uint32_t anc_id : ancestors) {
        if (anc_id >= nodes.size() || nodes[anc_id].dead) continue;
        const WalkNode& anc = nodes[anc_id];
        if (anc.addr != target_va) continue;
        if (anc.key.base.vpc != 0 && target_vpc != 0 && anc.key.base.vpc != target_vpc) {
          continue;
        }
        bool conflict = false;
        for (const auto& [rcoff, rval] : anc.key.base.reg_range_vals) {
          if (auto it = eff_regs.find(rcoff); it != eff_regs.end() && it->second != rval) {
            conflict = true;
            break;
          }
        }
        if (!conflict && !eff_key_vals.empty()) {
          for (const auto& [kidx, kval] : anc.key.base.key_expr_vals) {
            if (kidx < eff_key_vals.size() && eff_key_vals[kidx].has_value() && *eff_key_vals[kidx] != kval) {
              conflict = true;
              break;
            }
          }
        }
        if (!conflict) {
          compat.push_back(anc_id);
        }
      }
      return compat;
    };

    auto matches_compat_anc_invariant_reg = [&](const std::vector<uint32_t>& compat_ancs, uint32_t coff,
                                                VA val) -> bool {
      if (compat_ancs.empty()) return false;
      const auto& nodes = walk_->nodes();
      for (uint32_t anc_id : compat_ancs) {
        const WalkNode& anc = nodes[anc_id];
        bool matched =
            vpc_reg_coff.has_value() && coff == *vpc_reg_coff && anc.key.base.vpc != 0 && anc.key.base.vpc == val;
        if (!matched) {
          if (auto anc_val = anc.entry_state.read_known_reg(coff, pb); anc_val && *anc_val == val) {
            matched = true;
          }
        }
        if (!matched) {
          for (const auto& [rcoff, rval] : anc.key.base.reg_range_vals) {
            if (rcoff == coff && rval == val) {
              matched = true;
              break;
            }
          }
        }
        if (!matched) return false;
      }
      return true;
    };

    auto matches_compat_anc_invariant_mem_byte = [&](const std::vector<uint32_t>& compat_ancs, VA va,
                                                     uint8_t byte_val) -> bool {
      if (compat_ancs.empty()) return false;
      const auto& nodes = walk_->nodes();
      for (uint32_t anc_id : compat_ancs) {
        const WalkNode& anc = nodes[anc_id];
        auto anc_b = anc.entry_state.read_known_mem(va, 1);
        if (!anc_b || static_cast<uint8_t>(*anc_b & 0xFFu) != byte_val) {
          return false;
        }
      }
      return true;
    };

    std::set<uint64_t> state_recovery_sids;
    for (const auto& [sid, _] : valid_site_regs)
      state_recovery_sids.insert(sid);
    for (const auto& [sid, _] : valid_site_mem)
      state_recovery_sids.insert(sid);

    for (uint64_t sid : state_recovery_sids) {
      const WalkNode* sn = walk_->find_site_node(sid);
      if (!sn || !sn->term.open_site) continue;
      const std::map<VA, uint8_t>* eff_mem = nullptr;
      if (auto mit = valid_site_mem.find(sid); mit != valid_site_mem.end()) {
        eff_mem = &mit->second;
      }
      const std::unordered_set<uint32_t>& ancestors = get_ancestors(sid, sn->id);
      bool any_target_compat = false;
      std::vector<uint32_t> all_compat_ancs;
      if (planned_targets_by_sid) {
        if (auto tit = planned_targets_by_sid->find(sid); tit != planned_targets_by_sid->end()) {
          for (VA tva : tit->second) {
            auto eff_regs = build_eff_regs(*sn->term.open_site, sid, tva);
            auto compat = collect_compat_ancs(*sn->term.open_site, ancestors, tva, eff_regs, eff_mem);
            if (!compat.empty()) {
              any_target_compat = true;
              all_compat_ancs.insert(all_compat_ancs.end(), compat.begin(), compat.end());
            }
          }
        }
      }
      if (auto rit = valid_site_regs.find(sid); rit != valid_site_regs.end()) {
        for (const auto& [coff, pr] : rit->second) {
          if (any_target_compat && !matches_compat_anc_invariant_reg(all_compat_ancs, coff, pr.first)) {
            continue;
          }
          if (!sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
            walk_->recover_site_reg(sid, coff, pr.first, pr.second);
          }
        }
      }
      if (eff_mem) {
        VA run_va = 0;
        std::vector<uint8_t> run_bytes;
        auto flush_run = [&]() {
          if (!run_bytes.empty()) {
            walk_->recover_site_mem(sid, run_va, run_bytes);
            run_bytes.clear();
          }
        };
        for (const auto& [va, byte_val] : *eff_mem) {
          if (any_target_compat && !matches_compat_anc_invariant_mem_byte(all_compat_ancs, va, byte_val)) {
            flush_run();
            continue;
          }
          if (sn->term.open_site->state_snapshot.read_known_mem(va, 1).has_value()) {
            flush_run();
            continue;
          }
          if (run_bytes.empty()) {
            run_va = va;
            run_bytes.push_back(byte_val);
          } else if (va == run_va + run_bytes.size()) {
            run_bytes.push_back(byte_val);
          } else {
            flush_run();
            run_va = va;
            run_bytes.push_back(byte_val);
          }
        }
        flush_run();
      }
    }

    for (const auto& [key, case_regs_vec] : valid_case_regs) {
      const auto [sid, target_va] = key;
      const WalkNode* sn = walk_->find_site_node(sid);
      if (!sn || !sn->term.open_site) continue;
      const std::map<VA, uint8_t>* eff_mem = nullptr;
      if (auto mit = valid_site_mem.find(sid); mit != valid_site_mem.end()) {
        eff_mem = &mit->second;
      }
      const std::unordered_set<uint32_t>& ancestors = get_ancestors(sid, sn->id);
      auto eff_regs = build_eff_regs(*sn->term.open_site, sid, target_va);
      auto compat = collect_compat_ancs(*sn->term.open_site, ancestors, target_va, eff_regs, eff_mem);
      for (const auto& [coff, pr] : case_regs_vec) {
        if (!compat.empty() && !matches_compat_anc_invariant_reg(compat, coff, pr.first)) {
          continue;
        }
        if (!sn->term.open_site->state_snapshot.read_known_reg(coff, pb).has_value()) {
          walk_->recover_site_case_reg(sid, target_va, coff, pr.first, pr.second);
        }
      }
    }
  }

  void recover_constant_state_for_sites(
      const std::unordered_set<uint64_t>& candidate_sids, const std::unordered_set<uint64_t>& gpr_candidate_sids,
      bool force_relift, const std::unordered_map<uint64_t, std::vector<VA>>* planned_targets_by_sid = nullptr) {
    const bool want_rsp = env_->opts().indirect.recover_rsp_on_resume;
    const bool want_gprs = env_->opts().indirect.recover_regs && !gpr_candidate_sids.empty();
    const bool has_mem_keys = has_mem_key_exprs();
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

    if (!last_raw_lift_ || !last_raw_lift_->module || force_relift) {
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
    if (max_refine > 0 && cfn->size() > max_refine) {
      hit_refine_block_cap_ = true;
      return;
    }

    const bool has_anchored_arenas =
        anchor_dynamic_store_arenas_in_clone(*cloned, *cfn, env_->arch(), env_->arenas(), env_->stack_alloca_idx());
    run_fast_clone_opt(*cloned, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
    if (cfn->size() <= 512 && passes::scalarize_small_byte_allocas(*cloned) > 0) {
      run_fast_clone_opt(*cloned, env_->arch(), env_->overlay(), /*allow_alloca_fwd=*/!has_anchored_arenas);
    }

    probe_site_state_from_func(*cfn, probe_sids, last_bname_to_site_id_,
                               active_gpr_sids.empty() ? nullptr : &active_gpr_sids, planned_targets_by_sid);

    if (env_->opts().indirect.refine_fold_luts && has_const_overlay_region(env_->overlay()) && has_as1_int_load(*cfn)) {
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
        auto lut_cloned = llvm::CloneModule(raw_mod);
        if (auto* lut_cfn = lut_cloned->getFunction(fname_)) {
          run_llvm_pipeline(*lut_cloned, "function(simplifycfg)");
          if (max_refine == 0 || lut_cfn->size() <= max_refine) {
            const bool lut_anchored = anchor_dynamic_store_arenas_in_clone(*lut_cloned, *lut_cfn, env_->arch(),
                                                                           env_->arenas(), env_->stack_alloca_idx());
            run_lut_clone_opt(*lut_cloned, *lut_cfn, env_->arch(), env_->overlay(),
                              /*allow_alloca_fwd=*/!lut_anchored);
            probe_site_state_from_func(*lut_cfn, probe_sids, last_bname_to_site_id_,
                                       active_gpr_sids.empty() ? nullptr : &active_gpr_sids, planned_targets_by_sid);
          } else {
            hit_refine_block_cap_ = true;
          }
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
              if (!resolved_by_sid.empty()) {
                std::unordered_set<uint64_t> fast_sids;
                std::unordered_set<uint64_t> fast_gpr_sids;
                std::unordered_map<uint64_t, std::vector<VA>> fast_planned;
                for (const auto& [sid, vas] : resolved_by_sid) {
                  fast_sids.insert(sid);
                  if (ind.recover_regs) fast_gpr_sids.insert(sid);
                  fast_planned[sid] = vas;
                }
                probe_site_state_from_func(*cfn, fast_sids, bname_to_sid,
                                           fast_gpr_sids.empty() ? nullptr : &fast_gpr_sids, &fast_planned);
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

      if (!resolved_by_sid.empty() && opt_cfn) {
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
        probe_site_state_from_func(*opt_cfn, resolved_sids, bname_to_sid, gpr_sids.empty() ? nullptr : &gpr_sids,
                                   &planned_targets_by_sid);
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
