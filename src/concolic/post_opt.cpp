#include "post_opt.hpp"

#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo::concolic {

ConcolicPostOptimizer::ConcolicPostOptimizer(PostOptContext ctx)
    : ctx_(std::move(ctx)),
      ptr_bytes_(ctx_.arch == Arch::X86_64 ? 8 : 4),
      ptr_bits_(ctx_.arch == Arch::X86_64 ? 64 : 32),
      lctx_(&ctx_.lm.context()),
      mod_(&ctx_.lm.module()),
      fn_(mod_->getFunction(ctx_.func_name)) {
  arena_allocas_.assign(ctx_.arenas.size(), llvm::WeakVH());
  if (!fn_ || fn_->empty()) return;

  std::unordered_map<std::string, llvm::AllocaInst*> by_name;
  for (auto& I : fn_->getEntryBlock()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
      by_name[ai->getName().str()] = ai;
    }
  }
  for (size_t i = 0; i < ctx_.arenas.size(); ++i) {
    if (ctx_.arenas[i].size == 0) continue;
    std::string aname =
        ctx_.arenas[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(ctx_.arenas[i].name);
    if (auto it = by_name.find(aname); it != by_name.end()) {
      arena_allocas_[i] = it->second;
    }
  }
}

llvm::AllocaInst* ConcolicPostOptimizer::live_arena_alloca(size_t idx) const {
  if (idx >= arena_allocas_.size()) return nullptr;
  auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(arena_allocas_[idx]);
  return (ai && ai->getParent()) ? ai : nullptr;
}

PostOptResult ConcolicPostOptimizer::run_regs_only() {
  result_ = PostOptResult{};
  if (!fn_ || fn_->empty()) return std::move(result_);
  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(*lctx_), {llvm::PointerType::get(*lctx_, 0)}, false);
  auto keep_fn = mod_->getOrInsertFunction(intrinsics::kSymKeepArena, keep_ty);
  std::vector<llvm::WeakVH> anchors;
  for (size_t i = 0; i < arena_allocas_.size(); ++i) {
    if (auto* ai = live_arena_alloca(i)) {
      llvm::IRBuilder<> kb(ai->getNextNode());
      anchors.push_back(kb.CreateCall(keep_fn, {ai}));
    }
  }
  ctx_.lm.run_passes("function(sroa,simplifycfg)");
  for (const llvm::WeakVH& vh : anchors) {
    if (auto* kc = llvm::dyn_cast_or_null<llvm::CallInst>(vh); kc && kc->getParent()) {
      kc->eraseFromParent();
    }
  }
  if (auto* kf = mod_->getFunction(intrinsics::kSymKeepArena); kf && kf->use_empty()) {
    kf->eraseFromParent();
  }
  return std::move(result_);
}

PostOptResult ConcolicPostOptimizer::run_full() {
  result_ = PostOptResult{};
  if (!fn_ || fn_->empty()) return std::move(result_);

  // PE IAT slots are marked `MemoryMutability::Volatile` in `PEImage::load_bytes`, so
  // constant-folding passes naturally preserve data loads from `[__imp_Foo]` without
  // mutating or cloning `ctx_.overlay`.
  auto promote_all_arenas = [&](bool allow_create_new) {
    for (size_t i = 0; i < ctx_.arenas.size(); ++i) {
      if (ctx_.arenas[i].size == 0) continue;
      std::string aname =
          ctx_.arenas[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(ctx_.arenas[i].name);
      if (!allow_create_new) {
        bool exists = false;
        for (auto& I : fn_->getEntryBlock()) {
          if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == aname) {
            exists = true;
            break;
          }
        }
        if (!exists) continue;
      }
      passes::promote_memory_arena(*mod_, ctx_.arch, ctx_.arenas[i].base_va, static_cast<uint32_t>(ctx_.arenas[i].size),
                                   aname, /*zero_init=*/true,
                                   /*assume_isolated=*/true);
    }
  };

  // Promote already-constant `addrspace(1)` accesses into existing arenas BEFORE anchoring
  // and Round-1 SROA so SROA never drops stores whose loads are still in `addrspace(1)`.
  passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
  promote_all_arenas(/*allow_create_new=*/true);

  // Anchor the return-register value right before each `@karyo.jump_indirect` so SROA/DSE
  // preserve `%rax`/`%eax` across open sites in case post-opt folds the target to `sentinel_va`.
  if (mod_->getFunction(intrinsics::kJumpIndirect) != nullptr) {
    llvm::AllocaInst* regs_alloca = nullptr;
    for (llvm::Instruction& I : fn_->getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == "karyo_regs") {
        regs_alloca = ai;
        break;
      }
    }
    if (regs_alloca) {
      auto* i8_ty = llvm::Type::getInt8Ty(*lctx_);
      auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
      llvm::Type* rty = fn_->getReturnType();
      auto* kret_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(*lctx_), {i64_ty, rty}, false);
      auto kret_fn = mod_->getOrInsertFunction(intrinsics::kSymKeepRet, kret_ty);
      if (auto* kf = llvm::dyn_cast<llvm::Function>(kret_fn.getCallee())) {
        kf->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef));
        kf->setDoesNotThrow();
        kf->setWillReturn();
      }
      for (llvm::BasicBlock& BB : *fn_) {
        for (llvm::Instruction& I : BB) {
          auto* call = llvm::dyn_cast<llvm::CallInst>(&I);
          if (!call || !call->getCalledFunction() ||
              call->getCalledFunction()->getName() != intrinsics::kJumpIndirect) {
            continue;
          }
          uint64_t sid = 0;
          if (call->arg_size() >= 3) {
            if (auto* sci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2));
                sci && sci->getBitWidth() <= 64) {
              sid = sci->getZExtValue();
            }
          }
          llvm::IRBuilder<> kb(call);
          auto* rgep = kb.CreateInBoundsGEP(i8_ty, regs_alloca, kb.getInt64(ctx_.ret_reg_coff));
          auto* rv = kb.CreateAlignedLoad(rty, rgep, llvm::Align(1));
          kb.CreateCall(kret_fn, {kb.getInt64(sid), rv});
        }
      }
    }
  }

  bool has_as1_mem = false;
  for (const auto& BB : *fn_) {
    for (const auto& I : BB) {
      if (ir::get_mem_ptr_if_as(const_cast<llvm::Instruction*>(&I), kTargetAS)) {
        has_as1_mem = true;
        break;
      }
    }
    if (has_as1_mem) break;
  }

  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(*lctx_), {llvm::PointerType::get(*lctx_, 0)}, false);
  auto keep_fn = mod_->getOrInsertFunction(intrinsics::kSymKeepArena, keep_ty);
  std::vector<llvm::WeakVH> keep_calls;
  if (ctx_.opts.post_opt.attach_dynamic_arena_accesses && has_as1_mem) {
    for (size_t i = 0; i < arena_allocas_.size(); ++i) {
      if (auto* ai = live_arena_alloca(i)) {
        llvm::IRBuilder<> kb(ai->getNextNode());
        keep_calls.push_back(kb.CreateCall(keep_fn, {ai}));
      }
    }
  }

  // Round 1: Collapse straight-line handler blocks + SROA on `%karyo_regs` & unanchored arenas.
  ctx_.lm.run_passes(
      "simplifycfg,sroa,early-cse,partial_reg_cleanup,instcombine,mba_simplify,instcombine,simplifycfg,adce",
      &ctx_.overlay);

  // Promote newly-simplified constant and bounded `addrspace(1)` accesses into still-live arenas
  // BEFORE attaching provenance-based dynamic stack accesses.
  passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
  promote_all_arenas(/*allow_create_new=*/false);

  bool stk_dyn_used = false;
  if (ctx_.opts.post_opt.attach_dynamic_arena_accesses) {
    stk_dyn_used = attach_provenance_stack_accesses();
  }
  for (const llvm::WeakVH& vh : keep_calls) {
    if (auto* kc = llvm::dyn_cast_or_null<llvm::CallInst>(vh); kc && kc->getParent()) {
      kc->eraseFromParent();
    }
  }
  if (auto* kf = mod_->getFunction(intrinsics::kSymKeepArena); kf && kf->use_empty()) {
    kf->eraseFromParent();
  }

  bool stk_has_pti = false;
  if (ctx_.stack_alloca_idx >= 0) {
    if (auto* stk_alloca = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx))) {
      std::vector<const llvm::Value*> pwork{stk_alloca};
      llvm::DenseSet<const llvm::Value*> pseen{stk_alloca};
      while (!pwork.empty() && !stk_has_pti) {
        const llvm::Value* cur = pwork.back();
        pwork.pop_back();
        for (const llvm::User* u : cur->users()) {
          if (llvm::isa<llvm::PtrToIntInst>(u)) {
            stk_has_pti = true;
            break;
          }
          if ((llvm::isa<llvm::GetElementPtrInst>(u) || llvm::isa<llvm::BitCastInst>(u)) && pseen.insert(u).second) {
            pwork.push_back(u);
          }
        }
      }
    }
  }
  if (stk_dyn_used || stk_has_pti) {
    passes::forward_alloca_loads(*mod_);
    passes::eliminate_dead_alloca_stores(*mod_);
    ctx_.lm.run_passes("function(instcombine,dce,adce)", &ctx_.overlay);
    partition_and_compact_stack_arena();
  }

  // Promote any remaining constant `addrspace(1)` accesses into still-live arenas and
  // fold Constant `OverlayMap` loads (never recreating an already-scalarized zero-init arena).
  passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
  promote_all_arenas(/*allow_create_new=*/false);

  // Once Round-1 anchors are gone, eliminate dead stores and dead loads on unescaped arenas
  // so dead `@karyo.intrinsic.clobber_range` calls can be pruned before Round-2 SROA.
  if (auto* cf = mod_->getFunction(intrinsics::kClobberRange); cf && !cf->use_empty()) {
    ctx_.lm.run_passes("function(dse,adce)", &ctx_.overlay);
    passes::prune_dead_clobber_ranges(*mod_);
  }

  // Round 2: SROA on `%vmctx` & `%karyo_cstack` + byte-granular forwarding + DSE + GVN + MBA.
  passes::forward_alloca_loads(*mod_);
  passes::eliminate_dead_alloca_stores(*mod_);
  std::string r2 =
      "sroa,early-cse,dse,adce,gvn,partial_reg_cleanup,instcombine,mba_simplify,branch_cond_prop,finite_set_prop,"
      "simplifycfg,dse,adce,simplifycfg";
  if (ctx_.opts.post_opt.run_cobra_mba) {
    r2 += ",cobra_mba,instcombine";
  }
  ctx_.lm.run_passes(r2, &ctx_.overlay);
  passes::prune_dead_clobber_ranges(*mod_);
  passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);

  // Check for surviving synthetic stack accesses, attach `!karyo.local_frame`, and localize.
  remap_ext_stack_helpers_and_frame();

  // Round 3: Collapse split 32/64-bit PHIs + full LLVM O3 (or custom `post_opt.pipeline`) +
  // byte-granular scalarization/forwarding for any misaligned overlapping non-escaping allocas.
  const std::string round3_pipe =
      ctx_.opts.post_opt.pipeline.empty()
          ? "cleanup_split_phis,default<O3>,mba_simplify,branch_cond_prop,finite_set_prop,adce"
          : ctx_.opts.post_opt.pipeline;
  ctx_.lm.run_passes(round3_pipe, &ctx_.overlay);
  bool byte_changed = (passes::scalarize_small_byte_allocas(*mod_) > 0);
  byte_changed |= (passes::forward_alloca_loads(*mod_) > 0);
  byte_changed |= (passes::eliminate_dead_alloca_stores(*mod_) > 0);
  if (byte_changed) {
    ctx_.lm.run_passes(round3_pipe, &ctx_.overlay);
  }
  bool post_clean = resolve_folded_constant_indirect_calls();
  if (llvm::Function* kret_fn = mod_->getFunction(intrinsics::kSymKeepRet)) {
    std::vector<llvm::CallInst*> kret_calls;
    for (llvm::User* u : kret_fn->users()) {
      if (auto* ci = llvm::dyn_cast<llvm::CallInst>(u)) {
        kret_calls.push_back(ci);
      }
    }
    for (llvm::CallInst* ci : kret_calls) {
      ci->eraseFromParent();
      post_clean = true;
    }
    if (kret_fn->use_empty()) {
      kret_fn->eraseFromParent();
    }
  }
  if (post_clean) {
    ctx_.lm.run_passes("dce,adce,simplifycfg", &ctx_.overlay);
  }
  if (passes::localize_stack_frame(*mod_, ctx_.arch) > 0) {
    ctx_.lm.run_passes("function(instcombine,dce,adce)", &ctx_.overlay);
  }
  // Drop `!karyo.local_frame` from pure scalar functions that neither materialized a frame
  // alloca nor retain any memory/pointer/call instructions that could expose stack VAs later.
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdLocalFrame); nmd && nmd->getNumOperands() > 0) {
    bool keep_md = false;
    if (auto* md = nmd->getOperand(0); md && md->getNumOperands() >= 5) {
      if (auto* nm = llvm::dyn_cast_or_null<llvm::MDString>(md->getOperand(4).get()); nm && !nm->getString().empty()) {
        keep_md = true;
      }
    }
    if (!keep_md && fn_) {
      for (const auto& BB : *fn_) {
        for (const auto& I : BB) {
          if (llvm::isa<llvm::LoadInst>(&I) || llvm::isa<llvm::StoreInst>(&I) || llvm::isa<llvm::CallBase>(&I) ||
              llvm::isa<llvm::IntToPtrInst>(&I) || llvm::isa<llvm::PtrToIntInst>(&I)) {
            keep_md = true;
            break;
          }
        }
        if (keep_md) break;
      }
    }
    if (!keep_md) {
      mod_->eraseNamedMetadata(nmd);
    }
  }
  return std::move(result_);
}

void ConcolicPostOptimizer::remap_ext_stack_helpers_and_frame() {
  // 0. Flag any non-volatile `addrspace(1)` load/store whose pointer still references the
  // synthetic stack `[stack_base, stack_top)` after Round-1/2 promotion, so an unpromoted
  // stack access is reported instead of silently reading an uninitialized `%karyo_local_frame`.
  if (ctx_.opts.fresh_stack && ctx_.opts.stack_base < ctx_.opts.stack_top) {
    llvm::DenseSet<const llvm::Value*> visited;
    auto references_synth_stack = [&](llvm::Value* v, auto& self, int depth) -> bool {
      if (depth > 8 || !v || !visited.insert(v).second) return false;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        if (ci->getBitWidth() <= 64) {
          VA va = ci->getZExtValue();
          return va >= ctx_.opts.stack_base && va < ctx_.opts.stack_top;
        }
        return false;
      }
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
        for (llvm::Value* op : ce->operands()) {
          if (self(op, self, depth + 1)) return true;
        }
        return false;
      }
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        for (llvm::Value* op : inst->operands()) {
          if (self(op, self, depth + 1)) return true;
        }
      }
      return false;
    };
    bool reported_unpromoted_stack = false;
    for (auto& BB : *fn_) {
      for (auto& I : BB) {
        llvm::Value* ptr = nullptr;
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I);
            ld && !ld->isVolatile() && ld->getPointerAddressSpace() == kTargetAS) {
          ptr = ld->getPointerOperand();
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I);
                   st && !st->isVolatile() && st->getPointerAddressSpace() == kTargetAS) {
          ptr = st->getPointerOperand();
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && !rmw->isVolatile() && rmw->getPointerAddressSpace() == kTargetAS) {
          ptr = rmw->getPointerOperand();
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && !cx->isVolatile() && cx->getPointerAddressSpace() == kTargetAS) {
          ptr = cx->getPointerOperand();
        }
        if (ptr && references_synth_stack(ptr, references_synth_stack, 0)) {
          result_.unresolved_sites.push_back(
              ConcolicUnresolvedSite{ctx_.opts.entry_va, 0, "unpromoted_synthetic_stack_access"});
          reported_unpromoted_stack = true;
          break;
        }
      }
      if (reported_unpromoted_stack) break;
    }
  }

  // 1. Record `!karyo.local_frame` metadata so typed `inttoptr` stack VAs `[stack_base, stack_top)`
  // can be localized onto a real `addrspace(0)` frame alloca both here and after any later passes.
  if (ctx_.opts.fresh_stack && ctx_.opts.stack_base < ctx_.opts.stack_top &&
      !mod_->getNamedMetadata(intrinsics::kMdLocalFrame)) {
    VA cand_lo = 0;
    VA cand_hi = 0;
    if (ctx_.stack_alloca_idx >= 0 && live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx))) {
      cand_lo = ctx_.arenas[ctx_.stack_alloca_idx].base_va;
      cand_hi = cand_lo + ctx_.arenas[ctx_.stack_alloca_idx].size;
    }
    auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
    auto* nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdLocalFrame);
    nmd->addOperand(llvm::MDNode::get(
        *lctx_,
        {llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, ctx_.opts.stack_base)),
         llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, ctx_.opts.stack_top)),
         llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, cand_lo)),
         llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, cand_hi)), llvm::MDString::get(*lctx_, "")}));
  }
  passes::localize_stack_frame(*mod_, ctx_.arch);

  // 2. Prune unused declarations.
  std::vector<llvm::Function*> dead_decls;
  for (auto& F : *mod_) {
    if (F.isDeclaration() && F.use_empty()) dead_decls.push_back(&F);
  }
  for (auto* df : dead_decls)
    df->eraseFromParent();
}

bool ConcolicPostOptimizer::attach_provenance_stack_accesses() {
  if (ctx_.stack_alloca_idx < 0) return false;
  llvm::AllocaInst* stk_alloca = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx));
  if (!stk_alloca) return false;

  auto* i8_ty = llvm::Type::getInt8Ty(*lctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
  const llvm::DataLayout& dl = mod_->getDataLayout();
  const unsigned stk_ptr_bits = dl.getPointerSizeInBits(stk_alloca->getAddressSpace());

  auto is_stack_root = [&](llvm::Value* v, int64_t& out_const_off) -> bool {
    out_const_off = 0;
    auto* pti = llvm::dyn_cast_or_null<llvm::PtrToIntOperator>(v);
    if (!ir::is_full_width_ptrtoint(pti, dl)) return false;
    llvm::Value* ptr = pti->getPointerOperand();
    llvm::APInt ap_off = ir::gep_offset_apint(dl, ptr);
    llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, ap_off, /*AllowNonInbounds=*/true);
    if (base != stk_alloca) return false;
    out_const_off = ap_off.getSExtValue();
    return true;
  };

  auto has_any_stack_root = [&](llvm::Value* root) -> bool {
    const uint64_t stk_sz = ctx_.arenas[ctx_.stack_alloca_idx].size;
    const uint64_t top_off = ctx_.opts.stack_top - ctx_.arenas[ctx_.stack_alloca_idx].base_va;
    llvm::DenseSet<const llvm::Value*> seen;
    std::vector<llvm::Value*> work{root};
    while (!work.empty()) {
      llvm::Value* cur = work.back();
      work.pop_back();
      if (!cur || !seen.insert(cur).second) continue;
      if (cur == stk_alloca) return true;
      int64_t dummy_off = 0;
      if (is_stack_root(cur, dummy_off)) return true;
      if (cur->getType()->isIntegerTy() && cur->getType()->getIntegerBitWidth() <= 64) {
        llvm::ConstantRange r = ir::compute_value_range_native(cur, dl, 6);
        if (!r.isEmptySet() && !r.isFullSet() && !r.isWrappedSet() && !r.getSignedMin().isNegative() &&
            r.getUnsignedMax().ule(stk_sz)) {
          continue;
        }
      }
      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
        work.push_back(pti->getPointerOperand());
      } else if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        work.push_back(gep->getPointerOperand());
      } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(cur)) {
        llvm::APInt loff(dl.getIndexTypeSizeInBits(ld->getPointerOperandType()), 0);
        llvm::Value* lbase = ld->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, loff, true);
        if (lbase == stk_alloca && loff.getSExtValue() >= static_cast<int64_t>(top_off)) {
          continue;
        }
        return true;
      } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(cur)) {
        const llvm::Function* cf = cb->getCalledFunction();
        if (cb->doesNotAccessMemory() || (cf && (cf->getName() == intrinsics::kEntryReg ||
                                                 cf->getName().starts_with(intrinsics::kClobberRegPrefix)))) {
          continue;
        }
        return true;
      } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
        for (llvm::Value* op : inst->operands()) {
          work.push_back(op);
        }
      }
    }
    return false;
  };

  auto is_disjoint_or = [&](const llvm::BinaryOperator* bo) -> bool {
    if (bo->getOpcode() != llvm::Instruction::Or) return false;
    if (const auto* pd = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo); pd && pd->isDisjoint()) return true;
    return llvm::haveNoCommonBitsSet(bo->getOperand(0), bo->getOperand(1), dl);
  };

  auto can_derive_from_stack = [&](llvm::Value* v, llvm::DenseSet<llvm::PHINode*>& active_phis, bool& has_root,
                                   auto& self, int depth) -> bool {
    if (!v || depth > 16) return false;
    int64_t const_off = 0;
    if (is_stack_root(v, const_off)) {
      has_root = true;
      return true;
    }
    if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v)) {
      if (!ir::is_full_width_ptrtoint(pti, dl)) return false;
      llvm::Value* ptr = pti->getPointerOperand();
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr);
          gep && gep->getNumIndices() == 1 && gep->getSourceElementType()->isIntegerTy(8) &&
          gep->getPointerOperand()->stripPointerCasts() == stk_alloca && !has_any_stack_root(gep->getOperand(1))) {
        has_root = true;
        return true;
      }
      return false;
    }
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      if (active_phis.contains(phi)) return true;
      if (!phi->getType()->isIntegerTy() || phi->getNumIncomingValues() < 1) return false;
      active_phis.insert(phi);
      bool ok = true;
      for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
        if (!self(phi->getIncomingValue(pi), active_phis, has_root, self, depth + 1)) {
          ok = false;
          break;
        }
      }
      active_phis.erase(phi);
      return ok;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      return self(sel->getTrueValue(), active_phis, has_root, self, depth + 1) &&
             self(sel->getFalseValue(), active_phis, has_root, self, depth + 1);
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      auto opc = bo->getOpcode();
      llvm::Value* op0 = bo->getOperand(0);
      llvm::Value* op1 = bo->getOperand(1);
      if (opc == llvm::Instruction::Add || is_disjoint_or(bo)) {
        if (!has_any_stack_root(op1) && self(op0, active_phis, has_root, self, depth + 1)) return true;
        if (!has_any_stack_root(op0) && self(op1, active_phis, has_root, self, depth + 1)) return true;
        return false;
      }
      if (opc == llvm::Instruction::Sub) {
        return !has_any_stack_root(op1) && self(op0, active_phis, has_root, self, depth + 1);
      }
      return false;
    }
    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      return self(fr->getOperand(0), active_phis, has_root, self, depth + 1);
    }
    if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      auto opc = ci->getOpcode();
      if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
          ci->getOperand(0)->getType()->isIntegerTy() &&
          ci->getOperand(0)->getType()->getIntegerBitWidth() >= stk_ptr_bits) {
        return self(ci->getOperand(0), active_phis, has_root, self, depth + 1);
      }
    }
    return false;
  };

  auto widen_step = [&](llvm::IRBuilder<>& sb, llvm::Value* step) -> llvm::Value* {
    if (step->getType() == i64_ty) return step;
    return (ctx_.arch == Arch::X86) ? sb.CreateSExtOrTrunc(step, i64_ty) : sb.CreateZExtOrTrunc(step, i64_ty);
  };

  llvm::DenseMap<llvm::Value*, llvm::Value*> offset_cache;
  auto build_stack_offset = [&](llvm::Value* v, auto& self) -> llvm::Value* {
    if (auto it = offset_cache.find(v); it != offset_cache.end()) return it->second;
    int64_t const_off = 0;
    if (is_stack_root(v, const_off)) {
      return llvm::ConstantInt::get(i64_ty, static_cast<uint64_t>(const_off));
    }
    if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v); ir::is_full_width_ptrtoint(pti, dl)) {
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(pti->getPointerOperand());
          gep && gep->getNumIndices() == 1 && gep->getSourceElementType()->isIntegerTy(8) &&
          gep->getPointerOperand()->stripPointerCasts() == stk_alloca) {
        llvm::IRBuilder<> gb(llvm::isa<llvm::Instruction>(pti) ? llvm::cast<llvm::Instruction>(pti)
                                                               : &*fn_->getEntryBlock().getFirstInsertionPt());
        llvm::Value* off = widen_step(gb, gep->getOperand(1));
        offset_cache[v] = off;
        return off;
      }
    }
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      llvm::IRBuilder<> pb(phi);
      auto* rphi = pb.CreatePHI(i64_ty, phi->getNumIncomingValues(), "karyo_stk_idx");
      offset_cache[phi] = rphi;
      for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
        rphi->addIncoming(self(phi->getIncomingValue(pi), self), phi->getIncomingBlock(pi));
      }
      return rphi;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      llvm::IRBuilder<> sb(sel);
      llvm::Value* res =
          sb.CreateSelect(sel->getCondition(), self(sel->getTrueValue(), self), self(sel->getFalseValue(), self));
      offset_cache[sel] = res;
      return res;
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      llvm::IRBuilder<> sb(bo);
      llvm::Value* op0 = bo->getOperand(0);
      llvm::Value* op1 = bo->getOperand(1);
      llvm::Value* res = nullptr;
      if (bo->getOpcode() == llvm::Instruction::Sub) {
        res = sb.CreateSub(self(op0, self), widen_step(sb, op1));
      } else {
        llvm::DenseSet<llvm::PHINode*> ap;
        bool hr = false;
        if (!has_any_stack_root(op1) && can_derive_from_stack(op0, ap, hr, can_derive_from_stack, 0) && hr) {
          res = sb.CreateAdd(self(op0, self), widen_step(sb, op1));
        } else {
          res = sb.CreateAdd(self(op1, self), widen_step(sb, op0));
        }
      }
      offset_cache[bo] = res;
      return res;
    }
    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      llvm::Value* res = self(fr->getOperand(0), self);
      offset_cache[fr] = res;
      return res;
    }
    if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      llvm::Value* res = self(ci->getOperand(0), self);
      offset_cache[ci] = res;
      return res;
    }
    return llvm::ConstantInt::get(i64_ty, 0);
  };

  std::vector<llvm::Instruction*> mem_insts;
  for (auto& BB : *fn_) {
    for (auto& I : BB) {
      if (ir::get_mem_ptr_if_as(&I, kTargetAS)) mem_insts.push_back(&I);
    }
  }

  bool any_attached = false;
  for (llvm::Instruction* mi : mem_insts) {
    llvm::Value* ptr_op = ir::get_mem_ptr_if_as(mi, kTargetAS);
    int64_t extra_const_off = 0;
    llvm::Value* addr = ir::unwrap_target_int_offset(ptr_op, dl, extra_const_off);
    if (!addr) continue;
    llvm::DenseSet<llvm::PHINode*> active_phis;
    bool has_root = false;
    if (!can_derive_from_stack(addr, active_phis, has_root, can_derive_from_stack, 0) || !has_root) {
      continue;
    }
    llvm::Value* rel_off = build_stack_offset(addr, build_stack_offset);
    llvm::IRBuilder<> B(mi);
    if (extra_const_off != 0) {
      rel_off = B.CreateAdd(rel_off, llvm::ConstantInt::get(i64_ty, static_cast<uint64_t>(extra_const_off)));
    }
    llvm::Value* gep = B.CreateGEP(i8_ty, stk_alloca, rel_off);
    if (passes::clone_mem_inst_with_ptr(mi, gep, B)) {
      mi->eraseFromParent();
      any_attached = true;
    }
  }
  return any_attached;
}

void ConcolicPostOptimizer::partition_and_compact_stack_arena() {
  if (ctx_.stack_alloca_idx < 0) return;
  llvm::AllocaInst* stk_alloca = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx));
  if (!stk_alloca) return;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  const uint64_t stk_size = ctx_.arenas[ctx_.stack_alloca_idx].size;
  if (stk_size == 0) return;
  auto* i8_ty = llvm::Type::getInt8Ty(*lctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
  auto* clob_fn = mod_->getFunction(intrinsics::kClobberRange);
  const llvm::Function* entry_reg_fn = mod_->getFunction(intrinsics::kEntryReg);

  auto check_bounded_range = [&](const llvm::ConstantRange& r, uint64_t limit) -> bool {
    return !r.isEmptySet() && !r.isFullSet() && !r.isWrappedSet() && !r.getSignedMin().isNegative() &&
           r.getUnsignedMax().ule(limit);
  };

  auto analyze_gep_range = [&](llvm::GetElementPtrInst* gep, const llvm::ConstantRange& base_r,
                               llvm::ConstantRange& out_r, bool& out_is_const, uint64_t& out_const_off,
                               bool base_is_const, uint64_t base_const_off) -> bool {
    unsigned idx_bits = base_r.getBitWidth();
    llvm::APInt ap(dl.getIndexTypeSizeInBits(gep->getType()), 0);
    if (gep->accumulateConstantOffset(dl, ap)) {
      int64_t off = ap.getSExtValue();
      llvm::ConstantRange delta(llvm::APInt(idx_bits, static_cast<uint64_t>(off), /*isSigned=*/true));
      out_r = base_r.add(delta);
      out_is_const = base_is_const;
      if (base_is_const) {
        if (off < 0 && static_cast<uint64_t>(-off) > base_const_off) return false;
        out_const_off = static_cast<uint64_t>(static_cast<int64_t>(base_const_off) + off);
      }
      return check_bounded_range(out_r, stk_size);
    }
    if (gep->getNumIndices() == 1 && gep->getSourceElementType()->isIntegerTy(8)) {
      llvm::ConstantRange r = ir::compute_value_range_native(gep->getOperand(1), dl, 8);
      if (r.isEmptySet() || r.isFullSet()) return false;
      if (r.getBitWidth() < idx_bits) {
        r = (ctx_.arch == Arch::X86) ? r.signExtend(idx_bits) : r.zeroExtend(idx_bits);
      } else if (r.getBitWidth() > idx_bits) {
        r = r.truncate(idx_bits);
      }
      out_r = base_r.add(r);
      out_is_const = false;
      out_const_off = 0;
      return check_bounded_range(out_r, stk_size);
    }
    return false;
  };

  auto is_entry_reg_spill = [&](const llvm::StoreInst* si, uint64_t lo, uint64_t hi) -> bool {
    if (!entry_reg_fn || (hi - lo) != ptr_bytes_) return false;
    const llvm::Value* v = si->getValueOperand();
    for (int d = 0; d < 6; ++d) {
      if (auto* ci = llvm::dyn_cast<llvm::CallInst>(v); ci && ci->getCalledFunction() == entry_reg_fn) {
        return true;
      }
      if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(v)) {
        v = bc->getOperand(0);
      } else if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
        v = fr->getOperand(0);
      } else {
        break;
      }
    }
    return false;
  };

  // Phase 1: Complete pointer-domain inventory starting from `stk_alloca`.
  struct PtrWorkItem {
    llvm::Value* ptr = nullptr;
    bool is_const = true;
    uint64_t const_off = 0;
    llvm::ConstantRange range;
  };
  struct DynGepInfo {
    llvm::GetElementPtrInst* gep = nullptr;
    uint64_t parent_const_off = 0;
    llvm::ConstantRange range;
  };
  struct PtiRootInfo {
    llvm::PtrToIntInst* pti = nullptr;
    bool is_const = true;
    uint64_t const_off = 0;
    llvm::ConstantRange range;
  };
  struct MemAccess {
    enum class Kind : uint8_t { Load, Store, MemSet, ClobberRange };
    Kind kind = Kind::Load;
    llvm::Instruction* inst = nullptr;
    bool is_const = true;
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool is_entry_reg_store = false;
  };

  std::vector<llvm::MemSetInst*> whole_memsets;
  std::vector<llvm::Instruction*> dead_ptr_casts_or_geps;
  std::vector<DynGepInfo> root_dyn_geps;
  std::vector<PtiRootInfo> pti_roots;
  std::vector<MemAccess> mem_accesses;
  std::unordered_map<const llvm::LoadInst*, size_t> load_idx_map;
  std::unordered_map<const llvm::StoreInst*, size_t> const_store_idx_map;

  std::vector<PtrWorkItem> ptr_work{{stk_alloca, true, 0, llvm::ConstantRange(llvm::APInt(64, 0))}};
  llvm::DenseSet<const llvm::Value*> seen_ptrs{stk_alloca};

  while (!ptr_work.empty()) {
    PtrWorkItem cur = std::move(ptr_work.back());
    ptr_work.pop_back();
    if (cur.ptr != stk_alloca &&
        (llvm::isa<llvm::GetElementPtrInst>(cur.ptr) || llvm::isa<llvm::BitCastInst>(cur.ptr))) {
      if (cur.is_const) {
        dead_ptr_casts_or_geps.push_back(llvm::cast<llvm::Instruction>(cur.ptr));
      }
    }

    for (llvm::User* u : cur.ptr->users()) {
      if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(u)) {
        llvm::ConstantRange next_r(64, false);
        bool next_const = false;
        uint64_t next_off = 0;
        if (!analyze_gep_range(gep, cur.range, next_r, next_const, next_off, cur.is_const, cur.const_off)) {
          return;
        }
        if (cur.is_const && !next_const) {
          root_dyn_geps.push_back(DynGepInfo{gep, cur.const_off, next_r});
        }
        if (seen_ptrs.insert(gep).second) {
          ptr_work.push_back(PtrWorkItem{gep, next_const, next_off, std::move(next_r)});
        }
      } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(u)) {
        if (seen_ptrs.insert(bc).second) {
          ptr_work.push_back(PtrWorkItem{bc, cur.is_const, cur.const_off, cur.range});
        }
      } else if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(u)) {
        if (!ir::is_full_width_ptrtoint(pti, dl)) return;
        llvm::ConstantRange pti_r = cur.range;
        if (pti_r.getBitWidth() != ptr_bits_) {
          pti_r = pti_r.truncate(ptr_bits_);
        }
        pti_roots.push_back(PtiRootInfo{pti, cur.is_const, cur.const_off, std::move(pti_r)});
      } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
        if (msi->getRawDest() != cur.ptr) return;
        auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
        if (!len_ci || len_ci->getBitWidth() > 64) return;
        uint64_t len = len_ci->getZExtValue();
        if (cur.ptr == stk_alloca && len == stk_size) {
          if (auto* vci = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue()); vci && vci->isZero()) {
            whole_memsets.push_back(msi);
            continue;
          }
        }
        uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
        uint64_t hi = cur.is_const ? (cur.const_off + len) : (cur.range.getUnsignedMax().getZExtValue() + len);
        if (hi < lo || hi > stk_size) return;
        mem_accesses.push_back(MemAccess{MemAccess::Kind::MemSet, msi, cur.is_const, lo, hi, false});
      } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(u)) {
        if (li->getPointerOperand() != cur.ptr) return;
        llvm::TypeSize tsz = dl.getTypeStoreSize(li->getType());
        if (tsz.isScalable() || tsz.getFixedValue() == 0) return;
        uint64_t bytes = tsz.getFixedValue();
        uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
        uint64_t hi = cur.is_const ? (cur.const_off + bytes) : (cur.range.getUnsignedMax().getZExtValue() + bytes);
        if (hi < lo || hi > stk_size) return;
        size_t idx = mem_accesses.size();
        mem_accesses.push_back(MemAccess{MemAccess::Kind::Load, li, cur.is_const, lo, hi, false});
        load_idx_map[li] = idx;
      } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(u)) {
        if (si->getPointerOperand() != cur.ptr || si->getValueOperand() == cur.ptr) return;
        llvm::TypeSize tsz = dl.getTypeStoreSize(si->getValueOperand()->getType());
        if (tsz.isScalable() || tsz.getFixedValue() == 0) return;
        uint64_t bytes = tsz.getFixedValue();
        uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
        uint64_t hi = cur.is_const ? (cur.const_off + bytes) : (cur.range.getUnsignedMax().getZExtValue() + bytes);
        if (hi < lo || hi > stk_size) return;
        bool is_ereg = cur.is_const && is_entry_reg_spill(si, lo, hi);
        size_t idx = mem_accesses.size();
        mem_accesses.push_back(MemAccess{MemAccess::Kind::Store, si, cur.is_const, lo, hi, is_ereg});
        if (cur.is_const) const_store_idx_map[si] = idx;
      } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(u)) {
        if (clob_fn && ci->getCalledFunction() == clob_fn && ci->arg_size() >= 2 && ci->getArgOperand(0) == cur.ptr) {
          auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(1));
          if (!len_ci || len_ci->getBitWidth() > 64) return;
          uint64_t len = len_ci->getZExtValue();
          uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
          uint64_t hi = cur.is_const ? (cur.const_off + len) : (cur.range.getUnsignedMax().getZExtValue() + len);
          if (hi < lo || hi > stk_size) return;
          mem_accesses.push_back(MemAccess{MemAccess::Kind::ClobberRange, ci, cur.is_const, lo, hi, false});
        } else {
          return;
        }
      } else {
        return;
      }
    }
  }

  std::vector<size_t> load_indices;
  std::vector<size_t> non_store_indices;
  load_indices.reserve(mem_accesses.size());
  non_store_indices.reserve(mem_accesses.size());
  for (size_t i = 0; i < mem_accesses.size(); ++i) {
    if (mem_accesses[i].kind == MemAccess::Kind::Load) load_indices.push_back(i);
    if (mem_accesses[i].kind != MemAccess::Kind::Store) non_store_indices.push_back(i);
  }

  // Phase 2: Integer-domain escape & self-store classification from every `PtrToIntInst`.
  using IntRange = std::optional<llvm::ConstantRange>;
  struct SelfStore {
    llvm::StoreInst* si = nullptr;
    uint64_t slot_lo = 0;
    uint64_t slot_hi = 0;
    IntRange val_range;
  };

  bool has_real_escape = false;
  bool has_unbounded_escape = false;
  uint64_t esc_lo = stk_size;
  uint64_t esc_hi = 0;
  uint64_t min_anchor_off = stk_size;
  uint64_t max_anchor_off = 0;
  std::vector<SelfStore> self_stores;
  std::unordered_map<llvm::StoreInst*, size_t> self_store_map;

  auto record_anchor = [&](const IntRange& r) {
    if (r.has_value() && !r->isEmptySet() && !r->isFullSet() && !r->isWrappedSet() && !r->getSignedMin().isNegative()) {
      min_anchor_off = std::min<uint64_t>(min_anchor_off, r->getUnsignedMin().getZExtValue());
      max_anchor_off = std::max<uint64_t>(max_anchor_off, r->getUnsignedMax().getZExtValue());
    }
  };
  auto record_escape = [&](const IntRange& r) {
    has_real_escape = true;
    if (!r.has_value() || r->isEmptySet() || r->isFullSet() || r->isWrappedSet() || r->getSignedMin().isNegative() ||
        r->getUnsignedMax().ugt(stk_size)) {
      has_unbounded_escape = true;
      record_anchor(r);
      return;
    }
    esc_lo = std::min<uint64_t>(esc_lo, r->getUnsignedMin().getZExtValue());
    esc_hi = std::max<uint64_t>(esc_hi, r->getUnsignedMax().getZExtValue());
  };

  std::vector<std::pair<llvm::Value*, IntRange>> int_work;
  llvm::DenseMap<const llvm::Value*, std::pair<bool, IntRange>> int_seen;

  auto push_int = [&](llvm::Value* v, const IntRange& rng) {
    auto it = int_seen.find(v);
    if (it == int_seen.end()) {
      int_seen.try_emplace(v, std::make_pair(true, rng));
      int_work.emplace_back(v, rng);
      return;
    }
    if (!it->second.second.has_value()) return;
    if (!rng.has_value()) {
      it->second.second = std::nullopt;
      int_work.emplace_back(v, std::nullopt);
      return;
    }
    if (it->second.second->getBitWidth() == rng->getBitWidth()) {
      llvm::ConstantRange merged = it->second.second->unionWith(*rng);
      if (merged != *it->second.second) {
        it->second.second = merged;
        int_work.emplace_back(v, merged);
      }
    } else {
      it->second.second = std::nullopt;
      int_work.emplace_back(v, std::nullopt);
    }
  };

  for (const PtiRootInfo& pr : pti_roots) {
    if (pr.pti->use_empty()) continue;
    push_int(pr.pti, pr.range);
  }

  auto try_bounded_range = [&](const llvm::ConstantRange& r) -> IntRange {
    if (r.isEmptySet() || r.isFullSet() || r.isWrappedSet() || r.getSignedMin().isNegative() ||
        r.getUnsignedMax().ugt(stk_size)) {
      return std::nullopt;
    }
    return r;
  };

  ir::CfgReachabilityCache cfg_reach;

  while (!int_work.empty()) {
    auto [cur_i, cur_r] = std::move(int_work.back());
    int_work.pop_back();
    for (llvm::User* iu : cur_i->users()) {
      auto* inst = llvm::dyn_cast<llvm::Instruction>(iu);
      if (!inst) {
        record_escape(std::nullopt);
        continue;
      }
      if (inst->use_empty() && !inst->mayHaveSideEffects() && !inst->isTerminator()) continue;

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
        IntRange out_r = std::nullopt;
        if (cur_r.has_value()) {
          unsigned bw = cur_r->getBitWidth();
          if (bo->getOpcode() == llvm::Instruction::Add) {
            llvm::Value* other = (bo->getOperand(0) == cur_i) ? bo->getOperand(1) : bo->getOperand(0);
            llvm::ConstantRange orng = ir::compute_value_range_native(other, dl, 8);
            if (!orng.isEmptySet() && !orng.isFullSet()) {
              if (orng.getBitWidth() != bw) orng = orng.sextOrTrunc(bw);
              out_r = try_bounded_range(cur_r->add(orng));
            }
          } else if (bo->getOpcode() == llvm::Instruction::Sub && bo->getOperand(0) == cur_i) {
            llvm::ConstantRange orng = ir::compute_value_range_native(bo->getOperand(1), dl, 8);
            if (!orng.isEmptySet() && !orng.isFullSet()) {
              if (orng.getBitWidth() != bw) orng = orng.sextOrTrunc(bw);
              out_r = try_bounded_range(cur_r->sub(orng));
            }
          }
        }
        if (!out_r.has_value()) record_anchor(cur_r);
        push_int(bo, out_r);
      } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(inst)) {
        auto opc = ci->getOpcode();
        if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc ||
            opc == llvm::Instruction::BitCast) {
          record_anchor(cur_r);
          push_int(ci, std::nullopt);
        } else {
          record_escape(cur_r);
        }
      } else if (llvm::isa<llvm::SelectInst>(inst) || llvm::isa<llvm::PHINode>(inst) ||
                 llvm::isa<llvm::FreezeInst>(inst)) {
        if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
          push_int(fr, cur_r);
        } else {
          record_anchor(cur_r);
          push_int(inst, std::nullopt);
        }
      } else if (llvm::isa<llvm::ICmpInst>(inst)) {
        continue;
      } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(inst)) {
        if (si->getValueOperand() == cur_i) {
          if (auto sit = const_store_idx_map.find(si); sit != const_store_idx_map.end()) {
            const MemAccess& ma = mem_accesses[sit->second];
            auto ss_it = self_store_map.find(si);
            if (ss_it == self_store_map.end()) {
              self_store_map[si] = self_stores.size();
              self_stores.push_back(SelfStore{si, ma.lo, ma.hi, cur_r});
            } else {
              IntRange& vr = self_stores[ss_it->second].val_range;
              if (vr.has_value() && cur_r.has_value() && vr->getBitWidth() == cur_r->getBitWidth()) {
                vr = vr->unionWith(*cur_r);
              } else {
                vr = std::nullopt;
              }
            }
            for (size_t idx : load_indices) {
              const MemAccess& cand = mem_accesses[idx];
              if ((!cand.is_const || (cand.lo < ma.hi && cand.hi > ma.lo)) && cfg_reach.can_reach_inst(si, cand.inst)) {
                push_int(cand.inst, std::nullopt);
              }
            }
            continue;
          }
        }
        record_escape(cur_r);
      } else {
        record_escape(cur_r);
      }
    }
  }

  // Phase 3: Compute escaped interval `[esc_lo, esc_hi)` cleanly via fixed-point overlap closure.
  auto overlaps_any_load_or_clobber = [&](uint64_t lo, uint64_t hi) -> bool {
    for (size_t idx : non_store_indices) {
      const MemAccess& ma = mem_accesses[idx];
      if (ma.lo >= ma.hi) continue;
      if (ma.lo < hi && ma.hi > lo) return true;
    }
    return false;
  };
  auto reachable_load_or_clobber_after_store = [&](const llvm::StoreInst* src_si, uint64_t lo, uint64_t hi) -> bool {
    for (size_t idx : non_store_indices) {
      const MemAccess& ma = mem_accesses[idx];
      if (ma.lo >= ma.hi) continue;
      if (ma.lo < hi && ma.hi > lo && cfg_reach.can_reach_inst(src_si, ma.inst)) return true;
    }
    return false;
  };

  std::unordered_set<llvm::StoreInst*> dead_self_stores;
  for (const SelfStore& ss : self_stores) {
    if (!reachable_load_or_clobber_after_store(ss.si, ss.slot_lo, ss.slot_hi)) {
      dead_self_stores.insert(ss.si);
    }
  }

  if (!has_real_escape && root_dyn_geps.empty()) {
    bool erased = false;
    bool progress = true;
    while (progress) {
      progress = false;
      for (auto it = self_stores.begin(); it != self_stores.end();) {
        if (!reachable_load_or_clobber_after_store(it->si, it->slot_lo, it->slot_hi)) {
          llvm::StoreInst* dsi = it->si;
          const size_t idx = const_store_idx_map.at(dsi);
          mem_accesses[idx].lo = 1;
          mem_accesses[idx].hi = 0;
          dsi->eraseFromParent();
          it = self_stores.erase(it);
          erased = true;
          progress = true;
        } else {
          ++it;
        }
      }
      if (progress) {
        for (MemAccess& ma : mem_accesses) {
          if (ma.kind == MemAccess::Kind::Load && ma.lo < ma.hi && ma.inst->use_empty()) {
            ma.lo = 1;
            ma.hi = 0;
            ma.inst->eraseFromParent();
          }
        }
      }
    }
    if (erased) {
      ctx_.lm.run_passes("function(dce,adce)");
    }
    return;
  }

  const uint64_t top_va_off = ctx_.opts.stack_top - ctx_.arenas[ctx_.stack_alloca_idx].base_va;
  const uint64_t stack_top_off = std::min<uint64_t>(stk_size, top_va_off);
  const uint64_t init_esc_hi_from_sinks = esc_hi;

  esc_hi = std::max<uint64_t>(esc_hi, stack_top_off);
  for (const DynGepInfo& dg : root_dyn_geps) {
    esc_lo = std::min<uint64_t>(esc_lo, dg.range.getUnsignedMin().getZExtValue());
    if (dg.range.getUnsignedMax().getZExtValue() >= stack_top_off) {
      esc_hi = stk_size;
    }
  }
  if (init_esc_hi_from_sinks > stack_top_off) {
    esc_hi = stk_size;
  }
  for (const MemAccess& ma : mem_accesses) {
    if (ma.hi > stack_top_off && (!ma.is_const || ma.kind == MemAccess::Kind::Load ||
                                  ma.kind == MemAccess::Kind::ClobberRange || ma.kind == MemAccess::Kind::MemSet)) {
      esc_hi = stk_size;
      break;
    }
  }

  // Trim trailing ABI prologue `entry_reg` spills immediately below `stack_top_off`
  // when unused by loads/clobbers/escapes, so dead callee-saved pushes scalarize in `priv`.
  uint64_t trim_hi = esc_hi;
  if (esc_hi == stack_top_off) {
    while (trim_hi >= ptr_bytes_ && init_esc_hi_from_sinks <= trim_hi - ptr_bytes_ &&
           (!has_unbounded_escape || max_anchor_off <= trim_hi - ptr_bytes_)) {
      const uint64_t w_lo = trim_hi - ptr_bytes_;
      const uint64_t w_hi = trim_hi;
      bool dyn_overlap = false;
      for (const DynGepInfo& dg : root_dyn_geps) {
        if (dg.range.getUnsignedMax().getZExtValue() > w_lo) {
          dyn_overlap = true;
          break;
        }
      }
      if (dyn_overlap) break;
      bool has_entry_store = false;
      bool unsafe = false;
      for (const MemAccess& ma : mem_accesses) {
        if (ma.lo < w_hi && ma.hi > w_lo) {
          if (ma.kind == MemAccess::Kind::Store && ma.is_const && ma.is_entry_reg_store && ma.lo == w_lo &&
              ma.hi == w_hi) {
            has_entry_store = true;
          } else {
            unsafe = true;
            break;
          }
        }
      }
      if (unsafe || !has_entry_store) break;
      trim_hi -= ptr_bytes_;
    }
    esc_hi = trim_hi;
  }

  uint64_t min_live_access_lo = stk_size;
  for (const MemAccess& ma : mem_accesses) {
    if (ma.kind == MemAccess::Kind::Store) {
      auto* si = llvm::cast<llvm::StoreInst>(ma.inst);
      if (dead_self_stores.contains(si)) continue;
      if (ma.is_const && ma.is_entry_reg_store && ma.lo >= trim_hi && ma.hi <= stack_top_off) continue;
      if (ma.is_const && ma.lo >= stack_top_off && !overlaps_any_load_or_clobber(ma.lo, ma.hi)) continue;
    }
    min_live_access_lo = std::min<uint64_t>(min_live_access_lo, ma.lo);
  }

  for (unsigned iter = 0; iter < 64; ++iter) {
    const uint64_t prev_lo = esc_lo;
    const uint64_t prev_hi = esc_hi;
    const bool prev_unb = has_unbounded_escape;

    if (has_unbounded_escape) {
      esc_lo = std::min({esc_lo, min_anchor_off, min_live_access_lo});
    }
    esc_lo &= ~0xFULL;
    if (esc_lo >= esc_hi) break;

    for (const SelfStore& ss : self_stores) {
      if (ss.slot_lo < esc_hi && ss.slot_hi > esc_lo) {
        if (ss.val_range.has_value() && !ss.val_range->isEmptySet() && !ss.val_range->isFullSet() &&
            !ss.val_range->isWrappedSet() && !ss.val_range->getSignedMin().isNegative() &&
            ss.val_range->getUnsignedMax().ule(stk_size)) {
          esc_lo = std::min<uint64_t>(esc_lo, ss.val_range->getUnsignedMin().getZExtValue());
          const uint64_t vmax = ss.val_range->getUnsignedMax().getZExtValue();
          if (vmax >= stack_top_off) {
            esc_hi = stk_size;
          } else {
            esc_hi = std::max<uint64_t>(esc_hi, vmax);
          }
        } else {
          has_unbounded_escape = true;
        }
      }
    }
    for (const MemAccess& ma : mem_accesses) {
      if (!ma.is_const) continue;
      if (ma.lo < esc_hi && ma.hi > esc_lo) {
        esc_lo = std::min<uint64_t>(esc_lo, ma.lo);
        esc_hi = std::min<uint64_t>(stk_size, std::max<uint64_t>(esc_hi, ma.hi));
      }
    }
    esc_lo &= ~0xFULL;
    if (esc_lo == prev_lo && esc_hi == prev_hi && has_unbounded_escape == prev_unb) break;
  }

  if (esc_lo >= esc_hi) return;

  // Phase 4: Partition constant accesses strictly outside `[esc_lo, esc_hi)` into `priv_ai`,
  // erase dead self-stores outside `[esc_lo, esc_hi)`, and keep `[esc_lo, esc_hi)` + dynamic accesses
  // in `esc_ai` (`%karyo_cstack_frame`).
  std::vector<MemAccess> esc_accesses;
  std::vector<MemAccess> priv_accesses;
  std::vector<llvm::StoreInst*> erase_dead_stores;
  uint64_t priv_lo = stk_size;
  uint64_t priv_hi = 0;

  for (const MemAccess& ma : mem_accesses) {
    if (!ma.is_const) continue;
    const bool inside_esc = (ma.lo < esc_hi && ma.hi > esc_lo);
    if (inside_esc) {
      esc_accesses.push_back(ma);
    } else if (ma.kind == MemAccess::Kind::Store && dead_self_stores.contains(llvm::cast<llvm::StoreInst>(ma.inst))) {
      erase_dead_stores.push_back(llvm::cast<llvm::StoreInst>(ma.inst));
    } else {
      priv_accesses.push_back(ma);
      priv_lo = std::min<uint64_t>(priv_lo, ma.lo);
      priv_hi = std::max<uint64_t>(priv_hi, ma.hi);
    }
  }

  if (esc_lo == 0 && esc_hi == stk_size && priv_accesses.empty() && erase_dead_stores.empty()) {
    return;
  }

  const uint64_t esc_sz = esc_hi - esc_lo;
  llvm::IRBuilder<> eb(stk_alloca);
  auto* esc_ai = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, esc_sz), nullptr, "karyo_cstack_frame");
  esc_ai->setAlignment(llvm::Align(16));
  eb.CreateMemSet(esc_ai, llvm::ConstantInt::get(i8_ty, 0), esc_sz, llvm::Align(16));

  llvm::AllocaInst* priv_ai = nullptr;
  if (!priv_accesses.empty()) {
    priv_lo &= ~0xFULL;
    const uint64_t priv_sz = priv_hi - priv_lo;
    priv_ai = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, priv_sz), nullptr, "karyo_cstack_priv");
    priv_ai->setAlignment(llvm::Align(16));
    eb.CreateMemSet(priv_ai, llvm::ConstantInt::get(i8_ty, 0), priv_sz, llvm::Align(16));
  }

  auto retarget_mem_access = [&](const MemAccess& ma, llvm::AllocaInst* ai, uint64_t base_off) {
    llvm::IRBuilder<> mb(ma.inst);
    llvm::Value* gep = mb.CreateInBoundsGEP(i8_ty, ai, llvm::ConstantInt::get(i64_ty, ma.lo - base_off));
    unsigned ptr_op = 0;
    if (ma.kind == MemAccess::Kind::Load) {
      ptr_op = llvm::LoadInst::getPointerOperandIndex();
    } else if (ma.kind == MemAccess::Kind::Store) {
      ptr_op = llvm::StoreInst::getPointerOperandIndex();
    } else {
      ptr_op = 0;  // MemSet dest or clobber_range arg 0
    }
    ma.inst->setOperand(ptr_op, gep);
  };

  for (const MemAccess& ma : esc_accesses) {
    retarget_mem_access(ma, esc_ai, esc_lo);
  }
  for (const MemAccess& ma : priv_accesses) {
    retarget_mem_access(ma, priv_ai, priv_lo);
  }
  for (llvm::StoreInst* dsi : erase_dead_stores) {
    dsi->eraseFromParent();
  }

  for (const DynGepInfo& dg : root_dyn_geps) {
    llvm::Value* idx = dg.gep->getOperand(1);
    int64_t delta = static_cast<int64_t>(dg.parent_const_off) - static_cast<int64_t>(esc_lo);
    llvm::Value* new_idx = idx;
    if (delta != 0) {
      llvm::IRBuilder<> gb(dg.gep);
      new_idx = gb.CreateAdd(idx, llvm::ConstantInt::get(idx->getType(), static_cast<uint64_t>(delta)));
    }
    dg.gep->setOperand(0, esc_ai);
    dg.gep->setOperand(1, new_idx);
  }

  for (const PtiRootInfo& pr : pti_roots) {
    if (!pr.is_const) continue;
    pr.pti->setOperand(0, esc_ai);
    int64_t delta = static_cast<int64_t>(pr.const_off) - static_cast<int64_t>(esc_lo);
    if (delta != 0) {
      llvm::IRBuilder<> pb(pr.pti->getNextNode());
      llvm::Value* adj = pb.CreateAdd(pr.pti, llvm::ConstantInt::get(pr.pti->getType(), static_cast<uint64_t>(delta)));
      pr.pti->replaceUsesWithIf(adj, [&](llvm::Use& u) { return u.getUser() != adj; });
    }
  }

  for (llvm::MemSetInst* msi : whole_memsets) {
    msi->eraseFromParent();
  }
  // Tear down old constant GEPs and BitCasts bottom-up once all leaves are rewired.
  for (auto it = dead_ptr_casts_or_geps.rbegin(); it != dead_ptr_casts_or_geps.rend(); ++it) {
    if ((*it)->use_empty()) (*it)->eraseFromParent();
  }
  bool erased_any = true;
  while (erased_any) {
    erased_any = false;
    for (auto it = dead_ptr_casts_or_geps.rbegin(); it != dead_ptr_casts_or_geps.rend(); ++it) {
      if (*it && (*it)->getParent() && (*it)->use_empty()) {
        (*it)->eraseFromParent();
        *it = nullptr;
        erased_any = true;
      }
    }
  }
  if (stk_alloca->use_empty()) {
    stk_alloca->eraseFromParent();
  }

  arena_allocas_[ctx_.stack_alloca_idx] = esc_ai;
  ctx_.arenas[ctx_.stack_alloca_idx].base_va += esc_lo;
  ctx_.arenas[ctx_.stack_alloca_idx].size = esc_sz;
  ctx_.arenas[ctx_.stack_alloca_idx].name = esc_ai->getName().str();
  ctx_.lm.run_passes("function(instcombine,dce,adce)");
}

bool ConcolicPostOptimizer::resolve_folded_constant_indirect_calls() {
  if (!fn_ || fn_->empty()) return false;
  auto* iptr_ty = llvm::Type::getIntNTy(*lctx_, ptr_bits_);

  struct FoldedSentinelSite {
    llvm::BasicBlock* bb = nullptr;
    llvm::CallInst* ji_call = nullptr;
    llvm::WeakVH keep_ret;
    llvm::Value* ret_val = nullptr;
    std::string site_bname;
  };
  std::vector<llvm::CallInst*> to_erase;
  std::vector<FoldedSentinelSite> folded_sentinels;
  std::vector<llvm::WeakVH> maybe_dead_ptrs;
  std::unordered_set<std::string> candidate_sentinel_sites;
  const VA ptr_mask = (ptr_bits_ == 64) ? ~0ULL : static_cast<VA>(~uint32_t{0});
  const VA sentinel_masked = ctx_.opts.sentinel_va & ptr_mask;
  bool changed = false;

  auto find_keep_ret_for = [&](llvm::CallInst* ji_call) -> llvm::CallInst* {
    std::optional<uint64_t> want_sid;
    if (ji_call->arg_size() >= 3) {
      if (auto* sci = llvm::dyn_cast<llvm::ConstantInt>(ji_call->getArgOperand(2)); sci && sci->getBitWidth() <= 64) {
        want_sid = sci->getZExtValue();
      }
    }
    auto scan_block = [&](llvm::BasicBlock* cur_bb, llvm::Instruction* before_inst) -> llvm::CallInst* {
      auto it = before_inst ? before_inst->getIterator() : cur_bb->end();
      while (it != cur_bb->begin()) {
        --it;
        auto* ci = llvm::dyn_cast<llvm::CallInst>(&*it);
        if (!ci || !ci->getCalledFunction() || ci->getCalledFunction()->getName() != intrinsics::kSymKeepRet ||
            ci->arg_size() < 2) {
          continue;
        }
        if (!want_sid.has_value()) return ci;
        if (auto* sci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(0));
            sci && sci->getBitWidth() <= 64 && sci->getZExtValue() == *want_sid) {
          return ci;
        }
      }
      return nullptr;
    };
    if (auto* hit = scan_block(ji_call->getParent(), ji_call)) return hit;
    llvm::BasicBlock* pred = ji_call->getParent()->getUniquePredecessor();
    for (int hop = 0; hop < 4 && pred; ++hop) {
      if (auto* hit = scan_block(pred, nullptr)) return hit;
      pred = pred->getUniquePredecessor();
    }
    return nullptr;
  };

  const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(*fn_, ctx_.arch);
  for (llvm::BasicBlock& bb : *fn_) {
    for (llvm::Instruction& inst : bb) {
      auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!call) continue;
      if (call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect &&
          call->arg_size() >= 1) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
            ci && ci->getBitWidth() <= 64 && (ci->getZExtValue() & ptr_mask) == sentinel_masked) {
          llvm::CallInst* keep_ret = find_keep_ret_for(call);
          if (keep_ret && keep_ret->getArgOperand(1)->getType() == fn_->getReturnType()) {
            std::string bname;
            if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
              if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
                bname = mds->getString().str();
              }
            }
            folded_sentinels.push_back(
                FoldedSentinelSite{&bb, call, llvm::WeakVH(keep_ret), keep_ret->getArgOperand(1), std::move(bname)});
            changed = true;
          }
        }
        continue;
      }
      if (call->getCalledFunction() != nullptr) continue;
      if (call->getType() != iptr_ty && !(ctx_.arch == Arch::X86 && call->getType()->isIntegerTy(64))) continue;
      llvm::Value* callee = call->getCalledOperand();
      if (!callee || llvm::Operator::getOpcode(callee) != llvm::Instruction::IntToPtr) continue;
      VA target = 0;
      llvm::LoadInst* iat_load = nullptr;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(llvm::cast<llvm::Operator>(callee)->getOperand(0))) {
        if (ci->getBitWidth() > 64) continue;
        target = ci->getZExtValue();
      } else {
        ResolvedIATTarget iat_res = karyo::resolve_iat_load_target(callee, mod_->getDataLayout(), ctx_.arch,
                                                                   ctx_.iat_imports, ctx_.synth_imports);
        if (!iat_res.binding) continue;
        if (iat_res.load_inst && target_writes.may_alias(iat_res.load_inst, iat_res.binding->iat_va, ptr_bytes_)) {
          continue;
        }
        target = iat_res.binding->synth_va;
        iat_load = const_cast<llvm::LoadInst*>(iat_res.load_inst);
      }
      auto opt_eff = ctx_.classify_external_target ? ctx_.classify_external_target(target) : std::nullopt;
      if (!opt_eff || opt_eff->symbol_name.empty()) continue;
      const CallEffect& eff = *opt_eff;

      llvm::Type* ret_ty = resolve_call_ret_ty(ctx_.arch, eff.ret_bits, *lctx_, iptr_ty);
      if (call->getType() != ret_ty) continue;

      int arity = eff.arity;
      llvm::Function* existing = mod_->getFunction(eff.symbol_name);
      if (existing) {
        if (existing->getReturnType() != ret_ty || existing->isVarArg()) continue;
        bool sig_ok = true;
        for (const llvm::Argument& arg : existing->args()) {
          if (arg.getType() != iptr_ty) {
            sig_ok = false;
            break;
          }
        }
        if (!sig_ok) continue;
        arity = static_cast<int>(existing->arg_size());
      } else if (arity < 0) {
        arity = static_cast<int>(call->arg_size());
      }
      if (arity < 0 || arity > (kMaxCallArity + 2) || static_cast<unsigned>(arity) > call->arg_size()) continue;

      llvm::CallingConv::ID x86_cc = call->getCallingConv();
      if (ctx_.arch == Arch::X86) {
        if (existing && !existing->use_empty()) {
          x86_cc = existing->getCallingConv();
        } else {
          uint32_t tmp_pop = eff.stdcall_pop_bytes;
          int reg_cnt = 0;
          map_x86_calling_conv(eff.calling_conv, x86_cc, tmp_pop, x86_cc, reg_cnt);
          finalize_x86_calling_conv(eff.calling_conv, arity, /*allow_synth_pop=*/false, tmp_pop, x86_cc, reg_cnt);
        }
      }

      bool args_ok = true;
      std::vector<llvm::Value*> call_args;
      call_args.reserve(static_cast<size_t>(arity));
      for (int a = 0; a < arity; ++a) {
        llvm::Value* av = call->getArgOperand(static_cast<unsigned>(a));
        if (av->getType() != iptr_ty) {
          args_ok = false;
          break;
        }
        call_args.push_back(av);
      }
      if (!args_ok) continue;

      std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
      auto* ext_ty = llvm::FunctionType::get(ret_ty, arg_tys, false);
      auto ext_fn = mod_->getOrInsertFunction(eff.symbol_name, ext_ty);
      if (ctx_.arch == Arch::X86 && x86_cc != llvm::CallingConv::C) {
        if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
            fdecl && (!existing || existing->use_empty())) {
          fdecl->setCallingConv(x86_cc);
          if (x86_cc == llvm::CallingConv::X86_FastCall) {
            const unsigned reg_n = static_cast<unsigned>(std::min<int>(arity, 2));
            for (unsigned ai = 0; ai < reg_n; ++ai) {
              fdecl->addParamAttr(ai, llvm::Attribute::InReg);
            }
          }
        }
      }

      llvm::IRBuilder<> B(call);
      llvm::CallInst* repl = B.CreateCall(ext_fn, call_args);
      if (ctx_.arch == Arch::X86 && x86_cc != llvm::CallingConv::C) {
        repl->setCallingConv(x86_cc);
      } else if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
                 fdecl && fdecl->getCallingConv() != llvm::CallingConv::C) {
        repl->setCallingConv(fdecl->getCallingConv());
      }
      if (ctx_.arch == Arch::X86 && repl->getCallingConv() == llvm::CallingConv::X86_FastCall) {
        const unsigned reg_n = static_cast<unsigned>(std::min<size_t>(repl->arg_size(), 2));
        for (unsigned ai = 0; ai < reg_n; ++ai) {
          repl->addParamAttr(ai, llvm::Attribute::InReg);
        }
      }
      if (eff.is_noreturn) {
        if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
          fdecl->setDoesNotReturn();
        }
        repl->setDoesNotReturn();
      }
      call->replaceAllUsesWith(repl);
      to_erase.push_back(call);
      if (auto* itp = llvm::dyn_cast<llvm::Instruction>(callee)) {
        maybe_dead_ptrs.push_back(itp);
      }
      if (iat_load) {
        maybe_dead_ptrs.push_back(iat_load);
        if (auto* ptr_itp = llvm::dyn_cast<llvm::Instruction>(iat_load->getPointerOperand())) {
          maybe_dead_ptrs.push_back(ptr_itp);
        }
      }
      if (!eff.symbol_name.starts_with(intrinsics::kSymIatPrefix) &&
          !eff.symbol_name.starts_with(intrinsics::kSymVaPrefix)) {
        result_.auto_bound_syms[eff.symbol_name] = target;
      }
      changed = true;
    }
  }

  if (!changed) return false;
  for (llvm::CallInst* c : to_erase) {
    c->eraseFromParent();
  }
  for (const FoldedSentinelSite& fs : folded_sentinels) {
    if (!fs.bb || !fs.ji_call || fs.ji_call->getParent() != fs.bb) continue;
    if (fs.bb->getTerminator()) {
      llvm::SmallVector<llvm::BasicBlock*, 4> succs(llvm::successors(fs.bb));
      for (llvm::BasicBlock* s : succs) {
        s->removePredecessor(fs.bb);
      }
    }
    while (!fs.bb->empty()) {
      llvm::Instruction* last = &fs.bb->back();
      bool done = (last == fs.ji_call);
      if (!last->getType()->isVoidTy()) {
        last->replaceAllUsesWith(llvm::PoisonValue::get(last->getType()));
      }
      last->eraseFromParent();
      if (done) break;
    }
    llvm::IRBuilder<> rb(fs.bb);
    rb.CreateRet(fs.ret_val);
    if (auto* kr = llvm::dyn_cast_or_null<llvm::CallInst>(fs.keep_ret); kr && kr->getParent()) {
      kr->eraseFromParent();
    }
    if (!fs.site_bname.empty()) {
      candidate_sentinel_sites.insert(fs.site_bname);
    }
  }
  if (!candidate_sentinel_sites.empty()) {
    std::unordered_set<std::string> surviving_sites;
    for (llvm::BasicBlock& bb : *fn_) {
      for (llvm::Instruction& inst : bb) {
        auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != intrinsics::kJumpIndirect) {
          continue;
        }
        if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
          if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
            surviving_sites.insert(mds->getString().str());
          }
        }
      }
    }
    for (const std::string& bn : candidate_sentinel_sites) {
      if (surviving_sites.contains(bn)) {
        result_.partial_sentinel_sites.insert(bn);
      } else {
        result_.resolved_sentinel_sites.insert(bn);
      }
    }
  }
  if (auto* jfn = mod_->getFunction(intrinsics::kJumpIndirect); jfn && jfn->use_empty()) {
    jfn->eraseFromParent();
  }
  for (const llvm::WeakVH& vh : maybe_dead_ptrs) {
    if (auto* p = llvm::dyn_cast_or_null<llvm::Instruction>(vh); p && p->use_empty()) {
      p->eraseFromParent();
    }
  }
  if (!ctx_.existing_bound_syms.empty() || !result_.auto_bound_syms.empty()) {
    std::unordered_map<std::string, VA> merged_syms = ctx_.existing_bound_syms;
    for (const auto& [sym, va] : result_.auto_bound_syms) {
      merged_syms[sym] = va;
    }
    auto* nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdExternSyms);
    nmd->clearOperands();
    auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
    for (const auto& [sym, va] : merged_syms) {
      llvm::Metadata* ops[2] = {llvm::MDString::get(*lctx_, sym),
                                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))};
      nmd->addOperand(llvm::MDNode::get(*lctx_, ops));
    }
  }
  return true;
}

}  // namespace karyo::concolic
