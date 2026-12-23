#include "post_opt.hpp"

#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>

#include <algorithm>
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

void ConcolicPostOptimizer::promote_all_arenas(bool allow_create_new) {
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
                                 /*assume_isolated=*/ctx_.arenas[i].assume_isolated);
    if (allow_create_new && !live_arena_alloca(i)) {
      for (auto& I : fn_->getEntryBlock()) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == aname) {
          arena_allocas_[i] = ai;
          break;
        }
      }
    }
  }
}

std::vector<llvm::WeakVH> ConcolicPostOptimizer::anchor_arena_allocas() {
  std::vector<llvm::WeakVH> anchors;
  llvm::FunctionCallee keep_fn;
  for (size_t i = 0; i < arena_allocas_.size(); ++i) {
    if (auto* ai = live_arena_alloca(i)) {
      if (!keep_fn) {
        auto* keep_ty =
            llvm::FunctionType::get(llvm::Type::getVoidTy(*lctx_), {llvm::PointerType::get(*lctx_, 0)}, false);
        keep_fn = mod_->getOrInsertFunction(intrinsics::kSymKeepArena, keep_ty);
      }
      llvm::IRBuilder<> kb(ai->getNextNode());
      anchors.push_back(kb.CreateCall(keep_fn, {ai}));
    }
  }
  return anchors;
}

void ConcolicPostOptimizer::unanchor_arena_allocas(const std::vector<llvm::WeakVH>& anchors) {
  for (const llvm::WeakVH& vh : anchors) {
    if (auto* kc = llvm::dyn_cast_or_null<llvm::CallInst>(vh); kc && kc->getParent()) {
      kc->eraseFromParent();
    }
  }
  if (auto* kf = mod_->getFunction(intrinsics::kSymKeepArena); kf && kf->use_empty()) {
    kf->eraseFromParent();
  }
}

void ConcolicPostOptimizer::sync_local_frame_metadata() {
  // Synchronize or drop `!karyo.local_frame`: if SROA already split/eliminated `%karyo_cstack`
  // without materializing a compacted frame alloca, clear stale uncompacted `[cand_lo, cand_hi)` bounds;
  // drop `!karyo.local_frame` entirely from pure scalar functions.
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdLocalFrame); nmd && nmd->getNumOperands() > 0) {
    bool has_named_frame = false;
    if (auto* md = nmd->getOperand(0); md && md->getNumOperands() >= 5) {
      if (auto* nm = llvm::dyn_cast_or_null<llvm::MDString>(md->getOperand(4).get()); nm && !nm->getString().empty()) {
        has_named_frame = true;
      }
    }
    bool keep_md = has_named_frame;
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
    } else if (!has_named_frame &&
               (ctx_.stack_alloca_idx < 0 || !live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx)))) {
      if (auto* md = nmd->getOperand(0); md && md->getNumOperands() >= 5) {
        auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
        nmd->setOperand(0, llvm::MDNode::get(*lctx_, {md->getOperand(0).get(), md->getOperand(1).get(),
                                                      llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, 0)),
                                                      llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, 0)),
                                                      llvm::MDString::get(*lctx_, "")}));
      }
    }
  }
}

PostOptResult ConcolicPostOptimizer::run_regs_only() {
  result_ = PostOptResult{};
  if (!fn_ || fn_->empty()) return std::move(result_);
  std::vector<llvm::WeakVH> anchors = anchor_arena_allocas();
  ctx_.lm.run_passes("function(sroa,simplifycfg)");
  unanchor_arena_allocas(anchors);
  if (!ctx_.opts.post_opt.keep_site_bundles && passes::strip_site_bundles(*mod_) > 0) {
    ctx_.lm.run_passes("function(dce,adce)");
  }
  return std::move(result_);
}

PostOptResult ConcolicPostOptimizer::run_minimal() {
  result_ = PostOptResult{};
  if (!fn_ || fn_->empty()) return std::move(result_);

  // 1. Promote constant overlay reads and configured arenas.
  passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
  promote_all_arenas(/*allow_create_new=*/true);

  // 2. Anchor arena allocas, run lightweight SROA + SimplifyCFG to eliminate register/flag allocas,
  // unanchor, and re-home dynamic stack-provenance accesses.
  std::vector<llvm::WeakVH> anchors = anchor_arena_allocas();
  ctx_.lm.run_passes("function(sroa,simplifycfg)", &ctx_.overlay);
  unanchor_arena_allocas(anchors);
  if (ctx_.opts.post_opt.attach_dynamic_arena_accesses) {
    attach_provenance_stack_accesses();
    promote_all_arenas(/*allow_create_new=*/true);
  }

  // 3. Attach `!karyo.local_frame` and localize synthetic stack accesses.
  remap_ext_stack_helpers_and_frame();

  // 4. Run custom pipeline or lightweight single-pass cleanup (skipping full MBA/GVN/O3 rounds).
  const std::string pipe = ctx_.opts.post_opt.pipeline.empty()
                               ? "cleanup_split_phis,function(early-cse,instcombine<max-iterations=4>,adce,simplifycfg)"
                               : ctx_.opts.post_opt.pipeline;
  ctx_.lm.run_passes(pipe, &ctx_.overlay);

  // 5. Resolve folded constant indirect calls, strip site bundles if requested, and sync metadata.
  bool post_clean = resolve_folded_constant_indirect_calls();
  if (!ctx_.opts.post_opt.keep_site_bundles) {
    post_clean |= (passes::strip_site_bundles(*mod_) > 0);
  }
  if (post_clean) {
    ctx_.lm.run_passes("dce,adce,simplifycfg", &ctx_.overlay);
  }
  sync_local_frame_metadata();
  return std::move(result_);
}

PostOptResult ConcolicPostOptimizer::run_full() {
  result_ = PostOptResult{};
  if (!fn_ || fn_->empty()) return std::move(result_);

  // PE IAT slots are marked `MemoryMutability::Volatile` in `PEImage::load_bytes`, so
  // constant-folding passes naturally preserve data loads from `[__imp_Foo]` without
  // mutating or cloning `ctx_.overlay`.
  // Promote already-constant `addrspace(1)` accesses into existing arenas BEFORE anchoring
  // and Round-1 SROA so SROA never drops stores whose loads are still in `addrspace(1)`.
  passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
  promote_all_arenas(/*allow_create_new=*/true);

  auto run_pre_gvn_lut_rounds = [&]() {
    // Fold constant-overlay LUT cones after arena unanchoring, stack forwarding, and dead-store
    // elimination have stripped dead VM-stack loads, and strictly before `instcombine` PHI-load
    // sinking or `gvn` PRE (`phi ptr addrspace(1)`).
    ctx_.lm.run_passes("function(sroa,early-cse,instsimplify,dse,adce,simplifycfg)", &ctx_.overlay);
    passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
    constexpr const char* kIterPipe =
        "function(early-cse,instsimplify,dse,adce,simplifycfg),mba_simplify,branch_cond_prop,finite_set_prop";
    for (int round = 0; round < 6; ++round) {
      if (passes::fold_luts(*mod_, ctx_.arch, &ctx_.overlay) == 0) break;
      ctx_.lm.run_passes(kIterPipe, &ctx_.overlay);
      passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
    }
  };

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

  std::vector<llvm::WeakVH> keep_calls;
  if (ctx_.opts.post_opt.attach_dynamic_arena_accesses && has_as1_mem) {
    keep_calls = anchor_arena_allocas();
  }

  // Guard entry-block arena-initializer `llvm.memcpy.p0.p1` calls as volatile until the final
  // `promote_all_arenas(false)` finishes so Round-1 `instcombine` cannot lower them into
  // `addrspace(1)` loads that `promote_memory_arena` would rewrite into uninitialized self-loads.
  std::vector<llvm::WeakVH> guarded_init_memcpys;
  {
    llvm::DenseSet<const llvm::AllocaInst*> non_stack_arenas;
    for (size_t i = 0; i < arena_allocas_.size(); ++i) {
      if (static_cast<int>(i) == ctx_.stack_alloca_idx) continue;
      if (auto* ai = live_arena_alloca(i)) {
        non_stack_arenas.insert(ai);
      }
    }
    if (!non_stack_arenas.empty()) {
      for (llvm::Instruction& I : fn_->getEntryBlock()) {
        auto* mci = llvm::dyn_cast<llvm::MemCpyInst>(&I);
        if (!mci || mci->isVolatile() || mci->getSourceAddressSpace() != kTargetAS ||
            mci->getDestAddressSpace() != ir::kLocalAS) {
          continue;
        }
        const llvm::Value* dst_base = llvm::getUnderlyingObject(mci->getRawDest(), 32);
        if (auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(dst_base); ai && non_stack_arenas.contains(ai)) {
          mci->setVolatile(llvm::ConstantInt::getTrue(*lctx_));
          guarded_init_memcpys.push_back(mci);
        }
      }
    }
  }

  // Round 1: Collapse straight-line handler blocks + SROA on unanchored register/local allocas.
  // When `fold_luts_before_gvn` is enabled, substitute `instsimplify` for `instcombine` until the
  // Round-2 pre-GVN LUT sweep finishes (so diamond/switch LUT loads are never sunk across PHIs
  // before `fold_luts`, while avoiding running `fold_luts` before dead stack stores are stripped).
  if (ctx_.opts.post_opt.fold_luts_before_gvn) {
    ctx_.lm.run_passes("simplifycfg,sroa,early-cse,partial_reg_cleanup,mba_simplify,instsimplify,simplifycfg,adce",
                       &ctx_.overlay);
  } else {
    ctx_.lm.run_passes(
        "simplifycfg,sroa,early-cse,partial_reg_cleanup,instcombine,mba_simplify,instcombine,simplifycfg,adce",
        &ctx_.overlay);
  }

  // Promote newly-simplified constant and bounded `addrspace(1)` accesses into still-live arenas
  // BEFORE attaching provenance-based dynamic stack accesses.
  passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
  promote_all_arenas(/*allow_create_new=*/false);

  bool stk_dyn_used = false;
  if (ctx_.opts.post_opt.attach_dynamic_arena_accesses) {
    stk_dyn_used = attach_provenance_stack_accesses();
    promote_all_arenas(/*allow_create_new=*/true);
  }
  unanchor_arena_allocas(keep_calls);

  bool stk_has_pti = false;
  bool stk_has_direct_ptr_escape = false;
  if (ctx_.stack_alloca_idx >= 0) {
    if (auto* stk_alloca = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx))) {
      const llvm::Function* clob_fn = mod_->getFunction(intrinsics::kClobberRange);
      std::vector<const llvm::Value*> pwork{stk_alloca};
      llvm::DenseSet<const llvm::Value*> pseen{stk_alloca};
      while (!pwork.empty() && !stk_has_pti && !stk_has_direct_ptr_escape) {
        const llvm::Value* cur = pwork.back();
        pwork.pop_back();
        for (const llvm::Use& use : cur->uses()) {
          const llvm::User* u = use.getUser();
          if (llvm::isa<llvm::PtrToIntInst>(u)) {
            stk_has_pti = true;
            break;
          }
          if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(u)) {
            if (!llvm::isa<llvm::IntrinsicInst>(ci) && (!clob_fn || ci->getCalledFunction() != clob_fn) &&
                !ci->isCallee(&use) && use.getOperandNo() < ci->arg_size()) {
              stk_has_direct_ptr_escape = true;
              break;
            }
          }
          if ((llvm::isa<llvm::GetElementPtrInst>(u) || llvm::isa<llvm::BitCastInst>(u) ||
               llvm::isa<llvm::SelectInst>(u)) &&
              pseen.insert(u).second) {
            pwork.push_back(u);
          }
        }
      }
    }
  }
  if (stk_dyn_used || stk_has_pti || stk_has_direct_ptr_escape) {
    passes::forward_alloca_loads(*mod_);
    passes::eliminate_dead_alloca_stores(*mod_);
    ctx_.lm.run_passes(
        ctx_.opts.post_opt.fold_luts_before_gvn ? "function(instsimplify,dce,adce)" : "function(instcombine,dce,adce)",
        &ctx_.overlay);
    partition_and_compact_stack_arena();
  }

  // Promote any remaining constant `addrspace(1)` accesses into still-live arenas and
  // fold Constant `OverlayMap` loads (never recreating an already-scalarized zero-init arena).
  passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
  promote_all_arenas(/*allow_create_new=*/false);

  // Restore non-volatile semantics on guarded entry arena initializers so Round-2/3 SROA and DSE
  // can lower live initializers and eliminate dead ones when overwritten before being read.
  for (const llvm::WeakVH& vh : guarded_init_memcpys) {
    if (auto* mci = llvm::dyn_cast_or_null<llvm::MemCpyInst>(vh); mci && mci->getParent()) {
      mci->setVolatile(llvm::ConstantInt::getFalse(*lctx_));
    }
  }

  // Once Round-1 anchors are gone, eliminate dead stores and dead loads on unescaped arenas
  // so dead `@karyo.intrinsic.clobber_range` calls can be pruned before Round-2 SROA.
  if (auto* cf = mod_->getFunction(intrinsics::kClobberRange); cf && !cf->use_empty()) {
    ctx_.lm.run_passes("function(dse,adce)", &ctx_.overlay);
    passes::prune_dead_clobber_ranges(*mod_);
  }

  // Round 2: SROA on `%vmctx` & `%karyo_cstack` + byte-granular forwarding + DSE + GVN + MBA.
  passes::forward_alloca_loads(*mod_);
  passes::eliminate_dead_alloca_stores(*mod_);
  if (ctx_.opts.post_opt.fold_luts_before_gvn) {
    // Run the pre-GVN LUT sweep after arena unanchoring, stack forwarding, and dead-store
    // elimination — and strictly before the first `instcombine` / `gvn` pass.
    run_pre_gvn_lut_rounds();
  }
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
          ? (ctx_.opts.post_opt.fold_luts_before_gvn
                 ? "cleanup_split_phis,default<O3>,fold_luts,adce,mba_simplify,flag_compare_fold,branch_cond_prop,"
                   "finite_set_prop,adce"
                 : "cleanup_split_phis,default<O3>,mba_simplify,flag_compare_fold,branch_cond_prop,"
                   "finite_set_prop,adce")
          : ctx_.opts.post_opt.pipeline;
  ctx_.lm.run_passes(round3_pipe, &ctx_.overlay);
  bool byte_changed = false;
  if (ctx_.stack_alloca_idx >= 0) {
    if (auto* sa = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx));
        sa && (sa->getName() == "karyo_cstack" || sa->getName() == "karyo_cstack_frame")) {
      if (partition_and_compact_stack_arena()) {
        byte_changed = true;
      }
    }
  }
  byte_changed |= (passes::scalarize_allocas(*mod_) > 0);
  byte_changed |= (passes::forward_alloca_loads(*mod_) > 0);
  byte_changed |= (passes::eliminate_dead_alloca_stores(*mod_) > 0);
  if (byte_changed) {
    ctx_.lm.run_passes(round3_pipe, &ctx_.overlay);
  }
  bool post_clean = resolve_folded_constant_indirect_calls();
  if (!ctx_.opts.post_opt.keep_site_bundles) {
    post_clean |= (passes::strip_site_bundles(*mod_) > 0);
  }
  if (post_clean) {
    ctx_.lm.run_passes("dce,adce,simplifycfg", &ctx_.overlay);
  }
  if (passes::localize_stack_frame(*mod_, ctx_.arch) > 0) {
    ctx_.lm.run_passes("function(instcombine,dce,adce)", &ctx_.overlay);
  }
  sync_local_frame_metadata();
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

  ir::AllocaProvenanceOptions opts;
  opts.max_bounded_offset = ctx_.arenas[ctx_.stack_alloca_idx].size;
  if (ctx_.opts.stack_top >= ctx_.arenas[ctx_.stack_alloca_idx].base_va) {
    opts.caller_frame_min_offset =
        static_cast<int64_t>(ctx_.opts.stack_top - ctx_.arenas[ctx_.stack_alloca_idx].base_va);
  }
  return passes::attach_provenance_alloca_accesses(*fn_, stk_alloca, ctx_.arch, opts) > 0;
}

bool ConcolicPostOptimizer::partition_and_compact_stack_arena() {
  if (ctx_.stack_alloca_idx < 0) return false;
  llvm::AllocaInst* stk_alloca = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx));
  if (!stk_alloca) return false;
  const std::string old_stk_name = stk_alloca->getName().str();
  if (old_stk_name != "karyo_cstack" && old_stk_name != "karyo_cstack_frame") return false;

  passes::StackCompactionOptions opts;
  opts.target_alloca_name = old_stk_name;
  opts.arena_base = ctx_.arenas[ctx_.stack_alloca_idx].base_va;
  opts.stack_top = ctx_.opts.stack_top;
  opts.call_ret_push_stores = &ctx_.call_ret_push_stores;

  passes::StackCompactionResult res = passes::compact_stack_frame_in_func(*fn_, ctx_.arch, opts);
  if (!res.changed) return false;

  if (!res.new_frame_alloca) {
    ctx_.lm.run_passes("function(dce,adce)");
    return true;
  }

  arena_allocas_[ctx_.stack_alloca_idx] = res.new_frame_alloca;
  ctx_.arenas[ctx_.stack_alloca_idx].base_va += res.esc_lo;
  ctx_.arenas[ctx_.stack_alloca_idx].size = res.esc_sz;
  ctx_.arenas[ctx_.stack_alloca_idx].name = res.new_frame_alloca->getName().str();

  // Keep `!karyo.local_frame` synchronized with the compacted frame bounds and alloca name
  // when compaction runs after `remap_ext_stack_helpers_and_frame()`.
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdLocalFrame); nmd && nmd->getNumOperands() > 0) {
    if (auto* md = nmd->getOperand(0); md && md->getNumOperands() >= 5) {
      auto* nm = llvm::dyn_cast_or_null<llvm::MDString>(md->getOperand(4).get());
      if (nm && (nm->getString().empty() || nm->getString() == old_stk_name)) {
        auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
        const VA new_lo = ctx_.arenas[ctx_.stack_alloca_idx].base_va;
        const VA new_hi = new_lo + res.esc_sz;
        llvm::StringRef new_name = nm->getString().empty() ? llvm::StringRef("") : res.new_frame_alloca->getName();
        nmd->setOperand(
            0, llvm::MDNode::get(*lctx_, {md->getOperand(0).get(), md->getOperand(1).get(),
                                          llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, new_lo)),
                                          llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, new_hi)),
                                          llvm::MDString::get(*lctx_, new_name)}));
      }
    }
  }

  ctx_.lm.run_passes("function(instcombine,dce,adce)");
  return true;
}

bool ConcolicPostOptimizer::resolve_folded_constant_indirect_calls() {
  if (!fn_ || fn_->empty()) return false;
  auto* iptr_ty = llvm::Type::getIntNTy(*lctx_, ptr_bits_);

  struct FoldedSentinelSite {
    llvm::BasicBlock* bb = nullptr;
    llvm::CallInst* ji_call = nullptr;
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

  const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(*fn_, ctx_.arch);
  for (llvm::BasicBlock& bb : *fn_) {
    for (llvm::Instruction& inst : bb) {
      auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!call) continue;
      if (call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect &&
          call->arg_size() >= 1) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
            ci && ci->getBitWidth() <= 64 && (ci->getZExtValue() & ptr_mask) == sentinel_masked) {
          if (auto bundle = call->getOperandBundle(intrinsics::kBundleSiteRet); bundle && bundle->Inputs.size() == 1) {
            llvm::Value* rv = bundle->Inputs[0].get();
            if (rv && rv->getType() == fn_->getReturnType()) {
              std::string bname;
              if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
                if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
                  bname = mds->getString().str();
                }
              }
              folded_sentinels.push_back(FoldedSentinelSite{&bb, call, rv, std::move(bname)});
              changed = true;
            }
          }
        }
        continue;
      }
      if (call->getCalledFunction() != nullptr) continue;
      if (call->getType() != iptr_ty && !(ctx_.arch == Arch::X86 && call->getType()->isIntegerTy(64))) continue;
      llvm::Value* callee = call->getCalledOperand();
      if (!callee || llvm::isa<llvm::InlineAsm>(callee)) continue;
      VA target = 0;
      llvm::LoadInst* iat_load = nullptr;
      if (auto opt_va = ir::extract_const_target_va(callee, mod_->getDataLayout(), ctx_.arch)) {
        target = *opt_va;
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
      llvm::CallingConv::ID x86_cc = call->getCallingConv();
      llvm::Function* existing = mod_->getFunction(eff.symbol_name);
      bool emit_variadic = eff.is_variadic;
      bool promote_existing_to_vararg = false;
      llvm::SmallVector<llvm::CallInst*, 8> existing_calls_to_promote;
      const bool can_use_vararg_cc =
          (ctx_.arch == Arch::X86_64) ||
          (x86_cc == llvm::CallingConv::C && (!existing || existing->getCallingConv() == llvm::CallingConv::C));

      if (existing != nullptr && !eff.is_variadic) {
        if (existing->getReturnType() != ret_ty) continue;
        if (existing->isVarArg()) {
          if (!can_use_vararg_cc || existing->arg_size() != 0) continue;
          if (ctx_.arch == Arch::X86) {
            uint32_t tmp_pop = eff.stdcall_pop_bytes;
            int reg_cnt = 0;
            map_x86_calling_conv(eff.calling_conv, x86_cc, tmp_pop, x86_cc, reg_cnt);
            reconcile_x86_stack_pop_arity(x86_cc, tmp_pop, reg_cnt, arity);
            if (arity < 0) {
              arity = static_cast<int>(call->arg_size());
            }
            finalize_x86_calling_conv(eff.calling_conv, arity, /*allow_synth_pop=*/false, tmp_pop, x86_cc, reg_cnt);
            if (x86_cc != llvm::CallingConv::C) continue;
          } else if (arity < 0) {
            arity = static_cast<int>(call->arg_size());
          }
          emit_variadic = true;
        } else {
          bool sig_ok = true;
          for (const llvm::Argument& arg : existing->args()) {
            if (arg.getType() != iptr_ty) {
              sig_ok = false;
              break;
            }
          }
          if (!sig_ok) continue;
          const bool need_vararg_promote =
              (eff.arity < 0) && (call->arg_size() != existing->arg_size()) &&
              (ctx_.arch == Arch::X86_64 || (eff.calling_conv == X86CallingConv::Auto && eff.stdcall_pop_bytes == 0) ||
               eff.calling_conv == X86CallingConv::Cdecl);
          if (need_vararg_promote) {
            if (!existing->isDeclaration() || !can_use_vararg_cc) continue;
            bool uses_ok = true;
            for (const llvm::Use& u : existing->uses()) {
              auto* ci = llvm::dyn_cast<llvm::CallInst>(u.getUser());
              if (!ci || !ci->isCallee(&u) || ci->getCalledFunction() != existing || ci->getType() != ret_ty ||
                  ci->getCallingConv() != existing->getCallingConv()) {
                uses_ok = false;
                break;
              }
              existing_calls_to_promote.push_back(ci);
            }
            if (!uses_ok) continue;
            arity = static_cast<int>(call->arg_size());
            emit_variadic = true;
            promote_existing_to_vararg = true;
          } else {
            arity = static_cast<int>(existing->arg_size());
            if (ctx_.arch == Arch::X86) {
              if (!existing->use_empty()) {
                x86_cc = existing->getCallingConv();
              } else {
                uint32_t tmp_pop = eff.stdcall_pop_bytes;
                int reg_cnt = 0;
                map_x86_calling_conv(eff.calling_conv, x86_cc, tmp_pop, x86_cc, reg_cnt);
                finalize_x86_calling_conv(eff.calling_conv, arity, /*allow_synth_pop=*/false, tmp_pop, x86_cc, reg_cnt);
              }
            }
          }
        }
      } else {
        if (ctx_.arch == Arch::X86) {
          const X86CallingConv eff_cc = eff.is_variadic ? X86CallingConv::Cdecl : eff.calling_conv;
          uint32_t tmp_pop = eff.stdcall_pop_bytes;
          int reg_cnt = 0;
          map_x86_calling_conv(eff_cc, x86_cc, tmp_pop, x86_cc, reg_cnt);
          reconcile_x86_stack_pop_arity(x86_cc, tmp_pop, reg_cnt, arity);
          if (arity < 0) {
            arity = static_cast<int>(call->arg_size());
          }
          finalize_x86_calling_conv(eff_cc, arity, /*allow_synth_pop=*/false, tmp_pop, x86_cc, reg_cnt);
        } else if (arity < 0) {
          arity = static_cast<int>(call->arg_size());
        }
      }
      if (ctx_.arch == Arch::X86 && x86_cc_reg_arg_count(x86_cc) != x86_cc_reg_arg_count(call->getCallingConv())) {
        continue;
      }
      if (arity < 0 || arity > (kMaxCallArity + 2) || static_cast<unsigned>(arity) > call->arg_size()) continue;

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

      if (promote_existing_to_vararg) {
        auto* vararg_ty = llvm::FunctionType::get(ret_ty, /*isVarArg=*/true);
        const std::string sym_name = existing->getName().str();
        existing->setName(sym_name + ".old_fixed");
        auto* vararg_fn = llvm::Function::Create(vararg_ty, llvm::GlobalValue::ExternalLinkage, sym_name, mod_);
        vararg_fn->setCallingConv(existing->getCallingConv());
        vararg_fn->setUnnamedAddr(existing->getUnnamedAddr());
        vararg_fn->setDSOLocal(existing->isDSOLocal());
        if (existing->getAttributes().getFnAttrs().hasAttributes()) {
          vararg_fn->addFnAttrs(llvm::AttrBuilder(*lctx_, existing->getAttributes().getFnAttrs()));
        }
        for (llvm::CallInst* ci : existing_calls_to_promote) {
          ci->setCalledFunction(vararg_ty, vararg_fn);
        }
        existing->eraseFromParent();
        existing = vararg_fn;
      }

      std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
      auto* ext_ty = emit_variadic ? llvm::FunctionType::get(ret_ty, /*isVarArg=*/true)
                                   : llvm::FunctionType::get(ret_ty, arg_tys, false);
      llvm::FunctionCallee ext_fn = (existing && existing->getFunctionType() != ext_ty)
                                        ? llvm::FunctionCallee(ext_ty, existing)
                                        : mod_->getOrInsertFunction(eff.symbol_name, ext_ty);
      if (ctx_.arch == Arch::X86 && x86_cc != llvm::CallingConv::C) {
        if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
            fdecl && (!existing || existing->use_empty())) {
          fdecl->setCallingConv(x86_cc);
          if (x86_cc == llvm::CallingConv::X86_FastCall) {
            const unsigned reg_n = static_cast<unsigned>(std::min<size_t>(fdecl->arg_size(), 2));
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
