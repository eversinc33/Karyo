#include "post_opt.hpp"

#include "abi_marshal.hpp"

#include <karyo/abi_spec.hpp>
#include <karyo/alloca_analysis.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/llvm_compat.hpp>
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
#include <cctype>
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
                                 /*assume_isolated=*/ctx_.arenas[i].assume_isolated,
                                 /*thread_private=*/ctx_.arenas[i].thread_private);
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
    ir::LocalFrameMeta meta;
    const bool parsed = ir::parse_local_frame_meta(nmd->getOperand(0), meta);
    const bool has_named_frame = parsed && !meta.alloca_name.empty();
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
    } else if (parsed && !has_named_frame &&
               (ctx_.stack_alloca_idx < 0 || !live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx)))) {
      meta.frame_lo = 0;
      meta.frame_hi = 0;
      meta.alloca_name.clear();
      nmd->setOperand(0, ir::build_local_frame_md(*lctx_, meta));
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
  const std::string pipe =
      ctx_.opts.post_opt.pipeline.empty()
          ? "cleanup_split_phis,function(early-cse,instcombine<max-iterations=8;no-verify-fixpoint>,adce,simplifycfg)"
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

  bool stk_escaped = false;
  if (ctx_.stack_alloca_idx >= 0) {
    if (auto* stk_alloca = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx))) {
      stk_escaped =
          ir::classify_alloca_ptr_escapes(stk_alloca, mod_->getDataLayout()) != ir::AllocaEscapeClass::Unescaped;
    }
  }
  if (stk_dyn_used || stk_escaped) {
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
  passes::fold_const_overlay_loops(*mod_, ctx_.arch, ctx_.overlay);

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
  if (ctx_.opts.post_opt.attach_dynamic_arena_accesses && attach_provenance_stack_accesses()) {
    ctx_.lm.run_passes("function(dce,adce)", &ctx_.overlay);
    byte_changed = true;
  }
  for (size_t i = 0; i < arena_allocas_.size(); ++i) {
    if (static_cast<int>(i) != ctx_.stack_alloca_idx && !ctx_.arenas[i].thread_private) continue;
    if (auto* ai = live_arena_alloca(i)) {
      if (passes::lower_private_alloca_atomic_rmws(*fn_, ai, ctx_.arenas[i].thread_private) > 0) {
        byte_changed = true;
      }
    }
  }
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
    passes::fold_overlay_constants(*mod_, ctx_.arch, ctx_.overlay);
    passes::fold_const_overlay_loops(*mod_, ctx_.arch, ctx_.overlay);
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

  // 1. Record `!karyo.local_frame` metadata so typed `inttoptr` stack VAs and escaped concrete
  // stack-arena call arguments in `[stack_base, stack_top)` can be localized onto a real `addrspace(0)`
  // frame alloca both here and after any later passes.
  auto arena_end_va = [](const MemoryArenaSpec& ar) -> VA {
    return (std::numeric_limits<VA>::max() - ar.base_va < ar.size) ? std::numeric_limits<VA>::max()
                                                                   : (ar.base_va + ar.size);
  };
  auto arena_overlaps_stack = [&](const MemoryArenaSpec& ar) -> bool {
    if (ar.size == 0) return false;
    const VA ar_hi = arena_end_va(ar);
    return ar.base_va < ctx_.opts.stack_top && ar_hi > ctx_.opts.stack_base;
  };
  const bool has_concrete_stack_frame = [&]() {
    if (ctx_.opts.stack_base >= ctx_.opts.stack_top) return false;
    if (ctx_.opts.fresh_stack) return true;
    for (size_t i = 0; i < ctx_.arenas.size(); ++i) {
      if (arena_overlaps_stack(ctx_.arenas[i])) return true;
    }
    const std::string sp_nm = (ctx_.arch == Arch::X86_64) ? "RSP" : "ESP";
    for (const auto& [k, v] : ctx_.opts.initial_regs) {
      std::string ku = k;
      for (char& ch : ku)
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      if (ku == sp_nm && v >= ctx_.opts.stack_base && v <= ctx_.opts.stack_top) {
        return true;
      }
    }
    return false;
  }();
  if (has_concrete_stack_frame && !mod_->getNamedMetadata(intrinsics::kMdLocalFrame)) {
    ir::LocalFrameMeta meta;
    meta.stack_base = ctx_.opts.stack_base;
    meta.stack_top = ctx_.opts.stack_top;
    if (ctx_.stack_alloca_idx >= 0 && live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx))) {
      meta.frame_lo = ctx_.arenas[ctx_.stack_alloca_idx].base_va;
      meta.frame_hi = arena_end_va(ctx_.arenas[ctx_.stack_alloca_idx]);
    } else if (!ctx_.opts.fresh_stack) {
      for (size_t i = 0; i < ctx_.arenas.size(); ++i) {
        const auto& ar = ctx_.arenas[i];
        if (!arena_overlaps_stack(ar)) continue;
        if (auto* ai = live_arena_alloca(i)) {
          meta.frame_lo = ar.base_va;
          meta.frame_hi = arena_end_va(ar);
          meta.alloca_name = ai->getName().str();
          break;
        }
      }
    }
    auto* nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdLocalFrame);
    nmd->addOperand(ir::build_local_frame_md(*lctx_, meta));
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
    ir::LocalFrameMeta meta;
    if (ir::parse_local_frame_meta(nmd->getOperand(0), meta, /*allow_empty_frame=*/true) &&
        (meta.alloca_name.empty() || meta.alloca_name == old_stk_name)) {
      meta.frame_lo = ctx_.arenas[ctx_.stack_alloca_idx].base_va;
      meta.frame_hi = meta.frame_lo + res.esc_sz;
      if (!meta.alloca_name.empty()) meta.alloca_name = res.new_frame_alloca->getName().str();
      nmd->setOperand(0, ir::build_local_frame_md(*lctx_, meta));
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
          auto get_site_bname = [&]() -> std::string {
            if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
              if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
                return mds->getString().str();
              }
            }
            return {};
          };
          if (fn_->getReturnType()->isVoidTy()) {
            folded_sentinels.push_back(FoldedSentinelSite{&bb, call, nullptr, get_site_bname()});
            changed = true;
          } else if (auto bundle = call->getOperandBundle(intrinsics::kBundleSiteRet);
                     bundle && bundle->Inputs.size() == 1) {
            llvm::Value* rv = bundle->Inputs[0].get();
            if (rv && rv->getType() == fn_->getReturnType()) {
              folded_sentinels.push_back(FoldedSentinelSite{&bb, call, rv, get_site_bname()});
              changed = true;
            }
          }
        }
        continue;
      }
      if (call->getCalledFunction() != nullptr) continue;
      const llvm::Type* cty = call->getType();
      const bool supported_ret = (cty == iptr_ty) || (ctx_.arch == Arch::X86 && cty->isIntegerTy(64)) ||
                                 cty->isFloatTy() || cty->isDoubleTy() || cty->isVoidTy() ||
                                 (cty->isVectorTy() && cty->getPrimitiveSizeInBits().getFixedValue() == 128);
      if (!supported_ret) continue;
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

      const AbiValKind eff_ret_kind = eff.ret_kind.value_or(AbiValKind::Gpr);
      llvm::Type* ret_ty = abi_val_kind_to_llvm_type(ctx_.arch, eff_ret_kind, *lctx_);
      if (call->getType() != ret_ty) continue;

      int arity = eff.param_kinds.empty() ? eff.arity : static_cast<int>(eff.param_kinds.size());
      llvm::CallingConv::ID target_cc = call->getCallingConv();
      llvm::Function* existing = mod_->getFunction(eff.symbol_name);
      bool emit_variadic = eff.is_variadic;
      bool promote_existing_to_vararg = false;
      llvm::SmallVector<llvm::CallInst*, 8> existing_calls_to_promote;
      const bool eff_is_vc = (eff.calling_conv == CallingConv::VectorCall);
      const bool can_use_vararg_cc = !eff_is_vc && (target_cc == llvm::CallingConv::C) &&
                                     (!existing || existing->getCallingConv() == llvm::CallingConv::C);

      if (existing != nullptr && !eff.is_variadic) {
        if (existing->getReturnType() != ret_ty) continue;
        if (existing->isVarArg()) {
          if (!can_use_vararg_cc || existing->arg_size() != 0) continue;
          if (ctx_.arch == Arch::X86) {
            uint32_t tmp_pop = eff.stdcall_pop_bytes;
            int reg_cnt = 0;
            map_x86_calling_conv(eff.calling_conv, target_cc, tmp_pop, target_cc, reg_cnt);
            reconcile_x86_stack_pop_arity(target_cc, tmp_pop, reg_cnt, arity);
            if (arity < 0) arity = static_cast<int>(call->arg_size());
            finalize_x86_calling_conv(eff.calling_conv, arity, /*allow_synth_pop=*/false, tmp_pop, target_cc, reg_cnt);
            if (target_cc != llvm::CallingConv::C) continue;
          } else if (arity < 0) {
            arity = static_cast<int>(call->arg_size());
          }
          emit_variadic = true;
        } else {
          const bool need_vararg_promote =
              eff.param_kinds.empty() && (eff.arity < 0) && (call->arg_size() != existing->arg_size()) &&
              (ctx_.arch == Arch::X86_64 || (eff.calling_conv == CallingConv::Auto && eff.stdcall_pop_bytes == 0) ||
               eff.calling_conv == CallingConv::Cdecl);
          if (need_vararg_promote) {
            bool sig_all_iptr = true;
            for (const llvm::Argument& arg : existing->args()) {
              if (arg.getType() != iptr_ty) {
                sig_all_iptr = false;
                break;
              }
            }
            if (!sig_all_iptr || !existing->isDeclaration() || !can_use_vararg_cc) continue;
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
            if (!existing->use_empty()) {
              target_cc = existing->getCallingConv();
            } else if (ctx_.arch == Arch::X86) {
              uint32_t tmp_pop = eff.stdcall_pop_bytes;
              int reg_cnt = 0;
              map_x86_calling_conv(eff.calling_conv, target_cc, tmp_pop, target_cc, reg_cnt);
              finalize_x86_calling_conv(eff.calling_conv, arity, /*allow_synth_pop=*/false, tmp_pop, target_cc,
                                        reg_cnt);
            } else if (eff_is_vc) {
              target_cc = llvm::CallingConv::X86_VectorCall;
            }
          }
        }
      } else {
        if (ctx_.arch == Arch::X86) {
          const CallingConv eff_cc = eff.is_variadic ? CallingConv::Cdecl : eff.calling_conv;
          uint32_t tmp_pop = eff.stdcall_pop_bytes;
          int reg_cnt = 0;
          map_x86_calling_conv(eff_cc, target_cc, tmp_pop, target_cc, reg_cnt);
          if (eff.param_kinds.empty()) {
            reconcile_x86_stack_pop_arity(target_cc, tmp_pop, reg_cnt, arity);
            if (arity < 0) arity = static_cast<int>(call->arg_size());
            finalize_x86_calling_conv(eff_cc, arity, /*allow_synth_pop=*/false, tmp_pop, target_cc, reg_cnt);
          }
        } else {
          if (eff_is_vc) target_cc = llvm::CallingConv::X86_VectorCall;
          if (arity < 0) arity = static_cast<int>(call->arg_size());
        }
      }
      if (ctx_.arch == Arch::X86 &&
          ir::x86_cc_reg_arg_count(target_cc) != ir::x86_cc_reg_arg_count(call->getCallingConv())) {
        continue;
      }
      if ((target_cc == llvm::CallingConv::X86_VectorCall) !=
          (call->getCallingConv() == llvm::CallingConv::X86_VectorCall)) {
        continue;
      }
      if (arity < 0 || static_cast<size_t>(arity) > kMaxAbiParams || static_cast<unsigned>(arity) > call->arg_size()) {
        continue;
      }

      const bool use_existing_fixed_sig = (existing && !existing->isVarArg() && !promote_existing_to_vararg);
      std::vector<AbiValKind> param_kinds = eff.param_kinds;
      if (!param_kinds.empty() && static_cast<int>(param_kinds.size()) != arity) {
        continue;
      }
      if (param_kinds.empty()) {
        param_kinds.reserve(static_cast<size_t>(arity));
        if (use_existing_fixed_sig) {
          bool kinds_ok = true;
          for (int a = 0; a < arity; ++a) {
            const llvm::Type* aty = existing->getArg(static_cast<unsigned>(a))->getType();
            if (aty == iptr_ty) {
              param_kinds.push_back(AbiValKind::Gpr);
            } else if (aty->isFloatTy()) {
              param_kinds.push_back(AbiValKind::F32);
            } else if (aty->isDoubleTy()) {
              param_kinds.push_back(AbiValKind::F64);
            } else if (aty->isVectorTy() && aty->getPrimitiveSizeInBits().getFixedValue() == 128) {
              param_kinds.push_back(AbiValKind::Vec128);
            } else {
              kinds_ok = false;
              break;
            }
          }
          if (!kinds_ok) continue;
        } else {
          param_kinds.assign(static_cast<size_t>(arity), AbiValKind::Gpr);
        }
      }
      bool args_ok = true;
      std::vector<llvm::Value*> call_args;
      std::vector<llvm::Type*> arg_tys;
      call_args.reserve(static_cast<size_t>(arity));
      arg_tys.reserve(static_cast<size_t>(arity));
      for (int a = 0; a < arity; ++a) {
        llvm::Value* av = call->getArgOperand(static_cast<unsigned>(a));
        llvm::Type* expected_ty =
            use_existing_fixed_sig ? existing->getArg(static_cast<unsigned>(a))->getType()
                                   : abi_val_kind_to_llvm_type(ctx_.arch, param_kinds[static_cast<size_t>(a)], *lctx_);
        if (av->getType() != expected_ty) {
          args_ok = false;
          break;
        }
        if (use_existing_fixed_sig &&
            call->paramHasAttr(static_cast<unsigned>(a), llvm::Attribute::InReg) !=
                existing->hasParamAttribute(static_cast<unsigned>(a), llvm::Attribute::InReg)) {
          args_ok = false;
          break;
        }
        call_args.push_back(av);
        arg_tys.push_back(expected_ty);
      }
      if (!args_ok) continue;

      std::optional<ResolvedAbiLayout> eff_layout;
      try {
        eff_layout = resolve_abi_layout(ctx_.arch, llvm_cc_to_calling_conv(target_cc), param_kinds, eff_ret_kind,
                                        emit_variadic, /*strict_x64_cc=*/false);
      } catch (const std::invalid_argument&) {
        continue;
      }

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

      auto* ext_ty = emit_variadic ? llvm::FunctionType::get(ret_ty, /*isVarArg=*/true)
                                   : llvm::FunctionType::get(ret_ty, arg_tys, false);
      llvm::FunctionCallee ext_fn = (existing && existing->getFunctionType() != ext_ty)
                                        ? llvm::FunctionCallee(ext_ty, existing)
                                        : mod_->getOrInsertFunction(eff.symbol_name, ext_ty);
      if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
          fdecl && (!existing || existing->use_empty())) {
        apply_abi_attrs_to_function(*fdecl, *eff_layout);
      }

      llvm::IRBuilder<> B(call);
      llvm::CallInst* repl = B.CreateCall(ext_fn, call_args);
      if (use_existing_fixed_sig) {
        apply_existing_decl_attrs(*repl, *existing);
      } else if (target_cc != llvm::CallingConv::C) {
        apply_abi_attrs_to_call(*repl, *eff_layout);
      } else if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
        apply_existing_decl_attrs(*repl, *fdecl);
      }
      if (eff.is_noreturn) {
        if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
          fdecl->setDoesNotReturn();
        }
        repl->setDoesNotReturn();
      }
      if (!call->getType()->isVoidTy()) {
        call->replaceAllUsesWith(repl);
      }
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
    if (llvm_compat::get_terminator_or_null(fs.bb)) {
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
    if (fn_->getReturnType()->isVoidTy()) {
      rb.CreateRetVoid();
    } else {
      rb.CreateRet(fs.ret_val);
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
