#include "post_opt.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/llvm_passes.hpp>

#include "../passes/pass_utils.hpp"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <deque>
#include <set>
#include <unordered_set>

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

  // Build a constant-folding overlay view where PE IAT slots are Volatile so data loads
  // from `[__imp_Foo]` are never folded into synthetic stub addresses.
  OverlayMap fold_ov = ctx_.overlay;
  std::vector<uint8_t> dummy_ptr(ptr_bytes_, 0);
  for (const auto& [iat_va, _] : ctx_.iat_imports) {
    fold_ov.add_region(iat_va, dummy_ptr, MemoryMutability::Volatile, "iat_volatile");
  }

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
                                   aname, /*zero_init=*/true);
    }
  };

  // Promote already-constant `addrspace(1)` accesses into existing arenas BEFORE anchoring
  // and Round-1 SROA so SROA never drops stores whose loads are still in `addrspace(1)`.
  passes::fold_overlay_constants(*mod_, ctx_.arch, fold_ov);
  promote_all_arenas(/*allow_create_new=*/true);

  // Pre-carve external-call stack buffers into small isolated sub-allocas.
  auto sub_bufs = precarve_ext_stack_subbuffers();
  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(*lctx_), {llvm::PointerType::get(*lctx_, 0)}, false);
  auto keep_fn = mod_->getOrInsertFunction(intrinsics::kSymKeepSubbuf, keep_ty);
  std::vector<llvm::WeakVH> keep_calls;

  // Determine precisely which arenas actually need Round-1 anchoring: only when dynamic
  // `addrspace(1)` accesses exist AND an arena address constant survives in the IR (e.g.
  // `lea rdi, [rsp]` before `rep stosb` or indexed stack buffer arithmetic).
  std::vector<bool> anchor_arena(ctx_.arenas.size(), false);
  if (ctx_.opts.post_opt.attach_dynamic_arena_accesses && !ctx_.arenas.empty()) {
    anchor_arena = find_arenas_needing_anchor(*fn_, ctx_.arenas, ptr_bits_, /*stores_only=*/false);
  }

  for (const auto& sb : sub_bufs) {
    if (auto* ai = sb.live_alloca()) {
      llvm::IRBuilder<> kb(ai->getNextNode());
      keep_calls.push_back(kb.CreateCall(keep_fn, {ai}));
    }
  }
  for (size_t i = 0; i < arena_allocas_.size(); ++i) {
    if (!anchor_arena[i]) continue;
    if (auto* ai = live_arena_alloca(i)) {
      llvm::IRBuilder<> kb(ai->getNextNode());
      keep_calls.push_back(kb.CreateCall(keep_fn, {ai}));
    }
  }

  // Round 1: Collapse straight-line handler blocks + SROA on `%karyo_regs` & unanchored arenas.
  ctx_.lm.run_passes(
      "simplifycfg,sroa,early-cse,partial_reg_cleanup,instcombine,mba_simplify,instcombine,simplifycfg,adce", &fold_ov);

  // Promote newly-constant and select-predicated `addrspace(1)` accesses into still-live arenas
  // BEFORE attaching dynamic indexed accesses, so 2-way predicated accesses become constant
  // `addrspace(0)` GEPs instead of escaping the arena via `ptrtoint` or dynamic GEPs.
  passes::fold_overlay_constants(*mod_, ctx_.arch, fold_ov);
  promote_all_arenas(/*allow_create_new=*/false);

  // Attach pointer-induction loops and (when enabled) dynamic arena-derived `addrspace(1)` accesses
  // to their sub-buffer / arena allocas, then release the anchors for Round 2/3 optimization.
  attach_induction_loops_to_subbuffers(sub_bufs);
  bool stk_dyn_used = false;
  uint64_t stk_min_dyn_off = UINT64_MAX;
  if (ctx_.opts.post_opt.attach_dynamic_arena_accesses) {
    std::tie(stk_dyn_used, stk_min_dyn_off) = attach_dynamic_accesses_to_arenas(sub_bufs);
  }
  for (const llvm::WeakVH& vh : keep_calls) {
    if (auto* kc = llvm::dyn_cast_or_null<llvm::CallInst>(vh); kc && kc->getParent()) {
      kc->eraseFromParent();
    }
  }
  if (auto* kf = mod_->getFunction(intrinsics::kSymKeepSubbuf); kf && kf->use_empty()) {
    kf->eraseFromParent();
  }
  if (stk_dyn_used) {
    compact_dynamic_stack_arena(stk_min_dyn_off);
  }

  // Promote any remaining constant `addrspace(1)` accesses into still-live arenas and
  // fold Constant `OverlayMap` loads (never recreating an already-scalarized zero-init arena).
  passes::fold_overlay_constants(*mod_, ctx_.arch, fold_ov);
  promote_all_arenas(/*allow_create_new=*/false);

  // Once Round-1 anchors are gone, eliminate dead stores and dead loads on unescaped arenas
  // so dead `@karyo.intrinsic.clobber_range` calls can be pruned before Round-2 SROA.
  if (auto* cf = mod_->getFunction(intrinsics::kClobberRange); cf && !cf->use_empty()) {
    ctx_.lm.run_passes("function(dse,adce)", &fold_ov);
    passes::prune_dead_clobber_ranges(*mod_);
  }

  // Round 2: SROA on `%vmctx` & `%karyo_cstack` + byte-granular forwarding + GVN + DSE + MBA.
  passes::forward_alloca_loads(*mod_);
  std::string r2 =
      "sroa,early-cse,gvn,partial_reg_cleanup,instcombine,mba_simplify,branch_cond_prop,finite_set_prop,"
      "simplifycfg,dse,adce,simplifycfg";
  if (ctx_.opts.post_opt.run_cobra_mba) {
    r2 += ",cobra_mba,instcombine";
  }
  ctx_.lm.run_passes(r2, &fold_ov);
  passes::prune_dead_clobber_ranges(*mod_);
  passes::fold_overlay_constants(*mod_, ctx_.arch, fold_ov);

  // Remap external-call stack sync helpers & materialize compact local stack frame if needed.
  remap_ext_stack_helpers_and_frame();

  // Round 3: Collapse split 32/64-bit PHIs + full LLVM O3 (or custom `post_opt.pipeline`) +
  // byte-granular scalarization/forwarding for any misaligned overlapping non-escaping allocas.
  const std::string round3_pipe =
      ctx_.opts.post_opt.pipeline.empty()
          ? "cleanup_split_phis,default<O3>,mba_simplify,branch_cond_prop,finite_set_prop,adce"
          : ctx_.opts.post_opt.pipeline;
  ctx_.lm.run_passes(round3_pipe, &fold_ov);
  bool byte_changed = (passes::scalarize_small_byte_allocas(*mod_) > 0);
  byte_changed |= (passes::forward_alloca_loads(*mod_) > 0);
  if (byte_changed) {
    ctx_.lm.run_passes(round3_pipe, &fold_ov);
  }
  if (resolve_folded_constant_indirect_calls()) {
    ctx_.lm.run_passes("dce,adce,simplifycfg", &fold_ov);
  }
  if (passes::localize_stack_frame(*mod_, ctx_.arch) > 0) {
    ctx_.lm.run_passes("function(instcombine,dce,adce)", &fold_ov);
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
  auto* iptr_ty = llvm::Type::getIntNTy(*lctx_, ptr_bits_);
  auto* target_ptr_ty = llvm::PointerType::get(*lctx_, kTargetAS);

  // 0. Flag any non-volatile `addrspace(1)` load/store whose pointer still references the
  // synthetic stack `[stack_base, stack_top)` after Round-1/2 promotion, so an unpromoted
  // stack access is reported instead of silently reading an uninitialized `%karyo_local_frame`.
  if (ctx_.opts.fresh_stack && ctx_.opts.stack_base < ctx_.opts.stack_top) {
    auto references_synth_stack = [&](llvm::Value* v, auto& self, int depth) -> bool {
      if (depth > 8 || !v) return false;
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

  // 1. Replace `__karyo_ext_stack_read(va)` / `__karyo_ext_stack_write(va, val)` with `addrspace(1)`
  // loads/stores.
  std::vector<llvm::CallInst*> helper_calls;
  for (auto& BB : *fn_) {
    for (auto& I : BB) {
      if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
        if (auto* cf = ci->getCalledFunction()) {
          llvm::StringRef nm = cf->getName();
          if (nm == intrinsics::kSymExtStackRead || nm == intrinsics::kSymExtStackWrite) {
            helper_calls.push_back(ci);
          }
        }
      }
    }
  }
  for (auto* ci : helper_calls) {
    llvm::IRBuilder<> B(ci);
    // Keep these accesses volatile so mem2reg/DSE never folds stale pre-call values across calls.
    if (ci->getCalledFunction()->getName() == intrinsics::kSymExtStackRead) {
      llvm::Value* p = B.CreateIntToPtr(ci->getArgOperand(0), target_ptr_ty);
      llvm::LoadInst* ld = B.CreateLoad(iptr_ty, p);
      ld->setVolatile(true);
      ci->replaceAllUsesWith(ld);
    } else {
      llvm::Value* p = B.CreateIntToPtr(ci->getArgOperand(0), target_ptr_ty);
      llvm::StoreInst* st = B.CreateStore(ci->getArgOperand(1), p);
      st->setVolatile(true);
    }
    ci->eraseFromParent();
  }
  if (auto* rd = mod_->getFunction(intrinsics::kSymExtStackRead); rd && rd->use_empty()) {
    rd->eraseFromParent();
  }
  if (auto* wr = mod_->getFunction(intrinsics::kSymExtStackWrite); wr && wr->use_empty()) {
    wr->eraseFromParent();
  }

  // 2. Record `!karyo.local_frame` metadata so synthetic stack VAs `[stack_base, stack_top)`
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

  // 3. Prune unused declarations.
  std::vector<llvm::Function*> dead_decls;
  for (auto& F : *mod_) {
    if (F.isDeclaration() && F.use_empty()) dead_decls.push_back(&F);
  }
  for (auto* df : dead_decls)
    df->eraseFromParent();
}

std::vector<ConcolicPostOptimizer::SubBuffer> ConcolicPostOptimizer::precarve_ext_stack_subbuffers() {
  std::vector<SubBuffer> subs;
  if (ctx_.stack_alloca_idx < 0) return subs;
  llvm::AllocaInst* stk_alloca = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx));
  if (!stk_alloca) return subs;
  VA stk_base = ctx_.arenas[ctx_.stack_alloca_idx].base_va;
  VA stk_end = stk_base + ctx_.arenas[ctx_.stack_alloca_idx].size;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  auto* i8_ty = llvm::Type::getInt8Ty(*lctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);

  std::set<VA> sync_vas;
  for (auto& BB : *fn_) {
    for (auto& I : BB) {
      if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
        if (auto* cf = ci->getCalledFunction(); cf && cf->getName() == intrinsics::kSymExtStackWrite) {
          if (auto* cva = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(0))) {
            VA v = cva->getZExtValue();
            if (v >= stk_base && v + ptr_bytes_ <= stk_end) sync_vas.insert(v);
          }
        }
      }
    }
  }
  if (sync_vas.empty()) return subs;

  std::vector<std::pair<VA, VA>> intervals;
  for (VA v : sync_vas) {
    if (!intervals.empty() && v <= intervals.back().second) {
      intervals.back().second = std::max<VA>(intervals.back().second, v + ptr_bytes_);
    } else {
      intervals.emplace_back(v, std::min<VA>(stk_end, v + ptr_bytes_));
    }
  }

  size_t sub_idx = 0;
  for (auto [lo, hi] : intervals) {
    uint64_t sub_sz = hi - lo;
    uint64_t rel_lo = lo - stk_base;
    uint64_t rel_hi = hi - stk_base;
    llvm::IRBuilder<> eb(&fn_->getEntryBlock(), fn_->getEntryBlock().getFirstInsertionPt());
    auto* sub_alloca =
        eb.CreateAlloca(llvm::ArrayType::get(i8_ty, sub_sz), nullptr, "karyo_subbuf_" + std::to_string(sub_idx++));
    sub_alloca->setAlignment(llvm::Align(16));
    eb.CreateMemSet(sub_alloca, llvm::ConstantInt::get(i8_ty, 0), sub_sz, llvm::Align(16));

    std::vector<llvm::GetElementPtrInst*> geps_to_move;
    for (llvm::User* u : stk_alloca->users()) {
      if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(u)) {
        llvm::APInt ap(dl.getIndexTypeSizeInBits(gep->getType()), 0);
        if (gep->accumulateConstantOffset(dl, ap)) {
          int64_t off = ap.getSExtValue();
          if (off >= static_cast<int64_t>(rel_lo) && off < static_cast<int64_t>(rel_hi)) {
            geps_to_move.push_back(gep);
          }
        }
      }
    }
    for (llvm::GetElementPtrInst* gep : geps_to_move) {
      llvm::APInt ap(dl.getIndexTypeSizeInBits(gep->getType()), 0);
      gep->accumulateConstantOffset(dl, ap);
      uint64_t new_off = static_cast<uint64_t>(ap.getSExtValue()) - rel_lo;
      llvm::IRBuilder<> gb(gep);
      llvm::Value* new_gep = gb.CreateInBoundsGEP(i8_ty, sub_alloca, llvm::ConstantInt::get(i64_ty, new_off));
      gep->replaceAllUsesWith(new_gep);
      gep->eraseFromParent();
    }
    subs.push_back({ctx_.stack_alloca_idx, lo, hi, sub_alloca});
  }
  return subs;
}

void ConcolicPostOptimizer::attach_induction_loops_to_subbuffers(const std::vector<SubBuffer>& subs) {
  if (subs.empty()) return;
  auto* i8_ty = llvm::Type::getInt8Ty(*lctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);

  struct IndAccess {
    llvm::Instruction* mem_inst = nullptr;
    llvm::PHINode* phi = nullptr;
    const SubBuffer* sub = nullptr;
  };
  std::vector<IndAccess> accesses;

  for (auto& BB : *fn_) {
    for (auto& I : BB) {
      llvm::Value* ptr_op = passes::get_mem_ptr_if_as(&I, kTargetAS);
      if (!ptr_op) continue;
      auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op);
      if (!itp) continue;
      auto* phi = llvm::dyn_cast<llvm::PHINode>(itp->getOperand(0));
      if (!phi || phi->getNumIncomingValues() < 2 || !phi->getType()->isIntegerTy()) continue;

      const SubBuffer* matched_sub = nullptr;
      bool all_ok = true;
      for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
        llvm::Value* iv = phi->getIncomingValue(pi);
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(iv)) {
          VA va = ci->getZExtValue();
          const SubBuffer* found = nullptr;
          for (const auto& sb : subs) {
            if (sb.live_alloca() && va >= sb.lo && va < sb.hi) {
              found = &sb;
              break;
            }
          }
          if (!found || (matched_sub && matched_sub != found)) {
            all_ok = false;
            break;
          }
          matched_sub = found;
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(iv);
                   bo && ((bo->getOpcode() == llvm::Instruction::Add &&
                           (bo->getOperand(0) == phi || bo->getOperand(1) == phi)) ||
                          (bo->getOpcode() == llvm::Instruction::Sub && bo->getOperand(0) == phi))) {
          // Inductive step `phi +/- step`.
        } else {
          all_ok = false;
          break;
        }
      }
      if (all_ok && matched_sub) {
        accesses.push_back({&I, phi, matched_sub});
      }
    }
  }

  std::unordered_map<llvm::PHINode*, llvm::PHINode*> rel_phis;
  for (const auto& acc : accesses) {
    if (rel_phis.contains(acc.phi)) continue;
    llvm::IRBuilder<> pb(acc.phi);
    auto* rphi = pb.CreatePHI(i64_ty, acc.phi->getNumIncomingValues(), "karyo_sub_idx");
    rel_phis[acc.phi] = rphi;
    for (unsigned pi = 0; pi < acc.phi->getNumIncomingValues(); ++pi) {
      llvm::BasicBlock* ibb = acc.phi->getIncomingBlock(pi);
      llvm::Value* iv = acc.phi->getIncomingValue(pi);
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(iv)) {
        rphi->addIncoming(llvm::ConstantInt::get(i64_ty, ci->getZExtValue() - acc.sub->lo), ibb);
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(iv)) {
        llvm::Value* step = (bo->getOperand(0) == acc.phi) ? bo->getOperand(1) : bo->getOperand(0);
        llvm::IRBuilder<> sb(bo);
        llvm::Value* step64 =
            (step->getType() == i64_ty)
                ? step
                : ((ctx_.arch == Arch::X86) ? sb.CreateSExtOrTrunc(step, i64_ty) : sb.CreateZExtOrTrunc(step, i64_ty));
        llvm::Value* next_r =
            (bo->getOpcode() == llvm::Instruction::Add) ? sb.CreateAdd(rphi, step64) : sb.CreateSub(rphi, step64);
        rphi->addIncoming(next_r, ibb);
      }
    }
  }

  for (const auto& acc : accesses) {
    auto* sub_ai = acc.sub->live_alloca();
    if (!sub_ai) continue;
    llvm::IRBuilder<> B(acc.mem_inst);
    llvm::Value* gep = B.CreateGEP(i8_ty, sub_ai, rel_phis.at(acc.phi));
    if (passes::clone_mem_inst_with_ptr(acc.mem_inst, gep, B)) {
      acc.mem_inst->eraseFromParent();
    }
  }
}

std::pair<bool, uint64_t> ConcolicPostOptimizer::attach_dynamic_accesses_to_arenas(const std::vector<SubBuffer>& subs) {
  auto* i8_ty = llvm::Type::getInt8Ty(*lctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
  auto* iptr_ty = llvm::Type::getIntNTy(*lctx_, ptr_bits_);
  const llvm::DataLayout& dl = mod_->getDataLayout();

  struct ArenaTarget {
    VA lo = 0;
    VA hi = 0;
    llvm::AllocaInst* ai = nullptr;
    int arena_idx = -1;
    bool is_subbuf = false;
  };
  std::vector<ArenaTarget> targets;
  for (const auto& sb : subs) {
    if (auto* ai = sb.live_alloca()) {
      targets.push_back({sb.lo, sb.hi, ai, sb.parent_aidx, true});
    }
  }
  for (size_t i = 0; i < ctx_.arenas.size(); ++i) {
    if (ctx_.arenas[i].size > 0) {
      if (auto* ai = live_arena_alloca(i)) {
        targets.push_back(
            {ctx_.arenas[i].base_va, ctx_.arenas[i].base_va + ctx_.arenas[i].size, ai, static_cast<int>(i), false});
      }
    }
  }
  if (targets.empty()) return {false, 0};

  auto contains_va_in_range = [](llvm::Value* v, VA lo, VA hi, auto& self, int depth) -> bool {
    if (depth > 8) return false;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      if (ci->getBitWidth() <= 64) {
        VA va = ci->getZExtValue();
        return va >= lo && va < hi;
      }
      return false;
    }
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (llvm::isa<llvm::PHINode>(inst)) return false;
      for (llvm::Value* op : inst->operands()) {
        if (self(op, lo, hi, self, depth + 1)) return true;
      }
    }
    return false;
  };

  auto is_plausible_offset = [](llvm::Value* v, auto& self, int depth, bool allow_raw_arg) -> bool {
    if (depth > 8) return false;
    if (llvm::isa<llvm::Argument>(v)) {
      return allow_raw_arg && v->getType()->isIntegerTy();
    }
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      if (ci->getBitWidth() > 64) return false;
      int64_t sv = ci->getSExtValue();
      return sv >= -0x100000LL && sv <= 0x100000LL;
    }
    if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      auto opc = ci->getOpcode();
      if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) {
        return ci->getOperand(0)->getType()->getIntegerBitWidth() <= 32;
      }
      return false;
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      auto opc = bo->getOpcode();
      if (opc == llvm::Instruction::And) {
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          return c1->getBitWidth() <= 64 && c1->getZExtValue() <= 0xFFFFULL;
        }
        if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
          return c0->getBitWidth() <= 64 && c0->getZExtValue() <= 0xFFFFULL;
        }
        return false;
      }
      if (opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) {
        if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          return sh->getBitWidth() <= 64 && sh->getZExtValue() > 0;
        }
        return false;
      }
      if (opc == llvm::Instruction::URem) {
        if (auto* dv = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          return dv->getBitWidth() <= 64 && dv->getZExtValue() > 0 && dv->getZExtValue() <= 0x10000ULL;
        }
        return false;
      }
      if (opc == llvm::Instruction::Shl) {
        if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          return sh->getBitWidth() <= 64 && sh->getZExtValue() <= 4 &&
                 self(bo->getOperand(0), self, depth + 1, allow_raw_arg);
        }
        return false;
      }
      if (opc == llvm::Instruction::Mul) {
        if (auto* mc = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          int64_t mv = mc->getSExtValue();
          return mv >= -16 && mv <= 16 && self(bo->getOperand(0), self, depth + 1, allow_raw_arg);
        }
        return false;
      }
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
          opc == llvm::Instruction::Or) {
        return self(bo->getOperand(0), self, depth + 1, allow_raw_arg) &&
               self(bo->getOperand(1), self, depth + 1, allow_raw_arg);
      }
      return false;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      return self(sel->getTrueValue(), self, depth + 1, allow_raw_arg) &&
             self(sel->getFalseValue(), self, depth + 1, allow_raw_arg);
    }
    return false;
  };

  auto is_neg_biased_base = [&](llvm::Value* base_v, llvm::Value* off_v, VA lo, VA hi, bool allow_raw_arg) -> bool {
    auto* ci = llvm::dyn_cast<llvm::ConstantInt>(base_v);
    if (!ci || ci->getBitWidth() > 64) return false;
    VA va = ci->getZExtValue();
    if (va >= lo) return false;
    uint64_t bias = lo - va;
    if (bias > 0x1000ULL) return false;
    for (const auto& t : targets) {
      if (va >= t.lo && va < t.hi) return false;
    }
    if (contains_va_in_range(off_v, lo, hi, contains_va_in_range, 0)) return false;
    if (!is_plausible_offset(off_v, is_plausible_offset, 0, allow_raw_arg)) return false;
    unsigned bw = ci->getBitWidth();
    uint64_t full_max = (bw == 64) ? UINT64_MAX : ((1ULL << bw) - 1ULL);
    uint64_t dmin = 0;
    uint64_t dmax = full_max;
    if (!passes::try_compute_unsigned_bounds(off_v, dl, dmin, dmax, 12)) {
      dmin = 0;
      dmax = full_max;
    }
    if (dmin < bias) return false;
    if (va > full_max - dmax) return false;
    if (va + dmax >= hi) return false;
    return true;
  };

  auto can_derive = [&](llvm::Value* v, VA lo, VA hi, bool allow_raw_arg, llvm::DenseSet<llvm::PHINode*>& active_phis,
                        bool& has_base, VA& min_base_va, auto& self, int depth) -> bool {
    if (depth > 16) return false;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      if (ci->getBitWidth() <= 64) {
        VA va = ci->getZExtValue();
        if (va >= lo && va < hi) {
          has_base = true;
          min_base_va = std::min(min_base_va, va);
          return true;
        }
      }
      return false;
    }
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      if (active_phis.contains(phi)) return true;
      if (!phi->getType()->isIntegerTy() || phi->getNumIncomingValues() < 1) return false;
      active_phis.insert(phi);
      bool ok = true;
      for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
        if (!self(phi->getIncomingValue(pi), lo, hi, allow_raw_arg, active_phis, has_base, min_base_va, self,
                  depth + 1)) {
          ok = false;
          break;
        }
      }
      active_phis.erase(phi);
      return ok;
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      auto opc = bo->getOpcode();
      bool is_add_like = (opc == llvm::Instruction::Add) ||
                         (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
      if (is_add_like) {
        llvm::Value* op0 = bo->getOperand(0);
        llvm::Value* op1 = bo->getOperand(1);
        auto in_range_bounded = [&](llvm::Value* base_v, llvm::Value* off_v) -> bool {
          if (auto* bci = llvm::dyn_cast<llvm::ConstantInt>(base_v); bci && bci->getBitWidth() <= 64) {
            unsigned bbw = bci->getBitWidth();
            uint64_t fmax = (bbw == 64) ? UINT64_MAX : ((1ULL << bbw) - 1ULL);
            uint64_t dmin = 0;
            uint64_t dmax = fmax;
            if (passes::try_compute_unsigned_bounds(off_v, dl, dmin, dmax, 12) && dmax < fmax) {
              VA bva = bci->getZExtValue();
              if (bva > fmax - dmax || bva + dmax >= hi) return false;
            }
          }
          return true;
        };
        if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
            is_plausible_offset(op1, is_plausible_offset, 0, allow_raw_arg) && in_range_bounded(op0, op1) &&
            self(op0, lo, hi, allow_raw_arg, active_phis, has_base, min_base_va, self, depth + 1)) {
          return true;
        }
        if (!contains_va_in_range(op0, lo, hi, contains_va_in_range, 0) &&
            is_plausible_offset(op0, is_plausible_offset, 0, allow_raw_arg) && in_range_bounded(op1, op0) &&
            self(op1, lo, hi, allow_raw_arg, active_phis, has_base, min_base_va, self, depth + 1)) {
          return true;
        }
        if (is_neg_biased_base(op0, op1, lo, hi, allow_raw_arg) ||
            is_neg_biased_base(op1, op0, lo, hi, allow_raw_arg)) {
          has_base = true;
          min_base_va = std::min(min_base_va, lo);
          return true;
        }
        return false;
      }
      if (opc == llvm::Instruction::Sub) {
        llvm::Value* op0 = bo->getOperand(0);
        llvm::Value* op1 = bo->getOperand(1);
        if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
            is_plausible_offset(op1, is_plausible_offset, 0, allow_raw_arg) &&
            self(op0, lo, hi, allow_raw_arg, active_phis, has_base, min_base_va, self, depth + 1)) {
          return true;
        }
        return false;
      }
      return false;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      return self(sel->getTrueValue(), lo, hi, allow_raw_arg, active_phis, has_base, min_base_va, self, depth + 1) &&
             self(sel->getFalseValue(), lo, hi, allow_raw_arg, active_phis, has_base, min_base_va, self, depth + 1);
    }
    if (auto* cast_i = llvm::dyn_cast<llvm::CastInst>(v)) {
      auto opc = cast_i->getOpcode();
      if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
          cast_i->getOperand(0)->getType()->getIntegerBitWidth() >= 32) {
        return self(cast_i->getOperand(0), lo, hi, allow_raw_arg, active_phis, has_base, min_base_va, self, depth + 1);
      }
    }
    return false;
  };

  auto widen_step = [&](llvm::IRBuilder<>& sb, llvm::Value* step, bool unsigned_bounded = false) -> llvm::Value* {
    if (step->getType() == i64_ty) return step;
    if (unsigned_bounded) return sb.CreateZExtOrTrunc(step, i64_ty);
    return (ctx_.arch == Arch::X86) ? sb.CreateSExtOrTrunc(step, i64_ty) : sb.CreateZExtOrTrunc(step, i64_ty);
  };

  std::vector<llvm::DenseMap<llvm::Value*, llvm::Value*>> offset_caches(targets.size());

  auto build_offset = [&](size_t tidx, llvm::Value* v, auto& self) -> llvm::Value* {
    auto& cache = offset_caches[tidx];
    if (auto it = cache.find(v); it != cache.end()) return it->second;
    VA lo = targets[tidx].lo;
    VA hi = targets[tidx].hi;

    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      return llvm::ConstantInt::get(i64_ty, ci->getZExtValue() - lo);
    }
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      llvm::IRBuilder<> pb(phi);
      auto* rphi = pb.CreatePHI(i64_ty, phi->getNumIncomingValues(), "karyo_arena_idx");
      cache[phi] = rphi;
      for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
        llvm::Value* riv = self(tidx, phi->getIncomingValue(pi), self);
        rphi->addIncoming(riv, phi->getIncomingBlock(pi));
      }
      return rphi;
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      llvm::IRBuilder<> sb(bo);
      auto opc = bo->getOpcode();
      bool is_add_like = (opc == llvm::Instruction::Add) ||
                         (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
      llvm::Value* op0 = bo->getOperand(0);
      llvm::Value* op1 = bo->getOperand(1);
      llvm::Value* res = nullptr;
      if (is_add_like) {
        llvm::DenseSet<llvm::PHINode*> ap;
        bool hb = false;
        VA mb = hi;
        const bool is_stack_arena = (!targets[tidx].is_subbuf && targets[tidx].arena_idx == ctx_.stack_alloca_idx);
        if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
            can_derive(op0, lo, hi, is_stack_arena, ap, hb, mb, can_derive, 0)) {
          res = sb.CreateAdd(self(tidx, op0, self), widen_step(sb, op1));
        } else if (is_neg_biased_base(op0, op1, lo, hi, is_stack_arena)) {
          res = sb.CreateAdd(self(tidx, op0, self), widen_step(sb, op1, /*unsigned_bounded=*/true));
        } else if (is_neg_biased_base(op1, op0, lo, hi, is_stack_arena)) {
          res = sb.CreateAdd(self(tidx, op1, self), widen_step(sb, op0, /*unsigned_bounded=*/true));
        } else {
          res = sb.CreateAdd(self(tidx, op1, self), widen_step(sb, op0));
        }
      } else {
        res = sb.CreateSub(self(tidx, op0, self), widen_step(sb, op1));
      }
      cache[bo] = res;
      return res;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      llvm::IRBuilder<> sb(sel);
      llvm::Value* res = sb.CreateSelect(sel->getCondition(), self(tidx, sel->getTrueValue(), self),
                                         self(tidx, sel->getFalseValue(), self));
      cache[sel] = res;
      return res;
    }
    if (auto* cast_i = llvm::dyn_cast<llvm::CastInst>(v)) {
      llvm::Value* res = self(tidx, cast_i->getOperand(0), self);
      cache[cast_i] = res;
      return res;
    }
    return llvm::ConstantInt::get(i64_ty, 0);
  };

  bool stk_dyn_used = false;
  uint64_t stk_min_dyn_off = UINT64_MAX;

  std::vector<llvm::Instruction*> mem_insts;
  for (auto& BB : *fn_) {
    for (auto& I : BB) {
      if (passes::get_mem_ptr_if_as(&I, kTargetAS)) mem_insts.push_back(&I);
    }
  }

  std::vector<llvm::Instruction*> remaining_mem;
  for (llvm::Instruction* mi : mem_insts) {
    llvm::Value* ptr_op = passes::get_mem_ptr_if_as(mi, kTargetAS);
    int64_t extra_const_off = 0;
    llvm::Value* addr = passes::unwrap_target_int_offset(ptr_op, dl, extra_const_off);
    if (!addr) {
      remaining_mem.push_back(mi);
      continue;
    }
    bool matched = false;
    for (size_t ti = 0; ti < targets.size(); ++ti) {
      llvm::DenseSet<llvm::PHINode*> active_phis;
      bool has_base = false;
      VA min_base_va = targets[ti].hi;
      const bool is_stack_arena = (!targets[ti].is_subbuf && targets[ti].arena_idx == ctx_.stack_alloca_idx);
      if (can_derive(addr, targets[ti].lo, targets[ti].hi, is_stack_arena, active_phis, has_base, min_base_va,
                     can_derive, 0) &&
          has_base) {
        llvm::Value* rel_off = build_offset(ti, addr, build_offset);
        llvm::IRBuilder<> B(mi);
        if (extra_const_off != 0) {
          rel_off = B.CreateAdd(rel_off, llvm::ConstantInt::get(i64_ty, extra_const_off));
        }
        llvm::Value* gep = B.CreateGEP(i8_ty, targets[ti].ai, rel_off);
        if (passes::clone_mem_inst_with_ptr(mi, gep, B)) {
          mi->eraseFromParent();
        }
        if (!targets[ti].is_subbuf && targets[ti].arena_idx == ctx_.stack_alloca_idx) {
          stk_dyn_used = true;
          uint64_t base_off = min_base_va - targets[ti].lo;
          if (extra_const_off < 0 && static_cast<uint64_t>(-extra_const_off) < base_off) {
            base_off -= static_cast<uint64_t>(-extra_const_off);
          }
          stk_min_dyn_off = std::min(stk_min_dyn_off, base_off);
        }
        matched = true;
        break;
      }
    }
    if (!matched) {
      remaining_mem.push_back(mi);
    }
  }

  // Fallback for mixed/escaped pointers (e.g. `select %c, arena_va, %rcx`) that still feed an
  // `addrspace(1)` load/store on an already-dynamically-used arena.
  if (!remaining_mem.empty()) {
    llvm::DenseSet<llvm::Instruction*> cone_insts;
    std::deque<llvm::Value*> work;
    for (llvm::Instruction* mi : remaining_mem) {
      llvm::Value* ptr_op = llvm::isa<llvm::LoadInst>(mi) ? llvm::cast<llvm::LoadInst>(mi)->getPointerOperand()
                                                          : llvm::cast<llvm::StoreInst>(mi)->getPointerOperand();
      work.push_back(ptr_op);
    }
    while (!work.empty() && cone_insts.size() < 256) {
      llvm::Value* v = work.front();
      work.pop_front();
      auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
      if (!inst || !cone_insts.insert(inst).second) continue;
      for (llvm::Value* op : inst->operands()) {
        if (llvm::isa<llvm::Instruction>(op)) work.push_back(op);
      }
    }

    const uint64_t ptr_mask = (ptr_bits_ == 32) ? 0xFFFFFFFFULL : ~0ULL;
    auto is_neg_arena_user = [](const llvm::Instruction& inst) -> bool {
      unsigned opc = inst.getOpcode();
      return opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Select ||
             opc == llvm::Instruction::PHI;
    };
    llvm::DenseMap<int, llvm::Value*> arena_base_ints;
    for (llvm::Instruction* inst : cone_insts) {
      auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(inst);
      auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(inst);
      for (unsigned oi = 0; oi < inst->getNumOperands(); ++oi) {
        if (sw_inst && oi >= 2) continue;
        if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) continue;
        auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inst->getOperand(oi));
        if (!ci || ci->getBitWidth() != ptr_bits_) continue;
        VA va = ci->getZExtValue();
        VA neg_va = (0ULL - va) & ptr_mask;
        for (const auto& tgt : targets) {
          if (tgt.is_subbuf) continue;
          if (tgt.arena_idx == ctx_.stack_alloca_idx && !stk_dyn_used) continue;
          bool is_pos = (va >= tgt.lo && va < tgt.hi);
          bool is_neg = !is_pos && is_neg_arena_user(*inst) && (neg_va >= tgt.lo && neg_va < tgt.hi);
          if (is_pos || is_neg) {
            VA eff_va = is_pos ? va : neg_va;
            llvm::Value*& base_int = arena_base_ints[tgt.arena_idx];
            if (!base_int) {
              llvm::IRBuilder<> pb(tgt.ai->getNextNode());
              base_int = pb.CreatePtrToInt(tgt.ai, iptr_ty, "karyo_arena_base");
            }
            llvm::IRBuilder<> ab(llvm::cast<llvm::Instruction>(base_int)->getNextNode());
            llvm::Value* repl = is_pos ? ab.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty, eff_va - tgt.lo))
                                       : ab.CreateSub(llvm::ConstantInt::get(iptr_ty, tgt.lo - eff_va), base_int);
            inst->setOperand(oi, repl);
            if (tgt.arena_idx == ctx_.stack_alloca_idx) {
              stk_dyn_used = true;
              stk_min_dyn_off = std::min<uint64_t>(stk_min_dyn_off, eff_va - tgt.lo);
            }
            break;
          }
        }
      }
    }
  }

  return {stk_dyn_used, stk_min_dyn_off};
}

void ConcolicPostOptimizer::compact_dynamic_stack_arena(uint64_t min_dyn_off) {
  if (ctx_.stack_alloca_idx < 0) return;
  llvm::AllocaInst* stk_alloca = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx));
  if (!stk_alloca) return;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  uint64_t stk_size = ctx_.arenas[ctx_.stack_alloca_idx].size;
  uint64_t min_off = std::min(min_dyn_off, stk_size);

  std::vector<llvm::MemSetInst*> memsets;
  std::vector<llvm::GetElementPtrInst*> geps;
  std::vector<llvm::PtrToIntInst*> ptis;
  for (llvm::User* u : stk_alloca->users()) {
    if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
      if (msi->getRawDest() != stk_alloca) return;
      memsets.push_back(msi);
    } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(u)) {
      llvm::APInt ap(dl.getIndexTypeSizeInBits(gep->getType()), 0);
      if (gep->accumulateConstantOffset(dl, ap)) {
        int64_t off = ap.getSExtValue();
        if (off < 0) return;
        min_off = std::min<uint64_t>(min_off, static_cast<uint64_t>(off));
      } else if (gep->getNumIndices() != 1 || !gep->getSourceElementType()->isIntegerTy(8)) {
        return;
      } else {
        llvm::ConstantRange r = passes::compute_value_range_native(gep->getOperand(1), dl, 8);
        if (r.isEmptySet() || r.isFullSet() || r.getSignedMin().isNegative() || r.getUnsignedMax().ugt(stk_size)) {
          return;
        }
        min_off = std::min<uint64_t>(min_off, r.getUnsignedMin().getZExtValue());
      }
      geps.push_back(gep);
    } else if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(u)) {
      ptis.push_back(pti);
    } else {
      return;
    }
  }

  uint64_t compact_lo_off = (min_off > 256 ? (min_off - 256) : 0) & ~0xFULL;
  if (compact_lo_off == 0 || compact_lo_off >= stk_size) return;
  uint64_t compact_sz = stk_size - compact_lo_off;

  auto* i8_ty = llvm::Type::getInt8Ty(*lctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
  llvm::IRBuilder<> eb(stk_alloca);
  auto* new_ai = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, compact_sz), nullptr, "karyo_cstack_frame");
  new_ai->setAlignment(llvm::Align(16));
  eb.CreateMemSet(new_ai, llvm::ConstantInt::get(i8_ty, 0), compact_sz, llvm::Align(16));

  for (llvm::GetElementPtrInst* gep : geps) {
    llvm::APInt ap(dl.getIndexTypeSizeInBits(gep->getType()), 0);
    if (gep->accumulateConstantOffset(dl, ap)) {
      uint64_t new_off = static_cast<uint64_t>(ap.getSExtValue()) - compact_lo_off;
      llvm::IRBuilder<> gb(gep);
      llvm::Value* new_gep = gb.CreateInBoundsGEP(i8_ty, new_ai, llvm::ConstantInt::get(i64_ty, new_off));
      gep->replaceAllUsesWith(new_gep);
      gep->eraseFromParent();
    } else {
      llvm::Value* idx = gep->getOperand(1);
      llvm::IRBuilder<> gb(gep);
      llvm::Value* adj = gb.CreateSub(idx, llvm::ConstantInt::get(idx->getType(), compact_lo_off));
      gep->setOperand(0, new_ai);
      gep->setOperand(1, adj);
    }
  }
  for (llvm::PtrToIntInst* pti : ptis) {
    llvm::IRBuilder<> pb(pti->getNextNode());
    pti->setOperand(0, new_ai);
    llvm::Value* adj = pb.CreateSub(pti, llvm::ConstantInt::get(pti->getType(), compact_lo_off));
    pti->replaceUsesWithIf(adj, [&](llvm::Use& u) { return u.getUser() != adj; });
  }
  for (llvm::MemSetInst* msi : memsets) {
    msi->eraseFromParent();
  }
  stk_alloca->eraseFromParent();
  arena_allocas_[ctx_.stack_alloca_idx] = new_ai;
  ctx_.arenas[ctx_.stack_alloca_idx].base_va += compact_lo_off;
  ctx_.arenas[ctx_.stack_alloca_idx].size = compact_sz;
}

bool ConcolicPostOptimizer::resolve_folded_constant_indirect_calls() {
  if (!fn_ || fn_->empty()) return false;
  auto* iptr_ty = llvm::Type::getIntNTy(*lctx_, ptr_bits_);

  std::vector<llvm::CallInst*> to_erase;
  std::vector<llvm::Instruction*> maybe_dead_ptrs;
  std::unordered_set<std::string> candidate_sentinel_sites;
  const VA ptr_mask = (ptr_bits_ == 64) ? ~0ULL : ((1ULL << ptr_bits_) - 1ULL);
  const VA sentinel_masked = ctx_.opts.sentinel_va & ptr_mask;
  bool changed = false;

  for (llvm::BasicBlock& bb : *fn_) {
    for (llvm::Instruction& inst : bb) {
      auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!call) continue;
      if (call->getCalledFunction() && call->getCalledFunction()->getName() == intrinsics::kJumpIndirect &&
          call->arg_size() >= 1) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
            ci && ci->getBitWidth() <= 64 && (ci->getZExtValue() & ptr_mask) == sentinel_masked) {
          if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
            if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
              candidate_sentinel_sites.insert(mds->getString().str());
            }
          }
          to_erase.push_back(call);
          changed = true;
        }
        continue;
      }
      if (call->getCalledFunction() != nullptr) continue;
      if (call->getType() != iptr_ty && !(ctx_.arch == Arch::X86 && call->getType()->isIntegerTy(64))) continue;
      llvm::Value* callee = call->getCalledOperand();
      if (!callee || llvm::Operator::getOpcode(callee) != llvm::Instruction::IntToPtr) continue;
      auto* ci = llvm::dyn_cast<llvm::ConstantInt>(llvm::cast<llvm::Operator>(callee)->getOperand(0));
      if (!ci || ci->getBitWidth() > 64) continue;

      VA target = ci->getZExtValue();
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
      if (arity < 0 || arity > 12 || static_cast<unsigned>(arity) > call->arg_size()) continue;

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
  if (!candidate_sentinel_sites.empty()) {
    for (llvm::BasicBlock& bb : *fn_) {
      for (llvm::Instruction& inst : bb) {
        auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != intrinsics::kJumpIndirect) {
          continue;
        }
        if (auto* md = call->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
          if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
            candidate_sentinel_sites.erase(mds->getString().str());
          }
        }
      }
    }
    result_.resolved_sentinel_sites.insert(candidate_sentinel_sites.begin(), candidate_sentinel_sites.end());
  }
  if (auto* jfn = mod_->getFunction(intrinsics::kJumpIndirect); jfn && jfn->use_empty()) {
    jfn->eraseFromParent();
  }
  for (llvm::Instruction* p : maybe_dead_ptrs) {
    if (p && p->use_empty()) p->eraseFromParent();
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
