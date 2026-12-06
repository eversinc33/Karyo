#include "post_opt.hpp"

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

void ConcolicPostOptimizer::run_regs_only() {
  if (!fn_ || fn_->empty()) return;
  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(*lctx_), {llvm::PointerType::get(*lctx_, 0)}, false);
  auto keep_fn = mod_->getOrInsertFunction("__karyo_keep_arena", keep_ty);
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
  if (auto* kf = mod_->getFunction("__karyo_keep_arena"); kf && kf->use_empty()) {
    kf->eraseFromParent();
  }
}

void ConcolicPostOptimizer::run_full() {
  if (!fn_ || fn_->empty()) return;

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
      ctx_.lm.promote_memory_arena(ctx_.arenas[i].base_va, static_cast<uint32_t>(ctx_.arenas[i].size), aname,
                                   /*zero_init=*/true);
    }
  };

  // Promote already-constant `addrspace(1)` accesses into existing arenas BEFORE anchoring
  // and Round-1 SROA so SROA never drops stores whose loads are still in `addrspace(1)`.
  ctx_.lm.fold_overlay_constants(fold_ov);
  promote_all_arenas(/*allow_create_new=*/true);

  // Pre-carve external-call stack buffers into small isolated sub-allocas.
  auto sub_bufs = precarve_ext_stack_subbuffers();
  auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(*lctx_), {llvm::PointerType::get(*lctx_, 0)}, false);
  auto keep_fn = mod_->getOrInsertFunction("__karyo_keep_subbuf", keep_ty);
  std::vector<llvm::WeakVH> keep_calls;

  // Determine precisely which arenas actually need Round-1 anchoring: only when dynamic
  // `addrspace(1)` accesses exist AND an arena address constant survives in the IR (e.g.
  // `lea rdi, [rsp]` before `rep stosb` or indexed stack buffer arithmetic).
  std::vector<bool> anchor_arena(ctx_.arenas.size(), false);
  if (ctx_.opts.attach_dynamic_arena_accesses && !ctx_.arenas.empty()) {
    bool has_dyn_as1 = false;
    for (auto& BB : *fn_) {
      for (auto& I : BB) {
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (ld->getPointerAddressSpace() == kTargetAS && !llvm::isa<llvm::Constant>(ld->getPointerOperand())) {
            has_dyn_as1 = true;
            break;
          }
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (st->getPointerAddressSpace() == kTargetAS && !llvm::isa<llvm::Constant>(st->getPointerOperand())) {
            has_dyn_as1 = true;
            break;
          }
        }
      }
      if (has_dyn_as1) break;
    }
    if (has_dyn_as1) {
      for (auto& BB : *fn_) {
        for (auto& I : BB) {
          for (llvm::Value* op : I.operands()) {
            auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op);
            if (!ci || ci->getBitWidth() != ptr_bits_) continue;
            VA va = ci->getZExtValue();
            for (size_t i = 0; i < ctx_.arenas.size(); ++i) {
              if (anchor_arena[i] || ctx_.arenas[i].size == 0) continue;
              if (va >= ctx_.arenas[i].base_va && va < ctx_.arenas[i].base_va + ctx_.arenas[i].size) {
                anchor_arena[i] = true;
              }
            }
          }
        }
      }
    }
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
  ctx_.lm.run_passes("simplifycfg,sroa,early-cse,partial_reg_cleanup,instcombine,mba_simplify,instcombine,simplifycfg",
                     &fold_ov);

  // Promote newly-constant and select-predicated `addrspace(1)` accesses into still-live arenas
  // BEFORE attaching dynamic indexed accesses, so 2-way predicated accesses become constant
  // `addrspace(0)` GEPs instead of escaping the arena via `ptrtoint` or dynamic GEPs.
  ctx_.lm.fold_overlay_constants(fold_ov);
  promote_all_arenas(/*allow_create_new=*/false);

  // Attach pointer-induction loops and (when enabled) dynamic arena-derived `addrspace(1)` accesses
  // to their sub-buffer / arena allocas, then release the anchors for Round 2/3 optimization.
  attach_induction_loops_to_subbuffers(sub_bufs);
  bool stk_dyn_used = false;
  uint64_t stk_min_dyn_off = UINT64_MAX;
  if (ctx_.opts.attach_dynamic_arena_accesses) {
    std::tie(stk_dyn_used, stk_min_dyn_off) = attach_dynamic_accesses_to_arenas(sub_bufs);
  }
  for (const llvm::WeakVH& vh : keep_calls) {
    if (auto* kc = llvm::dyn_cast_or_null<llvm::CallInst>(vh); kc && kc->getParent()) {
      kc->eraseFromParent();
    }
  }
  if (auto* kf = mod_->getFunction("__karyo_keep_subbuf"); kf && kf->use_empty()) {
    kf->eraseFromParent();
  }
  if (stk_dyn_used) {
    compact_dynamic_stack_arena(stk_min_dyn_off);
  }

  // Promote any remaining constant `addrspace(1)` accesses into still-live arenas and
  // fold Constant `OverlayMap` loads (never recreating an already-scalarized zero-init arena).
  ctx_.lm.fold_overlay_constants(fold_ov);
  promote_all_arenas(/*allow_create_new=*/false);

  // Round 2: SROA on `%vmctx` & `%karyo_cstack` + byte-granular forwarding + GVN + DSE + MBA.
  ctx_.lm.forward_alloca_loads();
  std::string r2 =
      "sroa,early-cse,gvn,partial_reg_cleanup,instcombine,mba_simplify,branch_cond_prop,finite_set_prop,"
      "simplifycfg,dse,adce,simplifycfg";
  if (ctx_.opts.run_cobra_mba) {
    r2 += ",cobra_mba,instcombine";
  }
  ctx_.lm.run_passes(r2, &fold_ov);
  ctx_.lm.fold_overlay_constants(fold_ov);

  // Remap external-call stack sync helpers & materialize compact local stack frame if needed.
  remap_ext_stack_helpers_and_frame();

  // Round 3: Collapse split 32/64-bit PHIs + full LLVM O3 (or custom `opt_pipeline`) +
  // byte-granular scalarization/forwarding for any misaligned overlapping non-escaping allocas.
  const std::string round3_pipe =
      ctx_.opts.opt_pipeline.empty()
          ? "cleanup_split_phis,default<O3>,mba_simplify,branch_cond_prop,finite_set_prop,adce"
          : ctx_.opts.opt_pipeline;
  ctx_.lm.run_passes(round3_pipe, &fold_ov);
  bool byte_changed = scalarize_small_byte_allocas(*fn_);
  byte_changed |= (ctx_.lm.forward_alloca_loads() > 0);
  if (byte_changed) {
    ctx_.lm.run_passes(round3_pipe, &fold_ov);
  }
  if (resolve_folded_constant_indirect_calls()) {
    ctx_.lm.run_passes("dce,adce,simplifycfg", &fold_ov);
  }
  if (localize_synthetic_stack_frame()) {
    ctx_.lm.run_passes("function(instcombine<no-verify-fixpoint>,dce,adce)", &fold_ov);
  }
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
          ctx_.unresolved_sites.push_back(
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
          if (nm == "__karyo_ext_stack_read" || nm == "__karyo_ext_stack_write") {
            helper_calls.push_back(ci);
          }
        }
      }
    }
  }
  for (auto* ci : helper_calls) {
    llvm::IRBuilder<> B(ci);
    // Keep these accesses volatile so mem2reg/DSE never folds stale pre-call values across calls.
    if (ci->getCalledFunction()->getName() == "__karyo_ext_stack_read") {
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
  if (auto* rd = mod_->getFunction("__karyo_ext_stack_read"); rd && rd->use_empty()) {
    rd->eraseFromParent();
  }
  if (auto* wr = mod_->getFunction("__karyo_ext_stack_write"); wr && wr->use_empty()) {
    wr->eraseFromParent();
  }

  // 2. If any synthetic stack addresses `[stack_base, stack_top)` survived SROA (e.g., stack
  // out-parameter buffers passed by pointer to Win32 APIs), materialize a compact local stack
  // alloca `%karyo_local_frame` so compiled COFF code uses real runtime stack memory.
  localize_synthetic_stack_frame();

  // 3. Prune unused declarations.
  std::vector<llvm::Function*> dead_decls;
  for (auto& F : *mod_) {
    if (F.isDeclaration() && F.use_empty()) dead_decls.push_back(&F);
  }
  for (auto* df : dead_decls)
    df->eraseFromParent();
}

bool ConcolicPostOptimizer::localize_synthetic_stack_frame() {
  if (!fn_ || fn_->empty() || !ctx_.opts.fresh_stack || ctx_.opts.stack_base >= ctx_.opts.stack_top) {
    return false;
  }

  auto* iptr_ty = llvm::Type::getIntNTy(*lctx_, ptr_bits_);
  auto* i8_ty = llvm::Type::getInt8Ty(*lctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
  auto* ptr0_ty = llvm::PointerType::get(*lctx_, 0);
  const uint64_t ptr_mask = (ptr_bits_ == 32) ? 0xFFFFFFFFULL : ~0ULL;

  auto is_neg_stack_const_user = [](const llvm::Instruction& inst) -> bool {
    unsigned opc = inst.getOpcode();
    return opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Select ||
           opc == llvm::Instruction::PHI;
  };

  std::set<VA> live_stack_vas;
  for (auto& BB : *fn_) {
    for (auto& I : BB) {
      auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
      auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
      for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
        if (sw_inst && oi >= 2) continue;
        if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
          continue;
        }
        llvm::Value* opv = I.getOperand(oi);
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(opv)) {
          if (ci->getBitWidth() == ptr_bits_) {
            uint64_t v = ci->getZExtValue();
            if (v >= ctx_.opts.stack_base && v < ctx_.opts.stack_top) {
              live_stack_vas.insert(v);
            } else if (is_neg_stack_const_user(I)) {
              uint64_t neg_v = (0ULL - v) & ptr_mask;
              if (neg_v >= ctx_.opts.stack_base && neg_v < ctx_.opts.stack_top) {
                live_stack_vas.insert(neg_v);
              }
            }
          }
        } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(opv)) {
          if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
              uint64_t v = ci->getZExtValue();
              if (v >= ctx_.opts.stack_base && v < ctx_.opts.stack_top) {
                live_stack_vas.insert(v);
              }
            }
          }
        }
      }
    }
  }

  llvm::AllocaInst* frame_alloca = llvm::dyn_cast_or_null<llvm::AllocaInst>(local_frame_alloca_);
  if (frame_alloca && !frame_alloca->getParent()) frame_alloca = nullptr;
  VA frame_lo = local_frame_lo_;
  VA frame_hi = local_frame_hi_;

  if (!frame_alloca && live_stack_vas.empty()) {
    return false;
  }

  bool changed = false;

  if (!frame_alloca) {
    // Reuse the live stack arena alloca whenever it covers all surviving synthetic stack VAs
    // so stack accesses are never split across two distinct allocas.
    if (ctx_.stack_alloca_idx >= 0) {
      if (auto* live_stk = live_arena_alloca(static_cast<size_t>(ctx_.stack_alloca_idx))) {
        VA arena_lo = ctx_.arenas[ctx_.stack_alloca_idx].base_va;
        VA arena_hi = arena_lo + ctx_.arenas[ctx_.stack_alloca_idx].size;
        if (*live_stack_vas.begin() >= arena_lo && *live_stack_vas.rbegin() < arena_hi) {
          frame_alloca = live_stk;
          frame_lo = arena_lo;
          frame_hi = arena_hi;
        }
      }
    }

    if (!frame_alloca) {
      llvm::IRBuilder<> eb(&fn_->getEntryBlock(), fn_->getEntryBlock().getFirstInsertionPt());
      frame_lo = (*live_stack_vas.begin()) & ~0xFULL;
      VA min_hi = ((*live_stack_vas.rbegin()) + 64ULL + 0xFULL) & ~0xFULL;
      frame_hi = std::max<VA>(ctx_.opts.stack_top, min_hi);
      auto* frame_ty = llvm::ArrayType::get(i8_ty, frame_hi - frame_lo);
      frame_alloca = eb.CreateAlloca(frame_ty, nullptr, "karyo_local_frame");
      frame_alloca->setAlignment(llvm::Align(16));
      changed = true;
    }
    local_frame_alloca_ = frame_alloca;
    local_frame_lo_ = frame_lo;
    local_frame_hi_ = frame_hi;
  } else if (!live_stack_vas.empty() && (*live_stack_vas.begin() < frame_lo || *live_stack_vas.rbegin() >= frame_hi)) {
    // Grow an existing local frame alloca cleanly if post-optimization unfolded a wider stack offset.
    VA new_lo = std::min<VA>(frame_lo, (*live_stack_vas.begin()) & ~0xFULL);
    VA min_hi = ((*live_stack_vas.rbegin()) + 64ULL + 0xFULL) & ~0xFULL;
    VA new_hi = std::max<VA>({frame_hi, ctx_.opts.stack_top, min_hi});
    std::vector<llvm::Instruction*> dead_lifetimes;
    for (llvm::User* u : frame_alloca->users()) {
      if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u)) {
        auto id = ii->getIntrinsicID();
        if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) {
          dead_lifetimes.push_back(ii);
        }
      }
    }
    for (llvm::Instruction* dl : dead_lifetimes) {
      dl->eraseFromParent();
    }
    llvm::IRBuilder<> eb(frame_alloca);
    auto* new_alloca = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, new_hi - new_lo), nullptr, "karyo_local_frame");
    new_alloca->setAlignment(llvm::Align(16));
    llvm::Value* shifted =
        (new_lo < frame_lo) ? eb.CreateInBoundsGEP(i8_ty, new_alloca, llvm::ConstantInt::get(i64_ty, frame_lo - new_lo))
                            : static_cast<llvm::Value*>(new_alloca);
    frame_alloca->replaceAllUsesWith(shifted);
    frame_alloca->eraseFromParent();
    frame_alloca = new_alloca;
    frame_lo = new_lo;
    frame_hi = new_hi;
    local_frame_alloca_ = frame_alloca;
    local_frame_base_int_ = nullptr;
    local_frame_lo_ = frame_lo;
    local_frame_hi_ = frame_hi;
    changed = true;
  }

  llvm::Instruction* frame_base_inst = llvm::dyn_cast_or_null<llvm::Instruction>(local_frame_base_int_);
  if (frame_base_inst && !frame_base_inst->getParent()) frame_base_inst = nullptr;

  std::unordered_set<llvm::Instruction*> generated_frame_insts;
  if (frame_base_inst) generated_frame_insts.insert(frame_base_inst);

  auto get_frame_base_int = [&]() -> llvm::Value* {
    if (frame_base_inst) return frame_base_inst;
    llvm::IRBuilder<> eb(frame_alloca->getNextNode());
    frame_base_inst = llvm::cast<llvm::Instruction>(eb.CreatePtrToInt(frame_alloca, iptr_ty, "local_frame_base"));
    local_frame_base_int_ = frame_base_inst;
    generated_frame_insts.insert(frame_base_inst);
    return frame_base_inst;
  };

  std::unordered_map<VA, llvm::Value*> stk_int_vals;
  auto get_stk_int = [&](VA sva) -> llvm::Value* {
    if (auto it = stk_int_vals.find(sva); it != stk_int_vals.end()) return it->second;
    llvm::Value* base_v = get_frame_base_int();
    llvm::IRBuilder<> eb(llvm::cast<llvm::Instruction>(base_v)->getNextNode());
    llvm::Value* val =
        (sva == frame_lo) ? base_v : eb.CreateAdd(base_v, llvm::ConstantInt::get(iptr_ty, sva - frame_lo));
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(val)) generated_frame_insts.insert(inst);
    stk_int_vals[sva] = val;
    return val;
  };

  std::unordered_map<VA, llvm::Value*> neg_stk_int_vals;
  auto get_neg_stk_int = [&](VA sva) -> llvm::Value* {
    if (auto it = neg_stk_int_vals.find(sva); it != neg_stk_int_vals.end()) return it->second;
    llvm::Value* base_v = get_frame_base_int();
    llvm::IRBuilder<> eb(llvm::cast<llvm::Instruction>(base_v)->getNextNode());
    // Rewrite `-sva` as `(frame_lo - sva) - frame_base_int` so `sva_a + (-sva_b)` cancels `frame_base_int`.
    llvm::Value* val = eb.CreateSub(llvm::ConstantInt::get(iptr_ty, frame_lo - sva), base_v);
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(val)) generated_frame_insts.insert(inst);
    neg_stk_int_vals[sva] = val;
    return val;
  };

  if (!live_stack_vas.empty()) {
    llvm::IRBuilder<> eb(frame_alloca->getNextNode());
    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : *fn_) {
      for (auto& I : BB) {
        if (generated_frame_insts.contains(&I)) continue;
        // Rewrite direct ConstantExpr::IntToPtr loads/stores into addrspace(0) GEPs on
        // `frame_alloca` instead of casting `frame_alloca` into addrspace(1).
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I); ld && ld->getPointerAddressSpace() == kTargetAS) {
          if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ld->getPointerOperand());
              ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
              VA v = ci->getZExtValue();
              if (live_stack_vas.contains(v)) {
                llvm::IRBuilder<> B(ld);
                llvm::Value* gep =
                    B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                auto* nld = B.CreateAlignedLoad(ld->getType(), gep, ld->getAlign(), ld->isVolatile());
                ld->replaceAllUsesWith(nld);
                to_erase.push_back(ld);
                changed = true;
                continue;
              }
            }
          }
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I); st && st->getPointerAddressSpace() == kTargetAS) {
          if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(st->getPointerOperand());
              ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
              VA v = ci->getZExtValue();
              if (live_stack_vas.contains(v)) {
                llvm::IRBuilder<> B(st);
                llvm::Value* gep =
                    B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                B.CreateAlignedStore(st->getValueOperand(), gep, st->getAlign(), st->isVolatile());
                to_erase.push_back(st);
                changed = true;
                continue;
              }
            }
          }
        }

        auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
        auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
        for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
          if (sw_inst && oi >= 2) continue;
          if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
            continue;
          }
          llvm::Value* opv = I.getOperand(oi);
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(opv)) {
            if (ci->getBitWidth() == ptr_bits_) {
              VA v = ci->getZExtValue();
              if (live_stack_vas.contains(v)) {
                llvm::Value* repl = get_stk_int(v);
                if (&I != repl) {
                  I.setOperand(oi, repl);
                  changed = true;
                }
              } else if (is_neg_stack_const_user(I)) {
                VA neg_v = (0ULL - v) & ptr_mask;
                if (live_stack_vas.contains(neg_v)) {
                  llvm::Value* repl = get_neg_stk_int(neg_v);
                  if (&I != repl) {
                    I.setOperand(oi, repl);
                    changed = true;
                  }
                }
              }
            }
          } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(opv)) {
            if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
                VA v = ci->getZExtValue();
                if (live_stack_vas.contains(v)) {
                  llvm::Value* gep =
                      eb.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                  if (gep->getType() == ce->getType()) {
                    I.setOperand(oi, gep);
                  } else {
                    I.setOperand(oi, eb.CreateIntToPtr(get_stk_int(v), ce->getType()));
                  }
                  changed = true;
                }
              }
            }
          }
        }
      }
    }
    for (llvm::Instruction* dead : to_erase) {
      dead->eraseFromParent();
    }
  }

  // Convert any `addrspace(1)` loads/stores whose pointer is derived from `frame_alloca` /
  // `frame_base_int` (including GEP or Select wrappers) into `addrspace(0)` loads/stores so
  // `frame_alloca` is never accessed through `addrspace(1)`.
  auto derives_from_frame = [&](llvm::Value* v) -> bool {
    std::unordered_set<llvm::Value*> seen;
    std::vector<llvm::Value*> work{v};
    while (!work.empty()) {
      llvm::Value* cur = work.back();
      work.pop_back();
      if (!cur || !seen.insert(cur).second) continue;
      if (cur == frame_alloca || (frame_base_inst && cur == frame_base_inst)) return true;
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
        if (llvm::isa<llvm::LoadInst>(inst) || llvm::isa<llvm::CallBase>(inst)) continue;
        for (llvm::Value* op : inst->operands()) {
          if (llvm::isa<llvm::Instruction>(op) || llvm::isa<llvm::Operator>(op)) {
            work.push_back(op);
          }
        }
      }
    }
    return false;
  };
  auto rewrite_as1_ptr_to_as0 = [&](llvm::Value* ptr_op, llvm::IRBuilder<>& B, auto& self, int depth) -> llvm::Value* {
    if (!ptr_op || depth > 12) return nullptr;
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) {
      if (derives_from_frame(itp->getOperand(0))) {
        return B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
      }
      return nullptr;
    }
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr_op); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
        VA v = ci->getZExtValue();
        if (v >= frame_lo && v < frame_hi) {
          return B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
        }
      }
      return nullptr;
    }
    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_op)) {
      llvm::Value* base0 = self(gep->getPointerOperand(), B, self, depth + 1);
      if (!base0) return nullptr;
      llvm::SmallVector<llvm::Value*, 4> idxs(gep->idx_begin(), gep->idx_end());
      return B.CreateGEP(gep->getSourceElementType(), base0, idxs);
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(ptr_op)) {
      llvm::Value* t0 = self(sel->getTrueValue(), B, self, depth + 1);
      llvm::Value* f0 = self(sel->getFalseValue(), B, self, depth + 1);
      if (t0 && f0) {
        return B.CreateSelect(sel->getCondition(), t0, f0);
      }
      return nullptr;
    }
    return nullptr;
  };

  std::vector<llvm::Instruction*> as_erase;
  for (auto& BB : *fn_) {
    for (auto& I : BB) {
      if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I); ld && ld->getPointerAddressSpace() == kTargetAS) {
        llvm::IRBuilder<> B(ld);
        if (llvm::Value* p0 = rewrite_as1_ptr_to_as0(ld->getPointerOperand(), B, rewrite_as1_ptr_to_as0, 0)) {
          auto* nld = B.CreateAlignedLoad(ld->getType(), p0, ld->getAlign(), ld->isVolatile());
          ld->replaceAllUsesWith(nld);
          as_erase.push_back(ld);
          changed = true;
        }
      } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I); st && st->getPointerAddressSpace() == kTargetAS) {
        llvm::IRBuilder<> B(st);
        if (llvm::Value* p0 = rewrite_as1_ptr_to_as0(st->getPointerOperand(), B, rewrite_as1_ptr_to_as0, 0)) {
          B.CreateAlignedStore(st->getValueOperand(), p0, st->getAlign(), st->isVolatile());
          as_erase.push_back(st);
          changed = true;
        }
      }
    }
  }
  for (llvm::Instruction* dead : as_erase) {
    dead->eraseFromParent();
  }
  return changed;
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
        if (auto* cf = ci->getCalledFunction(); cf && cf->getName() == "__karyo_ext_stack_write") {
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
        llvm::APInt ap(64, 0);
        if (gep->accumulateConstantOffset(dl, ap)) {
          int64_t off = ap.getSExtValue();
          if (off >= static_cast<int64_t>(rel_lo) && off < static_cast<int64_t>(rel_hi)) {
            geps_to_move.push_back(gep);
          }
        }
      }
    }
    for (llvm::GetElementPtrInst* gep : geps_to_move) {
      llvm::APInt ap(64, 0);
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
      llvm::Value* ptr_op = nullptr;
      if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (ld->getPointerAddressSpace() == kTargetAS) ptr_op = ld->getPointerOperand();
      } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        if (st->getPointerAddressSpace() == kTargetAS) ptr_op = st->getPointerOperand();
      }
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
    if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(acc.mem_inst)) {
      auto* nld = B.CreateAlignedLoad(ld->getType(), gep, ld->getAlign());
      ld->replaceAllUsesWith(nld);
      ld->eraseFromParent();
    } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(acc.mem_inst)) {
      B.CreateAlignedStore(st->getValueOperand(), gep, st->getAlign());
      st->eraseFromParent();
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

  auto is_plausible_offset = [](llvm::Value* v, auto& self, int depth) -> bool {
    if (depth > 8) return false;
    if (llvm::isa<llvm::Argument>(v)) {
      return v->getType()->isIntegerTy();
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
          return sh->getBitWidth() <= 64 && sh->getZExtValue() <= 4 && self(bo->getOperand(0), self, depth + 1);
        }
        return false;
      }
      if (opc == llvm::Instruction::Mul) {
        if (auto* mc = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          int64_t mv = mc->getSExtValue();
          return mv >= -16 && mv <= 16 && self(bo->getOperand(0), self, depth + 1);
        }
        return false;
      }
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
          opc == llvm::Instruction::Or) {
        return self(bo->getOperand(0), self, depth + 1) && self(bo->getOperand(1), self, depth + 1);
      }
      return false;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      return self(sel->getTrueValue(), self, depth + 1) && self(sel->getFalseValue(), self, depth + 1);
    }
    return false;
  };

  auto can_derive = [&](llvm::Value* v, VA lo, VA hi, llvm::DenseSet<llvm::PHINode*>& active_phis, bool& has_base,
                        VA& min_base_va, auto& self, int depth) -> bool {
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
        if (!self(phi->getIncomingValue(pi), lo, hi, active_phis, has_base, min_base_va, self, depth + 1)) {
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
        if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
            is_plausible_offset(op1, is_plausible_offset, 0) &&
            self(op0, lo, hi, active_phis, has_base, min_base_va, self, depth + 1)) {
          return true;
        }
        if (!contains_va_in_range(op0, lo, hi, contains_va_in_range, 0) &&
            is_plausible_offset(op0, is_plausible_offset, 0) &&
            self(op1, lo, hi, active_phis, has_base, min_base_va, self, depth + 1)) {
          return true;
        }
        return false;
      }
      if (opc == llvm::Instruction::Sub) {
        llvm::Value* op0 = bo->getOperand(0);
        llvm::Value* op1 = bo->getOperand(1);
        if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
            is_plausible_offset(op1, is_plausible_offset, 0) &&
            self(op0, lo, hi, active_phis, has_base, min_base_va, self, depth + 1)) {
          return true;
        }
        return false;
      }
      return false;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      return self(sel->getTrueValue(), lo, hi, active_phis, has_base, min_base_va, self, depth + 1) &&
             self(sel->getFalseValue(), lo, hi, active_phis, has_base, min_base_va, self, depth + 1);
    }
    if (auto* cast_i = llvm::dyn_cast<llvm::CastInst>(v)) {
      auto opc = cast_i->getOpcode();
      if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
          cast_i->getOperand(0)->getType()->getIntegerBitWidth() >= 32) {
        return self(cast_i->getOperand(0), lo, hi, active_phis, has_base, min_base_va, self, depth + 1);
      }
    }
    return false;
  };

  auto widen_step = [&](llvm::IRBuilder<>& sb, llvm::Value* step) -> llvm::Value* {
    if (step->getType() == i64_ty) return step;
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
        if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
            can_derive(op0, lo, hi, ap, hb, mb, can_derive, 0)) {
          res = sb.CreateAdd(self(tidx, op0, self), widen_step(sb, op1));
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
      if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (ld->getPointerAddressSpace() == kTargetAS) mem_insts.push_back(ld);
      } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        if (st->getPointerAddressSpace() == kTargetAS) mem_insts.push_back(st);
      }
    }
  }

  std::vector<llvm::Instruction*> remaining_mem;
  for (llvm::Instruction* mi : mem_insts) {
    llvm::Value* ptr_op = llvm::isa<llvm::LoadInst>(mi) ? llvm::cast<llvm::LoadInst>(mi)->getPointerOperand()
                                                        : llvm::cast<llvm::StoreInst>(mi)->getPointerOperand();
    int64_t extra_const_off = 0;
    if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr_op)) {
      llvm::APInt ap(64, 0);
      if (gep->accumulateConstantOffset(dl, ap)) {
        extra_const_off = ap.getSExtValue();
        ptr_op = gep->getPointerOperand();
      }
    }
    auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op);
    if (!itp) {
      remaining_mem.push_back(mi);
      continue;
    }
    llvm::Value* addr = itp->getOperand(0);
    bool matched = false;
    for (size_t ti = 0; ti < targets.size(); ++ti) {
      llvm::DenseSet<llvm::PHINode*> active_phis;
      bool has_base = false;
      VA min_base_va = targets[ti].hi;
      if (can_derive(addr, targets[ti].lo, targets[ti].hi, active_phis, has_base, min_base_va, can_derive, 0) &&
          has_base) {
        llvm::Value* rel_off = build_offset(ti, addr, build_offset);
        llvm::IRBuilder<> B(mi);
        if (extra_const_off != 0) {
          rel_off = B.CreateAdd(rel_off, llvm::ConstantInt::get(i64_ty, extra_const_off));
        }
        llvm::Value* gep = B.CreateGEP(i8_ty, targets[ti].ai, rel_off);
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(mi)) {
          auto* nld = B.CreateAlignedLoad(ld->getType(), gep, ld->getAlign());
          ld->replaceAllUsesWith(nld);
          ld->eraseFromParent();
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(mi)) {
          B.CreateAlignedStore(st->getValueOperand(), gep, st->getAlign());
          st->eraseFromParent();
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
      llvm::APInt ap(64, 0);
      if (gep->accumulateConstantOffset(dl, ap)) {
        int64_t off = ap.getSExtValue();
        if (off < 0) return;
        min_off = std::min<uint64_t>(min_off, static_cast<uint64_t>(off));
      } else if (gep->getNumIndices() != 1 || !gep->getSourceElementType()->isIntegerTy(8)) {
        return;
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
    llvm::APInt ap(64, 0);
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

bool ConcolicPostOptimizer::scalarize_small_byte_allocas(llvm::Function& fn) {
  if (fn.empty()) return false;
  const llvm::DataLayout& dl = fn.getParent()->getDataLayout();
  if (!dl.isLittleEndian()) return false;

  auto is_int_or_intvec = [](llvm::Type* ty, uint32_t& out_bytes) -> bool {
    if (auto* it = llvm::dyn_cast<llvm::IntegerType>(ty)) {
      if (it->getBitWidth() >= 8 && (it->getBitWidth() % 8) == 0) {
        out_bytes = it->getBitWidth() / 8;
        return true;
      }
    } else if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
      if (auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType())) {
        if (et->getBitWidth() >= 8 && (et->getBitWidth() % 8) == 0) {
          out_bytes = (et->getBitWidth() * vt->getNumElements()) / 8;
          return true;
        }
      }
    }
    return false;
  };

  struct AllocaPlan {
    llvm::AllocaInst* ai = nullptr;
    uint64_t bytes = 0;
    std::vector<std::pair<llvm::LoadInst*, uint64_t>> loads;
    std::vector<std::pair<llvm::StoreInst*, uint64_t>> stores;
    std::vector<std::pair<llvm::MemSetInst*, uint64_t>> memsets;
    std::vector<llvm::Instruction*> lifetimes;
    std::vector<llvm::Instruction*> ptr_ops;
  };

  std::vector<AllocaPlan> plans;
  for (llvm::Instruction& inst : fn.getEntryBlock()) {
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (!ai || !ai->isStaticAlloca() || !ai->getAllocatedType()->isAggregateType()) continue;
    auto asz = dl.getTypeAllocSize(ai->getAllocatedType());
    if (asz.isScalable()) continue;
    uint64_t alloc_bytes = asz.getFixedValue();
    if (alloc_bytes == 0 || alloc_bytes > 128) continue;

    AllocaPlan plan;
    plan.ai = ai;
    plan.bytes = alloc_bytes;
    bool ok = true;

    std::vector<llvm::Value*> work{ai};
    std::unordered_set<llvm::Value*> seen{ai};
    while (!work.empty() && ok) {
      llvm::Value* cur = work.back();
      work.pop_back();
      for (llvm::Use& u : cur->uses()) {
        llvm::User* usr = u.getUser();
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          if (seen.insert(gep).second) {
            work.push_back(gep);
            plan.ptr_ops.push_back(gep);
          }
        } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
          if (seen.insert(bc).second) {
            work.push_back(bc);
            plan.ptr_ops.push_back(bc);
          }
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(usr)) {
          uint32_t sz = 0;
          llvm::APInt off(dl.getIndexTypeSizeInBits(cur->getType()), 0);
          llvm::Value* base = cur->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
          int64_t soff = off.getSExtValue();
          if (li->isVolatile() || li->getPointerOperand() != cur || base != ai ||
              !is_int_or_intvec(li->getType(), sz) || soff < 0 || static_cast<uint64_t>(soff) + sz > alloc_bytes) {
            ok = false;
            break;
          }
          plan.loads.emplace_back(li, static_cast<uint64_t>(soff));
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          uint32_t sz = 0;
          llvm::APInt off(dl.getIndexTypeSizeInBits(cur->getType()), 0);
          llvm::Value* base = cur->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
          int64_t soff = off.getSExtValue();
          if (si->isVolatile() || si->getPointerOperand() != cur || si->getValueOperand() == cur || base != ai ||
              !is_int_or_intvec(si->getValueOperand()->getType(), sz) || soff < 0 ||
              static_cast<uint64_t>(soff) + sz > alloc_bytes) {
            ok = false;
            break;
          }
          plan.stores.emplace_back(si, static_cast<uint64_t>(soff));
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
          auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
          llvm::APInt off(dl.getIndexTypeSizeInBits(cur->getType()), 0);
          llvm::Value* base = cur->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
          int64_t soff = off.getSExtValue();
          if (msi->isVolatile() || msi->getRawDest() != cur || !len_ci || base != ai || soff < 0 ||
              static_cast<uint64_t>(soff) + len_ci->getZExtValue() > alloc_bytes) {
            ok = false;
            break;
          }
          plan.memsets.emplace_back(msi, static_cast<uint64_t>(soff));
        } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(usr)) {
          auto id = ii->getIntrinsicID();
          if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) {
            plan.lifetimes.push_back(ii);
          } else {
            ok = false;
            break;
          }
        } else {
          ok = false;
          break;
        }
      }
    }
    if (ok && (!plan.loads.empty() || !plan.stores.empty() || !plan.memsets.empty()) &&
        !ai->getName().starts_with("karyo_regs") &&  // KARYO-ALLOW: LLVM IR alloca name prefix check
        plan.loads.size() + plan.stores.size() <= 128) {
      plans.push_back(std::move(plan));
    }
  }

  if (plans.empty()) return false;

  for (auto& plan : plans) {
    llvm::IRBuilder<> eb(plan.ai);
    auto* i8_ty = eb.getInt8Ty();
    std::vector<llvm::AllocaInst*> byte_ais(plan.bytes);
    for (uint64_t b = 0; b < plan.bytes; ++b) {
      byte_ais[b] = eb.CreateAlloca(i8_ty, nullptr);
    }

    for (auto [msi, off] : plan.memsets) {
      llvm::IRBuilder<> B(msi);
      uint64_t len = llvm::cast<llvm::ConstantInt>(msi->getLength())->getZExtValue();
      llvm::Value* v8 = msi->getValue();
      for (uint64_t b = 0; b < len; ++b) {
        B.CreateStore(v8, byte_ais[off + b]);
      }
      msi->eraseFromParent();
    }

    for (auto [si, off] : plan.stores) {
      llvm::IRBuilder<> B(si);
      llvm::Value* val = si->getValueOperand();
      uint32_t sz = 0;
      is_int_or_intvec(val->getType(), sz);
      if (val->getType()->isVectorTy()) {
        val = B.CreateBitCast(val, B.getIntNTy(sz * 8));
      }
      for (uint32_t b = 0; b < sz; ++b) {
        llvm::Value* bv = val;
        if (sz > 1) {
          if (b > 0) bv = B.CreateLShr(bv, b * 8);
          bv = B.CreateTrunc(bv, i8_ty);
        }
        B.CreateStore(bv, byte_ais[off + b]);
      }
      si->eraseFromParent();
    }

    for (auto [li, off] : plan.loads) {
      llvm::IRBuilder<> B(li);
      uint32_t sz = 0;
      is_int_or_intvec(li->getType(), sz);
      auto* wide_ty = B.getIntNTy(sz * 8);
      llvm::Value* acc = nullptr;
      for (uint32_t b = 0; b < sz; ++b) {
        llvm::Value* lb = B.CreateLoad(i8_ty, byte_ais[off + b]);
        if (sz == 1) {
          acc = lb;
        } else {
          llvm::Value* ext = B.CreateZExt(lb, wide_ty);
          if (b > 0) ext = B.CreateShl(ext, b * 8);
          acc = acc ? B.CreateOr(acc, ext) : ext;
        }
      }
      if (li->getType()->isVectorTy()) {
        acc = B.CreateBitCast(acc, li->getType());
      }
      li->replaceAllUsesWith(acc);
      li->eraseFromParent();
    }

    for (llvm::Instruction* ii : plan.lifetimes) {
      ii->eraseFromParent();
    }
    bool progress = true;
    while (progress) {
      progress = false;
      for (auto it = plan.ptr_ops.rbegin(); it != plan.ptr_ops.rend(); ++it) {
        if (*it && (*it)->use_empty()) {
          (*it)->eraseFromParent();
          *it = nullptr;
          progress = true;
        }
      }
    }
    if (plan.ai->use_empty()) {
      plan.ai->eraseFromParent();
    }
  }
  return true;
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
      if (call->getCalledFunction() && call->getCalledFunction()->getName() == "karyo.jump_indirect" &&
          call->arg_size() >= 1) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
            ci && ci->getBitWidth() <= 64 && (ci->getZExtValue() & ptr_mask) == sentinel_masked) {
          if (auto* md = call->getMetadata("karyo.site"); md && md->getNumOperands() >= 1) {
            if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
              candidate_sentinel_sites.insert(mds->getString().str());
            }
          }
          to_erase.push_back(call);
          changed = true;
        }
        continue;
      }
      if (call->getCalledFunction() != nullptr || call->getType() != iptr_ty) continue;
      llvm::Value* callee = call->getCalledOperand();
      if (!callee || llvm::Operator::getOpcode(callee) != llvm::Instruction::IntToPtr) continue;
      auto* ci = llvm::dyn_cast<llvm::ConstantInt>(llvm::cast<llvm::Operator>(callee)->getOperand(0));
      if (!ci || ci->getBitWidth() > 64) continue;

      VA target = ci->getZExtValue();
      auto opt_eff = ctx_.classify_external_target ? ctx_.classify_external_target(target) : std::nullopt;
      if (!opt_eff || opt_eff->symbol_name.empty()) continue;
      const CallEffect& eff = *opt_eff;

      int arity = eff.arity;
      if (auto* existing = mod_->getFunction(eff.symbol_name)) {
        if (existing->getReturnType() != iptr_ty || existing->isVarArg()) continue;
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
      arity = std::clamp(arity, 0, 12);

      bool args_ok = true;
      std::vector<llvm::Value*> call_args;
      call_args.reserve(static_cast<size_t>(arity));
      for (int a = 0; a < arity; ++a) {
        if (static_cast<unsigned>(a) < call->arg_size()) {
          llvm::Value* av = call->getArgOperand(static_cast<unsigned>(a));
          if (av->getType() != iptr_ty) {
            args_ok = false;
            break;
          }
          call_args.push_back(av);
        } else {
          call_args.push_back(llvm::ConstantInt::get(iptr_ty, 0));
        }
      }
      if (!args_ok) continue;

      std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
      auto* ext_ty = llvm::FunctionType::get(iptr_ty, arg_tys, false);
      auto ext_fn = mod_->getOrInsertFunction(eff.symbol_name, ext_ty);

      llvm::IRBuilder<> B(call);
      llvm::CallInst* repl = B.CreateCall(ext_fn, call_args);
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
        if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != "karyo.jump_indirect") {
          continue;
        }
        if (auto* md = call->getMetadata("karyo.site"); md && md->getNumOperands() >= 1) {
          if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
            candidate_sentinel_sites.erase(mds->getString().str());
          }
        }
      }
    }
    ctx_.resolved_sentinel_sites.insert(candidate_sentinel_sites.begin(), candidate_sentinel_sites.end());
  }
  if (auto* jfn = mod_->getFunction("karyo.jump_indirect"); jfn && jfn->use_empty()) {
    jfn->eraseFromParent();
  }
  for (llvm::Instruction* p : maybe_dead_ptrs) {
    if (p && p->use_empty()) p->eraseFromParent();
  }
  if (!ctx_.auto_bound_syms.empty()) {
    auto* nmd = mod_->getOrInsertNamedMetadata("karyo.extern_syms");
    nmd->clearOperands();
    auto* i64_ty = llvm::Type::getInt64Ty(*lctx_);
    for (const auto& [sym, va] : ctx_.auto_bound_syms) {
      llvm::Metadata* ops[2] = {llvm::MDString::get(*lctx_, sym),
                                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))};
      nmd->addOperand(llvm::MDNode::get(*lctx_, ops));
    }
  }
  return true;
}

}  // namespace karyo::concolic
