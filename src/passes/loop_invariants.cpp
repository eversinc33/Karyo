#include "cone_eval.hpp"
#include "region_slice_internal.hpp"

#include <karyo/alloca_analysis.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalValue.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Support/ModRef.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace karyo::passes {

namespace {

thread_local uint32_t g_hoare_depth = 0;

struct HoareDepthGuard {
  HoareDepthGuard() { ++g_hoare_depth; }
  ~HoareDepthGuard() { --g_hoare_depth; }
};

bool same_init_value(const llvm::Value* a, const llvm::Value* b) {
  if (a == b) return true;
  if (!a || !b || a->getType() != b->getType()) return false;
  if (const auto* ca = llvm::dyn_cast<llvm::ConstantInt>(a)) {
    const auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b);
    return cb && ca->getBitWidth() == cb->getBitWidth() && ca->getValue() == cb->getValue();
  }
  if (llvm::isa<llvm::ConstantPointerNull>(a) && llvm::isa<llvm::ConstantPointerNull>(b)) {
    return true;
  }
  return false;
}

bool alloca_has_any_ptrtoint_or_ascast(const llvm::AllocaInst* ai) {
  llvm::SmallVector<const llvm::Value*, 16> work{ai};
  llvm::SmallPtrSet<const llvm::Value*, 32> visited;
  while (!work.empty()) {
    const llvm::Value* v = work.pop_back_val();
    if (!visited.insert(v).second) continue;
    for (const llvm::User* u : v->users()) {
      if (llvm::isa<llvm::PtrToIntOperator>(u)) return true;
      if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(u)) {
        if (asc->getSrcAddressSpace() != asc->getDestAddressSpace()) return true;
        work.push_back(u);
      } else if (llvm::isa<llvm::GEPOperator>(u) || llvm::isa<llvm::BitCastOperator>(u) ||
                 llvm::isa<llvm::PHINode>(u) || llvm::isa<llvm::SelectInst>(u)) {
        work.push_back(u);
      }
    }
  }
  return false;
}

bool has_any_const_overlay_write(const llvm::Function& fn, Arch arch, const OverlayMap& ov) {
  ir::TargetWriteSummary ptws = ir::TargetWriteSummary::collect(fn, arch);
  for (const auto& cw : ptws.const_writes) {
    if (ov.has_any_constant_overlap(cw.va, cw.bytes, arch)) return true;
  }
  return false;
}

enum class CandidateKind : uint8_t {
  ConstInt,
  ConstNull,
  Global,
  ExternalSSA,
};

struct CandidatePhi {
  size_t phi_index = 0;
  llvm::PHINode* phi = nullptr;
  llvm::Value* init_v = nullptr;
  CandidateKind kind = CandidateKind::ConstInt;
  llvm::APInt const_int;
  unsigned ptr_addrspace = 0;
  std::string global_name;
};

constexpr const char* kDefaultProbeWithOverlay =
    "overlay_fold,fold_luts,mba_simplify,branch_cond_prop,finite_set_prop,forward_alloca_loads,"
    "function(early-cse,instcombine<max-iterations=8;no-verify-fixpoint>,gvn,simplifycfg,dce),"
    "mba_simplify,branch_cond_prop,finite_set_prop,forward_alloca_loads,"
    "function(instcombine<max-iterations=8;no-verify-fixpoint>,gvn,dce)";

constexpr const char* kDefaultProbeNoOverlay =
    "fold_luts,mba_simplify,branch_cond_prop,finite_set_prop,forward_alloca_loads,"
    "function(early-cse,instcombine<max-iterations=8;no-verify-fixpoint>,gvn,simplifycfg,dce),"
    "mba_simplify,branch_cond_prop,finite_set_prop,forward_alloca_loads,"
    "function(instcombine<max-iterations=8;no-verify-fixpoint>,gvn,dce)";

}  // namespace

uint32_t prove_loop_invariants(llvm::Module& mod, Arch arch, const OverlayMap* overlay,
                               const LoopInvariantOptions& opts) {
  if (g_hoare_depth > 0) return 0;
  if (opts.max_loop_blocks == 0 || opts.max_iters == 0 || opts.max_function_rounds == 0) return 0;
  HoareDepthGuard depth_guard;

  VA image_lo = 0;
  VA image_hi = 0;
  if (auto bounds = ir::read_image_bounds(mod)) {
    image_lo = bounds->first;
    image_hi = bounds->second;
  }

  uint32_t total_proved = 0;

  for (llvm::Function& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;

    for (uint32_t round = 0; round < opts.max_function_rounds; ++round) {
      uint32_t round_proved = 0;
      llvm::DominatorTree DT(F);
      llvm::ReversePostOrderTraversal<llvm::Function*> RPOT(&F);

      std::optional<ir::TargetWriteSummary> tws;
      std::optional<ir::TrackedAllocasContext> tctx;
      const llvm::DataLayout& dl = mod.getDataLayout();

      for (llvm::BasicBlock* H : RPOT) {
        if (!H || H == &F.getEntryBlock() || !DT.isReachableFromEntry(H)) continue;

        llvm::SmallVector<llvm::BasicBlock*, 4> back_preds;
        llvm::SmallVector<llvm::BasicBlock*, 4> out_preds;
        llvm::DenseSet<const llvm::BasicBlock*> seen_pred;
        for (llvm::BasicBlock* pred : llvm::predecessors(H)) {
          if (!pred || !DT.isReachableFromEntry(pred)) continue;
          if (!seen_pred.insert(pred).second) continue;
          if (DT.dominates(H, pred)) {
            back_preds.push_back(pred);
          } else {
            out_preds.push_back(pred);
          }
        }
        if (back_preds.empty() || out_preds.empty()) continue;

        // Build natural loop body `L` by walking backwards from reachable backedge predecessors to `H`.
        llvm::DenseSet<const llvm::BasicBlock*> loop_set;
        loop_set.insert(H);
        llvm::SmallVector<const llvm::BasicBlock*, 16> work;
        for (llvm::BasicBlock* bp : back_preds) {
          if (loop_set.insert(bp).second) {
            work.push_back(bp);
          }
        }
        bool too_big = (loop_set.size() > opts.max_loop_blocks);
        while (!work.empty() && !too_big) {
          const llvm::BasicBlock* cur = work.pop_back_val();
          if (cur == H) continue;
          for (const llvm::BasicBlock* pred : llvm::predecessors(cur)) {
            if (!pred || !DT.isReachableFromEntry(pred)) continue;
            if (loop_set.insert(pred).second) {
              if (loop_set.size() > opts.max_loop_blocks) {
                too_big = true;
                break;
              }
              work.push_back(pred);
            }
          }
        }
        if (too_big) continue;

        // Validate strict single-entry natural loop and supported block contents.
        bool loop_eligible = true;
        for (const llvm::BasicBlock* B : loop_set) {
          if (B != H) {
            if (B == &F.getEntryBlock() || !DT.dominates(H, B)) {
              loop_eligible = false;
              break;
            }
            for (const llvm::BasicBlock* pred : llvm::predecessors(B)) {
              if (pred && DT.isReachableFromEntry(pred) && !loop_set.contains(pred)) {
                loop_eligible = false;
                break;
              }
            }
            if (!loop_eligible) break;
          }
          if (!is_supported_region_terminator(B->getTerminator())) {
            loop_eligible = false;
            break;
          }
          for (const llvm::Instruction& I : *B) {
            if (I.isEHPad()) {
              loop_eligible = false;
              break;
            }
          }
          if (!loop_eligible) break;
        }
        if (!loop_eligible) continue;

        // Collect all header PHIs in exact IR order and ensure non-candidate PHIs have passable types.
        std::vector<llvm::PHINode*> header_phis;
        for (llvm::PHINode& phi : H->phis()) {
          if (!is_passable_value_type(phi.getType())) {
            loop_eligible = false;
            break;
          }
          header_phis.push_back(&phi);
        }
        if (!loop_eligible || header_phis.empty()) continue;

        // Discover candidate PHIs `S` whose reachable outside predecessors all supply a single
        // provably non-undef, non-poison invariant initial value.
        const llvm::Instruction* hdr_ctx = H->getFirstNonPHI();
        std::vector<CandidatePhi> active_cands;
        for (size_t phi_idx = 0; phi_idx < header_phis.size(); ++phi_idx) {
          llvm::PHINode* phi = header_phis[phi_idx];
          if (phi->use_empty()) continue;
          llvm::Type* pty = phi->getType();
          if (!pty->isIntegerTy() && !pty->isPointerTy()) continue;

          llvm::Value* init_v = nullptr;
          bool init_ok = true;
          bool saw_out = false;
          for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
            if (!inc_bb || !DT.isReachableFromEntry(inc_bb) || loop_set.contains(inc_bb)) continue;
            llvm::Value* v = phi->getIncomingValue(i);
            if (!saw_out) {
              init_v = v;
              saw_out = true;
            } else if (!same_init_value(init_v, v)) {
              init_ok = false;
              break;
            }
          }
          if (!init_ok || !saw_out || !init_v) continue;
          if (llvm::isa<llvm::UndefValue>(init_v)) continue;

          CandidatePhi cand;
          cand.phi_index = phi_idx;
          cand.phi = phi;
          cand.init_v = init_v;

          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(init_v)) {
            cand.kind = CandidateKind::ConstInt;
            cand.const_int = ci->getValue();
          } else if (auto* cn = llvm::dyn_cast<llvm::ConstantPointerNull>(init_v)) {
            cand.kind = CandidateKind::ConstNull;
            cand.ptr_addrspace = cn->getType()->getPointerAddressSpace();
          } else if (auto* gv = llvm::dyn_cast<llvm::GlobalValue>(init_v)) {
            if (!gv->hasName()) continue;
            cand.kind = CandidateKind::Global;
            cand.global_name = gv->getName().str();
            cand.ptr_addrspace = gv->getAddressSpace();
          } else if (llvm::isa<llvm::Argument>(init_v) ||
                     (llvm::isa<llvm::Instruction>(init_v) &&
                      !loop_set.contains(llvm::cast<llvm::Instruction>(init_v)->getParent()) &&
                      DT.dominates(llvm::cast<llvm::Instruction>(init_v)->getParent(), H))) {
            if (!passes::is_provably_not_undef_or_poison(init_v, hdr_ctx, DT)) continue;
            cand.kind = CandidateKind::ExternalSSA;
          } else {
            continue;
          }

          active_cands.push_back(std::move(cand));
        }

        if (active_cands.empty()) continue;

        // Check whether any write in `F` (before `H` or inside `L` reaching `H` via backedge) may clobber
        // `Constant` overlay bytes so the acyclic single-iteration probe never folds a clobbered overlay load.
        bool has_preceding_unknown_overlay_write = false;
        bool has_preceding_const_overlay_write = false;
        if (overlay != nullptr) {
          if (!tws.has_value()) {
            tws = ir::TargetWriteSummary::collect(F, arch);
          }
          has_preceding_unknown_overlay_write = tws->has_preceding_unknown_write(hdr_ctx, /*for_const_overlay=*/true);
          if (tws->has_preceding_const_write(hdr_ctx)) {
            for (const auto& cw : tws->const_writes) {
              if (tws->write_may_precede(cw.inst, hdr_ctx) &&
                  overlay->has_any_constant_overlap(cw.va, cw.bytes, arch)) {
                has_preceding_const_overlay_write = true;
                break;
              }
            }
          }
        }
        const OverlayMap* probe_overlay = has_preceding_const_overlay_write ? nullptr : overlay;

        // Order loop blocks deterministically: `H` first, followed by remaining blocks in function order.
        std::vector<const llvm::BasicBlock*> loop_blocks;
        loop_blocks.reserve(loop_set.size());
        loop_blocks.push_back(H);
        for (const llvm::BasicBlock& BB : F) {
          if (&BB != H && loop_set.contains(&BB)) {
            loop_blocks.push_back(&BB);
          }
        }

        // Slice the loop region once via the shared region slicer; each fixpoint step clones the base slice.
        RegionSliceResult base_slice;
        try {
          RegionSliceOptions slice_opts;
          slice_opts.func_name = "__karyo_hoare_probe";
          slice_opts.capture_live_outs = false;
          base_slice = extract_block_region(F, arch, /*entry_va=*/0, image_lo, image_hi, loop_blocks, H, slice_opts);
        } catch (const std::invalid_argument&) {
          continue;
        }
        if (!base_slice.module) continue;

        llvm::DenseMap<const llvm::Value*, uint32_t> live_in_arg_idx;
        for (const RegionLiveIn& li : base_slice.live_ins) {
          if (li.orig_value) {
            live_in_arg_idx[li.orig_value] = li.arg_index;
          }
        }

        // Plan safe cloning of live-in static entry `AllocaInst`s into the Hoare probe so
        // `ForwardAllocaLoads` / `GVN` can forward intra-iteration stack spills/reloads without
        // unsound `NoAlias` assumptions against aliased live-in pointers or unmodeled pre-loop escapes.
        struct ClonedAllocaPlan {
          llvm::AllocaInst* orig_ai = nullptr;
          uint32_t arg_index = 0;
          uint64_t alloc_bytes = 0;
          bool mem_escaped = false;
          bool bits_exposed = false;
          std::vector<uint32_t> p2i_args;
          std::vector<std::pair<uint32_t, int64_t>> gep_args;
        };
        std::vector<ClonedAllocaPlan> alloca_plans;
        for (const RegionLiveIn& li : base_slice.live_ins) {
          auto* orig_ai = const_cast<llvm::AllocaInst*>(llvm::dyn_cast_or_null<llvm::AllocaInst>(li.orig_value));
          if (!orig_ai || orig_ai->getParent() != &F.getEntryBlock() || !orig_ai->isStaticAlloca() ||
              orig_ai->getAddressSpace() != 0) {
            continue;
          }
          auto sz_opt = orig_ai->getAllocationSize(dl);
          if (!sz_opt || sz_opt->isScalable() || sz_opt->getFixedValue() == 0) continue;
          if (ir::alloca_has_lifetime_intrinsics(orig_ai)) continue;

          if (!tctx.has_value()) {
            tctx.emplace();
            tctx->collect(F, dl);
          }
          if (!tctx->tracked.contains(orig_ai)) continue;
          const bool escaped_before =
              tctx->escaped_on_entry.contains(orig_ai) && tctx->escaped_on_entry.at(orig_ai).contains(H);
          const bool mem_esc =
              tctx->mem_escaped_on_entry.contains(orig_ai) && tctx->mem_escaped_on_entry.at(orig_ai).contains(H);
          const bool bits_exp =
              (tctx->bits_exposed_on_entry.contains(orig_ai) && tctx->bits_exposed_on_entry.at(orig_ai).contains(H)) ||
              escaped_before || alloca_has_any_ptrtoint_or_ascast(orig_ai);

          ClonedAllocaPlan plan;
          plan.orig_ai = orig_ai;
          plan.arg_index = li.arg_index;
          plan.alloc_bytes = sz_opt->getFixedValue();
          plan.mem_escaped = mem_esc;
          plan.bits_exposed = bits_exp;

          bool safe = true;
          for (const RegionLiveIn& other : base_slice.live_ins) {
            if (!other.orig_value || other.orig_value == orig_ai) continue;
            if (auto* p2i = llvm::dyn_cast<llvm::PtrToIntInst>(other.orig_value);
                p2i && p2i->getOperand(0) == orig_ai) {
              plan.p2i_args.push_back(other.arg_index);
              continue;
            }
            if (!other.orig_value->getType()->isPointerTy()) continue;
            if (other.orig_value->getType()->getPointerAddressSpace() == 0) {
              llvm::APInt off(dl.getIndexSizeInBits(0), 0);
              const llvm::Value* base = other.orig_value->stripAndAccumulateConstantOffsets(dl, off, true);
              if (base == orig_ai) {
                plan.gep_args.emplace_back(other.arg_index, off.getSExtValue());
                continue;
              }
            }
            const llvm::Value* obj = llvm::getUnderlyingObject(other.orig_value);
            if (obj == orig_ai) {
              safe = false;
              break;
            }
            if (escaped_before) {
              const bool disjoint_root = llvm::isa<llvm::Argument>(obj) || llvm::isa<llvm::GlobalValue>(obj) ||
                                         (llvm::isa<llvm::AllocaInst>(obj) && obj != orig_ai &&
                                          llvm::cast<llvm::AllocaInst>(obj)->getParent() == &F.getEntryBlock() &&
                                          llvm::cast<llvm::AllocaInst>(obj)->isStaticAlloca());
              if (!disjoint_root) {
                safe = false;
                break;
              }
            }
          }
          if (safe) alloca_plans.push_back(std::move(plan));
        }

        const std::string probe_fn_name = base_slice.module->func_name();

        // Greatest-fixpoint shrinking loop: commit ONLY when `S_next == S` converges.
        uint32_t iter = 0;
        while (iter < opts.max_iters && !active_cands.empty()) {
          std::unique_ptr<LiftedModule> probe_lifted = base_slice.module->clone();
          llvm::Module& pm = probe_lifted->module();
          llvm::LLVMContext& pctx = pm.getContext();

          llvm::Function* pfn = pm.getFunction(probe_fn_name);
          if (!pfn || pfn->isDeclaration() || pfn->empty()) break;

          llvm::BasicBlock* region_entry = &pfn->getEntryBlock();
          llvm::BasicBlock* h_probe = nullptr;
          llvm::SmallPtrSet<llvm::BasicBlock*, 8> entry_trampolines;
          if (auto* br = llvm::dyn_cast<llvm::BranchInst>(region_entry->getTerminator()); br && br->isUnconditional()) {
            h_probe = br->getSuccessor(0);
          } else if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(region_entry->getTerminator())) {
            for (unsigned s = 0; s < sw->getNumSuccessors(); ++s) {
              llvm::BasicBlock* tramp = sw->getSuccessor(s);
              entry_trampolines.insert(tramp);
              if (!h_probe) {
                if (auto* tbr = llvm::dyn_cast<llvm::BranchInst>(tramp->getTerminator());
                    tbr && tbr->isUnconditional()) {
                  h_probe = tbr->getSuccessor(0);
                }
              }
            }
          }
          if (!h_probe) break;

          std::vector<llvm::PHINode*> probe_phis;
          for (llvm::PHINode& p : h_probe->phis()) {
            probe_phis.push_back(&p);
          }
          if (probe_phis.size() != header_phis.size()) break;

          // Collect unique backedge predecessors of `h_probe` (excluding synthetic entry/trampolines).
          std::vector<llvm::BasicBlock*> probe_back_bbs;
          llvm::SmallPtrSet<llvm::BasicBlock*, 8> seen_back_bbs;
          for (llvm::BasicBlock* pred : llvm::predecessors(h_probe)) {
            if (!pred || pred == region_entry || entry_trampolines.contains(pred)) continue;
            if (seen_back_bbs.insert(pred).second) {
              probe_back_bbs.push_back(pred);
            }
          }
          if (probe_back_bbs.empty()) break;

          // Materialize planned live-in static entry allocas inside `region_entry` with initial
          // `@karyo.intrinsic.clobber_range` havoc and pre-loop escape markers so `ForwardAllocaLoads`
          // and `GVN` can forward intra-iteration stack spills/reloads without folding unstored reads.
          llvm::DenseMap<uint32_t, llvm::Value*> remapped_live_in_args;
          if (!alloca_plans.empty()) {
            llvm::IRBuilder<> eb(&region_entry->front());
            llvm::FunctionCallee clob_fn = intrinsics::get_or_insert_clobber_range(pm);
            llvm::Type* i8_ty = llvm::Type::getInt8Ty(pctx);
            llvm::Type* i64_ty = llvm::Type::getInt64Ty(pctx);
            llvm::Function* esc_fn = nullptr;
            llvm::Function* bits_fn = nullptr;
            for (const ClonedAllocaPlan& plan : alloca_plans) {
              if (plan.arg_index >= pfn->arg_size()) continue;
              llvm::Argument* orig_arg = pfn->getArg(plan.arg_index);
              auto* probe_ai =
                  eb.CreateAlloca(llvm::ArrayType::get(i8_ty, plan.alloc_bytes), nullptr, plan.orig_ai->getName());
              probe_ai->setAlignment(plan.orig_ai->getAlign());
              eb.CreateCall(clob_fn, {probe_ai, llvm::ConstantInt::get(i64_ty, plan.alloc_bytes)});
              if (plan.mem_escaped) {
                if (!esc_fn) {
                  const std::string nm = pick_unique_global_name(pm, "__karyo_hoare_alloca_escape");
                  auto* fty = llvm::FunctionType::get(llvm::Type::getVoidTy(pctx), {probe_ai->getType()}, false);
                  esc_fn = llvm::Function::Create(fty, llvm::GlobalValue::ExternalLinkage, 0, nm, &pm);
                  esc_fn->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::Mod));
                  esc_fn->setDoesNotThrow();
                  esc_fn->setWillReturn();
                }
                eb.CreateCall(esc_fn, {probe_ai});
              }
              orig_arg->replaceAllUsesWith(probe_ai);
              remapped_live_in_args[plan.arg_index] = probe_ai;
              for (uint32_t p2i_idx : plan.p2i_args) {
                if (p2i_idx >= pfn->arg_size()) continue;
                llvm::Argument* p2i_arg = pfn->getArg(p2i_idx);
                llvm::Value* probe_p2i = eb.CreatePtrToInt(probe_ai, p2i_arg->getType());
                p2i_arg->replaceAllUsesWith(probe_p2i);
                remapped_live_in_args[p2i_idx] = probe_p2i;
              }
              llvm::Type* idx_ty = pm.getDataLayout().getIndexType(probe_ai->getType());
              if (plan.bits_exposed) {
                if (!bits_fn) {
                  const std::string nm = pick_unique_global_name(pm, "__karyo_hoare_bits_exposed");
                  auto* fty = llvm::FunctionType::get(llvm::Type::getVoidTy(pctx), {idx_ty}, false);
                  bits_fn = llvm::Function::Create(fty, llvm::GlobalValue::ExternalLinkage, 0, nm, &pm);
                  bits_fn->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::Mod));
                  bits_fn->setDoesNotThrow();
                  bits_fn->setWillReturn();
                }
                eb.CreateCall(bits_fn, {eb.CreatePtrToInt(probe_ai, idx_ty)});
              }
              for (const auto& [gep_idx, gep_off] : plan.gep_args) {
                if (gep_idx >= pfn->arg_size()) continue;
                llvm::Argument* gep_arg = pfn->getArg(gep_idx);
                llvm::Value* probe_gep =
                    eb.CreateGEP(i8_ty, probe_ai, llvm::ConstantInt::get(idx_ty, static_cast<uint64_t>(gep_off)));
                gep_arg->replaceAllUsesWith(probe_gep);
                remapped_live_in_args[gep_idx] = probe_gep;
              }
            }
          }

          // Map active candidates to their expected probe values and index by header PHI position.
          llvm::DenseMap<size_t, size_t> phi_idx_to_cand_pos;
          std::vector<llvm::Value*> cand_expected_vals(active_cands.size(), nullptr);
          std::vector<llvm::WeakTrackingVH> cand_expected_vhs(active_cands.size());
          std::vector<uint32_t> cand_arg_indices(active_cands.size(), 0);
          std::vector<bool> cand_is_remapped(active_cands.size(), false);
          bool resolve_ok = true;

          for (size_t cpos = 0; cpos < active_cands.size(); ++cpos) {
            const CandidatePhi& c = active_cands[cpos];
            phi_idx_to_cand_pos[c.phi_index] = cpos;
            llvm::Type* pty = probe_phis[c.phi_index]->getType();

            switch (c.kind) {
              case CandidateKind::ConstInt:
                if (!pty->isIntegerTy(c.const_int.getBitWidth())) {
                  resolve_ok = false;
                } else {
                  cand_expected_vals[cpos] = llvm::ConstantInt::get(pctx, c.const_int);
                }
                break;
              case CandidateKind::ConstNull:
                if (auto* ptr_ty = llvm::dyn_cast<llvm::PointerType>(pty);
                    !ptr_ty || ptr_ty->getAddressSpace() != c.ptr_addrspace) {
                  resolve_ok = false;
                } else {
                  cand_expected_vals[cpos] = llvm::ConstantPointerNull::get(ptr_ty);
                }
                break;
              case CandidateKind::Global: {
                llvm::GlobalValue* gv = pm.getNamedValue(c.global_name);
                if (!gv || gv->getType() != pty) {
                  resolve_ok = false;
                } else {
                  cand_expected_vals[cpos] = gv;
                }
                break;
              }
              case CandidateKind::ExternalSSA: {
                auto it = live_in_arg_idx.find(c.init_v);
                if (it == live_in_arg_idx.end() || it->second >= pfn->arg_size()) {
                  resolve_ok = false;
                } else if (auto rit = remapped_live_in_args.find(it->second); rit != remapped_live_in_args.end()) {
                  if (rit->second->getType() != pty) {
                    resolve_ok = false;
                  } else {
                    cand_is_remapped[cpos] = true;
                    cand_expected_vals[cpos] = rit->second;
                    cand_expected_vhs[cpos] = rit->second;
                  }
                } else {
                  llvm::Argument* arg = pfn->getArg(it->second);
                  if (arg->getType() != pty) {
                    resolve_ok = false;
                  } else {
                    cand_arg_indices[cpos] = it->second;
                    cand_expected_vals[cpos] = arg;
                    // `c.init_v` was already proven non-undef and non-poison at `H` in `F`, so
                    // stamping `noundef` on its probe parameter preserves exact definedness without
                    // weakening `extract_block_region`'s conservative parameter signature.
                    pfn->addParamAttr(it->second, llvm::Attribute::NoUndef);
                  }
                }
                break;
              }
            }
            if (!resolve_ok) break;
          }
          if (!resolve_ok) break;

          // Build replacements for every header PHI in `h_probe`:
          // candidates get their assumed invariant `V_i`; non-candidates get opaque unconstrained calls.
          std::vector<llvm::Value*> phi_replacements(probe_phis.size(), nullptr);
          for (size_t phi_idx = 0; phi_idx < probe_phis.size(); ++phi_idx) {
            if (auto it = phi_idx_to_cand_pos.find(phi_idx); it != phi_idx_to_cand_pos.end()) {
              phi_replacements[phi_idx] = cand_expected_vals[it->second];
            } else {
              llvm::Type* pty = probe_phis[phi_idx]->getType();
              const std::string any_name = pick_unique_global_name(pm, "__karyo_hoare_any_" + std::to_string(phi_idx));
              auto* any_ty = llvm::FunctionType::get(pty, false);
              auto* any_fn = llvm::Function::Create(any_ty, llvm::GlobalValue::ExternalLinkage, 0, any_name, &pm);
              any_fn->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::Ref));
              any_fn->setDoesNotThrow();
              any_fn->setWillReturn();
              phi_replacements[phi_idx] =
                  llvm::CallInst::Create(any_fn, "", region_entry->getTerminator()->getIterator());
            }
          }

          // If `F` has an unknown overlay write reaching `H`, emit an opaque entry memory barrier
          // so `TargetWriteSummary` in `probe_mod` matches `F`'s conservative overlay aliasing.
          if (probe_overlay != nullptr && has_preceding_unknown_overlay_write) {
            const std::string clob_name = pick_unique_global_name(pm, "__karyo_hoare_pre_mem_clobber");
            auto* clob_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(pctx), false);
            auto* clob_fn = llvm::Function::Create(clob_ty, llvm::GlobalValue::ExternalLinkage, 0, clob_name, &pm);
            llvm::CallInst::Create(clob_fn, "", region_entry->getTerminator()->getIterator());
          }

          // Redirect every backedge targeting `h_probe` to a dedicated probe block returning void.
          std::vector<std::vector<std::string>> probe_sink_names(active_cands.size(),
                                                                 std::vector<std::string>(probe_back_bbs.size()));

          for (size_t edge_idx = 0; edge_idx < probe_back_bbs.size(); ++edge_idx) {
            llvm::BasicBlock* back_bb = probe_back_bbs[edge_idx];
            auto* stub_bb = llvm::BasicBlock::Create(pctx, "hoare.backedge." + std::to_string(edge_idx), pfn);

            for (size_t cpos = 0; cpos < active_cands.size(); ++cpos) {
              const CandidatePhi& c = active_cands[cpos];
              llvm::PHINode* pphi = probe_phis[c.phi_index];
              llvm::Value* back_val = pphi->getIncomingValueForBlock(back_bb);

              const std::string sink_name = pick_unique_global_name(
                  pm, "__karyo_hoare_probe_" + std::to_string(cpos) + "_" + std::to_string(edge_idx));
              auto* sink_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(pctx), {pphi->getType()}, false);
              auto* sink_fn = llvm::Function::Create(sink_ty, llvm::GlobalValue::ExternalLinkage, 0, sink_name, &pm);
              sink_fn->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::Mod));
              sink_fn->setDoesNotThrow();
              sink_fn->setWillReturn();
              probe_sink_names[cpos][edge_idx] = sink_fn->getName().str();

              llvm::CallInst::Create(sink_fn, {back_val}, "", stub_bb);
            }
            llvm::ReturnInst::Create(pctx, stub_bb);

            llvm::Instruction* back_term = back_bb->getTerminator();
            for (unsigned s = 0; s < back_term->getNumSuccessors(); ++s) {
              if (back_term->getSuccessor(s) == h_probe) {
                back_term->setSuccessor(s, stub_bb);
              }
            }
          }

          // Replace and erase all header PHIs in `h_probe` (this also updates probe call args referencing PHIs).
          for (size_t phi_idx = 0; phi_idx < probe_phis.size(); ++phi_idx) {
            probe_phis[phi_idx]->replaceAllUsesWith(phi_replacements[phi_idx]);
          }
          for (llvm::PHINode* p : probe_phis) {
            p->eraseFromParent();
          }

          // Simplify multi-preheader entry switch directly to `br label %h_probe` and remove dead trampolines.
          if (!entry_trampolines.empty()) {
            llvm::Instruction* old_term = region_entry->getTerminator();
            llvm::BranchInst::Create(h_probe, old_term->getIterator());
            old_term->eraseFromParent();
            for (llvm::BasicBlock* tramp : entry_trampolines) {
              tramp->eraseFromParent();
            }
          }

          // Guard against Alive2 `freeze(poison/undef)` refinement inside the probe: if a `FreezeInst`
          // operand is not provably non-undef and non-poison under the inductive hypothesis, replace
          // the freeze with an unconstrained opaque value so LLVM passes cannot refine it to `0`.
          {
            llvm::SmallVector<llvm::FreezeInst*, 8> freezes;
            for (llvm::BasicBlock& pbb : *pfn) {
              for (llvm::Instruction& inst : pbb) {
                if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(&inst)) {
                  freezes.push_back(fr);
                }
              }
            }
            if (!freezes.empty()) {
              llvm::DominatorTree probe_dt(*pfn);
              uint32_t freeze_idx = 0;
              for (llvm::FreezeInst* fr : freezes) {
                if (passes::is_provably_not_undef_or_poison(fr->getOperand(0), fr, probe_dt)) continue;
                const std::string fr_name =
                    pick_unique_global_name(pm, "__karyo_hoare_any_freeze_" + std::to_string(freeze_idx++));
                auto* fr_ty = llvm::FunctionType::get(fr->getType(), false);
                auto* fr_fn = llvm::Function::Create(fr_ty, llvm::GlobalValue::ExternalLinkage, 0, fr_name, &pm);
                // Model as reading+writing inaccessible state so LICM/GVN/EarlyCSE cannot hoist
                // or CSE distinct freeze executions across inner loops or unrolled copies.
                fr_fn->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef));
                fr_fn->setDoesNotThrow();
                fr_fn->setWillReturn();
                auto* opaque = llvm::CallInst::Create(fr_fn, "", fr->getIterator());
                fr->replaceAllUsesWith(opaque);
                fr->eraseFromParent();
              }
            }
          }

          // If substituting the inductive hypothesis exposed a static-VA write inside the loop
          // overlapping `Constant` overlay memory, disable the overlay before running passes so
          // `trust_const=1` cannot fold an earlier load past a backedge-reaching static store.
          if (probe_overlay != nullptr && has_any_const_overlay_write(*pfn, arch, *probe_overlay)) {
            probe_overlay = nullptr;
          }

          std::string verr;
          if (!probe_lifted->verify(&verr)) {
            break;
          }

          const OverlayMap* iter_overlay = probe_overlay;
          const std::string iter_pipeline = !opts.probe_pipeline.empty()
                                                ? opts.probe_pipeline
                                                : (iter_overlay ? kDefaultProbeWithOverlay : kDefaultProbeNoOverlay);

          // Run the probe optimization pipeline (let explicit pipeline parse errors propagate).
          probe_lifted->run_passes(iter_pipeline, iter_overlay);

          pfn = pm.getFunction(probe_fn_name);
          if (!pfn || pfn->isDeclaration() || pfn->empty()) break;

          // If the probe pipeline simplified a dynamic in-loop store into a static-VA write
          // overlapping `Constant` overlay memory, disable the overlay and retry this fixpoint step
          // once on a fresh clone without the overlay (bounded by the monotonic `non-null -> null` flip).
          if (iter_overlay != nullptr && has_any_const_overlay_write(*pfn, arch, *iter_overlay)) {
            probe_overlay = nullptr;
            continue;
          }

          // Check inductive preservation for every active candidate across all backedges.
          std::vector<CandidatePhi> next_cands;
          next_cands.reserve(active_cands.size());

          for (size_t cpos = 0; cpos < active_cands.size(); ++cpos) {
            const CandidatePhi& c = active_cands[cpos];
            llvm::GlobalValue* expected_gv =
                (c.kind == CandidateKind::Global) ? pm.getNamedValue(c.global_name) : nullptr;
            llvm::Value* expected_ext = nullptr;
            if (c.kind == CandidateKind::ExternalSSA) {
              if (cand_is_remapped[cpos]) {
                expected_ext = cand_expected_vhs[cpos];
              } else if (cand_arg_indices[cpos] < pfn->arg_size()) {
                expected_ext = pfn->getArg(cand_arg_indices[cpos]);
              }
            }

            bool preserved = true;
            for (size_t edge_idx = 0; edge_idx < probe_back_bbs.size() && preserved; ++edge_idx) {
              llvm::Function* sink_fn = pm.getFunction(probe_sink_names[cpos][edge_idx]);
              if (!sink_fn || sink_fn->use_empty()) {
                // Backedge proved infeasible/unreachable under the inductive hypothesis.
                continue;
              }
              for (const llvm::User* u : sink_fn->users()) {
                const auto* cb = llvm::dyn_cast<llvm::CallBase>(u);
                if (!cb || cb->getCalledFunction() != sink_fn || cb->arg_size() != 1 ||
                    cb->getParent()->getParent() != pfn) {
                  preserved = false;
                  break;
                }
                const llvm::Value* actual = cb->getArgOperand(0);
                // Every candidate's `init_v` is proven non-undef/non-poison in `F`, so `freeze(V_i) == V_i`.
                while (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(actual)) {
                  actual = fr->getOperand(0);
                }
                bool matches = false;
                switch (c.kind) {
                  case CandidateKind::ConstInt:
                    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(actual)) {
                      matches = (ci->getBitWidth() == c.const_int.getBitWidth() && ci->getValue() == c.const_int);
                    }
                    break;
                  case CandidateKind::ConstNull:
                    if (const auto* cn = llvm::dyn_cast<llvm::ConstantPointerNull>(actual)) {
                      matches = (cn->getType()->getPointerAddressSpace() == c.ptr_addrspace);
                    }
                    break;
                  case CandidateKind::Global:
                    matches = (expected_gv != nullptr && actual == expected_gv);
                    break;
                  case CandidateKind::ExternalSSA:
                    matches = (expected_ext != nullptr && actual == expected_ext);
                    break;
                }
                if (!matches) {
                  preserved = false;
                  break;
                }
              }
            }

            if (preserved) {
              next_cands.push_back(c);
            }
          }

          if (next_cands.empty()) {
            break;
          }
          if (next_cands.size() == active_cands.size()) {
            // Greatest fixpoint converged: commit all proven invariant PHIs in `F`.
            for (const CandidatePhi& c : active_cands) {
              c.phi->replaceAllUsesWith(c.init_v);
            }
            for (const CandidatePhi& c : active_cands) {
              c.phi->eraseFromParent();
            }
            // Invalidate cached TargetWriteSummary since substituted constants can expose static-VA writes.
            tws.reset();
            const uint32_t committed = static_cast<uint32_t>(active_cands.size());
            round_proved += committed;
            total_proved += committed;
            break;
          }

          active_cands = std::move(next_cands);
          ++iter;
        }
      }

      if (round_proved == 0) break;
    }
  }

  return total_proved;
}

}  // namespace karyo::passes
