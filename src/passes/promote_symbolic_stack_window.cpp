#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/BitVector.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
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

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace karyo::passes {

namespace {

struct BaseOffset {
  llvm::Value* base = nullptr;
  int64_t off = 0;
};

bool checked_add_i64_mod(int64_t a, int64_t b, unsigned ptr_bits, int64_t& out) {
  llvm::APInt la(ptr_bits, static_cast<uint64_t>(a), /*isSigned=*/true);
  llvm::APInt lb(ptr_bits, static_cast<uint64_t>(b), /*isSigned=*/true);
  bool ov = false;
  llvm::APInt sum = la.sadd_ov(lb, ov);
  if (ov) return false;
  out = sum.getSExtValue();
  return true;
}

bool func_has_ptrtoint_alloca(const llvm::Function& F) {
  bool has_alloca = false;
  bool has_p2i = false;
  for (const llvm::BasicBlock& BB : F) {
    for (const llvm::Instruction& I : BB) {
      if (llvm::isa<llvm::AllocaInst>(&I)) has_alloca = true;
      if (llvm::isa<llvm::PtrToIntInst>(&I)) has_p2i = true;
      for (const llvm::Value* op : I.operands()) {
        if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(op);
            ce && ce->getOpcode() == llvm::Instruction::PtrToInt) {
          has_p2i = true;
        }
      }
      if (has_alloca && has_p2i) return true;
    }
  }
  return false;
}

bool is_byte_exact_scalar_type(const llvm::Type* ty, const llvm::DataLayout& dl, uint64_t& out_bytes) {
  if (!ty || ty->isAggregateType() || ty->isScalableTy()) return false;
  llvm::TypeSize tsz = dl.getTypeStoreSize(const_cast<llvm::Type*>(ty));
  if (tsz.isScalable() || tsz.getFixedValue() == 0) return false;
  llvm::TypeSize bits = dl.getTypeSizeInBits(const_cast<llvm::Type*>(ty));
  if (bits.isScalable() || bits.getFixedValue() != tsz.getFixedValue() * 8u) return false;
  out_bytes = tsz.getFixedValue();
  return true;
}

// Resolves `int_v` into `(root_base, signed_const_off)` where `root_base` is an `Argument` or
// entry-block non-`Add`/`Sub`-const instruction (excluding local-alloca-derived values).
std::optional<BaseOffset> resolve_entry_base_offset(llvm::Value* int_v, int64_t extra_off, llvm::Function& F,
                                                    const llvm::DataLayout& dl, unsigned ptr_bits,
                                                    bool has_p2i_alloca) {
  if (!int_v || !int_v->getType()->isIntegerTy(ptr_bits)) return std::nullopt;
  int64_t acc = extra_off;
  llvm::Value* cur = int_v;
  for (unsigned depth = 0; depth < 16; ++depth) {
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      if (bo->getOpcode() == llvm::Instruction::Add) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          if (!checked_add_i64_mod(acc, ci->getSExtValue(), ptr_bits, acc)) return std::nullopt;
          cur = bo->getOperand(0);
          continue;
        }
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
          if (!checked_add_i64_mod(acc, ci->getSExtValue(), ptr_bits, acc)) return std::nullopt;
          cur = bo->getOperand(1);
          continue;
        }
      } else if (bo->getOpcode() == llvm::Instruction::Sub) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          llvm::APInt neg = -ci->getValue();
          if (neg.isMinSignedValue()) return std::nullopt;
          if (!checked_add_i64_mod(acc, neg.getSExtValue(), ptr_bits, acc)) return std::nullopt;
          cur = bo->getOperand(0);
          continue;
        }
      }
    }
    break;
  }

  if (llvm::isa<llvm::Constant>(cur)) return std::nullopt;
  if (llvm::isa<llvm::Argument>(cur)) return BaseOffset{cur, acc};
  // If any local alloca in `F` has `ptrtoint` exposure, only allow `Argument` bases (which
  // strictly predate local allocas and cannot alias `addrspace(0)` allocas).
  if (has_p2i_alloca) return std::nullopt;
  if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur); inst && inst->getParent() == &F.getEntryBlock()) {
    return BaseOffset{cur, acc};
  }
  return std::nullopt;
}

std::optional<BaseOffset> resolve_target_ptr_base(llvm::Value* ptr_op, llvm::Function& F, const llvm::DataLayout& dl,
                                                  unsigned ptr_bits, bool has_p2i_alloca) {
  if (!ptr_op || !ptr_op->getType()->isPointerTy() || ptr_op->getType()->getPointerAddressSpace() != kTargetAS) {
    return std::nullopt;
  }
  int64_t extra = 0;
  llvm::Value* iv = ir::unwrap_target_int_offset(ptr_op, dl, extra);
  if (!iv) return std::nullopt;
  return resolve_entry_base_offset(iv, extra, F, dl, ptr_bits, has_p2i_alloca);
}

bool inst_may_trap_or_diverge(const llvm::Instruction& I, const llvm::DenseSet<const llvm::Instruction*>& matched) {
  if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
    return !cb->willReturn() || !cb->doesNotThrow();
  }
  if (I.isIntDivRem()) return true;
  if (!matched.contains(&I)) {
    if (llvm::isa<llvm::StoreInst>(&I) || llvm::isa<llvm::AtomicRMWInst>(&I) ||
        llvm::isa<llvm::AtomicCmpXchgInst>(&I)) {
      return true;
    }
    if (llvm::isa<llvm::LoadInst>(&I) && !llvm::isSafeToSpeculativelyExecute(&I)) {
      return true;
    }
  }
  return false;
}

void emit_coalesced_window_copy(llvm::IRBuilder<>& B, llvm::AllocaInst* win_alloca, llvm::Value* base_int,
                                int64_t win_lo, const llvm::BitVector& mask, bool to_alloca, unsigned ptr_bits) {
  llvm::LLVMContext& ctx = B.getContext();
  llvm::Type* i8_ty = llvm::Type::getInt8Ty(ctx);
  llvm::Type* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  llvm::PointerType* ptr1_ty = llvm::PointerType::get(ctx, kTargetAS);
  const size_t n = mask.size();

  size_t pos = 0;
  while (pos < n) {
    if (!mask.test(pos)) {
      ++pos;
      continue;
    }
    size_t run_end = pos;
    while (run_end < n && mask.test(run_end))
      ++run_end;

    while (pos < run_end) {
      const size_t rem = run_end - pos;
      uint32_t chunk = 1;
      if (rem >= 8) chunk = 8;
      else if (rem >= 4) chunk = 4;
      else if (rem >= 2) chunk = 2;

      llvm::Type* cty = llvm::Type::getIntNTy(ctx, chunk * 8u);
      const int64_t signed_off = win_lo + static_cast<int64_t>(pos);
      llvm::Value* target_int =
          (signed_off == 0) ? base_int
                            : B.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty, static_cast<uint64_t>(signed_off)));
      llvm::Value* target_ptr = B.CreateIntToPtr(target_int, ptr1_ty);
      llvm::Value* local_ptr =
          B.CreateInBoundsGEP(i8_ty, win_alloca, llvm::ConstantInt::get(iptr_ty, static_cast<uint64_t>(pos)));
      const llvm::Align local_align = llvm::commonAlignment(win_alloca->getAlign(), pos);

      if (to_alloca) {
        llvm::Value* v = B.CreateAlignedLoad(cty, target_ptr, llvm::Align(1), /*isVolatile=*/false);
        B.CreateAlignedStore(v, local_ptr, local_align, /*isVolatile=*/false);
      } else {
        llvm::Value* v = B.CreateAlignedLoad(cty, local_ptr, local_align, /*isVolatile=*/false);
        B.CreateAlignedStore(v, target_ptr, llvm::Align(1), /*isVolatile=*/false);
      }
      pos += chunk;
    }
  }
}

}  // namespace

uint32_t promote_symbolic_stack_window(llvm::Module& mod, Arch arch, uint64_t max_window_bytes, uint32_t min_accesses,
                                       bool assume_disjoint_bases) {
  if (max_window_bytes == 0 || min_accesses == 0) return 0;
  const llvm::DataLayout& dl = mod.getDataLayout();
  const unsigned ptr_bits = arch_ptr_size(arch) * 8u;
  const uint64_t max_half_space = (ptr_bits == 32) ? static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
                                                   : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  uint32_t total_promoted = 0;

  for (llvm::Function& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;

    llvm::DominatorTree DT(F);
    std::vector<llvm::BasicBlock*> reach_bbs;
    for (llvm::BasicBlock& BB : F) {
      if (DT.isReachableFromEntry(&BB)) reach_bbs.push_back(&BB);
    }

    const bool has_p2i_alloca = func_has_ptrtoint_alloca(F);

    // Reject functions with `addrspacecast` touching `addrspace(1)` or memory-accessing / non-returning calls.
    bool func_unsafe = false;
    for (llvm::BasicBlock* BB : reach_bbs) {
      for (llvm::Instruction& I : *BB) {
        if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastInst>(&I)) {
          if (asc->getSrcAddressSpace() == kTargetAS || asc->getDestAddressSpace() == kTargetAS) {
            func_unsafe = true;
            break;
          }
        } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
          if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb); ii && ii->isLifetimeStartOrEnd()) continue;
          if (auto* cf = cb->getCalledFunction(); cf && cf->getName() == intrinsics::kSymKeepArena) continue;
          if (auto* cf = cb->getCalledFunction(); cf && cf->getName() == intrinsics::kClobberRange) {
            if (cb->arg_size() >= 1 && cb->getArgOperand(0)->getType()->isPointerTy() &&
                cb->getArgOperand(0)->getType()->getPointerAddressSpace() == 0) {
              llvm::Value* base_p = cb->getArgOperand(0)->stripPointerCasts();
              while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base_p)) {
                base_p = gep->getPointerOperand()->stripPointerCasts();
              }
              if (llvm::isa<llvm::AllocaInst>(base_p)) continue;
            }
            func_unsafe = true;
            break;
          }
          if (!cb->willReturn() || !cb->doesNotThrow() ||
              (!cb->doesNotAccessMemory() && !cb->onlyAccessesInaccessibleMemory())) {
            func_unsafe = true;
            break;
          }
        }
      }
      if (func_unsafe) break;
    }
    if (func_unsafe) continue;

    // Collect candidate accesses grouped by entry-dominating root `base`.
    struct AccessInfo {
      llvm::Instruction* inst = nullptr;
      int64_t off = 0;
      uint64_t size = 0;
      bool is_store = false;
    };
    llvm::DenseMap<llvm::Value*, std::vector<AccessInfo>> by_base;
    std::vector<llvm::Value*> base_order;

    for (llvm::BasicBlock* BB : reach_bbs) {
      for (llvm::Instruction& I : *BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
            li && li->getPointerAddressSpace() == kTargetAS && !li->isVolatile() && !li->isAtomic()) {
          uint64_t acc_bytes = 0;
          if (!is_byte_exact_scalar_type(li->getType(), dl, acc_bytes)) continue;
          if (auto bo = resolve_target_ptr_base(li->getPointerOperand(), F, dl, ptr_bits, has_p2i_alloca)) {
            if (!by_base.contains(bo->base)) base_order.push_back(bo->base);
            by_base[bo->base].push_back(AccessInfo{li, bo->off, acc_bytes, false});
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I);
                   si && si->getPointerAddressSpace() == kTargetAS && !si->isVolatile() && !si->isAtomic()) {
          uint64_t acc_bytes = 0;
          if (!is_byte_exact_scalar_type(si->getValueOperand()->getType(), dl, acc_bytes)) continue;
          if (auto bo = resolve_target_ptr_base(si->getPointerOperand(), F, dl, ptr_bits, has_p2i_alloca)) {
            if (!by_base.contains(bo->base)) base_order.push_back(bo->base);
            by_base[bo->base].push_back(AccessInfo{si, bo->off, acc_bytes, true});
          }
        }
      }
    }

    for (llvm::Value* base : base_order) {
      const auto& accesses = by_base[base];
      if (accesses.size() < min_accesses) continue;

      bool has_store = false;
      int64_t win_lo = std::numeric_limits<int64_t>::max();
      int64_t win_hi = std::numeric_limits<int64_t>::min();
      bool bounds_ok = true;
      llvm::DenseSet<const llvm::Instruction*> matched_set;

      for (const AccessInfo& acc : accesses) {
        if (acc.is_store) has_store = true;
        if (acc.size > max_half_space) {
          bounds_ok = false;
          break;
        }
        int64_t end_off = 0;
        if (!checked_add_i64_mod(acc.off, static_cast<int64_t>(acc.size), ptr_bits, end_off) || end_off <= acc.off) {
          bounds_ok = false;
          break;
        }
        win_lo = std::min(win_lo, acc.off);
        win_hi = std::max(win_hi, end_off);
        matched_set.insert(acc.inst);
      }
      if (!bounds_ok || !has_store || win_hi <= win_lo) continue;
      const uint64_t win_size = static_cast<uint64_t>(win_hi) - static_cast<uint64_t>(win_lo);
      if (win_size == 0 || win_size > max_window_bytes) continue;

      // Fail-closed alias check against EVERY other reachable `addrspace(1)` memory operation.
      bool alias_unsafe = false;
      auto check_other_as1 = [&](llvm::Value* ptr_op, uint64_t sz, bool is_write, bool is_volatile_or_atomic) {
        if (alias_unsafe) return;
        // Volatile/atomic accesses impose cross-address ordering barriers: never reorder window
        // entry init or exit writeback across them, even on disjoint bases.
        if (is_volatile_or_atomic) {
          alias_unsafe = true;
          return;
        }
        if (auto bo = resolve_target_ptr_base(ptr_op, F, dl, ptr_bits, has_p2i_alloca)) {
          if (sz > 0 && sz <= max_half_space) {
            int64_t ohi = 0;
            if (checked_add_i64_mod(bo->off, static_cast<int64_t>(sz), ptr_bits, ohi) && ohi > bo->off) {
              if (bo->base == base) {
                // Same base with non-overlapping signed constant intervals: disjoint iff `ohi <= win_lo || bo->off >=
                // win_hi`.
                if (ohi <= win_lo || bo->off >= win_hi) return;
              } else if (assume_disjoint_bases && llvm::isa<llvm::Argument>(base) &&
                         llvm::isa<llvm::Argument>(bo->base)) {
                return;
              }
            }
          }
        }
        // Any other `addrspace(1)` access (different/unknown base or overlapping) may alias.
        if (is_write || has_store) alias_unsafe = true;
      };

      for (llvm::BasicBlock* BB : reach_bbs) {
        if (alias_unsafe) break;
        for (llvm::Instruction& I : *BB) {
          if (matched_set.contains(&I)) continue;
          if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
            llvm::TypeSize tsz = dl.getTypeStoreSize(li->getType());
            check_other_as1(li->getPointerOperand(), tsz.isScalable() ? 0 : tsz.getFixedValue(), /*is_write=*/false,
                            li->isVolatile() || li->isAtomic());
          } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && si->getPointerAddressSpace() == kTargetAS) {
            llvm::TypeSize tsz = dl.getTypeStoreSize(si->getValueOperand()->getType());
            check_other_as1(si->getPointerOperand(), tsz.isScalable() ? 0 : tsz.getFixedValue(), /*is_write=*/true,
                            si->isVolatile() || si->isAtomic());
          } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                     rmw && rmw->getPointerAddressSpace() == kTargetAS) {
            alias_unsafe = true;
          } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                     cx && cx->getPointerAddressSpace() == kTargetAS) {
            alias_unsafe = true;
          }
        }
      }
      if (alias_unsafe) continue;

      // Collect per-block written/read/uncond-accessed byte masks.
      const size_t W = static_cast<size_t>(win_size);
      llvm::DenseMap<const llvm::BasicBlock*, llvm::BitVector> bb_gen_write;
      llvm::DenseMap<const llvm::BasicBlock*, llvm::BitVector> bb_uncond_access;
      llvm::BitVector any_read(W, false);
      llvm::BitVector entry_killed_before_read(W, false);

      for (llvm::BasicBlock* BB : reach_bbs) {
        bb_gen_write.try_emplace(BB, W, false);
        bb_uncond_access.try_emplace(BB, W, false);
      }

      llvm::DenseMap<const llvm::Instruction*, std::pair<size_t, size_t>> inst_range;
      for (const AccessInfo& acc : accesses) {
        const size_t lo = static_cast<size_t>(static_cast<uint64_t>(acc.off) - static_cast<uint64_t>(win_lo));
        const size_t hi = lo + static_cast<size_t>(acc.size);
        inst_range[acc.inst] = {lo, hi};
        if (acc.is_store) {
          bb_gen_write[acc.inst->getParent()].set(lo, hi);
        } else {
          any_read.set(lo, hi);
        }
      }

      // Compute `bb_uncond_access` (bytes accessed in `BB` before any trapping/diverging instruction)
      // and `entry_killed_before_read` (bytes unconditionally written in entry before any read/trap).
      for (llvm::BasicBlock* BB : reach_bbs) {
        llvm::BitVector& uncond = bb_uncond_access[BB];
        const bool is_entry = (BB == &F.getEntryBlock());
        llvm::BitVector entry_seen_read(W, false);
        for (llvm::Instruction& I : *BB) {
          if (inst_may_trap_or_diverge(I, matched_set)) break;
          if (auto it = inst_range.find(&I); it != inst_range.end()) {
            const auto [lo, hi] = it->second;
            uncond.set(lo, hi);
            if (is_entry) {
              if (llvm::isa<llvm::StoreInst>(&I)) {
                for (size_t b = lo; b < hi; ++b) {
                  if (!entry_seen_read.test(b)) entry_killed_before_read.set(b);
                }
              } else {
                entry_seen_read.set(lo, hi);
              }
            }
          }
        }
      }

      // Forward dataflow for `may_written` and `must_written` across reachable blocks.
      llvm::DenseMap<const llvm::BasicBlock*, llvm::BitVector> may_in, may_out, must_in, must_out;
      for (llvm::BasicBlock* BB : reach_bbs) {
        may_in.try_emplace(BB, W, false);
        may_out.try_emplace(BB, W, false);
        must_in.try_emplace(BB, W, BB != &F.getEntryBlock());
        must_out.try_emplace(BB, W, BB != &F.getEntryBlock());
      }
      bool changed = true;
      while (changed) {
        changed = false;
        for (llvm::BasicBlock* BB : reach_bbs) {
          llvm::BitVector n_may_in(W, false);
          llvm::BitVector n_must_in(W, BB != &F.getEntryBlock());
          bool saw_pred = false;
          for (llvm::BasicBlock* P : llvm::predecessors(BB)) {
            if (!DT.isReachableFromEntry(P)) continue;
            saw_pred = true;
            n_may_in |= may_out[P];
            n_must_in &= must_out[P];
          }
          if (!saw_pred) n_must_in.reset();

          llvm::BitVector n_may_out = n_may_in;
          n_may_out |= bb_gen_write[BB];
          llvm::BitVector n_must_out = n_must_in;
          n_must_out |= bb_gen_write[BB];

          if (n_may_out != may_out[BB] || n_must_out != must_out[BB]) {
            may_in[BB] = std::move(n_may_in);
            may_out[BB] = std::move(n_may_out);
            must_in[BB] = std::move(n_must_in);
            must_out[BB] = std::move(n_must_out);
            changed = true;
          }
        }
      }

      // Check exit writeback soundness: at every reachable `ReturnInst`, `may_out == must_out`
      // (zero speculative writebacks!). Also reject non-`ReturnInst` terminating exits (e.g. `unreachable`)
      // when any bytes might have been written, or simply check all `ReturnInst`s.
      std::vector<llvm::ReturnInst*> rets;
      bool exits_ok = true;
      for (llvm::BasicBlock* BB : reach_bbs) {
        llvm::Instruction* term = BB->getTerminator();
        if (auto* ri = llvm::dyn_cast<llvm::ReturnInst>(term)) {
          if (may_out[BB] != must_out[BB]) {
            exits_ok = false;
            break;
          }
          rets.push_back(ri);
        } else if (llvm::isa<llvm::UnreachableInst>(term) || llvm::isa<llvm::ResumeInst>(term)) {
          // If a reachable path ends in `unreachable` after trapping or UB, skip promoting if any write may reach it.
          if (may_out[BB].any()) {
            exits_ok = false;
            break;
          }
        }
      }
      if (!exits_ok) continue;

      // Determine `init_bytes = any_read \ entry_killed_before_read` and verify ZERO speculative entry loads:
      // every byte `b` in `init_bytes` must be unconditionally dereferenced on EVERY path from `entry`
      // before any exit, backedge, or trapping instruction.
      llvm::BitVector init_bytes = any_read;
      init_bytes.reset(entry_killed_before_read);

      auto is_guaranteed_deref_from_entry = [&](size_t b) -> bool {
        llvm::DenseMap<const llvm::BasicBlock*, uint8_t> color;  // 0=unvisited, 1=visiting, 2=safe
        std::function<bool(const llvm::BasicBlock*)> dfs = [&](const llvm::BasicBlock* BB) -> bool {
          if (bb_uncond_access[BB].test(b)) return true;
          const uint8_t c = color[BB];
          if (c == 2) return true;
          if (c == 1) return false;  // Cycle without accessing `b`: might diverge without dereferencing `b`.
          color[BB] = 1;
          for (const llvm::Instruction& I : *BB) {
            if (inst_may_trap_or_diverge(I, matched_set)) return false;
          }
          const llvm::Instruction* term = BB->getTerminator();
          if (term->getNumSuccessors() == 0) return false;  // Reached exit without accessing `b`.
          for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
            if (!dfs(term->getSuccessor(s))) return false;
          }
          color[BB] = 2;
          return true;
        };
        return dfs(&F.getEntryBlock());
      };

      bool init_ok = true;
      for (int b = init_bytes.find_first(); b >= 0; b = init_bytes.find_next(b)) {
        if (!is_guaranteed_deref_from_entry(static_cast<size_t>(b))) {
          init_ok = false;
          break;
        }
      }
      if (!init_ok) continue;

      // All soundness checks passed! Materialize local alloca, entry init loads, rewrite accesses,
      // and emit exact coalesced writebacks before every reachable `ReturnInst`.
      llvm::LLVMContext& ctx = F.getContext();
      llvm::Type* i8_ty = llvm::Type::getInt8Ty(ctx);
      llvm::Type* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);

      llvm::IRBuilder<> alloc_b(&F.getEntryBlock(), F.getEntryBlock().begin());
      auto* win_alloca = alloc_b.CreateAlloca(llvm::ArrayType::get(i8_ty, win_size), nullptr, "karyo_symwin");
      win_alloca->setAlignment(llvm::Align(16));

      if (init_bytes.any()) {
        llvm::BasicBlock::iterator init_pt = F.getEntryBlock().getFirstInsertionPt();
        while (init_pt != F.getEntryBlock().end() && llvm::isa<llvm::AllocaInst>(&*init_pt)) {
          ++init_pt;
        }
        if (auto* base_inst = llvm::dyn_cast<llvm::Instruction>(base);
            base_inst && base_inst->getParent() == &F.getEntryBlock()) {
          if (init_pt == F.getEntryBlock().end() || !base_inst->comesBefore(&*init_pt)) {
            init_pt = std::next(base_inst->getIterator());
          }
        }
        llvm::IRBuilder<> init_b(&F.getEntryBlock(), init_pt);
        emit_coalesced_window_copy(init_b, win_alloca, base, win_lo, init_bytes, /*to_alloca=*/true, ptr_bits);
      }

      for (const AccessInfo& acc : accesses) {
        const uint64_t rel = static_cast<uint64_t>(acc.off) - static_cast<uint64_t>(win_lo);
        llvm::IRBuilder<> B(acc.inst);
        llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, win_alloca, llvm::ConstantInt::get(iptr_ty, rel));
        const llvm::Align eff_align = llvm::commonAlignment(win_alloca->getAlign(), rel);
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(acc.inst)) {
          auto* nli = B.CreateAlignedLoad(li->getType(), gep, eff_align, /*isVolatile=*/false);
          nli->copyMetadata(*li);
          li->replaceAllUsesWith(nli);
          li->eraseFromParent();
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(acc.inst)) {
          auto* nsi = B.CreateAlignedStore(si->getValueOperand(), gep, eff_align, /*isVolatile=*/false);
          nsi->copyMetadata(*si);
          si->eraseFromParent();
        }
        ++total_promoted;
      }

      for (llvm::ReturnInst* ri : rets) {
        const llvm::BitVector& wb_mask = must_out[ri->getParent()];
        if (wb_mask.any()) {
          llvm::IRBuilder<> wb_b(ri);
          emit_coalesced_window_copy(wb_b, win_alloca, base, win_lo, wb_mask, /*to_alloca=*/false, ptr_bits);
        }
      }
      // Re-scanning another base in `F` could interact with the newly inserted init/writeback `as(1)` ops;
      // break out of `F` cleanly after promoting a candidate base (pass can re-run if multiple bases exist).
      break;
    }
  }

  return total_promoted;
}

}  // namespace karyo::passes
