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

// Returns true iff `ptr_op` is an `addrspace(1)` pointer of the form `other_arg + const`.
bool is_other_arg_const_ptr(llvm::Value* ptr_op, const llvm::Argument* other_arg, const llvm::DataLayout& dl,
                            unsigned ptr_bits) {
  if (!ptr_op || !other_arg || !ptr_op->getType()->isPointerTy() ||
      ptr_op->getType()->getPointerAddressSpace() != kTargetAS) {
    return false;
  }
  int64_t extra = 0;
  llvm::Value* iv = ir::unwrap_target_int_offset(ptr_op, dl, extra);
  if (!iv || !iv->getType()->isIntegerTy(ptr_bits)) return false;
  llvm::Value* cur = iv;
  for (unsigned depth = 0; depth < 16; ++depth) {
    if (cur == other_arg) return true;
    auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur);
    if (!bo) break;
    const unsigned opc = bo->getOpcode();
    if (opc == llvm::Instruction::Add ||
        (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint())) {
      if (llvm::isa<llvm::ConstantInt>(bo->getOperand(1))) {
        cur = bo->getOperand(0);
        continue;
      }
      if (llvm::isa<llvm::ConstantInt>(bo->getOperand(0))) {
        cur = bo->getOperand(1);
        continue;
      }
    } else if (opc == llvm::Instruction::Sub && llvm::isa<llvm::ConstantInt>(bo->getOperand(1))) {
      cur = bo->getOperand(0);
      continue;
    }
    break;
  }
  return cur == other_arg;
}

// Under `assume_disjoint_bases`, returns true iff `ptr_op` is an `addrspace(1)` pointer rooted
// linearly with exact `+1` multiplicity (`pos == 1, neg == 0`) at a single entry `Argument*`
// `other_arg != win_base`, and every residual offset term's SSA cone is strictly isolated:
//   - zero direct `Argument` references (preventing `mul`/`xor`/`shl`/`select` cancellation/scaling),
//   - only `ConstantInt` constants (rejecting `UndefValue`/`PoisonValue`, `GlobalValue`, `ConstantExpr`),
//   - only pure speculatable `memory(none)` LLVM intrinsics (e.g. `bswap`/`fshl`/`fshr`/`ctpop`),
//   - any `LoadInst` is a non-volatile, non-atomic `addrspace(1)` load rooted at `other_arg` or
//     inside `matched_set` (reads data from the promoted window; `win_arg` itself never escapes).
bool is_disjoint_dynamic_arg_ptr(llvm::Value* ptr_op, const llvm::Argument* win_base,
                                 const llvm::DenseSet<const llvm::Instruction*>& matched_set,
                                 const llvm::DataLayout& dl, unsigned ptr_bits, unsigned rec_depth = 0,
                                 const llvm::Argument* required_other_arg = nullptr) {
  if (rec_depth > 2 || !ptr_op || !win_base || !ptr_op->getType()->isPointerTy() ||
      ptr_op->getType()->getPointerAddressSpace() != kTargetAS) {
    return false;
  }
  int64_t extra = 0;
  llvm::Value* iv = ir::unwrap_target_int_offset(ptr_op, dl, extra);
  if (!iv || !iv->getType()->isIntegerTy(ptr_bits)) return false;

  // 1. Exact additive decomposition preserving DAG multiplicity (no deduplication across branches).
  const llvm::Argument* other_arg = required_other_arg;
  unsigned pos_arg_count = 0;
  unsigned neg_arg_count = 0;
  llvm::SmallVector<llvm::Value*, 16> residual_terms;
  llvm::SmallVector<std::pair<llvm::Value*, int>, 16> lin_wl{{iv, 1}};
  unsigned lin_steps = 0;
  while (!lin_wl.empty()) {
    if (++lin_steps > 64) return false;
    auto [cur, sign] = lin_wl.pop_back_val();
    if (!cur) return false;
    if (auto* arg = llvm::dyn_cast<llvm::Argument>(cur)) {
      if (arg == win_base) return false;
      if (other_arg && other_arg != arg) return false;
      other_arg = arg;
      if (sign == 1) ++pos_arg_count;
      else ++neg_arg_count;
      continue;
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      const unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::Add ||
          (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint())) {
        lin_wl.push_back({bo->getOperand(0), sign});
        lin_wl.push_back({bo->getOperand(1), sign});
        continue;
      }
      if (opc == llvm::Instruction::Sub) {
        lin_wl.push_back({bo->getOperand(0), sign});
        lin_wl.push_back({bo->getOperand(1), -sign});
        continue;
      }
    }
    residual_terms.push_back(cur);
  }
  if (!other_arg || pos_arg_count != 1 || neg_arg_count != 0) return false;

  // 2. Verify every residual offset term is strictly free of direct `Argument`s, `Undef`/`Poison`,
  //    globals, allocas, casts-to/from-ptr, general calls, and non-`other_arg`/non-window loads.
  llvm::SmallVector<llvm::Value*, 32> cone_wl(residual_terms.begin(), residual_terms.end());
  llvm::DenseSet<llvm::Value*> cone_seen;
  while (!cone_wl.empty()) {
    llvm::Value* cur = cone_wl.pop_back_val();
    if (!cur || !cone_seen.insert(cur).second) continue;
    if (cone_seen.size() > 512) return false;
    if (llvm::isa<llvm::Argument>(cur)) return false;
    if (llvm::isa<llvm::Constant>(cur)) {
      if (llvm::isa<llvm::ConstantInt>(cur)) continue;
      return false;
    }
    if (auto* li = llvm::dyn_cast<llvm::LoadInst>(cur)) {
      if (li->isVolatile() || li->isAtomic() || li->getPointerAddressSpace() != kTargetAS) return false;
      if (matched_set.contains(li) || is_other_arg_const_ptr(li->getPointerOperand(), other_arg, dl, ptr_bits) ||
          is_disjoint_dynamic_arg_ptr(li->getPointerOperand(), win_base, matched_set, dl, ptr_bits, rec_depth + 1,
                                      other_arg)) {
        continue;
      }
      return false;
    }
    if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cur)) {
      if (!ii->doesNotAccessMemory() || !llvm::isSafeToSpeculativelyExecute(ii)) return false;
      for (llvm::Value* op : ii->args())
        cone_wl.push_back(op);
      continue;
    }
    if (llvm::isa<llvm::AllocaInst>(cur) || llvm::isa<llvm::PtrToIntInst>(cur) || llvm::isa<llvm::IntToPtrInst>(cur) ||
        llvm::isa<llvm::CallBase>(cur) || llvm::isa<llvm::AddrSpaceCastInst>(cur) ||
        llvm::isa<llvm::AtomicRMWInst>(cur) || llvm::isa<llvm::AtomicCmpXchgInst>(cur)) {
      return false;
    }
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
      for (llvm::Value* op : inst->operands())
        cone_wl.push_back(op);
    } else {
      return false;
    }
  }
  return true;
}

// Verifies that a 1-bit constant-comparison flag derived from `win_arg` (e.g. x86 stack-pointer
// overflow/wrap checks) only drives branches or constant-select flag stores inside `matched_set`.
bool flag_i1_stays_confined(const llvm::ICmpInst* ic, const llvm::DenseSet<const llvm::Instruction*>& matched_set) {
  llvm::SmallVector<const llvm::Value*, 16> wl{ic};
  llvm::DenseSet<const llvm::Value*> seen;
  while (!wl.empty()) {
    const llvm::Value* cur = wl.pop_back_val();
    if (!cur || !seen.insert(cur).second) continue;
    if (seen.size() > 32) return false;
    for (const llvm::User* U : cur->users()) {
      if (llvm::isa<llvm::BranchInst>(U)) continue;
      if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(U);
          bo && bo->getType()->isIntegerTy(1) &&
          (bo->getOpcode() == llvm::Instruction::And || bo->getOpcode() == llvm::Instruction::Or ||
           bo->getOpcode() == llvm::Instruction::Xor)) {
        wl.push_back(bo);
        continue;
      }
      if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(U)) {
        if (sel->getType()->isIntegerTy(1)) {
          wl.push_back(sel);
          continue;
        }
        if (sel->getCondition() == cur && llvm::isa<llvm::ConstantInt>(sel->getTrueValue()) &&
            llvm::isa<llvm::ConstantInt>(sel->getFalseValue())) {
          bool all_matched_stores = !sel->use_empty();
          for (const llvm::User* SU : sel->users()) {
            const auto* si = llvm::dyn_cast<llvm::StoreInst>(SU);
            if (!si || !matched_set.contains(si) || si->getValueOperand() != sel) {
              all_matched_stores = false;
              break;
            }
          }
          if (all_matched_stores) continue;
        }
      }
      return false;
    }
  }
  return true;
}

// Returns true iff `v`'s backward SSA cone depends strictly on `win_arg` and `ConstantInt`s via
// pure integer arithmetic/casts/freeze (no other `Argument`, load, call, alloca, global, or undef/poison).
bool is_pure_win_arg_const_expr(const llvm::Value* v, const llvm::Argument* win_arg) {
  if (!v || !win_arg) return false;
  llvm::SmallVector<const llvm::Value*, 16> wl{v};
  llvm::DenseSet<const llvm::Value*> seen;
  while (!wl.empty()) {
    const llvm::Value* cur = wl.pop_back_val();
    if (!cur || !seen.insert(cur).second) continue;
    if (seen.size() > 32) return false;
    if (cur == win_arg) continue;
    if (llvm::isa<llvm::ConstantInt>(cur)) continue;
    if (llvm::isa<llvm::BinaryOperator>(cur) || llvm::isa<llvm::CastInst>(cur) || llvm::isa<llvm::FreezeInst>(cur)) {
      const auto* inst = llvm::cast<llvm::Instruction>(cur);
      if (llvm::isa<llvm::PtrToIntInst>(inst) || llvm::isa<llvm::IntToPtrInst>(inst) ||
          llvm::isa<llvm::AddrSpaceCastInst>(inst)) {
        return false;
      }
      for (const llvm::Value* op : inst->operands())
        wl.push_back(op);
      continue;
    }
    return false;
  }
  return true;
}

// Verifies that `win_arg` (the window base integer value) never escapes into memory or calls
// anywhere in its function: every forward use must stay in pure address/return arithmetic,
// load/store pointer operands, or constant-operand `ICmpInst` wrap checks whose 1-bit flag stays
// confined to branches or constant flag stores inside `matched_set`.
bool win_arg_never_escapes(const llvm::Argument* win_arg, const llvm::DenseSet<const llvm::Instruction*>& matched_set) {
  if (!win_arg) return false;
  llvm::SmallVector<const llvm::Value*, 32> wl{win_arg};
  llvm::DenseSet<const llvm::Value*> seen;
  while (!wl.empty()) {
    const llvm::Value* cur = wl.pop_back_val();
    if (!cur || !seen.insert(cur).second) continue;
    if (seen.size() > 256) return false;
    for (const llvm::User* U : cur->users()) {
      if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(U)) {
        if (li->getPointerOperand() != cur) return false;
        continue;
      }
      if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(U)) {
        if (si->getValueOperand() == cur) return false;
        if (si->getPointerOperand() != cur) return false;
        continue;
      }
      if (llvm::isa<llvm::ReturnInst>(U)) continue;
      if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(U)) {
        const llvm::Value* other = (ic->getOperand(0) == cur) ? ic->getOperand(1) : ic->getOperand(0);
        if (ic->getType()->isIntegerTy(1) && other != cur && llvm::isa<llvm::ConstantInt>(other) &&
            is_pure_win_arg_const_expr(cur, win_arg) && flag_i1_stays_confined(ic, matched_set)) {
          continue;
        }
        return false;
      }
      if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(U)) {
        if (sel->getCondition() == cur) return false;
        wl.push_back(sel);
        continue;
      }
      if (llvm::isa<llvm::BinaryOperator>(U) || llvm::isa<llvm::CastInst>(U) || llvm::isa<llvm::PHINode>(U) ||
          llvm::isa<llvm::GetElementPtrInst>(U) || llvm::isa<llvm::InsertValueInst>(U) ||
          llvm::isa<llvm::FreezeInst>(U)) {
        wl.push_back(U);
        continue;
      }
      return false;
    }
  }
  return true;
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
      std::vector<AccessInfo> accesses = by_base[base];
      // Exclude purely read-only loads whose byte range overlaps zero stores (they gain zero
      // forwarding and can otherwise force speculative entry loads past disjoint-base reads).
      {
        std::vector<std::pair<int64_t, int64_t>> store_ranges;
        for (const AccessInfo& acc : accesses) {
          if (!acc.is_store || acc.size > max_half_space) continue;
          int64_t end_off = 0;
          if (checked_add_i64_mod(acc.off, static_cast<int64_t>(acc.size), ptr_bits, end_off) && end_off > acc.off) {
            store_ranges.emplace_back(acc.off, end_off);
          }
        }
        std::vector<AccessInfo> filtered;
        filtered.reserve(accesses.size());
        for (const AccessInfo& acc : accesses) {
          if (acc.is_store) {
            filtered.push_back(acc);
            continue;
          }
          int64_t end_off = 0;
          if (acc.size <= max_half_space &&
              checked_add_i64_mod(acc.off, static_cast<int64_t>(acc.size), ptr_bits, end_off) && end_off > acc.off) {
            const bool touches_store = std::any_of(store_ranges.begin(), store_ranges.end(), [&](const auto& r) {
              return acc.off < r.second && end_off > r.first;
            });
            if (touches_store) filtered.push_back(acc);
          }
        }
        accesses = std::move(filtered);
      }

      bool promoted_this_base = false;
      for (unsigned shrink_iter = 0; shrink_iter < 4; ++shrink_iter) {
        if (accesses.size() < min_accesses) break;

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
        if (!bounds_ok || !has_store || win_hi <= win_lo) break;
        const uint64_t win_size = static_cast<uint64_t>(win_hi) - static_cast<uint64_t>(win_lo);
        if (win_size == 0 || win_size > max_window_bytes) break;

        // Fail-closed alias check against EVERY other reachable `addrspace(1)` memory operation.
        bool alias_unsafe = false;
        std::optional<bool> win_arg_no_escape;
        auto check_other_as1 = [&](llvm::Value* ptr_op, uint64_t sz, bool is_write, bool is_volatile_or_atomic) {
          if (alias_unsafe) return;
          // Volatile/atomic accesses impose cross-address ordering barriers: never reorder window
          // entry init or exit writeback across them, even on disjoint bases.
          if (is_volatile_or_atomic) {
            alias_unsafe = true;
            return;
          }
          auto bo = resolve_target_ptr_base(ptr_op, F, dl, ptr_bits, has_p2i_alloca);
          if (bo) {
            if (sz > 0 && sz <= max_half_space) {
              int64_t ohi = 0;
              if (checked_add_i64_mod(bo->off, static_cast<int64_t>(sz), ptr_bits, ohi) && ohi > bo->off) {
                if (bo->base == base) {
                  // Same base with non-overlapping signed constant intervals: disjoint iff `ohi <= win_lo || bo->off >=
                  // win_hi`, OR (for an excluded read-only load in an unwritten gap) disjoint from all stores in
                  // `accesses`.
                  if (ohi <= win_lo || bo->off >= win_hi) return;
                  if (!is_write) {
                    const bool overlaps_store = std::any_of(accesses.begin(), accesses.end(), [&](const AccessInfo& a) {
                      if (!a.is_store) return false;
                      int64_t a_end = 0;
                      return !checked_add_i64_mod(a.off, static_cast<int64_t>(a.size), ptr_bits, a_end) ||
                             (bo->off < a_end && ohi > a.off);
                    });
                    if (!overlaps_store) return;
                  }
                } else if (assume_disjoint_bases && llvm::isa<llvm::Argument>(base) &&
                           llvm::isa<llvm::Argument>(bo->base)) {
                  return;
                }
              }
            }
          }
          if (assume_disjoint_bases && (!bo || bo->base != base)) {
            if (const auto* win_arg = llvm::dyn_cast<llvm::Argument>(base)) {
              if (!win_arg_no_escape.has_value()) win_arg_no_escape = win_arg_never_escapes(win_arg, matched_set);
              if (*win_arg_no_escape && is_disjoint_dynamic_arg_ptr(ptr_op, win_arg, matched_set, dl, ptr_bits)) {
                return;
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
            } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I);
                       si && si->getPointerAddressSpace() == kTargetAS) {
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
        if (alias_unsafe) break;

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
        // (zero speculative writebacks!).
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
            if (may_out[BB].any()) {
              exits_ok = false;
              break;
            }
          }
        }
        if (!exits_ok) break;

        // Determine `init_bytes = any_read \ entry_killed_before_read` and verify ZERO speculative entry loads:
        // every byte `b` in `init_bytes` must be unconditionally dereferenced on EVERY path from `entry`
        // before any exit, backedge, or trapping instruction. If a subset of bytes fails (e.g. a disjoint
        // post-load slot), drop accesses touching those bytes and re-verify the shrunken sub-window.
        llvm::BitVector init_bytes = any_read;
        init_bytes.reset(entry_killed_before_read);

        auto is_guaranteed_deref_from_entry = [&](size_t b) -> bool {
          llvm::DenseMap<const llvm::BasicBlock*, uint8_t> color;  // 0=unvisited, 1=visiting, 2=safe
          std::function<bool(const llvm::BasicBlock*)> dfs = [&](const llvm::BasicBlock* BB) -> bool {
            if (bb_uncond_access[BB].test(b)) return true;
            const uint8_t c = color[BB];
            if (c == 2) return true;
            if (c == 1) return false;
            color[BB] = 1;
            for (const llvm::Instruction& I : *BB) {
              if (inst_may_trap_or_diverge(I, matched_set)) return false;
            }
            const llvm::Instruction* term = BB->getTerminator();
            if (term->getNumSuccessors() == 0) return false;
            for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
              if (!dfs(term->getSuccessor(s))) return false;
            }
            color[BB] = 2;
            return true;
          };
          return dfs(&F.getEntryBlock());
        };

        llvm::BitVector bad_init(W, false);
        for (int b = init_bytes.find_first(); b >= 0; b = init_bytes.find_next(b)) {
          if (!is_guaranteed_deref_from_entry(static_cast<size_t>(b))) {
            bad_init.set(static_cast<size_t>(b));
          }
        }
        if (bad_init.any()) {
          std::vector<AccessInfo> shrunken;
          shrunken.reserve(accesses.size());
          for (const AccessInfo& acc : accesses) {
            const auto [lo, hi] = inst_range[acc.inst];
            bool hits_bad = false;
            for (size_t b = lo; b < hi; ++b) {
              if (bad_init.test(b)) {
                hits_bad = true;
                break;
              }
            }
            if (!hits_bad) shrunken.push_back(acc);
          }
          if (shrunken.size() == accesses.size()) break;
          accesses = std::move(shrunken);
          continue;
        }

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
        promoted_this_base = true;
        break;
      }
      if (promoted_this_base) break;
    }
  }

  return total_promoted;
}

}  // namespace karyo::passes
