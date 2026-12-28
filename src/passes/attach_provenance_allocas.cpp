#include "localize_stack_internal.hpp"

#include <karyo/alloca_analysis.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace karyo {

namespace passes {

namespace localize_stack_detail {

uint64_t get_alloca_byte_size(const llvm::AllocaInst* ai, const llvm::DataLayout& dl) {
  if (!ai || !ai->isStaticAlloca()) return 0;
  const llvm::TypeSize tsz = dl.getTypeAllocSize(ai->getAllocatedType());
  if (tsz.isScalable()) return 0;
  uint64_t sz = tsz.getFixedValue();
  if (const auto* arr_sz = llvm::dyn_cast<llvm::ConstantInt>(ai->getArraySize())) {
    if (arr_sz->getValue().getActiveBits() > 64) return 0;
    const uint64_t cnt = arr_sz->getZExtValue();
    if (cnt == 0 || sz > UINT64_MAX / cnt) return 0;
    sz *= cnt;
  } else {
    return 0;
  }
  return sz;
}

std::optional<llvm::APInt> extract_const_gep_offset(const llvm::GEPOperator* gep, const llvm::DataLayout& dl,
                                                    unsigned idx_bits) {
  if (!gep || idx_bits == 0 || idx_bits > 64) return std::nullopt;
  llvm::APInt total(idx_bits, 0);
  for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
    auto* ci = llvm::dyn_cast<llvm::ConstantInt>(gti.getOperand());
    if (!ci) return std::nullopt;
    if (gti.isStruct()) {
      llvm::StructType* st = gti.getStructTypeOrNull();
      if (!st || ci->getValue().getActiveBits() > 64 || ci->getZExtValue() >= st->getNumElements()) {
        return std::nullopt;
      }
      const uint64_t elem_off = dl.getStructLayout(st)->getElementOffset(static_cast<unsigned>(ci->getZExtValue()));
      if (idx_bits < 64 && elem_off >= (uint64_t{1} << idx_bits)) return std::nullopt;
      total += llvm::APInt(idx_bits, elem_off);
    } else {
      llvm::Type* ety = gti.getIndexedType();
      if (!ety || !ety->isSized()) return std::nullopt;
      const llvm::TypeSize tsz = dl.getTypeAllocSize(ety);
      if (tsz.isScalable()) return std::nullopt;
      const uint64_t elem_sz = tsz.getFixedValue();
      if (elem_sz == 0) continue;
      if (idx_bits < 64 && elem_sz >= (uint64_t{1} << idx_bits)) return std::nullopt;
      llvm::APInt idx_ext = ci->getValue().sextOrTrunc(idx_bits);
      total += idx_ext * llvm::APInt(idx_bits, elem_sz);
    }
  }
  return total;
}

}  // namespace localize_stack_detail

namespace {

using localize_stack_detail::extract_const_gep_offset;
using localize_stack_detail::get_alloca_byte_size;

bool is_valid_alloca_align_mask(const llvm::AllocaInst* ai, const llvm::APInt& mask) {
  if (!ai || !ai->isStaticAlloca()) return false;
  const llvm::APInt inv = ~mask;
  return inv.ule(63) && (inv + 1).isPowerOf2() && ai->getAlign().value() >= (inv.getZExtValue() + 1);
}

struct AllocaOffsetArms {
  static constexpr size_t kMaxArms = 8;
  llvm::SmallVector<llvm::ConstantRange, kMaxArms> arms;
  bool has_unknown = false;

  bool add_range(const llvm::ConstantRange& r) {
    if (r.isEmptySet()) return false;
    if (r.isFullSet()) {
      const bool changed = !has_unknown;
      has_unknown = true;
      return changed;
    }
    for (const llvm::ConstantRange& existing : arms) {
      if (existing.contains(r)) return false;
    }
    if (arms.size() < kMaxArms) {
      arms.push_back(r);
      return true;
    }
    llvm::ConstantRange merged = arms.back().unionWith(r);
    if (merged.isFullSet()) {
      const bool changed = !has_unknown;
      has_unknown = true;
      return changed;
    }
    if (merged == arms.back()) return false;
    arms.back() = merged;
    return true;
  }

  bool merge_from(const AllocaOffsetArms& other) {
    bool changed = false;
    if (other.has_unknown && !has_unknown) {
      has_unknown = true;
      changed = true;
    }
    for (const llvm::ConstantRange& r : other.arms) {
      if (add_range(r)) changed = true;
    }
    return changed;
  }
};

bool is_offset_range_within_window(const llvm::ConstantRange& r, uint64_t alloc_sz, uint64_t acc_sz,
                                   bool allow_end_ptr) {
  if (r.isEmptySet()) return true;
  if (r.isFullSet()) return true;
  if (alloc_sz == 0) return true;
  if (acc_sz > alloc_sz) return false;
  const uint64_t max_valid = (acc_sz > 0) ? (alloc_sz - acc_sz) : (allow_end_ptr ? alloc_sz : (alloc_sz - 1));
  const unsigned bw = r.getBitWidth();
  if (bw == 0 || bw > 64) return false;
  if (bw < 64 && max_valid >= (uint64_t{1} << bw)) return true;
  if (bw == 64 && max_valid == UINT64_MAX) return true;
  if (bw < 64 && max_valid + 1 == (uint64_t{1} << bw)) return true;
  const llvm::ConstantRange valid_window(llvm::APInt(bw, 0), llvm::APInt(bw, max_valid + 1));
  return valid_window.contains(r);
}

bool any_arm_outside_window(const AllocaOffsetArms& arms, uint64_t alloc_sz, uint64_t acc_sz, bool allow_end_ptr) {
  if (alloc_sz == 0) return false;
  if (acc_sz > alloc_sz) return true;
  for (const llvm::ConstantRange& r : arms.arms) {
    if (!is_offset_range_within_window(r, alloc_sz, acc_sz, allow_end_ptr)) return true;
  }
  return false;
}

std::optional<llvm::ConstantRange> value_range_in_ptr_bits(const llvm::Value* off_v, const llvm::DataLayout& dl,
                                                           unsigned ptr_bits, bool const_only) {
  if (!off_v || !off_v->getType()->isIntegerTy() || ptr_bits == 0 || ptr_bits > 64) return std::nullopt;
  const unsigned bw = off_v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return std::nullopt;
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(off_v)) {
    return llvm::ConstantRange(ci->getValue().sextOrTrunc(ptr_bits));
  }
  if (const_only) return std::nullopt;
  llvm::ConstantRange r = ir::compute_value_range_native(const_cast<llvm::Value*>(off_v), dl, 6);
  if (r.isEmptySet()) return std::nullopt;
  if (bw < ptr_bits) {
    llvm::ConstantRange ext = r.signExtend(ptr_bits);
    return ext.isFullSet() ? std::nullopt : std::optional<llvm::ConstantRange>(std::move(ext));
  }
  if (bw > ptr_bits) {
    llvm::ConstantRange tr = r.truncate(ptr_bits);
    return tr.isFullSet() ? std::nullopt : std::optional<llvm::ConstantRange>(std::move(tr));
  }
  return r.isFullSet() ? std::nullopt : std::optional<llvm::ConstantRange>(std::move(r));
}

std::optional<llvm::ConstantRange> eval_gep_offset_range(const llvm::GEPOperator* gep, const llvm::DataLayout& dl,
                                                         unsigned ptr_bits, bool const_only) {
  if (!gep || ptr_bits == 0 || ptr_bits > 64) return std::nullopt;
  if (auto goff = extract_const_gep_offset(gep, dl, ptr_bits)) {
    return llvm::ConstantRange(*goff);
  }
  if (const_only) return std::nullopt;
  llvm::ConstantRange total(llvm::APInt(ptr_bits, 0));
  for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
    llvm::Value* idx = gti.getOperand();
    if (gti.isStruct()) {
      const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx);
      llvm::StructType* st = gti.getStructTypeOrNull();
      if (!ci || !st || ci->getValue().getActiveBits() > 64 || ci->getZExtValue() >= st->getNumElements()) {
        return std::nullopt;
      }
      const uint64_t elem_off = dl.getStructLayout(st)->getElementOffset(static_cast<unsigned>(ci->getZExtValue()));
      if (ptr_bits < 64 && elem_off >= (uint64_t{1} << ptr_bits)) return std::nullopt;
      total = total.add(llvm::ConstantRange(llvm::APInt(ptr_bits, elem_off)));
    } else {
      llvm::Type* ety = gti.getIndexedType();
      if (!ety || !ety->isSized()) return std::nullopt;
      const llvm::TypeSize tsz = dl.getTypeAllocSize(ety);
      if (tsz.isScalable()) return std::nullopt;
      const uint64_t elem_sz = tsz.getFixedValue();
      if (elem_sz == 0) continue;
      if (ptr_bits < 64 && elem_sz >= (uint64_t{1} << ptr_bits)) return std::nullopt;
      auto idx_r = value_range_in_ptr_bits(idx, dl, ptr_bits, /*const_only=*/false);
      if (!idx_r) return std::nullopt;
      llvm::ConstantRange scaled = idx_r->multiply(llvm::ConstantRange(llvm::APInt(ptr_bits, elem_sz)));
      if (scaled.isFullSet()) return std::nullopt;
      total = total.add(scaled);
    }
    if (total.isFullSet()) return std::nullopt;
  }
  return total;
}

AllocaOffsetArms eval_alloca_offset_arms_impl(const llvm::Value* v, const llvm::AllocaInst* base_alloca,
                                              const llvm::DataLayout& dl, unsigned ptr_bits,
                                              const ir::AllocaProvenancePlan* plan, bool const_only,
                                              llvm::SmallPtrSetImpl<const llvm::Value*>& active, unsigned depth) {
  AllocaOffsetArms unknown;
  unknown.has_unknown = true;
  if (!v || !base_alloca || depth == 0 || ptr_bits == 0 || ptr_bits > 64) return unknown;
  if (v == base_alloca) {
    AllocaOffsetArms res;
    res.add_range(llvm::ConstantRange(llvm::APInt(ptr_bits, 0)));
    return res;
  }
  if (!active.insert(v).second) return unknown;
  struct ActivePop {
    llvm::SmallPtrSetImpl<const llvm::Value*>& set;
    const llvm::Value* val;
    ~ActivePop() { set.erase(val); }
  } guard{active, v};

  auto apply_range_op = [&](const AllocaOffsetArms& base_arms, auto&& fn) -> AllocaOffsetArms {
    AllocaOffsetArms out;
    out.has_unknown = base_arms.has_unknown;
    for (const llvm::ConstantRange& r : base_arms.arms) {
      out.add_range(fn(r));
    }
    return out;
  };

  if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v)) {
    if (!ir::is_full_width_ptrtoint(pti, dl)) return unknown;
    return eval_alloca_offset_arms_impl(pti->getPointerOperand(), base_alloca, dl, ptr_bits, plan, const_only, active,
                                        depth - 1);
  }
  if (!const_only) {
    if (const auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
      if (!itp->getOperand(0)->getType()->isIntegerTy(ptr_bits)) return unknown;
      return eval_alloca_offset_arms_impl(itp->getOperand(0), base_alloca, dl, ptr_bits, plan, const_only, active,
                                          depth - 1);
    }
    if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(v)) {
      return eval_alloca_offset_arms_impl(asc->getOperand(0), base_alloca, dl, ptr_bits, plan, const_only, active,
                                          depth - 1);
    }
  }
  if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(v)) {
    return eval_alloca_offset_arms_impl(bc->getOperand(0), base_alloca, dl, ptr_bits, plan, const_only, active,
                                        depth - 1);
  }
  if (!const_only) {
    if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      const auto opc = ci->getOpcode();
      if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
          ci->getOperand(0)->getType()->isIntegerTy() &&
          ci->getOperand(0)->getType()->getIntegerBitWidth() >= ptr_bits) {
        return eval_alloca_offset_arms_impl(ci->getOperand(0), base_alloca, dl, ptr_bits, plan, const_only, active,
                                            depth - 1);
      }
      return unknown;
    }
  }
  if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
    auto gep_r = eval_gep_offset_range(gep, dl, ptr_bits, const_only);
    if (!gep_r) return unknown;
    auto base_arms = eval_alloca_offset_arms_impl(gep->getPointerOperand(), base_alloca, dl, ptr_bits, plan, const_only,
                                                  active, depth - 1);
    return apply_range_op(base_arms, [&](const llvm::ConstantRange& r) { return r.add(*gep_r); });
  }
  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (!bo->getType()->isIntegerTy(ptr_bits)) return unknown;
    const unsigned opc = bo->getOpcode();
    const llvm::Value* op0 = bo->getOperand(0);
    const llvm::Value* op1 = bo->getOperand(1);
    const bool is_add_like =
        (opc == llvm::Instruction::Add) ||
        (!const_only && opc == llvm::Instruction::Or &&
         (llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint() || llvm::haveNoCommonBitsSet(op0, op1, dl)));
    if (is_add_like) {
      auto try_add_sides = [&](const llvm::Value* base_side, const llvm::Value* off_side) -> AllocaOffsetArms {
        auto off_r = value_range_in_ptr_bits(off_side, dl, ptr_bits, const_only);
        if (!off_r) return unknown;
        auto base_arms =
            eval_alloca_offset_arms_impl(base_side, base_alloca, dl, ptr_bits, plan, const_only, active, depth - 1);
        return apply_range_op(base_arms, [&](const llvm::ConstantRange& r) { return r.add(*off_r); });
      };
      if (plan) {
        auto it = plan->rhs_is_base.find(bo);
        if (it != plan->rhs_is_base.end()) {
          return it->second ? try_add_sides(op1, op0) : try_add_sides(op0, op1);
        }
      }
      if (llvm::isa<llvm::ConstantInt>(op1)) return try_add_sides(op0, op1);
      if (llvm::isa<llvm::ConstantInt>(op0)) return try_add_sides(op1, op0);
      auto r0 = try_add_sides(op0, op1);
      if (!r0.arms.empty()) return r0;
      return try_add_sides(op1, op0);
    }
    if (opc == llvm::Instruction::Sub) {
      auto off_r = value_range_in_ptr_bits(op1, dl, ptr_bits, const_only);
      if (!off_r) return unknown;
      auto base_arms =
          eval_alloca_offset_arms_impl(op0, base_alloca, dl, ptr_bits, plan, const_only, active, depth - 1);
      return apply_range_op(base_arms, [&](const llvm::ConstantRange& r) { return r.sub(*off_r); });
    }
    if (opc == llvm::Instruction::And) {
      auto try_align = [&](const llvm::Value* src_op, const llvm::Value* mask_op) -> AllocaOffsetArms {
        const auto* cm = llvm::dyn_cast<llvm::ConstantInt>(mask_op);
        if (!cm || !is_valid_alloca_align_mask(base_alloca, cm->getValue())) return unknown;
        auto sub_arms =
            eval_alloca_offset_arms_impl(src_op, base_alloca, dl, ptr_bits, plan, const_only, active, depth - 1);
        const llvm::ConstantRange mask_r(cm->getValue());
        return apply_range_op(sub_arms, [&](const llvm::ConstantRange& r) { return r.binaryAnd(mask_r); });
      };
      if (plan) {
        auto it = plan->rhs_is_base.find(bo);
        if (it != plan->rhs_is_base.end()) {
          return it->second ? try_align(op1, op0) : try_align(op0, op1);
        }
      }
      auto r0 = try_align(op0, op1);
      if (!r0.arms.empty()) return r0;
      return try_align(op1, op0);
    }
    return unknown;
  }
  if (!const_only) {
    if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      AllocaOffsetArms out;
      out.merge_from(eval_alloca_offset_arms_impl(sel->getTrueValue(), base_alloca, dl, ptr_bits, plan, const_only,
                                                  active, depth - 1));
      out.merge_from(eval_alloca_offset_arms_impl(sel->getFalseValue(), base_alloca, dl, ptr_bits, plan, const_only,
                                                  active, depth - 1));
      return out;
    }
    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      if (phi->getNumIncomingValues() == 0) return unknown;
      AllocaOffsetArms out;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        out.merge_from(eval_alloca_offset_arms_impl(phi->getIncomingValue(i), base_alloca, dl, ptr_bits, plan,
                                                    const_only, active, depth - 1));
      }
      return out;
    }
  }
  return unknown;
}

}  // namespace

namespace localize_stack_detail {

std::optional<llvm::APInt> resolve_const_offset_from_alloca(llvm::Value* v, llvm::AllocaInst* frame_alloca,
                                                            const llvm::DataLayout& dl, unsigned ptr_bits,
                                                            unsigned depth) {
  if (!v || !frame_alloca || !v->getType()->isIntegerTy(ptr_bits)) return std::nullopt;
  llvm::SmallPtrSet<const llvm::Value*, 16> active;
  auto res =
      eval_alloca_offset_arms_impl(v, frame_alloca, dl, ptr_bits, /*plan=*/nullptr, /*const_only=*/true, active, depth);
  if (res.has_unknown || res.arms.size() != 1) return std::nullopt;
  if (const llvm::APInt* single = res.arms[0].getSingleElement()) {
    return *single;
  }
  return std::nullopt;
}

}  // namespace localize_stack_detail

uint32_t attach_provenance_alloca_accesses(llvm::Function& fn, llvm::AllocaInst* base_alloca, Arch arch,
                                           const ir::AllocaProvenanceOptions& opts) {
  if (!base_alloca || fn.isDeclaration() || fn.empty()) return 0;
  llvm::Module* mod = fn.getParent();
  if (!mod) return 0;

  llvm::LLVMContext& lctx = mod->getContext();
  const llvm::DataLayout& dl = mod->getDataLayout();
  auto* i8_ty = llvm::Type::getInt8Ty(lctx);
  auto* i64_ty = llvm::Type::getInt64Ty(lctx);
  const unsigned ptr_idx_bits = dl.getIndexSizeInBits(base_alloca->getAddressSpace());

  llvm::BasicBlock& entry_bb = fn.getEntryBlock();
  auto first_non_alloca_it = entry_bb.begin();
  while (first_non_alloca_it != entry_bb.end()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&*first_non_alloca_it); ai && ai->isStaticAlloca()) {
      ++first_non_alloca_it;
    } else {
      break;
    }
  }
  llvm::Instruction* entry_insert_pt =
      (first_non_alloca_it != entry_bb.end()) ? &*first_non_alloca_it : entry_bb.getTerminator();

  auto insert_pt_for = [&](llvm::Value* v) -> llvm::Instruction* {
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
        return &*phi->getParent()->getFirstInsertionPt();
      }
      return inst;
    }
    return entry_insert_pt;
  };

  auto widen_step = [&](llvm::IRBuilder<>& sb, llvm::Value* step) -> llvm::Value* {
    if (step->getType() == i64_ty) return step;
    return (arch == Arch::X86) ? sb.CreateSExtOrTrunc(step, i64_ty) : sb.CreateZExtOrTrunc(step, i64_ty);
  };

  auto ptr_uses_inttoptr_or_ascast = [](const llvm::Value* root) -> bool {
    llvm::SmallPtrSet<const llvm::Value*, 16> seen;
    llvm::SmallVector<const llvm::Value*, 16> work{root};
    while (!work.empty()) {
      const llvm::Value* cur = work.pop_back_val();
      if (!cur || !seen.insert(cur).second) continue;
      if (llvm::isa<llvm::IntToPtrInst>(cur) || llvm::isa<llvm::AddrSpaceCastOperator>(cur)) {
        return true;
      }
      if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        work.push_back(gep->getPointerOperand());
      } else if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
        work.push_back(bc->getOperand(0));
      } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
        work.push_back(sel->getTrueValue());
        work.push_back(sel->getFalseValue());
      } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          work.push_back(phi->getIncomingValue(i));
        }
      }
    }
    return false;
  };

  llvm::DominatorTree dt(fn);
  llvm::DenseMap<llvm::Value*, llvm::Value*> offset_cache;
  uint32_t attached = 0;

  const uint64_t alloc_sz = get_alloca_byte_size(base_alloca, dl);
  const unsigned alloca_ptr_bits = dl.getPointerSizeInBits(base_alloca->getAddressSpace());
  auto eval_offset_arms = [&](const llvm::Value* v, const ir::AllocaProvenancePlan& plan) -> AllocaOffsetArms {
    if (alloc_sz == 0 || alloca_ptr_bits == 0 || alloca_ptr_bits > 64) return {};
    llvm::SmallPtrSet<const llvm::Value*, 16> active;
    return eval_alloca_offset_arms_impl(v, base_alloca, dl, alloca_ptr_bits, &plan, /*const_only=*/false, active,
                                        /*depth=*/16);
  };

  auto as0_itp_users_in_bounds = [&](const llvm::IntToPtrInst* itp, const ir::AllocaProvenancePlan& plan) -> bool {
    if (alloc_sz == 0 || alloca_ptr_bits == 0 || alloca_ptr_bits > 64) return true;
    AllocaOffsetArms base_arms = eval_offset_arms(itp->getOperand(0), plan);
    if (any_arm_outside_window(base_arms, alloc_sz, 0, /*allow_end_ptr=*/true)) return false;
    if (base_arms.arms.empty()) return true;

    constexpr size_t kMaxUserNodes = 256;
    llvm::DenseMap<const llvm::Value*, AllocaOffsetArms> seen;
    llvm::DenseSet<std::pair<const llvm::Value*, const llvm::Value*>> seen_phi_edges;
    llvm::SmallVector<const llvm::Value*, 16> work;
    auto push_ptr = [&](const llvm::Value* from_ptr, const llvm::Value* dst_ptr,
                        const AllocaOffsetArms& incoming) -> bool {
      if (llvm::isa<llvm::PHINode>(dst_ptr) && from_ptr != nullptr) {
        if (!seen_phi_edges.insert({from_ptr, dst_ptr}).second) return true;
      }
      auto it = seen.find(dst_ptr);
      if (it == seen.end()) {
        if (seen.size() >= kMaxUserNodes) return false;
        seen.try_emplace(dst_ptr, incoming);
        work.push_back(dst_ptr);
        return true;
      }
      if (it->second.merge_from(incoming)) {
        work.push_back(dst_ptr);
      }
      return true;
    };

    constexpr size_t kMaxUserSteps = 1024;
    size_t steps = 0;
    (void)push_ptr(nullptr, itp, base_arms);
    while (!work.empty()) {
      if (++steps > kMaxUserSteps) return false;
      const llvm::Value* cur_ptr = work.pop_back_val();
      const AllocaOffsetArms cur_arms = seen[cur_ptr];
      if (cur_arms.arms.empty()) continue;

      auto check_access = [&](uint64_t acc_sz) -> bool {
        return acc_sz > 0 && !any_arm_outside_window(cur_arms, alloc_sz, acc_sz, /*allow_end_ptr=*/false);
      };
      auto check_ptr_escape = [&]() -> bool {
        return !any_arm_outside_window(cur_arms, alloc_sz, 0, /*allow_end_ptr=*/false);
      };

      for (const llvm::User* u : cur_ptr->users()) {
        if (const auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && !dt.isReachableFromEntry(ui->getParent())) {
          continue;
        }
        if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(u)) {
          if (gep->getPointerOperand() != cur_ptr) return false;
          AllocaOffsetArms next_arms;
          if (auto gep_r = eval_gep_offset_range(gep, dl, alloca_ptr_bits, /*const_only=*/false)) {
            next_arms.has_unknown = cur_arms.has_unknown;
            for (const llvm::ConstantRange& r : cur_arms.arms) {
              next_arms.add_range(r.add(*gep_r));
            }
          } else {
            next_arms.has_unknown = true;
          }
          if (!push_ptr(cur_ptr, gep, next_arms)) return false;
        } else if (llvm::isa<llvm::BitCastOperator>(u) || llvm::isa<llvm::AddrSpaceCastOperator>(u) ||
                   llvm::isa<llvm::FreezeInst>(u) || llvm::isa<llvm::SelectInst>(u) || llvm::isa<llvm::PHINode>(u)) {
          if (!push_ptr(cur_ptr, u, cur_arms)) return false;
        } else if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(u)) {
          if (ld->getPointerOperand() == cur_ptr) {
            const llvm::TypeSize tsz = dl.getTypeStoreSize(ld->getType());
            if (tsz.isScalable() || !check_access(tsz.getFixedValue())) return false;
          }
        } else if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(u)) {
          if (st->getPointerOperand() == cur_ptr) {
            const llvm::TypeSize tsz = dl.getTypeStoreSize(st->getValueOperand()->getType());
            if (tsz.isScalable() || !check_access(tsz.getFixedValue())) return false;
          }
          if (st->getValueOperand() == cur_ptr) {
            if (!check_ptr_escape()) return false;
          }
        } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(u)) {
          if (rmw->getPointerOperand() == cur_ptr) {
            const llvm::TypeSize tsz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
            if (tsz.isScalable() || !check_access(tsz.getFixedValue())) return false;
          }
          if (rmw->getValOperand() == cur_ptr) {
            if (!check_ptr_escape()) return false;
          }
        } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(u)) {
          if (cx->getPointerOperand() == cur_ptr) {
            const llvm::TypeSize tsz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
            if (tsz.isScalable() || !check_access(tsz.getFixedValue())) return false;
          }
          if (cx->getCompareOperand() == cur_ptr || cx->getNewValOperand() == cur_ptr) {
            if (!check_ptr_escape()) return false;
          }
        } else if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(u)) {
          bool touches = (mi->getRawDest() == cur_ptr);
          if (const auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(mi)) {
            touches = touches || (mti->getRawSource() == cur_ptr);
          }
          if (touches) {
            const auto* clen = llvm::dyn_cast<llvm::ConstantInt>(mi->getLength());
            if (clen && clen->getValue().getActiveBits() <= 64) {
              const uint64_t len = clen->getZExtValue();
              if (len > 0 && !check_access(len)) return false;
            } else {
              if (!check_ptr_escape()) return false;
            }
          }
        } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(u)) {
          if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
            if (ii->isLifetimeStartOrEnd()) continue;
          }
          if (const llvm::Function* cf = cb->getCalledFunction();
              cf && (cf->getName() == intrinsics::kSymKeepArena || cf->getName() == intrinsics::kSymKeepCloneArena)) {
            continue;
          }
          if (!check_ptr_escape()) return false;
        } else if (llvm::isa<llvm::PtrToIntOperator>(u) || llvm::isa<llvm::ICmpInst>(u)) {
          continue;
        } else {
          if (!check_ptr_escape()) return false;
        }
      }
    }
    return true;
  };

  auto build_offset = [&](llvm::Value* v, const ir::AllocaProvenancePlan& plan, auto& self) -> llvm::Value* {
    if (auto it = offset_cache.find(v); it != offset_cache.end()) return it->second;
    if (v == base_alloca) {
      return llvm::ConstantInt::get(i64_ty, 0);
    }
    if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v); ir::is_full_width_ptrtoint(pti, dl)) {
      llvm::Value* res = self(pti->getPointerOperand(), plan, self);
      offset_cache[v] = res;
      return res;
    }
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
      llvm::Value* res = self(itp->getOperand(0), plan, self);
      offset_cache[itp] = res;
      return res;
    }
    if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(v)) {
      llvm::Value* res = self(asc->getOperand(0), plan, self);
      offset_cache[v] = res;
      return res;
    }
    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
      llvm::Value* off = self(gep->getPointerOperand(), plan, self);
      llvm::IRBuilder<> gb(insert_pt_for(gep));
      int64_t const_bytes = 0;
      for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
        llvm::Value* idx = gti.getOperand();
        if (gti.isStruct()) {
          const uint64_t elem_off =
              dl.getStructLayout(gti.getStructTypeOrNull())
                  ->getElementOffset(static_cast<unsigned>(llvm::cast<llvm::ConstantInt>(idx)->getZExtValue()));
          (void)ir::checked_add_i64(const_bytes, static_cast<int64_t>(elem_off), const_bytes);
        } else {
          const uint64_t elem_sz = dl.getTypeAllocSize(gti.getIndexedType()).getFixedValue();
          if (elem_sz == 0) continue;
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
            const int64_t signed_idx = ci->getValue().sextOrTrunc(ptr_idx_bits).sextOrTrunc(64).getSExtValue();
            int64_t scaled = 0;
            (void)__builtin_mul_overflow(signed_idx, static_cast<int64_t>(elem_sz), &scaled);
            (void)ir::checked_add_i64(const_bytes, scaled, const_bytes);
          } else {
            llvm::Type* idx_ty = llvm::Type::getIntNTy(lctx, ptr_idx_bits);
            llvm::Value* idx_narrow = (idx->getType() == idx_ty) ? idx : gb.CreateSExtOrTrunc(idx, idx_ty);
            llvm::Value* idx64 = (ptr_idx_bits == 64) ? idx_narrow : gb.CreateSExt(idx_narrow, i64_ty);
            llvm::Value* scaled = (elem_sz == 1) ? idx64 : gb.CreateMul(idx64, llvm::ConstantInt::get(i64_ty, elem_sz));
            off = gb.CreateAdd(off, scaled);
          }
        }
      }
      if (const_bytes != 0) {
        off = gb.CreateAdd(off, llvm::ConstantInt::get(i64_ty, static_cast<uint64_t>(const_bytes)));
      }
      offset_cache[v] = off;
      return off;
    }
    if (auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(v)) {
      llvm::Value* res = self(bc->getOperand(0), plan, self);
      offset_cache[v] = res;
      return res;
    }
    if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      llvm::Value* res = self(ci->getOperand(0), plan, self);
      offset_cache[ci] = res;
      return res;
    }
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      llvm::IRBuilder<> pb(phi);
      auto* rphi = pb.CreatePHI(i64_ty, phi->getNumIncomingValues(), "karyo_stk_idx");
      offset_cache[phi] = rphi;
      for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
        rphi->addIncoming(self(phi->getIncomingValue(pi), plan, self), phi->getIncomingBlock(pi));
      }
      return rphi;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      llvm::IRBuilder<> sb(sel);
      llvm::Value* res = sb.CreateSelect(sel->getCondition(), self(sel->getTrueValue(), plan, self),
                                         self(sel->getFalseValue(), plan, self));
      offset_cache[sel] = res;
      return res;
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      llvm::IRBuilder<> sb(bo);
      const bool rhs_base = plan.rhs_is_base.lookup(bo);
      llvm::Value* base_side = rhs_base ? bo->getOperand(1) : bo->getOperand(0);
      llvm::Value* other_side = rhs_base ? bo->getOperand(0) : bo->getOperand(1);
      llvm::Value* res = nullptr;
      if (bo->getOpcode() == llvm::Instruction::Sub) {
        res = sb.CreateSub(self(base_side, plan, self), widen_step(sb, other_side));
      } else if (bo->getOpcode() == llvm::Instruction::And) {
        const auto* cm = llvm::cast<llvm::ConstantInt>(other_side);
        const llvm::APInt inv = ~cm->getValue();
        const uint64_t mask64 = ~inv.getZExtValue();
        res = sb.CreateAnd(self(base_side, plan, self), llvm::ConstantInt::get(i64_ty, mask64));
      } else {
        res = sb.CreateAdd(self(base_side, plan, self), widen_step(sb, other_side));
      }
      offset_cache[bo] = res;
      return res;
    }
    return llvm::ConstantInt::get(i64_ty, 0);
  };

  if (base_alloca->getAddressSpace() == ir::kLocalAS) {
    std::vector<llvm::IntToPtrInst*> as0_itps;
    for (auto& BB : fn) {
      if (!dt.isReachableFromEntry(&BB)) continue;
      for (auto& I : BB) {
        if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(&I);
            itp && itp->getAddressSpace() == ir::kLocalAS && !itp->use_empty()) {
          as0_itps.push_back(itp);
        }
      }
    }
    const auto freeze_cone = ir::collect_freeze_cone(fn);
    std::vector<llvm::IntToPtrInst*> dead_as0_itps;
    for (llvm::IntToPtrInst* itp : as0_itps) {
      if (freeze_cone.contains(itp)) continue;
      ir::AllocaProvenancePlan plan = ir::analyze_alloca_provenance(itp, base_alloca, nullptr, dl, opts);
      if (!plan.derived) continue;
      if (!as0_itp_users_in_bounds(itp, plan)) continue;
      llvm::Value* rel_off = build_offset(itp->getOperand(0), plan, build_offset);
      llvm::IRBuilder<> B(itp);
      llvm::Value* gep = B.CreateGEP(i8_ty, base_alloca, rel_off);
      itp->replaceAllUsesWith(gep);
      dead_as0_itps.push_back(itp);
      ++attached;
    }
    for (llvm::IntToPtrInst* dead : dead_as0_itps) {
      offset_cache.erase(dead);
      dead->eraseFromParent();
    }
  }

  std::vector<llvm::Instruction*> mem_insts;
  for (auto& BB : fn) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (ir::get_mem_ptr_if_as(&I, kTargetAS)) {
        mem_insts.push_back(&I);
      } else if (llvm::Value* p0 = ir::get_mem_ptr_if_as(&I, ir::kLocalAS); p0 && ptr_uses_inttoptr_or_ascast(p0)) {
        mem_insts.push_back(&I);
      }
    }
  }
  if (mem_insts.empty()) return attached;

  for (llvm::Instruction* mi : mem_insts) {
    llvm::Value* ptr_op = ir::get_mem_ptr_if_as(mi, kTargetAS);
    if (!ptr_op) ptr_op = ir::get_mem_ptr_if_as(mi, ir::kLocalAS);
    if (!ptr_op) continue;

    ir::AllocaProvenancePlan plan = ir::analyze_alloca_provenance(ptr_op, base_alloca, nullptr, dl, opts);
    if (!plan.derived) continue;

    if (alloc_sz > 0) {
      llvm::Type* val_ty = nullptr;
      if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(mi)) {
        val_ty = ld->getType();
      } else if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(mi)) {
        val_ty = st->getValueOperand()->getType();
      } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(mi)) {
        val_ty = rmw->getValOperand()->getType();
      } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(mi)) {
        val_ty = cx->getNewValOperand()->getType();
      }
      if (val_ty) {
        const llvm::TypeSize tsz = dl.getTypeStoreSize(val_ty);
        if (tsz.isScalable() || tsz.getFixedValue() == 0 ||
            any_arm_outside_window(eval_offset_arms(ptr_op, plan), alloc_sz, tsz.getFixedValue(),
                                   /*allow_end_ptr=*/false)) {
          continue;
        }
      }
    }

    llvm::Value* rel_off = build_offset(ptr_op, plan, build_offset);
    llvm::IRBuilder<> B(mi);
    llvm::Value* gep = B.CreateGEP(i8_ty, base_alloca, rel_off);
    if (clone_mem_inst_with_ptr(mi, gep, B)) {
      mi->eraseFromParent();
      ++attached;
    }
  }
  return attached;
}

}  // namespace passes

}  // namespace karyo
