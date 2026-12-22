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
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo {

namespace passes {

namespace {

struct TwoValOffset {
  llvm::Value* cond_i1 = nullptr;
  uint64_t val_t = 0;
  uint64_t val_f = 0;
};

struct CondSpec {
  enum class Kind : uint8_t {
    ExistingI1,
    SignBitIcmp,
    LowBitTrunc,
    NonZeroIcmp,
  };
  Kind kind = Kind::ExistingI1;
  llvm::Value* val = nullptr;
};

struct TwoValAp {
  CondSpec cond;
  llvm::APInt val_t;
  llvm::APInt val_f;
};

using TruncNuwMap = llvm::DenseMap<const llvm::Value*, llvm::SmallVector<llvm::TruncInst*, 2>>;

bool dominates_use(const llvm::Value* v, const llvm::Instruction* use_inst, const llvm::DominatorTree& dt) {
  if (!v || !use_inst) return false;
  if (!dt.isReachableFromEntry(use_inst->getParent())) return false;
  if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
    return inst != use_inst && dt.dominates(inst, use_inst);
  }
  return true;
}

TruncNuwMap collect_trunc_nuw_i1(llvm::Function& fn, const llvm::DominatorTree& dt) {
  TruncNuwMap map;
  for (auto& BB : fn) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(&I);
          tr && tr->getType()->isIntegerTy(1) && tr->hasNoUnsignedWrap()) {
        map[tr->getOperand(0)].push_back(tr);
      }
    }
  }
  return map;
}

llvm::TruncInst* find_dominating_trunc_nuw(const llvm::Value* v, const llvm::Instruction* use_inst,
                                           const llvm::DominatorTree& dt, const TruncNuwMap& trunc_nuw_by_src) {
  auto it = trunc_nuw_by_src.find(v);
  if (it == trunc_nuw_by_src.end()) return nullptr;
  for (llvm::TruncInst* tr : it->second) {
    if (tr->getOperand(0) == v && dominates_use(tr, use_inst, dt)) return tr;
  }
  return nullptr;
}

bool is_trunc_nuw_ub_guarded_before(const llvm::TruncInst* tr, const llvm::Instruction* use_inst,
                                    const llvm::DominatorTree& dt) {
  if (!tr || !use_inst || !dt.isReachableFromEntry(use_inst->getParent())) return false;
  for (const llvm::User* u : tr->users()) {
    if (const auto* br = llvm::dyn_cast<llvm::BranchInst>(u); br && br->isConditional() && br->getCondition() == tr) {
      if (dt.properlyDominates(br->getParent(), use_inst->getParent())) return true;
    } else if (const auto* sw = llvm::dyn_cast<llvm::SwitchInst>(u); sw && sw->getCondition() == tr) {
      if (dt.properlyDominates(sw->getParent(), use_inst->getParent())) return true;
    } else if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u);
               ii && ii->getIntrinsicID() == llvm::Intrinsic::assume && ii->arg_size() >= 1 &&
               ii->getArgOperand(0) == tr) {
      if (dominates_use(ii, use_inst, dt)) return true;
    }
  }
  return false;
}

llvm::TruncInst* find_dominating_ub_guarded_trunc_nuw(const llvm::Value* v, const llvm::Instruction* use_inst,
                                                      const llvm::DominatorTree& dt,
                                                      const TruncNuwMap& trunc_nuw_by_src) {
  auto it = trunc_nuw_by_src.find(v);
  if (it == trunc_nuw_by_src.end()) return nullptr;
  for (llvm::TruncInst* tr : it->second) {
    if (tr->getOperand(0) == v && dominates_use(tr, use_inst, dt) && is_trunc_nuw_ub_guarded_before(tr, use_inst, dt)) {
      return tr;
    }
  }
  return nullptr;
}

llvm::Value* materialize_cond_i1(const CondSpec& spec, llvm::IRBuilder<>& B) {
  switch (spec.kind) {
    case CondSpec::Kind::ExistingI1:
      return spec.val;
    case CondSpec::Kind::SignBitIcmp:
      return B.CreateICmpSLT(spec.val, llvm::ConstantInt::get(spec.val->getType(), 0));
    case CondSpec::Kind::LowBitTrunc:
      return B.CreateTrunc(spec.val, B.getInt1Ty());
    case CondSpec::Kind::NonZeroIcmp:
      return B.CreateICmpNE(spec.val, llvm::ConstantInt::get(spec.val->getType(), 0));
  }
  return nullptr;
}

std::optional<TwoValAp> recognize_two_val_ap(llvm::Value* v, const llvm::Instruction* use_inst,
                                             const llvm::DominatorTree& dt, const TruncNuwMap& trunc_nuw_by_src,
                                             unsigned depth, bool chain_exclusive = true) {
  if (!v || depth == 0) return std::nullopt;
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(v->getType());
  if (!ity) return std::nullopt;
  const unsigned bw = ity->getBitWidth();
  if (bw == 0 || bw > 64) return std::nullopt;
  if (chain_exclusive) {
    auto* vi = llvm::dyn_cast<llvm::Instruction>(v);
    chain_exclusive = (vi && vi->hasOneUse() && vi->getParent() == use_inst->getParent());
  }

  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    if (sel->getCondition()->getType()->isIntegerTy(1)) {
      auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
      auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
      if (ct && cf && dominates_use(sel->getCondition(), use_inst, dt)) {
        return TwoValAp{CondSpec{CondSpec::Kind::ExistingI1, sel->getCondition()}, ct->getValue(), cf->getValue()};
      }
    }
  }

  if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    llvm::Value* src = ze->getOperand(0);
    if (src->getType()->isIntegerTy(1)) {
      if (dominates_use(src, use_inst, dt)) {
        return TwoValAp{CondSpec{CondSpec::Kind::ExistingI1, src}, llvm::APInt(bw, 1), llvm::APInt(bw, 0)};
      }
    } else if (auto sub = recognize_two_val_ap(src, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
      return TwoValAp{sub->cond, sub->val_t.zext(bw), sub->val_f.zext(bw)};
    }
  }

  if (auto* se = llvm::dyn_cast<llvm::SExtInst>(v)) {
    llvm::Value* src = se->getOperand(0);
    if (src->getType()->isIntegerTy(1)) {
      if (dominates_use(src, use_inst, dt)) {
        return TwoValAp{CondSpec{CondSpec::Kind::ExistingI1, src}, llvm::APInt::getAllOnes(bw), llvm::APInt(bw, 0)};
      }
    } else if (auto sub = recognize_two_val_ap(src, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
      return TwoValAp{sub->cond, sub->val_t.sext(bw), sub->val_f.sext(bw)};
    }
  }

  if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v); tr && bw > 1) {
    if (auto sub =
            recognize_two_val_ap(tr->getOperand(0), use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
      return TwoValAp{sub->cond, sub->val_t.trunc(bw), sub->val_f.trunc(bw)};
    }
  }

  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    const unsigned opc = bo->getOpcode();
    llvm::Value* op0 = bo->getOperand(0);
    llvm::Value* op1 = bo->getOperand(1);
    if (opc == llvm::Instruction::Shl) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op1); ci && ci->getValue().ult(bw)) {
        const unsigned sh = static_cast<unsigned>(ci->getValue().getZExtValue());
        if (auto sub = recognize_two_val_ap(op0, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t.shl(sh), sub->val_f.shl(sh)};
        }
      }
    } else if (opc == llvm::Instruction::Mul) {
      llvm::Value* dyn_op = nullptr;
      const llvm::ConstantInt* ci = nullptr;
      if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1)) {
        dyn_op = op0;
        ci = c1;
      } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
        dyn_op = op1;
        ci = c0;
      }
      if (dyn_op && ci) {
        if (auto sub = recognize_two_val_ap(dyn_op, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t * ci->getValue(), sub->val_f * ci->getValue()};
        }
      }
    } else if (opc == llvm::Instruction::And) {
      llvm::Value* dyn_op = nullptr;
      const llvm::ConstantInt* ci = nullptr;
      if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1)) {
        dyn_op = op0;
        ci = c1;
      } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
        dyn_op = op1;
        ci = c0;
      }
      if (dyn_op && ci) {
        if (auto sub = recognize_two_val_ap(dyn_op, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t & ci->getValue(), sub->val_f & ci->getValue()};
        }
        if (ci->getValue().isOne() && bw > 1) {
          if (auto* dtr = find_dominating_trunc_nuw(v, use_inst, dt, trunc_nuw_by_src)) {
            return TwoValAp{CondSpec{CondSpec::Kind::ExistingI1, dtr}, llvm::APInt(bw, 1), llvm::APInt(bw, 0)};
          }
          if (dominates_use(dyn_op, use_inst, dt)) {
            return TwoValAp{CondSpec{CondSpec::Kind::LowBitTrunc, dyn_op}, llvm::APInt(bw, 1), llvm::APInt(bw, 0)};
          }
        } else if (ci->getValue().isPowerOf2() && bw > 1) {
          if (dominates_use(v, use_inst, dt)) {
            return TwoValAp{CondSpec{CondSpec::Kind::NonZeroIcmp, v}, ci->getValue(), llvm::APInt(bw, 0)};
          }
        }
      }
    } else if (opc == llvm::Instruction::Or) {
      llvm::Value* dyn_op = nullptr;
      const llvm::ConstantInt* ci = nullptr;
      if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1)) {
        dyn_op = op0;
        ci = c1;
      } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
        dyn_op = op1;
        ci = c0;
      }
      if (dyn_op && ci) {
        if (auto sub = recognize_two_val_ap(dyn_op, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t | ci->getValue(), sub->val_f | ci->getValue()};
        }
      }
    } else if (opc == llvm::Instruction::Xor) {
      llvm::Value* dyn_op = nullptr;
      const llvm::ConstantInt* ci = nullptr;
      if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1)) {
        dyn_op = op0;
        ci = c1;
      } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
        dyn_op = op1;
        ci = c0;
      }
      if (dyn_op && ci) {
        if (auto sub = recognize_two_val_ap(dyn_op, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t ^ ci->getValue(), sub->val_f ^ ci->getValue()};
        }
      }
    } else if (opc == llvm::Instruction::Add) {
      llvm::Value* dyn_op = nullptr;
      const llvm::ConstantInt* ci = nullptr;
      if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1)) {
        dyn_op = op0;
        ci = c1;
      } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
        dyn_op = op1;
        ci = c0;
      }
      if (dyn_op && ci) {
        if (auto sub = recognize_two_val_ap(dyn_op, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t + ci->getValue(), sub->val_f + ci->getValue()};
        }
      }
    } else if (opc == llvm::Instruction::Sub) {
      if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
        if (auto sub = recognize_two_val_ap(op1, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, c0->getValue() - sub->val_t, c0->getValue() - sub->val_f};
        }
      } else if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1)) {
        if (auto sub = recognize_two_val_ap(op0, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t - c1->getValue(), sub->val_f - c1->getValue()};
        }
      }
    } else if (opc == llvm::Instruction::LShr) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op1); ci && ci->getValue().ult(bw)) {
        const unsigned sh = static_cast<unsigned>(ci->getValue().getZExtValue());
        if (auto sub = recognize_two_val_ap(op0, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t.lshr(sh), sub->val_f.lshr(sh)};
        }
        if (bw >= 2 && sh == bw - 1) {
          if ((chain_exclusive || llvm::isGuaranteedNotToBeUndefOrPoison(op0, /*AC=*/nullptr, use_inst, &dt)) &&
              dominates_use(op0, use_inst, dt)) {
            return TwoValAp{CondSpec{CondSpec::Kind::SignBitIcmp, op0}, llvm::APInt(bw, 1), llvm::APInt(bw, 0)};
          }
          if (dominates_use(v, use_inst, dt)) {
            return TwoValAp{CondSpec{CondSpec::Kind::NonZeroIcmp, v}, llvm::APInt(bw, 1), llvm::APInt(bw, 0)};
          }
        }
      }
    } else if (opc == llvm::Instruction::AShr) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op1); ci && ci->getValue().ult(bw)) {
        const unsigned sh = static_cast<unsigned>(ci->getValue().getZExtValue());
        if (auto sub = recognize_two_val_ap(op0, use_inst, dt, trunc_nuw_by_src, depth - 1, chain_exclusive)) {
          return TwoValAp{sub->cond, sub->val_t.ashr(sh), sub->val_f.ashr(sh)};
        }
        if (bw >= 2 && sh == bw - 1) {
          if ((chain_exclusive || llvm::isGuaranteedNotToBeUndefOrPoison(op0, /*AC=*/nullptr, use_inst, &dt)) &&
              dominates_use(op0, use_inst, dt)) {
            return TwoValAp{CondSpec{CondSpec::Kind::SignBitIcmp, op0}, llvm::APInt::getAllOnes(bw),
                            llvm::APInt(bw, 0)};
          }
          if (dominates_use(v, use_inst, dt)) {
            return TwoValAp{CondSpec{CondSpec::Kind::NonZeroIcmp, v}, llvm::APInt::getAllOnes(bw), llvm::APInt(bw, 0)};
          }
        }
      }
    }
  }

  if (bw > 1) {
    if (auto* dtr = find_dominating_ub_guarded_trunc_nuw(v, use_inst, dt, trunc_nuw_by_src)) {
      return TwoValAp{CondSpec{CondSpec::Kind::ExistingI1, dtr}, llvm::APInt(bw, 1), llvm::APInt(bw, 0)};
    }
  }
  return std::nullopt;
}

std::optional<TwoValOffset> materialize_two_val_offset(const TwoValAp& tv, const llvm::APInt& base_const_off,
                                                       uint64_t scale, uint64_t upper_bound, unsigned idx_bits,
                                                       llvm::Instruction* insert_pt, const llvm::DominatorTree& dt) {
  if (idx_bits == 0 || idx_bits > 64 || upper_bound == 0) return std::nullopt;
  if (idx_bits < 64 && scale >= (uint64_t{1} << idx_bits)) return std::nullopt;
  const llvm::APInt off_t_ap = base_const_off + tv.val_t.sextOrTrunc(idx_bits) * llvm::APInt(idx_bits, scale);
  const llvm::APInt off_f_ap = base_const_off + tv.val_f.sextOrTrunc(idx_bits) * llvm::APInt(idx_bits, scale);
  if (off_t_ap.isNegative() || off_f_ap.isNegative()) return std::nullopt;
  if (off_t_ap.getActiveBits() > 64 || off_f_ap.getActiveBits() > 64) return std::nullopt;
  const uint64_t off_t = off_t_ap.getZExtValue();
  const uint64_t off_f = off_f_ap.getZExtValue();
  if (off_t >= upper_bound || off_f >= upper_bound) return std::nullopt;
  if (off_t == off_f) {
    return TwoValOffset{nullptr, off_t, off_f};
  }
  if (!dominates_use(tv.cond.val, insert_pt, dt)) return std::nullopt;
  llvm::IRBuilder<> B(insert_pt);
  llvm::Value* cond_i1 = materialize_cond_i1(tv.cond, B);
  return TwoValOffset{cond_i1, off_t, off_f};
}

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

std::optional<llvm::APInt> peel_const_geps_to_alloca(llvm::Value* ptr, llvm::AllocaInst* frame_alloca,
                                                     const llvm::DataLayout& dl, unsigned idx_bits,
                                                     unsigned depth = 8) {
  if (!ptr || !frame_alloca || depth == 0) return std::nullopt;
  if (ptr == frame_alloca) return llvm::APInt(idx_bits, 0);
  if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr)) {
    auto goff = extract_const_gep_offset(gep, dl, idx_bits);
    if (!goff) return std::nullopt;
    auto base_off = peel_const_geps_to_alloca(gep->getPointerOperand(), frame_alloca, dl, idx_bits, depth - 1);
    if (!base_off) return std::nullopt;
    return *base_off + *goff;
  }
  if (auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(ptr)) {
    return peel_const_geps_to_alloca(bc->getOperand(0), frame_alloca, dl, idx_bits, depth - 1);
  }
  return std::nullopt;
}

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

std::optional<llvm::APInt> resolve_const_offset_from_alloca(llvm::Value* v, llvm::AllocaInst* frame_alloca,
                                                            const llvm::DataLayout& dl, unsigned ptr_bits,
                                                            unsigned depth = 8) {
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

bool alloca_has_provenance_escape(const llvm::AllocaInst* ai, const llvm::DataLayout& dl) {
  if (!ai) return false;
  constexpr size_t kMaxVisited = 256;
  llvm::SmallPtrSet<const llvm::Value*, 32> seen;
  llvm::SmallVector<const llvm::Value*, 16> work{ai};
  seen.insert(ai);
  while (!work.empty()) {
    const llvm::Value* cur = work.pop_back_val();
    for (const llvm::User* u : cur->users()) {
      if (ir::is_full_width_ptrtoint(u, dl) || llvm::isa<llvm::AddrSpaceCastOperator>(u)) {
        return true;
      }
      if (llvm::isa<llvm::GEPOperator>(u) || llvm::isa<llvm::BitCastOperator>(u) || llvm::isa<llvm::SelectInst>(u) ||
          llvm::isa<llvm::PHINode>(u) || llvm::isa<llvm::FreezeInst>(u)) {
        if (seen.size() < kMaxVisited && seen.insert(u).second) {
          work.push_back(u);
        }
      }
    }
  }
  return false;
}

bool is_strictly_bool01(llvm::Value* v, const llvm::Instruction* use_inst, const llvm::DominatorTree& dt,
                        const TruncNuwMap& trunc_nuw_by_src, unsigned depth = 6) {
  if (!v || depth == 0) return false;
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(v->getType());
  if (!ity) return false;
  const unsigned bw = ity->getBitWidth();
  if (bw == 0 || bw > 64) return false;
  if (bw == 1) return true;
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return ci->isZero() || ci->isOne();
  }
  if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    if (ze->getSrcTy()->isIntegerTy(1)) return true;
    return is_strictly_bool01(ze->getOperand(0), use_inst, dt, trunc_nuw_by_src, depth - 1);
  }
  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    return is_strictly_bool01(sel->getTrueValue(), use_inst, dt, trunc_nuw_by_src, depth - 1) &&
           is_strictly_bool01(sel->getFalseValue(), use_inst, dt, trunc_nuw_by_src, depth - 1);
  }
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    const unsigned opc = bo->getOpcode();
    llvm::Value* op0 = bo->getOperand(0);
    llvm::Value* op1 = bo->getOperand(1);
    if (opc == llvm::Instruction::And) {
      if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && (c1->isZero() || c1->isOne())) return true;
      if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && (c0->isZero() || c0->isOne())) return true;
      return is_strictly_bool01(op0, use_inst, dt, trunc_nuw_by_src, depth - 1) ||
             is_strictly_bool01(op1, use_inst, dt, trunc_nuw_by_src, depth - 1);
    }
    if (opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
      return is_strictly_bool01(op0, use_inst, dt, trunc_nuw_by_src, depth - 1) &&
             is_strictly_bool01(op1, use_inst, dt, trunc_nuw_by_src, depth - 1);
    }
    if (opc == llvm::Instruction::LShr && (bw == 32 || bw == 64)) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op1); ci && ci->getValue() == (bw - 1)) return true;
    }
  }
  return find_dominating_ub_guarded_trunc_nuw(v, use_inst, dt, trunc_nuw_by_src) != nullptr;
}

std::optional<CondSpec> cond_for_bool01(llvm::Value* b_var, const llvm::Instruction* use_inst,
                                        const llvm::DominatorTree& dt, const TruncNuwMap& trunc_nuw_by_src) {
  if (!b_var) return std::nullopt;
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(b_var->getType());
  if (!ity) return std::nullopt;
  const unsigned bw = ity->getBitWidth();
  if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(b_var);
      ze && ze->getSrcTy()->isIntegerTy(1) && dominates_use(ze->getOperand(0), use_inst, dt)) {
    return CondSpec{CondSpec::Kind::ExistingI1, ze->getOperand(0)};
  }
  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(b_var); sel && sel->getCondition()->getType()->isIntegerTy(1)) {
    auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
    auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
    if (ct && cf && ct->isOne() && cf->isZero() && dominates_use(sel->getCondition(), use_inst, dt)) {
      return CondSpec{CondSpec::Kind::ExistingI1, sel->getCondition()};
    }
  }
  if (auto* dtr = find_dominating_trunc_nuw(b_var, use_inst, dt, trunc_nuw_by_src)) {
    return CondSpec{CondSpec::Kind::ExistingI1, dtr};
  }
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(b_var)) {
    const unsigned opc = bo->getOpcode();
    llvm::Value* op0 = bo->getOperand(0);
    llvm::Value* op1 = bo->getOperand(1);
    if (opc == llvm::Instruction::LShr && (bw == 32 || bw == 64)) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op1);
          ci && ci->getValue() == (bw - 1) && dominates_use(op0, use_inst, dt)) {
        return CondSpec{CondSpec::Kind::SignBitIcmp, op0};
      }
    } else if (opc == llvm::Instruction::And) {
      if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->isOne() && dominates_use(op0, use_inst, dt)) {
        return CondSpec{CondSpec::Kind::LowBitTrunc, op0};
      }
      if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->isOne() && dominates_use(op1, use_inst, dt)) {
        return CondSpec{CondSpec::Kind::LowBitTrunc, op1};
      }
    }
  }
  if (dominates_use(b_var, use_inst, dt)) {
    return CondSpec{CondSpec::Kind::NonZeroIcmp, b_var};
  }
  return std::nullopt;
}

bool is_rewritable_as1_mem_user(llvm::Instruction* u, llvm::Value* old_ptr) {
  if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(u)) {
    return ld->getPointerOperand() == old_ptr;
  }
  if (auto* st = llvm::dyn_cast<llvm::StoreInst>(u)) {
    return st->getPointerOperand() == old_ptr && st->getValueOperand() != old_ptr;
  }
  if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(u)) {
    return rmw->getPointerOperand() == old_ptr && rmw->getValOperand() != old_ptr;
  }
  if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(u)) {
    return cx->getPointerOperand() == old_ptr && cx->getCompareOperand() != old_ptr &&
           cx->getNewValOperand() != old_ptr;
  }
  if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
    return msi->getRawDest() == old_ptr && msi->getLength() != old_ptr && msi->getValue() != old_ptr;
  }
  if (llvm::isa<llvm::MemCpyInst>(u) || llvm::isa<llvm::MemMoveInst>(u)) {
    const auto* mti = llvm::cast<llvm::MemTransferInst>(u);
    return (mti->getRawDest() == old_ptr || mti->getRawSource() == old_ptr) && mti->getLength() != old_ptr;
  }
  return false;
}

bool clone_as1_mem_user_with_ptr(llvm::Instruction* u, llvm::Value* old_ptr, llvm::Value* new_ptr) {
  llvm::IRBuilder<> B(u);
  if (llvm::isa<llvm::LoadInst>(u) || llvm::isa<llvm::StoreInst>(u)) {
    return clone_mem_inst_with_ptr(u, new_ptr, B);
  }
  if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(u)) {
    auto* nrmw = B.CreateAtomicRMW(rmw->getOperation(), new_ptr, rmw->getValOperand(), rmw->getAlign(),
                                   rmw->getOrdering(), rmw->getSyncScopeID());
    nrmw->setVolatile(rmw->isVolatile());
    nrmw->copyMetadata(*rmw);
    rmw->replaceAllUsesWith(nrmw);
    return true;
  }
  if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(u)) {
    auto* ncx = B.CreateAtomicCmpXchg(new_ptr, cx->getCompareOperand(), cx->getNewValOperand(), cx->getAlign(),
                                      cx->getSuccessOrdering(), cx->getFailureOrdering(), cx->getSyncScopeID());
    ncx->setVolatile(cx->isVolatile());
    ncx->setWeak(cx->isWeak());
    ncx->copyMetadata(*cx);
    cx->replaceAllUsesWith(ncx);
    return true;
  }
  if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
    auto* nms = B.CreateMemSet(new_ptr, msi->getValue(), msi->getLength(), msi->getDestAlign(), msi->isVolatile());
    nms->copyMetadata(*msi);
    return true;
  }
  if (auto* mcpi = llvm::dyn_cast<llvm::MemCpyInst>(u)) {
    llvm::Value* dst = (mcpi->getRawDest() == old_ptr) ? new_ptr : mcpi->getRawDest();
    llvm::Value* src = (mcpi->getRawSource() == old_ptr) ? new_ptr : mcpi->getRawSource();
    auto* nm =
        B.CreateMemCpy(dst, mcpi->getDestAlign(), src, mcpi->getSourceAlign(), mcpi->getLength(), mcpi->isVolatile());
    nm->copyMetadata(*mcpi);
    return true;
  }
  if (auto* mmvi = llvm::dyn_cast<llvm::MemMoveInst>(u)) {
    llvm::Value* dst = (mmvi->getRawDest() == old_ptr) ? new_ptr : mmvi->getRawDest();
    llvm::Value* src = (mmvi->getRawSource() == old_ptr) ? new_ptr : mmvi->getRawSource();
    auto* nm =
        B.CreateMemMove(dst, mmvi->getDestAlign(), src, mmvi->getSourceAlign(), mmvi->getLength(), mmvi->isVolatile());
    nm->copyMetadata(*mmvi);
    return true;
  }
  return false;
}

llvm::Value* emit_frame_select_ptr(llvm::IRBuilder<>& B, llvm::AllocaInst* frame_alloca, unsigned idx_bits,
                                   llvm::Value* cond_i1, uint64_t off_t, uint64_t off_f) {
  llvm::LLVMContext& ctx = frame_alloca->getContext();
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto* idx_ty = llvm::Type::getIntNTy(ctx, idx_bits);
  if (off_t == off_f || !cond_i1) {
    return B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(idx_ty, off_t));
  }
  llvm::Value* gt = B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(idx_ty, off_t));
  llvm::Value* gf = B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(idx_ty, off_f));
  return B.CreateSelect(cond_i1, gt, gf);
}

struct DynGepInfo {
  llvm::Value* dyn_idx = nullptr;
  uint64_t scale = 1;
  llvm::APInt const_off;
};

std::optional<DynGepInfo> extract_single_dyn_gep_from_alloca(llvm::GetElementPtrInst* gep,
                                                             llvm::AllocaInst* frame_alloca, const llvm::DataLayout& dl,
                                                             unsigned idx_bits) {
  if (!gep || !frame_alloca || idx_bits == 0 || idx_bits > 64) return std::nullopt;
  if (gep->getAddressSpace() != frame_alloca->getAddressSpace()) return std::nullopt;

  llvm::APInt const_off(idx_bits, 0);
  llvm::Value* dyn_idx = nullptr;
  uint64_t dyn_scale = 1;
  for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
    llvm::Value* idx = gti.getOperand();
    if (gti.isStruct()) {
      auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx);
      llvm::StructType* st = gti.getStructTypeOrNull();
      if (!ci || !st || ci->getValue().getActiveBits() > 64 || ci->getZExtValue() >= st->getNumElements()) {
        return std::nullopt;
      }
      const uint64_t elem_off = dl.getStructLayout(st)->getElementOffset(static_cast<unsigned>(ci->getZExtValue()));
      if (idx_bits < 64 && elem_off >= (uint64_t{1} << idx_bits)) return std::nullopt;
      const_off += llvm::APInt(idx_bits, elem_off);
    } else {
      llvm::Type* ety = gti.getIndexedType();
      if (!ety || !ety->isSized()) return std::nullopt;
      const llvm::TypeSize tsz = dl.getTypeAllocSize(ety);
      if (tsz.isScalable()) return std::nullopt;
      const uint64_t elem_sz = tsz.getFixedValue();
      if (elem_sz == 0) continue;
      if (idx_bits < 64 && elem_sz >= (uint64_t{1} << idx_bits)) return std::nullopt;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
        const_off += ci->getValue().sextOrTrunc(idx_bits) * llvm::APInt(idx_bits, elem_sz);
      } else {
        auto* ity = llvm::dyn_cast<llvm::IntegerType>(idx->getType());
        if (!ity || ity->getBitWidth() == 0 || ity->getBitWidth() > 64) return std::nullopt;
        if (dyn_idx) return std::nullopt;
        dyn_idx = idx;
        dyn_scale = elem_sz;
      }
    }
  }
  if (!dyn_idx) return std::nullopt;

  auto base_off = peel_const_geps_to_alloca(gep->getPointerOperand(), frame_alloca, dl, idx_bits);
  if (!base_off) return std::nullopt;
  return DynGepInfo{dyn_idx, dyn_scale, *base_off + const_off};
}

uint32_t fold_aligned_frame_base_ands(llvm::Function& fn, llvm::AllocaInst* frame_alloca, const llvm::DataLayout& dl,
                                      uint32_t ptr_bits, const llvm::DominatorTree& dt,
                                      const std::function<llvm::Value*()>& get_frame_base_int) {
  if (!frame_alloca || !frame_alloca->isStaticAlloca() || frame_alloca->getAlign() < llvm::Align(16)) return 0;
  llvm::Type* iptr_ty = llvm::Type::getIntNTy(fn.getContext(), ptr_bits);

  std::vector<llvm::BinaryOperator*> cands;
  for (auto& BB : fn) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          bo && bo->getOpcode() == llvm::Instruction::And && bo->getType()->isIntegerTy(ptr_bits)) {
        cands.push_back(bo);
      }
    }
  }

  uint32_t folded = 0;
  for (llvm::BinaryOperator* bo : cands) {
    llvm::Value* src_op = nullptr;
    const llvm::ConstantInt* cm = nullptr;
    if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && (~c1->getValue()) == 15) {
      src_op = bo->getOperand(0);
      cm = c1;
    } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && (~c0->getValue()) == 15) {
      src_op = bo->getOperand(1);
      cm = c0;
    }
    if (!src_op || !cm) continue;

    auto off_ap = resolve_const_offset_from_alloca(src_op, frame_alloca, dl, ptr_bits);
    if (!off_ap) continue;

    const llvm::APInt aligned_off = *off_ap & cm->getValue();
    llvm::Value* base_v = get_frame_base_int();
    if (!dominates_use(base_v, bo, dt)) continue;

    llvm::IRBuilder<> B(bo);
    llvm::Value* repl =
        aligned_off.isZero() ? base_v : B.CreateAdd(base_v, llvm::ConstantInt::get(iptr_ty, aligned_off));
    bo->replaceAllUsesWith(repl);
    bo->eraseFromParent();
    ++folded;
  }
  return folded;
}

uint32_t rewrite_guarded_stack_va_inttoptrs(llvm::Function& fn, llvm::AllocaInst* frame_alloca, Arch arch,
                                            VA fn_frame_lo, VA fn_frame_hi, uint64_t frame_sz,
                                            const llvm::DataLayout& dl, uint32_t ptr_bits,
                                            const llvm::DominatorTree& dt, const TruncNuwMap& trunc_nuw_by_src) {
  if (!frame_alloca || frame_alloca->getAddressSpace() != ir::kLocalAS || fn_frame_hi <= fn_frame_lo || frame_sz == 0) {
    return 0;
  }
  const unsigned idx_bits = dl.getIndexSizeInBits(frame_alloca->getAddressSpace());
  if (idx_bits == 0 || idx_bits > 64) return 0;
  const uint64_t max_signed_off = uint64_t{1} << (idx_bits - 1);
  frame_sz = std::min(frame_sz, max_signed_off);

  auto arm_to_frame_off = [&](llvm::Value* arm, const llvm::APInt& delta) -> std::optional<uint64_t> {
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(arm)) {
      if (ci->getBitWidth() != ptr_bits) return std::nullopt;
      const VA va = ir::mask_va((ci->getValue() + delta).getZExtValue(), arch);
      if (va >= fn_frame_lo && va < fn_frame_hi) {
        const uint64_t off = va - fn_frame_lo;
        if (off < frame_sz) return off;
      }
      return std::nullopt;
    }
    if (auto base_off = resolve_const_offset_from_alloca(arm, frame_alloca, dl, ptr_bits)) {
      const uint64_t off = (*base_off + delta).getZExtValue();
      if (off < frame_sz) return off;
    }
    return std::nullopt;
  };

  struct GuardedPlan {
    CondSpec cond;
    uint64_t off_t = 0;
    uint64_t off_f = 0;
  };

  auto match_guarded_inttoptr = [&](llvm::IntToPtrInst* itp) -> std::optional<GuardedPlan> {
    llvm::Value* src = itp->getOperand(0);
    if (!src->getType()->isIntegerTy(ptr_bits)) return std::nullopt;
    const llvm::APInt zero_delta(ptr_bits, 0);

    // Pattern (A1): `select i1 %c, A, B` where each arm is a literal VA in [fn_frame_lo, fn_frame_hi)
    // or a pure constant offset from `ptrtoint(%frame_alloca)`.
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(src); sel && sel->getCondition()->getType()->isIntegerTy(1)) {
      if (dominates_use(sel->getCondition(), itp, dt)) {
        auto oa = arm_to_frame_off(sel->getTrueValue(), zero_delta);
        auto ob = arm_to_frame_off(sel->getFalseValue(), zero_delta);
        if (oa && ob) {
          return GuardedPlan{CondSpec{CondSpec::Kind::ExistingI1, sel->getCondition()}, *oa, *ob};
        }
      }
    }

    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(src)) {
      const unsigned opc = bo->getOpcode();
      llvm::Value* op0 = bo->getOperand(0);
      llvm::Value* op1 = bo->getOperand(1);

      // Pattern (A2): `add (select i1 %c, A, B), C3` or `sub (select i1 %c, A, B), C3`.
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub) {
        llvm::SelectInst* sel = nullptr;
        llvm::APInt delta(ptr_bits, 0);
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1)) {
          sel = llvm::dyn_cast<llvm::SelectInst>(op0);
          delta = (opc == llvm::Instruction::Sub) ? -c1->getValue() : c1->getValue();
        } else if (opc == llvm::Instruction::Add) {
          if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
            sel = llvm::dyn_cast<llvm::SelectInst>(op1);
            delta = c0->getValue();
          }
        }
        if (sel && sel->getCondition()->getType()->isIntegerTy(1) && dominates_use(sel->getCondition(), itp, dt)) {
          auto oa = arm_to_frame_off(sel->getTrueValue(), delta);
          auto ob = arm_to_frame_off(sel->getFalseValue(), delta);
          if (oa && ob) {
            return GuardedPlan{CondSpec{CondSpec::Kind::ExistingI1, sel->getCondition()}, *oa, *ob};
          }
        }
      }

      // Pattern (B): `add (mul %bool01, (%base + C1)), LIT_STACK_VA`.
      if (opc == llvm::Instruction::Add) {
        const llvm::ConstantInt* lit_ci = nullptr;
        llvm::BinaryOperator* mul_bo = nullptr;
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1)) {
          lit_ci = c1;
          mul_bo = llvm::dyn_cast<llvm::BinaryOperator>(op0);
        } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0)) {
          lit_ci = c0;
          mul_bo = llvm::dyn_cast<llvm::BinaryOperator>(op1);
        }
        if (lit_ci && mul_bo && mul_bo->getOpcode() == llvm::Instruction::Mul) {
          const VA lit_va = ir::mask_va(lit_ci->getZExtValue(), arch);
          if (lit_va >= fn_frame_lo && lit_va < fn_frame_hi) {
            const uint64_t off_if_0 = lit_va - fn_frame_lo;
            if (off_if_0 < frame_sz) {
              auto try_mux = [&](llvm::Value* b_cand, llvm::Value* d_cand) -> std::optional<GuardedPlan> {
                if (!is_strictly_bool01(b_cand, itp, dt, trunc_nuw_by_src)) return std::nullopt;
                auto c1_ap = resolve_const_offset_from_alloca(d_cand, frame_alloca, dl, ptr_bits);
                if (!c1_ap) return std::nullopt;
                const uint64_t off_if_1 = (*c1_ap + lit_ci->getValue()).getZExtValue();
                if (off_if_1 >= frame_sz) return std::nullopt;
                if (auto* b_ci = llvm::dyn_cast<llvm::ConstantInt>(b_cand)) {
                  const uint64_t fixed_off = b_ci->isZero() ? off_if_0 : off_if_1;
                  return GuardedPlan{CondSpec{CondSpec::Kind::ExistingI1, nullptr}, fixed_off, fixed_off};
                }
                auto cspec = cond_for_bool01(b_cand, itp, dt, trunc_nuw_by_src);
                if (!cspec) return std::nullopt;
                return GuardedPlan{*cspec, off_if_1, off_if_0};
              };
              if (auto plan = try_mux(mul_bo->getOperand(0), mul_bo->getOperand(1))) return plan;
              if (auto plan = try_mux(mul_bo->getOperand(1), mul_bo->getOperand(0))) return plan;
            }
          }
        }
      }
    }
    return std::nullopt;
  };

  std::vector<llvm::IntToPtrInst*> itps;
  for (auto& BB : fn) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(&I)) {
        const unsigned as = itp->getAddressSpace();
        if ((as == ir::kLocalAS || as == kTargetAS) && dl.getPointerSizeInBits(as) == ptr_bits) {
          itps.push_back(itp);
        }
      }
    }
  }

  uint32_t rewritten = 0;
  for (llvm::IntToPtrInst* itp : itps) {
    if (itp->use_empty()) continue;
    auto plan = match_guarded_inttoptr(itp);
    if (!plan) continue;

    if (itp->getAddressSpace() == ir::kLocalAS) {
      llvm::IRBuilder<> B(itp);
      llvm::Value* cond_i1 = (plan->off_t == plan->off_f) ? nullptr : materialize_cond_i1(plan->cond, B);
      llvm::Value* sel_ptr = emit_frame_select_ptr(B, frame_alloca, idx_bits, cond_i1, plan->off_t, plan->off_f);
      itp->replaceAllUsesWith(sel_ptr);
      itp->eraseFromParent();
      ++rewritten;
    } else if (itp->getAddressSpace() == kTargetAS) {
      llvm::SmallPtrSet<llvm::Instruction*, 4> seen_users;
      llvm::SmallVector<llvm::Instruction*, 4> mem_users;
      for (llvm::User* u : itp->users()) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
          if (is_rewritable_as1_mem_user(ui, itp) && seen_users.insert(ui).second) {
            mem_users.push_back(ui);
          }
        }
      }
      if (mem_users.empty()) continue;

      llvm::IRBuilder<> B(itp);
      llvm::Value* cond_i1 = (plan->off_t == plan->off_f) ? nullptr : materialize_cond_i1(plan->cond, B);
      llvm::Value* sel_ptr = emit_frame_select_ptr(B, frame_alloca, idx_bits, cond_i1, plan->off_t, plan->off_f);
      for (llvm::Instruction* mu : mem_users) {
        if (clone_as1_mem_user_with_ptr(mu, itp, sel_ptr)) {
          mu->eraseFromParent();
          ++rewritten;
        }
      }
      if (itp->use_empty()) {
        itp->eraseFromParent();
      }
    }
  }
  return rewritten;
}

uint32_t pushdown_dynamic_frame_geps(llvm::Function& fn, llvm::AllocaInst* frame_alloca, uint64_t gep_bound,
                                     const llvm::DataLayout& dl, const llvm::DominatorTree& dt,
                                     const TruncNuwMap& trunc_nuw_by_src) {
  if (!frame_alloca || gep_bound == 0) return 0;
  const unsigned idx_bits = dl.getIndexSizeInBits(frame_alloca->getAddressSpace());
  if (idx_bits == 0 || idx_bits > 64) return 0;

  struct GepRewrite {
    llvm::GetElementPtrInst* gep = nullptr;
    TwoValAp tv;
    llvm::APInt base_const_off;
    uint64_t scale = 1;
  };

  std::vector<GepRewrite> chained_rewrites;
  std::vector<GepRewrite> direct_rewrites;

  auto has_gep_user = [](const llvm::GetElementPtrInst* g) -> bool {
    for (const llvm::User* u : g->users()) {
      if (llvm::isa<llvm::GetElementPtrInst>(u)) return true;
    }
    return false;
  };

  for (auto& BB : fn) {
    if (!dt.isReachableFromEntry(&BB)) continue;
    for (auto& I : BB) {
      auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I);
      if (!gep || gep->use_empty() || gep->getAddressSpace() != frame_alloca->getAddressSpace()) continue;

      if (auto info = extract_single_dyn_gep_from_alloca(gep, frame_alloca, dl, idx_bits)) {
        const bool direct_excl = !has_gep_user(gep);
        if (auto tv = recognize_two_val_ap(info->dyn_idx, gep, dt, trunc_nuw_by_src, /*depth=*/8, direct_excl)) {
          direct_rewrites.push_back(GepRewrite{gep, std::move(*tv), info->const_off, info->scale});
        }
      } else if (auto c2 = extract_const_gep_offset(llvm::cast<llvm::GEPOperator>(gep), dl, idx_bits)) {
        llvm::Value* cur_p = gep->getPointerOperand();
        llvm::APInt chain_off = *c2;
        bool ptr_chain_excl = !has_gep_user(gep);
        unsigned peel_depth = 0;
        while (peel_depth++ < 8) {
          if (auto* prev_gep = llvm::dyn_cast<llvm::GetElementPtrInst>(cur_p)) {
            if (auto prev_c = extract_const_gep_offset(llvm::cast<llvm::GEPOperator>(prev_gep), dl, idx_bits)) {
              ptr_chain_excl = ptr_chain_excl && prev_gep->hasOneUse() && prev_gep->getParent() == gep->getParent();
              chain_off += *prev_c;
              cur_p = prev_gep->getPointerOperand();
              continue;
            }
          }
          break;
        }
        if (auto* base_dyn_gep = llvm::dyn_cast<llvm::GetElementPtrInst>(cur_p)) {
          if (auto info = extract_single_dyn_gep_from_alloca(base_dyn_gep, frame_alloca, dl, idx_bits)) {
            ptr_chain_excl =
                ptr_chain_excl && base_dyn_gep->hasOneUse() && base_dyn_gep->getParent() == gep->getParent();
            if (auto tv = recognize_two_val_ap(info->dyn_idx, gep, dt, trunc_nuw_by_src, /*depth=*/8, ptr_chain_excl)) {
              chained_rewrites.push_back(GepRewrite{gep, std::move(*tv), info->const_off + chain_off, info->scale});
            }
          }
        }
      }
    }
  }

  uint32_t rewritten = 0;
  auto apply_rewrite = [&](const GepRewrite& rw) {
    if (rw.gep->use_empty()) {
      rw.gep->eraseFromParent();
      return;
    }
    auto mat = materialize_two_val_offset(rw.tv, rw.base_const_off, rw.scale, gep_bound, idx_bits, rw.gep, dt);
    if (!mat) return;
    llvm::IRBuilder<> B(rw.gep);
    llvm::Value* sel_ptr = emit_frame_select_ptr(B, frame_alloca, idx_bits, mat->cond_i1, mat->val_t, mat->val_f);
    rw.gep->replaceAllUsesWith(sel_ptr);
    rw.gep->eraseFromParent();
    ++rewritten;
  };

  for (auto it = chained_rewrites.rbegin(); it != chained_rewrites.rend(); ++it) {
    apply_rewrite(*it);
  }
  for (const GepRewrite& rw : direct_rewrites) {
    apply_rewrite(rw);
  }
  return rewritten;
}

}  // namespace

uint32_t localize_stack_frame(llvm::Module& mod, Arch arch) {
  struct LocalFrameMeta {
    VA stack_base = 0;
    VA stack_top = 0;
    VA frame_lo = 0;
    VA frame_hi = 0;
    std::string alloca_name;
  };

  auto get_u64 = [](const llvm::MDOperand& op, uint64_t& out) -> bool {
    if (auto* cam = llvm::dyn_cast_or_null<llvm::ConstantAsMetadata>(op.get())) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue()); ci && ci->getBitWidth() <= 64) {
        out = ci->getZExtValue();
        return true;
      }
    }
    return false;
  };

  auto parse_meta = [&](const llvm::MDNode* md, LocalFrameMeta& out) -> bool {
    if (!md || md->getNumOperands() < 5) return false;
    if (!get_u64(md->getOperand(0), out.stack_base) || !get_u64(md->getOperand(1), out.stack_top) ||
        !get_u64(md->getOperand(2), out.frame_lo) || !get_u64(md->getOperand(3), out.frame_hi)) {
      return false;
    }
    auto* name_mds = llvm::dyn_cast_or_null<llvm::MDString>(md->getOperand(4).get());
    if (!name_mds || out.stack_base >= out.stack_top) return false;
    out.alloca_name = name_mds->getString().str();
    return true;
  };

  llvm::LLVMContext& ctx = mod.getContext();
  const unsigned md_kind = ctx.getMDKindID(intrinsics::kMdLocalFrame);
  auto* nmd = mod.getNamedMetadata(intrinsics::kMdLocalFrame);
  std::optional<LocalFrameMeta> mod_meta;
  if (nmd && nmd->getNumOperands() > 0) {
    LocalFrameMeta parsed;
    if (parse_meta(nmd->getOperand(0), parsed)) {
      mod_meta = std::move(parsed);
    }
  }

  size_t defined_fn_count = 0;
  for (const llvm::Function& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;
    ++defined_fn_count;
  }
  if (defined_fn_count == 0) return 0;

  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* ptr0_ty = llvm::PointerType::get(ctx, ir::kLocalAS);

  auto make_md_node = [&](VA sb, VA st, VA lo, VA hi, llvm::StringRef name) -> llvm::MDNode* {
    auto* c_sb = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, sb));
    auto* c_st = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, st));
    auto* c_lo = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, lo));
    auto* c_hi = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, hi));
    auto* s_nm = llvm::MDString::get(ctx, name);
    return llvm::MDNode::get(ctx, {c_sb, c_st, c_lo, c_hi, s_nm});
  };

  const llvm::DataLayout& dl = mod.getDataLayout();
  uint32_t changes = 0;

  for (llvm::Function& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;
    llvm::Function* fn = &F;

    LocalFrameMeta init_meta;
    bool had_fn_md = false;
    bool has_meta = false;
    if (const llvm::MDNode* fn_md = fn->getMetadata(md_kind); fn_md && parse_meta(fn_md, init_meta)) {
      had_fn_md = true;
      has_meta = true;
    } else if (mod_meta) {
      init_meta = *mod_meta;
      has_meta = true;
    }

    llvm::AllocaInst* frame_alloca = nullptr;
    if (has_meta) {
      do {
        const VA stack_base = init_meta.stack_base;
        const VA stack_top = init_meta.stack_top;
        VA fn_frame_lo = init_meta.frame_lo;
        VA fn_frame_hi = init_meta.frame_hi;
        std::string fn_alloca_name = init_meta.alloca_name;
        bool fn_md_updated = false;

        auto mark_md_updated = [&]() { fn_md_updated = true; };

        std::set<VA> live_stack_vas;
        VA max_end_va = 0;
        auto record_va_access = [&](VA va, uint64_t acc_sz) {
          live_stack_vas.insert(va);
          uint64_t end_va = (UINT64_MAX - va < acc_sz) ? UINT64_MAX : (va + acc_sz);
          if (end_va > max_end_va) max_end_va = end_va;
        };

        for (auto& BB : *fn) {
          for (auto& I : BB) {
            if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
              if (auto v = ir::extract_const_inttoptr_va(ld->getPointerOperand(), arch);
                  v && *v >= stack_base && *v < stack_top) {
                record_va_access(*v, dl.getTypeStoreSize(ld->getType()));
              }
            } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
              if (auto v = ir::extract_const_inttoptr_va(st->getPointerOperand(), arch);
                  v && *v >= stack_base && *v < stack_top) {
                record_va_access(*v, dl.getTypeStoreSize(st->getValueOperand()->getType()));
              }
            } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&I)) {
              if (auto v = ir::extract_const_inttoptr_va(msi->getRawDest(), arch);
                  v && *v >= stack_base && *v < stack_top) {
                uint64_t len = 1;
                if (auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
                    clen && clen->getValue().getActiveBits() <= 64 && clen->getZExtValue() <= 65536) {
                  len = std::max<uint64_t>(1, clen->getZExtValue());
                }
                record_va_access(*v, len);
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
              if (auto v = ir::extract_const_inttoptr_va(opv, arch)) {
                if (*v >= stack_base && *v < stack_top) {
                  record_va_access(*v, 1);
                }
              }
            }
          }
        }

        auto find_entry_alloca = [&](llvm::StringRef nm) -> llvm::AllocaInst* {
          if (nm.empty()) return nullptr;
          for (auto& I : fn->getEntryBlock()) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == nm) {
              return ai;
            }
          }
          return nullptr;
        };

        auto make_prov_opts = [&](llvm::AllocaInst* ai) -> ir::AllocaProvenanceOptions {
          ir::AllocaProvenanceOptions prov_opts;
          const uint64_t alloc_sz = get_alloca_byte_size(ai, dl);
          const uint64_t frame_span = (fn_frame_hi > fn_frame_lo) ? (fn_frame_hi - fn_frame_lo) : 0;
          const uint64_t stack_span = (stack_top > stack_base) ? (stack_top - stack_base) : 0;
          constexpr uint64_t kMaxBoundedOffsetCap = uint64_t{1} << 24;
          prov_opts.max_bounded_offset = std::min(std::max({alloc_sz, frame_span, stack_span}), kMaxBoundedOffsetCap);
          if (fn_frame_hi > fn_frame_lo && stack_top >= fn_frame_lo) {
            const uint64_t caller_off = stack_top - fn_frame_lo;
            if (caller_off <= static_cast<uint64_t>(INT64_MAX)) {
              prov_opts.caller_frame_min_offset = static_cast<int64_t>(caller_off);
            }
          }
          return prov_opts;
        };

        if (!fn_alloca_name.empty()) {
          frame_alloca = find_entry_alloca(fn_alloca_name);
        }
        if (!frame_alloca && live_stack_vas.empty()) {
          if (fn_alloca_name.empty()) {
            llvm::AllocaInst* live_stk = find_entry_alloca("karyo_cstack_frame");
            if (!live_stk) live_stk = find_entry_alloca("karyo_cstack");
            if (live_stk) {
              frame_alloca = live_stk;
            }
          }
          if (!frame_alloca) break;
        }

        if (!frame_alloca) {
          // Reuse a live stack arena alloca whenever one exists so stack accesses are never split
          // across two distinct allocas (if surviving stack VAs lie outside [fn_frame_lo, fn_frame_hi),
          // the grow block below expands the reused alloca cleanly in place).
          if (fn_alloca_name.empty() && fn_frame_hi > fn_frame_lo) {
            llvm::AllocaInst* live_stk = find_entry_alloca("karyo_cstack_frame");
            if (!live_stk) live_stk = find_entry_alloca("karyo_cstack");
            if (!live_stk) live_stk = find_entry_alloca("stack");
            if (live_stk) {
              frame_alloca = live_stk;
              fn_alloca_name = frame_alloca->getName().str();
              mark_md_updated();
            }
          }
          if (!frame_alloca) {
            llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().getFirstInsertionPt());
            fn_frame_lo = (*live_stack_vas.begin()) & ~0xFULL;
            VA min_hi = (std::max<VA>(*live_stack_vas.rbegin() + 64ULL, max_end_va) + 0xFULL) & ~0xFULL;
            fn_frame_hi = std::max<VA>(stack_top, min_hi);
            auto* frame_ty = llvm::ArrayType::get(i8_ty, fn_frame_hi - fn_frame_lo);
            frame_alloca = eb.CreateAlloca(frame_ty, nullptr, "karyo_local_frame");
            frame_alloca->setAlignment(llvm::Align(16));
            fn_alloca_name = frame_alloca->getName().str();
            mark_md_updated();
            ++changes;
          }
        }
        const uint64_t existing_alloc_bytes = get_alloca_byte_size(frame_alloca, dl);
        const uint64_t expected_frame_bytes = (fn_frame_hi > fn_frame_lo) ? (fn_frame_hi - fn_frame_lo) : 0;
        const bool need_va_grow =
            !live_stack_vas.empty() &&
            (fn_frame_hi <= fn_frame_lo || *live_stack_vas.begin() < fn_frame_lo || max_end_va > fn_frame_hi);
        const bool under_sized_alloca = expected_frame_bytes > 0 && existing_alloc_bytes < expected_frame_bytes;
        if ((!live_stack_vas.empty() || under_sized_alloca) && !frame_alloca->isStaticAlloca()) {
          break;
        }
        if (need_va_grow || under_sized_alloca) {
          // Grow an existing local frame alloca cleanly if post-optimization unfolded a wider stack offset
          // or the existing allocation is smaller than the tracked frame span.
          VA new_lo = fn_frame_lo;
          VA new_hi = std::max<VA>(fn_frame_hi, stack_top);
          if (!live_stack_vas.empty()) {
            const VA live_lo = (*live_stack_vas.begin()) & ~0xFULL;
            const VA min_hi = (std::max<VA>(*live_stack_vas.rbegin() + 64ULL, max_end_va) + 0xFULL) & ~0xFULL;
            new_lo = (fn_frame_hi > fn_frame_lo) ? std::min<VA>(fn_frame_lo, live_lo) : live_lo;
            new_hi = std::max<VA>({new_hi, min_hi});
          }
          if (new_hi <= new_lo) break;
          bool had_zero_memset = false;
          std::vector<llvm::Instruction*> dead_lifetimes;
          for (llvm::User* u : frame_alloca->users()) {
            if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
              if (auto* vc = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue()); vc && vc->isZero()) {
                had_zero_memset = true;
              }
            } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u)) {
              auto id = ii->getIntrinsicID();
              if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) {
                dead_lifetimes.push_back(ii);
              }
            }
          }
          for (llvm::Instruction* dl_inst : dead_lifetimes) {
            dl_inst->eraseFromParent();
          }
          llvm::IRBuilder<> eb(frame_alloca);
          auto* new_alloca =
              eb.CreateAlloca(llvm::ArrayType::get(i8_ty, new_hi - new_lo), nullptr, "karyo_local_frame");
          new_alloca->setAlignment(llvm::Align(16));

          // Place shifted GEP and zero-initialization after all entry static allocas so static allocas stay grouped.
          llvm::BasicBlock& entry_bb = fn->getEntryBlock();
          auto first_non_static = entry_bb.begin();
          while (first_non_static != entry_bb.end()) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&*first_non_static); ai && ai->isStaticAlloca()) {
              ++first_non_static;
            } else {
              break;
            }
          }
          llvm::Instruction* post_alloca_pt =
              (first_non_static != entry_bb.end()) ? &*first_non_static : entry_bb.getTerminator();
          llvm::IRBuilder<> sb(post_alloca_pt);
          const bool had_prior_span = fn_frame_hi > fn_frame_lo;
          llvm::Value* shifted =
              (had_prior_span && new_lo < fn_frame_lo)
                  ? sb.CreateInBoundsGEP(i8_ty, new_alloca, llvm::ConstantInt::get(i64_ty, fn_frame_lo - new_lo))
                  : static_cast<llvm::Value*>(new_alloca);
          frame_alloca->replaceAllUsesWith(shifted);
          if (had_zero_memset) {
            llvm::IRBuilder<> zb(post_alloca_pt);
            if (had_prior_span && new_lo < fn_frame_lo) {
              zb.CreateMemSet(new_alloca, llvm::ConstantInt::get(i8_ty, 0), fn_frame_lo - new_lo, llvm::Align(16));
            }
            const VA old_alloc_hi =
                (UINT64_MAX - fn_frame_lo < existing_alloc_bytes) ? UINT64_MAX : (fn_frame_lo + existing_alloc_bytes);
            const VA old_hi_covered = had_prior_span ? std::min<VA>(fn_frame_hi, old_alloc_hi) : new_lo;
            if (new_hi > old_hi_covered) {
              llvm::Value* upper_ptr =
                  (old_hi_covered > new_lo)
                      ? zb.CreateInBoundsGEP(i8_ty, new_alloca, llvm::ConstantInt::get(i64_ty, old_hi_covered - new_lo))
                      : static_cast<llvm::Value*>(new_alloca);
              zb.CreateMemSet(upper_ptr, llvm::ConstantInt::get(i8_ty, 0), new_hi - old_hi_covered, llvm::Align(1));
            }
          }
          new_alloca->takeName(frame_alloca);
          frame_alloca->eraseFromParent();
          frame_alloca = new_alloca;
          fn_frame_lo = new_lo;
          fn_frame_hi = new_hi;
          fn_alloca_name = frame_alloca->getName().str();
          mark_md_updated();
          ++changes;
        }

        llvm::BasicBlock& entry = fn->getEntryBlock();
        auto first_non_alloca_it = entry.begin();
        bool seen_frame_alloca = false;
        while (first_non_alloca_it != entry.end()) {
          if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&*first_non_alloca_it); ai && ai->isStaticAlloca()) {
            if (ai == frame_alloca) seen_frame_alloca = true;
            ++first_non_alloca_it;
          } else {
            break;
          }
        }
        llvm::Instruction* anchor_pt =
            (first_non_alloca_it != entry.end()) ? &*first_non_alloca_it : entry.getTerminator();
        if (frame_alloca->isStaticAlloca() && !seen_frame_alloca) {
          frame_alloca->moveBefore(anchor_pt);
        } else if (!frame_alloca->isStaticAlloca()) {
          anchor_pt = frame_alloca->getNextNode();
        }
        if (frame_alloca->isStaticAlloca() && frame_alloca->getAlign() < llvm::Align(16)) {
          frame_alloca->setAlignment(llvm::Align(16));
          ++changes;
        }

        llvm::Instruction* frame_base_inst = nullptr;
        for (llvm::User* u : frame_alloca->users()) {
          if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(u);
              pti && pti->getParent() == &entry && pti->getType() == iptr_ty) {
            frame_base_inst = pti;
            break;
          }
        }
        if (frame_base_inst && frame_base_inst != anchor_pt) {
          frame_base_inst->moveBefore(anchor_pt);
        }

        std::unordered_set<llvm::Instruction*> generated_frame_insts;
        if (frame_base_inst) generated_frame_insts.insert(frame_base_inst);

        auto get_frame_base_int = [&]() -> llvm::Value* {
          if (frame_base_inst) return frame_base_inst;
          llvm::IRBuilder<> eb(anchor_pt);
          frame_base_inst = llvm::cast<llvm::Instruction>(eb.CreatePtrToInt(frame_alloca, iptr_ty, "local_frame_base"));
          generated_frame_insts.insert(frame_base_inst);
          return frame_base_inst;
        };

        std::unordered_map<VA, llvm::Value*> stk_int_vals;
        auto get_stk_int = [&](VA sva) -> llvm::Value* {
          if (auto it = stk_int_vals.find(sva); it != stk_int_vals.end()) return it->second;
          llvm::Value* base_v = get_frame_base_int();
          llvm::IRBuilder<> eb(llvm::cast<llvm::Instruction>(base_v)->getNextNode());
          llvm::Value* val =
              (sva == fn_frame_lo) ? base_v : eb.CreateAdd(base_v, llvm::ConstantInt::get(iptr_ty, sva - fn_frame_lo));
          if (auto* inst = llvm::dyn_cast<llvm::Instruction>(val)) generated_frame_insts.insert(inst);
          stk_int_vals[sva] = val;
          return val;
        };

        auto rewrite_operand_if_stack_va = [&](llvm::Instruction& I, unsigned oi) {
          llvm::Value* opv = I.getOperand(oi);
          if (auto v = ir::extract_const_inttoptr_va(opv, arch); v && live_stack_vas.contains(*v)) {
            if (opv->getType() == ptr0_ty) {
              llvm::IRBuilder<> gb(anchor_pt);
              llvm::Value* gep =
                  gb.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, *v - fn_frame_lo));
              if (auto* inst = llvm::dyn_cast<llvm::Instruction>(gep)) generated_frame_insts.insert(inst);
              I.setOperand(oi, gep);
            } else {
              llvm::Value* sv = get_stk_int(*v);
              llvm::IRBuilder<> ib(llvm::cast<llvm::Instruction>(sv)->getNextNode());
              llvm::Value* ptr_v = ib.CreateIntToPtr(sv, opv->getType());
              if (auto* inst = llvm::dyn_cast<llvm::Instruction>(ptr_v)) generated_frame_insts.insert(inst);
              I.setOperand(oi, ptr_v);
            }
            ++changes;
          }
        };

        if (!live_stack_vas.empty()) {
          std::vector<llvm::Instruction*> to_erase;
          for (auto& BB : *fn) {
            for (auto& I : BB) {
              if (generated_frame_insts.contains(&I)) continue;
              // Rewrite direct ConstantExpr::IntToPtr loads/stores (in either addrspace(0) or addrspace(1))
              // into `addrspace(0)` GEPs on `frame_alloca`, rewriting any stored stack VA constant first.
              llvm::Value* mem_ptr = nullptr;
              if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
                mem_ptr = ld->getPointerOperand();
              } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
                mem_ptr = st->getPointerOperand();
              }
              if (mem_ptr) {
                if (auto v = ir::extract_const_inttoptr_va(mem_ptr, arch); v && live_stack_vas.contains(*v)) {
                  if (llvm::isa<llvm::StoreInst>(&I)) {
                    rewrite_operand_if_stack_va(I, 0);
                  }
                  llvm::IRBuilder<> B(&I);
                  llvm::Value* gep =
                      B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, *v - fn_frame_lo));
                  if (clone_mem_inst_with_ptr(&I, gep, B)) {
                    to_erase.push_back(&I);
                    ++changes;
                    continue;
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
                rewrite_operand_if_stack_va(I, oi);
              }
            }
          }
          for (llvm::Instruction* dead : to_erase) {
            dead->eraseFromParent();
          }
        }

        llvm::DominatorTree dt(*fn);
        const uint64_t alloc_sz = get_alloca_byte_size(frame_alloca, dl);
        const uint64_t meta_frame_sz = (fn_frame_hi > fn_frame_lo) ? (fn_frame_hi - fn_frame_lo) : 0;
        const uint64_t guarded_frame_sz = (meta_frame_sz > 0 && alloc_sz > 0) ? std::min(alloc_sz, meta_frame_sz) : 0;
        const uint64_t gep_bound = (meta_frame_sz > 0 && alloc_sz > 0) ? std::min(alloc_sz, meta_frame_sz) : alloc_sz;

        changes += fold_aligned_frame_base_ands(*fn, frame_alloca, dl, ptr_bits, dt, get_frame_base_int);
        {
          const TruncNuwMap trunc_nuw_by_src = collect_trunc_nuw_i1(*fn, dt);
          changes += rewrite_guarded_stack_va_inttoptrs(*fn, frame_alloca, arch, fn_frame_lo, fn_frame_hi,
                                                        guarded_frame_sz, dl, ptr_bits, dt, trunc_nuw_by_src);
        }
        changes += attach_provenance_alloca_accesses(*fn, frame_alloca, arch, make_prov_opts(frame_alloca));
        {
          const TruncNuwMap trunc_nuw_by_src = collect_trunc_nuw_i1(*fn, dt);
          changes += pushdown_dynamic_frame_geps(*fn, frame_alloca, gep_bound, dl, dt, trunc_nuw_by_src);
        }

        if (frame_alloca && fn_frame_hi > fn_frame_lo) {
          const std::string resolved_name = fn_alloca_name.empty() ? frame_alloca->getName().str() : fn_alloca_name;
          if (defined_fn_count > 1 || (had_fn_md && fn_md_updated)) {
            fn->setMetadata(md_kind, make_md_node(stack_base, stack_top, fn_frame_lo, fn_frame_hi, resolved_name));
          }
          if (defined_fn_count == 1 && fn_md_updated && nmd) {
            nmd->clearOperands();
            nmd->addOperand(make_md_node(stack_base, stack_top, fn_frame_lo, fn_frame_hi, resolved_name));
          }
        }
      } while (false);
    }

    // Metadata-free provenance localization & multi-alloca support (e.g., stripped `!karyo.local_frame`
    // or multiple inlined `%karyo_cstack` allocas in the entry block).
    llvm::SmallVector<llvm::AllocaInst*, 8> extra_allocas;
    for (llvm::Instruction& I : fn->getEntryBlock()) {
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I);
      if (!ai || ai == frame_alloca || ai->getAddressSpace() != ir::kLocalAS || !ai->isStaticAlloca()) continue;
      if (get_alloca_byte_size(ai, dl) == 0) continue;
      if (!alloca_has_provenance_escape(ai, dl)) continue;
      extra_allocas.push_back(ai);
    }
    if (!extra_allocas.empty()) {
      llvm::BasicBlock& entry = fn->getEntryBlock();
      auto first_non_static = entry.begin();
      while (first_non_static != entry.end()) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&*first_non_static); ai && ai->isStaticAlloca()) {
          ++first_non_static;
        } else {
          break;
        }
      }
      llvm::Instruction* anchor_pt = (first_non_static != entry.end()) ? &*first_non_static : entry.getTerminator();
      llvm::DominatorTree dt(*fn);

      for (llvm::AllocaInst* ai : extra_allocas) {
        const uint64_t alloc_sz = get_alloca_byte_size(ai, dl);
        llvm::Instruction* ai_insert_pt = ai->comesBefore(anchor_pt) ? anchor_pt : ai->getNextNode();
        llvm::Instruction* ai_base_inst = nullptr;
        auto get_base_int_for_ai = [&]() -> llvm::Value* {
          if (ai_base_inst) return ai_base_inst;
          for (llvm::User* u : ai->users()) {
            if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(u);
                pti && pti->getParent() == &entry && pti->getType() == iptr_ty) {
              ai_base_inst = pti;
              if (ai_base_inst != ai_insert_pt && !ai_base_inst->comesBefore(ai_insert_pt)) {
                ai_base_inst->moveBefore(ai_insert_pt);
              }
              return ai_base_inst;
            }
          }
          llvm::IRBuilder<> eb(ai_insert_pt);
          ai_base_inst = llvm::cast<llvm::Instruction>(eb.CreatePtrToInt(ai, iptr_ty, "local_frame_base"));
          return ai_base_inst;
        };

        changes += fold_aligned_frame_base_ands(*fn, ai, dl, ptr_bits, dt, get_base_int_for_ai);

        ir::AllocaProvenanceOptions prov_opts;
        constexpr uint64_t kMaxBoundedOffsetCap = uint64_t{1} << 24;
        prov_opts.max_bounded_offset = std::min(alloc_sz, kMaxBoundedOffsetCap);
        changes += attach_provenance_alloca_accesses(*fn, ai, arch, prov_opts);

        const TruncNuwMap trunc_nuw_by_src = collect_trunc_nuw_i1(*fn, dt);
        changes += pushdown_dynamic_frame_geps(*fn, ai, alloc_sz, dl, dt, trunc_nuw_by_src);
      }
    }
  }

  if (auto* clob_fn = mod.getFunction(intrinsics::kClobberRange); clob_fn && clob_fn->use_empty()) {
    clob_fn->eraseFromParent();
  }
  return changes;
}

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
          (void)__builtin_add_overflow(const_bytes, static_cast<int64_t>(elem_off), &const_bytes);
        } else {
          const uint64_t elem_sz = dl.getTypeAllocSize(gti.getIndexedType()).getFixedValue();
          if (elem_sz == 0) continue;
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
            const int64_t signed_idx = ci->getValue().sextOrTrunc(ptr_idx_bits).sextOrTrunc(64).getSExtValue();
            int64_t scaled = 0;
            (void)__builtin_mul_overflow(signed_idx, static_cast<int64_t>(elem_sz), &scaled);
            (void)__builtin_add_overflow(const_bytes, scaled, &const_bytes);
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
