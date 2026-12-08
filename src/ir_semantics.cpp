#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <climits>
#include <functional>
#include <queue>

namespace karyo::ir {

namespace {

std::optional<llvm::APInt> eval_binary_op_impl(unsigned opc, const llvm::APInt& a, const llvm::APInt& b,
                                               bool* saw_overshift, unsigned max_bits) {
  unsigned bw = a.getBitWidth();
  if (bw == 0 || (max_bits > 0 && bw > max_bits) || b.getBitWidth() != bw) return std::nullopt;
  switch (opc) {
    case llvm::Instruction::Add:
      return a + b;
    case llvm::Instruction::Sub:
      return a - b;
    case llvm::Instruction::Mul:
      return a * b;
    case llvm::Instruction::UDiv:
      if (!is_udiv_defined(b)) return std::nullopt;
      return a.udiv(b);
    case llvm::Instruction::SDiv:
      if (!is_sdiv_defined(a, b)) return std::nullopt;
      return a.sdiv(b);
    case llvm::Instruction::URem:
      if (!is_udiv_defined(b)) return std::nullopt;
      return a.urem(b);
    case llvm::Instruction::SRem:
      if (!is_sdiv_defined(a, b)) return std::nullopt;
      return a.srem(b);
    case llvm::Instruction::And:
      return a & b;
    case llvm::Instruction::Or:
      return a | b;
    case llvm::Instruction::Xor:
      return a ^ b;
    case llvm::Instruction::Shl:
      if (!is_shift_count_defined(b, bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.shl(b);
    case llvm::Instruction::LShr:
      if (!is_shift_count_defined(b, bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.lshr(b);
    case llvm::Instruction::AShr:
      if (!is_shift_count_defined(b, bw)) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      return a.ashr(b);
    default:
      return std::nullopt;
  }
}

std::optional<llvm::APInt> eval_cast_op_impl(unsigned opc, const llvm::APInt& src, unsigned dst_bits,
                                             unsigned max_bits) {
  unsigned src_bits = src.getBitWidth();
  if (src_bits == 0 || dst_bits == 0 || (max_bits > 0 && (src_bits > max_bits || dst_bits > max_bits))) {
    return std::nullopt;
  }
  switch (opc) {
    case llvm::Instruction::ZExt:
      if (dst_bits < src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.zext(dst_bits);
    case llvm::Instruction::SExt:
      if (dst_bits < src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.sext(dst_bits);
    case llvm::Instruction::Trunc:
      if (dst_bits > src_bits) return std::nullopt;
      return (dst_bits == src_bits) ? src : src.trunc(dst_bits);
    case llvm::Instruction::PtrToInt:
    case llvm::Instruction::IntToPtr:
      return src.zextOrTrunc(dst_bits);
    case llvm::Instruction::BitCast:
      if (dst_bits != src_bits) return std::nullopt;
      return src;
    default:
      return std::nullopt;
  }
}

bool flag_bool_is_poison_enabled(const llvm::IntrinsicInst& intr, unsigned arg_idx) {
  if (intr.arg_size() <= arg_idx) return false;
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(intr.getArgOperand(arg_idx))) {
    return ci->isOne();
  }
  return true;
}

}  // namespace

bool has_poison_flags_violated(const llvm::BinaryOperator& bo, const llvm::APInt& a, const llvm::APInt& b,
                               const llvm::APInt& res) {
  if (const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(&bo); pdo && pdo->isDisjoint()) {
    if ((a & b) != 0) return true;
  }
  const unsigned opc = bo.getOpcode();
  if (const auto* ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(&bo)) {
    bool ov = false;
    if (ob->hasNoUnsignedWrap()) {
      switch (opc) {
        case llvm::Instruction::Add:
          (void)a.uadd_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Sub:
          if (a.ult(b)) return true;
          break;
        case llvm::Instruction::Mul:
          (void)a.umul_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Shl:
          if (b.uge(a.getBitWidth())) return false;
          if (res.lshr(b) != a) return true;
          break;
        default:
          break;
      }
    }
    if (ob->hasNoSignedWrap()) {
      switch (opc) {
        case llvm::Instruction::Add:
          (void)a.sadd_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Sub:
          (void)a.ssub_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Mul:
          (void)a.smul_ov(b, ov);
          if (ov) return true;
          break;
        case llvm::Instruction::Shl:
          if (b.uge(a.getBitWidth())) return false;
          if (res.ashr(b) != a) return true;
          break;
        default:
          break;
      }
    }
  }
  if (const auto* peo = llvm::dyn_cast<llvm::PossiblyExactOperator>(&bo); peo && peo->isExact()) {
    switch (opc) {
      case llvm::Instruction::UDiv:
        if (b.isZero()) return false;
        if (!a.urem(b).isZero()) return true;
        break;
      case llvm::Instruction::SDiv:
        if (b.isZero()) return false;
        if (!a.srem(b).isZero()) return true;
        break;
      case llvm::Instruction::LShr:
      case llvm::Instruction::AShr:
        if (b.uge(a.getBitWidth())) return false;
        if (res.shl(b) != a) return true;
        break;
      default:
        break;
    }
  }
  return false;
}

bool has_cast_poison_flags(const llvm::CastInst& ci) {
  if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(&ci); nni && nni->hasNonNeg()) {
    return true;
  }
  if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(&ci)) {
    return trunc->hasNoUnsignedWrap() || trunc->hasNoSignedWrap();
  }
  return false;
}

std::optional<llvm::APInt> eval_binary_inst(const llvm::BinaryOperator& bo, const llvm::APInt& a, const llvm::APInt& b,
                                            bool* saw_overshift, unsigned max_bits) {
  auto res = eval_binary_op_impl(bo.getOpcode(), a, b, saw_overshift, max_bits);
  if (!res || has_poison_flags_violated(bo, a, b, *res)) return std::nullopt;
  return res;
}

std::optional<llvm::APInt> eval_cast_inst(const llvm::CastInst& ci, const llvm::APInt& src, unsigned dst_bits,
                                          unsigned max_bits) {
  if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(&ci); nni && nni->hasNonNeg()) {
    if (src.isNegative()) return std::nullopt;
  }
  auto res = eval_cast_op_impl(ci.getOpcode(), src, dst_bits, max_bits);
  if (!res) return std::nullopt;
  if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(&ci)) {
    unsigned src_bits = src.getBitWidth();
    if (trunc->hasNoUnsignedWrap() && res->zext(src_bits) != src) return std::nullopt;
    if (trunc->hasNoSignedWrap() && res->sext(src_bits) != src) return std::nullopt;
  }
  return res;
}

bool eval_icmp_op(llvm::CmpInst::Predicate pred, const llvm::APInt& a, const llvm::APInt& b) {
  return llvm::ICmpInst::compare(a, b, pred);
}

std::optional<llvm::APInt> eval_overflow_extract(const llvm::ExtractValueInst& ev, const llvm::APInt& a,
                                                 const llvm::APInt& b) {
  if (ev.getNumIndices() != 1 || a.getBitWidth() != b.getBitWidth() || a.getBitWidth() == 0) {
    return std::nullopt;
  }
  unsigned idx = ev.getIndices()[0];
  if (idx > 1) return std::nullopt;
  const auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev.getAggregateOperand());
  if (!intr || intr->arg_size() < 2) return std::nullopt;

  bool ovf = false;
  llvm::APInt r(a.getBitWidth(), 0);
  switch (intr->getIntrinsicID()) {
    case llvm::Intrinsic::uadd_with_overflow:
      r = a.uadd_ov(b, ovf);
      break;
    case llvm::Intrinsic::sadd_with_overflow:
      r = a.sadd_ov(b, ovf);
      break;
    case llvm::Intrinsic::usub_with_overflow:
      r = a.usub_ov(b, ovf);
      break;
    case llvm::Intrinsic::ssub_with_overflow:
      r = a.ssub_ov(b, ovf);
      break;
    case llvm::Intrinsic::umul_with_overflow:
      r = a.umul_ov(b, ovf);
      break;
    case llvm::Intrinsic::smul_with_overflow:
      r = a.smul_ov(b, ovf);
      break;
    default:
      return std::nullopt;
  }
  return (idx == 0) ? r : llvm::APInt(1, ovf ? 1 : 0);
}

std::optional<llvm::APInt> eval_scalar_intrinsic(const llvm::IntrinsicInst& intr, const llvm::APInt& a,
                                                 const llvm::APInt* b, const llvm::APInt* c) {
  const unsigned bw = a.getBitWidth();
  if (bw == 0) return std::nullopt;
  switch (intr.getIntrinsicID()) {
    case llvm::Intrinsic::ctpop:
      return llvm::APInt(bw, a.popcount());
    case llvm::Intrinsic::ctlz:
      if (a.isZero() && flag_bool_is_poison_enabled(intr, 1)) return std::nullopt;
      return llvm::APInt(bw, a.countl_zero());
    case llvm::Intrinsic::cttz:
      if (a.isZero() && flag_bool_is_poison_enabled(intr, 1)) return std::nullopt;
      return llvm::APInt(bw, a.countr_zero());
    case llvm::Intrinsic::bswap:
      if (bw % 16 != 0) return std::nullopt;
      return a.byteSwap();
    case llvm::Intrinsic::bitreverse:
      return a.reverseBits();
    case llvm::Intrinsic::smin:
      if (!b || b->getBitWidth() != bw) return std::nullopt;
      return a.slt(*b) ? a : *b;
    case llvm::Intrinsic::smax:
      if (!b || b->getBitWidth() != bw) return std::nullopt;
      return a.sgt(*b) ? a : *b;
    case llvm::Intrinsic::umin:
      if (!b || b->getBitWidth() != bw) return std::nullopt;
      return a.ult(*b) ? a : *b;
    case llvm::Intrinsic::umax:
      if (!b || b->getBitWidth() != bw) return std::nullopt;
      return a.ugt(*b) ? a : *b;
    case llvm::Intrinsic::abs:
      if (a.isMinSignedValue() && flag_bool_is_poison_enabled(intr, 1)) return std::nullopt;
      return a.isNegative() ? -a : a;
    case llvm::Intrinsic::fshl:
    case llvm::Intrinsic::fshr: {
      if (!b || !c || b->getBitWidth() != bw || c->getBitWidth() != bw) return std::nullopt;
      unsigned amt = static_cast<unsigned>(c->urem(llvm::APInt(bw, bw)).getZExtValue());
      llvm::APInt wide = (a.zext(2 * bw).shl(bw)) | b->zext(2 * bw);
      if (intr.getIntrinsicID() == llvm::Intrinsic::fshl) {
        return wide.shl(amt).extractBits(bw, bw);
      }
      return wide.lshr(amt).extractBits(bw, 0);
    }
    default:
      return std::nullopt;
  }
}

llvm::DenseSet<const llvm::Value*> collect_freeze_cone(const llvm::Function& F) {
  llvm::DenseSet<const llvm::Value*> cone;
  std::vector<const llvm::Value*> work;
  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(&I)) {
        if (const llvm::Value* op = fr->getOperand(0); cone.insert(op).second) {
          work.push_back(op);
        }
      }
    }
  }
  while (!work.empty()) {
    const llvm::Value* v = work.back();
    work.pop_back();
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      for (const llvm::Value* op : inst->operands()) {
        if (cone.insert(op).second) work.push_back(op);
      }
    }
  }
  return cone;
}

std::optional<VA> instruction_va(const llvm::Instruction& I) {
  const llvm::Module* mod = I.getModule();
  if (!mod) return std::nullopt;
  const unsigned kind = mod->getContext().getMDKindID(intrinsics::kMdVa);
  if (const auto* md = I.getMetadata(kind); md && md->getNumOperands() >= 1) {
    if (const auto* cam = llvm::dyn_cast<llvm::ConstantAsMetadata>(md->getOperand(0))) {
      if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue());
          ci && ci->getValue().getActiveBits() <= 64) {
        return ci->getZExtValue();
      }
    }
  }
  return std::nullopt;
}

std::optional<VA> block_entry_va(const llvm::BasicBlock& BB) {
  for (const auto& I : BB) {
    if (llvm::isa<llvm::PHINode>(&I)) continue;
    if (auto va = instruction_va(I)) return va;
  }
  return std::nullopt;
}

llvm::APInt gep_offset_apint(const llvm::DataLayout& dl, const llvm::Value* ptr) {
  return llvm::APInt(dl.getIndexTypeSizeInBits(ptr->getType()), 0);
}

std::optional<VA> extract_const_inttoptr_va(const llvm::Value* v, Arch arch) {
  if (const auto* ce = llvm::dyn_cast_or_null<llvm::ConstantExpr>(v);
      ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0));
        ci && ci->getValue().getActiveBits() <= 64) {
      return mask_va(ci->getZExtValue(), arch);
    }
  }
  return std::nullopt;
}

std::optional<VA> extract_const_target_va(const llvm::Value* ptr_val, const llvm::DataLayout& dl, Arch arch) {
  if (!ptr_val) return std::nullopt;
  if (auto va = extract_const_inttoptr_va(ptr_val, arch)) {
    return va;
  }
  if (const auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_val)) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0));
        ci && ci->getValue().getActiveBits() <= 64) {
      return mask_va(ci->getZExtValue(), arch);
    }
  }
  if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_val)) {
    if (auto base = extract_const_target_va(gep->getPointerOperand(), dl, arch)) {
      llvm::APInt ap_off = gep_offset_apint(dl, gep);
      if (gep->accumulateConstantOffset(dl, ap_off) && ap_off.isSignedIntN(64)) {
        return mask_va(*base + static_cast<uint64_t>(ap_off.getSExtValue()), arch);
      }
    }
  }
  return std::nullopt;
}

llvm::Value* unwrap_target_int_offset(llvm::Value* ptr_op, const llvm::DataLayout& dl, int64_t& extra_const) {
  extra_const = 0;
  while (auto* gep = llvm::dyn_cast_or_null<llvm::GEPOperator>(ptr_op)) {
    llvm::APInt ap = gep_offset_apint(dl, gep);
    if (!gep->accumulateConstantOffset(dl, ap) || !ap.isSignedIntN(64)) return nullptr;
    int64_t next_const = 0;
    if (__builtin_add_overflow(extra_const, ap.getSExtValue(), &next_const)) return nullptr;
    extra_const = next_const;
    ptr_op = gep->getPointerOperand();
  }
  if (auto* itp = llvm::dyn_cast_or_null<llvm::IntToPtrInst>(ptr_op)) return itp->getOperand(0);
  if (auto* ce = llvm::dyn_cast_or_null<llvm::ConstantExpr>(ptr_op)) {
    if (ce->getOpcode() == llvm::Instruction::IntToPtr) return ce->getOperand(0);
  }
  return nullptr;
}

llvm::Value* get_mem_ptr_if_as(llvm::Instruction* inst, unsigned addrspace, bool skip_volatile_atomic) {
  if (auto* ld = llvm::dyn_cast_or_null<llvm::LoadInst>(inst)) {
    if (ld->getPointerAddressSpace() != addrspace) return nullptr;
    if (skip_volatile_atomic && (ld->isVolatile() || ld->isAtomic())) return nullptr;
    return ld->getPointerOperand();
  }
  if (auto* st = llvm::dyn_cast_or_null<llvm::StoreInst>(inst)) {
    if (st->getPointerAddressSpace() != addrspace) return nullptr;
    if (skip_volatile_atomic && (st->isVolatile() || st->isAtomic())) return nullptr;
    return st->getPointerOperand();
  }
  return nullptr;
}

const llvm::DenseSet<const llvm::BasicBlock*>& CfgReachabilityCache::non_empty_reachable_bbs(
    const llvm::BasicBlock* start) {
  auto it = cache_.find(start);
  if (it != cache_.end()) return it->second;
  llvm::DenseSet<const llvm::BasicBlock*> reach;
  std::vector<const llvm::BasicBlock*> work;
  for (const llvm::BasicBlock* succ : llvm::successors(start)) {
    if (succ && reach.insert(succ).second) work.push_back(succ);
  }
  while (!work.empty()) {
    const llvm::BasicBlock* cur = work.back();
    work.pop_back();
    for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
      if (succ && reach.insert(succ).second) work.push_back(succ);
    }
  }
  return cache_.emplace(start, std::move(reach)).first->second;
}

bool CfgReachabilityCache::can_reach_inst(const llvm::Instruction* src, const llvm::Instruction* dst) {
  if (!src || !dst || !src->getParent() || !dst->getParent()) return false;
  const llvm::BasicBlock* sbb = src->getParent();
  const llvm::BasicBlock* dbb = dst->getParent();
  if (sbb == dbb && src->comesBefore(dst)) return true;
  return non_empty_reachable_bbs(sbb).contains(dbb);
}

llvm::ConstantRange compute_value_range_native(llvm::Value* v, const llvm::DataLayout& dl, unsigned depth,
                                               llvm::DenseSet<const llvm::Value*>* visiting) {
  if (!v || !v->getType()->isIntegerTy()) return llvm::ConstantRange::getFull(64);
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0) return llvm::ConstantRange::getFull(64);
  if (bw > 64) return llvm::ConstantRange::getFull(bw);
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return llvm::ConstantRange(ci->getValue());
  }

  llvm::DenseSet<const llvm::Value*> local_visiting;
  if (!visiting) visiting = &local_visiting;
  if (!visiting->insert(v).second) {
    return llvm::ConstantRange::getFull(bw);
  }
  struct VisitGuard {
    llvm::DenseSet<const llvm::Value*>* set;
    const llvm::Value* val;
    ~VisitGuard() { set->erase(val); }
  } guard{visiting, v};

  llvm::KnownBits kb = llvm::computeKnownBits(v, dl);
  llvm::ConstantRange base_r = llvm::ConstantRange::fromKnownBits(kb, /*isSigned=*/false);
  if (base_r.isEmptySet()) base_r = llvm::ConstantRange::getFull(bw);
  if (depth == 0) return base_r;

  llvm::ConstantRange rec_r = llvm::ConstantRange::getFull(bw);
  if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
    if (phi->getNumIncomingValues() > 0) {
      llvm::ConstantRange acc = llvm::ConstantRange::getEmpty(bw);
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        acc = acc.unionWith(compute_value_range_native(phi->getIncomingValue(i), dl, depth - 1, visiting));
        if (acc.isFullSet()) break;
      }
      if (!acc.isEmptySet()) rec_r = acc;
    }
  } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    llvm::ConstantRange rt = compute_value_range_native(sel->getTrueValue(), dl, depth - 1, visiting);
    llvm::ConstantRange rf = compute_value_range_native(sel->getFalseValue(), dl, depth - 1, visiting);
    if (!rt.isEmptySet() && !rf.isEmptySet()) {
      rec_r = rt.unionWith(rf);
    }
  } else if (auto* zext = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    if (zext->getSrcTy()->isIntegerTy() && zext->getSrcTy()->getIntegerBitWidth() < bw) {
      llvm::ConstantRange rs = compute_value_range_native(zext->getOperand(0), dl, depth - 1, visiting);
      if (!rs.isEmptySet()) rec_r = rs.zeroExtend(bw);
    }
  } else if (auto* sext = llvm::dyn_cast<llvm::SExtInst>(v)) {
    if (sext->getSrcTy()->isIntegerTy() && sext->getSrcTy()->getIntegerBitWidth() < bw) {
      llvm::ConstantRange rs = compute_value_range_native(sext->getOperand(0), dl, depth - 1, visiting);
      if (!rs.isEmptySet()) rec_r = rs.signExtend(bw);
    }
  } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bo->getOpcode() == llvm::Instruction::And) {
      llvm::ConstantRange r0 = compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting);
      llvm::ConstantRange r1 = compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        llvm::APInt amax = r0.getUnsignedMax();
        llvm::APInt bmax = r1.getUnsignedMax();
        llvm::APInt hi = amax.ult(bmax) ? amax : bmax;
        llvm::ConstantRange bound = llvm::ConstantRange::getNonEmpty(llvm::APInt(bw, 0), hi + 1);
        llvm::ConstantRange banded = r0.binaryAnd(r1).intersectWith(bound, llvm::ConstantRange::Unsigned);
        rec_r = banded.isEmptySet() ? bound : banded;
      }
    } else if (bo->getOpcode() == llvm::Instruction::Or) {
      llvm::ConstantRange r0 = compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting);
      llvm::ConstantRange r1 = compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        llvm::APInt amin = r0.getUnsignedMin();
        llvm::APInt bmin = r1.getUnsignedMin();
        llvm::APInt lo = amin.ugt(bmin) ? amin : bmin;
        llvm::APInt hi = r0.getUnsignedMax().uadd_sat(r1.getUnsignedMax());
        llvm::ConstantRange bound = llvm::ConstantRange::getNonEmpty(lo, hi + 1);
        llvm::ConstantRange bored = r0.binaryOr(r1).intersectWith(bound, llvm::ConstantRange::Unsigned);
        rec_r = bored.isEmptySet() ? bound : bored;
      }
    } else if (bo->getOpcode() == llvm::Instruction::URem) {
      if (auto* divisor = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          divisor && divisor->getBitWidth() == bw && !divisor->isZero()) {
        rec_r = llvm::ConstantRange(llvm::APInt(bw, 0), divisor->getValue());
      }
    } else if (bo->getOpcode() == llvm::Instruction::Add) {
      llvm::ConstantRange r0 = compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting);
      llvm::ConstantRange r1 = compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        rec_r = r0.add(r1);
      }
    } else if (bo->getOpcode() == llvm::Instruction::Sub) {
      llvm::ConstantRange r0 = compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting);
      llvm::ConstantRange r1 = compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        rec_r = r0.sub(r1);
      }
    } else if (bo->getOpcode() == llvm::Instruction::Mul) {
      llvm::ConstantRange r0 = compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting);
      llvm::ConstantRange r1 = compute_value_range_native(bo->getOperand(1), dl, depth - 1, visiting);
      if (!r0.isEmptySet() && !r1.isEmptySet()) {
        rec_r = r0.multiply(r1);
      }
    } else if (bo->getOpcode() == llvm::Instruction::Shl) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        llvm::ConstantRange r0 = compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting);
        if (!r0.isEmptySet()) {
          rec_r = r0.shl(llvm::ConstantRange(sh->getValue()));
        }
      }
    } else if (bo->getOpcode() == llvm::Instruction::LShr) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        llvm::ConstantRange r0 = compute_value_range_native(bo->getOperand(0), dl, depth - 1, visiting);
        if (!r0.isEmptySet()) {
          rec_r = r0.lshr(llvm::ConstantRange(sh->getValue()));
        }
      }
    }
  }
  if (rec_r.isEmptySet()) rec_r = llvm::ConstantRange::getFull(bw);
  llvm::ConstantRange merged = base_r.intersectWith(rec_r);
  return merged.isEmptySet() ? llvm::ConstantRange::getFull(bw) : merged;
}

bool try_compute_unsigned_bounds(llvm::Value* v, const llvm::DataLayout& dl, uint64_t& out_lo, uint64_t& out_hi,
                                 unsigned depth) {
  if (!v || !v->getType()->isIntegerTy()) return false;
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return false;
  llvm::ConstantRange r = compute_value_range_native(v, dl, depth);
  if (r.isEmptySet() || r.isWrappedSet()) return false;
  out_lo = r.getUnsignedMin().getZExtValue();
  out_hi = r.getUnsignedMax().getZExtValue();
  return true;
}

llvm::ConstantRange compute_value_range64(llvm::Value* v, const llvm::DataLayout& dl, Arch arch, unsigned depth) {
  if (!v || !v->getType()->isIntegerTy()) return llvm::ConstantRange::getFull(64);
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return llvm::ConstantRange::getFull(64);
  llvm::ConstantRange r = compute_value_range_native(v, dl, depth);
  if (r.isEmptySet()) return llvm::ConstantRange::getFull(64);
  if (bw < 64) {
    r = (arch == Arch::X86 && bw == 32) ? r.signExtend(64) : r.zeroExtend(64);
  }
  return r;
}

TargetWriteSummary TargetWriteSummary::collect(const llvm::Function& F, Arch arch) {
  TargetWriteSummary summary;
  summary.arch = arch;
  const llvm::DataLayout& dl = F.getParent()->getDataLayout();

  bool has_target_addrspace_cast = false;
  std::unordered_set<const llvm::Value*> casted_target_ptrs;
  std::vector<const llvm::Value*> cast_work;
  auto seed_cast = [&](const llvm::Value* v) {
    if (casted_target_ptrs.insert(v).second) cast_work.push_back(v);
  };
  std::unordered_set<const llvm::ConstantExpr*> visited_ces;
  auto scan_constant_expr = [&](const llvm::ConstantExpr* root) {
    std::vector<const llvm::ConstantExpr*> ce_work;
    ce_work.push_back(root);
    while (!ce_work.empty()) {
      const llvm::ConstantExpr* ce = ce_work.back();
      ce_work.pop_back();
      if (!visited_ces.insert(ce).second) continue;
      if (ce->getOpcode() == llvm::Instruction::AddrSpaceCast) {
        auto* src_pty = llvm::dyn_cast<llvm::PointerType>(ce->getOperand(0)->getType());
        auto* dst_pty = llvm::dyn_cast<llvm::PointerType>(ce->getType());
        if ((src_pty && src_pty->getAddressSpace() == kTargetAS) ||
            (dst_pty && dst_pty->getAddressSpace() == kTargetAS)) {
          has_target_addrspace_cast = true;
          seed_cast(ce);
        }
      } else if (ce->getOpcode() == llvm::Instruction::PtrToInt) {
        if (auto* src_pty = llvm::dyn_cast<llvm::PointerType>(ce->getOperand(0)->getType());
            src_pty && src_pty->getAddressSpace() == kTargetAS) {
          has_target_addrspace_cast = true;
        }
      }
      for (const llvm::Value* ce_op : ce->operands()) {
        if (const auto* sub_ce = llvm::dyn_cast<llvm::ConstantExpr>(ce_op)) {
          ce_work.push_back(sub_ce);
        }
      }
    }
  };
  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastInst>(&I)) {
        if (asc->getSrcAddressSpace() == kTargetAS || asc->getDestAddressSpace() == kTargetAS) {
          has_target_addrspace_cast = true;
          seed_cast(asc);
        }
      } else if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(&I)) {
        if (pti->getPointerAddressSpace() == kTargetAS) {
          has_target_addrspace_cast = true;
        }
      }
      for (const llvm::Value* op : I.operands()) {
        if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(op)) {
          scan_constant_expr(ce);
        }
      }
    }
  }
  while (!cast_work.empty()) {
    const llvm::Value* cur = cast_work.back();
    cast_work.pop_back();
    for (const llvm::User* u : cur->users()) {
      if (llvm::isa<llvm::GetElementPtrInst>(u) || llvm::isa<llvm::BitCastInst>(u) ||
          llvm::isa<llvm::AddrSpaceCastInst>(u) || llvm::isa<llvm::PHINode>(u) || llvm::isa<llvm::SelectInst>(u)) {
        seed_cast(u);
      }
    }
  }
  auto may_originate_from_target_as = [&](const llvm::Value* ptr) -> bool {
    if (!ptr || !has_target_addrspace_cast) return false;
    if (casted_target_ptrs.contains(ptr)) return true;
    const llvm::Value* base = ptr->stripPointerCastsAndAliases();
    while (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
      base = gep->getPointerOperand()->stripPointerCastsAndAliases();
    }
    if (casted_target_ptrs.contains(base)) return true;
    return !llvm::isa<llvm::AllocaInst>(base);
  };

  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        if (si->getPointerAddressSpace() != kTargetAS) {
          if (may_originate_from_target_as(si->getPointerOperand())) {
            summary.unknown_writes.push_back(&I);
          }
          continue;
        }
        if (auto s_va = extract_const_target_va(si->getPointerOperand(), dl, arch)) {
          uint64_t s_bytes = dl.getTypeStoreSize(si->getValueOperand()->getType());
          if (s_bytes == 0) {
            summary.unknown_writes.push_back(&I);
          } else {
            summary.const_writes.push_back({&I, *s_va, s_bytes});
          }
        } else {
          summary.unknown_writes.push_back(&I);
        }
        continue;
      }
      if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
        if (rmw->getPointerAddressSpace() == kTargetAS || may_originate_from_target_as(rmw->getPointerOperand())) {
          summary.unknown_writes.push_back(&I);
        }
        continue;
      }
      if (const auto* cmpx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
        if (cmpx->getPointerAddressSpace() == kTargetAS || may_originate_from_target_as(cmpx->getPointerOperand())) {
          summary.unknown_writes.push_back(&I);
        }
        continue;
      }
      if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
        if (cb->doesNotAccessMemory() || cb->onlyReadsMemory() || cb->onlyAccessesInaccessibleMemory()) continue;
        if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(cb)) {
          if (mi->getDestAddressSpace() != kTargetAS && !may_originate_from_target_as(mi->getRawDest())) continue;
          summary.unknown_writes.push_back(&I);
          continue;
        }
        if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
          if (ii->isLifetimeStartOrEnd()) continue;
        }
        if (const auto* callee = cb->getCalledFunction()) {
          if (callee->getName() == intrinsics::kJumpIndirect) continue;
        }
        summary.unknown_writes.push_back(&I);
      }
    }
  }
  return summary;
}

bool TargetWriteSummary::may_alias_any(VA load_va, uint64_t load_bytes) const {
  if (!unknown_writes.empty()) return true;
  for (const auto& cw : const_writes) {
    if (ranges_overlap(cw.va, cw.bytes, load_va, load_bytes)) return true;
  }
  return false;
}

const std::unordered_set<const llvm::BasicBlock*>& TargetWriteSummary::strict_predecessors(
    const llvm::BasicBlock* bb) const {
  auto it = pred_cache.find(bb);
  if (it != pred_cache.end()) return it->second;
  auto& reach = pred_cache[bb];
  std::queue<const llvm::BasicBlock*> q;
  for (const llvm::BasicBlock* p : llvm::predecessors(bb)) {
    if (reach.insert(p).second) q.push(p);
  }
  while (!q.empty()) {
    const llvm::BasicBlock* cur = q.front();
    q.pop();
    for (const llvm::BasicBlock* p : llvm::predecessors(cur)) {
      if (reach.insert(p).second) q.push(p);
    }
  }
  return reach;
}

bool TargetWriteSummary::write_may_precede(const llvm::Instruction* write_inst,
                                           const llvm::Instruction* load_inst) const {
  const llvm::BasicBlock* w_bb = write_inst->getParent();
  const llvm::BasicBlock* l_bb = load_inst->getParent();
  if (w_bb == l_bb && write_inst->comesBefore(load_inst)) return true;
  return strict_predecessors(l_bb).count(w_bb) > 0;
}

bool TargetWriteSummary::ranges_overlap(VA a_va, uint64_t a_bytes, VA b_va, uint64_t b_bytes) const {
  if (a_bytes == 0 || b_bytes == 0) return false;
  if (arch == Arch::X86) {
    constexpr uint64_t kMax32 = 0xFFFFFFFFULL;
    a_va &= kMax32;
    b_va &= kMax32;
    if (a_bytes > kMax32 || b_bytes > kMax32) return true;
    auto split32 = [](VA va, uint64_t bytes, std::pair<VA, VA> out[2]) -> int {
      VA end = va + bytes - 1;
      if (end <= 0xFFFFFFFFULL) {
        out[0] = {va, end};
        return 1;
      }
      out[0] = {va, 0xFFFFFFFFULL};
      out[1] = {0ULL, end & 0xFFFFFFFFULL};
      return 2;
    };
    std::pair<VA, VA> sa[2], sb[2];
    int na = split32(a_va, a_bytes, sa);
    int nb = split32(b_va, b_bytes, sb);
    for (int i = 0; i < na; ++i) {
      for (int j = 0; j < nb; ++j) {
        if (sa[i].first <= sb[j].second && sb[j].first <= sa[i].second) return true;
      }
    }
    return false;
  }
  VA a_end = (UINT64_MAX - a_va < a_bytes - 1) ? UINT64_MAX : (a_va + a_bytes - 1);
  VA b_end = (UINT64_MAX - b_va < b_bytes - 1) ? UINT64_MAX : (b_va + b_bytes - 1);
  return a_va <= b_end && b_va <= a_end;
}

bool TargetWriteSummary::may_alias(const llvm::Instruction* load_inst, VA load_va, uint64_t load_bytes) const {
  if (unknown_writes.empty() && const_writes.empty()) return false;
  if (load_bytes == 0) return false;
  for (const llvm::Instruction* w : unknown_writes) {
    if (write_may_precede(w, load_inst)) return true;
  }
  for (const auto& cw : const_writes) {
    if (ranges_overlap(load_va, load_bytes, cw.va, cw.bytes) && write_may_precede(cw.inst, load_inst)) {
      return true;
    }
  }
  return false;
}

bool is_full_width_ptrtoint(const llvm::Value* v, const llvm::DataLayout& dl) {
  const auto* pti = llvm::dyn_cast_or_null<llvm::PtrToIntOperator>(v);
  return pti && pti->getType()->isIntegerTy() &&
         pti->getType()->getIntegerBitWidth() == dl.getPointerSizeInBits(pti->getPointerAddressSpace());
}

bool must_derive_from_alloca(const llvm::Value* val, const llvm::AllocaInst* base_alloca, const llvm::Value* base_int,
                             const llvm::DataLayout& dl) {
  if (!val || !base_alloca) return false;
  const unsigned alloca_ptr_bits = dl.getPointerSizeInBits(base_alloca->getAddressSpace());

  auto is_base = [&](const llvm::Value* v) -> bool {
    if (!v) return false;
    if (v == base_alloca || (base_int && v == base_int)) return true;
    if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v)) {
      if (!is_full_width_ptrtoint(pti, dl)) {
        return false;
      }
      llvm::APInt ap_off = gep_offset_apint(dl, pti->getPointerOperand());
      if (pti->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, ap_off, /*AllowNonInbounds=*/true) ==
          base_alloca) {
        return true;
      }
    }
    return false;
  };

  std::unordered_map<const llvm::Value*, bool> ref_memo;
  auto may_ref_base = [&](const llvm::Value* root) -> bool {
    if (auto it = ref_memo.find(root); it != ref_memo.end()) return it->second;
    std::unordered_set<const llvm::Value*> seen;
    std::vector<const llvm::Value*> work{root};
    bool found = false;
    while (!work.empty()) {
      const llvm::Value* cur = work.back();
      work.pop_back();
      if (!cur || !seen.insert(cur).second) continue;
      if (is_base(cur)) {
        found = true;
        break;
      }
      if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
        if (llvm::isa<llvm::LoadInst>(inst) || llvm::isa<llvm::CallBase>(inst)) {
          found = true;
          break;
        }
        for (const llvm::Value* op : inst->operands()) {
          if (llvm::isa<llvm::Instruction>(op) || llvm::isa<llvm::Operator>(op)) {
            work.push_back(op);
          }
        }
      } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
        for (const llvm::Value* op : ce->operands()) {
          work.push_back(op);
        }
      }
    }
    ref_memo[root] = found;
    return found;
  };

  enum class Prov : uint8_t { NonBase = 0, Derived = 1, Cycle = 2 };
  std::unordered_map<const llvm::Value*, Prov> memo;
  std::unordered_set<const llvm::Value*> active;

  std::function<Prov(const llvm::Value*, unsigned, bool&)> check = [&](const llvm::Value* cur, unsigned depth,
                                                                       bool& out_hit_cycle) -> Prov {
    if (!cur || depth > 24) return Prov::NonBase;
    if (is_base(cur)) return Prov::Derived;
    if (auto it = memo.find(cur); it != memo.end()) return it->second;
    if (!active.insert(cur).second) {
      out_hit_cycle = true;
      return Prov::Cycle;
    }

    bool sub_hit_cycle = false;
    Prov res = Prov::NonBase;
    if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      res = check(gep->getPointerOperand(), depth + 1, sub_hit_cycle);
    } else if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      res = check(bc->getOperand(0), depth + 1, sub_hit_cycle);
    } else if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
      res = check(fr->getOperand(0), depth + 1, sub_hit_cycle);
    } else if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
      auto opc = ci->getOpcode();
      if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
          ci->getOperand(0)->getType()->isIntegerTy() &&
          ci->getOperand(0)->getType()->getIntegerBitWidth() >= alloca_ptr_bits) {
        res = check(ci->getOperand(0), depth + 1, sub_hit_cycle);
      }
    } else if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      auto opc = bo->getOpcode();
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      bool is_add_like = (opc == llvm::Instruction::Add) ||
                         (opc == llvm::Instruction::Or && (llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint() ||
                                                           llvm::haveNoCommonBitsSet(op0, op1, dl)));
      if (is_add_like) {
        Prov p0 = check(op0, depth + 1, sub_hit_cycle);
        if (p0 != Prov::NonBase && !may_ref_base(op1)) {
          res = p0;
        } else {
          bool sub_hit_cycle1 = false;
          Prov p1 = check(op1, depth + 1, sub_hit_cycle1);
          if (p1 != Prov::NonBase && !may_ref_base(op0)) {
            res = p1;
            sub_hit_cycle = sub_hit_cycle1;
          }
        }
      } else if (opc == llvm::Instruction::Sub) {
        Prov p0 = check(op0, depth + 1, sub_hit_cycle);
        if (p0 != Prov::NonBase && !may_ref_base(op1)) {
          res = p0;
        }
      } else if (opc == llvm::Instruction::And) {
        auto try_align = [&](const llvm::Value* ptr_side, const llvm::Value* mask_side, bool& cyc) -> Prov {
          const auto* cm = llvm::dyn_cast<llvm::ConstantInt>(mask_side);
          if (!cm || cm->getBitWidth() > 64) return Prov::NonBase;
          llvm::APInt inv = ~cm->getValue();
          if (inv.ule(63) && (inv + 1).isPowerOf2() && base_alloca->getAlign().value() >= (inv.getZExtValue() + 1)) {
            return check(ptr_side, depth + 1, cyc);
          }
          return Prov::NonBase;
        };
        res = try_align(op0, op1, sub_hit_cycle);
        if (res == Prov::NonBase) {
          bool sub_hit_cycle1 = false;
          res = try_align(op1, op0, sub_hit_cycle1);
          if (res != Prov::NonBase) sub_hit_cycle = sub_hit_cycle1;
        }
      }
    } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      Prov pt = check(sel->getTrueValue(), depth + 1, sub_hit_cycle);
      if (pt != Prov::NonBase) {
        Prov pf = check(sel->getFalseValue(), depth + 1, sub_hit_cycle);
        if (pf != Prov::NonBase) {
          res = (pt == Prov::Derived || pf == Prov::Derived) ? Prov::Derived : Prov::Cycle;
        }
      }
    } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      if (phi->getNumIncomingValues() > 0) {
        bool any_nonbase = false;
        bool any_derived = false;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          Prov pi = check(phi->getIncomingValue(i), depth + 1, sub_hit_cycle);
          if (pi == Prov::NonBase) {
            any_nonbase = true;
            break;
          }
          if (pi == Prov::Derived) any_derived = true;
        }
        if (!any_nonbase) {
          res = any_derived ? Prov::Derived : Prov::Cycle;
        }
      }
    }

    active.erase(cur);
    if (sub_hit_cycle) out_hit_cycle = true;
    if (res == Prov::NonBase || !sub_hit_cycle || active.empty()) {
      memo[cur] = res;
    }
    return res;
  };

  bool root_hit_cycle = false;
  return check(val, 0, root_hit_cycle) == Prov::Derived;
}

}  // namespace karyo::ir
