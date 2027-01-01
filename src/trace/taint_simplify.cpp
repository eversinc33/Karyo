#include "trace_internal.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/llvm_compat.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Value.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>

namespace karyo::trace_detail {

namespace {

constexpr unsigned kMaxOnlineLinearTerms = 32;

/// Bounded online XOR-linear normalizer: flattens up to `kMaxOnlineLinearTerms` XOR leaves,
/// folds constants, and pairwise cancels identical `Value*` leaves (`(x ^ m1 ^ m2) ^ m1 -> x ^ m2`,
/// `(x ^ m) ^ (x ^ m) -> 0`). Only rebuilds when cancellation or constant merging strictly shrinks the chain.
llvm::Value* simplify_xor_linear_online(llvm::BinaryOperator* root, llvm::IRBuilder<>& b) {
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(root->getType());
  if (!ity) return nullptr;
  const unsigned bw = ity->getBitWidth();

  llvm::SmallVector<llvm::Value*, 32> stack;
  llvm::SmallVector<llvm::Value*, 32> terms;
  llvm::APInt const_acc(bw, 0);
  unsigned const_leaves = 0;
  unsigned total_leaves = 0;
  bool cancelled_any = false;

  stack.push_back(root->getOperand(1));
  stack.push_back(root->getOperand(0));
  while (!stack.empty()) {
    llvm::Value* cur = stack.pop_back_val();
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur);
        bo && bo->getOpcode() == llvm::Instruction::Xor && bo->getType() == ity &&
        total_leaves + stack.size() + 2 <= kMaxOnlineLinearTerms) {
      stack.push_back(bo->getOperand(1));
      stack.push_back(bo->getOperand(0));
      continue;
    }
    ++total_leaves;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
      const_acc ^= ci->getValue();
      ++const_leaves;
      continue;
    }
    auto it = std::find(terms.begin(), terms.end(), cur);
    if (it != terms.end()) {
      terms.erase(it);
      cancelled_any = true;
    } else {
      terms.push_back(cur);
    }
  }

  const bool const_folded = (const_leaves >= 2) || (const_leaves == 1 && const_acc.isZero());
  if (!cancelled_any && !const_folded) return nullptr;

  if (terms.empty()) {
    return llvm::ConstantInt::get(ity, const_acc);
  }
  llvm::Value* acc = terms[0];
  for (size_t i = 1; i < terms.size(); ++i) {
    acc = b.CreateXor(acc, terms[i]);
  }
  if (!const_acc.isZero()) {
    acc = b.CreateXor(acc, llvm::ConstantInt::get(ity, const_acc));
  }
  return acc;
}

/// Bounded online wrapping add/sub linear normalizer: flattens up to `kMaxOnlineLinearTerms`
/// wrapping `add`/`sub` leaves (no `nsw`/`nuw`), folds constants, and cancels opposite-signed
/// identical `Value*` leaves (`(x + m1 - m2) - m1 -> x - m2`, `(x + c1) + c2 -> x + (c1 + c2)`).
llvm::Value* simplify_add_sub_linear_online(llvm::BinaryOperator* root, llvm::IRBuilder<>& b) {
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(root->getType());
  if (!ity || root->hasNoSignedWrap() || root->hasNoUnsignedWrap()) return nullptr;
  const unsigned bw = ity->getBitWidth();

  struct WorkItem {
    llvm::Value* v;
    int64_t sign;
  };
  llvm::SmallVector<WorkItem, 32> stack;
  llvm::SmallVector<std::pair<llvm::Value*, int64_t>, 32> terms;
  llvm::APInt const_acc(bw, 0);
  unsigned const_leaves = 0;
  unsigned raw_non_const = 0;
  unsigned total_leaves = 0;

  if (root->getOpcode() == llvm::Instruction::Add) {
    stack.push_back({root->getOperand(1), 1});
    stack.push_back({root->getOperand(0), 1});
  } else {
    stack.push_back({root->getOperand(1), -1});
    stack.push_back({root->getOperand(0), 1});
  }

  while (!stack.empty()) {
    const WorkItem cur = stack.pop_back_val();
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur.v);
        bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub) &&
        bo->getType() == ity && !bo->hasNoSignedWrap() && !bo->hasNoUnsignedWrap() &&
        total_leaves + stack.size() + 2 <= kMaxOnlineLinearTerms) {
      const int64_t rhs_sign = (bo->getOpcode() == llvm::Instruction::Add) ? cur.sign : -cur.sign;
      stack.push_back({bo->getOperand(1), rhs_sign});
      stack.push_back({bo->getOperand(0), cur.sign});
      continue;
    }
    ++total_leaves;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur.v)) {
      if (cur.sign > 0) {
        const_acc += ci->getValue();
      } else {
        const_acc -= ci->getValue();
      }
      ++const_leaves;
      continue;
    }
    ++raw_non_const;
    bool found = false;
    for (auto& [tv, coeff] : terms) {
      if (tv == cur.v) {
        coeff += cur.sign;
        found = true;
        break;
      }
    }
    if (!found) {
      terms.push_back({cur.v, cur.sign});
    }
  }

  uint64_t final_abs_sum = 0;
  llvm::SmallVector<std::pair<llvm::Value*, int64_t>, 32> live_terms;
  for (const auto& [tv, coeff] : terms) {
    if (coeff != 0) {
      final_abs_sum += static_cast<uint64_t>(coeff > 0 ? coeff : -coeff);
      live_terms.push_back({tv, coeff});
    }
  }

  const bool cancelled_any = (final_abs_sum < raw_non_const);
  const bool const_folded = (const_leaves >= 2);
  if (!cancelled_any && !const_folded) return nullptr;

  if (live_terms.empty()) {
    return llvm::ConstantInt::get(ity, const_acc);
  }

  llvm::Value* acc = nullptr;
  for (const auto& [tv, coeff] : live_terms) {
    if (coeff > 0) {
      for (int64_t k = 0; k < coeff; ++k) {
        acc = (acc == nullptr) ? tv : b.CreateAdd(acc, tv);
      }
    }
  }
  if (!const_acc.isZero()) {
    llvm::Value* cv = llvm::ConstantInt::get(b.getContext(), const_acc);
    acc = (acc == nullptr) ? cv : b.CreateAdd(acc, cv);
  }
  for (const auto& [tv, coeff] : live_terms) {
    if (coeff < 0) {
      for (int64_t k = 0; k < -coeff; ++k) {
        acc = (acc == nullptr) ? b.CreateSub(llvm::ConstantInt::get(ity, 0), tv) : b.CreateSub(acc, tv);
      }
    }
  }
  return acc ? acc : llvm::ConstantInt::get(ity, 0);
}

llvm::KnownBits known_bits_4(const llvm::Value* v, const llvm::DataLayout& dl) {
  return karyo::llvm_compat::compute_known_bits(v, dl, nullptr, nullptr, nullptr, 4);
}

bool match_const_rotate_left(llvm::Value* v, llvm::Value*& base, unsigned& rot_out) {
  auto* ity = v ? llvm::dyn_cast<llvm::IntegerType>(v->getType()) : nullptr;
  if (!ity || ity->getBitWidth() < 2) return false;
  const unsigned bw = ity->getBitWidth();

  if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
    const auto id = ii->getIntrinsicID();
    const auto* ci = (ii->arg_size() == 3) ? llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(2)) : nullptr;
    if ((id != llvm::Intrinsic::fshl && id != llvm::Intrinsic::fshr) || !ci ||
        ii->getArgOperand(0) != ii->getArgOperand(1)) {
      return false;
    }
    const unsigned amt = static_cast<unsigned>(ci->getValue().urem(bw));
    base = ii->getArgOperand(0);
    rot_out = (id == llvm::Intrinsic::fshl) ? amt : ((bw - amt) % bw);
    return true;
  }

  const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
  const unsigned opc = bo ? bo->getOpcode() : 0;
  if (opc != llvm::Instruction::Or && opc != llvm::Instruction::Add && opc != llvm::Instruction::Xor) return false;
  auto try_pair = [&](llvm::Value* sv, llvm::Value* rv) -> bool {
    const auto* sbo = llvm::dyn_cast<llvm::BinaryOperator>(sv);
    const auto* rbo = llvm::dyn_cast<llvm::BinaryOperator>(rv);
    if (!sbo || !rbo || sbo->getOpcode() != llvm::Instruction::Shl || rbo->getOpcode() != llvm::Instruction::LShr ||
        sbo->getOperand(0) != rbo->getOperand(0))
      return false;
    const auto* c1_ci = llvm::dyn_cast<llvm::ConstantInt>(sbo->getOperand(1));
    const auto* c2_ci = llvm::dyn_cast<llvm::ConstantInt>(rbo->getOperand(1));
    if (!c1_ci || !c2_ci || c1_ci->getValue().uge(bw) || c2_ci->getValue().uge(bw)) return false;
    const unsigned c1 = static_cast<unsigned>(c1_ci->getValue().getZExtValue());
    const unsigned c2 = static_cast<unsigned>(c2_ci->getValue().getZExtValue());
    if (c1 == 0 || c2 == 0 || c1 + c2 != bw) return false;
    base = sbo->getOperand(0);
    rot_out = c1;
    return true;
  };
  return try_pair(bo->getOperand(0), bo->getOperand(1)) || try_pair(bo->getOperand(1), bo->getOperand(0));
}

bool unwrap_const_rotate(llvm::Instruction* inst, llvm::Value*& root, unsigned& total_rot, bool& already_canonical,
                         llvm::SmallVectorImpl<llvm::Instruction*>* chain = nullptr) {
  llvm::Value* base = nullptr;
  unsigned rot = 0;
  if (!match_const_rotate_left(inst, base, rot)) return false;
  const unsigned bw = llvm::cast<llvm::IntegerType>(inst->getType())->getBitWidth();
  total_rot = rot % bw;
  root = base;

  llvm::Value* inner_base = nullptr;
  unsigned inner_rot = 0;
  unsigned hops = 0;
  for (; hops < 32 && match_const_rotate_left(root, inner_base, inner_rot); ++hops) {
    auto* ri = llvm::dyn_cast<llvm::Instruction>(root);
    if (!ri || ri == inst || (chain && std::find(chain->begin(), chain->end(), ri) != chain->end())) return false;
    if (chain) chain->push_back(ri);
    root = inner_base;
    total_rot = (total_rot + inner_rot) % bw;
  }
  const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst);
  const auto* c_ci = (ii && ii->arg_size() == 3) ? llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(2)) : nullptr;
  already_canonical = (hops == 0) && total_rot != 0 && ii && ii->getIntrinsicID() == llvm::Intrinsic::fshl &&
                      ii->getArgOperand(0) == root && ii->getArgOperand(1) == root && c_ci &&
                      c_ci->getValue() == total_rot;
  return true;
}

llvm::Value* simplify_rotate_online(llvm::Instruction* inst, llvm::IRBuilder<>& b) {
  llvm::Value* root = nullptr;
  unsigned total_rot = 0;
  bool already_canonical = false;
  if (!unwrap_const_rotate(inst, root, total_rot, already_canonical) || already_canonical) return nullptr;
  if (total_rot == 0) return root;
  auto* ity = llvm::cast<llvm::IntegerType>(inst->getType());
  return b.CreateIntrinsic(llvm::Intrinsic::fshl, {ity}, {root, root, llvm::ConstantInt::get(ity, total_rot)});
}

llvm::Value* peel_redundant_mask_operand(const llvm::BinaryOperator* bo, const llvm::APInt& mask, bool allow_add_sub,
                                         const llvm::DataLayout& dl) {
  const unsigned opc = bo->getOpcode();
  llvm::Value* lhs = bo->getOperand(0);
  llvm::Value* rhs = bo->getOperand(1);
  if (opc == llvm::Instruction::Xor || opc == llvm::Instruction::Or ||
      (allow_add_sub && opc == llvm::Instruction::Add)) {
    if (mask.isSubsetOf(known_bits_4(rhs, dl).Zero)) return lhs;
    if (mask.isSubsetOf(known_bits_4(lhs, dl).Zero)) return rhs;
  } else if (allow_add_sub && opc == llvm::Instruction::Sub) {
    if (mask.isSubsetOf(known_bits_4(rhs, dl).Zero)) return lhs;
  } else if (opc == llvm::Instruction::And) {
    if (mask.isSubsetOf(known_bits_4(rhs, dl).One)) return lhs;
    if (mask.isSubsetOf(known_bits_4(lhs, dl).One)) return rhs;
  }
  return nullptr;
}

llvm::Value* peel_noncontig_mask(llvm::Value* root, const llvm::APInt& demand, bool is_lshr, unsigned shift_k,
                                 llvm::ConstantInt* rhs_ci, llvm::IntegerType* ity, const llvm::DataLayout& dl,
                                 llvm::IRBuilder<>& b) {
  llvm::Value* cur = root;
  for (unsigned depth = 0;; ++depth) {
    const llvm::KnownBits kb = known_bits_4(cur, dl);
    if (demand.isSubsetOf(kb.Zero)) return llvm::ConstantInt::get(ity, 0);
    if (demand.isSubsetOf(kb.One)) {
      return is_lshr ? llvm::ConstantInt::get(ity, demand.lshr(shift_k)) : static_cast<llvm::Value*>(rhs_ci);
    }
    if (depth >= 8) break;
    auto* cbo = llvm::dyn_cast<llvm::BinaryOperator>(cur);
    llvm::Value* next = (cbo && cbo->getType() == ity) ? peel_redundant_mask_operand(cbo, demand, false, dl) : nullptr;
    if (!next) break;
    cur = next;
  }
  return (cur != root) ? (is_lshr ? b.CreateLShr(cur, rhs_ci) : b.CreateAnd(cur, rhs_ci)) : nullptr;
}

template <typename CseLookupFn>
llvm::Value* peel_low_bits(llvm::Value* v, unsigned lo_bits, unsigned depth, unsigned& budget,
                           const llvm::DataLayout& dl, const llvm::SimplifyQuery& sq, llvm::IRBuilder<>& b,
                           CseLookupFn&& cse_lookup) {
  if (!v || lo_bits == 0 || depth >= 5 || budget == 0) return v;
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(v->getType());
  if (!ity || lo_bits >= ity->getBitWidth()) return v;
  --budget;

  const llvm::APInt lo_mask = llvm::APInt::getLowBitsSet(ity->getBitWidth(), lo_bits);
  if (lo_mask.isSubsetOf(known_bits_4(v, dl).Zero)) {
    const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v);
    return (ci && ci->isZero()) ? v : llvm::ConstantInt::get(ity, 0);
  }
  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
  if (!bo || bo->getType() != ity) return v;
  if (llvm::Value* bypass = peel_redundant_mask_operand(bo, lo_mask, true, dl)) {
    return peel_low_bits(bypass, lo_bits, depth + 1, budget, dl, sq, b, cse_lookup);
  }

  auto is_zero = [](llvm::Value* x) {
    auto* ci = llvm::dyn_cast<llvm::ConstantInt>(x);
    return ci && ci->isZero();
  };
  auto simplify_new = [&](llvm::Value* val) {
    if (auto* ri = llvm::dyn_cast<llvm::Instruction>(val)) {
      if (llvm::Value* s = llvm::simplifyInstruction(ri, sq); s && s != ri) {
        ri->eraseFromParent();
        return s;
      }
    }
    return val;
  };
  const unsigned opc = bo->getOpcode();
  llvm::Value* lhs = bo->getOperand(0);
  llvm::Value* rhs = bo->getOperand(1);
  if (opc == llvm::Instruction::Shl) {
    auto* c_ci = llvm::dyn_cast<llvm::ConstantInt>(rhs);
    if (!c_ci || c_ci->getValue().uge(lo_bits)) return v;
    const unsigned c = static_cast<unsigned>(c_ci->getValue().getZExtValue());
    llvm::Value* a_p = peel_low_bits(lhs, lo_bits - c, depth + 1, budget, dl, sq, b, cse_lookup);
    if (a_p == lhs) return v;
    if (is_zero(a_p)) return a_p;
    if (llvm::Value* hit = cse_lookup(opc, ity, a_p, rhs, false)) return hit;
    return simplify_new(b.CreateShl(a_p, c_ci));
  }
  if (opc != llvm::Instruction::Add && opc != llvm::Instruction::Sub && opc != llvm::Instruction::Mul &&
      opc != llvm::Instruction::Xor && opc != llvm::Instruction::Or && opc != llvm::Instruction::And)
    return v;

  unsigned lhs_lo = lo_bits, rhs_lo = lo_bits;
  if (opc == llvm::Instruction::Mul) {
    if (const auto* rci = llvm::dyn_cast<llvm::ConstantInt>(rhs); rci && rci->getValue().countr_zero() < lo_bits)
      lhs_lo = lo_bits - rci->getValue().countr_zero();
    else if (const auto* lci = llvm::dyn_cast<llvm::ConstantInt>(lhs); lci && lci->getValue().countr_zero() < lo_bits)
      rhs_lo = lo_bits - lci->getValue().countr_zero();
  }
  llvm::Value* a_p = peel_low_bits(lhs, lhs_lo, depth + 1, budget, dl, sq, b, cse_lookup);
  llvm::Value* b_p = peel_low_bits(rhs, rhs_lo, depth + 1, budget, dl, sq, b, cse_lookup);
  if (a_p == lhs && b_p == rhs) return v;
  if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Xor || opc == llvm::Instruction::Or) {
    if (is_zero(a_p)) return b_p;
    if (is_zero(b_p)) return a_p;
  } else if (opc == llvm::Instruction::Sub) {
    if (is_zero(b_p)) return a_p;
  } else if (is_zero(a_p) || is_zero(b_p)) {
    return llvm::ConstantInt::get(ity, 0);
  }
  if (llvm::Value* hit = cse_lookup(opc, ity, a_p, b_p, bo->isCommutative())) return hit;
  return simplify_new(b.CreateBinOp(static_cast<llvm::Instruction::BinaryOps>(opc), a_p, b_p));
}

template <typename CseLookupFn>
llvm::Value* simplify_bit_slice_online(llvm::Instruction* inst, const llvm::DataLayout& dl,
                                       const llvm::SimplifyQuery& sq, llvm::IRBuilder<>& b, CseLookupFn&& cse_lookup) {
  unsigned budget = 16;
  if (auto* ti = llvm::dyn_cast<llvm::TruncInst>(inst)) {
    auto* s_ity = llvm::dyn_cast<llvm::IntegerType>(ti->getSrcTy());
    auto* d_ity = llvm::dyn_cast<llvm::IntegerType>(ti->getDestTy());
    if (!s_ity || !d_ity || d_ity->getBitWidth() == 0 || d_ity->getBitWidth() >= s_ity->getBitWidth()) return nullptr;
    llvm::Value* peeled = peel_low_bits(ti->getOperand(0), d_ity->getBitWidth(), 0, budget, dl, sq, b, cse_lookup);
    return (peeled != ti->getOperand(0)) ? b.CreateTrunc(peeled, d_ity) : nullptr;
  }
  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
  auto* ity = bo ? llvm::dyn_cast<llvm::IntegerType>(bo->getType()) : nullptr;
  if (!ity) return nullptr;
  const unsigned bw = ity->getBitWidth();
  const unsigned opc = bo->getOpcode();

  if (opc == llvm::Instruction::LShr || opc == llvm::Instruction::Shl) {
    auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
    if (!ci || ci->getValue().isZero() || ci->getValue().uge(bw)) return nullptr;
    const unsigned k = static_cast<unsigned>(ci->getValue().getZExtValue());
    if (opc == llvm::Instruction::LShr) {
      return peel_noncontig_mask(bo->getOperand(0), llvm::APInt::getHighBitsSet(bw, bw - k), true, k, ci, ity, dl, b);
    }
    llvm::Value* peeled = peel_low_bits(bo->getOperand(0), bw - k, 0, budget, dl, sq, b, cse_lookup);
    return (peeled != bo->getOperand(0)) ? b.CreateShl(peeled, ci) : nullptr;
  }
  if (opc != llvm::Instruction::And && opc != llvm::Instruction::Mul) return nullptr;
  auto* c_ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
  llvm::Value* other = bo->getOperand(0);
  if (!c_ci) {
    c_ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
    other = bo->getOperand(1);
  }
  if (!c_ci) return nullptr;

  const llvm::APInt& c_val = c_ci->getValue();
  unsigned lo_bits = 0;
  if (opc == llvm::Instruction::And) {
    if (c_val.isZero() || c_val.isAllOnes()) return nullptr;
    if (!c_val.isMask()) return peel_noncontig_mask(other, c_val, false, 0, c_ci, ity, dl, b);
    lo_bits = c_val.countr_one();
  } else {
    const unsigned k = c_val.countr_zero();
    lo_bits = (k > 0 && k < bw) ? (bw - k) : 0;
  }
  if (lo_bits == 0 || lo_bits >= bw) return nullptr;
  llvm::Value* peeled = peel_low_bits(other, lo_bits, 0, budget, dl, sq, b, cse_lookup);
  if (peeled == other) return nullptr;
  return (opc == llvm::Instruction::And) ? b.CreateAnd(peeled, c_ci) : b.CreateMul(peeled, c_ci);
}

}  // namespace

unsigned fuse_chained_rotations(llvm::Module& mod) {
  unsigned total_fused = 0;
  const unsigned va_kind = mod.getContext().getMDKindID(intrinsics::kMdVa);
  for (unsigned pass = 0; pass < 8; ++pass) {
    bool changed = false;
    for (llvm::Function& fn : mod) {
      if (fn.isDeclaration()) continue;
      for (llvm::BasicBlock& bb : fn) {
        for (auto it = bb.begin(); it != bb.end();) {
          llvm::Instruction& inst = *it++;
          llvm::Value* root = nullptr;
          unsigned total_rot = 0;
          bool already_canonical = false;
          llvm::SmallVector<llvm::Instruction*, 8> chain;
          if (!unwrap_const_rotate(&inst, root, total_rot, already_canonical, &chain) || already_canonical) continue;

          llvm::Value* replacement = root;
          if (total_rot != 0) {
            auto* ity = llvm::cast<llvm::IntegerType>(inst.getType());
            llvm::IRBuilder<> b(&inst);
            replacement =
                b.CreateIntrinsic(llvm::Intrinsic::fshl, {ity}, {root, root, llvm::ConstantInt::get(ity, total_rot)});
            if (auto* fi = llvm::dyn_cast<llvm::Instruction>(replacement)) {
              if (llvm::MDNode* va_md = inst.getMetadata(va_kind)) fi->setMetadata(va_kind, va_md);
            }
          }
          inst.replaceAllUsesWith(replacement);
          inst.eraseFromParent();
          for (llvm::Instruction* dead : chain) {
            if (dead->use_empty() && !dead->mayHaveSideEffects()) {
              if (it != bb.end() && &*it == dead) ++it;
              dead->eraseFromParent();
            }
          }
          ++total_fused;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  return total_fused;
}

llvm::Value* TaintState::simplify_online(llvm::Value* val, EmitMark mark, bool& emitted_new) {
  emitted_new = false;
  if (val == nullptr || fn_ == nullptr || fn_->empty()) return val;
  llvm::IRBuilder<>& b = builder();
  llvm::BasicBlock* cur_bb = b.GetInsertBlock();
  if (cur_bb == nullptr) cur_bb = &fn_->getEntryBlock();

  const bool switched_bb = (cur_bb != mark.bb);
  llvm::SmallVector<llvm::Instruction*, 16> created;
  auto it = (switched_bb || mark.tail == nullptr) ? cur_bb->begin() : std::next(mark.tail->getIterator());
  for (; it != cur_bb->end(); ++it) {
    created.push_back(&*it);
  }
  if (created.empty()) {
    emitted_new = switched_bb && !llvm::isa<llvm::ConstantInt>(val);
    return val;
  }

  const llvm::SimplifyQuery sq(mod_.getDataLayout());

  auto make_cse_key = [](const llvm::Instruction* inst, CseKey& out) -> bool {
    if (inst->isTerminator() || inst->mayHaveSideEffects() || inst->mayReadOrWriteMemory()) return false;
    const unsigned opc = inst->getOpcode();
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
      if (opc == llvm::Instruction::UDiv || opc == llvm::Instruction::SDiv || opc == llvm::Instruction::URem ||
          opc == llvm::Instruction::SRem) {
        return false;
      }
      if (bo->hasNoSignedWrap() || bo->hasNoUnsignedWrap() || bo->isExact()) return false;
      const llvm::Value* a = bo->getOperand(0);
      const llvm::Value* c = bo->getOperand(1);
      if (bo->isCommutative() && a > c) std::swap(a, c);
      out = CseKey{opc, 0, bo->getType(), a, c, nullptr};
      return true;
    }
    if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(inst)) {
      out = CseKey{opc, 0, ci->getType(), ci->getOperand(0), nullptr, nullptr};
      return true;
    }
    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
      auto pred = ic->getPredicate();
      const llvm::Value* a = ic->getOperand(0);
      const llvm::Value* c = ic->getOperand(1);
      if (ic->isCommutative() && a > c) std::swap(a, c);
      out = CseKey{opc, static_cast<uint32_t>(pred), ic->getType(), a, c, nullptr};
      return true;
    }
    if (const auto* si = llvm::dyn_cast<llvm::SelectInst>(inst)) {
      out = CseKey{opc, 0, si->getType(), si->getCondition(), si->getTrueValue(), si->getFalseValue()};
      return true;
    }
    if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
      const auto id = ii->getIntrinsicID();
      if ((id == llvm::Intrinsic::ctpop || id == llvm::Intrinsic::bswap || id == llvm::Intrinsic::bitreverse) &&
          ii->arg_size() == 1) {
        out = CseKey{opc, static_cast<uint32_t>(id), ii->getType(), ii->getArgOperand(0), nullptr, nullptr};
        return true;
      }
      if ((id == llvm::Intrinsic::fshl || id == llvm::Intrinsic::fshr) && ii->arg_size() == 3) {
        out = CseKey{opc,
                     static_cast<uint32_t>(id),
                     ii->getType(),
                     ii->getArgOperand(0),
                     ii->getArgOperand(1),
                     ii->getArgOperand(2)};
        return true;
      }
    }
    return false;
  };

  auto cse_lookup = [&](unsigned opc, const llvm::Type* ty, const llvm::Value* a, const llvm::Value* c,
                        bool commutative) -> llvm::Value* {
    if (commutative && a > c) std::swap(a, c);
    const CseKey key{opc, 0, ty, a, c, nullptr};
    auto it = cse_map_.find(key);
    return (it != cse_map_.end()) ? it->second : nullptr;
  };

  for (llvm::Instruction* inst : created) {
    if (inst->isTerminator()) continue;
    llvm::Value* simp = llvm::simplifyInstruction(inst, sq);
    if (simp == nullptr) {
      b.SetInsertPoint(inst);
      simp = simplify_rotate_online(inst, b);
      if (simp == nullptr) {
        simp = simplify_bit_slice_online(inst, mod_.getDataLayout(), sq, b, cse_lookup);
        if (auto* simp_inst = llvm::dyn_cast_or_null<llvm::Instruction>(simp)) {
          if (llvm::Value* folded = llvm::simplifyInstruction(simp_inst, sq); folded && folded != simp_inst) {
            simp = folded;
          }
        }
      }
      if (simp == nullptr) {
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
          if (bo->getOpcode() == llvm::Instruction::Xor) {
            simp = simplify_xor_linear_online(bo, b);
          } else if (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub) {
            simp = simplify_add_sub_linear_online(bo, b);
          }
        }
      }
      b.SetInsertPoint(cur_bb);
    }
    if (simp == nullptr) {
      CseKey key;
      if (make_cse_key(inst, key)) {
        if (auto it = cse_map_.find(key); it != cse_map_.end()) {
          simp = it->second;
        }
      }
    }
    if (simp != nullptr && simp != inst) {
      inst->replaceAllUsesWith(simp);
      if (val == inst) {
        val = simp;
      }
    }
  }

  // Also deduplicate any replacement instructions inserted by linear normalizers against `cse_map_`,
  // and erase all dead newly created non-terminator instructions strictly after `mark`.
  llvm::SmallVector<llvm::Instruction*, 16> tail_insts;
  auto erase_it = (switched_bb || mark.tail == nullptr) ? cur_bb->begin() : std::next(mark.tail->getIterator());
  for (; erase_it != cur_bb->end(); ++erase_it) {
    tail_insts.push_back(&*erase_it);
  }
  for (llvm::Instruction* inst : tail_insts) {
    if (inst->isTerminator() || (inst->use_empty() && inst != val)) continue;
    CseKey key;
    if (make_cse_key(inst, key)) {
      if (auto it = cse_map_.find(key); it != cse_map_.end() && it->second != inst) {
        inst->replaceAllUsesWith(it->second);
        if (val == inst) {
          val = it->second;
        }
      }
    }
  }
  for (auto rit = tail_insts.rbegin(); rit != tail_insts.rend(); ++rit) {
    llvm::Instruction* inst = *rit;
    if (inst != val && inst->use_empty() && !inst->isTerminator() && !inst->mayHaveSideEffects()) {
      inst->eraseFromParent();
    }
  }

  // Register surviving newly emitted pure instructions in `cse_map_` (never holding erased pointers).
  static constexpr size_t kMaxCseEntries = 65536;
  if (cse_map_.size() < kMaxCseEntries) {
    auto reg_it = (switched_bb || mark.tail == nullptr) ? cur_bb->begin() : std::next(mark.tail->getIterator());
    for (; reg_it != cur_bb->end() && cse_map_.size() < kMaxCseEntries; ++reg_it) {
      CseKey key;
      if (make_cse_key(&*reg_it, key)) {
        cse_map_.try_emplace(key, &*reg_it);
      }
    }
  }

  llvm::Instruction* new_tail = cur_bb->empty() ? nullptr : &cur_bb->back();
  emitted_new = (!llvm::isa<llvm::ConstantInt>(val)) && (switched_bb || new_tail != mark.tail);
  return val;
}

}  // namespace karyo::trace_detail
