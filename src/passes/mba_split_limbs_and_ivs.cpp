#include "mba_simplify_internal.hpp"

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo::passes::mba_detail {

using namespace llvm::PatternMatch;

// Recombines 2-limb split-carry ADD+ADC patterns (constant-offset and general `x + y`)
// for arbitrary integer bitwidth W >= 2 and split width 1 <= K < W into plain `add iW`.
llvm::Value* try_simplify_split_carry_add(llvm::Instruction* I, const llvm::DataLayout& dl, llvm::IRBuilder<>& B) {
  auto* root = llvm::dyn_cast<llvm::BinaryOperator>(I);
  if (!root) return nullptr;
  unsigned opc = root->getOpcode();
  if (opc != llvm::Instruction::Or && opc != llvm::Instruction::Add) return nullptr;
  llvm::Type* ity = root->getType();
  if (!ity->isIntegerTy()) return nullptr;
  unsigned bw = ity->getIntegerBitWidth();
  if (bw < 2) return nullptr;

  struct LowOperand {
    llvm::Value* val = nullptr;  // non-null for symbolic iW value
    llvm::APInt const_lo;        // valid when val == nullptr; guaranteed < 2^K
    bool is_const() const { return val == nullptr; }
    bool is_const_one() const { return is_const() && const_lo.isOne(); }
  };

  auto has_masked_bits_zero = [&](llvm::Value* v, const llvm::APInt& mask) -> bool {
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      return (ci->getValue() & mask).isZero();
    }
    const llvm::APInt* m = nullptr;
    if (match(v, m_c_And(m_Value(), m_APInt(m))) && (*m & mask).isZero()) return true;
    return mask.isSubsetOf(llvm::computeKnownBits(v, dl).Zero);
  };

  auto collect_add_splits = [&](llvm::Value* sum_v) -> std::vector<std::vector<llvm::Value*>> {
    std::vector<std::vector<llvm::Value*>> splits;
    auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(sum_v);
    if (!bo || bo->getOpcode() != llvm::Instruction::Add || bo == I) return splits;
    llvm::Value* a = bo->getOperand(0);
    llvm::Value* b = bo->getOperand(1);
    splits.push_back({a, b});
    if (auto* bao = llvm::dyn_cast<llvm::BinaryOperator>(a);
        bao && bao->getOpcode() == llvm::Instruction::Add && bao != I) {
      splits.push_back({bao->getOperand(0), bao->getOperand(1), b});
    }
    if (auto* bbo = llvm::dyn_cast<llvm::BinaryOperator>(b);
        bbo && bbo->getOpcode() == llvm::Instruction::Add && bbo != I) {
      splits.push_back({a, bbo->getOperand(0), bbo->getOperand(1)});
    }
    return splits;
  };

  auto try_ordered = [&](llvm::Value* lo_val, llvm::Value* hi_val) -> llvm::Value* {
    if (lo_val == I || hi_val == I) return nullptr;

    unsigned K = 0;
    llvm::APInt pow_k;
    llvm::APInt lo_mask;
    llvm::APInt hi_mask;
    llvm::Value* lo_narrow = nullptr;
    std::vector<std::pair<LowOperand, LowOperand>> lo_pairs;

    llvm::Value* lo_src = nullptr;
    const llvm::APInt* lo_mask_ptr = nullptr;
    if (match(lo_val, m_c_And(m_Value(lo_src), m_APInt(lo_mask_ptr)))) {
      if (lo_src == I || lo_mask_ptr->isZero() || lo_mask_ptr->isAllOnes()) return nullptr;
      pow_k = *lo_mask_ptr + 1;
      if (!pow_k.isPowerOf2()) return nullptr;
      int32_t k_signed = pow_k.exactLogBase2();
      if (k_signed <= 0 || static_cast<unsigned>(k_signed) >= bw) return nullptr;
      K = static_cast<unsigned>(k_signed);
      lo_mask = *lo_mask_ptr;
      hi_mask = ~lo_mask;

      auto extract_wide_cands = [&](llvm::Value* v) -> std::vector<LowOperand> {
        std::vector<LowOperand> out;
        if (v == I) return out;
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
          if (ci->getValue().ult(pow_k)) {
            out.push_back(LowOperand{nullptr, ci->getValue()});
          }
          return out;
        }
        out.push_back(LowOperand{v, llvm::APInt::getZero(bw)});
        llvm::Value* base = nullptr;
        const llvm::APInt* m = nullptr;
        if (match(v, m_c_And(m_Value(base), m_APInt(m))) && *m == lo_mask && base != I) {
          out.push_back(LowOperand{base, llvm::APInt::getZero(bw)});
        } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
          if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(ze->getOperand(0));
              tr && tr->getType()->isIntegerTy(K) && tr->getOperand(0)->getType() == ity && tr->getOperand(0) != I) {
            out.push_back(LowOperand{tr->getOperand(0), llvm::APInt::getZero(bw)});
          }
        }
        return out;
      };

      if (auto* lo_add = llvm::dyn_cast<llvm::BinaryOperator>(lo_src);
          lo_add && lo_add->getOpcode() == llvm::Instruction::Add) {
        auto c0 = extract_wide_cands(lo_add->getOperand(0));
        auto c1 = extract_wide_cands(lo_add->getOperand(1));
        for (const auto& a : c0) {
          for (const auto& b : c1) {
            lo_pairs.emplace_back(a, b);
          }
        }
      }
      if (!llvm::isa<llvm::ConstantInt>(lo_src)) {
        lo_pairs.emplace_back(LowOperand{lo_src, llvm::APInt::getZero(bw)},
                              LowOperand{nullptr, llvm::APInt::getZero(bw)});
      }
    } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(lo_val); ze && ze->getSrcTy()->isIntegerTy()) {
      K = ze->getSrcTy()->getIntegerBitWidth();
      if (K < 1 || K >= bw) return nullptr;
      pow_k = llvm::APInt::getOneBitSet(bw, K);
      lo_mask = llvm::APInt::getLowBitsSet(bw, K);
      hi_mask = ~lo_mask;
      lo_narrow = ze->getOperand(0);
      if (lo_narrow == I) return nullptr;

      auto extract_narrow_cands = [&](llvm::Value* v) -> std::vector<LowOperand> {
        std::vector<LowOperand> out;
        if (v == I) return out;
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
          out.push_back(LowOperand{nullptr, ci->getValue().zext(bw)});
          return out;
        }
        if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v);
            tr && tr->getOperand(0)->getType() == ity && tr->getOperand(0) != I) {
          out.push_back(LowOperand{tr->getOperand(0), llvm::APInt::getZero(bw)});
        }
        return out;
      };

      if (auto* lo_add = llvm::dyn_cast<llvm::BinaryOperator>(lo_narrow);
          lo_add && lo_add->getOpcode() == llvm::Instruction::Add) {
        auto c0 = extract_narrow_cands(lo_add->getOperand(0));
        auto c1 = extract_narrow_cands(lo_add->getOperand(1));
        for (const auto& a : c0) {
          for (const auto& b : c1) {
            lo_pairs.emplace_back(a, b);
          }
        }
      }
    } else {
      return nullptr;
    }

    if (lo_pairs.empty()) return nullptr;

    bool has_outer_hi_mask = false;
    llvm::Value* hi_unmasked = hi_val;
    {
      llvm::Value* inner = nullptr;
      const llvm::APInt* hm = nullptr;
      if (match(hi_val, m_c_And(m_Value(inner), m_APInt(hm)))) {
        if (*hm != hi_mask) return nullptr;
        has_outer_hi_mask = true;
        hi_unmasked = inner;
      }
    }

    auto emit_result = [&](const LowOperand& op_a, const llvm::APInt& c_hi_a, const LowOperand& op_b,
                           const llvm::APInt& c_hi_b) -> llvm::Value* {
      if ((!op_a.is_const() && op_a.val == I) || (!op_b.is_const() && op_b.val == I)) return nullptr;
      llvm::APInt full_a = op_a.is_const() ? (c_hi_a | op_a.const_lo) : llvm::APInt::getZero(bw);
      llvm::APInt full_b = op_b.is_const() ? (c_hi_b | op_b.const_lo) : llvm::APInt::getZero(bw);
      if (op_a.is_const() && full_a.isZero()) {
        return op_b.is_const() ? llvm::ConstantInt::get(ity, full_b) : op_b.val;
      }
      if (op_b.is_const() && full_b.isZero()) {
        return op_a.is_const() ? llvm::ConstantInt::get(ity, full_a) : op_a.val;
      }
      if (op_a.is_const() && !op_b.is_const()) {
        return B.CreateAdd(op_b.val, llvm::ConstantInt::get(ity, full_a));
      }
      llvm::Value* lhs = op_a.is_const() ? static_cast<llvm::Value*>(llvm::ConstantInt::get(ity, full_a)) : op_a.val;
      llvm::Value* rhs = op_b.is_const() ? static_cast<llvm::Value*>(llvm::ConstantInt::get(ity, full_b)) : op_b.val;
      return B.CreateAdd(lhs, rhs);
    };

    for (const auto& [op_a, op_b] : lo_pairs) {
      if (op_a.is_const() && op_b.is_const()) continue;

      auto matches_exact_low = [&](llvm::Value* rhs, const LowOperand& op, bool is_narrow) -> bool {
        if (!is_narrow) {
          if (op.is_const()) {
            const llvm::APInt* c = nullptr;
            return match(rhs, m_APInt(c)) && *c == op.const_lo;
          }
          const llvm::APInt* m = nullptr;
          if (match(rhs, m_c_And(m_Specific(op.val), m_APInt(m))) && *m == lo_mask) return true;
          if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(rhs)) {
            if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(ze->getOperand(0));
                tr && tr->getType()->isIntegerTy(K) && tr->getOperand(0) == op.val) {
              return true;
            }
          }
          return rhs == op.val && has_masked_bits_zero(op.val, hi_mask);
        }
        if (op.is_const()) {
          const llvm::APInt* c = nullptr;
          return match(rhs, m_APInt(c)) && *c == op.const_lo.trunc(K);
        }
        if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(rhs); tr && tr->getOperand(0) == op.val) return true;
        if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(op.val); ze && ze->getOperand(0) == rhs) return true;
        return false;
      };

      auto match_carry_pred = [&](llvm::Value* cond, bool expect_carry) -> bool {
        if (!cond || !cond->getType()->isIntegerTy(1)) return false;
        for (int depth = 0; depth < 4; ++depth) {
          llvm::Value* inner = nullptr;
          if (match(cond, m_Not(m_Value(inner)))) {
            cond = inner;
            expect_carry = !expect_carry;
          } else {
            break;
          }
        }
        auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cond);
        if (!ic) return false;
        bool is_narrow = false;
        llvm::ICmpInst::Predicate pred = ic->getPredicate();
        llvm::Value* other = nullptr;
        llvm::Value* lhs = ic->getOperand(0);
        llvm::Value* rhs = ic->getOperand(1);
        if (lhs == lo_val) {
          other = rhs;
        } else if (rhs == lo_val) {
          pred = llvm::ICmpInst::getSwappedPredicate(pred);
          other = lhs;
        } else if (lo_narrow && lhs == lo_narrow) {
          is_narrow = true;
          other = rhs;
        } else if (lo_narrow && rhs == lo_narrow) {
          is_narrow = true;
          pred = llvm::ICmpInst::getSwappedPredicate(pred);
          other = lhs;
        } else {
          return false;
        }

        if ((expect_carry && pred == llvm::ICmpInst::ICMP_EQ) || (!expect_carry && pred == llvm::ICmpInst::ICMP_NE)) {
          const llvm::APInt* zero_c = nullptr;
          return match(other, m_APInt(zero_c)) && zero_c->isZero() && (op_a.is_const_one() || op_b.is_const_one());
        }
        if (expect_carry) {
          if (pred != llvm::ICmpInst::ICMP_ULT) return false;
        } else {
          if (pred != llvm::ICmpInst::ICMP_UGE) return false;
        }
        return matches_exact_low(other, op_a, is_narrow) || matches_exact_low(other, op_b, is_narrow);
      };

      // Form 1: in-place high-limb sum, masked by hi_mask or unmasked when all summands have low K bits zero.
      {
        auto match_carry_term_form1 = [&](llvm::Value* v, llvm::APInt& out_extra_c_hi) -> bool {
          if (auto* si = llvm::dyn_cast<llvm::SelectInst>(v)) {
            const llvm::APInt *tv = nullptr, *fv = nullptr;
            if (match(si->getTrueValue(), m_APInt(tv)) && match(si->getFalseValue(), m_APInt(fv))) {
              if ((*fv & lo_mask).isZero() && *tv == (*fv + pow_k) && match_carry_pred(si->getCondition(), true)) {
                out_extra_c_hi = *fv;
                return true;
              }
              if ((*tv & lo_mask).isZero() && *fv == (*tv + pow_k) && match_carry_pred(si->getCondition(), false)) {
                out_extra_c_hi = *tv;
                return true;
              }
            }
            return false;
          }
          llvm::Value* cond = nullptr;
          const llvm::APInt* c = nullptr;
          if (match(v, m_Shl(m_ZExt(m_Value(cond)), m_APInt(c))) && cond->getType()->isIntegerTy(1) &&
              *c == llvm::APInt(bw, K) && match_carry_pred(cond, true)) {
            out_extra_c_hi = llvm::APInt::getZero(bw);
            return true;
          }
          if (match(v, m_c_Mul(m_ZExt(m_Value(cond)), m_APInt(c))) && cond->getType()->isIntegerTy(1) && *c == pow_k &&
              match_carry_pred(cond, true)) {
            out_extra_c_hi = llvm::APInt::getZero(bw);
            return true;
          }
          return false;
        };

        auto match_hi_limb_form1 = [&](llvm::Value* term, const LowOperand& op, bool& out_low_zero,
                                       llvm::APInt& out_c_hi) -> bool {
          if (op.is_const()) {
            const llvm::APInt* c = nullptr;
            if (!match(term, m_APInt(c)) || !(*c & lo_mask).isZero()) return false;
            out_low_zero = true;
            out_c_hi = *c;
            return true;
          }
          if (term == op.val) {
            out_low_zero = has_masked_bits_zero(op.val, lo_mask);
            out_c_hi = llvm::APInt::getZero(bw);
            return true;
          }
          const llvm::APInt* m = nullptr;
          if (match(term, m_c_And(m_Specific(op.val), m_APInt(m))) && *m == hi_mask) {
            out_low_zero = true;
            out_c_hi = llvm::APInt::getZero(bw);
            return true;
          }
          return false;
        };

        for (const auto& terms : collect_add_splits(hi_unmasked)) {
          for (size_t ci = 0; ci < terms.size(); ++ci) {
            llvm::APInt extra_c_hi;
            if (!match_carry_term_form1(terms[ci], extra_c_hi)) continue;
            std::vector<llvm::Value*> rem;
            rem.reserve(terms.size() - 1);
            for (size_t j = 0; j < terms.size(); ++j) {
              if (j != ci) rem.push_back(terms[j]);
            }
            if (rem.size() == 1) {
              auto try_single = [&](const LowOperand& present, const LowOperand& omitted,
                                    bool swapped) -> llvm::Value* {
                bool p_low_zero = false;
                llvm::APInt p_c_hi;
                if (!match_hi_limb_form1(rem[0], present, p_low_zero, p_c_hi)) return nullptr;
                if (!has_outer_hi_mask && !p_low_zero) return nullptr;
                llvm::APInt o_c_hi = llvm::APInt::getZero(bw);
                if (omitted.is_const()) {
                  o_c_hi = extra_c_hi;
                } else {
                  if (!extra_c_hi.isZero() || !has_masked_bits_zero(omitted.val, hi_mask)) return nullptr;
                }
                return swapped ? emit_result(omitted, o_c_hi, present, p_c_hi)
                               : emit_result(present, p_c_hi, omitted, o_c_hi);
              };
              if (auto* r = try_single(op_a, op_b, false)) return r;
              if (auto* r = try_single(op_b, op_a, true)) return r;
            } else if (rem.size() == 2 && extra_c_hi.isZero()) {
              auto try_pair = [&](llvm::Value* ta, llvm::Value* tb) -> llvm::Value* {
                bool a_low_zero = false, b_low_zero = false;
                llvm::APInt a_c_hi, b_c_hi;
                if (!match_hi_limb_form1(ta, op_a, a_low_zero, a_c_hi)) return nullptr;
                if (!match_hi_limb_form1(tb, op_b, b_low_zero, b_c_hi)) return nullptr;
                unsigned unmasked = (!a_low_zero ? 1u : 0u) + (!b_low_zero ? 1u : 0u);
                if (has_outer_hi_mask ? (unmasked > 1u) : (unmasked > 0u)) return nullptr;
                return emit_result(op_a, a_c_hi, op_b, b_c_hi);
              };
              if (auto* r = try_pair(rem[0], rem[1])) return r;
              if (auto* r = try_pair(rem[1], rem[0])) return r;
            }
          }
        }
      }

      // Form 2: shifted high-limb ADD+ADC (`shl (add (lshr %x, K), (lshr %y, K), carry), K`).
      {
        llvm::Value* shifted_src = nullptr;
        const llvm::APInt* sh_amt = nullptr;
        if (match(hi_unmasked, m_Shl(m_Value(shifted_src), m_APInt(sh_amt))) && *sh_amt == llvm::APInt(bw, K)) {
          bool is_narrow_hi = false;
          llvm::Value* hi_sum = shifted_src;
          unsigned sum_bw = bw;
          if (auto* ci = llvm::dyn_cast<llvm::CastInst>(shifted_src);
              ci && (ci->getOpcode() == llvm::Instruction::ZExt || ci->getOpcode() == llvm::Instruction::SExt) &&
              ci->getSrcTy()->isIntegerTy(bw - K)) {
            is_narrow_hi = true;
            hi_sum = ci->getOperand(0);
            sum_bw = bw - K;
          }

          auto to_wide_c_hi = [&](const llvm::APInt& shifted_c) -> llvm::APInt {
            llvm::APInt wide = (sum_bw < bw) ? shifted_c.zext(bw) : shifted_c;
            return wide.shl(K);
          };

          auto match_carry_term_form2 = [&](llvm::Value* v, llvm::APInt& out_extra_sh) -> bool {
            if (sum_bw == 1 && v->getType()->isIntegerTy(1) && match_carry_pred(v, true)) {
              out_extra_sh = llvm::APInt::getZero(sum_bw);
              return true;
            }
            llvm::Value* cond = nullptr;
            if (match(v, m_ZExt(m_Value(cond))) && cond->getType()->isIntegerTy(1) && match_carry_pred(cond, true)) {
              out_extra_sh = llvm::APInt::getZero(sum_bw);
              return true;
            }
            if (auto* si = llvm::dyn_cast<llvm::SelectInst>(v)) {
              const llvm::APInt *tv = nullptr, *fv = nullptr;
              llvm::APInt one(sum_bw, 1);
              if (match(si->getTrueValue(), m_APInt(tv)) && match(si->getFalseValue(), m_APInt(fv))) {
                if (*tv == (*fv + one) && match_carry_pred(si->getCondition(), true)) {
                  out_extra_sh = *fv;
                  return true;
                }
                if (*fv == (*tv + one) && match_carry_pred(si->getCondition(), false)) {
                  out_extra_sh = *tv;
                  return true;
                }
              }
            }
            return false;
          };

          auto match_hi_limb_form2 = [&](llvm::Value* term, const LowOperand& op, llvm::APInt& out_c_hi) -> bool {
            if (op.is_const()) {
              const llvm::APInt* c = nullptr;
              if (!match(term, m_APInt(c))) return false;
              out_c_hi = to_wide_c_hi(*c);
              return true;
            }
            const llvm::APInt* rsh = nullptr;
            if (!is_narrow_hi) {
              if (match(term, m_LShr(m_Specific(op.val), m_APInt(rsh))) && *rsh == llvm::APInt(bw, K)) {
                out_c_hi = llvm::APInt::getZero(bw);
                return true;
              }
              return false;
            }
            if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(term)) {
              if (match(tr->getOperand(0), m_LShr(m_Specific(op.val), m_APInt(rsh))) && *rsh == llvm::APInt(bw, K)) {
                out_c_hi = llvm::APInt::getZero(bw);
                return true;
              }
            }
            return false;
          };

          for (const auto& terms : collect_add_splits(hi_sum)) {
            for (size_t ci = 0; ci < terms.size(); ++ci) {
              llvm::APInt extra_sh;
              if (!match_carry_term_form2(terms[ci], extra_sh)) continue;
              std::vector<llvm::Value*> rem;
              rem.reserve(terms.size() - 1);
              for (size_t j = 0; j < terms.size(); ++j) {
                if (j != ci) rem.push_back(terms[j]);
              }
              if (rem.size() == 1) {
                auto try_single = [&](const LowOperand& present, const LowOperand& omitted,
                                      bool swapped) -> llvm::Value* {
                  llvm::APInt p_c_hi;
                  if (!match_hi_limb_form2(rem[0], present, p_c_hi)) return nullptr;
                  llvm::APInt o_c_hi = llvm::APInt::getZero(bw);
                  if (omitted.is_const()) {
                    o_c_hi = to_wide_c_hi(extra_sh);
                  } else {
                    if (!extra_sh.isZero() || !has_masked_bits_zero(omitted.val, hi_mask)) return nullptr;
                  }
                  return swapped ? emit_result(omitted, o_c_hi, present, p_c_hi)
                                 : emit_result(present, p_c_hi, omitted, o_c_hi);
                };
                if (auto* r = try_single(op_a, op_b, false)) return r;
                if (auto* r = try_single(op_b, op_a, true)) return r;
              } else if (rem.size() == 2 && extra_sh.isZero()) {
                auto try_pair = [&](llvm::Value* ta, llvm::Value* tb) -> llvm::Value* {
                  llvm::APInt a_c_hi, b_c_hi;
                  if (!match_hi_limb_form2(ta, op_a, a_c_hi)) return nullptr;
                  if (!match_hi_limb_form2(tb, op_b, b_c_hi)) return nullptr;
                  return emit_result(op_a, a_c_hi, op_b, b_c_hi);
                };
                if (auto* r = try_pair(rem[0], rem[1])) return r;
                if (auto* r = try_pair(rem[1], rem[0])) return r;
              }
            }
          }
        }
      }
    }
    return nullptr;
  };

  llvm::Value* op0 = root->getOperand(0);
  llvm::Value* op1 = root->getOperand(1);
  if (auto* r = try_ordered(op0, op1)) return r;
  return try_ordered(op1, op0);
}

// Recombines 2-limb split constant multiplies:
//   Case 1: `add (mul (lshr X, k), C_hi), (mul (and X, (1<<k)-1), C_lo)` -> `mul X, C_lo`
//   Case 2: `X == shl(Y, s)` (`0 < s < k`) and low limb is `or(and(X, mask), low_part)` with
//           all bits `>= s` of `low_part` proven zero -> `mul (or X, low_part), C_lo`
// for arbitrary width `2 <= W <= 128`, `1 <= k < W`, and `C_hi == C_lo << k (mod 2^W)`.
llvm::Value* try_simplify_split_mul(llvm::Instruction* I, const llvm::DataLayout& dl, const llvm::DominatorTree& DT,
                                    llvm::IRBuilder<>& B, bool* out_created_freeze) {
  auto* root = llvm::dyn_cast<llvm::BinaryOperator>(I);
  if (!root || root->getOpcode() != llvm::Instruction::Add) return nullptr;
  llvm::Type* ity = root->getType();
  if (!ity->isIntegerTy()) return nullptr;
  const unsigned bw = ity->getIntegerBitWidth();
  if (bw < 2 || bw > 128) return nullptr;

  auto try_ordered = [&](llvm::Value* hi_side, llvm::Value* lo_side) -> llvm::Value* {
    auto* hi_mul = llvm::dyn_cast<llvm::BinaryOperator>(hi_side);
    auto* lo_mul = llvm::dyn_cast<llvm::BinaryOperator>(lo_side);
    if (!hi_mul || hi_mul->getOpcode() != llvm::Instruction::Mul) return nullptr;
    if (!lo_mul || lo_mul->getOpcode() != llvm::Instruction::Mul) return nullptr;

    llvm::Value* hi_v = nullptr;
    const llvm::APInt* c_hi = nullptr;
    if (!match(hi_mul, m_c_Mul(m_Value(hi_v), m_APInt(c_hi)))) return nullptr;

    llvm::Value* lo_v = nullptr;
    const llvm::APInt* c_lo = nullptr;
    if (!match(lo_mul, m_c_Mul(m_Value(lo_v), m_APInt(c_lo)))) return nullptr;

    auto* hi_lshr = llvm::dyn_cast<llvm::BinaryOperator>(hi_v);
    if (!hi_lshr || hi_lshr->getOpcode() != llvm::Instruction::LShr) return nullptr;
    llvm::Value* X = hi_lshr->getOperand(0);
    const llvm::APInt* k_ap = nullptr;
    if (!X || X == I || llvm::isa<llvm::Constant>(X) || !match(hi_lshr->getOperand(1), m_APInt(k_ap))) return nullptr;
    if (!k_ap->ugt(0) || !k_ap->ult(bw)) return nullptr;
    const unsigned k = static_cast<unsigned>(k_ap->getZExtValue());
    if (*c_hi != c_lo->shl(k)) return nullptr;

    const llvm::APInt lo_mask = llvm::APInt::getLowBitsSet(bw, k);
    const bool x_not_undef = llvm::isGuaranteedNotToBeUndef(X, /*AC=*/nullptr, I, &DT);

    // Case 1: `lo_v == and(X, (1<<k)-1)`.
    if (auto* lo_and = llvm::dyn_cast<llvm::BinaryOperator>(lo_v);
        lo_and && lo_and->getOpcode() == llvm::Instruction::And) {
      const llvm::APInt* mask_ap = nullptr;
      if (match(lo_and, m_c_And(m_Specific(X), m_APInt(mask_ap))) && *mask_ap == lo_mask) {
        if (!x_not_undef &&
            (!hi_mul->hasOneUse() || !lo_mul->hasOneUse() || !hi_lshr->hasOneUse() || !lo_and->hasOneUse())) {
          return nullptr;
        }
        llvm::Value* safe_x = X;
        // Multiplication by any odd constant is a bijection mod 2^W, so `mul undef, odd` can fold
        // back to `undef` whereas the split `lshr`/`and` limbs always yield a concrete value.
        if (!x_not_undef && (*c_lo)[0]) {
          safe_x = B.CreateFreeze(X, "mba.frz");
          if (out_created_freeze) *out_created_freeze = true;
        }
        return B.CreateMul(safe_x, llvm::ConstantInt::get(ity, *c_lo));
      }
    }

    // Case 2: `X == shl(Y, s)` (`0 < s < k`) and `lo_v == or(and(X, lo_mask [& ~low_s_mask]), low_part)`
    // where `low_part` has all bits `>= s` proven zero via `KnownBits`.
    llvm::Value* Y = nullptr;
    const llvm::APInt* s_ap = nullptr;
    if (match(X, m_Shl(m_Value(Y), m_APInt(s_ap))) && s_ap->ugt(0) && s_ap->ult(k)) {
      const unsigned s = static_cast<unsigned>(s_ap->getZExtValue());
      const llvm::APInt shifted_lo_mask = llvm::APInt::getBitsSet(bw, s, k);
      if (auto* lo_or = llvm::dyn_cast<llvm::BinaryOperator>(lo_v);
          lo_or && lo_or->getOpcode() == llvm::Instruction::Or) {
        auto try_or_side = [&](llvm::Value* masked_op, llvm::Value* low_part) -> llvm::Value* {
          auto* lo_and = llvm::dyn_cast<llvm::BinaryOperator>(masked_op);
          if (!lo_and || lo_and->getOpcode() != llvm::Instruction::And || !low_part || low_part == I) return nullptr;
          const llvm::APInt* mask_ap = nullptr;
          if (!match(lo_and, m_c_And(m_Specific(X), m_APInt(mask_ap)))) return nullptr;
          if (*mask_ap != shifted_lo_mask && *mask_ap != lo_mask) return nullptr;
#if LLVM_VERSION_MAJOR >= 22
          const llvm::KnownBits kb = llvm::computeKnownBits(low_part, dl, /*AC=*/nullptr, I, &DT);
#else
          const llvm::KnownBits kb = llvm::computeKnownBits(low_part, dl, /*Depth=*/0, /*AC=*/nullptr, I, &DT);
#endif
          if (kb.hasConflict() || kb.countMinLeadingZeros() < bw - s) return nullptr;
          if (!x_not_undef && (!hi_mul->hasOneUse() || !lo_mul->hasOneUse() || !hi_lshr->hasOneUse() ||
                               !lo_or->hasOneUse() || !lo_and->hasOneUse())) {
            return nullptr;
          }
          llvm::Value* combined = B.CreateOr(X, low_part);
          return B.CreateMul(combined, llvm::ConstantInt::get(ity, *c_lo));
        };
        if (auto* r = try_or_side(lo_or->getOperand(0), lo_or->getOperand(1))) return r;
        if (auto* r = try_or_side(lo_or->getOperand(1), lo_or->getOperand(0))) return r;
      }
    }

    return nullptr;
  };

  if (auto* r = try_ordered(root->getOperand(0), root->getOperand(1))) return r;
  return try_ordered(root->getOperand(1), root->getOperand(0));
}

// Dominator-scoped associative/commutative/idempotent CSE for plain `or i1` and `and i1` trees.
// Skips `or disjoint i1` (distinct poison semantics) and never conflates `select i1` with `and`/`or`.
uint32_t cse_assoc_i1_logic(llvm::Function& F, const llvm::DominatorTree& DT) {
  if (F.empty() || !DT.getRootNode()) return 0;
  constexpr size_t kMaxAssocLeaves = 32;
  using LeafVec = std::vector<llvm::Value*>;

  std::unordered_map<llvm::Value*, LeafVec> or_leaves;
  std::unordered_map<llvm::Value*, LeafVec> and_leaves;
  std::map<LeafVec, llvm::Value*> seen_or;
  std::map<LeafVec, llvm::Value*> seen_and;

  struct Frame {
    const llvm::DomTreeNode* node = nullptr;
    llvm::DomTreeNode::const_iterator next_child;
    bool visited = false;
    std::vector<LeafVec> added_or;
    std::vector<LeafVec> added_and;
  };

  uint32_t changed = 0;
  std::vector<Frame> stack;
  const llvm::DomTreeNode* root = DT.getRootNode();
  stack.push_back(Frame{root, root->begin(), false, {}, {}});

  while (!stack.empty()) {
    Frame& fr = stack.back();
    if (!fr.visited) {
      fr.visited = true;
      llvm::BasicBlock* bb = fr.node->getBlock();
      for (auto it = bb->begin(), end = bb->end(); it != end;) {
        llvm::Instruction& inst = *it++;
        auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&inst);
        if (!bo || !bo->getType()->isIntegerTy(1)) continue;
        const bool is_or = (bo->getOpcode() == llvm::Instruction::Or);
        const bool is_and = (bo->getOpcode() == llvm::Instruction::And);
        if (!is_or && !is_and) continue;
        if (is_or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint()) continue;

        auto& lmap = is_or ? or_leaves : and_leaves;
        auto& smap = is_or ? seen_or : seen_and;
        auto& added = is_or ? fr.added_or : fr.added_and;

        LeafVec lv;
        bool too_large = false;
        for (unsigned oi = 0; oi < 2; ++oi) {
          llvm::Value* op = bo->getOperand(oi);
          auto lit = lmap.find(op);
          bool can_expand = false;
          if (lit != lmap.end()) {
            auto* op_inst = llvm::dyn_cast<llvm::Instruction>(op);
            if (op_inst && op_inst->hasOneUse() && op_inst->getParent() == bb) {
              can_expand = true;
            } else {
              can_expand = true;
              for (llvm::Value* leaf : lit->second) {
                if (!llvm::isGuaranteedNotToBeUndefOrPoison(leaf, /*AC=*/nullptr, bo, &DT)) {
                  can_expand = false;
                  break;
                }
              }
            }
          }
          if (can_expand) {
            if (lv.size() + lit->second.size() > kMaxAssocLeaves) {
              too_large = true;
              break;
            }
            lv.insert(lv.end(), lit->second.begin(), lit->second.end());
          } else {
            if (lv.size() + 1 > kMaxAssocLeaves) {
              too_large = true;
              break;
            }
            lv.push_back(op);
          }
        }
        if (too_large || lv.empty()) continue;

        std::sort(lv.begin(), lv.end());
        lv.erase(std::unique(lv.begin(), lv.end()), lv.end());

        if (lv.size() == 1) {
          if (llvm::isGuaranteedNotToBeUndefOrPoison(lv[0], /*AC=*/nullptr, bo, &DT)) {
            bo->replaceAllUsesWith(lv[0]);
            bo->eraseFromParent();
            ++changed;
          }
          continue;
        }
        if (auto sit = smap.find(lv); sit != smap.end() && sit->second != bo) {
          bo->replaceAllUsesWith(sit->second);
          bo->eraseFromParent();
          ++changed;
          continue;
        }
        smap.emplace(lv, bo);
        added.push_back(lv);
        lmap.emplace(bo, std::move(lv));
      }
    }

    if (fr.next_child != fr.node->end()) {
      const llvm::DomTreeNode* child = *fr.next_child++;
      stack.push_back(Frame{child, child->begin(), false, {}, {}});
    } else {
      for (const LeafVec& k : fr.added_or)
        seen_or.erase(k);
      for (const LeafVec& k : fr.added_and)
        seen_and.erase(k);
      stack.pop_back();
    }
  }
  return changed;
}

// Un-encodes natural-loop affine induction variables stepped by a large constant `|STEP| > 64`
// when a full-width user multiplies `%iv` by an odd unit `K` yielding small step `S = K * STEP`
// in `[-64, 64] \ {0}` (normalized to `[1, 64]`): introduces `%u = %iv * K` stepping by `S`,
// rewrites full-width `mul %iv, C` and `trunc %iv` users directly, and decodes remaining uses
// via `%u * K^-1`.
uint32_t unencode_odd_mul_loop_ivs(llvm::Function& F, const llvm::DominatorTree& DT) {
  if (F.empty() || !DT.getRootNode()) return 0;

  auto is_safe_edge_pred = [&](llvm::BasicBlock* pred) -> bool {
    if (!pred || !DT.isReachableFromEntry(pred)) return false;
    llvm::Instruction* term = pred->getTerminator();
    return term && (llvm::isa<llvm::BranchInst>(term) || llvm::isa<llvm::SwitchInst>(term));
  };

  llvm::SmallVector<llvm::PHINode*, 16> cand_phis;
  for (auto& BB : F) {
    if (!DT.isReachableFromEntry(&BB) || BB.isEHPad() || BB.getFirstInsertionPt() == BB.end()) continue;
    for (llvm::PHINode& phi : BB.phis()) {
      if (phi.getType()->isIntegerTy() && phi.getNumIncomingValues() >= 2) {
        unsigned bw = phi.getType()->getIntegerBitWidth();
        if (bw >= 8 && bw <= 128) {
          cand_phis.push_back(&phi);
        }
      }
    }
  }

  uint32_t changed = 0;
  for (llvm::PHINode* phi : cand_phis) {
    llvm::BasicBlock* header = phi->getParent();
    llvm::Type* ity = phi->getType();
    const unsigned bw = ity->getIntegerBitWidth();

    unsigned back_edge_count = 0;
    unsigned back_idx = 0;
    llvm::BasicBlock* back_bb = nullptr;
    llvm::Value* step_val = nullptr;
    bool all_edges_safe = true;
    unsigned preheader_edges = 0;
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      llvm::BasicBlock* pred = phi->getIncomingBlock(i);
      if (!is_safe_edge_pred(pred)) {
        all_edges_safe = false;
        break;
      }
      if (DT.dominates(header, pred)) {
        ++back_edge_count;
        back_idx = i;
        back_bb = pred;
        step_val = phi->getIncomingValue(i);
      } else {
        ++preheader_edges;
      }
    }
    if (!all_edges_safe || back_edge_count != 1 || preheader_edges == 0) continue;

    auto* step_inst = llvm::dyn_cast<llvm::Instruction>(step_val);
    if (!step_inst) continue;
    const llvm::APInt* step_c = nullptr;
    llvm::APInt effective_step;
    if (match(step_val, m_c_Add(m_Specific(phi), m_APInt(step_c)))) {
      effective_step = *step_c;
    } else if (match(step_val, m_Sub(m_Specific(phi), m_APInt(step_c)))) {
      effective_step = -(*step_c);
    } else {
      continue;
    }

    const llvm::APInt neg64(bw, static_cast<uint64_t>(-64), /*isSigned=*/true);
    const llvm::APInt pos64(bw, 64, /*isSigned=*/true);
    if (!(effective_step.slt(neg64) || effective_step.sgt(pos64))) continue;

    bool found = false;
    llvm::APInt best_K, best_S;
    for (llvm::User* u : phi->users()) {
      auto* mbo = llvm::dyn_cast<llvm::BinaryOperator>(u);
      if (!mbo || mbo->getOpcode() != llvm::Instruction::Mul || mbo->getType() != ity) continue;
      if (!mbo->getParent() || !DT.isReachableFromEntry(mbo->getParent())) continue;
      const llvm::APInt* k_ptr = nullptr;
      if (mbo->getOperand(0) == phi) {
        if (!match(mbo->getOperand(1), m_APInt(k_ptr))) continue;
      } else if (mbo->getOperand(1) == phi) {
        if (!match(mbo->getOperand(0), m_APInt(k_ptr))) continue;
      } else {
        continue;
      }
      llvm::APInt K = *k_ptr;
      if (!K.getLoBits(1).isOne() || K.isOne() || K.isAllOnes()) continue;
      llvm::APInt S = K * effective_step;
      if (S.isZero() || S.slt(neg64) || S.sgt(pos64)) continue;
      if (S.isNegative()) {
        K = -K;
        S = -S;
      }
      if (!found || S.ult(best_S) || (S == best_S && K.ult(best_K))) {
        found = true;
        best_K = std::move(K);
        best_S = std::move(S);
      }
    }
    if (!found) continue;

    const llvm::APInt K_inv = mod_inverse_odd(best_K);
    if (!(best_K * K_inv).isOne()) continue;

    llvm::PHINode* u_phi =
        llvm::PHINode::Create(ity, phi->getNumIncomingValues(), phi->getName() + ".unenc", phi->getIterator());
    llvm::DenseMap<llvm::BasicBlock*, llvm::Value*> pre_init_map;
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      if (i == back_idx) continue;
      llvm::BasicBlock* pre_bb = phi->getIncomingBlock(i);
      llvm::Value* inc = phi->getIncomingValue(i);
      llvm::Value* u_init = nullptr;
      if (auto it = pre_init_map.find(pre_bb); it != pre_init_map.end()) {
        u_init = it->second;
      } else {
        if (auto* init_ci = llvm::dyn_cast<llvm::ConstantInt>(inc)) {
          u_init = llvm::ConstantInt::get(ity, init_ci->getValue() * best_K);
        } else {
          llvm::IRBuilder<> PB(pre_bb->getTerminator());
          u_init = PB.CreateMul(inc, llvm::ConstantInt::get(ity, best_K));
        }
        pre_init_map[pre_bb] = u_init;
      }
      u_phi->addIncoming(u_init, pre_bb);
    }

    llvm::IRBuilder<> BackB(back_bb->getTerminator());
    llvm::Value* u_next = BackB.CreateAdd(u_phi, llvm::ConstantInt::get(ity, best_S));
    u_phi->addIncoming(u_next, back_bb);

    llvm::SmallVector<llvm::Instruction*, 8> direct_users;
    for (llvm::User* u : phi->users()) {
      if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
        if (std::find(direct_users.begin(), direct_users.end(), ui) == direct_users.end()) {
          direct_users.push_back(ui);
        }
      }
    }
    for (llvm::Instruction* ui : direct_users) {
      if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(ui);
          tr && tr->getOperand(0) == phi && tr->getType()->isIntegerTy()) {
        const unsigned n = tr->getType()->getIntegerBitWidth();
        llvm::IRBuilder<> TB(tr);
        llvm::Value* u_tr = TB.CreateTrunc(u_phi, tr->getType());
        const llvm::APInt k_inv_n = K_inv.trunc(n);
        llvm::Value* repl = k_inv_n.isOne() ? u_tr : TB.CreateMul(u_tr, llvm::ConstantInt::get(tr->getType(), k_inv_n));
        tr->replaceAllUsesWith(repl);
        tr->eraseFromParent();
      } else if (auto* mbo = llvm::dyn_cast<llvm::BinaryOperator>(ui);
                 mbo && mbo->getOpcode() == llvm::Instruction::Mul && mbo->getType() == ity) {
        const llvm::APInt* c_ptr = nullptr;
        if (mbo->getOperand(0) == phi) {
          match(mbo->getOperand(1), m_APInt(c_ptr));
        } else if (mbo->getOperand(1) == phi) {
          match(mbo->getOperand(0), m_APInt(c_ptr));
        }
        if (c_ptr && !c_ptr->isZero()) {
          const llvm::APInt scaled = K_inv * (*c_ptr);
          llvm::IRBuilder<> MB(mbo);
          llvm::Value* repl = nullptr;
          if (scaled.isOne()) {
            repl = u_phi;
          } else if (scaled.isAllOnes()) {
            repl = MB.CreateNeg(u_phi);
          } else {
            repl = MB.CreateMul(u_phi, llvm::ConstantInt::get(ity, scaled));
          }
          mbo->replaceAllUsesWith(repl);
          mbo->eraseFromParent();
        }
      }
    }

    if (phi->hasOneUse() && *phi->user_begin() == step_inst && step_inst->hasOneUse() &&
        *step_inst->user_begin() == phi) {
      phi->replaceAllUsesWith(llvm::PoisonValue::get(ity));
      phi->eraseFromParent();
      step_inst->eraseFromParent();
    } else {
      llvm::IRBuilder<> HB(header, header->getFirstInsertionPt());
      llvm::Value* iv_decoded = HB.CreateMul(u_phi, llvm::ConstantInt::get(ity, K_inv));
      phi->replaceAllUsesWith(iv_decoded);
      phi->eraseFromParent();
      if (step_inst->use_empty()) step_inst->eraseFromParent();
      if (auto* d_inst = llvm::dyn_cast<llvm::Instruction>(iv_decoded); d_inst && d_inst->use_empty()) {
        d_inst->eraseFromParent();
      }
    }
    ++changed;
  }
  return changed;
}

}  // namespace karyo::passes::mba_detail
