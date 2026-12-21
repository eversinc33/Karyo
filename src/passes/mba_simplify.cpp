#include <karyo/llvm_passes.hpp>

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <deque>
#include <functional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo {

namespace {

using namespace llvm::PatternMatch;

bool same_pair(llvm::Value* a, llvm::Value* b, llvm::Value* c, llvm::Value* d) {
  return (a == c && b == d) || (a == d && b == c);
}

bool match_2x(llvm::Value* v, llvm::Value*& inner) {
  if (match(v, m_Shl(m_Value(inner), m_SpecificInt(1)))) return true;
  if (match(v, m_c_Mul(m_Value(inner), m_SpecificInt(2)))) return true;
  llvm::Value *x = nullptr, *y = nullptr;
  if (match(v, m_Add(m_Value(x), m_Value(y))) && x == y) {
    inner = x;
    return true;
  }
  return false;
}

llvm::APInt mod_inverse_odd(const llvm::APInt& a) {
  unsigned bw = a.getBitWidth();
  llvm::APInt inv(bw, 1);
  llvm::APInt two(bw, 2);
  for (unsigned bits = 1; bits < bw; bits *= 2) {
    inv = inv * (two - a * inv);
  }
  return inv;
}

// Match `v == out_x * out_a + out_b (mod 2^w)` with odd `out_a` (a unit in Z/2^wZ).
bool match_odd_affine(llvm::Value* v, llvm::Value*& out_x, llvm::APInt& out_a, llvm::APInt& out_b) {
  if (!v || !v->getType()->isIntegerTy()) return false;
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw < 2 || bw > 128) return false;
  llvm::Value* x = nullptr;
  const llvm::APInt *c = nullptr, *k = nullptr;
  if (match(v, m_c_Mul(m_Value(x), m_APInt(c))) && c->getLoBits(1).isOne() && !c->isOne()) {
    out_x = x;
    out_a = *c;
    out_b = llvm::APInt::getZero(bw);
    return true;
  }
  if (match(v, m_c_Add(m_c_Mul(m_Value(x), m_APInt(c)), m_APInt(k))) && c->getLoBits(1).isOne()) {
    out_x = x;
    out_a = *c;
    out_b = *k;
    return true;
  }
  if (match(v, m_Sub(m_c_Mul(m_Value(x), m_APInt(c)), m_APInt(k))) && c->getLoBits(1).isOne()) {
    out_x = x;
    out_a = *c;
    out_b = -(*k);
    return true;
  }
  if (match(v, m_Sub(m_APInt(k), m_c_Mul(m_Value(x), m_APInt(c)))) && c->getLoBits(1).isOne()) {
    out_x = x;
    out_a = -(*c);
    out_b = *k;
    return true;
  }
  return false;
}

struct LinearForm {
  std::vector<std::pair<llvm::Value*, llvm::APInt>> terms;
  llvm::APInt const_term;
  bool had_duplicate_var = false;
};

LinearForm collect_linear(llvm::Value* root, unsigned bw, bool allow_multi_use_root) {
  LinearForm lf;
  lf.const_term = llvm::APInt::getZero(bw);
  std::vector<std::pair<llvm::Value*, llvm::APInt>> raw;

  std::function<void(llvm::Value*, llvm::APInt, int)> walk = [&](llvm::Value* v, llvm::APInt coeff, int depth) {
    if (coeff.isZero()) return;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      lf.const_term += coeff * ci->getValue();
      return;
    }
    if (depth < 8 && raw.size() < 24) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        bool expandable =
            (depth == 0 && allow_multi_use_root) || bo->hasOneUse() || bo->getOpcode() == llvm::Instruction::Mul;
        const bool is_disjoint_or =
            bo->getOpcode() == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint();
        if (expandable && (bo->getOpcode() == llvm::Instruction::Add || is_disjoint_or)) {
          walk(bo->getOperand(0), coeff, depth + 1);
          walk(bo->getOperand(1), coeff, depth + 1);
          return;
        }
        if (expandable && bo->getOpcode() == llvm::Instruction::Sub) {
          walk(bo->getOperand(0), coeff, depth + 1);
          walk(bo->getOperand(1), -coeff, depth + 1);
          return;
        }
        if (bo->getOpcode() == llvm::Instruction::Mul) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            walk(bo->getOperand(0), coeff * ci->getValue(), depth + 1);
            return;
          }
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            walk(bo->getOperand(1), coeff * ci->getValue(), depth + 1);
            return;
          }
        }
      }
    }
    raw.emplace_back(v, coeff);
  };
  walk(root, llvm::APInt(bw, 1), 0);

  for (auto& [val, coeff] : raw) {
    bool found = false;
    for (auto& [ev, ec] : lf.terms) {
      if (ev == val) {
        ec += coeff;
        lf.had_duplicate_var = true;
        found = true;
        break;
      }
    }
    if (!found) {
      lf.terms.emplace_back(val, coeff);
    }
  }
  return lf;
}

llvm::Value* build_linear(const LinearForm& lf, llvm::Type* ity, llvm::IRBuilder<>& B) {
  llvm::Value* acc = nullptr;
  auto add_term = [&](llvm::Value* v, const llvm::APInt& coeff) {
    if (coeff.isZero()) return;
    if (coeff.isOne()) {
      acc = acc ? B.CreateAdd(acc, v) : v;
    } else if (coeff.isAllOnes()) {
      acc = acc ? B.CreateSub(acc, v) : B.CreateNeg(v);
    } else {
      llvm::Value* prod = B.CreateMul(v, llvm::ConstantInt::get(ity, coeff));
      acc = acc ? B.CreateAdd(acc, prod) : prod;
    }
  };
  // Emit positive-coefficient terms first so `a - b` is preferred over `(-b) + a`.
  for (const auto& [v, c] : lf.terms) {
    if (!c.isZero() && !c.isAllOnes()) add_term(v, c);
  }
  for (const auto& [v, c] : lf.terms) {
    if (c.isAllOnes()) add_term(v, c);
  }
  if (!lf.const_term.isZero()) {
    llvm::Value* cv = llvm::ConstantInt::get(ity, lf.const_term);
    acc = acc ? B.CreateAdd(acc, cv) : cv;
  }
  if (!acc) {
    acc = llvm::ConstantInt::get(ity, 0);
  }
  return acc;
}

void normalize_linear(LinearForm& form) {
  form.terms.erase(
      std::remove_if(form.terms.begin(), form.terms.end(), [](const auto& kv) { return kv.second.isZero(); }),
      form.terms.end());
}

bool linear_forms_equal(const LinearForm& a, const LinearForm& b) {
  if (a.const_term != b.const_term || a.terms.size() != b.terms.size()) return false;
  for (const auto& [av, ac] : a.terms) {
    bool matched = false;
    for (const auto& [bv, bc] : b.terms) {
      if (av == bv && ac == bc) {
        matched = true;
        break;
      }
    }
    if (!matched) return false;
  }
  return true;
}

// Returns true if integer `a` and `b` are provably of opposite parity (LSB differs by 1),
// so their product `a * b` is always even (`(a * b) & 1 == 0`).
bool have_opposite_lsb(llvm::Value* a, llvm::Value* b) {
  auto decompose_lsb = [](llvm::Value* v, llvm::Value*& base, bool& flip) {
    base = v;
    flip = false;
    for (int depth = 0; depth < 4; ++depth) {
      llvm::Value* inner = nullptr;
      const llvm::APInt* c = nullptr;
      if (match(base, m_c_Xor(m_Value(inner), m_APInt(c)))) {
        if (c->getLoBits(1).isOne()) flip = !flip;
        base = inner;
      } else if (match(base, m_c_Add(m_Value(inner), m_APInt(c)))) {
        if (c->getLoBits(1).isOne()) flip = !flip;
        base = inner;
      } else if (match(base, m_Sub(m_Value(inner), m_APInt(c)))) {
        if (c->getLoBits(1).isOne()) flip = !flip;
        base = inner;
      } else if (match(base, m_Sub(m_APInt(c), m_Value(inner)))) {
        if (c->getLoBits(1).isOne()) flip = !flip;
        base = inner;
      } else {
        break;
      }
    }
  };
  llvm::Value *ba = nullptr, *bb = nullptr;
  bool fa = false, fb = false;
  decompose_lsb(a, ba, fa);
  decompose_lsb(b, bb, fb);
  return ba == bb && fa != fb;
}

bool is_even_consecutive_product(llvm::Value* v) {
  for (int depth = 0; depth < 4 && v; ++depth) {
    if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      if (ci->getOpcode() == llvm::Instruction::Trunc || ci->getOpcode() == llvm::Instruction::ZExt ||
          ci->getOpcode() == llvm::Instruction::SExt) {
        v = ci->getOperand(0);
        continue;
      }
    }
    break;
  }
  llvm::Value *a = nullptr, *b = nullptr;
  return match(v, m_Mul(m_Value(a), m_Value(b))) && have_opposite_lsb(a, b);
}

// Associative add/sub/xor/or/and MBA peepholes + odd-affine modular inverse.
llvm::Value* try_simplify_bitwise_and_affine(llvm::Instruction* I, llvm::IRBuilder<>& B) {
  // Consecutive-product parity opaque predicates: ((~x) * x) & 1 == 0, (x * (x +/- 1)) & 1 == 0.
  {
    llvm::Value* v = nullptr;
    if (match(I, m_c_And(m_Value(v), m_SpecificInt(1))) && is_even_consecutive_product(v)) {
      return llvm::ConstantInt::get(I->getType(), 0);
    }
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(I);
        tr && tr->getType()->isIntegerTy(1) && is_even_consecutive_product(tr->getOperand(0))) {
      return B.getFalse();
    }
  }
  // Associative add-tree MBA: (x ^ y) + 2*(x & y) -> x + y, (x | y) + (x & y) -> x + y.
  if (llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Add) {
    std::vector<llvm::Value*> terms;
    std::function<void(llvm::Value*, bool)> collect = [&](llvm::Value* v, bool is_root) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        if (bo->getOpcode() == llvm::Instruction::Add && (is_root || bo->hasOneUse())) {
          collect(bo->getOperand(0), false);
          collect(bo->getOperand(1), false);
          return;
        }
      }
      terms.push_back(v);
    };
    collect(I, true);

    for (size_t i = 0; i < terms.size(); ++i) {
      for (size_t j = 0; j < terms.size(); ++j) {
        if (i == j) continue;
        llvm::Value *x = nullptr, *y = nullptr, *inner = nullptr, *a = nullptr, *b = nullptr;
        bool is_xor_2and = match(terms[i], m_Xor(m_Value(x), m_Value(y))) && match_2x(terms[j], inner) &&
                           match(inner, m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b);
        bool is_or_and = !is_xor_2and && match(terms[i], m_Or(m_Value(x), m_Value(y))) &&
                         match(terms[j], m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b);
        if (is_xor_2and || is_or_and) {
          llvm::Value* acc = B.CreateAdd(x, y);
          for (size_t k = 0; k < terms.size(); ++k) {
            if (k == i || k == j) continue;
            acc = B.CreateAdd(acc, terms[k]);
          }
          return acc;
        }
      }
    }
  }

  // Sub-based linear MBA identities.
  llvm::Value *lhs = nullptr, *rhs = nullptr;
  if (match(I, m_Sub(m_Value(lhs), m_Value(rhs)))) {
    llvm::Value *x = nullptr, *y = nullptr, *inner = nullptr, *a = nullptr, *b = nullptr;
    if (match(lhs, m_Or(m_Value(x), m_Value(y))) && match(rhs, m_And(m_Value(a), m_Value(b))) &&
        same_pair(x, y, a, b)) {
      return B.CreateXor(x, y);
    }
    if (match_2x(lhs, inner) && match(inner, m_Or(m_Value(x), m_Value(y))) &&
        match(rhs, m_Xor(m_Value(a), m_Value(b))) && same_pair(x, y, a, b)) {
      return B.CreateAdd(x, y);
    }
    if (match(lhs, m_Add(m_Value(x), m_Value(y))) && match_2x(rhs, inner) &&
        match(inner, m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b)) {
      return B.CreateXor(x, y);
    }
    if (match(lhs, m_Xor(m_Value(x), m_Value(y))) && match_2x(rhs, inner) &&
        match(inner, m_c_And(m_Not(m_Value(a)), m_Value(b))) && same_pair(x, y, a, b)) {
      return B.CreateSub(a, b);
    }
  }

  // Disjoint-OR / XOR identities.
  if (llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Xor) {
    llvm::Value *op0 = I->getOperand(0), *op1 = I->getOperand(1);
    const llvm::APInt *c1 = nullptr, *c2 = nullptr;
    llvm::Value* v_inner = nullptr;
    if (match(op0, m_Xor(m_Value(v_inner), m_APInt(c1))) && match(op1, m_APInt(c2))) {
      return B.CreateXor(v_inner, llvm::ConstantInt::get(I->getType(), *c1 ^ *c2));
    }
    auto try_or_xor = [&](llvm::Value* or_side, llvm::Value* and_side) -> llvm::Value* {
      llvm::Value *x1 = nullptr, *x2 = nullptr;
      const llvm::APInt *m1 = nullptr, *m2 = nullptr, *k3 = nullptr;
      if (match(or_side, m_c_Or(m_And(m_Value(x2), m_APInt(m2)), m_APInt(k3))) &&
          match(and_side, m_And(m_Value(x1), m_APInt(m1))) && x1 == x2 && (*m2 & *k3).isZero()) {
        llvm::Value* merged_and = B.CreateAnd(x1, llvm::ConstantInt::get(I->getType(), *m1 ^ *m2));
        return B.CreateXor(merged_and, llvm::ConstantInt::get(I->getType(), *k3));
      }
      return nullptr;
    };
    if (auto* r = try_or_xor(op0, op1)) return r;
    if (auto* r = try_or_xor(op1, op0)) return r;
  }

  // ((x & m) ^ c1) | c2 -> (x & m) ^ (c1 | c2) when (m & c2) == 0.
  if (llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Or) {
    llvm::Value* x = nullptr;
    const llvm::APInt *m = nullptr, *c1 = nullptr, *c2 = nullptr;
    if (match(I, m_c_Or(m_Xor(m_And(m_Value(x), m_APInt(m)), m_APInt(c1)), m_APInt(c2))) && (*m & *c2).isZero()) {
      llvm::Value* xm = B.CreateAnd(x, llvm::ConstantInt::get(I->getType(), *m));
      return B.CreateXor(xm, llvm::ConstantInt::get(I->getType(), *c1 | *c2));
    }
  }

  // Odd-affine modular inverse on equality comparisons and LSB truncations.
  if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(I)) {
    if (ic->isEquality() && ic->getOperand(0)->getType()->isIntegerTy()) {
      llvm::Value* x = nullptr;
      llvm::APInt a, b;
      const llvm::APInt* rhs_c = nullptr;
      if (match(ic->getOperand(1), m_APInt(rhs_c)) && match_odd_affine(ic->getOperand(0), x, a, b)) {
        llvm::APInt inv_a = mod_inverse_odd(a);
        return B.CreateICmp(ic->getPredicate(), x, llvm::ConstantInt::get(x->getType(), (*rhs_c - b) * inv_a));
      }
      if (match(ic->getOperand(0), m_APInt(rhs_c)) && match_odd_affine(ic->getOperand(1), x, a, b)) {
        llvm::APInt inv_a = mod_inverse_odd(a);
        return B.CreateICmp(ic->getPredicate(), x, llvm::ConstantInt::get(x->getType(), (*rhs_c - b) * inv_a));
      }
    }
    return nullptr;
  }

  if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(I)) {
    if (tr->getType()->isIntegerTy(1)) {
      llvm::Value* x = nullptr;
      const llvm::APInt* c = nullptr;
      if (match(tr->getOperand(0), m_c_Mul(m_Value(x), m_APInt(c))) && c->getLoBits(1).isOne()) {
        return B.CreateTrunc(x, tr->getType());
      }
    }
    return nullptr;
  }

  // Masked two's-complement & odd-mul LSB identities.
  if (llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::And) {
    llvm::Value *y = nullptr, *z = nullptr, *x = nullptr;
    const llvm::APInt *c = nullptr, *m = nullptr, *mask2 = nullptr, *k = nullptr;
    if (match(I, m_And(m_Sub(m_APInt(c), m_Value(y)), m_APInt(m))) && c->isNegative()) {
      llvm::APInt not_c = ~(*c);
      llvm::Value* add_v = B.CreateAdd(y, llvm::ConstantInt::get(I->getType(), not_c));
      llvm::Value* masked = B.CreateAnd(add_v, llvm::ConstantInt::get(I->getType(), *m));
      return B.CreateXor(masked, llvm::ConstantInt::get(I->getType(), *m));
    }
    if (match(I, m_And(m_Add(m_And(m_Value(z), m_APInt(mask2)), m_APInt(k)), m_APInt(m)))) {
      llvm::APInt inv_m2 = ~(*mask2);
      if ((inv_m2 + 1).isPowerOf2() && (*k & inv_m2).isZero() && (*m & inv_m2).isZero()) {
        llvm::Value* add_v = B.CreateAdd(z, llvm::ConstantInt::get(I->getType(), *k));
        return B.CreateAnd(add_v, llvm::ConstantInt::get(I->getType(), *m));
      }
    }
    if (match(I, m_c_And(m_c_Mul(m_Value(x), m_APInt(c)), m_SpecificInt(1))) && c->getLoBits(1).isOne()) {
      return B.CreateAnd(x, llvm::ConstantInt::get(I->getType(), 1));
    }
  }

  return nullptr;
}

// Recombine same-condition/inverted-condition selects or distribute add/sub into single-use selects.
llvm::Value* try_simplify_select_linear(llvm::Instruction* I, LinearForm& lf, unsigned bw, llvm::Type* ity,
                                        llvm::IRBuilder<>& B) {
  if (lf.terms.size() >= 2) {
    auto combine_scaled_arms = [&](llvm::Value* a, const llvm::APInt& ca, llvm::Value* b,
                                   const llvm::APInt& cb) -> std::pair<LinearForm, bool> {
      LinearForm la = collect_linear(a, bw, true);
      LinearForm lb = collect_linear(b, bw, true);
      LinearForm out;
      out.const_term = ca * la.const_term + cb * lb.const_term;
      for (const auto& [av, ac] : la.terms) {
        llvm::APInt sc = ca * ac;
        if (!sc.isZero()) out.terms.emplace_back(av, sc);
      }
      bool cancelled = false;
      for (const auto& [bv, bc] : lb.terms) {
        llvm::APInt sc = cb * bc;
        if (sc.isZero()) continue;
        bool found = false;
        for (auto& [ov, oc] : out.terms) {
          if (ov == bv) {
            oc += sc;
            if (oc.isZero()) cancelled = true;
            found = true;
            break;
          }
        }
        if (!found) out.terms.emplace_back(bv, sc);
      }
      normalize_linear(out);
      return {std::move(out), cancelled};
    };

    for (size_t i = 0; i < lf.terms.size(); ++i) {
      if (lf.terms[i].second.isZero()) continue;
      auto* s0 = llvm::dyn_cast<llvm::SelectInst>(lf.terms[i].first);
      if (!s0 || !s0->getCondition()->getType()->isIntegerTy(1)) continue;
      for (size_t j = i + 1; j < lf.terms.size(); ++j) {
        if (lf.terms[j].second.isZero()) continue;
        auto* s1 = llvm::dyn_cast<llvm::SelectInst>(lf.terms[j].first);
        if (!s1 || !s1->getCondition()->getType()->isIntegerTy(1)) continue;
        llvm::Value* c0 = s0->getCondition();
        llvm::Value* c1 = s1->getCondition();
        bool inverted = false;
        if (c0 != c1) {
          if (match(c1, m_Not(m_Specific(c0))) || match(c0, m_Not(m_Specific(c1)))) {
            inverted = true;
          } else {
            continue;
          }
        }
        llvm::Value* t1 = inverted ? s1->getFalseValue() : s1->getTrueValue();
        llvm::Value* f1 = inverted ? s1->getTrueValue() : s1->getFalseValue();
        auto [lf_true, c_true] = combine_scaled_arms(s0->getTrueValue(), lf.terms[i].second, t1, lf.terms[j].second);
        auto [lf_false, c_false] = combine_scaled_arms(s0->getFalseValue(), lf.terms[i].second, f1, lf.terms[j].second);

        if (linear_forms_equal(lf_true, lf_false)) {
          lf.terms[i].second = llvm::APInt::getZero(bw);
          lf.terms[j].second = llvm::APInt::getZero(bw);
          lf.const_term += lf_true.const_term;
          for (const auto& [tv, tc] : lf_true.terms) {
            bool found = false;
            for (auto& [ev, ec] : lf.terms) {
              if (ev == tv) {
                ec += tc;
                found = true;
                break;
              }
            }
            if (!found) lf.terms.emplace_back(tv, tc);
          }
          return build_linear(lf, ity, B);
        }
        if (s0->hasOneUse() && s1->hasOneUse() && (c_true || c_false)) {
          llvm::Value* merged_sel = B.CreateSelect(c0, build_linear(lf_true, ity, B), build_linear(lf_false, ity, B));
          lf.terms[i].first = merged_sel;
          lf.terms[i].second = llvm::APInt(bw, 1);
          lf.terms[j].second = llvm::APInt::getZero(bw);
          return build_linear(lf, ity, B);
        }
      }
    }
  }

  auto try_select_cancel = [&](llvm::Value* sel_v, llvm::Value* other_v, bool sub_other,
                               bool other_minus_sel) -> llvm::Value* {
    auto* si = llvm::dyn_cast<llvm::SelectInst>(sel_v);
    if (!si || !si->hasOneUse()) return nullptr;
    LinearForm lf_other = collect_linear(other_v, bw, true);
    if (lf_other.terms.empty()) return nullptr;

    auto check_arm = [&](llvm::Value* arm_v, LinearForm& out_lf) -> bool {
      LinearForm lf_arm = collect_linear(arm_v, bw, true);
      out_lf.const_term = other_minus_sel ? (lf_other.const_term - lf_arm.const_term)
                                          : (sub_other ? (lf_arm.const_term - lf_other.const_term)
                                                       : (lf_arm.const_term + lf_other.const_term));
      out_lf.terms = lf_arm.terms;
      if (other_minus_sel) {
        for (auto& [v, c] : out_lf.terms)
          c = -c;
      }
      bool cancelled = false;
      for (const auto& [ov, oc] : lf_other.terms) {
        llvm::APInt add_c = sub_other ? -oc : oc;
        bool found = false;
        for (auto& [av, ac] : out_lf.terms) {
          if (av == ov) {
            ac += add_c;
            if (ac.isZero()) cancelled = true;
            found = true;
            break;
          }
        }
        if (!found) out_lf.terms.emplace_back(ov, add_c);
      }
      return cancelled;
    };

    LinearForm lf_true, lf_false;
    bool c_true = check_arm(si->getTrueValue(), lf_true);
    bool c_false = check_arm(si->getFalseValue(), lf_false);
    if (!c_true && !c_false) return nullptr;
    return B.CreateSelect(si->getCondition(), build_linear(lf_true, ity, B), build_linear(lf_false, ity, B));
  };

  llvm::Value* op0 = I->getOperand(0);
  llvm::Value* op1 = I->getOperand(1);
  if (I->getOpcode() == llvm::Instruction::Add) {
    if (auto* r = try_select_cancel(op0, op1, false, false)) return r;
    return try_select_cancel(op1, op0, false, false);
  }
  if (auto* r = try_select_cancel(op0, op1, true, false)) return r;
  return try_select_cancel(op1, op0, false, true);
}

// Boolean linear interpolation -> SelectInst: a + (b - a)*bit01 -> select(bit01 != 0, b, a).
llvm::Value* try_simplify_bool_lerp(llvm::Instruction* I, unsigned bw, llvm::Type* ity, const llvm::DataLayout& dl,
                                    llvm::IRBuilder<>& B) {
  if (bw < 8) return nullptr;
  auto is_bool01 = [&](llvm::Value* v) -> bool {
    if (!v || !v->getType()->isIntegerTy(bw) || llvm::isa<llvm::Constant>(v)) return false;
    if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v); ze && ze->getSrcTy()->isIntegerTy(1)) return true;
    return llvm::computeKnownBits(v, dl).countMinLeadingZeros() >= bw - 1;
  };
  auto to_i1 = [&](llvm::Value* v) -> llvm::Value* {
    if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v); ze && ze->getSrcTy()->isIntegerTy(1)) return ze->getOperand(0);
    return B.CreateTrunc(v, B.getInt1Ty());
  };
  auto try_lerp = [&](llvm::Value* mul_v, llvm::Value* base_v, bool is_sub_mul) -> llvm::Value* {
    auto* mbo = llvm::dyn_cast<llvm::BinaryOperator>(mul_v);
    if (!mbo || mbo->getOpcode() != llvm::Instruction::Mul) return nullptr;
    llvm::Value *bit_v = nullptr, *delta_v = nullptr;
    if (is_bool01(mbo->getOperand(0))) {
      bit_v = mbo->getOperand(0);
      delta_v = mbo->getOperand(1);
    } else if (is_bool01(mbo->getOperand(1))) {
      bit_v = mbo->getOperand(1);
      delta_v = mbo->getOperand(0);
    } else {
      return nullptr;
    }

    LinearForm lf_base = collect_linear(base_v, bw, true);
    LinearForm lf_delta = collect_linear(delta_v, bw, true);
    LinearForm lf_true = lf_base;
    lf_true.const_term =
        is_sub_mul ? (lf_base.const_term - lf_delta.const_term) : (lf_base.const_term + lf_delta.const_term);
    bool cancelled_var = false;
    for (const auto& [dv, dc] : lf_delta.terms) {
      llvm::APInt add_c = is_sub_mul ? -dc : dc;
      bool found = false;
      for (auto& [bv, bc] : lf_true.terms) {
        if (bv == dv) {
          bc += add_c;
          if (bc.isZero()) cancelled_var = true;
          found = true;
          break;
        }
      }
      if (!found) lf_true.terms.emplace_back(dv, add_c);
    }
    bool both_const = lf_base.terms.empty() && lf_delta.terms.empty();
    if (both_const && !bit_v->hasOneUse()) {
      bool feeds_mem = false;
      for (const llvm::User* u : I->users()) {
        if (llvm::isa<llvm::IntToPtrInst>(u) || llvm::isa<llvm::GetElementPtrInst>(u) || llvm::isa<llvm::LoadInst>(u) ||
            llvm::isa<llvm::StoreInst>(u)) {
          feeds_mem = true;
          break;
        }
      }
      if (!feeds_mem) both_const = false;
    }
    bool cancelled_const_base = lf_base.terms.empty() && !lf_base.const_term.isZero() && lf_true.const_term.isZero();
    if (!cancelled_var && !both_const && !cancelled_const_base) return nullptr;
    return B.CreateSelect(to_i1(bit_v), build_linear(lf_true, ity, B), base_v);
  };

  llvm::Value* op0 = I->getOperand(0);
  llvm::Value* op1 = I->getOperand(1);
  if (I->getOpcode() == llvm::Instruction::Add) {
    if (auto* r = try_lerp(op0, op1, false)) return r;
    return try_lerp(op1, op0, false);
  }
  return try_lerp(op1, op0, true);
}

llvm::Value* try_simplify_add_sub_linear(llvm::Instruction* I, const llvm::DataLayout& dl, llvm::IRBuilder<>& B) {
  if (!I->getType()->isIntegerTy() ||
      (I->getOpcode() != llvm::Instruction::Add && I->getOpcode() != llvm::Instruction::Sub)) {
    return nullptr;
  }
  unsigned bw = I->getType()->getIntegerBitWidth();
  llvm::Type* ity = I->getType();
  LinearForm lf = collect_linear(I, bw, true);

  // Ring-linear cancellation: x*C + x*(-C) -> 0, (x*C + K) + x*(-C) -> K.
  if (lf.had_duplicate_var) {
    size_t nonzero_vars = 0;
    for (const auto& [v, c] : lf.terms) {
      if (!c.isZero()) ++nonzero_vars;
    }
    if (nonzero_vars < lf.terms.size() || lf.terms.size() == 1) {
      return build_linear(lf, ity, B);
    }
  }

  // Disjoint-mask recombination: (X & m1) + (X & m2) -> X & (m1 | m2) when (m1 & m2) == 0.
  if (lf.terms.size() >= 2) {
    for (size_t i = 0; i < lf.terms.size(); ++i) {
      if (lf.terms[i].second.isZero()) continue;
      llvm::Value* x1 = nullptr;
      const llvm::APInt* m1 = nullptr;
      if (!match(lf.terms[i].first, m_And(m_Value(x1), m_APInt(m1)))) continue;
      for (size_t j = i + 1; j < lf.terms.size(); ++j) {
        if (lf.terms[j].second != lf.terms[i].second) continue;
        llvm::Value* x2 = nullptr;
        const llvm::APInt* m2 = nullptr;
        if (!match(lf.terms[j].first, m_And(m_Value(x2), m_APInt(m2)))) continue;
        if (x1 == x2 && (*m1 & *m2).isZero()) {
          llvm::APInt combined = *m1 | *m2;
          lf.terms[i].first = combined.isAllOnes() ? x1 : B.CreateAnd(x1, llvm::ConstantInt::get(ity, combined));
          lf.terms[j].second = llvm::APInt::getZero(bw);
          return build_linear(lf, ity, B);
        }
      }
    }
  }

  if (auto* r = try_simplify_select_linear(I, lf, bw, ity, B)) return r;
  return try_simplify_bool_lerp(I, bw, ity, dl, B);
}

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

}  // namespace

namespace passes {

uint32_t simplify_mba(llvm::Module& mod) {
  uint32_t total = 0;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();

  std::deque<llvm::Instruction*> worklist;
  std::unordered_set<llvm::Instruction*> in_wl;
  auto push_inst = [&](llvm::Instruction* inst) {
    if (!inst) return;
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
      unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
          opc == llvm::Instruction::Or || opc == llvm::Instruction::And) {
        if (in_wl.insert(inst).second) worklist.push_back(inst);
      }
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst); ic && ic->isEquality()) {
      if (in_wl.insert(inst).second) worklist.push_back(inst);
    } else if (llvm::isa<llvm::SwitchInst>(inst)) {
      if (in_wl.insert(inst).second) worklist.push_back(inst);
    } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(inst); tr && tr->getType()->isIntegerTy(1)) {
      if (in_wl.insert(inst).second) worklist.push_back(inst);
    }
  };

  for (auto& F : mod) {
    if (F.isDeclaration()) continue;
    for (auto& BB : F) {
      for (auto& I : BB) {
        push_inst(&I);
      }
    }
  }

  while (!worklist.empty()) {
    llvm::Instruction* I = worklist.front();
    worklist.pop_front();
    in_wl.erase(I);

    if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(I)) {
      llvm::Value* x = nullptr;
      llvm::APInt a, b;
      if (match_odd_affine(sw->getCondition(), x, a, b)) {
        llvm::APInt inv_a = mod_inverse_odd(a);
        sw->setCondition(x);
        for (auto& ci : sw->cases()) {
          llvm::APInt new_c = (ci.getCaseValue()->getValue() - b) * inv_a;
          ci.setValue(llvm::ConstantInt::get(ctx, new_c));
        }
        push_inst(sw);
        ++total;
      }
      continue;
    }

    llvm::IRBuilder<> B(I);
    llvm::Value* replacement = try_simplify_bitwise_and_affine(I, B);
    if (!replacement) {
      replacement = try_simplify_split_carry_add(I, dl, B);
    }
    if (!replacement) {
      replacement = try_simplify_add_sub_linear(I, dl, B);
    }
    if (replacement && replacement != I) {
      for (llvm::User* u : I->users()) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui != I) push_inst(ui);
      }
      if (auto* ri = llvm::dyn_cast<llvm::Instruction>(replacement)) push_inst(ri);
      I->replaceAllUsesWith(replacement);
      I->eraseFromParent();
      ++total;
    }
  }

  return total;
}

}  // namespace passes

}  // namespace karyo
