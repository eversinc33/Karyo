#include <karyo/llvm_passes.hpp>

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Support/KnownBits.h>

#include <algorithm>
#include <deque>
#include <functional>
#include <map>
#include <unordered_map>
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
  llvm::APInt a, b;
  if (match(v, m_c_Mul(m_Value(x), m_APInt(c))) && c->getLoBits(1).isOne() && !c->isOne()) {
    a = *c;
    b = llvm::APInt::getZero(bw);
  } else if (match(v, m_c_Add(m_c_Mul(m_Value(x), m_APInt(c)), m_APInt(k))) && c->getLoBits(1).isOne()) {
    a = *c;
    b = *k;
  } else if (match(v, m_Sub(m_c_Mul(m_Value(x), m_APInt(c)), m_APInt(k))) && c->getLoBits(1).isOne()) {
    a = *c;
    b = -(*k);
  } else if (match(v, m_Sub(m_APInt(k), m_c_Mul(m_Value(x), m_APInt(c)))) && c->getLoBits(1).isOne()) {
    a = -(*c);
    b = *k;
  } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
             bo && bo->getOpcode() == llvm::Instruction::Or &&
             llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint() &&
             match(bo, m_c_Or(m_c_Mul(m_Value(x), m_APInt(c)), m_APInt(k))) && c->getLoBits(1).isOne()) {
    a = *c;
    b = *k;
  } else {
    return false;
  }
  if (x == v) return false;
  out_x = x;
  out_a = std::move(a);
  out_b = std::move(b);
  return true;
}

struct LinearForm {
  std::vector<std::pair<llvm::Value*, llvm::APInt>> terms;
  llvm::APInt const_term;
  bool had_duplicate_var = false;
  unsigned nonzero_const_count = 0;
};

LinearForm collect_linear(llvm::Value* root, unsigned bw, bool allow_multi_use_root,
                          bool allow_multi_use_addsub = false, const llvm::Instruction* ctx_inst = nullptr,
                          const llvm::DominatorTree* dt = nullptr, int max_depth = 8,
                          bool* out_saw_poison_flag = nullptr, bool* out_dropped_non_noundef = nullptr) {
  LinearForm lf;
  lf.const_term = llvm::APInt::getZero(bw);
  if (out_saw_poison_flag) *out_saw_poison_flag = false;
  if (out_dropped_non_noundef) *out_dropped_non_noundef = false;
  std::vector<std::pair<llvm::Value*, llvm::APInt>> raw;

  std::function<void(llvm::Value*, llvm::APInt, int, std::vector<std::pair<llvm::Value*, llvm::APInt>>&, llvm::APInt&,
                     unsigned&)>
      walk = [&](llvm::Value* v, llvm::APInt coeff, int depth,
                 std::vector<std::pair<llvm::Value*, llvm::APInt>>& dst_raw, llvm::APInt& dst_const,
                 unsigned& dst_nz_consts) {
        if (coeff.isZero()) {
          if (out_dropped_non_noundef && !llvm::isa<llvm::ConstantInt>(v) &&
              (!ctx_inst || !dt || !llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, ctx_inst, dt))) {
            *out_dropped_non_noundef = true;
          }
          return;
        }
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
          llvm::APInt scaled = coeff * ci->getValue();
          if (!scaled.isZero()) ++dst_nz_consts;
          dst_const += scaled;
          return;
        }
        if (depth < max_depth && dst_raw.size() < 24) {
          if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
            const bool is_disjoint_or =
                bo->getOpcode() == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint();
            const bool is_add_sub = bo->getOpcode() == llvm::Instruction::Add || is_disjoint_or ||
                                    bo->getOpcode() == llvm::Instruction::Sub;
            llvm::Value* mul_dyn = nullptr;
            llvm::APInt mul_c;
            bool is_mul_const = false;
            if (bo->getOpcode() == llvm::Instruction::Mul) {
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
                mul_dyn = bo->getOperand(0);
                mul_c = ci->getValue();
                is_mul_const = true;
              } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
                mul_dyn = bo->getOperand(1);
                mul_c = ci->getValue();
                is_mul_const = true;
              }
            }
            if (is_add_sub || is_mul_const) {
              const bool single_or_root = (depth == 0 && allow_multi_use_root) || bo->hasOneUse();
              auto expand_into = [&](std::vector<std::pair<llvm::Value*, llvm::APInt>>& target_raw,
                                     llvm::APInt& target_const, unsigned& target_nz_consts) {
                if (out_saw_poison_flag && ir::extract_binop_flags(bo) != ir::kEvalNone) {
                  *out_saw_poison_flag = true;
                }
                if (is_mul_const) {
                  walk(mul_dyn, coeff * mul_c, depth + 1, target_raw, target_const, target_nz_consts);
                } else if (bo->getOpcode() == llvm::Instruction::Add || is_disjoint_or) {
                  walk(bo->getOperand(0), coeff, depth + 1, target_raw, target_const, target_nz_consts);
                  walk(bo->getOperand(1), coeff, depth + 1, target_raw, target_const, target_nz_consts);
                } else {
                  walk(bo->getOperand(0), coeff, depth + 1, target_raw, target_const, target_nz_consts);
                  walk(bo->getOperand(1), -coeff, depth + 1, target_raw, target_const, target_nz_consts);
                }
              };
              if (single_or_root) {
                expand_into(dst_raw, dst_const, dst_nz_consts);
                return;
              }
              if ((allow_multi_use_addsub || is_mul_const) && depth < std::min(max_depth, 6) && ctx_inst && dt) {
                std::vector<std::pair<llvm::Value*, llvm::APInt>> probe_raw;
                llvm::APInt probe_const = llvm::APInt::getZero(bw);
                unsigned probe_nz_consts = 0;
                bool prev_pf = out_saw_poison_flag ? *out_saw_poison_flag : false;
                bool prev_drop = out_dropped_non_noundef ? *out_dropped_non_noundef : false;
                expand_into(probe_raw, probe_const, probe_nz_consts);
                bool safe_leaves = true;
                for (const auto& [pv, pc] : probe_raw) {
                  if (!pc.isZero() && !llvm::isGuaranteedNotToBeUndefOrPoison(pv, /*AC=*/nullptr, ctx_inst, dt)) {
                    safe_leaves = false;
                    break;
                  }
                }
                if (safe_leaves && dst_raw.size() + probe_raw.size() <= 24) {
                  dst_const += probe_const;
                  dst_nz_consts += probe_nz_consts;
                  for (auto& p : probe_raw)
                    dst_raw.push_back(std::move(p));
                  return;
                }
                if (out_saw_poison_flag) *out_saw_poison_flag = prev_pf;
                if (out_dropped_non_noundef) *out_dropped_non_noundef = prev_drop;
              }
            }
          }
        }
        dst_raw.emplace_back(v, coeff);
      };
  walk(root, llvm::APInt(bw, 1), 0, raw, lf.const_term, lf.nonzero_const_count);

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

// Fold signed sign-bit tests of two-sided modular range intersections:
// `((C1 - D) & (D + C2)) s< 0  <==>  (D - lo) u< (L + 1)` when `L = (C1 + C2) mod 2^W < 2^(W-1)`
// and `lo = (2^(W-1) - C2) mod 2^W`, for arbitrary integer bitwidth `2 <= W <= 128`.
llvm::Value* try_simplify_signbit_range_check(llvm::ICmpInst* ic, llvm::IRBuilder<>& B) {
  if (!ic || !ic->isSigned() || !ic->getOperand(0)->getType()->isIntegerTy()) return nullptr;
  llvm::Type* ity = ic->getOperand(0)->getType();
  const unsigned bw = ity->getIntegerBitWidth();
  if (bw < 2 || bw > 128) return nullptr;

  llvm::ICmpInst::Predicate pred = ic->getPredicate();
  llvm::Value* cmp_v = nullptr;
  const llvm::APInt* cmp_c = nullptr;
  if (match(ic->getOperand(1), m_APInt(cmp_c))) {
    cmp_v = ic->getOperand(0);
  } else if (match(ic->getOperand(0), m_APInt(cmp_c))) {
    cmp_v = ic->getOperand(1);
    pred = llvm::ICmpInst::getSwappedPredicate(pred);
  } else {
    return nullptr;
  }

  bool want_msb_set = false;
  if ((pred == llvm::ICmpInst::ICMP_SLT && cmp_c->isZero()) ||
      (pred == llvm::ICmpInst::ICMP_SLE && cmp_c->isAllOnes())) {
    want_msb_set = true;
  } else if ((pred == llvm::ICmpInst::ICMP_SGE && cmp_c->isZero()) ||
             (pred == llvm::ICmpInst::ICMP_SGT && cmp_c->isAllOnes())) {
    want_msb_set = false;
  } else {
    return nullptr;
  }

  llvm::Value *t1 = nullptr, *t2 = nullptr;
  if (!match(cmp_v, m_And(m_Value(t1), m_Value(t2)))) return nullptr;

  // Decomposes `v == c + (is_neg ? -1 : +1) * core` by peeling constant offsets and negations.
  auto peel_const_affine = [&](llvm::Value* v, llvm::Value*& core, bool& is_neg, llvm::APInt& c) {
    core = v;
    is_neg = false;
    c = llvm::APInt::getZero(bw);
    for (unsigned depth = 0; depth < 4; ++depth) {
      llvm::Value* inner = nullptr;
      const llvm::APInt* k = nullptr;
      if (match(core, m_c_Add(m_Value(inner), m_APInt(k)))) {
        c += is_neg ? -(*k) : *k;
        core = inner;
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(core);
                 bo && bo->getOpcode() == llvm::Instruction::Or &&
                 llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint() &&
                 match(bo, m_c_Or(m_Value(inner), m_APInt(k)))) {
        c += is_neg ? -(*k) : *k;
        core = inner;
      } else if (match(core, m_Sub(m_Value(inner), m_APInt(k)))) {
        c += is_neg ? *k : -(*k);
        core = inner;
      } else if (match(core, m_Sub(m_APInt(k), m_Value(inner)))) {
        c += is_neg ? -(*k) : *k;
        is_neg = !is_neg;
        core = inner;
      } else if (match(core, m_c_Mul(m_Value(inner), m_APInt(k))) && k->isAllOnes()) {
        is_neg = !is_neg;
        core = inner;
      } else {
        break;
      }
    }
  };

  // Decomposes `v == pos - neg + out_c` where `pos` and `neg` are SSA values.
  auto extract_diff = [&](llvm::Value* v, llvm::Value*& pos, llvm::Value*& neg, llvm::APInt& out_c) -> bool {
    llvm::Value* core = nullptr;
    bool is_neg = false;
    llvm::APInt c_outer;
    peel_const_affine(v, core, is_neg, c_outer);

    auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(core);
    if (!bo) return false;
    const bool is_disjoint_or =
        bo->getOpcode() == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint();
    if (bo->getOpcode() == llvm::Instruction::Sub) {
      llvm::Value *lp = nullptr, *rp = nullptr;
      bool lneg = false, rneg = false;
      llvm::APInt lc, rc;
      peel_const_affine(bo->getOperand(0), lp, lneg, lc);
      peel_const_affine(bo->getOperand(1), rp, rneg, rc);
      if (lneg == rneg) {
        llvm::Value* p_base = lneg ? rp : lp;
        llvm::Value* n_base = lneg ? lp : rp;
        llvm::APInt diff_c = lc - rc;
        pos = is_neg ? n_base : p_base;
        neg = is_neg ? p_base : n_base;
        out_c = is_neg ? (c_outer - diff_c) : (c_outer + diff_c);
        return true;
      }
    } else if (bo->getOpcode() == llvm::Instruction::Add || is_disjoint_or) {
      llvm::Value *lp = nullptr, *rp = nullptr;
      bool lneg = false, rneg = false;
      llvm::APInt lc, rc;
      peel_const_affine(bo->getOperand(0), lp, lneg, lc);
      peel_const_affine(bo->getOperand(1), rp, rneg, rc);
      if (lneg != rneg) {
        llvm::Value* p_base = lneg ? rp : lp;
        llvm::Value* n_base = lneg ? lp : rp;
        llvm::APInt sum_c = lc + rc;
        pos = is_neg ? n_base : p_base;
        neg = is_neg ? p_base : n_base;
        out_c = is_neg ? (c_outer - sum_c) : (c_outer + sum_c);
        return true;
      }
    }
    return false;
  };

  llvm::Value* d_single = nullptr;
  llvm::Value *d_pos = nullptr, *d_neg = nullptr;
  llvm::APInt C1, C2;

  llvm::Value *core1 = nullptr, *core2 = nullptr;
  bool neg1 = false, neg2 = false;
  llvm::APInt c1, c2;
  peel_const_affine(t1, core1, neg1, c1);
  peel_const_affine(t2, core2, neg2, c2);
  if (core1 == core2 && neg1 != neg2 && !llvm::isa<llvm::Constant>(core1)) {
    d_single = core1;
    C1 = neg1 ? c1 : c2;
    C2 = neg1 ? c2 : c1;
  } else {
    llvm::Value *p1 = nullptr, *n1 = nullptr, *p2 = nullptr, *n2 = nullptr;
    llvm::APInt dc1, dc2;
    if (!extract_diff(t1, p1, n1, dc1) || !extract_diff(t2, p2, n2, dc2)) return nullptr;
    if (p1 != n2 || n1 != p2 || p1 == n1) return nullptr;
    if (llvm::isa<llvm::Constant>(p1) || llvm::isa<llvm::Constant>(n1)) return nullptr;
    d_pos = p2;
    d_neg = n2;
    C1 = dc1;
    C2 = dc2;
  }

  const llvm::APInt sign_min = llvm::APInt::getSignedMinValue(bw);
  const llvm::APInt L = C1 + C2;
  if (!L.ult(sign_min)) return nullptr;
  const llvm::APInt lo = sign_min - C2;

  if (!d_single && L.isZero() && lo.isZero()) {
    return B.CreateICmp(want_msb_set ? llvm::ICmpInst::ICMP_EQ : llvm::ICmpInst::ICMP_NE, d_pos, d_neg);
  }
  llvm::Value* D_val = d_single ? d_single : B.CreateSub(d_pos, d_neg);
  if (L.isZero()) {
    return B.CreateICmp(want_msb_set ? llvm::ICmpInst::ICMP_EQ : llvm::ICmpInst::ICMP_NE, D_val,
                        llvm::ConstantInt::get(ity, lo));
  }
  llvm::Value* shifted = lo.isZero() ? D_val : B.CreateAdd(D_val, llvm::ConstantInt::get(ity, -lo));
  const llvm::APInt span = L + llvm::APInt(bw, 1);
  return B.CreateICmp(want_msb_set ? llvm::ICmpInst::ICMP_ULT : llvm::ICmpInst::ICMP_UGE, shifted,
                      llvm::ConstantInt::get(ity, span));
}

struct ShiftedBitSlice {
  llvm::Value* src = nullptr;
  unsigned src_lo = 0;
  unsigned width = 0;
  unsigned dst_lo = 0;
  bool exclusive = true;
};

// Extracts all representations of `v` as a contiguous bit-slice `src[src_lo .. src_lo + width)`
// placed at bit offset `dst_lo` with all other bits guaranteed zero, walking through `zext`,
// `trunc`, exact low-bit-mask `and`, constant `lshr`, and constant `shl`.
llvm::SmallVector<ShiftedBitSlice, 8> collect_shifted_bit_slices(llvm::Value* v, unsigned depth = 0) {
  llvm::SmallVector<ShiftedBitSlice, 8> out;
  if (!v || !v->getType()->isIntegerTy()) return out;
  const unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 128) return out;
  if (!llvm::isa<llvm::Constant>(v)) {
    out.push_back(ShiftedBitSlice{v, 0, bw, 0, /*exclusive=*/true});
  }
  if (depth >= 8) return out;

  const bool node_single_use = v->hasOneUse();
  if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    for (ShiftedBitSlice s : collect_shifted_bit_slices(ze->getOperand(0), depth + 1)) {
      s.exclusive = s.exclusive && node_single_use;
      out.push_back(s);
    }
  } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
    for (ShiftedBitSlice s : collect_shifted_bit_slices(tr->getOperand(0), depth + 1)) {
      if (s.dst_lo >= bw) continue;
      s.width = std::min(s.width, bw - s.dst_lo);
      s.exclusive = s.exclusive && node_single_use;
      if (s.width > 0) out.push_back(s);
    }
  } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    const unsigned opc = bo->getOpcode();
    if (opc == llvm::Instruction::Shl) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); ci && ci->getValue().ult(bw)) {
        const unsigned k = static_cast<unsigned>(ci->getZExtValue());
        for (ShiftedBitSlice s : collect_shifted_bit_slices(bo->getOperand(0), depth + 1)) {
          if (s.dst_lo + k >= bw) continue;
          s.dst_lo += k;
          s.width = std::min(s.width, bw - s.dst_lo);
          s.exclusive = s.exclusive && node_single_use;
          if (s.width > 0) out.push_back(s);
        }
      }
    } else if (opc == llvm::Instruction::LShr) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); ci && ci->getValue().ult(bw)) {
        const unsigned k = static_cast<unsigned>(ci->getZExtValue());
        for (ShiftedBitSlice s : collect_shifted_bit_slices(bo->getOperand(0), depth + 1)) {
          if (k <= s.dst_lo) {
            s.dst_lo -= k;
          } else {
            const unsigned trim = k - s.dst_lo;
            if (trim >= s.width) continue;
            s.dst_lo = 0;
            s.src_lo += trim;
            s.width -= trim;
          }
          s.exclusive = s.exclusive && node_single_use;
          if (s.width > 0) out.push_back(s);
        }
      }
    } else if (opc == llvm::Instruction::And) {
      llvm::Value* inner = nullptr;
      const llvm::APInt* mask = nullptr;
      if (match(bo, m_c_And(m_Value(inner), m_APInt(mask)))) {
        const unsigned k = mask->countr_one();
        if (k > 0 && *mask == llvm::APInt::getLowBitsSet(bw, k)) {
          for (ShiftedBitSlice s : collect_shifted_bit_slices(inner, depth + 1)) {
            if (s.dst_lo >= k) continue;
            s.width = std::min(s.width, k - s.dst_lo);
            s.exclusive = s.exclusive && node_single_use;
            if (s.width > 0) out.push_back(s);
          }
        }
      }
    }
  }
  return out;
}

// Reassembles two contiguous shifted bit-slices of the same full integer value `src` into
// `src`, `zext src`, or `shl nuw (zext src), dst_lo` for any integer width `2 <= W_dst <= 128`.
llvm::Value* try_simplify_bit_slice_reassembly(llvm::Instruction* I, const llvm::DominatorTree& DT,
                                               llvm::IRBuilder<>& B) {
  llvm::Type* dst_ty = I->getType();
  if (!dst_ty->isIntegerTy()) return nullptr;
  const unsigned dst_bw = dst_ty->getIntegerBitWidth();
  if (dst_bw < 2 || dst_bw > 128) return nullptr;

  auto slices0 = collect_shifted_bit_slices(I->getOperand(0));
  auto slices1 = collect_shifted_bit_slices(I->getOperand(1));
  if (slices0.empty() || slices1.empty()) return nullptr;

  auto try_ordered = [&](const ShiftedBitSlice& lo, const ShiftedBitSlice& hi) -> llvm::Value* {
    if (!lo.src || lo.src != hi.src || lo.src == I) return nullptr;
    const unsigned src_bw = lo.src->getType()->getIntegerBitWidth();
    if (src_bw > dst_bw) return nullptr;
    if (lo.src_lo != 0 || lo.src_lo + lo.width != hi.src_lo) return nullptr;
    if (lo.dst_lo + lo.width != hi.dst_lo) return nullptr;
    if (lo.width + hi.width != src_bw) return nullptr;
    if (lo.dst_lo + src_bw > dst_bw) return nullptr;
    if (!llvm::isGuaranteedNotToBeUndef(lo.src, /*AC=*/nullptr, I, &DT)) {
      if (!lo.exclusive || !hi.exclusive) return nullptr;
      if (lo.dst_lo == 0 && src_bw == dst_bw && !I->hasOneUse()) return nullptr;
    }
    if (lo.dst_lo == 0) {
      return (src_bw == dst_bw) ? lo.src : B.CreateZExt(lo.src, dst_ty);
    }
    llvm::Value* widened = B.CreateZExt(lo.src, dst_ty);
    return B.CreateShl(widened, llvm::ConstantInt::get(dst_ty, lo.dst_lo), "", /*HasNUW=*/true, /*HasNSW=*/false);
  };

  for (const ShiftedBitSlice& s0 : slices0) {
    for (const ShiftedBitSlice& s1 : slices1) {
      if (auto* r = try_ordered(s0, s1)) return r;
      if (auto* r = try_ordered(s1, s0)) return r;
    }
  }
  return nullptr;
}

// Associative add/sub/xor/or/and MBA peepholes + odd-affine modular inverse.
llvm::Value* try_simplify_bitwise_and_affine(llvm::Instruction* I, const llvm::DominatorTree& DT, llvm::IRBuilder<>& B,
                                             bool* out_created_freeze = nullptr) {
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

  // ((x & m) ^ c1) | c2 -> (x & m) ^ (c1 | c2) when (m & c2) == 0,
  // and contiguous full-value bit-slice reassembly (`or` of shifted adjacent slices of `src`).
  if (llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Or) {
    llvm::Value* x = nullptr;
    const llvm::APInt *m = nullptr, *c1 = nullptr, *c2 = nullptr;
    if (match(I, m_c_Or(m_Xor(m_And(m_Value(x), m_APInt(m)), m_APInt(c1)), m_APInt(c2))) && (*m & *c2).isZero()) {
      llvm::Value* xm = B.CreateAnd(x, llvm::ConstantInt::get(I->getType(), *m));
      return B.CreateXor(xm, llvm::ConstantInt::get(I->getType(), *c1 | *c2));
    }
    if (auto* r = try_simplify_bit_slice_reassembly(I, DT, B)) return r;
  }

  // Odd-affine modular inverse on equality comparisons, positive-shift zero-predicate reduction,
  // and signed sign-bit range checks.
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
      auto try_lshr_zero_cmp = [&](llvm::Value* shifted, llvm::Value* base) -> llvm::Value* {
        if (!shifted || !base || llvm::isa<llvm::Constant>(base) || !base->getType()->isIntegerTy()) return nullptr;
        const unsigned bw = base->getType()->getIntegerBitWidth();
        if (bw < 2 || bw > 128) return nullptr;
        llvm::Value* cur = shifted;
        bool saw_pos_const_shift = false;
        for (unsigned depth = 0; depth < 4; ++depth) {
          auto* lshr = llvm::dyn_cast<llvm::BinaryOperator>(cur);
          if (!lshr || lshr->getOpcode() != llvm::Instruction::LShr) break;
          if (auto* sh_ci = llvm::dyn_cast<llvm::ConstantInt>(lshr->getOperand(1))) {
            const llvm::APInt& sh = sh_ci->getValue();
            if (sh.ugt(0) && sh.ult(bw)) {
              saw_pos_const_shift = true;
            }
          }
          cur = lshr->getOperand(0);
          if (cur == base) {
            if (saw_pos_const_shift) {
              return B.CreateICmp(ic->getPredicate(), base, llvm::ConstantInt::get(base->getType(), 0));
            }
            return nullptr;
          }
        }
        return nullptr;
      };
      if (auto* r = try_lshr_zero_cmp(ic->getOperand(0), ic->getOperand(1))) return r;
      if (auto* r = try_lshr_zero_cmp(ic->getOperand(1), ic->getOperand(0))) return r;
    } else if (ic->isSigned()) {
      if (auto* r = try_simplify_signbit_range_check(ic, B)) return r;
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
    // Narrowed widened multiply: `trunc (mul (zext/sext iK %x to iW), C) to iD` with `1 <= D <= K < W <= 128`.
    if (tr->getType()->isIntegerTy() && tr->getSrcTy()->isIntegerTy()) {
      const unsigned D = tr->getType()->getIntegerBitWidth();
      const unsigned W = tr->getSrcTy()->getIntegerBitWidth();
      if (D >= 1 && W <= 128) {
        auto* mul_bo = llvm::dyn_cast<llvm::BinaryOperator>(tr->getOperand(0));
        llvm::Value* ext_v = nullptr;
        const llvm::APInt* c_ptr = nullptr;
        if (mul_bo && mul_bo->getOpcode() == llvm::Instruction::Mul &&
            match(mul_bo, m_c_Mul(m_Value(ext_v), m_APInt(c_ptr)))) {
          auto* ci = llvm::dyn_cast<llvm::CastInst>(ext_v);
          if (ci && (ci->getOpcode() == llvm::Instruction::ZExt || ci->getOpcode() == llvm::Instruction::SExt) &&
              ci->getSrcTy()->isIntegerTy()) {
            const unsigned K = ci->getSrcTy()->getIntegerBitWidth();
            llvm::Value* x = ci->getOperand(0);
            if (x && x != I && !llvm::isa<llvm::Constant>(x) && D <= K && K < W) {
              const llvm::APInt c_trunc = c_ptr->trunc(D);
              const bool x_not_undef = llvm::isGuaranteedNotToBeUndef(x, /*AC=*/nullptr, I, &DT);
              if (x_not_undef || (mul_bo->hasOneUse() && ci->hasOneUse())) {
                llvm::Value* safe_x = x;
                // Multiplication by any odd constant is a bijection mod 2^D, so `mul undef, odd`
                // can fold back to `undef` whereas `trunc(mul(zext/sext(undef), C))` cannot.
                if (!x_not_undef && c_trunc[0]) {
                  safe_x = B.CreateFreeze(x, "mba.frz");
                  if (out_created_freeze) *out_created_freeze = true;
                }
                llvm::Value* x_d = (D == K) ? safe_x : B.CreateTrunc(safe_x, tr->getType());
                return B.CreateMul(x_d, llvm::ConstantInt::get(tr->getType(), c_trunc));
              }
            }
          }
        }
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

// Recombine same-condition/inverted-condition selects or distribute cancelling terms into selects.
llvm::Value* try_simplify_select_linear_form(llvm::Instruction* I, LinearForm& lf, unsigned bw, llvm::Type* ity,
                                             const llvm::DataLayout& dl, const llvm::DominatorTree& DT,
                                             llvm::IRBuilder<>& B) {
  auto single_use_chain_to = [](llvm::Instruction* leaf, const llvm::Instruction* root) -> bool {
    llvm::Instruction* cur = leaf;
    for (unsigned step = 0; step < 12; ++step) {
      if (!cur || !cur->hasOneUse()) return false;
      llvm::User* u = cur->user_back();
      if (u == root) return true;
      cur = llvm::dyn_cast<llvm::Instruction>(u);
    }
    return false;
  };

  auto has_select_term = [](const LinearForm& f) -> bool {
    for (const auto& [v, c] : f.terms) {
      if (!c.isZero() && llvm::isa<llvm::SelectInst>(v)) return true;
    }
    return false;
  };

  auto add_linear_terms_into = [](LinearForm& dst, const LinearForm& src) {
    dst.const_term += src.const_term;
    for (const auto& [sv, sc] : src.terms) {
      if (sc.isZero()) continue;
      bool found = false;
      for (auto& [dv, dc] : dst.terms) {
        if (dv == sv) {
          dc += sc;
          found = true;
          break;
        }
      }
      if (!found) dst.terms.emplace_back(sv, sc);
    }
  };

  auto all_terms_noundef = [&](const LinearForm& f) -> bool {
    for (const auto& [v, c] : f.terms) {
      if (!c.isZero() && !llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, I, &DT)) return false;
    }
    return true;
  };

  auto match_bool01_cond = [&](llvm::Value* c, llvm::Value*& out_x, bool& out_true_when_one) -> bool {
    if (!c || llvm::isa<llvm::FreezeInst>(c)) return false;
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(c)) {
      llvm::Value* x = tr->getOperand(0);
      if (!x->getType()->isIntegerTy() || x->getType()->getIntegerBitWidth() <= 1) return false;
      if (llvm::computeKnownBits(x, dl, /*Depth=*/0, /*AC=*/nullptr, I, &DT).countMaxActiveBits() <= 1) {
        out_x = x;
        out_true_when_one = true;
        return true;
      }
      return false;
    }
    if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(c);
        ic && ic->isEquality() && ic->getOperand(0)->getType()->isIntegerTy()) {
      llvm::Value* x = nullptr;
      const llvm::APInt* k = nullptr;
      if (match(ic->getOperand(1), m_APInt(k))) {
        x = ic->getOperand(0);
      } else if (match(ic->getOperand(0), m_APInt(k))) {
        x = ic->getOperand(1);
      }
      if (!x || x->getType()->getIntegerBitWidth() <= 1 || !(k->isZero() || k->isOne())) return false;
      if (llvm::computeKnownBits(x, dl, /*Depth=*/0, /*AC=*/nullptr, I, &DT).countMaxActiveBits() <= 1) {
        out_x = x;
        out_true_when_one = (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ) ? k->isOne() : k->isZero();
        return true;
      }
    }
    return false;
  };

  // Collect a select arm's linear form without exposing potentially-`undef` leaves through
  // any multi-use or non-local subexpression whose SSA result may still be observed elsewhere.
  auto collect_arm_linear = [&](llvm::Value* arm, bool arm_exclusive) -> LinearForm {
    LinearForm out;
    out.const_term = llvm::APInt::getZero(bw);
    std::vector<std::pair<llvm::Value*, llvm::APInt>> raw;

    std::function<void(llvm::Value*, llvm::APInt, int, bool, std::vector<std::pair<llvm::Value*, llvm::APInt>>&,
                       llvm::APInt&)>
        walk = [&](llvm::Value* v, llvm::APInt coeff, int depth, bool exclusive,
                   std::vector<std::pair<llvm::Value*, llvm::APInt>>& dst_raw, llvm::APInt& dst_const) {
          if (coeff.isZero()) return;
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            dst_const += coeff * ci->getValue();
            return;
          }
          if (depth < 8 && dst_raw.size() < 24) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
              const bool is_disjoint_or =
                  bo->getOpcode() == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint();
              const bool is_add_sub = bo->getOpcode() == llvm::Instruction::Add || is_disjoint_or ||
                                      bo->getOpcode() == llvm::Instruction::Sub;
              llvm::Value* mul_dyn = nullptr;
              llvm::APInt mul_c;
              bool is_mul_const = false;
              if (bo->getOpcode() == llvm::Instruction::Mul) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
                  mul_dyn = bo->getOperand(0);
                  mul_c = ci->getValue();
                  is_mul_const = true;
                } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
                  mul_dyn = bo->getOperand(1);
                  mul_c = ci->getValue();
                  is_mul_const = true;
                }
              }
              if (is_add_sub || is_mul_const) {
                const bool node_exclusive = exclusive && bo->hasOneUse() && bo->getParent() == I->getParent();
                auto expand_into = [&](std::vector<std::pair<llvm::Value*, llvm::APInt>>& target_raw,
                                       llvm::APInt& target_const, bool child_excl) {
                  if (bo->getOpcode() == llvm::Instruction::Add || is_disjoint_or) {
                    walk(bo->getOperand(0), coeff, depth + 1, child_excl, target_raw, target_const);
                    walk(bo->getOperand(1), coeff, depth + 1, child_excl, target_raw, target_const);
                  } else if (bo->getOpcode() == llvm::Instruction::Sub) {
                    walk(bo->getOperand(0), coeff, depth + 1, child_excl, target_raw, target_const);
                    walk(bo->getOperand(1), -coeff, depth + 1, child_excl, target_raw, target_const);
                  } else {
                    walk(mul_dyn, coeff * mul_c, depth + 1, child_excl, target_raw, target_const);
                  }
                };
                if (node_exclusive) {
                  expand_into(dst_raw, dst_const, true);
                  return;
                }
                std::vector<std::pair<llvm::Value*, llvm::APInt>> probe_raw;
                llvm::APInt probe_const = llvm::APInt::getZero(bw);
                expand_into(probe_raw, probe_const, false);
                bool safe_leaves = true;
                for (const auto& [pv, pc] : probe_raw) {
                  if (!pc.isZero() && !llvm::isGuaranteedNotToBeUndefOrPoison(pv, /*AC=*/nullptr, I, &DT)) {
                    safe_leaves = false;
                    break;
                  }
                }
                if (safe_leaves && dst_raw.size() + probe_raw.size() <= 24) {
                  dst_const += probe_const;
                  for (auto& p : probe_raw)
                    dst_raw.push_back(std::move(p));
                  return;
                }
              }
            }
          }
          dst_raw.emplace_back(v, coeff);
        };

    walk(arm, llvm::APInt(bw, 1), 0, arm_exclusive, raw, out.const_term);
    for (auto& [val, coeff] : raw) {
      bool found = false;
      for (auto& [ev, ec] : out.terms) {
        if (ev == val) {
          ec += coeff;
          out.had_duplicate_var = true;
          found = true;
          break;
        }
      }
      if (!found) out.terms.emplace_back(val, coeff);
    }
    normalize_linear(out);
    return out;
  };

  if (lf.terms.size() >= 2) {
    struct CombinedArm {
      LinearForm form;
      bool cancelled = false;
      bool cancelled_all_noundef = true;
    };
    auto combine_scaled_arms = [&](llvm::Value* a, const llvm::APInt& ca, bool a_excl, llvm::Value* b,
                                   const llvm::APInt& cb, bool b_excl) -> CombinedArm {
      LinearForm la = collect_arm_linear(a, a_excl);
      LinearForm lb = collect_arm_linear(b, b_excl);
      CombinedArm res;
      res.form.const_term = ca * la.const_term + cb * lb.const_term;
      for (const auto& [av, ac] : la.terms) {
        llvm::APInt sc = ca * ac;
        if (!sc.isZero()) res.form.terms.emplace_back(av, sc);
      }
      for (const auto& [bv, bc] : lb.terms) {
        llvm::APInt sc = cb * bc;
        if (sc.isZero()) continue;
        bool found = false;
        for (auto& [ov, oc] : res.form.terms) {
          if (ov == bv) {
            oc += sc;
            if (oc.isZero()) {
              res.cancelled = true;
              if (!llvm::isGuaranteedNotToBeUndefOrPoison(bv, /*AC=*/nullptr, I, &DT)) {
                res.cancelled_all_noundef = false;
              }
            }
            found = true;
            break;
          }
        }
        if (!found) res.form.terms.emplace_back(bv, sc);
      }
      normalize_linear(res.form);
      return res;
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
        llvm::Instruction* not_inst = nullptr;
        bool same_or_not_match = false;
        if (c0 == c1) {
          same_or_not_match = true;
        } else if (match(c1, m_Not(m_Specific(c0)))) {
          inverted = true;
          not_inst = llvm::dyn_cast<llvm::Instruction>(c1);
          same_or_not_match = true;
        } else if (match(c0, m_Not(m_Specific(c1)))) {
          inverted = true;
          not_inst = llvm::dyn_cast<llvm::Instruction>(c0);
          same_or_not_match = true;
        } else {
          bool matched = false;
          if (auto* ic0 = llvm::dyn_cast<llvm::ICmpInst>(c0)) {
            if (auto* ic1 = llvm::dyn_cast<llvm::ICmpInst>(c1)) {
              if (ic0->getOperand(0) == ic1->getOperand(0) && ic0->getOperand(1) == ic1->getOperand(1)) {
                if (ic0->getPredicate() == ic1->getPredicate()) {
                  matched = true;
                  inverted = false;
                } else if (ic0->getInversePredicate() == ic1->getPredicate()) {
                  matched = true;
                  inverted = true;
                }
              } else if (ic0->getOperand(0) == ic1->getOperand(1) && ic0->getOperand(1) == ic1->getOperand(0)) {
                auto sp1 = ic1->getSwappedPredicate();
                if (ic0->getPredicate() == sp1) {
                  matched = true;
                  inverted = false;
                } else if (ic0->getInversePredicate() == sp1) {
                  matched = true;
                  inverted = true;
                }
              }
            }
          }
          if (!matched) {
            llvm::Value *x0 = nullptr, *x1 = nullptr;
            bool t0 = false, t1_w = false;
            if (match_bool01_cond(c0, x0, t0) && match_bool01_cond(c1, x1, t1_w) && x0 == x1 &&
                llvm::isGuaranteedNotToBeUndefOrPoison(x0, /*AC=*/nullptr, I, &DT)) {
              matched = true;
              inverted = (t0 != t1_w);
            }
          }
          if (!matched) continue;
        }
        if (llvm::isa<llvm::UndefValue>(c0) || llvm::isa<llvm::UndefValue>(c1)) continue;

        const bool cond_noundef = llvm::isGuaranteedNotToBeUndefOrPoison(c0, /*AC=*/nullptr, I, &DT) &&
                                  (c0 == c1 || llvm::isGuaranteedNotToBeUndefOrPoison(c1, /*AC=*/nullptr, I, &DT));
        const bool cond_not_undef = llvm::isGuaranteedNotToBeUndef(c0, /*AC=*/nullptr, I, &DT) &&
                                    (c0 == c1 || llvm::isGuaranteedNotToBeUndef(c1, /*AC=*/nullptr, I, &DT));
        const bool arms_noundef_nonpoison =
            llvm::isGuaranteedNotToBeUndefOrPoison(s0->getTrueValue(), /*AC=*/nullptr, I, &DT) &&
            llvm::isGuaranteedNotToBeUndefOrPoison(s0->getFalseValue(), /*AC=*/nullptr, I, &DT) &&
            llvm::isGuaranteedNotToBeUndefOrPoison(s1->getTrueValue(), /*AC=*/nullptr, I, &DT) &&
            llvm::isGuaranteedNotToBeUndefOrPoison(s1->getFalseValue(), /*AC=*/nullptr, I, &DT);
        const bool s0_excl = single_use_chain_to(s0, I) && s0->getParent() == I->getParent();
        const bool s1_excl = single_use_chain_to(s1, I) && s1->getParent() == I->getParent();
        const bool pair_local_exclusive = s0_excl && s1_excl;
        const bool pair_local_single_use =
            same_or_not_match && pair_local_exclusive && (cond_not_undef || arms_noundef_nonpoison) &&
            (!inverted || (not_inst && not_inst->hasOneUse() && not_inst->getParent() == I->getParent()));
        if (!cond_noundef && !pair_local_single_use) continue;

        llvm::Value* t1 = inverted ? s1->getFalseValue() : s1->getTrueValue();
        llvm::Value* f1 = inverted ? s1->getTrueValue() : s1->getFalseValue();
        CombinedArm comb_true =
            combine_scaled_arms(s0->getTrueValue(), lf.terms[i].second, s0_excl, t1, lf.terms[j].second, s1_excl);
        CombinedArm comb_false =
            combine_scaled_arms(s0->getFalseValue(), lf.terms[i].second, s0_excl, f1, lf.terms[j].second, s1_excl);
        LinearForm& lf_true = comb_true.form;
        LinearForm& lf_false = comb_false.form;
        const bool c_true = comb_true.cancelled;
        const bool c_false = comb_false.cancelled;
        const bool cancelled_noundef = comb_true.cancelled_all_noundef && comb_false.cancelled_all_noundef;

        if (linear_forms_equal(lf_true, lf_false)) {
          if (!pair_local_exclusive && (!all_terms_noundef(lf_true) || !cancelled_noundef)) continue;
          lf.terms[i].second = llvm::APInt::getZero(bw);
          lf.terms[j].second = llvm::APInt::getZero(bw);
          add_linear_terms_into(lf, lf_true);
          return build_linear(lf, ity, B);
        }

        // Factor exact common variable terms out of both arms before merging the two selects.
        LinearForm common;
        common.const_term = llvm::APInt::getZero(bw);
        LinearForm lf_true_rem;
        lf_true_rem.const_term = lf_true.const_term;
        LinearForm lf_false_rem = lf_false;
        for (const auto& [tv, tc] : lf_true.terms) {
          bool matched = false;
          for (auto& [fv, fc] : lf_false_rem.terms) {
            if (fv == tv && fc == tc) {
              common.terms.emplace_back(tv, tc);
              fc = llvm::APInt::getZero(bw);
              matched = true;
              break;
            }
          }
          if (!matched) lf_true_rem.terms.emplace_back(tv, tc);
        }
        normalize_linear(lf_true_rem);
        normalize_linear(lf_false_rem);

        const bool rem_pure_const = lf_true_rem.terms.empty() && lf_false_rem.terms.empty();
        const bool rem_simple = !has_select_term(lf_true_rem) && !has_select_term(lf_false_rem) &&
                                lf_true_rem.terms.size() <= 1 && lf_false_rem.terms.size() <= 1;
        const bool can_merge_2_to_1 =
            (pair_local_exclusive && (c_true || c_false || !common.terms.empty() || rem_simple)) ||
            (cond_noundef && all_terms_noundef(common) && cancelled_noundef &&
             (rem_pure_const || ((c_true || c_false) && rem_simple && all_terms_noundef(lf_true_rem) &&
                                 all_terms_noundef(lf_false_rem))));
        if (can_merge_2_to_1) {
          llvm::Value* merged_sel =
              B.CreateSelect(c0, build_linear(lf_true_rem, ity, B), build_linear(lf_false_rem, ity, B));
          lf.terms[i].first = merged_sel;
          lf.terms[i].second = llvm::APInt(bw, 1);
          lf.terms[j].second = llvm::APInt::getZero(bw);
          add_linear_terms_into(lf, common);
          return build_linear(lf, ity, B);
        }
      }
    }
  }

  // Generalize select cancellation across multi-term linear sums (both single-use local and
  // provably non-undef/non-poison multi-use/non-local selects): fold only terms from `lf.terms`
  // that strictly cancel a variable in either arm of `si`.
  if (lf.terms.size() >= 2) {
    for (size_t i = 0; i < lf.terms.size(); ++i) {
      const llvm::APInt& sc = lf.terms[i].second;
      if (!sc.isOne() && !sc.isAllOnes()) continue;
      auto* si = llvm::dyn_cast<llvm::SelectInst>(lf.terms[i].first);
      if (!si || !si->getCondition()->getType()->isIntegerTy(1)) continue;
      const bool si_excl = single_use_chain_to(si, I) && si->getParent() == I->getParent();
      if (!si_excl && !llvm::isGuaranteedNotToBeUndefOrPoison(si->getCondition(), /*AC=*/nullptr, I, &DT)) {
        continue;
      }

      LinearForm lf_true = collect_arm_linear(si->getTrueValue(), si_excl);
      LinearForm lf_false = collect_arm_linear(si->getFalseValue(), si_excl);
      if (!si_excl && (!all_terms_noundef(lf_true) || !all_terms_noundef(lf_false))) continue;
      if (sc.isAllOnes()) {
        lf_true.const_term = -lf_true.const_term;
        for (auto& [v, c] : lf_true.terms)
          c = -c;
        lf_false.const_term = -lf_false.const_term;
        for (auto& [v, c] : lf_false.terms)
          c = -c;
      }

      auto cancels_in = [](const LinearForm& arm, llvm::Value* v, const llvm::APInt& oc) -> bool {
        for (const auto& [av, ac] : arm.terms) {
          if (av == v && (ac + oc).isZero()) return true;
        }
        return false;
      };

      llvm::SmallVector<size_t, 4> cancelling_idxs;
      for (size_t k = 0; k < lf.terms.size(); ++k) {
        if (k == i || lf.terms[k].second.isZero()) continue;
        if (cancels_in(lf_true, lf.terms[k].first, lf.terms[k].second) ||
            cancels_in(lf_false, lf.terms[k].first, lf.terms[k].second)) {
          cancelling_idxs.push_back(k);
        }
      }
      if (cancelling_idxs.empty()) continue;

      LinearForm add_form;
      add_form.const_term = llvm::APInt::getZero(bw);
      for (size_t k : cancelling_idxs) {
        add_form.terms.push_back(lf.terms[k]);
      }
      if (!si_excl && !all_terms_noundef(add_form)) continue;
      for (size_t k : cancelling_idxs) {
        lf.terms[k].second = llvm::APInt::getZero(bw);
      }
      add_linear_terms_into(lf_true, add_form);
      add_linear_terms_into(lf_false, add_form);
      normalize_linear(lf_true);
      normalize_linear(lf_false);

      if (linear_forms_equal(lf_true, lf_false)) {
        lf.terms[i].second = llvm::APInt::getZero(bw);
        add_linear_terms_into(lf, lf_true);
      } else {
        lf.terms[i].first =
            B.CreateSelect(si->getCondition(), build_linear(lf_true, ity, B), build_linear(lf_false, ity, B));
        lf.terms[i].second = llvm::APInt(bw, 1);
      }
      return build_linear(lf, ity, B);
    }
  }

  return nullptr;
}

llvm::Value* try_simplify_select_linear(llvm::Instruction* I, LinearForm& lf, unsigned bw, llvm::Type* ity,
                                        const llvm::DataLayout& dl, const llvm::DominatorTree& DT,
                                        llvm::IRBuilder<>& B) {
  if (auto* r = try_simplify_select_linear_form(I, lf, bw, ity, dl, DT, B)) return r;
  LinearForm lf_multi = collect_linear(I, bw, /*allow_multi_use_root=*/true, /*allow_multi_use_addsub=*/true, I, &DT);
  if (linear_forms_equal(lf_multi, lf)) return nullptr;
  return try_simplify_select_linear_form(I, lf_multi, bw, ity, dl, DT, B);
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

// Cancels same-block PHI pairs `(PA, PB)` in linear form `lf` when `cA * PA + cB * PB` reduces
// to the same constant `K` on every reachable incoming edge (unconditionally, or inductively on
// a natural loop header where every dominated backedge preserves `cA * PA + cB * PB + 0`),
// guarding `freeze_cone` poison flags and `undef`/poison on all cancelled terms.
llvm::Value* try_simplify_correlated_phi_pair(llvm::Instruction* I, LinearForm& lf, bool lf_saw_poison_flag,
                                              unsigned bw, llvm::Type* ity, const llvm::DominatorTree& DT,
                                              const llvm::DenseSet<const llvm::Value*>& freeze_cone,
                                              llvm::IRBuilder<>& B) {
  if (bw < 2 || bw > 128 || lf.terms.size() < 2) return nullptr;
  const bool forbid_poison = freeze_cone.contains(I);
  if (forbid_poison && (lf_saw_poison_flag || ir::extract_binop_flags(I) != ir::kEvalNone)) return nullptr;

  for (size_t i = 0; i < lf.terms.size(); ++i) {
    const llvm::APInt& cA = lf.terms[i].second;
    if (cA.isZero()) continue;
    auto* PA = llvm::dyn_cast<llvm::PHINode>(lf.terms[i].first);
    if (!PA || PA->getNumIncomingValues() < 2) continue;
    llvm::BasicBlock* H = PA->getParent();
    if (!H || !DT.isReachableFromEntry(H)) continue;

    for (size_t j = i + 1; j < lf.terms.size(); ++j) {
      const llvm::APInt& cB = lf.terms[j].second;
      if (cB.isZero()) continue;
      auto* PB = llvm::dyn_cast<llvm::PHINode>(lf.terms[j].first);
      if (!PB || PB == PA || PB->getParent() != H || PB->getNumIncomingValues() != PA->getNumIncomingValues()) {
        continue;
      }

      std::optional<llvm::APInt> common_K;
      bool all_ok = true;
      llvm::SmallPtrSet<llvm::BasicBlock*, 8> seen_ibs;

      for (unsigned idx = 0; idx < PA->getNumIncomingValues(); ++idx) {
        llvm::BasicBlock* ib = PA->getIncomingBlock(idx);
        if (!ib || !DT.isReachableFromEntry(ib) || !seen_ibs.insert(ib).second) continue;
        if (PB->getBasicBlockIndex(ib) < 0) {
          all_ok = false;
          break;
        }
        llvm::Instruction* ib_term = ib->getTerminator();
        if (!ib_term) {
          all_ok = false;
          break;
        }
        llvm::Value* va = PA->getIncomingValue(idx);
        llvm::Value* vb = PB->getIncomingValueForBlock(ib);
        if (!va || !vb) {
          all_ok = false;
          break;
        }

        bool pa_pf = false, pb_pf = false;
        bool pa_drop = false, pb_drop = false;
        LinearForm la = collect_linear(va, bw, /*allow_multi_use_root=*/true, /*allow_multi_use_addsub=*/true, ib_term,
                                       &DT, /*max_depth=*/6, &pa_pf, &pa_drop);
        LinearForm lb = collect_linear(vb, bw, /*allow_multi_use_root=*/true, /*allow_multi_use_addsub=*/true, ib_term,
                                       &DT, /*max_depth=*/6, &pb_pf, &pb_drop);
        if (pa_drop || pb_drop || (forbid_poison && (pa_pf || pb_pf))) {
          all_ok = false;
          break;
        }

        LinearForm arm_lf;
        arm_lf.const_term = cA * la.const_term + cB * lb.const_term;
        bool cancelled_safe = true;
        auto add_scaled = [&](const LinearForm& src, const llvm::APInt& scale) {
          for (const auto& [sv, sc] : src.terms) {
            llvm::APInt prod = scale * sc;
            if (sc.isZero() || prod.isZero()) {
              if (!llvm::isGuaranteedNotToBeUndefOrPoison(sv, /*AC=*/nullptr, ib_term, &DT)) {
                cancelled_safe = false;
              }
              continue;
            }
            bool found = false;
            for (auto& [dv, dc] : arm_lf.terms) {
              if (dv == sv) {
                dc += prod;
                found = true;
                break;
              }
            }
            if (!found) arm_lf.terms.emplace_back(sv, prod);
          }
        };
        add_scaled(la, cA);
        add_scaled(lb, cB);

        for (const auto& [av, ac] : arm_lf.terms) {
          if (ac.isZero() && !llvm::isGuaranteedNotToBeUndefOrPoison(av, /*AC=*/nullptr, ib_term, &DT)) {
            cancelled_safe = false;
            break;
          }
        }
        if (!cancelled_safe) {
          all_ok = false;
          break;
        }
        normalize_linear(arm_lf);

        if (arm_lf.terms.empty()) {
          if (!common_K) {
            common_K = arm_lf.const_term;
          } else if (*common_K != arm_lf.const_term) {
            all_ok = false;
            break;
          }
        } else if (DT.dominates(H, ib)) {
          // Inductive preservation on a dominated backedge: `cA * PA[ib] + cB * PB[ib] == cA * PA + cB * PB`.
          if (!arm_lf.const_term.isZero() || arm_lf.terms.size() != 2) {
            all_ok = false;
            break;
          }
          const bool direct_match = (arm_lf.terms[0].first == PA && arm_lf.terms[0].second == cA &&
                                     arm_lf.terms[1].first == PB && arm_lf.terms[1].second == cB);
          const bool swapped_match = (arm_lf.terms[0].first == PB && arm_lf.terms[0].second == cB &&
                                      arm_lf.terms[1].first == PA && arm_lf.terms[1].second == cA);
          if (!direct_match && !swapped_match) {
            all_ok = false;
            break;
          }
        } else {
          all_ok = false;
          break;
        }
      }

      if (all_ok && common_K) {
        lf.terms[i].second = llvm::APInt::getZero(bw);
        lf.terms[j].second = llvm::APInt::getZero(bw);
        lf.const_term += *common_K;
        normalize_linear(lf);
        return build_linear(lf, ity, B);
      }
    }
  }
  return nullptr;
}

llvm::Value* try_simplify_add_sub_linear(llvm::Instruction* I, const llvm::DataLayout& dl,
                                         const llvm::DominatorTree& DT,
                                         const llvm::DenseSet<const llvm::Value*>& freeze_cone, llvm::IRBuilder<>& B) {
  const bool is_disjoint_or =
      I->getOpcode() == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(I)->isDisjoint();
  if (!I->getType()->isIntegerTy() ||
      (I->getOpcode() != llvm::Instruction::Add && I->getOpcode() != llvm::Instruction::Sub && !is_disjoint_or)) {
    return nullptr;
  }
  unsigned bw = I->getType()->getIntegerBitWidth();
  llvm::Type* ity = I->getType();
  bool lf_poison_flag = false;
  bool lf_dropped_non_noundef = false;
  LinearForm lf = collect_linear(I, bw, true, false, I, &DT, 8, &lf_poison_flag, &lf_dropped_non_noundef);

  // Ring-linear cancellation: x*C + x*(-C) -> 0, (x*C + K) + x*(-C) -> K,
  // and additive constant merging `(x + C1) + C2 -> x + (C1 + C2)`.
  const bool forbid_root_poison =
      freeze_cone.contains(I) && (is_disjoint_or || lf_poison_flag || lf_dropped_non_noundef);
  if (!forbid_root_poison && (lf.had_duplicate_var || (lf.nonzero_const_count >= 2 && !freeze_cone.contains(I)))) {
    size_t nonzero_vars = 0;
    for (const auto& [v, c] : lf.terms) {
      if (!c.isZero()) ++nonzero_vars;
    }
    if (lf.nonzero_const_count >= 2 || nonzero_vars < lf.terms.size() || lf.terms.size() == 1) {
      return build_linear(lf, ity, B);
    }
  }

  // Disjoint-mask recombination: (X & m1) + (X & m2) -> X & (m1 | m2) when (m1 & m2) == 0.
  if (!forbid_root_poison && lf.terms.size() >= 2) {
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

  if (auto* r = try_simplify_correlated_phi_pair(I, lf, lf_poison_flag || lf_dropped_non_noundef, bw, ity, DT,
                                                 freeze_cone, B)) {
    return r;
  }
  {
    bool lf_multi_pf = false;
    bool lf_multi_drop = false;
    LinearForm lf_multi = collect_linear(I, bw, /*allow_multi_use_root=*/true, /*allow_multi_use_addsub=*/true, I, &DT,
                                         8, &lf_multi_pf, &lf_multi_drop);
    if (!linear_forms_equal(lf_multi, lf)) {
      if (auto* r = try_simplify_correlated_phi_pair(I, lf_multi, lf_multi_pf || lf_multi_drop, bw, ity, DT,
                                                     freeze_cone, B)) {
        return r;
      }
    }
  }

  if (!forbid_root_poison) {
    if (auto* r = try_simplify_select_linear(I, lf, bw, ity, dl, DT, B)) return r;
  }
  if (is_disjoint_or) return nullptr;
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

// Recombines 2-limb split constant multiplies:
//   Case 1: `add (mul (lshr X, k), C_hi), (mul (and X, (1<<k)-1), C_lo)` -> `mul X, C_lo`
//   Case 2: `X == shl(Y, s)` (`0 < s < k`) and low limb is `or(and(X, mask), low_part)` with
//           all bits `>= s` of `low_part` proven zero -> `mul (or X, low_part), C_lo`
// for arbitrary width `2 <= W <= 128`, `1 <= k < W`, and `C_hi == C_lo << k (mod 2^W)`.
llvm::Value* try_simplify_split_mul(llvm::Instruction* I, const llvm::DataLayout& dl, const llvm::DominatorTree& DT,
                                    llvm::IRBuilder<>& B, bool* out_created_freeze = nullptr) {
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
          const llvm::KnownBits kb = llvm::computeKnownBits(low_part, dl, /*Depth=*/0, /*AC=*/nullptr, I, &DT);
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
    size_t child_idx = 0;
    bool visited = false;
    std::vector<LeafVec> added_or;
    std::vector<LeafVec> added_and;
  };

  uint32_t changed = 0;
  std::vector<Frame> stack;
  stack.push_back(Frame{DT.getRootNode(), 0, false, {}, {}});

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

    if (fr.child_idx < fr.node->getNumChildren()) {
      const llvm::DomTreeNode* child = fr.node->begin()[fr.child_idx++];
      stack.push_back(Frame{child, 0, false, {}, {}});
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

}  // namespace

namespace passes {

uint32_t simplify_mba(llvm::Module& mod) {
  uint32_t total = 0;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();

  for (auto& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;
    llvm::DominatorTree DT(F);
    total += cse_assoc_i1_logic(F, DT);
    total += unencode_odd_mul_loop_ivs(F, DT);
    llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);

    std::deque<llvm::Instruction*> worklist;
    std::unordered_set<llvm::Instruction*> in_wl;
    auto push_inst = [&](llvm::Instruction* inst) {
      if (!inst || !inst->getParent() || !DT.isReachableFromEntry(inst->getParent())) return;
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
        unsigned opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
            opc == llvm::Instruction::Or || opc == llvm::Instruction::And) {
          if (in_wl.insert(inst).second) worklist.push_back(inst);
        }
      } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst); ic && (ic->isEquality() || ic->isSigned())) {
        if (in_wl.insert(inst).second) worklist.push_back(inst);
      } else if (llvm::isa<llvm::SwitchInst>(inst)) {
        if (in_wl.insert(inst).second) worklist.push_back(inst);
      } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(inst);
                 tr && tr->getType()->isIntegerTy() && tr->getType()->getIntegerBitWidth() <= 128) {
        if (in_wl.insert(inst).second) worklist.push_back(inst);
      }
    };

    for (auto& BB : F) {
      if (!DT.isReachableFromEntry(&BB)) continue;
      for (auto& I : BB) {
        push_inst(&I);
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
      bool created_freeze = false;
      llvm::Value* replacement = try_simplify_bitwise_and_affine(I, DT, B, &created_freeze);
      if (!replacement) {
        replacement = try_simplify_split_carry_add(I, dl, B);
      }
      if (!replacement) {
        replacement = try_simplify_split_mul(I, dl, DT, B, &created_freeze);
      }
      if (!replacement) {
        replacement = try_simplify_add_sub_linear(I, dl, DT, freeze_cone, B);
      }
      if (replacement && replacement != I) {
        for (llvm::User* u : I->users()) {
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui != I) push_inst(ui);
        }
        if (auto* ri = llvm::dyn_cast<llvm::Instruction>(replacement)) push_inst(ri);
        const bool was_in_freeze_cone = freeze_cone.erase(I);
        I->replaceAllUsesWith(replacement);
        I->eraseFromParent();
        if (was_in_freeze_cone || created_freeze) {
          freeze_cone = ir::collect_freeze_cone(F);
        }
        ++total;
      }
    }
  }

  return total;
}

}  // namespace passes

}  // namespace karyo
