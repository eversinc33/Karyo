#include "mba_simplify_internal.hpp"

#include <karyo/ir_semantics.hpp>

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <utility>

namespace karyo::passes::mba_detail {

using namespace llvm::PatternMatch;

bool is_not_of(llvm::Value* cand, llvm::Value* base, llvm::Value** shared_var, bool* prefer_keep_base) {
  if (match(cand, m_Not(m_Specific(base)))) {
    if (shared_var) *shared_var = base;
    if (prefer_keep_base) *prefer_keep_base = true;
    return true;
  }
  llvm::Value* neg_src = nullptr;
  if (match(base, m_Neg(m_Value(neg_src))) && match(cand, m_c_Add(m_Specific(neg_src), m_AllOnes()))) {
    if (shared_var) *shared_var = neg_src;
    if (prefer_keep_base) *prefer_keep_base = true;
    return true;
  }
  if (match(cand, m_Neg(m_Value(neg_src))) && match(base, m_c_Add(m_Specific(neg_src), m_AllOnes()))) {
    if (shared_var) *shared_var = neg_src;
    if (prefer_keep_base) *prefer_keep_base = false;
    return true;
  }
  llvm::Value* add_x = nullptr;
  const llvm::APInt *k_add = nullptr, *k_sub = nullptr;
  if (match(base, m_c_Add(m_Value(add_x), m_APInt(k_add))) && match(cand, m_Sub(m_APInt(k_sub), m_Specific(add_x))) &&
      *k_sub == ~(*k_add)) {
    if (shared_var) *shared_var = add_x;
    if (prefer_keep_base) *prefer_keep_base = true;
    return true;
  }
  if (match(cand, m_c_Add(m_Value(add_x), m_APInt(k_add))) && match(base, m_Sub(m_APInt(k_sub), m_Specific(add_x))) &&
      *k_sub == ~(*k_add)) {
    if (shared_var) *shared_var = add_x;
    if (prefer_keep_base) *prefer_keep_base = false;
    return true;
  }
  return false;
}

namespace {

// Exact 2-level stratified Zhou / SiMBA linear-MBA solver (arbitrary APInt width 2..128):
//   Layer 2 (Linear Arithmetic): add, sub, mul <const != 0>, shl <const k < bw>
//   Layer 1 (Bitwise):           and, or, xor over Layer 1 and leaves only
//                                (plus exact shift-pull-out of `shl(_, k)` across `and`/`or`/`xor`
//                                 when constant siblings have low `k` bits zero).
enum class StratifiedOp : uint8_t { Leaf, Const, ShiftedConst, Not, And, Or, Xor, Add, Sub, MulConst, ShlConst };

struct StratifiedNode {
  StratifiedOp op = StratifiedOp::Leaf;
  int lhs = -1, rhs = -1;
  unsigned aux = 0;  // leaf_idx for Leaf, shift_amt for ShlConst/ShiftedConst
  bool inv = false;  // leaf_inverted for Leaf
  llvm::APInt cval = llvm::APInt();
  StratifiedNode(StratifiedOp o, int l = -1, int r = -1, unsigned a = 0, bool iv = false,
                 llvm::APInt cv = llvm::APInt())
      : op(o), lhs(l), rhs(r), aux(a), inv(iv), cval(std::move(cv)) {}
};

bool match_shift_factor(llvm::Value* v, unsigned bw, const llvm::BasicBlock* root_bb, llvm::Value*& base,
                        unsigned& shift_k, const llvm::SmallPtrSetImpl<const llvm::Instruction*>& peel_set) {
  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
  if (!bo || bo->getParent() != root_bb || peel_set.contains(bo)) return false;
  const unsigned opc = bo->getOpcode();
  if (opc == llvm::Instruction::Shl) {
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
        ci && !ci->isZero() && ci->getValue().ult(bw)) {
      base = bo->getOperand(0);
      shift_k = static_cast<unsigned>(ci->getZExtValue());
      return true;
    }
  } else if (opc == llvm::Instruction::Mul) {
    for (unsigned s = 0; s < 2; ++s) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(s));
          ci && ci->getValue().isPowerOf2() && !ci->isOne()) {
        base = bo->getOperand(1 - s);
        shift_k = ci->getValue().logBase2();
        return true;
      }
    }
  } else if (opc == llvm::Instruction::Add && bw >= 2 && bo->getOperand(0) == bo->getOperand(1)) {
    base = bo->getOperand(0);
    shift_k = 1;
    return true;
  }
  return false;
}

bool can_factor_shift_k(llvm::Value* v, unsigned bw, const llvm::BasicBlock* root_bb, unsigned k, unsigned depth,
                        const llvm::SmallPtrSetImpl<const llvm::Instruction*>& peel_set) {
  if (depth > 6) return false;
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return ci->isZero() || ci->getValue().countr_zero() >= k;
  llvm::Value* base = nullptr;
  unsigned found_k = 0;
  if (match_shift_factor(v, bw, root_bb, base, found_k, peel_set)) return found_k == k;
  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
  if (!bo || bo->getParent() != root_bb || peel_set.contains(bo)) return false;
  const unsigned opc = bo->getOpcode();
  if (opc != llvm::Instruction::And && opc != llvm::Instruction::Or && opc != llvm::Instruction::Xor) return false;
  return can_factor_shift_k(bo->getOperand(0), bw, root_bb, k, depth + 1, peel_set) &&
         can_factor_shift_k(bo->getOperand(1), bw, root_bb, k, depth + 1, peel_set);
}

bool try_detect_bitwise_shift(llvm::Value* v, unsigned bw, const llvm::BasicBlock* root_bb, unsigned& out_k,
                              unsigned depth, const llvm::SmallPtrSetImpl<const llvm::Instruction*>& peel_set) {
  if (depth > 6) return false;
  llvm::Value* base = nullptr;
  if (match_shift_factor(v, bw, root_bb, base, out_k, peel_set)) return true;
  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
  if (!bo || bo->getParent() != root_bb || peel_set.contains(bo)) return false;
  const unsigned opc = bo->getOpcode();
  if (opc != llvm::Instruction::And && opc != llvm::Instruction::Or && opc != llvm::Instruction::Xor) return false;
  for (unsigned s = 0; s < 2; ++s) {
    unsigned cand_k = 0;
    if (try_detect_bitwise_shift(bo->getOperand(s), bw, root_bb, cand_k, depth + 1, peel_set) &&
        can_factor_shift_k(bo->getOperand(1 - s), bw, root_bb, cand_k, depth + 1, peel_set)) {
      out_k = cand_k;
      return true;
    }
  }
  return false;
}

// Emits (`B != nullptr`) or dry-run counts (`B == nullptr`) `const_term + sum(c_i * v_i)`
// with zero poison flags and <= 1 use per leaf.
llvm::Value* emit_or_count_affine(const llvm::SmallVectorImpl<std::pair<llvm::Value*, llvm::APInt>>& terms,
                                  const llvm::APInt& const_term, llvm::Type* ity, llvm::IRBuilder<>* B,
                                  unsigned& out_ops) {
  const unsigned bw = ity->getIntegerBitWidth();
  out_ops = 0;
  auto mk_c = [&](const llvm::APInt& c) -> llvm::Value* { return B ? llvm::ConstantInt::get(ity, c) : nullptr; };
  auto mk_add = [&](llvm::Value* a, llvm::Value* b) {
    ++out_ops;
    return B ? B->CreateAdd(a, b) : nullptr;
  };
  auto mk_sub = [&](llvm::Value* a, llvm::Value* b) {
    ++out_ops;
    return B ? B->CreateSub(a, b) : nullptr;
  };
  auto mk_mul = [&](llvm::Value* a, const llvm::APInt& c) {
    ++out_ops;
    return B ? B->CreateMul(a, mk_c(c)) : nullptr;
  };
  auto mk_shl = [&](llvm::Value* a, unsigned k) {
    ++out_ops;
    return B ? B->CreateShl(a, mk_c(llvm::APInt(bw, k))) : nullptr;
  };
  auto mk_not = [&](llvm::Value* a) {
    ++out_ops;
    return B ? B->CreateNot(a) : nullptr;
  };

  if (terms.empty()) return mk_c(const_term);
  if (std::all_of(terms.begin(), terms.end(), [](const auto& kv) { return kv.second.isAllOnes(); })) {
    llvm::Value* sum = terms[0].first;
    for (size_t i = 1; i < terms.size(); ++i)
      sum = mk_add(sum, terms[i].first);
    return const_term.isAllOnes() ? mk_not(sum) : mk_sub(mk_c(const_term), sum);
  }

  auto prio = [](const llvm::APInt& c) -> int {
    if (c.isOne()) return 0;
    if (c.isPowerOf2()) return 1;
    if (!c.isAllOnes() && !(-c).isPowerOf2()) return 2;
    return c.isAllOnes() ? 3 : 4;
  };
  llvm::SmallVector<size_t, 5> order(terms.size());
  for (size_t i = 0; i < terms.size(); ++i)
    order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return prio(terms[a].second) < prio(terms[b].second); });

  llvm::Value* acc = nullptr;
  bool has_acc = false;
  bool const_consumed = false;
  for (size_t idx : order) {
    llvm::Value* v = terms[idx].first;
    const llvm::APInt& c = terms[idx].second;
    if (!has_acc) {
      has_acc = true;
      if (c.isOne()) {
        acc = v;
      } else if (c.isAllOnes()) {
        acc = mk_sub(mk_c(const_term), v);
        const_consumed = true;
      } else if (c.isPowerOf2()) {
        acc = mk_shl(v, c.logBase2());
      } else if ((-c).isPowerOf2()) {
        acc = mk_sub(mk_c(const_term), mk_shl(v, (-c).logBase2()));
        const_consumed = true;
      } else {
        acc = mk_mul(v, c);
      }
    } else {
      if (c.isOne()) {
        acc = mk_add(acc, v);
      } else if (c.isAllOnes()) {
        acc = mk_sub(acc, v);
      } else if (c.isPowerOf2()) {
        acc = mk_add(acc, mk_shl(v, c.logBase2()));
      } else if ((-c).isPowerOf2()) {
        acc = mk_sub(acc, mk_shl(v, (-c).logBase2()));
      } else {
        acc = mk_add(acc, mk_mul(v, c));
      }
    }
  }
  if (!const_consumed && !const_term.isZero()) acc = mk_add(acc, mk_c(const_term));
  return acc;
}

// Emits (`B != nullptr`) or dry-run counts (`B == nullptr`) any of the 10 non-trivial 2-var Boolean ops
// identified by 4-bit truth table `tt4` (bit `2*y + x` for `(x, y) in {0,1}^2`).
llvm::Value* emit_or_count_bool2(llvm::Value* x, llvm::Value* y, unsigned tt4, llvm::Type* ity, llvm::IRBuilder<>* B,
                                 unsigned& out_ops, llvm::APInt* out_folded_const = nullptr) {
  out_ops = 0;
  if (auto* cx = llvm::dyn_cast<llvm::ConstantInt>(x)) {
    if (auto* cy = llvm::dyn_cast<llvm::ConstantInt>(y)) {
      const llvm::APInt &ax = cx->getValue(), &ay = cy->getValue();
      llvm::APInt res = llvm::APInt::getZero(ax.getBitWidth());
      if (tt4 & 1u) res |= (~ax & ~ay);
      if (tt4 & 2u) res |= (ax & ~ay);
      if (tt4 & 4u) res |= (~ax & ay);
      if (tt4 & 8u) res |= (ax & ay);
      if (out_folded_const) *out_folded_const = res;
      return B ? llvm::ConstantInt::get(ity, res) : nullptr;
    }
  }
  auto mk_not = [&](llvm::Value* v) -> llvm::Value* {
    if (auto* ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(v)) {
      return B ? llvm::ConstantInt::get(ity, ~ci->getValue()) : nullptr;
    }
    ++out_ops;
    return B ? B->CreateNot(v) : nullptr;
  };
  auto mk_and = [&](llvm::Value* a, llvm::Value* b) {
    ++out_ops;
    return B ? B->CreateAnd(a, b) : nullptr;
  };
  auto mk_or = [&](llvm::Value* a, llvm::Value* b) {
    ++out_ops;
    return B ? B->CreateOr(a, b) : nullptr;
  };
  auto mk_xor = [&](llvm::Value* a, llvm::Value* b) {
    ++out_ops;
    return B ? B->CreateXor(a, b) : nullptr;
  };
  switch (tt4) {
    case 0b1000:
      return mk_and(x, y);
    case 0b0111:
      return mk_not(mk_and(x, y));
    case 0b1110:
      return mk_or(x, y);
    case 0b0001:
      return mk_not(mk_or(x, y));
    case 0b0110:
      return mk_xor(x, y);
    case 0b1001:
      if (llvm::isa<llvm::ConstantInt>(y)) return mk_xor(x, mk_not(y));
      if (llvm::isa<llvm::ConstantInt>(x)) return mk_xor(y, mk_not(x));
      return mk_not(mk_xor(x, y));
    case 0b0010:
      return mk_and(x, mk_not(y));
    case 0b0100:
      return mk_and(mk_not(x), y);
    case 0b1011:
      return mk_or(x, mk_not(y));
    case 0b1101:
      return mk_or(mk_not(x), y);
    default:
      return nullptr;
  }
}

}  // namespace

llvm::Value* try_simplify_stratified_linear_mba(llvm::Instruction* I, const llvm::DominatorTree& DT,
                                                const llvm::DenseSet<const llvm::Value*>& freeze_cone,
                                                llvm::IRBuilder<>& B, bool* out_created_freeze) {
  auto* root_bo = llvm::dyn_cast<llvm::BinaryOperator>(I);
  if (!root_bo || !I->getType()->isIntegerTy()) return nullptr;
  const unsigned bw = I->getType()->getIntegerBitWidth();
  const unsigned root_opc = root_bo->getOpcode();
  if (bw < 2 || bw > 128 ||
      (root_opc != llvm::Instruction::Add && root_opc != llvm::Instruction::Sub && root_opc != llvm::Instruction::Xor &&
       root_opc != llvm::Instruction::Or && root_opc != llvm::Instruction::And)) {
    return nullptr;
  }
  llvm::Type* ity = I->getType();
  constexpr unsigned kMaxConeOps = 32, kMaxLeaves = 4, kMaxRawLeaves = 6, kMaxDepth = 16;

  auto run_attempt = [&](const llvm::SmallPtrSetImpl<const llvm::Instruction*>& peel_set,
                         llvm::SmallVectorImpl<const llvm::Instruction*>* out_peel) -> llvm::Value* {
    llvm::SmallVector<StratifiedNode, 32> nodes;
    llvm::SmallVector<llvm::Value*, 6> leaves;
    llvm::SmallPtrSet<const llvm::Instruction*, 32> cone_insts;
    llvm::DenseMap<std::pair<const llvm::Value*, uint32_t>, int> memo;
    unsigned cone_ops = 0;
    bool saw_poison_flag = false, failed = false;

    auto add_node = [&](StratifiedNode n) -> int {
      int id = static_cast<int>(nodes.size());
      nodes.push_back(std::move(n));
      return id;
    };
    auto find_or_add_const_leaf = [&](const llvm::APInt& m, unsigned sh, unsigned& out_idx, bool& out_inv) -> bool {
      if (sh > 0) {
        for (unsigned i = 0; i < leaves.size(); ++i) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(leaves[i])) {
            if (ci->getValue().shl(sh) == m) {
              out_idx = i;
              out_inv = false;
              return true;
            }
            if ((~ci->getValue()).shl(sh) == m) {
              out_idx = i;
              out_inv = true;
              return true;
            }
          }
        }
      }
      const llvm::APInt eff = (sh > 0) ? m.lshr(sh) : m;
      for (unsigned i = 0; i < leaves.size(); ++i) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(leaves[i])) {
          if (ci->getValue() == eff) {
            out_idx = i;
            out_inv = false;
            return true;
          }
          if (~ci->getValue() == eff) {
            out_idx = i;
            out_inv = true;
            return true;
          }
        }
      }
      if (leaves.size() >= kMaxRawLeaves) return false;
      out_idx = static_cast<unsigned>(leaves.size());
      out_inv = false;
      leaves.push_back(llvm::ConstantInt::get(ity, eff));
      return true;
    };
    auto add_leaf = [&](llvm::Value* v) -> int {
      if (llvm::isa<llvm::UndefValue>(v)) {
        failed = true;
        return -1;
      }
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        unsigned idx = 0;
        bool inv = false;
        if (!find_or_add_const_leaf(ci->getValue(), 0, idx, inv)) {
          failed = true;
          return -1;
        }
        return add_node({StratifiedOp::Leaf, -1, -1, idx, inv});
      }
      for (unsigned i = 0; i < leaves.size(); ++i) {
        if (leaves[i] == v) return add_node({StratifiedOp::Leaf, -1, -1, i, false});
      }
      if (leaves.size() >= kMaxRawLeaves) {
        failed = true;
        return -1;
      }
      unsigned idx = static_cast<unsigned>(leaves.size());
      leaves.push_back(v);
      return add_node({StratifiedOp::Leaf, -1, -1, idx, false});
    };

    std::function<int(llvm::Value*, bool, unsigned, unsigned)> build = [&](llvm::Value* v, bool in_bw, unsigned sh_k,
                                                                           unsigned depth) -> int {
      if (failed || depth > kMaxDepth || llvm::isa<llvm::UndefValue>(v)) {
        failed = true;
        return -1;
      }
      const uint32_t skey = (sh_k << 1) | (in_bw ? 1u : 0u);
      if (auto it = memo.find({v, skey}); it != memo.end()) return it->second;

      int res = -1;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        if (!in_bw || (sh_k == 0 && (ci->isZero() || ci->getValue().isAllOnes()))) {
          res = add_node({StratifiedOp::Const, -1, -1, 0, false, ci->getValue()});
        } else if (sh_k > 0) {
          res = ci->isZero() ? add_node({StratifiedOp::Const, -1, -1, 0, false, llvm::APInt::getZero(bw)})
                             : add_node({StratifiedOp::ShiftedConst, -1, -1, sh_k, false, ci->getValue()});
        } else {
          res = add_leaf(v);
        }
        return memo[{v, skey}] = res;
      }

      auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
      const bool is_root = (v == I && !in_bw && sh_k == 0);
      if (!bo || bo->getParent() != I->getParent() || (!is_root && peel_set.contains(bo)) || cone_ops >= kMaxConeOps) {
        if (sh_k > 0) {
          failed = true;
          return -1;
        }
        return memo[{v, skey}] = add_leaf(v);
      }

      const unsigned opc = bo->getOpcode();
      auto rec = [&]() {
        if (cone_insts.insert(bo).second) {
          ++cone_ops;
          if (ir::extract_binop_flags(bo) != ir::kEvalNone) saw_poison_flag = true;
        }
      };
      auto bw_op = [](unsigned o) {
        return o == llvm::Instruction::And ? StratifiedOp::And
                                           : (o == llvm::Instruction::Or ? StratifiedOp::Or : StratifiedOp::Xor);
      };

      if (sh_k > 0) {
        llvm::Value* base = nullptr;
        unsigned fk = 0;
        if (match_shift_factor(bo, bw, I->getParent(), base, fk, peel_set) && fk == sh_k) {
          rec();
          res = build(base, true, 0, depth + 1);
        } else if (opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
          rec();
          int l = build(bo->getOperand(0), true, sh_k, depth + 1);
          int r = build(bo->getOperand(1), true, sh_k, depth + 1);
          if (!failed) res = add_node({bw_op(opc), l, r});
        } else {
          failed = true;
        }
      } else if (in_bw) {
        // Strict Layer 1 boundary: never traverse into arithmetic ops (`add`, `sub`, `mul`, `shl`).
        if (opc != llvm::Instruction::And && opc != llvm::Instruction::Or && opc != llvm::Instruction::Xor) {
          res = add_leaf(v);
        } else if (llvm::Value* ns = nullptr; opc == llvm::Instruction::Xor && match(bo, m_Not(m_Value(ns)))) {
          rec();
          int c = build(ns, true, 0, depth + 1);
          if (!failed) res = add_node({StratifiedOp::Not, c, -1});
        } else {
          rec();
          int l = build(bo->getOperand(0), true, 0, depth + 1);
          int r = build(bo->getOperand(1), true, 0, depth + 1);
          if (!failed) res = add_node({bw_op(opc), l, r});
        }
      } else if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub) {
        rec();
        int l = build(bo->getOperand(0), false, 0, depth + 1);
        int r = build(bo->getOperand(1), false, 0, depth + 1);
        if (!failed) res = add_node({opc == llvm::Instruction::Add ? StratifiedOp::Add : StratifiedOp::Sub, l, r});
      } else if (opc == llvm::Instruction::Mul) {
        llvm::Value* dyn_op = nullptr;
        const llvm::APInt* cp = nullptr;
        if (match(bo, m_c_Mul(m_Value(dyn_op), m_APInt(cp))) && !cp->isZero()) {
          rec();
          int c = build(dyn_op, false, 0, depth + 1);
          if (!failed) res = add_node({StratifiedOp::MulConst, c, -1, 0, false, *cp});
        } else {
          res = add_leaf(v);
        }
      } else if (opc == llvm::Instruction::Shl) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); ci && ci->getValue().ult(bw)) {
          rec();
          int c = build(bo->getOperand(0), false, 0, depth + 1);
          if (!failed) res = add_node({StratifiedOp::ShlConst, c, -1, static_cast<unsigned>(ci->getZExtValue())});
        } else {
          res = add_leaf(v);
        }
      } else if (opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
        unsigned fk = 0;
        if (try_detect_bitwise_shift(bo, bw, I->getParent(), fk, 0, peel_set)) {
          int inner = build(bo, true, fk, depth + 1);
          if (!failed) res = add_node({StratifiedOp::ShlConst, inner, -1, fk});
        } else {
          res = build(bo, true, 0, depth);
        }
      } else {
        res = add_leaf(v);
      }
      return failed ? -1 : (memo[{v, skey}] = res);
    };

    const int root_id = build(I, false, 0, 0);
    if (failed || root_id < 0 || cone_ops < 2 || (freeze_cone.contains(I) && saw_poison_flag)) return nullptr;

    // Keep `leaves` and `cone_insts` strictly disjoint: if an instruction appeared both as a
    // Layer-1 leaf and an expanded Layer-2 interior node, peel it into a leaf on retry so both
    // paths share the same leaf and `dead_if_replaced` never overcounts it.
    bool has_overlap = false;
    for (llvm::Value* lv : leaves) {
      if (auto* li = llvm::dyn_cast<llvm::Instruction>(lv); li && li != I && cone_insts.contains(li)) {
        has_overlap = true;
        if (out_peel) out_peel->push_back(li);
      }
    }
    if (has_overlap) return nullptr;

    for (StratifiedNode& nd : nodes) {
      if (nd.op != StratifiedOp::ShiftedConst) continue;
      unsigned idx = 0;
      bool inv = false;
      if (!find_or_add_const_leaf(nd.cval, nd.aux, idx, inv)) return nullptr;
      nd.op = StratifiedOp::Leaf;
      nd.aux = idx;
      nd.inv = inv;
    }

    const bool in_freeze_cone = freeze_cone.contains(I);

    // Alias raw `v` to an already-present `freeze v` leaf in the same cone (strictly refines
    // `undef`/`poison` without introducing a second `freeze`, skipped inside `freeze_cone`).
    bool erased_maybe_undef = false;
    if (!in_freeze_cone) {
      for (unsigned i = 0; i < leaves.size(); ++i) {
        auto* fi = llvm::dyn_cast<llvm::FreezeInst>(leaves[i]);
        if (!fi) continue;
        llvm::Value* raw_v = fi->getOperand(0);
        for (unsigned j = 0; j < leaves.size();) {
          if (j == i || leaves[j] != raw_v) {
            ++j;
            continue;
          }
          if (!llvm::isa<llvm::ConstantInt>(leaves[j]) && !llvm::isGuaranteedNotToBeUndef(leaves[j], nullptr, I, &DT)) {
            erased_maybe_undef = true;
          }
          const unsigned dst = (j < i) ? (i - 1) : i;
          for (StratifiedNode& nd : nodes) {
            if (nd.op != StratifiedOp::Leaf) continue;
            if (nd.aux == j) nd.aux = dst;
            else if (nd.aux > j) --nd.aux;
          }
          leaves.erase(leaves.begin() + j);
          if (j < i) --i;
        }
      }
    }

    // Alias `is_not_of` algebraic negations among non-constant leaves, guarded against escaping `undef`
    // and poison-flagged instructions inside `freeze` cones.
    llvm::SmallPtrSet<const llvm::Instruction*, 4> dropped_alias_insts;
    auto has_poison_flags = [](llvm::Value* v) -> bool {
      auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
      return inst && ir::extract_binop_flags(inst) != ir::kEvalNone;
    };
    auto leaf_excl = [&](llvm::Value* lv) -> bool {
      auto* inst = llvm::dyn_cast<llvm::Instruction>(lv);
      return inst && inst->getParent() == I->getParent() &&
             std::all_of(inst->user_begin(), inst->user_end(), [&](const llvm::User* u) {
               auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
               return ui && cone_insts.contains(ui);
             });
    };
    for (unsigned i = 0; i < leaves.size(); ++i) {
      if (llvm::isa<llvm::ConstantInt>(leaves[i])) continue;
      for (unsigned j = i + 1; j < leaves.size();) {
        llvm::Value* sv = nullptr;
        bool pref_i = true;
        if (llvm::isa<llvm::ConstantInt>(leaves[j]) || !is_not_of(leaves[j], leaves[i], &sv, &pref_i)) {
          ++j;
          continue;
        }
        if (in_freeze_cone && (has_poison_flags(leaves[i]) || has_poison_flags(leaves[j]))) {
          ++j;
          continue;
        }
        const bool sv_nu = llvm::isGuaranteedNotToBeUndef(sv, nullptr, I, &DT);
        const bool ok_j = sv_nu || leaf_excl(leaves[j]);
        const bool ok_i = sv_nu || leaf_excl(leaves[i]);
        if (!ok_j && !ok_i) {
          ++j;
          continue;
        }
        if (!ok_j || (ok_i && !pref_i)) {
          std::swap(leaves[i], leaves[j]);
          for (StratifiedNode& nd : nodes) {
            if (nd.op == StratifiedOp::Leaf) {
              if (nd.aux == i) nd.aux = j;
              else if (nd.aux == j) nd.aux = i;
            }
          }
        }
        if (auto* di = llvm::dyn_cast<llvm::Instruction>(leaves[j]); di && leaf_excl(di)) {
          dropped_alias_insts.insert(di);
        }
        if (!llvm::isGuaranteedNotToBeUndef(leaves[j], nullptr, I, &DT)) {
          erased_maybe_undef = true;
        }
        for (StratifiedNode& nd : nodes) {
          if (nd.op != StratifiedOp::Leaf) continue;
          if (nd.aux == j) {
            nd.aux = i;
            nd.inv = !nd.inv;
          } else if (nd.aux > j) {
            --nd.aux;
          }
        }
        leaves.erase(leaves.begin() + j);
      }
    }
    if (leaves.size() > kMaxLeaves) return nullptr;

    // Exact Kahn-BFS dead-instruction count and escaping-internal detection.
    llvm::SmallDenseMap<const llvm::Instruction*, unsigned, 32> rem_uses;
    for (const llvm::Instruction* inst : cone_insts)
      rem_uses[inst] = inst->getNumUses();
    for (const llvm::Instruction* inst : dropped_alias_insts)
      rem_uses[inst] = inst->getNumUses();
    llvm::SmallPtrSet<const llvm::Instruction*, 32> dead = {I};
    llvm::SmallVector<const llvm::Instruction*, 32> q = {I};
    for (size_t qi = 0; qi < q.size(); ++qi) {
      for (const llvm::Use& u : q[qi]->operands()) {
        if (auto* oi = llvm::dyn_cast<llvm::Instruction>(u.get())) {
          if (auto it = rem_uses.find(oi); it != rem_uses.end() && it->second > 0 && --it->second == 0) {
            if (dead.insert(oi).second) q.push_back(oi);
          }
        }
      }
    }
    const unsigned dead_if_replaced = static_cast<unsigned>(dead.size());
    bool has_escaping = std::any_of(cone_insts.begin(), cone_insts.end(),
                                    [&](const llvm::Instruction* inst) { return !dead.contains(inst); });
    // An `Argument` leaf passed `undef` evaluates independently at each use. If `I` reaches
    // an operand `lv` through an exclusive, single-use bijective chain (`add`/`sub`/`xor` in `dead`)
    // with `op0 != op1`, then `I` ranges over all 2^bw values independently of escaping nodes.
    auto has_exclusive_bijective_arg_read = [&](llvm::Value* lv) -> bool {
      if (!llvm::isa<llvm::Argument>(lv)) return false;
      llvm::SmallVector<const llvm::BinaryOperator*, 8> st;
      st.push_back(root_bo);
      llvm::SmallPtrSet<const llvm::Instruction*, 16> seen;
      while (!st.empty()) {
        const llvm::BinaryOperator* cur = st.pop_back_val();
        if (!seen.insert(cur).second) continue;
        const unsigned opc = cur->getOpcode();
        if (opc != llvm::Instruction::Add && opc != llvm::Instruction::Sub && opc != llvm::Instruction::Xor) continue;
        llvm::Value *o0 = cur->getOperand(0), *o1 = cur->getOperand(1);
        if (o0 != o1 && (o0 == lv || o1 == lv)) return true;
        for (llvm::Value* op : {o0, o1}) {
          auto* child = llvm::dyn_cast<llvm::BinaryOperator>(op);
          if (child && child != I && child->getParent() == I->getParent() && dead.contains(child) &&
              child->hasOneUse()) {
            st.push_back(child);
          }
        }
      }
      return false;
    };
    if (has_escaping && (erased_maybe_undef || std::any_of(leaves.begin(), leaves.end(), [&](llvm::Value* lv) {
                           return !llvm::isa<llvm::ConstantInt>(lv) &&
                                  !llvm::isGuaranteedNotToBeUndef(lv, nullptr, I, &DT) &&
                                  !has_exclusive_bijective_arg_read(lv);
                         }))) {
      if (out_peel) {
        for (const llvm::Instruction* inst : cone_insts) {
          if (inst != I && !dead.contains(inst)) out_peel->push_back(inst);
        }
      }
      return nullptr;
    }

    // Exact 2^n APInt evaluation on `{0, 1}^n` + n-step Möbius transform.
    const unsigned n = static_cast<unsigned>(leaves.size()), num_corners = 1u << n;
    std::array<llvm::APInt, 16> f, c;
    llvm::SmallVector<llvm::APInt, 32> vals(nodes.size(), llvm::APInt::getZero(bw));
    for (unsigned mask = 0; mask < num_corners; ++mask) {
      for (size_t ni = 0; ni < nodes.size(); ++ni) {
        const StratifiedNode& nd = nodes[ni];
        switch (nd.op) {
          case StratifiedOp::Leaf:
            vals[ni] = llvm::APInt(bw, (mask >> nd.aux) & 1u);
            if (nd.inv) vals[ni].flipAllBits();
            break;
          case StratifiedOp::Const:
            vals[ni] = nd.cval;
            break;
          case StratifiedOp::Not:
            vals[ni] = ~vals[nd.lhs];
            break;
          case StratifiedOp::And:
            vals[ni] = vals[nd.lhs] & vals[nd.rhs];
            break;
          case StratifiedOp::Or:
            vals[ni] = vals[nd.lhs] | vals[nd.rhs];
            break;
          case StratifiedOp::Xor:
            vals[ni] = vals[nd.lhs] ^ vals[nd.rhs];
            break;
          case StratifiedOp::Add:
            vals[ni] = vals[nd.lhs] + vals[nd.rhs];
            break;
          case StratifiedOp::Sub:
            vals[ni] = vals[nd.lhs] - vals[nd.rhs];
            break;
          case StratifiedOp::MulConst:
            vals[ni] = vals[nd.lhs] * nd.cval;
            break;
          case StratifiedOp::ShlConst:
            vals[ni] = vals[nd.lhs].shl(nd.aux);
            break;
          case StratifiedOp::ShiftedConst:
            return nullptr;
        }
      }
      f[mask] = c[mask] = vals[root_id];
    }
    for (unsigned bit = 0; bit < n; ++bit) {
      for (unsigned m = 0; m < num_corners; ++m) {
        if (m & (1u << bit)) c[m] -= c[m ^ (1u << bit)];
      }
    }

    unsigned nz_ho = 0, ho_mask = 0;
    for (unsigned m = 0; m < num_corners; ++m) {
      if (std::popcount(m) >= 2 && !c[m].isZero()) {
        ++nz_ho;
        ho_mask = m;
      }
    }
    auto build_lin = [&](unsigned skip, llvm::APInt base_c,
                         llvm::SmallVector<std::pair<llvm::Value*, llvm::APInt>, 5>& out_t, llvm::APInt& out_c) {
      out_t.clear();
      out_c = std::move(base_c);
      for (unsigned i = 0; i < n; ++i) {
        if ((skip & (1u << i)) || c[1u << i].isZero()) continue;
        if (auto* k = llvm::dyn_cast<llvm::ConstantInt>(leaves[i])) out_c += c[1u << i] * k->getValue();
        else out_t.emplace_back(leaves[i], c[1u << i]);
      }
    };
    auto bare_ok = [&](const llvm::SmallVectorImpl<std::pair<llvm::Value*, llvm::APInt>>& t, const llvm::APInt& k) {
      if (t.size() == 1 && t[0].second.isOne() && k.isZero() &&
          !llvm::isGuaranteedNotToBeUndef(t[0].first, nullptr, I, &DT)) {
        if (!I->hasOneUse()) return false;
        auto* ui = llvm::dyn_cast<llvm::Instruction>(*I->user_begin());
        if (!ui || ui->getParent() != I->getParent() || llvm::isa<llvm::PHINode>(ui)) return false;
      }
      return true;
    };

    // Family 1: Pure Affine `c_0 + sum(c_i * x_i)`.
    if (nz_ho == 0) {
      llvm::SmallVector<std::pair<llvm::Value*, llvm::APInt>, 5> terms;
      llvm::APInt k;
      build_lin(0, c[0], terms, k);
      unsigned ops = 0;
      emit_or_count_affine(terms, k, ity, nullptr, ops);
      if (ops >= dead_if_replaced || (ops == 0 && !bare_ok(terms, k))) return nullptr;
      return emit_or_count_affine(terms, k, ity, &B, ops);
    }

    // Family 2: Single 2-variable Boolean op `a * B(L_i, L_j) + r_i * L_i + r_j * L_j + d` plus
    // optional linear terms in other leaves. Any non-constant `L_i`/`L_j` duplicated into a non-zero
    // linear residual is wrapped in `freeze` unless already `isGuaranteedNotToBeUndef`.
    if (nz_ho == 1 && std::popcount(ho_mask) == 2) {
      unsigned i = static_cast<unsigned>(std::countr_zero(ho_mask));
      unsigned j = static_cast<unsigned>(std::countr_zero(ho_mask ^ (1u << i)));
      const llvm::APInt &ci = c[1u << i], &cj = c[1u << j], &cij = c[ho_mask];
      struct Bool2Cand {
        unsigned tt4;
        llvm::APInt a, ri, rj;
      };
      llvm::SmallVector<Bool2Cand, 6> cands;
      cands.push_back({0b1000, cij, ci, cj});               // x & y
      cands.push_back({0b1110, -cij, ci + cij, cj + cij});  // x | y
      cands.push_back({0b0010, -cij, ci + cij, cj});        // x & ~y
      cands.push_back({0b0100, -cij, ci, cj + cij});        // ~x & y
      if (cij.getLoBits(1).isZero()) {
        llvm::APInt a0 = (-cij).lshr(1);
        llvm::APInt a1 = a0 ^ llvm::APInt::getSignMask(bw);
        cands.push_back({0b0110, a0, ci - a0, cj - a0});  // x ^ y (root 1)
        cands.push_back({0b0110, a1, ci - a1, cj - a1});  // x ^ y (root 2)
      }

      const bool ci_const = llvm::isa<llvm::ConstantInt>(leaves[i]);
      const bool cj_const = llvm::isa<llvm::ConstantInt>(leaves[j]);
      const bool both_c = ci_const && cj_const;
      const bool i_nu = ci_const || llvm::isGuaranteedNotToBeUndef(leaves[i], nullptr, I, &DT);
      const bool j_nu = cj_const || llvm::isGuaranteedNotToBeUndef(leaves[j], nullptr, I, &DT);

      unsigned best_ops = dead_if_replaced, best_tt4 = 0;
      bool found_best = false, best_frz_i = false, best_frz_j = false;
      llvm::APInt best_a = llvm::APInt::getZero(bw), best_d = llvm::APInt::getZero(bw);
      llvm::APInt best_ri = llvm::APInt::getZero(bw), best_rj = llvm::APInt::getZero(bw);

      for (const Bool2Cand& cand : cands) {
        const bool need_frz_i = !both_c && !cand.ri.isZero() && !i_nu;
        const bool need_frz_j = !both_c && !cand.rj.isZero() && !j_nu;
        const unsigned frz_ops = (need_frz_i ? 1u : 0u) + (need_frz_j ? 1u : 0u);
        for (int pol = 0; pol < 2; ++pol) {
          const unsigned tt4 = pol == 0 ? cand.tt4 : (0xFu ^ cand.tt4);
          const llvm::APInt a = pol == 0 ? cand.a : -cand.a;
          const llvm::APInt d = pol == 0 ? c[0] : (c[0] - cand.a);
          unsigned b_ops = 0, a_ops = 0;
          llvm::APInt fb = llvm::APInt::getZero(bw);
          emit_or_count_bool2(leaves[i], leaves[j], tt4, ity, nullptr, b_ops, &fb);
          llvm::SmallVector<std::pair<llvm::Value*, llvm::APInt>, 5> terms;
          llvm::APInt k;
          build_lin(ho_mask, d, terms, k);
          if (!cand.ri.isZero()) {
            if (auto* kc = llvm::dyn_cast<llvm::ConstantInt>(leaves[i])) k += cand.ri * kc->getValue();
            else terms.emplace_back(leaves[i], cand.ri);
          }
          if (!cand.rj.isZero()) {
            if (auto* kc = llvm::dyn_cast<llvm::ConstantInt>(leaves[j])) k += cand.rj * kc->getValue();
            else terms.emplace_back(leaves[j], cand.rj);
          }
          if (both_c) k += a * fb;
          else terms.emplace_back(I, a);
          emit_or_count_affine(terms, k, ity, nullptr, a_ops);
          const unsigned tot = b_ops + a_ops + frz_ops;
          if (tot < best_ops && (tot > 0 || bare_ok(terms, k))) {
            best_ops = tot;
            found_best = true;
            best_tt4 = tt4;
            best_a = a;
            best_d = d;
            best_ri = cand.ri;
            best_rj = cand.rj;
            best_frz_i = need_frz_i;
            best_frz_j = need_frz_j;
          }
        }
      }
      if (found_best) {
        llvm::Value* vi = best_frz_i ? B.CreateFreeze(leaves[i]) : leaves[i];
        llvm::Value* vj = best_frz_j ? B.CreateFreeze(leaves[j]) : leaves[j];
        if ((best_frz_i || best_frz_j) && out_created_freeze) *out_created_freeze = true;
        unsigned b_ops = 0, a_ops = 0;
        llvm::APInt fb = llvm::APInt::getZero(bw);
        llvm::Value* bv = emit_or_count_bool2(vi, vj, best_tt4, ity, &B, b_ops, &fb);
        llvm::SmallVector<std::pair<llvm::Value*, llvm::APInt>, 5> terms;
        llvm::APInt k;
        build_lin(ho_mask, best_d, terms, k);
        if (!best_ri.isZero()) {
          if (auto* kc = llvm::dyn_cast<llvm::ConstantInt>(vi)) k += best_ri * kc->getValue();
          else terms.emplace_back(vi, best_ri);
        }
        if (!best_rj.isZero()) {
          if (auto* kc = llvm::dyn_cast<llvm::ConstantInt>(vj)) k += best_rj * kc->getValue();
          else terms.emplace_back(vj, best_rj);
        }
        if (both_c) k += best_a * fb;
        else terms.emplace_back(bv, best_a);
        return emit_or_count_affine(terms, k, ity, &B, a_ops);
      }
    }

    // Family 3: General 2-valued single-term Boolean over 3..4 support variables (`a * (AND/OR/XOR) + d`).
    const llvm::APInt& y0 = f[0];
    llvm::APInt y1 = llvm::APInt::getZero(bw);
    bool have_y1 = false, two_img = true;
    for (unsigned m = 1; m < num_corners; ++m) {
      if (f[m] == y0) continue;
      if (!have_y1) {
        y1 = f[m];
        have_y1 = true;
      } else if (f[m] != y1) {
        two_img = false;
        break;
      }
    }
    if (two_img && have_y1) {
      llvm::SmallVector<unsigned, 4> sup;
      for (unsigned k = 0; k < n; ++k) {
        for (unsigned m = 0; m < num_corners; ++m) {
          if (!(m & (1u << k)) && f[m] != f[m | (1u << k)]) {
            sup.push_back(k);
            break;
          }
        }
      }
      if (sup.size() >= 3) {
        const unsigned s = static_cast<unsigned>(sup.size()), sc = 1u << s;
        uint32_t tt = 0, tt_xor = 0;
        for (unsigned sm = 0; sm < sc; ++sm) {
          unsigned fm = 0;
          for (unsigned b = 0; b < s; ++b) {
            if (sm & (1u << b)) fm |= (1u << sup[b]);
          }
          if (f[fm] == y1) tt |= (1u << sm);
          if (std::popcount(sm) & 1) tt_xor |= (1u << sm);
        }
        unsigned b_opc = 0;
        if (tt == (1u << (sc - 1))) {
          b_opc = llvm::Instruction::And;
        } else if (tt == (((1u << sc) - 1u) ^ 1u)) {
          b_opc = llvm::Instruction::Or;
        } else if (tt == tt_xor) {
          b_opc = llvm::Instruction::Xor;
        }
        if (b_opc != 0) {
          llvm::SmallVector<std::pair<llvm::Value*, llvm::APInt>, 5> terms = {{I, y1 - y0}};
          unsigned a_ops = 0;
          emit_or_count_affine(terms, y0, ity, nullptr, a_ops);
          if ((s - 1) + a_ops < dead_if_replaced) {
            llvm::Value* acc = leaves[sup[0]];
            for (unsigned b = 1; b < s; ++b) {
              acc = b_opc == llvm::Instruction::And
                        ? B.CreateAnd(acc, leaves[sup[b]])
                        : (b_opc == llvm::Instruction::Or ? B.CreateOr(acc, leaves[sup[b]])
                                                          : B.CreateXor(acc, leaves[sup[b]]));
            }
            terms[0].first = acc;
            return emit_or_count_affine(terms, y0, ity, &B, a_ops);
          }
        }
      }
    }
    return nullptr;
  };

  llvm::SmallPtrSet<const llvm::Instruction*, 8> peel_set;
  for (unsigned attempt = 0; attempt < 3; ++attempt) {
    llvm::SmallVector<const llvm::Instruction*, 8> to_peel;
    if (auto* r = run_attempt(peel_set, attempt < 2 ? &to_peel : nullptr)) return r;
    bool added = false;
    for (const llvm::Instruction* inst : to_peel) {
      if (peel_set.insert(inst).second) added = true;
    }
    if (!added) break;
  }
  return nullptr;
}

}  // namespace karyo::passes::mba_detail
