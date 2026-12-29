#include "cone_eval.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

// x86's signed conditions (`jl`, `jge`, `jle`, `jg`, `setl`, `cmovl`, ...) test SF xor OF. Lifted, that is an `i1`
// xor (or `icmp ne i1` / `icmp eq i1`) of the sign bit and the overflow bit, computed apart. InstCombine leaves such
// a xor alone, so the compare it stands for is hidden from later passes (jump threading cannot follow a known value
// through it). This pass rewrites the xor as one compare where that is proven, in two shapes:
//
// A. Both sides are predicates of one value `x` with constant offsets: `icmp P (x + c), k` (either operand order), or
//    the overflow bit of `{s,u}{add,sub}.with.overflow` of `x + c` and a constant (either order). `x + c` is a chain
//    of `add`/`sub` of constants or the first result of those intrinsics with a constant. As `x` runs over its
//    range, each side can change value only at a few points that follow from `c` and `k` (listed in
//    `add_change_points`), and the `nsw`/`nuw` poison of a chain value only where that value wraps. Between two
//    consecutive points nothing changes, so evaluating the xor at every point (the shared cone evaluator, on the
//    instructions themselves) gives it exactly, as intervals; poison intervals may take any value. When the defined
//    intervals give one value, the xor is that constant; when they give two runs, it is `icmp slt v, t` or
//    `icmp sgt v, t - 1`, with `v` the root or one of the two values `x + c` the sides name (a loop's `cmp i + 1, n`
//    is one threshold on `i + 1`, not on `i`). Anything else is left alone.
//
// B. `xor (icmp slt (sub a, b), 0), (extractvalue (ssub.with.overflow a, b), 1)` is `icmp slt a, b` for any `a`
//    and `b` (the sign test may be any form of "sign bit set", or of "clear", which gives `icmp sge a, b`; the
//    difference may also be the intrinsic's first result). For width `n` and the exact difference `t = a - b`:
//    - `t` in range: the overflow bit is 0 and the n-bit difference has the sign of `t`: the xor is `a <s b`;
//    - `t > MAX`: `2^(n-1) <= t <= 2^n - 1`, so the n-bit difference `t - 2^n` is negative while `a >s b`: 1 xor 1 = 0;
//    - `t < MIN`: `-2^n + 1 <= t < -2^(n-1)`, so the n-bit difference `t + 2^n` is `>= 0` while `a <s b`: 0 xor 1 = 1.
//    Where `sub` carries `nsw` and the difference overflows, the original is poison and any value refines it.
//
// C. Trivial overflow intrinsics: `{uadd,sadd}.with.overflow(x, ~x) -> {-1, false}` and
//    `{usub,ssub}.with.overflow(x, x) -> {0, false}` for any scalar integer width.

namespace karyo {

namespace {

constexpr unsigned kMaxChain = 16;

bool is_add_sub_overflow(const llvm::IntrinsicInst* ii) {
  if (!ii) return false;
  switch (ii->getIntrinsicID()) {
    case llvm::Intrinsic::sadd_with_overflow:
    case llvm::Intrinsic::uadd_with_overflow:
    case llvm::Intrinsic::ssub_with_overflow:
    case llvm::Intrinsic::usub_with_overflow:
      return true;
    default:
      return false;
  }
}

bool is_sub_overflow(const llvm::IntrinsicInst* ii) {
  return ii && (ii->getIntrinsicID() == llvm::Intrinsic::ssub_with_overflow ||
                ii->getIntrinsicID() == llvm::Intrinsic::usub_with_overflow);
}

/// The extracted aggregate of `ev` as an add/sub-with-overflow intrinsic when `ev` takes field `field` of it.
const llvm::IntrinsicInst* overflow_field_of(const llvm::Value* v, unsigned field) {
  const auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(v);
  if (!ev || ev->getNumIndices() != 1 || ev->getIndices()[0] != field) return nullptr;
  const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
  return is_add_sub_overflow(ii) ? ii : nullptr;
}

/// `v` as `inner + delta` (mod 2^n) when `v` adds or subtracts a constant.
std::optional<std::pair<llvm::Value*, llvm::APInt>> const_step(llvm::Value* v) {
  auto split = [](llvm::Value* a, llvm::Value* b, bool sub) -> std::optional<std::pair<llvm::Value*, llvm::APInt>> {
    auto* ca = llvm::dyn_cast<llvm::ConstantInt>(a);
    auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b);
    if (cb && !ca) return std::make_pair(a, sub ? -cb->getValue() : cb->getValue());
    if (ca && !cb && !sub) return std::make_pair(b, ca->getValue());
    return std::nullopt;
  };
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bo->getOpcode() == llvm::Instruction::Add) return split(bo->getOperand(0), bo->getOperand(1), false);
    if (bo->getOpcode() == llvm::Instruction::Sub) return split(bo->getOperand(0), bo->getOperand(1), true);
    return std::nullopt;
  }
  if (const auto* ii = overflow_field_of(v, 0)) {
    return split(ii->getArgOperand(0), ii->getArgOperand(1), is_sub_overflow(ii));
  }
  return std::nullopt;
}

/// `v` as `root + offset`: the offsets of every value on the way, from the root's (0) to `v`'s own (last).
struct Linear {
  llvm::Value* root = nullptr;
  llvm::SmallVector<llvm::APInt, 8> offsets;
};

std::optional<Linear> linear_of(llvm::Value* v) {
  if (!v->getType()->isIntegerTy() || v->getType()->getIntegerBitWidth() < 2) return std::nullopt;
  llvm::SmallVector<llvm::APInt, 8> deltas;
  llvm::Value* cur = v;
  for (unsigned i = 0; i < kMaxChain; ++i) {
    auto st = const_step(cur);
    if (!st) break;
    deltas.push_back(st->second);
    cur = st->first;
  }
  if (const_step(cur) || llvm::isa<llvm::Constant>(cur)) return std::nullopt;
  Linear lin;
  lin.root = cur;
  llvm::APInt acc(v->getType()->getIntegerBitWidth(), 0);
  lin.offsets.push_back(acc);
  for (auto it = deltas.rbegin(); it != deltas.rend(); ++it) {
    acc += *it;
    lin.offsets.push_back(acc);
  }
  return lin;
}

/// One side of the xor: an `i1` that depends on `y = root + offset` and the constant `k` only.
struct Atom {
  llvm::Value* y = nullptr;
  llvm::APInt k;
  Linear lin;
};

std::optional<Atom> match_atom(llvm::Value* v) {
  llvm::Value* a = nullptr;
  llvm::Value* b = nullptr;
  if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
    a = ic->getOperand(0);
    b = ic->getOperand(1);
  } else if (const auto* ii = overflow_field_of(v, 1)) {
    a = ii->getArgOperand(0);
    b = ii->getArgOperand(1);
  } else {
    return std::nullopt;
  }
  auto* ca = llvm::dyn_cast<llvm::ConstantInt>(a);
  auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b);
  if ((ca != nullptr) == (cb != nullptr)) return std::nullopt;
  Atom atom;
  atom.y = ca ? b : a;
  atom.k = (ca ? ca : cb)->getValue();
  auto lin = linear_of(atom.y);
  if (!lin) return std::nullopt;
  atom.lin = std::move(*lin);
  return atom;
}

/// Every root value at which `atom` can change value or a value of its chain can wrap (a superset). With `y` the
/// atom's value, `MIN` the signed minimum and all arithmetic mod 2^n:
/// - `icmp P y, k`: at `y = k` and `y = k + 1`;
/// - `sadd.ov(y, k)`: at `y = MIN - k` (`y + k` leaves the signed range above or below there);
/// - `uadd.ov(y, k)`: at `y = -k`;
/// - `ssub.ov(y, k)`: at `y = MIN + k`; `ssub.ov(k, y)`: at `y = k + MIN + 1`;
/// - `usub.ov(y, k)`: at `y = k`; `usub.ov(k, y)`: at `y = k + 1`;
/// - every value `root + c` of the chain (the root and `y` included) wraps at `MIN` (signed) and `0` (unsigned).
void add_change_points(const Atom& atom, std::vector<llvm::APInt>& xs) {
  const unsigned n = atom.k.getBitWidth();
  const llvm::APInt min = llvm::APInt::getSignedMinValue(n);
  const llvm::APInt one(n, 1);
  const llvm::APInt& k = atom.k;
  const llvm::APInt& cy = atom.lin.offsets.back();
  for (const llvm::APInt& y : {k, k + one, -k, min - k, min + k, min + k + one}) {
    xs.push_back(y - cy);
  }
  for (const llvm::APInt& c : atom.lin.offsets) {
    xs.push_back(min - c);
    xs.push_back(-c);
  }
}

bool is_flag_xor(const llvm::Instruction& I) {
  if (!I.getType()->isIntegerTy(1)) return false;
  if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) return bo->getOpcode() == llvm::Instruction::Xor;
  if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
    return ic->isEquality() && ic->getOperand(0)->getType()->isIntegerTy(1);
  }
  return false;
}

/// Shape A: the replacement for `I`, or `nullptr`.
llvm::Value* fold_constant_offsets(llvm::Instruction& I) {
  auto a1 = match_atom(I.getOperand(0));
  auto a2 = match_atom(I.getOperand(1));
  if (!a1 || !a2 || a1->lin.root != a2->lin.root || a1->k.getBitWidth() != a2->k.getBitWidth()) return nullptr;
  llvm::Value* root = a1->lin.root;
  const unsigned n = a1->k.getBitWidth();
  const llvm::APInt min = llvm::APInt::getSignedMinValue(n);
  std::vector<llvm::APInt> xs{min};
  add_change_points(*a1, xs);
  add_change_points(*a2, xs);

  struct Candidate {
    llvm::Value* v;
    llvm::APInt c;
  };
  llvm::SmallVector<Candidate, 3> cands{{root, llvm::APInt(n, 0)}};
  auto push_cand = [&](llvm::Value* v, const llvm::APInt& c) {
    for (const Candidate& e : cands) {
      if (e.v == v) return;
    }
    cands.push_back({v, c});
  };
  push_cand(a1->y, a1->lin.offsets.back());
  push_cand(a2->y, a2->lin.offsets.back());
  for (const Candidate& cand : cands) {
    std::vector<llvm::APInt> vs{min};
    for (const llvm::APInt& x : xs)
      vs.push_back(x + cand.c);
    std::sort(vs.begin(), vs.end(), [](const llvm::APInt& l, const llvm::APInt& r) { return l.slt(r); });
    vs.erase(std::unique(vs.begin(), vs.end()), vs.end());

    // the runs of equal value over the defined intervals, in signed order of v; a point where the xor is poison may
    // take either value, and one the evaluator cannot decide stops the fold
    llvm::SmallVector<std::pair<llvm::APInt, bool>, 4> runs;
    for (const llvm::APInt& v : vs) {
      bool may_be_poison = false;
      bool poison = false;
      auto e = passes::try_eval_under_const(&I, root, v - cand.c, &may_be_poison, &poison);
      if (poison) continue;
      if (!e || may_be_poison) return nullptr;
      const bool val = !e->isZero();
      if (runs.empty() || runs.back().second != val) runs.emplace_back(v, val);
      if (runs.size() > 2) break;
    }
    if (runs.empty()) return nullptr;
    if (runs.size() == 1) return llvm::ConstantInt::getBool(I.getContext(), runs[0].second);
    if (runs.size() == 2) {
      // `v >=s t` is written `v >s t - 1`, as InstCombine writes it (t is above MIN: a run lies below it)
      llvm::IRBuilder<> b(&I);
      if (runs[0].second) {
        return b.CreateICmpSLT(cand.v, llvm::ConstantInt::get(cand.v->getType(), runs[1].first));
      }
      return b.CreateICmpSGT(cand.v, llvm::ConstantInt::get(cand.v->getType(), runs[1].first - 1));
    }
  }
  return nullptr;
}

/// For `icmp P d, k` (the constant on either side): whether it tests the sign bit of `d` set (true) or clear (false).
std::optional<bool> sign_test(const llvm::ICmpInst* ic, const llvm::Value*& d) {
  llvm::CmpInst::Predicate p = ic->getPredicate();
  const llvm::Value* a = ic->getOperand(0);
  const auto* k = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1));
  if (!k) {
    k = llvm::dyn_cast<llvm::ConstantInt>(a);
    a = ic->getOperand(1);
    p = llvm::CmpInst::getSwappedPredicate(p);
  }
  if (!k || llvm::isa<llvm::Constant>(a)) return std::nullopt;
  bool if_signed = false;
  if (!llvm::isSignBitCheck(p, k->getValue(), if_signed)) return std::nullopt;
  d = a;
  return if_signed;
}

/// Shape B: the replacement for `I`, or `nullptr`.
llvm::Value* fold_sign_overflow(llvm::Instruction& I) {
  for (unsigned s = 0; s < 2; ++s) {
    const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(I.getOperand(s));
    const auto* ov = overflow_field_of(I.getOperand(1 - s), 1);
    if (!ic || !ov || ov->getIntrinsicID() != llvm::Intrinsic::ssub_with_overflow) continue;
    const llvm::Value* d = nullptr;
    auto negative = sign_test(ic, d);
    if (!negative) continue;
    llvm::Value* a = ov->getArgOperand(0);
    llvm::Value* b = ov->getArgOperand(1);
    bool same = false;
    if (const auto* sub = llvm::dyn_cast<llvm::BinaryOperator>(d); sub && sub->getOpcode() == llvm::Instruction::Sub) {
      same = sub->getOperand(0) == a && sub->getOperand(1) == b;
    } else if (overflow_field_of(d, 0) == ov) {
      same = true;
    }
    if (!same) continue;
    // xor (and icmp ne) is `a <s b` for a test of "sign set", `a >=s b` for "sign clear"; icmp eq inverts it
    bool lt = *negative;
    if (const auto* eq = llvm::dyn_cast<llvm::ICmpInst>(&I); eq && eq->getPredicate() == llvm::CmpInst::ICMP_EQ) {
      lt = !lt;
    }
    llvm::IRBuilder<> bld(&I);
    return bld.CreateICmp(lt ? llvm::CmpInst::ICMP_SLT : llvm::CmpInst::ICMP_SGE, a, b);
  }
  return nullptr;
}

/// Fold `{uadd,sadd}.with.overflow(x, ~x)` to `{-1, false}` and `{usub,ssub}.with.overflow(x, x)` to `{0, false}`.
/// Both hold for all integer widths and refine `undef`/`poison` soundly.
llvm::ConstantStruct* fold_trivial_overflow_intrinsic(const llvm::IntrinsicInst& ii) {
  auto* sty = llvm::dyn_cast<llvm::StructType>(ii.getType());
  if (!sty || sty->getNumElements() != 2 || !sty->getElementType(0)->isIntegerTy() ||
      !sty->getElementType(1)->isIntegerTy(1)) {
    return nullptr;
  }
  llvm::Value* a = ii.getArgOperand(0);
  llvm::Value* b = ii.getArgOperand(1);
  auto is_bitwise_not_of = [](const llvm::Value* cand, const llvm::Value* x) -> bool {
    const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cand);
    if (!bo || bo->getOpcode() != llvm::Instruction::Xor) return false;
    auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
    auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
    return (c1 && c1->isAllOnesValue() && bo->getOperand(0) == x) ||
           (c0 && c0->isAllOnesValue() && bo->getOperand(1) == x);
  };
  llvm::Constant* elem0 = nullptr;
  switch (ii.getIntrinsicID()) {
    case llvm::Intrinsic::uadd_with_overflow:
    case llvm::Intrinsic::sadd_with_overflow:
      if (is_bitwise_not_of(a, b) || is_bitwise_not_of(b, a)) {
        elem0 = llvm::ConstantInt::getAllOnesValue(sty->getElementType(0));
      }
      break;
    case llvm::Intrinsic::usub_with_overflow:
    case llvm::Intrinsic::ssub_with_overflow:
      if (a == b) {
        elem0 = llvm::ConstantInt::getNullValue(sty->getElementType(0));
      }
      break;
    default:
      break;
  }
  if (!elem0) return nullptr;
  return llvm::cast<llvm::ConstantStruct>(
      llvm::ConstantStruct::get(sty, {elem0, llvm::ConstantInt::getFalse(ii.getContext())}));
}

}  // namespace

namespace passes {

uint32_t fold_flag_compares(llvm::Module& mod) {
  uint32_t folded = 0;
  const unsigned va_md_kind = mod.getContext().getMDKindID(intrinsics::kMdVa);
  for (llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;
    std::vector<llvm::IntrinsicInst*> ov_work;
    for (llvm::Instruction& I : llvm::instructions(F)) {
      if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I); is_add_sub_overflow(ii)) {
        ov_work.push_back(ii);
      }
    }
    for (llvm::IntrinsicInst* ii : ov_work) {
      llvm::ConstantStruct* cs = fold_trivial_overflow_intrinsic(*ii);
      if (!cs) continue;
      llvm::SmallVector<llvm::ExtractValueInst*, 4> evs;
      for (llvm::User* u : ii->users()) {
        if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(u); ev && ev->getNumIndices() == 1) {
          evs.push_back(ev);
        }
      }
      for (llvm::ExtractValueInst* ev : evs) {
        const unsigned idx = ev->getIndices()[0];
        if (idx < 2) {
          ev->replaceAllUsesWith(cs->getAggregateElement(idx));
          ev->eraseFromParent();
        }
      }
      ii->replaceAllUsesWith(cs);
      ii->eraseFromParent();
      ++folded;
    }

    std::vector<llvm::Instruction*> work;
    for (llvm::Instruction& I : llvm::instructions(F)) {
      if (is_flag_xor(I)) work.push_back(&I);
    }
    for (llvm::Instruction* I : work) {
      llvm::Value* nv = fold_sign_overflow(*I);
      if (!nv) nv = fold_constant_offsets(*I);
      if (!nv) continue;
      if (auto* ni = llvm::dyn_cast<llvm::Instruction>(nv)) {
        ni->takeName(I);
        if (llvm::MDNode* va_md = I->getMetadata(va_md_kind)) ni->setMetadata(va_md_kind, va_md);
      }
      I->replaceAllUsesWith(nv);
      I->eraseFromParent();
      ++folded;
    }
  }
  return folded;
}

}  // namespace passes

}  // namespace karyo
