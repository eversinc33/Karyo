#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/KnownBits.h>

#include <cstdint>
#include <deque>
#include <optional>
#include <queue>
#include <vector>

namespace karyo {

namespace {

constexpr uint8_t kFiniteSetMax = 8;

struct FiniteSet {
  enum Kind : uint8_t { Bot = 0, Set = 1, Top = 2 } kind = Bot;
  uint8_t count = 0;
  llvm::APInt vals[kFiniteSetMax];

  FiniteSet() = default;

  static FiniteSet make_top() {
    FiniteSet s;
    s.kind = Top;
    return s;
  }

  static FiniteSet make_const(llvm::APInt v) {
    FiniteSet s;
    s.kind = Set;
    s.count = 1;
    s.vals[0] = std::move(v);
    return s;
  }

  bool insert(const llvm::APInt& v) {
    if (kind == Top) return false;
    for (uint8_t i = 0; i < count; ++i) {
      if (vals[i].getBitWidth() == v.getBitWidth() && vals[i] == v) return false;
    }
    if (count == kFiniteSetMax) {
      kind = Top;
      count = 0;
      return true;
    }
    vals[count++] = v;
    kind = Set;
    return true;
  }

  bool join(const FiniteSet& o) {
    if (o.kind == Bot) return false;
    if (kind == Top) return false;
    if (o.kind == Top) {
      kind = Top;
      count = 0;
      return true;
    }
    bool ch = false;
    for (uint8_t i = 0; i < o.count; ++i) {
      ch |= insert(o.vals[i]);
    }
    return ch;
  }
};

/// Monotone product lattice combining:
/// - `fset`: exact finite set of up to `kFiniteSetMax` constants (or `Bot` / `Top`),
/// - `kb`: unbounded-depth `llvm::KnownBits` (`kb_init == false` iff `fset.kind == Bot`),
/// - `may_be_undef_or_poison`: tracked strictly from LLVM undef/poison rules (decoupled from
///   `fset` cardinality overflow so provably non-poison `FreezeInst`s can be soundly eliminated).
struct DomainVal {
  FiniteSet fset;
  llvm::KnownBits kb;
  bool kb_init = false;
  bool may_be_undef_or_poison = false;

  bool is_bot() const { return !kb_init; }

  static DomainVal make_bot(unsigned bw, bool poison = false) {
    DomainVal d;
    d.kb = llvm::KnownBits(bw);
    d.kb_init = false;
    d.may_be_undef_or_poison = poison;
    return d;
  }

  static DomainVal make_top(unsigned bw, bool poison = true) {
    DomainVal d;
    d.fset = FiniteSet::make_top();
    d.kb = llvm::KnownBits(bw);
    d.kb_init = true;
    d.may_be_undef_or_poison = poison;
    return d;
  }

  static DomainVal make_const(llvm::APInt v, bool poison = false) {
    DomainVal d;
    d.kb = llvm::KnownBits::makeConstant(v);
    d.fset = FiniteSet::make_const(std::move(v));
    d.kb_init = true;
    d.may_be_undef_or_poison = poison;
    return d;
  }

  static DomainVal make_kb(llvm::KnownBits k, bool poison) {
    if (k.hasConflict()) k.resetAll();
    DomainVal d;
    d.kb_init = true;
    d.may_be_undef_or_poison = poison;
    if (k.isConstant()) {
      d.fset = FiniteSet::make_const(k.getConstant());
    } else {
      d.fset = FiniteSet::make_top();
    }
    d.kb = std::move(k);
    return d;
  }

  static DomainVal make_set_and_kb(FiniteSet fs, llvm::KnownBits k, bool poison) {
    if (k.hasConflict()) k.resetAll();
    DomainVal d;
    d.kb_init = true;
    d.may_be_undef_or_poison = poison;
    if (fs.kind == FiniteSet::Set && fs.count > 0) {
      llvm::KnownBits fkb = llvm::KnownBits::makeConstant(fs.vals[0]);
      for (uint8_t i = 1; i < fs.count; ++i) {
        fkb = fkb.intersectWith(llvm::KnownBits::makeConstant(fs.vals[i]));
      }
      llvm::KnownBits merged = k.unionWith(fkb);
      d.kb = merged.hasConflict() ? std::move(fkb) : std::move(merged);
      d.fset = std::move(fs);
    } else {
      if (k.isConstant()) {
        d.fset = FiniteSet::make_const(k.getConstant());
      } else {
        d.fset = FiniteSet::make_top();
      }
      d.kb = std::move(k);
    }
    return d;
  }

  std::optional<llvm::APInt> as_const() const {
    if (fset.kind == FiniteSet::Set && fset.count == 1) return fset.vals[0];
    if (kb_init && !kb.hasConflict() && kb.isConstant()) return kb.getConstant();
    return std::nullopt;
  }

  bool join(const DomainVal& o) {
    if (o.is_bot() && !o.may_be_undef_or_poison) return false;
    bool ch = false;
    if (!may_be_undef_or_poison && o.may_be_undef_or_poison) {
      may_be_undef_or_poison = true;
      ch = true;
    }
    if (o.is_bot()) return ch;
    ch |= fset.join(o.fset);
    if (!kb_init) {
      kb = o.kb;
      kb_init = true;
      ch = true;
    } else {
      llvm::KnownBits next_kb = kb.intersectWith(o.kb);
      if (next_kb != kb) {
        kb = std::move(next_kb);
        ch = true;
      }
    }
    return ch;
  }
};

bool is_tracked_int(llvm::Type* ty) {
  return ty && ty->isIntegerTy() && ty->getIntegerBitWidth() >= 1 && ty->getIntegerBitWidth() <= ir::kMaxFiniteEvalBits;
}

uint32_t fold_finite_set_constants(llvm::Function& F) {
  if (F.empty()) return 0;
  llvm::DenseSet<llvm::BasicBlock*> reachable;
  std::vector<llvm::BasicBlock*> order;
  {
    std::queue<llvm::BasicBlock*> q;
    q.push(&F.getEntryBlock());
    reachable.insert(&F.getEntryBlock());
    while (!q.empty()) {
      llvm::BasicBlock* bb = q.front();
      q.pop();
      order.push_back(bb);
      for (llvm::BasicBlock* succ : llvm::successors(bb)) {
        if (reachable.insert(succ).second) q.push(succ);
      }
    }
  }

  llvm::DenseMap<llvm::Instruction*, DomainVal> lat;
  std::deque<llvm::Instruction*> fwl;
  llvm::DenseSet<llvm::Instruction*> in_fwl;
  auto push_f = [&](llvm::Instruction* inst) {
    if (!inst || !reachable.contains(inst->getParent()) || !is_tracked_int(inst->getType())) return;
    if (in_fwl.insert(inst).second) fwl.push_back(inst);
  };

  for (llvm::BasicBlock* bb : order) {
    for (llvm::Instruction& I : *bb) {
      if (is_tracked_int(I.getType())) {
        lat[&I] = DomainVal::make_bot(I.getType()->getIntegerBitWidth());
        push_f(&I);
      }
    }
  }

  auto get_val = [&](llvm::Value* v) -> DomainVal {
    const unsigned bw = v->getType()->getIntegerBitWidth();
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      return DomainVal::make_const(ci->getValue(), /*poison=*/false);
    }
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      auto it = lat.find(inst);
      return (it != lat.end()) ? it->second : DomainVal::make_top(bw, /*poison=*/true);
    }
    return DomainVal::make_top(bw, !llvm::isGuaranteedNotToBeUndefOrPoison(v));
  };

  auto eval_inst = [&](llvm::Instruction* I) -> DomainVal {
    const unsigned bw = I->getType()->getIntegerBitWidth();
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(I)) {
      DomainVal out = DomainVal::make_bot(bw);
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        if (!reachable.contains(phi->getIncomingBlock(i))) continue;
        out.join(get_val(phi->getIncomingValue(i)));
        if (out.fset.kind == FiniteSet::Top && out.kb_init && out.kb.isUnknown() && out.may_be_undef_or_poison) {
          return out;
        }
      }
      return out;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(I)) {
      if (!is_tracked_int(sel->getCondition()->getType())) return DomainVal::make_top(bw, /*poison=*/true);
      DomainVal c = get_val(sel->getCondition());
      if (c.is_bot()) return DomainVal::make_bot(bw, c.may_be_undef_or_poison);
      if (auto c_val = c.as_const()) {
        DomainVal chosen = c_val->isOne() ? get_val(sel->getTrueValue()) : get_val(sel->getFalseValue());
        chosen.may_be_undef_or_poison = chosen.may_be_undef_or_poison || c.may_be_undef_or_poison;
        return chosen;
      }
      DomainVal out = DomainVal::make_bot(bw, c.may_be_undef_or_poison);
      out.join(get_val(sel->getTrueValue()));
      out.join(get_val(sel->getFalseValue()));
      return out;
    }
    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(I)) {
      DomainVal op = get_val(fr->getOperand(0));
      if (op.is_bot() && !op.may_be_undef_or_poison) return DomainVal::make_bot(bw, false);
      if (op.may_be_undef_or_poison) return DomainVal::make_top(bw, /*poison=*/false);
      op.may_be_undef_or_poison = false;
      return op;
    }
    if (auto* ci = llvm::dyn_cast<llvm::CastInst>(I)) {
      const unsigned opc = ci->getOpcode();
      if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc ||
           opc == llvm::Instruction::BitCast) &&
          is_tracked_int(ci->getOperand(0)->getType())) {
        DomainVal s = get_val(ci->getOperand(0));
        if (s.is_bot()) return DomainVal::make_bot(bw, s.may_be_undef_or_poison);
        bool poison = s.may_be_undef_or_poison;
        if (s.fset.kind == FiniteSet::Set && s.fset.count > 0) {
          FiniteSet out_fs;
          llvm::KnownBits exact_kb(bw);
          bool has_exact_kb = false;
          bool any_failed = false;
          for (uint8_t i = 0; i < s.fset.count; ++i) {
            auto res = ir::eval_cast_inst(*ci, s.fset.vals[i], bw);
            if (!res) {
              any_failed = true;
              continue;
            }
            out_fs.insert(*res);
            llvm::KnownBits rkb = llvm::KnownBits::makeConstant(*res);
            exact_kb = has_exact_kb ? exact_kb.intersectWith(rkb) : std::move(rkb);
            has_exact_kb = true;
          }
          if (!any_failed && has_exact_kb) {
            return DomainVal::make_set_and_kb(std::move(out_fs), std::move(exact_kb), poison);
          }
          if (!has_exact_kb) return DomainVal::make_top(bw, /*poison=*/true);
          poison = true;
        }
        bool cast_poison = false;
        auto kb = ir::eval_cast_known_bits(*ci, s.kb, bw, cast_poison);
        if (!kb) return DomainVal::make_top(bw, /*poison=*/true);
        return DomainVal::make_kb(std::move(*kb), poison || cast_poison);
      }
      return DomainVal::make_top(bw, !llvm::isGuaranteedNotToBeUndefOrPoison(I));
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
      DomainVal s0 = get_val(bo->getOperand(0));
      DomainVal s1 = get_val(bo->getOperand(1));
      if (s0.is_bot() || s1.is_bot()) {
        return DomainVal::make_bot(bw, s0.may_be_undef_or_poison || s1.may_be_undef_or_poison);
      }
      bool poison = s0.may_be_undef_or_poison || s1.may_be_undef_or_poison;
      if (s0.fset.kind == FiniteSet::Set && s1.fset.kind == FiniteSet::Set && s0.fset.count > 0 && s1.fset.count > 0 &&
          static_cast<unsigned>(s0.fset.count) * s1.fset.count <= 16) {
        FiniteSet out_fs;
        llvm::KnownBits exact_kb(bw);
        bool has_exact_kb = false;
        bool any_failed = false;
        for (uint8_t i = 0; i < s0.fset.count; ++i) {
          for (uint8_t j = 0; j < s1.fset.count; ++j) {
            auto res = ir::eval_binary_inst(*bo, s0.fset.vals[i], s1.fset.vals[j]);
            if (!res) {
              any_failed = true;
              continue;
            }
            out_fs.insert(*res);
            llvm::KnownBits rkb = llvm::KnownBits::makeConstant(*res);
            exact_kb = has_exact_kb ? exact_kb.intersectWith(rkb) : std::move(rkb);
            has_exact_kb = true;
          }
        }
        if (!any_failed && has_exact_kb) {
          return DomainVal::make_set_and_kb(std::move(out_fs), std::move(exact_kb), poison);
        }
        if (!has_exact_kb) return DomainVal::make_top(bw, /*poison=*/true);
        poison = true;
      }
      bool op_poison = false;
      llvm::KnownBits kb = ir::eval_binary_known_bits(*bo, s0.kb, s1.kb, op_poison);
      return DomainVal::make_kb(std::move(kb), poison || op_poison);
    }
    if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(I)) {
      if (!is_tracked_int(ic->getOperand(0)->getType())) {
        return DomainVal::make_top(1, !llvm::isGuaranteedNotToBeUndefOrPoison(I));
      }
      DomainVal s0 = get_val(ic->getOperand(0));
      DomainVal s1 = get_val(ic->getOperand(1));
      if (s0.is_bot() || s1.is_bot()) {
        return DomainVal::make_bot(1, s0.may_be_undef_or_poison || s1.may_be_undef_or_poison);
      }
      const bool poison = s0.may_be_undef_or_poison || s1.may_be_undef_or_poison;
      if (s0.fset.kind == FiniteSet::Set && s1.fset.kind == FiniteSet::Set && s0.fset.count > 0 && s1.fset.count > 0 &&
          static_cast<unsigned>(s0.fset.count) * s1.fset.count <= 16) {
        FiniteSet out_fs;
        llvm::KnownBits exact_kb(1);
        bool has_exact_kb = false;
        for (uint8_t i = 0; i < s0.fset.count; ++i) {
          for (uint8_t j = 0; j < s1.fset.count; ++j) {
            if (s0.fset.vals[i].getBitWidth() != s1.fset.vals[j].getBitWidth()) {
              return DomainVal::make_top(1, /*poison=*/true);
            }
            const bool cmp = ir::eval_icmp_op(ic->getPredicate(), s0.fset.vals[i], s1.fset.vals[j]);
            llvm::APInt bit(1, cmp ? 1 : 0);
            out_fs.insert(bit);
            llvm::KnownBits rkb = llvm::KnownBits::makeConstant(bit);
            exact_kb = has_exact_kb ? exact_kb.intersectWith(rkb) : std::move(rkb);
            has_exact_kb = true;
          }
        }
        if (has_exact_kb) {
          return DomainVal::make_set_and_kb(std::move(out_fs), std::move(exact_kb), poison);
        }
      }
      if (auto cmp = ir::eval_icmp_known_bits(ic->getPredicate(), s0.kb, s1.kb)) {
        return DomainVal::make_const(llvm::APInt(1, *cmp ? 1 : 0), poison);
      }
      return DomainVal::make_top(1, poison);
    }
    return DomainVal::make_top(bw, !llvm::isGuaranteedNotToBeUndefOrPoison(I));
  };

  while (!fwl.empty()) {
    llvm::Instruction* I = fwl.front();
    fwl.pop_front();
    in_fwl.erase(I);
    DomainVal next = eval_inst(I);
    if (lat[I].join(next)) {
      for (llvm::User* u : I->users()) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) push_f(ui);
      }
    }
  }

  // Snapshot provably redundant `FreezeInst`s before mutating any uses.
  llvm::DenseSet<llvm::FreezeInst*> droppable_freezes;
  for (llvm::BasicBlock* bb : order) {
    for (llvm::Instruction& I : *bb) {
      auto* fr = llvm::dyn_cast<llvm::FreezeInst>(&I);
      if (!fr || !is_tracked_int(fr->getType())) continue;
      DomainVal op = get_val(fr->getOperand(0));
      if (!op.is_bot() && !op.may_be_undef_or_poison) {
        droppable_freezes.insert(fr);
      }
    }
  }

  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  uint32_t folded = 0;
  std::vector<llvm::Instruction*> to_erase;
  for (llvm::BasicBlock* bb : order) {
    for (llvm::Instruction& I : *bb) {
      auto it = lat.find(&I);
      if (it == lat.end() || I.mayHaveSideEffects()) continue;
      if (auto cval = it->second.as_const()) {
        llvm::Constant* c = llvm::ConstantInt::get(I.getType(), *cval);
        if (it->second.may_be_undef_or_poison) {
          bool replaced = false;
          I.replaceUsesWithIf(c, [&](llvm::Use& u) {
            if (llvm::isa<llvm::FreezeInst>(u.getUser()) || freeze_cone.contains(u.getUser())) return false;
            replaced = true;
            return true;
          });
          if (replaced) ++folded;
          if (I.use_empty()) to_erase.push_back(&I);
        } else {
          I.replaceAllUsesWith(c);
          to_erase.push_back(&I);
          ++folded;
        }
        continue;
      }
      if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(&I); fr && droppable_freezes.contains(fr)) {
        fr->replaceAllUsesWith(fr->getOperand(0));
        to_erase.push_back(fr);
        ++folded;
      }
    }
  }
  for (llvm::Instruction* dead : to_erase) {
    if (dead->use_empty()) dead->eraseFromParent();
  }
  return folded;
}

}  // namespace

namespace passes {

uint32_t propagate_finite_sets(llvm::Module& mod) {
  uint32_t total = 0;
  for (auto& F : mod) {
    if (!F.isDeclaration()) {
      total += fold_finite_set_constants(F);
    }
  }
  return total;
}

}  // namespace passes

}  // namespace karyo
