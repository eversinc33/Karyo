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

#include <cstdint>
#include <deque>
#include <queue>
#include <vector>

namespace karyo {

namespace {

constexpr uint8_t kFiniteSetMax = 8;

struct FiniteSet {
  enum Kind : uint8_t { Bot = 0, Set = 1, Top = 2 } kind = Bot;
  bool may_be_poison = false;
  uint8_t count = 0;
  llvm::APInt vals[kFiniteSetMax];

  FiniteSet() = default;

  static FiniteSet make_top(bool poison = true) {
    FiniteSet s;
    s.kind = Top;
    s.may_be_poison = poison;
    return s;
  }

  static FiniteSet make_const(llvm::APInt v, bool poison = false) {
    FiniteSet s;
    s.kind = Set;
    s.may_be_poison = poison;
    s.count = 1;
    s.vals[0] = std::move(v);
    return s;
  }

  bool is_zero() const { return kind == Set && count == 1 && vals[0].isZero(); }
  bool is_all_ones() const { return kind == Set && count == 1 && vals[0].isAllOnes(); }

  bool insert(const llvm::APInt& v) {
    if (kind == Top) return false;
    for (uint8_t i = 0; i < count; ++i) {
      if (vals[i].getBitWidth() == v.getBitWidth() && vals[i] == v) return false;
    }
    if (count == kFiniteSetMax) {
      kind = Top;
      may_be_poison = true;
      count = 0;
      return true;
    }
    vals[count++] = v;
    kind = Set;
    return true;
  }

  bool join(const FiniteSet& o) {
    if (o.kind == Bot && !o.may_be_poison) return false;
    bool ch = false;
    if (!may_be_poison && o.may_be_poison) {
      may_be_poison = true;
      ch = true;
    }
    if (kind == Top) return ch;
    if (o.kind == Top) {
      kind = Top;
      count = 0;
      return true;
    }
    for (uint8_t i = 0; i < o.count; ++i) {
      ch |= insert(o.vals[i]);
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

  llvm::DenseMap<llvm::Instruction*, FiniteSet> lat;
  std::deque<llvm::Instruction*> fwl;
  llvm::DenseSet<llvm::Instruction*> in_fwl;
  auto push_f = [&](llvm::Instruction* inst) {
    if (!inst || !reachable.contains(inst->getParent()) || !is_tracked_int(inst->getType())) return;
    if (in_fwl.insert(inst).second) fwl.push_back(inst);
  };

  for (llvm::BasicBlock* bb : order) {
    for (llvm::Instruction& I : *bb) {
      if (is_tracked_int(I.getType())) {
        lat[&I] = FiniteSet{};
        push_f(&I);
      }
    }
  }

  auto get_val = [&](llvm::Value* v) -> FiniteSet {
    if (!v || !is_tracked_int(v->getType())) return FiniteSet::make_top();
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      return FiniteSet::make_const(ci->getValue(), false);
    }
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      auto it = lat.find(inst);
      return (it != lat.end()) ? it->second : FiniteSet::make_top();
    }
    return FiniteSet::make_top(!llvm::isGuaranteedNotToBeUndefOrPoison(v));
  };

  auto eval_inst = [&](llvm::Instruction* I) -> FiniteSet {
    unsigned bw = I->getType()->getIntegerBitWidth();
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(I)) {
      FiniteSet out;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        if (!reachable.contains(phi->getIncomingBlock(i))) continue;
        out.join(get_val(phi->getIncomingValue(i)));
        if (out.kind == FiniteSet::Top && out.may_be_poison) return out;
      }
      return out;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(I)) {
      FiniteSet c = get_val(sel->getCondition());
      if (c.kind == FiniteSet::Bot) {
        FiniteSet bot;
        bot.may_be_poison = c.may_be_poison;
        return bot;
      }
      if (c.kind == FiniteSet::Set && c.count == 1) {
        FiniteSet chosen = c.vals[0].isOne() ? get_val(sel->getTrueValue()) : get_val(sel->getFalseValue());
        chosen.may_be_poison = chosen.may_be_poison || c.may_be_poison;
        return chosen;
      }
      FiniteSet out = get_val(sel->getTrueValue());
      out.join(get_val(sel->getFalseValue()));
      out.may_be_poison = out.may_be_poison || c.may_be_poison;
      return out;
    }
    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(I)) {
      FiniteSet op = get_val(fr->getOperand(0));
      if (op.kind == FiniteSet::Bot && !op.may_be_poison) return FiniteSet{};
      if (op.may_be_poison) return FiniteSet::make_top(/*poison=*/false);
      op.may_be_poison = false;
      return op;
    }
    if (auto* ci = llvm::dyn_cast<llvm::CastInst>(I)) {
      auto opc = ci->getOpcode();
      if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc) {
        FiniteSet s = get_val(ci->getOperand(0));
        if (s.kind == FiniteSet::Bot) return s;
        if (s.kind == FiniteSet::Top) {
          s.may_be_poison = s.may_be_poison || ir::has_cast_poison_flags(*ci);
          return s;
        }
        FiniteSet out;
        out.may_be_poison = s.may_be_poison;
        for (uint8_t i = 0; i < s.count; ++i) {
          auto res = ir::eval_cast_inst(*ci, s.vals[i], bw);
          if (!res) return FiniteSet::make_top();
          out.insert(*res);
          if (out.kind == FiniteSet::Top) {
            out.may_be_poison = true;
            return out;
          }
        }
        return out;
      }
      return FiniteSet::make_top();
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
      FiniteSet s0 = get_val(bo->getOperand(0));
      FiniteSet s1 = get_val(bo->getOperand(1));
      unsigned opc = bo->getOpcode();
      const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
      const bool is_disjoint = (pdo && pdo->isDisjoint());
      if ((opc == llvm::Instruction::And || opc == llvm::Instruction::Mul) && (s0.is_zero() || s1.is_zero())) {
        if ((s0.is_zero() && s1.kind == FiniteSet::Bot) || (s1.is_zero() && s0.kind == FiniteSet::Bot)) {
          FiniteSet bot;
          bot.may_be_poison = s0.may_be_poison || s1.may_be_poison;
          return bot;
        }
        return FiniteSet::make_const(llvm::APInt::getZero(bw), s0.may_be_poison || s1.may_be_poison);
      }
      if (opc == llvm::Instruction::Or && !is_disjoint && (s0.is_all_ones() || s1.is_all_ones())) {
        if ((s0.is_all_ones() && s1.kind == FiniteSet::Bot) || (s1.is_all_ones() && s0.kind == FiniteSet::Bot)) {
          FiniteSet bot;
          bot.may_be_poison = s0.may_be_poison || s1.may_be_poison;
          return bot;
        }
        return FiniteSet::make_const(llvm::APInt::getAllOnes(bw), s0.may_be_poison || s1.may_be_poison);
      }
      if (s0.kind == FiniteSet::Bot || s1.kind == FiniteSet::Bot) {
        FiniteSet bot;
        bot.may_be_poison = s0.may_be_poison || s1.may_be_poison;
        return bot;
      }
      if (s0.kind == FiniteSet::Top || s1.kind == FiniteSet::Top) return FiniteSet::make_top();
      if (static_cast<unsigned>(s0.count) * s1.count > 16) return FiniteSet::make_top();
      FiniteSet out;
      out.may_be_poison = s0.may_be_poison || s1.may_be_poison;
      for (uint8_t i = 0; i < s0.count; ++i) {
        for (uint8_t j = 0; j < s1.count; ++j) {
          auto res = ir::eval_binary_inst(*bo, s0.vals[i], s1.vals[j]);
          if (!res) return FiniteSet::make_top();
          out.insert(*res);
          if (out.kind == FiniteSet::Top) {
            out.may_be_poison = true;
            return out;
          }
        }
      }
      return out;
    }
    if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(I)) {
      if (!is_tracked_int(ic->getOperand(0)->getType())) return FiniteSet::make_top();
      FiniteSet s0 = get_val(ic->getOperand(0));
      FiniteSet s1 = get_val(ic->getOperand(1));
      if (s0.kind == FiniteSet::Bot || s1.kind == FiniteSet::Bot) {
        FiniteSet bot;
        bot.may_be_poison = s0.may_be_poison || s1.may_be_poison;
        return bot;
      }
      if (s0.kind == FiniteSet::Top || s1.kind == FiniteSet::Top) return FiniteSet::make_top();
      if (static_cast<unsigned>(s0.count) * s1.count > 16) return FiniteSet::make_top();
      FiniteSet out;
      out.may_be_poison = s0.may_be_poison || s1.may_be_poison;
      for (uint8_t i = 0; i < s0.count; ++i) {
        for (uint8_t j = 0; j < s1.count; ++j) {
          if (s0.vals[i].getBitWidth() != s1.vals[j].getBitWidth()) return FiniteSet::make_top();
          bool cmp = ir::eval_icmp_op(ic->getPredicate(), s0.vals[i], s1.vals[j]);
          out.insert(llvm::APInt(1, cmp ? 1 : 0));
        }
      }
      return out;
    }
    return FiniteSet::make_top();
  };

  while (!fwl.empty()) {
    llvm::Instruction* I = fwl.front();
    fwl.pop_front();
    in_fwl.erase(I);
    FiniteSet next = eval_inst(I);
    if (lat[I].join(next)) {
      for (llvm::User* u : I->users()) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) push_f(ui);
      }
    }
  }

  const llvm::DenseSet<const llvm::Value*> freeze_cone = ir::collect_freeze_cone(F);
  uint32_t folded = 0;
  std::vector<llvm::Instruction*> to_erase;
  for (llvm::BasicBlock* bb : order) {
    for (llvm::Instruction& I : *bb) {
      auto it = lat.find(&I);
      if (it == lat.end() || it->second.kind != FiniteSet::Set || it->second.count != 1) continue;
      if (I.mayHaveSideEffects()) continue;
      llvm::Constant* c = llvm::ConstantInt::get(I.getType(), it->second.vals[0]);
      if (it->second.may_be_poison) {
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
