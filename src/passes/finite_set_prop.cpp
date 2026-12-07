#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <cstdint>
#include <deque>
#include <queue>
#include <vector>

namespace karyo {

namespace {

constexpr uint8_t kFiniteSetMax = 8;

struct FiniteSet {
  enum Kind : uint8_t { Bot = 0, Set = 1, Top = 2 } kind = Bot;
  uint8_t count = 0;
  uint64_t vals[kFiniteSetMax] = {};

  static FiniteSet make_top() {
    FiniteSet s;
    s.kind = Top;
    return s;
  }

  static FiniteSet make_const(uint64_t v) {
    FiniteSet s;
    s.kind = Set;
    s.count = 1;
    s.vals[0] = v;
    return s;
  }

  bool is_const(uint64_t v) const { return kind == Set && count == 1 && vals[0] == v; }

  bool insert(uint64_t v) {
    if (kind == Top) return false;
    for (uint8_t i = 0; i < count; ++i) {
      if (vals[i] == v) return false;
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
    if (o.kind == Bot || kind == Top) return false;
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

uint64_t mask_bw(uint64_t v, unsigned bw) {
  return (bw >= 64) ? v : (v & ((1ULL << bw) - 1ULL));
}

int64_t sext_bw(uint64_t v, unsigned bw) {
  if (bw >= 64) return static_cast<int64_t>(v);
  uint64_t shift = 64 - bw;
  return static_cast<int64_t>(v << shift) >> shift;
}

bool is_tracked_int(llvm::Type* ty) {
  return ty && ty->isIntegerTy() && ty->getIntegerBitWidth() >= 1 && ty->getIntegerBitWidth() <= 64;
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
    unsigned bw = v->getType()->getIntegerBitWidth();
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      return FiniteSet::make_const(mask_bw(ci->getZExtValue(), bw));
    }
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      auto it = lat.find(inst);
      return (it != lat.end()) ? it->second : FiniteSet::make_top();
    }
    return FiniteSet::make_top();
  };

  auto eval_inst = [&](llvm::Instruction* I) -> FiniteSet {
    unsigned bw = I->getType()->getIntegerBitWidth();
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(I)) {
      FiniteSet out;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        if (!reachable.contains(phi->getIncomingBlock(i))) continue;
        out.join(get_val(phi->getIncomingValue(i)));
        if (out.kind == FiniteSet::Top) return out;
      }
      return out;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(I)) {
      FiniteSet c = get_val(sel->getCondition());
      if (c.kind == FiniteSet::Bot) return FiniteSet{};
      if (c.kind == FiniteSet::Set && c.count == 1) {
        return (c.vals[0] & 1ULL) ? get_val(sel->getTrueValue()) : get_val(sel->getFalseValue());
      }
      FiniteSet out = get_val(sel->getTrueValue());
      out.join(get_val(sel->getFalseValue()));
      return out;
    }
    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(I)) {
      return get_val(fr->getOperand(0));
    }
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(I)) {
      FiniteSet s = get_val(tr->getOperand(0));
      if (s.kind != FiniteSet::Set) return s;
      FiniteSet out;
      for (uint8_t i = 0; i < s.count; ++i)
        out.insert(mask_bw(s.vals[i], bw));
      return out;
    }
    if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(I)) {
      FiniteSet s = get_val(ze->getOperand(0));
      if (s.kind != FiniteSet::Set) return s;
      unsigned sbw = ze->getOperand(0)->getType()->getIntegerBitWidth();
      FiniteSet out;
      for (uint8_t i = 0; i < s.count; ++i)
        out.insert(mask_bw(s.vals[i], sbw));
      return out;
    }
    if (auto* se = llvm::dyn_cast<llvm::SExtInst>(I)) {
      FiniteSet s = get_val(se->getOperand(0));
      if (s.kind != FiniteSet::Set) return s;
      unsigned sbw = se->getOperand(0)->getType()->getIntegerBitWidth();
      FiniteSet out;
      for (uint8_t i = 0; i < s.count; ++i)
        out.insert(mask_bw(static_cast<uint64_t>(sext_bw(s.vals[i], sbw)), bw));
      return out;
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
      FiniteSet s0 = get_val(bo->getOperand(0));
      FiniteSet s1 = get_val(bo->getOperand(1));
      unsigned opc = bo->getOpcode();
      uint64_t all_ones = mask_bw(~0ULL, bw);
      if ((opc == llvm::Instruction::And || opc == llvm::Instruction::Mul) && (s0.is_const(0) || s1.is_const(0))) {
        return FiniteSet::make_const(0);
      }
      if (opc == llvm::Instruction::Or && (s0.is_const(all_ones) || s1.is_const(all_ones))) {
        return FiniteSet::make_const(all_ones);
      }
      if (s0.kind == FiniteSet::Bot || s1.kind == FiniteSet::Bot) return FiniteSet{};
      if (s0.kind == FiniteSet::Top || s1.kind == FiniteSet::Top) return FiniteSet::make_top();
      if (static_cast<unsigned>(s0.count) * s1.count > 16) return FiniteSet::make_top();
      FiniteSet out;
      for (uint8_t i = 0; i < s0.count; ++i) {
        for (uint8_t j = 0; j < s1.count; ++j) {
          uint64_t a = s0.vals[i], b = s1.vals[j], r = 0;
          switch (opc) {
            case llvm::Instruction::Add:
              r = mask_bw(a + b, bw);
              break;
            case llvm::Instruction::Sub:
              r = mask_bw(a - b, bw);
              break;
            case llvm::Instruction::Mul:
              r = mask_bw(a * b, bw);
              break;
            case llvm::Instruction::And:
              r = mask_bw(a & b, bw);
              break;
            case llvm::Instruction::Or:
              r = mask_bw(a | b, bw);
              break;
            case llvm::Instruction::Xor:
              r = mask_bw(a ^ b, bw);
              break;
            case llvm::Instruction::Shl:
              if (b >= bw) return FiniteSet::make_top();
              r = mask_bw(a << b, bw);
              break;
            case llvm::Instruction::LShr:
              if (b >= bw) return FiniteSet::make_top();
              r = mask_bw(a >> b, bw);
              break;
            case llvm::Instruction::AShr:
              if (b >= bw) return FiniteSet::make_top();
              r = mask_bw(static_cast<uint64_t>(sext_bw(a, bw) >> b), bw);
              break;
            default:
              return FiniteSet::make_top();
          }
          out.insert(r);
          if (out.kind == FiniteSet::Top) return out;
        }
      }
      return out;
    }
    if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(I)) {
      if (!is_tracked_int(ic->getOperand(0)->getType())) return FiniteSet::make_top();
      unsigned obw = ic->getOperand(0)->getType()->getIntegerBitWidth();
      FiniteSet s0 = get_val(ic->getOperand(0));
      FiniteSet s1 = get_val(ic->getOperand(1));
      if (s0.kind == FiniteSet::Bot || s1.kind == FiniteSet::Bot) return FiniteSet{};
      if (s0.kind == FiniteSet::Top || s1.kind == FiniteSet::Top) return FiniteSet::make_top();
      if (static_cast<unsigned>(s0.count) * s1.count > 16) return FiniteSet::make_top();
      FiniteSet out;
      for (uint8_t i = 0; i < s0.count; ++i) {
        for (uint8_t j = 0; j < s1.count; ++j) {
          bool cmp =
              llvm::ICmpInst::compare(llvm::APInt(obw, s0.vals[i]), llvm::APInt(obw, s1.vals[j]), ic->getPredicate());
          out.insert(cmp ? 1ULL : 0ULL);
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

  uint32_t folded = 0;
  std::vector<llvm::Instruction*> to_erase;
  for (llvm::BasicBlock* bb : order) {
    for (llvm::Instruction& I : *bb) {
      auto it = lat.find(&I);
      if (it == lat.end() || it->second.kind != FiniteSet::Set || it->second.count != 1) continue;
      if (I.mayHaveSideEffects()) continue;
      llvm::Constant* c = llvm::ConstantInt::get(I.getType(), it->second.vals[0]);
      I.replaceAllUsesWith(c);
      to_erase.push_back(&I);
      ++folded;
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
