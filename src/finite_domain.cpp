#include <karyo/finite_domain.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Value.h>

#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace karyo {

namespace {

constexpr unsigned kTargetAS = 1;
constexpr unsigned kMaxEvalBits = 128;

DomainCertainty combine_and(DomainCertainty a, DomainCertainty b) {
  if (a == DomainCertainty::NotProven || b == DomainCertainty::NotProven) {
    return DomainCertainty::NotProven;
  }
  if (a == DomainCertainty::CycleAssumed || b == DomainCertainty::CycleAssumed) {
    return DomainCertainty::CycleAssumed;
  }
  return DomainCertainty::Proven;
}

DomainCertainty combine_or(DomainCertainty a, DomainCertainty b) {
  if (a == DomainCertainty::Proven || b == DomainCertainty::Proven) {
    return DomainCertainty::Proven;
  }
  if (a == DomainCertainty::CycleAssumed || b == DomainCertainty::CycleAssumed) {
    return DomainCertainty::CycleAssumed;
  }
  return DomainCertainty::NotProven;
}

bool apint_less(const llvm::APInt& a, const llvm::APInt& b) {
  if (a.getBitWidth() != b.getBitWidth()) {
    return a.getBitWidth() < b.getBitWidth();
  }
  return a.ult(b);
}

bool apint_equal(const llvm::APInt& a, const llvm::APInt& b) {
  return a.getBitWidth() == b.getBitWidth() && a == b;
}

void sort_and_dedup(std::vector<llvm::APInt>& vals) {
  std::sort(vals.begin(), vals.end(), apint_less);
  vals.erase(std::unique(vals.begin(), vals.end(), apint_equal), vals.end());
}

void populate_constants(FiniteTargets& out, const llvm::Value* root) {
  out.constants.clear();
  if (!root) return;
  auto* int_ty = llvm::dyn_cast<llvm::IntegerType>(root->getType());
  if (!int_ty) return;
  out.constants.reserve(out.values.size());
  for (const llvm::APInt& ap : out.values) {
    if (ap.getBitWidth() == int_ty->getBitWidth()) {
      out.constants.push_back(llvm::ConstantInt::get(int_ty->getContext(), ap));
    }
  }
}

bool is_supported_cone_type(llvm::Type* ty, bool& is_vec, unsigned& elem_bits) {
  if (!ty) return false;
  if (ty->isIntegerTy()) {
    unsigned bw = ty->getIntegerBitWidth();
    if (bw == 0 || bw > kMaxEvalBits) return false;
    is_vec = false;
    elem_bits = bw;
    return true;
  }
  if (auto* fvt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    if (fvt->getNumElements() == 2 && fvt->getElementType()->isIntegerTy()) {
      unsigned bw = fvt->getElementType()->getIntegerBitWidth();
      if (bw == 0 || bw > kMaxEvalBits) return false;
      is_vec = true;
      elem_bits = bw;
      return true;
    }
  }
  return false;
}

llvm::APInt eval_apint_binop(unsigned opc, const llvm::APInt& a, const llvm::APInt& b, bool* saw_overshift = nullptr) {
  unsigned bw = a.getBitWidth();
  switch (opc) {
    case llvm::Instruction::Add:
      return a + b;
    case llvm::Instruction::Sub:
      return a - b;
    case llvm::Instruction::Mul:
      return a * b;
    case llvm::Instruction::And:
      return a & b;
    case llvm::Instruction::Or:
      return a | b;
    case llvm::Instruction::Xor:
      return a ^ b;
    case llvm::Instruction::Shl:
      if (b.uge(bw)) {
        if (saw_overshift) *saw_overshift = true;
        return llvm::APInt(bw, 0);
      }
      return a.shl(b);
    case llvm::Instruction::LShr:
      if (b.uge(bw)) {
        if (saw_overshift) *saw_overshift = true;
        return llvm::APInt(bw, 0);
      }
      return a.lshr(b);
    case llvm::Instruction::AShr:
      if (b.uge(bw)) {
        if (saw_overshift) *saw_overshift = true;
        return a.isNegative() ? llvm::APInt::getAllOnes(bw) : llvm::APInt(bw, 0);
      }
      return a.ashr(b);
    default:
      return llvm::APInt(bw, 0);
  }
}

llvm::APInt eval_apint_cast(unsigned opc, const llvm::APInt& src, unsigned dst_bits) {
  if (opc == llvm::Instruction::ZExt) return src.zext(dst_bits);
  if (opc == llvm::Instruction::SExt) return src.sext(dst_bits);
  return src.trunc(dst_bits);
}

class BooleanClassifier {
 public:
  DomainCertainty classify(const llvm::Value* v) {
    if (!v) return DomainCertainty::NotProven;
    if (auto it = memo_.find(v); it != memo_.end()) return it->second;

    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::FreezeInst>(v)) {
      memo_[v] = DomainCertainty::NotProven;
      return DomainCertainty::NotProven;
    }
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      DomainCertainty res = (ci->isZero() || ci->isOne()) ? DomainCertainty::Proven : DomainCertainty::NotProven;
      memo_[v] = res;
      return res;
    }
    if (v->getType()->isIntegerTy(1)) {
      memo_[v] = DomainCertainty::Proven;
      return DomainCertainty::Proven;
    }
    if (auto* fvt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType())) {
      if (fvt->getElementType()->isIntegerTy(1)) {
        memo_[v] = DomainCertainty::Proven;
        return DomainCertainty::Proven;
      }
    }
    if (!visiting_.insert(v).second) {
      return DomainCertainty::CycleAssumed;
    }

    DomainCertainty res = DomainCertainty::NotProven;
    if (llvm::isa<llvm::ICmpInst>(v)) {
      res = DomainCertainty::Proven;
    } else if (auto* z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
      res = classify(z->getOperand(0));
    } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
      res = tr->getType()->isIntegerTy(1) ? DomainCertainty::Proven : classify(tr->getOperand(0));
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      DomainCertainty ct = classify(sel->getTrueValue());
      if (ct == DomainCertainty::NotProven) {
        res = DomainCertainty::NotProven;
      } else {
        res = combine_and(ct, classify(sel->getFalseValue()));
      }
    } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      if (phi->getNumIncomingValues() > 0) {
        res = DomainCertainty::Proven;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          res = combine_and(res, classify(phi->getIncomingValue(i)));
          if (res == DomainCertainty::NotProven) break;
        }
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      auto opc = bo->getOpcode();
      if (opc == llvm::Instruction::And) {
        DomainCertainty lhs = classify(bo->getOperand(0));
        if (lhs == DomainCertainty::Proven) {
          res = DomainCertainty::Proven;
        } else {
          res = combine_or(lhs, classify(bo->getOperand(1)));
        }
      } else if (opc == llvm::Instruction::LShr) {
        if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); sh && bo->getType()->isIntegerTy()) {
          unsigned bw = bo->getType()->getIntegerBitWidth();
          if (bw >= 1 && sh->getValue() == llvm::APInt(sh->getBitWidth(), bw - 1)) {
            res = DomainCertainty::Proven;
          }
        }
      } else if (opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor || opc == llvm::Instruction::Mul) {
        DomainCertainty lhs = classify(bo->getOperand(0));
        if (lhs == DomainCertainty::NotProven) {
          res = DomainCertainty::NotProven;
        } else {
          res = combine_and(lhs, classify(bo->getOperand(1)));
        }
      }
    }

    visiting_.erase(v);
    if (res != DomainCertainty::CycleAssumed || visiting_.empty()) {
      memo_[v] = res;
    }
    return res;
  }

 private:
  std::unordered_map<const llvm::Value*, DomainCertainty> memo_;
  std::unordered_set<const llvm::Value*> visiting_;
};

struct EvalVal {
  bool is_vec = false;
  unsigned elem_bits = 64;
  llvm::APInt lane0{64, 0};
  llvm::APInt lane1{64, 0};
};

struct BooleanConePlan {
  DomainCertainty certainty = DomainCertainty::NotProven;
  std::vector<const llvm::Value*> topo;
  std::unordered_map<const llvm::Value*, uint32_t> leaf_bit;
  std::vector<const llvm::Value*> leaves;

  bool is_proven() const { return certainty == DomainCertainty::Proven; }
};

BooleanConePlan collect_boolean_cone_plan(const llvm::Value* root, bool strict_01, uint32_t max_leaves) {
  BooleanConePlan plan;
  if (!root || !root->getType()->isIntegerTy()) return plan;
  unsigned root_bw = root->getType()->getIntegerBitWidth();
  if (root_bw == 0 || root_bw > kMaxEvalBits) return plan;
  max_leaves = std::min<uint32_t>(max_leaves, 14u);

  BooleanClassifier bool_classifier;
  bool saw_cycle = false;

  auto is_proven_01 = [&](const llvm::Value* v) -> bool {
    DomainCertainty c = bool_classifier.classify(v);
    if (c == DomainCertainty::CycleAssumed) {
      saw_cycle = true;
    }
    return c == DomainCertainty::Proven;
  };

  std::unordered_set<const llvm::Value*> visited;
  std::unordered_set<const llvm::Value*> active;
  std::unordered_map<const llvm::Value*, uint32_t> key_to_bit;
  std::vector<const llvm::Value*> leaf_nodes;

  auto canonical_bool_key = [](const llvm::Value* v) -> const llvm::Value* {
    while (v) {
      if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
        v = ze->getOperand(0);
        continue;
      }
      if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
        v = tr->getOperand(0);
        continue;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getOpcode() == llvm::Instruction::And) {
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->isOne()) {
          v = bo->getOperand(0);
          continue;
        }
        if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && c0->isOne()) {
          v = bo->getOperand(1);
          continue;
        }
      }
      break;
    }
    return v;
  };

  auto register_leaf = [&](const llvm::Value* v) -> bool {
    if (plan.leaf_bit.contains(v)) return true;
    const llvm::Value* key = canonical_bool_key(v);
    if (auto kit = key_to_bit.find(key); kit != key_to_bit.end()) {
      plan.leaf_bit[v] = kit->second;
      leaf_nodes.push_back(v);
      return true;
    }
    if (plan.leaves.size() >= max_leaves) return false;
    uint32_t bit = static_cast<uint32_t>(plan.leaves.size());
    key_to_bit[key] = bit;
    plan.leaves.push_back(key);
    plan.leaf_bit[v] = bit;
    leaf_nodes.push_back(v);
    return true;
  };

  auto rollback = [&](size_t saved_topo, size_t saved_leaves, size_t saved_leaf_nodes) {
    for (size_t i = saved_topo; i < plan.topo.size(); ++i) {
      visited.erase(plan.topo[i]);
    }
    plan.topo.resize(saved_topo);
    for (size_t i = saved_leaf_nodes; i < leaf_nodes.size(); ++i) {
      plan.leaf_bit.erase(leaf_nodes[i]);
    }
    leaf_nodes.resize(saved_leaf_nodes);
    for (size_t i = saved_leaves; i < plan.leaves.size(); ++i) {
      key_to_bit.erase(plan.leaves[i]);
    }
    plan.leaves.resize(saved_leaves);
  };

  std::function<bool(const llvm::Value*)> collect = [&](const llvm::Value* cur) -> bool {
    if (!cur) return false;
    bool is_vec = false;
    unsigned elem_bits = 0;
    if (!is_supported_cone_type(cur->getType(), is_vec, elem_bits)) return false;
    if (visited.contains(cur)) return true;
    if (!active.insert(cur).second) {
      saw_cycle = true;
      return false;
    }

    bool ok = false;
    if (llvm::isa<llvm::ConstantInt>(cur) || llvm::isa<llvm::ConstantDataVector>(cur) ||
        llvm::isa<llvm::ConstantVector>(cur) || llvm::isa<llvm::ConstantAggregateZero>(cur)) {
      ok = true;
    } else if (!is_vec &&
               (llvm::isa<llvm::PHINode>(cur) || llvm::isa<llvm::Argument>(cur) || llvm::isa<llvm::LoadInst>(cur) ||
                llvm::isa<llvm::CallBase>(cur)) &&
               is_proven_01(cur)) {
      ok = register_leaf(cur);
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur)) {
      if (!is_vec) {
        if (ic->getOperand(0)->getType()->isIntegerTy()) {
          size_t saved_leaves = plan.leaves.size();
          size_t saved_leaf_nodes = leaf_nodes.size();
          size_t saved_topo = plan.topo.size();
          if (collect(ic->getOperand(0)) && collect(ic->getOperand(1))) {
            ok = true;
          } else {
            rollback(saved_topo, saved_leaves, saved_leaf_nodes);
            ok = register_leaf(cur);
          }
        } else {
          ok = register_leaf(cur);
        }
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      auto opc = bo->getOpcode();
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Mul ||
          opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor ||
          opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) {
        size_t saved_leaves = plan.leaves.size();
        size_t saved_leaf_nodes = leaf_nodes.size();
        size_t saved_topo = plan.topo.size();
        if (collect(bo->getOperand(0)) && collect(bo->getOperand(1))) {
          ok = true;
        } else {
          rollback(saved_topo, saved_leaves, saved_leaf_nodes);
          if (!is_vec && is_proven_01(cur)) {
            ok = register_leaf(cur);
          }
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      size_t saved_leaves = plan.leaves.size();
      size_t saved_leaf_nodes = leaf_nodes.size();
      size_t saved_topo = plan.topo.size();
      if (collect(sel->getCondition()) && collect(sel->getTrueValue()) && collect(sel->getFalseValue())) {
        ok = true;
      } else {
        rollback(saved_topo, saved_leaves, saved_leaf_nodes);
        if (!is_vec && is_proven_01(cur)) {
          ok = register_leaf(cur);
        }
      }
    } else if (auto* ci_cast = llvm::dyn_cast<llvm::CastInst>(cur)) {
      auto opc = ci_cast->getOpcode();
      if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc) {
        size_t saved_leaves = plan.leaves.size();
        size_t saved_leaf_nodes = leaf_nodes.size();
        size_t saved_topo = plan.topo.size();
        if (collect(ci_cast->getOperand(0))) {
          ok = true;
        } else {
          rollback(saved_topo, saved_leaves, saved_leaf_nodes);
          if (!is_vec && is_proven_01(cur)) {
            ok = register_leaf(cur);
          }
        }
      }
    } else if (auto* ee = llvm::dyn_cast<llvm::ExtractElementInst>(cur)) {
      if (auto* idx_c = llvm::dyn_cast<llvm::ConstantInt>(ee->getIndexOperand()); idx_c && idx_c->getValue().ult(2)) {
        ok = collect(ee->getVectorOperand());
      }
    } else if (auto* ie = llvm::dyn_cast<llvm::InsertElementInst>(cur)) {
      if (auto* idx_c = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2)); idx_c && idx_c->getValue().ult(2)) {
        bool v_ok = llvm::isa<llvm::PoisonValue>(ie->getOperand(0)) || llvm::isa<llvm::UndefValue>(ie->getOperand(0)) ||
                    collect(ie->getOperand(0));
        ok = v_ok && collect(ie->getOperand(1));
      }
    } else if (auto* sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(cur)) {
      bool v0_ok = llvm::isa<llvm::PoisonValue>(sv->getOperand(0)) || llvm::isa<llvm::UndefValue>(sv->getOperand(0)) ||
                   collect(sv->getOperand(0));
      bool v1_ok = llvm::isa<llvm::PoisonValue>(sv->getOperand(1)) || llvm::isa<llvm::UndefValue>(sv->getOperand(1)) ||
                   collect(sv->getOperand(1));
      ok = v0_ok && v1_ok;
    } else if (!is_vec && (!strict_01 || is_proven_01(cur))) {
      ok = register_leaf(cur);
    }

    active.erase(cur);
    if (!ok) return false;
    visited.insert(cur);
    plan.topo.push_back(cur);
    return true;
  };

  if (!collect(root)) {
    plan.certainty = saw_cycle ? DomainCertainty::CycleAssumed : DomainCertainty::NotProven;
    return plan;
  }
  plan.certainty = DomainCertainty::Proven;
  return plan;
}

void eval_cone_assignment(const BooleanConePlan& plan, uint32_t mask,
                          std::unordered_map<const llvm::Value*, EvalVal>& env, bool* saw_overshift = nullptr) {
  env.clear();
  for (const llvm::Value* cur : plan.topo) {
    bool is_vec = false;
    unsigned bw = 0;
    is_supported_cone_type(cur->getType(), is_vec, bw);
    EvalVal ev;
    ev.is_vec = is_vec;
    ev.elem_bits = bw;

    if (auto lit = plan.leaf_bit.find(cur); lit != plan.leaf_bit.end()) {
      uint64_t bit = (mask >> lit->second) & 1u;
      ev.lane0 = llvm::APInt(bw, bit);
    } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
      ev.lane0 = ci->getValue();
    } else if (llvm::isa<llvm::ConstantAggregateZero>(cur)) {
      ev.lane0 = llvm::APInt(bw, 0);
      ev.lane1 = llvm::APInt(bw, 0);
    } else if (auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(cur)) {
      ev.lane0 = cdv->getElementAsAPInt(0);
      ev.lane1 = cdv->getElementAsAPInt(1);
    } else if (auto* cv = llvm::dyn_cast<llvm::ConstantVector>(cur)) {
      auto get_c = [&](unsigned i) {
        if (auto* e = llvm::dyn_cast<llvm::ConstantInt>(cv->getOperand(i))) return e->getValue();
        return llvm::APInt(bw, 0);
      };
      ev.lane0 = get_c(0);
      ev.lane1 = get_c(1);
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      const EvalVal& a = env.at(bo->getOperand(0));
      const EvalVal& b = env.at(bo->getOperand(1));
      ev.lane0 = eval_apint_binop(bo->getOpcode(), a.lane0, b.lane0, saw_overshift);
      if (is_vec) ev.lane1 = eval_apint_binop(bo->getOpcode(), a.lane1, b.lane1, saw_overshift);
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      const EvalVal& c = env.at(sel->getCondition());
      const EvalVal& t = env.at(sel->getTrueValue());
      const EvalVal& f = env.at(sel->getFalseValue());
      ev.lane0 = !c.lane0.isZero() ? t.lane0 : f.lane0;
      if (is_vec) {
        bool c1 = c.is_vec ? !c.lane1.isZero() : !c.lane0.isZero();
        ev.lane1 = c1 ? t.lane1 : f.lane1;
      }
    } else if (auto* ci_cast = llvm::dyn_cast<llvm::CastInst>(cur)) {
      const EvalVal& src = env.at(ci_cast->getOperand(0));
      ev.lane0 = eval_apint_cast(ci_cast->getOpcode(), src.lane0, bw);
      if (is_vec) ev.lane1 = eval_apint_cast(ci_cast->getOpcode(), src.lane1, bw);
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur)) {
      const EvalVal& a = env.at(ic->getOperand(0));
      const EvalVal& b = env.at(ic->getOperand(1));
      bool cmp = llvm::ICmpInst::compare(a.lane0, b.lane0, ic->getPredicate());
      ev.lane0 = llvm::APInt(1, cmp ? 1u : 0u);
    } else if (auto* ee = llvm::dyn_cast<llvm::ExtractElementInst>(cur)) {
      const EvalVal& vec = env.at(ee->getVectorOperand());
      bool is_lane0 = llvm::cast<llvm::ConstantInt>(ee->getIndexOperand())->getValue().isZero();
      ev.lane0 = is_lane0 ? vec.lane0 : vec.lane1;
    } else if (auto* ie = llvm::dyn_cast<llvm::InsertElementInst>(cur)) {
      if (auto it = env.find(ie->getOperand(0)); it != env.end()) {
        ev.lane0 = it->second.lane0;
        ev.lane1 = it->second.lane1;
      } else {
        ev.lane0 = llvm::APInt(bw, 0);
        ev.lane1 = llvm::APInt(bw, 0);
      }
      const EvalVal& elem = env.at(ie->getOperand(1));
      bool is_lane0 = llvm::cast<llvm::ConstantInt>(ie->getOperand(2))->getValue().isZero();
      if (is_lane0) ev.lane0 = elem.lane0;
      else ev.lane1 = elem.lane0;
    } else if (auto* sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(cur)) {
      auto read_lane = [&](int idx) -> llvm::APInt {
        if (idx < 0) return llvm::APInt(bw, 0);
        const llvm::Value* src_v = (idx < 2) ? sv->getOperand(0) : sv->getOperand(1);
        auto it = env.find(src_v);
        if (it == env.end()) return llvm::APInt(bw, 0);
        return ((idx & 1) == 0) ? it->second.lane0 : it->second.lane1;
      };
      ev.lane0 = read_lane(sv->getMaskValue(0));
      ev.lane1 = read_lane(sv->getMaskValue(1));
    }
    env[cur] = std::move(ev);
  }
}

}  // namespace

bool has_undef_poison_or_freeze(const llvm::Value* root) {
  if (!root) return true;
  std::unordered_set<const llvm::Value*> visited;
  std::vector<const llvm::Value*> stack;
  stack.push_back(root);
  constexpr size_t kMaxWalkNodes = 4096;
  while (!stack.empty()) {
    const llvm::Value* cur = stack.back();
    stack.pop_back();
    if (!cur || !visited.insert(cur).second) continue;
    if (visited.size() > kMaxWalkNodes) return true;
    if (llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur) || llvm::isa<llvm::FreezeInst>(cur)) {
      return true;
    }
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
      if (llvm::isa<llvm::CallBase>(inst)) continue;
      for (const llvm::Value* op : inst->operands()) {
        if (op && !llvm::isa<llvm::BasicBlock>(op) && !llvm::isa<llvm::MetadataAsValue>(op)) {
          stack.push_back(op);
        }
      }
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      for (const llvm::Value* op : ce->operands()) {
        if (op) stack.push_back(op);
      }
    }
  }
  return false;
}

DomainCertainty is_provably_boolean(const llvm::Value* v) {
  BooleanClassifier classifier;
  return classifier.classify(v);
}

FiniteTargets eval_boolean_cone(const llvm::Value* root, bool strict_01, uint32_t max_leaves, uint32_t max_targets,
                                bool reject_undef_poison_freeze) {
  FiniteTargets out;
  BooleanConePlan plan = collect_boolean_cone_plan(root, strict_01, max_leaves);
  if (!plan.is_proven()) {
    out.certainty = plan.certainty;
    return out;
  }
  if (reject_undef_poison_freeze) {
    for (const llvm::Value* cur : plan.topo) {
      if (llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur) || llvm::isa<llvm::FreezeInst>(cur)) {
        return out;
      }
    }
  }

  const uint32_t num_assignments = 1u << plan.leaves.size();
  out.values.reserve(num_assignments);
  std::unordered_map<const llvm::Value*, EvalVal> env;
  env.reserve(plan.topo.size() * 2);
  bool saw_overshift = false;

  for (uint32_t mask = 0; mask < num_assignments; ++mask) {
    eval_cone_assignment(plan, mask, env, reject_undef_poison_freeze ? &saw_overshift : nullptr);
    if (saw_overshift) {
      out.values.clear();
      return out;
    }
    out.values.push_back(env.at(root).lane0);
  }

  sort_and_dedup(out.values);
  if (max_targets > 0 && out.values.size() > max_targets) {
    out.values.clear();
    out.certainty = DomainCertainty::NotProven;
    return out;
  }

  out.certainty = DomainCertainty::Proven;
  populate_constants(out, root);
  return out;
}

BooleanConeImplications analyze_boolean_cone_implications(
    const llvm::Value* root, uint32_t num_buckets, const std::function<int32_t(const llvm::APInt&)>& classify_output,
    uint32_t max_leaves) {
  BooleanConeImplications out;
  if (!root || num_buckets == 0 || !classify_output || !root->getType()->isIntegerTy()) {
    return out;
  }
  max_leaves = std::min<uint32_t>(max_leaves, 12u);

  BooleanConePlan plan = collect_boolean_cone_plan(root, /*strict_01=*/true, max_leaves);
  if (!plan.is_proven()) {
    out.certainty = plan.certainty;
    return out;
  }

  for (const llvm::Value* cur : plan.topo) {
    if (llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur) || llvm::isa<llvm::FreezeInst>(cur)) {
      return out;
    }
  }

  std::vector<const llvm::Value*> scalar_nodes;
  scalar_nodes.reserve(plan.topo.size());
  for (const llvm::Value* cur : plan.topo) {
    if (!llvm::isa<llvm::Constant>(cur) && cur->getType()->isIntegerTy()) {
      scalar_nodes.push_back(cur);
    }
  }

  struct RunningBucket {
    bool any_sat = false;
    std::vector<uint8_t> invariant;
    std::vector<llvm::APInt> values;
  };
  std::vector<RunningBucket> running(num_buckets);
  for (auto& rb : running) {
    rb.invariant.assign(scalar_nodes.size(), 0);
    rb.values.resize(scalar_nodes.size());
  }

  const uint32_t num_assignments = 1u << plan.leaves.size();
  std::unordered_map<const llvm::Value*, EvalVal> env;
  env.reserve(plan.topo.size() * 2);
  bool saw_overshift = false;

  for (uint32_t mask = 0; mask < num_assignments; ++mask) {
    eval_cone_assignment(plan, mask, env, &saw_overshift);
    if (saw_overshift) {
      return out;
    }
    int32_t bidx = classify_output(env.at(root).lane0);
    if (bidx < 0 || static_cast<uint32_t>(bidx) >= num_buckets) continue;
    RunningBucket& rb = running[static_cast<uint32_t>(bidx)];
    if (!rb.any_sat) {
      rb.any_sat = true;
      for (size_t j = 0; j < scalar_nodes.size(); ++j) {
        rb.invariant[j] = 1;
        rb.values[j] = env.at(scalar_nodes[j]).lane0;
      }
    } else {
      for (size_t j = 0; j < scalar_nodes.size(); ++j) {
        if (rb.invariant[j] && rb.values[j] != env.at(scalar_nodes[j]).lane0) {
          rb.invariant[j] = 0;
        }
      }
    }
  }

  out.buckets.resize(num_buckets);
  for (uint32_t b = 0; b < num_buckets; ++b) {
    out.buckets[b].reachable = running[b].any_sat;
    if (!running[b].any_sat) continue;
    for (size_t j = 0; j < scalar_nodes.size(); ++j) {
      if (running[b].invariant[j]) {
        out.buckets[b].implied_consts.emplace_back(scalar_nodes[j], std::move(running[b].values[j]));
      }
    }
  }
  out.certainty = DomainCertainty::Proven;
  return out;
}

FiniteTargets collect_finite_targets(const llvm::Value* root, const FiniteDomainOptions& opts) {
  FiniteTargets out;
  if (!root) return out;

  bool saw_cycle = false;
  if (root->getType()->isIntegerTy()) {
    FiniteTargets cone =
        eval_boolean_cone(root, opts.strict_01, opts.max_leaves, opts.max_targets, opts.reject_undef_poison_freeze);
    if (cone.certainty == DomainCertainty::Proven) {
      return cone;
    }
    if (cone.certainty == DomainCertainty::CycleAssumed) {
      saw_cycle = true;
    }
  }

  if (opts.reject_undef_poison_freeze && has_undef_poison_or_freeze(root)) {
    return out;
  }

  if (!opts.allow_structural_fallback) {
    out.certainty = saw_cycle ? DomainCertainty::CycleAssumed : DomainCertainty::NotProven;
    return out;
  }

  struct StructuralRes {
    std::vector<llvm::APInt> values;
    DomainCertainty certainty = DomainCertainty::NotProven;
  };

  const uint32_t max_targets = opts.max_targets == 0 ? 64u : opts.max_targets;
  std::unordered_set<const llvm::Value*> visiting;
  std::unordered_map<const llvm::Value*, StructuralRes> memo;

  std::function<StructuralRes(const llvm::Value*, uint32_t)> rec = [&](const llvm::Value* cur,
                                                                       uint32_t depth) -> StructuralRes {
    StructuralRes res;
    if (!cur || depth > opts.max_depth) return res;
    if (auto mit = memo.find(cur); mit != memo.end()) {
      return mit->second;
    }

    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
      if (ci->getBitWidth() > 0 && ci->getBitWidth() <= kMaxEvalBits) {
        res.values.push_back(ci->getValue());
        res.certainty = DomainCertainty::Proven;
      }
      memo[cur] = res;
      return res;
    }
    if (cur->getType()->isIntegerTy(1)) {
      res.values.push_back(llvm::APInt(1, 0));
      res.values.push_back(llvm::APInt(1, 1));
      res.certainty = DomainCertainty::Proven;
      memo[cur] = res;
      return res;
    }
    if (!visiting.insert(cur).second) {
      res.certainty = DomainCertainty::CycleAssumed;
      return res;
    }

    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
      res = rec(itp->getOperand(0), depth + 1);
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      if (ce->getOpcode() == llvm::Instruction::IntToPtr || ce->getOpcode() == llvm::Instruction::ZExt ||
          ce->getOpcode() == llvm::Instruction::BitCast) {
        res = rec(ce->getOperand(0), depth + 1);
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      StructuralRes t = rec(sel->getTrueValue(), depth + 1);
      StructuralRes f = rec(sel->getFalseValue(), depth + 1);
      res.values.insert(res.values.end(), t.values.begin(), t.values.end());
      res.values.insert(res.values.end(), f.values.begin(), f.values.end());
      res.certainty = combine_and(t.certainty, f.certainty);
    } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      if (phi->getNumIncomingValues() > 0 && phi->getNumIncomingValues() <= max_targets) {
        DomainCertainty cert = DomainCertainty::Proven;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          StructuralRes sub = rec(phi->getIncomingValue(i), depth + 1);
          res.values.insert(res.values.end(), sub.values.begin(), sub.values.end());
          cert = combine_and(cert, sub.certainty);
          if (res.values.size() > static_cast<size_t>(max_targets) * 2) {
            cert = DomainCertainty::NotProven;
            break;
          }
        }
        res.certainty = cert;
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      if (cur->getType()->isIntegerTy() && cur->getType()->getIntegerBitWidth() <= kMaxEvalBits) {
        unsigned cur_bits = cur->getType()->getIntegerBitWidth();
        auto opc = bo->getOpcode();
        bool handled = false;
        if (opc == llvm::Instruction::And) {
          auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
          auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          auto* mask_c = c1 ? c1 : c0;
          if (mask_c && mask_c->getValue().popcount() == 1) {
            res.values.push_back(llvm::APInt(cur_bits, 0));
            res.values.push_back(mask_c->getValue());
            res.certainty = DomainCertainty::Proven;
            handled = true;
          }
        }
        if (!handled &&
            (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
             opc == llvm::Instruction::Or || opc == llvm::Instruction::And || opc == llvm::Instruction::Mul)) {
          StructuralRes la = rec(bo->getOperand(0), depth + 1);
          StructuralRes rb = rec(bo->getOperand(1), depth + 1);
          DomainCertainty cert = combine_and(la.certainty, rb.certainty);
          if (cert == DomainCertainty::Proven && !la.values.empty() && !rb.values.empty() &&
              (la.values.size() == 1 || rb.values.size() == 1) && la.values.size() * rb.values.size() <= max_targets) {
            for (const llvm::APInt& x : la.values) {
              for (const llvm::APInt& y : rb.values) {
                res.values.push_back(eval_apint_binop(opc, x, y));
              }
            }
            res.certainty = DomainCertainty::Proven;
          } else {
            res.certainty =
                (cert == DomainCertainty::CycleAssumed) ? DomainCertainty::CycleAssumed : DomainCertainty::NotProven;
          }
        }
      }
    } else if (auto* ci_cast = llvm::dyn_cast<llvm::CastInst>(cur)) {
      if ((ci_cast->getOpcode() == llvm::Instruction::ZExt || ci_cast->getOpcode() == llvm::Instruction::SExt ||
           ci_cast->getOpcode() == llvm::Instruction::Trunc) &&
          ci_cast->getSrcTy()->isIntegerTy() && ci_cast->getType()->isIntegerTy()) {
        unsigned dst_bits = ci_cast->getType()->getIntegerBitWidth();
        unsigned src_bits = ci_cast->getSrcTy()->getIntegerBitWidth();
        if (dst_bits > 0 && dst_bits <= kMaxEvalBits && src_bits > 0 && src_bits <= kMaxEvalBits) {
          StructuralRes sub = rec(ci_cast->getOperand(0), depth + 1);
          for (const llvm::APInt& x : sub.values) {
            if (x.getBitWidth() == src_bits) {
              res.values.push_back(eval_apint_cast(ci_cast->getOpcode(), x, dst_bits));
            }
          }
          res.certainty = sub.certainty;
        }
      }
    } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(cur)) {
      if (opts.overlay && !li->isVolatile() && !li->isAtomic() && li->getPointerAddressSpace() == kTargetAS &&
          li->getType()->isIntegerTy()) {
        unsigned bw = li->getType()->getIntegerBitWidth();
        if (bw == 32 || bw == 64) {
          StructuralRes ptrs = rec(li->getPointerOperand(), depth + 1);
          bool all_const = !ptrs.values.empty();
          for (const llvm::APInt& pva_ap : ptrs.values) {
            if (pva_ap.getActiveBits() <= 64) {
              VA pva = static_cast<VA>(pva_ap.getZExtValue());
              if (!opts.may_alias_target_write || !opts.may_alias_target_write(pva, bw / 8)) {
                if (auto loaded = opts.overlay->read_const_uint(pva, bw / 8)) {
                  res.values.push_back(llvm::APInt(bw, *loaded));
                  continue;
                }
              }
            }
            all_const = false;
          }
          if (all_const) {
            res.certainty = ptrs.certainty;
          } else {
            res.certainty = (ptrs.certainty == DomainCertainty::CycleAssumed) ? DomainCertainty::CycleAssumed
                                                                              : DomainCertainty::NotProven;
          }
        }
      }
    }

    visiting.erase(cur);
    sort_and_dedup(res.values);
    if (res.values.size() > max_targets) {
      res.values.clear();
      res.certainty = DomainCertainty::NotProven;
    } else if (res.values.empty() && res.certainty == DomainCertainty::Proven) {
      res.certainty = DomainCertainty::NotProven;
    }

    if (res.certainty != DomainCertainty::CycleAssumed || visiting.empty()) {
      memo[cur] = res;
    }
    return res;
  };

  StructuralRes sres = rec(root, 0);
  out.values = std::move(sres.values);
  out.certainty = sres.certainty;
  if (out.certainty == DomainCertainty::NotProven && saw_cycle) {
    out.certainty = DomainCertainty::CycleAssumed;
  }
  populate_constants(out, root);
  return out;
}

}  // namespace karyo
