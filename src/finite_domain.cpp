#include <karyo/finite_domain.hpp>
#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Value.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace karyo {

bool is_lockstep_safe_block(const llvm::BasicBlock* bb, const llvm::DominatorTree& dt) {
  if (!bb || !dt.isReachableFromEntry(bb)) return false;
  std::unordered_set<const llvm::PHINode*> bb_phis;
  for (const llvm::PHINode& p : bb->phis()) {
    bb_phis.insert(&p);
    for (unsigned i = 0; i < p.getNumIncomingValues(); ++i) {
      const llvm::BasicBlock* pb = p.getIncomingBlock(i);
      if (pb && dt.isReachableFromEntry(pb) && dt.dominates(bb, pb)) {
        return false;
      }
    }
  }
  // Reject any block lying on a reachable CFG cycle (reducible or irreducible) so loop-carried
  // values from distinct iterations (including non-PHI values across irreducible 2-entry loops)
  // are never correlated in lockstep.
  if (!bb_phis.empty()) {
    constexpr size_t kMaxCfgWalk = 512;
    std::unordered_set<const llvm::BasicBlock*> cfg_seen;
    std::vector<const llvm::BasicBlock*> cfg_wl;
    for (const llvm::BasicBlock* succ : llvm::successors(bb)) {
      if (succ == bb) return false;
      if (succ && cfg_seen.insert(succ).second) {
        cfg_wl.push_back(succ);
      }
    }
    while (!cfg_wl.empty()) {
      if (cfg_seen.size() >= kMaxCfgWalk) return false;
      const llvm::BasicBlock* cur = cfg_wl.back();
      cfg_wl.pop_back();
      for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
        if (succ == bb) return false;
        if (succ && cfg_seen.insert(succ).second) {
          cfg_wl.push_back(succ);
        }
      }
    }
  }
  // Disallow lockstep correlation if any PHI in `bb` transitively depends on another PHI in `bb`.
  for (const llvm::PHINode* start_phi : bb_phis) {
    std::unordered_set<const llvm::Value*> dep_seen;
    std::vector<const llvm::Value*> dep_stack;
    for (unsigned i = 0; i < start_phi->getNumIncomingValues(); ++i) {
      dep_stack.push_back(start_phi->getIncomingValue(i));
    }
    constexpr size_t kMaxDepWalk = 256;
    while (!dep_stack.empty() && dep_seen.size() < kMaxDepWalk) {
      const llvm::Value* v = dep_stack.back();
      dep_stack.pop_back();
      if (!v || !dep_seen.insert(v).second) continue;
      if (auto* p = llvm::dyn_cast<llvm::PHINode>(v); p && bb_phis.contains(p)) {
        return false;
      }
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        for (const llvm::Value* op : inst->operands()) {
          if (op && !llvm::isa<llvm::BasicBlock>(op) && !llvm::isa<llvm::Function>(op)) {
            dep_stack.push_back(op);
          }
        }
      }
    }
    if (dep_seen.size() >= kMaxDepWalk) return false;
  }
  return true;
}

namespace {

constexpr unsigned kMaxEvalBits = ir::kMaxFiniteEvalBits;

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

// Binary/cast/icmp evaluation delegates to karyo::ir checked helpers.

class BooleanClassifier {
 public:
  DomainCertainty classify(const llvm::Value* v) {
    if (!v) return DomainCertainty::NotProven;
    if (auto it = memo_.find(v); it != memo_.end()) return it->second;

    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::FreezeInst>(v)) {
      memo_[v] = DomainCertainty::NotProven;
      return DomainCertainty::NotProven;
    }
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v); tr && (tr->hasNoUnsignedWrap() || tr->hasNoSignedWrap())) {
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
      if (z->hasNonNeg() && z->getSrcTy()->isIntegerTy(1)) {
        res = DomainCertainty::NotProven;
      } else {
        res = classify(z->getOperand(0));
      }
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
        if (!bo->isExact()) {
          if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); sh && bo->getType()->isIntegerTy()) {
            unsigned bw = bo->getType()->getIntegerBitWidth();
            if (bw >= 1 && sh->getValue() == llvm::APInt(sh->getBitWidth(), bw - 1)) {
              res = DomainCertainty::Proven;
            }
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
  bool lane0_undef = false;
  bool lane1_undef = false;
};

struct EvalValU64 {
  uint64_t val = 0;
  bool undef = false;
};

constexpr uint32_t kNoPhiBlockChoice = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kMaxPhiPreds = 8;

struct PhiBlockChoice {
  const llvm::BasicBlock* bb = nullptr;
  std::vector<const llvm::BasicBlock*> preds;
};

struct PhiNodeInfo {
  uint32_t block_choice_idx = kNoPhiBlockChoice;
  std::vector<const llvm::Value*> incoming;
};

enum class CompiledKind : uint8_t {
  Leaf,
  Phi,
  ConstInt,
  ConstZero,
  ConstVec,
  BinOp,
  Select,
  Cast,
  ICmp,
  ExtractElement,
  InsertElement,
  ShuffleVector,
};

struct CompiledNode {
  CompiledKind kind = CompiledKind::ConstInt;
  bool is_vec = false;
  uint8_t eval_flags = 0;
  uint8_t lane_idx = 0;
  unsigned elem_bits = 64;
  unsigned src_bits = 0;
  unsigned opc = 0;
  llvm::CmpInst::Predicate icmp_pred = llvm::CmpInst::BAD_ICMP_PREDICATE;
  uint32_t leaf_bit = 0;
  uint32_t block_choice_idx = kNoPhiBlockChoice;
  uint32_t incoming_begin = 0;
  uint32_t incoming_count = 0;
  int32_t op_idx[3] = {-1, -1, -1};
  int shuffle_mask[2] = {-1, -1};
  uint64_t const_u64 = 0;
  llvm::APInt lane0_ap{64, 0};
  llvm::APInt lane1_ap{64, 0};
  const llvm::Value* val = nullptr;
};

struct BooleanConePlan {
  DomainCertainty certainty = DomainCertainty::NotProven;
  std::vector<const llvm::Value*> topo;
  std::unordered_map<const llvm::Value*, uint32_t> leaf_bit;
  std::vector<const llvm::Value*> leaves;
  std::vector<PhiBlockChoice> phi_blocks;
  std::unordered_map<const llvm::PHINode*, PhiNodeInfo> phi_nodes;
  std::vector<CompiledNode> compiled;
  std::vector<int32_t> phi_incoming_indices;
  int32_t root_idx = -1;
  bool all_u64 = false;
  bool hit_cap = false;
  uint64_t total_assignments = 1;

  bool is_proven() const { return certainty == DomainCertainty::Proven; }
};

BooleanConePlan collect_boolean_cone_plan(const llvm::Value* root, bool strict_01, uint32_t max_leaves,
                                          const llvm::DominatorTree* caller_dt = nullptr) {
  BooleanConePlan plan;
  if (!root || !root->getType()->isIntegerTy()) return plan;
  unsigned root_bw = root->getType()->getIntegerBitWidth();
  if (root_bw == 0 || root_bw > kMaxEvalBits) return plan;
  max_leaves = std::min<uint32_t>(max_leaves, 14u);
  const uint64_t max_assignments = uint64_t{1} << max_leaves;

  BooleanClassifier bool_classifier;
  bool saw_cycle = false;
  bool saw_cap = false;

  auto is_proven_01 = [&](const llvm::Value* v) -> bool {
    DomainCertainty c = bool_classifier.classify(v);
    if (c == DomainCertainty::CycleAssumed) {
      saw_cycle = true;
    }
    return c == DomainCertainty::Proven;
  };

  // Pre-scan PHIs per BasicBlock in the cone so boolean PHIs sharing a block with
  // other cone PHIs expand in lockstep instead of becoming independent 0/1 leaves.
  std::unordered_map<const llvm::BasicBlock*, uint32_t> cone_phi_count;
  const llvm::Function* parent_fn = nullptr;
  if (auto* ri = llvm::dyn_cast<llvm::Instruction>(root)) {
    parent_fn = ri->getFunction();
  }
  std::unique_ptr<llvm::DominatorTree> owned_dt;
  const llvm::DominatorTree* dt = caller_dt;
  if (!dt && parent_fn && !parent_fn->isDeclaration() && !parent_fn->empty()) {
    owned_dt = std::make_unique<llvm::DominatorTree>(*const_cast<llvm::Function*>(parent_fn));
    dt = owned_dt.get();
  }
  std::unordered_map<const llvm::BasicBlock*, bool> lockstep_safe_cache;
  auto bb_allows_lockstep = [&](const llvm::BasicBlock* bb) -> bool {
    if (!dt) return false;
    if (auto it = lockstep_safe_cache.find(bb); it != lockstep_safe_cache.end()) return it->second;
    bool ok = is_lockstep_safe_block(bb, *dt);
    lockstep_safe_cache[bb] = ok;
    return ok;
  };
  {
    std::unordered_set<const llvm::Value*> scan_seen;
    std::vector<const llvm::Value*> scan_stack;
    scan_stack.push_back(root);
    constexpr size_t kMaxScanNodes = 512;
    while (!scan_stack.empty() && scan_seen.size() < kMaxScanNodes) {
      const llvm::Value* v = scan_stack.back();
      scan_stack.pop_back();
      if (!v || !scan_seen.insert(v).second) continue;
      bool iv = false;
      unsigned eb = 0;
      if (!is_supported_cone_type(v->getType(), iv, eb)) continue;
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        cone_phi_count[phi->getParent()] += 1;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          scan_stack.push_back(phi->getIncomingValue(i));
        }
      } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        if (llvm::isa<llvm::BinaryOperator>(inst) || llvm::isa<llvm::SelectInst>(inst) ||
            llvm::isa<llvm::CastInst>(inst) || llvm::isa<llvm::ICmpInst>(inst) ||
            llvm::isa<llvm::ExtractElementInst>(inst) || llvm::isa<llvm::InsertElementInst>(inst) ||
            llvm::isa<llvm::ShuffleVectorInst>(inst)) {
          for (const llvm::Value* op : inst->operands()) {
            scan_stack.push_back(op);
          }
        }
      }
    }
  }

  std::unordered_set<const llvm::Value*> visited;
  std::unordered_set<const llvm::Value*> active;
  std::unordered_map<const llvm::Value*, uint32_t> key_to_bit;
  std::vector<const llvm::Value*> leaf_nodes;
  std::unordered_map<const llvm::BasicBlock*, uint32_t> bb_to_choice_idx;
  std::vector<const llvm::PHINode*> phi_node_order;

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
    if (plan.leaves.size() >= max_leaves || plan.total_assignments > max_assignments / 2) {
      saw_cap = true;
      return false;
    }
    uint32_t bit = static_cast<uint32_t>(plan.leaves.size());
    key_to_bit[key] = bit;
    plan.leaves.push_back(key);
    plan.leaf_bit[v] = bit;
    leaf_nodes.push_back(v);
    plan.total_assignments *= 2;
    return true;
  };

  struct SaveState {
    size_t topo = 0;
    size_t leaves = 0;
    size_t leaf_nodes = 0;
    size_t phi_blocks = 0;
    size_t phi_nodes = 0;
    uint64_t total_assignments = 1;
  };

  auto save = [&]() -> SaveState {
    return {plan.topo.size(),       plan.leaves.size(),    leaf_nodes.size(),
            plan.phi_blocks.size(), phi_node_order.size(), plan.total_assignments};
  };

  auto rollback = [&](const SaveState& st) {
    for (size_t i = st.topo; i < plan.topo.size(); ++i) {
      visited.erase(plan.topo[i]);
    }
    plan.topo.resize(st.topo);
    for (size_t i = st.leaf_nodes; i < leaf_nodes.size(); ++i) {
      plan.leaf_bit.erase(leaf_nodes[i]);
    }
    leaf_nodes.resize(st.leaf_nodes);
    for (size_t i = st.leaves; i < plan.leaves.size(); ++i) {
      key_to_bit.erase(plan.leaves[i]);
    }
    plan.leaves.resize(st.leaves);
    for (size_t i = st.phi_nodes; i < phi_node_order.size(); ++i) {
      plan.phi_nodes.erase(phi_node_order[i]);
    }
    phi_node_order.resize(st.phi_nodes);
    for (size_t i = st.phi_blocks; i < plan.phi_blocks.size(); ++i) {
      bb_to_choice_idx.erase(plan.phi_blocks[i].bb);
    }
    plan.phi_blocks.resize(st.phi_blocks);
    plan.total_assignments = st.total_assignments;
  };

  std::function<bool(const llvm::Value*)> collect = [&](const llvm::Value* cur) -> bool {
    if (!cur || llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur)) return false;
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
        llvm::isa<llvm::ConstantAggregateZero>(cur)) {
      ok = true;
    } else if (auto* cv = llvm::dyn_cast<llvm::ConstantVector>(cur)) {
      ok = cv->getNumOperands() == 2 && llvm::isa<llvm::ConstantInt>(cv->getOperand(0)) &&
           llvm::isa<llvm::ConstantInt>(cv->getOperand(1));
    } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      const bool phi_is_bool = !is_vec && is_proven_01(cur);
      const bool bb_safe = bb_allows_lockstep(phi->getParent());
      const bool correlated_block =
          bb_safe && (bb_to_choice_idx.contains(phi->getParent()) || cone_phi_count[phi->getParent()] >= 2);
      const bool try_structural = bb_safe && (!phi_is_bool || correlated_block);
      if (try_structural && phi->getNumIncomingValues() > 0) {
        SaveState saved = save();
        bool saved_saw_cycle = saw_cycle;
        const llvm::BasicBlock* bb = phi->getParent();

        std::vector<const llvm::BasicBlock*> distinct_preds;
        std::unordered_map<const llvm::BasicBlock*, const llvm::Value*> pred_to_val;
        bool edges_ok = true;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          const llvm::BasicBlock* pb = phi->getIncomingBlock(i);
          const llvm::Value* iv = phi->getIncomingValue(i);
          if (!pb || !iv) {
            edges_ok = false;
            break;
          }
          auto [it, inserted] = pred_to_val.emplace(pb, iv);
          if (inserted) {
            distinct_preds.push_back(pb);
          } else if (it->second != iv) {
            edges_ok = false;
            break;
          }
        }

        if (edges_ok && !distinct_preds.empty()) {
          PhiNodeInfo info;
          bool all_same = true;
          const llvm::Value* first_val = pred_to_val.at(distinct_preds[0]);
          for (size_t i = 1; i < distinct_preds.size(); ++i) {
            if (pred_to_val.at(distinct_preds[i]) != first_val) {
              all_same = false;
              break;
            }
          }

          if (distinct_preds.size() == 1 || all_same) {
            info.block_choice_idx = kNoPhiBlockChoice;
            info.incoming.push_back(first_val);
            if (collect(first_val)) {
              plan.phi_nodes.emplace(phi, std::move(info));
              phi_node_order.push_back(phi);
              ok = true;
            }
          } else if (distinct_preds.size() <= kMaxPhiPreds) {
            uint32_t choice_idx = kNoPhiBlockChoice;
            bool choice_ok = true;
            if (auto bbit = bb_to_choice_idx.find(bb); bbit != bb_to_choice_idx.end()) {
              choice_idx = bbit->second;
              const auto& canon_preds = plan.phi_blocks[choice_idx].preds;
              if (canon_preds.size() != distinct_preds.size()) {
                choice_ok = false;
              } else {
                info.incoming.reserve(canon_preds.size());
                for (const llvm::BasicBlock* cp : canon_preds) {
                  auto vit = pred_to_val.find(cp);
                  if (vit == pred_to_val.end()) {
                    choice_ok = false;
                    break;
                  }
                  info.incoming.push_back(vit->second);
                }
              }
            } else {
              const uint64_t m = distinct_preds.size();
              if (plan.total_assignments <= max_assignments / m) {
                choice_idx = static_cast<uint32_t>(plan.phi_blocks.size());
                bb_to_choice_idx[bb] = choice_idx;
                plan.phi_blocks.push_back(PhiBlockChoice{bb, distinct_preds});
                plan.total_assignments *= m;
                info.incoming.reserve(distinct_preds.size());
                for (const llvm::BasicBlock* cp : distinct_preds) {
                  info.incoming.push_back(pred_to_val.at(cp));
                }
              } else {
                saw_cap = true;
                choice_ok = false;
              }
            }

            if (choice_ok) {
              bool inc_ok = true;
              for (const llvm::Value* iv : info.incoming) {
                if (!collect(iv)) {
                  inc_ok = false;
                  break;
                }
              }
              if (inc_ok) {
                info.block_choice_idx = choice_idx;
                plan.phi_nodes.emplace(phi, std::move(info));
                phi_node_order.push_back(phi);
                ok = true;
              }
            }
          }
        }

        if (!ok) {
          rollback(saved);
          if (!is_vec && (!strict_01 || phi_is_bool) && register_leaf(cur)) {
            saw_cycle = saved_saw_cycle;
            ok = true;
          }
        }
      } else if (!is_vec && (!strict_01 || phi_is_bool)) {
        ok = register_leaf(cur);
      }
      if (!ok && !bb_safe) {
        std::unordered_set<const llvm::Value*> cyc_seen;
        std::vector<const llvm::Value*> cyc_stack;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          cyc_stack.push_back(phi->getIncomingValue(i));
        }
        constexpr size_t kMaxCycWalk = 256;
        while (!cyc_stack.empty() && cyc_seen.size() < kMaxCycWalk) {
          const llvm::Value* v = cyc_stack.back();
          cyc_stack.pop_back();
          if (!v) continue;
          if (v == phi || active.contains(v)) {
            saw_cycle = true;
            break;
          }
          if (!cyc_seen.insert(v).second) continue;
          if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
            if (llvm::isa<llvm::CallBase>(inst)) continue;
            for (const llvm::Value* op : inst->operands()) {
              if (op && !llvm::isa<llvm::BasicBlock>(op)) cyc_stack.push_back(op);
            }
          }
        }
      }
    } else if (!is_vec &&
               (llvm::isa<llvm::Argument>(cur) || llvm::isa<llvm::LoadInst>(cur) || llvm::isa<llvm::CallBase>(cur)) &&
               is_proven_01(cur)) {
      ok = register_leaf(cur);
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur)) {
      if (!is_vec) {
        if (ic->getOperand(0)->getType()->isIntegerTy()) {
          SaveState saved = save();
          bool saved_saw_cycle = saw_cycle;
          if (collect(ic->getOperand(0)) && collect(ic->getOperand(1))) {
            ok = true;
          } else {
            rollback(saved);
            if (register_leaf(cur)) {
              saw_cycle = saved_saw_cycle;
              ok = true;
            }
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
        SaveState saved = save();
        bool saved_saw_cycle = saw_cycle;
        if (collect(bo->getOperand(0)) && collect(bo->getOperand(1))) {
          ok = true;
        } else {
          rollback(saved);
          if (!is_vec && is_proven_01(cur) && register_leaf(cur)) {
            saw_cycle = saved_saw_cycle;
            ok = true;
          }
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      SaveState saved = save();
      bool saved_saw_cycle = saw_cycle;
      if (collect(sel->getCondition()) && collect(sel->getTrueValue()) && collect(sel->getFalseValue())) {
        ok = true;
      } else {
        rollback(saved);
        if (!is_vec && is_proven_01(cur) && register_leaf(cur)) {
          saw_cycle = saved_saw_cycle;
          ok = true;
        }
      }
    } else if (auto* ci_cast = llvm::dyn_cast<llvm::CastInst>(cur)) {
      auto opc = ci_cast->getOpcode();
      if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc) {
        SaveState saved = save();
        bool saved_saw_cycle = saw_cycle;
        if (collect(ci_cast->getOperand(0))) {
          ok = true;
        } else {
          rollback(saved);
          if (!is_vec && is_proven_01(cur) && register_leaf(cur)) {
            saw_cycle = saved_saw_cycle;
            ok = true;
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
    plan.hit_cap = saw_cap;
    return plan;
  }

  std::unordered_map<const llvm::Value*, int32_t> val_to_idx;
  val_to_idx.reserve(plan.topo.size() * 2);
  for (size_t i = 0; i < plan.topo.size(); ++i) {
    val_to_idx.emplace(plan.topo[i], static_cast<int32_t>(i));
  }
  plan.root_idx = val_to_idx.at(root);
  plan.all_u64 = true;
  plan.compiled.reserve(plan.topo.size());

  for (const llvm::Value* cur : plan.topo) {
    bool is_vec = false;
    unsigned bw = 0;
    is_supported_cone_type(cur->getType(), is_vec, bw);
    if (is_vec || bw > 64) {
      plan.all_u64 = false;
    }

    CompiledNode cn;
    cn.is_vec = is_vec;
    cn.elem_bits = bw;
    cn.val = cur;

    if (auto lit = plan.leaf_bit.find(cur); lit != plan.leaf_bit.end()) {
      cn.kind = CompiledKind::Leaf;
      cn.leaf_bit = lit->second;
    } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      cn.kind = CompiledKind::Phi;
      const PhiNodeInfo& pinfo = plan.phi_nodes.at(phi);
      cn.block_choice_idx = pinfo.block_choice_idx;
      cn.incoming_begin = static_cast<uint32_t>(plan.phi_incoming_indices.size());
      cn.incoming_count = static_cast<uint32_t>(pinfo.incoming.size());
      for (const llvm::Value* iv : pinfo.incoming) {
        plan.phi_incoming_indices.push_back(val_to_idx.at(iv));
      }
    } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
      cn.kind = CompiledKind::ConstInt;
      if (bw <= 64) {
        cn.const_u64 = ci->getValue().getZExtValue();
      }
      cn.lane0_ap = ci->getValue();
    } else if (llvm::isa<llvm::ConstantAggregateZero>(cur)) {
      cn.kind = CompiledKind::ConstZero;
      cn.lane0_ap = llvm::APInt(bw, 0);
      cn.lane1_ap = llvm::APInt(bw, 0);
    } else if (auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(cur)) {
      cn.kind = CompiledKind::ConstVec;
      cn.lane0_ap = cdv->getElementAsAPInt(0);
      cn.lane1_ap = cdv->getElementAsAPInt(1);
    } else if (auto* cv = llvm::dyn_cast<llvm::ConstantVector>(cur)) {
      cn.kind = CompiledKind::ConstVec;
      auto get_c = [&](unsigned i) {
        if (auto* e = llvm::dyn_cast<llvm::ConstantInt>(cv->getOperand(i))) return e->getValue();
        return llvm::APInt(bw, 0);
      };
      cn.lane0_ap = get_c(0);
      cn.lane1_ap = get_c(1);
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      cn.kind = CompiledKind::BinOp;
      cn.opc = bo->getOpcode();
      cn.eval_flags = ir::extract_binop_flags(bo);
      cn.op_idx[0] = val_to_idx.at(bo->getOperand(0));
      cn.op_idx[1] = val_to_idx.at(bo->getOperand(1));
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      cn.kind = CompiledKind::Select;
      cn.op_idx[0] = val_to_idx.at(sel->getCondition());
      cn.op_idx[1] = val_to_idx.at(sel->getTrueValue());
      cn.op_idx[2] = val_to_idx.at(sel->getFalseValue());
    } else if (auto* ci_cast = llvm::dyn_cast<llvm::CastInst>(cur)) {
      cn.kind = CompiledKind::Cast;
      cn.opc = ci_cast->getOpcode();
      cn.eval_flags = ir::extract_cast_flags(ci_cast);
      cn.src_bits = ci_cast->getSrcTy()->getScalarSizeInBits();
      cn.op_idx[0] = val_to_idx.at(ci_cast->getOperand(0));
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur)) {
      cn.kind = CompiledKind::ICmp;
      cn.icmp_pred = ic->getPredicate();
      cn.src_bits = ic->getOperand(0)->getType()->getIntegerBitWidth();
      cn.op_idx[0] = val_to_idx.at(ic->getOperand(0));
      cn.op_idx[1] = val_to_idx.at(ic->getOperand(1));
    } else if (auto* ee = llvm::dyn_cast<llvm::ExtractElementInst>(cur)) {
      cn.kind = CompiledKind::ExtractElement;
      cn.op_idx[0] = val_to_idx.at(ee->getVectorOperand());
      cn.lane_idx = llvm::cast<llvm::ConstantInt>(ee->getIndexOperand())->getValue().isZero() ? 0 : 1;
    } else if (auto* ie = llvm::dyn_cast<llvm::InsertElementInst>(cur)) {
      cn.kind = CompiledKind::InsertElement;
      auto it0 = val_to_idx.find(ie->getOperand(0));
      cn.op_idx[0] = (it0 != val_to_idx.end()) ? it0->second : -1;
      cn.op_idx[1] = val_to_idx.at(ie->getOperand(1));
      cn.lane_idx = llvm::cast<llvm::ConstantInt>(ie->getOperand(2))->getValue().isZero() ? 0 : 1;
    } else if (auto* sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(cur)) {
      cn.kind = CompiledKind::ShuffleVector;
      auto it0 = val_to_idx.find(sv->getOperand(0));
      auto it1 = val_to_idx.find(sv->getOperand(1));
      cn.op_idx[0] = (it0 != val_to_idx.end()) ? it0->second : -1;
      cn.op_idx[1] = (it1 != val_to_idx.end()) ? it1->second : -1;
      cn.shuffle_mask[0] = sv->getMaskValue(0);
      cn.shuffle_mask[1] = sv->getMaskValue(1);
    }

    plan.compiled.push_back(std::move(cn));
  }

  plan.certainty = DomainCertainty::Proven;
  return plan;
}

void decode_assignment(const BooleanConePlan& plan, uint64_t assign_idx, uint32_t& leaf_mask,
                       std::vector<uint32_t>& phi_choices) {
  const uint32_t k = static_cast<uint32_t>(plan.leaves.size());
  uint64_t rem = assign_idx;
  leaf_mask = (k == 0) ? 0u : static_cast<uint32_t>(rem & ((uint64_t{1} << k) - 1));
  rem >>= k;
  phi_choices.resize(plan.phi_blocks.size());
  for (size_t p = 0; p < plan.phi_blocks.size(); ++p) {
    const uint64_t m = plan.phi_blocks[p].preds.size();
    phi_choices[p] = static_cast<uint32_t>(rem % m);
    rem /= m;
  }
}

void eval_cone_assignment_u64(const BooleanConePlan& plan, uint64_t assign_idx, std::vector<uint32_t>& phi_choices,
                              std::vector<EvalValU64>& env, bool* saw_overshift = nullptr) {
  uint32_t leaf_mask = 0;
  decode_assignment(plan, assign_idx, leaf_mask, phi_choices);
  env.resize(plan.compiled.size());

  for (size_t idx = 0; idx < plan.compiled.size(); ++idx) {
    const CompiledNode& cn = plan.compiled[idx];
    EvalValU64 ev;
    switch (cn.kind) {
      case CompiledKind::Leaf:
        ev.val = (leaf_mask >> cn.leaf_bit) & 1u;
        break;
      case CompiledKind::Phi: {
        const uint32_t cidx = (cn.block_choice_idx == kNoPhiBlockChoice) ? 0u : phi_choices[cn.block_choice_idx];
        ev = env[static_cast<size_t>(plan.phi_incoming_indices[cn.incoming_begin + cidx])];
        break;
      }
      case CompiledKind::ConstInt:
        ev.val = cn.const_u64;
        break;
      case CompiledKind::BinOp: {
        const EvalValU64& a = env[static_cast<size_t>(cn.op_idx[0])];
        const EvalValU64& b = env[static_cast<size_t>(cn.op_idx[1])];
        const bool l0_undef = a.undef || b.undef;
        auto r =
            ir::eval_binary_u64(cn.opc, cn.eval_flags, cn.elem_bits, a.val, b.val, l0_undef ? nullptr : saw_overshift);
        ev.undef = l0_undef || !r.has_value();
        ev.val = r.value_or(0);
        break;
      }
      case CompiledKind::Select: {
        const EvalValU64& c = env[static_cast<size_t>(cn.op_idx[0])];
        const EvalValU64& t = env[static_cast<size_t>(cn.op_idx[1])];
        const EvalValU64& f = env[static_cast<size_t>(cn.op_idx[2])];
        const bool cond_true = (c.val & 1u) != 0;
        ev.undef = c.undef || (cond_true ? t.undef : f.undef);
        ev.val = cond_true ? t.val : f.val;
        break;
      }
      case CompiledKind::Cast: {
        const EvalValU64& src = env[static_cast<size_t>(cn.op_idx[0])];
        auto r = ir::eval_cast_u64(cn.opc, cn.eval_flags, cn.src_bits, cn.elem_bits, src.val);
        ev.undef = src.undef || !r.has_value();
        ev.val = r.value_or(0);
        break;
      }
      case CompiledKind::ICmp: {
        const EvalValU64& a = env[static_cast<size_t>(cn.op_idx[0])];
        const EvalValU64& b = env[static_cast<size_t>(cn.op_idx[1])];
        ev.undef = a.undef || b.undef;
        ev.val = ir::eval_icmp_u64(cn.icmp_pred, cn.src_bits, a.val, b.val) ? 1u : 0u;
        break;
      }
      default:
        ev.undef = true;
        break;
    }
    env[idx] = ev;
  }
}

void eval_cone_assignment(const BooleanConePlan& plan, uint64_t assign_idx, std::vector<uint32_t>& phi_choices,
                          std::vector<EvalVal>& env, bool* saw_overshift = nullptr, bool* saw_undef_lane = nullptr) {
  uint32_t leaf_mask = 0;
  decode_assignment(plan, assign_idx, leaf_mask, phi_choices);
  env.resize(plan.compiled.size());

  for (size_t idx = 0; idx < plan.compiled.size(); ++idx) {
    const CompiledNode& cn = plan.compiled[idx];
    const unsigned bw = cn.elem_bits;
    EvalVal ev;
    ev.is_vec = cn.is_vec;
    ev.elem_bits = bw;

    switch (cn.kind) {
      case CompiledKind::Leaf: {
        const uint64_t bit = (leaf_mask >> cn.leaf_bit) & 1u;
        ev.lane0 = llvm::APInt(bw, bit);
        break;
      }
      case CompiledKind::Phi: {
        const uint32_t cidx = (cn.block_choice_idx == kNoPhiBlockChoice) ? 0u : phi_choices[cn.block_choice_idx];
        ev = env[static_cast<size_t>(plan.phi_incoming_indices[cn.incoming_begin + cidx])];
        break;
      }
      case CompiledKind::ConstInt:
        ev.lane0 = cn.lane0_ap;
        break;
      case CompiledKind::ConstZero:
      case CompiledKind::ConstVec:
        ev.lane0 = cn.lane0_ap;
        ev.lane1 = cn.lane1_ap;
        break;
      case CompiledKind::BinOp: {
        const EvalVal& a = env[static_cast<size_t>(cn.op_idx[0])];
        const EvalVal& b = env[static_cast<size_t>(cn.op_idx[1])];
        const auto* bo = llvm::cast<llvm::BinaryOperator>(cn.val);
        const bool l0_undef = a.lane0_undef || b.lane0_undef;
        auto r0 = ir::eval_binary_inst(*bo, a.lane0, b.lane0, l0_undef ? nullptr : saw_overshift);
        ev.lane0_undef = l0_undef || !r0.has_value();
        ev.lane0 = r0.value_or(llvm::APInt(bw, 0));
        if (cn.is_vec) {
          const bool l1_undef = a.lane1_undef || b.lane1_undef;
          auto r1 = ir::eval_binary_inst(*bo, a.lane1, b.lane1, l1_undef ? nullptr : saw_overshift);
          ev.lane1_undef = l1_undef || !r1.has_value();
          ev.lane1 = r1.value_or(llvm::APInt(bw, 0));
        }
        break;
      }
      case CompiledKind::Select: {
        const EvalVal& c = env[static_cast<size_t>(cn.op_idx[0])];
        const EvalVal& t = env[static_cast<size_t>(cn.op_idx[1])];
        const EvalVal& f = env[static_cast<size_t>(cn.op_idx[2])];
        ev.lane0_undef = c.lane0_undef || (!c.lane0.isZero() ? t.lane0_undef : f.lane0_undef);
        ev.lane0 = !c.lane0.isZero() ? t.lane0 : f.lane0;
        if (cn.is_vec) {
          const bool c1_undef = c.is_vec ? c.lane1_undef : c.lane0_undef;
          const bool c1 = c.is_vec ? !c.lane1.isZero() : !c.lane0.isZero();
          ev.lane1_undef = c1_undef || (c1 ? t.lane1_undef : f.lane1_undef);
          ev.lane1 = c1 ? t.lane1 : f.lane1;
        }
        break;
      }
      case CompiledKind::Cast: {
        const EvalVal& src = env[static_cast<size_t>(cn.op_idx[0])];
        const auto* ci_cast = llvm::cast<llvm::CastInst>(cn.val);
        auto r0 = ir::eval_cast_inst(*ci_cast, src.lane0, bw);
        ev.lane0_undef = src.lane0_undef || !r0.has_value();
        ev.lane0 = r0.value_or(llvm::APInt(bw, 0));
        if (cn.is_vec) {
          auto r1 = ir::eval_cast_inst(*ci_cast, src.lane1, bw);
          ev.lane1_undef = src.lane1_undef || !r1.has_value();
          ev.lane1 = r1.value_or(llvm::APInt(bw, 0));
        }
        break;
      }
      case CompiledKind::ICmp: {
        const EvalVal& a = env[static_cast<size_t>(cn.op_idx[0])];
        const EvalVal& b = env[static_cast<size_t>(cn.op_idx[1])];
        ev.lane0_undef = a.lane0_undef || b.lane0_undef;
        const bool cmp = ir::eval_icmp_op(cn.icmp_pred, a.lane0, b.lane0);
        ev.lane0 = llvm::APInt(1, cmp ? 1u : 0u);
        break;
      }
      case CompiledKind::ExtractElement: {
        const EvalVal& vec = env[static_cast<size_t>(cn.op_idx[0])];
        const bool is_lane0 = (cn.lane_idx == 0);
        ev.lane0 = is_lane0 ? vec.lane0 : vec.lane1;
        ev.lane0_undef = is_lane0 ? vec.lane0_undef : vec.lane1_undef;
        if (ev.lane0_undef && saw_undef_lane) {
          *saw_undef_lane = true;
        }
        break;
      }
      case CompiledKind::InsertElement: {
        if (cn.op_idx[0] >= 0) {
          const EvalVal& base = env[static_cast<size_t>(cn.op_idx[0])];
          ev.lane0 = base.lane0;
          ev.lane1 = base.lane1;
          ev.lane0_undef = base.lane0_undef;
          ev.lane1_undef = base.lane1_undef;
        } else {
          ev.lane0 = llvm::APInt(bw, 0);
          ev.lane1 = llvm::APInt(bw, 0);
          ev.lane0_undef = true;
          ev.lane1_undef = true;
        }
        const EvalVal& elem = env[static_cast<size_t>(cn.op_idx[1])];
        if (cn.lane_idx == 0) {
          ev.lane0 = elem.lane0;
          ev.lane0_undef = elem.lane0_undef;
        } else {
          ev.lane1 = elem.lane0;
          ev.lane1_undef = elem.lane0_undef;
        }
        break;
      }
      case CompiledKind::ShuffleVector: {
        auto read_lane = [&](int mask_idx, bool& out_undef) -> llvm::APInt {
          if (mask_idx < 0) {
            out_undef = true;
            return llvm::APInt(bw, 0);
          }
          const int32_t src_idx = (mask_idx < 2) ? cn.op_idx[0] : cn.op_idx[1];
          if (src_idx < 0) {
            out_undef = true;
            return llvm::APInt(bw, 0);
          }
          const EvalVal& sv_src = env[static_cast<size_t>(src_idx)];
          const bool l0 = (mask_idx & 1) == 0;
          out_undef = l0 ? sv_src.lane0_undef : sv_src.lane1_undef;
          return l0 ? sv_src.lane0 : sv_src.lane1;
        };
        ev.lane0 = read_lane(cn.shuffle_mask[0], ev.lane0_undef);
        ev.lane1 = read_lane(cn.shuffle_mask[1], ev.lane1_undef);
        break;
      }
    }
    env[idx] = std::move(ev);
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
    } else if (auto* ca = llvm::dyn_cast<llvm::ConstantAggregate>(cur)) {
      for (const llvm::Value* op : ca->operands()) {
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

bool cone_has_unsafe_undef_poison_or_freeze(const BooleanConePlan& plan) {
  for (const llvm::Value* cur : plan.topo) {
    if (llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur) || llvm::isa<llvm::FreezeInst>(cur)) {
      return true;
    }
    if (plan.leaf_bit.contains(cur) && has_undef_poison_or_freeze(cur)) {
      return true;
    }
  }
  return false;
}

FiniteTargets eval_boolean_cone(const llvm::Value* root, bool strict_01, uint32_t max_leaves, uint32_t max_targets,
                                bool reject_undef_poison_freeze, const llvm::DominatorTree* dt) {
  FiniteTargets out;
  BooleanConePlan plan = collect_boolean_cone_plan(root, strict_01, max_leaves, dt);
  if (!plan.is_proven()) {
    out.certainty = plan.certainty;
    out.hit_cap = plan.hit_cap;
    return out;
  }
  if (reject_undef_poison_freeze && cone_has_unsafe_undef_poison_or_freeze(plan)) {
    return out;
  }

  const uint64_t num_assignments = plan.total_assignments;
  std::vector<uint32_t> phi_choices;
  bool saw_overshift = false;
  bool saw_undef_lane = false;

  if (plan.all_u64) {
    const unsigned root_bw = root->getType()->getIntegerBitWidth();
    std::vector<uint64_t> raw_vals;
    raw_vals.reserve(static_cast<size_t>(num_assignments));
    std::vector<EvalValU64> env(plan.compiled.size());
    for (uint64_t idx = 0; idx < num_assignments; ++idx) {
      eval_cone_assignment_u64(plan, idx, phi_choices, env, &saw_overshift);
      const EvalValU64& root_ev = env[static_cast<size_t>(plan.root_idx)];
      if (saw_overshift || root_ev.undef) {
        return out;
      }
      raw_vals.push_back(root_ev.val);
    }
    std::sort(raw_vals.begin(), raw_vals.end());
    raw_vals.erase(std::unique(raw_vals.begin(), raw_vals.end()), raw_vals.end());
    if (max_targets > 0 && raw_vals.size() > max_targets) {
      out.certainty = DomainCertainty::NotProven;
      out.hit_cap = true;
      return out;
    }
    out.values.reserve(raw_vals.size());
    for (uint64_t v : raw_vals) {
      out.values.push_back(llvm::APInt(root_bw, v));
    }
  } else {
    out.values.reserve(static_cast<size_t>(num_assignments));
    std::vector<EvalVal> env(plan.compiled.size());
    for (uint64_t idx = 0; idx < num_assignments; ++idx) {
      eval_cone_assignment(plan, idx, phi_choices, env, &saw_overshift, &saw_undef_lane);
      const EvalVal& root_ev = env[static_cast<size_t>(plan.root_idx)];
      if (saw_overshift || saw_undef_lane || root_ev.lane0_undef) {
        out.values.clear();
        return out;
      }
      out.values.push_back(root_ev.lane0);
    }

    sort_and_dedup(out.values);
    if (max_targets > 0 && out.values.size() > max_targets) {
      out.values.clear();
      out.certainty = DomainCertainty::NotProven;
      out.hit_cap = true;
      return out;
    }
  }

  out.certainty = DomainCertainty::Proven;
  populate_constants(out, root);
  return out;
}

BooleanConeImplications analyze_boolean_cone_implications(
    const llvm::Value* root, uint32_t num_buckets, const std::function<int32_t(const llvm::APInt&)>& classify_output,
    uint32_t max_leaves, const llvm::DominatorTree* dt) {
  BooleanConeImplications out;
  if (!root || num_buckets == 0 || !classify_output || !root->getType()->isIntegerTy()) {
    return out;
  }
  max_leaves = std::min<uint32_t>(max_leaves, 12u);

  BooleanConePlan plan = collect_boolean_cone_plan(root, /*strict_01=*/true, max_leaves, dt);
  if (!plan.is_proven()) {
    out.certainty = plan.certainty;
    return out;
  }

  if (cone_has_unsafe_undef_poison_or_freeze(plan)) {
    return out;
  }

  std::vector<const llvm::Value*> scalar_nodes;
  std::vector<size_t> scalar_node_indices;
  scalar_nodes.reserve(plan.topo.size());
  scalar_node_indices.reserve(plan.topo.size());
  for (size_t i = 0; i < plan.topo.size(); ++i) {
    const llvm::Value* cur = plan.topo[i];
    if (!llvm::isa<llvm::Constant>(cur) && cur->getType()->isIntegerTy()) {
      scalar_nodes.push_back(cur);
      scalar_node_indices.push_back(i);
    }
  }

  const uint64_t num_assignments = plan.total_assignments;
  std::vector<uint32_t> phi_choices;
  bool saw_overshift = false;
  bool saw_undef_lane = false;

  const bool record_tt = plan.phi_blocks.empty() && plan.leaves.size() <= 4;
  auto populate_cone_meta = [&]() {
    out.has_truth_table = record_tt;
    out.leaf_keys = plan.leaves;
    for (const llvm::Value* cur : plan.topo) {
      if (auto lit = plan.leaf_bit.find(cur); lit != plan.leaf_bit.end()) {
        out.leaf_nodes.emplace_back(cur, lit->second);
      } else if (!llvm::isa<llvm::Constant>(cur)) {
        if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
          out.internal_insts.push_back(inst);
        }
      }
    }
    out.cone_inst_count = static_cast<uint32_t>(out.internal_insts.size());
  };

  if (plan.all_u64) {
    const unsigned root_bw = root->getType()->getIntegerBitWidth();
    struct RunningBucketU64 {
      bool any_sat = false;
      uint16_t row_mask = 0;
      std::vector<uint8_t> invariant;
      std::vector<uint64_t> values;
    };
    std::vector<RunningBucketU64> running(num_buckets);
    for (auto& rb : running) {
      rb.invariant.assign(scalar_nodes.size(), 0);
      rb.values.assign(scalar_nodes.size(), 0);
    }
    std::vector<EvalValU64> env(plan.compiled.size());
    for (uint64_t idx = 0; idx < num_assignments; ++idx) {
      eval_cone_assignment_u64(plan, idx, phi_choices, env, &saw_overshift);
      const EvalValU64& root_ev = env[static_cast<size_t>(plan.root_idx)];
      if (saw_overshift || root_ev.undef) {
        return out;
      }
      int32_t bidx = classify_output(llvm::APInt(root_bw, root_ev.val));
      if (bidx < 0 || static_cast<uint32_t>(bidx) >= num_buckets) continue;
      RunningBucketU64& rb = running[static_cast<uint32_t>(bidx)];
      if (record_tt) {
        rb.row_mask = static_cast<uint16_t>(rb.row_mask | (uint16_t{1} << idx));
      }
      if (!rb.any_sat) {
        rb.any_sat = true;
        for (size_t j = 0; j < scalar_node_indices.size(); ++j) {
          const EvalValU64& sev = env[scalar_node_indices[j]];
          if (!sev.undef) {
            rb.invariant[j] = 1;
            rb.values[j] = sev.val;
          }
        }
      } else {
        for (size_t j = 0; j < scalar_node_indices.size(); ++j) {
          if (!rb.invariant[j]) continue;
          const EvalValU64& sev = env[scalar_node_indices[j]];
          if (sev.undef || rb.values[j] != sev.val) {
            rb.invariant[j] = 0;
          }
        }
      }
    }

    out.buckets.resize(num_buckets);
    for (uint32_t b = 0; b < num_buckets; ++b) {
      out.buckets[b].reachable = running[b].any_sat;
      out.buckets[b].active_row_mask = running[b].row_mask;
      if (!running[b].any_sat) continue;
      for (size_t j = 0; j < scalar_nodes.size(); ++j) {
        if (running[b].invariant[j]) {
          const unsigned nbw = scalar_nodes[j]->getType()->getIntegerBitWidth();
          out.buckets[b].implied_consts.emplace_back(scalar_nodes[j], llvm::APInt(nbw, running[b].values[j]));
        }
      }
    }
    populate_cone_meta();
    out.certainty = DomainCertainty::Proven;
    return out;
  }

  struct RunningBucket {
    bool any_sat = false;
    uint16_t row_mask = 0;
    std::vector<uint8_t> invariant;
    std::vector<llvm::APInt> values;
  };
  std::vector<RunningBucket> running(num_buckets);
  for (auto& rb : running) {
    rb.invariant.assign(scalar_nodes.size(), 0);
    rb.values.resize(scalar_nodes.size());
  }

  std::vector<EvalVal> env(plan.compiled.size());
  for (uint64_t idx = 0; idx < num_assignments; ++idx) {
    eval_cone_assignment(plan, idx, phi_choices, env, &saw_overshift, &saw_undef_lane);
    const EvalVal& root_ev = env[static_cast<size_t>(plan.root_idx)];
    if (saw_overshift || saw_undef_lane || root_ev.lane0_undef) {
      return out;
    }
    int32_t bidx = classify_output(root_ev.lane0);
    if (bidx < 0 || static_cast<uint32_t>(bidx) >= num_buckets) continue;
    RunningBucket& rb = running[static_cast<uint32_t>(bidx)];
    if (record_tt) {
      rb.row_mask = static_cast<uint16_t>(rb.row_mask | (uint16_t{1} << idx));
    }
    if (!rb.any_sat) {
      rb.any_sat = true;
      for (size_t j = 0; j < scalar_node_indices.size(); ++j) {
        const EvalVal& sev = env[scalar_node_indices[j]];
        if (!sev.lane0_undef) {
          rb.invariant[j] = 1;
          rb.values[j] = sev.lane0;
        }
      }
    } else {
      for (size_t j = 0; j < scalar_node_indices.size(); ++j) {
        if (!rb.invariant[j]) continue;
        const EvalVal& sev = env[scalar_node_indices[j]];
        if (sev.lane0_undef || rb.values[j] != sev.lane0) {
          rb.invariant[j] = 0;
        }
      }
    }
  }

  out.buckets.resize(num_buckets);
  for (uint32_t b = 0; b < num_buckets; ++b) {
    out.buckets[b].reachable = running[b].any_sat;
    out.buckets[b].active_row_mask = running[b].row_mask;
    if (!running[b].any_sat) continue;
    for (size_t j = 0; j < scalar_nodes.size(); ++j) {
      if (running[b].invariant[j]) {
        out.buckets[b].implied_consts.emplace_back(scalar_nodes[j], std::move(running[b].values[j]));
      }
    }
  }
  populate_cone_meta();
  out.certainty = DomainCertainty::Proven;
  return out;
}

RestrictedConeEval eval_boolean_cone_on_mask(const llvm::Value* expr,
                                             const std::vector<const llvm::Value*>& basis_leaf_keys,
                                             uint16_t active_row_mask, const llvm::DominatorTree* dt) {
  RestrictedConeEval out;
  if (!expr || !expr->getType()->isIntegerTy() || basis_leaf_keys.empty() || basis_leaf_keys.size() > 4) {
    return out;
  }
  const uint32_t basis_k = static_cast<uint32_t>(basis_leaf_keys.size());
  const uint32_t num_rows = uint32_t{1} << basis_k;
  const uint16_t valid_mask = static_cast<uint16_t>((uint32_t{1} << num_rows) - 1u);
  active_row_mask = static_cast<uint16_t>(active_row_mask & valid_mask);
  if (active_row_mask == 0) return out;

  BooleanConePlan plan = collect_boolean_cone_plan(expr, /*strict_01=*/true, basis_k, dt);
  if (!plan.is_proven() || !plan.phi_blocks.empty() || cone_has_unsafe_undef_poison_or_freeze(plan)) {
    return out;
  }

  llvm::SmallVector<uint32_t, 4> basis_bit;
  basis_bit.reserve(plan.leaves.size());
  for (const llvm::Value* lk : plan.leaves) {
    auto it = std::find(basis_leaf_keys.begin(), basis_leaf_keys.end(), lk);
    if (it == basis_leaf_keys.end()) return out;
    basis_bit.push_back(static_cast<uint32_t>(it - basis_leaf_keys.begin()));
  }

  std::vector<uint32_t> phi_choices;
  bool saw_overshift = false;
  bool saw_undef_lane = false;
  const unsigned root_bw = expr->getType()->getIntegerBitWidth();

  std::optional<llvm::APInt> unified;
  if (plan.all_u64) {
    std::vector<EvalValU64> env(plan.compiled.size());
    std::optional<uint64_t> unified_u64;
    for (uint32_t row = 0; row < (uint32_t{1} << basis_k); ++row) {
      if ((active_row_mask & (uint16_t{1} << row)) == 0) continue;
      uint64_t e_idx = 0;
      for (size_t j = 0; j < basis_bit.size(); ++j) {
        if ((row >> basis_bit[j]) & 1u) {
          e_idx |= (uint64_t{1} << j);
        }
      }
      eval_cone_assignment_u64(plan, e_idx, phi_choices, env, &saw_overshift);
      const EvalValU64& root_ev = env[static_cast<size_t>(plan.root_idx)];
      if (saw_overshift || root_ev.undef) return out;
      if (!unified_u64) {
        unified_u64 = root_ev.val;
      } else if (*unified_u64 != root_ev.val) {
        return out;
      }
    }
    if (!unified_u64) return out;
    unified = llvm::APInt(root_bw, *unified_u64);
  } else {
    std::vector<EvalVal> env(plan.compiled.size());
    for (uint32_t row = 0; row < (uint32_t{1} << basis_k); ++row) {
      if ((active_row_mask & (uint16_t{1} << row)) == 0) continue;
      uint64_t e_idx = 0;
      for (size_t j = 0; j < basis_bit.size(); ++j) {
        if ((row >> basis_bit[j]) & 1u) {
          e_idx |= (uint64_t{1} << j);
        }
      }
      eval_cone_assignment(plan, e_idx, phi_choices, env, &saw_overshift, &saw_undef_lane);
      const EvalVal& root_ev = env[static_cast<size_t>(plan.root_idx)];
      if (saw_overshift || saw_undef_lane || root_ev.lane0_undef) return out;
      if (!unified) {
        unified = root_ev.lane0;
      } else if (*unified != root_ev.lane0) {
        return out;
      }
    }
    if (!unified) return out;
  }

  out.constant = std::move(unified);
  for (const llvm::Value* cur : plan.topo) {
    if (auto lit = plan.leaf_bit.find(cur); lit != plan.leaf_bit.end()) {
      out.leaf_nodes.emplace_back(cur, basis_bit[lit->second]);
    } else if (!llvm::isa<llvm::Constant>(cur)) {
      if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
        out.internal_insts.push_back(inst);
      }
    }
  }
  return out;
}

FiniteTargets collect_finite_targets(const llvm::Value* root, const FiniteDomainOptions& opts) {
  FiniteTargets out;
  if (!root) return out;

  bool saw_cycle = false;
  bool saw_cap = false;
  if (root->getType()->isIntegerTy()) {
    FiniteTargets cone = eval_boolean_cone(root, opts.strict_01, opts.max_leaves, opts.max_targets,
                                           opts.reject_undef_poison_freeze, opts.dt);
    if (cone.certainty == DomainCertainty::Proven) {
      return cone;
    }
    if (cone.certainty == DomainCertainty::CycleAssumed) {
      saw_cycle = true;
    }
    if (cone.hit_cap) {
      saw_cap = true;
    }
  }

  if (!opts.allow_structural_fallback) {
    out.certainty = saw_cycle ? DomainCertainty::CycleAssumed : DomainCertainty::NotProven;
    out.hit_cap = saw_cap;
    return out;
  }

  if (opts.reject_undef_poison_freeze && has_undef_poison_or_freeze(root)) {
    return out;
  }

  struct StructuralRes {
    std::vector<llvm::APInt> values;
    DomainCertainty certainty = DomainCertainty::NotProven;
    bool hit_cap = false;
  };

  using EnvMap = llvm::DenseMap<const llvm::Value*, llvm::APInt>;
  using MemoMap = std::unordered_map<const llvm::Value*, StructuralRes>;

  constexpr size_t kMaxEnvBindings = 8;
  constexpr unsigned kMaxCondWalkDepth = 6;
  constexpr uint32_t kMaxEnvScopes = 64;

  const uint32_t max_targets = opts.max_targets == 0 ? 64u : opts.max_targets;
  std::unordered_set<const llvm::Value*> visiting;
  MemoMap root_memo;
  uint32_t env_scopes_used = 0;

  auto is_safe_binding_var = [&](const llvm::Value* v, const llvm::Instruction* ctx_inst) -> bool {
    if (!v || llvm::isa<llvm::Constant>(v) || !v->getType()->isIntegerTy()) return false;
    const unsigned bw = v->getType()->getIntegerBitWidth();
    if (bw == 0 || bw > kMaxEvalBits) return false;
    const llvm::DominatorTree* safe_dt =
        (opts.dt && ctx_inst && ctx_inst->getParent() && opts.dt->isReachableFromEntry(ctx_inst->getParent()))
            ? opts.dt
            : nullptr;
    return llvm::isGuaranteedNotToBeUndefOrPoison(v, /*AC=*/nullptr, ctx_inst, safe_dt);
  };

  auto extract_cond_bindings = [&](const llvm::SelectInst* ctx_sel, const llvm::Value* cond, bool want_true,
                                   const EnvMap& base_env, EnvMap& out_env, bool& out_added, bool& out_contradiction) {
    out_env = base_env;
    out_added = false;
    out_contradiction = false;

    auto add_binding = [&](const llvm::Value* var, const llvm::APInt& val) {
      if (out_contradiction || !is_safe_binding_var(var, ctx_sel)) return;
      if (var->getType()->getIntegerBitWidth() != val.getBitWidth()) return;
      if (auto it = out_env.find(var); it != out_env.end()) {
        if (it->second != val) {
          out_contradiction = true;
        }
        return;
      }
      if (out_env.size() >= kMaxEnvBindings) return;
      out_env.try_emplace(var, val);
      out_added = true;
    };

    std::function<void(const llvm::Value*, bool, unsigned)> walk = [&](const llvm::Value* c, bool wt, unsigned cdepth) {
      if (!c || cdepth > kMaxCondWalkDepth || out_contradiction) return;
      if (!c->getType()->isIntegerTy(1)) return;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(c)) {
        if (ci->isOne() != wt) out_contradiction = true;
        return;
      }
      if (llvm::isa<llvm::UndefValue>(c) || llvm::isa<llvm::PoisonValue>(c) || llvm::isa<llvm::FreezeInst>(c)) {
        return;
      }
      add_binding(c, llvm::APInt(1, wt ? 1 : 0));
      if (out_contradiction) return;

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(c)) {
        const unsigned opc = bo->getOpcode();
        if (opc == llvm::Instruction::Xor) {
          if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->isOne()) {
            walk(bo->getOperand(0), !wt, cdepth + 1);
            return;
          }
          if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0)); c0 && c0->isOne()) {
            walk(bo->getOperand(1), !wt, cdepth + 1);
            return;
          }
        } else if (opc == llvm::Instruction::And) {
          if (wt) {
            walk(bo->getOperand(0), true, cdepth + 1);
            walk(bo->getOperand(1), true, cdepth + 1);
          }
          return;
        } else if (opc == llvm::Instruction::Or) {
          if (!wt) {
            walk(bo->getOperand(0), false, cdepth + 1);
            walk(bo->getOperand(1), false, cdepth + 1);
          }
          return;
        }
      } else if (auto* sc_sel = llvm::dyn_cast<llvm::SelectInst>(c)) {
        if (!sc_sel->getCondition()->getType()->isIntegerTy(1)) return;
        const auto* st_ci = llvm::dyn_cast<llvm::ConstantInt>(sc_sel->getTrueValue());
        const auto* sf_ci = llvm::dyn_cast<llvm::ConstantInt>(sc_sel->getFalseValue());
        if (wt) {
          if (sf_ci && sf_ci->isZero()) {
            walk(sc_sel->getCondition(), true, cdepth + 1);
            walk(sc_sel->getTrueValue(), true, cdepth + 1);
          } else if (st_ci && st_ci->isZero()) {
            walk(sc_sel->getCondition(), false, cdepth + 1);
            walk(sc_sel->getFalseValue(), true, cdepth + 1);
          }
        } else {
          if (st_ci && st_ci->isOne()) {
            walk(sc_sel->getCondition(), false, cdepth + 1);
            walk(sc_sel->getFalseValue(), false, cdepth + 1);
          } else if (sf_ci && sf_ci->isOne()) {
            walk(sc_sel->getCondition(), true, cdepth + 1);
            walk(sc_sel->getTrueValue(), false, cdepth + 1);
          }
        }
        return;
      } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(c)) {
        if (!ic->isEquality() || !ic->getOperand(0)->getType()->isIntegerTy()) return;
        const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(0));
        const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(ic->getOperand(1));
        if (c0 && c1) {
          if (c0->getBitWidth() == c1->getBitWidth() &&
              ir::eval_icmp_op(ic->getPredicate(), c0->getValue(), c1->getValue()) != wt) {
            out_contradiction = true;
          }
          return;
        }
        const llvm::Value* var = nullptr;
        const llvm::ConstantInt* k_ci = nullptr;
        if (c1 && !llvm::isa<llvm::Constant>(ic->getOperand(0))) {
          var = ic->getOperand(0);
          k_ci = c1;
        } else if (c0 && !llvm::isa<llvm::Constant>(ic->getOperand(1))) {
          var = ic->getOperand(1);
          k_ci = c0;
        }
        if (!var || !k_ci) return;
        const bool implies_eq = (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ && wt) ||
                                (ic->getPredicate() == llvm::ICmpInst::ICMP_NE && !wt);
        if (implies_eq) {
          add_binding(var, k_ci->getValue());
          if (!out_contradiction && var->getType()->isIntegerTy(1)) {
            walk(var, k_ci->isOne(), cdepth + 1);
          }
        } else if (var->getType()->isIntegerTy(1)) {
          const bool var_val = !k_ci->isOne();
          add_binding(var, llvm::APInt(1, var_val ? 1 : 0));
          if (!out_contradiction) {
            walk(var, var_val, cdepth + 1);
          }
        }
      }
    };

    walk(cond, want_true, 0);
  };

  auto get_module = [&](const llvm::Value* cur) -> const llvm::Module* {
    if (const auto* inst = llvm::dyn_cast_or_null<llvm::Instruction>(cur)) {
      if (const llvm::Module* mod = inst->getModule()) return mod;
    }
    if (const auto* rinst = llvm::dyn_cast_or_null<llvm::Instruction>(root)) {
      if (const llvm::Module* mod = rinst->getModule()) return mod;
    }
    return nullptr;
  };
  auto get_ptr_bits = [&](const llvm::Value* cur, llvm::Type* ptr_ty) -> unsigned {
    if (const llvm::Module* mod = get_module(cur)) {
      return mod->getDataLayout().getPointerSizeInBits(ptr_ty->getPointerAddressSpace());
    }
    return 64;
  };

  std::function<StructuralRes(const llvm::Value*, uint32_t, const EnvMap&, MemoMap&)> rec =
      [&](const llvm::Value* cur, uint32_t depth, const EnvMap& env, MemoMap& memo) -> StructuralRes {
    StructuralRes res;
    if (!cur || depth > opts.max_depth) return res;
    if (auto mit = memo.find(cur); mit != memo.end()) {
      return mit->second;
    }

    if (llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur)) {
      memo[cur] = res;
      return res;
    }
    if (auto eit = env.find(cur); eit != env.end()) {
      res.values.push_back(eit->second);
      res.certainty = DomainCertainty::Proven;
      memo[cur] = res;
      return res;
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
      if (!env.empty()) {
        if (!visiting.insert(cur).second) {
          res.certainty = DomainCertainty::CycleAssumed;
          return res;
        }
        bool resolved_singleton = false;
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(cur);
            ic && ic->getOperand(0)->getType()->isIntegerTy() &&
            ic->getOperand(0)->getType()->getIntegerBitWidth() <= kMaxEvalBits) {
          StructuralRes lhs = rec(ic->getOperand(0), depth + 1, env, memo);
          StructuralRes rhs = rec(ic->getOperand(1), depth + 1, env, memo);
          if (lhs.certainty == DomainCertainty::Proven && rhs.certainty == DomainCertainty::Proven &&
              lhs.values.size() == 1 && rhs.values.size() == 1 &&
              lhs.values[0].getBitWidth() == rhs.values[0].getBitWidth()) {
            const bool cmp = ir::eval_icmp_op(ic->getPredicate(), lhs.values[0], rhs.values[0]);
            res.values.push_back(llvm::APInt(1, cmp ? 1 : 0));
            res.certainty = DomainCertainty::Proven;
            resolved_singleton = true;
          }
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
          const unsigned opc = bo->getOpcode();
          if (opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
            StructuralRes lhs = rec(bo->getOperand(0), depth + 1, env, memo);
            StructuralRes rhs = rec(bo->getOperand(1), depth + 1, env, memo);
            if (lhs.certainty == DomainCertainty::Proven && rhs.certainty == DomainCertainty::Proven &&
                lhs.values.size() == 1 && rhs.values.size() == 1) {
              if (auto v = ir::eval_binary_inst(*bo, lhs.values[0], rhs.values[0])) {
                res.values.push_back(*v);
                res.certainty = DomainCertainty::Proven;
                resolved_singleton = true;
              }
            }
          }
        } else if (auto* sel_i1 = llvm::dyn_cast<llvm::SelectInst>(cur);
                   sel_i1 && sel_i1->getCondition()->getType()->isIntegerTy(1)) {
          StructuralRes sc = rec(sel_i1->getCondition(), depth + 1, env, memo);
          if (sc.certainty == DomainCertainty::Proven && sc.values.size() == 1) {
            const llvm::Value* chosen = sc.values[0].isOne() ? sel_i1->getTrueValue() : sel_i1->getFalseValue();
            StructuralRes arm = rec(chosen, depth + 1, env, memo);
            if (arm.certainty == DomainCertainty::Proven && arm.values.size() == 1) {
              res.values.push_back(arm.values[0]);
              res.certainty = DomainCertainty::Proven;
              resolved_singleton = true;
            }
          }
        }
        visiting.erase(cur);
        if (resolved_singleton) {
          memo[cur] = res;
          return res;
        }
      }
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

    auto normalize_itp_res = [&](StructuralRes& r, const llvm::Value* node, llvm::Type* ptr_ty) {
      if (r.certainty != DomainCertainty::Proven) return;
      unsigned ptr_bits = get_ptr_bits(node, ptr_ty);
      for (llvm::APInt& ap : r.values) {
        if (ap.getBitWidth() != ptr_bits) {
          ap = ap.zextOrTrunc(ptr_bits);
        }
      }
    };

    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
      res = rec(itp->getOperand(0), depth + 1, env, memo);
      normalize_itp_res(res, cur, itp->getType());
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
        res = rec(ce->getOperand(0), depth + 1, env, memo);
        normalize_itp_res(res, cur, ce->getType());
      } else if (ce->getOpcode() == llvm::Instruction::ZExt) {
        res = rec(ce->getOperand(0), depth + 1, env, memo);
        if (res.certainty == DomainCertainty::Proven && ce->getType()->isIntegerTy()) {
          unsigned dst_bits = ce->getType()->getIntegerBitWidth();
          for (llvm::APInt& ap : res.values) {
            if (ap.getBitWidth() < dst_bits) {
              ap = ap.zext(dst_bits);
            }
          }
        }
      } else if (ce->getOpcode() == llvm::Instruction::BitCast) {
        if (ce->getType()->isIntegerTy() && ce->getOperand(0)->getType()->isIntegerTy() &&
            ce->getType()->getIntegerBitWidth() == ce->getOperand(0)->getType()->getIntegerBitWidth()) {
          res = rec(ce->getOperand(0), depth + 1, env, memo);
        } else if (ce->getType()->isPointerTy() && ce->getOperand(0)->getType()->isPointerTy()) {
          res = rec(ce->getOperand(0), depth + 1, env, memo);
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      bool true_dead = false;
      bool false_dead = false;
      EnvMap true_env;
      EnvMap false_env;
      bool true_added = false;
      bool false_added = false;
      const llvm::Value* cond = sel->getCondition();

      if (cond->getType()->isIntegerTy(1)) {
        if (!env.empty()) {
          StructuralRes cres = rec(cond, depth + 1, env, memo);
          if (cres.certainty == DomainCertainty::Proven && cres.values.size() == 1) {
            if (cres.values[0].isOne()) {
              false_dead = true;
            } else {
              true_dead = true;
            }
          }
        }
        if (!true_dead) {
          extract_cond_bindings(sel, cond, /*want_true=*/true, env, true_env, true_added, true_dead);
        }
        if (!false_dead) {
          extract_cond_bindings(sel, cond, /*want_true=*/false, env, false_env, false_added, false_dead);
        }
      }

      auto eval_arm = [&](const llvm::Value* arm, const EnvMap& arm_env, bool added) -> StructuralRes {
        if (added && env_scopes_used < kMaxEnvScopes) {
          ++env_scopes_used;
          MemoMap arm_memo;
          return rec(arm, depth + 1, arm_env, arm_memo);
        }
        return rec(arm, depth + 1, env, memo);
      };

      if (true_dead && false_dead) {
        res.certainty = DomainCertainty::NotProven;
      } else if (true_dead) {
        res = eval_arm(sel->getFalseValue(), false_env, false_added);
      } else if (false_dead) {
        res = eval_arm(sel->getTrueValue(), true_env, true_added);
      } else {
        StructuralRes t = eval_arm(sel->getTrueValue(), true_env, true_added);
        StructuralRes f = eval_arm(sel->getFalseValue(), false_env, false_added);
        res.values.insert(res.values.end(), t.values.begin(), t.values.end());
        res.values.insert(res.values.end(), f.values.begin(), f.values.end());
        res.certainty = combine_and(t.certainty, f.certainty);
        res.hit_cap = t.hit_cap || f.hit_cap;
      }
    } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      if (phi->getNumIncomingValues() > max_targets) {
        res.hit_cap = true;
      } else if (phi->getNumIncomingValues() > 0) {
        // Filter `env` across PHI merges so bindings defined in the PHI's own block or loop body
        // are never carried into values from previous loop iterations.
        EnvMap phi_env;
        bool phi_env_changed = false;
        if (!env.empty()) {
          const llvm::BasicBlock* phi_bb = phi->getParent();
          const bool phi_bb_reachable = opts.dt && phi_bb && opts.dt->isReachableFromEntry(phi_bb);
          for (const auto& [k, v] : env) {
            bool keep = llvm::isa<llvm::Argument>(k);
            if (!keep && phi_bb_reachable) {
              if (const auto* ki = llvm::dyn_cast<llvm::Instruction>(k);
                  ki && ki->getParent() && opts.dt->properlyDominates(ki->getParent(), phi_bb)) {
                keep = true;
              }
            }
            if (keep) {
              phi_env.try_emplace(k, v);
            } else {
              phi_env_changed = true;
            }
          }
        }
        const EnvMap& active_env = phi_env_changed ? phi_env : env;
        MemoMap filtered_memo;
        MemoMap& active_memo = phi_env_changed ? (phi_env.empty() ? root_memo : filtered_memo) : memo;

        DomainCertainty cert = DomainCertainty::Proven;
        bool phi_hit_cap = false;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          StructuralRes sub = rec(phi->getIncomingValue(i), depth + 1, active_env, active_memo);
          res.values.insert(res.values.end(), sub.values.begin(), sub.values.end());
          cert = combine_and(cert, sub.certainty);
          phi_hit_cap = phi_hit_cap || sub.hit_cap;
          if (res.values.size() > static_cast<size_t>(max_targets) * 2) {
            cert = DomainCertainty::NotProven;
            phi_hit_cap = true;
            break;
          }
        }
        res.certainty = cert;
        res.hit_cap = phi_hit_cap;
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      if (cur->getType()->isIntegerTy() && cur->getType()->getIntegerBitWidth() <= kMaxEvalBits) {
        unsigned cur_bits = cur->getType()->getIntegerBitWidth();
        auto opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
            opc == llvm::Instruction::Or || opc == llvm::Instruction::And || opc == llvm::Instruction::Mul ||
            opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr ||
            opc == llvm::Instruction::UDiv || opc == llvm::Instruction::SDiv || opc == llvm::Instruction::URem ||
            opc == llvm::Instruction::SRem) {
          StructuralRes la = rec(bo->getOperand(0), depth + 1, env, memo);
          StructuralRes rb = rec(bo->getOperand(1), depth + 1, env, memo);
          DomainCertainty cert = combine_and(la.certainty, rb.certainty);
          const bool single_side = (la.values.size() == 1 || rb.values.size() == 1);
          const bool within_cap =
              !la.values.empty() && !rb.values.empty() && (la.values.size() <= max_targets / rb.values.size());
          if (cert == DomainCertainty::Proven && !la.values.empty() && !rb.values.empty() && single_side &&
              within_cap) {
            bool any_invalid = false;
            for (const llvm::APInt& x : la.values) {
              for (const llvm::APInt& y : rb.values) {
                if (auto v = ir::eval_binary_inst(*bo, x, y)) {
                  res.values.push_back(*v);
                } else {
                  any_invalid = true;
                  break;
                }
              }
              if (any_invalid) break;
            }
            if (any_invalid) {
              res.values.clear();
              res.certainty = DomainCertainty::NotProven;
            } else {
              res.certainty = DomainCertainty::Proven;
            }
          } else {
            res.certainty =
                (cert == DomainCertainty::CycleAssumed) ? DomainCertainty::CycleAssumed : DomainCertainty::NotProven;
            res.hit_cap = la.hit_cap || rb.hit_cap || (cert == DomainCertainty::Proven && single_side && !within_cap);
          }
        }
        // Fallback for `x & const_mask` when the masked operand is opaque: every concrete result
        // must be one of the `2^popcount(mask)` submasks of `mask`.
        if (res.certainty != DomainCertainty::Proven && opc == llvm::Instruction::And) {
          auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
          auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          auto* mask_c = c1 ? c1 : c0;
          if (mask_c) {
            const llvm::APInt& mv = mask_c->getValue();
            const unsigned pc = mv.popcount();
            if (pc == 1) {
              res.values.clear();
              res.values.push_back(llvm::APInt(cur_bits, 0));
              res.values.push_back(mv);
              res.certainty = DomainCertainty::Proven;
              res.hit_cap = false;
            } else if (pc >= 2 && pc <= 4 && mv.getActiveBits() <= 64 && (uint32_t{1} << pc) <= max_targets) {
              res.values.clear();
              const uint64_t m = mv.getZExtValue();
              uint64_t sub = m;
              while (true) {
                res.values.push_back(llvm::APInt(cur_bits, sub));
                if (sub == 0) break;
                sub = (sub - 1u) & m;
              }
              res.certainty = DomainCertainty::Proven;
              res.hit_cap = false;
            } else if (pc >= 2 && pc <= 4 && mv.getActiveBits() <= 64 && (uint32_t{1} << pc) > max_targets) {
              res.hit_cap = true;
            }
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
          StructuralRes sub = rec(ci_cast->getOperand(0), depth + 1, env, memo);
          bool any_invalid = false;
          for (const llvm::APInt& x : sub.values) {
            if (x.getBitWidth() == src_bits) {
              if (auto v = ir::eval_cast_inst(*ci_cast, x, dst_bits)) {
                res.values.push_back(*v);
              } else {
                any_invalid = true;
                break;
              }
            }
          }
          if (any_invalid) {
            res.values.clear();
            res.certainty = DomainCertainty::NotProven;
          } else {
            res.certainty = sub.certainty;
            res.hit_cap = sub.hit_cap;
          }
        }
      }
    } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(cur)) {
      const llvm::Module* mod = get_module(cur);
      const bool endian_ok = !mod || mod->getDataLayout().isLittleEndian();
      if (opts.overlay && endian_ok && !li->isVolatile() && !li->isAtomic() &&
          li->getPointerAddressSpace() == kTargetAS && li->getType()->isIntegerTy()) {
        unsigned bw = li->getType()->getIntegerBitWidth();
        if (bw == 32 || bw == 64) {
          StructuralRes ptrs = rec(li->getPointerOperand(), depth + 1, env, memo);
          bool all_const = !ptrs.values.empty();
          for (const llvm::APInt& pva_ap : ptrs.values) {
            if (pva_ap.getActiveBits() <= 64) {
              VA pva = static_cast<VA>(pva_ap.getZExtValue());
              if (opts.may_alias_target_write && !opts.may_alias_target_write(pva, bw / 8)) {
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
            res.hit_cap = ptrs.hit_cap;
          } else {
            res.certainty = (ptrs.certainty == DomainCertainty::CycleAssumed) ? DomainCertainty::CycleAssumed
                                                                              : DomainCertainty::NotProven;
            res.hit_cap = ptrs.hit_cap;
          }
        }
      }
    }

    visiting.erase(cur);
    sort_and_dedup(res.values);
    if (res.values.size() > max_targets) {
      res.values.clear();
      res.certainty = DomainCertainty::NotProven;
      res.hit_cap = true;
    } else if (res.values.empty() && res.certainty == DomainCertainty::Proven) {
      res.certainty = DomainCertainty::NotProven;
    }

    if (res.certainty != DomainCertainty::CycleAssumed || visiting.empty()) {
      memo[cur] = res;
    }
    return res;
  };

  EnvMap empty_env;
  StructuralRes sres = rec(root, 0, empty_env, root_memo);
  out.values = std::move(sres.values);
  out.certainty = sres.certainty;
  out.hit_cap = sres.hit_cap || (saw_cap && sres.certainty != DomainCertainty::Proven);
  if (out.certainty == DomainCertainty::Proven) {
    out.hit_cap = false;
  }
  if (out.certainty == DomainCertainty::NotProven && saw_cycle) {
    out.certainty = DomainCertainty::CycleAssumed;
  }
  populate_constants(out, root);
  return out;
}

}  // namespace karyo
