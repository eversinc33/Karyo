#include "MBADetector.h"
#include "cobra/core/BitWidth.h"
#include "cobra/core/CompiledExpr.h"
#include "cobra/core/Evaluator.h"
#include "cobra/core/Expr.h"
#include "cobra/core/Simplifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/Casting.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cobra {

namespace {

constexpr uint32_t kMaxTreeInsts = 128;
constexpr uint32_t kPeelBfsCap = 256;
constexpr uint32_t kMaxAstNodes = 256;
constexpr uint32_t kHardMaxLeaves = 16;

bool IsMbaArithBitwiseOpcode(unsigned opcode, bool allow_lshr) {
  switch (opcode) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
    case llvm::Instruction::Mul:
    case llvm::Instruction::And:
    case llvm::Instruction::Or:
    case llvm::Instruction::Xor:
    case llvm::Instruction::Shl:
      return true;
    case llvm::Instruction::LShr:
      return allow_lshr;
    default:
      return false;
  }
}

bool IsTransparentExtForWidth(const llvm::Instruction *inst, uint32_t target_bw) {
  if (inst->getOpcode() != llvm::Instruction::ZExt && inst->getOpcode() != llvm::Instruction::SExt) {
    return false;
  }
  auto *src_ty = inst->getOperand(0)->getType();
  return src_ty->isIntegerTy() && src_ty->getIntegerBitWidth() >= target_bw;
}

bool IsTransparentTruncForWidth(const llvm::Instruction *inst, uint32_t target_bw) {
  if (inst->getOpcode() != llvm::Instruction::Trunc) {
    return false;
  }
  auto *src_ty = inst->getOperand(0)->getType();
  auto *dst_ty = inst->getType();
  return src_ty->isIntegerTy() && dst_ty->isIntegerTy() && dst_ty->getIntegerBitWidth() >= target_bw &&
         src_ty->getIntegerBitWidth() <= 64;
}

bool IsValidMbaShift(const llvm::Instruction *inst) {
  const auto *sa = llvm::dyn_cast<llvm::ConstantInt>(inst->getOperand(1));
  const uint32_t inst_bw = inst->getType()->getIntegerBitWidth();
  return sa != nullptr && sa->getValue().getActiveBits() <= 64 && sa->getZExtValue() < inst_bw;
}

bool IsPhiRedirectCandidate(const llvm::PHINode *phi, uint32_t target_bw, bool cur_allow_lshr) {
  bool all_mba = phi->getNumIncomingValues() >= 2;
  bool any_const = false;
  bool any_nconst = false;
  for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
    auto *inc = phi->getIncomingValue(i);
    if (llvm::isa<llvm::ConstantInt>(inc)) {
      any_const = true;
      continue;
    }
    any_nconst = true;
    auto *inc_inst = llvm::dyn_cast<llvm::Instruction>(inc);
    if ((inc_inst == nullptr) || (!IsMbaArithBitwiseOpcode(inc_inst->getOpcode(), cur_allow_lshr) &&
                                  !IsTransparentExtForWidth(inc_inst, target_bw))) {
      all_mba = false;
      break;
    }
  }
  if (any_const && any_nconst) {
    all_mba = false;
  }
  return all_mba;
}

// Bounded BFS from `start_val` following MBA operands at modular bitwidth `target_bw`.
// When `allowed_cone` is non-null, any instruction outside `allowed_cone` becomes a leaf.
// Returns false if `max_insts` or `leaf_cap` is exceeded (when `abort_on_cap` is true).
bool CollectTreeBounded(llvm::Value *start_val, uint32_t target_bw, bool root_allow_lshr, uint32_t max_insts,
                        uint32_t leaf_cap, bool abort_on_cap, bool try_phi_transparency,
                        const llvm::DenseSet<llvm::Instruction *> *allowed_cone,
                        llvm::SmallVector<llvm::Instruction *, 16> &tree_insts, std::vector<llvm::Value *> &leaves,
                        llvm::DenseMap<llvm::Value *, llvm::Value *> &phi_redirects,
                        std::vector<llvm::Instruction *> *discovered_order = nullptr) {
  llvm::DenseSet<llvm::Value *> visited;
  std::queue<std::pair<llvm::Value *, bool>> work;
  work.emplace(start_val, root_allow_lshr);

  auto add_leaf = [&](llvm::Value *lv) -> bool {
    if (!llvm::isa<llvm::ConstantInt>(lv)) {
      if (std::find(leaves.begin(), leaves.end(), lv) == leaves.end()) {
        if (abort_on_cap && leaves.size() >= leaf_cap) {
          return false;
        }
        leaves.push_back(lv);
      }
    }
    return true;
  };

  uint32_t discovered_count = 0;

  while (!work.empty()) {
    auto [v, cur_allow_lshr] = work.front();
    work.pop();
    if (!visited.insert(v).second) {
      continue;
    }

    auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (inst != nullptr && allowed_cone != nullptr && !allowed_cone->contains(inst)) {
      if (!add_leaf(v)) {
        return false;
      }
      continue;
    }

    if (inst != nullptr && IsTransparentExtForWidth(inst, target_bw)) {
      if (discovered_count >= max_insts) {
        if (abort_on_cap) {
          return false;
        }
        if (!add_leaf(v)) {
          return false;
        }
        continue;
      }
      ++discovered_count;
      tree_insts.push_back(inst);
      if (discovered_order != nullptr) {
        discovered_order->push_back(inst);
      }
      work.emplace(inst->getOperand(0), cur_allow_lshr);
      continue;
    }

    if (inst != nullptr && IsTransparentTruncForWidth(inst, target_bw)) {
      if (discovered_count >= max_insts) {
        if (abort_on_cap) {
          return false;
        }
        if (!add_leaf(v)) {
          return false;
        }
        continue;
      }
      ++discovered_count;
      tree_insts.push_back(inst);
      if (discovered_order != nullptr) {
        discovered_order->push_back(inst);
      }
      work.emplace(inst->getOperand(0), /*allow_lshr=*/false);
      continue;
    }

    if (inst != nullptr && IsMbaArithBitwiseOpcode(inst->getOpcode(), cur_allow_lshr)) {
      if ((inst->getOpcode() == llvm::Instruction::LShr || inst->getOpcode() == llvm::Instruction::Shl) &&
          !IsValidMbaShift(inst)) {
        if (!add_leaf(v)) {
          return false;
        }
        continue;
      }
      if (discovered_count >= max_insts) {
        if (abort_on_cap) {
          return false;
        }
        if (!add_leaf(v)) {
          return false;
        }
        continue;
      }
      ++discovered_count;
      tree_insts.push_back(inst);
      if (discovered_order != nullptr) {
        discovered_order->push_back(inst);
      }
      // At modular width `target_bw`, a valid left shift by `sh >= target_bw`
      // is identically constant 0 (matching BuildExprFromIR); do not enqueue
      // shifted-out dead operands as leaves.
      if (inst->getOpcode() == llvm::Instruction::Shl &&
          llvm::cast<llvm::ConstantInt>(inst->getOperand(1))->getZExtValue() >= target_bw) {
        continue;
      }
      for (auto &op : inst->operands()) {
        work.emplace(op.get(), cur_allow_lshr);
      }
    } else if (auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      if (try_phi_transparency && IsPhiRedirectCandidate(phi, target_bw, cur_allow_lshr)) {
        if (discovered_count >= max_insts) {
          if (abort_on_cap) {
            return false;
          }
          if (!add_leaf(v)) {
            return false;
          }
          continue;
        }
        ++discovered_count;
        auto *chosen = phi->getIncomingValue(0);
        phi_redirects[phi] = chosen;
        tree_insts.push_back(phi);
        if (discovered_order != nullptr) {
          discovered_order->push_back(phi);
        }
        work.emplace(chosen, cur_allow_lshr);
      } else {
        if (!add_leaf(v)) {
          return false;
        }
      }
    } else {
      if (!add_leaf(v)) {
        return false;
      }
    }
  }
  return true;
}

// Discover a bounded cone and peel any non-root instruction with a live user
// outside the cone to fixpoint. Re-collects `tree_insts`, `leaves`, and
// `phi_redirects` restricted to the surviving cone.
bool CollectTreeScopedPeel(llvm::Instruction &root, llvm::Value *start_expr, bool is_trunc_root, uint32_t target_bw,
                           bool root_allow_lshr, uint32_t leaf_cap, bool try_phi_transparency,
                           const llvm::DenseSet<llvm::Instruction *> &dead_insts,
                           llvm::SmallVector<llvm::Instruction *, 16> &tree_insts, std::vector<llvm::Value *> &leaves,
                           llvm::DenseMap<llvm::Value *, llvm::Value *> &phi_redirects, bool &had_peeled) {
  llvm::SmallVector<llvm::Instruction *, 16> raw_tree;
  std::vector<llvm::Value *> raw_leaves;
  llvm::DenseMap<llvm::Value *, llvm::Value *> raw_phi_redirects;
  std::vector<llvm::Instruction *> discovered_order;

  const uint32_t bfs_budget = is_trunc_root ? (kPeelBfsCap - 1) : kPeelBfsCap;
  CollectTreeBounded(start_expr, target_bw, root_allow_lshr, bfs_budget, kHardMaxLeaves,
                     /*abort_on_cap=*/false, try_phi_transparency, /*allowed_cone=*/nullptr, raw_tree, raw_leaves,
                     raw_phi_redirects, &discovered_order);

  llvm::DenseSet<llvm::Instruction *> cone_set;
  cone_set.insert(&root);
  for (llvm::Instruction *ti : discovered_order) {
    cone_set.insert(ti);
  }

  auto has_live_external_user = [&](llvm::Instruction *inst) -> bool {
    for (llvm::User *usr : inst->users()) {
      auto *ui = llvm::dyn_cast<llvm::Instruction>(usr);
      if (ui != nullptr && dead_insts.contains(ui)) {
        continue;
      }
      if (ui == nullptr || !cone_set.contains(ui)) {
        return true;
      }
    }
    return false;
  };

  llvm::SmallVector<llvm::Instruction *, 32> peel_worklist;
  for (llvm::Instruction *inst : discovered_order) {
    if (inst != &root && has_live_external_user(inst)) {
      peel_worklist.push_back(inst);
    }
  }

  while (!peel_worklist.empty()) {
    llvm::Instruction *inst = peel_worklist.pop_back_val();
    if (inst == &root || !cone_set.erase(inst)) {
      continue;
    }
    had_peeled = true;
    raw_phi_redirects.erase(inst);

    for (auto &op : inst->operands()) {
      if (auto *op_inst = llvm::dyn_cast<llvm::Instruction>(op.get())) {
        if (op_inst != &root && cone_set.contains(op_inst)) {
          peel_worklist.push_back(op_inst);
        }
      }
    }
    if (!raw_phi_redirects.empty()) {
      for (const auto &[phi_val, chosen] : raw_phi_redirects) {
        if (chosen == inst) {
          auto *phi_inst = llvm::cast<llvm::Instruction>(phi_val);
          if (phi_inst != &root && cone_set.contains(phi_inst)) {
            peel_worklist.push_back(phi_inst);
          }
        }
      }
    }
  }

  const uint32_t inst_cap = is_trunc_root ? (kMaxTreeInsts - 1) : kMaxTreeInsts;
  if (!CollectTreeBounded(start_expr, target_bw, root_allow_lshr, inst_cap, leaf_cap,
                          /*abort_on_cap=*/true, try_phi_transparency, &cone_set, tree_insts, leaves, phi_redirects)) {
    return false;
  }
  if (is_trunc_root) {
    tree_insts.push_back(&root);
  }
  return true;
}

uint64_t EvaluateTree(llvm::Value *start_val, const llvm::DenseMap<llvm::Value *, uint64_t> &assignments,
                      uint32_t bitwidth, const llvm::DenseMap<llvm::Value *, llvm::Value *> &phi_redirects) {
  llvm::DenseMap<llvm::Value *, uint64_t> cache;
  const uint64_t mask = Bitmask(bitwidth);

  std::function<uint64_t(llvm::Value *)> eval = [&](llvm::Value *v) -> uint64_t {
    auto it = cache.find(v);
    if (it != cache.end()) {
      return it->second;
    }

    auto ait = assignments.find(v);
    if (ait != assignments.end()) {
      const uint64_t val = ait->second & mask;
      cache[v] = val;
      return val;
    }

    if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      const uint64_t val = ci->getZExtValue() & mask;
      cache[v] = val;
      return val;
    }

    auto pit = phi_redirects.find(v);
    if (pit != phi_redirects.end()) {
      const uint64_t val = eval(pit->second);
      cache[v] = val;
      return val;
    }

    auto *inst = llvm::cast<llvm::Instruction>(v);

    if (inst->getOpcode() == llvm::Instruction::Trunc || inst->getOpcode() == llvm::Instruction::ZExt ||
        inst->getOpcode() == llvm::Instruction::SExt) {
      const uint64_t operand = eval(inst->getOperand(0));
      cache[v] = operand & mask;
      return cache[v];
    }

    const uint64_t lhs = eval(inst->getOperand(0));
    if (inst->getOpcode() == llvm::Instruction::LShr || inst->getOpcode() == llvm::Instruction::Shl) {
      const auto *sa = llvm::dyn_cast<llvm::ConstantInt>(inst->getOperand(1));
      const uint64_t sh = (sa != nullptr && sa->getValue().getActiveBits() <= 64) ? sa->getZExtValue() : bitwidth;
      const uint64_t result =
          (sh >= bitwidth)
              ? 0ULL
              : ((inst->getOpcode() == llvm::Instruction::LShr) ? ((lhs >> sh) & mask) : ((lhs << sh) & mask));
      cache[v] = result;
      return result;
    }

    const uint64_t rhs = eval(inst->getOperand(1));
    uint64_t result = 0;

    switch (inst->getOpcode()) {
      case llvm::Instruction::Add:
        result = ModAdd(lhs, rhs, bitwidth);
        break;
      case llvm::Instruction::Sub:
        result = ModSub(lhs, rhs, bitwidth);
        break;
      case llvm::Instruction::Mul:
        result = ModMul(lhs, rhs, bitwidth);
        break;
      case llvm::Instruction::And:
        result = (lhs & rhs) & mask;
        break;
      case llvm::Instruction::Or:
        result = (lhs | rhs) & mask;
        break;
      case llvm::Instruction::Xor:
        result = (lhs ^ rhs) & mask;
        break;
      default:
        result = 0;
        break;
    }

    cache[v] = result;
    return result;
  };

  return eval(start_val);
}

std::unique_ptr<Expr> BuildExprFromIR(llvm::Value *v, const std::vector<llvm::Value *> &leaves,
                                      const llvm::DenseSet<llvm::Value *> *tree_set, uint32_t bitwidth, uint64_t mask,
                                      const llvm::DenseMap<llvm::Value *, llvm::Value *> &phi_redirects,
                                      uint32_t &ast_budget) {
  if (ast_budget == 0) {
    return nullptr;
  }
  --ast_budget;

  auto pit = phi_redirects.find(v);
  if (pit != phi_redirects.end()) {
    return BuildExprFromIR(pit->second, leaves, tree_set, bitwidth, mask, phi_redirects, ast_budget);
  }

  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return Expr::Constant(ci->getZExtValue() & mask);
  }

  auto leaf_it = std::find(leaves.begin(), leaves.end(), v);
  if (leaf_it != leaves.end()) {
    auto idx = static_cast<uint32_t>(leaf_it - leaves.begin());
    return Expr::Variable(idx);
  }

  auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
  if (inst == nullptr || (tree_set != nullptr && !tree_set->contains(inst))) {
    return nullptr;
  }

  if (inst->getOpcode() == llvm::Instruction::Trunc || inst->getOpcode() == llvm::Instruction::ZExt ||
      inst->getOpcode() == llvm::Instruction::SExt) {
    return BuildExprFromIR(inst->getOperand(0), leaves, tree_set, bitwidth, mask, phi_redirects, ast_budget);
  }

  if (inst->getOpcode() == llvm::Instruction::LShr || inst->getOpcode() == llvm::Instruction::Shl) {
    auto *shift_amt = llvm::dyn_cast<llvm::ConstantInt>(inst->getOperand(1));
    const uint32_t inst_bw = inst->getType()->getIntegerBitWidth();
    if (shift_amt == nullptr || shift_amt->getValue().getActiveBits() > 64 || shift_amt->getZExtValue() >= inst_bw) {
      return nullptr;
    }
    const uint64_t sh = shift_amt->getZExtValue();
    if (sh >= bitwidth) {
      return Expr::Constant(0);
    }
    auto child = BuildExprFromIR(inst->getOperand(0), leaves, tree_set, bitwidth, mask, phi_redirects, ast_budget);
    if (child == nullptr) {
      return nullptr;
    }
    if (inst->getOpcode() == llvm::Instruction::LShr) {
      return Expr::LogicalShr(std::move(child), sh);
    }
    if (ast_budget == 0) {
      return nullptr;
    }
    --ast_budget;
    const uint64_t mul_val = (1ULL << sh) & mask;
    return Expr::Mul(std::move(child), Expr::Constant(mul_val));
  }

  auto lhs = BuildExprFromIR(inst->getOperand(0), leaves, tree_set, bitwidth, mask, phi_redirects, ast_budget);
  auto rhs = BuildExprFromIR(inst->getOperand(1), leaves, tree_set, bitwidth, mask, phi_redirects, ast_budget);
  if (lhs == nullptr || rhs == nullptr) {
    return nullptr;
  }

  switch (inst->getOpcode()) {
    case llvm::Instruction::Add:
      return Expr::Add(std::move(lhs), std::move(rhs));
    case llvm::Instruction::Sub:
      if (ast_budget == 0) {
        return nullptr;
      }
      --ast_budget;
      return Expr::Add(std::move(lhs), Expr::Negate(std::move(rhs)));
    case llvm::Instruction::Mul:
      return Expr::Mul(std::move(lhs), std::move(rhs));
    case llvm::Instruction::And:
      return Expr::BitwiseAnd(std::move(lhs), std::move(rhs));
    case llvm::Instruction::Or:
      return Expr::BitwiseOr(std::move(lhs), std::move(rhs));
    case llvm::Instruction::Xor: {
      if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(inst->getOperand(1))) {
        if ((ci->getZExtValue() & mask) == mask) {
          return Expr::BitwiseNot(std::move(lhs));
        }
      }
      if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(inst->getOperand(0))) {
        if ((ci->getZExtValue() & mask) == mask) {
          return Expr::BitwiseNot(std::move(rhs));
        }
      }
      return Expr::BitwiseXor(std::move(lhs), std::move(rhs));
    }
    default:
      return nullptr;
  }
}

bool ArmDepsInLeafSet(llvm::Value *arm_root, uint32_t target_bw, bool allow_lshr,
                      const llvm::DenseSet<llvm::Value *> &leaf_set,
                      const llvm::DenseMap<llvm::Value *, llvm::Value *> &phi_redirects) {
  llvm::DenseSet<llvm::Value *> visited;
  std::queue<std::pair<llvm::Value *, bool>> work;
  work.emplace(arm_root, allow_lshr);

  while (!work.empty()) {
    auto [v, cur_allow_lshr] = work.front();
    work.pop();
    if (!visited.insert(v).second) {
      continue;
    }
    if (visited.size() > kMaxTreeInsts) {
      return false;
    }

    if (llvm::isa<llvm::ConstantInt>(v)) {
      continue;
    }
    if (leaf_set.contains(v)) {
      continue;
    }
    // Reject cyclic loop PHIs referencing any redirected PHI
    if (phi_redirects.contains(v)) {
      return false;
    }

    auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (inst == nullptr) {
      return false;
    }
    if (IsTransparentExtForWidth(inst, target_bw)) {
      work.emplace(inst->getOperand(0), cur_allow_lshr);
      continue;
    }
    if (IsTransparentTruncForWidth(inst, target_bw)) {
      work.emplace(inst->getOperand(0), false);
      continue;
    }
    if (!IsMbaArithBitwiseOpcode(inst->getOpcode(), cur_allow_lshr)) {
      return false;
    }

    if (inst->getOpcode() == llvm::Instruction::LShr || inst->getOpcode() == llvm::Instruction::Shl) {
      if (!IsValidMbaShift(inst)) {
        if (!leaf_set.contains(inst)) {
          return false;
        }
        continue;
      }
    }

    for (auto &op : inst->operands()) {
      work.emplace(op.get(), cur_allow_lshr);
    }
  }
  return true;
}

bool VerifyPhiArms(const llvm::DenseMap<llvm::Value *, llvm::Value *> &phi_redirects,
                   const std::vector<llvm::Value *> &leaves, uint32_t bitwidth, bool allow_lshr) {
  if (phi_redirects.empty()) {
    return true;
  }

  const uint64_t mask = Bitmask(bitwidth);
  constexpr uint32_t kNumProbes = 8;

  llvm::DenseSet<llvm::Value *> leaf_set;
  for (auto *lv : leaves) {
    leaf_set.insert(lv);
  }

  std::mt19937_64 rng(0xC0B7A);

  for (const auto &[phi_val, chosen] : phi_redirects) {
    auto *phi = llvm::cast<llvm::PHINode>(phi_val);
    if (!ArmDepsInLeafSet(chosen, bitwidth, allow_lshr, leaf_set, phi_redirects)) {
      return false;
    }

    for (uint32_t probe = 0; probe < kNumProbes; ++probe) {
      llvm::DenseMap<llvm::Value *, uint64_t> assignments;
      for (auto *leaf : leaves) {
        assignments[leaf] = rng() & mask;
      }

      uint64_t chosen_val = EvaluateTree(chosen, assignments, bitwidth, phi_redirects);

      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        auto *inc = phi->getIncomingValue(i);
        if (inc == chosen) {
          continue;
        }

        if (!ArmDepsInLeafSet(inc, bitwidth, allow_lshr, leaf_set, phi_redirects)) {
          return false;
        }

        uint64_t inc_val = EvaluateTree(inc, assignments, bitwidth, phi_redirects);
        if (inc_val != chosen_val) {
          return false;
        }
      }
    }
  }
  return true;
}

bool LeavesDominate(const std::vector<llvm::Value *> &lvs, llvm::Instruction *root_inst,
                    const llvm::DominatorTree &dt) {
  for (llvm::Value *lv : lvs) {
    if (auto *li = llvm::dyn_cast<llvm::Instruction>(lv)) {
      if (!dt.dominates(li, root_inst)) {
        return false;
      }
    }
  }
  return true;
}

bool BuildPhiArmGroups(const llvm::DenseMap<llvm::Value *, llvm::Value *> &phi_redirects,
                       const std::vector<llvm::Value *> &leaves, uint32_t bw, uint64_t mask,
                       std::vector<std::vector<std::unique_ptr<Expr>>> &out_groups) {
  out_groups.clear();
  const llvm::DenseMap<llvm::Value *, llvm::Value *> empty_redirects;
  for (const auto &[phi_val, chosen] : phi_redirects) {
    auto *phi = llvm::cast<llvm::PHINode>(phi_val);
    std::vector<std::unique_ptr<Expr>> group;
    llvm::DenseSet<llvm::Value *> seen_arms;
    seen_arms.insert(chosen);
    uint32_t chosen_budget = kMaxAstNodes;
    auto chosen_expr = BuildExprFromIR(chosen, leaves, nullptr, bw, mask, empty_redirects, chosen_budget);
    if (chosen_expr == nullptr) {
      return false;
    }
    group.push_back(std::move(chosen_expr));
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      llvm::Value *inc = phi->getIncomingValue(i);
      if (!seen_arms.insert(inc).second) {
        continue;
      }
      uint32_t inc_budget = kMaxAstNodes;
      auto inc_expr = BuildExprFromIR(inc, leaves, nullptr, bw, mask, empty_redirects, inc_budget);
      if (inc_expr == nullptr) {
        return false;
      }
      group.push_back(std::move(inc_expr));
    }
    if (group.size() >= 2) {
      out_groups.push_back(std::move(group));
    }
  }
  return true;
}

bool TreeHasBitwiseOrMul(const llvm::SmallVector<llvm::Instruction *, 16> &tree_insts) {
  for (const llvm::Instruction *ti : tree_insts) {
    switch (ti->getOpcode()) {
      case llvm::Instruction::And:
      case llvm::Instruction::Or:
      case llvm::Instruction::Xor:
      case llvm::Instruction::LShr:
      case llvm::Instruction::Mul:
        return true;
      default:
        break;
    }
  }
  return false;
}

uint32_t ComputeNonConstMulDepth(const Expr &expr) {
  switch (expr.kind) {
    case Expr::Kind::kConstant:
    case Expr::Kind::kVariable:
      return 0;
    case Expr::Kind::kMul: {
      const uint32_t d0 = ComputeNonConstMulDepth(*expr.children[0]);
      const uint32_t d1 = ComputeNonConstMulDepth(*expr.children[1]);
      const bool is_const_mul =
          (expr.children[0]->kind == Expr::Kind::kConstant || expr.children[1]->kind == Expr::Kind::kConstant);
      return is_const_mul ? std::max(d0, d1) : (d0 + d1 + 1u);
    }
    case Expr::Kind::kAdd:
    case Expr::Kind::kAnd:
    case Expr::Kind::kOr:
    case Expr::Kind::kXor:
      return std::max(ComputeNonConstMulDepth(*expr.children[0]), ComputeNonConstMulDepth(*expr.children[1]));
    case Expr::Kind::kNot:
    case Expr::Kind::kNeg:
    case Expr::Kind::kShr:
      return ComputeNonConstMulDepth(*expr.children[0]);
  }
  return 0;
}

}  // namespace

bool IsEligibleMbaRoot(const llvm::Instruction &inst) {
  const bool is_trunc_root = (inst.getOpcode() == llvm::Instruction::Trunc);
  if (!is_trunc_root && !IsMbaArithBitwiseOpcode(inst.getOpcode(), /*allow_lshr=*/true)) {
    return false;
  }
  if (!inst.getType()->isIntegerTy()) {
    return false;
  }
  const uint32_t bw = inst.getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) {
    return false;
  }
  if (is_trunc_root) {
    auto *src_ty = inst.getOperand(0)->getType();
    if (!src_ty->isIntegerTy() || src_ty->getIntegerBitWidth() > 64) {
      return false;
    }
  }
  return true;
}

std::optional<MBACandidate> ExtractMbaCandidate(llvm::Instruction &root, const llvm::DominatorTree &dt,
                                                uint32_t min_ast_size, uint32_t max_vars, bool scoped_peel,
                                                const llvm::DenseSet<llvm::Instruction *> &dead_insts,
                                                bool *out_had_peeled) {
  if (out_had_peeled != nullptr) {
    *out_had_peeled = false;
  }
  if (max_vars == 0 || dead_insts.contains(&root) || !IsEligibleMbaRoot(root)) {
    return std::nullopt;
  }

  const bool is_trunc_root = (root.getOpcode() == llvm::Instruction::Trunc);
  const uint32_t bw = root.getType()->getIntegerBitWidth();
  const bool allow_lshr = !is_trunc_root;
  llvm::Value *start_expr = is_trunc_root ? root.getOperand(0) : &root;
  const uint32_t leaf_cap = (max_vars >= kHardMaxLeaves - 2u) ? kHardMaxLeaves : (max_vars + 2u);
  const uint32_t effective_min = std::max<uint32_t>(min_ast_size, 1u);

  auto collect = [&](bool try_phi, llvm::SmallVector<llvm::Instruction *, 16> &tree_insts,
                     std::vector<llvm::Value *> &leaves, llvm::DenseMap<llvm::Value *, llvm::Value *> &phi_redirects,
                     bool &had_peeled) -> bool {
    tree_insts.clear();
    leaves.clear();
    phi_redirects.clear();
    had_peeled = false;
    if (scoped_peel) {
      return CollectTreeScopedPeel(root, start_expr, is_trunc_root, bw, allow_lshr, leaf_cap, try_phi, dead_insts,
                                   tree_insts, leaves, phi_redirects, had_peeled);
    }
    const uint32_t inst_cap = is_trunc_root ? (kMaxTreeInsts - 1) : kMaxTreeInsts;
    if (!CollectTreeBounded(start_expr, bw, allow_lshr, inst_cap, leaf_cap, /*abort_on_cap=*/true, try_phi,
                            /*allowed_cone=*/nullptr, tree_insts, leaves, phi_redirects)) {
      return false;
    }
    if (is_trunc_root) {
      tree_insts.push_back(&root);
    }
    return true;
  };

  llvm::SmallVector<llvm::Instruction *, 16> tree_insts;
  std::vector<llvm::Value *> leaves;
  llvm::DenseMap<llvm::Value *, llvm::Value *> phi_redirects;
  bool had_peeled = false;

  if (!collect(/*try_phi=*/true, tree_insts, leaves, phi_redirects, had_peeled)) {
    if (out_had_peeled != nullptr) {
      *out_had_peeled = had_peeled;
    }
    return std::nullopt;
  }

  const uint64_t mask = Bitmask(bw);
  std::vector<std::vector<std::unique_ptr<Expr>>> phi_arm_groups;
  if (!phi_redirects.empty()) {
    const bool phi_ok = LeavesDominate(leaves, &root, dt) && VerifyPhiArms(phi_redirects, leaves, bw, allow_lshr) &&
                        BuildPhiArmGroups(phi_redirects, leaves, bw, mask, phi_arm_groups);
    if (!phi_ok) {
      phi_arm_groups.clear();
      if (!collect(/*try_phi=*/false, tree_insts, leaves, phi_redirects, had_peeled)) {
        if (out_had_peeled != nullptr) {
          *out_had_peeled = had_peeled;
        }
        return std::nullopt;
      }
    }
  }

  if (out_had_peeled != nullptr) {
    *out_had_peeled = had_peeled;
  }

  if (tree_insts.size() < effective_min || tree_insts.size() > kMaxTreeInsts) {
    return std::nullopt;
  }
  if (leaves.empty() || leaves.size() > leaf_cap) {
    return std::nullopt;
  }
  if (!TreeHasBitwiseOrMul(tree_insts)) {
    return std::nullopt;
  }
  if (!LeavesDominate(leaves, &root, dt)) {
    return std::nullopt;
  }

  const llvm::DenseSet<llvm::Value *> tree_set(tree_insts.begin(), tree_insts.end());
  uint32_t ast_budget = kMaxAstNodes;
  auto expr = BuildExprFromIR(&root, leaves, &tree_set, bw, mask, phi_redirects, ast_budget);
  if (expr == nullptr) {
    return std::nullopt;
  }
  // CoBRA's nonlinear solvers cap at degree 4; skip deep multiplicative chains
  // (e.g. hashes/PRNGs) whose algebraic degree exceeds solver capability.
  constexpr uint32_t kMaxNonConstMulDegree = 4;
  if (ComputeNonConstMulDepth(*expr) > kMaxNonConstMulDegree) {
    return std::nullopt;
  }

  const auto num_vars = static_cast<uint32_t>(leaves.size());
  auto compiled = std::make_shared<CompiledExpr>(CompileExpr(*expr, bw));
  compiled->arity = std::max(compiled->arity, num_vars);
  Evaluator evaluator = Evaluator::FromCompiled(compiled, EvaluatorTraceKind::kRoot);

  const size_t sig_len = size_t{1} << num_vars;
  std::vector<uint64_t> sig(sig_len);
  std::vector<uint64_t> row_vals(num_vars, 0);
  EvaluatorWorkspace wksp;
  for (size_t i = 0; i < sig_len; ++i) {
    for (uint32_t v = 0; v < num_vars; ++v) {
      row_vals[v] = (i >> v) & 1ULL;
    }
    sig[i] = evaluator.EvaluateWithWorkspace(row_vals, wksp);
  }

  std::vector<std::string> var_names;
  var_names.reserve(num_vars);
  for (uint32_t v = 0; v < num_vars; ++v) {
    var_names.push_back("v" + std::to_string(v));
  }

  std::vector<llvm::Instruction *> owned_tree_insts(tree_insts.begin(), tree_insts.end());

  return MBACandidate{.root = &root,
                      .leaf_values = std::move(leaves),
                      .var_names = std::move(var_names),
                      .sig = std::move(sig),
                      .bitwidth = bw,
                      .expr = std::move(expr),
                      .evaluator = std::move(evaluator),
                      .phi_arm_groups = std::move(phi_arm_groups),
                      .tree_insts = std::move(owned_tree_insts)};
}

}  // namespace cobra
