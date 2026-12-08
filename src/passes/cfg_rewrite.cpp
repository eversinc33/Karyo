#include "cfg_rewrite.hpp"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/ModuleSlotTracker.h>

#include <algorithm>
#include <cctype>
#include <iterator>
#include <unordered_map>

namespace karyo::passes {

namespace {

bool can_reach_without(const llvm::BasicBlock* start, const llvm::BasicBlock* target, const llvm::BasicBlock* barrier) {
  if (!start || !target || start == barrier) return false;
  if (start == target) return true;
  llvm::DenseSet<const llvm::BasicBlock*> visited;
  visited.insert(start);
  std::vector<const llvm::BasicBlock*> work{start};
  while (!work.empty()) {
    const llvm::BasicBlock* cur = work.back();
    work.pop_back();
    for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
      if (!succ || succ == barrier) continue;
      if (succ == target) return true;
      if (visited.insert(succ).second) {
        work.push_back(succ);
      }
    }
  }
  return false;
}

bool new_edge_preserves_dominance(const llvm::DominatorTree& dt, const llvm::BasicBlock* from_bb,
                                  const llvm::BasicBlock* dest_bb,
                                  const llvm::SmallPtrSetImpl<llvm::Instruction*>* erased_to_poison = nullptr) {
  if (dest_bb == from_bb) return true;
  for (const llvm::BasicBlock* pred : llvm::predecessors(dest_bb)) {
    if (pred == from_bb) return true;
  }

  llvm::DenseSet<const llvm::BasicBlock*> reachable_from_dest;
  std::vector<const llvm::BasicBlock*> bfs{dest_bb};
  reachable_from_dest.insert(dest_bb);
  for (size_t idx = 0; idx < bfs.size(); ++idx) {
    const llvm::BasicBlock* cur = bfs[idx];
    for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
      if (succ && reachable_from_dest.insert(succ).second) {
        bfs.push_back(succ);
      }
    }
  }

  const bool from_reachable = dt.isReachableFromEntry(from_bb);
  auto check_def_dominates_use = [&](const llvm::Instruction* def, const llvm::BasicBlock* use_bb,
                                     const llvm::Instruction* use_inst_or_null) -> bool {
    // Trailing instructions in `from_bb` are RAUW'd with PoisonValue before erasure, which dominates all uses.
    if (erased_to_poison && erased_to_poison->count(const_cast<llvm::Instruction*>(def))) return true;
    const llvm::BasicBlock* def_bb = def->getParent();
    if (def_bb == use_bb) {
      if (use_inst_or_null) return def->comesBefore(use_inst_or_null);
      return true;
    }
    if (!from_reachable) return true;
    if (dt.dominates(def_bb, from_bb)) return true;
    if (def_bb == dest_bb) return true;
    return !can_reach_without(dest_bb, use_bb, def_bb);
  };

  for (const llvm::BasicBlock* cur_bb : bfs) {
    for (const llvm::Instruction& I : *cur_bb) {
      if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          const llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
          if (!reachable_from_dest.contains(inc_bb)) continue;
          if (const auto* def = llvm::dyn_cast<llvm::Instruction>(phi->getIncomingValue(i))) {
            if (!check_def_dominates_use(def, inc_bb, nullptr)) return false;
          }
        }
        continue;
      }
      for (const llvm::Value* op : I.operands()) {
        if (const auto* def = llvm::dyn_cast<llvm::Instruction>(op)) {
          if (!check_def_dominates_use(def, cur_bb, &I)) return false;
        }
      }
    }
  }
  return true;
}

}  // namespace

llvm::BasicBlock* find_block_by_display_name(llvm::Function& fn, llvm::StringRef name) {
  for (auto& BB : fn) {
    if (BB.getName() == name) return &BB;
  }
  if (!name.empty() && std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
    unsigned want_slot = 0;
    if (!name.getAsInteger(10, want_slot)) {
      llvm::ModuleSlotTracker mst(fn.getParent());
      mst.incorporateFunction(fn);
      for (auto& BB : fn) {
        if (mst.getLocalSlot(&BB) == static_cast<int>(want_slot)) {
          return &BB;
        }
      }
    }
  }
  return nullptr;
}

bool rewrite_indirect_br_to_switch(llvm::Instruction* site_inst, llvm::Value* target_val,
                                   const std::vector<std::pair<uint64_t, llvm::BasicBlock*>>& cases,
                                   llvm::BasicBlock* default_dest, bool create_unreachable_default,
                                   llvm::StringRef default_name) {
  if (!site_inst || !target_val) return false;
  llvm::BasicBlock* from_bb = site_inst->getParent();
  if (!from_bb) return false;
  llvm::Function* fn = from_bb->getParent();
  if (!fn) return false;

  auto* target_int_ty = llvm::dyn_cast<llvm::IntegerType>(target_val->getType());
  if (!target_int_ty) return false;
  const unsigned bw = target_int_ty->getBitWidth();

  llvm::DenseSet<llvm::APInt> seen_keys;
  for (const auto& [val, tbb] : cases) {
    if (!tbb || tbb->getParent() != fn || tbb == &fn->getEntryBlock()) return false;
    if (bw < 64 && (val >> bw) != 0) return false;
    if (!seen_keys.insert(llvm::APInt(bw, val, false)).second) return false;
  }

  if (!create_unreachable_default) {
    if (!default_dest || default_dest->getParent() != fn || default_dest == &fn->getEntryBlock()) {
      return false;
    }
  }

  const bool is_indirect_br = llvm::isa<llvm::IndirectBrInst>(site_inst);
  llvm::SmallPtrSet<llvm::Instruction*, 16> erase_set;
  std::vector<llvm::Instruction*> to_erase;
  if (!is_indirect_br) {
    for (auto it = std::next(site_inst->getIterator()); it != from_bb->end(); ++it) {
      to_erase.push_back(&*it);
      erase_set.insert(&*it);
    }
  }

  std::unordered_map<llvm::BasicBlock*, uint32_t> target_edge_counts;
  if (!create_unreachable_default) {
    target_edge_counts[default_dest] += 1;
  }
  for (const auto& [_, tbb] : cases) {
    target_edge_counts[tbb] += 1;
  }

  llvm::DominatorTree dt(*fn);
  std::unordered_map<llvm::PHINode*, llvm::Value*> saved_incoming;
  for (const auto& [tbb, _] : target_edge_counts) {
    if (!new_edge_preserves_dominance(dt, from_bb, tbb, &erase_set)) return false;
    for (auto& phi : tbb->phis()) {
      int idx = phi.getBasicBlockIndex(from_bb);
      if (idx >= 0) {
        llvm::Value* v = phi.getIncomingValue(static_cast<unsigned>(idx));
        if (auto* vi = llvm::dyn_cast<llvm::Instruction>(v); vi && erase_set.count(vi)) {
          return false;
        }
        saved_incoming[&phi] = v;
      } else if (tbb == from_bb) {
        saved_incoming[&phi] = &phi;
      } else {
        return false;
      }
    }
  }

  llvm::LLVMContext& ctx = fn->getContext();
  llvm::BasicBlock* def_bb = default_dest;
  if (create_unreachable_default) {
    def_bb = llvm::BasicBlock::Create(
        ctx, default_name.empty() ? llvm::StringRef("karyo_switch_default") : default_name, fn);
    llvm::IRBuilder<> db(def_bb);
    db.CreateUnreachable();
  }

  llvm::Instruction* orig_term = from_bb->getTerminator();
  if (orig_term) {
    std::vector<llvm::BasicBlock*> old_succs;
    old_succs.reserve(orig_term->getNumSuccessors());
    for (unsigned s = 0; s < orig_term->getNumSuccessors(); ++s) {
      old_succs.push_back(orig_term->getSuccessor(s));
    }
    for (llvm::BasicBlock* os : old_succs) {
      os->removePredecessor(from_bb, /*KeepOneInputPHIs=*/true);
    }
  }

  if (is_indirect_br) {
    site_inst->eraseFromParent();
  } else {
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      llvm::Instruction* dead = *it;
      if (!dead->use_empty()) {
        dead->replaceAllUsesWith(llvm::PoisonValue::get(dead->getType()));
      }
      dead->eraseFromParent();
    }
    site_inst->eraseFromParent();
  }

  llvm::IRBuilder<> builder(from_bb);
  auto* sw = builder.CreateSwitch(target_val, def_bb, static_cast<unsigned>(cases.size()));
  for (const auto& [val, tbb] : cases) {
    sw->addCase(llvm::ConstantInt::get(target_int_ty, val, false), tbb);
  }

  for (const auto& [tbb, needed] : target_edge_counts) {
    for (auto& phi : tbb->phis()) {
      auto it = saved_incoming.find(&phi);
      if (it == saved_incoming.end()) continue;
      uint32_t have = 0;
      for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
        if (phi.getIncomingBlock(k) == from_bb) ++have;
      }
      while (have < needed) {
        phi.addIncoming(it->second, from_bb);
        ++have;
      }
    }
  }
  return true;
}

bool redirect_terminator_edge(llvm::Instruction* term, llvm::BasicBlock* old_bb, llvm::BasicBlock* new_bb) {
  if (!term || !term->isTerminator() || !old_bb || !new_bb) return false;
  llvm::BasicBlock* from_bb = term->getParent();
  if (!from_bb) return false;
  llvm::Function* fn = from_bb->getParent();
  if (!fn || old_bb->getParent() != fn || new_bb->getParent() != fn) return false;
  if (old_bb == new_bb || new_bb == &fn->getEntryBlock()) return false;

  uint32_t redirected_edges = 0;
  for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
    if (term->getSuccessor(s) == old_bb) {
      ++redirected_edges;
    }
  }
  if (redirected_edges == 0) return false;

  llvm::DominatorTree dt(*fn);
  if (!new_edge_preserves_dominance(dt, from_bb, new_bb)) return false;

  std::unordered_map<llvm::PHINode*, llvm::Value*> saved_incoming;
  for (auto& phi : new_bb->phis()) {
    int existing = phi.getBasicBlockIndex(from_bb);
    if (existing >= 0) {
      saved_incoming[&phi] = phi.getIncomingValue(static_cast<unsigned>(existing));
    } else if (new_bb == from_bb) {
      saved_incoming[&phi] = &phi;
    } else {
      return false;
    }
  }

  for (uint32_t e = 0; e < redirected_edges; ++e) {
    old_bb->removePredecessor(from_bb, /*KeepOneInputPHIs=*/true);
  }
  for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
    if (term->getSuccessor(s) == old_bb) {
      term->setSuccessor(s, new_bb);
    }
  }
  for (auto& phi : new_bb->phis()) {
    llvm::Value* chosen = saved_incoming.at(&phi);
    for (uint32_t e = 0; e < redirected_edges; ++e) {
      phi.addIncoming(chosen, from_bb);
    }
  }
  return true;
}

}  // namespace karyo::passes
