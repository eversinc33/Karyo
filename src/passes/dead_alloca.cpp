#include <karyo/llvm_passes.hpp>

#include <llvm/Analysis/PostDominators.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>

#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo {

namespace passes {

namespace {

bool is_lifetime_intrinsic(const llvm::Instruction* inst) {
  if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
    auto id = ii->getIntrinsicID();
    return id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end;
  }
  return false;
}

uint32_t run_dead_alloca_on_function(llvm::Function& F) {
  if (F.isDeclaration() || F.empty()) return 0;

  // 1. Collect static entry-block allocas and classify non-escaping ones.
  std::vector<llvm::AllocaInst*> candidates;
  for (llvm::Instruction& I : F.getEntryBlock()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->isStaticAlloca()) {
      candidates.push_back(ai);
    }
  }
  if (candidates.empty()) return 0;

  std::unordered_set<llvm::AllocaInst*> unescaped;
  std::unordered_map<llvm::Value*, std::unordered_set<llvm::AllocaInst*>> val_allocas;
  std::unordered_map<llvm::Instruction*, std::unordered_set<llvm::AllocaInst*>> access_allocas;
  std::unordered_map<llvm::AllocaInst*, std::vector<llvm::Instruction*>> alloca_writers;

  for (llvm::AllocaInst* ai : candidates) {
    bool escapes = false;
    std::vector<llvm::Value*> work{ai};
    std::unordered_set<llvm::Value*> seen{ai};
    std::vector<llvm::Instruction*> local_accesses;

    while (!work.empty() && !escapes) {
      llvm::Value* cur = work.back();
      work.pop_back();
      for (llvm::Use& u : cur->uses()) {
        llvm::User* usr = u.getUser();
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          if (u.getOperandNo() != 0) {
            escapes = true;
            break;
          }
          if (seen.insert(gep).second) work.push_back(gep);
        } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
          if (seen.insert(bc).second) work.push_back(bc);
        } else if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastInst>(usr)) {
          if (seen.insert(asc).second) work.push_back(asc);
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(usr)) {
          if (u.getOperandNo() == 0) {
            escapes = true;
            break;
          }
          if (seen.insert(sel).second) work.push_back(sel);
        } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(usr)) {
          if (seen.insert(phi).second) work.push_back(phi);
        } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(usr)) {
          if (ld->isVolatile() || ld->isAtomic()) {
            escapes = true;
            break;
          }
          local_accesses.push_back(ld);
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          if (st->isVolatile() || st->isAtomic() || u.getOperandNo() != 1) {
            escapes = true;
            break;
          }
          local_accesses.push_back(st);
        } else if (auto* ms = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
          if (ms->isVolatile() || u.getOperandNo() != 0) {
            escapes = true;
            break;
          }
          local_accesses.push_back(ms);
        } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(usr); inst && is_lifetime_intrinsic(inst)) {
          local_accesses.push_back(inst);
        } else {
          escapes = true;
          break;
        }
      }
    }

    if (!escapes) {
      unescaped.insert(ai);
      for (llvm::Value* v : seen) {
        val_allocas[v].insert(ai);
      }
      for (llvm::Instruction* acc : local_accesses) {
        access_allocas[acc].insert(ai);
      }
    }
  }

  if (unescaped.empty()) return 0;

  // Ensure any PHI/Select merging a non-escaping alloca pointer with an external/escaping
  // pointer conservatively promotes those allocas back to escaping.
  auto is_known_unescaped_ptr = [&](llvm::Value* v) -> bool {
    if (llvm::isa<llvm::ConstantPointerNull>(v) || llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v)) {
      return true;
    }
    auto it = val_allocas.find(v);
    if (it == val_allocas.end() || it->second.empty()) return false;
    for (llvm::AllocaInst* a : it->second) {
      if (!unescaped.contains(a)) return false;
    }
    return true;
  };
  bool taint_changed = true;
  while (taint_changed) {
    taint_changed = false;
    for (const auto& [v, aset] : val_allocas) {
      bool any_unesc = false;
      for (llvm::AllocaInst* a : aset) {
        if (unescaped.contains(a)) {
          any_unesc = true;
          break;
        }
      }
      if (!any_unesc) continue;
      bool bad_merge = false;
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
        if (!is_known_unescaped_ptr(sel->getTrueValue()) || !is_known_unescaped_ptr(sel->getFalseValue())) {
          bad_merge = true;
        }
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (llvm::Value* inc : phi->incoming_values()) {
          if (!is_known_unescaped_ptr(inc)) {
            bad_merge = true;
            break;
          }
        }
      }
      if (bad_merge) {
        for (llvm::AllocaInst* a : aset) {
          if (unescaped.erase(a) > 0) taint_changed = true;
        }
      }
    }
  }
  if (unescaped.empty()) return 0;

  for (const auto& [acc, aset] : access_allocas) {
    if (llvm::isa<llvm::StoreInst>(acc) || llvm::isa<llvm::MemSetInst>(acc)) {
      for (llvm::AllocaInst* a : aset) {
        if (unescaped.contains(a)) {
          alloca_writers[a].push_back(acc);
        }
      }
    }
  }

  // 2. Build reverse dominance frontier (control dependence) via PostDominatorTree.
  llvm::PostDominatorTree PDT(F);
  std::unordered_map<llvm::BasicBlock*, std::vector<llvm::BasicBlock*>> ctrl_dep;
  for (llvm::BasicBlock& P : F) {
    llvm::Instruction* term = P.getTerminator();
    if (!term || term->getNumSuccessors() < 2) continue;
    auto* pnode = PDT.getNode(&P);
    llvm::DomTreeNode* ipdom = pnode ? pnode->getIDom() : nullptr;
    for (unsigned si = 0; si < term->getNumSuccessors(); ++si) {
      llvm::BasicBlock* S = term->getSuccessor(si);
      llvm::DomTreeNode* runner = PDT.getNode(S);
      while (runner && runner != ipdom) {
        if (llvm::BasicBlock* rb = runner->getBlock()) {
          ctrl_dep[rb].push_back(&P);
        }
        runner = runner->getIDom();
      }
    }
  }

  // 3. Backward liveness from all observable roots, propagating through SSA, control dependence,
  //    and non-escaping alloca memory edges.
  std::unordered_set<llvm::Instruction*> live_insts;
  std::unordered_set<llvm::BasicBlock*> live_blocks;
  std::unordered_set<llvm::AllocaInst*> live_allocas;
  std::deque<llvm::Instruction*> work;

  auto mark_live = [&](llvm::Instruction* I) {
    if (!I) return;
    if (live_insts.insert(I).second) {
      work.push_back(I);
    }
  };

  auto is_unescaped_only = [&](llvm::Instruction* acc) -> bool {
    auto it = access_allocas.find(acc);
    if (it == access_allocas.end() || it->second.empty()) return false;
    for (llvm::AllocaInst* a : it->second) {
      if (!unescaped.contains(a)) return false;
    }
    return true;
  };

  for (llvm::BasicBlock& BB : F) {
    if (!PDT.getNode(&BB)) {
      // Conservatively preserve blocks that may not reach any exit (potential infinite loops).
      mark_live(BB.getTerminator());
    }
    for (llvm::Instruction& I : BB) {
      if (llvm::isa<llvm::ReturnInst>(&I) || llvm::isa<llvm::ResumeInst>(&I) || llvm::isa<llvm::UnreachableInst>(&I) ||
          llvm::isa<llvm::IndirectBrInst>(&I) || llvm::isa<llvm::InvokeInst>(&I)) {
        mark_live(&I);
      } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        if (st->isVolatile() || st->isAtomic() || !is_unescaped_only(st)) {
          mark_live(st);
        }
      } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (ld->isVolatile() || ld->isAtomic()) {
          mark_live(ld);
        }
      } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
        if (is_lifetime_intrinsic(cb)) continue;
        if (auto* ms = llvm::dyn_cast<llvm::MemSetInst>(cb); ms && !ms->isVolatile() && is_unescaped_only(ms)) {
          continue;
        }
        if (!cb->doesNotAccessMemory()) {
          mark_live(cb);
        }
      }
    }
  }

  while (!work.empty()) {
    llvm::Instruction* I = work.front();
    work.pop_front();

    if (llvm::BasicBlock* BB = I->getParent(); BB && live_blocks.insert(BB).second) {
      if (auto cdit = ctrl_dep.find(BB); cdit != ctrl_dep.end()) {
        for (llvm::BasicBlock* P : cdit->second) {
          mark_live(P->getTerminator());
        }
      }
    }

    for (llvm::Value* op : I->operands()) {
      if (auto* op_i = llvm::dyn_cast<llvm::Instruction>(op)) {
        mark_live(op_i);
      }
    }

    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(I)) {
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        if (llvm::BasicBlock* pred = phi->getIncomingBlock(i)) {
          mark_live(pred->getTerminator());
        }
      }
    }

    if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(I)) {
      if (auto it = access_allocas.find(ld); it != access_allocas.end()) {
        for (llvm::AllocaInst* a : it->second) {
          if (unescaped.contains(a) && live_allocas.insert(a).second) {
            if (auto wit = alloca_writers.find(a); wit != alloca_writers.end()) {
              for (llvm::Instruction* w : wit->second) {
                mark_live(w);
              }
            }
          }
        }
      }
    }
  }

  // 4. Eliminate every unescaped alloca never reached by any live root.
  std::unordered_set<llvm::AllocaInst*> dead_allocas;
  for (llvm::AllocaInst* a : unescaped) {
    if (!live_allocas.contains(a)) {
      dead_allocas.insert(a);
    }
  }
  if (dead_allocas.empty()) return 0;

  uint32_t changes = 0;
  std::vector<llvm::Instruction*> to_erase;
  for (llvm::BasicBlock& BB : F) {
    for (llvm::Instruction& I : BB) {
      auto it = access_allocas.find(&I);
      if (it == access_allocas.end() || it->second.empty()) continue;
      bool all_dead = true;
      for (llvm::AllocaInst* a : it->second) {
        if (!dead_allocas.contains(a)) {
          all_dead = false;
          break;
        }
      }
      if (!all_dead) continue;
      if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (!ld->use_empty()) {
          ld->replaceAllUsesWith(llvm::Constant::getNullValue(ld->getType()));
        }
        to_erase.push_back(ld);
      } else if (llvm::isa<llvm::StoreInst>(&I) || llvm::isa<llvm::MemSetInst>(&I) || is_lifetime_intrinsic(&I)) {
        to_erase.push_back(&I);
      }
    }
  }

  for (llvm::Instruction* dead : to_erase) {
    dead->eraseFromParent();
    ++changes;
  }

  // Sweep now-dead pointer GEPs/casts/PHIs/selects and dead allocas iteratively.
  bool swept = true;
  while (swept) {
    swept = false;
    std::vector<llvm::Instruction*> dead_ptrs;
    for (llvm::BasicBlock& BB : F) {
      for (llvm::Instruction& I : BB) {
        if (!I.use_empty()) continue;
        if (llvm::isa<llvm::GetElementPtrInst>(&I) || llvm::isa<llvm::BitCastInst>(&I) ||
            llvm::isa<llvm::AddrSpaceCastInst>(&I) || llvm::isa<llvm::SelectInst>(&I) || llvm::isa<llvm::PHINode>(&I)) {
          if (val_allocas.contains(&I)) {
            dead_ptrs.push_back(&I);
          }
        }
      }
    }
    for (llvm::Instruction* dp : dead_ptrs) {
      dp->eraseFromParent();
      swept = true;
      ++changes;
    }
  }

  for (llvm::AllocaInst* a : dead_allocas) {
    if (a->use_empty()) {
      a->eraseFromParent();
      ++changes;
    }
  }

  return changes;
}

}  // namespace

uint32_t eliminate_dead_allocas(llvm::Module& mod) {
  uint32_t total = 0;
  for (llvm::Function& F : mod) {
    total += run_dead_alloca_on_function(F);
  }
  return total;
}

}  // namespace passes

}  // namespace karyo
