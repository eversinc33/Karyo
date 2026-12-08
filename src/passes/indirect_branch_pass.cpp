#include <karyo/llvm_passes.hpp>
#include <karyo/z3_engine.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <iterator>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::passes {

uint32_t resolve_indirect_branches(llvm::Module& mod, Arch arch, const OverlayMap* overlay, uint32_t max_targets,
                                   uint32_t timeout_ms) {
  std::vector<EnumeratedIndirectSite> sites =
      Z3Engine::enumerate_indirect_sites(mod, arch, overlay, max_targets, timeout_ms, /*max_loop_iters=*/4);
  if (sites.empty()) return 0;

  llvm::Function* F = nullptr;
  for (const auto& site : sites) {
    if (site.call) {
      F = const_cast<llvm::CallInst*>(site.call)->getFunction();
      break;
    }
  }
  if (!F) return 0;

  // Map `bb_<hex>` -> BasicBlock*
  std::unordered_map<VA, llvm::BasicBlock*> va_blocks;
  for (auto& BB : *F) {
    llvm::StringRef nm = BB.getName();
    if (nm.starts_with("bb_")) {  // KARYO-ALLOW: Karyo lifted block name prefix
      uint64_t bva = 0;
      if (!nm.drop_front(3).getAsInteger(16, bva)) {
        va_blocks[static_cast<VA>(bva)] = &BB;
      }
    }
  }

  // Collect all planned rewrites before mutating `F` so block creation never invalidates iterators.
  struct PlannedRewrite {
    llvm::CallInst* jmp_call = nullptr;
    llvm::BasicBlock* bb = nullptr;
    std::vector<std::pair<VA, llvm::BasicBlock*>> matched;
  };
  std::vector<PlannedRewrite> plan;
  std::unordered_set<llvm::BasicBlock*> planned_bbs;

  for (const auto& site : sites) {
    const auto& tset = site.target_set;
    if (!tset.complete || tset.targets.empty()) continue;

    auto* jmp_call = const_cast<llvm::CallInst*>(site.call);
    if (!jmp_call || jmp_call->arg_size() < 1) continue;
    llvm::BasicBlock* bb = jmp_call->getParent();
    if (!bb || planned_bbs.contains(bb)) continue;

    llvm::Value* target_val = jmp_call->getArgOperand(0);
    if (!llvm::isa<llvm::IntegerType>(target_val->getType())) continue;

    std::vector<std::pair<VA, llvm::BasicBlock*>> matched;
    matched.reserve(tset.targets.size());
    bool all_matched = true;
    for (VA t : tset.targets) {
      auto it = va_blocks.find(t);
      if (it == va_blocks.end() || it->second == &F->getEntryBlock()) {
        all_matched = false;
        break;
      }
      matched.emplace_back(t, it->second);
    }
    if (!all_matched) continue;

    planned_bbs.insert(bb);
    plan.push_back({jmp_call, bb, std::move(matched)});
  }

  uint32_t resolved = 0;
  for (const auto& rw : plan) {
    llvm::BasicBlock* bb = rw.bb;
    llvm::CallInst* jmp_call = rw.jmp_call;
    llvm::Value* target_val = jmp_call->getArgOperand(0);
    auto* int_ty = llvm::cast<llvm::IntegerType>(target_val->getType());

    // Always use a dedicated unreachable default arm rather than redirecting unlisted values
    // to an arbitrary old successor.
    llvm::BasicBlock* def_dest = llvm::BasicBlock::Create(F->getContext(), bb->getName() + ".ind_default", F);
    {
      llvm::IRBuilder<> db(def_dest);
      db.CreateUnreachable();
    }

    std::set<llvm::BasicBlock*> matched_bbs;
    for (const auto& [_, dest_bb] : rw.matched) {
      matched_bbs.insert(dest_bb);
    }

    bool need_dom = false;
    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        if (phi.getBasicBlockIndex(bb) < 0 && dest_bb != bb) {
          need_dom = true;
          break;
        }
      }
      if (need_dom) break;
    }
    std::optional<llvm::DominatorTree> DT;
    if (need_dom) DT.emplace(*F);

    std::unordered_map<llvm::PHINode*, llvm::Value*> saved_incoming;
    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        int idx = phi.getBasicBlockIndex(bb);
        if (idx >= 0) {
          saved_incoming[&phi] = phi.getIncomingValue(static_cast<unsigned>(idx));
        } else if (dest_bb == bb) {
          saved_incoming[&phi] = &phi;
        } else {
          llvm::Value* unique_val = nullptr;
          bool ambiguous = false;
          for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
            llvm::Value* iv = phi.getIncomingValue(k);
            if (llvm::isa<llvm::UndefValue>(iv)) continue;
            if (!unique_val) {
              unique_val = iv;
            } else if (unique_val != iv) {
              ambiguous = true;
              break;
            }
          }
          bool dom_ok = unique_val && !ambiguous &&
                        (llvm::isa<llvm::Constant>(unique_val) || llvm::isa<llvm::Argument>(unique_val) ||
                         (DT && DT->dominates(unique_val, jmp_call)));
          saved_incoming[&phi] = dom_ok ? unique_val : llvm::UndefValue::get(phi.getType());
        }
      }
    }

    if (auto* term = bb->getTerminator()) {
      std::set<llvm::BasicBlock*> old_succs;
      for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
        llvm::BasicBlock* succ = term->getSuccessor(s);
        if (!matched_bbs.contains(succ)) old_succs.insert(succ);
      }
      for (llvm::BasicBlock* os : old_succs) {
        os->removePredecessor(bb);
      }
    }

    // Erase all instructions after `jmp_call` (up to & including the old terminator), then `jmp_call`.
    std::vector<llvm::Instruction*> to_erase;
    for (auto it = std::next(jmp_call->getIterator()); it != bb->end(); ++it) {
      to_erase.push_back(&*it);
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->dropAllReferences();
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->eraseFromParent();
    }
    jmp_call->eraseFromParent();

    llvm::IRBuilder<> B(bb);
    auto* sw = B.CreateSwitch(target_val, def_dest, static_cast<unsigned>(rw.matched.size()));
    for (const auto& [tva, dest_bb] : rw.matched) {
      sw->addCase(llvm::ConstantInt::get(int_ty, tva), dest_bb);
    }

    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        if (phi.getBasicBlockIndex(bb) < 0) {
          llvm::Value* v = saved_incoming.count(&phi) ? saved_incoming[&phi] : llvm::UndefValue::get(phi.getType());
          phi.addIncoming(v, bb);
        }
      }
    }

    ++resolved;
  }
  return resolved;
}

}  // namespace karyo::passes
