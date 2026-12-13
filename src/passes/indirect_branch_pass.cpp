#include "cfg_rewrite.hpp"

#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::passes {

uint32_t resolve_indirect_branches(llvm::Module& mod, Arch arch, const OverlayMap* overlay, uint32_t max_targets,
                                   uint32_t timeout_ms) {
  std::vector<EnumeratedIndirectSite> sites =
      SmtEngine::enumerate_indirect_sites(mod, arch, overlay, max_targets, timeout_ms, /*max_loop_iters=*/4);
  if (sites.empty()) return 0;

  // Group enumerated sites by owning Function so multi-function modules are handled cleanly.
  std::vector<llvm::Function*> func_order;
  std::unordered_map<llvm::Function*, std::vector<const EnumeratedIndirectSite*>> sites_by_func;
  for (const auto& site : sites) {
    if (!site.call) continue;
    llvm::Function* F = const_cast<llvm::CallInst*>(site.call)->getFunction();
    if (!F) continue;
    auto [it, inserted] = sites_by_func.try_emplace(F);
    if (inserted) func_order.push_back(F);
    it->second.push_back(&site);
  }
  if (func_order.empty()) return 0;

  uint32_t resolved = 0;
  for (llvm::Function* F : func_order) {
    // Map entry `!karyo.va` metadata -> BasicBlock* (ambiguity fails closed).
    std::unordered_map<VA, llvm::BasicBlock*> va_blocks;
    std::unordered_set<VA> ambiguous_vas;
    for (auto& BB : *F) {
      if (auto bva = ir::block_entry_va(BB)) {
        const VA masked = ir::mask_va(*bva, arch);
        if (ambiguous_vas.contains(masked)) continue;
        auto [it, inserted] = va_blocks.emplace(masked, &BB);
        if (!inserted && it->second != &BB) {
          va_blocks.erase(it);
          ambiguous_vas.insert(masked);
        }
      }
    }

    // Collect all planned rewrites before mutating `F` so block creation never invalidates iterators.
    struct PlannedRewrite {
      llvm::CallInst* jmp_call = nullptr;
      llvm::BasicBlock* bb = nullptr;
      std::vector<std::pair<uint64_t, llvm::BasicBlock*>> matched;
    };
    std::vector<PlannedRewrite> plan;
    std::unordered_set<llvm::BasicBlock*> planned_bbs;

    for (const EnumeratedIndirectSite* site : sites_by_func[F]) {
      const auto& tset = site->target_set;
      if (!tset.complete || tset.targets.empty()) continue;

      auto* jmp_call = const_cast<llvm::CallInst*>(site->call);
      if (!jmp_call || jmp_call->arg_size() < 1) continue;
      llvm::BasicBlock* bb = jmp_call->getParent();
      if (!bb || planned_bbs.contains(bb)) continue;

      llvm::Value* target_val = jmp_call->getArgOperand(0);
      if (!llvm::isa<llvm::IntegerType>(target_val->getType())) continue;

      std::vector<std::pair<uint64_t, llvm::BasicBlock*>> matched;
      matched.reserve(tset.targets.size());
      bool all_matched = true;
      for (VA t : tset.targets) {
        const VA masked = ir::mask_va(t, arch);
        if (ambiguous_vas.contains(masked)) {
          all_matched = false;
          break;
        }
        auto it = va_blocks.find(masked);
        if (it == va_blocks.end() || it->second == &F->getEntryBlock()) {
          all_matched = false;
          break;
        }
        matched.emplace_back(static_cast<uint64_t>(masked), it->second);
      }
      if (!all_matched) continue;

      planned_bbs.insert(bb);
      plan.push_back({jmp_call, bb, std::move(matched)});
    }

    for (const auto& rw : plan) {
      const std::string def_name = (rw.bb->getName() + ".ind_default").str();
      if (rewrite_indirect_br_to_switch(rw.jmp_call, rw.jmp_call->getArgOperand(0), rw.matched,
                                        /*default_dest=*/nullptr, /*create_unreachable_default=*/true, def_name)) {
        ++resolved;
      }
    }
  }
  return resolved;
}

}  // namespace karyo::passes
