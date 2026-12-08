#pragma once

#include <llvm/ADT/StringRef.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace llvm {
class BasicBlock;
class Function;
class Instruction;
class Value;
}  // namespace llvm

namespace karyo::passes {

/// Looks up a basic block in `fn` by explicit IR name or `ModuleSlotTracker` numeric slot.
llvm::BasicBlock* find_block_by_display_name(llvm::Function& fn, llvm::StringRef name);

/// Validates SSA/PHI/dominance safety and rewrites an indirect-branch site (`IndirectBrInst` or
/// `@karyo.jump_indirect`) into a `SwitchInst` with exact multi-edge PHI maintenance.
/// Fails closed (returns `false` without mutating IR) if any destination block has non-trivial
/// PHIs lacking an entry from `site_inst->getParent()`, if a new edge would violate dominance,
/// or if case values overflow or collide at `target_val`'s integer width.
bool rewrite_indirect_br_to_switch(llvm::Instruction* site_inst, llvm::Value* target_val,
                                   const std::vector<std::pair<uint64_t, llvm::BasicBlock*>>& cases,
                                   llvm::BasicBlock* default_dest, bool create_unreachable_default,
                                   llvm::StringRef default_name);

/// Validates SSA/PHI/dominance safety and redirects all edges of `term` targeting `old_bb`
/// onto `new_bb`, updating PHIs with exact edge multiplicity before modifying `term`.
bool redirect_terminator_edge(llvm::Instruction* term, llvm::BasicBlock* old_bb, llvm::BasicBlock* new_bb);

}  // namespace karyo::passes
