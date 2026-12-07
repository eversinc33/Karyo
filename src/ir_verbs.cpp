#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>

#include "passes/pass_utils.hpp"

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ModuleSlotTracker.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace karyo {

namespace {

llvm::Function* primary_defined_function(llvm::Module& mod, const std::string& preferred) {
  if (!preferred.empty()) {
    if (auto* f = mod.getFunction(preferred); f && !f->isDeclaration()) {
      return f;
    }
  }
  for (auto& f : mod) {
    if (!f.isDeclaration()) return &f;
  }
  return nullptr;
}

llvm::Instruction* lookup_instruction(llvm::Function* fn, uint32_t bb_index, uint32_t inst_index) {
  if (!fn) throw std::invalid_argument("Module has no defined function");
  uint32_t b_i = 0;
  for (auto& BB : *fn) {
    if (b_i == bb_index) {
      uint32_t i_i = 0;
      for (auto& I : BB) {
        if (i_i == inst_index) return &I;
        ++i_i;
      }
      throw std::out_of_range("inst_index out of range for basic block");
    }
    ++b_i;
  }
  throw std::out_of_range("bb_index out of range for function");
}

llvm::BasicBlock* find_block_by_name(llvm::Function* fn, const std::string& name) {
  if (!fn) return nullptr;
  for (auto& BB : *fn) {
    if (BB.getName() == name) return &BB;
  }
  return nullptr;
}

std::string type_to_string(const llvm::Type* ty) {
  if (!ty) return "";
  std::string s;
  llvm::raw_string_ostream os(s);
  ty->print(os);
  return s;
}

std::string value_display_name(const llvm::Value* v, llvm::ModuleSlotTracker& mst) {
  if (!v) return "";
  if (llvm::isa<llvm::BasicBlock>(v)) {
    if (v->hasName()) return v->getName().str();
    int slot = mst.getLocalSlot(v);
    return slot >= 0 ? std::to_string(slot) : "";
  }
  if (llvm::isa<llvm::GlobalValue>(v)) {
    if (v->hasName()) return "@" + v->getName().str();
    return "";
  }
  if (v->hasName()) return "%" + v->getName().str();
  if (!v->getType()->isVoidTy() && !llvm::isa<llvm::Constant>(v)) {
    int slot = mst.getLocalSlot(v);
    if (slot >= 0) return "%" + std::to_string(slot);
  }
  return "";
}

std::string strip_leading_at(const std::string& s) {
  if (!s.empty() && s[0] == '@') return s.substr(1);
  return s;
}

bool is_value_op(IRTransactionOpKind kind) {
  return kind == IRTransactionOpKind::ReplaceConst || kind == IRTransactionOpKind::FoldICmp ||
         kind == IRTransactionOpKind::ReplaceSymbolAddr;
}

bool is_cfg_op(IRTransactionOpKind kind) {
  return kind == IRTransactionOpKind::FoldBranch || kind == IRTransactionOpKind::RedirectBranch ||
         kind == IRTransactionOpKind::ReplaceIndirectBr || kind == IRTransactionOpKind::PruneSwitchDefault;
}

bool apply_replace_indirect_br(llvm::Function* fn, llvm::LLVMContext& ctx, Arch arch, llvm::Instruction* I,
                               const std::vector<std::pair<uint64_t, std::string>>& cases,
                               const std::string& default_block, const std::function<llvm::DominatorTree&()>& get_dt) {
  llvm::BasicBlock* bb = I->getParent();

  llvm::Value* target_val = nullptr;
  bool is_indirect_br = false;
  if (auto* ibr = llvm::dyn_cast<llvm::IndirectBrInst>(I)) {
    is_indirect_br = true;
    llvm::IRBuilder<> B(ibr);
    auto* iptr_ty = llvm::Type::getIntNTy(ctx, arch == Arch::X86_64 ? 64 : 32);
    target_val = B.CreatePtrToInt(ibr->getAddress(), iptr_ty);
  } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
    if (!ci->getCalledFunction() || ci->getCalledFunction()->getName() != intrinsics::kJumpIndirect ||
        ci->arg_size() < 1) {
      return false;
    }
    target_val = ci->getArgOperand(0);
    if (!target_val->getType()->isIntegerTy()) {
      return false;
    }
  } else {
    return false;
  }

  auto* target_int_ty = llvm::cast<llvm::IntegerType>(target_val->getType());

  std::vector<std::pair<uint64_t, llvm::BasicBlock*>> resolved_cases;
  resolved_cases.reserve(cases.size());
  for (const auto& [val, bname] : cases) {
    llvm::BasicBlock* tbb = find_block_by_name(fn, bname);
    if (!tbb || tbb == &fn->getEntryBlock()) return false;
    resolved_cases.emplace_back(val, tbb);
  }

  llvm::BasicBlock* def_bb = nullptr;
  if (!default_block.empty()) {
    def_bb = find_block_by_name(fn, default_block);
    if (!def_bb || def_bb == &fn->getEntryBlock()) return false;
  } else {
    def_bb = llvm::BasicBlock::Create(ctx, "karyo_switch_default", fn);
    llvm::IRBuilder<> DB(def_bb);
    DB.CreateUnreachable();
  }

  // Count how many switch edges will target each destination block (LLVM requires one PHI
  // incoming entry per predecessor edge, including duplicate cases and default edge).
  std::unordered_map<llvm::BasicBlock*, uint32_t> target_edge_counts;
  target_edge_counts[def_bb] += 1;
  for (const auto& [_, tbb] : resolved_cases) {
    target_edge_counts[tbb] += 1;
  }

  // Compute dominators and preserve any existing PHI incoming values from `bb` before
  // removing the old terminator.
  llvm::DominatorTree& DT = get_dt();
  llvm::Instruction* orig_term = bb->getTerminator();
  std::unordered_map<llvm::PHINode*, llvm::Value*> saved_incoming;
  for (const auto& [tbb, _] : target_edge_counts) {
    for (auto& phi : tbb->phis()) {
      int idx = phi.getBasicBlockIndex(bb);
      if (idx >= 0) {
        saved_incoming[&phi] = phi.getIncomingValue(static_cast<unsigned>(idx));
      } else if (tbb == bb) {
        saved_incoming[&phi] = &phi;
      } else {
        // Only reuse an incoming value if all non-undef incoming values agree and dominate `bb`;
        // otherwise use `undef` rather than fabricating an arbitrary unrelated predecessor's value.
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
                       (orig_term && DT.dominates(unique_val, orig_term)));
        saved_incoming[&phi] = dom_ok ? unique_val : llvm::UndefValue::get(phi.getType());
      }
    }
  }

  // Remove old predecessor entries from old successors before dropping old terminator
  if (orig_term) {
    std::set<llvm::BasicBlock*> old_succs;
    for (unsigned s = 0; s < orig_term->getNumSuccessors(); ++s) {
      old_succs.insert(orig_term->getSuccessor(s));
    }
    for (llvm::BasicBlock* os : old_succs) {
      os->removePredecessor(bb, /*KeepOneInputPHIs=*/true);
    }
  }

  if (is_indirect_br) {
    I->eraseFromParent();
  } else {
    // Erase all instructions after the indirect jump call (up to & including terminator).
    // Replace remaining uses (and any saved PHI incoming values) with poison before erasing
    // so no dangling uses remain in other blocks.
    std::vector<llvm::Instruction*> to_erase;
    llvm::SmallPtrSet<llvm::Instruction*, 16> erase_set;
    for (auto it = std::next(I->getIterator()); it != bb->end(); ++it) {
      to_erase.push_back(&*it);
      erase_set.insert(&*it);
    }
    for (auto& [phi, val] : saved_incoming) {
      if (auto* vi = llvm::dyn_cast_or_null<llvm::Instruction>(val); vi && erase_set.count(vi)) {
        val = llvm::PoisonValue::get(vi->getType());
      }
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      llvm::Instruction* dead = *it;
      if (!dead->use_empty()) {
        dead->replaceAllUsesWith(llvm::PoisonValue::get(dead->getType()));
      }
      dead->eraseFromParent();
    }
    I->eraseFromParent();
  }

  llvm::IRBuilder<> B(bb);
  auto* sw = B.CreateSwitch(target_val, def_bb, static_cast<unsigned>(resolved_cases.size()));
  for (const auto& [val, tbb] : resolved_cases) {
    sw->addCase(llvm::ConstantInt::get(target_int_ty, val, false), tbb);
  }

  // Repair PHINodes in every switch target block so each edge from `bb` has a valid entry
  for (const auto& [tbb, needed] : target_edge_counts) {
    for (auto& phi : tbb->phis()) {
      llvm::Value* v = saved_incoming.count(&phi) ? saved_incoming[&phi] : llvm::UndefValue::get(phi.getType());
      // Count how many entries for `bb` remain (should be 0 after removePredecessor,
      // except if `tbb == bb` and `bb` wasn't an old successor).
      uint32_t have = 0;
      for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
        if (phi.getIncomingBlock(k) == bb) ++have;
      }
      while (have < needed) {
        phi.addIncoming(v, bb);
        ++have;
      }
    }
  }
  return true;
}

bool apply_redirect_branch(llvm::Function* fn, llvm::Instruction* I, const std::string& old_succ,
                           const std::string& new_succ, const std::function<llvm::DominatorTree&()>& get_dt) {
  if (!I->isTerminator()) return false;
  llvm::BasicBlock* bb = I->getParent();
  llvm::BasicBlock* old_bb = find_block_by_name(fn, old_succ);
  llvm::BasicBlock* new_bb = find_block_by_name(fn, new_succ);
  if (!old_bb || !new_bb || new_bb == &fn->getEntryBlock() || old_bb == new_bb) {
    return false;
  }

  uint32_t redirected_edges = 0;
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      ++redirected_edges;
    }
  }
  if (redirected_edges == 0) {
    return false;
  }

  llvm::DominatorTree& DT = get_dt();
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      I->setSuccessor(s, new_bb);
    }
  }

  // Fix up PHINodes in new_bb for the newly redirected edge(s) from `bb`
  for (auto& phi : new_bb->phis()) {
    llvm::Value* chosen = nullptr;
    int existing = phi.getBasicBlockIndex(bb);
    if (existing >= 0) {
      chosen = phi.getIncomingValue(static_cast<unsigned>(existing));
    } else if (new_bb == bb) {
      chosen = &phi;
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
                     DT.dominates(unique_val, I));
      chosen = dom_ok ? unique_val : llvm::UndefValue::get(phi.getType());
    }
    for (uint32_t e = 0; e < redirected_edges; ++e) {
      phi.addIncoming(chosen, bb);
    }
  }

  // If old_bb is no longer a successor of bb, update its PHIs
  bool still_succ = false;
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      still_succ = true;
      break;
    }
  }
  if (!still_succ) {
    old_bb->removePredecessor(bb);
  }
  return true;
}

}  // namespace

std::vector<IRBasicBlockInfo> LiftedModule::inspect_blocks() const {
  std::vector<IRBasicBlockInfo> out;
  const llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) return out;

  llvm::ModuleSlotTracker mst(mod_.get());
  mst.incorporateFunction(*fn);

  const unsigned karyo_va_kind = ctx_->getMDKindID(intrinsics::kMdVa);

  // Map Instruction* -> (bb_index, inst_index) for operand def references
  std::unordered_map<const llvm::Instruction*, std::pair<uint32_t, uint32_t>> inst_pos;
  uint32_t b_idx = 0;
  for (const auto& BB : *fn) {
    uint32_t i_idx = 0;
    for (const auto& I : BB) {
      inst_pos[&I] = {b_idx, i_idx};
      ++i_idx;
    }
    ++b_idx;
  }

  b_idx = 0;
  for (const auto& BB : *fn) {
    IRBasicBlockInfo binfo;
    binfo.index = b_idx;
    binfo.name = value_display_name(&BB, mst);

    for (const llvm::BasicBlock* pred : llvm::predecessors(&BB)) {
      binfo.preds.push_back(value_display_name(pred, mst));
    }
    for (const llvm::BasicBlock* succ : llvm::successors(&BB)) {
      binfo.succs.push_back(value_display_name(succ, mst));
    }

    uint32_t i_idx = 0;
    for (const auto& I : BB) {
      IRInstructionInfo iinfo;
      iinfo.bb_index = b_idx;
      iinfo.inst_index = i_idx;
      iinfo.parent = binfo.name;
      iinfo.name = value_display_name(&I, mst);
      iinfo.opcode = I.getOpcodeName();
      iinfo.type = type_to_string(I.getType());
      if (I.getType()->isIntegerTy()) {
        iinfo.bitwidth = I.getType()->getIntegerBitWidth();
      }
      if (I.getType()->isPointerTy()) {
        iinfo.addrspace = I.getType()->getPointerAddressSpace();
      } else if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        iinfo.addrspace = li->getPointerAddressSpace();
      } else if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        iinfo.addrspace = si->getPointerAddressSpace();
      }
      if (const auto* md = I.getMetadata(karyo_va_kind)) {
        if (md->getNumOperands() >= 1) {
          if (const auto* cam = llvm::dyn_cast<llvm::ConstantAsMetadata>(md->getOperand(0))) {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue())) {
              iinfo.va = ci->getZExtValue();
            }
          }
        }
      }
      if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
        if (const auto* callee = cb->getCalledFunction()) {
          iinfo.callee = callee->getName().str();
        }
      }
      if (const auto* cmp = llvm::dyn_cast<llvm::CmpInst>(&I)) {
        iinfo.predicate = llvm::CmpInst::getPredicateName(cmp->getPredicate()).str();
      }
      if (const auto* obo = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(&I)) {
        if (obo->hasNoUnsignedWrap()) iinfo.flags.push_back("nuw");
        if (obo->hasNoSignedWrap()) iinfo.flags.push_back("nsw");
      }
      if (const auto* peo = llvm::dyn_cast<llvm::PossiblyExactOperator>(&I)) {
        if (peo->isExact()) iinfo.flags.push_back("exact");
      }
      if (const auto* pdi = llvm::dyn_cast<llvm::PossiblyDisjointInst>(&I)) {
        if (pdi->isDisjoint()) iinfo.flags.push_back("disjoint");
      }
      if (const auto* pnni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(&I)) {
        if (pnni->hasNonNeg()) iinfo.flags.push_back("nneg");
      }
      if (const auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
        if (gep->isInBounds()) iinfo.flags.push_back("inbounds");
      }
      if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (li->isVolatile()) iinfo.flags.push_back("volatile");
        if (li->isAtomic()) iinfo.flags.push_back("atomic");
      } else if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        if (si->isVolatile()) iinfo.flags.push_back("volatile");
        if (si->isAtomic()) iinfo.flags.push_back("atomic");
      }
      iinfo.num_uses = I.getNumUses();
      {
        std::string txt;
        llvm::raw_string_ostream os(txt);
        I.print(os, mst);
        size_t first = txt.find_first_not_of(" \t");
        iinfo.text = (first == std::string::npos) ? txt : txt.substr(first);
      }

      iinfo.operands.reserve(I.getNumOperands());
      for (const llvm::Use& u : I.operands()) {
        const llvm::Value* op = u.get();
        IRValueInfo vinfo;
        vinfo.name = value_display_name(op, mst);
        vinfo.type = type_to_string(op->getType());
        if (op->getType()->isIntegerTy()) {
          vinfo.bitwidth = op->getType()->getIntegerBitWidth();
        }
        if (op->getType()->isPointerTy()) {
          vinfo.addrspace = op->getType()->getPointerAddressSpace();
        }
        vinfo.is_const = llvm::isa<llvm::Constant>(op);
        auto extract_const_int = [&](const llvm::ConstantInt* ci) {
          if (ci->getBitWidth() <= 64) {
            vinfo.const_int = ci->getZExtValue();
          } else {
            llvm::SmallString<64> s;
            ci->getValue().toStringUnsigned(s, 16);
            vinfo.const_int_hex = std::string(s.str());
          }
        };
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op)) {
          extract_const_int(ci);
        } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(op)) {
          if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
              extract_const_int(ci);
            }
          }
        }
        vinfo.is_arg = llvm::isa<llvm::Argument>(op);
        if (const auto* def_i = llvm::dyn_cast<llvm::Instruction>(op)) {
          vinfo.is_inst = true;
          if (auto it = inst_pos.find(def_i); it != inst_pos.end()) {
            vinfo.def_bb_index = it->second.first;
            vinfo.def_inst_index = it->second.second;
          }
        }
        iinfo.operands.push_back(std::move(vinfo));
      }

      if (!binfo.va.has_value() && iinfo.va.has_value()) {
        binfo.va = iinfo.va;
      }
      binfo.insts.push_back(std::move(iinfo));
      ++i_idx;
    }

    if (!binfo.va.has_value() && binfo.name.rfind("bb_", 0) == 0 && binfo.name.size() > 3) {
      try {
        size_t pos = 0;
        std::string hex = binfo.name.substr(3);
        VA parsed = std::stoull(hex, &pos, 16);
        if (pos == hex.size() && parsed >= 0x1000) {
          binfo.va = parsed;
        }
      } catch (...) {}
    }

    out.push_back(std::move(binfo));
    ++b_idx;
  }
  return out;
}

uint32_t LiftedModule::apply_transaction(const std::vector<IRTransactionOp>& ops) {
  if (ops.empty()) return 0;

  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) {
    throw std::invalid_argument("Module has no defined function");
  }

  // Phase A: Resolve all instruction handles and validate preconditions BEFORE any mutation.
  std::vector<llvm::BasicBlock*> bbs;
  bbs.reserve(fn->size());
  for (auto& BB : *fn) {
    bbs.push_back(&BB);
  }
  std::vector<std::vector<llvm::Instruction*>> bb_insts(bbs.size());
  std::vector<bool> bb_indexed(bbs.size(), false);

  std::vector<llvm::WeakVH> resolved_insts;
  resolved_insts.reserve(ops.size());

  std::unordered_map<llvm::Instruction*, size_t> value_op_idx;
  std::unordered_map<llvm::Instruction*, std::vector<size_t>> cfg_op_indices;

  for (size_t idx = 0; idx < ops.size(); ++idx) {
    const IRTransactionOp& op = ops[idx];
    if (op.bb_index >= bbs.size()) {
      throw std::out_of_range("bb_index out of range for function");
    }
    if (!bb_indexed[op.bb_index]) {
      llvm::BasicBlock* bb = bbs[op.bb_index];
      auto& insts = bb_insts[op.bb_index];
      insts.reserve(bb->size());
      for (auto& I : *bb) {
        insts.push_back(&I);
      }
      bb_indexed[op.bb_index] = true;
    }
    const auto& insts = bb_insts[op.bb_index];
    if (op.inst_index >= insts.size()) {
      throw std::out_of_range("inst_index out of range for basic block");
    }
    llvm::Instruction* I = insts[op.inst_index];
    resolved_insts.emplace_back(I);

    if (is_value_op(op.kind)) {
      auto [it, inserted] = value_op_idx.emplace(I, idx);
      if (!inserted) {
        const IRTransactionOp& prev = ops[it->second];
        if (prev.kind != op.kind) {
          throw std::invalid_argument("Conflicting value transaction operations on the same instruction");
        }
        if (op.kind == IRTransactionOpKind::ReplaceConst && prev.const_value != op.const_value) {
          throw std::invalid_argument("Conflicting ReplaceConst values on the same instruction");
        }
        if (op.kind == IRTransactionOpKind::FoldICmp && prev.bool_value != op.bool_value) {
          throw std::invalid_argument("Conflicting FoldICmp values on the same instruction");
        }
        if (op.kind == IRTransactionOpKind::ReplaceSymbolAddr &&
            strip_leading_at(prev.str_arg1) != strip_leading_at(op.str_arg1)) {
          throw std::invalid_argument("Conflicting ReplaceSymbolAddr symbol names on the same instruction");
        }
      }
    } else if (is_cfg_op(op.kind)) {
      auto& prev_list = cfg_op_indices[I];
      for (size_t prev_idx : prev_list) {
        const IRTransactionOp& prev = ops[prev_idx];
        if (prev.kind != op.kind) {
          throw std::invalid_argument("Conflicting CFG transaction operations on the same terminator");
        }
        if (op.kind == IRTransactionOpKind::FoldBranch && prev.bool_value != op.bool_value) {
          throw std::invalid_argument("Conflicting FoldBranch directions on the same branch");
        }
        if (op.kind == IRTransactionOpKind::RedirectBranch && prev.str_arg1 == op.str_arg1 &&
            prev.str_arg2 != op.str_arg2) {
          throw std::invalid_argument("Conflicting RedirectBranch targets for the same successor");
        }
        if (op.kind == IRTransactionOpKind::ReplaceIndirectBr &&
            (prev.str_arg1 != op.str_arg1 || prev.switch_cases != op.switch_cases)) {
          throw std::invalid_argument("Conflicting ReplaceIndirectBr targets on the same instruction");
        }
        if (op.kind == IRTransactionOpKind::PruneSwitchDefault && prev.fallback_case_val != op.fallback_case_val) {
          throw std::invalid_argument("Conflicting PruneSwitchDefault fallback values on the same switch");
        }
      }
      prev_list.push_back(idx);
    }

    switch (op.kind) {
      case IRTransactionOpKind::ReplaceConst:
        if (!I->getType()->isIntegerTy()) {
          throw std::invalid_argument(
              "ReplaceConst requires an integer-typed instruction (preserves addrspace safety)");
        }
        break;
      case IRTransactionOpKind::FoldICmp:
        if (!llvm::isa<llvm::ICmpInst>(I)) {
          throw std::invalid_argument("FoldICmp requires an 'icmp' instruction");
        }
        break;
      case IRTransactionOpKind::ReplaceSymbolAddr: {
        if (!I->getType()->isIntegerTy()) {
          throw std::invalid_argument("ReplaceSymbolAddr requires an integer-typed instruction");
        }
        if (strip_leading_at(op.str_arg1).empty()) {
          throw std::invalid_argument("ReplaceSymbolAddr requires a non-empty symbol_name");
        }
        break;
      }
      case IRTransactionOpKind::FoldBranch: {
        auto* bi = llvm::dyn_cast<llvm::BranchInst>(I);
        if (!bi || !bi->isConditional()) {
          throw std::invalid_argument("FoldBranch requires a conditional 'br' terminator");
        }
        break;
      }
      case IRTransactionOpKind::RedirectBranch: {
        if (!I->isTerminator()) {
          throw std::invalid_argument("RedirectBranch requires a terminator instruction");
        }
        llvm::BasicBlock* old_bb = find_block_by_name(fn, op.str_arg1);
        llvm::BasicBlock* new_bb = find_block_by_name(fn, op.str_arg2);
        if (!old_bb) throw std::invalid_argument("old_succ basic block not found: " + op.str_arg1);
        if (!new_bb) throw std::invalid_argument("new_succ basic block not found: " + op.str_arg2);
        if (new_bb == &fn->getEntryBlock()) {
          throw std::invalid_argument("Cannot redirect branch to function entry block: " + op.str_arg2);
        }
        if (old_bb != new_bb) {
          bool has_old_succ = false;
          for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
            if (I->getSuccessor(s) == old_bb) {
              has_old_succ = true;
              break;
            }
          }
          if (!has_old_succ) {
            throw std::invalid_argument("Terminator does not have successor: " + op.str_arg1);
          }
        }
        break;
      }
      case IRTransactionOpKind::ReplaceIndirectBr: {
        if (llvm::isa<llvm::IndirectBrInst>(I)) {
          // Valid indirectbr.
        } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
          if (!ci->getCalledFunction() || ci->getCalledFunction()->getName() != intrinsics::kJumpIndirect ||
              ci->arg_size() < 1) {
            throw std::invalid_argument("replace_indirect_br requires an indirectbr or jump_indirect intrinsic call");
          }
          if (!ci->getArgOperand(0)->getType()->isIntegerTy()) {
            throw std::invalid_argument("jump_indirect target operand must be integer-typed");
          }
        } else {
          throw std::invalid_argument("replace_indirect_br requires an indirectbr or jump_indirect intrinsic call");
        }
        std::set<uint64_t> seen_vals;
        for (const auto& [val, bname] : op.switch_cases) {
          if (!seen_vals.insert(val).second) {
            throw std::invalid_argument("Duplicate case value in replace_indirect_br");
          }
          llvm::BasicBlock* tbb = find_block_by_name(fn, bname);
          if (!tbb) {
            throw std::invalid_argument("Target basic block not found: " + bname);
          }
          if (tbb == &fn->getEntryBlock()) {
            throw std::invalid_argument("Cannot branch to function entry block: " + bname);
          }
        }
        if (!op.str_arg1.empty()) {
          llvm::BasicBlock* def_bb = find_block_by_name(fn, op.str_arg1);
          if (!def_bb) {
            throw std::invalid_argument("Default basic block not found: " + op.str_arg1);
          }
          if (def_bb == &fn->getEntryBlock()) {
            throw std::invalid_argument("Cannot branch to function entry block: " + op.str_arg1);
          }
        }
        break;
      }
      case IRTransactionOpKind::PruneSwitchDefault:
        if (!llvm::isa<llvm::SwitchInst>(I)) {
          throw std::invalid_argument("PruneSwitchDefault requires a 'switch' terminator");
        }
        break;
      case IRTransactionOpKind::EraseIfDead:
        break;
    }
  }

  // Capture bitcode snapshot before mutating so verification failure rolls back cleanly.
  auto rollback_bc = to_bitcode();

  // Phase B: Apply resolved operations.
  uint32_t applied = 0;
  std::vector<llvm::WeakVH> deferred_erase;
  llvm::DenseSet<llvm::Instruction*> value_replaced;
  std::unique_ptr<llvm::DominatorTree> dt;
  auto get_dt = [&]() -> llvm::DominatorTree& {
    if (!dt) dt = std::make_unique<llvm::DominatorTree>(*fn);
    return *dt;
  };

  for (size_t idx = 0; idx < ops.size(); ++idx) {
    const IRTransactionOp& op = ops[idx];
    auto* I = llvm::dyn_cast_or_null<llvm::Instruction>(resolved_insts[idx]);
    if (!I) continue;

    switch (op.kind) {
      case IRTransactionOpKind::ReplaceConst: {
        if (!value_replaced.insert(I).second) break;
        auto* c = llvm::ConstantInt::get(I->getType(), op.const_value, false);
        I->replaceAllUsesWith(c);
        if (op.erase_if_unused && !I->isTerminator()) {
          const auto* li = llvm::dyn_cast<llvm::LoadInst>(I);
          bool safe_to_erase = !I->mayHaveSideEffects() && (!li || (!li->isVolatile() && !li->isAtomic()));
          if (safe_to_erase) {
            deferred_erase.emplace_back(I);
          }
        }
        ++applied;
        break;
      }
      case IRTransactionOpKind::FoldICmp: {
        auto* icmp = llvm::dyn_cast<llvm::ICmpInst>(I);
        if (!icmp || !value_replaced.insert(I).second) break;
        llvm::Constant* replacement = op.bool_value ? llvm::Constant::getAllOnesValue(icmp->getType())
                                                    : llvm::Constant::getNullValue(icmp->getType());
        icmp->replaceAllUsesWith(replacement);
        if (op.erase_if_unused) {
          deferred_erase.emplace_back(icmp);
        }
        ++applied;
        break;
      }
      case IRTransactionOpKind::ReplaceSymbolAddr: {
        if (!value_replaced.insert(I).second) break;
        std::string sym_name = strip_leading_at(op.str_arg1);
        llvm::Function* sym_fn = mod_->getFunction(sym_name);
        if (!sym_fn) {
          auto* fty = llvm::FunctionType::get(I->getType(), /*isVarArg=*/true);
          sym_fn = llvm::Function::Create(fty, llvm::GlobalValue::ExternalLinkage, sym_name, mod_.get());
          sym_fn->setDSOLocal(true);
        }
        llvm::IRBuilder<> B(I);
        llvm::Value* pti = B.CreatePtrToInt(sym_fn, I->getType());
        if (auto* pti_i = llvm::dyn_cast<llvm::Instruction>(pti)) {
          pti_i->takeName(I);
        }
        I->replaceAllUsesWith(pti);
        if (op.erase_if_unused && !I->isTerminator()) {
          if (llvm::isa<llvm::CallInst>(I)) {
            I->eraseFromParent();
          } else {
            const auto* li = llvm::dyn_cast<llvm::LoadInst>(I);
            bool safe_to_erase = !I->mayHaveSideEffects() && (!li || (!li->isVolatile() && !li->isAtomic()));
            if (safe_to_erase) {
              deferred_erase.emplace_back(I);
            }
          }
        }
        ++applied;
        break;
      }
      case IRTransactionOpKind::FoldBranch: {
        auto* bi = llvm::dyn_cast<llvm::BranchInst>(I);
        if (!bi || !bi->isConditional()) break;
        llvm::BasicBlock* bb = bi->getParent();
        llvm::BasicBlock* live = op.bool_value ? bi->getSuccessor(0) : bi->getSuccessor(1);
        llvm::BasicBlock* dead = op.bool_value ? bi->getSuccessor(1) : bi->getSuccessor(0);
        dead->removePredecessor(bb, /*KeepOneInputPHIs=*/true);
        auto* new_br = llvm::BranchInst::Create(live, bb);
        if (auto* md = bi->getMetadata(ctx_->getMDKindID(intrinsics::kMdVa))) {
          new_br->setMetadata(ctx_->getMDKindID(intrinsics::kMdVa), md);
        }
        bi->eraseFromParent();
        dt.reset();
        ++applied;
        break;
      }
      case IRTransactionOpKind::RedirectBranch: {
        if (apply_redirect_branch(fn, I, op.str_arg1, op.str_arg2, get_dt)) {
          dt.reset();
          ++applied;
        }
        break;
      }
      case IRTransactionOpKind::ReplaceIndirectBr: {
        if (apply_replace_indirect_br(fn, *ctx_, arch_, I, op.switch_cases, op.str_arg1, get_dt)) {
          dt.reset();
          ++applied;
        }
        break;
      }
      case IRTransactionOpKind::PruneSwitchDefault: {
        auto* sw = llvm::dyn_cast<llvm::SwitchInst>(I);
        if (!sw || sw->getNumCases() == 0 || !passes::is_switch_provably_covered(sw)) break;
        std::optional<llvm::APInt> fallback_ap;
        if (op.fallback_case_val.has_value()) {
          auto* cond_ty = llvm::cast<llvm::IntegerType>(sw->getCondition()->getType());
          fallback_ap = llvm::APInt(cond_ty->getBitWidth(), *op.fallback_case_val, false);
        }
        if (passes::prune_switch_default(sw, fallback_ap)) {
          dt.reset();
          ++applied;
        }
        break;
      }
      case IRTransactionOpKind::EraseIfDead: {
        if (!I->isTerminator() && I->use_empty() && !I->mayHaveSideEffects()) {
          I->eraseFromParent();
          ++applied;
        }
        break;
      }
    }
  }

  for (auto it = deferred_erase.rbegin(); it != deferred_erase.rend(); ++it) {
    if (auto* dead = llvm::dyn_cast_or_null<llvm::Instruction>(*it)) {
      if (!dead->isTerminator() && dead->use_empty()) {
        const auto* li = llvm::dyn_cast<llvm::LoadInst>(dead);
        bool safe_to_erase = !dead->mayHaveSideEffects() && (!li || (!li->isVolatile() && !li->isAtomic()));
        if (safe_to_erase) {
          dead->eraseFromParent();
        }
      }
    }
  }

  // Phase C: Single verification pass; rollback on failure.
  if (applied > 0) {
    std::string err;
    if (!verify(&err)) {
      mod_.reset();
      ctx_.reset();
      auto restored = from_bitcode(rollback_bc, arch_, entry_va_);
      restored->func_name_ = func_name_;
      restored->image_base_ = image_base_;
      restored->image_end_ = image_end_;
      *this = std::move(*restored);
      throw std::runtime_error("IR verification failed after apply_transaction: " + err);
    }
  }

  return applied;
}

bool LiftedModule::fold_load_const(uint32_t bb_index, uint32_t inst_index, uint64_t value) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  auto* li = llvm::dyn_cast<llvm::LoadInst>(I);
  if (!li) {
    throw std::invalid_argument("fold_load_const requires a 'load' instruction");
  }
  if (!li->getType()->isIntegerTy()) {
    throw std::invalid_argument("fold_load_const requires an integer-typed load");
  }
  if (li->isVolatile() || li->isAtomic()) {
    return false;
  }
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::ReplaceConst;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  op.const_value = value;
  op.erase_if_unused = true;
  return apply_transaction({op}) > 0;
}

bool LiftedModule::fold_table_load(uint32_t bb_index, uint32_t inst_index, VA base_va, uint64_t lo, uint64_t hi,
                                   const OverlayMap& overlay, bool require_const) {
  if (lo >= hi || (hi - lo) > 65536) {
    throw std::invalid_argument("fold_table_load requires 0 <= lo < hi and (hi - lo) <= 65536");
  }
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  auto* li = llvm::dyn_cast<llvm::LoadInst>(I);
  if (!li || !li->getType()->isIntegerTy()) {
    throw std::invalid_argument("fold_table_load requires an integer-typed 'load' instruction");
  }
  if (li->getPointerAddressSpace() != 1) {
    throw std::invalid_argument("fold_table_load requires an addrspace(1) load");
  }
  if (li->isVolatile() || li->isAtomic()) {
    return false;
  }
  unsigned bits = li->getType()->getIntegerBitWidth();
  if (bits != 8 && bits != 16 && bits != 32 && bits != 64) {
    throw std::invalid_argument("fold_table_load supports 8, 16, 32, or 64-bit integer loads");
  }

  auto extract_const_ptr_va = [](llvm::Value* v) -> std::optional<VA> {
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0));
          ci && ci->getValue().getActiveBits() <= 64) {
        return ci->getZExtValue();
      }
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0));
            ci && ci->getValue().getActiveBits() <= 64) {
          return ci->getZExtValue();
        }
      }
    }
    return std::nullopt;
  };

  llvm::Value* ptr = li->getPointerOperand();
  llvm::Value* idx_val = nullptr;
  uint64_t elem_scale = 1;

  if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
    llvm::Value* addr = itp->getOperand(0);
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(addr); bo && bo->getOpcode() == llvm::Instruction::Add) {
      if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
          c0 && c0->getValue().getActiveBits() <= 64 && c0->getZExtValue() == base_va) {
        idx_val = bo->getOperand(1);
      } else if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
                 c1 && c1->getValue().getActiveBits() <= 64 && c1->getZExtValue() == base_va) {
        idx_val = bo->getOperand(0);
      }
    } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(addr);
               ci && ci->getValue().getActiveBits() <= 64 && ci->getZExtValue() == base_va) {
      idx_val = llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), 0);
    }
  } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr)) {
    if (auto pva = extract_const_ptr_va(gep->getPointerOperand());
        pva && *pva == base_va && gep->getNumIndices() == 1) {
      idx_val = gep->getOperand(1);
      llvm::Type* src_ty = gep->getSourceElementType();
      if (src_ty->isSized()) {
        elem_scale = mod_->getDataLayout().getTypeAllocSize(src_ty);
      }
    }
  }

  if (!idx_val) {
    throw std::invalid_argument("fold_table_load: load pointer does not match indexed access to base_va");
  }
  if (!idx_val->getType()->isIntegerTy() || idx_val->getType()->getIntegerBitWidth() > 64) {
    throw std::invalid_argument("fold_table_load: index must be an integer of bitwidth <= 64");
  }

  size_t byte_len = static_cast<size_t>(hi - lo);
  if (byte_len < bits / 8) {
    throw std::invalid_argument("fold_table_load: table range (hi - lo) is smaller than load width");
  }
  if (require_const && !overlay.is_constant(base_va + lo, byte_len)) {
    throw std::invalid_argument("fold_table_load: table range is not constant in overlay");
  }
  auto summary = passes::TargetWriteSummary::collect(*fn, arch_);
  if (summary.may_alias(li, base_va + lo, static_cast<uint64_t>(byte_len))) {
    return false;
  }
  auto raw = overlay.read(base_va + lo, byte_len);
  if (!raw || raw->size() < byte_len) {
    throw std::invalid_argument("fold_table_load: unmapped or truncated table range in overlay");
  }

  auto* arr_const = llvm::ConstantDataArray::get(*ctx_, llvm::ArrayRef<uint8_t>(raw->data(), raw->size()));
  std::ostringstream gname;
  gname << "karyo_tbl_" << std::hex << (base_va + lo);
  auto* gv =
      new llvm::GlobalVariable(*mod_, arr_const->getType(), /*isConstant=*/true, llvm::GlobalValue::PrivateLinkage,
                               arr_const, gname.str(), nullptr, llvm::GlobalValue::NotThreadLocal, /*AddressSpace=*/0);
  gv->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);

  size_t load_bytes = bits / 8;
  uint64_t max_valid_offset_plus_1 = static_cast<uint64_t>(byte_len - load_bytes + 1);

  llvm::BasicBlock* orig_bb = li->getParent();
  llvm::BasicBlock* merge_bb = orig_bb->splitBasicBlock(li, "karyo_tbl_merge");
  llvm::BasicBlock* fast_bb = llvm::BasicBlock::Create(*ctx_, "karyo_tbl_fast", fn, merge_bb);
  llvm::BasicBlock* oob_bb = llvm::BasicBlock::Create(*ctx_, "karyo_tbl_oob", fn, merge_bb);

  llvm::Instruction* old_br = orig_bb->getTerminator();
  llvm::IRBuilder<> B(old_br);
  llvm::Value* idx64 = (arch_ == Arch::X86) ? B.CreateSExtOrTrunc(idx_val, B.getInt64Ty())
                                            : B.CreateZExtOrTrunc(idx_val, B.getInt64Ty());
  llvm::Value* no_mul_ov = nullptr;
  if (elem_scale > 1) {
    uint64_t max_elem = std::numeric_limits<uint64_t>::max() / elem_scale;
    no_mul_ov = B.CreateICmpULE(idx64, B.getInt64(max_elem));
    idx64 = B.CreateMul(idx64, B.getInt64(elem_scale));
  }
  if (lo != 0) {
    idx64 = B.CreateSub(idx64, B.getInt64(lo));
  }
  llvm::Value* in_bounds = B.CreateICmpULT(idx64, B.getInt64(max_valid_offset_plus_1));
  if (no_mul_ov) {
    in_bounds = B.CreateAnd(no_mul_ov, in_bounds);
  }
  B.CreateCondBr(in_bounds, fast_bb, oob_bb);
  old_br->eraseFromParent();

  auto* va_md = li->getMetadata(ctx_->getMDKindID(intrinsics::kMdVa));

  llvm::IRBuilder<> FB(fast_bb);
  llvm::Value* gep = FB.CreateGEP(arr_const->getType(), gv, {FB.getInt64(0), idx64});
  auto* fast_load = FB.CreateAlignedLoad(li->getType(), gep, llvm::Align(1));
  if (va_md) {
    fast_load->setMetadata(ctx_->getMDKindID(intrinsics::kMdVa), va_md);
  }
  FB.CreateBr(merge_bb);

  llvm::IRBuilder<> OB(oob_bb);
  auto* oob_load = OB.CreateAlignedLoad(li->getType(), li->getPointerOperand(), li->getAlign());
  if (va_md) {
    oob_load->setMetadata(ctx_->getMDKindID(intrinsics::kMdVa), va_md);
  }
  OB.CreateBr(merge_bb);

  llvm::IRBuilder<> MB(li);
  auto* phi = MB.CreatePHI(li->getType(), 2);
  phi->addIncoming(fast_load, fast_bb);
  phi->addIncoming(oob_load, oob_bb);
  li->replaceAllUsesWith(phi);
  li->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after fold_table_load: " + err);
  }
  return true;
}

bool LiftedModule::replace_uses_with_const(uint32_t bb_index, uint32_t inst_index, uint64_t value,
                                           bool erase_if_unused) {
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::ReplaceConst;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  op.const_value = value;
  op.erase_if_unused = erase_if_unused;
  return apply_transaction({op}) > 0;
}

bool LiftedModule::replace_symbol_addr(uint32_t bb_index, uint32_t inst_index, const std::string& symbol_name,
                                       bool erase_if_unused) {
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::ReplaceSymbolAddr;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  op.str_arg1 = symbol_name;
  op.erase_if_unused = erase_if_unused;
  return apply_transaction({op}) > 0;
}

bool LiftedModule::erase_if_dead(uint32_t bb_index, uint32_t inst_index) {
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::EraseIfDead;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  return apply_transaction({op}) > 0;
}

bool LiftedModule::replace_indirect_br(uint32_t bb_index, uint32_t inst_index,
                                       const std::vector<std::pair<uint64_t, std::string>>& cases,
                                       const std::string& default_block) {
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::ReplaceIndirectBr;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  op.switch_cases = cases;
  op.str_arg1 = default_block;
  return apply_transaction({op}) > 0;
}

bool LiftedModule::redirect_branch(uint32_t bb_index, uint32_t inst_index, const std::string& old_succ,
                                   const std::string& new_succ) {
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::RedirectBranch;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  op.str_arg1 = old_succ;
  op.str_arg2 = new_succ;
  return apply_transaction({op}) > 0;
}

std::optional<std::vector<uint64_t>> LiftedModule::eval_boolean_cone(uint32_t bb_index, uint32_t inst_index,
                                                                     bool strict_01, uint32_t max_leaves) const {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  FiniteTargets res = karyo::eval_boolean_cone(I, strict_01, max_leaves);
  if (!res.is_proven()) return std::nullopt;
  std::vector<uint64_t> out;
  out.reserve(res.values.size());
  for (const llvm::APInt& ap : res.values) {
    if (ap.getActiveBits() > 64) return std::nullopt;
    out.push_back(ap.getZExtValue());
  }
  return out;
}

bool LiftedModule::dominates(const std::string& bb_a, const std::string& bb_b) const {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) return false;
  auto resolve_bb = [&](const std::string& name) -> llvm::BasicBlock* {
    if (auto* bb = find_block_by_name(fn, name)) return bb;
    llvm::ModuleSlotTracker mst(mod_.get());
    mst.incorporateFunction(*fn);
    for (auto& BB : *fn) {
      if (value_display_name(&BB, mst) == name) return &BB;
    }
    return nullptr;
  };
  llvm::BasicBlock* a = resolve_bb(bb_a);
  llvm::BasicBlock* b = resolve_bb(bb_b);
  if (!a || !b) {
    throw std::invalid_argument("dominates: unknown basic block name");
  }
  llvm::DominatorTree dt(*fn);
  return dt.dominates(a, b);
}

bool LiftedModule::fold_icmp(uint32_t bb_index, uint32_t inst_index, bool value) {
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::FoldICmp;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  op.bool_value = value;
  op.erase_if_unused = true;
  return apply_transaction({op}) > 0;
}

bool LiftedModule::fold_branch(uint32_t bb_index, uint32_t inst_index, bool take_true) {
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::FoldBranch;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  op.bool_value = take_true;
  return apply_transaction({op}) > 0;
}

bool LiftedModule::prune_switch_default(uint32_t bb_index, uint32_t inst_index,
                                        std::optional<uint64_t> fallback_case_val) {
  IRTransactionOp op;
  op.kind = IRTransactionOpKind::PruneSwitchDefault;
  op.bb_index = bb_index;
  op.inst_index = inst_index;
  op.fallback_case_val = fallback_case_val;
  return apply_transaction({op}) > 0;
}

uint32_t LiftedModule::prune_covered_switches() {
  uint32_t pruned = passes::prune_covered_switches(*mod_);
  if (pruned > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after prune_covered_switches: " + err);
    }
  }
  return pruned;
}

uint32_t LiftedModule::canonicalize_constant_calls(const std::vector<std::pair<VA, VA>>& va_ranges) {
  uint32_t count = passes::canonicalize_constant_calls(*mod_, va_ranges);
  if (count > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after canonicalize_constant_calls: " + err);
    }
  }
  return count;
}

uint32_t LiftedModule::split_overlapping_allocas() {
  uint32_t split_count = passes::split_overlapping_allocas(*mod_);
  if (split_count > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after split_overlapping_allocas: " + err);
    }
  }
  return split_count;
}

std::string strip_leading_at(const std::string& s) {
  if (!s.empty() && s[0] == '@') return s.substr(1);
  return s;
}

bool is_value_op(IRTransactionOpKind kind) {
  return kind == IRTransactionOpKind::ReplaceConst || kind == IRTransactionOpKind::FoldICmp ||
         kind == IRTransactionOpKind::ReplaceSymbolAddr;
}

bool is_cfg_op(IRTransactionOpKind kind) {
  return kind == IRTransactionOpKind::FoldBranch || kind == IRTransactionOpKind::RedirectBranch ||
         kind == IRTransactionOpKind::ReplaceIndirectBr || kind == IRTransactionOpKind::PruneSwitchDefault;
}

bool apply_replace_indirect_br(llvm::Function* fn, llvm::LLVMContext& ctx, Arch arch, llvm::Instruction* I,
                               const std::vector<std::pair<uint64_t, std::string>>& cases,
                               const std::string& default_block, const std::function<llvm::DominatorTree&()>& get_dt) {
  llvm::BasicBlock* bb = I->getParent();

  llvm::Value* target_val = nullptr;
  bool is_indirect_br = false;
  if (auto* ibr = llvm::dyn_cast<llvm::IndirectBrInst>(I)) {
    is_indirect_br = true;
    llvm::IRBuilder<> B(ibr);
    auto* iptr_ty = llvm::Type::getIntNTy(ctx, arch == Arch::X86_64 ? 64 : 32);
    target_val = B.CreatePtrToInt(ibr->getAddress(), iptr_ty);
  } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
    if (!ci->getCalledFunction() || ci->getCalledFunction()->getName() != intrinsics::kJumpIndirect ||
        ci->arg_size() < 1) {
      return false;
    }
    target_val = ci->getArgOperand(0);
    if (!target_val->getType()->isIntegerTy()) {
      return false;
    }
  } else {
    return false;
  }

  auto* target_int_ty = llvm::cast<llvm::IntegerType>(target_val->getType());

  std::vector<std::pair<uint64_t, llvm::BasicBlock*>> resolved_cases;
  resolved_cases.reserve(cases.size());
  for (const auto& [val, bname] : cases) {
    llvm::BasicBlock* tbb = find_block_by_name(fn, bname);
    if (!tbb || tbb == &fn->getEntryBlock()) return false;
    resolved_cases.emplace_back(val, tbb);
  }

  llvm::BasicBlock* def_bb = nullptr;
  if (!default_block.empty()) {
    def_bb = find_block_by_name(fn, default_block);
    if (!def_bb || def_bb == &fn->getEntryBlock()) return false;
  } else {
    def_bb = llvm::BasicBlock::Create(ctx, "karyo_switch_default", fn);
    llvm::IRBuilder<> DB(def_bb);
    DB.CreateUnreachable();
  }

  // Count how many switch edges will target each destination block (LLVM requires one PHI
  // incoming entry per predecessor edge, including duplicate cases and default edge).
  std::unordered_map<llvm::BasicBlock*, uint32_t> target_edge_counts;
  target_edge_counts[def_bb] += 1;
  for (const auto& [_, tbb] : resolved_cases) {
    target_edge_counts[tbb] += 1;
  }

  // Compute dominators and preserve any existing PHI incoming values from `bb` before
  // removing the old terminator.
  llvm::DominatorTree& DT = get_dt();
  llvm::Instruction* orig_term = bb->getTerminator();
  std::unordered_map<llvm::PHINode*, llvm::Value*> saved_incoming;
  for (const auto& [tbb, _] : target_edge_counts) {
    for (auto& phi : tbb->phis()) {
      int idx = phi.getBasicBlockIndex(bb);
      if (idx >= 0) {
        saved_incoming[&phi] = phi.getIncomingValue(static_cast<unsigned>(idx));
      } else if (tbb == bb) {
        saved_incoming[&phi] = &phi;
      } else {
        // Only reuse an incoming value if all non-undef incoming values agree and dominate `bb`;
        // otherwise use `undef` rather than fabricating an arbitrary unrelated predecessor's value.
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
                       (orig_term && DT.dominates(unique_val, orig_term)));
        saved_incoming[&phi] = dom_ok ? unique_val : llvm::UndefValue::get(phi.getType());
      }
    }
  }

  // Remove old predecessor entries from old successors before dropping old terminator
  if (orig_term) {
    std::set<llvm::BasicBlock*> old_succs;
    for (unsigned s = 0; s < orig_term->getNumSuccessors(); ++s) {
      old_succs.insert(orig_term->getSuccessor(s));
    }
    for (llvm::BasicBlock* os : old_succs) {
      os->removePredecessor(bb, /*KeepOneInputPHIs=*/true);
    }
  }

  if (is_indirect_br) {
    I->eraseFromParent();
  } else {
    // Erase all instructions after the indirect jump call (up to & including terminator).
    // Replace remaining uses (and any saved PHI incoming values) with poison before erasing
    // so no dangling uses remain in other blocks.
    std::vector<llvm::Instruction*> to_erase;
    llvm::SmallPtrSet<llvm::Instruction*, 16> erase_set;
    for (auto it = std::next(I->getIterator()); it != bb->end(); ++it) {
      to_erase.push_back(&*it);
      erase_set.insert(&*it);
    }
    for (auto& [phi, val] : saved_incoming) {
      if (auto* vi = llvm::dyn_cast_or_null<llvm::Instruction>(val); vi && erase_set.count(vi)) {
        val = llvm::PoisonValue::get(vi->getType());
      }
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      llvm::Instruction* dead = *it;
      if (!dead->use_empty()) {
        dead->replaceAllUsesWith(llvm::PoisonValue::get(dead->getType()));
      }
      dead->eraseFromParent();
    }
    I->eraseFromParent();
  }

  llvm::IRBuilder<> B(bb);
  auto* sw = B.CreateSwitch(target_val, def_bb, static_cast<unsigned>(resolved_cases.size()));
  for (const auto& [val, tbb] : resolved_cases) {
    sw->addCase(llvm::ConstantInt::get(target_int_ty, val, false), tbb);
  }

  // Repair PHINodes in every switch target block so each edge from `bb` has a valid entry
  for (const auto& [tbb, needed] : target_edge_counts) {
    for (auto& phi : tbb->phis()) {
      llvm::Value* v = saved_incoming.count(&phi) ? saved_incoming[&phi] : llvm::UndefValue::get(phi.getType());
      // Count how many entries for `bb` remain (should be 0 after removePredecessor,
      // except if `tbb == bb` and `bb` wasn't an old successor).
      uint32_t have = 0;
      for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
        if (phi.getIncomingBlock(k) == bb) ++have;
      }
      while (have < needed) {
        phi.addIncoming(v, bb);
        ++have;
      }
    }
  }
  return true;
}

bool apply_redirect_branch(llvm::Function* fn, llvm::Instruction* I, const std::string& old_succ,
                           const std::string& new_succ, const std::function<llvm::DominatorTree&()>& get_dt) {
  if (!I->isTerminator()) return false;
  llvm::BasicBlock* bb = I->getParent();
  llvm::BasicBlock* old_bb = find_block_by_name(fn, old_succ);
  llvm::BasicBlock* new_bb = find_block_by_name(fn, new_succ);
  if (!old_bb || !new_bb || new_bb == &fn->getEntryBlock() || old_bb == new_bb) {
    return false;
  }

  uint32_t redirected_edges = 0;
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      ++redirected_edges;
    }
  }
  if (redirected_edges == 0) {
    return false;
  }

  llvm::DominatorTree& DT = get_dt();
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      I->setSuccessor(s, new_bb);
    }
  }

  // Fix up PHINodes in new_bb for the newly redirected edge(s) from `bb`
  for (auto& phi : new_bb->phis()) {
    llvm::Value* chosen = nullptr;
    int existing = phi.getBasicBlockIndex(bb);
    if (existing >= 0) {
      chosen = phi.getIncomingValue(static_cast<unsigned>(existing));
    } else if (new_bb == bb) {
      chosen = &phi;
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
                     DT.dominates(unique_val, I));
      chosen = dom_ok ? unique_val : llvm::UndefValue::get(phi.getType());
    }
    for (uint32_t e = 0; e < redirected_edges; ++e) {
      phi.addIncoming(chosen, bb);
    }
  }

  // If old_bb is no longer a successor of bb, update its PHIs
  bool still_succ = false;
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      still_succ = true;
      break;
    }
  }
  if (!still_succ) {
    old_bb->removePredecessor(bb);
  }
  return true;
}

}  // namespace karyo
