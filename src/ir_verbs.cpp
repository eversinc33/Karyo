#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/win32_abi_db.hpp>

#include "ir_inspection.hpp"
#include "passes/cfg_rewrite.hpp"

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

constexpr unsigned kMaxKnownApiArity = 32;

bool has_incompatible_call_param_abi_attr(const llvm::AttributeList& attrs, unsigned arg_idx) {
  return attrs.hasParamAttr(arg_idx, llvm::Attribute::ByVal) ||
         attrs.hasParamAttr(arg_idx, llvm::Attribute::StructRet) ||
         attrs.hasParamAttr(arg_idx, llvm::Attribute::InAlloca) ||
         attrs.hasParamAttr(arg_idx, llvm::Attribute::Preallocated) ||
         attrs.hasParamAttr(arg_idx, llvm::Attribute::SwiftSelf) ||
         attrs.hasParamAttr(arg_idx, llvm::Attribute::SwiftError);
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
                               const std::string& default_block) {
  if (!fn || !I) return false;
  std::vector<std::pair<uint64_t, llvm::BasicBlock*>> resolved_cases;
  resolved_cases.reserve(cases.size());
  for (const auto& [val, bname] : cases) {
    llvm::BasicBlock* tbb = passes::find_block_by_display_name(*fn, bname);
    if (!tbb || tbb == &fn->getEntryBlock()) return false;
    resolved_cases.emplace_back(val, tbb);
  }

  llvm::BasicBlock* def_bb = nullptr;
  if (!default_block.empty()) {
    def_bb = passes::find_block_by_display_name(*fn, default_block);
    if (!def_bb || def_bb == &fn->getEntryBlock()) return false;
  }

  llvm::Value* target_val = nullptr;
  llvm::Instruction* pti_created = nullptr;
  if (auto* ibr = llvm::dyn_cast<llvm::IndirectBrInst>(I)) {
    llvm::IRBuilder<> B(ibr);
    auto* iptr_ty = llvm::Type::getIntNTy(ctx, arch == Arch::X86_64 ? 64 : 32);
    target_val = B.CreatePtrToInt(ibr->getAddress(), iptr_ty);
    pti_created = llvm::dyn_cast<llvm::Instruction>(target_val);
  } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
    if (!ci->getCalledFunction() || ci->getCalledFunction()->getName() != intrinsics::kJumpIndirect ||
        ci->arg_size() < 1) {
      return false;
    }
    target_val = ci->getArgOperand(0);
    if (!target_val->getType()->isIntegerTy()) return false;
  } else {
    return false;
  }

  if (!passes::rewrite_indirect_br_to_switch(I, target_val, resolved_cases, def_bb,
                                             /*create_unreachable_default=*/default_block.empty(),
                                             "karyo_switch_default")) {
    if (pti_created) pti_created->eraseFromParent();
    return false;
  }
  return true;
}

bool apply_redirect_branch(llvm::Function* fn, llvm::Instruction* I, const std::string& old_succ,
                           const std::string& new_succ) {
  if (!fn || !I || !I->isTerminator()) return false;
  llvm::BasicBlock* old_bb = passes::find_block_by_display_name(*fn, old_succ);
  llvm::BasicBlock* new_bb = passes::find_block_by_display_name(*fn, new_succ);
  return passes::redirect_terminator_edge(I, old_bb, new_bb);
}

}  // namespace

std::vector<IRBasicBlockInfo> LiftedModule::inspect_blocks() const {
  const llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) return {};
  return ir::inspect_function(*fn);
}

std::vector<IRBasicBlockInfo> ir::inspect_function(const llvm::Function& function) {
  std::vector<IRBasicBlockInfo> out;
  const llvm::Function* fn = &function;
  llvm::ModuleSlotTracker mst(fn->getParent());
  mst.incorporateFunction(*fn);

  const unsigned karyo_va_kind = fn->getContext().getMDKindID(intrinsics::kMdVa);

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
              if (ci->getBitWidth() <= 64) iinfo.va = ci->getZExtValue();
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
        } else if (llvm::isa<llvm::ConstantExpr>(op)) {
          if (const llvm::Value* iv = ir::unwrap_inttoptr_operand(op)) {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(iv)) {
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

    out.push_back(std::move(binfo));
    ++b_idx;
  }
  return out;
}

void LiftedModule::restore_from_bitcode(const std::vector<uint8_t>& bc) {
  auto restored = from_bitcode(bc, arch_, entry_va_);
  restored->func_name_ = func_name_;
  restored->image_base_ = image_base_;
  restored->image_end_ = image_end_;
  mod_.reset();
  ctx_.reset();
  *this = std::move(*restored);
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

  std::vector<llvm::WeakTrackingVH> resolved_insts;
  resolved_insts.reserve(ops.size());

  std::unordered_map<llvm::Instruction*, size_t> value_op_idx;
  std::unordered_map<llvm::BasicBlock*, std::vector<size_t>> cfg_op_indices;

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
      auto& prev_list = cfg_op_indices[I->getParent()];
      for (size_t prev_idx : prev_list) {
        const IRTransactionOp& prev = ops[prev_idx];
        if (prev.kind != op.kind) {
          throw std::invalid_argument("Conflicting CFG transaction operations on the same basic block");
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
        const std::string sym_name = strip_leading_at(op.str_arg1);
        if (sym_name.empty()) {
          throw std::invalid_argument("ReplaceSymbolAddr requires a non-empty symbol_name");
        }
        if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
          if (ci->getCalledFunction() && ci->getCalledFunction()->getName() == sym_name) {
            throw std::invalid_argument("ReplaceSymbolAddr target is already a direct call to @" + sym_name +
                                        "; pass an address-producing instruction instead");
          }
          if (ci->use_empty()) {
            throw std::invalid_argument(
                "ReplaceSymbolAddr requires a call whose result is used as an address; refusing to erase unused call");
          }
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
        llvm::BasicBlock* old_bb = passes::find_block_by_display_name(*fn, op.str_arg1);
        llvm::BasicBlock* new_bb = passes::find_block_by_display_name(*fn, op.str_arg2);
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
        unsigned target_bw = 0;
        if (llvm::isa<llvm::IndirectBrInst>(I)) {
          target_bw = (arch_ == Arch::X86_64) ? 64u : 32u;
        } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
          if (!ci->getCalledFunction() || ci->getCalledFunction()->getName() != intrinsics::kJumpIndirect ||
              ci->arg_size() < 1) {
            throw std::invalid_argument("replace_indirect_br requires an indirectbr or jump_indirect intrinsic call");
          }
          if (!ci->getArgOperand(0)->getType()->isIntegerTy()) {
            throw std::invalid_argument("jump_indirect target operand must be integer-typed");
          }
          target_bw = ci->getArgOperand(0)->getType()->getIntegerBitWidth();
        } else {
          throw std::invalid_argument("replace_indirect_br requires an indirectbr or jump_indirect intrinsic call");
        }
        llvm::DenseSet<llvm::APInt> seen_vals;
        for (const auto& [val, bname] : op.switch_cases) {
          if (target_bw < 64 && (val >> target_bw) != 0) {
            throw std::invalid_argument("Case value out of range for target integer width in replace_indirect_br");
          }
          if (!seen_vals.insert(llvm::APInt(target_bw, val, false)).second) {
            throw std::invalid_argument("Duplicate case value in replace_indirect_br");
          }
          llvm::BasicBlock* tbb = passes::find_block_by_display_name(*fn, bname);
          if (!tbb) {
            throw std::invalid_argument("Target basic block not found: " + bname);
          }
          if (tbb == &fn->getEntryBlock()) {
            throw std::invalid_argument("Cannot branch to function entry block: " + bname);
          }
        }
        if (!op.str_arg1.empty()) {
          llvm::BasicBlock* def_bb = passes::find_block_by_display_name(*fn, op.str_arg1);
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

  for (size_t idx = 0; idx < ops.size(); ++idx) {
    const IRTransactionOp& op = ops[idx];
    auto* I = llvm::dyn_cast_or_null<llvm::Instruction>(static_cast<llvm::Value*>(resolved_insts[idx]));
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
        const bool had_uses = !I->use_empty();
        const std::string sym_name = strip_leading_at(op.str_arg1);
        if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
          if (ci->getCalledFunction() && ci->getCalledFunction()->getName() == sym_name) {
            restore_from_bitcode(rollback_bc);
            throw std::invalid_argument("ReplaceSymbolAddr target is already a direct call to @" + sym_name +
                                        "; pass an address-producing instruction instead");
          }
          if (!had_uses) {
            restore_from_bitcode(rollback_bc);
            throw std::invalid_argument(
                "ReplaceSymbolAddr requires a call whose result is used as an address; refusing to erase unused call");
          }
        }
        const unsigned ptr_bits = arch_ptr_size(arch_) * 8u;
        llvm::Type* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits);

        std::optional<Win32ApiSig> known_sig;
        llvm::CallingConv::ID target_cc = llvm::CallingConv::C;
        unsigned target_arity = 0;
        if (I->getType() == iptr_ty && sym_name.starts_with(intrinsics::kSymIatPrefix) &&
            sym_name.size() > intrinsics::kSymIatPrefix.size()) {
          const std::string_view api_name = std::string_view(sym_name).substr(intrinsics::kSymIatPrefix.size());
          if (auto sig = lookup_win32_api(api_name);
              sig && sig->has_known_arity() && !(arch_ == Arch::X86 && sig->is_x64_only)) {
            bool arity_valid = true;
            if (arch_ == Arch::X86) {
              if (sig->is_fastcall) {
                target_cc = llvm::CallingConv::X86_FastCall;
                const uint32_t pop_bytes = sig->x86_stdcall_pop_bytes();
                if ((pop_bytes % 4u) != 0) {
                  arity_valid = false;
                } else if (pop_bytes > 0) {
                  target_arity = 2u + pop_bytes / 4u;
                } else if (sig->num_args <= 2u) {
                  target_arity = sig->num_args;
                } else {
                  arity_valid = false;
                }
              } else if (sig->is_stdcall) {
                target_cc = llvm::CallingConv::X86_StdCall;
                const uint32_t pop_bytes = sig->x86_stdcall_pop_bytes();
                if ((pop_bytes % 4u) != 0) {
                  arity_valid = false;
                } else {
                  target_arity = pop_bytes / 4u;
                }
              } else {
                target_cc = llvm::CallingConv::C;
                if (sig->stack_bytes > 0) {
                  if ((sig->stack_bytes % 4u) != 0) {
                    arity_valid = false;
                  } else {
                    target_arity = sig->stack_bytes / 4u;
                  }
                } else {
                  target_arity = sig->num_args;
                }
              }
            } else {
              target_cc = llvm::CallingConv::C;
              target_arity = sig->num_args;
            }
            if (arity_valid && target_arity <= kMaxKnownApiArity) {
              known_sig = *sig;
            }
          }
        }

        auto create_known_iat_decl = [&]() -> llvm::Function* {
          std::vector<llvm::Type*> param_tys(target_arity, iptr_ty);
          auto* fty = llvm::FunctionType::get(iptr_ty, param_tys, /*isVarArg=*/false);
          auto* sym_fn = llvm::Function::Create(fty, llvm::GlobalValue::ExternalLinkage, sym_name, mod_.get());
          sym_fn->setDSOLocal(true);
          if (arch_ == Arch::X86 && target_cc != llvm::CallingConv::C) {
            sym_fn->setCallingConv(target_cc);
            if (target_cc == llvm::CallingConv::X86_FastCall) {
              const unsigned reg_n = std::min<unsigned>(target_arity, 2u);
              for (unsigned a = 0; a < reg_n; ++a) {
                sym_fn->addParamAttr(a, llvm::Attribute::InReg);
              }
            }
          }
          if (known_sig->is_noreturn) {
            sym_fn->setDoesNotReturn();
          }
          return sym_fn;
        };

        llvm::GlobalValue* sym_gv = mod_->getNamedValue(sym_name);
        llvm::Function* direct_callee = nullptr;
        if (!sym_gv) {
          if (known_sig) {
            llvm::Function* sym_fn = create_known_iat_decl();
            sym_gv = sym_fn;
            direct_callee = sym_fn;
          } else {
            auto* fty = llvm::FunctionType::get(I->getType(), /*isVarArg=*/true);
            auto* sym_fn = llvm::Function::Create(fty, llvm::GlobalValue::ExternalLinkage, sym_name, mod_.get());
            sym_fn->setDSOLocal(true);
            sym_gv = sym_fn;
          }
        } else if (known_sig) {
          if (auto* existing_fn = llvm::dyn_cast<llvm::Function>(sym_gv)) {
            if (existing_fn->isDeclaration() && existing_fn->isVarArg() && existing_fn->use_empty() &&
                existing_fn->getReturnType() == iptr_ty) {
              existing_fn->eraseFromParent();
              llvm::Function* sym_fn = create_known_iat_decl();
              sym_gv = sym_fn;
              direct_callee = sym_fn;
            } else if (!existing_fn->isVarArg() && existing_fn->getReturnType() == iptr_ty &&
                       existing_fn->arg_size() == target_arity && existing_fn->getCallingConv() == target_cc) {
              bool params_ok = true;
              const llvm::AttributeList fn_attrs = existing_fn->getAttributes();
              for (unsigned a = 0; a < existing_fn->arg_size(); ++a) {
                if (existing_fn->getArg(a)->getType() != iptr_ty) {
                  params_ok = false;
                  break;
                }
                const bool expect_inreg =
                    (arch_ == Arch::X86 && target_cc == llvm::CallingConv::X86_FastCall && a < 2u);
                if (existing_fn->hasParamAttribute(a, llvm::Attribute::InReg) != expect_inreg ||
                    has_incompatible_call_param_abi_attr(fn_attrs, a)) {
                  params_ok = false;
                  break;
                }
              }
              if (params_ok) {
                direct_callee = existing_fn;
              }
            } else if (existing_fn->isVarArg() && existing_fn->getReturnType() == iptr_ty &&
                       existing_fn->arg_size() == 0 && (arch_ == Arch::X86_64 || target_cc == llvm::CallingConv::C) &&
                       existing_fn->getCallingConv() == target_cc) {
              direct_callee = existing_fn;
            }
          }
        }

        if (direct_callee && known_sig) {
          const unsigned va_md_kind = ctx_->getMDKindID(intrinsics::kMdVa);
          llvm::SmallVector<llvm::IntToPtrInst*, 8> itp_users;
          for (llvm::User* u : I->users()) {
            if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(u);
                itp && itp->getAddressSpace() == ir::kLocalAS && itp->getSrcTy() == iptr_ty) {
              itp_users.push_back(itp);
            }
          }
          for (llvm::IntToPtrInst* itp : itp_users) {
            llvm::SmallVector<llvm::CallInst*, 8> eligible_calls;
            for (llvm::Use& u : itp->uses()) {
              auto* ci = llvm::dyn_cast<llvm::CallInst>(u.getUser());
              if (!ci || ci == I || !ci->isCallee(&u) || ci->getCalledFunction() != nullptr ||
                  ci->hasOperandBundles() || ci->isMustTailCall() || ci->getType() != iptr_ty ||
                  ci->arg_size() < target_arity) {
                continue;
              }
              if (arch_ == Arch::X86) {
                if (ir::x86_cc_reg_arg_count(target_cc) != ir::x86_cc_reg_arg_count(ci->getCallingConv())) {
                  continue;
                }
              } else if (ci->getCallingConv() != llvm::CallingConv::C) {
                continue;
              }
              bool args_ok = true;
              const llvm::AttributeList call_attrs = ci->getAttributes();
              for (unsigned a = 0; a < target_arity; ++a) {
                if (ci->getArgOperand(a)->getType() != iptr_ty) {
                  args_ok = false;
                  break;
                }
                const bool expect_inreg =
                    (arch_ == Arch::X86 && target_cc == llvm::CallingConv::X86_FastCall && a < 2u);
                if (ci->paramHasAttr(a, llvm::Attribute::InReg) != expect_inreg ||
                    has_incompatible_call_param_abi_attr(call_attrs, a)) {
                  args_ok = false;
                  break;
                }
              }
              if (args_ok) {
                eligible_calls.push_back(ci);
              }
            }
            for (llvm::CallInst* ci : eligible_calls) {
              llvm::IRBuilder<> CB(ci);
              llvm::SmallVector<llvm::Value*, 8> trimmed_args;
              trimmed_args.reserve(target_arity);
              for (unsigned a = 0; a < target_arity; ++a) {
                trimmed_args.push_back(ci->getArgOperand(a));
              }
              llvm::CallInst* new_ci = CB.CreateCall(direct_callee, trimmed_args);
              new_ci->takeName(ci);
              new_ci->setTailCallKind(ci->getTailCallKind());
              if (arch_ == Arch::X86 && target_cc != llvm::CallingConv::C) {
                new_ci->setCallingConv(target_cc);
                if (target_cc == llvm::CallingConv::X86_FastCall) {
                  const unsigned reg_n = std::min<unsigned>(target_arity, 2u);
                  for (unsigned a = 0; a < reg_n; ++a) {
                    new_ci->addParamAttr(a, llvm::Attribute::InReg);
                  }
                }
              } else if (direct_callee->getCallingConv() != llvm::CallingConv::C) {
                new_ci->setCallingConv(direct_callee->getCallingConv());
              }
              if (known_sig->is_noreturn || direct_callee->doesNotReturn()) {
                new_ci->setDoesNotReturn();
              }
              if (auto* va_md = ci->getMetadata(va_md_kind)) {
                new_ci->setMetadata(va_md_kind, va_md);
              }
              ci->replaceAllUsesWith(new_ci);
              ci->eraseFromParent();
            }
            if (itp->use_empty()) {
              itp->eraseFromParent();
            }
          }
        }

        if (!I->use_empty()) {
          llvm::Instruction* insert_pt = I;
          if (llvm::isa<llvm::PHINode>(I)) {
            insert_pt = &*I->getParent()->getFirstInsertionPt();
          }
          llvm::IRBuilder<> B(insert_pt);
          llvm::Value* pti = B.CreatePtrToInt(sym_gv, I->getType());
          if (auto* pti_i = llvm::dyn_cast<llvm::Instruction>(pti)) {
            pti_i->takeName(I);
          }
          I->replaceAllUsesWith(pti);
        }
        if (op.erase_if_unused && !I->isTerminator()) {
          if (llvm::isa<llvm::CallInst>(I)) {
            if (had_uses) {
              I->eraseFromParent();
            }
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
        ++applied;
        break;
      }
      case IRTransactionOpKind::RedirectBranch: {
        if (apply_redirect_branch(fn, I, op.str_arg1, op.str_arg2)) {
          ++applied;
        }
        break;
      }
      case IRTransactionOpKind::ReplaceIndirectBr: {
        if (apply_replace_indirect_br(fn, *ctx_, arch_, I, op.switch_cases, op.str_arg1)) {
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
          ++applied;
        }
        break;
      }
      case IRTransactionOpKind::EraseIfDead: {
        const auto* li = llvm::dyn_cast<llvm::LoadInst>(I);
        if (!I->isTerminator() && I->use_empty() && !I->mayHaveSideEffects() &&
            (!li || (!li->isVolatile() && !li->isAtomic()))) {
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
      restore_from_bitcode(rollback_bc);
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
  const unsigned ptr_bits = arch_ptr_size(arch_) * 8;
  const uint64_t addr_max = (arch_ == Arch::X86) ? 0xFFFFFFFFULL : std::numeric_limits<uint64_t>::max();
  if (lo >= hi || (hi - lo) > 65536 || base_va > addr_max || (hi - 1) > (addr_max - base_va)) {
    throw std::invalid_argument(
        "fold_table_load requires 0 <= lo < hi, (hi - lo) <= 65536, and [base_va, base_va + hi) within address space");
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

  llvm::Value* ptr = li->getPointerOperand();
  llvm::Value* idx_val = nullptr;
  uint64_t elem_scale = 1;
  bool is_gep = false;

  if (llvm::Value* addr = ir::unwrap_inttoptr_operand(ptr)) {
    if (addr->getType()->isIntegerTy() && addr->getType()->getIntegerBitWidth() >= ptr_bits) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(addr); bo && bo->getOpcode() == llvm::Instruction::Add) {
        auto matches_base = [&](llvm::Value* v) {
          auto* c = llvm::dyn_cast<llvm::ConstantInt>(v);
          return c && c->getValue().getActiveBits() <= 64 && ir::mask_va(c->getZExtValue(), arch_) == base_va;
        };
        if (matches_base(bo->getOperand(0))) {
          idx_val = bo->getOperand(1);
        } else if (matches_base(bo->getOperand(1))) {
          idx_val = bo->getOperand(0);
        }
      } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(addr);
                 ci && ci->getValue().getActiveBits() <= 64 && ir::mask_va(ci->getZExtValue(), arch_) == base_va) {
        idx_val = llvm::ConstantInt::get(llvm::Type::getIntNTy(*ctx_, ptr_bits), 0);
      }
    }
  } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr)) {
    if (auto pva = ir::extract_const_target_va(gep->getPointerOperand(), mod_->getDataLayout(), arch_);
        pva && *pva == base_va && gep->getNumIndices() == 1) {
      llvm::Type* src_ty = gep->getSourceElementType();
      if (!src_ty->isSized()) {
        throw std::invalid_argument("fold_table_load: unsized GEP element type");
      }
      llvm::TypeSize tsz = mod_->getDataLayout().getTypeAllocSize(src_ty);
      if (!tsz.isScalable() && tsz.getFixedValue() > 0) {
        idx_val = gep->getOperand(1);
        elem_scale = tsz.getFixedValue();
        is_gep = true;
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
  auto summary = ir::TargetWriteSummary::collect(*fn, arch_);
  if (summary.may_alias(li, base_va + lo, static_cast<uint64_t>(byte_len))) {
    return false;
  }
  auto raw = overlay.read(base_va + lo, byte_len);
  if (!raw || raw->size() < byte_len) {
    throw std::invalid_argument("fold_table_load: unmapped or truncated table range in overlay");
  }

  auto rollback_bc = to_bitcode();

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
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits);
  llvm::Value* idx_ptr = is_gep ? B.CreateSExtOrTrunc(idx_val, iptr_ty) : B.CreateZExtOrTrunc(idx_val, iptr_ty);
  llvm::Value* idx64 = (ptr_bits == 64) ? idx_ptr : B.CreateZExt(idx_ptr, B.getInt64Ty());
  llvm::Value* no_mul_ov = nullptr;
  if (elem_scale > 1) {
    uint64_t max_elem = addr_max / elem_scale;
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
    restore_from_bitcode(rollback_bc);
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
  llvm::BasicBlock* a = passes::find_block_by_display_name(*fn, bb_a);
  llvm::BasicBlock* b = passes::find_block_by_display_name(*fn, bb_b);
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

}  // namespace karyo
