#include <karyo/llvm_lifter.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ModuleSlotTracker.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdio>
#include <functional>
#include <set>
#include <sstream>
#include <stdexcept>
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

}  // namespace

std::vector<IRBasicBlockInfo> LiftedModule::inspect_blocks() const {
  std::vector<IRBasicBlockInfo> out;
  const llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) return out;

  llvm::ModuleSlotTracker mst(mod_.get());
  mst.incorporateFunction(*fn);

  const unsigned karyo_va_kind = ctx_->getMDKindID("karyo.va");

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
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op)) {
          if (ci->getBitWidth() <= 64) {
            vinfo.const_int = ci->getZExtValue();
          }
        } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(op)) {
          if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
              if (ci->getBitWidth() <= 64) {
                vinfo.const_int = ci->getZExtValue();
              }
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
  auto* c = llvm::ConstantInt::get(li->getType(), value, false);
  li->replaceAllUsesWith(c);
  li->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after fold_load_const: " + err);
  }
  return true;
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

  size_t byte_len = static_cast<size_t>(hi - lo);
  if (byte_len < bits / 8) {
    throw std::invalid_argument("fold_table_load: table range (hi - lo) is smaller than load width");
  }
  if (require_const && !overlay.is_constant(base_va + lo, byte_len)) {
    throw std::invalid_argument("fold_table_load: table range is not constant in overlay");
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

  llvm::IRBuilder<> B(li);
  llvm::Value* idx64 = (arch_ == Arch::X86) ? B.CreateSExtOrTrunc(idx_val, B.getInt64Ty())
                                            : B.CreateZExtOrTrunc(idx_val, B.getInt64Ty());
  if (elem_scale > 1) {
    idx64 = B.CreateMul(idx64, B.getInt64(elem_scale));
  }
  if (lo != 0) {
    idx64 = B.CreateSub(idx64, B.getInt64(lo));
  }
  llvm::Value* gep = B.CreateGEP(arr_const->getType(), gv, {B.getInt64(0), idx64});
  auto* new_load = B.CreateAlignedLoad(li->getType(), gep, llvm::Align(1));
  if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
    new_load->setMetadata(ctx_->getMDKindID("karyo.va"), md);
  }
  li->replaceAllUsesWith(new_load);
  li->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after fold_table_load: " + err);
  }
  return true;
}

bool LiftedModule::replace_uses_with_const(uint32_t bb_index, uint32_t inst_index, uint64_t value,
                                           bool erase_if_unused) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  if (!I->getType()->isIntegerTy()) {
    throw std::invalid_argument(
        "replace_uses_with_const requires an integer-typed instruction (preserves addrspace safety)");
  }
  auto* c = llvm::ConstantInt::get(I->getType(), value, false);
  I->replaceAllUsesWith(c);
  if (erase_if_unused && !I->isTerminator() && I->use_empty() &&
      (!I->mayHaveSideEffects() || llvm::isa<llvm::LoadInst>(I))) {
    I->eraseFromParent();
  }

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after replace_uses_with_const: " + err);
  }
  return true;
}

bool LiftedModule::erase_if_dead(uint32_t bb_index, uint32_t inst_index) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  if (I->isTerminator() || !I->use_empty() || I->mayHaveSideEffects()) {
    return false;
  }
  I->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after erase_if_dead: " + err);
  }
  return true;
}

bool LiftedModule::replace_indirect_br(uint32_t bb_index, uint32_t inst_index,
                                       const std::vector<std::pair<uint64_t, std::string>>& cases,
                                       const std::string& default_block) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  llvm::BasicBlock* bb = I->getParent();

  llvm::Value* target_val = nullptr;
  bool is_indirect_br = false;
  if (auto* ibr = llvm::dyn_cast<llvm::IndirectBrInst>(I)) {
    is_indirect_br = true;
    llvm::IRBuilder<> B(ibr);
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, arch_ == Arch::X86_64 ? 64 : 32);
    target_val = B.CreatePtrToInt(ibr->getAddress(), iptr_ty);
  } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
    if (!ci->getCalledFunction() || ci->getCalledFunction()->getName() != "karyo.jump_indirect" || ci->arg_size() < 1) {
      throw std::invalid_argument("replace_indirect_br requires an indirectbr or @karyo.jump_indirect call");
    }
    target_val = ci->getArgOperand(0);
    if (!target_val->getType()->isIntegerTy()) {
      throw std::invalid_argument("@karyo.jump_indirect target operand must be integer-typed");
    }
  } else {
    throw std::invalid_argument("replace_indirect_br requires an indirectbr or @karyo.jump_indirect call");
  }

  auto* target_int_ty = llvm::cast<llvm::IntegerType>(target_val->getType());

  std::vector<std::pair<uint64_t, llvm::BasicBlock*>> resolved_cases;
  std::set<uint64_t> seen_vals;
  resolved_cases.reserve(cases.size());
  for (const auto& [val, bname] : cases) {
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
    resolved_cases.emplace_back(val, tbb);
  }

  llvm::BasicBlock* def_bb = nullptr;
  if (!default_block.empty()) {
    def_bb = find_block_by_name(fn, default_block);
    if (!def_bb) {
      throw std::invalid_argument("Default basic block not found: " + default_block);
    }
    if (def_bb == &fn->getEntryBlock()) {
      throw std::invalid_argument("Cannot branch to function entry block: " + default_block);
    }
  } else {
    def_bb = llvm::BasicBlock::Create(*ctx_, "karyo_switch_default", fn);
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
  llvm::DominatorTree DT(*fn);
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
      os->removePredecessor(bb);
    }
  }

  if (is_indirect_br) {
    I->eraseFromParent();
  } else {
    // Erase all instructions after the @karyo.jump_indirect call (up to & including terminator)
    std::vector<llvm::Instruction*> to_erase;
    for (auto it = std::next(I->getIterator()); it != bb->end(); ++it) {
      to_erase.push_back(&*it);
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->dropAllReferences();
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->eraseFromParent();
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

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after replace_indirect_br: " + err);
  }
  return true;
}

bool LiftedModule::redirect_branch(uint32_t bb_index, uint32_t inst_index, const std::string& old_succ,
                                   const std::string& new_succ) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  if (!I->isTerminator()) {
    throw std::invalid_argument("redirect_branch requires a terminator instruction");
  }
  llvm::BasicBlock* bb = I->getParent();
  llvm::BasicBlock* old_bb = find_block_by_name(fn, old_succ);
  llvm::BasicBlock* new_bb = find_block_by_name(fn, new_succ);
  if (!old_bb) throw std::invalid_argument("old_succ basic block not found: " + old_succ);
  if (!new_bb) throw std::invalid_argument("new_succ basic block not found: " + new_succ);
  if (new_bb == &fn->getEntryBlock()) {
    throw std::invalid_argument("Cannot redirect branch to function entry block: " + new_succ);
  }
  if (old_bb == new_bb) {
    return false;
  }

  llvm::DominatorTree DT(*fn);
  uint32_t redirected_edges = 0;
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      I->setSuccessor(s, new_bb);
      ++redirected_edges;
    }
  }
  if (redirected_edges == 0) {
    throw std::invalid_argument("Terminator does not have successor: " + old_succ);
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

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after redirect_branch: " + err);
  }
  return true;
}

std::optional<std::vector<uint64_t>> eval_boolean_domain_cone(llvm::Value* root, bool strict_01, uint32_t max_leaves) {
  if (!root || !root->getType()->isIntegerTy() || root->getType()->getIntegerBitWidth() > 64) {
    return std::nullopt;
  }
  max_leaves = std::min<uint32_t>(max_leaves, 14u);

  // Co-inductive {0, 1} classifier for scalar integer and <2 x iN> values
  std::unordered_map<llvm::Value*, bool> is01_memo;
  std::unordered_set<llvm::Value*> is01_visiting;
  std::function<bool(llvm::Value*, bool&)> is_provably_01_impl = [&](llvm::Value* v, bool& used_cycle) -> bool {
    if (!v) return false;
    if (auto it = is01_memo.find(v); it != is01_memo.end()) return it->second;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      bool ok = ci->isZero() || ci->isOne();
      is01_memo[v] = ok;
      return ok;
    }
    if (v->getType()->isIntegerTy(1)) {
      is01_memo[v] = true;
      return true;
    }
    if (auto* fvt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType())) {
      if (fvt->getElementType()->isIntegerTy(1)) {
        is01_memo[v] = true;
        return true;
      }
    }
    if (!is01_visiting.insert(v).second) {
      // Co-inductive assumption for self-referential loop PHIs
      used_cycle = true;
      return true;
    }
    bool local_cycle = false;
    bool res = false;
    if (llvm::isa<llvm::ICmpInst>(v)) {
      res = true;
    } else if (auto* z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
      res = is_provably_01_impl(z->getOperand(0), local_cycle);
    } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
      res = tr->getType()->isIntegerTy(1) || is_provably_01_impl(tr->getOperand(0), local_cycle);
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      res = is_provably_01_impl(sel->getTrueValue(), local_cycle) &&
            is_provably_01_impl(sel->getFalseValue(), local_cycle);
    } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      res = phi->getNumIncomingValues() > 0;
      for (unsigned i = 0; res && i < phi->getNumIncomingValues(); ++i) {
        llvm::Value* iv = phi->getIncomingValue(i);
        if (iv == phi) continue;
        if (!is_provably_01_impl(iv, local_cycle)) res = false;
      }
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      auto opc = bo->getOpcode();
      if (opc == llvm::Instruction::And) {
        auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
        auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
        if ((c0 && c0->isOne()) || (c1 && c1->isOne())) {
          res = true;
        } else {
          bool c_lhs = false;
          if (is_provably_01_impl(bo->getOperand(0), c_lhs)) {
            res = true;
            local_cycle = local_cycle || c_lhs;
          } else {
            res = is_provably_01_impl(bo->getOperand(1), local_cycle);
          }
        }
      } else if (opc == llvm::Instruction::LShr) {
        if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
            sh && bo->getType()->isIntegerTy() && sh->getValue().getActiveBits() <= 64 &&
            sh->getZExtValue() + 1 == bo->getType()->getIntegerBitWidth()) {
          res = true;
        }
      } else if (opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor || opc == llvm::Instruction::Mul) {
        res =
            is_provably_01_impl(bo->getOperand(0), local_cycle) && is_provably_01_impl(bo->getOperand(1), local_cycle);
      }
    }
    is01_visiting.erase(v);
    if (!res || !local_cycle || is01_visiting.empty()) {
      is01_memo[v] = res;
    } else {
      used_cycle = true;
    }
    return res;
  };
  auto is_provably_01 = [&](llvm::Value* v) -> bool {
    bool used_cycle = false;
    return is_provably_01_impl(v, used_cycle);
  };

  struct EvalVal {
    bool is_vec = false;
    unsigned elem_bits = 64;
    llvm::APInt lane0{64, 0};
    llvm::APInt lane1{64, 0};
  };

  auto is_supported_type = [](llvm::Type* ty, bool& is_vec, unsigned& elem_bits) -> bool {
    if (ty->isIntegerTy()) {
      unsigned bw = ty->getIntegerBitWidth();
      if (bw == 0 || bw > 128) return false;
      is_vec = false;
      elem_bits = bw;
      return true;
    }
    if (auto* fvt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
      if (fvt->getNumElements() == 2 && fvt->getElementType()->isIntegerTy()) {
        unsigned bw = fvt->getElementType()->getIntegerBitWidth();
        if (bw == 0 || bw > 128) return false;
        is_vec = true;
        elem_bits = bw;
        return true;
      }
    }
    return false;
  };

  // Build topological order and discover boolean leaf variables
  std::vector<llvm::Value*> topo;
  std::unordered_set<llvm::Value*> visited;
  std::unordered_set<llvm::Value*> active;
  std::unordered_map<llvm::Value*, uint32_t> leaf_bit;
  std::vector<llvm::Value*> leaves;

  auto register_leaf = [&](llvm::Value* v) -> bool {
    if (leaf_bit.contains(v)) return true;
    if (leaves.size() >= max_leaves) return false;
    leaf_bit[v] = static_cast<uint32_t>(leaves.size());
    leaves.push_back(v);
    return true;
  };

  std::function<bool(llvm::Value*)> collect = [&](llvm::Value* cur) -> bool {
    if (!cur) return false;
    bool is_vec = false;
    unsigned elem_bits = 0;
    if (!is_supported_type(cur->getType(), is_vec, elem_bits)) return false;
    if (visited.contains(cur)) return true;
    if (!active.insert(cur).second) return false;  // cycle in cone

    bool ok = false;
    if (llvm::isa<llvm::ConstantInt>(cur) || llvm::isa<llvm::ConstantDataVector>(cur) ||
        llvm::isa<llvm::ConstantVector>(cur) || llvm::isa<llvm::ConstantAggregateZero>(cur)) {
      ok = true;
    } else if (!is_vec && is_provably_01(cur) &&
               (llvm::isa<llvm::ICmpInst>(cur) || llvm::isa<llvm::PHINode>(cur) || llvm::isa<llvm::Argument>(cur) ||
                llvm::isa<llvm::LoadInst>(cur) || llvm::isa<llvm::CallBase>(cur))) {
      // Treat atomic/opaque {0, 1} sources as boolean leaf bits directly
      ok = register_leaf(cur);
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      auto opc = bo->getOpcode();
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Mul ||
          opc == llvm::Instruction::And || opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor ||
          opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) {
        size_t saved_leaves = leaves.size();
        size_t saved_topo = topo.size();
        if (collect(bo->getOperand(0)) && collect(bo->getOperand(1))) {
          ok = true;
        } else {
          for (size_t i = saved_topo; i < topo.size(); ++i) {
            visited.erase(topo[i]);
          }
          topo.resize(saved_topo);
          for (size_t i = saved_leaves; i < leaves.size(); ++i) {
            leaf_bit.erase(leaves[i]);
          }
          leaves.resize(saved_leaves);
          if (!is_vec && is_provably_01(cur)) {
            ok = register_leaf(cur);
          }
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      size_t saved_leaves = leaves.size();
      size_t saved_topo = topo.size();
      if (collect(sel->getCondition()) && collect(sel->getTrueValue()) && collect(sel->getFalseValue())) {
        ok = true;
      } else {
        for (size_t i = saved_topo; i < topo.size(); ++i) {
          visited.erase(topo[i]);
        }
        topo.resize(saved_topo);
        for (size_t i = saved_leaves; i < leaves.size(); ++i) {
          leaf_bit.erase(leaves[i]);
        }
        leaves.resize(saved_leaves);
        if (!is_vec && is_provably_01(cur)) {
          ok = register_leaf(cur);
        }
      }
    } else if (auto* ci_cast = llvm::dyn_cast<llvm::CastInst>(cur)) {
      auto opc = ci_cast->getOpcode();
      if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc) {
        size_t saved_leaves = leaves.size();
        size_t saved_topo = topo.size();
        if (collect(ci_cast->getOperand(0))) {
          ok = true;
        } else {
          for (size_t i = saved_topo; i < topo.size(); ++i) {
            visited.erase(topo[i]);
          }
          topo.resize(saved_topo);
          for (size_t i = saved_leaves; i < leaves.size(); ++i) {
            leaf_bit.erase(leaves[i]);
          }
          leaves.resize(saved_leaves);
          if (!is_vec && is_provably_01(cur)) {
            ok = register_leaf(cur);
          }
        }
      }
    } else if (auto* ee = llvm::dyn_cast<llvm::ExtractElementInst>(cur)) {
      if (auto* idx_c = llvm::dyn_cast<llvm::ConstantInt>(ee->getIndexOperand());
          idx_c && idx_c->getValue().getActiveBits() <= 64 && idx_c->getZExtValue() < 2) {
        ok = collect(ee->getVectorOperand());
      }
    } else if (auto* ie = llvm::dyn_cast<llvm::InsertElementInst>(cur)) {
      if (auto* idx_c = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
          idx_c && idx_c->getValue().getActiveBits() <= 64 && idx_c->getZExtValue() < 2) {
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
    } else if (!is_vec && (!strict_01 || is_provably_01(cur))) {
      ok = register_leaf(cur);
    }

    active.erase(cur);
    if (!ok) return false;
    visited.insert(cur);
    topo.push_back(cur);
    return true;
  };

  if (!collect(root)) return std::nullopt;

  auto eval_binop = [](unsigned opc, const llvm::APInt& a, const llvm::APInt& b) -> llvm::APInt {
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
        return b.uge(bw) ? llvm::APInt(bw, 0) : a.shl(b.getZExtValue());
      case llvm::Instruction::LShr:
        return b.uge(bw) ? llvm::APInt(bw, 0) : a.lshr(b.getZExtValue());
      case llvm::Instruction::AShr:
        return b.uge(bw) ? (a.isNegative() ? llvm::APInt::getAllOnes(bw) : llvm::APInt(bw, 0))
                         : a.ashr(b.getZExtValue());
      default:
        return llvm::APInt(bw, 0);
    }
  };

  const uint32_t num_assignments = 1u << leaves.size();
  std::vector<uint64_t> results;
  results.reserve(num_assignments);
  std::unordered_map<llvm::Value*, EvalVal> env;
  env.reserve(topo.size() * 2);

  for (uint32_t mask = 0; mask < num_assignments; ++mask) {
    env.clear();
    for (llvm::Value* cur : topo) {
      bool is_vec = false;
      unsigned bw = 0;
      is_supported_type(cur->getType(), is_vec, bw);
      EvalVal ev;
      ev.is_vec = is_vec;
      ev.elem_bits = bw;

      if (auto lit = leaf_bit.find(cur); lit != leaf_bit.end()) {
        uint64_t bit = (mask >> lit->second) & 1u;
        ev.lane0 = llvm::APInt(bw, bit);
      } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
        ev.lane0 = ci->getValue();
      } else if (llvm::isa<llvm::ConstantAggregateZero>(cur)) {
        ev.lane0 = llvm::APInt(bw, 0);
        ev.lane1 = llvm::APInt(bw, 0);
      } else if (auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(cur)) {
        ev.lane0 = llvm::APInt(bw, cdv->getElementAsInteger(0));
        ev.lane1 = llvm::APInt(bw, cdv->getElementAsInteger(1));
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
        ev.lane0 = eval_binop(bo->getOpcode(), a.lane0, b.lane0);
        if (is_vec) ev.lane1 = eval_binop(bo->getOpcode(), a.lane1, b.lane1);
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
        auto cast_ap = [&](const llvm::APInt& ap) -> llvm::APInt {
          if (ci_cast->getOpcode() == llvm::Instruction::ZExt) return ap.zext(bw);
          if (ci_cast->getOpcode() == llvm::Instruction::SExt) return ap.sext(bw);
          return ap.trunc(bw);
        };
        ev.lane0 = cast_ap(src.lane0);
        if (is_vec) ev.lane1 = cast_ap(src.lane1);
      } else if (auto* ee = llvm::dyn_cast<llvm::ExtractElementInst>(cur)) {
        const EvalVal& vec = env.at(ee->getVectorOperand());
        uint64_t idx = llvm::cast<llvm::ConstantInt>(ee->getIndexOperand())->getZExtValue();
        ev.lane0 = (idx == 0) ? vec.lane0 : vec.lane1;
      } else if (auto* ie = llvm::dyn_cast<llvm::InsertElementInst>(cur)) {
        if (auto it = env.find(ie->getOperand(0)); it != env.end()) {
          ev.lane0 = it->second.lane0;
          ev.lane1 = it->second.lane1;
        } else {
          ev.lane0 = llvm::APInt(bw, 0);
          ev.lane1 = llvm::APInt(bw, 0);
        }
        const EvalVal& elem = env.at(ie->getOperand(1));
        uint64_t idx = llvm::cast<llvm::ConstantInt>(ie->getOperand(2))->getZExtValue();
        if (idx == 0) ev.lane0 = elem.lane0;
        else ev.lane1 = elem.lane0;
      } else if (auto* sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(cur)) {
        auto read_lane = [&](int idx) -> llvm::APInt {
          if (idx < 0) return llvm::APInt(bw, 0);
          llvm::Value* src_v = (idx < 2) ? sv->getOperand(0) : sv->getOperand(1);
          auto it = env.find(src_v);
          if (it == env.end()) return llvm::APInt(bw, 0);
          return ((idx & 1) == 0) ? it->second.lane0 : it->second.lane1;
        };
        ev.lane0 = read_lane(sv->getMaskValue(0));
        ev.lane1 = read_lane(sv->getMaskValue(1));
      }
      env[cur] = std::move(ev);
    }
    results.push_back(env.at(root).lane0.getZExtValue());
  }

  std::sort(results.begin(), results.end());
  results.erase(std::unique(results.begin(), results.end()), results.end());
  return results;
}

std::optional<std::vector<uint64_t>> LiftedModule::eval_boolean_cone(uint32_t bb_index, uint32_t inst_index,
                                                                     bool strict_01, uint32_t max_leaves) const {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  return eval_boolean_domain_cone(I, strict_01, max_leaves);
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
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  auto* icmp = llvm::dyn_cast<llvm::ICmpInst>(I);
  if (!icmp) {
    throw std::invalid_argument("fold_icmp requires an 'icmp' instruction");
  }
  llvm::Constant* replacement =
      value ? llvm::Constant::getAllOnesValue(icmp->getType()) : llvm::Constant::getNullValue(icmp->getType());
  icmp->replaceAllUsesWith(replacement);
  icmp->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after fold_icmp: " + err);
  }
  return true;
}

bool LiftedModule::fold_branch(uint32_t bb_index, uint32_t inst_index, bool take_true) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  auto* bi = llvm::dyn_cast<llvm::BranchInst>(I);
  if (!bi || !bi->isConditional()) {
    throw std::invalid_argument("fold_branch requires a conditional 'br' terminator");
  }
  llvm::BasicBlock* bb = bi->getParent();
  llvm::BasicBlock* live = take_true ? bi->getSuccessor(0) : bi->getSuccessor(1);
  llvm::BasicBlock* dead = take_true ? bi->getSuccessor(1) : bi->getSuccessor(0);
  dead->removePredecessor(bb, /*KeepOneInputPHIs=*/true);
  auto* new_br = llvm::BranchInst::Create(live, bb);
  if (auto* md = bi->getMetadata(ctx_->getMDKindID("karyo.va"))) {
    new_br->setMetadata(ctx_->getMDKindID("karyo.va"), md);
  }
  bi->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after fold_branch: " + err);
  }
  return true;
}

namespace {

bool prune_switch_default_impl(llvm::SwitchInst* sw, std::optional<uint64_t> fallback_case_val,
                               llvm::LLVMContext& ctx) {
  if (!sw || sw->getNumCases() == 0) return false;
  llvm::BasicBlock* bb = sw->getParent();
  llvm::BasicBlock* old_def = sw->getDefaultDest();

  auto chosen = sw->case_end();
  if (fallback_case_val.has_value()) {
    auto* cond_ty = llvm::cast<llvm::IntegerType>(sw->getCondition()->getType());
    auto* cv = llvm::ConstantInt::get(cond_ty, *fallback_case_val, false);
    auto it = sw->findCaseValue(cv);
    if (it == sw->case_default()) {
      throw std::invalid_argument("prune_switch_default: fallback_case_val not found in switch cases");
    }
    chosen = it;
  } else {
    chosen = sw->case_begin();
  }

  llvm::BasicBlock* new_def = chosen->getCaseSuccessor();
  if (sw->getNumCases() == 1) {
    // Only one explicit case remains and default is unreachable: collapse to unconditional branch.
    // Remove one predecessor edge from old_def (which covers both old_def != new_def and old_def == new_def).
    old_def->removePredecessor(bb, /*KeepOneInputPHIs=*/true);
    auto* new_br = llvm::BranchInst::Create(new_def, bb);
    if (auto* md = sw->getMetadata(ctx.getMDKindID("karyo.va"))) {
      new_br->setMetadata(ctx.getMDKindID("karyo.va"), md);
    }
    sw->eraseFromParent();
    return true;
  }

  // >= 2 cases: redirect default -> new_def and remove the chosen case arm.
  // Net edge delta: new_def (-1 case + 1 default = 0), old_def (-1 default).
  // If old_def == new_def, net delta is -1 on old_def.
  old_def->removePredecessor(bb, /*KeepOneInputPHIs=*/true);
  sw->setDefaultDest(new_def);
  sw->removeCase(chosen);
  return true;
}

}  // namespace

bool LiftedModule::prune_switch_default(uint32_t bb_index, uint32_t inst_index,
                                        std::optional<uint64_t> fallback_case_val) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  auto* sw = llvm::dyn_cast<llvm::SwitchInst>(I);
  if (!sw) {
    throw std::invalid_argument("prune_switch_default requires a 'switch' terminator");
  }
  if (sw->getNumCases() == 0) {
    return false;
  }
  bool ok = prune_switch_default_impl(sw, fallback_case_val, *ctx_);
  if (ok) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after prune_switch_default: " + err);
    }
  }
  return ok;
}

uint32_t LiftedModule::prune_covered_switches() {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) return 0;

  std::vector<llvm::SwitchInst*> switches;
  for (auto& BB : *fn) {
    if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(BB.getTerminator())) {
      if (sw->getNumCases() >= 1) {
        switches.push_back(sw);
      }
    }
  }

  uint32_t pruned = 0;
  for (llvm::SwitchInst* sw : switches) {
    auto vals = eval_boolean_domain_cone(sw->getCondition(), /*strict_01=*/true, /*max_leaves=*/14);
    if (!vals || vals->empty()) continue;

    auto* cond_ty = llvm::dyn_cast<llvm::IntegerType>(sw->getCondition()->getType());
    if (!cond_ty) continue;
    bool all_covered = true;
    for (uint64_t v : *vals) {
      auto* cv = llvm::ConstantInt::get(cond_ty, v, false);
      if (sw->findCaseValue(cv) == sw->case_default()) {
        all_covered = false;
        break;
      }
    }
    if (!all_covered) continue;

    if (prune_switch_default_impl(sw, (*vals)[0], *ctx_)) {
      ++pruned;
    }
  }

  if (pruned > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after prune_covered_switches: " + err);
    }
  }
  return pruned;
}

uint32_t LiftedModule::canonicalize_constant_calls(const std::vector<std::pair<VA, VA>>& va_ranges) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) return 0;

  auto in_ranges = [&](VA va) {
    if (va_ranges.empty()) return true;
    for (const auto& [lo, hi] : va_ranges) {
      if (va >= lo && va < hi) return true;
    }
    return false;
  };

  std::vector<std::pair<llvm::CallInst*, VA>> targets;
  for (auto& BB : *fn) {
    for (auto& I : BB) {
      auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
      if (!ci || ci->getCalledFunction() != nullptr) continue;
      llvm::Value* callee = ci->getCalledOperand();
      llvm::ConstantInt* cva = nullptr;
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(callee)) {
        if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
          cva = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0));
        }
      } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(callee)) {
        cva = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0));
      }
      if (!cva || cva->getBitWidth() > 64) continue;
      VA va = cva->getZExtValue();
      if (!in_ranges(va)) continue;
      targets.emplace_back(ci, va);
    }
  }

  if (targets.empty()) return 0;

  std::unordered_map<std::string, VA> existing_syms = extern_symbols();
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
  auto* nmd = mod_->getOrInsertNamedMetadata("karyo.extern_syms");

  uint32_t count = 0;
  for (auto& [ci, va] : targets) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "sub_%llx", static_cast<unsigned long long>(va));
    std::string sub_name(buf);

    llvm::FunctionType* call_fty = ci->getFunctionType();
    llvm::Function* callee_fn = mod_->getFunction(sub_name);
    llvm::SmallVector<llvm::Value*, 8> call_args;

    if (callee_fn) {
      llvm::FunctionType* decl_fty = callee_fn->getFunctionType();
      if (decl_fty->getReturnType() != call_fty->getReturnType()) continue;
      unsigned n_decl = decl_fty->getNumParams();
      if (ci->arg_size() < n_decl) continue;
      if (!decl_fty->isVarArg() && ci->arg_size() > n_decl) {
        // Trim trailing extra register args only when leading arg types match the existing declaration.
        bool types_ok = true;
        for (unsigned i = 0; i < n_decl; ++i) {
          if (ci->getArgOperand(i)->getType() != decl_fty->getParamType(i)) {
            types_ok = false;
            break;
          }
        }
        if (!types_ok) continue;
        for (unsigned i = 0; i < n_decl; ++i)
          call_args.push_back(ci->getArgOperand(i));
      } else {
        bool types_ok = true;
        for (unsigned i = 0; i < n_decl; ++i) {
          if (ci->getArgOperand(i)->getType() != decl_fty->getParamType(i)) {
            types_ok = false;
            break;
          }
        }
        if (!types_ok) continue;
        for (unsigned i = 0; i < ci->arg_size(); ++i)
          call_args.push_back(ci->getArgOperand(i));
      }
    } else {
      callee_fn = llvm::Function::Create(call_fty, llvm::GlobalValue::ExternalLinkage, sub_name, mod_.get());
      for (unsigned i = 0; i < ci->arg_size(); ++i)
        call_args.push_back(ci->getArgOperand(i));
    }

    llvm::IRBuilder<> B(ci);
    llvm::CallInst* new_ci = B.CreateCall(callee_fn->getFunctionType(), callee_fn, call_args);
    new_ci->setCallingConv(ci->getCallingConv());
    new_ci->setTailCallKind(ci->getTailCallKind());
    if (!ci->getType()->isVoidTy()) {
      new_ci->takeName(ci);
      ci->replaceAllUsesWith(new_ci);
    }
    llvm::Value* old_callee = ci->getCalledOperand();
    ci->eraseFromParent();
    if (auto* old_itp = llvm::dyn_cast<llvm::IntToPtrInst>(old_callee); old_itp && old_itp->use_empty()) {
      old_itp->eraseFromParent();
    }

    if (!existing_syms.contains(sub_name)) {
      llvm::Metadata* ops[2] = {llvm::MDString::get(*ctx_, sub_name),
                                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))};
      nmd->addOperand(llvm::MDNode::get(*ctx_, ops));
      existing_syms[sub_name] = va;
    }
    ++count;
  }

  if (count > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after canonicalize_constant_calls: " + err);
    }
  }
  return count;
}

bool LiftedModule::replace_call_with_iat(uint32_t bb_index, uint32_t inst_index, const std::string& api_name) {
  if (api_name.empty()) return false;
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) return false;
  llvm::Instruction* inst = lookup_instruction(fn, bb_index, inst_index);
  auto* ci = llvm::dyn_cast_or_null<llvm::CallInst>(inst);
  if (!ci || !ci->getType()->isIntegerTy()) return false;

  std::string sym_name = (api_name.rfind("__karyo_iat_", 0) == 0) ? api_name : ("__karyo_iat_" + api_name);
  llvm::Function* iat_fn = mod_->getFunction(sym_name);
  if (!iat_fn) {
    auto* fty = llvm::FunctionType::get(ci->getType(), /*isVarArg=*/true);
    iat_fn = llvm::Function::Create(fty, llvm::GlobalValue::ExternalLinkage, sym_name, mod_.get());
    iat_fn->setDSOLocal(true);
  }

  llvm::IRBuilder<> B(ci);
  llvm::Value* pti = B.CreatePtrToInt(iat_fn, ci->getType());
  if (auto* pti_i = llvm::dyn_cast<llvm::Instruction>(pti)) {
    pti_i->takeName(ci);
  }
  ci->replaceAllUsesWith(pti);
  ci->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after replace_call_with_iat: " + err);
  }
  return true;
}

uint32_t LiftedModule::split_overlapping_allocas() {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn || fn->empty()) return 0;

  llvm::Type* i8_ty = llvm::Type::getInt8Ty(*ctx_);
  llvm::Type* i64_ty = llvm::Type::getInt64Ty(*ctx_);
  llvm::Type* i128_ty = llvm::Type::getInt128Ty(*ctx_);
  auto* v2i64_ty = llvm::FixedVectorType::get(i64_ty, 2);

  std::vector<llvm::LoadInst*> loads_to_split;
  std::vector<llvm::StoreInst*> stores_to_split;

  for (auto& I : fn->getEntryBlock()) {
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I);
    if (!ai || ai->getAddressSpace() != 0) continue;

    // Collect transitive pointer uses; bail if pointer escapes (ptrtoint, call arg, phi, select, store value).
    bool escaped = false;
    bool has_wide = false;
    bool has_narrow = false;
    std::vector<llvm::LoadInst*> ai_wide_loads;
    std::vector<llvm::StoreInst*> ai_wide_stores;
    llvm::SmallVector<llvm::Value*, 32> wl;
    llvm::DenseSet<llvm::Value*> vis;
    wl.push_back(ai);
    vis.insert(ai);

    while (!wl.empty() && !escaped) {
      llvm::Value* ptr_v = wl.pop_back_val();
      for (llvm::Use& u : ptr_v->uses()) {
        llvm::User* usr = u.getUser();
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          if (vis.insert(gep).second) wl.push_back(gep);
        } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
          if (vis.insert(bc).second) wl.push_back(bc);
        } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(usr)) {
          llvm::Type* ty = ld->getType();
          if (ty == i128_ty || ty == v2i64_ty) {
            has_wide = true;
            ai_wide_loads.push_back(ld);
          } else if (ty->isIntegerTy() && ty->getIntegerBitWidth() <= 64) {
            has_narrow = true;
          }
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          if (u.getOperandNo() != 1) {
            escaped = true;
            break;
          }
          llvm::Type* ty = st->getValueOperand()->getType();
          if (ty == i128_ty || ty == v2i64_ty) {
            has_wide = true;
            ai_wide_stores.push_back(st);
          } else if (ty->isIntegerTy() && ty->getIntegerBitWidth() <= 64) {
            has_narrow = true;
          }
        } else if (llvm::isa<llvm::MemIntrinsic>(usr)) {
          // llvm.memset / llvm.memcpy on the alloca is SROA-compatible
          continue;
        } else {
          escaped = true;
          break;
        }
      }
    }

    if (!escaped && has_wide && has_narrow) {
      loads_to_split.insert(loads_to_split.end(), ai_wide_loads.begin(), ai_wide_loads.end());
      stores_to_split.insert(stores_to_split.end(), ai_wide_stores.begin(), ai_wide_stores.end());
    }
  }

  uint32_t split_count = 0;
  for (llvm::LoadInst* ld : loads_to_split) {
    llvm::IRBuilder<> B(ld);
    llvm::Value* p0 = ld->getPointerOperand();
    llvm::Value* lo = B.CreateAlignedLoad(i64_ty, p0, llvm::Align(1));
    llvm::Value* p1 = B.CreateInBoundsGEP(i8_ty, p0, llvm::ConstantInt::get(i64_ty, 8));
    llvm::Value* hi = B.CreateAlignedLoad(i64_ty, p1, llvm::Align(1));
    llvm::Value* rebuilt = nullptr;
    if (ld->getType() == i128_ty) {
      llvm::Value* z0 = B.CreateZExt(lo, i128_ty);
      llvm::Value* z1 = B.CreateZExt(hi, i128_ty);
      llvm::Value* sh = B.CreateShl(z1, llvm::ConstantInt::get(i128_ty, 64));
      rebuilt = B.CreateOr(sh, z0);
    } else {
      llvm::Value* v0 = B.CreateInsertElement(llvm::PoisonValue::get(v2i64_ty), lo, uint64_t{0});
      rebuilt = B.CreateInsertElement(v0, hi, uint64_t{1});
    }
    ld->replaceAllUsesWith(rebuilt);
    ld->eraseFromParent();
    ++split_count;
  }

  for (llvm::StoreInst* st : stores_to_split) {
    llvm::IRBuilder<> B(st);
    llvm::Value* val = st->getValueOperand();
    llvm::Value* p0 = st->getPointerOperand();
    llvm::Value *lo = nullptr, *hi = nullptr;
    if (val->getType() == i128_ty) {
      lo = B.CreateTrunc(val, i64_ty);
      hi = B.CreateTrunc(B.CreateLShr(val, llvm::ConstantInt::get(i128_ty, 64)), i64_ty);
    } else {
      lo = B.CreateExtractElement(val, uint64_t{0});
      hi = B.CreateExtractElement(val, uint64_t{1});
    }
    B.CreateAlignedStore(lo, p0, llvm::Align(1));
    llvm::Value* p1 = B.CreateInBoundsGEP(i8_ty, p0, llvm::ConstantInt::get(i64_ty, 8));
    B.CreateAlignedStore(hi, p1, llvm::Align(1));
    st->eraseFromParent();
    ++split_count;
  }

  if (split_count > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after split_overlapping_allocas: " + err);
    }
  }
  return split_count;
}

}  // namespace karyo
