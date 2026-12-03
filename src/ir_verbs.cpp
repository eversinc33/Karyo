#include <karyo/llvm_lifter.hpp>

#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ModuleSlotTracker.h>
#include <llvm/Support/raw_ostream.h>

#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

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
        I.print(os);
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

}  // namespace karyo
