#include <karyo/finite_domain.hpp>
#include <karyo/llvm_lifter.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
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
  if (li->isVolatile() || li->isAtomic()) {
    return false;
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

  auto* va_md = li->getMetadata(ctx_->getMDKindID("karyo.va"));

  llvm::IRBuilder<> FB(fast_bb);
  llvm::Value* gep = FB.CreateGEP(arr_const->getType(), gv, {FB.getInt64(0), idx64});
  auto* fast_load = FB.CreateAlignedLoad(li->getType(), gep, llvm::Align(1));
  if (va_md) {
    fast_load->setMetadata(ctx_->getMDKindID("karyo.va"), va_md);
  }
  FB.CreateBr(merge_bb);

  llvm::IRBuilder<> OB(oob_bb);
  auto* oob_load = OB.CreateAlignedLoad(li->getType(), li->getPointerOperand(), li->getAlign());
  if (va_md) {
    oob_load->setMetadata(ctx_->getMDKindID("karyo.va"), va_md);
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
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  if (!I->getType()->isIntegerTy()) {
    throw std::invalid_argument(
        "replace_uses_with_const requires an integer-typed instruction (preserves addrspace safety)");
  }
  auto* c = llvm::ConstantInt::get(I->getType(), value, false);
  I->replaceAllUsesWith(c);
  const auto* li = llvm::dyn_cast<llvm::LoadInst>(I);
  bool safe_to_erase = !I->mayHaveSideEffects() && (!li || (!li->isVolatile() && !li->isAtomic()));
  if (erase_if_unused && !I->isTerminator() && I->use_empty() && safe_to_erase) {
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
    // Erase all instructions after the @karyo.jump_indirect call (up to & including terminator).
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

uint32_t LiftedModule::fold_icmps(const std::vector<std::tuple<uint32_t, uint32_t, bool>>& folds) {
  if (folds.empty()) return 0;
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) throw std::invalid_argument("Module has no defined function");

  std::vector<llvm::BasicBlock*> bbs;
  bbs.reserve(fn->size());
  for (auto& BB : *fn) {
    bbs.push_back(&BB);
  }

  std::map<uint32_t, std::map<uint32_t, bool>> per_bb;
  for (const auto& [bb_idx, inst_idx, val] : folds) {
    if (bb_idx >= bbs.size()) {
      throw std::out_of_range("bb_index out of range for function");
    }
    auto& m = per_bb[bb_idx];
    auto [it, inserted] = m.emplace(inst_idx, val);
    if (!inserted && it->second != val) {
      throw std::invalid_argument("fold_icmps received conflicting boolean values for the same icmp instruction");
    }
  }

  std::vector<std::pair<llvm::ICmpInst*, bool>> resolved;
  resolved.reserve(folds.size());
  for (const auto& [bb_idx, idx_map] : per_bb) {
    llvm::BasicBlock* bb = bbs[bb_idx];
    auto target_it = idx_map.begin();
    uint32_t cur_idx = 0;
    for (auto& I : *bb) {
      if (target_it == idx_map.end()) break;
      if (cur_idx == target_it->first) {
        auto* icmp = llvm::dyn_cast<llvm::ICmpInst>(&I);
        if (!icmp) {
          throw std::invalid_argument("fold_icmps requires every target to be an 'icmp' instruction");
        }
        resolved.emplace_back(icmp, target_it->second);
        ++target_it;
      }
      ++cur_idx;
    }
    if (target_it != idx_map.end()) {
      throw std::out_of_range("inst_index out of range for basic block");
    }
  }

  for (auto& [icmp, val] : resolved) {
    llvm::Constant* replacement =
        val ? llvm::Constant::getAllOnesValue(icmp->getType()) : llvm::Constant::getNullValue(icmp->getType());
    icmp->replaceAllUsesWith(replacement);
    icmp->eraseFromParent();
  }

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after fold_icmps: " + err);
  }
  return static_cast<uint32_t>(resolved.size());
}

uint32_t LiftedModule::replace_with_icmps(const std::vector<ICmpRewrite>& rewrites) {
  if (rewrites.empty()) return 0;
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) throw std::invalid_argument("Module has no defined function");

  auto parse_pred = [](const std::string& p) -> llvm::CmpInst::Predicate {
    if (p == "eq") return llvm::CmpInst::ICMP_EQ;
    if (p == "ne") return llvm::CmpInst::ICMP_NE;
    if (p == "ult") return llvm::CmpInst::ICMP_ULT;
    if (p == "ule") return llvm::CmpInst::ICMP_ULE;
    if (p == "ugt") return llvm::CmpInst::ICMP_UGT;
    if (p == "uge") return llvm::CmpInst::ICMP_UGE;
    if (p == "slt") return llvm::CmpInst::ICMP_SLT;
    if (p == "sle") return llvm::CmpInst::ICMP_SLE;
    if (p == "sgt") return llvm::CmpInst::ICMP_SGT;
    if (p == "sge") return llvm::CmpInst::ICMP_SGE;
    throw std::invalid_argument("replace_with_icmps: unsupported icmp predicate: " + p);
  };

  std::vector<llvm::BasicBlock*> bbs;
  bbs.reserve(fn->size());
  for (auto& BB : *fn) {
    bbs.push_back(&BB);
  }

  std::vector<std::vector<llvm::Instruction*>> bb_insts(bbs.size());
  for (size_t bi = 0; bi < bbs.size(); ++bi) {
    for (auto& I : *bbs[bi]) {
      bb_insts[bi].push_back(&I);
    }
  }

  llvm::ModuleSlotTracker mst(mod_.get(), /*ShouldInitializeAllMetadata=*/false);
  mst.incorporateFunction(*fn);
  std::unordered_map<std::string, llvm::Argument*> arg_by_name;
  for (auto& arg : fn->args()) {
    std::string disp = value_display_name(&arg, mst);
    arg_by_name[disp] = &arg;
    if (!disp.empty() && disp[0] == '%') {
      arg_by_name[disp.substr(1)] = &arg;
    }
  }

  llvm::DominatorTree DT(*fn);

  struct ResolvedRewrite {
    llvm::Instruction* target = nullptr;
    llvm::CmpInst::Predicate pred = llvm::CmpInst::ICMP_EQ;
    llvm::Value* lhs = nullptr;
    uint64_t rhs_const = 0;
  };
  std::vector<ResolvedRewrite> resolved;
  resolved.reserve(rewrites.size());
  std::unordered_set<llvm::Instruction*> seen_targets;

  for (const auto& rw : rewrites) {
    if (rw.target_bb >= bb_insts.size()) {
      throw std::out_of_range("replace_with_icmps: target bb_index out of range");
    }
    if (rw.target_inst >= bb_insts[rw.target_bb].size()) {
      throw std::out_of_range("replace_with_icmps: target inst_index out of range");
    }
    llvm::Instruction* target = bb_insts[rw.target_bb][rw.target_inst];
    if (!seen_targets.insert(target).second) {
      throw std::invalid_argument("replace_with_icmps: duplicate target instruction in batch");
    }
    if (!target->getType()->isIntegerTy(1) || target->isTerminator()) {
      throw std::invalid_argument("replace_with_icmps: target must be a non-terminator i1 instruction");
    }

    llvm::CmpInst::Predicate pred = parse_pred(rw.pred);
    llvm::Value* lhs = nullptr;
    if (!rw.lhs_arg_name.empty()) {
      auto it = arg_by_name.find(rw.lhs_arg_name);
      if (it == arg_by_name.end()) {
        throw std::invalid_argument("replace_with_icmps: unknown argument LHS: " + rw.lhs_arg_name);
      }
      lhs = it->second;
    } else {
      if (rw.lhs_bb >= bb_insts.size() || rw.lhs_inst >= bb_insts[rw.lhs_bb].size()) {
        throw std::out_of_range("replace_with_icmps: lhs instruction index out of range");
      }
      lhs = bb_insts[rw.lhs_bb][rw.lhs_inst];
    }

    if (!lhs->getType()->isIntegerTy() || lhs->getType()->getIntegerBitWidth() > 64) {
      throw std::invalid_argument("replace_with_icmps: lhs must be a scalar integer of width <= 64");
    }
    if (auto* lhs_i = llvm::dyn_cast<llvm::Instruction>(lhs)) {
      llvm::Instruction* ins_pt =
          llvm::isa<llvm::PHINode>(target) ? &*target->getParent()->getFirstInsertionPt() : target;
      if (lhs_i == target || !DT.dominates(lhs_i, ins_pt)) {
        throw std::invalid_argument("replace_with_icmps: lhs does not dominate target instruction");
      }
    }

    resolved.push_back({target, pred, lhs, rw.rhs_const});
  }

  for (const auto& r : resolved) {
    if (auto* lhs_i = llvm::dyn_cast<llvm::Instruction>(r.lhs); lhs_i && seen_targets.contains(lhs_i)) {
      throw std::invalid_argument("replace_with_icmps: target cannot also be an lhs in the same batch");
    }
  }

  for (const auto& r : resolved) {
    llvm::Instruction* ins_pt =
        llvm::isa<llvm::PHINode>(r.target) ? &*r.target->getParent()->getFirstInsertionPt() : r.target;
    llvm::IRBuilder<> B(ins_pt);
    llvm::Value* rhs = llvm::ConstantInt::get(r.lhs->getType(), r.rhs_const, /*isSigned=*/false);
    llvm::Value* cmp = B.CreateICmp(r.pred, r.lhs, rhs);
    r.target->replaceAllUsesWith(cmp);
  }
  for (const auto& r : resolved) {
    if (r.target->use_empty() && !r.target->mayHaveSideEffects()) {
      r.target->eraseFromParent();
    }
  }

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after replace_with_icmps: " + err);
  }
  return static_cast<uint32_t>(resolved.size());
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

bool prune_switch_default_impl(llvm::SwitchInst* sw, const std::optional<llvm::APInt>& fallback_case_val,
                               llvm::LLVMContext& ctx) {
  if (!sw || sw->getNumCases() == 0) return false;
  llvm::BasicBlock* bb = sw->getParent();
  llvm::BasicBlock* old_def = sw->getDefaultDest();

  auto chosen = sw->case_end();
  if (fallback_case_val.has_value()) {
    auto* cv = llvm::ConstantInt::get(ctx, *fallback_case_val);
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

bool is_switch_provably_covered(llvm::SwitchInst* sw, FiniteTargets* out_targets = nullptr) {
  if (!sw || sw->getNumCases() == 0) return false;
  auto* cond_ty = llvm::dyn_cast<llvm::IntegerType>(sw->getCondition()->getType());
  if (!cond_ty) return false;

  FiniteDomainOptions opts;
  opts.strict_01 = true;
  opts.max_leaves = 14;
  opts.reject_undef_poison_freeze = true;
  FiniteTargets vals = karyo::collect_finite_targets(sw->getCondition(), opts);
  if (!vals.is_proven()) return false;

  for (const llvm::APInt& v : vals.values) {
    auto* cv = llvm::ConstantInt::get(cond_ty->getContext(), v);
    if (sw->findCaseValue(cv) == sw->case_default()) {
      return false;
    }
  }
  if (out_targets) {
    *out_targets = std::move(vals);
  }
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
  if (sw->getNumCases() == 0 || !is_switch_provably_covered(sw)) {
    return false;
  }
  std::optional<llvm::APInt> fallback_ap;
  if (fallback_case_val.has_value()) {
    auto* cond_ty = llvm::cast<llvm::IntegerType>(sw->getCondition()->getType());
    fallback_ap = llvm::APInt(cond_ty->getBitWidth(), *fallback_case_val, false);
  }
  bool ok = prune_switch_default_impl(sw, fallback_ap, *ctx_);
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
    FiniteTargets vals;
    if (!is_switch_provably_covered(sw, &vals)) continue;

    if (prune_switch_default_impl(sw, vals.values[0], *ctx_)) {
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
          if (ld->isVolatile() || ld->isAtomic()) {
            escaped = true;
            break;
          }
          llvm::Type* ty = ld->getType();
          if (ty == i128_ty || ty == v2i64_ty) {
            has_wide = true;
            ai_wide_loads.push_back(ld);
          } else if (ty->isIntegerTy() && ty->getIntegerBitWidth() <= 64) {
            has_narrow = true;
          }
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          if (u.getOperandNo() != 1 || st->isVolatile() || st->isAtomic()) {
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
        } else if (auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(usr)) {
          if (mi->isVolatile()) {
            escaped = true;
            break;
          }
          // Non-volatile llvm.memset / llvm.memcpy on the alloca is SROA-compatible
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
