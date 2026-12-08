#include "alloca_analysis.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo::passes {

uint32_t prune_dead_clobber_ranges(llvm::Module& mod) {
  llvm::Function* clob_fn = mod.getFunction(intrinsics::kClobberRange);
  if (!clob_fn || clob_fn->use_empty()) return 0;

  const llvm::DataLayout& dl = mod.getDataLayout();
  std::vector<llvm::AllocaInst*> candidate_allocas;
  llvm::DenseSet<llvm::AllocaInst*> seen_allocas;

  for (llvm::User* u : clob_fn->users()) {
    auto* ci = llvm::dyn_cast<llvm::CallInst>(u);
    if (!ci || ci->arg_size() < 2) continue;
    llvm::APInt clob_ap = gep_offset_apint(dl, ci->getArgOperand(0));
    llvm::Value* base = ci->getArgOperand(0)->stripAndAccumulateConstantOffsets(dl, clob_ap, true);
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
    if (!ai || !ai->isStaticAlloca()) continue;
    if (seen_allocas.insert(ai).second) {
      candidate_allocas.push_back(ai);
    }
  }

  AllocaAnalysisOptions opts;
  opts.require_constant_offsets = true;
  opts.allow_clobber_range = true;
  opts.allow_phi_select = false;
  opts.allow_mem_transfer = false;
  opts.check_access_in_bounds = false;

  uint32_t pruned = 0;
  for (llvm::AllocaInst* ai : candidate_allocas) {
    AllocaSummary summary = analyze_static_alloca(ai, dl, opts);
    if (summary.escaped) continue;

    for (const AllocaByteUse& cl : summary.clobber_ranges) {
      if (!cl.has_const_offset) continue;
      uint64_t c_lo = cl.offset;
      uint64_t c_hi = c_lo + cl.size;

      bool has_load = false;
      for (const AllocaByteUse& ld : summary.loads) {
        if (!ld.has_const_offset || ld.size > std::numeric_limits<uint64_t>::max() - ld.offset) {
          has_load = true;
          break;
        }
        uint64_t l_lo = ld.offset;
        uint64_t l_hi = l_lo + ld.size;
        if (l_lo < c_hi && c_lo < l_hi) {
          has_load = true;
          break;
        }
      }

      if (!has_load) {
        cl.inst->eraseFromParent();
        ++pruned;
      }
    }
  }

  if (clob_fn->use_empty()) {
    clob_fn->eraseFromParent();
  }
  return pruned;
}

bool is_switch_provably_covered(llvm::SwitchInst* sw, FiniteTargets* out_targets) {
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

bool prune_switch_default(llvm::SwitchInst* sw, std::optional<llvm::APInt> fallback_case_val) {
  if (!sw || sw->getNumCases() == 0) return false;
  llvm::BasicBlock* bb = sw->getParent();
  llvm::LLVMContext& ctx = sw->getContext();
  llvm::BasicBlock* old_def = sw->getDefaultDest();

  auto chosen = sw->case_end();
  if (fallback_case_val.has_value()) {
    auto* cond_ty = llvm::dyn_cast<llvm::IntegerType>(sw->getCondition()->getType());
    if (!cond_ty || cond_ty->getBitWidth() != fallback_case_val->getBitWidth()) {
      throw std::invalid_argument("prune_switch_default: fallback_case_val not found in switch cases");
    }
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
    old_def->removePredecessor(bb, /*KeepOneInputPHIs=*/true);
    auto* new_br = llvm::BranchInst::Create(new_def, bb);
    if (auto* md = sw->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
      new_br->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
    }
    sw->eraseFromParent();
    return true;
  }

  old_def->removePredecessor(bb, /*KeepOneInputPHIs=*/true);
  sw->setDefaultDest(new_def);
  sw->removeCase(chosen);
  return true;
}

uint32_t prune_covered_switches(llvm::Module& mod) {
  std::vector<llvm::SwitchInst*> switches;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration()) continue;
    for (llvm::BasicBlock& bb : fn) {
      if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(bb.getTerminator())) {
        if (sw->getNumCases() >= 1) {
          switches.push_back(sw);
        }
      }
    }
  }

  uint32_t pruned = 0;
  for (llvm::SwitchInst* sw : switches) {
    FiniteTargets vals;
    if (!is_switch_provably_covered(sw, &vals)) continue;
    if (prune_switch_default(sw, vals.values[0])) {
      ++pruned;
    }
  }
  return pruned;
}

uint32_t canonicalize_constant_calls(llvm::Module& mod, const std::vector<std::pair<VA, VA>>& va_ranges) {
  auto in_ranges = [&](VA va) {
    if (va_ranges.empty()) return true;
    for (const auto& [lo, hi] : va_ranges) {
      if (va >= lo && va < hi) return true;
    }
    return false;
  };

  std::vector<std::pair<llvm::CallInst*, VA>> targets;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration()) continue;
    for (llvm::BasicBlock& bb : fn) {
      for (llvm::Instruction& inst : bb) {
        auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst);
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
  }

  if (targets.empty()) return 0;

  std::unordered_map<std::string, VA> existing_syms;
  if (auto* nmd = mod.getNamedMetadata(intrinsics::kMdExternSyms)) {
    for (unsigned i = 0; i < nmd->getNumOperands(); ++i) {
      const llvm::MDNode* node = nmd->getOperand(i);
      if (!node || node->getNumOperands() < 2) continue;
      auto* sym_md = llvm::dyn_cast<llvm::MDString>(node->getOperand(0));
      auto* va_md = llvm::dyn_cast<llvm::ConstantAsMetadata>(node->getOperand(1));
      if (!sym_md || !va_md) continue;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(va_md->getValue())) {
        existing_syms[sym_md->getString().str()] = ci->getZExtValue();
      }
    }
  }

  llvm::LLVMContext& ctx = mod.getContext();
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* nmd = mod.getOrInsertNamedMetadata(intrinsics::kMdExternSyms);

  uint32_t count = 0;
  for (auto& [ci, va] : targets) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "sub_%llx", static_cast<unsigned long long>(va));
    std::string sub_name(buf);

    llvm::FunctionType* call_fty = ci->getFunctionType();
    llvm::Function* callee_fn = mod.getFunction(sub_name);
    llvm::SmallVector<llvm::Value*, 8> call_args;

    if (callee_fn) {
      llvm::FunctionType* decl_fty = callee_fn->getFunctionType();
      if (decl_fty->getReturnType() != call_fty->getReturnType()) continue;
      unsigned n_decl = decl_fty->getNumParams();
      if (ci->arg_size() < n_decl) continue;
      bool types_ok = true;
      for (unsigned i = 0; i < n_decl; ++i) {
        if (ci->getArgOperand(i)->getType() != decl_fty->getParamType(i)) {
          types_ok = false;
          break;
        }
      }
      if (!types_ok) continue;
      unsigned n_copy = (!decl_fty->isVarArg() && ci->arg_size() > n_decl) ? n_decl : ci->arg_size();
      for (unsigned i = 0; i < n_copy; ++i) {
        call_args.push_back(ci->getArgOperand(i));
      }
    } else {
      callee_fn = llvm::Function::Create(call_fty, llvm::GlobalValue::ExternalLinkage, sub_name, &mod);
      for (unsigned i = 0; i < ci->arg_size(); ++i) {
        call_args.push_back(ci->getArgOperand(i));
      }
    }

    llvm::IRBuilder<> B(ci);
    llvm::CallInst* new_ci = B.CreateCall(callee_fn->getFunctionType(), callee_fn, call_args);
    new_ci->setCallingConv(ci->getCallingConv());
    if (ci->getCallingConv() == llvm::CallingConv::X86_FastCall) {
      const unsigned reg_n = static_cast<unsigned>(std::min<size_t>(call_args.size(), 2));
      for (unsigned ai = 0; ai < reg_n; ++ai) {
        if (ci->paramHasAttr(ai, llvm::Attribute::InReg)) {
          new_ci->addParamAttr(ai, llvm::Attribute::InReg);
          if (callee_fn->use_empty()) callee_fn->addParamAttr(ai, llvm::Attribute::InReg);
        }
      }
    }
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
      llvm::Metadata* ops[2] = {llvm::MDString::get(ctx, sub_name),
                                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))};
      nmd->addOperand(llvm::MDNode::get(ctx, ops));
      existing_syms[sub_name] = va;
    }
    ++count;
  }

  return count;
}

}  // namespace karyo::passes
