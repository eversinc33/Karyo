#include <karyo/alloca_analysis.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/llvm_compat.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/CallingConv.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>

#include <array>
#include <cctype>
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
    llvm::APInt clob_ap = ir::gep_offset_apint(dl, ci->getArgOperand(0));
    llvm::Value* base = ci->getArgOperand(0)->stripAndAccumulateConstantOffsets(dl, clob_ap, true);
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
    if (!ai || !ai->isStaticAlloca()) continue;
    if (seen_allocas.insert(ai).second) {
      candidate_allocas.push_back(ai);
    }
  }

  ir::AllocaAnalysisOptions opts;
  opts.require_constant_offsets = true;
  opts.allow_clobber_range = true;
  opts.allow_phi_select = false;
  opts.allow_mem_transfer = false;
  opts.check_access_in_bounds = false;

  uint32_t pruned = 0;
  for (llvm::AllocaInst* ai : candidate_allocas) {
    ir::AllocaSummary summary = ir::analyze_static_alloca(ai, dl, opts);
    if (summary.escaped) continue;

    for (const ir::AllocaByteUse& cl : summary.clobber_ranges) {
      if (!cl.has_const_offset) continue;
      uint64_t c_lo = cl.offset;
      uint64_t c_hi = c_lo + cl.size;

      bool has_load = false;
      for (const ir::AllocaByteUse& ld : summary.loads) {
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

  const llvm::DataLayout& dl = mod.getDataLayout();
  std::vector<std::pair<llvm::CallInst*, VA>> targets;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration()) continue;
    for (llvm::BasicBlock& bb : fn) {
      for (llvm::Instruction& inst : bb) {
        auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!ci || ci->getCalledFunction() != nullptr) continue;
        llvm::Value* callee = ci->getCalledOperand();
        const unsigned ptr_bits = dl.getPointerSizeInBits(callee->getType()->getPointerAddressSpace());
        const Arch call_arch = (ptr_bits == 32) ? Arch::X86 : Arch::X86_64;
        auto opt_va = ir::extract_const_target_va(callee, dl, call_arch);
        if (!opt_va || !in_ranges(*opt_va)) continue;
        targets.emplace_back(ci, *opt_va);
      }
    }
  }

  if (targets.empty()) return 0;

  auto abi_attrs_match = [](const llvm::AttributeSet& a, const llvm::AttributeSet& b, auto kinds) -> bool {
    for (llvm::Attribute::AttrKind k : kinds) {
      if (a.hasAttribute(k) != b.hasAttribute(k)) return false;
      if (a.hasAttribute(k) && a.getAttribute(k) != b.getAttribute(k)) return false;
    }
    return true;
  };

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
    const llvm::AttributeList orig_attrs = ci->getAttributes();

    if (callee_fn) {
      if (callee_fn->getCallingConv() != ci->getCallingConv()) continue;
      llvm::FunctionType* decl_fty = callee_fn->getFunctionType();
      if (decl_fty->getReturnType() != call_fty->getReturnType()) continue;
      if (!abi_attrs_match(callee_fn->getAttributes().getRetAttrs(), orig_attrs.getRetAttrs(), ir::kAbiRetAttrs)) {
        continue;
      }
      unsigned n_decl = decl_fty->getNumParams();
      if (ci->arg_size() < n_decl) continue;
      bool types_ok = true;
      for (unsigned i = 0; i < n_decl; ++i) {
        if (ci->getArgOperand(i)->getType() != decl_fty->getParamType(i) ||
            !abi_attrs_match(callee_fn->getAttributes().getParamAttrs(i), orig_attrs.getParamAttrs(i),
                             ir::kAbiParamAttrs)) {
          types_ok = false;
          break;
        }
      }
      if (!types_ok) continue;
      if (!decl_fty->isVarArg() && ci->arg_size() != n_decl) continue;
      unsigned n_copy = ci->arg_size();
      for (unsigned i = 0; i < n_copy; ++i) {
        call_args.push_back(ci->getArgOperand(i));
      }
    } else {
      callee_fn = llvm::Function::Create(call_fty, llvm::GlobalValue::ExternalLinkage, sub_name, &mod);
      callee_fn->setCallingConv(ci->getCallingConv());
      llvm::AttrBuilder ret_ab(ctx);
      for (llvm::Attribute::AttrKind k : ir::kAbiRetAttrs) {
        if (orig_attrs.getRetAttrs().hasAttribute(k)) {
          ret_ab.addAttribute(orig_attrs.getRetAttrs().getAttribute(k));
        }
      }
      if (ret_ab.hasAttributes()) callee_fn->addRetAttrs(ret_ab);
      for (unsigned i = 0; i < ci->arg_size(); ++i) {
        call_args.push_back(ci->getArgOperand(i));
        llvm::AttrBuilder param_ab(ctx);
        for (llvm::Attribute::AttrKind k : ir::kAbiParamAttrs) {
          if (orig_attrs.getParamAttrs(i).hasAttribute(k)) {
            param_ab.addAttribute(orig_attrs.getParamAttrs(i).getAttribute(k));
          }
        }
        if (param_ab.hasAttributes()) callee_fn->addParamAttrs(i, param_ab);
      }
    }

    llvm::SmallVector<llvm::OperandBundleDef, 2> bundles;
    ci->getOperandBundlesAsDefs(bundles);
    llvm::IRBuilder<> B(ci);
    llvm::CallInst* new_ci = B.CreateCall(callee_fn->getFunctionType(), callee_fn, call_args, bundles);
    new_ci->setCallingConv(ci->getCallingConv());
    llvm::AttributeList new_attrs;
    if (orig_attrs.getFnAttrs().hasAttributes()) {
      new_attrs = new_attrs.addFnAttributes(ctx, llvm::AttrBuilder(ctx, orig_attrs.getFnAttrs()));
    }
    if (orig_attrs.getRetAttrs().hasAttributes()) {
      new_attrs = new_attrs.addRetAttributes(ctx, llvm::AttrBuilder(ctx, orig_attrs.getRetAttrs()));
    }
    for (unsigned i = 0; i < call_args.size(); ++i) {
      if (orig_attrs.getParamAttrs(i).hasAttributes()) {
        new_attrs = new_attrs.addParamAttributes(ctx, i, llvm::AttrBuilder(ctx, orig_attrs.getParamAttrs(i)));
      }
    }
    new_ci->setAttributes(new_attrs);
    new_ci->setTailCallKind(ci->getTailCallKind());
    new_ci->copyMetadata(*ci);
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

uint32_t strip_dead_timing(llvm::Module& mod) {
  auto is_timing_or_cpuid = [](llvm::Function* callee) -> bool {
    if (!callee) return false;
    const auto k = intrinsics::classify(callee->getName());
    return k == intrinsics::Kind::X86Rdtsc || k == intrinsics::Kind::X86Rdtscp || k == intrinsics::Kind::X86Cpuid;
  };

  uint32_t erased = 0;
  std::vector<llvm::Function*> touched_decls;
  llvm::DenseSet<llvm::Function*> seen_decls;

  for (llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;
    for (llvm::BasicBlock& BB : F) {
      std::vector<llvm::CallInst*> dead_calls;
      for (llvm::Instruction& I : BB) {
        auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!ci) continue;
        llvm::Function* callee = ci->getCalledFunction();
        if (!is_timing_or_cpuid(callee)) continue;

        bool all_uses_dead = true;
        for (llvm::User* u : ci->users()) {
          auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(u);
          if (!ev || !ev->use_empty()) {
            all_uses_dead = false;
            break;
          }
        }
        if (all_uses_dead) {
          dead_calls.push_back(ci);
          if (seen_decls.insert(callee).second) {
            touched_decls.push_back(callee);
          }
        }
      }

      for (llvm::CallInst* ci : dead_calls) {
        llvm::SmallVector<llvm::Instruction*, 4> dead_extracts;
        for (llvm::User* u : ci->users()) {
          if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(u)) {
            dead_extracts.push_back(ev);
          }
        }
        for (llvm::Instruction* ev : dead_extracts) {
          ev->eraseFromParent();
        }
        ci->eraseFromParent();
        ++erased;
      }
    }
  }

  for (llvm::Function* decl : touched_decls) {
    if (decl->isDeclaration() && decl->use_empty()) {
      decl->eraseFromParent();
    }
  }
  return erased;
}

uint32_t strip_site_bundles(llvm::Module& mod) {
  std::vector<llvm::CallInst*> to_strip;
  for (llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;
    for (llvm::BasicBlock& BB : F) {
      for (llvm::Instruction& I : BB) {
        auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!ci || !ci->hasOperandBundles()) continue;
        if (ci->getOperandBundle(intrinsics::kBundleSiteRet).has_value() ||
            ci->getOperandBundle(intrinsics::kBundleSiteRsp).has_value() ||
            ci->getOperandBundle(intrinsics::kBundleSiteRegs).has_value() ||
            ci->getOperandBundle(intrinsics::kBundleSiteMem).has_value()) {
          to_strip.push_back(ci);
        }
      }
    }
  }
  if (to_strip.empty()) return 0;

  for (llvm::CallInst* old_ci : to_strip) {
    llvm::SmallVector<llvm::Value*, 8> args(old_ci->args());
    llvm::SmallVector<llvm::OperandBundleDef, 2> kept_bundles;
    for (unsigned bi = 0; bi < old_ci->getNumOperandBundles(); ++bi) {
      auto bu = old_ci->getOperandBundleAt(bi);
      llvm::StringRef tag = bu.getTagName();
      if (tag == intrinsics::kBundleSiteRet || tag == intrinsics::kBundleSiteRsp ||
          tag == intrinsics::kBundleSiteRegs || tag == intrinsics::kBundleSiteMem) {
        continue;
      }
      kept_bundles.emplace_back(bu);
    }
    llvm::IRBuilder<> B(old_ci);
    llvm::CallInst* new_ci = B.CreateCall(old_ci->getFunctionType(), old_ci->getCalledOperand(), args, kept_bundles);
    new_ci->setCallingConv(old_ci->getCallingConv());
    new_ci->setAttributes(old_ci->getAttributes());
    new_ci->setTailCallKind(old_ci->getTailCallKind());
    new_ci->copyMetadata(*old_ci);
    if (!old_ci->getType()->isVoidTy()) {
      new_ci->takeName(old_ci);
      old_ci->replaceAllUsesWith(new_ci);
    }
    old_ci->eraseFromParent();
  }
  return static_cast<uint32_t>(to_strip.size());
}

namespace {

std::string format_apint_lower_hex(const llvm::APInt& ap) {
  if (ap.getActiveBits() <= 64) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llx", static_cast<unsigned long long>(ap.getZExtValue()));
    return std::string(buf);
  }
  llvm::SmallString<32> s;
  ap.toStringUnsigned(s, 16);
  std::string out(s.begin(), s.end());
  for (char& ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

std::string format_apint_decimal(const llvm::APInt& ap) {
  if (ap.getActiveBits() <= 64) {
    return std::to_string(ap.getZExtValue());
  }
  llvm::SmallString<32> s;
  ap.toStringUnsigned(s, 10);
  return std::string(s.begin(), s.end());
}

llvm::Function* get_or_create_preview_stub_fn(llvm::Module& mod, const std::string& base_name, llvm::FunctionType* fty,
                                              llvm::CallingConv::ID expected_cc = llvm::CallingConv::C) {
  const unsigned prog_as = mod.getDataLayout().getProgramAddressSpace();
  std::string cand = base_name;
  for (uint32_t suffix = 2;; ++suffix) {
    llvm::GlobalValue* existing = mod.getNamedValue(cand);
    if (!existing) {
      auto* fn = llvm::Function::Create(fty, llvm::GlobalValue::ExternalLinkage, prog_as, cand, &mod);
      if (expected_cc != llvm::CallingConv::C) {
        fn->setCallingConv(expected_cc);
      }
      fn->setDSOLocal(true);
      return fn;
    }
    if (auto* fn = llvm::dyn_cast<llvm::Function>(existing);
        fn && fn->isDeclaration() && fn->hasExternalLinkage() && fn->hasDefaultVisibility() &&
        !fn->hasDLLImportStorageClass() && fn->getFunctionType() == fty && fn->getCallingConv() == expected_cc &&
        fn->getAddressSpace() == prog_as && fn->getAttributes().isEmpty()) {
      fn->setDSOLocal(true);
      return fn;
    }
    cand = base_name + "_" + std::to_string(suffix);
  }
}

bool is_zeroable_clobber_type(const llvm::Type* ty) {
  if (!ty) return false;
  return ty->isIntOrIntVectorTy() || ty->isFPOrFPVectorTy() || ty->isPtrOrPtrVectorTy();
}

llvm::Function* called_function_any_sig(llvm::CallInst* ci) {
  if (!ci) return nullptr;
  llvm::Value* callee = ci->getCalledOperand();
  if (!callee) return nullptr;
  return llvm::dyn_cast<llvm::Function>(callee->stripPointerCasts());
}

}  // namespace

uint32_t stub_open_sites_for_preview(llvm::Module& mod, bool zero_clobber_regs, bool* out_cfg_changed) {
  if (out_cfg_changed) *out_cfg_changed = false;

  struct OpenSite {
    llvm::BasicBlock* bb = nullptr;
    llvm::CallInst* ci = nullptr;
    bool is_unexplored = false;
  };

  std::vector<OpenSite> sites;
  for (llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;
    for (llvm::BasicBlock& BB : F) {
      for (llvm::Instruction& I : BB) {
        auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!ci) continue;
        llvm::Function* callee = called_function_any_sig(ci);
        if (!callee) continue;
        const intrinsics::Kind kind = intrinsics::classify(callee->getName());
        if (kind == intrinsics::Kind::JumpIndirect) {
          if (ci->arg_size() < 1) continue;
          llvm::Type* tgt_ty = ci->getArgOperand(0)->getType();
          if (!llvm::FunctionType::isValidArgumentType(tgt_ty) || tgt_ty->isLabelTy() || tgt_ty->isMetadataTy() ||
              tgt_ty->isTokenTy() || !tgt_ty->isSized()) {
            continue;
          }
          sites.push_back(OpenSite{&BB, ci, /*is_unexplored=*/false});
          break;
        }
        if (kind == intrinsics::Kind::Unexplored) {
          sites.push_back(OpenSite{&BB, ci, /*is_unexplored=*/true});
          break;
        }
      }
    }
  }

  uint32_t stubbed_count = 0;
  uint32_t fallback_sid = 0;
  uint32_t unexplored_idx = 0;
  bool cfg_changed = false;
  llvm::DenseSet<llvm::Function*> touched_decls;

  for (const OpenSite& site : sites) {
    llvm::BasicBlock* BB = site.bb;
    llvm::CallInst* ci = site.ci;
    llvm::Function* F = BB->getParent();
    llvm::Function* orig_callee = called_function_any_sig(ci);
    if (orig_callee) touched_decls.insert(orig_callee);

    llvm::MDNode* va_md = ci->getMetadata(intrinsics::kMdVa);

    std::string base_name;
    if (site.is_unexplored) {
      base_name = intrinsics::kSymUnexploredPrefix.str() + std::to_string(unexplored_idx++);
    } else {
      std::string va_hex = "dyn";
      if (ci->arg_size() >= 2) {
        if (auto* va_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(1))) {
          va_hex = format_apint_lower_hex(va_ci->getValue());
        }
      }
      std::string sid_str;
      if (ci->arg_size() >= 3) {
        if (auto* sid_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(2))) {
          sid_str = format_apint_decimal(sid_ci->getValue());
        } else {
          sid_str = std::to_string(fallback_sid++);
        }
      } else {
        sid_str = std::to_string(fallback_sid++);
      }
      base_name = intrinsics::kSymOpenSitePrefix.str() + sid_str + "_" + va_hex;
    }

    if (llvm::Instruction* term = llvm_compat::get_terminator_or_null(BB)) {
      llvm::SmallVector<llvm::BasicBlock*, 4> succs;
      succs.reserve(term->getNumSuccessors());
      for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
        succs.push_back(term->getSuccessor(s));
      }
      for (llvm::BasicBlock* succ : succs) {
        succ->removePredecessor(BB, /*KeepOneInputPHIs=*/true);
      }
      llvm::DenseSet<llvm::BasicBlock*> unique_succs;
      for (llvm::BasicBlock* succ : succs) {
        if (!unique_succs.insert(succ).second) continue;
        for (auto it = succ->begin(); it != succ->end();) {
          auto* phi = llvm::dyn_cast<llvm::PHINode>(&*it);
          if (!phi) break;
          ++it;
          if (phi->getNumIncomingValues() == 0) {
            phi->replaceAllUsesWith(llvm::PoisonValue::get(phi->getType()));
            phi->eraseFromParent();
          }
        }
      }
    }

    // Erase instructions strictly after `ci` first so any unreachable-block def-after-use operand of
    // `ci` is RAUW'd with PoisonValue before we read `tgt` and erase `ci`.
    while (!BB->empty() && &BB->back() != ci) {
      llvm::Instruction* last = &BB->back();
      if (auto* dead_ci = llvm::dyn_cast<llvm::CallInst>(last)) {
        if (llvm::Function* dead_callee = called_function_any_sig(dead_ci)) {
          const auto dk = intrinsics::classify(dead_callee->getName());
          if (dk == intrinsics::Kind::JumpIndirect || dk == intrinsics::Kind::Unexplored ||
              dk == intrinsics::Kind::ClobberReg) {
            touched_decls.insert(dead_callee);
          }
        }
      }
      if (!last->use_empty()) {
        last->replaceAllUsesWith(llvm::PoisonValue::get(last->getType()));
      }
      last->eraseFromParent();
    }

    llvm::Value* tgt = nullptr;
    if (!site.is_unexplored) {
      tgt = ci->getArgOperand(0);
      if (tgt == ci) {
        tgt = llvm::PoisonValue::get(tgt->getType());
      }
    }
    llvm::FunctionType* stub_fty = site.is_unexplored
                                       ? llvm::FunctionType::get(F->getReturnType(), {}, false)
                                       : llvm::FunctionType::get(F->getReturnType(), {tgt->getType()}, false);
    const llvm::CallingConv::ID stub_cc = (F->getCallingConv() == llvm::CallingConv::X86_VectorCall)
                                              ? llvm::CallingConv::X86_VectorCall
                                              : llvm::CallingConv::C;
    llvm::Function* stub_fn = get_or_create_preview_stub_fn(mod, base_name, stub_fty, stub_cc);

    if (!ci->use_empty()) {
      ci->replaceAllUsesWith(llvm::PoisonValue::get(ci->getType()));
    }
    ci->eraseFromParent();

    llvm::IRBuilder<> B(BB);
    llvm::CallInst* stub_call = site.is_unexplored ? B.CreateCall(stub_fn) : B.CreateCall(stub_fn, {tgt});
    if (stub_cc != llvm::CallingConv::C) {
      stub_call->setCallingConv(stub_cc);
    }
    if (va_md) {
      stub_call->setMetadata(intrinsics::kMdVa, va_md);
    }
    if (F->getReturnType()->isVoidTy()) {
      B.CreateRetVoid();
    } else {
      B.CreateRet(stub_call);
    }

    ++stubbed_count;
    cfg_changed = true;
  }

  if (zero_clobber_regs) {
    std::vector<llvm::CallInst*> clobber_calls;
    for (llvm::Function& F : mod) {
      if (F.isDeclaration()) continue;
      for (llvm::BasicBlock& BB : F) {
        for (llvm::Instruction& I : BB) {
          auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
          if (!ci) continue;
          llvm::Function* callee = called_function_any_sig(ci);
          if (!callee) continue;
          if (intrinsics::classify(callee->getName()) != intrinsics::Kind::ClobberReg) continue;
          if (!is_zeroable_clobber_type(ci->getType())) continue;
          clobber_calls.push_back(ci);
          touched_decls.insert(callee);
        }
      }
    }

    for (llvm::CallInst* ci : clobber_calls) {
      ci->replaceAllUsesWith(llvm::Constant::getNullValue(ci->getType()));
      ci->eraseFromParent();
      ++stubbed_count;
    }
  }

  for (llvm::Function* decl : touched_decls) {
    if (decl->isDeclaration()) {
      decl->removeDeadConstantUsers();
      if (decl->use_empty()) {
        decl->eraseFromParent();
      }
    }
  }

  if (stubbed_count > 0 && mod.getNamedMetadata(intrinsics::kMdPreviewStubbed) == nullptr) {
    llvm::LLVMContext& ctx = mod.getContext();
    auto* nmd = mod.getOrInsertNamedMetadata(intrinsics::kMdPreviewStubbed);
    nmd->addOperand(llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, "preview_only")}));
  }

  if (out_cfg_changed) *out_cfg_changed = cfg_changed;
  return stubbed_count;
}

}  // namespace karyo::passes
