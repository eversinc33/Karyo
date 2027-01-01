#include "lifter_internal.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/Verifier.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace karyo {

std::vector<uint8_t> LiftedModule::emit_coff_object(bool allow_preview, const OverlayMap* embed_const_overlay) const {
  auto count_live_refs = [](const llvm::GlobalValue& gv) -> size_t {
    size_t live = 0;
    llvm::SmallVector<const llvm::User*, 16> work(gv.users().begin(), gv.users().end());
    llvm::SmallPtrSet<const llvm::User*, 16> visited;
    while (!work.empty()) {
      const llvm::User* U = work.pop_back_val();
      if (!visited.insert(U).second) continue;
      if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(U)) {
        if (const llvm::Function* parent_fn = inst->getFunction(); parent_fn && !parent_fn->isDeclaration()) {
          ++live;
        }
        continue;
      }
      if (llvm::isa<llvm::GlobalVariable>(U)) {
        ++live;
        continue;
      }
      if (llvm::isa<llvm::Constant>(U)) {
        for (const llvm::User* sub : U->users()) {
          work.push_back(sub);
        }
      }
    }
    return live;
  };

  auto reject_forbidden_intrinsics = [&](const llvm::Module& m) {
    for (const llvm::GlobalValue& GV : m.global_values()) {
      llvm::StringRef raw_name = GV.getName();
      llvm::StringRef fname = (!raw_name.empty() && raw_name.front() == '\x01') ? raw_name.drop_front(1) : raw_name;
      const bool is_forbidden = intrinsics::is_forbidden_in_coff(fname);
      const bool is_preview_stub = !allow_preview && (fname.starts_with(intrinsics::kSymOpenSitePrefix) ||
                                                      fname.starts_with(intrinsics::kSymUnexploredPrefix));
      if (!is_forbidden && !is_preview_stub) continue;
      const size_t live_refs = count_live_refs(GV);
      if (live_refs > 0) {
        if (is_preview_stub) {
          throw std::runtime_error(
              "LiftedModule::emit_coff_object: refusing to emit production COFF referencing "
              "preview stub `@" +
              fname.str() + "` (pass allow_preview=true for decompiler preview only)");
        }
        throw std::runtime_error("LiftedModule::emit_coff_object: refusing to compile incomplete IR containing " +
                                 std::to_string(live_refs) + " live `@" + fname.str() + "` call(s)");
      }
    }
  };

  if (!allow_preview && mod_->getNamedMetadata(intrinsics::kMdPreviewStubbed) != nullptr) {
    throw std::runtime_error(
        "LiftedModule::emit_coff_object: refusing to emit production COFF from preview-stubbed IR "
        "(pass allow_preview=true for decompiler preview only)");
  }
  if (!allow_preview && mod_->getNamedMetadata(intrinsics::kMdTraceSlice) != nullptr) {
    throw std::runtime_error(
        "LiftedModule::emit_coff_object: refusing to emit production COFF from single-trace symbolic slice IR (!" +
        intrinsics::kMdTraceSlice.str() + "; pass allow_preview=true for decompiler preview only)");
  }

  // Refuse to compile incomplete IR containing live intrinsics forbidden in COFF codegen,
  // or calls to kept internal callees whose custom register ABI cannot be marshaled.
  if (!allow_preview) {
    reject_forbidden_intrinsics(*mod_);
    const unsigned custom_abi_md = mod_->getContext().getMDKindID(intrinsics::kMdCustomAbiCall);
    for (const llvm::Function& F : *mod_) {
      if (F.isDeclaration()) continue;
      for (const llvm::BasicBlock& BB : F) {
        for (const llvm::Instruction& I : BB) {
          const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I);
          if (!cb) continue;
          const llvm::MDNode* md = cb->getMetadata(custom_abi_md);
          if (!md) continue;
          std::string regs;
          for (unsigned i = 0; i < md->getNumOperands(); ++i) {
            if (const auto* ms = llvm::dyn_cast<llvm::MDString>(md->getOperand(i))) {
              if (!regs.empty()) regs += ", ";
              regs += ms->getString().str();
            }
          }
          std::string callee = cb->getCalledFunction() ? cb->getCalledFunction()->getName().str() : "<indirect>";
          throw std::runtime_error("LiftedModule::emit_coff_object: refusing to compile IR with external call to `@" +
                                   callee + "` reading non-ABI input register(s) [" + regs +
                                   "] (inline the callee or pass allow_preview=true for preview only)");
        }
      }
    }
  }

  lifter_detail::init_llvm_x86_once();

  std::string triple_str = lifter_detail::windows_triple(arch_);
  std::string err;
#if LLVM_VERSION_MAJOR >= 21
  llvm::Triple triple(triple_str);
  const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple, err);
#else
  const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple_str, err);
#endif
  if (!target) {
    throw std::runtime_error("LLVM TargetRegistry lookup failed for " + triple_str + ": " + err);
  }

  llvm::TargetOptions opt;
  auto rm = std::optional<llvm::Reloc::Model>(llvm::Reloc::PIC_);
  // Enable SSE2 on 32-bit x86 so IEEE-754 float/double IR lowers to SSE/SSE2 instructions
  // (`cvtsi2ss`, `ucomiss`, etc.) rather than 80-bit x87 extended precision (`fild`/`fucompp`).
  const std::string features = (arch_ == Arch::X86) ? "+sse2" : "";
#if LLVM_VERSION_MAJOR >= 21
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(triple, "generic", features, opt, rm));
#else
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(triple_str, "generic", features, opt, rm));
#endif
  if (!tm) {
    throw std::runtime_error("Failed to create LLVM TargetMachine for " + triple_str);
  }

  // Clone module so codegen passes & addrspace legalization don't mutate the lifted IR
  auto cloned = llvm::CloneModule(*mod_);
  cloned->setDataLayout(tm->createDataLayout());
#if LLVM_VERSION_MAJOR >= 21
  cloned->setTargetTriple(triple);
#else
  cloned->setTargetTriple(triple_str);
#endif

  if (allow_preview) {
    passes::strip_site_bundles(*cloned);
    passes::stub_open_sites_for_preview(*cloned, /*zero_clobber_regs=*/true);
    reject_forbidden_intrinsics(*cloned);
    std::string verify_err;
    llvm::raw_string_ostream verify_os(verify_err);
    if (llvm::verifyModule(*cloned, &verify_os)) {
      verify_os.flush();
      throw std::runtime_error("LiftedModule::emit_coff_object: preview-stubbed IR failed verification: " + verify_err);
    }
  }

  // Localize any surviving synthetic concolic stack addresses recorded in `!karyo.local_frame`
  // before lowering target `addrspace(1)` accesses to native COFF codegen.
  passes::localize_stack_frame(*cloned, arch_);
  if (!allow_preview) {
    passes::strip_site_bundles(*cloned);
  }

  // Drop surviving memory-barrier intrinsics on the codegen clone
  // so COFF output never emits external calls to a runtime stub.
  llvm::SmallVector<llvm::Function*, 4> strip_fns;
  for (llvm::Function& F : *cloned) {
    if (intrinsics::coff_policy(intrinsics::classify(F.getName())) == intrinsics::CoffPolicy::StripAtCodegen) {
      strip_fns.push_back(&F);
    }
  }
  for (llvm::Function* strip_fn : strip_fns) {
    llvm::SmallVector<llvm::Instruction*, 16> to_erase;
    for (llvm::User* U : strip_fn->users()) {
      if (auto* cb = llvm::dyn_cast<llvm::CallBase>(U)) {
        if (cb->getType()->isVoidTy()) {
          to_erase.push_back(cb);
        }
      }
    }
    for (llvm::Instruction* inst : to_erase) {
      inst->eraseFromParent();
    }
    if (strip_fn->use_empty()) {
      strip_fn->eraseFromParent();
    }
  }

  // Lower addrspace(1) loads/stores/atomics/mem-intrinsics to addrspace(0) for native X86 COFF codegen.
  // Target expressions rooted at image-neighborhood VAs are lowered to DSO-local symbolic
  // `__karyo_va_<hex>` globals (plus non-inbounds GEPs for offsets) so LLVM emits real COFF
  // relocations (RIP-relative REL32 on x64, DIR32 + HIGHLOW on x86) without disassembly heuristics.
  llvm::LLVMContext& c = cloned->getContext();
  const unsigned ptr_bits = arch_ptr_size(arch_) * 8u;
  auto* ptr0 = llvm::PointerType::get(c, 0);
  auto* i8_ty = llvm::Type::getInt8Ty(c);

  struct TargetPtrSymbolizer {
    llvm::Module& mod;
    VA image_base;
    VA image_end;
    VA entry_va;
    unsigned ptr_bits;
    llvm::PointerType* ptr0;
    llvm::Type* i8_ty;
    llvm::DenseMap<llvm::PHINode*, llvm::Value*> completed_phis{};
    llvm::DenseMap<llvm::PHINode*, llvm::PHINode*> active_phis{};
    std::vector<llvm::Instruction*> created_insts{};
    std::vector<std::pair<VA, llvm::GlobalVariable*>> created_va_globals{};

    llvm::Value* track(llvm::Value* v) {
      if (auto* inst = llvm::dyn_cast_or_null<llvm::Instruction>(v)) {
        created_insts.push_back(inst);
      }
      return v;
    }

    void rollback_created(size_t checkpoint) {
      while (created_insts.size() > checkpoint) {
        llvm::Instruction* inst = created_insts.back();
        created_insts.pop_back();
        if (!inst->use_empty()) {
          inst->replaceAllUsesWith(llvm::PoisonValue::get(inst->getType()));
        }
        inst->eraseFromParent();
      }
    }

    bool is_strict_image_va(VA va) const { return image_end > image_base && va >= image_base && va < image_end; }

    bool is_direct_image_va(VA va) const {
      if (image_end > image_base) return va >= image_base && va < image_end;
      if (entry_va == 0) return false;
      constexpr uint64_t kFallbackRadius = 1ULL << 28;
      const uint64_t diff = (va >= entry_va) ? (va - entry_va) : (entry_va - va);
      return va >= 0x10000ULL && diff < kFallbackRadius;
    }

    llvm::Value* get_or_create_va_global(VA va) {
      std::ostringstream ss;
      ss << intrinsics::kSymVaPrefix.data() << std::hex << va;
      std::string sym = ss.str();
      if (auto* existing = mod.getNamedValue(sym)) {
        if (auto* gv = llvm::dyn_cast<llvm::GlobalValue>(existing)) {
          gv->setDSOLocal(true);
        }
        return existing;
      }
      auto* gv = new llvm::GlobalVariable(mod, i8_ty, /*isConstant=*/false, llvm::GlobalValue::ExternalLinkage,
                                          /*Initializer=*/nullptr, sym);
      gv->setDSOLocal(true);
      created_va_globals.emplace_back(va, gv);
      return gv;
    }

    llvm::Value* symbolize_phi(llvm::PHINode* phi, bool as_target_ptr, bool allow_fallback_direct, unsigned depth,
                               bool& hit_real_root) {
      if (auto it = completed_phis.find(phi); it != completed_phis.end()) {
        if (it->second) hit_real_root = true;
        return it->second;
      }
      if (auto it = active_phis.find(phi); it != active_phis.end()) {
        return it->second;
      }
      if (depth > 8 || phi->getNumIncomingValues() == 0) return nullptr;

      const size_t ckpt = created_insts.size();
      auto* new_phi = llvm::PHINode::Create(ptr0, phi->getNumIncomingValues(), phi->getName() + ".sym", phi);
      track(new_phi);
      active_phis[phi] = new_phi;

      llvm::SmallVector<llvm::Value*, 4> sym_arms;
      sym_arms.reserve(phi->getNumIncomingValues());
      bool any_real_root = false;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        llvm::Value* iv = phi->getIncomingValue(i);
        llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
        llvm::IRBuilder<> predB(inc_bb->getTerminator());
        bool arm_root = false;
        llvm::Value* sv = as_target_ptr ? symbolize_target_ptr(predB, iv, allow_fallback_direct, depth + 1, arm_root)
                                        : symbolize_addr_expr(predB, iv, allow_fallback_direct, depth + 1, arm_root);
        if (arm_root) any_real_root = true;
        sym_arms.push_back(sv);
      }

      active_phis.erase(phi);
      if (!any_real_root) {
        rollback_created(ckpt);
        if (active_phis.empty()) {
          completed_phis[phi] = nullptr;
        }
        return nullptr;
      }

      completed_phis[phi] = new_phi;
      hit_real_root = true;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        llvm::Value* arm = sym_arms[i];
        if (!arm) {
          llvm::IRBuilder<> predB(phi->getIncomingBlock(i)->getTerminator());
          arm = as_target_ptr ? lower_target_ptr(predB, phi->getIncomingValue(i))
                              : predB.CreateIntToPtr(phi->getIncomingValue(i), ptr0);
        }
        new_phi->addIncoming(arm, phi->getIncomingBlock(i));
      }
      return new_phi;
    }

    llvm::Value* symbolize_addr_expr(llvm::IRBuilder<>& B, llvm::Value* addr, bool allow_fallback_direct,
                                     unsigned depth, bool& hit_real_root) {
      if (!addr || depth > 8) return nullptr;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(addr)) {
        if (ci->getBitWidth() > 64) return nullptr;
        VA va = ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
        const bool ok = allow_fallback_direct ? is_direct_image_va(va) : is_strict_image_va(va);
        if (!ok) return nullptr;
        hit_real_root = true;
        return get_or_create_va_global(va);
      }
      if (!addr->getType()->isIntegerTy(ptr_bits)) return nullptr;

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(addr)) {
        const auto opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Or) {
          if (opc == llvm::Instruction::Or) {
            auto* pdi = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
            if (!pdi || !pdi->isDisjoint()) return nullptr;
          }
          llvm::Value* lhs = bo->getOperand(0);
          llvm::Value* rhs = bo->getOperand(1);
          if (auto* rhs_ci = llvm::dyn_cast<llvm::ConstantInt>(rhs); rhs_ci && rhs_ci->getBitWidth() <= 64) {
            VA va = rhs_ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
            if (is_strict_image_va(va)) {
              hit_real_root = true;
              return track(B.CreateGEP(i8_ty, get_or_create_va_global(va), lhs));
            }
          }
          if (auto* lhs_ci = llvm::dyn_cast<llvm::ConstantInt>(lhs); lhs_ci && lhs_ci->getBitWidth() <= 64) {
            VA va = lhs_ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
            if (is_strict_image_va(va)) {
              hit_real_root = true;
              return track(B.CreateGEP(i8_ty, get_or_create_va_global(va), rhs));
            }
          }
          if (llvm::Value* base = symbolize_addr_expr(B, lhs, false, depth + 1, hit_real_root)) {
            return track(B.CreateGEP(i8_ty, base, rhs));
          }
          if (llvm::Value* base = symbolize_addr_expr(B, rhs, false, depth + 1, hit_real_root)) {
            return track(B.CreateGEP(i8_ty, base, lhs));
          }
          return nullptr;
        }
        if (opc == llvm::Instruction::Sub) {
          llvm::Value* lhs = bo->getOperand(0);
          llvm::Value* rhs = bo->getOperand(1);
          if (auto* lhs_ci = llvm::dyn_cast<llvm::ConstantInt>(lhs); lhs_ci && lhs_ci->getBitWidth() <= 64) {
            VA va = lhs_ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
            if (is_strict_image_va(va)) {
              hit_real_root = true;
              return track(B.CreateGEP(i8_ty, get_or_create_va_global(va), track(B.CreateNeg(rhs))));
            }
          }
          if (llvm::Value* base = symbolize_addr_expr(B, lhs, false, depth + 1, hit_real_root)) {
            return track(B.CreateGEP(i8_ty, base, track(B.CreateNeg(rhs))));
          }
          return nullptr;
        }
        return nullptr;
      }

      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(addr); sel && !sel->getType()->isVectorTy()) {
        bool t_root = false;
        bool f_root = false;
        llvm::Value* t_sym = symbolize_addr_expr(B, sel->getTrueValue(), allow_fallback_direct, depth + 1, t_root);
        llvm::Value* f_sym = symbolize_addr_expr(B, sel->getFalseValue(), allow_fallback_direct, depth + 1, f_root);
        if (!t_sym && !f_sym) return nullptr;
        hit_real_root |= (t_root || f_root);
        llvm::Value* pt = t_sym ? t_sym : track(B.CreateIntToPtr(sel->getTrueValue(), ptr0));
        llvm::Value* pf = f_sym ? f_sym : track(B.CreateIntToPtr(sel->getFalseValue(), ptr0));
        return track(B.CreateSelect(sel->getCondition(), pt, pf));
      }

      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(addr)) {
        return symbolize_phi(phi, /*as_target_ptr=*/false, allow_fallback_direct, depth, hit_real_root);
      }

      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(addr)) {
        if (pti->getPointerAddressSpace() == kTargetAS) {
          return symbolize_target_ptr(B, pti->getPointerOperand(), allow_fallback_direct, depth + 1, hit_real_root);
        }
      } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(addr);
                 ce && ce->getOpcode() == llvm::Instruction::PtrToInt) {
        llvm::Value* src = ce->getOperand(0);
        if (src->getType()->getPointerAddressSpace() == kTargetAS) {
          return symbolize_target_ptr(B, src, allow_fallback_direct, depth + 1, hit_real_root);
        }
      }
      return nullptr;
    }

    llvm::Value* symbolize_target_ptr(llvm::IRBuilder<>& B, llvm::Value* p, bool allow_fallback_direct, unsigned depth,
                                      bool& hit_real_root) {
      if (!p || depth > 8 || !p->getType()->isPointerTy() || p->getType()->getPointerAddressSpace() != kTargetAS) {
        return nullptr;
      }
      if (llvm::Value* iv = ir::unwrap_inttoptr_operand(p)) {
        return symbolize_addr_expr(B, iv, allow_fallback_direct, depth + 1, hit_real_root);
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(p)) {
        if (llvm::Value* base =
                symbolize_target_ptr(B, gep->getPointerOperand(), allow_fallback_direct, depth + 1, hit_real_root)) {
          llvm::SmallVector<llvm::Value*, 4> idxs(gep->idx_begin(), gep->idx_end());
          return track(B.CreateGEP(gep->getSourceElementType(), base, idxs));
        }
        return nullptr;
      }
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(p)) {
        bool t_root = false;
        bool f_root = false;
        llvm::Value* t_sym = symbolize_target_ptr(B, sel->getTrueValue(), allow_fallback_direct, depth + 1, t_root);
        llvm::Value* f_sym = symbolize_target_ptr(B, sel->getFalseValue(), allow_fallback_direct, depth + 1, f_root);
        if (!t_sym && !f_sym) return nullptr;
        hit_real_root |= (t_root || f_root);
        llvm::Value* pt = t_sym ? t_sym : lower_target_ptr(B, sel->getTrueValue());
        llvm::Value* pf = f_sym ? f_sym : lower_target_ptr(B, sel->getFalseValue());
        return track(B.CreateSelect(sel->getCondition(), pt, pf));
      }
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(p)) {
        return symbolize_phi(phi, /*as_target_ptr=*/true, allow_fallback_direct, depth, hit_real_root);
      }
      if (auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(p)) {
        if (bc->getSrcTy()->getPointerAddressSpace() == kTargetAS) {
          return symbolize_target_ptr(B, bc->getOperand(0), allow_fallback_direct, depth + 1, hit_real_root);
        }
      }
      if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastInst>(p); asc && asc->getSrcAddressSpace() == kTargetAS) {
        return symbolize_target_ptr(B, asc->getOperand(0), allow_fallback_direct, depth + 1, hit_real_root);
      }
      return nullptr;
    }

    llvm::Value* lower_target_ptr(llvm::IRBuilder<>& B, llvm::Value* p) {
      if (p->getType()->getPointerAddressSpace() != kTargetAS) return p;
      bool dummy_root = false;
      if (llvm::Value* sym_p = symbolize_target_ptr(B, p, /*allow_fallback_direct=*/true, 0, dummy_root)) {
        return sym_p;
      }
      if (llvm::Value* iv = ir::unwrap_inttoptr_operand(p)) {
        return track(B.CreateIntToPtr(iv, ptr0));
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(p)) {
        llvm::Value* base = lower_target_ptr(B, gep->getPointerOperand());
        llvm::SmallVector<llvm::Value*, 4> idxs(gep->idx_begin(), gep->idx_end());
        return track(B.CreateGEP(gep->getSourceElementType(), base, idxs));
      }
      return track(B.CreateAddrSpaceCast(p, ptr0));
    }
  } symbolizer{*cloned, image_base_, image_end_, entry_va_, ptr_bits, ptr0, i8_ty};

  for (auto& F : *cloned) {
    if (F.isDeclaration()) continue;
    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(li);
            llvm::Value* p = symbolizer.lower_target_ptr(B, li->getPointerOperand());
            auto* new_li = B.CreateAlignedLoad(li->getType(), p, li->getAlign(), li->isVolatile());
            if (li->isAtomic()) new_li->setAtomic(li->getOrdering(), li->getSyncScopeID());
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(si);
            llvm::Value* p = symbolizer.lower_target_ptr(B, si->getPointerOperand());
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), p, si->getAlign(), si->isVolatile());
            if (si->isAtomic()) new_si->setAtomic(si->getOrdering(), si->getSyncScopeID());
            to_erase.push_back(si);
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          const uint64_t val_bytes = cloned->getDataLayout().getTypeStoreSize(rmw->getValOperand()->getType());
          llvm::Align eff_align = rmw->getAlign();
          if (val_bytes == 2 || val_bytes == 4 || val_bytes == 8) {
            eff_align = std::max(eff_align, llvm::Align(val_bytes));
          }
          if (rmw->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(rmw);
            llvm::Value* p = symbolizer.lower_target_ptr(B, rmw->getPointerOperand());
            auto* new_rmw = B.CreateAtomicRMW(rmw->getOperation(), p, rmw->getValOperand(), eff_align,
                                              rmw->getOrdering(), rmw->getSyncScopeID());
            new_rmw->setVolatile(rmw->isVolatile());
            rmw->replaceAllUsesWith(new_rmw);
            to_erase.push_back(rmw);
          } else if (eff_align > rmw->getAlign()) {
            rmw->setAlignment(eff_align);
          }
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
          const uint64_t val_bytes = cloned->getDataLayout().getTypeStoreSize(cx->getNewValOperand()->getType());
          llvm::Align eff_align = cx->getAlign();
          if (val_bytes == 2 || val_bytes == 4 || val_bytes == 8) {
            eff_align = std::max(eff_align, llvm::Align(val_bytes));
          }
          if (cx->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(cx);
            llvm::Value* p = symbolizer.lower_target_ptr(B, cx->getPointerOperand());
            auto* new_cx =
                B.CreateAtomicCmpXchg(p, cx->getCompareOperand(), cx->getNewValOperand(), eff_align,
                                      cx->getSuccessOrdering(), cx->getFailureOrdering(), cx->getSyncScopeID());
            new_cx->setVolatile(cx->isVolatile());
            new_cx->setWeak(cx->isWeak());
            cx->replaceAllUsesWith(new_cx);
            to_erase.push_back(cx);
          } else if (eff_align > cx->getAlign()) {
            cx->setAlignment(eff_align);
          }
        } else if (auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(&I)) {
          auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(mi);
          if (mi->getDestAddressSpace() == kTargetAS || (mti && mti->getSourceAddressSpace() == kTargetAS)) {
            llvm::IRBuilder<> B(mi);
            llvm::Value* dst = symbolizer.lower_target_ptr(B, mi->getRawDest());
            if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(mi)) {
              B.CreateMemSet(dst, msi->getValue(), msi->getLength(), msi->getDestAlign(), msi->isVolatile());
              to_erase.push_back(mi);
            } else if (auto* mcpi = llvm::dyn_cast<llvm::MemCpyInst>(mi)) {
              llvm::Value* src = symbolizer.lower_target_ptr(B, mcpi->getRawSource());
              B.CreateMemCpy(dst, mcpi->getDestAlign(), src, mcpi->getSourceAlign(), mcpi->getLength(),
                             mcpi->isVolatile());
              to_erase.push_back(mi);
            } else if (auto* mmvi = llvm::dyn_cast<llvm::MemMoveInst>(mi)) {
              llvm::Value* src = symbolizer.lower_target_ptr(B, mmvi->getRawSource());
              B.CreateMemMove(dst, mmvi->getDestAlign(), src, mmvi->getSourceAlign(), mmvi->getLength(),
                              mmvi->isVolatile());
              to_erase.push_back(mi);
            }
          }
        } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (auto* cf = ci->getCalledFunction()) {
            const intrinsics::Kind ikind = intrinsics::classify(cf->getName());
            if (intrinsics::coff_policy(ikind) == intrinsics::CoffPolicy::LowerToInlineAsm) {
              if (ikind == intrinsics::Kind::X86Cpuid) {
                llvm::IRBuilder<> B(ci);
                auto* ia = llvm::InlineAsm::get(cf->getFunctionType(), "cpuid",
                                                "={ax},={bx},={cx},={dx},{ax},{cx},~{dirflag},~{fpsr},~{flags}",
                                                /*hasSideEffects=*/false);
                llvm::Value* res = B.CreateCall(ia, {ci->getArgOperand(0), ci->getArgOperand(1)});
                ci->replaceAllUsesWith(res);
                to_erase.push_back(ci);
              } else if (ikind == intrinsics::Kind::X86Rdtsc) {
                llvm::IRBuilder<> B(ci);
                auto* i32_ty = B.getInt32Ty();
                auto* st_ty = llvm::StructType::get(c, {i32_ty, i32_ty});
                auto* fn_ty = llvm::FunctionType::get(st_ty, {}, false);
                auto* ia = llvm::InlineAsm::get(fn_ty, "rdtsc", "={ax},={dx},~{dirflag},~{fpsr},~{flags}",
                                                /*hasSideEffects=*/true);
                llvm::Value* pair = B.CreateCall(ia, {});
                llvm::Value* lo = B.CreateZExt(B.CreateExtractValue(pair, 0), B.getInt64Ty());
                llvm::Value* hi = B.CreateShl(B.CreateZExt(B.CreateExtractValue(pair, 1), B.getInt64Ty()), 32);
                ci->replaceAllUsesWith(B.CreateOr(hi, lo));
                to_erase.push_back(ci);
              } else if (ikind == intrinsics::Kind::X86Rdtscp) {
                llvm::IRBuilder<> B(ci);
                auto* ia = llvm::InlineAsm::get(cf->getFunctionType(), "rdtscp",
                                                "={ax},={dx},={cx},~{dirflag},~{fpsr},~{flags}",
                                                /*hasSideEffects=*/true);
                llvm::Value* res = B.CreateCall(ia, {});
                ci->replaceAllUsesWith(res);
                to_erase.push_back(ci);
              }
            }
          }
        }
      }
    }
    for (auto* inst : to_erase)
      inst->eraseFromParent();
    // Clean up any now-dead addrspace(1) pointer chains (`inttoptr`, `gep`, `bitcast`, `addrspacecast`, `select`,
    // `phi`).
    bool erased_ptr = true;
    while (erased_ptr) {
      erased_ptr = false;
      std::vector<llvm::Instruction*> dead_ptrs;
      for (auto& BB : F) {
        for (auto& I : BB) {
          if (!I.getType()->isPointerTy() || I.getType()->getPointerAddressSpace() != kTargetAS) {
            continue;
          }
          const bool only_self_phi = [&]() {
            auto* phi = llvm::dyn_cast<llvm::PHINode>(&I);
            return phi && llvm::all_of(I.users(), [&](llvm::User* u) { return u == phi; });
          }();
          if (!I.use_empty() && !only_self_phi) continue;
          if (llvm::isa<llvm::IntToPtrInst>(&I) || llvm::isa<llvm::GetElementPtrInst>(&I) ||
              llvm::isa<llvm::BitCastInst>(&I) || llvm::isa<llvm::AddrSpaceCastInst>(&I) ||
              llvm::isa<llvm::SelectInst>(&I) || llvm::isa<llvm::PHINode>(&I)) {
            if (only_self_phi) {
              I.replaceAllUsesWith(llvm::PoisonValue::get(I.getType()));
            }
            dead_ptrs.push_back(&I);
          }
        }
      }
      if (!dead_ptrs.empty()) {
        erased_ptr = true;
        for (auto* inst : dead_ptrs)
          inst->eraseFromParent();
      }
    }
  }

  // Symbolize proven ASLR-relocatable image addresses (`!karyo.reloc_vas`) used as integer
  // values (returns, call args, stored pointers, comparisons, selects, PHIs, address arithmetic)
  // via DSO-local `ptrtoint (ptr @__karyo_va_<hex> to i<ptr_bits>)` so LLVM emits RIP-relative
  // `LEA` (x64) or `DIR32` + `HIGHLOW` base relocations (x86) instead of raw absolute immediates.
  const std::vector<VA> reloc_va_list = reloc_vas();
  llvm::DenseSet<VA> reloc_vas(reloc_va_list.begin(), reloc_va_list.end());
  if (!reloc_vas.empty()) {
    auto symbolize_reloc_val = [&](llvm::Value* v) -> llvm::Value* {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v); ci && ci->getBitWidth() == ptr_bits) {
        const VA va = ci->getZExtValue();
        if (reloc_vas.contains(va) && symbolizer.is_strict_image_va(va)) {
          auto* gv = llvm::cast<llvm::Constant>(symbolizer.get_or_create_va_global(va));
          return llvm::ConstantExpr::getPtrToInt(gv, ci->getType());
        }
      } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v);
                 ce && ce->getOpcode() == llvm::Instruction::IntToPtr && ce->getType()->isPointerTy() &&
                 ce->getType()->getPointerAddressSpace() == 0) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() == ptr_bits) {
          const VA va = ci->getZExtValue();
          if (reloc_vas.contains(va) && symbolizer.is_strict_image_va(va)) {
            return symbolizer.get_or_create_va_global(va);
          }
        }
      }
      return nullptr;
    };
    auto rewrite_operand = [&](llvm::Instruction& I, unsigned idx) -> bool {
      if (llvm::Value* sym = symbolize_reloc_val(I.getOperand(idx))) {
        I.setOperand(idx, sym);
        return true;
      }
      return false;
    };
    for (auto& F : *cloned) {
      if (F.isDeclaration()) continue;
      std::vector<llvm::Instruction*> to_erase_reloc;
      for (auto& BB : F) {
        for (auto& I : BB) {
          if (auto* ri = llvm::dyn_cast<llvm::ReturnInst>(&I)) {
            if (ri->getReturnValue()) rewrite_operand(I, 0);
          } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
            rewrite_operand(*si, 0);
          } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
            rewrite_operand(*rmw, 1);
          } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
            rewrite_operand(*cx, 1);
            rewrite_operand(*cx, 2);
          } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
            bool skip = false;
            if (const auto* cf = cb->getCalledFunction()) {
              llvm::StringRef nm = cf->getName();
              if (cf->isIntrinsic() || (nm.starts_with(intrinsics::kKaryoPrefix) && nm != intrinsics::kCallIndirect)) {
                skip = true;
              }
            }
            if (!skip) {
              for (unsigned a = 0; a < cb->arg_size(); ++a) {
                if (llvm::Value* sym = symbolize_reloc_val(cb->getArgOperand(a))) {
                  cb->setArgOperand(a, sym);
                }
              }
            }
          } else if (auto* icmp = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
            rewrite_operand(*icmp, 0);
            rewrite_operand(*icmp, 1);
          } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
            rewrite_operand(*sel, 1);
            rewrite_operand(*sel, 2);
          } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
            for (unsigned p = 0; p < phi->getNumIncomingValues(); ++p) {
              if (llvm::Value* sym = symbolize_reloc_val(phi->getIncomingValue(p))) {
                phi->setIncomingValue(p, sym);
              }
            }
          } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(&I);
                     itp && itp->getType()->getPointerAddressSpace() == 0) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0)); ci && ci->getBitWidth() == ptr_bits) {
              const VA va = ci->getZExtValue();
              if (reloc_vas.contains(va) && symbolizer.is_strict_image_va(va)) {
                itp->replaceAllUsesWith(symbolizer.get_or_create_va_global(va));
                to_erase_reloc.push_back(itp);
              }
            }
          } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
            const auto opc = bo->getOpcode();
            const bool is_disjoint_or =
                (opc == llvm::Instruction::Or) &&
                (llvm::isa<llvm::PossiblyDisjointInst>(bo) && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
            if (is_disjoint_or) {
              llvm::Value* s0 = symbolize_reloc_val(bo->getOperand(0));
              llvm::Value* s1 = symbolize_reloc_val(bo->getOperand(1));
              if (s0 || s1) {
                // `or disjoint` relies on fixed bit positions of the pre-ASLR constant; replace
                // with a wrap-safe `add` (no `nuw`/`nsw`) so rebasing never yields wrong bits or UB.
                llvm::IRBuilder<> B(bo);
                llvm::Value* new_add = B.CreateAdd(s0 ? s0 : bo->getOperand(0), s1 ? s1 : bo->getOperand(1));
                bo->replaceAllUsesWith(new_add);
                to_erase_reloc.push_back(bo);
              }
            } else if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub) {
              const bool ch0 = rewrite_operand(*bo, 0);
              const bool ch1 = rewrite_operand(*bo, 1);
              if (ch0 || ch1) {
                bo->setHasNoUnsignedWrap(false);
                bo->setHasNoSignedWrap(false);
              }
            }
          } else if (auto* iv = llvm::dyn_cast<llvm::InsertValueInst>(&I)) {
            rewrite_operand(*iv, 1);
          } else if (auto* ie = llvm::dyn_cast<llvm::InsertElementInst>(&I)) {
            rewrite_operand(*ie, 1);
          }
        }
      }
      for (llvm::Instruction* inst : to_erase_reloc) {
        inst->eraseFromParent();
      }
    }
  }

  // Optional constant-overlay embedding: materialize referenced read-only `MemoryMutability::Constant`
  // `@__karyo_va_<hex>` slices as private constant globals so standalone COFF `.obj` files carry
  // constant tables/strings without undefined external VA symbols.
  if (embed_const_overlay != nullptr) {
    constexpr size_t kMaxEmbedSliceBytes = 65536;
    constexpr size_t kMaxTraversalSteps = 128;

    auto is_embeddable_call_arg = [](const llvm::CallBase* cb, unsigned oi) -> bool {
      if (!cb || cb->isInlineAsm() || oi >= cb->arg_size() || cb->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
        return false;
      }
      if (const auto* cf = cb->getCalledFunction()) {
        if (!cf->isDeclaration() || cf->isIntrinsic() || cf->getName().starts_with(intrinsics::kKaryoPrefix)) {
          return false;
        }
      }
      return true;
    };

    auto int_feeds_only_call_args = [&](const llvm::Value* root, size_t max_steps) -> bool {
      if (root->use_empty()) return false;
      bool saw_call_arg = false;
      llvm::SmallVector<const llvm::Value*, 16> pwork{root};
      llvm::SmallPtrSet<const llvm::Value*, 32> pseen{root};
      size_t psteps = 0;
      while (!pwork.empty()) {
        if (++psteps > max_steps) return false;
        const llvm::Value* pv = pwork.pop_back_val();
        for (const llvm::Use& pu : pv->uses()) {
          const llvm::User* pU = pu.getUser();
          if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(pU)) {
            if (!is_embeddable_call_arg(cb, pu.getOperandNo())) return false;
            saw_call_arg = true;
          } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(pU)) {
            if (pu.getOperandNo() == 0 || sel->use_empty()) return false;
            if (pseen.insert(sel).second) pwork.push_back(sel);
          } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(pU)) {
            if (phi->use_empty()) return false;
            if (pseen.insert(phi).second) pwork.push_back(phi);
          } else {
            return false;
          }
        }
      }
      return saw_call_arg;
    };

    // Symbolize direct `ConstantInt` call arguments (and `select`/`phi` arms feeding only call
    // arguments) whose VA starts a bounded (`1..kMaxEmbedSliceBytes`) `Constant` overlay slice.
    // Record every rewrite so any global rejected or skipped by the embed loop rolls back cleanly.
    auto has_bounded_const_slice = [&](VA va) -> bool {
      if (va < 0x10000ULL) return false;
      MemoryMutability mut = MemoryMutability::Mutable;
      if (!embed_const_overlay->read_byte(va, &mut).has_value() || mut != MemoryMutability::Constant) return false;
      for (size_t k = 1; k <= kMaxEmbedSliceBytes; ++k) {
        if (va > std::numeric_limits<VA>::max() - k) return true;
        MemoryMutability m2 = MemoryMutability::Mutable;
        if (!embed_const_overlay->read_byte(va + k, &m2).has_value() || m2 != MemoryMutability::Constant) return true;
      }
      return false;
    };
    struct PrepassRewrite {
      llvm::Instruction* inst = nullptr;
      unsigned op_idx = 0;
      llvm::ConstantInt* orig = nullptr;
    };
    std::unordered_map<llvm::GlobalVariable*, std::vector<PrepassRewrite>> prepass_rewrites;
    llvm::SmallPtrSet<llvm::GlobalVariable*, 16> prepass_new_gvs;
    auto symbolize_prepass_operand = [&](llvm::Instruction& I, unsigned op_idx, llvm::ConstantInt* ci) {
      const VA va = ci->getZExtValue();
      if (!has_bounded_const_slice(va)) return;
      std::ostringstream ss;
      ss << intrinsics::kSymVaPrefix.data() << std::hex << va;
      const bool existed = (cloned->getNamedValue(ss.str()) != nullptr);
      auto* gv = llvm::dyn_cast<llvm::GlobalVariable>(symbolizer.get_or_create_va_global(va));
      if (!gv) return;
      if (!existed) prepass_new_gvs.insert(gv);
      I.setOperand(op_idx, llvm::ConstantExpr::getPtrToInt(gv, ci->getType()));
      prepass_rewrites[gv].push_back(PrepassRewrite{&I, op_idx, ci});
    };
    for (auto& F : *cloned) {
      if (F.isDeclaration()) continue;
      for (auto& BB : F) {
        for (auto& I : BB) {
          if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
            for (unsigned a = 0; a < cb->arg_size(); ++a) {
              if (!is_embeddable_call_arg(cb, a)) continue;
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cb->getArgOperand(a));
                  ci && ci->getBitWidth() == ptr_bits) {
                symbolize_prepass_operand(I, a, ci);
              }
            }
          } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
            if (sel->getType()->isIntegerTy(ptr_bits) && int_feeds_only_call_args(sel, /*max_steps=*/32)) {
              for (unsigned oi : {1u, 2u}) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(sel->getOperand(oi))) {
                  symbolize_prepass_operand(I, oi, ci);
                }
              }
            }
          } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
            if (phi->getType()->isIntegerTy(ptr_bits) && int_feeds_only_call_args(phi, /*max_steps=*/32)) {
              for (unsigned p = 0; p < phi->getNumIncomingValues(); ++p) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(phi->getIncomingValue(p))) {
                  symbolize_prepass_operand(I, phi->getOperandNumForIncomingValue(p), ci);
                }
              }
            }
          }
        }
      }
    }

    llvm::SmallPtrSet<llvm::GlobalVariable*, 16> embedded_gvs;
    if (!symbolizer.created_va_globals.empty()) {
      const llvm::DataLayout& cdl = cloned->getDataLayout();

      for (const auto& [va, gv] : symbolizer.created_va_globals) {
        if (!gv || gv->use_empty()) continue;

        bool reject = false;
        bool call_arg_escape = false;
        uint64_t max_end = 0;

        struct UseState {
          const llvm::Value* val;
          uint64_t off;
        };
        llvm::SmallVector<UseState, 16> work;
        work.push_back({gv, 0});
        llvm::DenseMap<const llvm::Value*, uint64_t> max_off_seen;
        max_off_seen[gv] = 0;
        size_t steps = 0;

        auto enqueue = [&](const llvm::Value* next_v, uint64_t next_off) -> bool {
          if (next_off > kMaxEmbedSliceBytes) return false;
          auto it = max_off_seen.find(next_v);
          if (it != max_off_seen.end()) {
            if (next_off <= it->second) return true;
            // Increasing offset returning to a `PHINode` indicates a pointer-bump loop -> fail closed.
            if (llvm::isa<llvm::PHINode>(next_v)) return false;
            it->second = next_off;
          } else {
            max_off_seen[next_v] = next_off;
          }
          work.push_back({next_v, next_off});
          return true;
        };

        while (!work.empty() && !reject) {
          if (++steps > kMaxTraversalSteps) {
            reject = true;
            break;
          }
          const UseState st = work.pop_back_val();
          for (const llvm::Use& u : st.val->uses()) {
            const llvm::User* U = u.getUser();
            if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(U)) {
              if (u.getOperandNo() != li->getPointerOperandIndex()) {
                reject = true;
                break;
              }
              llvm::TypeSize tsz = cdl.getTypeStoreSize(li->getType());
              uint64_t end_off = 0;
              if (tsz.isScalable() || tsz.getFixedValue() == 0 ||
                  __builtin_add_overflow(st.off, tsz.getFixedValue(), &end_off) || end_off > kMaxEmbedSliceBytes) {
                reject = true;
                break;
              }
              max_end = std::max(max_end, end_off);
            } else if (llvm::isa<llvm::StoreInst>(U) || llvm::isa<llvm::AtomicRMWInst>(U) ||
                       llvm::isa<llvm::AtomicCmpXchgInst>(U)) {
              reject = true;
              break;
            } else if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(U)) {
              if (u.getOperandNo() == 0) {
                reject = true;
                break;
              }
              uint64_t end_off = 0;
              if (const auto* lci = llvm::dyn_cast<llvm::ConstantInt>(mi->getLength());
                  lci && lci->getValue().getActiveBits() <= 64 &&
                  !__builtin_add_overflow(st.off, lci->getZExtValue(), &end_off) && end_off <= kMaxEmbedSliceBytes) {
                max_end = std::max(max_end, end_off);
              } else {
                reject = true;
                break;
              }
            } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(U)) {
              uint64_t need_end = 0;
              if (!is_embeddable_call_arg(cb, u.getOperandNo()) ||
                  __builtin_add_overflow(st.off, uint64_t{1}, &need_end) || need_end > kMaxEmbedSliceBytes) {
                reject = true;
                break;
              }
              max_end = std::max(max_end, need_end);
              call_arg_escape = true;
            } else if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(U)) {
              // Allow `ptrtoint @__karyo_va_<hex>` when full pointer width and every transitive
              // `select`/`phi` user terminates at a non-callee external `CallBase` argument.
              uint64_t need_end = 0;
              if (!pti->getType()->isIntegerTy(ptr_bits) || __builtin_add_overflow(st.off, uint64_t{1}, &need_end) ||
                  need_end > kMaxEmbedSliceBytes || !int_feeds_only_call_args(pti, /*max_steps=*/64)) {
                reject = true;
                break;
              }
              max_end = std::max(max_end, need_end);
              call_arg_escape = true;
            } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(U)) {
              if (u.getOperandNo() != 0) {
                reject = true;
                break;
              }
              llvm::APInt off_ap(cdl.getIndexSizeInBits(0), 0);
              uint64_t next_off = 0;
              if (gep->accumulateConstantOffset(cdl, off_ap)) {
                const int64_t delta = off_ap.getSExtValue();
                if (delta < 0 || __builtin_add_overflow(st.off, static_cast<uint64_t>(delta), &next_off) ||
                    !enqueue(gep, next_off)) {
                  reject = true;
                  break;
                }
              } else if (gep->getNumIndices() == 1 && gep->getSourceElementType()->isIntegerTy(8)) {
                llvm::Value* idx = gep->getOperand(1);
                llvm::ConstantRange r = ir::compute_value_range_native(idx, cdl, 12);
                if (r.isEmptySet() || r.isFullSet() || r.isWrappedSet() || r.getSignedMin().isNegative() ||
                    r.getUnsignedMax().ugt(kMaxEmbedSliceBytes) ||
                    __builtin_add_overflow(st.off, static_cast<uint64_t>(r.getUnsignedMax().getZExtValue()),
                                           &next_off) ||
                    !enqueue(gep, next_off)) {
                  reject = true;
                  break;
                }
              } else {
                reject = true;
                break;
              }
            } else if (llvm::isa<llvm::BitCastOperator>(U) || llvm::isa<llvm::AddrSpaceCastOperator>(U)) {
              if (!enqueue(U, st.off)) {
                reject = true;
                break;
              }
            } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(U)) {
              if (u.getOperandNo() == 0 || !enqueue(sel, st.off)) {
                reject = true;
                break;
              }
            } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(U)) {
              if (!enqueue(phi, st.off)) {
                reject = true;
                break;
              }
            } else {
              // Fail closed on `ICmpInst`, `ReturnInst`, or any other escaping/identity-sensitive user.
              reject = true;
              break;
            }
          }
        }
        if (reject) continue;

        // Read contiguous `MemoryMutability::Constant` bytes starting at `va`.
        // For `call_arg_escape`, probe `kMaxEmbedSliceBytes + 1` bytes so regions > 64KB fail closed
        // instead of silently truncating.
        const size_t limit = call_arg_escape ? (kMaxEmbedSliceBytes + 1u) : static_cast<size_t>(max_end);
        if (limit == 0) continue;
        std::vector<uint8_t> bytes;
        bytes.reserve(std::min<size_t>(limit, 4096u));
        for (size_t k = 0; k < limit; ++k) {
          if (k > 0 && va > std::numeric_limits<VA>::max() - k) break;
          MemoryMutability mut = MemoryMutability::Mutable;
          auto b = embed_const_overlay->read_byte(va + k, &mut);
          if (!b.has_value() || mut != MemoryMutability::Constant) break;
          bytes.push_back(*b);
        }
        if (bytes.empty()) continue;
        if (call_arg_escape && bytes.size() > kMaxEmbedSliceBytes) continue;
        if (max_end > 0 && bytes.size() < max_end) continue;

        auto* init = llvm::ConstantDataArray::get(c, bytes);
        std::ostringstream pss;
        pss << "__karyo_const_" << std::hex << va;
        auto* priv_gv = new llvm::GlobalVariable(*cloned, init->getType(), /*isConstant=*/true,
                                                 llvm::GlobalValue::PrivateLinkage, init, pss.str());
        priv_gv->setDSOLocal(true);
        const uint64_t low_bit = (va == 0) ? 16ULL : (va & (~va + 1ULL));
        priv_gv->setAlignment(llvm::Align(std::min<uint64_t>(low_bit, 16ULL)));
        embedded_gvs.insert(gv);
        gv->replaceAllUsesWith(priv_gv);
        gv->eraseFromParent();
      }
    }
    // Roll back any pre-pass `ConstantInt` symbolization whose global was rejected or skipped so
    // non-reloc call arguments never leak undefined external `@__karyo_va_<hex>` symbols.
    for (const auto& [gv, rewrites] : prepass_rewrites) {
      if (embedded_gvs.contains(gv)) continue;
      for (const PrepassRewrite& rw : rewrites) {
        rw.inst->setOperand(rw.op_idx, rw.orig);
      }
      if (prepass_new_gvs.contains(gv)) {
        gv->removeDeadConstantUsers();
        if (gv->use_empty()) gv->eraseFromParent();
      }
    }
  }

  llvm::SmallVector<char, 0> obj_buf;
  llvm::raw_svector_ostream dest(obj_buf);

  llvm::legacy::PassManager pm;
  if (tm->addPassesToEmitFile(pm, dest, nullptr, llvm::CodeGenFileType::ObjectFile)) {
    throw std::runtime_error("LLVM TargetMachine cannot emit COFF ObjectFile");
  }
  pm.run(*cloned);

  return std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(obj_buf.data()),
                              reinterpret_cast<const uint8_t*>(obj_buf.data() + obj_buf.size()));
}

}  // namespace karyo
