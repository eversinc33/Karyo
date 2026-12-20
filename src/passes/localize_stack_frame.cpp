#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo {

namespace passes {

uint32_t localize_stack_frame(llvm::Module& mod, Arch arch) {
  auto* nmd = mod.getNamedMetadata(intrinsics::kMdLocalFrame);
  if (!nmd || nmd->getNumOperands() == 0) return 0;
  auto* md = nmd->getOperand(0);
  if (!md || md->getNumOperands() < 5) return 0;

  auto get_u64 = [](const llvm::MDOperand& op, uint64_t& out) -> bool {
    if (auto* cam = llvm::dyn_cast_or_null<llvm::ConstantAsMetadata>(op.get())) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue()); ci && ci->getBitWidth() <= 64) {
        out = ci->getZExtValue();
        return true;
      }
    }
    return false;
  };
  VA stack_base = 0, stack_top = 0, frame_lo = 0, frame_hi = 0;
  if (!get_u64(md->getOperand(0), stack_base) || !get_u64(md->getOperand(1), stack_top) ||
      !get_u64(md->getOperand(2), frame_lo) || !get_u64(md->getOperand(3), frame_hi)) {
    return 0;
  }
  auto* name_mds = llvm::dyn_cast_or_null<llvm::MDString>(md->getOperand(4).get());
  if (!name_mds || stack_base >= stack_top) return 0;
  std::string alloca_name = name_mds->getString().str();

  llvm::LLVMContext& ctx = mod.getContext();
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* ptr0_ty = llvm::PointerType::get(ctx, ir::kLocalAS);

  const VA orig_frame_lo = frame_lo;
  const VA orig_frame_hi = frame_hi;
  const std::string orig_alloca_name = alloca_name;
  VA md_lo = orig_frame_lo;
  VA md_hi = orig_frame_hi;
  std::string md_name = orig_alloca_name;
  bool md_initialized = false;
  bool md_updated = false;

  auto update_md = [&](VA new_lo, VA new_hi, const std::string& new_name) {
    if (!md_initialized) {
      md_lo = new_lo;
      md_hi = new_hi;
      md_initialized = true;
    } else {
      md_lo = std::min(md_lo, new_lo);
      md_hi = std::max(md_hi, new_hi);
    }
    if (!new_name.empty()) md_name = new_name;
    md_updated = true;
  };

  const llvm::DataLayout& dl = mod.getDataLayout();
  uint32_t changes = 0;

  for (llvm::Function& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;
    llvm::Function* fn = &F;
    VA fn_frame_lo = orig_frame_lo;
    VA fn_frame_hi = orig_frame_hi;
    std::string fn_alloca_name = orig_alloca_name;

    std::set<VA> live_stack_vas;
    VA max_end_va = 0;
    auto record_va_access = [&](VA va, uint64_t acc_sz) {
      live_stack_vas.insert(va);
      uint64_t end_va = (UINT64_MAX - va < acc_sz) ? UINT64_MAX : (va + acc_sz);
      if (end_va > max_end_va) max_end_va = end_va;
    };

    for (auto& BB : *fn) {
      for (auto& I : BB) {
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (auto v = ir::extract_const_inttoptr_va(ld->getPointerOperand(), arch);
              v && *v >= stack_base && *v < stack_top) {
            record_va_access(*v, dl.getTypeStoreSize(ld->getType()));
          }
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (auto v = ir::extract_const_inttoptr_va(st->getPointerOperand(), arch);
              v && *v >= stack_base && *v < stack_top) {
            record_va_access(*v, dl.getTypeStoreSize(st->getValueOperand()->getType()));
          }
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&I)) {
          if (auto v = ir::extract_const_inttoptr_va(msi->getRawDest(), arch);
              v && *v >= stack_base && *v < stack_top) {
            uint64_t len = 1;
            if (auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
                clen && clen->getValue().getActiveBits() <= 64 && clen->getZExtValue() <= 65536) {
              len = std::max<uint64_t>(1, clen->getZExtValue());
            }
            record_va_access(*v, len);
          }
        }

        auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
        auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
        for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
          if (sw_inst && oi >= 2) continue;
          if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
            continue;
          }
          llvm::Value* opv = I.getOperand(oi);
          if (auto v = ir::extract_const_inttoptr_va(opv, arch)) {
            if (*v >= stack_base && *v < stack_top) {
              record_va_access(*v, 1);
            }
          }
        }
      }
    }

    auto find_entry_alloca = [&](llvm::StringRef nm) -> llvm::AllocaInst* {
      if (nm.empty()) return nullptr;
      for (auto& I : fn->getEntryBlock()) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == nm) {
          return ai;
        }
      }
      return nullptr;
    };

    auto make_prov_opts = [&](llvm::AllocaInst* ai) -> ir::AllocaProvenanceOptions {
      ir::AllocaProvenanceOptions prov_opts;
      uint64_t alloc_sz = 0;
      if (ai) {
        const llvm::TypeSize tsz = dl.getTypeAllocSize(ai->getAllocatedType());
        if (!tsz.isScalable()) alloc_sz = tsz.getFixedValue();
      }
      const uint64_t frame_span = (fn_frame_hi > fn_frame_lo) ? (fn_frame_hi - fn_frame_lo) : 0;
      const uint64_t stack_span = (stack_top > stack_base) ? (stack_top - stack_base) : 0;
      constexpr uint64_t kMaxBoundedOffsetCap = uint64_t{1} << 24;
      prov_opts.max_bounded_offset = std::min(std::max({alloc_sz, frame_span, stack_span}), kMaxBoundedOffsetCap);
      if (fn_frame_hi > fn_frame_lo && stack_top >= fn_frame_lo) {
        const uint64_t caller_off = stack_top - fn_frame_lo;
        if (caller_off <= static_cast<uint64_t>(INT64_MAX)) {
          prov_opts.caller_frame_min_offset = static_cast<int64_t>(caller_off);
        }
      }
      return prov_opts;
    };

    llvm::AllocaInst* frame_alloca = nullptr;
    if (!fn_alloca_name.empty()) {
      frame_alloca = find_entry_alloca(fn_alloca_name);
    }
    if (!frame_alloca && live_stack_vas.empty()) {
      if (fn_alloca_name.empty()) {
        llvm::AllocaInst* live_stk = find_entry_alloca("karyo_cstack_frame");
        if (!live_stk) live_stk = find_entry_alloca("karyo_cstack");
        if (live_stk) {
          if (live_stk->isStaticAlloca() && live_stk->getAlign() < llvm::Align(16)) {
            live_stk->setAlignment(llvm::Align(16));
            ++changes;
          }
          changes += attach_provenance_alloca_accesses(*fn, live_stk, arch, make_prov_opts(live_stk));
        }
      }
      continue;
    }

    if (!frame_alloca) {
      // Reuse a live stack arena alloca whenever one exists so stack accesses are never split
      // across two distinct allocas (if surviving stack VAs lie outside [fn_frame_lo, fn_frame_hi),
      // the grow block below expands the reused alloca cleanly in place).
      if (fn_alloca_name.empty() && fn_frame_hi > fn_frame_lo) {
        llvm::AllocaInst* live_stk = find_entry_alloca("karyo_cstack_frame");
        if (!live_stk) live_stk = find_entry_alloca("karyo_cstack");
        if (!live_stk) live_stk = find_entry_alloca("stack");
        if (live_stk) {
          frame_alloca = live_stk;
          fn_alloca_name = frame_alloca->getName().str();
          update_md(fn_frame_lo, fn_frame_hi, fn_alloca_name);
        }
      }
      if (!frame_alloca) {
        llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().getFirstInsertionPt());
        fn_frame_lo = (*live_stack_vas.begin()) & ~0xFULL;
        VA min_hi = (std::max<VA>(*live_stack_vas.rbegin() + 64ULL, max_end_va) + 0xFULL) & ~0xFULL;
        fn_frame_hi = std::max<VA>(stack_top, min_hi);
        auto* frame_ty = llvm::ArrayType::get(i8_ty, fn_frame_hi - fn_frame_lo);
        frame_alloca = eb.CreateAlloca(frame_ty, nullptr, "karyo_local_frame");
        frame_alloca->setAlignment(llvm::Align(16));
        fn_alloca_name = frame_alloca->getName().str();
        update_md(fn_frame_lo, fn_frame_hi, fn_alloca_name);
        ++changes;
      }
    }
    if (!live_stack_vas.empty() && (*live_stack_vas.begin() < fn_frame_lo || max_end_va > fn_frame_hi)) {
      // Grow an existing local frame alloca cleanly if post-optimization unfolded a wider stack offset.
      VA new_lo = std::min<VA>(fn_frame_lo, (*live_stack_vas.begin()) & ~0xFULL);
      VA min_hi = (std::max<VA>(*live_stack_vas.rbegin() + 64ULL, max_end_va) + 0xFULL) & ~0xFULL;
      VA new_hi = std::max<VA>({fn_frame_hi, stack_top, min_hi});
      bool had_zero_memset = false;
      std::vector<llvm::Instruction*> dead_lifetimes;
      for (llvm::User* u : frame_alloca->users()) {
        if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
          if (auto* vc = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue()); vc && vc->isZero()) {
            had_zero_memset = true;
          }
        } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u)) {
          auto id = ii->getIntrinsicID();
          if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) {
            dead_lifetimes.push_back(ii);
          }
        }
      }
      for (llvm::Instruction* dl_inst : dead_lifetimes) {
        dl_inst->eraseFromParent();
      }
      llvm::IRBuilder<> eb(frame_alloca);
      auto* new_alloca = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, new_hi - new_lo), nullptr, "karyo_local_frame");
      new_alloca->setAlignment(llvm::Align(16));

      // Place shifted GEP and zero-initialization after all entry static allocas so static allocas stay grouped.
      llvm::BasicBlock& entry_bb = fn->getEntryBlock();
      auto first_non_static = entry_bb.begin();
      while (first_non_static != entry_bb.end()) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&*first_non_static); ai && ai->isStaticAlloca()) {
          ++first_non_static;
        } else {
          break;
        }
      }
      llvm::Instruction* post_alloca_pt =
          (first_non_static != entry_bb.end()) ? &*first_non_static : entry_bb.getTerminator();
      llvm::IRBuilder<> sb(post_alloca_pt);
      llvm::Value* shifted =
          (new_lo < fn_frame_lo)
              ? sb.CreateInBoundsGEP(i8_ty, new_alloca, llvm::ConstantInt::get(i64_ty, fn_frame_lo - new_lo))
              : static_cast<llvm::Value*>(new_alloca);
      frame_alloca->replaceAllUsesWith(shifted);
      if (had_zero_memset) {
        llvm::IRBuilder<> zb(post_alloca_pt);
        if (new_lo < fn_frame_lo) {
          zb.CreateMemSet(new_alloca, llvm::ConstantInt::get(i8_ty, 0), fn_frame_lo - new_lo, llvm::Align(16));
        }
        if (new_hi > fn_frame_hi) {
          llvm::Value* upper_ptr =
              (fn_frame_hi > new_lo)
                  ? zb.CreateInBoundsGEP(i8_ty, new_alloca, llvm::ConstantInt::get(i64_ty, fn_frame_hi - new_lo))
                  : static_cast<llvm::Value*>(new_alloca);
          zb.CreateMemSet(upper_ptr, llvm::ConstantInt::get(i8_ty, 0), new_hi - fn_frame_hi, llvm::Align(1));
        }
      }
      new_alloca->takeName(frame_alloca);
      frame_alloca->eraseFromParent();
      frame_alloca = new_alloca;
      fn_frame_lo = new_lo;
      fn_frame_hi = new_hi;
      fn_alloca_name = frame_alloca->getName().str();
      update_md(fn_frame_lo, fn_frame_hi, fn_alloca_name);
      ++changes;
    }

    llvm::BasicBlock& entry = fn->getEntryBlock();
    auto first_non_alloca_it = entry.begin();
    bool seen_frame_alloca = false;
    while (first_non_alloca_it != entry.end()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&*first_non_alloca_it); ai && ai->isStaticAlloca()) {
        if (ai == frame_alloca) seen_frame_alloca = true;
        ++first_non_alloca_it;
      } else {
        break;
      }
    }
    llvm::Instruction* anchor_pt = (first_non_alloca_it != entry.end()) ? &*first_non_alloca_it : entry.getTerminator();
    if (frame_alloca->isStaticAlloca() && !seen_frame_alloca) {
      frame_alloca->moveBefore(anchor_pt);
    } else if (!frame_alloca->isStaticAlloca()) {
      anchor_pt = frame_alloca->getNextNode();
    }
    if (frame_alloca->isStaticAlloca() && frame_alloca->getAlign() < llvm::Align(16)) {
      frame_alloca->setAlignment(llvm::Align(16));
      ++changes;
    }

    llvm::Instruction* frame_base_inst = nullptr;
    for (llvm::User* u : frame_alloca->users()) {
      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(u);
          pti && pti->getParent() == &entry && pti->getType() == iptr_ty) {
        frame_base_inst = pti;
        break;
      }
    }
    if (frame_base_inst && frame_base_inst != anchor_pt) {
      frame_base_inst->moveBefore(anchor_pt);
    }

    std::unordered_set<llvm::Instruction*> generated_frame_insts;
    if (frame_base_inst) generated_frame_insts.insert(frame_base_inst);

    auto get_frame_base_int = [&]() -> llvm::Value* {
      if (frame_base_inst) return frame_base_inst;
      llvm::IRBuilder<> eb(anchor_pt);
      frame_base_inst = llvm::cast<llvm::Instruction>(eb.CreatePtrToInt(frame_alloca, iptr_ty, "local_frame_base"));
      generated_frame_insts.insert(frame_base_inst);
      return frame_base_inst;
    };

    std::unordered_map<VA, llvm::Value*> stk_int_vals;
    auto get_stk_int = [&](VA sva) -> llvm::Value* {
      if (auto it = stk_int_vals.find(sva); it != stk_int_vals.end()) return it->second;
      llvm::Value* base_v = get_frame_base_int();
      llvm::IRBuilder<> eb(llvm::cast<llvm::Instruction>(base_v)->getNextNode());
      llvm::Value* val =
          (sva == fn_frame_lo) ? base_v : eb.CreateAdd(base_v, llvm::ConstantInt::get(iptr_ty, sva - fn_frame_lo));
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(val)) generated_frame_insts.insert(inst);
      stk_int_vals[sva] = val;
      return val;
    };

    auto rewrite_operand_if_stack_va = [&](llvm::Instruction& I, unsigned oi) {
      llvm::Value* opv = I.getOperand(oi);
      if (auto v = ir::extract_const_inttoptr_va(opv, arch); v && live_stack_vas.contains(*v)) {
        if (opv->getType() == ptr0_ty) {
          llvm::IRBuilder<> gb(anchor_pt);
          llvm::Value* gep =
              gb.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, *v - fn_frame_lo));
          if (auto* inst = llvm::dyn_cast<llvm::Instruction>(gep)) generated_frame_insts.insert(inst);
          I.setOperand(oi, gep);
        } else {
          llvm::Value* sv = get_stk_int(*v);
          llvm::IRBuilder<> ib(llvm::cast<llvm::Instruction>(sv)->getNextNode());
          llvm::Value* ptr_v = ib.CreateIntToPtr(sv, opv->getType());
          if (auto* inst = llvm::dyn_cast<llvm::Instruction>(ptr_v)) generated_frame_insts.insert(inst);
          I.setOperand(oi, ptr_v);
        }
        ++changes;
      }
    };

    if (!live_stack_vas.empty()) {
      std::vector<llvm::Instruction*> to_erase;
      for (auto& BB : *fn) {
        for (auto& I : BB) {
          if (generated_frame_insts.contains(&I)) continue;
          // Rewrite direct ConstantExpr::IntToPtr loads/stores (in either addrspace(0) or addrspace(1))
          // into `addrspace(0)` GEPs on `frame_alloca`, rewriting any stored stack VA constant first.
          llvm::Value* mem_ptr = nullptr;
          if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            mem_ptr = ld->getPointerOperand();
          } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
            mem_ptr = st->getPointerOperand();
          }
          if (mem_ptr) {
            if (auto v = ir::extract_const_inttoptr_va(mem_ptr, arch); v && live_stack_vas.contains(*v)) {
              if (llvm::isa<llvm::StoreInst>(&I)) {
                rewrite_operand_if_stack_va(I, 0);
              }
              llvm::IRBuilder<> B(&I);
              llvm::Value* gep =
                  B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, *v - fn_frame_lo));
              if (clone_mem_inst_with_ptr(&I, gep, B)) {
                to_erase.push_back(&I);
                ++changes;
                continue;
              }
            }
          }

          auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
          auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
          for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
            if (sw_inst && oi >= 2) continue;
            if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
              continue;
            }
            rewrite_operand_if_stack_va(I, oi);
          }
        }
      }
      for (llvm::Instruction* dead : to_erase) {
        dead->eraseFromParent();
      }
    }

    changes += attach_provenance_alloca_accesses(*fn, frame_alloca, arch, make_prov_opts(frame_alloca));
  }

  if (md_updated) {
    nmd->clearOperands();
    auto* c_sb = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, stack_base));
    auto* c_st = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, stack_top));
    auto* c_lo = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, md_lo));
    auto* c_hi = llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, md_hi));
    auto* s_nm = llvm::MDString::get(ctx, md_name);
    nmd->addOperand(llvm::MDNode::get(ctx, {c_sb, c_st, c_lo, c_hi, s_nm}));
  }

  if (auto* clob_fn = mod.getFunction(intrinsics::kClobberRange); clob_fn && clob_fn->use_empty()) {
    clob_fn->eraseFromParent();
  }
  return changes;
}

uint32_t attach_provenance_alloca_accesses(llvm::Function& fn, llvm::AllocaInst* base_alloca, Arch arch,
                                           const ir::AllocaProvenanceOptions& opts) {
  if (!base_alloca || fn.isDeclaration() || fn.empty()) return 0;
  llvm::Module* mod = fn.getParent();
  if (!mod) return 0;

  llvm::LLVMContext& lctx = mod->getContext();
  const llvm::DataLayout& dl = mod->getDataLayout();
  auto* i8_ty = llvm::Type::getInt8Ty(lctx);
  auto* i64_ty = llvm::Type::getInt64Ty(lctx);
  const unsigned ptr_idx_bits = dl.getIndexSizeInBits(base_alloca->getAddressSpace());

  llvm::BasicBlock& entry_bb = fn.getEntryBlock();
  auto first_non_alloca_it = entry_bb.begin();
  while (first_non_alloca_it != entry_bb.end()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&*first_non_alloca_it); ai && ai->isStaticAlloca()) {
      ++first_non_alloca_it;
    } else {
      break;
    }
  }
  llvm::Instruction* entry_insert_pt =
      (first_non_alloca_it != entry_bb.end()) ? &*first_non_alloca_it : entry_bb.getTerminator();

  auto insert_pt_for = [&](llvm::Value* v) -> llvm::Instruction* {
    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
        return &*phi->getParent()->getFirstInsertionPt();
      }
      return inst;
    }
    return entry_insert_pt;
  };

  auto widen_step = [&](llvm::IRBuilder<>& sb, llvm::Value* step) -> llvm::Value* {
    if (step->getType() == i64_ty) return step;
    return (arch == Arch::X86) ? sb.CreateSExtOrTrunc(step, i64_ty) : sb.CreateZExtOrTrunc(step, i64_ty);
  };

  auto ptr_uses_inttoptr_or_ascast = [](const llvm::Value* root) -> bool {
    llvm::SmallPtrSet<const llvm::Value*, 16> seen;
    llvm::SmallVector<const llvm::Value*, 16> work{root};
    while (!work.empty()) {
      const llvm::Value* cur = work.pop_back_val();
      if (!cur || !seen.insert(cur).second) continue;
      if (llvm::isa<llvm::IntToPtrInst>(cur) || llvm::isa<llvm::AddrSpaceCastOperator>(cur)) {
        return true;
      }
      if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        work.push_back(gep->getPointerOperand());
      } else if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
        work.push_back(bc->getOperand(0));
      } else if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
        work.push_back(fr->getOperand(0));
      } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
        work.push_back(sel->getTrueValue());
        work.push_back(sel->getFalseValue());
      } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          work.push_back(phi->getIncomingValue(i));
        }
      }
    }
    return false;
  };

  std::vector<llvm::Instruction*> mem_insts;
  for (auto& BB : fn) {
    for (auto& I : BB) {
      if (ir::get_mem_ptr_if_as(&I, kTargetAS)) {
        mem_insts.push_back(&I);
      } else if (llvm::Value* p0 = ir::get_mem_ptr_if_as(&I, ir::kLocalAS); p0 && ptr_uses_inttoptr_or_ascast(p0)) {
        mem_insts.push_back(&I);
      }
    }
  }
  if (mem_insts.empty()) return 0;

  llvm::DenseMap<llvm::Value*, llvm::Value*> offset_cache;
  uint32_t attached = 0;

  for (llvm::Instruction* mi : mem_insts) {
    llvm::Value* ptr_op = ir::get_mem_ptr_if_as(mi, kTargetAS);
    if (!ptr_op) ptr_op = ir::get_mem_ptr_if_as(mi, ir::kLocalAS);
    if (!ptr_op) continue;

    ir::AllocaProvenancePlan plan = ir::analyze_alloca_provenance(ptr_op, base_alloca, nullptr, dl, opts);
    if (!plan.derived) continue;

    auto build_offset = [&](llvm::Value* v, auto& self) -> llvm::Value* {
      if (auto it = offset_cache.find(v); it != offset_cache.end()) return it->second;
      if (v == base_alloca) {
        return llvm::ConstantInt::get(i64_ty, 0);
      }
      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v); ir::is_full_width_ptrtoint(pti, dl)) {
        llvm::Value* res = self(pti->getPointerOperand(), self);
        offset_cache[v] = res;
        return res;
      }
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
        llvm::Value* res = self(itp->getOperand(0), self);
        offset_cache[itp] = res;
        return res;
      }
      if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(v)) {
        llvm::Value* res = self(asc->getOperand(0), self);
        offset_cache[v] = res;
        return res;
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
        llvm::Value* off = self(gep->getPointerOperand(), self);
        llvm::IRBuilder<> gb(insert_pt_for(gep));
        int64_t const_bytes = 0;
        for (llvm::gep_type_iterator gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte;
             ++gti) {
          llvm::Value* idx = gti.getOperand();
          if (gti.isStruct()) {
            const uint64_t elem_off =
                dl.getStructLayout(gti.getStructTypeOrNull())
                    ->getElementOffset(static_cast<unsigned>(llvm::cast<llvm::ConstantInt>(idx)->getZExtValue()));
            (void)__builtin_add_overflow(const_bytes, static_cast<int64_t>(elem_off), &const_bytes);
          } else {
            const uint64_t elem_sz = dl.getTypeAllocSize(gti.getIndexedType()).getFixedValue();
            if (elem_sz == 0) continue;
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
              const int64_t signed_idx = ci->getValue().sextOrTrunc(ptr_idx_bits).sextOrTrunc(64).getSExtValue();
              int64_t scaled = 0;
              (void)__builtin_mul_overflow(signed_idx, static_cast<int64_t>(elem_sz), &scaled);
              (void)__builtin_add_overflow(const_bytes, scaled, &const_bytes);
            } else {
              llvm::Type* idx_ty = llvm::Type::getIntNTy(lctx, ptr_idx_bits);
              llvm::Value* idx_narrow = (idx->getType() == idx_ty) ? idx : gb.CreateSExtOrTrunc(idx, idx_ty);
              llvm::Value* idx64 = (ptr_idx_bits == 64) ? idx_narrow : gb.CreateSExt(idx_narrow, i64_ty);
              llvm::Value* scaled =
                  (elem_sz == 1) ? idx64 : gb.CreateMul(idx64, llvm::ConstantInt::get(i64_ty, elem_sz));
              off = gb.CreateAdd(off, scaled);
            }
          }
        }
        if (const_bytes != 0) {
          off = gb.CreateAdd(off, llvm::ConstantInt::get(i64_ty, static_cast<uint64_t>(const_bytes)));
        }
        offset_cache[v] = off;
        return off;
      }
      if (auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(v)) {
        llvm::Value* res = self(bc->getOperand(0), self);
        offset_cache[v] = res;
        return res;
      }
      if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
        llvm::Value* res = self(fr->getOperand(0), self);
        offset_cache[fr] = res;
        return res;
      }
      if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
        llvm::Value* res = self(ci->getOperand(0), self);
        offset_cache[ci] = res;
        return res;
      }
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        llvm::IRBuilder<> pb(phi);
        auto* rphi = pb.CreatePHI(i64_ty, phi->getNumIncomingValues(), "karyo_stk_idx");
        offset_cache[phi] = rphi;
        for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
          rphi->addIncoming(self(phi->getIncomingValue(pi), self), phi->getIncomingBlock(pi));
        }
        return rphi;
      }
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
        llvm::IRBuilder<> sb(sel);
        llvm::Value* res =
            sb.CreateSelect(sel->getCondition(), self(sel->getTrueValue(), self), self(sel->getFalseValue(), self));
        offset_cache[sel] = res;
        return res;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        llvm::IRBuilder<> sb(bo);
        const bool rhs_base = plan.rhs_is_base.lookup(bo);
        llvm::Value* base_side = rhs_base ? bo->getOperand(1) : bo->getOperand(0);
        llvm::Value* other_side = rhs_base ? bo->getOperand(0) : bo->getOperand(1);
        llvm::Value* res = nullptr;
        if (bo->getOpcode() == llvm::Instruction::Sub) {
          res = sb.CreateSub(self(base_side, self), widen_step(sb, other_side));
        } else if (bo->getOpcode() == llvm::Instruction::And) {
          const auto* cm = llvm::cast<llvm::ConstantInt>(other_side);
          const llvm::APInt inv = ~cm->getValue();
          const uint64_t mask64 = ~inv.getZExtValue();
          res = sb.CreateAnd(self(base_side, self), llvm::ConstantInt::get(i64_ty, mask64));
        } else {
          res = sb.CreateAdd(self(base_side, self), widen_step(sb, other_side));
        }
        offset_cache[bo] = res;
        return res;
      }
      return llvm::ConstantInt::get(i64_ty, 0);
    };

    llvm::Value* rel_off = build_offset(ptr_op, build_offset);
    llvm::IRBuilder<> B(mi);
    llvm::Value* gep = B.CreateGEP(i8_ty, base_alloca, rel_off);
    if (clone_mem_inst_with_ptr(mi, gep, B)) {
      mi->eraseFromParent();
      ++attached;
    }
  }
  return attached;
}

}  // namespace passes

}  // namespace karyo
