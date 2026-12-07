#include "pass_utils.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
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
  auto* ptr0_ty = llvm::PointerType::get(ctx, kLocalAS);
  const uint64_t ptr_mask = (ptr_bits == 32) ? 0xFFFFFFFFULL : ~0ULL;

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

  auto is_neg_stack_const_user = [](const llvm::Instruction& inst) -> bool {
    unsigned opc = inst.getOpcode();
    return opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Select ||
           opc == llvm::Instruction::PHI || opc == llvm::Instruction::ICmp;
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
          if (auto v = extract_const_inttoptr_va(ld->getPointerOperand()); v && *v >= stack_base && *v < stack_top) {
            record_va_access(*v, dl.getTypeStoreSize(ld->getType()));
          }
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (auto v = extract_const_inttoptr_va(st->getPointerOperand()); v && *v >= stack_base && *v < stack_top) {
            record_va_access(*v, dl.getTypeStoreSize(st->getValueOperand()->getType()));
          }
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&I)) {
          if (auto v = extract_const_inttoptr_va(msi->getRawDest()); v && *v >= stack_base && *v < stack_top) {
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
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(opv)) {
            if (ci->getBitWidth() == ptr_bits) {
              uint64_t v = ci->getZExtValue();
              if (v >= stack_base && v < stack_top) {
                record_va_access(v, 1);
              } else if (is_neg_stack_const_user(I)) {
                uint64_t neg_v = (0ULL - v) & ptr_mask;
                if (neg_v >= stack_base && neg_v < stack_top) {
                  record_va_access(neg_v, 1);
                }
              }
            }
          } else if (auto v = extract_const_inttoptr_va(opv)) {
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

    llvm::AllocaInst* frame_alloca = nullptr;
    if (!fn_alloca_name.empty()) {
      frame_alloca = find_entry_alloca(fn_alloca_name);
    }
    if (!frame_alloca && live_stack_vas.empty()) {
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

    std::unordered_map<VA, llvm::Value*> neg_stk_int_vals;
    auto get_neg_stk_int = [&](VA sva) -> llvm::Value* {
      if (auto it = neg_stk_int_vals.find(sva); it != neg_stk_int_vals.end()) return it->second;
      llvm::Value* base_v = get_frame_base_int();
      llvm::IRBuilder<> eb(llvm::cast<llvm::Instruction>(base_v)->getNextNode());
      // Rewrite `-sva` as `(fn_frame_lo - sva) - frame_base_int` so `sva_a + (-sva_b)` cancels `frame_base_int`.
      llvm::Value* val = eb.CreateSub(llvm::ConstantInt::get(iptr_ty, fn_frame_lo - sva), base_v);
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(val)) generated_frame_insts.insert(inst);
      neg_stk_int_vals[sva] = val;
      return val;
    };

    auto rewrite_operand_if_stack_va = [&](llvm::Instruction& I, unsigned oi) {
      llvm::Value* opv = I.getOperand(oi);
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(opv)) {
        if (ci->getBitWidth() == ptr_bits) {
          VA v = ci->getZExtValue();
          if (live_stack_vas.contains(v)) {
            llvm::Value* repl = get_stk_int(v);
            if (&I != repl) {
              I.setOperand(oi, repl);
              ++changes;
            }
          } else if (is_neg_stack_const_user(I)) {
            VA neg_v = (0ULL - v) & ptr_mask;
            if (live_stack_vas.contains(neg_v)) {
              llvm::Value* repl = get_neg_stk_int(neg_v);
              if (&I != repl) {
                I.setOperand(oi, repl);
                ++changes;
              }
            }
          }
        }
      } else if (auto v = extract_const_inttoptr_va(opv); v && live_stack_vas.contains(*v)) {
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
            if (auto v = extract_const_inttoptr_va(mem_ptr); v && live_stack_vas.contains(*v)) {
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

    // Convert any `addrspace(1)` loads/stores whose pointer is provably derived from
    // `frame_alloca` / `frame_base_inst` on every path into `addrspace(0)` loads/stores.
    auto derives_from_frame = [&](llvm::Value* v) -> bool {
      return must_derive_from_alloca(v, frame_alloca, frame_base_inst, dl);
    };
    auto rewrite_as1_ptr_to_as0 = [&](llvm::Value* ptr_op, llvm::IRBuilder<>& B, auto& self,
                                      int depth) -> llvm::Value* {
      if (!ptr_op || depth > 12) return nullptr;
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) {
        if (derives_from_frame(itp->getOperand(0))) {
          return B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
        }
        return nullptr;
      }
      if (auto v = extract_const_inttoptr_va(ptr_op)) {
        if (*v >= fn_frame_lo && *v < fn_frame_hi) {
          return B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, *v - fn_frame_lo));
        }
        return nullptr;
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_op)) {
        llvm::Value* base0 = self(gep->getPointerOperand(), B, self, depth + 1);
        if (!base0) return nullptr;
        llvm::SmallVector<llvm::Value*, 4> idxs(gep->idx_begin(), gep->idx_end());
        return B.CreateGEP(gep->getSourceElementType(), base0, idxs);
      }
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(ptr_op)) {
        llvm::Value* t0 = self(sel->getTrueValue(), B, self, depth + 1);
        llvm::Value* f0 = self(sel->getFalseValue(), B, self, depth + 1);
        if (t0 && f0) {
          return B.CreateSelect(sel->getCondition(), t0, f0);
        }
        return nullptr;
      }
      return nullptr;
    };

    std::vector<llvm::Instruction*> as_erase;
    for (auto& BB : *fn) {
      for (auto& I : BB) {
        llvm::Value* ptr_op = get_mem_ptr_if_as(&I, kTargetAS);
        if (!ptr_op) continue;
        llvm::IRBuilder<> B(&I);
        if (llvm::Value* p0 = rewrite_as1_ptr_to_as0(ptr_op, B, rewrite_as1_ptr_to_as0, 0)) {
          if (clone_mem_inst_with_ptr(&I, p0, B)) {
            as_erase.push_back(&I);
            ++changes;
          }
        }
      }
    }
    for (llvm::Instruction* dead : as_erase) {
      dead->eraseFromParent();
    }

    // Only drop `@karyo.intrinsic.clobber_range` barriers on `frame_alloca` when BOTH:
    // (1) `frame_alloca` / `frame_base_inst` escapes into a live non-nocapture, non-readonly
    //     call argument or non-local store value (so LLVM AA models external writes), AND
    // (2) an impure call precedes the `clobber_range` barrier in the same basic block.
    if (auto* clob_fn = mod.getFunction(intrinsics::kClobberRange)) {
      auto frame_escapes = [&]() -> bool {
        std::unordered_set<const llvm::Value*> visited;
        std::vector<const llvm::Value*> work{frame_alloca};
        if (frame_base_inst) work.push_back(frame_base_inst);
        while (!work.empty()) {
          const llvm::Value* cur = work.back();
          work.pop_back();
          if (!cur || !visited.insert(cur).second) continue;
          for (const llvm::User* u : cur->users()) {
            if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(u)) {
              auto opc = bo->getOpcode();
              if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Or ||
                  opc == llvm::Instruction::And) {
                work.push_back(bo);
              }
            } else if (llvm::isa<llvm::CastInst>(u) || llvm::isa<llvm::GEPOperator>(u) || llvm::isa<llvm::PHINode>(u) ||
                       llvm::isa<llvm::SelectInst>(u)) {
              work.push_back(u);
            } else if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(u)) {
              if (st->getValueOperand() == cur &&
                  !must_derive_from_alloca(st->getPointerOperand(), frame_alloca, frame_base_inst, dl)) {
                return true;
              }
            } else if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(u)) {
              if (cb->getCalledFunction() == clob_fn) continue;
              if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
                if (ii->isLifetimeStartOrEnd()) continue;
              }
              if (cb->doesNotAccessMemory() || cb->onlyReadsMemory() || cb->onlyAccessesInaccessibleMemory()) continue;
              for (unsigned oi = 0; oi < cb->arg_size(); ++oi) {
                if (cb->getArgOperand(oi) == cur && !cb->doesNotCapture(oi)) {
                  return true;
                }
              }
            }
          }
        }
        return false;
      };

      auto has_preceding_impure_call = [&](llvm::CallInst* clob_ci) -> bool {
        llvm::BasicBlock* bb = clob_ci->getParent();
        for (auto it = bb->begin(); &*it != clob_ci; ++it) {
          auto* cb = llvm::dyn_cast<llvm::CallBase>(&*it);
          if (!cb || cb->getCalledFunction() == clob_fn) continue;
          if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
            if (ii->isLifetimeStartOrEnd()) continue;
          }
          if (!cb->doesNotAccessMemory() && !cb->onlyReadsMemory() && !cb->onlyAccessesInaccessibleMemory()) {
            return true;
          }
        }
        return false;
      };

      if (frame_escapes()) {
        std::vector<llvm::CallInst*> dead_clobbers;
        for (llvm::User* u : clob_fn->users()) {
          auto* ci = llvm::dyn_cast<llvm::CallInst>(u);
          if (!ci || ci->getFunction() != fn || ci->arg_size() < 1) continue;
          llvm::Value* base = ci->getArgOperand(0)->stripPointerCasts();
          while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
            base = gep->getPointerOperand()->stripPointerCasts();
          }
          if (base == frame_alloca && has_preceding_impure_call(ci)) {
            dead_clobbers.push_back(ci);
          }
        }
        for (llvm::CallInst* ci : dead_clobbers) {
          ci->eraseFromParent();
          ++changes;
        }
      }
    }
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

}  // namespace passes

}  // namespace karyo
