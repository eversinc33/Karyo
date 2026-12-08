#include "alloca_analysis.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace karyo::passes {

namespace {

bool is_int_or_intvec(llvm::Type* ty, uint32_t& out_bytes) {
  if (auto* it = llvm::dyn_cast<llvm::IntegerType>(ty)) {
    if (it->getBitWidth() >= 8 && (it->getBitWidth() % 8) == 0) {
      out_bytes = it->getBitWidth() / 8;
      return true;
    }
  } else if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    if (auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType())) {
      if (et->getBitWidth() >= 8 && (et->getBitWidth() % 8) == 0) {
        uint64_t bytes = (static_cast<uint64_t>(et->getBitWidth()) * vt->getNumElements()) / 8;
        if (bytes > std::numeric_limits<uint32_t>::max()) return false;
        out_bytes = static_cast<uint32_t>(bytes);
        return true;
      }
    }
  }
  return false;
}

}  // namespace

uint32_t split_overlapping_allocas(llvm::Module& mod) {
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;
  const unsigned va_md_kind = ctx.getMDKindID(intrinsics::kMdVa);
  llvm::Type* i8_ty = llvm::Type::getInt8Ty(ctx);
  llvm::Type* i64_ty = llvm::Type::getInt64Ty(ctx);
  llvm::Type* i128_ty = llvm::Type::getInt128Ty(ctx);
  auto* v2i64_ty = llvm::FixedVectorType::get(i64_ty, 2);

  std::vector<llvm::LoadInst*> loads_to_split;
  std::vector<llvm::StoreInst*> stores_to_split;

  AllocaAnalysisOptions opts;
  opts.require_constant_offsets = false;
  opts.allow_clobber_range = false;
  opts.allow_phi_select = false;
  opts.allow_mem_transfer = true;
  opts.check_access_in_bounds = false;

  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    for (llvm::Instruction& inst : fn.getEntryBlock()) {
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
      if (!ai || ai->getAddressSpace() != ir::kLocalAS) continue;

      AllocaSummary summary = analyze_static_alloca(ai, dl, opts);
      if (summary.escaped) continue;

      bool has_wide = false;
      bool has_narrow = false;
      std::vector<llvm::LoadInst*> ai_wide_loads;
      std::vector<llvm::StoreInst*> ai_wide_stores;

      for (const AllocaByteUse& use : summary.loads) {
        auto* ld = llvm::cast<llvm::LoadInst>(use.inst);
        llvm::Type* ty = ld->getType();
        if (ty == i128_ty || ty == v2i64_ty) {
          has_wide = true;
          ai_wide_loads.push_back(ld);
        } else if (ty->isIntegerTy() && ty->getIntegerBitWidth() <= 64) {
          has_narrow = true;
        }
      }
      for (const AllocaByteUse& use : summary.stores) {
        auto* st = llvm::cast<llvm::StoreInst>(use.inst);
        llvm::Type* ty = st->getValueOperand()->getType();
        if (ty == i128_ty || ty == v2i64_ty) {
          has_wide = true;
          ai_wide_stores.push_back(st);
        } else if (ty->isIntegerTy() && ty->getIntegerBitWidth() <= 64) {
          has_narrow = true;
        }
      }

      if (has_wide && has_narrow) {
        loads_to_split.insert(loads_to_split.end(), ai_wide_loads.begin(), ai_wide_loads.end());
        stores_to_split.insert(stores_to_split.end(), ai_wide_stores.begin(), ai_wide_stores.end());
      }
    }
  }

  uint32_t split_count = 0;
  for (llvm::LoadInst* ld : loads_to_split) {
    llvm::IRBuilder<> B(ld);
    llvm::MDNode* va_md = ld->getMetadata(va_md_kind);
    llvm::Value* p0 = ld->getPointerOperand();
    auto* lo = B.CreateAlignedLoad(i64_ty, p0, llvm::Align(1));
    if (va_md) lo->setMetadata(va_md_kind, va_md);
    llvm::Value* p1 = B.CreateInBoundsGEP(i8_ty, p0, llvm::ConstantInt::get(i64_ty, 8));
    auto* hi = B.CreateAlignedLoad(i64_ty, p1, llvm::Align(1));
    if (va_md) hi->setMetadata(va_md_kind, va_md);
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
    llvm::MDNode* va_md = st->getMetadata(va_md_kind);
    llvm::Value* val = st->getValueOperand();
    llvm::Value* p0 = st->getPointerOperand();
    llvm::Value* lo = nullptr;
    llvm::Value* hi = nullptr;
    if (val->getType() == i128_ty) {
      lo = B.CreateTrunc(val, i64_ty);
      hi = B.CreateTrunc(B.CreateLShr(val, llvm::ConstantInt::get(i128_ty, 64)), i64_ty);
    } else {
      lo = B.CreateExtractElement(val, uint64_t{0});
      hi = B.CreateExtractElement(val, uint64_t{1});
    }
    auto* s0 = B.CreateAlignedStore(lo, p0, llvm::Align(1));
    if (va_md) s0->setMetadata(va_md_kind, va_md);
    llvm::Value* p1 = B.CreateInBoundsGEP(i8_ty, p0, llvm::ConstantInt::get(i64_ty, 8));
    auto* s1 = B.CreateAlignedStore(hi, p1, llvm::Align(1));
    if (va_md) s1->setMetadata(va_md_kind, va_md);
    st->eraseFromParent();
    ++split_count;
  }

  return split_count;
}

uint32_t scalarize_small_byte_allocas(llvm::Module& mod, uint64_t max_bytes) {
  if (max_bytes == 0) return 0;
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;

  AllocaAnalysisOptions opts;
  opts.require_constant_offsets = true;
  opts.allow_clobber_range = false;
  opts.allow_phi_select = false;
  opts.allow_mem_transfer = false;
  opts.check_access_in_bounds = true;

  std::vector<AllocaSummary> plans;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    for (llvm::Instruction& inst : fn.getEntryBlock()) {
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
      if (!ai || !ai->isStaticAlloca() || !ai->getAllocatedType()->isAggregateType()) continue;
      std::optional<llvm::TypeSize> asz = ai->getAllocationSize(dl);
      if (!asz || asz->isScalable()) continue;
      uint64_t alloc_bytes = asz->getFixedValue();
      if (alloc_bytes == 0 || alloc_bytes > max_bytes) continue;

      AllocaSummary summary = analyze_static_alloca(ai, dl, opts);
      if (summary.escaped || summary.alloc_bytes == 0 || summary.alloc_bytes > max_bytes) continue;
      if (summary.loads.empty() && summary.stores.empty() && summary.memsets.empty()) continue;
      if (summary.loads.size() + summary.stores.size() > 128) continue;

      bool types_ok = true;
      for (const AllocaByteUse& use : summary.loads) {
        uint32_t sz = 0;
        if (!is_int_or_intvec(use.inst->getType(), sz) || sz != use.size) {
          types_ok = false;
          break;
        }
      }
      if (!types_ok) continue;

      for (const AllocaByteUse& use : summary.stores) {
        auto* si = llvm::cast<llvm::StoreInst>(use.inst);
        uint32_t sz = 0;
        if (!is_int_or_intvec(si->getValueOperand()->getType(), sz) || sz != use.size) {
          types_ok = false;
          break;
        }
      }
      if (!types_ok) continue;

      plans.push_back(std::move(summary));
    }
  }

  uint32_t scalarized = 0;
  for (AllocaSummary& plan : plans) {
    llvm::IRBuilder<> eb(plan.alloca_inst);
    llvm::Type* i8_ty = eb.getInt8Ty();
    std::vector<llvm::AllocaInst*> byte_ais(plan.alloc_bytes);
    for (uint64_t b = 0; b < plan.alloc_bytes; ++b) {
      byte_ais[b] = eb.CreateAlloca(i8_ty, nullptr);
    }

    for (const AllocaByteUse& use : plan.memsets) {
      auto* msi = llvm::cast<llvm::MemSetInst>(use.inst);
      llvm::IRBuilder<> B(msi);
      llvm::Value* v8 = msi->getValue();
      for (uint64_t b = 0; b < use.size; ++b) {
        B.CreateStore(v8, byte_ais[use.offset + b]);
      }
      msi->eraseFromParent();
    }

    auto store_scalar_bytes = [&](llvm::IRBuilder<>& B, llvm::Value* scalar, uint64_t base_off, uint32_t nbytes) {
      for (uint32_t b = 0; b < nbytes; ++b) {
        llvm::Value* bv = scalar;
        if (nbytes > 1) {
          if (b > 0) bv = B.CreateLShr(bv, b * 8);
          bv = B.CreateTrunc(bv, i8_ty);
        }
        B.CreateStore(bv, byte_ais[base_off + b]);
      }
    };

    auto load_scalar_bytes = [&](llvm::IRBuilder<>& B, uint64_t base_off, uint32_t nbytes) -> llvm::Value* {
      llvm::Type* dst_ty = B.getIntNTy(nbytes * 8);
      llvm::Value* acc = nullptr;
      for (uint32_t b = 0; b < nbytes; ++b) {
        llvm::Value* lb = B.CreateLoad(i8_ty, byte_ais[base_off + b]);
        if (nbytes == 1) {
          acc = lb;
        } else {
          llvm::Value* ext = B.CreateZExt(lb, dst_ty);
          if (b > 0) ext = B.CreateShl(ext, b * 8);
          acc = acc ? B.CreateOr(acc, ext) : ext;
        }
      }
      return acc;
    };

    for (const AllocaByteUse& use : plan.stores) {
      auto* si = llvm::cast<llvm::StoreInst>(use.inst);
      llvm::IRBuilder<> B(si);
      llvm::Value* val = si->getValueOperand();
      uint32_t sz = static_cast<uint32_t>(use.size);
      // Decompose vectors per-lane via extractelement instead of whole-vector bitcast,
      // which in LLVM IR poisons all bits if any single lane is poison.
      if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(val->getType())) {
        uint32_t num_elems = static_cast<uint32_t>(vt->getNumElements());
        uint32_t elem_bytes = sz / num_elems;
        for (uint32_t e = 0; e < num_elems; ++e) {
          llvm::Value* lane = B.CreateExtractElement(val, uint64_t{e});
          store_scalar_bytes(B, lane, use.offset + static_cast<uint64_t>(e) * elem_bytes, elem_bytes);
        }
      } else {
        store_scalar_bytes(B, val, use.offset, sz);
      }
      si->eraseFromParent();
    }

    for (const AllocaByteUse& use : plan.loads) {
      auto* li = llvm::cast<llvm::LoadInst>(use.inst);
      llvm::IRBuilder<> B(li);
      uint32_t sz = static_cast<uint32_t>(use.size);
      llvm::Value* repl = nullptr;
      if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(li->getType())) {
        uint32_t num_elems = static_cast<uint32_t>(vt->getNumElements());
        uint32_t elem_bytes = sz / num_elems;
        repl = llvm::PoisonValue::get(vt);
        for (uint32_t e = 0; e < num_elems; ++e) {
          llvm::Value* lane = load_scalar_bytes(B, use.offset + static_cast<uint64_t>(e) * elem_bytes, elem_bytes);
          repl = B.CreateInsertElement(repl, lane, uint64_t{e});
        }
      } else {
        repl = load_scalar_bytes(B, use.offset, sz);
      }
      li->replaceAllUsesWith(repl);
      li->eraseFromParent();
    }

    for (llvm::Instruction* ii : plan.lifetimes) {
      ii->eraseFromParent();
    }

    bool progress = true;
    while (progress) {
      progress = false;
      for (auto it = plan.ptr_ops.rbegin(); it != plan.ptr_ops.rend(); ++it) {
        if (*it && (*it)->use_empty()) {
          (*it)->eraseFromParent();
          *it = nullptr;
          progress = true;
        }
      }
    }

    if (plan.alloca_inst->use_empty()) {
      plan.alloca_inst->eraseFromParent();
    }
    ++scalarized;
  }

  return scalarized;
}

uint32_t scalarize_allocas(llvm::Module& mod, uint64_t max_bytes) {
  uint32_t changes = split_overlapping_allocas(mod);
  changes += scalarize_small_byte_allocas(mod, max_bytes);
  return changes;
}

}  // namespace karyo::passes
