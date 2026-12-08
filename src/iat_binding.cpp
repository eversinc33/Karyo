#include <karyo/iat_binding.hpp>

#include <karyo/win32_abi_db.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Operator.h>

#include <optional>
#include <utility>

namespace karyo {

namespace {

const llvm::Value* unwrap_trivial_target_value(const llvm::Value* cur, const llvm::DataLayout& dl, unsigned ptr_bits) {
  auto is_preserving_cast = [&](unsigned opcode, llvm::Type* src_ty, llvm::Type* dst_ty) -> bool {
    if (!src_ty || !dst_ty || src_ty->isVectorTy() || dst_ty->isVectorTy()) return false;
    switch (opcode) {
      case llvm::Instruction::BitCast:
        return true;
      case llvm::Instruction::IntToPtr:
        return src_ty->isIntegerTy() && src_ty->getIntegerBitWidth() >= ptr_bits && dst_ty->isPointerTy() &&
               dl.getPointerTypeSizeInBits(dst_ty) >= ptr_bits;
      case llvm::Instruction::PtrToInt:
        return src_ty->isPointerTy() && dl.getPointerTypeSizeInBits(src_ty) >= ptr_bits && dst_ty->isIntegerTy() &&
               dst_ty->getIntegerBitWidth() >= ptr_bits;
      case llvm::Instruction::ZExt:
      case llvm::Instruction::SExt:
        return src_ty->isIntegerTy() && src_ty->getIntegerBitWidth() >= ptr_bits;
      case llvm::Instruction::Trunc:
        return dst_ty->isIntegerTy() && dst_ty->getIntegerBitWidth() >= ptr_bits;
      default:
        return false;
    }
  };

  for (int depth = 0; depth < 16 && cur; ++depth) {
    if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
      if (is_preserving_cast(ci->getOpcode(), ci->getSrcTy(), ci->getDestTy())) {
        cur = ci->getOperand(0);
        continue;
      }
      break;
    }
    if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
      cur = fi->getOperand(0);
      continue;
    }
    if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      if (ce->getNumOperands() >= 1 &&
          is_preserving_cast(ce->getOpcode(), ce->getOperand(0)->getType(), ce->getType())) {
        cur = ce->getOperand(0);
        continue;
      }
      break;
    }
    break;
  }
  return cur;
}

}  // namespace

void populate_iat_bindings(const PEImage& img, std::unordered_map<VA, IATImportBinding>& synth_imports,
                           std::unordered_map<VA, IATImportBinding>& iat_imports) {
  const auto& imps = img.imports();
  for (size_t i = 0; i < imps.size(); ++i) {
    IATImportBinding b;
    b.dll = imps[i].dll;
    b.name = imps[i].name;
    b.iat_va = imps[i].iat_va;
    b.synth_va = PEImage::kSyntheticImportBase + i * PEImage::kSyntheticImportStride;
    b.stdcall_bytes = (img.arch() == Arch::X86) ? win32_stdcall_pop_bytes(imps[i].name) : 0;
    synth_imports[b.synth_va] = b;
    iat_imports[b.iat_va] = std::move(b);
  }
}

void populate_iat_bindings(const PEImage& img, LiftOptions& opts) {
  populate_iat_bindings(img, opts.synth_imports, opts.iat_imports);
}

ResolvedIATTarget resolve_iat_load_target(const llvm::Value* v, const llvm::DataLayout& dl, Arch arch,
                                          const std::unordered_map<VA, IATImportBinding>& iat_imports,
                                          const std::unordered_map<VA, IATImportBinding>& synth_imports) {
  if (!v || (iat_imports.empty() && synth_imports.empty())) return {};

  const uint32_t ptr_bytes = arch_ptr_size(arch);
  const unsigned ptr_bits = ptr_bytes * 8u;
  const VA ptr_mask = (arch == Arch::X86) ? VA{0xFFFFFFFFULL} : ~VA{0};

  const llvm::Value* base = unwrap_trivial_target_value(v, dl, ptr_bits);
  if (!base) return {};

  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(base)) {
    if (ci->getBitWidth() <= 64) {
      const VA sva = ci->getZExtValue() & ptr_mask;
      if (auto it = synth_imports.find(sva); it != synth_imports.end()) {
        return {&it->second, nullptr};
      }
    }
    return {};
  }

  const auto* ld = llvm::dyn_cast<llvm::LoadInst>(base);
  if (!ld || ld->getPointerAddressSpace() != kTargetAS || ld->isVolatile()) return {};
  const llvm::TypeSize store_sz = dl.getTypeStoreSize(ld->getType());
  if (store_sz.isScalable() || store_sz.getFixedValue() != ptr_bytes) return {};

  const unsigned idx_bits = dl.getIndexSizeInBits(kTargetAS);
  int64_t total_gep_off = 0;
  const llvm::Value* ptr = ld->getPointerOperand();
  for (int depth = 0; depth < 8 && ptr; ++depth) {
    if (const auto* bc = llvm::dyn_cast<llvm::BitCastInst>(ptr)) {
      ptr = bc->getOperand(0);
    } else if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(ptr)) {
      ptr = fi->getOperand(0);
    } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr);
               ce && ce->getOpcode() == llvm::Instruction::BitCast) {
      ptr = ce->getOperand(0);
    } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr)) {
      llvm::APInt gap(idx_bits, 0, true);
      if (!gep->accumulateConstantOffset(dl, gap) || !gap.isSignedIntN(64)) return {};
      if (__builtin_add_overflow(total_gep_off, gap.getSExtValue(), &total_gep_off)) return {};
      ptr = gep->getPointerOperand();
    } else {
      break;
    }
  }

  std::optional<VA> base_va;
  if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
      base_va = ci->getZExtValue();
    }
  } else if (const auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0)); ci && ci->getBitWidth() <= 64) {
      base_va = ci->getZExtValue();
    }
  }
  if (!base_va) return {};

  const VA slot_va = (*base_va + static_cast<uint64_t>(total_gep_off)) & ptr_mask;
  if (auto it = iat_imports.find(slot_va); it != iat_imports.end()) {
    return {&it->second, ld};
  }
  return {};
}

}  // namespace karyo
