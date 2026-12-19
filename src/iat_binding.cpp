#include <karyo/iat_binding.hpp>

#include <karyo/coff_symbols.hpp>
#include <karyo/ir_semantics.hpp>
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
    if (img.arch() == Arch::X86) {
      const DemangledCoffSymbol dem = demangle_coff_symbol(imps[i].name, Arch::X86);
      if (dem.stack_bytes) {
        b.is_fastcall = dem.is_fastcall;
        b.stdcall_bytes = dem.is_fastcall ? ((*dem.stack_bytes > 8u) ? (*dem.stack_bytes - 8u) : 0u) : *dem.stack_bytes;
      } else if (auto sig = lookup_win32_api(imps[i].name); sig && !sig->is_x64_only) {
        b.is_fastcall = sig->is_fastcall;
        b.stdcall_bytes = sig->x86_stdcall_pop_bytes();
      }
    }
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

  const llvm::Value* base = unwrap_trivial_target_value(v, dl, ptr_bits);
  if (!base) return {};

  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(base)) {
    if (ci->getValue().getActiveBits() <= 64) {
      const VA sva = ir::mask_va(ci->getZExtValue(), arch);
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

  const auto slot_va = ir::extract_const_target_va(ld->getPointerOperand(), dl, arch);
  if (!slot_va) return {};
  if (auto it = iat_imports.find(*slot_va); it != iat_imports.end()) {
    return {&it->second, ld};
  }
  return {};
}

}  // namespace karyo
