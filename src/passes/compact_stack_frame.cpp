#include <karyo/alloca_analysis.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_compat.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::passes {

namespace {

std::optional<uint64_t> get_static_byte_array_size(const llvm::AllocaInst* ai) {
  if (!ai || !ai->isStaticAlloca() || ai->getAddressSpace() != ir::kLocalAS) return std::nullopt;
  const auto* cnt_ci = llvm::dyn_cast<llvm::ConstantInt>(ai->getArraySize());
  if (!cnt_ci || cnt_ci->getValue().getActiveBits() > 64) return std::nullopt;
  const uint64_t cnt = cnt_ci->getZExtValue();
  if (cnt == 0) return std::nullopt;
  llvm::Type* alloc_ty = ai->getAllocatedType();
  if (auto* arr_ty = llvm::dyn_cast<llvm::ArrayType>(alloc_ty)) {
    if (!arr_ty->getElementType()->isIntegerTy(8) || cnt != 1) return std::nullopt;
    const uint64_t n = arr_ty->getNumElements();
    return (n > 0) ? std::optional<uint64_t>(n) : std::nullopt;
  }
  if (alloc_ty->isIntegerTy(8)) {
    return cnt;
  }
  return std::nullopt;
}

llvm::AllocaInst* find_entry_byte_array_alloca(llvm::Function& fn, llvm::StringRef name) {
  if (name.empty() || fn.empty()) return nullptr;
  for (llvm::Instruction& I : fn.getEntryBlock()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == name) {
      if (get_static_byte_array_size(ai).has_value()) {
        return ai;
      }
    }
  }
  return nullptr;
}

llvm::AllocaInst* find_default_stack_alloca(llvm::Function& fn) {
  if (auto* ai = find_entry_byte_array_alloca(fn, "karyo_cstack")) return ai;
  return find_entry_byte_array_alloca(fn, "karyo_cstack_frame");
}

}  // namespace

StackCompactionResult compact_stack_frame_in_func(llvm::Function& fn, Arch arch, const StackCompactionOptions& opts) {
  StackCompactionResult result;
  llvm::Module* mod = fn.getParent();
  if (!mod || fn.isDeclaration() || fn.empty()) return result;

  llvm::AllocaInst* stk_alloca = opts.target_alloca_name.empty()
                                     ? find_default_stack_alloca(fn)
                                     : find_entry_byte_array_alloca(fn, opts.target_alloca_name);
  if (!stk_alloca) return result;

  const std::string old_stk_name = stk_alloca->getName().str();
  if (opts.target_alloca_name.empty() && old_stk_name != "karyo_cstack" && old_stk_name != "karyo_cstack_frame") {
    return result;
  }

  const auto stk_size_opt = get_static_byte_array_size(stk_alloca);
  if (!stk_size_opt || *stk_size_opt == 0) return result;
  const uint64_t stk_size = *stk_size_opt;

  const uint32_t ptr_bytes = arch_ptr_size(arch);
  const uint32_t ptr_bits = ptr_bytes * 8u;
  llvm::LLVMContext& lctx = mod->getContext();
  const llvm::DataLayout& dl = mod->getDataLayout();

  const uint64_t req_align = std::max<uint64_t>(16ULL, stk_alloca->getAlign().value());
  if ((req_align & (req_align - 1ULL)) != 0 || req_align > stk_size) return result;
  const uint64_t align_mask = ~(req_align - 1ULL);

  auto* i8_ty = llvm::Type::getInt8Ty(lctx);
  auto* clob_fn = mod->getFunction(intrinsics::kClobberRange);
  const llvm::Function* entry_reg_fn = mod->getFunction(intrinsics::kEntryReg);

  auto check_bounded_range = [&](const llvm::ConstantRange& r, uint64_t limit) -> bool {
    return !r.isEmptySet() && !r.isFullSet() && !r.isWrappedSet() && !r.getSignedMin().isNegative() &&
           r.getUnsignedMax().ule(limit);
  };

  auto analyze_gep_range = [&](llvm::GetElementPtrInst* gep, const llvm::ConstantRange& base_r,
                               llvm::ConstantRange& out_r, bool& out_is_const, uint64_t& out_const_off,
                               bool base_is_const, uint64_t base_const_off, llvm::Value*& out_dyn_idx,
                               uint64_t& out_dyn_stride) -> bool {
    out_dyn_idx = nullptr;
    out_dyn_stride = 0;
    if (gep->getType()->isVectorTy()) return false;
    const unsigned idx_bits = base_r.getBitWidth();
    llvm::APInt ap = ir::gep_offset_apint(dl, gep);
    if (gep->accumulateConstantOffset(dl, ap)) {
      if (ap.getSignificantBits() > 64) return false;
      const int64_t off = ap.getSExtValue();
      if (!ir::alloca_range_in_index_bounds(stk_alloca, 0, stk_size, dl)) return false;
      const int64_t slimit = static_cast<int64_t>(stk_size);
      if (off < -slimit || off > slimit) return false;
      llvm::ConstantRange delta(llvm::APInt(idx_bits, static_cast<uint64_t>(off), /*isSigned=*/true));
      out_r = base_r.add(delta);
      out_is_const = base_is_const;
      if (base_is_const) {
        if (off < 0) {
          const uint64_t neg = static_cast<uint64_t>(-off);
          if (neg > base_const_off) return false;
          out_const_off = base_const_off - neg;
        } else {
          const uint64_t pos = static_cast<uint64_t>(off);
          if (pos > stk_size - base_const_off) return false;
          out_const_off = base_const_off + pos;
        }
      }
      return check_bounded_range(out_r, stk_size);
    }

    llvm::Value* dyn_idx = nullptr;
    uint64_t dyn_stride = 0;
    if (gep->getNumIndices() == 1 && gep->getOperand(1)->getType()->isIntegerTy()) {
      llvm::TypeSize tsz = dl.getTypeAllocSize(gep->getSourceElementType());
      if (!tsz.isScalable() && tsz.getFixedValue() > 0) {
        dyn_idx = gep->getOperand(1);
        dyn_stride = tsz.getFixedValue();
      }
    } else if (gep->getNumIndices() == 2) {
      if (auto* arr_ty = llvm::dyn_cast<llvm::ArrayType>(gep->getSourceElementType())) {
        if (auto* idx0 = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1));
            idx0 && idx0->isZero() && gep->getOperand(2)->getType()->isIntegerTy()) {
          llvm::TypeSize tsz = dl.getTypeAllocSize(arr_ty->getElementType());
          if (!tsz.isScalable() && tsz.getFixedValue() > 0) {
            dyn_idx = gep->getOperand(2);
            dyn_stride = tsz.getFixedValue();
          }
        }
      }
    }
    if (dyn_idx && dyn_stride > 0) {
      llvm::ConstantRange r = ir::compute_value_range_native(dyn_idx, dl, 8, nullptr, gep->getParent());
      if (r.isEmptySet() || r.isFullSet()) return false;
      const unsigned gep_idx_bits = dl.getIndexTypeSizeInBits(gep->getType());
      if (gep_idx_bits == 0 || gep_idx_bits > 64) return false;
      if (r.getBitWidth() < gep_idx_bits) {
        r = r.signExtend(gep_idx_bits);
      } else if (r.getBitWidth() > gep_idx_bits) {
        r = r.truncate(gep_idx_bits);
      }
      if (r.isEmptySet() || r.isFullSet() || r.isSignWrappedSet()) return false;
      if (!ir::alloca_range_in_index_bounds(stk_alloca, 0, stk_size, dl)) return false;
      const llvm::APInt smin128 = r.getSignedMin().sext(128);
      const llvm::APInt smax128 = r.getSignedMax().sext(128);
      const llvm::APInt stride128(128, dyn_stride);
      const llvm::APInt prod_lo = smin128 * stride128;
      const llvm::APInt prod_hi = smax128 * stride128;
      const llvm::APInt limit128(128, stk_size);
      const llvm::APInt neg_limit128 = -limit128;
      if (prod_lo.slt(neg_limit128) || prod_hi.sgt(limit128)) return false;
      const llvm::APInt res_lo = llvm::APInt(128, base_r.getUnsignedMin().getZExtValue()) + prod_lo;
      const llvm::APInt res_hi = llvm::APInt(128, base_r.getUnsignedMax().getZExtValue()) + prod_hi;
      if (res_lo.isNegative() || res_hi.ugt(limit128)) return false;
      out_r = llvm::ConstantRange(res_lo.trunc(idx_bits), res_hi.trunc(idx_bits) + 1);
      out_is_const = false;
      out_const_off = 0;
      out_dyn_idx = dyn_idx;
      out_dyn_stride = dyn_stride;
      return check_bounded_range(out_r, stk_size);
    }
    return false;
  };

  auto is_entry_reg_spill = [&](const llvm::StoreInst* si, uint64_t lo, uint64_t hi) -> bool {
    if (!entry_reg_fn || si->isVolatile() || si->isAtomic() || (hi - lo) != ptr_bytes) return false;
    const llvm::Value* v = si->getValueOperand();
    for (int d = 0; d < 6; ++d) {
      if (auto* ci = llvm::dyn_cast<llvm::CallInst>(v); ci && ci->getCalledFunction() == entry_reg_fn) {
        return true;
      }
      if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(v)) {
        v = bc->getOperand(0);
      } else if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
        v = fr->getOperand(0);
      } else {
        break;
      }
    }
    return false;
  };

  // Phase 1: Complete pointer-domain inventory starting from `stk_alloca`.
  struct PtrWorkItem {
    llvm::Value* ptr = nullptr;
    bool is_const = true;
    uint64_t const_off = 0;
    llvm::ConstantRange range;
  };
  struct DynGepInfo {
    llvm::GetElementPtrInst* gep = nullptr;
    uint64_t parent_const_off = 0;
    llvm::Value* dyn_idx = nullptr;
    uint64_t dyn_stride = 1;
    llvm::ConstantRange range;
  };
  struct PtiRootInfo {
    llvm::PtrToIntInst* pti = nullptr;
    bool is_const = true;
    uint64_t const_off = 0;
    llvm::ConstantRange range;
  };
  struct DirectPtrEscape {
    llvm::CallInst* ci = nullptr;
    unsigned op_idx = 0;
    bool is_const = true;
    uint64_t const_off = 0;
    llvm::ConstantRange range;
  };
  struct SelectArmInfo {
    bool resolved = false;
    bool is_const = false;
    uint64_t const_off = 0;
    llvm::ConstantRange range{64, false};
  };
  struct SelectPtrInfo {
    llvm::SelectInst* sel = nullptr;
    SelectArmInfo arms[2];
  };
  struct NullCmpInfo {
    llvm::ICmpInst* ic = nullptr;
    unsigned op_idx = 0;
  };
  struct MemAccess {
    enum class Kind : uint8_t { Load, Store, MemSet, ClobberRange, MemTransferWrite, MemTransferRead };
    Kind kind = Kind::Load;
    llvm::Instruction* inst = nullptr;
    bool is_const = true;
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool is_entry_reg_store = false;
  };

  std::vector<llvm::MemSetInst*> whole_memsets;
  std::vector<llvm::IntrinsicInst*> whole_lifetimes;
  std::vector<llvm::Instruction*> zero_len_mem_intrinsics;
  llvm::DenseSet<const llvm::Instruction*> zero_len_mem_seen;
  llvm::DenseSet<const llvm::Instruction*> stk_mem_write_intrinsics;
  llvm::DenseSet<const llvm::Instruction*> stk_mem_read_intrinsics;
  llvm::DenseSet<const llvm::Instruction*> tracked_stk_mem_insts;
  std::vector<llvm::Instruction*> dead_ptr_casts_or_geps;
  std::vector<DynGepInfo> root_dyn_geps;
  std::vector<std::pair<llvm::GetElementPtrInst*, llvm::ConstantRange>> dyn_gep_ranges;
  bool has_any_dyn_gep = false;
  uint64_t dyn_gep_min = stk_size;
  uint64_t dyn_gep_max = 0;
  std::vector<PtiRootInfo> pti_roots;
  std::vector<DirectPtrEscape> direct_ptr_escapes;
  std::vector<SelectPtrInfo> select_infos;
  std::unordered_map<llvm::SelectInst*, size_t> select_idx_map;
  std::vector<NullCmpInfo> null_cmps;
  std::vector<MemAccess> mem_accesses;
  std::unordered_map<const llvm::LoadInst*, size_t> load_idx_map;
  std::unordered_map<const llvm::StoreInst*, size_t> const_store_idx_map;

  std::vector<PtrWorkItem> ptr_work{{stk_alloca, true, 0, llvm::ConstantRange(llvm::APInt(64, 0))}};
  llvm::DenseSet<const llvm::Value*> seen_ptrs{stk_alloca};

  while (!ptr_work.empty()) {
    PtrWorkItem cur = std::move(ptr_work.back());
    ptr_work.pop_back();
    if (cur.ptr != stk_alloca &&
        (llvm::isa<llvm::GetElementPtrInst>(cur.ptr) || llvm::isa<llvm::BitCastInst>(cur.ptr))) {
      if (cur.is_const) {
        dead_ptr_casts_or_geps.push_back(llvm::cast<llvm::Instruction>(cur.ptr));
      }
    }

    for (llvm::Use& use : cur.ptr->uses()) {
      llvm::User* u = use.getUser();
      const unsigned op_no = use.getOperandNo();
      if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(u)) {
        if (op_no != 0) return result;
        llvm::ConstantRange next_r(64, false);
        bool next_const = false;
        uint64_t next_off = 0;
        llvm::Value* dyn_idx = nullptr;
        uint64_t dyn_stride = 0;
        if (!analyze_gep_range(gep, cur.range, next_r, next_const, next_off, cur.is_const, cur.const_off, dyn_idx,
                               dyn_stride)) {
          return result;
        }
        if (!next_const) {
          has_any_dyn_gep = true;
          dyn_gep_ranges.emplace_back(gep, next_r);
          bool only_ptr_arith_users = !gep->use_empty();
          for (const llvm::User* gu : gep->users()) {
            if (!llvm::isa<llvm::GetElementPtrInst>(gu)) {
              only_ptr_arith_users = false;
              break;
            }
          }
          if (!only_ptr_arith_users) {
            dyn_gep_min = std::min<uint64_t>(dyn_gep_min, next_r.getUnsignedMin().getZExtValue());
            dyn_gep_max = std::max<uint64_t>(dyn_gep_max, next_r.getUnsignedMax().getZExtValue());
          }
        }
        if (cur.is_const && !next_const) {
          root_dyn_geps.push_back(DynGepInfo{gep, cur.const_off, dyn_idx, dyn_stride, next_r});
        }
        if (seen_ptrs.insert(gep).second) {
          ptr_work.push_back(PtrWorkItem{gep, next_const, next_off, std::move(next_r)});
        }
      } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(u)) {
        if (seen_ptrs.insert(bc).second) {
          ptr_work.push_back(PtrWorkItem{bc, cur.is_const, cur.const_off, cur.range});
        }
      } else if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(u)) {
        if (!ir::is_full_width_ptrtoint(pti, dl)) return result;
        llvm::ConstantRange pti_r = cur.range;
        if (pti_r.getBitWidth() != ptr_bits) {
          pti_r = pti_r.truncate(ptr_bits);
        }
        pti_roots.push_back(PtiRootInfo{pti, cur.is_const, cur.const_off, std::move(pti_r)});
      } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(u)) {
        if (!sel->getCondition()->getType()->isIntegerTy(1) || (op_no != 1 && op_no != 2)) return result;
        auto [sit, inserted] = select_idx_map.try_emplace(sel, select_infos.size());
        if (inserted) {
          select_infos.push_back(SelectPtrInfo{sel, {}});
        }
        SelectPtrInfo& sinfo = select_infos[sit->second];
        const unsigned arm_idx = (op_no == 1) ? 0u : 1u;
        sinfo.arms[arm_idx] = SelectArmInfo{true, cur.is_const, cur.const_off, cur.range};
        if (sinfo.arms[0].resolved && sinfo.arms[1].resolved) {
          llvm::ConstantRange union_r = sinfo.arms[0].range.unionWith(sinfo.arms[1].range);
          if (!check_bounded_range(union_r, stk_size)) return result;
          has_any_dyn_gep = true;
          dyn_gep_min = std::min<uint64_t>(dyn_gep_min, union_r.getUnsignedMin().getZExtValue());
          dyn_gep_max = std::max<uint64_t>(dyn_gep_max, union_r.getUnsignedMax().getZExtValue());
          if (seen_ptrs.insert(sel).second) {
            ptr_work.push_back(PtrWorkItem{sel, /*is_const=*/false, /*const_off=*/0, std::move(union_r)});
          }
        }
      } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(u)) {
        if (op_no > 1) return result;
        llvm::Value* other = ic->getOperand(1u - op_no);
        const bool safe_null_cmp =
            cur.is_const ? ir::is_pure_non_escaping_alloca_null_check(ic, stk_alloca, dl)
                         : (!llvm::NullPointerIsDefined(&fn, stk_alloca->getAddressSpace()) && ic->isEquality() &&
                            llvm::isa<llvm::ConstantPointerNull>(other) && cur.range.getUnsignedMax().ult(stk_size));
        if (safe_null_cmp) {
          null_cmps.push_back(NullCmpInfo{ic, op_no});
        } else {
          return result;
        }
      } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
        if (op_no != 0 || msi->isVolatile()) return result;
        auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
        if (!len_ci || len_ci->getBitWidth() > 64) return result;
        const uint64_t len = len_ci->getZExtValue();
        stk_mem_write_intrinsics.insert(msi);
        tracked_stk_mem_insts.insert(msi);
        if (len == 0) {
          if (zero_len_mem_seen.insert(msi).second) {
            zero_len_mem_intrinsics.push_back(msi);
          }
          continue;
        }
        if (cur.is_const && cur.const_off == 0 && len == stk_size && msi->getParent() == &fn.getEntryBlock()) {
          if (auto* vci = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue()); vci && vci->isZero()) {
            whole_memsets.push_back(msi);
            continue;
          }
        }
        const uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
        const uint64_t max_base = cur.is_const ? cur.const_off : cur.range.getUnsignedMax().getZExtValue();
        if (len > stk_size || max_base > stk_size - len) return result;
        const uint64_t hi = max_base + len;
        mem_accesses.push_back(MemAccess{MemAccess::Kind::MemSet, msi, cur.is_const, lo, hi, false});
      } else if (auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(u)) {
        if ((op_no != 0 && op_no != 1) || mti->isVolatile()) return result;
        auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(mti->getLength());
        if (!len_ci || len_ci->getBitWidth() > 64) return result;
        const uint64_t len = len_ci->getZExtValue();
        if (op_no == 0) stk_mem_write_intrinsics.insert(mti);
        if (op_no == 1) stk_mem_read_intrinsics.insert(mti);
        tracked_stk_mem_insts.insert(mti);
        if (len == 0) {
          if (zero_len_mem_seen.insert(mti).second) {
            zero_len_mem_intrinsics.push_back(mti);
          }
          continue;
        }
        const uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
        const uint64_t max_base = cur.is_const ? cur.const_off : cur.range.getUnsignedMax().getZExtValue();
        if (len > stk_size || max_base > stk_size - len) return result;
        const uint64_t hi = max_base + len;
        const MemAccess::Kind mkind =
            (op_no == 0) ? MemAccess::Kind::MemTransferWrite : MemAccess::Kind::MemTransferRead;
        mem_accesses.push_back(MemAccess{mkind, mti, cur.is_const, lo, hi, false});
      } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u);
                 ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                        ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end)) {
        if (llvm_compat::lifetime_ptr_arg(ii) != cur.ptr || !cur.is_const || cur.const_off != 0) return result;
        if (llvm::Value* sz_v = llvm_compat::lifetime_size_arg(ii)) {
          auto* sz_ci = llvm::dyn_cast<llvm::ConstantInt>(sz_v);
          if (!sz_ci || sz_ci->getBitWidth() > 64) return result;
          if (!sz_ci->isMinusOne() && sz_ci->getZExtValue() != stk_size) return result;
        }
        whole_lifetimes.push_back(ii);
      } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(u)) {
        if (op_no != llvm::LoadInst::getPointerOperandIndex()) return result;
        llvm::TypeSize tsz = dl.getTypeStoreSize(li->getType());
        if (tsz.isScalable() || tsz.getFixedValue() == 0) return result;
        const uint64_t bytes = tsz.getFixedValue();
        const uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
        const uint64_t max_base = cur.is_const ? cur.const_off : cur.range.getUnsignedMax().getZExtValue();
        if (bytes > stk_size || max_base > stk_size - bytes) return result;
        const uint64_t hi = max_base + bytes;
        const size_t idx = mem_accesses.size();
        mem_accesses.push_back(MemAccess{MemAccess::Kind::Load, li, cur.is_const, lo, hi, false});
        tracked_stk_mem_insts.insert(li);
        load_idx_map[li] = idx;
      } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(u)) {
        if (op_no != llvm::StoreInst::getPointerOperandIndex()) return result;
        llvm::TypeSize tsz = dl.getTypeStoreSize(si->getValueOperand()->getType());
        if (tsz.isScalable() || tsz.getFixedValue() == 0) return result;
        const uint64_t bytes = tsz.getFixedValue();
        const uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
        const uint64_t max_base = cur.is_const ? cur.const_off : cur.range.getUnsignedMax().getZExtValue();
        if (bytes > stk_size || max_base > stk_size - bytes) return result;
        const uint64_t hi = max_base + bytes;
        const bool is_ereg = cur.is_const && is_entry_reg_spill(si, lo, hi);
        const size_t idx = mem_accesses.size();
        mem_accesses.push_back(MemAccess{MemAccess::Kind::Store, si, cur.is_const, lo, hi, is_ereg});
        tracked_stk_mem_insts.insert(si);
        if (cur.is_const) const_store_idx_map[si] = idx;
      } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(u)) {
        if (clob_fn && ci->getCalledFunction() == clob_fn) {
          if (ci->arg_size() < 2 || op_no != 0) return result;
          auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(1));
          if (!len_ci || len_ci->getBitWidth() > 64) return result;
          const uint64_t len = len_ci->getZExtValue();
          const uint64_t lo = cur.is_const ? cur.const_off : cur.range.getUnsignedMin().getZExtValue();
          const uint64_t max_base = cur.is_const ? cur.const_off : cur.range.getUnsignedMax().getZExtValue();
          if (len > stk_size || max_base > stk_size - len) return result;
          const uint64_t hi = max_base + len;
          mem_accesses.push_back(MemAccess{MemAccess::Kind::ClobberRange, ci, cur.is_const, lo, hi, false});
          tracked_stk_mem_insts.insert(ci);
        } else if (!llvm::isa<llvm::IntrinsicInst>(ci) && !ci->isCallee(&use) && op_no < ci->arg_size()) {
          direct_ptr_escapes.push_back(DirectPtrEscape{ci, op_no, cur.is_const, cur.const_off, cur.range});
        } else {
          return result;
        }
      } else {
        return result;
      }
    }
  }

  for (const SelectPtrInfo& sinfo : select_infos) {
    if (!sinfo.arms[0].resolved || !sinfo.arms[1].resolved) return result;
  }

  std::vector<size_t> load_indices;
  std::vector<size_t> non_store_indices;
  std::vector<size_t> read_or_clobber_indices;
  std::vector<size_t> mem_transfer_read_indices;
  load_indices.reserve(mem_accesses.size());
  non_store_indices.reserve(mem_accesses.size());
  read_or_clobber_indices.reserve(mem_accesses.size());
  for (size_t i = 0; i < mem_accesses.size(); ++i) {
    const auto k = mem_accesses[i].kind;
    if (k == MemAccess::Kind::Load) load_indices.push_back(i);
    if (k == MemAccess::Kind::MemTransferRead) mem_transfer_read_indices.push_back(i);
    if (k != MemAccess::Kind::Store) non_store_indices.push_back(i);
    if (k == MemAccess::Kind::Load || k == MemAccess::Kind::ClobberRange || k == MemAccess::Kind::MemTransferRead) {
      read_or_clobber_indices.push_back(i);
    }
  }

  // Phase 2: Integer-domain escape & self-store classification from every `PtrToIntInst`.
  using IntRange = std::optional<llvm::ConstantRange>;
  struct SelfStore {
    llvm::StoreInst* si = nullptr;
    uint64_t slot_lo = 0;
    uint64_t slot_hi = 0;
    IntRange val_range;
  };
  struct TrackedSelfReload {
    llvm::StoreInst* si = nullptr;
    llvm::Instruction* ld = nullptr;
    uint64_t slot_lo = 0;
    uint64_t slot_hi = 0;
  };
  struct ItpReadInfo {
    llvm::LoadInst* ld = nullptr;
    uint64_t lo = 0;
    uint64_t hi = 0;
  };
  struct EscapeSinkInfo {
    const llvm::Instruction* inst = nullptr;
    uint64_t min_off = 0;
  };

  bool has_real_escape = false;
  bool has_unbounded_escape = false;
  uint64_t esc_lo = stk_size;
  uint64_t esc_hi = 0;
  std::vector<SelfStore> self_stores;
  std::unordered_map<llvm::StoreInst*, size_t> self_store_map;
  std::vector<TrackedSelfReload> tracked_self_reloads;
  std::vector<ItpReadInfo> itp_reads;
  llvm::DenseSet<const llvm::LoadInst*> itp_read_set;
  std::vector<EscapeSinkInfo> escape_sinks;

  auto try_bounded_range = [&](const llvm::ConstantRange& r) -> IntRange {
    if (r.isEmptySet() || r.isFullSet() || r.isWrappedSet() || r.getSignedMin().isNegative() ||
        r.getUnsignedMax().ugt(stk_size)) {
      return std::nullopt;
    }
    return r;
  };

  auto record_escape = [&](const IntRange& r, const llvm::Instruction* sink_inst = nullptr) {
    has_real_escape = true;
    if (!r.has_value() || !try_bounded_range(*r).has_value()) {
      has_unbounded_escape = true;
      escape_sinks.push_back(EscapeSinkInfo{sink_inst, 0});
      return;
    }
    const uint64_t umin = r->getUnsignedMin().getZExtValue();
    const uint64_t umax = r->getUnsignedMax().getZExtValue();
    const uint64_t uend = (umax < stk_size) ? (umax + 1ULL) : stk_size;
    esc_lo = std::min<uint64_t>(esc_lo, umin);
    esc_hi = std::max<uint64_t>(esc_hi, uend);
    escape_sinks.push_back(EscapeSinkInfo{sink_inst, umin});
  };

  for (const DirectPtrEscape& dpe : direct_ptr_escapes) {
    record_escape(dpe.range, dpe.ci);
  }

  std::vector<std::pair<llvm::Value*, IntRange>> int_work;
  llvm::DenseMap<const llvm::Value*, std::pair<bool, IntRange>> int_seen;
  llvm::DenseMap<const llvm::Value*, unsigned> int_widen_count;

  auto push_int = [&](llvm::Value* v, const IntRange& rng) {
    auto it = int_seen.find(v);
    if (it == int_seen.end()) {
      int_seen.try_emplace(v, std::make_pair(true, rng));
      int_work.emplace_back(v, rng);
      return;
    }
    if (!it->second.second.has_value()) return;
    if (!rng.has_value()) {
      it->second.second = std::nullopt;
      int_work.emplace_back(v, std::nullopt);
      return;
    }
    if (it->second.second->getBitWidth() == rng->getBitWidth()) {
      IntRange merged = try_bounded_range(it->second.second->unionWith(*rng));
      if (!merged.has_value()) {
        it->second.second = std::nullopt;
        int_work.emplace_back(v, std::nullopt);
      } else if (*merged != *it->second.second) {
        if (++int_widen_count[v] > 8) {
          it->second.second = std::nullopt;
          int_work.emplace_back(v, std::nullopt);
        } else {
          it->second.second = merged;
          int_work.emplace_back(v, merged);
        }
      }
    } else {
      it->second.second = std::nullopt;
      int_work.emplace_back(v, std::nullopt);
    }
  };

  for (const PtiRootInfo& pr : pti_roots) {
    if (pr.pti->use_empty()) continue;
    push_int(pr.pti, pr.range);
  }

  ir::CfgReachabilityCache cfg_reach;
  const uint64_t max_align_mask = std::min<uint64_t>(stk_alloca->getAlign().value(), 16ULL);
  bool has_zext_widening = false;
  std::vector<std::pair<llvm::IntToPtrInst*, const llvm::Value*>> bounded_itp_load_ptrs;
  llvm::DenseSet<const llvm::LoadInst*> itp_reloaded_pushed;

  do {
    while (!int_work.empty()) {
      auto [cur_i, cur_r] = std::move(int_work.back());
      int_work.pop_back();
      for (llvm::User* iu : cur_i->users()) {
        auto* inst = llvm::dyn_cast<llvm::Instruction>(iu);
        if (!inst) {
          record_escape(std::nullopt);
          continue;
        }
        if (inst->use_empty() && !inst->mayHaveSideEffects() && !inst->isTerminator()) continue;

        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
          IntRange out_r = std::nullopt;
          if (cur_r.has_value() && bo->getType()->isIntegerTy() && try_bounded_range(*cur_r).has_value()) {
            const unsigned bw = cur_r->getBitWidth();
            const bool is_add_like =
                bo->getOpcode() == llvm::Instruction::Add ||
                (bo->getOpcode() == llvm::Instruction::Or && llvm::isa<llvm::PossiblyDisjointInst>(bo) &&
                 llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
            if (is_add_like && !(bo->getOperand(0) == cur_i && bo->getOperand(1) == cur_i)) {
              llvm::Value* other = (bo->getOperand(0) == cur_i) ? bo->getOperand(1) : bo->getOperand(0);
              llvm::ConstantRange orng = ir::compute_value_range_native(other, dl, 8, nullptr, bo->getParent());
              if (!orng.isEmptySet() && !orng.isFullSet()) {
                if (orng.getBitWidth() != bw) orng = orng.sextOrTrunc(bw);
                out_r = try_bounded_range(cur_r->add(orng));
              }
            } else if (bo->getOpcode() == llvm::Instruction::Sub && bo->getOperand(0) == cur_i &&
                       bo->getOperand(1) != cur_i) {
              llvm::ConstantRange orng =
                  ir::compute_value_range_native(bo->getOperand(1), dl, 8, nullptr, bo->getParent());
              if (!orng.isEmptySet() && !orng.isFullSet()) {
                if (orng.getBitWidth() != bw) orng = orng.sextOrTrunc(bw);
                out_r = try_bounded_range(cur_r->sub(orng));
              }
            } else if (bo->getOpcode() == llvm::Instruction::And &&
                       !(bo->getOperand(0) == cur_i && bo->getOperand(1) == cur_i) && bw <= 64) {
              llvm::Value* other = (bo->getOperand(0) == cur_i) ? bo->getOperand(1) : bo->getOperand(0);
              if (auto* mci = llvm::dyn_cast<llvm::ConstantInt>(other); mci && mci->getBitWidth() <= 64) {
                const uint64_t all_ones = ir::low_mask_u64(bw);
                const uint64_t m = mci->getZExtValue() & all_ones;
                const uint64_t cleared = (~m) & all_ones;
                if (cleared != 0 && cleared < max_align_mask && (cleared & (cleared + 1ULL)) == 0) {
                  const uint64_t lo = cur_r->getUnsignedMin().getZExtValue() & m;
                  const uint64_t hi = cur_r->getUnsignedMax().getZExtValue() & m;
                  if (lo <= hi && hi <= stk_size && hi < all_ones) {
                    out_r = try_bounded_range(llvm::ConstantRange(llvm::APInt(bw, lo), llvm::APInt(bw, hi + 1ULL)));
                  }
                }
              }
            }
          }
          push_int(bo, out_r);
        } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(inst)) {
          auto opc = ci->getOpcode();
          if (opc == llvm::Instruction::ZExt) {
            IntRange out_r = std::nullopt;
            if (cur_r.has_value() && ci->getSrcTy()->isIntegerTy() && ci->getDestTy()->isIntegerTy() &&
                try_bounded_range(*cur_r).has_value()) {
              const unsigned src_bw = ci->getSrcTy()->getIntegerBitWidth();
              const unsigned dst_bw = ci->getDestTy()->getIntegerBitWidth();
              if (cur_r->getBitWidth() == src_bw && src_bw == ptr_bits && dst_bw <= 64) {
                out_r = try_bounded_range(cur_r->zeroExtend(dst_bw));
                if (out_r.has_value() && dst_bw > src_bw) has_zext_widening = true;
              }
            }
            push_int(ci, out_r);
          } else if (opc == llvm::Instruction::Trunc) {
            IntRange out_r = std::nullopt;
            if (cur_r.has_value() && ci->getSrcTy()->isIntegerTy() && ci->getDestTy()->isIntegerTy() &&
                try_bounded_range(*cur_r).has_value()) {
              const unsigned dst_bw = ci->getDestTy()->getIntegerBitWidth();
              if (dst_bw == ptr_bits && cur_r->getBitWidth() > dst_bw) {
                out_r = try_bounded_range(cur_r->truncate(dst_bw));
              }
            }
            push_int(ci, out_r);
          } else if (opc == llvm::Instruction::SExt || opc == llvm::Instruction::BitCast) {
            push_int(ci, std::nullopt);
          } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ci)) {
            bool direct_mem_only = true;
            uint64_t max_access_bytes = 0;
            llvm::SmallVector<std::pair<llvm::LoadInst*, uint64_t>, 4> local_itp_loads;
            for (const llvm::User* pu : itp->users()) {
              llvm::Type* access_ty = nullptr;
              if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(pu); li && li->getPointerOperand() == itp) {
                access_ty = li->getType();
              } else if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(pu);
                         si && si->getPointerOperand() == itp && si->getValueOperand() != itp) {
                access_ty = si->getValueOperand()->getType();
              } else {
                direct_mem_only = false;
                break;
              }
              const llvm::TypeSize tsz = dl.getTypeStoreSize(access_ty);
              if (tsz.isScalable() || tsz.getFixedValue() == 0) {
                direct_mem_only = false;
                break;
              }
              const uint64_t abytes = tsz.getFixedValue();
              max_access_bytes = std::max<uint64_t>(max_access_bytes, abytes);
              if (auto* li = llvm::dyn_cast<llvm::LoadInst>(const_cast<llvm::User*>(pu))) {
                local_itp_loads.emplace_back(li, abytes);
              }
            }
            if (!direct_mem_only || !cur_r.has_value() || !try_bounded_range(*cur_r).has_value() ||
                max_access_bytes > stk_size || cur_r->getUnsignedMax().getZExtValue() > stk_size - max_access_bytes) {
              record_escape(std::nullopt, itp);
            } else {
              has_real_escape = true;
              const uint64_t rmin = cur_r->getUnsignedMin().getZExtValue();
              const uint64_t rmax = cur_r->getUnsignedMax().getZExtValue();
              esc_lo = std::min<uint64_t>(esc_lo, rmin);
              esc_hi = std::max<uint64_t>(esc_hi, rmax + max_access_bytes);
              for (const auto& [li, abytes] : local_itp_loads) {
                itp_reads.push_back(ItpReadInfo{li, rmin, rmax + abytes});
                itp_read_set.insert(li);
              }
              if (!local_itp_loads.empty()) {
                bounded_itp_load_ptrs.emplace_back(itp, cur_i);
              }
            }
          } else {
            record_escape(std::nullopt, ci);
          }
        } else if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
          push_int(fr, cur_r);
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
          if (sel->getTrueValue() == cur_i || sel->getFalseValue() == cur_i) {
            push_int(sel, cur_r);
          } else {
            push_int(sel, std::nullopt);
          }
        } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
          push_int(phi, cur_r);
        } else if (llvm::isa<llvm::ICmpInst>(inst)) {
          push_int(inst, std::nullopt);
        } else if (llvm::isa<llvm::SwitchInst>(inst)) {
          record_escape(std::nullopt, inst);
        } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst);
                   ii && ii->doesNotAccessMemory() && !ii->getType()->isVoidTy()) {
          push_int(ii, std::nullopt);
        } else if (llvm::isa<llvm::ExtractValueInst>(inst)) {
          push_int(inst, std::nullopt);
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(inst)) {
          if (si->getValueOperand() == cur_i) {
            if (auto sit = const_store_idx_map.find(si); sit != const_store_idx_map.end()) {
              if (si->isVolatile() || si->isAtomic()) {
                record_escape(std::nullopt, si);
                continue;
              }
              const MemAccess& ma = mem_accesses[sit->second];
              auto ss_it = self_store_map.find(si);
              if (ss_it == self_store_map.end()) {
                self_store_map[si] = self_stores.size();
                self_stores.push_back(SelfStore{si, ma.lo, ma.hi, cur_r});
              } else {
                IntRange& vr = self_stores[ss_it->second].val_range;
                if (vr.has_value() && cur_r.has_value() && vr->getBitWidth() == cur_r->getBitWidth()) {
                  vr = try_bounded_range(vr->unionWith(*cur_r));
                } else {
                  vr = std::nullopt;
                }
              }
              for (size_t idx : mem_transfer_read_indices) {
                const MemAccess& cand = mem_accesses[idx];
                if ((!cand.is_const || (cand.lo < ma.hi && cand.hi > ma.lo)) &&
                    cfg_reach.can_reach_inst(si, cand.inst)) {
                  record_escape(std::nullopt, cand.inst);
                }
              }
              bool slot_exact_only =
                  cur_r.has_value() && try_bounded_range(*cur_r).has_value() && (ma.hi - ma.lo == ptr_bytes) &&
                  si->getValueOperand()->getType()->isIntegerTy(ptr_bits) && cur_r->getBitWidth() == ptr_bits;
              if (slot_exact_only) {
                for (const MemAccess& w : mem_accesses) {
                  if (w.kind == MemAccess::Kind::Load || w.kind == MemAccess::Kind::MemTransferRead) continue;
                  if (w.lo >= w.hi) continue;
                  const bool overlaps = !w.is_const || (w.lo < ma.hi && w.hi > ma.lo);
                  if (!overlaps) continue;
                  if (w.kind != MemAccess::Kind::Store || !w.is_const || w.lo != ma.lo || w.hi != ma.hi) {
                    slot_exact_only = false;
                    break;
                  }
                  auto* wst = llvm::cast<llvm::StoreInst>(w.inst);
                  if (wst->isVolatile() || wst->isAtomic() ||
                      !wst->getValueOperand()->getType()->isIntegerTy(ptr_bits)) {
                    slot_exact_only = false;
                    break;
                  }
                }
              }
              for (size_t idx : load_indices) {
                const MemAccess& cand = mem_accesses[idx];
                if ((!cand.is_const || (cand.lo < ma.hi && cand.hi > ma.lo)) &&
                    cfg_reach.can_reach_inst(si, cand.inst)) {
                  auto* cld = llvm::cast<llvm::LoadInst>(cand.inst);
                  if (cld->isVolatile() || cld->isAtomic()) {
                    record_escape(std::nullopt, cld);
                    continue;
                  }
                  const bool exact_load = slot_exact_only && cand.is_const && cand.lo == ma.lo && cand.hi == ma.hi &&
                                          cld->getType()->isIntegerTy(ptr_bits);
                  if (exact_load) {
                    push_int(cand.inst, cur_r);
                    tracked_self_reloads.push_back(TrackedSelfReload{si, cand.inst, ma.lo, ma.hi});
                  } else {
                    push_int(cand.inst, std::nullopt);
                  }
                }
              }
              continue;
            }
          }
          if (si->getValueOperand() == cur_i &&
              (tracked_stk_mem_insts.contains(si) || llvm::isa<llvm::IntToPtrInst>(si->getPointerOperand()))) {
            record_escape(std::nullopt, si);
          } else {
            record_escape(cur_r, si);
          }
        } else {
          record_escape(cur_r, inst);
        }
      }
    }
    // Propagate SelfStore taint through overlapping IntToPtrInst loads so reloading a stored
    // stack address via `inttoptr` cannot bypass downstream escape/ICmp/sub checks.
    if (!has_unbounded_escape && !self_stores.empty() && !itp_reads.empty()) {
      for (const ItpReadInfo& ir : itp_reads) {
        if (itp_reloaded_pushed.contains(ir.ld)) continue;
        for (const SelfStore& ss : self_stores) {
          if (ss.slot_lo < ir.hi && ss.slot_hi > ir.lo && cfg_reach.can_reach_inst(ss.si, ir.ld)) {
            itp_reloaded_pushed.insert(ir.ld);
            push_int(ir.ld, std::nullopt);
            break;
          }
        }
      }
    }
  } while (!int_work.empty());

  // Fail closed when any IntToPtrInst load consumes a Select/PHI/SelfStore value that may hold an
  // untracked non-stack integer on some path (preserving non-IntToPtr mixed Select/SelfStore escapes).
  if (!has_unbounded_escape && !bounded_itp_load_ptrs.empty()) {
    llvm::DominatorTree DT(fn);
    llvm::DenseSet<const llvm::Value*> may_be_non_stk;
    std::vector<const llvm::Value*> mix_work;
    auto mark_mixed = [&](const llvm::Value* v) {
      if (v && may_be_non_stk.insert(v).second) mix_work.push_back(v);
    };
    for (const auto& [v, _] : int_seen) {
      if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
        if (!int_seen.count(sel->getTrueValue()) || !int_seen.count(sel->getFalseValue())) mark_mixed(v);
      } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (const llvm::Use& inc : phi->incoming_values()) {
          if (!int_seen.count(inc.get())) {
            mark_mixed(v);
            break;
          }
        }
      }
    }
    for (const TrackedSelfReload& tsr : tracked_self_reloads) {
      bool mixed = !DT.dominates(tsr.si, tsr.ld);
      if (!mixed) {
        for (const MemAccess& w : mem_accesses) {
          if (w.kind != MemAccess::Kind::Store || w.lo >= w.hi) continue;
          if (w.is_const && (w.hi <= tsr.slot_lo || w.lo >= tsr.slot_hi)) continue;
          auto* wst = llvm::cast<llvm::StoreInst>(w.inst);
          if (!int_seen.count(wst->getValueOperand())) {
            mixed = true;
            break;
          }
        }
      }
      if (mixed) mark_mixed(tsr.ld);
    }
    while (!mix_work.empty()) {
      const llvm::Value* cur = mix_work.back();
      mix_work.pop_back();
      for (const llvm::User* usr : cur->users()) {
        if (int_seen.count(usr) && !llvm::isa<llvm::IntToPtrInst>(usr)) mark_mixed(usr);
        if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(usr); si && si->getValueOperand() == cur) {
          for (const TrackedSelfReload& tsr : tracked_self_reloads) {
            if (tsr.si == si) mark_mixed(tsr.ld);
          }
        }
      }
    }
    for (const auto& [itp, src_val] : bounded_itp_load_ptrs) {
      if (may_be_non_stk.contains(src_val)) record_escape(std::nullopt, itp);
    }
  }

  // Phase 3: Compute escaped interval `[esc_lo, esc_hi)` cleanly via fixed-point overlap closure.
  auto reachable_load_or_clobber_after_store = [&](const llvm::StoreInst* src_si, uint64_t lo, uint64_t hi) -> bool {
    for (size_t idx : non_store_indices) {
      const MemAccess& ma = mem_accesses[idx];
      if (ma.lo >= ma.hi) continue;
      if (ma.lo < hi && ma.hi > lo && cfg_reach.can_reach_inst(src_si, ma.inst)) return true;
    }
    return false;
  };

  auto ptr_disjoint_from_stk = [&](const llvm::Value* ptr) -> bool {
    if (!ptr) return false;
    const llvm::Value* uo = llvm::getUnderlyingObject(ptr, 32);
    if (llvm::isa<llvm::AllocaInst>(uo) && uo != stk_alloca) return true;
    return ir::extract_const_target_va(ptr, dl, arch).has_value();
  };

  llvm::DenseSet<const llvm::StoreInst*> call_ret_push_set;
  if (opts.call_ret_push_stores) {
    for (const llvm::WeakVH& vh : *opts.call_ret_push_stores) {
      if (auto* si = llvm::dyn_cast_or_null<llvm::StoreInst>(vh); si && si->getParent()) {
        call_ret_push_set.insert(si);
      }
    }
  }
  std::vector<const llvm::Instruction*> untracked_mem_readers;
  if (!call_ret_push_set.empty() && !escape_sinks.empty()) {
    for (const llvm::BasicBlock& bb : fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          if (!tracked_stk_mem_insts.contains(ld) && !itp_read_set.contains(ld) &&
              !ptr_disjoint_from_stk(ld->getPointerOperand())) {
            untracked_mem_readers.push_back(ld);
          }
        } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
          if (!tracked_stk_mem_insts.contains(rmw) && !ptr_disjoint_from_stk(rmw->getPointerOperand())) {
            untracked_mem_readers.push_back(rmw);
          }
        } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&inst)) {
          if (!tracked_stk_mem_insts.contains(cx) && !ptr_disjoint_from_stk(cx->getPointerOperand())) {
            untracked_mem_readers.push_back(cx);
          }
        } else if (const auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(&inst)) {
          if (!stk_mem_read_intrinsics.contains(mti) && !ptr_disjoint_from_stk(mti->getRawSource())) {
            untracked_mem_readers.push_back(mti);
          }
        } else if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&inst)) {
          if (llvm::isa<llvm::MemSetInst>(ii) || ii->doesNotAccessMemory() || ii->onlyWritesMemory() ||
              ii->onlyAccessesInaccessibleMemory()) {
            continue;
          }
          const auto id = ii->getIntrinsicID();
          if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) continue;
          untracked_mem_readers.push_back(ii);
        }
      }
    }
  }
  std::unordered_set<llvm::StoreInst*> dead_call_ret_push_stores;
  for (const MemAccess& ma : mem_accesses) {
    if (ma.kind != MemAccess::Kind::Store || !ma.is_const) continue;
    auto* si = llvm::cast<llvm::StoreInst>(ma.inst);
    if (si->isVolatile() || si->isAtomic() || !call_ret_push_set.contains(si) || self_store_map.contains(si)) continue;
    bool observed = false;
    for (size_t idx : read_or_clobber_indices) {
      const MemAccess& r = mem_accesses[idx];
      if (r.lo >= r.hi) continue;
      if (r.lo < ma.hi && r.hi > ma.lo && cfg_reach.can_reach_inst(si, r.inst)) {
        observed = true;
        break;
      }
    }
    if (!observed) {
      for (const ItpReadInfo& ir_info : itp_reads) {
        if (ir_info.lo < ma.hi && ir_info.hi > ma.lo && cfg_reach.can_reach_inst(si, ir_info.ld)) {
          observed = true;
          break;
        }
      }
    }
    if (!observed) {
      for (const EscapeSinkInfo& es : escape_sinks) {
        if (es.min_off < ma.hi && (!es.inst || cfg_reach.can_reach_inst(si, es.inst))) {
          observed = true;
          break;
        }
      }
    }
    if (!observed && !untracked_mem_readers.empty()) {
      for (const llvm::Instruction* r : untracked_mem_readers) {
        if (cfg_reach.can_reach_inst(si, r)) {
          observed = true;
          break;
        }
      }
    }
    if (!observed) {
      dead_call_ret_push_stores.insert(si);
    }
  }

  std::unordered_set<llvm::StoreInst*> dead_self_stores;
  for (const SelfStore& ss : self_stores) {
    if (!ss.si->isVolatile() && !ss.si->isAtomic() &&
        !reachable_load_or_clobber_after_store(ss.si, ss.slot_lo, ss.slot_hi)) {
      dead_self_stores.insert(ss.si);
    }
  }

  if (!has_real_escape && !has_any_dyn_gep) {
    bool erased = false;
    for (llvm::StoreInst* dsi : dead_call_ret_push_stores) {
      if (auto sit = const_store_idx_map.find(dsi); sit != const_store_idx_map.end()) {
        mem_accesses[sit->second].lo = 1;
        mem_accesses[sit->second].hi = 0;
      }
      dsi->eraseFromParent();
      erased = true;
    }
    bool progress = true;
    while (progress) {
      progress = false;
      for (auto it = self_stores.begin(); it != self_stores.end();) {
        if (!it->si->isVolatile() && !it->si->isAtomic() &&
            !reachable_load_or_clobber_after_store(it->si, it->slot_lo, it->slot_hi)) {
          llvm::StoreInst* dsi = it->si;
          const size_t idx = const_store_idx_map.at(dsi);
          mem_accesses[idx].lo = 1;
          mem_accesses[idx].hi = 0;
          dsi->eraseFromParent();
          it = self_stores.erase(it);
          erased = true;
          progress = true;
        } else {
          ++it;
        }
      }
      if (progress) {
        for (MemAccess& ma : mem_accesses) {
          if (ma.kind == MemAccess::Kind::Load && ma.lo < ma.hi && ma.inst->use_empty()) {
            auto* ld = llvm::cast<llvm::LoadInst>(ma.inst);
            if (!ld->isVolatile() && !ld->isAtomic()) {
              ma.lo = 1;
              ma.hi = 0;
              ld->eraseFromParent();
            }
          }
        }
      }
    }
    result.changed = erased;
    return result;
  }

  // An unbounded escaped stack pointer has no sound lower/upper offset bound; preserve the full arena.
  if (has_unbounded_escape) return result;

  uint64_t stack_top_off = stk_size;
  if (opts.arena_base.has_value() && opts.stack_top.has_value()) {
    const uint64_t top_va_off = (*opts.stack_top >= *opts.arena_base) ? (*opts.stack_top - *opts.arena_base) : 0;
    stack_top_off = std::min<uint64_t>(stk_size, top_va_off);
  }
  const uint64_t init_esc_hi_from_sinks = esc_hi;

  esc_hi = std::max<uint64_t>(esc_hi, stack_top_off);
  if (has_any_dyn_gep) {
    esc_lo = std::min<uint64_t>(esc_lo, dyn_gep_min);
    if (dyn_gep_max >= stack_top_off) {
      esc_hi = stk_size;
    } else {
      const uint64_t dyn_end = (dyn_gep_max < stk_size) ? (dyn_gep_max + 1ULL) : stk_size;
      esc_hi = std::max<uint64_t>(esc_hi, dyn_end);
    }
  }
  for (const MemAccess& ma : mem_accesses) {
    if (!ma.is_const && ma.lo < ma.hi) {
      esc_lo = std::min<uint64_t>(esc_lo, ma.lo);
      esc_hi = std::max<uint64_t>(esc_hi, ma.hi);
    }
  }
  if (init_esc_hi_from_sinks > stack_top_off) {
    esc_hi = stk_size;
  }
  for (const MemAccess& ma : mem_accesses) {
    if (ma.hi > stack_top_off &&
        (!ma.is_const || ma.kind == MemAccess::Kind::Load || ma.kind == MemAccess::Kind::ClobberRange ||
         ma.kind == MemAccess::Kind::MemSet || ma.kind == MemAccess::Kind::MemTransferRead ||
         ma.kind == MemAccess::Kind::MemTransferWrite)) {
      esc_hi = stk_size;
      break;
    }
  }

  // Trim trailing ABI prologue `entry_reg` spills immediately below `stack_top_off`
  // when unused by loads/clobbers/escapes, so dead callee-saved pushes scalarize in `priv`.
  uint64_t trim_hi = esc_hi;
  if (esc_hi == stack_top_off) {
    while (trim_hi >= ptr_bytes && init_esc_hi_from_sinks <= trim_hi - ptr_bytes) {
      const uint64_t w_lo = trim_hi - ptr_bytes;
      const uint64_t w_hi = trim_hi;
      if (has_any_dyn_gep && dyn_gep_max >= w_lo) break;
      bool has_entry_store = false;
      bool unsafe = false;
      for (const MemAccess& ma : mem_accesses) {
        if (ma.lo < w_hi && ma.hi > w_lo) {
          if (ma.kind == MemAccess::Kind::Store &&
              dead_call_ret_push_stores.contains(llvm::cast<llvm::StoreInst>(ma.inst))) {
            continue;
          }
          if (ma.kind == MemAccess::Kind::Store && ma.is_const && ma.is_entry_reg_store && ma.lo == w_lo &&
              ma.hi == w_hi) {
            has_entry_store = true;
          } else {
            unsafe = true;
            break;
          }
        }
      }
      if (unsafe || !has_entry_store) break;
      trim_hi -= ptr_bytes;
    }
    esc_hi = trim_hi;
  }

  bool converged = false;
  for (unsigned iter = 0; iter < 64; ++iter) {
    const uint64_t prev_lo = esc_lo;
    const uint64_t prev_hi = esc_hi;

    esc_lo &= align_mask;
    if (esc_lo >= esc_hi) return result;

    for (const SelfStore& ss : self_stores) {
      if (ss.slot_lo < esc_hi && ss.slot_hi > esc_lo) {
        if (ss.val_range.has_value() && try_bounded_range(*ss.val_range).has_value()) {
          esc_lo = std::min<uint64_t>(esc_lo, ss.val_range->getUnsignedMin().getZExtValue());
          const uint64_t vmax = ss.val_range->getUnsignedMax().getZExtValue();
          if (vmax >= stack_top_off) {
            esc_hi = stk_size;
          } else {
            const uint64_t vend = (vmax < stk_size) ? (vmax + 1ULL) : stk_size;
            esc_hi = std::max<uint64_t>(esc_hi, vend);
          }
        } else {
          return result;
        }
      }
    }
    for (const MemAccess& ma : mem_accesses) {
      if (ma.lo >= ma.hi) continue;
      if (ma.kind == MemAccess::Kind::Store &&
          dead_call_ret_push_stores.contains(llvm::cast<llvm::StoreInst>(ma.inst))) {
        continue;
      }
      if (ma.lo < esc_hi && ma.hi > esc_lo) {
        esc_lo = std::min<uint64_t>(esc_lo, ma.lo);
        esc_hi = std::min<uint64_t>(stk_size, std::max<uint64_t>(esc_hi, ma.hi));
      }
    }
    esc_lo &= align_mask;
    if (esc_lo == prev_lo && esc_hi == prev_hi) {
      converged = true;
      break;
    }
  }

  if (!converged || esc_lo >= esc_hi) return result;
  if (has_zext_widening) {
    for (const PtiRootInfo& pr : pti_roots) {
      if (pr.is_const && pr.const_off < esc_lo) return result;
    }
  }

  // Fail closed if any exact-slot SelfStore reload inside `[esc_lo, esc_hi)` may be clobbered
  // by an untracked memory-writing call, store, atomic, or mem-intrinsic reaching the reload.
  if (!tracked_self_reloads.empty()) {
    bool any_escaped_reload = false;
    for (const TrackedSelfReload& tr : tracked_self_reloads) {
      if (tr.slot_lo < esc_hi && tr.slot_hi > esc_lo) {
        any_escaped_reload = true;
        break;
      }
    }
    if (any_escaped_reload) {
      std::vector<const llvm::Instruction*> mem_writers;
      for (const llvm::BasicBlock& bb : fn) {
        for (const llvm::Instruction& inst : bb) {
          if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
            if (cb->doesNotAccessMemory() || cb->onlyReadsMemory() || cb->onlyAccessesInaccessibleMemory()) continue;
            if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
              const auto id = ii->getIntrinsicID();
              if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) continue;
            }
            if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(cb)) {
              if (llvm::isa<llvm::MemSetInst>(mi) || llvm::isa<llvm::MemTransferInst>(mi)) {
                if (stk_mem_write_intrinsics.contains(mi)) continue;
                if (ptr_disjoint_from_stk(mi->getRawDest())) continue;
              }
            }
            if (const llvm::Function* callee = cb->getCalledFunction()) {
              if (clob_fn && callee == clob_fn) continue;
              if (entry_reg_fn && callee == entry_reg_fn) continue;
            }
            mem_writers.push_back(cb);
          } else if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
            if (!tracked_stk_mem_insts.contains(st) && !ptr_disjoint_from_stk(st->getPointerOperand())) {
              mem_writers.push_back(st);
            }
          } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
            if (!tracked_stk_mem_insts.contains(rmw) && !ptr_disjoint_from_stk(rmw->getPointerOperand())) {
              mem_writers.push_back(rmw);
            }
          } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&inst)) {
            if (!tracked_stk_mem_insts.contains(cx) && !ptr_disjoint_from_stk(cx->getPointerOperand())) {
              mem_writers.push_back(cx);
            }
          }
        }
      }
      llvm::DominatorTree dt(fn);
      for (const TrackedSelfReload& tr : tracked_self_reloads) {
        if (!(tr.slot_lo < esc_hi && tr.slot_hi > esc_lo)) continue;
        const bool dom = dt.dominates(tr.si, tr.ld);
        for (const llvm::Instruction* w : mem_writers) {
          if (cfg_reach.can_reach_inst(w, tr.ld) && (!dom || cfg_reach.can_reach_inst(tr.si, w))) {
            return result;
          }
        }
      }
    }
  }

  // Phase 4: Partition constant accesses strictly outside `[esc_lo, esc_hi)` into `priv_ai`,
  // erase dead self-stores and dead call return-address pushes, and keep `[esc_lo, esc_hi)` +
  // dynamic accesses in `esc_ai` (`%karyo_cstack_frame`).
  std::vector<MemAccess> esc_accesses;
  std::vector<MemAccess> priv_accesses;
  std::vector<llvm::StoreInst*> erase_dead_stores;
  uint64_t priv_lo = stk_size;
  uint64_t priv_hi = 0;

  for (const MemAccess& ma : mem_accesses) {
    if (!ma.is_const) continue;
    if (ma.kind == MemAccess::Kind::Store && dead_call_ret_push_stores.contains(llvm::cast<llvm::StoreInst>(ma.inst))) {
      erase_dead_stores.push_back(llvm::cast<llvm::StoreInst>(ma.inst));
      continue;
    }
    const bool inside_esc = (ma.lo < esc_hi && ma.hi > esc_lo);
    if (inside_esc) {
      esc_accesses.push_back(ma);
    } else if (ma.kind == MemAccess::Kind::Store && dead_self_stores.contains(llvm::cast<llvm::StoreInst>(ma.inst))) {
      erase_dead_stores.push_back(llvm::cast<llvm::StoreInst>(ma.inst));
    } else {
      priv_accesses.push_back(ma);
      priv_lo = std::min<uint64_t>(priv_lo, ma.lo);
      priv_hi = std::max<uint64_t>(priv_hi, ma.hi);
    }
  }

  if (!priv_accesses.empty()) {
    bool priv_only_dead_stores = true;
    for (const MemAccess& ma : priv_accesses) {
      if (ma.kind != MemAccess::Kind::Store) {
        priv_only_dead_stores = false;
        break;
      }
      auto* si = llvm::cast<llvm::StoreInst>(ma.inst);
      if (si->isVolatile() || si->isAtomic()) {
        priv_only_dead_stores = false;
        break;
      }
    }
    if (priv_only_dead_stores) {
      for (const MemAccess& ma : priv_accesses) {
        erase_dead_stores.push_back(llvm::cast<llvm::StoreInst>(ma.inst));
      }
      priv_accesses.clear();
    }
  }

  if (esc_lo == 0 && esc_hi == stk_size && priv_accesses.empty() && erase_dead_stores.empty()) {
    return result;
  }

  const uint64_t esc_sz = esc_hi - esc_lo;
  stk_alloca->setName(old_stk_name + ".old");
  llvm::IRBuilder<> eb(stk_alloca);
  auto* esc_ai = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, esc_sz), nullptr, "karyo_cstack_frame");
  esc_ai->setAlignment(llvm::Align(req_align));

  llvm::AllocaInst* priv_ai = nullptr;
  uint64_t priv_sz = 0;
  if (!priv_accesses.empty()) {
    priv_lo &= align_mask;
    priv_sz = priv_hi - priv_lo;
    priv_ai = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, priv_sz), nullptr, "karyo_cstack_priv");
    priv_ai->setAlignment(llvm::Align(req_align));
  }

  for (llvm::MemSetInst* msi : whole_memsets) {
    llvm::IRBuilder<> mb(msi);
    mb.CreateMemSet(esc_ai, llvm::ConstantInt::get(i8_ty, 0), esc_sz, llvm::Align(req_align));
    if (priv_ai) {
      mb.CreateMemSet(priv_ai, llvm::ConstantInt::get(i8_ty, 0), priv_sz, llvm::Align(req_align));
    }
    msi->eraseFromParent();
  }
  for (llvm::IntrinsicInst* lt : whole_lifetimes) {
    llvm::IRBuilder<> lb(lt);
    const bool is_start = (lt->getIntrinsicID() == llvm::Intrinsic::lifetime_start);
    llvm::Value* sz_arg = llvm_compat::lifetime_size_arg(lt);
    const bool is_neg1 = sz_arg && llvm::cast<llvm::ConstantInt>(sz_arg)->isMinusOne();
    auto emit_lt = [&](llvm::AllocaInst* ai, uint64_t sz) {
      llvm::ConstantInt* sz_ci = is_neg1 ? nullptr : lb.getInt64(sz);
      if (is_start) {
        llvm_compat::create_lifetime_start(lb, ai, sz_ci);
      } else {
        llvm_compat::create_lifetime_end(lb, ai, sz_ci);
      }
    };
    emit_lt(esc_ai, esc_sz);
    if (priv_ai) {
      emit_lt(priv_ai, priv_sz);
    }
    lt->eraseFromParent();
  }
  for (llvm::Instruction* zi : zero_len_mem_intrinsics) {
    zi->eraseFromParent();
  }

  llvm::Type* esc_idx_ty = dl.getIndexType(esc_ai->getType());
  auto retarget_mem_access = [&](const MemAccess& ma, llvm::AllocaInst* ai, uint64_t base_off) {
    llvm::IRBuilder<> mb(ma.inst);
    llvm::Value* gep =
        mb.CreateInBoundsGEP(i8_ty, ai, llvm::ConstantInt::get(dl.getIndexType(ai->getType()), ma.lo - base_off));
    unsigned ptr_op = 0;
    if (ma.kind == MemAccess::Kind::Load) {
      ptr_op = llvm::LoadInst::getPointerOperandIndex();
    } else if (ma.kind == MemAccess::Kind::Store) {
      ptr_op = llvm::StoreInst::getPointerOperandIndex();
    } else if (ma.kind == MemAccess::Kind::MemTransferRead) {
      ptr_op = 1;
    } else {
      ptr_op = 0;  // MemSet dest, MemTransferWrite dest, or clobber_range arg 0
    }
    ma.inst->setOperand(ptr_op, gep);
  };

  for (const MemAccess& ma : esc_accesses) {
    retarget_mem_access(ma, esc_ai, esc_lo);
  }
  for (const MemAccess& ma : priv_accesses) {
    retarget_mem_access(ma, priv_ai, priv_lo);
  }
  for (llvm::StoreInst* dsi : erase_dead_stores) {
    dsi->eraseFromParent();
  }

  // Any dynamic GEP whose original offset range can step outside `[esc_lo, esc_hi]`
  // must drop `inbounds`/`nuw`/`nusw` flags on itself and all reachable descendant GEPs
  // (including through `bitcast` and `select`) before rebasing onto `esc_ai`.
  auto range_in_esc = [&](const llvm::ConstantRange& r) -> bool {
    return r.getUnsignedMin().uge(esc_lo) && r.getUnsignedMax().ule(esc_hi);
  };
  {
    llvm::SmallVector<llvm::Value*, 8> work;
    llvm::DenseSet<const llvm::Value*> visited;
    for (const auto& [g, r] : dyn_gep_ranges) {
      if (!range_in_esc(r) && visited.insert(g).second) {
        g->dropPoisonGeneratingFlags();
        work.push_back(g);
      }
    }
    while (!work.empty()) {
      llvm::Value* cur_v = work.pop_back_val();
      for (llvm::User* usr : cur_v->users()) {
        if (auto* child_gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          child_gep->dropPoisonGeneratingFlags();
          if (visited.insert(child_gep).second) work.push_back(child_gep);
        } else if (llvm::isa<llvm::BitCastInst>(usr) || llvm::isa<llvm::SelectInst>(usr)) {
          if (visited.insert(usr).second) work.push_back(usr);
        }
      }
    }
  }

  for (const DynGepInfo& dg : root_dyn_geps) {
    llvm::IRBuilder<> gb(dg.gep);
    llvm::Type* idx_ty = esc_idx_ty;
    llvm::Value* idx = dg.dyn_idx;
    if (idx->getType()->getIntegerBitWidth() < idx_ty->getIntegerBitWidth()) {
      idx = gb.CreateSExt(idx, idx_ty);
    } else if (idx->getType()->getIntegerBitWidth() > idx_ty->getIntegerBitWidth()) {
      idx = gb.CreateTrunc(idx, idx_ty);
    }
    llvm::Value* byte_off = idx;
    if (dg.dyn_stride != 1) {
      byte_off = gb.CreateMul(byte_off, llvm::ConstantInt::get(idx_ty, dg.dyn_stride));
    }
    const int64_t delta = static_cast<int64_t>(dg.parent_const_off) - static_cast<int64_t>(esc_lo);
    if (delta != 0) {
      byte_off = gb.CreateAdd(byte_off, llvm::ConstantInt::get(idx_ty, static_cast<uint64_t>(delta)));
    }
    const bool keep_inbounds = dg.gep->isInBounds() && range_in_esc(dg.range);
    llvm::Value* new_gep = keep_inbounds ? gb.CreateInBoundsGEP(i8_ty, esc_ai, byte_off, dg.gep->getName())
                                         : gb.CreateGEP(i8_ty, esc_ai, byte_off, dg.gep->getName());
    dg.gep->replaceAllUsesWith(new_gep);
    dg.gep->eraseFromParent();
  }

  for (const SelectPtrInfo& sinfo : select_infos) {
    llvm::IRBuilder<> sb(sinfo.sel);
    for (unsigned arm = 0; arm < 2; ++arm) {
      if (sinfo.arms[arm].is_const) {
        llvm::Value* gep =
            sb.CreateInBoundsGEP(i8_ty, esc_ai, llvm::ConstantInt::get(esc_idx_ty, sinfo.arms[arm].const_off - esc_lo));
        sinfo.sel->setOperand(arm + 1, gep);
      }
    }
  }

  for (const DirectPtrEscape& dpe : direct_ptr_escapes) {
    if (!dpe.is_const) continue;
    llvm::IRBuilder<> cb(dpe.ci);
    llvm::Value* gep = cb.CreateInBoundsGEP(i8_ty, esc_ai, llvm::ConstantInt::get(esc_idx_ty, dpe.const_off - esc_lo));
    dpe.ci->setOperand(dpe.op_idx, gep);
  }

  for (const NullCmpInfo& nc : null_cmps) {
    nc.ic->setOperand(nc.op_idx, esc_ai);
  }

  bool any_pti_adjusted = false;
  for (const PtiRootInfo& pr : pti_roots) {
    if (!pr.is_const) continue;
    pr.pti->setOperand(0, esc_ai);
    int64_t delta = static_cast<int64_t>(pr.const_off) - static_cast<int64_t>(esc_lo);
    if (delta != 0 && !pr.pti->use_empty()) {
      any_pti_adjusted = true;
      llvm::IRBuilder<> pb(pr.pti->getNextNode());
      llvm::Value* adj = pb.CreateAdd(pr.pti, llvm::ConstantInt::get(pr.pti->getType(), static_cast<uint64_t>(delta)));
      pr.pti->replaceUsesWithIf(adj, [&](llvm::Use& u) { return u.getUser() != adj; });
    }
  }
  if (any_pti_adjusted) {
    for (const auto& [v, _] : int_seen) {
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(const_cast<llvm::Value*>(v))) {
        inst->dropPoisonGeneratingFlags();
      }
    }
  }

  // Tear down old constant GEPs and BitCasts bottom-up once all leaves are rewired.
  bool erased_any = true;
  while (erased_any) {
    erased_any = false;
    for (auto it = dead_ptr_casts_or_geps.rbegin(); it != dead_ptr_casts_or_geps.rend(); ++it) {
      if (*it && (*it)->getParent() && (*it)->use_empty()) {
        (*it)->eraseFromParent();
        *it = nullptr;
        erased_any = true;
      }
    }
  }
  if (stk_alloca->use_empty()) {
    stk_alloca->eraseFromParent();
  }

  result.changed = true;
  result.new_frame_alloca = esc_ai;
  result.esc_lo = esc_lo;
  result.esc_sz = esc_sz;
  return result;
}

uint32_t compact_stack_frame(llvm::Module& mod, Arch arch) {
  llvm::LLVMContext& ctx = mod.getContext();
  const unsigned md_kind = ctx.getMDKindID(intrinsics::kMdLocalFrame);
  auto* nmd = mod.getNamedMetadata(intrinsics::kMdLocalFrame);

  size_t defined_fn_count = 0;
  for (const llvm::Function& F : mod) {
    if (!F.isDeclaration() && !F.empty()) ++defined_fn_count;
  }
  if (defined_fn_count == 0) return 0;

  uint32_t compacted = 0;
  for (llvm::Function& F : mod) {
    if (F.isDeclaration() || F.empty()) continue;

    ir::LocalFrameMeta fn_parsed;
    const llvm::MDNode* fn_md = F.getMetadata(md_kind);
    const bool had_fn_md = fn_md && ir::parse_local_frame_meta(fn_md, fn_parsed);
    const std::optional<ir::LocalFrameMeta> meta_opt = ir::get_local_frame_meta(F, &mod);

    StackCompactionOptions opts;
    bool md_matches_alloca = false;
    if (meta_opt) {
      const ir::LocalFrameMeta& meta = *meta_opt;
      llvm::AllocaInst* cand_ai =
          !meta.alloca_name.empty() ? find_entry_byte_array_alloca(F, meta.alloca_name) : find_default_stack_alloca(F);
      if (cand_ai) {
        if (auto sz = get_static_byte_array_size(cand_ai);
            sz && meta.frame_hi > meta.frame_lo && (meta.frame_hi - meta.frame_lo) == *sz) {
          if (!meta.alloca_name.empty()) {
            opts.target_alloca_name = meta.alloca_name;
          }
          opts.arena_base = meta.frame_lo;
          opts.stack_top = meta.stack_top;
          md_matches_alloca = true;
        }
      }
    }

    StackCompactionResult res = compact_stack_frame_in_func(F, arch, opts);
    if (!res.changed) continue;
    ++compacted;

    if (res.new_frame_alloca && meta_opt && md_matches_alloca &&
        res.esc_lo <= std::numeric_limits<VA>::max() - meta_opt->frame_lo &&
        res.esc_sz <= std::numeric_limits<VA>::max() - (meta_opt->frame_lo + res.esc_lo)) {
      const VA new_lo = meta_opt->frame_lo + res.esc_lo;
      const VA new_hi = new_lo + res.esc_sz;
      llvm::MDNode* updated_md = ir::build_local_frame_md(
          ctx, {meta_opt->stack_base, meta_opt->stack_top, new_lo, new_hi, res.new_frame_alloca->getName().str()});
      if (defined_fn_count > 1 || had_fn_md) {
        F.setMetadata(md_kind, updated_md);
      }
      if (defined_fn_count == 1 && nmd && nmd->getNumOperands() > 0) {
        nmd->clearOperands();
        nmd->addOperand(updated_md);
      }
    }
  }
  return compacted;
}

}  // namespace karyo::passes
