#include "localize_stack_internal.hpp"

#include <karyo/alloca_analysis.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/ValueHandle.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo::passes {

uint32_t promote_stack(llvm::Module& mod, Arch arch) {
  uint32_t promoted = 0;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  const unsigned ptr_bits = arch_ptr_size(arch) * 8;
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto add_mod = [ptr_bits](int64_t a, int64_t b) -> int64_t {
    llvm::APInt lhs(ptr_bits, static_cast<uint64_t>(a), /*isSigned=*/true);
    llvm::APInt rhs(ptr_bits, static_cast<uint64_t>(b), /*isSigned=*/true);
    return (lhs + rhs).getSExtValue();
  };
  auto sub_mod = [ptr_bits](int64_t a, int64_t b) -> int64_t {
    llvm::APInt lhs(ptr_bits, static_cast<uint64_t>(a), /*isSigned=*/true);
    llvm::APInt rhs(ptr_bits, static_cast<uint64_t>(b), /*isSigned=*/true);
    return (lhs - rhs).getSExtValue();
  };

  for (auto& F : mod) {
    if (F.isDeclaration()) continue;

    llvm::AllocaInst* stack_alloca = nullptr;
    uint64_t stack_size = 0;
    for (auto& I : F.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getName().starts_with(intrinsics::kStackAllocaPrefix)) {
          if (auto* arr = llvm::dyn_cast<llvm::ArrayType>(ai->getAllocatedType())) {
            stack_alloca = ai;
            stack_size = arr->getNumElements();
            break;
          }
        }
      }
    }
    if (!stack_alloca || stack_size == 0) continue;

    struct OffInfo {
      int64_t off = 0;
      uint64_t align_req = 0;
    };
    std::unordered_map<llvm::Value*, std::optional<OffInfo>> memo;
    std::unordered_set<llvm::Value*> visiting;
    uint64_t required_stack_align = 0;

    auto and_used_in_nonmem_check = [&](llvm::BinaryOperator* and_inst) -> bool {
      std::vector<llvm::Instruction*> work{and_inst};
      std::unordered_set<llvm::Instruction*> seen{and_inst};
      while (!work.empty()) {
        llvm::Instruction* cur = work.back();
        work.pop_back();
        for (llvm::User* u : cur->users()) {
          if (llvm::isa<llvm::ICmpInst>(u)) return true;
          if (auto* ubo = llvm::dyn_cast<llvm::BinaryOperator>(u)) {
            auto opc = ubo->getOpcode();
            if (opc == llvm::Instruction::Sub) {
              if (!(ubo->getOperand(0) == cur && llvm::isa<llvm::ConstantInt>(ubo->getOperand(1)))) {
                return true;
              }
              if (seen.insert(ubo).second) work.push_back(ubo);
            } else if (opc == llvm::Instruction::Add) {
              if ((ubo->getOperand(0) == cur && llvm::isa<llvm::ConstantInt>(ubo->getOperand(1))) ||
                  (ubo->getOperand(1) == cur && llvm::isa<llvm::ConstantInt>(ubo->getOperand(0)))) {
                if (seen.insert(ubo).second) work.push_back(ubo);
              }
            }
          }
        }
      }
      return false;
    };

    std::function<std::optional<OffInfo>(llvm::Value*)> resolve_off = [&](llvm::Value* val) -> std::optional<OffInfo> {
      if (auto it = memo.find(val); it != memo.end()) return it->second;
      if (!visiting.insert(val).second) return std::nullopt;

      std::optional<OffInfo> res;
      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(val)) {
        if (ir::is_full_width_ptrtoint(pti, dl) && pti->getType()->isIntegerTy(ptr_bits)) {
          llvm::Value* ptr = pti->getPointerOperand();
          llvm::APInt ap_off = ir::gep_offset_apint(dl, ptr);
          llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, ap_off, true);
          if (base == stack_alloca) {
            res = OffInfo{ap_off.sextOrTrunc(ptr_bits).getSExtValue(), 0};
          }
        }
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(val); bo && bo->getType()->isIntegerTy(ptr_bits)) {
        if (bo->getOpcode() == llvm::Instruction::Add) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            if (auto lhs = resolve_off(bo->getOperand(0))) {
              res = OffInfo{add_mod(lhs->off, ci->getSExtValue()), lhs->align_req};
            }
          } else if (auto* ci0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            if (auto rhs = resolve_off(bo->getOperand(1))) {
              res = OffInfo{add_mod(rhs->off, ci0->getSExtValue()), rhs->align_req};
            }
          }
        } else if (bo->getOpcode() == llvm::Instruction::Sub) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            if (auto lhs = resolve_off(bo->getOperand(0))) {
              res = OffInfo{sub_mod(lhs->off, ci->getSExtValue()), lhs->align_req};
            }
          }
        } else if (bo->getOpcode() == llvm::Instruction::And) {
          auto try_align = [&](llvm::Value* base_v, llvm::Value* mask_v) {
            auto* ci = llvm::dyn_cast<llvm::ConstantInt>(mask_v);
            if (!ci) return;
            const llvm::APInt& mask_ap = ci->getValue();
            if (!mask_ap.isNegative()) return;
            llvm::APInt align_ap = -mask_ap;
            if (!align_ap.isPowerOf2() || align_ap.ult(8) || align_ap.ugt(64)) return;
            uint64_t align = align_ap.getZExtValue();
            if (and_used_in_nonmem_check(bo)) return;
            if (auto lhs = resolve_off(base_v)) {
              llvm::APInt lhs_ap(ptr_bits, static_cast<uint64_t>(lhs->off), /*isSigned=*/true);
              int64_t aligned_off = (lhs_ap & mask_ap).getSExtValue();
              res = OffInfo{aligned_off, std::max(lhs->align_req, align)};
            }
          };
          try_align(bo->getOperand(0), bo->getOperand(1));
          if (!res) try_align(bo->getOperand(1), bo->getOperand(0));
        }
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(val); phi && phi->getType()->isIntegerTy(ptr_bits)) {
        std::optional<OffInfo> common;
        bool ok = phi->getNumIncomingValues() > 0;
        for (unsigned i = 0; i < phi->getNumIncomingValues() && ok; ++i) {
          llvm::Value* inc = phi->getIncomingValue(i);
          if (inc == phi) continue;
          auto sub = resolve_off(inc);
          if (!sub) {
            ok = false;
          } else if (!common) {
            common = *sub;
          } else if (common->off != sub->off) {
            ok = false;
          } else {
            common->align_req = std::max(common->align_req, sub->align_req);
          }
        }
        if (ok && common) res = common;
      }

      visiting.erase(val);
      memo[val] = res;
      return res;
    };

    auto extract_stack_ptr_off = [&](llvm::Value* ptr_op) -> std::optional<OffInfo> {
      if (!ptr_op || !ptr_op->getType()->isPointerTy() ||
          dl.getPointerSizeInBits(ptr_op->getType()->getPointerAddressSpace()) != ptr_bits) {
        return std::nullopt;
      }
      int64_t extra = 0;
      llvm::Value* addr = ir::unwrap_target_int_offset(ptr_op, dl, extra);
      if (!addr) return std::nullopt;
      if (auto base_info = resolve_off(addr)) {
        return OffInfo{add_mod(base_info->off, extra), base_info->align_req};
      }
      return std::nullopt;
    };

    constexpr int64_t kEntryStackOff = static_cast<int64_t>(kLiftedEntryStackOff);
    const uint64_t max_signed_ptr = (ptr_bits == 32) ? static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
                                                     : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

    // Fail closed across the function if any stack-derived target-AS access straddles 0,
    // overflows the local stack buffer from below `kEntryStackOff`, or wraps ambiguously
    // across the signed pointer-width half-space boundary.
    bool has_ambiguous_stack_wrap = false;
    auto check_access_wrap = [&](llvm::Value* ptr_op, uint64_t access_sz) {
      if (has_ambiguous_stack_wrap || !ptr_op || access_sz == 0) return;
      auto info = extract_stack_ptr_off(ptr_op);
      if (!info) return;
      if (info->off < 0) {
        const uint64_t dist_to_zero = 0ULL - static_cast<uint64_t>(info->off);
        if (dist_to_zero < access_sz) has_ambiguous_stack_wrap = true;
      } else {
        const uint64_t uoff = static_cast<uint64_t>(info->off);
        if (access_sz > max_signed_ptr || uoff > max_signed_ptr - access_sz) {
          has_ambiguous_stack_wrap = true;
        } else if (info->off < kEntryStackOff && uoff + access_sz > stack_size) {
          has_ambiguous_stack_wrap = true;
        }
      }
    };
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
          llvm::TypeSize tsz = dl.getTypeStoreSize(li->getType());
          if (!tsz.isScalable()) check_access_wrap(li->getPointerOperand(), tsz.getFixedValue());
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && si->getPointerAddressSpace() == kTargetAS) {
          llvm::TypeSize tsz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          if (!tsz.isScalable()) check_access_wrap(si->getPointerOperand(), tsz.getFixedValue());
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && rmw->getPointerAddressSpace() == kTargetAS) {
          llvm::TypeSize tsz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
          if (!tsz.isScalable()) check_access_wrap(rmw->getPointerOperand(), tsz.getFixedValue());
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && cx->getPointerAddressSpace() == kTargetAS) {
          llvm::TypeSize tsz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
          if (!tsz.isScalable()) check_access_wrap(cx->getPointerOperand(), tsz.getFixedValue());
        } else if (auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(&I)) {
          auto* clen = llvm::dyn_cast<llvm::ConstantInt>(mi->getLength());
          const bool has_const_len = clen && clen->getValue().getActiveBits() <= 64;
          const uint64_t len = has_const_len ? clen->getZExtValue() : 0;
          if (mi->getDestAddressSpace() == kTargetAS) {
            if (has_const_len) {
              check_access_wrap(mi->getRawDest(), len);
            } else if (extract_stack_ptr_off(mi->getRawDest()).has_value()) {
              has_ambiguous_stack_wrap = true;
            }
          }
          if (auto* mt = llvm::dyn_cast<llvm::MemTransferInst>(mi); mt && mt->getSourceAddressSpace() == kTargetAS) {
            if (has_const_len) {
              check_access_wrap(mt->getRawSource(), len);
            } else if (extract_stack_ptr_off(mt->getRawSource()).has_value()) {
              has_ambiguous_stack_wrap = true;
            }
          }
        }
        if (has_ambiguous_stack_wrap) break;
      }
      if (has_ambiguous_stack_wrap) break;
    }
    if (has_ambiguous_stack_wrap) continue;
    const bool is_raw_state_abi =
        F.hasFnAttribute(intrinsics::kAttrRawStateAbi) && F.arg_size() >= 1 && F.getArg(0)->getType()->isPointerTy();

    auto get_promotable_mem_access = [&](llvm::Instruction& I, uint64_t* access_sz_out = nullptr) -> llvm::Value* {
      if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
          li && li->getPointerAddressSpace() == kTargetAS && !li->isVolatile() && !li->isAtomic()) {
        if (access_sz_out) *access_sz_out = dl.getTypeStoreSize(li->getType());
        return li->getPointerOperand();
      }
      if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I);
          si && si->getPointerAddressSpace() == kTargetAS && !si->isVolatile() && !si->isAtomic()) {
        if (access_sz_out) *access_sz_out = dl.getTypeStoreSize(si->getValueOperand()->getType());
        return si->getPointerOperand();
      }
      if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
          rmw && rmw->getPointerAddressSpace() == kTargetAS && !rmw->isVolatile()) {
        if (access_sz_out) *access_sz_out = dl.getTypeStoreSize(rmw->getValOperand()->getType());
        return rmw->getPointerOperand();
      }
      if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
          cx && cx->getPointerAddressSpace() == kTargetAS && !cx->isVolatile()) {
        if (access_sz_out) *access_sz_out = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
        return cx->getPointerOperand();
      }
      return nullptr;
    };

    // Determine the minimum unaligned stack offset so aligned-frame accesses are only promoted
    // when their worst-case alignment range cannot overlap any unaligned slot or caller frame.
    int64_t min_unaligned_off = kEntryStackOff;
    for (auto& BB : F) {
      for (auto& I : BB) {
        llvm::Value* ptr_op = get_promotable_mem_access(I);
        if (!ptr_op) continue;
        if (auto info = extract_stack_ptr_off(ptr_op)) {
          if (info->align_req == 0 && info->off >= 0) {
            min_unaligned_off = std::min(min_unaligned_off, info->off);
          }
        } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) {
          if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
              bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub)) {
            const unsigned max_side = (bo->getOpcode() == llvm::Instruction::Sub) ? 1u : 2u;
            for (unsigned side = 0; side < max_side; ++side) {
              if (auto o = resolve_off(bo->getOperand(side));
                  o && o->align_req == 0 && o->off >= 0 && o->off < kEntryStackOff) {
                min_unaligned_off = std::min(min_unaligned_off, o->off);
              }
            }
          }
        }
      }
    }

    struct AlignedRange {
      int64_t lo = 0;
      int64_t hi = 0;
    };
    std::vector<AlignedRange> unsafe_aligned_ranges;
    auto is_aligned_access_safe = [&](const OffInfo& info, uint64_t access_sz) -> bool {
      if (info.align_req == 0) return true;
      int64_t align_i = static_cast<int64_t>(info.align_req);
      if (info.off < align_i || access_sz == 0 || access_sz > stack_size) return false;
      int64_t end_off = 0;
      if (__builtin_add_overflow(info.off, static_cast<int64_t>(access_sz), &end_off)) return false;
      if (static_cast<uint64_t>(end_off) > stack_size) return false;
      int64_t align_hi = 0;
      if (__builtin_add_overflow(info.off, align_i, &align_hi)) return false;
      return end_off < min_unaligned_off && align_hi <= min_unaligned_off;
    };
    for (auto& BB : F) {
      for (auto& I : BB) {
        uint64_t access_sz = 0;
        llvm::Value* ptr_op = get_promotable_mem_access(I, &access_sz);
        if (!ptr_op) continue;
        if (auto info = extract_stack_ptr_off(ptr_op); info && info->align_req > 0) {
          if (!is_aligned_access_safe(*info, access_sz)) {
            int64_t align_i = static_cast<int64_t>(info->align_req);
            int64_t lo = 0;
            if (!__builtin_sub_overflow(info->off, align_i, &lo)) {
              lo = std::max<int64_t>(0, lo);
            }
            int64_t hi = std::numeric_limits<int64_t>::max();
            int64_t tmp_hi = 0;
            if (!__builtin_add_overflow(info->off, align_i, &tmp_hi) &&
                access_sz <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
                !__builtin_add_overflow(tmp_hi, static_cast<int64_t>(access_sz), &hi)) {
              // Exact non-overflowing upper bound in `hi`.
            } else {
              hi = std::numeric_limits<int64_t>::max();
            }
            unsafe_aligned_ranges.push_back(AlignedRange{lo, hi});
          }
        }
      }
    }
    auto overlaps_unsafe_aligned = [&](int64_t off, uint64_t sz) -> bool {
      if (unsafe_aligned_ranges.empty()) return false;
      int64_t hi = 0;
      if (__builtin_add_overflow(off, static_cast<int64_t>(sz), &hi)) return true;
      for (const auto& r : unsafe_aligned_ranges) {
        if (off < r.hi && r.lo < hi) return true;
      }
      return false;
    };

    // Pre-scan positive-offset local stores (`>= kEntryStackOff`, e.g., Win64 home/shadow space spills)
    // and compute DominatorTree so caller stack arguments are only treated as local spills when
    // dominating stores cover the full loaded byte range.
    llvm::DominatorTree DT(F);
    struct PosStore {
      llvm::Instruction* si;
      int64_t off;
      uint64_t sz;
    };
    std::vector<PosStore> pos_stores;
    for (auto& BB : F) {
      for (auto& I : BB) {
        llvm::Value* ptr_op = nullptr;
        uint64_t sz = 0;
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I);
            si && si->getPointerAddressSpace() == kTargetAS && !si->isVolatile() && !si->isAtomic()) {
          ptr_op = si->getPointerOperand();
          sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && rmw->getPointerAddressSpace() == kTargetAS && !rmw->isVolatile()) {
          ptr_op = rmw->getPointerOperand();
          sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && cx->getPointerAddressSpace() == kTargetAS && !cx->isVolatile()) {
          ptr_op = cx->getPointerOperand();
          sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
        }
        if (ptr_op) {
          if (auto info = extract_stack_ptr_off(ptr_op)) {
            if (info->align_req == 0 && info->off >= kEntryStackOff) {
              pos_stores.push_back(PosStore{&I, info->off, sz});
            }
          }
        }
      }
    }
    auto has_dominating_local_store = [&](llvm::Instruction* user, int64_t load_off, uint64_t load_sz) -> bool {
      for (uint64_t b = 0; b < load_sz; ++b) {
        int64_t byte_off = load_off + static_cast<int64_t>(b);
        bool covered = false;
        for (const auto& ps : pos_stores) {
          if (ps.si != user && byte_off >= ps.off && byte_off < ps.off + static_cast<int64_t>(ps.sz) &&
              DT.dominates(ps.si, user)) {
            covered = true;
            break;
          }
        }
        if (!covered) return false;
      }
      return load_sz > 0;
    };

    auto is_callee_shadow_space = [&](int64_t off, uint64_t sz) -> bool {
      if (is_raw_state_abi || arch != Arch::X86_64 || sz == 0) return false;
      int64_t end_off = 0;
      if (__builtin_add_overflow(off, static_cast<int64_t>(sz), &end_off)) return false;
      return off >= kEntryStackOff + 8 && end_off <= kEntryStackOff + 0x28;
    };

    // Detect entry-block stores seeding declared stack-passed LLVM `Argument`s into `stack_alloca`
    // at `off >= kEntryStackOff` so reads/writes wholly inside declared parameter slots promote
    // directly into `stack_alloca` (forwarding `%arg_stk_i` via SROA) instead of being redirected
    // to `@llvm.addressofreturnaddress()`.
    std::unordered_set<int64_t> declared_param_bytes;
    if (!is_raw_state_abi) {
      auto is_entry_arg_val = [](const llvm::Value* v) -> bool {
        for (int depth = 0; depth < 4 && v; ++depth) {
          if (llvm::isa<llvm::Argument>(v)) return true;
          if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(v)) {
            v = bc->getOperand(0);
          } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
            v = ze->getOperand(0);
          } else {
            break;
          }
        }
        return false;
      };
      for (llvm::Instruction& I : F.getEntryBlock()) {
        auto* si = llvm::dyn_cast<llvm::StoreInst>(&I);
        if (!si || si->isVolatile() || si->isAtomic() || si->getPointerAddressSpace() != ir::kLocalAS) continue;
        if (!is_entry_arg_val(si->getValueOperand())) continue;
        llvm::APInt off_ap = ir::gep_offset_apint(dl, si->getPointerOperand());
        const llvm::Value* base =
            si->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, off_ap, /*AllowNonInbounds=*/true);
        if (base != stack_alloca || off_ap.isNegative() || off_ap.getActiveBits() > 63) continue;
        const int64_t off = static_cast<int64_t>(off_ap.getZExtValue());
        const uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
        if (off >= kEntryStackOff && sz > 0 && static_cast<uint64_t>(off) + sz <= stack_size) {
          for (uint64_t b = 0; b < sz; ++b) {
            declared_param_bytes.insert(off + static_cast<int64_t>(b));
          }
        }
      }
    }
    auto is_declared_param_slot = [&](int64_t off, uint64_t sz) -> bool {
      if (declared_param_bytes.empty() || sz == 0 || off < kEntryStackOff) return false;
      int64_t end_off = 0;
      if (__builtin_add_overflow(off, static_cast<int64_t>(sz), &end_off)) return false;
      for (uint64_t b = 0; b < sz; ++b) {
        if (!declared_param_bytes.contains(off + static_cast<int64_t>(b))) return false;
      }
      return true;
    };

    // Any caller-stack byte (`>= kEntryStackOff`) outside Win64 callee shadow space and declared
    // stack-passed entry parameters written by a local store, any byte read without a dominating
    // local store, plus the transitive closure of overlapping positive-offset stores must stay in
    // `caller_frame_base` (`addrspace(0)`) so caller memory is preserved and overlapping accesses
    // never split across two bases.
    std::unordered_set<int64_t> caller_frame_bytes;
    for (const auto& ps : pos_stores) {
      if (!is_callee_shadow_space(ps.off, ps.sz) && !is_declared_param_slot(ps.off, ps.sz)) {
        for (uint64_t b = 0; b < ps.sz; ++b) {
          caller_frame_bytes.insert(ps.off + static_cast<int64_t>(b));
        }
      }
    }
    for (auto& BB : F) {
      for (auto& I : BB) {
        llvm::Value* ptr_op = nullptr;
        uint64_t access_sz = 0;
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
          ptr_op = li->getPointerOperand();
          access_sz = dl.getTypeStoreSize(li->getType());
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && rmw->getPointerAddressSpace() == kTargetAS && !rmw->isVolatile()) {
          ptr_op = rmw->getPointerOperand();
          access_sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && cx->getPointerAddressSpace() == kTargetAS && !cx->isVolatile()) {
          ptr_op = cx->getPointerOperand();
          access_sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
        }
        if (!ptr_op) continue;
        auto info = extract_stack_ptr_off(ptr_op);
        if (info && info->align_req == 0 && info->off >= kEntryStackOff &&
            !is_declared_param_slot(info->off, access_sz) &&
            (!is_callee_shadow_space(info->off, access_sz) || !has_dominating_local_store(&I, info->off, access_sz))) {
          for (uint64_t b = 0; b < access_sz; ++b) {
            caller_frame_bytes.insert(info->off + static_cast<int64_t>(b));
          }
        }
      }
    }
    bool cf_changed = true;
    while (cf_changed) {
      cf_changed = false;
      for (const auto& ps : pos_stores) {
        bool overlaps = false;
        for (uint64_t b = 0; b < ps.sz; ++b) {
          if (caller_frame_bytes.contains(ps.off + static_cast<int64_t>(b))) {
            overlaps = true;
            break;
          }
        }
        if (overlaps) {
          for (uint64_t b = 0; b < ps.sz; ++b) {
            if (caller_frame_bytes.insert(ps.off + static_cast<int64_t>(b)).second) {
              cf_changed = true;
            }
          }
        }
      }
    }
    auto overlaps_caller_frame = [&](int64_t off, uint64_t sz) -> bool {
      for (uint64_t b = 0; b < sz; ++b) {
        if (caller_frame_bytes.contains(off + static_cast<int64_t>(b))) return true;
      }
      return false;
    };

    llvm::Value* caller_frame_base = nullptr;
    auto get_caller_frame_base = [&]() -> llvm::Value* {
      if (caller_frame_base) return caller_frame_base;
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
      llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::addressofreturnaddress,
                                                                {llvm::PointerType::get(ctx, 0)});
      caller_frame_base = eb.CreateCall(fn_aora, {}, "caller_sp_base");
      return caller_frame_base;
    };
    llvm::Value* raw_state_entry_sp = nullptr;
    auto get_raw_state_entry_sp = [&]() -> llvm::Value* {
      if (raw_state_entry_sp) return raw_state_entry_sp;
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
      auto* iptr_ty = llvm::Type::getIntNTy(ctx, arch_ptr_size(arch) * 8);
      llvm::Value* slot = eb.CreateInBoundsGEP(iptr_ty, F.getArg(0),
                                               llvm::ConstantInt::get(iptr_ty, sp_state_slot(arch)), "raw_sp_slot");
      raw_state_entry_sp = eb.CreateLoad(iptr_ty, slot, "raw_entry_sp");
      return raw_state_entry_sp;
    };
    auto emit_caller_stack_ptr = [&](llvm::IRBuilder<>& B, uint64_t rel) -> llvm::Value* {
      if (is_raw_state_abi) {
        auto* iptr_ty = llvm::Type::getIntNTy(ctx, arch_ptr_size(arch) * 8);
        llvm::Value* sp = get_raw_state_entry_sp();
        llvm::Value* addr = (rel == 0) ? sp : B.CreateAdd(sp, llvm::ConstantInt::get(iptr_ty, rel));
        return B.CreateIntToPtr(addr, llvm::PointerType::get(ctx, kTargetAS));
      }
      return emit_caller_stack_slot_ptr(B, mod, arch, rel, get_caller_frame_base());
    };

    auto dyn_stack_offset_in_bounds = [&](int64_t base_off, llvm::Value* dyn_idx, bool is_sub,
                                          uint64_t access_sz) -> bool {
      if (base_off < 0 || access_sz == 0 || access_sz > stack_size) return false;
      llvm::ConstantRange dyn_r = ir::compute_value_range64(dyn_idx, dl, arch, 8);
      if (dyn_r.isEmptySet() || dyn_r.isFullSet()) return false;
      llvm::ConstantRange base_r(llvm::APInt(64, static_cast<uint64_t>(base_off)));
      llvm::ConstantRange full_r = is_sub ? base_r.sub(dyn_r) : base_r.add(dyn_r);
      if (full_r.isEmptySet() || full_r.isFullSet() || full_r.isWrappedSet() || full_r.getSignedMin().isNegative()) {
        return false;
      }
      if (full_r.getUnsignedMax().ugt(stack_size - access_sz)) return false;
      if (!caller_frame_bytes.empty()) {
        uint64_t local_limit = static_cast<uint64_t>(kEntryStackOff);
        if (access_sz > local_limit || full_r.getUnsignedMax().ugt(local_limit - access_sz)) return false;
      }
      return true;
    };

    std::vector<llvm::Instruction*> to_erase;
    std::unordered_set<llvm::Instruction*> skipped_unbounded;
    auto proven_off_align = [](uint64_t off, uint64_t max_align) -> llvm::Align {
      const uint64_t cap = std::bit_floor(std::max<uint64_t>(1, max_align));
      if (off == 0) return llvm::Align(cap);
      const uint64_t low_bit = uint64_t{1} << std::countr_zero(off);
      return llvm::Align(std::min<uint64_t>(cap, low_bit));
    };
    auto resolve_atomic_dst = [&](llvm::IRBuilder<>& B, llvm::Instruction* inst, llvm::Value* ptr_op,
                                  uint64_t access_sz, llvm::Align& out_align) -> llvm::Value* {
      auto info = extract_stack_ptr_off(ptr_op);
      if (!info) return nullptr;
      if (access_sz == 0 || info->off < 0 || !is_aligned_access_safe(*info, access_sz) ||
          overlaps_unsafe_aligned(info->off, access_sz)) {
        skipped_unbounded.insert(inst);
        return nullptr;
      }
      if (info->align_req == 0 && info->off >= kEntryStackOff &&
          (overlaps_caller_frame(info->off, access_sz) ||
           (!is_declared_param_slot(info->off, access_sz) &&
            (!is_callee_shadow_space(info->off, access_sz) ||
             !has_dominating_local_store(inst, info->off, access_sz))))) {
        const uint64_t rel = static_cast<uint64_t>(info->off - kEntryStackOff);
        out_align = proven_off_align(rel, std::min<uint64_t>(access_sz, arch_ptr_size(arch)));
        return emit_caller_stack_ptr(B, rel);
      }
      if (info->off >= 0 && static_cast<uint64_t>(info->off) + access_sz <= stack_size) {
        out_align = proven_off_align(static_cast<uint64_t>(info->off), access_sz);
        required_stack_align = std::max(required_stack_align, std::max<uint64_t>(info->align_req, out_align.value()));
        return B.CreateInBoundsGEP(i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(ctx), info->off));
      }
      return nullptr;
    };
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic()) continue;
          uint64_t access_sz = dl.getTypeStoreSize(li->getType());
          auto info = extract_stack_ptr_off(li->getPointerOperand());
          if (!info) {
            // Dynamic indexed local stack load: `inttoptr(add/sub(stack_base_off, dyn_idx))`
            if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand())) {
              if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                  bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub)) {
                const bool is_sub = (bo->getOpcode() == llvm::Instruction::Sub);
                std::optional<OffInfo> base_info;
                llvm::Value* dyn_idx = nullptr;
                if (auto o0 = resolve_off(bo->getOperand(0));
                    o0 && o0->align_req == 0 && o0->off >= 0 && o0->off < kEntryStackOff) {
                  base_info = o0;
                  dyn_idx = bo->getOperand(1);
                } else if (!is_sub) {
                  if (auto o1 = resolve_off(bo->getOperand(1));
                      o1 && o1->align_req == 0 && o1->off >= 0 && o1->off < kEntryStackOff) {
                    base_info = o1;
                    dyn_idx = bo->getOperand(0);
                  }
                }
                if (base_info && dyn_idx) {
                  if (unsafe_aligned_ranges.empty() &&
                      dyn_stack_offset_in_bounds(base_info->off, dyn_idx, is_sub, access_sz)) {
                    llvm::IRBuilder<> B(li);
                    auto* i64_ty = llvm::Type::getInt64Ty(ctx);
                    llvm::Value* idx64 = (arch == Arch::X86) ? B.CreateSExtOrTrunc(dyn_idx, i64_ty)
                                                             : B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                    llvm::Value* full_off = is_sub ? B.CreateSub(llvm::ConstantInt::get(i64_ty, base_info->off), idx64)
                                                   : B.CreateAdd(llvm::ConstantInt::get(i64_ty, base_info->off), idx64);
                    llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca, full_off);
                    auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
                    if (auto* md = li->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
                      new_li->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
                    }
                    li->replaceAllUsesWith(new_li);
                    to_erase.push_back(li);
                    ++promoted;
                  } else {
                    skipped_unbounded.insert(li);
                  }
                }
              }
            }
            continue;
          }
          if (info->off < 0) continue;
          if (!is_aligned_access_safe(*info, access_sz) || overlaps_unsafe_aligned(info->off, access_sz)) {
            skipped_unbounded.insert(li);
            continue;
          }

          // Caller stack arguments (`[esp + 4..]` on x86, `[rsp + 0x28..]` on x64) not locally spilled:
          // bind via `ptrtoint(@llvm.addressofreturnaddress()) + rel_off` -> `ptr` (addrspace(0)) so
          // host stack accesses stay in addrspace(0) while avoiding BasicAA OOB assumptions on the
          // return-address slot.
          if (info->align_req == 0 && info->off >= kEntryStackOff &&
              (overlaps_caller_frame(info->off, access_sz) ||
               (!is_declared_param_slot(info->off, access_sz) &&
                (!is_callee_shadow_space(info->off, access_sz) ||
                 !has_dominating_local_store(li, info->off, access_sz))))) {
            llvm::IRBuilder<> B(li);
            llvm::Value* arg_ptr = emit_caller_stack_ptr(B, static_cast<uint64_t>(info->off - kEntryStackOff));
            auto* new_li = B.CreateAlignedLoad(li->getType(), arg_ptr, li->getAlign(), false);
            if (auto* md = li->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_li->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
            continue;
          }

          if (static_cast<uint64_t>(info->off) + access_sz > stack_size) continue;

          if (info->align_req > 0) required_stack_align = std::max(required_stack_align, info->align_req);
          llvm::IRBuilder<> B(li);
          llvm::Value* gep =
              B.CreateInBoundsGEP(i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(ctx), info->off));
          auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
          if (auto* md = li->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
            new_li->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
          }
          li->replaceAllUsesWith(new_li);
          to_erase.push_back(li);
          ++promoted;
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          uint64_t access_sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          auto info = extract_stack_ptr_off(si->getPointerOperand());
          if (info && (!is_aligned_access_safe(*info, access_sz) || overlaps_unsafe_aligned(info->off, access_sz))) {
            skipped_unbounded.insert(si);
            continue;
          }
          if (info && info->align_req == 0 && info->off >= kEntryStackOff &&
              (overlaps_caller_frame(info->off, access_sz) ||
               (!is_declared_param_slot(info->off, access_sz) && !is_callee_shadow_space(info->off, access_sz)))) {
            llvm::IRBuilder<> B(si);
            llvm::Value* arg_ptr = emit_caller_stack_ptr(B, static_cast<uint64_t>(info->off - kEntryStackOff));
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), arg_ptr, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_si->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            to_erase.push_back(si);
            ++promoted;
            continue;
          }
          if (info && info->off >= 0 && static_cast<uint64_t>(info->off) + access_sz <= stack_size) {
            if (info->align_req > 0) required_stack_align = std::max(required_stack_align, info->align_req);
            llvm::IRBuilder<> B(si);
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca,
                                                   llvm::ConstantInt::get(llvm::Type::getInt64Ty(ctx), info->off));
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_si->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            to_erase.push_back(si);
            ++promoted;
            continue;
          }
          // Dynamic indexed local stack store: `inttoptr(add/sub(stack_base_off, dyn_idx))`
          // (e.g. `mov [rsp + rcx], al` inside XOR string-decryptor loops after __chkstk).
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(si->getPointerOperand())) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub)) {
              const bool is_sub = (bo->getOpcode() == llvm::Instruction::Sub);
              std::optional<OffInfo> base_info;
              llvm::Value* dyn_idx = nullptr;
              if (auto o0 = resolve_off(bo->getOperand(0));
                  o0 && o0->align_req == 0 && o0->off >= 0 && o0->off < kEntryStackOff) {
                base_info = o0;
                dyn_idx = bo->getOperand(1);
              } else if (!is_sub) {
                if (auto o1 = resolve_off(bo->getOperand(1));
                    o1 && o1->align_req == 0 && o1->off >= 0 && o1->off < kEntryStackOff) {
                  base_info = o1;
                  dyn_idx = bo->getOperand(0);
                }
              }
              if (base_info && dyn_idx) {
                if (unsafe_aligned_ranges.empty() &&
                    dyn_stack_offset_in_bounds(base_info->off, dyn_idx, is_sub, access_sz)) {
                  llvm::IRBuilder<> B(si);
                  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
                  llvm::Value* idx64 =
                      (arch == Arch::X86) ? B.CreateSExtOrTrunc(dyn_idx, i64_ty) : B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                  llvm::Value* full_off = is_sub ? B.CreateSub(llvm::ConstantInt::get(i64_ty, base_info->off), idx64)
                                                 : B.CreateAdd(llvm::ConstantInt::get(i64_ty, base_info->off), idx64);
                  llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca, full_off);
                  auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
                  if (auto* md = si->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
                    new_si->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
                  }
                  to_erase.push_back(si);
                  ++promoted;
                } else {
                  skipped_unbounded.insert(si);
                }
              }
            }
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          if (rmw->getPointerAddressSpace() != kTargetAS || rmw->isVolatile()) continue;
          llvm::IRBuilder<> B(rmw);
          const uint64_t access_sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
          llvm::Align eff_align(1);
          if (llvm::Value* dst_ptr = resolve_atomic_dst(B, rmw, rmw->getPointerOperand(), access_sz, eff_align)) {
            auto* new_rmw = B.CreateAtomicRMW(rmw->getOperation(), dst_ptr, rmw->getValOperand(), eff_align,
                                              rmw->getOrdering(), rmw->getSyncScopeID());
            if (auto* md = rmw->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_rmw->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            rmw->replaceAllUsesWith(new_rmw);
            to_erase.push_back(rmw);
            ++promoted;
          }
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
          if (cx->getPointerAddressSpace() != kTargetAS || cx->isVolatile()) continue;
          llvm::IRBuilder<> B(cx);
          const uint64_t access_sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
          llvm::Align eff_align(1);
          if (llvm::Value* dst_ptr = resolve_atomic_dst(B, cx, cx->getPointerOperand(), access_sz, eff_align)) {
            auto* new_cx =
                B.CreateAtomicCmpXchg(dst_ptr, cx->getCompareOperand(), cx->getNewValOperand(), eff_align,
                                      cx->getSuccessOrdering(), cx->getFailureOrdering(), cx->getSyncScopeID());
            if (auto* md = cx->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_cx->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            cx->replaceAllUsesWith(new_cx);
            to_erase.push_back(cx);
            ++promoted;
          }
        }
      }
    }

    for (auto* inst : to_erase)
      inst->eraseFromParent();

    auto may_reach_caller_frame = [&](llvm::Value* root) -> bool {
      std::unordered_set<llvm::Value*> seen;
      std::vector<llvm::Value*> work{root};
      while (!work.empty()) {
        llvm::Value* cur = work.back();
        work.pop_back();
        if (!cur || !seen.insert(cur).second) continue;
        if (auto o = resolve_off(cur)) {
          if (o->off >= kEntryStackOff) return true;
          continue;
        }
        if (auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
          work.push_back(ci->getOperand(0));
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
          work.push_back(bo->getOperand(0));
          work.push_back(bo->getOperand(1));
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
          work.push_back(sel->getTrueValue());
          work.push_back(sel->getFalseValue());
        } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
          for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            work.push_back(phi->getIncomingValue(i));
          }
        }
      }
      return false;
    };

    // Ensure any remaining dynamic `addrspace(1)` loads/stores provably derived from
    // `stack_alloca` within `[0, kEntryStackOff - access_sz]` on every path are rebound to
    // `addrspace(0)` without tainting caller frames or unbounded offsets.
    std::unordered_map<llvm::Value*, std::optional<llvm::ConstantRange>> range_memo;
    std::unordered_set<llvm::Value*> range_visiting;
    std::function<std::optional<llvm::ConstantRange>(llvm::Value*)> compute_stack_offset_range =
        [&](llvm::Value* cur) -> std::optional<llvm::ConstantRange> {
      if (!cur) return std::nullopt;
      if (auto it = range_memo.find(cur); it != range_memo.end()) return it->second;
      if (!range_visiting.insert(cur).second) return std::nullopt;

      std::optional<llvm::ConstantRange> res;
      if (auto o = resolve_off(cur)) {
        if (o->align_req == 0 && o->off >= 0 && static_cast<uint64_t>(o->off) < stack_size) {
          res = llvm::ConstantRange(llvm::APInt(64, static_cast<uint64_t>(o->off)));
        }
      } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
        auto opc = ci->getOpcode();
        if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
            ci->getOperand(0)->getType()->isIntegerTy() && ci->getOperand(0)->getType()->getIntegerBitWidth() >= 32) {
          res = compute_stack_offset_range(ci->getOperand(0));
        }
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur); bo && bo->getType()->isIntegerTy(ptr_bits)) {
        auto opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add) {
          llvm::Value* op0 = bo->getOperand(0);
          llvm::Value* op1 = bo->getOperand(1);
          auto r0 = compute_stack_offset_range(op0);
          auto r1 = compute_stack_offset_range(op1);
          if (r0 && !r1) {
            llvm::ConstantRange step = ir::compute_value_range64(op1, dl, arch, 8);
            if (!step.isEmptySet() && !step.isFullSet()) res = r0->add(step);
          } else if (r1 && !r0) {
            llvm::ConstantRange step = ir::compute_value_range64(op0, dl, arch, 8);
            if (!step.isEmptySet() && !step.isFullSet()) res = r1->add(step);
          }
        } else if (opc == llvm::Instruction::Sub) {
          auto r0 = compute_stack_offset_range(bo->getOperand(0));
          auto r1 = compute_stack_offset_range(bo->getOperand(1));
          if (r0 && !r1) {
            llvm::ConstantRange step = ir::compute_value_range64(bo->getOperand(1), dl, arch, 8);
            if (!step.isEmptySet() && !step.isFullSet()) res = r0->sub(step);
          }
        }
      } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
        auto rt = compute_stack_offset_range(sel->getTrueValue());
        auto rf = compute_stack_offset_range(sel->getFalseValue());
        if (rt && rf) res = rt->unionWith(*rf);
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
        if (phi->getNumIncomingValues() > 0) {
          llvm::ConstantRange acc(64, false);
          bool ok = true;
          for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            auto ri = compute_stack_offset_range(phi->getIncomingValue(i));
            if (!ri) {
              ok = false;
              break;
            }
            acc = acc.unionWith(*ri);
          }
          if (ok && !acc.isEmptySet()) res = acc;
        }
      }

      if (res && (res->isEmptySet() || res->isFullSet() || res->isWrappedSet() || res->getSignedMin().isNegative())) {
        res = std::nullopt;
      }
      range_visiting.erase(cur);
      range_memo[cur] = res;
      return res;
    };

    auto derives_from_stack = [&](llvm::Value* v, uint64_t access_sz) -> bool {
      if (!unsafe_aligned_ranges.empty() || !caller_frame_bytes.empty() || access_sz == 0 || access_sz > stack_size ||
          access_sz > static_cast<uint64_t>(kEntryStackOff)) {
        return false;
      }
      if (may_reach_caller_frame(v) || !ir::must_derive_from_alloca(v, stack_alloca, nullptr, dl)) {
        return false;
      }
      auto rng = compute_stack_offset_range(v);
      if (!rng) return false;
      uint64_t max_end = std::min<uint64_t>(stack_size, static_cast<uint64_t>(kEntryStackOff));
      return access_sz <= max_end && rng->getUnsignedMax().ule(max_end - access_sz);
    };
    auto* ptr0_ty = llvm::PointerType::get(ctx, 0);
    std::vector<llvm::Instruction*> cross_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
          if (li->isVolatile() || li->isAtomic() || skipped_unbounded.contains(li)) continue;
          uint64_t access_sz = dl.getTypeStoreSize(li->getType());
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0), access_sz)) {
            llvm::IRBuilder<> B(li);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            auto* new_li = B.CreateAlignedLoad(li->getType(), p0, li->getAlign(), false);
            if (auto* md = li->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_li->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            li->replaceAllUsesWith(new_li);
            cross_erase.push_back(li);
            ++promoted;
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && si->getPointerAddressSpace() == kTargetAS) {
          if (si->isVolatile() || si->isAtomic() || skipped_unbounded.contains(si)) continue;
          uint64_t access_sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(si->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0), access_sz)) {
            llvm::IRBuilder<> B(si);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), p0, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_si->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            cross_erase.push_back(si);
            ++promoted;
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I);
                   rmw && rmw->getPointerAddressSpace() == kTargetAS) {
          if (rmw->isVolatile() || skipped_unbounded.contains(rmw)) continue;
          uint64_t access_sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(rmw->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0), access_sz)) {
            llvm::IRBuilder<> B(rmw);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            required_stack_align = std::max(required_stack_align, rmw->getAlign().value());
            auto* new_rmw = B.CreateAtomicRMW(rmw->getOperation(), p0, rmw->getValOperand(), rmw->getAlign(),
                                              rmw->getOrdering(), rmw->getSyncScopeID());
            if (auto* md = rmw->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_rmw->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            rmw->replaceAllUsesWith(new_rmw);
            cross_erase.push_back(rmw);
            ++promoted;
          }
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I);
                   cx && cx->getPointerAddressSpace() == kTargetAS) {
          if (cx->isVolatile() || skipped_unbounded.contains(cx)) continue;
          uint64_t access_sz = dl.getTypeStoreSize(cx->getNewValOperand()->getType());
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cx->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0), access_sz)) {
            llvm::IRBuilder<> B(cx);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            required_stack_align = std::max(required_stack_align, cx->getAlign().value());
            auto* new_cx =
                B.CreateAtomicCmpXchg(p0, cx->getCompareOperand(), cx->getNewValOperand(), cx->getAlign(),
                                      cx->getSuccessOrdering(), cx->getFailureOrdering(), cx->getSyncScopeID());
            if (auto* md = cx->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
              new_cx->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
            }
            cx->replaceAllUsesWith(new_cx);
            cross_erase.push_back(cx);
            ++promoted;
          }
        }
      }
    }
    for (auto* inst : cross_erase) {
      inst->eraseFromParent();
    }
    if (required_stack_align > stack_alloca->getAlign().value()) {
      stack_alloca->setAlignment(llvm::Align(required_stack_align));
    }
  }
  return promoted;
}

uint32_t promote_memory_arena(llvm::Module& mod, Arch arch, VA base_va, uint32_t size, const std::string& alloca_name,
                              bool zero_init, bool assume_isolated, bool thread_private, bool localize_arena_ints) {
  if (size == 0) return 0;
  uint32_t promoted = 0;
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  const unsigned ptr_bits = arch_ptr_size(arch) * 8;
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);

  auto mask_va_g = [&](uint64_t v) -> uint64_t {
    return (arch == Arch::X86) ? (v & static_cast<uint64_t>(~uint32_t{0})) : v;
  };
  const uint64_t addr_max = (ptr_bits == 32) ? static_cast<uint64_t>(~uint32_t{0}) : ~uint64_t{0};
  const uint64_t base_masked_g = mask_va_g(base_va);
  const bool arena_no_wrap = (static_cast<uint64_t>(size) - 1ULL) <= (addr_max - base_masked_g);

  for (auto& F : mod) {
    if (F.isDeclaration()) continue;

    llvm::AllocaInst* arena_alloca = nullptr;
    for (auto& I : F.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getName() == alloca_name) {
          if (dl.getTypeAllocSize(ai->getAllocatedType()) >= size) {
            arena_alloca = ai;
          }
          break;
        }
      }
    }
    auto get_or_create_arena_alloca = [&]() -> llvm::AllocaInst* {
      if (arena_alloca) return arena_alloca;
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().begin());
      auto* arr_ty = llvm::ArrayType::get(i8_ty, size);
      arena_alloca = eb.CreateAlloca(arr_ty, nullptr, alloca_name);
      arena_alloca->setAlignment(llvm::Align(16));
      if (zero_init) {
        auto ins_pt = F.getEntryBlock().getFirstInsertionPt();
        while (ins_pt != F.getEntryBlock().end() && llvm::isa<llvm::AllocaInst>(&*ins_pt)) {
          ++ins_pt;
        }
        llvm::IRBuilder<> init_b(&F.getEntryBlock(), ins_pt);
        init_b.CreateMemSet(arena_alloca, llvm::ConstantInt::get(i8_ty, 0), size, llvm::Align(16));
      }
      return arena_alloca;
    };

    auto mask_va = [&](uint64_t v) -> uint64_t {
      return (arch == Arch::X86) ? (v & static_cast<uint64_t>(~uint32_t{0})) : v;
    };
    const uint64_t base_masked = mask_va(base_va);

    auto compute_addr_rel_range = [&](llvm::Value* int_v, int64_t extra_const, uint64_t shift_base_va,
                                      llvm::ConstantRange& out_rel) -> bool {
      if (!int_v || !int_v->getType()->isIntegerTy()) return false;
      unsigned bw = int_v->getType()->getIntegerBitWidth();
      if (bw == 0 || bw > 64) return false;
      llvm::ConstantRange r = ir::compute_value_range_native(int_v, dl, 12);
      if (r.isEmptySet() || r.isFullSet()) return false;
      if (bw < ptr_bits) r = r.zeroExtend(ptr_bits);
      else if (bw > ptr_bits) r = r.truncate(ptr_bits);
      if (extra_const != 0) {
        r = r.add(llvm::ConstantRange(llvm::APInt(ptr_bits, static_cast<uint64_t>(extra_const))));
      }
      out_rel = r.sub(llvm::ConstantRange(llvm::APInt(ptr_bits, mask_va(shift_base_va))));
      return !out_rel.isEmptySet() && !out_rel.isFullSet() && !out_rel.isWrappedSet();
    };

    auto match_arena_int = [&](llvm::Value* int_v, int64_t extra_const, uint64_t access_sz,
                               llvm::IRBuilder<>* B) -> llvm::Value* {
      if (!int_v || !int_v->getType()->isIntegerTy() || access_sz == 0 || access_sz > size) return nullptr;
      unsigned bw = int_v->getType()->getIntegerBitWidth();
      if (bw == 0 || bw > 64) return nullptr;

      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(int_v)) {
        uint64_t raw = ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
        uint64_t va = mask_va(raw + static_cast<uint64_t>(extra_const));
        if (va >= base_masked && (va - base_masked) <= size - access_sz) {
          return llvm::ConstantInt::get(i64_ty, va - base_masked);
        }
        return nullptr;
      }

      llvm::ConstantRange rel_r(ptr_bits, false);
      if (!compute_addr_rel_range(int_v, extra_const, base_va, rel_r)) return nullptr;
      if (rel_r.getUnsignedMax().ugt(size - access_sz)) return nullptr;

      if (!B) return int_v;  // Dry-run probe: do not emit IR
      llvm::Value* eff_int = (bw == ptr_bits) ? int_v : B->CreateZExtOrTrunc(int_v, iptr_ty);
      uint64_t eff_base = mask_va(base_masked - static_cast<uint64_t>(extra_const));
      llvm::Value* rel_ptr =
          (eff_base == 0) ? eff_int : B->CreateSub(eff_int, llvm::ConstantInt::get(iptr_ty, eff_base));
      return (rel_ptr->getType() == i64_ty) ? rel_ptr : B->CreateZExt(rel_ptr, i64_ty);
    };

    auto may_alias_int = [&](llvm::Value* int_v, int64_t extra_const, uint64_t access_sz) -> bool {
      if (!int_v || access_sz == 0) return true;
      uint64_t span = 0;
      if (__builtin_add_overflow(static_cast<uint64_t>(size), access_sz - 1, &span)) return true;
      if (ptr_bits == 32 && span >= (1ULL << 32)) return true;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(int_v); ci && ci->getValue().getActiveBits() <= 64) {
        uint64_t raw = ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
        uint64_t va = mask_va(raw + static_cast<uint64_t>(extra_const));
        uint64_t lo_base = mask_va(base_masked - (access_sz - 1));
        uint64_t dist = mask_va(va - lo_base);
        return dist < span;
      }
      llvm::ConstantRange shifted(ptr_bits, false);
      if (!compute_addr_rel_range(int_v, extra_const, base_va - (access_sz - 1), shifted)) return true;
      return !shifted.getUnsignedMin().uge(span);
    };

    auto may_alias_ptr = [&](llvm::Value* ptr_op, uint64_t access_sz) -> bool {
      int64_t extra_const = 0;
      llvm::Value* int_v = ir::unwrap_target_int_offset(ptr_op, dl, extra_const);
      return may_alias_int(int_v, extra_const, access_sz);
    };

    auto match_arena_offset = [&](llvm::Value* ptr_op, uint64_t access_sz, llvm::IRBuilder<>& B) -> llvm::Value* {
      int64_t extra_const = 0;
      llvm::Value* int_v = ir::unwrap_target_int_offset(ptr_op, dl, extra_const);
      return match_arena_int(int_v, extra_const, access_sz, &B);
    };

    struct SelectPtrSplit {
      llvm::WeakTrackingVH cond;
      llvm::WeakTrackingVH t_int;
      int64_t t_extra = 0;
      bool t_in = false;
      llvm::WeakTrackingVH f_int;
      int64_t f_extra = 0;
      bool f_in = false;
    };

    auto match_select_ptr = [&](llvm::Value* ptr_op, uint64_t sz, SelectPtrSplit& out) -> bool {
      int64_t extra_const = 0;
      llvm::Value* int_v = ir::unwrap_target_int_offset(ptr_op, dl, extra_const);
      if (auto* sel = llvm::dyn_cast_or_null<llvm::SelectInst>(int_v);
          sel && sel->getCondition()->getType()->isIntegerTy(1)) {
        bool t_in = match_arena_int(sel->getTrueValue(), extra_const, sz, nullptr) != nullptr;
        bool f_in = match_arena_int(sel->getFalseValue(), extra_const, sz, nullptr) != nullptr;
        if (t_in || f_in) {
          out = SelectPtrSplit{sel->getCondition(),  sel->getTrueValue(), extra_const, t_in,
                               sel->getFalseValue(), extra_const,         f_in};
          return true;
        }
      }
      llvm::APInt outer_extra_ap(ptr_bits, 0);
      llvm::Value* cur = ptr_op;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        llvm::APInt ap = ir::gep_offset_apint(dl, gep);
        if (!gep->accumulateConstantOffset(dl, ap)) return false;
        outer_extra_ap += ap.sextOrTrunc(ptr_bits);
        cur = gep->getPointerOperand();
      }
      if (auto* psel = llvm::dyn_cast<llvm::SelectInst>(cur); psel && psel->getCondition()->getType()->isIntegerTy(1)) {
        int64_t te = 0;
        int64_t fe = 0;
        llvm::Value* ti = ir::unwrap_target_int_offset(psel->getTrueValue(), dl, te);
        llvm::Value* fi = ir::unwrap_target_int_offset(psel->getFalseValue(), dl, fe);
        if (ti && fi) {
          te = (llvm::APInt(ptr_bits, static_cast<uint64_t>(te), /*isSigned=*/true) + outer_extra_ap).getSExtValue();
          fe = (llvm::APInt(ptr_bits, static_cast<uint64_t>(fe), /*isSigned=*/true) + outer_extra_ap).getSExtValue();
          bool t_in = match_arena_int(ti, te, sz, nullptr) != nullptr;
          bool f_in = match_arena_int(fi, fe, sz, nullptr) != nullptr;
          if (t_in || f_in) {
            out = SelectPtrSplit{psel->getCondition(), ti, te, t_in, fi, fe, f_in};
            return true;
          }
        }
      }
      return false;
    };

    // Phase 1: Dry-run classification of all candidate accesses before mutating IR.
    std::vector<llvm::LoadInst*> loads_to_promote;
    std::vector<llvm::StoreInst*> stores_to_promote;
    std::vector<llvm::AtomicRMWInst*> rmws_to_promote;
    std::vector<std::pair<llvm::LoadInst*, SelectPtrSplit>> select_loads_to_split;
    std::vector<std::pair<llvm::StoreInst*, SelectPtrSplit>> select_stores_to_split;
    std::unordered_set<const llvm::Instruction*> handled_mem;

    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic()) continue;
          uint64_t sz = dl.getTypeStoreSize(li->getType());
          int64_t extra_const = 0;
          llvm::Value* int_v = ir::unwrap_target_int_offset(li->getPointerOperand(), dl, extra_const);
          if (match_arena_int(int_v, extra_const, sz, nullptr) != nullptr) {
            loads_to_promote.push_back(li);
            handled_mem.insert(li);
          } else {
            SelectPtrSplit sp;
            if (match_select_ptr(li->getPointerOperand(), sz, sp)) {
              select_loads_to_split.emplace_back(li, sp);
              handled_mem.insert(li);
            }
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          int64_t extra_const = 0;
          llvm::Value* int_v = ir::unwrap_target_int_offset(si->getPointerOperand(), dl, extra_const);
          if (match_arena_int(int_v, extra_const, sz, nullptr) != nullptr) {
            stores_to_promote.push_back(si);
            handled_mem.insert(si);
          } else {
            SelectPtrSplit sp;
            if (match_select_ptr(si->getPointerOperand(), sz, sp)) {
              select_stores_to_split.emplace_back(si, sp);
              handled_mem.insert(si);
            }
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          if (rmw->getPointerAddressSpace() != kTargetAS || rmw->isVolatile()) continue;
          uint64_t sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
          int64_t extra_const = 0;
          llvm::Value* int_v = ir::unwrap_target_int_offset(rmw->getPointerOperand(), dl, extra_const);
          if (match_arena_int(int_v, extra_const, sz, nullptr) != nullptr) {
            rmws_to_promote.push_back(rmw);
            handled_mem.insert(rmw);
          }
        }
      }
    }

    auto is_arena_int_const = [&](llvm::Value* v, uint64_t& out_off) -> bool {
      if (!localize_arena_ints || !arena_no_wrap) return false;
      auto* ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(v);
      if (!ci || ci->getBitWidth() != ptr_bits) return false;
      const uint64_t va = mask_va(ci->getZExtValue());
      if (va < base_masked || (va - base_masked) >= size) return false;
      out_off = va - base_masked;
      return true;
    };
    auto is_localizable_call_arg = [&](const llvm::CallBase* cb, unsigned oi) -> bool {
      if (!assume_isolated || !cb || cb->isInlineAsm() || oi >= cb->arg_size() ||
          cb->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
        return false;
      }
      if (const auto* cf = cb->getCalledFunction()) {
        if (!cf->isDeclaration() || cf->isIntrinsic() || cf->getName().starts_with(intrinsics::kKaryoPrefix)) {
          return false;
        }
      }
      return true;
    };
    llvm::SmallPtrSet<const llvm::Instruction*, 16> split_mem_set;
    for (const auto& [li, _] : select_loads_to_split)
      split_mem_set.insert(li);
    for (const auto& [si, _] : select_stores_to_split)
      split_mem_set.insert(si);

    // Whitelist strictly address-propagating instructions (plus isolated local-alloca spills and
    // non-callee arguments of external calls when `assume_isolated` is set) and verify downstream
    // dataflow never feeds bit-level/ordering/escaping consumers.
    auto is_rewritable_arena_int_op = [&](const llvm::Instruction& I, unsigned oi) -> bool {
      if (llvm::isa<llvm::PHINode>(&I)) return true;
      if (llvm::isa<llvm::SelectInst>(&I)) return oi == 1 || oi == 2;
      if (llvm::isa<llvm::IntToPtrInst>(&I)) return oi == 0;
      if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        const unsigned opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add) return true;
        if (opc == llvm::Instruction::Sub) return oi == 0;
        if (opc == llvm::Instruction::Or) {
          const auto* pdi = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
          return pdi && pdi->isDisjoint();
        }
        return false;
      }
      if (assume_isolated) {
        if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
          return is_localizable_call_arg(cb, oi);
        }
        if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && oi == 0 && si->getPointerAddressSpace() == 0) {
          const llvm::Value* root_p = si->getPointerOperand()->stripPointerCasts();
          while (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(root_p)) {
            root_p = gep->getPointerOperand()->stripPointerCasts();
          }
          return llvm::isa<llvm::AllocaInst>(root_p);
        }
      }
      return false;
    };
    auto ptr_cone_is_safe = [&](const llvm::Instruction* ptr_root) -> bool {
      llvm::SmallVector<const llvm::Value*, 16> pwork{ptr_root};
      llvm::SmallPtrSet<const llvm::Value*, 32> pseen{ptr_root};
      while (!pwork.empty()) {
        const llvm::Value* pv = pwork.pop_back_val();
        for (const llvm::Use& pu : pv->uses()) {
          const llvm::User* pU = pu.getUser();
          if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(pU)) {
            if (pu.getOperandNo() != li->getPointerOperandIndex() || li->isVolatile() || li->isAtomic() ||
                split_mem_set.contains(li)) {
              return false;
            }
          } else if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(pU)) {
            if (pu.getOperandNo() != si->getPointerOperandIndex() || si->isVolatile() || si->isAtomic() ||
                split_mem_set.contains(si)) {
              return false;
            }
          } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(pU)) {
            if (pu.getOperandNo() != 0) return false;
            if (pseen.insert(gep).second) pwork.push_back(gep);
          } else if (llvm::isa<llvm::BitCastOperator>(pU)) {
            if (pseen.insert(pU).second) pwork.push_back(pU);
          } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(pU)) {
            if (pu.getOperandNo() == 0) return false;
            if (pseen.insert(sel).second) pwork.push_back(sel);
          } else if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(pU)) {
            if (pseen.insert(phi).second) pwork.push_back(phi);
          } else {
            return false;
          }
        }
      }
      return true;
    };
    auto arena_int_cone_is_safe = [&](const llvm::Instruction* root) -> bool {
      llvm::SmallVector<const llvm::Instruction*, 16> work{root};
      llvm::SmallPtrSet<const llvm::Instruction*, 32> seen{root};
      while (!work.empty()) {
        const llvm::Instruction* cur = work.pop_back_val();
        if (llvm::isa<llvm::IntToPtrInst>(cur)) {
          if (!ptr_cone_is_safe(cur)) return false;
          continue;
        }
        if (llvm::isa<llvm::StoreInst>(cur) || llvm::isa<llvm::CallBase>(cur)) continue;
        for (const llvm::Use& u : cur->uses()) {
          const auto* ui = llvm::dyn_cast<llvm::Instruction>(u.getUser());
          if (!ui) return false;
          if (llvm::isa<llvm::IntToPtrInst>(ui)) {
            if (!ptr_cone_is_safe(ui)) return false;
            continue;
          }
          if (llvm::isa<llvm::PHINode>(ui)) {
            if (seen.insert(ui).second) work.push_back(ui);
            continue;
          }
          if (llvm::isa<llvm::SelectInst>(ui)) {
            if (u.getOperandNo() == 0) return false;
            if (seen.insert(ui).second) work.push_back(ui);
            continue;
          }
          if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(ui)) {
            const unsigned opc = bo->getOpcode();
            if (opc == llvm::Instruction::Add || (opc == llvm::Instruction::Sub && u.getOperandNo() == 0)) {
              if (seen.insert(ui).second) work.push_back(ui);
              continue;
            }
            if (opc == llvm::Instruction::Or) {
              const auto* pdi = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
              if (pdi && pdi->isDisjoint()) {
                if (seen.insert(ui).second) work.push_back(ui);
                continue;
              }
            }
            return false;
          }
          if (assume_isolated) {
            if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(ui)) {
              if (is_localizable_call_arg(cb, u.getOperandNo())) continue;
              return false;
            }
            if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(ui);
                si && u.getOperandNo() == 0 && si->getPointerAddressSpace() == 0) {
              const llvm::Value* root_p = si->getPointerOperand()->stripPointerCasts();
              while (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(root_p)) {
                root_p = gep->getPointerOperand()->stripPointerCasts();
              }
              if (llvm::isa<llvm::AllocaInst>(root_p)) continue;
            }
          }
          return false;
        }
      }
      return true;
    };
    auto collect_arena_int_uses = [&](bool skip_handled_mem) -> std::vector<std::pair<llvm::Instruction*, unsigned>> {
      std::vector<std::pair<llvm::Instruction*, unsigned>> uses;
      if (!localize_arena_ints || !arena_no_wrap) return uses;
      for (auto& BB : F) {
        for (auto& I : BB) {
          if (skip_handled_mem && handled_mem.contains(&I)) continue;
          const unsigned nops = I.getNumOperands();
          bool checked_cone = false;
          bool cone_ok = false;
          for (unsigned oi = 0; oi < nops; ++oi) {
            if (!is_rewritable_arena_int_op(I, oi)) continue;
            uint64_t off = 0;
            if (!is_arena_int_const(I.getOperand(oi), off)) continue;
            if (!checked_cone) {
              cone_ok = arena_int_cone_is_safe(&I);
              checked_cone = true;
            }
            if (cone_ok) uses.emplace_back(&I, oi);
          }
        }
      }
      return uses;
    };
    const bool has_arena_int_consts = !collect_arena_int_uses(/*skip_handled_mem=*/true).empty();

    if (loads_to_promote.empty() && stores_to_promote.empty() && rmws_to_promote.empty() &&
        select_loads_to_split.empty() && select_stores_to_split.empty() && !has_arena_int_consts) {
      if (thread_private && arena_alloca) {
        promoted += lower_private_alloca_atomic_rmws(F, arena_alloca, /*force_thread_private=*/true);
      }
      continue;
    }

    // Check fail-closed alias safety when `!assume_isolated`.
    if (!assume_isolated) {
      bool existing_alloca_has_write = false;
      if (arena_alloca) {
        std::unordered_set<const llvm::Value*> seen_a{arena_alloca};
        std::vector<const llvm::Value*> work_a{arena_alloca};
        while (!work_a.empty() && !existing_alloca_has_write) {
          const llvm::Value* cur = work_a.back();
          work_a.pop_back();
          for (const llvm::User* u : cur->users()) {
            if (llvm::isa<llvm::GEPOperator>(u) || llvm::isa<llvm::BitCastInst>(u)) {
              if (seen_a.insert(u).second) work_a.push_back(u);
            } else if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(u)) {
              if (ld->getPointerOperand() != cur) existing_alloca_has_write = true;
            } else if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(u)) {
              if (ii->isLifetimeStartOrEnd()) continue;
              if (const auto* msi = llvm::dyn_cast<llvm::MemSetInst>(ii);
                  msi && msi->getRawDest() == arena_alloca && msi->getParent() == &F.getEntryBlock()) {
                if (const auto* vci = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue()); vci && vci->isZero()) {
                  if (const auto* lci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
                      lci && lci->getBitWidth() <= 64 && lci->getZExtValue() == size) {
                    continue;
                  }
                }
              }
              existing_alloca_has_write = true;
            } else {
              existing_alloca_has_write = true;
            }
          }
        }
      }

      const bool has_arena_write = existing_alloca_has_write || !stores_to_promote.empty() ||
                                   !rmws_to_promote.empty() || !select_stores_to_split.empty();
      bool abort_func = false;

      for (const auto& [li, sp] : select_loads_to_split) {
        uint64_t sz = dl.getTypeStoreSize(li->getType());
        if (has_arena_write && ((!sp.t_in && may_alias_int(sp.t_int, sp.t_extra, sz)) ||
                                (!sp.f_in && may_alias_int(sp.f_int, sp.f_extra, sz)))) {
          abort_func = true;
          break;
        }
      }
      for (const auto& [si, sp] : select_stores_to_split) {
        if (abort_func) break;
        uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
        if ((!sp.t_in && may_alias_int(sp.t_int, sp.t_extra, sz)) ||
            (!sp.f_in && may_alias_int(sp.f_int, sp.f_extra, sz))) {
          abort_func = true;
          break;
        }
      }

      for (auto& BB : F) {
        if (abort_func) break;
        for (auto& I : BB) {
          if (handled_mem.contains(&I)) continue;
          if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            if (li->getPointerAddressSpace() == kTargetAS && (li->isVolatile() || li->isAtomic() || has_arena_write) &&
                may_alias_ptr(li->getPointerOperand(), dl.getTypeStoreSize(li->getType()))) {
              abort_func = true;
              break;
            }
          } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
            if (si->getPointerAddressSpace() == kTargetAS &&
                may_alias_ptr(si->getPointerOperand(), dl.getTypeStoreSize(si->getValueOperand()->getType()))) {
              abort_func = true;
              break;
            }
          } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
            if (rmw->getPointerAddressSpace() == kTargetAS &&
                may_alias_ptr(rmw->getPointerOperand(), dl.getTypeStoreSize(rmw->getValOperand()->getType()))) {
              abort_func = true;
              break;
            }
          } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
            if (cx->getPointerAddressSpace() == kTargetAS &&
                may_alias_ptr(cx->getPointerOperand(), dl.getTypeStoreSize(cx->getNewValOperand()->getType()))) {
              abort_func = true;
              break;
            }
          } else if (auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(&I)) {
            bool dest_as1 = (mi->getDestAddressSpace() == kTargetAS);
            bool src_as1 = false;
            if (auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(mi)) {
              src_as1 = (mti->getSourceAddressSpace() == kTargetAS);
            }
            if (dest_as1 || (src_as1 && has_arena_write)) {
              abort_func = true;
              break;
            }
          } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
            if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
              if (ii->isLifetimeStartOrEnd()) continue;
            }
            if (auto* cf = cb->getCalledFunction(); cf && cf->getName() == intrinsics::kSymKeepArena) continue;
            if (auto* cf = cb->getCalledFunction();
                cf && cf->getName() == intrinsics::kClobberRange && cb->arg_size() >= 1) {
              llvm::Value* base = cb->getArgOperand(0)->stripPointerCasts();
              while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base))
                base = gep->getPointerOperand()->stripPointerCasts();
              if (llvm::isa<llvm::AllocaInst>(base) && base != arena_alloca) continue;
              abort_func = true;
              break;
            }
            if (!cb->doesNotAccessMemory() && !cb->onlyAccessesInaccessibleMemory() &&
                (!cb->onlyReadsMemory() || has_arena_write)) {
              abort_func = true;
              break;
            }
          }
        }
      }

      if (abort_func) continue;
    }

    // Track Phase-2 candidates via `WeakTrackingVH` so running `localize_arena_ints` +
    // `attach_provenance_alloca_accesses` first never leaves dangling pointers and never
    // double-localizes a Phase-2 `sub %addr, base_va -> gep %arena` expression.
    std::vector<llvm::WeakTrackingVH> load_handles(loads_to_promote.begin(), loads_to_promote.end());
    std::vector<llvm::WeakTrackingVH> store_handles(stores_to_promote.begin(), stores_to_promote.end());
    std::vector<llvm::WeakTrackingVH> rmw_handles(rmws_to_promote.begin(), rmws_to_promote.end());
    using SelectSplitT = typename decltype(select_loads_to_split)::value_type::second_type;
    std::vector<std::pair<llvm::WeakTrackingVH, SelectSplitT>> select_load_handles;
    select_load_handles.reserve(select_loads_to_split.size());
    for (auto& [li, sp] : select_loads_to_split)
      select_load_handles.emplace_back(li, sp);
    std::vector<std::pair<llvm::WeakTrackingVH, SelectSplitT>> select_store_handles;
    select_store_handles.reserve(select_stores_to_split.size());
    for (auto& [si, sp] : select_stores_to_split)
      select_store_handles.emplace_back(si, sp);

    // Phase 2a: Run opt-in `localize_arena_ints` + provenance attachment BEFORE Phase-2b
    // `sub %addr, base_va` promotions so rewritten arena addresses are lowered cleanly via
    // provenance rather than double-adding `ptrtoint %arena` inside a `sub %addr, base_va`.
    if (localize_arena_ints && arena_no_wrap && has_arena_int_consts) {
      auto arena_int_uses = collect_arena_int_uses(/*skip_handled_mem=*/true);
      if (!arena_int_uses.empty()) {
        llvm::AllocaInst* aa = get_or_create_arena_alloca();
        auto ins_pt = F.getEntryBlock().getFirstInsertionPt();
        while (ins_pt != F.getEntryBlock().end() && llvm::isa<llvm::AllocaInst>(&*ins_pt)) {
          ++ins_pt;
        }
        llvm::IRBuilder<> eb(&F.getEntryBlock(), ins_pt);
        llvm::Value* arena_base_int = eb.CreatePtrToInt(aa, iptr_ty, aa->getName() + ".base");
        std::unordered_map<uint64_t, llvm::Value*> off_vals;
        off_vals.emplace(0ULL, arena_base_int);
        auto get_arena_int = [&](uint64_t off) -> llvm::Value* {
          auto it = off_vals.find(off);
          if (it != off_vals.end()) return it->second;
          llvm::IRBuilder<> ob(llvm::cast<llvm::Instruction>(arena_base_int)->getNextNode());
          llvm::Value* v = ob.CreateAdd(arena_base_int, llvm::ConstantInt::get(iptr_ty, off));
          off_vals.emplace(off, v);
          return v;
        };

        llvm::SmallVector<llvm::Instruction*, 16> sanitize_work;
        llvm::SmallPtrSet<llvm::Instruction*, 32> sanitize_seen;
        for (auto [inst, oi] : arena_int_uses) {
          uint64_t off = 0;
          if (!is_arena_int_const(inst->getOperand(oi), off)) continue;
          inst->setOperand(oi, get_arena_int(off));
          ++promoted;
          if (!llvm::isa<llvm::CallBase>(inst) && !llvm::isa<llvm::StoreInst>(inst) &&
              sanitize_seen.insert(inst).second) {
            sanitize_work.push_back(inst);
          }
        }

        // Transitively strip `nuw`/`nsw` on `add`/`sub` and convert `or disjoint` to `add` across
        // all instructions derived from rewritten arena address values.
        std::vector<llvm::BinaryOperator*> disj_ors;
        while (!sanitize_work.empty()) {
          llvm::Instruction* cur = sanitize_work.pop_back_val();
          if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
            const unsigned opc = bo->getOpcode();
            if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub) {
              bo->setHasNoUnsignedWrap(false);
              bo->setHasNoSignedWrap(false);
            } else if (opc == llvm::Instruction::Or) {
              disj_ors.push_back(bo);
            }
          }
          for (llvm::User* u : cur->users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (llvm::isa<llvm::PHINode>(ui) || llvm::isa<llvm::SelectInst>(ui) ||
                  llvm::isa<llvm::BinaryOperator>(ui)) {
                if (sanitize_seen.insert(ui).second) sanitize_work.push_back(ui);
              }
            }
          }
        }
        for (llvm::BinaryOperator* bo : disj_ors) {
          llvm::IRBuilder<> B(bo);
          llvm::Value* new_add = B.CreateAdd(bo->getOperand(0), bo->getOperand(1));
          bo->replaceAllUsesWith(new_add);
          bo->eraseFromParent();
        }

        ir::AllocaProvenanceOptions prov_opts;
        prov_opts.max_bounded_offset = size;
        promoted += attach_provenance_alloca_accesses(F, aa, arch, prov_opts);
      }
    }

    // Phase 2b: Execute remaining validated promotions & select splits.
    for (llvm::WeakTrackingVH& lh : load_handles) {
      auto* li = llvm::dyn_cast_or_null<llvm::LoadInst>(static_cast<llvm::Value*>(lh));
      if (!li || !li->getParent()) continue;
      uint64_t sz = dl.getTypeStoreSize(li->getType());
      llvm::IRBuilder<> B(li);
      llvm::Value* rel_off = match_arena_offset(li->getPointerOperand(), sz, B);
      if (!rel_off) continue;
      llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, get_or_create_arena_alloca(), rel_off);
      auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
      li->replaceAllUsesWith(new_li);
      li->eraseFromParent();
      ++promoted;
    }
    for (llvm::WeakTrackingVH& sh : store_handles) {
      auto* si = llvm::dyn_cast_or_null<llvm::StoreInst>(static_cast<llvm::Value*>(sh));
      if (!si || !si->getParent()) continue;
      uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
      llvm::IRBuilder<> B(si);
      llvm::Value* rel_off = match_arena_offset(si->getPointerOperand(), sz, B);
      if (!rel_off) continue;
      llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, get_or_create_arena_alloca(), rel_off);
      B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
      si->eraseFromParent();
      ++promoted;
    }
    for (llvm::WeakTrackingVH& rh : rmw_handles) {
      auto* rmw = llvm::dyn_cast_or_null<llvm::AtomicRMWInst>(static_cast<llvm::Value*>(rh));
      if (!rmw || !rmw->getParent()) continue;
      uint64_t sz = dl.getTypeStoreSize(rmw->getValOperand()->getType());
      llvm::IRBuilder<> B(rmw);
      llvm::Value* rel_off = match_arena_offset(rmw->getPointerOperand(), sz, B);
      if (!rel_off) continue;
      llvm::AllocaInst* aa = get_or_create_arena_alloca();
      llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, aa, rel_off);
      llvm::Align eff_align(1);
      if (auto* rci = llvm::dyn_cast<llvm::ConstantInt>(rel_off); rci && rci->getValue().getActiveBits() <= 64) {
        eff_align = std::min(rmw->getAlign(), llvm::commonAlignment(aa->getAlign(), rci->getZExtValue()));
      }
      if (thread_private && localize_stack_detail::can_lower_atomic_rmw_to_load_store(rmw)) {
        localize_stack_detail::lower_atomic_rmw_to_load_store(rmw, gep, eff_align);
      } else {
        auto* new_rmw = B.CreateAtomicRMW(rmw->getOperation(), gep, rmw->getValOperand(), eff_align, rmw->getOrdering(),
                                          rmw->getSyncScopeID());
        if (auto* md = rmw->getMetadata(ctx.getMDKindID(intrinsics::kMdVa))) {
          new_rmw->setMetadata(ctx.getMDKindID(intrinsics::kMdVa), md);
        }
        rmw->replaceAllUsesWith(new_rmw);
      }
      rmw->eraseFromParent();
      ++promoted;
    }

    // Split mixed/predicated `select` loads so in-arena arms use `addrspace(0)` (unlocking SROA)
    // while out-of-arena arms stay in `addrspace(1)`.
    for (auto& [lh, sp] : select_load_handles) {
      auto* li = llvm::dyn_cast_or_null<llvm::LoadInst>(static_cast<llvm::Value*>(lh));
      if (!li || !li->getParent()) continue;
      llvm::Value* cond = sp.cond;
      llvm::Value* t_int = sp.t_int;
      llvm::Value* f_int = sp.f_int;
      if (!cond || !t_int || !f_int) continue;
      uint64_t sz = dl.getTypeStoreSize(li->getType());
      llvm::BasicBlock* orig_bb = li->getParent();
      llvm::BasicBlock* merge_bb = orig_bb->splitBasicBlock(li, orig_bb->getName() + ".asel.merge");
      llvm::BasicBlock* t_bb = llvm::BasicBlock::Create(ctx, "asel.t", &F, merge_bb);
      llvm::BasicBlock* f_bb = llvm::BasicBlock::Create(ctx, "asel.f", &F, merge_bb);
      orig_bb->getTerminator()->eraseFromParent();
      llvm::IRBuilder<> ob(orig_bb);
      ob.CreateCondBr(cond, t_bb, f_bb);

      auto emit_arm = [&](llvm::BasicBlock* arm_bb, llvm::Value* arm_int, int64_t arm_extra) -> llvm::Value* {
        llvm::IRBuilder<> ab(arm_bb);
        llvm::Value* loaded = nullptr;
        if (llvm::Value* rel_off = match_arena_int(arm_int, arm_extra, sz, &ab)) {
          llvm::Value* gep = ab.CreateInBoundsGEP(i8_ty, get_or_create_arena_alloca(), rel_off);
          loaded = ab.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
        } else {
          llvm::Value* addr = (arm_int->getType() == iptr_ty) ? arm_int : ab.CreateZExtOrTrunc(arm_int, iptr_ty);
          if (arm_extra != 0) {
            addr = ab.CreateAdd(addr, llvm::ConstantInt::get(iptr_ty, static_cast<uint64_t>(arm_extra)));
          }
          llvm::Value* ptr = ab.CreateIntToPtr(addr, llvm::PointerType::get(ctx, kTargetAS));
          loaded = ab.CreateAlignedLoad(li->getType(), ptr, li->getAlign(), false);
        }
        ab.CreateBr(merge_bb);
        return loaded;
      };

      llvm::Value* t_val = emit_arm(t_bb, t_int, sp.t_extra);
      llvm::Value* f_val = emit_arm(f_bb, f_int, sp.f_extra);
      llvm::IRBuilder<> mb(li);
      llvm::PHINode* phi = mb.CreatePHI(li->getType(), 2, "asel.val");
      phi->addIncoming(t_val, t_bb);
      phi->addIncoming(f_val, f_bb);
      li->replaceAllUsesWith(phi);
      li->eraseFromParent();
      ++promoted;
    }

    // Split mixed/predicated `select` stores symmetrically so in-arena arms emit constant
    // `addrspace(0)` GEPs (avoiding arena escape via `ptrtoint` or dynamic GEPs).
    for (auto& [sh, sp] : select_store_handles) {
      auto* si = llvm::dyn_cast_or_null<llvm::StoreInst>(static_cast<llvm::Value*>(sh));
      if (!si || !si->getParent()) continue;
      llvm::Value* cond = sp.cond;
      llvm::Value* t_int = sp.t_int;
      llvm::Value* f_int = sp.f_int;
      if (!cond || !t_int || !f_int) continue;
      uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
      llvm::BasicBlock* orig_bb = si->getParent();
      llvm::BasicBlock* merge_bb = orig_bb->splitBasicBlock(si, orig_bb->getName() + ".assel.merge");
      llvm::BasicBlock* t_bb = llvm::BasicBlock::Create(ctx, "assel.t", &F, merge_bb);
      llvm::BasicBlock* f_bb = llvm::BasicBlock::Create(ctx, "assel.f", &F, merge_bb);
      orig_bb->getTerminator()->eraseFromParent();
      llvm::IRBuilder<> ob(orig_bb);
      ob.CreateCondBr(cond, t_bb, f_bb);

      auto emit_store_arm = [&](llvm::BasicBlock* arm_bb, llvm::Value* arm_int, int64_t arm_extra) {
        llvm::IRBuilder<> ab(arm_bb);
        if (llvm::Value* rel_off = match_arena_int(arm_int, arm_extra, sz, &ab)) {
          llvm::Value* gep = ab.CreateInBoundsGEP(i8_ty, get_or_create_arena_alloca(), rel_off);
          ab.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
        } else {
          llvm::Value* addr = (arm_int->getType() == iptr_ty) ? arm_int : ab.CreateZExtOrTrunc(arm_int, iptr_ty);
          if (arm_extra != 0) {
            addr = ab.CreateAdd(addr, llvm::ConstantInt::get(iptr_ty, static_cast<uint64_t>(arm_extra)));
          }
          llvm::Value* ptr = ab.CreateIntToPtr(addr, llvm::PointerType::get(ctx, kTargetAS));
          ab.CreateAlignedStore(si->getValueOperand(), ptr, si->getAlign(), false);
        }
        ab.CreateBr(merge_bb);
      };

      emit_store_arm(t_bb, t_int, sp.t_extra);
      emit_store_arm(f_bb, f_int, sp.f_extra);
      si->eraseFromParent();
      ++promoted;
    }

    if (thread_private && arena_alloca) {
      promoted += lower_private_alloca_atomic_rmws(F, arena_alloca, /*force_thread_private=*/true);
    }
  }
  return promoted;
}

}  // namespace karyo::passes
