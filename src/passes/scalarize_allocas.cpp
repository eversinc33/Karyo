#include "alloca_analysis.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/Alignment.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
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

/// Splits proven non-aliasing constant-offset byte slices out of static entry allocas (including
/// allocas with bounded `select`/dynamic/`clobber_range`/volatile/atomic ranges, pure non-escaping
/// null-checks, or `ptrtoint` uses whose escape/alias analysis proves no external/aliased access,
/// or opt-in `assume_isolated_slots` for `ptrtoint`-escaped frames) into standalone unescaped entry
/// allocas so standard LLVM `mem2reg`/SROA can promote them across blocks.
/// Fail-closed: always aborts on direct pointer escapes (calls other than `clobber_range`/`lifetime`,
/// stored pointer values, `phi`, `freeze`, non-null-check `icmp`, cross-AS `addrspacecast`,
/// `memtransfer`, `ConstantExpr` uses, mixed-origin `select`, OOB direct accesses, or unbounded
/// dynamic pointers).
uint32_t split_non_aliasing_alloca_slices(llvm::Module& mod, uint64_t small_alloca_max_bytes,
                                          bool assume_isolated_slots = false) {
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;

  constexpr uint64_t kMaxSliceBytes = 64;
  struct ByteInterval {
    uint64_t lo = 0;
    uint64_t hi = 0;
  };
  struct SliceAccess {
    llvm::Instruction* inst = nullptr;
    uint64_t lo = 0;
    uint64_t hi = 0;
    llvm::Type* val_ty = nullptr;
    bool is_store = false;
  };
  struct MemSetRec {
    llvm::MemSetInst* msi = nullptr;
    uint64_t lo = 0;
    uint64_t hi = 0;
  };
  struct SlicePlan {
    llvm::AllocaInst* ai = nullptr;
    uint64_t alloc_bytes = 0;
    bool has_non_mem_retention = false;
    std::vector<llvm::Instruction*> ptr_ops;
    std::vector<llvm::IntrinsicInst*> whole_lifetimes;
    std::vector<MemSetRec> memsets;
    std::vector<ByteInterval> clusters;
    std::vector<std::vector<SliceAccess>> cluster_accesses;
  };

  std::vector<SlicePlan> plans;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    llvm::DominatorTree DT(fn);
    std::optional<ir::CfgReachabilityCache> cfg_reach;
    for (llvm::Instruction& inst : fn.getEntryBlock()) {
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
      if (!ai || !ai->isStaticAlloca() || ai->getAddressSpace() != ir::kLocalAS) continue;
      if (!ai->getAllocatedType()->isAggregateType()) continue;
      std::optional<llvm::TypeSize> asz = ai->getAllocationSize(dl);
      if (!asz || asz->isScalable()) continue;
      const uint64_t alloc_bytes = asz->getFixedValue();
      if (alloc_bytes == 0) continue;

      TrackedAllocasContext single_ctx;
      single_ctx.tracked.insert(ai);
      single_ctx.ordered.push_back(ai);

      auto in_bounds = [&](uint64_t off, uint64_t sz) -> bool { return sz <= alloc_bytes && off <= alloc_bytes - sz; };
      auto resolve_const_off = [&](llvm::Value* ptr, uint64_t& out_off) -> bool {
        llvm::AllocaInst* resolved_ai = nullptr;
        int64_t soff = 0;
        if (!single_ctx.resolve_ptr(ptr, dl, resolved_ai, soff) || resolved_ai != ai || soff < 0) return false;
        out_off = static_cast<uint64_t>(soff);
        return true;
      };

      bool aborted = false;
      bool saw_null_check = false;
      bool saw_ptrtoint = false;
      std::vector<llvm::Value*> work{ai};
      llvm::DenseSet<llvm::Value*> seen;
      seen.insert(ai);
      std::vector<llvm::Instruction*> ptr_ops;
      std::vector<SliceAccess> candidates;
      std::vector<ByteInterval> blocked;
      std::vector<MemSetRec> memsets;
      std::vector<llvm::IntrinsicInst*> whole_lifetimes;
      llvm::DenseSet<llvm::Instruction*> seen_mem_users;

      auto block_bounded_ptr = [&](llvm::Value* ptr, uint64_t access_sz, const llvm::BasicBlock* ctx_bb) -> bool {
        if (access_sz == 0) return false;
        llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 8> targets;
        if (collect_bounded_ptr_targets(ptr, dl, single_ctx, targets, 0, 0, &DT)) {
          for (const auto& [tai, toff] : targets) {
            if (tai != ai || toff < 0) return false;
            const uint64_t uoff = static_cast<uint64_t>(toff);
            if (uoff >= alloc_bytes) return false;
            const uint64_t hi = (access_sz > alloc_bytes - uoff) ? alloc_bytes : (uoff + access_sz);
            blocked.push_back(ByteInterval{uoff, hi});
          }
          return true;
        }
        int64_t lo = 0;
        int64_t hi_excl = 0;
        int64_t raw_smin = 0;
        if (single_ctx.find_underlying(ptr) == ai &&
            resolve_alloca_gep_byte_range(ptr, ai, dl, access_sz, lo, hi_excl, ctx_bb, &raw_smin) && raw_smin >= 0 &&
            hi_excl <= static_cast<int64_t>(alloc_bytes)) {
          if (lo < hi_excl) {
            blocked.push_back(ByteInterval{static_cast<uint64_t>(lo), static_cast<uint64_t>(hi_excl)});
          }
          return true;
        }
        return false;
      };

      while (!work.empty() && !aborted) {
        llvm::Value* cur = work.back();
        work.pop_back();
        for (llvm::Use& u : cur->uses()) {
          llvm::User* usr = u.getUser();
          if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
            if (gep->getPointerOperand() != cur || u.getOperandNo() != 0) {
              aborted = true;
              break;
            }
            if (seen.insert(gep).second) {
              work.push_back(gep);
              ptr_ops.push_back(gep);
            }
          } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
            if (seen.insert(bc).second) {
              work.push_back(bc);
              ptr_ops.push_back(bc);
            }
          } else if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastInst>(usr)) {
            if (asc->getSrcAddressSpace() != asc->getDestAddressSpace()) {
              aborted = true;
              break;
            }
            if (seen.insert(asc).second) {
              work.push_back(asc);
              ptr_ops.push_back(asc);
            }
          } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(usr)) {
            if (u.getOperandNo() == 0 || !sel->getCondition()->getType()->isIntegerTy(1)) {
              aborted = true;
              break;
            }
            if (seen.insert(sel).second) {
              work.push_back(sel);
              ptr_ops.push_back(sel);
            }
          } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(usr)) {
            if (ld->getPointerOperand() != cur) {
              aborted = true;
              break;
            }
            if (!seen_mem_users.insert(ld).second) continue;
            llvm::TypeSize tsz = dl.getTypeStoreSize(ld->getType());
            if (tsz.isScalable() || tsz.getFixedValue() == 0) {
              aborted = true;
              break;
            }
            const uint64_t sz = tsz.getFixedValue();
            uint64_t off = 0;
            if (resolve_const_off(cur, off)) {
              if (!in_bounds(off, sz)) {
                aborted = true;
                break;
              }
              uint32_t scalar_sz = 0;
              if (ld->isVolatile() || ld->isAtomic() || !is_int_or_intvec(ld->getType(), scalar_sz) ||
                  scalar_sz != sz) {
                blocked.push_back(ByteInterval{off, off + sz});
              } else {
                candidates.push_back(SliceAccess{ld, off, off + sz, ld->getType(), /*is_store=*/false});
              }
            } else if (!block_bounded_ptr(cur, sz, ld->getParent())) {
              aborted = true;
              break;
            }
          } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(usr)) {
            if (st->getPointerOperand() != cur || st->getValueOperand() == cur) {
              aborted = true;
              break;
            }
            if (!seen_mem_users.insert(st).second) continue;
            llvm::Type* vty = st->getValueOperand()->getType();
            llvm::TypeSize tsz = dl.getTypeStoreSize(vty);
            if (tsz.isScalable() || tsz.getFixedValue() == 0) {
              aborted = true;
              break;
            }
            const uint64_t sz = tsz.getFixedValue();
            uint64_t off = 0;
            if (resolve_const_off(cur, off)) {
              if (!in_bounds(off, sz)) {
                aborted = true;
                break;
              }
              uint32_t scalar_sz = 0;
              if (st->isVolatile() || st->isAtomic() || !is_int_or_intvec(vty, scalar_sz) || scalar_sz != sz) {
                blocked.push_back(ByteInterval{off, off + sz});
              } else {
                candidates.push_back(SliceAccess{st, off, off + sz, vty, /*is_store=*/true});
              }
            } else if (!block_bounded_ptr(cur, sz, st->getParent())) {
              aborted = true;
              break;
            }
          } else if (auto* ms = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
            if (ms->isVolatile() || ms->getRawDest() != cur || u.getOperandNo() != 0) {
              aborted = true;
              break;
            }
            if (!seen_mem_users.insert(ms).second) continue;
            auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(ms->getLength());
            if (!len_ci || len_ci->getValue().getActiveBits() > 64) {
              aborted = true;
              break;
            }
            const uint64_t len = len_ci->getZExtValue();
            if (len == 0) continue;
            uint64_t off = 0;
            if (resolve_const_off(cur, off)) {
              if (!in_bounds(off, len)) {
                aborted = true;
                break;
              }
              memsets.push_back(MemSetRec{ms, off, off + len});
            } else if (!block_bounded_ptr(cur, len, ms->getParent())) {
              aborted = true;
              break;
            }
          } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(usr)) {
            auto id = ii->getIntrinsicID();
            if (id != llvm::Intrinsic::lifetime_start && id != llvm::Intrinsic::lifetime_end) {
              aborted = true;
              break;
            }
            if (ii->arg_size() < 2 || ii->getArgOperand(1) != cur) {
              aborted = true;
              break;
            }
            if (!seen_mem_users.insert(ii).second) continue;
            auto* sz_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(0));
            uint64_t off = 0;
            if (!sz_ci || !resolve_const_off(cur, off)) {
              aborted = true;
              break;
            }
            if (off == 0 && (sz_ci->isMinusOne() ||
                             (sz_ci->getValue().getActiveBits() <= 64 && sz_ci->getZExtValue() == alloc_bytes))) {
              whole_lifetimes.push_back(ii);
            } else if (sz_ci->getValue().getActiveBits() <= 64 && in_bounds(off, sz_ci->getZExtValue())) {
              const uint64_t len = sz_ci->getZExtValue();
              if (len > 0) blocked.push_back(ByteInterval{off, off + len});
            } else {
              aborted = true;
              break;
            }
          } else if (auto* call = llvm::dyn_cast<llvm::CallInst>(usr)) {
            llvm::Function* cal_f = call->getCalledFunction();
            if (!(cal_f && cal_f->getName() == intrinsics::kClobberRange && call->arg_size() >= 2 &&
                  call->getArgOperand(0) == cur && u.getOperandNo() == 0)) {
              aborted = true;
              break;
            }
            if (!seen_mem_users.insert(call).second) continue;
            auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
            if (!len_ci || len_ci->getValue().getActiveBits() > 64) {
              aborted = true;
              break;
            }
            const uint64_t len = len_ci->getZExtValue();
            if (len == 0) continue;
            uint64_t off = 0;
            if (resolve_const_off(cur, off)) {
              if (!in_bounds(off, len)) {
                aborted = true;
                break;
              }
              blocked.push_back(ByteInterval{off, off + len});
            } else if (!block_bounded_ptr(cur, len, call->getParent())) {
              aborted = true;
              break;
            }
          } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(usr)) {
            if (is_pure_non_escaping_alloca_null_check(ic, ai, dl)) {
              saw_null_check = true;
              continue;
            }
            aborted = true;
            break;
          } else if (llvm::isa<llvm::PtrToIntInst>(usr)) {
            saw_ptrtoint = true;
            continue;
          } else {
            aborted = true;
            break;
          }
        }
      }
      if (aborted || candidates.empty()) continue;

      // Ensure every `SelectInst` encountered exclusively selects among pointers inside `ai`.
      for (llvm::Instruction* pi : ptr_ops) {
        if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(pi)) {
          if (!seen.contains(sel->getTrueValue()) || !seen.contains(sel->getFalseValue())) {
            aborted = true;
            break;
          }
        }
      }
      if (aborted) continue;

      if (saw_ptrtoint && !assume_isolated_slots) {
        if (llvm::NullPointerIsDefined(&fn, ai->getAddressSpace())) continue;
        if (!cfg_reach) cfg_reach.emplace();
        auto escs = collect_alloca_escape_points(ai, dl, &*cfg_reach);
        if (escs.contains(ai)) continue;
        auto exposed = collect_address_bits_exposed_points(ai, escs, *cfg_reach);
        if (!exposed.empty()) continue;

        bool has_non_inttoptr_escape = false;
        for (llvm::Instruction* e : escs) {
          if (!llvm::isa<llvm::IntToPtrInst>(e)) {
            has_non_inttoptr_escape = true;
            break;
          }
        }
        if (has_non_inttoptr_escape) continue;

        bool may_alias_other_mem = false;
        for (llvm::BasicBlock& bb : fn) {
          for (llvm::Instruction& mi : bb) {
            if (seen_mem_users.contains(&mi)) continue;
            if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&mi)) {
              if (ptr_may_alias_escaped_alloca(ld->getPointerOperand(), ai, dl,
                                               /*address_bits_exposed=*/false, /*mem_escaped=*/false)) {
                may_alias_other_mem = true;
                break;
              }
            } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&mi)) {
              if (ptr_may_alias_escaped_alloca(st->getPointerOperand(), ai, dl,
                                               /*address_bits_exposed=*/false, /*mem_escaped=*/false)) {
                may_alias_other_mem = true;
                break;
              }
            } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&mi)) {
              if (ptr_may_alias_escaped_alloca(rmw->getPointerOperand(), ai, dl,
                                               /*address_bits_exposed=*/false, /*mem_escaped=*/false)) {
                may_alias_other_mem = true;
                break;
              }
            } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&mi)) {
              if (ptr_may_alias_escaped_alloca(cx->getPointerOperand(), ai, dl,
                                               /*address_bits_exposed=*/false, /*mem_escaped=*/false)) {
                may_alias_other_mem = true;
                break;
              }
            } else if (auto* va = llvm::dyn_cast<llvm::VAArgInst>(&mi)) {
              if (ptr_may_alias_escaped_alloca(va->getPointerOperand(), ai, dl,
                                               /*address_bits_exposed=*/false, /*mem_escaped=*/false)) {
                may_alias_other_mem = true;
                break;
              }
            } else if (auto* ami = llvm::dyn_cast<llvm::AnyMemIntrinsic>(&mi)) {
              if (ptr_may_alias_escaped_alloca(ami->getRawDest(), ai, dl,
                                               /*address_bits_exposed=*/false, /*mem_escaped=*/false)) {
                may_alias_other_mem = true;
                break;
              }
              if (auto* amt = llvm::dyn_cast<llvm::AnyMemTransferInst>(ami)) {
                if (ptr_may_alias_escaped_alloca(amt->getRawSource(), ai, dl,
                                                 /*address_bits_exposed=*/false, /*mem_escaped=*/false)) {
                  may_alias_other_mem = true;
                  break;
                }
              }
            } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&mi)) {
              if (cb->doesNotAccessMemory() || cb->onlyAccessesInaccessibleMemory()) continue;
              if (llvm::Function* cf = cb->getCalledFunction()) {
                if (cf->getName() == intrinsics::kEntryReg) continue;
              }
              for (const llvm::Value* arg : cb->args()) {
                if (arg->getType()->isPtrOrPtrVectorTy() &&
                    ptr_may_alias_escaped_alloca(arg, ai, dl, /*address_bits_exposed=*/false, /*mem_escaped=*/false)) {
                  may_alias_other_mem = true;
                  break;
                }
              }
              if (may_alias_other_mem) break;
            }
          }
          if (may_alias_other_mem) break;
        }
        if (may_alias_other_mem) continue;
      }

      const bool has_non_mem_retention = saw_null_check || saw_ptrtoint;

      // Only split when the parent alloca cannot be handled directly by `scalarize_small_byte_allocas`.
      if (!has_non_mem_retention && alloc_bytes <= small_alloca_max_bytes && blocked.empty()) continue;

      std::sort(candidates.begin(), candidates.end(), [](const SliceAccess& a, const SliceAccess& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
      });
      std::vector<ByteInterval> merged_clusters;
      std::vector<std::vector<SliceAccess>> merged_accesses;
      for (const SliceAccess& acc : candidates) {
        if (merged_clusters.empty() || acc.lo >= merged_clusters.back().hi) {
          merged_clusters.push_back(ByteInterval{acc.lo, acc.hi});
          merged_accesses.push_back({acc});
        } else {
          if (acc.hi > merged_clusters.back().hi) merged_clusters.back().hi = acc.hi;
          merged_accesses.back().push_back(acc);
        }
      }

      std::sort(blocked.begin(), blocked.end(), [](const ByteInterval& a, const ByteInterval& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
      });
      std::vector<ByteInterval> merged_blocked;
      for (const ByteInterval& blk : blocked) {
        if (blk.lo >= blk.hi) continue;
        if (merged_blocked.empty() || blk.lo > merged_blocked.back().hi) {
          merged_blocked.push_back(blk);
        } else if (blk.hi > merged_blocked.back().hi) {
          merged_blocked.back().hi = blk.hi;
        }
      }
      auto overlaps_any_blocked = [&](const ByteInterval& cl) -> bool {
        auto it = std::lower_bound(merged_blocked.begin(), merged_blocked.end(), cl.lo,
                                   [](const ByteInterval& blk, uint64_t lo) { return blk.hi <= lo; });
        return it != merged_blocked.end() && it->lo < cl.hi;
      };

      SlicePlan plan;
      plan.ai = ai;
      plan.alloc_bytes = alloc_bytes;
      plan.has_non_mem_retention = has_non_mem_retention;
      plan.ptr_ops = std::move(ptr_ops);
      plan.whole_lifetimes = std::move(whole_lifetimes);
      plan.memsets = std::move(memsets);

      for (size_t ci = 0; ci < merged_clusters.size(); ++ci) {
        const ByteInterval& cl = merged_clusters[ci];
        const uint64_t width = cl.hi - cl.lo;
        if (width == 0 || width > kMaxSliceBytes) continue;
        if (overlaps_any_blocked(cl)) continue;
        plan.clusters.push_back(cl);
        plan.cluster_accesses.push_back(std::move(merged_accesses[ci]));
      }

      if (!plan.clusters.empty()) {
        plans.push_back(std::move(plan));
      }
    }
  }

  uint32_t split_slices = 0;
  for (SlicePlan& plan : plans) {
    llvm::LLVMContext& ctx = mod.getContext();
    llvm::Type* i8_ty = llvm::Type::getInt8Ty(ctx);
    llvm::IRBuilder<> eb(plan.ai);

    for (size_t ci = 0; ci < plan.clusters.size(); ++ci) {
      const ByteInterval cl = plan.clusters[ci];
      const uint64_t width = cl.hi - cl.lo;
      const auto& accs = plan.cluster_accesses[ci];
      const llvm::Align slice_align = llvm::commonAlignment(plan.ai->getAlign(), cl.lo);

      // Check whether every access uses one identical scalar integer type at exact offset `cl.lo`
      // and every overlapping memset covers the entire cluster with a constant byte.
      llvm::IntegerType* uniform_int_ty = llvm::dyn_cast<llvm::IntegerType>(accs[0].val_ty);
      bool can_be_scalar = (uniform_int_ty != nullptr && accs[0].lo == cl.lo && accs[0].hi == cl.hi);
      for (size_t j = 1; j < accs.size() && can_be_scalar; ++j) {
        if (accs[j].val_ty != uniform_int_ty || accs[j].lo != cl.lo || accs[j].hi != cl.hi) {
          can_be_scalar = false;
        }
      }
      for (const MemSetRec& ms : plan.memsets) {
        if (!can_be_scalar) break;
        if (ms.lo < cl.hi && cl.lo < ms.hi) {
          if (ms.lo > cl.lo || ms.hi < cl.hi || !llvm::isa<llvm::ConstantInt>(ms.msi->getValue())) {
            can_be_scalar = false;
          }
        }
      }

      // Splitting the entire alloca into an equal-sized byte array makes no progress unless the
      // parent is retained by a pure null-check or `ptrtoint` (in which case moving accesses onto
      // a fresh unescaped slice lets `scalarize_small_byte_allocas`/SROA promote them and leaves
      // the parent with no remaining candidates on the next pass).
      if (width == plan.alloc_bytes && !can_be_scalar && !plan.has_non_mem_retention) continue;

      llvm::Type* alloc_ty = can_be_scalar ? static_cast<llvm::Type*>(uniform_int_ty)
                                           : static_cast<llvm::Type*>(llvm::ArrayType::get(i8_ty, width));
      llvm::AllocaInst* slice_ai = eb.CreateAlloca(alloc_ty, nullptr, "karyo_slice");
      slice_ai->setAlignment(slice_align);

      for (llvm::IntrinsicInst* lt : plan.whole_lifetimes) {
        llvm::IRBuilder<> B(lt);
        if (lt->getIntrinsicID() == llvm::Intrinsic::lifetime_start) {
          B.CreateLifetimeStart(slice_ai, B.getInt64(width));
        } else {
          B.CreateLifetimeEnd(slice_ai, B.getInt64(width));
        }
      }

      for (const MemSetRec& ms : plan.memsets) {
        if (!(ms.lo < cl.hi && cl.lo < ms.hi)) continue;
        llvm::IRBuilder<> B(ms.msi);
        if (can_be_scalar) {
          const uint8_t fill_b =
              static_cast<uint8_t>(llvm::cast<llvm::ConstantInt>(ms.msi->getValue())->getZExtValue());
          llvm::APInt full_val(uniform_int_ty->getBitWidth(), 0);
          for (uint64_t b = 0; b < width; ++b) {
            full_val |= llvm::APInt(uniform_int_ty->getBitWidth(), fill_b).shl(static_cast<unsigned>(b * 8));
          }
          B.CreateAlignedStore(llvm::ConstantInt::get(ctx, full_val), slice_ai, slice_align);
        } else {
          const uint64_t i_lo = std::max(ms.lo, cl.lo);
          const uint64_t i_hi = std::min(ms.hi, cl.hi);
          const uint64_t rel = i_lo - cl.lo;
          llvm::Value* dst =
              (rel == 0) ? static_cast<llvm::Value*>(slice_ai) : B.CreateInBoundsGEP(i8_ty, slice_ai, B.getInt64(rel));
          B.CreateMemSet(dst, ms.msi->getValue(), i_hi - i_lo, llvm::commonAlignment(slice_align, rel));
        }
      }

      for (const SliceAccess& acc : accs) {
        llvm::IRBuilder<> B(acc.inst);
        const uint64_t rel = acc.lo - cl.lo;
        llvm::Value* new_ptr =
            (rel == 0) ? static_cast<llvm::Value*>(slice_ai) : B.CreateInBoundsGEP(i8_ty, slice_ai, B.getInt64(rel));
        const llvm::Align safe_align = llvm::commonAlignment(slice_align, rel);
        if (acc.is_store) {
          auto* st = llvm::cast<llvm::StoreInst>(acc.inst);
          st->setOperand(1, new_ptr);
          if (st->getAlign() > safe_align) st->setAlignment(safe_align);
        } else {
          auto* ld = llvm::cast<llvm::LoadInst>(acc.inst);
          ld->setOperand(0, new_ptr);
          if (ld->getAlign() > safe_align) ld->setAlignment(safe_align);
        }
      }
      ++split_slices;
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
  }

  return split_slices;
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

uint32_t scalarize_allocas(llvm::Module& mod, uint64_t max_bytes, bool assume_isolated_slots) {
  uint32_t changes = split_overlapping_allocas(mod);
  changes += split_non_aliasing_alloca_slices(mod, max_bytes, assume_isolated_slots);
  changes += scalarize_small_byte_allocas(mod, max_bytes);
  return changes;
}

}  // namespace karyo::passes
