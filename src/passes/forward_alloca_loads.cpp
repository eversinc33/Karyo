#include <karyo/alloca_analysis.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_compat.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/Hashing.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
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
#include <llvm/IR/PatternMatch.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::passes {

namespace {

struct ByteVal {
  bool is_const = false;
  uint8_t cbyte = 0;
  llvm::Value* src = nullptr;
  uint8_t src_byte = 0;
  int16_t src_lane = -1;
  uint8_t load_src_bytes = 0;
};

bool byte_val_eq(const ByteVal& a, const ByteVal& b) {
  return a.is_const == b.is_const && a.cbyte == b.cbyte && a.src == b.src && a.src_byte == b.src_byte &&
         a.src_lane == b.src_lane && a.load_src_bytes == b.load_src_bytes;
}

void write_val_bytes(std::map<int64_t, ByteVal>& bmap, int64_t off, llvm::Value* val, unsigned w,
                     size_t max_tracked_bytes, uint8_t load_src_bytes = 0) {
  if (load_src_bytes > 0) {
    if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(val->getType())) {
      unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
      unsigned elem_bytes = w / num_elems;
      for (unsigned e = 0; e < num_elems; ++e) {
        for (unsigned b = 0; b < elem_bytes; ++b) {
          bmap[off + static_cast<int64_t>(e * elem_bytes + b)] =
              ByteVal{false, 0, val, static_cast<uint8_t>(b), static_cast<int16_t>(e), load_src_bytes};
        }
      }
    } else {
      for (unsigned k = 0; k < w; ++k) {
        bmap[off + static_cast<int64_t>(k)] = ByteVal{false, 0, val, static_cast<uint8_t>(k), -1, load_src_bytes};
      }
    }
  } else if (llvm::isa<llvm::ConstantAggregateZero>(val)) {
    for (unsigned k = 0; k < w; ++k) {
      bmap[off + static_cast<int64_t>(k)] = ByteVal{true, 0, nullptr, 0, -1, 0};
    }
  } else if (auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(val)) {
    unsigned num_elems = cdv->getNumElements();
    unsigned elem_bytes = w / num_elems;
    for (unsigned e = 0; e < num_elems; ++e) {
      llvm::APInt ev = cdv->getElementAsAPInt(e);
      for (unsigned b = 0; b < elem_bytes; ++b) {
        uint8_t byte_v = static_cast<uint8_t>(ev.lshr(b * 8).trunc(8).getZExtValue());
        bmap[off + static_cast<int64_t>(e * elem_bytes + b)] = ByteVal{true, byte_v, nullptr, 0, -1, 0};
      }
    }
  } else if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(val->getType())) {
    unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
    unsigned elem_bytes = w / num_elems;
    for (unsigned e = 0; e < num_elems; ++e) {
      for (unsigned b = 0; b < elem_bytes; ++b) {
        bmap[off + static_cast<int64_t>(e * elem_bytes + b)] =
            ByteVal{false, 0, val, static_cast<uint8_t>(b), static_cast<int16_t>(e), 0};
      }
    }
  } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(val)) {
    const llvm::APInt& cv = ci->getValue();
    for (unsigned k = 0; k < w; ++k) {
      uint8_t byte_v = static_cast<uint8_t>(cv.lshr(k * 8).trunc(8).getZExtValue());
      bmap[off + static_cast<int64_t>(k)] = ByteVal{true, byte_v, nullptr, 0, -1, 0};
    }
  } else {
    for (unsigned k = 0; k < w; ++k) {
      bmap[off + static_cast<int64_t>(k)] = ByteVal{false, 0, val, static_cast<uint8_t>(k), -1, 0};
    }
  }
  if (bmap.size() > max_tracked_bytes) bmap.clear();
}

void fill_val_byte_array(llvm::Value* val, unsigned w, std::array<ByteVal, 16>& out_bytes, uint8_t load_src_bytes = 0) {
  if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(val->getType())) {
    unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
    unsigned elem_bytes = w / num_elems;
    for (unsigned e = 0; e < num_elems; ++e) {
      for (unsigned b = 0; b < elem_bytes; ++b) {
        out_bytes[e * elem_bytes + b] =
            ByteVal{false, 0, val, static_cast<uint8_t>(b), static_cast<int16_t>(e), load_src_bytes};
      }
    }
  } else {
    for (unsigned k = 0; k < w; ++k) {
      out_bytes[k] = ByteVal{false, 0, val, static_cast<uint8_t>(k), -1, load_src_bytes};
    }
  }
}

// A byte originating from a wide load unit (`load_src_bytes > 1`) can only be reused inside a
// scalar read that consumes the entire contiguous `load_src_bytes` unit intact. Slicing or mixing
// partial wide-load bytes after a partial overwrite would amplify poison from overwritten/unread
// sibling bytes.
bool bytes_safe_for_scalar_read(const std::array<ByteVal, 16>& bytes, unsigned start_byte, unsigned num_bytes) {
  unsigned k = 0;
  while (k < num_bytes) {
    const ByteVal& cur = bytes[start_byte + k];
    if (cur.load_src_bytes <= 1) {
      ++k;
      continue;
    }
    const unsigned unit = cur.load_src_bytes;
    if (cur.is_const || cur.src == nullptr || cur.src_byte != 0 || k + unit > num_bytes) return false;
    for (unsigned j = 0; j < unit; ++j) {
      const ByteVal& bj = bytes[start_byte + k + j];
      if (bj.is_const || bj.src != cur.src || bj.src_lane != cur.src_lane || bj.load_src_bytes != unit ||
          bj.src_byte != j) {
        return false;
      }
    }
    k += unit;
  }
  return true;
}

bool bytes_safe_for_type_read(const std::array<ByteVal, 16>& bytes, llvm::Type* ty, unsigned w) {
  if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    const unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
    const unsigned elem_bytes = w / num_elems;
    for (unsigned e = 0; e < num_elems; ++e) {
      if (!bytes_safe_for_scalar_read(bytes, e * elem_bytes, elem_bytes)) return false;
    }
    return true;
  }
  return bytes_safe_for_scalar_read(bytes, 0, w);
}

bool load_has_poison_generating_metadata(const llvm::LoadInst* li) {
  llvm::SmallVector<std::pair<unsigned, llvm::MDNode*>, 4> mds;
  li->getAllMetadata(mds);
  const unsigned va_kind = li->getContext().getMDKindID(intrinsics::kMdVa);
  for (const auto& [kind, node] : mds) {
    (void)node;
    if (kind == llvm::LLVMContext::MD_dbg || kind == va_kind) continue;
    return true;
  }
  return false;
}

bool read_known_bytes_from_map(const std::map<int64_t, ByteVal>& bmap, int64_t off, unsigned w,
                               std::array<ByteVal, 16>& out_bytes, bool allow_negative) {
  if (w == 0 || w > 16) return false;
  if (!allow_negative && off < 0) return false;
  if (off > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(w)) return false;
  for (unsigned k = 0; k < w; ++k) {
    auto bit = bmap.find(off + static_cast<int64_t>(k));
    if (bit == bmap.end()) return false;
    out_bytes[k] = bit->second;
  }
  return true;
}

unsigned byte_width_of(llvm::Type* t) {
  if (auto* it = llvm::dyn_cast<llvm::IntegerType>(t)) {
    if ((it->getBitWidth() % 8) == 0 && it->getBitWidth() > 0 && it->getBitWidth() <= 128) {
      return it->getBitWidth() / 8;
    }
  } else if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
    if (auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType())) {
      unsigned tot = et->getBitWidth() * vt->getNumElements();
      if ((et->getBitWidth() % 8) == 0 && tot > 0 && tot <= 128) return tot / 8;
    }
  }
  return 0;
}

unsigned exact_int_store_bytes(llvm::Type* t, const llvm::DataLayout& dl) {
  auto* it = llvm::dyn_cast_or_null<llvm::IntegerType>(t);
  if (!it) return 0;
  const unsigned bw = it->getBitWidth();
  if (bw != 8 && bw != 16 && bw != 32 && bw != 64 && bw != 128) return 0;
  const llvm::TypeSize tsz = dl.getTypeStoreSize(it);
  if (tsz.isScalable() || tsz.getFixedValue() != bw / 8) return 0;
  return bw / 8;
}

llvm::Value* reconstruct_int_from_bytes(llvm::LLVMContext& ctx, llvm::IRBuilder<>& ir,
                                        const std::array<ByteVal, 16>& bytes, unsigned start_byte, unsigned num_bytes) {
  unsigned bits = num_bytes * 8;
  auto* dst_ty = llvm::Type::getIntNTy(ctx, bits);
  llvm::APInt const_acc(bits, 0);
  llvm::Value* dyn_acc = nullptr;
  unsigned k = 0;
  while (k < num_bytes) {
    const ByteVal& cur_b = bytes[start_byte + k];
    if (cur_b.is_const) {
      const_acc |= llvm::APInt(bits, cur_b.cbyte).shl(k * 8);
      ++k;
      continue;
    }
    llvm::Value* src = cur_b.src;
    int16_t src_lane = cur_b.src_lane;
    unsigned src_start = cur_b.src_byte;
    unsigned run = 1;
    while (k + run < num_bytes && !bytes[start_byte + k + run].is_const && bytes[start_byte + k + run].src == src &&
           bytes[start_byte + k + run].src_lane == src_lane &&
           bytes[start_byte + k + run].src_byte == src_start + run) {
      ++run;
    }
    // Extract vector lanes via extractelement rather than bitcasting the whole vector,
    // because whole-vector bitcast becomes poison if any sibling lane is poison.
    llvm::Value* piece = (src_lane >= 0) ? ir.CreateExtractElement(src, static_cast<uint64_t>(src_lane)) : src;
    if (src_start > 0) {
      piece = ir.CreateLShr(piece, llvm::ConstantInt::get(piece->getType(), src_start * 8));
    }
    auto* run_ty = llvm::Type::getIntNTy(ctx, run * 8);
    if (piece->getType() != run_ty) {
      piece = ir.CreateTrunc(piece, run_ty);
    }
    if (piece->getType() != dst_ty) {
      piece = ir.CreateZExt(piece, dst_ty);
    }
    if (k > 0) {
      piece = ir.CreateShl(piece, llvm::ConstantInt::get(dst_ty, k * 8));
    }
    dyn_acc = dyn_acc ? ir.CreateOr(dyn_acc, piece) : piece;
    k += run;
  }
  if (!dyn_acc) {
    return llvm::ConstantInt::get(ctx, const_acc);
  }
  if (!const_acc.isZero()) {
    return ir.CreateOr(dyn_acc, llvm::ConstantInt::get(ctx, const_acc));
  }
  return dyn_acc;
}

struct SymbolicAs1Ptr {
  llvm::Value* base = nullptr;
  int64_t offset = 0;
  uint64_t align_mask = 0;
};

/// Decomposes an `addrspace(1)` pointer into `{base, offset, align_mask}` by peeling constant-offset
/// GEPs, bitcasts, `inttoptr`, `add`/`sub`/disjoint `or` by constants, full-width `ptrtoint` on
/// `addrspace(1)`, and optional trailing alignment `and X, -A` (`A` power of 2 in `[2, 64]`).
/// Rejects constant addresses, `undef`/`poison`, and offsets outside `[-2^29, 2^29]` so disjoint
/// ranges `[off1, off1+w1)` and `[off2, off2+w2)` (`w <= 16`) can never wrap modulo `2^32` or `2^64`.
std::optional<SymbolicAs1Ptr> decompose_symbolic_as1_ptr(llvm::Value* ptr, const llvm::DataLayout& dl, Arch arch) {
  if (!ptr || !ptr->getType()->isPointerTy() || ptr->getType()->getPointerAddressSpace() != kTargetAS) {
    return std::nullopt;
  }
  if (!dl.isLittleEndian()) return std::nullopt;
  const unsigned ptr_bits = (arch == Arch::X86) ? 32u : 64u;
  if (dl.getPointerSizeInBits(kTargetAS) != ptr_bits || dl.getIndexSizeInBits(kTargetAS) != ptr_bits) {
    return std::nullopt;
  }

  llvm::APInt acc(ptr_bits, 0);
  llvm::Value* cur = ptr;
  constexpr unsigned kMaxDepth = 16;

  for (unsigned depth = 0; depth < kMaxDepth && cur; ++depth) {
    if (cur->getType()->isPointerTy()) {
      if (cur->getType()->getPointerAddressSpace() != kTargetAS) break;
      if (auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
        cur = bc->getOperand(0);
        continue;
      }
      if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
        if (asc->getSrcAddressSpace() == kTargetAS && asc->getDestAddressSpace() == kTargetAS) {
          cur = asc->getOperand(0);
          continue;
        }
        break;
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        if (gep->getPointerAddressSpace() != kTargetAS ||
            dl.getIndexSizeInBits(gep->getPointerAddressSpace()) != ptr_bits) {
          break;
        }
        llvm::APInt gap = ir::gep_offset_apint(dl, gep);
        if (!gep->accumulateConstantOffset(dl, gap)) break;
        acc += gap.sextOrTrunc(ptr_bits);
        cur = gep->getPointerOperand();
        continue;
      }
      if (llvm::Value* int_op = ir::unwrap_inttoptr_operand(cur)) {
        if (int_op->getType()->isIntegerTy(ptr_bits)) {
          cur = int_op;
          continue;
        }
      }
      break;
    }

    if (cur->getType()->isIntegerTy(ptr_bits)) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
        const unsigned opc = bo->getOpcode();
        const bool is_add_like =
            (opc == llvm::Instruction::Add) ||
            (opc == llvm::Instruction::Or && (llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint() ||
                                              llvm::haveNoCommonBitsSet(bo->getOperand(0), bo->getOperand(1), dl)));
        if (is_add_like) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            acc += ci->getValue();
            cur = bo->getOperand(0);
            continue;
          }
          if (auto* ci0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            acc += ci0->getValue();
            cur = bo->getOperand(1);
            continue;
          }
        } else if (opc == llvm::Instruction::Sub) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            acc -= ci->getValue();
            cur = bo->getOperand(0);
            continue;
          }
        }
      } else if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
        if (ir::is_full_width_ptrtoint(pti, dl) && pti->getPointerAddressSpace() == kTargetAS) {
          cur = pti->getPointerOperand();
          continue;
        }
      }
    }
    break;
  }

  uint64_t align_mask = 0;
  if (auto* bo = llvm::dyn_cast_or_null<llvm::BinaryOperator>(cur);
      bo && bo->getOpcode() == llvm::Instruction::And && bo->getType()->isIntegerTy(ptr_bits)) {
    auto match_align = [&](llvm::Value* base_v, llvm::Value* mask_v) -> bool {
      auto* ci = llvm::dyn_cast<llvm::ConstantInt>(mask_v);
      if (!ci || ci->getBitWidth() != ptr_bits) return false;
      const llvm::APInt inv = ~ci->getValue();
      if (inv.isZero() || inv.ugt(63)) return false;
      const uint64_t align_val = inv.getZExtValue() + 1;
      if ((align_val & (align_val - 1)) != 0) return false;
      cur = base_v;
      align_mask = align_val;
      return true;
    };
    if (!match_align(bo->getOperand(0), bo->getOperand(1))) {
      (void)match_align(bo->getOperand(1), bo->getOperand(0));
    }
  }

  if (!cur || llvm::isa<llvm::Constant>(cur) || llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur)) {
    return std::nullopt;
  }

  constexpr int64_t kMaxSymOffset = (int64_t{1} << 29);
  constexpr int64_t kMaxAccessBytes = 16;
  const int64_t soff = acc.getSExtValue();
  if (soff <= -kMaxSymOffset || soff >= kMaxSymOffset) return std::nullopt;
  if (arch == Arch::X86) {
    const int64_t abs_off = (soff < 0) ? -soff : soff;
    if (abs_off + kMaxAccessBytes >= (int64_t{1} << 30)) return std::nullopt;
  }
  return SymbolicAs1Ptr{cur, soff, align_mask};
}

/// Strictly intra-block same-symbolic-base `addrspace(1)` store-to-load forwarding and
/// poison-safe load-to-load CSE. Invalidates all other symbolic bases on any store to a
/// different base, and clears all bases on unknown stores, atomics, volatiles, fences,
/// memory intrinsics, or memory-accessing calls.
uint32_t forward_same_base_as1_loads(llvm::Module& mod) {
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;
  const unsigned as1_bits = dl.getPointerSizeInBits(kTargetAS);
  if (as1_bits != 32 && as1_bits != 64) return 0;
  const Arch arch = (as1_bits == 32) ? Arch::X86 : Arch::X86_64;

  struct SymBaseKey {
    llvm::Value* base = nullptr;
    uint64_t align_mask = 0;
    bool operator==(const SymBaseKey& o) const = default;
  };
  struct SymBaseKeyHash {
    size_t operator()(const SymBaseKey& k) const noexcept {
      return static_cast<size_t>(llvm::hash_combine(k.base, k.align_mask));
    }
  };
  struct SymBaseEntry {
    llvm::Value* rep_ptr = nullptr;
    std::map<int64_t, ByteVal> bytes;
  };

  constexpr size_t kMaxTrackedBases = 32;
  constexpr size_t kMaxTrackedBytesPerBase = 256;

  uint32_t forwarded = 0;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    llvm::DominatorTree DT(fn);
    ir::TrackedAllocasContext tctx;
    tctx.collect(fn, dl);
    std::vector<llvm::LoadInst*> to_erase;

    for (llvm::BasicBlock& bb : fn) {
      if (!DT.isReachableFromEntry(&bb)) continue;
      std::unordered_set<llvm::AllocaInst*> currently_escaped;
      std::unordered_set<llvm::AllocaInst*> currently_mem_escaped;
      std::unordered_set<llvm::AllocaInst*> currently_bits_exposed;
      if (!tctx.tracked.empty()) {
        for (const auto& [ai, bset] : tctx.escaped_on_entry) {
          if (bset.contains(&bb)) currently_escaped.insert(ai);
        }
        for (const auto& [ai, bset] : tctx.mem_escaped_on_entry) {
          if (bset.contains(&bb)) currently_mem_escaped.insert(ai);
        }
        for (const auto& [ai, bset] : tctx.bits_exposed_on_entry) {
          if (bset.contains(&bb)) currently_bits_exposed.insert(ai);
        }
      }

      std::unordered_map<SymBaseKey, SymBaseEntry, SymBaseKeyHash> tracked;

      auto invalidate_for_as0_alloca = [&](llvm::AllocaInst* ai) {
        if (!ai || !currently_escaped.contains(ai)) return;
        const bool exposed = currently_bits_exposed.contains(ai);
        const bool mem_esc = currently_mem_escaped.contains(ai);
        for (auto it = tracked.begin(); it != tracked.end();) {
          if (!it->second.rep_ptr || ir::ptr_may_alias_escaped_alloca(it->second.rep_ptr, ai, dl, exposed, mem_esc)) {
            it = tracked.erase(it);
          } else {
            ++it;
          }
        }
      };

      for (llvm::Instruction& inst : bb) {
        if (!tctx.tracked.empty()) {
          for (const auto& [ai, eset] : tctx.escapes) {
            if (eset.contains(&inst)) currently_escaped.insert(ai);
          }
          for (const auto& [ai, eset] : tctx.mem_escapes) {
            if (eset.contains(&inst)) currently_mem_escaped.insert(ai);
          }
          for (const auto& [ai, eset] : tctx.bits_exposed_escapes) {
            if (eset.contains(&inst)) currently_bits_exposed.insert(ai);
          }
        }

        if (llvm::isa<llvm::AtomicRMWInst>(&inst) || llvm::isa<llvm::AtomicCmpXchgInst>(&inst) ||
            llvm::isa<llvm::FenceInst>(&inst)) {
          tracked.clear();
          continue;
        }

        if (auto* mi = llvm::dyn_cast<llvm::AnyMemIntrinsic>(&inst)) {
          if (!mi->isVolatile() && mi->getDestAddressSpace() == ir::kLocalAS) {
            if (auto* uai = tctx.find_underlying(mi->getRawDest()); uai && !currently_escaped.contains(uai)) {
              continue;
            }
          }
          tracked.clear();
          continue;
        }

        if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
          if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb); ii && ii->isLifetimeStartOrEnd()) {
            if (llvm::Value* lptr = llvm_compat::lifetime_ptr_arg(ii)) {
              if (auto* uai = tctx.find_underlying(lptr); uai && !currently_escaped.contains(uai)) {
                continue;
              }
            }
            tracked.clear();
            continue;
          }
          if (llvm::Function* cf = cb->getCalledFunction()) {
            const llvm::StringRef nm = cf->getName();
            if (nm == intrinsics::kEntryReg) continue;
            if (nm == intrinsics::kClobberRange && cb->arg_size() >= 1) {
              if (auto* uai = tctx.find_underlying(cb->getArgOperand(0)); uai && !currently_escaped.contains(uai)) {
                continue;
              }
              tracked.clear();
              continue;
            }
          }
          if (!cb->doesNotAccessMemory() && !cb->onlyAccessesInaccessibleMemory()) {
            tracked.clear();
          }
          continue;
        }

        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          if (si->isVolatile() || si->isAtomic()) {
            tracked.clear();
            continue;
          }
          const unsigned ptr_as = si->getPointerAddressSpace();
          if (ptr_as != kTargetAS) {
            if (ptr_as == ir::kLocalAS) {
              if (auto* uai = tctx.find_underlying(si->getPointerOperand())) {
                invalidate_for_as0_alloca(uai);
                continue;
              }
            }
            tracked.clear();
            continue;
          }

          auto dec = decompose_symbolic_as1_ptr(si->getPointerOperand(), dl, arch);
          if (!dec) {
            tracked.clear();
            continue;
          }
          const SymBaseKey key{dec->base, dec->align_mask};
          // Two distinct symbolic bases may alias at runtime: invalidate all other bases.
          for (auto it = tracked.begin(); it != tracked.end();) {
            if (!(it->first == key)) it = tracked.erase(it);
            else ++it;
          }

          llvm::Value* sval = si->getValueOperand();
          const unsigned sw = exact_int_store_bytes(sval->getType(), dl);
          if (sw > 0) {
            auto& entry = tracked[key];
            entry.rep_ptr = si->getPointerOperand();
            write_val_bytes(entry.bytes, dec->offset, sval, sw, kMaxTrackedBytesPerBase);
            if (entry.bytes.empty()) tracked.erase(key);
          } else {
            const llvm::TypeSize tsz = dl.getTypeStoreSize(sval->getType());
            auto it = tracked.find(key);
            if (it != tracked.end()) {
              if (!tsz.isScalable() && tsz.getFixedValue() > 0 && tsz.getFixedValue() <= 64) {
                const int64_t lo = dec->offset;
                const int64_t hi = dec->offset + static_cast<int64_t>(tsz.getFixedValue());
                it->second.bytes.erase(it->second.bytes.lower_bound(lo), it->second.bytes.lower_bound(hi));
                if (it->second.bytes.empty()) tracked.erase(it);
              } else {
                tracked.erase(it);
              }
            }
          }
          continue;
        }

        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          if (li->isVolatile() || li->isAtomic()) {
            tracked.clear();
            continue;
          }
          if (li->getPointerAddressSpace() != kTargetAS) continue;
          const unsigned lw = exact_int_store_bytes(li->getType(), dl);
          if (lw == 0) continue;

          auto dec = decompose_symbolic_as1_ptr(li->getPointerOperand(), dl, arch);
          if (!dec) continue;
          const SymBaseKey key{dec->base, dec->align_mask};
          auto it = tracked.find(key);
          if (it != tracked.end()) {
            std::array<ByteVal, 16> bytes{};
            if (read_known_bytes_from_map(it->second.bytes, dec->offset, lw, bytes, /*allow_negative=*/true) &&
                bytes_safe_for_scalar_read(bytes, 0, lw)) {
              llvm::IRBuilder<> ir(li);
              llvm::Value* repl = reconstruct_int_from_bytes(ctx, ir, bytes, 0, lw);
              if (repl != li) {
                li->replaceAllUsesWith(repl);
                to_erase.push_back(li);
                ++forwarded;
                continue;
              }
            }
          }

          if (load_has_poison_generating_metadata(li)) continue;
          if (it == tracked.end() && tracked.size() >= kMaxTrackedBases) continue;
          // Preserve strictly stronger store/constant bytes (`load_src_bytes <= 1`) rather than
          // replacing them with a weaker wide load entry (`load_src_bytes > 1`) on a miss.
          if (it != tracked.end() && lw > 1) {
            bool has_stronger_bytes = false;
            for (unsigned k = 0; k < lw; ++k) {
              auto bit = it->second.bytes.find(dec->offset + static_cast<int64_t>(k));
              if (bit != it->second.bytes.end() && bit->second.load_src_bytes <= 1) {
                has_stronger_bytes = true;
                break;
              }
            }
            if (has_stronger_bytes) continue;
          }
          auto& entry = tracked[key];
          entry.rep_ptr = li->getPointerOperand();
          write_val_bytes(entry.bytes, dec->offset, li, lw, kMaxTrackedBytesPerBase,
                          /*load_src_bytes=*/static_cast<uint8_t>(lw));
          if (entry.bytes.empty()) tracked.erase(key);
          continue;
        }

        if (inst.mayWriteToMemory()) {
          tracked.clear();
        }
      }
    }

    for (llvm::LoadInst* li : to_erase) {
      li->eraseFromParent();
    }
  }
  return forwarded;
}

}  // namespace

uint32_t forward_alloca_loads(llvm::Module& mod) {
  llvm::LLVMContext& ctx = mod.getContext();
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;

  using BlockByteState = std::unordered_map<llvm::AllocaInst*, std::map<int64_t, ByteVal>>;
  constexpr size_t kMaxTrackedBytesPerAlloca = 4096;
  constexpr unsigned kMaxFixpointVisitsPerBlock = 8;

  auto states_equal = [&](const BlockByteState& a, const BlockByteState& b) -> bool {
    if (a.size() != b.size()) return false;
    for (const auto& [ai, ma] : a) {
      auto it = b.find(ai);
      if (it == b.end() || it->second.size() != ma.size()) return false;
      for (const auto& [off, bv] : ma) {
        auto bit = it->second.find(off);
        if (bit == it->second.end() || !byte_val_eq(bit->second, bv)) return false;
      }
    }
    return true;
  };

  auto intersect_into = [&](BlockByteState& dst, const BlockByteState& other) {
    for (auto ait = dst.begin(); ait != dst.end();) {
      auto oit = other.find(ait->first);
      if (oit == other.end()) {
        ait = dst.erase(ait);
        continue;
      }
      auto& dm = ait->second;
      const auto& om = oit->second;
      for (auto bit = dm.begin(); bit != dm.end();) {
        auto obit = om.find(bit->first);
        if (obit == om.end() || !byte_val_eq(bit->second, obit->second)) {
          bit = dm.erase(bit);
        } else {
          ++bit;
        }
      }
      if (dm.empty()) ait = dst.erase(ait);
      else ++ait;
    }
  };

  auto normalize_state = [&](BlockByteState& st) {
    for (auto ait = st.begin(); ait != st.end();) {
      if (ait->second.empty() || ait->second.size() > kMaxTrackedBytesPerAlloca) {
        ait = st.erase(ait);
      } else {
        ++ait;
      }
    }
  };

  auto write_alloca_bytes = [&](std::map<int64_t, ByteVal>& bmap, int64_t off, llvm::Value* val, unsigned w,
                                uint8_t load_src_bytes = 0) {
    write_val_bytes(bmap, off, val, w, kMaxTrackedBytesPerAlloca, load_src_bytes);
  };

  auto read_known_bytes = [&](const BlockByteState& st, llvm::AllocaInst* ai, int64_t off, unsigned w,
                              std::array<ByteVal, 16>& out_bytes) -> bool {
    auto sit = st.find(ai);
    if (sit == st.end()) return false;
    return read_known_bytes_from_map(sit->second, off, w, out_bytes, /*allow_negative=*/false);
  };

  auto reconstruct_int = [&](llvm::IRBuilder<>& ir, const std::array<ByteVal, 16>& bytes, unsigned start_byte,
                             unsigned num_bytes) -> llvm::Value* {
    return reconstruct_int_from_bytes(ctx, ir, bytes, start_byte, num_bytes);
  };

  struct PendingStoreRewrite {
    llvm::StoreInst* si = nullptr;
    llvm::FreezeInst* fr = nullptr;
    llvm::Value* cond = nullptr;
    llvm::AllocaInst* ai_t = nullptr;
    int64_t off_t = 0;
    llvm::AllocaInst* ai_f = nullptr;
    int64_t off_f = 0;
    bool is_same_slot = false;
    bool must_rewrite_if_forwarded = false;
  };

  uint32_t forwarded = 0;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    ir::TrackedAllocasContext tctx;
    tctx.collect(fn, dl);
    if (tctx.tracked.empty()) continue;

    llvm::DominatorTree DT(fn);
    llvm::DenseMap<const llvm::AllocaInst*, bool> lifetime_cache;
    auto cached_has_lifetime = [&](const llvm::AllocaInst* ai) -> bool {
      auto [it, inserted] = lifetime_cache.try_emplace(ai, false);
      if (inserted) it->second = ir::alloca_has_lifetime_intrinsics(ai);
      return it->second;
    };
    std::vector<llvm::BasicBlock*> rpo_blocks;
    llvm::DenseMap<llvm::BasicBlock*, size_t> rpo_idx;
    {
      llvm::ReversePostOrderTraversal<llvm::Function*> rpot(&fn);
      for (llvm::BasicBlock* bbp : rpot) {
        rpo_idx[bbp] = rpo_blocks.size();
        rpo_blocks.push_back(bbp);
      }
    }

    auto filter_strictly_dominated = [&](BlockByteState& st, llvm::BasicBlock* bb) {
      for (auto ait = st.begin(); ait != st.end();) {
        auto& bmap = ait->second;
        for (auto bit = bmap.begin(); bit != bmap.end();) {
          if (!bit->second.is_const) {
            if (auto* def_i = llvm::dyn_cast<llvm::Instruction>(bit->second.src);
                def_i && !DT.properlyDominates(def_i->getParent(), bb)) {
              bit = bmap.erase(bit);
              continue;
            }
          }
          ++bit;
        }
        if (bmap.empty()) ait = st.erase(ait);
        else ++ait;
      }
    };

    std::vector<llvm::LoadInst*> to_erase;
    std::vector<llvm::Instruction*> speculative_insts;
    std::vector<PendingStoreRewrite> pending_store_rewrites;
    llvm::DenseMap<llvm::Value*, llvm::Value*> load_replacements;
    uint32_t fn_forwarded = 0;

    auto resolve_live_val = [&](llvm::Value* v) -> llvm::Value* {
      unsigned hops = 0;
      while (v && hops < 64) {
        auto it = load_replacements.find(v);
        if (it == load_replacements.end() || it->second == v) break;
        v = it->second;
        ++hops;
      }
      return v;
    };

    auto remap_state_replacements = [&](BlockByteState& st) {
      if (load_replacements.empty()) return;
      for (auto& [ai, bmap] : st) {
        for (auto& [off, bv] : bmap) {
          if (bv.is_const) continue;
          llvm::Value* live = resolve_live_val(bv.src);
          bv.src = live;
          if (llvm::isa<llvm::ConstantAggregateZero>(live)) {
            bv = ByteVal{true, 0, nullptr, 0, -1};
          } else if (bv.src_lane < 0) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(live)) {
              const uint8_t byte_v = static_cast<uint8_t>(ci->getValue().lshr(bv.src_byte * 8).trunc(8).getZExtValue());
              bv = ByteVal{true, byte_v, nullptr, 0, -1};
            }
          } else if (auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(live)) {
            if (static_cast<unsigned>(bv.src_lane) < cdv->getNumElements()) {
              const llvm::APInt ev = cdv->getElementAsAPInt(static_cast<unsigned>(bv.src_lane));
              const uint8_t byte_v = static_cast<uint8_t>(ev.lshr(bv.src_byte * 8).trunc(8).getZExtValue());
              bv = ByteVal{true, byte_v, nullptr, 0, -1};
            }
          }
        }
      }
    };

    struct AssumedCond {
      llvm::Value* cond = nullptr;
      bool is_true = false;
    };

    auto match_assumed_cond = [](llvm::Value* c, const AssumedCond& a, bool& out_taken) -> bool {
      if (!c || !a.cond) return false;
      if (c == a.cond) {
        out_taken = a.is_true;
        return true;
      }
      using namespace llvm::PatternMatch;
      if (match(c, m_Not(m_Specific(a.cond))) || match(a.cond, m_Not(m_Specific(c)))) {
        out_taken = !a.is_true;
        return true;
      }
      return false;
    };

    auto should_specialize_block_edges = [&](llvm::BasicBlock* bbp) -> llvm::BranchInst* {
      auto* br = llvm::dyn_cast<llvm::BranchInst>(bbp->getTerminator());
      if (!br || !br->isConditional()) return nullptr;
      if (br->getSuccessor(0) == br->getSuccessor(1)) return nullptr;
      llvm::Value* br_cond = br->getCondition();
      if (!llvm::isGuaranteedNotToBeUndefOrPoison(br_cond, /*AC=*/nullptr, br, &DT)) return nullptr;
      const AssumedCond probe{br_cond, true};
      for (llvm::Instruction& inst : *bbp) {
        auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst);
        if (!si || si->isVolatile() || si->isAtomic()) continue;
        llvm::AllocaInst* ai = nullptr;
        int64_t off = 0;
        if (tctx.resolve_ptr(si->getPointerOperand(), dl, ai, off)) continue;
        auto bsp = ir::try_resolve_binary_select_ptr(si->getPointerOperand(), dl, tctx, bbp);
        if (!bsp || bsp->ai_t->getAddressSpace() != si->getPointerAddressSpace() ||
            bsp->ai_f->getAddressSpace() != si->getPointerAddressSpace()) {
          continue;
        }
        bool take_true = false;
        if (match_assumed_cond(bsp->cond, probe, take_true) &&
            llvm::isGuaranteedNotToBeUndefOrPoison(bsp->cond, /*AC=*/nullptr, si, &DT)) {
          return br;
        }
      }
      return nullptr;
    };

    auto run_block = [&](llvm::BasicBlock& bb, BlockByteState& state, bool emit_rewrites,
                         std::optional<AssumedCond> assumed = std::nullopt) {
      std::unordered_set<llvm::AllocaInst*> currently_escaped;
      for (const auto& [ai, bset] : tctx.escaped_on_entry) {
        if (bset.contains(&bb)) currently_escaped.insert(ai);
      }
      std::unordered_set<llvm::AllocaInst*> currently_mem_escaped;
      for (const auto& [ai, bset] : tctx.mem_escaped_on_entry) {
        if (bset.contains(&bb)) currently_mem_escaped.insert(ai);
      }
      std::unordered_set<llvm::AllocaInst*> currently_bits_exposed;
      for (const auto& [ai, bset] : tctx.bits_exposed_on_entry) {
        if (bset.contains(&bb)) currently_bits_exposed.insert(ai);
      }

      auto erase_alloca_interval = [&](llvm::AllocaInst* ai, int64_t lo, int64_t hi_excl) {
        if (lo < hi_excl) {
          auto sit = state.find(ai);
          if (sit != state.end()) {
            sit->second.erase(sit->second.lower_bound(lo), sit->second.lower_bound(hi_excl));
          }
        }
      };

      auto erase_alloca_range_or_clear = [&](llvm::AllocaInst* ai, int64_t off, uint64_t len) {
        if (!ir::alloca_range_in_index_bounds(ai, off, len, dl)) {
          state[ai].clear();
          return;
        }
        auto sit = state.find(ai);
        if (sit == state.end()) return;
        auto& bmap = sit->second;
        for (uint64_t k = 0; k < len; ++k) {
          bmap.erase(off + static_cast<int64_t>(k));
        }
      };

      auto esc_may_alias = [&](llvm::Value* p, llvm::AllocaInst* eai) {
        return ir::ptr_may_alias_escaped_alloca(p, eai, dl, currently_bits_exposed.contains(eai),
                                                currently_mem_escaped.contains(eai));
      };
      auto invalidate_alloca_range = [&](llvm::Instruction* ctx_inst, llvm::Value* ptr, llvm::Value* len_v) {
        auto* len_ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(len_v);
        const bool has_valid_len = len_ci && len_ci->getValue().getActiveBits() <= 64 && !len_ci->isMinusOne() &&
                                   len_ci->getZExtValue() <= 4096;
        llvm::AllocaInst* ai = nullptr;
        int64_t off = 0;
        if (!tctx.resolve_ptr(ptr, dl, ai, off)) {
          llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
          if (ir::collect_bounded_ptr_targets(ptr, dl, tctx, targets, 0, 0, &DT)) {
            for (const auto& [tai, toff] : targets) {
              if (has_valid_len) {
                erase_alloca_range_or_clear(tai, toff, len_ci->getZExtValue());
              } else {
                state[tai].clear();
              }
            }
            return;
          }
          if (auto* uai = tctx.find_underlying(ptr)) {
            int64_t lo = 0;
            int64_t hi_excl = 0;
            if (has_valid_len && len_ci->getZExtValue() > 0 &&
                ir::resolve_alloca_gep_byte_range(ptr, uai, dl, len_ci->getZExtValue(), lo, hi_excl, &bb)) {
              erase_alloca_interval(uai, lo, hi_excl);
            } else {
              state[uai].clear();
            }
          } else {
            if (has_valid_len && len_ci->getZExtValue() > 0) {
              if (auto proven = ir::resolve_proven_as1_alloca_byte_range(ptr, len_ci->getZExtValue(), tctx, dl,
                                                                         ctx_inst, &DT, &lifetime_cache)) {
                erase_alloca_interval(proven->ai, proven->lo, proven->hi_excl);
                return;
              }
            }
            for (llvm::AllocaInst* eai : currently_escaped) {
              if (esc_may_alias(ptr, eai)) {
                state[eai].clear();
              }
            }
          }
          return;
        }
        if (!has_valid_len) {
          state[ai].clear();
          return;
        }
        erase_alloca_range_or_clear(ai, off, len_ci->getZExtValue());
      };

      auto can_hoist_arm_load = [&](llvm::AllocaInst* arm_ai, int64_t arm_off, unsigned sw) -> bool {
        if (!arm_ai || !arm_ai->isStaticAlloca() || arm_off < 0 || sw == 0) return false;
        std::optional<llvm::TypeSize> asz = arm_ai->getAllocationSize(dl);
        if (!asz || asz->isScalable()) return false;
        const uint64_t alloc_bytes = asz->getFixedValue();
        if (sw > alloc_bytes || static_cast<uint64_t>(arm_off) > alloc_bytes - sw) return false;
        if (!ir::alloca_range_in_index_bounds(arm_ai, arm_off, sw, dl)) return false;
        return !cached_has_lifetime(arm_ai);
      };

      auto has_subsequent_in_block_consumer = [&](llvm::StoreInst* si, llvm::AllocaInst* arm_ai, int64_t arm_off,
                                                  unsigned sw, llvm::Type* store_ty) -> bool {
        const int64_t arm_hi = arm_off + static_cast<int64_t>(sw);
        const bool is_vec_store = llvm::isa<llvm::FixedVectorType>(store_ty);
        bool scan_esc = currently_escaped.contains(arm_ai);
        bool scan_mem_esc = currently_mem_escaped.contains(arm_ai);
        bool scan_bits_exp = currently_bits_exposed.contains(arm_ai);
        const auto esc_it = tctx.escapes.find(arm_ai);
        const auto mem_esc_it = tctx.mem_escapes.find(arm_ai);
        const auto bits_exp_it = tctx.bits_exposed_escapes.find(arm_ai);

        auto load_matches_slot = [&](llvm::AllocaInst* lai, int64_t loff, unsigned lw, llvm::Type* lty) -> bool {
          if (lai != arm_ai || loff < 0 || lw == 0) return false;
          if (is_vec_store) {
            return loff == arm_off && lw == sw && lty == store_ty;
          }
          if (!llvm::isa<llvm::IntegerType>(lty)) return false;
          const int64_t lhi = loff + static_cast<int64_t>(lw);
          // A hoisted scalar load has unit width `sw`, so it can only feed a subsequent load
          // that consumes `[arm_off, arm_hi)` intact without sub-slicing.
          if (loff > arm_off || lhi < arm_hi) return false;
          if (loff == arm_off && lhi == arm_hi) return true;
          auto sit = state.find(arm_ai);
          if (sit == state.end()) return false;
          std::array<ByteVal, 16> probe{};
          for (unsigned j = 0; j < lw; ++j) {
            const int64_t b = loff + static_cast<int64_t>(j);
            if (b >= arm_off && b < arm_hi) {
              probe[j] = ByteVal{false, 0, si, static_cast<uint8_t>(b - arm_off), -1, static_cast<uint8_t>(sw)};
            } else {
              auto bit = sit->second.find(b);
              if (bit == sit->second.end()) return false;
              probe[j] = bit->second;
            }
          }
          return bytes_safe_for_scalar_read(probe, 0, lw);
        };

        constexpr unsigned kMaxLookahead = 128;
        unsigned steps = 0;
        for (auto it = std::next(si->getIterator()), end = bb.end(); it != end && steps < kMaxLookahead;
             ++it, ++steps) {
          llvm::Instruction& next_i = *it;
          if (esc_it != tctx.escapes.end() && esc_it->second.contains(&next_i)) scan_esc = true;
          if (mem_esc_it != tctx.mem_escapes.end() && mem_esc_it->second.contains(&next_i)) scan_mem_esc = true;
          if (bits_exp_it != tctx.bits_exposed_escapes.end() && bits_exp_it->second.contains(&next_i)) {
            scan_bits_exp = true;
          }

          if (auto* nli = llvm::dyn_cast<llvm::LoadInst>(&next_i)) {
            if (nli->isAtomic()) {
              if (scan_esc) return false;
              continue;
            }
            if (nli->isVolatile()) continue;
            const unsigned lw = byte_width_of(nli->getType());
            if (lw == 0) continue;
            llvm::AllocaInst* lai = nullptr;
            int64_t loff = 0;
            if (tctx.resolve_ptr(nli->getPointerOperand(), dl, lai, loff)) {
              if (load_matches_slot(lai, loff, lw, nli->getType())) return true;
            } else if (llvm::isa<llvm::IntegerType>(nli->getType())) {
              if (auto nbsp = ir::try_resolve_binary_select_ptr(nli->getPointerOperand(), dl, tctx, &bb);
                  nbsp && nbsp->ai_t->getAddressSpace() == nli->getPointerAddressSpace() &&
                  nbsp->ai_f->getAddressSpace() == nli->getPointerAddressSpace()) {
                if (load_matches_slot(nbsp->ai_t, nbsp->off_t, lw, nli->getType()) ||
                    load_matches_slot(nbsp->ai_f, nbsp->off_f, lw, nli->getType())) {
                  return true;
                }
              }
            }
            continue;
          }

          if (auto* nsi = llvm::dyn_cast<llvm::StoreInst>(&next_i)) {
            llvm::AllocaInst* nai = nullptr;
            int64_t noff = 0;
            if (tctx.resolve_ptr(nsi->getPointerOperand(), dl, nai, noff)) {
              if (nai != arm_ai) continue;
              const unsigned nw = (nsi->isVolatile() || nsi->isAtomic())
                                      ? 0
                                      : ir::alloca_access_bytes(nsi->getValueOperand()->getType(), dl, 4096);
              if (nw == 0 || noff < 0 || noff > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(nw)) {
                return false;
              }
              if (noff < arm_hi && noff + static_cast<int64_t>(nw) > arm_off) return false;
              continue;
            }
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            const unsigned nbytes = (nsi->isVolatile() || nsi->isAtomic())
                                        ? 0
                                        : ir::alloca_access_bytes(nsi->getValueOperand()->getType(), dl, 4096);
            if (ir::collect_bounded_ptr_targets(nsi->getPointerOperand(), dl, tctx, targets, 0, 0, &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (tai != arm_ai) continue;
                if (nbytes == 0 || toff < 0 ||
                    toff > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(nbytes) ||
                    (toff < arm_hi && toff + static_cast<int64_t>(nbytes) > arm_off)) {
                  return false;
                }
              }
              continue;
            }
            if (auto* uai = tctx.find_underlying(nsi->getPointerOperand())) {
              if (uai != arm_ai) continue;
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (nbytes > 0 &&
                  ir::resolve_alloca_gep_byte_range(nsi->getPointerOperand(), uai, dl, nbytes, lo, hi_excl, &bb)) {
                if (lo < arm_hi && hi_excl > arm_off) return false;
                continue;
              }
              return false;
            }
            if (nbytes > 0) {
              if (auto proven = ir::resolve_proven_as1_alloca_byte_range(nsi->getPointerOperand(), nbytes, tctx, dl,
                                                                         nsi, &DT, &lifetime_cache)) {
                if (proven->ai != arm_ai) continue;
                if (proven->lo < arm_hi && proven->hi_excl > arm_off) return false;
                continue;
              }
            }
            if (scan_esc &&
                ir::ptr_may_alias_escaped_alloca(nsi->getPointerOperand(), arm_ai, dl, scan_bits_exp, scan_mem_esc)) {
              return false;
            }
            continue;
          }

          if (llvm::isa<llvm::AnyMemIntrinsic>(&next_i) || llvm::isa<llvm::AtomicRMWInst>(&next_i) ||
              llvm::isa<llvm::AtomicCmpXchgInst>(&next_i) || llvm::isa<llvm::FenceInst>(&next_i)) {
            return false;
          }

          if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&next_i)) {
            if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb); ii && ii->isLifetimeStartOrEnd()) {
              return false;
            }
            if (llvm::Function* cal_f = cb->getCalledFunction();
                cal_f && cal_f->getName() == intrinsics::kClobberRange) {
              return false;
            }
            if (scan_esc && !cb->doesNotAccessMemory() && !cb->onlyReadsMemory() &&
                !cb->onlyAccessesInaccessibleMemory()) {
              return false;
            }
          }
        }
        return false;
      };

      for (llvm::Instruction& inst : bb) {
        for (const auto& [ai, eset] : tctx.escapes) {
          if (eset.contains(&inst)) currently_escaped.insert(ai);
        }
        for (const auto& [ai, eset] : tctx.mem_escapes) {
          if (eset.contains(&inst)) currently_mem_escaped.insert(ai);
        }
        for (const auto& [ai, eset] : tctx.bits_exposed_escapes) {
          if (eset.contains(&inst)) currently_bits_exposed.insert(ai);
        }

        if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
          if (!llvm::isa<llvm::MemSetInst>(cb) && !llvm::isa<llvm::MemTransferInst>(cb)) {
            auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
            if (ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                       ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end)) {
              if (llvm::Value* lptr = llvm_compat::lifetime_ptr_arg(ii)) {
                invalidate_alloca_range(ii, lptr, llvm_compat::lifetime_size_arg(ii));
              }
              continue;
            }
            if (llvm::Function* cal_f = cb->getCalledFunction();
                cal_f && cal_f->getName() == intrinsics::kClobberRange && cb->arg_size() >= 2) {
              invalidate_alloca_range(cb, cb->getArgOperand(0), cb->getArgOperand(1));
              continue;
            }
            if (!cb->doesNotAccessMemory() && !cb->onlyReadsMemory() && !cb->onlyAccessesInaccessibleMemory()) {
              for (llvm::AllocaInst* eai : currently_escaped)
                state[eai].clear();
            }
          }
        }
        if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (tctx.resolve_ptr(rmw->getPointerOperand(), dl, ai, off)) {
            state[ai].clear();
          } else if (auto* uai = tctx.find_underlying(rmw->getPointerOperand())) {
            state[uai].clear();
          } else {
            for (llvm::AllocaInst* eai : currently_escaped) {
              if (esc_may_alias(rmw->getPointerOperand(), eai)) {
                state[eai].clear();
              }
            }
          }
          continue;
        }
        if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (tctx.resolve_ptr(cx->getPointerOperand(), dl, ai, off)) {
            state[ai].clear();
          } else if (auto* uai = tctx.find_underlying(cx->getPointerOperand())) {
            state[uai].clear();
          } else {
            for (llvm::AllocaInst* eai : currently_escaped) {
              if (esc_may_alias(cx->getPointerOperand(), eai)) {
                state[eai].clear();
              }
            }
          }
          continue;
        }
        if (llvm::isa<llvm::FenceInst>(&inst)) {
          for (llvm::AllocaInst* eai : currently_escaped)
            state[eai].clear();
          continue;
        }
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!tctx.resolve_ptr(si->getPointerOperand(), dl, ai, off)) {
            llvm::Value* sval = si->getValueOperand();
            if (!emit_rewrites && assumed.has_value() && !si->isVolatile() && !si->isAtomic()) {
              if (auto bsp = ir::try_resolve_binary_select_ptr(si->getPointerOperand(), dl, tctx, &bb);
                  bsp && bsp->ai_t->getAddressSpace() == si->getPointerAddressSpace() &&
                  bsp->ai_f->getAddressSpace() == si->getPointerAddressSpace()) {
                bool take_true = false;
                if (llvm::isGuaranteedNotToBeUndefOrPoison(bsp->cond, /*AC=*/nullptr, si, &DT) &&
                    match_assumed_cond(bsp->cond, *assumed, take_true)) {
                  llvm::AllocaInst* arm_ai = take_true ? bsp->ai_t : bsp->ai_f;
                  int64_t arm_off = take_true ? bsp->off_t : bsp->off_f;
                  const unsigned edge_sw = byte_width_of(sval->getType());
                  if (edge_sw == 0 || !ir::alloca_range_in_index_bounds(arm_ai, arm_off, edge_sw, dl)) {
                    state[arm_ai].clear();
                  } else {
                    write_alloca_bytes(state[arm_ai], arm_off, sval, edge_sw);
                  }
                  continue;
                }
              }
            }
            const unsigned sw =
                (!si->isVolatile() && !si->isAtomic() &&
                 (llvm::isa<llvm::IntegerType>(sval->getType()) || llvm::isa<llvm::FixedVectorType>(sval->getType())))
                    ? byte_width_of(sval->getType())
                    : 0;
            const llvm::TypeSize sval_tsz =
                (sw > 0) ? dl.getTypeStoreSize(sval->getType()) : llvm::TypeSize::getFixed(0);
            if (sw > 0 && !sval_tsz.isScalable() && sval_tsz.getFixedValue() == sw) {
              if (auto bsp = ir::try_resolve_binary_select_ptr(si->getPointerOperand(), dl, tctx, &bb);
                  bsp && bsp->ai_t->getAddressSpace() == si->getPointerAddressSpace() &&
                  bsp->ai_f->getAddressSpace() == si->getPointerAddressSpace()) {
                const bool cond_noundef = llvm::isGuaranteedNotToBeUndefOrPoison(bsp->cond, /*AC=*/nullptr, si, &DT);
                // When multiple selects share a condition that may be `undef`, cross-term offsets are
                // only eliminable if the entire select/GEP chain is single-use within this block so
                // Phase 2 can rewrite `si`'s pointer without desynchronizing other users.
                if (bsp->num_selects == 1 || cond_noundef || bsp->chain_single_use) {
                  const bool same_slot = (bsp->ai_t == bsp->ai_f && bsp->off_t == bsp->off_f);
                  if (same_slot && ir::alloca_range_in_index_bounds(bsp->ai_t, bsp->off_t, sw, dl)) {
                    if (emit_rewrites && bsp->num_selects > 1 && !cond_noundef) {
                      pending_store_rewrites.push_back(PendingStoreRewrite{
                          si, /*fr=*/nullptr, bsp->cond, bsp->ai_t, bsp->off_t, bsp->ai_t, bsp->off_t,
                          /*is_same_slot=*/true, /*must_rewrite_if_forwarded=*/true});
                    }
                    write_alloca_bytes(state[bsp->ai_t], bsp->off_t, sval, sw);
                    continue;
                  }
                  const bool disjoint =
                      (bsp->ai_t != bsp->ai_f) || (ir::alloca_range_in_index_bounds(bsp->ai_t, bsp->off_t, sw, dl) &&
                                                   ir::alloca_range_in_index_bounds(bsp->ai_f, bsp->off_f, sw, dl) &&
                                                   (bsp->off_t + static_cast<int64_t>(sw) <= bsp->off_f ||
                                                    bsp->off_f + static_cast<int64_t>(sw) <= bsp->off_t));
                  if (emit_rewrites && disjoint && (cond_noundef || bsp->chain_single_use)) {
                    std::array<ByteVal, 16> t_prev{};
                    std::array<ByteVal, 16> f_prev{};
                    bool t_ok = ir::alloca_range_in_index_bounds(bsp->ai_t, bsp->off_t, sw, dl) &&
                                read_known_bytes(state, bsp->ai_t, bsp->off_t, sw, t_prev) &&
                                bytes_safe_for_type_read(t_prev, sval->getType(), sw);
                    bool f_ok = ir::alloca_range_in_index_bounds(bsp->ai_f, bsp->off_f, sw, dl) &&
                                read_known_bytes(state, bsp->ai_f, bsp->off_f, sw, f_prev) &&
                                bytes_safe_for_type_read(f_prev, sval->getType(), sw);

                    llvm::IRBuilder<> B(si);
                    auto record_if_inst = [&](llvm::Value* v) {
                      if (auto* vi = llvm::dyn_cast<llvm::Instruction>(v)) {
                        speculative_insts.push_back(vi);
                      }
                    };
                    auto try_hoist_arm = [&](llvm::AllocaInst* arm_ai, int64_t arm_off,
                                             std::array<ByteVal, 16>& prev_out) -> bool {
                      if (!can_hoist_arm_load(arm_ai, arm_off, sw)) return false;
                      if (!has_subsequent_in_block_consumer(si, arm_ai, arm_off, sw, sval->getType())) return false;
                      llvm::Value* ptr = arm_ai;
                      if (arm_off > 0) {
                        const unsigned idx_bits = dl.getIndexTypeSizeInBits(arm_ai->getType());
                        ptr = B.CreateInBoundsGEP(llvm::Type::getInt8Ty(ctx), arm_ai,
                                                  llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_bits),
                                                                         static_cast<uint64_t>(arm_off)),
                                                  "hoist.gep");
                        record_if_inst(ptr);
                      }
                      auto* hoisted = B.CreateAlignedLoad(sval->getType(), ptr, llvm::Align(1), /*isVolatile=*/false,
                                                          "hoist.prior");
                      record_if_inst(hoisted);
                      unsigned unit_bytes = sw;
                      if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(sval->getType())) {
                        unit_bytes = sw / static_cast<unsigned>(vt->getNumElements());
                      }
                      fill_val_byte_array(hoisted, sw, prev_out, static_cast<uint8_t>(unit_bytes));
                      return true;
                    };
                    if (!t_ok) t_ok = try_hoist_arm(bsp->ai_t, bsp->off_t, t_prev);
                    if (!f_ok) f_ok = try_hoist_arm(bsp->ai_f, bsp->off_f, f_prev);

                    if (t_ok || f_ok) {
                      llvm::Value* fc = bsp->cond;
                      if (!cond_noundef) {
                        auto* fr = llvm::cast<llvm::FreezeInst>(B.CreateFreeze(bsp->cond));
                        fc = fr;
                        pending_store_rewrites.push_back(PendingStoreRewrite{
                            si, fr, bsp->cond, bsp->ai_t, bsp->off_t, bsp->ai_f, bsp->off_f,
                            /*is_same_slot=*/false, /*must_rewrite_if_forwarded=*/(bsp->num_selects > 1)});
                      }
                      auto update_scalar_slice = [&](std::map<int64_t, ByteVal>& bmap, int64_t base_off,
                                                     const std::array<ByteVal, 16>& prev_bytes, unsigned prev_base,
                                                     llvm::Value* scalar_val, unsigned slice_bytes, bool is_true_arm) {
                        unsigned k = 0;
                        while (k < slice_bytes) {
                          // Partition prior bytes into maximal homogeneous runs so independent values
                          // are never merged via `or`, preventing cross-value poison contamination.
                          const ByteVal& first = prev_bytes[prev_base + k];
                          unsigned run = 1;
                          if (first.is_const) {
                            while (k + run < slice_bytes && prev_bytes[prev_base + k + run].is_const)
                              ++run;
                          } else {
                            while (k + run < slice_bytes && !prev_bytes[prev_base + k + run].is_const &&
                                   prev_bytes[prev_base + k + run].src == first.src &&
                                   prev_bytes[prev_base + k + run].src_lane == first.src_lane &&
                                   prev_bytes[prev_base + k + run].load_src_bytes == first.load_src_bytes &&
                                   prev_bytes[prev_base + k + run].src_byte == first.src_byte + run) {
                              ++run;
                            }
                          }
                          auto* run_ty = llvm::Type::getIntNTy(ctx, run * 8);
                          llvm::Value* prev_slice = nullptr;
                          if (first.is_const) {
                            llvm::APInt acc(run * 8, 0);
                            for (unsigned j = 0; j < run; ++j) {
                              acc |= llvm::APInt(run * 8, prev_bytes[prev_base + k + j].cbyte).shl(j * 8);
                            }
                            prev_slice = llvm::ConstantInt::get(ctx, acc);
                          } else {
                            llvm::Value* p = first.src;
                            if (first.src_lane >= 0) {
                              p = B.CreateExtractElement(p, static_cast<uint64_t>(first.src_lane));
                              record_if_inst(p);
                            }
                            if (first.src_byte > 0) {
                              p = B.CreateLShr(p, llvm::ConstantInt::get(p->getType(), first.src_byte * 8));
                              record_if_inst(p);
                            }
                            if (p->getType() != run_ty) {
                              p = B.CreateTrunc(p, run_ty);
                              record_if_inst(p);
                            }
                            prev_slice = p;
                          }
                          llvm::Value* val_slice = scalar_val;
                          if (k > 0) {
                            val_slice = B.CreateLShr(val_slice, llvm::ConstantInt::get(val_slice->getType(), k * 8));
                            record_if_inst(val_slice);
                          }
                          if (val_slice->getType() != run_ty) {
                            val_slice = B.CreateTrunc(val_slice, run_ty);
                            record_if_inst(val_slice);
                          }
                          llvm::Value* sel_v = B.CreateSelect(fc, is_true_arm ? val_slice : prev_slice,
                                                              is_true_arm ? prev_slice : val_slice);
                          record_if_inst(sel_v);
                          const uint8_t out_load_bytes = (first.load_src_bytes > 1) ? first.load_src_bytes : 0;
                          write_alloca_bytes(bmap, base_off + static_cast<int64_t>(k), sel_v, run, out_load_bytes);
                          k += run;
                        }
                      };
                      auto update_arm = [&](llvm::AllocaInst* arm_ai, int64_t arm_off,
                                            const std::array<ByteVal, 16>& prev_bytes, bool is_true_arm) {
                        auto& bmap = state[arm_ai];
                        if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(sval->getType())) {
                          const unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
                          const unsigned elem_bytes = sw / num_elems;
                          bool whole_same_vec =
                              !prev_bytes[0].is_const && prev_bytes[0].src && prev_bytes[0].src->getType() == vt;
                          for (unsigned e = 0; e < num_elems && whole_same_vec; ++e) {
                            for (unsigned b = 0; b < elem_bytes; ++b) {
                              const ByteVal& bv = prev_bytes[e * elem_bytes + b];
                              if (bv.is_const || bv.src != prev_bytes[0].src ||
                                  bv.src_lane != static_cast<int16_t>(e) ||
                                  bv.load_src_bytes != prev_bytes[0].load_src_bytes || bv.src_byte != b) {
                                whole_same_vec = false;
                                break;
                              }
                            }
                          }
                          if (whole_same_vec) {
                            llvm::Value* sel_v = B.CreateSelect(fc, is_true_arm ? sval : prev_bytes[0].src,
                                                                is_true_arm ? prev_bytes[0].src : sval);
                            record_if_inst(sel_v);
                            const uint8_t out_load_bytes =
                                (prev_bytes[0].load_src_bytes > 1) ? prev_bytes[0].load_src_bytes : 0;
                            write_alloca_bytes(bmap, arm_off, sel_v, sw, out_load_bytes);
                            return;
                          }
                          for (unsigned e = 0; e < num_elems; ++e) {
                            llvm::Value* lane_val = B.CreateExtractElement(sval, uint64_t{e});
                            record_if_inst(lane_val);
                            update_scalar_slice(bmap, arm_off + static_cast<int64_t>(e * elem_bytes), prev_bytes,
                                                e * elem_bytes, lane_val, elem_bytes, is_true_arm);
                          }
                          return;
                        }
                        update_scalar_slice(bmap, arm_off, prev_bytes, 0, sval, sw, is_true_arm);
                      };
                      if (t_ok) update_arm(bsp->ai_t, bsp->off_t, t_prev, true);
                      else erase_alloca_range_or_clear(bsp->ai_t, bsp->off_t, sw);
                      if (f_ok) update_arm(bsp->ai_f, bsp->off_f, f_prev, false);
                      else erase_alloca_range_or_clear(bsp->ai_f, bsp->off_f, sw);
                      continue;
                    }
                  }
                  if (emit_rewrites && bsp->num_selects > 1 && !cond_noundef) {
                    pending_store_rewrites.push_back(
                        PendingStoreRewrite{si, /*fr=*/nullptr, bsp->cond, bsp->ai_t, bsp->off_t, bsp->ai_f, bsp->off_f,
                                            /*is_same_slot=*/false, /*must_rewrite_if_forwarded=*/true});
                  }
                  erase_alloca_range_or_clear(bsp->ai_t, bsp->off_t, sw);
                  erase_alloca_range_or_clear(bsp->ai_f, bsp->off_f, sw);
                  continue;
                }
              }
            }
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            const unsigned store_bytes = (si->isVolatile() || si->isAtomic())
                                             ? 0
                                             : ir::alloca_access_bytes(si->getValueOperand()->getType(), dl, 4096);
            if (ir::collect_bounded_ptr_targets(si->getPointerOperand(), dl, tctx, targets, 0, 0, &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (store_bytes > 0) {
                  erase_alloca_range_or_clear(tai, toff, store_bytes);
                } else {
                  state[tai].clear();
                }
              }
            } else if (auto* uai = tctx.find_underlying(si->getPointerOperand())) {
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (store_bytes > 0 &&
                  ir::resolve_alloca_gep_byte_range(si->getPointerOperand(), uai, dl, store_bytes, lo, hi_excl, &bb)) {
                erase_alloca_interval(uai, lo, hi_excl);
              } else {
                state[uai].clear();
              }
            } else if (store_bytes > 0 && si->getPointerAddressSpace() == kTargetAS) {
              if (auto proven = ir::resolve_proven_as1_alloca_byte_range(si->getPointerOperand(), store_bytes, tctx, dl,
                                                                         si, &DT, &lifetime_cache)) {
                erase_alloca_interval(proven->ai, proven->lo, proven->hi_excl);
              } else {
                for (llvm::AllocaInst* eai : currently_escaped) {
                  if (esc_may_alias(si->getPointerOperand(), eai)) {
                    state[eai].clear();
                  }
                }
              }
            } else {
              // Store through an arbitrary/addrspace(1) pointer may alias any currently-escaped alloca.
              for (llvm::AllocaInst* eai : currently_escaped) {
                if (esc_may_alias(si->getPointerOperand(), eai)) {
                  state[eai].clear();
                }
              }
            }
            continue;
          }
          llvm::Value* val = si->getValueOperand();
          unsigned w = byte_width_of(val->getType());
          if (si->isVolatile() || si->isAtomic() || off < 0 || w == 0 ||
              off > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(w)) {
            state[ai].clear();
            continue;
          }
          write_alloca_bytes(state[ai], off, val, w);
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!tctx.resolve_ptr(msi->getRawDest(), dl, ai, off)) {
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
            const bool has_valid_len =
                !msi->isVolatile() && clen && clen->getValue().getActiveBits() <= 64 && clen->getZExtValue() <= 4096;
            if (ir::collect_bounded_ptr_targets(msi->getRawDest(), dl, tctx, targets, 0, 0, &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (has_valid_len) {
                  erase_alloca_range_or_clear(tai, toff, clen->getZExtValue());
                } else {
                  state[tai].clear();
                }
              }
            } else if (auto* uai = tctx.find_underlying(msi->getRawDest())) {
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (has_valid_len && clen->getZExtValue() > 0 &&
                  ir::resolve_alloca_gep_byte_range(msi->getRawDest(), uai, dl, clen->getZExtValue(), lo, hi_excl,
                                                    &bb)) {
                erase_alloca_interval(uai, lo, hi_excl);
              } else {
                state[uai].clear();
              }
            } else if (has_valid_len && clen->getZExtValue() > 0 && msi->getDestAddressSpace() == kTargetAS) {
              if (auto proven = ir::resolve_proven_as1_alloca_byte_range(msi->getRawDest(), clen->getZExtValue(), tctx,
                                                                         dl, msi, &DT, &lifetime_cache)) {
                erase_alloca_interval(proven->ai, proven->lo, proven->hi_excl);
              } else {
                for (llvm::AllocaInst* eai : currently_escaped) {
                  if (esc_may_alias(msi->getRawDest(), eai)) {
                    state[eai].clear();
                  }
                }
              }
            } else {
              for (llvm::AllocaInst* eai : currently_escaped) {
                if (esc_may_alias(msi->getRawDest(), eai)) {
                  state[eai].clear();
                }
              }
            }
            continue;
          }
          if (msi->isVolatile()) {
            state[ai].clear();
            continue;
          }
          auto* cval = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue());
          auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
          if (!cval || !clen || off < 0 || clen->getValue().getActiveBits() > 64 || clen->getZExtValue() > 4096) {
            state[ai].clear();
            continue;
          }
          uint64_t len = clen->getZExtValue();
          if (static_cast<uint64_t>(off) > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - len) {
            state[ai].clear();
            continue;
          }
          uint8_t fill = static_cast<uint8_t>(cval->getZExtValue());
          auto& bmap = state[ai];
          for (uint64_t k = 0; k < len; ++k) {
            bmap[off + static_cast<int64_t>(k)] = ByteVal{true, fill, nullptr, 0, -1};
          }
          if (bmap.size() > kMaxTrackedBytesPerAlloca) bmap.clear();
        } else if (auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(&inst)) {
          auto* clen = llvm::dyn_cast<llvm::ConstantInt>(mti->getLength());
          const bool has_valid_len =
              !mti->isVolatile() && clen && clen->getValue().getActiveBits() <= 64 && clen->getZExtValue() <= 4096;
          llvm::AllocaInst* dst_ai = nullptr;
          int64_t dst_off = 0;
          if (!tctx.resolve_ptr(mti->getRawDest(), dl, dst_ai, dst_off)) {
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            if (!mti->isVolatile() &&
                ir::collect_bounded_ptr_targets(mti->getRawDest(), dl, tctx, targets, 0, 0, &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (has_valid_len) {
                  erase_alloca_range_or_clear(tai, toff, clen->getZExtValue());
                } else {
                  state[tai].clear();
                }
              }
            } else if (auto* uai = tctx.find_underlying(mti->getRawDest())) {
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (has_valid_len && clen->getZExtValue() > 0 &&
                  ir::resolve_alloca_gep_byte_range(mti->getRawDest(), uai, dl, clen->getZExtValue(), lo, hi_excl,
                                                    &bb)) {
                erase_alloca_interval(uai, lo, hi_excl);
              } else {
                state[uai].clear();
              }
            } else if (has_valid_len && clen->getZExtValue() > 0 && mti->getDestAddressSpace() == kTargetAS) {
              if (auto proven = ir::resolve_proven_as1_alloca_byte_range(mti->getRawDest(), clen->getZExtValue(), tctx,
                                                                         dl, mti, &DT, &lifetime_cache)) {
                erase_alloca_interval(proven->ai, proven->lo, proven->hi_excl);
              } else {
                for (llvm::AllocaInst* eai : currently_escaped) {
                  if (esc_may_alias(mti->getRawDest(), eai)) {
                    state[eai].clear();
                  }
                }
              }
            } else {
              for (llvm::AllocaInst* eai : currently_escaped) {
                if (mti->isVolatile() || esc_may_alias(mti->getRawDest(), eai)) {
                  state[eai].clear();
                }
              }
            }
            continue;
          }
          if (mti->isVolatile() || !has_valid_len || dst_off < 0) {
            state[dst_ai].clear();
            continue;
          }
          const uint64_t len = clen->getZExtValue();
          if (len == 0) continue;
          if (static_cast<uint64_t>(dst_off) > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - len ||
              !ir::alloca_range_in_index_bounds(dst_ai, dst_off, len, dl)) {
            state[dst_ai].clear();
            continue;
          }
          llvm::AllocaInst* src_ai = nullptr;
          int64_t src_off = 0;
          const bool resolved_src =
              tctx.resolve_ptr(mti->getRawSource(), dl, src_ai, src_off) && src_off >= 0 &&
              static_cast<uint64_t>(src_off) <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - len &&
              mti->getDestAddressSpace() == dst_ai->getAddressSpace() &&
              mti->getSourceAddressSpace() == src_ai->getAddressSpace() &&
              ir::alloca_range_in_index_bounds(src_ai, src_off, len, dl);
          if (!resolved_src) {
            erase_alloca_range_or_clear(dst_ai, dst_off, len);
            continue;
          }
          // Snapshot source bytes first so overlapping `llvm.memmove` on `src_ai == dst_ai`
          // preserves exact copy semantics in both shift directions.
          std::vector<std::optional<ByteVal>> snap(static_cast<size_t>(len));
          if (auto sit = state.find(src_ai); sit != state.end()) {
            const auto& src_map = sit->second;
            for (uint64_t k = 0; k < len; ++k) {
              if (auto bit = src_map.find(src_off + static_cast<int64_t>(k)); bit != src_map.end()) {
                snap[static_cast<size_t>(k)] = bit->second;
              }
            }
          }
          auto& dst_map = state[dst_ai];
          for (uint64_t k = 0; k < len; ++k) {
            const int64_t dpos = dst_off + static_cast<int64_t>(k);
            if (snap[static_cast<size_t>(k)].has_value()) {
              dst_map[dpos] = *snap[static_cast<size_t>(k)];
            } else {
              dst_map.erase(dpos);
            }
          }
          if (dst_map.size() > kMaxTrackedBytesPerAlloca) dst_map.clear();
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          if (li->isAtomic()) {
            for (llvm::AllocaInst* eai : currently_escaped) {
              if (esc_may_alias(li->getPointerOperand(), eai)) {
                state[eai].clear();
              }
            }
            continue;
          }
          if (!emit_rewrites || li->isVolatile()) continue;
          unsigned w = byte_width_of(li->getType());
          if (w == 0) continue;
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!tctx.resolve_ptr(li->getPointerOperand(), dl, ai, off)) {
            if (!llvm::isa<llvm::IntegerType>(li->getType())) continue;
            auto bsp = ir::try_resolve_binary_select_ptr(li->getPointerOperand(), dl, tctx, &bb);
            if (!bsp || bsp->ai_t->getAddressSpace() != li->getPointerAddressSpace() ||
                bsp->ai_f->getAddressSpace() != li->getPointerAddressSpace()) {
              continue;
            }
            const bool cond_noundef = llvm::isGuaranteedNotToBeUndefOrPoison(bsp->cond, /*AC=*/nullptr, li, &DT);
            if (bsp->num_selects > 1 && !cond_noundef && !bsp->chain_single_use) continue;
            std::array<ByteVal, 16> t_bytes{};
            if (!ir::alloca_range_in_index_bounds(bsp->ai_t, bsp->off_t, w, dl) ||
                !read_known_bytes(state, bsp->ai_t, bsp->off_t, w, t_bytes) ||
                !bytes_safe_for_scalar_read(t_bytes, 0, w)) {
              continue;
            }
            if (bsp->ai_t == bsp->ai_f && bsp->off_t == bsp->off_f) {
              llvm::IRBuilder<> ir(li);
              llvm::Value* repl = reconstruct_int(ir, t_bytes, 0, w);
              load_replacements[li] = repl;
              li->replaceAllUsesWith(repl);
              to_erase.push_back(li);
              ++fn_forwarded;
              ++forwarded;
              continue;
            }
            if (!cond_noundef && !bsp->chain_single_use) continue;
            std::array<ByteVal, 16> f_bytes{};
            if (!ir::alloca_range_in_index_bounds(bsp->ai_f, bsp->off_f, w, dl) ||
                !read_known_bytes(state, bsp->ai_f, bsp->off_f, w, f_bytes) ||
                !bytes_safe_for_scalar_read(f_bytes, 0, w)) {
              continue;
            }
            llvm::IRBuilder<> ir(li);
            llvm::Value* val_t = reconstruct_int(ir, t_bytes, 0, w);
            llvm::Value* val_f = reconstruct_int(ir, f_bytes, 0, w);
            llvm::Value* repl = ir.CreateSelect(bsp->cond, val_t, val_f);
            load_replacements[li] = repl;
            li->replaceAllUsesWith(repl);
            to_erase.push_back(li);
            ++fn_forwarded;
            ++forwarded;
            continue;
          }
          std::array<ByteVal, 16> bytes{};
          if (!read_known_bytes(state, ai, off, w, bytes) || !bytes_safe_for_type_read(bytes, li->getType(), w)) {
            continue;
          }

          llvm::IRBuilder<> ir(li);
          llvm::Value* repl = nullptr;
          if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(li->getType())) {
            unsigned num_elems = static_cast<unsigned>(vt->getNumElements());
            unsigned elem_bytes = w / num_elems;
            repl = llvm::PoisonValue::get(vt);
            for (unsigned e = 0; e < num_elems; ++e) {
              llvm::Value* lane = reconstruct_int(ir, bytes, e * elem_bytes, elem_bytes);
              repl = ir.CreateInsertElement(repl, lane, uint64_t{e});
            }
          } else {
            repl = reconstruct_int(ir, bytes, 0, w);
          }
          load_replacements[li] = repl;
          li->replaceAllUsesWith(repl);
          to_erase.push_back(li);
          ++fn_forwarded;
          ++forwarded;
        }
      }
    };

    // Phase 1: Read-only monotonic forward dataflow fixpoint across reachable blocks (including loops).
    llvm::DenseMap<llvm::BasicBlock*, BlockByteState> in_states;
    llvm::DenseMap<llvm::BasicBlock*, BlockByteState> exit_states;
    llvm::DenseMap<std::pair<llvm::BasicBlock*, llvm::BasicBlock*>, BlockByteState> edge_states;
    llvm::DenseSet<std::pair<llvm::BasicBlock*, llvm::BasicBlock*>> specialized_edges;
    llvm::DenseMap<llvm::BasicBlock*, unsigned> visit_count;
    llvm::DenseSet<llvm::BasicBlock*> analyzed;
    std::set<std::pair<size_t, llvm::BasicBlock*>> worklist;

    auto get_pred_out_state = [&](llvm::BasicBlock* pred, llvm::BasicBlock* succ) -> const BlockByteState* {
      const std::pair<llvm::BasicBlock*, llvm::BasicBlock*> edge_key{pred, succ};
      if (specialized_edges.contains(edge_key)) {
        auto eit = edge_states.find(edge_key);
        return (eit != edge_states.end()) ? &eit->second : nullptr;
      }
      auto pit = exit_states.find(pred);
      return (pit != exit_states.end()) ? &pit->second : nullptr;
    };

    if (!rpo_blocks.empty()) {
      worklist.emplace(0, rpo_blocks[0]);
    }
    while (!worklist.empty()) {
      auto it = worklist.begin();
      llvm::BasicBlock* bbp = it->second;
      worklist.erase(it);

      const bool was_analyzed = analyzed.contains(bbp);
      const unsigned visits = ++visit_count[bbp];

      BlockByteState in_st;
      if (visits <= kMaxFixpointVisitsPerBlock) {
        llvm::SmallVector<llvm::BasicBlock*, 8> analyzed_preds;
        bool too_many_preds = false;
        for (llvm::BasicBlock* p : llvm::predecessors(bbp)) {
          if (!DT.isReachableFromEntry(p)) continue;
          if (analyzed.contains(p)) {
            if (analyzed_preds.size() >= 32) {
              too_many_preds = true;
              break;
            }
            analyzed_preds.push_back(p);
          }
        }
        if (!too_many_preds && !analyzed_preds.empty()) {
          if (const BlockByteState* p0 = get_pred_out_state(analyzed_preds[0], bbp)) {
            in_st = *p0;
            filter_strictly_dominated(in_st, bbp);
            for (size_t pi = 1; pi < analyzed_preds.size() && !in_st.empty(); ++pi) {
              const BlockByteState* pi_st = get_pred_out_state(analyzed_preds[pi], bbp);
              if (!pi_st) {
                in_st.clear();
                break;
              }
              intersect_into(in_st, *pi_st);
            }
          }
        }
      }
      if (was_analyzed) {
        if (auto oit = in_states.find(bbp); oit != in_states.end()) {
          intersect_into(in_st, oit->second);
        } else {
          in_st.clear();
        }
        if (auto oit = in_states.find(bbp);
            (oit == in_states.end() && in_st.empty()) || (oit != in_states.end() && states_equal(in_st, oit->second))) {
          continue;
        }
      }
      if (in_st.empty()) in_states.erase(bbp);
      else in_states[bbp] = in_st;

      llvm::BranchInst* spec_br = should_specialize_block_edges(bbp);
      BlockByteState base_in;
      if (spec_br) {
        base_in = in_st;
      }

      BlockByteState out_st = std::move(in_st);
      run_block(*bbp, out_st, /*emit_rewrites=*/false);
      normalize_state(out_st);
      if (was_analyzed) {
        if (auto oit = exit_states.find(bbp); oit != exit_states.end()) {
          intersect_into(out_st, oit->second);
        } else {
          out_st.clear();
        }
      }

      bool exit_changed = !was_analyzed;
      if (was_analyzed) {
        auto oit = exit_states.find(bbp);
        exit_changed = (oit == exit_states.end()) ? !out_st.empty() : !states_equal(out_st, oit->second);
      }
      if (out_st.empty()) exit_states.erase(bbp);
      else exit_states[bbp] = std::move(out_st);
      analyzed.insert(bbp);

      if (spec_br) {
        for (unsigned succ_idx = 0; succ_idx < 2; ++succ_idx) {
          llvm::BasicBlock* succ = spec_br->getSuccessor(succ_idx);
          const std::pair<llvm::BasicBlock*, llvm::BasicBlock*> edge_key{bbp, succ};
          BlockByteState est = base_in;
          run_block(*bbp, est, /*emit_rewrites=*/false, AssumedCond{spec_br->getCondition(), succ_idx == 0});
          normalize_state(est);
          const bool had_edge = specialized_edges.contains(edge_key);
          auto old_eit = edge_states.find(edge_key);
          if (was_analyzed && had_edge) {
            if (old_eit != edge_states.end()) {
              intersect_into(est, old_eit->second);
            } else {
              est.clear();
            }
          }
          bool edge_changed = !was_analyzed || !had_edge;
          if (was_analyzed && had_edge) {
            edge_changed = (old_eit == edge_states.end()) ? !est.empty() : !states_equal(est, old_eit->second);
          }
          specialized_edges.insert(edge_key);
          if (est.empty()) edge_states.erase(edge_key);
          else edge_states[edge_key] = std::move(est);
          if (edge_changed) {
            if (auto rit = rpo_idx.find(succ); rit != rpo_idx.end()) {
              worklist.emplace(rit->second, succ);
            }
          }
        }
      } else if (exit_changed) {
        for (llvm::BasicBlock* succ : llvm::successors(bbp)) {
          if (auto rit = rpo_idx.find(succ); rit != rpo_idx.end()) {
            worklist.emplace(rit->second, succ);
          }
        }
      }
    }

    // Phase 2: Single rewrite pass over all reachable blocks using converged entry states.
    for (llvm::BasicBlock* bbp : rpo_blocks) {
      BlockByteState state;
      if (auto iit = in_states.find(bbp); iit != in_states.end()) {
        state = iit->second;
        remap_state_replacements(state);
      }
      run_block(*bbp, state, /*emit_rewrites=*/true);
    }

    // Function-wide cleanup after all Phase 2 blocks finish so no live `in_states` entry
    // or cross-block `speculative_inst` ever dangles during rewriting.
    for (llvm::LoadInst* li : to_erase)
      li->eraseFromParent();
    for (auto it = speculative_insts.rbegin(); it != speculative_insts.rend(); ++it) {
      if ((*it)->use_empty()) {
        (*it)->eraseFromParent();
      }
    }
    llvm::Type* i8_ty = llvm::Type::getInt8Ty(ctx);
    for (const PendingStoreRewrite& psr : pending_store_rewrites) {
      if (psr.is_same_slot) {
        if (fn_forwarded > 0) {
          llvm::IRBuilder<> B(psr.si);
          const unsigned idx_bits = dl.getIndexTypeSizeInBits(psr.ai_t->getType());
          llvm::Value* exact_ptr = B.CreateGEP(
              i8_ty, psr.ai_t,
              llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_bits), static_cast<uint64_t>(psr.off_t)));
          psr.si->setOperand(1, exact_ptr);
        }
        continue;
      }
      const bool need_rewrite = (psr.fr && !psr.fr->use_empty()) || (psr.must_rewrite_if_forwarded && fn_forwarded > 0);
      if (need_rewrite) {
        llvm::IRBuilder<> B(psr.si);
        llvm::FreezeInst* fr = psr.fr ? psr.fr : llvm::cast<llvm::FreezeInst>(B.CreateFreeze(psr.cond));
        const unsigned idx_t_bits = dl.getIndexTypeSizeInBits(psr.ai_t->getType());
        const unsigned idx_f_bits = dl.getIndexTypeSizeInBits(psr.ai_f->getType());
        llvm::Value* gep_t = B.CreateGEP(
            i8_ty, psr.ai_t,
            llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_t_bits), static_cast<uint64_t>(psr.off_t)));
        llvm::Value* gep_f = B.CreateGEP(
            i8_ty, psr.ai_f,
            llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, idx_f_bits), static_cast<uint64_t>(psr.off_f)));
        llvm::Value* sel_ptr = B.CreateSelect(fr, gep_t, gep_f);
        psr.si->setOperand(1, sel_ptr);
      } else if (psr.fr) {
        psr.fr->eraseFromParent();
      }
    }
  }
  forwarded += forward_same_base_as1_loads(mod);
  return forwarded;
}

}  // namespace karyo::passes
