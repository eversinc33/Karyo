#include "fold_luts_internal.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/lut_synth.hpp>
#include <karyo/overlay.hpp>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace karyo::passes::fold_luts_detail {

using lut::low_mask;

/// Computes backward demanded-bit masks `(dem_hi, dem_lo)` for `fshl(hi, lo, s)` / `fshr(hi, lo, s)`.
std::pair<uint64_t, uint64_t> fsh_demanded_bits(bool is_fshl, unsigned bw, unsigned s, uint64_t out_dem) {
  const uint64_t full = low_mask(bw);
  const uint64_t dem = out_dem & full;
  if (s == 0) {
    return is_fshl ? std::pair{dem, uint64_t{0}} : std::pair{uint64_t{0}, dem};
  }
  if (is_fshl) {
    return {(dem >> s) & full, ((dem & low_mask(s)) << (bw - s)) & full};
  }
  return {(dem >> (bw - s)) & low_mask(s), (dem << s) & full};
}

/// Compositional multi-load LUT cone analyzer.
/// Walks backward from `root_inst` (a constant-overlay `addrspace(1)` `LoadInst` or an `ICmpInst`
/// consuming one) through pure integer ops, `inttoptr`/`gep` address arithmetic, and inner
/// non-volatile constant-overlay `addrspace(1)` `LoadInst`s down to 0..4 bounded leaf inputs
/// (deduplicating repeated slices of the same SSA value), then evaluates the DAG over the full
/// Cartesian product using `karyo::ir`'s shared semantics and `OverlayMap`.
std::optional<LutTable> analyze_lut_cone(
    llvm::Instruction* root_inst, Arch arch, const OverlayMap& overlay, const ir::TargetWriteSummary& target_writes,
    llvm::ArrayRef<ir::TargetWriteSummary::ConstWrite> const_overlay_writes, const llvm::DataLayout& dl,
    const llvm::DominatorTree& dt, BitOriginTracker& tracker, FreezeCache& frozen_cache,
    llvm::DenseMap<const llvm::Value*, CachedFiniteTarget>& finite_target_cache, uint32_t rewrite_epoch,
    uint32_t max_combos, CutMode cut_mode, bool expand_hi_slices, bool* out_took_unfolded_load_cut,
    bool* out_took_multivar_cut, bool* out_took_hi_slice_cut,
    const llvm::DenseMap<const llvm::LoadInst*, LutTable>* unfolded_tables, bool trust_const) {
  constexpr unsigned kMaxConeDepth = 48;
  constexpr size_t kMaxConeNodes = 160;
  constexpr unsigned kMaxInnerLoads = 10;
  constexpr unsigned kMaxLeafBits = 16;

  unsigned out_bits = 0;
  const bool root_is_load = llvm::isa_and_nonnull<llvm::LoadInst>(root_inst);
  if (auto* root_li = llvm::dyn_cast_or_null<llvm::LoadInst>(root_inst)) {
    if (root_li->isVolatile() || root_li->isAtomic() || root_li->getPointerAddressSpace() != kTargetAS) {
      return std::nullopt;
    }
    auto* root_ty = llvm::dyn_cast<llvm::IntegerType>(root_li->getType());
    if (!root_ty) return std::nullopt;
    out_bits = root_ty->getBitWidth();
    if (out_bits != 8 && out_bits != 16 && out_bits != 32 && out_bits != 64) return std::nullopt;
    if (!trust_const && target_writes.has_preceding_unknown_write(root_li, /*for_const_overlay=*/true)) {
      return std::nullopt;
    }
  } else if (auto* root_ic = llvm::dyn_cast_or_null<llvm::ICmpInst>(root_inst)) {
    if (!root_ic->getType()->isIntegerTy(1) || !root_ic->getOperand(0)->getType()->isIntegerTy()) {
      return std::nullopt;
    }
    const unsigned op_bw = root_ic->getOperand(0)->getType()->getIntegerBitWidth();
    if (op_bw == 0 || op_bw > 64) return std::nullopt;
    out_bits = 1;
  } else {
    return std::nullopt;
  }

  const unsigned ptr_bits = dl.getPointerSizeInBits(kTargetAS);
  const unsigned ptr_idx_bits = dl.getIndexSizeInBits(kTargetAS);
  if (ptr_bits == 0 || ptr_bits > 64 || ptr_idx_bits == 0 || ptr_idx_bits > 64) return std::nullopt;
  const uint64_t addr_max = (arch == Arch::X86) ? ir::low_mask_u64(32) : std::numeric_limits<uint64_t>::max();

  auto is_eligible_load = [&](const llvm::LoadInst* li) -> bool {
    if (!li || li->isVolatile() || li->isAtomic() || li->getPointerAddressSpace() != kTargetAS) return false;
    auto* ity = llvm::dyn_cast<llvm::IntegerType>(li->getType());
    if (!ity) return false;
    const unsigned bw = ity->getBitWidth();
    if (bw != 8 && bw != 16 && bw != 32 && bw != 64) return false;
    if (!trust_const && target_writes.has_preceding_unknown_write(li, /*for_const_overlay=*/true)) return false;
    return li == root_inst || dominates_inst(li, root_inst, dt);
  };

  llvm::DenseMap<const llvm::Value*, bool> inner_load_memo;
  auto has_reachable_inner_load = [&](auto&& self, const llvm::Value* v, unsigned depth) -> bool {
    if (!v || depth > 32) return false;
    if (auto it = inner_load_memo.find(v); it != inner_load_memo.end()) return it->second;
    if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
      const bool ok = (li != root_inst) && is_eligible_load(li) &&
                      !ir::extract_const_target_va(li->getPointerOperand(), dl, arch).has_value();
      inner_load_memo[v] = ok;
      return ok;
    }
    if (llvm::isa<llvm::Constant>(v) || llvm::isa<llvm::Argument>(v) || llvm::isa<llvm::PHINode>(v)) {
      inner_load_memo[v] = false;
      return false;
    }
    inner_load_memo[v] = false;  // break cycles pessimistically
    bool found = false;
    if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      found = self(self, fr->getOperand(0), depth + 1);
    } else if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      found = self(self, bo->getOperand(0), depth + 1) || self(self, bo->getOperand(1), depth + 1);
    } else if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      found = self(self, ci->getOperand(0), depth + 1);
    } else if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      found = self(self, ic->getOperand(0), depth + 1) || self(self, ic->getOperand(1), depth + 1);
    } else if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      found = self(self, sel->getCondition(), depth + 1) || self(self, sel->getTrueValue(), depth + 1) ||
              self(self, sel->getFalseValue(), depth + 1);
    } else if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      const auto iid = ii->getIntrinsicID();
      if (iid == llvm::Intrinsic::fshl || iid == llvm::Intrinsic::fshr) {
        found = self(self, ii->getArgOperand(0), depth + 1) || self(self, ii->getArgOperand(1), depth + 1) ||
                self(self, ii->getArgOperand(2), depth + 1);
      }
    } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
      for (unsigned i = 1; i < gep->getNumOperands() && !found; ++i) {
        found = self(self, gep->getOperand(i), depth + 1);
      }
    }
    inner_load_memo[v] = found;
    return found;
  };

  enum class ConeKind : uint8_t {
    Const,
    SliceLeaf,
    RangeLeaf,
    BinOp,
    Cast,
    ICmp,
    Select,
    ScalarIntrinsic,
    GepDyn,
    Load,
  };

  struct SliceRun {
    unsigned leaf_idx = 0;
    unsigned src_lo = 0;
    unsigned width = 0;
    unsigned shift_in_val = 0;
    uint64_t inv_mask = 0;
  };

  struct ConeNode {
    ConeKind kind = ConeKind::Const;
    const llvm::Value* val = nullptr;
    unsigned bw = 0;
    unsigned src_bw = 0;
    unsigned opc = 0;
    uint8_t eval_flags = 0;
    llvm::CmpInst::Predicate icmp_pred = llvm::CmpInst::BAD_ICMP_PREDICATE;
    bool is_fshl = false;
    uint64_t const_u64 = 0;
    int child[3] = {-1, -1, -1};
    unsigned leaf_idx = 0;
    uint64_t const_bits = 0;
    llvm::SmallVector<SliceRun, 2> slice_runs;
    VA gep_base = 0;
    uint64_t gep_stride = 0;
    uint32_t cw_begin = 0;
    uint32_t cw_end = 0;
  };

  using NodeKey = std::pair<const llvm::Value*, uint64_t>;
  llvm::SmallVector<ConeNode, 64> nodes;
  llvm::SmallVector<LutInput, lut::kMaxLutInputs> leaves;
  llvm::DenseMap<NodeKey, int> val_to_node;
  llvm::SmallVector<NodeKey, 64> inserted_keys;
  llvm::SmallPtrSet<const llvm::Value*, 32> visiting;
  unsigned inner_loads = 0;

  struct Checkpoint {
    size_t nodes_sz;
    llvm::SmallVector<LutInput, lut::kMaxLutInputs> leaves_snap;
    size_t keys_sz;
    unsigned inner_loads;
  };
  auto save = [&]() -> Checkpoint { return {nodes.size(), leaves, inserted_keys.size(), inner_loads}; };
  auto restore = [&](const Checkpoint& cp) {
    nodes.resize(cp.nodes_sz);
    leaves = cp.leaves_snap;
    while (inserted_keys.size() > cp.keys_sz) {
      val_to_node.erase(inserted_keys.back());
      inserted_keys.pop_back();
    }
    inner_loads = cp.inner_loads;
  };

  auto add_node = [&](const llvm::Value* key, uint64_t dem_key, ConeNode n) -> int {
    if (nodes.size() >= kMaxConeNodes) return -1;
    const int idx = static_cast<int>(nodes.size());
    nodes.push_back(std::move(n));
    if (key) {
      const NodeKey nk{key, dem_key};
      auto [it, ins] = val_to_node.try_emplace(nk, idx);
      if (ins) inserted_keys.push_back(nk);
    }
    return idx;
  };

  auto register_slice_leaf = [&](const llvm::Value* base, unsigned src_lo, unsigned width) -> int {
    const unsigned b_hi = src_lo + width;
    int merge_idx = -1;
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != base) continue;
      if (leaves[i].is_full_slice && leaves[i].src_lo == src_lo && leaves[i].width == width) {
        return static_cast<int>(i);
      }
      // Reject mixing bit-slice and non-slice range leaves on the same SSA value.
      if (!leaves[i].is_full_slice) return -1;
      const unsigned a_lo = leaves[i].src_lo;
      const unsigned a_hi = a_lo + leaves[i].width;
      const unsigned u_lo = std::min(a_lo, src_lo);
      const unsigned u_hi = std::max(a_hi, b_hi);
      const unsigned u_w = u_hi - u_lo;
      const bool overlaps = (a_lo < b_hi && src_lo < a_hi);
      // Merge overlapping slices (or pack disjoint slices of the same base within 8 bits only
      // when the input cap would otherwise overflow) into one enclosing slice leaf.
      if (overlaps || (leaves.size() >= lut::kMaxLutInputs && u_w <= 8)) {
        if (u_w > kMaxLeafBits || merge_idx >= 0) return -1;
        merge_idx = static_cast<int>(i);
      }
    }
    if (merge_idx >= 0) {
      LutInput& li = leaves[static_cast<size_t>(merge_idx)];
      const unsigned u_lo = std::min(li.src_lo, src_lo);
      const unsigned u_hi = std::max(li.src_lo + li.width, b_hi);
      const unsigned u_w = u_hi - u_lo;
      // Verify the widened hull does not collide with any other slice leaf on `base`.
      for (size_t i = 0; i < leaves.size(); ++i) {
        if (static_cast<int>(i) == merge_idx || leaves[i].val != base) continue;
        const unsigned o_lo = leaves[i].src_lo;
        const unsigned o_hi = o_lo + leaves[i].width;
        if (o_lo < u_hi && u_lo < o_hi) return -1;
      }
      li.src_lo = u_lo;
      li.width = u_w;
      li.max_val = (uint64_t{1} << u_w) - 1u;
      return merge_idx;
    }
    if (leaves.size() >= lut::kMaxLutInputs) return -1;
    LutInput in;
    in.val = const_cast<llvm::Value*>(base);
    in.src_lo = src_lo;
    in.width = width;
    in.min_val = 0;
    in.max_val = (uint64_t{1} << width) - 1u;
    in.is_full_slice = true;
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(in);
    return idx;
  };

  auto register_bounded_slice_leaf = [&](const llvm::Value* base, unsigned src_lo, unsigned width, uint64_t lo,
                                         uint64_t hi) -> int {
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != base) continue;
      if (!leaves[i].is_full_slice && leaves[i].sparse_vals.empty() && leaves[i].src_lo == src_lo &&
          leaves[i].width == width && leaves[i].min_val == lo && leaves[i].max_val == hi) {
        return static_cast<int>(i);
      }
      return -1;
    }
    if (leaves.size() >= lut::kMaxLutInputs) return -1;
    LutInput in;
    in.val = const_cast<llvm::Value*>(base);
    in.src_lo = src_lo;
    in.width = width;
    in.min_val = lo;
    in.max_val = hi;
    in.is_full_slice = false;
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(in);
    return idx;
  };

  auto register_sparse_slice_leaf = [&](const llvm::Value* base, unsigned src_lo, unsigned width,
                                        std::vector<uint64_t> svals) -> int {
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != base) continue;
      if (!leaves[i].is_full_slice && leaves[i].src_lo == src_lo && leaves[i].width == width &&
          leaves[i].sparse_vals == svals) {
        return static_cast<int>(i);
      }
      return -1;
    }
    if (leaves.size() >= lut::kMaxLutInputs || svals.size() < 2) return -1;
    LutInput in;
    in.val = const_cast<llvm::Value*>(base);
    in.src_lo = src_lo;
    in.width = width;
    in.min_val = svals.front();
    in.max_val = svals.back();
    in.is_full_slice = false;
    in.sparse_vals = std::move(svals);
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(std::move(in));
    return idx;
  };

  auto register_range_leaf = [&](llvm::Value* v, uint64_t lo, uint64_t hi) -> int {
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i].val != v) continue;
      if (!leaves[i].is_full_slice && leaves[i].sparse_vals.empty() && leaves[i].min_val == lo &&
          leaves[i].max_val == hi) {
        return static_cast<int>(i);
      }
      return -1;
    }
    if (leaves.size() >= lut::kMaxLutInputs) return -1;
    LutInput in;
    in.val = v;
    in.src_lo = 0;
    in.width = v->getType()->getIntegerBitWidth();
    in.min_val = lo;
    in.max_val = hi;
    in.is_full_slice = (lo == 0 && hi == low_mask(in.width));
    const int idx = static_cast<int>(leaves.size());
    leaves.push_back(in);
    return idx;
  };

  auto register_sparse_leaf = [&](llvm::Value* v, std::vector<uint64_t> svals) -> int {
    return register_sparse_slice_leaf(v, 0, v->getType()->getIntegerBitWidth(), std::move(svals));
  };

  auto visit_ptr = [&](auto&& self_ptr, auto&& self_int, llvm::Value* ptr, unsigned depth) -> int {
    if (!ptr || depth > kMaxConeDepth) return -1;
    if (auto cva = ir::extract_const_target_va(ptr, dl, arch)) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.bw = ptr_bits;
      n.const_u64 = *cva & ir::low_mask_u64(ptr_bits);
      return add_node(nullptr, 0, std::move(n));
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(ptr)) {
      const int cc = self_int(self_int, sel->getCondition(), depth + 1, 1);
      const int ct = (cc >= 0) ? self_ptr(self_ptr, self_int, sel->getTrueValue(), depth + 1) : -1;
      const int cf = (ct >= 0) ? self_ptr(self_ptr, self_int, sel->getFalseValue(), depth + 1) : -1;
      if (cc >= 0 && ct >= 0 && cf >= 0) {
        ConeNode n;
        n.kind = ConeKind::Select;
        n.val = sel;
        n.bw = ptr_bits;
        n.child[0] = cc;
        n.child[1] = ct;
        n.child[2] = cf;
        return add_node(nullptr, 0, std::move(n));
      }
      return -1;
    }
    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr)) {
      if (gep->getPointerAddressSpace() != kTargetAS) return -1;
      auto base_va = ir::extract_const_target_va(gep->getPointerOperand(), dl, arch);
      if (!base_va) return -1;
      llvm::Type* cur_ty = gep->getSourceElementType();
      uint64_t const_off = 0;
      llvm::Value* dyn_idx = nullptr;
      uint64_t dyn_stride = 0;
      for (unsigned i = 1; i < gep->getNumOperands(); ++i) {
        llvm::Value* op = gep->getOperand(i);
        uint64_t elem_sz = 0;
        if (i == 1) {
          if (!cur_ty->isSized() || cur_ty->isScalableTy()) return -1;
          elem_sz = dl.getTypeAllocSize(cur_ty).getFixedValue();
        } else if (auto* arr_ty = llvm::dyn_cast<llvm::ArrayType>(cur_ty)) {
          cur_ty = arr_ty->getElementType();
          if (!cur_ty->isSized() || cur_ty->isScalableTy()) return -1;
          elem_sz = dl.getTypeAllocSize(cur_ty).getFixedValue();
        } else if (auto* st_ty = llvm::dyn_cast<llvm::StructType>(cur_ty)) {
          if (st_ty->isOpaque() || !st_ty->isSized()) return -1;
          auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op);
          if (!ci || ci->getValue().getActiveBits() > 32) return -1;
          const unsigned fidx = static_cast<unsigned>(ci->getZExtValue());
          if (fidx >= st_ty->getNumElements()) return -1;
          const_off += dl.getStructLayout(st_ty)->getElementOffset(fidx);
          cur_ty = st_ty->getElementType(fidx);
          continue;
        } else {
          return -1;
        }
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op)) {
          if (ci->getValue().getSignificantBits() > 64) return -1;
          const_off += static_cast<uint64_t>(ci->getSExtValue()) * elem_sz;
        } else {
          if (dyn_idx || elem_sz == 0) return -1;
          dyn_idx = op;
          dyn_stride = elem_sz;
        }
      }
      if (!dyn_idx || !dyn_idx->getType()->isIntegerTy()) return -1;
      const unsigned idx_bw = dyn_idx->getType()->getIntegerBitWidth();
      if (idx_bw == 0 || idx_bw > ptr_idx_bits) return -1;
      const int idx_n = self_int(self_int, dyn_idx, depth + 1, low_mask(idx_bw));
      if (idx_n < 0) return -1;
      ConeNode n;
      n.kind = ConeKind::GepDyn;
      n.val = gep;
      n.bw = ptr_bits;
      n.child[0] = idx_n;
      n.gep_base = ir::mask_va(*base_va + const_off, arch);
      n.gep_stride = dyn_stride;
      return add_node(nullptr, 0, std::move(n));
    }
    llvm::Value* int_addr = ir::unwrap_inttoptr_operand(ptr);
    if (!int_addr || !int_addr->getType()->isIntegerTy(ptr_bits)) return -1;
    return self_int(self_int, int_addr, depth + 1, low_mask(ptr_bits));
  };

  auto visit_int = [&](auto&& self, llvm::Value* v, unsigned depth, uint64_t demanded) -> int {
    if (!v || depth > kMaxConeDepth || nodes.size() >= kMaxConeNodes) return -1;
    if (!v->getType()->isIntegerTy()) return -1;
    const unsigned bw = v->getType()->getIntegerBitWidth();
    if (bw == 0 || bw > 64) return -1;
    const uint64_t full_mask = low_mask(bw);
    const uint64_t dem = demanded & full_mask;
    if (auto it = val_to_node.find({v, dem}); it != val_to_node.end()) return it->second;
    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) return -1;

    if (dem == 0 && v != root_inst) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.val = v;
      n.bw = bw;
      n.const_u64 = 0;
      return add_node(v, dem, std::move(n));
    }

    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.val = v;
      n.bw = bw;
      n.const_u64 = ci->getZExtValue() & full_mask;
      return add_node(v, dem, std::move(n));
    }

    if (!visiting.insert(v).second) return -1;
    struct VisitPop {
      llvm::SmallPtrSet<const llvm::Value*, 32>& s;
      const llvm::Value* k;
      ~VisitPop() { s.erase(k); }
    } pop{visiting, v};

    const bool cut_unfolded_loads = (cut_mode == CutMode::Shallow);
    const bool cut_multivar = (cut_mode != CutMode::Deep);

    if (auto* fr = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      if (is_known_defined(fr->getOperand(0), frozen_cache.known_defined) ||
          is_canonical_entry_arg_freeze(fr, &frozen_cache)) {
        return self(self, fr->getOperand(0), depth + 1, dem);
      }
      // A constant-overlay `addrspace(1)` `LoadInst` always yields concrete defined bytes once
      // verified against `OverlayMap`, so `freeze(load)` is semantically identical to `load`.
      if (auto* fli = llvm::dyn_cast<llvm::LoadInst>(fr->getOperand(0));
          fli && is_eligible_load(fli) && inner_loads < kMaxInnerLoads &&
          !ir::extract_const_target_va(fli->getPointerOperand(), dl, arch).has_value()) {
        if (cut_unfolded_loads && unfolded_tables && unfolded_tables->contains(fli)) {
          if (out_took_unfolded_load_cut) *out_took_unfolded_load_cut = true;
        } else {
          const Checkpoint cp = save();
          ++inner_loads;
          const int ptr_n = visit_ptr(visit_ptr, self, fli->getPointerOperand(), depth + 1);
          if (ptr_n >= 0) {
            ConeNode n;
            n.kind = ConeKind::Load;
            n.val = fli;
            n.bw = bw;
            n.child[0] = ptr_n;
            const int id = add_node(v, dem, std::move(n));
            if (id >= 0) return id;
          }
          restore(cp);
        }
      }
    }

    // Inner constant-overlay `addrspace(1)` LoadInst (or `root_inst` itself).
    if (auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
      if (li != root_inst && cut_unfolded_loads && unfolded_tables && unfolded_tables->contains(li)) {
        if (out_took_unfolded_load_cut) *out_took_unfolded_load_cut = true;
      } else if (li == root_inst || (is_eligible_load(li) && inner_loads < kMaxInnerLoads &&
                                     !ir::extract_const_target_va(li->getPointerOperand(), dl, arch).has_value())) {
        const Checkpoint cp = save();
        if (li != root_inst) ++inner_loads;
        const int ptr_n = visit_ptr(visit_ptr, self, li->getPointerOperand(), depth + 1);
        if (ptr_n >= 0) {
          ConeNode n;
          n.kind = ConeKind::Load;
          n.val = li;
          n.bw = bw;
          n.child[0] = ptr_n;
          const int id = add_node(v, dem, std::move(n));
          if (id >= 0) return id;
        }
        restore(cp);
      }
      // Fall through: an `i8` non-LUT runtime load can still be a bounded leaf below.
    }

    // Check if the demanded bits of `v` decompose cleanly via `BitOriginTracker` into constant bits
    // plus 1..4 bounded bit-slice runs (e.g. a single nibble slice or `fshl(nibble | 16, wide, 4)`
    // or an unmasked shift like `lshr %x, 8` whose outer mask only demands its low 4 bits).
    struct RawSliceRun {
      const llvm::Value* base = nullptr;
      unsigned src_lo = 0;
      unsigned width = 0;
      unsigned shift_in_v = 0;
      uint64_t inv_mask = 0;
    };
    struct SliceDecomp {
      bool is_const = false;
      bool is_valid = false;
      uint64_t const_bits = 0;
      llvm::SmallVector<RawSliceRun, 2> runs;
    };
    SliceDecomp sd;
    if (v != root_inst) {
      const BitVector64& bv = tracker.of(v);
      uint64_t cbits = 0;
      bool ok = true;
      for (unsigned pos = 0; pos < bw;) {
        if (((dem >> pos) & 1u) == 0) {
          ++pos;
          continue;
        }
        if (bv[pos].is_const()) {
          if (bv[pos].bit_idx != 0) cbits |= (uint64_t{1} << pos);
          ++pos;
          continue;
        }
        const llvm::Value* base = bv[pos].base;
        if (!base || llvm::isa<llvm::UndefValue>(base) || llvm::isa<llvm::PoisonValue>(base) ||
            !base->getType()->isIntegerTy() || base->getType()->getIntegerBitWidth() > 64 ||
            !dominates_inst(base, root_inst, dt)) {
          ok = false;
          break;
        }
        const unsigned slo = bv[pos].bit_idx;
        unsigned w = 1;
        uint64_t imask = bv[pos].inverted ? uint64_t{1} : uint64_t{0};
        while (pos + w < bw && ((dem >> (pos + w)) & 1u) != 0 && bv[pos + w].base == base &&
               bv[pos + w].bit_idx == slo + w) {
          if (bv[pos + w].inverted && w < 64) imask |= (uint64_t{1} << w);
          ++w;
        }
        if (w > kMaxLeafBits || sd.runs.size() >= 4) {
          ok = false;
          break;
        }
        sd.runs.push_back(RawSliceRun{base, slo, w, pos, imask});
        pos += w;
      }
      if (ok && sd.runs.empty()) {
        sd.is_const = true;
        sd.const_bits = cbits;
      } else if (ok && !sd.runs.empty()) {
        sd.is_valid = true;
        sd.const_bits = cbits;
      }
    }

    if (sd.is_const) {
      ConeNode n;
      n.kind = ConeKind::Const;
      n.val = v;
      n.bw = bw;
      n.const_u64 = sd.const_bits & full_mask;
      return add_node(v, dem, std::move(n));
    }

    // Determine whether `r.base` is a walkable expression whose full value was carried into `v`
    // (walk through so correlated inputs deduplicate), vs. a genuine leaf boundary (`i1` predicate,
    // shifted high carry/borrow or multi-operand arithmetic/bitwise cut when `cut_multivar` is
    // active, or opaque non-arithmetic value).
    // Check inner-load reachability on `r.base` (not `v`), since `BitOriginTracker` already proved
    // all demanded bits of `v` depend exclusively on `r.base`.
    auto should_stop_at_slice = [&]() -> bool {
      if (!sd.is_valid || sd.runs.size() != 1) return false;
      const RawSliceRun& r = sd.runs[0];
      const llvm::LoadInst* base_load = llvm::dyn_cast<llvm::LoadInst>(r.base);
      if (!base_load) {
        if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(r.base)) {
          base_load = llvm::dyn_cast<llvm::LoadInst>(fr->getOperand(0));
        }
      }
      if (cut_unfolded_loads && unfolded_tables && base_load && unfolded_tables->contains(base_load)) {
        if (out_took_unfolded_load_cut) *out_took_unfolded_load_cut = true;
        return true;
      }
      if (has_reachable_inner_load(has_reachable_inner_load, r.base, 0)) return false;
      if (llvm::isa<llvm::PHINode>(r.base)) return false;
      if (llvm::isa<llvm::SelectInst>(r.base)) {
        return r.base->getType()->isIntegerTy(1);
      }
      if (llvm::isa<llvm::ICmpInst>(r.base)) return true;
      auto base_active_bits = [&]() -> unsigned {
        const BitVector64& base_bv = tracker.of(r.base);
        const unsigned base_w = std::min(64u, r.base->getType()->getIntegerBitWidth());
        unsigned active = 0;
        for (unsigned i = 0; i < base_w; ++i) {
          if (!base_bv[i].is_const() || base_bv[i].bit_idx != 0) active = i + 1;
        }
        return active;
      };
      if (const auto* rbo = llvm::dyn_cast<llvm::BinaryOperator>(r.base)) {
        const unsigned ropc = rbo->getOpcode();
        const bool is_multivar =
            !llvm::isa<llvm::Constant>(rbo->getOperand(0)) && !llvm::isa<llvm::Constant>(rbo->getOperand(1));
        if (ropc == llvm::Instruction::And || ropc == llvm::Instruction::Or || ropc == llvm::Instruction::Xor) {
          if (r.base->getType()->isIntegerTy(1)) return true;
          if (cut_multivar && is_multivar && r.width <= 8) {
            if (out_took_multivar_cut) *out_took_multivar_cut = true;
            return true;
          }
          return false;
        }
        if (ropc == llvm::Instruction::Add || ropc == llvm::Instruction::Sub || ropc == llvm::Instruction::Mul) {
          if (r.src_lo > 0) {
            if (!expand_hi_slices) {
              if (out_took_hi_slice_cut) *out_took_hi_slice_cut = true;
              return true;
            }
            return false;
          }
          if (cut_multivar && r.width <= 8 &&
              (is_multivar ||
               ((ropc == llvm::Instruction::Add || ropc == llvm::Instruction::Sub) && r.width < base_active_bits()))) {
            if (out_took_multivar_cut) *out_took_multivar_cut = true;
            return true;
          }
          return false;
        }
      }
      if (!llvm::isa<llvm::BinaryOperator>(r.base)) return true;
      if (r.base == v) return false;
      return r.src_lo > 0 || r.width < base_active_bits();
    };

    auto try_emit_slice_decomp = [&]() -> int {
      if (!sd.is_valid) return -1;
      const Checkpoint scp = save();
      ConeNode n;
      n.kind = ConeKind::SliceLeaf;
      n.val = v;
      n.bw = bw;
      n.const_bits = sd.const_bits;
      for (const RawSliceRun& r : sd.runs) {
        int lidx = -1;
        // If `r.base` (or `freeze(load)`) is an already-evaluated unfolded LUT load in this round,
        // tighten this slice leaf directly to its exact reachable value set instead of widening to
        // bit-level `known_zero/known_one` masks.
        const llvm::LoadInst* base_load = llvm::dyn_cast<llvm::LoadInst>(r.base);
        if (!base_load) {
          if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(r.base)) {
            base_load = llvm::dyn_cast<llvm::LoadInst>(fr->getOperand(0));
          }
        }
        if (unfolded_tables && base_load && r.src_lo < 64) {
          if (auto uit = unfolded_tables->find(base_load);
              uit != unfolded_tables->end() && !uit->second.values.empty()) {
            const uint64_t rmask = low_mask(r.width);
            std::vector<uint64_t> svals;
            svals.reserve(uit->second.values.size());
            for (uint64_t pv : uit->second.values) {
              svals.push_back((pv >> r.src_lo) & rmask);
            }
            std::sort(svals.begin(), svals.end());
            svals.erase(std::unique(svals.begin(), svals.end()), svals.end());
            if (svals.size() == 1) {
              n.const_bits |= ((svals[0] ^ r.inv_mask) << r.shift_in_v);
              continue;
            }
            const uint64_t full_span = (r.width < 64) ? (uint64_t{1} << r.width) : 0;
            if (full_span == 0 || svals.size() < full_span) {
              if (svals.back() - svals.front() + 1u == svals.size()) {
                lidx = register_bounded_slice_leaf(r.base, r.src_lo, r.width, svals.front(), svals.back());
              } else if (svals.size() <= 16) {
                lidx = register_sparse_slice_leaf(r.base, r.src_lo, r.width, std::move(svals));
              }
            }
          }
        }
        // If `r.base` has a provably tighter unsigned range `[lo, hi]` with no active bits above
        // `r.src_lo + r.width`, narrow the slice leaf to `[lo >> src_lo, hi >> src_lo]` so
        // unreachable out-of-range states are excluded from the table.
        if (lidx < 0 && r.src_lo + r.width < 64 && llvm::isa<llvm::Instruction>(r.base) &&
            !llvm::isa<llvm::FreezeInst>(r.base)) {
          const llvm::ConstantRange cr =
              ir::compute_value_range_native(const_cast<llvm::Value*>(r.base), dl, 10, nullptr, root_inst->getParent());
          if (!cr.isEmptySet() && !cr.isFullSet() && !cr.isWrappedSet()) {
            const uint64_t lo = cr.getUnsignedMin().getZExtValue();
            const uint64_t hi = cr.getUnsignedMax().getZExtValue();
            if (hi <= low_mask(r.src_lo + r.width)) {
              const uint64_t s_lo = lo >> r.src_lo;
              const uint64_t s_hi = hi >> r.src_lo;
              if (s_lo == s_hi) {
                n.const_bits |= ((s_lo ^ r.inv_mask) << r.shift_in_v);
                continue;
              }
              if (s_lo > 0 || s_hi < low_mask(r.width)) {
                lidx = register_bounded_slice_leaf(r.base, r.src_lo, r.width, s_lo, s_hi);
              }
            }
          }
        }
        if (lidx < 0) {
          lidx = register_slice_leaf(r.base, r.src_lo, r.width);
        }
        if (lidx < 0) {
          restore(scp);
          return -1;
        }
        n.slice_runs.push_back(SliceRun{static_cast<unsigned>(lidx), r.src_lo, r.width, r.shift_in_v, r.inv_mask});
      }
      if (n.slice_runs.empty()) {
        n.kind = ConeKind::Const;
        n.const_u64 = n.const_bits & full_mask;
      }
      const int id = add_node(v, dem, std::move(n));
      if (id < 0) restore(scp);
      return id;
    };

    // If `v` is already a clean single bounded bit-slice with no inner LUT load underneath, stop here
    // so identical slices across the cone deduplicate onto one canonical leaf.
    if (should_stop_at_slice()) {
      const int sid = try_emit_slice_decomp();
      if (sid >= 0) return sid;
    }

    auto try_sparse_phi_select_leaf = [&](bool* out_is_const = nullptr) -> int {
      if (v == root_inst || !dominates_inst(v, root_inst, dt) ||
          (!llvm::isa<llvm::PHINode>(v) && !llvm::isa<llvm::SelectInst>(v))) {
        return -1;
      }
      std::vector<uint64_t> svals;
      bool cache_hit = false;
      if (auto cit = finite_target_cache.find(v); cit != finite_target_cache.end()) {
        if (cit->second.proven) {
          svals = cit->second.values;
          cache_hit = true;
        } else if (cit->second.epoch == rewrite_epoch) {
          return -1;
        }
      }
      if (!cache_hit) {
        bool touched_overlay = false;
        FiniteDomainOptions fd_opts;
        fd_opts.max_targets = 16;
        fd_opts.max_depth = 12;
        // Conditions of constant-armed `select`s frequently depend on hoisted `freeze` inputs;
        // `collect_finite_targets` still rejects `undef`/`poison` data arms and cycles, and
        // `leaf_uncond` + `get_or_freeze_input` preserve poison/undef refinement at rewrite time.
        fd_opts.reject_undef_poison_freeze = false;
        fd_opts.overlay = &overlay;
        fd_opts.dt = &dt;
        fd_opts.may_alias_target_write = [&](VA va, uint64_t sz) {
          touched_overlay = true;
          return target_writes.may_alias_const_overlay(root_inst, va, sz, trust_const);
        };
        const FiniteTargets ft = collect_finite_targets(v, fd_opts);
        bool valid = ft.is_proven() && !ft.values.empty() && ft.values.size() <= 16;
        if (valid) {
          svals.reserve(ft.values.size());
          for (const llvm::APInt& ap : ft.values) {
            if (ap.getBitWidth() > 64) {
              valid = false;
              break;
            }
            svals.push_back(ap.getZExtValue());
          }
        }
        if (!touched_overlay) {
          CachedFiniteTarget entry;
          entry.proven = valid;
          entry.epoch = rewrite_epoch;
          if (valid) entry.values = svals;
          finite_target_cache[v] = std::move(entry);
        }
        if (!valid || svals.empty()) return -1;
      }
      if (svals.size() == 1) {
        ConeNode n;
        n.kind = ConeKind::Const;
        n.val = v;
        n.bw = bw;
        n.const_u64 = svals[0] & full_mask;
        const int cid = add_node(v, dem, std::move(n));
        if (cid >= 0 && out_is_const) *out_is_const = true;
        return cid;
      }
      const Checkpoint scp = save();
      // If the proven finite set is an exact power-of-two contiguous range `[0, 2^k - 1]`,
      // register it as a full `k`-bit slice leaf so full-slice synthesizers apply directly.
      const size_t sz = svals.size();
      if ((sz & (sz - 1u)) == 0 && svals.front() == 0 && svals.back() == sz - 1u) {
        const unsigned k = static_cast<unsigned>(std::countr_zero(sz));
        if (k >= 1 && k <= kMaxLeafBits && k <= bw) {
          const int lidx = register_slice_leaf(v, 0, k);
          if (lidx >= 0) {
            ConeNode n;
            n.kind = ConeKind::SliceLeaf;
            n.val = v;
            n.bw = bw;
            n.const_bits = 0;
            n.slice_runs.push_back(SliceRun{static_cast<unsigned>(lidx), 0, k, 0, 0});
            const int sid = add_node(v, dem, std::move(n));
            if (sid >= 0) return sid;
          }
          restore(scp);
        }
      }
      const int lidx = register_sparse_leaf(v, std::move(svals));
      if (lidx >= 0) {
        ConeNode n;
        n.kind = ConeKind::RangeLeaf;
        n.val = v;
        n.bw = bw;
        n.leaf_idx = static_cast<unsigned>(lidx);
        const int rid = add_node(v, dem, std::move(n));
        if (rid >= 0) return rid;
      }
      restore(scp);
      return -1;
    };

    auto try_range_leaf = [&](uint64_t max_span, bool* out_is_const = nullptr) -> int {
      if (v == root_inst || !dominates_inst(v, root_inst, dt)) return -1;
      const llvm::ConstantRange cr = ir::compute_value_range_native(v, dl, 10, nullptr, root_inst->getParent());
      if (cr.isEmptySet() || cr.isFullSet() || cr.isWrappedSet()) return -1;
      const uint64_t lo = cr.getUnsignedMin().getZExtValue();
      const uint64_t hi = cr.getUnsignedMax().getZExtValue();
      if (hi < lo || (hi - lo) >= max_span || (hi - lo) >= max_combos) return -1;
      if (hi == lo) {
        ConeNode n;
        n.kind = ConeKind::Const;
        n.val = v;
        n.bw = bw;
        n.const_u64 = lo & full_mask;
        const int cid = add_node(v, dem, std::move(n));
        if (cid >= 0 && out_is_const) *out_is_const = true;
        return cid;
      }
      const Checkpoint rcp = save();
      // Exact power-of-two `[0, 2^k - 1]` range upgrades to a full `k`-bit `SliceLeaf` so
      // full-slice synthesizers apply directly.
      if (lo == 0 && hi != std::numeric_limits<uint64_t>::max()) {
        const uint64_t span = hi + 1u;
        if ((span & (span - 1u)) == 0) {
          const unsigned k = static_cast<unsigned>(std::countr_zero(span));
          if (k >= 1 && k <= kMaxLeafBits && k <= bw) {
            const int lidx = register_slice_leaf(v, 0, k);
            if (lidx >= 0) {
              ConeNode n;
              n.kind = ConeKind::SliceLeaf;
              n.val = v;
              n.bw = bw;
              n.const_bits = 0;
              n.slice_runs.push_back(SliceRun{static_cast<unsigned>(lidx), 0, k, 0, 0});
              const int sid = add_node(v, dem, std::move(n));
              if (sid >= 0) return sid;
            }
            restore(rcp);
          }
        }
      }
      const int lidx = register_range_leaf(v, lo, hi);
      if (lidx >= 0) {
        ConeNode n;
        n.kind = ConeKind::RangeLeaf;
        n.val = v;
        n.bw = bw;
        n.leaf_idx = static_cast<unsigned>(lidx);
        const int rid = add_node(v, dem, std::move(n));
        if (rid >= 0) return rid;
      }
      restore(rcp);
      return -1;
    };

    // In shallow-cut mode, cut `select` trees (no inner loads) with a small proven finite set or
    // tight unsigned range into a compact leaf before expanding their condition/arm chains. When
    // the `select` has non-constant data arms (e.g. `select %c, (%x + 41), (%x + 33)`), mark
    // `out_took_multivar_cut` so deep fallback can expand it if cutting severs input correlations.
    auto is_const_armed_select_tree = [](auto&& self, const llvm::Value* sv, unsigned d) -> bool {
      if (llvm::isa<llvm::ConstantInt>(sv)) return true;
      if (d > 8) return false;
      if (const auto* s = llvm::dyn_cast<llvm::SelectInst>(sv)) {
        return self(self, s->getTrueValue(), d + 1) && self(self, s->getFalseValue(), d + 1);
      }
      return false;
    };
    const bool select_reaches_load =
        (v != root_inst) && llvm::isa<llvm::SelectInst>(v) && has_reachable_inner_load(has_reachable_inner_load, v, 0);
    if (llvm::isa<llvm::SelectInst>(v) && !select_reaches_load) {
      const bool const_armed = is_const_armed_select_tree(is_const_armed_select_tree, v, 0);
      if (cut_multivar || const_armed) {
        bool is_const = false;
        const int sid = try_sparse_phi_select_leaf(&is_const);
        if (sid >= 0) {
          if (!const_armed && !is_const && out_took_multivar_cut) *out_took_multivar_cut = true;
          return sid;
        }
      }
      if (cut_multivar && !const_armed) {
        bool is_const = false;
        const int rid = try_range_leaf(16u, &is_const);
        if (rid >= 0) {
          if (!is_const && out_took_multivar_cut) *out_took_multivar_cut = true;
          return rid;
        }
      }
    }

    // Try walking through pure integer interior ops with exact backward demanded-bits propagation
    // (saving a checkpoint so if an inner load turns out not to be a LUT we can still fall back to
    // treating `v` as a single bit-slice leaf).
    const Checkpoint cp = save();
    int interior_id = -1;
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      uint64_t dem0 = full_mask;
      uint64_t dem1 = full_mask;
      const unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::And) {
        dem0 = dem;
        dem1 = dem;
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          dem0 = dem & c1->getZExtValue();
        } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
          dem1 = dem & c0->getZExtValue();
        }
      } else if (opc == llvm::Instruction::Or) {
        dem0 = dem;
        dem1 = dem;
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          dem0 = dem & ~c1->getZExtValue();
        } else if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
          dem1 = dem & ~c0->getZExtValue();
        }
      } else if (opc == llvm::Instruction::Xor) {
        dem0 = dem;
        dem1 = dem;
      } else if (opc == llvm::Instruction::Shl) {
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(c1->getZExtValue());
          dem0 = (amt < 64) ? (dem >> amt) : 0;
        }
      } else if (opc == llvm::Instruction::LShr) {
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(c1->getZExtValue());
          dem0 = (amt < 64) ? ((dem << amt) & full_mask) : 0;
        }
      } else if (opc == llvm::Instruction::AShr) {
        if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)); c1 && c1->getValue().ult(bw)) {
          const unsigned amt = static_cast<unsigned>(c1->getZExtValue());
          dem0 = (amt < 64) ? ((dem << amt) & full_mask) : 0;
          if ((dem & ~low_mask(bw - amt)) != 0) dem0 |= (uint64_t{1} << (bw - 1u));
        }
      } else if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Mul) {
        const unsigned hi_bits = static_cast<unsigned>(std::bit_width(dem));
        const uint64_t lo_m = low_mask(hi_bits);
        dem0 = lo_m;
        dem1 = lo_m;
      }
      const int c0 = self(self, bo->getOperand(0), depth + 1, dem0);
      const int c1 = (c0 >= 0) ? self(self, bo->getOperand(1), depth + 1, dem1) : -1;
      if (c0 >= 0 && c1 >= 0) {
        ConeNode n;
        n.kind = ConeKind::BinOp;
        n.val = bo;
        n.bw = bw;
        n.opc = opc;
        n.eval_flags = ir::extract_binop_flags(bo);
        n.child[0] = c0;
        n.child[1] = c1;
        interior_id = add_node(v, dem, std::move(n));
      }
    } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
      if (llvm::isa<llvm::TruncInst>(ci) || llvm::isa<llvm::ZExtInst>(ci) || llvm::isa<llvm::SExtInst>(ci)) {
        const unsigned src_bw = ci->getSrcTy()->getIntegerBitWidth();
        if (src_bw > 0 && src_bw <= 64) {
          uint64_t dem0 = low_mask(src_bw);
          if (llvm::isa<llvm::TruncInst>(ci) || llvm::isa<llvm::ZExtInst>(ci)) {
            dem0 = dem & low_mask(src_bw);
          } else if (llvm::isa<llvm::SExtInst>(ci)) {
            dem0 = dem & low_mask(src_bw);
            if ((dem & ~low_mask(src_bw)) != 0) dem0 |= (uint64_t{1} << (src_bw - 1u));
          }
          const int c0 = self(self, ci->getOperand(0), depth + 1, dem0);
          if (c0 >= 0) {
            ConeNode n;
            n.kind = ConeKind::Cast;
            n.val = ci;
            n.bw = bw;
            n.src_bw = src_bw;
            n.opc = ci->getOpcode();
            n.eval_flags = ir::extract_cast_flags(ci);
            n.child[0] = c0;
            interior_id = add_node(v, dem, std::move(n));
          }
        }
      }
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v); ic && ic->getOperand(0)->getType()->isIntegerTy()) {
      const unsigned op_bw = ic->getOperand(0)->getType()->getIntegerBitWidth();
      if (op_bw > 0 && op_bw <= 64) {
        const uint64_t op_mask = low_mask(op_bw);
        const int c0 = self(self, ic->getOperand(0), depth + 1, op_mask);
        const int c1 = (c0 >= 0) ? self(self, ic->getOperand(1), depth + 1, op_mask) : -1;
        if (c0 >= 0 && c1 >= 0) {
          ConeNode n;
          n.kind = ConeKind::ICmp;
          n.val = ic;
          n.bw = 1;
          n.icmp_pred = ic->getPredicate();
          n.child[0] = c0;
          n.child[1] = c1;
          interior_id = add_node(v, dem, std::move(n));
        }
      }
    } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(v)) {
      const auto iid = ii->getIntrinsicID();
      if (iid == llvm::Intrinsic::fshl || iid == llvm::Intrinsic::fshr) {
        uint64_t dem0 = full_mask;
        uint64_t dem1 = full_mask;
        if (auto* amt_ci = llvm::dyn_cast<llvm::ConstantInt>(ii->getArgOperand(2));
            amt_ci && amt_ci->getValue().getActiveBits() <= 32) {
          const unsigned s = static_cast<unsigned>(amt_ci->getZExtValue()) % bw;
          std::tie(dem0, dem1) = fsh_demanded_bits(iid == llvm::Intrinsic::fshl, bw, s, dem);
        }
        const int c0 = self(self, ii->getArgOperand(0), depth + 1, dem0);
        const int c1 = (c0 >= 0) ? self(self, ii->getArgOperand(1), depth + 1, dem1) : -1;
        const int c2 = (c1 >= 0) ? self(self, ii->getArgOperand(2), depth + 1, full_mask) : -1;
        if (c0 >= 0 && c1 >= 0 && c2 >= 0) {
          ConeNode n;
          n.kind = ConeKind::ScalarIntrinsic;
          n.val = ii;
          n.bw = bw;
          n.is_fshl = (iid == llvm::Intrinsic::fshl);
          n.child[0] = c0;
          n.child[1] = c1;
          n.child[2] = c2;
          interior_id = add_node(v, dem, std::move(n));
        }
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v); sel && !select_reaches_load) {
      const int cc = self(self, sel->getCondition(), depth + 1, 1);
      const int ct = (cc >= 0) ? self(self, sel->getTrueValue(), depth + 1, dem) : -1;
      const int cf = (ct >= 0) ? self(self, sel->getFalseValue(), depth + 1, dem) : -1;
      if (cc >= 0 && ct >= 0 && cf >= 0) {
        ConeNode n;
        n.kind = ConeKind::Select;
        n.val = sel;
        n.bw = bw;
        n.child[0] = cc;
        n.child[1] = ct;
        n.child[2] = cf;
        interior_id = add_node(v, dem, std::move(n));
      }
    }
    if (interior_id >= 0) return interior_id;
    restore(cp);

    // Fallback 1: exact finite-set leaf for `PHINode`/`SelectInst` (via single-owner
    // `collect_finite_targets`, e.g. `{0, 1, 64}` or `{384, 416}`). Checked before dense
    // `BitOriginTracker` slice decomposition so sparse PHIs with `hi < 256` are not widened into
    // `2^active`-entry dense ranges containing unreachable garbage addresses.
    if (const int sid = try_sparse_phi_select_leaf(); sid >= 0) {
      return sid;
    }

    // Fallback 2: bounded bit-slice decomposition (single or multi-run, e.g. `fshl(nibble | 16, wide, 4)`).
    if (sd.is_valid) {
      const int sid = try_emit_slice_decomp();
      if (sid >= 0) return sid;
    }

    // Fallback 3: bounded contiguous range leaf (`compute_value_range_native`).
    if (const int rid = try_range_leaf(uint64_t{1} << kMaxLeafBits); rid >= 0) {
      return rid;
    }

    return -1;
  };

  const int root_node = visit_int(visit_int, root_inst, 0, low_mask(out_bits));
  if (root_node < 0) return std::nullopt;
  if (!root_is_load && inner_loads == 0) return std::nullopt;

  // Compute which cone nodes flow unconditionally into `root_node` (not only through a `select`
  // true/false arm). Any leaf that is NOT unconditionally used in `root_inst` must be provably
  // defined so unselected-arm poison/undef cannot become unconditional in the rewrite.
  llvm::SmallVector<bool, 64> uncond_node(nodes.size(), false);
  llvm::SmallVector<int, 32> uncond_wl{root_node};
  uncond_node[root_node] = true;
  while (!uncond_wl.empty()) {
    const int ni = uncond_wl.pop_back_val();
    const ConeNode& n = nodes[ni];
    const int max_c =
        (n.kind == ConeKind::Select) ? 1 : 3;  // `select` condition is unconditional; arms are conditional
    for (int ci = 0; ci < max_c; ++ci) {
      if (n.child[ci] >= 0 && !uncond_node[n.child[ci]]) {
        uncond_node[n.child[ci]] = true;
        uncond_wl.push_back(n.child[ci]);
      }
    }
  }
  llvm::SmallVector<bool, lut::kMaxLutInputs> leaf_uncond(leaves.size(), false);
  for (size_t ni = 0; ni < nodes.size(); ++ni) {
    if (!uncond_node[ni]) continue;
    if (nodes[ni].kind == ConeKind::SliceLeaf) {
      for (const SliceRun& sr : nodes[ni].slice_runs) {
        leaf_uncond[sr.leaf_idx] = true;
      }
    } else if (nodes[ni].kind == ConeKind::RangeLeaf) {
      leaf_uncond[nodes[ni].leaf_idx] = true;
    }
  }
  for (size_t li_idx = 0; li_idx < leaves.size(); ++li_idx) {
    if (!leaf_uncond[li_idx] && !is_known_defined(leaves[li_idx].val, frozen_cache.known_defined)) {
      return std::nullopt;
    }
  }

  uint64_t total_combos = 1;
  for (const LutInput& in : leaves) {
    const uint64_t span = in.domain_size();
    if (span == 0 || span > max_combos || total_combos > max_combos / span) return std::nullopt;
    total_combos *= span;
  }

  LutTable tbl;
  tbl.root = root_inst;
  tbl.out_bits = out_bits;
  tbl.inputs = std::move(leaves);
  tbl.values.resize(static_cast<size_t>(total_combos));

  const size_t num_inputs = tbl.inputs.size();
  llvm::SmallVector<uint64_t, lut::kMaxLutInputs> spans(num_inputs, 1);
  llvm::SmallVector<uint64_t, lut::kMaxLutInputs> coord_idx(num_inputs, 0);
  llvm::SmallVector<uint64_t, lut::kMaxLutInputs> cur(num_inputs, 0);
  for (size_t i = 0; i < num_inputs; ++i) {
    spans[i] = tbl.inputs[i].domain_size();
    cur[i] = tbl.inputs[i].domain_val(0);
  }
  llvm::SmallVector<uint64_t, 64> vals(nodes.size(), 0);
  std::vector<ir::TargetWriteSummary::ConstWrite> load_preceding_writes;
  if (!const_overlay_writes.empty()) {
    for (size_t ni = 0; ni < nodes.size(); ++ni) {
      if (nodes[ni].kind == ConeKind::Load) {
        const auto* li = llvm::cast<llvm::LoadInst>(nodes[ni].val);
        nodes[ni].cw_begin = static_cast<uint32_t>(load_preceding_writes.size());
        if (target_writes.has_preceding_const_write(li)) {
          for (const auto& cw : const_overlay_writes) {
            if (target_writes.write_may_precede(cw.inst, li)) {
              load_preceding_writes.push_back(cw);
            }
          }
        }
        nodes[ni].cw_end = static_cast<uint32_t>(load_preceding_writes.size());
      }
    }
  }
  OverlayMap::ConstSpanCursor cursor;
  const uint64_t ptr_idx_mask = ir::low_mask_u64(ptr_idx_bits);
  const uint64_t out_mask = ir::low_mask_u64(out_bits);

  for (uint64_t flat = 0; flat < total_combos; ++flat) {
    for (size_t ni = 0; ni < nodes.size(); ++ni) {
      const ConeNode& n = nodes[ni];
      switch (n.kind) {
        case ConeKind::Const:
          vals[ni] = n.const_u64;
          break;
        case ConeKind::SliceLeaf: {
          uint64_t raw = n.const_bits;
          for (const SliceRun& sr : n.slice_runs) {
            const unsigned sub_sh = sr.src_lo - tbl.inputs[sr.leaf_idx].src_lo;
            const uint64_t sub_v = (cur[sr.leaf_idx] >> sub_sh) & ir::low_mask_u64(sr.width);
            raw |= (sub_v ^ sr.inv_mask) << sr.shift_in_val;
          }
          vals[ni] = raw & ir::low_mask_u64(n.bw);
          break;
        }
        case ConeKind::RangeLeaf:
          vals[ni] = cur[n.leaf_idx] & ir::low_mask_u64(n.bw);
          break;
        case ConeKind::BinOp: {
          auto r = ir::eval_binary_u64(n.opc, n.eval_flags, n.bw, vals[n.child[0]], vals[n.child[1]]);
          if (!r) return std::nullopt;
          vals[ni] = *r;
          break;
        }
        case ConeKind::Cast: {
          auto r = ir::eval_cast_u64(n.opc, n.eval_flags, n.src_bw, n.bw, vals[n.child[0]]);
          if (!r) return std::nullopt;
          vals[ni] = *r;
          break;
        }
        case ConeKind::ICmp: {
          const bool c = ir::eval_icmp_u64(n.icmp_pred, nodes[n.child[0]].bw, vals[n.child[0]], vals[n.child[1]]);
          vals[ni] = c ? 1u : 0u;
          break;
        }
        case ConeKind::Select:
          vals[ni] = (vals[n.child[0]] & 1u) ? vals[n.child[1]] : vals[n.child[2]];
          break;
        case ConeKind::ScalarIntrinsic:
          vals[ni] = ir::eval_fsh_u64(n.is_fshl, n.bw, vals[n.child[0]], vals[n.child[1]], vals[n.child[2]]);
          break;
        case ConeKind::GepDyn: {
          const uint64_t ext_idx = ir::sext_u64(vals[n.child[0]], nodes[n.child[0]].bw) & ptr_idx_mask;
          const VA va = ir::mask_va(n.gep_base + ext_idx * n.gep_stride, arch);
          vals[ni] = va;
          break;
        }
        case ConeKind::Load: {
          const uint64_t bytes = n.bw / 8;
          const VA va = ir::mask_va(vals[n.child[0]], arch);
          if (bytes > 1 && va > addr_max - (bytes - 1)) return std::nullopt;
          for (uint32_t cwi = n.cw_begin; cwi < n.cw_end; ++cwi) {
            const auto& cw = load_preceding_writes[cwi];
            if (target_writes.ranges_overlap(va, bytes, cw.va, cw.bytes)) {
              return std::nullopt;
            }
          }
          auto cval = overlay.read_const_uint_cached(va, bytes, cursor);
          if (!cval) return std::nullopt;
          vals[ni] = *cval & ir::low_mask_u64(n.bw);
          break;
        }
      }
    }
    tbl.values[static_cast<size_t>(flat)] = vals[root_node] & out_mask;

    if (flat + 1 < total_combos) {
      for (int i = static_cast<int>(num_inputs) - 1; i >= 0; --i) {
        const size_t ui = static_cast<size_t>(i);
        if (++coord_idx[ui] < spans[ui]) {
          cur[ui] = tbl.inputs[ui].domain_val(coord_idx[ui]);
          break;
        }
        coord_idx[ui] = 0;
        cur[ui] = tbl.inputs[ui].domain_val(0);
      }
    }
  }

  return tbl;
}

}  // namespace karyo::passes::fold_luts_detail
