#include <karyo/ir_diagnostics.hpp>

#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/overlay.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo::ir {

namespace {

constexpr uint64_t kMinPlausibleBaseVa = 0x1000;
constexpr uint64_t kMaxDynamicSpanBytes = 65536;
constexpr unsigned kMaxPeelDepth = 8;

enum class AccessKind : uint8_t {
  Load = 0,
  Store = 1,
  Atomic = 2,
};

struct OverlayInfo {
  std::string region_name;
  std::string mutability;
};

struct MemoryAccess {
  VA start_va = 0;
  VA end_va = 0;  // exclusive
  VA const_va = 0;
  bool is_exact_const = false;
  bool has_dynamic_offset = false;
  bool is_zero_write = false;
  bool is_unconditional_write = false;
  AccessKind kind = AccessKind::Load;
  std::string region_name;
  std::string mutability;
  const llvm::Function* func = nullptr;
  const llvm::Instruction* inst = nullptr;
};

struct ClusterAccum {
  GlobalMemoryCluster info;
  std::unordered_set<VA> distinct_const_vas;
  std::vector<size_t> access_indices;
};

std::string format_hex(uint64_t val) {
  std::ostringstream os;
  os << "0x" << std::hex << val;
  return os.str();
}

std::string mutability_string(MemoryMutability mut) {
  switch (mut) {
    case MemoryMutability::Constant:
      return "constant";
    case MemoryMutability::Mutable:
      return "mutable";
    case MemoryMutability::Volatile:
      return "volatile";
  }
  return "unmapped";
}

OverlayInfo query_overlay(const OverlayMap* overlay, VA va) {
  OverlayInfo info;
  info.mutability = "unmapped";
  if (!overlay) return info;

  MemoryMutability mut = MemoryMutability::Mutable;
  if (overlay->read_byte(va, &mut).has_value()) {
    info.mutability = mutability_string(mut);
  }

  const auto& regions = overlay->regions();
  for (auto it = regions.rbegin(); it != regions.rend(); ++it) {
    const uint64_t sz = it->data.size();
    if (sz == 0) continue;
    if (va >= it->va && (va - it->va) < sz) {
      info.region_name = it->label;
      break;
    }
  }
  return info;
}

bool is_plausible_base_va(VA va, const OverlayMap* overlay) {
  if (va >= kMinPlausibleBaseVa) return true;
  return overlay != nullptr && overlay->is_mapped(va, 1);
}

bool is_zero_value(const llvm::Value* v) {
  if (!v) return false;
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return ci->isZero();
  }
  if (const auto* c = llvm::dyn_cast<llvm::Constant>(v)) {
    return c->isNullValue();
  }
  return false;
}

uint64_t fixed_store_bytes(const llvm::DataLayout& dl, llvm::Type* ty) {
  if (!ty || !ty->isSized()) return 1;
  llvm::TypeSize ts = dl.getTypeStoreSize(ty);
  if (!ts.isFixed()) return 1;
  return std::max<uint64_t>(1, ts.getFixedValue());
}

__uint128_t addr_space_limit(Arch arch) {
  return (arch == Arch::X86) ? (static_cast<__uint128_t>(1) << 32) : static_cast<__uint128_t>(UINT64_MAX);
}

VA compute_end_va(VA start_va, uint64_t bytes, Arch arch) {
  const uint64_t sz = std::max<uint64_t>(1, bytes);
  const __uint128_t limit = addr_space_limit(arch);
  const __uint128_t end128 = static_cast<__uint128_t>(start_va) + sz;
  return (end128 <= limit) ? static_cast<VA>(end128) : static_cast<VA>(limit);
}

std::optional<VA> apply_signed_offset(VA base_va, int64_t off, Arch arch) {
  if (arch == Arch::X86) {
    return mask_va(base_va + static_cast<uint64_t>(off), arch);
  }
  const __int128_t res = static_cast<__int128_t>(base_va) + static_cast<__int128_t>(off);
  if (res < 0 || res > static_cast<__int128_t>(UINT64_MAX)) return std::nullopt;
  return static_cast<VA>(res);
}

void compute_dynamic_span(VA base_va, llvm::Value* dyn_off, uint64_t scale, uint64_t access_bytes,
                          const llvm::DataLayout& dl, Arch arch, VA& out_start, VA& out_end) {
  const uint64_t sz = std::max<uint64_t>(1, access_bytes);
  out_start = base_va;
  out_end = compute_end_va(base_va, sz, arch);
  if (!dyn_off || scale == 0) return;

  uint64_t lo = 0;
  uint64_t hi = 0;
  if (!try_compute_unsigned_bounds(dyn_off, dl, lo, hi)) return;
  if (hi < lo) return;

  const __uint128_t scaled_lo = static_cast<__uint128_t>(lo) * scale;
  const __uint128_t scaled_hi = static_cast<__uint128_t>(hi) * scale;
  if (scaled_hi < scaled_lo || (scaled_hi - scaled_lo) > kMaxDynamicSpanBytes) return;

  const __uint128_t s128 = static_cast<__uint128_t>(base_va) + scaled_lo;
  const __uint128_t e128 = static_cast<__uint128_t>(base_va) + scaled_hi + sz;
  const __uint128_t limit = addr_space_limit(arch);
  if (s128 < e128 && e128 <= limit) {
    out_start = static_cast<VA>(s128);
    out_end = static_cast<VA>(e128);
  }
}

struct DynamicMatch {
  VA base_va = 0;
  llvm::Value* dyn_off = nullptr;
  uint64_t scale = 1;
};

std::optional<DynamicMatch> match_base_plus_dynamic_int(llvm::Value* iv, int64_t extra_const, Arch arch,
                                                        const OverlayMap* overlay, unsigned depth) {
  if (!iv || depth > kMaxPeelDepth) return std::nullopt;
  if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(iv)) {
    return match_base_plus_dynamic_int(fi->getOperand(0), extra_const, arch, overlay, depth + 1);
  }

  auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(iv);
  if (!bo) return std::nullopt;

  bool is_add = bo->getOpcode() == llvm::Instruction::Add;
  bool is_disjoint_or = false;
  if (bo->getOpcode() == llvm::Instruction::Or) {
    if (const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo); pdo && pdo->isDisjoint()) {
      is_disjoint_or = true;
    }
  }
  if (!is_add && !is_disjoint_or) return std::nullopt;

  auto try_side = [&](llvm::Value* const_side, llvm::Value* dyn_side) -> std::optional<DynamicMatch> {
    const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(const_side);
    if (!ci || ci->getValue().getActiveBits() > 64) return std::nullopt;

    const VA masked_base = mask_va(ci->getZExtValue(), arch);
    if (is_plausible_base_va(masked_base, overlay)) {
      auto adjusted = apply_signed_offset(masked_base, extra_const, arch);
      if (!adjusted || !is_plausible_base_va(*adjusted, overlay)) return std::nullopt;
      return DynamicMatch{*adjusted, dyn_side, 1};
    }

    if (is_add && ci->getValue().isSignedIntN(64)) {
      int64_t next_const = 0;
      if (!__builtin_add_overflow(extra_const, ci->getSExtValue(), &next_const)) {
        return match_base_plus_dynamic_int(dyn_side, next_const, arch, overlay, depth + 1);
      }
    }
    return std::nullopt;
  };

  if (auto m = try_side(bo->getOperand(0), bo->getOperand(1))) return m;
  if (auto m = try_side(bo->getOperand(1), bo->getOperand(0))) return m;
  return std::nullopt;
}

std::optional<DynamicMatch> match_base_plus_dynamic_gep(const llvm::Value* ptr, const llvm::DataLayout& dl, Arch arch,
                                                        const OverlayMap* overlay) {
  int64_t const_byte_off = 0;
  llvm::Value* dyn_idx = nullptr;
  uint64_t dyn_scale = 1;
  bool too_many_dyn = false;

  const llvm::Value* cur = ptr;
  unsigned depth = 0;
  while (cur && depth <= kMaxPeelDepth) {
    ++depth;
    if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      cur = bc->getOperand(0);
      continue;
    }
    if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
      cur = fi->getOperand(0);
      continue;
    }
    const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur);
    if (!gep) break;

    for (auto gti = llvm::gep_type_begin(gep), gte = llvm::gep_type_end(gep); gti != gte; ++gti) {
      llvm::Value* idx = gti.getOperand();
      if (auto* st = gti.getStructTypeOrNull()) {
        const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx);
        if (!ci || !ci->getValue().isIntN(32)) return std::nullopt;
        const llvm::StructLayout* sl = dl.getStructLayout(st);
        const uint64_t field_off = sl->getElementOffset(static_cast<unsigned>(ci->getZExtValue()));
        int64_t next_off = 0;
        if (field_off > static_cast<uint64_t>(INT64_MAX) ||
            __builtin_add_overflow(const_byte_off, static_cast<int64_t>(field_off), &next_off)) {
          return std::nullopt;
        }
        const_byte_off = next_off;
        continue;
      }

      llvm::Type* elem_ty = gti.getIndexedType();
      if (!elem_ty || !elem_ty->isSized()) return std::nullopt;
      llvm::TypeSize ts = dl.getTypeAllocSize(elem_ty);
      if (!ts.isFixed()) return std::nullopt;
      const uint64_t elem_bytes = ts.getFixedValue();

      if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx)) {
        if (!ci->getValue().isSignedIntN(64)) return std::nullopt;
        const __int128_t delta = static_cast<__int128_t>(ci->getSExtValue()) * static_cast<__int128_t>(elem_bytes);
        if (delta < INT64_MIN || delta > INT64_MAX) return std::nullopt;
        int64_t next_off = 0;
        if (__builtin_add_overflow(const_byte_off, static_cast<int64_t>(delta), &next_off)) return std::nullopt;
        const_byte_off = next_off;
      } else {
        if (!dyn_idx && !too_many_dyn) {
          dyn_idx = idx;
          dyn_scale = elem_bytes;
        } else {
          too_many_dyn = true;
          dyn_idx = nullptr;
          dyn_scale = 1;
        }
      }
    }
    cur = gep->getPointerOperand();
  }

  if (auto base = extract_const_target_va(cur, dl, arch)) {
    auto adjusted = apply_signed_offset(*base, const_byte_off, arch);
    if (adjusted && is_plausible_base_va(*adjusted, overlay)) {
      return DynamicMatch{*adjusted, too_many_dyn ? nullptr : dyn_idx, dyn_scale};
    }
  }
  return std::nullopt;
}

void record_ptr_access(const llvm::Value* ptr, uint64_t access_bytes, bool force_dynamic, AccessKind kind,
                       bool is_zero_write, bool is_unconditional_write, const llvm::Function& F,
                       const llvm::Instruction& I, const llvm::DataLayout& dl, Arch arch, const OverlayMap* overlay,
                       std::vector<MemoryAccess>& out) {
  if (!ptr || !ptr->getType()->isPointerTy()) return;
  if (ptr->getType()->getPointerAddressSpace() != kTargetAS) return;

  const uint64_t sz = std::max<uint64_t>(1, access_bytes);
  MemoryAccess acc;
  acc.is_zero_write = is_zero_write;
  acc.is_unconditional_write = is_unconditional_write;
  acc.kind = kind;
  acc.func = &F;
  acc.inst = &I;

  if (auto const_va = extract_const_target_va(ptr, dl, arch)) {
    if (*const_va == 0 && !(overlay && overlay->is_mapped(0, 1))) return;
    acc.start_va = *const_va;
    acc.end_va = compute_end_va(*const_va, sz, arch);
    acc.const_va = *const_va;
    acc.is_exact_const = !force_dynamic;
    acc.has_dynamic_offset = force_dynamic;
  } else {
    std::optional<DynamicMatch> match;
    int64_t extra_const = 0;
    if (llvm::Value* iv = unwrap_target_int_offset(const_cast<llvm::Value*>(ptr), dl, extra_const)) {
      match = match_base_plus_dynamic_int(iv, extra_const, arch, overlay, 0);
    }
    if (!match) {
      match = match_base_plus_dynamic_gep(ptr, dl, arch, overlay);
    }
    if (!match) return;

    acc.has_dynamic_offset = true;
    compute_dynamic_span(match->base_va, match->dyn_off, match->scale, sz, dl, arch, acc.start_va, acc.end_va);
  }

  OverlayInfo oi = query_overlay(overlay, acc.start_va);
  acc.region_name = std::move(oi.region_name);
  acc.mutability = std::move(oi.mutability);
  out.push_back(std::move(acc));
}

std::optional<std::pair<VA, VA>> extract_call_arg_range(const llvm::Value* arg, const llvm::DataLayout& dl, Arch arch,
                                                        const OverlayMap* overlay, unsigned depth = 0) {
  if (!arg || depth > kMaxPeelDepth) return std::nullopt;
  if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(arg)) {
    return extract_call_arg_range(fi->getOperand(0), dl, arch, overlay, depth + 1);
  }
  if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(arg)) {
    return extract_call_arg_range(bc->getOperand(0), dl, arch, overlay, depth + 1);
  }
  if (const auto* p2i = llvm::dyn_cast<llvm::PtrToIntOperator>(arg)) {
    return extract_call_arg_range(p2i->getPointerOperand(), dl, arch, overlay, depth + 1);
  }
  if (auto va = extract_const_target_va(arg, dl, arch)) {
    return std::make_pair(*va, compute_end_va(*va, 1, arch));
  }
  if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(arg); ci && ci->getValue().getActiveBits() <= 64) {
    const VA va = mask_va(ci->getZExtValue(), arch);
    return std::make_pair(va, compute_end_va(va, 1, arch));
  }

  std::optional<DynamicMatch> match;
  if (arg->getType()->isPointerTy()) {
    int64_t extra_const = 0;
    if (llvm::Value* iv = unwrap_target_int_offset(const_cast<llvm::Value*>(arg), dl, extra_const)) {
      match = match_base_plus_dynamic_int(iv, extra_const, arch, overlay, 0);
    }
    if (!match) {
      match = match_base_plus_dynamic_gep(arg, dl, arch, overlay);
    }
  } else if (arg->getType()->isIntegerTy()) {
    match = match_base_plus_dynamic_int(const_cast<llvm::Value*>(arg), 0, arch, overlay, 0);
  }
  if (!match) return std::nullopt;

  VA lo = 0;
  VA hi = 0;
  compute_dynamic_span(match->base_va, match->dyn_off, match->scale, 1, dl, arch, lo, hi);
  if (match->base_va < lo) lo = match->base_va;
  const VA base_end = compute_end_va(match->base_va, 1, arch);
  if (base_end > hi) hi = base_end;
  return std::make_pair(lo, hi);
}

void compute_lifetime_signals(ClusterAccum& cluster, const std::vector<MemoryAccess>& all_accesses) {
  if (cluster.info.store_count + cluster.info.atomic_count == 0) {
    cluster.info.written_before_read = false;
    cluster.info.restored_or_zeroed_on_exit = false;
    return;
  }

  std::unordered_map<const llvm::Function*, std::vector<const MemoryAccess*>> by_func;
  for (size_t idx : cluster.access_indices) {
    const MemoryAccess& acc = all_accesses[idx];
    by_func[acc.func].push_back(&acc);
  }

  using IntervalVec = std::vector<std::pair<VA, VA>>;
  auto add_interval = [](IntervalVec& ivs, VA lo, VA hi) {
    if (lo >= hi) return;
    ivs.emplace_back(lo, hi);
    std::sort(ivs.begin(), ivs.end());
    IntervalVec merged;
    merged.reserve(ivs.size());
    for (const auto& [s, e] : ivs) {
      if (!merged.empty() && s <= merged.back().second) {
        if (e > merged.back().second) merged.back().second = e;
      } else {
        merged.emplace_back(s, e);
      }
    }
    ivs = std::move(merged);
  };
  auto subtract_interval = [](IntervalVec& ivs, VA lo, VA hi) {
    if (lo >= hi || ivs.empty()) return;
    IntervalVec out;
    out.reserve(ivs.size() + 1);
    for (const auto& [s, e] : ivs) {
      if (e <= lo || s >= hi) {
        out.emplace_back(s, e);
      } else {
        if (s < lo) out.emplace_back(s, lo);
        if (e > hi) out.emplace_back(hi, e);
      }
    }
    ivs = std::move(out);
  };
  auto union_intervals = [](const IntervalVec& a, const IntervalVec& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    IntervalVec out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    std::sort(out.begin(), out.end());
    IntervalVec merged;
    merged.reserve(out.size());
    for (const auto& [s, e] : out) {
      if (!merged.empty() && s <= merged.back().second) {
        if (e > merged.back().second) merged.back().second = e;
      } else {
        merged.emplace_back(s, e);
      }
    }
    return merged;
  };
  auto intersect_intervals = [](const IntervalVec& a, const IntervalVec& b) {
    IntervalVec out;
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() && j < b.size()) {
      const VA lo = std::max(a[i].first, b[j].first);
      const VA hi = std::min(a[i].second, b[j].second);
      if (lo < hi) out.emplace_back(lo, hi);
      if (a[i].second < b[j].second) {
        ++i;
      } else {
        ++j;
      }
    }
    return out;
  };
  auto covers_interval = [](const IntervalVec& ivs, VA lo, VA hi) {
    if (lo >= hi) return true;
    for (const auto& [s, e] : ivs) {
      if (s <= lo && e >= hi) return true;
      if (s > lo) break;
    }
    return false;
  };

  bool any_load_func = false;
  bool all_written_before_read = true;
  bool any_write_func = false;
  bool all_zeroed_on_exit = true;

  for (const auto& [func, facc] : by_func) {
    llvm::DenseMap<const llvm::Instruction*, llvm::SmallVector<const MemoryAccess*, 2>> inst_map;
    bool func_has_load = false;
    bool func_has_write = false;
    for (const MemoryAccess* a : facc) {
      inst_map[a->inst].push_back(a);
      if (a->kind == AccessKind::Load) func_has_load = true;
      if (a->kind == AccessKind::Store || a->kind == AccessKind::Atomic) func_has_write = true;
    }
    // Order Load before Store on the same instruction (e.g. intra-cluster memcpy/memmove).
    for (auto& [_, vec] : inst_map) {
      if (vec.size() > 1) {
        std::stable_sort(vec.begin(), vec.end(), [](const MemoryAccess* lhs, const MemoryAccess* rhs) {
          return static_cast<uint8_t>(lhs->kind) < static_cast<uint8_t>(rhs->kind);
        });
      }
    }

    llvm::ReversePostOrderTraversal<const llvm::Function*> rpot(func);
    std::vector<const llvm::BasicBlock*> rpo_blocks(rpot.begin(), rpot.end());
    llvm::DenseSet<const llvm::BasicBlock*> reachable;
    for (const llvm::BasicBlock* bb : rpo_blocks) {
      reachable.insert(bb);
    }

    const llvm::BasicBlock* entry = &func->getEntryBlock();

    if (func_has_load) {
      any_load_func = true;

      // `has_init == false` represents lattice Top (unvisited non-entry block).
      struct WrittenState {
        bool has_init = false;
        IntervalVec intervals;
        bool operator==(const WrittenState& o) const = default;
      };
      std::unordered_map<const llvm::BasicBlock*, WrittenState> in_written;
      std::unordered_map<const llvm::BasicBlock*, WrittenState> out_written;
      in_written[entry] = WrittenState{true, {}};

      bool changed = true;
      while (changed) {
        changed = false;
        for (const llvm::BasicBlock* bb : rpo_blocks) {
          WrittenState cur_in;
          if (bb == entry) {
            cur_in.has_init = true;
          } else {
            for (const llvm::BasicBlock* pred : llvm::predecessors(bb)) {
              if (!reachable.contains(pred)) continue;
              const auto& pout = out_written[pred];
              if (!pout.has_init) continue;
              if (!cur_in.has_init) {
                cur_in = pout;
              } else {
                cur_in.intervals = intersect_intervals(cur_in.intervals, pout.intervals);
              }
            }
          }
          if (!(cur_in == in_written[bb])) {
            in_written[bb] = cur_in;
            changed = true;
          }
          WrittenState cur_out = cur_in;
          if (cur_out.has_init) {
            for (const llvm::Instruction& I : *bb) {
              auto it = inst_map.find(&I);
              if (it == inst_map.end()) continue;
              for (const MemoryAccess* a : it->second) {
                if (a->is_unconditional_write && !a->has_dynamic_offset && cur_out.intervals.size() < 256) {
                  add_interval(cur_out.intervals, a->start_va, a->end_va);
                }
              }
            }
          }
          if (!(cur_out == out_written[bb])) {
            out_written[bb] = std::move(cur_out);
            changed = true;
          }
        }
      }

      for (const llvm::BasicBlock* bb : rpo_blocks) {
        const auto& init_st = in_written[bb];
        if (!init_st.has_init) continue;
        IntervalVec cur_written = init_st.intervals;
        for (const llvm::Instruction& I : *bb) {
          auto it = inst_map.find(&I);
          if (it == inst_map.end()) continue;
          for (const MemoryAccess* a : it->second) {
            if (a->kind == AccessKind::Load || a->kind == AccessKind::Atomic) {
              if (a->has_dynamic_offset || !covers_interval(cur_written, a->start_va, a->end_va)) {
                all_written_before_read = false;
                break;
              }
            }
            if (a->is_unconditional_write && !a->has_dynamic_offset && cur_written.size() < 256) {
              add_interval(cur_written, a->start_va, a->end_va);
            }
          }
          if (!all_written_before_read) break;
        }
        if (!all_written_before_read) break;
      }
    }

    if (func_has_write) {
      any_write_func = true;
      struct DirtyState {
        bool tainted_dynamic = false;
        IntervalVec intervals;
        bool operator==(const DirtyState& o) const = default;
      };
      auto apply_dirty_access = [&](DirtyState& st, const MemoryAccess* a) {
        if (a->kind != AccessKind::Store && a->kind != AccessKind::Atomic) return;
        if (a->has_dynamic_offset) {
          if (!a->is_zero_write) {
            st.tainted_dynamic = true;
          }
          // Dynamic-offset/length zero writes cannot soundly clear dirty bytes.
          return;
        }
        if (a->is_zero_write && (a->is_unconditional_write || a->kind == AccessKind::Atomic)) {
          subtract_interval(st.intervals, a->start_va, a->end_va);
        } else if (st.intervals.size() < 256) {
          add_interval(st.intervals, a->start_va, a->end_va);
        } else {
          st.tainted_dynamic = true;
        }
      };

      std::unordered_map<const llvm::BasicBlock*, DirtyState> in_dirty;
      std::unordered_map<const llvm::BasicBlock*, DirtyState> out_dirty;
      in_dirty[entry] = DirtyState{};

      bool changed = true;
      while (changed) {
        changed = false;
        for (const llvm::BasicBlock* bb : rpo_blocks) {
          DirtyState cur_in;
          if (bb != entry) {
            for (const llvm::BasicBlock* pred : llvm::predecessors(bb)) {
              if (!reachable.contains(pred)) continue;
              const auto& pout = out_dirty[pred];
              cur_in.tainted_dynamic = cur_in.tainted_dynamic || pout.tainted_dynamic;
              if (!cur_in.tainted_dynamic) {
                cur_in.intervals = union_intervals(cur_in.intervals, pout.intervals);
                if (cur_in.intervals.size() > 256) {
                  cur_in.tainted_dynamic = true;
                  cur_in.intervals.clear();
                }
              } else {
                cur_in.intervals.clear();
              }
            }
          }
          if (!(cur_in == in_dirty[bb])) {
            in_dirty[bb] = cur_in;
            changed = true;
          }
          DirtyState cur_out = cur_in;
          for (const llvm::Instruction& I : *bb) {
            auto it = inst_map.find(&I);
            if (it == inst_map.end()) continue;
            for (const MemoryAccess* a : it->second) {
              apply_dirty_access(cur_out, a);
            }
          }
          if (!(cur_out == out_dirty[bb])) {
            out_dirty[bb] = std::move(cur_out);
            changed = true;
          }
        }
      }

      bool saw_ret = false;
      for (const llvm::BasicBlock* bb : rpo_blocks) {
        if (!llvm::isa<llvm::ReturnInst>(bb->getTerminator())) continue;
        saw_ret = true;
        const auto& st = out_dirty[bb];
        if (st.tainted_dynamic || !st.intervals.empty()) {
          all_zeroed_on_exit = false;
          break;
        }
      }
      if (!saw_ret) {
        all_zeroed_on_exit = false;
      }
    }
  }

  cluster.info.written_before_read = any_load_func && all_written_before_read;
  cluster.info.restored_or_zeroed_on_exit = any_write_func && all_zeroed_on_exit;
}

void classify_cluster(GlobalMemoryCluster& c) {
  const std::string base_hex = format_hex(c.base_va);
  const std::string size_hex = format_hex(c.size_bytes);

  if (c.atomic_count > 0 && c.size_bytes <= 16) {
    c.classification = "atomic_lock";
    c.suggestion = "Use MemoryArena(\"arena\", base_va=" + base_hex + ", size=" + size_hex +
                   ", thread_private=True) for lock word / owner tag.";
    return;
  }

  if (c.store_count == 0 && c.atomic_count == 0 && (c.mutability == "constant" || c.distinct_offsets >= 2)) {
    c.classification = "readonly_table";
    if (c.mutability != "constant") {
      c.suggestion = "Call overlay.mark_const(" + base_hex + ", " + size_hex + ") then run fold_luts.";
    } else {
      c.suggestion = "Constant range in overlay; ready for fold_luts.";
    }
    return;
  }

  if ((c.store_count > 0 || c.atomic_count > 0) && !c.escapes_to_call &&
      (c.atomic_count > 0 || c.written_before_read || c.restored_or_zeroed_on_exit || c.distinct_offsets >= 2)) {
    c.classification = "arena_candidate";
    c.suggestion = "Use MemoryArena(\"arena\", base_va=" + base_hex + ", size=" + size_hex + ", thread_private=True).";
    return;
  }

  c.classification = "shared_global";
  if (c.escapes_to_call) {
    c.suggestion = "Pointer escapes to external call; treat as shared global memory.";
  } else if (c.store_count == 0 && c.atomic_count == 0) {
    c.suggestion = "Single read-only global access; mark constant in overlay if immutable.";
  } else {
    c.suggestion = "Mutable global memory; verify whether caller-visible before cloning into a MemoryArena.";
  }
}

}  // namespace

std::vector<GlobalMemoryCluster> inspect_global_memory(const llvm::Module& mod, Arch arch, const OverlayMap* overlay,
                                                       uint64_t cluster_gap_bytes) {
  const llvm::DataLayout& dl = mod.getDataLayout();
  std::vector<MemoryAccess> accesses;

  for (const llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;
    for (const llvm::BasicBlock& BB : F) {
      for (const llvm::Instruction& I : BB) {
        if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (ld->getPointerAddressSpace() != kTargetAS) continue;
          const uint64_t bytes = fixed_store_bytes(dl, ld->getType());
          record_ptr_access(ld->getPointerOperand(), bytes, false, AccessKind::Load, false, false, F, I, dl, arch,
                            overlay, accesses);
        } else if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (st->getPointerAddressSpace() != kTargetAS) continue;
          const uint64_t bytes = fixed_store_bytes(dl, st->getValueOperand()->getType());
          const bool zero = is_zero_value(st->getValueOperand());
          record_ptr_access(st->getPointerOperand(), bytes, false, AccessKind::Store, zero, true, F, I, dl, arch,
                            overlay, accesses);
        } else if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
          if (cx->getPointerAddressSpace() != kTargetAS) continue;
          const uint64_t bytes = fixed_store_bytes(dl, cx->getCompareOperand()->getType());
          record_ptr_access(cx->getPointerOperand(), bytes, false, AccessKind::Atomic, false, false, F, I, dl, arch,
                            overlay, accesses);
        } else if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          if (rmw->getPointerAddressSpace() != kTargetAS) continue;
          const uint64_t bytes = fixed_store_bytes(dl, rmw->getValOperand()->getType());
          const bool zero = (rmw->getOperation() == llvm::AtomicRMWInst::Xchg) && is_zero_value(rmw->getValOperand());
          record_ptr_access(rmw->getPointerOperand(), bytes, false, AccessKind::Atomic, zero, false, F, I, dl, arch,
                            overlay, accesses);
        } else if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(&I)) {
          uint64_t len = 1;
          bool dynamic_len = true;
          if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(mi->getLength());
              ci && ci->getValue().getActiveBits() <= 64) {
            len = ci->getZExtValue();
            if (len == 0) continue;
            dynamic_len = false;
          }
          if (const auto* ms = llvm::dyn_cast<llvm::MemSetInst>(mi)) {
            if (ms->getDestAddressSpace() == kTargetAS) {
              const bool zero = is_zero_value(ms->getValue());
              record_ptr_access(ms->getRawDest(), len, dynamic_len, AccessKind::Store, zero, true, F, I, dl, arch,
                                overlay, accesses);
            }
          } else if (const auto* mt = llvm::dyn_cast<llvm::MemTransferInst>(mi)) {
            if (mt->getDestAddressSpace() == kTargetAS) {
              record_ptr_access(mt->getRawDest(), len, dynamic_len, AccessKind::Store, false, true, F, I, dl, arch,
                                overlay, accesses);
            }
            if (mt->getSourceAddressSpace() == kTargetAS) {
              record_ptr_access(mt->getRawSource(), len, dynamic_len, AccessKind::Load, false, false, F, I, dl, arch,
                                overlay, accesses);
            }
          }
        }
      }
    }
  }

  if (accesses.empty()) return {};

  std::vector<size_t> order(accesses.size());
  for (size_t i = 0; i < accesses.size(); ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const auto& lhs = accesses[a];
    const auto& rhs = accesses[b];
    if (lhs.mutability != rhs.mutability) return lhs.mutability < rhs.mutability;
    if (lhs.region_name != rhs.region_name) return lhs.region_name < rhs.region_name;
    if (lhs.start_va != rhs.start_va) return lhs.start_va < rhs.start_va;
    return lhs.end_va < rhs.end_va;
  });

  std::vector<ClusterAccum> clusters;
  for (size_t idx : order) {
    const MemoryAccess& acc = accesses[idx];
    bool merge = false;
    if (!clusters.empty()) {
      const GlobalMemoryCluster& cur = clusters.back().info;
      const bool same_region = (cur.mutability == acc.mutability) && (cur.region_name == acc.region_name);
      const bool within_gap = (acc.start_va <= cur.end_va) || ((acc.start_va - cur.end_va) <= cluster_gap_bytes);
      merge = same_region && within_gap;
    }

    if (!merge) {
      ClusterAccum next;
      next.info.base_va = acc.start_va;
      next.info.end_va = acc.end_va;
      next.info.region_name = acc.region_name;
      next.info.mutability = acc.mutability;
      clusters.push_back(std::move(next));
    }

    ClusterAccum& c = clusters.back();
    c.info.end_va = std::max(c.info.end_va, acc.end_va);
    if (acc.kind == AccessKind::Load) ++c.info.load_count;
    else if (acc.kind == AccessKind::Store) ++c.info.store_count;
    else ++c.info.atomic_count;
    if (acc.is_exact_const) c.distinct_const_vas.insert(acc.const_va);
    if (acc.has_dynamic_offset) c.info.has_dynamic_offset = true;
    c.access_indices.push_back(idx);
  }

  // Track pointer escapes to non-intrinsic call and invoke sites.
  for (const llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;
    for (const llvm::BasicBlock& BB : F) {
      for (const llvm::Instruction& I : BB) {
        const auto* call = llvm::dyn_cast<llvm::CallBase>(&I);
        if (!call || llvm::isa<llvm::IntrinsicInst>(call)) continue;
        if (const llvm::Function* callee = call->getCalledFunction()) {
          if (karyo::intrinsics::classify(callee->getName()) != karyo::intrinsics::Kind::None) continue;
        }
        for (const llvm::Use& arg : call->args()) {
          auto range = extract_call_arg_range(arg.get(), dl, arch, overlay);
          if (!range) continue;
          const auto [lo, hi] = *range;
          for (ClusterAccum& c : clusters) {
            if (lo < c.info.end_va && c.info.base_va < hi) {
              c.info.escapes_to_call = true;
            }
          }
        }
      }
    }
  }

  std::vector<GlobalMemoryCluster> result;
  result.reserve(clusters.size());
  for (ClusterAccum& c : clusters) {
    c.info.size_bytes = c.info.end_va - c.info.base_va;
    c.info.distinct_offsets = static_cast<uint32_t>(c.distinct_const_vas.size());
    compute_lifetime_signals(c, accesses);
    classify_cluster(c.info);
    result.push_back(std::move(c.info));
  }

  std::sort(result.begin(), result.end(),
            [](const GlobalMemoryCluster& a, const GlobalMemoryCluster& b) { return a.base_va < b.base_va; });
  return result;
}

}  // namespace karyo::ir
