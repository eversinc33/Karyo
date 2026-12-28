#include "site_mem_bundle.hpp"

#include <karyo/intrinsics.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Instructions.h>

#include <algorithm>
#include <limits>
#include <set>
#include <unordered_set>

namespace karyo::concolic {
namespace {

bool is_valid_bundle_width(uint32_t w) {
  return w == 1 || w == 2 || w == 4 || w == 8;
}

bool overlaps_fresh_stack_arena(const EvalWalkEnv& env, VA va, uint64_t len) {
  if (len == 0 || !env.opts().fresh_stack) return false;
  const int sidx = env.stack_alloca_idx();
  if (sidx < 0 || static_cast<size_t>(sidx) >= env.arenas().size()) return false;
  const auto& sar = env.arenas()[static_cast<size_t>(sidx)];
  if (sar.size == 0 || sar.base_va > std::numeric_limits<VA>::max() - sar.size) return false;
  const VA slo = sar.base_va;
  const VA shi = sar.base_va + sar.size;
  const VA vhi = (va > std::numeric_limits<VA>::max() - len) ? std::numeric_limits<VA>::max() : (va + len);
  return va < shi && vhi > slo;
}

void collect_fixed_mem_exprs(const std::shared_ptr<StateExpr>& e, uint32_t ptr_bytes, uint64_t ptr_mask,
                             std::set<std::pair<VA, uint32_t>>& out, int depth = 0) {
  if (!e || depth > 32) return;
  if (e->kind == StateExprKind::Mem && e->lhs && e->lhs->kind == StateExprKind::Const) {
    const uint32_t w = (e->byte_width == 0) ? ptr_bytes : e->byte_width;
    if (is_valid_bundle_width(w)) {
      const VA va = e->lhs->imm & ptr_mask;
      if (va <= std::numeric_limits<VA>::max() - w) {
        out.emplace(va, w);
      }
    }
    return;
  }
  collect_fixed_mem_exprs(e->lhs, ptr_bytes, ptr_mask, out, depth + 1);
  collect_fixed_mem_exprs(e->rhs, ptr_bytes, ptr_mask, out, depth + 1);
}

std::optional<std::pair<VA, uint32_t>> extract_fixed_mem_root(const std::shared_ptr<StateExpr>& e, uint32_t ptr_bytes,
                                                              uint64_t ptr_mask, bool require_at_least_ptr) {
  if (!e || e->kind != StateExprKind::Mem || !e->lhs || e->lhs->kind != StateExprKind::Const) return std::nullopt;
  const uint32_t w = (e->byte_width == 0) ? ptr_bytes : e->byte_width;
  if (!is_valid_bundle_width(w)) return std::nullopt;
  if (require_at_least_ptr && w < ptr_bytes) return std::nullopt;
  const VA va = e->lhs->imm & ptr_mask;
  if (va > std::numeric_limits<VA>::max() - w) return std::nullopt;
  return std::make_pair(va, w);
}

std::optional<uint64_t> read_le_from_map(const std::map<VA, uint8_t>& bytes, VA base, uint32_t width) {
  if (width == 0 || width > 8 || base > std::numeric_limits<VA>::max() - width) return std::nullopt;
  uint64_t out = 0;
  for (uint32_t i = 0; i < width; ++i) {
    auto it = bytes.find(base + i);
    if (it == bytes.end()) return std::nullopt;
    out |= static_cast<uint64_t>(it->second) << (i * 8u);
  }
  return out;
}

bool range_is_free(const std::unordered_set<VA>& occupied, VA va, uint32_t w) {
  for (uint32_t b = 0; b < w; ++b) {
    if (occupied.contains(va + b)) return false;
  }
  return true;
}

void mark_occupied(std::unordered_set<VA>& occupied, VA va, uint32_t w) {
  for (uint32_t b = 0; b < w; ++b)
    occupied.insert(va + b);
}

}  // namespace

bool is_fixed_mem_key_range(const EvalWalkEnv& env, VA va, uint64_t len) {
  if (len == 0 || va > std::numeric_limits<VA>::max() - len) return false;
  if (overlaps_fresh_stack_arena(env, va, len)) return false;
  const uint32_t pb = env.ptr_bytes();
  const unsigned pbits = env.ptr_bits();
  const uint64_t ptr_mask = (pbits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << pbits) - 1);
  std::set<std::pair<VA, uint32_t>> key_set;
  const auto& nk = env.opts().node_key;
  collect_fixed_mem_exprs(nk.vpc_expr, pb, ptr_mask, key_set);
  for (const auto& ke : nk.key_exprs) {
    collect_fixed_mem_exprs(ke, pb, ptr_mask, key_set);
  }
  const VA vhi = va + len;
  for (const auto& [kva, kw] : key_set) {
    if (va >= kva && vhi <= kva + kw) return true;
  }
  return false;
}

SiteMemBundlePlan collect_site_mem_bundle_slots(const EvalWalkEnv& env, const EvalWalk& walk,
                                                const std::vector<uint32_t>& rpo) {
  SiteMemBundlePlan plan;
  const uint32_t pb = env.ptr_bytes();
  const unsigned pbits = env.ptr_bits();
  const uint64_t ptr_mask = (pbits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << pbits) - 1);

  std::set<std::pair<VA, uint32_t>> key_set;
  const auto& nk = env.opts().node_key;
  collect_fixed_mem_exprs(nk.vpc_expr, pb, ptr_mask, key_set);
  for (const auto& ke : nk.key_exprs) {
    collect_fixed_mem_exprs(ke, pb, ptr_mask, key_set);
  }

  std::unordered_set<VA> occupied;
  for (const auto& [kva, kw] : key_set) {
    if (overlaps_fresh_stack_arena(env, kva, kw)) continue;
    if (!range_is_free(occupied, kva, kw)) continue;
    mark_occupied(occupied, kva, kw);
    plan.key_slots.emplace_back(kva, kw);
  }

  if (!env.opts().indirect.recover_regs || !is_valid_bundle_width(pb)) return plan;

  const int sidx = env.stack_alloca_idx();
  const auto& graph = walk.graph();
  const auto& nodes = walk.nodes();

  // Prefer the smallest concrete access width observed at each byte inside non-stack arenas so
  // packed sub-qword VM context fields (e.g. `i32`/`i8` adjacent to symbolic bytes) fold to pure
  // `ConstantInt` without overlapping wider loads.
  std::map<VA, uint32_t> min_width_at_va;
  auto record_access = [&](VA va, uint32_t sz) {
    if (!is_valid_bundle_width(sz)) return;
    const int aidx = env.find_arena_index(va, sz);
    if (aidx < 0 || aidx == sidx) return;
    if (overlaps_fresh_stack_arena(env, va, sz)) return;
    auto it = min_width_at_va.find(va);
    if (it == min_width_at_va.end() || sz < it->second) {
      min_width_at_va[va] = sz;
    }
  };

  for (uint32_t nid : rpo) {
    if (nid >= nodes.size() || walk.is_pending(nid)) continue;
    for (const EvalEffect& eff : nodes[nid].effects) {
      if (eff.kind != EvalEffect::Kind::Store && eff.kind != EvalEffect::Kind::Load &&
          eff.kind != EvalEffect::Kind::AtomicRmw && eff.kind != EvalEffect::Kind::AtomicCmpXchg) {
        continue;
      }
      if (auto cva = graph.constant_of(eff.addr)) {
        record_access(*cva & ptr_mask, eff.size);
      }
    }
  }

  // Greedily pick non-overlapping slots, narrower first so adjacent packed fields stay disjoint.
  std::vector<std::pair<VA, uint32_t>> cand(min_width_at_va.begin(), min_width_at_va.end());
  std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second < b.second;
    return a.first < b.first;
  });
  for (const auto& [sva, sw] : cand) {
    if (plan.arena_slots.size() >= 256) break;
    if (!range_is_free(occupied, sva, sw)) continue;
    mark_occupied(occupied, sva, sw);
    plan.arena_slots.emplace_back(sva, sw);
  }
  std::sort(plan.arena_slots.begin(), plan.arena_slots.end());
  return plan;
}

void append_site_mem_bundle(const EvalWalkEnv& env, const WalkOpenIndirect& site, const SiteMemBundlePlan& plan,
                            const std::vector<llvm::AllocaInst*>& arena_allocas, llvm::IRBuilder<>& ir,
                            llvm::SmallVectorImpl<llvm::OperandBundleDef>& bundles) {
  if (plan.key_slots.empty() && plan.arena_slots.empty()) return;

  constexpr size_t kMaxSiteMemSlots = 256;
  std::vector<std::pair<VA, uint32_t>> chosen;
  std::unordered_set<VA> occupied;

  auto try_add = [&](VA va, uint32_t w) {
    if (chosen.size() >= kMaxSiteMemSlots || !is_valid_bundle_width(w)) return;
    if (overlaps_fresh_stack_arena(env, va, w)) return;
    if (!range_is_free(occupied, va, w)) return;
    if (site.state_snapshot.read_known_mem(va, w).has_value()) return;
    mark_occupied(occupied, va, w);
    chosen.emplace_back(va, w);
  };

  for (const auto& [va, w] : plan.key_slots) {
    try_add(va, w);
  }
  if (env.opts().indirect.recover_regs) {
    for (const auto& [va, w] : plan.arena_slots) {
      try_add(va, w);
    }
  }
  if (chosen.empty()) return;

  llvm::LLVMContext& ctx = ir.getContext();
  llvm::Type* i8_ty = llvm::Type::getInt8Ty(ctx);
  llvm::Type* iptr_ty = llvm::Type::getIntNTy(ctx, env.ptr_bits());
  llvm::PointerType* target_ptr_ty = llvm::PointerType::get(ctx, 1);
  const auto& arenas = env.arenas();

  std::vector<llvm::Value*> mem_args;
  mem_args.reserve(chosen.size() * 3);
  for (const auto& [va, w] : chosen) {
    llvm::Value* ptr = nullptr;
    const int aidx = env.find_arena_index(va, w);
    if (aidx >= 0 && aidx != env.stack_alloca_idx() && static_cast<size_t>(aidx) < arena_allocas.size() &&
        arena_allocas[static_cast<size_t>(aidx)]) {
      const uint64_t off = va - arenas[static_cast<size_t>(aidx)].base_va;
      ptr = ir.CreateInBoundsGEP(i8_ty, arena_allocas[static_cast<size_t>(aidx)], ir.getInt64(off));
    } else {
      ptr = ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, va), target_ptr_ty);
    }
    llvm::Type* val_ty = llvm::Type::getIntNTy(ctx, w * 8u);
    llvm::Value* ld = ir.CreateAlignedLoad(val_ty, ptr, llvm::Align(1));
    mem_args.push_back(ir.getInt64(va));
    mem_args.push_back(ir.getInt32(w));
    mem_args.push_back(ld);
  }
  bundles.emplace_back(std::string(intrinsics::kBundleSiteMem), mem_args);
}

bool probe_site_mem_bundle_call(const llvm::CallInst* call, uint64_t sid, const llvm::DataLayout& dl,
                                ProbedMemBundleMap& out_bytes) {
  if (!call || !dl.isLittleEndian()) return false;
  const auto mem_b = call->getOperandBundle(intrinsics::kBundleSiteMem);
  if (!mem_b || (mem_b->Inputs.size() % 3) != 0) return false;

  std::unordered_set<VA> seen_vas;
  for (size_t idx = 0; idx + 2 < mem_b->Inputs.size(); idx += 3) {
    const auto* va_ci = llvm::dyn_cast<llvm::ConstantInt>(mem_b->Inputs[idx].get());
    const auto* w_ci = llvm::dyn_cast<llvm::ConstantInt>(mem_b->Inputs[idx + 1].get());
    if (!va_ci || va_ci->getBitWidth() > 64 || !w_ci || w_ci->getBitWidth() > 32) continue;
    const VA va = va_ci->getZExtValue();
    const uint32_t w = static_cast<uint32_t>(w_ci->getZExtValue());
    if (!is_valid_bundle_width(w) || va > std::numeric_limits<VA>::max() - w) continue;

    // Strictly require exact `ConstantInt` (never `UndefValue`/`PoisonValue` or `computeKnownBits`
    // over `nuw`/`nsw`/`PHINode`/memory ops) so recovered bytes are unconditionally sound.
    const auto* val_ci = llvm::dyn_cast<llvm::ConstantInt>(mem_b->Inputs[idx + 2].get());
    const bool ok_const = (val_ci && val_ci->getBitWidth() == w * 8u);
    for (uint32_t b = 0; b < w; ++b) {
      const VA bva = va + b;
      ProbedMemByte& entry = out_bytes[{sid, bva}];
      if (!seen_vas.insert(bva).second) {
        entry.valid = false;
        entry.val.reset();
        continue;
      }
      if (!entry.valid) continue;
      if (!ok_const) {
        entry.valid = false;
        entry.val.reset();
        continue;
      }
      const uint8_t bv = static_cast<uint8_t>(val_ci->getValue().extractBitsAsZExtValue(8, b * 8u));
      if (!entry.val.has_value()) {
        entry.val = bv;
        entry.seen_count = 1;
      } else if (*entry.val == bv) {
        ++entry.seen_count;
      } else {
        entry.valid = false;
        entry.val.reset();
      }
    }
  }
  return true;
}

void finalize_probed_mem_bundle(const EvalWalk& walk, const ProbedMemBundleMap& probed,
                                const std::unordered_map<uint64_t, uint32_t>& site_instance_count,
                                std::map<uint64_t, std::map<VA, uint8_t>>& out_valid_mem) {
  for (const auto& [key, entry] : probed) {
    const auto [sid, va] = key;
    auto cit = site_instance_count.find(sid);
    if (cit == site_instance_count.end() || cit->second == 0) continue;
    if (!entry.valid || !entry.val.has_value() || entry.seen_count != cit->second) continue;
    const WalkNode* sn = walk.find_site_node(sid);
    if (!sn || !sn->term.open_site) continue;
    if (sn->term.open_site->state_snapshot.read_known_mem(va, 1).has_value()) continue;
    auto& dst = out_valid_mem[sid];
    auto [it, ins] = dst.emplace(va, *entry.val);
    if (!ins && it->second != *entry.val) {
      dst.erase(it);
    }
  }
}

void recover_probed_site_mem_bytes(
    const EvalWalkEnv& env, EvalWalk& walk, uint64_t sid, const std::map<VA, uint8_t>& bytes, bool any_target_compat,
    const std::vector<uint32_t>& all_compat_ancs,
    const std::function<bool(const std::vector<uint32_t>&, VA, uint8_t)>& matches_compat_byte) {
  const WalkNode* sn = walk.find_site_node(sid);
  if (!sn || !sn->term.open_site || bytes.empty()) return;

  std::unordered_set<VA> allowed_key_vas;
  if (any_target_compat && !all_compat_ancs.empty()) {
    const uint32_t pb = env.ptr_bytes();
    const unsigned pbits = env.ptr_bits();
    const uint64_t ptr_mask = (pbits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << pbits) - 1);
    const auto& nk = env.opts().node_key;
    const auto& nodes = walk.nodes();

    if (auto vpc_slot = extract_fixed_mem_root(nk.vpc_expr, pb, ptr_mask, /*require_at_least_ptr=*/true)) {
      if (auto rec = read_le_from_map(bytes, vpc_slot->first, vpc_slot->second)) {
        const VA full_val = *rec;
        const bool distinct_all =
            full_val != 0 && std::all_of(all_compat_ancs.begin(), all_compat_ancs.end(),
                                         [&](uint32_t aid) { return nodes[aid].key.base.vpc != full_val; });
        const bool match_all =
            full_val != 0 && std::all_of(all_compat_ancs.begin(), all_compat_ancs.end(),
                                         [&](uint32_t aid) { return nodes[aid].key.base.vpc == full_val; });
        if (distinct_all || match_all) {
          for (uint32_t i = 0; i < vpc_slot->second; ++i)
            allowed_key_vas.insert(vpc_slot->first + i);
        }
      }
    }
    for (uint32_t kidx = 0; kidx < nk.key_exprs.size(); ++kidx) {
      if (auto ke_slot = extract_fixed_mem_root(nk.key_exprs[kidx], pb, ptr_mask, /*require_at_least_ptr=*/false)) {
        if (auto rec = read_le_from_map(bytes, ke_slot->first, ke_slot->second)) {
          // Compare full `ke_slot->second`-byte value (matching `StateExpr::eval` width on x86-32 and x86-64).
          const uint64_t full_val = *rec;
          const bool distinct_all = std::all_of(all_compat_ancs.begin(), all_compat_ancs.end(), [&](uint32_t aid) {
            const auto& akv = nodes[aid].key.base.key_expr_vals;
            return std::none_of(akv.begin(), akv.end(),
                                [&](const auto& p) { return p.first == kidx && p.second == full_val; });
          });
          if (distinct_all) {
            for (uint32_t i = 0; i < ke_slot->second; ++i)
              allowed_key_vas.insert(ke_slot->first + i);
          }
        }
      }
    }
  }

  VA run_va = 0;
  std::vector<uint8_t> run_bytes;
  auto flush_run = [&]() {
    if (!run_bytes.empty()) {
      walk.recover_site_mem(sid, run_va, run_bytes);
      run_bytes.clear();
    }
  };
  for (const auto& [va, byte_val] : bytes) {
    if (any_target_compat && !allowed_key_vas.contains(va) && !matches_compat_byte(all_compat_ancs, va, byte_val)) {
      flush_run();
      continue;
    }
    if (sn->term.open_site->state_snapshot.read_known_mem(va, 1).has_value()) {
      flush_run();
      continue;
    }
    if (run_bytes.empty()) {
      run_va = va;
      run_bytes.push_back(byte_val);
    } else if (va == run_va + run_bytes.size()) {
      run_bytes.push_back(byte_val);
    } else {
      flush_run();
      run_va = va;
      run_bytes.push_back(byte_val);
    }
  }
  flush_run();
}

}  // namespace karyo::concolic
