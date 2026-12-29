#include "eval_walk.hpp"

#include <karyo/intrinsics.hpp>

#include <algorithm>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::concolic {

namespace {

std::string resolve_compact_reg_name(const EvalRegLayout& layout, uint64_t compact_off) {
  for (const auto& cr : layout.compact_regs()) {
    if (cr.compact_off == compact_off) return cr.name;
  }
  for (const auto& cr : layout.compact_regs()) {
    if (compact_off >= cr.compact_off && compact_off < cr.compact_off + cr.size) return cr.name;
  }
  std::ostringstream oss;
  oss << "reg_0x" << std::hex << compact_off;
  return oss.str();
}

}  // namespace

ConcolicWalkProfile build_walk_profile(const EvalWalk& walk, const EvalWalkEnv& env, const ConcolicReport& rep,
                                       const std::vector<uint8_t>& reachable, bool hit_refine_block_cap) {
  ConcolicWalkProfile profile;

  std::unordered_set<VA> unknown_vas;
  std::unordered_set<std::string> unknown_syms;
  for (const UnknownApiDiagnostic& diag : rep.unknown_apis) {
    if (diag.synth_va != 0) unknown_vas.insert(diag.synth_va);
    if (diag.iat_va != 0) unknown_vas.insert(diag.iat_va);
    if (!diag.name.empty()) {
      unknown_syms.insert(diag.name);
      unknown_syms.insert(intrinsics::kSymIatPrefix.str() + diag.name);
      if (!diag.dll.empty()) unknown_syms.insert(diag.dll + "!" + diag.name);
    }
  }

  struct LoopHeaderAgg {
    uint32_t revisit_count = 0;
    std::set<std::string> widened_regs;
    std::unordered_set<uint64_t> widened_mem_slots;
    std::set<std::string> candidate_vips;
  };

  std::unordered_map<VA, WalkHotVa> hot_by_va;
  std::unordered_map<VA, LoopHeaderAgg> loop_by_va;
  std::unordered_map<VA, std::pair<VA, bool>> va_vpc_seen;
  std::unordered_set<VA> per_va_capped_vas;
  std::map<std::pair<VA, std::string>, WalkExternalCallSummary> call_by_key;

  for (const WalkNode& n : walk.nodes()) {
    if (n.dead || n.id >= reachable.size() || !reachable[n.id] || walk.is_pending(n.id)) continue;
    ++profile.total_live_nodes;
    if (n.term.kind == WalkTerminator::Kind::Unexplored && n.term.unexplored_reason == "max_nodes_per_va_cap") {
      per_va_capped_vas.insert(n.addr);
    }

    auto [vit, vins] = va_vpc_seen.emplace(n.addr, std::make_pair(n.key.base.vpc, false));
    if (!vins && vit->second.first != n.key.base.vpc) vit->second.second = true;

    auto& hv = hot_by_va[n.addr];
    hv.va = n.addr;
    ++hv.node_count;
    hv.total_revisits += n.revisit_count;
    hv.max_splits = std::max(hv.max_splits, n.key.base.split_id);
    hv.is_loop_header = hv.is_loop_header || n.is_loop_header;

    if (n.is_loop_header) {
      ++profile.loop_header_count;
      auto& la = loop_by_va[n.addr];
      la.revisit_count += n.revisit_count;
      for (const WalkMerge& m : n.merges) {
        if (!m.memory) la.widened_regs.insert(resolve_compact_reg_name(env.layout(), m.at));
        else la.widened_mem_slots.insert(m.at);
      }
    }

    if (n.call.has_value()) {
      const WalkCall& wc = *n.call;
      const auto key = std::make_pair(wc.target_va, wc.symbol);
      auto [cit, inserted] = call_by_key.try_emplace(key);
      WalkExternalCallSummary& cs = cit->second;
      if (inserted) {
        cs.target_va = wc.target_va;
        cs.symbol_name = wc.symbol;
        cs.abi_known = true;
        cs.preserves_const_overlay = true;
      }
      ++cs.call_count;
      cs.preserves_const_overlay = cs.preserves_const_overlay && (!wc.is_indirect && !wc.clobber_constant_memory);
      if ((wc.target_va != 0 && unknown_vas.contains(wc.target_va)) ||
          (!wc.symbol.empty() && unknown_syms.contains(wc.symbol))) {
        cs.abi_known = false;
      }
    }
  }

  auto pick_best_va = [&](auto metric) -> VA {
    bool found = false;
    VA best_va = 0;
    uint64_t best_val = 0;
    for (const auto& [va, hv] : hot_by_va) {
      const uint64_t val = static_cast<uint64_t>(metric(hv));
      if (!found || val > best_val || (val == best_val && va < best_va)) {
        found = true;
        best_va = va;
        best_val = val;
      }
    }
    return best_va;
  };

  if (!per_va_capped_vas.empty()) {
    profile.budget_hit = "max_nodes_per_va";
    VA best_va = 0;
    uint32_t best_cnt = 0;
    for (VA va : per_va_capped_vas) {
      const uint32_t cnt = hot_by_va[va].node_count;
      if (best_va == 0 || cnt > best_cnt || (cnt == best_cnt && va < best_va)) {
        best_va = va;
        best_cnt = cnt;
      }
    }
    profile.budget_hit_va = best_va;
  } else if (rep.max_nodes_hits > 0) {
    profile.budget_hit = "max_nodes";
    profile.budget_hit_va = pick_best_va([](const WalkHotVa& hv) { return hv.node_count; });
  } else if (rep.revisit_cap_hits > 0) {
    profile.budget_hit = "max_node_revisits";
    profile.budget_hit_va = pick_best_va([](const WalkHotVa& hv) { return hv.total_revisits; });
  } else if (rep.split_cap_hits > 0) {
    profile.budget_hit = "max_node_splits";
    profile.budget_hit_va = pick_best_va([](const WalkHotVa& hv) { return hv.max_splits; });
  } else if (hit_refine_block_cap) {
    profile.budget_hit = "max_refine_blocks";
  }

  profile.hot_vas.reserve(hot_by_va.size());
  for (auto& [_, hv] : hot_by_va)
    profile.hot_vas.push_back(hv);
  std::sort(profile.hot_vas.begin(), profile.hot_vas.end(), [](const WalkHotVa& a, const WalkHotVa& b) {
    const uint64_t sa = static_cast<uint64_t>(a.node_count) + a.total_revisits;
    const uint64_t sb = static_cast<uint64_t>(b.node_count) + b.total_revisits;
    if (sa != sb) return sa > sb;
    return a.va < b.va;
  });
  constexpr size_t kMaxHotVas = 24;
  if (profile.hot_vas.size() > kMaxHotVas) profile.hot_vas.resize(kMaxHotVas);

  // Key-dimension cardinality breakdown for top hot VAs + candidate-VIP hints for loop headers.
  struct HotKeyAgg {
    std::set<uint64_t> vpcs, rsps;
    std::set<std::pair<bool, uint64_t>> toss, custom_keys;
    std::set<uint32_t> splits;
    std::set<uint8_t> btags;
    std::set<std::vector<VA>> call_stacks;
    std::set<std::vector<std::pair<uint32_t, uint64_t>>> key_exprs, reg_ranges;
    std::set<std::vector<std::pair<VA, uint64_t>>> disp_stacks;
  };
  std::unordered_map<VA, size_t> hot_idx;
  for (size_t i = 0; i < profile.hot_vas.size(); ++i)
    hot_idx[profile.hot_vas[i].va] = i;
  std::vector<HotKeyAgg> hot_aggs(profile.hot_vas.size());

  const uint32_t pb = env.ptr_bytes();
  for (const WalkNode& n : walk.nodes()) {
    if (n.dead || n.id >= reachable.size() || !reachable[n.id] || walk.is_pending(n.id)) continue;
    if (auto it = hot_idx.find(n.addr); it != hot_idx.end()) {
      auto& hv = profile.hot_vas[it->second];
      auto& ag = hot_aggs[it->second];
      const ConcolicNodeKey& k = n.key.base;
      ag.vpcs.insert(k.vpc);
      if (k.vpc == 0) ++hv.zero_vpc_nodes;
      else if (!env.image().is_mapped(k.vpc)) ++hv.out_of_image_vpc_nodes;
      ag.rsps.insert(k.rsp);
      ag.toss.emplace(k.has_tos, k.has_tos ? k.tos : 0);
      ag.call_stacks.insert(k.call_stack);
      ag.custom_keys.emplace(k.has_custom_key, k.has_custom_key ? k.custom_key : 0);
      ag.key_exprs.insert(k.key_expr_vals);
      ag.reg_ranges.insert(k.reg_range_vals);
      ag.disp_stacks.insert(k.disp_stack_vals);
      ag.splits.insert(k.split_id);
      ag.btags.insert(k.branch_tag);
    }
    if (n.is_loop_header && !va_vpc_seen[n.addr].second) {
      auto& la = loop_by_va[n.addr];
      for (size_t mi = 0; mi < n.merges.size(); ++mi) {
        const WalkMerge& m = n.merges[mi];
        if (m.size != pb || m.is_stack_ptr) continue;
        std::set<uint64_t> cvals;
        bool all_mapped = true;
        bool has_non_const_backedge = false;
        for (const WalkIncoming& inc : n.incoming) {
          if (mi >= inc.merge_values.size()) continue;
          if (auto cv = walk.graph().constant_of(inc.merge_values[mi])) {
            if (!env.image().is_mapped(*cv)) {
              all_mapped = false;
              break;
            }
            cvals.insert(*cv);
          } else if (inc.is_back_edge) {
            has_non_const_backedge = true;
          }
        }
        if (all_mapped && (cvals.size() >= 2 || (!cvals.empty() && has_non_const_backedge))) {
          if (!m.memory) {
            la.candidate_vips.insert(resolve_compact_reg_name(env.layout(), m.at));
          } else {
            std::ostringstream oss;
            const auto& opts = env.opts();
            if (opts.fresh_stack && m.at >= opts.stack_base && m.at < opts.stack_top) {
              oss << "[stack-0x" << std::hex << (opts.stack_top - m.at) << "]";
            } else {
              oss << "[mem:0x" << std::hex << m.at << "]";
            }
            la.candidate_vips.insert(oss.str());
          }
        }
      }
    }
  }
  for (size_t i = 0; i < profile.hot_vas.size(); ++i) {
    auto& hv = profile.hot_vas[i];
    const auto& ag = hot_aggs[i];
    hv.distinct_vpc = static_cast<uint32_t>(ag.vpcs.size());
    for (uint64_t v : ag.vpcs) {
      if (v != 0 && !env.image().is_mapped(v) && hv.sample_vpcs.size() < 4) hv.sample_vpcs.push_back(v);
    }
    for (uint64_t v : ag.vpcs) {
      if (v != 0 && env.image().is_mapped(v) && hv.sample_vpcs.size() < 4) hv.sample_vpcs.push_back(v);
    }
    const std::pair<const char*, size_t> dims[] = {
        {"vpc", ag.vpcs.size()},
        {"rsp", ag.rsps.size()},
        {"reg_range", ag.reg_ranges.size()},
        {"disp_stack", ag.disp_stacks.size()},
        {"key_expr", ag.key_exprs.size()},
        {"call_stack", ag.call_stacks.size()},
        {"tos", ag.toss.size()},
        {"custom_key", ag.custom_keys.size()},
        {"split_id", ag.splits.size()},
        {"branch_tag", ag.btags.size()},
    };
    uint32_t best = 1;
    for (const auto& [name, cnt] : dims) {
      if (cnt > 1) {
        hv.key_dim_counts[name] = static_cast<uint32_t>(cnt);
        if (cnt > best) {
          best = static_cast<uint32_t>(cnt);
          hv.dominant_key_dim = name;
        }
      }
    }
  }

  profile.loop_headers.reserve(loop_by_va.size());
  for (auto& [va, la] : loop_by_va) {
    WalkLoopHeaderInfo info;
    info.va = va;
    info.revisit_count = la.revisit_count;
    info.widened_regs.assign(la.widened_regs.begin(), la.widened_regs.end());
    info.widened_stack_slots = static_cast<uint32_t>(la.widened_mem_slots.size());
    info.candidate_vips.assign(la.candidate_vips.begin(), la.candidate_vips.end());
    profile.loop_headers.push_back(std::move(info));
  }
  std::sort(profile.loop_headers.begin(), profile.loop_headers.end(),
            [](const WalkLoopHeaderInfo& a, const WalkLoopHeaderInfo& b) {
              if (a.revisit_count != b.revisit_count) return a.revisit_count > b.revisit_count;
              return a.va < b.va;
            });

  profile.external_calls.reserve(call_by_key.size());
  for (auto& [_, cs] : call_by_key)
    profile.external_calls.push_back(std::move(cs));
  std::sort(profile.external_calls.begin(), profile.external_calls.end(),
            [](const WalkExternalCallSummary& a, const WalkExternalCallSummary& b) {
              if (a.call_count != b.call_count) return a.call_count > b.call_count;
              if (a.target_va != b.target_va) return a.target_va < b.target_va;
              return a.symbol_name < b.symbol_name;
            });

  return profile;
}

}  // namespace karyo::concolic
