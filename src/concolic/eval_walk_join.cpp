#include "eval_walk.hpp"

#include <opcodes.hh>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace karyo::concolic {

bool EvalWalk::is_stack_derived_val(ValueId id, bool is_stk_flag) const {
  if (!env_.opts().fresh_stack || id == 0) return false;
  if (graph_.constant_of(id)) {
    return is_stk_flag;
  }
  if (is_stk_flag) return true;
  return is_stack_derived_value(graph_, stack_derived_values_, id);
}

void EvalWalk::set_merge_def(ValueId phi, ValueId def) {
  auto [it, inserted] = merge_defs_.emplace(phi, def);
  const bool changed = inserted || it->second != def;
  it->second = def;
  // Every entry cached at `expand_cache_epoch_` also stamps every `Unknown` reachable from it;
  // if `phi` is not stamped at the current epoch, no cached result can depend on `phi`.
  if (changed && phi < expand_cache_epoch_vec_.size() && expand_cache_epoch_vec_[phi] == expand_cache_epoch_) {
    if (++expand_cache_epoch_ == 0) {
      std::fill(expand_cache_epoch_vec_.begin(), expand_cache_epoch_vec_.end(), 0);
      expand_cache_epoch_ = 1;
    }
  }
}

void EvalWalk::erase_merge_def(ValueId phi) {
  if (merge_defs_.erase(phi) > 0 && phi < expand_cache_epoch_vec_.size() &&
      expand_cache_epoch_vec_[phi] == expand_cache_epoch_) {
    if (++expand_cache_epoch_ == 0) {
      std::fill(expand_cache_epoch_vec_.begin(), expand_cache_epoch_vec_.end(), 0);
      expand_cache_epoch_ = 1;
    }
  }
}

ValueId EvalWalk::expand_for_facts(ValueId id) {
  if (id == 0 || id >= graph_.size() || merge_defs_.empty()) return id;
  const uint32_t ep = expand_cache_epoch_;
  if (id < expand_cache_epoch_vec_.size() && expand_cache_epoch_vec_[id] == ep) {
    return expand_cache_[id];
  }

  auto ensure_cache = [&](ValueId v) {
    if (v >= expand_cache_.size()) {
      const size_t nsz = std::max<size_t>(graph_.size(), static_cast<size_t>(v) + 1u);
      expand_cache_.resize(nsz, 0);
      expand_cache_epoch_vec_.resize(nsz, 0);
    }
  };
  std::unordered_map<ValueId, ValueId> local_memo;
  std::unordered_set<ValueId> visiting;
  auto lookup = [&](ValueId v, ValueId& out, bool& from_local) -> bool {
    if (v < expand_cache_epoch_vec_.size() && expand_cache_epoch_vec_[v] == ep) {
      out = expand_cache_[v];
      from_local = false;
      return true;
    }
    if (!local_memo.empty()) {
      if (auto it = local_memo.find(v); it != local_memo.end()) {
        out = it->second;
        from_local = true;
        return true;
      }
    }
    return false;
  };
  auto store = [&](ValueId k, ValueId val, bool cyclic) {
    if (cyclic) {
      local_memo[k] = val;
    } else {
      ensure_cache(k);
      expand_cache_[k] = val;
      expand_cache_epoch_vec_[k] = ep;
    }
  };

  struct Frame {
    ValueId id = 0;
    bool expanded_children = false;
  };
  std::vector<Frame> stack;
  stack.push_back({id, false});

  while (!stack.empty()) {
    const Frame f = stack.back();
    ValueId cached = 0;
    bool from_local = false;
    if (lookup(f.id, cached, from_local)) {
      stack.pop_back();
      continue;
    }
    const ValueGraph::Node n = graph_.node(f.id);
    if (n.kind == ValueGraph::Kind::Constant) {
      store(f.id, f.id, /*cyclic=*/false);
      stack.pop_back();
      continue;
    }
    if (n.kind == ValueGraph::Kind::Unknown) {
      auto dit = merge_defs_.find(f.id);
      if (dit == merge_defs_.end()) {
        store(f.id, f.id, /*cyclic=*/false);
        stack.pop_back();
        continue;
      }
      if (!f.expanded_children) {
        if (visiting.contains(f.id)) {
          local_memo[f.id] = f.id;
          stack.pop_back();
          continue;
        }
        stack.back().expanded_children = true;
        visiting.insert(f.id);
        stack.push_back({dit->second, false});
        continue;
      }
      visiting.erase(f.id);
      ValueId mapped = dit->second;
      bool dep_local = false;
      lookup(dit->second, mapped, dep_local);
      store(f.id, mapped, dep_local);
      stack.pop_back();
      continue;
    }
    // Kind::Op
    if (!f.expanded_children) {
      stack.back().expanded_children = true;
      auto push_child = [&](ValueId c) {
        if (c == 0) return;
        ValueId tmp = 0;
        bool loc = false;
        if (!lookup(c, tmp, loc)) {
          stack.push_back({c, false});
        }
      };
      if (n.opcode == ValueGraph::kSelect) {
        push_child(static_cast<ValueId>(n.imm));
        push_child(n.a);
        push_child(n.b);
      } else {
        push_child(n.a);
        push_child(n.b);
      }
      continue;
    }
    bool cyc = false;
    auto resolve_child = [&](ValueId c) -> ValueId {
      if (c == 0) return 0;
      ValueId res = c;
      bool loc = false;
      lookup(c, res, loc);
      if (loc) cyc = true;
      return res;
    };
    ValueId rebuilt = f.id;
    if (n.opcode == ValueGraph::kSelect) {
      const ValueId cond = static_cast<ValueId>(n.imm);
      const ValueId nc = resolve_child(cond);
      const ValueId na = resolve_child(n.a);
      const ValueId nb = resolve_child(n.b);
      if (nc != cond || na != n.a || nb != n.b) {
        rebuilt = graph_.select(nc, na, nb);
      }
    } else if (n.opcode == ValueGraph::kImageLoad) {
      const ValueId na = resolve_child(n.a);
      if (na != n.a) {
        rebuilt = graph_.image_load(na, static_cast<unsigned>(n.imm));
      }
    } else {
      const ValueId na = resolve_child(n.a);
      const ValueId nb = resolve_child(n.b);
      if (na != n.a || nb != n.b) {
        rebuilt = graph_.op(n.opcode, na, nb, n.bits, n.imm);
      }
    }
    store(f.id, rebuilt, cyc);
    stack.pop_back();
  }
  ValueId out = id;
  bool dummy_loc = false;
  lookup(id, out, dummy_loc);
  return out;
}

std::optional<uint64_t> EvalWalk::resolve_const_under(ValueId id, const std::map<ValueId, uint64_t>& known,
                                                      const ValueFacts::Constraints& constraints) {
  if (id == 0) return std::nullopt;
  if (auto c = graph_.constant_of(id)) return c;
  const ValueId exp = expand_for_facts(id);
  if (auto c = graph_.constant_of(exp)) return c;
  const ValueFacts::Constraints* cptr = constraints.empty() ? nullptr : &constraints;
  ValueId simp = exp;
  if (!known.empty() || cptr) {
    std::unordered_map<ValueId, ValueId> memo;
    simp = facts_.with_known(exp, known, memo, cptr);
    if (auto c = graph_.constant_of(simp)) return c;
  }
  return facts_.prove_constant(simp, cptr);
}

VA EvalWalk::resolve_vpc_at_transfer(const EvalState& st, const WalkPathMeta& meta,
                                     const std::map<ValueId, uint64_t>& known,
                                     const ValueFacts::Constraints& constraints,
                                     std::optional<EvalState>& out_materialized) {
  const auto& opts = env_.opts();
  if (!opts.node_key.vpc_expr) return 0;

  EvalStateView sym_view(st, meta, env_.overlay(), env_.layout(), opts, env_.arenas(), 0, &graph_,
                         [&](ValueId vid) { return resolve_const_under(vid, known, constraints); });
  auto resolved = sym_view.eval(*opts.node_key.vpc_expr);
  if (!resolved || *resolved == 0) return 0;

  // Materialize the proven-constant VIP slot lazily into `out_materialized` so downstream fetches
  // from `[VIP]` see concrete bytes without copying `EvalState` on normal concrete transfers.
  const StateExpr& expr = *opts.node_key.vpc_expr;
  if (expr.kind == StateExprKind::Mem && expr.lhs && expr.byte_width >= 1 && expr.byte_width <= 8) {
    if (auto slot_va = sym_view.eval(*expr.lhs); slot_va && !st.read_known_mem(*slot_va, expr.byte_width) &&
                                                 !has_overlap_va_range(meta.mem_stack_ptr, *slot_va, expr.byte_width)) {
      out_materialized.emplace(st);
      out_materialized->write_mem(graph_, *slot_va, expr.byte_width, graph_.constant(*resolved, expr.byte_width * 8u));
    }
  } else if (expr.kind == StateExprKind::Reg) {
    if (auto slot = env_.layout().find_reg(expr.reg_name);
        slot && slot->second >= 1 && slot->second <= 8 && !st.read_known_reg(slot->first, slot->second) &&
        !has_overlap_u32_range(meta.reg_stack_ptr, slot->first, slot->second)) {
      out_materialized.emplace(st);
      out_materialized->write_reg(graph_, slot->first, slot->second, graph_.constant(*resolved, slot->second * 8u));
    }
  }
  return *resolved;
}

void EvalWalk::update_loop_header_phi_domains(const WalkNode& node) {
  if (!node.is_loop_header) return;
  constexpr size_t kMaxPhiDomain = 16;

  // Clear all carried PHI domains up front so solving `merges[0]` can never observe stale
  // `custom_values_` left on `merges[1..]` from a previous rebuild.
  for (const WalkMerge& m : node.merges) {
    facts_.clear_values(m.phi_value);
  }

  auto dag_mentions = [&](ValueId root, ValueId target) -> bool {
    if (root == 0 || target == 0) return false;
    if (root == target) return true;
    std::vector<ValueId> wl{root};
    std::unordered_set<ValueId> seen{root};
    size_t steps = 0;
    while (!wl.empty() && steps < 512) {
      ++steps;
      const ValueId cur = wl.back();
      wl.pop_back();
      if (cur == target) return true;
      const ValueGraph::Node& n = graph_.node(cur);
      if (n.kind == ValueGraph::Kind::Op) {
        if (n.a != 0 && seen.insert(n.a).second) wl.push_back(n.a);
        if (n.b != 0 && seen.insert(n.b).second) wl.push_back(n.b);
        if (n.opcode == ValueGraph::kSelect && n.imm != 0) {
          const ValueId cid = static_cast<ValueId>(n.imm);
          if (seen.insert(cid).second) wl.push_back(cid);
        }
      } else if (n.kind == ValueGraph::Kind::Unknown) {
        if (auto dit = merge_defs_.find(cur); dit != merge_defs_.end() && seen.insert(dit->second).second) {
          wl.push_back(dit->second);
        }
      }
    }
    return steps >= 512;  // Fail closed when DAG exceeds walk budget.
  };

  for (size_t mi = 0; mi < node.merges.size(); ++mi) {
    const WalkMerge& m = node.merges[mi];
    if (m.size == 0 || m.size > 8 || m.is_stack_ptr) continue;

    // Never infer a finite domain while any back-edge was computed BEFORE this loop-header PHI
    // existed (e.g. a concrete pass-0 back-edge `ecx = 4` from before `ecx` widened to a PHI),
    // because treating a stale pre-widening back-edge as an independent constant arm is unsound.
    bool has_stale_back_edge = false;
    for (const WalkIncoming& inc : node.incoming) {
      if (inc.is_back_edge && inc.edge_seq < m.phi_created_seq) {
        has_stale_back_edge = true;
        break;
      }
    }
    if (has_stale_back_edge) continue;

    std::vector<ValueId> indep_arms;
    std::vector<ValueId> dep_arms;
    for (const WalkIncoming& inc : node.incoming) {
      if (mi >= inc.merge_values.size()) continue;
      const ValueId av = inc.merge_values[mi];
      if (av == m.phi_value) continue;
      if (dag_mentions(av, m.phi_value)) dep_arms.push_back(av);
      else indep_arms.push_back(av);
    }
    if (indep_arms.empty()) continue;

    std::vector<uint64_t> dom;
    bool ok = true;
    for (ValueId av : indep_arms) {
      const ValueId ea = expand_for_facts(av);
      auto vals = facts_.values(ea, kMaxPhiDomain);
      if (!vals || vals->empty()) {
        ok = false;
        break;
      }
      dom.insert(dom.end(), vals->begin(), vals->end());
      std::sort(dom.begin(), dom.end());
      dom.erase(std::unique(dom.begin(), dom.end()), dom.end());
      if (dom.size() > kMaxPhiDomain) {
        ok = false;
        break;
      }
    }
    if (!ok || dom.empty()) continue;

    if (dep_arms.empty()) {
      facts_.set_values(m.phi_value, std::move(dom));
      continue;
    }

    // Inductive fixpoint check for backedge arms referencing `m.phi_value`.
    bool closed = false;
    for (int iter = 0; iter < 4; ++iter) {
      facts_.set_values(m.phi_value, dom);
      std::vector<uint64_t> next_dom = dom;
      bool step_ok = true;
      for (ValueId da : dep_arms) {
        const ValueId ea = expand_for_facts(da);
        auto vals = facts_.values(ea, kMaxPhiDomain);
        if (!vals || vals->empty()) {
          step_ok = false;
          break;
        }
        next_dom.insert(next_dom.end(), vals->begin(), vals->end());
        std::sort(next_dom.begin(), next_dom.end());
        next_dom.erase(std::unique(next_dom.begin(), next_dom.end()), next_dom.end());
        if (next_dom.size() > kMaxPhiDomain) {
          step_ok = false;
          break;
        }
      }
      if (!step_ok) {
        facts_.clear_values(m.phi_value);
        break;
      }
      if (next_dom == dom) {
        closed = true;
        break;
      }
      dom = std::move(next_dom);
    }
    if (!closed) {
      facts_.clear_values(m.phi_value);
    }
  }
}

void EvalWalk::mark_node_as_loop_header(WalkNode& node) {
  node.has_seen_back_edge = true;
  if (node.is_loop_header) return;
  node.is_loop_header = true;
  for (const auto& m : node.merges) {
    erase_merge_def(m.phi_value);
    merge_way_phi_.erase(m.phi_value);
    merge_arm_is_stack_ptr_.erase(m.phi_value);
  }
}

bool EvalWalk::agrees_on_code_ptr_regs(const EvalState& prev, const EvalState& cur) const {
  const uint32_t pb = env_.ptr_bytes();
  const auto& flags = env_.layout().flag_sleigh_offsets();
  for (const auto& cr : env_.layout().compact_regs()) {
    if (cr.size != pb || flags.contains(cr.sleigh_off)) continue;
    const auto pv = prev.read_known_reg(cr.compact_off, pb);
    const auto cv = cur.read_known_reg(cr.compact_off, pb);
    if (!pv && !cv) continue;
    const bool p_code = pv && env_.is_exec_code_va(*pv);
    const bool c_code = cv && env_.is_exec_code_va(*cv);
    if ((p_code || c_code) && (pv != cv)) return false;
  }
  return true;
}

bool EvalWalk::agrees_on_full_concrete_state(const EvalState& prev, const WalkPathMeta& prev_meta, const EvalState& cur,
                                             const WalkPathMeta& cur_meta) const {
  if (prev_meta.writable_image_invalidated != cur_meta.writable_image_invalidated ||
      prev_meta.constant_memory_invalidated != cur_meta.constant_memory_invalidated ||
      prev_meta.reg_stack_ptr != cur_meta.reg_stack_ptr || prev_meta.mem_stack_ptr != cur_meta.mem_stack_ptr) {
    return false;
  }
  const auto& flags = env_.layout().flag_sleigh_offsets();
  for (const auto& cr : env_.layout().compact_regs()) {
    if (flags.contains(cr.sleigh_off)) continue;
    for (uint32_t i = 0; i < cr.size; ++i) {
      const EvalCell pc = prev.reg_cell(cr.compact_off + i);
      const EvalCell cc = cur.reg_cell(cr.compact_off + i);
      const bool pk = (pc.kind == EvalCell::Known);
      const bool ck = (cc.kind == EvalCell::Known);
      if (pk != ck || (pk && pc.byte != cc.byte)) return false;
    }
  }
  bool mem_equal = true;
  prev.for_each_mem_cell([&](uint64_t va, const EvalCell& pc) {
    if (!mem_equal) return;
    if (pc.kind != EvalCell::Known) return;
    const EvalCell cc = cur.mem_cell(va);
    if (cc.kind == EvalCell::Known) {
      if (cc.byte != pc.byte) mem_equal = false;
    } else if (cc.kind == EvalCell::Unset) {
      auto b = env_.read_base_image_byte(va, cur_meta.writable_image_invalidated, cur_meta.constant_memory_invalidated);
      if (!b || *b != pc.byte) mem_equal = false;
    } else {
      mem_equal = false;
    }
  });
  if (!mem_equal) return false;
  cur.for_each_mem_cell([&](uint64_t va, const EvalCell& cc) {
    if (!mem_equal) return;
    if (cc.kind != EvalCell::Known) return;
    const EvalCell pc = prev.mem_cell(va);
    if (pc.kind == EvalCell::Known) {
      if (pc.byte != cc.byte) mem_equal = false;
    } else if (pc.kind == EvalCell::Unset) {
      auto b =
          env_.read_base_image_byte(va, prev_meta.writable_image_invalidated, prev_meta.constant_memory_invalidated);
      if (!b || *b != cc.byte) mem_equal = false;
    } else {
      mem_equal = false;
    }
  });
  return mem_equal;
}

// ---------------------------------------------------------------------------
// Concretization under branch/switch path facts (constant/local-stack only for SSA dominance)
// ---------------------------------------------------------------------------

void EvalWalk::concretize_state_under_known(EvalState& st, WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                                            const ValueFacts::Constraints& constraints) {
  if (known.empty() && constraints.empty()) return;
  const uint32_t pb = env_.ptr_bytes();
  const auto& opts = env_.opts();
  const ValueFacts::Constraints* cptr = constraints.empty() ? nullptr : &constraints;
  std::unordered_map<ValueId, ValueId> memo;

  auto is_proven_stack_ptr = [&](ValueId orig_val, VA cval, uint32_t sz) -> bool {
    if (!opts.fresh_stack || sz != pb || !env_.is_stack_frame_va(cval)) return false;
    if (auto wit = merge_way_phi_.find(orig_val); wit != merge_way_phi_.end()) {
      if (auto kit = known.find(wit->second); kit != known.end()) {
        if (auto sit = merge_arm_is_stack_ptr_.find(orig_val);
            sit != merge_arm_is_stack_ptr_.end() && kit->second < sit->second.size()) {
          return sit->second[static_cast<size_t>(kit->second)];
        }
      }
    }
    return stack_derived_values_.contains(orig_val);
  };

  auto try_const_or_stack_val = [&](ValueId v, uint32_t sz, bool& out_is_stk) -> std::optional<uint64_t> {
    out_is_stk = false;
    if (v == 0) return std::nullopt;
    if (auto c = graph_.constant_of(v)) {
      out_is_stk = is_proven_stack_ptr(v, *c, sz);
      return c;
    }
    const ValueId exp = expand_for_facts(v);
    const ValueId simp = facts_.with_known(exp, known, memo, cptr);
    if (auto c = graph_.constant_of(simp)) {
      out_is_stk = is_proven_stack_ptr(v, *c, sz);
      return c;
    }
    if (opts.fresh_stack && stack_base_val_ != 0 && sz == pb) {
      if (auto sb_va = try_extract_stack_frame_va(graph_, simp, stack_base_val_, caller_stack_base_val_, env_)) {
        out_is_stk = true;
        return *sb_va;
      }
    }
    if (cptr) {
      if (auto vals = facts_.values(simp, 1, cptr); vals && vals->size() == 1) {
        out_is_stk = is_proven_stack_ptr(v, (*vals)[0], sz);
        return (*vals)[0];
      }
    }
    return std::nullopt;
  };

  // Concretize architectural registers holding `Part` bytes whose expanded value folds to a constant or `StackBase +
  // rel`.
  for (const auto& cr : env_.layout().compact_regs()) {
    const uint32_t step = (cr.size <= 8) ? cr.size : 8u;
    for (uint32_t off = 0; off < cr.size; off += step) {
      const uint32_t sz = std::min<uint32_t>(step, cr.size - off);
      const uint32_t coff = cr.compact_off + off;
      bool has_part = false;
      bool has_bad = false;
      for (uint32_t i = 0; i < sz; ++i) {
        const EvalCell c = st.reg_cell(coff + i);
        if (c.kind == EvalCell::Part) has_part = true;
        else if (c.kind == EvalCell::Unset || c.kind == EvalCell::Opaque) has_bad = true;
      }
      if (!has_part || has_bad) continue;
      auto val = st.read_reg(graph_, coff, sz);
      if (!val) continue;
      bool is_stk = false;
      if (auto c = try_const_or_stack_val(*val, sz, is_stk)) {
        st.write_reg(graph_, coff, sz, graph_.constant(*c, sz * 8u));
        erase_u32_range(meta.reg_stack_ptr, coff, sz);
        erase_iat_u32(meta.reg_iat_slot, coff, sz, pb);
        for (uint32_t i = 0; i < sz; ++i)
          meta.reg_stack_taint.erase(coff + i);
        if (is_stk && sz == pb) {
          meta.reg_stack_ptr[coff] = sz;
          for (uint32_t i = 0; i < sz; ++i)
            meta.reg_stack_taint.insert(coff + i);
        }
      }
    }
  }

  // Concretize symbolic memory slots whose contiguous `Part` run folds to a constant or `StackBase + rel`.
  struct MemSlot {
    VA va = 0;
    uint32_t sz = 0;
    ValueId val = 0;
  };
  std::vector<MemSlot> mem_candidates;
  VA run_va = 0;
  ValueId run_val = 0;
  uint32_t run_len = 0;
  uint32_t run_expected = 0;

  auto flush_run = [&]() {
    if (run_val != 0 && run_len == run_expected && run_len >= 1 && run_len <= 8) {
      mem_candidates.push_back(MemSlot{run_va, run_len, run_val});
    }
    run_val = 0;
    run_len = 0;
    run_expected = 0;
  };

  st.for_each_mem_cell([&](uint64_t va, const EvalCell& c) {
    if (c.kind == EvalCell::Part) {
      const unsigned vbits = graph_.bits(c.value);
      if (vbits >= 8 && vbits <= 64 && (vbits % 8u) == 0) {
        const uint32_t vsz = vbits / 8u;
        if (run_val == c.value && va == run_va + run_len && c.index == run_len && vsz == run_expected) {
          ++run_len;
          if (run_len == run_expected) flush_run();
          return;
        }
        flush_run();
        if (c.index == 0) {
          run_va = va;
          run_val = c.value;
          run_len = 1;
          run_expected = vsz;
          if (run_len == run_expected) flush_run();
          return;
        }
      }
    }
    flush_run();
  });
  flush_run();

  for (const auto& ms : mem_candidates) {
    bool is_stk = false;
    if (auto c = try_const_or_stack_val(ms.val, ms.sz, is_stk)) {
      st.write_mem(graph_, ms.va, ms.sz, graph_.constant(*c, ms.sz * 8u));
      erase_va_range(meta.mem_stack_ptr, ms.va, ms.sz);
      erase_iat_va(meta.mem_iat_slot, ms.va, ms.sz, pb);
      if (is_stk && ms.sz == pb) {
        meta.mem_stack_ptr[ms.va] = ms.sz;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Multi-edge state join & WalkMerge / WayPhi synthesis
// ---------------------------------------------------------------------------

void EvalWalk::rebuild_node_entry_state(WalkNode& node, bool* out_lost_concrete) {
  if (out_lost_concrete) *out_lost_concrete = false;
  const size_t k = node.incoming.size();
  // Snapshot previous merge PHIs so loop-header fixpoint iteration reuses their `phi_value`s
  // (including diamond merges newly promoted to loop headers on a back-edge).
  std::map<std::tuple<bool, uint64_t, uint32_t>, std::pair<ValueId, uint64_t>> prev_carried_phis;
  for (const auto& m : node.merges) {
    erase_merge_def(m.phi_value);
    merge_way_phi_.erase(m.phi_value);
    merge_arm_is_stack_ptr_.erase(m.phi_value);
    if (k <= 1) {
      facts_.clear_values(m.phi_value);
    } else if (m.carried || node.is_loop_header) {
      const uint64_t seq = m.carried ? m.phi_created_seq : 0;
      prev_carried_phis.emplace(std::make_tuple(m.memory, m.at, m.size), std::make_pair(m.phi_value, seq));
    }
  }
  node.merges.clear();
  node.way_phi = 0;
  for (auto& inc : node.incoming) {
    inc.merge_values.clear();
    inc.merge_is_stack_ptr.clear();
  }

  if (k == 0) return;
  if (k == 1) {
    node.incoming[0].way_value = 0;
    node.entry_state = node.incoming[0].state;
    node.entry_meta = node.incoming[0].meta;
    node.entry_known = node.incoming[0].known;
    node.entry_constraints = node.incoming[0].constraints;
    return;
  }

  const uint32_t pb = env_.ptr_bytes();
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();

  // 1. Join path metadata across all `k` incoming edges.
  WalkPathMeta joined_meta = node.incoming[0].meta;
  for (size_t i = 1; i < k; ++i) {
    const WalkPathMeta& im = node.incoming[i].meta;
    joined_meta.writable_image_invalidated |= im.writable_image_invalidated;
    joined_meta.constant_memory_invalidated |= im.constant_memory_invalidated;
    joined_meta.stack_addr_escaped |= im.stack_addr_escaped;
    joined_meta.sym_stack_ptr_spilled |= im.sym_stack_ptr_spilled;
    if (joined_meta.branch_tag != im.branch_tag) joined_meta.branch_tag = 0;
    for (uint32_t t : im.reg_stack_taint)
      joined_meta.reg_stack_taint.insert(t);
    if (joined_meta.call_stack != im.call_stack) {
      size_t common = 0;
      const size_t lim = std::min(joined_meta.call_stack.size(), im.call_stack.size());
      while (common < lim && joined_meta.call_stack[common] == im.call_stack[common]) {
        ++common;
      }
      joined_meta.call_stack.resize(common);
    }
    for (auto it = joined_meta.reg_iat_slot.begin(); it != joined_meta.reg_iat_slot.end();) {
      auto sit = im.reg_iat_slot.find(it->first);
      if (sit == im.reg_iat_slot.end() || sit->second != it->second) it = joined_meta.reg_iat_slot.erase(it);
      else ++it;
    }
    for (auto it = joined_meta.mem_iat_slot.begin(); it != joined_meta.mem_iat_slot.end();) {
      auto sit = im.mem_iat_slot.find(it->first);
      if (sit == im.mem_iat_slot.end() || sit->second != it->second) it = joined_meta.mem_iat_slot.erase(it);
      else ++it;
    }
    for (auto it = joined_meta.reg_stack_ptr.begin(); it != joined_meta.reg_stack_ptr.end();) {
      auto sit = im.reg_stack_ptr.find(it->first);
      if (sit == im.reg_stack_ptr.end() || sit->second != it->second) it = joined_meta.reg_stack_ptr.erase(it);
      else ++it;
    }
    for (auto it = joined_meta.mem_stack_ptr.begin(); it != joined_meta.mem_stack_ptr.end();) {
      auto sit = im.mem_stack_ptr.find(it->first);
      if (sit == im.mem_stack_ptr.end() || sit->second != it->second) it = joined_meta.mem_stack_ptr.erase(it);
      else ++it;
    }
  }

  // 2. Intersect `known` and `constraints` across all incoming edges.
  std::map<ValueId, uint64_t> joined_known;
  for (const auto& [vid, cval] : node.incoming[0].known) {
    bool all_match = true;
    for (size_t i = 1; i < k; ++i) {
      auto it = node.incoming[i].known.find(vid);
      if (it == node.incoming[i].known.end() || it->second != cval) {
        all_match = false;
        break;
      }
    }
    if (all_match) joined_known.emplace(vid, cval);
  }
  ValueFacts::Constraints joined_constraints;
  for (const auto& c : node.incoming[0].constraints) {
    if (!c) continue;
    bool all_have = true;
    for (size_t i = 1; i < k; ++i) {
      bool found = false;
      for (const auto& oc : node.incoming[i].constraints) {
        if (oc == c || (oc && *oc == *c)) {
          found = true;
          break;
        }
      }
      if (!found) {
        all_have = false;
        break;
      }
    }
    if (all_have) joined_constraints.push_back(c);
  }

  // 3. Discover every byte position that differs across the `k` incoming `EvalState`s,
  // including `Opaque` clobbers arriving on any arm (which `EvalState::merge` resolves directly
  // without invoking its `differing` callback).
  std::vector<uint8_t> diff_reg(layout.total_bytes(), 0);
  std::set<VA> diff_mem;
  {
    const EvalState& base_st = node.incoming[0].state;
    EvalState scratch = base_st;
    auto rl = [&](bool memory, uint64_t at, uint32_t max_len) -> uint32_t {
      return memory ? max_len : layout.run_limit_for_reg(at, max_len);
    };
    for (size_t i = 1; i < k; ++i) {
      scratch.merge(
          graph_, node.incoming[i].state,
          [&](bool memory, uint64_t at, uint32_t sz) -> ValueId {
            if (!memory) {
              for (uint32_t b = 0; b < sz && at + b < diff_reg.size(); ++b) {
                diff_reg[static_cast<size_t>(at + b)] = 1;
              }
            } else {
              for (uint32_t b = 0; b < sz; ++b) {
                diff_mem.insert(at + b);
              }
            }
            return 0;
          },
          rl);
    }
    // Capture every byte where `scratch` became `Opaque` (or differed from `incoming[0]`) as well as
    // any `Opaque` byte on `incoming[0]` where another arm is non-`Opaque`.
    for (uint32_t off = 0; off < diff_reg.size(); ++off) {
      const EvalCell c0 = base_st.reg_cell(off);
      if (scratch.reg_cell(off) != c0) {
        diff_reg[off] = 1;
      } else if (c0.kind == EvalCell::Opaque) {
        for (size_t i = 1; i < k; ++i) {
          if (node.incoming[i].state.reg_cell(off).kind != EvalCell::Opaque) {
            diff_reg[off] = 1;
            break;
          }
        }
      }
    }
    scratch.for_each_mem_cell([&](uint64_t va, const EvalCell& sc) {
      if (sc != base_st.mem_cell(va)) {
        diff_mem.insert(va);
      }
    });
    base_st.for_each_mem_cell([&](uint64_t va, const EvalCell& c0) {
      if (c0.kind == EvalCell::Opaque) {
        for (size_t i = 1; i < k; ++i) {
          if (node.incoming[i].state.mem_cell(va) != c0) {
            diff_mem.insert(va);
            break;
          }
        }
      }
    });
  }

  // Expand differing register bytes inside any `<= 8`-byte architectural register (GPRs, flags, RIP, etc.)
  // to the full architectural slot width so GPR PHIs stay native-width and concrete stack pointers never
  // split into partial synthetic-VA bytes.
  for (const auto& cr : layout.compact_regs()) {
    if (cr.size > 8) continue;
    bool any = false;
    for (uint32_t b = 0; b < cr.size && cr.compact_off + b < diff_reg.size(); ++b) {
      if (diff_reg[cr.compact_off + b]) {
        any = true;
        break;
      }
    }
    if (any) {
      for (uint32_t b = 0; b < cr.size && cr.compact_off + b < diff_reg.size(); ++b) {
        diff_reg[cr.compact_off + b] = 1;
      }
    }
  }
  // Expand any differing register/memory slot touching a `stack_ptr` on any arm to full `ptr_bytes`,
  // and mark any slot where `stack_ptr` provenance itself disagrees across arms as differing so a
  // runtime stack pointer is never collapsed with a numerically-equal non-pointer integer.
  std::set<VA> stack_ptr_mem_starts;
  for (size_t i = 0; i < k; ++i) {
    for (const auto& [roff, rsz] : node.incoming[i].meta.reg_stack_ptr) {
      bool any = false;
      for (size_t j = 0; j < k && !any; ++j) {
        auto jit = node.incoming[j].meta.reg_stack_ptr.find(roff);
        if (jit == node.incoming[j].meta.reg_stack_ptr.end() || jit->second != rsz) {
          any = true;
        }
      }
      for (uint32_t b = 0; b < rsz && roff + b < diff_reg.size() && !any; ++b) {
        if (diff_reg[roff + b]) {
          any = true;
        }
      }
      if (any) {
        for (uint32_t b = 0; b < rsz && roff + b < diff_reg.size(); ++b) {
          diff_reg[roff + b] = 1;
        }
      }
    }
    for (const auto& [mva, msz] : node.incoming[i].meta.mem_stack_ptr) {
      bool any = false;
      for (size_t j = 0; j < k && !any; ++j) {
        auto jit = node.incoming[j].meta.mem_stack_ptr.find(mva);
        if (jit == node.incoming[j].meta.mem_stack_ptr.end() || jit->second != msz) {
          any = true;
        }
      }
      if (!any) {
        auto it = diff_mem.lower_bound(mva);
        if (it != diff_mem.end() && *it < mva + msz) any = true;
      }
      if (any) {
        stack_ptr_mem_starts.insert(mva);
        for (uint32_t b = 0; b < msz; ++b) {
          diff_mem.insert(mva + b);
        }
      }
    }
  }

  // Build ordered run list `(memory, at, size)` with `1 <= size <= 8`.
  struct MergeRun {
    bool memory = false;
    uint64_t at = 0;
    uint32_t size = 0;
  };
  std::vector<MergeRun> runs;

  for (uint32_t off = 0; off < diff_reg.size();) {
    if (!diff_reg[off]) {
      ++off;
      continue;
    }
    const uint32_t lim = std::min<uint32_t>(8u, layout.run_limit_for_reg(off, 8u));
    uint32_t len = 1;
    while (len < lim && off + len < diff_reg.size() && diff_reg[off + len]) {
      ++len;
    }
    runs.push_back(MergeRun{false, off, len});
    off += len;
  }

  std::map<VA, uint32_t> fixed_mem_spans;
  for (const auto& [key, _] : prev_carried_phis) {
    if (std::get<0>(key)) fixed_mem_spans[std::get<1>(key)] = std::get<2>(key);
  }
  for (VA sp_va : stack_ptr_mem_starts) {
    fixed_mem_spans.try_emplace(sp_va, pb);
  }
  // Respect natural `EvalCell::Part` write boundaries across incoming arms so adjacent narrow
  // slots (e.g. separate 32-bit locals or struct fields) remain separate native-width PHIs,
  // while keeping a wider `Part` on any arm intact across narrow/concrete bytes on another arm.
  auto is_part_boundary = [&](VA prev_va, VA next_va) -> bool {
    bool any_boundary = false;
    for (size_t i = 0; i < k; ++i) {
      const EvalCell c_prev = node.incoming[i].state.mem_cell(prev_va);
      const EvalCell c_next = node.incoming[i].state.mem_cell(next_va);
      if (c_prev.kind == EvalCell::Part && c_next.kind == EvalCell::Part && c_next.value == c_prev.value &&
          c_next.index == c_prev.index + 1) {
        return false;
      }
      if ((c_next.kind == EvalCell::Part && c_next.index == 0) || c_prev.kind == EvalCell::Part) {
        any_boundary = true;
      }
    }
    return any_boundary;
  };
  for (auto it = diff_mem.begin(); it != diff_mem.end();) {
    const VA start = *it;
    uint32_t max_len = 8u;
    bool fixed_span = false;
    if (auto fit = fixed_mem_spans.find(start); fit != fixed_mem_spans.end()) {
      max_len = std::min<uint32_t>(8u, fit->second);
      fixed_span = true;
    } else {
      auto next_fix = fixed_mem_spans.upper_bound(start);
      if (next_fix != fixed_mem_spans.end() && next_fix->first - start < max_len) {
        max_len = static_cast<uint32_t>(next_fix->first - start);
      }
    }
    uint32_t len = 1;
    auto cur_it = std::next(it);
    while (len < max_len && cur_it != diff_mem.end() && *cur_it == start + len) {
      if (!fixed_span && is_part_boundary(start + len - 1, start + len)) break;
      ++len;
      ++cur_it;
    }
    runs.push_back(MergeRun{true, start, len});
    it = cur_it;
  }

  // 4. Materialize merged `EvalState` + `WalkMerge` entries (allocating `way_phi` lazily on first merge).
  EvalState merged_state = node.incoming[0].state;
  const bool use_way_phi = (!node.is_loop_header && k <= kMaxWayPhiArms);
  for (size_t i = 0; i < k; ++i) {
    node.incoming[i].way_value = static_cast<uint32_t>(i);
  }
  auto ensure_way_phi = [&]() -> ValueId {
    if (!use_way_phi) return 0;
    if (node.way_phi == 0) {
      node.way_phi = alloc_unknown(8, UnknownOrigin{UnknownOrigin::Kind::WayPhi, node.id, 0, 0, 0, 1, 0});
      std::vector<uint64_t> way_vals(k);
      for (size_t i = 0; i < k; ++i)
        way_vals[i] = i;
      facts_.set_values(node.way_phi, std::move(way_vals));
    }
    return node.way_phi;
  };

  auto read_inc_slot = [&](size_t idx, bool memory, uint64_t at, uint32_t sz, bool& out_is_stk) -> ValueId {
    const WalkIncoming& inc = node.incoming[idx];
    out_is_stk = false;
    EvalCell cells[8];
    if (!memory) {
      const uint32_t coff = static_cast<uint32_t>(at);
      for (uint32_t b = 0; b < sz; ++b) {
        EvalCell c = inc.state.reg_cell(coff + b);
        if (c.kind == EvalCell::Unset) c = EvalCell{0, 0, 0, EvalCell::Known};
        else if (c.kind == EvalCell::Opaque) return 0;
        cells[b] = c;
      }
      auto v = EvalState::value_of(graph_, cells, sz);
      if (!v) return 0;
      if (opts.fresh_stack) {
        const uint32_t run_end = coff + sz;
        for (const auto& [roff, rsz] : inc.meta.reg_stack_ptr) {
          if (roff < run_end && roff + rsz > coff) {
            if (roff == coff && rsz == sz && sz == pb) {
              out_is_stk = true;
            } else {
              return 0;
            }
          }
        }
      }
      return *v;
    }
    for (uint32_t b = 0; b < sz; ++b) {
      EvalCell c = inc.state.mem_cell(at + b);
      if (c.kind == EvalCell::Opaque) return 0;
      if (c.kind == EvalCell::Unset) {
        auto mb = env_.read_base_image_byte(at + b, inc.meta.writable_image_invalidated,
                                            inc.meta.constant_memory_invalidated);
        if (!mb) return 0;
        c = EvalCell{0, 0, *mb, EvalCell::Known};
      }
      cells[b] = c;
    }
    auto v = EvalState::value_of(graph_, cells, sz);
    if (!v) return 0;
    if (opts.fresh_stack) {
      const VA run_end = (UINT64_MAX - at < sz) ? UINT64_MAX : (at + sz);
      auto sit = inc.meta.mem_stack_ptr.lower_bound(at);
      if (sit != inc.meta.mem_stack_ptr.begin()) {
        auto prev = std::prev(sit);
        if (prev->first + prev->second > at) sit = prev;
      }
      for (; sit != inc.meta.mem_stack_ptr.end() && sit->first < run_end; ++sit) {
        if (sit->first == at && sit->second == sz && sz == pb) {
          out_is_stk = true;
        } else {
          return 0;
        }
      }
    }
    return *v;
  };

  std::unordered_set<ValueId> reused_phis;
  for (const auto& run : runs) {
    std::vector<ValueId> vals(k, 0);
    std::vector<bool> arm_stk(k, false);
    bool all_readable = true;
    bool all_stk = true;
    bool any_stk = false;
    for (size_t i = 0; i < k; ++i) {
      bool isk = false;
      vals[i] = read_inc_slot(i, run.memory, run.at, run.size, isk);
      if (vals[i] == 0) {
        all_readable = false;
        break;
      }
      arm_stk[i] = isk;
      all_stk &= isk;
      any_stk |= isk || is_stack_derived_val(vals[i], isk);
    }

    if (!all_readable) {
      if (!run.memory) {
        const uint32_t coff = static_cast<uint32_t>(run.at);
        for (uint32_t b = 0; b < run.size; ++b) {
          merged_state.set_reg_cell(coff + b, EvalCell::bulk_opaque());
        }
        erase_u32_range(joined_meta.reg_stack_ptr, coff, run.size);
        erase_iat_u32(joined_meta.reg_iat_slot, coff, run.size, pb);
      } else {
        for (uint32_t b = 0; b < run.size && b <= UINT64_MAX - run.at; ++b) {
          const VA va = run.at + b;
          bool any_caller_written = false;
          for (size_t i = 0; i < k; ++i) {
            if (node.incoming[i].state.mem_cell(va).is_caller_written()) {
              any_caller_written = true;
              break;
            }
          }
          merged_state.set_mem_cell(va, any_caller_written ? EvalCell::written_opaque() : EvalCell::bulk_opaque());
        }
        erase_va_range(joined_meta.mem_stack_ptr, run.at, run.size);
        erase_iat_va(joined_meta.mem_iat_slot, run.at, run.size, pb);
        if (opts.fresh_stack) {
          const VA run_end = (UINT64_MAX - run.at < run.size) ? UINT64_MAX : (run.at + run.size);
          for (size_t i = 0; i < k; ++i) {
            auto sit = node.incoming[i].meta.mem_stack_ptr.lower_bound(run.at);
            if (sit != node.incoming[i].meta.mem_stack_ptr.begin()) {
              auto prev = std::prev(sit);
              if (prev->first + prev->second > run.at) sit = prev;
            }
            if (sit != node.incoming[i].meta.mem_stack_ptr.end() && sit->first < run_end) {
              joined_meta.sym_stack_ptr_spilled = true;
              break;
            }
          }
        }
      }
      continue;
    }

    // If all incoming values resolved to the exact same `ValueId` and stack-pointer flag, skip allocating a PHI.
    bool all_same = true;
    for (size_t i = 1; i < k; ++i) {
      if (vals[i] != vals[0] || arm_stk[i] != arm_stk[0]) {
        all_same = false;
        break;
      }
    }
    if (all_same) {
      if (!run.memory) {
        const uint32_t coff = static_cast<uint32_t>(run.at);
        merged_state.write_reg(graph_, coff, run.size, vals[0]);
        if (all_stk && run.size == pb && graph_.constant_of(vals[0])) {
          joined_meta.reg_stack_ptr[coff] = pb;
        }
      } else {
        merged_state.write_mem(graph_, run.at, run.size, vals[0]);
        if (all_stk && run.size == pb && graph_.constant_of(vals[0])) {
          joined_meta.mem_stack_ptr[run.at] = pb;
        }
      }
      continue;
    }

    // Materialize concrete local-stack pointer arms via `StackBase + rel` so neither `merge_defs_` nor
    // lifted LLVM PHIs ever embed raw synthetic stack VA constants.
    std::vector<ValueId> mat_vals = vals;
    if (opts.fresh_stack && stack_base_val_ != 0 && run.size == pb) {
      for (size_t i = 0; i < k; ++i) {
        if (arm_stk[i]) {
          if (auto c = graph_.constant_of(vals[i]); c && env_.is_stack_frame_va(*c)) {
            mat_vals[i] = materialize_stack_frame_ptr(graph_, stack_base_val_, caller_stack_base_val_, *c, env_);
            if (mat_vals[i] != 0 && !graph_.constant_of(mat_vals[i])) {
              stack_derived_values_.insert(mat_vals[i]);
            }
          }
        }
      }
    }

    const uint32_t merge_idx = static_cast<uint32_t>(node.merges.size());
    const bool carried = node.is_loop_header;
    ValueId phi_val = 0;
    uint64_t phi_seq = 0;
    if (carried) {
      if (auto pit = prev_carried_phis.find(std::make_tuple(run.memory, run.at, run.size));
          pit != prev_carried_phis.end()) {
        phi_val = pit->second.first;
        phi_seq = pit->second.second != 0 ? pit->second.second : ++eval_clock_;
        unknown_origins_[phi_val].index = merge_idx;
        reused_phis.insert(phi_val);
      }
    }
    if (phi_val == 0) {
      phi_val = alloc_unknown(run.size * 8u,
                              UnknownOrigin{UnknownOrigin::Kind::MergePhi, node.id, merge_idx, 0, run.at, run.size, 0});
      if (carried) phi_seq = ++eval_clock_;
    }

    node.merges.push_back(WalkMerge{phi_val, run.memory, run.at, run.size, carried, all_stk, phi_seq});
    for (size_t i = 0; i < k; ++i) {
      node.incoming[i].merge_values.push_back(mat_vals[i]);
      node.incoming[i].merge_is_stack_ptr.push_back(arm_stk[i]);
    }

    if (!run.memory) {
      const uint32_t coff = static_cast<uint32_t>(run.at);
      merged_state.write_reg(graph_, coff, run.size, phi_val);
      erase_u32_range(joined_meta.reg_stack_ptr, coff, run.size);
      erase_iat_u32(joined_meta.reg_iat_slot, coff, run.size, pb);
      if (opts.fresh_stack && any_stk) {
        stack_derived_values_.insert(phi_val);
        for (uint32_t b = 0; b < run.size; ++b)
          joined_meta.reg_stack_taint.insert(coff + b);
      }
    } else {
      merged_state.write_mem(graph_, run.at, run.size, phi_val);
      erase_va_range(joined_meta.mem_stack_ptr, run.at, run.size);
      erase_iat_va(joined_meta.mem_iat_slot, run.at, run.size, pb);
      if (opts.fresh_stack && any_stk) {
        stack_derived_values_.insert(phi_val);
        joined_meta.sym_stack_ptr_spilled = true;
      }
    }

    if (const ValueId wp = ensure_way_phi(); wp != 0) {
      ValueId sel = mat_vals[k - 1];
      for (size_t i = k - 1; i-- > 0;) {
        const ValueId eq = graph_.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), wp, graph_.constant(i, 8), 8);
        sel = graph_.select(eq, mat_vals[i], sel);
      }
      set_merge_def(phi_val, sel);
      merge_way_phi_[phi_val] = wp;
      merge_arm_is_stack_ptr_[phi_val] = std::move(arm_stk);
    }
  }

  for (const auto& [slot, prev_pair] : prev_carried_phis) {
    (void)slot;
    if (!reused_phis.contains(prev_pair.first)) {
      facts_.clear_values(prev_pair.first);
    }
  }

  if (node.is_loop_header) {
    update_loop_header_phi_domains(node);
  }

  // Ensure concrete stack-pointer provenance entries only survive where bytes remain concrete.
  for (auto it = joined_meta.reg_stack_ptr.begin(); it != joined_meta.reg_stack_ptr.end();) {
    if (!merged_state.read_known_reg(it->first, it->second).has_value()) {
      it = joined_meta.reg_stack_ptr.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = joined_meta.mem_stack_ptr.begin(); it != joined_meta.mem_stack_ptr.end();) {
    if (!merged_state.read_known_mem(it->first, it->second).has_value()) {
      if (opts.fresh_stack) joined_meta.sym_stack_ptr_spilled = true;
      it = joined_meta.mem_stack_ptr.erase(it);
    } else {
      ++it;
    }
  }

  if (out_lost_concrete) {
    const auto& flag_offs = layout.flag_sleigh_offsets();
    bool lost = false;
    for (const auto& cr : layout.compact_regs()) {
      if (flag_offs.contains(cr.sleigh_off)) continue;
      for (uint32_t b = 0; b < cr.size; ++b) {
        const uint32_t coff = cr.compact_off + b;
        if (node.entry_state.reg_cell(coff).kind == EvalCell::Known &&
            merged_state.reg_cell(coff).kind != EvalCell::Known) {
          lost = true;
          break;
        }
      }
      if (lost) break;
    }
    if (!lost) {
      node.entry_state.for_each_mem_cell([&](uint64_t va, const EvalCell& pc) {
        if (!lost && pc.kind == EvalCell::Known && merged_state.mem_cell(va).kind != EvalCell::Known) {
          lost = true;
        }
      });
    }
    *out_lost_concrete = lost;
  }

  node.entry_state = std::move(merged_state);
  node.entry_meta = std::move(joined_meta);
  node.entry_known = std::move(joined_known);
  node.entry_constraints = std::move(joined_constraints);
}

}  // namespace karyo::concolic
