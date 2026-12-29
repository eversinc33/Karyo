#include "eval_walk.hpp"

#include <karyo/x86_reg_layout.hpp>

#include <opcodes.hh>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <string_view>

namespace karyo::concolic {

namespace {

bool constraints_equal(const ValueFacts::Constraints& a, const ValueFacts::Constraints& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == b[i]) continue;
    if (!a[i] || !b[i] || !(*a[i] == *b[i])) return false;
  }
  return true;
}

uint64_t make_deterministic_synthetic_tag(uint64_t kind_tag, const WalkNodeKey& from_key, uint64_t edge_tag,
                                          uint64_t extra1, uint64_t extra2) {
  auto mix_u64 = [](uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= (v & 0xFFULL);
      h *= kFnv1aPrime;
      v >>= 8;
    }
    return h;
  };
  uint64_t h = kFnv1aOffset;
  h = mix_u64(h, kind_tag);
  h = mix_u64(h, from_key.base.addr);
  h = mix_u64(h, static_cast<uint64_t>(from_key.insn_idx));
  h = mix_u64(h, static_cast<uint64_t>(from_key.op_idx));
  h = mix_u64(h, from_key.decides_tag);
  h = mix_u64(h, edge_tag);
  h = mix_u64(h, extra1);
  h = mix_u64(h, extra2);
  return h;
}

}  // namespace

void append_unique_constraints(ValueFacts::Constraints& dst, const ValueFacts::Constraints& extra) {
  for (const auto& c : extra) {
    if (!c) continue;
    bool dup = false;
    for (const auto& ex : dst) {
      if (ex == c || (ex && *ex == *c)) {
        dup = true;
        break;
      }
    }
    if (!dup) dst.push_back(c);
  }
}

void add_unique_u32(std::vector<uint32_t>& vec, uint32_t val) {
  if (std::find(vec.begin(), vec.end(), val) == vec.end()) {
    vec.push_back(val);
  }
}

// ---------------------------------------------------------------------------
// EvalWalk construction & helpers
// ---------------------------------------------------------------------------

EvalWalk::EvalWalk(EvalWalkEnv& env)
    : env_(env), facts_(graph_, [&env](uint64_t va, unsigned bytes) -> std::optional<uint64_t> {
        return env.read_constant_image(va, bytes);
      }) {
  if (env_.opts().fresh_stack) {
    stack_base_val_ =
        alloc_unknown(env_.ptr_bits(), UnknownOrigin{UnknownOrigin::Kind::StackBase, 0, 0, 0, 0, env_.ptr_bytes(), 0});
    stack_derived_values_.insert(stack_base_val_);
    caller_stack_base_val_ = alloc_unknown(
        env_.ptr_bits(), UnknownOrigin{UnknownOrigin::Kind::CallerStackBase, 0, 0, 0, 0, env_.ptr_bytes(), 0});
    stack_derived_values_.insert(caller_stack_base_val_);
  }
}

ValueId EvalWalk::alloc_unknown(unsigned bits, UnknownOrigin origin) {
  const ValueId id = graph_.unknown(bits);
  unknown_origins_.emplace(id, origin);
  return id;
}

ValueId EvalWalk::read_reg_or_opaque(EvalState& st, uint32_t node_id, uint32_t coff, uint32_t sz) {
  if (auto v = st.read_reg(graph_, coff, sz)) return *v;
  // Assemble byte-by-byte, allocating memoized `OpaqueReg` unknowns for any `Opaque` runs so
  // call arguments, dynamic SP, and site bundles never silently read zero for clobbered registers.
  EvalCell buf[EvalState::kMaxValueBytes];
  uint32_t i = 0;
  while (i < sz) {
    EvalCell c = st.reg_cell(coff + i);
    if (c.kind == EvalCell::Unset) {
      c = EvalCell{0, 0, 0, EvalCell::Known};
    } else if (c.kind == EvalCell::Opaque) {
      uint32_t run = 1;
      while (i + run < sz && run < 8u && st.reg_cell(coff + i + run).kind == EvalCell::Opaque) {
        ++run;
      }
      const uint64_t csid = next_clobber_site_id_++;
      const ValueId u =
          alloc_unknown(run * 8u, UnknownOrigin{UnknownOrigin::Kind::OpaqueReg, node_id, 0, 0, coff + i, run, csid});
      st.write_reg(graph_, coff + i, run, u);
      for (uint32_t b = 0; b < run; ++b) {
        buf[i + b] = EvalCell{u, static_cast<uint8_t>(b), 0, EvalCell::Part};
      }
      i += run;
      continue;
    }
    buf[i] = c;
    ++i;
  }
  if (auto v = EvalState::value_of(graph_, buf, sz)) return *v;
  const uint64_t csid = next_clobber_site_id_++;
  return alloc_unknown(sz * 8u, UnknownOrigin{UnknownOrigin::Kind::OpaqueReg, node_id, 0, 0, coff, sz, csid});
}

// ---------------------------------------------------------------------------
// Entry state seeding
// ---------------------------------------------------------------------------

void EvalWalk::seed_entry_state(EvalState& out_state, WalkPathMeta& out_meta) {
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();

  out_state = EvalState(layout.total_bytes());
  out_meta = WalkPathMeta{};

  // Zero-initialize all architectural register slots.
  for (const auto& cr : layout.compact_regs()) {
    for (uint32_t i = 0; i < cr.size; ++i) {
      out_state.set_reg_cell(cr.compact_off + i, EvalCell{0, 0, 0, EvalCell::Known});
    }
  }

  auto set_concrete_reg = [&](const std::string& nm, uint64_t val, bool is_stack_ptr = false) {
    auto slot = layout.find_reg(nm);
    if (!slot || slot->second == 0 || slot->second > 8) return;
    const auto [off, sz] = *slot;
    erase_u32_range(out_meta.reg_stack_ptr, off, sz);
    erase_iat_u32(out_meta.reg_iat_slot, off, sz, pb);
    for (uint32_t i = 0; i < sz; ++i)
      out_meta.reg_stack_taint.erase(off + i);

    out_state.write_reg(graph_, off, sz, graph_.constant(val, sz * 8u));
    const bool is_stk = opts.fresh_stack && sz == pb && is_stack_ptr && env_.is_stack_frame_va(val);
    if (is_stk) {
      out_meta.reg_stack_ptr[off] = sz;
      for (uint32_t i = 0; i < sz; ++i)
        out_meta.reg_stack_taint.insert(off + i);
    }
  };

  if (opts.fresh_stack) {
    set_concrete_reg(layout.sp_name(), opts.stack_top, /*is_stack_ptr=*/true);
    out_state.write_mem(graph_, opts.stack_top, pb, graph_.constant(opts.sentinel_va, pbits));
  }

  if (opts.teb_base != 0) {
    set_concrete_reg(env_.arch() == Arch::X86_64 ? "GS_OFFSET" : "FS_OFFSET", opts.teb_base);
  }

  for (const auto& [rname, rval] : opts.initial_regs) {
    const bool sp_ov = (to_upper_ascii(rname) == layout.sp_name());
    set_concrete_reg(rname, rval, /*is_stack_ptr=*/sp_ov);
  }

  // Mark caller-stack argument slots opaque BEFORE writing any declared stack-passed `EntryArg`s
  // so declared stack parameters override opaque cells while undeclared bytes stay opaque.
  const ResolvedAbiLayout& entry_layout = env_.entry_abi_layout();
  if (opts.fresh_stack && opts.symbolic_caller_stack_args) {
    const VA caller_lo = opts.stack_top + (env_.arch() == Arch::X86_64 ? 0x28ULL : 0x04ULL);
    VA caller_hi = opts.stack_top + (env_.arch() == Arch::X86_64 ? 0xA8ULL : 0x44ULL);
    for (const AbiParamSlot& p : entry_layout.params) {
      if (!p.in_reg) {
        const VA slot_end = opts.stack_top + p.stack_offset + p.byte_size;
        if (slot_end > caller_hi) caller_hi = slot_end;
      }
    }
    out_state.mark_mem_opaque(caller_lo, caller_hi, /*mark_unset=*/true);
  }

  std::unordered_set<std::string> explicit_init_or_arg;
  for (const auto& [rname, _] : opts.initial_regs) {
    explicit_init_or_arg.insert(to_upper_ascii(rname));
  }
  explicit_init_or_arg.insert(layout.sp_name());
  explicit_init_or_arg.insert("GS_OFFSET");
  explicit_init_or_arg.insert("FS_OFFSET");

  uint32_t sym_id_seq = 100;

  // Chunk wide `EntryReg` ranges into `<= pb`-byte unknowns so every `@karyo.intrinsic.entry_reg`
  // has width `<= ptr_bits` and is never silently zero-extended at lift time.
  auto seed_entry_reg_range = [&](uint32_t off, uint32_t sz) {
    uint32_t cur = 0;
    while (cur < sz) {
      const uint32_t chunk = std::min(pb, sz - cur);
      const uint32_t rid = ++sym_id_seq;
      ValueId u =
          alloc_unknown(chunk * 8u, UnknownOrigin{UnknownOrigin::Kind::EntryReg, 0, rid, 0, off + cur, chunk, 0});
      out_state.write_reg(graph_, off + cur, chunk, u);
      cur += chunk;
    }
  };

  auto bind_abi_param = [&](const AbiParamSlot& p) {
    if (!p.in_reg) {
      ValueId v = alloc_unknown(p.byte_size * 8u,
                                UnknownOrigin{UnknownOrigin::Kind::EntryArg, 0, p.param_index, 0, 0, p.byte_size, 0});
      out_state.write_mem(graph_, opts.stack_top + p.stack_offset, p.byte_size, v);
      return;
    }
    auto slot = layout.find_reg(p.reg_name);
    if (!slot) return;
    explicit_init_or_arg.insert(p.reg_name);
    const auto [off, sz] = *slot;
    erase_u32_range(out_meta.reg_stack_ptr, off, sz);
    erase_iat_u32(out_meta.reg_iat_slot, off, sz, pb);
    for (uint32_t i = 0; i < sz; ++i)
      out_meta.reg_stack_taint.erase(off + i);

    const uint32_t bind_sz = std::min(p.byte_size, sz);
    ValueId v = alloc_unknown(p.byte_size * 8u,
                              UnknownOrigin{UnknownOrigin::Kind::EntryArg, 0, p.param_index, 0, off, bind_sz, 0});
    if (sz < p.byte_size) {
      ValueId tr = graph_.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), v, 0, sz * 8u, 0);
      out_state.write_reg(graph_, off, sz, tr);
    } else {
      out_state.write_reg(graph_, off, p.byte_size, v);
      if (sz > p.byte_size) {
        if (opts.symbolic_non_arg_regs) {
          seed_entry_reg_range(off + p.byte_size, sz - p.byte_size);
        } else {
          for (uint32_t i = p.byte_size; i < sz; ++i) {
            out_state.set_reg_cell(off + i, EvalCell{0, 0, 0, EvalCell::Known});
          }
        }
      }
    }
  };

  auto seed_entry_sym_reg = [&](const std::string& up) {
    auto slot = layout.find_reg(up);
    if (!slot) return;
    const auto [off, sz] = *slot;
    erase_u32_range(out_meta.reg_stack_ptr, off, sz);
    erase_iat_u32(out_meta.reg_iat_slot, off, sz, pb);
    for (uint32_t i = 0; i < sz; ++i)
      out_meta.reg_stack_taint.erase(off + i);
    seed_entry_reg_range(off, sz);
  };

  if (opts.abi.is_custom()) {
    std::unordered_set<std::string> bound_arg_regs;
    for (const AbiParamSlot& p : entry_layout.params) {
      bind_abi_param(p);
      if (p.in_reg) bound_arg_regs.insert(p.reg_name);
    }
    for (const auto& sr : opts.symbolic_regs) {
      const std::string up = to_upper_ascii(sr);
      if (bound_arg_regs.contains(up)) continue;
      explicit_init_or_arg.insert(up);
      seed_entry_sym_reg(up);
    }
  } else {
    std::vector<std::string> sym_regs = opts.symbolic_regs;
    if (sym_regs.empty()) {
      for (const AbiParamSlot& p : entry_layout.params) {
        if (p.in_reg) sym_regs.push_back(p.reg_name);
      }
    }
    std::unordered_map<std::string, const AbiParamSlot*> reg_to_param;
    for (const AbiParamSlot& p : entry_layout.params) {
      if (p.in_reg) reg_to_param.emplace(p.reg_name, &p);
    }
    std::unordered_set<std::string> bound_arg_regs;
    for (const auto& sr : sym_regs) {
      const std::string up = to_upper_ascii(sr);
      if (auto it = reg_to_param.find(up); it != reg_to_param.end() && bound_arg_regs.insert(up).second) {
        bind_abi_param(*it->second);
        continue;
      }
      if (bound_arg_regs.contains(up)) continue;
      explicit_init_or_arg.insert(up);
      seed_entry_sym_reg(up);
    }
  }

  if (opts.symbolic_non_arg_regs) {
    uint32_t gpr_idx = 0;
    for (const char* r : state_gpr_order(env_.arch())) {
      if (std::string_view(r) == layout.sp_name()) continue;
      ++gpr_idx;
      if (!explicit_init_or_arg.contains(r)) {
        if (auto slot = layout.find_reg(r)) {
          const auto [off, sz] = *slot;
          erase_u32_range(out_meta.reg_stack_ptr, off, sz);
          erase_iat_u32(out_meta.reg_iat_slot, off, sz, pb);
          for (uint32_t i = 0; i < sz; ++i)
            out_meta.reg_stack_taint.erase(off + i);
          ValueId base = alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::EntryReg, 0, gpr_idx, 0, off, pb, 0});
          out_state.write_reg(graph_, off, std::min(sz, pb), base);
        }
      }
    }
    for (const char* fl : kX86CoreStatusFlags) {
      if (!explicit_init_or_arg.contains(fl)) {
        seed_entry_sym_reg(fl);
      }
    }
    // Seed undeclared volatile/parameter XMM registers (`XMM0..XMM5`) as `EntryReg` so functions
    // reading floating-point/vector parameters without a declared `FuncAbi` fail closed at COFF
    // emission instead of silently folding `XMM0..3` to concrete `0.0`.
    const uint32_t vol_xmms = X86SimdLayout::volatile_vec_count(env_.arch());
    for (uint32_t i = 0; i < vol_xmms; ++i) {
      const std::string xmm = "XMM" + std::to_string(i);
      const std::string ymm = "YMM" + std::to_string(i);
      const std::string zmm = "ZMM" + std::to_string(i);
      if (!explicit_init_or_arg.contains(xmm) && !explicit_init_or_arg.contains(ymm) &&
          !explicit_init_or_arg.contains(zmm)) {
        seed_entry_sym_reg(xmm);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Worklist & graph management
// ---------------------------------------------------------------------------

uint64_t EvalWalk::alloc_deterministic_synthetic_tag(WalkNodeKey& key, uint64_t kind_tag, const WalkNodeKey& from_key,
                                                     uint64_t edge_tag, uint64_t extra1, uint64_t extra2) const {
  key.decides_tag = make_deterministic_synthetic_tag(kind_tag, from_key, edge_tag, extra1, extra2);
  while (key.decides_tag == 0 || key_to_node_.contains(key)) {
    key.decides_tag = (key.decides_tag ^ 1ULL) * kFnv1aPrime;
  }
  return key.decides_tag;
}

uint32_t EvalWalk::get_or_create_node(const WalkNodeKey& key, uint32_t topo_depth) {
  if (auto it = key_to_node_.find(key); it != key_to_node_.end()) {
    return it->second;
  }
  const uint32_t id = static_cast<uint32_t>(nodes_.size());
  nodes_.emplace_back();
  WalkNode& n = nodes_.back();
  n.id = id;
  n.key = key;
  n.addr = key.base.addr;
  n.insn_idx = key.insn_idx;
  n.op_idx = key.op_idx;
  n.topo_depth = topo_depth;
  key_to_node_.emplace(key, id);
  dirty_nodes_.insert(id);
  return id;
}

void EvalWalk::unqueue_node(uint32_t node_id) {
  if (auto it = queued_key_.find(node_id); it != queued_key_.end()) {
    ready_queue_.erase(it->second);
    queued_key_.erase(it);
  }
}

void EvalWalk::enqueue_ready(uint32_t node_id) {
  if (node_id >= nodes_.size() || nodes_[node_id].dead) return;
  unqueue_node(node_id);
  const auto key =
      std::make_tuple(nodes_[node_id].topo_depth, nodes_[node_id].revisit_count, nodes_[node_id].addr, node_id);
  ready_queue_.insert(key);
  queued_key_.emplace(node_id, key);
}

void EvalWalk::bump_topo_depth(uint32_t root_id, uint32_t min_depth) {
  const size_t n_nodes = nodes_.size();
  if (root_id >= n_nodes || nodes_[root_id].dead || nodes_[root_id].topo_depth >= min_depth) return;

  // Propagate monotone topological depth forward along existing non-back-edges in ascending
  // pre-bump `topo_depth` order (a valid topological order of the existing DAG), so every
  // affected node is popped at most once (`O(K log K)` with zero exponential re-pushes).
  if (bump_gen_.size() < n_nodes) {
    bump_gen_.resize(n_nodes, 0);
    bump_old_depth_.resize(n_nodes, 0);
  }
  if (++bump_epoch_ == 0) {
    std::fill(bump_gen_.begin(), bump_gen_.end(), 0);
    bump_epoch_ = 1;
  }
  const uint32_t gen = bump_epoch_;

  using HeapElem = std::pair<uint32_t, uint32_t>;  // (old_topo_depth, node_id)
  std::priority_queue<HeapElem, std::vector<HeapElem>, std::greater<HeapElem>> pq;

  bump_gen_[root_id] = gen;
  bump_old_depth_[root_id] = nodes_[root_id].topo_depth;
  nodes_[root_id].topo_depth = min_depth;
  if (queued_key_.contains(root_id)) enqueue_ready(root_id);
  pq.emplace(bump_old_depth_[root_id], root_id);

  while (!pq.empty()) {
    const uint32_t cur_id = pq.top().second;
    pq.pop();
    const WalkNode& cur = nodes_[cur_id];
    if (cur.dead) continue;
    const uint32_t next_d = cur.topo_depth + 1u;
    for (uint32_t succ_id : cur.outgoing) {
      if (succ_id == cur_id || succ_id == root_id || succ_id >= n_nodes || nodes_[succ_id].dead) continue;
      WalkNode& succ = nodes_[succ_id];
      if (succ.topo_depth >= next_d) continue;
      bool back = false;
      for (const WalkIncoming& inc : succ.incoming) {
        if (inc.from_node == cur_id && inc.is_back_edge) {
          back = true;
          break;
        }
      }
      if (back) continue;
      const bool first_touch = (bump_gen_[succ_id] != gen);
      if (first_touch) {
        bump_gen_[succ_id] = gen;
        bump_old_depth_[succ_id] = succ.topo_depth;
        succ.topo_depth = next_d;
        if (queued_key_.contains(succ_id)) enqueue_ready(succ_id);
        pq.emplace(bump_old_depth_[succ_id], succ_id);
      } else {
        // Already queued (or already popped on an unmarked cycle): update depth without re-queuing.
        succ.topo_depth = next_d;
        if (queued_key_.contains(succ_id)) enqueue_ready(succ_id);
      }
    }
  }
}

void EvalWalk::erase_incoming_from(WalkNode& succ, uint32_t from_id) {
  auto& inc = succ.incoming;
  inc.erase(std::remove_if(inc.begin(), inc.end(), [&](const WalkIncoming& e) { return e.from_node == from_id; }),
            inc.end());
}

void EvalWalk::sync_way_phi_domain(WalkNode& node) {
  if (node.way_phi == 0) return;
  std::vector<uint64_t> surviving_ways;
  surviving_ways.reserve(node.incoming.size());
  for (const auto& inc : node.incoming) {
    surviving_ways.push_back(inc.way_value);
  }
  if (!surviving_ways.empty()) {
    facts_.set_values(node.way_phi, std::move(surviving_ways));
  } else {
    for (const auto& m : node.merges) {
      merge_defs_.erase(m.phi_value);
      merge_way_phi_.erase(m.phi_value);
      merge_arm_is_stack_ptr_.erase(m.phi_value);
    }
  }
}

void EvalWalk::cleanup_dropped_successor(uint32_t seed_id) {
  std::deque<uint32_t> q;
  std::unordered_set<uint32_t> seen;
  q.push_back(seed_id);
  seen.insert(seed_id);
  while (!q.empty()) {
    const uint32_t nid = q.front();
    q.pop_front();
    if (nid >= nodes_.size() || nid == entry_node_id_) continue;
    WalkNode& n = nodes_[nid];
    if (n.dead) continue;
    if (n.incoming.empty()) {
      record_torn_down_expanded_site(n);
      if (n.evaluated && n.key.is_block_entry()) {
        if (auto it = nodes_per_va_.find(n.addr); it != nodes_per_va_.end() && it->second > 0) --it->second;
      }
      n.dead = true;
      unqueue_node(nid);
      key_to_node_.erase(n.key);
      if (n.term.open_site) site_id_to_node_.erase(n.term.open_site->site_id);
      if (n.call && n.call->is_tail_sentinel && n.call->tail_site_id != 0) {
        site_id_to_node_.erase(n.call->tail_site_id);
      }
      for (const auto& m : n.merges) {
        merge_defs_.erase(m.phi_value);
        merge_way_phi_.erase(m.phi_value);
        merge_arm_is_stack_ptr_.erase(m.phi_value);
      }
      n.ret_sites.clear();
      std::vector<uint32_t> prev_out = std::move(n.outgoing);
      n.outgoing.clear();
      for (uint32_t sid : prev_out) {
        if (sid >= nodes_.size()) continue;
        erase_incoming_from(nodes_[sid], nid);
        if (seen.insert(sid).second) q.push_back(sid);
      }
    } else if (!n.evaluated) {
      dirty_nodes_.insert(nid);
      rebuild_node_entry_state(n);
    } else if (!n.is_loop_header) {
      dirty_nodes_.insert(nid);
      sync_way_phi_domain(n);
      const uint32_t drop_revisit_lim = std::max<uint32_t>(env_.opts().budgets.max_node_revisits, 4u);
      if (n.revisit_count < drop_revisit_lim) {
        n.pending_rebuild = true;
        enqueue_ready(nid);
      }
    } else if (!n.has_seen_back_edge) {
      dirty_nodes_.insert(nid);
      const uint32_t lim = std::max<uint32_t>(env_.opts().budgets.max_node_revisits, 4u);
      if (n.incoming.size() == 1 && n.revisit_count <= lim) {
        n.is_loop_header = false;
        n.pending_rebuild = true;
        enqueue_ready(nid);
      } else if (n.revisit_count < lim) {
        n.pending_rebuild = true;
        enqueue_ready(nid);
      } else {
        update_loop_header_phi_domains(n);
      }
    } else {
      dirty_nodes_.insert(nid);
      bool has_back_edge = false;
      bool has_non_back_edge = false;
      for (const WalkIncoming& inc : n.incoming) {
        const bool is_back = inc.is_back_edge || inc.from_node == nid || can_reach(nid, inc.from_node, nodes_.size());
        if (is_back) has_back_edge = true;
        else has_non_back_edge = true;
      }
      if (has_non_back_edge && has_back_edge) {
        update_loop_header_phi_domains(n);
      }
    }
  }
}

void EvalWalk::clear_outgoing_edges(uint32_t from_id) {
  std::deque<uint32_t> clear_q;
  clear_q.push_back(from_id);

  while (!clear_q.empty()) {
    const uint32_t cur_id = clear_q.front();
    clear_q.pop_front();
    WalkNode& cur = nodes_[cur_id];
    if (cur.term.open_site) {
      site_id_to_node_.erase(cur.term.open_site->site_id);
    }
    if (cur.call && cur.call->is_tail_sentinel && cur.call->tail_site_id != 0) {
      site_id_to_node_.erase(cur.call->tail_site_id);
    }
    std::vector<uint32_t> prev_out = std::move(cur.outgoing);
    cur.outgoing.clear();
    for (uint32_t succ_id : prev_out) {
      if (succ_id >= nodes_.size()) continue;
      WalkNode& succ = nodes_[succ_id];
      erase_incoming_from(succ, cur_id);
      // Recursively tear down orphaned synthetic child nodes (case transfers, mid-block forks, post-call tails)
      // so stale edges & site IDs never pollute live joins upon re-evaluation.
      if (!succ.dead && !succ.key.is_block_entry() && succ.incoming.empty() && succ_id != entry_node_id_) {
        record_torn_down_expanded_site(succ);
        succ.dead = true;
        unqueue_node(succ_id);
        key_to_node_.erase(succ.key);
        for (const auto& m : succ.merges) {
          merge_defs_.erase(m.phi_value);
          merge_way_phi_.erase(m.phi_value);
          merge_arm_is_stack_ptr_.erase(m.phi_value);
        }
        succ.ret_sites.clear();
        clear_q.push_back(succ_id);
      } else if (!succ.dead && succ.key.is_block_entry() && succ_id != from_id) {
        dirty_nodes_.insert(succ_id);
        if (succ.incoming.empty()) {
          record_torn_down_expanded_site(succ);
        }
        if (cur_id == from_id) {
          reemit_prev_outgoing_.insert(succ_id);
        } else {
          deferred_dropped_succs_.insert(succ_id);
        }
      } else if (!succ.dead && succ_id != from_id) {
        dirty_nodes_.insert(succ_id);
      }
    }
  }
}

EvalWalk::ReachResult EvalWalk::can_reach_bounded(uint32_t src_id, uint32_t dst_id, size_t max_visit) const {
  const size_t n_nodes = nodes_.size();
  if (src_id >= n_nodes || dst_id >= n_nodes || nodes_[src_id].dead || nodes_[dst_id].dead) {
    return ReachResult::No;
  }
  if (src_id == dst_id) return ReachResult::Yes;
  if (nodes_[src_id].outgoing.empty()) return ReachResult::No;
  if (reach_gen_.size() < n_nodes) reach_gen_.resize(n_nodes, 0);
  if (++reach_epoch_ == 0) {
    std::fill(reach_gen_.begin(), reach_gen_.end(), 0);
    reach_epoch_ = 1;
  }
  const uint32_t gen = reach_epoch_;
  reach_q_.clear();
  reach_q_.push_back(src_id);
  reach_gen_[src_id] = gen;
  size_t head = 0;
  size_t visited = 1;
  while (head < reach_q_.size()) {
    if (visited > max_visit) return ReachResult::Unknown;
    const uint32_t cur = reach_q_[head++];
    for (uint32_t nxt : nodes_[cur].outgoing) {
      if (nxt == dst_id) return ReachResult::Yes;
      if (nxt < n_nodes && !nodes_[nxt].dead && reach_gen_[nxt] != gen) {
        reach_gen_[nxt] = gen;
        reach_q_.push_back(nxt);
        ++visited;
      }
    }
  }
  return ReachResult::No;
}

bool EvalWalk::can_reach(uint32_t src_id, uint32_t dst_id, size_t max_visit) const {
  return can_reach_bounded(src_id, dst_id, max_visit) == ReachResult::Yes;
}

bool EvalWalk::can_reach_nontrivial(uint32_t src_id, uint32_t dst_id, size_t max_visit) const {
  const size_t n_nodes = nodes_.size();
  if (src_id >= n_nodes || dst_id >= n_nodes || nodes_[src_id].dead) return false;
  if (reach_gen_.size() < n_nodes) reach_gen_.resize(n_nodes, 0);
  if (++reach_epoch_ == 0) {
    std::fill(reach_gen_.begin(), reach_gen_.end(), 0);
    reach_epoch_ = 1;
  }
  const uint32_t gen = reach_epoch_;
  reach_q_.clear();
  reach_gen_[src_id] = gen;
  size_t visited = 0;
  for (uint32_t nxt : nodes_[src_id].outgoing) {
    if (nxt == dst_id) return true;
    if (nxt < n_nodes && !nodes_[nxt].dead && reach_gen_[nxt] != gen) {
      reach_gen_[nxt] = gen;
      reach_q_.push_back(nxt);
      ++visited;
    }
  }
  size_t head = 0;
  while (head < reach_q_.size() && visited <= max_visit) {
    const uint32_t cur = reach_q_[head++];
    for (uint32_t nxt : nodes_[cur].outgoing) {
      if (nxt == dst_id) return true;
      if (nxt < n_nodes && !nodes_[nxt].dead && reach_gen_[nxt] != gen) {
        reach_gen_[nxt] = gen;
        reach_q_.push_back(nxt);
        ++visited;
      }
    }
  }
  return false;
}

uint32_t EvalWalk::compute_from_ancestors(uint32_t from_id, bool& out_has_ext_call) const {
  out_has_ext_call = false;
  const size_t n_nodes = nodes_.size();
  if (from_anc_gen_.size() < n_nodes) from_anc_gen_.resize(n_nodes, 0);
  if (++from_anc_epoch_ == 0) {
    std::fill(from_anc_gen_.begin(), from_anc_gen_.end(), 0);
    from_anc_epoch_ = 1;
  }
  const uint32_t gen = from_anc_epoch_;
  if (from_id >= n_nodes || nodes_[from_id].dead) return gen;
  reach_q_.clear();
  from_anc_gen_[from_id] = gen;
  reach_q_.push_back(from_id);
  for (size_t head = 0; head < reach_q_.size(); ++head) {
    const uint32_t cur = reach_q_[head];
    if (nodes_[cur].call.has_value()) out_has_ext_call = true;
    for (const WalkIncoming& inc : nodes_[cur].incoming) {
      const uint32_t pred = inc.from_node;
      if (pred < n_nodes && !nodes_[pred].dead && from_anc_gen_[pred] != gen) {
        from_anc_gen_[pred] = gen;
        reach_q_.push_back(pred);
      }
    }
  }
  return gen;
}

bool EvalWalk::is_post_call_divergent_reentry(uint32_t cand_id, uint32_t from_id, const EvalState& st_cur,
                                              const WalkPathMeta& meta_cur, uint32_t& from_anc_gen,
                                              bool& from_anc_has_ext_call) const {
  if (external_calls_ == 0 || cand_id == from_id) return false;
  if (from_anc_gen != 0 && !from_anc_has_ext_call) return false;
  const size_t n_nodes = nodes_.size();
  if (cand_id >= n_nodes || from_id >= n_nodes) return false;
  const WalkNode& cn = nodes_[cand_id];
  if (cn.dead || !cn.evaluated || nodes_[from_id].dead) return false;
  if (reemit_prev_outgoing_.contains(cand_id) ||
      (!nodes_[from_id].key.is_block_entry() && deferred_dropped_succs_.contains(cand_id))) {
    return false;
  }

  // Only candidates that can reach `from_id` can form a cycle on merge.
  if (from_anc_gen != 0) {
    if (cand_id >= from_anc_gen_.size() || from_anc_gen_[cand_id] != from_anc_gen) return false;
  } else {
    if (can_reach_bounded(cand_id, from_id, /*max_visit=*/128) == ReachResult::No) return false;
    from_anc_gen = compute_from_ancestors(from_id, from_anc_has_ext_call);
    if (!from_anc_has_ext_call || cand_id >= from_anc_gen_.size() || from_anc_gen_[cand_id] != from_anc_gen) {
      return false;
    }
  }

  // Mark every live node that can reach `cand_id` (`rev_reach_gen_ == rev_gen`). Any external
  // call node outside this set lies strictly downstream of `cand_id`'s current SCC.
  if (rev_reach_gen_.size() < n_nodes) rev_reach_gen_.resize(n_nodes, 0);
  if (++rev_reach_epoch_ == 0) {
    std::fill(rev_reach_gen_.begin(), rev_reach_gen_.end(), 0);
    rev_reach_epoch_ = 1;
  }
  const uint32_t rev_gen = rev_reach_epoch_;
  reach_q_.clear();
  rev_reach_gen_[cand_id] = rev_gen;
  reach_q_.push_back(cand_id);
  for (size_t head = 0; head < reach_q_.size(); ++head) {
    const uint32_t cur = reach_q_[head];
    for (const WalkIncoming& inc : nodes_[cur].incoming) {
      const uint32_t pred = inc.from_node;
      if (pred < n_nodes && !nodes_[pred].dead && rev_reach_gen_[pred] != rev_gen) {
        rev_reach_gen_[pred] = rev_gen;
        reach_q_.push_back(pred);
      }
    }
  }

  const bool from_is_outside_call = nodes_[from_id].call.has_value() && rev_reach_gen_[from_id] != rev_gen;

  // Collect the pre-call subgraph `reach_q_` reachable from `cand_id` without traversing any
  // external-call node strictly outside `cand_id`'s SCC. If `from_id` is reached cleanly, a
  // path exists that never crosses an outside-SCC external call.
  if (reach_gen_.size() < n_nodes) reach_gen_.resize(n_nodes, 0);
  if (++reach_epoch_ == 0) {
    std::fill(reach_gen_.begin(), reach_gen_.end(), 0);
    reach_epoch_ = 1;
  }
  const uint32_t gen = reach_epoch_;
  reach_q_.clear();
  reach_q_.push_back(cand_id);
  reach_gen_[cand_id] = gen;
  for (size_t head = 0; head < reach_q_.size(); ++head) {
    const uint32_t cur = reach_q_[head];
    for (uint32_t nxt : nodes_[cur].outgoing) {
      if (nxt == from_id) {
        if (!from_is_outside_call) return false;
        continue;
      }
      if (nxt < n_nodes && !nodes_[nxt].dead && reach_gen_[nxt] != gen) {
        if (nodes_[nxt].call.has_value() && rev_reach_gen_[nxt] != rev_gen) continue;
        reach_gen_[nxt] = gen;
        reach_q_.push_back(nxt);
      }
    }
  }

  // Every path from `cand_id` to `from_id` crosses an outside-SCC external call. Distinguish
  // genuine guarded in-loop API calls from post-call re-entries into shared loops/helpers by
  // checking divergence on key expressions, code-pointer registers, code-pointer memory slots
  // read in the pre-call subgraph, or concrete control-flow dependencies of indirect-transfer
  // or dispatcher nodes in the pre-call subgraph.
  const auto& opts = env_.opts();
  const uint32_t pb = env_.ptr_bytes();
  if (!opts.node_key.key_exprs.empty()) {
    EvalStateView pv(cn.entry_state, cn.entry_meta, env_.overlay(), env_.layout(), opts, env_.arenas(), cn.addr);
    EvalStateView sv(st_cur, meta_cur, env_.overlay(), env_.layout(), opts, env_.arenas(), cn.addr);
    for (const auto& ke : opts.node_key.key_exprs) {
      if (!ke) continue;
      auto pkv = pv.eval(*ke);
      auto skv = sv.eval(*ke);
      if (pkv.has_value() != skv.has_value() || (pkv && *pkv != *skv)) return true;
    }
  }
  if (!agrees_on_code_ptr_regs(cn.entry_state, st_cur)) return true;

  for (uint32_t u_id : reach_q_) {
    const WalkNode& u = nodes_[u_id];
    if (!u.evaluated || !u.key.is_block_entry()) continue;
    const bool u_indirect_or_disp = env_.get_or_lift_block(u.addr).has_indirect_transfer ||
                                    in_va_ranges(u.addr, opts.node_key.dispatcher_ranges) ||
                                    (opts.node_key.vpc_expr && u.key.base.vpc == 0);
    for (const auto& [mva, sz] : u.cf_deps.mems) {
      const auto pv = env_.read_concrete_mem_u64(cn.entry_state, cn.entry_meta, mva, sz);
      const auto cv = env_.read_concrete_mem_u64(st_cur, meta_cur, mva, sz);
      if (sz == pb) {
        const bool p_code = pv && env_.is_exec_code_va(*pv);
        const bool c_code = cv && env_.is_exec_code_va(*cv);
        if ((p_code || c_code) && pv != cv) return true;
      }
      if (u_indirect_or_disp && (pv.has_value() != cv.has_value() || (pv && *pv != *cv))) return true;
    }
    if (u_indirect_or_disp) {
      for (const auto& [coff, sz] : u.cf_deps.regs) {
        const auto pv = cn.entry_state.read_known_reg(coff, sz);
        const auto cv = st_cur.read_known_reg(coff, sz);
        if (pv.has_value() != cv.has_value() || (pv && *pv != *cv)) return true;
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Top-level run / continue_run / drain
// ---------------------------------------------------------------------------

void EvalWalk::run() {
  if (!nodes_.empty()) return;
  EvalState init_st;
  WalkPathMeta init_meta;
  seed_entry_state(init_st, init_meta);

  const VA entry_va = env_.opts().entry_va;
  const VA init_vpc = env_.eval_vpc(init_st, init_meta);
  const uint64_t init_rsp = env_.track_rsp_for(entry_va, init_st);

  WalkNodeKey root_key;
  root_key.base = env_.make_node_key(init_st, init_meta, entry_va, init_vpc, init_rsp, 0);
  entry_node_id_ = get_or_create_node(root_key, /*topo_depth=*/0);

  WalkIncoming syn;
  syn.from_node = kSyntheticEntryPred;
  syn.edge_tag = 0;
  syn.state = std::move(init_st);
  syn.meta = std::move(init_meta);
  nodes_[entry_node_id_].incoming.push_back(std::move(syn));
  rebuild_node_entry_state(nodes_[entry_node_id_]);
  enqueue_ready(entry_node_id_);

  drain_ready_queue();
}

void EvalWalk::continue_run() {
  facts_.clear_caches();
  drain_ready_queue();
}

uint32_t EvalWalk::reopen_per_va_capped() {
  const uint32_t lim = env_.opts().budgets.max_nodes_per_va;
  uint32_t reopened = 0;
  for (WalkNode& n : nodes_) {
    if (n.dead || n.evaluated || n.term.kind != WalkTerminator::Kind::Unexplored ||
        n.term.unexplored_reason != "max_nodes_per_va_cap") {
      continue;
    }
    if (lim == 0 || nodes_per_va_[n.addr] < lim) {
      n.term = WalkTerminator{};
      dirty_nodes_.insert(n.id);
      enqueue_ready(n.id);
      ++reopened;
    }
  }
  return reopened;
}

void EvalWalk::drain_ready_queue() {
  max_nodes_unresolved_.clear();
  const uint32_t max_nodes = env_.opts().budgets.max_nodes;
  const uint32_t max_nodes_per_va = env_.opts().budgets.max_nodes_per_va;

  auto flush_deferred_if_no_synthetic_pending = [&]() {
    if (deferred_dropped_succs_.empty()) return;
    for (const auto& tup : ready_queue_) {
      const uint32_t nid = std::get<3>(tup);
      if (nid < nodes_.size() && !nodes_[nid].dead && !nodes_[nid].key.is_block_entry()) {
        return;
      }
    }
    std::vector<uint32_t> to_clean(deferred_dropped_succs_.begin(), deferred_dropped_succs_.end());
    deferred_dropped_succs_.clear();
    for (uint32_t sid : to_clean) {
      cleanup_dropped_successor(sid);
    }
  };

  while ((!ready_queue_.empty() || !deferred_dropped_succs_.empty()) && nodes_emitted_ < max_nodes) {
    flush_deferred_if_no_synthetic_pending();
    if (ready_queue_.empty()) break;
    const auto top = *ready_queue_.begin();
    ready_queue_.erase(ready_queue_.begin());
    const uint32_t node_id = std::get<3>(top);
    queued_key_.erase(node_id);
    if (node_id >= nodes_.size() || nodes_[node_id].dead) continue;
    if (max_nodes_per_va > 0 && nodes_[node_id].key.is_block_entry() && !nodes_[node_id].evaluated &&
        nodes_per_va_[nodes_[node_id].addr] >= max_nodes_per_va) {
      WalkNode& cap_n = nodes_[node_id];
      cap_n.pending_rebuild = false;
      cap_n.term.kind = WalkTerminator::Kind::Unexplored;
      cap_n.term.unexplored_va = cap_n.addr;
      cap_n.term.unexplored_reason = "max_nodes_per_va_cap";
      dirty_nodes_.insert(node_id);
      continue;
    }
    evaluate_node(node_id);
  }
  if (ready_queue_.empty() && !deferred_dropped_succs_.empty()) {
    flush_deferred_if_no_synthetic_pending();
  }

  if (!ready_queue_.empty() && nodes_emitted_ >= max_nodes) {
    ++max_nodes_hits_;
    for (const auto& tup : ready_queue_) {
      const uint32_t nid = std::get<3>(tup);
      if (nid >= nodes_.size() || nodes_[nid].dead) continue;
      WalkNode& n = nodes_[nid];
      max_nodes_unresolved_.push_back(ConcolicUnresolvedSite{n.addr, n.key.base.vpc, "max_nodes_cap"});
      if (!n.evaluated && n.term.kind == WalkTerminator::Kind::None) {
        n.term.kind = WalkTerminator::Kind::Unexplored;
        n.term.unexplored_va = n.addr;
        n.term.unexplored_reason = "max_nodes_cap";
        dirty_nodes_.insert(nid);
      }
    }
  }

  if (ready_queue_.empty()) {
    prune_unreachable_nodes();
  }
  rebuild_torn_down_targets_.clear();
}

// ---------------------------------------------------------------------------
// Node evaluation
// ---------------------------------------------------------------------------

void EvalWalk::mark_reachable_domain_dirty(uint32_t root_id) {
  if (root_id >= nodes_.size()) return;
  if (reach_gen_.size() < nodes_.size()) reach_gen_.resize(nodes_.size(), 0);
  if (++reach_epoch_ == 0) {
    std::fill(reach_gen_.begin(), reach_gen_.end(), 0);
    reach_epoch_ = 1;
  }
  const uint32_t epoch = reach_epoch_;
  reach_q_.clear();
  reach_gen_[root_id] = epoch;
  reach_q_.push_back(root_id);
  for (size_t head = 0; head < reach_q_.size(); ++head) {
    const uint32_t u = reach_q_[head];
    for (uint32_t v : nodes_[u].outgoing) {
      if (v >= nodes_.size() || nodes_[v].dead || reach_gen_[v] == epoch) continue;
      reach_gen_[v] = epoch;
      if (nodes_[v].evaluated) nodes_[v].domain_dirty = true;
      reach_q_.push_back(v);
    }
  }
}

void EvalWalk::evaluate_node(uint32_t node_id) {
  {
    WalkNode& n = nodes_[node_id];
    if (n.dead) return;
    if (n.incoming.empty() && node_id != entry_node_id_) return;
    dirty_nodes_.insert(node_id);
    if (n.pending_rebuild) {
      n.pending_rebuild = false;
      ++n.revisit_count;
      std::unordered_map<ValueId, std::optional<std::vector<uint64_t>>> before_doms;
      before_doms.reserve(n.merges.size() * 2 + 1);
      for (const auto& m : n.merges) {
        const auto* d = facts_.registered_values(m.phi_value);
        before_doms.emplace(m.phi_value, d ? std::optional<std::vector<uint64_t>>(*d) : std::nullopt);
      }
      rebuild_node_entry_state(n);
      bool carried_dom_changed = false;
      for (const auto& [phi_val, old_dom] : before_doms) {
        const auto* d = facts_.registered_values(phi_val);
        if ((d != nullptr) != old_dom.has_value() || (d != nullptr && *d != *old_dom)) {
          carried_dom_changed = true;
          break;
        }
      }
      if (carried_dom_changed) mark_reachable_domain_dirty(node_id);
    }
    n.domain_dirty = false;
    if (n.key.base.vpc != 0) seen_vpcs_.insert(n.key.base.vpc);
    if (n.key.is_block_entry()) {
      ++nodes_emitted_;
      if (!n.evaluated) ++nodes_per_va_[n.addr];
    }

    reemit_prev_outgoing_.clear();
    reemit_reattached_.clear();
    if (n.evaluated) {
      for (uint32_t old_succ : n.outgoing) {
        reemit_prev_outgoing_.insert(old_succ);
      }
    }
    clear_outgoing_edges(node_id);
    n.effects.clear();
    n.call.reset();
    n.term = WalkTerminator{};
    n.ret_sites.clear();
    n.cf_deps = WalkCfDeps{};
    n.evaluated = true;
  }

  const VA node_addr = nodes_[node_id].addr;
  const size_t start_insn = nodes_[node_id].insn_idx;
  const size_t start_op = nodes_[node_id].op_idx;
  const CachedBlock& blk = env_.get_or_lift_block(node_addr);

  EvalState st = nodes_[node_id].entry_state;
  WalkPathMeta meta = nodes_[node_id].entry_meta;
  std::map<uint64_t, EvalCell> uniques = nodes_[node_id].entry_uniques;
  const auto init_u_stk = nodes_[node_id].entry_unique_stack_ptr;
  const auto init_u_iat = nodes_[node_id].entry_unique_iat_slot;
  const bool init_atomic_active = nodes_[node_id].entry_atomic_active;
  const ValueId init_atomic_old = nodes_[node_id].entry_atomic_old_val;
  const ValueId init_atomic_new = nodes_[node_id].entry_atomic_new_val;
  const std::optional<VA> init_forced_store_va = nodes_[node_id].entry_forced_store_va;
  const std::map<ValueId, uint64_t> entry_known = nodes_[node_id].entry_known;
  const ValueFacts::Constraints entry_constraints = nodes_[node_id].entry_constraints;

  std::vector<EvalEffect> effects;
  WalkCfDeps cf_deps;
  const bool record_deps = nodes_[node_id].key.is_block_entry();

  BlockEvaluator::Context bctx{
      env_,
      graph_,
      facts_,
      unknown_origins_,
      stack_derived_values_,
      [this](ValueId v) { return expand_for_facts(v); },
      next_clobber_site_id_,
      stack_base_val_,
      caller_stack_base_val_,
      node_id,
      node_addr,
      entry_known,
      entry_constraints,
      record_deps ? &cf_deps : nullptr,
  };
  BlockEvaluator bev(std::move(bctx), st, meta, uniques, effects, &init_u_stk, &init_u_iat, init_atomic_active,
                     init_atomic_old, init_atomic_new, init_forced_store_va);
  BlockEvalStop stop = bev.evaluate(blk, start_insn, start_op);

  nodes_[node_id].effects = std::move(effects);
  nodes_[node_id].exit_stack_addr_escaped = meta.stack_addr_escaped;
  nodes_[node_id].exit_sym_stack_ptr_spilled = meta.sym_stack_ptr_spilled;
  if (record_deps) {
    nodes_[node_id].cf_deps = std::move(cf_deps);
  }

  const VA site_pc = stop.insn_va ? stop.insn_va : node_addr;

  auto emit_fallthrough_or_transfer = [&](VA target_va) {
    CallEffect dummy;
    const WalkTargetKind k =
        env_.classify_transfer(st, meta, true, target_va, /*is_call_or_jmp_out=*/false, dummy, site_pc,
                               /*record_auto_bound=*/false, /*bypass_defer=*/false, std::nullopt,
                               /*is_fallthrough=*/true);
    if (k == WalkTargetKind::InternalCode) {
      const uint32_t tid =
          route_to_target(node_id, /*edge_tag=*/0, target_va, st, meta, entry_known, entry_constraints);
      nodes_[node_id].term.kind = WalkTerminator::Kind::Branch;
      nodes_[node_id].term.target = tid;
      add_unique_u32(nodes_[node_id].outgoing, tid);
    } else {
      handle_control_transfer(node_id, site_pc, stop.insn_next_va, WalkIndirectXferKind::Jmp,
                              graph_.constant(target_va, env_.ptr_bits()), false, std::nullopt, st, meta, entry_known,
                              entry_constraints, std::nullopt, /*bypass_defer=*/false);
    }
  };

  switch (stop.kind) {
    case BlockEvalStop::Kind::Fallthrough: {
      emit_fallthrough_or_transfer(stop.fallthrough_va);
      break;
    }

    case BlockEvalStop::Kind::Transfer: {
      handle_control_transfer(node_id, site_pc, stop.insn_next_va, stop.xfer_kind, stop.target_val,
                              stop.target_is_stack_ptr, stop.target_iat_slot, st, meta, entry_known, entry_constraints,
                              stop.ret_meta, /*bypass_defer=*/false);
      break;
    }

    case BlockEvalStop::Kind::CondBranch: {
      if (stop.true_va == stop.false_va) {
        meta.branch_tag = 0;
        if (stop.true_va == stop.insn_next_va) {
          emit_fallthrough_or_transfer(stop.true_va);
        } else {
          handle_control_transfer(node_id, site_pc, stop.insn_next_va, WalkIndirectXferKind::Jmp,
                                  graph_.constant(stop.true_va, env_.ptr_bits()), false, std::nullopt, st, meta,
                                  entry_known, entry_constraints, std::nullopt, /*bypass_defer=*/false);
        }
        break;
      }

      const ValueId exp_c = expand_for_facts(stop.branch_cond);
      const ValueFacts::Constraints* cptr = entry_constraints.empty() ? nullptr : &entry_constraints;
      if (auto cvals = facts_.values(exp_c, 2, cptr); cvals && !cvals->empty()) {
        bool any_zero = false;
        bool any_nz = false;
        for (uint64_t v : *cvals) {
          if (v == 0) any_zero = true;
          else any_nz = true;
        }
        if (any_zero != any_nz) {
          const VA taken_va = any_nz ? stop.true_va : stop.false_va;
          meta.branch_tag = 0;
          if (!any_nz && taken_va == stop.insn_next_va) {
            emit_fallthrough_or_transfer(taken_va);
          } else {
            handle_control_transfer(node_id, site_pc, stop.insn_next_va, WalkIndirectXferKind::Jmp,
                                    graph_.constant(taken_va, env_.ptr_bits()), false, std::nullopt, st, meta,
                                    entry_known, entry_constraints, std::nullopt, /*bypass_defer=*/false);
          }
          break;
        }
      }

      auto route_branch_arm = [&](uint32_t edge_tag, VA arm_va, bool cond_true) -> uint32_t {
        EvalState arm_st = st;
        WalkPathMeta arm_meta = meta;
        arm_meta.branch_tag = 0;
        std::map<ValueId, uint64_t> arm_known = entry_known;
        ValueFacts::Constraints arm_cons = entry_constraints;
        append_unique_constraints(arm_cons, facts_.constraints_that(exp_c, 0, /*differs=*/cond_true));
        if (cond_true) {
          collect_nonzero_decided(graph_, facts_, exp_c, cptr, arm_known);
        } else {
          for (const auto& [dk, dv] : facts_.decided_by(exp_c, 0)) {
            arm_known[dk] = dv;
          }
        }
        concretize_state_under_known(arm_st, arm_meta, arm_known, arm_cons);

        const bool is_ft = !cond_true && (arm_va == stop.insn_next_va);
        CallEffect dummy;
        const WalkTargetKind k =
            env_.classify_transfer(arm_st, arm_meta, true, arm_va, /*is_call_or_jmp_out=*/!is_ft, dummy, site_pc,
                                   /*record_auto_bound=*/false, /*bypass_defer=*/false, std::nullopt,
                                   /*is_fallthrough=*/is_ft);
        if (k == WalkTargetKind::InternalCode) {
          return route_to_target(node_id, edge_tag, arm_va, arm_st, arm_meta, arm_known, arm_cons);
        }
        return create_case_transfer_node(node_id, edge_tag, site_pc, stop.insn_next_va, WalkIndirectXferKind::Jmp,
                                         arm_va, arm_st, arm_meta, arm_known, arm_cons, std::nullopt,
                                         /*bypass_defer=*/false);
      };

      const uint32_t t_id = route_branch_arm(/*edge_tag=*/1, stop.true_va, true);
      const uint32_t f_id = route_branch_arm(/*edge_tag=*/2, stop.false_va, false);
      nodes_[node_id].term.kind = WalkTerminator::Kind::CondBranch;
      nodes_[node_id].term.cond = stop.branch_cond;
      nodes_[node_id].term.true_target = t_id;
      nodes_[node_id].term.false_target = f_id;
      add_unique_u32(nodes_[node_id].outgoing, t_id);
      add_unique_u32(nodes_[node_id].outgoing, f_id);
      break;
    }

    case BlockEvalStop::Kind::MidBlockFork: {
      auto materialize_arm = [&](uint32_t edge_tag, const BlockEvalStop::ForkArm& arm) -> uint32_t {
        if (arm.is_unexplored) {
          return create_unexplored_leaf(node_id, edge_tag, arm.unexplored_va, nodes_[node_id].key.base.vpc,
                                        arm.unexplored_reason.c_str());
        }
        if (arm.insn_idx >= blk.insns.size()) {
          EvalState arm_st = arm.state;
          WalkPathMeta arm_meta = arm.meta;
          std::map<ValueId, uint64_t> arm_known = entry_known;
          for (const auto& [dk, dv] : arm.extra_known)
            arm_known[dk] = dv;
          ValueFacts::Constraints arm_cons = entry_constraints;
          append_unique_constraints(arm_cons, arm.extra_constraints);
          concretize_state_under_known(arm_st, arm_meta, arm_known, arm_cons);
          CallEffect dummy;
          const WalkTargetKind k =
              env_.classify_transfer(arm_st, arm_meta, true, stop.insn_next_va, /*is_call_or_jmp_out=*/false, dummy,
                                     site_pc, /*record_auto_bound=*/false, /*bypass_defer=*/false, std::nullopt,
                                     /*is_fallthrough=*/true);
          if (k == WalkTargetKind::InternalCode) {
            return route_to_target(node_id, edge_tag, stop.insn_next_va, arm_st, arm_meta, arm_known, arm_cons);
          }
          return create_case_transfer_node(node_id, edge_tag, site_pc, stop.insn_next_va, WalkIndirectXferKind::Jmp,
                                           stop.insn_next_va, arm_st, arm_meta, arm_known, arm_cons, std::nullopt,
                                           /*bypass_defer=*/false);
        }
        return create_mid_block_node(node_id, edge_tag, node_addr, arm);
      };

      const uint32_t t_id = materialize_arm(/*edge_tag=*/1, stop.true_arm);
      const uint32_t f_id = materialize_arm(/*edge_tag=*/2, stop.false_arm);
      nodes_[node_id].term.kind = WalkTerminator::Kind::CondBranch;
      nodes_[node_id].term.cond = stop.branch_cond;
      nodes_[node_id].term.true_target = t_id;
      nodes_[node_id].term.false_target = f_id;
      add_unique_u32(nodes_[node_id].outgoing, t_id);
      add_unique_u32(nodes_[node_id].outgoing, f_id);
      break;
    }

    case BlockEvalStop::Kind::Trap:
      nodes_[node_id].term.kind = WalkTerminator::Kind::Trap;
      break;

    case BlockEvalStop::Kind::FastFail:
      ++fastfails_;
      nodes_[node_id].term.kind = WalkTerminator::Kind::FastFail;
      nodes_[node_id].term.fastfail_code = stop.fastfail_code;
      break;

    case BlockEvalStop::Kind::Unexplored:
      nodes_[node_id].term.kind = WalkTerminator::Kind::Unexplored;
      nodes_[node_id].term.unexplored_va = stop.unexplored_va;
      nodes_[node_id].term.unexplored_reason = stop.unexplored_reason;
      break;
  }

  for (uint32_t old_succ : reemit_prev_outgoing_) {
    if (!reemit_reattached_.contains(old_succ)) {
      cleanup_dropped_successor(old_succ);
    }
  }
  reemit_prev_outgoing_.clear();
  reemit_reattached_.clear();
}

// ---------------------------------------------------------------------------
// Routing, splitting, loop unrolling, widening & synthetic leaves
// ---------------------------------------------------------------------------

uint32_t EvalWalk::create_unexplored_leaf(uint32_t from_id, uint32_t edge_tag, VA addr, VA vpc, const char* reason) {
  WalkNodeKey uk;
  uk.base.addr = addr;
  uk.base.vpc = vpc;
  uk.insn_idx = std::numeric_limits<size_t>::max();
  alloc_deterministic_synthetic_tag(uk, /*kind_tag=*/4, nodes_[from_id].key, edge_tag, addr, vpc);
  const uint32_t uid = get_or_create_node(uk, nodes_[from_id].topo_depth + 1);
  WalkNode& un = nodes_[uid];
  un.evaluated = true;
  un.term.kind = WalkTerminator::Kind::Unexplored;
  un.term.unexplored_va = addr;
  un.term.unexplored_reason = reason ? reason : "unexplored";
  WalkIncoming inc;
  inc.from_node = from_id;
  inc.edge_tag = edge_tag;
  un.incoming.push_back(std::move(inc));
  return uid;
}

uint32_t EvalWalk::create_mid_block_node(uint32_t from_id, uint32_t edge_tag, VA block_addr,
                                         const BlockEvalStop::ForkArm& arm) {
  EvalState arm_st = arm.state;
  WalkPathMeta arm_meta = arm.meta;
  std::map<ValueId, uint64_t> arm_known = nodes_[from_id].entry_known;
  for (const auto& [dk, dv] : arm.extra_known)
    arm_known[dk] = dv;
  ValueFacts::Constraints arm_cons = nodes_[from_id].entry_constraints;
  append_unique_constraints(arm_cons, arm.extra_constraints);
  concretize_state_under_known(arm_st, arm_meta, arm_known, arm_cons);

  WalkNodeKey mk;
  mk.base = nodes_[from_id].key.base;
  mk.base.addr = block_addr;
  mk.insn_idx = arm.insn_idx;
  mk.op_idx = arm.op_idx;
  alloc_deterministic_synthetic_tag(mk, /*kind_tag=*/1, nodes_[from_id].key, edge_tag, arm.insn_idx, arm.op_idx);

  const uint32_t mid_id = get_or_create_node(mk, nodes_[from_id].topo_depth + 1);
  WalkNode& mn = nodes_[mid_id];
  mn.entry_uniques = arm.uniques;
  mn.entry_unique_stack_ptr = arm.unique_stack_ptr;
  mn.entry_unique_iat_slot = arm.unique_iat_slot;
  mn.entry_atomic_active = arm.atomic_active;
  mn.entry_atomic_old_val = arm.atomic_old_val;
  mn.entry_atomic_new_val = arm.atomic_new_val;
  mn.entry_forced_store_va = arm.forced_store_va;
  WalkIncoming inc;
  inc.from_node = from_id;
  inc.edge_tag = edge_tag;
  inc.state = std::move(arm_st);
  inc.meta = std::move(arm_meta);
  inc.known = std::move(arm_known);
  inc.constraints = std::move(arm_cons);
  mn.incoming.push_back(std::move(inc));
  rebuild_node_entry_state(mn);
  add_unique_u32(nodes_[from_id].outgoing, mid_id);
  enqueue_ready(mid_id);
  return mid_id;
}

uint32_t EvalWalk::create_case_transfer_node(uint32_t from_id, uint32_t edge_tag, VA site_pc, VA call_next_va,
                                             WalkIndirectXferKind xfer_kind, VA target_va, const EvalState& st,
                                             const WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                                             const ValueFacts::Constraints& constraints,
                                             const std::optional<WalkRetMeta>& ret_meta, bool bypass_defer) {
  EvalState case_st = st;
  WalkPathMeta case_meta = meta;
  case_meta.branch_tag = 0;
  concretize_state_under_known(case_st, case_meta, known, constraints);

  WalkNodeKey ck;
  ck.base = nodes_[from_id].key.base;
  ck.base.addr = site_pc;
  ck.insn_idx = std::numeric_limits<size_t>::max();
  alloc_deterministic_synthetic_tag(ck, /*kind_tag=*/2, nodes_[from_id].key, edge_tag, site_pc, target_va);

  const uint32_t cid = get_or_create_node(ck, nodes_[from_id].topo_depth + 1);
  {
    WalkNode& cn = nodes_[cid];
    cn.evaluated = true;
    WalkIncoming inc;
    inc.from_node = from_id;
    inc.edge_tag = edge_tag;
    inc.state = case_st;
    inc.meta = case_meta;
    inc.known = known;
    inc.constraints = constraints;
    cn.incoming.push_back(std::move(inc));
    rebuild_node_entry_state(cn);
  }
  // Attach `from_id -> cid` BEFORE control-transfer routing so `can_reach(target, cid)` sees back-edges.
  add_unique_u32(nodes_[from_id].outgoing, cid);

  handle_control_transfer(cid, site_pc, call_next_va, xfer_kind, graph_.constant(target_va, env_.ptr_bits()), false,
                          std::nullopt, case_st, case_meta, known, constraints, ret_meta, bypass_defer);
  return cid;
}

uint32_t EvalWalk::route_to_target(uint32_t from_id, uint32_t edge_tag, VA next_addr, const EvalState& st_in,
                                   const WalkPathMeta& meta_in, const std::map<ValueId, uint64_t>& known,
                                   const ValueFacts::Constraints& constraints, uint64_t decides_tag) {
  const auto& opts = env_.opts();
  const uint32_t pb = env_.ptr_bytes();
  const uint32_t sp_off = env_.layout().sp_off();

  // Prune dead `call_stack` frames whose return address slot was popped or overwritten.
  WalkPathMeta meta_cur = meta_in;
  if (!meta_cur.call_stack.empty()) {
    const auto cur_rsp = st_in.read_known_reg(sp_off, pb);
    EvalStateView view(st_in, meta_cur, env_.overlay(), env_.layout(), opts, env_.arenas(), next_addr);
    auto frame_dead = [&](const CallFrame& frame) -> bool {
      if (frame.sp_at_push == 0) return false;
      if (cur_rsp && *cur_rsp > frame.sp_at_push) return true;
      auto slot_val = view.read_mem(frame.sp_at_push, pb);
      return !slot_val || *slot_val != frame.ret_va;
    };
    meta_cur.call_stack.erase(std::remove_if(meta_cur.call_stack.begin(), meta_cur.call_stack.end(), frame_dead),
                              meta_cur.call_stack.end());
  }

  const VA from_addr = nodes_[from_id].addr;
  const VA from_vpc = nodes_[from_id].key.base.vpc;
  const uint64_t from_rsp = nodes_[from_id].key.base.rsp;
  const uint32_t from_split = nodes_[from_id].key.base.split_id;
  const uint32_t from_depth = nodes_[from_id].topo_depth;

  VA next_vpc = env_.eval_vpc(st_in, meta_cur);
  std::optional<EvalState> st_mat;
  if (next_vpc == 0 && opts.node_key.vpc_expr) {
    next_vpc = resolve_vpc_at_transfer(st_in, meta_cur, known, constraints, st_mat);
  }
  const EvalState& st_cur = st_mat ? *st_mat : st_in;
  if (from_vpc != 0 && next_vpc == 0) {
    vip_symbolized_ = true;
    if (first_vip_lost_va_ == 0) first_vip_lost_va_ = from_addr;
  }
  const uint64_t next_rsp = env_.track_rsp_for(next_addr, st_cur);
  const bool rsp_tracked = opts.node_key.track_rsp_always || in_va_ranges(next_addr, opts.node_key.track_rsp_in_ranges);
  if (rsp_tracked && from_rsp != 0 && next_rsp == 0 && first_rsp_lost_va_ == 0) {
    first_rsp_lost_va_ = from_addr;
  }

  WalkNodeKey tk;
  tk.base = env_.make_node_key(st_cur, meta_cur, next_addr, next_vpc, next_rsp, 0, from_addr);
  tk.decides_tag = decides_tag;

  const bool in_disp_node =
      (opts.node_key.vpc_expr && next_vpc == 0) || in_va_ranges(next_addr, opts.node_key.dispatcher_ranges);

  auto preserves_key_exprs = [&](const EvalState& prev_st, const WalkPathMeta& prev_meta, const EvalState& cand_st,
                                 const WalkPathMeta& cand_meta) -> bool {
    if (opts.node_key.vpc_expr && env_.eval_vpc(prev_st, prev_meta) != 0 && env_.eval_vpc(cand_st, cand_meta) == 0) {
      return false;
    }
    if (!in_disp_node && !opts.node_key.key_exprs.empty()) {
      EvalStateView pv(prev_st, prev_meta, env_.overlay(), env_.layout(), opts, env_.arenas(), next_addr);
      EvalStateView cv(cand_st, cand_meta, env_.overlay(), env_.layout(), opts, env_.arenas(), next_addr);
      for (const auto& ke : opts.node_key.key_exprs) {
        if (!ke) continue;
        if (pv.eval(*ke).has_value() && !cv.eval(*ke).has_value()) return false;
      }
    }
    return true;
  };

  // Pure read-only join probe for split-cap check (does NOT mutate `graph_` or `unknown_origins_`).
  auto preserves_key_exprs_pair_join = [&](const EvalState& s0_st, const WalkPathMeta& s0_meta, const EvalState& s1_st,
                                           const WalkPathMeta& s1_meta) -> bool {
    EvalState joined = s0_st;
    joined.merge(graph_, s1_st, [](bool, uint64_t, uint32_t) -> ValueId { return 0; });
    WalkPathMeta jmeta = s0_meta;
    jmeta.writable_image_invalidated |= s1_meta.writable_image_invalidated;
    jmeta.constant_memory_invalidated |= s1_meta.constant_memory_invalidated;
    return preserves_key_exprs(s0_st, s0_meta, joined, jmeta);
  };

  // Detect concrete loop re-entry on `split_id == 0`.
  bool is_concrete_loop = false;
  uint32_t base_node_id = UINT32_MAX;
  if (auto bit = key_to_node_.find(tk); bit != key_to_node_.end()) {
    base_node_id = bit->second;
    const WalkNode& bn = nodes_[base_node_id];
    if (bn.evaluated && !bn.cf_deps.had_symbolic_branch && (!bn.cf_deps.regs.empty() || !bn.cf_deps.mems.empty())) {
      is_concrete_loop = true;
      for (const auto& [coff, sz] : bn.cf_deps.regs) {
        if (!st_cur.read_known_reg(coff, sz).has_value()) {
          is_concrete_loop = false;
          break;
        }
      }
      if (is_concrete_loop) {
        for (const auto& [mva, sz] : bn.cf_deps.mems) {
          if (!env_.read_concrete_mem_u64(st_cur, meta_cur, mva, sz).has_value()) {
            is_concrete_loop = false;
            break;
          }
        }
      }
    }
  }

  const bool is_concrete_loop_reentry =
      is_concrete_loop && opts.budgets.max_concrete_loop_iters > 0 && base_node_id != UINT32_MAX &&
      (from_addr == next_addr || from_split > 0 || can_reach(base_node_id, from_id, /*max_visit=*/128));

  const bool has_indirect_xfer = env_.get_or_lift_block(next_addr).has_indirect_transfer;
  const bool finite_indirect_on = opts.indirect.finite_domain;

  // Fast-path reachability with a bounded forward BFS before falling back to lazily stamping all
  // live ancestors of `from_id` once per `route_to_target` call.
  uint32_t from_anc_gen = 0;
  bool from_anc_has_ext_call = false;
  auto ensure_from_ancestors = [&]() {
    if (from_anc_gen == 0) from_anc_gen = compute_from_ancestors(from_id, from_anc_has_ext_call);
  };
  auto can_reach_from = [&](uint32_t cand_id) -> bool {
    if (from_anc_gen != 0) {
      return cand_id < from_anc_gen_.size() && from_anc_gen_[cand_id] == from_anc_gen;
    }
    const ReachResult r = can_reach_bounded(cand_id, from_id, /*max_visit=*/128);
    if (r == ReachResult::Yes) return true;
    if (r == ReachResult::No) return false;
    ensure_from_ancestors();
    return cand_id < from_anc_gen_.size() && from_anc_gen_[cand_id] == from_anc_gen;
  };
  auto check_post_call_reentry = [&](uint32_t cand_id) -> bool {
    return is_post_call_divergent_reentry(cand_id, from_id, st_cur, meta_cur, from_anc_gen, from_anc_has_ext_call);
  };

  auto should_split_candidate = [&](uint32_t cand_id) -> bool {
    const WalkNode& cn = nodes_[cand_id];
    if (in_disp_node || is_concrete_loop_reentry) return true;
    if (!has_indirect_xfer) return false;
    if (!finite_indirect_on) return true;
    if (cn.is_loop_header || cn.incoming.size() >= kMaxWayPhiArms) return true;
    const auto& flags = env_.layout().flag_sleigh_offsets();
    for (const auto& cr : env_.layout().compact_regs()) {
      if (cr.size != pb || flags.contains(cr.sleigh_off)) continue;
      const auto pv = cn.entry_state.read_known_reg(cr.compact_off, pb);
      const auto cv = st_cur.read_known_reg(cr.compact_off, pb);
      if (pv && env_.is_exec_code_va(*pv) && !cv) {
        auto cur_v = st_cur.read_reg(graph_, cr.compact_off, pb);
        if (!cur_v) return true;
        const ValueFacts::Constraints* cptr = constraints.empty() ? nullptr : &constraints;
        if (!facts_.values(expand_for_facts(*cur_v), kMaxIndirectTargets, cptr).has_value()) return true;
      } else if (cv && env_.is_exec_code_va(*cv) && !pv) {
        auto prev_v = cn.entry_state.read_reg(graph_, cr.compact_off, pb);
        if (!prev_v) return true;
        const ValueFacts::Constraints* pptr = cn.entry_constraints.empty() ? nullptr : &cn.entry_constraints;
        if (!facts_.values(expand_for_facts(*prev_v), kMaxIndirectTargets, pptr).has_value()) return true;
      }
    }
    if (can_reach_from(cand_id)) {
      if (from_depth >= cn.topo_depth || can_reach_nontrivial(cand_id, cand_id, nodes_.size())) {
        return true;
      }
    }
    return false;
  };

  auto agrees_on_key_exprs = [&](uint32_t cand_id) -> bool {
    if (!in_disp_node || opts.node_key.key_exprs.empty()) return true;
    const WalkNode& cn = nodes_[cand_id];
    EvalStateView pv(cn.entry_state, cn.entry_meta, env_.overlay(), env_.layout(), opts, env_.arenas(), next_addr);
    EvalStateView sv(st_cur, meta_cur, env_.overlay(), env_.layout(), opts, env_.arenas(), next_addr);
    for (const auto& ke : opts.node_key.key_exprs) {
      if (!ke) continue;
      auto pkv = pv.eval(*ke);
      auto skv = sv.eval(*ke);
      if (pkv.has_value() != skv.has_value() || (pkv && *pkv != *skv)) return false;
    }
    return true;
  };

  auto agrees_on_deps = [&](uint32_t cand_id) -> bool {
    const WalkNode& cn = nodes_[cand_id];
    if (!agrees_on_key_exprs(cand_id)) return false;
    if (!agrees_on_code_ptr_regs(cn.entry_state, st_cur)) return false;
    if (cn.key.base.split_id == 0 || !cn.evaluated) {
      if (!opts.node_key.vpc_expr) {
        return agrees_on_full_concrete_state(cn.entry_state, cn.entry_meta, st_cur, meta_cur);
      }
      if (!cn.evaluated) return true;
    }
    for (const auto& [coff, sz] : cn.cf_deps.regs) {
      const auto pv = cn.entry_state.read_known_reg(coff, sz);
      const auto cv = st_cur.read_known_reg(coff, sz);
      if (pv.has_value() != cv.has_value() || (pv && *pv != *cv)) return false;
    }
    for (const auto& [mva, sz] : cn.cf_deps.mems) {
      const auto pv = env_.read_concrete_mem_u64(cn.entry_state, cn.entry_meta, mva, sz);
      const auto cv = env_.read_concrete_mem_u64(st_cur, meta_cur, mva, sz);
      if (pv.has_value() != cv.has_value() || (pv && *pv != *cv)) return false;
    }
    return true;
  };

  // Back-edges returning to an already-widened loop header inside its own loop (without crossing
  // a divergent post-call boundary) may carry concrete non-code-pointer values for `cf_deps` slots
  // that the header has already widened to symbolic, without forcing spurious header splits.
  auto is_compatible_loop_header_backedge = [&](uint32_t cand_id) -> bool {
    const WalkNode& cn = nodes_[cand_id];
    if (!cn.is_loop_header || !cn.evaluated) return false;
    if (!can_reach_from(cand_id)) return false;
    if (!agrees_on_key_exprs(cand_id)) return false;
    if (!agrees_on_code_ptr_regs(cn.entry_state, st_cur)) return false;
    for (const auto& [coff, sz] : cn.cf_deps.regs) {
      const auto pv = cn.entry_state.read_known_reg(coff, sz);
      const auto cv = st_cur.read_known_reg(coff, sz);
      if (pv) {
        if (!cv || *pv != *cv) return false;
      } else if (sz == pb && cv && env_.is_exec_code_va(*cv)) {
        return false;
      }
    }
    for (const auto& [mva, sz] : cn.cf_deps.mems) {
      const auto pv = env_.read_concrete_mem_u64(cn.entry_state, cn.entry_meta, mva, sz);
      const auto cv = env_.read_concrete_mem_u64(st_cur, meta_cur, mva, sz);
      if (pv) {
        if (!cv || *pv != *cv) return false;
      } else if (sz == pb && cv && env_.is_exec_code_va(*cv)) {
        return false;
      }
    }
    return true;
  };

  const bool base_post_call_reentry =
      opts.budgets.max_node_splits > 0 && base_node_id != UINT32_MAX && check_post_call_reentry(base_node_id);

  bool split_capped = false;
  const bool consider_split = in_disp_node || has_indirect_xfer || is_concrete_loop_reentry || base_post_call_reentry;
  if (opts.budgets.max_node_revisits > 0 && consider_split) {
    const uint32_t max_splits = is_concrete_loop
                                    ? std::max(opts.budgets.max_node_splits, opts.budgets.max_concrete_loop_iters)
                                    : opts.budgets.max_node_splits;
    bool found = false;
    for (uint32_t sid = 0; sid < max_splits; ++sid) {
      tk.base.split_id = sid;
      auto it = key_to_node_.find(tk);
      if (it == key_to_node_.end()) {
        found = true;
        break;
      }
      const uint32_t cid = it->second;
      const bool orphaned_own_succ = reemit_prev_outgoing_.contains(cid) && nodes_[cid].incoming.empty();
      if (orphaned_own_succ) {
        found = true;
        break;
      }
      if (check_post_call_reentry(cid)) {
        continue;
      }
      const bool prev_edge_to_header =
          nodes_[cid].is_loop_header &&
          (reemit_prev_outgoing_.contains(cid) ||
           (!nodes_[from_id].key.is_block_entry() && deferred_dropped_succs_.contains(cid))) &&
          can_reach_from(cid);
      if (prev_edge_to_header || is_compatible_loop_header_backedge(cid)) {
        found = true;
        break;
      }
      if (agrees_on_deps(cid) || !should_split_candidate(cid)) {
        found = true;
        break;
      }
    }
    if (!found) {
      tk.base.split_id = max_splits;
      split_capped = true;
    }
  }

  // Handle first entry into split-capped generalist widened slot (never inserting a phantom predecessor).
  if (split_capped && !key_to_node_.contains(tk)) {
    WalkNodeKey split0 = tk;
    split0.base.split_id = 0;
    if (auto s0_it = key_to_node_.find(split0); s0_it != key_to_node_.end()) {
      const uint32_t s0_id = s0_it->second;
      if (!preserves_key_exprs_pair_join(nodes_[s0_id].entry_state, nodes_[s0_id].entry_meta, st_cur, meta_cur)) {
        ++split_cap_hits_;
        return create_unexplored_leaf(from_id, edge_tag, next_addr, next_vpc, "split_cap");
      }
    }
    const uint32_t gen_id = get_or_create_node(tk, from_depth + 1);
    nodes_[gen_id].is_loop_header = true;
  }

  const bool existed = key_to_node_.contains(tk);
  const uint32_t target_id = get_or_create_node(tk, from_depth + 1);
  deferred_dropped_succs_.erase(target_id);

  // Detect genuine back-edges (self-loop or cycle edge returning to a shallower/equal node—or an
  // existing loop header—that already has an entry edge) so forward edges inside an existing cycle
  // never misclassify single-predecessor loop-body nodes as loop headers.
  const bool is_back_edge =
      existed &&
      (target_id == from_id ||
       (!nodes_[target_id].incoming.empty() &&
        (nodes_[target_id].is_loop_header || from_depth >= nodes_[target_id].topo_depth) && can_reach_from(target_id)));

  WalkNode& target = nodes_[target_id];
  int existing_idx = -1;
  for (size_t i = 0; i < target.incoming.size(); ++i) {
    if (target.incoming[i].from_node == from_id && target.incoming[i].edge_tag == edge_tag) {
      existing_idx = static_cast<int>(i);
      break;
    }
  }

  // Fast path: if this exact incoming edge already exists with identical state/meta/known/constraints,
  // no ancestor loop-header PHI domain changed since `target` was last evaluated, and this does not
  // newly promote `target` to a loop header, avoid rebuilding & spuriously burning revisits.
  if (existed && existing_idx >= 0 && (!is_back_edge || target.is_loop_header) && !target.domain_dirty) {
    const WalkIncoming& cur_e = target.incoming[static_cast<size_t>(existing_idx)];
    if (cur_e.state == st_cur && cur_e.meta == meta_cur && cur_e.known == known &&
        constraints_equal(cur_e.constraints, constraints)) {
      if (!is_back_edge && from_depth + 1 > target.topo_depth) {
        bump_topo_depth(target_id, from_depth + 1);
      }
      reemit_reattached_.insert(target_id);
      return target_id;
    }
  }

  const bool prev_evaluated = target.evaluated;
  const bool need_snapshot = existed && prev_evaluated;

  // Full snapshot of target's merge/PHI state BEFORE mutation (only when rollback is possible).
  struct SavedMergeMaps {
    ValueId phi = 0;
    std::optional<ValueId> def;
    std::optional<ValueId> wp;
    std::optional<std::vector<bool>> arm_stk;
    std::optional<UnknownOrigin> origin;
  };
  bool prev_is_loop_header = false;
  bool prev_has_seen_back_edge = false;
  ValueId prev_way_phi = 0;
  std::vector<WalkMerge> prev_merges;
  std::vector<WalkIncoming> prev_incoming;
  EvalState prev_entry_state;
  WalkPathMeta prev_entry_meta;
  std::map<ValueId, uint64_t> prev_entry_known;
  ValueFacts::Constraints prev_entry_constraints;
  bool prev_pending_rebuild = false;
  std::vector<SavedMergeMaps> prev_merge_maps;
  std::unordered_map<ValueId, std::optional<std::vector<uint64_t>>> prev_phi_domains;
  if (need_snapshot) {
    prev_is_loop_header = target.is_loop_header;
    prev_has_seen_back_edge = target.has_seen_back_edge;
    prev_way_phi = target.way_phi;
    prev_merges = target.merges;
    prev_incoming = target.incoming;
    prev_entry_state = target.entry_state;
    prev_entry_meta = target.entry_meta;
    prev_entry_known = target.entry_known;
    prev_entry_constraints = target.entry_constraints;
    prev_pending_rebuild = target.pending_rebuild;
    prev_merge_maps.reserve(prev_merges.size());
    prev_phi_domains.reserve(prev_merges.size() * 2 + 1);
    for (const auto& m : prev_merges) {
      SavedMergeMaps sm;
      sm.phi = m.phi_value;
      if (auto it = merge_defs_.find(m.phi_value); it != merge_defs_.end()) sm.def = it->second;
      if (auto it = merge_way_phi_.find(m.phi_value); it != merge_way_phi_.end()) sm.wp = it->second;
      if (auto it = merge_arm_is_stack_ptr_.find(m.phi_value); it != merge_arm_is_stack_ptr_.end()) {
        sm.arm_stk = it->second;
      }
      if (auto it = unknown_origins_.find(m.phi_value); it != unknown_origins_.end()) sm.origin = it->second;
      prev_merge_maps.push_back(std::move(sm));
      const auto* dom = facts_.registered_values(m.phi_value);
      prev_phi_domains.emplace(m.phi_value, dom ? std::optional<std::vector<uint64_t>>(*dom) : std::nullopt);
    }
  }
  target.pending_rebuild = false;

  if (is_back_edge) {
    mark_node_as_loop_header(target);
  } else if (from_depth + 1 > target.topo_depth) {
    bump_topo_depth(target_id, from_depth + 1);
  }

  if (existing_idx >= 0) {
    auto& inc = target.incoming[static_cast<size_t>(existing_idx)];
    inc.is_back_edge = inc.is_back_edge || is_back_edge;
    inc.edge_seq = ++eval_clock_;
    inc.state = st_cur;
    inc.meta = meta_cur;
    inc.known = known;
    inc.constraints = constraints;
  } else {
    WalkIncoming inc;
    inc.from_node = from_id;
    inc.edge_tag = edge_tag;
    inc.is_back_edge = is_back_edge;
    inc.edge_seq = ++eval_clock_;
    inc.state = st_cur;
    inc.meta = meta_cur;
    inc.known = known;
    inc.constraints = constraints;
    target.incoming.push_back(std::move(inc));
  }

  bool lost_concrete = false;
  rebuild_node_entry_state(target, &lost_concrete);

  if (!existed || !prev_evaluated) {
    if (existed && lost_concrete) ++merge_widens_;
    dirty_nodes_.insert(target_id);
    const bool already_per_va_capped =
        target.term.kind == WalkTerminator::Kind::Unexplored && target.term.unexplored_reason == "max_nodes_per_va_cap";
    if (!already_per_va_capped) enqueue_ready(target_id);
    reemit_reattached_.insert(target_id);
    return target_id;
  }

  // Detect carried loop-header PHI domain changes (e.g. `{0, 1}` widening to `{0, 1, 2}` or unbounded)
  // on any reused `MergePhi` `ValueId`, even when `entry_state` retains the exact same `ValueId`.
  bool carried_phi_domain_changed = false;
  for (const auto& m : target.merges) {
    auto pit = prev_phi_domains.find(m.phi_value);
    if (pit == prev_phi_domains.end()) continue;
    const auto* cur_dom = facts_.registered_values(m.phi_value);
    if ((cur_dom != nullptr) != pit->second.has_value() || (cur_dom != nullptr && *cur_dom != *pit->second)) {
      carried_phi_domain_changed = true;
      break;
    }
  }

  const bool changed = (target.entry_state != prev_entry_state) || (target.entry_meta != prev_entry_meta) ||
                       (target.entry_known != prev_entry_known) ||
                       !constraints_equal(target.entry_constraints, prev_entry_constraints) ||
                       carried_phi_domain_changed || target.domain_dirty;

  if (!changed) {
    dirty_nodes_.insert(target_id);
    reemit_reattached_.insert(target_id);
    return target_id;
  }

  auto rollback = [&]() {
    WalkNode& tn = nodes_[target_id];
    for (const auto& m : tn.merges) {
      merge_defs_.erase(m.phi_value);
      merge_way_phi_.erase(m.phi_value);
      merge_arm_is_stack_ptr_.erase(m.phi_value);
      facts_.clear_values(m.phi_value);
    }
    tn.is_loop_header = prev_is_loop_header;
    tn.has_seen_back_edge = prev_has_seen_back_edge;
    tn.way_phi = prev_way_phi;
    tn.merges = prev_merges;
    tn.incoming = prev_incoming;
    tn.entry_state = prev_entry_state;
    tn.entry_meta = prev_entry_meta;
    tn.entry_known = prev_entry_known;
    tn.entry_constraints = prev_entry_constraints;
    tn.pending_rebuild = prev_pending_rebuild;
    for (const auto& sm : prev_merge_maps) {
      if (sm.def) merge_defs_[sm.phi] = *sm.def;
      if (sm.wp) merge_way_phi_[sm.phi] = *sm.wp;
      if (sm.arm_stk) merge_arm_is_stack_ptr_[sm.phi] = *sm.arm_stk;
      if (sm.origin) unknown_origins_[sm.phi] = *sm.origin;
    }
    sync_way_phi_domain(tn);
    if (tn.is_loop_header) {
      for (const auto& [phi_id, dom] : prev_phi_domains) {
        if (dom.has_value()) facts_.set_values(phi_id, *dom);
        else facts_.clear_values(phi_id);
      }
    }
  };

  if (!preserves_key_exprs(prev_entry_state, prev_entry_meta, target.entry_state, target.entry_meta)) {
    ++revisit_cap_hits_;
    rollback();
    return create_unexplored_leaf(from_id, edge_tag, next_addr, next_vpc, "key_widened");
  }

  if (target.revisit_count < opts.budgets.max_node_revisits) {
    ++target.revisit_count;
    if (lost_concrete) ++merge_widens_;
    if (carried_phi_domain_changed) mark_reachable_domain_dirty(target_id);
    dirty_nodes_.insert(target_id);
    enqueue_ready(target_id);
    reemit_reattached_.insert(target_id);
    return target_id;
  }

  ++revisit_cap_hits_;
  rollback();
  return create_unexplored_leaf(from_id, edge_tag, next_addr, next_vpc, "revisit_cap");
}

}  // namespace karyo::concolic
