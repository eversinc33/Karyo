#include "eval_walk.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/win32_abi_db.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include <opcodes.hh>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <string_view>

namespace karyo::concolic {

namespace {

constexpr uint32_t kMaxWayPhiArms = 64;
constexpr size_t kMaxIndirectTargets = 64;

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

bool constraints_equal(const ValueFacts::Constraints& a, const ValueFacts::Constraints& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == b[i]) continue;
    if (!a[i] || !b[i] || !(*a[i] == *b[i])) return false;
  }
  return true;
}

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

void add_unique_va(std::vector<VA>& vec, VA val) {
  if (std::find(vec.begin(), vec.end(), val) == vec.end()) {
    vec.push_back(val);
  }
}

void mark_mem_opaque_safe(EvalState& st, VA start, uint32_t sz) {
  if (sz == 0) return;
  if (start <= UINT64_MAX - sz) {
    st.mark_mem_opaque(start, start + sz, /*mark_unset=*/true);
    return;
  }
  for (uint32_t b = 0; b < sz && start + b >= start; ++b) {
    st.set_mem_cell(start + b, EvalCell{0, 0, 0, EvalCell::Opaque});
  }
}

std::vector<uint32_t> live_term_successors(const WalkTerminator& term) {
  std::vector<uint32_t> out;
  switch (term.kind) {
    case WalkTerminator::Kind::Branch:
      out.push_back(term.target);
      break;
    case WalkTerminator::Kind::CondBranch:
      out.push_back(term.true_target);
      if (term.false_target != term.true_target) out.push_back(term.false_target);
      break;
    case WalkTerminator::Kind::Switch:
      for (const auto& sc : term.cases) {
        add_unique_u32(out, sc.target_node);
      }
      break;
    default:
      break;
  }
  return out;
}

}  // namespace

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

bool EvalWalk::is_stack_derived_val(ValueId id, bool is_stk_flag) const {
  if (!env_.opts().fresh_stack || id == 0) return false;
  if (graph_.constant_of(id)) {
    return is_stk_flag;
  }
  if (is_stk_flag) return true;
  return is_stack_derived_value(graph_, stack_derived_values_, id);
}

ValueId EvalWalk::expand_for_facts(ValueId id) {
  if (id == 0 || id >= graph_.size() || merge_defs_.empty()) return id;
  std::unordered_map<ValueId, ValueId> memo;
  std::unordered_set<ValueId> visiting;

  struct Frame {
    ValueId id = 0;
    bool expanded_children = false;
  };
  std::vector<Frame> stack;
  stack.push_back({id, false});

  while (!stack.empty()) {
    const Frame f = stack.back();
    if (memo.contains(f.id)) {
      stack.pop_back();
      continue;
    }
    const ValueGraph::Node n = graph_.node(f.id);
    if (n.kind == ValueGraph::Kind::Constant) {
      memo.emplace(f.id, f.id);
      stack.pop_back();
      continue;
    }
    if (n.kind == ValueGraph::Kind::Unknown) {
      auto dit = merge_defs_.find(f.id);
      if (dit == merge_defs_.end()) {
        memo.emplace(f.id, f.id);
        stack.pop_back();
        continue;
      }
      if (!f.expanded_children) {
        if (visiting.contains(f.id)) {
          memo.emplace(f.id, f.id);
          stack.pop_back();
          continue;
        }
        stack.back().expanded_children = true;
        visiting.insert(f.id);
        stack.push_back({dit->second, false});
        continue;
      }
      visiting.erase(f.id);
      const ValueId mapped = memo.at(dit->second);
      memo.emplace(f.id, mapped);
      stack.pop_back();
      continue;
    }
    // Kind::Op
    if (!f.expanded_children) {
      stack.back().expanded_children = true;
      if (n.opcode == ValueGraph::kSelect) {
        const ValueId cond = static_cast<ValueId>(n.imm);
        if (cond != 0 && !memo.contains(cond)) stack.push_back({cond, false});
        if (n.a != 0 && !memo.contains(n.a)) stack.push_back({n.a, false});
        if (n.b != 0 && !memo.contains(n.b)) stack.push_back({n.b, false});
      } else {
        if (n.a != 0 && !memo.contains(n.a)) stack.push_back({n.a, false});
        if (n.b != 0 && !memo.contains(n.b)) stack.push_back({n.b, false});
      }
      continue;
    }
    ValueId rebuilt = f.id;
    if (n.opcode == ValueGraph::kSelect) {
      const ValueId cond = static_cast<ValueId>(n.imm);
      const ValueId nc = cond ? memo.at(cond) : 0;
      const ValueId na = n.a ? memo.at(n.a) : 0;
      const ValueId nb = n.b ? memo.at(n.b) : 0;
      if (nc != cond || na != n.a || nb != n.b) {
        rebuilt = graph_.select(nc, na, nb);
      }
    } else if (n.opcode == ValueGraph::kImageLoad) {
      const ValueId na = n.a ? memo.at(n.a) : 0;
      if (na != n.a) {
        rebuilt = graph_.image_load(na, static_cast<unsigned>(n.imm));
      }
    } else {
      const ValueId na = n.a ? memo.at(n.a) : 0;
      const ValueId nb = n.b ? memo.at(n.b) : 0;
      if (na != n.a || nb != n.b) {
        rebuilt = graph_.op(n.opcode, na, nb, n.bits, n.imm);
      }
    }
    memo.emplace(f.id, rebuilt);
    stack.pop_back();
  }
  return memo.at(id);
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
  if (node.is_loop_header) return;
  node.is_loop_header = true;
  for (const auto& m : node.merges) {
    merge_defs_.erase(m.phi_value);
    merge_way_phi_.erase(m.phi_value);
    merge_arm_is_stack_ptr_.erase(m.phi_value);
  }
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
    const bool is_stk = opts.fresh_stack && sz == pb && is_stack_ptr && env_.is_local_stack_va(val);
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

  std::vector<std::string> sym_regs = opts.symbolic_regs;
  if (sym_regs.empty()) {
    if (env_.arch() == Arch::X86_64) {
      static const char* kDef64[4] = {"RCX", "RDX", "R8", "R9"};
      for (uint32_t i = 0; i < std::min<uint32_t>(opts.num_args, 4); ++i) {
        sym_regs.emplace_back(kDef64[i]);
      }
    } else {
      static const char* kDef32[2] = {"ECX", "EDX"};
      for (uint32_t i = 0; i < std::min<uint32_t>(opts.num_args, 2); ++i) {
        sym_regs.emplace_back(kDef32[i]);
      }
    }
  }

  const uint32_t fn_arg_count =
      (env_.arch() == Arch::X86_64) ? 4u : ((opts.num_args == 0 && opts.symbolic_regs.empty()) ? 0u : 2u);

  std::unordered_set<std::string> explicit_init_or_arg;
  for (const auto& [rname, _] : opts.initial_regs) {
    explicit_init_or_arg.insert(to_upper_ascii(rname));
  }
  explicit_init_or_arg.insert(layout.sp_name());
  explicit_init_or_arg.insert("GS_OFFSET");
  explicit_init_or_arg.insert("FS_OFFSET");

  auto bind_arg_reg = [&](const std::string& up, uint32_t arg_idx) {
    auto slot = layout.find_reg(up);
    if (!slot || arg_idx >= fn_arg_count) return;
    explicit_init_or_arg.insert(up);
    const auto [off, sz] = *slot;
    erase_u32_range(out_meta.reg_stack_ptr, off, sz);
    erase_iat_u32(out_meta.reg_iat_slot, off, sz, pb);
    for (uint32_t i = 0; i < sz; ++i)
      out_meta.reg_stack_taint.erase(off + i);

    ValueId v = alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::EntryArg, 0, arg_idx, 0, off, pb, 0});
    if (sz > pb) {
      out_state.write_reg(graph_, off, pb, v);
      for (uint32_t i = pb; i < sz; ++i) {
        out_state.set_reg_cell(off + i, EvalCell{0, 0, 0, EvalCell::Known});
      }
    } else if (sz < pb) {
      ValueId tr = graph_.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), v, 0, sz * 8u, 0);
      out_state.write_reg(graph_, off, sz, tr);
    } else {
      out_state.write_reg(graph_, off, sz, v);
    }
  };

  auto seed_entry_sym_reg = [&](const std::string& up, uint32_t reg_id) {
    auto slot = layout.find_reg(up);
    if (!slot) return;
    const auto [off, sz] = *slot;
    erase_u32_range(out_meta.reg_stack_ptr, off, sz);
    erase_iat_u32(out_meta.reg_iat_slot, off, sz, pb);
    for (uint32_t i = 0; i < sz; ++i)
      out_meta.reg_stack_taint.erase(off + i);

    ValueId base = alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::EntryReg, 0, reg_id, 0, off, pb, 0});
    if (sz > pb) {
      out_state.write_reg(graph_, off, pb, base);
      for (uint32_t i = pb; i < sz; ++i) {
        out_state.set_reg_cell(off + i, EvalCell{0, 0, 0, EvalCell::Known});
      }
    } else if (sz < pb) {
      ValueId tr = graph_.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), base, 0, sz * 8u, 0);
      out_state.write_reg(graph_, off, sz, tr);
    } else {
      out_state.write_reg(graph_, off, sz, base);
    }
  };

  uint32_t sym_id_seq = 100;
  for (const auto& sr : sym_regs) {
    const std::string up = to_upper_ascii(sr);
    if (env_.arch() == Arch::X86_64) {
      if (up == "RCX" || up == "XMM0") {
        bind_arg_reg(up, 0);
        continue;
      }
      if (up == "RDX" || up == "XMM1") {
        bind_arg_reg(up, 1);
        continue;
      }
      if (up == "R8" || up == "XMM2") {
        bind_arg_reg(up, 2);
        continue;
      }
      if (up == "R9" || up == "XMM3") {
        bind_arg_reg(up, 3);
        continue;
      }
    } else {
      if (up == "ECX") {
        bind_arg_reg("ECX", 0);
        continue;
      }
      if (up == "EDX") {
        bind_arg_reg("EDX", 1);
        continue;
      }
    }
    explicit_init_or_arg.insert(up);
    seed_entry_sym_reg(up, ++sym_id_seq);
  }

  if (opts.symbolic_non_arg_regs) {
    uint32_t gpr_idx = 0;
    for (const char* r : state_gpr_order(env_.arch())) {
      if (std::string_view(r) == layout.sp_name()) continue;
      ++gpr_idx;
      if (!explicit_init_or_arg.contains(r)) {
        seed_entry_sym_reg(r, gpr_idx);
      }
    }
    for (const char* fl : kX86CoreStatusFlags) {
      if (!explicit_init_or_arg.contains(fl)) {
        seed_entry_sym_reg(fl, ++sym_id_seq);
      }
    }
  }

  if (opts.fresh_stack && opts.symbolic_caller_stack_args) {
    const VA caller_lo = opts.stack_top + (env_.arch() == Arch::X86_64 ? 0x28ULL : 0x04ULL);
    const VA caller_hi = opts.stack_top + (env_.arch() == Arch::X86_64 ? 0xA8ULL : 0x44ULL);
    out_state.mark_mem_opaque(caller_lo, caller_hi, /*mark_unset=*/true);
  }
}

// ---------------------------------------------------------------------------
// Worklist & graph management
// ---------------------------------------------------------------------------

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
      rebuild_node_entry_state(n);
    } else if (!n.is_loop_header) {
      sync_way_phi_domain(n);
      const uint32_t drop_revisit_lim = std::max<uint32_t>(env_.opts().budgets.max_node_revisits, 4u);
      if (n.revisit_count < drop_revisit_lim) {
        n.pending_rebuild = true;
        enqueue_ready(nid);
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
        if (cur_id == from_id) {
          reemit_prev_outgoing_.insert(succ_id);
        } else {
          deferred_dropped_succs_.insert(succ_id);
        }
      }
    }
  }
}

bool EvalWalk::can_reach(uint32_t src_id, uint32_t dst_id, size_t max_visit) const {
  if (src_id == dst_id) return true;
  const size_t n_nodes = nodes_.size();
  if (src_id >= n_nodes || dst_id >= n_nodes) return false;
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
  while (head < reach_q_.size() && visited <= max_visit) {
    const uint32_t cur = reach_q_[head++];
    if (nodes_[cur].dead) continue;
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
      auto b = env_.read_base_image_byte(va, cur_meta.writable_image_invalidated);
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
      auto b = env_.read_base_image_byte(va, prev_meta.writable_image_invalidated);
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
  const unsigned pbits = env_.ptr_bits();
  const auto& opts = env_.opts();
  const ValueFacts::Constraints* cptr = constraints.empty() ? nullptr : &constraints;
  std::unordered_map<ValueId, ValueId> memo;

  auto is_proven_stack_ptr = [&](ValueId orig_val, VA cval, uint32_t sz) -> bool {
    if (!opts.fresh_stack || sz != pb || !env_.is_local_stack_va(cval)) return false;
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
      if (auto sb_va = try_extract_stack_base_va(graph_, simp, stack_base_val_, opts.stack_base, env_.stack_arena_end(),
                                                 pbits)) {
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
  // Snapshot previous merge PHIs so loop-header fixpoint iteration reuses their `phi_value`s
  // (including diamond merges newly promoted to loop headers on a back-edge).
  std::map<std::tuple<bool, uint64_t, uint32_t>, std::pair<ValueId, uint64_t>> prev_carried_phis;
  for (const auto& m : node.merges) {
    merge_defs_.erase(m.phi_value);
    merge_way_phi_.erase(m.phi_value);
    merge_arm_is_stack_ptr_.erase(m.phi_value);
    if (m.carried || node.is_loop_header) {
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

  const size_t k = node.incoming.size();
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
  const unsigned pbits = env_.ptr_bits();
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();

  // 1. Join path metadata across all `k` incoming edges.
  WalkPathMeta joined_meta = node.incoming[0].meta;
  for (size_t i = 1; i < k; ++i) {
    const WalkPathMeta& im = node.incoming[i].meta;
    joined_meta.writable_image_invalidated |= im.writable_image_invalidated;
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
          if (node.incoming[i].state.mem_cell(va).kind != EvalCell::Opaque) {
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
  // Expand any differing register/memory slot touching a `stack_ptr` on any arm to full `ptr_bytes`.
  std::set<VA> stack_ptr_mem_starts;
  for (size_t i = 0; i < k; ++i) {
    for (const auto& [roff, rsz] : node.incoming[i].meta.reg_stack_ptr) {
      bool any = false;
      for (uint32_t b = 0; b < rsz && roff + b < diff_reg.size(); ++b) {
        if (diff_reg[roff + b]) {
          any = true;
          break;
        }
      }
      if (any) {
        for (uint32_t b = 0; b < rsz && roff + b < diff_reg.size(); ++b) {
          diff_reg[roff + b] = 1;
        }
      }
    }
    for (const auto& [mva, msz] : node.incoming[i].meta.mem_stack_ptr) {
      auto it = diff_mem.lower_bound(mva);
      if (it != diff_mem.end() && *it < mva + msz) {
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
        auto mb = env_.read_base_image_byte(at + b, inc.meta.writable_image_invalidated);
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
          merged_state.set_reg_cell(coff + b, EvalCell{0, 0, 0, EvalCell::Opaque});
        }
        erase_u32_range(joined_meta.reg_stack_ptr, coff, run.size);
        erase_iat_u32(joined_meta.reg_iat_slot, coff, run.size, pb);
      } else {
        mark_mem_opaque_safe(merged_state, run.at, run.size);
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
          if (auto c = graph_.constant_of(vals[i]); c && env_.is_local_stack_va(*c)) {
            mat_vals[i] = materialize_local_stack_ptr(graph_, stack_base_val_, *c, opts.stack_base, pbits);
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
      merge_defs_[phi_val] = sel;
      merge_way_phi_[phi_val] = wp;
      merge_arm_is_stack_ptr_[phi_val] = std::move(arm_stk);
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

void EvalWalk::drain_ready_queue() {
  max_nodes_unresolved_.clear();
  const uint32_t max_nodes = env_.opts().budgets.max_nodes;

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
      }
    }
  }

  if (ready_queue_.empty()) {
    prune_unreachable_nodes();
  }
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
      for (const auto& m : n.merges) {
        auto bit = before_doms.find(m.phi_value);
        if (bit == before_doms.end()) continue;
        const auto* d = facts_.registered_values(m.phi_value);
        if ((d != nullptr) != bit->second.has_value() || (d != nullptr && *d != *bit->second)) {
          carried_dom_changed = true;
          break;
        }
      }
      if (carried_dom_changed) mark_reachable_domain_dirty(node_id);
    }
    n.domain_dirty = false;
    if (n.key.base.vpc != 0) seen_vpcs_.insert(n.key.base.vpc);
    if (n.key.is_block_entry()) ++nodes_emitted_;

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
      node_id,
      node_addr,
      entry_known,
      entry_constraints,
      record_deps ? &cf_deps : nullptr,
  };
  BlockEvaluator bev(std::move(bctx), st, meta, uniques, effects, &init_u_stk, &init_u_iat, init_atomic_active,
                     init_atomic_old, init_atomic_new);
  BlockEvalStop stop = bev.evaluate(blk, start_insn, start_op);

  nodes_[node_id].effects = std::move(effects);
  nodes_[node_id].exit_stack_addr_escaped = meta.stack_addr_escaped;
  nodes_[node_id].exit_sym_stack_ptr_spilled = meta.sym_stack_ptr_spilled;
  if (record_deps) {
    nodes_[node_id].cf_deps = std::move(cf_deps);
  }

  const VA site_pc = stop.insn_va ? stop.insn_va : node_addr;

  switch (stop.kind) {
    case BlockEvalStop::Kind::Fallthrough: {
      CallEffect dummy;
      const WalkTargetKind k = env_.classify_transfer(st, meta, true, stop.fallthrough_va, /*is_call_or_jmp_out=*/false,
                                                      dummy, site_pc, /*record_auto_bound=*/false);
      if (k == WalkTargetKind::InternalCode) {
        const uint32_t tid =
            route_to_target(node_id, /*edge_tag=*/0, stop.fallthrough_va, st, meta, entry_known, entry_constraints);
        nodes_[node_id].term.kind = WalkTerminator::Kind::Branch;
        nodes_[node_id].term.target = tid;
        add_unique_u32(nodes_[node_id].outgoing, tid);
      } else {
        handle_control_transfer(node_id, site_pc, stop.insn_next_va, WalkIndirectXferKind::Jmp,
                                graph_.constant(stop.fallthrough_va, env_.ptr_bits()), false, std::nullopt, st, meta,
                                entry_known, entry_constraints, std::nullopt, /*bypass_defer=*/false);
      }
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
        handle_control_transfer(node_id, site_pc, stop.insn_next_va, WalkIndirectXferKind::Jmp,
                                graph_.constant(stop.true_va, env_.ptr_bits()), false, std::nullopt, st, meta,
                                entry_known, entry_constraints, std::nullopt, /*bypass_defer=*/false);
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
          handle_control_transfer(node_id, site_pc, stop.insn_next_va, WalkIndirectXferKind::Jmp,
                                  graph_.constant(taken_va, env_.ptr_bits()), false, std::nullopt, st, meta,
                                  entry_known, entry_constraints, std::nullopt, /*bypass_defer=*/false);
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

        CallEffect dummy;
        const WalkTargetKind k = env_.classify_transfer(arm_st, arm_meta, true, arm_va, /*is_call_or_jmp_out=*/true,
                                                        dummy, site_pc, /*record_auto_bound=*/false);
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
                                     site_pc, /*record_auto_bound=*/false);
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
  uk.decides_tag = next_synthetic_tag_++;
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
  mk.decides_tag = next_synthetic_tag_++;

  const uint32_t mid_id = get_or_create_node(mk, nodes_[from_id].topo_depth + 1);
  WalkNode& mn = nodes_[mid_id];
  mn.entry_uniques = arm.uniques;
  mn.entry_unique_stack_ptr = arm.unique_stack_ptr;
  mn.entry_unique_iat_slot = arm.unique_iat_slot;
  mn.entry_atomic_active = arm.atomic_active;
  mn.entry_atomic_old_val = arm.atomic_old_val;
  mn.entry_atomic_new_val = arm.atomic_new_val;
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
  ck.decides_tag = next_synthetic_tag_++;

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
  tk.base = env_.make_node_key(st_cur, meta_cur, next_addr, next_vpc, next_rsp, 0);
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
  const bool finite_indirect_on = opts.indirect.finite_domain && opts.indirect.max_rounds > 0;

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
    return from_depth >= cn.topo_depth && can_reach(cand_id, from_id, nodes_.size());
  };

  auto agrees_on_deps = [&](uint32_t cand_id) -> bool {
    const WalkNode& cn = nodes_[cand_id];
    if (in_disp_node && !opts.node_key.key_exprs.empty()) {
      EvalStateView pv(cn.entry_state, cn.entry_meta, env_.overlay(), env_.layout(), opts, env_.arenas(), next_addr);
      EvalStateView sv(st_cur, meta_cur, env_.overlay(), env_.layout(), opts, env_.arenas(), next_addr);
      for (const auto& ke : opts.node_key.key_exprs) {
        if (!ke) continue;
        auto pkv = pv.eval(*ke);
        if (!pkv) continue;
        auto skv = sv.eval(*ke);
        if (!skv || *pkv != *skv) return false;
      }
    }
    if (cn.key.base.split_id == 0 || !cn.evaluated) {
      if (!opts.node_key.vpc_expr) {
        return agrees_on_full_concrete_state(cn.entry_state, cn.entry_meta, st_cur, meta_cur);
      }
      if (!agrees_on_code_ptr_regs(cn.entry_state, st_cur)) return false;
      if (!cn.evaluated) return true;
    }
    for (const auto& [coff, sz] : cn.cf_deps.regs) {
      const auto pv = cn.entry_state.read_known_reg(coff, sz);
      if (!pv) continue;
      const auto cv = st_cur.read_known_reg(coff, sz);
      if (!cv || *pv != *cv) return false;
    }
    for (const auto& [mva, sz] : cn.cf_deps.mems) {
      const auto pv = env_.read_concrete_mem_u64(cn.entry_state, cn.entry_meta, mva, sz);
      if (!pv) continue;
      const auto cv = env_.read_concrete_mem_u64(st_cur, meta_cur, mva, sz);
      if (!cv || *pv != *cv) return false;
    }
    return true;
  };

  bool split_capped = false;
  const bool consider_split = in_disp_node || has_indirect_xfer || is_concrete_loop_reentry;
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
      if (orphaned_own_succ || agrees_on_deps(cid) || !should_split_candidate(cid)) {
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
      (target_id == from_id || (!nodes_[target_id].incoming.empty() &&
                                (nodes_[target_id].is_loop_header || from_depth >= nodes_[target_id].topo_depth) &&
                                can_reach(target_id, from_id, nodes_.size())));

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
    enqueue_ready(target_id);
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
    enqueue_ready(target_id);
    reemit_reattached_.insert(target_id);
    return target_id;
  }

  ++revisit_cap_hits_;
  rollback();
  return create_unexplored_leaf(from_id, edge_tag, next_addr, next_vpc, "revisit_cap");
}

// ---------------------------------------------------------------------------
// Control transfers, calls, returns & finite-domain indirect resolution
// ---------------------------------------------------------------------------

WalkOpenIndirect EvalWalk::make_open_site(uint32_t node_id, VA site_pc, VA block_va, WalkIndirectXferKind xfer_kind,
                                          ValueId target_val, const std::string& target_kind,
                                          std::optional<std::pair<VA, VA>> two_vals, VA call_next_va,
                                          const std::optional<WalkRetMeta>& ret_meta, const EvalState& st,
                                          const WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                                          const ValueFacts::Constraints& constraints,
                                          std::unordered_set<VA> forced_cases, uint64_t reuse_site_id) {
  const uint32_t pb = env_.ptr_bytes();
  WalkOpenIndirect site;
  site.site_id = reuse_site_id ? reuse_site_id : next_site_id_++;
  site.node_id = node_id;
  site.insn_va = site_pc;
  site.block_va = block_va;
  site.xfer_kind = xfer_kind;
  site.target_val = target_val;
  site.target_kind = target_kind.empty() ? "symbolic" : target_kind;
  site.two_vals = two_vals;
  site.call_next_va = (xfer_kind == WalkIndirectXferKind::Call) ? call_next_va : 0;
  site.ret_meta = ret_meta;
  EvalState st_copy = st;
  site.ret_reg_val = read_reg_or_opaque(st_copy, node_id, env_.layout().ret_off(), pb);
  site.rsp_val = read_reg_or_opaque(st_copy, node_id, env_.layout().sp_off(), pb);
  site.state_snapshot = std::move(st_copy);
  site.meta_snapshot = meta;
  site.known = known;
  site.constraints = constraints;
  site.forced_cases = std::move(forced_cases);
  site_id_to_node_[site.site_id] = node_id;
  return site;
}

void EvalWalk::emit_open_indirect_switch(uint32_t node_id, VA site_pc, VA call_next_va, WalkIndirectXferKind xfer_kind,
                                         ValueId target_val, const std::vector<VA>& targets, bool keep_open_default,
                                         bool exhaustive, const EvalState& st, const WalkPathMeta& meta,
                                         const std::map<ValueId, uint64_t>& known,
                                         const ValueFacts::Constraints& constraints,
                                         const std::optional<WalkRetMeta>& ret_meta, bool bypass_defer,
                                         uint64_t reuse_site_id) {
  const ValueId exp_tgt = expand_for_facts(target_val);
  const ValueFacts::Constraints* cptr = constraints.empty() ? nullptr : &constraints;
  const VA block_va = nodes_[node_id].addr;
  const VA from_vpc = nodes_[node_id].key.base.vpc;

  std::vector<WalkSwitchCase> cases;
  std::unordered_set<VA> seen;
  uint32_t etag = 1;
  for (VA tgt_va : targets) {
    if (!seen.insert(tgt_va).second) continue;
    std::map<ValueId, uint64_t> case_known = known;
    ValueFacts::Constraints case_cons = constraints;
    if (!graph_.constant_of(target_val)) {
      append_unique_constraints(case_cons, facts_.constraints_that(exp_tgt, tgt_va, /*differs=*/false));
      for (const auto& [dk, dv] : facts_.decided_by(exp_tgt, tgt_va)) {
        case_known[dk] = dv;
      }
    }
    const uint32_t cid = create_case_transfer_node(node_id, etag++, site_pc, call_next_va, xfer_kind, tgt_va, st, meta,
                                                   case_known, case_cons, ret_meta, bypass_defer);
    cases.push_back(WalkSwitchCase{tgt_va, cid});
    add_unique_u32(nodes_[node_id].outgoing, cid);
  }

  nodes_[node_id].term.kind = WalkTerminator::Kind::Switch;
  nodes_[node_id].term.switch_val = target_val;
  nodes_[node_id].term.cases = std::move(cases);
  nodes_[node_id].term.exhaustive_switch = exhaustive && !keep_open_default;

  if (keep_open_default) {
    std::string tk = "symbolic";
    std::optional<std::pair<VA, VA>> two_vals;
    if (auto vals = facts_.values(exp_tgt, 2, cptr); vals && vals->size() == 2) {
      tk = "two_val";
      two_vals = std::make_pair((*vals)[0], (*vals)[1]);
    }
    WalkOpenIndirect open =
        make_open_site(node_id, site_pc, block_va, xfer_kind, target_val, tk, two_vals, call_next_va, ret_meta, st,
                       meta, known, constraints, std::move(seen), reuse_site_id);
    const uint64_t sid = open.site_id;
    nodes_[node_id].term.open_site = std::move(open);
    if (xfer_kind == WalkIndirectXferKind::Ret && ret_meta) {
      nodes_[node_id].ret_sites.push_back(
          WalkRetSite{node_id, sid, site_pc, from_vpc, *ret_meta, "symbolic_indirect", std::nullopt, target_val});
    }
  }
}

void EvalWalk::handle_control_transfer(uint32_t node_id, VA site_pc, VA call_next_va, WalkIndirectXferKind xfer_kind,
                                       ValueId target_val, bool target_is_stack_ptr, std::optional<VA> target_iat_slot,
                                       EvalState& st, WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                                       const ValueFacts::Constraints& constraints,
                                       const std::optional<WalkRetMeta>& ret_meta, bool bypass_defer) {
  (void)target_is_stack_ptr;
  const auto& opts = env_.opts();
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();
  const VA block_va = nodes_[node_id].addr;
  const VA from_vpc = nodes_[node_id].key.base.vpc;
  const WalkNodeKey from_key = nodes_[node_id].key;
  const bool is_call = (xfer_kind == WalkIndirectXferKind::Call);
  const bool is_ret = (xfer_kind == WalkIndirectXferKind::Ret);

  auto c_opt = resolve_const_under(target_val, known, constraints);
  VA target = c_opt.value_or(0);
  bool has_target = c_opt.has_value();

  if (!has_target && target_iat_slot) {
    if (auto iit = env_.iat_imports().find(*target_iat_slot); iit != env_.iat_imports().end()) {
      target = iit->second.synth_va;
      has_target = true;
    }
  }

  // Explicit `force_succ` override on unresolved indirect transfers.
  if (!has_target) {
    if (auto fit = opts.call_boundary.force_succ.find(site_pc);
        fit != opts.call_boundary.force_succ.end() && !fit->second.empty()) {
      emit_open_indirect_switch(node_id, site_pc, call_next_va, xfer_kind, target_val, fit->second,
                                /*keep_open_default=*/true, /*exhaustive=*/false, st, meta, known, constraints,
                                ret_meta, bypass_defer);
      return;
    }
  }

  // Pure-P-Code finite-domain indirect target resolution via `ValueFacts`.
  ValueId exp_tgt = expand_for_facts(target_val);
  const ValueFacts::Constraints* cptr = constraints.empty() ? nullptr : &constraints;
  if (!has_target && opts.indirect.finite_domain && opts.indirect.max_rounds > 0 &&
      static_cast<uint64_t>(indirect_expansions_used_) < static_cast<uint64_t>(opts.indirect.max_rounds) * 64ULL) {
    auto vals = facts_.values(exp_tgt, kMaxIndirectTargets, cptr);
    if (!vals) {
      const ValueId collapsed = facts_.collapse_const_subexprs(exp_tgt);
      if (collapsed != exp_tgt) {
        exp_tgt = collapsed;
        vals = facts_.values(exp_tgt, kMaxIndirectTargets, cptr);
      }
    }
    if (vals && !vals->empty()) {
      bool all_valid = true;
      if (!is_call) {
        for (VA cand : *vals) {
          const bool ok = cand == opts.sentinel_va || env_.synth_imports().contains(cand) ||
                          opts.call_boundary.callee_effects.contains(cand) ||
                          opts.call_boundary.noop_vas.contains(cand) || env_.is_exec_code_va(cand);
          if (!ok) {
            all_valid = false;
            break;
          }
        }
      }
      if (all_valid) {
        ++indirect_expansions_used_;
        auto& saved = expanded_node_targets_[from_key];
        for (VA tva : *vals) {
          add_unique_va(saved, tva);
          if (site_pc != 0) add_unique_va(resolved_indirect_[site_pc], tva);
        }
        if (vals->size() == 1) {
          target = (*vals)[0];
          has_target = true;
        } else {
          emit_open_indirect_switch(node_id, site_pc, call_next_va, xfer_kind, target_val, *vals,
                                    /*keep_open_default=*/false, /*exhaustive=*/true, st, meta, known, constraints,
                                    ret_meta, bypass_defer);
          return;
        }
      }
    }
  }

  CallEffect eff;
  const WalkTargetKind kind = env_.classify_transfer(st, meta, has_target, target, /*is_call_or_jmp_out=*/true, eff,
                                                     site_pc, /*record_auto_bound=*/true, bypass_defer);

  // Pop matching return frame from `call_stack` on concrete returns.
  if (is_ret && has_target && target != opts.sentinel_va && kind != WalkTargetKind::Deferred &&
      kind != WalkTargetKind::IndirectCall && !meta.call_stack.empty()) {
    if (meta.call_stack.back().ret_va == target) {
      meta.call_stack.pop_back();
    } else {
      for (size_t i = meta.call_stack.size(); i-- > 0;) {
        if (meta.call_stack[i].ret_va == target) {
          meta.call_stack.resize(i);
          break;
        }
      }
    }
  }

  switch (kind) {
    case WalkTargetKind::SentinelExit: {
      WalkRetMeta rmeta;
      if (ret_meta) {
        rmeta = *ret_meta;
      } else if (auto sp_cur = st.read_known_reg(env_.layout().sp_off(), pb)) {
        rmeta.rsp_at_ret = *sp_cur;
      }
      nodes_[node_id].ret_sites.push_back(
          WalkRetSite{node_id, 0, site_pc, from_vpc, rmeta, "vm_exit_sentinel", opts.sentinel_va, 0});
      const ValueId rv = read_reg_or_opaque(st, node_id, env_.layout().ret_off(), pb);
      const bool rv_stk = opts.fresh_stack && meta.reg_stack_ptr.contains(env_.layout().ret_off());
      nodes_[node_id].term.kind = WalkTerminator::Kind::Return;
      nodes_[node_id].term.return_value = rv;
      nodes_[node_id].term.return_is_stack_ptr = rv_stk;
      return;
    }

    case WalkTargetKind::NoopHelper: {
      if (is_ret && ret_meta && has_target) {
        nodes_[node_id].ret_sites.push_back(
            WalkRetSite{node_id, 0, site_pc, from_vpc, *ret_meta,
                        env_.overlay().is_mapped(target, 1) ? "internal_ret" : "unmapped", target, 0});
      }
      const ValueId rv = read_reg_or_opaque(st, node_id, env_.layout().ret_off(), pb);
      pop_and_continue_after_call(node_id, site_pc, call_next_va, rv, /*extra_pop=*/0, is_call, st, meta, known,
                                  constraints);
      return;
    }

    case WalkTargetKind::ExternalCall: {
      if (is_ret && ret_meta && has_target) {
        nodes_[node_id].ret_sites.push_back(
            WalkRetSite{node_id, 0, site_pc, from_vpc, *ret_meta,
                        env_.overlay().is_mapped(target, 1) ? "internal_ret" : "unmapped", target, 0});
      }
      apply_external_call(node_id, eff, target, site_pc, call_next_va, is_call, st, meta, known, constraints);
      return;
    }

    case WalkTargetKind::Deferred: {
      const ValueId dtgt = graph_.constant(target, pbits);
      WalkOpenIndirect open = make_open_site(node_id, site_pc, block_va, xfer_kind, dtgt, "deferred", std::nullopt,
                                             call_next_va, ret_meta, st, meta, known, constraints, {});
      const uint64_t sid = open.site_id;
      nodes_[node_id].term.kind = WalkTerminator::Kind::OpenIndirect;
      nodes_[node_id].term.open_site = std::move(open);
      if (is_ret && ret_meta) {
        nodes_[node_id].ret_sites.push_back(
            WalkRetSite{node_id, sid, site_pc, from_vpc, *ret_meta, "deferred", target, dtgt});
      }
      return;
    }

    case WalkTargetKind::InternalCode: {
      if (is_ret && ret_meta && has_target) {
        nodes_[node_id].ret_sites.push_back(
            WalkRetSite{node_id, 0, site_pc, from_vpc, *ret_meta,
                        env_.overlay().is_mapped(target, 1) ? "internal_ret" : "unmapped", target, 0});
      }
      if (is_call && call_next_va != 0 && meta.call_stack.size() < 16) {
        if (auto sp_at_push = st.read_known_reg(env_.layout().sp_off(), pb); sp_at_push && *sp_at_push != 0) {
          meta.call_stack.push_back(CallFrame{call_next_va, *sp_at_push});
        }
      }
      const uint32_t tid = route_to_target(node_id, /*edge_tag=*/0, target, st, meta, known, constraints);
      nodes_[node_id].term.kind = WalkTerminator::Kind::Branch;
      nodes_[node_id].term.target = tid;
      add_unique_u32(nodes_[node_id].outgoing, tid);
      return;
    }

    case WalkTargetKind::IndirectCall: {
      // Preserve previously-expanded targets on re-emission with an open default fallback.
      if (!has_target) {
        if (auto eit = expanded_node_targets_.find(from_key);
            eit != expanded_node_targets_.end() && !eit->second.empty()) {
          emit_open_indirect_switch(node_id, site_pc, call_next_va, xfer_kind, target_val, eit->second,
                                    /*keep_open_default=*/true, /*exhaustive=*/false, st, meta, known, constraints,
                                    ret_meta, bypass_defer);
          return;
        }
      }

      const bool in_disp = in_va_ranges(site_pc, opts.node_key.dispatcher_ranges) ||
                           in_va_ranges(block_va, opts.node_key.dispatcher_ranges);
      const auto sp_opt = st.read_known_reg(env_.layout().sp_off(), pb);
      if (is_call || (opts.call_boundary.speculative_indirect_tail_calls && !in_disp && sp_opt.has_value())) {
        std::optional<CallEffect> site_eff;
        if (is_call) {
          if (auto sit = opts.call_boundary.site_effects.find(site_pc); sit != opts.call_boundary.site_effects.end()) {
            site_eff = sit->second;
          } else if (auto sit2 = opts.call_boundary.site_effects.find(block_va);
                     sit2 != opts.call_boundary.site_effects.end()) {
            site_eff = sit2->second;
          } else if (opts.call_boundary.custom_call_effect_fn) {
            EvalStateView view(st, meta, env_.overlay(), env_.layout(), opts, env_.arenas(), site_pc);
            site_eff = opts.call_boundary.custom_call_effect_fn(view, 0);
          }
          if (site_eff && !site_eff->symbol_name.empty()) {
            if (env_.arch() == Arch::X86 && site_eff->stdcall_pop_bytes == 0 &&
                site_eff->calling_conv == X86CallingConv::Auto) {
              site_eff->stdcall_pop_bytes = win32_stdcall_pop_bytes(site_eff->symbol_name);
            }
            apply_external_call(node_id, *site_eff, target, site_pc, call_next_va, /*is_call=*/true, st, meta, known,
                                constraints);
            return;
          }
        }
        if (sp_opt) {
          if (auto tos = env_.read_concrete_mem_u64(st, meta, *sp_opt, pb)) {
            const VA ret_va = *tos;
            if (ret_va == opts.sentinel_va || (ret_va >= env_.image_lo() && ret_va < env_.image_hi())) {
              const int ind_arity =
                  (env_.arch() == Arch::X86) ? (site_eff ? site_eff->arity : -1) : std::max<int>(4, opts.num_args);
              apply_indirect_call(node_id, target_val, ind_arity, site_pc, call_next_va,
                                  /*is_tail_sentinel=*/ret_va == opts.sentinel_va, site_eff ? &*site_eff : nullptr,
                                  is_call, ret_meta, st, meta, known, constraints);
              return;
            }
          }
        }
      }

      std::string tk = "symbolic";
      std::optional<std::pair<VA, VA>> two_vals;
      if (!has_target) {
        if (auto vals = facts_.values(exp_tgt, 2, cptr); vals && vals->size() == 2) {
          tk = "two_val";
          two_vals = std::make_pair((*vals)[0], (*vals)[1]);
        }
      }
      WalkOpenIndirect open = make_open_site(node_id, site_pc, block_va, xfer_kind, target_val, tk, two_vals,
                                             call_next_va, ret_meta, st, meta, known, constraints, {});
      const uint64_t sid = open.site_id;
      nodes_[node_id].term.kind = WalkTerminator::Kind::OpenIndirect;
      nodes_[node_id].term.open_site = std::move(open);
      if (is_ret && ret_meta) {
        if (has_target) {
          nodes_[node_id].ret_sites.push_back(
              WalkRetSite{node_id, sid, site_pc, from_vpc, *ret_meta, "unmapped", target, target_val});
        } else {
          nodes_[node_id].ret_sites.push_back(
              WalkRetSite{node_id, sid, site_pc, from_vpc, *ret_meta, "symbolic_indirect", std::nullopt, target_val});
        }
      }
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// Shared call-boundary marshaling, clobbering, and return helpers
// ---------------------------------------------------------------------------

void EvalWalk::marshal_call_args(uint32_t node_id, const EvalWalkEnv::CallAbiPlan& plan, VA site_pc, VA sp_at_call,
                                 EvalState& st, WalkPathMeta& meta, WalkCall& wcall, std::vector<VA>& out_ptr_args) {
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();

  static const char* kWin64Regs[4] = {"RCX", "RDX", "R8", "R9"};
  static const char* kX86RegArgs[2] = {"ECX", "EDX"};

  for (int a = 0; a < plan.arity; ++a) {
    const char* reg_arg = nullptr;
    if (env_.arch() == Arch::X86_64 && a < 4) reg_arg = kWin64Regs[a];
    else if (env_.arch() == Arch::X86 && a < plan.x86_reg_arg_count) reg_arg = kX86RegArgs[a];

    if (reg_arg) {
      auto slot = layout.find_reg(reg_arg);
      ValueId av = graph_.constant(0, pbits);
      bool arg_stk = false;
      if (slot) {
        av = read_reg_or_opaque(st, node_id, slot->first, pb);
        if (auto cv = st.read_known_reg(slot->first, pb)) {
          out_ptr_args.push_back(*cv);
          if (opts.fresh_stack && meta.reg_stack_ptr.contains(slot->first) && env_.is_local_stack_va(*cv)) {
            arg_stk = true;
            wcall.escaped_stack_arg = true;
            meta.stack_addr_escaped = true;
          }
        } else if (opts.fresh_stack &&
                   (meta.reg_stack_taint.contains(slot->first) || is_stack_derived_val(av, false))) {
          wcall.escaped_stack_arg = true;
          meta.stack_addr_escaped = true;
        }
      }
      wcall.arguments.push_back(av);
      wcall.arg_is_stack_ptr.push_back(arg_stk);
      continue;
    }

    const uint64_t slot_off = (env_.arch() == Arch::X86_64)
                                  ? (0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL)
                                  : (0x04ULL + static_cast<uint64_t>(a - plan.x86_reg_arg_count) * 4ULL);
    ValueId av = 0;
    bool arg_stk = false;
    if (sp_at_call != 0) {
      const VA slot_va = mask_bits(sp_at_call + slot_off, pbits);
      if (auto cv = env_.read_concrete_mem_u64(st, meta, slot_va, pb)) {
        av = graph_.constant(*cv, pbits);
        out_ptr_args.push_back(*cv);
        if (opts.fresh_stack && meta.mem_stack_ptr.contains(slot_va) && env_.is_local_stack_va(*cv)) {
          arg_stk = true;
          wcall.escaped_stack_arg = true;
          meta.stack_addr_escaped = true;
        }
      } else if (auto sv = st.read_mem(graph_, slot_va, pb)) {
        av = *sv;
        if (opts.fresh_stack && is_stack_derived_val(av, false)) {
          wcall.escaped_stack_arg = true;
          meta.stack_addr_escaped = true;
        }
      } else {
        const uint32_t eff_idx = static_cast<uint32_t>(nodes_[node_id].effects.size());
        av = alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, node_id, eff_idx, 0, 0, pb, 0});
        EvalEffect ld;
        ld.kind = EvalEffect::Kind::Load;
        ld.insn_va = site_pc;
        ld.addr = graph_.constant(slot_va, pbits);
        ld.size = pb;
        ld.result = av;
        ld.addr_is_stack_ptr = env_.is_local_stack_va(slot_va);
        nodes_[node_id].effects.push_back(std::move(ld));
        if (opts.fresh_stack && (meta.stack_addr_escaped || meta.sym_stack_ptr_spilled)) {
          wcall.escaped_stack_arg = true;
          meta.stack_addr_escaped = true;
        }
      }
    } else {
      const ValueId dyn_sp = read_reg_or_opaque(st, node_id, layout.sp_off(), pb);
      const ValueId dyn_addr =
          graph_.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), dyn_sp, graph_.constant(slot_off, pbits), pbits);
      const uint32_t eff_idx = static_cast<uint32_t>(nodes_[node_id].effects.size());
      av = alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, node_id, eff_idx, 0, 0, pb, 0});
      EvalEffect ld;
      ld.kind = EvalEffect::Kind::Load;
      ld.insn_va = site_pc;
      ld.addr = dyn_addr;
      ld.size = pb;
      ld.result = av;
      ld.addr_is_stack_ptr = is_stack_derived_val(dyn_addr, false);
      nodes_[node_id].effects.push_back(std::move(ld));
      if (opts.fresh_stack && (meta.stack_addr_escaped || meta.sym_stack_ptr_spilled)) {
        wcall.escaped_stack_arg = true;
        meta.stack_addr_escaped = true;
      }
    }
    wcall.arguments.push_back(av);
    wcall.arg_is_stack_ptr.push_back(arg_stk);
  }
}

void EvalWalk::clobber_call_memory(VA sp_at_call, const std::vector<VA>& ptr_args, const CallEffect* eff, EvalState& st,
                                   WalkPathMeta& meta, WalkCall& wcall) {
  const auto& opts = env_.opts();
  const uint32_t pb = env_.ptr_bytes();

  // Clobber memory reachable through pointer arguments.
  for (VA p : ptr_args) {
    if (p == 0 || p == opts.sentinel_va) continue;
    VA lo = p;
    VA hi = p;
    const int aidx = env_.find_arena_index(p, 1);
    if (aidx >= 0) {
      const uint64_t win = (aidx == env_.stack_alloca_idx())
                               ? std::max<uint64_t>(0x100ULL, opts.call_boundary.stack_out_param_sync_bytes)
                               : 0x100ULL;
      const auto& ar = env_.arenas()[static_cast<size_t>(aidx)];
      uint64_t arena_hi = (UINT64_MAX - ar.base_va < ar.size) ? UINT64_MAX : (ar.base_va + ar.size);
      if (aidx == env_.stack_alloca_idx() && opts.fresh_stack) {
        arena_hi = std::min<uint64_t>(arena_hi, opts.stack_top);
      }
      lo = std::max<VA>(p, ar.base_va);
      hi = (UINT64_MAX - p < win) ? arena_hi : std::min<VA>(p + win, arena_hi);
    } else {
      const SectionInfo* sec = env_.image().section_at(p);
      if (!sec || env_.image().is_readonly(p)) continue;
      lo = p;
      const VA sec_end = (UINT64_MAX - sec->va < sec->virtual_size) ? UINT64_MAX : (sec->va + sec->virtual_size);
      hi = (UINT64_MAX - p < 0x400ULL) ? sec_end : std::min<VA>(p + 0x400ULL, sec_end);
    }
    if (sp_at_call != 0 && lo < sp_at_call && sp_at_call < hi) hi = sp_at_call;
    if (lo >= hi) continue;
    erase_iat_va(meta.mem_iat_slot, lo, hi - lo, pb);
    bool sp_overlapped = false;
    erase_va_range(meta.mem_stack_ptr, lo, hi - lo, &sp_overlapped);
    if (opts.fresh_stack && sp_overlapped) meta.sym_stack_ptr_spilled = true;
    st.mark_mem_opaque(lo, hi, /*mark_unset=*/true);
    if (aidx >= 0 && !(wcall.escaped_stack_arg && aidx == env_.stack_alloca_idx())) {
      wcall.clobber_ranges.emplace_back(lo, hi);
    }
  }

  if (!eff) return;

  if (eff->clobber_writable_image) {
    meta.writable_image_invalidated = true;
    const VA stk_guard_hi =
        (UINT64_MAX - env_.stack_arena_end() >= 0x200ULL) ? (env_.stack_arena_end() + 0x200ULL) : UINT64_MAX;
    st.mark_mem_opaque_if([&](VA va) {
      if (opts.fresh_stack && va >= opts.stack_base && va < stk_guard_hi) return false;
      if (env_.find_arena_index(va, 1) >= 0) return false;
      if (env_.is_immutable_constant_range(va, 1)) return false;
      return true;
    });
    for (auto it = meta.mem_iat_slot.begin(); it != meta.mem_iat_slot.end();) {
      const bool is_stk = opts.fresh_stack && it->first >= opts.stack_base && it->first < stk_guard_hi;
      if (!is_stk && env_.find_arena_index(it->first, 1) < 0) it = meta.mem_iat_slot.erase(it);
      else ++it;
    }
    for (auto it = meta.mem_stack_ptr.begin(); it != meta.mem_stack_ptr.end();) {
      const bool is_stk = opts.fresh_stack && it->first >= opts.stack_base && it->first < stk_guard_hi;
      if (!is_stk && env_.find_arena_index(it->first, 1) < 0) it = meta.mem_stack_ptr.erase(it);
      else ++it;
    }
  }
  for (const auto& [cva, csz] : eff->clobber_ranges) {
    if (csz == 0) continue;
    const VA chi = (UINT64_MAX - cva < csz) ? UINT64_MAX : (cva + csz);
    erase_iat_va(meta.mem_iat_slot, cva, chi - cva, pb);
    bool sp_ov = false;
    erase_va_range(meta.mem_stack_ptr, cva, chi - cva, &sp_ov);
    if (opts.fresh_stack && sp_ov) meta.sym_stack_ptr_spilled = true;
    st.mark_mem_opaque(cva, chi, /*mark_unset=*/true);
    for (const auto& ar : env_.arenas()) {
      const VA ar_hi = (UINT64_MAX - ar.base_va < ar.size) ? UINT64_MAX : (ar.base_va + ar.size);
      const VA olo = std::max<VA>(cva, ar.base_va);
      const VA ohi = std::min<VA>(chi, ar_hi);
      if (olo < ohi) wcall.clobber_ranges.emplace_back(olo, ohi);
    }
  }
}

void EvalWalk::clobber_call_regs_and_record_return(uint32_t node_id, const EvalWalkEnv::CallAbiPlan& plan,
                                                   const std::vector<std::string>& preserved_regs, EvalState& st,
                                                   WalkPathMeta& meta, WalkCall& wcall) {
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();
  const uint64_t clob_sid = wcall.clobber_site_id;

  auto clobber_reg_range = [&](uint32_t off, uint32_t sz, bool may_carry_stk) {
    if (sz == 0) return;
    erase_u32_range(meta.reg_stack_ptr, off, sz);
    erase_iat_u32(meta.reg_iat_slot, off, sz, pb);
    for (uint32_t i = 0; i < sz; ++i)
      meta.reg_stack_taint.erase(off + i);
    uint32_t cur = 0;
    while (cur < sz) {
      const uint32_t chunk = next_clobber_chunk_size(sz - cur);
      const ValueId u = alloc_unknown(
          chunk * 8u, UnknownOrigin{UnknownOrigin::Kind::CallClobberReg, node_id, 0, 0, off + cur, chunk, clob_sid});
      st.write_reg(graph_, off + cur, chunk, u);
      if (opts.fresh_stack && may_carry_stk && meta.stack_addr_escaped) {
        stack_derived_values_.insert(u);
        for (uint32_t i = 0; i < chunk; ++i)
          meta.reg_stack_taint.insert(off + cur + i);
      }
      wcall.clobbered_regs.push_back(WalkCall::ClobberedReg{off + cur, chunk, clob_sid, u});
      cur += chunk;
    }
  };
  auto clobber_reg_name = [&](const char* rname, bool may_carry_stk) {
    if (auto slot = layout.find_reg(rname)) clobber_reg_range(slot->first, slot->second, may_carry_stk);
  };

  std::unordered_set<std::string> keep;
  if (!preserved_regs.empty()) {
    for (const auto& pr : preserved_regs)
      keep.insert(to_upper_ascii(pr));
    keep.insert(layout.sp_name());
    for (const char* r : state_gpr_order(env_.arch())) {
      if (!keep.contains(r)) clobber_reg_name(r, true);
    }
  } else {
    for (const char* vr : volatile_gprs(env_.arch()))
      clobber_reg_name(vr, true);
  }
  for (const char* fl : kX86CoreStatusFlags)
    clobber_reg_name(fl, false);

  const uint32_t vol_vecs = X86SimdLayout::volatile_vec_count(env_.arch());
  const uint32_t max_vecs = X86SimdLayout::max_vec_regs(env_.arch());
  for (uint32_t i = 0; i < max_vecs; ++i) {
    const std::string num = std::to_string(i);
    const std::string zmm = "ZMM" + num;
    const std::string ymm = "YMM" + num;
    const std::string xmm = "XMM" + num;
    std::optional<std::pair<uint32_t, uint32_t>> vreg;
    if (auto s = layout.find_reg(zmm)) vreg = s;
    else if (auto s = layout.find_reg(ymm)) vreg = s;
    else if (auto s = layout.find_reg(xmm)) vreg = s;
    if (!vreg) continue;
    const bool keep_full = keep.contains(zmm) || keep.contains(ymm);
    const bool keep_low = keep_full || keep.contains(xmm);
    if (i < vol_vecs || i >= 16) {
      if (!keep_low) clobber_reg_range(vreg->first, vreg->second, false);
    } else if (!keep_full && vreg->second > X86SimdLayout::kXmmWidthBytes) {
      clobber_reg_range(vreg->first + X86SimdLayout::kXmmWidthBytes, vreg->second - X86SimdLayout::kXmmWidthBytes,
                        false);
    }
  }
  for (const char* sr : kX87StackRegs) {
    if (!keep.contains(sr)) clobber_reg_name(sr, false);
  }

  // Record return register(s) (`RAX`/`EAX`, plus `EDX` for x86 64-bit returns).
  const ValueId ret_lo =
      alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::CallResult, node_id, 0, 0, layout.ret_off(), pb, 0});
  wcall.result_lo = ret_lo;
  erase_u32_range(meta.reg_stack_ptr, layout.ret_off(), pb);
  erase_iat_u32(meta.reg_iat_slot, layout.ret_off(), pb, pb);
  for (uint32_t i = 0; i < pb; ++i)
    meta.reg_stack_taint.erase(layout.ret_off() + i);
  st.write_reg(graph_, layout.ret_off(), pb, ret_lo);
  if (opts.fresh_stack && meta.stack_addr_escaped) {
    stack_derived_values_.insert(ret_lo);
    for (uint32_t i = 0; i < pb; ++i)
      meta.reg_stack_taint.insert(layout.ret_off() + i);
  }

  if (env_.arch() == Arch::X86 && plan.ret_bits == 64) {
    if (auto edx = layout.find_reg("EDX")) {
      const ValueId ret_hi =
          alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::CallResult, node_id, 0, 1, edx->first, pb, 0});
      wcall.result_hi = ret_hi;
      erase_u32_range(meta.reg_stack_ptr, edx->first, pb);
      erase_iat_u32(meta.reg_iat_slot, edx->first, pb, pb);
      for (uint32_t i = 0; i < pb; ++i)
        meta.reg_stack_taint.erase(edx->first + i);
      st.write_reg(graph_, edx->first, pb, ret_hi);
      if (opts.fresh_stack && meta.stack_addr_escaped) {
        stack_derived_values_.insert(ret_hi);
        for (uint32_t i = 0; i < pb; ++i)
          meta.reg_stack_taint.insert(edx->first + i);
      }
    }
  }
}

void EvalWalk::apply_external_call(uint32_t node_id, const CallEffect& eff, VA target_va, VA site_pc, VA call_next_va,
                                   bool is_call, EvalState& st, WalkPathMeta& meta,
                                   const std::map<ValueId, uint64_t>& known,
                                   const ValueFacts::Constraints& constraints) {
  ++external_calls_;
  const uint32_t pb = env_.ptr_bytes();
  const VA sp_at_call = st.read_known_reg(env_.layout().sp_off(), pb).value_or(0);
  const EvalWalkEnv::CallAbiPlan* existing_sig = nullptr;
  if (!eff.symbol_name.empty()) {
    if (auto it = declared_extern_sigs_.find(eff.symbol_name); it != declared_extern_sigs_.end()) {
      existing_sig = &it->second;
    }
  }
  const std::optional<int> max_stk_args = (eff.arity < 0) ? env_.x64_max_stack_args_for(target_va) : std::nullopt;
  const EvalWalkEnv::CallAbiPlan plan =
      env_.resolve_external_call_plan(eff, st, sp_at_call, existing_sig, max_stk_args);
  if (!eff.symbol_name.empty() && !existing_sig) {
    declared_extern_sigs_.emplace(eff.symbol_name, plan);
  }

  WalkCall wcall;
  wcall.is_indirect = false;
  wcall.symbol = eff.symbol_name;
  wcall.target_va = target_va;
  wcall.site_va = site_pc;
  wcall.sp_at_call = sp_at_call;
  wcall.returns = !eff.is_noreturn;
  wcall.llvm_cc = plan.llvm_cc;
  wcall.stdcall_pop_bytes = plan.stdcall_pop;
  wcall.ret_bits = plan.ret_bits;
  wcall.clobber_site_id = next_clobber_site_id_++;
  wcall.clobber_writable_image = eff.clobber_writable_image;

  std::vector<VA> ptr_args;
  marshal_call_args(node_id, plan, site_pc, sp_at_call, st, meta, wcall, ptr_args);

  if (eff.is_noreturn) {
    nodes_[node_id].call = std::move(wcall);
    nodes_[node_id].term.kind = WalkTerminator::Kind::NoReturnCall;
    return;
  }

  clobber_call_memory(sp_at_call, ptr_args, &eff, st, meta, wcall);
  clobber_call_regs_and_record_return(node_id, plan, eff.preserved_regs, st, meta, wcall);

  const ValueId ret_lo = wcall.result_lo;
  nodes_[node_id].call = std::move(wcall);
  meta.branch_tag = 0;
  pop_and_continue_after_call(node_id, site_pc, call_next_va, ret_lo, plan.stdcall_pop, is_call, st, meta, known,
                              constraints);
}

void EvalWalk::apply_indirect_call(uint32_t node_id, ValueId target_val, int arity, VA site_pc, VA call_next_va,
                                   bool is_tail_sentinel, const CallEffect* eff_override, bool is_call,
                                   const std::optional<WalkRetMeta>& ret_meta, EvalState& st, WalkPathMeta& meta,
                                   const std::map<ValueId, uint64_t>& known,
                                   const ValueFacts::Constraints& constraints) {
  const EvalState pre_call_st = st;
  const WalkPathMeta pre_call_meta = meta;
  const size_t pre_call_effs = nodes_[node_id].effects.size();
  ++external_calls_;

  const uint32_t pb = env_.ptr_bytes();
  const VA sp_at_call = st.read_known_reg(env_.layout().sp_off(), pb).value_or(0);
  const EvalWalkEnv::CallAbiPlan plan = env_.resolve_indirect_call_plan(arity, eff_override, st, sp_at_call);

  WalkCall wcall;
  wcall.is_indirect = true;
  wcall.target_val = target_val;
  wcall.site_va = site_pc;
  wcall.sp_at_call = sp_at_call;
  wcall.returns = !(eff_override && eff_override->is_noreturn);
  wcall.is_tail_sentinel = is_tail_sentinel;
  wcall.llvm_cc = plan.llvm_cc;
  wcall.stdcall_pop_bytes = plan.stdcall_pop;
  wcall.ret_bits = plan.ret_bits;
  wcall.clobber_site_id = next_clobber_site_id_++;
  wcall.clobber_writable_image = eff_override ? eff_override->clobber_writable_image : false;

  std::vector<VA> ptr_args;
  marshal_call_args(node_id, plan, site_pc, sp_at_call, st, meta, wcall, ptr_args);

  if (eff_override && eff_override->is_noreturn) {
    nodes_[node_id].call = std::move(wcall);
    nodes_[node_id].term.kind = WalkTerminator::Kind::NoReturnCall;
    return;
  }

  if (is_tail_sentinel) {
    WalkOpenIndirect tsite =
        make_open_site(node_id, site_pc, nodes_[node_id].addr, WalkIndirectXferKind::TailCall, target_val, "symbolic",
                       std::nullopt, /*call_next_va=*/0, ret_meta, pre_call_st, pre_call_meta, known, constraints, {});
    tsite.pre_call_effect_count = pre_call_effs;
    wcall.tail_site_id = tsite.site_id;
    nodes_[node_id].term.open_site = std::move(tsite);
  }

  clobber_call_memory(sp_at_call, ptr_args, eff_override, st, meta, wcall);
  static const std::vector<std::string> kNoPreserved;
  clobber_call_regs_and_record_return(node_id, plan, eff_override ? eff_override->preserved_regs : kNoPreserved, st,
                                      meta, wcall);

  const ValueId ret_lo = wcall.result_lo;
  nodes_[node_id].call = std::move(wcall);
  meta.branch_tag = 0;
  pop_and_continue_after_call(node_id, site_pc, call_next_va, ret_lo, plan.stdcall_pop, is_call, st, meta, known,
                              constraints);
}

void EvalWalk::pop_and_continue_after_call(uint32_t node_id, VA site_pc, VA call_next_va, ValueId call_res_lo,
                                           uint32_t extra_pop, bool is_call, EvalState& st, WalkPathMeta& meta,
                                           const std::map<ValueId, uint64_t>& known,
                                           const ValueFacts::Constraints& constraints) {
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();
  const uint32_t sp_off = layout.sp_off();
  const auto sp_opt = st.read_known_reg(sp_off, pb);

  auto advance_sp = [&](uint32_t owner_node_id) {
    const bool was_stk = opts.fresh_stack && meta.reg_stack_ptr.contains(sp_off);
    const ValueId old_sp = read_reg_or_opaque(st, owner_node_id, sp_off, pb);
    erase_u32_range(meta.reg_stack_ptr, sp_off, pb);
    erase_iat_u32(meta.reg_iat_slot, sp_off, pb, pb);
    for (uint32_t i = 0; i < pb; ++i)
      meta.reg_stack_taint.erase(sp_off + i);
    if (sp_opt) {
      const uint64_t new_sp = mask_bits(*sp_opt + pb + extra_pop, pbits);
      st.write_reg(graph_, sp_off, pb, graph_.constant(new_sp, pbits));
      const bool new_is_stk = was_stk && env_.is_local_stack_va(new_sp);
      if (new_is_stk) {
        meta.reg_stack_ptr[sp_off] = pb;
        for (uint32_t i = 0; i < pb; ++i)
          meta.reg_stack_taint.insert(sp_off + i);
      }
    } else {
      const ValueId new_sp =
          graph_.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), old_sp, graph_.constant(pb + extra_pop, pbits), pbits);
      st.write_reg(graph_, sp_off, pb, new_sp);
      if (opts.fresh_stack && (was_stk || is_stack_derived_val(old_sp, false))) {
        stack_derived_values_.insert(new_sp);
        for (uint32_t i = 0; i < pb; ++i)
          meta.reg_stack_taint.insert(sp_off + i);
      }
    }
  };

  if (sp_opt) {
    if (auto ret_va_opt = env_.read_concrete_mem_u64(st, meta, *sp_opt, pb)) {
      const VA ret_addr = *ret_va_opt;
      advance_sp(node_id);
      if (ret_addr == opts.sentinel_va) {
        WalkRetMeta rmeta;
        rmeta.rsp_at_ret = *sp_opt;
        if (opts.fresh_stack) {
          const uint64_t sp_after_pop = mask_bits(*sp_opt + extra_pop, pbits);
          rmeta.stack_top_delta = static_cast<int64_t>(sp_after_pop) - static_cast<int64_t>(opts.stack_top);
        }
        const uint64_t sid = nodes_[node_id].term.open_site ? nodes_[node_id].term.open_site->site_id : 0;
        nodes_[node_id].ret_sites.push_back(WalkRetSite{node_id, sid, site_pc, nodes_[node_id].key.base.vpc, rmeta,
                                                        "vm_exit_sentinel", opts.sentinel_va, 0});
        nodes_[node_id].term.kind = WalkTerminator::Kind::Return;
        nodes_[node_id].term.return_value = call_res_lo;
        nodes_[node_id].term.return_is_stack_ptr = false;
        return;
      }
      const uint32_t tid = route_to_target(node_id, /*edge_tag=*/0, ret_addr, st, meta, known, constraints);
      nodes_[node_id].term.kind = WalkTerminator::Kind::Branch;
      nodes_[node_id].term.target = tid;
      add_unique_u32(nodes_[node_id].outgoing, tid);
      return;
    }
  }

  if (is_call && call_next_va != 0) {
    advance_sp(node_id);
    const uint32_t tid = route_to_target(node_id, /*edge_tag=*/0, call_next_va, st, meta, known, constraints);
    nodes_[node_id].term.kind = WalkTerminator::Kind::Branch;
    nodes_[node_id].term.target = tid;
    add_unique_u32(nodes_[node_id].outgoing, tid);
    return;
  }

  // Fail closed when `[SP]` is unknown on a non-call tail transfer (or missing call fallthrough):
  // emit an ordered post-call load from `[SP]` (in a continuation node if `node` already has a `WalkCall`,
  // so the load executes AFTER the call), advance `SP`, and emit `OpenIndirect(Ret)`.
  uint32_t tail_id = node_id;
  if (nodes_[node_id].call.has_value()) {
    WalkNodeKey pk;
    pk.base = nodes_[node_id].key.base;
    pk.base.addr = site_pc;
    pk.insn_idx = std::numeric_limits<size_t>::max();
    pk.decides_tag = next_synthetic_tag_++;
    tail_id = get_or_create_node(pk, nodes_[node_id].topo_depth + 1);
    nodes_[tail_id].evaluated = true;
    WalkIncoming inc;
    inc.from_node = node_id;
    inc.edge_tag = 0;
    inc.state = st;
    inc.meta = meta;
    inc.known = known;
    inc.constraints = constraints;
    nodes_[tail_id].incoming.push_back(std::move(inc));
    rebuild_node_entry_state(nodes_[tail_id]);
    nodes_[node_id].term.kind = WalkTerminator::Kind::Branch;
    nodes_[node_id].term.target = tail_id;
    add_unique_u32(nodes_[node_id].outgoing, tail_id);
  }

  ValueId ret_addr_val = 0;
  if (sp_opt) {
    if (auto sv = st.read_mem(graph_, *sp_opt, pb)) {
      ret_addr_val = *sv;
    } else {
      const uint32_t eff_idx = static_cast<uint32_t>(nodes_[tail_id].effects.size());
      ret_addr_val =
          alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, tail_id, eff_idx, 0, 0, pb, 0});
      EvalEffect ld;
      ld.kind = EvalEffect::Kind::Load;
      ld.insn_va = site_pc;
      ld.addr = graph_.constant(*sp_opt, pbits);
      ld.size = pb;
      ld.result = ret_addr_val;
      ld.addr_is_stack_ptr = env_.is_local_stack_va(*sp_opt);
      nodes_[tail_id].effects.push_back(std::move(ld));
    }
  } else {
    const ValueId dyn_sp = read_reg_or_opaque(st, tail_id, sp_off, pb);
    const uint32_t eff_idx = static_cast<uint32_t>(nodes_[tail_id].effects.size());
    ret_addr_val =
        alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, tail_id, eff_idx, 0, 0, pb, 0});
    EvalEffect ld;
    ld.kind = EvalEffect::Kind::Load;
    ld.insn_va = site_pc;
    ld.addr = dyn_sp;
    ld.size = pb;
    ld.result = ret_addr_val;
    ld.addr_is_stack_ptr = is_stack_derived_val(dyn_sp, false);
    nodes_[tail_id].effects.push_back(std::move(ld));
  }

  advance_sp(tail_id);

  WalkRetMeta rmeta;
  if (sp_opt) {
    rmeta.rsp_at_ret = *sp_opt;
    if (opts.fresh_stack) {
      const uint64_t sp_after_pop = mask_bits(*sp_opt + extra_pop, pbits);
      rmeta.stack_top_delta = static_cast<int64_t>(sp_after_pop) - static_cast<int64_t>(opts.stack_top);
    }
  }
  WalkOpenIndirect open =
      make_open_site(tail_id, site_pc, nodes_[tail_id].addr, WalkIndirectXferKind::Ret, ret_addr_val, "symbolic",
                     std::nullopt, /*call_next_va=*/0, rmeta, st, meta, known, constraints, {});
  const uint64_t sid = open.site_id;
  nodes_[tail_id].term.kind = WalkTerminator::Kind::OpenIndirect;
  nodes_[tail_id].term.open_site = std::move(open);
  nodes_[tail_id].ret_sites.push_back(WalkRetSite{tail_id, sid, site_pc, nodes_[tail_id].key.base.vpc, rmeta,
                                                  "symbolic_indirect", std::nullopt, ret_addr_val});
}

// ---------------------------------------------------------------------------
// Incremental resume() primitives: find_site_node / recover_site_rsp / inject_site_targets / prune_site
// ---------------------------------------------------------------------------

WalkNode* EvalWalk::find_site_node(uint64_t site_id) {
  auto it = site_id_to_node_.find(site_id);
  if (it == site_id_to_node_.end() || it->second >= nodes_.size()) return nullptr;
  WalkNode& n = nodes_[it->second];
  if (n.dead || !n.term.open_site || n.term.open_site->site_id != site_id) return nullptr;
  return &n;
}

const WalkNode* EvalWalk::find_site_node(uint64_t site_id) const {
  auto it = site_id_to_node_.find(site_id);
  if (it == site_id_to_node_.end() || it->second >= nodes_.size()) return nullptr;
  const WalkNode& n = nodes_[it->second];
  if (n.dead || !n.term.open_site || n.term.open_site->site_id != site_id) return nullptr;
  return &n;
}

bool EvalWalk::close_open_switch_default(uint64_t site_id) {
  WalkNode* node = find_site_node(site_id);
  if (!node || node->term.kind != WalkTerminator::Kind::Switch || !node->term.open_site) return false;
  site_id_to_node_.erase(site_id);
  node->ret_sites.erase(std::remove_if(node->ret_sites.begin(), node->ret_sites.end(),
                                       [&](const WalkRetSite& r) { return r.site_id == site_id; }),
                        node->ret_sites.end());
  node->term.open_site.reset();
  if (node->term.cases.size() == 1) {
    const uint32_t only_tgt = node->term.cases[0].target_node;
    node->term = WalkTerminator{};
    node->term.kind = WalkTerminator::Kind::Branch;
    node->term.target = only_tgt;
  }
  return true;
}

std::vector<uint32_t> EvalWalk::live_node_successors(uint32_t node_id) const {
  if (node_id >= nodes_.size() || nodes_[node_id].dead || is_pending(node_id)) return {};
  std::vector<uint32_t> out;
  for (uint32_t s : live_term_successors(nodes_[node_id].term)) {
    if (s < nodes_.size() && !nodes_[s].dead) {
      out.push_back(s);
    }
  }
  return out;
}

std::unordered_set<uint32_t> EvalWalk::collect_ancestors(uint32_t node_id) const {
  std::unordered_set<uint32_t> anc;
  if (node_id >= nodes_.size() || nodes_[node_id].dead) return anc;
  std::deque<uint32_t> q;
  anc.insert(node_id);
  q.push_back(node_id);
  while (!q.empty()) {
    const uint32_t cur = q.front();
    q.pop_front();
    for (const WalkIncoming& inc : nodes_[cur].incoming) {
      if (inc.from_node == kSyntheticEntryPred || inc.from_node >= nodes_.size()) continue;
      if (!nodes_[inc.from_node].dead && anc.insert(inc.from_node).second) {
        q.push_back(inc.from_node);
      }
    }
  }
  return anc;
}

bool EvalWalk::node_reaches_any(uint32_t src_id, const std::unordered_set<uint32_t>& targets,
                                uint32_t skip_node) const {
  if (src_id >= nodes_.size() || nodes_[src_id].dead || targets.empty()) return false;
  if (src_id == skip_node) return false;
  if (targets.contains(src_id)) return true;
  std::deque<uint32_t> q;
  std::unordered_set<uint32_t> vis;
  q.push_back(src_id);
  vis.insert(src_id);
  while (!q.empty()) {
    const uint32_t cur = q.front();
    q.pop_front();
    for (uint32_t s : live_term_successors(nodes_[cur].term)) {
      if (s == skip_node || s >= nodes_.size() || nodes_[s].dead) continue;
      if (targets.contains(s)) return true;
      if (vis.insert(s).second) q.push_back(s);
    }
  }
  return false;
}

bool EvalWalk::recover_site_rsp(uint64_t site_id, VA rsp_va, bool is_stack_ptr) {
  WalkNode* node = find_site_node(site_id);
  if (!node || !node->term.open_site) return false;
  WalkOpenIndirect& site = *node->term.open_site;
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();
  const uint32_t sp_off = env_.layout().sp_off();
  const ValueId sp_c = graph_.constant(rsp_va, pbits);

  site.state_snapshot.write_reg(graph_, sp_off, pb, sp_c);
  site.rsp_val = sp_c;
  erase_u32_range(site.meta_snapshot.reg_stack_ptr, sp_off, pb);
  erase_iat_u32(site.meta_snapshot.reg_iat_slot, sp_off, pb, pb);
  for (uint32_t i = 0; i < pb; ++i)
    site.meta_snapshot.reg_stack_taint.erase(sp_off + i);
  if (env_.opts().fresh_stack && is_stack_ptr && env_.is_local_stack_va(rsp_va)) {
    site.meta_snapshot.reg_stack_ptr[sp_off] = pb;
    for (uint32_t i = 0; i < pb; ++i)
      site.meta_snapshot.reg_stack_taint.insert(sp_off + i);
  }
  return true;
}

bool EvalWalk::inject_site_targets(uint64_t site_id, const std::vector<VA>& targets, bool keep_open_default,
                                   bool bypass_defer) {
  if (targets.empty()) return false;
  auto sit = site_id_to_node_.find(site_id);
  if (sit == site_id_to_node_.end() || sit->second >= nodes_.size()) return false;
  const uint32_t node_id = sit->second;
  if (nodes_[node_id].dead || !nodes_[node_id].term.open_site || nodes_[node_id].term.open_site->site_id != site_id) {
    return false;
  }

  std::vector<VA> dedup;
  std::unordered_set<VA> seen;
  for (VA t : targets) {
    if (seen.insert(t).second) dedup.push_back(t);
  }

  const WalkIndirectXferKind orig_kind = nodes_[node_id].term.open_site->xfer_kind;
  const bool is_tail_call = (orig_kind == WalkIndirectXferKind::TailCall);
  if (is_tail_call) {
    const EvalState& snap_st = nodes_[node_id].term.open_site->state_snapshot;
    const WalkPathMeta& snap_meta = nodes_[node_id].term.open_site->meta_snapshot;
    for (VA va : dedup) {
      CallEffect dummy;
      if (env_.classify_transfer(snap_st, snap_meta, true, va, /*is_call_or_jmp_out=*/false, dummy, 0,
                                 /*record_auto_bound=*/false, bypass_defer) != WalkTargetKind::InternalCode) {
        return false;
      }
    }
  }

  {
    auto& saved = expanded_node_targets_[nodes_[node_id].key];
    const VA site_pc = nodes_[node_id].term.open_site->insn_va;
    for (VA t : dedup) {
      add_unique_va(saved, t);
      if (!is_tail_call && site_pc != 0) add_unique_va(resolved_indirect_[site_pc], t);
    }
  }

  // Case 1: Extending an already-open `Switch` terminator.
  if (nodes_[node_id].term.kind == WalkTerminator::Kind::Switch) {
    std::vector<VA> new_vas;
    for (VA t : dedup) {
      if (!nodes_[node_id].term.open_site->forced_cases.contains(t)) {
        new_vas.push_back(t);
      }
    }
    const WalkOpenIndirect site_copy = *nodes_[node_id].term.open_site;
    const ValueId exp_tgt = expand_for_facts(site_copy.target_val);
    uint32_t etag = static_cast<uint32_t>(nodes_[node_id].term.cases.size()) + 1u;
    for (VA tgt_va : new_vas) {
      nodes_[node_id].term.open_site->forced_cases.insert(tgt_va);
      std::map<ValueId, uint64_t> cknown = site_copy.known;
      ValueFacts::Constraints ccons = site_copy.constraints;
      if (!graph_.constant_of(site_copy.target_val)) {
        append_unique_constraints(ccons, facts_.constraints_that(exp_tgt, tgt_va, /*differs=*/false));
        for (const auto& [dk, dv] : facts_.decided_by(exp_tgt, tgt_va)) {
          cknown[dk] = dv;
        }
      }
      const uint32_t cid = create_case_transfer_node(
          node_id, etag++, site_copy.insn_va, site_copy.call_next_va, site_copy.xfer_kind, tgt_va,
          site_copy.state_snapshot, site_copy.meta_snapshot, cknown, ccons, site_copy.ret_meta, bypass_defer);
      nodes_[node_id].term.cases.push_back(WalkSwitchCase{tgt_va, cid});
      add_unique_u32(nodes_[node_id].outgoing, cid);
    }
    if (!keep_open_default) {
      site_id_to_node_.erase(site_id);
      auto& rs = nodes_[node_id].ret_sites;
      rs.erase(std::remove_if(rs.begin(), rs.end(), [&](const WalkRetSite& r) { return r.site_id == site_id; }),
               rs.end());
      nodes_[node_id].term.open_site.reset();
      nodes_[node_id].term.exhaustive_switch = false;
    }
    reemit_prev_outgoing_.clear();
    reemit_reattached_.clear();
    return !new_vas.empty() || !keep_open_default;
  }

  // Case 2: Replacing an `OpenIndirect` or speculative `TailCall`.
  WalkOpenIndirect site = std::move(*nodes_[node_id].term.open_site);
  nodes_[node_id].term.open_site.reset();
  site_id_to_node_.erase(site_id);

  if (is_tail_call) {
    if (external_calls_ > 0) --external_calls_;
    nodes_[node_id].call.reset();
    if (site.pre_call_effect_count <= nodes_[node_id].effects.size()) {
      nodes_[node_id].effects.resize(site.pre_call_effect_count);
    }
    clear_outgoing_edges(node_id);
  }
  {
    auto& rs = nodes_[node_id].ret_sites;
    rs.erase(std::remove_if(rs.begin(), rs.end(), [&](const WalkRetSite& r) { return r.site_id == site_id; }),
             rs.end());
  }
  nodes_[node_id].term = WalkTerminator{};

  const WalkIndirectXferKind eff_kind =
      is_tail_call ? (site.ret_meta ? WalkIndirectXferKind::Ret : WalkIndirectXferKind::Jmp) : site.xfer_kind;

  if (dedup.size() == 1 && !keep_open_default) {
    EvalState st = std::move(site.state_snapshot);
    WalkPathMeta meta = std::move(site.meta_snapshot);
    meta.branch_tag = 0;
    std::map<ValueId, uint64_t> cknown = std::move(site.known);
    ValueFacts::Constraints ccons = std::move(site.constraints);
    if (!graph_.constant_of(site.target_val)) {
      const ValueId exp_tgt = expand_for_facts(site.target_val);
      append_unique_constraints(ccons, facts_.constraints_that(exp_tgt, dedup[0], /*differs=*/false));
      for (const auto& [dk, dv] : facts_.decided_by(exp_tgt, dedup[0])) {
        cknown[dk] = dv;
      }
      concretize_state_under_known(st, meta, cknown, ccons);
    }
    handle_control_transfer(node_id, site.insn_va, site.call_next_va, eff_kind,
                            graph_.constant(dedup[0], env_.ptr_bits()), false, std::nullopt, st, meta, cknown, ccons,
                            site.ret_meta, bypass_defer);
    reemit_prev_outgoing_.clear();
    reemit_reattached_.clear();
    return true;
  }

  emit_open_indirect_switch(node_id, site.insn_va, site.call_next_va, eff_kind, site.target_val, dedup,
                            keep_open_default, /*exhaustive=*/false, site.state_snapshot, site.meta_snapshot,
                            site.known, site.constraints, site.ret_meta, bypass_defer,
                            keep_open_default ? site.site_id : 0);
  reemit_prev_outgoing_.clear();
  reemit_reattached_.clear();
  return true;
}

bool EvalWalk::prune_site(uint64_t site_id) {
  auto sit = site_id_to_node_.find(site_id);
  if (sit == site_id_to_node_.end() || sit->second >= nodes_.size()) return false;
  const uint32_t start_id = sit->second;
  WalkNode& start = nodes_[start_id];
  if (start.dead || !start.term.open_site || start.term.open_site->site_id != site_id) return false;

  const bool is_tail_call = (start.term.open_site->xfer_kind == WalkIndirectXferKind::TailCall);
  const size_t pre_call_effs = start.term.open_site->pre_call_effect_count;
  site_id_to_node_.erase(site_id);
  start.ret_sites.erase(std::remove_if(start.ret_sites.begin(), start.ret_sites.end(),
                                       [&](const WalkRetSite& r) { return r.site_id == site_id; }),
                        start.ret_sites.end());

  if (is_tail_call) {
    if (external_calls_ > 0) --external_calls_;
    start.call.reset();
    if (pre_call_effs <= start.effects.size()) {
      start.effects.resize(pre_call_effs);
    }
  }

  // Closing an open Switch default while keeping its live cases intact.
  if (start.term.kind == WalkTerminator::Kind::Switch) {
    start.term.open_site.reset();
    if (start.term.cases.size() == 1) {
      const uint32_t only = start.term.cases[0].target_node;
      start.term = WalkTerminator{};
      start.term.kind = WalkTerminator::Kind::Branch;
      start.term.target = only;
    } else if (!start.term.cases.empty()) {
      start.term.exhaustive_switch = false;
    } else {
      start.term.kind = WalkTerminator::Kind::Trap;
    }
    if (start.term.kind != WalkTerminator::Kind::Trap) {
      prune_unreachable_nodes();
      return true;
    }
  } else {
    start.term.open_site.reset();
    start.term.kind = WalkTerminator::Kind::Trap;
  }

  // Peel dead `OpenIndirect` / `TailCall` node backward through parent branches/switches.
  std::deque<uint32_t> peel_q;
  std::unordered_set<uint32_t> peeled;
  peel_q.push_back(start_id);
  peeled.insert(start_id);

  auto clear_node_sites_before_reset = [&](WalkNode& n) {
    if (n.term.open_site) {
      site_id_to_node_.erase(n.term.open_site->site_id);
      if (n.term.open_site->xfer_kind == WalkIndirectXferKind::TailCall) {
        if (external_calls_ > 0) --external_calls_;
        n.call.reset();
      }
    }
    if (n.call && n.call->is_tail_sentinel && n.call->tail_site_id != 0) {
      site_id_to_node_.erase(n.call->tail_site_id);
    }
  };

  while (!peel_q.empty()) {
    const uint32_t cur = peel_q.front();
    peel_q.pop_front();
    if (cur == entry_node_id_) continue;

    std::vector<uint32_t> preds;
    for (const auto& inc : nodes_[cur].incoming) {
      if (inc.from_node != kSyntheticEntryPred && inc.from_node < nodes_.size() && !nodes_[inc.from_node].dead) {
        add_unique_u32(preds, inc.from_node);
      }
    }

    for (uint32_t pid : preds) {
      WalkNode& pred = nodes_[pid];
      auto remove_from_outgoing = [&](uint32_t target) {
        pred.outgoing.erase(std::remove(pred.outgoing.begin(), pred.outgoing.end(), target), pred.outgoing.end());
      };

      if (pred.term.kind == WalkTerminator::Kind::CondBranch) {
        const bool t_dead = (pred.term.true_target == cur);
        const bool f_dead = (pred.term.false_target == cur);
        if (t_dead && !f_dead) {
          const uint32_t surv = pred.term.false_target;
          clear_node_sites_before_reset(pred);
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Branch;
          pred.term.target = surv;
          remove_from_outgoing(cur);
        } else if (f_dead && !t_dead) {
          const uint32_t surv = pred.term.true_target;
          clear_node_sites_before_reset(pred);
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Branch;
          pred.term.target = surv;
          remove_from_outgoing(cur);
        } else if (t_dead && f_dead) {
          clear_node_sites_before_reset(pred);
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Trap;
          pred.outgoing.clear();
          if (peeled.insert(pid).second) peel_q.push_back(pid);
        }
      } else if (pred.term.kind == WalkTerminator::Kind::Switch) {
        if (pred.term.open_site) {
          for (const auto& sc : pred.term.cases) {
            if (sc.target_node == cur) {
              pred.term.open_site->forced_cases.erase(sc.value);
            }
          }
        }
        pred.term.cases.erase(std::remove_if(pred.term.cases.begin(), pred.term.cases.end(),
                                             [&](const WalkSwitchCase& sc) { return sc.target_node == cur; }),
                              pred.term.cases.end());
        remove_from_outgoing(cur);
        if (pred.term.cases.size() == 1 && !pred.term.open_site) {
          const uint32_t surv = pred.term.cases[0].target_node;
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Branch;
          pred.term.target = surv;
        } else if (pred.term.cases.empty() && !pred.term.open_site) {
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Trap;
          if (peeled.insert(pid).second) peel_q.push_back(pid);
        }
      } else if (pred.term.kind == WalkTerminator::Kind::Branch && pred.term.target == cur) {
        if (pid != entry_node_id_) {
          clear_node_sites_before_reset(pred);
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Trap;
          pred.outgoing.clear();
          if (peeled.insert(pid).second) peel_q.push_back(pid);
        }
      }
    }
  }

  prune_unreachable_nodes();
  return true;
}

void EvalWalk::prune_unreachable_nodes() {
  if (nodes_.empty() || entry_node_id_ >= nodes_.size()) return;

  std::vector<uint8_t> reachable(nodes_.size(), 0);
  std::deque<uint32_t> q;
  reachable[entry_node_id_] = 1;
  q.push_back(entry_node_id_);
  while (!q.empty()) {
    const uint32_t cur = q.front();
    q.pop_front();
    if (nodes_[cur].dead) continue;
    for (uint32_t succ : live_term_successors(nodes_[cur].term)) {
      if (succ < nodes_.size() && !nodes_[succ].dead && !reachable[succ]) {
        reachable[succ] = 1;
        q.push_back(succ);
      }
    }
  }

  for (uint32_t nid = 0; nid < nodes_.size(); ++nid) {
    WalkNode& n = nodes_[nid];
    if (n.dead) continue;
    if (!reachable[nid]) {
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
      n.outgoing.clear();
      n.incoming.clear();
      n.ret_sites.clear();
      continue;
    }
    // Strip incoming edges from dead/unreachable predecessors and sync `way_phi` domain.
    n.incoming.erase(std::remove_if(n.incoming.begin(), n.incoming.end(),
                                    [&](const WalkIncoming& inc) {
                                      return inc.from_node != kSyntheticEntryPred &&
                                             (inc.from_node >= nodes_.size() || !reachable[inc.from_node]);
                                    }),
                     n.incoming.end());
    sync_way_phi_domain(n);
    n.outgoing.erase(std::remove_if(n.outgoing.begin(), n.outgoing.end(),
                                    [&](uint32_t s) { return s >= nodes_.size() || !reachable[s]; }),
                     n.outgoing.end());
  }
}

}  // namespace karyo::concolic
