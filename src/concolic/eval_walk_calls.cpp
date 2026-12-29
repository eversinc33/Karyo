#include "abi_marshal.hpp"
#include "eval_walk.hpp"
#include "site_mem_bundle.hpp"

#include <karyo/win32_abi_db.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <opcodes.hh>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>

namespace karyo::concolic {

namespace {

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

void add_unique_va(std::vector<VA>& vec, VA val) {
  if (std::find(vec.begin(), vec.end(), val) == vec.end()) {
    vec.push_back(val);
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

std::optional<VA> capture_unclobbered_ret_va(const EvalWalkEnv& env, const EvalState& st, const WalkPathMeta& meta,
                                             VA sp_at_call, uint32_t pb, const std::vector<CallPtrArg>& ptr_args,
                                             const CallEffect* ce) {
  if (sp_at_call == 0) return std::nullopt;
  auto rv = env.read_concrete_mem_u64(st, meta, sp_at_call, pb);
  if (!rv) return std::nullopt;
  const VA ret_hi = (UINT64_MAX - sp_at_call < pb) ? UINT64_MAX : (sp_at_call + pb);
  for (const auto& pa : ptr_args) {
    if (pa.va >= sp_at_call && pa.va < ret_hi) return std::nullopt;
  }
  if (ce) {
    for (const auto& [cva, csz] : ce->clobber_ranges) {
      if (csz == 0) continue;
      const VA chi = (UINT64_MAX - cva < csz) ? UINT64_MAX : (cva + csz);
      if (cva < ret_hi && chi > sp_at_call) return std::nullopt;
    }
  }
  return rv;
}

}  // namespace

// ---------------------------------------------------------------------------
// Saved expanded indirect targets across loop-header rebuilds
// ---------------------------------------------------------------------------

void EvalWalk::record_torn_down_expanded_site(const WalkNode& node) {
  auto it = expanded_node_targets_.find(node.key);
  if (it == expanded_node_targets_.end() || it->second.targets.empty()) return;
  SavedExpandedSite copy = it->second;
  copy.source_key = node.key;
  auto& bucket = rebuild_torn_down_targets_[{node.addr, copy.insn_va}];
  for (auto& existing : bucket) {
    if (existing.source_key == copy.source_key) {
      existing.bypass_defer = existing.bypass_defer || copy.bypass_defer;
      for (VA tva : copy.targets) {
        add_unique_va(existing.targets, tva);
      }
      return;
    }
  }
  bucket.push_back(std::move(copy));
}

const EvalWalk::SavedExpandedSite* EvalWalk::find_saved_expanded_targets(const WalkNode& node, VA site_pc) const {
  if (auto it = expanded_node_targets_.find(node.key);
      it != expanded_node_targets_.end() && !it->second.targets.empty()) {
    const SavedExpandedSite& saved = it->second;
    if (saved.insn_va == 0 || site_pc == 0 || saved.insn_va == site_pc) {
      return &saved;
    }
  }
  if (auto rit = rebuild_torn_down_targets_.find({node.addr, site_pc});
      rit != rebuild_torn_down_targets_.end() && !rit->second.empty()) {
    const auto& vec = rit->second;
    auto is_eligible = [&](const SavedExpandedSite& e) -> bool {
      if (e.targets.empty()) return false;
      if (key_to_node_.contains(e.source_key)) return false;
      if (e.source_key.is_block_entry() != node.key.is_block_entry()) return false;
      if (e.source_key.insn_idx != node.key.insn_idx || e.source_key.op_idx != node.key.op_idx) return false;
      if (e.source_key.base.branch_tag != node.key.base.branch_tag) return false;
      if (e.source_key.base.call_stack != node.key.base.call_stack) return false;
      return true;
    };
    const SavedExpandedSite* same_vpc_same_split = nullptr;
    bool same_vpc_same_split_ambig = false;
    const SavedExpandedSite* same_vpc = nullptr;
    bool same_vpc_ambig = false;
    for (const auto& e : vec) {
      if (!is_eligible(e) || e.vpc != node.key.base.vpc) continue;
      if (e.source_key.base.split_id == node.key.base.split_id) {
        if (same_vpc_same_split) same_vpc_same_split_ambig = true;
        else same_vpc_same_split = &e;
      }
      if (same_vpc) same_vpc_ambig = true;
      else same_vpc = &e;
    }
    if (same_vpc_same_split && !same_vpc_same_split_ambig) return same_vpc_same_split;
    if (same_vpc && !same_vpc_ambig) return same_vpc;

    if (node.key.base.vpc == 0) {
      const SavedExpandedSite* unique_match = nullptr;
      for (const auto& e : vec) {
        if (!is_eligible(e)) continue;
        if (unique_match != nullptr) return nullptr;
        unique_match = &e;
      }
      if (unique_match) return unique_match;
    }
  }
  return nullptr;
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
  site.ret_reg_val = read_entry_return_value(node_id, st_copy, meta).first;
  site.rsp_val = read_reg_or_opaque(st_copy, node_id, env_.layout().sp_off(), pb);
  const uint32_t sp_off = env_.layout().sp_off();
  const uint32_t ip_off = env_.layout().ip_off();
  for (uint32_t coff : env_.layout().full_gpr_compact_offs()) {
    if (coff == sp_off || coff == ip_off) continue;
    if (st_copy.read_known_reg(coff, pb).has_value()) continue;
    if (auto vid = st_copy.read_reg(graph_, coff, pb); vid && !graph_.constant_of(*vid).has_value()) {
      site.sym_gpr_vals.emplace_back(coff, *vid);
    }
  }
  site.state_snapshot = std::move(st_copy);
  site.meta_snapshot = meta;
  site.known = known;
  site.constraints = constraints;
  site.forced_cases = std::move(forced_cases);
  site_id_to_node_[site.site_id] = node_id;
  return site;
}

void EvalWalk::emit_open_indirect_switch(
    uint32_t node_id, VA site_pc, VA call_next_va, WalkIndirectXferKind xfer_kind, ValueId target_val,
    const std::vector<VA>& targets, bool keep_open_default, bool exhaustive, const EvalState& st,
    const WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known, const ValueFacts::Constraints& constraints,
    const std::optional<WalkRetMeta>& ret_meta, bool bypass_defer, uint64_t reuse_site_id,
    const std::unordered_map<VA, std::vector<WalkOpenIndirect::CaseRegOverride>>* per_case_regs,
    bool has_recovered_state) {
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
    EvalState case_st = st;
    WalkPathMeta case_meta = meta;
    if (per_case_regs) {
      if (auto oit = per_case_regs->find(tgt_va); oit != per_case_regs->end()) {
        for (const auto& ov : oit->second) {
          apply_recovered_reg_to_state(case_st, case_meta, ov.compact_off, ov.value, ov.is_stack_ptr);
        }
      }
    }
    const uint32_t cid = create_case_transfer_node(node_id, etag++, site_pc, call_next_va, xfer_kind, tgt_va, case_st,
                                                   case_meta, case_known, case_cons, ret_meta, bypass_defer);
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
    if (per_case_regs) {
      open.per_case_recovered_regs = *per_case_regs;
    }
    open.has_recovered_state = has_recovered_state;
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
        saved.insn_va = site_pc;
        saved.block_va = block_va;
        saved.vpc = from_vpc;
        saved.bypass_defer = saved.bypass_defer || bypass_defer;
        for (VA tva : *vals) {
          add_unique_va(saved.targets, tva);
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
  std::vector<std::string> non_abi_inputs;
  const WalkTargetKind kind = env_.classify_transfer(st, meta, has_target, target, /*is_call_or_jmp_out=*/true, eff,
                                                     site_pc, /*record_auto_bound=*/true, bypass_defer, std::nullopt,
                                                     /*is_fallthrough=*/false, &non_abi_inputs);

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
      const auto [rv, rv_stk] = read_entry_return_value(node_id, st, meta);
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
      pop_and_continue_after_call(node_id, site_pc, call_next_va, /*extra_pop=*/0, is_call, st, meta, known,
                                  constraints);
      return;
    }

    case WalkTargetKind::ExternalCall: {
      if (is_ret && ret_meta && has_target) {
        nodes_[node_id].ret_sites.push_back(
            WalkRetSite{node_id, 0, site_pc, from_vpc, *ret_meta,
                        env_.overlay().is_mapped(target, 1) ? "internal_ret" : "unmapped", target, 0});
      }
      apply_external_call(node_id, eff, target, site_pc, call_next_va, is_call, st, meta, known, constraints,
                          std::move(non_abi_inputs));
      return;
    }

    case WalkTargetKind::Deferred: {
      if (!bypass_defer) {
        if (const SavedExpandedSite* saved = find_saved_expanded_targets(nodes_[node_id], site_pc);
            saved && saved->bypass_defer &&
            std::find(saved->targets.begin(), saved->targets.end(), target) != saved->targets.end()) {
          const std::vector<VA> saved_targets = saved->targets;
          auto& dst = expanded_node_targets_[from_key];
          dst.insn_va = site_pc;
          dst.block_va = block_va;
          dst.vpc = from_vpc;
          dst.bypass_defer = true;
          for (VA tva : saved_targets) {
            add_unique_va(dst.targets, tva);
          }
          handle_control_transfer(node_id, site_pc, call_next_va, xfer_kind, target_val, target_is_stack_ptr,
                                  target_iat_slot, st, meta, known, constraints, ret_meta, /*bypass_defer=*/true);
          return;
        }
      }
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
        const VA sp_at_push = st.read_known_reg(env_.layout().sp_off(), pb).value_or(0);
        if (sp_at_push != 0) {
          meta.call_stack.push_back(CallFrame{call_next_va, sp_at_push});
        } else {
          const bool dup = std::any_of(meta.call_stack.begin(), meta.call_stack.end(), [&](const CallFrame& f) {
            return f.ret_va == call_next_va && f.sp_at_push == 0;
          });
          if (!dup) meta.call_stack.push_back(CallFrame{call_next_va, 0});
        }
      }
      const uint32_t tid = route_to_target(node_id, /*edge_tag=*/0, target, st, meta, known, constraints);
      nodes_[node_id].term.kind = WalkTerminator::Kind::Branch;
      nodes_[node_id].term.target = tid;
      add_unique_u32(nodes_[node_id].outgoing, tid);
      return;
    }

    case WalkTargetKind::IndirectCall: {
      // Preserve previously-expanded targets on re-emission with an open default fallback,
      // using the node's honest post-widening state and never leaking stale recovered state.
      if (!has_target) {
        if (const SavedExpandedSite* saved = find_saved_expanded_targets(nodes_[node_id], site_pc)) {
          const std::vector<VA> saved_targets = saved->targets;
          const bool saved_bypass = bypass_defer || saved->bypass_defer;
          auto& dst = expanded_node_targets_[from_key];
          dst.insn_va = site_pc;
          dst.block_va = block_va;
          dst.vpc = from_vpc;
          dst.bypass_defer = dst.bypass_defer || saved_bypass;
          for (VA tva : saved_targets) {
            add_unique_va(dst.targets, tva);
          }
          emit_open_indirect_switch(node_id, site_pc, call_next_va, xfer_kind, target_val, saved_targets,
                                    /*keep_open_default=*/true, /*exhaustive=*/false, st, meta, known, constraints,
                                    ret_meta, saved_bypass);
          return;
        }
      }

      const bool in_disp = in_va_ranges(site_pc, opts.node_key.dispatcher_ranges) ||
                           in_va_ranges(block_va, opts.node_key.dispatcher_ranges);
      const auto sp_opt = st.read_known_reg(env_.layout().sp_off(), pb);
      std::optional<CallEffect> site_eff;
      if (site_pc != 0) {
        if (auto sit = opts.call_boundary.site_effects.find(site_pc); sit != opts.call_boundary.site_effects.end()) {
          site_eff = sit->second;
        }
      }
      if (!site_eff && is_call) {
        if (auto sit2 = opts.call_boundary.site_effects.find(block_va); sit2 != opts.call_boundary.site_effects.end()) {
          site_eff = sit2->second;
        } else if (opts.call_boundary.custom_call_effect_fn) {
          EvalStateView view(st, meta, env_.overlay(), env_.layout(), opts, env_.arenas(), site_pc, nullptr, {},
                             site_pc);
          site_eff = opts.call_boundary.custom_call_effect_fn(view, 0);
        }
      }
      const bool try_tail_call =
          !is_call && sp_opt.has_value() &&
          (site_eff.has_value() || (opts.call_boundary.speculative_indirect_tail_calls && !in_disp));
      if (is_call || try_tail_call) {
        if (is_call && site_eff && !site_eff->symbol_name.empty()) {
          apply_default_win32_abi_to_explicit_effect(env_.arch(), *site_eff);
          apply_external_call(node_id, *site_eff, target, site_pc, call_next_va, /*is_call=*/true, st, meta, known,
                              constraints);
          return;
        }
        std::optional<VA> call_ret_va;
        if (sp_opt) {
          call_ret_va = env_.read_concrete_mem_u64(st, meta, *sp_opt, pb);
        }
        if (!call_ret_va && is_call && call_next_va != 0) {
          call_ret_va = call_next_va;
        }
        if (call_ret_va) {
          const VA ret_va = *call_ret_va;
          const bool is_tail_sentinel = !is_call && ret_va == opts.sentinel_va;
          const bool ret_in_image =
              ret_va >= env_.image_lo() && ret_va < env_.image_hi() && env_.overlay().is_mapped(ret_va, 1);
          if (is_tail_sentinel || ret_in_image) {
            if (!is_call && site_eff && !site_eff->symbol_name.empty()) {
              apply_default_win32_abi_to_explicit_effect(env_.arch(), *site_eff);
              apply_external_call(node_id, *site_eff, target, site_pc, call_next_va, /*is_call=*/false, st, meta, known,
                                  constraints);
              return;
            }
            const int ind_arity =
                (env_.arch() == Arch::X86)
                    ? (site_eff ? site_eff->arity : -1)
                    : ((site_eff && site_eff->arity >= 0)
                           ? site_eff->arity
                           : (is_tail_sentinel
                                  ? static_cast<int>(std::min<uint32_t>(std::max<uint32_t>(4u, opts.num_args),
                                                                        static_cast<uint32_t>(kMaxCallArity)))
                                  : 4));
            apply_indirect_call(node_id, target_val, ind_arity, site_pc, call_next_va, is_tail_sentinel,
                                site_eff ? &*site_eff : nullptr, is_call, ret_meta, st, meta, known, constraints);
            return;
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

std::pair<ValueId, bool> EvalWalk::read_entry_return_value(uint32_t node_id, EvalState& st, const WalkPathMeta& meta) {
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();
  const AbiRetSlot& ret = env_.entry_abi_layout().ret;
  const uint32_t pb = env_.ptr_bytes();

  switch (ret.kind) {
    case AbiValKind::Void:
      return {0, false};
    case AbiValKind::Gpr: {
      const ValueId rv = read_reg_or_opaque(st, node_id, layout.ret_off(), pb);
      const bool rv_stk = opts.fresh_stack && meta.reg_stack_ptr.contains(layout.ret_off());
      return {rv, rv_stk};
    }
    case AbiValKind::Gpr64: {
      const ValueId lo = read_reg_or_opaque(st, node_id, layout.ret_off(), 4);
      ValueId hi = graph_.constant(0, 32);
      if (auto edx = layout.find_reg("EDX")) {
        hi = read_reg_or_opaque(st, node_id, edx->first, 4);
      }
      return {graph_.op(static_cast<uint32_t>(ghidra::CPUI_PIECE), hi, lo, 64, /*aux_bytes=*/4), false};
    }
    case AbiValKind::F32:
    case AbiValKind::F64:
    case AbiValKind::Vec128: {
      if (auto xmm0 = layout.find_reg("XMM0")) {
        return {read_reg_or_opaque(st, node_id, xmm0->first, ret.byte_size), false};
      }
      const unsigned rbits = ret.byte_size * 8u;
      return {(rbits <= 64u) ? graph_.constant(0, rbits) : graph_.wide_constant({0, 0}, rbits), false};
    }
  }
  return {0, false};
}

bool EvalWalk::is_unwritten_win64_arg_reg(const EvalState& st, uint32_t reg_off, int arg_idx,
                                          bool is_tail_sentinel) const {
  const uint32_t pb = env_.ptr_bytes();
  bool is_live_entry_gpr = false;
  const auto& eparams = env_.entry_abi_layout().params;
  if (static_cast<size_t>(arg_idx) < eparams.size()) {
    is_live_entry_gpr =
        (eparams[static_cast<size_t>(arg_idx)].kind == AbiValKind::Gpr && eparams[static_cast<size_t>(arg_idx)].in_reg);
  }
  const bool allow_entry_reg = !is_tail_sentinel && !is_live_entry_gpr;
  UnknownOrigin::Kind expected_kind = UnknownOrigin::Kind::CallClobberReg;
  uint32_t expected_node_id = 0;
  uint64_t expected_clobber_site = 0;
  ValueId expected_entry_val = 0;
  for (uint32_t b = 0; b < pb; ++b) {
    const EvalCell c = st.reg_cell(reg_off + b);
    if (c.kind != EvalCell::Part || c.value == 0 || c.value >= graph_.size()) return false;
    if (graph_.node(c.value).kind != ValueGraph::Kind::Unknown) return false;
    auto oit = unknown_origins_.find(c.value);
    if (oit == unknown_origins_.end()) return false;
    const UnknownOrigin& orig = oit->second;
    const bool ok_kind = (orig.kind == UnknownOrigin::Kind::CallClobberReg) ||
                         (allow_entry_reg && orig.kind == UnknownOrigin::Kind::EntryReg);
    if (!ok_kind) return false;
    const uint64_t byte_off = static_cast<uint64_t>(reg_off) + b;
    if (byte_off < orig.offset || byte_off - orig.offset >= orig.size) return false;
    if (c.index != static_cast<uint8_t>(byte_off - orig.offset)) return false;
    if (b == 0) {
      expected_kind = orig.kind;
      expected_node_id = orig.node_id;
      expected_clobber_site = orig.clobber_site;
      expected_entry_val = c.value;
    } else {
      if (orig.kind != expected_kind || orig.node_id != expected_node_id ||
          orig.clobber_site != expected_clobber_site) {
        return false;
      }
      if (expected_kind == UnknownOrigin::Kind::EntryReg && c.value != expected_entry_val) {
        return false;
      }
    }
  }
  return true;
}

void EvalWalk::trim_inferred_win64_arity(EvalWalkEnv::CallAbiPlan& plan, const EvalState& st,
                                         bool is_tail_sentinel) const {
  if (env_.arch() != Arch::X86_64 || !plan.arity_inferred || plan.arity <= 0 || plan.arity > 4) return;
  static constexpr const char* kWin64Regs[4] = {"RCX", "RDX", "R8", "R9"};
  const uint32_t pb = env_.ptr_bytes();
  for (int a = plan.arity - 1; a >= 0; --a) {
    auto slot = env_.layout().find_reg(kWin64Regs[a]);
    if (!slot || slot->second < pb) break;
    if (!is_unwritten_win64_arg_reg(st, slot->first, a, is_tail_sentinel)) break;
    plan.arity = a;
  }
  if (plan.param_kinds.size() > static_cast<size_t>(plan.arity)) {
    plan.param_kinds.resize(static_cast<size_t>(plan.arity));
  }
}

void EvalWalk::marshal_call_args(uint32_t node_id, const EvalWalkEnv::CallAbiPlan& plan, VA site_pc, VA sp_at_call,
                                 EvalState& st, WalkPathMeta& meta, WalkCall& wcall,
                                 std::vector<CallPtrArg>& out_ptr_args, bool& out_has_sym_stack_arg) {
  out_has_sym_stack_arg = false;
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();

  std::vector<AbiValKind> pkinds = plan.param_kinds;
  if (static_cast<int>(pkinds.size()) != plan.arity) {
    pkinds.assign(static_cast<size_t>(std::max(0, plan.arity)), AbiValKind::Gpr);
  }
  const ResolvedAbiLayout call_layout = resolve_abi_layout(env_.arch(), llvm_cc_to_calling_conv(plan.llvm_cc), pkinds,
                                                           plan.ret_kind, wcall.is_variadic, /*strict_x64_cc=*/false);
  wcall.param_kinds = pkinds;

  for (const AbiParamSlot& p : call_layout.params) {
    const uint32_t sz = p.byte_size;
    const unsigned bits = sz * 8u;
    if (p.in_reg) {
      auto slot = layout.find_reg(p.reg_name);
      ValueId av = 0;
      bool arg_stk = false;
      if (slot) {
        av = read_reg_or_opaque(st, node_id, slot->first, sz);
        if (p.kind == AbiValKind::Gpr) {
          if (auto cv = st.read_known_reg(slot->first, pb)) {
            out_ptr_args.push_back(CallPtrArg{p.param_index, *cv});
            if (opts.fresh_stack && meta.reg_stack_ptr.contains(slot->first) && env_.is_stack_frame_va(*cv)) {
              arg_stk = true;
              wcall.escaped_stack_arg = true;
              meta.stack_addr_escaped = true;
            }
          } else if (opts.fresh_stack &&
                     (meta.reg_stack_taint.contains(slot->first) || is_stack_derived_val(av, false))) {
            wcall.escaped_stack_arg = true;
            meta.stack_addr_escaped = true;
            out_has_sym_stack_arg = true;
          }
        } else if (opts.fresh_stack && is_stack_derived_val(av, false)) {
          wcall.escaped_stack_arg = true;
          meta.stack_addr_escaped = true;
          out_has_sym_stack_arg = true;
        }
      } else {
        av = (bits <= 64u) ? graph_.constant(0, bits) : graph_.wide_constant({0, 0}, bits);
      }
      wcall.arguments.push_back(av);
      wcall.arg_is_stack_ptr.push_back(arg_stk);
      continue;
    }

    const uint64_t slot_off = p.stack_offset;
    ValueId av = 0;
    bool arg_stk = false;
    if (sp_at_call != 0) {
      const VA slot_va = mask_bits(sp_at_call + slot_off, pbits);
      if (sz <= 8) {
        if (auto cv = env_.read_concrete_mem_u64(st, meta, slot_va, sz)) {
          av = graph_.constant(*cv, bits);
          if (p.kind == AbiValKind::Gpr) {
            out_ptr_args.push_back(CallPtrArg{p.param_index, *cv});
            if (opts.fresh_stack && meta.mem_stack_ptr.contains(slot_va) && env_.is_stack_frame_va(*cv)) {
              arg_stk = true;
              wcall.escaped_stack_arg = true;
              meta.stack_addr_escaped = true;
            }
          }
        }
      }
      if (av == 0) {
        if (auto sv = st.read_mem(graph_, slot_va, sz)) {
          av = *sv;
          if (opts.fresh_stack && is_stack_derived_val(av, false)) {
            wcall.escaped_stack_arg = true;
            meta.stack_addr_escaped = true;
            out_has_sym_stack_arg = true;
          }
        } else {
          const uint32_t eff_idx = static_cast<uint32_t>(nodes_[node_id].effects.size());
          av = alloc_unknown(bits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, node_id, eff_idx, 0, 0, sz, 0});
          EvalEffect ld;
          ld.kind = EvalEffect::Kind::Load;
          ld.insn_va = site_pc;
          ld.addr = graph_.constant(slot_va, pbits);
          ld.size = sz;
          ld.result = av;
          ld.addr_is_stack_ptr = env_.is_local_stack_va(slot_va);
          nodes_[node_id].effects.push_back(std::move(ld));
          if (opts.fresh_stack && (meta.stack_addr_escaped || meta.sym_stack_ptr_spilled)) {
            wcall.escaped_stack_arg = true;
            meta.stack_addr_escaped = true;
            out_has_sym_stack_arg = true;
          }
        }
      }
    } else {
      const ValueId dyn_sp = read_reg_or_opaque(st, node_id, layout.sp_off(), pb);
      const ValueId dyn_addr =
          graph_.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), dyn_sp, graph_.constant(slot_off, pbits), pbits);
      const uint32_t eff_idx = static_cast<uint32_t>(nodes_[node_id].effects.size());
      av = alloc_unknown(bits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, node_id, eff_idx, 0, 0, sz, 0});
      EvalEffect ld;
      ld.kind = EvalEffect::Kind::Load;
      ld.insn_va = site_pc;
      ld.addr = dyn_addr;
      ld.size = sz;
      ld.result = av;
      ld.addr_is_stack_ptr = is_stack_derived_val(dyn_addr, false);
      nodes_[node_id].effects.push_back(std::move(ld));
      if (opts.fresh_stack && (meta.stack_addr_escaped || meta.sym_stack_ptr_spilled)) {
        wcall.escaped_stack_arg = true;
        meta.stack_addr_escaped = true;
        out_has_sym_stack_arg = true;
      }
    }
    wcall.arguments.push_back(av);
    wcall.arg_is_stack_ptr.push_back(arg_stk);
  }
}

void EvalWalk::maybe_mark_dead_call_ret_push(uint32_t node_id, size_t pre_call_effs, VA site_pc, VA call_next_va,
                                             VA sp_at_call, bool is_call, const std::vector<CallPtrArg>& ptr_args,
                                             bool has_sym_stack_arg, const CallEffect* eff_ptr, const WalkCall& wcall) {
  if (!is_call || has_sym_stack_arg) return;
  if (call_next_va == 0 || site_pc == 0 || sp_at_call == 0 || pre_call_effs == 0) return;
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();
  const int sidx = env_.stack_alloca_idx();
  if (!env_.opts().fresh_stack || sidx < 0 || env_.find_arena_index(sp_at_call, pb) != sidx) return;

  EvalEffect& last = nodes_[node_id].effects[pre_call_effs - 1];
  if (last.kind != EvalEffect::Kind::Store || last.insn_va != site_pc || last.size != pb || last.val_is_stack_ptr) {
    return;
  }
  if (graph_.constant_of(last.addr) != sp_at_call) return;
  if (graph_.constant_of(last.value) != mask_bits(call_next_va, pbits)) return;

  const VA sp_end = (UINT64_MAX - sp_at_call < pb) ? UINT64_MAX : (sp_at_call + pb);
  for (const auto& pa : ptr_args) {
    if (env_.find_arena_index(pa.va, 1) == sidx && pa.va < sp_end) return;
  }
  for (ValueId av : wcall.arguments) {
    if (auto cv = graph_.constant_of(av)) {
      if (env_.find_arena_index(*cv, 1) == sidx && *cv < sp_end) return;
    } else if (is_stack_derived_val(av, false)) {
      return;
    }
  }
  if (eff_ptr != nullptr) {
    for (const auto& [cva, csz] : eff_ptr->clobber_ranges) {
      if (csz == 0) continue;
      const VA chi = (UINT64_MAX - cva < csz) ? UINT64_MAX : (cva + csz);
      if (cva < sp_end && chi > sp_at_call) return;
    }
  }
  last.is_call_ret_push = true;
}

void EvalWalk::clobber_call_memory(VA sp_at_call, const std::vector<CallPtrArg>& ptr_args, const CallEffect* eff,
                                   EvalState& st, WalkPathMeta& meta, WalkCall& wcall) {
  const auto& opts = env_.opts();
  const uint32_t pb = env_.ptr_bytes();
  const uint64_t explicit_stack_win = opts.call_boundary.stack_out_param_sync_bytes;
  auto clamp_hi = [](VA base, uint64_t win, VA limit) -> VA {
    return (UINT64_MAX - base < win) ? limit : std::min<VA>(base + win, limit);
  };

  // Clobber memory reachable through pointer arguments.
  for (const CallPtrArg& pa : ptr_args) {
    const VA p = pa.va;
    if (p == 0 || p == opts.sentinel_va) continue;
    std::optional<uint64_t> abi_write_bytes = (eff && !eff->symbol_name.empty())
                                                  ? win32_api_arg_write_bytes(env_.arch(), eff->symbol_name, pa.arg_idx)
                                                  : std::nullopt;
    if (!abi_write_bytes && eff && !eff->symbol_name.empty()) {
      if (auto len_idx = win32_api_arg_write_len_arg(eff->symbol_name, pa.arg_idx);
          len_idx && *len_idx < wcall.arguments.size()) {
        abi_write_bytes = graph_.constant_of(wcall.arguments[*len_idx]);
      }
    }
    if (abi_write_bytes && *abi_write_bytes == 0) continue;

    VA lo = p;
    VA hi = p;
    const int aidx = env_.find_arena_index(p, 1);
    if (aidx >= 0) {
      const auto& ar = env_.arenas()[static_cast<size_t>(aidx)];
      uint64_t arena_hi = (UINT64_MAX - ar.base_va < ar.size) ? UINT64_MAX : (ar.base_va + ar.size);
      if (aidx == env_.stack_alloca_idx() && opts.fresh_stack) arena_hi = std::min<uint64_t>(arena_hi, opts.stack_top);
      lo = std::max<VA>(p, ar.base_va);
      if (abi_write_bytes) hi = clamp_hi(p, *abi_write_bytes, arena_hi);
      else if (aidx == env_.stack_alloca_idx())
        hi = explicit_stack_win ? clamp_hi(p, explicit_stack_win, arena_hi) : arena_hi;
      else hi = clamp_hi(p, 0x100ULL, arena_hi);
    } else if (env_.is_caller_stack_va(p, 1)) {
      const VA frame_hi = env_.stack_frame_end();
      hi = abi_write_bytes ? clamp_hi(p, *abi_write_bytes, frame_hi)
                           : (explicit_stack_win ? clamp_hi(p, explicit_stack_win, frame_hi) : frame_hi);
    } else {
      const SectionInfo* sec = env_.image().section_at(p);
      if (!sec || (!wcall.clobber_constant_memory && env_.image().is_readonly(p))) continue;
      const VA sec_end = (UINT64_MAX - sec->va < sec->virtual_size) ? UINT64_MAX : (sec->va + sec->virtual_size);
      hi = clamp_hi(p, abi_write_bytes.value_or(0x400ULL), sec_end);
    }
    if (sp_at_call != 0 && lo < sp_at_call && sp_at_call < hi) hi = sp_at_call;
    if (lo >= hi) continue;
    materialize_partial_mem_stack_ptrs(st, meta, graph_, stack_derived_values_, stack_base_val_, caller_stack_base_val_,
                                       env_, lo, hi - lo);
    erase_iat_va(meta.mem_iat_slot, lo, hi - lo, pb);
    bool sp_overlapped = false;
    erase_va_range(meta.mem_stack_ptr, lo, hi - lo, &sp_overlapped);
    if (opts.fresh_stack && sp_overlapped) meta.sym_stack_ptr_spilled = true;
    st.mark_mem_opaque(lo, hi, /*mark_unset=*/true);
    if (aidx >= 0 && !(wcall.escaped_stack_arg && aidx == env_.stack_alloca_idx())) {
      wcall.clobber_ranges.emplace_back(lo, hi);
    }
  }

  const VA stk_guard_hi =
      (UINT64_MAX - env_.stack_arena_end() >= 0x200ULL) ? (env_.stack_arena_end() + 0x200ULL) : UINT64_MAX;
  if (wcall.clobber_constant_memory) {
    meta.constant_memory_invalidated = true;
    invalidate_mem_by_pred(st, meta, graph_, stack_derived_values_, stack_base_val_, caller_stack_base_val_, env_,
                           [&](VA va) {
                             if (opts.fresh_stack && va >= opts.stack_base && va < stk_guard_hi) return false;
                             if (env_.find_arena_index(va, 1) >= 0) return false;
                             return env_.is_immutable_constant_range(va, 1);
                           });
  }

  if (!eff) return;

  if (eff->clobber_writable_image) {
    meta.writable_image_invalidated = true;
    invalidate_mem_by_pred(st, meta, graph_, stack_derived_values_, stack_base_val_, caller_stack_base_val_, env_,
                           [&](VA va) {
                             if (opts.fresh_stack && va >= opts.stack_base && va < stk_guard_hi) return false;
                             if (env_.find_arena_index(va, 1) >= 0) return false;
                             if (!meta.constant_memory_invalidated && env_.is_immutable_constant_range(va, 1))
                               return false;
                             return true;
                           });
  }
  for (const auto& [cva, csz] : eff->clobber_ranges) {
    if (csz == 0) continue;
    const VA chi = (UINT64_MAX - cva < csz) ? UINT64_MAX : (cva + csz);
    materialize_partial_mem_stack_ptrs(st, meta, graph_, stack_derived_values_, stack_base_val_, caller_stack_base_val_,
                                       env_, cva, chi - cva);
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
                                                   WalkPathMeta& meta, WalkCall& wcall, bool zero_volatiles) {
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();
  const uint64_t clob_sid = wcall.clobber_site_id;

  auto clear_reg_meta = [&](uint32_t off, uint32_t sz) {
    erase_u32_range(meta.reg_stack_ptr, off, sz);
    erase_iat_u32(meta.reg_iat_slot, off, sz, pb);
    for (uint32_t i = 0; i < sz; ++i)
      meta.reg_stack_taint.erase(off + i);
  };
  auto clobber_reg_range = [&](uint32_t off, uint32_t sz, bool may_carry_stk) {
    if (sz == 0) return;
    clear_reg_meta(off, sz);
    if (zero_volatiles) {
      for (uint32_t cur = 0, c = 0; cur < sz; cur += c) {
        c = std::min<uint32_t>(sz - cur, 8u);
        st.write_reg(graph_, off + cur, c, graph_.constant(0, c * 8u));
      }
      return;
    }
    for (uint32_t cur = 0, chunk = 0; cur < sz; cur += chunk) {
      chunk = next_clobber_chunk_size(sz - cur);
      const ValueId u = alloc_unknown(
          chunk * 8u, UnknownOrigin{UnknownOrigin::Kind::CallClobberReg, node_id, 0, 0, off + cur, chunk, clob_sid});
      st.write_reg(graph_, off + cur, chunk, u);
      if (opts.fresh_stack && may_carry_stk && meta.stack_addr_escaped) {
        stack_derived_values_.insert(u);
        for (uint32_t i = 0; i < chunk; ++i)
          meta.reg_stack_taint.insert(off + cur + i);
      }
      wcall.clobbered_regs.push_back(WalkCall::ClobberedReg{off + cur, chunk, clob_sid, u});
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
  const bool keep_all_flags = std::any_of(kX86FlagsGroupNames.begin(), kX86FlagsGroupNames.end(),
                                          [&](const char* nm) { return keep.contains(nm); });
  for (const char* fl : kX86CoreStatusFlags) {
    if (!keep_all_flags && !keep.contains(fl)) clobber_reg_name(fl, false);
  }

  const uint32_t vol_vecs = X86SimdLayout::volatile_vec_count(env_.arch());
  const uint32_t max_vecs = X86SimdLayout::max_vec_regs(env_.arch());
  bool xmm0_kept = false;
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
    if (i == 0) xmm0_kept = keep_low;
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

  // Record return register(s) according to `plan.ret_kind`.
  if (plan.ret_kind == AbiValKind::Void) return;

  if (is_xmm_abi_kind(plan.ret_kind)) {
    const uint32_t rbytes = abi_val_kind_bytes(env_.arch(), plan.ret_kind);
    const unsigned rbits = rbytes * 8u;
    std::optional<std::pair<uint32_t, uint32_t>> vreg0;
    if (auto s = layout.find_reg("ZMM0")) vreg0 = s;
    else if (auto s = layout.find_reg("YMM0")) vreg0 = s;
    else if (auto s = layout.find_reg("XMM0")) vreg0 = s;
    if (vreg0) {
      const ValueId ret_lo =
          alloc_unknown(rbits, UnknownOrigin{UnknownOrigin::Kind::CallResult, node_id, 0, 0, vreg0->first, rbytes, 0});
      wcall.result_lo = ret_lo;
      clear_reg_meta(vreg0->first, vreg0->second);
      st.write_reg(graph_, vreg0->first, rbytes, ret_lo);
      if (vreg0->second > rbytes && xmm0_kept) {
        clobber_reg_range(vreg0->first + rbytes, vreg0->second - rbytes, false);
      }
    }
    return;
  }

  // GPR return (`RAX`/`EAX`, plus `EDX` for x86 `Gpr64`).
  // When `!plan.ret_explicit` and `plan.ret_kind == Gpr`, preserve `RAX`/`EAX` if listed in `preserved_regs`.
  const bool preserve_ret_lo =
      (!plan.ret_explicit) && (plan.ret_kind == AbiValKind::Gpr) && keep.contains(layout.ret_name());
  if (!preserve_ret_lo) {
    const ValueId ret_lo =
        alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::CallResult, node_id, 0, 0, layout.ret_off(), pb, 0});
    wcall.result_lo = ret_lo;
    clear_reg_meta(layout.ret_off(), pb);
    st.write_reg(graph_, layout.ret_off(), pb, ret_lo);
    if (opts.fresh_stack && meta.stack_addr_escaped) {
      stack_derived_values_.insert(ret_lo);
      for (uint32_t i = 0; i < pb; ++i)
        meta.reg_stack_taint.insert(layout.ret_off() + i);
    }
  }

  if (env_.arch() == Arch::X86 && plan.ret_kind == AbiValKind::Gpr64) {
    if (auto edx = layout.find_reg("EDX")) {
      const ValueId ret_hi =
          alloc_unknown(pbits, UnknownOrigin{UnknownOrigin::Kind::CallResult, node_id, 0, 1, edx->first, pb, 0});
      wcall.result_hi = ret_hi;
      clear_reg_meta(edx->first, pb);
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
                                   const std::map<ValueId, uint64_t>& known, const ValueFacts::Constraints& constraints,
                                   std::vector<std::string> non_abi_input_regs) {
  ++external_calls_;
  const uint32_t pb = env_.ptr_bytes();
  const VA sp_at_call = st.read_known_reg(env_.layout().sp_off(), pb).value_or(0);
  const EvalWalkEnv::CallAbiPlan* existing_sig = nullptr;
  if (!eff.symbol_name.empty()) {
    if (auto it = declared_extern_sigs_.find(eff.symbol_name); it != declared_extern_sigs_.end()) {
      existing_sig = &it->second;
    }
  }
  const bool is_tail_sentinel =
      !is_call && sp_at_call != 0 && env_.read_concrete_mem_u64(st, meta, sp_at_call, pb) == env_.opts().sentinel_va;
  const std::optional<int> max_stk_args = (eff.arity < 0) ? env_.x64_max_stack_args_for(target_va) : std::nullopt;
  EvalWalkEnv::CallAbiPlan plan =
      env_.resolve_external_call_plan(eff, st, sp_at_call, existing_sig, max_stk_args, is_tail_sentinel);
  trim_inferred_win64_arity(plan, st, is_tail_sentinel);
  if (!eff.symbol_name.empty() && !existing_sig && !eff.is_variadic && !plan.arity_inferred) {
    declared_extern_sigs_.emplace(eff.symbol_name, plan);
  }

  WalkCall wcall;
  wcall.is_indirect = false;
  wcall.symbol = eff.symbol_name;
  wcall.target_va = target_va;
  wcall.site_va = site_pc;
  wcall.sp_at_call = sp_at_call;
  wcall.returns = !eff.is_noreturn;
  wcall.is_variadic = eff.is_variadic;
  wcall.llvm_cc = plan.llvm_cc;
  wcall.stdcall_pop_bytes = plan.stdcall_pop;
  wcall.ret_kind = plan.ret_kind;
  wcall.clobber_site_id = next_clobber_site_id_++;
  wcall.clobber_writable_image = eff.clobber_writable_image;
  wcall.clobber_constant_memory = eff.clobber_constant_memory || is_const_memory_clobbering_api(eff.symbol_name);
  wcall.non_abi_input_regs = std::move(non_abi_input_regs);

  const size_t pre_call_effs = nodes_[node_id].effects.size();
  std::vector<CallPtrArg> ptr_args;
  bool has_sym_stack_arg = false;
  marshal_call_args(node_id, plan, site_pc, sp_at_call, st, meta, wcall, ptr_args, has_sym_stack_arg);
  maybe_mark_dead_call_ret_push(node_id, pre_call_effs, site_pc, call_next_va, sp_at_call, is_call, ptr_args,
                                has_sym_stack_arg, &eff, wcall);

  if (eff.is_noreturn) {
    nodes_[node_id].call = std::move(wcall);
    nodes_[node_id].term.kind = WalkTerminator::Kind::NoReturnCall;
    return;
  }

  const std::optional<VA> pre_call_ret_va = capture_unclobbered_ret_va(env_, st, meta, sp_at_call, pb, ptr_args, &eff);

  clobber_call_memory(sp_at_call, ptr_args, &eff, st, meta, wcall);
  const bool zero_vol = is_call_effect_abi_resolved(env_.arch(), eff) &&
                        eff.volatile_clobber_policy.value_or(env_.opts().call_boundary.volatile_clobber_policy) ==
                            VolatileClobberPolicy::Zero;
  clobber_call_regs_and_record_return(node_id, plan, eff.preserved_regs, st, meta, wcall, zero_vol);

  nodes_[node_id].call = std::move(wcall);
  meta.branch_tag = 0;
  pop_and_continue_after_call(node_id, site_pc, call_next_va, plan.stdcall_pop, is_call, st, meta, known, constraints,
                              pre_call_ret_va, sp_at_call);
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
  EvalWalkEnv::CallAbiPlan plan =
      env_.resolve_indirect_call_plan(arity, eff_override, st, sp_at_call, is_tail_sentinel);
  trim_inferred_win64_arity(plan, st, is_tail_sentinel);

  WalkCall wcall;
  wcall.is_indirect = true;
  wcall.target_val = target_val;
  wcall.site_va = site_pc;
  wcall.sp_at_call = sp_at_call;
  wcall.returns = !(eff_override && eff_override->is_noreturn);
  wcall.is_variadic = (eff_override && eff_override->is_variadic);
  wcall.is_tail_sentinel = is_tail_sentinel;
  wcall.llvm_cc = plan.llvm_cc;
  wcall.stdcall_pop_bytes = plan.stdcall_pop;
  wcall.ret_kind = plan.ret_kind;
  wcall.clobber_site_id = next_clobber_site_id_++;
  wcall.clobber_writable_image = eff_override ? eff_override->clobber_writable_image : false;
  wcall.clobber_constant_memory = eff_override ? (eff_override->clobber_constant_memory ||
                                                  is_const_memory_clobbering_api(eff_override->symbol_name))
                                               : true;

  std::vector<CallPtrArg> ptr_args;
  bool has_sym_stack_arg = false;
  marshal_call_args(node_id, plan, site_pc, sp_at_call, st, meta, wcall, ptr_args, has_sym_stack_arg);
  maybe_mark_dead_call_ret_push(node_id, pre_call_effs, site_pc, call_next_va, sp_at_call, is_call, ptr_args,
                                has_sym_stack_arg, eff_override, wcall);

  if (eff_override && eff_override->is_noreturn) {
    nodes_[node_id].call = std::move(wcall);
    nodes_[node_id].term.kind = WalkTerminator::Kind::NoReturnCall;
    return;
  }

  if (is_tail_sentinel && !eff_override) {
    WalkOpenIndirect tsite =
        make_open_site(node_id, site_pc, nodes_[node_id].addr, WalkIndirectXferKind::TailCall, target_val, "symbolic",
                       std::nullopt, /*call_next_va=*/0, ret_meta, pre_call_st, pre_call_meta, known, constraints, {});
    tsite.pre_call_effect_count = pre_call_effs;
    wcall.tail_site_id = tsite.site_id;
    nodes_[node_id].term.open_site = std::move(tsite);
  }

  const std::optional<VA> pre_call_ret_va =
      capture_unclobbered_ret_va(env_, st, meta, sp_at_call, pb, ptr_args, eff_override);

  clobber_call_memory(sp_at_call, ptr_args, eff_override, st, meta, wcall);
  static const std::vector<std::string> kNoPreserved;
  const bool zero_vol = eff_override && is_call_effect_abi_resolved(env_.arch(), *eff_override) &&
                        eff_override->volatile_clobber_policy.value_or(
                            env_.opts().call_boundary.volatile_clobber_policy) == VolatileClobberPolicy::Zero;
  clobber_call_regs_and_record_return(node_id, plan, eff_override ? eff_override->preserved_regs : kNoPreserved, st,
                                      meta, wcall, zero_vol);

  nodes_[node_id].call = std::move(wcall);
  meta.branch_tag = 0;
  pop_and_continue_after_call(node_id, site_pc, call_next_va, plan.stdcall_pop, is_call, st, meta, known, constraints,
                              pre_call_ret_va, sp_at_call);
}

void EvalWalk::pop_and_continue_after_call(uint32_t node_id, VA site_pc, VA call_next_va, uint32_t extra_pop,
                                           bool is_call, EvalState& st, WalkPathMeta& meta,
                                           const std::map<ValueId, uint64_t>& known,
                                           const ValueFacts::Constraints& constraints,
                                           std::optional<VA> pre_call_ret_va, VA pre_call_sp) {
  const auto& opts = env_.opts();
  const auto& layout = env_.layout();
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();
  const uint32_t sp_off = layout.sp_off();
  const auto sp_opt = st.read_known_reg(sp_off, pb);

  auto advance_sp = [&](uint32_t owner_node_id) {
    const bool was_stk = opts.fresh_stack && meta.reg_stack_ptr.contains(sp_off);
    const bool was_stk_taint = opts.fresh_stack && meta.reg_stack_taint.contains(sp_off);
    const ValueId old_sp = read_reg_or_opaque(st, owner_node_id, sp_off, pb);
    erase_u32_range(meta.reg_stack_ptr, sp_off, pb);
    erase_iat_u32(meta.reg_iat_slot, sp_off, pb, pb);
    for (uint32_t i = 0; i < pb; ++i)
      meta.reg_stack_taint.erase(sp_off + i);
    const uint64_t sp_delta = static_cast<uint64_t>(pb) + static_cast<uint64_t>(extra_pop);
    if (sp_opt) {
      const uint64_t new_sp = mask_bits(*sp_opt + sp_delta, pbits);
      const bool new_is_stk = was_stk && env_.is_stack_frame_va(new_sp);
      if (was_stk && !new_is_stk && opts.fresh_stack && stack_base_val_ != 0 && env_.is_stack_frame_va(*sp_opt)) {
        const ValueId mat_sp =
            materialize_stack_frame_ptr(graph_, stack_base_val_, caller_stack_base_val_, *sp_opt, env_);
        if (mat_sp != 0 && !graph_.constant_of(mat_sp)) stack_derived_values_.insert(mat_sp);
        const ValueId new_sp_v =
            graph_.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), mat_sp, graph_.constant(sp_delta, pbits), pbits);
        if (new_sp_v != 0 && !graph_.constant_of(new_sp_v)) stack_derived_values_.insert(new_sp_v);
        st.write_reg(graph_, sp_off, pb, new_sp_v);
        for (uint32_t i = 0; i < pb; ++i)
          meta.reg_stack_taint.insert(sp_off + i);
      } else {
        st.write_reg(graph_, sp_off, pb, graph_.constant(new_sp, pbits));
        if (new_is_stk) {
          meta.reg_stack_ptr[sp_off] = pb;
          for (uint32_t i = 0; i < pb; ++i)
            meta.reg_stack_taint.insert(sp_off + i);
        }
      }
    } else {
      const ValueId new_sp =
          graph_.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), old_sp, graph_.constant(sp_delta, pbits), pbits);
      st.write_reg(graph_, sp_off, pb, new_sp);
      if (opts.fresh_stack && (was_stk || was_stk_taint || is_stack_derived_val(old_sp, false))) {
        stack_derived_values_.insert(new_sp);
        for (uint32_t i = 0; i < pb; ++i)
          meta.reg_stack_taint.insert(sp_off + i);
      }
    }
  };

  if (sp_opt) {
    auto ret_va_opt = env_.read_concrete_mem_u64(st, meta, *sp_opt, pb);
    if (!ret_va_opt && pre_call_ret_va && pre_call_sp != 0 && *sp_opt == pre_call_sp) {
      ret_va_opt = pre_call_ret_va;
    }
    if (ret_va_opt) {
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
        const auto [rv, rv_stk] = read_entry_return_value(node_id, st, meta);
        nodes_[node_id].term.kind = WalkTerminator::Kind::Return;
        nodes_[node_id].term.return_value = rv;
        nodes_[node_id].term.return_is_stack_ptr = rv_stk;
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
    alloc_deterministic_synthetic_tag(pk, /*kind_tag=*/3, nodes_[node_id].key, /*edge_tag=*/0, site_pc, 0);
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
  if (const SavedExpandedSite* saved = find_saved_expanded_targets(nodes_[tail_id], site_pc)) {
    const std::vector<VA> saved_targets = saved->targets;
    const bool saved_bypass = saved->bypass_defer;
    auto& dst = expanded_node_targets_[nodes_[tail_id].key];
    dst.insn_va = site_pc;
    dst.block_va = nodes_[tail_id].addr;
    dst.vpc = nodes_[tail_id].key.base.vpc;
    dst.bypass_defer = dst.bypass_defer || saved_bypass;
    for (VA tva : saved_targets) {
      add_unique_va(dst.targets, tva);
    }
    emit_open_indirect_switch(tail_id, site_pc, /*call_next_va=*/0, WalkIndirectXferKind::Ret, ret_addr_val,
                              saved_targets, /*keep_open_default=*/true, /*exhaustive=*/false, st, meta, known,
                              constraints, rmeta, saved_bypass);
    return;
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
  dirty_nodes_.insert(node->id);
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

void EvalWalk::apply_recovered_reg_to_state(EvalState& st, WalkPathMeta& meta, uint32_t compact_off, VA reg_va,
                                            bool is_stack_ptr) {
  const uint32_t pb = env_.ptr_bytes();
  const unsigned pbits = env_.ptr_bits();
  const VA masked_va = mask_bits(reg_va, pbits);
  const ValueId val_c = graph_.constant(masked_va, pbits);

  st.write_reg(graph_, compact_off, pb, val_c);
  erase_u32_range(meta.reg_stack_ptr, compact_off, pb);
  erase_iat_u32(meta.reg_iat_slot, compact_off, pb, pb);
  for (uint32_t i = 0; i < pb; ++i)
    meta.reg_stack_taint.erase(compact_off + i);
  if (env_.opts().fresh_stack && is_stack_ptr && env_.is_local_stack_va(masked_va)) {
    meta.reg_stack_ptr[compact_off] = pb;
    for (uint32_t i = 0; i < pb; ++i)
      meta.reg_stack_taint.insert(compact_off + i);
  }
}

bool EvalWalk::recover_site_reg(uint64_t site_id, uint32_t compact_off, VA reg_va, bool is_stack_ptr) {
  WalkNode* node = find_site_node(site_id);
  if (!node || !node->term.open_site) return false;
  if (!env_.layout().is_full_gpr_compact_off(compact_off)) return false;
  WalkOpenIndirect& site = *node->term.open_site;
  const unsigned pbits = env_.ptr_bits();
  const VA masked_va = mask_bits(reg_va, pbits);

  apply_recovered_reg_to_state(site.state_snapshot, site.meta_snapshot, compact_off, masked_va, is_stack_ptr);
  const ValueId val_c = graph_.constant(masked_va, pbits);
  if (compact_off == env_.layout().sp_off()) {
    site.rsp_val = val_c;
  }
  const AbiValKind entry_ret_kind = env_.entry_abi_layout().ret.kind;
  if (entry_ret_kind == AbiValKind::Gpr && compact_off == env_.layout().ret_off()) {
    site.ret_reg_val = val_c;
  } else if (entry_ret_kind == AbiValKind::Gpr64) {
    auto edx = env_.layout().find_reg("EDX");
    if (compact_off == env_.layout().ret_off() || (edx && compact_off == edx->first)) {
      EvalState st_copy = site.state_snapshot;
      site.ret_reg_val = read_entry_return_value(node->id, st_copy, site.meta_snapshot).first;
    }
  }
  site.sym_gpr_vals.erase(std::remove_if(site.sym_gpr_vals.begin(), site.sym_gpr_vals.end(),
                                         [&](const std::pair<uint32_t, ValueId>& p) { return p.first == compact_off; }),
                          site.sym_gpr_vals.end());
  site.has_recovered_state = true;
  dirty_nodes_.insert(node->id);
  return true;
}

bool EvalWalk::recover_site_case_reg(uint64_t site_id, VA target_va, uint32_t compact_off, VA reg_va,
                                     bool is_stack_ptr) {
  WalkNode* node = find_site_node(site_id);
  if (!node || !node->term.open_site) return false;
  if (!env_.layout().is_full_gpr_compact_off(compact_off) && compact_off != env_.layout().sp_off()) return false;
  WalkOpenIndirect& site = *node->term.open_site;
  const uint32_t pb = env_.ptr_bytes();
  if (site.state_snapshot.read_known_reg(compact_off, pb).has_value()) return false;
  const VA masked_target_va = mask_bits(target_va, env_.ptr_bits());
  const VA masked_va = mask_bits(reg_va, env_.ptr_bits());
  auto& vec = site.per_case_recovered_regs[masked_target_va];
  for (const auto& existing : vec) {
    if (existing.compact_off == compact_off) return false;
  }
  vec.push_back(WalkOpenIndirect::CaseRegOverride{compact_off, masked_va, is_stack_ptr});
  site.has_recovered_state = true;
  dirty_nodes_.insert(node->id);
  return true;
}

bool EvalWalk::recover_site_rsp(uint64_t site_id, VA rsp_va, bool is_stack_ptr) {
  return recover_site_reg(site_id, env_.layout().sp_off(), rsp_va, is_stack_ptr);
}

bool EvalWalk::recover_site_mem(uint64_t site_id, VA va, const std::vector<uint8_t>& bytes) {
  WalkNode* node = find_site_node(site_id);
  if (!node || !node->term.open_site || bytes.empty()) return false;
  if (bytes.size() - 1 > UINT64_MAX - va) return false;
  if (bytes.size() > std::numeric_limits<uint32_t>::max()) return false;
  if (!env_.is_local_stack_va(va) || !env_.is_local_stack_va(va + bytes.size() - 1)) {
    const int aidx = env_.find_arena_index(va, static_cast<uint32_t>(bytes.size()));
    const bool in_non_stack_arena = (aidx >= 0 && aidx != env_.stack_alloca_idx());
    const bool in_fixed_key = is_fixed_mem_key_range(env_, va, bytes.size());
    if (!in_non_stack_arena && !in_fixed_key) return false;
  }

  WalkOpenIndirect& site = *node->term.open_site;
  bool wrote_any = false;
  bool in_run = false;
  VA run_va = 0;
  uint64_t run_len = 0;
  auto flush_run = [&]() {
    if (!in_run || run_len == 0) return;
    bool had_partial = false;
    erase_va_range(site.meta_snapshot.mem_stack_ptr, run_va, run_len, nullptr, &had_partial);
    if (env_.opts().fresh_stack && had_partial) {
      site.meta_snapshot.sym_stack_ptr_spilled = true;
    }
    erase_iat_va(site.meta_snapshot.mem_iat_slot, run_va, run_len, env_.ptr_bytes());
    in_run = false;
    run_len = 0;
  };
  for (size_t i = 0; i < bytes.size(); ++i) {
    const VA bva = va + i;
    if (!site.state_snapshot.read_known_mem(bva, 1).has_value()) {
      site.state_snapshot.set_mem_cell(bva, EvalCell{0, 0, bytes[i], EvalCell::Known});
      if (!in_run) {
        in_run = true;
        run_va = bva;
        run_len = 1;
      } else {
        ++run_len;
      }
      wrote_any = true;
    } else {
      flush_run();
    }
  }
  flush_run();
  if (!wrote_any) return false;
  site.has_recovered_state = true;
  dirty_nodes_.insert(node->id);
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
    const VA site_pc = nodes_[node_id].term.open_site->insn_va;
    auto& saved = expanded_node_targets_[nodes_[node_id].key];
    saved.insn_va = site_pc;
    saved.block_va = nodes_[node_id].addr;
    saved.vpc = nodes_[node_id].key.base.vpc;
    saved.bypass_defer = saved.bypass_defer || bypass_defer;
    for (VA t : dedup) {
      add_unique_va(saved.targets, t);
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
      EvalState case_st = site_copy.state_snapshot;
      WalkPathMeta case_meta = site_copy.meta_snapshot;
      if (auto oit = site_copy.per_case_recovered_regs.find(tgt_va); oit != site_copy.per_case_recovered_regs.end()) {
        for (const auto& ov : oit->second) {
          apply_recovered_reg_to_state(case_st, case_meta, ov.compact_off, ov.value, ov.is_stack_ptr);
        }
      }
      const uint32_t cid =
          create_case_transfer_node(node_id, etag++, site_copy.insn_va, site_copy.call_next_va, site_copy.xfer_kind,
                                    tgt_va, case_st, case_meta, cknown, ccons, site_copy.ret_meta, bypass_defer);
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
    const bool mutated = !new_vas.empty() || !keep_open_default;
    if (mutated) dirty_nodes_.insert(node_id);
    return mutated;
  }

  // Case 2: Replacing an `OpenIndirect` or speculative `TailCall`.
  dirty_nodes_.insert(node_id);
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
    if (auto oit = site.per_case_recovered_regs.find(dedup[0]); oit != site.per_case_recovered_regs.end()) {
      for (const auto& ov : oit->second) {
        apply_recovered_reg_to_state(st, meta, ov.compact_off, ov.value, ov.is_stack_ptr);
      }
    }
    handle_control_transfer(node_id, site.insn_va, site.call_next_va, eff_kind,
                            graph_.constant(dedup[0], env_.ptr_bits()), false, std::nullopt, st, meta, cknown, ccons,
                            site.ret_meta, bypass_defer);
    reemit_prev_outgoing_.clear();
    reemit_reattached_.clear();
    return true;
  }

  emit_open_indirect_switch(
      node_id, site.insn_va, site.call_next_va, eff_kind, site.target_val, dedup, keep_open_default,
      /*exhaustive=*/false, site.state_snapshot, site.meta_snapshot, site.known, site.constraints, site.ret_meta,
      bypass_defer, keep_open_default ? site.site_id : 0, &site.per_case_recovered_regs, site.has_recovered_state);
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
  dirty_nodes_.insert(start_id);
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
      rebuild_torn_down_targets_.clear();
      return true;
    }
  } else {
    start.term.open_site.reset();
    start.term.kind = WalkTerminator::Kind::Trap;
  }
  expanded_node_targets_.erase(start.key);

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
          dirty_nodes_.insert(pid);
        } else if (f_dead && !t_dead) {
          const uint32_t surv = pred.term.true_target;
          clear_node_sites_before_reset(pred);
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Branch;
          pred.term.target = surv;
          remove_from_outgoing(cur);
          dirty_nodes_.insert(pid);
        } else if (t_dead && f_dead) {
          clear_node_sites_before_reset(pred);
          expanded_node_targets_.erase(pred.key);
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Trap;
          pred.outgoing.clear();
          dirty_nodes_.insert(pid);
          if (peeled.insert(pid).second) peel_q.push_back(pid);
        }
      } else if (pred.term.kind == WalkTerminator::Kind::Switch) {
        auto remove_expanded_case = [&](VA val) {
          if (auto eit = expanded_node_targets_.find(pred.key); eit != expanded_node_targets_.end()) {
            auto& tv = eit->second.targets;
            tv.erase(std::remove(tv.begin(), tv.end(), val), tv.end());
            if (tv.empty()) expanded_node_targets_.erase(eit);
          }
        };
        for (const auto& sc : pred.term.cases) {
          if (sc.target_node == cur) {
            if (pred.term.open_site) {
              pred.term.open_site->forced_cases.erase(sc.value);
            }
            remove_expanded_case(sc.value);
          }
        }
        pred.term.cases.erase(std::remove_if(pred.term.cases.begin(), pred.term.cases.end(),
                                             [&](const WalkSwitchCase& sc) { return sc.target_node == cur; }),
                              pred.term.cases.end());
        remove_from_outgoing(cur);
        dirty_nodes_.insert(pid);
        if (pred.term.cases.size() == 1 && !pred.term.open_site) {
          const uint32_t surv = pred.term.cases[0].target_node;
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Branch;
          pred.term.target = surv;
        } else if (pred.term.cases.empty() && !pred.term.open_site) {
          expanded_node_targets_.erase(pred.key);
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Trap;
          if (peeled.insert(pid).second) peel_q.push_back(pid);
        }
      } else if (pred.term.kind == WalkTerminator::Kind::Branch && pred.term.target == cur) {
        if (pid != entry_node_id_) {
          clear_node_sites_before_reset(pred);
          expanded_node_targets_.erase(pred.key);
          pred.term = WalkTerminator{};
          pred.term.kind = WalkTerminator::Kind::Trap;
          pred.outgoing.clear();
          dirty_nodes_.insert(pid);
          if (peeled.insert(pid).second) peel_q.push_back(pid);
        }
      }
    }
  }

  prune_unreachable_nodes();
  rebuild_torn_down_targets_.clear();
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
      n.outgoing.clear();
      n.incoming.clear();
      n.ret_sites.clear();
      continue;
    }
    // Strip incoming edges from dead/unreachable predecessors and sync `way_phi` / loop-header PHI domains.
    const size_t prev_inc_size = n.incoming.size();
    n.incoming.erase(std::remove_if(n.incoming.begin(), n.incoming.end(),
                                    [&](const WalkIncoming& inc) {
                                      return inc.from_node != kSyntheticEntryPred &&
                                             (inc.from_node >= nodes_.size() || !reachable[inc.from_node]);
                                    }),
                     n.incoming.end());
    if (n.is_loop_header && n.incoming.size() != prev_inc_size) {
      update_loop_header_phi_domains(n);
    }
    sync_way_phi_domain(n);
    const size_t prev_out_size = n.outgoing.size();
    n.outgoing.erase(std::remove_if(n.outgoing.begin(), n.outgoing.end(),
                                    [&](uint32_t s) { return s >= nodes_.size() || !reachable[s]; }),
                     n.outgoing.end());
    if (n.incoming.size() != prev_inc_size || n.outgoing.size() != prev_out_size) {
      dirty_nodes_.insert(nid);
    }
  }
}

}  // namespace karyo::concolic
