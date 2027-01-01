#include "eval_lift.hpp"

#include "abi_marshal.hpp"
#include "site_mem_bundle.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/llvm_compat.hpp>
#include <karyo/pcode_lowering.hpp>

#include <opcodes.hh>

#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <deque>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace karyo::concolic {

namespace {

std::string format_hex_va(VA va) {
  std::ostringstream oss;
  oss << std::hex << va;
  return oss.str();
}

std::string format_expr_preview(const llvm::Value* v) {
  if (!v) return {};
  std::string prev;
  llvm::raw_string_ostream rso(prev);
  if (llvm::isa<llvm::Instruction>(v)) {
    v->print(rso);
  } else {
    v->printAsOperand(rso, /*PrintType=*/true);
  }
  rso.flush();
  while (!prev.empty() && (prev.front() == ' ' || prev.front() == '\t')) {
    prev.erase(prev.begin());
  }
  if (prev.size() > 160) prev.resize(160);
  return prev;
}

std::string format_ssa_operand(const llvm::Value* v) {
  if (!v) return {};
  std::string nm;
  llvm::raw_string_ostream rso(nm);
  v->printAsOperand(rso, /*PrintType=*/false);
  rso.flush();
  return nm;
}

bool value_dag_contains_opcode(const ValueGraph& g, ValueId root, uint32_t target_opc, ValueId target_id) {
  if (root == 0 || root >= g.size()) return false;
  std::vector<ValueId> wl{root};
  std::unordered_set<ValueId> seen{root};
  while (!wl.empty()) {
    const ValueId cur = wl.back();
    wl.pop_back();
    if (target_id != 0 && cur == target_id) return true;
    const ValueGraph::Node& n = g.node(cur);
    if (n.kind != ValueGraph::Kind::Op) continue;
    if (target_opc != 0 && n.opcode == target_opc) return true;
    if (n.a != 0 && seen.insert(n.a).second) wl.push_back(n.a);
    if (n.b != 0 && seen.insert(n.b).second) wl.push_back(n.b);
    if (n.opcode == ValueGraph::kSelect && n.imm != 0) {
      const ValueId cid = static_cast<ValueId>(n.imm);
      if (seen.insert(cid).second) wl.push_back(cid);
    }
  }
  return false;
}

class DirectSsaLifter {
 public:
  DirectSsaLifter(const EvalWalk& walk, const std::string& func_name, bool attach_site_bundles)
      : walk_(walk),
        env_(walk.env()),
        graph_(walk.graph()),
        arch_(env_.arch()),
        ptr_bytes_(env_.ptr_bytes()),
        ptr_bits_(env_.ptr_bits()),
        func_name_(func_name),
        attach_site_bundles_(attach_site_bundles) {}

  EvalLiftResult lift() {
    collect_rpo();
    compute_dominators();
    analyze_stack_needs();
    compute_variadic_direct_symbols();
    setup_module_and_entry();
    precreate_blocks_and_phis();
    emit_all_nodes();
    wire_phis();
    finalize_module_metadata();

    EvalLiftResult res;
    res.module = std::move(lm_);
    res.call_ret_push_stores = std::move(call_ret_push_stores_);
    res.site_id_to_bname = std::move(site_id_to_bname_);
    res.site_id_to_ssa = std::move(site_id_to_ssa_);
    res.site_id_to_preview = std::move(site_id_to_preview_);
    res.node_id_to_bname = std::move(node_id_to_bname_);
    return res;
  }

 private:
  struct LiftedEdge {
    uint32_t pred_id = 0;  // EvalWalk::kSyntheticEntryPred for `entry` -> entry_node
    uint32_t edge_tag = 0;
    bool exact_tag = false;
    uint32_t dst_id = 0;
    llvm::BasicBlock* pred_bb = nullptr;
  };

  void collect_rpo() {
    const auto& nodes = walk_.nodes();
    if (nodes.empty() || walk_.entry_node_id() >= nodes.size()) return;
    if (nodes[walk_.entry_node_id()].dead) return;

    // Iterative post-order DFS over reachable live nodes -> reverse gives RPO.
    struct Frame {
      uint32_t id = 0;
      std::vector<uint32_t> succs;
      size_t idx = 0;
    };
    std::vector<Frame> stk;
    std::unordered_set<uint32_t> visited;
    visited.insert(walk_.entry_node_id());
    stk.push_back({walk_.entry_node_id(), walk_.live_node_successors(walk_.entry_node_id()), 0});

    std::vector<uint32_t> post_order;
    while (!stk.empty()) {
      Frame& f = stk.back();
      if (f.idx < f.succs.size()) {
        const uint32_t nxt = f.succs[f.idx++];
        if (visited.insert(nxt).second) {
          stk.push_back({nxt, walk_.live_node_successors(nxt), 0});
        }
      } else {
        post_order.push_back(f.id);
        stk.pop_back();
      }
    }
    rpo_.assign(post_order.rbegin(), post_order.rend());
    reachable_.insert(rpo_.begin(), rpo_.end());
    if (attach_site_bundles_) mem_bundle_plan_ = collect_site_mem_bundle_slots(env_, walk_, rpo_);
  }

  void compute_dominators() {
    const size_t n = rpo_.size();
    if (n == 0) return;

    std::unordered_map<uint32_t, uint32_t> rpo_idx;
    rpo_idx.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
      rpo_idx.emplace(rpo_[i], static_cast<uint32_t>(i));
    }

    std::vector<std::vector<uint32_t>> preds(n);
    for (size_t u = 0; u < n; ++u) {
      for (uint32_t s_nid : walk_.live_node_successors(rpo_[u])) {
        if (auto it = rpo_idx.find(s_nid); it != rpo_idx.end()) {
          preds[it->second].push_back(static_cast<uint32_t>(u));
        }
      }
    }

    constexpr uint32_t kUndef = UINT32_MAX;
    std::vector<uint32_t> idom(n, kUndef);
    idom[0] = 0;

    auto intersect = [&](uint32_t b1, uint32_t b2) -> uint32_t {
      while (b1 != b2) {
        while (b1 > b2)
          b1 = idom[b1];
        while (b2 > b1)
          b2 = idom[b2];
      }
      return b1;
    };

    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t b = 1; b < n; ++b) {
        uint32_t new_idom = kUndef;
        for (uint32_t p : preds[b]) {
          if (idom[p] == kUndef) continue;
          new_idom = (new_idom == kUndef) ? p : intersect(p, new_idom);
        }
        if (new_idom != kUndef && idom[b] != new_idom) {
          idom[b] = new_idom;
          changed = true;
        }
      }
    }

    std::vector<std::vector<uint32_t>> dom_children(n);
    for (size_t b = 1; b < n; ++b) {
      if (idom[b] != kUndef) {
        dom_children[idom[b]].push_back(static_cast<uint32_t>(b));
      }
    }

    dom_order_.clear();
    dom_order_.reserve(n);
    node_dom_depth_.clear();
    node_dom_depth_.reserve(n * 2);

    std::vector<std::pair<uint32_t, uint32_t>> stk;
    stk.emplace_back(0u, 1u);
    while (!stk.empty()) {
      auto [u, depth] = stk.back();
      stk.pop_back();
      dom_order_.push_back(rpo_[u]);
      node_dom_depth_[rpo_[u]] = depth;
      for (auto it = dom_children[u].rbegin(); it != dom_children[u].rend(); ++it) {
        stk.emplace_back(*it, depth + 1u);
      }
    }
  }

  void register_sub_bb(llvm::BasicBlock* sub_bb, llvm::BasicBlock* parent_bb) {
    if (!sub_bb || bb_dom_depth_.contains(sub_bb)) return;
    auto it = bb_dom_depth_.find(parent_bb);
    const uint64_t pdepth = (it != bb_dom_depth_.end()) ? it->second : 0;
    bb_dom_depth_[sub_bb] = pdepth + 1;
  }

  bool is_local_stack_expr(ValueId id, bool include_reloaded_ptrs = false) const {
    if (id == 0 || id >= graph_.size() || graph_.constant_of(id)) return false;
    const ValueId sb = walk_.stack_base_val();
    if (sb != 0 && value_dag_contains_opcode(graph_, id, 0, sb)) return true;
    // Track maximum active value bits through zero-extensions and low subpieces;
    // a value provably <= 0xFFFF cannot be a valid stack pointer.
    ValueId narrow = id;
    uint32_t max_active_bits = graph_.bits(id);
    for (unsigned depth = 0; depth < 16 && narrow != 0 && narrow < graph_.size(); ++depth) {
      const ValueGraph::Node& nn = graph_.node(narrow);
      if (nn.kind != ValueGraph::Kind::Op || nn.a == 0) break;
      if (nn.opcode == static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT)) {
        max_active_bits = std::min<uint32_t>(max_active_bits, graph_.bits(nn.a));
        narrow = nn.a;
      } else if (nn.opcode == static_cast<uint32_t>(ghidra::CPUI_SUBPIECE) && nn.imm == 0) {
        max_active_bits = std::min<uint32_t>(max_active_bits, nn.bits);
        narrow = nn.a;
      } else {
        break;
      }
    }
    const bool sdv_hit = is_stack_derived_value(graph_, walk_.stack_derived_values(), id);
    const bool allow_reloaded = include_reloaded_ptrs && any_stack_escaped_or_spilled_ && max_active_bits > 16u;
    if (!sdv_hit && !allow_reloaded) return false;
    std::vector<ValueId> wl{id};
    std::unordered_set<ValueId> vis{id};
    size_t steps = 0;
    const auto& origins = walk_.unknown_origins();
    const auto& sdv = walk_.stack_derived_values();
    while (!wl.empty()) {
      const ValueId cur = wl.back();
      wl.pop_back();
      if (++steps > 256) return true;
      if (cur == 0 || cur >= graph_.size() || graph_.constant_of(cur)) continue;
      const ValueGraph::Node& gn = graph_.node(cur);
      if (gn.kind == ValueGraph::Kind::Unknown) {
        auto oit = origins.find(cur);
        if (oit == origins.end()) {
          if (sdv.contains(cur) || allow_reloaded) return true;
          continue;
        }
        switch (oit->second.kind) {
          case UnknownOrigin::Kind::StackBase:
          case UnknownOrigin::Kind::CallerStackBase:
            return true;
          case UnknownOrigin::Kind::CallResult:
          case UnknownOrigin::Kind::CallClobberReg:
            continue;
          case UnknownOrigin::Kind::EffectResult:
          case UnknownOrigin::Kind::OpaqueInsnClobberReg:
          case UnknownOrigin::Kind::OpaqueReg:
            if (sdv.contains(cur) || allow_reloaded) return true;
            continue;
          default:
            if (sdv.contains(cur)) return true;
            continue;
        }
      }
      if (gn.kind == ValueGraph::Kind::Op && gn.opcode != ValueGraph::kImageLoad) {
        if (gn.a != 0 && vis.insert(gn.a).second) wl.push_back(gn.a);
        if (gn.b != 0 && vis.insert(gn.b).second) wl.push_back(gn.b);
        if (gn.opcode == ValueGraph::kSelect && gn.imm != 0) {
          const ValueId cid = static_cast<ValueId>(gn.imm);
          if (vis.insert(cid).second) wl.push_back(cid);
        }
      }
    }
    return false;
  }

  void analyze_stack_needs() {
    stack_has_any_load_or_escape_ = false;
    stack_sentinel_observable_ = false;
    has_dyn_stack_read_ = false;
    any_stack_escaped_or_spilled_ = false;
    is_default_cstack_ = false;
    concrete_stack_reads_.clear();

    const int sidx = env_.stack_alloca_idx();
    if (sidx < 0 || !env_.opts().fresh_stack) {
      return;
    }
    const auto& arenas = env_.arenas();
    const auto& sar = arenas[static_cast<size_t>(sidx)];
    if (sar.name != "karyo_cstack") {
      // User explicitly provided an arena covering the stack range: always materialize it.
      stack_has_any_load_or_escape_ = true;
      stack_sentinel_observable_ = true;
      return;
    }
    is_default_cstack_ = true;

    const auto& opts = env_.opts();
    const ValueId sb = walk_.stack_base_val();
    const VA stk_lo = sar.base_va;
    const VA stk_hi = (UINT64_MAX - stk_lo < sar.size) ? UINT64_MAX : (stk_lo + sar.size);
    const VA sent_lo = opts.stack_top;
    const VA sent_hi = (UINT64_MAX - sent_lo < ptr_bytes_) ? UINT64_MAX : (sent_lo + ptr_bytes_);
    auto overlaps = [](VA a_lo, VA a_hi, VA b_lo, VA b_hi) -> bool { return a_lo < b_hi && a_hi > b_lo; };
    auto touches_stack = [&](VA va, uint32_t sz) -> bool {
      if (sz == 0) return false;
      const VA end = (UINT64_MAX - va < sz) ? UINT64_MAX : (va + sz);
      return overlaps(va, end, stk_lo, stk_hi);
    };
    auto touches_sentinel = [&](VA va, uint32_t sz) -> bool {
      if (sz == 0) return false;
      const VA end = (UINT64_MAX - va < sz) ? UINT64_MAX : (va + sz);
      return overlaps(va, end, sent_lo, sent_hi);
    };
    auto uses_sb = [&](ValueId v) -> bool { return sb != 0 && v != 0 && value_dag_contains_opcode(graph_, v, 0, sb); };
    auto check_sentinel_escape_val = [&](ValueId v, bool is_stk_flag) {
      const auto cv = graph_.constant_of(v);
      if (!is_stk_flag && !uses_sb(v) && (cv || !is_local_stack_expr(v, /*include_reloaded_ptrs=*/true))) {
        return;
      }
      if (!cv || *cv >= sent_lo) {
        stack_sentinel_observable_ = true;
      }
    };

    const auto& nodes = walk_.nodes();
    const uint32_t ret_off = env_.layout().ret_off();
    const uint32_t sp_off = env_.layout().sp_off();

    for (uint32_t nid : rpo_) {
      if (walk_.is_pending(nid)) continue;
      const WalkNode& n = nodes[nid];
      if (n.entry_meta.stack_addr_escaped || n.exit_stack_addr_escaped || n.entry_meta.sym_stack_ptr_spilled ||
          n.exit_sym_stack_ptr_spilled || !n.entry_meta.mem_stack_ptr.empty()) {
        any_stack_escaped_or_spilled_ = true;
        break;
      }
      if (n.call && n.call->escaped_stack_arg) {
        any_stack_escaped_or_spilled_ = true;
        break;
      }
      for (const EvalEffect& eff : n.effects) {
        if (eff.kind == EvalEffect::Kind::Store &&
            (eff.val_is_stack_ptr || uses_sb(eff.value) || is_local_stack_expr(eff.value))) {
          any_stack_escaped_or_spilled_ = true;
          break;
        }
        if (eff.kind == EvalEffect::Kind::AtomicRmw &&
            (eff.val_is_stack_ptr || uses_sb(eff.rhs) || is_local_stack_expr(eff.rhs))) {
          any_stack_escaped_or_spilled_ = true;
          break;
        }
        if (eff.kind == EvalEffect::Kind::AtomicCmpXchg &&
            (eff.val_is_stack_ptr || uses_sb(eff.desired) || is_local_stack_expr(eff.desired))) {
          any_stack_escaped_or_spilled_ = true;
          break;
        }
      }
      if (any_stack_escaped_or_spilled_) break;
    }

    auto dyn_addr_may_alias_local_stack = [&](ValueId addr_id, bool addr_is_stk) -> bool {
      if (addr_is_stk || uses_sb(addr_id) || is_stack_derived_value(graph_, walk_.stack_derived_values(), addr_id)) {
        return true;
      }
      if (addr_id == 0 || addr_id >= graph_.size()) return false;
      std::vector<ValueId> wl{addr_id};
      std::unordered_set<ValueId> vis{addr_id};
      size_t visited = 0;
      const auto& origins = walk_.unknown_origins();
      while (!wl.empty()) {
        const ValueId cur = wl.back();
        wl.pop_back();
        if (++visited > 256) return true;
        if (cur == 0 || cur >= graph_.size()) continue;
        const ValueGraph::Node& gn = graph_.node(cur);
        if (gn.kind == ValueGraph::Kind::Constant) {
          if (gn.bits == ptr_bits_ && gn.imm >= stk_lo && gn.imm < stk_hi) return true;
          continue;
        }
        if (gn.kind == ValueGraph::Kind::Unknown) {
          auto oit = origins.find(cur);
          if (oit == origins.end()) {
            if (any_stack_escaped_or_spilled_) return true;
            continue;
          }
          switch (oit->second.kind) {
            case UnknownOrigin::Kind::StackBase:
            case UnknownOrigin::Kind::CallerStackBase:
              return true;
            case UnknownOrigin::Kind::EntryArg:
            case UnknownOrigin::Kind::EntryReg:
            case UnknownOrigin::Kind::UnreadUnique:
            case UnknownOrigin::Kind::WayPhi:
            case UnknownOrigin::Kind::MergePhi:
              continue;
            case UnknownOrigin::Kind::CallResult:
            case UnknownOrigin::Kind::CallClobberReg:
            case UnknownOrigin::Kind::OpaqueInsnClobberReg:
            case UnknownOrigin::Kind::EffectResult:
            case UnknownOrigin::Kind::OpaqueReg:
              if (any_stack_escaped_or_spilled_) return true;
              continue;
          }
          continue;
        }
        if (gn.opcode == ValueGraph::kImageLoad) continue;
        if (gn.a != 0 && vis.insert(gn.a).second) wl.push_back(gn.a);
        if (gn.b != 0 && vis.insert(gn.b).second) wl.push_back(gn.b);
        if (gn.opcode == ValueGraph::kSelect && gn.imm != 0) {
          const ValueId cid = static_cast<ValueId>(gn.imm);
          if (vis.insert(cid).second) wl.push_back(cid);
        }
      }
      return false;
    };

    for (uint32_t nid : rpo_) {
      if (walk_.is_pending(nid)) continue;
      const WalkNode& n = nodes[nid];
      if (n.entry_meta.stack_addr_escaped || n.exit_stack_addr_escaped || n.entry_meta.sym_stack_ptr_spilled ||
          n.exit_sym_stack_ptr_spilled) {
        stack_has_any_load_or_escape_ = true;
      }
      if (n.entry_meta.sym_stack_ptr_spilled || n.exit_sym_stack_ptr_spilled) {
        stack_sentinel_observable_ = true;
      }
      for (const WalkMerge& m : n.merges) {
        if (m.is_stack_ptr) {
          stack_has_any_load_or_escape_ = true;
          stack_sentinel_observable_ = true;
        }
      }
      for (const WalkIncoming& inc : n.incoming) {
        if (inc.from_node != EvalWalk::kSyntheticEntryPred && !reachable_.contains(inc.from_node)) continue;
        for (size_t i = 0; i < inc.merge_values.size(); ++i) {
          const bool is_stk = (i < inc.merge_is_stack_ptr.size() && inc.merge_is_stack_ptr[i]);
          if (is_stk || uses_sb(inc.merge_values[i])) {
            stack_has_any_load_or_escape_ = true;
            check_sentinel_escape_val(inc.merge_values[i], is_stk);
          }
        }
      }
      for (const EvalEffect& eff : n.effects) {
        switch (eff.kind) {
          case EvalEffect::Kind::Load:
          case EvalEffect::Kind::AtomicRmw:
          case EvalEffect::Kind::AtomicCmpXchg: {
            auto va = graph_.constant_of(eff.addr);
            if (!va) {
              stack_has_any_load_or_escape_ = true;
              stack_sentinel_observable_ = true;
              if (dyn_addr_may_alias_local_stack(eff.addr, eff.addr_is_stack_ptr)) {
                has_dyn_stack_read_ = true;
              }
            } else {
              if (touches_stack(*va, eff.size)) {
                stack_has_any_load_or_escape_ = true;
                const VA end = (UINT64_MAX - *va < eff.size) ? UINT64_MAX : (*va + eff.size);
                concrete_stack_reads_.emplace_back(*va, end);
              }
              if (touches_sentinel(*va, eff.size)) {
                stack_sentinel_observable_ = true;
              }
            }
            if (eff.addr_is_stack_ptr || eff.val_is_stack_ptr || uses_sb(eff.addr) || uses_sb(eff.rhs) ||
                uses_sb(eff.expected) || uses_sb(eff.desired)) {
              stack_has_any_load_or_escape_ = true;
            }
            if (eff.kind == EvalEffect::Kind::AtomicRmw) {
              check_sentinel_escape_val(eff.rhs, eff.val_is_stack_ptr);
            } else if (eff.kind == EvalEffect::Kind::AtomicCmpXchg) {
              check_sentinel_escape_val(eff.expected, false);
              check_sentinel_escape_val(eff.desired, eff.val_is_stack_ptr);
            }
            break;
          }
          case EvalEffect::Kind::Store: {
            auto va = graph_.constant_of(eff.addr);
            if (!va || eff.val_is_stack_ptr || uses_sb(eff.addr) || uses_sb(eff.value)) {
              stack_has_any_load_or_escape_ = true;
            }
            check_sentinel_escape_val(eff.value, eff.val_is_stack_ptr);
            break;
          }
          case EvalEffect::Kind::SysInsn:
          case EvalEffect::Kind::OpaqueUserop: {
            if (any_stack_escaped_or_spilled_) {
              has_dyn_stack_read_ = true;
              stack_sentinel_observable_ = true;
            }
            if (uses_sb(eff.value) || uses_sb(eff.rhs)) {
              stack_has_any_load_or_escape_ = true;
              stack_sentinel_observable_ = true;
            }
            for (ValueId a : eff.args) {
              if (uses_sb(a)) {
                stack_has_any_load_or_escape_ = true;
                stack_sentinel_observable_ = true;
              }
            }
            break;
          }
          default: {
            if (uses_sb(eff.value) || uses_sb(eff.rhs)) {
              stack_has_any_load_or_escape_ = true;
              stack_sentinel_observable_ = true;
            }
            for (ValueId a : eff.args) {
              if (uses_sb(a)) {
                stack_has_any_load_or_escape_ = true;
                stack_sentinel_observable_ = true;
              }
            }
            break;
          }
        }
      }
      if (n.call) {
        const WalkCall& wc = *n.call;
        if (wc.escaped_stack_arg || uses_sb(wc.target_val)) {
          stack_has_any_load_or_escape_ = true;
        }
        if (uses_sb(wc.target_val)) {
          stack_sentinel_observable_ = true;
        }
        for (size_t a = 0; a < wc.arguments.size(); ++a) {
          const bool arg_stk = (a < wc.arg_is_stack_ptr.size() && wc.arg_is_stack_ptr[a]);
          if (arg_stk || uses_sb(wc.arguments[a])) {
            stack_has_any_load_or_escape_ = true;
            check_sentinel_escape_val(wc.arguments[a], arg_stk);
          } else if (!graph_.constant_of(wc.arguments[a]) &&
                     is_local_stack_expr(wc.arguments[a], /*include_reloaded_ptrs=*/true)) {
            stack_has_any_load_or_escape_ = true;
            stack_sentinel_observable_ = true;
          }
        }
        for (const auto& [lo, hi] : wc.clobber_ranges) {
          if (overlaps(lo, hi, stk_lo, stk_hi)) {
            stack_has_any_load_or_escape_ = true;
          }
          if (overlaps(lo, hi, sent_lo, sent_hi)) {
            stack_sentinel_observable_ = true;
          }
        }
      }
      if (n.term.return_is_stack_ptr || uses_sb(n.term.return_value) || uses_sb(n.term.cond) ||
          uses_sb(n.term.switch_val) || uses_sb(n.term.fastfail_code)) {
        stack_has_any_load_or_escape_ = true;
      }
      check_sentinel_escape_val(n.term.return_value, n.term.return_is_stack_ptr);
      if (uses_sb(n.term.cond) || uses_sb(n.term.switch_val) || uses_sb(n.term.fastfail_code)) {
        stack_sentinel_observable_ = true;
      }
      if (n.term.open_site) {
        stack_sentinel_observable_ = true;
        const WalkOpenIndirect& os = *n.term.open_site;
        if (uses_sb(os.target_val) || uses_sb(os.ret_reg_val) || uses_sb(os.rsp_val) ||
            os.meta_snapshot.stack_addr_escaped || os.meta_snapshot.sym_stack_ptr_spilled ||
            os.meta_snapshot.reg_stack_ptr.contains(ret_off) || os.meta_snapshot.reg_stack_ptr.contains(sp_off)) {
          stack_has_any_load_or_escape_ = true;
        }
        if (attach_site_bundles_) {
          for (const auto& [coff, vid] : os.sym_gpr_vals) {
            if (uses_sb(vid) || os.meta_snapshot.reg_stack_ptr.contains(coff)) {
              stack_has_any_load_or_escape_ = true;
            }
          }
        }
      }
    }
  }

  void setup_module_and_entry() {
    lm_ = std::make_unique<LiftedModule>(arch_, func_name_, env_.opts().entry_va);
    lm_->set_image_bounds(env_.image_lo(), env_.image_hi());
    ctx_ = &lm_->context();
    mod_ = &lm_->module();
    va_md_kind_ = ctx_->getMDKindID(intrinsics::kMdVa);
    iptr_ty_ = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    i8_ty_ = llvm::Type::getInt8Ty(*ctx_);

    const auto& opts = env_.opts();
    fn_ = create_entry_function(*mod_, func_name_, env_.entry_abi_layout());

    entry_bb_ = llvm::BasicBlock::Create(*ctx_, "entry", fn_);
    bb_dom_depth_[entry_bb_] = 0;
    llvm::IRBuilder<> eb(entry_bb_);

    const auto& arenas = env_.arenas();
    const int sidx = env_.stack_alloca_idx();
    arena_allocas_.assign(arenas.size(), nullptr);
    for (size_t i = 0; i < arenas.size(); ++i) {
      if (arenas[i].size == 0) continue;
      if (static_cast<int>(i) == sidx && !stack_has_any_load_or_escape_) continue;

      auto* aty = llvm::ArrayType::get(i8_ty_, arenas[i].size);
      const std::string aname =
          arenas[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(arenas[i].name);
      auto* ai = eb.CreateAlloca(aty, nullptr, aname);
      ai->setAlignment(llvm::Align(16));
      arena_allocas_[i] = ai;

      if (static_cast<int>(i) == sidx) {
        eb.CreateMemSet(ai, eb.getInt8(0), arenas[i].size, llvm::Align(16));
        if (stack_sentinel_observable_ && opts.fresh_stack && opts.stack_top >= arenas[i].base_va &&
            (opts.stack_top - arenas[i].base_va) + ptr_bytes_ <= arenas[i].size) {
          auto* sgep = eb.CreateInBoundsGEP(i8_ty_, ai, eb.getInt64(opts.stack_top - arenas[i].base_va));
          eb.CreateAlignedStore(llvm::ConstantInt::get(iptr_ty_, opts.sentinel_va), sgep, llvm::Align(1));
        }
      } else {
        const VA a_lo = arenas[i].base_va;
        const uint64_t sz = arenas[i].size;
        uint64_t off = 0;
        while (off < sz) {
          MemoryMutability mut = MemoryMutability::Mutable;
          auto mb = env_.overlay().read_byte(a_lo + off, &mut);
          const bool is_unk =
              mb.has_value() && (mut == MemoryMutability::Volatile ||
                                 (mut == MemoryMutability::Mutable && opts.memory.writable_image_unknown));
          if (is_unk) {
            uint64_t run_end = off + 1;
            while (run_end < sz) {
              MemoryMutability rmut = MemoryMutability::Mutable;
              auto rmb = env_.overlay().read_byte(a_lo + run_end, &rmut);
              if (!(rmb.has_value() && (rmut == MemoryMutability::Volatile ||
                                        (rmut == MemoryMutability::Mutable && opts.memory.writable_image_unknown)))) {
                break;
              }
              ++run_end;
            }
            const uint64_t len = run_end - off;
            auto* dst_gep = eb.CreateInBoundsGEP(i8_ty_, ai, eb.getInt64(off));
            auto* src_ptr = eb.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty_, a_lo + off),
                                              llvm::PointerType::get(*ctx_, kTargetAS));
            eb.CreateMemCpy(dst_gep, llvm::Align(1), src_ptr, llvm::Align(1), len);
            off = run_end;
          } else {
            uint64_t run_end = off + 1;
            while (run_end < sz) {
              MemoryMutability rmut = MemoryMutability::Mutable;
              auto rmb = env_.overlay().read_byte(a_lo + run_end, &rmut);
              if (rmb.has_value() && (rmut == MemoryMutability::Volatile ||
                                      (rmut == MemoryMutability::Mutable && opts.memory.writable_image_unknown))) {
                break;
              }
              ++run_end;
            }
            const uint64_t len = run_end - off;
            auto* span_gep = eb.CreateInBoundsGEP(i8_ty_, ai, eb.getInt64(off));
            eb.CreateMemSet(span_gep, eb.getInt8(0), len, llvm::Align(1));
            for (uint64_t pos = off; pos < run_end; ++pos) {
              MemoryMutability bmut = MemoryMutability::Mutable;
              if (auto b = env_.overlay().read_byte(a_lo + pos, &bmut); b && *b != 0) {
                auto* bgep = eb.CreateInBoundsGEP(i8_ty_, ai, eb.getInt64(pos));
                eb.CreateStore(eb.getInt8(*b), bgep);
              }
            }
            off = run_end;
          }
        }
      }
    }

    // Pre-bind `EntryArg` unknowns directly to LLVM `Argument`s (bitcasting FP/vector args to int).
    const auto& eparams = env_.entry_abi_layout().params;
    for (const auto& [vid, orig] : walk_.unknown_origins()) {
      if (orig.kind == UnknownOrigin::Kind::EntryArg && orig.index < fn_->arg_size()) {
        const AbiValKind pk = (orig.index < eparams.size()) ? eparams[orig.index].kind : AbiValKind::Gpr;
        global_emitted_[vid] = emit_entry_arg_as_int(eb, fn_->getArg(orig.index), arch_, pk, graph_.bits(vid));
      }
    }
  }

  llvm::Value* get_stack_base_int() {
    if (stack_base_int_) return stack_base_int_;
    const int sidx = env_.stack_alloca_idx();
    if (sidx < 0 || static_cast<size_t>(sidx) >= arena_allocas_.size() || !arena_allocas_[sidx]) {
      return nullptr;
    }
    llvm::AllocaInst* stk = arena_allocas_[sidx];
    auto ins_it = stk->getIterator();
    ++ins_it;
    llvm::IRBuilder<> eb(stk->getParent(), ins_it);
    stack_base_int_ = eb.CreatePtrToInt(stk, iptr_ty_, "karyo_cstack_base");
    return stack_base_int_;
  }

  llvm::Value* get_entry_aora_base() {
    if (aora_base_) return aora_base_;
    auto* term = llvm_compat::get_terminator_or_null(entry_bb_);
    llvm::IRBuilder<> eb(entry_bb_, term ? term->getIterator() : entry_bb_->end());
    auto* ptr0_ty = llvm::PointerType::get(*ctx_, 0);
    llvm::Function* aora_fn =
        llvm_compat::get_or_insert_intrinsic(mod_, llvm::Intrinsic::addressofreturnaddress, {ptr0_ty});
    aora_base_ = eb.CreateCall(aora_fn, {});
    return aora_base_;
  }

  llvm::Value* get_caller_stack_base_int() {
    if (caller_stack_base_int_) return caller_stack_base_int_;
    llvm::Value* aora = get_entry_aora_base();
    auto ins_it = llvm::cast<llvm::Instruction>(aora)->getIterator();
    ++ins_it;
    llvm::IRBuilder<> eb(entry_bb_, ins_it);
    caller_stack_base_int_ = eb.CreatePtrToInt(aora, iptr_ty_, "karyo_caller_stack_base");
    return caller_stack_base_int_;
  }

  llvm::Value* emit_stack_va_ir(VA stack_va, unsigned bits, llvm::IRBuilder<>& ir) {
    auto* dst_ty = llvm::Type::getIntNTy(*ctx_, bits);
    if (env_.is_caller_stack_va(stack_va, 1)) {
      llvm::Value* base_int = get_caller_stack_base_int();
      const uint64_t rel = stack_va - env_.opts().stack_top;
      llvm::Value* v = (rel == 0) ? base_int : ir.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty_, rel));
      return (v->getType() == dst_ty) ? v : ir.CreateZExtOrTrunc(v, dst_ty);
    }
    llvm::Value* base_int = get_stack_base_int();
    const int sidx = env_.stack_alloca_idx();
    if (!base_int || sidx < 0) {
      return llvm::ConstantInt::get(dst_ty, stack_va);
    }
    const auto& stk_ar = env_.arenas()[static_cast<size_t>(sidx)];
    const uint64_t rel = stack_va - stk_ar.base_va;
    const bool in_bounds_nuw = (stack_va >= stk_ar.base_va) && (rel < stk_ar.size);
    llvm::Value* v = (rel == 0)
                         ? base_int
                         : ir.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty_, rel), "", /*HasNUW=*/in_bounds_nuw);
    return (v->getType() == dst_ty) ? v : ir.CreateZExtOrTrunc(v, dst_ty);
  }

  llvm::Value* get_or_emit_entry_reg(uint32_t idx, unsigned bits) {
    auto it = entry_reg_cache_.find(idx);
    llvm::Value* base = nullptr;
    if (it != entry_reg_cache_.end()) {
      base = it->second;
    } else {
      auto* term = llvm_compat::get_terminator_or_null(entry_bb_);
      llvm::IRBuilder<> eb(entry_bb_, term ? term->getIterator() : entry_bb_->end());
      auto er_fn = intrinsics::get_or_insert_entry_reg(*mod_, ptr_bits_);
      base = eb.CreateCall(er_fn, {eb.getInt32(idx)});
      entry_reg_cache_.emplace(idx, base);
    }
    if (base->getType()->getIntegerBitWidth() == bits) return base;
    auto* term = llvm_compat::get_terminator_or_null(entry_bb_);
    llvm::IRBuilder<> eb(entry_bb_, term ? term->getIterator() : entry_bb_->end());
    return coerce_pcode_int(eb, base, bits);
  }

  void precreate_blocks_and_phis() {
    const auto& nodes = walk_.nodes();
    if (rpo_.empty()) {
      llvm::IRBuilder<> eb(entry_bb_);
      auto ufn = intrinsics::get_or_insert_unexplored(*mod_, ptr_bits_);
      auto* uc = eb.CreateCall(ufn, {llvm::ConstantInt::get(iptr_ty_, env_.opts().entry_va)});
      uc->setDoesNotReturn();
      eb.CreateUnreachable();
      return;
    }

    for (uint32_t nid : rpo_) {
      const WalkNode& n = nodes[nid];
      std::string bname;
      if (n.key.is_block_entry()) {
        bname = "bb_" + format_hex_va(n.addr);
        if (n.key.base.vpc != 0) bname += "_v" + format_hex_va(n.key.base.vpc);
        if (n.key.base.split_id != 0) bname += "_s" + std::to_string(n.key.base.split_id);
      } else {
        bname = "mid_" + format_hex_va(n.addr) + "_" + std::to_string(nid);
      }
      llvm::BasicBlock* bb = llvm::BasicBlock::Create(*ctx_, bname, fn_);
      node_entry_bb_[nid] = bb;
      bb_dom_depth_[bb] = static_cast<uint64_t>(node_dom_depth_.at(nid)) << 24;
      node_id_to_bname_[nid] = bb->getName().str();

      if (walk_.is_pending(nid) || (!n.evaluated && n.term.kind == WalkTerminator::Kind::Unexplored)) continue;
      llvm::IRBuilder<> pb(bb);
      for (const WalkMerge& m : n.merges) {
        const unsigned mbits = graph_.bits(m.phi_value);
        auto* phi = pb.CreatePHI(llvm::Type::getIntNTy(*ctx_, mbits), static_cast<unsigned>(n.incoming.size()), "mphi");
        global_emitted_[m.phi_value] = phi;
        node_merge_phis_[nid].push_back(phi);
      }
    }

    // Wire `entry` -> entry node.
    const uint32_t entry_nid = walk_.entry_node_id();
    llvm::IRBuilder<> eb(entry_bb_);
    eb.CreateBr(node_entry_bb_[entry_nid]);
    lifted_edges_.push_back(LiftedEdge{EvalWalk::kSyntheticEntryPred, 0, false, entry_nid, entry_bb_});
  }

  llvm::PHINode* get_or_create_way_phi(uint32_t nid, ValueId way_vid) {
    if (auto it = global_emitted_.find(way_vid); it != global_emitted_.end()) {
      return llvm::cast<llvm::PHINode>(it->second);
    }
    llvm::BasicBlock* bb = node_entry_bb_.at(nid);
    llvm::IRBuilder<> pb(bb, bb->begin());
    auto* wphi = pb.CreatePHI(i8_ty_, static_cast<unsigned>(walk_.nodes()[nid].incoming.size()), "way");
    global_emitted_[way_vid] = wphi;
    node_way_phi_[nid] = wphi;
    return wphi;
  }

  llvm::Value* resolve_unknown(ValueId id) {
    if (auto it = global_emitted_.find(id); it != global_emitted_.end()) {
      return it->second;
    }
    auto oit = walk_.unknown_origins().find(id);
    if (oit == walk_.unknown_origins().end()) {
      throw std::runtime_error("eval_lift: missing UnknownOrigin for ValueId " + std::to_string(id));
    }
    const UnknownOrigin& orig = oit->second;
    const unsigned vbits = graph_.bits(id);

    switch (orig.kind) {
      case UnknownOrigin::Kind::EntryArg: {
        if (orig.index < fn_->arg_size()) {
          const auto& eparams = env_.entry_abi_layout().params;
          const AbiValKind pk = (orig.index < eparams.size()) ? eparams[orig.index].kind : AbiValKind::Gpr;
          llvm::IRBuilder<> eb(entry_bb_, entry_bb_->getTerminator()->getIterator());
          llvm::Value* v = emit_entry_arg_as_int(eb, fn_->getArg(orig.index), arch_, pk, vbits);
          global_emitted_[id] = v;
          return v;
        }
        throw std::runtime_error("eval_lift: EntryArg index out of range (" + std::to_string(orig.index) + ")");
      }
      case UnknownOrigin::Kind::EntryReg: {
        llvm::Value* v = get_or_emit_entry_reg(orig.index, vbits);
        global_emitted_[id] = v;
        return v;
      }
      case UnknownOrigin::Kind::StackBase: {
        llvm::Value* sb = get_stack_base_int();
        if (!sb) {
          throw std::runtime_error("eval_lift: StackBase referenced without materialized stack arena");
        }
        if (sb->getType()->getIntegerBitWidth() != vbits) {
          llvm::IRBuilder<> eb(entry_bb_, entry_bb_->getTerminator()->getIterator());
          sb = coerce_pcode_int(eb, sb, vbits);
        }
        global_emitted_[id] = sb;
        return sb;
      }
      case UnknownOrigin::Kind::CallerStackBase: {
        llvm::Value* csb = get_caller_stack_base_int();
        if (csb->getType()->getIntegerBitWidth() != vbits) {
          llvm::IRBuilder<> eb(entry_bb_, entry_bb_->getTerminator()->getIterator());
          csb = coerce_pcode_int(eb, csb, vbits);
        }
        global_emitted_[id] = csb;
        return csb;
      }
      case UnknownOrigin::Kind::WayPhi: {
        if (!node_entry_bb_.contains(orig.node_id)) {
          throw std::runtime_error("eval_lift: WayPhi references unreachable node " + std::to_string(orig.node_id));
        }
        return get_or_create_way_phi(orig.node_id, id);
      }
      case UnknownOrigin::Kind::UnreadUnique:
      case UnknownOrigin::Kind::OpaqueReg: {
        auto bit = node_entry_bb_.find(orig.node_id);
        llvm::BasicBlock* host_bb = (bit != node_entry_bb_.end()) ? bit->second : entry_bb_;
        llvm::IRBuilder<> cb(host_bb, host_bb->getFirstInsertionPt());
        auto cfn = intrinsics::get_or_insert_clobber_reg(*mod_, vbits);
        llvm::Value* cv =
            cb.CreateCall(cfn, {cb.getInt32(static_cast<uint32_t>(orig.offset)), cb.getInt64(orig.clobber_site)});
        global_emitted_[id] = cv;
        return cv;
      }
      case UnknownOrigin::Kind::MergePhi:
      case UnknownOrigin::Kind::EffectResult:
      case UnknownOrigin::Kind::CallResult:
      case UnknownOrigin::Kind::CallClobberReg:
      case UnknownOrigin::Kind::OpaqueInsnClobberReg:
        throw std::runtime_error("eval_lift: unbound SSA Unknown ValueId " + std::to_string(id) +
                                 " (kind=" + std::to_string(static_cast<unsigned>(orig.kind)) +
                                 ", node=" + std::to_string(orig.node_id) + ")");
    }
    throw std::runtime_error("eval_lift: invalid UnknownOrigin kind");
  }

  // Emits `id`, sharing pure speculatable `Op` nodes globally at their deepest operand-defining
  // dominator block (valid because all valid uses of a `ValueGraph` op are dominated by every leaf
  // `Unknown`, whose defining blocks form a chain in the dominator tree). Non-speculatable ops and
  // ops depending on them stay in `local_cache` at `ir`.
  llvm::Value* emit_value(ValueId id, llvm::IRBuilder<>& ir, std::unordered_map<ValueId, llvm::Value*>& local_cache,
                          bool materialize_if_const_stack = false, bool* out_speculatable = nullptr) {
    auto set_spec = [&](bool s) {
      if (out_speculatable) *out_speculatable = s;
    };
    if (id == 0) {
      set_spec(true);
      return llvm::ConstantInt::get(iptr_ty_, 0);
    }
    const ValueGraph::Node& n = graph_.node(id);
    if (n.kind == ValueGraph::Kind::Constant) {
      if (materialize_if_const_stack && env_.opts().fresh_stack && n.bits == ptr_bits_ &&
          env_.is_stack_frame_va(n.imm)) {
        set_spec(false);
        return emit_stack_va_ir(n.imm, n.bits, ir);
      }
      set_spec(true);
      return llvm::ConstantInt::get(llvm::Type::getIntNTy(*ctx_, n.bits), n.imm);
    }
    if (n.kind == ValueGraph::Kind::Unknown) {
      set_spec(true);
      return resolve_unknown(id);
    }
    if (auto git = global_emitted_.find(id); git != global_emitted_.end()) {
      set_spec(true);
      return git->second;
    }
    if (auto lit = local_cache.find(id); lit != local_cache.end()) {
      set_spec(false);
      return lit->second;
    }

    const bool op_spec = (n.opcode == ValueGraph::kSelect) || is_speculatable_pure_pcode_op(n.opcode);
    bool all_children_spec = op_spec;
    llvm::BasicBlock* place_bb = entry_bb_;
    uint64_t place_depth = 0;
    auto update_place = [&](llvm::Value* v) {
      if (!all_children_spec) return;
      auto* inst = llvm::dyn_cast_or_null<llvm::Instruction>(v);
      if (!inst) return;
      llvm::BasicBlock* dbb = inst->getParent();
      auto dit = bb_dom_depth_.find(dbb);
      if (dit == bb_dom_depth_.end()) {
        all_children_spec = false;
        return;
      }
      if (dit->second > place_depth) {
        place_depth = dit->second;
        place_bb = dbb;
      }
    };

    llvm::Value* res = nullptr;
    if (n.opcode == ValueGraph::kSelect) {
      const ValueId cond_id = static_cast<ValueId>(n.imm);
      bool cs = false, ts = false, fs = false;
      llvm::Value* cv = emit_value(cond_id, ir, local_cache, false, &cs);
      llvm::Value* tv_raw = emit_value(n.a, ir, local_cache, false, &ts);
      llvm::Value* fv_raw = emit_value(n.b, ir, local_cache, false, &fs);
      all_children_spec = all_children_spec && cs && ts && fs;
      update_place(cv);
      update_place(tv_raw);
      update_place(fv_raw);

      auto emit_select = [&](llvm::IRBuilder<>& b) -> llvm::Value* {
        llvm::Value* i1_c = b.CreateICmpNE(cv, llvm::ConstantInt::get(cv->getType(), 0));
        llvm::Value* tv = coerce_pcode_int(b, tv_raw, n.bits);
        llvm::Value* fv = coerce_pcode_int(b, fv_raw, n.bits);
        return b.CreateSelect(i1_c, tv, fv);
      };
      if (all_children_spec && place_bb != ir.GetInsertBlock()) {
        llvm::IRBuilder<> pb(place_bb);
        if (llvm::Instruction* term = llvm_compat::get_terminator_or_null(place_bb)) pb.SetInsertPoint(term);
        res = emit_select(pb);
      } else {
        res = emit_select(ir);
      }
    } else if (n.opcode == ValueGraph::kImageLoad) {
      all_children_spec = false;
      llvm::Value* av = coerce_pcode_int(ir, emit_value(n.a, ir, local_cache), ptr_bits_);
      llvm::Value* ptr = ir.CreateIntToPtr(av, llvm::PointerType::get(*ctx_, kTargetAS));
      res = ir.CreateAlignedLoad(llvm::Type::getIntNTy(*ctx_, n.bits), ptr, llvm::Align(1));
    } else {
      llvm::SmallVector<llvm::Value*, 2> inps;
      if (n.a != 0) {
        bool s = false;
        llvm::Value* va = emit_value(n.a, ir, local_cache, false, &s);
        all_children_spec = all_children_spec && s;
        update_place(va);
        inps.push_back(va);
      }
      if (n.b != 0) {
        bool s = false;
        llvm::Value* vb = emit_value(n.b, ir, local_cache, false, &s);
        all_children_spec = all_children_spec && s;
        update_place(vb);
        inps.push_back(vb);
      }
      const uint32_t out_bytes = std::max<uint32_t>(1u, (n.bits + 7u) / 8u);
      auto emit_op = [&](llvm::IRBuilder<>& b) -> llvm::Value* {
        llvm::BasicBlock* before_bb = b.GetInsertBlock();
        llvm::SmallVector<llvm::BasicBlock*, 4> created;
        llvm::Value* r = lower_pure_pcode_op(b, *mod_, n.opcode, inps, out_bytes, n.imm, &created);
        if (!r) {
          std::ostringstream oss;
          oss << "eval_lift: lower_pure_pcode_op failed for opcode " << SleighEngine::opcode_name(n.opcode) << " ("
              << n.opcode << "), bits=" << n.bits;
          throw std::runtime_error(oss.str());
        }
        for (llvm::BasicBlock* cbb : created) {
          register_sub_bb(cbb, before_bb);
        }
        if (llvm::BasicBlock* after_bb = b.GetInsertBlock(); after_bb != before_bb) {
          register_sub_bb(after_bb, before_bb);
        }
        if (r->getType()->getIntegerBitWidth() != n.bits) {
          r = coerce_pcode_int(b, r, n.bits);
        }
        if (n.opcode == ghidra::CPUI_INT_ADD && n.bits == ptr_bits_ && inps.size() == 2 && stack_base_int_ != nullptr) {
          const int sidx = env_.stack_alloca_idx();
          if (sidx >= 0 && static_cast<size_t>(sidx) < env_.arenas().size()) {
            const uint64_t stk_sz = env_.arenas()[static_cast<size_t>(sidx)].size;
            auto is_inbounds_stk_add = [&](llvm::Value* base_v, llvm::Value* off_v) {
              if (base_v != stack_base_int_) return false;
              auto* ci = llvm::dyn_cast<llvm::ConstantInt>(off_v);
              return ci && ci->getValue().getActiveBits() <= 64 && ci->getZExtValue() < stk_sz;
            };
            if (is_inbounds_stk_add(inps[0], inps[1]) || is_inbounds_stk_add(inps[1], inps[0])) {
              if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(r); bo && bo->getOpcode() == llvm::Instruction::Add) {
                bo->setHasNoUnsignedWrap(true);
              }
            }
          }
        }
        return r;
      };
      if (all_children_spec && place_bb != ir.GetInsertBlock()) {
        llvm::IRBuilder<> pb(place_bb);
        if (llvm::Instruction* term = llvm_compat::get_terminator_or_null(place_bb)) pb.SetInsertPoint(term);
        res = emit_op(pb);
      } else {
        res = emit_op(ir);
      }
    }

    if (all_children_spec) {
      global_emitted_.emplace(id, res);
      set_spec(true);
    } else {
      local_cache.emplace(id, res);
      set_spec(false);
    }
    return res;
  }

  llvm::Value* emit_mem_ptr(ValueId addr_id, uint32_t sz, llvm::IRBuilder<>& ir,
                            std::unordered_map<ValueId, llvm::Value*>& local_cache, bool* out_is_elided_stack_store) {
    if (out_is_elided_stack_store) *out_is_elided_stack_store = false;
    std::optional<VA> cva = graph_.constant_of(addr_id);
    if (!cva && walk_.stack_base_val() != 0 && env_.opts().fresh_stack) {
      cva = try_extract_stack_frame_va(graph_, addr_id, walk_.stack_base_val(), walk_.caller_stack_base_val(), env_);
    }
    if (cva) {
      const VA va = *cva;
      const VA teb = env_.opts().teb_base;
      if (teb != 0 && va >= teb && (va - teb) <= 0x2000ULL && sz <= 0x2000ULL - (va - teb)) {
        const unsigned seg_as = (arch_ == Arch::X86_64) ? kX64GsAS : kX86FsAS;
        return ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty_, va - teb), llvm::PointerType::get(*ctx_, seg_as));
      }
      if (env_.is_caller_stack_va(va, sz)) {
        return emit_caller_stack_slot_ptr(ir, *mod_, arch_, va - env_.opts().stack_top, get_entry_aora_base());
      }
      const int aidx = env_.find_arena_index(va, sz);
      if (aidx >= 0) {
        if (aidx == env_.stack_alloca_idx() && !stack_has_any_load_or_escape_) {
          if (out_is_elided_stack_store) *out_is_elided_stack_store = true;
          return nullptr;
        }
        if (arena_allocas_[static_cast<size_t>(aidx)]) {
          const uint64_t off = va - env_.arenas()[static_cast<size_t>(aidx)].base_va;
          return ir.CreateInBoundsGEP(i8_ty_, arena_allocas_[static_cast<size_t>(aidx)], ir.getInt64(off));
        }
      }
      return ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty_, va), llvm::PointerType::get(*ctx_, kTargetAS));
    }
    llvm::Value* av = coerce_pcode_int(ir, emit_value(addr_id, ir, local_cache), ptr_bits_);
    return ir.CreateIntToPtr(av, llvm::PointerType::get(*ctx_, kTargetAS));
  }

  llvm::Align proven_atomic_align(ValueId addr_id, llvm::Value* ptr, uint32_t sz) const {
    const uint64_t nat = (sz >= 16) ? 16ULL : (sz >= 8) ? 8ULL : (sz >= 4) ? 4ULL : (sz >= 2) ? 2ULL : 1ULL;
    if (nat <= 1 || !ptr) return llvm::Align(1);
    auto low_pow2 = [&](uint64_t v) -> uint64_t { return (v == 0) ? nat : (v & (~v + 1ULL)); };
    if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr)) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(gep->getPointerOperand())) {
        const llvm::DataLayout& dl = mod_->getDataLayout();
        llvm::APInt off(dl.getIndexSizeInBits(ai->getType()->getPointerAddressSpace()), 0);
        if (gep->accumulateConstantOffset(dl, off)) {
          const uint64_t off_a = low_pow2(off.getZExtValue());
          return llvm::Align(std::min<uint64_t>({nat, ai->getAlign().value(), off_a}));
        }
      }
    }
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(ptr)) {
      return llvm::Align(std::min<uint64_t>(nat, ai->getAlign().value()));
    }
    // Only derive alignment from target VAs / `inttoptr` when `ptr` actually resides in target
    // `addrspace(1)`; `addrspace(0)` caller-stack (`@llvm.addressofreturnaddress`) and segment
    // pointers must never inherit alignment from synthetic target VAs.
    if (ptr->getType()->getPointerAddressSpace() != kTargetAS) {
      return llvm::Align(1);
    }
    if (auto cva = graph_.constant_of(addr_id); cva && *cva != 0) {
      return llvm::Align(std::min<uint64_t>(nat, low_pow2(*cva)));
    }
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
      const unsigned tz = llvm::computeKnownBits(itp->getOperand(0), mod_->getDataLayout()).countMinTrailingZeros();
      const uint64_t kb_a = uint64_t{1} << std::min<unsigned>(tz, 4u);
      return llvm::Align(std::min<uint64_t>(nat, kb_a));
    }
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && !ci->isZero()) {
        return llvm::Align(std::min<uint64_t>(nat, low_pow2(ci->getZExtValue())));
      }
    }
    return llvm::Align(1);
  }

  void stamp_va_if_needed(llvm::BasicBlock* bb, VA va) {
    if (!bb || va == 0) return;
    for (llvm::Instruction& I : *bb) {
      if (llvm::isa<llvm::PHINode>(&I)) continue;
      if (!I.getMetadata(va_md_kind_)) {
        I.setMetadata(va_md_kind_, llvm::MDNode::get(*ctx_, llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                                                                llvm::Type::getInt64Ty(*ctx_), va))));
      }
      return;
    }
  }

  void emit_open_jump_indirect(const WalkOpenIndirect& site, llvm::BasicBlock* bb, llvm::IRBuilder<>& ir,
                               std::unordered_map<ValueId, llvm::Value*>& local_cache) {
    llvm::Value* tgt_v = coerce_pcode_int(ir, emit_value(site.target_val, ir, local_cache), ptr_bits_);
    const std::string bname = bb->getName().str();
    site_id_to_bname_[site.site_id] = bname;
    site_id_to_ssa_[site.site_id] = format_ssa_operand(tgt_v);
    site_id_to_preview_[site.site_id] = format_expr_preview(tgt_v);

    auto jfn = intrinsics::get_or_insert_jump_indirect(*mod_, ptr_bits_);
    llvm::Value* args[3] = {tgt_v, llvm::ConstantInt::get(iptr_ty_, site.insn_va), ir.getInt64(site.site_id)};
    llvm::CallInst* call = nullptr;
    if (attach_site_bundles_) {
      const uint32_t ret_off = env_.layout().ret_off();
      const uint32_t sp_off = env_.layout().sp_off();
      const AbiValKind entry_ret_kind = env_.entry_abi_layout().ret.kind;
      const bool ret_is_stk = (entry_ret_kind == AbiValKind::Gpr) && site.meta_snapshot.reg_stack_ptr.contains(ret_off);
      const bool sp_is_stk = site.meta_snapshot.reg_stack_ptr.contains(sp_off);
      llvm::Value* rsp_v = coerce_pcode_int(ir, emit_value(site.rsp_val, ir, local_cache, sp_is_stk), ptr_bits_);
      llvm::SmallVector<llvm::OperandBundleDef, 3> bundles;
      if (entry_ret_kind != AbiValKind::Void) {
        llvm::Value* ret_v = coerce_int_for_abi_ret(ir, emit_value(site.ret_reg_val, ir, local_cache, ret_is_stk),
                                                    arch_, entry_ret_kind);
        bundles.emplace_back(std::string(intrinsics::kBundleSiteRet), ret_v);
      }
      bundles.emplace_back(std::string(intrinsics::kBundleSiteRsp), rsp_v);
      if (!site.sym_gpr_vals.empty()) {
        std::vector<llvm::Value*> reg_bundle_args;
        reg_bundle_args.reserve(site.sym_gpr_vals.size() * 2);
        for (const auto& [coff, vid] : site.sym_gpr_vals) {
          const bool is_stk = site.meta_snapshot.reg_stack_ptr.contains(coff);
          reg_bundle_args.push_back(ir.getInt32(coff));
          reg_bundle_args.push_back(coerce_pcode_int(ir, emit_value(vid, ir, local_cache, is_stk), ptr_bits_));
        }
        bundles.emplace_back(std::string(intrinsics::kBundleSiteRegs), reg_bundle_args);
      }
      append_site_mem_bundle(env_, site, mem_bundle_plan_, arena_allocas_, ir, bundles);
      call = ir.CreateCall(jfn, args, bundles);
    } else {
      call = ir.CreateCall(jfn, args);
    }
    call->setMetadata(intrinsics::kMdSite, llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, bname)));
    emit_trap_intrinsic(ir, *mod_);
  }

  bool post_push_escape_may_observe(uint32_t src_nid, size_t eff_idx, VA slo, VA shi) const {
    const int sidx = env_.stack_alloca_idx();
    if (sidx < 0) return true;
    const ValueId sb = walk_.stack_base_val();
    auto uses_sb = [&](ValueId v) -> bool { return sb != 0 && v != 0 && value_dag_contains_opcode(graph_, v, 0, sb); };
    auto val_may_observe = [&](ValueId v, bool is_stk_flag) -> bool {
      if (auto cv = graph_.constant_of(v)) {
        return env_.find_arena_index(*cv, 1) == sidx && *cv < shi;
      }
      return is_stk_flag || uses_sb(v) || is_local_stack_expr(v, /*include_reloaded_ptrs=*/true);
    };
    auto check_effect = [&](const EvalEffect& eff) -> bool {
      auto maybe_stk_escape = [&](ValueId v, bool is_stk_flag) -> bool {
        if (!is_stk_flag && !uses_sb(v) &&
            (graph_.constant_of(v) || !is_local_stack_expr(v, /*include_reloaded_ptrs=*/true))) {
          return false;
        }
        return val_may_observe(v, is_stk_flag);
      };
      switch (eff.kind) {
        case EvalEffect::Kind::Store:
          return maybe_stk_escape(eff.value, eff.val_is_stack_ptr);
        case EvalEffect::Kind::AtomicRmw:
          return maybe_stk_escape(eff.rhs, eff.val_is_stack_ptr);
        case EvalEffect::Kind::AtomicCmpXchg:
          return maybe_stk_escape(eff.desired, eff.val_is_stack_ptr);
        case EvalEffect::Kind::SysInsn:
        case EvalEffect::Kind::OpaqueUserop:
          return true;
        default:
          return false;
      }
    };

    const auto& nodes = walk_.nodes();
    const WalkNode& src = nodes[src_nid];
    for (size_t i = eff_idx + 1; i < src.effects.size(); ++i) {
      if (check_effect(src.effects[i])) return true;
    }
    if (src.term.open_site) return true;
    if (src.term.kind == WalkTerminator::Kind::Return &&
        (src.term.return_is_stack_ptr || uses_sb(src.term.return_value) ||
         (!graph_.constant_of(src.term.return_value) &&
          is_local_stack_expr(src.term.return_value, /*include_reloaded_ptrs=*/true)))) {
      if (val_may_observe(src.term.return_value, src.term.return_is_stack_ptr)) return true;
    }

    std::unordered_set<uint32_t> post_nodes;
    std::deque<uint32_t> q;
    for (uint32_t s : walk_.live_node_successors(src_nid)) {
      if (post_nodes.insert(s).second) q.push_back(s);
    }
    while (!q.empty()) {
      const uint32_t cur = q.front();
      q.pop_front();
      for (uint32_t s : walk_.live_node_successors(cur)) {
        if (post_nodes.insert(s).second) q.push_back(s);
      }
    }

    unsigned post_narrow_stk_args = 0;
    for (uint32_t nid : post_nodes) {
      if (walk_.is_pending(nid)) return true;
      const WalkNode& n = nodes[nid];
      if (n.term.open_site) return true;
      for (const EvalEffect& eff : n.effects) {
        if (check_effect(eff)) return true;
      }
      if (n.call) {
        const WalkCall& wc = *n.call;
        for (size_t a = 0; a < wc.arguments.size(); ++a) {
          const bool arg_stk = (a < wc.arg_is_stack_ptr.size() && wc.arg_is_stack_ptr[a]);
          if (val_may_observe(wc.arguments[a], arg_stk)) {
            if (!arg_stk && is_narrow_loaded_scalar(walk_, wc.arguments[a]) && ++post_narrow_stk_args <= 1) continue;
            return true;
          }
        }
        for (const auto& [clo, chi] : wc.clobber_ranges) {
          if (clo < shi && chi > slo) return true;
        }
      }
      if (n.term.kind == WalkTerminator::Kind::Return &&
          (n.term.return_is_stack_ptr || uses_sb(n.term.return_value) ||
           (!graph_.constant_of(n.term.return_value) &&
            is_local_stack_expr(n.term.return_value, /*include_reloaded_ptrs=*/true)))) {
        if (val_may_observe(n.term.return_value, n.term.return_is_stack_ptr)) return true;
      }
    }
    return false;
  }

  void emit_node_effects(const WalkNode& n, llvm::IRBuilder<>& ir,
                         std::unordered_map<ValueId, llvm::Value*>& local_cache) {
    for (size_t eff_idx = 0; eff_idx < n.effects.size(); ++eff_idx) {
      const EvalEffect& eff = n.effects[eff_idx];
      switch (eff.kind) {
        case EvalEffect::Kind::Load: {
          llvm::Value* ptr = emit_mem_ptr(eff.addr, eff.size, ir, local_cache, nullptr);
          llvm::Value* lv = ir.CreateAlignedLoad(llvm::Type::getIntNTy(*ctx_, eff.size * 8u), ptr, llvm::Align(1));
          if (eff.result != 0) global_emitted_[eff.result] = lv;
          break;
        }
        case EvalEffect::Kind::Store: {
          bool record_call_ret_push = false;
          if (eff.is_call_ret_push && is_default_cstack_) {
            if (auto cva = graph_.constant_of(eff.addr); cva && eff.size > 0) {
              const VA slo = *cva;
              const VA shi = (UINT64_MAX - slo < eff.size) ? UINT64_MAX : (slo + eff.size);
              bool observed = false;
              for (const auto& [rlo, rhi] : concrete_stack_reads_) {
                if (slo < rhi && shi > rlo) {
                  observed = true;
                  break;
                }
              }
              if (!observed && post_push_escape_may_observe(n.id, eff_idx, slo, shi)) {
                observed = true;
              }
              if (!observed) {
                if (!has_dyn_stack_read_) {
                  break;
                }
                record_call_ret_push = true;
              }
            }
          }
          bool elided = false;
          llvm::Value* ptr = emit_mem_ptr(eff.addr, eff.size, ir, local_cache, &elided);
          if (elided || !ptr) break;
          llvm::Value* vv =
              coerce_pcode_int(ir, emit_value(eff.value, ir, local_cache, eff.val_is_stack_ptr), eff.size * 8u);
          llvm::StoreInst* st = ir.CreateAlignedStore(vv, ptr, llvm::Align(1));
          if (record_call_ret_push) {
            call_ret_push_stores_.push_back(st);
          }
          break;
        }
        case EvalEffect::Kind::AtomicRmw: {
          llvm::Value* ptr = emit_mem_ptr(eff.addr, eff.size, ir, local_cache, nullptr);
          llvm::Value* rv =
              coerce_pcode_int(ir, emit_value(eff.rhs, ir, local_cache, eff.val_is_stack_ptr), eff.size * 8u);
          const llvm::Align align = proven_atomic_align(eff.addr, ptr, eff.size);
          llvm::Value* old_v =
              ir.CreateAtomicRMW(eff.rmw_op, ptr, rv, align, llvm::AtomicOrdering::SequentiallyConsistent);
          if (eff.result != 0) global_emitted_[eff.result] = old_v;
          break;
        }
        case EvalEffect::Kind::AtomicCmpXchg: {
          llvm::Value* ptr = emit_mem_ptr(eff.addr, eff.size, ir, local_cache, nullptr);
          llvm::Value* ev = coerce_pcode_int(ir, emit_value(eff.expected, ir, local_cache), eff.size * 8u);
          llvm::Value* dv =
              coerce_pcode_int(ir, emit_value(eff.desired, ir, local_cache, eff.val_is_stack_ptr), eff.size * 8u);
          const llvm::Align align = proven_atomic_align(eff.addr, ptr, eff.size);
          auto* cx = ir.CreateAtomicCmpXchg(ptr, ev, dv, align, llvm::AtomicOrdering::SequentiallyConsistent,
                                            llvm::AtomicOrdering::SequentiallyConsistent);
          llvm::Value* old_v = ir.CreateExtractValue(cx, 0);
          if (eff.result != 0) global_emitted_[eff.result] = old_v;
          break;
        }
        case EvalEffect::Kind::Fence:
          ir.CreateFence(eff.fence_ordering);
          break;
        case EvalEffect::Kind::Cpuid: {
          llvm::Value* eax_in = emit_value(eff.value, ir, local_cache);
          llvm::Value* ecx_in = emit_value(eff.rhs, ir, local_cache);
          llvm::Value* tup = emit_x86_cpuid_intrinsic(ir, *mod_, eax_in, ecx_in);
          for (uint32_t sub = 0; sub < 4 && sub < eff.extra_results.size(); ++sub) {
            if (eff.extra_results[sub] != 0) {
              global_emitted_[eff.extra_results[sub]] = ir.CreateExtractValue(tup, sub);
            }
          }
          break;
        }
        case EvalEffect::Kind::Rdtsc: {
          llvm::Value* tsc = emit_x86_rdtsc_intrinsic(ir, *mod_);
          if (eff.extra_results.size() >= 1 && eff.extra_results[0] != 0) {
            global_emitted_[eff.extra_results[0]] = ir.CreateTrunc(tsc, llvm::Type::getInt32Ty(*ctx_));
          }
          if (eff.extra_results.size() >= 2 && eff.extra_results[1] != 0) {
            global_emitted_[eff.extra_results[1]] =
                ir.CreateTrunc(ir.CreateLShr(tsc, ir.getInt64(32)), llvm::Type::getInt32Ty(*ctx_));
          }
          break;
        }
        case EvalEffect::Kind::Rdtscp: {
          llvm::Value* tup = emit_x86_rdtscp_intrinsic(ir, *mod_);
          for (uint32_t sub = 0; sub < 3 && sub < eff.extra_results.size(); ++sub) {
            if (eff.extra_results[sub] != 0) {
              global_emitted_[eff.extra_results[sub]] = ir.CreateExtractValue(tup, sub);
            }
          }
          break;
        }
        case EvalEffect::Kind::SysInsn: {
          emit_x86_sys_insn_intrinsic(ir, *mod_, arch_, eff.insn_va);
          for (const auto& cr : eff.clobbered_regs) {
            if (cr.value == 0) continue;
            auto cfn = intrinsics::get_or_insert_clobber_reg(*mod_, cr.size * 8u);
            global_emitted_[cr.value] = ir.CreateCall(cfn, {ir.getInt32(cr.reg_off), ir.getInt64(cr.clobber_site_id)});
          }
          break;
        }
        case EvalEffect::Kind::PureUserop: {
          llvm::SmallVector<llvm::Value*, 4> uargs;
          for (ValueId a : eff.args)
            uargs.push_back(emit_value(a, ir, local_cache));
          llvm::Value* res = try_lower_pure_pcode_userop(ir, eff.userop_name, uargs, eff.size);
          if (!res) {
            llvm::SmallVector<llvm::Type*, 4> atys;
            for (llvm::Value* v : uargs)
              atys.push_back(v->getType());
            llvm::Type* rty = llvm::Type::getIntNTy(*ctx_, eff.size * 8u);
            auto ufn = intrinsics::get_or_insert_x86_userop(*mod_, eff.userop_name, rty, atys);
            res = ir.CreateCall(ufn, uargs);
          }
          if (eff.result != 0) global_emitted_[eff.result] = res;
          break;
        }
        case EvalEffect::Kind::OpaqueUserop: {
          llvm::SmallVector<llvm::Value*, 4> uargs;
          llvm::SmallVector<llvm::Type*, 4> atys;
          for (ValueId a : eff.args) {
            llvm::Value* v = emit_value(a, ir, local_cache);
            uargs.push_back(v);
            atys.push_back(v->getType());
          }
          llvm::Type* rty = (eff.size > 0) ? static_cast<llvm::Type*>(llvm::Type::getIntNTy(*ctx_, eff.size * 8u))
                                           : static_cast<llvm::Type*>(llvm::Type::getVoidTy(*ctx_));
          auto ufn = intrinsics::get_or_insert_x86_userop(*mod_, eff.userop_name, rty, atys);
          llvm::CallInst* uc = ir.CreateCall(ufn, uargs);
          if (eff.result != 0 && eff.size > 0) global_emitted_[eff.result] = uc;
          for (const auto& cr : eff.clobbered_regs) {
            if (cr.value == 0) continue;
            auto cfn = intrinsics::get_or_insert_clobber_reg(*mod_, cr.size * 8u);
            global_emitted_[cr.value] = ir.CreateCall(cfn, {ir.getInt32(cr.reg_off), ir.getInt64(cr.clobber_site_id)});
          }
          break;
        }
        case EvalEffect::Kind::DivRem: {
          llvm::Value* av = coerce_pcode_int(ir, emit_value(eff.value, ir, local_cache), eff.size * 8u);
          llvm::Value* bv = coerce_pcode_int(ir, emit_value(eff.rhs, ir, local_cache), eff.size * 8u);
          llvm::BasicBlock* before_bb = ir.GetInsertBlock();
          llvm::SmallVector<llvm::BasicBlock*, 4> created;
          llvm::Value* dv = lower_pure_pcode_op(ir, *mod_, eff.opcode, {av, bv}, eff.size, 0, &created);
          if (!dv) {
            throw std::runtime_error("eval_lift: lower_pure_pcode_op failed for DivRem");
          }
          for (llvm::BasicBlock* cbb : created) {
            register_sub_bb(cbb, before_bb);
          }
          if (llvm::BasicBlock* after_bb = ir.GetInsertBlock(); after_bb != before_bb) {
            register_sub_bb(after_bb, before_bb);
          }
          if (eff.result != 0) global_emitted_[eff.result] = dv;
          break;
        }
        case EvalEffect::Kind::TrapUnless: {
          llvm::Value* cv = emit_value(eff.value, ir, local_cache);
          llvm::Value* ok = ir.CreateICmpNE(cv, llvm::ConstantInt::get(cv->getType(), 0));
          llvm::BasicBlock* before_bb = ir.GetInsertBlock();
          llvm::BasicBlock* trap_bb = llvm::BasicBlock::Create(*ctx_, "div_trap", fn_);
          llvm::BasicBlock* cont_bb = llvm::BasicBlock::Create(*ctx_, "div_ok", fn_);
          register_sub_bb(trap_bb, before_bb);
          register_sub_bb(cont_bb, before_bb);
          ir.CreateCondBr(ok, cont_bb, trap_bb);
          llvm::IRBuilder<> tb(trap_bb);
          emit_trap_intrinsic(tb, *mod_);
          ir.SetInsertPoint(cont_bb);
          break;
        }
      }
    }
  }

  void emit_node_call(const WalkNode& n, llvm::IRBuilder<>& ir,
                      std::unordered_map<ValueId, llvm::Value*>& local_cache) {
    if (!n.call) return;
    const WalkCall& wc = *n.call;
    const ResolvedAbiLayout call_layout = resolve_walk_call_layout(arch_, wc);

    std::vector<llvm::Value*> args;
    args.reserve(wc.arguments.size());
    for (size_t a = 0; a < wc.arguments.size(); ++a) {
      const AbiValKind pk = (a < call_layout.params.size()) ? call_layout.params[a].kind : AbiValKind::Gpr;
      const bool is_stk = (a < wc.arg_is_stack_ptr.size() && wc.arg_is_stack_ptr[a]);
      llvm::Value* raw = emit_value(wc.arguments[a], ir, local_cache, is_stk);
      llvm::Value* av = coerce_int_for_abi_ret(ir, raw, arch_, pk);
      args.push_back(av);
    }

    const bool emit_variadic = wc.is_variadic || (!wc.is_indirect && variadic_direct_syms_.contains(wc.symbol));
    llvm::FunctionType* fty = build_abi_function_type(call_layout, *ctx_, emit_variadic);
    llvm::CallInst* ci = nullptr;
    llvm::Value* ind_target_v = nullptr;
    if (!wc.is_indirect) {
      llvm::Function* existing = mod_->getFunction(wc.symbol);
      if (existing && existing->getFunctionType() == fty) {
        ci = ir.CreateCall(existing, args);
      } else if (existing) {
        ci = ir.CreateCall(fty, existing, args);
      } else {
        auto ext_fn = mod_->getOrInsertFunction(wc.symbol, fty);
        if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
          apply_abi_attrs_to_function(*fdecl, call_layout);
          if (!wc.returns) fdecl->setDoesNotReturn();
        }
        ci = ir.CreateCall(ext_fn, args);
      }
    } else {
      ind_target_v = coerce_pcode_int(ir, emit_value(wc.target_val, ir, local_cache), ptr_bits_);
      llvm::Value* fn_ptr = ir.CreateIntToPtr(ind_target_v, llvm::PointerType::get(*ctx_, 0));
      if (wc.is_tail_sentinel && attach_site_bundles_ && n.term.open_site) {
        const WalkOpenIndirect& os = *n.term.open_site;
        const uint32_t sp_off = env_.layout().sp_off();
        const bool sp_is_stk = os.meta_snapshot.reg_stack_ptr.contains(sp_off);
        llvm::Value* rsp_v = coerce_pcode_int(ir, emit_value(os.rsp_val, ir, local_cache, sp_is_stk), ptr_bits_);
        llvm::SmallVector<llvm::OperandBundleDef, 2> bundles;
        bundles.emplace_back(std::string(intrinsics::kBundleSiteRsp), rsp_v);
        if (!os.sym_gpr_vals.empty()) {
          std::vector<llvm::Value*> reg_bundle_args;
          reg_bundle_args.reserve(os.sym_gpr_vals.size() * 2);
          for (const auto& [coff, vid] : os.sym_gpr_vals) {
            const bool is_stk = os.meta_snapshot.reg_stack_ptr.contains(coff);
            reg_bundle_args.push_back(ir.getInt32(coff));
            reg_bundle_args.push_back(coerce_pcode_int(ir, emit_value(vid, ir, local_cache, is_stk), ptr_bits_));
          }
          bundles.emplace_back(std::string(intrinsics::kBundleSiteRegs), reg_bundle_args);
        }
        append_site_mem_bundle(env_, os, mem_bundle_plan_, arena_allocas_, ir, bundles);
        ci = ir.CreateCall(fty, fn_ptr, args, bundles);
      } else {
        ci = ir.CreateCall(fty, fn_ptr, args);
      }
    }

    if (call_layout.llvm_cc != llvm::CallingConv::C) {
      apply_abi_attrs_to_call(*ci, call_layout);
    } else if (!wc.is_indirect) {
      if (auto* fdecl = ci->getCalledFunction()) {
        apply_existing_decl_attrs(*ci, *fdecl);
      }
    }
    if (!wc.returns) {
      ci->setDoesNotReturn();
    }
    if (!wc.is_indirect && !wc.clobber_constant_memory) {
      ci->addFnAttr(llvm::Attribute::get(*ctx_, intrinsics::kAttrPreservesConstOverlay));
    }
    if (wc.sp_at_call != 0) {
      ci->setMetadata(intrinsics::kMdCallSp,
                      llvm::MDNode::get(*ctx_, llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                                                   llvm::Type::getInt64Ty(*ctx_), wc.sp_at_call))));
    }
    if (!wc.non_abi_input_regs.empty()) {
      llvm::SmallVector<llvm::Metadata*, 4> reg_mds;
      for (const std::string& rn : wc.non_abi_input_regs) {
        reg_mds.push_back(llvm::MDString::get(*ctx_, rn));
      }
      ci->setMetadata(intrinsics::kMdCustomAbiCall, llvm::MDNode::get(*ctx_, reg_mds));
    }
    if (wc.is_tail_sentinel && wc.tail_site_id != 0) {
      const std::string bname = ir.GetInsertBlock()->getName().str();
      ci->setMetadata(intrinsics::kMdSite, llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, bname)));
      site_id_to_bname_[wc.tail_site_id] = bname;
      site_id_to_ssa_[wc.tail_site_id] = format_ssa_operand(ind_target_v);
      site_id_to_preview_[wc.tail_site_id] = format_expr_preview(ind_target_v);
    }

    if (!wc.returns) return;

    // Emit arena clobber ranges.
    if (!wc.clobber_ranges.empty()) {
      auto cr_fn = intrinsics::get_or_insert_clobber_range(*mod_);
      const auto& arenas = env_.arenas();
      for (const auto& [lo, hi] : wc.clobber_ranges) {
        if (lo >= hi) continue;
        const uint64_t len = hi - lo;
        const int aidx = env_.find_arena_index(lo, 1);
        if (aidx >= 0 && arena_allocas_[static_cast<size_t>(aidx)]) {
          const auto& ar = arenas[static_cast<size_t>(aidx)];
          const uint64_t a_hi = (UINT64_MAX - ar.base_va < ar.size) ? UINT64_MAX : (ar.base_va + ar.size);
          const uint64_t clamped_len = std::min<uint64_t>(len, a_hi - lo);
          if (clamped_len > 0) {
            llvm::Value* gep =
                ir.CreateInBoundsGEP(i8_ty_, arena_allocas_[static_cast<size_t>(aidx)], ir.getInt64(lo - ar.base_va));
            ir.CreateCall(cr_fn, {gep, ir.getInt64(clamped_len)});
          }
        }
      }
    }

    // Emit post-call register clobbers.
    for (const auto& cr : wc.clobbered_regs) {
      if (cr.value == 0) continue;
      auto cfn = intrinsics::get_or_insert_clobber_reg(*mod_, cr.size * 8u);
      global_emitted_[cr.value] = ir.CreateCall(cfn, {ir.getInt32(cr.reg_off), ir.getInt64(cr.clobber_site_id)});
    }

    // Bind call return value(s) according to `wc.ret_kind`.
    if (wc.ret_kind == AbiValKind::Void) {
      // No return value to bind.
    } else if (arch_ == Arch::X86 && wc.ret_kind == AbiValKind::Gpr64) {
      if (wc.result_lo != 0) global_emitted_[wc.result_lo] = ir.CreateTrunc(ci, iptr_ty_);
      if (wc.result_hi != 0) {
        global_emitted_[wc.result_hi] = ir.CreateTrunc(ir.CreateLShr(ci, ir.getInt64(32)), iptr_ty_);
      }
    } else if (is_xmm_abi_kind(wc.ret_kind)) {
      if (wc.result_lo != 0) {
        global_emitted_[wc.result_lo] = bitcast_abi_val_to_int(ir, ci, arch_, wc.ret_kind);
      }
    } else if (wc.result_lo != 0) {
      global_emitted_[wc.result_lo] = coerce_pcode_int(ir, ci, ptr_bits_);
    }
  }

  void emit_all_nodes() {
    const auto& nodes = walk_.nodes();
    for (uint32_t nid : dom_order_) {
      const WalkNode& n = nodes[nid];
      llvm::BasicBlock* entry_bb = node_entry_bb_.at(nid);
      llvm::IRBuilder<> ir(entry_bb);
      if (walk_.is_pending(nid)) {
        node_tail_bb_[nid] = entry_bb;
        auto ufn = intrinsics::get_or_insert_unexplored(*mod_, ptr_bits_);
        auto* uc = ir.CreateCall(ufn, {llvm::ConstantInt::get(iptr_ty_, n.addr)});
        uc->setDoesNotReturn();
        ir.CreateUnreachable();
        continue;
      }
      std::unordered_map<ValueId, llvm::Value*> local_cache;

      emit_node_effects(n, ir, local_cache);
      emit_node_call(n, ir, local_cache);

      llvm::BasicBlock* tail_bb = ir.GetInsertBlock();
      node_tail_bb_[nid] = tail_bb;

      // Helper to resolve a terminator target BB, inserting a tiny edge trampoline whenever:
      // 1. Multiple terminator edges from `tail_bb` share the same `dst_id` (multi-edge PHI safety), OR
      // 2. `tail_bb` has >1 outgoing edges AND the incoming edge's `merge_values` contain `kImageLoad`
      //    (so guarded table loads never execute speculatively before the branch guard!).
      std::unordered_set<uint32_t> seen_dsts_from_tail;
      auto add_edge = [&](uint32_t edge_tag, bool exact_tag, uint32_t dst_id,
                          bool multi_succ_term) -> llvm::BasicBlock* {
        llvm::BasicBlock* dst_bb = node_entry_bb_.at(dst_id);
        bool need_trampoline = !seen_dsts_from_tail.insert(dst_id).second;
        if (!need_trampoline && multi_succ_term && !nodes[dst_id].merges.empty()) {
          for (const WalkIncoming& inc : nodes[dst_id].incoming) {
            if (inc.from_node != nid) continue;
            if (exact_tag && inc.edge_tag != edge_tag) continue;
            for (ValueId mv : inc.merge_values) {
              if (value_dag_contains_opcode(graph_, mv, ValueGraph::kImageLoad, 0)) {
                need_trampoline = true;
                break;
              }
            }
            if (need_trampoline) break;
          }
        }
        if (need_trampoline) {
          llvm::BasicBlock* edge_bb = llvm::BasicBlock::Create(
              *ctx_, tail_bb->getName().str() + ".e" + std::to_string(edge_tag) + "_" + std::to_string(dst_id), fn_);
          register_sub_bb(edge_bb, tail_bb);
          llvm::IRBuilder<> eb(edge_bb);
          eb.CreateBr(dst_bb);
          lifted_edges_.push_back(LiftedEdge{nid, edge_tag, exact_tag, dst_id, edge_bb});
          return edge_bb;
        }
        lifted_edges_.push_back(LiftedEdge{nid, edge_tag, exact_tag, dst_id, tail_bb});
        return dst_bb;
      };

      switch (n.term.kind) {
        case WalkTerminator::Kind::Branch: {
          llvm::BasicBlock* dst_bb = add_edge(/*edge_tag=*/0, /*exact_tag=*/false, n.term.target, false);
          ir.CreateBr(dst_bb);
          break;
        }
        case WalkTerminator::Kind::CondBranch: {
          llvm::Value* cv = emit_value(n.term.cond, ir, local_cache);
          llvm::Value* cond_i1 = ir.CreateICmpNE(cv, llvm::ConstantInt::get(cv->getType(), 0));
          llvm::BasicBlock* t_bb = add_edge(/*edge_tag=*/1, /*exact_tag=*/true, n.term.true_target, true);
          llvm::BasicBlock* f_bb = add_edge(/*edge_tag=*/2, /*exact_tag=*/true, n.term.false_target, true);
          ir.CreateCondBr(cond_i1, t_bb, f_bb);
          break;
        }
        case WalkTerminator::Kind::Switch: {
          llvm::Value* sw_v = coerce_pcode_int(ir, emit_value(n.term.switch_val, ir, local_cache), ptr_bits_);
          llvm::BasicBlock* def_bb = nullptr;
          if (n.term.open_site) {
            def_bb = llvm::BasicBlock::Create(*ctx_, tail_bb->getName().str() + ".fswdef", fn_);
            register_sub_bb(def_bb, tail_bb);
            llvm::IRBuilder<> dfb(def_bb);
            std::unordered_map<ValueId, llvm::Value*> def_cache;
            emit_open_jump_indirect(*n.term.open_site, def_bb, dfb, def_cache);
            stamp_va_if_needed(def_bb, n.term.open_site->insn_va ? n.term.open_site->insn_va : n.addr);
          } else {
            def_bb = llvm::BasicBlock::Create(*ctx_, tail_bb->getName().str() + ".swdef", fn_);
            register_sub_bb(def_bb, tail_bb);
            llvm::IRBuilder<> dfb(def_bb);
            if (n.term.exhaustive_switch) {
              dfb.CreateUnreachable();
            } else {
              emit_trap_intrinsic(dfb, *mod_);
            }
          }
          llvm::SwitchInst* sw = ir.CreateSwitch(sw_v, def_bb, static_cast<unsigned>(n.term.cases.size()));
          for (size_t ci = 0; ci < n.term.cases.size(); ++ci) {
            const WalkSwitchCase& sc = n.term.cases[ci];
            llvm::BasicBlock* cbb =
                add_edge(/*edge_tag=*/static_cast<uint32_t>(ci + 1), /*exact_tag=*/false, sc.target_node, true);
            sw->addCase(llvm::ConstantInt::get(iptr_ty_, sc.value), cbb);
          }
          break;
        }
        case WalkTerminator::Kind::Return: {
          const AbiValKind rkind = env_.entry_abi_layout().ret.kind;
          if (rkind == AbiValKind::Void) {
            ir.CreateRetVoid();
          } else {
            llvm::Value* raw = emit_value(n.term.return_value, ir, local_cache, n.term.return_is_stack_ptr);
            emit_abi_return(ir, raw, arch_, rkind);
          }
          break;
        }
        case WalkTerminator::Kind::OpenIndirect: {
          if (n.term.open_site) {
            emit_open_jump_indirect(*n.term.open_site, tail_bb, ir, local_cache);
          } else {
            emit_trap_intrinsic(ir, *mod_);
          }
          break;
        }
        case WalkTerminator::Kind::NoReturnCall:
          ir.CreateUnreachable();
          break;
        case WalkTerminator::Kind::Trap:
          emit_trap_intrinsic(ir, *mod_);
          break;
        case WalkTerminator::Kind::FastFail: {
          llvm::Value* cv = emit_value(n.term.fastfail_code, ir, local_cache);
          emit_fastfail_intrinsic(ir, *mod_, arch_, cv);
          break;
        }
        case WalkTerminator::Kind::Unexplored:
        case WalkTerminator::Kind::None: {
          const VA uva = n.term.unexplored_va ? n.term.unexplored_va : n.addr;
          auto ufn = intrinsics::get_or_insert_unexplored(*mod_, ptr_bits_);
          auto* uc = ir.CreateCall(ufn, {llvm::ConstantInt::get(iptr_ty_, uva)});
          uc->setDoesNotReturn();
          ir.CreateUnreachable();
          break;
        }
      }
    }
  }

  void wire_phis() {
    const auto& nodes = walk_.nodes();
    // Group lifted edges by destination node.
    std::unordered_map<uint32_t, std::vector<LiftedEdge>> edges_by_dst;
    for (const LiftedEdge& e : lifted_edges_) {
      edges_by_dst[e.dst_id].push_back(e);
    }

    // Per-pred_bb local cache so multiple PHIs emitted on the same predecessor share common sub-expressions.
    std::unordered_map<llvm::BasicBlock*, std::unordered_map<ValueId, llvm::Value*>> pred_caches;

    // Wire `MergePhi`s first, then wire any `WayPhi`s (including any lazily materialized during PHI emission).
    for (uint32_t nid : rpo_) {
      const WalkNode& n = nodes[nid];
      auto phis_it = node_merge_phis_.find(nid);
      const bool has_merges = (phis_it != node_merge_phis_.end() && !phis_it->second.empty());
      if (!has_merges) continue;

      const auto& dst_edges = edges_by_dst[nid];
      std::vector<uint8_t> used_inc(n.incoming.size(), 0);

      for (const LiftedEdge& e : dst_edges) {
        const WalkIncoming* matched = nullptr;
        if (e.exact_tag) {
          for (size_t i = 0; i < n.incoming.size(); ++i) {
            if (!used_inc[i] && n.incoming[i].from_node == e.pred_id && n.incoming[i].edge_tag == e.edge_tag) {
              used_inc[i] = 1;
              matched = &n.incoming[i];
              break;
            }
          }
        }
        if (!matched) {
          for (size_t i = 0; i < n.incoming.size(); ++i) {
            if (!used_inc[i] && n.incoming[i].from_node == e.pred_id) {
              used_inc[i] = 1;
              matched = &n.incoming[i];
              break;
            }
          }
        }
        if (!matched) {
          for (size_t i = 0; i < n.incoming.size(); ++i) {
            if (n.incoming[i].from_node == e.pred_id) {
              matched = &n.incoming[i];
              break;
            }
          }
        }
        if (!matched) {
          throw std::runtime_error("eval_lift: missing WalkIncoming for CFG edge " + std::to_string(e.pred_id) +
                                   " -> " + std::to_string(nid));
        }

        llvm::Instruction* pred_term = e.pred_bb->getTerminator();
        llvm::IRBuilder<> eb(pred_term);
        auto& pcache = pred_caches[e.pred_bb];

        const auto& phis = phis_it->second;
        for (size_t mi = 0; mi < phis.size(); ++mi) {
          const unsigned mbits = phis[mi]->getType()->getIntegerBitWidth();
          const ValueId mv = (mi < matched->merge_values.size()) ? matched->merge_values[mi] : 0;
          const bool is_stk = (mi < matched->merge_is_stack_ptr.size()) && matched->merge_is_stack_ptr[mi];
          llvm::Value* in_v = coerce_pcode_int(eb, emit_value(mv, eb, pcache, is_stk), mbits);
          phis[mi]->addIncoming(in_v, e.pred_bb);
        }
      }
    }

    for (uint32_t nid : rpo_) {
      auto way_it = node_way_phi_.find(nid);
      if (way_it == node_way_phi_.end() || !way_it->second) continue;
      const WalkNode& n = nodes[nid];
      const auto& dst_edges = edges_by_dst[nid];
      std::vector<uint8_t> used_inc(n.incoming.size(), 0);
      for (const LiftedEdge& e : dst_edges) {
        const WalkIncoming* matched = nullptr;
        if (e.exact_tag) {
          for (size_t i = 0; i < n.incoming.size(); ++i) {
            if (!used_inc[i] && n.incoming[i].from_node == e.pred_id && n.incoming[i].edge_tag == e.edge_tag) {
              used_inc[i] = 1;
              matched = &n.incoming[i];
              break;
            }
          }
        }
        if (!matched) {
          for (size_t i = 0; i < n.incoming.size(); ++i) {
            if (!used_inc[i] && n.incoming[i].from_node == e.pred_id) {
              used_inc[i] = 1;
              matched = &n.incoming[i];
              break;
            }
          }
        }
        if (!matched) {
          for (size_t i = 0; i < n.incoming.size(); ++i) {
            if (n.incoming[i].from_node == e.pred_id) {
              matched = &n.incoming[i];
              break;
            }
          }
        }
        if (!matched) {
          throw std::runtime_error("eval_lift: missing WalkIncoming for WayPhi edge " + std::to_string(e.pred_id) +
                                   " -> " + std::to_string(nid));
        }
        way_it->second->addIncoming(llvm::ConstantInt::get(i8_ty_, matched->way_value), e.pred_bb);
      }
    }
  }

  void compute_variadic_direct_symbols() {
    struct SymCallShape {
      size_t first_arity = 0;
      AbiValKind first_ret = AbiValKind::Gpr;
      bool mixed_arity = false;
      bool mixed_ret = false;
      bool has_non_c_cc = false;
    };
    std::unordered_map<std::string, SymCallShape> shapes;
    const auto& nodes = walk_.nodes();
    for (uint32_t nid : dom_order_) {
      if (walk_.is_pending(nid)) continue;
      const WalkNode& n = nodes[nid];
      if (!n.call || n.call->is_indirect || n.call->symbol.empty() || n.call->symbol == func_name_) continue;
      const WalkCall& wc = *n.call;
      const bool non_c = (wc.llvm_cc != llvm::CallingConv::C);
      auto [it, inserted] = shapes.try_emplace(wc.symbol);
      if (inserted) {
        it->second.first_arity = wc.arguments.size();
        it->second.first_ret = wc.ret_kind;
        it->second.has_non_c_cc = non_c;
      } else {
        if (wc.arguments.size() != it->second.first_arity) it->second.mixed_arity = true;
        if (wc.ret_kind != it->second.first_ret) it->second.mixed_ret = true;
        if (non_c) it->second.has_non_c_cc = true;
      }
    }
    for (const auto& [sym, sh] : shapes) {
      if (sh.mixed_arity && !sh.mixed_ret && !sh.has_non_c_cc) {
        variadic_direct_syms_.insert(sym);
      }
    }
  }

  void finalize_module_metadata() {
    const auto& nodes = walk_.nodes();
    for (uint32_t nid : dom_order_) {
      stamp_va_if_needed(node_entry_bb_.at(nid), nodes[nid].addr);
    }
    if (!env_.auto_bound_syms().empty()) {
      auto* nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdExternSyms);
      nmd->clearOperands();
      auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
      for (const auto& [sym, va] : env_.auto_bound_syms()) {
        llvm::Metadata* ops[2] = {llvm::MDString::get(*ctx_, sym),
                                  llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))};
        nmd->addOperand(llvm::MDNode::get(*ctx_, ops));
      }
    }
    if (!env_.observed_reloc_vas().empty()) {
      std::vector<VA> rvas(env_.observed_reloc_vas().begin(), env_.observed_reloc_vas().end());
      lm_->add_reloc_vas(rvas);
    }
    if (auto* unexp = mod_->getFunction(intrinsics::kUnexplored); unexp && unexp->use_empty()) {
      unexp->eraseFromParent();
    }
    if (auto* jfn = mod_->getFunction(intrinsics::kJumpIndirect); jfn && jfn->use_empty()) {
      jfn->eraseFromParent();
    }
  }

  const EvalWalk& walk_;
  const EvalWalkEnv& env_;
  const ValueGraph& graph_;
  Arch arch_ = Arch::X86_64;
  uint32_t ptr_bytes_ = 8;
  uint32_t ptr_bits_ = 64;
  std::string func_name_;
  bool attach_site_bundles_ = true;

  std::vector<uint32_t> rpo_;
  std::vector<uint32_t> dom_order_;
  std::unordered_map<uint32_t, uint32_t> node_dom_depth_;
  std::unordered_map<llvm::BasicBlock*, uint64_t> bb_dom_depth_;
  std::unordered_set<uint32_t> reachable_;
  bool stack_has_any_load_or_escape_ = false;
  bool stack_sentinel_observable_ = false;
  bool has_dyn_stack_read_ = false;
  bool any_stack_escaped_or_spilled_ = false;
  bool is_default_cstack_ = false;
  std::vector<std::pair<VA, VA>> concrete_stack_reads_;

  std::unique_ptr<LiftedModule> lm_;
  std::vector<llvm::WeakVH> call_ret_push_stores_;
  llvm::LLVMContext* ctx_ = nullptr;
  llvm::Module* mod_ = nullptr;
  llvm::Function* fn_ = nullptr;
  llvm::BasicBlock* entry_bb_ = nullptr;
  unsigned va_md_kind_ = 0;
  llvm::IntegerType* iptr_ty_ = nullptr;
  llvm::IntegerType* i8_ty_ = nullptr;

  std::vector<llvm::AllocaInst*> arena_allocas_;
  SiteMemBundlePlan mem_bundle_plan_;
  llvm::Value* stack_base_int_ = nullptr;
  llvm::Value* aora_base_ = nullptr;
  llvm::Value* caller_stack_base_int_ = nullptr;
  std::unordered_map<uint32_t, llvm::Value*> entry_reg_cache_;

  std::unordered_map<uint32_t, llvm::BasicBlock*> node_entry_bb_;
  std::unordered_map<uint32_t, llvm::BasicBlock*> node_tail_bb_;
  std::unordered_map<uint32_t, std::vector<llvm::PHINode*>> node_merge_phis_;
  std::unordered_map<uint32_t, llvm::PHINode*> node_way_phi_;
  std::unordered_map<ValueId, llvm::Value*> global_emitted_;
  std::vector<LiftedEdge> lifted_edges_;

  std::unordered_map<uint64_t, std::string> site_id_to_bname_;
  std::unordered_map<uint64_t, std::string> site_id_to_ssa_;
  std::unordered_map<uint64_t, std::string> site_id_to_preview_;
  std::unordered_map<uint32_t, std::string> node_id_to_bname_;
  std::unordered_set<std::string> variadic_direct_syms_;
};

}  // namespace

EvalLiftResult lift_eval_walk(const EvalWalk& walk, const std::string& func_name, bool attach_site_bundles) {
  DirectSsaLifter lifter(walk, func_name, attach_site_bundles);
  return lifter.lift();
}

}  // namespace karyo::concolic
