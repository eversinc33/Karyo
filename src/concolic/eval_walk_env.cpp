#include "eval_walk.hpp"

#include "abi_marshal.hpp"

#include <karyo/coff_symbols.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/win32_abi_db.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include <opcodes.hh>

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace karyo::concolic {

// ---------------------------------------------------------------------------
// Shared range, provenance & overlay helpers
// ---------------------------------------------------------------------------

bool is_const_memory_clobbering_api(std::string_view sym) {
  if (sym.empty()) return false;
  const std::string upper = to_upper_ascii(std::string(sym));
  static constexpr std::array<std::string_view, 4> kSmcApis = {
      "VIRTUALPROTECT",
      "PROTECTVIRTUALMEMORY",
      "WRITEPROCESSMEMORY",
      "WRITEVIRTUALMEMORY",
  };
  for (std::string_view api : kSmcApis) {
    if (upper.find(api) != std::string::npos) return true;
  }
  return false;
}

bool has_overlap_u32_range(const std::map<uint32_t, uint32_t>& m, uint32_t start, uint32_t sz) {
  if (m.empty() || sz == 0) return false;
  const uint64_t end = static_cast<uint64_t>(start) + sz;
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    if (static_cast<uint64_t>(prev->first) + prev->second > start) return true;
  }
  return it != m.end() && it->first < end;
}

bool has_overlap_va_range(const std::map<VA, uint32_t>& m, VA start, uint64_t sz) {
  if (m.empty() || sz == 0) return false;
  const uint64_t end = (UINT64_MAX - start < sz) ? UINT64_MAX : (start + sz);
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    const uint64_t prev_end = (UINT64_MAX - prev->first < prev->second) ? UINT64_MAX : (prev->first + prev->second);
    if (prev_end > start) return true;
  }
  return it != m.end() && it->first < end;
}

void erase_u32_range(std::map<uint32_t, uint32_t>& m, uint32_t start, uint32_t sz) {
  if (m.empty() || sz == 0) return;
  const uint64_t end = static_cast<uint64_t>(start) + sz;
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    if (static_cast<uint64_t>(prev->first) + prev->second > start) it = prev;
  }
  while (it != m.end() && it->first < end) {
    it = m.erase(it);
  }
}

void erase_va_range(std::map<VA, uint32_t>& m, VA start, uint64_t sz, bool* had_overlap, bool* had_partial) {
  if (m.empty() || sz == 0) return;
  const uint64_t end = (UINT64_MAX - start < sz) ? UINT64_MAX : (start + sz);
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    const uint64_t prev_end = (UINT64_MAX - prev->first < prev->second) ? UINT64_MAX : (prev->first + prev->second);
    if (prev_end > start) it = prev;
  }
  while (it != m.end() && it->first < end) {
    if (had_overlap) *had_overlap = true;
    const uint64_t it_end = (UINT64_MAX - it->first < it->second) ? UINT64_MAX : (it->first + it->second);
    if (had_partial && (start > it->first || end < it_end)) {
      *had_partial = true;
    }
    it = m.erase(it);
  }
}

void erase_iat_u32(std::map<uint32_t, VA>& m, uint32_t start, uint32_t sz, uint32_t ptr_bytes) {
  if (m.empty() || sz == 0) return;
  const uint64_t end = static_cast<uint64_t>(start) + sz;
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    if (static_cast<uint64_t>(prev->first) + ptr_bytes > start) it = prev;
  }
  while (it != m.end() && it->first < end) {
    it = m.erase(it);
  }
}

void erase_iat_va(std::map<VA, VA>& m, VA start, uint64_t sz, uint32_t ptr_bytes) {
  if (m.empty() || sz == 0) return;
  const uint64_t end = (UINT64_MAX - start < sz) ? UINT64_MAX : (start + sz);
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    if (prev->first + ptr_bytes > start) it = prev;
  }
  while (it != m.end() && it->first < end) {
    it = m.erase(it);
  }
}

bool is_stack_derived_value(const ValueGraph& g, const std::unordered_set<ValueId>& stack_derived, ValueId id) {
  if (id == 0 || id >= g.size()) return false;
  if (g.constant_of(id)) return false;
  if (stack_derived.contains(id)) return true;
  std::vector<ValueId> work{id};
  std::unordered_set<ValueId> seen{id};
  constexpr size_t kMaxSteps = 256;
  size_t steps = 0;
  while (!work.empty()) {
    if (++steps > kMaxSteps) return true;  // Fail closed when DAG exceeds alias-walk budget.
    const ValueId cur = work.back();
    work.pop_back();
    if (stack_derived.contains(cur)) return true;
    const ValueGraph::Node& n = g.node(cur);
    if (n.kind != ValueGraph::Kind::Op) continue;
    auto push = [&](ValueId child) {
      if (child != 0 && !g.constant_of(child) && seen.insert(child).second) {
        work.push_back(child);
      }
    };
    if (n.opcode != ValueGraph::kImageLoad) {
      push(n.a);
      push(n.b);
      if (n.opcode == ValueGraph::kSelect && n.imm != 0) {
        push(static_cast<ValueId>(n.imm));
      }
    }
  }
  return false;
}

bool is_narrow_loaded_scalar(const EvalWalk& walk, ValueId v) {
  if (walk.env().opts().stack_base < 0x10000ULL) return false;
  const ValueGraph& g = walk.graph();
  const auto& origins = walk.unknown_origins();
  const auto& nodes = walk.nodes();
  for (unsigned d = 0; d < 6 && v != 0 && v < g.size(); ++d) {
    const ValueGraph::Node& n = g.node(v);
    if (n.kind == ValueGraph::Kind::Unknown) {
      if (g.bits(v) > 16u) return false;
      auto oit = origins.find(v);
      if (oit == origins.end() || oit->second.kind != UnknownOrigin::Kind::EffectResult) return false;
      const UnknownOrigin& o = oit->second;
      return o.node_id < nodes.size() && o.index < nodes[o.node_id].effects.size() &&
             nodes[o.node_id].effects[o.index].kind == EvalEffect::Kind::Load;
    }
    if (n.kind != ValueGraph::Kind::Op) return false;
    const auto opc = static_cast<ghidra::OpCode>(n.opcode);
    if ((opc == ghidra::CPUI_INT_ZEXT || (opc == ghidra::CPUI_SUBPIECE && n.imm == 0)) && n.a != 0) {
      v = n.a;
    } else if (opc == ghidra::CPUI_PIECE && n.a != 0 && n.b != 0 && g.constant_of(n.a) == 0ULL) {
      v = n.b;
    } else {
      return false;
    }
  }
  return false;
}

ValueId materialize_local_stack_ptr(ValueGraph& g, ValueId stack_base_val, VA va, VA stack_base, unsigned ptr_bits) {
  if (stack_base_val == 0) return g.constant(va, ptr_bits);
  const uint64_t rel = va - stack_base;
  if (rel == 0) return stack_base_val;
  return g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), stack_base_val, g.constant(rel, ptr_bits), ptr_bits);
}

ValueId materialize_stack_frame_ptr(ValueGraph& g, ValueId stack_base_val, ValueId caller_stack_base_val, VA va,
                                    const EvalWalkEnv& env) {
  const unsigned pbits = env.ptr_bits();
  if (env.is_local_stack_va(va)) {
    return materialize_local_stack_ptr(g, stack_base_val, va, env.opts().stack_base, pbits);
  }
  if (env.is_caller_stack_va(va, 1)) {
    return materialize_local_stack_ptr(g, caller_stack_base_val, va, env.opts().stack_top, pbits);
  }
  return g.constant(va, pbits);
}

std::optional<VA> try_extract_stack_base_va(const ValueGraph& g, ValueId id, ValueId stack_base_val, VA stack_base,
                                            VA stack_arena_end, unsigned ptr_bits) {
  if (stack_base_val == 0 || id == 0 || id >= g.size()) return std::nullopt;
  if (id == stack_base_val) return stack_base;
  const ValueGraph::Node& n = g.node(id);
  if (n.kind != ValueGraph::Kind::Op || n.bits != ptr_bits) return std::nullopt;
  const auto opc = static_cast<ghidra::OpCode>(n.opcode);
  const uint64_t mask = (ptr_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ptr_bits) - 1u);
  if (opc == ghidra::CPUI_INT_ADD) {
    if (n.a == stack_base_val) {
      if (auto c = g.constant_of(n.b)) {
        const VA va = (stack_base + *c) & mask;
        if (va >= stack_base && va < stack_arena_end) return va;
      }
    } else if (n.b == stack_base_val) {
      if (auto c = g.constant_of(n.a)) {
        const VA va = (stack_base + *c) & mask;
        if (va >= stack_base && va < stack_arena_end) return va;
      }
    }
  } else if (opc == ghidra::CPUI_INT_SUB && n.a == stack_base_val) {
    if (auto c = g.constant_of(n.b)) {
      const VA va = (stack_base - *c) & mask;
      if (va >= stack_base && va < stack_arena_end) return va;
    }
  }
  return std::nullopt;
}

std::optional<VA> try_extract_stack_frame_va(const ValueGraph& g, ValueId id, ValueId stack_base_val,
                                             ValueId caller_stack_base_val, const EvalWalkEnv& env) {
  if (!env.opts().fresh_stack || id == 0 || id >= g.size()) return std::nullopt;
  const unsigned pbits = env.ptr_bits();
  if (stack_base_val != 0) {
    if (auto va = try_extract_stack_base_va(g, id, stack_base_val, env.opts().stack_base, env.stack_arena_end(), pbits);
        va && env.is_local_stack_va(*va)) {
      return va;
    }
  }
  if (caller_stack_base_val != 0) {
    if (auto va =
            try_extract_stack_base_va(g, id, caller_stack_base_val, env.opts().stack_top, env.stack_frame_end(), pbits);
        va && env.is_caller_stack_va(*va, 1)) {
      return va;
    }
  }
  return std::nullopt;
}

void collect_nonzero_decided(ValueGraph& g, ValueFacts& facts, ValueId exp_c, const ValueFacts::Constraints* cptr,
                             std::map<ValueId, uint64_t>& out_known) {
  if (exp_c == 0 || exp_c >= g.size()) return;
  if (auto cvals = facts.values(exp_c, 2, cptr); cvals && !cvals->empty()) {
    uint64_t nz_val = 0;
    size_t nz_count = 0;
    for (uint64_t v : *cvals) {
      if (v != 0) {
        nz_val = v;
        ++nz_count;
      }
    }
    if (nz_count == 1) {
      for (const auto& [dk, dv] : facts.decided_by(exp_c, nz_val)) {
        out_known[dk] = dv;
      }
    }
    return;
  }
  const ValueGraph::Node& cn = g.node(exp_c);
  if (cn.kind == ValueGraph::Kind::Op && is_boolean_pcode_op(cn.opcode)) {
    for (const auto& [dk, dv] : facts.decided_by(exp_c, 1)) {
      out_known[dk] = dv;
    }
  }
}

std::optional<uint8_t> read_base_overlay_byte(const OverlayMap& overlay, const ConcolicOptions& opts,
                                              const std::vector<MemoryArenaSpec>& arenas, VA va,
                                              bool writable_invalidated, bool constant_invalidated) {
  if (opts.teb_base != 0 && va >= opts.teb_base && va < opts.teb_base + 0x2000ULL && !overlay.is_mapped(va, 1)) {
    return std::nullopt;
  }
  MemoryMutability mut = MemoryMutability::Mutable;
  auto mb = overlay.read_byte(va, &mut);
  if (!mb || mut == MemoryMutability::Volatile) return std::nullopt;
  if (mut == MemoryMutability::Constant) {
    if (constant_invalidated) return std::nullopt;
    return *mb;
  }
  if (mut == MemoryMutability::Mutable) {
    bool in_arena = false;
    for (const auto& a : arenas) {
      if (a.size > 0 && va >= a.base_va && (va - a.base_va) < a.size) {
        in_arena = true;
        break;
      }
    }
    if (opts.memory.writable_image_unknown || (writable_invalidated && !in_arena)) {
      return std::nullopt;
    }
  }
  return *mb;
}

void materialize_partial_mem_stack_ptrs(EvalState& state, WalkPathMeta& meta, ValueGraph& graph,
                                        std::unordered_set<ValueId>& stack_derived, ValueId stack_base_val,
                                        ValueId caller_stack_base_val, const EvalWalkEnv& env, VA start, uint64_t sz) {
  if (!env.opts().fresh_stack || stack_base_val == 0 || sz == 0 || meta.mem_stack_ptr.empty()) {
    return;
  }
  const uint32_t pb = env.ptr_bytes();
  const VA wr_end_incl = (UINT64_MAX - start < sz - 1) ? UINT64_MAX : (start + (sz - 1));
  auto it = meta.mem_stack_ptr.lower_bound(start);
  if (it != meta.mem_stack_ptr.begin()) {
    auto prev = std::prev(it);
    if (prev->second > 0) {
      const VA prev_end_incl =
          (UINT64_MAX - prev->first < prev->second - 1) ? UINT64_MAX : (prev->first + (prev->second - 1));
      if (prev_end_incl >= start) it = prev;
    }
  }
  while (it != meta.mem_stack_ptr.end() && it->first <= wr_end_incl) {
    const VA base = it->first;
    const uint32_t bsz = it->second;
    if (bsz == pb && UINT64_MAX - base >= bsz - 1) {
      const VA base_end_incl = base + (bsz - 1);
      const bool is_partial = (start > base) || (wr_end_incl < base_end_incl);
      if (is_partial) {
        if (auto old_va = state.read_known_mem(base, pb); old_va && env.is_stack_frame_va(*old_va)) {
          const ValueId mat = materialize_stack_frame_ptr(graph, stack_base_val, caller_stack_base_val, *old_va, env);
          if (mat != 0 && !graph.constant_of(mat)) stack_derived.insert(mat);
          state.write_mem(graph, base, pb, mat);
        }
      }
    }
    ++it;
  }
}

void invalidate_mem_by_pred(EvalState& state, WalkPathMeta& meta, ValueGraph& graph,
                            std::unordered_set<ValueId>& stack_derived, ValueId stack_base_val,
                            ValueId caller_stack_base_val, const EvalWalkEnv& env, const std::function<bool(VA)>& pred,
                            bool erase_iat) {
  const uint32_t pb = env.ptr_bytes();
  const bool fresh_stack = env.opts().fresh_stack;

  for (auto it = meta.mem_stack_ptr.begin(); it != meta.mem_stack_ptr.end();) {
    const VA base = it->first;
    const uint32_t bsz = it->second;
    bool any_hit = false;
    bool any_miss = false;
    for (uint32_t b = 0; b < bsz && b <= UINT64_MAX - base; ++b) {
      if (pred(base + b)) any_hit = true;
      else any_miss = true;
    }
    if (any_hit) {
      if (any_miss && fresh_stack && stack_base_val != 0 && bsz == pb) {
        if (auto old_va = state.read_known_mem(base, pb); old_va && env.is_stack_frame_va(*old_va)) {
          const ValueId mat = materialize_stack_frame_ptr(graph, stack_base_val, caller_stack_base_val, *old_va, env);
          if (mat != 0 && !graph.constant_of(mat)) stack_derived.insert(mat);
          state.write_mem(graph, base, pb, mat);
        }
      }
      if (any_miss && fresh_stack) {
        meta.sym_stack_ptr_spilled = true;
      }
      it = meta.mem_stack_ptr.erase(it);
    } else {
      ++it;
    }
  }

  if (erase_iat) {
    for (auto it = meta.mem_iat_slot.begin(); it != meta.mem_iat_slot.end();) {
      const VA base = it->first;
      bool any_hit = false;
      for (uint32_t b = 0; b < pb && b <= UINT64_MAX - base; ++b) {
        if (pred(base + b)) {
          any_hit = true;
          break;
        }
      }
      if (any_hit) it = meta.mem_iat_slot.erase(it);
      else ++it;
    }
  }

  state.mark_mem_opaque_if(pred);
}

// ---------------------------------------------------------------------------
// EvalRegLayout
// ---------------------------------------------------------------------------

void EvalRegLayout::init(Arch arch, SleighEngine& sleigh) {
  arch_ = arch;
  ptr_bytes_ = arch_ptr_size(arch);
  reg_buf_size_ = 0;
  fixed_reg_bytes_ = 0;
  dynamic_reg_cursor_ = 0;
  compact_regs_.clear();
  dyn_regs_.clear();
  reg_by_name_.clear();
  gpr64_compact_offs_.clear();
  full_gpr_compact_offs_.clear();
  full_gpr_compact_off_set_.clear();
  flag_sleigh_offsets_.clear();

  auto add_reg = [&](const std::string& nm, uint32_t align = 8) {
    auto vn = sleigh.register_varnode(nm);
    if (!vn) return;
    reg_buf_size_ = (reg_buf_size_ + align - 1u) & ~(align - 1u);
    const uint32_t coff = reg_buf_size_;
    reg_buf_size_ += vn->size;
    compact_regs_.push_back(CompactReg{nm, vn->offset, vn->size, coff});
    reg_by_name_[to_upper_ascii(nm)] = {coff, vn->size};
  };

  auto alias_sub = [&](const char* sub, const char* full, uint32_t sz, uint32_t delta = 0) {
    auto it = reg_by_name_.find(full);
    if (it != reg_by_name_.end() && delta + sz <= it->second.second) {
      reg_by_name_[sub] = {it->second.first + delta, sz};
    }
  };

  if (arch_ == Arch::X86_64) {
    for (const char* r : state_gpr_order(Arch::X86_64)) {
      add_reg(r, 8);
      if (auto it = reg_by_name_.find(r); it != reg_by_name_.end()) {
        gpr64_compact_offs_.insert(it->second.first);
        full_gpr_compact_offs_.push_back(it->second.first);
        full_gpr_compact_off_set_.insert(it->second.first);
      }
    }
    for (const char* r : {ip_reg_name(Arch::X86_64), "GS_OFFSET", "FS_OFFSET", "rflags"}) {
      add_reg(r, 8);
    }
    for (uint32_t xi = 0; xi < X86SimdLayout::kMaxZmmRegs; ++xi) {
      std::string zmm_nm = "ZMM" + std::to_string(xi);
      std::string ymm_nm = "YMM" + std::to_string(xi);
      std::string xmm_nm = "XMM" + std::to_string(xi);
      if (sleigh.register_varnode(zmm_nm)) {
        add_reg(zmm_nm, X86SimdLayout::kZmmWidthBytes);
        if (auto it = reg_by_name_.find(zmm_nm); it != reg_by_name_.end()) {
          reg_by_name_[ymm_nm] = {it->second.first, X86SimdLayout::kYmmWidthBytes};
          reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
        }
      } else if (xi < X86SimdLayout::kMaxYmmRegs && sleigh.register_varnode(ymm_nm)) {
        add_reg(ymm_nm, X86SimdLayout::kYmmWidthBytes);
        if (auto it = reg_by_name_.find(ymm_nm); it != reg_by_name_.end()) {
          reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
        }
      } else if (xi < X86SimdLayout::kMaxYmmRegs) {
        add_reg(xmm_nm, X86SimdLayout::kXmmWidthBytes);
      }
    }
    alias_sub("EAX", "RAX", 4);
    alias_sub("AX", "RAX", 2);
    alias_sub("AL", "RAX", 1);
    alias_sub("AH", "RAX", 1, 1);
    alias_sub("EBX", "RBX", 4);
    alias_sub("BX", "RBX", 2);
    alias_sub("BL", "RBX", 1);
    alias_sub("BH", "RBX", 1, 1);
    alias_sub("ECX", "RCX", 4);
    alias_sub("CX", "RCX", 2);
    alias_sub("CL", "RCX", 1);
    alias_sub("CH", "RCX", 1, 1);
    alias_sub("EDX", "RDX", 4);
    alias_sub("DX", "RDX", 2);
    alias_sub("DL", "RDX", 1);
    alias_sub("DH", "RDX", 1, 1);
    alias_sub("ESI", "RSI", 4);
    alias_sub("SI", "RSI", 2);
    alias_sub("SIL", "RSI", 1);
    alias_sub("EDI", "RDI", 4);
    alias_sub("DI", "RDI", 2);
    alias_sub("DIL", "RDI", 1);
    alias_sub("EBP", "RBP", 4);
    alias_sub("BP", "RBP", 2);
    alias_sub("BPL", "RBP", 1);
    alias_sub("ESP", "RSP", 4);
    alias_sub("SP", "RSP", 2);
    alias_sub("SPL", "RSP", 1);
    alias_sub("R8D", "R8", 4);
    alias_sub("R8W", "R8", 2);
    alias_sub("R8B", "R8", 1);
    alias_sub("R9D", "R9", 4);
    alias_sub("R9W", "R9", 2);
    alias_sub("R9B", "R9", 1);
    alias_sub("R10D", "R10", 4);
    alias_sub("R10W", "R10", 2);
    alias_sub("R10B", "R10", 1);
    alias_sub("R11D", "R11", 4);
    alias_sub("R11W", "R11", 2);
    alias_sub("R11B", "R11", 1);
    alias_sub("R12D", "R12", 4);
    alias_sub("R12W", "R12", 2);
    alias_sub("R12B", "R12", 1);
    alias_sub("R13D", "R13", 4);
    alias_sub("R13W", "R13", 2);
    alias_sub("R13B", "R13", 1);
    alias_sub("R14D", "R14", 4);
    alias_sub("R14W", "R14", 2);
    alias_sub("R14B", "R14", 1);
    alias_sub("R15D", "R15", 4);
    alias_sub("R15W", "R15", 2);
    alias_sub("R15B", "R15", 1);
  } else {
    for (const char* r : state_gpr_order(Arch::X86)) {
      add_reg(r, 4);
      if (auto it = reg_by_name_.find(r); it != reg_by_name_.end()) {
        full_gpr_compact_offs_.push_back(it->second.first);
        full_gpr_compact_off_set_.insert(it->second.first);
      }
    }
    for (const char* r : {ip_reg_name(Arch::X86), "FS_OFFSET", "GS_OFFSET", "eflags"}) {
      add_reg(r, 4);
    }
    for (uint32_t xi = 0; xi < X86SimdLayout::kMaxX86VecRegs; ++xi) {
      std::string zmm_nm = "ZMM" + std::to_string(xi);
      std::string ymm_nm = "YMM" + std::to_string(xi);
      std::string xmm_nm = "XMM" + std::to_string(xi);
      if (sleigh.register_varnode(zmm_nm)) {
        add_reg(zmm_nm, X86SimdLayout::kZmmWidthBytes);
        if (auto it = reg_by_name_.find(zmm_nm); it != reg_by_name_.end()) {
          reg_by_name_[ymm_nm] = {it->second.first, X86SimdLayout::kYmmWidthBytes};
          reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
        }
      } else if (sleigh.register_varnode(ymm_nm)) {
        add_reg(ymm_nm, X86SimdLayout::kYmmWidthBytes);
        if (auto it = reg_by_name_.find(ymm_nm); it != reg_by_name_.end()) {
          reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
        }
      } else {
        add_reg(xmm_nm, X86SimdLayout::kXmmWidthBytes);
      }
    }
    alias_sub("AX", "EAX", 2);
    alias_sub("AL", "EAX", 1);
    alias_sub("AH", "EAX", 1, 1);
    alias_sub("BX", "EBX", 2);
    alias_sub("BL", "EBX", 1);
    alias_sub("BH", "EBX", 1, 1);
    alias_sub("CX", "ECX", 2);
    alias_sub("CL", "ECX", 1);
    alias_sub("CH", "ECX", 1, 1);
    alias_sub("DX", "EDX", 2);
    alias_sub("DL", "EDX", 1);
    alias_sub("DH", "EDX", 1, 1);
    alias_sub("SI", "ESI", 2);
    alias_sub("DI", "EDI", 2);
    alias_sub("BP", "EBP", 2);
    alias_sub("SP", "ESP", 2);
  }

  for (uint32_t si = 0; si < X86SimdLayout::kX87RegCount; ++si) {
    std::string st_nm = "ST" + std::to_string(si);
    if (sleigh.register_varnode(st_nm)) {
      add_reg(st_nm, 16);
    }
  }

  for (const char* fl : kX86AllFlagNames) {
    add_reg(fl, 1);
    if (is_x86_core_status_flag(fl)) {
      if (auto vn = sleigh.register_varnode(fl)) {
        flag_sleigh_offsets_.insert(vn->offset);
      }
    }
  }

  fixed_reg_bytes_ = reg_buf_size_;
  dynamic_reg_cursor_ = (reg_buf_size_ + 15u) & ~15u;
  reg_buf_size_ = dynamic_reg_cursor_ + 2048u;

  sp_reg_name_ = sp_reg_name(arch_);
  ret_reg_name_ = ret_reg_name(arch_);
  ip_reg_name_ = ip_reg_name(arch_);
  sp_off_ = reg_by_name_.at(sp_reg_name_).first;
  ret_off_ = reg_by_name_.at(ret_reg_name_).first;
  ip_off_ = reg_by_name_.at(ip_reg_name_).first;
}

std::optional<std::pair<uint32_t, uint32_t>> EvalRegLayout::find_reg(const std::string& name) const {
  auto it = reg_by_name_.find(to_upper_ascii(name));
  if (it == reg_by_name_.end()) return std::nullopt;
  return it->second;
}

uint32_t EvalRegLayout::resolve_sleigh_off(uint64_t sleigh_off, uint32_t size) {
  for (const auto& cr : compact_regs_) {
    if (sleigh_off >= cr.sleigh_off && (sleigh_off + size) <= (cr.sleigh_off + cr.size)) {
      return cr.compact_off + static_cast<uint32_t>(sleigh_off - cr.sleigh_off);
    }
  }
  for (const auto& dr : dyn_regs_) {
    if (sleigh_off >= dr.sleigh_off && (sleigh_off + size) <= (dr.sleigh_off + dr.size)) {
      return dr.compact_off + static_cast<uint32_t>(sleigh_off - dr.sleigh_off);
    }
    if (sleigh_off < (dr.sleigh_off + dr.size) && dr.sleigh_off < (sleigh_off + size)) {
      throw std::runtime_error("EvalRegLayout partially overlapping dynamic register access (sleigh_off=" +
                               std::to_string(sleigh_off) + ", size=" + std::to_string(size) + ")");
    }
  }
  const uint32_t off = dynamic_reg_cursor_;
  if (size > reg_buf_size_ || off > reg_buf_size_ - size) {
    throw std::runtime_error("EvalRegLayout register buffer exhausted (sleigh_off=" + std::to_string(sleigh_off) +
                             ", size=" + std::to_string(size) + ")");
  }
  dynamic_reg_cursor_ += size;
  dyn_regs_.push_back(CompactReg{"", sleigh_off, size, off});
  return off;
}

uint32_t EvalRegLayout::run_limit_for_reg(uint64_t at, uint32_t max_len) const {
  if (max_len <= 1) return 1;
  for (const auto& cr : compact_regs_) {
    if (at >= cr.compact_off && at < static_cast<uint64_t>(cr.compact_off) + cr.size) {
      const uint32_t rem = static_cast<uint32_t>((static_cast<uint64_t>(cr.compact_off) + cr.size) - at);
      return std::min(max_len, rem);
    }
  }
  for (const auto& dr : dyn_regs_) {
    if (at >= dr.compact_off && at < static_cast<uint64_t>(dr.compact_off) + dr.size) {
      const uint32_t rem = static_cast<uint32_t>((static_cast<uint64_t>(dr.compact_off) + dr.size) - at);
      return std::min(max_len, rem);
    }
  }
  return 1;
}

// ---------------------------------------------------------------------------
// EvalStateView
// ---------------------------------------------------------------------------

EvalStateView::EvalStateView(const EvalState& state, const WalkPathMeta& meta, const OverlayMap& overlay,
                             const EvalRegLayout& layout, const ConcolicOptions& opts,
                             const std::vector<MemoryArenaSpec>& arenas, VA pc_va, ValueGraph* graph,
                             std::function<std::optional<uint64_t>(ValueId)> sym_const_resolver, VA from_va)
    : state_(state),
      meta_(meta),
      overlay_(overlay),
      layout_(layout),
      opts_(opts),
      arenas_(arenas),
      pc_va_(pc_va),
      graph_(graph),
      sym_const_resolver_(std::move(sym_const_resolver)),
      from_va_(from_va) {}

std::optional<uint8_t> EvalStateView::read_byte(VA va) const {
  const EvalCell c = state_.mem_cell(va);
  if (c.kind == EvalCell::Known) return c.byte;
  if (c.kind == EvalCell::Part || c.kind == EvalCell::Opaque) return std::nullopt;
  return read_base_overlay_byte(overlay_, opts_, arenas_, va, meta_.writable_image_invalidated,
                                meta_.constant_memory_invalidated);
}

std::optional<uint64_t> EvalStateView::read_reg(const std::string& name) const {
  auto slot = layout_.find_reg(name);
  if (!slot || slot->second == 0 || slot->second > 8) return std::nullopt;
  if (auto cv = state_.read_known_reg(slot->first, slot->second)) return cv;
  if (graph_ && sym_const_resolver_) {
    if (auto vid = state_.read_reg(*graph_, slot->first, slot->second)) {
      return sym_const_resolver_(*vid);
    }
  }
  return std::nullopt;
}

std::optional<uint64_t> EvalStateView::read_mem(VA va, uint32_t size) const {
  if (size == 0 || size > 8 || UINT64_MAX - va < size - 1) return std::nullopt;
  uint64_t val = 0;
  bool all_known = true;
  for (uint32_t i = 0; i < size; ++i) {
    auto b = read_byte(va + i);
    if (!b) {
      all_known = false;
      break;
    }
    val |= static_cast<uint64_t>(*b) << (i * 8u);
  }
  if (all_known) return val;
  if (graph_ && sym_const_resolver_) {
    if (auto vid = state_.read_mem(*graph_, va, size)) {
      return sym_const_resolver_(*vid);
    }
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// EvalWalkEnv
// ---------------------------------------------------------------------------

EvalWalkEnv::EvalWalkEnv(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh, OverlayMap overlay,
                         ConcolicOptions opts, BlockCacheMap& shared_block_cache)
    : image_(image),
      disasm_(disasm),
      sleigh_(&sleigh),
      overlay_(std::move(overlay)),
      opts_(std::move(opts)),
      arch_(image.arch()),
      ptr_bytes_(arch_ptr_size(image.arch())),
      ptr_bits_(arch_ptr_size(image.arch()) * 8u),
      block_cache_(&shared_block_cache) {
  opts_.normalize_for_arch(arch_);
  entry_abi_layout_ = compute_entry_abi_layout(arch_, opts_);
  layout_.init(arch_, *sleigh_);
  init_iat_and_bounds();
  init_arenas();
}

void EvalWalkEnv::init_iat_and_bounds() {
  populate_iat_bindings(image_, synth_imports_, iat_imports_);
  image_lo_ = image_.image_base();
  image_hi_ = image_.image_end();
  for (const auto& sec : image_.sections()) {
    uint64_t end = sec.va + std::max<uint64_t>(sec.virtual_size, sec.raw_size);
    end = (end + 0xFFFULL) & ~0xFFFULL;
    if (has_perm(sec.perm, MemPerm::Exec)) {
      exec_ranges_.emplace_back(sec.va, end);
    }
  }
}

void EvalWalkEnv::init_arenas() {
  arenas_ = opts_.memory.arenas;
  stack_arena_end_ = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
  stack_alloca_idx_ = -1;
  if (opts_.fresh_stack && opts_.stack_base < stack_arena_end_) {
    for (size_t i = 0; i < arenas_.size(); ++i) {
      if (arenas_[i].size > 0 && opts_.stack_base >= arenas_[i].base_va &&
          stack_arena_end_ <= arenas_[i].base_va + arenas_[i].size) {
        stack_alloca_idx_ = static_cast<int>(i);
        break;
      }
    }
    if (stack_alloca_idx_ < 0) {
      stack_alloca_idx_ = static_cast<int>(arenas_.size());
      arenas_.push_back(MemoryArenaSpec{"karyo_cstack", opts_.stack_base, stack_arena_end_ - opts_.stack_base});
    }
  }
}

void EvalWalkEnv::update_for_resume(const OverlayMap& overlay, const std::optional<ConcolicOptions>& updated_options) {
  overlay_ = overlay;
  summary_cache_.clear();
  leaf_inline_cache_.clear();
  if (updated_options) {
    const ConcolicOptions& u = *updated_options;
    if (u.abi != opts_.abi) {
      throw std::invalid_argument("ConcolicExplorer::resume: cannot change FuncAbiSpec across resume");
    }
    opts_.call_boundary = u.call_boundary;
    opts_.node_key = u.node_key;
    opts_.budgets = u.budgets;
    opts_.post_opt = u.post_opt;
    opts_.fork_policy = u.fork_policy;
    opts_.memory.writable_image_unknown = u.memory.writable_image_unknown;
    opts_.memory.symbolic_store_invalidates_writable = u.memory.symbolic_store_invalidates_writable;
    opts_.memory.symbolic_store_invalidates_stack = u.memory.symbolic_store_invalidates_stack;
    opts_.indirect = u.indirect;
    opts_.concrete_tsc = u.concrete_tsc;
    opts_.concrete_cpuid = u.concrete_cpuid;
  }
}

void EvalWalkEnv::record_auto_bound_symbol(const CallEffect& eff, VA target) {
  record_auto_bound_symbol(eff.symbol_name, target);
}

void EvalWalkEnv::record_auto_bound_symbol(const std::string& sym_str, VA target) {
  const llvm::StringRef sym(sym_str);
  if (sym.empty() || sym.starts_with(intrinsics::kSymIatPrefix) || sym.starts_with(intrinsics::kSymVaPrefix)) {
    return;
  }
  auto_bound_syms_[sym_str] = target;
}

bool EvalWalkEnv::is_caller_stack_va(VA va, uint32_t sz) const {
  if (!opts_.fresh_stack || sz == 0 || va > UINT64_MAX - sz) return false;
  const VA caller_lo = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
  const VA caller_hi = opts_.stack_top + 0x200ULL;
  return va >= caller_lo && (va + sz) <= caller_hi;
}

bool EvalWalkEnv::is_teb_va(VA va, uint32_t sz) const {
  if (opts_.teb_base == 0 || sz == 0 || va > UINT64_MAX - sz) return false;
  return va >= opts_.teb_base && (va + sz) <= (opts_.teb_base + 0x2000ULL);
}

int EvalWalkEnv::find_arena_index(VA va, uint32_t sz) const {
  if (sz == 0) return -1;
  for (size_t i = 0; i < arenas_.size(); ++i) {
    if (arenas_[i].size > 0 && va >= arenas_[i].base_va && (va - arenas_[i].base_va) <= arenas_[i].size &&
        sz <= arenas_[i].size - (va - arenas_[i].base_va)) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

bool EvalWalkEnv::is_exec_code_va(VA va) const {
  return in_va_ranges(va, exec_ranges_) && overlay_.is_mapped(va, 1);
}

bool EvalWalkEnv::is_immutable_constant_range(VA va, uint32_t sz) const {
  if (sz == 0 || va > UINT64_MAX - sz) return false;
  const VA end_va = va + sz;
  if (opts_.fresh_stack) {
    const VA stk_guard_hi = (UINT64_MAX - stack_arena_end_ >= 0x200ULL) ? (stack_arena_end_ + 0x200ULL) : UINT64_MAX;
    if (va < stk_guard_hi && end_va > opts_.stack_base) return false;
  }
  for (const auto& ar : arenas_) {
    if (ar.size == 0) continue;
    const VA a_hi = (UINT64_MAX - ar.base_va < ar.size) ? UINT64_MAX : (ar.base_va + ar.size);
    if (va < a_hi && end_va > ar.base_va) return false;
  }
  for (uint32_t i = 0; i < sz; ++i) {
    MemoryMutability mut = MemoryMutability::Mutable;
    auto b = overlay_.read_byte(va + i, &mut);
    if (!b || mut != MemoryMutability::Constant) return false;
  }
  return true;
}

std::optional<uint64_t> EvalWalkEnv::read_constant_image(VA va, unsigned bytes) const {
  if (bytes == 0 || bytes > 8 || va > UINT64_MAX - bytes) return std::nullopt;
  uint64_t val = 0;
  for (unsigned i = 0; i < bytes; ++i) {
    MemoryMutability mut = MemoryMutability::Mutable;
    auto b = overlay_.read_byte(va + i, &mut);
    if (!b || mut != MemoryMutability::Constant) return std::nullopt;
    val |= static_cast<uint64_t>(*b) << (i * 8u);
  }
  if (bytes == ptr_bytes_) {
    if (auto reloc_tgt = image_.read_relocated_va_at(va, bytes); reloc_tgt && *reloc_tgt == val) {
      record_reloc_va(*reloc_tgt);
    }
  }
  return val;
}

std::optional<uint8_t> EvalWalkEnv::read_base_image_byte(VA va, bool writable_invalidated,
                                                         bool constant_invalidated) const {
  auto b = read_base_overlay_byte(overlay_, opts_, arenas_, va, writable_invalidated, constant_invalidated);
  if (b) {
    if (auto reloc_tgt = image_.read_relocated_va_at(va, ptr_bytes_)) {
      if (auto cur_val = overlay_.read_uint(va, ptr_bytes_); cur_val && *cur_val == *reloc_tgt) {
        record_reloc_va(*reloc_tgt);
      }
    }
  }
  return b;
}

std::optional<uint64_t> EvalWalkEnv::read_concrete_mem_u64(const EvalState& state, const WalkPathMeta& meta, VA va,
                                                           uint32_t size) const {
  if (size == 0 || size > 8 || UINT64_MAX - va < size - 1) return std::nullopt;
  uint64_t val = 0;
  for (uint32_t i = 0; i < size; ++i) {
    const EvalCell c = state.mem_cell(va + i);
    uint8_t byte = 0;
    if (c.kind == EvalCell::Known) {
      byte = c.byte;
    } else if (c.kind == EvalCell::Unset) {
      auto b = read_base_image_byte(va + i, meta.writable_image_invalidated, meta.constant_memory_invalidated);
      if (!b) return std::nullopt;
      byte = *b;
    } else {
      return std::nullopt;
    }
    val |= static_cast<uint64_t>(byte) << (i * 8u);
  }
  return val;
}

const CachedBlock& EvalWalkEnv::get_or_lift_block(VA start_va) {
  auto it = block_cache_->find(start_va);
  if (it != block_cache_->end()) return *it->second;

  auto cb_ptr = std::make_shared<CachedBlock>();
  CachedBlock& cb = *cb_ptr;
  cb.start_va = start_va;
  VA cur = start_va;
  constexpr size_t kMaxBlockInsns = 256;

  for (size_t i = 0; i < kMaxBlockInsns; ++i) {
    if (auto u32 = overlay_.read_uint(cur, 4); u32 && *u32 == 0) {
      break;
    }
    auto di = disasm_.decode_one(overlay_, cur);
    if (!di || di->length == 0) break;

    CachedInsn ci;
    ci.dis = *di;
    {
      std::vector<VA> insn_relocs;
      collect_insn_reloc_vas(ci.dis, &image_, image_lo_, image_hi_, insn_relocs);
      for (VA rva : insn_relocs) {
        record_reloc_va(rva);
      }
    }
    ci.special = classify_special_insn(*di);
    if (ci.special == SpecialInsnKind::Trap || ci.special == SpecialInsnKind::FastFail) {
      cb.insns.push_back(std::move(ci));
      break;
    }
    if (ci.special == SpecialInsnKind::ShadowStackNoop || ci.special == SpecialInsnKind::Mfence ||
        ci.special == SpecialInsnKind::Lfence || ci.special == SpecialInsnKind::Sfence) {
      ci.pcode.va = cur;
      ci.pcode.length = di->length;
    } else if (ci.special == SpecialInsnKind::None) {
      if (di->operands.size() == 1 && is_x86_setcc_mnemonic(di->mnemonic)) {
        ci.is_setcc = true;
      }
      try {
        ci.pcode = sleigh_->lift_insn(overlay_, cur);
      } catch (const std::exception&) {
        if (di->is_branch || di->is_call || di->is_ret) {
          ci.special = SpecialInsnKind::Trap;
          cb.insns.push_back(std::move(ci));
          break;
        }
        ci.special = SpecialInsnKind::SysInsn;
        ci.pcode.va = cur;
        ci.pcode.length = di->length;
      }
    }

    const bool term = di->is_branch || di->is_call || di->is_ret;
    cur += di->length;
    cb.insns.push_back(std::move(ci));
    if (term) break;
  }

  if (!cb.insns.empty()) {
    std::vector<PCodeInsn*> pcode_insns;
    pcode_insns.reserve(cb.insns.size());
    for (auto& ci : cb.insns) {
      if (ci.special == SpecialInsnKind::None) {
        pcode_insns.push_back(&ci.pcode);
      } else if (ci.special != SpecialInsnKind::ShadowStackNoop) {
        if (!pcode_insns.empty()) {
          eliminate_dead_pcode_ops(pcode_insns, layout_.flag_sleigh_offsets(), /*flags_live_at_exit=*/true);
          pcode_insns.clear();
        }
      }
    }
    if (!pcode_insns.empty()) {
      eliminate_dead_pcode_ops(pcode_insns, layout_.flag_sleigh_offsets(), /*flags_live_at_exit=*/true);
    }
    for (auto& ci : cb.insns) {
      if (ci.special == SpecialInsnKind::None) {
        ci.atomic_plan = analyze_locked_atomic(ci.pcode, *sleigh_);
      }
      if (!cb.has_indirect_transfer) {
        for (const auto& op : ci.pcode.ops) {
          const auto opc = static_cast<ghidra::OpCode>(op.opcode);
          if (opc == ghidra::CPUI_BRANCHIND || opc == ghidra::CPUI_RETURN) {
            cb.has_indirect_transfer = true;
            break;
          }
        }
      }
    }
    cb.valid = true;
  }

  return *block_cache_->emplace(start_va, std::move(cb_ptr)).first->second;
}

bool EvalWalkEnv::is_security_check_cookie(VA target) const {
  const auto cookie_opt = image_.security_cookie_va();
  if (!cookie_opt || *cookie_opt == 0 || !overlay_.is_mapped(target, 1)) return false;

  auto ins1 = disasm_.decode_one(overlay_, target);
  if (!ins1 || ins1->length == 0 || ins1->mnemonic != "cmp" || ins1->mem_target != *cookie_opt ||
      ins1->operands.size() != 2) {
    return false;
  }
  const std::string expected_reg = (arch_ == Arch::X86_64) ? "rcx" : "ecx";
  const bool has_cookie_reg =
      (ins1->operands[0].type == "reg" && ins1->operands[0].reg == expected_reg && ins1->operands[1].type == "mem") ||
      (ins1->operands[1].type == "reg" && ins1->operands[1].reg == expected_reg && ins1->operands[0].type == "mem");
  if (!has_cookie_reg) return false;

  auto ins2 = disasm_.decode_one(overlay_, target + ins1->length);
  return ins2 && ins2->is_branch && ins2->is_conditional && ins2->mnemonic == "jnz";
}

bool EvalWalkEnv::is_auto_inline_leaf(VA target) {
  const uint32_t max_n = opts_.call_boundary.auto_inline_max_insns;
  if (max_n == 0 || !overlay_.is_mapped(target, 1)) return false;
  if (auto it = leaf_inline_cache_.find(target); it != leaf_inline_cache_.end()) {
    return it->second;
  }
  bool ok = false;
  VA cur = target;
  for (uint32_t i = 0; i < max_n; ++i) {
    auto ins = disasm_.decode_one(overlay_, cur);
    if (!ins || ins->length == 0) break;
    if (ins->is_ret) {
      ok = true;
      break;
    }
    if (ins->is_call || ins->is_branch || ins->is_indirect || ins->mnemonic == "syscall" ||
        ins->mnemonic == "sysenter" || ins->mnemonic == "int" || ins->mnemonic == "int3" || ins->mnemonic == "ud2") {
      break;
    }
    cur += ins->length;
  }
  leaf_inline_cache_.emplace(target, ok);
  return ok;
}

void EvalWalkEnv::record_unknown_iat_if_needed(const IATImportBinding& binding) const {
  const Win32ApiAbiStatus status = classify_win32_api_abi(arch_, binding.name);
  if (status == Win32ApiAbiStatus::Known) return;
  if (unknown_api_vas_.insert(binding.synth_va).second) {
    unknown_apis_.push_back(UnknownApiDiagnostic{
        binding.synth_va,
        binding.iat_va,
        binding.dll,
        binding.name,
        format_unknown_api_diagnostic(arch_, binding.dll, binding.name, binding.synth_va, binding.iat_va, status),
    });
  }
}

void EvalWalkEnv::populate_iat_call_effect(const IATImportBinding& binding, CallEffect& out_eff,
                                           bool record_diagnostic) const {
  populate_iat_effect_base(binding, arch_, out_eff);
  if (is_const_memory_clobbering_api(out_eff.symbol_name)) {
    out_eff.clobber_constant_memory = true;
  }
  if (opts_.call_boundary.noreturn_vas.contains(binding.synth_va) ||
      opts_.call_boundary.noreturn_vas.contains(binding.iat_va)) {
    out_eff.is_noreturn = true;
  }
  if (record_diagnostic) {
    record_unknown_iat_if_needed(binding);
  }
}

void EvalWalkEnv::apply_func_summary(VA target, CallEffect& eff, bool record_diagnostic,
                                     std::vector<std::string>* out_non_abi_inputs) {
  if (!overlay_.is_mapped(target, 1)) {
    eff.clobber_writable_image = true;
    return;
  }
  auto it = summary_cache_.find(target);
  if (it == summary_cache_.end()) {
    it = summary_cache_.emplace(target, summarize_function(disasm_, overlay_, target)).first;
  }
  const FunctionSummary& fs = it->second;
  if (!fs.analyzed) {
    eff.clobber_writable_image = true;
    return;
  }
  if (fs.is_noreturn) eff.is_noreturn = true;
  if (fs.writes_global_memory) eff.clobber_writable_image = true;
  if (arch_ == Arch::X86 && eff.stdcall_pop_bytes == 0 && fs.stdcall_pop_bytes > 0) {
    eff.stdcall_pop_bytes = fs.stdcall_pop_bytes;
  }
  if (!fs.non_abi_input_regs.empty()) {
    if (out_non_abi_inputs) {
      *out_non_abi_inputs = fs.non_abi_input_regs;
    }
    if (record_diagnostic && unknown_api_vas_.insert(target).second) {
      std::ostringstream regs_ss;
      for (size_t i = 0; i < fs.non_abi_input_regs.size(); ++i) {
        if (i > 0) regs_ss << ", ";
        regs_ss << fs.non_abi_input_regs[i];
      }
      std::ostringstream msg;
      msg << "Kept internal callee 'sub_" << std::hex << target << std::dec << "' reads non-ABI input register(s) ["
          << regs_ss.str()
          << "] before writing; standard Win64/x86 call ABI cannot pass them. Inline this callee (widen "
             "internal_ranges / remove from external_ranges) or provide an explicit CallEffect override.";
      std::ostringstream nm;
      nm << "sub_" << std::hex << target;
      unknown_apis_.push_back(UnknownApiDiagnostic{target, 0, "", nm.str(), msg.str()});
    }
  }
}

WalkTargetKind EvalWalkEnv::classify_transfer(const EvalState& state, const WalkPathMeta& meta, bool has_target,
                                              VA target, bool is_call_or_jmp_out, CallEffect& out_eff, VA site_pc,
                                              bool record_auto_bound, bool bypass_defer,
                                              std::optional<bool> record_unknown_api, bool is_fallthrough,
                                              std::vector<std::string>* out_non_abi_inputs) {
  out_eff = CallEffect{};
  out_eff.arity = (arch_ == Arch::X86_64) ? 4 : 2;

  if (!has_target) return WalkTargetKind::IndirectCall;
  if (target == opts_.sentinel_va) return WalkTargetKind::SentinelExit;
  if (opts_.call_boundary.noop_vas.contains(target)) return WalkTargetKind::NoopHelper;
  const VA entry_lo = opts_.entry_va;

  auto fill_fallback_symbol = [&](CallEffect& eff) {
    if (!eff.symbol_name.empty()) return;
    if (auto iit = synth_imports_.find(target); iit != synth_imports_.end()) {
      eff.symbol_name = std::string(intrinsics::kSymIatPrefix) + iit->second.name;
      return;
    }
    std::ostringstream ss;
    ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
    eff.symbol_name = ss.str();
  };

  auto maybe_record_unresolved_iat_effect = [&](const CallEffect& eff) {
    if (!record_unknown_api.value_or(record_auto_bound) || is_call_effect_abi_resolved(arch_, eff)) return;
    if (auto iit = synth_imports_.find(target); iit != synth_imports_.end()) {
      record_unknown_iat_if_needed(iit->second);
      return;
    }
    auto iat_sym = parse_karyo_iat_symbol(eff.symbol_name, Arch::X86_64);
    if (!iat_sym) return;
    if (overlay_.is_mapped(target, 2)) {
      if (auto ins = disasm_.decode_one(overlay_, target); ins && ins->is_branch && !ins->is_conditional &&
                                                           !ins->is_call && ins->is_indirect &&
                                                           ins->mem_target.has_value()) {
        if (auto mit = iat_imports_.find(*ins->mem_target); mit != iat_imports_.end()) {
          record_unknown_iat_if_needed(mit->second);
          return;
        }
      }
    }
    for (const auto& [sva, binding] : synth_imports_) {
      if (binding.name == *iat_sym) {
        record_unknown_iat_if_needed(binding);
        return;
      }
    }
  };

  auto finalize_explicit_effect = [&](CallEffect& eff) {
    fill_fallback_symbol(eff);
    apply_default_win32_abi_to_explicit_effect(arch_, eff);
    if (is_const_memory_clobbering_api(eff.symbol_name)) eff.clobber_constant_memory = true;
    if (opts_.call_boundary.noreturn_vas.contains(target)) eff.is_noreturn = true;
    maybe_record_unresolved_iat_effect(eff);
    if (record_auto_bound) record_auto_bound_symbol(eff, target);
  };

  if (!is_fallthrough && site_pc != 0) {
    if (auto sit = opts_.call_boundary.site_effects.find(site_pc); sit != opts_.call_boundary.site_effects.end()) {
      out_eff = sit->second;
      finalize_explicit_effect(out_eff);
      return WalkTargetKind::ExternalCall;
    }
  }
  if (auto cit = opts_.call_boundary.callee_effects.find(target); cit != opts_.call_boundary.callee_effects.end()) {
    out_eff = cit->second;
    finalize_explicit_effect(out_eff);
    return WalkTargetKind::ExternalCall;
  }

  if (!bypass_defer && opts_.call_boundary.defer_vas.contains(target)) {
    return WalkTargetKind::Deferred;
  }

  if (opts_.call_boundary.auto_noop_security_cookie && target != entry_lo &&
      !opts_.call_boundary.noreturn_vas.contains(target) && is_security_check_cookie(target)) {
    return WalkTargetKind::NoopHelper;
  }

  if (!is_fallthrough && opts_.call_boundary.custom_call_effect_fn) {
    EvalStateView view(state, meta, overlay_, layout_, opts_, arenas_, site_pc, nullptr, {}, site_pc);
    if (auto ce = opts_.call_boundary.custom_call_effect_fn(view, target)) {
      out_eff = std::move(*ce);
      finalize_explicit_effect(out_eff);
      return WalkTargetKind::ExternalCall;
    }
  }

  if (auto iit = synth_imports_.find(target); iit != synth_imports_.end()) {
    populate_iat_call_effect(iit->second, out_eff,
                             /*record_diagnostic=*/record_unknown_api.value_or(record_auto_bound));
    return WalkTargetKind::ExternalCall;
  }

  if (opts_.call_boundary.noreturn_vas.contains(target)) {
    std::ostringstream ss;
    ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
    out_eff.symbol_name = ss.str();
    out_eff.arity = -1;
    out_eff.is_noreturn = true;
    return WalkTargetKind::ExternalCall;
  }

  const VA entry_hi = opts_.call_boundary.entry_end_va;
  const bool in_entry_body = (entry_hi > entry_lo) && (target > entry_lo && target < entry_hi);
  if (is_call_or_jmp_out && target == entry_lo) {
    std::ostringstream ss;
    ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
    out_eff.symbol_name = ss.str();
    const bool has_non_gpr_entry =
        opts_.abi.is_custom() || std::any_of(entry_abi_layout_.params.begin(), entry_abi_layout_.params.end(),
                                             [](const AbiParamSlot& p) { return p.kind != AbiValKind::Gpr; });
    if (has_non_gpr_entry) {
      out_eff.calling_conv = entry_abi_layout_.calling_conv;
      out_eff.param_kinds.clear();
      out_eff.param_kinds.reserve(entry_abi_layout_.params.size());
      for (const AbiParamSlot& p : entry_abi_layout_.params) {
        out_eff.param_kinds.push_back(p.kind);
      }
      out_eff.ret_kind = entry_abi_layout_.ret.kind;
      out_eff.arity = static_cast<int>(out_eff.param_kinds.size());
    } else {
      out_eff.arity = static_cast<int>(opts_.num_args);
    }
    return WalkTargetKind::ExternalCall;
  }

  auto min_matching_span = [](VA va, const std::vector<std::pair<VA, VA>>& ranges) -> std::optional<uint64_t> {
    std::optional<uint64_t> best;
    for (const auto& [lo, hi] : ranges) {
      if (va >= lo && va < hi) {
        const uint64_t span = hi - lo;
        if (!best || span < *best) best = span;
      }
    }
    return best;
  };

  const auto ext_span = min_matching_span(target, opts_.call_boundary.external_ranges);
  const auto int_span = min_matching_span(target, opts_.call_boundary.internal_ranges);

  const bool explicit_internal = in_entry_body || (int_span && (!ext_span || *int_span < *ext_span));
  const bool explicit_external = !in_entry_body && ext_span && (!int_span || *ext_span <= *int_span);

  if (explicit_internal && overlay_.is_mapped(target, 1)) {
    return WalkTargetKind::InternalCode;
  }
  if (explicit_external) {
    std::ostringstream ss;
    ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
    out_eff.symbol_name = ss.str();
    out_eff.arity = -1;
    apply_func_summary(target, out_eff, record_unknown_api.value_or(record_auto_bound), out_non_abi_inputs);
    return WalkTargetKind::ExternalCall;
  }

  if (in_va_ranges(target, exec_ranges_) && overlay_.is_mapped(target, 1)) {
    if (!opts_.call_boundary.internal_ranges.empty()) {
      if (opts_.call_boundary.auto_inline_max_insns > 0 && is_auto_inline_leaf(target)) {
        return WalkTargetKind::InternalCode;
      }
      std::ostringstream ss;
      ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
      out_eff.symbol_name = ss.str();
      out_eff.arity = -1;
      apply_func_summary(target, out_eff, record_unknown_api.value_or(record_auto_bound), out_non_abi_inputs);
      return WalkTargetKind::ExternalCall;
    }
    return WalkTargetKind::InternalCode;
  }
  return WalkTargetKind::IndirectCall;
}

VA EvalWalkEnv::eval_vpc(const EvalState& state, const WalkPathMeta& meta) const {
  if (!opts_.node_key.vpc_expr) return 0;
  EvalStateView view(state, meta, overlay_, layout_, opts_, arenas_, 0);
  return view.eval(*opts_.node_key.vpc_expr).value_or(0);
}

uint64_t EvalWalkEnv::track_rsp_for(VA next_addr, const EvalState& state) const {
  const bool track = opts_.node_key.track_rsp_always || in_va_ranges(next_addr, opts_.node_key.track_rsp_in_ranges);
  if (!track) return 0;
  return state.read_known_reg(layout_.sp_off(), ptr_bytes_).value_or(0);
}

ConcolicNodeKey EvalWalkEnv::make_node_key(const EvalState& state, const WalkPathMeta& meta, VA next_addr, VA cur_vpc,
                                           uint64_t rsp_key, uint32_t split_id, VA from_addr) const {
  ConcolicNodeKey nk;
  nk.addr = next_addr;
  nk.vpc = cur_vpc;
  nk.rsp = rsp_key;
  nk.split_id = split_id;

  EvalStateView view(state, meta, overlay_, layout_, opts_, arenas_, next_addr, nullptr, {}, from_addr);
  uint64_t h = kFnv1aOffset;

  const bool in_disp =
      (opts_.node_key.vpc_expr && cur_vpc == 0) || in_va_ranges(next_addr, opts_.node_key.dispatcher_ranges);

  const auto rsp_opt = state.read_known_reg(layout_.sp_off(), ptr_bytes_);
  if (in_disp && rsp_opt && opts_.node_key.dispatcher_stack_window > 0 && *rsp_opt >= opts_.stack_base &&
      *rsp_opt <= stack_arena_end_) {
    const uint64_t rsp = *rsp_opt;
    const uint64_t hi = std::min<uint64_t>(rsp + opts_.node_key.dispatcher_stack_window, opts_.stack_top);
    const uint64_t aligned = (rsp + (ptr_bytes_ - 1u)) & ~static_cast<uint64_t>(ptr_bytes_ - 1u);
    for (uint64_t a = aligned; a <= hi; a += ptr_bytes_) {
      if (auto v = view.read_mem(a, ptr_bytes_)) {
        const bool keep = opts_.node_key.dispatcher_stack_value_ranges.empty()
                              ? (*v >= image_lo_ && *v < image_hi_)
                              : in_va_ranges(*v, opts_.node_key.dispatcher_stack_value_ranges);
        if (keep) {
          nk.disp_stack_vals.emplace_back(a, *v);
          h ^= a;
          h *= kFnv1aPrime;
          h ^= *v;
          h *= kFnv1aPrime;
        }
      }
    }
  }

  if (opts_.node_key.hash_call_stack) {
    std::vector<VA> active_frames;
    for (const auto& frame : meta.call_stack) {
      if (frame.sp_at_push != 0) {
        if (rsp_opt && *rsp_opt > frame.sp_at_push) continue;
        auto slot_val = view.read_mem(frame.sp_at_push, ptr_bytes_);
        if (!slot_val || *slot_val != frame.ret_va) continue;
      }
      active_frames.push_back(frame.ret_va);
    }
    if (!active_frames.empty()) {
      nk.call_stack = std::move(active_frames);
      for (VA frame_ret : nk.call_stack) {
        h ^= frame_ret;
        h *= kFnv1aPrime;
      }
    } else if (rsp_opt && nk.disp_stack_vals.empty()) {
      if (auto tos = view.read_mem(*rsp_opt, ptr_bytes_)) {
        const bool is_exec_code =
            (in_va_ranges(*tos, exec_ranges_) && overlay_.is_mapped(*tos, 1)) ||
            (!opts_.call_boundary.internal_ranges.empty() && in_va_ranges(*tos, opts_.call_boundary.internal_ranges));
        if (is_exec_code) {
          nk.has_tos = true;
          nk.tos = *tos;
          h ^= *tos;
          h *= kFnv1aPrime;
        }
      }
    }
  }

  for (uint32_t idx = 0; idx < opts_.node_key.key_exprs.size(); ++idx) {
    const auto& ke = opts_.node_key.key_exprs[idx];
    if (!ke) continue;
    if (auto kv = view.eval(*ke)) {
      nk.key_expr_vals.emplace_back(idx, *kv);
      h ^= *kv;
      h *= kFnv1aPrime;
    }
  }

  if (meta.branch_tag != 0) {
    nk.branch_tag = meta.branch_tag;
    h ^= static_cast<uint64_t>(meta.branch_tag) * 0x9e3779b97f4a7c15ULL;
    h *= kFnv1aPrime;
  }

  if (!opts_.node_key.hash_regs_in_ranges.empty()) {
    for (const auto& cr : layout_.compact_regs()) {
      if (cr.size != ptr_bytes_ || cr.name == layout_.sp_name()) continue;
      if (auto rv = state.read_known_reg(cr.compact_off, ptr_bytes_)) {
        if (in_va_ranges(*rv, opts_.node_key.hash_regs_in_ranges)) {
          nk.reg_range_vals.emplace_back(cr.compact_off, *rv);
          h ^= (static_cast<uint64_t>(cr.compact_off) << 48) ^ *rv;
          h *= kFnv1aPrime;
        }
      }
    }
  }

  if (opts_.node_key.custom_key_fn) {
    h = opts_.node_key.custom_key_fn(view, next_addr, h);
    nk.has_custom_key = true;
    nk.custom_key = h;
  }
  nk.state_hash = h;
  return nk;
}

std::optional<int> EvalWalkEnv::x64_max_stack_args_for(VA target) const {
  if (arch_ != Arch::X86_64) return std::nullopt;
  auto it = summary_cache_.find(target);
  if (it == summary_cache_.end() || !it->second.analyzed) return std::nullopt;
  return it->second.x64_max_stack_args;
}

namespace {

int effective_max_inferred_call_arity(const ConcolicOptions& opts) {
  return (opts.call_boundary.max_inferred_call_arity > 0)
             ? static_cast<int>(
                   std::min<uint32_t>(opts.call_boundary.max_inferred_call_arity, static_cast<uint32_t>(kMaxCallArity)))
             : kMaxCallArity;
}

std::optional<int> bound_tail_stack_args(std::optional<int> max_stack_args, bool is_tail_sentinel, Arch arch,
                                         uint32_t num_args, int x86_reg_arg_count) {
  if (!is_tail_sentinel) return max_stack_args;
  const int reg_args = (arch == Arch::X86_64) ? 4 : x86_reg_arg_count;
  const int enclosing_max = (num_args > static_cast<uint32_t>(reg_args))
                                ? static_cast<int>(std::min<uint32_t>(num_args - static_cast<uint32_t>(reg_args),
                                                                      static_cast<uint32_t>(kMaxCallArity)))
                                : 0;
  return max_stack_args ? std::min(*max_stack_args, enclosing_max) : enclosing_max;
}

}  // namespace

int EvalWalkEnv::infer_stack_arity(const EvalState& state, VA sp_at_call, int min_arity,
                                   std::optional<int> max_stack_args, bool allow_opaque_slots) const {
  const int max_arity = effective_max_inferred_call_arity(opts_);
  auto has_slot = [&](VA slot_va, uint32_t width) -> bool {
    return allow_opaque_slots ? state.has_written_mem(slot_va, width) : state.has_defined_mem(slot_va, width);
  };
  if (arch_ == Arch::X86_64) {
    int arity = std::min(max_arity, std::max(4, min_arity));
    if (sp_at_call == 0 || max_arity <= 4) return arity;
    const int arity_cap =
        max_stack_args ? std::min<int>(max_arity, 4 + std::clamp(*max_stack_args, 0, kMaxCallArity)) : max_arity;
    for (int a = arity; a < arity_cap; ++a) {
      const uint64_t off = 0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL;
      if (UINT64_MAX - sp_at_call < off) break;
      const VA slot_va = sp_at_call + off;
      if (opts_.fresh_stack && (UINT64_MAX - slot_va < 8ULL || slot_va + 8ULL > opts_.stack_top)) break;
      if (!has_slot(slot_va, 8)) break;
      arity = a + 1;
    }
    return arity;
  }
  int arity = std::min(max_arity, std::max(0, min_arity));
  if (sp_at_call == 0) return arity;
  const uint64_t ptr_mask = (ptr_bits_ >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ptr_bits_) - 1u);
  const int arity_cap = max_stack_args ? std::min<int>(max_arity, std::max(0, *max_stack_args)) : max_arity;
  for (int a = arity; a < arity_cap; ++a) {
    const uint64_t off = 0x04ULL + static_cast<uint64_t>(a) * 4ULL;
    if (sp_at_call > ptr_mask || ptr_mask - sp_at_call < off) break;
    const VA slot_va = sp_at_call + off;
    if (opts_.fresh_stack && (ptr_mask - slot_va < 4ULL || slot_va + 4ULL > opts_.stack_top)) break;
    if (!has_slot(slot_va, 4)) break;
    arity = a + 1;
  }
  return arity;
}

EvalWalkEnv::CallAbiPlan EvalWalkEnv::resolve_external_call_plan(const CallEffect& eff, const EvalState& state,
                                                                 VA sp_at_call, const CallAbiPlan* existing,
                                                                 std::optional<int> max_stack_args,
                                                                 bool is_tail_sentinel) const {
  CallAbiPlan plan;
  plan.arity = eff.param_kinds.empty() ? eff.arity : static_cast<int>(eff.param_kinds.size());
  plan.stdcall_pop = eff.stdcall_pop_bytes;
  const CallingConv eff_cc = (arch_ == Arch::X86 && eff.is_variadic && eff.calling_conv != CallingConv::VectorCall)
                                 ? CallingConv::Cdecl
                                 : eff.calling_conv;
  plan.calling_conv = eff_cc;
  plan.ret_kind = eff.ret_kind.value_or(AbiValKind::Gpr);
  plan.ret_explicit = eff.ret_kind.has_value();
  const int max_inferred = effective_max_inferred_call_arity(opts_);

  if (arch_ == Arch::X86) {
    map_x86_calling_conv(eff_cc, llvm::CallingConv::C, plan.stdcall_pop, plan.llvm_cc, plan.x86_reg_arg_count);
  } else if (eff_cc == CallingConv::VectorCall) {
    plan.llvm_cc = llvm::CallingConv::X86_VectorCall;
  }

  const bool reuse_existing = !eff.is_variadic && existing != nullptr && eff_cc == CallingConv::Auto &&
                              eff.stdcall_pop_bytes == 0 && eff.param_kinds.empty() && !eff.ret_kind.has_value();

  if (reuse_existing) {
    plan.arity = existing->arity;
    plan.param_kinds = existing->param_kinds;
    plan.ret_kind = existing->ret_kind;
    plan.ret_explicit = existing->ret_explicit;
    plan.calling_conv = existing->calling_conv;
    plan.llvm_cc = existing->llvm_cc;
    if (arch_ == Arch::X86) {
      plan.x86_reg_arg_count = existing->x86_reg_arg_count;
      plan.stdcall_pop = existing->stdcall_pop;
    }
  } else if (!eff.param_kinds.empty()) {
    plan.param_kinds = eff.param_kinds;
    plan.arity = static_cast<int>(eff.param_kinds.size());
    const ResolvedAbiLayout abi_layout =
        resolve_abi_layout(arch_, eff_cc, plan.param_kinds, plan.ret_kind, eff.is_variadic, /*strict_x64_cc=*/true);
    plan.llvm_cc = abi_layout.llvm_cc;
    if (arch_ == Arch::X86) {
      if (is_x86_callee_cleanup_cc(plan.llvm_cc)) {
        plan.stdcall_pop = abi_layout.stack_arg_bytes;
      } else if (eff_cc == CallingConv::Auto && plan.stdcall_pop > 0 &&
                 plan.stdcall_pop == abi_layout.stack_arg_bytes) {
        plan.llvm_cc = llvm::CallingConv::X86_StdCall;
      } else if (plan.llvm_cc == llvm::CallingConv::C) {
        plan.stdcall_pop = 0;
      }
    }
    return plan;
  } else if (plan.arity < 0) {
    if (arch_ == Arch::X86 &&
        reconcile_x86_stack_pop_arity(plan.llvm_cc, plan.stdcall_pop, plan.x86_reg_arg_count, plan.arity)) {
      // `plan.arity` determined from x86 stack-cleanup bytes or 0-pop callee-cleanup convention.
    } else {
      const bool callee_summarized_stack = (arch_ == Arch::X86_64 && max_stack_args.has_value());
      const auto bounded_max =
          bound_tail_stack_args(max_stack_args, is_tail_sentinel, arch_, opts_.num_args, plan.x86_reg_arg_count);
      const int inferred_stack_cap =
          (arch_ == Arch::X86_64) ? std::max(0, max_inferred - 4) : std::max(0, max_inferred - plan.x86_reg_arg_count);
      const int effective_max = bounded_max ? std::min(*bounded_max, inferred_stack_cap) : inferred_stack_cap;
      plan.arity =
          std::min(max_inferred, infer_stack_arity(state, sp_at_call, arch_ == Arch::X86_64 ? 4 : 0, effective_max,
                                                   /*allow_opaque_slots=*/callee_summarized_stack) +
                                     plan.x86_reg_arg_count);
      plan.arity_inferred = true;
    }
  } else if (plan.arity > kMaxCallArity) {
    plan.arity = kMaxCallArity;
  }

  if (arch_ == Arch::X86 && !reuse_existing && plan.stdcall_pop > 0) {
    reconcile_x86_stack_pop_arity(plan.llvm_cc, plan.stdcall_pop, plan.x86_reg_arg_count, plan.arity);
  }

  if (arch_ == Arch::X86) {
    if (!reuse_existing) {
      finalize_x86_calling_conv(eff_cc, plan.arity, /*allow_synth_pop=*/eff.arity >= 0, plan.stdcall_pop, plan.llvm_cc,
                                plan.x86_reg_arg_count);
    }
    if (plan.llvm_cc == llvm::CallingConv::C) {
      plan.stdcall_pop = 0;
    }
  }
  if (plan.param_kinds.empty() && plan.arity > 0) {
    plan.param_kinds.assign(static_cast<size_t>(plan.arity), AbiValKind::Gpr);
  }
  validate_abi_signature(arch_, llvm_cc_to_calling_conv(plan.llvm_cc), plan.param_kinds, plan.ret_kind, eff.is_variadic,
                         /*strict_x64_cc=*/false);
  return plan;
}

EvalWalkEnv::CallAbiPlan EvalWalkEnv::resolve_indirect_call_plan(int arity, const CallEffect* eff_override,
                                                                 const EvalState& state, VA sp_at_call,
                                                                 bool is_tail_sentinel) const {
  CallAbiPlan plan;
  plan.arity =
      (eff_override && !eff_override->param_kinds.empty()) ? static_cast<int>(eff_override->param_kinds.size()) : arity;
  plan.stdcall_pop = eff_override ? eff_override->stdcall_pop_bytes : 0;
  const CallingConv eff_cc =
      !eff_override
          ? CallingConv::Auto
          : ((arch_ == Arch::X86 && eff_override->is_variadic && eff_override->calling_conv != CallingConv::VectorCall)
                 ? CallingConv::Cdecl
                 : eff_override->calling_conv);
  plan.calling_conv = eff_cc;
  plan.ret_kind = (eff_override && eff_override->ret_kind) ? *eff_override->ret_kind : AbiValKind::Gpr;
  plan.ret_explicit = (eff_override && eff_override->ret_kind.has_value());
  const int max_inferred = effective_max_inferred_call_arity(opts_);

  if (arch_ == Arch::X86 && eff_override) {
    map_x86_calling_conv(eff_cc, llvm::CallingConv::C, plan.stdcall_pop, plan.llvm_cc, plan.x86_reg_arg_count);
  } else if (arch_ == Arch::X86_64 && eff_cc == CallingConv::VectorCall) {
    plan.llvm_cc = llvm::CallingConv::X86_VectorCall;
  }

  if (eff_override && !eff_override->param_kinds.empty()) {
    plan.param_kinds = eff_override->param_kinds;
    plan.arity = static_cast<int>(plan.param_kinds.size());
    const ResolvedAbiLayout abi_layout =
        resolve_abi_layout(arch_, eff_cc, plan.param_kinds, plan.ret_kind, eff_override->is_variadic,
                           /*strict_x64_cc=*/true);
    plan.llvm_cc = abi_layout.llvm_cc;
    if (arch_ == Arch::X86) {
      if (is_x86_callee_cleanup_cc(plan.llvm_cc)) {
        plan.stdcall_pop = abi_layout.stack_arg_bytes;
      } else if (eff_cc == CallingConv::Auto && plan.stdcall_pop > 0 &&
                 plan.stdcall_pop == abi_layout.stack_arg_bytes) {
        plan.llvm_cc = llvm::CallingConv::X86_StdCall;
      } else if (plan.llvm_cc == llvm::CallingConv::C) {
        plan.stdcall_pop = 0;
      }
    }
    return plan;
  }

  if (eff_override && eff_override->arity >= 0) {
    plan.arity = std::min(eff_override->arity, kMaxCallArity);
    if (arch_ == Arch::X86 && plan.stdcall_pop > 0) {
      reconcile_x86_stack_pop_arity(plan.llvm_cc, plan.stdcall_pop, plan.x86_reg_arg_count, plan.arity);
    }
  } else if (plan.arity < 0 && arch_ == Arch::X86) {
    if (!reconcile_x86_stack_pop_arity(plan.llvm_cc, plan.stdcall_pop, plan.x86_reg_arg_count, plan.arity)) {
      const auto bounded_max =
          bound_tail_stack_args(std::nullopt, is_tail_sentinel, arch_, opts_.num_args, plan.x86_reg_arg_count);
      const int inferred_stack_cap = std::max(0, max_inferred - plan.x86_reg_arg_count);
      const int effective_max = bounded_max ? std::min(*bounded_max, inferred_stack_cap) : inferred_stack_cap;
      plan.arity =
          std::min(max_inferred, infer_stack_arity(state, sp_at_call, 0, effective_max) + plan.x86_reg_arg_count);
      plan.arity_inferred = true;
    }
  } else if (arch_ == Arch::X86_64) {
    const auto bounded_max =
        bound_tail_stack_args(std::nullopt, is_tail_sentinel, arch_, opts_.num_args, plan.x86_reg_arg_count);
    const int inferred_stack_cap = std::max(0, max_inferred - 4);
    const int effective_max = bounded_max ? std::min(*bounded_max, inferred_stack_cap) : inferred_stack_cap;
    plan.arity = std::min(max_inferred, infer_stack_arity(state, sp_at_call, plan.arity, effective_max));
    plan.arity_inferred = true;
  } else {
    plan.arity = std::max(0, plan.arity);
  }

  if (arch_ == Arch::X86) {
    if (eff_override) {
      finalize_x86_calling_conv(eff_cc, plan.arity, /*allow_synth_pop=*/(eff_override->arity >= 0), plan.stdcall_pop,
                                plan.llvm_cc, plan.x86_reg_arg_count);
    }
    if (plan.llvm_cc == llvm::CallingConv::C) {
      plan.stdcall_pop = 0;
    }
  }
  if (plan.param_kinds.empty() && plan.arity > 0) {
    plan.param_kinds.assign(static_cast<size_t>(plan.arity), AbiValKind::Gpr);
  }
  validate_abi_signature(arch_, llvm_cc_to_calling_conv(plan.llvm_cc), plan.param_kinds, plan.ret_kind,
                         eff_override ? eff_override->is_variadic : false, /*strict_x64_cc=*/false);
  return plan;
}

}  // namespace karyo::concolic
