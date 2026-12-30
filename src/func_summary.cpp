#include <karyo/func_summary.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <cctype>
#include <cstdint>
#include <cstring>
#include <deque>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo {

namespace {

std::string to_upper(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

std::optional<VA> resolve_tail_jump_target(const InstructionInfo& ins, const OverlayMap& mem, Arch arch) {
  if (!ins.is_branch || ins.is_conditional) return std::nullopt;
  if (ins.direct_target) {
    if (mem.is_mapped(*ins.direct_target, 1)) return *ins.direct_target;
    return std::nullopt;
  }
  if (!ins.is_indirect || !ins.mem_target || ins.operands.empty()) return std::nullopt;
  const auto& op0 = ins.operands[0];
  if (op0.type != "mem" || !op0.index_reg.empty()) return std::nullopt;
  std::string base_u = to_upper(op0.base_reg);
  if (!base_u.empty() && base_u != "RIP" && base_u != "EIP") return std::nullopt;

  const size_t ptr_bytes = (arch == Arch::X86_64) ? 8 : 4;
  if (!mem.is_constant(*ins.mem_target, ptr_bytes)) return std::nullopt;
  auto raw = mem.read(*ins.mem_target, ptr_bytes);
  if (!raw || raw->size() != ptr_bytes) return std::nullopt;
  VA target = 0;
  if (ptr_bytes == 8) {
    uint64_t v = 0;
    std::memcpy(&v, raw->data(), 8);
    target = v;
  } else {
    uint32_t v = 0;
    std::memcpy(&v, raw->data(), 4);
    target = v;
  }
  if (target == 0 || !mem.is_mapped(target, 1)) return std::nullopt;
  return target;
}

struct SpTrack {
  int64_t delta = 0;
  bool unknown = false;
  bool pivoted = false;
  std::optional<int64_t> bp_delta;
};

bool is_sp_alias(std::string_view reg_u, Arch arch) {
  return canonical_gpr(reg_u, arch) == sp_reg_name(arch);
}

bool is_bp_alias(std::string_view reg_u, Arch arch) {
  return canonical_gpr(reg_u, arch) == ((arch == Arch::X86_64) ? "RBP" : "EBP");
}

void step_sp_delta(const Disassembler& disasm, const InstructionInfo& ins, Arch arch, SpTrack& sp) {
  const int64_t ptr_bytes = static_cast<int64_t>(arch_ptr_size(arch));
  const std::string_view sp_canon = sp_reg_name(arch);
  const std::string_view bp_canon = (arch == Arch::X86_64) ? "RBP" : "EBP";
  const std::string mn = to_upper(ins.mnemonic);

  auto has_opsize16_prefix = [&]() -> bool {
    for (uint8_t b : ins.raw_bytes) {
      if (b == 0x66) return true;
      if (b == 0xF0 || b == 0xF2 || b == 0xF3 || b == 0x26 || b == 0x2E || b == 0x36 || b == 0x3E || b == 0x64 ||
          b == 0x65 || b == 0x67) {
        continue;
      }
      if (arch == Arch::X86_64 && (b & 0xF0) == 0x40) continue;
      break;
    }
    return false;
  };

  auto push_pop_width = [&]() -> int64_t { return has_opsize16_prefix() ? 2 : ptr_bytes; };

  if (mn == "PUSH") {
    if (!sp.unknown) sp.delta -= push_pop_width();
    return;
  }
  if (mn == "POP") {
    if (!ins.operands.empty() && ins.operands[0].type == "reg") {
      if (is_sp_alias(ins.operands[0].reg, arch)) {
        sp.unknown = true;
        sp.pivoted = true;
        return;
      }
      if (is_bp_alias(ins.operands[0].reg, arch)) {
        sp.bp_delta = std::nullopt;
      }
    }
    if (!sp.unknown) sp.delta += push_pop_width();
    return;
  }
  if (mn == "PUSHF") {
    if (!sp.unknown) sp.delta -= 2;
    return;
  }
  if (mn == "POPF") {
    if (!sp.unknown) sp.delta += 2;
    return;
  }
  if (mn == "PUSHFD") {
    if (!sp.unknown) sp.delta -= 4;
    return;
  }
  if (mn == "POPFD") {
    if (!sp.unknown) sp.delta += 4;
    return;
  }
  if (mn == "PUSHFQ") {
    if (!sp.unknown) sp.delta -= 8;
    return;
  }
  if (mn == "POPFQ") {
    if (!sp.unknown) sp.delta += 8;
    return;
  }
  if (mn == "PUSHA") {
    if (!sp.unknown) sp.delta -= 16;
    return;
  }
  if (mn == "POPA") {
    if (!sp.unknown) sp.delta += 16;
    sp.bp_delta = std::nullopt;
    return;
  }
  if (mn == "PUSHAD") {
    if (!sp.unknown) sp.delta -= 32;
    return;
  }
  if (mn == "POPAD") {
    if (!sp.unknown) sp.delta += 32;
    sp.bp_delta = std::nullopt;
    return;
  }
  if (ins.is_call || mn == "ENTER" || mn == "INT" || mn == "SYSCALL" || mn == "SYSENTER" || mn == "IRET" ||
      mn == "IRETD" || mn == "IRETQ") {
    sp.unknown = true;
    sp.bp_delta = std::nullopt;
    return;
  }
  if (mn == "LEAVE") {
    if (sp.bp_delta.has_value()) {
      sp.delta = *sp.bp_delta + ptr_bytes;
      sp.unknown = false;
      sp.pivoted = false;
    } else {
      sp.unknown = true;
    }
    sp.bp_delta = std::nullopt;
    return;
  }

  // Track frame-pointer saves (`mov rbp, rsp`) and restores (`mov rsp, rbp`) cleanly.
  if (mn == "MOV" && ins.operands.size() == 2 && ins.operands[0].type == "reg" && ins.operands[1].type == "reg") {
    const std::string_view dst_c = canonical_gpr(ins.operands[0].reg, arch);
    const std::string_view src_c = canonical_gpr(ins.operands[1].reg, arch);
    const uint16_t ptr_bits = static_cast<uint16_t>(ptr_bytes * 8);
    if (dst_c == bp_canon && src_c == sp_canon && ins.operands[0].size_bits == ptr_bits &&
        ins.operands[1].size_bits == ptr_bits) {
      sp.bp_delta = (sp.unknown || sp.pivoted) ? std::nullopt : std::optional<int64_t>(sp.delta);
      return;
    }
    if (dst_c == sp_canon && src_c == bp_canon && ins.operands[0].size_bits == ptr_bits &&
        ins.operands[1].size_bits == ptr_bits) {
      if (sp.bp_delta.has_value()) {
        sp.delta = *sp.bp_delta;
        sp.unknown = false;
        sp.pivoted = false;
      } else {
        sp.unknown = true;
        sp.pivoted = true;
      }
      return;
    }
  }

  // Any other write to RBP/EBP invalidates tracked frame-pointer offset.
  for (const auto& op : ins.operands) {
    if (op.type == "reg" && (op.access == "write" || op.access == "readwrite") && is_bp_alias(op.reg, arch)) {
      sp.bp_delta = std::nullopt;
    }
  }
  for (const std::string& imp : disasm.implicit_written_regs(ins.raw_bytes.data(), ins.raw_bytes.size())) {
    if (is_bp_alias(imp, arch)) {
      sp.bp_delta = std::nullopt;
    }
  }

  if (!ins.operands.empty() && ins.operands[0].type == "reg" &&
      (ins.operands[0].access == "write" || ins.operands[0].access == "readwrite")) {
    const std::string dst_u = to_upper(ins.operands[0].reg);
    if (is_sp_alias(dst_u, arch)) {
      const bool full_sp = (dst_u == sp_canon);
      if (full_sp && ins.operands.size() >= 2) {
        if (!sp.unknown && (mn == "SUB" || mn == "ADD") && ins.operands[1].type == "imm") {
          int64_t imm = ins.operands[1].signed_imm;
          sp.delta += (mn == "ADD") ? imm : -imm;
          return;
        }
        if (!sp.unknown && mn == "LEA" && ins.operands[1].type == "mem" && ins.operands[1].index_reg.empty()) {
          std::string base_u = to_upper(ins.operands[1].base_reg);
          if (base_u == sp_canon) {
            sp.delta += ins.operands[1].disp;
            return;
          }
        }
        if (mn == "AND" && ins.operands[1].type == "imm") {
          const int64_t mask = ins.operands[1].signed_imm;
          sp.unknown = true;
          if (!(mask < 0 && mask >= -4096)) {
            sp.pivoted = true;
          }
          return;
        }
      }
      sp.unknown = true;
      sp.pivoted = true;
      return;
    }
  }
  for (const auto& op : ins.operands) {
    if (op.type == "reg" && (op.access == "write" || op.access == "readwrite") && is_sp_alias(op.reg, arch)) {
      sp.unknown = true;
      sp.pivoted = true;
      return;
    }
  }
  for (const std::string& imp : disasm.implicit_written_regs(ins.raw_bytes.data(), ins.raw_bytes.size())) {
    if (is_sp_alias(imp, arch)) {
      sp.unknown = true;
      sp.pivoted = true;
      return;
    }
  }
}

bool is_implicit_global_mem_write(const InstructionInfo& ins, const std::string& mn) {
  if (mn == "STOSB" || mn == "STOSW" || mn == "STOSD" || mn == "STOSQ" || mn == "MOVSB" || mn == "MOVSW" ||
      mn == "MOVSQ" || mn == "INSB" || mn == "INSW" || mn == "INSD" || mn == "MASKMOVQ" || mn == "MASKMOVDQU" ||
      mn == "VMASKMOVDQU" || mn == "FXSAVE" || mn == "FXSAVE64" || mn == "XSAVE" || mn == "XSAVE64" ||
      mn == "XSAVEOPT" || mn == "XSAVEOPT64" || mn == "XSAVEC" || mn == "XSAVEC64" || mn == "XSAVES" ||
      mn == "XSAVES64") {
    return true;
  }
  if (mn == "MOVSD" && (ins.operands.empty() || ins.operands[0].type == "mem")) {
    return true;
  }
  return false;
}

}  // namespace

FunctionSummary summarize_function(const Disassembler& disasm, const OverlayMap& mem, VA entry_va, size_t max_blocks) {
  FunctionSummary sum;
  sum.entry_va = entry_va;
  if (!mem.is_mapped(entry_va, 1)) return sum;

  const Arch arch = disasm.arch();
  const std::string_view sp_canon = sp_reg_name(arch);
  const std::string_view bp_canon = (arch == Arch::X86_64) ? "RBP" : "EBP";
  std::unordered_set<std::string> clobbered;
  bool has_return = false;
  bool saw_explicit_trap = false;
  bool has_non_trap_exit = false;
  bool has_unresolved_ind = false;
  bool has_unfollowed_exit = false;
  bool any_truncated = false;
  std::optional<uint32_t> consistent_ret_pop;
  bool pop_conflict = false;
  std::optional<uint32_t> observed_ret_pop;
  bool observed_pop_conflict = false;
  bool unknown_x64_caller_stack = false;
  int max_x64_stack_args = 0;
  size_t total_insns = 0;
  bool saw_call = false;
  bool saw_page_stride_imm = false;
  bool saw_mem_probe_test = false;
  bool any_sp_pivoted = false;

  auto is_noreturn_trap = [](const InstructionInfo& ins) -> bool {
    std::string mn = to_upper(ins.mnemonic);
    if (mn == "UD2" || mn == "HLT") return true;
    if (mn == "INT" && !ins.operands.empty() && ins.operands[0].type == "imm" && ins.operands[0].imm == 0x29) {
      return true;
    }
    return false;
  };

  constexpr int kMaxTailDepth = 4;
  std::vector<std::pair<VA, int>> work;
  std::unordered_set<VA> visited_entries;
  std::unordered_map<VA, uint16_t> tail_entry_def;
  uint16_t read_before_write_mask = 0;
  work.emplace_back(entry_va, 0);
  visited_entries.insert(entry_va);
  tail_entry_def[entry_va] = 0;

  for (size_t wi = 0; wi < work.size(); ++wi) {
    auto [cur_entry, depth] = work[wi];
    CFG cfg = disasm.build_cfg(mem, cur_entry, {}, max_blocks);
    if (cfg.blocks.empty()) {
      if (wi == 0) return sum;
      has_unfollowed_exit = true;
      has_non_trap_exit = true;
      continue;
    }
    sum.analyzed = true;
    if (cfg.budget_truncated) any_truncated = true;
    if (wi == 0) {
      if (auto ebit = cfg.blocks.find(entry_va); ebit != cfg.blocks.end() && ebit->second.instructions.size() == 1) {
        if (auto tt = resolve_tail_jump_target(ebit->second.instructions[0], mem, arch)) {
          sum.thunk_target = *tt;
        }
      }
    }

    std::unordered_map<VA, SpTrack> entry_sp;
    std::deque<VA> sp_q;
    entry_sp[cur_entry] = SpTrack{};
    sp_q.push_back(cur_entry);
    std::unordered_map<VA, SpTrack> exit_sp;
    while (!sp_q.empty()) {
      VA bva = sp_q.front();
      sp_q.pop_front();
      auto bit = cfg.blocks.find(bva);
      if (bit == cfg.blocks.end()) continue;
      SpTrack cur_sp = entry_sp[bva];
      for (const auto& ins : bit->second.instructions) {
        step_sp_delta(disasm, ins, arch, cur_sp);
      }
      exit_sp[bva] = cur_sp;
      for (VA succ : bit->second.successors) {
        auto sit = entry_sp.find(succ);
        if (sit == entry_sp.end()) {
          entry_sp[succ] = cur_sp;
          sp_q.push_back(succ);
        } else {
          bool changed = false;
          if (!sit->second.unknown && (cur_sp.unknown || sit->second.delta != cur_sp.delta)) {
            sit->second.unknown = true;
            changed = true;
          }
          if (!sit->second.pivoted && cur_sp.pivoted) {
            sit->second.pivoted = true;
            changed = true;
          }
          if (sit->second.bp_delta.has_value() && sit->second.bp_delta != cur_sp.bp_delta) {
            sit->second.bp_delta = std::nullopt;
            changed = true;
          }
          if (changed) {
            sp_q.push_back(succ);
          }
        }
      }
    }

    // Track volatile non-parameter and register-parameter GPRs read before being defined on
    // entry-reachable paths (including across followed tail-jump thunks, implicit register reads,
    // and width/CMOV guards). Bits 0..2 = non-ABI regs; bits 3..6 = ABI param regs.
    auto tracked_bit = [&](std::string_view canon) -> uint16_t {
      if (arch == Arch::X86_64) {
        if (canon == "RAX") return 1u << 0;
        if (canon == "R10") return 1u << 1;
        if (canon == "R11") return 1u << 2;
        if (canon == "RCX") return 1u << 3;
        if (canon == "RDX") return 1u << 4;
        if (canon == "R8") return 1u << 5;
        if (canon == "R9") return 1u << 6;
      } else {
        if (canon == "EAX") return 1u << 0;
        if (canon == "ECX") return 1u << 3;
        if (canon == "EDX") return 1u << 4;
      }
      return 0;
    };
    auto is_full_tracked_reg = [&](const std::string& raw_reg) -> uint16_t {
      const std::string u = to_upper(raw_reg);
      if (arch == Arch::X86_64) {
        if (u == "RAX" || u == "EAX") return 1u << 0;
        if (u == "R10" || u == "R10D") return 1u << 1;
        if (u == "R11" || u == "R11D") return 1u << 2;
        if (u == "RCX" || u == "ECX") return 1u << 3;
        if (u == "RDX" || u == "EDX") return 1u << 4;
        if (u == "R8" || u == "R8D") return 1u << 5;
        if (u == "R9" || u == "R9D") return 1u << 6;
      } else {
        if (u == "EAX") return 1u << 0;
        if (u == "ECX") return 1u << 3;
        if (u == "EDX") return 1u << 4;
      }
      return 0;
    };
    const uint16_t all_tracked_mask = (arch == Arch::X86_64) ? 0x007Fu : 0x0019u;
    auto step_tracked_writes = [&](const InstructionInfo& ins, const std::string& mn, uint16_t& cur_def) -> bool {
      if (ins.is_call || mn == "SYSCALL" || mn == "SYSENTER" || mn == "INT") {
        cur_def = all_tracked_mask;
        return true;
      }
      if (mn.rfind("CMOV", 0) == 0) {
        return false;  // Conditional write does not unconditionally define the register.
      }
      for (const auto& op : ins.operands) {
        if (op.type == "reg" && (op.access == "write" || op.access == "readwrite") && op.size_bits >= 32) {
          cur_def |= is_full_tracked_reg(op.reg);
        }
      }
      for (const std::string& imp_reg : disasm.implicit_written_regs(ins.raw_bytes.data(), ins.raw_bytes.size())) {
        cur_def |= is_full_tracked_reg(imp_reg);
      }
      return false;
    };

    std::unordered_map<VA, uint16_t> entry_def;
    std::unordered_map<VA, uint16_t> exit_def;
    std::deque<VA> def_q;
    const uint16_t init_def = tail_entry_def.contains(cur_entry) ? tail_entry_def[cur_entry] : 0;
    entry_def[cur_entry] = init_def;
    def_q.push_back(cur_entry);
    while (!def_q.empty()) {
      VA bva = def_q.front();
      def_q.pop_front();
      auto bit = cfg.blocks.find(bva);
      if (bit == cfg.blocks.end()) continue;
      uint16_t cur_def = entry_def[bva];
      for (const auto& ins : bit->second.instructions) {
        std::string mn = to_upper(ins.mnemonic);
        if (step_tracked_writes(ins, mn, cur_def)) break;
      }
      exit_def[bva] = cur_def;
      for (VA succ : bit->second.successors) {
        auto sit = entry_def.find(succ);
        if (sit == entry_def.end()) {
          entry_def[succ] = cur_def;
          def_q.push_back(succ);
        } else {
          const uint16_t joined = static_cast<uint16_t>(sit->second & cur_def);
          if (joined != sit->second) {
            sit->second = joined;
            def_q.push_back(succ);
          }
        }
      }
    }
    for (const auto& [bva, def_in] : entry_def) {
      auto bit = cfg.blocks.find(bva);
      if (bit == cfg.blocks.end()) continue;
      uint16_t cur_def = def_in;
      for (const auto& ins : bit->second.instructions) {
        std::string mn = to_upper(ins.mnemonic);
        if (ins.is_ret || mn == "RET" || mn == "RETN" || mn == "RETF" || mn == "RETFD" || mn == "RETFQ") {
          break;
        }
        const bool self_zero = (mn == "XOR" || mn == "SUB" || mn == "PXOR" || mn == "XORPS" || mn == "XORPD") &&
                               ins.operands.size() == 2 && ins.operands[0].type == "reg" &&
                               ins.operands[1].type == "reg" &&
                               to_upper(ins.operands[0].reg) == to_upper(ins.operands[1].reg);
        if (!self_zero) {
          for (const auto& op : ins.operands) {
            if (op.type == "reg" && (op.access == "read" || op.access == "readwrite")) {
              const uint16_t b = tracked_bit(canonical_gpr(op.reg, arch));
              if (b && !(cur_def & b)) read_before_write_mask |= b;
            } else if (op.type == "mem") {
              if (!op.base_reg.empty()) {
                const uint16_t b = tracked_bit(canonical_gpr(op.base_reg, arch));
                if (b && !(cur_def & b)) read_before_write_mask |= b;
              }
              if (!op.index_reg.empty()) {
                const uint16_t b = tracked_bit(canonical_gpr(op.index_reg, arch));
                if (b && !(cur_def & b)) read_before_write_mask |= b;
              }
            }
          }
          for (const std::string& imp_r : disasm.implicit_read_regs(ins.raw_bytes.data(), ins.raw_bytes.size())) {
            const uint16_t b = tracked_bit(canonical_gpr(imp_r, arch));
            if (b && !(cur_def & b)) read_before_write_mask |= b;
          }
        }
        if (step_tracked_writes(ins, mn, cur_def)) break;
      }
    }

    for (const auto& [bva, bb] : cfg.blocks) {
      bool resolved_tail_jmp = false;
      if (!bb.instructions.empty() && bb.successors.empty() && !bb.is_return_block && depth < kMaxTailDepth) {
        if (auto tail_tgt = resolve_tail_jump_target(bb.instructions.back(), mem, arch)) {
          auto spit = exit_sp.find(bva);
          bool sp_clean =
              (spit != exit_sp.end() && !spit->second.unknown && !spit->second.pivoted && spit->second.delta == 0);
          if (!cfg.blocks.contains(*tail_tgt)) {
            if (sp_clean) {
              resolved_tail_jmp = true;
              const uint16_t out_def = exit_def.contains(bva) ? exit_def[bva] : 0;
              if (visited_entries.insert(*tail_tgt).second) {
                tail_entry_def[*tail_tgt] = out_def;
                work.emplace_back(*tail_tgt, depth + 1);
              }
            } else {
              pop_conflict = true;
              has_unfollowed_exit = true;
            }
          }
        }
      }

      if (bb.is_return_block) {
        has_return = true;
        has_non_trap_exit = true;
      }
      if (bb.has_indirect_branch && !resolved_tail_jmp) {
        has_unresolved_ind = true;
        has_non_trap_exit = true;
      }
      if (!bb.instructions.empty()) {
        const auto& last = bb.instructions.back();
        if (last.is_branch && !last.is_indirect && !resolved_tail_jmp) {
          if (last.direct_target && !cfg.blocks.contains(*last.direct_target)) {
            has_non_trap_exit = true;
            has_unfollowed_exit = true;
          }
          if (last.is_conditional && !cfg.blocks.contains(last.va + last.length)) {
            has_non_trap_exit = true;
            has_unfollowed_exit = true;
          }
        }
      }
      if (!bb.instructions.empty() && bb.successors.empty() && !bb.is_return_block && !resolved_tail_jmp) {
        if (is_noreturn_trap(bb.instructions.back())) {
          saw_explicit_trap = true;
        } else {
          has_non_trap_exit = true;
          has_unfollowed_exit = true;
        }
      }

      SpTrack inst_sp = entry_sp[bva];
      for (const auto& ins : bb.instructions) {
        ++total_insns;
        sum.end_va = std::max(sum.end_va, ins.va + ins.length);
        std::string mn = to_upper(ins.mnemonic);
        if (ins.is_call) saw_call = true;
        if (arch == Arch::X86) {
          if (mn == "SUB" || mn == "CMP" || mn == "ADD") {
            for (const auto& op : ins.operands) {
              if (op.type == "imm" && op.imm == 0x1000ULL) saw_page_stride_imm = true;
            }
          } else if (mn == "TEST" || mn == "OR") {
            for (const auto& op : ins.operands) {
              if (op.type == "mem") saw_mem_probe_test = true;
            }
          }
        }

        if (ins.is_ret || mn == "RET" || mn == "RETN" || mn == "RETF" || mn == "RETFD" || mn == "RETFQ") {
          const bool is_far_ret = (mn == "RETF" || mn == "RETFD" || mn == "RETFQ");
          uint32_t pop_b = 0;
          if (!ins.operands.empty() && ins.operands[0].type == "imm") {
            pop_b = static_cast<uint32_t>(ins.operands[0].imm);
          }
          if (!is_far_ret) {
            if (!observed_ret_pop.has_value()) {
              observed_ret_pop = pop_b;
            } else if (*observed_ret_pop != pop_b) {
              observed_pop_conflict = true;
            }
          } else {
            observed_pop_conflict = true;
          }
          if (is_far_ret || inst_sp.unknown || inst_sp.pivoted || inst_sp.delta != 0) {
            pop_conflict = true;
            if (arch == Arch::X86_64) unknown_x64_caller_stack = true;
          } else {
            if (!consistent_ret_pop.has_value()) {
              consistent_ret_pop = pop_b;
            } else if (*consistent_ret_pop != pop_b) {
              pop_conflict = true;
            }
          }
          continue;
        }

        if (ins.is_call || mn == "SYSCALL" || mn == "SYSENTER" || mn == "INT" || mn == "ENTER" || mn == "IRET" ||
            mn == "IRETD" || mn == "IRETQ") {
          if (arch == Arch::X86_64) unknown_x64_caller_stack = true;
          if (ins.is_call || mn == "SYSCALL" || mn == "SYSENTER" || mn == "INT") {
            sum.writes_global_memory = true;
            for (const char* g_raw : state_gpr_order(arch)) {
              if (std::string_view(g_raw) != sp_canon) clobbered.insert(g_raw);
            }
          }
        } else if (is_implicit_global_mem_write(ins, mn) ||
                   (inst_sp.pivoted && (mn == "PUSH" || mn == "PUSHF" || mn == "PUSHFD" || mn == "PUSHFQ" ||
                                        mn == "PUSHA" || mn == "PUSHAD"))) {
          sum.writes_global_memory = true;
        }

        // Fail closed on any x86-64 SP/BP aliasing into another GPR (e.g. `mov r11, rsp`, `push rsp`,
        // `lea r11, [rsp+...]`, or reading `[rbp+...]` after `rbp` was derived from `rsp` without a
        // known concrete delta), or taking the address of home/arg space (`lea dst, [rsp + >= 0]`).
        if (arch == Arch::X86_64 && !unknown_x64_caller_stack) {
          const bool is_sp_self_update = !ins.operands.empty() && ins.operands[0].type == "reg" &&
                                         is_sp_alias(ins.operands[0].reg, arch) &&
                                         (mn == "SUB" || mn == "ADD" || mn == "AND" || mn == "LEA");
          const bool is_tracked_bp_save =
              mn == "MOV" && ins.operands.size() == 2 && ins.operands[0].type == "reg" &&
              ins.operands[1].type == "reg" && canonical_gpr(ins.operands[0].reg, arch) == bp_canon &&
              canonical_gpr(ins.operands[1].reg, arch) == sp_canon && ins.operands[0].size_bits == 64 &&
              ins.operands[1].size_bits == 64 && !inst_sp.unknown && !inst_sp.pivoted;
          if (!is_sp_self_update && !is_tracked_bp_save) {
            for (const auto& op : ins.operands) {
              if (op.type == "reg" && (op.access == "read" || op.access == "readwrite") && is_sp_alias(op.reg, arch)) {
                unknown_x64_caller_stack = true;
                break;
              }
            }
          }
          const bool is_tracked_bp_restore =
              mn == "MOV" && ins.operands.size() == 2 && ins.operands[0].type == "reg" &&
              ins.operands[1].type == "reg" && canonical_gpr(ins.operands[0].reg, arch) == sp_canon &&
              canonical_gpr(ins.operands[1].reg, arch) == bp_canon && ins.operands[0].size_bits == 64 &&
              ins.operands[1].size_bits == 64 && inst_sp.bp_delta.has_value();
          // Fail closed if a frame-pointer RBP is copied/read into another GPR (e.g. `mov r11, rbp`)
          // or if RBP is used as a memory base when its delta is unknown.
          if (!unknown_x64_caller_stack && inst_sp.bp_delta.has_value() && !is_tracked_bp_restore) {
            for (const auto& op : ins.operands) {
              if (op.type == "reg" && (op.access == "read" || op.access == "readwrite") && is_bp_alias(op.reg, arch)) {
                unknown_x64_caller_stack = true;
                break;
              }
            }
          }
          if (!unknown_x64_caller_stack) {
            for (const auto& op : ins.operands) {
              if (op.type != "mem") continue;
              if (is_sp_alias(op.index_reg, arch) || is_bp_alias(op.index_reg, arch) ||
                  (!inst_sp.bp_delta.has_value() && is_bp_alias(op.base_reg, arch))) {
                unknown_x64_caller_stack = true;
                break;
              }
            }
          }
          // Account for implicit `[RSP]`/`[RBP]` reads performed by stack-popping instructions.
          if (!unknown_x64_caller_stack) {
            if (mn == "LEAVE") {
              if (!inst_sp.bp_delta.has_value() || inst_sp.pivoted) {
                unknown_x64_caller_stack = true;
              } else if (*inst_sp.bp_delta + 8 > 0x28) {
                const int64_t slots = ((*inst_sp.bp_delta + 8 - 0x28) + 7) / 8;
                if (slots > 32) {
                  unknown_x64_caller_stack = true;
                } else {
                  max_x64_stack_args = std::max<int>(max_x64_stack_args, static_cast<int>(slots));
                }
              }
            } else if (mn == "POP" || mn == "POPF" || mn == "POPFD" || mn == "POPFQ" || mn == "POPA" || mn == "POPAD") {
              if (inst_sp.unknown || inst_sp.pivoted) {
                unknown_x64_caller_stack = true;
              } else {
                int64_t pop_bytes = 8;
                if (mn == "POPF") pop_bytes = 2;
                else if (mn == "POPFD") pop_bytes = 4;
                else if (mn == "POPA") pop_bytes = 16;
                else if (mn == "POPAD") pop_bytes = 32;
                else if (mn == "POP" && !ins.operands.empty() && ins.operands[0].size_bits > 0) {
                  pop_bytes = std::max<int64_t>(1, (ins.operands[0].size_bits + 7) / 8);
                }
                if (inst_sp.delta + pop_bytes > 0x28) {
                  const int64_t slots = ((inst_sp.delta + pop_bytes - 0x28) + 7) / 8;
                  if (slots > 32) {
                    unknown_x64_caller_stack = true;
                  } else {
                    max_x64_stack_args = std::max<int>(max_x64_stack_args, static_cast<int>(slots));
                  }
                }
              }
            } else if (mn == "PUSH" || mn == "PUSHF" || mn == "PUSHFD" || mn == "PUSHFQ" || mn == "PUSHA" ||
                       mn == "PUSHAD") {
              if (inst_sp.unknown || inst_sp.pivoted) {
                unknown_x64_caller_stack = true;
              } else if (inst_sp.delta > 0x28) {
                const int64_t slots = ((inst_sp.delta - 0x28) + 7) / 8;
                if (slots > 32) {
                  unknown_x64_caller_stack = true;
                } else {
                  max_x64_stack_args = std::max<int>(max_x64_stack_args, static_cast<int>(slots));
                }
              }
            }
          }
        }

        for (const auto& op : ins.operands) {
          if (arch == Arch::X86_64 && op.type == "mem" && !unknown_x64_caller_stack) {
            const std::string base_u = to_upper(op.base_reg);
            const bool base_is_sp = is_sp_alias(base_u, arch);
            const bool base_is_bp = is_bp_alias(base_u, arch) && inst_sp.bp_delta.has_value();
            if (base_is_sp || base_is_bp) {
              if (inst_sp.unknown || inst_sp.pivoted || !op.index_reg.empty()) {
                unknown_x64_caller_stack = true;
              } else {
                const int64_t entry_off = (base_is_sp ? inst_sp.delta : *inst_sp.bp_delta) + op.disp;
                if (mn == "LEA") {
                  const bool dst_is_sp =
                      !ins.operands.empty() && ins.operands[0].type == "reg" && is_sp_alias(ins.operands[0].reg, arch);
                  if (!dst_is_sp) {
                    // Fail closed whenever an address derived from RSP/RBP is materialized into a
                    // general-purpose register (covers both varargs home-space `lea rax, [rsp+8]`
                    // and frame-base copies `lea r11, [rsp-0x40]; mov rax, [r11+0x68]`).
                    unknown_x64_caller_stack = true;
                  }
                } else if (op.size_bits == 0) {
                  // Unsized stack memory operation (e.g., `fxrstor [rsp+...]`) fails closed.
                  unknown_x64_caller_stack = true;
                } else {
                  const int64_t access_bytes = std::max<int64_t>(1, (op.size_bits + 7) / 8);
                  // `POP [rsp + disp]` increments RSP by `access_bytes` before computing the EA.
                  const int64_t adj_off = entry_off + ((mn == "POP" && base_is_sp) ? access_bytes : 0);
                  if (adj_off + access_bytes > 0x28) {
                    const int64_t rel_end = (adj_off + access_bytes) - 0x28;
                    const int64_t slots = (rel_end + 7) / 8;
                    if (slots > 32) {
                      unknown_x64_caller_stack = true;
                    } else {
                      max_x64_stack_args = std::max<int>(max_x64_stack_args, static_cast<int>(slots));
                    }
                  }
                }
              }
            }
          }
          bool is_write = (op.access == "write" || op.access == "readwrite");
          if (!is_write) continue;
          if (op.type == "mem") {
            std::string base_u = to_upper(op.base_reg);
            std::string seg_u = to_upper(op.segment);
            bool stack_only = (!inst_sp.pivoted && base_u == sp_canon && op.index_reg.empty() &&
                               (seg_u.empty() || seg_u == "SS" || seg_u == "DS"));
            if (!stack_only) {
              sum.writes_global_memory = true;
            }
          } else if (op.type == "reg") {
            std::string_view g = canonical_gpr(op.reg, arch);
            if (!g.empty()) clobbered.emplace(g);
          }
        }
        for (const std::string& imp_reg : disasm.implicit_written_regs(ins.raw_bytes.data(), ins.raw_bytes.size())) {
          std::string_view g = canonical_gpr(imp_reg, arch);
          if (!g.empty()) clobbered.emplace(g);
        }

        step_sp_delta(disasm, ins, arch, inst_sp);
        if (inst_sp.pivoted) any_sp_pivoted = true;
      }
    }
  }

  if (arch == Arch::X86_64) {
    if (read_before_write_mask & (1u << 0)) sum.non_abi_input_regs.emplace_back("RAX");
    if (read_before_write_mask & (1u << 1)) sum.non_abi_input_regs.emplace_back("R10");
    if (read_before_write_mask & (1u << 2)) sum.non_abi_input_regs.emplace_back("R11");
    if (read_before_write_mask & (1u << 3)) sum.abi_input_regs.emplace_back("RCX");
    if (read_before_write_mask & (1u << 4)) sum.abi_input_regs.emplace_back("RDX");
    if (read_before_write_mask & (1u << 5)) sum.abi_input_regs.emplace_back("R8");
    if (read_before_write_mask & (1u << 6)) sum.abi_input_regs.emplace_back("R9");
  } else {
    if (read_before_write_mask & (1u << 0)) sum.non_abi_input_regs.emplace_back("EAX");
    if (read_before_write_mask & (1u << 3)) sum.abi_input_regs.emplace_back("ECX");
    if (read_before_write_mask & (1u << 4)) sum.abi_input_regs.emplace_back("EDX");
  }

  if (arch == Arch::X86 && observed_ret_pop.has_value() && !observed_pop_conflict) {
    sum.observed_ret_pop = *observed_ret_pop;
  }

  const bool incomplete = any_truncated || has_unresolved_ind || has_unfollowed_exit;
  sum.complete = !incomplete;

  if (arch == Arch::X86 && sum.complete && total_insns > 0 && total_insns <= 48 && !saw_call &&
      (read_before_write_mask & (1u << 0)) != 0 && saw_page_stride_imm && saw_mem_probe_test && any_sp_pivoted &&
      sum.observed_ret_pop.value_or(0) == 0) {
    sum.is_chkstk_probe = true;
  }

  if (arch == Arch::X86_64) {
    if (sum.analyzed) sum.inferred_calling_conv = "win64";
  } else if (sum.observed_ret_pop.has_value() && !sum.is_chkstk_probe) {
    const bool reads_ecx = (read_before_write_mask & (1u << 3)) != 0;
    const bool reads_edx = (read_before_write_mask & (1u << 4)) != 0;
    if (reads_edx) {
      sum.inferred_calling_conv = "fastcall";
    } else if (reads_ecx) {
      sum.inferred_calling_conv = "thiscall";
    } else if (*sum.observed_ret_pop > 0) {
      sum.inferred_calling_conv = "stdcall";
    } else {
      sum.inferred_calling_conv = "cdecl";
    }
  }

  if (incomplete) {
    sum.is_noreturn = false;
    sum.writes_global_memory = true;
    sum.stdcall_pop_bytes = 0;
    sum.has_consistent_ret_pop = false;
    sum.regs_preserved.clear();
    for (const char* g_raw : state_gpr_order(arch)) {
      sum.regs_written.emplace_back(g_raw);
    }
    return sum;
  }

  sum.is_noreturn = !has_return && saw_explicit_trap && !has_non_trap_exit;
  if (arch == Arch::X86 && consistent_ret_pop.has_value() && !pop_conflict) {
    sum.stdcall_pop_bytes = *consistent_ret_pop;
    sum.has_consistent_ret_pop = true;
  }
  if (arch == Arch::X86_64 && !unknown_x64_caller_stack) {
    sum.x64_max_stack_args = max_x64_stack_args;
  }

  for (const char* g_raw : state_gpr_order(arch)) {
    std::string g(g_raw);
    if (!clobbered.contains(g)) {
      sum.regs_preserved.push_back(std::move(g));
    } else {
      sum.regs_written.push_back(std::move(g));
    }
  }
  return sum;
}

}  // namespace karyo
