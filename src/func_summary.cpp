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
};

void step_sp_delta(const InstructionInfo& ins, int64_t ptr_bytes, SpTrack& sp) {
  if (sp.unknown) return;
  std::string mn = to_upper(ins.mnemonic);
  if (mn == "PUSH" || mn == "PUSHF" || mn == "PUSHFD" || mn == "PUSHFQ") {
    sp.delta -= ptr_bytes;
    return;
  }
  if (mn == "POP" || mn == "POPF" || mn == "POPFD" || mn == "POPFQ") {
    sp.delta += ptr_bytes;
    return;
  }
  if (mn == "PUSHAD" || mn == "PUSHA") {
    sp.delta -= ptr_bytes * 8;
    return;
  }
  if (mn == "POPAD" || mn == "POPA") {
    sp.delta += ptr_bytes * 8;
    return;
  }
  if (ins.is_call || mn == "LEAVE") {
    sp.unknown = true;
    return;
  }
  if (ins.operands.size() >= 2 && ins.operands[0].type == "reg") {
    std::string dst_u = to_upper(ins.operands[0].reg);
    if (dst_u == "RSP" || dst_u == "ESP") {
      if ((mn == "SUB" || mn == "ADD") && ins.operands[1].type == "imm") {
        int64_t imm = ins.operands[1].signed_imm;
        sp.delta += (mn == "ADD") ? imm : -imm;
        return;
      }
      if (mn == "LEA" && ins.operands[1].type == "mem" && ins.operands[1].index_reg.empty()) {
        std::string base_u = to_upper(ins.operands[1].base_reg);
        if (base_u == "RSP" || base_u == "ESP") {
          sp.delta += ins.operands[1].disp;
          return;
        }
      }
      sp.unknown = true;
      return;
    }
  }
  for (const auto& op : ins.operands) {
    if (op.type == "reg" && (op.access == "write" || op.access == "readwrite")) {
      std::string r_u = to_upper(op.reg);
      if (r_u == "RSP" || r_u == "ESP") {
        sp.unknown = true;
        return;
      }
    }
  }
}

}  // namespace

FunctionSummary summarize_function(const Disassembler& disasm, const OverlayMap& mem, VA entry_va, size_t max_blocks) {
  FunctionSummary sum;
  sum.entry_va = entry_va;
  if (!mem.is_mapped(entry_va, 1)) return sum;

  const Arch arch = disasm.arch();
  const int64_t ptr_bytes = static_cast<int64_t>(arch_ptr_size(arch));
  std::unordered_set<std::string> clobbered;
  bool has_return = false;
  bool saw_explicit_trap = false;
  bool has_non_trap_exit = false;
  bool has_unresolved_ind = false;
  bool has_unfollowed_exit = false;
  bool any_truncated = false;
  std::optional<uint32_t> consistent_ret_pop;
  bool pop_conflict = false;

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
  work.emplace_back(entry_va, 0);
  visited_entries.insert(entry_va);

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

    std::unordered_map<VA, SpTrack> entry_sp;
    std::deque<VA> sp_q;
    entry_sp[cur_entry] = SpTrack{0, false};
    sp_q.push_back(cur_entry);
    std::unordered_map<VA, SpTrack> exit_sp;
    while (!sp_q.empty()) {
      VA bva = sp_q.front();
      sp_q.pop_front();
      auto bit = cfg.blocks.find(bva);
      if (bit == cfg.blocks.end()) continue;
      SpTrack cur_sp = entry_sp[bva];
      for (const auto& ins : bit->second.instructions) {
        step_sp_delta(ins, ptr_bytes, cur_sp);
      }
      exit_sp[bva] = cur_sp;
      for (VA succ : bit->second.successors) {
        auto sit = entry_sp.find(succ);
        if (sit == entry_sp.end()) {
          entry_sp[succ] = cur_sp;
          sp_q.push_back(succ);
        } else if (!sit->second.unknown && (cur_sp.unknown || sit->second.delta != cur_sp.delta)) {
          sit->second.unknown = true;
          sp_q.push_back(succ);
        }
      }
    }

    for (const auto& [bva, bb] : cfg.blocks) {
      bool resolved_tail_jmp = false;
      if (!bb.instructions.empty() && bb.successors.empty() && !bb.is_return_block && depth < kMaxTailDepth) {
        if (auto tail_tgt = resolve_tail_jump_target(bb.instructions.back(), mem, arch)) {
          auto spit = exit_sp.find(bva);
          bool sp_clean = (spit != exit_sp.end() && !spit->second.unknown && spit->second.delta == 0);
          if (!cfg.blocks.contains(*tail_tgt)) {
            if (sp_clean) {
              resolved_tail_jmp = true;
              if (visited_entries.insert(*tail_tgt).second) {
                work.emplace_back(*tail_tgt, depth + 1);
              }
            } else {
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
      if (!bb.instructions.empty() && bb.successors.empty() && !bb.is_return_block && !resolved_tail_jmp) {
        if (is_noreturn_trap(bb.instructions.back())) {
          saw_explicit_trap = true;
        } else {
          has_non_trap_exit = true;
          has_unfollowed_exit = true;
        }
      }
      for (const auto& ins : bb.instructions) {
        std::string mn = to_upper(ins.mnemonic);

        if (ins.is_ret || mn == "RET" || mn == "RETN") {
          uint32_t pop_b = 0;
          if (!ins.operands.empty() && ins.operands[0].type == "imm") {
            pop_b = static_cast<uint32_t>(ins.operands[0].imm);
          }
          if (!consistent_ret_pop.has_value()) {
            consistent_ret_pop = pop_b;
          } else if (*consistent_ret_pop != pop_b) {
            pop_conflict = true;
          }
          continue;
        }

        if (ins.is_call || mn == "SYSCALL" || mn == "INT" || mn == "STOSB" || mn == "STOSW" || mn == "STOSD" ||
            mn == "STOSQ" || mn == "MOVSB" || mn == "MOVSW" || mn == "MOVSD" || mn == "MOVSQ") {
          sum.writes_global_memory = true;
          if (ins.is_call) {
            for (const char* v : volatile_gprs(arch))
              clobbered.insert(v);
          }
        }

        for (const auto& op : ins.operands) {
          bool is_write = (op.access == "write" || op.access == "readwrite");
          if (!is_write) continue;
          if (op.type == "mem") {
            std::string base_u = to_upper(op.base_reg);
            bool stack_only = ((base_u == "RSP" || base_u == "ESP") && op.index_reg.empty());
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
      }
    }
  }

  const bool incomplete = any_truncated || has_unresolved_ind || has_unfollowed_exit;
  if (incomplete) {
    sum.is_noreturn = false;
    sum.writes_global_memory = true;
    sum.stdcall_pop_bytes = 0;
    sum.regs_preserved.clear();
    for (const char* g_raw : state_gpr_order(arch)) {
      sum.regs_written.emplace_back(g_raw);
    }
    return sum;
  }

  sum.is_noreturn = !has_return && saw_explicit_trap && !has_non_trap_exit;
  if (arch == Arch::X86 && consistent_ret_pop.has_value() && !pop_conflict) {
    sum.stdcall_pop_bytes = *consistent_ret_pop;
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
