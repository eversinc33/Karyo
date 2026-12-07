#include <karyo/func_summary.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <cctype>
#include <cstdint>
#include <cstring>
#include <optional>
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

}  // namespace

FunctionSummary summarize_function(const Disassembler& disasm, const OverlayMap& mem, VA entry_va, size_t max_blocks) {
  FunctionSummary sum;
  sum.entry_va = entry_va;
  if (!mem.is_mapped(entry_va, 1)) return sum;

  const Arch arch = disasm.arch();
  std::unordered_set<std::string> pushed;
  std::unordered_set<std::string> popped;
  std::unordered_set<std::string> clobbered;
  bool has_return = false;
  bool saw_explicit_trap = false;
  bool has_non_trap_exit = false;
  bool has_unresolved_ind = false;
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
      has_non_trap_exit = true;
      continue;
    }
    sum.analyzed = true;
    if (cfg.truncated) any_truncated = true;

    for (const auto& [_, bb] : cfg.blocks) {
      bool resolved_tail_jmp = false;
      if (!bb.instructions.empty() && bb.successors.empty() && !bb.is_return_block && depth < kMaxTailDepth) {
        if (auto tail_tgt = resolve_tail_jump_target(bb.instructions.back(), mem, arch)) {
          if (!cfg.blocks.contains(*tail_tgt)) {
            resolved_tail_jmp = true;
            if (visited_entries.insert(*tail_tgt).second) {
              work.emplace_back(*tail_tgt, depth + 1);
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

        if (mn == "PUSH" && !ins.operands.empty() && ins.operands[0].type == "reg") {
          std::string_view g = canonical_gpr(ins.operands[0].reg, arch);
          if (!g.empty()) pushed.emplace(g);
          continue;
        }
        if (mn == "POP" && !ins.operands.empty() && ins.operands[0].type == "reg") {
          std::string_view g = canonical_gpr(ins.operands[0].reg, arch);
          if (!g.empty()) popped.emplace(g);
          continue;
        }

        if (ins.is_call || mn == "SYSCALL" || mn == "INT" || mn == "STOSB" || mn == "STOSW" || mn == "STOSD" ||
            mn == "STOSQ" || mn == "MOVSB" || mn == "MOVSW" || mn == "MOVSD" || mn == "MOVSQ") {
          sum.writes_global_memory = true;
          if (ins.is_call) {
            for (const char* v : volatile_gprs(arch))
              clobbered.insert(v);
          }
          continue;
        }

        for (const auto& op : ins.operands) {
          bool is_write = (op.access == "write" || op.access == "readwrite");
          if (!is_write) continue;
          if (op.type == "mem") {
            std::string base_u = to_upper(op.base_reg);
            bool stack_only = (base_u == "RSP" || base_u == "ESP" || base_u == "RBP" || base_u == "EBP");
            if (!stack_only) {
              sum.writes_global_memory = true;
            }
          } else if (op.type == "reg") {
            std::string_view g = canonical_gpr(op.reg, arch);
            if (!g.empty()) clobbered.emplace(g);
          }
        }
      }
    }
  }

  sum.is_noreturn = !has_return && saw_explicit_trap && !has_non_trap_exit && !has_unresolved_ind && !any_truncated;
  if (arch == Arch::X86 && consistent_ret_pop.has_value() && !pop_conflict) {
    sum.stdcall_pop_bytes = *consistent_ret_pop;
  }

  for (const char* g_raw : state_gpr_order(arch)) {
    std::string g(g_raw);
    bool saved_balanced = pushed.contains(g) && popped.contains(g);
    if (!clobbered.contains(g) || saved_balanced) {
      sum.regs_preserved.push_back(std::move(g));
    } else {
      sum.regs_written.push_back(std::move(g));
    }
  }
  return sum;
}

}  // namespace karyo
