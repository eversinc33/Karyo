#include <karyo/func_summary.hpp>

#include <cctype>
#include <optional>
#include <unordered_set>

namespace karyo {

namespace {

std::string to_upper(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string canonical_gpr(const std::string& tok, Arch arch) {
  std::string u = to_upper(tok);
  if (arch == Arch::X86_64) {
    if (u == "RAX" || u == "EAX" || u == "AX" || u == "AL" || u == "AH") return "RAX";
    if (u == "RBX" || u == "EBX" || u == "BX" || u == "BL" || u == "BH") return "RBX";
    if (u == "RCX" || u == "ECX" || u == "CX" || u == "CL" || u == "CH") return "RCX";
    if (u == "RDX" || u == "EDX" || u == "DX" || u == "DL" || u == "DH") return "RDX";
    if (u == "RSI" || u == "ESI" || u == "SI" || u == "SIL") return "RSI";
    if (u == "RDI" || u == "EDI" || u == "DI" || u == "DIL") return "RDI";
    if (u == "RBP" || u == "EBP" || u == "BP" || u == "BPL") return "RBP";
    if (u == "RSP" || u == "ESP" || u == "SP" || u == "SPL") return "RSP";
    for (int i = 8; i <= 15; ++i) {
      std::string r = "R" + std::to_string(i);
      if (u == r || u == r + "D" || u == r + "W" || u == r + "B") return r;
    }
  } else {
    if (u == "EAX" || u == "AX" || u == "AL" || u == "AH") return "EAX";
    if (u == "EBX" || u == "BX" || u == "BL" || u == "BH") return "EBX";
    if (u == "ECX" || u == "CX" || u == "CL" || u == "CH") return "ECX";
    if (u == "EDX" || u == "DX" || u == "DL" || u == "DH") return "EDX";
    if (u == "ESI" || u == "SI") return "ESI";
    if (u == "EDI" || u == "DI") return "EDI";
    if (u == "EBP" || u == "BP") return "EBP";
    if (u == "ESP" || u == "SP") return "ESP";
  }
  return {};
}

}  // namespace

FunctionSummary summarize_function(const Disassembler& disasm, const OverlayMap& mem, VA entry_va, size_t max_blocks) {
  FunctionSummary sum;
  sum.entry_va = entry_va;
  if (!mem.is_mapped(entry_va, 1)) return sum;

  CFG cfg = disasm.build_cfg(mem, entry_va, {}, max_blocks);
  if (cfg.blocks.empty()) return sum;
  sum.analyzed = true;

  const Arch arch = disasm.arch();
  std::unordered_set<std::string> pushed;
  std::unordered_set<std::string> popped;
  std::unordered_set<std::string> clobbered;
  bool has_return = false;
  bool saw_explicit_trap = false;
  bool has_non_trap_exit = false;
  bool has_unresolved_ind = !cfg.unresolved_indirect_blocks.empty();
  std::optional<uint32_t> consistent_ret_pop;
  bool pop_conflict = false;

  auto is_noreturn_trap = [](const InstructionInfo& ins) -> bool {
    std::string mn = to_upper(ins.mnemonic);
    if (mn == "UD2" || mn == "HLT") return true;
    if (mn == "INT" && ins.raw_bytes.size() == 2 && ins.raw_bytes[0] == 0xCD && ins.raw_bytes[1] == 0x29) {
      return true;
    }
    return false;
  };

  for (const auto& [_, bb] : cfg.blocks) {
    if (bb.is_return_block) {
      has_return = true;
      has_non_trap_exit = true;
    }
    if (bb.has_indirect_branch) {
      has_non_trap_exit = true;
    }
    if (!bb.instructions.empty() && bb.successors.empty() && !bb.is_return_block) {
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
        if (ins.raw_bytes.size() == 3 && ins.raw_bytes[0] == 0xC2) {
          pop_b = static_cast<uint32_t>(ins.raw_bytes[1]) | (static_cast<uint32_t>(ins.raw_bytes[2]) << 8);
        }
        if (!consistent_ret_pop.has_value()) {
          consistent_ret_pop = pop_b;
        } else if (*consistent_ret_pop != pop_b) {
          pop_conflict = true;
        }
        continue;
      }

      if (mn == "PUSH" && !ins.operands.empty() && ins.operands[0].type == "reg") {
        std::string g = canonical_gpr(ins.operands[0].reg, arch);
        if (!g.empty()) pushed.insert(g);
        continue;
      }
      if (mn == "POP" && !ins.operands.empty() && ins.operands[0].type == "reg") {
        std::string g = canonical_gpr(ins.operands[0].reg, arch);
        if (!g.empty()) popped.insert(g);
        continue;
      }

      if (ins.is_call || mn == "SYSCALL" || mn == "INT" || mn == "STOSB" || mn == "STOSW" || mn == "STOSD" ||
          mn == "STOSQ" || mn == "MOVSB" || mn == "MOVSW" || mn == "MOVSD" || mn == "MOVSQ") {
        sum.writes_global_memory = true;
        if (ins.is_call) {
          if (arch == Arch::X86_64) {
            for (const char* v : {"RAX", "RCX", "RDX", "R8", "R9", "R10", "R11"})
              clobbered.insert(v);
          } else {
            for (const char* v : {"EAX", "ECX", "EDX"})
              clobbered.insert(v);
          }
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
          std::string g = canonical_gpr(op.reg, arch);
          if (!g.empty()) clobbered.insert(g);
        }
      }
    }
  }

  sum.is_noreturn = !has_return && saw_explicit_trap && !has_non_trap_exit && !has_unresolved_ind && !cfg.truncated;
  if (arch == Arch::X86 && consistent_ret_pop.has_value() && !pop_conflict) {
    sum.stdcall_pop_bytes = *consistent_ret_pop;
  }

  const std::vector<std::string> all_gprs =
      (arch == Arch::X86_64) ? std::vector<std::string>{"RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP",
                                                        "R8",  "R9",  "R10", "R11", "R12", "R13", "R14", "R15"}
                             : std::vector<std::string>{"EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP"};

  for (const auto& g : all_gprs) {
    bool saved_balanced = pushed.contains(g) && popped.contains(g);
    if (!clobbered.contains(g) || saved_balanced) {
      sum.regs_preserved.push_back(g);
    } else {
      sum.regs_written.push_back(g);
    }
  }
  return sum;
}

}  // namespace karyo
