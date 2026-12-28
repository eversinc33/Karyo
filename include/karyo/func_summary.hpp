#pragma once

#include <karyo/disasm.hpp>
#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace karyo {

/// Lightweight interprocedural Mod/Ref and stack-effect summary for an internal function.
struct FunctionSummary {
  VA entry_va = 0;
  bool analyzed = false;
  bool is_noreturn = false;
  bool writes_global_memory = false;
  uint32_t stdcall_pop_bytes = 0;
  /// On x86-64, exact upper bound on stack arguments (`[entry_rsp + 0x28 + i*8]`) read by a
  /// completely analyzed callee (or `std::nullopt` when unknown/incomplete/address-taken).
  std::optional<int> x64_max_stack_args;
  std::vector<std::string> regs_written;
  std::vector<std::string> regs_preserved;
  /// Volatile non-parameter GPRs read before being written on an entry path (e.g., `RAX`, `R10`, `R11` on x64;
  /// `EAX` on x86), indicating a custom non-standard register calling convention.
  std::vector<std::string> non_abi_input_regs;
};

/// Compute a fast static Mod/Ref, noreturn, and stdcall stack-delta summary for `entry_va`
/// using bounded CFG disassembly (`max_blocks`).
FunctionSummary summarize_function(const Disassembler& disasm, const OverlayMap& mem, VA entry_va,
                                   size_t max_blocks = 64);

}  // namespace karyo
