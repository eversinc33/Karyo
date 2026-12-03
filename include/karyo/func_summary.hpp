#pragma once

#include <karyo/disasm.hpp>
#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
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
  std::vector<std::string> regs_written;
  std::vector<std::string> regs_preserved;
};

/// Compute a fast static Mod/Ref, noreturn, and stdcall stack-delta summary for `entry_va`
/// using bounded CFG disassembly (`max_blocks`).
FunctionSummary summarize_function(const Disassembler& disasm, const OverlayMap& mem, VA entry_va,
                                   size_t max_blocks = 64);

}  // namespace karyo
