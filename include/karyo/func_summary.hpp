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

/// Lightweight interprocedural Mod/Ref, calling-convention, and stack-effect summary for an internal function.
struct FunctionSummary {
  VA entry_va = 0;
  bool analyzed = false;
  /// True iff CFG traversal completed without budget truncation, unresolved indirect branches,
  /// or unfollowed exits.
  bool complete = false;
  bool is_noreturn = false;
  bool writes_global_memory = false;
  /// True iff `entry_va` structurally matches a leaf MSVC x86-32 `__chkstk` / `_alloca_probe`
  /// stack-page probing helper (takes byte count in `EAX`, probes in `0x1000` steps, adjusts `ESP`).
  bool is_chkstk_probe = false;
  /// Strictly stack-balanced `ret N` cleanup bytes (0 when incomplete or stack delta unproven).
  uint32_t stdcall_pop_bytes = 0;
  /// True iff `complete` and all reached non-far `ret`s agreed on `stdcall_pop_bytes` with zero SP delta.
  bool has_consistent_ret_pop = false;
  /// Uniform `ret N` immediate across all reached non-far `ret` instructions (including non-leaf/FPO
  /// bodies where intermediate calls leave exact SP delta unknown), or `std::nullopt` if none/conflicting.
  std::optional<uint32_t> observed_ret_pop;
  /// Highest end VA (`ins.va + ins.length`) across blocks reached from `entry_va` (0 if unanalyzed).
  VA end_va = 0;
  /// Resolved direct or constant-indirect jump target when `entry_va` is a 1-instruction `jmp` thunk.
  std::optional<VA> thunk_target;
  /// On x86-64, exact upper bound on stack arguments (`[entry_rsp + 0x28 + i*8]`) read by a
  /// completely analyzed callee (or `std::nullopt` when unknown/incomplete/address-taken).
  std::optional<int> x64_max_stack_args;
  std::vector<std::string> regs_written;
  std::vector<std::string> regs_preserved;
  /// Standard register-parameter GPRs read before being written on an entry path
  /// (`ECX`, `EDX` on x86-32; `RCX`, `RDX`, `R8`, `R9` on x86-64).
  std::vector<std::string> abi_input_regs;
  /// Volatile non-parameter GPRs read before being written on an entry path (e.g., `RAX`, `R10`, `R11` on x64;
  /// `EAX` on x86), indicating a custom non-standard register calling convention.
  std::vector<std::string> non_abi_input_regs;
  /// Inferred calling convention (`"thiscall"`, `"fastcall"`, `"stdcall"`, `"cdecl"` on x86-32;
  /// `"win64"` on x86-64; empty when undetermined).
  std::string inferred_calling_conv;
};

/// Compute a fast static Mod/Ref, noreturn, and stdcall stack-delta summary for `entry_va`
/// using bounded CFG disassembly (`max_blocks`).
FunctionSummary summarize_function(const Disassembler& disasm, const OverlayMap& mem, VA entry_va,
                                   size_t max_blocks = 64);

}  // namespace karyo
