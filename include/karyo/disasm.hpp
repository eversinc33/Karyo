#pragma once

#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/types.hpp>

#include <unordered_map>
#include <vector>

namespace karyo {

/// Fast Zydis-backed x86 / x86-64 disassembler, CFG builder, function discovery,
/// triage scorer, and detour encoder.
class Disassembler {
 public:
  explicit Disassembler(Arch arch);
  ~Disassembler();

  Arch arch() const { return arch_; }

  std::optional<InstructionInfo> decode_one(const OverlayMap& mem, VA va) const;
  std::vector<InstructionInfo> disassemble_range(const OverlayMap& mem, VA va, size_t max_insns = 64) const;

  /// Returns lowercase register names implicitly written (or readwrite) by `raw_bytes`.
  std::vector<std::string> implicit_written_regs(const uint8_t* raw_bytes, size_t len) const;

  /// Returns lowercase register names implicitly read (or readwrite) by `raw_bytes`.
  std::vector<std::string> implicit_read_regs(const uint8_t* raw_bytes, size_t len) const;

  /// Builds an intraprocedural CFG starting at `entry_va`.
  /// `extra_edges` allows feeding resolved indirect branch targets back into CFG recovery.
  CFG build_cfg(const OverlayMap& mem, VA entry_va, const std::unordered_map<VA, std::vector<VA>>& extra_edges = {},
                size_t max_blocks = 4096) const;

  /// Discovers functions from entry point, exports, .pdata, and direct call targets.
  std::vector<FunctionInfo> discover_functions(const PEImage& image, const OverlayMap& mem) const;

  /// Computes obfuscation triage metrics for a function's CFG.
  static TriageMetrics score_function(const CFG& cfg, const std::string& name);

  /// Encodes an x86/x64 relative jump (`JMP rel32`, 5 bytes) for binary detour patching.
  std::vector<uint8_t> encode_jmp_rel32(VA from_va, VA to_va) const;

  /// Formats linear disassembly starting at `va` as human/agent-readable Intel assembly text.
  /// Annotates direct/RIP-relative call/branch targets and `[rip + disp]` IAT slots if `image` is provided.
  std::string format_disassembly(const OverlayMap& mem, VA va, size_t max_insns = 64, bool show_bytes = true,
                                 const PEImage* image = nullptr) const;

  /// Formats structured basic-block CFG disassembly as Intel assembly text with block headers,
  /// predecessors, successors, and symbol/IAT annotations.
  std::string format_cfg_disassembly(const OverlayMap& mem, const CFG& cfg, bool show_bytes = true,
                                     const PEImage* image = nullptr) const;

 private:
  Arch arch_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace karyo
