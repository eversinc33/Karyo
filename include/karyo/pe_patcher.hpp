#pragma once

#include <karyo/types.hpp>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace karyo {

struct FunctionPatchSpec {
  VA original_va = 0;
  std::string symbol_name;
  std::vector<uint8_t> coff_object;
  /// When true, wraps the compiled function in a GPR-preserving ABI shim matching
  /// `LiftOptions::raw_state_abi` (`RAX..R15` on x64, `EAX..ESP` on x86).
  bool use_raw_state_shim = false;
  /// Optional number of bytes at `original_va` to pad with `0xCC` (`int3`) after detour jump.
  uint32_t pad_size = 0;
};

struct PatchedFunctionRecord {
  VA original_va = 0;
  VA injected_code_va = 0;
  VA detour_target_va = 0;  // equals shim VA if use_raw_state_shim else injected_code_va
  uint32_t code_size = 0;
  uint32_t relocations_applied = 0;
};

struct PatchReport {
  std::string output_path;
  VA karyo_section_va = 0;
  uint32_t karyo_section_size = 0;
  uint32_t base_relocations_added = 0;
  std::vector<PatchedFunctionRecord> functions;
};

/// Mini-linker, COFF relocation resolver, ABI shim generator, and ASLR-safe PE detour patcher.
class PEPatcher {
 public:
  /// Links COFF `.obj` blobs into a new `.karyo` section, resolves all relocations & IAT/helper
  /// thunks, writes detour trampolines, and returns the patched PE image bytes in memory.
  static std::pair<PatchReport, std::vector<uint8_t>> patch_pe_to_memory(
      const std::vector<uint8_t>& input_pe_bytes,
      const std::vector<FunctionPatchSpec>& specs,
      const std::unordered_map<std::string, VA>& extra_symbols = {},
      const std::vector<std::pair<VA, size_t>>& wipe_ranges = {});

  /// Links one or more LLVM-compiled COFF `.obj` blobs into a new `.karyo` executable section
  /// inside `input_pe_bytes`, resolves internal and `__karyo_va_*` / `__karyo_iat_*` symbols,
  /// emits `.reloc` base relocations for ASLR safety, writes detour trampolines at each
  /// `original_va`, and writes the patched PE binary to `output_pe_path`.
  static PatchReport patch_pe_bytes(
      const std::vector<uint8_t>& input_pe_bytes,
      const std::vector<FunctionPatchSpec>& specs,
      const std::string& output_pe_path,
      const std::unordered_map<std::string, VA>& extra_symbols = {},
      const std::vector<std::pair<VA, size_t>>& wipe_ranges = {});

  static PatchReport patch_pe_file(
      const std::string& input_pe_path,
      const std::vector<FunctionPatchSpec>& specs,
      const std::string& output_pe_path,
      const std::unordered_map<std::string, VA>& extra_symbols = {},
      const std::vector<std::pair<VA, size_t>>& wipe_ranges = {});

  /// Generates a standalone machine-code ABI shim matching `LiftOptions::raw_state_abi`:
  /// saves all GPRs into a stack `State` array, passes `&State` to `target_fn_va`,
  /// restores updated GPRs on return, and executes `ret`.
  static std::vector<uint8_t> build_raw_state_shim(Arch arch, VA shim_va, VA target_fn_va);
};

}  // namespace karyo
