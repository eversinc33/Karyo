#pragma once

#include <karyo/types.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace karyo {

struct PatchExtras {
  /// Non-destructively extends the PE32+ Import Directory (preserving all existing IAT RVAs)
  /// with `dll_name -> [func_name, ...]`. Newly added imports are immediately usable by both
  /// lifted IR (`__karyo_iat_<Name>`) and `import_rewrites`.
  std::map<std::string, std::vector<std::string>> add_imports;
  /// Arbitrary raw byte patches applied in-place at `(va, bytes)` in the output PE.
  std::vector<std::pair<VA, std::vector<uint8_t>>> raw_patches;
  /// Redirects `(va -> import_name)`: direct relative `E8`/`E9` (`call`/`jmp rel32`) sites rewrite
  /// their 4-byte displacement to target the `.kimp` thunk; 6-byte `FF 15` (`call [mem]`) sites
  /// preserve `FF 15` (`call [iat]`); `FF 25` jumps or non-call stub entries write 6-byte `FF 25` (`jmp [iat]`).
  std::unordered_map<VA, std::string> import_rewrites;

  bool empty() const { return add_imports.empty() && raw_patches.empty() && import_rewrites.empty(); }
};

struct FunctionPatchSpec {
  VA original_va = 0;
  std::string symbol_name;
  std::vector<uint8_t> coff_object;
  /// Optional external symbol -> target VA bindings carried from `LiftedModule::extern_symbols()`.
  std::unordered_map<std::string, VA> extern_symbols;
  /// When true, wraps the compiled function in a GPR-preserving ABI shim matching
  /// `LiftOptions::raw_state_abi` (`RAX..R15` on x64, `EAX..ESP` on x86).
  bool use_raw_state_shim = false;
  /// Callee stack bytes to clean (`ret N`) in x86-32 raw-state shims; must be 0 on x64.
  uint16_t stdcall_pop_bytes = 0;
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
  std::unordered_map<std::string, VA> import_iat_vas;
  std::unordered_map<std::string, VA> import_thunk_vas;
  uint32_t raw_patches_applied = 0;
  uint32_t import_rewrites_applied = 0;
};

/// Mini-linker, COFF relocation resolver, ABI shim generator, and ASLR-safe PE detour patcher.
class PEPatcher {
 public:
  /// Links COFF `.obj` blobs into a new `.karyo` section, resolves all relocations & IAT/helper
  /// thunks, writes detour trampolines, and returns the patched PE image bytes in memory.
  static std::pair<PatchReport, std::vector<uint8_t>> patch_pe_to_memory(
      const std::vector<uint8_t>& input_pe_bytes, const std::vector<FunctionPatchSpec>& specs,
      const std::unordered_map<std::string, VA>& extra_symbols = {},
      const std::vector<std::pair<VA, size_t>>& wipe_ranges = {}, const PatchExtras& extras = {});

  /// Links one or more LLVM-compiled COFF `.obj` blobs into a new `.karyo` executable section
  /// inside `input_pe_bytes`, resolves internal and `__karyo_va_*` / `__karyo_iat_*` symbols,
  /// emits `.reloc` base relocations for ASLR safety, writes detour trampolines at each
  /// `original_va`, and writes the patched PE binary to `output_pe_path`.
  static PatchReport patch_pe_bytes(const std::vector<uint8_t>& input_pe_bytes,
                                    const std::vector<FunctionPatchSpec>& specs, const std::string& output_pe_path,
                                    const std::unordered_map<std::string, VA>& extra_symbols = {},
                                    const std::vector<std::pair<VA, size_t>>& wipe_ranges = {},
                                    const PatchExtras& extras = {});

  static PatchReport patch_pe_file(const std::string& input_pe_path, const std::vector<FunctionPatchSpec>& specs,
                                   const std::string& output_pe_path,
                                   const std::unordered_map<std::string, VA>& extra_symbols = {},
                                   const std::vector<std::pair<VA, size_t>>& wipe_ranges = {},
                                   const PatchExtras& extras = {});

  /// Generates a standalone machine-code ABI shim matching `LiftOptions::raw_state_abi`:
  /// saves all GPRs into a stack `State` array, passes `&State` to `target_fn_va`,
  /// restores updated GPRs on return, and executes `ret` (or `ret stdcall_pop_bytes` on x86-32).
  static std::vector<uint8_t> build_raw_state_shim(Arch arch, VA shim_va, VA target_fn_va,
                                                   uint16_t stdcall_pop_bytes = 0);
};

}  // namespace karyo
