#pragma once

#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace karyo {

/// Windows PE32 / PE32+ executable image loader & virtual memory model.
class PEImage {
 public:
  static std::shared_ptr<PEImage> load_file(const std::string& path);
  static std::shared_ptr<PEImage> load_bytes(const std::vector<uint8_t>& bytes, const std::string& name = "<memory>");
  static std::shared_ptr<PEImage> from_raw_code(Arch arch, VA image_base, VA code_va, const std::vector<uint8_t>& code,
                                                const std::string& name = "<raw>");

  Arch arch() const { return arch_; }
  VA image_base() const { return image_base_; }
  VA image_end() const;
  VA entry_point() const { return entry_point_; }
  const std::string& path() const { return path_; }
  const std::string& sha256() const { return sha256_; }
  const std::vector<uint8_t>& raw_bytes() const { return raw_bytes_; }
  /// Returns `raw_bytes()` for PE-backed images, or synthesizes a minimal valid PE32/PE32+
  /// image in memory for raw-code images so `PEPatcher` can link & relocate functions.
  std::vector<uint8_t> synthesize_pe_bytes() const;

  static constexpr VA kSyntheticImportBase = 0x7DF00000ULL;
  static constexpr uint64_t kSyntheticImportStride = 16;

  const std::vector<SectionInfo>& sections() const { return sections_; }
  const std::vector<ImportInfo>& imports() const { return imports_; }
  const std::vector<ExportInfo>& exports() const { return exports_; }
  const std::vector<FunctionInfo>& pdata_functions() const { return pdata_functions_; }
  const std::vector<PDataEntry>& pdata_entries() const { return pdata_entries_; }
  std::optional<VA> security_cookie_va() const { return security_cookie_va_; }
  /// Sorted `(slot_va, byte_width)` entries parsed from the PE base relocation table (`.reloc`).
  const std::vector<std::pair<VA, uint8_t>>& base_relocations() const { return base_relocs_; }
  /// If `slot_va` is covered by a PE base relocation entry (matching `expected_size` when non-zero),
  /// reads and returns the relocated target VA if it lies in `[image_base(), image_end())`.
  std::optional<VA> read_relocated_va_at(VA slot_va, uint32_t expected_size = 0) const;
  /// Appends all target VAs referenced by PE base relocation entries whose slot overlaps `[lo, hi)`.
  void collect_reloc_targets_in_range(VA lo, VA hi, std::vector<VA>& out) const;

  const OverlayMap& base_overlay() const { return base_overlay_; }
  OverlayMap clone_overlay() const { return base_overlay_.clone(); }

  std::optional<std::vector<uint8_t>> read(VA va, size_t size) const;
  bool is_mapped(VA va, size_t size = 1) const;
  bool is_executable(VA va) const;
  bool is_readonly(VA va) const;

  std::optional<ImportInfo> lookup_import(VA iat_va) const;
  std::optional<ExportInfo> lookup_export(VA va) const;
  const SectionInfo* section_at(VA va) const;

 private:
  PEImage() = default;

  Arch arch_ = Arch::X86_64;
  VA image_base_ = 0;
  VA entry_point_ = 0;
  std::string path_;
  std::string sha256_;
  std::vector<uint8_t> raw_bytes_;

  std::vector<SectionInfo> sections_;
  std::vector<ImportInfo> imports_;
  std::vector<ExportInfo> exports_;
  std::vector<FunctionInfo> pdata_functions_;
  std::vector<PDataEntry> pdata_entries_;
  std::optional<VA> security_cookie_va_;
  std::vector<std::pair<VA, uint8_t>> base_relocs_;
  std::unordered_map<VA, uint8_t> base_reloc_map_;
  std::unordered_map<VA, size_t> iat_index_;
  std::unordered_map<VA, size_t> export_index_;

  OverlayMap base_overlay_;
};

/// Collects proven relocatable image-address VAs formed by `ins` (x64 RIP-relative `LEA` and
/// PE `.reloc`-covered immediates overlapping `[ins.va, ins.va + ins.length)`).
void collect_insn_reloc_vas(const InstructionInfo& ins, const PEImage* image, VA image_base, VA image_end,
                            std::vector<VA>& out);

}  // namespace karyo
