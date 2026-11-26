#pragma once

#include <karyo/disasm.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>
#include <karyo/types.hpp>
#include <karyo/workspace.hpp>
#include <karyo/z3_engine.hpp>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace karyo {

struct IndirectResolveReport {
  CFG cfg;
  std::unique_ptr<LiftedModule> module;
  std::unordered_map<VA, std::vector<VA>> resolved_edges;
  uint32_t iterations = 0;
};

/// Top-level Karyo Project tying PEImage, Disassembler, LLVMLifter, Z3Engine, and Workspace together.
class Project {
 public:
  static std::unique_ptr<Project> create(const std::string& binary_path,
                                         const std::string& workspace_dir);
  static std::unique_ptr<Project> open(const std::string& workspace_dir);
  static std::unique_ptr<Project> from_raw_code(Arch arch, VA image_base, VA code_va,
                                                const std::vector<uint8_t>& code,
                                                const std::string& workspace_dir);

  PEImage& image() { return *image_; }
  const PEImage& image() const { return *image_; }
  Disassembler& disasm() { return *disasm_; }
  LLVMLifter& lifter() { return *lifter_; }
  Workspace& workspace() { return *workspace_; }

  std::vector<FunctionInfo> functions() const;
  std::optional<FunctionInfo> function_info(VA va) const;
  std::vector<TriageMetrics> triage(size_t limit = 20) const;

  CFG build_cfg(VA va, const OverlayMap* overlay = nullptr,
                const std::unordered_map<VA, std::vector<VA>>& extra_edges = {}) const;

  std::unique_ptr<LiftedModule> lift_function(VA va, const OverlayMap* overlay = nullptr,
                                              const LiftOptions& opts = {});

  /// Interleaved CFG <-> LLVM <-> Z3 recovery loop: iteratively lifts `va`, enumerates
  /// indirect branch targets via Z3 + OverlayMap, expands the CFG, and re-lifts into native
  /// LLVM `SwitchInst`s until fixpoint or `max_iters`.
  IndirectResolveReport resolve_indirect_jumps(VA va, const OverlayMap* overlay = nullptr,
                                               const LiftOptions& opts = {},
                                               uint32_t max_iters = 4,
                                               uint32_t max_targets = 32);

  /// Compiles the specified functions (using persisted workspace IR or fresh lift) into COFF
  /// objects, links them into a `.karyo` section with detour trampolines, and writes a patched PE.
  PatchReport patch_binary(const std::string& output_pe_path,
                           const std::vector<VA>& function_vas,
                           bool use_raw_state_shim = false);

 private:
  Project() = default;

  std::shared_ptr<PEImage> image_;
  std::unique_ptr<Disassembler> disasm_;
  std::unique_ptr<LLVMLifter> lifter_;
  std::unique_ptr<Workspace> workspace_;
};

}  // namespace karyo
