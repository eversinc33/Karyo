#pragma once

#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo {

struct EmulationOptions {
  std::map<std::string, uint64_t> initial_regs;
  /// Optional stop address (e.g., end of unpacker/decryptor stub). If omitted, runs until `ret`.
  std::optional<VA> stop_va;
  size_t max_insns = 100000;
  bool record_trace = true;
  /// Optional `[va, size]` ranges to snapshot at the end of emulation.
  std::vector<std::pair<VA, size_t>> snapshot_ranges;
};

struct EmulationResult {
  bool halted_cleanly = false;
  uint64_t insns_executed = 0;
  VA final_pc = 0;
  std::map<std::string, uint64_t> final_regs;
  std::vector<VA> executed_pcs;
  /// Concrete indirect branch transitions `(branch_insn_va -> target_va)` observed during trace.
  std::unordered_map<VA, std::vector<VA>> observed_indirect_edges;
  /// Captured post-execution memory slices keyed by start VA.
  std::map<VA, std::vector<uint8_t>> snapshots;
  std::string error;

  /// Layers all captured `snapshots` onto `ov` (defaulting to `Constant` for VM bytecode folding).
  void apply_snapshots_to_overlay(OverlayMap& ov,
                                  MemoryMutability mut = MemoryMutability::Constant,
                                  const std::string& label = "emu_snapshot") const;
};

struct DifferentialTestResult {
  bool passed = false;
  uint32_t vectors_tested = 0;
  uint64_t total_insns_a = 0;
  uint64_t total_insns_b = 0;
  std::map<std::string, uint64_t> failing_input;
  uint64_t expected_ret = 0;
  uint64_t actual_ret = 0;
  std::string reason;
};

/// Unicorn-backed concrete x86 / x86-64 micro-emulator for unpacking, VM bytecode
/// snapshot capture, trace-guided indirect branch discovery, and differential testing.
class MicroEmulator {
 public:
  explicit MicroEmulator(Arch arch);
  ~MicroEmulator();

  Arch arch() const { return arch_; }

  EmulationResult emulate(const PEImage& image, VA start_va,
                          const OverlayMap* overlay = nullptr,
                          const EmulationOptions& opts = {}) const;

  static DifferentialTestResult differential_test(const PEImage& image_a, VA va_a,
                                                  const PEImage& image_b, VA va_b,
                                                  uint32_t num_vectors = 24,
                                                  size_t max_insns = 100000);

 private:
  Arch arch_;
};

}  // namespace karyo
