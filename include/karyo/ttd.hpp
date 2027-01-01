#pragma once

#include <karyo/emulator.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pc_hook.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/types.hpp>
#include <karyo/win32_env.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace karyo {

struct TtdRecordOptions {
  /// Base Unicorn execution configuration (initial regs, stack args, stop_va, max_insns,
  /// stub_iat, map_teb_peb, stack_size, breakpoints, cpuid, protect_ranges, pc_hooks, win32_env).
  EmulationOptions emu;
  /// Target step spacing between sparse COW 4KB-page checkpoints.
  uint64_t checkpoint_interval = 50000;
  /// Memory ceiling in megabytes for stored checkpoints and indexes (0 = unlimited).
  size_t max_memory_mb = 512;
  /// Deterministic synthetic TSC starting value for intercepted `rdtsc`/`rdtscp`.
  uint64_t concrete_tsc_base = uint64_t{1} << 24;
  /// Deterministic synthetic TSC increment per guest step.
  uint64_t concrete_tsc_stride = 100;
  /// Seed for deterministic `rdrand`/`rdseed` interception.
  uint64_t rdrand_seed = 0x517cc1b727220a95ULL;
  /// When true, compresses stored 4KB checkpoint pages with zstd.
  bool compress_checkpoints = true;
  /// When true, also indexes read pages per checkpoint interval for faster `read_history`/`last_read`.
  bool index_reads = false;
};

struct TtdMemEvent {
  uint64_t step = 0;
  VA pc = 0;
  VA addr = 0;
  uint32_t size = 0;
  uint64_t old_value = 0;
  uint64_t new_value = 0;
  bool is_write = true;
  bool from_host_hook = false;
  std::map<std::string, uint64_t> regs;
};

struct TtdPcEvent {
  uint64_t step = 0;
  VA pc = 0;
  std::map<std::string, uint64_t> regs;
};

/// Materialized concrete state extracted from a `TtdSession` at a chosen step.
struct TtdStateSnapshot {
  Arch arch = Arch::X86_64;
  uint64_t step = 0;
  VA entry_pc = 0;
  std::map<std::string, uint64_t> regs;
  OverlayMap memory;
  CpuidMap cpuid;
  std::vector<BreakpointHit> bp_hits;
};

/// Deterministic replay side-effect summary for synchronizing `TraceLifter` over `[start_step, end_step)`.
struct TtdReplayHookSummary {
  uint64_t step = 0;
  VA pc = 0;
  VA next_pc = 0;
  uint32_t step_advance = 0;
  bool is_exception = false;
  bool is_redirect = false;
  bool is_nondet_insn = false;
  std::string label;
  std::map<std::string, uint64_t> reg_writes;
  std::vector<std::pair<VA, std::vector<uint8_t>>> mem_writes;
};

struct TtdForkOptions {
  std::map<std::string, uint64_t> reg_overrides;
  std::map<VA, std::vector<uint8_t>> mem_overrides;
  std::optional<VA> stop_va;
  std::optional<size_t> max_insns;
  std::optional<uint64_t> checkpoint_interval;
  std::vector<PcHookSpec> pc_hooks;
  bool replace_pc_hooks = false;
  std::optional<Win32EnvConfig> win32_env;
};

/// Native Unicorn-backed Time-Travel Debugging (TTD) recording and deterministic replay session.
/// Uses sparse COW 4KB-page checkpoints, per-interval dirty-page and executed-block indexes,
/// and a step-scheduled replay event log for O(checkpoint_interval) seek and reverse queries.
class TtdSession : public std::enable_shared_from_this<TtdSession> {
 public:
  static std::shared_ptr<TtdSession> record(const PEImage& image, VA start_va, const OverlayMap* overlay = nullptr,
                                            const TtdRecordOptions& opts = {});

  ~TtdSession();

  TtdSession(const TtdSession&) = delete;
  TtdSession& operator=(const TtdSession&) = delete;

  Arch arch() const;
  VA entry_pc() const;
  VA final_pc() const;
  uint64_t total_steps() const;
  uint64_t current_step() const;
  size_t checkpoint_count() const;
  size_t checkpoint_bytes() const;
  bool halted_cleanly() const;
  bool hit_insn_limit() const;
  bool halted_at_noreturn() const;
  const std::string& stop_reason() const;
  const std::string& error() const;
  std::optional<uint32_t> exit_code() const;
  const std::vector<uint8_t>& stdout_bytes() const;
  const std::vector<uint8_t>& stderr_bytes() const;
  const std::vector<Win32CallEvent>& api_calls() const;
  const std::vector<Win32ExceptionEvent>& exceptions() const;
  const std::vector<BreakpointHit>& bp_hits() const;

  /// Moves the replay cursor to exact `step` in `[0, total_steps()]`.
  bool seek(uint64_t step);
  bool step_forward(uint64_t n = 1);
  bool step_back(uint64_t n = 1);

  std::map<std::string, uint64_t> regs();
  std::map<std::string, uint64_t> regs_at(uint64_t step);
  std::optional<std::vector<uint8_t>> read_mem(VA va, size_t size, std::optional<uint64_t> step = std::nullopt);
  TtdStateSnapshot snapshot_at(std::optional<uint64_t> step = std::nullopt);

  std::vector<VA> find_bytes(const std::vector<uint8_t>& pattern, std::optional<uint64_t> step = std::nullopt,
                             std::optional<VA> start_va = std::nullopt, std::optional<VA> end_va = std::nullopt,
                             size_t max_hits = 4096);
  std::vector<VA> find_pattern(const std::string& pattern, std::optional<uint64_t> step = std::nullopt,
                               std::optional<VA> start_va = std::nullopt, std::optional<VA> end_va = std::nullopt,
                               size_t max_hits = 4096);

  std::vector<TtdMemEvent> write_history(VA va, size_t size = 1, uint64_t start_step = 0,
                                         std::optional<uint64_t> end_step = std::nullopt, size_t limit = 1024,
                                         bool capture_regs = false);
  std::optional<TtdMemEvent> last_write(VA va, size_t size = 1, std::optional<uint64_t> before_step = std::nullopt,
                                        bool capture_regs = true);
  std::optional<TtdMemEvent> next_write(VA va, size_t size = 1, std::optional<uint64_t> after_step = std::nullopt,
                                        bool capture_regs = true);

  std::vector<TtdMemEvent> read_history(VA va, size_t size = 1, uint64_t start_step = 0,
                                        std::optional<uint64_t> end_step = std::nullopt, size_t limit = 1024,
                                        bool capture_regs = false);
  std::optional<TtdMemEvent> last_read(VA va, size_t size = 1, std::optional<uint64_t> before_step = std::nullopt,
                                       bool capture_regs = true);
  std::optional<TtdMemEvent> next_read(VA va, size_t size = 1, std::optional<uint64_t> after_step = std::nullopt,
                                       bool capture_regs = true);

  std::vector<TtdPcEvent> pc_hits(VA pc, uint64_t start_step = 0, std::optional<uint64_t> end_step = std::nullopt,
                                  size_t limit = 1024, bool capture_regs = false);
  std::optional<TtdPcEvent> prev_hit(VA pc, std::optional<uint64_t> before_step = std::nullopt,
                                     bool capture_regs = true);
  std::optional<TtdPcEvent> next_hit(VA pc, std::optional<uint64_t> after_step = std::nullopt,
                                     bool capture_regs = true);

  std::vector<Win32CallEvent> calls(const std::string& api_name = "", uint64_t start_step = 0,
                                    std::optional<uint64_t> end_step = std::nullopt) const;

  std::vector<TtdReplayHookSummary> replay_events_in_range(uint64_t start_step, uint64_t end_step) const;

  /// Forks execution from `step` (defaults to `current_step()`) with optional register/memory
  /// overrides and records a new independent `TtdSession`.
  std::shared_ptr<TtdSession> fork_at(std::optional<uint64_t> step = std::nullopt, const TtdForkOptions& opts = {});

  /// Returns the `PcHookSpec` list retained for `fork_at` (used by host-language GC traversal).
  const std::vector<PcHookSpec>& recorded_pc_hooks() const;
  void clear_recorded_pc_hooks();

  struct Impl;
  static std::shared_ptr<TtdSession> create_from_impl(std::unique_ptr<Impl> impl);

 private:
  explicit TtdSession(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace karyo
