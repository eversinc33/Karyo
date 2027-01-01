#pragma once

#include <karyo/emulator.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pc_hook.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/ttd.hpp>
#include <karyo/types.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace karyo {

/// Concrete machine snapshot at a chosen execution point (registers + working memory image).
struct TraceSnapshot {
  Arch arch = Arch::X86_64;
  VA entry_pc = 0;
  /// Register values keyed by canonical x86/x86-64 names (e.g. "rax", "rsp", "eflags", "xmm0").
  std::map<std::string, uint64_t> regs;
  /// Working virtual memory image (code, constants, stack, heap/data).
  OverlayMap memory;
  /// Optional caller metadata (e.g. iteration index, input/output pointers).
  std::map<std::string, uint64_t> tags;
  /// Optional concrete `cpuid` leaf overrides inherited from `capture_trace_snapshot` and honored by
  /// `TraceLifter` / `ConcreteForkOracle`.
  CpuidMap cpuid;
  /// Breakpoint/watchpoint hits recorded during `capture_trace_snapshot` (via `break_on_pcs`,
  /// `break_on_pc_hits`, or `watch_pcs`).
  std::vector<BreakpointHit> bp_hits;

  /// Builds a snapshot from a completed `MicroEmulator` run layered onto `base_overlay` (or `image`).
  static TraceSnapshot from_emulation(const PEImage& image, const EmulationResult& emu,
                                      const OverlayMap* base_overlay = nullptr);

  /// Builds a `TraceSnapshot` from a materialized `TtdStateSnapshot`.
  static TraceSnapshot from_ttd(const TtdStateSnapshot& ttd_snap);
};

enum class TraceEventKind : uint8_t {
  Step = 0,
  PcHit = 1,
  Shift = 2,
  Mul = 3,
  MemRead = 4,
  MemWrite = 5,
  Branch = 6,
  IndirectJump = 7,
};

inline constexpr uint32_t trace_event_bit(TraceEventKind kind) {
  return 1u << static_cast<uint32_t>(kind);
}

struct TraceEvent {
  TraceEventKind kind = TraceEventKind::Step;
  uint64_t step = 0;
  VA pc = 0;
  uint64_t addr = 0;
  uint64_t val = 0;
  uint64_t aux = 0;
  uint8_t width_bytes = 0;
  bool is_tainted = false;
  bool branch_taken = false;
};

struct TraceObserverSpec {
  /// Bitmask of `trace_event_bit(TraceEventKind)`; 0 imposes zero callback overhead.
  uint32_t event_mask = 0;
  std::vector<VA> watch_pcs;
  std::function<void(const TraceEvent&)> on_event;
};

struct ShiftSample {
  uint64_t step = 0;
  VA pc = 0;
  uint8_t amount = 0;
  bool is_right = false;
  bool is_signed = false;
  uint64_t src = 0;
  uint8_t width_bytes = 8;
};

struct MulCluster {
  uint64_t start_step = 0;
  uint64_t end_step = 0;
  uint32_t mul_count = 0;
  VA first_pc = 0;
};

struct MemAccessSummary {
  VA min_addr = 0;
  VA max_addr = 0;
  uint64_t reads = 0;
  uint64_t writes = 0;
};

struct TraceObservationReport {
  uint64_t steps_executed = 0;
  uint64_t unique_pcs = 0;
  VA final_pc = 0;
  std::string stop_reason;
  std::string error;
  std::map<std::string, uint64_t> final_regs;
  std::vector<ShiftSample> shifts;
  std::vector<MulCluster> mul_clusters;
  std::map<VA, uint64_t> pc_hit_counts;
  MemAccessSummary mem_summary;
  std::vector<TraceEvent> custom_events;
};

enum class InjectKind : uint8_t {
  Reg = 0,
  Mem = 1,
};

struct InjectSpec {
  std::string name;
  InjectKind kind = InjectKind::Reg;
  std::string reg_name;
  VA addr = 0;
  uint32_t bit_width = 64;
  uint64_t concrete_value = 0;
  /// When true, writes `concrete_value` into the snapshot state at injection time.
  bool override_snapshot = false;
  /// Optional delayed trigger step (0 = inject immediately at trace entry).
  uint64_t at_step = 0;
  /// Optional delayed trigger PC (takes precedence over `at_step` when set).
  std::optional<VA> at_pc;
  uint64_t at_pc_hit = 1;
  /// When true, XORs the concrete slot value with `concrete_value` instead of replacing it.
  bool xor_delta = false;
};

enum class BranchPolicy : uint8_t {
  FreezeConcrete = 0,
  AssertGuard = 1,
  WarnAndFreeze = 2,
  StopOnSymBranch = 3,
};

enum class MemoryTaintPolicy : uint8_t {
  ConcreteAddrOnly = 0,
  TrackByteRange = 1,
};

enum class CaptureKind : uint8_t {
  Reg = 0,
  Mem = 1,
  RegAtPc = 2,
  MemAtPc = 3,
};

struct CaptureSpec {
  std::string name;
  CaptureKind kind = CaptureKind::Reg;
  std::string reg_name;
  VA addr = 0;
  uint32_t bit_width = 64;
  /// For `RegAtPc` / `MemAtPc`: PC + 1-indexed hit count gated by `min_step`.
  VA at_pc = 0;
  uint64_t at_pc_hit = 1;
  uint64_t min_step = 0;
};

struct TraceStopSpec {
  uint64_t max_steps = 5000000;
  std::vector<VA> stop_pcs;
  /// 1-indexed hit count at which any PC in `stop_pcs` terminates stepping.
  uint64_t stop_pc_hit = 1;
  std::optional<VA> stop_on_write_addr;
  /// 1-indexed write count at `stop_on_write_addr` that terminates stepping.
  uint64_t stop_on_write_hit = 1;
};

struct TraceLiftOptions {
  std::vector<InjectSpec> injects;
  std::vector<CaptureSpec> captures;
  TraceStopSpec stop;
  BranchPolicy branch_policy = BranchPolicy::WarnAndFreeze;
  MemoryTaintPolicy mem_policy = MemoryTaintPolicy::TrackByteRange;
  /// Runs LLVM `instcombine<max-iterations=8;no-verify-fixpoint>,simplifycfg,dce,adce` on the lifted trace slice.
  bool optimize_ir = true;
  std::string function_name = "trace_slice";
  bool collect_builtin_observers = false;
  TraceObserverSpec observer;
  /// Optional fail-fast cap on emitted symbolic LLVM ops during `lift_trace` (0 = unlimited).
  /// When exceeded, stepping stops immediately with `stop_reason == "taint_budget"`.
  uint64_t max_tainted_ops = 0;
  /// Optional PC/call hooks invoked when execution reaches matching PCs.
  std::vector<PcHookSpec> pc_hooks;
};

struct TaintedBranchSite {
  uint64_t step = 0;
  VA pc = 0;
  bool concrete_taken = false;
  std::string reason;
};

struct TraceLiftStats {
  uint64_t steps_executed = 0;
  uint64_t unique_pcs = 0;
  uint64_t cold_lifts = 0;
  uint64_t pcode_ops_executed = 0;
  uint64_t tainted_ops_emitted = 0;
  uint64_t tainted_branches = 0;
  uint64_t tainted_mem_addrs = 0;
  uint32_t inject_hits = 0;
  double lift_ms = 0.0;
  double step_ms = 0.0;
  double opt_ms = 0.0;
};

struct TraceLiftResult {
  bool ok = false;
  std::string error;
  /// One of: "stop_pc", "stop_write", "hook_stop", "max_steps", "sym_branch", "taint_budget", "unmapped", "halt",
  /// "unsupported".
  std::string stop_reason;
  VA final_pc = 0;
  /// Straight-line LLVM IR module tagged with `!karyo.trace_slice`.
  std::unique_ptr<LiftedModule> module;
  std::map<std::string, uint64_t> concrete_outputs;
  std::vector<TaintedBranchSite> tainted_branches;
  TraceLiftStats stats;
  TraceObservationReport observations;
};

struct TraceSliceEvalResult {
  bool ok = false;
  bool trapped = false;
  std::string error;
  std::vector<uint64_t> outputs;
};

struct TraceVerifyResult {
  bool passed = false;
  uint32_t cases_tested = 0;
  uint32_t failing_case = 0;
  std::string reason;
  std::map<std::string, uint64_t> expected;
  std::map<std::string, uint64_t> actual;
};

/// Shared decoded, normalized, and block-DCE'd flat P-Code cache reusable across trace runs.
class PCodeTraceCache {
 public:
  explicit PCodeTraceCache(Arch arch);
  ~PCodeTraceCache();

  PCodeTraceCache(const PCodeTraceCache&) = delete;
  PCodeTraceCache& operator=(const PCodeTraceCache&) = delete;

  Arch arch() const { return arch_; }
  void clear();
  size_t cached_blocks() const;
  size_t cached_insns() const;

  struct Impl;
  Impl& impl() { return *impl_; }
  const Impl& impl() const { return *impl_; }

 private:
  Arch arch_;
  std::unique_ptr<Impl> impl_;
};

/// Copy-on-write concrete perturbation oracle reusing one paged snapshot and P-Code cache.
class ConcreteForkOracle {
 public:
  ConcreteForkOracle(Arch arch, const TraceSnapshot& base_snapshot, std::shared_ptr<PCodeTraceCache> cache = nullptr,
                     std::vector<PcHookSpec> pc_hooks = {});
  ~ConcreteForkOracle();

  ConcreteForkOracle(const ConcreteForkOracle&) = delete;
  ConcreteForkOracle& operator=(const ConcreteForkOracle&) = delete;

  /// Advances the oracle's in-RAM base checkpoint to `stop` once so subsequent `eval`/`eval_batch`
  /// calls fork directly from that checkpoint via COW dirty-page rollback.
  TraceLiftStats advance_to(const TraceStopSpec& stop);

  /// Exports the oracle's current base checkpoint (registers + committed pages) as a `TraceSnapshot`.
  TraceSnapshot snapshot() const;

  /// Current checkpoint PC of this oracle (updated by `advance_to`).
  VA entry_pc() const;

  std::map<std::string, uint64_t> eval(const std::vector<InjectSpec>& overrides,
                                       const std::vector<CaptureSpec>& captures, const TraceStopSpec& stop,
                                       TraceLiftStats* out_stats = nullptr);

  std::vector<std::map<std::string, uint64_t>> eval_batch(const std::vector<std::vector<InjectSpec>>& cases,
                                                          const std::vector<CaptureSpec>& captures,
                                                          const TraceStopSpec& stop);

  std::shared_ptr<PCodeTraceCache> cache() const;
  const std::vector<PcHookSpec>& pc_hooks() const;
  void clear_pc_hooks();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Evaluates a straight-line `!karyo.trace_slice` `LiftedModule` on concrete integer arguments
/// using Karyo's single-owner `ir_semantics` evaluators (including `AssertGuard` trap checks).
TraceSliceEvalResult eval_trace_slice(const LiftedModule& mod, const std::vector<uint64_t>& args);

/// Differential check comparing a lifted `!karyo.trace_slice` module against `ConcreteForkOracle`
/// across concrete perturbation cases to detect any symbolic-branch drift.
TraceVerifyResult verify_trace_slice_against_oracle(const LiftedModule& mod, ConcreteForkOracle& oracle,
                                                    const std::vector<std::vector<InjectSpec>>& cases,
                                                    const std::vector<CaptureSpec>& captures, const TraceStopSpec& stop,
                                                    const std::vector<std::vector<uint64_t>>& ir_args_per_case);

/// Cached SLEIGH P-Code concrete observer and lazy-taint straight-line LLVM trace slicer.
class TraceLifter {
 public:
  explicit TraceLifter(Arch arch, std::shared_ptr<PCodeTraceCache> shared_cache = nullptr);
  ~TraceLifter();

  TraceObservationReport observe(const TraceSnapshot& snap, const TraceStopSpec& stop,
                                 const TraceObserverSpec& observer = {}, bool collect_builtins = true,
                                 const std::vector<InjectSpec>& perturbations = {},
                                 const std::vector<PcHookSpec>& pc_hooks = {});

  TraceLiftResult lift_trace(const TraceSnapshot& snap, const TraceLiftOptions& opts);

  std::shared_ptr<PCodeTraceCache> cache() const { return cache_; }

 private:
  Arch arch_;
  std::shared_ptr<PCodeTraceCache> cache_;
};

}  // namespace karyo
