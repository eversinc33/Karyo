#pragma once

#include <karyo/concolic_explorer.hpp>
#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/func_summary.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>
#include <karyo/trace_lifter.hpp>
#include <karyo/ttd.hpp>
#include <karyo/types.hpp>
#include <karyo/workspace.hpp>
#include <karyo/smt_engine.hpp>

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace karyo {

struct IndirectSiteDiagnostic {
  VA insn_va = 0;
  std::string status;
  std::vector<VA> candidates;
  std::vector<VA> rejected_unmapped;
  bool complete = false;
};

struct IndirectResolveReport {
  CFG cfg;
  std::unique_ptr<LiftedModule> module;
  std::unordered_map<VA, std::vector<VA>> resolved_edges;
  std::unordered_map<VA, IndirectSiteDiagnostic> diagnostics;
  uint32_t iterations = 0;
};

/// Framed `.pdata` function lying inside a candidate `internal_ranges` region.
struct PDataCalleeInfo {
  VA begin_va = 0;
  VA end_va = 0;
  uint64_t size = 0;
  std::string name;
  std::string section_name;
  bool is_entry_function = false;
  bool has_direct_call_from_range = false;
};

/// Directed edge in a static cross-function call / VM-entry graph.
struct CallGraphEdge {
  VA from_va = 0;
  VA call_site_va = 0;
  VA to_va = 0;
  /// "direct_call" | "tail_jump" | "iat_call" | "iat_tail_jump" | "vm_entry_jump"
  std::string kind;
  std::string target_name;
  std::string target_section;
};

/// Function or IAT target node in a static cross-function call / VM-entry graph.
struct CallGraphNode {
  VA va = 0;
  VA end_va = 0;
  std::string name;
  std::string section_name;
  bool is_iat = false;
  bool is_vm_section = false;
  uint32_t depth = 0;
  uint32_t in_degree = 0;
  uint32_t out_degree = 0;
};

/// Static cross-function call and VM-entry graph rooted at `root_va`.
struct StaticCallGraph {
  VA root_va = 0;
  std::vector<CallGraphNode> nodes;
  std::vector<CallGraphEdge> edges;
  std::vector<VA> bottom_up_order;
};

/// Top-level Karyo Project tying PEImage, Disassembler, LLVMLifter, SmtEngine, and Workspace together.
class Project {
 public:
  static std::unique_ptr<Project> create(const std::string& binary_path, const std::string& workspace_dir,
                                         bool discover_functions = true);
  static std::unique_ptr<Project> open(const std::string& workspace_dir);
  static std::unique_ptr<Project> from_raw_code(Arch arch, VA image_base, VA code_va, const std::vector<uint8_t>& code,
                                                const std::string& workspace_dir);

  PEImage& image() { return *image_; }
  const PEImage& image() const { return *image_; }
  Disassembler& disasm() { return *disasm_; }
  LLVMLifter& lifter() { return *lifter_; }
  Workspace& workspace() { return *workspace_; }

  std::vector<FunctionInfo> functions() const;
  std::optional<FunctionInfo> function_info(VA va) const;
  FunctionInfo add_function(VA va, const std::string& name = "", uint64_t size_hint = 0);
  std::vector<TriageMetrics> triage(size_t limit = 20) const;

  /// Formats human/agent-readable Intel disassembly starting at `va` (linear or structured CFG).
  std::string show_disassembly(VA va, size_t max_insns = 64, bool cfg_mode = false, bool show_bytes = true,
                               const OverlayMap* overlay = nullptr) const;

  /// Scans mapped memory for exact occurrences of `pattern`.
  std::vector<VA> find_bytes(const std::vector<uint8_t>& pattern, std::optional<VA> start_va = std::nullopt,
                             std::optional<VA> end_va = std::nullopt, size_t max_hits = 4096,
                             const OverlayMap* overlay = nullptr) const;

  /// Scans mapped memory for an IDA/YARA-style hex wildcard pattern (`"48 8B ?? ??"`).
  std::vector<VA> find_pattern(const std::string& pattern, std::optional<VA> start_va = std::nullopt,
                               std::optional<VA> end_va = std::nullopt, size_t max_hits = 4096,
                               const OverlayMap* overlay = nullptr) const;

  CFG build_cfg(VA va, const OverlayMap* overlay = nullptr,
                const std::unordered_map<VA, std::vector<VA>>& extra_edges = {}, size_t max_blocks = 4096) const;

  std::unique_ptr<LiftedModule> lift_function(VA va, const OverlayMap* overlay = nullptr, const LiftOptions& opts = {},
                                              const std::unordered_map<VA, std::vector<VA>>& extra_edges = {},
                                              size_t max_blocks = 4096);

  /// Interleaved CFG <-> LLVM <-> SMT recovery loop: iteratively lifts `va`, enumerates
  /// indirect branch targets via Bitwuzla + OverlayMap, expands the CFG, and re-lifts into native
  /// LLVM `SwitchInst`s until fixpoint or `max_iters`.
  IndirectResolveReport resolve_indirect_jumps(VA va, const OverlayMap* overlay = nullptr, const LiftOptions& opts = {},
                                               uint32_t max_iters = 4, uint32_t max_targets = 32);

  /// Concrete Unicorn micro-emulation of `va` for unpacking, trace capture, and snapshots.
  EmulationResult emulate_function(VA va, const OverlayMap* overlay = nullptr, const EmulationOptions& opts = {},
                                   const EmulationInputCase* input_case = nullptr) const;

  /// Records a native Unicorn Time-Travel Debugging (TTD) session starting at `va`.
  std::shared_ptr<TtdSession> record_ttd(VA va, const OverlayMap* overlay = nullptr, const TtdRecordOptions& opts = {},
                                         const EmulationInputCase* input_case = nullptr) const;

  /// Fast-forwards concrete execution via `MicroEmulator` (`fast_forward=true`) and captures a
  /// `TraceSnapshot` (registers + active stack + writable sections + optional extra ranges).
  TraceSnapshot capture_trace_snapshot(VA va, const OverlayMap* overlay = nullptr, const EmulationOptions& opts = {},
                                       const EmulationInputCase* input_case = nullptr) const;

  /// Runs concrete P-Code observation on `snap` using the project's shared `PCodeTraceCache`.
  TraceObservationReport trace_observe(const TraceSnapshot& snap, const TraceStopSpec& stop,
                                       const TraceObserverSpec& observer = {}, bool collect_builtins = true,
                                       const std::vector<InjectSpec>& perturbations = {},
                                       const std::vector<PcHookSpec>& pc_hooks = {});

  /// Runs lazy-taint symbolic trace slicing on `snap`, returning a `!karyo.trace_slice` `LiftedModule`.
  TraceLiftResult lift_trace(const TraceSnapshot& snap, const TraceLiftOptions& opts);

  /// Creates a copy-on-write `ConcreteForkOracle` bound to `snap` and the project's shared `PCodeTraceCache`.
  std::unique_ptr<ConcreteForkOracle> create_concrete_oracle(const TraceSnapshot& snap,
                                                             std::vector<PcHookSpec> pc_hooks = {});

  /// Runs VPC-sensitive concolic CFG exploration & specialization starting at `opts.entry_va`.
  ConcolicReport explore_concolic(const ConcolicOptions& opts, const OverlayMap* overlay = nullptr);

  /// Resumes a live `ConcolicSession` with optional cleaned IR / per-site targets.
  ConcolicReport resume_concolic(std::shared_ptr<ConcolicSession> session, const ConcolicResumeOptions& resume_opts,
                                 const OverlayMap* overlay = nullptr);

  /// Builds a `VA -> CallEffect` map covering every PE IAT synthetic import stub VA and,
  /// when `scan_thunks` is true, every indirect `jmp [iat_slot]` thunk in `scan_thunk_ranges`
  /// (or all executable PE sections if empty). Symbols use the `__karyo_iat_<Name>` convention
  /// so `PEPatcher` links emitted calls directly against the PE IAT.
  std::unordered_map<VA, CallEffect> iat_callee_effects(const std::unordered_map<std::string, int>& arities = {},
                                                        const std::vector<std::pair<VA, VA>>& scan_thunk_ranges = {},
                                                        bool scan_thunks = true,
                                                        const OverlayMap* overlay = nullptr) const;

  /// Lists all `.pdata` functions intersecting `ranges`, tagging the function containing `entry_va`
  /// and whether each sibling is targeted by a direct `call`/`jmp` statically reachable from `entry_va`.
  std::vector<PDataCalleeInfo> pdata_callees_in_range(VA entry_va, const std::vector<std::pair<VA, VA>>& ranges,
                                                      const OverlayMap* overlay = nullptr) const;

  /// Convenience helper returning `[(begin_va, end_va), ...]` for every `.pdata` function intersecting
  /// `ranges` EXCEPT the `.pdata` entry containing `entry_va`, suitable for `CallBoundarySpec.external_ranges`.
  std::vector<std::pair<VA, VA>> external_ranges_from_pdata(VA entry_va,
                                                            const std::vector<std::pair<VA, VA>>& ranges) const;

  /// Builds a bounded static call / tail-jump / VM-entry / IAT graph starting from `root_va`,
  /// returning deterministic leaf-first `bottom_up_order` for modular multi-function devirtualization.
  StaticCallGraph call_graph(VA root_va, uint32_t max_depth = 6, size_t max_nodes = 256,
                             const OverlayMap* overlay = nullptr) const;

  /// Computes a static Mod/Ref, calling-convention, thunk, `__chkstk` probe, and stack-cleanup
  /// summary for `va` using bounded CFG disassembly (`max_blocks`).
  FunctionSummary summarize_function(VA va, size_t max_blocks = 64, const OverlayMap* overlay = nullptr) const;

  /// Explores a batch of functions sharing the decoded SLEIGH P-Code block cache across all items.
  std::vector<ConcolicReport> explore_concolic_batch(const std::vector<ConcolicOptions>& batch_opts,
                                                     const OverlayMap* overlay = nullptr);

  /// Runs concrete Unicorn differential testing comparing this project's `va` against a
  /// patched PE binary on disk across random and boundary input vectors.
  DifferentialTestResult differential_test_patched(VA va, const std::string& patched_pe_path,
                                                   uint32_t num_vectors = 24) const;

  /// Relocated-PE concrete equivalence verification across custom `EmulationInputCase`s
  /// (buffers/strings for `djb2`/`crc32`, caller stack args, `.data` globals, and IAT stubs).
  /// Links & relocates `candidate_mod` (or staged workspace IR) into a full in-memory patched
  /// `PEImage` via `PEPatcher::patch_pe_to_memory` when `patched_pe_path` is empty, including
  /// raw-code projects (via a synthesized in-memory PE32/PE32+ image) and optional post-startup
  /// `overlay` state.
  DifferentialTestResult verify_by_emulation(VA va, const std::vector<EmulationInputCase>& cases,
                                             const LiftedModule* candidate_mod = nullptr,
                                             const std::string& patched_pe_path = "", bool use_raw_state_shim = false,
                                             bool stub_iat = true, size_t max_insns = 100000,
                                             const OverlayMap* overlay = nullptr, const CpuidMap& cpuid = {});

  /// Compiles the specified functions (using persisted workspace IR or fresh lift) into COFF
  /// objects, links them into a `.karyo` section with detour trampolines, and writes a patched PE.
  PatchReport patch_binary(const std::string& output_pe_path, const std::vector<VA>& function_vas,
                           bool use_raw_state_shim = false, const std::vector<std::pair<VA, size_t>>& wipe_ranges = {},
                           const std::unordered_map<std::string, VA>& extra_symbols = {},
                           const PatchExtras& extras = {});

 private:
  Project() = default;

  mutable std::recursive_mutex mutex_;
  std::shared_ptr<PEImage> image_;
  std::unique_ptr<Disassembler> disasm_;
  std::unique_ptr<LLVMLifter> lifter_;
  std::unique_ptr<ConcolicExplorer> concolic_explorer_;
  std::shared_ptr<PCodeTraceCache> trace_cache_;
  std::unique_ptr<Workspace> workspace_;
};

}  // namespace karyo
