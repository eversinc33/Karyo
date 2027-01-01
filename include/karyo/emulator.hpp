#pragma once

#include <karyo/overlay.hpp>
#include <karyo/pc_hook.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/types.hpp>
#include <karyo/win32_env.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo {

struct MemWriteEvent {
  uint64_t step = 0;
  VA pc = 0;
  VA addr = 0;
  uint32_t size = 0;
  uint64_t value = 0;
  std::map<std::string, uint64_t> regs;
};

struct MemReadEvent {
  uint64_t step = 0;
  VA pc = 0;
  VA addr = 0;
  uint32_t size = 0;
  uint64_t value = 0;
  std::map<std::string, uint64_t> regs;
};

struct BreakpointHit {
  uint64_t step = 0;
  VA pc = 0;
  std::map<std::string, uint64_t> regs;
};

struct BreakpointHitSpec {
  VA pc = 0;
  /// 1-indexed hit count at which to stop execution (0 = watch only, never stops).
  uint64_t stop_on_hit = 1;
};

struct MemProtectRange {
  VA va = 0;
  size_t size = 0;
  MemPerm perm = MemPerm::None;
};

struct EmulationOptions {
  std::map<std::string, uint64_t> initial_regs;
  /// Explicit caller stack arguments (`[esp+4 + 4*i]` on x86; `[rsp+0x28 + 8*i]` on x64).
  std::vector<uint64_t> stack_args;
  /// Optional stop address (e.g., end of unpacker/decryptor stub). If omitted, runs until `ret`.
  std::optional<VA> stop_va;
  size_t max_insns = 100000;
  bool record_trace = true;
  bool count_insns = false;
  /// When true (and no per-instruction/block counting hooks are requested), skips the global
  /// `UC_HOOK_BLOCK` hook and relies on Unicorn's native instruction-count limit for maximum JIT speed.
  bool fast_forward = false;
  /// When true, maps deterministic `xor eax, eax; ret [N]` stubs at synthetic IAT addresses.
  bool stub_iat = false;
  /// Optional `[va, size]` ranges to snapshot at the end of emulation.
  std::vector<std::pair<VA, size_t>> snapshot_ranges;
  bool map_teb_peb = true;
  std::optional<VA> stack_base_override;
  /// Stack size in bytes (0 = default `MicroEmulator::kDefaultStackSize`, rounded up to 4 KB pages).
  size_t stack_size = 0;
  std::vector<std::pair<VA, size_t>> watch_write_ranges;
  size_t max_write_events = 4096;
  std::vector<std::pair<VA, size_t>> watch_read_ranges;
  size_t max_read_events = 4096;
  uint32_t stop_after_indirect_jumps = 0;
  /// Execution breakpoints: stops emulation cleanly upon reaching any PC in `break_on_pcs` and records a
  /// `BreakpointHit` with full GPR snapshot.
  std::vector<VA> break_on_pcs;
  /// Hit-counted execution breakpoints: stops cleanly on the `stop_on_hit`-th reach of `pc` and records a
  /// `BreakpointHit` with full GPR snapshot.
  std::vector<BreakpointHitSpec> break_on_pc_hits;
  /// Non-stopping execution watchpoints: records a `BreakpointHit` (with full GPR snapshot) up to `max_bp_hits` times
  /// whenever execution reaches any PC in `watch_pcs`, without halting.
  std::vector<VA> watch_pcs;
  size_t max_bp_hits = 256;
  /// When true, each `MemWriteEvent` also captures all GPRs + eflags at the moment of the write.
  bool capture_write_regs = false;
  /// When true, each `MemReadEvent` also captures all GPRs + eflags at the moment of the read.
  bool capture_read_regs = false;
  /// `cpuid` results `{eax, ebx, ecx, edx}` keyed by `(leaf, optional subleaf)`; unmatched queries
  /// fall through to Unicorn's CPU model.
  CpuidMap cpuid;
  /// Optional VirtualProtect-style page protection overrides applied in order to already-mapped
  /// page-aligned ranges before execution (last-writer-wins). When empty, strict W^X defaults apply.
  std::vector<MemProtectRange> protect_ranges;
  /// Optional PC/call hooks invoked via ranged `UC_HOOK_CODE(pc, pc)` with zero overhead on unhooked PCs.
  std::vector<PcHookSpec> pc_hooks;
  /// Optional opt-in Windows Mini-OS environment (heap, VirtualAlloc, PEB.Ldr, GetProcAddress,
  /// TLS, virtual stdio/files, CRT shims, and SEH/VEH/guard-page exception dispatch).
  std::optional<Win32EnvConfig> win32_env;
};

struct EmulationArg {
  bool is_buffer = false;
  uint64_t scalar = 0;
  std::vector<uint8_t> buffer;

  static EmulationArg from_scalar(uint64_t v) { return EmulationArg{false, v, {}}; }
  static EmulationArg from_bytes(std::vector<uint8_t> b) { return EmulationArg{true, 0, std::move(b)}; }
};

struct EmulationInputCase {
  /// High-level ABI arguments (scalars or byte buffers auto-allocated in scratch memory and bound
  /// to `rcx, rdx, r8, r9, [rsp+0x28]...` on x64 or `[esp+4], [esp+8]...` on x86).
  std::vector<EmulationArg> args;
  /// Explicit register overrides (applied after `args`).
  std::map<std::string, uint64_t> regs;
  /// Explicit caller stack arguments (appended/applied after stack `args`).
  std::vector<uint64_t> stack_args;
  /// Explicit memory patches `{va -> bytes}` applied identically to both original and candidate.
  std::map<VA, std::vector<uint8_t>> mem;
  /// Optional `[va, size]` memory ranges (globals or output buffers) verified for byte equality.
  std::vector<std::pair<VA, size_t>> compare_mem;
  /// Optional extra registers (e.g. `"edx"`, `"xmm0"`, `"xmm0_32"`, `"xmm0_hi"`) compared across A/B.
  std::vector<std::string> compare_regs;
  /// Compare primary return register (`rax`/`eax`); disabled automatically for void/XMM returns.
  bool compare_primary_ret = true;
};

struct EmulationResult {
  bool halted_cleanly = false;
  bool hit_insn_limit = false;
  bool halted_at_noreturn = false;
  uint64_t insns_executed = 0;
  VA final_pc = 0;
  std::map<std::string, uint64_t> final_regs;
  std::vector<VA> executed_pcs;
  /// True when `record_trace` hit the internal trace entry cap (250,000 instructions) and dropped subsequent PCs.
  bool trace_truncated = false;
  /// Concrete indirect branch transitions `(branch_insn_va -> target_va)` observed during trace.
  std::unordered_map<VA, std::vector<VA>> observed_indirect_edges;
  /// Captured post-execution memory slices keyed by start VA.
  std::map<VA, std::vector<uint8_t>> snapshots;
  std::vector<MemWriteEvent> mem_writes;
  std::vector<MemReadEvent> mem_reads;
  std::vector<BreakpointHit> bp_hits;
  std::vector<Win32CallEvent> api_calls;
  std::vector<Win32ExceptionEvent> exceptions;
  std::vector<Win32DynamicRegion> dynamic_regions;
  std::vector<uint8_t> stdout_bytes;
  std::vector<uint8_t> stderr_bytes;
  std::optional<uint32_t> exit_code;
  std::string error;

  /// Layers all captured `snapshots` onto `ov` (defaulting to `Constant` for VM bytecode folding).
  void apply_snapshots_to_overlay(OverlayMap& ov, MemoryMutability mut = MemoryMutability::Constant,
                                  const std::string& label = "emu_snapshot") const;
};

struct VectorDiffResult {
  uint32_t index = 0;
  /// Status: "match" | "ret_mismatch" | "abi_mismatch" | "mem_mismatch" | "both_faulted" | "one_faulted" |
  /// "budget_exceeded".
  std::string status;
  uint64_t expected_ret = 0;
  uint64_t actual_ret = 0;
  bool orig_halted = false;
  bool patched_halted = false;
  uint64_t orig_insns = 0;
  uint64_t patched_insns = 0;
  std::string reason;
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
  std::vector<VectorDiffResult> results;
};

/// Unicorn-backed concrete x86 / x86-64 micro-emulator for unpacking, VM bytecode
/// snapshot capture, trace-guided indirect branch discovery, and differential testing.
class MicroEmulator {
 public:
  static const VA kDefaultStackBase;
  static constexpr size_t kDefaultStackSize = 0x80000;
  static const VA kTebBase64;
  static const VA kPebBase64;
  static const VA kTebBase32;
  static const VA kPebBase32;
  static constexpr size_t kTebPebSize = 0x2000;
  static constexpr size_t kTebPebSize32 = 0x1000;
  static constexpr VA kKUserSharedDataVa = VA{0x7FFE} << 16;
  static constexpr size_t kKUserSharedDataSize = 0x1000;

  /// Resolves the validated page-aligned `[out_base, out_base + out_size)` stack window for `opts`.
  static bool resolve_stack_layout(Arch arch, const EmulationOptions& opts, VA& out_base, size_t& out_size,
                                   std::string* out_err = nullptr);

  explicit MicroEmulator(Arch arch);
  ~MicroEmulator();

  Arch arch() const { return arch_; }

  EmulationResult emulate(const PEImage& image, VA start_va, const OverlayMap* overlay = nullptr,
                          const EmulationOptions& opts = {}) const;

  static DifferentialTestResult differential_test(const PEImage& image_a, VA va_a, const PEImage& image_b, VA va_b,
                                                  uint32_t num_vectors = 24, size_t max_insns = 100000,
                                                  const OverlayMap* base_overlay_a = nullptr,
                                                  const OverlayMap* base_overlay_b = nullptr,
                                                  const CpuidMap& cpuid = {});

  /// Runs structured concrete equivalence verification between `(image_a, va_a)` and a relocated
  /// `(image_b, va_b)` across caller-supplied `EmulationInputCase`s (supporting pointer/buffer
  /// arguments like strings for `djb2`/`crc32`, caller stack args, global memory checks, and IAT stubs).
  static DifferentialTestResult verify_by_emulation(const PEImage& image_a, VA va_a, const PEImage& image_b, VA va_b,
                                                    const std::vector<EmulationInputCase>& cases,
                                                    const OverlayMap* base_overlay_a = nullptr,
                                                    const OverlayMap* base_overlay_b = nullptr, bool stub_iat = true,
                                                    size_t max_insns = 100000, const CpuidMap& cpuid = {});

  /// Marshals a structured `EmulationInputCase` into `opts` and `ov` (plus optional `mirror_ov`),
  /// allocating buffer arguments at a dynamic conflict-free page-aligned scratch base.
  static void marshal_input_case(Arch arch, const EmulationInputCase& ic, EmulationOptions& opts, OverlayMap& ov,
                                 OverlayMap* mirror_ov = nullptr, const PEImage* image_a = nullptr,
                                 const PEImage* image_b = nullptr,
                                 std::vector<std::pair<VA, size_t>>* out_arg_buffers = nullptr);

 private:
  Arch arch_;
};

}  // namespace karyo
