#pragma once

#include <karyo/disasm.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/types.hpp>
#include <karyo/win32_abi_db.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo {

struct ConcolicSession;
struct MemoryArenaSpec;

/// Declarative expression tree evaluated over a `ConcolicStateView` to extract VPC (`VIP`),
/// rolling decryption keys, or custom context slots at C++ speed without Python GIL overhead.
enum class StateExprKind : uint8_t {
  Const = 0,
  Reg = 1,
  Mem = 2,
  Add = 3,
  Sub = 4,
  And = 5,
  Or = 6,
  Xor = 7,
  Shl = 8,
  LShr = 9,
};

struct StateExpr {
  StateExprKind kind = StateExprKind::Const;
  uint64_t imm = 0;
  std::string reg_name;
  uint32_t byte_width = 8;
  std::shared_ptr<StateExpr> lhs;
  std::shared_ptr<StateExpr> rhs;

  static std::shared_ptr<StateExpr> make_const(uint64_t val);
  static std::shared_ptr<StateExpr> make_reg(std::string name);
  static std::shared_ptr<StateExpr> make_mem(std::shared_ptr<StateExpr> addr, uint32_t byte_width = 8);
  static std::shared_ptr<StateExpr> make_bin(StateExprKind kind, std::shared_ptr<StateExpr> a,
                                             std::shared_ptr<StateExpr> b);
};

/// Read-only view into the concrete/symbolic machine state at a node transition, passed to
/// `StateExpr` evaluators and optional Python `node_key_fn` / `call_boundary_fn` hooks.
class ConcolicStateView {
 public:
  virtual ~ConcolicStateView() = default;

  virtual std::optional<uint64_t> read_reg(const std::string& name) const = 0;
  virtual std::optional<uint64_t> read_mem(VA va, uint32_t size) const = 0;
  virtual VA pc() const { return 0; }
  virtual VA from_va() const { return 0; }
  std::optional<uint64_t> eval(const StateExpr& expr) const;
};

/// Promotable virtual memory region mapped to a local `addrspace(0)` byte-array alloca in the
/// emitted LLVM function so LLVM `SROA` scalarizes virtual registers and stack slots.
struct MemoryArenaSpec {
  std::string name;
  VA base_va = 0;
  uint64_t size = 0;
  /// Explicit opt-in for thread-private arenas (e.g. a single-threaded VM context pool): when true,
  /// concrete `LOCK`-prefixed atomic operations inside this arena evaluate against local arena shadow
  /// memory instead of emitting opaque `atomicrmw`/`cmpxchg` barriers (still failing closed on
  /// symbolic addresses or external-call clobbers). Defaults to `false` (preserving atomic barriers).
  bool thread_private = false;
};

/// Configures how exploration graph nodes `NodeKey = (addr, vpc, rsp, state_hash)` are keyed.
/// Describes dispatcher stack window values plus return address and configured key expressions.
struct NodeKeySpec {
  /// Expression extracting the Virtual Program Counter (`VIP` / `VPC`). Evaluates to `0` if unset
  /// or currently symbolic/uninitialized (e.g. inside `VMENTER` before `VIP` is loaded).
  std::shared_ptr<StateExpr> vpc_expr;

  /// Native code ranges `[lo, hi)` where concrete `RSP`/`ESP` is included in `NodeKey.rsp`.
  /// If empty and `track_rsp_always` is false, `NodeKey.rsp` is `0`.
  std::vector<std::pair<VA, VA>> track_rsp_in_ranges;
  bool track_rsp_always = false;

  /// When true, includes the concrete internal call stack (or `[RSP]` when the call stack is
  /// empty, e.g. `push <reg>; ret` handler dispatch) in `NodeKey` and `state_hash` to disambiguate
  /// shared internal helper call sites even when helpers push locals or save registers.
  bool hash_call_stack = true;

  /// Additional concrete `StateExpr` values hashed into `state_hash` when `vpc != 0` (e.g., primary
  /// rolling decryption key `[rbp + rkey_off]`).
  std::vector<std::shared_ptr<StateExpr>> key_exprs;

  /// Native code ranges `[lo, hi)` considered shared VM entry/re-entry dispatchers (`in_dispatcher`
  /// is true when `vpc == 0` OR `next_addr` falls in `dispatcher_ranges`).
  std::vector<std::pair<VA, VA>> dispatcher_ranges;

  /// Stack window `[RSP .. RSP + dispatcher_stack_window]` scanned during dispatcher execution for
  /// pushed bytecode RVAs / return stubs matching `dispatcher_stack_value_ranges` (0 = disabled).
  uint64_t dispatcher_stack_window = 0;

  /// Value intervals `[lo, hi)` hashed when scanning the dispatcher stack window (e.g., VM code VAs
  /// `[vm_lo, text_end)` and bytecode RVAs `[min_rva, text_rva_end)`).
  std::vector<std::pair<uint64_t, uint64_t>> dispatcher_stack_value_ranges;

  /// Native range-based register hashing: hash every concrete pointer-sized GPR (other than SP)
  /// whose value lies in any `[lo, hi)` interval (eliminates per-node Python `custom_key_fn` callbacks
  /// for rolling/unfixed VIP registers).
  std::vector<std::pair<uint64_t, uint64_t>> hash_regs_in_ranges;

  /// Optional custom callback `(state, next_addr, default_ctx) -> state_hash` (usable from C++ or Python).
  std::function<uint64_t(const ConcolicStateView&, VA, uint64_t)> custom_key_fn;
};

/// Structural exploration graph node identity.
/// `state_hash` is a fast ordering prefix, never the sole identity: structural key fields
/// (`branch_tag`, `tos`, `custom_key`, `disp_stack_vals`, `key_expr_vals`, `reg_range_vals`)
/// are compared directly so hash collisions or constant `custom_key_fn` return values never
/// merge distinct keyed states.
struct ConcolicNodeKey {
  VA addr = 0;
  VA vpc = 0;
  uint64_t rsp = 0;
  uint64_t state_hash = 0;
  uint32_t split_id = 0;

  uint8_t branch_tag = 0;
  bool has_tos = false;
  VA tos = 0;
  std::vector<VA> call_stack;
  bool has_custom_key = false;
  uint64_t custom_key = 0;
  std::vector<std::pair<VA, uint64_t>> disp_stack_vals;
  std::vector<std::pair<uint32_t, uint64_t>> key_expr_vals;
  std::vector<std::pair<uint32_t, uint64_t>> reg_range_vals;

  bool operator<(const ConcolicNodeKey& o) const {
    if (addr != o.addr) return addr < o.addr;
    if (vpc != o.vpc) return vpc < o.vpc;
    if (rsp != o.rsp) return rsp < o.rsp;
    if (state_hash != o.state_hash) return state_hash < o.state_hash;
    if (split_id != o.split_id) return split_id < o.split_id;
    if (branch_tag != o.branch_tag) return branch_tag < o.branch_tag;
    if (has_tos != o.has_tos) return has_tos < o.has_tos;
    if (tos != o.tos) return tos < o.tos;
    if (call_stack != o.call_stack) return call_stack < o.call_stack;
    if (has_custom_key != o.has_custom_key) return has_custom_key < o.has_custom_key;
    if (custom_key != o.custom_key) return custom_key < o.custom_key;
    if (disp_stack_vals != o.disp_stack_vals) return disp_stack_vals < o.disp_stack_vals;
    if (key_expr_vals != o.key_expr_vals) return key_expr_vals < o.key_expr_vals;
    return reg_range_vals < o.reg_range_vals;
  }

  bool operator==(const ConcolicNodeKey& o) const = default;
};

/// Calling convention for 32-bit x86 external calls (`Auto` infers stdcall vs cdecl from `stdcall_pop_bytes`).
enum class X86CallingConv : uint8_t {
  Auto = 0,
  Cdecl = 1,
  StdCall = 2,
  ThisCall = 3,
  FastCall = 4,
};

/// Rich effect specification returned by `CallBoundarySpec::custom_call_effect_fn` or registered in
/// `CallBoundarySpec::callee_effects` / `site_effects`.
struct CallEffect {
  std::string symbol_name;
  int arity = 4;
  uint32_t stdcall_pop_bytes = 0;
  X86CallingConv calling_conv = X86CallingConv::Auto;
  /// Return value width in bits (`0` = default pointer width; `64` on x86 models an `EDX:EAX` pair).
  uint32_t ret_bits = 0;
  bool is_noreturn = false;
  bool is_variadic = false;
  bool clobber_writable_image = false;
  /// When true, this call may modify `MemoryMutability::Constant` image pages (e.g. `VirtualProtect` /
  /// `WriteProcessMemory` / self-modifying code), preventing `karyo.preserves_const_overlay` from being attached.
  bool clobber_constant_memory = false;
  std::vector<std::pair<VA, uint64_t>> clobber_ranges;
  /// Register names preserved across this call (empty = standard Win64 / x86 callee-saved ABI).
  std::vector<std::string> preserved_regs;
};

/// Applies a `Win32ApiSig` from `win32_abi_db` to `eff` consistently across concolic exploration
/// and `Project::iat_callee_effects`.
inline void apply_win32_api_sig(const Win32ApiSig& sig, Arch arch, CallEffect& eff) {
  if (arch == Arch::X86 && sig.is_x64_only) {
    if (sig.is_noreturn) eff.is_noreturn = true;
    return;
  }
  if (sig.has_known_arity()) {
    eff.arity = static_cast<int>(sig.num_args);
  }
  if (arch == Arch::X86) {
    if (sig.is_fastcall) {
      if (eff.calling_conv == X86CallingConv::Auto) {
        eff.calling_conv = X86CallingConv::FastCall;
      }
      if (eff.stdcall_pop_bytes == 0) {
        eff.stdcall_pop_bytes = sig.x86_stdcall_pop_bytes();
      }
    } else if (!sig.is_stdcall) {
      if (eff.calling_conv == X86CallingConv::Auto) {
        eff.calling_conv = X86CallingConv::Cdecl;
      }
      eff.stdcall_pop_bytes = 0;
    } else if (eff.stdcall_pop_bytes == 0) {
      eff.stdcall_pop_bytes = sig.x86_stdcall_pop_bytes();
    }
  }
  if (sig.is_noreturn) {
    eff.is_noreturn = true;
  }
  if (sig.is_variadic) {
    eff.is_variadic = true;
  }
}

/// Populates baseline IAT symbol, x86 calling-convention/stack-cleanup, variadic, and noreturn
/// fields on `out_eff` from `binding` + `win32_abi_db` (and x86 COFF `@N` decoration fallback).
void populate_iat_effect_base(const IATImportBinding& binding, Arch arch, CallEffect& out_eff);

/// Returns true iff `eff` carries enough ABI information on `arch` that exploration does not need
/// to fall back to unknown-API heuristic arity/cleanup guessing.
inline bool is_call_effect_abi_resolved(Arch arch, const CallEffect& eff) {
  if (eff.arity >= 0 || eff.is_variadic) return true;
  if (arch == Arch::X86) {
    if (eff.stdcall_pop_bytes > 0) return true;
    if (eff.calling_conv == X86CallingConv::StdCall || eff.calling_conv == X86CallingConv::ThisCall ||
        eff.calling_conv == X86CallingConv::FastCall) {
      return true;
    }
  }
  return false;
}

/// Post-exploration IR optimization level.
enum class ConcolicOptLevel : uint8_t {
  None = 0,
  RegsOnly = 1,
  Full = 2,
  Minimal = 3,
};

/// Configures VM internal code vs. external call / VMEXIT / re-entry boundaries.
struct CallBoundarySpec {
  /// Optional end VA of the function prologue being devirtualized.
  /// Jumps/calls to `ConcolicOptions::entry_va` itself (self-recursion) or to `external_ranges`
  /// outside `(entry_va, entry_end_va)` are emitted as external calls rather than inlined.
  VA entry_end_va = 0;

  /// Executable ranges to step through and specialize into the lifted function.
  /// If empty, defaults to all mapped executable sections not matched by `external_ranges`.
  /// When both `internal_ranges` and `external_ranges` match a target, the narrower (more specific) range wins.
  std::vector<std::pair<VA, VA>> internal_ranges;

  /// Executable ranges treated as opaque external call boundaries rather than inlined.
  std::vector<std::pair<VA, VA>> external_ranges;

  /// When non-zero, automatically inline tiny leaf helpers / outlined micro-gadgets (<= N
  /// straight-line instructions ending in `ret` with no calls or indirect branches) even if
  /// they fall outside `internal_ranges`.
  uint32_t auto_inline_max_insns = 0;

  /// Helper VAs (such as MSVC `__chkstk`) treated as register-preserving stack-probe no-ops.
  std::unordered_set<VA> noop_vas;

  /// Callee VAs that never return (e.g. `KeBugCheckEx`, `__report_gsfailure`, `ExitProcess`).
  std::unordered_set<VA> noreturn_vas;

  /// Target VAs where exploration pauses without inlining or synthesizing an external call,
  /// emitting an open `@karyo.jump_indirect` site (`target_kind == "deferred"`) that is not
  /// auto-expanded by `finite_domain` or `use_smt`. Resume explicitly via `site_targets` or by
  /// removing the VA from `defer_vas` in `resume(config=...)`.
  std::unordered_set<VA> defer_vas;

  /// Explicit callee overrides `target_va -> CallEffect`.
  std::unordered_map<VA, CallEffect> callee_effects;

  /// Optional per-call-site effect overrides `call_insn_va -> CallEffect` (also applied to indirect calls).
  std::unordered_map<VA, CallEffect> site_effects;

  /// Optional forced control-flow overrides `insn_va -> target_vas` (keyed by exact terminating
  /// transfer instruction VA matching `JumpIndirectSiteInfo::insn_va` and operand 1 of `@karyo.jump_indirect`;
  /// 1 target = open switch with 1 case, >1 = multi-case open switch).
  std::unordered_map<VA, std::vector<VA>> force_succ;

  /// Minimum clobber window (bytes) applied around concrete stack pointer arguments across external calls.
  uint64_t stack_out_param_sync_bytes = 32;

  /// Opt-in: automatically classify MSVC `__security_check_cookie` targets matching the PE Load Config cookie as no-op
  /// helpers.
  bool auto_noop_security_cookie = false;

  /// Opt-in: speculatively emit indirect tail-calls for non-`call` indirect transfers outside `dispatcher_ranges`
  /// when `[RSP]` holds `sentinel_va` or an in-image return address.
  bool speculative_indirect_tail_calls = false;

  /// Upper bound on inferred call arity for external/indirect calls without an explicit `CallEffect::arity >= 0`
  /// or x86 `stdcall_pop_bytes` (`0` = default cap of 32; non-zero clamps inferred arity without affecting
  /// explicit arities or x86 callee-cleanup stack pop counts).
  uint32_t max_inferred_call_arity = 0;

  /// Optional rich custom callback `(state, target_va) -> optional<CallEffect>`.
  std::function<std::optional<CallEffect>(const ConcolicStateView&, VA)> custom_call_effect_fn;
};

/// Configures memory aliasing, writable-section handling, and promotable arena regions.
struct ConcolicMemorySpec {
  /// When true, non-constant `Mutable` image sections (`.data`/`.bss`) are treated as unknown unless
  /// written during exploration or explicitly marked `Constant` in the `OverlayMap`.
  bool writable_image_unknown = false;
  /// When true, stores through non-concrete addresses also mark base `OverlayMap` `Mutable`
  /// image sections unknown (path-local `mem_ov` stores outside stack/arenas are always invalidated).
  bool symbolic_store_invalidates_writable = false;
  /// When true (default), symbolic stores that may alias the local stack invalidate concrete
  /// stack overlay bytes (narrowed to exact two-valued targets or provable byte ranges when possible),
  /// and locked/atomic stack RMWs (`xchg [rsp], reg`) lower conservatively as atomic instructions
  /// once `stack_addr_escaped` becomes true.
  /// Set false to preserve concrete stack overlay bytes across obfuscated/predicated symbolic stores
  /// and continue concrete propagation on local-stack atomic RMWs even after a stack pointer escapes.
  bool symbolic_store_invalidates_stack = true;
  /// Additional promotable memory arenas (e.g., `MemoryArenaSpec{"vmctx", ctx_va - 0x100, 0x700}`).
  /// The synthetic frame `[stack_base, stack_top + shadow)` is automatically promoted as `"karyo_cstack"`.
  std::vector<MemoryArenaSpec> arenas;
};

/// Configures exploration node, revisit, and loop-split budgets.
struct ConcolicBudgetSpec {
  uint32_t max_nodes = 25000;
  uint32_t max_node_revisits = 16;
  uint32_t max_node_splits = 64;
  /// Separate split budget for loops whose incoming state has no symbolic registers/memory
  /// (e.g., 500–2,000 iteration VM handler-table relocation loops).
  uint32_t max_concrete_loop_iters = 2048;
};

/// Configures indirect-target enumeration and RSP recovery.
struct ConcolicIndirectSpec {
  /// Run fast static clone + `FiniteDomain` indirect-target expansion rounds after the worklist drains.
  bool finite_domain = true;
  /// When true (default), `BlockEvaluator` creates `ValueGraph::kImageLoad` nodes for bounded
  /// constant-overlay loads during walking; set false to skip in-walk LUT/table forking while
  /// keeping LLVM refinement rounds active.
  bool image_loads_in_walk = true;
  /// Maximum internal indirect-target resolution rounds per `explore()` / `resume()` call (0 disables).
  uint32_t max_rounds = 128;
  /// Explicit opt-in for SMT indirect-target enumeration (`SmtEngine::enumerate_indirect_targets`)
  /// when static finite-domain expansion makes no progress and CFG size <= `smt_max_blocks`.
  bool use_smt = false;
  uint32_t smt_timeout_ms = 1500;
  uint32_t smt_max_blocks = 128;
  /// Maximum post-coalesced CFG block count eligible for fast cloned optimization during indirect
  /// refinement and resume state recovery (`0` disables the cap).
  uint32_t max_refine_blocks = 16384;
  /// Probe pending indirect sites with unknown `RSP` via a fast cloned optimization pass during `resume()`.
  bool recover_rsp_on_resume = true;
  /// Opt-in: recover proven constant symbolic GPRs (via `"karyo.regs"` operand bundles) alongside
  /// `RSP` during indirect refinement and `resume()` (filtered by key-aware ancestor compatibility
  /// on cycle-closing sites).
  bool recover_regs = false;
  /// Opt-in: when true, indirect refinement and resume state recovery run pre-GVN + post-GVN
  /// `passes::fold_luts` on a fresh coalesced clone from `raw_mod` when fast clone optimization
  /// leaves open sites unresolved or unprobed.
  bool refine_fold_luts = false;
};

/// Configures post-exploration IR lowering, arena attachment, and LLVM optimization passes.
struct ConcolicPostOptSpec {
  /// Optimization level: `Full` (default, 3-round SROA/GVN/MBA/O3), `Minimal` (fast arena promotion,
  /// lightweight register SROA, stack localization, and single-pass cleanup or custom `pipeline`),
  /// `RegsOnly` (lightweight `sroa,simplifycfg` on direct-SSA IR without algebraic/O3 passes), or
  /// `None` (raw lifted IR).
  ConcolicOptLevel level = ConcolicOptLevel::Full;
  /// Optional custom Round-3 pass pipeline (empty = default
  /// `cleanup_split_phis,default<O3>,mba_simplify,flag_compare_fold,branch_cond_prop,finite_set_prop,adce`).
  std::string pipeline;
  /// Runs Trail of Bits CoBRA MBA simplification during Round 2 optimization.
  bool run_cobra_mba = false;
  /// Defers `instcombine` (using `instsimplify` in Round 1) until after arena unanchoring,
  /// stack forwarding, dead-store elimination, and a pre-GVN `FoldLutsPass` (`fold_luts`) loop,
  /// then runs `fold_luts` once more after Round-3 scalar `default<O3>` (when
  /// `level == ConcolicOptLevel::Full`), preventing `instcombine` PHI-load sinking and GVN PRE
  /// `phi ptr addrspace(1)` from obscuring constant-overlay LUT cones while avoiding scanning
  /// unforwarded dead stack loads.
  bool fold_luts_before_gvn = false;
  /// Anchor arena allocas across Round-1 SROA and re-home dynamic arena-derived `addrspace(1)`
  /// accesses (e.g. `rep stosb` or indexed stack buffers) onto their arena allocas.
  bool attach_dynamic_arena_accesses = true;
  /// When true, retain internal `"karyo.ret"` / `"karyo.rsp"` / `"karyo.regs"` operand bundles on
  /// open indirect transfer sites in the returned IR so caller-side optimization passes can simplify
  /// predicates before passing the module back to `resume(resume_ir=...)`. Strip them before final
  /// emission with `passes::strip_site_bundles` (`"strip_site_bundles"`).
  bool keep_site_bundles = false;
};

struct ConcolicOptions {
  static constexpr VA kDefaultStackBase64 =
      0x5000000F0000ULL;  // KARYO-ALLOW: default synthetic 64-bit concolic stack base
  static constexpr VA kDefaultStackTop64 =
      0x500000100000ULL;  // KARYO-ALLOW: default synthetic 64-bit concolic stack top
  static constexpr VA kDefaultSentinelVa64 =
      0x000000500000FFFFULL;                                  // KARYO-ALLOW: default synthetic 64-bit return sentinel
  static constexpr VA kDefaultTebBase64 = 0x7FFDF0000000ULL;  // KARYO-ALLOW: default synthetic 64-bit TEB base

  static constexpr VA kDefaultStackBase32 = 0x500F0000ULL;  // KARYO-ALLOW: default synthetic 32-bit concolic stack base
  static constexpr VA kDefaultStackTop32 = 0x50100000ULL;   // KARYO-ALLOW: default synthetic 32-bit concolic stack top
  static constexpr VA kDefaultSentinelVa32 = 0x5000FFFFULL;  // KARYO-ALLOW: default synthetic 32-bit return sentinel
  static constexpr VA kDefaultTebBase32 = 0x7FFDF000ULL;     // KARYO-ALLOW: default synthetic 32-bit TEB base

  VA entry_va = 0;
  std::string func_name;

  bool fresh_stack = true;
  VA stack_base = kDefaultStackBase64;
  VA stack_top = kDefaultStackTop64;
  VA sentinel_va = kDefaultSentinelVa64;
  VA teb_base = kDefaultTebBase64;

  /// When set, every `rdtsc` / `rdtscp` yields this timestamp instead of a symbolic value
  /// (`rdtscp` additionally sets `ECX`/`RCX` (`IA32_TSC_AUX`) to `0`).
  std::optional<uint64_t> concrete_tsc;
  /// `cpuid` results `{eax, ebx, ecx, edx}` keyed by `(leaf, optional subleaf)` via `CpuidMap`.
  CpuidMap concrete_cpuid;

  /// Normalizes default 64-bit synthetic stack/sentinel/TEB addresses to 32-bit defaults when `arch == Arch::X86`.
  void normalize_for_arch(Arch arch);

  std::map<std::string, uint64_t> initial_regs;
  /// Architectural registers left symbolic on entry (defaults to Win64 `RCX,RDX,R8,R9` or x86 `ECX,EDX`).
  std::vector<std::string> symbolic_regs;
  /// When true (default), all non-argument general-purpose registers not listed in `initial_regs`
  /// (excluding `RSP`/`ESP` and `GS_OFFSET`/`FS_OFFSET`) start symbolic (`@karyo.intrinsic.entry_reg`)
  /// rather than concrete zero.
  bool symbolic_non_arg_regs = true;
  uint32_t num_args = 4;
  bool symbolic_caller_stack_args = true;

  /// Controls symbolic path forking policies during concolic exploration.
  struct ForkPolicy {
    /// Forks on symbolic x86 `SETcc` instructions (restricted to `setcc_ranges` when non-empty),
    /// concretizing the destination byte to `1`/`0` in each arm and tagging `NodeKey` polarity.
    bool fork_on_setcc = false;
    /// Forks on symbolic two-valued `CPUI_LOAD` addresses (independent of `call_boundary.internal_ranges`).
    bool fork_two_val_loads = false;
    /// Optional `[start_va, end_va)` filter scoping `fork_on_setcc`; empty means all instructions.
    std::vector<std::pair<VA, VA>> setcc_ranges;
  } fork_policy;

  ConcolicMemorySpec memory;
  NodeKeySpec node_key;
  CallBoundarySpec call_boundary;
  ConcolicBudgetSpec budgets;
  ConcolicIndirectSpec indirect;
  ConcolicPostOptSpec post_opt;
};

/// Options for incremental resumption of a live `ConcolicSession`.
struct ConcolicResumeOptions {
  std::shared_ptr<const LiftedModule> resume_module;
  std::unordered_map<uint64_t, std::vector<VA>> site_targets;
  std::unordered_map<std::string, std::vector<VA>> site_targets_by_name;
  std::unordered_set<uint64_t> prune_dead_sites;
  std::optional<ConcolicOptions> updated_options;
  /// When true (default), probe `resume_module` and a fast clone of `last_raw_lift_` to recover
  /// constant `RSP`, opt-in symbolic GPRs (`recover_regs`), and local-stack key slots before
  /// injecting planned targets. Set false (e.g. on cycle-closing rounds) to skip all IR state
  /// recovery probing while still honoring `site_targets`, `prune_dead_sites`, and `resume_module`
  /// target harvesting.
  bool probe_resume_ir_state = true;
};

struct ConcolicNodeInfo {
  VA addr = 0;
  VA vpc = 0;
  uint64_t rsp = 0;
  uint64_t state_hash = 0;
  uint32_t split_id = 0;
  uint32_t revisit_count = 0;
};

struct ConcolicUnresolvedSite {
  VA block_va = 0;
  VA vpc = 0;
  std::string kind;
};

/// Structured open indirect jump/call/ret/tail-call site metadata.
struct JumpIndirectSiteInfo {
  uint64_t site_id = 0;
  std::string block_name;
  VA insn_va = 0;
  VA block_va = 0;
  VA vpc = 0;
  uint64_t rsp = 0;
  uint64_t state_hash = 0;
  std::string xfer_kind = "jmp";  // "jmp" | "call" | "ret" | "tail_call"
  std::string target_ssa_name;
  std::string target_kind = "symbolic";  // "symbolic" | "two_val" | "partial"
  std::optional<std::pair<VA, VA>> two_vals;
  std::string target_expr_preview;
};

/// Telemetry for every executed x86 `RET` (`CPUI_RETURN`) site.
struct ConcolicRetSite {
  VA ret_va = 0;
  VA from_vpc = 0;
  std::optional<uint64_t> rsp_at_ret;
  std::optional<int64_t> stack_top_delta;
  std::string outcome;  // "vm_exit_sentinel" | "internal_ret" | "symbolic_indirect" | "unmapped"
  std::optional<VA> target_va;
  std::string target_expr_preview;
};

/// Diagnostic recorded when concolic exploration encounters an imported API whose ABI is not
/// in `win32_abi_db` (or lacks parameter count on x86-64) and has no user `CallEffect` override.
struct UnknownApiDiagnostic {
  VA synth_va = 0;
  VA iat_va = 0;
  std::string dll;
  std::string name;
  std::string message;
};

/// Per-VA hot-spot summary collected from the concolic walk graph.
struct WalkHotVa {
  VA va = 0;
  uint32_t node_count = 0;
  uint32_t total_revisits = 0;
  uint32_t max_splits = 0;
  bool is_loop_header = false;
};

/// Loop-header widening telemetry collected from the concolic walk graph.
struct WalkLoopHeaderInfo {
  VA va = 0;
  uint32_t revisit_count = 0;
  std::vector<std::string> widened_regs;
  uint32_t widened_stack_slots = 0;
};

/// Summary of external callees reached during concolic exploration.
struct WalkExternalCallSummary {
  VA target_va = 0;
  std::string symbol_name;
  uint32_t call_count = 0;
  bool abi_known = true;
  bool preserves_const_overlay = false;
};

/// Read-only walk hot-spot, loop-header, budget, and external-call profile attached to `ConcolicReport`.
struct ConcolicWalkProfile {
  /// "" | "max_nodes" | "max_node_revisits" | "max_node_splits" | "max_refine_blocks"
  std::string budget_hit;
  VA budget_hit_va = 0;
  uint32_t total_live_nodes = 0;
  uint32_t loop_header_count = 0;
  std::vector<WalkHotVa> hot_vas;
  std::vector<WalkLoopHeaderInfo> loop_headers;
  std::vector<WalkExternalCallSummary> external_calls;
};

struct ConcolicReport {
  std::unique_ptr<LiftedModule> module;
  uint32_t nodes_emitted = 0;
  uint32_t unique_nodes = 0;
  uint32_t unique_vstates = 0;
  uint32_t external_calls = 0;
  /// Number of live resolved exit paths to `sentinel_va` (direct, `force_succ`, `resume`, or post-opt folded).
  uint32_t vm_exits = 0;
  uint32_t merge_widens = 0;
  uint32_t fastfails = 0;
  uint32_t split_cap_hits = 0;
  uint32_t revisit_cap_hits = 0;
  uint32_t max_nodes_hits = 0;
  bool vip_symbolized = false;
  VA first_vip_lost_va = 0;
  VA first_rsp_lost_va = 0;
  std::vector<ConcolicNodeInfo> places;
  std::vector<std::pair<uint32_t, uint32_t>> edges;
  std::vector<ConcolicUnresolvedSite> unresolved_sites;
  std::vector<JumpIndirectSiteInfo> jump_indirect_sites;
  std::vector<ConcolicRetSite> ret_sites;
  std::vector<UnknownApiDiagnostic> unknown_apis;
  std::unordered_map<VA, std::vector<VA>> resolved_indirect;
  ConcolicWalkProfile walk_profile;
  /// Sorted, deduplicated LLVM basic block names present in `module` that were created,
  /// re-evaluated, or structurally affected during this `explore()` / `resume()` round.
  std::vector<std::string> dirty_blocks;
  std::shared_ptr<ConcolicSession> session;
};

/// VPC-sensitive concolic CFG explorer & specialization engine backed by Ghidra SLEIGH + LLVM 19.
class ConcolicExplorer {
 public:
  ConcolicExplorer(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh);
  ~ConcolicExplorer();

  ConcolicReport explore(const OverlayMap& overlay, const ConcolicOptions& opts);
  ConcolicReport resume(const OverlayMap& overlay, std::shared_ptr<ConcolicSession> session,
                        const ConcolicResumeOptions& resume_opts);

  /// Explores a batch of functions sharing the decoded SLEIGH P-Code block cache across all runs
  /// so VM dispatchers and handlers are decoded/normalized at most once.
  std::vector<ConcolicReport> explore_batch(const OverlayMap& overlay, const std::vector<ConcolicOptions>& batch_opts);

  void clear_cache();
  size_t cached_block_count() const;

 private:
  const PEImage& image_;
  Disassembler& disasm_;
  SleighEngine& sleigh_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace karyo
