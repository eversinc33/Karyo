#pragma once

#include <karyo/disasm.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/types.hpp>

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

/// Copy-on-Write 256-byte page overlay tracking concrete vs. symbolic bytes during concolic
/// exploration:
///   kAbsent   (-3): not modified (falls back to base OverlayMap)
///   kCleanSym (-2): symbolic, synced with target memory (no pre-call stack flush needed)
///   kDirtySym (-1): symbolic, modified in local arena/stack (flush before external call if aliased)
///   0..255        : known concrete byte value
class SymMemOverlay {
 public:
  static constexpr int16_t kAbsent = -3;
  static constexpr int16_t kCleanSym = -2;
  static constexpr int16_t kDirtySym = -1;

  using Page = std::array<int16_t, 256>;
  using PagePtr = std::shared_ptr<Page>;

  int16_t get(VA va) const;
  void set(VA va, int16_t v);
  bool has_dirty_in_range(VA va, uint32_t size) const;

  bool operator==(const SymMemOverlay& other) const;
  bool operator!=(const SymMemOverlay& other) const { return !(*this == other); }
  /// Full-state FNV-1a hash of every overlay page, used by optional full state keying.
  uint64_t hash() const;

  /// Performs sound abstract join (widening mismatched concrete bytes to symbolic).
  /// Returns true if `this` changed.
  bool merge_from(const SymMemOverlay& other, const OverlayMap& base_mem);

 private:
  std::map<uint64_t, PagePtr> pages_;
};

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
  static std::shared_ptr<StateExpr> make_mem(std::shared_ptr<StateExpr> addr,
                                             uint32_t byte_width = 8);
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
  std::optional<uint64_t> eval(const StateExpr& expr) const;
};

/// Promotable virtual memory region mapped to a local `addrspace(0)` byte-array alloca in the
/// emitted LLVM function so LLVM `SROA` scalarizes virtual registers and stack slots.
struct MemoryArenaSpec {
  std::string name;
  VA base_va = 0;
  uint64_t size = 0;
};

/// Configures how exploration graph nodes `NodeKey = (addr, vpc, rsp, state_hash)` are keyed.
/// `state_hash` mirrors the GT devirt `callCtxOf`: dispatcher stack window values plus the
/// return address and configured rolling-key/state expressions.
struct NodeKeySpec {
  /// Expression extracting the Virtual Program Counter (`VIP` / `VPC`). Evaluates to `0` if unset
  /// or currently symbolic/uninitialized (e.g. inside `VMENTER` before `VIP` is loaded).
  std::shared_ptr<StateExpr> vpc_expr;

  /// Native code ranges `[lo, hi)` where concrete `RSP`/`ESP` is included in `NodeKey.rsp`.
  /// If empty and `track_rsp_always` is false, `NodeKey.rsp` is `0`.
  std::vector<std::pair<VA, VA>> track_rsp_in_ranges;
  bool track_rsp_always = false;

  /// When true and `vpc != 0`, hashes `[RSP]` into `state_hash` whenever `[RSP]` points into one of
  /// `CallBoundarySpec::vm_ranges` (disambiguates `push <reg>; ret` handler dispatch gadgets).
  bool hash_tos_in_vm_ranges = true;

  /// Additional concrete `StateExpr` values hashed into `state_hash` when `vpc != 0` (e.g., primary
  /// rolling decryption key `[rbp + rkey_off]`).
  std::vector<std::shared_ptr<StateExpr>> key_exprs;

  /// Native code ranges `[lo, hi)` considered shared VM entry/re-entry dispatchers (`in_dispatcher`
  /// is true when `vpc == 0` OR `next_addr` falls in `dispatcher_ranges`).
  std::vector<std::pair<VA, VA>> dispatcher_ranges;

  /// Stack window `[RSP .. RSP + dispatcher_stack_window]` scanned during dispatcher execution for
  /// pushed bytecode RVAs / return stubs matching `dispatcher_stack_value_ranges`.
  uint64_t dispatcher_stack_window = 0xD0;

  /// Value intervals `[lo, hi)` hashed when scanning the dispatcher stack window (e.g., VM code VAs
  /// `[vm_lo, text_end)` and bytecode RVAs `[min_rva, text_rva_end)`).
  std::vector<std::pair<uint64_t, uint64_t>> dispatcher_stack_value_ranges;

  /// Optional custom callback `(state, next_addr, default_ctx) -> state_hash` (usable from C++ or Python).
  std::function<uint64_t(const ConcolicStateView&, VA, uint64_t)> custom_key_fn;

  /// Also hash the full concrete register file and memory overlay into `state_hash`.
  /// Different concrete states then become different nodes, at the cost of more unrolling.
  bool full_state_hash = false;
};

/// Configures VM internal code vs. external call / VMEXIT / re-entry boundaries.
struct CallBoundarySpec {
  /// Optional `[entry_va, entry_end_va)` bounds of the function prologue being devirtualized.
  /// Jumps/calls to `entry_va` itself (self-recursion) or to `native_call_ranges` outside
  /// `(entry_va, entry_end_va)` are emitted as external calls rather than inlined.
  VA entry_va = 0;
  VA entry_end_va = 0;

  /// Executable ranges belonging to the VM / function body that should be stepped & specialized.
  /// If empty, defaults to all mapped executable sections not matched by `native_call_ranges`.
  std::vector<std::pair<VA, VA>> vm_ranges;

  /// Executable ranges containing unvirtualized native helpers / CRT functions to emit as calls.
  std::vector<std::pair<VA, VA>> native_call_ranges;

  /// Helper VAs (such as MSVC `__chkstk`) treated as register-preserving stack-probe no-ops.
  std::unordered_set<VA> noop_vas;

  /// Explicit callee overrides `target_va -> (symbol_name, arity)`.
  std::unordered_map<VA, std::pair<std::string, int>> custom_symbols;

  /// Optional forced control-flow overrides `block_va -> target_va`.
  std::unordered_map<VA, VA> force_succ;

  /// Number of bytes (`N` pointer slots) flushed/reloaded around concrete stack out-parameter pointers.
  uint64_t stack_out_param_sync_bytes = 32;

  /// Optional custom callback `(state, target_va) -> optional<(symbol_name, arity)>`.
  std::function<std::optional<std::pair<std::string, int>>(const ConcolicStateView&, VA)>
      custom_call_fn;
};

struct ConcolicOptions {
  VA entry_va = 0;
  std::string func_name;

  bool fresh_stack = true;
  VA stack_base = 0x5000000F0000ULL;
  VA stack_top = 0x500000100000ULL;
  VA sentinel_va = 0x000000500000FFFFULL;
  VA teb_base = 0x7FFDF0000000ULL;

  std::map<std::string, uint64_t> initial_regs;
  /// Architectural registers left symbolic on entry (defaults to Win64 `RCX,RDX,R8,R9` or x86 `ECX,EDX`).
  std::vector<std::string> symbolic_regs;
  uint32_t num_args = 4;
  bool symbolic_caller_stack_args = true;

  /// Additional promotable memory arenas (e.g., `MemoryArenaSpec{"vmctx", ctx_va - 0x100, 0x700}`).
  /// The synthetic frame `[stack_base, stack_top + shadow)` is automatically promoted as `"karyo_cstack"`.
  std::vector<MemoryArenaSpec> arenas;

  NodeKeySpec node_key;
  CallBoundarySpec call_boundary;

  uint32_t max_nodes = 25000;
  uint32_t max_node_revisits = 16;

  /// Runs the 3-round SROA + Arena/Overlay Promotion + CleanupSplit64Phis + O3 pipeline.
  bool optimize = true;
  /// Runs Trail of Bits CoBRA MBA simplification during Round 2 optimization.
  bool run_cobra_mba = false;
};

struct ConcolicReport {
  std::unique_ptr<LiftedModule> module;
  uint32_t nodes_emitted = 0;
  uint32_t unique_vstates = 0;
  uint32_t external_calls = 0;
  uint32_t vm_exits = 0;
  uint32_t merge_widens = 0;
  bool vip_symbolized = false;
};

/// Returns known Win32 / NTAPI / CRT parameter count, or `default_arity` if unknown.
int lookup_win_api_arity(const std::string& name, int default_arity = 4);

/// VPC-sensitive concolic CFG explorer & specialization engine backed by Ghidra SLEIGH + LLVM 19.
class ConcolicExplorer {
 public:
  ConcolicExplorer(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh);
  ~ConcolicExplorer();

  ConcolicReport explore(const OverlayMap& overlay, const ConcolicOptions& opts);

  /// Explores a batch of functions sharing the decoded SLEIGH P-Code block cache across all runs
  /// so VM dispatchers and handlers are decoded/normalized at most once.
  std::vector<ConcolicReport> explore_batch(const OverlayMap& overlay,
                                            const std::vector<ConcolicOptions>& batch_opts);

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
