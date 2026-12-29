#pragma once

#include "state.hpp"

#include <karyo/abi_spec.hpp>
#include <karyo/concolic_explorer.hpp>
#include <karyo/eval_state.hpp>
#include <karyo/func_summary.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/value_facts.hpp>
#include <karyo/value_graph.hpp>

#include <llvm/IR/Instructions.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::concolic {

/// Compact architectural register table mapping SLEIGH register offsets and names to dense
/// byte offsets inside `EvalState`, shared by `EvalWalkEnv`, `BlockEvaluator`, `EvalWalk`, and `eval_lift`.
class EvalRegLayout {
 public:
  void init(Arch arch, SleighEngine& sleigh);

  uint32_t total_bytes() const { return reg_buf_size_; }
  uint32_t fixed_bytes() const { return fixed_reg_bytes_; }
  const std::string& sp_name() const { return sp_reg_name_; }
  const std::string& ret_name() const { return ret_reg_name_; }
  const std::string& ip_name() const { return ip_reg_name_; }
  uint32_t sp_off() const { return sp_off_; }
  uint32_t ret_off() const { return ret_off_; }
  uint32_t ip_off() const { return ip_off_; }
  uint32_t ptr_bytes() const { return ptr_bytes_; }

  const std::vector<CompactReg>& compact_regs() const { return compact_regs_; }
  const std::unordered_map<std::string, std::pair<uint32_t, uint32_t>>& reg_by_name() const { return reg_by_name_; }
  const std::unordered_set<uint32_t>& gpr64_compact_offs() const { return gpr64_compact_offs_; }
  const std::vector<uint32_t>& full_gpr_compact_offs() const { return full_gpr_compact_offs_; }
  const std::unordered_set<uint64_t>& flag_sleigh_offsets() const { return flag_sleigh_offsets_; }

  /// Looks up a register (case-insensitive) returning `(compact_off, byte_size)`.
  std::optional<std::pair<uint32_t, uint32_t>> find_reg(const std::string& name) const;

  /// Resolves a SLEIGH `(offset, size)` pair to a compact byte offset, dynamically allocating
  /// rare registers in the reserved tail region when not in the architectural table.
  uint32_t resolve_sleigh_off(uint64_t sleigh_off, uint32_t size);

  /// Caps an `EvalState::merge` register run starting at `at` so distinct architectural slots
  /// (e.g., 4-byte x86-32 GPRs or 1-byte status flags) never coalesce into one merged value.
  uint32_t run_limit_for_reg(uint64_t at, uint32_t max_len) const;

  /// Returns true iff `compact_off` is the base offset of an x86-64 64-bit GPR.
  bool is_gpr64_base(uint32_t compact_off) const { return gpr64_compact_offs_.contains(compact_off); }

  /// Returns true iff `compact_off` is the base offset of a full-width architectural GPR (`RAX..R15` / `EAX..ESP`).
  bool is_full_gpr_compact_off(uint32_t compact_off) const { return full_gpr_compact_off_set_.contains(compact_off); }

 private:
  Arch arch_ = Arch::X86_64;
  uint32_t ptr_bytes_ = 8;
  uint32_t reg_buf_size_ = 0;
  uint32_t fixed_reg_bytes_ = 0;
  uint32_t dynamic_reg_cursor_ = 0;
  std::vector<CompactReg> compact_regs_;
  std::vector<CompactReg> dyn_regs_;
  std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> reg_by_name_;
  std::unordered_set<uint32_t> gpr64_compact_offs_;
  std::vector<uint32_t> full_gpr_compact_offs_;
  std::unordered_set<uint32_t> full_gpr_compact_off_set_;
  std::unordered_set<uint64_t> flag_sleigh_offsets_;
  std::string sp_reg_name_;
  std::string ret_reg_name_;
  std::string ip_reg_name_;
  uint32_t sp_off_ = 0;
  uint32_t ret_off_ = 0;
  uint32_t ip_off_ = 0;
};

/// Path-local non-byte metadata carried alongside `EvalState`.
struct WalkPathMeta {
  bool writable_image_invalidated = false;
  bool constant_memory_invalidated = false;
  bool stack_addr_escaped = false;
  bool sym_stack_ptr_spilled = false;
  uint8_t branch_tag = 0;
  std::vector<CallFrame> call_stack;
  std::map<uint32_t, uint32_t> reg_stack_ptr;
  std::map<VA, uint32_t> mem_stack_ptr;
  std::unordered_set<uint32_t> reg_stack_taint;
  std::map<uint32_t, VA> reg_iat_slot;
  std::map<VA, VA> mem_iat_slot;
  bool operator==(const WalkPathMeta&) const = default;
};

/// Read-only `ConcolicStateView` backed by `EvalState` + `OverlayMap`.
class EvalStateView final : public ConcolicStateView {
 public:
  EvalStateView(const EvalState& state, const WalkPathMeta& meta, const OverlayMap& overlay,
                const EvalRegLayout& layout, const ConcolicOptions& opts, const std::vector<MemoryArenaSpec>& arenas,
                VA pc_va = 0, ValueGraph* graph = nullptr,
                std::function<std::optional<uint64_t>(ValueId)> sym_const_resolver = {}, VA from_va = 0);

  std::optional<uint64_t> read_reg(const std::string& name) const override;
  std::optional<uint64_t> read_mem(VA va, uint32_t size) const override;
  VA pc() const override { return pc_va_; }
  VA from_va() const override { return from_va_; }

 private:
  std::optional<uint8_t> read_byte(VA va) const;

  const EvalState& state_;
  const WalkPathMeta& meta_;
  const OverlayMap& overlay_;
  const EvalRegLayout& layout_;
  const ConcolicOptions& opts_;
  const std::vector<MemoryArenaSpec>& arenas_;
  VA pc_va_ = 0;
  ValueGraph* graph_ = nullptr;
  std::function<std::optional<uint64_t>(ValueId)> sym_const_resolver_;
  VA from_va_ = 0;
};

enum class WalkTargetKind : uint8_t {
  SentinelExit = 0,
  NoopHelper = 1,
  ExternalCall = 2,
  Deferred = 3,
  InternalCode = 4,
  IndirectCall = 5,
};

enum class WalkIndirectXferKind : uint8_t {
  Jmp = 0,
  Call = 1,
  Ret = 2,
  TailCall = 3,
};

inline const char* walk_xfer_kind_str(WalkIndirectXferKind k) {
  switch (k) {
    case WalkIndirectXferKind::Jmp:
      return "jmp";
    case WalkIndirectXferKind::Call:
      return "call";
    case WalkIndirectXferKind::Ret:
      return "ret";
    case WalkIndirectXferKind::TailCall:
      return "tail_call";
  }
  return "jmp";
}

/// Pure-P-Code exploration environment owning the binary image, disassembler, SLEIGH engine,
/// block cache, register layout, IAT tables, arenas, and target classification policy.
class EvalWalkEnv {
 public:
  using BlockCacheMap = std::unordered_map<VA, std::shared_ptr<const CachedBlock>>;

  EvalWalkEnv(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh, OverlayMap overlay,
              ConcolicOptions opts, BlockCacheMap& shared_block_cache);

  void rebind_host(SleighEngine& sleigh, BlockCacheMap& cache) {
    sleigh_ = &sleigh;
    block_cache_ = &cache;
  }

  void update_for_resume(const OverlayMap& overlay, const std::optional<ConcolicOptions>& updated_options);

  const PEImage& image() const { return image_; }
  Disassembler& disasm() const { return disasm_; }
  SleighEngine& sleigh() const { return *sleigh_; }
  const OverlayMap& overlay() const { return overlay_; }
  const ConcolicOptions& opts() const { return opts_; }
  ConcolicOptions& mutable_opts() { return opts_; }
  Arch arch() const { return arch_; }
  uint32_t ptr_bytes() const { return ptr_bytes_; }
  uint32_t ptr_bits() const { return ptr_bits_; }

  EvalRegLayout& layout() { return layout_; }
  const EvalRegLayout& layout() const { return layout_; }

  const std::unordered_map<VA, IATImportBinding>& synth_imports() const { return synth_imports_; }
  const std::unordered_map<VA, IATImportBinding>& iat_imports() const { return iat_imports_; }
  VA image_lo() const { return image_lo_; }
  VA image_hi() const { return image_hi_; }
  const std::vector<std::pair<VA, VA>>& exec_ranges() const { return exec_ranges_; }
  const std::vector<MemoryArenaSpec>& arenas() const { return arenas_; }
  int stack_alloca_idx() const { return stack_alloca_idx_; }
  VA stack_arena_end() const { return stack_arena_end_; }
  VA stack_frame_end() const {
    return (UINT64_MAX - opts_.stack_top >= 0x200ULL) ? (opts_.stack_top + 0x200ULL) : UINT64_MAX;
  }

  const std::unordered_map<std::string, VA>& auto_bound_syms() const { return auto_bound_syms_; }
  void record_auto_bound_symbol(const CallEffect& eff, VA target);
  void record_auto_bound_symbol(const std::string& sym, VA target);

  bool is_local_stack_va(VA va) const { return opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_; }
  bool is_stack_frame_va(VA va) const { return opts_.fresh_stack && va >= opts_.stack_base && va < stack_frame_end(); }
  bool is_caller_stack_va(VA va, uint32_t sz) const;
  bool is_teb_va(VA va, uint32_t sz) const;
  int find_arena_index(VA va, uint32_t sz) const;
  bool is_exec_code_va(VA va) const;
  bool is_immutable_constant_range(VA va, uint32_t sz) const;

  /// Reads `bytes` in `{1, 2, 4, 8}` strictly from `MemoryMutability::Constant` image bytes.
  /// Safe for global caching inside `ValueFacts`.
  std::optional<uint64_t> read_constant_image(VA va, unsigned bytes) const;

  /// Reads one byte from `overlay_` honoring `Volatile`, `writable_image_unknown`,
  /// `writable_invalidated`, `constant_invalidated`, arenas, and unmapped TEB pages.
  std::optional<uint8_t> read_base_image_byte(VA va, bool writable_invalidated,
                                              bool constant_invalidated = false) const;

  /// Reads `size` concrete bytes from `state` falling back to `read_base_image_byte` ONLY for `Unset` cells
  /// (never resurrecting `Opaque` cells).
  std::optional<uint64_t> read_concrete_mem_u64(const EvalState& state, const WalkPathMeta& meta, VA va,
                                                uint32_t size) const;

  const CachedBlock& get_or_lift_block(VA start_va);
  bool is_security_check_cookie(VA target) const;
  bool is_auto_inline_leaf(VA target);
  void populate_iat_call_effect(const IATImportBinding& binding, CallEffect& out_eff,
                                bool record_diagnostic = false) const;
  void record_unknown_iat_if_needed(const IATImportBinding& binding) const;
  const std::vector<UnknownApiDiagnostic>& unknown_apis() const { return unknown_apis_; }
  const std::unordered_set<VA>& observed_reloc_vas() const { return observed_reloc_vas_; }
  void record_reloc_va(VA va) const {
    if (image_hi_ > image_lo_ && va >= image_lo_ && va < image_hi_) observed_reloc_vas_.insert(va);
  }
  WalkTargetKind classify_transfer(const EvalState& state, const WalkPathMeta& meta, bool has_target, VA target,
                                   bool is_call_or_jmp_out, CallEffect& out_eff, VA site_pc = 0,
                                   bool record_auto_bound = true, bool bypass_defer = false,
                                   std::optional<bool> record_unknown_api = std::nullopt, bool is_fallthrough = false,
                                   std::vector<std::string>* out_non_abi_inputs = nullptr);
  VA eval_vpc(const EvalState& state, const WalkPathMeta& meta) const;
  uint64_t track_rsp_for(VA next_addr, const EvalState& state) const;
  ConcolicNodeKey make_node_key(const EvalState& state, const WalkPathMeta& meta, VA next_addr, VA cur_vpc,
                                uint64_t rsp_key, uint32_t split_id, VA from_addr = 0) const;
  int infer_stack_arity(const EvalState& state, VA sp_at_call, int min_arity,
                        std::optional<int> max_stack_args = std::nullopt, bool allow_opaque_slots = false) const;
  std::optional<int> x64_max_stack_args_for(VA target) const;

  struct CallAbiPlan {
    int arity = 0;
    int x86_reg_arg_count = 0;
    CallingConv calling_conv = CallingConv::Auto;
    llvm::CallingConv::ID llvm_cc = llvm::CallingConv::C;
    uint32_t stdcall_pop = 0;
    std::vector<AbiValKind> param_kinds;
    AbiValKind ret_kind = AbiValKind::Gpr;
    bool ret_explicit = false;
    bool arity_inferred = false;
  };
  const ResolvedAbiLayout& entry_abi_layout() const { return entry_abi_layout_; }
  CallAbiPlan resolve_external_call_plan(const CallEffect& eff, const EvalState& state, VA sp_at_call,
                                         const CallAbiPlan* existing = nullptr,
                                         std::optional<int> max_stack_args = std::nullopt,
                                         bool is_tail_sentinel = false) const;
  CallAbiPlan resolve_indirect_call_plan(int arity, const CallEffect* eff_override, const EvalState& state,
                                         VA sp_at_call, bool is_tail_sentinel = false) const;

 private:
  void init_arenas();
  void init_iat_and_bounds();
  void apply_func_summary(VA target, CallEffect& eff, bool record_diagnostic = false,
                          std::vector<std::string>* out_non_abi_inputs = nullptr);
  const PEImage& image_;
  Disassembler& disasm_;
  SleighEngine* sleigh_ = nullptr;
  OverlayMap overlay_;
  ConcolicOptions opts_;
  ResolvedAbiLayout entry_abi_layout_;
  Arch arch_ = Arch::X86_64;
  uint32_t ptr_bytes_ = 8;
  uint32_t ptr_bits_ = 64;
  EvalRegLayout layout_;
  std::unordered_map<VA, IATImportBinding> synth_imports_;
  std::unordered_map<VA, IATImportBinding> iat_imports_;
  VA image_lo_ = 0;
  VA image_hi_ = 0;
  std::vector<std::pair<VA, VA>> exec_ranges_;
  std::vector<MemoryArenaSpec> arenas_;
  int stack_alloca_idx_ = -1;
  VA stack_arena_end_ = 0;
  BlockCacheMap* block_cache_ = nullptr;
  std::unordered_map<VA, FunctionSummary> summary_cache_;
  std::unordered_map<VA, bool> leaf_inline_cache_;
  std::unordered_map<std::string, VA> auto_bound_syms_;
  mutable std::vector<UnknownApiDiagnostic> unknown_apis_;
  mutable std::unordered_set<VA> unknown_api_vas_;
  mutable std::unordered_set<VA> observed_reloc_vas_;
};

inline constexpr uint32_t kMaxWayPhiArms = 64;
inline constexpr size_t kMaxIndirectTargets = 64;

/// Returns true iff `sym` may alter `MemoryMutability::Constant` image pages.
bool is_const_memory_clobbering_api(std::string_view sym);
void append_unique_constraints(ValueFacts::Constraints& dst, const ValueFacts::Constraints& extra);
void add_unique_u32(std::vector<uint32_t>& vec, uint32_t val);
bool has_overlap_u32_range(const std::map<uint32_t, uint32_t>& m, uint32_t start, uint32_t sz);
bool has_overlap_va_range(const std::map<VA, uint32_t>& m, VA start, uint64_t sz);
void erase_u32_range(std::map<uint32_t, uint32_t>& m, uint32_t start, uint32_t sz);
void erase_va_range(std::map<VA, uint32_t>& m, VA start, uint64_t sz, bool* had_overlap = nullptr,
                    bool* had_partial = nullptr);
void erase_iat_u32(std::map<uint32_t, VA>& m, uint32_t start, uint32_t sz, uint32_t ptr_bytes);
void erase_iat_va(std::map<VA, VA>& m, VA start, uint64_t sz, uint32_t ptr_bytes);

/// Fail-closed stack derivation test over `ValueGraph` (returns `true` if BFS budget is exceeded).
bool is_stack_derived_value(const ValueGraph& g, const std::unordered_set<ValueId>& stack_derived, ValueId id);

/// Materializes a concrete local-stack VA as `stack_base_val + (va - stack_base)` so symbolic ops
/// never embed synthetic stack address literals in `ValueGraph`.
ValueId materialize_local_stack_ptr(ValueGraph& g, ValueId stack_base_val, VA va, VA stack_base, unsigned ptr_bits);

/// Materializes a concrete local-stack or caller-stack VA against its own runtime base
/// (`stack_base_val` for `[stack_base, stack_arena_end)`, `caller_stack_base_val` for
/// `[stack_arena_end, stack_frame_end)`), keeping `%karyo_cstack` and `addressofreturnaddress` disjoint.
ValueId materialize_stack_frame_ptr(ValueGraph& g, ValueId stack_base_val, ValueId caller_stack_base_val, VA va,
                                    const EvalWalkEnv& env);

/// Extracts a concrete local-stack VA from `stack_base_val` or `stack_base_val + const_rel`.
std::optional<VA> try_extract_stack_base_va(const ValueGraph& g, ValueId id, ValueId stack_base_val, VA stack_base,
                                            VA stack_arena_end, unsigned ptr_bits);

/// Extracts a concrete local-stack VA from `stack_base_val + rel` (bounded to `is_local_stack_va`)
/// or a concrete caller-stack VA from `caller_stack_base_val + rel` (bounded to `is_caller_stack_va`).
std::optional<VA> try_extract_stack_frame_va(const ValueGraph& g, ValueId id, ValueId stack_base_val,
                                             ValueId caller_stack_base_val, const EvalWalkEnv& env);

/// Soundly adds `decided_by` entries for a `CPUI_CBRANCH` `cond != 0` arm only when the condition
/// is proven to have a single nonzero value (boolean P-Code op or `ValueFacts::values(..., 2)`).
void collect_nonzero_decided(ValueGraph& g, ValueFacts& facts, ValueId exp_c, const ValueFacts::Constraints* cptr,
                             std::map<ValueId, uint64_t>& out_known);

/// Reads one byte from `overlay` honoring `Volatile`, `writable_image_unknown`,
/// `writable_invalidated`, `constant_invalidated`, arenas, and unmapped TEB pages.
std::optional<uint8_t> read_base_overlay_byte(const OverlayMap& overlay, const ConcolicOptions& opts,
                                              const std::vector<MemoryArenaSpec>& arenas, VA va,
                                              bool writable_invalidated, bool constant_invalidated = false);

/// Materializes any concrete stack-frame pointer in `meta.mem_stack_ptr` partially overlapped by
/// `[start, start + sz)` into `EvalCell::Part` cells anchored to its matching base (`stack_base_val`
/// for local stack, `caller_stack_base_val` for caller stack).
void materialize_partial_mem_stack_ptrs(EvalState& state, WalkPathMeta& meta, ValueGraph& graph,
                                        std::unordered_set<ValueId>& stack_derived, ValueId stack_base_val,
                                        ValueId caller_stack_base_val, const EvalWalkEnv& env, VA start, uint64_t sz);

/// Materializes partially-clobbered concrete stack-frame pointers, erases any `mem_stack_ptr` (and
/// optionally `mem_iat_slot`) entries touched by `pred`, and marks matching `state` memory cells `Opaque`.
void invalidate_mem_by_pred(EvalState& state, WalkPathMeta& meta, ValueGraph& graph,
                            std::unordered_set<ValueId>& stack_derived, ValueId stack_base_val,
                            ValueId caller_stack_base_val, const EvalWalkEnv& env, const std::function<bool(VA)>& pred,
                            bool erase_iat = true);

/// Exact provenance of every `ValueGraph::Kind::Unknown` node created during `EvalWalk`
/// so direct-SSA lifting materializes every leaf without silent zero-fill.
struct UnknownOrigin {
  enum class Kind : uint8_t {
    EntryArg = 0,
    EntryReg = 1,
    MergePhi = 2,
    WayPhi = 3,
    EffectResult = 4,
    CallResult = 5,
    CallClobberReg = 6,
    OpaqueInsnClobberReg = 7,
    UnreadUnique = 8,
    StackBase = 9,
    OpaqueReg = 10,
    CallerStackBase = 11,
  };

  Kind kind = Kind::EntryReg;
  uint32_t node_id = 0;
  uint32_t index = 0;         // arg_index / reg_id / merge_idx / effect_idx
  uint32_t sub_index = 0;     // sub-result (cpuid 0..3, rdtsc 0..1, rdtscp 0..2, call_ret 0..1)
  uint64_t offset = 0;        // compact reg offset or unique offset
  uint32_t size = 0;          // byte width for clobber / unread unique
  uint64_t clobber_site = 0;  // unique site ID for `@karyo.intrinsic.clobber_reg`
};

/// Ordered side-effect executed within a `WalkNode`.
struct EvalEffect {
  enum class Kind : uint8_t {
    Load = 0,
    Store = 1,
    AtomicRmw = 2,
    AtomicCmpXchg = 3,
    Fence = 4,
    Cpuid = 5,
    Rdtsc = 6,
    Rdtscp = 7,
    SysInsn = 8,
    PureUserop = 9,
    OpaqueUserop = 10,
    DivRem = 11,
    TrapUnless = 12,
  };

  struct ClobberedReg {
    uint32_t reg_off = 0;
    uint32_t size = 0;
    uint64_t clobber_site_id = 0;
    ValueId value = 0;
  };

  Kind kind = Kind::Load;
  VA insn_va = 0;
  ValueId addr = 0;
  ValueId value = 0;                   // Store value, DivRem lhs, TrapUnless cond, Cpuid eax_in
  ValueId rhs = 0;                     // AtomicRmw rhs, DivRem rhs, Cpuid ecx_in
  ValueId expected = 0;                // AtomicCmpXchg expected
  ValueId desired = 0;                 // AtomicCmpXchg desired
  ValueId result = 0;                  // Primary result Unknown (or 0 if void)
  std::vector<ValueId> extra_results;  // Cpuid (eax,ebx,ecx,edx), Rdtsc (eax,edx), Rdtscp (eax,edx,ecx)
  uint32_t size = 0;                   // Byte width
  uint32_t opcode = 0;                 // SLEIGH opcode for DivRem
  llvm::AtomicRMWInst::BinOp rmw_op = llvm::AtomicRMWInst::Xchg;
  llvm::AtomicOrdering fence_ordering = llvm::AtomicOrdering::SequentiallyConsistent;
  std::string userop_name;
  std::vector<ValueId> args;
  bool val_is_stack_ptr = false;
  bool addr_is_stack_ptr = false;
  bool is_call_ret_push = false;
  std::vector<ClobberedReg> clobbered_regs;
};

/// External or indirect call emitted at the end of a `WalkNode`.
struct WalkCall {
  struct ClobberedReg {
    uint32_t reg_off = 0;
    uint32_t size = 0;
    uint64_t clobber_site_id = 0;
    ValueId value = 0;
  };

  bool is_indirect = false;
  std::string symbol;
  VA target_va = 0;
  ValueId target_val = 0;
  VA site_va = 0;
  VA sp_at_call = 0;
  bool returns = true;
  bool is_variadic = false;
  bool is_tail_sentinel = false;
  uint64_t tail_site_id = 0;
  llvm::CallingConv::ID llvm_cc = llvm::CallingConv::C;
  uint32_t stdcall_pop_bytes = 0;
  std::vector<AbiValKind> param_kinds;
  AbiValKind ret_kind = AbiValKind::Gpr;
  std::vector<ValueId> arguments;
  std::vector<bool> arg_is_stack_ptr;
  ValueId result_lo = 0;
  ValueId result_hi = 0;
  uint64_t clobber_site_id = 0;
  std::vector<ClobberedReg> clobbered_regs;
  bool escaped_stack_arg = false;
  bool clobber_writable_image = false;
  bool clobber_constant_memory = false;
  std::vector<std::string> non_abi_input_regs;
  std::vector<std::pair<VA, uint64_t>> clobber_ranges;  // (lo, hi) exclusive
};

/// Single register or memory slot merged across incoming edges of a `WalkNode`.
/// Every `WalkMerge` (both `carried == true` and `carried == false`) is lifted directly
/// as an LLVM `PHINode` bound to `phi_value`.
struct WalkMerge {
  ValueId phi_value = 0;
  bool memory = false;
  uint64_t at = 0;
  uint32_t size = 0;
  bool carried = false;
  bool is_stack_ptr = false;
  uint64_t phi_created_seq = 0;
};

struct WalkRetMeta {
  std::optional<uint64_t> rsp_at_ret;
  std::optional<int64_t> stack_top_delta;
};

struct WalkRetSite {
  uint32_t node_id = 0;
  uint64_t site_id = 0;  // non-zero if associated with an open indirect site
  VA ret_va = 0;
  VA from_vpc = 0;
  WalkRetMeta meta;
  std::string outcome;  // "vm_exit_sentinel" | "internal_ret" | "symbolic_indirect" | "unmapped" | "deferred"
  std::optional<VA> target_va;
  ValueId target_expr = 0;
};

/// Open indirect transfer site preserved on a `WalkNode` terminator (for reporting and `resume()`).
struct WalkOpenIndirect {
  struct CaseRegOverride {
    uint32_t compact_off = 0;
    VA value = 0;
    bool is_stack_ptr = false;
  };

  uint64_t site_id = 0;
  uint32_t node_id = 0;
  VA insn_va = 0;
  VA block_va = 0;
  WalkIndirectXferKind xfer_kind = WalkIndirectXferKind::Jmp;
  ValueId target_val = 0;
  std::string target_kind = "symbolic";  // "symbolic" | "two_val" | "partial" | "deferred"
  std::optional<std::pair<VA, VA>> two_vals;
  VA call_next_va = 0;
  std::optional<WalkRetMeta> ret_meta;
  ValueId ret_reg_val = 0;
  ValueId rsp_val = 0;
  std::vector<std::pair<uint32_t, ValueId>> sym_gpr_vals;
  EvalState state_snapshot;
  WalkPathMeta meta_snapshot;
  std::map<ValueId, uint64_t> known;
  ValueFacts::Constraints constraints;
  std::unordered_set<VA> forced_cases;
  std::unordered_map<VA, std::vector<CaseRegOverride>> per_case_recovered_regs;
  bool has_recovered_state = false;
  size_t pre_call_effect_count = 0;  // Effect count before speculative tail-call arg loads
};

struct WalkSwitchCase {
  uint64_t value = 0;
  uint32_t target_node = 0;
};
struct CallPtrArg {
  uint32_t arg_idx = 0;
  VA va = 0;
};

struct WalkTerminator {
  enum class Kind : uint8_t {
    None = 0,
    Branch = 1,
    CondBranch = 2,
    Switch = 3,
    Return = 4,
    OpenIndirect = 5,
    NoReturnCall = 6,
    Trap = 7,
    FastFail = 8,
    Unexplored = 9,
  };

  Kind kind = Kind::None;
  uint32_t target = 0;        // Branch
  ValueId cond = 0;           // CondBranch
  uint32_t true_target = 0;   // CondBranch
  uint32_t false_target = 0;  // CondBranch
  ValueId switch_val = 0;     // Switch
  std::vector<WalkSwitchCase> cases;
  bool exhaustive_switch = false;
  ValueId return_value = 0;
  bool return_is_stack_ptr = false;
  ValueId fastfail_code = 0;
  VA unexplored_va = 0;
  std::string unexplored_reason;
  std::optional<WalkOpenIndirect> open_site;  // OpenIndirect OR open Switch default OR TailCall site
};

/// Incoming edge state arriving at a `WalkNode`.
struct WalkIncoming {
  uint32_t from_node = 0;  // UINT32_MAX for synthetic entry edge
  uint32_t edge_tag = 0;   // disambiguates parallel edges from the same predecessor
  bool is_back_edge = false;
  uint64_t edge_seq = 0;
  EvalState state;
  WalkPathMeta meta;
  uint32_t way_value = 0;
  std::map<ValueId, uint64_t> known;
  ValueFacts::Constraints constraints;
  // Concrete or symbolic values for each `WalkMerge` on this incoming edge (populated during merge).
  std::vector<ValueId> merge_values;
  std::vector<bool> merge_is_stack_ptr;
};

/// Structural walk node identity extending `ConcolicNodeKey` with intra-block continuation position
/// and optional finite-domain path specialization tag.
struct WalkNodeKey {
  ConcolicNodeKey base;
  size_t insn_idx = 0;
  size_t op_idx = 0;
  uint64_t decides_tag = 0;

  bool is_block_entry() const { return insn_idx == 0 && op_idx == 0 && decides_tag == 0; }

  bool operator<(const WalkNodeKey& o) const {
    if (!(base == o.base)) return base < o.base;
    if (insn_idx != o.insn_idx) return insn_idx < o.insn_idx;
    if (op_idx != o.op_idx) return op_idx < o.op_idx;
    return decides_tag < o.decides_tag;
  }
  bool operator==(const WalkNodeKey&) const = default;
};

/// Concrete control-flow dependency set recorded on blocks with indirect transfers or concrete loops.
struct WalkCfDeps {
  std::vector<std::pair<uint32_t, uint32_t>> regs;
  std::vector<std::pair<VA, uint32_t>> mems;
  bool had_symbolic_branch = false;
};

/// Node in the pure-P-Code explored control-flow graph.
struct WalkNode {
  uint32_t id = 0;
  WalkNodeKey key;
  VA addr = 0;
  size_t insn_idx = 0;
  size_t op_idx = 0;
  uint32_t topo_depth = 0;
  uint32_t revisit_count = 0;
  bool domain_dirty = false;
  bool evaluated = false;
  bool pending_rebuild = false;
  bool is_loop_header = false;
  bool has_seen_back_edge = false;
  bool dead = false;

  // Instruction-local `Unique`, locked-atomic, & forced-store state carried ONLY into mid-block continuation nodes.
  std::map<uint64_t, EvalCell> entry_uniques;
  std::map<uint64_t, std::pair<uint32_t, bool>> entry_unique_stack_ptr;
  std::map<uint64_t, std::pair<uint32_t, VA>> entry_unique_iat_slot;
  bool entry_atomic_active = false;
  ValueId entry_atomic_old_val = 0;
  ValueId entry_atomic_new_val = 0;
  std::optional<VA> entry_forced_store_va;

  std::vector<WalkIncoming> incoming;
  EvalState entry_state;
  WalkPathMeta entry_meta;
  std::map<ValueId, uint64_t> entry_known;
  ValueFacts::Constraints entry_constraints;

  ValueId way_phi = 0;
  std::vector<WalkMerge> merges;
  std::vector<EvalEffect> effects;
  std::optional<WalkCall> call;
  WalkTerminator term;

  // Post-block escape flags preserved for `DirectSsaLifter::analyze_stack_needs`.
  bool exit_stack_addr_escaped = false;
  bool exit_sym_stack_ptr_spilled = false;

  std::vector<uint32_t> outgoing;
  std::vector<WalkRetSite> ret_sites;
  WalkCfDeps cf_deps;
};

/// Result returned by `BlockEvaluator::evaluate` describing how a straight-line P-Code segment ended.
struct BlockEvalStop {
  enum class Kind : uint8_t {
    Fallthrough = 0,
    Transfer = 1,
    CondBranch = 2,
    MidBlockFork = 3,
    Trap = 4,
    FastFail = 5,
    Unexplored = 6,
  };

  Kind kind = Kind::Fallthrough;
  VA insn_va = 0;
  VA insn_next_va = 0;
  VA fallthrough_va = 0;

  // Transfer (BRANCH / BRANCHIND / CALL / CALLIND / RETURN)
  WalkIndirectXferKind xfer_kind = WalkIndirectXferKind::Jmp;
  ValueId target_val = 0;
  bool target_is_stack_ptr = false;
  std::optional<VA> target_iat_slot;
  std::optional<WalkRetMeta> ret_meta;

  // CondBranch (end-of-block Jcc)
  ValueId branch_cond = 0;
  VA true_va = 0;
  VA false_va = 0;

  // MidBlockFork (side-effecting intra-block CBRANCH, SETcc fork, two_val_load fork, or 2-valued tracked CPUI_STORE)
  struct ForkArm {
    size_t insn_idx = 0;
    size_t op_idx = 0;
    EvalState state;
    WalkPathMeta meta;
    std::map<uint64_t, EvalCell> uniques;
    std::map<uint64_t, std::pair<uint32_t, bool>> unique_stack_ptr;
    std::map<uint64_t, std::pair<uint32_t, VA>> unique_iat_slot;
    bool atomic_active = false;
    ValueId atomic_old_val = 0;
    ValueId atomic_new_val = 0;
    std::optional<VA> forced_store_va;
    std::map<ValueId, uint64_t> extra_known;
    ValueFacts::Constraints extra_constraints;
    bool is_unexplored = false;
    VA unexplored_va = 0;
    std::string unexplored_reason;
  };
  ForkArm true_arm;
  ForkArm false_arm;

  // FastFail / Unexplored
  ValueId fastfail_code = 0;
  VA unexplored_va = 0;
  std::string unexplored_reason;
};

/// Pure-P-Code symbolic block evaluator (zero LLVM IR emission).
/// Steps a `CachedBlock` from `(start_insn_idx, start_op_idx)` updating `EvalState` and recording
/// ordered `EvalEffect`s into `WalkNode::effects`.
class BlockEvaluator {
 public:
  struct Context {
    EvalWalkEnv& env;
    ValueGraph& graph;
    ValueFacts& facts;
    std::unordered_map<ValueId, UnknownOrigin>& unknown_origins;
    std::unordered_set<ValueId>& stack_derived_values;
    std::function<ValueId(ValueId)> expand_for_facts;
    uint64_t& next_clobber_site_id;
    ValueId stack_base_val = 0;
    ValueId caller_stack_base_val = 0;
    uint32_t node_id = 0;
    VA node_addr = 0;
    const std::map<ValueId, uint64_t>& entry_known;
    const ValueFacts::Constraints& entry_constraints;
    WalkCfDeps* cf_deps = nullptr;
  };

  BlockEvaluator(Context ctx, EvalState& state, WalkPathMeta& meta, std::map<uint64_t, EvalCell>& uniques,
                 std::vector<EvalEffect>& effects,
                 const std::map<uint64_t, std::pair<uint32_t, bool>>* init_unique_stack_ptr = nullptr,
                 const std::map<uint64_t, std::pair<uint32_t, VA>>* init_unique_iat_slot = nullptr,
                 bool init_atomic_active = false, ValueId init_atomic_old_val = 0, ValueId init_atomic_new_val = 0,
                 std::optional<VA> init_forced_store_va = std::nullopt);

  BlockEvalStop evaluate(const CachedBlock& blk, size_t start_insn_idx, size_t start_op_idx);

 private:
  struct EvalVal {
    ValueId id = 0;
    bool is_stack_ptr = false;
    std::optional<VA> iat_slot_va = std::nullopt;

    EvalVal() = default;
    explicit EvalVal(ValueId v, bool stk = false, std::optional<VA> iat = std::nullopt)
        : id(v), is_stack_ptr(stk), iat_slot_va(iat) {}
  };

  ValueId alloc_unknown(unsigned bits, UnknownOrigin origin);
  struct ProvenStackOrConst {
    bool is_stack_ptr = false;
    bool is_out_of_frame = false;
    uint64_t value = 0;
  };
  std::optional<ProvenStackOrConst> try_prove_align16_stack_or_const(ValueId id, bool allow_stack_ptr, bool allow_smt,
                                                                     bool require_sole_stack_base_leaf);
  std::optional<uint64_t> resolve_const(ValueId id, bool allow_smt = false);
  std::optional<VA> resolve_mem_va(ValueId id);
  ValueId materialize_stack_va(VA va);
  ValueId materialize_for_symbolic(const EvalVal& v);
  bool is_stack_derived(const EvalVal& v) const;
  bool may_alias_local_stack(const EvalVal& addr) const;
  void mark_stack_derived(ValueId id);
  void materialize_partial_reg_stack_ptrs(EvalState& st, WalkPathMeta& meta, uint32_t coff, uint32_t effective_sz);
  void materialize_partial_unique_stack_ptrs(std::map<uint64_t, std::pair<uint32_t, bool>>& unique_stack_ptr,
                                             uint64_t off, uint32_t sz);
  EvalVal read_unique_with_prov(uint64_t off, uint32_t sz,
                                const std::map<uint64_t, std::pair<uint32_t, bool>>& unique_stack_ptr,
                                const std::map<uint64_t, std::pair<uint32_t, VA>>& unique_iat_slot);
  void write_unique_with_prov(uint64_t off, uint32_t sz, const EvalVal& v,
                              std::map<uint64_t, std::pair<uint32_t, bool>>& unique_stack_ptr,
                              std::map<uint64_t, std::pair<uint32_t, VA>>& unique_iat_slot);
  ValueId expand_addr_with_align16_sb(ValueId addr_id, const ValueFacts::Constraints*& out_path_ptr,
                                      ValueId* out_exp_no_sb = nullptr);
  EvalVal eval_pure_op(uint32_t opcode, const EvalVal& a, const EvalVal& b, unsigned out_bits, uint64_t aux);

  void record_reg_dep(uint32_t coff, uint32_t sz);
  void record_mem_dep(VA va, uint32_t sz);

  EvalVal read_unique(uint64_t off, uint32_t sz,
                      const std::map<uint64_t, std::pair<uint32_t, bool>>* unique_stack_ptr = nullptr);
  void write_unique(uint64_t off, uint32_t sz, const EvalVal& v);
  EvalVal read_reg(uint32_t coff, uint32_t sz);
  void write_reg(uint32_t coff, uint32_t sz, const EvalVal& v);
  EvalVal read_vn(const PCodeVarnode& vn);
  void write_vn(const PCodeVarnode& vn, const EvalVal& v);
  EvalVal coerce_val(const EvalVal& v, unsigned dst_bits);

  std::optional<EvalVal> try_read_concrete_or_state_mem(VA va, uint32_t sz);
  EvalVal mem_load(const EvalVal& addr, uint32_t sz, VA insn_va);
  void mem_store(const EvalVal& addr, const EvalVal& val, uint32_t sz, VA insn_va);
  void check_stack_ptr_escape(const EvalVal& addr, const EvalVal& val, uint32_t sz);
  void invalidate_concrete_store_shadow(VA va, uint32_t sz, bool mark_opaque);
  void invalidate_symbolic_store_mem(const EvalVal& addr, uint32_t sz);
  void invalidate_opaque_insn_side_effects(const CachedInsn& cinsn, bool always_invalidate_mem,
                                           std::vector<EvalEffect::ClobberedReg>& out_clobbers);

  bool step_special_insn(const CachedInsn& cinsn, BlockEvalStop& out_stop);
  bool try_eval_pure_forward_skip(const std::vector<PCodeOp>& ops, size_t start_idx, size_t end_idx, ValueId cond_id,
                                  const LockedAtomicPlan& atomic_plan,
                                  std::map<uint64_t, std::pair<uint32_t, bool>>& unique_stack_ptr,
                                  std::map<uint64_t, std::pair<uint32_t, VA>>& unique_iat_slot);
  bool try_fork_setcc(const CachedInsn& cinsn, size_t insn_idx, BlockEvalStop& out_stop);

  Context ctx_;
  EvalState& state_;
  WalkPathMeta& meta_;
  std::map<uint64_t, EvalCell>& uniques_;
  std::vector<EvalEffect>& effects_;
  std::unordered_map<ValueId, ValueId> path_memo_;

  bool atomic_active_ = false;
  ValueId atomic_old_val_ = 0;
  ValueId atomic_new_val_ = 0;
  std::optional<VA> init_forced_store_va_;
  VA cur_insn_va_ = 0;
  std::map<uint64_t, std::pair<uint32_t, bool>> init_unique_stack_ptr_;
  std::map<uint64_t, std::pair<uint32_t, VA>> init_unique_iat_slot_;
};

/// Staged pure-P-Code CFG explorer (`EvalWalk`).
/// Explores a PE function entirely over `ValueGraph` + `EvalState` + `ValueFacts` without emitting
/// any LLVM IR, recording exact `WalkMerge` / `WayPhi` / `UnknownOrigin` / `EvalEffect` / `WalkCall`
/// / `WalkOpenIndirect` facts for direct-SSA lifting (`eval_lift`) and incremental `resume()`.
class EvalWalk {
 public:
  static constexpr uint32_t kSyntheticEntryPred = UINT32_MAX;

  explicit EvalWalk(EvalWalkEnv& env);

  /// Runs initial exploration from `env.opts().entry_va` until the worklist drains or budgets hit.
  void run();

  /// Resumes exploration after modifying `env`, injecting targets, pruning sites, or recovering RSP.
  void continue_run();

  /// Injects explicit concrete target VAs for open site `site_id` (used by `resume()` and SMT rounds).
  bool inject_site_targets(uint64_t site_id, const std::vector<VA>& targets, bool keep_open_default = false,
                           bool bypass_defer = true);

  /// Prunes dead open site `site_id` and peels dead predecessor branches/switches.
  bool prune_site(uint64_t site_id);

  /// Concretizes `SP` in the saved snapshot of open site `site_id` (used by `recover_rsp_on_resume`).
  bool recover_site_rsp(uint64_t site_id, VA rsp_va, bool is_stack_ptr);

  /// Concretizes a full-width architectural GPR (`compact_off`) in the saved snapshot of open site `site_id`.
  bool recover_site_reg(uint64_t site_id, uint32_t compact_off, VA reg_va, bool is_stack_ptr);

  /// Records a per-target-case full-width architectural GPR (`compact_off`) override on open site `site_id`.
  bool recover_site_case_reg(uint64_t site_id, VA target_va, uint32_t compact_off, VA reg_va, bool is_stack_ptr);

  /// Concretizes proven-constant local-stack bytes `[va, va + bytes.size())` in the saved snapshot
  /// of open site `site_id`, filling only bytes that are not already concrete.
  bool recover_site_mem(uint64_t site_id, VA va, const std::vector<uint8_t>& bytes);

  /// Closes the open default on a `Switch` terminator owned by `site_id` (collapsing 1-case switches to `Branch`).
  bool close_open_switch_default(uint64_t site_id);

  /// Finds the `WalkNode` owning `site_id`, or `nullptr` if closed/pruned.
  WalkNode* find_site_node(uint64_t site_id);
  const WalkNode* find_site_node(uint64_t site_id) const;

  /// Returns live outgoing terminator successor node IDs of `node_id`.
  std::vector<uint32_t> live_node_successors(uint32_t node_id) const;

  /// Collects all ancestor node IDs (including `node_id`) reaching `node_id` via live incoming edges.
  std::unordered_set<uint32_t> collect_ancestors(uint32_t node_id) const;

  /// Returns true iff `src_id` can reach any node in `targets` along live terminator edges (skipping `skip_node`).
  bool node_reaches_any(uint32_t src_id, const std::unordered_set<uint32_t>& targets,
                        uint32_t skip_node = UINT32_MAX) const;

  EvalWalkEnv& env() { return env_; }
  const EvalWalkEnv& env() const { return env_; }
  ValueGraph& graph() { return graph_; }
  const ValueGraph& graph() const { return graph_; }
  ValueFacts& facts() { return facts_; }
  const ValueFacts& facts() const { return facts_; }

  uint32_t entry_node_id() const { return entry_node_id_; }
  ValueId stack_base_val() const { return stack_base_val_; }
  ValueId caller_stack_base_val() const { return caller_stack_base_val_; }
  const std::vector<WalkNode>& nodes() const { return nodes_; }
  std::vector<WalkNode>& mutable_nodes() { return nodes_; }
  const std::unordered_map<ValueId, UnknownOrigin>& unknown_origins() const { return unknown_origins_; }
  const std::unordered_set<ValueId>& stack_derived_values() const { return stack_derived_values_; }

  /// Clears cached per-symbol external call ABI plans (e.g. when `resume()` updates `callee_effects`).
  void clear_declared_extern_sigs() { declared_extern_sigs_.clear(); }

  /// Returns true if the worklist still has pending nodes (e.g. after `max_nodes` truncation).
  bool has_pending_work() const { return !ready_queue_.empty(); }

  /// Returns true if `node_id` is currently queued for (re-)evaluation in the worklist.
  bool is_pending(uint32_t node_id) const { return queued_key_.contains(node_id); }

  /// Node IDs created, (re-)evaluated, or structurally mutated since the last `clear_dirty_nodes()`.
  const std::unordered_set<uint32_t>& dirty_nodes() const { return dirty_nodes_; }
  void clear_dirty_nodes() { dirty_nodes_.clear(); }

  // Walk telemetry counters & diagnostics (reconciled into `ConcolicReport`).
  uint32_t nodes_emitted() const { return nodes_emitted_; }
  uint32_t unique_vstates() const { return static_cast<uint32_t>(seen_vpcs_.size()); }
  uint32_t external_calls() const { return external_calls_; }
  uint32_t merge_widens() const { return merge_widens_; }
  uint32_t fastfails() const { return fastfails_; }
  uint32_t split_cap_hits() const { return split_cap_hits_; }
  uint32_t revisit_cap_hits() const { return revisit_cap_hits_; }
  uint32_t max_nodes_hits() const { return max_nodes_hits_; }
  /// Re-enqueues live `max_nodes_per_va_cap` nodes if `budgets.max_nodes_per_va` was raised/disabled.
  uint32_t reopen_per_va_capped();
  bool vip_symbolized() const { return vip_symbolized_; }
  VA first_vip_lost_va() const { return first_vip_lost_va_; }
  VA first_rsp_lost_va() const { return first_rsp_lost_va_; }
  const std::vector<ConcolicUnresolvedSite>& max_nodes_unresolved() const { return max_nodes_unresolved_; }
  const std::unordered_map<VA, std::vector<VA>>& resolved_indirect() const { return resolved_indirect_; }

  /// Expands acyclic `MergePhi` nodes into their correlated `WayPhi`-select expressions for `ValueFacts`.
  ValueId expand_for_facts(ValueId id);

 private:
  ValueId alloc_unknown(unsigned bits, UnknownOrigin origin);
  ValueId read_reg_or_opaque(EvalState& st, uint32_t node_id, uint32_t coff, uint32_t sz);
  void seed_entry_state(EvalState& out_state, WalkPathMeta& out_meta);
  bool is_stack_derived_val(ValueId id, bool is_stk_flag) const;
  std::optional<uint64_t> resolve_const_under(ValueId id, const std::map<ValueId, uint64_t>& known,
                                              const ValueFacts::Constraints& constraints);
  VA resolve_vpc_at_transfer(const EvalState& st, const WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                             const ValueFacts::Constraints& constraints, std::optional<EvalState>& out_materialized);
  void update_loop_header_phi_domains(const WalkNode& node);
  void mark_node_as_loop_header(WalkNode& node);
  void mark_reachable_domain_dirty(uint32_t root_id);

  uint64_t alloc_deterministic_synthetic_tag(WalkNodeKey& key, uint64_t kind_tag, const WalkNodeKey& from_key,
                                             uint64_t edge_tag, uint64_t extra1, uint64_t extra2) const;
  void apply_recovered_reg_to_state(EvalState& st, WalkPathMeta& meta, uint32_t compact_off, VA reg_va,
                                    bool is_stack_ptr);

  uint32_t get_or_create_node(const WalkNodeKey& key, uint32_t topo_depth);
  void enqueue_ready(uint32_t node_id);
  void unqueue_node(uint32_t node_id);
  void bump_topo_depth(uint32_t root_id, uint32_t min_depth);
  void clear_outgoing_edges(uint32_t from_id);
  void erase_incoming_from(WalkNode& succ, uint32_t from_id);
  void sync_way_phi_domain(WalkNode& node);
  void cleanup_dropped_successor(uint32_t seed_id);
  void drain_ready_queue();
  enum class ReachResult : uint8_t { Yes, No, Unknown };
  ReachResult can_reach_bounded(uint32_t src_id, uint32_t dst_id, size_t max_visit = 128) const;
  bool can_reach(uint32_t src_id, uint32_t dst_id, size_t max_visit = 512) const;
  bool can_reach_nontrivial(uint32_t src_id, uint32_t dst_id, size_t max_visit = 512) const;
  uint32_t compute_from_ancestors(uint32_t from_id, bool& out_has_ext_call) const;
  bool is_post_call_divergent_reentry(uint32_t cand_id, uint32_t from_id, const EvalState& st_cur,
                                      const WalkPathMeta& meta_cur, uint32_t& from_anc_gen,
                                      bool& from_anc_has_ext_call) const;
  bool agrees_on_code_ptr_regs(const EvalState& prev, const EvalState& cur) const;
  bool agrees_on_full_concrete_state(const EvalState& prev, const WalkPathMeta& prev_meta, const EvalState& cur,
                                     const WalkPathMeta& cur_meta) const;

  void rebuild_node_entry_state(WalkNode& node, bool* out_lost_concrete = nullptr);
  void evaluate_node(uint32_t node_id);
  uint32_t route_to_target(uint32_t from_id, uint32_t edge_tag, VA next_addr, const EvalState& st,
                           const WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                           const ValueFacts::Constraints& constraints, uint64_t decides_tag = 0);
  uint32_t create_mid_block_node(uint32_t from_id, uint32_t edge_tag, VA block_addr, const BlockEvalStop::ForkArm& arm);
  uint32_t create_unexplored_leaf(uint32_t from_id, uint32_t edge_tag, VA addr, VA vpc, const char* reason);
  uint32_t create_case_transfer_node(uint32_t from_id, uint32_t edge_tag, VA site_pc, VA call_next_va,
                                     WalkIndirectXferKind xfer_kind, VA target_va, const EvalState& st,
                                     const WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                                     const ValueFacts::Constraints& constraints,
                                     const std::optional<WalkRetMeta>& ret_meta, bool bypass_defer);
  void handle_control_transfer(uint32_t node_id, VA site_pc, VA call_next_va, WalkIndirectXferKind xfer_kind,
                               ValueId target_val, bool target_is_stack_ptr, std::optional<VA> target_iat_slot,
                               EvalState& st, WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                               const ValueFacts::Constraints& constraints, const std::optional<WalkRetMeta>& ret_meta,
                               bool bypass_defer);
  std::pair<ValueId, bool> read_entry_return_value(uint32_t node_id, EvalState& st, const WalkPathMeta& meta);
  bool is_unwritten_win64_arg_reg(const EvalState& st, uint32_t reg_off, int arg_idx, bool is_tail_sentinel) const;
  void trim_inferred_win64_arity(EvalWalkEnv::CallAbiPlan& plan, const EvalState& st, bool is_tail_sentinel) const;
  void marshal_call_args(uint32_t node_id, const EvalWalkEnv::CallAbiPlan& plan, VA site_pc, VA sp_at_call,
                         EvalState& st, WalkPathMeta& meta, WalkCall& wcall, std::vector<CallPtrArg>& out_ptr_args,
                         bool& out_has_sym_stack_arg);
  void maybe_mark_dead_call_ret_push(uint32_t node_id, size_t pre_call_effs, VA site_pc, VA call_next_va, VA sp_at_call,
                                     bool is_call, const std::vector<CallPtrArg>& ptr_args, bool has_sym_stack_arg,
                                     const CallEffect* eff_ptr, const WalkCall& wcall);
  void clobber_call_memory(VA sp_at_call, const std::vector<CallPtrArg>& ptr_args, const CallEffect* eff, EvalState& st,
                           WalkPathMeta& meta, WalkCall& wcall);
  void clobber_call_regs_and_record_return(uint32_t node_id, const EvalWalkEnv::CallAbiPlan& plan,
                                           const std::vector<std::string>& preserved_regs, EvalState& st,
                                           WalkPathMeta& meta, WalkCall& wcall, bool zero_volatiles = false);
  void apply_external_call(uint32_t node_id, const CallEffect& eff, VA target_va, VA site_pc, VA call_next_va,
                           bool is_call, EvalState& st, WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                           const ValueFacts::Constraints& constraints,
                           std::vector<std::string> non_abi_input_regs = {});
  void apply_indirect_call(uint32_t node_id, ValueId target_val, int arity, VA site_pc, VA call_next_va,
                           bool is_tail_sentinel, const CallEffect* eff_override, bool is_call,
                           const std::optional<WalkRetMeta>& ret_meta, EvalState& st, WalkPathMeta& meta,
                           const std::map<ValueId, uint64_t>& known, const ValueFacts::Constraints& constraints);
  void pop_and_continue_after_call(uint32_t node_id, VA site_pc, VA call_next_va, uint32_t extra_pop, bool is_call,
                                   EvalState& st, WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                                   const ValueFacts::Constraints& constraints,
                                   std::optional<VA> pre_call_ret_va = std::nullopt, VA pre_call_sp = 0);
  void emit_open_indirect_switch(
      uint32_t node_id, VA site_pc, VA call_next_va, WalkIndirectXferKind xfer_kind, ValueId target_val,
      const std::vector<VA>& targets, bool keep_open_default, bool exhaustive, const EvalState& st,
      const WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known, const ValueFacts::Constraints& constraints,
      const std::optional<WalkRetMeta>& ret_meta, bool bypass_defer, uint64_t reuse_site_id = 0,
      const std::unordered_map<VA, std::vector<WalkOpenIndirect::CaseRegOverride>>* per_case_regs = nullptr,
      bool has_recovered_state = false);
  WalkOpenIndirect make_open_site(uint32_t node_id, VA site_pc, VA block_va, WalkIndirectXferKind xfer_kind,
                                  ValueId target_val, const std::string& target_kind,
                                  std::optional<std::pair<VA, VA>> two_vals, VA call_next_va,
                                  const std::optional<WalkRetMeta>& ret_meta, const EvalState& st,
                                  const WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                                  const ValueFacts::Constraints& constraints, std::unordered_set<VA> forced_cases,
                                  uint64_t reuse_site_id = 0);
  void concretize_state_under_known(EvalState& st, WalkPathMeta& meta, const std::map<ValueId, uint64_t>& known,
                                    const ValueFacts::Constraints& constraints);
  void prune_unreachable_nodes();
  void set_merge_def(ValueId phi, ValueId def);
  void erase_merge_def(ValueId phi);
  EvalWalkEnv& env_;
  ValueGraph graph_;
  ValueFacts facts_;
  std::unordered_map<ValueId, UnknownOrigin> unknown_origins_;
  std::unordered_set<ValueId> stack_derived_values_;
  std::unordered_map<ValueId, ValueId> merge_defs_;
  std::vector<ValueId> expand_cache_;
  std::vector<uint32_t> expand_cache_epoch_vec_;
  uint32_t expand_cache_epoch_ = 1;
  std::unordered_map<ValueId, std::vector<bool>> merge_arm_is_stack_ptr_;
  std::unordered_map<ValueId, ValueId> merge_way_phi_;
  uint32_t entry_node_id_ = 0;
  ValueId stack_base_val_ = 0;
  ValueId caller_stack_base_val_ = 0;
  std::vector<WalkNode> nodes_;
  std::map<WalkNodeKey, uint32_t> key_to_node_;

  // Staged min-depth worklist: `(topo_depth, revisit_count, addr, node_id)`.
  // Breaking same-depth ties by address evaluates fallthrough bodies before forward skip targets.
  std::set<std::tuple<uint32_t, uint32_t, VA, uint32_t>> ready_queue_;
  std::unordered_map<uint32_t, std::tuple<uint32_t, uint32_t, VA, uint32_t>> queued_key_;

  uint64_t next_site_id_ = 1;
  uint64_t next_clobber_site_id_ = 1;
  uint64_t eval_clock_ = 0;
  uint32_t indirect_expansions_used_ = 0;
  struct SavedExpandedSite {
    WalkNodeKey source_key;
    std::vector<VA> targets;
    VA insn_va = 0;
    VA block_va = 0;
    VA vpc = 0;
    bool bypass_defer = false;
  };
  void record_torn_down_expanded_site(const WalkNode& node);
  const SavedExpandedSite* find_saved_expanded_targets(const WalkNode& node, VA site_pc) const;

  std::unordered_map<uint64_t, uint32_t> site_id_to_node_;
  std::map<WalkNodeKey, SavedExpandedSite> expanded_node_targets_;
  std::map<std::pair<VA, VA>, std::vector<SavedExpandedSite>> rebuild_torn_down_targets_;
  std::unordered_map<std::string, EvalWalkEnv::CallAbiPlan> declared_extern_sigs_;
  std::unordered_set<uint32_t> reemit_prev_outgoing_;
  std::unordered_set<uint32_t> reemit_reattached_;
  std::unordered_set<uint32_t> deferred_dropped_succs_;
  std::unordered_set<uint32_t> dirty_nodes_;

  mutable std::vector<uint32_t> reach_gen_, reach_q_, rev_reach_gen_, from_anc_gen_;
  mutable uint32_t reach_epoch_ = 0, rev_reach_epoch_ = 0, from_anc_epoch_ = 0;
  std::vector<uint32_t> bump_gen_, bump_old_depth_;
  uint32_t bump_epoch_ = 0;

  // Telemetry
  uint32_t nodes_emitted_ = 0;
  uint32_t external_calls_ = 0;
  uint32_t merge_widens_ = 0;
  uint32_t fastfails_ = 0;
  uint32_t split_cap_hits_ = 0;
  uint32_t revisit_cap_hits_ = 0;
  uint32_t max_nodes_hits_ = 0;
  std::unordered_map<VA, uint32_t> nodes_per_va_;
  bool vip_symbolized_ = false;
  VA first_vip_lost_va_ = 0;
  VA first_rsp_lost_va_ = 0;
  std::unordered_set<VA> seen_vpcs_;
  std::vector<ConcolicUnresolvedSite> max_nodes_unresolved_;
  std::unordered_map<VA, std::vector<VA>> resolved_indirect_;
};

ConcolicWalkProfile build_walk_profile(const EvalWalk& walk, const EvalWalkEnv& env, const ConcolicReport& rep,
                                       const std::vector<uint8_t>& reachable, bool hit_refine_block_cap);

}  // namespace karyo::concolic
