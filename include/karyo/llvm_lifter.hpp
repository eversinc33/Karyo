#pragma once

#include <karyo/overlay.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/types.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
class Value;
}  // namespace llvm

namespace karyo {

struct DispatcherInfo {
  std::string block_name;
  uint32_t pred_count = 0;
  uint32_t succ_count = 0;
  uint32_t resolvable_preds = 0;
  bool has_switch = false;
  std::vector<std::string> state_phis;
};

struct PathSpecializeOptions {
  std::vector<std::string> target_blocks;
  std::vector<std::string> state_phis;
  uint32_t max_hops = 24;
  uint32_t max_iters = 64;
};

struct IRValueInfo {
  std::string name;
  std::string type;
  uint32_t bitwidth = 0;
  std::optional<uint32_t> addrspace;
  bool is_const = false;
  std::optional<uint64_t> const_int;
  std::optional<std::string> const_int_hex;
  bool is_arg = false;
  bool is_inst = false;
  std::optional<uint32_t> def_bb_index;
  std::optional<uint32_t> def_inst_index;
};

struct IRInstructionInfo {
  uint32_t bb_index = 0;
  uint32_t inst_index = 0;
  std::string parent;
  std::string name;
  std::string opcode;
  std::string type;
  uint32_t bitwidth = 0;
  std::optional<uint32_t> addrspace;
  std::optional<VA> va;
  std::optional<std::string> callee;
  std::optional<std::string> predicate;
  std::vector<std::string> flags;
  uint32_t num_uses = 0;
  std::string text;
  std::vector<IRValueInfo> operands;
  std::optional<uint64_t> ir_version;
};

struct IRBasicBlockInfo {
  uint32_t index = 0;
  std::string name;
  std::optional<VA> va;
  std::vector<std::string> preds;
  std::vector<std::string> succs;
  std::vector<IRInstructionInfo> insts;
};

enum class IRTransactionOpKind : uint8_t {
  ReplaceConst = 0,
  FoldICmp = 1,
  ReplaceSymbolAddr = 2,
  FoldBranch = 3,
  RedirectBranch = 4,
  ReplaceIndirectBr = 5,
  PruneSwitchDefault = 6,
  EraseIfDead = 7,
};

struct IRTransactionOp {
  IRTransactionOpKind kind = IRTransactionOpKind::ReplaceConst;
  uint32_t bb_index = 0;
  uint32_t inst_index = 0;
  uint64_t const_value = 0;
  bool bool_value = false;
  bool erase_if_unused = true;
  std::string str_arg1;  // symbol_name | old_succ | default_block
  std::string str_arg2;  // new_succ
  std::vector<std::pair<uint64_t, std::string>> switch_cases;
  std::optional<uint64_t> fallback_case_val;
};

/// Owns a lifted LLVM Module and its LLVMContext.
class LiftedModule {
 public:
  LiftedModule(Arch arch, std::string func_name, VA entry_va);
  ~LiftedModule();

  LiftedModule(LiftedModule&&) noexcept;
  LiftedModule& operator=(LiftedModule&&) noexcept;
  LiftedModule(const LiftedModule&) = delete;
  LiftedModule& operator=(const LiftedModule&) = delete;

  Arch arch() const { return arch_; }
  VA entry_va() const { return entry_va_; }
  VA image_base() const { return image_base_; }
  VA image_end() const { return image_end_; }
  void set_image_bounds(VA image_base, VA image_end);
  /// Records proven ASLR-relocatable image-address VAs in `!karyo.reloc_vas` metadata.
  void add_reloc_vas(const std::vector<VA>& vas);
  /// Returns sorted unique VAs recorded in `!karyo.reloc_vas`.
  std::vector<VA> reloc_vas() const;
  const std::string& func_name() const { return func_name_; }

  llvm::LLVMContext& context() { return *ctx_; }
  llvm::Module& module() { return *mod_; }
  const llvm::Module& module() const { return *mod_; }

  std::string to_ir_string() const;
  std::vector<uint8_t> to_bitcode() const;
  std::unique_ptr<LiftedModule> clone() const;
  /// Links defined functions and globals from `other` into this module (strong exception safety).
  /// When `internalize` is true, newly linked defined functions receive internal linkage; when
  /// `always_inline` is true, they also receive the `alwaysinline` attribute.
  void link(const LiftedModule& other, bool internalize = false, bool always_inline = false);
  static std::unique_ptr<LiftedModule> from_bitcode(const std::vector<uint8_t>& bc, Arch arch, VA entry_va = 0);
  static std::unique_ptr<LiftedModule> from_ir(const std::string& ir_text, Arch arch, VA entry_va = 0);
  static std::unique_ptr<LiftedModule> from_ir_like(const LiftedModule& orig, const std::string& ir_text);

  /// Runs an LLVM New PassManager pipeline string (e.g. "mem2reg,instcombine,gvn,dce" or "default<O2>").
  /// Also recognizes the 29 Karyo helper passes registered in `include/karyo/llvm_passes.hpp`
  /// (with optional `<key=val;...>` parameters on supported passes):
  ///   "overlay_fold<trust_const=0|1>", "fold_const_overlay_loops<max_iters=N;trust_const=0|1>",
  ///   "fold_luts<max_combos=N;trust_const=0|1>", "stack_promote",
  ///   "partial_reg_cleanup", "path_specialize<max_hops=N;max_iters=N>", "mba_simplify", "branch_cond_prop",
  ///   "finite_set_prop", "flag_compare_fold",
  ///   "cobra_mba<verify_smt=0|1;max_vars=N;min_ast_size=N;total_timeout_ms=N;max_exprs=N>",
  ///   "smt_opaque_pred<timeout_ms=N>", "smt_branch_cmp<timeout_ms=N>", "smt_indirect_br<max_targets=N;timeout_ms=N>",
  ///   "cleanup_split_phis", "forward_alloca_loads", "dead_alloca_stores", "dead_alloca",
  ///   "localize_stack_frame", "compact_stack_frame", "scalarize_allocas<max_bytes=N;assume_isolated_slots=0|1>",
  ///   "prune_dead_clobber_ranges", "prune_covered_switches", "canonicalize_constant_calls", "strip_dead_timing",
  ///   "strip_site_bundles", "stub_open_sites_for_preview<zero_clobber_regs=0|1>",
  ///   "prove_loop_invariants<max_loop_blocks=N;max_iters=N>",
  ///   "promote_symbolic_stack_window<max_window_bytes=N;min_accesses=N;assume_disjoint_bases=0|1>".
  IRMetrics run_passes(const std::string& pipeline, const OverlayMap* overlay = nullptr);

  /// Attaches LLVM's native `range(iN lo, hi)` parameter attribute to integer argument `arg_index`
  /// of the primary defined function (`lo != hi` with `lo, hi < 2^N`, half-open `[lo, hi)` mod `2^N`).
  void set_param_range(uint32_t arg_index, uint64_t lo, uint64_t hi);

  IRMetrics metrics() const;
  bool verify(std::string* error_out = nullptr) const;
  bool verify_no_leaked_poison(std::string* error_out = nullptr) const;

  /// Structured read-only view of the primary function's basic blocks and instructions
  /// (including per-instruction `!karyo.va` provenance).
  std::vector<IRBasicBlockInfo> inspect_blocks() const;

  /// Closed invariant-preserving IR mutation verbs (each validates types/SSA and runs verify()):
  uint32_t apply_transaction(const std::vector<IRTransactionOp>& ops);
  bool fold_load_const(uint32_t bb_index, uint32_t inst_index, uint64_t value);
  bool fold_table_load(uint32_t bb_index, uint32_t inst_index, VA base_va, uint64_t lo, uint64_t hi,
                       const OverlayMap& overlay, bool require_const = false);
  bool replace_uses_with_const(uint32_t bb_index, uint32_t inst_index, uint64_t value, bool erase_if_unused = true);
  bool replace_symbol_addr(uint32_t bb_index, uint32_t inst_index, const std::string& symbol_name,
                           bool erase_if_unused = true);
  bool erase_if_dead(uint32_t bb_index, uint32_t inst_index);
  bool replace_indirect_br(uint32_t bb_index, uint32_t inst_index,
                           const std::vector<std::pair<uint64_t, std::string>>& cases,
                           const std::string& default_block = "");
  bool redirect_branch(uint32_t bb_index, uint32_t inst_index, const std::string& old_succ,
                       const std::string& new_succ);
  bool dominates(const std::string& bb_a, const std::string& bb_b) const;
  bool fold_icmp(uint32_t bb_index, uint32_t inst_index, bool value);

  bool fold_branch(uint32_t bb_index, uint32_t inst_index, bool take_true);
  bool prune_switch_default(uint32_t bb_index, uint32_t inst_index,
                            std::optional<uint64_t> fallback_case_val = std::nullopt);
  uint32_t prune_covered_switches();

  /// Rewrite constant-folded `call inttoptr (i64 <VA> to ptr)(...)` calls into named `@sub_<va>` calls
  /// and record their VAs in `!karyo.extern_syms`. If `va_ranges` is non-empty, restricts to those ranges.
  uint32_t canonicalize_constant_calls(const std::vector<std::pair<VA, VA>>& va_ranges = {});

  /// Split overlapping `i128` / `<2 x i64>` loads & stores on non-escaping `addrspace(0)` allocas into `i64` pairs.
  uint32_t split_overlapping_allocas();

  /// Partition and compact escaped stack-frame allocas into tight frame + private allocas.
  uint32_t compact_stack_frame();

  /// Replaces open `@karyo.jump_indirect`/`@karyo.intrinsic.unexplored` sites (and optionally
  /// `@karyo.intrinsic.clobber_reg.*` calls) with preview-only external stubs, tagging the module
  /// with `!karyo.preview_stubbed` so production COFF codegen and binary patching refuse it.
  uint32_t stub_open_sites_for_preview(bool zero_clobber_regs = false);

  /// Extracts a single-entry basic-block region of the primary defined function into an independent
  /// `LiftedModule`, promoting live-ins to conservative parameters and optionally anchoring live-outs.
  std::unique_ptr<LiftedModule> extract_region(const std::vector<std::string>& block_names,
                                               const std::string& entry_block = "",
                                               bool capture_live_outs = true) const;

  /// Proves inductive natural-loop header PHI invariants via greatest-fixpoint single-iteration
  /// region probes and replaces each proven invariant PHI with its entry value.
  uint32_t prove_loop_invariants(const std::string& pipeline = "", const OverlayMap* overlay = nullptr,
                                 uint32_t max_loop_blocks = 16, uint32_t max_iters = 8);

  /// Exact lockstep boolean-domain cone evaluator over `{0, 1}` leaves (scalar & `<2 x iN>`).
  std::optional<std::vector<uint64_t>> eval_boolean_cone(uint32_t bb_index, uint32_t inst_index, bool strict_01 = true,
                                                         uint32_t max_leaves = 14) const;

  /// Compiles the LLVM module to a Windows COFF (.obj) relocatable object file.
  /// When `allow_preview` is false (default), refuses modules tainted with `!karyo.preview_stubbed`
  /// or `!karyo.trace_slice`, or containing forbidden intrinsics. When `allow_preview` is true,
  /// clones the module and stubs open sites + `clobber_reg` on the clone for decompiler preview
  /// without mutating `*this`. When `embed_const_overlay` is non-null, materializes referenced
  /// read-only `MemoryMutability::Constant` overlay slices as private constant globals instead of
  /// external `@__karyo_va_*` symbols (failing closed on call targets, direct writes, negative
  /// offsets, or non-Constant bytes).
  std::vector<uint8_t> emit_coff_object(bool allow_preview = false,
                                        const OverlayMap* embed_const_overlay = nullptr) const;

  /// True iff the module carries `!karyo.trace_slice` metadata (single-trace symbolic slice).
  bool is_trace_slice() const;

  /// Extracts any custom external symbol -> target VA bindings recorded in `!karyo.extern_syms`.
  std::unordered_map<std::string, VA> extern_symbols() const;
  /// Returns sorted unique target VAs called directly via `@__karyo_va_<hex>` or custom external symbols.
  std::vector<VA> external_call_targets() const;

 private:
  void restore_from_bitcode(const std::vector<uint8_t>& bc);

  Arch arch_;
  std::string func_name_;
  VA entry_va_ = 0;
  VA image_base_ = 0;
  VA image_end_ = 0;
  std::unique_ptr<llvm::LLVMContext> ctx_;
  std::unique_ptr<llvm::Module> mod_;
};

/// Lifts an x86 / x86-64 CFG via SLEIGH P-Code + dead-flag elimination into clean LLVM IR.
class LLVMLifter {
 public:
  explicit LLVMLifter(Arch arch, const std::string& spec_dir = KARYO_SLEIGH_SPEC_DIR);
  ~LLVMLifter() = default;

  std::unique_ptr<LiftedModule> lift_cfg(const CFG& cfg, const OverlayMap& mem, const std::string& func_name = "",
                                         const LiftOptions& opts = {});
  std::unique_ptr<LiftedModule> lift_pcode_cfg(const CFG& cfg, const std::map<VA, PCodeBlock>& pcode_blocks,
                                               const OverlayMap& mem, const std::string& func_name = "",
                                               const LiftOptions& opts = {});

  SleighEngine& sleigh() { return sleigh_; }

 private:
  Arch arch_;
  SleighEngine sleigh_;
};

/// Verifies that no `llvm::PoisonValue` appears anywhere in non-declaration functions of `mod`
/// (including nested inside aggregate/vector/expression constants), except as the base operand (0)
/// of an `insertelement` or `insertvalue` chain that completely overwrites all lanes/leaf fields
/// before any non-insert use.
bool verify_no_leaked_poison(const llvm::Module& mod, std::string* error_out = nullptr);

}  // namespace karyo
