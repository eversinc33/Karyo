#pragma once

#include <karyo/overlay.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/types.hpp>

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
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
  uint32_t num_uses = 0;
  std::string text;
  std::vector<IRValueInfo> operands;
};

struct IRBasicBlockInfo {
  uint32_t index = 0;
  std::string name;
  std::optional<VA> va;
  std::vector<std::string> preds;
  std::vector<std::string> succs;
  std::vector<IRInstructionInfo> insts;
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
  const std::string& func_name() const { return func_name_; }

  llvm::LLVMContext& context();
  llvm::Module& module();
  const llvm::Module& module() const;

  std::string to_ir_string() const;
  std::vector<uint8_t> to_bitcode() const;
  static std::unique_ptr<LiftedModule> from_bitcode(const std::vector<uint8_t>& bc, Arch arch, VA entry_va = 0);
  static std::unique_ptr<LiftedModule> from_ir(const std::string& ir_text, Arch arch, VA entry_va = 0);

  /// Runs an LLVM New PassManager pipeline string (e.g. "mem2reg,instcombine,gvn,dce" or "default<O2>").
  /// Also recognizes Karyo helper pass names registered in `include/karyo/llvm_passes.hpp`:
  ///   "overlay_fold", "stack_promote", "partial_reg_cleanup", "path_specialize",
  ///   "mba_simplify", "branch_cond_prop", "finite_set_prop", "cobra_mba",
  ///   "z3_opaque_pred", "z3_indirect_br", "cleanup_split_phis", "forward_alloca_loads",
  ///   "localize_stack_frame".
  IRMetrics run_passes(const std::string& pipeline, const OverlayMap* overlay = nullptr);

  IRMetrics metrics() const;
  bool verify(std::string* error_out = nullptr) const;
  bool verify_no_leaked_poison(std::string* error_out = nullptr) const;

  /// Structured read-only view of the primary function's basic blocks and instructions
  /// (including per-instruction `!karyo.va` provenance).
  std::vector<IRBasicBlockInfo> inspect_blocks() const;

  /// Closed invariant-preserving IR mutation verbs (each validates types/SSA and runs verify()):
  bool fold_load_const(uint32_t bb_index, uint32_t inst_index, uint64_t value);
  bool fold_table_load(uint32_t bb_index, uint32_t inst_index, VA base_va, uint64_t lo, uint64_t hi,
                       const OverlayMap& overlay, bool require_const = false);
  bool replace_uses_with_const(uint32_t bb_index, uint32_t inst_index, uint64_t value, bool erase_if_unused = true);
  bool erase_if_dead(uint32_t bb_index, uint32_t inst_index);
  bool replace_indirect_br(uint32_t bb_index, uint32_t inst_index,
                           const std::vector<std::pair<uint64_t, std::string>>& cases,
                           const std::string& default_block = "");
  bool redirect_branch(uint32_t bb_index, uint32_t inst_index, const std::string& old_succ,
                       const std::string& new_succ);
  bool dominates(const std::string& bb_a, const std::string& bb_b) const;
  bool fold_icmp(uint32_t bb_index, uint32_t inst_index, bool value);
  uint32_t fold_icmps(const std::vector<std::tuple<uint32_t, uint32_t, bool>>& folds);

  struct ICmpRewrite {
    uint32_t target_bb = 0;
    uint32_t target_inst = 0;
    std::string pred;  // "eq","ne","ult","ule","ugt","uge","slt","sle","sgt","sge"
    std::string lhs_arg_name;
    uint32_t lhs_bb = 0;
    uint32_t lhs_inst = 0;
    uint64_t rhs_const = 0;
  };
  /// Batch-replace `i1`-typed instructions with `icmp <pred> <lhs>, <rhs_const>`, verifying dominance and IR once.
  uint32_t replace_with_icmps(const std::vector<ICmpRewrite>& rewrites);

  bool fold_branch(uint32_t bb_index, uint32_t inst_index, bool take_true);
  bool prune_switch_default(uint32_t bb_index, uint32_t inst_index,
                            std::optional<uint64_t> fallback_case_val = std::nullopt);
  uint32_t prune_covered_switches();

  /// Rewrite constant-folded `call inttoptr (i64 <VA> to ptr)(...)` calls into named `@sub_<va>` calls
  /// and record their VAs in `!karyo.extern_syms`. If `va_ranges` is non-empty, restricts to those ranges.
  uint32_t canonicalize_constant_calls(const std::vector<std::pair<VA, VA>>& va_ranges = {});

  /// Replace a dynamic API-lookup `CallInst` with `ptrtoint ptr @__karyo_iat_<api_name> to iN`.
  bool replace_call_with_iat(uint32_t bb_index, uint32_t inst_index, const std::string& api_name);

  /// Split overlapping `i128` / `<2 x i64>` loads & stores on non-escaping `addrspace(0)` allocas into `i64` pairs.
  uint32_t split_overlapping_allocas();

  /// Exact lockstep boolean-domain cone evaluator over `{0, 1}` leaves (scalar & `<2 x iN>`).
  std::optional<std::vector<uint64_t>> eval_boolean_cone(uint32_t bb_index, uint32_t inst_index, bool strict_01 = true,
                                                         uint32_t max_leaves = 14) const;

  /// Compiles the LLVM module to a Windows COFF (.obj) relocatable object file.
  std::vector<uint8_t> emit_coff_object() const;

  /// Extracts any custom external symbol -> target VA bindings recorded in `!karyo.extern_syms`.
  std::unordered_map<std::string, VA> extern_symbols() const;

 private:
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
