#pragma once

#include <karyo/overlay.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/types.hpp>

#include <memory>
#include <string>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
}  // namespace llvm

namespace karyo {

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
  const std::string& func_name() const { return func_name_; }

  llvm::LLVMContext& context();
  llvm::Module& module();
  const llvm::Module& module() const;

  std::string to_ir_string() const;
  std::vector<uint8_t> to_bitcode() const;
  static std::unique_ptr<LiftedModule> from_bitcode(const std::vector<uint8_t>& bc, Arch arch,
                                                    VA entry_va = 0);

  /// Runs a custom Karyo OverlayConstantFoldPass: replaces addrspace(1) loads
  /// from constant addresses backed by `overlay` with LLVM ConstantInts.
  /// Returns the number of loads folded.
  uint32_t fold_overlay_constants(const OverlayMap& overlay);

  /// Runs Karyo's StackPromotionPass: promotes constant-offset RSP/ESP (karyo_stack)
  /// loads and stores from addrspace(1) into addrspace(0) inbounds GEPs so SROA/mem2reg
  /// lift stack spills and push/pop obfuscation into pure SSA registers.
  /// Returns the number of memory operations promoted.
  uint32_t promote_stack();

  /// Runs Karyo's PartialRegCleanupPass: simplifies redundant x86 partial-register
  /// bitmask insert/extract chains (`AL`/`AX`/`EAX` overwrites and narrow truncations).
  /// Returns the number of instructions simplified.
  uint32_t cleanup_partial_regs();

  /// Runs Karyo's CFFUnflattenPass: detects control-flow flattening dispatchers
  /// (SwitchInst or cascading ICmp chains driven by state PHIs), redirects constant
  /// and conditional (`select`) state transitions directly to target case blocks,
  /// and restores valid SSA dominance.
  /// Returns the number of flattened dispatcher edges bypassed.
  uint32_t unflatten_cff();

  /// Runs Karyo's algebraic MBA simplification pass (collapses linear MBA identities
  /// that stock LLVM InstCombine/-O2 misses, e.g. `(x^y) + 2*(x&y) -> x+y`).
  /// Returns the number of expressions simplified.
  uint32_t simplify_mba();

  /// Runs Trail of Bits' CoBRA 36-pass MBA solver across all functions in the module
  /// (handling linear, semilinear/constant-masked, polynomial, mixed-product, and narrowed
  /// `trunc` MBAs), optionally gated by per-expression Z3 equivalence proof.
  uint32_t simplify_mba_cobra(bool verify_z3 = true, uint32_t max_vars = 16,
                              uint32_t min_ast_size = 3);

  /// Runs Karyo's Z3-backed OpaquePredicatePass: folds provably constant conditional
  /// branches into unconditional jumps under exact path constraints.
  uint32_t fold_opaque_predicates(const OverlayMap* overlay = nullptr, uint32_t timeout_ms = 1000);

  /// Runs Karyo's Z3-backed in-module IndirectBranchResolvePass: converts `@karyo.jump_indirect`
  /// calls whose enumerated targets exist in this module into LLVM `SwitchInst`s.
  uint32_t resolve_indirect_branches(const OverlayMap* overlay = nullptr, uint32_t max_targets = 32,
                                     uint32_t timeout_ms = 1500);

  /// Promotes target-memory (`addrspace(1)`) VM context / virtual-stack accesses within
  /// `[ctx_base_va, ctx_base_va + ctx_size)` into a local `addrspace(0)` alloca so `SROA`/`mem2reg`
  /// convert virtual registers and virtual stacks into SSA values.
  uint32_t promote_vm_context(VA ctx_base_va, uint32_t ctx_size = 256);

  /// Specializes/unrolls a bytecode VM interpreter loop over constant `OverlayMap` VIP states
  /// (Futamura projection), folding bytecode fetches, handler dispatch switches, virtual branches,
  /// and virtual stack/register traffic into clean native LLVM IR.
  /// Returns the number of specialized virtual instruction states.
  uint32_t devirtualize_vm(const OverlayMap& overlay, uint32_t max_vstates = 128);

  /// Runs an LLVM New PassManager pipeline string (e.g. "mem2reg,instcombine,gvn,dce" or "default<O2>").
  /// Also recognizes Karyo helper pass names:
  ///   "overlay_fold", "stack_promote", "partial_reg_cleanup", "cff_unflatten",
  ///   "mba_simplify", "z3_opaque_pred", "z3_indirect_br", "vm_devirt".
  IRMetrics run_passes(const std::string& pipeline, const OverlayMap* overlay = nullptr);

  IRMetrics metrics() const;
  bool verify(std::string* error_out = nullptr) const;

  /// Compiles the LLVM module to a Windows COFF (.obj) relocatable object file.
  std::vector<uint8_t> emit_coff_object() const;

 private:
  Arch arch_;
  std::string func_name_;
  VA entry_va_ = 0;
  std::unique_ptr<llvm::LLVMContext> ctx_;
  std::unique_ptr<llvm::Module> mod_;
};

/// Lifts an x86 / x86-64 CFG via SLEIGH P-Code + dead-flag elimination into clean LLVM IR.
class LLVMLifter {
 public:
  explicit LLVMLifter(Arch arch, const std::string& spec_dir = KARYO_SLEIGH_SPEC_DIR);
  ~LLVMLifter() = default;

  std::unique_ptr<LiftedModule> lift_cfg(const CFG& cfg, const OverlayMap& mem,
                                         const std::string& func_name = "",
                                         const LiftOptions& opts = {});

  SleighEngine& sleigh() { return sleigh_; }

 private:
  Arch arch_;
  SleighEngine sleigh_;
};

}  // namespace karyo
