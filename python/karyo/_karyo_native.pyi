"""Karyo C++20 native reverse engineering & deobfuscation core"""



class ProjectHandle:
    pass

class OverlayHandle:
    pass

class ModuleHandle:
    pass

class SessionHandle:
    pass

class StateViewHandle:
    pass

def project_create(*args) -> object:
    """Create Karyo project from PE binary."""

def project_open(*args) -> object:
    """Open existing Karyo workspace."""

def project_from_raw_code(*args) -> object:
    """Create project from raw x86/x64 machine code."""

def project_info(*args) -> object:
    """Get project metadata."""

def project_sections(*args) -> object:
    """List PE sections."""

def project_imports(*args) -> object:
    """List PE imports."""

def project_exports(*args) -> object:
    """List PE exports."""

def project_pdata_entries(*args) -> object:
    """List Win64 .pdata entries."""

def project_functions(*args) -> object:
    """List discovered functions."""

def project_add_function(*args) -> object:
    """Register a function VA in the workspace."""

def project_triage(*args) -> object:
    """Rank functions by obfuscation score."""

def project_disasm(*args) -> object:
    """Disassemble instructions at VA."""

def project_show_disassembly(*args) -> object:
    """Show formatted disassembly."""

def project_build_cfg(*args) -> object:
    """Build CFG for function."""

def project_base_overlay(*args) -> object:
    """Clone base OverlayMap."""

def project_lift_function(*args) -> object:
    """Lift function to LLVM IR."""

def project_patch_binary(*args) -> object:
    """Compile COFF objects, inject .karyo section, and patch PE binary."""

def project_resolve_indirect_jumps(*args) -> object:
    """Interleaved Z3 + LLVM indirect jump CFG recovery."""

def project_emulate_function(*args) -> object:
    """Run Unicorn concrete micro-emulation on function."""

def project_differential_test_patched(*args) -> object:
    """Run Unicorn differential execution comparing original vs patched PE."""

def project_verify_by_emulation(*args) -> object:
    """
    Run relocated-PE Unicorn equivalence verification across custom InputCases.
    """

def overlay_create() -> object:
    """Create empty OverlayMap."""

def overlay_clone(*args) -> object:
    """Clone OverlayMap."""

def overlay_add_region(*args) -> object:
    """Add memory region to OverlayMap."""

def overlay_mark_const(*args) -> object:
    """Mark existing VA range constant."""

def overlay_mark_mutable(*args) -> object:
    """Mark existing VA range mutable."""

def overlay_mark_volatile(*args) -> object:
    """Mark existing VA range volatile."""

def overlay_read(*args) -> object:
    """Read bytes from OverlayMap."""

def overlay_read_const_uint(*args) -> object:
    """Read constant integer from OverlayMap."""

def overlay_is_constant(*args) -> object:
    """Check if range is constant."""

def overlay_find_bytes(*args) -> object:
    """Scan overlay for byte pattern."""

def overlay_find_pattern(*args) -> object:
    """Scan overlay for wildcard hex pattern."""

def module_ir_string(*args) -> object:
    """Get LLVM IR text."""

def module_bitcode(*args) -> object:
    """Serialize LLVM module to bitcode."""

def module_from_bitcode(*args) -> object:
    """Restore LLVM module from bitcode."""

def module_from_ir(*args) -> object:
    """Parse LLVM module from textual IR."""

def module_from_ir_like(*args) -> object:
    """
    Parse textual IR preserving arch, entry_va, and image_bounds from an existing module.
    """

def module_image_bounds(*args) -> object:
    """Return (image_base, image_end) of LLVM module."""

def module_external_call_targets(*args) -> object:
    """Return sorted unique target VAs called by module functions."""

def module_metrics(*args) -> object:
    """Get IR complexity metrics."""

def module_inspect_blocks(*args) -> object:
    """
    Structured read-only view of basic blocks, instructions, operands, and !karyo.va.
    """

def module_fold_load_const(*args) -> object:
    """Fold an integer LoadInst to a ConstantInt and erase it."""

def module_fold_table_load(*args) -> object:
    """
    Fold an indexed addrspace(1) table load into a constant addrspace(0) lookup table.
    """

def module_replace_uses_with_const(*args) -> object:
    """Replace all uses of an integer instruction with a ConstantInt."""

def module_erase_if_dead(*args) -> object:
    """Erase a non-terminator instruction if it has no remaining uses."""

def module_replace_indirect_br(*args) -> object:
    """Replace an indirectbr or @karyo.jump_indirect with a SwitchInst."""

def module_redirect_branch(*args) -> object:
    """Redirect terminator successor edges old_succ -> new_succ safely."""

def module_eval_boolean_cone(*args) -> object:
    """Evaluate bounded {0, 1} boolean-domain cone over an IR instruction."""

def module_dominates(*args) -> object:
    """Return True if basic block bb_a dominates basic block bb_b."""

def module_fold_icmp(*args) -> object:
    """Fold an icmp instruction to a constant boolean and erase it."""

def module_apply_transaction(*args) -> object:
    """Apply a batch of IR mutation ops atomically with one verify."""

def module_replace_symbol_addr(*args) -> object:
    """Replace uses of an integer instruction with ptrtoint @<symbol_name>."""

def module_fold_branch(*args) -> object:
    """Fold a conditional branch to an unconditional branch with PHI cleanup."""

def module_prune_switch_default(*args) -> object:
    """
    Redirect a switch default edge to a case block while preserving PHI multiplicity.
    """

def module_prune_covered_switches(*args) -> object:
    """
    Prune unreachable switch default edges whose boolean-domain cone is covered by cases.
    """

def module_canonicalize_constant_calls(*args) -> object:
    """
    Rewrite constant-folded inttoptr calls into named @sub_<va> calls and !karyo.extern_syms.
    """

def module_split_overlapping_allocas(*args) -> object:
    """
    Split overlapping i128/<2 x i64> loads and stores on non-escaping stack allocas into i64 pairs.
    """

def module_fold_overlay(*args) -> object:
    """Fold constant OverlayMap loads."""

def module_promote_stack(*args) -> object:
    """Promote RSP/ESP stack memory accesses to addrspace(0) allocas."""

def module_cleanup_partial_regs(*args) -> object:
    """Simplify redundant partial-register bitmasks."""

def module_find_dispatchers(*args) -> object:
    """Find control-flow-flattening dispatchers in module."""

def module_specialize_paths(*args) -> object:
    """Specialize execution paths across flattened dispatchers."""

def module_simplify_mba(*args) -> object:
    """Simplify linear Mixed Boolean-Arithmetic identities."""

def module_propagate_branch_conditions(*args) -> object:
    """Lower switches on select trees and propagate dominating branch conditions."""

def module_propagate_finite_sets(*args) -> object:
    """Run bounded finite-set multi-constant lattice propagation."""

def module_simplify_mba_cobra(*args) -> object:
    """
    Simplify linear, semilinear, polynomial, and mixed MBAs via Trail of Bits CoBRA.
    """

def cobra_simplify_expr(*args) -> object:
    """
    Simplify a standalone MBA expression string via Trail of Bits CoBRA + Z3.
    """

def module_fold_opaque_predicates(*args) -> object:
    """Fold provably constant conditional branches via Z3."""

def module_enumerate_indirect_targets(*args) -> object:
    """Enumerate indirect jump targets via Z3."""

def module_resolve_indirect_branches(*args) -> object:
    """Convert resolved in-module indirect jumps into LLVM SwitchInst."""

def module_promote_memory_arena(*args) -> object:
    """Promote memory arena to alloca."""

def module_cleanup_split_phis(*args) -> object:
    """Cleanup split PHIs."""

def module_localize_stack_frame(*args) -> object:
    """Localize surviving synthetic stack addresses onto local addrspace(0) frame alloca."""

def state_view_pc(*args) -> object:
    """Read current instruction VA from StateView."""

def state_view_read_reg(*args) -> object:
    """Read register from StateView."""

def state_view_read_mem(*args) -> object:
    """Read memory from StateView."""

def project_explore_concolic(*args) -> object:
    """Run concolic exploration."""

def project_resume_concolic(*args) -> object:
    """Resume live concolic exploration."""

def project_explore_concolic_batch(*args) -> object:
    """Run shared-cache batch concolic exploration."""

def z3_verify_equiv(*args) -> object:
    """Fuzz-then-prove semantic equivalence between two LiftedModules."""

def module_run_passes(*args) -> object:
    """Run LLVM / Karyo pass pipeline."""

def module_verify(*args) -> object:
    """Verify LLVM module."""

def module_emit_coff(*args) -> object:
    """Emit Windows COFF .obj bytes."""

def module_extern_symbols(*args) -> object:
    """Get custom external symbol -> VA map from !karyo.extern_syms."""

def ws_current_branch(*args) -> object:
    """Get current branch."""

def ws_head_commit(*args) -> object:
    """Get HEAD commit ID."""

def ws_branches(*args) -> object:
    """List branches."""

def ws_history(*args) -> object:
    """Get commit history."""

def ws_begin_experiment(*args) -> object:
    """Begin experiment branch."""

def ws_commit_experiment(*args) -> object:
    """Commit experiment."""

def ws_rollback_experiment(*args) -> object:
    """Rollback experiment."""

def ws_checkout(*args) -> object:
    """Checkout ref."""

def ws_save_ir(*args) -> object:
    """Stage function IR in workspace."""

def ws_load_ir(*args) -> object:
    """Load function IR from workspace."""

def ws_save_overlay(*args) -> object:
    """Stage function overlay."""

def ws_load_overlay(*args) -> object:
    """Load function overlay."""

def ws_diff_function(*args) -> object:
    """Diff function metrics across refs."""
