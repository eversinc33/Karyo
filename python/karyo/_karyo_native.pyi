"""Karyo C++20 native reverse engineering & deobfuscation core"""

from __future__ import annotations

from typing import Any, Dict, Final, Iterable, List, Optional, Sequence, Tuple, Union


class DispatcherInfo:
    block_name: Final[str]
    pred_count: Final[int]
    succ_count: Final[int]
    resolvable_preds: Final[int]
    has_switch: Final[bool]
    state_phis: Final[List[str]]


class TriageEntry:
    va: Final[int]
    name: Final[str]
    block_count: Final[int]
    insn_count: Final[int]
    edge_count: Final[int]
    cyclomatic_complexity: Final[int]
    indirect_branch_count: Final[int]
    bitwise_op_count: Final[int]
    bitwise_ratio: Final[float]
    obfuscation_score: Final[float]
    def to_dict(self) -> Dict[str, Any]: ...


class IRMetrics:
    block_count: Final[int]
    insn_count: Final[int]
    alloca_count: Final[int]
    load_count: Final[int]
    store_count: Final[int]
    intrinsic_count: Final[int]
    indirect_br_count: Final[int]
    def __init__(
        self,
        block_count: int = 0,
        insn_count: int = 0,
        alloca_count: int = 0,
        load_count: int = 0,
        store_count: int = 0,
        intrinsic_count: int = 0,
        indirect_br_count: int = 0,
    ) -> None: ...
    def to_dict(self) -> Dict[str, int]: ...
    @staticmethod
    def from_dict(d: Dict[str, int]) -> IRMetrics: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...


class PassPluginInfo:
    path: Final[str]
    name: Final[str]
    version: Final[str]
    def to_dict(self) -> Dict[str, str]: ...


class ExperimentDiff:
    from_commit: Final[str]
    to_commit: Final[str]
    function_va: Final[int]
    blocks_delta: Final[int]
    insns_delta: Final[int]
    indirect_br_delta: Final[int]
    insns_ratio: Final[float]


class PatchedFunctionRecord:
    original_va: Final[int]
    injected_code_va: Final[int]
    detour_target_va: Final[int]
    code_size: Final[int]
    relocations_applied: Final[int]


class PatchReport:
    output_path: Final[str]
    karyo_section_va: Final[int]
    karyo_section_size: Final[int]
    base_relocations_added: Final[int]
    functions: Final[List[PatchedFunctionRecord]]
    import_iat_vas: Final[Dict[str, int]]
    import_thunk_vas: Final[Dict[str, int]]
    raw_patches_applied: Final[int]
    import_rewrites_applied: Final[int]
    def to_dict(self) -> Dict[str, Any]: ...


class PDataEntry:
    start_va: Final[int]
    end_va: Final[int]
    unwind_va: Final[int]


class MemWriteEvent:
    step: Final[int]
    pc: Final[int]
    addr: Final[int]
    size: Final[int]
    value: Final[int]
    regs: Final[Dict[str, int]]


class MemReadEvent:
    step: Final[int]
    pc: Final[int]
    addr: Final[int]
    size: Final[int]
    value: Final[int]
    regs: Final[Dict[str, int]]


class BreakpointHit:
    step: Final[int]
    pc: Final[int]
    regs: Final[Dict[str, int]]


class EmulationResult:
    halted_cleanly: Final[bool]
    insns_executed: Final[int]
    final_pc: Final[int]
    final_regs: Final[Dict[str, int]]
    executed_pcs: Final[List[int]]
    trace_truncated: Final[bool]
    observed_indirect_edges: Final[Dict[int, List[int]]]
    snapshots: Final[Dict[int, bytes]]
    mem_writes: Final[List[MemWriteEvent]]
    mem_reads: Final[List[MemReadEvent]]
    bp_hits: Final[List[BreakpointHit]]
    error: Final[str]
    def apply_snapshots(self, overlay: Any, const: bool = True, label: str = "emu_snap") -> None: ...


class VectorDiffResult:
    index: Final[int]
    status: Final[str]
    expected_ret: Final[int]
    actual_ret: Final[int]
    orig_halted: Final[bool]
    patched_halted: Final[bool]
    orig_insns: Final[int]
    patched_insns: Final[int]
    reason: Final[str]
    def to_dict(self) -> Dict[str, Any]: ...


class DifferentialTestResult:
    passed: Final[bool]
    vectors_tested: Final[int]
    total_insns_a: Final[int]
    total_insns_b: Final[int]
    failing_input: Final[Dict[str, int]]
    expected_ret: Final[int]
    actual_ret: Final[int]
    reason: Final[str]
    results: Final[Tuple[VectorDiffResult, ...]]
    def to_dict(self) -> Dict[str, Any]: ...


class CoBRAResult:
    simplified: Final[bool]
    verified: Final[bool]
    smt_proven: Final[bool]
    spot_checked: Final[bool]
    input_expr: Final[str]
    output_expr: Final[str]
    semantic_class: Final[str]
    bitwidth: Final[int]
    variables: Final[List[str]]
    active_variables: Final[List[str]]
    reason: Final[str]
    def to_dict(self) -> Dict[str, Any]: ...


class EquivProof:
    status: Final[str]
    equivalent: Final[bool]
    fuzz_passed: Final[bool]
    counterexample: Final[Dict[str, int]]
    reason: Final[str]
    def to_dict(self) -> Dict[str, Any]: ...


class ConcolicPlace:
    addr: Final[int]
    vpc: Final[int]
    rsp: Final[int]
    state_hash: Final[int]
    split_id: Final[int]
    revisit_count: Final[int]


class ConcolicUnresolvedSite:
    block_va: Final[int]
    vpc: Final[int]
    kind: Final[str]


class JumpIndirectSiteInfo:
    site_id: Final[int]
    block_name: Final[str]
    insn_va: Final[int]
    block_va: Final[int]
    vpc: Final[int]
    rsp: Final[int]
    state_hash: Final[int]
    xfer_kind: Final[str]
    target_ssa_name: Final[str]
    target_kind: Final[str]
    two_vals: Final[Optional[Tuple[int, int]]]
    target_expr_preview: Final[str]


class ConcolicRetSite:
    ret_va: Final[int]
    from_vpc: Final[int]
    rsp_at_ret: Final[Optional[int]]
    stack_top_delta: Final[Optional[int]]
    outcome: Final[str]
    target_va: Final[Optional[int]]
    target_expr_preview: Final[str]


class UnknownApiDiagnostic:
    synth_va: Final[int]
    iat_va: Final[int]
    dll: Final[str]
    name: Final[str]
    message: Final[str]


class Win32ApiSig:
    num_args: Final[int]
    has_known_arity: Final[bool]
    is_stdcall: Final[bool]
    is_fastcall: Final[bool]
    is_noreturn: Final[bool]
    is_variadic: Final[bool]
    is_x64_only: Final[bool]
    stack_bytes: Final[int]
    x86_stdcall_pop_bytes: Final[int]


class ConcolicStateProxy:
    pc: Final[int]
    from_va: Final[int]
    def reg(self, name: str) -> Optional[int]: ...
    def mem(self, va: int, size: int = 8) -> Optional[int]: ...


class MemoryArena:
    name: str
    base_va: int
    size: int
    thread_private: bool
    assume_isolated: bool
    def __init__(
        self,
        name: str,
        base_va: int,
        size: int,
        thread_private: bool = False,
        assume_isolated: bool = False,
    ) -> None: ...


class StateExpr:
    kind: str
    imm: int
    reg_name: str
    byte_width: int
    lhs: Optional[StateExpr]
    rhs: Optional[StateExpr]
    def __init__(
        self,
        kind: str,
        imm: int = 0,
        reg_name: str = "",
        byte_width: int = 8,
        lhs: Optional[StateExpr] = None,
        rhs: Optional[StateExpr] = None,
    ) -> None: ...
    @staticmethod
    def const(val: int) -> StateExpr: ...
    @staticmethod
    def reg(name: str) -> StateExpr: ...
    @staticmethod
    def mem(addr: Union[int, StateExpr], width: int = 8) -> StateExpr: ...
    @staticmethod
    def reg_mem(reg_name: str, offset: int = 0, width: int = 8) -> StateExpr: ...
    def __add__(self, other: Union[int, StateExpr]) -> StateExpr: ...
    def __sub__(self, other: Union[int, StateExpr]) -> StateExpr: ...
    def __and__(self, other: Union[int, StateExpr]) -> StateExpr: ...
    def __or__(self, other: Union[int, StateExpr]) -> StateExpr: ...
    def __xor__(self, other: Union[int, StateExpr]) -> StateExpr: ...
    def __lshift__(self, other: Union[int, StateExpr]) -> StateExpr: ...
    def __rshift__(self, other: Union[int, StateExpr]) -> StateExpr: ...
    def to_dict(self) -> Dict[str, Any]: ...


class CallEffect:
    symbol_name: str
    arity: int
    stdcall_pop_bytes: int
    calling_conv: str
    ret_bits: int
    is_noreturn: bool
    is_variadic: bool
    clobber_writable_image: bool
    clobber_constant_memory: bool
    clobber_ranges: List[Tuple[int, int]]
    preserved_regs: List[str]
    def __init__(
        self,
        symbol_name: str,
        arity: int = 4,
        stdcall_pop_bytes: int = 0,
        calling_conv: str = "auto",
        ret_bits: int = 0,
        is_noreturn: bool = False,
        clobber_writable_image: bool = False,
        clobber_ranges: Sequence[Tuple[int, int]] = (),
        preserved_regs: Sequence[str] = (),
        is_variadic: bool = False,
        clobber_constant_memory: bool = False,
    ) -> None: ...
    def to_dict(self) -> Dict[str, Any]: ...


class BasicBlock:
    start_va: Final[int]
    end_va: Final[int]
    instructions: Final[List[Dict[str, Any]]]
    successors: Final[List[int]]
    has_indirect_branch: Final[bool]
    is_return_block: Final[bool]


class CFG:
    entry_va: Final[int]
    blocks: Final[Dict[int, BasicBlock]]
    unresolved_indirect_blocks: Final[List[int]]
    truncated: Final[bool]
    reachable_leaders: Final[int]
    def outline(self) -> Dict[str, Any]: ...


class IRValue:
    name: Final[str]
    type: Final[str]
    bitwidth: Final[int]
    addrspace: Final[Optional[int]]
    is_const: Final[bool]
    const_int: Final[Optional[int]]
    is_arg: Final[bool]
    is_inst: Final[bool]
    def_bb_index: Final[Optional[int]]
    def_inst_index: Final[Optional[int]]


class IRInstruction:
    bb_index: Final[int]
    inst_index: Final[int]
    parent: Final[str]
    name: Final[str]
    opcode: Final[str]
    type: Final[str]
    bitwidth: Final[int]
    addrspace: Final[Optional[int]]
    va: Final[Optional[int]]
    callee: Final[Optional[str]]
    predicate: Final[Optional[str]]
    flags: Final[Tuple[str, ...]]
    num_uses: Final[int]
    text: Final[str]
    operands: Final[Tuple[IRValue, ...]]
    ir_version: Final[Optional[int]]
    def is_karyo_indirect_br(self) -> bool: ...


class IRBasicBlock:
    index: Final[int]
    name: Final[str]
    va: Final[Optional[int]]
    preds: Final[Tuple[str, ...]]
    succs: Final[Tuple[str, ...]]
    insts: Final[Tuple[IRInstruction, ...]]
    terminator: Final[Optional[IRInstruction]]


class IRTransactionOp:
    @staticmethod
    def replace_const(bb_index: int, inst_index: int, value: int, erase: bool = True) -> IRTransactionOp: ...
    @staticmethod
    def fold_icmp(bb_index: int, inst_index: int, value: bool) -> IRTransactionOp: ...
    @staticmethod
    def replace_symbol_addr(
        bb_index: int, inst_index: int, symbol_name: str, erase: bool = True
    ) -> IRTransactionOp: ...
    @staticmethod
    def fold_branch(bb_index: int, inst_index: int, take_true: bool) -> IRTransactionOp: ...
    @staticmethod
    def redirect_branch(bb_index: int, inst_index: int, old_succ: str, new_succ: str) -> IRTransactionOp: ...
    @staticmethod
    def replace_indirect_br(
        bb_index: int, inst_index: int, cases: Dict[int, str], default_block: str = ""
    ) -> IRTransactionOp: ...
    @staticmethod
    def prune_switch_default(
        bb_index: int, inst_index: int, fallback_case_val: Optional[int] = None
    ) -> IRTransactionOp: ...
    @staticmethod
    def erase_if_dead(bb_index: int, inst_index: int) -> IRTransactionOp: ...


class NativeSession:
    pass


class NativeConcolicReport:
    module: Final[LiftedModule]
    nodes_emitted: Final[int]
    unique_nodes: Final[int]
    unique_vstates: Final[int]
    external_calls: Final[int]
    vm_exits: Final[int]
    merge_widens: Final[int]
    fastfails: Final[int]
    split_cap_hits: Final[int]
    revisit_cap_hits: Final[int]
    max_nodes_hits: Final[int]
    vip_symbolized: Final[bool]
    first_vip_lost_va: Final[int]
    first_rsp_lost_va: Final[int]
    places: Final[Tuple[ConcolicPlace, ...]]
    edges: Final[Tuple[Tuple[int, int], ...]]
    unresolved_sites: Final[Tuple[ConcolicUnresolvedSite, ...]]
    jump_indirect_sites: Final[Tuple[JumpIndirectSiteInfo, ...]]
    ret_sites: Final[Tuple[ConcolicRetSite, ...]]
    unknown_apis: Final[Tuple[UnknownApiDiagnostic, ...]]
    resolved_indirect: Final[Dict[int, List[int]]]
    walk_profile: Final[ConcolicWalkProfile]
    dirty_blocks: Final[Tuple[str, ...]]
    session: Final[Optional[NativeSession]]


class IndirectSiteBlocker:
    site_id: Final[int]
    block_name: Final[str]
    insn_va: Final[int]
    xfer_kind: Final[str]
    target_ssa_name: Final[str]
    reason: Final[str]
    detail: Final[str]
    suggestion: Final[str]
    blocking_sources: Final[List[str]]
    blocking_vas: Final[List[int]]
    candidate_targets: Final[List[int]]
    cone_depth: Final[int]
    cone_nodes: Final[int]


class GlobalMemoryCluster:
    base_va: Final[int]
    end_va: Final[int]
    size_bytes: Final[int]
    region_name: Final[str]
    mutability: Final[str]
    classification: Final[str]
    load_count: Final[int]
    store_count: Final[int]
    atomic_count: Final[int]
    distinct_offsets: Final[int]
    has_dynamic_offset: Final[bool]
    escapes_to_call: Final[bool]
    written_before_read: Final[bool]
    restored_or_zeroed_on_exit: Final[bool]
    suggestion: Final[str]


class ResidualLoadExample:
    block_name: Final[str]
    ssa_name: Final[str]
    insn_va: Final[int]
    load_bits: Final[int]
    const_va: Final[Optional[int]]
    detail: Final[str]


class ResidualLoadGroup:
    reason: Final[str]
    count: Final[int]
    suggestion: Final[str]
    blockers: Final[List[str]]
    examples: Final[List[ResidualLoadExample]]


class ResidualLoadReport:
    total_target_loads: Final[int]
    groups: Final[List[ResidualLoadGroup]]


class WalkHotVa:
    va: Final[int]
    node_count: Final[int]
    total_revisits: Final[int]
    max_splits: Final[int]
    is_loop_header: Final[bool]


class WalkLoopHeaderInfo:
    va: Final[int]
    revisit_count: Final[int]
    widened_regs: Final[List[str]]
    widened_stack_slots: Final[int]


class WalkExternalCallSummary:
    target_va: Final[int]
    symbol_name: Final[str]
    call_count: Final[int]
    abi_known: Final[bool]
    preserves_const_overlay: Final[bool]


class ConcolicWalkProfile:
    budget_hit: Final[str]
    budget_hit_va: Final[int]
    total_live_nodes: Final[int]
    loop_header_count: Final[int]
    hot_vas: Final[Tuple[WalkHotVa, ...]]
    loop_headers: Final[Tuple[WalkLoopHeaderInfo, ...]]
    external_calls: Final[Tuple[WalkExternalCallSummary, ...]]


class PDataCalleeInfo:
    begin_va: Final[int]
    end_va: Final[int]
    size: Final[int]
    name: Final[str]
    section_name: Final[str]
    is_entry_function: Final[bool]
    has_direct_call_from_range: Final[bool]


class CallGraphEdge:
    from_va: Final[int]
    call_site_va: Final[int]
    to_va: Final[int]
    kind: Final[str]
    target_name: Final[str]
    target_section: Final[str]


class CallGraphNode:
    va: Final[int]
    end_va: Final[int]
    name: Final[str]
    section_name: Final[str]
    is_iat: Final[bool]
    is_vm_section: Final[bool]
    depth: Final[int]
    in_degree: Final[int]
    out_degree: Final[int]


class StaticCallGraph:
    root_va: Final[int]
    nodes: Final[Tuple[CallGraphNode, ...]]
    edges: Final[Tuple[CallGraphEdge, ...]]
    bottom_up_order: Final[List[int]]


class NativeIndirectResolveReport:
    cfg: Final[CFG]
    module: Final[LiftedModule]
    resolved_edges: Final[Dict[int, List[int]]]
    diagnostics: Final[Dict[int, Dict[str, Any]]]
    iterations: Final[int]


class OverlayMap:
    def __init__(self) -> None: ...
    def clone(self) -> OverlayMap: ...
    def add_region(self, va: int, data: bytes, mutability: int = 0, label: str = "") -> None: ...
    def mark_const(self, va: int, size: int, label: str = "const_mark") -> bool: ...
    def mark_mutable(self, va: int, size: int, label: str = "mutable_mark") -> bool: ...
    def mark_volatile(self, va: int, size: int, label: str = "volatile_mark") -> bool: ...
    def read(self, va: int, size: int) -> Optional[bytes]: ...
    def read_const_uint(self, va: int, width: int) -> Optional[int]: ...
    def is_constant(self, va: int, size: int = 1) -> bool: ...
    def find_bytes(
        self,
        pattern: bytes,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]: ...
    def find_pattern(
        self,
        pattern: str,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]: ...


class LiftedModule:
    @staticmethod
    def from_bitcode(bitcode: bytes, arch: str = "x86_64", entry_va: int = 0) -> LiftedModule: ...
    @staticmethod
    def from_ir(ir_text: str, arch: str = "x86_64", entry_va: int = 0) -> LiftedModule: ...
    @staticmethod
    def from_ir_like(orig: LiftedModule, ir_text: str) -> LiftedModule: ...
    def ir_string(self) -> str: ...
    def bitcode(self) -> bytes: ...
    def clone(self) -> LiftedModule: ...
    def link(self, other: LiftedModule, internalize: bool = False, always_inline: bool = False) -> None: ...
    def image_bounds(self) -> Tuple[int, int]: ...
    def external_call_targets(self) -> List[int]: ...
    def metrics(self) -> IRMetrics: ...
    def extern_symbols(self) -> Dict[str, int]: ...
    def verify(self) -> Tuple[bool, str]: ...
    def emit_coff(self, allow_preview: bool = False) -> bytes: ...
    def inspect_blocks(self, ir_version: Optional[int] = None) -> List[IRBasicBlock]: ...
    def fold_load_const(self, bb_index: int, inst_index: int, value: int) -> bool: ...
    def fold_table_load(
        self,
        bb_index: int,
        inst_index: int,
        base_va: int,
        lo: int,
        hi: int,
        overlay: OverlayMap,
        require_const: bool = False,
    ) -> bool: ...
    def replace_uses_with_const(
        self, bb_index: int, inst_index: int, value: int, erase_if_unused: bool = True
    ) -> bool: ...
    def erase_if_dead(self, bb_index: int, inst_index: int) -> bool: ...
    def replace_indirect_br(
        self, bb_index: int, inst_index: int, cases: Dict[int, str], default_block: str = ""
    ) -> bool: ...
    def redirect_branch(self, bb_index: int, inst_index: int, old_succ: str, new_succ: str) -> bool: ...
    def eval_boolean_cone(
        self, bb_index: int, inst_index: int, strict_01: bool = True, max_leaves: int = 14
    ) -> Optional[List[int]]: ...
    def dominates(self, bb_a: str, bb_b: str) -> bool: ...
    def fold_icmp(self, bb_index: int, inst_index: int, value: bool) -> bool: ...
    def apply_transaction(self, ops: Sequence[IRTransactionOp]) -> int: ...
    def replace_symbol_addr(
        self, bb_index: int, inst_index: int, symbol_name: str, erase_if_unused: bool = True
    ) -> bool: ...
    def fold_branch(self, bb_index: int, inst_index: int, take_true: bool) -> bool: ...
    def prune_switch_default(
        self, bb_index: int, inst_index: int, fallback_case_val: Optional[int] = None
    ) -> bool: ...
    def prune_covered_switches(self) -> int: ...
    def canonicalize_constant_calls(self, va_ranges: Optional[Sequence[Tuple[int, int]]] = None) -> int: ...
    def split_overlapping_allocas(self) -> int: ...
    def fold_overlay(self, overlay: OverlayMap, trust_const: bool = False) -> int: ...
    def fold_luts(
        self, overlay: Optional[OverlayMap] = None, max_combos: int = 65536, trust_const: bool = False
    ) -> int: ...
    def promote_stack(self) -> int: ...
    def cleanup_partial_regs(self) -> int: ...
    def find_dispatchers(self) -> List[DispatcherInfo]: ...
    def diagnose_indirect_sites(
        self, overlay: Optional[OverlayMap] = None, site_id: int = 0
    ) -> List[IndirectSiteBlocker]: ...
    def inspect_global_memory(
        self, overlay: Optional[OverlayMap] = None, cluster_gap_bytes: int = 64
    ) -> List[GlobalMemoryCluster]: ...
    def diagnose_residual_loads(
        self, overlay: Optional[OverlayMap] = None, max_examples: int = 8
    ) -> ResidualLoadReport: ...
    def specialize_paths(
        self,
        target_blocks: Optional[Sequence[str]] = None,
        state_phis: Optional[Sequence[str]] = None,
        max_hops: int = 24,
        max_iters: int = 64,
        overlay: Optional[OverlayMap] = None,
    ) -> int: ...
    def simplify_mba(self) -> int: ...
    def propagate_branch_conditions(self) -> int: ...
    def propagate_finite_sets(self) -> int: ...
    def fold_flag_compares(self) -> int: ...
    def localize_stack_frame(self) -> int: ...
    def compact_stack_frame(self) -> int: ...
    def simplify_mba_cobra(
        self,
        verify_smt: bool = True,
        max_vars: int = 16,
        min_ast_size: int = 3,
        total_timeout_ms: int = 0,
        max_exprs: int = 0,
    ) -> int: ...
    def fold_opaque_predicates(self, overlay: Optional[OverlayMap] = None, timeout_ms: int = 1000) -> int: ...
    def recover_branch_comparisons(self, overlay: Optional[OverlayMap] = None, timeout_ms: int = 1000) -> int: ...
    def enumerate_indirect_targets(
        self, overlay: Optional[OverlayMap] = None, max_targets: int = 32, timeout_ms: int = 1500
    ) -> List[Dict[str, Any]]: ...
    def resolve_indirect_branches(
        self, overlay: Optional[OverlayMap] = None, max_targets: int = 32, timeout_ms: int = 1500
    ) -> int: ...
    def promote_memory_arena(
        self,
        base_va: int,
        size: int,
        name: str = "karyo_arena",
        zero_init: bool = False,
        assume_isolated: bool = False,
        thread_private: bool = False,
    ) -> int: ...
    def cleanup_split_phis(self) -> int: ...
    def strip_dead_timing(self) -> int: ...
    def strip_site_bundles(self) -> int: ...
    def stub_open_sites_for_preview(self, zero_clobber_regs: bool = False) -> int: ...
    def extract_region(
        self,
        block_names: Sequence[str],
        entry_block: str = "",
        capture_live_outs: bool = True,
    ) -> LiftedModule: ...
    def prove_loop_invariants(
        self,
        pipeline: str = "",
        overlay: Optional[OverlayMap] = None,
        max_loop_blocks: int = 16,
        max_iters: int = 8,
    ) -> int: ...
    def run_passes(self, pipeline: str, overlay: Optional[OverlayMap] = None) -> IRMetrics: ...


class Project:
    arch: Final[str]
    image_base: Final[int]
    entry_point: Final[int]
    security_cookie_va: Final[Optional[int]]
    path: Final[str]
    sha256: Final[str]
    workspace_dir: Final[str]
    sections: Final[List[Dict[str, Any]]]
    imports: Final[List[Dict[str, Any]]]
    exports: Final[List[Dict[str, Any]]]
    pdata_entries: Final[List[PDataEntry]]
    functions: Final[List[Dict[str, Any]]]
    current_branch: Final[str]
    head_commit: Final[str]
    branches: Final[List[str]]
    @staticmethod
    def create(binary_path: str, workspace_dir: str, discover_functions: bool = True) -> Project: ...
    @staticmethod
    def open(workspace_dir: str) -> Project: ...
    @staticmethod
    def from_raw_code(
        arch: str, image_base: int, code_va: int, code: bytes, workspace_dir: str
    ) -> Project: ...
    def add_function(self, va: int, name: str = "", size_hint: int = 0) -> Dict[str, Any]: ...
    def triage(self, limit: int = 20) -> List[TriageEntry]: ...
    def base_overlay(self) -> OverlayMap: ...
    def disasm(self, va: int, max_insns: int = 64, overlay: Optional[OverlayMap] = None) -> List[Dict[str, Any]]: ...
    def show_disassembly(
        self,
        va: int,
        max_insns: int = 64,
        cfg_mode: bool = False,
        show_bytes: bool = True,
        overlay: Optional[OverlayMap] = None,
    ) -> str: ...
    def build_cfg(
        self,
        va: int,
        overlay: Optional[OverlayMap] = None,
        extra_edges: Optional[Dict[int, List[int]]] = None,
        max_blocks: int = 4096,
    ) -> CFG: ...
    def lift_function(
        self,
        va: int,
        overlay: Optional[OverlayMap] = None,
        eliminate_dead_flags: bool = True,
        promote_registers: bool = True,
        fold_overlay: bool = True,
        raw_state_abi: bool = False,
        opt_pipeline: str = ...,
        extra_edges: Optional[Dict[int, List[int]]] = None,
        max_blocks: int = 4096,
    ) -> LiftedModule: ...
    def resolve_indirect_jumps(
        self,
        va: int,
        overlay: Optional[OverlayMap] = None,
        opt_pipeline: str = ...,
        max_iters: int = 4,
        max_targets: int = 32,
    ) -> NativeIndirectResolveReport: ...
    def emulate_function(
        self,
        va: int,
        overlay: Optional[OverlayMap] = None,
        regs: Optional[Dict[str, int]] = None,
        stop_va: Optional[int] = None,
        max_insns: int = 100000,
        snapshot_ranges: Optional[Sequence[Tuple[int, int]]] = None,
        record_trace: bool = True,
        stack_args: Optional[Sequence[int]] = None,
        stub_iat: bool = False,
        map_teb_peb: bool = True,
        stack_base_override: Optional[int] = None,
        watch_write_ranges: Optional[Sequence[Tuple[int, int]]] = None,
        max_write_events: int = 4096,
        stop_after_indirect_jumps: int = 0,
        break_on_pcs: Optional[Sequence[int]] = None,
        watch_pcs: Optional[Sequence[int]] = None,
        max_bp_hits: int = 256,
        capture_write_regs: bool = False,
        input_case: Any = None,
        cpuid: Optional[Dict[Union[int, Tuple[int, int]], Sequence[int]]] = None,
        protect_ranges: Optional[Sequence[Tuple[int, int, str]]] = None,
        watch_read_ranges: Optional[Sequence[Tuple[int, int]]] = None,
        max_read_events: int = 4096,
        capture_read_regs: bool = False,
    ) -> EmulationResult: ...
    def explore_concolic(
        self, config: Any, overlay: Optional[OverlayMap] = None
    ) -> NativeConcolicReport: ...
    def resume_concolic(
        self,
        session: NativeSession,
        config: Any = None,
        resume_module: Optional[LiftedModule] = None,
        site_targets: Optional[Dict[Any, Sequence[int]]] = None,
        prune_dead_sites: Optional[Iterable[int]] = None,
        overlay: Optional[OverlayMap] = None,
        probe_resume_ir_state: bool = True,
    ) -> NativeConcolicReport: ...
    def iat_callee_effects(
        self,
        arities: Optional[Dict[str, int]] = None,
        scan_thunk_ranges: Optional[Sequence[Tuple[int, int]]] = None,
        scan_thunks: bool = True,
        overlay: Optional[OverlayMap] = None,
    ) -> Dict[int, CallEffect]: ...
    def explore_concolic_batch(
        self, configs: Sequence[Any], overlay: Optional[OverlayMap] = None
    ) -> List[NativeConcolicReport]: ...
    def pdata_callees_in_range(
        self,
        entry_va: int,
        ranges: Sequence[Tuple[int, int]],
        overlay: Optional[OverlayMap] = None,
    ) -> List[PDataCalleeInfo]: ...
    def external_ranges_from_pdata(
        self, entry_va: int, ranges: Sequence[Tuple[int, int]]
    ) -> List[Tuple[int, int]]: ...
    def call_graph(
        self,
        root_va: int,
        max_depth: int = 6,
        max_nodes: int = 256,
        overlay: Optional[OverlayMap] = None,
    ) -> StaticCallGraph: ...
    def differential_test_patched(
        self, va: int, patched_path: str, num_vectors: int = 24
    ) -> DifferentialTestResult: ...
    def verify_by_emulation(
        self,
        va: int,
        cases: Optional[Sequence[Any]] = None,
        candidate_module: Optional[LiftedModule] = None,
        patched_path: str = "",
        use_raw_state_shim: bool = False,
        stub_iat: bool = True,
        max_insns: int = 100000,
        overlay: Optional[OverlayMap] = None,
        cpuid: Optional[Dict[Union[int, Tuple[int, int]], Sequence[int]]] = None,
    ) -> DifferentialTestResult: ...
    def patch_binary(
        self,
        output_path: str,
        function_vas: Sequence[int],
        use_raw_state_shim: bool = False,
        wipe_ranges: Optional[Sequence[Tuple[int, int]]] = None,
        extra_symbols: Optional[Dict[str, int]] = None,
        add_imports: Optional[Dict[str, Sequence[str]]] = None,
        raw_patches: Optional[Sequence[Tuple[int, bytes]]] = None,
        import_rewrites: Optional[Dict[int, str]] = None,
    ) -> PatchReport: ...
    def history(self, limit: int = 50) -> List[Dict[str, Any]]: ...
    def begin_experiment(self, name: str) -> str: ...
    def commit_experiment(self, message: str = "", metrics_json: str = "{}") -> str: ...
    def rollback_experiment(self) -> None: ...
    def checkout(self, ref: str) -> None: ...
    def save_ir(self, va: int, module: LiftedModule) -> None: ...
    def load_ir(self, va: int, ref: str = "") -> Optional[LiftedModule]: ...
    def save_overlay(self, va: int, overlay: OverlayMap) -> None: ...
    def load_overlay(self, va: int, ref: str = "") -> Optional[OverlayMap]: ...
    def diff_function(self, va: int, from_ref: str = "HEAD", to_ref: str = "") -> ExperimentDiff: ...


def cobra_simplify_expr(
    expr: str,
    bitwidth: int = 64,
    verify_smt: bool = True,
    max_vars: int = 16,
    smt_timeout_ms: int = 1500,
) -> CoBRAResult: ...


def smt_verify_equiv(
    mod_a: LiftedModule,
    mod_b: LiftedModule,
    overlay: Optional[OverlayMap] = None,
    fuzz_rounds: int = 64,
    timeout_ms: int = 5000,
    max_loop_iters: int = 4,
) -> EquivProof: ...


def lookup_win32_api(name: str) -> Optional[Win32ApiSig]: ...
def win32_abi_db_size() -> int: ...
def classify_win32_api_abi(arch: str, name: str) -> str: ...
def is_call_effect_abi_resolved(arch: str, effect: CallEffect) -> bool: ...
def load_pass_plugin(path: str) -> PassPluginInfo: ...
def loaded_pass_plugins() -> List[PassPluginInfo]: ...
