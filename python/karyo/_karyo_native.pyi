"""Karyo C++20 native reverse engineering & deobfuscation core"""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Dict, Final, Iterable, List, Optional, Sequence, Tuple, Union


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


class BreakpointHitSpec:
    pc: int
    stop_on_hit: int
    def __init__(self, pc: int = 0, stop_on_hit: int = 1) -> None: ...


class PcHookContext:
    arch: Final[str]
    pc: Final[int]
    hit_count: Final[int]
    step: Final[int]
    def read_reg(self, name: str) -> int: ...
    def write_reg(self, name: str, value: int) -> None: ...
    def read_mem(self, va: int, size: int) -> bytes: ...
    def write_mem(self, va: int, data: bytes) -> None: ...
    def set_pc(self, next_pc: int) -> None: ...
    def stop(self) -> None: ...
    def return_from_call(
        self, ret_val: Optional[int] = None, pop_bytes: int = 0
    ) -> None: ...


class PcHookSpec:
    pc: int
    fast_return: bool
    ret_value: Optional[int]
    pop_bytes: int
    allow_tainted_inputs: bool
    def __init__(self) -> None: ...
    @staticmethod
    def from_callback(
        pc: int,
        callback: Callable[[PcHookContext], None],
        allow_tainted_inputs: bool = False,
    ) -> PcHookSpec: ...
    @staticmethod
    def return_const(
        pc: int,
        ret_value: Optional[int] = None,
        pop_bytes: int = 0,
        allow_tainted_inputs: bool = False,
    ) -> PcHookSpec: ...


class Win32EnvConfig:
    command_line: str
    module_name: str
    stdin_bytes: bytes
    env_vars: Dict[str, str]
    virtual_files: Dict[str, bytes]
    enable_seh_veh: bool
    max_exceptions: int
    record_api_calls: bool
    max_api_calls: int
    tick_base: int
    process_id: int
    thread_id: int
    allow_dynamic_virtual_alloc: bool
    max_dynamic_alloc_bytes: int
    def __init__(
        self,
        command_line: str = "target.exe",
        module_name: str = "target.exe",
        stdin_bytes: Optional[bytes] = None,
        env_vars: Optional[Dict[str, str]] = None,
        virtual_files: Optional[Dict[str, bytes]] = None,
        enable_seh_veh: bool = True,
        max_exceptions: int = 64,
        record_api_calls: bool = True,
        max_api_calls: int = 16384,
        tick_base: int = 100000,
        process_id: int = 0x1004,
        thread_id: int = 0x1008,
        allow_dynamic_virtual_alloc: bool = True,
        max_dynamic_alloc_bytes: int = 67108864,
    ) -> None: ...


class Win32CallEvent:
    step: Final[int]
    call_site_va: Final[int]
    api_va: Final[int]
    dll: Final[str]
    name: Final[str]
    args: Final[List[int]]
    ret_val: Final[int]
    handled: Final[bool]


class Win32ExceptionEvent:
    step: Final[int]
    code: Final[int]
    exception_address: Final[int]
    fault_address: Final[int]
    access_type: Final[int]
    handler_va: Final[int]
    handled: Final[bool]
    kind: Final[str]


class Win32DynamicRegion:
    va: Final[int]
    size: Final[int]
    perm: Final[str]
    is_guard: Final[bool]


class EmulationOptions:
    initial_regs: Dict[str, int]
    stack_args: List[int]
    stop_va: Optional[int]
    max_insns: int
    record_trace: bool
    count_insns: bool
    fast_forward: bool
    stub_iat: bool
    snapshot_ranges: List[Tuple[int, int]]
    map_teb_peb: bool
    stack_base_override: Optional[int]
    stack_size: int
    watch_write_ranges: List[Tuple[int, int]]
    max_write_events: int
    watch_read_ranges: List[Tuple[int, int]]
    max_read_events: int
    stop_after_indirect_jumps: int
    break_on_pcs: List[int]
    break_on_pc_hits: List[BreakpointHitSpec]
    watch_pcs: List[int]
    max_bp_hits: int
    capture_write_regs: bool
    capture_read_regs: bool
    cpuid: Dict[Union[int, Tuple[int, int]], Tuple[int, int, int, int]]
    protect_ranges: List[Tuple[int, int, str]]
    pc_hooks: Any
    win32_env: Optional[Union[bool, Win32EnvConfig]]
    def __init__(self) -> None: ...


class EmulationResult:
    halted_cleanly: Final[bool]
    hit_insn_limit: Final[bool]
    halted_at_noreturn: Final[bool]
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
    api_calls: Final[List[Win32CallEvent]]
    exceptions: Final[List[Win32ExceptionEvent]]
    dynamic_regions: Final[List[Win32DynamicRegion]]
    stdout_bytes: Final[bytes]
    stderr_bytes: Final[bytes]
    exit_code: Final[Optional[int]]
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


class FuncAbi:
    calling_conv: str
    params: List[str]
    ret: Optional[str]
    def __init__(
        self,
        calling_conv: str = "auto",
        params: Sequence[str] = (),
        ret: Optional[str] = None,
    ) -> None: ...
    def __eq__(self, other: object) -> bool: ...
    def to_dict(self) -> Dict[str, Any]: ...


class CallEffect:
    symbol_name: str
    arity: int
    stdcall_pop_bytes: int
    calling_conv: str
    param_kinds: List[str]
    ret_kind: Optional[str]
    is_noreturn: bool
    is_variadic: bool
    clobber_writable_image: bool
    clobber_constant_memory: bool
    clobber_ranges: List[Tuple[int, int]]
    preserved_regs: List[str]
    volatile_clobber_policy: Optional[str]
    def __init__(
        self,
        symbol_name: str,
        arity: int = 4,
        stdcall_pop_bytes: int = 0,
        calling_conv: str = "auto",
        param_kinds: Sequence[str] = (),
        ret_kind: Optional[str] = None,
        is_noreturn: bool = False,
        clobber_writable_image: bool = False,
        clobber_ranges: Sequence[Tuple[int, int]] = (),
        preserved_regs: Sequence[str] = (),
        is_variadic: bool = False,
        clobber_constant_memory: bool = False,
        volatile_clobber_policy: Optional[str] = None,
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
    dominant_key_dim: Final[str]
    distinct_vpc: Final[int]
    out_of_image_vpc_nodes: Final[int]
    zero_vpc_nodes: Final[int]
    key_dim_counts: Final[Dict[str, int]]
    sample_vpcs: Final[Tuple[int, ...]]


class WalkLoopHeaderInfo:
    va: Final[int]
    revisit_count: Final[int]
    widened_regs: Final[List[str]]
    widened_stack_slots: Final[int]
    candidate_vips: Final[List[str]]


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


class FunctionSummary:
    entry_va: Final[int]
    analyzed: Final[bool]
    complete: Final[bool]
    is_noreturn: Final[bool]
    writes_global_memory: Final[bool]
    is_chkstk_probe: Final[bool]
    stdcall_pop_bytes: Final[int]
    has_consistent_ret_pop: Final[bool]
    observed_ret_pop: Final[Optional[int]]
    end_va: Final[int]
    thunk_target: Final[Optional[int]]
    x64_max_stack_args: Final[Optional[int]]
    regs_written: Final[List[str]]
    regs_preserved: Final[List[str]]
    abi_input_regs: Final[List[str]]
    non_abi_input_regs: Final[List[str]]
    inferred_calling_conv: Final[str]
    def to_call_effect(
        self,
        symbol_name: str = "",
        volatile_clobber_policy: str = "opaque",
        allow_observed_pop: bool = False,
    ) -> Optional[CallEffect]: ...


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
    def emit_coff(
        self, allow_preview: bool = False, embed_const_overlay: Optional[OverlayMap] = None
    ) -> bytes: ...
    is_trace_slice: Final[bool]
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
        localize_arena_ints: bool = False,
    ) -> int: ...
    def promote_symbolic_stack_window(
        self,
        max_window_bytes: int = 4096,
        min_accesses: int = 2,
        assume_disjoint_bases: bool = False,
    ) -> int: ...
    def cleanup_split_phis(self) -> int: ...
    def strip_dead_timing(self) -> int: ...
    def strip_site_bundles(self) -> int: ...
    def set_param_range(self, arg_index: int, lo: int, hi: int) -> None: ...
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


class TraceEventKind(Enum):
    Step = ...
    PcHit = ...
    Shift = ...
    Mul = ...
    MemRead = ...
    MemWrite = ...
    Branch = ...
    IndirectJump = ...


def trace_event_bit(kind: TraceEventKind) -> int: ...


class InjectKind(Enum):
    Reg = ...
    Mem = ...


class CaptureKind(Enum):
    Reg = ...
    Mem = ...
    RegAtPc = ...
    MemAtPc = ...


class BranchPolicy(Enum):
    FreezeConcrete = ...
    AssertGuard = ...
    WarnAndFreeze = ...
    StopOnSymBranch = ...


class MemoryTaintPolicy(Enum):
    ConcreteAddrOnly = ...
    TrackByteRange = ...


class TraceEvent:
    kind: Final[TraceEventKind]
    step: Final[int]
    pc: Final[int]
    addr: Final[int]
    val: Final[int]
    aux: Final[int]
    width_bytes: Final[int]
    is_tainted: Final[bool]
    branch_taken: Final[bool]
    def __init__(self) -> None: ...


class TraceObserverSpec:
    event_mask: int
    watch_pcs: List[int]
    def __init__(self) -> None: ...


class ShiftSample:
    step: Final[int]
    pc: Final[int]
    amount: Final[int]
    is_right: Final[bool]
    is_signed: Final[bool]
    src: Final[int]
    width_bytes: Final[int]


class MulCluster:
    start_step: Final[int]
    end_step: Final[int]
    mul_count: Final[int]
    first_pc: Final[int]


class MemAccessSummary:
    min_addr: Final[int]
    max_addr: Final[int]
    reads: Final[int]
    writes: Final[int]


class TraceObservationReport:
    steps_executed: Final[int]
    unique_pcs: Final[int]
    final_pc: Final[int]
    stop_reason: Final[str]
    error: Final[str]
    final_regs: Final[Dict[str, int]]
    shifts: Final[List[ShiftSample]]
    mul_clusters: Final[List[MulCluster]]
    pc_hit_counts: Final[Dict[int, int]]
    mem_summary: Final[MemAccessSummary]
    custom_events: Final[List[TraceEvent]]


class InjectSpec:
    name: str
    kind: InjectKind
    reg_name: str
    addr: int
    bit_width: int
    concrete_value: int
    override_snapshot: bool
    at_step: int
    at_pc: Optional[int]
    at_pc_hit: int
    xor_delta: bool
    def __init__(
        self,
        name: str = "",
        kind: InjectKind = ...,
        reg_name: str = "",
        addr: int = 0,
        bit_width: int = 64,
        concrete_value: Optional[int] = None,
        override_snapshot: bool = False,
    ) -> None: ...
    @staticmethod
    def reg(
        name: str, reg_name: str, bit_width: int = 64, concrete_value: Optional[int] = None
    ) -> InjectSpec: ...
    @staticmethod
    def mem(
        name: str, addr: int, bit_width: int = 64, concrete_value: Optional[int] = None
    ) -> InjectSpec: ...


class CaptureSpec:
    name: str
    kind: CaptureKind
    reg_name: str
    addr: int
    bit_width: int
    at_pc: int
    at_pc_hit: int
    min_step: int
    def __init__(
        self,
        name: str = "",
        kind: CaptureKind = ...,
        reg_name: str = "",
        addr: int = 0,
        bit_width: int = 64,
    ) -> None: ...
    @staticmethod
    def reg(name: str, reg_name: str, bit_width: int = 64) -> CaptureSpec: ...
    @staticmethod
    def mem(name: str, addr: int, bit_width: int = 64) -> CaptureSpec: ...


class TraceStopSpec:
    max_steps: int
    stop_pcs: List[int]
    stop_pc_hit: int
    stop_on_write_addr: Optional[int]
    stop_on_write_hit: int
    def __init__(
        self,
        max_steps: int = 5000000,
        stop_pcs: Sequence[int] = (),
        stop_pc_hit: int = 1,
        stop_on_write_addr: Optional[int] = None,
        stop_on_write_hit: int = 1,
    ) -> None: ...


class TraceLiftOptions:
    injects: List[InjectSpec]
    captures: List[CaptureSpec]
    stop: TraceStopSpec
    branch_policy: BranchPolicy
    mem_policy: MemoryTaintPolicy
    optimize_ir: bool
    function_name: str
    collect_builtin_observers: bool
    observer: TraceObserverSpec
    max_tainted_ops: int
    pc_hooks: Any
    def __init__(self) -> None: ...


class TaintedBranchSite:
    step: Final[int]
    pc: Final[int]
    concrete_taken: Final[bool]
    reason: Final[str]


class TraceLiftStats:
    steps_executed: Final[int]
    unique_pcs: Final[int]
    cold_lifts: Final[int]
    pcode_ops_executed: Final[int]
    tainted_ops_emitted: Final[int]
    tainted_branches: Final[int]
    tainted_mem_addrs: Final[int]
    inject_hits: Final[int]
    lift_ms: Final[float]
    step_ms: Final[float]
    opt_ms: Final[float]


class TraceLiftResult:
    ok: Final[bool]
    error: Final[str]
    stop_reason: Final[str]
    final_pc: Final[int]
    module: Final[Optional[LiftedModule]]
    concrete_outputs: Final[Dict[str, int]]
    tainted_branches: Final[Tuple[TaintedBranchSite, ...]]
    stats: Final[TraceLiftStats]
    observations: Final[TraceObservationReport]


class TtdMemEvent:
    step: Final[int]
    pc: Final[int]
    addr: Final[int]
    size: Final[int]
    old_value: Final[int]
    new_value: Final[int]
    is_write: Final[bool]
    from_host_hook: Final[bool]
    regs: Final[Dict[str, int]]


class TtdPcEvent:
    step: Final[int]
    pc: Final[int]
    regs: Final[Dict[str, int]]


class TtdStateSnapshot:
    arch: Final[str]
    step: Final[int]
    entry_pc: Final[int]
    regs: Final[Dict[str, int]]
    memory: Final[OverlayMap]
    cpuid: Final[Dict[Any, Any]]
    bp_hits: Final[Tuple[BreakpointHit, ...]]


class TtdReplayHookSummary:
    step: Final[int]
    pc: Final[int]
    next_pc: Final[int]
    step_advance: Final[int]
    is_exception: Final[bool]
    is_redirect: Final[bool]
    is_nondet_insn: Final[bool]
    label: Final[str]
    reg_writes: Final[Dict[str, int]]
    mem_writes: Final[List[Tuple[int, bytes]]]


class TtdForkOptions:
    reg_overrides: Dict[str, int]
    mem_overrides: Dict[int, bytes]
    stop_va: Optional[int]
    max_insns: Optional[int]
    checkpoint_interval: Optional[int]
    pc_hooks: Any
    replace_pc_hooks: bool
    win32_env: Optional[Union[bool, Win32EnvConfig]]
    def __init__(self) -> None: ...


class TtdRecordOptions:
    emu: EmulationOptions
    checkpoint_interval: int
    max_memory_mb: int
    concrete_tsc_base: int
    concrete_tsc_stride: int
    rdrand_seed: int
    compress_checkpoints: bool
    index_reads: bool
    def __init__(self) -> None: ...


class TraceSnapshot:
    arch: str
    entry_pc: int
    regs: Dict[str, int]
    memory: OverlayMap
    tags: Dict[str, int]
    cpuid: Dict[Any, Any]
    bp_hits: Final[Tuple[BreakpointHit, ...]]
    def __init__(self) -> None: ...
    def clone(self) -> TraceSnapshot: ...
    @staticmethod
    def from_emulation(
        project: Project, emu: EmulationResult, base_overlay: Optional[OverlayMap] = None
    ) -> TraceSnapshot: ...
    @staticmethod
    def from_ttd(ttd_snap: TtdStateSnapshot) -> TraceSnapshot: ...


class TtdSession:
    arch: Final[str]
    entry_pc: Final[int]
    final_pc: Final[int]
    total_steps: Final[int]
    current_step: Final[int]
    checkpoint_count: Final[int]
    checkpoint_bytes: Final[int]
    halted_cleanly: Final[bool]
    hit_insn_limit: Final[bool]
    halted_at_noreturn: Final[bool]
    stop_reason: Final[str]
    error: Final[str]
    exit_code: Final[Optional[int]]
    stdout_bytes: Final[bytes]
    stderr_bytes: Final[bytes]
    api_calls: Final[List[Win32CallEvent]]
    exceptions: Final[List[Win32ExceptionEvent]]
    bp_hits: Final[List[BreakpointHit]]
    def seek(self, step: int) -> bool: ...
    def step_forward(self, n: int = 1) -> bool: ...
    def step_back(self, n: int = 1) -> bool: ...
    def regs(self) -> Dict[str, int]: ...
    def regs_at(self, step: int) -> Dict[str, int]: ...
    def read_mem(self, va: int, size: int, step: Optional[int] = None) -> Optional[bytes]: ...
    def state_snapshot_at(self, step: Optional[int] = None) -> TtdStateSnapshot: ...
    def snapshot_at(self, step: Optional[int] = None) -> TraceSnapshot: ...
    def find_bytes(
        self,
        pattern: bytes,
        step: Optional[int] = None,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]: ...
    def find_pattern(
        self,
        pattern: str,
        step: Optional[int] = None,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]: ...
    def write_history(
        self,
        va: int,
        size: int = 1,
        start_step: int = 0,
        end_step: Optional[int] = None,
        limit: int = 1024,
        capture_regs: bool = False,
    ) -> List[TtdMemEvent]: ...
    def last_write(
        self,
        va: int,
        size: int = 1,
        before_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdMemEvent]: ...
    def next_write(
        self,
        va: int,
        size: int = 1,
        after_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdMemEvent]: ...
    def read_history(
        self,
        va: int,
        size: int = 1,
        start_step: int = 0,
        end_step: Optional[int] = None,
        limit: int = 1024,
        capture_regs: bool = False,
    ) -> List[TtdMemEvent]: ...
    def last_read(
        self,
        va: int,
        size: int = 1,
        before_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdMemEvent]: ...
    def next_read(
        self,
        va: int,
        size: int = 1,
        after_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdMemEvent]: ...
    def pc_hits(
        self,
        pc: int,
        start_step: int = 0,
        end_step: Optional[int] = None,
        limit: int = 1024,
        capture_regs: bool = False,
    ) -> List[TtdPcEvent]: ...
    def prev_hit(
        self,
        pc: int,
        before_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdPcEvent]: ...
    def next_hit(
        self,
        pc: int,
        after_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdPcEvent]: ...
    def calls(
        self,
        api_name: str = "",
        start_step: int = 0,
        end_step: Optional[int] = None,
    ) -> List[Win32CallEvent]: ...
    def replay_events_in_range(
        self, start_step: int, end_step: int
    ) -> List[TtdReplayHookSummary]: ...
    def fork_at(
        self,
        step: Optional[int] = None,
        regs: Optional[Dict[str, int]] = None,
        mem: Optional[Dict[int, bytes]] = None,
        stop_va: Optional[int] = None,
        max_insns: Optional[int] = None,
        checkpoint_interval: Optional[int] = None,
        pc_hooks: Any = None,
        win32_env: Optional[Union[bool, Win32EnvConfig]] = None,
    ) -> TtdSession: ...


class PCodeTraceCache:
    arch: Final[str]
    def __init__(self, arch: str = "x86_64") -> None: ...
    def clear(self) -> None: ...
    def cached_blocks(self) -> int: ...
    def cached_insns(self) -> int: ...


class TraceSliceEvalResult:
    ok: Final[bool]
    trapped: Final[bool]
    error: Final[str]
    outputs: Final[List[int]]


class TraceVerifyResult:
    passed: Final[bool]
    cases_tested: Final[int]
    failing_case: Final[int]
    reason: Final[str]
    expected: Final[Dict[str, int]]
    actual: Final[Dict[str, int]]


def eval_trace_slice(module: LiftedModule, args: Sequence[int]) -> TraceSliceEvalResult: ...
def verify_trace_slice_against_oracle(
    module: LiftedModule,
    oracle: ConcreteForkOracle,
    cases: Sequence[Sequence[InjectSpec]],
    captures: Sequence[CaptureSpec],
    stop: TraceStopSpec,
    ir_args_per_case: Sequence[Sequence[int]],
) -> TraceVerifyResult: ...


class ConcreteForkOracle:
    entry_pc: Final[int]
    def __init__(
        self,
        arch: str,
        base_snapshot: TraceSnapshot,
        cache: Optional[PCodeTraceCache] = None,
        pc_hooks: Any = None,
    ) -> None: ...
    def advance_to(self, stop: TraceStopSpec) -> TraceLiftStats: ...
    def snapshot(self) -> TraceSnapshot: ...
    def eval(
        self,
        overrides: Sequence[InjectSpec],
        captures: Sequence[CaptureSpec],
        stop: TraceStopSpec = ...,
    ) -> Dict[str, int]: ...
    def eval_with_stats(
        self,
        overrides: Sequence[InjectSpec],
        captures: Sequence[CaptureSpec],
        stop: TraceStopSpec = ...,
    ) -> Tuple[Dict[str, int], TraceLiftStats]: ...
    def eval_batch(
        self,
        cases: Sequence[Sequence[InjectSpec]],
        captures: Sequence[CaptureSpec],
        stop: TraceStopSpec = ...,
    ) -> List[Dict[str, int]]: ...
    def cache(self) -> PCodeTraceCache: ...


class TraceLifter:
    def __init__(
        self, arch: str, shared_cache: Optional[PCodeTraceCache] = None
    ) -> None: ...
    def observe(
        self,
        snapshot: TraceSnapshot,
        stop: TraceStopSpec = ...,
        observer: Optional[TraceObserverSpec] = None,
        collect_builtins: bool = True,
        on_event: Optional[Callable[[TraceEvent], None]] = None,
        perturbations: Sequence[InjectSpec] = (),
        pc_hooks: Any = None,
    ) -> TraceObservationReport: ...
    def lift_trace(
        self,
        snapshot: TraceSnapshot,
        options: TraceLiftOptions,
        on_event: Optional[Callable[[TraceEvent], None]] = None,
    ) -> TraceLiftResult: ...
    def cache(self) -> PCodeTraceCache: ...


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
        abi: Optional[FuncAbi] = None,
        stack_param: bool = False,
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
        fast_forward: bool = False,
        break_on_pc_hits: Optional[Sequence[Any]] = None,
        stack_size: Optional[int] = None,
        pc_hooks: Any = None,
        win32_env: Optional[Union[bool, Win32EnvConfig]] = None,
    ) -> EmulationResult: ...
    def record_ttd(
        self,
        va: int,
        overlay: Optional[OverlayMap] = None,
        regs: Optional[Dict[str, int]] = None,
        stop_va: Optional[int] = None,
        max_insns: int = 2000000,
        stack_args: Optional[Sequence[int]] = None,
        stub_iat: bool = False,
        map_teb_peb: bool = True,
        stack_base_override: Optional[int] = None,
        stack_size: Optional[int] = None,
        break_on_pcs: Optional[Sequence[int]] = None,
        break_on_pc_hits: Optional[Sequence[Any]] = None,
        watch_pcs: Optional[Sequence[int]] = None,
        max_bp_hits: int = 256,
        input_case: Any = None,
        cpuid: Optional[Dict[Union[int, Tuple[int, int]], Sequence[int]]] = None,
        protect_ranges: Optional[Sequence[Tuple[int, int, str]]] = None,
        pc_hooks: Any = None,
        win32_env: Optional[Union[bool, Win32EnvConfig]] = None,
        checkpoint_interval: int = 50000,
        max_memory_mb: int = 512,
        concrete_tsc_base: int = 16777216,
        concrete_tsc_stride: int = 100,
        rdrand_seed: int = 0x517CC1B727220A95,
        compress_checkpoints: bool = True,
        index_reads: bool = False,
    ) -> TtdSession: ...
    def capture_trace_snapshot(
        self,
        va: int,
        overlay: Optional[OverlayMap] = None,
        regs: Optional[Dict[str, int]] = None,
        stop_va: Optional[int] = None,
        max_insns: int = 100000,
        snapshot_ranges: Optional[Sequence[Tuple[int, int]]] = None,
        stack_args: Optional[Sequence[int]] = None,
        stub_iat: bool = False,
        map_teb_peb: bool = True,
        stack_base_override: Optional[int] = None,
        break_on_pcs: Optional[Sequence[int]] = None,
        break_on_pc_hits: Optional[Sequence[Any]] = None,
        watch_pcs: Optional[Sequence[int]] = None,
        max_bp_hits: int = 256,
        input_case: Any = None,
        cpuid: Optional[Dict[Union[int, Tuple[int, int]], Sequence[int]]] = None,
        protect_ranges: Optional[Sequence[Tuple[int, int, str]]] = None,
        options: Optional[EmulationOptions] = None,
        stack_size: Optional[int] = None,
        pc_hooks: Any = None,
        win32_env: Optional[Union[bool, Win32EnvConfig]] = None,
    ) -> TraceSnapshot: ...
    def trace_observe(
        self,
        snapshot: TraceSnapshot,
        stop: TraceStopSpec = ...,
        observer: Optional[TraceObserverSpec] = None,
        collect_builtins: bool = True,
        on_event: Optional[Callable[[TraceEvent], None]] = None,
        perturbations: Sequence[InjectSpec] = (),
        pc_hooks: Any = None,
    ) -> TraceObservationReport: ...
    def lift_trace(
        self,
        snapshot: TraceSnapshot,
        options: TraceLiftOptions,
        on_event: Optional[Callable[[TraceEvent], None]] = None,
    ) -> TraceLiftResult: ...
    def create_concrete_oracle(
        self, snapshot: TraceSnapshot, pc_hooks: Any = None
    ) -> ConcreteForkOracle: ...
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
    def summarize_function(
        self,
        va: int,
        max_blocks: int = 64,
        overlay: Optional[OverlayMap] = None,
    ) -> FunctionSummary: ...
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
