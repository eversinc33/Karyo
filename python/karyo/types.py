"""Typed data models for Karyo CFG, IR, emulation, concolic, patching, and CoBRA APIs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from .ir import LiftedIR
    from .overlay import OverlayMap
    from .project import Project

from ._native_loader import _native


@dataclass(frozen=True)
class DispatcherInfo:
    block_name: str
    pred_count: int
    succ_count: int
    resolvable_preds: int
    has_switch: bool
    state_phis: List[str]


@dataclass(frozen=True)
class TriageEntry:
    va: int
    name: str
    block_count: int
    insn_count: int
    edge_count: int
    cyclomatic_complexity: int
    indirect_branch_count: int
    bitwise_op_count: int
    bitwise_ratio: float
    obfuscation_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "va": hex(self.va),
            "name": self.name,
            "blocks": self.block_count,
            "insns": self.insn_count,
            "edges": self.edge_count,
            "cyclomatic_complexity": self.cyclomatic_complexity,
            "indirect_branches": self.indirect_branch_count,
            "bitwise_ratio": round(self.bitwise_ratio, 3),
            "obfuscation_score": round(self.obfuscation_score, 2),
        }


@dataclass(frozen=True)
class IRMetrics:
    block_count: int
    insn_count: int
    alloca_count: int
    load_count: int
    store_count: int
    intrinsic_count: int
    indirect_br_count: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "block_count": self.block_count,
            "insn_count": self.insn_count,
            "alloca_count": self.alloca_count,
            "load_count": self.load_count,
            "store_count": self.store_count,
            "intrinsic_count": self.intrinsic_count,
            "indirect_br_count": self.indirect_br_count,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, int]) -> "IRMetrics":
        return cls(**d)


@dataclass
class InputCase:
    """Concrete input test vector for `fn.verify_by_emulation(...)`.

    - `args`: Scalars (`int`) or buffer payloads (`bytes`/`bytearray`/`str`). Byte/string
      buffers are automatically allocated in scratch memory (`0x60000000+`) and bound to
      ABI parameter slots (`rcx, rdx, r8, r9, [rsp+0x28]...` on x64; `[esp+4]...` on x86).
    - `regs`: Explicit register overrides (`{"ecx": ...}`).
    - `stack_args`: Additional explicit caller stack arguments.
    - `mem`: Explicit `{va: bytes}` memory writes applied before running both functions.
    - `compare_mem`: Optional `[(va, size), ...]` ranges (globals or output buffers) verified
      for byte-for-byte equality after execution.
    - `compare_regs`: Optional extra register names (e.g. `["edx"]`, `["xmm0"]`,
      `["xmm0_32"]`, `["xmm0_128"]`) verified alongside `rax`/`eax`, `rsp`/`esp`,
      callee-saved registers, Direction Flag (`DF`), and auto-marshaled buffer payloads.
    """

    args: Sequence[Union[int, bytes, bytearray, str]] = field(default_factory=list)
    regs: Dict[str, int] = field(default_factory=dict)
    stack_args: Sequence[int] = field(default_factory=list)
    mem: Dict[int, bytes] = field(default_factory=dict)
    compare_mem: Sequence[tuple[int, int]] = field(default_factory=list)
    compare_regs: Sequence[str] = field(default_factory=list)

    def to_native_dict(self) -> Dict[str, Any]:
        norm_args: List[Union[int, bytes]] = []
        for a in self.args:
            if isinstance(a, str):
                norm_args.append(a.encode("utf-8") + b"\x00")
            elif isinstance(a, (bytes, bytearray)):
                norm_args.append(bytes(a))
            else:
                norm_args.append(int(a))
        return {
            "args": norm_args,
            "regs": {k: int(v) for k, v in self.regs.items()},
            "stack_args": [int(x) for x in self.stack_args],
            "mem": {int(k): bytes(v) for k, v in self.mem.items()},
            "compare_mem": [(int(va), int(sz)) for va, sz in self.compare_mem],
            "compare_regs": [str(r) for r in self.compare_regs],
        }


@dataclass(frozen=True)
class ExperimentDiff:
    from_commit: str
    to_commit: str
    function_va: int
    blocks_delta: int
    insns_delta: int
    indirect_br_delta: int
    insns_ratio: float


@dataclass(frozen=True)
class PatchedFunctionRecord:
    original_va: int
    injected_code_va: int
    detour_target_va: int
    code_size: int
    relocations_applied: int


@dataclass(frozen=True)
class PatchReport:
    output_path: str
    karyo_section_va: int
    karyo_section_size: int
    base_relocations_added: int
    functions: List[PatchedFunctionRecord]
    import_iat_vas: Dict[str, int] = field(default_factory=dict)
    import_thunk_vas: Dict[str, int] = field(default_factory=dict)
    raw_patches_applied: int = 0
    import_rewrites_applied: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "karyo_section_va": hex(self.karyo_section_va),
            "karyo_section_size": self.karyo_section_size,
            "base_relocations_added": self.base_relocations_added,
            "functions": [
                {
                    "original_va": hex(f.original_va),
                    "injected_code_va": hex(f.injected_code_va),
                    "detour_target_va": hex(f.detour_target_va),
                    "code_size": f.code_size,
                    "relocations_applied": f.relocations_applied,
                }
                for f in self.functions
            ],
            "import_iat_vas": {k: hex(v) for k, v in self.import_iat_vas.items()},
            "import_thunk_vas": {k: hex(v) for k, v in self.import_thunk_vas.items()},
            "raw_patches_applied": self.raw_patches_applied,
            "import_rewrites_applied": self.import_rewrites_applied,
        }


@dataclass(frozen=True)
class IndirectResolveResult:
    cfg: "CFG"
    ir: "LiftedIR"
    resolved_edges: Dict[int, List[int]]
    iterations: int
    reasons: Dict[int, str] = field(default_factory=dict)
    diagnostics: Dict[int, Dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class PDataEntry:
    start_va: int
    end_va: int
    unwind_va: int


@dataclass(frozen=True)
class MemWriteEvent:
    step: int
    pc: int
    addr: int
    size: int
    value: int
    regs: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class BreakpointHit:
    step: int
    pc: int
    regs: Dict[str, int]


@dataclass(frozen=True)
class EmulationResult:
    halted_cleanly: bool
    insns_executed: int
    final_pc: int
    final_regs: Dict[str, int]
    executed_pcs: List[int]
    observed_indirect_edges: Dict[int, List[int]]
    snapshots: Dict[int, bytes]
    mem_writes: List[MemWriteEvent]
    bp_hits: List[BreakpointHit]
    error: str
    trace_truncated: bool = False

    def apply_snapshots(self, overlay: "OverlayMap", const: bool = True, label: str = "emu_snap") -> None:
        for va, data in self.snapshots.items():
            if const:
                overlay.add_const(va, data, label=label)
            else:
                overlay.add_mutable(va, data, label=label)


@dataclass
class StateExpr:
    kind: str
    imm: int = 0
    reg_name: str = ""
    byte_width: int = 8
    lhs: Optional[StateExpr] = None
    rhs: Optional[StateExpr] = None

    @classmethod
    def const(cls, val: int) -> StateExpr:
        return cls(kind="const", imm=int(val))

    @classmethod
    def reg(cls, name: str) -> StateExpr:
        return cls(kind="reg", reg_name=str(name))

    @classmethod
    def mem(cls, addr: Union[int, StateExpr], width: int = 8) -> StateExpr:
        addr_expr = cls.const(addr) if isinstance(addr, int) else addr
        return cls(kind="mem", byte_width=width, lhs=addr_expr)

    @classmethod
    def reg_mem(cls, reg_name: str, offset: int = 0, width: int = 8) -> StateExpr:
        """Register-relative memory expression `[reg_name + offset]` (supports signed offsets)."""
        base = cls.reg(reg_name)
        if offset > 0:
            addr: StateExpr = base + offset
        elif offset < 0:
            addr = base - (-offset)
        else:
            addr = base
        return cls.mem(addr, width=width)

    def __add__(self, other: Union[int, StateExpr]) -> StateExpr:
        return StateExpr(kind="add", lhs=self, rhs=other if isinstance(other, StateExpr) else StateExpr.const(other))
    def __sub__(self, other: Union[int, StateExpr]) -> StateExpr:
        return StateExpr(kind="sub", lhs=self, rhs=other if isinstance(other, StateExpr) else StateExpr.const(other))
    def __and__(self, other: Union[int, StateExpr]) -> StateExpr:
        return StateExpr(kind="and", lhs=self, rhs=other if isinstance(other, StateExpr) else StateExpr.const(other))
    def __or__(self, other: Union[int, StateExpr]) -> StateExpr:
        return StateExpr(kind="or", lhs=self, rhs=other if isinstance(other, StateExpr) else StateExpr.const(other))
    def __xor__(self, other: Union[int, StateExpr]) -> StateExpr:
        return StateExpr(kind="xor", lhs=self, rhs=other if isinstance(other, StateExpr) else StateExpr.const(other))
    def __lshift__(self, other: Union[int, StateExpr]) -> StateExpr:
        return StateExpr(kind="shl", lhs=self, rhs=other if isinstance(other, StateExpr) else StateExpr.const(other))
    def __rshift__(self, other: Union[int, StateExpr]) -> StateExpr:
        return StateExpr(kind="lshr", lhs=self, rhs=other if isinstance(other, StateExpr) else StateExpr.const(other))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "imm": self.imm,
            "reg_name": self.reg_name,
            "byte_width": self.byte_width,
            "lhs": self.lhs.to_dict() if self.lhs else None,
            "rhs": self.rhs.to_dict() if self.rhs else None,
        }


@dataclass
class MemoryArena:
    name: str
    base_va: int
    size: int


@dataclass
class NodeKeySpec:
    vpc_expr: Optional[StateExpr] = None
    track_rsp_in_ranges: Sequence[tuple[int, int]] = ()
    track_rsp_always: bool = False
    hash_call_stack: bool = True
    key_exprs: Sequence[StateExpr] = ()
    dispatcher_ranges: Sequence[tuple[int, int]] = ()
    dispatcher_stack_window: int = 0
    dispatcher_stack_value_ranges: Sequence[tuple[int, int]] = ()
    hash_regs_in_ranges: Sequence[tuple[int, int]] = ()
    custom_key_fn: Optional[Callable[[ConcolicStateProxy, int, int], int]] = None

    def to_dict(self) -> Dict[str, Any]:
        wrapped_key_fn = None
        if self.custom_key_fn is not None:
            fn = self.custom_key_fn

            def wrapped_key_fn(cap: Any, next_va: int, default_ctx: int) -> int:
                return int(fn(ConcolicStateProxy(cap), next_va, default_ctx))
        return {
            "vpc_expr": self.vpc_expr.to_dict() if self.vpc_expr else None,
            "track_rsp_in_ranges": [(int(lo), int(hi)) for lo, hi in self.track_rsp_in_ranges],
            "track_rsp_always": bool(self.track_rsp_always),
            "hash_call_stack": bool(self.hash_call_stack),
            "key_exprs": [e.to_dict() for e in self.key_exprs],
            "dispatcher_ranges": [(int(lo), int(hi)) for lo, hi in self.dispatcher_ranges],
            "dispatcher_stack_window": int(self.dispatcher_stack_window),
            "dispatcher_stack_value_ranges": [
                (int(lo), int(hi)) for lo, hi in self.dispatcher_stack_value_ranges
            ],
            "hash_regs_in_ranges": [(int(lo), int(hi)) for lo, hi in self.hash_regs_in_ranges],
            "custom_key_fn": wrapped_key_fn,
        }


@dataclass
class CallEffect:
    """Rich external-call effect specification for `CallBoundarySpec`."""

    symbol_name: str
    arity: int = 4
    stdcall_pop_bytes: int = 0
    calling_conv: str = "auto"
    ret_bits: int = 0
    is_noreturn: bool = False
    clobber_writable_image: bool = False
    clobber_ranges: Sequence[tuple[int, int]] = ()
    preserved_regs: Sequence[str] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol_name": str(self.symbol_name),
            "arity": int(self.arity),
            "stdcall_pop_bytes": int(self.stdcall_pop_bytes),
            "calling_conv": str(self.calling_conv).lower(),
            "ret_bits": int(self.ret_bits),
            "is_noreturn": bool(self.is_noreturn),
            "clobber_writable_image": bool(self.clobber_writable_image),
            "clobber_ranges": [(int(va), int(sz)) for va, sz in self.clobber_ranges],
            "preserved_regs": [str(r) for r in self.preserved_regs],
        }


@dataclass
class CallBoundarySpec:
    entry_end_va: int = 0
    internal_ranges: Sequence[tuple[int, int]] = ()
    external_ranges: Sequence[tuple[int, int]] = ()
    auto_inline_max_insns: int = 0
    noop_vas: Sequence[int] = ()
    noreturn_vas: Sequence[int] = ()
    callee_effects: Dict[int, Union[CallEffect, tuple[str, int], tuple[str, int, int]]] = field(
        default_factory=dict
    )
    site_effects: Dict[int, CallEffect] = field(default_factory=dict)
    force_succ: Dict[int, int | Sequence[int]] = field(default_factory=dict)
    stack_out_param_sync_bytes: int = 32
    auto_noop_security_cookie: bool = False
    speculative_indirect_tail_calls: bool = False
    custom_call_fn: Optional[
        Callable[
            [ConcolicStateProxy, int],
            Optional[tuple[str, int] | tuple[str, int, int] | CallEffect],
        ]
    ] = None

    def to_dict(self) -> Dict[str, Any]:
        callee_effects_dict: Dict[int, Dict[str, Any]] = {}
        for k, v in self.callee_effects.items():
            if isinstance(v, CallEffect):
                eff_dict = v.to_dict()
            elif len(v) >= 3:
                eff_dict = CallEffect(
                    symbol_name=str(v[0]), arity=int(v[1]), stdcall_pop_bytes=int(v[2])
                ).to_dict()
            else:
                eff_dict = CallEffect(symbol_name=str(v[0]), arity=int(v[1])).to_dict()
            callee_effects_dict[int(k)] = eff_dict

        wrapped_call_fn = None
        if self.custom_call_fn is not None:
            fn = self.custom_call_fn

            def _wrap_call(cap: Any, target_va: int) -> Any:
                res = fn(ConcolicStateProxy(cap), int(target_va))
                if isinstance(res, CallEffect):
                    return res.to_dict()
                return res

            wrapped_call_fn = _wrap_call

        return {
            "entry_end_va": int(self.entry_end_va),
            "internal_ranges": [(int(lo), int(hi)) for lo, hi in self.internal_ranges],
            "external_ranges": [(int(lo), int(hi)) for lo, hi in self.external_ranges],
            "auto_inline_max_insns": int(self.auto_inline_max_insns),
            "noop_vas": [int(v) for v in self.noop_vas],
            "noreturn_vas": [int(v) for v in self.noreturn_vas],
            "callee_effects": callee_effects_dict,
            "site_effects": {int(k): v.to_dict() for k, v in self.site_effects.items()},
            "force_succ": {
                int(k): (
                    int(v) if isinstance(v, int) else [int(x) for x in v]
                )
                for k, v in self.force_succ.items()
            },
            "stack_out_param_sync_bytes": int(self.stack_out_param_sync_bytes),
            "auto_noop_security_cookie": bool(self.auto_noop_security_cookie),
            "speculative_indirect_tail_calls": bool(self.speculative_indirect_tail_calls),
            "custom_call_fn": wrapped_call_fn,
        }


@dataclass
class ConcolicMemorySpec:
    writable_image: str = "file"  # "file" | "unknown"
    symbolic_store_invalidates_writable: bool = False
    symbolic_store_invalidates_stack: bool = True
    arenas: Sequence[MemoryArena] = ()

    def to_dict(self) -> Dict[str, Any]:
        if self.writable_image == "unknown":
            wr_unk = True
        elif self.writable_image == "file":
            wr_unk = False
        else:
            raise ValueError(
                f"ConcolicMemorySpec.writable_image must be 'file' or 'unknown', got {self.writable_image!r}"
            )
        return {
            "writable_image_unknown": wr_unk,
            "symbolic_store_invalidates_writable": bool(self.symbolic_store_invalidates_writable),
            "symbolic_store_invalidates_stack": bool(self.symbolic_store_invalidates_stack),
            "arenas": [{"name": a.name, "base_va": a.base_va, "size": a.size} for a in self.arenas],
        }


@dataclass
class ConcolicBudgetSpec:
    max_nodes: int = 25000
    max_node_revisits: int = 16
    max_node_splits: int = 64
    max_concrete_loop_iters: int = 2048

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_nodes": int(self.max_nodes),
            "max_node_revisits": int(self.max_node_revisits),
            "max_node_splits": int(self.max_node_splits),
            "max_concrete_loop_iters": int(self.max_concrete_loop_iters),
        }


@dataclass
class ConcolicIndirectSpec:
    finite_domain: bool = True
    max_rounds: int = 128
    use_z3: bool = False
    z3_timeout_ms: int = 1500
    z3_max_blocks: int = 128
    recover_rsp_on_resume: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "finite_domain": bool(self.finite_domain),
            "max_rounds": int(self.max_rounds),
            "use_z3": bool(self.use_z3),
            "z3_timeout_ms": int(self.z3_timeout_ms),
            "z3_max_blocks": int(self.z3_max_blocks),
            "recover_rsp_on_resume": bool(self.recover_rsp_on_resume),
        }


@dataclass
class ConcolicPostOptSpec:
    level: str = "full"  # "full" | "regs_only" | "none"
    pipeline: str = ""
    run_cobra_mba: bool = False
    attach_dynamic_arena_accesses: bool = True

    def to_dict(self) -> Dict[str, Any]:
        if self.level not in ("full", "regs_only", "none"):
            raise ValueError(
                f"ConcolicPostOptSpec.level must be 'full', 'regs_only', or 'none', got {self.level!r}"
            )
        return {
            "level": self.level,
            "pipeline": self.pipeline,
            "run_cobra_mba": bool(self.run_cobra_mba),
            "attach_dynamic_arena_accesses": bool(self.attach_dynamic_arena_accesses),
        }


@dataclass
class ForkPolicy:
    fork_on_setcc: bool = False
    fork_two_val_loads: bool = False
    setcc_ranges: Sequence[tuple[int, int]] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fork_on_setcc": bool(self.fork_on_setcc),
            "fork_two_val_loads": bool(self.fork_two_val_loads),
            "setcc_ranges": [(int(a), int(b)) for a, b in self.setcc_ranges],
        }


@dataclass
class ConcolicConfig:
    entry_va: int = 0
    func_name: str = ""
    fresh_stack: bool = True
    stack_base: int = 0x5000000F0000
    stack_top: int = 0x500000100000
    sentinel_va: int = 0x500000FFFF
    teb_base: int = 0x7FFDF0000000
    initial_regs: Dict[str, int] = field(default_factory=dict)
    symbolic_regs: Sequence[str] = ()
    initial_reg_policy: str = "symbolic"  # "symbolic" | "zero"
    num_args: int = 4
    symbolic_caller_stack_args: bool = True
    fork_policy: ForkPolicy = field(default_factory=ForkPolicy)
    memory: ConcolicMemorySpec = field(default_factory=ConcolicMemorySpec)
    node_key: NodeKeySpec = field(default_factory=NodeKeySpec)
    call_boundary: CallBoundarySpec = field(default_factory=CallBoundarySpec)
    budgets: ConcolicBudgetSpec = field(default_factory=ConcolicBudgetSpec)
    indirect: ConcolicIndirectSpec = field(default_factory=ConcolicIndirectSpec)
    post_opt: ConcolicPostOptSpec = field(default_factory=ConcolicPostOptSpec)

    def to_dict(self) -> Dict[str, Any]:
        if self.initial_reg_policy == "symbolic":
            sym_non_arg = True
        elif self.initial_reg_policy == "zero":
            sym_non_arg = False
        else:
            raise ValueError(
                f"ConcolicConfig.initial_reg_policy must be 'symbolic' or 'zero', got {self.initial_reg_policy!r}"
            )

        return {
            "entry_va": self.entry_va,
            "func_name": self.func_name,
            "fresh_stack": self.fresh_stack,
            "stack_base": self.stack_base,
            "stack_top": self.stack_top,
            "sentinel_va": self.sentinel_va,
            "teb_base": self.teb_base,
            "initial_regs": dict(self.initial_regs),
            "symbolic_regs": list(self.symbolic_regs),
            "symbolic_non_arg_regs": sym_non_arg,
            "num_args": self.num_args,
            "symbolic_caller_stack_args": self.symbolic_caller_stack_args,
            "fork_policy": self.fork_policy.to_dict(),
            "memory": self.memory.to_dict(),
            "node_key": self.node_key.to_dict(),
            "call_boundary": self.call_boundary.to_dict(),
            "budgets": self.budgets.to_dict(),
            "indirect": self.indirect.to_dict(),
            "post_opt": self.post_opt.to_dict(),
        }


@dataclass(frozen=True)
class ConcolicPlace:
    addr: int
    vpc: int
    rsp: int
    state_hash: int
    split_id: int
    revisit_count: int


@dataclass(frozen=True)
class ConcolicUnresolvedSite:
    block_va: int
    vpc: int
    kind: str


@dataclass(frozen=True)
class JumpIndirectSiteInfo:
    site_id: int
    block_name: str
    insn_va: int
    block_va: int
    vpc: int
    rsp: int
    state_hash: int
    xfer_kind: str  # "jmp" | "call" | "ret" | "tail_call"
    target_ssa_name: str
    target_kind: str = "symbolic"
    two_vals: Optional[tuple[int, int]] = None
    target_expr_preview: str = ""


@dataclass(frozen=True)
class ConcolicRetSite:
    ret_va: int
    from_vpc: int
    rsp_at_ret: Optional[int]
    stack_top_delta: Optional[int]
    outcome: str
    target_va: Optional[int]
    target_expr_preview: str


class ConcolicSession:
    """Live incremental concolic exploration session handle supporting single-shot `resume()`."""

    def __init__(
        self,
        handle: Any,
        *,
        project: "Project",
        config: ConcolicConfig,
        va: int,
        default_ir: Optional["LiftedIR"] = None,
    ):
        self._handle = handle
        self._project = project
        self._config = config
        self._va = va
        self._default_ir = default_ir
        self._consumed = False

    @property
    def consumed(self) -> bool:
        return self._consumed

    def resume(
        self,
        *,
        config: Optional[ConcolicConfig] = None,
        resume_ir: Optional["LiftedIR"] = None,
        site_targets: Optional[Dict[Union[int, str], Sequence[int]]] = None,
        prune_dead_sites: Optional[Iterable[int]] = None,
        overlay: Optional["OverlayMap"] = None,
    ) -> "ConcolicResult":
        if self._consumed:
            raise ValueError("ConcolicSession has already been consumed by a prior resume()")
        eff_cfg = config if config is not None else self._config
        eff_ir = resume_ir if resume_ir is not None else self._default_ir
        res = self._project._resume_concolic(
            self._handle,
            config=config,
            default_config=eff_cfg,
            va=eff_cfg.entry_va or self._va,
            resume_ir=eff_ir,
            site_targets=site_targets,
            prune_dead_sites=prune_dead_sites,
            overlay=overlay,
        )
        self._consumed = True
        return res


@dataclass(frozen=True)
class ConcolicResult:
    ir: LiftedIR
    nodes_emitted: int
    unique_vstates: int
    external_calls: int
    vm_exits: int
    merge_widens: int
    vip_symbolized: bool
    unique_nodes: int = 0
    fastfails: int = 0
    split_cap_hits: int = 0
    revisit_cap_hits: int = 0
    max_nodes_hits: int = 0
    first_vip_lost_va: Optional[int] = None
    first_rsp_lost_va: Optional[int] = None
    places: Tuple[ConcolicPlace, ...] = ()
    edges: Tuple[Tuple[int, int], ...] = ()
    unresolved_sites: Tuple[ConcolicUnresolvedSite, ...] = ()
    jump_indirect_sites: Tuple[JumpIndirectSiteInfo, ...] = ()
    ret_sites: Tuple[ConcolicRetSite, ...] = ()
    resolved_indirect: Dict[int, List[int]] = field(default_factory=dict)
    session: Optional[ConcolicSession] = field(default=None, repr=False, compare=False)

    def resume(
        self,
        *,
        config: Optional[ConcolicConfig] = None,
        resume_ir: Optional["LiftedIR"] = None,
        site_targets: Optional[Dict[Union[int, str], Sequence[int]]] = None,
        prune_dead_sites: Optional[Iterable[int]] = None,
        overlay: Optional["OverlayMap"] = None,
    ) -> "ConcolicResult":
        if self.session is None:
            raise ValueError("ConcolicResult does not carry an active ConcolicSession")
        return self.session.resume(
            config=config,
            resume_ir=resume_ir,
            site_targets=site_targets,
            prune_dead_sites=prune_dead_sites,
            overlay=overlay,
        )


class ConcolicStateProxy:
    def __init__(self, handle: Any):
        self._handle = handle

    @property
    def pc(self) -> int:
        return int(_native.state_view_pc(self._handle))

    def reg(self, name: str) -> Optional[int]:
        return _native.state_view_read_reg(self._handle, name)

    def mem(self, va: int, size: int = 8) -> Optional[int]:
        return _native.state_view_read_mem(self._handle, va, size)


@dataclass(frozen=True)
class VectorDiffResult:
    index: int
    status: str  # "match" | "ret_mismatch" | "mem_mismatch" | "both_faulted" | "one_faulted" | "budget_exceeded"
    expected_ret: int
    actual_ret: int
    orig_halted: bool
    patched_halted: bool
    orig_insns: int
    patched_insns: int
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "status": self.status,
            "expected_ret": hex(self.expected_ret),
            "actual_ret": hex(self.actual_ret),
            "orig_halted": self.orig_halted,
            "patched_halted": self.patched_halted,
            "orig_insns": self.orig_insns,
            "patched_insns": self.patched_insns,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DifferentialTestResult:
    passed: bool
    vectors_tested: int
    total_insns_a: int
    total_insns_b: int
    failing_input: Dict[str, int]
    expected_ret: int
    actual_ret: int
    reason: str
    results: Tuple[VectorDiffResult, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "vectors_tested": self.vectors_tested,
            "total_insns_a": self.total_insns_a,
            "total_insns_b": self.total_insns_b,
            "speedup_ratio": round(self.total_insns_a / max(1, self.total_insns_b), 2),
            "failing_input": {k: hex(v) for k, v in self.failing_input.items()},
            "expected_ret": hex(self.expected_ret),
            "actual_ret": hex(self.actual_ret),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CoBRAResult:
    """Result of Trail of Bits CoBRA MBA expression simplification & Z3 verification."""

    simplified: bool
    verified: bool
    z3_proven: bool
    spot_checked: bool
    input_expr: str
    output_expr: str
    semantic_class: str
    bitwidth: int
    variables: List[str]
    active_variables: List[str]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "simplified": self.simplified,
            "verified": self.verified,
            "z3_proven": self.z3_proven,
            "spot_checked": self.spot_checked,
            "input_expr": self.input_expr,
            "output_expr": self.output_expr,
            "semantic_class": self.semantic_class,
            "bitwidth": self.bitwidth,
            "variables": list(self.variables),
            "active_variables": list(self.active_variables),
            "reason": self.reason,
        }


def cobra_simplify(
    expr: str,
    *,
    bitwidth: int = 64,
    verify_z3: bool = True,
    max_vars: int = 16,
    z3_timeout_ms: int = 1500,
) -> CoBRAResult:
    """Simplify a standalone MBA expression string via Trail of Bits' CoBRA + Z3 proof."""
    d = _native.cobra_simplify_expr(expr, bitwidth, bool(verify_z3), max_vars, z3_timeout_ms)
    return CoBRAResult(
        simplified=bool(d["simplified"]),
        verified=bool(d["verified"]),
        z3_proven=bool(d["z3_proven"]),
        spot_checked=bool(d["spot_checked"]),
        input_expr=d["input_expr"],
        output_expr=d["output_expr"],
        semantic_class=d["semantic_class"],
        bitwidth=int(d["bitwidth"]),
        variables=list(d["variables"]),
        active_variables=list(d["active_variables"]),
        reason=d["reason"],
    )


@dataclass(frozen=True)
class BasicBlock:
    start_va: int
    end_va: int
    instructions: List[Dict[str, Any]]
    successors: List[int]
    has_indirect_branch: bool
    is_return_block: bool


@dataclass(frozen=True)
class CFG:
    entry_va: int
    blocks: Dict[int, BasicBlock]
    unresolved_indirect_blocks: List[int]
    truncated: bool = False
    reachable_leaders: int = 0

    def outline(self) -> Dict[str, Any]:
        """Token-efficient structural summary for agents."""
        return {
            "entry": hex(self.entry_va),
            "block_count": len(self.blocks),
            "reachable_leaders": self.reachable_leaders,
            "truncated": self.truncated,
            "unresolved_indirect": [hex(a) for a in self.unresolved_indirect_blocks],
            "blocks": [
                {
                    "va": hex(bb.start_va),
                    "insns": len(bb.instructions),
                    "successors": [hex(s) for s in bb.successors],
                    "ret": bb.is_return_block,
                    "indirect": bb.has_indirect_branch,
                }
                for bb in self.blocks.values()
            ],
        }



@dataclass(frozen=True)
class IRValue:
    """Typed read-only view of an LLVM operand / SSA value."""

    name: str
    type: str
    bitwidth: int
    addrspace: Optional[int]
    is_const: bool
    const_int: Optional[int]
    is_arg: bool
    is_inst: bool
    def_bb_index: Optional[int]
    def_inst_index: Optional[int]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "IRValue":
        return cls(
            name=str(d.get("name", "")),
            type=str(d.get("type", "")),
            bitwidth=int(d.get("bitwidth", 0)),
            addrspace=int(d["addrspace"]) if d.get("addrspace") is not None else None,
            is_const=bool(d.get("is_const", False)),
            const_int=int(d["const_int"]) if d.get("const_int") is not None else None,
            is_arg=bool(d.get("is_arg", False)),
            is_inst=bool(d.get("is_inst", False)),
            def_bb_index=int(d["def_bb_index"]) if d.get("def_bb_index") is not None else None,
            def_inst_index=(
                int(d["def_inst_index"]) if d.get("def_inst_index") is not None else None
            ),
        )


@dataclass(frozen=True)
class IRInstruction:
    """Typed read-only view of an LLVM instruction with `!karyo.va` provenance."""

    bb_index: int
    inst_index: int
    parent: str
    name: str
    opcode: str
    type: str
    bitwidth: int
    addrspace: Optional[int]
    va: Optional[int]
    callee: Optional[str]
    num_uses: int
    text: str
    operands: Tuple[IRValue, ...]
    ir_version: Optional[int] = None
    predicate: Optional[str] = None
    flags: Tuple[str, ...] = ()

    def is_karyo_indirect_br(self) -> bool:
        """True if this instruction is an `indirectbr` or a `@karyo.jump_indirect` call."""
        return self.opcode == "indirectbr" or (
            self.opcode == "call" and self.callee == "karyo.jump_indirect"
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any], *, ir_version: Optional[int] = None) -> "IRInstruction":
        return cls(
            bb_index=int(d["bb_index"]),
            inst_index=int(d["inst_index"]),
            parent=str(d.get("parent", "")),
            name=str(d.get("name", "")),
            opcode=str(d.get("opcode", "")),
            type=str(d.get("type", "")),
            bitwidth=int(d.get("bitwidth", 0)),
            addrspace=int(d["addrspace"]) if d.get("addrspace") is not None else None,
            va=int(d["va"]) if d.get("va") is not None else None,
            callee=str(d["callee"]) if d.get("callee") is not None else None,
            num_uses=int(d.get("num_uses", 0)),
            text=str(d.get("text", "")),
            operands=tuple(IRValue.from_dict(op) for op in d.get("operands", [])),
            ir_version=ir_version,
            predicate=str(d["predicate"]) if d.get("predicate") is not None else None,
            flags=tuple(str(f) for f in d.get("flags", ())),
        )


@dataclass(frozen=True)
class IRBasicBlock:
    """Typed read-only view of an LLVM basic block."""

    index: int
    name: str
    va: Optional[int]
    preds: Tuple[str, ...]
    succs: Tuple[str, ...]
    insts: Tuple[IRInstruction, ...]

    @property
    def terminator(self) -> Optional[IRInstruction]:
        return self.insts[-1] if self.insts else None

    @classmethod
    def from_dict(cls, d: Dict[str, Any], *, ir_version: Optional[int] = None) -> "IRBasicBlock":
        return cls(
            index=int(d["index"]),
            name=str(d.get("name", "")),
            va=int(d["va"]) if d.get("va") is not None else None,
            preds=tuple(str(p) for p in d.get("preds", [])),
            succs=tuple(str(s) for s in d.get("succs", [])),
            insts=tuple(
                IRInstruction.from_dict(ins, ir_version=ir_version) for ins in d.get("insts", [])
            ),
        )


