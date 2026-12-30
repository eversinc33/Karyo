"""Typed data models for Karyo CFG, IR, emulation, concolic, patching, and CoBRA APIs."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Optional, Sequence, Tuple, Union

from ._native_loader import _native

if TYPE_CHECKING:
    from ._karyo_native import (
        BasicBlock as BasicBlock,
        BreakpointHit as BreakpointHit,
        CallEffect as CallEffect,
        CallGraphEdge as CallGraphEdge,
        CallGraphNode as CallGraphNode,
        CFG as CFG,
        CoBRAResult as CoBRAResult,
        ConcolicPlace as ConcolicPlace,
        ConcolicRetSite as ConcolicRetSite,
        ConcolicStateProxy as ConcolicStateProxy,
        ConcolicUnresolvedSite as ConcolicUnresolvedSite,
        ConcolicWalkProfile as ConcolicWalkProfile,
        DifferentialTestResult as DifferentialTestResult,
        DispatcherInfo as DispatcherInfo,
        EmulationResult as EmulationResult,
        ExperimentDiff as ExperimentDiff,
        FuncAbi as FuncAbi,
        FunctionSummary as FunctionSummary,
        GlobalMemoryCluster as GlobalMemoryCluster,
        IndirectSiteBlocker as IndirectSiteBlocker,
        IRBasicBlock as IRBasicBlock,
        IRInstruction as IRInstruction,
        IRMetrics as IRMetrics,
        IRValue as IRValue,
        JumpIndirectSiteInfo as JumpIndirectSiteInfo,
        MemoryArena as MemoryArena,
        MemReadEvent as MemReadEvent,
        MemWriteEvent as MemWriteEvent,
        PassPluginInfo as PassPluginInfo,
        PatchedFunctionRecord as PatchedFunctionRecord,
        PatchReport as PatchReport,
        PDataCalleeInfo as PDataCalleeInfo,
        PDataEntry as PDataEntry,
        ResidualLoadExample as ResidualLoadExample,
        ResidualLoadGroup as ResidualLoadGroup,
        ResidualLoadReport as ResidualLoadReport,
        StateExpr as StateExpr,
        StaticCallGraph as StaticCallGraph,
        TriageEntry as TriageEntry,
        UnknownApiDiagnostic as UnknownApiDiagnostic,
        VectorDiffResult as VectorDiffResult,
        WalkExternalCallSummary as WalkExternalCallSummary,
        WalkHotVa as WalkHotVa,
        WalkLoopHeaderInfo as WalkLoopHeaderInfo,
        Win32ApiSig as Win32ApiSig,
    )
    from .ir import LiftedIR
    from .overlay import OverlayMap
    from .project import Project
else:
    BasicBlock = _native.BasicBlock
    BreakpointHit = _native.BreakpointHit
    CallEffect = _native.CallEffect
    CallGraphEdge = _native.CallGraphEdge
    CallGraphNode = _native.CallGraphNode
    CFG = _native.CFG
    CoBRAResult = _native.CoBRAResult
    ConcolicPlace = _native.ConcolicPlace
    ConcolicRetSite = _native.ConcolicRetSite
    ConcolicStateProxy = _native.ConcolicStateProxy
    ConcolicUnresolvedSite = _native.ConcolicUnresolvedSite
    ConcolicWalkProfile = _native.ConcolicWalkProfile
    DifferentialTestResult = _native.DifferentialTestResult
    DispatcherInfo = _native.DispatcherInfo
    EmulationResult = _native.EmulationResult
    ExperimentDiff = _native.ExperimentDiff
    FuncAbi = _native.FuncAbi
    FunctionSummary = _native.FunctionSummary
    GlobalMemoryCluster = _native.GlobalMemoryCluster
    IndirectSiteBlocker = _native.IndirectSiteBlocker
    IRBasicBlock = _native.IRBasicBlock
    IRInstruction = _native.IRInstruction
    IRMetrics = _native.IRMetrics
    IRValue = _native.IRValue
    JumpIndirectSiteInfo = _native.JumpIndirectSiteInfo
    MemoryArena = _native.MemoryArena
    MemReadEvent = _native.MemReadEvent
    MemWriteEvent = _native.MemWriteEvent
    PassPluginInfo = _native.PassPluginInfo
    PatchedFunctionRecord = _native.PatchedFunctionRecord
    PatchReport = _native.PatchReport
    PDataCalleeInfo = _native.PDataCalleeInfo
    PDataEntry = _native.PDataEntry
    ResidualLoadExample = _native.ResidualLoadExample
    ResidualLoadGroup = _native.ResidualLoadGroup
    ResidualLoadReport = _native.ResidualLoadReport
    StateExpr = _native.StateExpr
    StaticCallGraph = _native.StaticCallGraph
    TriageEntry = _native.TriageEntry
    UnknownApiDiagnostic = _native.UnknownApiDiagnostic
    VectorDiffResult = _native.VectorDiffResult
    WalkExternalCallSummary = _native.WalkExternalCallSummary
    WalkHotVa = _native.WalkHotVa
    WalkLoopHeaderInfo = _native.WalkLoopHeaderInfo
    Win32ApiSig = _native.Win32ApiSig


@dataclass
class InputCase:
    """Concrete input test vector for `fn.verify_by_emulation(...)` and `proj.emulate(...)`."""

    args: Sequence[Union[int, bytes, bytearray, str]] = field(default_factory=list)
    regs: Dict[str, int] = field(default_factory=dict)
    stack_args: Sequence[int] = field(default_factory=list)
    mem: Dict[int, bytes] = field(default_factory=dict)
    compare_mem: Sequence[tuple[int, int]] = field(default_factory=list)
    compare_regs: Sequence[str] = field(default_factory=list)


@dataclass(frozen=True)
class IndirectResolveResult:
    cfg: CFG
    ir: "LiftedIR"
    resolved_edges: Dict[int, list[int]]
    iterations: int
    reasons: Dict[int, str] = field(default_factory=dict)
    diagnostics: Dict[int, Dict[str, Any]] = field(default_factory=dict)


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


def _validate_max_inferred_call_arity(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"CallBoundarySpec.max_inferred_call_arity must be an int, not {type(val).__name__}")
    if val < 0:
        raise ValueError(f"CallBoundarySpec.max_inferred_call_arity must be >= 0, got {val}")
    if val > 0xFFFFFFFF:
        raise ValueError(f"CallBoundarySpec.max_inferred_call_arity exceeds uint32 range, got {val}")
    return val


def _validate_volatile_clobber_policy(val: Any) -> str:
    if not isinstance(val, str):
        raise TypeError(f"CallBoundarySpec.volatile_clobber_policy must be a str, not {type(val).__name__}")
    low = val.lower()
    if low not in ("opaque", "zero"):
        raise ValueError(f"CallBoundarySpec.volatile_clobber_policy must be 'opaque' or 'zero', got {val!r}")
    return low


@dataclass
class CallBoundarySpec:
    entry_end_va: int = 0
    internal_ranges: Sequence[tuple[int, int]] = ()
    external_ranges: Sequence[tuple[int, int]] = ()
    auto_inline_max_insns: int = 0
    noop_vas: Iterable[int] = ()
    noreturn_vas: Iterable[int] = ()
    defer_vas: Iterable[int] = ()
    callee_effects: Dict[int, Union[CallEffect, tuple[str, int], tuple[str, int, int]]] = field(
        default_factory=dict
    )
    site_effects: Dict[int, CallEffect] = field(default_factory=dict)
    force_succ: Dict[int, int | Sequence[int]] = field(default_factory=dict)
    stack_out_param_sync_bytes: int = 0
    auto_noop_security_cookie: bool = False
    speculative_indirect_tail_calls: bool = False
    max_inferred_call_arity: int = 0
    volatile_clobber_policy: str = "opaque"  # "opaque" | "zero"
    custom_call_fn: Optional[
        Callable[
            [ConcolicStateProxy, int],
            Optional[tuple[str, int] | tuple[str, int, int] | CallEffect],
        ]
    ] = None

    def __post_init__(self) -> None:
        _validate_max_inferred_call_arity(self.max_inferred_call_arity)
        self.volatile_clobber_policy = _validate_volatile_clobber_policy(self.volatile_clobber_policy)
        for attr in ("noop_vas", "noreturn_vas", "defer_vas"):
            val = getattr(self, attr)
            if not isinstance(val, (set, frozenset, list, tuple)):
                setattr(self, attr, tuple(val))


@dataclass
class ConcolicMemorySpec:
    writable_image: str = "file"  # "file" | "unknown"
    symbolic_store_invalidates_writable: bool = False
    symbolic_store_invalidates_stack: bool = True
    arenas: Sequence[MemoryArena] = ()


@dataclass
class ConcolicBudgetSpec:
    max_nodes: int = 25000
    max_nodes_per_va: int = 0
    max_node_revisits: int = 16
    max_node_splits: int = 64
    max_concrete_loop_iters: int = 2048


@dataclass
class ConcolicIndirectSpec:
    finite_domain: bool = True
    image_loads_in_walk: bool = True
    max_rounds: int = 128
    use_smt: bool = False
    smt_timeout_ms: int = 1500
    smt_max_blocks: int = 128
    max_refine_blocks: int = 16384
    recover_rsp_on_resume: bool = True
    recover_regs: bool = False
    refine_fold_luts: bool = False


@dataclass
class ConcolicPostOptSpec:
    level: str = "full"  # "full" | "minimal" | "regs_only" | "none"
    pipeline: str = ""
    run_cobra_mba: bool = False
    fold_luts_before_gvn: bool = False
    attach_dynamic_arena_accesses: bool = True
    keep_site_bundles: bool = False


_VALID_FORK_TRIGGERS = ("setcc", "two_val_load")


@dataclass
class ForkPolicy:
    on: Sequence[str] = ()
    ranges: Sequence[tuple[int, int]] = ()

    def __post_init__(self) -> None:
        if isinstance(self.on, str):
            raise ValueError("ForkPolicy.on must be a sequence of trigger names, not a bare str")
        seen = []
        for trig in self.on:
            if trig not in _VALID_FORK_TRIGGERS:
                raise ValueError(
                    f"ForkPolicy.on contains unknown trigger {trig!r}; expected one of {_VALID_FORK_TRIGGERS}"
                )
            if trig not in seen:
                seen.append(trig)
        self.on = tuple(seen)


@dataclass
class ConcolicConfig:
    entry_va: int = 0
    func_name: str = ""
    fresh_stack: bool = True
    stack_base: int = 0x5000000F0000
    stack_top: int = 0x500000100000
    sentinel_va: int = 0x500000FFFF
    teb_base: int = 0x7FFDF0000000
    concrete_tsc: Optional[int] = None
    concrete_cpuid: Dict[Union[int, Tuple[int, int]], Tuple[int, int, int, int]] = field(default_factory=dict)
    initial_regs: Dict[str, int] = field(default_factory=dict)
    symbolic_regs: Sequence[str] = ()
    initial_reg_policy: str = "symbolic"  # "symbolic" | "zero"
    num_args: int = 4
    symbolic_caller_stack_args: bool = True
    abi: Optional[FuncAbi] = None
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
        if self.memory.writable_image == "unknown":
            wr_unk = True
        elif self.memory.writable_image == "file":
            wr_unk = False
        else:
            raise ValueError(
                f"ConcolicMemorySpec.writable_image must be 'file' or 'unknown', got {self.memory.writable_image!r}"
            )
        if self.post_opt.level not in ("full", "minimal", "regs_only", "none"):
            raise ValueError(
                f"ConcolicPostOptSpec.level must be 'full', 'minimal', 'regs_only', or 'none', got {self.post_opt.level!r}"
            )

        def _norm_effect(v: Any) -> Dict[str, Any]:
            if isinstance(v, CallEffect):
                return v.to_dict()
            if isinstance(v, dict):
                return dict(v)
            if len(v) >= 3:
                return CallEffect(str(v[0]), int(v[1]), int(v[2])).to_dict()
            return CallEffect(str(v[0]), int(v[1])).to_dict()

        _validate_max_inferred_call_arity(self.call_boundary.max_inferred_call_arity)

        callee_effects_dict = {int(k): _norm_effect(v) for k, v in self.call_boundary.callee_effects.items()}
        site_effects_dict = {int(k): _norm_effect(v) for k, v in self.call_boundary.site_effects.items()}

        def _norm_cpuid_key(k: Any) -> Union[int, Tuple[int, int]]:
            if isinstance(k, tuple):
                if len(k) != 2:
                    raise ValueError(f"ConcolicConfig.concrete_cpuid tuple keys must be (leaf, subleaf), got {k!r}")
                return (int(k[0]), int(k[1]))
            return int(k)

        self.fork_policy.__post_init__()
        return {
            "entry_va": self.entry_va,
            "func_name": self.func_name,
            "fresh_stack": self.fresh_stack,
            "stack_base": self.stack_base,
            "stack_top": self.stack_top,
            "sentinel_va": self.sentinel_va,
            "teb_base": self.teb_base,
            "concrete_tsc": self.concrete_tsc,
            "concrete_cpuid": {_norm_cpuid_key(k): tuple(int(x) for x in v) for k, v in self.concrete_cpuid.items()},
            "initial_regs": dict(self.initial_regs),
            "symbolic_regs": list(self.symbolic_regs),
            "symbolic_non_arg_regs": sym_non_arg,
            "num_args": self.num_args,
            "symbolic_caller_stack_args": self.symbolic_caller_stack_args,
            "abi": self.abi.to_dict() if isinstance(self.abi, FuncAbi) else (dict(self.abi) if isinstance(self.abi, dict) else None),
            "fork_policy": {
                "on": list(self.fork_policy.on),
                "ranges": [(int(a), int(b)) for a, b in self.fork_policy.ranges],
            },
            "memory": {
                "writable_image_unknown": wr_unk,
                "symbolic_store_invalidates_writable": bool(self.memory.symbolic_store_invalidates_writable),
                "symbolic_store_invalidates_stack": bool(self.memory.symbolic_store_invalidates_stack),
                "arenas": [{"name": a.name, "base_va": a.base_va, "size": a.size} for a in self.memory.arenas],
            },
            "node_key": {
                "vpc_expr": self.node_key.vpc_expr.to_dict() if self.node_key.vpc_expr else None,
                "track_rsp_in_ranges": [(int(lo), int(hi)) for lo, hi in self.node_key.track_rsp_in_ranges],
                "track_rsp_always": bool(self.node_key.track_rsp_always),
                "hash_call_stack": bool(self.node_key.hash_call_stack),
                "key_exprs": [e.to_dict() for e in self.node_key.key_exprs],
                "dispatcher_ranges": [(int(lo), int(hi)) for lo, hi in self.node_key.dispatcher_ranges],
                "dispatcher_stack_window": int(self.node_key.dispatcher_stack_window),
                "dispatcher_stack_value_ranges": [
                    (int(lo), int(hi)) for lo, hi in self.node_key.dispatcher_stack_value_ranges
                ],
                "hash_regs_in_ranges": [(int(lo), int(hi)) for lo, hi in self.node_key.hash_regs_in_ranges],
                "custom_key_fn": self.node_key.custom_key_fn,
            },
            "call_boundary": {
                "entry_end_va": int(self.call_boundary.entry_end_va),
                "internal_ranges": [(int(lo), int(hi)) for lo, hi in self.call_boundary.internal_ranges],
                "external_ranges": [(int(lo), int(hi)) for lo, hi in self.call_boundary.external_ranges],
                "auto_inline_max_insns": int(self.call_boundary.auto_inline_max_insns),
                "noop_vas": [int(v) for v in self.call_boundary.noop_vas],
                "noreturn_vas": [int(v) for v in self.call_boundary.noreturn_vas],
                "defer_vas": [int(v) for v in self.call_boundary.defer_vas],
                "callee_effects": callee_effects_dict,
                "site_effects": site_effects_dict,
                "force_succ": {
                    int(k): (int(v) if isinstance(v, int) else [int(x) for x in v])
                    for k, v in self.call_boundary.force_succ.items()
                },
                "stack_out_param_sync_bytes": int(self.call_boundary.stack_out_param_sync_bytes),
                "auto_noop_security_cookie": bool(self.call_boundary.auto_noop_security_cookie),
                "speculative_indirect_tail_calls": bool(self.call_boundary.speculative_indirect_tail_calls),
                "max_inferred_call_arity": int(self.call_boundary.max_inferred_call_arity),
                "volatile_clobber_policy": _validate_volatile_clobber_policy(
                    self.call_boundary.volatile_clobber_policy
                ),
                "custom_call_fn": self.call_boundary.custom_call_fn,
            },
            "budgets": {
                "max_nodes": int(self.budgets.max_nodes),
                "max_nodes_per_va": int(self.budgets.max_nodes_per_va),
                "max_node_revisits": int(self.budgets.max_node_revisits),
                "max_node_splits": int(self.budgets.max_node_splits),
                "max_concrete_loop_iters": int(self.budgets.max_concrete_loop_iters),
            },
            "indirect": {
                "finite_domain": bool(self.indirect.finite_domain),
                "image_loads_in_walk": bool(self.indirect.image_loads_in_walk),
                "max_rounds": int(self.indirect.max_rounds),
                "use_smt": bool(self.indirect.use_smt),
                "smt_timeout_ms": int(self.indirect.smt_timeout_ms),
                "smt_max_blocks": int(self.indirect.smt_max_blocks),
                "max_refine_blocks": int(self.indirect.max_refine_blocks),
                "recover_rsp_on_resume": bool(self.indirect.recover_rsp_on_resume),
                "recover_regs": bool(self.indirect.recover_regs),
                "refine_fold_luts": bool(self.indirect.refine_fold_luts),
            },
            "post_opt": {
                "level": self.post_opt.level,
                "pipeline": self.post_opt.pipeline,
                "run_cobra_mba": bool(self.post_opt.run_cobra_mba),
                "fold_luts_before_gvn": bool(self.post_opt.fold_luts_before_gvn),
                "attach_dynamic_arena_accesses": bool(self.post_opt.attach_dynamic_arena_accesses),
                "keep_site_bundles": bool(self.post_opt.keep_site_bundles),
            },
        }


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
        probe_resume_ir_state: bool = True,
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
            probe_resume_ir_state=probe_resume_ir_state,
        )
        self._consumed = True
        return res


@dataclass(frozen=True)
class ConcolicResult:
    ir: "LiftedIR"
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
    unknown_apis: Tuple[UnknownApiDiagnostic, ...] = ()
    resolved_indirect: Dict[int, list[int]] = field(default_factory=dict)
    walk_profile: Optional[ConcolicWalkProfile] = None
    dirty_blocks: Tuple[str, ...] = ()
    session: Optional[ConcolicSession] = field(default=None, repr=False, compare=False)

    def diagnose_sites(
        self,
        *,
        overlay: Optional["OverlayMap"] = None,
        site_id: int = 0,
    ) -> list[IndirectSiteBlocker]:
        """Classify why open `@karyo.jump_indirect`/`@karyo.call_indirect` sites in `self.ir` stalled."""
        return self.ir.diagnose_indirect_sites(overlay=overlay, site_id=site_id)

    def diagnose_walk(self, *, max_hot: int = 5) -> str:
        """Concise human-readable summary of budget hits, NodeKey explosion dimensions, and second-VM VIP hints."""
        wp = self.walk_profile
        lines = [
            f"walk: nodes={self.nodes_emitted} live={wp.total_live_nodes if wp else self.unique_nodes} "
            f"vstates={self.unique_vstates} widens={self.merge_widens} exits={self.vm_exits}"
        ]
        if wp and wp.budget_hit:
            va_s = f" @ 0x{wp.budget_hit_va:x}" if wp.budget_hit_va else ""
            lines.append(f"budget_hit: {wp.budget_hit}{va_s}")
        if self.first_vip_lost_va or self.first_rsp_lost_va:
            lost = []
            if self.first_vip_lost_va:
                lost.append(f"vip_lost=0x{self.first_vip_lost_va:x}")
            if self.first_rsp_lost_va:
                lost.append(f"rsp_lost=0x{self.first_rsp_lost_va:x}")
            lines.append("state_loss: " + ", ".join(lost))
        if wp:
            for hv in [h for h in wp.hot_vas if h.node_count > 1 or h.total_revisits > 0][: max(0, max_hot)]:
                dims = ", ".join(f"{k}={v}" for k, v in sorted(hv.key_dim_counts.items(), key=lambda kv: (-kv[1], kv[0])))
                parts = [f"0x{hv.va:x}: nodes={hv.node_count}"]
                if hv.total_revisits:
                    parts.append(f"revisits={hv.total_revisits}")
                if hv.dominant_key_dim:
                    parts.append(f"driver={hv.dominant_key_dim}")
                if dims:
                    parts.append(f"dims=({dims})")
                if hv.out_of_image_vpc_nodes:
                    samps = ", ".join(f"0x{v:x}" for v in hv.sample_vpcs)
                    parts.append(f"out_of_image_vpc={hv.out_of_image_vpc_nodes}/{hv.node_count} [{samps}]")
                elif hv.zero_vpc_nodes == hv.node_count and (hv.total_revisits > 0 or hv.max_splits > 0):
                    parts.append("vpc=0_all")
                lines.append("hot_va: " + " ".join(parts))
            for lh in wp.loop_headers:
                if lh.candidate_vips:
                    lines.append(
                        f"candidate_vip @ 0x{lh.va:x}: widened mapped VAs in {list(lh.candidate_vips)} "
                        f"while vpc stayed constant (revisits={lh.revisit_count})"
                    )
        return "\n".join(lines)

    def resume(
        self,
        *,
        config: Optional[ConcolicConfig] = None,
        resume_ir: Optional["LiftedIR"] = None,
        site_targets: Optional[Dict[Union[int, str], Sequence[int]]] = None,
        prune_dead_sites: Optional[Iterable[int]] = None,
        overlay: Optional["OverlayMap"] = None,
        probe_resume_ir_state: bool = True,
    ) -> "ConcolicResult":
        if self.session is None:
            raise ValueError("ConcolicResult does not carry an active ConcolicSession")
        return self.session.resume(
            config=config,
            resume_ir=resume_ir,
            site_targets=site_targets,
            prune_dead_sites=prune_dead_sites,
            overlay=overlay,
            probe_resume_ir_state=probe_resume_ir_state,
        )


def cobra_simplify(
    expr: str,
    *,
    bitwidth: int = 64,
    verify_smt: bool = True,
    max_vars: int = 16,
    smt_timeout_ms: int = 1500,
) -> CoBRAResult:
    """Simplify a standalone MBA expression string via Trail of Bits' CoBRA + Bitwuzla proof."""
    return _native.cobra_simplify_expr(expr, bitwidth, bool(verify_smt), max_vars, smt_timeout_ms)


def lookup_win32_api(name: str) -> Optional[Win32ApiSig]:
    """Look up a Win32/WDK/NTDLL/CRT API signature in Karyo's generated ABI database."""
    return _native.lookup_win32_api(name)


def load_pass_plugin(path: Union[str, os.PathLike[str]]) -> PassPluginInfo:
    """Load an LLVM 19 NewPM pass plugin `.so` so its passes compose natively inside `run_passes(...)`."""
    return _native.load_pass_plugin(os.fspath(path))


def loaded_pass_plugins() -> list[PassPluginInfo]:
    """Return metadata for all loaded native LLVM pass plugins in load order."""
    return list(_native.loaded_pass_plugins())
