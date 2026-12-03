"""Function-level disassembly, CFG, lifting, emulation, and concolic exploration."""


from __future__ import annotations

import copy
import json
import re as _re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

from ._native_loader import _native
from . import z3 as _z3_mod
from .overlay import OverlayMap
from .passes import CustomPass, PassSpec, format_pipeline
from .types import (
    BasicBlock,
    BreakpointHit,
    CallBoundarySpec,
    CallEffect,
    CFG,
    CoBRAResult,
    ConcolicConfig,
    ConcolicPlace,
    ConcolicRetSite,
    ConcolicResult,
    ConcolicStateProxy,
    ConcolicUnresolvedSite,
    DifferentialTestResult,
    DispatcherInfo,
    EmulationResult,
    ExperimentDiff,
    IndirectResolveResult,
    InputCase,
    IRBasicBlock,
    IRInstruction,
    IRMetrics,
    IRValue,
    JumpIndirectSiteInfo,
    MemoryArena,
    MemWriteEvent,
    NodeKeySpec,
    PatchedFunctionRecord,
    PatchReport,
    PDataEntry,
    StateExpr,
    TriageEntry,
    cobra_simplify,
)


from .ir import LiftedIR


class Function:
    """OOP handle representing a function inside a Karyo Project."""

    def __init__(self, project: "Project", va: int, name: str, size_hint: int = 0, source: str = ""):
        self._project = project
        self.va = va
        self.name = name
        self.size_hint = size_hint
        self.source = source

    @property
    def overlay(self) -> OverlayMap:
        loaded = _native.ws_load_overlay(self._project._handle, self.va, "")
        if loaded is not None:
            return OverlayMap(loaded)
        return self._project.overlay

    def save_overlay(self, overlay: OverlayMap) -> None:
        _native.ws_save_overlay(self._project._handle, self.va, overlay._handle)

    def disasm(self, max_insns: int = 64, overlay: Optional[OverlayMap] = None) -> List[Dict[str, Any]]:
        ov_handle = overlay._handle if overlay is not None else None
        return _native.project_disasm(self._project._handle, self.va, max_insns, ov_handle)

    def cfg(
        self,
        overlay: Optional[OverlayMap] = None,
        extra_edges: Optional[Dict[int, List[int]]] = None,
        max_blocks: int = 4096,
    ) -> CFG:
        ov_handle = overlay._handle if overlay is not None else None
        raw = _native.project_build_cfg(
            self._project._handle, self.va, ov_handle, extra_edges, max_blocks
        )
        blocks = {b["start_va"]: BasicBlock(**b) for b in raw["blocks"]}
        return CFG(
            entry_va=raw["entry_va"],
            blocks=blocks,
            unresolved_indirect_blocks=raw["unresolved_indirect_blocks"],
            truncated=bool(raw.get("truncated", False)),
            reachable_leaders=int(raw.get("reachable_leaders", len(blocks))),
        )

    def lift(
        self,
        overlay: Optional[OverlayMap] = None,
        opt_pipeline: Union[str, Iterable[Union[str, PassSpec]]] = "mem2reg,instcombine,dce",
        eliminate_dead_flags: bool = True,
        promote_registers: bool = True,
        fold_overlay: bool = True,
        raw_state_abi: bool = False,
        extra_edges: Optional[Dict[int, List[int]]] = None,
        max_blocks: int = 4096,
    ) -> LiftedIR:
        ov_handle = overlay._handle if overlay is not None else None
        pipe = format_pipeline(opt_pipeline)
        mod_handle = _native.project_lift_function(
            self._project._handle,
            self.va,
            ov_handle,
            eliminate_dead_flags,
            promote_registers,
            fold_overlay,
            raw_state_abi,
            pipe,
            extra_edges,
            max_blocks,
        )
        return LiftedIR(mod_handle, project=self._project, va=self.va)

    def load_ir(self, ref: str = "") -> Optional[LiftedIR]:
        mod_handle = _native.ws_load_ir(self._project._handle, self.va, ref)
        if mod_handle is None:
            return None
        return LiftedIR(mod_handle, project=self._project, va=self.va)

    def replace_ir(self, ir: Union[LiftedIR, str]) -> LiftedIR:
        """Replace this function's IR in the current experiment/workspace with a modified LiftedIR or IR string."""
        if isinstance(ir, str):
            mod_handle = _native.module_from_ir(ir, self._project.arch, int(self.va))
        else:
            mod_handle = ir._handle
        ok, err = _native.module_verify(mod_handle)
        if not ok:
            raise ValueError(f"replace_ir received invalid LLVM IR: {err}")
        _native.ws_save_ir(self._project._handle, self.va, mod_handle)
        return LiftedIR(mod_handle, project=self._project, va=self.va)

    def compile_coff(self, out_path: Optional[Union[str, Path]] = None) -> bytes:
        ir = self.load_ir() or self.lift()
        return ir.emit_coff(out_path)

    def resolve_indirect_jumps(
        self,
        overlay: Optional[OverlayMap] = None,
        opt_pipeline: Union[str, Iterable[Union[str, PassSpec]]] = "mem2reg,instcombine,dce",
        max_iters: int = 4,
        max_targets: int = 32,
    ) -> IndirectResolveResult:
        ov_handle = overlay._handle if overlay is not None else None
        pipe = format_pipeline(opt_pipeline)
        raw = _native.project_resolve_indirect_jumps(
            self._project._handle, self.va, ov_handle, pipe, max_iters, max_targets
        )
        raw_cfg = raw["cfg"]
        blocks = {b["start_va"]: BasicBlock(**b) for b in raw_cfg["blocks"]}
        cfg = CFG(
            entry_va=raw_cfg["entry_va"],
            blocks=blocks,
            unresolved_indirect_blocks=raw_cfg["unresolved_indirect_blocks"],
            truncated=bool(raw_cfg.get("truncated", False)),
            reachable_leaders=int(raw_cfg.get("reachable_leaders", len(blocks))),
        )
        ir = LiftedIR(raw["module"], project=self._project, va=self.va)
        res_edges = {int(k): list(v) for k, v in raw["resolved_edges"].items()}
        diagnostics = {int(k): dict(v) for k, v in raw.get("diagnostics", {}).items()}
        reasons: Dict[int, str] = {}
        for sva, d in diagnostics.items():
            reasons[sva] = str(d.get("status", "unresolved_indirect_branch"))
        for rva, tgts in res_edges.items():
            reasons.setdefault(rva, "resolved" if tgts else "no_feasible_targets")
        for uva in cfg.unresolved_indirect_blocks:
            reasons.setdefault(uva, "unresolved_indirect_branch")
        return IndirectResolveResult(
            cfg=cfg,
            ir=ir,
            resolved_edges=res_edges,
            iterations=raw["iterations"],
            reasons=reasons,
            diagnostics=diagnostics,
        )

    def emulate(
        self,
        regs: Optional[Dict[str, int]] = None,
        stop_va: Optional[int] = None,
        max_insns: int = 100000,
        snapshot_ranges: Optional[List[tuple[int, int]]] = None,
        overlay: Optional[OverlayMap] = None,
        record_trace: bool = True,
        stack_args: Optional[Sequence[int]] = None,
        stub_iat: bool = False,
        map_teb_peb: bool = True,
        stack_base_override: Optional[int] = None,
        watch_write_ranges: Optional[Sequence[tuple[int, int]]] = None,
        max_write_events: int = 4096,
        stop_after_indirect_jumps: int = 0,
        break_on_pcs: Optional[Sequence[int]] = None,
        watch_pcs: Optional[Sequence[int]] = None,
        max_bp_hits: int = 256,
        capture_write_regs: bool = False,
    ) -> EmulationResult:
        return self._project.emulate(
            self.va,
            regs=regs,
            stop_va=stop_va,
            max_insns=max_insns,
            snapshot_ranges=snapshot_ranges,
            overlay=overlay,
            record_trace=record_trace,
            stack_args=stack_args,
            stub_iat=stub_iat,
            map_teb_peb=map_teb_peb,
            stack_base_override=stack_base_override,
            watch_write_ranges=watch_write_ranges,
            max_write_events=max_write_events,
            stop_after_indirect_jumps=stop_after_indirect_jumps,
            break_on_pcs=break_on_pcs,
            watch_pcs=watch_pcs,
            max_bp_hits=max_bp_hits,
            capture_write_regs=capture_write_regs,
        )

    def verify_by_emulation(
        self,
        candidate: Optional[Union[LiftedIR, str, Path]] = None,
        inputs: Optional[Sequence[InputCase]] = None,
        use_raw_state_shim: bool = False,
        stub_iat: bool = True,
        max_insns: int = 100000,
    ) -> DifferentialTestResult:
        """Relocated-PE emulation equivalence test comparing this function against `candidate`
        (a `LiftedIR`, a patched PE path on disk, or `None` to use the workspace's staged IR).
        Because `PEPatcher` links & relocates `candidate` into a full PE image before running
        Unicorn, `.data`/`.rdata` globals, switch tables, helper calls, and IAT thunks all work."""
        cand_handle = None
        patched_path = ""
        if isinstance(candidate, LiftedIR):
            cand_handle = candidate._handle
        elif isinstance(candidate, (str, Path)):
            patched_path = str(candidate)
        elif candidate is not None:
            raise TypeError("candidate must be LiftedIR, str/Path to patched PE, or None")

        native_cases = [ic.to_native_dict() for ic in inputs] if inputs is not None else None
        raw = _native.project_verify_by_emulation(
            self._project._handle,
            self.va,
            native_cases,
            cand_handle,
            patched_path,
            1 if use_raw_state_shim else 0,
            1 if stub_iat else 0,
            max_insns,
        )
        return DifferentialTestResult(**raw)

    def show_disassembly(
        self,
        *,
        max_insns: int = 64,
        mode: str = "linear",
        show_bytes: bool = True,
        overlay: Optional[OverlayMap] = None,
    ) -> str:
        return self._project.show_disassembly(
            self.va, max_insns=max_insns, mode=mode, show_bytes=show_bytes, overlay=overlay
        )

    def explore_concolic(
        self,
        config: Optional[ConcolicConfig] = None,
        *,
        vpc_expr: Optional[StateExpr] = None,
        arenas: Sequence[MemoryArena] = (),
        overlay: Optional[OverlayMap] = None,
        resume_from: Optional[ConcolicResult] = None,
        resume_ir: Optional[LiftedIR] = None,
        **kwargs,
    ) -> ConcolicResult:
        cfg = copy.deepcopy(config) if config is not None else ConcolicConfig()
        if cfg.entry_va == 0:
            cfg.entry_va = self.va
        if vpc_expr is not None:
            cfg.node_key.vpc_expr = vpc_expr
        if arenas:
            cfg.arenas = arenas
        for k, v in kwargs.items():
            if not hasattr(cfg, k):
                raise TypeError(f"explore_concolic() got an unexpected keyword argument {k!r}")
            setattr(cfg, k, v)
        if self._project.arch == "x86":
            if cfg.stack_base == 0x5000000F0000:
                cfg.stack_base = 0x500F0000
            if cfg.stack_top == 0x500000100000:
                cfg.stack_top = 0x50100000
            if cfg.sentinel_va == 0x500000FFFF:
                cfg.sentinel_va = 0x5000FFFF
        return self._project.explore_concolic(
            cfg, overlay=overlay, resume_from=resume_from, resume_ir=resume_ir
        )


