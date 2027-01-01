"""Function-level disassembly, CFG, lifting, emulation, and concolic exploration."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Union

if TYPE_CHECKING:
    from .project import Project
    from .ttd import TtdSession, Win32EnvConfig

from ._native_loader import _native
from .ir import LiftedIR
from .overlay import OverlayMap
from .passes import PassSpec, format_pipeline
from .types import (
    CFG,
    ConcolicConfig,
    ConcolicResult,
    DifferentialTestResult,
    EmulationResult,
    FuncAbi,
    IndirectResolveResult,
    InputCase,
    MemoryArena,
    StateExpr,
)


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
        loaded = self._project._handle.load_overlay(self.va, "")
        if loaded is not None:
            return OverlayMap(loaded)
        return self._project.overlay

    def save_overlay(self, overlay: OverlayMap) -> None:
        self._project._handle.save_overlay(self.va, overlay._handle)

    def disasm(self, max_insns: int = 64, overlay: Optional[OverlayMap] = None) -> List[Dict[str, Any]]:
        ov_handle = overlay._handle if overlay is not None else None
        return self._project._handle.disasm(self.va, max_insns, ov_handle)

    def cfg(
        self,
        overlay: Optional[OverlayMap] = None,
        extra_edges: Optional[Dict[int, List[int]]] = None,
        max_blocks: int = 4096,
    ) -> CFG:
        ov_handle = overlay._handle if overlay is not None else None
        return self._project._handle.build_cfg(self.va, ov_handle, extra_edges, max_blocks)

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
        abi: Optional[FuncAbi] = None,
        stack_param: bool = False,
    ) -> LiftedIR:
        ov_handle = overlay._handle if overlay is not None else None
        mod_handle = self._project._handle.lift_function(
            self.va,
            ov_handle,
            eliminate_dead_flags,
            promote_registers,
            fold_overlay,
            raw_state_abi,
            format_pipeline(opt_pipeline),
            extra_edges,
            max_blocks,
            abi,
            stack_param,
        )
        return LiftedIR(mod_handle, project=self._project, va=self.va)

    def load_ir(self, ref: str = "") -> Optional[LiftedIR]:
        mod_handle = self._project._handle.load_ir(self.va, ref)
        if mod_handle is None:
            return None
        return LiftedIR(mod_handle, project=self._project, va=self.va)

    def replace_ir(self, ir: Union[LiftedIR, str]) -> LiftedIR:
        """Replace this function's IR in the current experiment/workspace with a modified LiftedIR or IR string."""
        if isinstance(ir, str):
            mod_handle = _native.LiftedModule.from_ir(ir, self._project.arch, int(self.va))
        else:
            mod_handle = ir._handle.clone()
        ok, err = mod_handle.verify()
        if not ok:
            raise ValueError(f"replace_ir received invalid LLVM IR: {err}")
        self._project._handle.save_ir(self.va, mod_handle)
        return LiftedIR(mod_handle, project=self._project, va=self.va)

    def compile_coff(
        self,
        out_path: Optional[Union[str, Path]] = None,
        *,
        allow_preview: bool = False,
        embed_const_overlay: Optional[OverlayMap] = None,
    ) -> bytes:
        ir = self.load_ir() or self.lift()
        return ir.emit_coff(
            out_path, allow_preview=allow_preview, embed_const_overlay=embed_const_overlay
        )

    def resolve_indirect_jumps(
        self,
        overlay: Optional[OverlayMap] = None,
        opt_pipeline: Union[str, Iterable[Union[str, PassSpec]]] = "mem2reg,instcombine,dce",
        max_iters: int = 4,
        max_targets: int = 32,
    ) -> IndirectResolveResult:
        ov_handle = overlay._handle if overlay is not None else None
        rep = self._project._handle.resolve_indirect_jumps(
            self.va, ov_handle, format_pipeline(opt_pipeline), max_iters, max_targets
        )
        cfg = rep.cfg
        ir = LiftedIR(rep.module, project=self._project, va=self.va)
        res_edges = rep.resolved_edges
        diagnostics = rep.diagnostics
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
            iterations=rep.iterations,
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
        cpuid: Optional[Dict[Union[int, tuple[int, int]], Sequence[int]]] = None,
        protect_ranges: Optional[Sequence[tuple[int, int, str]]] = None,
        watch_read_ranges: Optional[Sequence[tuple[int, int]]] = None,
        max_read_events: int = 4096,
        capture_read_regs: bool = False,
        stack_size: Optional[int] = None,
        pc_hooks: Optional[Any] = None,
        win32_env: Optional[Union[bool, Win32EnvConfig]] = None,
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
            cpuid=cpuid,
            protect_ranges=protect_ranges,
            watch_read_ranges=watch_read_ranges,
            max_read_events=max_read_events,
            capture_read_regs=capture_read_regs,
            stack_size=stack_size,
            pc_hooks=pc_hooks,
            win32_env=win32_env,
        )

    def record_ttd(
        self,
        *,
        regs: Optional[Dict[str, int]] = None,
        stop_va: Optional[int] = None,
        max_insns: int = 2000000,
        overlay: Optional[OverlayMap] = None,
        stack_args: Optional[Sequence[int]] = None,
        stub_iat: bool = False,
        map_teb_peb: bool = True,
        stack_base_override: Optional[int] = None,
        stack_size: Optional[int] = None,
        break_on_pcs: Optional[Sequence[int]] = None,
        break_on_pc_hits: Optional[Sequence[Any]] = None,
        watch_pcs: Optional[Sequence[int]] = None,
        max_bp_hits: int = 256,
        input_case: Optional[InputCase] = None,
        cpuid: Optional[Dict[Union[int, tuple[int, int]], Sequence[int]]] = None,
        protect_ranges: Optional[Sequence[tuple[int, int, str]]] = None,
        pc_hooks: Optional[Any] = None,
        win32_env: Optional[Union[bool, Win32EnvConfig]] = None,
        checkpoint_interval: int = 50000,
        max_memory_mb: int = 512,
        concrete_tsc_base: int = 1 << 24,
        concrete_tsc_stride: int = 100,
        rdrand_seed: int = 0x517CC1B727220A95,
        compress_checkpoints: bool = True,
        index_reads: bool = False,
    ) -> TtdSession:
        """Record a native Unicorn Time-Travel Debugging (TTD) session starting at this function."""
        return self._project.record_ttd(
            self.va,
            regs=regs,
            stop_va=stop_va,
            max_insns=max_insns,
            overlay=overlay,
            stack_args=stack_args,
            stub_iat=stub_iat,
            map_teb_peb=map_teb_peb,
            stack_base_override=stack_base_override,
            stack_size=stack_size,
            break_on_pcs=break_on_pcs,
            break_on_pc_hits=break_on_pc_hits,
            watch_pcs=watch_pcs,
            max_bp_hits=max_bp_hits,
            input_case=input_case,
            cpuid=cpuid,
            protect_ranges=protect_ranges,
            pc_hooks=pc_hooks,
            win32_env=win32_env,
            checkpoint_interval=checkpoint_interval,
            max_memory_mb=max_memory_mb,
            concrete_tsc_base=concrete_tsc_base,
            concrete_tsc_stride=concrete_tsc_stride,
            rdrand_seed=rdrand_seed,
            compress_checkpoints=compress_checkpoints,
            index_reads=index_reads,
        )

    def verify_by_emulation(
        self,
        candidate: Optional[Union[LiftedIR, str, Path]] = None,
        inputs: Optional[Sequence[InputCase]] = None,
        use_raw_state_shim: bool = False,
        stub_iat: bool = True,
        max_insns: int = 100000,
        overlay: Optional[OverlayMap] = None,
        cpuid: Optional[Dict[Union[int, tuple[int, int]], Sequence[int]]] = None,
    ) -> DifferentialTestResult:
        """Relocated-PE emulation equivalence test comparing this function against `candidate`
        (a `LiftedIR`, a patched PE path on disk, or `None` to use the workspace's staged IR).
        Supports both PE-backed and `from_raw_code` projects, and accepts an optional `overlay`
        for post-startup runtime memory state and `cpuid` overrides."""
        cand_handle = None
        patched_path = ""
        if isinstance(candidate, LiftedIR):
            cand_handle = candidate._handle
        elif isinstance(candidate, (str, Path)):
            patched_path = str(candidate)
        elif candidate is not None:
            raise TypeError("candidate must be LiftedIR, str/Path to patched PE, or None")

        return self._project._handle.verify_by_emulation(
            self.va,
            inputs,
            cand_handle,
            patched_path,
            bool(use_raw_state_shim),
            bool(stub_iat),
            max_insns,
            overlay._handle if overlay is not None else None,
            cpuid,
        )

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
        **kwargs: Any,
    ) -> ConcolicResult:
        if config is not None:
            cfg = dataclasses.replace(
                config,
                fork_policy=dataclasses.replace(config.fork_policy),
                memory=dataclasses.replace(config.memory),
                node_key=dataclasses.replace(config.node_key),
                call_boundary=dataclasses.replace(config.call_boundary),
                budgets=dataclasses.replace(config.budgets),
                indirect=dataclasses.replace(config.indirect),
                post_opt=dataclasses.replace(config.post_opt),
            )
        else:
            cfg = ConcolicConfig()
        if cfg.entry_va == 0:
            cfg.entry_va = self.va
        if vpc_expr is not None:
            cfg.node_key.vpc_expr = vpc_expr
        if arenas:
            cfg.memory.arenas = arenas
        valid_fields = {f.name for f in dataclasses.fields(ConcolicConfig)}
        for k, v in kwargs.items():
            if k not in valid_fields:
                raise TypeError(f"explore_concolic() got an unexpected keyword argument {k!r}")
            setattr(cfg, k, v)
        return self._project.explore_concolic(cfg, overlay=overlay)
