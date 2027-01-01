"""OOP Python API for Karyo backed by the in-process C++20 engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union
import warnings

from ._native_loader import _native
from .experiment import Experiment
from .function import Function
from .ir import LiftedIR
from .overlay import OverlayMap
from .trace import (
    CaptureSpec,
    ConcreteForkOracle,
    InjectSpec,
    TraceLiftResult,
    TraceObservationReport,
    TraceSnapshot,
    TraceStopSpec,
    _to_native_branch_policy,
    _to_native_capture,
    _to_native_inject,
    _to_native_mem_policy,
    _to_native_stop,
)
from .ttd import TtdSession, Win32EnvConfig
from .types import (
    CallEffect,
    ConcolicConfig,
    ConcolicResult,
    ConcolicSession,
    DifferentialTestResult,
    EmulationResult,
    ExperimentDiff,
    FunctionSummary,
    InputCase,
    PatchReport,
    PDataCalleeInfo,
    PDataEntry,
    StaticCallGraph,
    TriageEntry,
)


class Project:
    """Top-level OOP Karyo Project wrapping a Windows PE binary and SQLite workspace."""

    def __init__(self, handle: Any):
        self._handle = handle

    @property
    def arch(self) -> str:
        return self._handle.arch

    @property
    def image_base(self) -> int:
        return self._handle.image_base

    @property
    def entry_point(self) -> int:
        return self._handle.entry_point

    @property
    def security_cookie_va(self) -> Optional[int]:
        return self._handle.security_cookie_va

    @property
    def path(self) -> str:
        return self._handle.path

    @property
    def sha256(self) -> str:
        return self._handle.sha256

    @property
    def workspace_dir(self) -> str:
        return self._handle.workspace_dir

    @property
    def sections(self) -> List[Dict[str, Any]]:
        return self._handle.sections

    @property
    def imports(self) -> List[Dict[str, Any]]:
        return self._handle.imports

    @property
    def exports(self) -> List[Dict[str, Any]]:
        return self._handle.exports

    @property
    def pdata_entries(self) -> List[PDataEntry]:
        return self._handle.pdata_entries

    @property
    def overlay(self) -> OverlayMap:
        return OverlayMap(self._handle.base_overlay())

    def read_bytes(
        self,
        va: int,
        size: int,
        *,
        const_only: bool = False,
        overlay: Optional[OverlayMap] = None,
    ) -> bytes:
        """Read `size` bytes at `va` from the project overlay (or `overlay`), raising KeyError if unmapped."""
        ov = overlay if overlay is not None else self.overlay
        return ov.read_bytes(va, size, const_only=const_only)

    @property
    def functions(self) -> List[Function]:
        return [Function(self, **f) for f in self._handle.functions]

    def func(self, va_or_name: Union[int, str]) -> Function:
        if isinstance(va_or_name, int):
            for f in self.functions:
                if f.va == va_or_name:
                    return f
            return Function(self, va_or_name, f"sub_{va_or_name:x}", 0, "user")
        for f in self.functions:
            if f.name == va_or_name:
                return f
        raise KeyError(f"Function not found: {va_or_name}")

    def func_containing(self, va: int) -> Optional[Function]:
        """Return the Function whose `.pdata` range or discovered `size_hint` contains `va`, or None."""
        target = int(va)
        for pd in self.pdata_entries:
            if pd.start_va <= target < pd.end_va:
                for f in self.functions:
                    if f.va == pd.start_va:
                        return f
                return Function(
                    self,
                    va=pd.start_va,
                    name=f"sub_{pd.start_va:x}",
                    size_hint=pd.end_va - pd.start_va,
                    source="pdata",
                )
        for f in self.functions:
            if f.size_hint > 0 and f.va <= target < f.va + f.size_hint:
                return f
        return None

    def add_function(self, va: int, name: Optional[str] = None, size_hint: int = 0) -> Function:
        """Register a function VA in the workspace so it appears in `functions` and `triage()`."""
        self._handle.add_function(int(va), name or "", int(size_hint))
        return self.func(int(va))

    def triage(
        self,
        limit: int = 20,
        *,
        vas: Optional[Sequence[int]] = None,
        min_cc: int = 0,
        section: Optional[str] = None,
    ) -> List[TriageEntry]:
        """Rank functions by obfuscation score, optionally registering/filtering `vas`, `min_cc`, or `section`."""
        if vas is not None:
            existing = {f.va for f in self.functions}
            for v in vas:
                if int(v) not in existing:
                    self.add_function(int(v))
            entries = self._handle.triage(max(len(self.functions), limit))
            va_set = {int(v) for v in vas}
            entries = [e for e in entries if e.va in va_set]
        else:
            fetch = limit if (min_cc <= 0 and section is None) else max(limit, len(self.functions))
            entries = self._handle.triage(fetch)
        if min_cc > 0:
            entries = [e for e in entries if e.cyclomatic_complexity >= min_cc]
        if section is not None:
            sec = next((s for s in self.sections if s["name"] == section), None)
            if sec is None:
                return []
            lo, hi = sec["va"], sec["va"] + max(sec["virtual_size"], sec["raw_size"])
            entries = [e for e in entries if lo <= e.va < hi]
        return entries[:limit]

    @property
    def branch(self) -> str:
        return self._handle.current_branch

    @property
    def head(self) -> str:
        return self._handle.head_commit

    @property
    def branches(self) -> List[str]:
        return self._handle.branches

    def history(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self._handle.history(limit)

    def experiment(self, name: str) -> Experiment:
        return Experiment(self, name)

    def checkout(self, ref: str) -> None:
        self._handle.checkout(ref)

    def diff(self, fn: Union[int, Function], from_ref: str = "HEAD", to_ref: str = "") -> ExperimentDiff:
        va = fn.va if isinstance(fn, Function) else int(fn)
        return self._handle.diff_function(va, from_ref, to_ref)

    def _resolve_va(self, va_or_fn: Union[int, str, Function]) -> int:
        if isinstance(va_or_fn, int):
            return va_or_fn
        if isinstance(va_or_fn, Function):
            return va_or_fn.va
        return self.func(va_or_fn).va

    def disasm(
        self,
        va_or_fn: Union[int, str, Function],
        max_insns: int = 64,
        overlay: Optional[OverlayMap] = None,
    ) -> List[Dict[str, Any]]:
        va = self._resolve_va(va_or_fn)
        ov_handle = overlay._handle if overlay is not None else None
        return self._handle.disasm(va, max_insns, ov_handle)

    def disasm_range(
        self,
        start_va: int,
        end_va: int,
        overlay: Optional[OverlayMap] = None,
    ) -> List[Dict[str, Any]]:
        """Linearly disassemble all instructions in `[start_va, end_va)`."""
        insns: List[Dict[str, Any]] = []
        va = int(start_va)
        end = int(end_va)
        while va < end:
            chunk = self.disasm(va, max_insns=64, overlay=overlay)
            if not chunk:
                break
            progressed = False
            for ins in chunk:
                if ins["va"] >= end:
                    break
                insns.append(ins)
                progressed = True
            if not progressed:
                break
            va = insns[-1]["va"] + insns[-1]["length"]
        return insns

    def show_disassembly(
        self,
        va_or_fn: Union[int, str, Function],
        *,
        max_insns: int = 64,
        mode: str = "linear",
        show_bytes: bool = True,
        overlay: Optional[OverlayMap] = None,
    ) -> str:
        va = self._resolve_va(va_or_fn)
        ov_handle = overlay._handle if overlay is not None else None
        return self._handle.show_disassembly(va, max_insns, mode == "cfg", bool(show_bytes), ov_handle)

    def find_bytes(
        self,
        pattern: bytes,
        *,
        section: Optional[str] = None,
        va_range: Optional[tuple[int, int]] = None,
        max_hits: int = 4096,
        overlay: Optional[OverlayMap] = None,
    ) -> List[int]:
        start_va = None
        end_va = None
        if section is not None:
            for s in self.sections:
                if s["name"] == section:
                    start_va = s["va"]
                    end_va = start_va + max(s["virtual_size"], s["raw_size"])
                    break
        if va_range is not None:
            start_va, end_va = va_range
        ov = overlay if overlay is not None else self.overlay
        return ov.find_bytes(pattern, start_va=start_va, end_va=end_va, max_hits=max_hits)

    def find_pattern(
        self,
        pattern: str,
        *,
        section: Optional[str] = None,
        va_range: Optional[tuple[int, int]] = None,
        max_hits: int = 4096,
        overlay: Optional[OverlayMap] = None,
    ) -> List[int]:
        start_va = None
        end_va = None
        if section is not None:
            for s in self.sections:
                if s["name"] == section:
                    start_va = s["va"]
                    end_va = start_va + max(s["virtual_size"], s["raw_size"])
                    break
        if va_range is not None:
            start_va, end_va = va_range
        ov = overlay if overlay is not None else self.overlay
        return ov.find_pattern(pattern, start_va=start_va, end_va=end_va, max_hits=max_hits)

    def emulate(
        self,
        va_or_fn: Union[int, str, Function],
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
        input_case: Optional[InputCase] = None,
        cpuid: Optional[Dict[Union[int, tuple[int, int]], Sequence[int]]] = None,
        protect_ranges: Optional[Sequence[tuple[int, int, str]]] = None,
        watch_read_ranges: Optional[Sequence[tuple[int, int]]] = None,
        max_read_events: int = 4096,
        capture_read_regs: bool = False,
        fast_forward: bool = False,
        break_on_pc_hits: Optional[Sequence[Any]] = None,
        stack_size: Optional[int] = None,
        pc_hooks: Optional[Any] = None,
        win32_env: Optional[Union[bool, Win32EnvConfig]] = None,
    ) -> EmulationResult:
        va = self._resolve_va(va_or_fn)
        ov_handle = overlay._handle if overlay is not None else None
        return self._handle.emulate_function(
            va,
            ov_handle,
            regs,
            stop_va,
            max_insns,
            list(snapshot_ranges) if snapshot_ranges is not None else None,
            record_trace,
            stack_args,
            stub_iat,
            bool(map_teb_peb),
            stack_base_override,
            list(watch_write_ranges) if watch_write_ranges is not None else None,
            max_write_events,
            stop_after_indirect_jumps,
            list(break_on_pcs) if break_on_pcs is not None else None,
            list(watch_pcs) if watch_pcs is not None else None,
            max_bp_hits,
            bool(capture_write_regs),
            input_case,
            cpuid,
            protect_ranges,
            list(watch_read_ranges) if watch_read_ranges is not None else None,
            max_read_events,
            bool(capture_read_regs),
            bool(fast_forward),
            list(break_on_pc_hits) if break_on_pc_hits is not None else None,
            int(stack_size) if stack_size is not None else None,
            pc_hooks,
            win32_env,
        )

    def record_ttd(
        self,
        va_or_fn: Union[int, str, Function],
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
        """Record a native Unicorn Time-Travel Debugging (TTD) session starting at `va_or_fn`."""
        va = self._resolve_va(va_or_fn)
        ov_handle = overlay._handle if overlay is not None else None
        native_sess = self._handle.record_ttd(
            va,
            ov_handle,
            regs,
            stop_va,
            int(max_insns),
            stack_args,
            bool(stub_iat),
            bool(map_teb_peb),
            stack_base_override,
            int(stack_size) if stack_size is not None else None,
            list(break_on_pcs) if break_on_pcs is not None else None,
            list(break_on_pc_hits) if break_on_pc_hits is not None else None,
            list(watch_pcs) if watch_pcs is not None else None,
            int(max_bp_hits),
            input_case,
            cpuid,
            protect_ranges,
            pc_hooks,
            win32_env,
            int(checkpoint_interval),
            int(max_memory_mb),
            int(concrete_tsc_base),
            int(concrete_tsc_stride),
            int(rdrand_seed),
            bool(compress_checkpoints),
            bool(index_reads),
        )
        return TtdSession(native_sess, project=self)

    def capture_trace_snapshot(
        self,
        va_or_fn: Union[int, str, Function],
        *,
        regs: Optional[Dict[str, int]] = None,
        stop_va: Optional[int] = None,
        max_insns: int = 100000,
        snapshot_ranges: Optional[Sequence[tuple[int, int]]] = None,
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
    ) -> TraceSnapshot:
        """Fast-forward concrete execution and capture a `TraceSnapshot` (regs + stack + writable sections)."""
        va = self._resolve_va(va_or_fn)
        ov_handle = overlay._handle if overlay is not None else None
        native_snap = self._handle.capture_trace_snapshot(
            va,
            ov_handle,
            regs,
            stop_va,
            max_insns,
            list(snapshot_ranges) if snapshot_ranges is not None else None,
            stack_args,
            stub_iat,
            bool(map_teb_peb),
            stack_base_override,
            list(break_on_pcs) if break_on_pcs is not None else None,
            list(break_on_pc_hits) if break_on_pc_hits is not None else None,
            list(watch_pcs) if watch_pcs is not None else None,
            max_bp_hits,
            input_case,
            cpuid,
            protect_ranges,
            None,
            int(stack_size) if stack_size is not None else None,
            pc_hooks,
            win32_env,
        )
        return TraceSnapshot(native_snap)

    def trace_observe(
        self,
        snapshot: TraceSnapshot,
        stop: Optional[TraceStopSpec] = None,
        *,
        collect_builtins: bool = True,
        event_mask: int = 0,
        watch_pcs: Optional[Sequence[int]] = None,
        on_event: Optional[Callable[[Any], None]] = None,
        perturbations: Sequence[Any] = (),
        pc_hooks: Optional[Any] = None,
    ) -> TraceObservationReport:
        """Run concrete P-Code observation on `snapshot` using the project's shared P-Code cache."""
        snap_handle = snapshot._handle if isinstance(snapshot, TraceSnapshot) else snapshot
        native_stop = _to_native_stop(stop)
        obs = None
        if event_mask != 0 or watch_pcs is not None:
            obs = _native.TraceObserverSpec()
            obs.event_mask = int(event_mask)
            if watch_pcs is not None:
                obs.watch_pcs = [int(pc) for pc in watch_pcs]
        native_perts = [_to_native_inject(p) for p in perturbations]
        return self._handle.trace_observe(
            snap_handle,
            native_stop,
            obs,
            bool(collect_builtins),
            on_event,
            native_perts,
            pc_hooks,
        )

    def lift_trace(
        self,
        snapshot: TraceSnapshot,
        injects: Sequence[InjectSpec] = (),
        captures: Sequence[CaptureSpec] = (),
        stop: Optional[TraceStopSpec] = None,
        *,
        branch_policy: Union[str, Any] = "warn_and_freeze",
        mem_policy: Union[str, Any] = "track_byte_range",
        optimize_ir: bool = True,
        function_name: str = "trace_slice",
        collect_builtin_observers: bool = False,
        event_mask: int = 0,
        watch_pcs: Optional[Sequence[int]] = None,
        on_event: Optional[Callable[[Any], None]] = None,
        max_tainted_ops: int = 0,
        pc_hooks: Optional[Any] = None,
    ) -> TraceLiftResult:
        """Run lazy-taint symbolic trace slicing on `snapshot`, returning a `!karyo.trace_slice` `LiftedIR`."""
        snap_handle = snapshot._handle if isinstance(snapshot, TraceSnapshot) else snapshot
        opts = _native.TraceLiftOptions()
        opts.injects = [_to_native_inject(x) for x in injects]
        opts.captures = [_to_native_capture(x) for x in captures]
        opts.stop = _to_native_stop(stop)
        opts.branch_policy = _to_native_branch_policy(branch_policy)
        opts.mem_policy = _to_native_mem_policy(mem_policy)
        opts.optimize_ir = bool(optimize_ir)
        opts.function_name = str(function_name)
        opts.collect_builtin_observers = bool(collect_builtin_observers)
        opts.max_tainted_ops = int(max_tainted_ops)
        if pc_hooks is not None:
            opts.pc_hooks = pc_hooks
        if event_mask != 0 or watch_pcs is not None:
            obs = _native.TraceObserverSpec()
            obs.event_mask = int(event_mask)
            if watch_pcs is not None:
                obs.watch_pcs = [int(pc) for pc in watch_pcs]
            opts.observer = obs
        native_res = self._handle.lift_trace(snap_handle, opts, on_event)
        return TraceLiftResult._from_native(native_res)

    def concrete_oracle(
        self, snapshot: TraceSnapshot, *, pc_hooks: Optional[Any] = None
    ) -> ConcreteForkOracle:
        """Create a copy-on-write `ConcreteForkOracle` bound to `snapshot` and the shared P-Code cache."""
        snap_handle = snapshot._handle if isinstance(snapshot, TraceSnapshot) else snapshot
        return ConcreteForkOracle(self._handle.create_concrete_oracle(snap_handle, pc_hooks))

    def _build_concolic_result(
        self,
        rep: Any,
        *,
        config: ConcolicConfig,
        va: int,
    ) -> ConcolicResult:
        ir = LiftedIR(rep.module, project=self, va=va)
        session = (
            ConcolicSession(rep.session, project=self, config=config, va=va, default_ir=ir)
            if rep.session is not None
            else None
        )
        if rep.unknown_apis:
            warnings.warn(
                "\n".join(u.message for u in rep.unknown_apis),
                UserWarning,
                stacklevel=3,
            )
        return ConcolicResult(
            ir=ir,
            nodes_emitted=rep.nodes_emitted,
            unique_vstates=rep.unique_vstates,
            external_calls=rep.external_calls,
            vm_exits=rep.vm_exits,
            merge_widens=rep.merge_widens,
            vip_symbolized=rep.vip_symbolized,
            unique_nodes=rep.unique_nodes,
            fastfails=rep.fastfails,
            split_cap_hits=rep.split_cap_hits,
            revisit_cap_hits=rep.revisit_cap_hits,
            max_nodes_hits=rep.max_nodes_hits,
            first_vip_lost_va=rep.first_vip_lost_va if rep.first_vip_lost_va != 0 else None,
            first_rsp_lost_va=rep.first_rsp_lost_va if rep.first_rsp_lost_va != 0 else None,
            places=rep.places,
            edges=rep.edges,
            unresolved_sites=rep.unresolved_sites,
            jump_indirect_sites=rep.jump_indirect_sites,
            ret_sites=rep.ret_sites,
            unknown_apis=rep.unknown_apis,
            resolved_indirect=rep.resolved_indirect,
            walk_profile=rep.walk_profile,
            dirty_blocks=rep.dirty_blocks,
            session=session,
        )

    def explore_concolic(
        self,
        config: ConcolicConfig,
        *,
        overlay: Optional[OverlayMap] = None,
    ) -> ConcolicResult:
        ov_handle = overlay._handle if overlay is not None else None
        rep = self._handle.explore_concolic(config, ov_handle)
        return self._build_concolic_result(rep, config=config, va=config.entry_va)

    def _resume_concolic(
        self,
        session_handle: Any,
        *,
        config: Optional[ConcolicConfig],
        default_config: ConcolicConfig,
        va: int,
        resume_ir: Optional[LiftedIR] = None,
        site_targets: Optional[Dict[Any, Sequence[int]]] = None,
        prune_dead_sites: Optional[Iterable[int]] = None,
        overlay: Optional[OverlayMap] = None,
        probe_resume_ir_state: bool = True,
    ) -> ConcolicResult:
        ov_handle = overlay._handle if overlay is not None else None
        eff_cfg = config if config is not None else default_config
        rep = self._handle.resume_concolic(
            session_handle,
            eff_cfg,
            resume_ir._handle if resume_ir is not None else None,
            {k: [int(x) for x in v] for k, v in site_targets.items()} if site_targets is not None else None,
            {int(x) for x in prune_dead_sites} if prune_dead_sites is not None else None,
            ov_handle,
            bool(probe_resume_ir_state),
        )
        return self._build_concolic_result(rep, config=eff_cfg, va=va)

    def iat_callee_effects(
        self,
        arities: Optional[Dict[str, int]] = None,
        *,
        scan_thunk_ranges: Optional[Sequence[tuple[int, int]]] = None,
        scan_thunks: bool = True,
        overlay: Optional[OverlayMap] = None,
    ) -> Dict[int, CallEffect]:
        """Build a `VA -> CallEffect` map covering PE IAT synthetic stubs and `jmp [iat_slot]` thunks.

        Returned `CallEffect`s use `__karyo_iat_<Name>` symbols so `patch_binary()` links emitted calls
        directly against the target PE's IAT.
        """
        ov_handle = overlay._handle if overlay is not None else None
        effects: Dict[int, CallEffect] = self._handle.iat_callee_effects(
            arities,
            [(int(lo), int(hi)) for lo, hi in scan_thunk_ranges] if scan_thunk_ranges is not None else None,
            bool(scan_thunks),
            ov_handle,
        )
        unresolved_by_name: Dict[str, tuple[str, List[int]]] = {}
        is_x86 = self.arch == "x86"
        for va, ce in sorted(effects.items()):
            if _native.is_call_effect_abi_resolved(self.arch, ce):
                continue
            api_name = ce.symbol_name.removeprefix("__karyo_iat_")
            status = _native.classify_win32_api_abi(self.arch, api_name)
            if status == "known":
                continue
            entry = unresolved_by_name.get(api_name)
            if entry is None:
                unresolved_by_name[api_name] = (status, [va])
            else:
                entry[1].append(va)
        if unresolved_by_name:
            items = sorted(unresolved_by_name.items())
            preview = ", ".join(f"{nm} ({'/'.join(f'0x{v:x}' for v in vas)})" for nm, (_, vas) in items[:5])
            if len(items) > 5:
                preview += f", ... (+{len(items) - 5} more)"
            sample_name, (sample_status, sample_vas) = items[0]
            all_x86_cleanup_only = all(st == "x86_cleanup_only" for _, (st, _) in items)
            if all_x86_cleanup_only:
                reason = "Exact parameter count is not in win32_abi_db (only x86 stack cleanup bytes are known)"
            else:
                reason = "Incomplete or missing API ABI in win32_abi_db"
            if len(sample_vas) == 1:
                assign_expr = f"effects[0x{sample_vas[0]:x}] = "
            else:
                vas_tuple = ", ".join(f"0x{v:x}" for v in sample_vas)
                assign_expr = f"for va in ({vas_tuple}): effects[va] = "
            if is_x86 and sample_status == "not_found":
                hint = (
                    f"Override {assign_expr}CallEffect(symbol_name='__karyo_iat_{sample_name}', "
                    f"arity=<N>, stdcall_pop_bytes=<4*N>, calling_conv='stdcall'|'fastcall'|'cdecl', is_noreturn=False)."
                )
            else:
                hint = (
                    f"Pass arities={{'{sample_name}': <N>}} to proj.iat_callee_effects(...) or override "
                    f"{assign_expr}CallEffect(symbol_name='__karyo_iat_{sample_name}', arity=<N>, is_noreturn=False)."
                )
            warnings.warn(
                f"{reason} for {len(items)} IAT import(s): {preview}. {hint}",
                UserWarning,
                stacklevel=2,
            )
        return effects

    def explore_concolic_batch(
        self,
        configs: Sequence[ConcolicConfig],
        *,
        overlay: Optional[OverlayMap] = None,
    ) -> List[ConcolicResult]:
        ov_handle = overlay._handle if overlay is not None else None
        reps = self._handle.explore_concolic_batch(configs, ov_handle)
        return [self._build_concolic_result(rep, config=c, va=c.entry_va) for c, rep in zip(configs, reps)]

    def pdata_callees_in_range(
        self,
        entry: Union[int, str, Function],
        ranges: Sequence[tuple[int, int]],
        *,
        overlay: Optional[OverlayMap] = None,
    ) -> List[PDataCalleeInfo]:
        """List all `.pdata` functions intersecting `ranges`, tagging the entry function and direct callees."""
        entry_va = self._resolve_va(entry)
        ov_handle = overlay._handle if overlay is not None else None
        return list(self._handle.pdata_callees_in_range(entry_va, [(int(lo), int(hi)) for lo, hi in ranges], ov_handle))

    def external_ranges_from_pdata(
        self,
        entry: Union[int, str, Function],
        ranges: Sequence[tuple[int, int]],
    ) -> List[tuple[int, int]]:
        """Return `[(begin_va, end_va), ...]` for sibling `.pdata` functions in `ranges` excluding `entry`."""
        entry_va = self._resolve_va(entry)
        return list(self._handle.external_ranges_from_pdata(entry_va, [(int(lo), int(hi)) for lo, hi in ranges]))

    def call_graph(
        self,
        root: Union[int, str, Function],
        *,
        max_depth: int = 6,
        max_nodes: int = 256,
        overlay: Optional[OverlayMap] = None,
    ) -> StaticCallGraph:
        """Build a bounded static call/tail-jump/VM-entry/IAT graph with deterministic leaf-first order."""
        root_va = self._resolve_va(root)
        ov_handle = overlay._handle if overlay is not None else None
        return self._handle.call_graph(root_va, int(max_depth), int(max_nodes), ov_handle)

    def summarize_function(
        self,
        target: Union[int, str, Function],
        *,
        max_blocks: int = 64,
        overlay: Optional[OverlayMap] = None,
    ) -> FunctionSummary:
        """Compute a static Mod/Ref, calling-convention, thunk, `__chkstk`, and stack-cleanup summary."""
        va = self._resolve_va(target)
        ov_handle = overlay._handle if overlay is not None else None
        return self._handle.summarize_function(va, int(max_blocks), ov_handle)

    def patch_binary(
        self,
        output_path: Union[str, Path],
        functions: Iterable[Union[int, Function, LiftedIR, ConcolicResult]] = (),
        use_raw_state_shim: bool = False,
        wipe_ranges: Optional[Sequence[tuple[int, int]]] = None,
        extra_symbols: Optional[Dict[str, int]] = None,
        add_imports: Optional[Dict[str, Sequence[str]]] = None,
        raw_patches: Optional[Sequence[tuple[int, bytes]]] = None,
        import_rewrites: Optional[Dict[int, str]] = None,
    ) -> PatchReport:
        vas: List[int] = []
        for f in functions:
            if isinstance(f, Function):
                vas.append(f.va)
            elif isinstance(f, LiftedIR):
                if f._va != 0:
                    self._handle.save_ir(f._va, f._handle)
                vas.append(f._va)
            elif isinstance(f, ConcolicResult):
                if f.ir._va != 0:
                    self._handle.save_ir(f.ir._va, f.ir._handle)
                vas.append(f.ir._va)
            else:
                vas.append(int(f))
        return self._handle.patch_binary(
            str(output_path),
            vas,
            use_raw_state_shim,
            list(wipe_ranges) if wipe_ranges is not None else None,
            dict(extra_symbols) if extra_symbols is not None else None,
            {dll: list(fns) for dll, fns in add_imports.items()} if add_imports is not None else None,
            [(int(va), bytes(b)) for va, b in raw_patches] if raw_patches is not None else None,
            {int(va): str(nm) for va, nm in import_rewrites.items()} if import_rewrites is not None else None,
        )

    def differential_test(
        self,
        fn: Union[int, Function],
        patched_pe_path: Union[str, Path],
        num_vectors: int = 24,
    ) -> DifferentialTestResult:
        va = fn.va if isinstance(fn, Function) else int(fn)
        return self._handle.differential_test_patched(va, str(patched_pe_path), num_vectors)


def create(
    binary_path: Union[str, Path],
    workspace_dir: Union[str, Path],
    *,
    discover_functions: bool = True,
) -> Project:
    return Project(
        _native.Project.create(str(binary_path), str(workspace_dir), bool(discover_functions))
    )


def open(workspace_dir: Union[str, Path]) -> Project:
    return Project(_native.Project.open(str(workspace_dir)))


def module_from_bitcode(bitcode: bytes, arch: str = "x86_64", entry_va: int = 0) -> LiftedIR:
    """Restore a LiftedIR from serialized LLVM bitcode."""
    return LiftedIR.from_bitcode(bitcode, arch=arch, entry_va=entry_va)


def module_from_ir(ir_text: str, arch: str = "x86_64", entry_va: int = 0) -> LiftedIR:
    """Parse a LiftedIR from textual LLVM IR."""
    return LiftedIR.from_ir(ir_text, arch=arch, entry_va=entry_va)


def from_raw_code(
    arch: str,
    image_base: int,
    code_va: int,
    code: bytes,
    workspace_dir: Union[str, Path],
) -> Project:
    return Project(
        _native.Project.from_raw_code(arch, image_base, code_va, code, str(workspace_dir))
    )
