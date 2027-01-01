"""Trace snapshot capture, concrete observation, lazy-taint slicing, and fork oracle APIs."""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

from ._native_loader import _native
from .ir import LiftedIR
from .overlay import OverlayMap

if TYPE_CHECKING:
    from ._karyo_native import (
        BranchPolicy as BranchPolicy,
        BreakpointHitSpec as BreakpointHitSpec,
        CaptureKind as CaptureKind,
        InjectKind as InjectKind,
        MemAccessSummary as MemAccessSummary,
        MemoryTaintPolicy as MemoryTaintPolicy,
        MulCluster as MulCluster,
        PcHookContext as PcHookContext,
        PcHookSpec as PcHookSpec,
        ShiftSample as ShiftSample,
        TaintedBranchSite as TaintedBranchSite,
        TraceEvent as TraceEvent,
        TraceEventKind as TraceEventKind,
        TraceLiftStats as TraceLiftStats,
        TraceObservationReport as TraceObservationReport,
        TraceSliceEvalResult as TraceSliceEvalResult,
        TraceVerifyResult as TraceVerifyResult,
    )
    from .project import Project
else:
    BranchPolicy = _native.BranchPolicy
    BreakpointHitSpec = _native.BreakpointHitSpec
    CaptureKind = _native.CaptureKind
    InjectKind = _native.InjectKind
    MemAccessSummary = _native.MemAccessSummary
    MemoryTaintPolicy = _native.MemoryTaintPolicy
    MulCluster = _native.MulCluster
    PcHookContext = _native.PcHookContext
    PcHookSpec = _native.PcHookSpec
    ShiftSample = _native.ShiftSample
    TaintedBranchSite = _native.TaintedBranchSite
    TraceEvent = _native.TraceEvent
    TraceEventKind = _native.TraceEventKind
    TraceLiftStats = _native.TraceLiftStats
    TraceObservationReport = _native.TraceObservationReport
    TraceSliceEvalResult = _native.TraceSliceEvalResult
    TraceVerifyResult = _native.TraceVerifyResult


def trace_event_bit(kind: Any) -> int:
    """Return the bitmask flag for a `TraceEventKind`."""
    return int(_native.trace_event_bit(kind))


class TraceSnapshot:
    """Concrete machine snapshot (registers + working virtual memory image) at a chosen PC."""

    def __init__(
        self,
        handle: Any = None,
        *,
        arch: str = "x86_64",
        entry_pc: int = 0,
        regs: Optional[Dict[str, int]] = None,
        memory: Optional[OverlayMap] = None,
        tags: Optional[Dict[str, int]] = None,
        cpuid: Optional[Dict[Union[int, Tuple[int, int]], Sequence[int]]] = None,
    ):
        if handle is not None:
            self._handle = handle
        else:
            h = _native.TraceSnapshot()
            h.arch = str(arch)
            h.entry_pc = int(entry_pc)
            if regs is not None:
                h.regs = {str(k): int(v) for k, v in regs.items()}
            if memory is not None:
                h.memory = memory._handle if isinstance(memory, OverlayMap) else memory
            if tags is not None:
                h.tags = {str(k): int(v) for k, v in tags.items()}
            if cpuid is not None:
                h.cpuid = cpuid
            self._handle = h

    @classmethod
    def from_emulation(
        cls,
        project: "Project",
        emu: Any,
        base_overlay: Optional[OverlayMap] = None,
    ) -> "TraceSnapshot":
        """Build a `TraceSnapshot` from a completed `EmulationResult` layered on `base_overlay`."""
        ov_handle = base_overlay._handle if isinstance(base_overlay, OverlayMap) else base_overlay
        return cls(_native.TraceSnapshot.from_emulation(project._handle, emu, ov_handle))

    @classmethod
    def from_ttd(cls, ttd_snap: Any) -> "TraceSnapshot":
        """Build a `TraceSnapshot` from a materialized `TtdStateSnapshot` (or `TraceSnapshot`)."""
        if isinstance(ttd_snap, TraceSnapshot):
            return ttd_snap.clone()
        return cls(_native.TraceSnapshot.from_ttd(ttd_snap))

    def clone(self) -> "TraceSnapshot":
        """Return an independent deep copy of this snapshot."""
        return TraceSnapshot(self._handle.clone())

    @property
    def arch(self) -> str:
        return str(self._handle.arch)

    @arch.setter
    def arch(self, value: str) -> None:
        self._handle.arch = str(value)

    @property
    def entry_pc(self) -> int:
        return int(self._handle.entry_pc)

    @entry_pc.setter
    def entry_pc(self, value: int) -> None:
        self._handle.entry_pc = int(value)

    @property
    def regs(self) -> Dict[str, int]:
        return dict(self._handle.regs)

    @regs.setter
    def regs(self, value: Dict[str, int]) -> None:
        self._handle.regs = {str(k): int(v) for k, v in value.items()}

    @property
    def memory(self) -> OverlayMap:
        return OverlayMap(self._handle.memory)

    @memory.setter
    def memory(self, value: OverlayMap) -> None:
        self._handle.memory = value._handle if isinstance(value, OverlayMap) else value

    @property
    def tags(self) -> Dict[str, int]:
        return dict(self._handle.tags)

    @tags.setter
    def tags(self, value: Dict[str, int]) -> None:
        self._handle.tags = {str(k): int(v) for k, v in value.items()}

    @property
    def cpuid(self) -> Dict[Any, Tuple[int, int, int, int]]:
        return dict(self._handle.cpuid)

    @cpuid.setter
    def cpuid(self, value: Dict[Union[int, Tuple[int, int]], Sequence[int]]) -> None:
        self._handle.cpuid = value

    @property
    def bp_hits(self) -> Tuple[Any, ...]:
        return tuple(self._handle.bp_hits)

    def reg(self, name: str) -> Optional[int]:
        """Look up a register value by name (case-insensitive fallback)."""
        r = self._handle.regs
        if name in r:
            return int(r[name])
        low = name.lower()
        if low in r:
            return int(r[low])
        for k, v in r.items():
            if k.lower() == low:
                return int(v)
        return None

    def set_reg(self, name: str, value: int) -> None:
        """Set a register value on this snapshot."""
        updated = dict(self._handle.regs)
        updated[str(name)] = int(value)
        self._handle.regs = updated

    def read_mem(self, va: int, size: int) -> Optional[bytes]:
        """Read `size` bytes at `va` from the snapshot's memory overlay."""
        return self._handle.memory.read(int(va), int(size))

    def find_value(
        self,
        value: int,
        *,
        stack_bytes: int = 0x420,
        bit_width: int = 64,
    ) -> Tuple[List[str], List[int]]:
        """Scan canonical registers and `[sp, sp + stack_bytes)` for `value`; returns `(regs, addrs)`."""
        mask = (1 << int(bit_width)) - 1
        target = int(value) & mask
        found_regs: List[str] = []
        for k, v in self._handle.regs.items():
            if k.lower() in ("rip", "eip", "eflags", "rflags"):
                continue
            if (int(v) & mask) == target:
                found_regs.append(str(k))
        found_addrs: List[int] = []
        sp = self.reg("rsp" if self.arch == "x86_64" else "esp")
        width_bytes = int(bit_width) // 8
        fmt = {1: "<B", 2: "<H", 4: "<I", 8: "<Q"}.get(width_bytes)
        if sp is not None and fmt is not None and stack_bytes >= width_bytes:
            raw = self.read_mem(sp, int(stack_bytes))
            if raw is not None:
                for off in range(0, len(raw) - width_bytes + 1, width_bytes):
                    if struct.unpack_from(fmt, raw, off)[0] == target:
                        found_addrs.append(sp + off)
        return found_regs, found_addrs


@dataclass
class InjectSpec:
    """Symbolic taint injection or concrete override at a register or virtual memory slot."""

    name: str
    kind: str = "reg"
    reg_name: str = ""
    addr: int = 0
    bit_width: int = 64
    concrete_value: Optional[int] = None
    override_snapshot: Optional[bool] = None
    at_step: int = 0
    at_pc: Optional[int] = None
    at_pc_hit: int = 1
    xor_delta: bool = False

    def __post_init__(self) -> None:
        if self.override_snapshot is None:
            self.override_snapshot = self.concrete_value is not None

    @classmethod
    def reg(
        cls,
        name: str,
        reg_name: str,
        bit_width: int = 64,
        concrete_value: Optional[int] = None,
        *,
        override_snapshot: Optional[bool] = None,
        at_step: int = 0,
        at_pc: Optional[int] = None,
        at_pc_hit: int = 1,
        xor_delta: bool = False,
    ) -> "InjectSpec":
        """Inject a symbolic variable (and optional concrete override/delta) into register `reg_name`."""
        return cls(
            name=str(name),
            kind="reg",
            reg_name=str(reg_name),
            bit_width=int(bit_width),
            concrete_value=int(concrete_value) if concrete_value is not None else None,
            override_snapshot=override_snapshot,
            at_step=int(at_step),
            at_pc=int(at_pc) if at_pc is not None else None,
            at_pc_hit=int(at_pc_hit),
            xor_delta=bool(xor_delta),
        )

    @classmethod
    def mem(
        cls,
        name: str,
        addr: int,
        bit_width: int = 64,
        concrete_value: Optional[int] = None,
        *,
        override_snapshot: Optional[bool] = None,
        at_step: int = 0,
        at_pc: Optional[int] = None,
        at_pc_hit: int = 1,
        xor_delta: bool = False,
    ) -> "InjectSpec":
        """Inject a symbolic variable (and optional concrete override/delta) into memory at `addr`."""
        return cls(
            name=str(name),
            kind="mem",
            addr=int(addr),
            bit_width=int(bit_width),
            concrete_value=int(concrete_value) if concrete_value is not None else None,
            override_snapshot=override_snapshot,
            at_step=int(at_step),
            at_pc=int(at_pc) if at_pc is not None else None,
            at_pc_hit=int(at_pc_hit),
            xor_delta=bool(xor_delta),
        )

    def to_native(self) -> Any:
        spec = _native.InjectSpec()
        spec.name = str(self.name)
        k = str(self.kind).lower()
        if k == "reg":
            spec.kind = _native.InjectKind.Reg
        elif k == "mem":
            spec.kind = _native.InjectKind.Mem
        else:
            raise ValueError(f"InjectSpec.kind must be 'reg' or 'mem', got {self.kind!r}")
        spec.reg_name = str(self.reg_name)
        spec.addr = int(self.addr)
        spec.bit_width = int(self.bit_width)
        spec.concrete_value = int(self.concrete_value) if self.concrete_value is not None else 0
        spec.override_snapshot = bool(self.override_snapshot)
        spec.at_step = int(self.at_step)
        spec.at_pc = int(self.at_pc) if self.at_pc is not None else None
        spec.at_pc_hit = int(self.at_pc_hit)
        spec.xor_delta = bool(self.xor_delta)
        return spec


@dataclass
class CaptureSpec:
    """Output slot captured at end of trace or mid-trace at a PC landmark."""

    name: str
    kind: str = "reg"
    reg_name: str = ""
    addr: int = 0
    bit_width: int = 64
    at_pc: int = 0
    at_pc_hit: int = 1
    min_step: int = 0

    @classmethod
    def reg(cls, name: str, reg_name: str, bit_width: int = 64) -> "CaptureSpec":
        """Capture register `reg_name` of width `bit_width` bits at trace end."""
        return cls(name=str(name), kind="reg", reg_name=str(reg_name), bit_width=int(bit_width))

    @classmethod
    def mem(cls, name: str, addr: int, bit_width: int = 64) -> "CaptureSpec":
        """Capture memory at `addr` of width `bit_width` bits at trace end."""
        return cls(name=str(name), kind="mem", addr=int(addr), bit_width=int(bit_width))

    @classmethod
    def reg_at_pc(
        cls,
        name: str,
        at_pc: int,
        reg_name: str,
        *,
        hit: int = 1,
        min_step: int = 0,
        bit_width: int = 64,
    ) -> "CaptureSpec":
        """Capture register `reg_name` on the `hit`-th execution of `at_pc` (once `step >= min_step`)."""
        return cls(
            name=str(name),
            kind="reg_at_pc",
            reg_name=str(reg_name),
            at_pc=int(at_pc),
            at_pc_hit=int(hit),
            min_step=int(min_step),
            bit_width=int(bit_width),
        )

    @classmethod
    def mem_at_pc(
        cls,
        name: str,
        at_pc: int,
        addr: int,
        *,
        hit: int = 1,
        min_step: int = 0,
        bit_width: int = 64,
    ) -> "CaptureSpec":
        """Capture memory at `addr` on the `hit`-th execution of `at_pc` (once `step >= min_step`)."""
        return cls(
            name=str(name),
            kind="mem_at_pc",
            addr=int(addr),
            at_pc=int(at_pc),
            at_pc_hit=int(hit),
            min_step=int(min_step),
            bit_width=int(bit_width),
        )

    def to_native(self) -> Any:
        spec = _native.CaptureSpec()
        spec.name = str(self.name)
        k = str(self.kind).lower()
        if k == "reg":
            spec.kind = _native.CaptureKind.Reg
        elif k == "mem":
            spec.kind = _native.CaptureKind.Mem
        elif k in ("reg_at_pc", "regatpc"):
            spec.kind = _native.CaptureKind.RegAtPc
        elif k in ("mem_at_pc", "mematpc"):
            spec.kind = _native.CaptureKind.MemAtPc
        else:
            raise ValueError(
                f"CaptureSpec.kind must be 'reg', 'mem', 'reg_at_pc', or 'mem_at_pc', got {self.kind!r}"
            )
        spec.reg_name = str(self.reg_name)
        spec.addr = int(self.addr)
        spec.bit_width = int(self.bit_width)
        spec.at_pc = int(self.at_pc)
        spec.at_pc_hit = int(self.at_pc_hit)
        spec.min_step = int(self.min_step)
        return spec


@dataclass
class TraceStopSpec:
    """Stopping conditions for concrete observation, trace lifting, and fork evaluation."""

    max_steps: int = 5_000_000
    stop_pcs: Sequence[int] = ()
    stop_pc_hit: int = 1
    stop_on_write_addr: Optional[int] = None
    stop_on_write_hit: int = 1

    def to_native(self) -> Any:
        spec = _native.TraceStopSpec()
        spec.max_steps = int(self.max_steps)
        spec.stop_pcs = [int(pc) for pc in self.stop_pcs]
        spec.stop_pc_hit = int(self.stop_pc_hit)
        spec.stop_on_write_addr = (
            int(self.stop_on_write_addr) if self.stop_on_write_addr is not None else None
        )
        spec.stop_on_write_hit = int(self.stop_on_write_hit)
        return spec


def _to_native_inject(spec: Union[InjectSpec, Any]) -> Any:
    return spec.to_native() if isinstance(spec, InjectSpec) else spec


def _to_native_capture(spec: Union[CaptureSpec, Any]) -> Any:
    return spec.to_native() if isinstance(spec, CaptureSpec) else spec


def _to_native_stop(stop: Optional[Union[TraceStopSpec, Any]]) -> Any:
    if stop is None:
        return _native.TraceStopSpec()
    return stop.to_native() if isinstance(stop, TraceStopSpec) else stop


def _to_native_branch_policy(policy: Union[str, Any]) -> Any:
    if isinstance(policy, str):
        key = policy.strip().lower()
        if key in ("freeze_concrete", "freeze"):
            return _native.BranchPolicy.FreezeConcrete
        if key in ("assert_guard", "assert"):
            return _native.BranchPolicy.AssertGuard
        if key in ("warn_and_freeze", "warn"):
            return _native.BranchPolicy.WarnAndFreeze
        if key in ("stop_on_sym_branch", "stop"):
            return _native.BranchPolicy.StopOnSymBranch
        raise ValueError(
            f"Unknown branch_policy {policy!r}; expected 'freeze_concrete', 'assert_guard', 'warn_and_freeze', or 'stop_on_sym_branch'"
        )
    return policy


def _to_native_mem_policy(policy: Union[str, Any]) -> Any:
    if isinstance(policy, str):
        key = policy.strip().lower()
        if key in ("concrete_addr_only", "concrete"):
            return _native.MemoryTaintPolicy.ConcreteAddrOnly
        if key in ("track_byte_range", "track"):
            return _native.MemoryTaintPolicy.TrackByteRange
        raise ValueError(
            f"Unknown mem_policy {policy!r}; expected 'concrete_addr_only' or 'track_byte_range'"
        )
    return policy


class ConcreteForkOracle:
    """Copy-on-write concrete perturbation oracle reusing one paged snapshot and P-Code cache."""

    def __init__(self, handle: Any):
        self._handle = handle

    @property
    def entry_pc(self) -> int:
        """Current checkpoint PC of this oracle (updated by `advance_to`)."""
        return int(self._handle.entry_pc)

    def advance_to(self, stop: Optional[Union[TraceStopSpec, Any]] = None) -> TraceLiftStats:
        """Advance the oracle's in-RAM base checkpoint to `stop` once for fast COW forking."""
        return self._handle.advance_to(_to_native_stop(stop))

    def snapshot(self) -> TraceSnapshot:
        """Export the oracle's current base checkpoint (registers + committed pages) as a `TraceSnapshot`."""
        return TraceSnapshot(self._handle.snapshot())

    def eval(
        self,
        overrides: Sequence[Union[InjectSpec, Any]],
        captures: Sequence[Union[CaptureSpec, Any]],
        stop: Optional[Union[TraceStopSpec, Any]] = None,
    ) -> Dict[str, int]:
        """Evaluate one concrete perturbation and return captured `{name: value}` outputs."""
        native_overrides = [_to_native_inject(x) for x in overrides]
        native_captures = [_to_native_capture(x) for x in captures]
        native_stop = _to_native_stop(stop)
        return dict(self._handle.eval(native_overrides, native_captures, native_stop))

    def eval_with_stats(
        self,
        overrides: Sequence[Union[InjectSpec, Any]],
        captures: Sequence[Union[CaptureSpec, Any]],
        stop: Optional[Union[TraceStopSpec, Any]] = None,
    ) -> Tuple[Dict[str, int], TraceLiftStats]:
        """Evaluate one concrete perturbation and return `(outputs, stats)`."""
        native_overrides = [_to_native_inject(x) for x in overrides]
        native_captures = [_to_native_capture(x) for x in captures]
        native_stop = _to_native_stop(stop)
        outputs, stats = self._handle.eval_with_stats(native_overrides, native_captures, native_stop)
        return dict(outputs), stats

    def eval_batch(
        self,
        cases: Sequence[Sequence[Union[InjectSpec, Any]]],
        captures: Sequence[Union[CaptureSpec, Any]],
        stop: Optional[Union[TraceStopSpec, Any]] = None,
    ) -> List[Dict[str, int]]:
        """Evaluate a batch of concrete perturbations sharing the paged snapshot and P-Code cache."""
        native_cases = [[_to_native_inject(x) for x in case] for case in cases]
        native_captures = [_to_native_capture(x) for x in captures]
        native_stop = _to_native_stop(stop)
        return [dict(row) for row in self._handle.eval_batch(native_cases, native_captures, native_stop)]


@dataclass(frozen=True)
class TraceLiftResult:
    """Result of lazy-taint straight-line trace slicing."""

    ok: bool
    error: str
    stop_reason: str
    final_pc: int
    ir: Optional[LiftedIR]
    concrete_outputs: Dict[str, int]
    tainted_branches: Tuple[TaintedBranchSite, ...]
    stats: TraceLiftStats
    observations: TraceObservationReport

    @classmethod
    def _from_native(cls, native_res: Any) -> "TraceLiftResult":
        ir = (
            LiftedIR(native_res.module, project=None, va=0)
            if native_res.module is not None
            else None
        )
        return cls(
            ok=bool(native_res.ok),
            error=str(native_res.error),
            stop_reason=str(native_res.stop_reason),
            final_pc=int(native_res.final_pc),
            ir=ir,
            concrete_outputs=dict(native_res.concrete_outputs),
            tainted_branches=tuple(native_res.tainted_branches),
            stats=native_res.stats,
            observations=native_res.observations,
        )

    def eval_concrete(self, args: Sequence[int]) -> TraceSliceEvalResult:
        """Concretely evaluate this slice's lifted LLVM IR on integer `args` via `ir_semantics`."""
        if self.ir is None:
            raise RuntimeError("TraceLiftResult has no lifted IR module")
        return _native.eval_trace_slice(self.ir._handle, [int(a) & 0xFFFFFFFFFFFFFFFF for a in args])

    def verify_against_oracle(
        self,
        oracle: ConcreteForkOracle,
        cases: Sequence[Sequence[Union[InjectSpec, Any]]],
        captures: Sequence[Union[CaptureSpec, Any]],
        stop: Optional[Union[TraceStopSpec, Any]] = None,
        ir_args: Optional[Sequence[Sequence[int]]] = None,
    ) -> TraceVerifyResult:
        """Compare this slice's lifted LLVM IR against `ConcreteForkOracle` across concrete perturbations."""
        if self.ir is None:
            raise RuntimeError("TraceLiftResult has no lifted IR module")
        native_cases = [[_to_native_inject(x) for x in case] for case in cases]
        native_caps = [_to_native_capture(x) for x in captures]
        native_stop = _to_native_stop(stop)
        if ir_args is None:
            for case in native_cases:
                for x in case:
                    if x.xor_delta:
                        raise ValueError(
                            "verify_against_oracle requires explicit `ir_args` when any case uses `xor_delta=True`"
                        )
            args_matrix = [[int(x.concrete_value) & 0xFFFFFFFFFFFFFFFF for x in case] for case in native_cases]
        else:
            args_matrix = [[int(v) & 0xFFFFFFFFFFFFFFFF for v in row] for row in ir_args]
        return _native.verify_trace_slice_against_oracle(
            self.ir._handle, oracle._handle, native_cases, native_caps, native_stop, args_matrix
        )
