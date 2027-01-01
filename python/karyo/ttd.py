"""Win32 Mini-OS configuration and native Time-Travel Debugging (TTD) session API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

from ._native_loader import _native
from .trace import (
    CaptureSpec,
    InjectSpec,
    PcHookContext,
    PcHookSpec,
    TraceLiftResult,
    TraceSnapshot,
    TraceStopSpec,
)

if TYPE_CHECKING:
    from ._karyo_native import (
        BreakpointHit as BreakpointHit,
        TtdMemEvent as TtdMemEvent,
        TtdPcEvent as TtdPcEvent,
        TtdReplayHookSummary as TtdReplayHookSummary,
        Win32CallEvent as Win32CallEvent,
        Win32DynamicRegion as Win32DynamicRegion,
        Win32EnvConfig as Win32EnvConfig,
        Win32ExceptionEvent as Win32ExceptionEvent,
    )
    from .project import Project
else:
    TtdMemEvent = _native.TtdMemEvent
    TtdPcEvent = _native.TtdPcEvent
    TtdReplayHookSummary = _native.TtdReplayHookSummary
    Win32CallEvent = _native.Win32CallEvent
    Win32DynamicRegion = _native.Win32DynamicRegion
    Win32EnvConfig = _native.Win32EnvConfig
    Win32ExceptionEvent = _native.Win32ExceptionEvent


@dataclass
class _CoalescedReplayEvent:
    step: int
    pc: int
    next_pc: int
    is_redirect: bool = False
    is_nondet_insn: bool = False
    reg_writes: Dict[str, int] = field(default_factory=dict)
    mem_writes: List[Tuple[int, bytes]] = field(default_factory=list)


def _make_replay_hook_callback(
    start_step: int, events_by_step: Dict[int, _CoalescedReplayEvent]
) -> Any:
    def _cb(ctx: PcHookContext) -> None:
        ev = events_by_step.get(start_step + int(ctx.step))
        if ev is None:
            return
        for va, data in ev.mem_writes:
            if data:
                ctx.write_mem(int(va), data)
        for rname, rval in ev.reg_writes.items():
            ctx.write_reg(str(rname), int(rval))
        if ev.is_redirect or ev.is_nondet_insn:
            ctx.set_pc(int(ev.next_pc))

    return _cb


def _normalize_caller_pc_hooks(pc_hooks: Any, allow_tainted: bool) -> List[Any]:
    out: List[Any] = []
    if pc_hooks is None:
        return out
    if isinstance(pc_hooks, dict):
        for k, v in pc_hooks.items():
            pc = int(k)
            if isinstance(v, PcHookSpec):
                if int(v.pc) != pc:
                    if v.fast_return:
                        out.append(
                            PcHookSpec.return_const(
                                pc,
                                v.ret_value,
                                int(v.pop_bytes),
                                bool(v.allow_tainted_inputs),
                            )
                        )
                    else:
                        v.pc = pc
                        out.append(v)
                else:
                    out.append(v)
            else:
                out.append(
                    PcHookSpec.from_callback(pc, v, allow_tainted_inputs=bool(allow_tainted))
                )
        return out
    out.extend(pc_hooks)
    return out


class TtdSession:
    """OOP handle wrapping a native Unicorn Time-Travel Debugging (TTD) recording & replay session."""

    def __init__(self, handle: Any, project: Optional["Project"] = None):
        self._handle = handle
        self._project = project

    @property
    def arch(self) -> str:
        return str(self._handle.arch)

    @property
    def entry_pc(self) -> int:
        return int(self._handle.entry_pc)

    @property
    def final_pc(self) -> int:
        return int(self._handle.final_pc)

    @property
    def total_steps(self) -> int:
        return int(self._handle.total_steps)

    @property
    def current_step(self) -> int:
        return int(self._handle.current_step)

    @property
    def checkpoint_count(self) -> int:
        return int(self._handle.checkpoint_count)

    @property
    def checkpoint_bytes(self) -> int:
        return int(self._handle.checkpoint_bytes)

    @property
    def halted_cleanly(self) -> bool:
        return bool(self._handle.halted_cleanly)

    @property
    def hit_insn_limit(self) -> bool:
        return bool(self._handle.hit_insn_limit)

    @property
    def halted_at_noreturn(self) -> bool:
        return bool(self._handle.halted_at_noreturn)

    @property
    def stop_reason(self) -> str:
        return str(self._handle.stop_reason)

    @property
    def error(self) -> str:
        return str(self._handle.error)

    @property
    def exit_code(self) -> Optional[int]:
        code = self._handle.exit_code
        return int(code) if code is not None else None

    @property
    def stdout_bytes(self) -> bytes:
        return bytes(self._handle.stdout_bytes)

    @property
    def stderr_bytes(self) -> bytes:
        return bytes(self._handle.stderr_bytes)

    @property
    def api_calls(self) -> List[Win32CallEvent]:
        return list(self._handle.api_calls)

    @property
    def exceptions(self) -> List[Win32ExceptionEvent]:
        return list(self._handle.exceptions)

    @property
    def bp_hits(self) -> List["BreakpointHit"]:
        return list(self._handle.bp_hits)

    def seek(self, step: int) -> bool:
        """Move the replay cursor to exact `step` in `[0, total_steps]`."""
        return bool(self._handle.seek(int(step)))

    def step_forward(self, n: int = 1) -> bool:
        """Advance the replay cursor forward by `n` instructions."""
        return bool(self._handle.step_forward(int(n)))

    def step_back(self, n: int = 1) -> bool:
        """Move the replay cursor backward by `n` instructions."""
        return bool(self._handle.step_back(int(n)))

    def regs(self) -> Dict[str, int]:
        """Read canonical GPR/EFLAGS registers at `current_step`."""
        return dict(self._handle.regs())

    def regs_at(self, step: int) -> Dict[str, int]:
        """Seek to `step` and read canonical GPR/EFLAGS registers."""
        return dict(self._handle.regs_at(int(step)))

    def read_mem(self, va: int, size: int, step: Optional[int] = None) -> Optional[bytes]:
        """Read `size` bytes at `va` at `step` (defaults to `current_step`)."""
        return self._handle.read_mem(int(va), int(size), int(step) if step is not None else None)

    def snapshot_at(self, step: Optional[int] = None) -> TraceSnapshot:
        """Materialize a `TraceSnapshot` at `step` (defaults to `current_step`)."""
        return TraceSnapshot(self._handle.snapshot_at(int(step) if step is not None else None))

    def state_snapshot_at(self, step: Optional[int] = None) -> Any:
        """Materialize a raw native `TtdStateSnapshot` at `step` (convertible via `TraceSnapshot.from_ttd`)."""
        return self._handle.state_snapshot_at(int(step) if step is not None else None)

    def find_bytes(
        self,
        pattern: bytes,
        step: Optional[int] = None,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]:
        """Scan memory at `step` for exact occurrences of `pattern`."""
        return list(
            self._handle.find_bytes(
                pattern,
                int(step) if step is not None else None,
                int(start_va) if start_va is not None else None,
                int(end_va) if end_va is not None else None,
                int(max_hits),
            )
        )

    def find_pattern(
        self,
        pattern: str,
        step: Optional[int] = None,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]:
        """Scan memory at `step` for an IDA/YARA-style wildcard hex pattern."""
        return list(
            self._handle.find_pattern(
                str(pattern),
                int(step) if step is not None else None,
                int(start_va) if start_va is not None else None,
                int(end_va) if end_va is not None else None,
                int(max_hits),
            )
        )

    def write_history(
        self,
        va: int,
        size: int = 1,
        start_step: int = 0,
        end_step: Optional[int] = None,
        limit: int = 1024,
        capture_regs: bool = False,
    ) -> List[TtdMemEvent]:
        """Return writes overlapping `[va, va + size)` within `[start_step, end_step)`."""
        return list(
            self._handle.write_history(
                int(va),
                int(size),
                int(start_step),
                int(end_step) if end_step is not None else None,
                int(limit),
                bool(capture_regs),
            )
        )

    def last_write(
        self,
        va: int,
        size: int = 1,
        before_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdMemEvent]:
        """Find the most recent write to `[va, va + size)` strictly before `before_step`."""
        return self._handle.last_write(
            int(va),
            int(size),
            int(before_step) if before_step is not None else None,
            bool(capture_regs),
        )

    def next_write(
        self,
        va: int,
        size: int = 1,
        after_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdMemEvent]:
        """Find the next write to `[va, va + size)` strictly after `after_step`."""
        return self._handle.next_write(
            int(va),
            int(size),
            int(after_step) if after_step is not None else None,
            bool(capture_regs),
        )

    def read_history(
        self,
        va: int,
        size: int = 1,
        start_step: int = 0,
        end_step: Optional[int] = None,
        limit: int = 1024,
        capture_regs: bool = False,
    ) -> List[TtdMemEvent]:
        """Return reads overlapping `[va, va + size)` within `[start_step, end_step)`."""
        return list(
            self._handle.read_history(
                int(va),
                int(size),
                int(start_step),
                int(end_step) if end_step is not None else None,
                int(limit),
                bool(capture_regs),
            )
        )

    def last_read(
        self,
        va: int,
        size: int = 1,
        before_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdMemEvent]:
        """Find the most recent read of `[va, va + size)` strictly before `before_step`."""
        return self._handle.last_read(
            int(va),
            int(size),
            int(before_step) if before_step is not None else None,
            bool(capture_regs),
        )

    def next_read(
        self,
        va: int,
        size: int = 1,
        after_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdMemEvent]:
        """Find the next read of `[va, va + size)` strictly after `after_step`."""
        return self._handle.next_read(
            int(va),
            int(size),
            int(after_step) if after_step is not None else None,
            bool(capture_regs),
        )

    def pc_hits(
        self,
        pc: int,
        start_step: int = 0,
        end_step: Optional[int] = None,
        limit: int = 1024,
        capture_regs: bool = False,
    ) -> List[TtdPcEvent]:
        """Return executions of `pc` within `[start_step, end_step)`."""
        return list(
            self._handle.pc_hits(
                int(pc),
                int(start_step),
                int(end_step) if end_step is not None else None,
                int(limit),
                bool(capture_regs),
            )
        )

    def prev_hit(
        self,
        pc: int,
        before_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdPcEvent]:
        """Find the most recent execution of `pc` strictly before `before_step`."""
        return self._handle.prev_hit(
            int(pc),
            int(before_step) if before_step is not None else None,
            bool(capture_regs),
        )

    def next_hit(
        self,
        pc: int,
        after_step: Optional[int] = None,
        capture_regs: bool = True,
    ) -> Optional[TtdPcEvent]:
        """Find the next execution of `pc` strictly after `after_step`."""
        return self._handle.next_hit(
            int(pc),
            int(after_step) if after_step is not None else None,
            bool(capture_regs),
        )

    def calls(
        self,
        api_name: str = "",
        start_step: int = 0,
        end_step: Optional[int] = None,
    ) -> List[Win32CallEvent]:
        """Filter recorded Win32 API calls by optional `api_name` and `[start_step, end_step)`."""
        return list(
            self._handle.calls(
                str(api_name),
                int(start_step),
                int(end_step) if end_step is not None else None,
            )
        )

    def replay_events_in_range(
        self, start_step: int, end_step: int
    ) -> List[TtdReplayHookSummary]:
        """Return deterministic replay side-effect summaries in `[start_step, end_step)`."""
        return list(self._handle.replay_events_in_range(int(start_step), int(end_step)))

    def fork_at(
        self,
        step: Optional[int] = None,
        *,
        regs: Optional[Dict[str, int]] = None,
        mem: Optional[Dict[int, bytes]] = None,
        stop_va: Optional[int] = None,
        max_insns: Optional[int] = None,
        checkpoint_interval: Optional[int] = None,
        pc_hooks: Optional[Any] = None,
        win32_env: Optional[Union[bool, Win32EnvConfig]] = None,
    ) -> "TtdSession":
        """Fork execution at `step` with optional register/memory overrides into a new `TtdSession`."""
        child_handle = self._handle.fork_at(
            int(step) if step is not None else None,
            regs,
            mem,
            int(stop_va) if stop_va is not None else None,
            int(max_insns) if max_insns is not None else None,
            int(checkpoint_interval) if checkpoint_interval is not None else None,
            pc_hooks,
            win32_env,
        )
        return TtdSession(child_handle, project=self._project)

    def lift_slice(
        self,
        start_step: int,
        end_step: int,
        injects: Sequence[InjectSpec] = (),
        captures: Sequence[CaptureSpec] = (),
        *,
        branch_policy: Union[str, Any] = "warn_and_freeze",
        mem_policy: Union[str, Any] = "track_byte_range",
        optimize_ir: bool = True,
        function_name: str = "trace_slice",
        max_tainted_ops: int = 0,
        pc_hooks: Optional[Any] = None,
        allow_tainted_hook_inputs: bool = False,
    ) -> TraceLiftResult:
        """Lift `[start_step, end_step)` into a straight-line `!karyo.trace_slice` `LiftedIR`."""
        if self._project is None:
            raise RuntimeError("TtdSession is not bound to a Project; cannot call lift_slice()")
        start = int(start_step)
        end = int(end_step)
        total = self.total_steps
        if start < 0 or end < start or end > total:
            raise ValueError(
                f"TTD lift_slice range [{start}, {end}] out of bounds for total_steps={total}"
            )

        va_mask = 0xFFFFFFFF if self.arch == "x86" else 0xFFFFFFFFFFFFFFFF
        events = self.replay_events_in_range(start, end)
        events_by_pc: Dict[int, Dict[int, _CoalescedReplayEvent]] = {}
        for ev in events:
            if ev.is_exception:
                raise ValueError(
                    f"TTD lift_slice cannot cross exception event '{ev.label}' at step {ev.step} "
                    f"(pc=0x{ev.pc:x}); split the slice around the exception"
                )
            pc = int(ev.pc) & va_mask
            ev_step = int(ev.step)
            by_step = events_by_pc.setdefault(pc, {})
            is_redir = bool(ev.is_redirect)
            is_nd = bool(ev.is_nondet_insn)
            ev_next_pc = int(ev.next_pc) & va_mask
            cur = by_step.get(ev_step)
            if cur is not None:
                cur.mem_writes.extend((int(va) & va_mask, bytes(data)) for va, data in ev.mem_writes)
                for rname, rval in ev.reg_writes.items():
                    cur.reg_writes[str(rname)] = int(rval)
                if is_redir or is_nd:
                    cur.is_redirect = cur.is_redirect or is_redir
                    cur.is_nondet_insn = cur.is_nondet_insn or is_nd
                    cur.next_pc = ev_next_pc
            else:
                by_step[ev_step] = _CoalescedReplayEvent(
                    step=ev_step,
                    pc=pc,
                    next_pc=ev_next_pc,
                    is_redirect=is_redir,
                    is_nondet_insn=is_nd,
                    reg_writes={str(k): int(v) for k, v in ev.reg_writes.items()},
                    mem_writes=[(int(va) & va_mask, bytes(data)) for va, data in ev.mem_writes],
                )

        merged_hooks: Optional[Any]
        if events_by_pc:
            hook_list = _normalize_caller_pc_hooks(pc_hooks, bool(allow_tainted_hook_inputs))
            caller_pcs = {int(h.pc) & va_mask for h in hook_list}
            for pc, by_step in events_by_pc.items():
                if pc in caller_pcs:
                    continue
                hook_list.append(
                    PcHookSpec.from_callback(
                        pc,
                        _make_replay_hook_callback(start, by_step),
                        allow_tainted_inputs=bool(allow_tainted_hook_inputs),
                    )
                )
            merged_hooks = hook_list
        else:
            merged_hooks = pc_hooks

        snap = self.snapshot_at(start)
        stop = TraceStopSpec(max_steps=end - start)
        return self._project.lift_trace(
            snap,
            injects=injects,
            captures=captures,
            stop=stop,
            branch_policy=branch_policy,
            mem_policy=mem_policy,
            optimize_ir=optimize_ir,
            function_name=function_name,
            max_tainted_ops=max_tainted_ops,
            pc_hooks=merged_hooks,
        )
