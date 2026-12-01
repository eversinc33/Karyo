"""OOP Python API for Karyo backed by the in-process C++20 engine."""

from __future__ import annotations

import json
import re as _re
import sys as _sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

try:
    import _karyo_native as _native
except ImportError:
    _candidate_build = Path(__file__).resolve().parents[2] / "build" / "python"
    if _candidate_build.is_dir() and str(_candidate_build) not in _sys.path:
        _sys.path.insert(0, str(_candidate_build))
    import _karyo_native as _native

from . import z3 as _z3_mod
from .passes import CustomPass, PassSpec, format_pipeline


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
    """

    args: Sequence[Union[int, bytes, bytearray, str]] = field(default_factory=list)
    regs: Dict[str, int] = field(default_factory=dict)
    stack_args: Sequence[int] = field(default_factory=list)
    mem: Dict[int, bytes] = field(default_factory=dict)
    compare_mem: Sequence[tuple[int, int]] = field(default_factory=list)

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
    hash_tos_in_vm_ranges: bool = True
    key_exprs: Sequence[StateExpr] = ()
    dispatcher_ranges: Sequence[tuple[int, int]] = ()
    dispatcher_stack_window: int = 0
    dispatcher_stack_value_ranges: Sequence[tuple[int, int]] = ()
    custom_key_fn: Optional[Callable[[ConcolicStateProxy, int, int], int]] = None

    def to_dict(self) -> Dict[str, Any]:
        wrapped_key_fn = None
        if self.custom_key_fn is not None:
            fn = self.custom_key_fn
            wrapped_key_fn = lambda cap, next_va, default_ctx: int(
                fn(ConcolicStateProxy(cap), next_va, default_ctx)
            )
        return {
            "vpc_expr": self.vpc_expr.to_dict() if self.vpc_expr else None,
            "track_rsp_in_ranges": [(int(lo), int(hi)) for lo, hi in self.track_rsp_in_ranges],
            "track_rsp_always": bool(self.track_rsp_always),
            "hash_tos_in_vm_ranges": bool(self.hash_tos_in_vm_ranges),
            "key_exprs": [e.to_dict() for e in self.key_exprs],
            "dispatcher_ranges": [(int(lo), int(hi)) for lo, hi in self.dispatcher_ranges],
            "dispatcher_stack_window": int(self.dispatcher_stack_window),
            "dispatcher_stack_value_ranges": [
                (int(lo), int(hi)) for lo, hi in self.dispatcher_stack_value_ranges
            ],
            "custom_key_fn": wrapped_key_fn,
        }


@dataclass
class CallBoundarySpec:
    entry_va: int = 0
    entry_end_va: int = 0
    vm_ranges: Sequence[tuple[int, int]] = ()
    native_call_ranges: Sequence[tuple[int, int]] = ()
    noop_vas: Sequence[int] = ()
    custom_symbols: Dict[int, tuple[str, int] | tuple[str, int, int]] = field(default_factory=dict)
    force_succ: Dict[int, int] = field(default_factory=dict)
    stack_out_param_sync_bytes: int = 32
    custom_call_fn: Optional[Callable[[ConcolicStateProxy, int], Optional[tuple[str, int]]]] = None

    def to_dict(self) -> Dict[str, Any]:
        wrapped_call_fn = None
        if self.custom_call_fn is not None:
            fn = self.custom_call_fn
            wrapped_call_fn = lambda cap, target_va: fn(ConcolicStateProxy(cap), target_va)
        return {
            "entry_va": int(self.entry_va),
            "entry_end_va": int(self.entry_end_va),
            "vm_ranges": [(int(lo), int(hi)) for lo, hi in self.vm_ranges],
            "native_call_ranges": [(int(lo), int(hi)) for lo, hi in self.native_call_ranges],
            "noop_vas": [int(v) for v in self.noop_vas],
            "custom_symbols": {
                int(k): (
                    (str(v[0]), int(v[1]), int(v[2]))
                    if len(v) >= 3
                    else (str(v[0]), int(v[1]))
                )
                for k, v in self.custom_symbols.items()
            },
            "force_succ": {int(k): int(v) for k, v in self.force_succ.items()},
            "stack_out_param_sync_bytes": int(self.stack_out_param_sync_bytes),
            "custom_call_fn": wrapped_call_fn,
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
    num_args: int = 4
    symbolic_caller_stack_args: bool = True
    arenas: Sequence[MemoryArena] = ()
    node_key: NodeKeySpec = field(default_factory=NodeKeySpec)
    call_boundary: CallBoundarySpec = field(default_factory=CallBoundarySpec)
    max_nodes: int = 25000
    max_node_revisits: int = 16
    optimize: bool = True
    run_cobra_mba: bool = False

    def to_dict(self) -> Dict[str, Any]:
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
            "num_args": self.num_args,
            "symbolic_caller_stack_args": self.symbolic_caller_stack_args,
            "arenas": [{"name": a.name, "base_va": a.base_va, "size": a.size} for a in self.arenas],
            "node_key": self.node_key.to_dict(),
            "call_boundary": self.call_boundary.to_dict(),
            "max_nodes": self.max_nodes,
            "max_node_revisits": self.max_node_revisits,
            "optimize": self.optimize,
            "run_cobra_mba": self.run_cobra_mba,
        }


@dataclass(frozen=True)
class ConcolicResult:
    ir: LiftedIR
    nodes_emitted: int
    unique_vstates: int
    external_calls: int
    vm_exits: int
    merge_widens: int
    vip_symbolized: bool


class ConcolicStateProxy:
    def __init__(self, handle: Any):
        self._handle = handle

    def reg(self, name: str) -> Optional[int]:
        return _native.state_view_read_reg(self._handle, name)

    def mem(self, va: int, size: int = 8) -> Optional[int]:
        return _native.state_view_read_mem(self._handle, va, size)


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
) -> CoBRAResult:
    """Simplify a standalone MBA expression string via Trail of Bits' CoBRA + Z3 proof."""
    d = _native.cobra_simplify_expr(expr, bitwidth, bool(verify_z3), max_vars)
    return CoBRAResult(
        simplified=bool(d["simplified"]),
        verified=bool(d["verified"]),
        z3_proven=bool(d["z3_proven"]),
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


class OverlayMap:
    """Layered virtual memory map supporting Constant / Mutable / Volatile overlays."""

    CONSTANT = 0
    MUTABLE = 1
    VOLATILE = 2

    def __init__(self, handle: Any = None):
        self._handle = handle if handle is not None else _native.overlay_create()

    def clone(self) -> "OverlayMap":
        return OverlayMap(_native.overlay_clone(self._handle))

    def add_const(self, va: int, data: bytes, label: str = "const_overlay") -> "OverlayMap":
        _native.overlay_add_region(self._handle, va, data, self.CONSTANT, label)
        return self

    def add_mutable(self, va: int, data: bytes, label: str = "mutable_overlay") -> "OverlayMap":
        _native.overlay_add_region(self._handle, va, data, self.MUTABLE, label)
        return self

    def add_volatile(self, va: int, data: bytes, label: str = "volatile_overlay") -> OverlayMap:
        _native.overlay_add_region(self._handle, va, data, self.VOLATILE, label)
        return self

    def find_bytes(
        self,
        pattern: bytes,
        *,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]:
        return _native.overlay_find_bytes(self._handle, pattern, start_va, end_va, max_hits)

    def find_pattern(
        self,
        pattern: str,
        *,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]:
        return _native.overlay_find_pattern(self._handle, pattern, start_va, end_va, max_hits)

    def mark_const(self, va: int, size: int, label: str = "const_mark") -> bool:
        return bool(_native.overlay_mark_const(self._handle, va, size, label))

    def read(self, va: int, size: int, *, const_only: bool = False) -> Optional[bytes]:
        """Read `size` bytes from any mapped overlay region (including mutable/zero-filled BSS).

        Pass `const_only=True` (or use `read_const_bytes`) to return `None` unless the entire
        range is marked constant (matching `read_const_uint`).
        """
        if const_only and not self.is_constant(va, size):
            return None
        return _native.overlay_read(self._handle, va, size)

    def read_bytes(self, va: int, size: int, *, const_only: bool = False) -> bytes:
        """Read `size` bytes at `va` or raise KeyError if unmapped/truncated (or non-constant when `const_only=True`)."""
        if const_only and not self.is_constant(va, size):
            raise KeyError(f"Non-constant range at {va:#x} (size={size})")
        data = self.read(va, size)
        if data is None or len(data) != size:
            raise KeyError(f"Unmapped or truncated read at {va:#x} (size={size})")
        return data

    def read_const_bytes(self, va: int, size: int) -> Optional[bytes]:
        """Read `size` bytes only if `[va, va + size)` is marked constant; otherwise `None`."""
        return self.read(va, size, const_only=True)

    def read_const_uint(self, va: int, width: int) -> Optional[int]:
        return _native.overlay_read_const_uint(self._handle, va, width)

    def is_constant(self, va: int, size: int = 1) -> bool:
        return bool(_native.overlay_is_constant(self._handle, va, size))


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


class LiftedIR:
    """Wrapper around a lifted LLVM 19 Module with pass helpers and COFF emission."""

    def __init__(self, handle: Any, project: Optional["Project"] = None, va: int = 0):
        self._handle = handle
        self._project = project
        self._va = va
        self._version = 0

    @classmethod
    def from_bitcode(cls, bitcode: bytes, arch: str = "x86_64", entry_va: int = 0) -> "LiftedIR":
        """Reconstruct a LiftedIR from serialized LLVM bitcode."""
        return cls(_native.module_from_bitcode(bitcode, arch, int(entry_va)), va=int(entry_va))

    @classmethod
    def from_ir(cls, ir_text: str, arch: str = "x86_64", entry_va: int = 0) -> "LiftedIR":
        """Parse textual LLVM IR into a verified LiftedIR."""
        return cls(_native.module_from_ir(ir_text, arch, int(entry_va)), va=int(entry_va))

    def apply_pass(self, fn: Callable[[str], str]) -> "LiftedIR":
        """Apply a Python IR transform `(ir_text: str) -> str` in-place and sync workspace."""
        arch = self._project.arch if self._project is not None else "x86_64"
        new_ir_text = fn(self.text)
        new_handle = _native.module_from_ir(new_ir_text, arch, int(self._va))
        ok, err = _native.module_verify(new_handle)
        if not ok:
            raise ValueError(f"CustomPass produced invalid LLVM IR: {err}")
        self._handle = new_handle
        self._sync_workspace()
        return self

    @property
    def text(self) -> str:
        return _native.module_ir_string(self._handle)

    def __str__(self) -> str:
        return self.text

    @property
    def bitcode(self) -> bytes:
        return _native.module_bitcode(self._handle)

    @property
    def metrics(self) -> IRMetrics:
        return IRMetrics.from_dict(_native.module_metrics(self._handle))

    @property
    def external_call_targets(self) -> List[int]:
        """Returns sorted unique target VAs referenced as `@__karyo_va_<hex>` in this IR."""
        seen: set[int] = set()
        for m in _re.finditer(r"@__karyo_va_([0-9a-fA-F]+)\b", self.text):
            seen.add(int(m.group(1), 16))
        return sorted(seen)

    def verify(self) -> tuple[bool, str]:
        return _native.module_verify(self._handle)

    @property
    def blocks(self) -> List[IRBasicBlock]:
        """Structured read-only view of basic blocks, instructions, operands, and `!karyo.va`."""
        raw = _native.module_inspect_blocks(self._handle)
        return [IRBasicBlock.from_dict(b, ir_version=self._version) for b in raw]

    def instructions(self) -> List[IRInstruction]:
        """Flat list of all instructions across `self.blocks`."""
        return [ins for bb in self.blocks for ins in bb.insts]

    def _check_fresh(self, inst: IRInstruction) -> None:
        if inst.ir_version is not None and inst.ir_version != self._version:
            raise RuntimeError(
                f"Instruction already erased or stale ({inst.opcode} {inst.name} at "
                f"bb={inst.bb_index}, idx={inst.inst_index}); re-read ir.blocks after mutating IR"
            )

    def count_foldable(self, overlay: Optional[OverlayMap] = None) -> Dict[str, int]:
        """Diagnostic: count addrspace(1) loads eligible for scalar vs indexed-table folding."""
        ov = overlay if overlay is not None else (self._project.overlay if self._project else None)
        insts = self.instructions()
        by_pos = {(i.bb_index, i.inst_index): i for i in insts}
        const_loads = 0
        indexed_table_loads = 0
        total_as1 = 0
        for ins in insts:
            if ins.opcode != "load" or ins.addrspace != 1 or ins.bitwidth not in (8, 16, 32, 64):
                continue
            total_as1 += 1
            ptr = ins.operands[0] if ins.operands else None
            if ptr is None:
                continue
            if ptr.is_const and ptr.const_int is not None:
                if ov is None or ov.is_constant(ptr.const_int, ins.bitwidth // 8):
                    const_loads += 1
                continue
            if ptr.def_bb_index is not None and ptr.def_inst_index is not None:
                pdef = by_pos.get((ptr.def_bb_index, ptr.def_inst_index))
                if pdef is None:
                    continue
                if pdef.opcode == "inttoptr" and pdef.operands:
                    op0 = pdef.operands[0]
                    if op0.is_const and op0.const_int is not None:
                        if ov is None or ov.is_constant(op0.const_int, ins.bitwidth // 8):
                            const_loads += 1
                    elif op0.def_bb_index is not None and op0.def_inst_index is not None:
                        adef = by_pos.get((op0.def_bb_index, op0.def_inst_index))
                        if adef and adef.opcode == "add":
                            if any(o.is_const and o.const_int is not None for o in adef.operands):
                                indexed_table_loads += 1
                elif pdef.opcode == "getelementptr" and pdef.operands:
                    base = pdef.operands[0]
                    if base.is_const and base.const_int is not None:
                        indexed_table_loads += 1
        return {
            "const_loads": const_loads,
            "indexed_table_loads": indexed_table_loads,
            "total_addrspace1_loads": total_as1,
        }

    def count_resolvable(self) -> Dict[str, int]:
        """Diagnostic: count indirect branch sites eligible for `replace_indirect_br`."""
        ibr = 0
        kji = 0
        for ins in self.instructions():
            if ins.opcode == "indirectbr":
                ibr += 1
            elif ins.opcode == "call" and ins.callee == "karyo.jump_indirect":
                kji += 1
        return {"indirect_brs": ibr, "karyo_jump_indirect": kji, "total": ibr + kji}

    def fold_load_const(self, inst: IRInstruction, value: int) -> bool:
        """Fold an integer `load` instruction to `ConstantInt(value)`, erase it, and verify IR."""
        if value is None or isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"fold_load_const requires an integer value, got {value!r}")
        self._check_fresh(inst)
        ok = bool(
            _native.module_fold_load_const(
                self._handle, int(inst.bb_index), int(inst.inst_index), int(value)
            )
        )
        self._sync_workspace()
        return ok

    def fold_table_load(
        self,
        inst: IRInstruction,
        base_va: int,
        lo: int,
        hi: int,
        overlay: Optional[OverlayMap] = None,
        *,
        require_const: bool = False,
    ) -> bool:
        """Fold an indexed addrspace(1) table load `load(inttoptr(add(i, base_va)))` over `[lo, hi)`."""
        self._check_fresh(inst)
        ov = overlay if overlay is not None else (self._project.overlay if self._project else None)
        if ov is None:
            raise ValueError("fold_table_load requires an OverlayMap (or a Project-bound LiftedIR)")
        ok = bool(
            _native.module_fold_table_load(
                self._handle,
                int(inst.bb_index),
                int(inst.inst_index),
                int(base_va),
                int(lo),
                int(hi),
                ov._handle,
                bool(require_const),
            )
        )
        self._sync_workspace()
        return ok

    def replace_uses_with_const(
        self, inst: IRInstruction, value: int, *, erase: bool = True
    ) -> bool:
        """Replace all uses of an integer instruction with `ConstantInt(value)` and verify IR."""
        if value is None or isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"replace_uses_with_const requires an integer value, got {value!r}")
        self._check_fresh(inst)
        ok = bool(
            _native.module_replace_uses_with_const(
                self._handle,
                int(inst.bb_index),
                int(inst.inst_index),
                int(value),
                bool(erase),
            )
        )
        self._sync_workspace()
        return ok

    def erase_if_dead(self, inst: IRInstruction) -> bool:
        """Erase a non-terminator instruction if it has zero remaining uses."""
        self._check_fresh(inst)
        ok = bool(
            _native.module_erase_if_dead(
                self._handle, int(inst.bb_index), int(inst.inst_index)
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def replace_indirect_br(
        self,
        inst: IRInstruction,
        cases: Dict[int, str],
        default_block: str = "",
    ) -> bool:
        """Replace an `indirectbr` or `@karyo.jump_indirect` with a verified `SwitchInst` (with PHI fixup)."""
        self._check_fresh(inst)
        norm_cases = {int(k): str(v) for k, v in cases.items()}
        ok = bool(
            _native.module_replace_indirect_br(
                self._handle,
                int(inst.bb_index),
                int(inst.inst_index),
                norm_cases,
                str(default_block),
            )
        )
        self._sync_workspace()
        return ok

    def redirect_branch(self, inst: IRInstruction, old_succ: str, new_succ: str) -> bool:
        """Redirect terminator edges `old_succ` -> `new_succ` with PHI fixup & SSA verification."""
        self._check_fresh(inst)
        ok = bool(
            _native.module_redirect_branch(
                self._handle,
                int(inst.bb_index),
                int(inst.inst_index),
                str(old_succ),
                str(new_succ),
            )
        )
        self._sync_workspace()
        return ok

    def fold_overlay(self, overlay: OverlayMap) -> int:
        count = int(_native.module_fold_overlay(self._handle, overlay._handle))
        self._sync_workspace()
        return count

    def promote_stack(self) -> int:
        count = int(_native.module_promote_stack(self._handle))
        self._sync_workspace()
        return count

    def cleanup_partial_regs(self) -> int:
        count = int(_native.module_cleanup_partial_regs(self._handle))
        self._sync_workspace()
        return count

    def find_dispatchers(self) -> List[DispatcherInfo]:
        raw_list = _native.module_find_dispatchers(self._handle)
        return [
            DispatcherInfo(
                block_name=d["block_name"],
                pred_count=int(d["pred_count"]),
                succ_count=int(d["succ_count"]),
                resolvable_preds=int(d["resolvable_preds"]),
                has_switch=bool(d["has_switch"]),
                state_phis=list(d["state_phis"]),
            )
            for d in raw_list
        ]

    def specialize_paths(
        self,
        *,
        target_blocks: Optional[Sequence[str]] = None,
        state_phis: Optional[Sequence[str]] = None,
        max_hops: int = 24,
        max_iters: int = 64,
        overlay: Optional[OverlayMap] = None,
    ) -> int:
        ov_handle = overlay._handle if overlay is not None else None
        count = int(
            _native.module_specialize_paths(
                self._handle,
                list(target_blocks) if target_blocks is not None else None,
                list(state_phis) if state_phis is not None else None,
                max_hops,
                max_iters,
                ov_handle,
            )
        )
        self._sync_workspace()
        return count

    def simplify_mba(self) -> int:
        count = int(_native.module_simplify_mba(self._handle))
        self._sync_workspace()
        return count

    def cobra_simplify(
        self,
        *,
        verify_z3: bool = True,
        max_vars: int = 16,
        min_ast_size: int = 3,
    ) -> int:
        """Simplify MBA expression trees in this LLVM IR module via Trail of Bits' CoBRA."""
        count = int(
            _native.module_simplify_mba_cobra(
                self._handle, bool(verify_z3), max_vars, min_ast_size
            )
        )
        self._sync_workspace()
        return count

    def fold_opaque_predicates(
        self,
        overlay: Optional[OverlayMap] = None,
        timeout_ms: int = 1000,
    ) -> int:
        ov_handle = overlay._handle if overlay is not None else None
        count = int(_native.module_fold_opaque_predicates(self._handle, ov_handle, timeout_ms))
        self._sync_workspace()
        return count

    def enumerate_indirect_targets(
        self,
        overlay: Optional[OverlayMap] = None,
        max_targets: int = 32,
        timeout_ms: int = 1500,
    ) -> List[Dict[str, Any]]:
        ov_handle = overlay._handle if overlay is not None else None
        return _native.module_enumerate_indirect_targets(
            self._handle, ov_handle, max_targets, timeout_ms
        )

    def resolve_indirect_branches(
        self,
        overlay: Optional[OverlayMap] = None,
        max_targets: int = 32,
        timeout_ms: int = 1500,
    ) -> int:
        ov_handle = overlay._handle if overlay is not None else None
        count = int(
            _native.module_resolve_indirect_branches(
                self._handle, ov_handle, max_targets, timeout_ms
            )
        )
        self._sync_workspace()
        return count

    def promote_memory_arena(self, base_va: int, size: int, name: str = "karyo_arena", zero_init: bool = False) -> int:
        count = int(_native.module_promote_memory_arena(self._handle, base_va, size, name, zero_init))
        self._sync_workspace()
        return count

    def cleanup_split_phis(self) -> int:
        count = int(_native.module_cleanup_split_phis(self._handle))
        self._sync_workspace()
        return count

    def run_passes(
        self,
        pipeline: Union[str, PassSpec, CustomPass, Iterable[Union[str, PassSpec, CustomPass]]],
        overlay: Optional[OverlayMap] = None,
    ) -> IRMetrics:
        ov_handle = overlay._handle if overlay is not None else None
        if isinstance(pipeline, str):
            raw = _native.module_run_passes(self._handle, pipeline, ov_handle)
            self._sync_workspace()
            return IRMetrics.from_dict(raw)

        if isinstance(pipeline, (PassSpec, CustomPass)):
            items = [pipeline]
        else:
            items = list(pipeline)
        if not any(isinstance(p, CustomPass) for p in items):
            pipe_str = format_pipeline(items)
            raw = _native.module_run_passes(self._handle, pipe_str, ov_handle)
            self._sync_workspace()
            return IRMetrics.from_dict(raw)

        chunk: List[Union[str, PassSpec]] = []
        for p in items:
            if isinstance(p, CustomPass):
                if chunk:
                    _native.module_run_passes(self._handle, format_pipeline(chunk), ov_handle)
                    chunk.clear()
                self.apply_pass(p.fn)
            else:
                chunk.append(p)
        if chunk:
            raw = _native.module_run_passes(self._handle, format_pipeline(chunk), ov_handle)
            self._sync_workspace()
            return IRMetrics.from_dict(raw)
        return self.metrics

    optimize = run_passes

    def optimize_if_smaller(
        self,
        pipeline: Union[str, Iterable[Union[str, PassSpec, CustomPass]]],
        overlay: Optional[OverlayMap] = None,
    ) -> tuple[bool, IRMetrics]:
        """Run `pipeline` and keep the result only if instruction count strictly decreases."""
        before_bc = self.bitcode
        before_m = self.metrics
        after_m = self.run_passes(pipeline, overlay=overlay)
        if after_m.insn_count < before_m.insn_count:
            return True, after_m
        arch = self._project.arch if self._project is not None else "x86_64"
        self._handle = _native.module_from_bitcode(before_bc, arch, int(self._va))
        self._sync_workspace()
        return False, before_m

    def emit_coff(self, out_path: Optional[Union[str, Path]] = None) -> bytes:
        obj = _native.module_emit_coff(self._handle)
        if out_path is not None:
            Path(out_path).write_bytes(obj)
        return obj

    def _sync_workspace(self) -> None:
        self._version += 1
        if self._project is not None and self._va != 0:
            _native.ws_save_ir(self._project._handle, self._va, self._handle)


class Experiment:
    """Transactional experimental deobfuscation session with automatic rollback."""

    def __init__(self, project: "Project", name: str):
        self._project = project
        self.name = name
        self.branch: str = ""
        self.base_commit: str = ""
        self._active = False
        self._committed = False

    def __enter__(self) -> "Experiment":
        self.base_commit = self._project.head
        self.branch = _native.ws_begin_experiment(self._project._handle, self.name)
        self._active = True
        self._committed = False
        return self

    def diff(self, fn: Union[int, "Function"]) -> ExperimentDiff:
        va = fn.va if isinstance(fn, Function) else int(fn)
        d = _native.ws_diff_function(self._project._handle, va, self.base_commit, "")
        return ExperimentDiff(**d)

    def verify_equiv(
        self,
        fn_or_ir_a: Union[int, "Function", LiftedIR],
        ir_b: Optional[LiftedIR] = None,
        overlay: Optional[OverlayMap] = None,
        fuzz_rounds: int = 64,
        timeout_ms: int = 5000,
        max_loop_iters: int = 4,
    ) -> _z3_mod.EquivProof:
        """Proves equivalence between experiment base commit IR and staged IR (or two LiftedIRs)."""
        if isinstance(fn_or_ir_a, LiftedIR):
            if ir_b is None:
                raise ValueError("ir_b is required when first argument is a LiftedIR")
            return _z3_mod.verify_equiv(
                fn_or_ir_a, ir_b, overlay=overlay, fuzz_rounds=fuzz_rounds,
                timeout_ms=timeout_ms, max_loop_iters=max_loop_iters
            )
        fn = fn_or_ir_a if isinstance(fn_or_ir_a, Function) else self._project.func(int(fn_or_ir_a))
        base_ir = fn.load_ir(self.base_commit)
        if base_ir is None:
            raise RuntimeError(f"No baseline IR committed at {self.base_commit} for {hex(fn.va)}")
        cand_ir = ir_b if ir_b is not None else fn.load_ir("")
        if cand_ir is None:
            raise RuntimeError(f"No candidate IR staged for {hex(fn.va)}")
        ov = overlay if overlay is not None else fn.overlay
        return _z3_mod.verify_equiv(
            base_ir, cand_ir, overlay=ov, fuzz_rounds=fuzz_rounds,
            timeout_ms=timeout_ms, max_loop_iters=max_loop_iters
        )

    def verify_by_emulation(
        self,
        fn: Union[int, "Function"],
        inputs: Optional[Sequence[InputCase]] = None,
        candidate: Optional[LiftedIR] = None,
        use_raw_state_shim: bool = False,
        stub_iat: bool = True,
        max_insns: int = 100000,
    ) -> DifferentialTestResult:
        """Links & relocates the staged (or `candidate`) IR into an in-memory patched PE image
        and verifies equivalence against the original function across `inputs`."""
        f_obj = fn if isinstance(fn, Function) else self._project.func(int(fn))
        return f_obj.verify_by_emulation(
            candidate=candidate,
            inputs=inputs,
            use_raw_state_shim=use_raw_state_shim,
            stub_iat=stub_iat,
            max_insns=max_insns,
        )

    def commit(self, message: str = "", metrics: Optional[Dict[str, Any]] = None) -> str:
        if not self._active:
            raise RuntimeError("Experiment is not active")
        msg = message or f"Experiment {self.name}"
        mjson = json.dumps(metrics or {})
        cid = _native.ws_commit_experiment(self._project._handle, msg, mjson)
        self._committed = True
        self._active = False
        return cid

    def rollback(self) -> None:
        if self._active:
            _native.ws_rollback_experiment(self._project._handle)
            self._active = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._active and not self._committed:
            self.rollback()
        return False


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
        **kwargs,
    ) -> ConcolicResult:
        cfg = config if config is not None else ConcolicConfig()
        if cfg.entry_va == 0:
            cfg.entry_va = self.va
        if vpc_expr is not None:
            cfg.node_key.vpc_expr = vpc_expr
        if arenas:
            cfg.arenas = arenas
        for k, v in kwargs.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        if self._project.arch == "x86":
            if cfg.stack_base == 0x5000000F0000:
                cfg.stack_base = 0x500F0000
            if cfg.stack_top == 0x500000100000:
                cfg.stack_top = 0x50100000
            if cfg.sentinel_va == 0x500000FFFF:
                cfg.sentinel_va = 0x5000FFFF
        return self._project.explore_concolic(cfg, overlay=overlay)


class Project:
    """Top-level OOP Karyo Project wrapping a Windows PE binary and SQLite workspace."""

    def __init__(self, handle: Any):
        self._handle = handle
        self._info = _native.project_info(handle)

    @property
    def arch(self) -> str:
        return self._info["arch"]

    @property
    def image_base(self) -> int:
        return self._info["image_base"]

    @property
    def entry_point(self) -> int:
        return self._info["entry_point"]

    @property
    def path(self) -> str:
        return self._info["path"]

    @property
    def sha256(self) -> str:
        return self._info["sha256"]

    @property
    def workspace_dir(self) -> str:
        return self._info["workspace_dir"]

    @property
    def sections(self) -> List[Dict[str, Any]]:
        return _native.project_sections(self._handle)

    @property
    def imports(self) -> List[Dict[str, Any]]:
        return _native.project_imports(self._handle)

    @property
    def exports(self) -> List[Dict[str, Any]]:
        return _native.project_exports(self._handle)

    @property
    def pdata_entries(self) -> List[PDataEntry]:
        return [PDataEntry(**p) for p in _native.project_pdata_entries(self._handle)]

    @property
    def overlay(self) -> OverlayMap:
        return OverlayMap(_native.project_base_overlay(self._handle))

    @property
    def functions(self) -> List[Function]:
        return [Function(self, **f) for f in _native.project_functions(self._handle)]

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

    def add_function(self, va: int, name: Optional[str] = None, size_hint: int = 0) -> Function:
        """Register a function VA in the workspace so it appears in `functions` and `triage()`."""
        _native.project_add_function(self._handle, int(va), name or "", int(size_hint))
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
            entries = [TriageEntry(**r) for r in _native.project_triage(self._handle, max(len(self.functions), limit))]
            va_set = {int(v) for v in vas}
            entries = [e for e in entries if e.va in va_set]
        else:
            fetch = limit if (min_cc <= 0 and section is None) else max(limit, len(self.functions))
            entries = [TriageEntry(**r) for r in _native.project_triage(self._handle, fetch)]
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
        return _native.ws_current_branch(self._handle)

    @property
    def head(self) -> str:
        return _native.ws_head_commit(self._handle)

    @property
    def branches(self) -> List[str]:
        return _native.ws_branches(self._handle)

    def history(self, limit: int = 50) -> List[Dict[str, Any]]:
        return _native.ws_history(self._handle, limit)

    def experiment(self, name: str) -> Experiment:
        return Experiment(self, name)

    def checkout(self, ref: str) -> None:
        _native.ws_checkout(self._handle, ref)

    def diff(self, fn: Union[int, Function], from_ref: str = "HEAD", to_ref: str = "") -> ExperimentDiff:
        va = fn.va if isinstance(fn, Function) else int(fn)
        return ExperimentDiff(**_native.ws_diff_function(self._handle, va, from_ref, to_ref))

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
        return _native.project_disasm(self._handle, va, max_insns, ov_handle)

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
        cfg_mode = 1 if mode == "cfg" else 0
        ov_handle = overlay._handle if overlay is not None else None
        return _native.project_show_disassembly(self._handle, va, max_insns, cfg_mode, 1 if show_bytes else 0, ov_handle)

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
    ) -> EmulationResult:
        va = self._resolve_va(va_or_fn)
        ov_handle = overlay._handle if overlay is not None else None
        raw = _native.project_emulate_function(
            self._handle,
            va,
            ov_handle,
            regs,
            stop_va,
            max_insns,
            snapshot_ranges,
            record_trace,
            list(stack_args) if stack_args is not None else None,
            stub_iat,
            1 if map_teb_peb else 0,
            stack_base_override,
            list(watch_write_ranges) if watch_write_ranges is not None else None,
            max_write_events,
            stop_after_indirect_jumps,
            list(break_on_pcs) if break_on_pcs is not None else None,
            list(watch_pcs) if watch_pcs is not None else None,
            max_bp_hits,
            1 if capture_write_regs else 0,
        )
        raw["mem_writes"] = [MemWriteEvent(**mw) for mw in raw.get("mem_writes", [])]
        raw["bp_hits"] = [BreakpointHit(**bh) for bh in raw.get("bp_hits", [])]
        return EmulationResult(**raw)

    def explore_concolic(
        self,
        config: ConcolicConfig,
        *,
        overlay: Optional[OverlayMap] = None,
    ) -> ConcolicResult:
        ov_handle = overlay._handle if overlay is not None else None
        raw = _native.project_explore_concolic(self._handle, config.to_dict(), ov_handle)
        mod = LiftedIR(raw["module"], project=self, va=config.entry_va)
        return ConcolicResult(
            ir=mod,
            nodes_emitted=raw["nodes_emitted"],
            unique_vstates=raw["unique_vstates"],
            external_calls=raw["external_calls"],
            vm_exits=raw["vm_exits"],
            merge_widens=raw["merge_widens"],
            vip_symbolized=raw["vip_symbolized"],
        )

    def explore_concolic_batch(
        self,
        configs: Sequence[ConcolicConfig],
        *,
        overlay: Optional[OverlayMap] = None,
    ) -> List[ConcolicResult]:
        ov_handle = overlay._handle if overlay is not None else None
        cfg_dicts = []
        for c in configs:
            if self.arch == "x86":
                if c.stack_base == 0x5000000F0000:
                    c.stack_base = 0x500F0000
                if c.stack_top == 0x500000100000:
                    c.stack_top = 0x50100000
                if c.sentinel_va == 0x500000FFFF:
                    c.sentinel_va = 0x5000FFFF
            cfg_dicts.append(c.to_dict())
        raw_list = _native.project_explore_concolic_batch(self._handle, cfg_dicts, ov_handle)
        out: List[ConcolicResult] = []
        for c, raw in zip(configs, raw_list):
            mod = LiftedIR(raw["module"], project=self, va=c.entry_va)
            out.append(
                ConcolicResult(
                    ir=mod,
                    nodes_emitted=raw["nodes_emitted"],
                    unique_vstates=raw["unique_vstates"],
                    external_calls=raw["external_calls"],
                    vm_exits=raw["vm_exits"],
                    merge_widens=raw["merge_widens"],
                    vip_symbolized=raw["vip_symbolized"],
                )
            )
        return out

    def patch_binary(
        self,
        output_path: Union[str, Path],
        functions: Iterable[Union[int, Function, LiftedIR, ConcolicResult]],
        use_raw_state_shim: bool = False,
        wipe_ranges: Optional[Sequence[tuple[int, int]]] = None,
        extra_symbols: Optional[Dict[str, int]] = None,
    ) -> PatchReport:
        vas = [
            f.va
            if isinstance(f, Function)
            else f._va
            if isinstance(f, LiftedIR)
            else f.ir._va
            if isinstance(f, ConcolicResult)
            else int(f)
            for f in functions
        ]
        raw = _native.project_patch_binary(
            self._handle,
            str(output_path),
            vas,
            use_raw_state_shim,
            list(wipe_ranges) if wipe_ranges is not None else None,
            dict(extra_symbols) if extra_symbols is not None else None,
        )
        recs = [PatchedFunctionRecord(**r) for r in raw["functions"]]
        return PatchReport(
            output_path=raw["output_path"],
            karyo_section_va=raw["karyo_section_va"],
            karyo_section_size=raw["karyo_section_size"],
            base_relocations_added=raw["base_relocations_added"],
            functions=recs,
        )

    def differential_test(
        self,
        fn: Union[int, Function],
        patched_pe_path: Union[str, Path],
        num_vectors: int = 24,
    ) -> DifferentialTestResult:
        va = fn.va if isinstance(fn, Function) else int(fn)
        raw = _native.project_differential_test_patched(
            self._handle, va, str(patched_pe_path), num_vectors
        )
        return DifferentialTestResult(**raw)


def create(binary_path: Union[str, Path], workspace_dir: Union[str, Path]) -> Project:
    return Project(_native.project_create(str(binary_path), str(workspace_dir)))


def open(workspace_dir: Union[str, Path]) -> Project:
    return Project(_native.project_open(str(workspace_dir)))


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
    return Project(_native.project_from_raw_code(arch, image_base, code_va, code, str(workspace_dir)))
