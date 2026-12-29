"""LLVM IR container, inspection, graph queries, and mutation verbs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from .project import Project

from ._native_loader import _native
from .overlay import OverlayMap
from .passes import CustomPass, PassSpec, format_pipeline
from .types import (
    DispatcherInfo,
    GlobalMemoryCluster,
    IndirectSiteBlocker,
    IRBasicBlock,
    IRInstruction,
    IRMetrics,
    IRValue,
    ResidualLoadReport,
)


class IRGraph:
    """Pre-indexed immutable SSA def-use and CFG snapshot of a `LiftedIR`."""

    def __init__(self, blocks: Sequence[IRBasicBlock], ir_version: int = 0):
        self.ir_version = ir_version
        self.blocks: Tuple[IRBasicBlock, ...] = tuple(blocks)
        self._blocks_by_name: Dict[str, IRBasicBlock] = {}
        self._inst_by_pos: Dict[tuple[int, int], IRInstruction] = {}
        self._def_by_name: Dict[str, IRInstruction] = {}
        self._users_by_pos: Dict[tuple[int, int], List[IRInstruction]] = {}
        self._users_by_name: Dict[str, List[IRInstruction]] = {}
        self._site_by_id: Dict[int, IRInstruction] = {}
        all_insts: List[IRInstruction] = []

        for bb in self.blocks:
            self._blocks_by_name[bb.name] = bb
            for ins in bb.insts:
                all_insts.append(ins)
                self._inst_by_pos[(ins.bb_index, ins.inst_index)] = ins
                if ins.name:
                    self._def_by_name[ins.name] = ins
                if (
                    ins.is_karyo_indirect_br()
                    and len(ins.operands) >= 3
                    and ins.operands[2].const_int is not None
                ):
                    self._site_by_id[int(ins.operands[2].const_int)] = ins
                seen_pos: set[tuple[int, int]] = set()
                seen_names: set[str] = set()
                for op in ins.operands:
                    if op.def_bb_index is not None and op.def_inst_index is not None:
                        dpos = (op.def_bb_index, op.def_inst_index)
                        if dpos not in seen_pos:
                            seen_pos.add(dpos)
                            self._users_by_pos.setdefault(dpos, []).append(ins)
                    if op.name and op.name not in seen_names:
                        seen_names.add(op.name)
                        self._users_by_name.setdefault(op.name, []).append(ins)

        self._all_insts: Tuple[IRInstruction, ...] = tuple(all_insts)

    @staticmethod
    def _norm_ssa_name(ssa_name: str) -> str:
        return ssa_name if ssa_name.startswith("%") else f"%{ssa_name}"

    def block(self, name: str) -> Optional[IRBasicBlock]:
        """Look up a basic block by name in O(1)."""
        return self._blocks_by_name.get(name)

    def inst_at(self, bb_index: int, inst_index: int) -> Optional[IRInstruction]:
        """Look up an instruction by `(bb_index, inst_index)` in O(1)."""
        return self._inst_by_pos.get((bb_index, inst_index))

    def site_inst(self, site_id: int) -> Optional[IRInstruction]:
        """Look up the `@karyo.jump_indirect` instruction matching `site.site_id` in O(1)."""
        return self._site_by_id.get(int(site_id))

    def preds(self, bb_name: str) -> Tuple[str, ...]:
        """Return predecessor block names for `bb_name`."""
        bb = self._blocks_by_name.get(bb_name)
        return bb.preds if bb is not None else ()

    def succs(self, bb_name: str) -> Tuple[str, ...]:
        """Return successor block names for `bb_name`."""
        bb = self._blocks_by_name.get(bb_name)
        return bb.succs if bb is not None else ()

    def instructions(self) -> Tuple[IRInstruction, ...]:
        """Return all instructions in basic-block order."""
        return self._all_insts

    def def_of(self, val_or_name: Union[IRValue, str]) -> Optional[IRInstruction]:
        """Look up the defining `IRInstruction` for an `IRValue` or SSA name."""
        if isinstance(val_or_name, IRValue):
            if val_or_name.def_bb_index is not None and val_or_name.def_inst_index is not None:
                found = self._inst_by_pos.get(
                    (val_or_name.def_bb_index, val_or_name.def_inst_index)
                )
                if found is not None:
                    return found
            if val_or_name.name:
                return self._def_by_name.get(self._norm_ssa_name(val_or_name.name))
            return None
        return self._def_by_name.get(self._norm_ssa_name(val_or_name))

    def users_of(
        self, target: Union[IRInstruction, IRValue, str]
    ) -> Tuple[IRInstruction, ...]:
        """Return all `IRInstruction`s referencing `target`."""
        if isinstance(target, IRInstruction):
            return tuple(self._users_by_pos.get((target.bb_index, target.inst_index), ()))
        if isinstance(target, IRValue):
            if target.def_bb_index is not None and target.def_inst_index is not None:
                return tuple(
                    self._users_by_pos.get((target.def_bb_index, target.def_inst_index), ())
                )
            if target.name:
                return tuple(self._users_by_name.get(self._norm_ssa_name(target.name), ()))
            return ()
        return tuple(self._users_by_name.get(self._norm_ssa_name(target), ()))

    def sccs(self, graph: str = "cfg") -> List[set[str]]:
        """Compute Tarjan strongly connected components over `'cfg'` (blocks) or `'ssa'` (def-use)."""
        adj: Dict[str, List[str]] = {}
        if graph == "cfg":
            for bb in self.blocks:
                adj[bb.name] = list(bb.succs)
        elif graph == "ssa":
            defined: set[str] = set()
            for ins in self._all_insts:
                if ins.name:
                    defined.add(ins.name)
                    adj.setdefault(ins.name, [])
            for ins in self._all_insts:
                if not ins.name:
                    continue
                for op in ins.operands:
                    if op.name in defined:
                        adj[op.name].append(ins.name)
        else:
            raise ValueError(f"sccs() graph must be 'cfg' or 'ssa', got {graph!r}")

        index_counter = 0
        indices: Dict[str, int] = {}
        lowlink: Dict[str, int] = {}
        stack: List[str] = []
        on_stack: set[str] = set()
        result: List[set[str]] = []

        # Iterative Tarjan to avoid Python recursion limits on large IR graphs
        for start in adj:
            if start in indices:
                continue
            call_stack: List[tuple[str, int]] = [(start, 0)]
            indices[start] = lowlink[start] = index_counter
            index_counter += 1
            stack.append(start)
            on_stack.add(start)

            while call_stack:
                v, ni = call_stack[-1]
                neighbors = adj.get(v, [])
                if ni < len(neighbors):
                    call_stack[-1] = (v, ni + 1)
                    w = neighbors[ni]
                    if w not in adj:
                        continue
                    if w not in indices:
                        indices[w] = lowlink[w] = index_counter
                        index_counter += 1
                        stack.append(w)
                        on_stack.add(w)
                        call_stack.append((w, 0))
                    elif w in on_stack:
                        if indices[w] < lowlink[v]:
                            lowlink[v] = indices[w]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[v] < lowlink[parent]:
                            lowlink[parent] = lowlink[v]
                    if lowlink[v] == indices[v]:
                        comp: set[str] = set()
                        while True:
                            w = stack.pop()
                            on_stack.discard(w)
                            comp.add(w)
                            if w == v:
                                break
                        result.append(comp)
        return result


class IRTransaction:
    """Transactional batch builder for mutating a `LiftedIR` with single-verify commit."""

    def __init__(self, ir: "LiftedIR"):
        self._ir = ir
        self._ops: List[Any] = []
        self._closed = False
        self.applied: int = 0

    def __enter__(self) -> "IRTransaction":
        if self._closed:
            raise RuntimeError("IRTransaction already closed")
        return self

    def _queue(self, op: Any) -> None:
        if self._closed:
            raise RuntimeError("IRTransaction already closed")
        self._ops.append(op)

    def replace_const(self, inst: IRInstruction, value: int, *, erase: bool = True) -> None:
        if value is None or isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"replace_const requires an integer value, got {value!r}")
        self._ir._check_fresh(inst)
        self._queue(
            _native.IRTransactionOp.replace_const(
                int(inst.bb_index), int(inst.inst_index), int(value), bool(erase)
            )
        )

    def fold_icmp(self, inst: IRInstruction, value: bool) -> None:
        self._ir._check_fresh(inst)
        self._queue(
            _native.IRTransactionOp.fold_icmp(
                int(inst.bb_index), int(inst.inst_index), bool(value)
            )
        )

    def replace_symbol_addr(
        self, inst: IRInstruction, symbol_name: str, *, erase: bool = True
    ) -> None:
        if not str(symbol_name).lstrip("@"):
            raise ValueError("replace_symbol_addr requires a non-empty symbol_name")
        self._ir._check_fresh(inst)
        self._queue(
            _native.IRTransactionOp.replace_symbol_addr(
                int(inst.bb_index), int(inst.inst_index), str(symbol_name), bool(erase)
            )
        )

    def fold_branch(self, term: IRInstruction, take_true: bool) -> None:
        self._ir._check_fresh(term)
        self._queue(
            _native.IRTransactionOp.fold_branch(
                int(term.bb_index), int(term.inst_index), bool(take_true)
            )
        )

    def redirect_branch(self, term: IRInstruction, old_succ: str, new_succ: str) -> None:
        self._ir._check_fresh(term)
        self._queue(
            _native.IRTransactionOp.redirect_branch(
                int(term.bb_index), int(term.inst_index), str(old_succ), str(new_succ)
            )
        )

    def replace_indirect_br(
        self, inst: IRInstruction, cases: Dict[int, str], default_block: str = ""
    ) -> None:
        self._ir._check_fresh(inst)
        self._queue(
            _native.IRTransactionOp.replace_indirect_br(
                int(inst.bb_index),
                int(inst.inst_index),
                {int(k): str(v) for k, v in cases.items()},
                str(default_block),
            )
        )

    def prune_switch_default(
        self, sw_inst: IRInstruction, fallback_case_val: Optional[int] = None
    ) -> None:
        self._ir._check_fresh(sw_inst)
        self._queue(
            _native.IRTransactionOp.prune_switch_default(
                int(sw_inst.bb_index),
                int(sw_inst.inst_index),
                int(fallback_case_val) if fallback_case_val is not None else None,
            )
        )

    def erase_if_dead(self, inst: IRInstruction) -> None:
        self._ir._check_fresh(inst)
        self._queue(
            _native.IRTransactionOp.erase_if_dead(int(inst.bb_index), int(inst.inst_index))
        )

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._closed = True
        if exc_type is None and self._ops:
            self.applied = int(self._ir._handle.apply_transaction(self._ops))
            if self.applied > 0:
                self._ir._sync_workspace()


class LiftedIR:
    """Wrapper around a lifted LLVM 19 Module with pass helpers and COFF emission."""

    def __init__(self, handle: Any, project: Optional["Project"] = None, va: int = 0):
        self._handle = handle
        self._project = project
        self._va = va
        self._version = 0
        self._cached_graph: Optional[IRGraph] = None

    @classmethod
    def from_bitcode(
        cls,
        bitcode: bytes,
        arch: str = "x86_64",
        entry_va: int = 0,
        project: Optional["Project"] = None,
    ) -> "LiftedIR":
        """Reconstruct a LiftedIR from serialized LLVM bitcode."""
        return cls(
            _native.LiftedModule.from_bitcode(bitcode, arch, int(entry_va)),
            project=project,
            va=int(entry_va),
        )

    @classmethod
    def from_ir(
        cls,
        ir_text: str,
        arch: str = "x86_64",
        entry_va: int = 0,
        project: Optional["Project"] = None,
    ) -> "LiftedIR":
        """Parse textual LLVM IR into a verified LiftedIR."""
        return cls(
            _native.LiftedModule.from_ir(ir_text, arch, int(entry_va)),
            project=project,
            va=int(entry_va),
        )

    def clone(self) -> "LiftedIR":
        """Return a workspace-detached deep copy in an independent LLVMContext."""
        return LiftedIR(self._handle.clone(), project=None, va=0)

    def extract_region(
        self,
        blocks: Sequence[str],
        *,
        entry_block: str = "",
        capture_live_outs: bool = True,
    ) -> "LiftedIR":
        """Extract a single-entry basic-block region into a workspace-detached `LiftedIR`."""
        if isinstance(blocks, (str, bytes)):
            raise TypeError("extract_region() expects a sequence of block names, not str or bytes")
        return LiftedIR(
            self._handle.extract_region(
                [str(b) for b in blocks],
                str(entry_block),
                bool(capture_live_outs),
            ),
            project=None,
            va=0,
        )

    def link(
        self,
        other: "LiftedIR",
        *,
        internalize: bool = False,
        always_inline: bool = False,
    ) -> "LiftedIR":
        """Link defined functions and globals from `other` into this module in-place."""
        if not isinstance(other, LiftedIR):
            raise TypeError(f"link() expects a LiftedIR, got {type(other).__name__}")
        self._handle.link(other._handle, bool(internalize), bool(always_inline))
        self._sync_workspace()
        return self

    def apply_pass(self, fn: Callable[[str], str]) -> "LiftedIR":
        """Apply a Python IR transform `(ir_text: str) -> str` in-place and sync workspace."""
        old_ir_text = self.text
        new_ir_text = fn(old_ir_text)
        if new_ir_text == old_ir_text:
            return self
        new_handle = _native.LiftedModule.from_ir_like(self._handle, new_ir_text)
        ok, err = new_handle.verify()
        if not ok:
            raise ValueError(f"CustomPass produced invalid LLVM IR: {err}")
        self._handle = new_handle
        self._sync_workspace()
        return self

    @property
    def text(self) -> str:
        return self._handle.ir_string()

    def __str__(self) -> str:
        return self.text

    @property
    def bitcode(self) -> bytes:
        return self._handle.bitcode()

    @property
    def metrics(self) -> IRMetrics:
        return self._handle.metrics()

    @property
    def extern_symbols(self) -> Dict[str, int]:
        """Returns custom external symbol -> target VA bindings recorded in `!karyo.extern_syms`."""
        return self._handle.extern_symbols()

    @property
    def image_bounds(self) -> Tuple[int, int]:
        """Returns authoritative PE image bounds `(image_base, image_end)` recorded on this module."""
        b, e = self._handle.image_bounds()
        return (int(b), int(e))

    @property
    def external_call_targets(self) -> List[int]:
        """Returns sorted unique target VAs called via `@__karyo_va_<hex>` or custom external symbols."""
        return self._handle.external_call_targets()

    @property
    def is_trace_slice(self) -> bool:
        """True iff this module carries `!karyo.trace_slice` metadata (single-trace symbolic slice)."""
        return bool(self._handle.is_trace_slice)

    def verify(self) -> tuple[bool, str]:
        return self._handle.verify()

    @property
    def blocks(self) -> List[IRBasicBlock]:
        """Structured read-only view of basic blocks, instructions, operands, and `!karyo.va`."""
        return self._handle.inspect_blocks(self._version)

    def instructions(self) -> List[IRInstruction]:
        """Flat list of all instructions across `self.blocks`."""
        return list(self.graph().instructions())

    def graph(self) -> IRGraph:
        """Return a cached, pre-indexed `IRGraph` snapshot for the current IR version."""
        if self._cached_graph is None or self._cached_graph.ir_version != self._version:
            self._cached_graph = IRGraph(self.blocks, ir_version=self._version)
        return self._cached_graph

    def edit(self) -> IRTransaction:
        """Open a transactional `IRTransaction` context manager for batched IR mutations."""
        return IRTransaction(self)

    def _check_fresh(self, inst: IRInstruction) -> None:
        if inst.ir_version is not None and inst.ir_version != self._version:
            raise RuntimeError(
                f"Instruction already erased or stale ({inst.opcode} {inst.name} at "
                f"bb={inst.bb_index}, idx={inst.inst_index}); re-read ir.blocks after mutating IR"
            )

    def count_foldable(self, overlay: Optional[OverlayMap] = None) -> Dict[str, int]:
        """Diagnostic: count addrspace(1) loads eligible for scalar vs indexed-table folding."""
        ov = overlay if overlay is not None else (self._project.overlay if self._project else None)
        g = self.graph()
        const_loads = 0
        indexed_table_loads = 0
        total_as1 = 0
        for ins in g.instructions():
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
                pdef = g.inst_at(ptr.def_bb_index, ptr.def_inst_index)
                if pdef is None:
                    continue
                if pdef.opcode == "inttoptr" and pdef.operands:
                    op0 = pdef.operands[0]
                    if op0.is_const and op0.const_int is not None:
                        if ov is None or ov.is_constant(op0.const_int, ins.bitwidth // 8):
                            const_loads += 1
                    elif op0.def_bb_index is not None and op0.def_inst_index is not None:
                        adef = g.inst_at(op0.def_bb_index, op0.def_inst_index)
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
        for ins in self.graph().instructions():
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
        ok = bool(self._handle.fold_load_const(int(inst.bb_index), int(inst.inst_index), int(value)))
        if ok:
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
            self._handle.fold_table_load(
                int(inst.bb_index),
                int(inst.inst_index),
                int(base_va),
                int(lo),
                int(hi),
                ov._handle,
                bool(require_const),
            )
        )
        if ok:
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
            self._handle.replace_uses_with_const(
                int(inst.bb_index), int(inst.inst_index), int(value), bool(erase)
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def erase_if_dead(self, inst: IRInstruction) -> bool:
        """Erase a non-terminator instruction if it has zero remaining uses."""
        self._check_fresh(inst)
        ok = bool(self._handle.erase_if_dead(int(inst.bb_index), int(inst.inst_index)))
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
        ok = bool(
            self._handle.replace_indirect_br(
                int(inst.bb_index),
                int(inst.inst_index),
                {int(k): str(v) for k, v in cases.items()},
                str(default_block),
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def redirect_branch(self, inst: IRInstruction, old_succ: str, new_succ: str) -> bool:
        """Redirect terminator edges `old_succ` -> `new_succ` with PHI fixup & SSA verification."""
        self._check_fresh(inst)
        ok = bool(
            self._handle.redirect_branch(
                int(inst.bb_index), int(inst.inst_index), str(old_succ), str(new_succ)
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def def_of(self, ssa_name: Union[IRValue, str]) -> Optional[IRInstruction]:
        """Look up the defining `IRInstruction` for an `IRValue` or SSA value name."""
        return self.graph().def_of(ssa_name)

    def users_of(self, target: Union[IRInstruction, IRValue, str]) -> List[IRInstruction]:
        """Return all `IRInstruction`s whose operands reference `target`."""
        return list(self.graph().users_of(target))

    def dominates(self, bb_a: str, bb_b: str) -> bool:
        """Return True iff basic block `bb_a` dominates `bb_b` (LLVM DominatorTree)."""
        return bool(self._handle.dominates(str(bb_a), str(bb_b)))

    def sccs(self, graph: str = "cfg") -> List[set[str]]:
        """Compute Tarjan strongly connected components over `'cfg'` (blocks) or `'ssa'` (def-use)."""
        return self.graph().sccs(graph)

    def fold_icmp(self, inst: IRInstruction, value: bool) -> bool:
        """Replace an `icmp` instruction with constant `true`/`false` and verify IR."""
        self._check_fresh(inst)
        ok = bool(self._handle.fold_icmp(int(inst.bb_index), int(inst.inst_index), bool(value)))
        if ok:
            self._sync_workspace()
        return ok

    def fold_branch(self, term: IRInstruction, take_true: bool) -> bool:
        """Rewrite conditional `br` into unconditional `br`, updating dead-successor PHIs."""
        self._check_fresh(term)
        ok = bool(self._handle.fold_branch(int(term.bb_index), int(term.inst_index), bool(take_true)))
        if ok:
            self._sync_workspace()
        return ok

    def prune_switch_default(
        self, sw_inst: IRInstruction, fallback_case_val: Optional[int] = None
    ) -> bool:
        """Redirect a `switch`'s unreachable `default:` to a case block while preserving PHI multiplicity."""
        self._check_fresh(sw_inst)
        ok = bool(
            self._handle.prune_switch_default(
                int(sw_inst.bb_index),
                int(sw_inst.inst_index),
                int(fallback_case_val) if fallback_case_val is not None else None,
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def prune_covered_switches(self) -> int:
        """Prune unreachable `switch` defaults whose boolean-domain cone is fully covered by cases."""
        count = int(self._handle.prune_covered_switches())
        if count > 0:
            self._sync_workspace()
        return count

    def canonicalize_constant_calls(
        self,
        va_ranges: Optional[Sequence[tuple[int, int]]] = None,
    ) -> int:
        """Rewrite constant-folded `call inttoptr (i64 <VA> to ptr)(...)` into `@sub_<va>` + `!karyo.extern_syms`."""
        ranges_arg = [(int(lo), int(hi)) for lo, hi in va_ranges] if va_ranges is not None else None
        count = int(self._handle.canonicalize_constant_calls(ranges_arg))
        if count > 0:
            self._sync_workspace()
        return count

    def strip_dead_timing(self) -> int:
        """Erase unused `@karyo.x86.rdtsc`, `@karyo.x86.rdtscp`, and `@karyo.x86.cpuid` calls (preserving live ones)."""
        count = int(self._handle.strip_dead_timing())
        if count > 0:
            self._sync_workspace()
        return count

    def strip_site_bundles(self) -> int:
        """Strip internal `"karyo.ret"`, `"karyo.rsp"`, `"karyo.regs"`, and `"karyo.mem"` operand bundles from call instructions."""
        count = int(self._handle.strip_site_bundles())
        if count > 0:
            self._sync_workspace()
        return count

    def set_param_range(self, arg_index: int, lo: int, hi: int) -> None:
        """Attach LLVM's native `range(iN lo, hi)` parameter attribute (half-open `[lo, hi)` mod `2^N`)
        to integer argument `arg_index` of the primary defined function."""
        if isinstance(arg_index, bool) or isinstance(lo, bool) or isinstance(hi, bool):
            raise ValueError("set_param_range arguments must be integers, not bool")
        ai = int(arg_index)
        lo_i = int(lo)
        hi_i = int(hi)
        if ai < 0 or ai >= (1 << 32):
            raise ValueError("set_param_range arg_index must be in [0, 2^32)")
        if lo_i < 0 or lo_i >= (1 << 64) or hi_i < 0 or hi_i >= (1 << 64):
            raise ValueError("set_param_range lo and hi must be in [0, 2^64)")
        self._handle.set_param_range(ai, lo_i, hi_i)
        self._sync_workspace()

    def stub_open_sites_for_preview(self, *, zero_clobber_regs: bool = False) -> int:
        """Replace open `@karyo.jump_indirect`/`@karyo.intrinsic.unexplored` sites (and optionally zero
        `@karyo.intrinsic.clobber_reg.*`) with preview-only external stubs and taint IR with `!karyo.preview_stubbed`."""
        count = int(self._handle.stub_open_sites_for_preview(bool(zero_clobber_regs)))
        if count > 0:
            self._sync_workspace()
        return count

    def replace_symbol_addr(
        self, inst: IRInstruction, symbol_name: str, *, erase: bool = True
    ) -> bool:
        """Replace an integer instruction with `ptrtoint ptr @<symbol_name> to iN`."""
        if not str(symbol_name).lstrip("@"):
            raise ValueError("replace_symbol_addr requires a non-empty symbol_name")
        self._check_fresh(inst)
        ok = bool(
            self._handle.replace_symbol_addr(
                int(inst.bb_index), int(inst.inst_index), str(symbol_name), bool(erase)
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def split_overlapping_allocas(self) -> int:
        """Split overlapping `i128`/`<2 x i64>` loads & stores on non-escaping `addrspace(0)` allocas into `i64` pairs."""
        count = int(self._handle.split_overlapping_allocas())
        if count > 0:
            self._sync_workspace()
        return count

    def eval_boolean_cone(
        self,
        inst: IRInstruction,
        *,
        strict_01: bool = True,
        max_leaves: int = 14,
    ) -> Optional[List[int]]:
        """Exact lockstep evaluation of a bounded `{0, 1}` boolean-domain cone."""
        self._check_fresh(inst)
        return self._handle.eval_boolean_cone(
            int(inst.bb_index), int(inst.inst_index), bool(strict_01), int(max_leaves)
        )

    def fold_overlay(self, overlay: OverlayMap, *, trust_const: bool = False) -> int:
        count = int(self._handle.fold_overlay(overlay._handle, bool(trust_const)))
        if count > 0:
            self._sync_workspace()
        return count

    def promote_stack(self) -> int:
        count = int(self._handle.promote_stack())
        if count > 0:
            self._sync_workspace()
        return count

    def cleanup_partial_regs(self) -> int:
        count = int(self._handle.cleanup_partial_regs())
        if count > 0:
            self._sync_workspace()
        return count

    def find_dispatchers(self) -> List[DispatcherInfo]:
        return self._handle.find_dispatchers()

    def diagnose_indirect_sites(
        self,
        *,
        overlay: Optional[OverlayMap] = None,
        site_id: int = 0,
    ) -> List[IndirectSiteBlocker]:
        """Slice open `@karyo.jump_indirect`/`@karyo.call_indirect` sites and classify why they stalled."""
        ov_handle = overlay._handle if overlay is not None else None
        return list(self._handle.diagnose_indirect_sites(ov_handle, int(site_id)))

    def inspect_global_memory(
        self,
        *,
        overlay: Optional[OverlayMap] = None,
        cluster_gap_bytes: int = 64,
    ) -> List[GlobalMemoryCluster]:
        """Cluster `addrspace(1)` global accesses into contiguous ranges and classify arena/lock/table candidates."""
        ov_handle = overlay._handle if overlay is not None else None
        return list(self._handle.inspect_global_memory(ov_handle, int(cluster_gap_bytes)))

    def diagnose_residual_loads(
        self,
        *,
        overlay: Optional[OverlayMap] = None,
        max_examples: int = 8,
    ) -> ResidualLoadReport:
        """Group surviving `addrspace(1)` loads by exact failure reason and suggest remediation."""
        ov_handle = overlay._handle if overlay is not None else None
        return self._handle.diagnose_residual_loads(ov_handle, int(max_examples))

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
            self._handle.specialize_paths(
                list(target_blocks) if target_blocks is not None else None,
                list(state_phis) if state_phis is not None else None,
                max_hops,
                max_iters,
                ov_handle,
            )
        )
        if count > 0:
            self._sync_workspace()
        return count

    def simplify_mba(self) -> int:
        count = int(self._handle.simplify_mba())
        if count > 0:
            self._sync_workspace()
        return count

    def propagate_branch_conditions(self) -> int:
        count = int(self._handle.propagate_branch_conditions())
        if count > 0:
            self._sync_workspace()
        return count

    def propagate_finite_sets(self) -> int:
        count = int(self._handle.propagate_finite_sets())
        if count > 0:
            self._sync_workspace()
        return count

    def fold_flag_compares(self) -> int:
        count = int(self._handle.fold_flag_compares())
        if count > 0:
            self._sync_workspace()
        return count

    def cobra_simplify(
        self,
        *,
        verify_smt: bool = True,
        max_vars: int = 16,
        min_ast_size: int = 3,
        total_timeout_ms: int = 0,
        max_exprs: int = 0,
    ) -> int:
        """Simplify MBA expression trees in this LLVM IR module via Trail of Bits' CoBRA."""
        count = int(
            self._handle.simplify_mba_cobra(
                bool(verify_smt), max_vars, min_ast_size, total_timeout_ms, max_exprs
            )
        )
        if count > 0:
            self._sync_workspace()
        return count

    def fold_opaque_predicates(
        self,
        overlay: Optional[OverlayMap] = None,
        timeout_ms: int = 1000,
    ) -> int:
        ov_handle = overlay._handle if overlay is not None else None
        count = int(self._handle.fold_opaque_predicates(ov_handle, timeout_ms))
        if count > 0:
            self._sync_workspace()
        return count

    def recover_branch_comparisons(
        self,
        overlay: Optional[OverlayMap] = None,
        timeout_ms: int = 1000,
    ) -> int:
        """Rewrite obfuscated branch and non-branch `i1` predicates proven equal to an `icmp` or 2-boundary modular range check via Bitwuzla."""
        ov_handle = overlay._handle if overlay is not None else None
        count = int(self._handle.recover_branch_comparisons(ov_handle, timeout_ms))
        if count > 0:
            self._sync_workspace()
        return count

    def fold_luts(
        self,
        overlay: Optional[OverlayMap] = None,
        max_combos: int = 65536,
        *,
        trust_const: bool = False,
    ) -> int:
        """Synthesize bounded constant-overlay LUT loads and fuse multi-digit lanes."""
        ov_handle = overlay._handle if overlay is not None else None
        count = int(self._handle.fold_luts(ov_handle, int(max_combos), bool(trust_const)))
        if count > 0:
            self._sync_workspace()
        return count

    def enumerate_indirect_targets(
        self,
        overlay: Optional[OverlayMap] = None,
        max_targets: int = 32,
        timeout_ms: int = 1500,
    ) -> List[Dict[str, Any]]:
        ov_handle = overlay._handle if overlay is not None else None
        return self._handle.enumerate_indirect_targets(ov_handle, max_targets, timeout_ms)

    def resolve_indirect_branches(
        self,
        overlay: Optional[OverlayMap] = None,
        max_targets: int = 32,
        timeout_ms: int = 1500,
    ) -> int:
        ov_handle = overlay._handle if overlay is not None else None
        count = int(self._handle.resolve_indirect_branches(ov_handle, max_targets, timeout_ms))
        if count > 0:
            self._sync_workspace()
        return count

    def promote_memory_arena(
        self,
        base_va: int,
        size: int,
        name: str = "karyo_arena",
        zero_init: bool = False,
        assume_isolated: bool = False,
        thread_private: bool = False,
        localize_arena_ints: bool = False,
    ) -> int:
        count = int(
            self._handle.promote_memory_arena(
                base_va,
                size,
                name,
                zero_init,
                assume_isolated,
                thread_private,
                localize_arena_ints,
            )
        )
        if count > 0:
            self._sync_workspace()
        return count

    def promote_symbolic_stack_window(
        self,
        max_window_bytes: int = 4096,
        min_accesses: int = 2,
        *,
        assume_disjoint_bases: bool = False,
    ) -> int:
        count = int(
            self._handle.promote_symbolic_stack_window(
                int(max_window_bytes),
                int(min_accesses),
                bool(assume_disjoint_bases),
            )
        )
        if count > 0:
            self._sync_workspace()
        return count

    def cleanup_split_phis(self) -> int:
        count = int(self._handle.cleanup_split_phis())
        if count > 0:
            self._sync_workspace()
        return count

    def localize_stack_frame(self) -> int:
        count = int(self._handle.localize_stack_frame())
        if count > 0:
            self._sync_workspace()
        return count

    def compact_stack_frame(self) -> int:
        """Partition and compact escaped stack-frame allocas into tight frame + private allocas."""
        count = int(self._handle.compact_stack_frame())
        if count > 0:
            self._sync_workspace()
        return count

    def prove_loop_invariants(
        self,
        pipeline: Union[str, PassSpec, Sequence[Union[str, PassSpec]]] = "",
        *,
        overlay: Optional[OverlayMap] = None,
        max_loop_blocks: int = 16,
        max_iters: int = 8,
    ) -> int:
        """Prove inductive natural-loop header PHI invariants via greatest-fixpoint region probes."""
        if isinstance(pipeline, str):
            pipe_str = pipeline
        elif isinstance(pipeline, PassSpec):
            pipe_str = pipeline.to_pipeline_token()
        else:
            pipe_str = format_pipeline(pipeline)
        ov_handle = overlay._handle if overlay is not None else None
        count = int(
            self._handle.prove_loop_invariants(
                pipe_str,
                ov_handle,
                int(max_loop_blocks),
                int(max_iters),
            )
        )
        if count > 0:
            self._sync_workspace()
        return count

    def run_passes(
        self,
        pipeline: Union[str, PassSpec, CustomPass, Iterable[Union[str, PassSpec, CustomPass]]],
        overlay: Optional[OverlayMap] = None,
    ) -> IRMetrics:
        ov_handle = overlay._handle if overlay is not None else None
        if isinstance(pipeline, str):
            res = self._handle.run_passes(pipeline, ov_handle)
            self._sync_workspace()
            return res

        if isinstance(pipeline, (PassSpec, CustomPass)):
            items: List[Union[str, PassSpec, CustomPass]] = [pipeline]
        else:
            items = list(pipeline)
        if not any(isinstance(p, CustomPass) for p in items):
            native_items: List[Union[str, PassSpec]] = [
                p for p in items if not isinstance(p, CustomPass)
            ]
            res = self._handle.run_passes(format_pipeline(native_items), ov_handle)
            self._sync_workspace()
            return res

        chunk: List[Union[str, PassSpec]] = []
        for p in items:
            if isinstance(p, CustomPass):
                if chunk:
                    self._handle.run_passes(format_pipeline(chunk), ov_handle)
                    chunk.clear()
                    self._sync_workspace()
                self.apply_pass(p.fn)
            else:
                chunk.append(p)
        if chunk:
            res = self._handle.run_passes(format_pipeline(chunk), ov_handle)
            self._sync_workspace()
            return res
        return self.metrics

    def optimize_if_smaller(
        self,
        pipeline: Union[str, Iterable[Union[str, PassSpec, CustomPass]]],
        overlay: Optional[OverlayMap] = None,
    ) -> tuple[bool, IRMetrics]:
        """Run `pipeline` and keep the result only if instruction count strictly decreases."""
        before_handle = self._handle.clone()
        before_m = self.metrics
        try:
            after_m = self.run_passes(pipeline, overlay=overlay)
        except Exception:
            self._handle = before_handle
            self._sync_workspace()
            raise
        if after_m.insn_count < before_m.insn_count:
            return True, after_m
        self._handle = before_handle
        self._sync_workspace()
        return False, before_m

    def emit_coff(
        self,
        out_path: Optional[Union[str, Path]] = None,
        *,
        allow_preview: bool = False,
        embed_const_overlay: Optional[OverlayMap] = None,
    ) -> bytes:
        ov_handle = embed_const_overlay._handle if embed_const_overlay is not None else None
        obj = self._handle.emit_coff(bool(allow_preview), ov_handle)
        if out_path is not None:
            Path(out_path).write_bytes(obj)
        return obj

    def _sync_workspace(self) -> None:
        self._version += 1
        self._cached_graph = None
        if self._project is not None and self._va != 0:
            self._project._handle.save_ir(self._va, self._handle)
