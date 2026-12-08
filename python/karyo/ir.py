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
    IRBasicBlock,
    IRInstruction,
    IRMetrics,
    IRValue,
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
        all_insts: List[IRInstruction] = []

        for bb in self.blocks:
            self._blocks_by_name[bb.name] = bb
            for ins in bb.insts:
                all_insts.append(ins)
                self._inst_by_pos[(ins.bb_index, ins.inst_index)] = ins
                if ins.name:
                    self._def_by_name[ins.name] = ins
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
        self._ops: List[Dict[str, Any]] = []
        self._closed = False
        self.applied: int = 0

    def __enter__(self) -> "IRTransaction":
        if self._closed:
            raise RuntimeError("IRTransaction already closed")
        return self

    def _queue(self, op_dict: Dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("IRTransaction already closed")
        self._ops.append(op_dict)

    def replace_const(self, inst: IRInstruction, value: int, *, erase: bool = True) -> None:
        if value is None or isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"replace_const requires an integer value, got {value!r}")
        self._ir._check_fresh(inst)
        self._queue(
            {
                "kind": "replace_const",
                "bb_index": int(inst.bb_index),
                "inst_index": int(inst.inst_index),
                "value": int(value),
                "erase": bool(erase),
            }
        )

    def fold_icmp(self, inst: IRInstruction, value: bool) -> None:
        self._ir._check_fresh(inst)
        self._queue(
            {
                "kind": "fold_icmp",
                "bb_index": int(inst.bb_index),
                "inst_index": int(inst.inst_index),
                "value": bool(value),
            }
        )

    def replace_symbol_addr(
        self, inst: IRInstruction, symbol_name: str, *, erase: bool = True
    ) -> None:
        if not str(symbol_name).lstrip("@"):
            raise ValueError("replace_symbol_addr requires a non-empty symbol_name")
        self._ir._check_fresh(inst)
        self._queue(
            {
                "kind": "replace_symbol_addr",
                "bb_index": int(inst.bb_index),
                "inst_index": int(inst.inst_index),
                "symbol_name": str(symbol_name),
                "erase": bool(erase),
            }
        )

    def fold_branch(self, term: IRInstruction, take_true: bool) -> None:
        self._ir._check_fresh(term)
        self._queue(
            {
                "kind": "fold_branch",
                "bb_index": int(term.bb_index),
                "inst_index": int(term.inst_index),
                "take_true": bool(take_true),
            }
        )

    def redirect_branch(self, term: IRInstruction, old_succ: str, new_succ: str) -> None:
        self._ir._check_fresh(term)
        self._queue(
            {
                "kind": "redirect_branch",
                "bb_index": int(term.bb_index),
                "inst_index": int(term.inst_index),
                "old_succ": str(old_succ),
                "new_succ": str(new_succ),
            }
        )

    def replace_indirect_br(
        self, inst: IRInstruction, cases: Dict[int, str], default_block: str = ""
    ) -> None:
        self._ir._check_fresh(inst)
        self._queue(
            {
                "kind": "replace_indirect_br",
                "bb_index": int(inst.bb_index),
                "inst_index": int(inst.inst_index),
                "cases": {int(k): str(v) for k, v in cases.items()},
                "default_block": str(default_block),
            }
        )

    def prune_switch_default(
        self, sw_inst: IRInstruction, fallback_case_val: Optional[int] = None
    ) -> None:
        self._ir._check_fresh(sw_inst)
        self._queue(
            {
                "kind": "prune_switch_default",
                "bb_index": int(sw_inst.bb_index),
                "inst_index": int(sw_inst.inst_index),
                "fallback_case_val": (
                    int(fallback_case_val) if fallback_case_val is not None else None
                ),
            }
        )

    def erase_if_dead(self, inst: IRInstruction) -> None:
        self._ir._check_fresh(inst)
        self._queue(
            {
                "kind": "erase_if_dead",
                "bb_index": int(inst.bb_index),
                "inst_index": int(inst.inst_index),
            }
        )

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._closed = True
        if exc_type is None and self._ops:
            self.applied = int(_native.module_apply_transaction(self._ir._handle, self._ops))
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
        return cls(_native.module_from_bitcode(bitcode, arch, int(entry_va)), project=project, va=int(entry_va))

    @classmethod
    def from_ir(
        cls,
        ir_text: str,
        arch: str = "x86_64",
        entry_va: int = 0,
        project: Optional["Project"] = None,
    ) -> "LiftedIR":
        """Parse textual LLVM IR into a verified LiftedIR."""
        return cls(_native.module_from_ir(ir_text, arch, int(entry_va)), project=project, va=int(entry_va))

    def apply_pass(self, fn: Callable[[str], str]) -> "LiftedIR":
        """Apply a Python IR transform `(ir_text: str) -> str` in-place and sync workspace."""
        new_ir_text = fn(self.text)
        new_handle = _native.module_from_ir_like(self._handle, new_ir_text)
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
    def extern_symbols(self) -> Dict[str, int]:
        """Returns custom external symbol -> target VA bindings recorded in `!karyo.extern_syms`."""
        return {str(k): int(v) for k, v in _native.module_extern_symbols(self._handle).items()}

    @property
    def image_bounds(self) -> Tuple[int, int]:
        """Returns authoritative PE image bounds `(image_base, image_end)` recorded on this module."""
        b, e = _native.module_image_bounds(self._handle)
        return (int(b), int(e))

    @property
    def external_call_targets(self) -> List[int]:
        """Returns sorted unique target VAs called via `@__karyo_va_<hex>` or custom external symbols."""
        return [int(v) for v in _native.module_external_call_targets(self._handle)]

    def verify(self) -> tuple[bool, str]:
        return _native.module_verify(self._handle)

    @property
    def blocks(self) -> List[IRBasicBlock]:
        """Structured read-only view of basic blocks, instructions, operands, and `!karyo.va`."""
        raw = _native.module_inspect_blocks(self._handle)
        return [IRBasicBlock.from_dict(b, ir_version=self._version) for b in raw]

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
        ok = bool(
            _native.module_fold_load_const(
                self._handle, int(inst.bb_index), int(inst.inst_index), int(value)
            )
        )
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
            _native.module_replace_uses_with_const(
                self._handle,
                int(inst.bb_index),
                int(inst.inst_index),
                int(value),
                bool(erase),
            )
        )
        if ok:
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
        if ok:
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
        return bool(_native.module_dominates(self._handle, str(bb_a), str(bb_b)))

    def sccs(self, graph: str = "cfg") -> List[set[str]]:
        """Compute Tarjan strongly connected components over `'cfg'` (blocks) or `'ssa'` (def-use)."""
        return self.graph().sccs(graph)

    def fold_icmp(self, inst: IRInstruction, value: bool) -> bool:
        """Replace an `icmp` instruction with constant `true`/`false` and verify IR."""
        self._check_fresh(inst)
        ok = bool(
            _native.module_fold_icmp(
                self._handle, int(inst.bb_index), int(inst.inst_index), bool(value)
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def fold_branch(self, term: IRInstruction, take_true: bool) -> bool:
        """Rewrite conditional `br` into unconditional `br`, updating dead-successor PHIs."""
        self._check_fresh(term)
        ok = bool(
            _native.module_fold_branch(
                self._handle, int(term.bb_index), int(term.inst_index), bool(take_true)
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def prune_switch_default(
        self, sw_inst: IRInstruction, fallback_case_val: Optional[int] = None
    ) -> bool:
        """Redirect a `switch`'s unreachable `default:` to a case block while preserving PHI multiplicity."""
        self._check_fresh(sw_inst)
        ok = bool(
            _native.module_prune_switch_default(
                self._handle,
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
        count = int(_native.module_prune_covered_switches(self._handle))
        if count > 0:
            self._sync_workspace()
        return count

    def canonicalize_constant_calls(
        self,
        va_ranges: Optional[Sequence[tuple[int, int]]] = None,
    ) -> int:
        """Rewrite constant-folded `call inttoptr (i64 <VA> to ptr)(...)` into `@sub_<va>` + `!karyo.extern_syms`."""
        ranges_arg = [(int(lo), int(hi)) for lo, hi in va_ranges] if va_ranges is not None else None
        count = int(_native.module_canonicalize_constant_calls(self._handle, ranges_arg))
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
            _native.module_replace_symbol_addr(
                self._handle,
                int(inst.bb_index),
                int(inst.inst_index),
                str(symbol_name),
                bool(erase),
            )
        )
        if ok:
            self._sync_workspace()
        return ok

    def split_overlapping_allocas(self) -> int:
        """Split overlapping `i128`/`<2 x i64>` loads & stores on non-escaping `addrspace(0)` allocas into `i64` pairs."""
        count = int(_native.module_split_overlapping_allocas(self._handle))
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
        res = _native.module_eval_boolean_cone(
            self._handle,
            int(inst.bb_index),
            int(inst.inst_index),
            bool(strict_01),
            int(max_leaves),
        )
        return [int(x) for x in res] if res is not None else None

    def fold_overlay(self, overlay: OverlayMap) -> int:
        count = int(_native.module_fold_overlay(self._handle, overlay._handle))
        if count > 0:
            self._sync_workspace()
        return count

    def promote_stack(self) -> int:
        count = int(_native.module_promote_stack(self._handle))
        if count > 0:
            self._sync_workspace()
        return count

    def cleanup_partial_regs(self) -> int:
        count = int(_native.module_cleanup_partial_regs(self._handle))
        if count > 0:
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
        if count > 0:
            self._sync_workspace()
        return count

    def simplify_mba(self) -> int:
        count = int(_native.module_simplify_mba(self._handle))
        if count > 0:
            self._sync_workspace()
        return count

    def propagate_branch_conditions(self) -> int:
        count = int(_native.module_propagate_branch_conditions(self._handle))
        if count > 0:
            self._sync_workspace()
        return count

    def propagate_finite_sets(self) -> int:
        count = int(_native.module_propagate_finite_sets(self._handle))
        if count > 0:
            self._sync_workspace()
        return count

    def cobra_simplify(
        self,
        *,
        verify_z3: bool = True,
        max_vars: int = 16,
        min_ast_size: int = 3,
        total_timeout_ms: int = 0,
        max_exprs: int = 0,
    ) -> int:
        """Simplify MBA expression trees in this LLVM IR module via Trail of Bits' CoBRA."""
        count = int(
            _native.module_simplify_mba_cobra(
                self._handle, bool(verify_z3), max_vars, min_ast_size, total_timeout_ms, max_exprs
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
        count = int(_native.module_fold_opaque_predicates(self._handle, ov_handle, timeout_ms))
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
    ) -> int:
        count = int(_native.module_promote_memory_arena(self._handle, base_va, size, name, zero_init, assume_isolated))
        if count > 0:
            self._sync_workspace()
        return count

    def cleanup_split_phis(self) -> int:
        count = int(_native.module_cleanup_split_phis(self._handle))
        if count > 0:
            self._sync_workspace()
        return count

    def localize_stack_frame(self) -> int:
        count = int(_native.module_localize_stack_frame(self._handle))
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
            raw = _native.module_run_passes(self._handle, pipeline, ov_handle)
            self._sync_workspace()
            return IRMetrics.from_dict(raw)

        if isinstance(pipeline, (PassSpec, CustomPass)):
            items: List[Union[str, PassSpec, CustomPass]] = [pipeline]
        else:
            items = list(pipeline)
        if not any(isinstance(p, CustomPass) for p in items):
            native_items: List[Union[str, PassSpec]] = [
                p for p in items if not isinstance(p, CustomPass)
            ]
            pipe_str = format_pipeline(native_items)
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
        self._cached_graph = None
        if self._project is not None and self._va != 0:
            _native.ws_save_ir(self._project._handle, self._va, self._handle)


