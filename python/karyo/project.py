"""OOP Python API for Karyo backed by the in-process C++20 engine."""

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


class LiftedIR:
    """Wrapper around a lifted LLVM 19 Module with pass helpers and COFF emission."""

    def __init__(self, handle: Any, project: Optional["Project"] = None, va: int = 0):
        self._handle = handle
        self._project = project
        self._va = va
        self._version = 0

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
    def extern_symbols(self) -> Dict[str, int]:
        """Returns custom external symbol -> target VA bindings recorded in `!karyo.extern_syms`."""
        return {str(k): int(v) for k, v in _native.module_extern_symbols(self._handle).items()}

    @property
    def external_call_targets(self) -> List[int]:
        """Returns sorted unique target VAs referenced as `@__karyo_va_<hex>` or custom external symbols."""
        txt = self.text
        seen: set[int] = set()
        for m in _re.finditer(r"@__karyo_va_([0-9a-fA-F]+)\b", txt):
            seen.add(int(m.group(1), 16))
        for sym, va in self.extern_symbols.items():
            if f"@{sym}(" in txt or f'@"{sym}"(' in txt:
                seen.add(int(va))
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
        if ok:
            self._sync_workspace()
        return ok

    def def_of(self, ssa_name: str) -> Optional[IRInstruction]:
        """Look up the defining `IRInstruction` for an SSA value name (with or without leading `%`)."""
        norm = ssa_name if ssa_name.startswith("%") else f"%{ssa_name}"
        for ins in self.instructions():
            if ins.name == norm:
                return ins
        return None

    def users_of(self, ssa_name: str) -> List[IRInstruction]:
        """Return all `IRInstruction`s whose operands reference `ssa_name`."""
        norm = ssa_name if ssa_name.startswith("%") else f"%{ssa_name}"
        out: List[IRInstruction] = []
        for ins in self.instructions():
            if any(op.name == norm for op in ins.operands):
                out.append(ins)
        return out

    def dominates(self, bb_a: str, bb_b: str) -> bool:
        """Return True iff basic block `bb_a` dominates `bb_b` (LLVM DominatorTree)."""
        return bool(_native.module_dominates(self._handle, str(bb_a), str(bb_b)))

    def sccs(self, graph: str = "cfg") -> List[set[str]]:
        """Compute Tarjan strongly connected components over `'cfg'` (blocks) or `'ssa'` (def-use)."""
        adj: Dict[str, List[str]] = {}
        if graph == "cfg":
            for bb in self.blocks:
                adj[bb.name] = list(bb.succs)
        elif graph == "ssa":
            defined: set[str] = set()
            for ins in self.instructions():
                if ins.name:
                    defined.add(ins.name)
                    adj.setdefault(ins.name, [])
            for ins in self.instructions():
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
    def security_cookie_va(self) -> Optional[int]:
        return self._info.get("security_cookie_va")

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

    @staticmethod
    def _build_concolic_result(mod: LiftedIR, raw: Dict[str, Any]) -> ConcolicResult:
        vip_lost = int(raw.get("first_vip_lost_va", 0))
        rsp_lost = int(raw.get("first_rsp_lost_va", 0))
        return ConcolicResult(
            ir=mod,
            nodes_emitted=int(raw["nodes_emitted"]),
            unique_vstates=int(raw["unique_vstates"]),
            external_calls=int(raw["external_calls"]),
            vm_exits=int(raw["vm_exits"]),
            merge_widens=int(raw["merge_widens"]),
            vip_symbolized=bool(raw["vip_symbolized"]),
            unique_nodes=int(raw.get("unique_nodes", 0)),
            fastfails=int(raw.get("fastfails", 0)),
            split_cap_hits=int(raw.get("split_cap_hits", 0)),
            revisit_cap_hits=int(raw.get("revisit_cap_hits", 0)),
            max_nodes_hits=int(raw.get("max_nodes_hits", 0)),
            first_vip_lost_va=vip_lost if vip_lost != 0 else None,
            first_rsp_lost_va=rsp_lost if rsp_lost != 0 else None,
            places=tuple(ConcolicPlace(**p) for p in raw.get("places", ())),
            edges=tuple((int(a), int(b)) for a, b in raw.get("edges", ())),
            unresolved_sites=tuple(
                ConcolicUnresolvedSite(**u) for u in raw.get("unresolved_sites", ())
            ),
            jump_indirect_sites=tuple(
                JumpIndirectSiteInfo(**s) for s in raw.get("jump_indirect_sites", ())
            ),
            ret_sites=tuple(ConcolicRetSite(**r) for r in raw.get("ret_sites", ())),
            resolved_indirect={
                int(k): [int(x) for x in v] for k, v in raw.get("resolved_indirect", {}).items()
            },
            _session=raw.get("session"),
        )

    def explore_concolic(
        self,
        config: ConcolicConfig,
        *,
        overlay: Optional[OverlayMap] = None,
        resume_from: Optional[ConcolicResult] = None,
        resume_ir: Optional[LiftedIR] = None,
        site_targets: Optional[Dict[Any, Sequence[int]]] = None,
    ) -> ConcolicResult:
        ov_handle = overlay._handle if overlay is not None else None
        if self.arch == "x86":
            if config.stack_base == 0x5000000F0000:
                config.stack_base = 0x500F0000
            if config.stack_top == 0x500000100000:
                config.stack_top = 0x50100000
            if config.sentinel_va == 0x500000FFFF:
                config.sentinel_va = 0x5000FFFF
        cfg_dict = config.to_dict()
        if site_targets is not None:
            merged = dict(cfg_dict.get("site_targets", {}))
            for k, v in site_targets.items():
                merged[k] = [int(x) for x in v]
            cfg_dict["site_targets"] = merged
        eff_resume = resume_from if resume_from is not None else config.resume_from
        if eff_resume is not None:
            if eff_resume._session is None:
                raise ValueError("resume_from ConcolicResult does not carry an active ConcolicSession")
            cfg_dict["resume_session"] = eff_resume._session
            eff_ir = resume_ir if resume_ir is not None else eff_resume.ir
            cfg_dict["resume_module"] = eff_ir._handle if eff_ir is not None else None
        elif resume_ir is not None:
            cfg_dict["resume_module"] = resume_ir._handle
        raw = _native.project_explore_concolic(self._handle, cfg_dict, ov_handle)
        va = config.entry_va or (
            eff_resume.ir._va
            if (eff_resume is not None and eff_resume.ir is not None and eff_resume.ir._va)
            else 0
        )
        mod = LiftedIR(raw["module"], project=self, va=va)
        return self._build_concolic_result(mod, raw)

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
            eff_va = c.entry_va or (
                c.resume_from.ir._va
                if (c.resume_from is not None and c.resume_from.ir is not None and c.resume_from.ir._va)
                else 0
            )
            mod = LiftedIR(raw["module"], project=self, va=eff_va)
            out.append(self._build_concolic_result(mod, raw))
        return out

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
                    _native.ws_save_ir(self._handle, f._va, f._handle)
                vas.append(f._va)
            elif isinstance(f, ConcolicResult):
                if f.ir._va != 0:
                    _native.ws_save_ir(self._handle, f.ir._va, f.ir._handle)
                vas.append(f.ir._va)
            else:
                vas.append(int(f))
        raw = _native.project_patch_binary(
            self._handle,
            str(output_path),
            vas,
            use_raw_state_shim,
            list(wipe_ranges) if wipe_ranges is not None else None,
            dict(extra_symbols) if extra_symbols is not None else None,
            {dll: list(fns) for dll, fns in add_imports.items()} if add_imports is not None else None,
            [(int(va), bytes(b)) for va, b in raw_patches] if raw_patches is not None else None,
            {int(va): str(nm) for va, nm in import_rewrites.items()} if import_rewrites is not None else None,
        )
        recs = [PatchedFunctionRecord(**r) for r in raw["functions"]]
        return PatchReport(
            output_path=raw["output_path"],
            karyo_section_va=raw["karyo_section_va"],
            karyo_section_size=raw["karyo_section_size"],
            base_relocations_added=raw["base_relocations_added"],
            functions=recs,
            import_iat_vas=dict(raw.get("import_iat_vas", {})),
            import_thunk_vas=dict(raw.get("import_thunk_vas", {})),
            raw_patches_applied=int(raw.get("raw_patches_applied", 0)),
            import_rewrites_applied=int(raw.get("import_rewrites_applied", 0)),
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
