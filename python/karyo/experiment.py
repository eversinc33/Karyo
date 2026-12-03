"""Transactional experiment sessions with optional Z3 proof gates."""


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


from .function import Function
from .ir import LiftedIR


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


