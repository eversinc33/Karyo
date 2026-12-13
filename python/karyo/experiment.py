"""Transactional experiment sessions with optional SMT proof gates."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Sequence, Union

if TYPE_CHECKING:
    from .project import Project

from . import smt as _smt_mod
from .function import Function
from .ir import LiftedIR
from .overlay import OverlayMap
from .types import DifferentialTestResult, ExperimentDiff, InputCase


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
        self.branch = self._project._handle.begin_experiment(self.name)
        self._active = True
        self._committed = False
        return self

    def diff(self, fn: Union[int, "Function"]) -> ExperimentDiff:
        va = fn.va if isinstance(fn, Function) else int(fn)
        return self._project._handle.diff_function(va, self.base_commit, "")

    def verify_equiv(
        self,
        fn_or_ir_a: Union[int, "Function", LiftedIR],
        ir_b: Optional[LiftedIR] = None,
        overlay: Optional[OverlayMap] = None,
        fuzz_rounds: int = 64,
        timeout_ms: int = 5000,
        max_loop_iters: int = 4,
    ) -> _smt_mod.EquivProof:
        """Proves equivalence between experiment base commit IR and staged IR (or two LiftedIRs)."""
        if isinstance(fn_or_ir_a, LiftedIR):
            if ir_b is None:
                raise ValueError("ir_b is required when first argument is a LiftedIR")
            return _smt_mod.verify_equiv(
                fn_or_ir_a,
                ir_b,
                overlay=overlay,
                fuzz_rounds=fuzz_rounds,
                timeout_ms=timeout_ms,
                max_loop_iters=max_loop_iters,
            )
        fn = fn_or_ir_a if isinstance(fn_or_ir_a, Function) else self._project.func(int(fn_or_ir_a))
        base_ir = fn.load_ir(self.base_commit)
        if base_ir is None:
            raise RuntimeError(f"No baseline IR committed at {self.base_commit} for {hex(fn.va)}")
        cand_ir = ir_b if ir_b is not None else fn.load_ir("")
        if cand_ir is None:
            raise RuntimeError(f"No candidate IR staged for {hex(fn.va)}")
        ov = overlay if overlay is not None else fn.overlay
        return _smt_mod.verify_equiv(
            base_ir,
            cand_ir,
            overlay=ov,
            fuzz_rounds=fuzz_rounds,
            timeout_ms=timeout_ms,
            max_loop_iters=max_loop_iters,
        )

    def verify_by_emulation(
        self,
        fn: Union[int, "Function"],
        inputs: Optional[Sequence[InputCase]] = None,
        candidate: Optional[LiftedIR] = None,
        use_raw_state_shim: bool = False,
        stub_iat: bool = True,
        max_insns: int = 100000,
        overlay: Optional[OverlayMap] = None,
        cpuid: Optional[Dict[Union[int, tuple[int, int]], Sequence[int]]] = None,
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
            overlay=overlay,
            cpuid=cpuid,
        )

    def commit(self, message: str = "", metrics: Optional[Dict[str, Any]] = None) -> str:
        if not self._active:
            raise RuntimeError("Experiment is not active")
        msg = message or f"Experiment {self.name}"
        mjson = json.dumps(metrics or {})
        cid = self._project._handle.commit_experiment(msg, mjson)
        self._committed = True
        self._active = False
        return cid

    def rollback(self) -> None:
        if self._active:
            self._project._handle.rollback_experiment()
            self._active = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        if self._active and not self._committed:
            self.rollback()
        return False
