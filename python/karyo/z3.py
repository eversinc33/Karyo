"""Z3 equivalence verification & symbolic analysis helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

from ._native_loader import _native

if TYPE_CHECKING:
    from .ir import LiftedIR
    from .overlay import OverlayMap


@dataclass(frozen=True)
class EquivProof:
    status: str
    equivalent: bool
    fuzz_passed: bool
    counterexample: Dict[str, int]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "equivalent": self.equivalent,
            "fuzz_passed": self.fuzz_passed,
            "counterexample": {k: hex(v) for k, v in self.counterexample.items()},
            "reason": self.reason,
        }


def verify_equiv(
    ir_a: "LiftedIR",
    ir_b: "LiftedIR",
    overlay: Optional["OverlayMap"] = None,
    fuzz_rounds: int = 64,
    timeout_ms: int = 5000,
    max_loop_iters: int = 4,
) -> EquivProof:
    """Fuzz-then-prove semantic equivalence between two `LiftedIR` modules via Z3."""
    ov_handle = overlay._handle if overlay is not None else None
    raw = _native.z3_verify_equiv(
        ir_a._handle,
        ir_b._handle,
        ov_handle,
        fuzz_rounds,
        timeout_ms,
        max_loop_iters,
    )
    return EquivProof(**raw)
