"""Bitwuzla equivalence verification & symbolic analysis helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ._native_loader import _native

if TYPE_CHECKING:
    from ._karyo_native import EquivProof as EquivProof
    from .ir import LiftedIR
    from .overlay import OverlayMap
else:
    EquivProof = _native.EquivProof


def verify_equiv(
    ir_a: "LiftedIR",
    ir_b: "LiftedIR",
    overlay: Optional["OverlayMap"] = None,
    fuzz_rounds: int = 64,
    timeout_ms: int = 5000,
    max_loop_iters: int = 4,
) -> EquivProof:
    """Fuzz-then-prove semantic equivalence between two `LiftedIR` modules via Bitwuzla."""
    ov_handle = overlay._handle if overlay is not None else None
    return _native.smt_verify_equiv(
        ir_a._handle,
        ir_b._handle,
        ov_handle,
        fuzz_rounds,
        timeout_ms,
        max_loop_iters,
    )
