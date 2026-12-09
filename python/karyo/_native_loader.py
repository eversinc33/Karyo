"""Shared loader for the compiled `_karyo_native` CPython extension."""

from __future__ import annotations

import sys as _sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import _karyo_native as _native
else:
    try:
        import _karyo_native as _native
    except ImportError:
        _candidate_build = Path(__file__).resolve().parents[2] / "build" / "python"
        if _candidate_build.is_dir() and str(_candidate_build) not in _sys.path:
            _sys.path.insert(0, str(_candidate_build))
        import _karyo_native as _native

__all__ = ["_native"]
