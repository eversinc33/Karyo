"""Layered virtual-memory OverlayMap wrapper."""

from __future__ import annotations

from typing import Any, List, Optional

from ._native_loader import _native


class OverlayMap:
    """Layered virtual memory map supporting Constant / Mutable / Volatile overlays."""

    CONSTANT = 0
    MUTABLE = 1
    VOLATILE = 2

    def __init__(self, handle: Any = None):
        self._handle = handle if handle is not None else _native.OverlayMap()

    def clone(self) -> "OverlayMap":
        return OverlayMap(self._handle.clone())

    def add_const(self, va: int, data: bytes, label: str = "const_overlay") -> "OverlayMap":
        self._handle.add_region(va, data, self.CONSTANT, label)
        return self

    def add_mutable(self, va: int, data: bytes, label: str = "mutable_overlay") -> "OverlayMap":
        self._handle.add_region(va, data, self.MUTABLE, label)
        return self

    def add_volatile(self, va: int, data: bytes, label: str = "volatile_overlay") -> OverlayMap:
        self._handle.add_region(va, data, self.VOLATILE, label)
        return self

    def find_bytes(
        self,
        pattern: bytes,
        *,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]:
        return self._handle.find_bytes(pattern, start_va, end_va, max_hits)

    def find_pattern(
        self,
        pattern: str,
        *,
        start_va: Optional[int] = None,
        end_va: Optional[int] = None,
        max_hits: int = 4096,
    ) -> List[int]:
        return self._handle.find_pattern(pattern, start_va, end_va, max_hits)

    def mark_const(self, va: int, size: int, label: str = "const_mark") -> bool:
        """Re-label an already-mapped `[va, va + size)` span as `Constant` (returns `False` if unmapped or empty).

        Start from `proj.overlay` (or populate bytes via `add_*`) before calling `mark_const`.
        """
        return bool(self._handle.mark_const(va, size, label))

    def mark_mutable(self, va: int, size: int, label: str = "mutable_mark") -> bool:
        """Re-label an already-mapped `[va, va + size)` span as `Mutable` (returns `False` if unmapped or empty)."""
        return bool(self._handle.mark_mutable(va, size, label))

    def mark_volatile(self, va: int, size: int, label: str = "volatile_mark") -> bool:
        """Re-label an already-mapped `[va, va + size)` span as `Volatile` (returns `False` if unmapped or empty)."""
        return bool(self._handle.mark_volatile(va, size, label))

    def read(self, va: int, size: int, *, const_only: bool = False) -> Optional[bytes]:
        """Read `size` bytes from any mapped overlay region (including mutable/zero-filled BSS).

        Pass `const_only=True` (or use `read_const_bytes`) to return `None` unless the entire
        range is marked constant (matching `read_const_uint`).
        """
        if const_only and not self.is_constant(va, size):
            return None
        return self._handle.read(va, size)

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
        return self._handle.read_const_uint(va, width)

    def is_constant(self, va: int, size: int = 1) -> bool:
        return bool(self._handle.is_constant(va, size))
