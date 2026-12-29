"""Sparse ELF memory view for bounded static ARM analysis."""


class Overlay:
    """File-backed ELF ranges for constants, initial values and global scratch."""

    def __init__(self, ranges=(), relocated=()):
        self._ranges = tuple(ranges)
        self._relocated = tuple(relocated)

    @classmethod
    def from_segments(cls, data: bytes, segments, relocated=()) -> 'Overlay':
        ranges = []
        for segment in segments:
            size = segment['memsz']
            filesz = segment['filesz']
            if not size:
                continue
            start = segment['offset']
            end = start + filesz
            if start < 0 or end > len(data):
                raise ValueError('ELF segment exceeds input for overlay')
            ranges.append((segment['va'], data[start:end], bool(segment['flags'] & 2), size))
        return cls(ranges, relocated)

    def _range(self, va: int, width: int):
        if width not in (1, 2, 4, 8):
            raise ValueError(f'unsupported global load width {width}')
        matches = [entry for entry in self._ranges
                   if entry[3] and entry[0] < va + width and va < entry[0] + entry[3]]
        if len(matches) != 1 or not (matches[0][0] <= va and va + width <= matches[0][0] + matches[0][3]):
            raise ValueError(f'global address {va:#x} is not uniquely mapped')
        return matches[0]

    def is_writable(self, va: int, width: int) -> bool:
        return self._range(va, width)[2]

    def _check_relocated(self, va: int, width: int):
        if any(start < va + width and va < start + size for start, size in self._relocated):
            raise ValueError(f'global address {va:#x} is relocated; initial value is unknown')

    def read_const(self, va: int, width: int, *, file_backed=False) -> bytes:
        start, chunk, writable, _ = self._range(va, width)
        if writable:
            raise ValueError(f'global address {va:#x} is writable; use a constant overlay')
        if file_backed and va + width > start + len(chunk):
            raise ValueError(f'global address {va:#x} is not fully file-backed')
        self._check_relocated(va, width)
        raw = chunk[va - start:va - start + width]
        return raw + b'\0' * (width - len(raw))

    def read_initial(self, va: int, width: int) -> bytes:
        """Return the unrelocated file/BSS initial bytes, before any runtime write."""
        start, chunk, _, _ = self._range(va, width)
        self._check_relocated(va, width)
        raw = chunk[va - start:va - start + width]
        return raw + b'\0' * (width - len(raw))
