"""Sparse ELF memory view for bounded static ARM analysis."""


class Overlay:
    """File-backed ELF ranges used as constants or function-local global scratch."""

    def __init__(self, ranges=()):
        self._ranges = tuple(ranges)

    @classmethod
    def from_segments(cls, data: bytes, segments) -> 'Overlay':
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
        return cls(ranges)

    def _range(self, va: int, width: int):
        if width not in (1, 2, 4, 8):
            raise ValueError(f'unsupported global load width {width}')
        matches = [entry for entry in self._ranges
                   if entry[0] <= va and va + width <= entry[0] + entry[3]]
        if len(matches) != 1:
            raise ValueError(f'global address {va:#x} is not uniquely mapped')
        return matches[0]

    def is_writable(self, va: int, width: int) -> bool:
        return self._range(va, width)[2]

    def read_const(self, va: int, width: int) -> bytes:
        start, chunk, writable, _ = self._range(va, width)
        if writable:
            raise ValueError(f'global address {va:#x} is writable; use a constant overlay')
        raw = chunk[va - start:va - start + width]
        return raw + b'\0' * (width - len(raw))
