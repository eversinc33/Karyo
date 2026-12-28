"""Read-only sparse memory view for static ARM analysis."""


class Overlay:
    """File-backed, non-writable ELF ranges usable as constant load overlays."""

    def __init__(self, ranges=()):
        self._ranges = tuple(ranges)

    @classmethod
    def from_segments(cls, data: bytes, segments) -> 'Overlay':
        ranges = []
        for segment in segments:
            size = segment['filesz']
            if not size:
                continue
            start = segment['offset']
            end = start + size
            if start < 0 or end > len(data):
                raise ValueError('ELF segment exceeds input for overlay')
            ranges.append((segment['va'], data[start:end], bool(segment['flags'] & 2)))
        return cls(ranges)

    def read_const(self, va: int, width: int) -> bytes:
        if width not in (1, 2, 4, 8):
            raise ValueError(f'unsupported global load width {width}')
        matches = [(start, chunk, writable) for start, chunk, writable in self._ranges
                   if start <= va and va + width <= start + len(chunk)]
        if len(matches) != 1:
            raise ValueError(f'global address {va:#x} is not uniquely mapped')
        start, chunk, writable = matches[0]
        if writable:
            raise ValueError(f'global address {va:#x} is writable; use a constant overlay')
        return chunk[va - start:va - start + width]
