"""An acyclic, reachable P-Code graph for a bounded Android ARM listing."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

import pypcode


@dataclass(frozen=True)
class Target:
    language: str
    triple: str
    bits: int
    inputs: tuple[str, str]
    link: str


_TARGETS = {
    ('arm64-v8a', None): Target('AARCH64:LE:64:v8A', 'aarch64-linux-android', 64, ('x0', 'x1'), 'x30'),
    ('armeabi-v7a', 'arm'): Target('ARM:LE:32:v7', 'armv7-linux-androideabi', 32, ('r0', 'r1'), 'lr'),
    ('armeabi-v7a', 'thumb'): Target('ARM:LE:32:v8T', 'thumbv7-linux-androideabi', 32, ('r0', 'r1'), 'lr'),
}
_TERMINATORS = {'RETURN', 'BRANCH', 'CBRANCH', 'BRANCHIND', 'CALL', 'CALLIND'}


class Graph:
    def __init__(self, data: bytes, abi: str, listing: list[dict]):
        if not listing:
            raise ValueError('ARM lifting requires a nonempty instruction listing')
        self.target = _TARGETS.get((abi, listing[0]['mode']))
        if not self.target:
            raise ValueError('expected ARM32, Thumb or AArch64')
        self.entry = listing[0]['va']
        start = listing[0]['file_offset']
        end = listing[-1]['file_offset'] + listing[-1]['size']
        # Keep the context and translation alive while accessing native varnodes.
        try:
            self.context = pypcode.Context(self.target.language)
            self.translation = self.context.translate(data[start:end], base_address=self.entry)
        except (pypcode.BadDataError, pypcode.UnimplError, pypcode.LowlevelError,
                pypcode.DecoderError, RuntimeError) as exc:
            raise ValueError(f'SLEIGH failed at {self.entry:#x}: {exc}') from exc
        self.ops = self.translation.ops
        self.address = []
        self.marks = {}
        va = self.entry
        for i, op in enumerate(self.ops):
            if op.opcode.name == 'IMARK':
                index = len(self.marks)
                mark, = op.inputs
                va = mark.offset
                if index >= len(listing) or (va, mark.size) != (listing[index]['va'], listing[index]['size']):
                    raise ValueError(f'ARM instruction boundaries disagree at {va:#x}')
                self.marks[va] = i
            self.address.append(va)
        if self.marks.get(self.entry) != 0 or len(self.ops) > 100_000:
            raise ValueError('invalid or excessive SLEIGH translation')
        self.edges = {}
        self.ends = {}
        self.predecessors = {}
        self.order = self._build()

    def _destination(self, index):
        dest = self.ops[index].inputs[0]
        if dest.space.name == 'ram':
            return self.marks.get(dest.offset)
        if dest.space.name == 'const':
            # SLEIGH also emits instruction-local, relative P-Code edges (e.g. CSEL).
            sign = 1 << (8 * dest.size - 1)
            delta = (dest.offset ^ sign) - sign
            return index + delta
        return None

    def _build(self):
        leaders = {0}
        for i, op in enumerate(self.ops):
            name = op.opcode.name
            if name in _TERMINATORS:
                leaders.add(i + 1)
            if name in ('BRANCH', 'CBRANCH'):
                dest = self._destination(i)
                if dest is not None and 0 <= dest < len(self.ops):
                    leaders.add(dest)
        cuts = sorted(leaders | {len(self.ops)})
        ends = dict(zip(cuts, cuts[1:]))
        pending = [0]
        self.predecessors[0] = []
        while pending:
            start = pending.pop()
            if start in self.edges:
                continue
            if len(self.edges) >= 1024:
                raise ValueError('ARM block budget exceeded')
            end = ends[start]
            self.ends[start] = end
            name = self.ops[end - 1].opcode.name
            if name == 'RETURN':
                targets = ()
            elif name == 'BRANCH':
                targets = (self._destination(end - 1),)
            elif name == 'CBRANCH':
                targets = (self._destination(end - 1), end)
            elif name in _TERMINATORS:
                raise ValueError(f'{self.address[end - 1]:#x}: unsupported {name}')
            else:
                targets = (end,)
            self.edges[start] = tuple(dict.fromkeys(targets))
            for dest in self.edges[start]:
                if dest not in ends:
                    raise ValueError(f'{self.address[end - 1]:#x}: path outside listing; check function or --count')
                self.predecessors.setdefault(dest, []).append(start)
                pending.append(dest)
        try:
            return list(TopologicalSorter(self.predecessors).static_order())
        except CycleError as exc:
            raise ValueError('loops are not supported in the ARM integer projection') from exc
