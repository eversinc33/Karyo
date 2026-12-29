"""A reachable P-Code graph for a bounded Android ARM listing."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

import pypcode

from .arm_constants import CONTROL, analyze_constants, direct_destination


MAX_BLOCKS = 1024


@dataclass(frozen=True)
class Target:
    language: str
    triple: str
    bits: int
    inputs: tuple[str, str]
    link: str


_TARGETS = {
    ('arm64-v8a', None): Target('AARCH64:LE:64:v8A', 'aarch64-linux-android', 64,
                                ('x0', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7'), 'x30'),
    ('armeabi-v7a', 'arm'): Target('ARM:LE:32:v7', 'armv7-linux-androideabi', 32,
                                   ('r0', 'r1', 'r2', 'r3'), 'lr'),
    ('armeabi-v7a', 'thumb'): Target('ARM:LE:32:v8T', 'thumbv7-linux-androideabi', 32,
                                     ('r0', 'r1', 'r2', 'r3'), 'lr'),
}


class Graph:
    def __init__(self, data: bytes, abi: str, listing: list[dict], *, allow_cycles=False, inline_depth=0,
                 overlay=None):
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
        facts = analyze_constants(self.ops, self.marks, overlay=overlay)
        self.indirect = facts.indirect
        self.loads = facts.loads
        self.edges = {}
        self.ends = {}
        self.predecessors = {}
        self.starts = {}
        self.return_sites = {}
        self._build(inline_depth)
        try:
            self.order = list(TopologicalSorter(self.predecessors).static_order())
        except CycleError as exc:
            if not allow_cycles:
                raise ValueError('loops are not supported in the ARM integer projection') from exc
            if any(len(edges) > 1 and self.ops[self.ends[start] - 1].opcode.name == 'BRANCHIND'
                   for start, edges in self.edges.items()):
                raise ValueError('multi-target ARM indirect jumps require an acyclic graph') from exc
            self.order = None

    def _destinations(self, index):
        if self.ops[index].opcode.name in ('BRANCHIND', 'CALLIND'):
            return self.indirect.get(index, ())
        return (direct_destination(self.ops, self.marks, index),)

    def _build(self, inline_depth):
        leaders = {0}
        for i, op in enumerate(self.ops):
            name = op.opcode.name
            if name in CONTROL:
                leaders.add(i + 1)
            if name in ('BRANCH', 'CBRANCH', 'BRANCHIND') or (inline_depth and name in ('CALL', 'CALLIND')):
                for dest in self._destinations(i):
                    if dest is not None and 0 <= dest < len(self.ops):
                        leaders.add(dest)
        cuts = sorted(leaders | {len(self.ops)})
        ends = dict(zip(cuts, cuts[1:]))
        # Clone a callee's reachable blocks per call site. A physical RET must not
        # acquire spurious CFG edges to every caller of a shared helper.
        contexts = {}
        pending = []

        def node(offset, stack):
            key = offset, stack
            if key not in contexts:
                if len(contexts) >= MAX_BLOCKS:
                    raise ValueError('ARM block budget exceeded')
                # Keep the original P-Code indices for the root function.
                index = len(self.ops) + len(contexts) if stack else offset
                contexts[key] = index
                self.starts[index] = offset
                self.ends[index] = ends[offset]
                self.predecessors[index] = []
                pending.append((index, stack))
            return contexts[key]

        node(0, ())
        remaining = 100_000
        while pending:
            start, stack = pending.pop()
            end = self.ends[start]
            remaining -= end - self.starts[start]
            if remaining < 0:
                raise ValueError('ARM expanded P-Code budget exceeded')
            op = self.ops[end - 1]
            va = self.address[end - 1]
            name = op.opcode.name
            if name == 'RETURN' and stack:
                site = stack[-1]
                self.return_sites[start] = site
                targets = (self.ends[site],)
                stack = stack[:-1]
            elif name == 'RETURN':
                targets = ()
            elif name == 'CALL' and inline_depth:
                if len(stack) >= inline_depth:
                    raise ValueError(f'{va:#x}: ARM inline depth exceeded')
                continuation = self.ops[end] if end < len(self.ops) else None
                if (op.inputs[0].space.name != 'ram' or continuation is None
                        or continuation.opcode.name != 'IMARK'
                        or self.marks.get(continuation.inputs[0].offset) != end):
                    raise ValueError(f'{va:#x}: expected a direct call with a local continuation')
                targets = self._destinations(end - 1)
                stack += (start,)
            elif name == 'CALLIND' and inline_depth:
                if len(stack) >= inline_depth:
                    raise ValueError(f'{va:#x}: ARM inline depth exceeded')
                continuation = self.ops[end] if end < len(self.ops) else None
                if (continuation is None or continuation.opcode.name != 'IMARK'
                        or self.marks.get(continuation.inputs[0].offset) != end):
                    raise ValueError(f'{va:#x}: expected a direct call with a local continuation')
                targets = self._destinations(end - 1)
                if len(targets) != 1:
                    raise ValueError(f'{va:#x}: CALLIND requires a singleton local target')
                stack += (start,)
            elif name == 'BRANCHIND':
                targets = self._destinations(end - 1)
                if not targets:
                    raise ValueError(f'{va:#x}: BRANCHIND requires a proven finite local target set')
            elif name == 'BRANCH':
                targets = self._destinations(end - 1)
            elif name == 'CBRANCH':
                targets = (*self._destinations(end - 1), end)
            elif name in CONTROL:
                raise ValueError(f'{va:#x}: unsupported {name}')
            else:
                targets = (end,)
            for dest in targets:
                if dest not in ends:
                    raise ValueError(f'{va:#x}: path outside listing; check function or --count')
            self.edges[start] = tuple(node(dest, stack) for dest in dict.fromkeys(targets))
            for dest in self.edges[start]:
                self.predecessors[dest].append(start)
