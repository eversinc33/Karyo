"""A reachable P-Code graph for a bounded Android ARM listing."""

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
    ('arm64-v8a', None): Target('AARCH64:LE:64:v8A', 'aarch64-linux-android', 64,
                                ('x0', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7'), 'x30'),
    ('armeabi-v7a', 'arm'): Target('ARM:LE:32:v7', 'armv7-linux-androideabi', 32,
                                   ('r0', 'r1', 'r2', 'r3'), 'lr'),
    ('armeabi-v7a', 'thumb'): Target('ARM:LE:32:v8T', 'thumbv7-linux-androideabi', 32,
                                     ('r0', 'r1', 'r2', 'r3'), 'lr'),
}
_TERMINATORS = {'RETURN', 'BRANCH', 'CBRANCH', 'BRANCHIND', 'CALL', 'CALLIND'}
_CONTROL = _TERMINATORS


class Graph:
    def __init__(self, data: bytes, abi: str, listing: list[dict], *, allow_cycles=False, inline_depth=0):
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
        self.indirect = self._indirect_targets()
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
            self.order = None

    def _destination(self, index):
        if self.ops[index].opcode.name in ('BRANCHIND', 'CALLIND'):
            return self.indirect.get(index)
        dest = self.ops[index].inputs[0]
        if dest.space.name == 'ram':
            return self.marks.get(dest.offset)
        if dest.space.name == 'const':
            # SLEIGH also emits instruction-local, relative P-Code edges (e.g. CSEL).
            sign = 1 << (8 * dest.size - 1)
            delta = (dest.offset ^ sign) - sign
            return index + delta
        return None

    def _indirect_targets(self):
        """Resolve a constant PC/register target only; unknown targets stay unresolved."""
        env = {}
        targets = {}

        def key(var):
            if var.space.name == 'const':
                return None
            if var.space.name == 'register':
                name = var.getRegisterName()
                if name in ('xzr', 'wzr'):
                    return None
                return ('r', name, var.size)
            return (var.space.name, var.offset, var.size)

        def value(var):
            bits = var.size * 8
            if var.space.name == 'const':
                return int(var.offset) & ((1 << bits) - 1)
            if var.space.name == 'register' and var.getRegisterName() in ('xzr', 'wzr'):
                return 0
            k = key(var)
            return None if k is None else env.get(k)

        def assign(var, number):
            if var is None or var.space.name == 'const':
                return
            k = key(var)
            if k is None:
                return
            if number is None:
                env.pop(k, None)
            else:
                env[k] = number & ((1 << (var.size * 8)) - 1)

        def signed(number, bits):
            sign = 1 << (bits - 1)
            return (number ^ sign) - sign

        for index, op in enumerate(self.ops):
            name = op.opcode.name
            if name in ('BRANCHIND', 'CALLIND'):
                target = value(op.inputs[0])
                if target is not None:
                    dest = self.marks.get(target)
                    if dest is not None:
                        targets[index] = dest
                env.clear()
                continue
            if name in _CONTROL or name == 'CALLOTHER':
                env.clear()
                continue
            args = [value(var) for var in op.inputs]
            bits = op.output.size * 8 if op.output is not None else 0
            result = None
            if name == 'COPY' and len(args) == 1:
                result = args[0]
            elif name in ('INT_ADD', 'INT_SUB', 'INT_MULT', 'INT_AND', 'INT_OR', 'INT_XOR'):
                if len(args) == 2 and None not in args:
                    a, b = args
                    result = {
                        'INT_ADD': a + b, 'INT_SUB': a - b, 'INT_MULT': a * b,
                        'INT_AND': a & b, 'INT_OR': a | b, 'INT_XOR': a ^ b,
                    }[name]
            elif name in ('INT_LEFT', 'INT_RIGHT', 'INT_SRIGHT'):
                if len(args) == 2 and None not in args:
                    a, b = args
                    if 0 <= b < bits:
                        result = a << b if name == 'INT_LEFT' else (
                            a >> b if name == 'INT_RIGHT' else signed(a, bits) >> b)
                    elif b >= bits:
                        result = 0 if name != 'INT_SRIGHT' or signed(a, bits) >= 0 else -1
            elif name in ('INT_ZEXT', 'INT_SEXT') and len(args) == 1 and args[0] is not None:
                result = signed(args[0], op.inputs[0].size * 8) if name == 'INT_SEXT' else args[0]
            elif name == 'INT_2COMP' and len(args) == 1 and args[0] is not None:
                result = -args[0]
            elif name == 'INT_NEGATE' and len(args) == 1 and args[0] is not None:
                result = ~args[0]
            elif name == 'SUBPIECE' and len(args) == 2 and None not in args:
                a, offset = args
                if 0 <= offset < op.inputs[0].size:
                    result = a >> (8 * offset)
            elif name == 'PIECE' and len(args) == 2 and None not in args:
                result = (args[0] << (op.inputs[1].size * 8)) | args[1]
            if op.output is not None:
                assign(op.output, None if result is None else result & ((1 << bits) - 1))
        return targets

    def _build(self, inline_depth):
        leaders = {0}
        for i, op in enumerate(self.ops):
            name = op.opcode.name
            if name in _TERMINATORS:
                leaders.add(i + 1)
            if name in ('BRANCH', 'CBRANCH', 'BRANCHIND') or (inline_depth and name in ('CALL', 'CALLIND')):
                dest = self._destination(i)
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
                if len(contexts) >= 1024:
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
                targets = (self._destination(end - 1),)
                stack += (start,)
            elif name == 'CALLIND' and inline_depth:
                if len(stack) >= inline_depth:
                    raise ValueError(f'{va:#x}: ARM inline depth exceeded')
                continuation = self.ops[end] if end < len(self.ops) else None
                if (continuation is None or continuation.opcode.name != 'IMARK'
                        or self.marks.get(continuation.inputs[0].offset) != end):
                    raise ValueError(f'{va:#x}: expected a direct call with a local continuation')
                dest = self._destination(end - 1)
                if dest is None:
                    raise ValueError(f'{va:#x}: CALLIND requires a constant local target')
                targets = (dest,)
                stack += (start,)
            elif name == 'BRANCHIND':
                dest = self._destination(end - 1)
                if dest is None:
                    raise ValueError(f'{va:#x}: BRANCHIND requires a constant local target')
                targets = (dest,)
            elif name == 'BRANCH':
                targets = (self._destination(end - 1),)
            elif name == 'CBRANCH':
                targets = (self._destination(end - 1), end)
            elif name in _TERMINATORS:
                raise ValueError(f'{va:#x}: unsupported {name}')
            else:
                targets = (end,)
            for dest in targets:
                if dest not in ends:
                    raise ValueError(f'{va:#x}: path outside listing; check function or --count')
            self.edges[start] = tuple(node(dest, stack) for dest in dict.fromkeys(targets))
            for dest in self.edges[start]:
                self.predecessors[dest].append(start)
