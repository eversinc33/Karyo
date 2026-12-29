"""Bounded constant facts for static ARM indirect control-flow targets."""

from collections import deque
from dataclasses import dataclass
from itertools import product


CONTROL = frozenset({'RETURN', 'BRANCH', 'CBRANCH', 'BRANCHIND', 'CALL', 'CALLIND'})
_MAX_BLOCKS = 8192
_MAX_WORK = 500_000
_MAX_VALUES = 8


@dataclass(frozen=True)
class ConstantFacts:
    indirect: dict[int, tuple[int, ...]]
    loads: dict[int, tuple[tuple[int, int], ...]]
    mode_effects: set[int]


def is_mode_effect(op):
    """Recognize only SLEIGH's argument-free, output-free ISA-mode effect."""
    return (op.opcode.name == 'CALLOTHER' and op.output is None and len(op.inputs) == 1
            and op.inputs[0].space.name == 'const'
            and op.inputs[0].getUserDefinedOpName() == 'setISAMode')


def direct_destination(ops, marks, index):
    dest = ops[index].inputs[0]
    if dest.space.name == 'ram':
        return marks.get(dest.offset)
    if dest.space.name == 'const':
        sign = 1 << (8 * dest.size - 1)
        return index + ((dest.offset ^ sign) - sign)
    return None


def local_continuation(ops, marks, end):
    """A modeled call resumes only at a listed instruction boundary."""
    if 0 <= end < len(ops):
        op = ops[end]
        if op.opcode.name == 'IMARK' and marks.get(op.inputs[0].offset) == end:
            return end
    return None


def _zero(var):
    return var.space.name == 'register' and var.getRegisterName() in ('xzr', 'wzr')


def _read(env, var):
    if var.space.name == 'const':
        return frozenset({int(var.offset) & ((1 << (8 * var.size)) - 1)})
    if _zero(var):
        return frozenset({0})
    for (space, offset, size), values in env.items():
        if space == var.space.name and offset <= var.offset and var.offset + var.size <= offset + size:
            return frozenset((number >> (8 * (var.offset - offset))) & ((1 << (8 * var.size)) - 1)
                             for number in values)
    return None


def _assign(env, var, values):
    if var is None or var.space.name not in ('register', 'unique') or _zero(var):
        return
    for key in list(env):
        space, offset, size = key
        if space == var.space.name and offset < var.offset + var.size and var.offset < offset + size:
            del env[key]
    if values is not None:
        env[var.space.name, var.offset, var.size] = values


def _fold(op, args):
    """Keep only the existing address-constant subset, not a machine interpreter."""
    name = op.opcode.name
    if op.output is None or not args or any(arg is None for arg in args):
        return None
    bits = op.output.size * 8

    def signed(number, width):
        sign = 1 << (width - 1)
        return (number ^ sign) - sign

    if name == 'COPY' and len(args) == 1:
        return args[0]
    if name in ('INT_EQUAL', 'INT_NOTEQUAL') and len(args) == 2:
        return int(args[0] == args[1]) if name == 'INT_EQUAL' else int(args[0] != args[1])
    if name in ('INT_ADD', 'INT_SUB', 'INT_MULT', 'INT_AND', 'INT_OR', 'INT_XOR') and len(args) == 2:
        a, b = args
        return {'INT_ADD': a + b, 'INT_SUB': a - b, 'INT_MULT': a * b,
                'INT_AND': a & b, 'INT_OR': a | b, 'INT_XOR': a ^ b}[name]
    if name in ('INT_LEFT', 'INT_RIGHT', 'INT_SRIGHT') and len(args) == 2:
        a, b = args
        if 0 <= b < bits:
            return a << b if name == 'INT_LEFT' else (
                a >> b if name == 'INT_RIGHT' else signed(a, bits) >> b)
        if b >= bits:
            return 0 if name != 'INT_SRIGHT' or signed(a, bits) >= 0 else -1
    if name in ('INT_ZEXT', 'INT_SEXT') and len(args) == 1:
        return signed(args[0], op.inputs[0].size * 8) if name == 'INT_SEXT' else args[0]
    if name == 'INT_2COMP' and len(args) == 1:
        return -args[0]
    if name == 'INT_NEGATE' and len(args) == 1:
        return ~args[0]
    if name == 'SUBPIECE' and len(args) == 2 and 0 <= args[1] < op.inputs[0].size:
        return args[0] >> (8 * args[1])
    if name == 'PIECE' and len(args) == 2:
        return (args[0] << (op.inputs[1].size * 8)) | args[1]
    return None


def _masked_values(masks, bits):
    """Cover an unknown integer AND each proven mask without guessing a range."""
    values, work = set(), 0
    width_mask = (1 << bits) - 1
    for number in sorted(masks):
        mask = number & width_mask
        candidate = mask
        while True:
            work += 1
            values.add(candidate)
            if len(values) > _MAX_VALUES:
                return None, work
            if candidate == 0:
                break
            candidate = (candidate - 1) & mask
    return frozenset(values), work


def _evaluate(op, args):
    if op.output is None or not args or len(args) > 2:
        return None, 0
    if any(arg is None for arg in args):
        if op.opcode.name == 'INT_AND' and len(args) == 2 and args.count(None) == 1:
            masks = next(arg for arg in args if arg is not None)
            return _masked_values(masks, op.output.size * 8)
        return None, 0
    values, work = set(), 0
    mask = (1 << (op.output.size * 8)) - 1
    for combination in product(*args):
        work += 1
        number = _fold(op, combination)
        if number is None:
            return None, work
        values.add(number & mask)
        if len(values) > _MAX_VALUES:
            return None, work
    return frozenset(values), work


def _weight(env):
    return sum(1 + len(values) for values in env.values())


def _merge(current, outgoing):
    merged = {}
    for key in current.keys() & outgoing.keys():
        values = current[key] | outgoing[key]
        if len(values) <= _MAX_VALUES:
            merged[key] = values
    return merged


def _table_load(op, env, overlay):
    if (overlay is None or op.output is None or len(op.inputs) != 2
            or op.output.size not in (1, 2, 4, 8)
            or op.inputs[0].getSpaceFromConst().name != 'ram'):
        return (), 0
    addresses = _read(env, op.inputs[1])
    if not addresses:
        return (), 0
    entries, work = [], 0
    width = op.output.size
    for address in sorted(addresses):
        work += width
        if address + width > 1 << (op.inputs[1].size * 8):
            return (), work
        try:
            raw = overlay.read_const(address, width, file_backed=True)
        except ValueError:
            return (), work
        entries.append((address, int.from_bytes(raw, 'little')))
    return tuple(entries), work


def analyze_constants(ops, marks, *, overlay=None, isa_mode=None, inline_depth=0):
    """Merge facts per physical block, optionally routing matched local returns."""
    if type(inline_depth) is not int or not 0 <= inline_depth <= 8:
        raise ValueError('inline_depth must be an integer in 0..8')
    facts = ConstantFacts({}, {}, set())
    if not any(op.opcode.name in ('BRANCHIND', 'CALLIND', 'LOAD', 'CALLOTHER') for op in ops):
        return facts
    remaining = _MAX_WORK
    instruction_marks = []
    instruction = None
    listed_starts = set(marks.values())
    leaders = {0, len(ops)} | listed_starts
    for index, op in enumerate(ops):
        name = op.opcode.name
        if inline_depth:
            remaining -= 1
            if remaining < 0:
                raise ValueError('ARM indirect target analysis budget exceeded')
            if name == 'IMARK':
                instruction = index if marks.get(op.inputs[0].offset) == index else None
            elif index in listed_starts:
                instruction = None
            instruction_marks.append(instruction)
        if name in CONTROL:
            leaders.add(index + 1)
        if name in ('BRANCH', 'CBRANCH', 'CALL'):
            dest = direct_destination(ops, marks, index)
            if dest is not None and 0 <= dest < len(ops):
                leaders.add(dest)
    if len(leaders) - 1 > _MAX_BLOCKS:
        raise ValueError('ARM indirect target analysis budget exceeded')
    cuts = sorted(leaders)
    ends = dict(zip(cuts, cuts[1:]))
    incoming = {0: {}}
    contexts = {0: {()}}
    context_count = 1
    pending = deque([0])
    queued = {0}
    discovered = {}
    targets = facts.indirect

    while pending:
        start = pending.popleft()
        queued.remove(start)
        env = incoming[start].copy()
        end = ends[start]
        for index in range(start, end):
            remaining -= 1 + _weight(env)
            if remaining < 0:
                raise ValueError('ARM indirect target analysis budget exceeded')
            op = ops[index]
            name = op.opcode.name
            if name == 'IMARK':
                env = {key: value for key, value in env.items() if key[0] != 'unique'}
            elif name == 'CALLOTHER':
                # A fixed-ISA listing may retain integers only if the implicit
                # TB input proves this exact effect cannot change its mode.
                facts.mode_effects.discard(index)
                if (isa_mode is not None and isa_mode[1] in (0, 1) and is_mode_effect(op)
                        and _read(env, isa_mode[0]) == frozenset({isa_mode[1]})):
                    facts.mode_effects.add(index)
                elif (inline_depth and isa_mode is not None and isa_mode[1] in (0, 1)
                      and is_mode_effect(op) and _read(env, isa_mode[0]) in (None, frozenset({0, 1}))
                      and ops[end - 1].opcode.name == 'RETURN'
                      and instruction_marks[index] is not None
                      and instruction_marks[index] == instruction_marks[end - 1]
                      and () not in contexts[start]):
                    # A matched return forwards current callee integers. This
                    # does not prove TB or authorize any fixed-ISA control edge.
                    pass
                else:
                    env.clear()
            elif name not in CONTROL:
                if name == 'LOAD':
                    facts.loads.pop(index, None)
                    entries, work = _table_load(op, env, overlay)
                    values = frozenset(value for _, value in entries) if entries else None
                    if entries:
                        facts.loads[index] = entries
                else:
                    values, work = _evaluate(op, [_read(env, var) for var in op.inputs])
                remaining -= work
                if remaining < 0:
                    raise ValueError('ARM indirect target analysis budget exceeded')
                _assign(env, op.output, values)

        index = end - 1
        op = ops[index]
        name = op.opcode.name
        if name in ('BRANCHIND', 'CALLIND'):
            # Once discovered, an edge can only add incoming states. Removing a
            # stale edge could incorrectly restore finite facts at a later join.
            edges = discovered.setdefault(start, set())
            values = _read(env, op.inputs[0])
            destinations = {marks.get(value) for value in values} if values is not None else set()
            targets.pop(index, None)
            edges.update(dest for dest in destinations if dest is not None)
            if destinations and None not in destinations:
                targets[index] = tuple(sorted(destinations))
            successors = set(edges)
            if name == 'CALLIND':
                successors.add(end)
        elif name in ('BRANCH', 'CALL'):
            successors = {direct_destination(ops, marks, index)}
            if name == 'CALL':
                successors.add(end)
        elif name == 'CBRANCH':
            successors = {direct_destination(ops, marks, index), end}
        elif name == 'RETURN':
            successors = set()
        else:
            successors = {end}

        callee = None
        if inline_depth and name in ('CALL', 'CALLIND') and local_continuation(ops, marks, end) is not None:
            candidates = (targets.get(index, ()) if name == 'CALLIND' else
                          (direct_destination(ops, marks, index),) if op.inputs[0].space.name == 'ram' else ())
            if len(candidates) == 1 and candidates[0] in ends and candidates[0] != end:
                callee = candidates[0]

        for stack in sorted(contexts[start]):
            remaining -= 1 + len(stack) if inline_depth else 0
            if remaining < 0:
                raise ValueError('ARM indirect target analysis budget exceeded')
            if callee is not None:
                if len(stack) >= inline_depth:
                    raise ValueError('ARM inline depth exceeded')
                # Only an actual return may reach a modeled continuation.
                transfers = [(callee, stack + (start,), env)]
            elif name == 'RETURN' and stack:
                transfers = [(ends[stack[-1]], stack[:-1], env)]
            else:
                # An unmodeled callee cannot return using an enclosing call's
                # context. Its continuation still loses all integer facts.
                transfers = [(dest, () if inline_depth and name in ('CALL', 'CALLIND') and dest != end else stack,
                              {} if name in ('CALL', 'CALLIND') and dest == end else env)
                             for dest in sorted(s for s in successors if s in ends)]
            for dest, next_stack, outgoing in transfers:
                current = incoming.get(dest)
                remaining -= _weight(outgoing) + (_weight(current) if current is not None else 0)
                remaining -= 1 + len(next_stack) if inline_depth else 0
                if remaining < 0:
                    raise ValueError('ARM indirect target analysis budget exceeded')
                known = contexts.setdefault(dest, set())
                new_context = next_stack not in known
                if new_context:
                    context_count += 1
                    if context_count > _MAX_BLOCKS:
                        raise ValueError('ARM indirect target analysis budget exceeded')
                    known.add(next_stack)
                # All callers still meet at one physical environment. Matched
                # returns forward the callee's state, never a saved caller copy.
                merged = outgoing.copy() if current is None else _merge(current, outgoing)
                if current is None or merged != current or new_context:
                    incoming[dest] = merged
                    if dest not in queued:
                        pending.append(dest)
                        queued.add(dest)
    return facts
