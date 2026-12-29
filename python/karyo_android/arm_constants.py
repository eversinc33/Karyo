"""Bounded constant facts for static ARM indirect control-flow targets."""

from collections import deque


CONTROL = frozenset({'RETURN', 'BRANCH', 'CBRANCH', 'BRANCHIND', 'CALL', 'CALLIND'})
_MAX_BLOCKS = 8192
_MAX_WORK = 500_000


def direct_destination(ops, marks, index):
    dest = ops[index].inputs[0]
    if dest.space.name == 'ram':
        return marks.get(dest.offset)
    if dest.space.name == 'const':
        sign = 1 << (8 * dest.size - 1)
        return index + ((dest.offset ^ sign) - sign)
    return None


def _zero(var):
    return var.space.name == 'register' and var.getRegisterName() in ('xzr', 'wzr')


def _read(env, var):
    if var.space.name == 'const':
        return int(var.offset) & ((1 << (8 * var.size)) - 1)
    if _zero(var):
        return 0
    for (space, offset, size), number in env.items():
        if space == var.space.name and offset <= var.offset and var.offset + var.size <= offset + size:
            return (number >> (8 * (var.offset - offset))) & ((1 << (8 * var.size)) - 1)
    return None


def _assign(env, var, number):
    if var is None or var.space.name not in ('register', 'unique') or _zero(var):
        return
    for key in list(env):
        space, offset, size = key
        if space == var.space.name and offset < var.offset + var.size and var.offset < offset + size:
            del env[key]
    if number is not None:
        env[var.space.name, var.offset, var.size] = number & ((1 << (var.size * 8)) - 1)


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


def resolve_indirect(ops, marks):
    """Meet constant facts over reachable edges, retaining all discovered edges."""
    if not any(op.opcode.name in ('BRANCHIND', 'CALLIND') for op in ops):
        return {}
    leaders = {0, len(ops)} | set(marks.values())
    for index, op in enumerate(ops):
        name = op.opcode.name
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
    pending = deque([0])
    queued = {0}
    discovered = {}
    targets = {}
    remaining = _MAX_WORK

    while pending:
        start = pending.popleft()
        queued.remove(start)
        env = incoming[start].copy()
        end = ends[start]
        for index in range(start, end):
            remaining -= 1 + len(env)
            if remaining < 0:
                raise ValueError('ARM indirect target analysis budget exceeded')
            op = ops[index]
            name = op.opcode.name
            if name == 'IMARK':
                env = {key: value for key, value in env.items() if key[0] != 'unique'}
            elif name == 'CALLOTHER':
                env.clear()
            elif name not in CONTROL:
                _assign(env, op.output, _fold(op, [_read(env, var) for var in op.inputs]))

        index = end - 1
        op = ops[index]
        name = op.opcode.name
        if name in ('BRANCHIND', 'CALLIND'):
            # Once discovered, an edge can only add incoming states. Removing a
            # stale edge could incorrectly restore a constant at a later join.
            edges = discovered.setdefault(start, set())
            target = _read(env, op.inputs[0])
            dest = marks.get(target)
            targets.pop(index, None)
            if dest is not None:
                edges.add(dest)
                targets[index] = dest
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

        outgoing = {} if name in ('CALL', 'CALLIND') else env
        for dest in sorted(s for s in successors if s in ends):
            current = incoming.get(dest)
            remaining -= len(outgoing) + (len(current) if current is not None else 0)
            if remaining < 0:
                raise ValueError('ARM indirect target analysis budget exceeded')
            merged = outgoing.copy() if current is None else {
                key: number for key, number in current.items() if outgoing.get(key) == number}
            if current is None or merged != current:
                incoming[dest] = merged
                if dest not in queued:
                    pending.append(dest)
                    queued.add(dest)
    return targets
