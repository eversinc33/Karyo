"""Lift a bounded ARM function to its integer result. Never execute input or IR."""

from dataclasses import dataclass

from llvmlite import binding as llvm, ir

from .arm_cfg import MAX_BLOCKS, Graph
from .arm_constants import is_mode_effect
from .arm_ops import DIV_OPS, SUPPORTED, lower


# Preserve link provenance through copies, spills and joins, never as an integer.
_LINK = object()
# A possibly written global byte must never fall back to its ELF initial value.
_GLOBAL_UNKNOWN = object()


@dataclass(frozen=True)
class _Frame:
    """A symbolic address relative to the entry SP, never a host pointer."""
    offset: int


@dataclass(frozen=True)
class _CallLink:
    """A local BL continuation can only return to this site with the same SP."""
    site: int
    stack: _Frame


@dataclass(frozen=True)
class _Spill:
    """A saved link, frame address or unknown register has no readable integer bytes."""
    offset: int
    width: int
    value: object


def _store(builder, state, off, width, value, prefix='stack'):
    # One key per byte lets the register SSA join merge only the bytes that differ.
    if not isinstance(value, ir.Value):
        spill = _Spill(off, width, value)
        for i in range(width):
            state[prefix, off + i] = spill
        return
    if value.type.width != width * 8:
        raise ValueError(f'inconsistent {prefix} store width')
    for i in range(width):
        shifted = builder.lshr(value, ir.Constant(value.type, 8 * i)) if i else value
        state[prefix, off + i] = builder.trunc(shifted, ir.IntType(8))


def _load(builder, state, off, width, prefix='stack'):
    cells = [state.get((prefix, off + i)) for i in range(width)]
    first = cells[0]
    if (isinstance(first, _Spill) and (first.offset, first.width) == (off, width)
            and all(cell == first for cell in cells)):
        return first.value
    if not all(isinstance(cell, ir.Value) for cell in cells):
        raise ValueError(f'unresolved or partial {prefix} reload')
    # Keep a uniform width so LLVM can combine adjacent masks on the same word.
    word = ir.IntType(width * 8)
    value = builder.zext(first, word)
    for i, high in enumerate(cells[1:], 1):
        lane = builder.shl(builder.zext(high, word), ir.Constant(word, 8 * i))
        value = builder.or_(value, lane)
    return value


def _integer(value, purpose):
    if not isinstance(value, ir.Value):
        raise ValueError(f'{purpose} depends on unknown input or a symbolic address')
    return value


def _constant_int(value):
    """Fold a constant address expression without executing any generated IR."""
    if isinstance(value, ir.Constant):
        return int(value.constant)
    if not isinstance(value, ir.Instruction) or value.type.width > 64:
        return None
    args = [_constant_int(operand) for operand in value.operands]
    if any(arg is None for arg in args):
        return None
    mask = (1 << value.type.width) - 1
    if value.opname == 'add':
        return sum(args) & mask
    if value.opname == 'sub' and len(args) == 2:
        return (args[0] - args[1]) & mask
    if value.opname in ('and', 'or', 'xor') and len(args) == 2:
        fn = {'and': lambda a, b: a & b, 'or': lambda a, b: a | b, 'xor': lambda a, b: a ^ b}[value.opname]
        return fn(args[0], args[1]) & mask
    if value.opname in ('zext', 'trunc') and len(args) == 1:
        return args[0] & mask
    return None


def _scalar(builder, opcode, args, bits):
    if opcode == 'COPY':
        return args[0]
    if opcode in DIV_OPS:
        if len(args) != 2 or not isinstance(args[1], ir.Constant):
            raise ValueError(f'{opcode}: nonconstant divisor is not supported')
        width = args[1].type.width
        divisor = int(args[1].constant) & ((1 << width) - 1)
        if divisor == 0:
            raise ValueError(f'{opcode}: division by zero')
        if opcode in ('INT_SDIV', 'INT_SREM') and divisor == (1 << width) - 1:
            if not isinstance(args[0], ir.Constant):
                raise ValueError(f'{opcode}: signed division by -1 requires a constant dividend')
    if opcode in ('INT_ADD', 'INT_SUB') and isinstance(args[0], _Frame) and isinstance(args[1], ir.Constant):
        sign = 1 << (args[1].type.width - 1)
        delta = (args[1].constant ^ sign) - sign
        return _Frame(args[0].offset + (delta if opcode == 'INT_ADD' else -delta))
    # Unavailable incoming flags and non-argument registers may be read by
    # dead flag computations or prologues. Never guess them to be zero.
    if not all(isinstance(arg, ir.Value) for arg in args):
        return None
    return lower(builder, opcode, args, bits)


def _alias(var):
    name = var.getRegisterName()
    if name.startswith('w') and name[1:].isdigit():
        return 'x' + name[1:]
    return name


class _Block:
    def __init__(self, builder, state, target, overlay=None):
        self.builder = builder
        self.state = state
        self.target = target
        self.overlay = overlay

    def read(self, var):
        space = var.space.name
        if space == 'const':
            return ir.Constant(ir.IntType(var.size * 8), var.offset)
        if space == 'unique':
            return self.state.get(('tmp', var.offset, var.size))
        if space != 'register':
            raise ValueError(f'unsupported address space {space}')
        name = var.getRegisterName()
        if name in ('xzr', 'wzr'):
            return ir.Constant(ir.IntType(var.size * 8), 0)
        alias = _alias(var)
        value = self.state.get(alias) if name else None
        if alias != name and not isinstance(value, ir.Value):
            return None  # A W-register view cannot preserve a symbolic 64-bit address.
        if isinstance(value, ir.Value) and value.type.width != var.size * 8:
            if alias != name and value.type.width == 64:
                return self.builder.trunc(value, ir.IntType(32))
            raise ValueError(f'unsupported register view {name}')
        return value

    def write(self, var, value):
        space = var.space.name
        if space == 'unique':
            self.state['tmp', var.offset, var.size] = value
        elif space == 'register' and var.getRegisterName():
            name = var.getRegisterName()
            if name in ('xzr', 'wzr'):
                return
            if name != _alias(var) and isinstance(value, ir.Value):
                value = self.builder.zext(value, ir.IntType(64))
            self.state[_alias(var)] = value
        else:
            raise ValueError(f'unsupported {space} destination')

    def memory(self, op, candidates):
        store = op.opcode.name == 'STORE'
        address = self.read(op.inputs[1])
        width = op.inputs[2].size if store else op.output.size
        if op.inputs[0].getSpaceFromConst().name != 'ram':
            raise ValueError('only fixed private stack slots are supported')
        if isinstance(address, _Frame):
            off = address.offset
            if not -65536 <= off <= -width:
                raise ValueError('access outside private stack frame')
            if store:
                _store(self.builder, self.state, off, width, self.read(op.inputs[2]))
            else:
                self.write(op.output, _load(self.builder, self.state, off, width))
            return
        if not store and candidates:
            address = _integer(address, 'table load address')
            word = ir.IntType(width * 8)
            value = ir.Constant(word, candidates[-1][1])
            # The final alternative is exhaustive only because every incoming
            # address was proved finite by the shared constant analysis.
            for va, number in reversed(candidates[:-1]):
                match = self.builder.icmp_unsigned('==', address, ir.Constant(address.type, va))
                value = self.builder.select(match, ir.Constant(word, number), value)
            self.write(op.output, value)
            return
        const_address = _constant_int(address)
        if const_address is not None and self.overlay is not None:
            if store:
                if not self.overlay.is_writable(const_address, width):
                    raise ValueError(f'stores to global memory require a writable segment at {const_address:#x}')
                value = _integer(self.read(op.inputs[2]), 'global store value')
                _store(self.builder, self.state, const_address, width, value, prefix='global')
                return
            if self.overlay.is_writable(const_address, width):
                cells = [self.state.get(('global', const_address + i)) for i in range(width)]
                if all(isinstance(cell, ir.Value) for cell in cells):
                    self.write(op.output, _load(self.builder, self.state, const_address, width, prefix='global'))
                    return
                if any(cell is not None for cell in cells):
                    raise ValueError(f'writable global load at {const_address:#x} has a partial prior store')
                raw = self.overlay.read_initial(const_address, width)
            else:
                raw = self.overlay.read_const(const_address, width)
            self.write(op.output, ir.Constant(ir.IntType(width * 8), int.from_bytes(raw, 'little')))
            return
        if const_address is not None and store:
            raise ValueError('stores to global memory require an ELF overlay')
        raise ValueError('only fixed private stack slots and read-only global constants are supported')

    def step(self, op, returns, mode_effect=False, load_values=()):
        code = op.opcode.name
        if code == 'IMARK':
            self.state = {k: v for k, v in self.state.items() if not (isinstance(k, tuple) and k[0] == 'tmp')}
        elif code in ('LOAD', 'STORE'):
            self.memory(op, load_values)
        elif code == 'CALLOTHER':
            # Return-mode changes affect the caller, not this integer projection.
            # All other mode effects require the shared fixed-ISA proof.
            if not is_mode_effect(op) or not (returns or mode_effect):
                raise ValueError('unsupported processor-specific operation')
        elif code not in ('BRANCH', 'CBRANCH', 'BRANCHIND', 'RETURN'):
            if op.output is None or code not in SUPPORTED:
                raise ValueError(f'unsupported P-Code {code}')
            args = [self.read(var) for var in op.inputs]
            # SLEIGH clears the Thumb bit of the link when returning via BX or POP.
            link = args[0] if args else None
            if (returns and code == 'INT_AND' and (link is _LINK or isinstance(link, _CallLink))
                    and self.target.bits == 32 and isinstance(args[1], ir.Constant)
                    and args[1].constant == 0xfffffffe):
                self.write(op.output, link)
            else:
                self.write(op.output, _scalar(self.builder, code, args, op.output.size * 8))

    def condition(self, op):
        cond = _integer(self.read(op.inputs[1]), 'condition')
        return self.builder.icmp_unsigned('!=', cond, ir.Constant(cond.type, 0))

    def translate(self, graph, start):
        last = graph.ends[start] - 1
        returns = graph.ops[last].opcode.name == 'RETURN'
        for index in range(graph.starts[start], last + 1):
            try:
                if graph.ops[index].opcode.name in ('CALL', 'CALLIND'):
                    sp = self.state.get('sp')
                    if not isinstance(sp, _Frame):
                        raise ValueError('unknown SP at direct call')
                    self.state[self.target.link] = _CallLink(start, sp)
                else:
                    self.step(graph.ops[index], returns and graph.address[index] == graph.address[last],
                              index in graph.mode_effects, graph.loads.get(index, ()))
            except ValueError as exc:
                raise ValueError(f'{graph.address[index]:#x}: {exc}') from exc

    def finish(self, graph, start, successors):
        last = graph.ends[start] - 1
        if start in graph.return_sites:
            link = self.read(graph.ops[last].inputs[0])
            if not isinstance(link, _CallLink) or link.site != graph.return_sites[start]:
                raise ValueError(f'{graph.address[last]:#x}: changed local return address')
            if self.state.get('sp') != link.stack:
                raise ValueError(f'{graph.address[last]:#x}: unbalanced stack at local return')
        va = ir.Constant(ir.IntType(64), graph.address[last])
        metadata = self.builder.module.add_metadata([va])
        if len(successors) > 1 and graph.ops[last].opcode.name == 'BRANCHIND':
            return self._dispatch(graph, last, successors, metadata)
        term = self._terminate(graph.ops[last], successors)
        term.set_metadata('karyo.va', metadata)
        return (self.builder.block,) * len(successors)

    def _dispatch(self, graph, last, successors, metadata):
        builder = self.builder
        if len(builder.function.blocks) + len(successors) - 2 > MAX_BLOCKS:
            raise ValueError('ARM indirect dispatch block budget exceeded')
        target = _integer(self.read(graph.ops[last].inputs[0]), 'indirect target')
        predecessors = []
        for index, (dest, successor) in enumerate(zip(graph.indirect[last][:-1], successors[:-1])):
            final = index == len(successors) - 2
            otherwise = successors[-1] if final else builder.append_basic_block(f'indirect_{last}_{index}')
            address = ir.Constant(target.type, graph.address[dest])
            condition = builder.icmp_unsigned('==', target, address)
            predecessors.append(builder.block)
            builder.cbranch(condition, successor, otherwise).set_metadata('karyo.va', metadata)
            if not final:
                builder.position_at_end(otherwise)
        return (*predecessors, builder.block)

    def _terminate(self, op, successors):
        if not successors:
            if self.state.get('sp') != _Frame(0):
                raise ValueError('unbalanced stack at return')
            if self.read(op.inputs[0]) is not _LINK:
                raise ValueError('unresolved or changed return address')
            result = _integer(self.state.get(self.target.inputs[0]), 'return value')
            return self.builder.ret(result)
        if len(successors) == 1:
            return self.builder.branch(successors[0])
        if op.opcode.name != 'CBRANCH':
            raise ValueError(f'unsupported multi-edge {op.opcode.name}')
        return self.builder.cbranch(self.condition(op), *successors)


def _join(builder, sources):
    if len(sources) == 1:
        return sources[0][1].copy()
    state = {}
    keys = dict.fromkeys(sources[0][1])
    for _, incoming in sources[1:]:
        keys.update((key, None) for key in incoming if isinstance(key, tuple) and key[0] == 'global')
    for key in keys:
        values = [s.get(key) for _, s in sources]
        first = values[0]
        if all(value == first for value in values):
            state[key] = first
        elif all(isinstance(v, ir.Value) for v in values) and all(v.type == first.type for v in values):
            phi = builder.phi(first.type)
            for (block, _), value in zip(sources, values):
                phi.add_incoming(value, block)
            state[key] = phi
        elif isinstance(key, tuple) and key[0] == 'global':
            state[key] = _GLOBAL_UNKNOWN
        # Undefined on any path means unavailable, not an LLVM undef.
    return state


def _optimize(module):
    try:
        parsed = llvm.parse_assembly(str(module))
        parsed.verify()
        # Only integer IR, no host code generation, execution or target ABI rewrites.
        with llvm.create_pass_builder(None, llvm.create_pipeline_tuning_options()) as pb:
            with llvm.create_new_module_pass_manager() as passes:
                passes.add_instruction_combine_pass()
                passes.add_dead_code_elimination_pass()
                passes.run(parsed, pb)
        parsed.verify()
        return parsed
    except RuntimeError as exc:
        raise ValueError(f'LLVM verification failed: {exc}') from exc


def _constant_value(block, value, remaining):
    # Temporarily expose the selector as the sole return of the trace. LLVM
    # optimizes a separate parsed copy, never the live SSA values or builder.
    builder = block.builder
    selector = builder.zext(value, ir.IntType(block.target.bits))
    probe = builder.ret(selector)
    try:
        remaining -= sum(len(bb.instructions) for bb in builder.function.blocks)
        if remaining < 0:
            raise ValueError('ARM unroll LLVM probe budget exceeded')
        with _optimize(builder.module) as parsed:
            parsed_fn = parsed.get_function(builder.function.name)
            tail = next(bb for bb in parsed_fn.blocks if bb.name == builder.block.name)
            term = list(tail.instructions)[-1]
            if term.opcode == 'ret':
                value, = term.operands
                if value.value_kind == llvm.ValueKind.constant_int:
                    return value.get_constant_value(), remaining
    finally:
        builder.remove(probe)
    return None, remaining


def _edge_state(state, selector, number, remaining, *, conditional):
    # Facts belong to this actual comparison edge, not the parent or a sibling.
    pending = [(selector, number)]
    known = {}
    remaining -= len(state)
    while pending:
        remaining -= 1
        if remaining < 0:
            raise ValueError('ARM unroll edge fact budget exceeded')
        value, number = pending.pop()
        number &= (1 << value.type.width) - 1
        if id(value) in known:
            continue
        known[id(value)] = ir.Constant(value.type, number)
        if not conditional or not isinstance(value, ir.Instruction):
            continue
        if value.opname in ('zext', 'sext'):
            pending.append((value.operands[0], number))
        elif value.type.width == 1 and (value.opname, number) in (('and', 1), ('or', 0)):
            # Only these Boolean results force both operands independently.
            pending.extend((operand, number) for operand in value.operands)
        elif value.opname in ('icmp', 'xor'):
            left, right = value.operands
            if isinstance(left, ir.Constant):
                left, right = right, left
            if not isinstance(right, ir.Constant):
                continue
            constant = int(right.constant) & ((1 << right.type.width) - 1)
            if value.opname == 'xor':
                if value.type.width == 1:
                    pending.append((left, number ^ constant))
            elif value.op in ('eq', 'ne'):
                equal = bool(number) == (value.op == 'eq')
                if equal:
                    pending.append((left, constant))
                elif left.type.width == 1:
                    pending.append((left, 1 ^ constant))
                elif constant == 0:
                    # A nonzero integer is not necessarily one. Only a chain
                    # of boolean extensions has a single nonzero value.
                    casts = []
                    source = left
                    while isinstance(source, ir.Instruction) and source.opname in ('zext', 'sext'):
                        remaining -= 1
                        if remaining < 0:
                            raise ValueError('ARM unroll edge fact budget exceeded')
                        casts.append(source)
                        source = source.operands[0]
                    if source.type.width == 1:
                        truth = 1
                        pending.append((source, truth))
                        for cast in reversed(casts):
                            width = cast.operands[0].type.width
                            if cast.opname == 'sext' and truth & (1 << (width - 1)):
                                truth |= ((1 << cast.type.width) - 1) ^ ((1 << width) - 1)
                            pending.append((cast, truth))
    return {key: known.get(id(value), value) for key, value in state.items()}, remaining


def _unroll(graph, fn, initial, limit, overlay, path_split=False):
    # Bound every trace and repeated LLVM prefix processing independently of
    # visits. With path_split, symbolic selectors fork one trace per edge.
    remaining_ops = 100_000
    remaining_probe_work = 500_000

    def new_block(dest):
        bb = fn.append_basic_block(f'va_{graph.address[graph.starts[dest]]:x}_{dest}')
        placeholder = ir.IRBuilder(bb).unreachable()
        return dest, bb, placeholder

    work = [(0, fn.append_basic_block('entry'), None, initial.copy(), {})]
    while work:
        start, bb, placeholder, state, visits = work.pop()
        if placeholder is not None:
            ir.IRBuilder(bb).remove(placeholder)
        block = _Block(ir.IRBuilder(bb), state, graph.target, overlay)
        visits = visits.copy()
        visits[start] = visits.get(start, 0) + 1
        if visits[start] > limit:
            raise ValueError(f'{graph.address[graph.starts[start]]:#x}: ARM unroll visit limit exceeded')
        remaining_ops -= graph.ends[start] - graph.starts[start]
        if remaining_ops < 0 or len(fn.blocks) > MAX_BLOCKS:
            raise ValueError('ARM unroll global budget exceeded')
        block.translate(graph, start)
        edges = graph.edges[start]
        if not edges:
            block.finish(graph, start, [])
            continue
        if len(edges) > 1:
            last = graph.ends[start] - 1
            op = graph.ops[last]
            indirect = op.opcode.name == 'BRANCHIND'
            if indirect:
                selector = _integer(block.read(op.inputs[0]), 'indirect target')
            elif op.opcode.name == 'CBRANCH':
                selector = block.condition(op)
            else:
                raise ValueError(f'unsupported multi-edge {op.opcode.name}')
            value, remaining_probe_work = _constant_value(block, selector, remaining_probe_work)
            if value is not None:
                if indirect:
                    addresses = [graph.address[dest] for dest in graph.indirect[last]]
                    if value not in addresses:
                        raise ValueError('ARM unroll indirect target is outside the proven finite set')
                    edge = addresses.index(value)
                else:
                    edge = 0 if value else 1
                edges = (edges[edge],)
            elif not path_split:
                purpose = 'indirect target' if indirect else 'branch condition'
                raise ValueError(f'ARM unroll requires a constant {purpose}')
        if len(fn.blocks) + len(edges) > MAX_BLOCKS:
            raise ValueError('ARM unroll global budget exceeded')
        children = [new_block(dest) for dest in edges]
        block.finish(graph, start, [child for _, child, _ in children])
        for index, (dest, child, child_placeholder) in enumerate(children):
            state = block.state.copy()
            if len(edges) > 1:
                chosen = graph.address[graph.indirect[last][index]] if indirect else int(index == 0)
                state, remaining_probe_work = _edge_state(
                    state, selector, chosen, remaining_probe_work, conditional=not indirect)
            work.append((dest, child, child_placeholder, state, visits.copy()))


def lift_arm(data: bytes, abi: str, instructions: list[dict], *, unroll=0, inline_depth=0, arg_count=2,
             path_split=False, overlay=None) -> str:
    """Produce a verified SSA module for the integer return register, not a replacement function."""
    if type(unroll) is not int or not 0 <= unroll <= 64:
        raise ValueError('unroll must be an integer in 0..64')
    if type(inline_depth) is not int or not 0 <= inline_depth <= 8:
        raise ValueError('inline_depth must be an integer in 0..8')
    if type(arg_count) is not int or not 2 <= arg_count <= 8:
        raise ValueError('arg_count must be an integer in 2..8')
    if type(path_split) is not bool:
        raise ValueError('path_split must be a boolean')
    if path_split and not unroll:
        raise ValueError('path_split requires unroll > 0')
    graph = Graph(data, abi, instructions, allow_cycles=bool(unroll), inline_depth=inline_depth,
                  overlay=overlay)
    target = graph.target
    if arg_count > len(target.inputs):
        raise ValueError(f'arg_count must be at most {len(target.inputs)} for {abi}')
    module = ir.Module(name='karyo_arm')
    module.triple = target.triple
    word = ir.IntType(target.bits)
    signature = ir.FunctionType(word, [word] * arg_count)
    fn = ir.Function(module, signature, name=f'karyo_{graph.entry:x}')
    initial = {'sp': _Frame(0), target.link: _LINK}
    for arg, name in zip(fn.args, target.inputs[:arg_count]):
        arg.name = name
        initial[name] = arg
    if graph.order is None:
        _unroll(graph, fn, initial, unroll, overlay, path_split)
    else:
        _acyclic(graph, fn, initial, overlay)
    with _optimize(module) as parsed:
        return str(parsed)


def _acyclic(graph, fn, initial, overlay):
    blocks = {i: fn.append_basic_block(f'va_{graph.address[graph.starts[i]]:x}_{i}') for i in graph.order}
    ends, tails = {}, {}
    for start in graph.order:
        builder = ir.IRBuilder(blocks[start])
        incoming = [(tails[p, start], ends[p]) for p in graph.predecessors[start]]
        block = _Block(builder, _join(builder, incoming) if incoming else initial, graph.target, overlay)
        block.translate(graph, start)
        predecessors = block.finish(graph, start, [blocks[i] for i in graph.edges[start]])
        for dest, tail in zip(graph.edges[start], predecessors):
            tails[start, dest] = tail
        ends[start] = block.state
