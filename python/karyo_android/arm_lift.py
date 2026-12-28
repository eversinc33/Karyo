"""Lift an ARM leaf function to its integer result. Never execute input or IR."""

from dataclasses import dataclass

from llvmlite import binding as llvm, ir

from .arm_cfg import Graph
from .arm_ops import SUPPORTED, lower


# Preserve link provenance through copies, spills and joins, never as an integer.
_LINK = object()


@dataclass(frozen=True)
class _Frame:
    """A symbolic address relative to the entry SP, never a host pointer."""
    offset: int


@dataclass(frozen=True)
class _Spill:
    """A saved link, frame address or unknown register has no readable integer bytes."""
    offset: int
    width: int
    value: object


def _store(builder, state, off, width, value):
    # One key per byte lets the register SSA join merge only the bytes that differ.
    if not isinstance(value, ir.Value):
        spill = _Spill(off, width, value)
        for i in range(width):
            state['stack', off + i] = spill
        return
    if value.type.width != width * 8:
        raise ValueError('inconsistent stack store width')
    for i in range(width):
        shifted = builder.lshr(value, ir.Constant(value.type, 8 * i)) if i else value
        state['stack', off + i] = builder.trunc(shifted, ir.IntType(8))


def _load(builder, state, off, width):
    cells = [state.get(('stack', off + i)) for i in range(width)]
    first = cells[0]
    if (isinstance(first, _Spill) and (first.offset, first.width) == (off, width)
            and all(cell == first for cell in cells)):
        return first.value
    if not all(isinstance(cell, ir.Value) for cell in cells):
        raise ValueError('unresolved or partial stack reload')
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


def _scalar(builder, opcode, args, bits):
    if opcode == 'COPY':
        return args[0]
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
    def __init__(self, builder, state, target):
        self.builder = builder
        self.state = state
        self.target = target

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

    def memory(self, op):
        store = op.opcode.name == 'STORE'
        address = self.read(op.inputs[1])
        width = op.inputs[2].size if store else op.output.size
        if op.inputs[0].getSpaceFromConst().name != 'ram' or not isinstance(address, _Frame):
            raise ValueError('only fixed private stack slots are supported')
        off = address.offset
        if not -65536 <= off <= -width:
            raise ValueError('access outside private stack frame')
        if store:
            _store(self.builder, self.state, off, width, self.read(op.inputs[2]))
        else:
            self.write(op.output, _load(self.builder, self.state, off, width))

    def step(self, op, returns):
        code = op.opcode.name
        if code == 'IMARK':
            self.state = {k: v for k, v in self.state.items() if not (isinstance(k, tuple) and k[0] == 'tmp')}
        elif code in ('LOAD', 'STORE'):
            self.memory(op)
        elif code == 'CALLOTHER':
            # ISA changes at a return affect the caller, not the projected result.
            if not returns or op.inputs[0].getUserDefinedOpName() != 'setISAMode':
                raise ValueError('unsupported processor-specific operation')
        elif code not in ('BRANCH', 'CBRANCH', 'RETURN'):
            if op.output is None or code not in SUPPORTED:
                raise ValueError(f'unsupported P-Code {code}')
            args = [self.read(var) for var in op.inputs]
            # SLEIGH clears the Thumb bit of the link when returning via BX or POP.
            if (returns and code == 'INT_AND' and args[0] is _LINK and self.target.bits == 32
                    and isinstance(args[1], ir.Constant) and args[1].constant == 0xfffffffe):
                self.write(op.output, _LINK)
            else:
                self.write(op.output, _scalar(self.builder, code, args, op.output.size * 8))

    def finish(self, op, successors):
        if not successors:
            if self.state.get('sp') != _Frame(0):
                raise ValueError('unbalanced stack at return')
            if self.read(op.inputs[0]) is not _LINK:
                raise ValueError('unresolved or changed return address')
            result = _integer(self.state.get(self.target.inputs[0]), 'return value')
            return self.builder.ret(result)
        if len(successors) == 1:
            return self.builder.branch(successors[0])
        cond = _integer(self.read(op.inputs[1]), 'condition')
        predicate = self.builder.icmp_unsigned('!=', cond, ir.Constant(cond.type, 0))
        return self.builder.cbranch(predicate, *successors)


def _join(builder, sources):
    if len(sources) == 1:
        return sources[0][1].copy()
    state = {}
    for key in sources[0][1]:
        values = [s.get(key) for _, s in sources]
        first = values[0]
        if all(value == first for value in values):
            state[key] = first
        elif all(isinstance(v, ir.Value) for v in values) and all(v.type == first.type for v in values):
            phi = builder.phi(first.type)
            for (block, _), value in zip(sources, values):
                phi.add_incoming(value, block)
            state[key] = phi
        # Undefined on any path means unavailable, not an LLVM undef.
    return state


def _verify(module):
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
        return str(parsed)
    except RuntimeError as exc:
        raise ValueError(f'LLVM verification failed: {exc}') from exc


def lift_arm(data: bytes, abi: str, instructions: list[dict]) -> str:
    """Produce a verified SSA module for the integer return register, not a replacement function."""
    graph = Graph(data, abi, instructions)
    target = graph.target
    module = ir.Module(name='karyo_arm')
    module.triple = target.triple
    word = ir.IntType(target.bits)
    signature = ir.FunctionType(word, [word] * len(target.inputs))
    fn = ir.Function(module, signature, name=f'karyo_{graph.entry:x}')
    initial = {'sp': _Frame(0), target.link: _LINK}
    for arg, name in zip(fn.args, target.inputs):
        arg.name = name
        initial[name] = arg
    blocks = {i: fn.append_basic_block(f'va_{graph.address[i]:x}_{i}') for i in graph.order}
    ends = {}
    for start in graph.order:
        builder = ir.IRBuilder(blocks[start])
        incoming = [(blocks[p], ends[p]) for p in graph.predecessors[start]]
        block = _Block(builder, _join(builder, incoming) if incoming else initial, target)
        last = graph.ends[start] - 1
        returns = graph.ops[last].opcode.name == 'RETURN'
        for index in range(start, last + 1):
            try:
                block.step(graph.ops[index], returns and graph.address[index] == graph.address[last])
            except ValueError as exc:
                raise ValueError(f'{graph.address[index]:#x}: {exc}') from exc
        term = block.finish(graph.ops[last], [blocks[i] for i in graph.edges[start]])
        term.set_metadata('karyo.va', module.add_metadata([ir.Constant(ir.IntType(64), graph.address[last])]))
        ends[start] = block.state
    return _verify(module)
