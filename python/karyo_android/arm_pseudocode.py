"""Static, fixed-width pseudocode for a single integer return projection."""

import re

from llvmlite import binding as llvm


_BINARY = {'add': '+', 'sub': '-', 'mul': '*', 'and': '&', 'or': '|', 'xor': '^'}
_COMPARE = {'eq': '==', 'ne': '!=', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>='}
_FLAGS = {'nuw', 'nsw', 'exact', 'disjoint', 'nneg', 'samesign'}
_SSA = r'%(?:"[^"]*"|[\w.$-]+)'
_ARG = rf'i\d+ (?:{_SSA}|-?\d+|true|false)'
_PLAIN_CALL = re.compile(rf'\s*{_SSA} = (?:tail )?call i\d+ @llvm\.\w+\.i\d+\({_ARG}(?:, {_ARG})*\)')
_INTRINSIC = re.compile(r'llvm\.(smin|smax|umin|umax|fshl|fshr|abs|bswap|bitreverse|ctpop|ctlz|cttz)\.i\d+')


def _width(typ):
    if typ.type_kind != llvm.TypeKind.integer:
        raise ValueError(f'expected scalar integer, got {typ}')
    return typ.type_width


def _name(value, pattern, fallback):
    return value.name if re.fullmatch(pattern, value.name) else fallback


def _expression(inst, operands, atom):
    op = inst.opcode
    bits = _width(inst.type)
    if op == 'call':
        callee = operands[-1]
        match = _INTRINSIC.fullmatch(callee.name)
        if (callee.value_kind != llvm.ValueKind.function or not match or list(inst.attributes)
                or not _PLAIN_CALL.fullmatch(str(inst))):
            raise ValueError('unsupported call')
        args = ', '.join(map(atom, operands[:-1]))
        return f'llvm_{match[1]}_u{bits}({args})'

    # The binding exposes neither predicates nor integer flags. Read only the
    # canonical instruction prefix, never operand names or trailing metadata.
    prefix = re.match(rf'^\s*{_SSA} = \w+ ((?:[a-z]+ )*)i\d+\b', str(inst))
    if not prefix:
        raise ValueError(f'unsupported instruction: {op}')
    flags = prefix[1].split()
    pred = flags.pop() if op == 'icmp' and flags else ''
    if not _FLAGS.issuperset(flags):
        raise ValueError(f'unsupported modifiers on {op}')
    suffix = f" /* poison if {' or '.join(flags)} violated */" if flags else ''
    args = list(map(atom, operands))
    if op in _BINARY:
        expr = f'(u{bits})({args[0]} {_BINARY[op]} {args[1]})'
    elif op in ('shl', 'lshr', 'ashr'):
        expr = f'{op}_u{bits}({args[0]}, {args[1]})'
    elif op in ('zext', 'sext', 'trunc'):
        src = _width(operands[0].type)
        expr = f'{op}_u{src}_u{bits}({args[0]})'
    elif op == 'icmp' and re.fullmatch(r'eq|ne|[us](?:lt|le|gt|ge)', pred):
        kind = 's' if pred.startswith('s') else 'u'
        cast = f'({kind}{_width(operands[0].type)})'
        expr = f'{cast}{args[0]} {_COMPARE[pred[-2:]]} {cast}{args[1]}'
    elif op == 'select':
        expr = f'{args[0]} ? {args[1]} : {args[2]}'
    else:
        raise ValueError(f'unsupported instruction: {op}')
    return expr + suffix


def _render(fn):
    signature = fn.global_value_type
    if signature.is_function_vararg or list(fn.attributes):
        raise ValueError('unsupported function signature or attributes')
    result = _width(signature.get_function_return())
    name = _name(fn, r'karyo_[0-9a-f]+', 'projection')
    names = {}
    params = []
    for i, arg in enumerate(fn.arguments):
        if list(arg.attributes):
            raise ValueError('unsupported parameter attributes')
        names[arg] = _name(arg, r'[xr]\d+', f'arg{i}')
        params.append(f'u{_width(arg.type)} {names[arg]}')
    lines = [
        '/* uN: modulo 2^N, sN: signed two\'s complement. LLVM poison rules apply.',
        ' * Cast/shift and llvm_* helpers use LLVM semantics (ashr sign-fills, lshr zero-fills). */',
        f"u{result} {name}({', '.join(params)}) {{",
    ]
    blocks = {b: list(b.instructions) for b in fn.blocks}
    labels = {b: _name(b, r'va_[0-9a-f]+_\d+', f'block{i}') for i, b in enumerate(blocks)}
    copies = {}
    index = 0
    for block, instructions in blocks.items():
        for inst in instructions:
            if re.search(r', !(?!karyo\.va )[-\w.]+ ', str(inst)):
                raise ValueError('unsupported instruction metadata')
            if inst.opcode in ('br', 'ret'):
                continue
            if inst.type.type_kind != llvm.TypeKind.integer:
                raise ValueError(f'unsupported instruction: {inst.opcode}')
            names[inst] = f'v{index}'
            lines.append(f'    u{_width(inst.type)} v{index};')
            index += 1
            if inst.opcode == 'phi':
                for source, value in zip(inst.incoming_blocks, inst.operands, strict=True):
                    # LLVM requires identical values for duplicate predecessor edges.
                    copies.setdefault((source, block), {})[inst] = value

    def atom(value):
        if value in names:
            return names[value]
        if value.value_kind != llvm.ValueKind.constant_int:
            raise ValueError(f'unsupported operand: {value.value_kind.name}')
        number = value.get_constant_value()
        literal = str(number) if number < 10 else hex(number)
        return f'u{_width(value.type)}({literal})'

    def edge(source, target, indent):
        incoming = copies.get((source, target), {})
        for dest, value in incoming.items():
            lines.append(f'{indent}u{_width(dest.type)} next_{names[dest]} = {atom(value)};')
        for dest in incoming:
            lines.append(f'{indent}{names[dest]} = next_{names[dest]};')
        lines.append(f'{indent}goto {labels[target]};')

    for block, instructions in blocks.items():
        lines.append(f'{labels[block]}:')
        for inst in instructions:
            args = list(inst.operands)
            if inst.opcode == 'phi':
                continue
            if inst.opcode == 'ret':
                lines.append(f'    return {atom(args[0])};')
            elif inst.opcode == 'br':
                if len(args) == 1:
                    edge(block, args[0], '    ')
                else:
                    # LLVM's operand order differs from its printed branch syntax.
                    cond, false_block, true_block = args
                    lines.append(f'    if ({atom(cond)}) {{')
                    edge(block, true_block, '        ')
                    lines.append('    } else {')
                    edge(block, false_block, '        ')
                    lines.append('    }')
            else:
                lines.append(f'    {names[inst]} = {_expression(inst, args, atom)};')
    return '\n'.join([*lines, '}']) + '\n'


def render_pseudocode(llvm_ir: str) -> str:
    """Verify and display one integer projection without executing or optimizing it."""
    if not isinstance(llvm_ir, str) or '\0' in llvm_ir:
        raise ValueError('expected textual LLVM IR')
    try:
        with llvm.create_context() as context, llvm.parse_assembly(llvm_ir, context) as module:
            module.verify()
            functions = [fn for fn in module.functions if not fn.is_declaration]
            if len(functions) != 1 or list(module.global_variables):
                raise ValueError('expected one integer projection without globals')
            return _render(functions[0])
    except RuntimeError as exc:
        raise ValueError(f'LLVM verification failed: {exc}') from exc
