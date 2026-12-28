"""Optional Z3 SMT solving for bounded Android ARM integer return projections.

Never executes target code or generated LLVM IR. All queries are pure bit-vector
constraints derived from verified LLVM IR and solved with a bounded timeout.
"""

import re

_SSA = r'%(?:"[^"]*"|[\w.$-]+)'
_INT = r'-?\d+'
_VALUE = rf'(?:{_SSA}|{_INT}|true|false)'
_BIN = {
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b,
    'and': lambda a, b: a & b,
    'or': lambda a, b: a | b,
    'xor': lambda a, b: a ^ b,
    'shl': lambda a, b: a << b,
    'lshr': lambda z3, a, b: z3.LShR(a, b),
    'ashr': lambda z3, a, b: a >> b,
    'udiv': lambda z3, a, b: z3.If(b == 0, z3.BitVecVal(-1, a.size()), z3.UDiv(a, b)),
    'urem': lambda z3, a, b: z3.If(b == 0, a, z3.URem(a, b)),
    'sdiv': lambda z3, a, b: z3.If(b == 0, z3.BitVecVal(-1, a.size()), a / b),
    'srem': lambda z3, a, b: z3.If(b == 0, a, a % b),
}
_Z3_BIN = frozenset(('lshr', 'ashr', 'udiv', 'urem', 'sdiv', 'srem'))
_ICMP = {
    'eq': lambda a, b: a == b,
    'ne': lambda a, b: a != b,
    'ult': lambda z3, a, b: z3.ULT(a, b),
    'ule': lambda z3, a, b: z3.ULE(a, b),
    'ugt': lambda z3, a, b: z3.UGT(a, b),
    'uge': lambda z3, a, b: z3.UGE(a, b),
    'slt': lambda a, b: a < b,
    'sle': lambda a, b: a <= b,
    'sgt': lambda a, b: a > b,
    'sge': lambda a, b: a >= b,
}
_ASSIGN = re.compile(rf'^\s*({_SSA}) = (\w+)\s*(.*)$')
_PHI = re.compile(rf'^\s*({_SSA}) = phi (i\d+)\s+(.*)$')
_PHI_ITEM = re.compile(rf'^\s*({_VALUE})\s*,\s*({_SSA})\s*$')
_CALL = re.compile(rf'^\s*{_SSA} = call i(\d+) @llvm\.(ctlz|cttz|ctpop)\.i\d+\(i\d+ ({_VALUE})\)$')
_COND_BR = re.compile(rf'^\s*br i1 ({_VALUE}), label %\S+, label %\S+\s*$')
_UNCOND_BR = re.compile(rf'^\s*br label ({_SSA})\s*$')
_CMP = {
    '==': lambda a, b: a == b,
    '!=': lambda a, b: a != b,
    '<': lambda a, b: a < b,
    '<=': lambda a, b: a <= b,
    '>': lambda a, b: a > b,
    '>=': lambda a, b: a >= b,
}


def _import_z3():
    try:
        import z3
    except ImportError as exc:
        raise ValueError('SMT solving requires z3-solver: python -m pip install ".[arm-smt]"') from exc
    return z3


def _import_llvm():
    try:
        from llvmlite import binding as llvm
    except ImportError as exc:
        raise ValueError('SMT solving requires llvmlite: python -m pip install ".[arm-smt]"') from exc
    return llvm


def _clean(text):
    line = re.sub(r';[^\n]*', '', text).strip()
    return re.sub(r',\s*![^,]+!\d+$', '', line).strip()


def _split_args(rest):
    """Split canonical LLVM operand lists on top-level commas."""
    args, current, depth = [], [], 0
    for char in rest:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
        elif char == ',' and depth == 0:
            args.append(''.join(current).strip())
            current = []
            continue
        current.append(char)
    args.append(''.join(current).strip())
    return args


def _parse_type(text):
    match = re.fullmatch(r'i(\d+)', text)
    if not match:
        raise ValueError(f'unsupported LLVM type: {text}')
    return int(match[1])


def _parse_number(value):
    if type(value) is int:
        return value
    if isinstance(value, str):
        return int(value, 0)
    raise ValueError(f'expected an integer: {value!r}')


def _parse_value(text, width, env, z3):
    text = text.strip()
    if text.startswith('%'):
        key = text.lstrip('%')
        if key not in env:
            raise ValueError(f'undefined SSA value {text}')
        return env[key]
    prefix = re.match(r'^i\d+\s+(.+)$', text)
    if prefix:
        text = prefix[1].strip()
    if text in ('true', 'false'):
        return z3.BitVecVal(1 if text == 'true' else 0, width)
    if re.fullmatch(_INT, text):
        return z3.BitVecVal(int(text), width)
    raise ValueError(f'unsupported LLVM value {text!r}')


def _popcount(value, width, z3):
    bits = [z3.Extract(i, i, value) for i in range(width)]
    acc_width = max(width + 1, width.bit_length() + 1)
    total = z3.ZeroExt(acc_width - 1, bits[0])
    for bit in bits[1:]:
        total = total + z3.ZeroExt(acc_width - 1, bit)
    return z3.Extract(width - 1, 0, total)


def _encode(fn, z3, max_paths=64):
    if list(fn.attributes) or fn.global_value_type.is_function_vararg:
        raise ValueError('unsupported function attributes or varargs')
    ret_width = _parse_type(str(fn.global_value_type.get_function_return()))
    blocks = {}
    for block in fn.blocks:
        lines = [_clean(str(inst)) for inst in block.instructions]
        blocks[block.name] = lines
    if len(blocks) > max_paths * 4:
        raise ValueError('SMT block limit exceeded')
    entry = next(iter(blocks))
    env = {arg.name: z3.BitVec(arg.name, _parse_type(str(arg.type))) for arg in fn.arguments}
    argument_names = set(env)
    results = []
    work = [(entry, env.copy(), [], [])]
    while work:
        current, env, constraints, path = work.pop()
        if current not in blocks:
            raise ValueError('SMT solver reached a missing block')
        if current in path:
            raise ValueError('SMT solver requires an acyclic control-flow graph')
        cond = None
        next_block = None
        terminated = False
        for line in blocks[current]:
            if line.startswith('ret '):
                ret_type, ret_value = line[4:].split(None, 1)
                if _parse_type(ret_type) != ret_width:
                    raise ValueError('return type mismatch')
                value = _parse_value(ret_value.strip(), ret_width, env, z3)
                results.append((env, value, constraints, path, ret_width))
                terminated = True
                break
            cond_br = _COND_BR.fullmatch(line)
            if cond_br:
                cond = _parse_value(cond_br[1], 1, env, z3) != z3.BitVecVal(0, 1)
                true_block, false_block = re.findall(r'label %(\S+)', line)
                next_block = (true_block.rstrip(','), false_block.rstrip(','))
                break
            uncond = _UNCOND_BR.fullmatch(line)
            if uncond:
                next_block = (uncond[1].lstrip('%'),)
                break
            phi = _PHI.fullmatch(line)
            if phi:
                incoming = []
                width = _parse_type(phi[2])
                for item in (part.strip() for part in re.findall(r'\[\s*([^\[\]]+)\s*\]', phi[3])):
                    match = _PHI_ITEM.fullmatch(item)
                    if not match:
                        raise ValueError(f'unsupported LLVM phi: {line}')
                    incoming.append((match[2], match[1]))
                selected = [val for pred, val in incoming if pred.lstrip('%') == path[-1]]
                if len(selected) != 1:
                    raise ValueError('SMT solver requires a statically known phi predecessor')
                env[phi[1].replace('%', '')] = _parse_value(selected[0], width, env, z3)
                continue
            match = _ASSIGN.match(line)
            if not match:
                # PHI/switch and unparsed terminators are rejected instead of approximated.
                raise ValueError(f'unsupported LLVM instruction: {line}')
            dest, opcode, rest = match[1], match[2], match[3]
            dest = dest.lstrip('%')
            args = _split_args(rest)
            if opcode == 'icmp':
                pred, typ, operands = rest.split(None, 2)
                left, right = _split_args(operands)
                width = _parse_type(typ)
                a = _parse_value(left, width, env, z3)
                b = _parse_value(right, width, env, z3)
                if pred not in _ICMP:
                    raise ValueError(f'unsupported icmp predicate {pred}')
                flag = _ICMP[pred](z3, a, b) if pred.startswith('u') else _ICMP[pred](a, b)
                env[dest] = z3.If(flag, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
                continue
            if opcode == 'select':
                typ, cond_text, left, right = args
                width = _parse_type(typ)
                flag = _parse_value(cond_text, 1, env, z3) != z3.BitVecVal(0, 1)
                env[dest] = z3.If(flag, _parse_value(left, width, env, z3),
                                  _parse_value(right, width, env, z3))
                continue
            if opcode in ('zext', 'sext', 'trunc'):
                src_type, value, to_keyword, typ = rest.split()
                if to_keyword != 'to':
                    raise ValueError(f'unsupported LLVM cast: {line}')
                width = _parse_type(typ)
                src_match = re.fullmatch(r'i(\d+)', src_type)
                src_width = int(src_match[1]) if src_match else 1
                val = _parse_value(value, src_width, env, z3)
                if opcode == 'trunc' and width > src_width:
                    raise ValueError('trunc cannot widen')
                if opcode != 'trunc' and width < src_width:
                    raise ValueError('extend cannot narrow')
                env[dest] = (z3.SignExt(width - src_width, val) if opcode == 'sext'
                             else z3.ZeroExt(width - src_width, val) if width > src_width
                             else z3.Extract(width - 1, 0, val))
                continue
            if opcode == 'call':
                call = _CALL.fullmatch(line)
                if not call:
                    raise ValueError(f'unsupported LLVM call: {line}')
                width = int(call[1])
                bits = _parse_value(call[3], width, env, z3)
                if call[2] == 'ctpop':
                    env[dest] = _popcount(bits, width, z3)
                elif call[2] == 'ctlz':
                    env[dest] = z3.Concat(*[z3.If(z3.Extract(i, i, bits) == 1,
                                                 z3.BitVecVal(width - 1 - i, width),
                                                 z3.BitVecVal(0, width))
                                            for i in range(width - 1, -1, -1)])
                else:
                    env[dest] = z3.Concat(*[z3.If(z3.Extract(i, i, bits) == 0,
                                                 z3.BitVecVal(i, width),
                                                 z3.BitVecVal(0, width))
                                            for i in range(width - 1, -1, -1)])
                continue
            if opcode in _BIN:
                typ, operands = rest.split(None, 1)
                left, right = _split_args(operands)
                width = _parse_type(typ)
                a = _parse_value(left, width, env, z3)
                b = _parse_value(right, width, env, z3)
                fn_op = _BIN[opcode]
                env[dest] = fn_op(z3, a, b) if opcode in _Z3_BIN else fn_op(a, b)
                continue
            raise ValueError(f'unsupported LLVM instruction: {line}')
        if terminated:
            continue
        if next_block is None or (len(next_block) == 2 and cond is None):
            raise ValueError('unsupported LLVM branch or terminator')
        if len(work) + len(results) >= max_paths:
            raise ValueError('SMT path limit exceeded')
        for index, dest in enumerate(next_block):
            choice = cond if len(next_block) == 2 else z3.BoolVal(True)
            guard = choice if index == 0 else z3.Not(choice)
            work.append((dest, env.copy(), [*constraints, guard], [*path, current]))
    return results, argument_names


def solve_projection(llvm_ir: str, *, constraints=(), timeout_ms=2000) -> dict:
    """Solve fixed-width bit-vector queries on one verified Android integer projection.

    Returns a JSON-ready dict with `sat` if any bounded path satisfies the
    constraints, plus a model mapping argument names to unsigned decimal strings.
    `unsat` means every statically enumerated path was infeasible under the
    constraints. Unsupported IR, timeouts and unknown results raise ValueError.
    """
    if not isinstance(llvm_ir, str) or '\0' in llvm_ir:
        raise ValueError('expected textual LLVM IR')
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= 30000:
        raise ValueError('timeout_ms must be an integer in 1..30000')
    if constraints is None:
        constraints = ()
    try:
        llvm = _import_llvm()
        with llvm.create_context() as context, llvm.parse_assembly(llvm_ir, context) as module:
            module.verify()
            functions = [fn for fn in module.functions if not fn.is_declaration]
            if len(functions) != 1 or list(module.global_variables):
                raise ValueError('expected one integer projection without globals')
            z3 = _import_z3()
            paths, argument_names = _encode(functions[0], z3)
            ret_width = paths[0][4]
            model = {}
            selected_path = []
            sat = False
            for env, result, equations, path, _ in paths:
                solver = z3.Solver()
                solver.set('timeout', timeout_ms)
                for expr in equations:
                    solver.add(expr)
                for item in constraints:
                    if isinstance(item, tuple) and len(item) == 2 and item[0] == 'return':
                        solver.add(result == z3.BitVecVal(_parse_number(item[1]), ret_width))
                    elif isinstance(item, str):
                        text = item.strip()
                        if text.startswith('return ') or text.startswith('result '):
                            spec = text.split(None, 1)[1].strip()
                            op, _, value = spec.partition(' ')
                            target = z3.BitVecVal(_parse_number(value), ret_width)
                            if op == '==':
                                solver.add(result == target)
                            elif op == '!=':
                                solver.add(result != target)
                            else:
                                raise ValueError(f'unsupported return constraint {item!r}')
                        elif text.startswith(('x', 'r')):
                            name, _, rest = text.partition(' ')
                            var = env.get(name)
                            if var is None:
                                raise ValueError(f'unknown argument constraint {item!r}')
                            op, _, number = rest.partition(' ')
                            bits = _parse_value(number, var.size(), env, z3)
                            if op not in _CMP:
                                raise ValueError(f'unsupported argument constraint {item!r}')
                            solver.add(_CMP[op](var, bits))
                        else:
                            raise ValueError(f'unsupported constraint {item!r}')
                    else:
                        raise ValueError(f'unsupported constraint {item!r}')
                status = solver.check()
                if status == z3.unknown:
                    raise ValueError('SMT solving timed out or was inconclusive')
                if status == z3.sat:
                    assignment = solver.model()
                    model = {}
                    for name, var in env.items():
                        if name not in argument_names:
                            continue
                        value = assignment.eval(var, model_completion=True)
                        if not z3.is_bv_value(value):
                            raise ValueError('SMT model did not produce a concrete bit-vector')
                        model[name] = str(value.as_long())
                    selected_path = path
                    sat = True
                    break
            return {'status': 'sat' if sat else 'unsat', 'model': model,
                    'path': selected_path, 'bits': ret_width}
    except RuntimeError as exc:
        raise ValueError(f'LLVM verification failed: {exc}') from exc


def find_input_for_return(llvm_ir: str, target: int, *, constraints=(), timeout_ms=2000) -> dict:
    """Find concrete AAPCS argument values that make the projection return target."""
    if type(target) is not int:
        raise ValueError('target must be an integer')
    return solve_projection(llvm_ir, constraints=[*constraints, ('return', target)],
                            timeout_ms=timeout_ms)


def render_model(result: dict) -> str:
    """Render a JSON-ready solve_projection result as ordered hex argument assignments."""
    if not isinstance(result, dict) or result.get('status') not in ('sat', 'unsat'):
        raise ValueError('expected a solve_projection result')
    if result['status'] == 'unsat':
        return 'unsat\n'
    model = result.get('model')
    if not isinstance(model, dict):
        raise ValueError('expected a sat model')
    return ''.join(f'{name} = {hex(int(value, 0))}\n' for name, value in model.items())
