"""Optional Z3 SMT solving for bounded Android ARM integer return projections.

Never executes target code or generated LLVM IR. All queries are pure bit-vector
constraints derived from verified LLVM IR and solved with a bounded timeout.
"""

import re
import time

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
    'udiv': lambda z3, a, b: z3.UDiv(a, b),
    'urem': lambda z3, a, b: z3.URem(a, b),
    'sdiv': lambda z3, a, b: a / b,
    'srem': lambda z3, a, b: z3.SRem(a, b),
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
_CALL = re.compile(rf'^\s*{_SSA} = call i(\d+) @llvm\.(ctlz|cttz|ctpop)\.i\d+\(i\d+ ({_VALUE})(?:, i1 (true|false))?\)$')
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
    width = int(match[1])
    if not 1 <= width <= 128:
        raise ValueError('unsupported LLVM integer width')
    return width


def _parse_number(value):
    if type(value) is int:
        return value
    if isinstance(value, str):
        return int(value, 0)
    raise ValueError(f'expected an integer: {value!r}')


def _parse_value(text, width, env, z3):
    text = re.sub(r'^i\d+\s+', '', text.strip())
    if text.startswith('%'):
        key = text.lstrip('%')
        if key not in env:
            raise ValueError(f'undefined SSA value {text}')
        if env[key].size() != width:
            raise ValueError('LLVM operand width mismatch')
        return env[key]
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


def _encode(fn, z3, max_paths=64, inputs=None):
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
    args = list(fn.arguments)
    if not 2 <= len(args) <= 8 or ret_width not in (32, 64):
        raise ValueError('unsupported integer projection signature')
    if any(str(arg.type) != f'i{ret_width}' or list(arg.attributes) for arg in args):
        raise ValueError('unsupported integer projection argument width or attributes')
    if any(not re.fullmatch(r'[\w.$-]+', value.name) for value in [*args, *fn.blocks]):
        raise ValueError('unsupported unnamed or quoted LLVM value')
    if inputs is None:
        inputs = [z3.BitVec(f'karyo_input_{i}', ret_width) for i in range(len(args))]
    if len(inputs) != len(args) or any(value.size() != ret_width for value in inputs):
        raise ValueError('projection argument signature mismatch')
    arguments = dict(zip((arg.name for arg in args), inputs))
    env = arguments.copy()
    results = []
    defined = []
    visited = set()
    operations = 0
    work = [(entry, env.copy(), [], [])]
    while work:
        current, env, constraints, path = work.pop()
        if current not in blocks:
            raise ValueError('SMT solver reached a missing block')
        if current in path:
            raise ValueError('SMT solver requires an acyclic control-flow graph')
        visited.add(current)
        cond = None
        next_block = None
        terminated = False
        for line in blocks[current]:
            operations += 1
            if operations > 100_000:
                raise ValueError('SMT operation limit exceeded')
            if line.startswith('ret '):
                ret_type, ret_value = line[4:].split(None, 1)
                if _parse_type(ret_type) != ret_width:
                    raise ValueError('return type mismatch')
                value = _parse_value(ret_value.strip(), ret_width, env, z3)
                results.append((env, value, constraints, [*path, current], ret_width))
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
                selected = [val for pred, val in incoming if path and pred.lstrip('%') == path[-1]]
                if not selected or len(set(selected)) != 1:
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
                cond_text, left, right = args
                width = _parse_type(left.split()[0])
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
                    if call[4] is not None:
                        raise ValueError('unsupported LLVM bitcount signature')
                    env[dest] = _popcount(bits, width, z3)
                else:
                    if call[4] is None:
                        raise ValueError('unsupported LLVM bitcount signature')
                    if call[4] == 'true':
                        defined.append((tuple(constraints), bits != 0))
                    count = z3.BitVecVal(width, width)
                    indices = range(width) if call[2] == 'ctlz' else range(width - 1, -1, -1)
                    for i in indices:
                        number = width - 1 - i if call[2] == 'ctlz' else i
                        count = z3.If(z3.Extract(i, i, bits) == 1, z3.BitVecVal(number, width), count)
                    env[dest] = count
                continue
            if opcode in _BIN:
                flags = set()
                if opcode == 'add':
                    while rest.startswith(('nuw ', 'nsw ')):
                        flag, rest = rest.split(None, 1)
                        flags.add(flag)
                typ, operands = rest.split(None, 1)
                left, right = _split_args(operands)
                width = _parse_type(typ)
                a = _parse_value(left, width, env, z3)
                b = _parse_value(right, width, env, z3)
                if opcode in ('shl', 'lshr', 'ashr'):
                    defined.append((tuple(constraints), z3.ULT(b, width)))
                if opcode in ('udiv', 'urem', 'sdiv', 'srem'):
                    defined.append((tuple(constraints), b != 0))
                    if opcode in ('sdiv', 'srem'):
                        defined.append((tuple(constraints), z3.Not(z3.And(a == (1 << (width - 1)), b == -1))))
                fn_op = _BIN[opcode]
                result = fn_op(z3, a, b) if opcode in _Z3_BIN else fn_op(a, b)
                for flag in sorted(flags):
                    extend = z3.ZeroExt if flag == 'nuw' else z3.SignExt
                    # One extra bit represents the exact sum of either pair of
                    # input ranges. Check promises before filtering return values.
                    exact = fn_op(extend(1, a), extend(1, b))
                    defined.append((tuple(constraints), exact == extend(1, result)))
                env[dest] = result
                continue
            raise ValueError(f'unsupported LLVM instruction: {line}')
        if terminated:
            continue
        if next_block is None or (len(next_block) == 2 and cond is None):
            raise ValueError('unsupported LLVM branch or terminator')
        if len(work) + len(results) + len(next_block) > max_paths:
            raise ValueError('SMT path limit exceeded')
        for index, dest in enumerate(next_block):
            choice = cond if len(next_block) == 2 else z3.BoolVal(True)
            guard = choice if index == 0 else z3.Not(choice)
            work.append((dest, env.copy(), [*constraints, guard], [*path, current]))
    if visited != set(blocks) or not results:
        raise ValueError('unsupported unreachable blocks or missing return paths')
    return results, arguments, defined


class _Query:
    """Share one wall-clock budget across every solver check in a query."""

    def __init__(self, timeout_ms):
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 30000:
            raise ValueError('timeout_ms must be an integer in 1..30000')
        self.z3 = _import_z3()
        self.deadline = time.monotonic() + timeout_ms / 1000

    def solver(self, equations=()):
        solver = self.z3.Solver()
        solver.add(*equations)
        return solver

    def check(self, solver):
        remaining = int((self.deadline - time.monotonic()) * 1000)
        if remaining < 1:
            raise ValueError('SMT solving timed out or was inconclusive')
        solver.set(timeout=remaining)
        status = solver.check()
        if status == self.z3.unknown:
            raise ValueError('SMT solving timed out or was inconclusive')
        return status


def _read_projection(text, z3, inputs=None):
    if not isinstance(text, str) or '\0' in text or len(text) > 16 * 1024 * 1024:
        raise ValueError('expected bounded textual LLVM IR')
    llvm = _import_llvm()
    try:
        with llvm.create_context() as context, llvm.parse_assembly(text, context) as module:
            module.verify()
            functions = [fn for fn in module.functions if not fn.is_declaration]
            if len(functions) != 1 or list(module.global_variables):
                raise ValueError('expected one integer projection without globals')
            triple = str(module.triple)
            if triple not in ('', 'aarch64-linux-android', 'armv7-linux-androideabi', 'thumbv7-linux-androideabi'):
                raise ValueError('unsupported projection target triple')
            paths, arguments, defined = _encode(functions[0], z3, inputs=inputs)
            if triple and (paths[0][4] != (64 if triple == 'aarch64-linux-android' else 32)
                           or len(arguments) > (8 if triple == 'aarch64-linux-android' else 4)):
                raise ValueError('projection target triple and signature width mismatch')
            return triple, paths, arguments, defined
    except RuntimeError as exc:
        raise ValueError(f'LLVM verification failed: {exc}') from exc


def _constraint_items(constraints):
    if constraints is None:
        return ()
    if isinstance(constraints, (str, bytes)):
        raise ValueError('unsupported constraint collection')
    try:
        items = []
        for item in constraints:
            if len(items) >= 256:
                raise ValueError('SMT constraint limit exceeded')
            items.append(item)
        return tuple(items)
    except TypeError as exc:
        raise ValueError('unsupported constraint collection') from exc


def _constraints(items, arguments, result, z3, *, allow_return=True):
    assumptions, outputs = [], []
    for item in items:
        if isinstance(item, tuple) and len(item) == 2 and item[0] == 'return':
            name, op, number = 'return', '==', item[1]
        elif isinstance(item, str):
            parts = item.split()
            if len(parts) != 3:
                raise ValueError(f'unsupported constraint {item!r}')
            name, op, number = parts
        else:
            raise ValueError(f'unsupported constraint {item!r}')
        if name in ('return', 'result'):
            if not allow_return or op not in ('==', '!='):
                raise ValueError('only argument constraints are allowed for equivalence')
            var, target = result, outputs
        else:
            if name not in arguments:
                raise ValueError(f'unknown argument constraint {item!r}')
            var, target = arguments[name], assumptions
        if op not in _CMP:
            raise ValueError(f'unsupported constraint operator {op!r}')
        try:
            value = z3.BitVecVal(_parse_number(number), var.size())
        except (TypeError, ValueError) as exc:
            raise ValueError(f'unsupported constraint value {item!r}') from exc
        target.append(_CMP[op](var, value))
    return assumptions, outputs


def _check_defined(query, defined, assumptions):
    z3 = query.z3
    invalid = [z3.And(*guards, z3.Not(condition)) for guards, condition in defined
               if not z3.is_true(z3.simplify(condition))]
    if invalid and query.check(query.solver([*assumptions, z3.Or(*invalid)])) == z3.sat:
        raise ValueError('undefined LLVM arithmetic under the argument constraints')


def _model_values(model, arguments):
    return {name: str(model.eval(var, model_completion=True).as_long()) for name, var in arguments.items()}


def solve_projection(llvm_ir: str, *, constraints=(), timeout_ms=2000) -> dict:
    """Solve bounded LLVM bit-vector paths without executing target code or IR.

    Undefined arithmetic is rejected under argument-only assumptions before
    return constraints are applied. Unsupported IR and inconclusive checks fail.
    """
    query = _Query(timeout_ms)
    z3 = query.z3
    _, paths, arguments, defined = _read_projection(llvm_ir, z3)
    items = _constraint_items(constraints)
    assumptions, _ = _constraints(items, arguments, paths[0][1], z3)
    _check_defined(query, defined, assumptions)
    for _, result, equations, path, bits in paths:
        _, outputs = _constraints(items, arguments, result, z3)
        solver = query.solver([*assumptions, *equations, *outputs])
        if query.check(solver) == z3.sat:
            return {'status': 'sat', 'model': _model_values(solver.model(), arguments), 'path': path, 'bits': bits}
    return {'status': 'unsat', 'model': {}, 'path': [], 'bits': paths[0][4]}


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
