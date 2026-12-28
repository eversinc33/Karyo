"""Scalar integer P-Code to LLVM IR."""

from llvmlite import ir


_BINARY = {'INT_ADD': 'add', 'INT_SUB': 'sub', 'INT_MULT': 'mul',
           'INT_AND': 'and_', 'INT_OR': 'or_', 'INT_XOR': 'xor'}
_BOOL = {'BOOL_AND': 'and_', 'BOOL_OR': 'or_', 'BOOL_XOR': 'xor'}
_COMPARE = {'INT_EQUAL': '==', 'INT_NOTEQUAL': '!=', 'INT_LESS': '<',
            'INT_LESSEQUAL': '<=', 'INT_SLESS': '<', 'INT_SLESSEQUAL': '<='}
_SHIFT = {'INT_LEFT': 'shl', 'INT_RIGHT': 'lshr', 'INT_SRIGHT': 'ashr'}
_DIV = {'INT_DIV', 'INT_REM', 'INT_SDIV', 'INT_SREM'}
DIV_OPS = frozenset(_DIV)
_UNARY = {'COPY', 'INT_ZEXT', 'INT_SEXT', 'INT_2COMP', 'INT_NEGATE', 'BOOL_NEGATE'}
SUPPORTED = (_UNARY | _BINARY.keys() | _BOOL.keys() | _COMPARE.keys() | _SHIFT.keys()
             | _DIV | {'SUBPIECE', 'PIECE', 'INT_CARRY', 'INT_SCARRY', 'INT_SBORROW'})


def _resize(builder, value, bits, signed=False):
    if value.type.width == bits:
        return value
    cast = builder.sext if signed else builder.zext
    if value.type.width > bits:
        cast = builder.trunc
    return cast(value, ir.IntType(bits))


def _shift(builder, op, value, count):
    width = value.type.width
    # Compare before narrowing: e.g. a count of 256 must not become i8 zero.
    count = _resize(builder, count, max(count.type.width, width.bit_length()))
    large = builder.icmp_unsigned('>=', count, ir.Constant(count.type, width))
    safe = builder.select(large, ir.Constant(count.type, width - 1), count)
    result = getattr(builder, op)(value, _resize(builder, safe, width))
    if op == 'ashr':
        return result
    return builder.select(large, ir.Constant(value.type, 0), result)


def lower(builder, opcode: str, args: list, bits: int) -> ir.Value:
    """Emit one integer expression, returning an integer of exactly bits bits."""
    if bits < 1 or len(args) != (1 if opcode in _UNARY else 2) or not all(
            isinstance(v.type, ir.IntType) for v in args):
        raise ValueError(f'{opcode}: invalid integer operands or width')
    x = args[0]
    width = x.type.width

    def boolean(v):
        return builder.icmp_unsigned('!=', v, ir.Constant(v.type, 0))

    if opcode in ('COPY', 'INT_ZEXT', 'INT_SEXT'):
        return _resize(builder, x, bits, opcode == 'INT_SEXT')
    if opcode == 'INT_2COMP':
        return _resize(builder, builder.neg(x), bits)
    if opcode == 'INT_NEGATE':
        return _resize(builder, builder.not_(x), bits)
    if opcode == 'BOOL_NEGATE':
        return _resize(builder, builder.not_(boolean(x)), bits)

    y = args[1]
    if opcode in _BOOL:
        result = getattr(builder, _BOOL[opcode])(boolean(x), boolean(y))
    elif opcode in _SHIFT:
        result = _shift(builder, _SHIFT[opcode], x, y)
    elif opcode == 'SUBPIECE':
        # The offset is in bytes. Widen before scaling to avoid wrapping.
        offset = _resize(builder, y, y.type.width + 3)
        result = _shift(builder, 'lshr', x, builder.mul(offset, ir.Constant(offset.type, 8)))
    elif opcode == 'PIECE':
        total = width + y.type.width
        high = builder.shl(_resize(builder, x, total), ir.Constant(ir.IntType(total), y.type.width))
        result = builder.or_(high, _resize(builder, y, total))
    elif x.type != y.type:
        raise ValueError(f'{opcode}: mismatched integer widths')
    elif opcode in _BINARY:
        result = getattr(builder, _BINARY[opcode])(x, y)
    elif opcode in _DIV:
        if not isinstance(y, ir.Constant):
            raise ValueError(f'{opcode}: nonconstant divisor is not supported')
        mask = (1 << width) - 1
        divisor = int(y.constant) & mask
        if divisor == 0:
            raise ValueError(f'{opcode}: division by zero')
        signed = opcode in ('INT_SDIV', 'INT_SREM')
        remainder = opcode in ('INT_REM', 'INT_SREM')
        if signed:
            signed_divisor = divisor - (1 << width) if divisor & (1 << (width - 1)) else divisor
            if signed_divisor == -1:
                if remainder:
                    result = ir.Constant(x.type, 0)
                elif not isinstance(x, ir.Constant):
                    raise ValueError(f'{opcode}: signed division by -1 requires a constant dividend')
                else:
                    dividend = int(x.constant) & mask
                    if dividend == 1 << (width - 1):
                        raise ValueError(f'{opcode}: signed division overflow')
                    result = ir.Constant(x.type, (0 - dividend) & mask)
            else:
                result = getattr(builder, 'srem' if remainder else 'sdiv')(x, y)
        else:
            result = getattr(builder, 'urem' if remainder else 'udiv')(x, y)
    elif opcode in _COMPARE:
        compare = builder.icmp_signed if opcode.startswith('INT_S') else builder.icmp_unsigned
        result = compare(_COMPARE[opcode], x, y)
    elif opcode == 'INT_CARRY':
        result = builder.icmp_unsigned('<', builder.add(x, y), x)
    elif opcode in ('INT_SCARRY', 'INT_SBORROW'):
        # A signed overflow changes the value on a truncate/sign-extend round trip.
        op = builder.add if opcode == 'INT_SCARRY' else builder.sub
        wide = op(builder.sext(x, ir.IntType(width + 1)), builder.sext(y, ir.IntType(width + 1)))
        restored = builder.sext(builder.trunc(wide, x.type), wide.type)
        result = builder.icmp_signed('!=', wide, restored)
    else:
        raise ValueError(f'unsupported integer operation: {opcode}')
    return _resize(builder, result, bits)
