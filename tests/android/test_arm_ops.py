"""LLVM checks on generated integer operations (no native sample execution)."""

import pytest

ir = pytest.importorskip('llvmlite.ir')
from llvmlite import binding as llvm
from karyo_android.arm_ops import lower
from llvm_checks import folded_return


def test_add_result_is_an_integer_of_the_declared_width():
    module = ir.Module()
    word = ir.IntType(32)
    func = ir.Function(module, ir.FunctionType(word, [word, word]), name='add')
    builder = ir.IRBuilder(func.append_basic_block('entry'))
    result = lower(builder, 'INT_ADD', list(func.args), 32)
    assert result.type == word
    builder.ret(result)
    llvm.parse_assembly(str(module)).verify()


@pytest.mark.parametrize('op,values,bits,expected', [
    ('COPY', [255], 8, 255),
    ('INT_ADD', [255, 1], 8, 0),
    ('INT_SUB', [0, 1], 8, 255),
    ('INT_MULT', [128, 2], 8, 0),
    ('INT_CARRY', [255, 1], 8, 1),
    ('INT_CARRY', [127, 1], 8, 0),
    ('INT_SCARRY', [127, 1], 8, 1),
    ('INT_SCARRY', [255, 1], 8, 0),
    ('INT_SBORROW', [128, 1], 8, 1),
    ('INT_SBORROW', [0, 1], 8, 0),
    ('INT_SLESS', [255, 1], 8, 1),
    ('INT_LESS', [255, 1], 1, 0),
    ('INT_SLESSEQUAL', [128, 128], 8, 1),
    ('INT_LESSEQUAL', [128, 1], 8, 0),
    ('INT_EQUAL', [1, 1], 8, 1),
    ('INT_NOTEQUAL', [1, 2], 8, 1),
    ('BOOL_NEGATE', [1], 8, 0),
    ('BOOL_AND', [1, 0], 8, 0),
    ('BOOL_OR', [1, 0], 8, 1),
    ('BOOL_XOR', [1, 1], 8, 0),
    ('INT_ZEXT', [128], 16, 128),
    ('INT_SEXT', [128], 16, 0xff80),
    ('INT_2COMP', [1], 8, 255),
    ('INT_NEGATE', [1], 8, 254),
    ('INT_XOR', [3, 5], 8, 6),
    ('INT_OR', [3, 5], 8, 7),
    ('INT_AND', [3, 5], 8, 1),
    ('PIECE', [0xab, 0xcd], 16, 0xabcd),
    ('SUBPIECE', [0xabcd, 1], 8, 0xab),
    ('INT_LEFT', [1, 7], 8, 128),
    ('INT_LEFT', [1, 8], 8, 0),
    ('INT_RIGHT', [255, 256], 8, 0),
    ('INT_SRIGHT', [128, 256], 8, 255),
    ('INT_SRIGHT', [127, 8], 8, 0),
    ('INT_DIV', [100, 7], 8, 14),
    ('INT_REM', [100, 7], 8, 2),
    ('INT_SDIV', [0xf6, 2], 8, 0xfb),
    ('INT_SREM', [0xf6, 3], 8, 0xff),
    ('INT_SDIV', [6, 0xff], 8, 0xfa),
    ('INT_SREM', [0x80, 0xff], 8, 0),
])
def test_fold_integer_expression(op, values, bits, expected):
    module = ir.Module()
    func = ir.Function(module, ir.FunctionType(ir.IntType(bits), []), name='expr')
    builder = ir.IRBuilder(func.append_basic_block('entry'))
    args = [ir.Constant(ir.IntType(8 if v < 256 else 16), v) for v in values]
    builder.ret(lower(builder, op, args, bits))
    with llvm.parse_assembly(str(module)) as parsed:
        assert folded_return(parsed, 'expr') == expected


@pytest.mark.parametrize('op', ['UNKNOWN'])
def test_unsupported_op(op):
    with pytest.raises(ValueError, match=op):
        lower(ir.IRBuilder(), op, [ir.Constant(ir.IntType(8), 1)] * 2, 8)


@pytest.mark.parametrize('op,values,reason', [
    ('INT_DIV', [1, 0], 'division by zero'),
    ('INT_REM', [1, 0], 'division by zero'),
    ('INT_SDIV', [0x80, 0xff], 'overflow'),
])
def test_division_rejections(op, values, reason):
    module = ir.Module()
    func = ir.Function(module, ir.FunctionType(ir.IntType(8), []), name='expr')
    builder = ir.IRBuilder(func.append_basic_block('entry'))
    args = [ir.Constant(ir.IntType(8), value) for value in values]
    with pytest.raises(ValueError, match=reason):
        lower(builder, op, args, 8)


def test_symbolic_divisor_rejected():
    module = ir.Module()
    word = ir.IntType(32)
    func = ir.Function(module, ir.FunctionType(word, [word, word]), name='expr')
    builder = ir.IRBuilder(func.append_basic_block('entry'))
    with pytest.raises(ValueError, match='nonconstant divisor'):
        lower(builder, 'INT_DIV', list(func.args), 32)
