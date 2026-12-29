"""Real cyclic ARM dispatch, checked without executing target bytes or LLVM IR."""

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')

from test_android import cli
from test_elf import image, read_elf
from test_projection import fold


# LLVM 19 cross-assembled .text, with all labels resolved inside the listing.
# The dispatcher visits first, second, done and returns (a + b) XOR b.
A64_CONSTANT = bytes.fromhex('68000010 01000014 00011fd6 0000018b 48000010 fdffff17 '
                             '000001ca 48000010 faffff17 c0035fd6')
THUMB_CONSTANT = bytes.fromhex('0ff20402 ffe7 9746 00eb0100 0ff20402 f9e7 00bf '
                               '80ea0100 0ff20402 f3e7 00bf 7047')
# x2 counts two iterations. x8 retains the original input's table choice,
# independently of arithmetic changes to the return register in each handler.
SYMBOLIC2 = bytes.fromhex('420080d2 08004092 091682d2 287968f8 00011fd6 '
                          '0000018b 03000014 000001cb 01000014 420400f1 41ffff54 c0035fd6')
SYMBOLIC4 = bytes.fromhex('420080d2 08044092 091682d2 287968f8 00011fd6 '
                          '0000018b 07000014 000001cb 05000014 000001ca 03000014 '
                          '000001aa 01000014 420400f1 c1feff54 c0035fd6')
TABLE2 = '14110000000000001c11000000000000'
TABLE4 = TABLE2 + '24110000000000002c11000000000000'
CONSTANT_CASES = [
    pytest.param(A64_CONSTANT, 183, 64, None, 10, id='aarch64'),
    pytest.param(THUMB_CONSTANT, 40, 32, 'thumb', 12, id='thumb'),
]
SYMBOLIC_CASES = [
    pytest.param(SYMBOLIC2, TABLE2, 12, 1, id='two-target'),
    pytest.param(SYMBOLIC4, TABLE4, 16, 3, id='four-target'),
]


def cyclic_image(code, table='', machine=183, bits=64):
    data = bytearray(image(machine, bits, code))
    raw = bytes.fromhex(table)
    data[0xb0:0xb0 + len(raw)] = raw
    return bytes(data)


def lift_case(code, table='', machine=183, bits=64, mode=None, count=64, **options):
    options.setdefault('lift', True)
    return read_elf(cyclic_image(code, table, machine, bits), va=0x1100, count=count,
                    mode=mode, **options)


@pytest.mark.parametrize('code,machine,bits,mode,count', CONSTANT_CASES)
@pytest.mark.parametrize('path_split', [False, True])
def test_constant_dispatch_selects_each_actual_target_in_a_cycle(code, machine, bits, mode, count, path_split):
    report = lift_case(code, machine=machine, bits=bits, mode=mode, count=count,
                       unroll=3, path_split=path_split, decompile=True)
    assert 'return ' in report['pseudocode']
    mask = (1 << bits) - 1
    for a, b in [(0, 0), (0, 7), (3, 4), (7, 11), (mask, 3), (1 << (bits - 1), mask)]:
        assert fold(report['llvm_ir'], a, b, bits) == (((a + b) & mask) ^ b)
    with llvm.parse_assembly(report['llvm_ir']) as module:
        module.verify()
        fn, = module.functions
        for block in fn.blocks:
            term = list(block.instructions)[-1]
            assert term.opcode in ('br', 'ret')
            assert '!karyo.va' in str(term)
            if term.opcode == 'br':
                assert len(list(term.operands)) == 1


@pytest.mark.parametrize('code,table,count,selector', SYMBOLIC_CASES)
def test_symbolic_finite_targets_split_all_choices_on_each_visit(code, table, count, selector):
    text = lift_case(code, table, count=count, unroll=2, path_split=True)['llvm_ir']
    assert 'br i1' in text
    mask = (1 << 64) - 1
    for a in [*range(8), mask, 1 << 63]:
        b = 7
        expected = (a + 2 * b, a - 2 * b, a, a | b)[a & selector] & mask
        assert fold(text, a, b) == expected
    with llvm.parse_assembly(text) as module:
        module.verify()
        for fn in module.functions:
            for block in fn.blocks:
                instructions = list(block.instructions)
                assert not any(op.opcode in ('load', 'store', 'inttoptr', 'switch') for op in instructions)
                assert instructions[-1].opcode in ('br', 'ret')
                assert '!karyo.va' in str(instructions[-1])


@pytest.mark.parametrize('code,machine,bits,mode,count', CONSTANT_CASES)
def test_constant_cyclic_projection_is_equivalent_for_all_inputs(code, machine, bits, mode, count):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    word = f'i{bits}'
    triple = 'aarch64-linux-android' if bits == 64 else 'thumbv7-linux-androideabi'
    reference = f'''target triple = "{triple}"
define {word} @reference({word} %a, {word} %b) {{
entry:
  %sum = add {word} %a, %b
  %result = xor {word} %sum, %b
  ret {word} %result
}}
'''
    text = lift_case(code, machine=machine, bits=bits, mode=mode, count=count, unroll=3)['llvm_ir']
    proof = verify_projection(reference, text)
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
    assert proof['regressions']


@pytest.mark.parametrize('code,table,count,selector', SYMBOLIC_CASES)
def test_split_cyclic_projection_matches_a_handwritten_reference(code, table, count, selector):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    high = '''%is_two = icmp eq i64 %index, 2
  %or = or i64 %a, %b
  %high = select i1 %is_two, i64 %a, i64 %or
  %tail = select i1 %is_one, i64 %diff, i64 %high''' if selector == 3 else '%tail = add i64 %diff, 0'
    reference = f'''target triple = "aarch64-linux-android"
define i64 @reference(i64 %a, i64 %b) {{
entry:
  %index = and i64 %a, {selector}
  %is_zero = icmp eq i64 %index, 0
  %is_one = icmp eq i64 %index, 1
  %twice = add i64 %b, %b
  %sum = add i64 %a, %twice
  %diff = sub i64 %a, %twice
  {high}
  %result = select i1 %is_zero, i64 %sum, i64 %tail
  ret i64 %result
}}
'''
    text = lift_case(code, table, count=count, unroll=2, path_split=True)['llvm_ir']
    proof = verify_projection(reference, text)
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
    assert proof['regressions']


@pytest.mark.parametrize('code,machine,bits,mode,count', CONSTANT_CASES)
def test_native_cyclic_cleanup_and_elf_object_preserve_the_projection(code, machine, bits, mode, count):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = lift_case(code, machine=machine, bits=bits, mode=mode, count=count,
                       unroll=3, native=True, decompile=True)
    assert 'return ' in report['pseudocode']
    assert fold(report['llvm_ir'], 7, 11, bits) == 25
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == (2 if bits == 64 else 1)
    assert int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == machine
    assert b'karyo_1100' in obj


@pytest.mark.parametrize('code,table,count,selector', SYMBOLIC_CASES)
def test_native_symbolic_cyclic_cleanup_requires_static_equivalence(code, table, count, selector):
    pytest.importorskip('z3')
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = lift_case(code, table, count=count, unroll=2, path_split=True,
                       native=True, smt=True, decompile=True)
    assert report['smt_equivalence']['status'] == 'equivalent'
    assert report['smt']['status'] == 'sat'
    assert 'return ' in report['pseudocode']
    for a in range(selector + 1):
        expected = (a + 14, a - 14, a, a | 7)[a] & ((1 << 64) - 1)
        assert fold(report['llvm_ir'], a, 7) == expected
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == 183 and b'karyo_1100' in obj


def test_cyclic_dispatch_cli_retains_source_and_emits_no_partial_result(tmp_path):
    path = tmp_path / 'cyclic.so'
    original = cyclic_image(SYMBOLIC4, TABLE4)
    path.write_bytes(original)
    result = cli(path, '--va', '0x1100', '--count', '16', '--unroll', '2', '--path-split', '--llvm')
    assert result.returncode == 0 and not result.stderr
    assert fold(result.stdout, 1, 7) == (1 - 14) & ((1 << 64) - 1)
    assert fold(result.stdout, 3, 7) == 7
    assert path.read_bytes() == original
    failed = cli(path, '--va', '0x1100', '--count', '16', '--unroll', '1', '--path-split', '--llvm')
    assert failed.returncode == 2 and not failed.stdout
    assert 'visit limit' in failed.stderr and 'Traceback' not in failed.stderr
    assert path.read_bytes() == original
