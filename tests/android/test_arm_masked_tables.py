"""Masked indexes reach read-only tables without executing target bytes or IR."""

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')

from test_android import cli
from test_elf import image, read_elf
from test_projection import fold


# LLVM 19 cross-assembled .text. Tables start at file offset 0xb0 (VA 0x10b0),
# outside the selected instruction listing. Relative offsets include -8.
ABS64 = bytes.fromhex('08044092 091682d2 287968f8 00011fd6 0000018b c0035fd6 '
                      '000001cb c0035fd6 000001ca c0035fd6 000001aa c0035fd6')
REL64 = bytes.fromhex('08040012 091682d2 2879a8b8 a9000010 2801088b 00011fd6 '
                      '0000018b c0035fd6 000001cb c0035fd6 000001ca c0035fd6 '
                      '000001aa c0035fd6')
ARM_SPARSE = bytes.fromhex('052000e2 b03001e3 020193e7 1eff2fe1')
THUMB4 = bytes.fromhex('0322 0240 41f2b003 53f82220 9746 00bf 00eb0100 7047 00bf '
                      'a0eb0100 7047 00bf 80ea0100 7047 00bf 40ea0100 7047')
EIGHT64 = bytes.fromhex('08084092 091682d2 207968f8 c0035fd6')
ABS_TABLE = '1011000000000000181100000000000020110000000000002811000000000000'
CASES = [
    pytest.param('a64-absolute', ABS64, ABS_TABLE, 183, 64, None, 12, id='a64-absolute'),
    pytest.param('a64-relative', REL64, 'f8ffffff000000000800000010000000',
                 183, 64, None, 14, id='a64-relative'),
    pytest.param('arm-sparse', ARM_SPARSE, '0b00000016000000efbeaddeefbeadde2c00000037000000',
                 40, 32, 'arm', 4, id='arm-sparse'),
    pytest.param('thumb-absolute', THUMB4, '10110000181100002011000028110000',
                 40, 32, 'thumb', 17, id='thumb-absolute'),
    pytest.param('a64-eight', EIGHT64, '0b0000000000000016000000000000002100000000000000'
                 '2c00000000000000370000000000000042000000000000004d000000000000005800000000000000',
                 183, 64, None, 4, id='a64-eight'),
]
PARAMETERS = 'kind,code,table,machine,bits,mode,count'


def masked_image(code=ABS64, table=ABS_TABLE, machine=183, bits=64, flags=5):
    data = bytearray(image(machine, bits, code, flags=flags))
    raw = bytes.fromhex(table)
    data[0xb0:0xb0 + len(raw)] = raw
    return bytes(data)


def expected_return(kind, a, b, bits):
    if kind == 'arm-sparse':
        return {0: 11, 1: 22, 4: 44, 5: 55}[a & 5]
    if kind == 'a64-eight':
        return 11 * ((a & 7) + 1)
    return (a + b, a - b, a ^ b, a | b)[a & 3] & ((1 << bits) - 1)


@pytest.mark.parametrize(PARAMETERS, CASES)
def test_masked_table_retains_every_address_choice(kind, code, table, machine, bits, mode, count):
    text = read_elf(masked_image(code, table, machine, bits), va=0x1100, count=count,
                    mode=mode, lift=True, decompile=True)
    assert 'return ' in text['pseudocode']
    for a, b in [(i, 4) for i in range(8)] + [((1 << bits) - 1, 4), (1 << (bits - 1), 7)]:
        assert fold(text['llvm_ir'], a, b, bits) == expected_return(kind, a, b, bits)
    with llvm.parse_assembly(text['llvm_ir']) as module:
        module.verify()
        assert not list(module.global_variables)
        for fn in module.functions:
            for block in fn.blocks:
                instructions = list(block.instructions)
                assert not any(op.opcode in ('load', 'store', 'inttoptr', 'getelementptr')
                               for op in instructions)
                assert instructions[-1].opcode in ('br', 'ret')
                assert '!karyo.va' in str(instructions[-1])


@pytest.mark.parametrize(PARAMETERS, CASES)
def test_masked_table_matches_independent_reference_for_all_inputs(kind, code, table, machine, bits, mode, count):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    triple = ('aarch64-linux-android' if bits == 64 else
              'thumbv7-linux-androideabi' if mode == 'thumb' else 'armv7-linux-androideabi')
    word = f'i{bits}'
    mask = 5 if kind == 'arm-sparse' else 7 if kind == 'a64-eight' else 3
    if kind == 'arm-sparse':
        tail = f'''%zero = icmp eq {word} %index, 0
  %one = icmp eq {word} %index, 1
  %four = icmp eq {word} %index, 4
  %high = select i1 %four, {word} 44, {word} 55
  %nonzero = select i1 %one, {word} 22, {word} %high
  %result = select i1 %zero, {word} 11, {word} %nonzero'''
    elif kind == 'a64-eight':
        tail = f'''%ordinal = add {word} %index, 1
  %result = mul {word} %ordinal, 11'''
    else:
        tail = f'''%zero = icmp eq {word} %index, 0
  %one = icmp eq {word} %index, 1
  %two = icmp eq {word} %index, 2
  %sum = add {word} %a, %b
  %diff = sub {word} %a, %b
  %xor = xor {word} %a, %b
  %or = or {word} %a, %b
  %high = select i1 %two, {word} %xor, {word} %or
  %nonzero = select i1 %one, {word} %diff, {word} %high
  %result = select i1 %zero, {word} %sum, {word} %nonzero'''
    reference = f'''target triple = "{triple}"
define {word} @reference({word} %a, {word} %b) {{
entry:
  %index = and {word} %a, {mask}
  {tail}
  ret {word} %result
}}
'''
    text = read_elf(masked_image(code, table, machine, bits), va=0x1100, count=count,
                    mode=mode, lift=True)['llvm_ir']
    proof = verify_projection(reference, text)
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
    assert proof['regressions']


@pytest.mark.parametrize(PARAMETERS, CASES)
def test_native_masked_table_cleanup_and_object_output(kind, code, table, machine, bits, mode, count):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = read_elf(masked_image(code, table, machine, bits), va=0x1100, count=count,
                      mode=mode, native=True, decompile=True)
    assert 'return ' in report['pseudocode']
    assert fold(report['llvm_ir'], 5, 4, bits) == expected_return(kind, 5, 4, bits)
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == (2 if bits == 64 else 1)
    assert int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == machine
    assert b'karyo_1100' in obj


@pytest.mark.parametrize(PARAMETERS, CASES)
def test_masked_native_cleanup_requires_static_equivalence(kind, code, table, machine, bits, mode, count):
    pytest.importorskip('z3')
    pytest.importorskip('_karyo_native')
    report = read_elf(masked_image(code, table, machine, bits), va=0x1100, count=count,
                      mode=mode, native=True, smt=True)
    proof = report['smt_equivalence']
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
    assert proof['regressions']
    assert fold(report['llvm_ir'], 5, 4, bits) == expected_return(kind, 5, 4, bits)


@pytest.mark.parametrize(PARAMETERS, CASES)
def test_a_proven_index_does_not_make_writable_table_memory_constant(kind, code, table, machine, bits, mode, count):
    data = masked_image(code, table, machine, bits, flags=7)
    with pytest.raises(ValueError, match='BRANCHIND|read-only global constants'):
        read_elf(data, va=0x1100, count=count, mode=mode, lift=True)


@pytest.mark.parametrize('bad', [0x1111, 0x9000])
def test_the_last_masked_target_is_not_dropped_when_invalid(bad):
    data = bytearray(masked_image())
    data[0xc8:0xd0] = bad.to_bytes(8, 'little')
    with pytest.raises(ValueError, match='BRANCHIND'):
        read_elf(bytes(data), va=0x1100, count=12, lift=True)


def test_a_four_bit_mask_is_not_capped_to_the_available_table():
    code = bytes.fromhex('080c4092') + ABS64[4:]
    with pytest.raises(ValueError, match='BRANCHIND'):
        read_elf(masked_image(code), va=0x1100, count=12, lift=True)


@pytest.mark.parametrize('options,reason', [
    ({}, 'loops'),
    ({'unroll': 2}, 'constant indirect target'),
    ({'unroll': 2, 'path_split': True}, 'visit limit'),
])
def test_a_masked_multi_target_cycle_is_still_rejected(options, reason):
    code = ABS64[:-8] + bytes.fromhex('f6ffff17')
    with pytest.raises(ValueError, match=reason):
        read_elf(masked_image(code), va=0x1100, count=11, lift=True, **options)


@pytest.mark.parametrize('depth', [0, 1])
def test_a_masked_table_does_not_enable_multiple_indirect_call_targets(depth):
    code = ABS64[:12] + bytes.fromhex('00013fd6') + ABS64[16:]
    with pytest.raises(ValueError, match='CALLIND'):
        read_elf(masked_image(code), va=0x1100, count=12, lift=True, inline_depth=depth)


def test_masked_facts_do_not_invent_an_undefined_integer_argument():
    code = bytes.fromhex('48044092') + ABS64[4:]
    with pytest.raises(ValueError, match='unknown input'):
        read_elf(masked_image(code), va=0x1100, count=12, lift=True)


def test_masked_native_smt_cli_gates_llvm_output(tmp_path):
    pytest.importorskip('z3')
    pytest.importorskip('_karyo_native')
    path = tmp_path / 'masked-native.so'
    data = masked_image()
    path.write_bytes(data)
    result = cli(path, '--va', '0x1100', '--count', '12', '--native', '--smt', '--llvm')
    assert result.returncode == 0 and not result.stderr
    assert fold(result.stdout, 2, 4) == 6
    assert path.read_bytes() == data


def test_masked_cli_reads_inputs_without_writes_and_emits_no_partial_errors(tmp_path):
    path = tmp_path / 'masked.so'
    data = masked_image()
    path.write_bytes(data)
    result = cli(path, '--va', '0x1100', '--count', '12', '--llvm')
    assert result.returncode == 0 and not result.stderr
    assert fold(result.stdout, 1, 4) == (1 << 64) - 3
    assert fold(result.stdout, 2, 4) == 6
    assert path.read_bytes() == data
    invalid = bytearray(data)
    invalid[0xc8:0xd0] = (0x9000).to_bytes(8, 'little')
    path.write_bytes(invalid)
    result = cli(path, '--va', '0x1100', '--count', '12', '--llvm')
    assert result.returncode == 2 and not result.stdout
    assert 'BRANCHIND' in result.stderr and 'Traceback' not in result.stderr
    assert path.read_bytes() == invalid
