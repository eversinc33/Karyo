"""Bounded read-only table projections, checked statically without target execution."""

import struct

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')

from test_android import cli
from test_elf import image, read_elf
from test_projection import fold


# LLVM 19 cross-assembled .text, with table bytes at file offset 0xe0 (VA 0x10e0).
# The table is outside the selected instruction listing. Relative entries are
# signed 32-bit offsets from VA 0x1128, including the negative offset -8.
THREE = bytes.fromhex('a00000b4 1f0400f1 a0000054 081e82d2 04000014 081c82d2 '
                      '02000014 081d82d2 080140f9 00011fd6 0000018b c0035fd6 '
                      '000001cb c0035fd6 000001ca c0035fd6')
RELATIVE = bytes.fromhex('081c82d2 891c82d2 1f0000f1 0811899a 080180b9 a9000010 '
                         '2801088b 00011fd6 0000018b c0035fd6 000001cb c0035fd6')
ARM_INTERWORK = bytes.fromhex('000050e3 0100000a e02001e3 000000ea e42001e3 002092e5 '
                              '02f0a0e1 010080e0 1eff2fe1 010040e0 1eff2fe1')
ARM = bytes.fromhex('000050e3 0100000a e02001e3 000000ea e42001e3 000092e5 1eff2fe1')
THUMB = bytes.fromhex('10b1 41f2e002 01e0 41f2e402 1268 9746 4018 7047 401a 7047')
THREE_TABLE = '281100000000000030110000000000003811000000000000'
CASES = [
    pytest.param(THREE, THREE_TABLE, 183, 64, None, 16,
                 id='aarch64-three'),
    pytest.param(RELATIVE, 'f8ffffff00000000', 183, 64, None, 12, id='aarch64-relative'),
    pytest.param(ARM, '0b00000016000000', 40, 32, 'arm', 7, id='arm-values'),
    pytest.param(THUMB, '1011000014110000', 40, 32, 'thumb', 10, id='thumb-pair'),
]


def table_image(code, table, machine, bits, flags=5):
    data = bytearray(image(machine, bits, code, flags=flags))
    raw = bytes.fromhex(table)
    data[0xe0:0xe0 + len(raw)] = raw
    return bytes(data)


@pytest.mark.parametrize('code,table,machine,bits,mode,count', CASES)
def test_table_load_preserves_actual_address_selection(code, table, machine, bits, mode, count):
    data = table_image(code, table, machine, bits)
    report = read_elf(data, va=0x1100, count=count, mode=mode, lift=True, decompile=True)
    assert 'return ' in report['pseudocode']
    examples = [(0, 4, 4), (1, 4, (1 << bits) - 3), (3, 4, 7)] if code == THREE else [
        (0, 4, (1 << bits) - 4), (1, 4, 5), (3, 4, 7),
    ]
    if code == ARM:
        examples = [(0, 4, 22), (1, 4, 11), (3, 4, 11)]
    for a, b, expected in examples:
        assert fold(report['llvm_ir'], a, b, bits) == expected
    with llvm.parse_assembly(report['llvm_ir']) as module:
        module.verify()
        assert not list(module.global_variables)
        for fn in module.functions:
            for block in fn.blocks:
                instructions = list(block.instructions)
                assert not any(op.opcode in ('load', 'store', 'inttoptr', 'getelementptr') for op in instructions)
                assert instructions[-1].opcode in ('br', 'ret')
                assert '!karyo.va' in str(instructions[-1])


@pytest.mark.parametrize('code,table,machine,bits,mode,count', CASES)
def test_table_dispatch_matches_a_handwritten_reference_for_all_inputs(code, table, machine, bits, mode, count):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    triple = ('aarch64-linux-android' if bits == 64 else
              'thumbv7-linux-androideabi' if mode == 'thumb' else 'armv7-linux-androideabi')
    word = f'i{bits}'
    tail = f'''%one = icmp eq {word} %a, 1
  %xor = xor {word} %a, %b
  %nonzero = select i1 %one, {word} %diff, {word} %xor
  %result = select i1 %zero, {word} %sum, {word} %nonzero''' if code == THREE else (
        f'%result = select i1 %zero, {word} %diff, {word} %sum')
    if code == ARM:
        tail = f'%result = select i1 %zero, {word} 22, {word} 11'
    reference = f'''target triple = "{triple}"
define {word} @reference({word} %a, {word} %b) {{
entry:
  %zero = icmp eq {word} %a, 0
  %sum = add {word} %a, %b
  %diff = sub {word} %a, %b
  {tail}
  ret {word} %result
}}
'''
    text = read_elf(table_image(code, table, machine, bits), va=0x1100, count=count,
                    mode=mode, lift=True)['llvm_ir']
    proof = verify_projection(reference, text)
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
    assert proof['regressions']


@pytest.mark.parametrize('code,table,machine,bits,mode,count', CASES)
def test_native_table_cleanup_and_object_emission(code, table, machine, bits, mode, count):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = read_elf(table_image(code, table, machine, bits), va=0x1100, count=count, mode=mode,
                      native=True, decompile=True)
    assert 'return ' in report['pseudocode']
    assert fold(report['llvm_ir'], 3, 4, bits) == (11 if code == ARM else 7)
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == (2 if bits == 64 else 1)
    assert int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == machine
    assert b'karyo_1100' in obj


@pytest.mark.parametrize('bad', [0x1129, 0x9000])
def test_a_single_invalid_table_target_invalidates_the_whole_dispatch(bad):
    data = bytearray(table_image(THREE, THREE_TABLE, 183, 64))
    data[0xe8:0xf0] = bad.to_bytes(8, 'little')
    with pytest.raises(ValueError, match='BRANCHIND'):
        read_elf(bytes(data), va=0x1100, count=16, lift=True)


@pytest.mark.parametrize('code,table,machine,bits,mode,count', CASES)
def test_writable_initial_values_do_not_supply_jump_table_targets(code, table, machine, bits, mode, count):
    data = table_image(code, table, machine, bits, flags=7)
    with pytest.raises(ValueError, match='BRANCHIND|read-only global constants'):
        read_elf(data, va=0x1100, count=count, mode=mode, lift=True)


@pytest.mark.parametrize('depth', [0, 1])
def test_table_with_multiple_call_targets_is_still_rejected(depth):
    data = bytearray(table_image(THREE, THREE_TABLE, 183, 64))
    data[256 + 36:256 + 40] = bytes.fromhex('00013fd6')
    with pytest.raises(ValueError, match='CALLIND'):
        read_elf(bytes(data), va=0x1100, count=16, lift=True, inline_depth=depth)


def test_cli_table_projection_is_read_only_and_errors_emit_no_partial_ir(tmp_path):
    path = tmp_path / 'table.so'
    original = table_image(THREE, THREE_TABLE, 183, 64)
    path.write_bytes(original)
    result = cli(path, '--va', '0x1100', '--count', '16', '--llvm')
    assert result.returncode == 0 and not result.stderr
    assert fold(result.stdout, 0, 4) == 4 and fold(result.stdout, 1, 4) == (1 << 64) - 3
    assert path.read_bytes() == original
    bad = bytearray(original)
    bad[0xe8:0xf0] = (0x9000).to_bytes(8, 'little')
    path.write_bytes(bad)
    result = cli(path, '--va', '0x1100', '--count', '16', '--llvm')
    assert result.returncode == 2 and not result.stdout
    assert 'BRANCHIND' in result.stderr and 'Traceback' not in result.stderr
    assert path.read_bytes() == bad


def test_arm_table_targets_require_proven_same_isa():
    data = table_image(ARM_INTERWORK, '1c11000024110000', 40, 32)
    text = read_elf(data, va=0x1100, count=11, mode='arm', lift=True)['llvm_ir']
    for a, b, expected in [(0, 4, 0xfffffffc), (1, 4, 5), (3, 4, 7)]:
        assert fold(text, a, b, 32) == expected
    # Both entries normalize to listed boundaries, but one changes ISA.
    changed_mode = table_image(ARM_INTERWORK, '1d11000024110000', 40, 32)
    with pytest.raises(ValueError, match='BRANCHIND'):
        read_elf(changed_mode, va=0x1100, count=11, mode='arm', lift=True)


@pytest.mark.parametrize('code,table,machine,bits,mode,count', CASES)
def test_native_table_cleanup_retains_the_static_equivalence_gate(code, table, machine, bits, mode, count):
    pytest.importorskip('_karyo_native')
    pytest.importorskip('z3')
    report = read_elf(table_image(code, table, machine, bits), va=0x1100, count=count,
                      mode=mode, native=True, smt=True)
    assert report['smt_equivalence']['status'] == 'equivalent'
    assert report['smt']['status'] == 'sat'


def test_elf_relocation_on_one_table_entry_prevents_initial_value_target_recovery():
    data = bytearray(table_image(THREE, THREE_TABLE, 183, 64)).ljust(0x318, b'\0')
    # Null and RELA section headers, followed by one AArch64 RELATIVE relocation.
    struct.pack_into('<Q', data, 40, 0x200)
    struct.pack_into('<HHH', data, 58, 64, 2, 0)
    struct.pack_into('<IIQQQQIIQQ', data, 0x240, 0, 4, 0, 0, 0x300, 24, 0, 0, 8, 24)
    struct.pack_into('<QQq', data, 0x300, 0x10e8, 1027, 0)
    indexed = read_elf(bytes(data), va=0x1100, count=16)
    relocation, = indexed['relocations']
    assert (relocation['va'], relocation['type'], relocation['symbol']) == (0x10e8, 1027, 0)
    assert len(indexed['instructions']) == 16
    with pytest.raises(ValueError, match='BRANCHIND'):
        read_elf(bytes(data), va=0x1100, count=16, lift=True)


@pytest.mark.parametrize('flags', [4, 6])
def test_elf_mapping_overlap_at_a_table_byte_is_not_ignored(flags):
    data = bytearray(table_image(THREE, THREE_TABLE, 183, 64))
    struct.pack_into('<H', data, 56, 2)
    # A second segment aliases only the last byte of the first eight-byte entry.
    struct.pack_into('<II6Q', data, 120, 1, flags, 0xe7, 0x10e7, 0, 1, 1, 1)
    indexed = read_elf(bytes(data), va=0x1100, count=16)
    assert len(indexed['segments']) == 2 and len(indexed['instructions']) == 16
    with pytest.raises(ValueError, match='BRANCHIND'):
        read_elf(bytes(data), va=0x1100, count=16, lift=True)
