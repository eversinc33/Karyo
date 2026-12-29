"""Real ARM zero-test edges enable constant memory reads without target execution."""

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')

from test_elf import image, read_elf
from test_projection import fold


# LLVM 19 cross-assembled code. The zero edge loads 7 from 0x10b0 + arg0,
# then returns through the nonzero edge on its second visit.
A64_EQ_LOAD = bytes.fromhex('600000b4 0000018b c0035fd6 091682d2 2901008b 200140f9 faffff17')
A64_NE_LOAD = bytes.fromhex('a00000b5 091682d2 2901008b 200140f9 fcffff17 0000018b c0035fd6')
THUMB_EQ_LOAD = bytes.fromhex('08b1 0844 7047 41f2b002 0244 1068 f7e7')
THUMB_NE_LOAD = bytes.fromhex('20b9 41f2b002 0244 1068 f9e7 0844 7047')
CASES = [
    pytest.param(A64_EQ_LOAD, 183, 64, None, id='aarch64-eq-taken'),
    pytest.param(A64_NE_LOAD, 183, 64, None, id='aarch64-ne-fallthrough'),
    pytest.param(THUMB_EQ_LOAD, 40, 32, 'thumb', id='thumb-eq-taken'),
    pytest.param(THUMB_NE_LOAD, 40, 32, 'thumb', id='thumb-ne-fallthrough'),
]


def guarded_image(code, machine, bits, *, loaded=7):
    data = bytearray(image(machine, bits, code))
    data[0xb0:0xb8] = loaded.to_bytes(8, 'little')
    return bytes(data)


def lift_guarded(code, machine, bits, mode, **options):
    options.setdefault('unroll', 2)
    options.setdefault('path_split', True)
    return read_elf(guarded_image(code, machine, bits), va=0x1100, mode=mode,
                    count=7, lift=True, **options)


@pytest.mark.parametrize('code,machine,bits,mode', CASES)
def test_guarded_read_becomes_constant_only_on_the_zero_edge(code, machine, bits, mode):
    text = lift_guarded(code, machine, bits, mode)['llvm_ir']
    mask = (1 << bits) - 1
    for a in (0, 1, 2, 7, 8, 1 << (bits - 1), mask):
        for b in (0, 11, mask):
            expected = ((7 if a == 0 else a) + b) & mask
            assert fold(text, a, b, bits) == expected
    with llvm.parse_assembly(text) as module:
        module.verify()
        for fn in module.functions:
            for block in fn.blocks:
                operations = list(block.instructions)
                assert not any(op.opcode in ('load', 'store', 'inttoptr') for op in operations)
                assert '!karyo.va' in str(operations[-1])


@pytest.mark.parametrize('code,machine,bits,mode', CASES)
def test_guarded_read_matches_a_handwritten_reference_for_all_inputs(code, machine, bits, mode):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    word = f'i{bits}'
    triple = 'aarch64-linux-android' if bits == 64 else 'thumbv7-linux-androideabi'
    reference = f'''target triple = "{triple}"
define {word} @reference({word} %a, {word} %b) {{
entry:
  %zero = icmp eq {word} %a, 0
  %base = select i1 %zero, {word} 7, {word} %a
  %result = add {word} %base, %b
  ret {word} %result
}}
'''
    proof = verify_projection(reference, lift_guarded(code, machine, bits, mode)['llvm_ir'])
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
    assert proof['regressions']


@pytest.mark.parametrize('code,machine,bits,mode', CASES)
def test_guarded_read_native_cleanup_pseudocode_and_object(code, machine, bits, mode):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = lift_guarded(code, machine, bits, mode, native=True, decompile=True)
    assert 'return ' in report['pseudocode']
    assert fold(report['llvm_ir'], 0, 11, bits) == 18
    assert fold(report['llvm_ir'], 2, 11, bits) == 13
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == (2 if bits == 64 else 1)
    assert int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == machine
    assert b'karyo_1100' in obj


@pytest.mark.parametrize('code,machine,bits,mode', CASES)
def test_guarded_read_native_cleanup_keeps_static_equivalence(code, machine, bits, mode):
    pytest.importorskip('z3')
    pytest.importorskip('_karyo_native')
    report = lift_guarded(code, machine, bits, mode, native=True, smt=True)
    assert report['smt_equivalence']['status'] == 'equivalent'
    assert report['smt']['status'] == 'sat'


@pytest.mark.parametrize('code,machine,bits,mode', CASES)
def test_guarded_read_does_not_disable_cycle_and_bound_guards(code, machine, bits, mode):
    with pytest.raises(ValueError, match='loops'):
        lift_guarded(code, machine, bits, mode, unroll=0, path_split=False)
    with pytest.raises(ValueError, match='constant branch condition'):
        lift_guarded(code, machine, bits, mode, path_split=False)
    with pytest.raises(ValueError, match='visit limit'):
        lift_guarded(code, machine, bits, mode, unroll=1)
    with pytest.raises(ValueError, match='visit limit'):
        read_elf(guarded_image(code, machine, bits, loaded=0), va=0x1100, mode=mode,
                 count=7, unroll=2, path_split=True)


@pytest.mark.parametrize('code,machine,bits,mode', [CASES[0], CASES[3]])
def test_guarded_read_cli_preserves_input_and_emits_no_partial_ir(tmp_path, code, machine, bits, mode):
    from test_android import cli

    original = guarded_image(code, machine, bits)
    path = tmp_path / 'guarded.so'
    path.write_bytes(original)
    options = ('--mode', mode) if mode else ()
    result = cli(path, '--va', '0x1100', '--count', '7', '--unroll', '2', '--path-split',
                 '--llvm', *options)
    assert result.returncode == 0 and not result.stderr
    assert fold(result.stdout, 0, 11, bits) == 18
    assert fold(result.stdout, 2, 11, bits) == 13
    failed = cli(path, '--va', '0x1100', '--count', '7', '--unroll', '1', '--path-split',
                 '--llvm', *options)
    assert failed.returncode == 2 and not failed.stdout
    assert 'visit limit' in failed.stderr and 'Traceback' not in failed.stderr
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
