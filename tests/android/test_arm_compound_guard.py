"""LLVM-cross-assembled compound guards, checked statically without JIT or execution."""

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')

from test_android import apk_fixture, cli
from test_arm_guarded_load import guarded_image
from test_elf import read_elf
from test_projection import fold


# BHI proves carry=true and zero=false. BLS fallthrough proves the same facts.
# ADC turns carry into 1, so the handler loads 7 at 0x10af + 1. Matching the
# next pair of arguments exits on the second entry visit, returning that 7.
A64_AND_LOAD = bytes.fromhex('1f0001eb 48000054 c0035fd6 e9031f9a ea1582d2 4901098b 200140f9 e10300aa f8ffff17')
A64_OR_LOAD = bytes.fromhex('1f0001eb e9000054 e9031f9a ea1582d2 4901098b 200140f9 e10300aa f9ffff17 c0035fd6')
ARM_AND_LOAD = bytes.fromhex('010050e1 0000008a 1eff2fe1 0020a0e3 0220a2e0 af3001e3 022083e0 000092e5 0010a0e1 f5ffffea')
ARM_OR_LOAD = bytes.fromhex('010050e1 0600009a 0020a0e3 0220a2e0 af3001e3 022083e0 000092e5 0010a0e1 f6ffffea 1eff2fe1')
THUMB_AND_LOAD = bytes.fromhex('8842 00d8 7047 4ff00002 42eb0202 41f2af03 03eb0202 1068 0146 f1e7')
THUMB_OR_LOAD = bytes.fromhex('8842 0ad9 4ff00002 42eb0202 41f2af03 03eb0202 1068 0146 f2e7 7047')
CASES = [
    pytest.param(A64_AND_LOAD, 183, 64, None, 9, id='aarch64-and-true'),
    pytest.param(A64_OR_LOAD, 183, 64, None, 9, id='aarch64-or-false'),
    pytest.param(ARM_AND_LOAD, 40, 32, 'arm', 10, id='arm-and-true'),
    pytest.param(ARM_OR_LOAD, 40, 32, 'arm', 10, id='arm-or-false'),
    pytest.param(THUMB_AND_LOAD, 40, 32, 'thumb', 10, id='thumb-and-true'),
    pytest.param(THUMB_OR_LOAD, 40, 32, 'thumb', 10, id='thumb-or-false'),
]


def lift_compound(code, machine, bits, mode, count, **options):
    options.setdefault('unroll', 2)
    options.setdefault('path_split', True)
    return read_elf(guarded_image(code, machine, bits), va=0x1100, mode=mode,
                    count=count, lift=True, **options)


def reference(bits, mode):
    word = f'i{bits}'
    triple = ('aarch64-linux-android' if bits == 64 else
              'thumbv7-linux-androideabi' if mode == 'thumb' else 'armv7-linux-androideabi')
    return f'''target triple = "{triple}"
define {word} @reference({word} %a, {word} %b) {{
entry:
  %higher = icmp ugt {word} %a, %b
  %result = select i1 %higher, {word} 7, {word} %a
  ret {word} %result
}}
'''


@pytest.mark.parametrize('code,machine,bits,mode,count', CASES)
def test_compound_guard_makes_carry_address_constant(code, machine, bits, mode, count):
    text = lift_compound(code, machine, bits, mode, count)['llvm_ir']
    mask = (1 << bits) - 1
    values = (0, 1, 2, 7, 8, (1 << (bits - 1)) - 1, 1 << (bits - 1), mask)
    for a in values:
        for b in values:
            assert fold(text, a, b, bits) == (7 if a > b else a)
    with llvm.parse_assembly(text) as module:
        module.verify()
        assert any(op.opcode == 'br' and len(list(op.operands)) == 3
                   for fn in module.functions for block in fn.blocks for op in block.instructions)
        for fn in module.functions:
            for block in fn.blocks:
                operations = list(block.instructions)
                assert not any(op.opcode in ('load', 'store', 'inttoptr', 'call') for op in operations)
                assert '!karyo.va' in str(operations[-1])


@pytest.mark.parametrize('code,machine,bits,mode,count', CASES)
def test_compound_guard_matches_independent_reference(code, machine, bits, mode, count):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    text = lift_compound(code, machine, bits, mode, count)['llvm_ir']
    proof = verify_projection(reference(bits, mode), text)
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
    assert proof['regressions']


@pytest.mark.parametrize('code,machine,bits,mode,count', CASES)
def test_compound_guard_native_pseudocode_and_elf_object(code, machine, bits, mode, count):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = lift_compound(code, machine, bits, mode, count, native=True, decompile=True)
    assert 'return ' in report['pseudocode']
    assert fold(report['llvm_ir'], 9, 1, bits) == 7
    assert fold(report['llvm_ir'], 1, 9, bits) == 1
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == (2 if bits == 64 else 1)
    assert int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == machine
    assert b'karyo_1100' in obj


@pytest.mark.parametrize('code,machine,bits,mode,count', CASES)
def test_compound_guard_native_cleanup_retains_equivalence(code, machine, bits, mode, count):
    pytest.importorskip('z3')
    pytest.importorskip('_karyo_native')
    from karyo_android import verify_projection

    report = lift_compound(code, machine, bits, mode, count, native=True, smt=True)
    assert report['smt_equivalence']['status'] == 'equivalent'
    assert report['smt']['status'] == 'sat'
    assert verify_projection(reference(bits, mode), report['llvm_ir'])['status'] == 'equivalent'


@pytest.mark.parametrize('code,machine,bits,mode,count', CASES)
def test_compound_guard_keeps_opt_in_and_visit_limits(code, machine, bits, mode, count):
    with pytest.raises(ValueError, match='loops'):
        lift_compound(code, machine, bits, mode, count, unroll=0, path_split=False)
    with pytest.raises(ValueError, match='constant branch condition'):
        lift_compound(code, machine, bits, mode, count, path_split=False)
    with pytest.raises(ValueError, match='visit limit'):
        lift_compound(code, machine, bits, mode, count, unroll=1)


@pytest.mark.parametrize('code,machine,bits,mode,count', CASES)
def test_compound_guard_apk_member_uses_the_same_projection(tmp_path, code, machine, bits, mode, count):
    from karyo_android import analyze

    abi = 'arm64-v8a' if bits == 64 else 'armeabi-v7a'
    member = f'lib/{abi}/libcompound.so'
    path = apk_fixture(tmp_path, [(member, guarded_image(code, machine, bits))])
    before = path.read_bytes()
    report = analyze(path, member=member, va=0x1100, mode=mode, count=count,
                     unroll=2, path_split=True)
    lib, = report['libraries']
    assert report['kind'] == 'apk' and lib['source'] == member and lib['abi'] == abi
    assert lib['llvm_ir'] == lift_compound(code, machine, bits, mode, count)['llvm_ir']
    assert fold(lib['llvm_ir'], 9, 1, bits) == 7
    assert fold(lib['llvm_ir'], 1, 9, bits) == 1
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('code,machine,bits,mode,count', CASES)
def test_compound_guard_cli_is_atomic_on_failure(tmp_path, code, machine, bits, mode, count):
    original = guarded_image(code, machine, bits)
    path = tmp_path / 'compound.so'
    path.write_bytes(original)
    options = ('--mode', mode) if mode else ()
    common = ('--va', '0x1100', '--count', str(count), '--path-split', '--llvm', *options)
    result = cli(path, '--unroll', '2', *common)
    assert result.returncode == 0 and not result.stderr
    assert fold(result.stdout, 9, 1, bits) == 7
    assert fold(result.stdout, 1, 9, bits) == 1
    failed = cli(path, '--unroll', '1', *common)
    assert failed.returncode == 2 and not failed.stdout
    assert 'visit limit' in failed.stderr and 'Traceback' not in failed.stderr
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
