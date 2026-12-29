"""Static indirect control-flow regressions. Never execute the target fixture."""

import pytest

pytest.importorskip('pypcode')
pytest.importorskip('llvmlite.binding')

from test_elf import image, read_elf
from test_projection import fold


# LLVM 19 static assembly fixtures: ADR paths meet before BR, and a local BLR
# target survives a direct branch. The target fixture bytes are never executed.
JOIN = bytes.fromhex('600000b4 88000010 02000014 48000010 00011fd6 e00301aa c0035fd6')
CALL = bytes.fromhex('fd7bbfa9 a8000010 01000014 00013fd6 fd7bc1a8 c0035fd6 0000018b c0035fd6')
CHAIN = bytes.fromhex('68000010 69000010 00011fd6 20011fd6 0000018b c0035fd6')
THUMB = bytes.fromhex('0ff20402 ffe7 9746 0844 7047')
MULTI = bytes.fromhex('600000b4 88000010 02000014 88000010 00011fd6 '
                      'e00301aa c0035fd6 c0035fd6')


def test_two_target_join_uses_the_actual_target_value():
    report = read_elf(image(183, 64, MULTI), va=0x1100, lift=True)
    for a, b in [(0, 4), (3, 4), (7, 0), ((1 << 64) - 1, 31)]:
        assert fold(report['llvm_ir'], a, b) == (b if a else 0)


def test_indirect_target_requires_definition_on_every_incoming_path():
    # cbz x0,br_site; adrp x8,page; add x8,x8,#0x110; br x8; mov x0,x1; ret
    code = bytes.fromhex('600000b4 08000090 08410491 00011fd6 e00301aa c0035fd6')
    with pytest.raises(ValueError, match='BRANCHIND|indirect target'):
        read_elf(image(183, 64, code), va=0x1100, lift=True)


def test_indirect_constant_survives_a_direct_basic_block_edge():
    # adrp x8,page; add x8,x8,#0x110; b br_site; br x8; mov x0,x1; ret
    code = bytes.fromhex('08000090 08410491 01000014 00011fd6 e00301aa c0035fd6')
    report = read_elf(image(183, 64, code), va=0x1100, lift=True)
    assert fold(report['llvm_ir'], 3, 4) == 4


@pytest.mark.parametrize('machine,bits,mode,code,options,expected', [
    (183, 64, None, JOIN, {}, 4),
    (183, 64, None, CALL, {'inline_depth': 1}, 7),
    (183, 64, None, CHAIN, {}, 7),
    (40, 32, 'thumb', THUMB, {}, 7),
])
def test_static_cross_block_singleton_targets(machine, bits, mode, code, options, expected):
    report = read_elf(image(machine, bits, code), va=0x1100, mode=mode, lift=True,
                      decompile=True, **options)
    assert fold(report['llvm_ir'], 3, 4, bits) == expected
    assert fold(report['llvm_ir'], 0, 4, bits) == 4
    assert 'return ' in report['pseudocode']


@pytest.mark.parametrize('code,options', [
    # One alternative lies outside the listing. Never discard it and use the local one.
    (bytes.fromhex('600000b4 88000010 02000014 08010010 00011fd6 '
                   'e00301aa c0035fd6 c0035fd6'), {}),
    # The only address definition is bypassed by the entry branch.
    (bytes.fromhex('02000014 48000010 00011fd6 e00301aa c0035fd6'), {}),
    # A symbolic write after the direct edge destroys the address constant.
    (bytes.fromhex('08000090 08510491 01000014 e80300aa 00011fd6 e00301aa c0035fd6'), {}),
    # Knowing an indirect call target does not enable implicit inlining.
    (CALL, {}),
])
def test_static_indirect_fail_closed(code, options):
    machine, bits = (40, 32) if options.get('mode') == 'arm' else (183, 64)
    with pytest.raises(ValueError, match='BRANCHIND|CALLIND|processor-specific'):
        read_elf(image(machine, bits, code), va=0x1100, lift=True, **options)


def test_arm_indirect_target_requires_proven_same_isa():
    # The original even ADR target keeps ARM mode; an odd target requests Thumb.
    code = bytes.fromhex('04208fe2 ffffffea 02f0a0e1 010080e0 1eff2fe1')
    text = read_elf(image(40, 32, code), va=0x1100, mode='arm', lift=True)['llvm_ir']
    assert fold(text, 3, 4, 32) == 7
    assert fold(text, 0, 4, 32) == 4
    changed_mode = b'\x05' + code[1:]
    with pytest.raises(ValueError, match='BRANCHIND|processor-specific'):
        read_elf(image(40, 32, changed_mode), va=0x1100, mode='arm', lift=True)


def test_cross_block_indirect_cli_and_no_partial_output(tmp_path):
    from test_android import cli

    path = tmp_path / 'indirect.so'
    path.write_bytes(image(183, 64, JOIN))
    before = path.read_bytes()
    ok = cli(path, '--va', '0x1100', '--decompile')
    assert ok.returncode == 0 and 'return ' in ok.stdout and not ok.stderr
    assert path.read_bytes() == before
    bad = bytes.fromhex('600000b4 08000090 08410491 00011fd6 e00301aa c0035fd6')
    path.write_bytes(image(183, 64, bad))
    err = cli(path, '--va', '0x1100', '--llvm')
    assert err.returncode == 2 and not err.stdout
    assert 'BRANCHIND' in err.stderr and 'Traceback' not in err.stderr


@pytest.mark.parametrize('code,options,result', [(JOIN, {}, '%x1'),
                                               (CALL, {'inline_depth': 1}, '%sum')])
def test_indirect_projection_matches_a_static_reference(code, options, result):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    reference = f'''target triple = "aarch64-linux-android"
define i64 @reference(i64 %x0, i64 %x1) {{
entry:
  %sum = add i64 %x0, %x1
  ret i64 {result}
}}
'''
    text = read_elf(image(183, 64, code), va=0x1100, lift=True, **options)['llvm_ir']
    proof = verify_projection(reference, text)
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
