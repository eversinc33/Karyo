"""Real ARM target-set projections. Only static LLVM folding and SMT are used."""

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')

from test_android import cli
from test_arm_indirect import MULTI
from test_elf import image, read_elf
from test_projection import fold


# LLVM 19 cross-assembled .text. THREE joins both a dispatch edge and a direct
# predecessor at target1, requiring the actual emitted edge's PHI predecessor.
THREE = bytes.fromhex('c00000b4 1f0400f1 e0000054 a8010010 820280d2 06000014 '
                      'c8000010 420080d2 03000014 a8000010 420180d2 00011fd6 '
                      '4200018b 01000014 4000018b c0035fd6 400001cb c0035fd6')
CSEL = bytes.fromhex('1f0000f1 88000010 a9000010 0811899a 00011fd6 '
                     '0000018b c0035fd6 000001cb c0035fd6')
THUMB = bytes.fromhex('10b1 0ff20c02 01e0 0ff20802 9746 00bf 4018 7047 401a 7047')
CYCLE = bytes.fromhex('600000b4 88000010 02000014 88000010 00011fd6 '
                      '000400d1 feffff17 c0035fd6')
CALL_SET = bytes.fromhex('fd7bbfa9 600000b4 c8000010 02000014 c8000010 00013fd6 '
                         'fd7bc1a8 c0035fd6 0000018b c0035fd6 000001cb c0035fd6')


@pytest.mark.parametrize('code,machine,bits,mode,examples', [
    (MULTI, 183, 64, None, [(0, 4, 0), (3, 4, 4), (7, 0, 0)]),
    (THREE, 183, 64, None, [(0, 4, 10), (1, 4, 14), (3, 4, 16), (2, 30, (1 << 64) - 10)]),
    (CSEL, 183, 64, None, [(0, 4, (1 << 64) - 4), (1, 4, 5), (3, 4, 7)]),
    (THUMB, 40, 32, 'thumb', [(0, 4, (1 << 32) - 4), (1, 4, 5), (3, 4, 7)]),
])
def test_static_dispatch_keeps_each_target_and_its_real_phi_predecessor(code, machine, bits, mode, examples):
    report = read_elf(image(machine, bits, code), va=0x1100, count=64, mode=mode, lift=True,
                      decompile=True)
    text = report['llvm_ir']
    assert 'return ' in report['pseudocode']
    with llvm.parse_assembly(text) as module:
        module.verify()
        fn, = module.functions
        for block in fn.blocks:
            terminator = list(block.instructions)[-1]
            assert terminator.opcode in ('br', 'ret')
            assert '!karyo.va' in str(terminator)
    for a, b, expected in examples:
        assert fold(text, a, b, bits) == expected


@pytest.mark.parametrize('code,machine,bits,mode', [
    (MULTI, 183, 64, None), (THREE, 183, 64, None), (CSEL, 183, 64, None), (THUMB, 40, 32, 'thumb'),
])
def test_target_dispatch_is_statically_equivalent_to_a_handwritten_reference(code, machine, bits, mode):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    word = f'i{bits}'
    if code == MULTI:
        body = f'''%zero = icmp eq {word} %a, 0
  %result = select i1 %zero, {word} 0, {word} %b'''
    elif code == THREE:
        body = f'''%zero = icmp eq {word} %a, 0
  %one = icmp eq {word} %a, 1
  %twice = add {word} %b, %b
  %z = add {word} %twice, 2
  %o = add {word} %b, 10
  %other = sub {word} 20, %b
  %nonzero = select i1 %one, {word} %o, {word} %other
  %result = select i1 %zero, {word} %z, {word} %nonzero'''
    else:
        body = f'''%zero = icmp eq {word} %a, 0
  %sum = add {word} %a, %b
  %diff = sub {word} %a, %b
  %result = select i1 %zero, {word} %diff, {word} %sum'''
    triple = 'thumbv7-linux-androideabi' if mode == 'thumb' else 'aarch64-linux-android'
    reference = f'''target triple = "{triple}"
define {word} @reference({word} %a, {word} %b) {{
entry:
  {body}
  ret {word} %result
}}
'''
    text = read_elf(image(machine, bits, code), va=0x1100, count=64, mode=mode, lift=True)['llvm_ir']
    proof = verify_projection(reference, text)
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None
    assert proof['regressions']


@pytest.mark.parametrize('code', [MULTI, THREE, CSEL])
def test_native_cleanup_and_pseudocode_accept_explicit_dispatch(code):
    pytest.importorskip('_karyo_native')
    report = read_elf(image(183, 64, code), va=0x1100, count=64, native=True, decompile=True)
    assert report['native']['triple'] == 'aarch64-linux-android'
    assert report['native']['before']['block_count'] > 1
    assert 'return ' in report['pseudocode']
    expected = 16 if code == THREE else 7 if code == CSEL else 4
    assert fold(report['llvm_ir'], 3, 4) == expected


def test_native_dispatch_cleanup_retains_the_static_equivalence_gate():
    pytest.importorskip('_karyo_native')
    pytest.importorskip('z3')
    report = read_elf(image(183, 64, THREE), va=0x1100, count=64,
                      native=True, smt=True, decompile=True)
    assert report['smt_equivalence']['status'] == 'equivalent'
    assert report['smt']['status'] == 'sat'
    assert fold(report['llvm_ir'], 1, 4) == 14


@pytest.mark.parametrize('code,machine,bits,mode', [(THREE, 183, 64, None), (THUMB, 40, 32, 'thumb')])
def test_dispatch_projection_emits_only_a_relocatable_elf_object(code, machine, bits, mode):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    text = read_elf(image(machine, bits, code), va=0x1100, count=64, mode=mode, lift=True)['llvm_ir']
    obj = emit_android_object(text)
    assert obj[:4] == b'\x7fELF' and obj[4] == (2 if bits == 64 else 1)
    assert int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == machine
    assert b'karyo_1100' in obj


@pytest.mark.parametrize('options', [{'unroll': 4}, {'unroll': 4, 'path_split': True}])
def test_cyclic_multi_target_dispatch_fails_instead_of_being_used_as_a_conditional(options):
    with pytest.raises(ValueError, match='visit limit' if options.get('path_split') else 'constant branch'):
        read_elf(image(183, 64, CYCLE), va=0x1100, count=64, lift=True, **options)


@pytest.mark.parametrize('depth', [0, 1])
def test_multi_target_calls_are_not_silently_inlined(depth):
    with pytest.raises(ValueError, match='CALLIND'):
        read_elf(image(183, 64, CALL_SET), va=0x1100, count=64, lift=True, inline_depth=depth)


def test_dispatch_blocks_count_toward_the_emitted_block_budget(monkeypatch):
    from karyo_android import arm_lift
    from karyo_android.arm_cfg import Graph

    data = image(183, 64, THREE)
    listing = read_elf(data, va=0x1100, count=64)['instructions']
    graph = Graph(data, 'arm64-v8a', listing)
    monkeypatch.setattr(arm_lift, 'MAX_BLOCKS', len(graph.order))
    with pytest.raises(ValueError, match='dispatch block budget exceeded'):
        read_elf(data, va=0x1100, count=64, lift=True)


def test_cli_multitarget_input_is_unchanged_and_failure_has_no_partial_ir(tmp_path):
    path = tmp_path / 'dispatch.so'
    original = image(183, 64, MULTI)
    path.write_bytes(original)
    result = cli(path, '--va', '0x1100', '--llvm')
    assert result.returncode == 0 and not result.stderr
    assert fold(result.stdout, 0, 4) == 0 and fold(result.stdout, 3, 4) == 4
    assert path.read_bytes() == original
    bad = bytearray(MULTI)
    bad[12:16] = bytes.fromhex('08010010')
    original = image(183, 64, bytes(bad))
    path.write_bytes(original)
    result = cli(path, '--va', '0x1100', '--llvm')
    assert result.returncode == 2 and not result.stdout
    assert 'BRANCHIND' in result.stderr and 'Traceback' not in result.stderr
    assert path.read_bytes() == original
