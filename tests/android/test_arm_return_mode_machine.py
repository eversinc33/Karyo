"""Matched local-return acceptance matrix, analyzed statically, never executed.

The P-Code cases reuse the repository's synthetic varnodes and operation builder.
Machine fixtures below are supplied by a separate LLVM 19 cross-assembly step.
"""

import pytest

from karyo_android.arm_constants import analyze_constants
from test_arm_constants import UNKNOWN, op, program, var
from test_elf import image, read_elf
from test_projection import fold


# LLVM 19 cross-assembled, relocation-free fixtures at VA 0x1100. Provenance:
# .tmp/android-acceptance-20261229-2240/return-matrix-fixtures/manifest.json.
# Each caller saves {r4,lr}, calls helper, then BX r2. The handler copies
# r1 to r0 and restores {r4,pc}. Helpers create the handler target in r2,
# setting bit 0 only for Thumb, before BX lr. CALLIND uses MOVW r3; BLX r3.
# Nested helpers additionally PUSH {r4,lr}; BL leaf; POP {r4,lr}; BX lr.
# The leaf creates r2. These are positive contracts, not expected failures.
NESTED_CASES = [
    pytest.param(bytes.fromhex('10402de9020000eb12ff2fe10100a0e11080bde810402de9010000eb1040bde81eff2fe10c2101e31eff2fe1'), 'arm', 11, 2,
                 id='arm-nested-good'),
    pytest.param(bytes.fromhex('10b500f003f81047084610bd10b500f003f8bde81040704741f209127047'), 'thumb', 11, 2,
                 id='thumb-nested-good'),
]
RETURN_CASES = [
    pytest.param(bytes.fromhex('10402de9020000eb12ff2fe10100a0e11080bde80c2101e31eff2fe1'), 'arm', 7, 1,
                 id='arm-direct-good'),
    pytest.param(bytes.fromhex('10402de9183101e333ff2fe112ff2fe10100a0e11080bde8102101e31eff2fe1'), 'arm', 8, 1,
                 id='arm-indirect-good'),
    pytest.param(bytes.fromhex('10b500f003f81047084610bd41f209127047'), 'thumb', 7, 1,
                 id='thumb-direct-good'),
    pytest.param(bytes.fromhex('10b541f20f1398471047084610bd41f20b127047'), 'thumb', 8, 1,
                 id='thumb-indirect-good'),
    *NESTED_CASES,
]
# Mutations only flip the r2 mode bit, overwrite lr with r0, or subtract
# eight from SP immediately before BX lr. Unknown LR may be rejected by
# mode/target analysis before the final matched-return link guard.
REJECTED_CASES = [
    pytest.param(bytes.fromhex('10402de9020000eb12ff2fe10100a0e11080bde80c2101e300e0a0e11eff2fe1'), 'arm', 8,
                 'changed local return address|BRANCHIND|indirect target', id='arm-direct-link'),
    pytest.param(bytes.fromhex('10402de9020000eb12ff2fe10100a0e11080bde80d2101e31eff2fe1'), 'arm', 7,
                 'BRANCHIND|indirect target|processor-specific|mode', id='arm-direct-mode'),
    pytest.param(bytes.fromhex('10402de9020000eb12ff2fe10100a0e11080bde80c2101e308d04de21eff2fe1'), 'arm', 8,
                 'unbalanced stack', id='arm-direct-sp'),
    pytest.param(bytes.fromhex('10b500f003f81047084610bd41f2091286467047'), 'thumb', 8,
                 'changed local return address|BRANCHIND|indirect target', id='thumb-direct-link'),
    pytest.param(bytes.fromhex('10b500f003f81047084610bd41f208127047'), 'thumb', 7,
                 'BRANCHIND|indirect target|processor-specific|mode', id='thumb-direct-mode'),
    pytest.param(bytes.fromhex('10b500f003f81047084610bd41f2091282b07047'), 'thumb', 8,
                 'unbalanced stack', id='thumb-direct-sp'),
]


@pytest.mark.parametrize('code,mode,count,depth', RETURN_CASES)
def test_same_isa_callee_output_controls_caller_continuation(code, mode, count, depth):
    original = image(40, 32, code)
    report = read_elf(original, va=0x1100, mode=mode, count=count,
                      inline_depth=depth, lift=True)
    assert len(report['instructions']) == count
    assert all(insn['mode'] == mode for insn in report['instructions'])
    # The input r0 never supplies the dispatch target. Only the callee creates
    # it, and the handler must return literal argument b, not a or the VA.
    for a in (0, 1, 99, 0x80000000, 0xffffffff):
        for b in (0, 1, 123, 0x80000000, 0xffffffff):
            assert fold(report['llvm_ir'], a, b, 32) == b
    assert fold(report['llvm_ir'], 99, 123, 32) == 123
    assert 'native' not in report and 'pseudocode' not in report
    assert original == image(40, 32, code)


@pytest.mark.parametrize('code,mode,count,depth', RETURN_CASES)
def test_return_output_is_unavailable_with_zero_inline_depth(code, mode, count, depth, capsys):
    with pytest.raises(ValueError, match='CALL|BRANCHIND|indirect target'):
        read_elf(image(40, 32, code), va=0x1100, mode=mode, count=count,
                 inline_depth=0, lift=True)
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('code,mode,count,depth', NESTED_CASES)
def test_nested_return_requires_both_call_frames(code, mode, count, depth, capsys):
    with pytest.raises(ValueError, match='inline depth exceeded'):
        read_elf(image(40, 32, code), va=0x1100, mode=mode, count=count,
                 inline_depth=depth - 1, lift=True)
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('code,mode,count,diagnostic', REJECTED_CASES)
def test_invalid_same_isa_return_rejects_before_publishing_ir(code, mode, count, diagnostic, capsys):
    original = image(40, 32, code)
    # Every negative is a complete decodable fixed-mode listing. LR/SP
    # mutations leave the output-producing MOVW unchanged. Unknown LR may
    # invalidate its fact during mode analysis, whereas SP reaches its guard.
    listing = read_elf(original, va=0x1100, mode=mode, count=count)
    assert len(listing['instructions']) == count
    assert all(insn['mode'] == mode for insn in listing['instructions'])
    with pytest.raises(ValueError, match=diagnostic):
        read_elf(original, va=0x1100, mode=mode, count=count,
                 inline_depth=1, lift=True)
    assert capsys.readouterr().out == ''
    assert original == image(40, 32, code)


@pytest.mark.parametrize('code,mode,count,depth', RETURN_CASES)
@pytest.mark.parametrize('native', [False, True], ids=['static', 'native'])
def test_same_isa_return_matches_literal_second_argument_for_all_inputs(code, mode, count, depth, native):
    pytest.importorskip('z3')
    if native:
        pytest.importorskip('_karyo_native')
    from karyo_android import verify_projection

    triple = 'armv7-linux-androideabi' if mode == 'arm' else 'thumbv7-linux-androideabi'
    reference = (f'target triple = "{triple}"\n'
                 'define i32 @reference(i32 %a, i32 %b) {\nentry:\n  ret i32 %b\n}\n')
    report = read_elf(image(40, 32, code), va=0x1100, mode=mode, count=count,
                      inline_depth=depth, native=native, lift=True)
    proof = verify_projection(reference, report['llvm_ir'])
    assert proof['status'] == 'equivalent'
    assert proof['counterexample'] is None


@pytest.mark.parametrize('code,mode,count,depth', RETURN_CASES)
def test_same_isa_return_native_pseudocode_and_elf32_object(code, mode, count, depth):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = read_elf(image(40, 32, code), va=0x1100, mode=mode, count=count,
                      inline_depth=depth, native=True, decompile=True)
    assert 'native' in report and 'return ' in report['pseudocode']
    assert fold(report['llvm_ir'], 99, 123, 32) == 123
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == 1
    assert int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == 40
    assert b'karyo_1100' in obj


@pytest.mark.parametrize('code,mode,count,depth', NESTED_CASES)
@pytest.mark.parametrize('container', ['elf', 'apk'])
def test_nested_return_api_and_cli_are_read_only(code, mode, count, depth, container, tmp_path):
    from karyo_android import analyze
    from test_android import apk_fixture, cli

    data = image(40, 32, code)
    options = dict(va=0x1100, mode=mode, count=count, inline_depth=depth, lift=True)
    common = ('--va', '0x1100', '--mode', mode, '--count', str(count),
              '--inline-depth', str(depth), '--llvm')
    if container == 'apk':
        member = 'lib/armeabi-v7a/libreturn.so'
        path = apk_fixture(tmp_path, [(member, data)])
        options['member'] = member
        common = ('--member', member, *common)
    else:
        path = tmp_path / 'return-target.so'
        path.write_bytes(data)
    original = path.read_bytes()
    selected, = analyze(path, **options)['libraries']
    assert selected['source'] == (member if container == 'apk' else str(path))
    assert fold(selected['llvm_ir'], 99, 123, 32) == 123
    passed = cli(path, *common)
    assert passed.returncode == 0, passed.stderr
    assert not passed.stderr and fold(passed.stdout, 99, 123, 32) == 123
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('indirect', [False, True], ids=['CALL', 'CALLIND'])
def test_late_shared_callee_context_revokes_both_caller_targets(indirect):
    target = var('register', 0, 4, 'r2')
    callee = var('register', 8, 4, 'r3')

    def call():
        return op('CALLIND', callee) if indirect else op('CALL', var('ram', 180))

    # The longer right path reaches the same physical callee after the left
    # caller has supplied a finite r2. Its unknown r2 must revoke that fact at
    # BOTH return continuations, not just at the newly discovered caller.
    ops, marks = program([
        (100, [op('COPY', var('const', 180, 4), output=callee),
               op('CBRANCH', var('ram', 140), UNKNOWN)]),
        (110, [op('COPY', var('const', 200, 4), output=target), call()]),
        (120, [op('BRANCHIND', target)]),
        (140, [op('COPY', UNKNOWN, output=target), op('BRANCH', var('ram', 150))]),
        (150, [call()]),
        (160, [op('BRANCHIND', target)]),
        (180, [op('RETURN', UNKNOWN)]),
        (200, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, inline_depth=1)
    expected = ({marks[110] + 2: (marks[180],), marks[150] + 1: (marks[180],)}
                if indirect else {})
    assert facts.indirect == expected
    assert marks[120] + 1 not in facts.indirect
    assert marks[160] + 1 not in facts.indirect


@pytest.mark.parametrize('indirect', [False, True], ids=['CALL', 'CALLIND'])
def test_callee_created_target_is_revoked_by_late_continuation_backedge(indirect):
    target = var('register', 0, 4, 'r2')
    callee = var('register', 8, 4, 'r3')
    call = op('CALLIND', callee) if indirect else op('CALL', var('ram', 180))
    ops, marks = program([
        (100, [op('COPY', var('const', 180, 4), output=callee), call]),
        (120, [op('BRANCHIND', target)]),
        (140, [op('COPY', UNKNOWN, output=target), op('BRANCH', var('ram', 120))]),
        (180, [op('COPY', var('const', 140, 4), output=target), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, inline_depth=1)
    # A previously discovered edge remains reachable for the fixed point, but
    # that does not entitle the final facts to retain a now-unknown target.
    expected = {marks[100] + 2: (marks[180],)} if indirect else {}
    assert facts.indirect == expected
    assert marks[120] + 1 not in facts.indirect
