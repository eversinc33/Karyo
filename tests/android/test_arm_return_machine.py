"""Bounded local returns propagate callee facts, never execute fixture code."""

import re

import pytest

pytest.importorskip('pypcode')
pytest.importorskip('llvmlite.binding')

from test_android import apk_fixture, cli
from test_arm_call_facts_machine import A64_STALE_CONTINUATION
from test_elf import image, read_elf
from test_projection import fold


# LLVM 19 cross-assembled bytes supplied by the coordinator, not assembled or
# executed here. Addresses are link-time VAs, with four bytes per instruction:
# 1100 stp x29,x30,[sp,#-16]!; 1104 bl 1118; 1108 br x2;
# 110c mov x0,x1; 1110 ldp x29,x30,[sp],#16; 1114 ret;
# 1118 mov x2,#0x110c; 111c ret.
A64_RETURN_TARGET = bytes.fromhex(
    'fd7bbfa9 05000094 40001fd6 e00301aa fd7bc1a8 c0035fd6 '
    '822182d2 c0035fd6')
RETURN_CASES = [
    pytest.param(A64_RETURN_TARGET, 8, id='callee-creates-target'),
    pytest.param(A64_STALE_CONTINUATION, 12, id='callee-replaces-stale-target'),
]
RETURN_ARGS = 'code,count'
REFERENCE = '''target triple = "aarch64-linux-android"
define i64 @reference(i64 %a, i64 %b) {
entry:
  ret i64 %b
}
'''

# LLVM 19 cross-assembly verified every mutation against the explicit instruction
# forms below, with no relocations. These fixtures are analyzed, never executed.
# MOV x2,x0 aliases ORR x2,xzr,x0, word 0xaa0003e2. It destroys the
# helper's singleton target, even if a caller had a different known x2.
A64_UNKNOWN_OUTPUT = (A64_RETURN_TARGET[:24] + bytes.fromhex('e20300aa')
                      + A64_RETURN_TARGET[28:])
A64_UNKNOWN_REPLACES_STALE = (A64_STALE_CONTINUATION[:40]
                             + bytes.fromhex('e20300aa')
                             + A64_STALE_CONTINUATION[44:])
# Insert before helper RET, after MOV x2,#0x110c. Keeping that proven target
# forces the return-link guard to reject this, not unresolved BRANCHIND.
# ORR x30,xzr,x0 is word 0xaa0003fe. Existing branches keep their VAs.
A64_CHANGED_LINK = (A64_RETURN_TARGET[:28] + bytes.fromhex('fe0300aa')
                    + A64_RETURN_TARGET[28:])
# SUB sp,sp,#16 is word 0xd10043ff. The helper must restore its entry SP,
# independently of the caller's later LDP and restored incoming link.
A64_UNBALANCED_SP = (A64_RETURN_TARGET[:28] + bytes.fromhex('ff4300d1')
                     + A64_RETURN_TARGET[28:])
# B . is word 0x14000000, replacing only the helper RET at 0x111c.
A64_NONRETURN_LOOP = A64_RETURN_TARGET[:28] + bytes.fromhex('00000014')
# BL at 0x1104 to unmapped 0x1140: (0x1140 - 0x1104) / 4 = 15.
A64_EXTERNAL_CALL = (A64_RETURN_TARGET[:4] + bytes.fromhex('0f000094')
                     + A64_RETURN_TARGET[8:])
# MOVZ x2,#0x2000: 0xd2800002 | (0x2000 << 5) = 0xd2840002.
# The callee returns normally, but its output names no local instruction.
A64_EXTERNAL_OUTPUT = (A64_RETURN_TARGET[:24] + bytes.fromhex('020084d2')
                       + A64_RETURN_TARGET[28:])
REJECTED = [
    pytest.param(A64_UNKNOWN_OUTPUT, 8, {'inline_depth': 1}, 'BRANCHIND|indirect target',
                 id='unknown-callee-output'),
    pytest.param(A64_UNKNOWN_REPLACES_STALE, 12, {'inline_depth': 1}, 'BRANCHIND|indirect target',
                 id='unknown-output-never-restores-caller'),
    pytest.param(A64_CHANGED_LINK, 9, {'inline_depth': 1}, 'changed local return address',
                 id='changed-callee-link'),
    pytest.param(A64_UNBALANCED_SP, 9, {'inline_depth': 1}, 'unbalanced stack',
                 id='unbalanced-callee-sp'),
    pytest.param(A64_NONRETURN_LOOP, 8, {'inline_depth': 1}, 'loops|BRANCHIND|indirect target',
                 id='nonreturning-callee'),
    pytest.param(A64_EXTERNAL_CALL, 8, {'inline_depth': 1}, 'outside listing|local target',
                 id='external-call'),
    pytest.param(A64_EXTERNAL_OUTPUT, 8, {'inline_depth': 1}, 'outside listing|local target',
                 id='external-callee-output'),
    pytest.param(A64_RETURN_TARGET, 8, {}, 'CALL|BRANCHIND|indirect target',
                 id='default-depth-zero'),
    pytest.param(A64_RETURN_TARGET, 8, {'inline_depth': 0}, 'CALL|BRANCHIND|indirect target',
                 id='explicit-depth-zero'),
    pytest.param(A64_STALE_CONTINUATION, 12, {}, 'CALL|BRANCHIND|indirect target',
                 id='stale-default-depth-zero'),
    pytest.param(A64_STALE_CONTINUATION, 12, {'inline_depth': 0}, 'CALL|BRANCHIND|indirect target',
                 id='stale-explicit-depth-zero'),
]


@pytest.mark.parametrize(RETURN_ARGS, RETURN_CASES)
def test_callee_return_target_projects_second_argument(code, count):
    report = read_elf(image(183, 64, code), va=0x1100, count=count,
                      inline_depth=1, lift=True)
    assert len(report['instructions']) == count
    for a in (0, 1, 7, 0x110c, 1 << 63, (1 << 64) - 1):
        for b in (0, 1, 123, 1 << 63, (1 << 64) - 1):
            assert fold(report['llvm_ir'], a, b) == b
    # The stale caller's old target at 0x1110 returns literal 7. This input
    # distinguishes that path both from returning the first input and from b.
    assert fold(report['llvm_ir'], 99, 123) == 123
    assert fold(report['llvm_ir'], 99, 123) != 7
    assert 'native' not in report and 'pseudocode' not in report


@pytest.mark.parametrize(RETURN_ARGS, RETURN_CASES)
@pytest.mark.parametrize('native', [False, True], ids=['static', 'native'])
def test_return_target_matches_literal_ir_for_all_inputs(code, count, native):
    pytest.importorskip('z3')
    if native:
        pytest.importorskip('_karyo_native')
    from karyo_android import verify_projection

    report = read_elf(image(183, 64, code), va=0x1100, count=count,
                      inline_depth=1, lift=True, native=native)
    proof = verify_projection(REFERENCE, report['llvm_ir'])
    assert proof['status'] == 'equivalent'
    assert proof['counterexample'] is None


@pytest.mark.parametrize(RETURN_ARGS, RETURN_CASES)
def test_return_target_native_pseudocode_and_relocatable_object(code, count):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = read_elf(image(183, 64, code), va=0x1100, count=count,
                      inline_depth=1, native=True, decompile=True)
    assert 'native' in report
    assert 'return ' in report['pseudocode']
    for a, b in ((99, 123), (0, 1 << 63), ((1 << 64) - 1, 0)):
        assert fold(report['llvm_ir'], a, b) == b
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == 2
    assert int.from_bytes(obj[16:18], 'little') == 1
    assert int.from_bytes(obj[18:20], 'little') == 183
    assert b'karyo_1100' in obj


@pytest.mark.parametrize(RETURN_ARGS, RETURN_CASES)
@pytest.mark.parametrize('container', ['elf', 'apk'])
def test_return_target_api_and_cli_are_read_only(code, count, container, tmp_path):
    from karyo_android import analyze

    data = image(183, 64, code)
    options = dict(va=0x1100, count=count, inline_depth=1, lift=True)
    common = ('--va', '0x1100', '--count', str(count), '--inline-depth', '1', '--llvm')
    if container == 'apk':
        member = 'lib/arm64-v8a/libreturn.so'
        path = apk_fixture(tmp_path, [(member, data)])
        options['member'] = member
        common = ('--member', member, *common)
    else:
        path = tmp_path / 'return-target.so'
        path.write_bytes(data)
    original = path.read_bytes()
    selected, = analyze(path, **options)['libraries']
    assert selected['source'] == (member if container == 'apk' else str(path))
    assert fold(selected['llvm_ir'], 99, 123) == 123
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    passed = cli(path, *common)
    assert passed.returncode == 0, passed.stderr
    assert not passed.stderr and fold(passed.stdout, 99, 123) == 123
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('code,count,inline_options,diagnostic', REJECTED)
@pytest.mark.parametrize('native', [False, True], ids=['static', 'native'])
def test_invalid_return_facts_reject_before_partial_ir(code, count, inline_options, diagnostic, native, capsys):
    if native:
        pytest.importorskip('_karyo_native')
    original = image(183, 64, code)
    with pytest.raises(ValueError, match=diagnostic):
        read_elf(original, va=0x1100, count=count, lift=True, native=native,
                 **inline_options)
    assert not capsys.readouterr().out
    assert original == image(183, 64, code)


@pytest.mark.parametrize('code,count,inline_options,diagnostic', REJECTED)
@pytest.mark.parametrize('container', ['elf', 'apk'])
def test_rejected_return_api_and_cli_leave_no_output_or_mutation(
        code, count, inline_options, diagnostic, container, tmp_path, capsys):
    from karyo_android import analyze

    data = image(183, 64, code)
    options = dict(va=0x1100, count=count, lift=True, **inline_options)
    common = ('--va', '0x1100', '--count', str(count), '--llvm')
    if 'inline_depth' in inline_options:
        common += ('--inline-depth', str(inline_options['inline_depth']))
    if container == 'apk':
        member = 'lib/arm64-v8a/libreturn.so'
        path = apk_fixture(tmp_path, [(member, data)])
        options['member'] = member
        common = ('--member', member, *common)
    else:
        path = tmp_path / 'rejected-return.so'
        path.write_bytes(data)
    original = path.read_bytes()
    with pytest.raises(ValueError, match=diagnostic):
        analyze(path, **options)
    assert not capsys.readouterr().out
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    failed = cli(path, *common)
    assert failed.returncode == 2 and not failed.stdout
    assert re.search(diagnostic, failed.stderr), failed.stderr
    assert 'Traceback' not in failed.stderr
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
