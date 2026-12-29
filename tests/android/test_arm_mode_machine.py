"""ARM mode proofs on real bytes, with static oracles and no target execution."""

import re

import pytest

pytest.importorskip('pypcode')
pytest.importorskip('llvmlite.binding')

from test_android import apk_fixture, cli
from test_arm_call_facts_machine import ARM_DIRECT, THUMB_DIRECT
from test_elf import image, read_elf
from test_projection import fold


SAME_ISA = [
    pytest.param(ARM_DIRECT, 'arm', 7, 0x1110, id='arm-same-isa'),
    pytest.param(THUMB_DIRECT, 'thumb', 7, 0x110c, id='thumb-same-isa'),
]

# Literal references are independent of the listing, lifted IR and mode proofs.
ARM_REFERENCE = '''target triple = "armv7-linux-androideabi"
define i32 @reference(i32 %a, i32 %b) {
entry:
  ret i32 %b
}
'''
THUMB_REFERENCE = '''target triple = "thumbv7-linux-androideabi"
define i32 @reference(i32 %a, i32 %b) {
entry:
  ret i32 %b
}
'''

# Machine mutations keep the fixed listing ISA. Encodings are specified here,
# not assembled or executed by the tests; address changes are documented below.
# ARM MOVW r2,#0x1114 becomes MOVW r2,#0x1115. Its helper's MOV pc,r2
# requests Thumb mode even though the selected listing is entirely ARM.
ARM_ODD_TARGET = ARM_DIRECT[:4] + b'\x15' + ARM_DIRECT[5:]
# Thumb BL at 0x1106 becomes BLX r2; NOP. r2=0x110e is a valid listed
# handler address but requests ARM mode, not the fixed Thumb listing mode.
THUMB_BLX_EVEN = THUMB_DIRECT[:6] + bytes.fromhex('9047 00bf') + THUMB_DIRECT[10:]
# MOVW r2,#0x110e becomes MOV r2,r0; NOP. The BLX mode bit is now
# symbolic, not an integer singleton that proves the fixed listing mode.
THUMB_BLX_UNKNOWN = (THUMB_BLX_EVEN[:2] + bytes.fromhex('0246 00bf')
                    + THUMB_BLX_EVEN[6:])
# Keep the normalized handler address known while leaving only the mode bit
# unknown: MOVW r2,#0x1114; MOVS r3,#1; ANDS r0,r3; ORRS r2,r0;
# BLX r2; NOP. The six inserted bytes move the handler to 0x1114.
# r2 is exactly {0x1114,0x1115}; both normalize to the same listed boundary,
# but TB is {0,1}, so resolving an indirect target alone is insufficient.
THUMB_BLX_MIXED_MODE = (THUMB_DIRECT[:4] + bytes.fromhex('1412 0123 1840 0243')
                       + THUMB_BLX_EVEN[6:])
# Replace the ARM helper's MOV pc,r2 with SVC #0. An unrelated userop
# must remain unsupported even inside an otherwise proven direct callee.
ARM_OTHER_USEROP = ARM_DIRECT[:16] + bytes.fromhex('000000ef') + ARM_DIRECT[20:]

MODE_ERROR = 'BRANCHIND|CALLIND|indirect target|processor-specific|mode'
REJECTED = [
    pytest.param(ARM_ODD_TARGET, 'arm', 7, MODE_ERROR, id='arm-odd-mode-mismatch'),
    pytest.param(THUMB_BLX_EVEN, 'thumb', 8, MODE_ERROR, id='thumb-blx-mode-mismatch'),
    pytest.param(THUMB_BLX_UNKNOWN, 'thumb', 9, MODE_ERROR, id='thumb-blx-unknown-mode'),
    pytest.param(THUMB_BLX_MIXED_MODE, 'thumb', 11, MODE_ERROR, id='thumb-blx-finite-mixed-mode'),
    pytest.param(ARM_OTHER_USEROP, 'arm', 7, 'processor-specific', id='arm-other-userop'),
]


def _assert_cli_failure(result, pattern):
    assert result.returncode == 2
    assert result.stdout == ''
    assert re.search(pattern, result.stderr), result.stderr
    assert 'Traceback' not in result.stderr


def _assert_source_only(tmp_path, path, original):
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('code,mode,count,helper', SAME_ISA)
def test_same_isa_caller_dispatch_static_fold(code, mode, count, helper):
    report = read_elf(image(40, 32, code), va=0x1100, mode=mode,
                      count=count, inline_depth=1, lift=True)
    # The caller only supplies the helper target. The handler returns r1,
    # independently of r0, including the sign bit and all-one bit patterns.
    for a in (0, 1, 99, 0x80000000, 0xffffffff):
        for b in (0, 1, 123, 0x80000000, 0xffffffff):
            assert fold(report['llvm_ir'], a, b, 32) == b
    assert 'native' not in report and 'pseudocode' not in report
    assert all(insn['mode'] == mode for insn in report['instructions'])


@pytest.mark.parametrize('code,mode,count,helper', SAME_ISA)
def test_same_isa_dispatch_matches_literal_smt_reference(code, mode, count, helper):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    text = read_elf(image(40, 32, code), va=0x1100, mode=mode,
                    count=count, inline_depth=1, lift=True)['llvm_ir']
    reference = ARM_REFERENCE if mode == 'arm' else THUMB_REFERENCE
    proof = verify_projection(reference, text)
    assert proof['status'] == 'equivalent'
    assert proof['counterexample'] is None


@pytest.mark.parametrize('code,mode,count,helper', SAME_ISA)
def test_same_isa_dispatch_native_pseudocode_and_rel_object(code, mode, count, helper):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = read_elf(image(40, 32, code), va=0x1100, mode=mode,
                      count=count, inline_depth=1, native=True, decompile=True)
    assert 'native' in report
    assert 'return ' in report['pseudocode']
    for a, b in ((0, 99), (1, 123), (0xffffffff, 0), (0, 0x80000000)):
        assert fold(report['llvm_ir'], a, b, 32) == b
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF'
    assert obj[4:6] == bytes([1, 1])  # ELF32, little endian.
    assert int.from_bytes(obj[16:18], 'little') == 1  # ET_REL.
    assert int.from_bytes(obj[18:20], 'little') == 40  # EM_ARM.
    assert b'karyo_1100' in obj


@pytest.mark.parametrize('code,mode,count,helper', SAME_ISA)
@pytest.mark.parametrize('inline_options', [{}, {'inline_depth': 0}], ids=['default', 'explicit-zero'])
def test_same_isa_proof_does_not_enable_call_inlining(code, mode, count, helper, inline_options):
    with pytest.raises(ValueError, match='CALL|BRANCHIND|indirect target'):
        read_elf(image(40, 32, code), va=0x1100, mode=mode,
                 count=count, lift=True, **inline_options)


@pytest.mark.parametrize('code,mode,count,helper', SAME_ISA)
def test_helper_selected_without_caller_keeps_target_unknown(code, mode, count, helper):
    with pytest.raises(ValueError, match='BRANCHIND|indirect target'):
        read_elf(image(40, 32, code), va=helper, mode=mode,
                 count=1, inline_depth=1, lift=True)


@pytest.mark.parametrize('code,mode,count,helper', SAME_ISA)
def test_same_isa_elf_cli_is_read_only_and_failure_stdout_empty(code, mode, count, helper, tmp_path):
    path = tmp_path / 'same-mode.so'
    original = image(40, 32, code)
    path.write_bytes(original)
    common = ('--va', '0x1100', '--mode', mode, '--count', str(count), '--llvm')
    passed = cli(path, *common, '--inline-depth', '1')
    assert passed.returncode == 0, passed.stderr
    assert passed.stderr == ''
    assert fold(passed.stdout, 17, 0x80000000, 32) == 0x80000000
    _assert_source_only(tmp_path, path, original)
    failed = cli(path, *common, '--inline-depth', '0')
    _assert_cli_failure(failed, 'CALL|BRANCHIND|indirect target')
    _assert_source_only(tmp_path, path, original)


@pytest.mark.parametrize('code,mode,count,helper', SAME_ISA)
def test_same_isa_apk_cli_and_api_never_extract_or_modify(code, mode, count, helper, tmp_path):
    from karyo_android import analyze

    member = 'lib/armeabi-v7a/libdispatch.so'
    path = apk_fixture(tmp_path, [(member, image(40, 32, code))])
    original = path.read_bytes()
    options = dict(member=member, va=0x1100, mode=mode, count=count, lift=True)
    selected, = analyze(path, inline_depth=1, **options)['libraries']
    assert selected['source'] == member
    assert fold(selected['llvm_ir'], 17, 99, 32) == 99
    _assert_source_only(tmp_path, path, original)
    common = ('--member', member, '--va', '0x1100', '--mode', mode,
              '--count', str(count), '--llvm')
    passed = cli(path, *common, '--inline-depth', '1')
    assert passed.returncode == 0, passed.stderr
    assert passed.stderr == '' and fold(passed.stdout, 17, 99, 32) == 99
    _assert_source_only(tmp_path, path, original)
    with pytest.raises(ValueError, match='CALL|BRANCHIND|indirect target'):
        analyze(path, inline_depth=0, **options)
    _assert_cli_failure(cli(path, *common), 'CALL|BRANCHIND|indirect target')
    _assert_source_only(tmp_path, path, original)


@pytest.mark.parametrize('code,mode,count,diagnostic', REJECTED)
@pytest.mark.parametrize('native', [False, True], ids=['static', 'native'])
def test_real_mode_mismatch_unknown_and_other_userop_fail_closed(code, mode, count, diagnostic, native):
    if native:
        pytest.importorskip('_karyo_native')
    data = image(40, 32, code)
    listing = read_elf(data, va=0x1100, mode=mode, count=count)
    assert listing['instructions'][0]['va'] == 0x1100
    assert all(insn['mode'] == mode for insn in listing['instructions'])
    with pytest.raises(ValueError, match=diagnostic):
        read_elf(data, va=0x1100, mode=mode, count=count,
                 inline_depth=1, lift=True, native=native)


@pytest.mark.parametrize('code,mode,count,diagnostic', REJECTED)
@pytest.mark.parametrize('container', ['elf', 'apk'])
def test_rejected_mode_cli_and_api_are_atomic_and_read_only(code, mode, count, diagnostic, container, tmp_path):
    from karyo_android import analyze

    data = image(40, 32, code)
    options = dict(va=0x1100, mode=mode, count=count, inline_depth=1, lift=True)
    common = ('--va', '0x1100', '--mode', mode, '--count', str(count),
              '--inline-depth', '1', '--llvm')
    if container == 'apk':
        member = 'lib/armeabi-v7a/libdispatch.so'
        path = apk_fixture(tmp_path, [(member, data)])
        options['member'] = member
        common = ('--member', member, *common)
    else:
        path = tmp_path / 'rejected-mode.so'
        path.write_bytes(data)
    original = path.read_bytes()
    with pytest.raises(ValueError, match=diagnostic):
        analyze(path, **options)
    _assert_source_only(tmp_path, path, original)
    _assert_cli_failure(cli(path, *common), diagnostic)
    _assert_source_only(tmp_path, path, original)
