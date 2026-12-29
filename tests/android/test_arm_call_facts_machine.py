"""Caller-proven integer targets reach local callees, never execute a fixture."""

import pytest

pytest.importorskip('pypcode')
pytest.importorskip('llvmlite.binding')

from test_android import apk_fixture, cli
from test_elf import image, read_elf
from test_projection import fold


# Verified AArch64 listing at 0x1100:
# stp x29,x30,[sp,#-16]!; adrp x2,0x1000; add x2,x2,#0x11c;
# bl 0x1118; ldp x29,x30,[sp],#16; ret;
# helper (0x1118): br x2; handler (0x111c): mov x0,x1; ret.
# Keep ISA bytes and addresses explicit when adding cross-assembled variants.
A64_CALL = bytes.fromhex('fd7bbfa9 02000090 42700491 03000094 fd7bc1a8 '
                         'c0035fd6 40001fd6 e00301aa c0035fd6')
# Cross-assembled, relocation-free fixtures supplied by the coordinator.
A64_DIRECT = bytes.fromhex('fd7bbfa9 022382d2 03000094 fd7bc1a8 c0035fd6 '
                           '40001fd6 e00301aa c0035fd6')
A64_INDIRECT = bytes.fromhex('fd7bbfa9 822382d2 032382d2 60003fd6 fd7bc1a8 '
                             'c0035fd6 40001fd6 e00301aa c0035fd6')
ARM_DIRECT = bytes.fromhex('10402de9 142101e3 000000eb 1080bde8 02f0a0e1 '
                           '0100a0e1 1eff2fe1')
THUMB_DIRECT = bytes.fromhex('10b5 41f20e12 00f001f8 10bd 9746 0846 7047')
CASES = [
    pytest.param(A64_CALL, 183, 64, None, 9, 0x1118, id='aarch64-adrp-call'),
    pytest.param(A64_DIRECT, 183, 64, None, 8, 0x1114, id='aarch64-call'),
    pytest.param(A64_INDIRECT, 183, 64, None, 9, 0x1118, id='aarch64-callind'),
]
# The helper replaces x2's old 0x1110 target with 0x111c. The call's
# continuation BR x2 must use the callee's current value, never the old caller value.
A64_STALE_CONTINUATION = bytes.fromhex(
    'fd7bbfa9 022282d2 08000094 40001fd6 e00080d2 fd7bc1a8 '
    'c0035fd6 e00301aa fd7bc1a8 c0035fd6 822382d2 c0035fd6')
MODE_CASES = [
    pytest.param(ARM_DIRECT, 'arm', id='arm-call'),
    pytest.param(THUMB_DIRECT, 'thumb', id='thumb-call'),
]
ARGS = 'code,machine,bits,mode,count,helper'


@pytest.mark.parametrize(ARGS, CASES)
def test_caller_constant_dispatch_static_fold(code, machine, bits, mode, count, helper):
    report = read_elf(image(machine, bits, code), va=0x1100, mode=mode,
                      count=count, inline_depth=1, lift=True)
    mask = (1 << bits) - 1
    for a in (0, 1, 99, 1 << (bits - 1), mask):
        for b in (0, 1, 123, 1 << (bits - 1), mask):
            assert fold(report['llvm_ir'], a, b, bits) == b
    assert 'native' not in report and 'pseudocode' not in report


@pytest.mark.parametrize(ARGS, CASES)
def test_caller_constant_dispatch_matches_independent_reference(code, machine, bits, mode, count, helper):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    text = read_elf(image(machine, bits, code), va=0x1100, mode=mode,
                    count=count, inline_depth=1, lift=True)['llvm_ir']
    triple = ('aarch64-linux-android' if bits == 64 else
              'thumbv7-linux-androideabi' if mode == 'thumb' else 'armv7-linux-androideabi')
    reference = f'''target triple = "{triple}"
define i{bits} @reference(i{bits} %a, i{bits} %b) {{
entry:
  ret i{bits} %b
}}
'''
    proof = verify_projection(reference, text)
    assert proof['status'] == 'equivalent' and proof['counterexample'] is None


@pytest.mark.parametrize(ARGS, CASES)
def test_caller_constant_dispatch_native_pseudocode_and_object(code, machine, bits, mode, count, helper):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = read_elf(image(machine, bits, code), va=0x1100, mode=mode,
                      count=count, inline_depth=1, native=True, decompile=True)
    assert 'native' in report
    for a, b in ((0, 99), (1, 123), ((1 << bits) - 1, 0)):
        assert fold(report['llvm_ir'], a, b, bits) == b
    assert 'return ' in report['pseudocode']
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and int.from_bytes(obj[16:18], 'little') == 1
    assert obj[4] == (2 if bits == 64 else 1)
    assert int.from_bytes(obj[18:20], 'little') == machine
    assert b'karyo_1100' in obj


@pytest.mark.parametrize(ARGS, CASES)
def test_callee_dispatch_has_no_constant_without_its_caller(code, machine, bits, mode, count, helper):
    # Selecting the actual helper makes its branch register an unknown input.
    with pytest.raises(ValueError, match='BRANCHIND|indirect target'):
        read_elf(image(machine, bits, code), va=helper, mode=mode,
                 count=1, inline_depth=1, lift=True)


@pytest.mark.parametrize('code,mode', MODE_CASES)
def test_same_isa_mode_effects_preserve_caller_constants(code, mode):
    # Both setISAMode effects have a proven TB equal to the fixed listing mode.
    report = read_elf(image(40, 32, code), va=0x1100, mode=mode,
                      count=7, inline_depth=1, lift=True)
    assert fold(report['llvm_ir'], 17, 99, 32) == 99


def test_symbolic_caller_target_still_fails_closed():
    # Replace the verified MOV-immediate with MOV x2,x0 at the same address.
    code = A64_DIRECT[:4] + bytes.fromhex('e20300aa') + A64_DIRECT[8:]
    with pytest.raises(ValueError, match='BRANCHIND|indirect target'):
        read_elf(image(183, 64, code), va=0x1100, count=8, inline_depth=1, lift=True)


@pytest.mark.parametrize(ARGS, CASES)
def test_caller_constant_does_not_implicitly_enable_calls(code, machine, bits, mode, count, helper):
    with pytest.raises(ValueError, match='CALL|BRANCHIND|indirect target'):
        read_elf(image(machine, bits, code), va=0x1100, mode=mode,
                 count=count, lift=True)


@pytest.mark.parametrize('native', [False, True], ids=['static', 'native'])
def test_call_continuation_uses_callee_target_not_stale_caller_target(native):
    if native:
        pytest.importorskip('_karyo_native')
    report = read_elf(image(183, 64, A64_STALE_CONTINUATION), va=0x1100,
                      count=12, inline_depth=1, lift=True, native=native)
    assert fold(report['llvm_ir'], 99, 123) == 123
    assert fold(report['llvm_ir'], 99, 123) != 7
    with pytest.raises(ValueError, match='CALL|BRANCHIND|indirect target'):
        read_elf(image(183, 64, A64_STALE_CONTINUATION), va=0x1100,
                 count=12, lift=True, native=native)


def test_stale_continuation_cli_uses_returned_target_and_is_read_only(tmp_path):
    path = tmp_path / 'stale-continuation.so'
    original = image(183, 64, A64_STALE_CONTINUATION)
    path.write_bytes(original)
    passed = cli(path, '--va', '0x1100', '--count', '12',
                 '--inline-depth', '1', '--llvm')
    assert passed.returncode == 0, passed.stderr
    assert not passed.stderr and fold(passed.stdout, 99, 123) == 123
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    failed = cli(path, '--va', '0x1100', '--count', '12', '--llvm')
    assert failed.returncode == 2 and not failed.stdout
    assert 'CALL' in failed.stderr and 'Traceback' not in failed.stderr
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(ARGS, CASES)
def test_call_dispatch_cli_is_read_only_and_failure_is_atomic(code, machine, bits, mode, count, helper, tmp_path):
    path = tmp_path / 'call-dispatch.so'
    original = image(machine, bits, code)
    path.write_bytes(original)
    options = ('--mode', mode) if mode else ()
    common = ('--va', '0x1100', '--count', str(count), '--llvm', *options)
    passed = cli(path, *common, '--inline-depth', '1')
    assert passed.returncode == 0, passed.stderr
    assert not passed.stderr and fold(passed.stdout, 17, 99, bits) == 99
    failed = cli(path, *common)
    assert failed.returncode == 2 and not failed.stdout
    assert failed.stderr and 'Traceback' not in failed.stderr
    assert any(word in failed.stderr for word in ('CALL', 'BRANCHIND', 'indirect target'))
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(ARGS, CASES)
def test_apk_call_dispatch_never_extracts_or_modifies_members(code, machine, bits, mode, count, helper, tmp_path):
    from karyo_android import analyze

    abi = 'arm64-v8a' if bits == 64 else 'armeabi-v7a'
    member = f'lib/{abi}/libdispatch.so'
    path = apk_fixture(tmp_path, [(member, image(machine, bits, code))])
    original = path.read_bytes()
    options = dict(member=member, va=0x1100, mode=mode, count=count, lift=True)
    report = analyze(path, inline_depth=1, **options)
    selected, = report['libraries']
    assert selected['source'] == member
    assert fold(selected['llvm_ir'], 17, 99, bits) == 99
    with pytest.raises(ValueError, match='CALL|BRANCHIND|indirect target'):
        analyze(path, **options)
    failed = cli(path, '--member', member, '--va', '0x1100', '--count', str(count),
                 '--llvm', *(('--mode', mode) if mode else ()))
    assert failed.returncode == 2 and not failed.stdout
    assert failed.stderr and 'Traceback' not in failed.stderr
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
