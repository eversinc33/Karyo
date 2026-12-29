"""Real ARM global writes must not disappear at a direct or inlined-call join."""

import pytest

pytest.importorskip('pypcode')
pytest.importorskip('llvmlite.binding')

from test_android import apk_fixture, cli
from test_elf import image, read_elf
from test_projection import fold


# LLVM19 cross-assembled. A zero first argument skips a word store of arg1.
# The paired recovery variant unconditionally overwrites the whole word after
# the join, before its load. All helpers are local and BL targets are verified.
A64_DIRECT = bytes.fromhex('600000b4 091682d2 210100f9 091682d2 200140f9 c0035fd6')
A64_CALL = bytes.fromhex('fe0f1ff8 400000b4 05000094 091682d2 200140f9 fe0741f8 c0035fd6 091682d2 210100f9 c0035fd6')
A64_DIRECT_OVERWRITE = bytes.fromhex('600000b4 091682d2 210100f9 091682d2 210100f9 200140f9 c0035fd6')
A64_CALL_OVERWRITE = bytes.fromhex('fe0f1ff8 400000b4 06000094 091682d2 210100f9 200140f9 fe0741f8 c0035fd6 091682d2 210100f9 c0035fd6')
ARM_DIRECT = bytes.fromhex('000050e3 0100000a b02001e3 001082e5 b02001e3 000092e5 1eff2fe1')
ARM_CALL = bytes.fromhex('10402de9 000050e3 0000000a 020000eb b02001e3 000092e5 1080bde8 b02001e3 001082e5 1eff2fe1')
ARM_DIRECT_OVERWRITE = bytes.fromhex('000050e3 0100000a b02001e3 001082e5 b02001e3 001082e5 000092e5 1eff2fe1')
ARM_CALL_OVERWRITE = bytes.fromhex('10402de9 000050e3 0000000a 030000eb b02001e3 001082e5 000092e5 1080bde8 b02001e3 001082e5 1eff2fe1')
THUMB_DIRECT = bytes.fromhex('10b1 41f2b002 1160 41f2b002 1068 7047')
THUMB_CALL = bytes.fromhex('10b5 08b1 00f004f8 41f2b002 1068 10bd 41f2b002 1160 7047')
THUMB_DIRECT_OVERWRITE = bytes.fromhex('10b1 41f2b002 1160 41f2b002 1160 1068 7047')
THUMB_CALL_OVERWRITE = bytes.fromhex('10b5 08b1 00f005f8 41f2b002 1160 1068 10bd 41f2b002 1160 7047')
CASES = [
    pytest.param(A64_DIRECT, A64_DIRECT_OVERWRITE, 183, 64, None, 6, 0, id='aarch64-direct'),
    pytest.param(A64_CALL, A64_CALL_OVERWRITE, 183, 64, None, 10, 1, id='aarch64-callee'),
    pytest.param(ARM_DIRECT, ARM_DIRECT_OVERWRITE, 40, 32, 'arm', 7, 0, id='arm-direct'),
    pytest.param(ARM_CALL, ARM_CALL_OVERWRITE, 40, 32, 'arm', 10, 1, id='arm-callee'),
    pytest.param(THUMB_DIRECT, THUMB_DIRECT_OVERWRITE, 40, 32, 'thumb', 6, 0, id='thumb-direct'),
    pytest.param(THUMB_CALL, THUMB_CALL_OVERWRITE, 40, 32, 'thumb', 9, 1, id='thumb-callee'),
]
ARGS = 'code,recovered,machine,bits,mode,count,depth'


def scratch_image(code, machine, bits):
    data = bytearray(image(machine, bits, code, flags=7))
    data[0xb0:0xb8] = (7).to_bytes(8, 'little')
    return bytes(data)


def lift_scratch(code, machine, bits, mode, count, depth, **options):
    return read_elf(scratch_image(code, machine, bits), va=0x1100, mode=mode,
                    count=count, lift=True, inline_depth=depth, **options)


@pytest.mark.parametrize(ARGS, CASES)
def test_conditional_global_write_never_reuses_initial_bytes(code, recovered, machine, bits, mode, count, depth):
    # Returning constant 7 for input (1,99) would silently erase a real write.
    with pytest.raises(ValueError, match='partial prior store'):
        lift_scratch(code, machine, bits, mode, count, depth)


@pytest.mark.parametrize(ARGS, CASES)
def test_native_cleanup_cannot_hide_an_incomplete_global_join(code, recovered, machine, bits, mode, count, depth):
    pytest.importorskip('_karyo_native')
    with pytest.raises(ValueError, match='partial prior store'):
        lift_scratch(code, machine, bits, mode, count, depth, native=True, decompile=True)


@pytest.mark.parametrize(ARGS, CASES)
def test_complete_overwrite_restores_the_projected_return(code, recovered, machine, bits, mode, count, depth):
    text = lift_scratch(recovered, machine, bits, mode, count + 1, depth)['llvm_ir']
    mask = (1 << bits) - 1
    for a in (0, 1, 7, 1 << (bits - 1), mask):
        for b in (0, 7, 99, 1 << (bits - 1), mask):
            assert fold(text, a, b, bits) == b


@pytest.mark.parametrize(ARGS, CASES)
def test_restored_global_bytes_match_an_independent_reference(code, recovered, machine, bits, mode, count, depth):
    pytest.importorskip('z3')
    from karyo_android import verify_projection

    text = lift_scratch(recovered, machine, bits, mode, count + 1, depth)['llvm_ir']
    triple = ('aarch64-linux-android' if bits == 64 else
              'thumbv7-linux-androideabi' if mode == 'thumb' else 'armv7-linux-androideabi')
    reference = f'''target triple = "{triple}"
define i{bits} @reference(i{bits} %a, i{bits} %b) {{
entry:
  ret i{bits} %b
}}
'''
    result = verify_projection(reference, text)
    assert result['status'] == 'equivalent' and result['counterexample'] is None


@pytest.mark.parametrize(ARGS, CASES)
def test_restored_global_bytes_native_pseudocode_and_object(code, recovered, machine, bits, mode, count, depth):
    pytest.importorskip('_karyo_native')
    from karyo_android import emit_android_object

    report = lift_scratch(recovered, machine, bits, mode, count + 1, depth, native=True, decompile=True)
    assert fold(report['llvm_ir'], 0, 99, bits) == 99
    assert fold(report['llvm_ir'], 1, 123, bits) == 123
    assert 'return ' in report['pseudocode']
    obj = emit_android_object(report['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and int.from_bytes(obj[16:18], 'little') == 1
    assert obj[4] == (2 if bits == 64 else 1) and int.from_bytes(obj[18:20], 'little') == machine
    assert b'karyo_1100' in obj


@pytest.mark.parametrize(ARGS, CASES)
def test_global_join_cli_rejects_without_partial_ir(code, recovered, machine, bits, mode, count, depth, tmp_path):
    bad, good = tmp_path / 'conditional.so', tmp_path / 'overwritten.so'
    bad_raw, good_raw = scratch_image(code, machine, bits), scratch_image(recovered, machine, bits)
    bad.write_bytes(bad_raw)
    good.write_bytes(good_raw)
    options = ('--mode', mode) if mode else ()
    common = ('--va', '0x1100', '--inline-depth', str(depth), '--llvm', *options)
    failed = cli(bad, '--count', str(count), *common)
    assert failed.returncode == 2 and not failed.stdout
    assert 'partial prior store' in failed.stderr and 'Traceback' not in failed.stderr
    passed = cli(good, '--count', str(count + 1), *common)
    assert passed.returncode == 0 and not passed.stderr
    assert fold(passed.stdout, 1, 99, bits) == 99
    assert bad.read_bytes() == bad_raw and good.read_bytes() == good_raw
    assert set(tmp_path.iterdir()) == {bad, good}


@pytest.mark.parametrize(ARGS, CASES)
def test_apk_global_join_is_fail_closed_without_extracting(code, recovered, machine, bits, mode, count, depth, tmp_path):
    from karyo_android import analyze

    abi = 'arm64-v8a' if bits == 64 else 'armeabi-v7a'
    member = f'lib/{abi}/libscratch.so'
    path = apk_fixture(tmp_path, [(member, scratch_image(code, machine, bits))])
    before = path.read_bytes()
    with pytest.raises(ValueError, match='partial prior store'):
        analyze(path, member=member, va=0x1100, mode=mode, count=count, inline_depth=depth, lift=True)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]
