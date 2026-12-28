"""Static projections of small Clang fixtures and individual ARM instruction sequences."""

import json
from zipfile import ZipFile

import pytest

from karyo_android import analyze
from test_android import cli
from test_elf import image, read_elf

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')
from llvm_checks import folded_return


# Each byte string ends at a real architectural return, not the listing limit.
A64 = bytes.fromhex('2000000b c0035fd6')
ARM = bytes.fromhex('00482de9 0db0a0e1 000081e0 0088bde8')
THUMB = bytes.fromhex('80b5 6f46 0130 80bd')


def test_android_api_does_not_lift_by_default(tmp_path):
    path = tmp_path / 'test.so'
    path.write_bytes(image(183, 64, A64))
    assert 'llvm_ir' not in analyze(path, va=0x1100)['libraries'][0]
    assert 'llvm_ir' not in json.loads(cli(path, '--va', '0x1100').stdout)['libraries'][0]


@pytest.mark.parametrize('machine,bits,code,mode,triple', [
    (183, 64, A64, None, 'aarch64'),
    (40, 32, ARM, 'arm', 'armv7'),
    (40, 32, THUMB, 'thumb', 'thumbv7'),
])
def test_verified_result_projection(tmp_path, machine, bits, code, mode, triple):
    path = tmp_path / 'test.so'
    path.write_bytes(image(machine, bits, code))
    lib, = analyze(path, va=0x1100, mode=mode, lift=True)['libraries']
    module = llvm.parse_assembly(lib['llvm_ir'])
    module.verify()
    assert module.triple.startswith(triple)
    fn, = module.functions
    assert [arg.name for arg in fn.arguments] == (['x0', 'x1'] if bits == 64 else ['r0', 'r1'])
    assert '!karyo.va' in str(module)
    assert f'ret i{bits}' in str(module) and 'add i32' in str(module)


# Signed maximum via instruction-local CSEL edges; CBZ skips the addition on zero.
CSEL = bytes.fromhex('1f0001eb 00c0819a c0035fd6')
CBZ = bytes.fromhex('400000b4 2000008b c0035fd6')
SPILL = bytes.fromhex('ff4300d1 e00f00b9 e00f40b9 ff430091 c0035fd6')


@pytest.mark.parametrize('code,mode,a,b,expected', [
    (A64, None, 3, 4, 7),
    (A64, None, 0xffffffff, 2, 1),
    (ARM, 'arm', 3, 4, 7),
    (THUMB, 'thumb', 5, 0, 6),
    (bytes.fromhex('1eff2fe1'), 'arm', 42, 3, 42),         # bx lr
    (bytes.fromhex('7047'), 'thumb', 42, 3, 42),
    (CSEL, None, 3, 4, 4),
    (CSEL, None, 0x7fffffffffffffff, 0x8000000000000000, 0x7fffffffffffffff),
    (CBZ, None, 0, 4, 0),
    (CBZ, None, 3, 4, 7),
    (SPILL, None, 0x100000003, 0, 3),
])
def test_projection_folds_to_expected_integer(code, mode, a, b, expected):
    machine, bits = (40, 32) if mode else (183, 64)
    lib = read_elf(image(machine, bits, code), va=0x1100, mode=mode, lift=True)
    word = f'i{bits}'
    caller = f'''define {word} @check() {{
      %value = call {word} @karyo_1100({word} {a}, {word} {b})
      ret {word} %value
    }}'''
    with llvm.parse_assembly(lib['llvm_ir'] + caller) as module:
        module.get_function('karyo_1100').linkage = 'internal'
        assert folded_return(module, 'check') == expected


def test_apk_member_and_text_cli(tmp_path):
    path = tmp_path / 'multi.apk'
    member = 'lib/arm64-v8a/libdemo.so'
    with ZipFile(path, 'w') as z:
        z.writestr(member, image(183, 64, A64))
        z.writestr('lib/x86/libdemo.so', image())
    report = analyze(path, member=member, va=0x1100, lift=True)
    selected, = [lib for lib in report['libraries'] if 'llvm_ir' in lib]
    result = cli(path, '--llvm', '--member', member, '--va', '0x1100')
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    assert selected['source'] == member and result.stdout.strip() == selected['llvm_ir'].strip()
    json.dumps(report)


@pytest.mark.parametrize('data,kwargs', [
    (image(183, 64, A64), {'count': 1}),
    (image(183, 64, bytes.fromhex('04000014')), {}),  # jump outside input
    (image(183, 64, bytes.fromhex('00000094 c0035fd6')), {}),  # call
    (image(183, 64, bytes.fromhex('00000014')), {}),  # no return
])
def test_no_partial_ir(tmp_path, data, kwargs):
    path = tmp_path / 'test.so'
    path.write_bytes(data)
    with pytest.raises(ValueError):
        analyze(path, va=0x1100, lift=True, **kwargs)


@pytest.mark.parametrize('raw,error', [
    ('e00302aa c0035fd6', 'unknown input'),                  # mov x0, x2
    ('400000b4 e00302aa c0035fd6', 'unknown input'),         # unknown on just one path
    ('2209c19a 2000000b c0035fd6', 'INT_DIV'),               # unused udiv with unknown dividend
    ('00005fd6', 'return address'),                          # ret x0
    ('fe0300aa c0035fd6', 'return address'),                 # overwritten link register
    ('e1031e2a 20005fd6', 'return address'),                 # only low half of link register
    ('000040f9 c0035fd6', 'private stack'),                  # load through argument
    ('ff4300d1 c0035fd6', 'unbalanced stack'),
    ('ff4300d1 e00700f9 e10f00b9 e00740f9 ff430091 c0035fd6', 'partial stack reload'),
])
def test_reject_unsound_projections(raw, error):
    with pytest.raises(ValueError, match=error):
        read_elf(image(183, 64, bytes.fromhex(raw)), va=0x1100, lift=True)


@pytest.mark.parametrize('mode,raw,error', [
    ('arm', '0200a0e1 1eff2fe1', 'unknown input'),         # mov r0, r2; bx lr
    ('thumb', '80b5 0190 80bd', 'return address'),         # saved link replaced by r0
])
def test_reject_unsound_arm32_returns(mode, raw, error):
    with pytest.raises(ValueError, match=error):
        read_elf(image(40, 32, bytes.fromhex(raw)), va=0x1100, mode=mode, lift=True)
