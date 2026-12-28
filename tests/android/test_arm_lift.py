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


def a64_frame(body):
    # sub sp, sp, #16; ...; add sp, sp, #16; ret
    return bytes.fromhex(f'ff4300d1 {body} ff430091 c0035fd6')


def test_full_width_stack_round_trip_folds_away():
    data = image(183, 64, a64_frame('e00700f9 e00740f9'))
    with llvm.parse_assembly(read_elf(data, va=0x1100, lift=True)['llvm_ir']) as module:
        fn, = module.functions
        block, = fn.blocks
        ret, = block.instructions
        assert ret.opcode == 'ret' and next(ret.operands) == next(fn.arguments)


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
    # Load a byte from the middle of a word, with and without sign extension.
    (a64_frame('e00700f9 e0334039'), None, 0x112233FE55667788, 0, 0xFE),
    (a64_frame('e00700f9 e0338039'), None, 0x112233FE55667788, 0, 0xFFFFFFFFFFFFFFFE),
    # Overwrite a byte, halfword or high word of a previously defined x0 spill.
    (a64_frame('e00700f9 e12b0039 e00740f9'), None, 0x1122334455667788, 0xBEEF, 0x1122334455EF7788),
    (a64_frame('e00700f9 e1170079 e00740f9'), None, 0x1122334455667788, 0xBEEF, 0x11223344BEEF7788),
    (a64_frame('e00700f9 e10f00b9 e00740f9'), None, 0x1122334455667788, 0x89ABCDEF, 0x89ABCDEF55667788),
    # Compose an x0 reload from two adjacent word stores.
    (a64_frame('e00b00b9 e10f00b9 e00740f9'), None, 0x55667788, 0x89ABCDEF, 0x89ABCDEF55667788),
    # cbz x1 skips a single byte store. All other lanes survive the join.
    (a64_frame('e00700f9 410000b4 e12b0039 e00740f9'), None, 0x11223344, 0, 0x11223344),
    (a64_frame('e00700f9 410000b4 e12b0039 e00740f9'), None, 0x11223344, 0xAA, 0x11AA3344),
    # Restore a saved SP alias and a callee-saved pair without exposing their numeric values.
    (a64_frame('e1030091 e10700f9 e10740f9 200000f9 200040f9'), None, 17, 0, 17),
    (bytes.fromhex('fd7bbfa9 2000008b fd7bc1a8 c0035fd6'), None, 3, 4, 7),
    (bytes.fromhex('08d04de2 00008de5 0110cde5 00009de5 08d08de2 1eff2fe1'), 'arm', 0x11223344, 0xAB, 0x1122AB44),
    (bytes.fromhex('81b0 0090 6946 4878 01b0 7047'), 'thumb', 0x11223344, 0, 0x33),
    (bytes.fromhex('e2008052 0008c29a c0035fd6'), None, 100, 0, 14),  # mov w2,7; udiv x0,x0,x2; ret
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
    ('0008c19a c0035fd6', 'INT_DIV'),                         # udiv with symbolic divisor
    ('02008052 0008c29a c0035fd6', 'division by zero'),       # udiv by zero constant
    ('00005fd6', 'return address'),                          # ret x0
    ('fe0300aa c0035fd6', 'return address'),                 # overwritten link register
    ('e1031e2a 20005fd6', 'return address'),                 # only low half of link register
    ('000040f9 c0035fd6', 'private stack'),                  # load through argument
    ('ff4300d1 c0035fd6', 'unbalanced stack'),
])
def test_reject_unsound_projections(raw, error):
    with pytest.raises(ValueError, match=error):
        read_elf(image(183, 64, bytes.fromhex(raw)), va=0x1100, lift=True)


@pytest.mark.parametrize('body', [
    'e00b00b9 e00740f9',                    # only low word initialized
    'e00b00b9 410000b4 e10f00b9 e00740f9',  # high word absent on one predecessor
    'e00700f9 e22b0039 e00740f9',           # unknown w2 replaces one byte
    'fe0700f9 e00b40b9',                    # partial read of the link
    'fe0700f9 e12b0039 fe0740f9',           # partial overwrite of the link
    'e1030091 e10700f9 e00b40b9',           # partial read of a saved SP
])
def test_reject_incomplete_or_symbolic_bytes(body):
    with pytest.raises(ValueError, match='partial stack reload'):
        read_elf(image(183, 64, a64_frame(body)), va=0x1100, lift=True)


@pytest.mark.parametrize('mode,raw,error', [
    ('arm', '0200a0e1 1eff2fe1', 'unknown input'),         # mov r0, r2; bx lr
    ('thumb', '80b5 0190 80bd', 'return address'),         # saved link replaced by r0
])
def test_reject_unsound_arm32_returns(mode, raw, error):
    with pytest.raises(ValueError, match=error):
        read_elf(image(40, 32, bytes.fromhex(raw)), va=0x1100, mode=mode, lift=True)
