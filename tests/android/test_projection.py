"""End-to-end Android projection checks. Only fold LLVM constants, never run a target."""

import json
import struct
import sys
from zipfile import ZipFile

import pytest

from karyo_android import analyze, emit_android_object
from test_android import cli
from test_elf import image, read_elf

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')
from llvm_checks import folded_return
from test_arm_lift import A64, ARM, CBZ, CSEL, THUMB


# .text of examples/android/tiny_vm.S compiled for aarch64-linux-android24.
VM = bytes.fromhex('ff4300d1 22408052 2260a072 431c0012 427c0853 83010034 7f040071 c0000054 '
                   'e40740f9 7f080071 a0000054 000004ca f7ffff17 e10700f9 f5ffff17 0000048b '
                   'f3ffff17 ff430091 c0035fd6')
# mov w2,2; loop: cbz x0,skip; add x1,x1,1; b join; skip: add x1,x1,2;
# join: subs w2,w2,1; b.ne loop; mov x0,x1; ret
BRANCH_LOOP = bytes.fromhex('42008052 600000b4 21040091 02000014 21080091 42040071 61ffff54 '
                            'e00301aa c0035fd6')


def fold(text, a, b, bits=64):
    return fold_many(text, (a, b), bits=bits)


def fold_many(text, values, bits=64):
    word = f'i{bits}'
    args = ', '.join(f'{word} {value}' for value in values)
    caller = f'''define {word} @oracle() {{
      %value = call {word} @karyo_1100({args})
      ret {word} %value
    }}'''
    with llvm.parse_assembly(text + caller) as module:
        module.get_function('karyo_1100').linkage = 'internal'
        return folded_return(module, 'oracle')


def add_rela(data, va):
    data = bytearray(data).ljust(512, b'\0')
    data += bytes(64)
    data += struct.pack('<IIQQQQIIQQ', 0, 4, 0, 0, 640, 24, 0, 0, 8, 24)
    data = data.ljust(640, b'\0') + struct.pack('<QQq', va, 0, 0)
    struct.pack_into('<Q', data, 40, 512)
    struct.pack_into('<H', data, 58, 64)
    struct.pack_into('<H', data, 60, 2)
    return bytes(data)


@pytest.fixture
def package(tmp_path):
    path = tmp_path / '二进制.apk'
    member = 'lib/arm64-v8a/libtiny.so'
    with ZipFile(path, 'w') as archive:
        archive.writestr(member, image(183, 64, VM))
        archive.writestr('lib/x86/libtiny.so', image())
    return path, member


def test_vm_static_specialization_and_cli(package):
    path, member = package
    original = path.read_bytes()
    opts = dict(member=member, va=0x1100, count=19)
    with pytest.raises(ValueError, match='loops'):
        analyze(path, decompile=True, **opts)
    with pytest.raises(ValueError, match='visit limit'):
        analyze(path, unroll=4, **opts)
    report = analyze(path, unroll=5, decompile=True, **opts)
    selected, other = report['libraries']
    assert 'native' not in selected and 'pseudocode' not in other and 'llvm_ir' not in other
    assert 'br i1' not in selected['llvm_ir']
    assert fold(selected['llvm_ir'], 17, 11) == (17 + 11) ^ 11
    args = ('--member', member, '--va', '0x1100', '--count', '19', '--decompile')
    ok = cli(path, *args, '--unroll', '5')
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout == selected['pseudocode'] and not ok.stderr
    for invalid in [('--unroll', '4'), ('--unroll', '65'), ('--llvm',)]:
        err = cli(path, *args, *invalid)
        assert err.returncode == 2 and not err.stdout and 'Traceback' not in err.stderr
    assert path.read_bytes() == original


def test_path_split_projection_and_cli(tmp_path):
    path = tmp_path / 'branch.so'
    path.write_bytes(image(183, 64, BRANCH_LOOP))
    with pytest.raises(ValueError, match='constant branch'):
        analyze(path, va=0x1100, unroll=2)
    report = analyze(path, va=0x1100, unroll=2, path_split=True)
    text = report['libraries'][0]['llvm_ir']
    assert 'br i1' in text
    assert fold(text, 0, 10) == 14
    assert fold(text, 1, 10) == 12
    ok = cli(path, '--va', '0x1100', '--unroll', '2', '--path-split', '--llvm')
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout == text and not ok.stderr
    bad = cli(path, '--va', '0x1100', '--path-split', '--llvm')
    assert bad.returncode == 2 and not bad.stdout and 'unroll' in bad.stderr


def test_path_split_native_and_pseudocode(tmp_path):
    pytest.importorskip('_karyo_native')
    path = tmp_path / 'branch.so'
    path.write_bytes(image(183, 64, BRANCH_LOOP))
    lib = analyze(path, va=0x1100, unroll=2, path_split=True, native=True, decompile=True)['libraries'][0]
    assert lib['native']['after']['block_count'] == 1
    assert '? ' in lib['pseudocode']
    assert 'return' in lib['pseudocode']


def test_explicit_native_missing_does_not_fall_back(package, monkeypatch):
    path, member = package
    monkeypatch.setitem(sys.modules, '_karyo_native', None)
    with pytest.raises(ValueError, match='_karyo_native'):
        analyze(path, member=member, va=0x1100, count=19, unroll=5, native=True)
    assert 'native' not in analyze(path, member=member, va=0x1100)['libraries'][0]


@pytest.mark.parametrize('args', [dict(native=True), dict(decompile=True), dict(unroll=1), dict(inline_depth=1),
                                  dict(arg_count=3), dict(unroll=1, path_split=True)])
def test_options_require_selector(package, args):
    with pytest.raises(ValueError, match='symbol or VA'):
        analyze(package[0], **args)


def test_extended_argument_registers():
    # add x0,x0,x2; ret
    a64 = read_elf(image(183, 64, bytes.fromhex('0000028b c0035fd6')), va=0x1100,
                   lift=True, arg_count=3)
    fn, = llvm.parse_assembly(a64['llvm_ir']).functions
    assert [arg.name for arg in fn.arguments] == ['x0', 'x1', 'x2']
    assert fold_many(a64['llvm_ir'], (3, 4, 5)) == 8
    with pytest.raises(ValueError, match='unknown input'):
        read_elf(image(183, 64, bytes.fromhex('0000028b c0035fd6')), va=0x1100, lift=True)

    # add r0,r0,r2; bx lr
    arm = read_elf(image(40, 32, bytes.fromhex('020080e0 1eff2fe1')), va=0x1100, mode='arm',
                   lift=True, arg_count=3)
    assert fold_many(arm['llvm_ir'], (3, 4, 5), bits=32) == 8
    with pytest.raises(ValueError, match='at most 4'):
        read_elf(image(40, 32, bytes.fromhex('020080e0 1eff2fe1')), va=0x1100, mode='arm',
                 lift=True, arg_count=5)


def test_native_extended_argument_registers():
    pytest.importorskip('_karyo_native')
    lib = read_elf(image(183, 64, bytes.fromhex('0000028b c0035fd6')), va=0x1100,
                   arg_count=3, native=True)
    assert lib['native']['triple'] == 'aarch64-linux-android'


def test_emit_android_elf_object():
    pytest.importorskip('_karyo_native')
    a64 = read_elf(image(183, 64, A64), va=0x1100, lift=True)
    obj = emit_android_object(a64['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == 2
    assert int.from_bytes(obj[18:20], 'little') == 183
    assert b'karyo_1100' in obj
    arm = read_elf(image(40, 32, ARM), va=0x1100, mode='arm', lift=True)
    obj = emit_android_object(arm['llvm_ir'])
    assert obj[:4] == b'\x7fELF' and obj[4] == 1
    assert int.from_bytes(obj[18:20], 'little') == 40


def test_emit_android_object_requires_native(monkeypatch):
    with pytest.raises(ValueError, match='string'):
        emit_android_object(None)
    monkeypatch.setitem(sys.modules, '_karyo_native', None)
    with pytest.raises(ValueError, match='_karyo_native'):
        emit_android_object('define i32 @f(i32 %a, i32 %b) { ret i32 %a }')


def test_native_vm_and_input_cfg(package):
    pytest.importorskip('_karyo_native')
    path, member = package
    result = cli(path, '--member', member, '--va', '0x1100', '--count', '19', '--unroll', '5', '--native')
    assert result.returncode == 0, result.stderr
    selected, other = json.loads(result.stdout)['libraries']
    assert 'native' not in other
    native = selected['native']
    assert native['before']['block_count'] == len(native['input_blocks']) == 17
    assert native['after']['block_count'] == 1
    assert native['after']['insn_count'] < native['before']['insn_count']
    assert sum(b['va'] == 0x1114 for b in native['input_blocks']) == 5
    assert 'br ' not in selected['llvm_ir']
    for a, b in [(0, 0), (17, 11), (2**64 - 1, 2), (2**63, 2**63)]:
        assert fold(selected['llvm_ir'], a, b) == ((a + b) % 2**64) ^ b


@pytest.mark.parametrize('code,mode,expected', [(A64, None, 7), (ARM, 'arm', 7), (THUMB, 'thumb', 4),
                                                  (CBZ, None, 7), (CSEL, None, 4)])
def test_native_abi_and_pseudocode(code, mode, expected):
    pytest.importorskip('_karyo_native')
    machine, bits = (40, 32) if mode else (183, 64)
    data = image(machine, bits, code)
    lib = read_elf(data, va=0x1100, mode=mode, native=True, decompile=True)
    assert lib['native']['triple'] in lib['llvm_ir'] and 'windows' not in lib['llvm_ir']
    assert 'return ' in lib['pseudocode']
    assert fold(lib['llvm_ir'], 3, 4, bits) == expected
    if code == CBZ:
        assert fold(lib['llvm_ir'], 0, 10) == 0
        assert len(lib['native']['dispatcher_candidates']) == 1


def test_readonly_global_constant_overlay():
    code = bytes.fromhex('08000090 008140b9 c0035fd6')
    data = bytearray(image(183, 64, code))
    data[0x80:0x84] = struct.pack('<I', 0x11223344)
    lib = read_elf(bytes(data), va=0x1100, lift=True, decompile=True)
    assert fold(lib['llvm_ir'], 0, 0) == 0x11223344
    assert '0x11223344' in lib['pseudocode']

    writable = bytearray(image(183, 64, code, flags=7))
    writable[0x80:0x84] = struct.pack('<I', 0x11223344)
    lib = read_elf(bytes(writable), va=0x1100, lift=True, decompile=True)
    assert fold(lib['llvm_ir'], 0, 0) == 0x11223344
    with pytest.raises(ValueError, match='relocated'):
        read_elf(add_rela(writable, 0x1080), va=0x1100, lift=True)

    store = bytes.fromhex('08000090 008100b9 c0035fd6')
    with pytest.raises(ValueError, match='stores to global'):
        read_elf(bytes(data[:0x100] + store + data[0x10c:]), va=0x1100, lift=True)


def test_writable_global_scratch_and_bss():
    # adrp x8, page; str w0, [x8,#0x80]; ldr w0, [x8,#0x80]; ret
    scratch = bytes.fromhex('08000090 008100b9 008140b9 c0035fd6')
    lib = read_elf(image(183, 64, scratch, flags=7), va=0x1100, lift=True, decompile=True)
    assert fold(lib['llvm_ir'], 0x11223344, 0) == 0x11223344

    # adrp x8, page; mov w1, #0x1234; str w1, [x8,#0x80]; ldr w0, [x8,#0x80]; ret
    constant = bytes.fromhex('08000090 81468252 018100b9 008140b9 c0035fd6')
    lib = read_elf(image(183, 64, constant, flags=7), va=0x1100, lift=True)
    assert fold(lib['llvm_ir'], 0, 0) == 0x1234

    # adrp x8, page; str w0, [x8,#0x118]; ldr w0, [x8,#0x118]; ret (BSS beyond filesz)
    bss = bytes.fromhex('08000090 001901b9 001941b9 c0035fd6')
    lib = read_elf(image(183, 64, bss, flags=7), va=0x1100, lift=True)
    assert fold(lib['llvm_ir'], 0x55667788, 0) == 0x55667788

    # adrp x8, page; strb w0, [x8,#0x80]; ldr w0, [x8,#0x80]; ret
    partial = bytes.fromhex('08000090 00010239 008140b9 c0035fd6')
    with pytest.raises(ValueError, match='partial prior store'):
        read_elf(image(183, 64, partial, flags=7), va=0x1100, lift=True)


# stp x29,x30,[sp,#-16]!; bl helper; ldp x29,x30,[sp],#16; ret; helper: add x0,x0,x1; ret
CALL = 'fd7bbfa9 03000094 fd7bc1a8 c0035fd6 '
HELPER = '0000018b c0035fd6'
# ARM32: push {r11,lr}; mov r11,sp; bl helper; pop {r11,pc}; helper: add r0,r1,r0; bx lr
ARM_CALL = '00482de9 0db0a0e1 000000eb 0088bde8 000081e0 1eff2fe1'
# Thumb: push {r7,lr}; mov r7,sp; bl helper; pop {r7,pc}; helper: add r0,r1; bx lr
THUMB_CALL = '80b5 6f46 00f001f8 80bd 0844 7047'


@pytest.mark.parametrize('body,depth,expected', [
    (CALL + HELPER, 1, 7),
    (CALL.replace('03000094', '04000094 03000094') + HELPER, 1, 11),  # two calls to the same helper
    (CALL + CALL + HELPER, 2, 7),
    (CALL + '400000b4 0000018b c0035fd6', 1, 7),  # conditional helper
])
def test_direct_call_contexts(body, depth, expected):
    data = image(183, 64, bytes.fromhex(body))
    lib = read_elf(data, va=0x1100, inline_depth=depth, decompile=True)
    assert fold(lib['llvm_ir'], 3, 4) == expected
    if '400000b4' in body:
        assert fold(lib['llvm_ir'], 0, 4) == 0
    with pytest.raises(ValueError, match='CALL|depth'):
        read_elf(data, va=0x1100, lift=True, inline_depth=depth - 1)


def test_constant_indirect_branch_and_call():
    # adrp x8,page; add x8,x8,#0x10c; br x8; mov x0,x1; ret
    branch = bytes.fromhex('08000090 08310491 00011fd6 e00301aa c0035fd6')
    lib = read_elf(image(183, 64, branch), va=0x1100, lift=True, decompile=True)
    assert fold(lib['llvm_ir'], 3, 4) == 4
    assert 'return ' in lib['pseudocode']

    # stp; adrp x8,page; add x8,x8,#0x118; blr x8; ldp; ret; helper: add x0,x0,x1; ret
    call = bytes.fromhex('fd7bbfa9 08000090 08610491 00013fd6 fd7bc1a8 c0035fd6 0000018b c0035fd6')
    lib = read_elf(image(183, 64, call), va=0x1100, inline_depth=1, decompile=True)
    assert fold(lib['llvm_ir'], 3, 4) == 7
    with pytest.raises(ValueError, match='CALLIND'):
        read_elf(image(183, 64, call), va=0x1100, lift=True)
    with pytest.raises(ValueError, match='BRANCHIND'):
        read_elf(image(183, 64, bytes.fromhex('00001fd6 c0035fd6')), va=0x1100, lift=True)
    with pytest.raises(ValueError, match='CALLIND'):
        read_elf(image(183, 64, bytes.fromhex('00003fd6 c0035fd6')), va=0x1100, inline_depth=1)


def test_inline_depth_extends_past_symbol_extent():
    # Thumb caller is exactly 10 bytes; helper sits after the symbol's declared size.
    code = bytes.fromhex('80b5 6f46 00f001f8 80bd 0844 7047')
    data = bytearray(image(40, 32, code, dynamic=True, sections=True))
    data[0xe8:0xec] = (10).to_bytes(4, 'little')  # demo st_size, caller only
    assert len(read_elf(bytes(data), symbol='demo', count=16)['instructions']) == 4
    with pytest.raises(ValueError, match='CALL|outside listing'):
        read_elf(bytes(data), symbol='demo', lift=True, count=16)
    lib = read_elf(bytes(data), symbol='demo', inline_depth=1, count=16)
    assert len(lib['instructions']) == 6
    assert fold(lib['llvm_ir'], 3, 4, 32) == 7


@pytest.mark.parametrize('machine,bits,mode,code,expected', [
    (40, 32, 'arm', ARM_CALL, 7),
    (40, 32, 'thumb', THUMB_CALL, 7),
])
def test_arm32_and_thumb_direct_calls(machine, bits, mode, code, expected):
    data = image(machine, bits, bytes.fromhex(code))
    lib = read_elf(data, va=0x1100, mode=mode, inline_depth=1, decompile=True)
    assert fold(lib['llvm_ir'], 3, 4, bits) == expected
    assert 'br i1' not in lib['llvm_ir']
    assert 'return ' in lib['pseudocode']
    with pytest.raises(ValueError, match='CALL|depth'):
        read_elf(data, va=0x1100, mode=mode, lift=True, inline_depth=0)


@pytest.mark.parametrize('body,reason', [
    (CALL + '1e0080d2 c0035fd6', 'return address'),
    (CALL + 'ff4300d1 c0035fd6', 'unbalanced stack'),
    (CALL + 'e0031eaa c0035fd6', 'symbolic address'),
    (CALL + '00000094 c0035fd6', 'depth'),
    (CALL, 'outside listing'),
    ('02000094 c0035fd6 ' + HELPER, 'return address'),  # caller did not save LR
    ('00003fd6 c0035fd6', 'CALLIND'),
])
def test_unresolved_calls_fail_closed(body, reason):
    with pytest.raises(ValueError, match=reason):
        read_elf(image(183, 64, bytes.fromhex(body)), va=0x1100, inline_depth=2)


@pytest.mark.parametrize('options', [dict(inline_depth=True), dict(inline_depth=-1), dict(inline_depth=9),
                                     dict(unroll=False), dict(native=1), dict(decompile='yes'),
                                     dict(arg_count=True), dict(arg_count=1), dict(arg_count=9)])
def test_invalid_advanced_options(options):
    with pytest.raises(ValueError):
        read_elf(image(183, 64, A64), va=0x1100, **options)
