import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib
from zipfile import ZipFile

import pytest


def tiny_elf():
    # One 32-bit x86 PT_LOAD. File offset 0x60 maps to virtual address 0x2060.
    ident = b'\x7fELF\1\1\1' + bytes(9)
    hdr = struct.pack('<16sHHIIIIIHHHHHH', ident, 3, 3, 1, 0, 52, 0, 0, 52, 32, 1, 0, 0, 0)
    load = struct.pack('<8I', 1, 0, 0x2000, 0, 97, 97, 5, 4096)
    return (hdr + load).ljust(96, b'\x00') + b'\xc3'


def empty_dex():
    # Header and map list only, with no class definitions.
    data = bytearray(140)
    data[:8] = b'dex\n035\0'
    struct.pack_into('<3I', data, 32, len(data), 112, 0x12345678)
    struct.pack_into('<I', data, 52, 112)
    struct.pack_into('<3I', data, 104, 28, 112, 2)
    struct.pack_into('<HHIIHHII', data, 116, 0, 0, 1, 0, 0x1000, 0, 1, 112)
    data[12:32] = hashlib.sha1(data[32:]).digest()
    struct.pack_into('<I', data, 8, zlib.adler32(data[12:]))
    return bytes(data)


def cli(path, *args):
    return subprocess.run([sys.executable, '-m', 'karyo_android', str(path), *args],
                          capture_output=True, encoding='utf-8')


def test_multidex_and_library_by_content(tmp_path):
    path = tmp_path / 'sample.bin'
    with ZipFile(path, 'w') as apk:
        apk.writestr('classes2.dex', empty_dex())
        apk.writestr('classes.dex', empty_dex())
        apk.writestr('lib/x86/libdemo.so', tiny_elf())
    result = cli(path, '--member', 'lib/x86/libdemo.so', '--va', '0x2060')
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['kind'] == 'apk'
    assert [d['source'] for d in report['dex']] == ['classes.dex', 'classes2.dex']
    assert report['dex'][0]['classes'] == []
    lib, = report['libraries']
    assert lib['abi'] == 'x86'
    assert lib['instructions'][0]['mnemonic'] == 'ret'
    assert lib['instructions'][0]['va'] == 0x2060
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_input_fails_without_traceback(tmp_path):
    path = tmp_path / 'not-an-elf.so'
    path.write_bytes(b'not an ELF')
    result = cli(path)
    assert result.returncode == 2 and 'unsupported' in result.stderr.lower()
    assert 'Traceback' not in result.stderr
    assert not result.stdout


def apk_fixture(tmp_path, entries):
    path = tmp_path / 'demo.apk'
    with ZipFile(path, 'w', compression=8) as apk:
        for name, data in entries:
            apk.writestr(name, data)
    return path


def metadata(version=29):
    # Just the common prefix and padding, not a full Unity metadata file.
    return struct.pack('<4I', 0xFAB11BAF, version, 256, 0) + bytes(240)


UNITY_LIB = 'lib/x86/libil2cpp.so'
META = 'assets/bin/Data/Managed/Metadata/global-metadata.dat'


@pytest.mark.parametrize(('sidecars', 'expected'), [
    ([], 'missing'),
    ([(META, metadata())], 'header_recognized'),
    ([(META, metadata(500))], 'unknown_version'),
    ([(META, b'not metadata')], 'invalid_header'),
    ([(META, metadata()[:16])], 'invalid_header'),
    ([(META, metadata()), ('assets/other/global-metadata.dat', metadata())], 'ambiguous'),
])
def test_unity_does_not_guess_metadata(tmp_path, sidecars, expected):
    from karyo_android import analyze
    path = apk_fixture(tmp_path, [(UNITY_LIB, tiny_elf()), *sidecars])
    entry, = analyze(path)['il2cpp']
    assert entry['library'] == UNITY_LIB and entry['status'] == expected
    if expected == 'header_recognized':
        assert entry['metadata'] == META and entry['version'] == 29
    if expected == 'ambiguous':
        assert len(entry['candidates']) == 2 and 'metadata' not in entry


def test_explicit_sidecar(tmp_path):
    from karyo_android import analyze
    lib = tmp_path / 'libil2cpp.so'
    lib.write_bytes(tiny_elf())
    meta = tmp_path / 'global-metadata.dat'
    meta.write_bytes(metadata(24))
    assert analyze(lib)['il2cpp'][0]['status'] == 'missing'
    assert analyze(lib, metadata=meta)['il2cpp'][0]['version'] == 24


def test_abi_mismatch_not_silently_relabelled(tmp_path):
    from karyo_android import analyze
    path = apk_fixture(tmp_path, [('lib/arm64-v8a/demo.so', tiny_elf())])
    with pytest.raises(ValueError, match='ABI'):
        analyze(path)


def test_dex_only_and_numerical_order(tmp_path):
    from karyo_android import analyze
    path = apk_fixture(tmp_path, [('classes10.dex', empty_dex()), ('classes2.dex', empty_dex()),
                                  ('classes.dex', empty_dex()), ('assets/other.dex', b'ignored')])
    report = analyze(path)
    assert report['libraries'] == []
    assert [d['source'] for d in report['dex']] == ['classes.dex', 'classes2.dex', 'classes10.dex']
    standalone = tmp_path / 'renamed.file'
    standalone.write_bytes(empty_dex())
    assert analyze(standalone)['kind'] == 'dex'
    with pytest.raises(ValueError):
        analyze(standalone, va=123)


def test_limits_and_duplicates(tmp_path):
    from karyo_android import analyze, Limits
    path = apk_fixture(tmp_path, [('classes.dex', empty_dex()), ('classes2.dex', empty_dex())])
    for limits in (Limits(max_entries=1), Limits(max_member_bytes=100), Limits(max_total_bytes=200)):
        with pytest.raises(ValueError, match='limit'):
            analyze(path, limits=limits)
    with pytest.warns(UserWarning, match='Duplicate'):
        path = apk_fixture(tmp_path, [('classes.dex', empty_dex())] * 2)
    with pytest.raises(ValueError, match='duplicate'):
        analyze(path)


def test_ambiguous_disassembly_and_wrong_member(tmp_path):
    from karyo_android import analyze
    path = apk_fixture(tmp_path, [(UNITY_LIB, tiny_elf()), ('lib/x86/other.so', tiny_elf())])
    with pytest.raises(ValueError, match='member'):
        analyze(path, va=0x2060)
    with pytest.raises(ValueError, match='member'):
        analyze(path, member='wrong.so', va=0x2060)
    libs = analyze(path, member=UNITY_LIB, va=0x2060)['libraries']
    assert [lib['source'] for lib in libs if lib['instructions']] == [UNITY_LIB]


@pytest.mark.parametrize('raw', [b'PK\x03\x04truncated', b'\x7fELF', b'dex\n038\0'])
def test_cli_rejects_truncation(tmp_path, raw):
    path = tmp_path / 'bad'
    path.write_bytes(raw)
    result = cli(path)
    assert result.returncode == 2 and 'Traceback' not in result.stderr and result.stderr


def test_options_and_limits(tmp_path):
    from karyo_android import analyze, Limits
    path = tmp_path / 'sample'
    path.write_bytes(tiny_elf())
    with pytest.raises(ValueError, match='limit'):
        analyze(path, limits=Limits(max_total_bytes=33))
    for options in [dict(va=1, symbol='foo'), dict(mode='thumb'), dict(count=0), dict(member='a.so')]:
        with pytest.raises(ValueError):
            analyze(path, **options)
    with pytest.raises(ValueError):
        Limits(max_entries=-1)


def test_sectionless_report_explains_missing_symbols(tmp_path):
    from karyo_android import analyze
    path = tmp_path / 'sample.so'
    path.write_bytes(tiny_elf())
    report = analyze(path, va=0x2060)
    assert any('dynamic symbol' in msg for msg in report['warnings'])
    assert report['libraries'][0]['instructions'][0]['file_offset'] == 0x60


def test_disassembly_member_needs_a_target(tmp_path):
    from karyo_android import analyze
    path = apk_fixture(tmp_path, [(UNITY_LIB, tiny_elf())])
    with pytest.raises(ValueError, match='member'):
        analyze(path, member=UNITY_LIB)


def test_llvm_selection_before_optional_imports(tmp_path):
    from karyo_android import analyze
    path = tmp_path / 'test.so'
    path.write_bytes(tiny_elf())
    assert 'llvm_ir' not in analyze(path, va=0x2060)['libraries'][0]
    with pytest.raises(ValueError, match='requires'):
        analyze(path, lift=True)
    with pytest.raises(ValueError, match='ARM'):
        analyze(path, va=0x2060, lift=True)
    result = cli(path, '--llvm')
    assert result.returncode == 2 and 'requires' in result.stderr and not result.stdout


def test_unsupported_abi_does_not_hide_dex(tmp_path):
    from karyo_android import analyze
    path = apk_fixture(tmp_path, [('lib/mips/other.so', b'ignored'), ('classes.dex', empty_dex())])
    report = analyze(path)
    assert report['libraries'] == [] and report['dex'][0]['version'] == '035'
    assert 'mips' in report['warnings'][0]


def test_duplicate_and_noncanonical_names_are_rejected(tmp_path):
    from karyo_android import analyze
    for name in ['lib/../oops.so', '../classes.dex', 'assets//file', '/rooted']:
        with pytest.raises(ValueError, match='member'):
            analyze(apk_fixture(tmp_path, [('classes.dex', empty_dex()), (name, b'')]))


@pytest.mark.skipif(os.name != 'nt', reason='Windows convenience launcher')
def test_launcher_from_different_directory(tmp_path):
    path = tmp_path / 'demo file.so'
    path.write_bytes(tiny_elf())
    launcher = Path(__file__).resolve().parents[2] / 'karyo-android.cmd'
    result = subprocess.run(['cmd', '/d', '/c', str(launcher), path.name, '--va', '0x2060'],
                            capture_output=True, cwd=tmp_path, env={k: v for k, v in os.environ.items()
                                                                if k != 'PYTHONPATH'})
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['libraries'][0]['instructions'][0]['mnemonic'] == 'ret'
