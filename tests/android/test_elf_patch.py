"""Raw ELF patch validation and atomic output checks."""

import hashlib
import zipfile

import pytest

from karyo_android import patch_elf, replace_apk_library, write_patched_elf
from test_elf import image


CODE = bytes.fromhex('2000000b c0035fd6')


def test_patch_elf_rewrites_file_backed_range():
    data = image(183, 64, CODE)
    patch = bytes.fromhex('4000008b')
    patched = patch_elf(data, [(0x1100, patch)])
    assert patched[:4] == b'\x7fELF' and patched != data
    assert patched[0x100:0x104] == patch
    assert data[0x100:0x104] == CODE[:4]
    assert patch_elf(data, []) == data


@pytest.mark.parametrize('patches,reason', [
    ([(0x2000, b'\0')], 'not uniquely mapped'),
    ([(0x1110, b'\0')], 'zero-fill'),
    ([(0x1100, b''), (0x1100, b'\0')], 'empty'),
    ([(0x1100, b'AB'), (0x1101, b'C')], 'overlapping'),
    ([(True, b'\0')], 'nonnegative'),
    ([(0x1100, 'AB')], 'bytes-like'),
])
def test_patch_elf_rejects_invalid_ranges(patches, reason):
    data = image(183, 64, CODE)
    with pytest.raises(ValueError, match=reason):
        patch_elf(data, patches)


def test_patch_elf_rejects_bss_target():
    data = image(183, 64, CODE)
    bss = 0x1000 + 256 + len(CODE) + 8
    with pytest.raises(ValueError, match='zero-fill'):
        patch_elf(data, [(bss, b'\0\0\0\0')])


def test_write_patched_elf_is_atomic_and_preserves_source(tmp_path):
    source = tmp_path / 'libdemo.so'
    output = tmp_path / 'libdemo.patched.so'
    source.write_bytes(image(183, 64, CODE))
    patch = bytes.fromhex('4000008b')
    report = write_patched_elf(source, output, [(0x1100, patch)])
    assert output.read_bytes()[0x100:0x104] == patch
    assert source.read_bytes()[0x100:0x104] == CODE[:4]
    assert report['original_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report['patched_sha256'] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert report['patches'] == [dict(va=0x1100, file_offset=0x100, size=4, changed=True,
                                      before=CODE[:4].hex(), after=patch.hex())]
    assert sorted(path.name for path in tmp_path.iterdir()) == ['libdemo.patched.so', 'libdemo.so']

    with pytest.raises(FileExistsError, match='already exists'):
        write_patched_elf(source, output, [(0x1100, patch)])
    write_patched_elf(source, output, [(0x1100, patch)], overwrite=True)
    with pytest.raises(ValueError, match='differ'):
        write_patched_elf(source, source, [(0x1100, patch)])


def test_replace_apk_library_is_atomic_and_preserves_entries(tmp_path):
    source = tmp_path / 'demo.apk'
    output = tmp_path / 'demo.patched.apk'
    member = 'lib/arm64-v8a/libdemo.so'
    original = image(183, 64, CODE)
    patch = bytes.fromhex('4000008b')
    with zipfile.ZipFile(source, 'w') as archive:
        archive.comment = b'apk-comment'
        archive.writestr('AndroidManifest.xml', b'manifest')
        archive.writestr(member, original, compress_type=zipfile.ZIP_STORED)
        archive.writestr('assets/data.bin', b'untouched')

    report = replace_apk_library(source, output, member, [(0x1100, patch)],
                                 compression=zipfile.ZIP_STORED)
    assert report['original_apk_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report['patched_apk_sha256'] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert report['original_library_sha256'] == hashlib.sha256(original).hexdigest()
    assert report['patches'][0]['file_offset'] == 0x100
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist() == ['AndroidManifest.xml', member, 'assets/data.bin']
        assert archive.comment == b'apk-comment'
        assert archive.read(member)[0x100:0x104] == patch
        assert archive.read('AndroidManifest.xml') == b'manifest'
        assert archive.read('assets/data.bin') == b'untouched'
    assert source.read_bytes()[0:4] == b'PK\x03\x04'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['demo.apk', 'demo.patched.apk']

    with pytest.raises(FileExistsError, match='already exists'):
        replace_apk_library(source, output, member, [(0x1100, patch)])
    replace_apk_library(source, output, member, [(0x1100, patch)],
                        overwrite=True, compression=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(output) as archive:
        assert archive.getinfo(member).compress_type == zipfile.ZIP_DEFLATED
    with pytest.raises(ValueError, match='differ'):
        replace_apk_library(source, source, member, [(0x1100, patch)])
    with pytest.raises(ValueError, match='not found'):
        replace_apk_library(source, output, 'lib/missing.so', [], overwrite=True)
    with pytest.raises(ValueError, match='overlapping'):
        replace_apk_library(source, output, member, [(0x1100, b'AB'), (0x1101, b'C')], overwrite=True)
