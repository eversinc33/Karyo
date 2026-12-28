import hashlib
import struct
import zlib

import pytest

from karyo_android.dex import read_dex


def _seal(buf):
    buf[12:32] = hashlib.sha1(buf[32:]).digest()
    struct.pack_into('<I', buf, 8, zlib.adler32(buf[12:]))
    return bytes(buf)


def _fixture(version='035', empty=False, *, name=b'f', name_units=1, body=None):
    buf = bytearray(112)
    buf[:8] = b'dex\n' + version.encode() + b'\0'
    sections = [(0, 1, 0)]
    if not empty:
        strings = [b'I', b'LA;', b'Ljava/lang/Object;', b'V', b'VI', name, b'z']
        sections.extend([(1, 7, 112), (2, 4, 140), (3, 2, 156), (5, 4, 180), (6, 1, 212)])
        for kind, count, off in sections[1:]:
            struct.pack_into('<II', buf, 48 + kind * 8, count, off)
        buf.extend(bytes(28))
        buf.extend(struct.pack('<4I', 0, 1, 2, 3))
        buf.extend(struct.pack('<6I', 3, 3, 0, 4, 3, 244))
        # Two overloads, an undeclared reference on A, and an external reference.
        for method in [(1, 0, 5), (1, 1, 5), (1, 0, 6), (2, 0, 6)]:
            buf.extend(struct.pack('<HHI', *method))
        buf.extend(struct.pack('<8I', 1, 1, 2, 0, 0xffffffff, 0, 0, 0))
    start = len(buf)
    if not empty:
        sections.extend([(0x1001, 1, start), (0x2002, len(strings), start + 6)])
        buf.extend(struct.pack('<IH', 1, 0))
        for i, text in enumerate(strings):
            struct.pack_into('<I', buf, 112 + 4 * i, len(buf))
            buf.extend(bytes([name_units if i == 5 else len(text)]) + text + b'\0')
        if body is None:
            # Native direct and virtual methods. Each list resets its delta accumulator.
            body = bytes([0, 0, 1, 1, 1, 0x89, 2, 0, 0, 0x81, 2, 0])
        if body:
            sections.append((0x2000, 1, len(buf)))
            struct.pack_into('<I', buf, 236, len(buf))
            buf.extend(body)
        buf.extend(bytes(-len(buf) % 4))
    sections.append((0x1000, 1, len(buf)))
    struct.pack_into('<I', buf, 52, len(buf))
    buf.extend(struct.pack('<I', len(sections)))
    for kind, count, off in sections:
        buf.extend(struct.pack('<HHII', kind, 0, count, off))
    struct.pack_into('<3I', buf, 32, len(buf), 112, 0x12345678)
    struct.pack_into('<II', buf, 104, len(buf) - start, start)
    return _seal(buf)


@pytest.mark.parametrize('version', ['035', '037', '038', '039', '040'])
def test_overloads_and_references(version):
    result = read_dex(_fixture(version))
    assert result['version'] == version
    assert result['classes'] == ['LA;']
    assert sorted(result['methods'], key=lambda m: m['descriptor']) == [
        {'class': 'LA;', 'name': 'f', 'descriptor': '()V'},
        {'class': 'LA;', 'name': 'f', 'descriptor': '(I)V'},
    ]


def test_method_deltas_and_mutf8():
    body = bytes([0, 0, 0, 2, 1, 0x81, 2, 0, 1, 0x81, 2, 0])
    result = read_dex(_fixture(name=b'f\xed\xa0\x80\xed\xb0\x80', name_units=3, body=body))
    assert [(m['name'], m['descriptor']) for m in result['methods']] == [
        ('f\U00010000', '(I)V'), ('z', '()V'),
    ]


def test_no_class_data():
    assert read_dex(_fixture(body=b'')) == {'version': '035', 'classes': ['LA;'], 'methods': []}


def test_empty_index():
    assert read_dex(_fixture(empty=True)) == {'version': '035', 'classes': [], 'methods': []}


@pytest.mark.parametrize('offset, value', [
    (32, 112), (36, 120), (40, 0x78563412), (52, 0), (56, 0xffffffff),
    (60, 108), (112, 0xffffffff), (140, 7), (176, 245), (184, 7),
    (212, 0), (236, 1), (244, 0xffffffff), (250, 42),
])
def test_bad_structure(offset, value):
    buf = bytearray(_fixture())
    struct.pack_into('<I', buf, offset, value)
    with pytest.raises(ValueError):
        read_dex(_seal(buf))


@pytest.mark.parametrize('delta', [0, 3, 4, 0xffffffff])
def test_duplicate_foreign_invalid_or_overflowing_method(delta):
    buf = bytearray(_fixture())
    pos = struct.unpack_from('<I', buf, 236)[0] + 4
    if delta == 0xffffffff:
        buf[pos:pos + 5] = b'\xff' * 5
    else:
        buf[pos] = delta
    with pytest.raises(ValueError):
        read_dex(_seal(buf))


def test_unsupported_and_truncated():
    bad_checksum = bytearray(_fixture())
    bad_checksum[8] ^= 1
    for data in (b'', _fixture('036'), _fixture('041'), _fixture()[:-1], bytes(bad_checksum),
                 _fixture(name=b'\xff'), _fixture(name=b'\xf0\x90\x80\x80')):
        with pytest.raises(ValueError):
            read_dex(data)
