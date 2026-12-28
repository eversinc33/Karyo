"""Read the definition index of a standalone, little-endian Android DEX."""

import hashlib
import struct
import zlib


_VERSIONS = {b'035', b'037', b'038', b'039', b'040'}
_WIDTHS = (112, 4, 4, 12, 8, 8, 32, 4, 8)
_MAX_TEXT = 16 << 20


def _check(condition, what):
    if not condition:
        raise ValueError(f'invalid or oversized DEX {what}')


def _uleb(data, pos, end):
    result = 0
    for shift in range(0, 35, 7):
        _check(pos < end, 'truncated ULEB128')
        byte = data[pos]
        pos += 1
        result |= (byte & 127) << shift
        if byte < 128:
            _check(result <= 0xffffffff, 'ULEB128 overflow')
            return result, pos
    raise ValueError('invalid DEX ULEB128')


def _sections(data):
    size, header, endian, link_size, link, map_off = struct.unpack_from('<6I', data, 32)
    _check(size == len(data) and header == 112 and endian == 0x12345678, 'header')
    _check((not link_size and not link) or (link_size and 112 <= link <= size - link_size), 'link')
    data_size, start = struct.unpack_from('<II', data, 104)
    _check(112 <= start and start % 4 == 0 and start + data_size <= size, 'data area')
    end = start + data_size
    _check(start <= map_off <= end - 4 and map_off % 4 == 0, 'map offset')
    count, = struct.unpack_from('<I', data, map_off)
    _check(2 <= count <= 64 and map_off + 4 + 12 * count <= end, 'map length')

    # Walk backwards so each section has a hard upper bound at the next one.
    sections = {}
    limit = end
    for i in reversed(range(count)):
        kind, _, n, off = struct.unpack_from('<HHII', data, map_off + 4 + 12 * i)
        _check(kind not in sections and 0 < n <= limit - off, 'map entry')
        if kind < len(_WIDTHS):
            bound = min(start, limit) if kind <= 6 else limit
            _check(off % 4 == 0 and off + n * _WIDTHS[kind] <= bound, 'ID table')
        else:
            _check(off >= start, 'data section')
        sections[kind] = (n, off, limit)
        limit = off
    _check(sections.get(0, ())[:2] == (1, 0), 'header map')
    _check(sections.get(0x1000, ())[:2] == (1, map_off), 'map location')
    _check(map_off + 4 + count * 12 <= sections[0x1000][2], 'map overlap')
    for kind in range(1, 7):
        n, off, _ = sections.setdefault(kind, (0, 0, 0))
        _check((n, off) == struct.unpack_from('<II', data, 48 + 8 * kind), 'ID map')
        _check(n <= (500_000 if kind == 1 else 65536), 'ID count')
    _check(sections.get(0x2002, (0,))[0] == sections[1][0], 'string count')
    return sections


def _strings(data, sections):
    n, base, _ = sections[1]
    _, start, end = sections.get(0x2002, (0, 0, 0))
    remaining = _MAX_TEXT
    strings = []
    previous = None
    for i in range(n):
        off, = struct.unpack_from('<I', data, base + 4 * i)
        _check(start <= off < end, 'string offset')
        units, pos = _uleb(data, off, end)
        _check(units <= min(remaining, 1 << 20), 'string size')
        stop = data.find(b'\0', pos, min(end, pos + 3 * units + 1))
        _check(stop >= pos, 'string terminator')
        # MUTF-8 encodes NUL specially and supplementary characters as surrogate pairs.
        raw = data[pos:stop].replace(b'\xc0\x80', b'\0')
        text = raw.decode('utf-8', 'surrogatepass')
        _check(len(text) == units and not any(b >= 0xf0 for b in raw), 'MUTF-8')
        # DEX sorts by UTF-16 code units, before combining surrogate pairs.
        _check(previous is None or previous < text, 'string ID order')
        previous = text
        if b'\xed' in raw:
            text = text.encode('utf-16le', 'surrogatepass').decode('utf-16le', 'surrogatepass')
        strings.append(text)
        remaining -= units
    return strings


def _is_class(text):
    return len(text) > 2 and text.startswith('L') and text.endswith(';')


def _types(data, sections, strings):
    n, base, _ = sections[2]
    types = []
    previous = -1
    for i in range(n):
        idx, = struct.unpack_from('<I', data, base + 4 * i)
        _check(previous < idx < len(strings), 'type index')
        previous = idx
        text = strings[idx]
        element = text.lstrip('[')
        _check(len(text) - len(element) <= 255, 'array dimensions')
        if _is_class(element):
            name = element[1:-1]
            _check(not any(c in name for c in '.;[\0') and not name.startswith('/')
                   and not name.endswith('/') and '//' not in name, 'class name')
        else:
            _check(text == 'V' or (len(element) == 1 and element in 'BCDFIJSZ'), 'type')
        types.append(text)
    return types


def _index(data, sections):
    strings = _strings(data, sections)
    types = _types(data, sections, strings)
    remaining = _MAX_TEXT

    def consume(length):
        nonlocal remaining
        remaining -= length
        _check(remaining >= 0, 'expanded index')

    def type_list(off, interfaces=False):
        if not off:
            return []
        _, start, end = sections.get(0x1001, (0, 0, 0))
        _check(start <= off <= end - 4 and off % 4 == 0, 'type list offset')
        n, = struct.unpack_from('<I', data, off)
        _check(n <= 65535 and off + 4 + 2 * n <= end, 'type list length')
        items = []
        for i in range(n):
            idx, = struct.unpack_from('<H', data, off + 4 + i * 2)
            _check(idx < len(types) and types[idx] != 'V', 'type list entry')
            item = types[idx]
            _check(not interfaces or _is_class(item), 'interface type')
            consume(len(item))
            items.append(item)
        return items

    protos = []
    n, base, _ = sections[3]
    for i in range(n):
        shorty, ret, off = struct.unpack_from('<III', data, base + 12 * i)
        _check(shorty < len(strings) and ret < len(types), 'prototype')
        args = type_list(off)
        consume(2 + len(types[ret]))
        expected = ''.join('L' if t[0] == '[' else t[0] for t in [types[ret], *args])
        _check(strings[shorty] == expected, 'shorty descriptor')
        protos.append('(' + ''.join(args) + ')' + types[ret])

    members = {4: [], 5: []}
    for kind, entries in members.items():
        n, base, _ = sections[kind]
        last_id = (-1, -1, -1)
        for i in range(n):
            owner, sig, name = struct.unpack_from('<HHI', data, base + 8 * i)
            _check(owner < len(types) and name < len(strings) and strings[name], 'member ID')
            _check(last_id < (owner, name, sig), 'member ID order')
            last_id = (owner, name, sig)
            _check(types[owner][0] in 'L[', 'member declaring type')
            if kind == 4:
                _check(sig < len(types) and types[sig] != 'V', 'field type')
            else:
                _check(sig < len(protos), 'method prototype')
            entries.append((owner, sig, name))

    classes, methods = [], []
    seen_classes = set()
    seen_members = {4: set(), 5: set()}
    n, base, _ = sections[6]
    data_count, start, end = sections.get(0x2000, (0, 0, 0))
    spans = {}
    for i in range(n):
        owner, _, parent, interfaces, source, _, pos, _ = struct.unpack_from('<8I', data, base + 32 * i)
        _check(owner < len(types) and _is_class(types[owner]) and owner not in seen_classes, 'class ID')
        _check(parent == 0xffffffff or (parent < len(types) and _is_class(types[parent])), 'superclass')
        _check(source == 0xffffffff or source < len(strings), 'source index')
        type_list(interfaces, interfaces=True)
        seen_classes.add(owner)
        classes.append(types[owner])
        if not pos:
            continue
        _check(start <= pos < end and pos not in spans, 'class data offset')
        record = pos
        counts = []
        for _ in range(4):
            count, pos = _uleb(data, pos, end)
            counts.append(count)
        # static fields, instance fields, direct methods, virtual methods
        for kind, count in zip((4, 4, 5, 5), counts):
            idx = 0
            _check(count <= len(members[kind]), 'member count')
            for _ in range(count):
                delta, pos = _uleb(data, pos, end)
                idx += delta
                _check(idx < len(members[kind]) and idx not in seen_members[kind], 'member delta')
                seen_members[kind].add(idx)
                declaring, sig, name = members[kind][idx]
                _check(declaring == owner, 'member owner')
                _, pos = _uleb(data, pos, end)  # access flags
                if kind == 5:
                    code, pos = _uleb(data, pos, end)
                    if code:
                        _, lo, hi = sections.get(0x2001, (0, 0, 0))
                        _check(lo <= code <= hi - 16 and code % 4 == 0, 'code offset')
                    consume(len(types[owner]) + len(strings[name]) + len(protos[sig]))
                    methods.append({'class': types[owner], 'name': strings[name], 'descriptor': protos[sig]})
        spans[record] = pos
    _check(len(spans) == data_count, 'class data count')
    for record, stop in sorted(spans.items()):
        _check(record >= start, 'class data overlap')
        start = stop
    return classes, methods


def read_dex(data: bytes) -> dict:
    """Index definitions, not references. Does not verify bytecode or annotations."""
    if not isinstance(data, bytes) or len(data) < 112 or data[:4] != b'dex\n' or data[7] != 0:
        raise ValueError('invalid DEX header')
    if data[4:7] not in _VERSIONS:
        raise ValueError('unsupported DEX version')
    sections = _sections(data)
    view = memoryview(data)
    _check(zlib.adler32(view[12:]) == struct.unpack_from('<I', data, 8)[0], 'checksum')
    _check(hashlib.sha1(view[32:], usedforsecurity=False).digest() == data[12:32], 'signature')
    classes, methods = _index(data, sections)
    return {'version': data[4:7].decode('ascii'), 'classes': classes, 'methods': methods}
