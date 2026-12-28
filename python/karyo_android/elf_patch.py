"""Validate and apply raw patches to file-backed ELF ranges without executing code."""

import hashlib
import os
import stat
import tempfile
from io import BytesIO
from pathlib import Path

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile

from .elf import _segments


def _loads(data: bytes):
    if not isinstance(data, bytes) or data[:4] != b'\x7fELF' or data[5:7] != b'\x01\x01':
        raise ValueError('expected little-endian ELF')
    try:
        elf = ELFFile(BytesIO(data))
        loads, _ = _segments(elf, len(data))
    except (ELFError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError(f'invalid ELF: {exc}') from exc
    return loads


def _normalize(patches):
    try:
        items = list(patches)
    except TypeError as exc:
        raise ValueError('patches must be an iterable of (va, bytes)') from exc
    if len(items) > 4096:
        raise ValueError('too many ELF patches')
    result = []
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError('each ELF patch must be (va, bytes)')
        va, raw = item
        if type(va) is not int or va < 0:
            raise ValueError('patch VA must be a nonnegative integer')
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise ValueError('patch data must be bytes-like')
        raw = bytes(raw)
        if not raw:
            raise ValueError('empty ELF patch')
        if len(raw) > 1 << 20:
            raise ValueError('ELF patch too large')
        result.append((va, raw))
    return result


def _file_offset(loads, va: int, size: int, length: int) -> int:
    matches = [segment for segment in loads
               if segment['va'] <= va and va + size <= segment['va'] + segment['memsz']]
    if len(matches) != 1:
        raise ValueError(f'patch at {va:#x} is not uniquely mapped')
    segment = matches[0]
    if va + size > segment['va'] + segment['filesz']:
        raise ValueError(f'patch at {va:#x} targets zero-fill beyond filesz')
    offset = segment['offset'] + va - segment['va']
    if offset < 0 or offset + size > length:
        raise ValueError(f'patch at {va:#x} exceeds file extent')
    return offset


def _apply(data: bytes, patches):
    loads = _loads(data)
    mapped = []
    for va, raw in _normalize(patches):
        offset = _file_offset(loads, va, len(raw), len(data))
        mapped.append((va, offset, raw))
    mapped.sort(key=lambda item: item[1])
    for previous, current in zip(mapped, mapped[1:]):
        if previous[1] + len(previous[2]) > current[1]:
            raise ValueError('overlapping ELF patches')
    output = bytearray(data)
    records = []
    for va, offset, raw in mapped:
        before = data[offset:offset + len(raw)]
        output[offset:offset + len(raw)] = raw
        record = dict(va=va, file_offset=offset, size=len(raw), changed=before != raw)
        if len(raw) <= 32:
            record.update(before=before.hex(), after=raw.hex())
        records.append(record)
    return bytes(output), records


def patch_elf(data: bytes, patches) -> bytes:
    """Return a patched copy of little-endian ELF bytes; the input is not modified."""
    return _apply(data, patches)[0]


def write_patched_elf(source, output, patches, *, overwrite=False) -> dict:
    """Atomically write a patched copy and return hashes plus per-patch offsets."""
    source_path = Path(source)
    output_path = Path(output)
    if source_path.resolve() == output_path.resolve():
        raise ValueError('output path must differ from source path')
    if output_path.exists() and not overwrite:
        raise FileExistsError(f'output already exists: {output_path}')
    data = source_path.read_bytes()
    patched, records = _apply(data, patches)
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{output_path.name}.', suffix='.tmp',
                                             dir=str(output_path.parent))
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(patched)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, stat.S_IMODE(source_path.stat().st_mode))
        os.replace(temporary, output_path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return {
        'source': str(source_path),
        'output': str(output_path),
        'original_sha256': hashlib.sha256(data).hexdigest(),
        'patched_sha256': hashlib.sha256(patched).hexdigest(),
        'size': len(patched),
        'patches': records,
    }
