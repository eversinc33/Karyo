"""Read-only Android file and package inspection. APK members never leave memory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import BinaryIO
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
import zlib

_DEX = re.compile(r'classes([1-9][0-9]{0,8})?\.dex')
_LIBRARY = re.compile(r'lib/([^/\\]+)/([^/\\]+\.so)')
_ABIS = {'armeabi-v7a', 'arm64-v8a', 'x86', 'x86_64'}
_UNITY = 'libil2cpp.so'
_METADATA = 'global-metadata.dat'


@dataclass(frozen=True)
class Limits:
    """Caps on archive entries, individual inputs and total selected bytes."""

    max_entries: int = 65_535
    max_member_bytes: int = 256 * 1024**2
    max_total_bytes: int = 512 * 1024**2

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')


def _check_size(name: str, size: int, limits: Limits, total: int) -> int:
    if size > limits.max_member_bytes or size + total > limits.max_total_bytes:
        raise ValueError(f'{name}: input size limit exceeded')
    return size + total


def _read_file(stream: BinaryIO, limits: Limits, total: int = 0) -> bytes:
    size = stream.seek(0, 2)
    _check_size(str(stream.name), size, limits, total)
    stream.seek(0)
    data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError(f'{stream.name}: file changed while reading')
    return data


def _metadata_header(name: str, data: bytes) -> dict:
    # Only validate the shared prefix, not the version-specific tables or build identity.
    result = {'metadata': name, 'status': 'invalid_header'}
    if len(data) < 16:
        return result
    magic, version, offset, size = struct.unpack_from('<4I', data)
    if magic != 0xFAB11BAF or offset < 16 or offset % 4 or offset + size > len(data):
        return result
    result['version'] = version
    known = {16, 19, 20, 21, 22, 23, 24, 27, 29, 31}
    result['status'] = 'header_recognized' if version in known else 'unknown_version'
    return result


def _dex(source: str, data: bytes) -> dict:
    from .dex import read_dex
    try:
        return {'source': source, **read_dex(data)}
    except ValueError as exc:
        raise ValueError(f'{source}: {exc}') from exc


def _library(source: str, data: bytes, selection: dict) -> dict:
    from .elf import read_elf
    try:
        return {'source': source, **read_elf(data, **selection)}
    except ValueError as exc:
        raise ValueError(f'{source}: {exc}') from exc


def _unpack(archive: ZipFile, entry: ZipInfo) -> bytes:
    if entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or entry.flag_bits & 1:
        raise ValueError(f'{entry.filename}: unsupported APK compression or encrypted member')
    with archive.open(entry) as stream:
        data = stream.read(entry.file_size + 1)
    if len(data) != entry.file_size:
        raise ValueError(f'{entry.filename}: truncated APK member')
    return data


def _apk(archive: ZipFile, report: dict, limits: Limits, member: str | None, selection: dict):
    if len(archive.infolist()) > limits.max_entries:
        raise ValueError('APK entry count limit exceeded')
    dex, libs, candidates = [], {}, []
    seen = set()
    total = 0
    for entry in archive.infolist():
        name = entry.filename
        if entry.is_dir():
            continue
        if entry.orig_filename != name or '\\' in name or any(p in ('', '.', '..') for p in name.split('/')):
            raise ValueError(f'non-canonical APK member name: {name!r}')
        if name in seen:
            raise ValueError(f'duplicate APK member: {name}')
        seen.add(name)
        if match := _DEX.fullmatch(name):
            dex.append((int(match[1] or 1), entry))
        elif match := _LIBRARY.fullmatch(name):
            if match[1] not in _ABIS:
                report['warnings'].append(f'{name}: skipped unsupported ABI directory')
                continue
            libs[name] = (match[1], entry)
        elif name.rsplit('/', 1)[-1] == _METADATA:
            candidates.append(entry)
        else:
            continue
        total = _check_size(name, entry.file_size, limits, total)

    if not dex and not libs:
        raise ValueError('no supported root DEX or lib/<abi>/*.so in APK')
    if member is not None and member not in libs:
        raise ValueError('member must name an existing supported APK library')
    if selection and member is None:
        if len(libs) != 1:
            raise ValueError('select one native library using member for disassembly')
        member = next(iter(libs))
    for _, entry in sorted(dex, key=lambda pair: (pair[0], pair[1].filename)):
        report['dex'].append(_dex(entry.filename, _unpack(archive, entry)))

    unity = [name for name in libs if name.endswith('/' + _UNITY)]
    if candidates and not unity:
        report['warnings'].append('metadata found without a supported libil2cpp.so')
    elif unity:
        if not candidates:
            metadata = {'status': 'missing'}
        elif len(candidates) > 1:
            metadata = {'status': 'ambiguous', 'candidates': sorted(e.filename for e in candidates)}
        else:
            metadata = _metadata_header(candidates[0].filename, _unpack(archive, candidates[0]))
        for name in sorted(unity):
            report['il2cpp'].append({'library': name, **metadata})

    for name, (abi, entry) in sorted(libs.items()):
        lib = _library(name, _unpack(archive, entry), selection if name == member else {})
        if lib['abi'] != abi:
            raise ValueError(f"{name}: expected ABI {abi}, ELF has {lib['abi']}")
        report['libraries'].append(lib)


def analyze(path: str | Path, *, metadata: str | Path | None = None, member: str | None = None,
            symbol: str | None = None, va: int | None = None, mode: str | None = None,
            count: int = 16, lift: bool = False, unroll: int = 0, native: bool = False,
            decompile: bool = False, inline_depth: int = 0, arg_count: int = 2, path_split: bool = False,
            smt: bool = False,
            limits: Limits = Limits()) -> dict:
    """Index one APK, standard DEX or ELF shared library, optionally listing instructions.

    VA is a link-time virtual address, not a file offset. A member selects which
    APK library to disassemble without discarding the other libraries' indexes.
    Set lift=True to include LLVM IR for the selected ARM function. Optional
    unroll, path splitting, local call inlining, extra argument registers, native
    analysis and integer pseudocode also imply ARM lifting.
    """
    from .projection import wants_projection
    lift = wants_projection(lift, unroll, native, decompile, inline_depth, arg_count, path_split, smt)
    if type(count) is not int or not 1 <= count <= 4096:
        raise ValueError('count must be in 1..4096')
    if symbol is not None and (not symbol or va is not None):
        raise ValueError('use a nonempty symbol or a VA, not both')
    if va is not None and (type(va) is not int or va < 0):
        raise ValueError('va must be a nonnegative integer')
    selection = {}
    if symbol is not None or va is not None:
        selection = dict(symbol=symbol, va=va, mode=mode, count=count, lift=lift,
                         unroll=unroll, native=native, decompile=decompile, inline_depth=inline_depth,
                         arg_count=arg_count, path_split=path_split, smt=smt)
    elif lift:
        raise ValueError('LLVM lifting requires a symbol or VA')
    elif mode is not None or member is not None:
        raise ValueError('mode or member requires a symbol or VA')

    source = Path(path)
    report = dict(source=str(source), libraries=[], dex=[], il2cpp=[], warnings=[])
    with source.open('rb') as stream:
        magic = stream.read(4)
        stream.seek(0)
        if member is not None and magic != b'PK\x03\x04':
            raise ValueError('member requires an APK')
        if metadata is not None and magic != b'\x7fELF':
            raise ValueError('explicit metadata requires a standalone ELF')
        if magic == b'PK\x03\x04':
            report['kind'] = 'apk'
            try:
                with ZipFile(stream) as archive:
                    _apk(archive, report, limits, member, selection)
            except (BadZipFile, NotImplementedError, EOFError, zlib.error) as exc:
                raise ValueError(f'invalid or unsupported APK: {exc}') from exc
        elif magic == b'dex\n':
            if selection:
                raise ValueError('native instruction listing does not apply to DEX')
            report['kind'] = 'dex'
            report['dex'].append(_dex(str(source), _read_file(stream, limits)))
        elif magic == b'\x7fELF':
            report['kind'] = 'elf'
            data = _read_file(stream, limits)
            report['libraries'].append(_library(str(source), data, selection))
            if metadata is not None or source.name == _UNITY:
                info = {'status': 'missing'}
                if metadata is not None:
                    with Path(metadata).open('rb') as meta:
                        info = _metadata_header(str(metadata), _read_file(meta, limits, len(data)))
                report['il2cpp'].append({'library': str(source), **info})
        else:
            raise ValueError('unsupported input: expected APK, DEX or ELF')
    for library in report['libraries']:
        if not library['has_dynsym']:
            report['warnings'].append(f"{library['source']}: no dynamic symbol section, imports/exports unavailable")
    return report
