"""Transactional APK library replacement without executing or extracting target code."""

import hashlib
import os
import stat
import tempfile
import zipfile
from pathlib import Path

from .elf_patch import _apply


def _library_bytes(archive, member: str):
    try:
        info = archive.getinfo(member)
    except KeyError as exc:
        raise ValueError(f'APK member not found: {member}') from exc
    if info.is_dir() or info.flag_bits & 1:
        raise ValueError(f'APK member is not a plain library: {member}')
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f'unsupported APK compression for {member}')
    if info.file_size > 1 << 30:
        raise ValueError(f'APK member too large: {member}')
    return archive.read(info)


def replace_apk_library(source, output, member: str, patches, *, overwrite=False,
                        compression=zipfile.ZIP_DEFLATED) -> dict:
    """Atomically rebuild an APK replacing one library with validated raw ELF patches.

    Only ZIP_STORED and ZIP_DEFLATED entries are supported. Encrypted, unsupported
    compression, duplicate member names and multi-disk archives fail closed.
    """
    if not isinstance(member, str) or not member or '\\' in member:
        raise ValueError('member must be a nonempty APK entry name')
    if compression not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError('unsupported output compression')
    source_path = Path(source)
    output_path = Path(output)
    if source_path.resolve() == output_path.resolve():
        raise ValueError('output path must differ from source path')
    if output_path.exists() and not overwrite:
        raise FileExistsError(f'output already exists: {output_path}')
    with zipfile.ZipFile(source_path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError('duplicate APK member names')
        if any(info.flag_bits & 1 for info in infos):
            raise ValueError('encrypted APK entries are not supported')
        original = _library_bytes(archive, member)
        patched, records = _apply(original, patches)
        mode = compression
        descriptor, temporary = tempfile.mkstemp(prefix=f'.{output_path.name}.', suffix='.tmp',
                                                dir=str(output_path.parent))
        try:
            with os.fdopen(descriptor, 'wb') as handle, zipfile.ZipFile(
                    handle, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as rebuilt:
                for info in infos:
                    payload = patched if info.filename == member else archive.read(info)
                    method = mode if info.filename == member else info.compress_type
                    if method not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                        raise ValueError(f'unsupported APK compression for {info.filename}')
                    entry = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                    entry.compress_type = method
                    entry.comment = info.comment
                    entry.extra = info.extra
                    entry.create_system = info.create_system
                    entry.external_attr = info.external_attr
                    entry.internal_attr = info.internal_attr
                    entry.flag_bits = info.flag_bits & ~0x8
                    rebuilt.writestr(entry, payload,
                                     compress_type=method,
                                     compresslevel=None if method == zipfile.ZIP_STORED else 6)
                rebuilt.comment = archive.comment
            source_bytes = source_path.read_bytes()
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
        'member': member,
        'original_apk_sha256': hashlib.sha256(source_bytes).hexdigest(),
        'patched_apk_sha256': hashlib.sha256(output_path.read_bytes()).hexdigest(),
        'original_library_sha256': hashlib.sha256(original).hexdigest(),
        'patched_library_sha256': hashlib.sha256(patched).hexdigest(),
        'size': output_path.stat().st_size,
        'patches': records,
    }
