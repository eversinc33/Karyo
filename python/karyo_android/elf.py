"""In-memory inspection of little-endian Android shared objects."""

from io import BytesIO

import capstone as cs
from elftools.common.exceptions import ELFError
from elftools.common.utils import struct_parse
from elftools.elf.elffile import ELFFile


_TARGETS = {
    'EM_386': ('x86', 32, cs.CS_ARCH_X86, cs.CS_MODE_32),
    'EM_X86_64': ('x86_64', 64, cs.CS_ARCH_X86, cs.CS_MODE_64),
    'EM_ARM': ('armeabi-v7a', 32, cs.CS_ARCH_ARM, cs.CS_MODE_ARM),
    'EM_AARCH64': ('arm64-v8a', 64, cs.CS_ARCH_ARM64, cs.CS_MODE_ARM),
}


def _table(elf, layout, start, size, stride, length):
    if stride != layout.sizeof() or size % stride or start + size > length:
        raise ValueError('invalid ELF table extent or entry size')
    if size // stride > 1_000_000:
        raise ValueError('ELF table exceeds entry limit')
    for pos in range(start, start + size, stride):
        yield struct_parse(layout, elf.stream, stream_pos=pos)


def _mapping(loads, va, executable=False):
    matches = []
    for seg in loads:
        delta = va - seg['va']
        if 0 <= delta < seg['filesz'] and (not executable or seg['flags'] & 1):
            matches.append((seg['offset'] + delta, seg['filesz'] - delta))
    if len(matches) != 1:
        raise ValueError(f'no unique file-backed PT_LOAD for VA {va:#x} with requested permissions')
    return matches[0]


def _name(data, start, size, index):
    pos = start + index
    end = data.find(b'\0', pos, min(start + size, pos + 65536))
    if end < 0 or start + size > len(data):
        raise ValueError('invalid or overlong ELF string')
    return data[pos:end].decode('utf-8', errors='replace')


def _segments(elf, length):
    loads = []
    dynamic = None
    if not elf['e_phoff'] or not elf['e_shoff'] and elf['e_shnum']:
        raise ValueError('missing ELF header table')
    stride = elf['e_phentsize']
    for ph in _table(elf, elf.structs.Elf_Phdr, elf['e_phoff'],
                     elf['e_phnum'] * stride, stride, length):
        if ph.p_offset + ph.p_filesz > length:
            raise ValueError('segment extends past end of file')
        if ph.p_type == 'PT_LOAD':
            if ph.p_filesz > ph.p_memsz or ph.p_vaddr + ph.p_memsz > 1 << elf.elfclass:
                raise ValueError('invalid PT_LOAD extent')
            loads.append(dict(va=ph.p_vaddr, offset=ph.p_offset, filesz=ph.p_filesz,
                              memsz=ph.p_memsz, flags=ph.p_flags))
        elif ph.p_type == 'PT_DYNAMIC':
            if dynamic is not None:
                raise ValueError('multiple PT_DYNAMIC segments')
            dynamic = ph
    if not loads:
        raise ValueError('missing PT_LOAD')
    return loads, dynamic


def _needed(elf, data, loads, dynamic):
    if dynamic is None:
        return []
    layout = elf.structs.Elf_Dyn
    offsets = []
    tags = {}
    for tag in _table(elf, layout, dynamic.p_offset, dynamic.p_filesz, layout.sizeof(), len(data)):
        if tag.d_tag == 'DT_NULL':
            break
        if tag.d_tag == 'DT_NEEDED':
            offsets.append(tag.d_val)
        elif tag.d_tag in ('DT_STRTAB', 'DT_STRSZ'):
            tags[tag.d_tag] = tag.d_val
    else:
        raise ValueError('unterminated PT_DYNAMIC')
    if not offsets:
        return []
    start, available = _mapping(loads, tags['DT_STRTAB'])
    size = tags['DT_STRSZ']
    if size > available:
        raise ValueError('invalid dynamic string table')
    return [_name(data, start, size, index) for index in offsets]


def _symbols(elf, data, symbol):
    imports, exports, matches = set(), set(), set()
    has_dynsym = False
    if elf['e_shoff']:
        stride = elf['e_shentsize']
        sections = list(_table(elf, elf.structs.Elf_Shdr, elf['e_shoff'],
                               elf.num_sections() * stride, stride, len(data)))
        for sec in sections:
            dynamic = sec.sh_type == 'SHT_DYNSYM'
            has_dynsym |= dynamic
            if not dynamic and not (symbol and sec.sh_type == 'SHT_SYMTAB'):
                continue
            strings = sections[sec.sh_link]
            if strings.sh_type != 'SHT_STRTAB':
                raise ValueError('invalid symbol string table')
            for sym in _table(elf, elf.structs.Elf_Sym, sec.sh_offset, sec.sh_size,
                              sec.sh_entsize, len(data)):
                if not sym.st_name:
                    continue
                name = _name(data, strings.sh_offset, strings.sh_size, sym.st_name)
                defined = sym.st_shndx != 'SHN_UNDEF'
                if dynamic and sym.st_info.bind in ('STB_GLOBAL', 'STB_WEAK'):
                    if not defined:
                        imports.add(name)
                    elif sym.st_other.visibility in ('STV_DEFAULT', 'STV_PROTECTED'):
                        exports.add(name)
                if defined and name == symbol and sym.st_info.type == 'STT_FUNC':
                    matches.add((sym.st_value, sym.st_size))
    if symbol is not None and len(matches) != 1:
        raise ValueError(f'no unique defined function named {symbol!r}')
    return sorted(imports), sorted(exports), next(iter(matches), None), has_dynsym


def _listing(data, loads, arch, decoder_mode, function, va, mode, count, *, extend=False):
    extent = 0
    if function is not None:
        va, extent = function
        if extend:
            extent = 0
    if mode is not None and (arch != cs.CS_ARCH_ARM or mode not in ('arm', 'thumb') or va is None):
        raise ValueError('mode must select arm or thumb for an ARM32 listing')
    if va is None:
        return []
    if arch == cs.CS_ARCH_ARM:
        evidence = 'thumb' if va & 1 else ('arm' if function else None)
        if evidence and mode and evidence != mode:
            raise ValueError('conflicting ARM mode')
        mode = mode or evidence
        if not mode:
            raise ValueError('ARM32 VA requires explicit arm or thumb mode')
        if mode == 'thumb':
            va &= ~1
            decoder_mode = cs.CS_MODE_THUMB
    if arch != cs.CS_ARCH_X86 and va % (2 if mode == 'thumb' else 4):
        raise ValueError('unaligned instruction address')
    offset, available = _mapping(loads, va, executable=True)
    width = 15 if arch == cs.CS_ARCH_X86 else 4
    size = min(available, extent or available, count * width)
    decoder = cs.Cs(arch, decoder_mode)
    result = [dict(va=addr, file_offset=offset + addr - va, size=length, mode=mode,
                   mnemonic=mnemonic, op_str=operands)
              for addr, length, mnemonic, operands in decoder.disasm_lite(data[offset:offset + size], va, count)]
    if not result:
        raise ValueError('no complete instruction at selected VA')
    return result


def read_elf(data: bytes, *, symbol=None, va=None, mode=None, count=16, lift=False,
             unroll=0, native=False, decompile=False, inline_depth=0, arg_count=2, path_split=False) -> dict:
    """Index a shared object and optionally decode one bounded linear sequence."""
    if not isinstance(data, bytes) or data[:4] != b'\x7fELF' or data[5:7] != b'\x01\x01':
        raise ValueError('expected little-endian ELF')
    if type(count) is not int or not 1 <= count <= 4096:
        raise ValueError('count must be between 1 and 4096')
    if symbol is not None and (not isinstance(symbol, str) or not symbol or va is not None):
        raise ValueError('select a nonempty symbol or a VA, not both')
    if va is not None and (type(va) is not int or va < 0):
        raise ValueError('expected a nonnegative integer VA')
    from .projection import wants_projection, project_arm
    lift = wants_projection(lift, unroll, native, decompile, inline_depth, arg_count, path_split)
    if lift and symbol is None and va is None:
        raise ValueError('LLVM lifting requires a symbol or VA')
    try:
        elf = ELFFile(BytesIO(data))
        target = _TARGETS.get(elf['e_machine'])
        if not target or target[1] != elf.elfclass or elf['e_type'] != 'ET_DYN':
            raise ValueError('expected a supported Android ET_DYN with matching ELF class')
        if elf['e_ehsize'] != elf.structs.Elf_Ehdr.sizeof() or elf['e_version'] != 'EV_CURRENT':
            raise ValueError('invalid ELF header')
        abi, bits, arch, decoder_mode = target
        if lift and arch == cs.CS_ARCH_X86:
            raise ValueError(f'LLVM lifting requires ARM, got {abi}')
        loads, dynamic = _segments(elf, len(data))
        needed = _needed(elf, data, loads, dynamic)
        imports, exports, function, has_dynsym = _symbols(elf, data, symbol)
        instructions = _listing(data, loads, arch, decoder_mode, function, va, mode, count,
                                extend=bool(inline_depth))
    except (ELFError, cs.CsError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError(f'invalid ELF: {exc}') from exc

    lib = dict(abi=abi, bits=bits, segments=loads, needed=needed, imports=imports,
               exports=exports, has_dynsym=has_dynsym, instructions=instructions)
    if lift:
        from .overlay import Overlay
        lib.update(project_arm(data, abi, instructions, unroll=unroll, native=native, decompile=decompile,
                               inline_depth=inline_depth, arg_count=arg_count, path_split=path_split,
                               overlay=Overlay.from_segments(data, loads)))
    return lib
