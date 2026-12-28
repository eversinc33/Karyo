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
_GOT_TYPES = {
    21, 22, 23, 160,                    # R_ARM_GLOB_DAT, JUMP_SLOT, RELATIVE, IRELATIVE
    1025, 1026, 1027, 1030, 1032,       # R_AARCH64_GLOB_DAT, JUMP_SLOT, RELATIVE, TLS_TPREL64, IRELATIVE
}
_COPY_TYPES = {20, 1024}                # R_ARM_COPY, R_AARCH64_COPY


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


def _dynamic_tags(elf, data, dynamic):
    if dynamic is None:
        return []
    layout = elf.structs.Elf_Dyn
    tags = []
    for tag in _table(elf, layout, dynamic.p_offset, dynamic.p_filesz, layout.sizeof(), len(data)):
        if tag.d_tag == 'DT_NULL':
            return tags
        tags.append((tag.d_tag, tag.d_val))
    raise ValueError('unterminated PT_DYNAMIC')


def _needed(elf, data, loads, dynamic):
    tags = _dynamic_tags(elf, data, dynamic)
    offsets = [value for tag, value in tags if tag == 'DT_NEEDED']
    values = {tag: value for tag, value in tags if tag in ('DT_STRTAB', 'DT_STRSZ')}
    if not offsets:
        return []
    start, available = _mapping(loads, values['DT_STRTAB'])
    size = values['DT_STRSZ']
    if size > available:
        raise ValueError('invalid dynamic string table')
    return [_name(data, start, size, index) for index in offsets]


def _relocations(elf, data, loads, dynamic, symbols):
    # Dynamic REL/RELA relocations always use the target word width, even for
    # 64-bit RELR or 32-bit IRELATIVE entries.
    width = 8 if elf['e_machine'] == 'EM_AARCH64' or elf['e_machine'] == 'EM_X86_64' else 4
    ranges = []
    entries = []
    packed = False

    def table(offset, size, stride, layout):
        if not size:
            return
        if stride != layout.sizeof() or size % stride:
            raise ValueError('invalid ELF relocation table')
        for entry in _table(elf, layout, offset, size, stride, len(data)):
            va = int(entry['r_offset'])
            ranges.append((va, width))
            kind = int(entry['r_info_type'])
            symbol = int(entry['r_info_sym'])
            name = symbols.get(symbol)
            entries.append({'va': va, 'type': kind, 'symbol': symbol, 'name': name,
                            'kind': ('got' if kind in _GOT_TYPES else
                                     'copy' if kind in _COPY_TYPES else 'other')})

    if elf['e_shoff']:
        stride = elf['e_shentsize']
        for sec in _table(elf, elf.structs.Elf_Shdr, elf['e_shoff'],
                          elf.num_sections() * stride, stride, len(data)):
            if sec.sh_type == 'SHT_RELA':
                table(sec.sh_offset, sec.sh_size, sec.sh_entsize, elf.structs.Elf_Rela)
            elif sec.sh_type == 'SHT_REL':
                table(sec.sh_offset, sec.sh_size, sec.sh_entsize, elf.structs.Elf_Rel)
            elif 'RELR' in str(sec.sh_type) or 'ANDROID_REL' in str(sec.sh_type):
                packed = True

    tags = dict(_dynamic_tags(elf, data, dynamic))

    def dynamic_table(va_tag, size_tag, ent_tag, layout):
        start_va = tags.get(va_tag)
        size = tags.get(size_tag, 0)
        if not start_va or not size:
            return
        stride = tags.get(ent_tag, layout.sizeof())
        if stride != layout.sizeof() or size % stride:
            raise ValueError('invalid ELF relocation table')
        offset, available = _mapping(loads, start_va)
        if size > available:
            raise ValueError('ELF relocation table exceeds mapping')
        table(offset, size, stride, layout)

    dynamic_table('DT_RELA', 'DT_RELASZ', 'DT_RELAENT', elf.structs.Elf_Rela)
    dynamic_table('DT_REL', 'DT_RELSZ', 'DT_RELENT', elf.structs.Elf_Rel)
    jmprel = tags.get('DT_JMPREL')
    plt_size = tags.get('DT_PLTRELSZ', 0)
    if jmprel and plt_size:
        kind = tags.get('DT_PLTREL', 7 if elf.elfclass == 64 else 17)
        layout = elf.structs.Elf_Rela if kind == 7 else elf.structs.Elf_Rel if kind == 17 else None
        if layout is None:
            raise ValueError('invalid DT_PLTREL')
        offset, available = _mapping(loads, jmprel)
        if plt_size > available or plt_size % layout.sizeof():
            raise ValueError('ELF relocation table exceeds mapping')
        table(offset, plt_size, layout.sizeof(), layout)
    if any(tags.get(tag) for tag in ('DT_RELR', 'DT_RELRSZ', 'DT_ANDROID_RELR', 'DT_ANDROID_RELRSZ',
                                     'DT_ANDROID_REL', 'DT_ANDROID_RELSZ', 'DT_ANDROID_RELA',
                                     'DT_ANDROID_RELASZ')):
        packed = True
    if packed:
        for segment in loads:
            if segment['flags'] & 2:
                ranges.append((segment['va'], segment['memsz']))
    merged = []
    for va, size in sorted(ranges):
        if merged and va <= merged[-1][0] + merged[-1][1]:
            start, previous = merged[-1]
            merged[-1] = (start, max(start + previous, va + size) - start)
        else:
            merged.append((va, size))
    unique = {(entry['va'], entry['type'], entry['symbol']): entry for entry in entries}
    return merged, [unique[key] for key in sorted(unique)]


def _symbols(elf, data, symbol):
    imports, exports, matches, dynamic_names = set(), set(), set(), {}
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
            syms = list(_table(elf, elf.structs.Elf_Sym, sec.sh_offset, sec.sh_size,
                               sec.sh_entsize, len(data)))
            for index, sym in enumerate(syms):
                name = _name(data, strings.sh_offset, strings.sh_size, sym.st_name) if sym.st_name else ''
                if dynamic:
                    dynamic_names[index] = name
                if not name:
                    continue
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
    return sorted(imports), sorted(exports), next(iter(matches), None), has_dynsym, dynamic_names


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
             unroll=0, native=False, decompile=False, inline_depth=0, arg_count=2, path_split=False,
             smt=False) -> dict:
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
    lift = wants_projection(lift, unroll, native, decompile, inline_depth, arg_count, path_split, smt)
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
        imports, exports, function, has_dynsym, dynamic_names = _symbols(elf, data, symbol)
        instructions = _listing(data, loads, arch, decoder_mode, function, va, mode, count,
                                extend=bool(inline_depth))
        relocation_ranges, relocations = (_relocations(elf, data, loads, dynamic, dynamic_names)
                                          if lift else ((), ()))
    except (ELFError, cs.CsError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError(f'invalid ELF: {exc}') from exc

    lib = dict(abi=abi, bits=bits, segments=loads, needed=needed, imports=imports,
               exports=exports, has_dynsym=has_dynsym, instructions=instructions,
               relocations=relocations)
    if lift:
        from .overlay import Overlay
        lib.update(project_arm(data, abi, instructions, unroll=unroll, native=native, decompile=decompile,
                               inline_depth=inline_depth, arg_count=arg_count, path_split=path_split,
                               smt=smt, overlay=Overlay.from_segments(data, loads, relocation_ranges)))
    return lib
