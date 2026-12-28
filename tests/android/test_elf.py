import struct

import pytest

from karyo_android.elf import read_elf


def image(machine=3, bits=32, code=b'\x90\xc3', flags=5, dynamic=False, sections=False):
    # Only the headers, optional dynamic table, and code are mapped.
    wide = bits == 64
    ident = b'\x7fELF' + bytes([2 if wide else 1, 1, 1]) + bytes(9)
    eh, ph = (64, 56) if wide else (52, 32)
    hdr = struct.pack('<16sHHI' + ('QQQ' if wide else 'III') + 'IHHHHHH',
                      ident, 3, machine, 1, 0, eh, 512 if sections else 0, 0,
                      eh, ph, 1 + dynamic, 40 if sections else 0,
                      4 if sections else 0, 1 if sections else 0)
    size = 256 + len(code)
    if wide:
        load = struct.pack('<II6Q', 1, flags, 0, 0x1000, 0, size, size + 16, 4096)
    else:
        load = struct.pack('<8I', 1, 0, 0x1000, 0, size, size + 16, flags, 4096)
    data = hdr + load
    if dynamic:
        strings = b'\0libc.so\0demo\0puts\0.dynstr\0.dynsym\0.text\0'
        data += struct.pack('<8I', 2, 128, 0x1080, 0, 32, 32, 4, 4)
        data = data.ljust(128, b'\0') + struct.pack('<8I', 5, 0x10a0, 10, len(strings), 1, 1, 0, 0)
        data += strings
        data = data.ljust(208, b'\0') + bytes(16)
        data += struct.pack('<IIIBBH', 9, 0x1101, 2, 0x12, 0, 3)
        data += struct.pack('<IIIBBH', 14, 0, 0, 0x12, 0, 0)
    data = data.ljust(256, b'\0') + code + b'\x90' * 16
    if sections:
        data = data.ljust(512, b'\0') + bytes(40)
        data += struct.pack('<10I', 19, 3, 2, 0x10a0, 160, len(strings), 0, 0, 1, 0)
        data += struct.pack('<10I', 27, 11, 2, 0x10d0, 208, 48, 1, 1, 4, 16)
        data += struct.pack('<10I', 35, 1, 6, 0x1100, 256, len(code), 0, 0, 2, 0)
    return data


@pytest.mark.parametrize('machine,bits,abi,code,mode,opcode', [
    (3, 32, 'x86', 'c3', None, 'ret'),
    (62, 64, 'x86_64', 'c3', None, 'ret'),
    (183, 64, 'arm64-v8a', 'c0035fd6', None, 'ret'),
    (40, 32, 'armeabi-v7a', '1eff2fe1', 'arm', 'bx'),
    (40, 32, 'armeabi-v7a', '7047', 'thumb', 'bx'),
])
def test_sectionless_listing(machine, bits, abi, code, mode, opcode):
    lib = read_elf(image(machine, bits, bytes.fromhex(code)), va=0x1100, mode=mode)
    assert (lib['abi'], lib['bits']) == (abi, bits)
    assert lib['segments'][0]['va'] == 0x1000
    assert lib['instructions'][0]['file_offset'] == 256
    assert lib['instructions'][0]['size'] == len(bytes.fromhex(code))
    assert lib['has_dynsym'] is False
    assert not lib['needed'] and not lib['imports'] and not lib['exports']
    insn, = lib['instructions']
    assert (insn['va'], insn['mnemonic']) == (0x1100, opcode)
    assert 'op_str' in insn


def test_dynamic_symbols_and_thumb_function_extent():
    data = image(40, code=bytes.fromhex('704700bf'), dynamic=True, sections=True)
    lib = read_elf(data, symbol='demo')
    assert lib['exports'] == ['demo'] and lib['imports'] == ['puts']
    assert lib['needed'] == ['libc.so']
    assert lib['has_dynsym'] is True
    assert lib['instructions'][0]['mode'] == 'thumb'
    insn, = lib['instructions']
    assert (insn['va'], insn['mnemonic']) == (0x1100, 'bx')
    with pytest.raises(ValueError):
        read_elf(data, symbol='puts')


def test_dynamic_without_sections_and_count():
    data = image(dynamic=True)
    assert read_elf(data)['needed'] == ['libc.so']
    assert read_elf(data)['instructions'] == []
    assert len(read_elf(data, va=0x1100, count=1)['instructions']) == 1
    assert len(read_elf(data, va=0x1100)['instructions']) == 2


def test_arm_mode_evidence():
    data = image(40, code=bytes.fromhex('7047'))
    with pytest.raises(ValueError):
        read_elf(data, va=0x1100)
    assert read_elf(data, va=0x1101)['instructions'][0]['va'] == 0x1100


@pytest.mark.parametrize('kwargs', [dict(va=0x1102), dict(va=256), dict(va=-1),
                                    dict(va=0x1100, mode='thumb'), dict(symbol='missing'),
                                    dict(symbol='demo', va=0x1100), dict(count=0), dict(count=4097)])
def test_invalid_selection(kwargs):
    with pytest.raises(ValueError):
        read_elf(image(), **kwargs)


def test_non_executable_load():
    with pytest.raises(ValueError):
        read_elf(image(flags=4), va=0x1100)


@pytest.mark.parametrize('data', [b'', image()[:257], image(62), image(40, 64), image(8),
                                  image()[:16] + b'\x02' + image()[17:],
                                  image()[:52] + bytes(4) + image()[56:]])
def test_invalid_elf(data):
    with pytest.raises(ValueError):
        read_elf(data)


def test_dynamic_relocation_entries_and_got_symbols():
    # AArch64 ET_DYN with one PT_LOAD (RX) and one PT_LOAD (RW), .dynsym,
    # .dynstr, .rela.dyn and DT_RELA/DT_SYMTAB/DT_STRTAB.
    ehsize, phentsize, shentsize = 64, 56, 64
    ident = b'\x7fELF' + bytes([2, 1, 1]) + bytes(9)
    code = bytes.fromhex('c0035fd6') * 2
    dynstr = b'\0puts\0counter\0'
    # dynsym: null, undefined puts, defined counter
    dynsym = (bytes(24)
              + struct.pack('<IBBHQQ', 1, 0x12, 0, 0, 0, 0)
              + struct.pack('<IBBHQQ', 6, 0x12, 0, 0xfff1, 0x3000, 8))
    rela = struct.pack('<QQq', 0x3000, (1 << 32) | 1026, 0)
    dyn = struct.pack('<qQ', 5, 0x2000) + struct.pack('<qQ', 6, 0x2020) + struct.pack('<qQ', 7, 0x2038)
    dyn += struct.pack('<qQ', 8, 0x2080) + struct.pack('<qQ', 9, 24) + struct.pack('<qQ', 11, 24)
    dyn += struct.pack('<qQ', 10, len(dynstr)) + struct.pack('<qQ', 0, 0)
    shstr = b'\0.shstrtab\0.dynstr\0.dynsym\0.rela.dyn\0'
    data = bytearray(0x3100)
    data[:64] = struct.pack('<16sHHIQQQIHHHHHH', ident, 3, 183, 1, 0, ehsize, 0x2e00, 0,
                            ehsize, phentsize, 2, shentsize, 4, 1)
    data[64:64 + 56] = struct.pack('<II6Q', 1, 5, 0x1000, 0x1000, 0, 0x10, 0x10, 0x1000)
    data[120:120 + 56] = struct.pack('<II6Q', 1, 6, 0x1000, 0x2000, 0, 0x1100, 0x1100, 0x1000)
    data[0x1000:0x1008] = code
    data[0x2000:0x2000 + len(dyn)] = dyn
    data[0x2020:0x2020 + len(dynstr)] = dynstr
    data[0x2038:0x2038 + len(dynsym)] = dynsym
    data[0x2080:0x2080 + len(rela)] = rela
    data[0x3000:0x3000 + len(shstr)] = shstr
    # Section headers: null, .dynstr (11), .dynsym (11), .rela.dyn (4), .shstrtab (3)
    # ELF64 Shdr: name, type, flags, addr, offset, size, link, info, addralign, entsize.
    sh = 0x2e00
    data[sh + shentsize:sh + 2 * shentsize] = struct.pack('<IIQQQQIIQQ', 11, 3, 2, 0x2000,
                                                          0x2020, len(dynstr), 0, 0, 1, 0)
    data[sh + 2 * shentsize:sh + 3 * shentsize] = struct.pack('<IIQQQQIIQQ', 19, 11, 2, 0x2038,
                                                              0x2038, len(dynsym), 1, 0, 8, 24)
    data[sh + 3 * shentsize:sh + 4 * shentsize] = struct.pack('<IIQQQQIIQQ', 28, 4, 2, 0x2080,
                                                              0x2080, len(rela), 2, 0, 8, 24)
    data[sh + 4 * shentsize:sh + 5 * shentsize] = struct.pack('<IIQQQQIIQQ', 1, 3, 0, 0,
                                                              0x3000, len(shstr), 0, 0, 1, 0)
    struct.pack_into('<H', data, 60, 5)
    struct.pack_into('<H', data, 62, 4)
    lib = read_elf(bytes(data), va=0x1000, lift=True)
    assert lib['imports'] == ['puts'] and lib['exports'] == ['counter']
    assert lib['relocations'] == [{'va': 0x3000, 'type': 1026, 'symbol': 1,
                                   'name': 'puts', 'kind': 'got'}]
    # adrp x8, 0x1000; ldr x0, [x8, #8]; ret
    got_read = bytes.fromhex('08000090 000540f9 c0035fd6')
    patched = bytearray(data)
    patched[0x1000:0x1000 + len(got_read)] = got_read
    struct.pack_into('<Q', patched, 0x2080, 0x1008)
    with pytest.raises(ValueError, match='relocated'):
        read_elf(bytes(patched), va=0x1000, lift=True)
