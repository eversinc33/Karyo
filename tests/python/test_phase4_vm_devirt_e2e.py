"""Phase 4 E2E VM Devirtualization test suite featuring realistic custom x86-64 VMs:
1. RegTableVM: Register-based VM with a `.data` VMContext struct (`VR0..VR7`), an indirect
   8-entry handler jump table (`jmp [r15 + op*8]`), and a conditional virtual branch (`OP_JZ_VIP`).
2. EncryptedBytecodeVM: Runtime self-decrypting bytecode unpacker + Stack VM devirtualized via
   Unicorn breakpoint memory snapshots -> Constant OverlayMap -> Futamura VIP specialization."""

from __future__ import annotations

import struct
from pathlib import Path

import karyo


def build_pe64_three_sections(
    text_code: bytes,
    rdata_bytes: bytes,
    data_bytes: bytes = b"\x00" * 0x200,
) -> bytes:
    """Builds a valid PE32+ with .text (0x140001000 RX), .rdata (0x140002000 R), .data (0x140003000 RW)."""
    pe = bytearray(0x1400)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x8664)
    struct.pack_into("<H", pe, coff + 2, 3)  # 3 sections
    struct.pack_into("<H", pe, coff + 16, 0xF0)
    struct.pack_into("<H", pe, coff + 18, 0x0022)

    opt = coff + 20
    struct.pack_into("<H", pe, opt + 0, 0x020B)
    struct.pack_into("<I", pe, opt + 16, 0x1000)
    struct.pack_into("<Q", pe, opt + 24, 0x140000000)
    struct.pack_into("<I", pe, opt + 32, 0x1000)
    struct.pack_into("<I", pe, opt + 36, 0x200)
    struct.pack_into("<H", pe, opt + 40, 6)
    struct.pack_into("<H", pe, opt + 48, 6)
    struct.pack_into("<I", pe, opt + 56, 0x4000)
    struct.pack_into("<I", pe, opt + 60, 0x200)
    struct.pack_into("<H", pe, opt + 68, 3)
    struct.pack_into("<I", pe, opt + 108, 16)

    sec0 = opt + 0xF0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, 0x400)
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, 0x400)
    struct.pack_into("<I", pe, sec0 + 20, 0x200)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)  # RX

    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    struct.pack_into("<I", pe, sec1 + 8, 0x400)
    struct.pack_into("<I", pe, sec1 + 12, 0x2000)
    struct.pack_into("<I", pe, sec1 + 16, 0x400)
    struct.pack_into("<I", pe, sec1 + 20, 0x600)
    struct.pack_into("<I", pe, sec1 + 36, 0x40000040)  # R

    sec2 = sec1 + 40
    pe[sec2 : sec2 + 5] = b".data"
    struct.pack_into("<I", pe, sec2 + 8, 0x400)
    struct.pack_into("<I", pe, sec2 + 12, 0x3000)
    struct.pack_into("<I", pe, sec2 + 16, 0x400)
    struct.pack_into("<I", pe, sec2 + 20, 0xA00)
    struct.pack_into("<I", pe, sec2 + 36, 0xC0000040)  # RW

    pe[0x200 : 0x200 + len(text_code)] = text_code[:0x400]
    pe[0x600 : 0x600 + len(rdata_bytes)] = rdata_bytes[:0x400]
    pe[0xA00 : 0xA00 + len(data_bytes)] = data_bytes[:0x400]
    return bytes(pe)


def build_reg_table_vm_with_branch() -> tuple[bytes, bytes]:
    """Builds Test VM #2 (`RegTableVM`):
    - `.data` @ 0x140003000: `VMContext` struct (`VR0..VR7` = 8 x uint64_t)
    - `.rdata` @ 0x140002000: 8-entry indirect handler table (`[0x140002000 + op*8]`)
    - `.rdata` @ 0x140002100: VM bytecode program with conditional virtual jump (`OP_JZ_VIP`)!

    Virtualized program semantics:
      if rdx == 0:
          return rcx + 0x9999
      else:
          return (rcx + rdx) ^ 0xCAFE
    """
    text = bytearray()

    def jmp_rel32_to(target_off: int) -> bytes:
        rel = target_off - (len(text) + 5)
        return b"\xE9" + struct.pack("<i", rel)

    # Entry @ 0x140001000:
    text += b"\x49\xBE" + struct.pack("<Q", 0x140003000)  # movabs r14, 0x140003000 (&VMContext)
    text += b"\x49\x89\x0E"                               # mov [r14], rcx       (VR0 = rcx)
    text += b"\x49\x89\x56\x08"                           # mov [r14 + 8], rdx   (VR1 = rdx)
    text += b"\x48\xBE" + struct.pack("<Q", 0x140002100)  # movabs rsi, 0x140002100 (VIP)
    text += b"\x49\xBF" + struct.pack("<Q", 0x140002000)  # movabs r15, 0x140002000 (handler_table)

    # Dispatcher: fetch opcode & indirect jump via handler table!
    off_disp = len(text)
    text += b"\x0F\xB6\x06"                               # movzx eax, byte ptr [rsi]
    text += b"\x83\xE0\x07"                               # and eax, 7
    text += b"\x48\xFF\xC6"                               # inc rsi
    text += b"\x41\xFF\x24\xC7"                           # jmp qword ptr [r15 + rax*8]

    # Handler 0: OP_MOV_IMM <reg_u8> <imm64>
    off_h0 = len(text)
    text += b"\x0F\xB6\x06"                               # movzx eax, byte ptr [rsi]
    text += b"\x83\xE0\x07"                               # and eax, 7
    text += b"\x4C\x8B\x56\x01"                           # mov r10, [rsi + 1]
    text += b"\x4D\x89\x14\xC6"                           # mov [r14 + rax*8], r10
    text += b"\x48\x83\xC6\x09"                           # add rsi, 9
    text += jmp_rel32_to(off_disp)

    # Handler 1: OP_ADD_REG <dst_u8> <src_u8>
    off_h1 = len(text)
    text += b"\x0F\xB6\x06"                               # movzx eax, byte ptr [rsi]
    text += b"\x83\xE0\x07"                               # and eax, 7
    text += b"\x44\x0F\xB6\x56\x01"                       # movzx r10d, byte ptr [rsi + 1]
    text += b"\x41\x83\xE2\x07"                           # and r10d, 7
    text += b"\x4F\x8B\x1C\xD6"                           # mov r11, [r14 + r10*8]
    text += b"\x4D\x01\x1C\xC6"                           # add [r14 + rax*8], r11
    text += b"\x48\x83\xC6\x02"                           # add rsi, 2
    text += jmp_rel32_to(off_disp)

    # Handler 2: OP_XOR_REG <dst_u8> <src_u8>
    off_h2 = len(text)
    text += b"\x0F\xB6\x06"
    text += b"\x83\xE0\x07"
    text += b"\x44\x0F\xB6\x56\x01"
    text += b"\x41\x83\xE2\x07"
    text += b"\x4F\x8B\x1C\xD6"
    text += b"\x4D\x31\x1C\xC6"                           # xor [r14 + rax*8], r11
    text += b"\x48\x83\xC6\x02"
    text += jmp_rel32_to(off_disp)

    # Handler 3: OP_JZ_VIP <reg_u8> <target_vip_u64>
    off_h3 = len(text)
    text += b"\x0F\xB6\x06"                               # movzx eax, byte ptr [rsi]
    text += b"\x83\xE0\x07"                               # and eax, 7
    text += b"\x4D\x8B\x14\xC6"                           # mov r10, [r14 + rax*8]
    text += b"\x4C\x8B\x5E\x01"                           # mov r11, [rsi + 1]
    text += b"\x48\x83\xC6\x09"                           # add rsi, 9
    text += b"\x4D\x85\xD2"                               # test r10, r10
    text += b"\x49\x0F\x44\xF3"                           # cmovz rsi, r11
    text += jmp_rel32_to(off_disp)

    # Handler 4..7: OP_HALT (returns VR0 in RAX)
    off_h4 = len(text)
    text += b"\x49\x8B\x06"                               # mov rax, [r14]
    text += b"\xC3"                                       # ret

    base_text = 0x140001000
    htable = [
        base_text + off_h0,
        base_text + off_h1,
        base_text + off_h2,
        base_text + off_h3,
        base_text + off_h4,
        base_text + off_h4,
        base_text + off_h4,
        base_text + off_h4,
    ]

    # Assemble VM bytecode @ 0x140002100:
    #   0x2100: OP_JZ_VIP VR1, 0x14000211B   (1 + 1 + 8 = 10 bytes -> 0x210A)
    #   0x210A: OP_ADD_REG VR0, VR1          (3 bytes -> 0x210D)
    #   0x210D: OP_MOV_IMM VR2, 0xCAFE       (10 bytes -> 0x2117)
    #   0x2117: OP_XOR_REG VR0, VR2          (3 bytes -> 0x211A)
    #   0x211A: OP_HALT                      (1 byte -> 0x211B)
    #   0x211B: OP_MOV_IMM VR2, 0x9999       (10 bytes -> 0x2125)
    #   0x2125: OP_ADD_REG VR0, VR2          (3 bytes -> 0x2128)
    #   0x2128: OP_HALT
    bc = bytearray()
    bc += bytes([3, 1]) + struct.pack("<Q", 0x14000211B)  # JZ VR1 -> 0x14000211B
    bc += bytes([1, 0, 1])                                # ADD VR0, VR1
    bc += bytes([0, 2]) + struct.pack("<Q", 0xCAFE)       # MOV VR2, 0xCAFE
    bc += bytes([2, 0, 2])                                # XOR VR0, VR2
    bc += bytes([4])                                      # HALT
    assert 0x140002100 + len(bc) == 0x14000211B
    bc += bytes([0, 2]) + struct.pack("<Q", 0x9999)       # MOV VR2, 0x9999
    bc += bytes([1, 0, 2])                                # ADD VR0, VR2
    bc += bytes([4])                                      # HALT

    rdata = bytearray(0x200)
    struct.pack_into("<8Q", rdata, 0x00, *htable)
    rdata[0x100 : 0x100 + len(bc)] = bc
    return bytes(text), bytes(rdata)


def test_register_table_vm_with_virtual_branch_devirtualization(tmp_path: Path) -> None:
    text, rdata = build_reg_table_vm_with_branch()
    orig_exe = tmp_path / "reg_vm.exe"
    patched_exe = tmp_path / "reg_vm_devirt.exe"
    ws_dir = tmp_path / "reg_vm.karyo"
    orig_exe.write_bytes(build_pe64_three_sections(text, rdata))

    proj = karyo.create(orig_exe, ws_dir)
    fn = proj.func(0x140001000)

    # Static CFG alone stops at 1 block (`jmp [r15 + rax*8]`)
    assert len(fn.cfg().blocks) == 1
    assert len(fn.cfg().unresolved_indirect_blocks) == 1

    # One-shot VM devirtualization: resolves indirect handler table, promotes VMContext
    # at 0x140003000, and specializes both arms of the virtual OP_JZ_VIP branch!
    with proj.experiment("devirt_reg_table_vm") as exp:
        dev = fn.devirtualize(vm_context_va=0x140003000, vm_context_size=64)
        ok, err = dev.ir.verify()
        assert ok, err
        assert dev.indirect_sites_resolved >= 1
        assert dev.vstates_specialized >= 7
        # Zero target RAM loads/stores and zero indirect jumps remain!
        assert dev.ir.metrics.load_count == 0, dev.ir.text
        assert dev.ir.metrics.store_count == 0, dev.ir.text
        assert dev.ir.metrics.indirect_br_count == 0, dev.ir.text
        assert "switch" not in dev.ir.text, dev.ir.text
        exp.commit("Devirtualized RegTableVM including virtual conditional branch")

    proj.patch_binary(patched_exe, [fn])

    diff_res = proj.differential_test(fn, patched_exe, num_vectors=32)
    assert diff_res.passed, diff_res.to_dict()
    assert diff_res.total_insns_b * 4 < diff_res.total_insns_a


def test_encrypted_unpacking_bytecode_vm_devirtualization(tmp_path: Path) -> None:
    """Builds Test VM #3 (`EncryptedBytecodeVM`):
    - Encrypted bytecode at 0x140002000 (XORed with `0x5A ^ idx` — unreadable statically!)
    - Runtime decryptor loop at 0x140001000 unpacks 24 bytes into `.data` @ 0x140003100,
      then enters StackVM @ `vm_entry` reading VIP from 0x140003100!
    - Karyo emulates to `vm_entry`, snapshots decrypted bytecode at 0x140003100 as a Constant
      OverlayMap, devirtualizes `vm_entry`, patches 0x140001000 directly to the devirtualized
      native function (bypassing unpacker + VM!), and proves equivalence via differential testing.
    """
    # Plaintext StackVM bytecode: `((rcx + rdx) ^ 0x7777) + 99`
    plain_bc = bytearray()
    plain_bc += bytes([1, 2, 4])                           # VPUSH rcx, VPUSH rdx, VADD
    plain_bc += bytes([3]) + struct.pack("<Q", 0x7777)     # VPUSH_IMM 0x7777
    plain_bc += bytes([5])                                 # VXOR
    plain_bc += bytes([3]) + struct.pack("<Q", 99)         # VPUSH_IMM 99
    plain_bc += bytes([4, 0xFF])                           # VADD, VHALT
    bc_len = len(plain_bc)  # 23 bytes
    enc_bc = bytes(plain_bc[i] ^ ((0x5A + i) & 0xFF) for i in range(bc_len))

    text = bytearray()
    # Unpacker @ 0x140001000: decrypts `bc_len` bytes from 0x140002000 -> 0x140003100
    text += b"\x49\xB8" + struct.pack("<Q", 0x140002000)   # movabs r8, 0x140002000
    text += b"\x49\xB9" + struct.pack("<Q", 0x140003100)   # movabs r9, 0x140003100
    text += b"\x31\xC0"                                    # xor eax, eax (i = 0)
    off_unpack_loop = len(text)
    text += b"\x45\x0F\xB6\x14\x00"                        # movzx r10d, byte ptr [r8 + rax]
    text += b"\x41\x8D\x58\x5A"                            # lea ebx, [r8d + ...]? Careful: preserve rbx!
    # Use r11d (volatile!) instead of ebx:
    text = text[:-4]
    text += b"\x44\x8D\x58\x5A"                            # lea r11d, [rax + 0x5A]
    text += b"\x45\x31\xDA"                                # xor r10d, r11d
    text += b"\x45\x88\x14\x01"                            # mov [r9 + rax], r10b
    text += b"\x48\xFF\xC0"                                # inc rax
    text += b"\x48\x83\xF8" + bytes([bc_len])              # cmp rax, bc_len
    rel_loop = off_unpack_loop - (len(text) + 2)
    text += b"\x7C" + struct.pack("<b", rel_loop)          # jl unpack_loop

    # VM Entry right after unpacker!
    vm_entry_va = 0x140001000 + len(text)
    text += b"\x48\x81\xEC\x00\x01\x00\x00"                # sub rsp, 0x100
    text += b"\x49\x89\xE4"                                # mov r12, rsp
    text += b"\x48\xBE" + struct.pack("<Q", 0x140003100)   # movabs rsi, 0x140003100 (decrypted VIP!)

    def emit_je32() -> int:
        nonlocal text
        text += b"\x0F\x84\x00\x00\x00\x00"
        return len(text) - 4

    def emit_jmp32(target_off: int | None = None) -> int:
        nonlocal text
        text += b"\xE9\x00\x00\x00\x00"
        pos = len(text) - 4
        if target_off is not None:
            struct.pack_into("<i", text, pos, target_off - (pos + 4))
        return pos

    off_disp = len(text)
    text += b"\x0F\xB6\x06\x48\xFF\xC6"                    # movzx eax, byte [rsi]; inc rsi
    text += b"\x83\xF8\x01"; p1 = emit_je32()
    text += b"\x83\xF8\x02"; p2 = emit_je32()
    text += b"\x83\xF8\x03"; p3 = emit_je32()
    text += b"\x83\xF8\x04"; p4 = emit_je32()
    text += b"\x83\xF8\x05"; p5 = emit_je32()
    ph = emit_jmp32()

    off1 = len(text); text += b"\x49\x89\x0C\x24\x49\x83\xC4\x08"; emit_jmp32(off_disp)
    off2 = len(text); text += b"\x49\x89\x14\x24\x49\x83\xC4\x08"; emit_jmp32(off_disp)
    off3 = len(text); text += b"\x48\x8B\x06\x48\x83\xC6\x08\x49\x89\x04\x24\x49\x83\xC4\x08"; emit_jmp32(off_disp)
    off4 = len(text); text += b"\x49\x83\xEC\x08\x49\x8B\x04\x24\x49\x01\x44\x24\xF8"; emit_jmp32(off_disp)
    off5 = len(text); text += b"\x49\x83\xEC\x08\x49\x8B\x04\x24\x49\x31\x44\x24\xF8"; emit_jmp32(off_disp)
    offh = len(text); text += b"\x49\x8B\x44\x24\xF8\x48\x81\xC4\x00\x01\x00\x00\xC3"

    for pos, dst in [(p1, off1), (p2, off2), (p3, off3), (p4, off4), (p5, off5), (ph, offh)]:
        struct.pack_into("<i", text, pos, dst - (pos + 4))

    orig_exe = tmp_path / "enc_vm.exe"
    patched_exe = tmp_path / "enc_vm_devirt.exe"
    ws_dir = tmp_path / "enc_vm.karyo"
    orig_exe.write_bytes(build_pe64_three_sections(bytes(text), enc_bc))

    proj = karyo.create(orig_exe, ws_dir)
    entry_fn = proj.func(0x140001000)
    vm_fn = proj.func(vm_entry_va)

    # 1. Run unpacker up to `vm_entry_va` and snapshot decrypted bytecode at 0x140003100!
    emu = entry_fn.emulate(stop_va=vm_entry_va, snapshot_ranges=[(0x140003100, 32)])
    assert emu.halted_cleanly
    assert emu.snapshots[0x140003100][:bc_len] == bytes(plain_bc)

    # 2. Devirtualize `vm_fn` using the captured Constant bytecode overlay, then stage onto `entry_fn`!
    with proj.experiment("unpack_and_devirt") as exp:
        ov = proj.overlay
        emu.apply_snapshots(ov, const=True, label="decrypted_vm_bytecode")
        dev = vm_fn.devirtualize(overlay=ov)
        ok, err = dev.ir.verify()
        assert ok, err
        assert dev.ir.metrics.block_count == 1
        assert dev.ir.metrics.load_count == 0
        assert dev.ir.metrics.store_count == 0

        # Stage the clean devirtualized IR directly for `entry_fn` (0x140001000) so patching
        # bypasses BOTH the runtime unpacker loop AND the StackVM!
        entry_ir = karyo.project.LiftedIR(dev.ir._handle, project=proj, va=entry_fn.va)
        entry_ir._sync_workspace()
        exp.commit("Unpacked encrypted bytecode via Unicorn and devirtualized VM")

    proj.patch_binary(patched_exe, [entry_fn])
    diff_res = proj.differential_test(entry_fn, patched_exe, num_vectors=24)
    assert diff_res.passed, diff_res.to_dict()
    assert diff_res.total_insns_b * 10 < diff_res.total_insns_a
