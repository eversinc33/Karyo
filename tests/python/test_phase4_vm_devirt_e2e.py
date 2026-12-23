"""Phase 4 E2E VM Devirtualization test suite featuring realistic custom x86-64 VMs:
1. RegTableVM: Register-based VM with a `.data` VMContext struct (`VR0..VR7`), an indirect
   8-entry handler jump table (`jmp [r15 + op*8]`), and a conditional virtual branch (`OP_JZ_VIP`).
2. EncryptedBytecodeVM: Runtime self-decrypting bytecode unpacker + Stack VM devirtualized via
   Unicorn breakpoint memory snapshots -> Constant OverlayMap -> Futamura VIP specialization.
3. AurastealerVM: Auto-discovery via watchpoints, custom_key_fn, and VMEXIT call/re-entry.
"""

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
    text = bytearray()

    def jmp_rel32_to(target_off: int) -> bytes:
        rel = target_off - (len(text) + 5)
        return b"\xE9" + struct.pack("<i", rel)

    text += b"\x56\x41\x56\x41\x57"                        # push rsi; push r14; push r15
    text += b"\x49\xBE" + struct.pack("<Q", 0x140003000)  # movabs r14, 0x140003000 (&VMContext)
    text += b"\x49\x89\x0E"                               # mov [r14], rcx
    text += b"\x49\x89\x56\x08"                           # mov [r14 + 8], rdx
    text += b"\x48\xBE" + struct.pack("<Q", 0x140002100)  # movabs rsi, 0x140002100 (VIP)
    text += b"\x49\xBF" + struct.pack("<Q", 0x140002000)  # movabs r15, 0x140002000 (handler_table)

    off_disp = len(text)
    text += b"\x0F\xB6\x06"                               # movzx eax, byte ptr [rsi]
    text += b"\x83\xE0\x07"                               # and eax, 7
    text += b"\x48\xFF\xC6"                               # inc rsi
    text += b"\x41\xFF\x24\xC7"                           # jmp qword ptr [r15 + rax*8]

    off_h0 = len(text)
    text += b"\x0F\xB6\x06"
    text += b"\x83\xE0\x07"
    text += b"\x4C\x8B\x56\x01"
    text += b"\x4D\x89\x14\xC6"
    text += b"\x48\x83\xC6\x09"
    text += jmp_rel32_to(off_disp)

    off_h1 = len(text)
    text += b"\x0F\xB6\x06"
    text += b"\x83\xE0\x07"
    text += b"\x44\x0F\xB6\x56\x01"
    text += b"\x41\x83\xE2\x07"
    text += b"\x4F\x8B\x1C\xD6"
    text += b"\x4D\x01\x1C\xC6"
    text += b"\x48\x83\xC6\x02"
    text += jmp_rel32_to(off_disp)

    off_h2 = len(text)
    text += b"\x0F\xB6\x06"
    text += b"\x83\xE0\x07"
    text += b"\x44\x0F\xB6\x56\x01"
    text += b"\x41\x83\xE2\x07"
    text += b"\x4F\x8B\x1C\xD6"
    text += b"\x4D\x31\x1C\xC6"
    text += b"\x48\x83\xC6\x02"
    text += jmp_rel32_to(off_disp)

    off_h3 = len(text)
    text += b"\x0F\xB6\x06"
    text += b"\x83\xE0\x07"
    text += b"\x4D\x8B\x14\xC6"
    text += b"\x4C\x8B\x5E\x01"
    text += b"\x48\x83\xC6\x09"
    text += b"\x4D\x85\xD2"
    text += b"\x49\x0F\x44\xF3"
    text += jmp_rel32_to(off_disp)

    off_h4 = len(text)
    text += b"\x49\x8B\x06"
    text += b"\x41\x5F\x41\x5E\x5E"
    text += b"\xC3"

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

    bc = bytearray()
    bc += bytes([3, 1]) + struct.pack("<Q", 0x14000211B)
    bc += bytes([1, 0, 1])
    bc += bytes([0, 2]) + struct.pack("<Q", 0xCAFE)
    bc += bytes([2, 0, 2])
    bc += bytes([4])
    assert 0x140002100 + len(bc) == 0x14000211B
    bc += bytes([0, 2]) + struct.pack("<Q", 0x9999)
    bc += bytes([1, 0, 2])
    bc += bytes([4])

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

    assert len(fn.cfg().blocks) == 1
    assert len(fn.cfg().unresolved_indirect_blocks) == 1

    # Test show_disassembly & find_bytes as requested
    disas_short = fn.show_disassembly(max_insns=6)
    assert len(disas_short) > 0
    pattern_hits = proj.find_bytes(b"\x41\xFF\x24\xC7", section=".text")
    assert len(pattern_hits) >= 1

    with proj.experiment("devirt_reg_table_vm") as exp:
        dev = fn.explore_concolic(
            vpc_expr=karyo.StateExpr.reg("RSI"),
            arenas=[karyo.MemoryArena("vmctx", 0x140003000, 64)],
        )
        ok, err = dev.ir.verify()
        assert ok, err
        assert dev.unique_vstates >= 7
        assert dev.ir.metrics.load_count == 0, dev.ir.text
        assert dev.ir.metrics.store_count == 0, dev.ir.text
        assert dev.ir.metrics.indirect_br_count == 0, dev.ir.text
        assert "switch" not in dev.ir.text, dev.ir.text
        exp.commit("Devirtualized RegTableVM including virtual conditional branch via explore_concolic")

    proj.patch_binary(patched_exe, [fn])

    diff_res = proj.differential_test(fn, patched_exe, num_vectors=32)
    assert diff_res.passed, diff_res.to_dict()
    assert diff_res.total_insns_b * 4 < diff_res.total_insns_a


def test_encrypted_unpacking_bytecode_vm_devirtualization(tmp_path: Path) -> None:
    plain_bc = bytearray()
    plain_bc += bytes([1, 2, 4])
    plain_bc += bytes([3]) + struct.pack("<Q", 0x7777)
    plain_bc += bytes([5])
    plain_bc += bytes([3]) + struct.pack("<Q", 99)
    plain_bc += bytes([4, 0xFF])
    bc_len = len(plain_bc)
    enc_bc = bytes(plain_bc[i] ^ ((0x5A + i) & 0xFF) for i in range(bc_len))

    text = bytearray()
    text += b"\x49\xB8" + struct.pack("<Q", 0x140002000)
    text += b"\x49\xB9" + struct.pack("<Q", 0x140003100)
    text += b"\x31\xC0"
    off_unpack_loop = len(text)
    text += b"\x45\x0F\xB6\x14\x00"
    text += b"\x44\x8D\x58\x5A"
    text += b"\x45\x31\xDA"
    text += b"\x45\x88\x14\x01"
    text += b"\x48\xFF\xC0"
    text += b"\x48\x83\xF8" + bytes([bc_len])
    rel_loop = off_unpack_loop - (len(text) + 2)
    text += b"\x7C" + struct.pack("<b", rel_loop)

    vm_entry_va = 0x140001000 + len(text)
    text += b"\x56\x41\x54"
    text += b"\x48\x81\xEC\x00\x01\x00\x00"
    text += b"\x49\x89\xE4"
    text += b"\x48\xBE" + struct.pack("<Q", 0x140003100)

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
    text += b"\x0F\xB6\x06\x48\xFF\xC6"
    text += b"\x83\xF8\x01"; p1 = emit_je32()
    text += b"\x83\xF8\x02"; p2 = emit_je32()
    text += b"\x83\xF8\x03"; p3 = emit_je32()
    text += b"\x83\xF8\x04"; p4 = emit_je32()
    text += b"\x83\xF8\x05"; p5 = emit_je32()
    ph = emit_jmp32()

    off1 = len(text); text += b"\x49\x89\x0C\x24\x49\x83\xC4\x08"; emit_jmp32(off_disp)
    off2 = len(text); text += b"\x49\x89\x14\x24\x49\x83\xC4\x08"; emit_jmp32(off_disp)
    off3 = len(text); text += b"\x48\x8B\x06\x48\x83\xC6\x08\x49\x89\x04\x24\x49\x83\xC4\x08"; emit_jmp32(off_disp)
    off4 = len(text); text += b"\x49\x83\xEC\x08\x49\x89\x04\x24\x49\x01\x44\x24\xF8"; emit_jmp32(off_disp)
    off5 = len(text); text += b"\x49\x83\xEC\x08\x49\x89\x04\x24\x49\x31\x44\x24\xF8"; emit_jmp32(off_disp)
    offh = len(text); text += b"\x49\x8B\x44\x24\xF8\x48\x81\xC4\x00\x01\x00\x00\x41\x5C\x5E\xC3"

    for pos, dst in [(p1, off1), (p2, off2), (p3, off3), (p4, off4), (p5, off5), (ph, offh)]:
        struct.pack_into("<i", text, pos, dst - (pos + 4))

    orig_exe = tmp_path / "enc_vm.exe"
    patched_exe = tmp_path / "enc_vm_devirt.exe"
    ws_dir = tmp_path / "enc_vm.karyo"
    orig_exe.write_bytes(build_pe64_three_sections(bytes(text), enc_bc))

    proj = karyo.create(orig_exe, ws_dir)
    entry_fn = proj.func(0x140001000)
    vm_fn = proj.func(vm_entry_va)

    emu = entry_fn.emulate(stop_va=vm_entry_va, snapshot_ranges=[(0x140003100, 32)])
    assert emu.halted_cleanly
    assert emu.snapshots[0x140003100][:bc_len] == bytes(plain_bc)

    with proj.experiment("unpack_and_devirt") as exp:
        ov = proj.overlay
        emu.apply_snapshots(ov, const=True, label="decrypted_vm_bytecode")
        dev = vm_fn.explore_concolic(
            vpc_expr=karyo.StateExpr.reg("RSI"),
            overlay=ov,
        )
        ok, err = dev.ir.verify()
        assert ok, err
        assert dev.ir.metrics.block_count == 1
        assert dev.ir.metrics.load_count == 0
        assert dev.ir.metrics.store_count == 0

        entry_ir = karyo.project.LiftedIR(dev.ir._handle, project=proj, va=entry_fn.va)
        entry_ir._sync_workspace()
        exp.commit("Unpacked encrypted bytecode via Unicorn and devirtualized VM via explore_concolic")

    proj.patch_binary(patched_exe, [entry_fn])
    diff_res = proj.differential_test(entry_fn, patched_exe, num_vectors=24)
    assert diff_res.passed, diff_res.to_dict()
    assert diff_res.total_insns_b * 10 < diff_res.total_insns_a


def test_aurastealer_style_vm_auto_discovery_custom_key_and_vmexit_call(tmp_path: Path) -> None:
    """Builds Test VM #4 (`AurastealerVM`):
    - Native helper `native_mul3_plus1 @ 0x140001300`: `lea rax, [rcx + rcx*2 + 1]; ret` (`48 8D 04 49 48 FF C0 C3`).
    - Protected stub `@ 0x140001320`: `push 0x200; jmp 0x140001000` (`VMENTER` with bytecode RVA).
    - `VMENTER` initializes VM context in `.data` @ 0x140003000 (`rbp`), initializes handler table
      @ 0x140003100 on first run, decrypts direct-threaded opcodes with a rolling XOR key at `[rbp+0x28]`,
      executes a VMEXIT call + re-entry to `native_mul3_plus1(rcx)` followed by `^ rdx`, and returns!
    """
    text = bytearray(0x400)

    # 1. Unvirtualized native helper @ 0x140001300: rax = rcx * 3 + 1
    native_fn_code = b"\x48\x8D\x04\x49\x48\xFF\xC0\xC3"  # lea rax, [rcx + rcx*2]; inc rax; ret
    text[0x300 : 0x300 + len(native_fn_code)] = native_fn_code

    # 2. Protected function stub @ 0x140001320:
    #    push 0x200 (bytecode offset in .rdata: 0x140002200 - 0x140002000)
    #    jmp 0x140001000 (VMENTER)
    stub = bytearray()
    stub += b"\x68" + struct.pack("<I", 0x140002100 - 0x140000000)  # push 0x2100 (bytecode RVA)
    stub_jmp_off = 0x320 + len(stub)
    stub += b"\xE9" + struct.pack("<i", 0x000 - (stub_jmp_off + 5))
    text[0x320 : 0x320 + len(stub)] = stub

    # 3. Direct-threaded rolling-key VM @ 0x140001000 .. 0x1400012FF:
    #    Context @ 0x140003000 (RBP):
    #      [rbp + 0x00] = vreg0 (initial RCX)
    #      [rbp + 0x08] = vreg1 (initial RDX)
    #      [rbp + 0x18] = saved caller return RIP
    #      [rbp + 0x20] = VIP
    #      [rbp + 0x28] = rolling key (u32)
    #      [rbp + 0x30] = handler_table_ptr (0x140003100, initialized lazily on first run!)
    vm = bytearray()
    # VMENTER @ 0x140001000: pop rax (bytecode RVA); pop r11 (caller ret RIP); save r11 & args
    vm += b"\x58"                                              # pop rax (rva)
    vm += b"\x41\x5B"                                          # pop r11 (caller ret addr)
    vm += b"\x55\x56\x57"                                      # push rbp; push rsi; push rdi
    vm += b"\x48\xBD" + struct.pack("<Q", 0x140003000)         # movabs rbp, 0x140003000
    vm += b"\x4C\x89\x5D\x18"                                  # mov [rbp+0x18], r11
    vm += b"\x48\x89\x4D\x00"                                  # mov [rbp+0x00], rcx
    vm += b"\x48\x89\x55\x08"                                  # mov [rbp+0x08], rdx
    vm += b"\x49\xBA" + struct.pack("<Q", 0x140000000)         # movabs r10, 0x140000000
    vm += b"\x4C\x01\xD0"                                      # add rax, r10
    vm += b"\x48\x89\x45\x20"                                  # mov [rbp+0x20], rax (VIP)
    vm += b"\xC7\x45\x28\x5A\x00\x00\x00"                      # mov dword ptr [rbp+0x28], 0x5A (rolling key)

    # Lazy init check: cmp qword ptr [rbp+0x30], 0; jnz dispatch
    vm += b"\x48\x83\x7D\x30\x00"
    jnz_init_done = len(vm)
    vm += b"\x0F\x85\x00\x00\x00\x00"

    # Build handler table at 0x140003100 from RVA table at 0x140002000 (4 entries)
    vm += b"\x48\xBF" + struct.pack("<Q", 0x140003100)         # movabs rdi, 0x140003100
    vm += b"\x48\x89\x7D\x30"                                  # mov [rbp+0x30], rdi
    vm += b"\x48\xBE" + struct.pack("<Q", 0x140002000)         # movabs rsi, 0x140002000
    for i in range(4):
        vm += b"\x8B\x46" + bytes([i * 4])                     # mov eax, [rsi + i*4]
        vm += b"\x4C\x01\xD0"                                  # add rax, r10 (ImageBase)
        vm += b"\x48\x89\x47" + bytes([i * 8])                 # mov [rdi + i*8], rax

    # DISPATCH @ off_disp:
    off_disp = len(vm)
    struct.pack_into("<i", vm, jnz_init_done + 2, off_disp - (jnz_init_done + 6))
    # rsi = [rbp+0x20]; al = [rsi] ^ byte([rbp+0x28]); [rbp+0x20] = rsi+1; [rbp+0x28] = ([rbp+0x28] + 0x13) & 0xFF
    vm += b"\x48\x8B\x75\x20"                                  # mov rsi, [rbp+0x20]
    vm += b"\x0F\xB6\x06"                                      # movzx eax, byte ptr [rsi]
    vm += b"\x8B\x55\x28"                                      # mov edx, [rbp+0x28]
    vm += b"\x31\xD0"                                          # xor eax, edx
    vm += b"\x25\x03\x00\x00\x00"                              # and eax, 3
    vm += b"\x83\xC2\x13\x81\xE2\xFF\x00\x00\x00"              # add edx, 0x13; and edx, 0xFF
    vm += b"\x89\x55\x28"                                      # mov [rbp+0x28], edx
    vm += b"\x48\xFF\xC6\x48\x89\x75\x20"                      # inc rsi; mov [rbp+0x20], rsi
    vm += b"\x48\x8B\x7D\x30"                                  # mov rdi, [rbp+0x30]
    vm += b"\x48\x8B\x04\xC7"                                  # mov rax, [rdi + rax*8]
    vm += b"\x50\xC3"                                          # push rax; ret! (push;ret dispatch!)

    def jmp_disp() -> None:
        rel = off_disp - (len(vm) + 5)
        vm.extend(b"\xE9" + struct.pack("<i", rel))

    # Handler 0 (VMEXIT_CALL): reads u64 target VA from [VIP], advances VIP+8, sets rcx=[rbp+0x00],
    # pushes re-entry stub VA onto stack, and `jmp target_va`!
    off_h0 = len(vm)
    off_reentry_patch_mov = len(vm)
    vm += b"\x49\xBB\x00\x00\x00\x00\x00\x00\x00\x00"          # movabs r11, reentry_va (patched below)
    vm += b"\x48\x8B\x75\x20"                                  # mov rsi, [rbp+0x20]
    vm += b"\x48\x8B\x06"                                      # mov rax, [rsi] (callee VA)
    vm += b"\x48\x83\xC6\x08\x48\x89\x75\x20"                  # add rsi, 8; mov [rbp+0x20], rsi
    vm += b"\x48\x8B\x4D\x00"                                  # mov rcx, [rbp+0x00]
    vm += b"\x48\x83\xEC\x38"                                  # sub rsp, 0x38 (align 16B + Win64 shadow space)
    vm += b"\x41\x53"                                          # push r11 (re-entry return address)
    vm += b"\xFF\xE0"                                          # jmp rax (VMEXIT external jump-call!)

    # Re-entry stub after external call returns:
    off_reentry = len(vm)
    struct.pack_into("<Q", vm, off_reentry_patch_mov + 2, 0x140001000 + off_reentry)
    vm += b"\x48\x83\xC4\x38"                                  # add rsp, 0x38
    vm += b"\x48\xBD" + struct.pack("<Q", 0x140003000)         # movabs rbp, 0x140003000
    vm += b"\x48\x89\x45\x00"                                  # mov [rbp+0x00], rax (store return val)
    jmp_disp()

    # Handler 1 (XOR_V0_V1): [rbp+0x00] ^= [rbp+0x08]
    off_h1 = len(vm)
    vm += b"\x48\x8B\x45\x08\x48\x31\x45\x00"                  # mov rax, [rbp+8]; xor [rbp+0], rax
    jmp_disp()

    # Handler 2 (NOP_KEY_MIX): mixes rolling key with VIP low byte
    off_h2 = len(vm)
    jmp_disp()

    # Handler 3 (VMEXIT_RET): rax = [rbp+0x00]; restore rdi/rsi/rbp; push [rbp+0x18]; ret
    off_h3 = len(vm)
    vm += b"\x48\x8B\x45\x00"                                  # mov rax, [rbp+0x00]
    vm += b"\x4C\x8B\x5D\x18"                                  # mov r11, [rbp+0x18]
    vm += b"\x5F\x5E\x5D"                                      # pop rdi; pop rsi; pop rbp
    vm += b"\x41\x53"                                          # push r11
    vm += b"\xC3"                                              # ret

    assert len(vm) <= 0x300
    text[0x000 : len(vm)] = vm

    # Build .rdata:
    #   0x000: 4 handler RVAs (0x1000 + off_h0..h3)
    #   0x100: rolling-key encrypted bytecode:
    #     op 0 (call 0x140001300), op 2 (nop), op 1 (xor v1), op 3 (ret)
    rdata = bytearray(0x200)
    struct.pack_into("<4I", rdata, 0x00, 0x1000 + off_h0, 0x1000 + off_h1, 0x1000 + off_h2, 0x1000 + off_h3)

    bc = bytearray()
    key = 0x5A
    def emit_op(op: int, imm_qword: int | None = None) -> None:
        nonlocal key
        bc.append((op ^ key) & 0xFF)
        key = (key + 0x13) & 0xFF
        if imm_qword is not None:
            bc.extend(struct.pack("<Q", imm_qword))

    emit_op(0, 0x140001300)  # v0 = native_mul3_plus1(rcx)
    emit_op(2)               # nop
    emit_op(1)               # v0 ^= rdx
    emit_op(3)               # return v0
    rdata[0x100 : 0x100 + len(bc)] = bc

    data = b"\x00" * 0x300
    orig_exe = tmp_path / "aura_vm.exe"
    patched_exe = tmp_path / "aura_vm_clean.exe"
    ws_dir = tmp_path / "aura_vm.karyo"
    orig_exe.write_bytes(build_pe64_three_sections(bytes(text), bytes(rdata), data))

    proj = karyo.create(orig_exe, ws_dir)
    fn = proj.func(0x140001320)

    # Step A: Auto-discover VM context & lazy-initialized handler table via Unicorn watchpoints!
    emu = fn.emulate(
        regs={"rcx": 10, "rdx": 5},
        map_teb_peb=True,
        watch_write_ranges=[(0x140003000, 0x200)],
        snapshot_ranges=[(0x140003000, 0x200)],
        stop_after_indirect_jumps=1,
    )
    assert any(w.addr == 0x140003030 and w.value == 0x140003100 for w in emu.mem_writes)
    htbl_snap = emu.snapshots[0x140003000][0x100:0x120]
    assert struct.unpack("<4Q", htbl_snap)[0] == 0x140001000 + off_h0

    # Step B: Devirtualize with StateExpr + Python custom_key_fn + CallBoundarySpec!
    callback_invocations = 0

    def custom_key_fn(state: karyo.ConcolicStateProxy, next_addr: int, default_ctx: int) -> int:
        nonlocal callback_invocations
        callback_invocations += 1
        rkey = state.mem(0x140003028, 4)
        if rkey is not None:
            return (default_ctx ^ ((rkey * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        return default_ctx

    with proj.experiment("aurastealer_concolic") as exp:
        ov = proj.overlay
        # Mark lazily-built handler table @ 0x140003100 as Constant and [rbp+0x30] pointer initialized!
        ov.add_mutable(0x140003000, emu.snapshots[0x140003000][:0x100], label="vm_ctx_init")
        ov.add_const(0x140003100, htbl_snap, label="relocated_handler_table")

        node_key = karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.mem(karyo.StateExpr.reg("RBP") + 0x20, 8),
            track_rsp_in_ranges=[(0x140001000, 0x140001300)],
            custom_key_fn=custom_key_fn,
        )
        call_boundary = karyo.CallBoundarySpec(
            entry_end_va=0x140001330,
            internal_ranges=[(0x140001000, 0x140001300)],
            external_ranges=[(0x140001300, 0x140001320)],
        )

        dev = fn.explore_concolic(
            config=karyo.ConcolicConfig(
                entry_va=0x140001320,
                memory=karyo.ConcolicMemorySpec(
                    arenas=[karyo.MemoryArena("vmctx", 0x140003000, 0x80)],
                ),
                node_key=node_key,
                call_boundary=call_boundary,
            ),
            overlay=ov,
        )
        ok, err = dev.ir.verify()
        assert ok, err
        assert callback_invocations > 0
        assert dev.external_calls == 1, dev.ir.text
        assert "__karyo_va_140001300" in dev.ir.text, dev.ir.text
        assert dev.ir.metrics.indirect_br_count == 0, dev.ir.text
        exp.commit("Devirtualized rolling-key direct-threaded VM with VMEXIT native helper call")

    # Step C: Patch PE (wiping dead VM bytecode handler region) and verify equivalence!
    proj.patch_binary(patched_exe, [fn], wipe_ranges=[(0x140001000, 0x200)])
    cases = [
        karyo.InputCase(args=[10, 5]),
        karyo.InputCase(args=[0, 0x1234]),
        karyo.InputCase(args=[0x777, 0xCAFE]),
    ]
    eq = fn.verify_by_emulation(candidate=patched_exe, inputs=cases)
    assert eq.passed, eq.to_dict()


def test_phase6_1_fast_watchpoints_wildcard_pattern_operands_and_batch_concolic(tmp_path: Path) -> None:
    """Verifies the 4 high-leverage Phase 6.1 primitives:
    1. `watch_pcs` / `break_on_pcs` / `capture_write_regs` fast-path emulation (`record_trace=False`).
    2. `find_pattern` masked hex wildcard scanning (`??` and nibble `?` wildcards).
    3. Structured Zydis `operands` in `proj.disasm(...)` and `proj.pdata_entries`.
    4. Shared-cache `proj.explore_concolic_batch(...)` across multiple VM functions.
    """
    text, rdata = build_reg_table_vm_with_branch()
    # Add a second VM function entry at 0x140001200 that swaps rcx/rdx (`xchg rcx, rdx; jmp 0x140001000`)
    text_buf = bytearray(0x400)
    text_buf[: len(text)] = text
    stub2 = bytearray(b"\x48\x87\xCA")  # xchg rcx, rdx
    stub2 += b"\xE9" + struct.pack("<i", 0x000 - (0x200 + len(stub2) + 5))
    text_buf[0x200 : 0x200 + len(stub2)] = stub2
    # Add a distinctive `lock cmpxchg [rbx + rbp*1 + 0x10], ecx` gadget at 0x140001240:
    # F0 0F B1 4C 2B 10
    text_buf[0x240 : 0x246] = b"\xF0\x0F\xB1\x4C\x2B\x10"

    orig_exe = tmp_path / "p61_vm.exe"
    ws_dir = tmp_path / "p61_vm.karyo"
    orig_exe.write_bytes(build_pe64_three_sections(bytes(text_buf), rdata))

    proj = karyo.create(orig_exe, ws_dir)

    # 1. Test `find_pattern` with `??` byte wildcards and `4?` nibble wildcards!
    hits_wc = proj.find_pattern("F0 0F B1 ?? 2B ??", section=".text")
    assert 0x140001240 in hits_wc
    hits_nib = proj.find_pattern("4? FF 24 C7", section=".text")
    assert len(hits_nib) >= 1
    disp_jmp_va = hits_nib[0]

    # 2. Test structured Zydis `operands` on `lock cmpxchg [rbx+rbp*1+0x10], ecx` @ 0x140001240!
    insns = proj.disasm(0x140001240, max_insns=1)
    assert len(insns) == 1
    ops = insns[0]["operands"]
    assert len(ops) == 2
    assert ops[0]["type"] == "mem"
    assert ops[0]["base_reg"] == "rbx"
    assert ops[0]["index_reg"] == "rbp"
    assert ops[0]["scale"] == 1
    assert ops[0]["disp"] == 0x10
    assert ops[1]["type"] == "reg"
    assert ops[1]["reg"] == "ecx"
    assert isinstance(proj.pdata_entries, list)

    # 3. Test fast-path `watch_pcs`, `capture_write_regs`, and `break_on_pcs` (`record_trace=False`)!
    emu_wp = proj.emulate(
        0x140001000,
        regs={"rcx": 7, "rdx": 9},
        record_trace=False,
        watch_pcs=[disp_jmp_va],
        watch_write_ranges=[(0x140003000, 64)],
        capture_write_regs=True,
    )
    assert emu_wp.halted_cleanly
    assert len(emu_wp.executed_pcs) == 0  # global trace hook skipped!
    assert len(emu_wp.bp_hits) >= 4
    assert emu_wp.bp_hits[0].pc == disp_jmp_va
    assert emu_wp.bp_hits[0].regs["r15"] == 0x140002000  # handler table base in R15!
    assert len(emu_wp.mem_writes) >= 2
    assert emu_wp.mem_writes[0].pc != 0  # exact RIP read on write event even without UC_HOOK_CODE!
    assert emu_wp.mem_writes[0].regs["r14"] == 0x140003000

    emu_bp = proj.emulate(
        0x140001000,
        regs={"rcx": 42, "rdx": 99},
        record_trace=False,
        break_on_pcs=[disp_jmp_va],
    )
    assert emu_bp.halted_cleanly
    assert len(emu_bp.bp_hits) == 1
    assert emu_bp.bp_hits[0].pc == disp_jmp_va
    assert emu_bp.bp_hits[0].regs["rsi"] >= 0x140002100

    # 4. Test shared-cache `explore_concolic_batch` across both VM entry points!
    with proj.experiment("batch_devirt") as exp:
        cfgs = [
            karyo.ConcolicConfig(
                entry_va=0x140001000,
                memory=karyo.ConcolicMemorySpec(
                    arenas=[karyo.MemoryArena("vmctx", 0x140003000, 64)],
                ),
                node_key=karyo.NodeKeySpec(vpc_expr=karyo.StateExpr.reg("RSI")),
            ),
            karyo.ConcolicConfig(
                entry_va=0x140001200,
                memory=karyo.ConcolicMemorySpec(
                    arenas=[karyo.MemoryArena("vmctx", 0x140003000, 64)],
                ),
                node_key=karyo.NodeKeySpec(vpc_expr=karyo.StateExpr.reg("RSI")),
            ),
        ]
        batch_res = proj.explore_concolic_batch(cfgs)
        assert len(batch_res) == 2
        for r in batch_res:
            ok, err = r.ir.verify()
            assert ok, err
            assert r.ir.metrics.load_count == 0
            assert r.ir.metrics.store_count == 0
            assert r.ir.metrics.indirect_br_count == 0
        exp.commit("Batch devirtualized two VM functions with shared SLEIGH block cache")

    eq1 = proj.func(0x140001000).verify_by_emulation(inputs=[karyo.InputCase(args=[5, 0]), karyo.InputCase(args=[5, 1])])
    eq2 = proj.func(0x140001200).verify_by_emulation(inputs=[karyo.InputCase(args=[0, 5]), karyo.InputCase(args=[1, 5])])
    assert eq1.passed and eq2.passed


def test_emulate_watch_read_ranges_project_and_function(tmp_path: Path) -> None:
    """Verifies symmetric `watch_read_ranges` / `MemReadEvent` on `Project.emulate` and `Function.emulate`."""
    code = (
        b"\x8A\x08"  # mov cl, byte ptr [rax]
        b"\x66\x8B\x10"  # mov dx, word ptr [rax]
        b"\x44\x8B\x00"  # mov r8d, dword ptr [rax]
        b"\x4C\x8B\x08"  # mov r9, qword ptr [rax]
        b"\x48\x83\x00\x01"  # add qword ptr [rax], 1
        b"\xC3"  # ret
    )
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "read_watch_ws")
    ov = proj.overlay
    ov.add_mutable(0x140003000, struct.pack("<Q", 0x8877665544332211) + b"\x00" * 0xFF8, label="rw_data")

    emu = proj.emulate(
        0x140001000,
        regs={"rax": 0x140003000, "rbx": 0xDEADBEEF11223344},
        overlay=ov,
        record_trace=False,
        watch_read_ranges=[(0x140003000, 8), (0x140003004, 8)],
        watch_write_ranges=[(0x140003000, 8)],
        capture_read_regs=True,
    )
    assert emu.halted_cleanly
    assert len(emu.executed_pcs) == 0
    assert len(emu.mem_reads) == 5
    assert all(isinstance(r, karyo.MemReadEvent) for r in emu.mem_reads)
    assert [(r.size, r.value) for r in emu.mem_reads] == [
        (1, 0x11),
        (2, 0x2211),
        (4, 0x44332211),
        (8, 0x8877665544332211),
        (8, 0x8877665544332211),
    ]
    assert [r.pc for r in emu.mem_reads] == [0x140001000, 0x140001002, 0x140001005, 0x140001008, 0x14000100B]
    assert all(r.addr == 0x140003000 for r in emu.mem_reads)
    assert all(isinstance(r.step, int) for r in emu.mem_reads)
    assert emu.mem_reads[0].regs["rbx"] == 0xDEADBEEF11223344
    assert emu.mem_reads[4].regs["rip"] == 0x14000100B
    assert len(emu.mem_writes) == 1
    assert emu.mem_writes[0].value == 0x8877665544332212

    fn_emu = proj.func(0x140001000).emulate(
        regs={"rax": 0x140003000},
        overlay=ov,
        record_trace=False,
        watch_read_ranges=[(0x140003000, 8)],
        max_read_events=2,
        capture_read_regs=False,
    )
    assert fn_emu.halted_cleanly
    assert len(fn_emu.mem_reads) == 2
    assert [(r.size, r.value) for r in fn_emu.mem_reads] == [(1, 0x11), (2, 0x2211)]
    assert fn_emu.mem_reads[0].regs == {}
