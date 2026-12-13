"""Phase 4.5 Hardening E2E tests:
1. Relocated-PE `verify_by_emulation` on an obfuscated `djb2` string hash reading a `.data`
   global seed (`5381`), using Remus-style `.data` 2-way `setnz` indirect branches + MBA + >4 loop iters.
2. Lumma-style signed binary-search CFF (`jnle`/`jz`) + shared optimization-block merger +
   modular opaque predicate (`0x139F * x - 1 == x`) + 6th Win64 caller stack argument (`[rsp+0x30]`).
"""

from __future__ import annotations

import struct
from pathlib import Path

import karyo
from karyo import InputCase, passes
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def _ref_djb2(s: bytes, seed: int = 5381) -> int:
    h = seed
    for b in s:
        if b == 0:
            break
        h = (((h << 5) + h) + b) & 0xFFFFFFFF
    return h


def test_obfuscated_djb2_with_data_global_and_indirect_branch_verify_by_emulation(
    tmp_path: Path,
) -> None:
    """Tests:
    - `.data` global `5381` at `0x140003000` (proving relocated-PE in-memory linking preserves globals!)
    - Remus-style `.data` 2-entry indirect branch `setnz al; lea r10, [0x140003010]; jmp [r10 + rax*8]`
      automatically recovered via `SelectInst` SMT constant-table resolution!
    - Sound `SmtOpaquePred` on a multi-iteration `djb2` string loop (>15 iterations on `"RtlAllocateHeap"`)!
    - `exp.verify_by_emulation(fn, inputs=[InputCase(args=["RtlAllocateHeap"]), ...])`!
    """
    # Assemble obfuscated x64 djb2(const char* rcx):
    #   eax = dword [0x140003000]        ; mutable .data global seed (5381)!
    # loop_hdr:
    #   movzx edx, byte [rcx]
    #   xor r9d, r9d
    #   test dl, dl
    #   setnz r9b
    #   lea r10, [0x140003010]           ; .data 2-way jump table -> [ret_bb, body_bb]
    #   jmp [r10 + r9*8]
    # body_bb:
    #   r8d = eax; shl r8d, 5
    #   ; MBA add: r8d = (r8d ^ eax) + 2*(r8d & eax)
    #   r11d = r8d; xor r8d, eax; and r11d, eax; shl r11d, 1; add r8d, r11d
    #   add r8d, edx
    #   mov eax, r8d
    #   inc rcx
    #   jmp loop_hdr
    # ret_bb:
    #   ret
    text = bytearray()
    # mov eax, [rip + disp32] -> 0x140003000 (rip_next = 0x140001006)
    text += b"\x8B\x05" + struct.pack("<i", 0x140003000 - 0x140001006)

    off_loop = len(text)
    text += b"\x0F\xB6\x11"                  # movzx edx, byte ptr [rcx]
    text += b"\x45\x31\xC9"                  # xor r9d, r9d
    text += b"\x84\xD2"                      # test dl, dl
    text += b"\x41\x0F\x95\xC1"              # setnz r9b
    rip_after_lea = 0x140001000 + len(text) + 7
    text += b"\x4C\x8D\x15" + struct.pack("<i", 0x140003010 - rip_after_lea)  # lea r10, [0x140003010]
    text += b"\x43\xFF\x24\xCA"              # jmp qword ptr [r10 + r9*8]

    off_body = len(text)
    text += b"\x41\x89\xC0"                  # mov r8d, eax
    text += b"\x41\xC1\xE0\x05"              # shl r8d, 5
    text += b"\x45\x89\xC3"                  # mov r11d, r8d
    text += b"\x41\x31\xC0"                  # xor r8d, eax
    text += b"\x41\x21\xC3"                  # and r11d, eax
    text += b"\x41\xD1\xE3"                  # shl r11d, 1
    text += b"\x45\x01\xD8"                  # add r8d, r11d
    text += b"\x41\x01\xD0"                  # add r8d, edx
    text += b"\x44\x89\xC0"                  # mov eax, r8d
    text += b"\x48\xFF\xC1"                  # inc rcx
    rel_back = off_loop - (len(text) + 5)
    text += b"\xE9" + struct.pack("<i", rel_back)

    off_ret = len(text)
    text += b"\xC3"                          # ret

    # .data @ 0x140003000:
    #   +0x00: uint32_t g_seed = 5381 (MUTABLE global — NOT marked const!)
    #   +0x10: uint64_t jtable[2] = [0x140001000 + off_ret, 0x140001000 + off_body]
    data = bytearray(0x200)
    struct.pack_into("<I", data, 0x00, 5381)
    struct.pack_into("<QQ", data, 0x10, 0x140001000 + off_ret, 0x140001000 + off_body)

    exe_path = tmp_path / "djb2_obf.exe"
    ws_dir = tmp_path / "djb2_obf.karyo"
    exe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x100, bytes(data)))

    proj = karyo.create(exe_path, ws_dir)
    fn = proj.func(0x140001000)

    # Static CFG is 1 block (entry falls into loop header and stops at `.data` indirect jump)
    assert len(fn.cfg().blocks) == 1
    assert len(fn.cfg().unresolved_indirect_blocks) == 1

    # Mark ONLY the jump table (`0x140003010`, 16 bytes) constant while keeping `g_seed` (`0x140003000`) mutable!
    with proj.experiment("deobf_djb2") as exp:
        ov = fn.overlay.clone()
        assert ov.mark_const(0x140003010, 16)
        res = fn.resolve_indirect_jumps(overlay=ov, opt_pipeline=passes.DEOBF_SMT_PIPELINE)
        assert len(res.cfg.blocks) == 4
        assert len(res.cfg.unresolved_indirect_blocks) == 0
        ok, err = res.ir.verify()
        assert ok, err

        # Validate equivalence in-memory via relocated-PE Unicorn emulation across string inputs
        # AND a custom `.data` global seed override (`g_seed = 9999`)!
        cases = [
            InputCase(args=["RtlAllocateHeap"]),
            InputCase(args=["CreateFileW"]),
            InputCase(args=[""]),
            InputCase(args=["CustomGlobalSeedTest"], mem={0x140003000: struct.pack("<I", 9999)}),
        ]
        eq = exp.verify_by_emulation(fn, inputs=cases)
        assert eq.passed, eq.to_dict()
        assert eq.vectors_tested == 4
        exp.commit("Recovered .data jump table, simplified MBA, and verified djb2 via emulation")

    # Sanity-check actual djb2 numeric output
    emu_out = fn.emulate(
        regs={"rcx": 0x140003100},
        overlay=proj.overlay.clone().add_mutable(0x140003100, b"RtlAllocateHeap\x00"),
    )
    assert (emu_out.final_regs["rax"] & 0xFFFFFFFF) == _ref_djb2(b"RtlAllocateHeap")


def test_lumma_style_opt_block_cff_opaque_and_6th_stack_arg(tmp_path: Path) -> None:
    """Tests:
    - Signed binary-search CFF dispatcher (`cmp eax, C; jnle ...`)
    - Shared 'optimization block' merger (`mov r10, r11; jmp disp`)
    - Lumma-style modular opaque predicate (`0x139F * ecx - 1 == ecx`)
    - 6th Win64 caller stack argument (`[rsp + 0x30]`) promoted via `@llvm.addressofreturnaddress()`!
    """
    # Function semantics: `((rcx + rdx) ^ r8) + arg5_on_stack` (where arg5 is 6th param at `[rsp+0x30]`)
    text = bytearray()
    # Entry: eax = 0x90000001 (signed negative: -1879048191)
    text += b"\xB8\x01\x00\x00\x90"          # mov eax, 0x90000001

    off_disp = len(text)
    text += b"\x3D\x00\x00\x00\xB0"          # cmp eax, 0xB0000000 (-1342177280)
    p_jnle = len(text) + 2; text += b"\x0F\x8F\x00\x00\x00\x00"  # jnle disp_hi
    text += b"\x3D\x01\x00\x00\x90"          # cmp eax, 0x90000001
    p_jz1 = len(text) + 2; text += b"\x0F\x84\x00\x00\x00\x00"   # jz state_1
    text += b"\xEB\xEE"                      # jmp disp (unreachable fallback)

    off_disp_hi = len(text)
    text += b"\x3D\x02\x00\x00\xC0"          # cmp eax, 0xC0000002
    p_jz2 = len(text) + 2; text += b"\x0F\x84\x00\x00\x00\x00"   # jz state_2
    text += b"\xEB\x00"; p_jexit = len(text) - 1                 # jmp state_exit

    # state_1: r11 = rcx + rdx; Lumma opaque `0x139F * ecx - 1 == ecx` -> jump via opt_block with eax=0xC0000002
    off_s1 = len(text)
    text += b"\x4C\x8D\x1C\x11"              # lea r11, [rcx + rdx]
    text += b"\x69\xC1\x9F\x13\x00\x00"      # imul eax, ecx, 0x139F
    text += b"\xFF\xC8"                      # dec eax
    text += b"\x39\xC8"                      # cmp eax, ecx  (ALWAYS FALSE!)
    text += b"\xB8\x02\x00\x00\xC0"          # mov eax, 0xC0000002
    p_opaque_jz = len(text) + 2; text += b"\x0F\x84\x00\x00\x00\x00"  # jz fake_junk
    p_to_opt1 = len(text) + 1; text += b"\xE9\x00\x00\x00\x00"

    off_junk = len(text)
    text += b"\x49\x81\xF3\xAD\xDE\x00\x00"  # xor r11, 0xDEAD (dead junk!)
    text += b"\xB8\x01\x00\x00\x90"
    p_to_opt_junk = len(text) + 1; text += b"\xE9\x00\x00\x00\x00"

    # state_2: r11 = r10 ^ r8; eax = 0x70000003 -> jump via SAME opt_block!
    off_s2 = len(text)
    text += b"\x4D\x89\xD3"                  # mov r11, r10
    text += b"\x4D\x31\xC3"                  # xor r11, r8
    text += b"\xB8\x03\x00\x00\x70"          # mov eax, 0x70000003
    p_to_opt2 = len(text) + 1; text += b"\xE9\x00\x00\x00\x00"

    # Shared 'optimization block': copies r11 -> r10 (vital instruction!) and jumps back to off_disp!
    off_opt = len(text)
    text += b"\x4D\x89\xDA"                  # mov r10, r11
    text += b"\xE9" + struct.pack("<i", off_disp - (len(text) + 5))

    # state_exit: add 6th Win64 stack argument `[rsp + 0x30]` into r10 and return in rax!
    off_exit = len(text)
    text += b"\x4C\x8B\x44\x24\x30"          # mov r8, [rsp + 0x30]
    text += b"\x4D\x01\xC2"                  # add r10, r8
    text += b"\x4C\x89\xD0"                  # mov rax, r10
    text += b"\xC3"                          # ret

    struct.pack_into("<i", text, p_jnle, off_disp_hi - (p_jnle + 4))
    struct.pack_into("<i", text, p_jz1, off_s1 - (p_jz1 + 4))
    struct.pack_into("<i", text, p_jz2, off_s2 - (p_jz2 + 4))
    text[p_jexit] = (off_exit - (p_jexit + 1)) & 0xFF
    struct.pack_into("<i", text, p_opaque_jz, off_junk - (p_opaque_jz + 4))
    struct.pack_into("<i", text, p_to_opt1, off_opt - (p_to_opt1 + 4))
    struct.pack_into("<i", text, p_to_opt_junk, off_opt - (p_to_opt_junk + 4))
    struct.pack_into("<i", text, p_to_opt2, off_opt - (p_to_opt2 + 4))

    exe_path = tmp_path / "lumma_opt.exe"
    patched_path = tmp_path / "lumma_opt_clean.exe"
    ws_dir = tmp_path / "lumma_opt.karyo"
    exe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x100))

    proj = karyo.create(exe_path, ws_dir)
    fn = proj.func(0x140001000)

    with proj.experiment("deobf_lumma_pattern") as exp:
        ir = fn.lift(opt_pipeline=passes.DEOBF_SMT_PIPELINE)
        ok, err = ir.verify()
        assert ok, err
        # Completely unflattened & opaque-eliminated into 1 single basic block!
        assert ir.metrics.block_count == 1, ir.text
        assert "57005" not in ir.text, ir.text  # 0xDEAD junk completely gone!

        cases = [
            InputCase(args=[10, 20, 7, 0, 0, 1000]),
            InputCase(args=[0x12345678, 0x11111111, 0xFF00FF, 0, 0, 0x424242]),
            InputCase(args=[0, 0, 0, 0, 0, 999999]),
        ]
        eq = exp.verify_by_emulation(fn, inputs=cases)
        assert eq.passed, eq.to_dict()
        exp.commit("Unflattened optimization-block CFF, removed modular opaque, preserved 6th stack arg")

    proj.patch_binary(patched_path, [fn])
    eq_disk = fn.verify_by_emulation(candidate=patched_path, inputs=cases)
    assert eq_disk.passed, eq_disk.to_dict()
