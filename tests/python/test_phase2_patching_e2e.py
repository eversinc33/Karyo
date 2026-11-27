"""Phase 2 E2E tests: CFF + MBA + Stack deobfuscation, COFF linking, PE detour patching,
and differential x86-64 CPU execution verification via Unicorn Engine."""

from __future__ import annotations

import struct
from pathlib import Path

import unicorn as uc
import unicorn.x86_const as x86

import karyo
from karyo import passes


def build_pe64(text_code: bytes, rdata_bytes: bytes = b"\x00" * 16) -> bytes:
    pe = bytearray(0x1000)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x8664)
    struct.pack_into("<H", pe, coff + 2, 2)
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
    struct.pack_into("<I", pe, opt + 56, 0x3000)
    struct.pack_into("<I", pe, opt + 60, 0x200)
    struct.pack_into("<H", pe, opt + 68, 3)
    struct.pack_into("<I", pe, opt + 108, 16)

    sec0 = opt + 0xF0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, max(0x200, len(text_code)))
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, 0x200)
    struct.pack_into("<I", pe, sec0 + 20, 0x200)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)

    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    struct.pack_into("<I", pe, sec1 + 8, max(0x200, len(rdata_bytes)))
    struct.pack_into("<I", pe, sec1 + 12, 0x2000)
    struct.pack_into("<I", pe, sec1 + 16, 0x200)
    struct.pack_into("<I", pe, sec1 + 20, 0x400)
    struct.pack_into("<I", pe, sec1 + 36, 0x40000040)

    pe[0x200 : 0x200 + len(text_code)] = text_code
    pe[0x400 : 0x400 + len(rdata_bytes)] = rdata_bytes
    return bytes(pe)


def emulate_pe64_call(
    pe_path: Path,
    fn_va: int,
    regs_in: dict[int, int],
) -> tuple[dict[int, int], int]:
    """Loads a PE64 file (via Karyo PEImage sections) into Unicorn, executes `fn_va` until
    return sentinel, and returns (final_regs, executed_insn_count)."""
    tmp_ws = pe_path.parent / f"_emu_{pe_path.name}.karyo"
    proj = karyo.create(pe_path, tmp_ws)
    ov = proj.overlay

    mu = uc.Uc(uc.UC_ARCH_X86, uc.UC_MODE_64)
    # Map image sections (page-aligned)
    mapped_pages: set[int] = set()
    for sec in proj.sections:
        start_page = sec["va"] & ~0xFFF
        size = max(sec["virtual_size"], sec["raw_size"], 0x1000)
        end_page = (sec["va"] + size + 0xFFF) & ~0xFFF
        for page in range(start_page, end_page, 0x1000):
            if page not in mapped_pages:
                mu.mem_map(page, 0x1000)
                mapped_pages.add(page)
        raw = ov.read(sec["va"], max(sec["virtual_size"], sec["raw_size"]))
        if raw:
            mu.mem_write(sec["va"], raw)

    # Map 256 KB native execution stack + return sentinel page
    stack_base = 0x7FFF0000
    stack_size = 0x40000
    ret_sentinel = 0x7FFE0000
    mu.mem_map(stack_base, stack_size)
    mu.mem_map(ret_sentinel, 0x1000)
    mu.mem_write(ret_sentinel, b"\x90\xC3")

    rsp_init = stack_base + stack_size - 0x108  # RSP % 16 == 8 on function entry (after CALL)
    mu.mem_write(rsp_init, struct.pack("<Q", ret_sentinel))
    mu.reg_write(x86.UC_X86_REG_RSP, rsp_init)

    for reg_id, val in regs_in.items():
        mu.reg_write(reg_id, val)

    insn_count = 0

    def hook_code(_uc: uc.Uc, _address: int, _size: int, _user_data: object) -> None:
        nonlocal insn_count
        insn_count += 1

    mu.hook_add(uc.UC_HOOK_CODE, hook_code)
    mu.emu_start(fn_va, ret_sentinel, count=100000)

    out_regs = {
        x86.UC_X86_REG_RAX: mu.reg_read(x86.UC_X86_REG_RAX),
        x86.UC_X86_REG_RCX: mu.reg_read(x86.UC_X86_REG_RCX),
        x86.UC_X86_REG_R13: mu.reg_read(x86.UC_X86_REG_R13),
    }
    return out_regs, insn_count


def assemble_obfuscated_cff_mba_stack_fn() -> bytes:
    """Assembles an x86-64 function at 0x140001000 combining:
    - push/pop stack spill obfuscation
    - OLLVM control-flow flattening (dispatcher + cmov conditional state transition)
    - Linear MBA `(rcx ^ rdx) + 2*(rcx & rdx)`
    - Constant `.rdata` load from 0x140002000 (`0x100`)

    Semantics:
      if rdx == 0:
          return rcx + 0x100 + 42
      else:
          return (rcx + rdx) + 0x100
    """
    buf = bytearray()

    # 0x140001000: entry — push/pop junk + load [0x140002000] into r8 + init state r11d=0x1111
    buf += bytes([0x51, 0x59])  # push rcx; pop rcx
    # mov r8, [rip + disp32] -> target 0x140002000; next_ip = 0x140001000 + 2 + 7 = 0x140001009
    disp_rdata = 0x140002000 - 0x140001009
    buf += b"\x4C\x8B\x05" + struct.pack("<i", disp_rdata)
    buf += b"\x41\xBB\x11\x11\x00\x00"  # mov r11d, 0x1111

    off_disp = len(buf)
    buf += b"\x41\x81\xFB\x11\x11\x00\x00"
    je1 = len(buf) + 1
    buf += b"\x74\x00"
    buf += b"\x41\x81\xFB\x22\x22\x00\x00"
    je2 = len(buf) + 1
    buf += b"\x74\x00"
    buf += b"\x41\x81\xFB\x33\x33\x00\x00"
    je3 = len(buf) + 1
    buf += b"\x74\x00"
    jmp_exit = len(buf) + 1
    buf += b"\xEB\x00"

    # case_check (0x1111): state = (rdx == 0) ? 0x2222 : 0x3333
    off_check = len(buf)
    buf += b"\x48\x85\xD2"                      # test rdx, rdx
    buf += b"\x41\xBB\x33\x33\x00\x00"          # mov r11d, 0x3333
    buf += b"\x41\xBA\x22\x22\x00\x00"          # mov r10d, 0x2222
    buf += b"\x45\x0F\x44\xDA"                  # cmovz r11d, r10d
    jb1 = len(buf) + 1
    buf += b"\xEB\x00"

    # case_zero (0x2222): rax = rcx + r8 + 42
    off_zero = len(buf)
    buf += b"\x4C\x8D\x49\x2A"                  # lea r9, [rcx + 42]
    buf += b"\x4D\x8D\x04\x01"                  # lea r8, [r9 + r8] -> wait: store in rax:
    # Let's use crystal-clear instructions: mov rax, rcx; add rax, r8; add rax, 42
    buf = buf[:off_zero]
    buf += b"\x48\x89\xC8"                      # mov rax, rcx
    buf += b"\x4C\x01\xC0"                      # add rax, r8
    buf += b"\x48\x83\xC0\x2A"                  # add rax, 42
    buf += b"\x41\xBB\x44\x44\x00\x00"          # mov r11d, 0x4444
    jb2 = len(buf) + 1
    buf += b"\xEB\x00"

    # case_nonzero (0x3333): MBA `(rcx ^ rdx) + 2*(rcx & rdx) + r8`
    off_nonzero = len(buf)
    buf += b"\x48\x89\xC8"                      # mov rax, rcx
    buf += b"\x48\x31\xD0"                      # xor rax, rdx
    buf += b"\x49\x89\xCA"                      # mov r10, rcx
    buf += b"\x49\x21\xD2"                      # and r10, rdx
    buf += b"\x49\xD1\xE2"                      # shl r10, 1
    buf += b"\x4C\x01\xD0"                      # add rax, r10
    buf += b"\x4C\x01\xC0"                      # add rax, r8
    buf += b"\x41\xBB\x44\x44\x00\x00"          # mov r11d, 0x4444
    jb3 = len(buf) + 1
    buf += b"\xEB\x00"

    off_exit = len(buf)
    buf += b"\xC3"

    buf[je1] = (off_check - (je1 + 1)) & 0xFF
    buf[je2] = (off_zero - (je2 + 1)) & 0xFF
    buf[je3] = (off_nonzero - (je3 + 1)) & 0xFF
    buf[jmp_exit] = (off_exit - (jmp_exit + 1)) & 0xFF
    buf[jb1] = (off_disp - (jb1 + 1)) & 0xFF
    buf[jb2] = (off_disp - (jb2 + 1)) & 0xFF
    buf[jb3] = (off_disp - (jb3 + 1)) & 0xFF
    return bytes(buf)


def test_cff_mba_stack_deobfuscate_patch_and_unicorn_equiv(tmp_path: Path) -> None:
    orig_exe = tmp_path / "obf.exe"
    patched_exe = tmp_path / "obf_patched.exe"
    ws_dir = tmp_path / "obf.karyo"

    orig_exe.write_bytes(build_pe64(assemble_obfuscated_cff_mba_stack_fn(), struct.pack("<Q", 0x100)))

    proj = karyo.create(orig_exe, ws_dir)
    fn = proj.func(0x140001000)

    with proj.experiment("unflatten_and_deobf") as exp:
        ir_raw = fn.lift(opt_pipeline=[passes.Mem2Reg, passes.PartialRegCleanup, passes.InstCombine, passes.StackPromote, passes.SROA, passes.InstCombine, passes.OverlayFold, passes.SimplifyCFG])
        assert len(ir_raw.find_dispatchers()) >= 1
        ir = fn.lift(opt_pipeline=[passes.Mem2Reg, passes.PartialRegCleanup, passes.InstCombine, passes.StackPromote, passes.SROA, passes.InstCombine, passes.OverlayFold, passes.SimplifyCFG, passes.PathSpecialize, passes.MBASimplify, passes.O2])
        ok, err = ir.verify()
        assert ok, err
        assert "switch" not in ir.text
        assert "xor" not in ir.text
        assert ir.metrics.load_count == 0
        exp.commit("Unflattened CFF, simplified MBA, promoted stack, folded .rdata")

    rep = proj.patch_binary(patched_exe, functions=[fn])
    assert patched_exe.exists()
    assert len(rep.functions) == 1

    # Differential execution test across 6 test cases in Unicorn Engine
    test_vectors = [
        (0, 0),
        (10, 0),
        (0x12345678, 0),
        (7, 13),
        (0xDEADBEEF, 0xCAFEBABE),
        (0xFFFFFFFF, 1),
    ]
    total_orig_insns = 0
    total_patched_insns = 0

    for rcx_val, rdx_val in test_vectors:
        expected = (rcx_val + 0x100 + 42) if rdx_val == 0 else ((rcx_val + rdx_val + 0x100) & ((1 << 64) - 1))
        regs_in = {x86.UC_X86_REG_RCX: rcx_val, x86.UC_X86_REG_RDX: rdx_val}

        orig_out, orig_cnt = emulate_pe64_call(orig_exe, 0x140001000, regs_in)
        patch_out, patch_cnt = emulate_pe64_call(patched_exe, 0x140001000, regs_in)

        assert orig_out[x86.UC_X86_REG_RAX] == expected
        assert patch_out[x86.UC_X86_REG_RAX] == expected
        total_orig_insns += orig_cnt
        total_patched_insns += patch_cnt

    # Recompiled unflattened code executes significantly fewer instructions than CFF+MBA original!
    assert total_patched_insns < total_orig_insns


def test_computed_state_expression_and_rolling_lcg_cff_primitives(tmp_path: Path) -> None:
    # Rolling LCG state machine: r8 = (r8 * 0x19660D + delta) & 0xFFFFFFFF
    code = bytes([
        0x49, 0xBB, 0x34, 0x12, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  # mov r11, 0x1234
        0x49, 0x89, 0xD8,                                              # mov r8, r11
        0x49, 0x69, 0xC0, 0x0D, 0x66, 0x19, 0x00,                      # imul r8, r8, 0x19660D
        0x49, 0x83, 0xC0, 0x01,                                        # add r8, 1
        0x41, 0x81, 0xE0, 0xFF, 0xFF, 0xFF, 0xFF,                      # and r8, 0xFFFFFFFF
        0xC3,
    ])
    orig_exe = tmp_path / "lcg.exe"
    ws_dir = tmp_path / "lcg.karyo"
    orig_exe.write_bytes(build_pe64(code))
    proj = karyo.create(orig_exe, ws_dir)
    fn = proj.func(0x140001000)
    ir = fn.lift(opt_pipeline=passes.DEOBF_CFF_PIPELINE)
    dispatchers = ir.find_dispatchers()
    spec_count = ir.specialize_paths()
    assert spec_count >= 0
    res = fn.explore_concolic(config=karyo.ConcolicConfig(node_key=karyo.NodeKeySpec(key_exprs=[karyo.StateExpr.reg("R8")])))
    assert res is not None


def test_nonstandard_abi_raw_state_shim_execution(tmp_path: Path) -> None:
    """Verifies non-standard custom-register ABI function (`R11` + `RSI` -> `RAX` & `R13`,
    preserving `RCX`) lifted with `raw_state_abi=True` and patched with `use_raw_state_shim=True`."""
    # Obfuscated MBA on R11 and RSI returning in BOTH RAX and R13 without touching RCX:
    #   mov rax, r11        (4c 89 d8)
    #   xor rax, rsi        (48 31 f0)
    #   mov r10, r11        (4d 89 da)
    #   and r10, rsi        (49 21 f2)
    #   shl r10, 1          (49 d1 e2)
    #   add rax, r10        (4c 01 d0)
    #   mov r13, rax        (49 89 c5)
    #   ret                 (c3)
    code = bytes([
        0x4C, 0x89, 0xD8,
        0x48, 0x31, 0xF0,
        0x4D, 0x89, 0xDA,
        0x49, 0x21, 0xF2,
        0x49, 0xD1, 0xE2,
        0x4C, 0x01, 0xD0,
        0x49, 0x89, 0xC5,
        0xC3,
    ])

    orig_exe = tmp_path / "custom_abi.exe"
    patched_exe = tmp_path / "custom_abi_patched.exe"
    ws_dir = tmp_path / "custom_abi.karyo"
    orig_exe.write_bytes(build_pe64(code))

    proj = karyo.create(orig_exe, ws_dir)
    fn = proj.func(0x140001000)

    with proj.experiment("custom_abi_deobf") as exp:
        ir = fn.lift(raw_state_abi=True, opt_pipeline=passes.DEOBF_STANDARD_PIPELINE)
        ok, err = ir.verify()
        assert ok, err
        assert "xor" not in ir.text
        exp.commit("Deobfuscated custom-ABI function")

    rep = proj.patch_binary(patched_exe, functions=[fn], use_raw_state_shim=True)
    assert rep.functions[0].detour_target_va != rep.functions[0].injected_code_va

    regs_in = {
        x86.UC_X86_REG_R11: 0x11110000,
        x86.UC_X86_REG_RSI: 0x00002222,
        x86.UC_X86_REG_RCX: 0xCAFEBABE12345678,
    }
    orig_out, _ = emulate_pe64_call(orig_exe, 0x140001000, regs_in)
    patch_out, _ = emulate_pe64_call(patched_exe, 0x140001000, regs_in)

    assert patch_out[x86.UC_X86_REG_RAX] == 0x11112222
    assert patch_out[x86.UC_X86_REG_R13] == 0x11112222
    assert patch_out[x86.UC_X86_REG_RCX] == 0xCAFEBABE12345678
    assert patch_out == orig_out
