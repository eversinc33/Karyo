"""Extracted self-contained regression tests from VMProtect 3.0.9 and AuraStealer devirtualization.

Covers (zero external binary deps):
- VMP 3.0.9 (x86-32): `emit_indirect_call` stack-arg loading + MBA + `stdcall`/`cdecl` calls.
- AuraStealer (x86-64): `CPUI_FLOAT_TRUNC` (`cvttsd2si` -> `fptosi`, not `llvm.trunc`) +
  `CPUI_FLOAT_INT2FLOAT` (`cvtsi2sd`), compiled & verified end-to-end via `PEPatcher`.
- AuraStealer (x86-64): Zero-initialized arena allocas + intra-node fork cleanup +
  dependency-guided dispatcher `split_id` preserving multi-path VM execution under `revisits=16`.
- AuraStealer (x86-64 PE): `PEPatcher` in-place `.text` placement, `EXCEPTION_TABLE` capture
  before wiping + `.pdata` merge, and Zydis-decoded `DIR64` relocations for `movabs imm64`.
"""

from __future__ import annotations

import struct
from pathlib import Path

import karyo
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def _build_pe32_three_sections(
    text_code: bytes,
    rdata_bytes: bytes = b"",
    data_bytes: bytes = b"",
) -> bytes:
    """Builds a minimal PE32 (x86-32) with .text (0x401000 RX), .rdata (0x402000 R), .data (0x403000 RW)."""
    pe = bytearray(0x1400)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x014C)  # IMAGE_FILE_MACHINE_I386
    struct.pack_into("<H", pe, coff + 2, 3)       # 3 sections
    struct.pack_into("<H", pe, coff + 16, 0xE0)   # SizeOfOptionalHeader (PE32)
    struct.pack_into("<H", pe, coff + 18, 0x0102) # EXECUTABLE_IMAGE | 32BIT_MACHINE

    opt = coff + 20
    struct.pack_into("<H", pe, opt + 0, 0x010B)   # PE32 magic
    struct.pack_into("<I", pe, opt + 16, 0x1000)  # AddressOfEntryPoint
    struct.pack_into("<I", pe, opt + 20, 0x1000)  # BaseOfCode
    struct.pack_into("<I", pe, opt + 24, 0x2000)  # BaseOfData
    struct.pack_into("<I", pe, opt + 28, 0x400000)# ImageBase
    struct.pack_into("<I", pe, opt + 32, 0x1000)  # SectionAlignment
    struct.pack_into("<I", pe, opt + 36, 0x200)   # FileAlignment
    struct.pack_into("<H", pe, opt + 40, 6)
    struct.pack_into("<H", pe, opt + 48, 6)
    struct.pack_into("<I", pe, opt + 56, 0x4000)  # SizeOfImage
    struct.pack_into("<I", pe, opt + 60, 0x200)   # SizeOfHeaders
    struct.pack_into("<H", pe, opt + 68, 3)       # Windows CUI
    struct.pack_into("<I", pe, opt + 92, 16)      # NumberOfRvaAndSizes

    sec0 = opt + 0xE0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, 0x400)
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, 0x400)
    struct.pack_into("<I", pe, sec0 + 20, 0x200)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)

    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    struct.pack_into("<I", pe, sec1 + 8, 0x400)
    struct.pack_into("<I", pe, sec1 + 12, 0x2000)
    struct.pack_into("<I", pe, sec1 + 16, 0x400)
    struct.pack_into("<I", pe, sec1 + 20, 0x600)
    struct.pack_into("<I", pe, sec1 + 36, 0x40000040)

    sec2 = sec1 + 40
    pe[sec2 : sec2 + 5] = b".data"
    struct.pack_into("<I", pe, sec2 + 8, 0x400)
    struct.pack_into("<I", pe, sec2 + 12, 0x3000)
    struct.pack_into("<I", pe, sec2 + 16, 0x400)
    struct.pack_into("<I", pe, sec2 + 20, 0xA00)
    struct.pack_into("<I", pe, sec2 + 36, 0xC0000040)

    pe[0x200 : 0x200 + len(text_code)] = text_code[:0x400]
    pe[0x600 : 0x600 + len(rdata_bytes)] = rdata_bytes[:0x400]
    pe[0xA00 : 0xA00 + len(data_bytes)] = data_bytes[:0x400]
    return bytes(pe)


def _build_pe64_with_reloc_and_pdata(
    text_code: bytes,
    data_bytes: bytes,
    pdata_entries: list[tuple[int, int, int]],
    pdata_rva: int = 0x1800,
) -> bytes:
    """Builds a DYNAMIC_BASE PE32+ whose EXCEPTION_TABLE sits inside `.text` (for wipe testing)."""
    pe = bytearray(0x1A00)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x8664)
    struct.pack_into("<H", pe, coff + 2, 4)        # .text, .rdata, .data, .reloc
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
    struct.pack_into("<I", pe, opt + 56, 0x5000)
    struct.pack_into("<I", pe, opt + 60, 0x400)    # SizeOfHeaders (fits 4 section headers)
    struct.pack_into("<H", pe, opt + 68, 3)
    struct.pack_into("<H", pe, opt + 70, 0x0040)   # IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE
    struct.pack_into("<I", pe, opt + 108, 16)

    # DataDirectory[3] = EXCEPTION_TABLE
    dd_off = opt + 112
    struct.pack_into("<II", pe, dd_off + 3 * 8, pdata_rva, len(pdata_entries) * 12)
    # DataDirectory[5] = BASE_RELOCATION_TABLE (.reloc at 0x4000, size 8)
    struct.pack_into("<II", pe, dd_off + 5 * 8, 0x4000, 8)

    sec0 = opt + 0xF0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, 0xC00)
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, 0xC00)
    struct.pack_into("<I", pe, sec0 + 20, 0x400)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)

    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    struct.pack_into("<I", pe, sec1 + 8, 0x200)
    struct.pack_into("<I", pe, sec1 + 12, 0x2000)
    struct.pack_into("<I", pe, sec1 + 16, 0x200)
    struct.pack_into("<I", pe, sec1 + 20, 0x1000)
    struct.pack_into("<I", pe, sec1 + 36, 0x40000040)

    sec2 = sec1 + 40
    pe[sec2 : sec2 + 5] = b".data"
    struct.pack_into("<I", pe, sec2 + 8, 0x200)
    struct.pack_into("<I", pe, sec2 + 12, 0x3000)
    struct.pack_into("<I", pe, sec2 + 16, 0x200)
    struct.pack_into("<I", pe, sec2 + 20, 0x1200)
    struct.pack_into("<I", pe, sec2 + 36, 0xC0000040)

    sec3 = sec2 + 40
    pe[sec3 : sec3 + 6] = b".reloc"
    struct.pack_into("<I", pe, sec3 + 8, 0x200)
    struct.pack_into("<I", pe, sec3 + 12, 0x4000)
    struct.pack_into("<I", pe, sec3 + 16, 0x200)
    struct.pack_into("<I", pe, sec3 + 20, 0x1400)
    struct.pack_into("<I", pe, sec3 + 36, 0x42000040)

    pe[0x400 : 0x400 + len(text_code)] = text_code[:0xC00]
    # Write EXCEPTION_TABLE inside .text at pdata_rva
    pdata_file_off = 0x400 + (pdata_rva - 0x1000)
    for idx, (b, e, u) in enumerate(pdata_entries):
        struct.pack_into("<III", pe, pdata_file_off + idx * 12, b, e, u)

    pe[0x1200 : 0x1200 + len(data_bytes)] = data_bytes[:0x200]
    # Empty 8-byte base reloc block at .reloc
    struct.pack_into("<II", pe, 0x1400, 0x1000, 8)
    return bytes(pe)


def test_vmp3_x86_stack_arg_indirect_call_and_mba(tmp_path: Path) -> None:
    """Extracted VMP 3.0.9 x86-32 pattern: indirect calls with 4 stack args + MBA + GetTickCount."""
    text = bytearray(b"\xCC" * 0x400)
    # 0x401000: GetTickCount stub; 0x401010: sub_401010 stub; 0x401020: MessageBoxW stub
    text[0x00] = 0xC3
    text[0x10] = 0xC3
    text[0x20] = 0xC3

    # 0x401100: VM-protected entry (mirrors VMP3 0x40C890 call sequence)
    code = bytearray()
    code += b"\xFF\x15" + struct.pack("<I", 0x403000)  # call dword ptr [0x403000] (GetTickCount, 0 args)
    code += b"\x83\xC0\x15"                           # add eax, 0x15
    code += b"\x35\x78\x56\x34\x12"                   # xor eax, 0x12345678
    code += b"\x50"                                   # push eax (arg3 = key)
    code += b"\x68" + struct.pack("<I", 0x402000)     # push 0x402000 (arg2 = fmt)
    code += b"\x68\x00\x01\x00\x00"                   # push 256 (arg1 = count)
    code += b"\x68" + struct.pack("<I", 0x403100)     # push 0x403100 (arg0 = buf)
    code += b"\xFF\x15" + struct.pack("<I", 0x403004) # call dword ptr [0x403004] (sub_401010, 4 args)
    code += b"\x83\xC4\x10"                           # add esp, 16 (cdecl cleanup)
    code += b"\x6A\x40"                               # push 64 (arg3 = MB_ICONINFORMATION)
    code += b"\x68" + struct.pack("<I", 0x402020)     # push 0x402020 (arg2 = title)
    code += b"\x68" + struct.pack("<I", 0x403100)     # push 0x403100 (arg1 = buf)
    code += b"\x6A\x00"                               # push 0 (arg0 = hwnd)
    code += b"\xFF\x15" + struct.pack("<I", 0x403008) # call dword ptr [0x403008] (MessageBoxW, 4 args)
    code += b"\xC3"                                   # ret
    text[0x100 : 0x100 + len(code)] = code

    data = bytearray(0x200)
    struct.pack_into("<III", data, 0, 0x401000, 0x401010, 0x401020)
    pe_bytes = _build_pe32_three_sections(bytes(text), b"%08x\x00", bytes(data))
    exe = tmp_path / "vmp3_extracted.exe"
    exe.write_bytes(pe_bytes)

    proj = karyo.create(exe, tmp_path / "ws")
    ov = proj.overlay
    ov.add_const(0x0018FF00, struct.pack("<I", 0x0018FFFF), label="ret_slot")

    cfg = karyo.ConcolicConfig(
        entry_va=0x401100,
        func_name="devirt",
        fresh_stack=False,
        stack_base=0x00180000,
        stack_top=0x0018FF00,
        sentinel_va=0x0018FFFF,
        initial_regs={"ESP": 0x0018FF00},
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x401150,
            internal_ranges=[(0x401100, 0x401200)],
            external_ranges=[(0x401000, 0x401100)],
            callee_effects={
                0x401000: ("GetTickCount", 0),
                0x401010: ("sub_401010", 4),
                0x401020: ("MessageBoxW", 4),
            },
        ),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=1000, max_node_revisits=4),
    )
    res = proj.explore_concolic(cfg, overlay=ov)
    ok, err = res.ir.verify()
    assert ok, f"IR verify failed: {err}"
    assert res.ir.metrics.block_count == 1
    ir_txt = res.ir.text
    assert "call i32 @GetTickCount()" in ir_txt
    assert "call i32 @sub_401010(i32 4206848, i32 256, i32 4202496, i32 " in ir_txt
    assert "call x86_stdcallcc i32 @MessageBoxW(i32 0, i32 4206848, i32 4202528, i32 64)" in ir_txt


def test_aurastealer_float_trunc_and_int2float_pe_patch(tmp_path: Path) -> None:
    """Extracted AuraStealer FP pattern (0x14091804c/0x14093e588): cvtsi2sd + cvttsd2si."""
    # rcx -> xmm0 (double) -> rax (int64, truncated toward zero)
    code = (
        b"\xF2\x48\x0F\x2A\xC1"  # cvtsi2sd xmm0, rcx
        b"\xF2\x48\x0F\x2C\xC0"  # cvttsd2si rax, xmm0
        b"\xC3"                  # ret
    )
    pe_bytes = build_pe64_three_sections(code + b"\xCC" * (0x400 - len(code)), b"")
    exe = tmp_path / "fp_trunc.exe"
    exe.write_bytes(pe_bytes)

    proj = karyo.create(exe, tmp_path / "ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="sub_140001000",
        num_args=1,
        budgets=karyo.ConcolicBudgetSpec(max_nodes=64),
    )
    with proj.experiment("fp_trunc") as exp:
        res = proj.explore_concolic(cfg)
        ok, err = res.ir.verify()
        assert ok, err
        assert "llvm.trunc" not in res.ir.text
        assert "declare" not in res.ir.text or "trunc(" not in res.ir.text
        assert "sitofp" in res.ir.text or "ret i64" in res.ir.text
        exp.commit("fp_trunc verified")

    patched = tmp_path / "fp_trunc.patched.exe"
    proj.patch_binary(patched, functions=[proj.func(0x140001000)])
    eq = proj.func(0x140001000).verify_by_emulation(
        candidate=patched,
        inputs=[
            karyo.InputCase(args=[0]),
            karyo.InputCase(args=[42]),
            karyo.InputCase(args=[0xFFFFFFFFFFFFFFEF]),  # -17
            karyo.InputCase(args=[1234567]),
        ],
    )
    assert eq.passed, eq.reason


def test_aurastealer_dispatcher_split_and_zero_init_arena(tmp_path: Path) -> None:
    """Extracted AuraStealer dispatcher-split & zero-init arena pattern (0x140933584 / 0x140930F5C).

    Verifies that under `max_node_revisits=16`:
    - Intra-node branch (`forkT`/`forkF`) pushing distinct concrete `VIP` values preserves BOTH
      handler paths via `split_id` instead of destructively widening `VIP` to symbolic.
    - Uninitialized arena/stack slots are zero-initialized so `-O3` does not fold them to `poison`.
    """
    text = bytearray(b"\xCC" * 0x400)
    # Native external targets at 0x140001300 and 0x140001320
    text[0x300:0x306] = b"\xB8\x11\x00\x00\x00\xC3"  # mov eax, 0x11; ret
    text[0x320:0x326] = b"\xB8\x22\x00\x00\x00\xC3"  # mov eax, 0x22; ret

    def emit_at(off: int, b: bytes) -> None:
        text[off : off + len(b)] = b

    # 0x140001000: Entry sets VIP = 0x140002000 (handler 0) and jumps to dispatcher 0x140001040
    entry = bytearray()
    entry += b"\x48\xC7\x85\xFC\x00\x00\x00" + struct.pack("<I", 0x00002000)  # mov qword ptr [rbp+0xfc], 0x2000 (low 32)
    entry += b"\x48\xB8" + struct.pack("<Q", 0x140002000)                     # movabs rax, 0x140002000
    entry += b"\x48\x89\x85\xFC\x00\x00\x00"                                  # mov [rbp+0xfc], rax
    entry += b"\xE9" + struct.pack("<i", 0x40 - (len(entry) + 5))             # jmp 0x140001040
    emit_at(0x000, entry)

    # 0x140001040: Dispatcher reads VIP [rbp+0xfc], fetches handler idx byte, jumps [rbp+0x11c + idx*8]
    disp = bytearray()
    disp += b"\x48\x8B\xB5\xFC\x00\x00\x00"  # mov rsi, [rbp+0xfc]
    disp += b"\x0F\xB6\x06"                  # movzx eax, byte ptr [rsi]
    disp += b"\x48\x8B\x9D\x1C\x01\x00\x00"  # mov rbx, [rbp+0x11c]
    disp += b"\xFF\x24\xC3"                  # jmp qword ptr [rbx + rax*8]
    emit_at(0x040, disp)

    # 0x140001080 (Handler 0): forks on (cl & 1), sets distinct VIPs (0x140002001 vs 0x140002002) and jumps back to dispatcher
    h0 = bytearray()
    h0 += b"\xF6\xC1\x01"                    # test cl, 1
    h0 += b"\x74\x0C"                        # jz +12 (to else branch)
    h0 += b"\x48\xB8" + struct.pack("<Q", 0x140002001)
    h0 += b"\xEB\x0A"                        # jmp +10
    h0 += b"\x48\xB8" + struct.pack("<Q", 0x140002002)
    h0 += b"\x48\x89\x85\xFC\x00\x00\x00"    # mov [rbp+0xfc], rax
    h0 += b"\xE9" + struct.pack("<i", 0x40 - (0x80 + len(h0) + 5))  # jmp 0x140001040
    emit_at(0x080, h0)

    # 0x140001100 (Handler 1): calls native 0x140001300 and returns
    h1 = bytearray()
    h1 += b"\x48\xB8" + struct.pack("<Q", 0x140001300)
    h1 += b"\xFF\xD0"                        # call rax
    h1 += b"\xC3"
    emit_at(0x100, h1)

    # 0x140001140 (Handler 2): calls native 0x140001320 and returns
    h2 = bytearray()
    h2 += b"\x48\xB8" + struct.pack("<Q", 0x140001320)
    h2 += b"\xFF\xD0"                        # call rax
    h2 += b"\xC3"
    emit_at(0x140, h2)

    rdata = bytearray(0x200)
    rdata[0] = 0  # bytecode[0] -> handler 0
    rdata[1] = 1  # bytecode[1] -> handler 1
    rdata[2] = 2  # bytecode[2] -> handler 2
    struct.pack_into("<QQQ", rdata, 0x100, 0x140001080, 0x140001100, 0x140001140)

    data = bytearray(0x400)
    # ctx0 at 0x140003000, ctx1 at 0x1400031A0; tbl ptr at [ctx1 + 0x11c] = 0x140002100
    struct.pack_into("<Q", data, 0x1A0 + 0x11C, 0x140002100)

    pe_bytes = build_pe64_three_sections(bytes(text), bytes(rdata), bytes(data))
    exe = tmp_path / "disp_split.exe"
    exe.write_bytes(pe_bytes)

    proj = karyo.create(exe, tmp_path / "ws")
    ov = proj.overlay
    ov.add_const(0x140002000, bytes(rdata[:0x20]), label="vm_bytecode")
    ov.add_const(0x140002100, bytes(rdata[0x100:0x118]), label="vm_table")

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="sub_140001000",
        num_args=1,
        initial_regs={"RBP": 0x1400031A0},
        memory=karyo.ConcolicMemorySpec(
            arenas=[karyo.MemoryArena("vmctx", 0x140003000, 0x400)],
        ),
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.mem(karyo.StateExpr.reg("RBP") + 0xFC, 8),
            dispatcher_ranges=[(0x140001040, 0x140001060)],
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001040,
            internal_ranges=[(0x140001000, 0x140001200)],
            external_ranges=[(0x140001300, 0x140001400)],
        ),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=2000, max_node_revisits=16),
    )
    res = proj.explore_concolic(cfg, overlay=ov)
    ok, err = res.ir.verify()
    assert ok, err
    ir_txt = res.ir.text
    assert "140001300" in ir_txt
    assert "140001320" in ir_txt
    assert "unreachable" not in ir_txt


def test_pe_patcher_inplace_pdata_merge_and_dir64_relocs(tmp_path: Path) -> None:
    """Extracted AuraStealer PEPatcher regression: in-place .text, pre-wipe .pdata, COFF relocs."""
    # Non-leaf function at 0x140001000: calls 0x140001A00 (`xor eax, eax; ret`) and reads
    # [0x140003000] + rcx so LLVM emits both a COFF `.pdata` unwind entry and a real COFF relocation.
    fn_code = (
        b"\x48\x83\xEC\x28" +                     # sub rsp, 0x28
        b"\x51" +                                 # push rcx (triggers frame/pdata)
        b"\xE8" + struct.pack("<i", 0xA00 - 10) + # call 0x140001A00
        b"\x59" +                                 # pop rcx
        b"\x48\xB8" + struct.pack("<Q", 0x140003000) +
        b"\x48\x8B\x00" +                         # mov rax, [rax]
        b"\x48\x01\xC8" +                         # add rax, rcx
        b"\x48\x83\xC4\x28" +                     # add rsp, 0x28
        b"\xC3"
    )
    text = bytearray(b"\xCC" * 0xC00)
    text[0x00 : len(fn_code)] = fn_code
    # Surviving non-wiped function at RVA 0x1A00..0x1A10 (`xor eax, eax; ret`)
    text[0xA00:0xA03] = b"\x31\xC0\xC3"

    # Put EXCEPTION_TABLE at RVA 0x1800 (inside the wiped [0x140001000, 0x140001A00) range!),
    # with one entry inside the wiped range (0x1000..0x1010) and one surviving entry (0x1A00..0x1A10).
    data = bytearray(0x200)
    struct.pack_into("<Q", data, 0, 100)
    pe_bytes = _build_pe64_with_reloc_and_pdata(
        bytes(text),
        bytes(data),
        pdata_entries=[(0x1000, 0x1010, 0x2000), (0x1A00, 0x1A10, 0x2010)],
        pdata_rva=0x1800,
    )
    exe = tmp_path / "inplace_pdata.exe"
    exe.write_bytes(pe_bytes)

    proj = karyo.create(exe, tmp_path / "ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="sub_140001000",
        num_args=1,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001040,
            internal_ranges=[(0x140001000, 0x140001040)],
            external_ranges=[(0x140001A00, 0x140001B00)],
            callee_effects={0x140001A00: ("__karyo_va_140001a00", 0)},
        ),
    )
    with proj.experiment("patch") as exp:
        res = proj.explore_concolic(cfg)
        assert res.ir.verify()[0]
        exp.commit("lifted")

    patched = tmp_path / "inplace_pdata.patched.exe"
    rep = proj.patch_binary(
        patched,
        functions=[proj.func(0x140001000)],
        wipe_ranges=[(0x140001000, 0xA00)],
    )
    assert rep.karyo_section_va >= 0x140001000 and rep.karyo_section_va < 0x140001A00
    assert rep.functions[0].relocations_applied >= 1

    # Inspect patched PE on disk: no .karyo section, surviving 0x1A00 .pdata preserved, sorted, no 0xCC
    p2 = karyo.create(patched, tmp_path / "ws_patched")
    assert all(s["name"] != ".karyo" for s in p2.sections)
    pdata = p2.pdata_entries
    assert len(pdata) >= 2
    assert any(p.start_va == 0x140001A00 for p in pdata)
    assert all(p.start_va != 0x140000000 + 0xCCCCCCCC for p in pdata)
    assert all(pdata[i].start_va < pdata[i + 1].start_va for i in range(len(pdata) - 1))

    eq = proj.func(0x140001000).verify_by_emulation(
        candidate=patched,
        inputs=[karyo.InputCase(args=[5]), karyo.InputCase(args=[42])],
    )
    assert eq.passed, eq.reason


def test_x64_outgoing_call_stack_arg_recovery(tmp_path: Path) -> None:
    """Verify x64 ConcolicExplorer recovers 5th/6th stack arguments on unannotated native calls."""
    # 0x140001000:
    #   sub rsp, 0x38
    #   mov qword ptr [rsp+0x20], 0x55       ; Win64 arg5 (at [sp_at_call + 0x28])
    #   lea rax, [rcx + 0x66]
    #   mov [rsp+0x28], rax                  ; Win64 arg6 (at [sp_at_call + 0x30])
    #   mov ecx, 1; mov edx, 2; mov r8d, 3; mov r9d, 4
    #   call 0x140001200
    #   add rsp, 0x38; ret
    pre_call = (
        b"\x48\x83\xEC\x38" +
        b"\x48\xC7\x44\x24\x20\x55\x00\x00\x00" +
        b"\x48\x8D\x41\x66" +
        b"\x48\x89\x44\x24\x28" +
        b"\xB9\x01\x00\x00\x00" +
        b"\xBA\x02\x00\x00\x00" +
        b"\x41\xB8\x03\x00\x00\x00" +
        b"\x41\xB9\x04\x00\x00\x00"
    )
    fn_code = (
        pre_call +
        b"\xE8" + struct.pack("<i", 0x200 - (len(pre_call) + 5)) +
        b"\x48\x83\xC4\x38" +
        b"\xC3"
    )
    text = bytearray(b"\xCC" * 0x400)
    text[0x00 : len(fn_code)] = fn_code
    # Callee @ 0x140001200 genuinely reads its 5th and 6th Win64 stack arguments
    # (`mov rax, [rsp + 0x28]; add rax, [rsp + 0x30]; ret`).
    text[0x200:0x20B] = b"\x48\x8B\x44\x24\x28\x48\x03\x44\x24\x30\xC3"
    pe_bytes = build_pe64_three_sections(bytes(text), b"")
    exe = tmp_path / "x64_6args.exe"
    exe.write_bytes(pe_bytes)

    proj = karyo.create(exe, tmp_path / "ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="sub_140001000",
        num_args=1,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            internal_ranges=[(0x140001000, 0x140001100)],
            external_ranges=[(0x140001200, 0x140001300)],
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    ir_txt = res.ir.text
    assert "@__karyo_va_140001200(i64 1, i64 2, i64 3, i64 4, i64 85, i64 " in ir_txt
