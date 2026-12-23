"""Tests for PE32 HIGHLOW relocations, single merged .reloc, multi-callsite & x86 stack arity
inference, x64 .pdata/.xdata unwind info, XMM0 FP arg binding, and SMT switch recovery.
"""

from __future__ import annotations

import struct
from pathlib import Path

import karyo
import pytest
from test_extracted_vm_regressions import _build_pe32_three_sections, _build_pe64_with_reloc_and_pdata
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def _build_pe32_with_reloc(text_code: bytes, data_bytes: bytes) -> bytes:
    """Builds a DYNAMIC_BASE PE32 (x86-32) with .text, .rdata, .data, and .reloc."""
    pe = bytearray(0x1600)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x014C)
    struct.pack_into("<H", pe, coff + 2, 4)        # .text, .rdata, .data, .reloc
    struct.pack_into("<H", pe, coff + 16, 0xE0)
    struct.pack_into("<H", pe, coff + 18, 0x0102)

    opt = coff + 20
    struct.pack_into("<H", pe, opt + 0, 0x010B)
    struct.pack_into("<I", pe, opt + 16, 0x1000)
    struct.pack_into("<I", pe, opt + 20, 0x1000)
    struct.pack_into("<I", pe, opt + 24, 0x2000)
    struct.pack_into("<I", pe, opt + 28, 0x400000)
    struct.pack_into("<I", pe, opt + 32, 0x1000)
    struct.pack_into("<I", pe, opt + 36, 0x200)
    struct.pack_into("<H", pe, opt + 40, 6)
    struct.pack_into("<H", pe, opt + 48, 6)
    struct.pack_into("<I", pe, opt + 56, 0x5000)
    struct.pack_into("<I", pe, opt + 60, 0x400)    # SizeOfHeaders
    struct.pack_into("<H", pe, opt + 68, 3)
    struct.pack_into("<H", pe, opt + 70, 0x0040)   # DYNAMIC_BASE
    struct.pack_into("<I", pe, opt + 92, 16)

    dd_off = opt + 96
    struct.pack_into("<II", pe, dd_off + 5 * 8, 0x4000, 8)  # BASE_RELOCATION_TABLE

    sec0 = opt + 0xE0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, 0x800)
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, 0x800)
    struct.pack_into("<I", pe, sec0 + 20, 0x400)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)

    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    struct.pack_into("<I", pe, sec1 + 8, 0x200)
    struct.pack_into("<I", pe, sec1 + 12, 0x2000)
    struct.pack_into("<I", pe, sec1 + 16, 0x200)
    struct.pack_into("<I", pe, sec1 + 20, 0xC00)
    struct.pack_into("<I", pe, sec1 + 36, 0x40000040)

    sec2 = sec1 + 40
    pe[sec2 : sec2 + 5] = b".data"
    struct.pack_into("<I", pe, sec2 + 8, 0x200)
    struct.pack_into("<I", pe, sec2 + 12, 0x3000)
    struct.pack_into("<I", pe, sec2 + 16, 0x200)
    struct.pack_into("<I", pe, sec2 + 20, 0xE00)
    struct.pack_into("<I", pe, sec2 + 36, 0xC0000040)

    sec3 = sec2 + 40
    pe[sec3 : sec3 + 6] = b".reloc"
    struct.pack_into("<I", pe, sec3 + 8, 0x200)
    struct.pack_into("<I", pe, sec3 + 12, 0x4000)
    struct.pack_into("<I", pe, sec3 + 16, 0x200)
    struct.pack_into("<I", pe, sec3 + 20, 0x1000)
    struct.pack_into("<I", pe, sec3 + 36, 0x42000040)

    pe[0x400 : 0x400 + len(text_code)] = text_code[:0x800]
    pe[0xE00 : 0xE00 + len(data_bytes)] = data_bytes[:0x200]
    struct.pack_into("<II", pe, 0x1000, 0x1000, 8)
    return bytes(pe)


def _parse_pe_headers_and_relocs(raw: bytes) -> tuple[list[str], int, int, list[tuple[int, int]]]:
    e_lfanew = struct.unpack_from("<I", raw, 0x3C)[0]
    num_secs = struct.unpack_from("<H", raw, e_lfanew + 6)[0]
    opt_sz = struct.unpack_from("<H", raw, e_lfanew + 20)[0]
    opt_off = e_lfanew + 24
    magic = struct.unpack_from("<H", raw, opt_off)[0]
    dd_off = opt_off + (112 if magic == 0x20B else 96)
    exc_rva, exc_sz = struct.unpack_from("<II", raw, dd_off + 3 * 8)
    rel_rva, rel_sz = struct.unpack_from("<II", raw, dd_off + 5 * 8)

    secs = []
    sec_off = opt_off + opt_sz
    for _ in range(num_secs):
        name = raw[sec_off : sec_off + 8].rstrip(b"\x00").decode("latin1")
        vsz, va, rsz, rptr = struct.unpack_from("<IIII", raw, sec_off + 8)
        secs.append((name, va, vsz, rptr, rsz))
        sec_off += 40

    def rva_to_off(rva: int) -> int | None:
        for _, va, vsz, rptr, rsz in secs:
            if va <= rva < va + max(vsz, rsz):
                return rptr + (rva - va)
        return None

    relocs = []
    if rel_rva and rel_sz:
        roff = rva_to_off(rel_rva)
        if roff is not None:
            pos = 0
            while pos + 8 <= rel_sz:
                page_rva, blk_sz = struct.unpack_from("<II", raw, roff + pos)
                if blk_sz < 8:
                    break
                for j in range(8, blk_sz, 2):
                    e = struct.unpack_from("<H", raw, roff + pos + j)[0]
                    typ, off = e >> 12, e & 0xFFF
                    if typ != 0:
                        relocs.append((typ, page_rva + off))
                pos += blk_sz
    return [s[0] for s in secs], exc_rva, exc_sz, relocs


def test_pe32_highlow_relocs_and_single_merged_reloc_section(tmp_path: Path) -> None:
    """3.3: PE32 patching emits HIGHLOW relocs, merges into one .reloc section, and rebases cleanly."""
    # mov [0x403000], ecx; mov eax, [0x403000]; add eax, ecx; ret (runtime store+load at .data)
    fn_code = (
        b"\x89\x0D" + struct.pack("<I", 0x403000) +
        b"\xA1" + struct.pack("<I", 0x403000) +
        b"\x01\xC8\xC3"
    )
    text = bytearray(b"\xCC" * 0x800)
    text[0 : len(fn_code)] = fn_code
    data = bytearray(0x200)
    struct.pack_into("<I", data, 0, 1000)

    exe = tmp_path / "pe32_reloc.exe"
    exe.write_bytes(_build_pe32_with_reloc(bytes(text), bytes(data)))

    proj = karyo.create(exe, tmp_path / "ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x401000,
        func_name="sub_401000",
        fresh_stack=False,
        stack_base=0x180000,
        stack_top=0x18FF00,
        sentinel_va=0x18FFFF,
        initial_regs={"ESP": 0x18FF00},
        symbolic_regs=["ECX"],
        num_args=1,
    )
    ov = proj.overlay
    ov.add_const(0x18FF00, struct.pack("<I", 0x18FFFF), label="ret")
    with proj.experiment("pe32") as exp:
        res = proj.explore_concolic(cfg, overlay=ov)
        assert res.ir.verify()[0]
        exp.commit("lifted")

    patched = tmp_path / "pe32_reloc.patched.exe"
    rep = proj.patch_binary(
        patched,
        functions=[proj.func(0x401000)],
        wipe_ranges=[(0x401000, 0x400)],
    )
    assert rep.base_relocations_added >= 1

    sec_names, _, _, relocs = _parse_pe_headers_and_relocs(patched.read_bytes())
    assert sec_names.count(".reloc") == 1, f"Expected single .reloc section, got {sec_names}"
    highlow = [(t, rva) for t, rva in relocs if t == 3]  # IMAGE_REL_BASED_HIGHLOW = 3
    assert any(0x1000 <= rva < 0x1400 for _, rva in highlow)

    eq = proj.func(0x401000).verify_by_emulation(
        candidate=patched,
        inputs=[karyo.InputCase(args=[7]), karyo.InputCase(args=[42])],
    )
    assert eq.passed, eq.reason


def test_multi_callsite_arity_consistency_and_x86_infer_stack_arity(tmp_path: Path) -> None:
    """3.1: Same callee at 6-arg and 4-arg sites stays IR-valid; x86 stack arity is inferred."""
    # Part A: x64 function calling 0x140001200 twice (6 args then 4 args)
    # Branch on (cl & 1):
    #   true  -> 6 args ([rsp+0x20]=55, [rsp+0x28]=66) -> call 0x140001200
    #   false -> 4 args                                -> call 0x140001200
    text64 = bytearray(b"\xCC" * 0x400)
    c64 = bytearray()
    c64 += b"\x48\x83\xEC\x38"                    # sub rsp, 0x38
    c64 += b"\xF6\xC1\x01"                        # test cl, 1
    jnz_pos = len(c64)
    c64 += b"\x75\x00"                            # jnz six_args (patched below)
    # 4-arg branch:
    c64 += b"\xB9\x01\x00\x00\x00\xBA\x02\x00\x00\x00\x41\xB8\x03\x00\x00\x00\x41\xB9\x04\x00\x00\x00"
    c64 += b"\xE8" + struct.pack("<i", 0x200 - (len(c64) + 5))
    c64 += b"\x48\x83\xC4\x38\xC3"
    # 6-arg branch:
    six_off = len(c64)
    c64[jnz_pos + 1] = six_off - (jnz_pos + 2)
    c64 += b"\x48\xC7\x44\x24\x20\x37\x00\x00\x00"
    c64 += b"\x48\xC7\x44\x24\x28\x42\x00\x00\x00"
    c64 += b"\xB9\x01\x00\x00\x00\xBA\x02\x00\x00\x00\x41\xB8\x03\x00\x00\x00\x41\xB9\x04\x00\x00\x00"
    c64 += b"\xE8" + struct.pack("<i", 0x200 - (len(c64) + 5))
    c64 += b"\x48\x83\xC4\x38\xC3"
    text64[0 : len(c64)] = c64
    text64[0x200:0x203] = b"\x31\xC0\xC3"

    exe64 = tmp_path / "multi_site64.exe"
    exe64.write_bytes(build_pe64_three_sections(bytes(text64), b""))
    p64 = karyo.create(exe64, tmp_path / "ws64")
    r64 = p64.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="sub_140001000",
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001100,
                internal_ranges=[(0x140001000, 0x140001150)],
                external_ranges=[(0x140001200, 0x140001300)],
            ),
        )
    )
    ok, err = r64.ir.verify()
    assert ok, f"Multi-callsite IR verify failed: {err}"

    # Part B: x86-32 unannotated call with 3 pushed stack args (no custom_symbols)
    text32 = bytearray(b"\xCC" * 0x400)
    c32 = bytearray()
    c32 += b"\x6A\x1E"                            # push 30
    c32 += b"\x6A\x14"                            # push 20
    c32 += b"\x6A\x0A"                            # push 10
    c32 += b"\xE8" + struct.pack("<i", 0x200 - (len(c32) + 5))
    c32 += b"\x83\xC4\x0C\xC3"                    # add esp, 12; ret
    text32[0 : len(c32)] = c32
    text32[0x200:0x203] = b"\x31\xC0\xC3"

    exe32 = tmp_path / "x86_infer.exe"
    exe32.write_bytes(_build_pe32_three_sections(bytes(text32)))
    p32 = karyo.create(exe32, tmp_path / "ws32")
    ov32 = p32.overlay
    ov32.add_const(0x18FF00, struct.pack("<I", 0x18FFFF), label="ret")
    r32 = p32.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x401000,
            func_name="sub_401000",
            fresh_stack=False,
            stack_base=0x180000,
            stack_top=0x18FF00,
            sentinel_va=0x18FFFF,
            initial_regs={"ESP": 0x18FF00},
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x401040,
                internal_ranges=[(0x401000, 0x401100)],
                external_ranges=[(0x401200, 0x401300)],
            ),
        ),
        overlay=ov32,
    )
    assert r32.ir.verify()[0]
    assert "@__karyo_va_401200(i32 10, i32 20, i32 30)" in r32.ir.text


def test_x64_pdata_and_xdata_unwind_opcodes_for_nonleaf_patch(tmp_path: Path) -> None:
    """3.4: Patched x64 non-leaf function emits valid .pdata and UNWIND_INFO (.xdata) opcodes."""
    fn_code = (
        b"\x48\x83\xEC\x28" +
        b"\x51" +
        b"\xE8" + struct.pack("<i", 0xA00 - 10) +
        b"\x59" +
        b"\x48\x89\xC8" +
        b"\x48\x83\xC4\x28" +
        b"\xC3"
    )
    text = bytearray(b"\xCC" * 0xC00)
    text[0 : len(fn_code)] = fn_code
    text[0xA00:0xA06] = b"\xB8\x2A\x00\x00\x00\xC3"  # mov eax, 42; ret

    exe = tmp_path / "seh_unwind.exe"
    exe.write_bytes(
        _build_pe64_with_reloc_and_pdata(
            bytes(text), b"\x00" * 0x200, pdata_entries=[(0x1000, 0x1020, 0x2000)], pdata_rva=0x1800
        )
    )
    proj = karyo.create(exe, tmp_path / "ws")
    with proj.experiment("seh") as exp:
        r = proj.explore_concolic(
            karyo.ConcolicConfig(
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
        )
        assert r.ir.verify()[0]
        exp.commit("lifted")

    patched = tmp_path / "seh_unwind.patched.exe"
    rep = proj.patch_binary(patched, functions=[proj.func(0x140001000)], wipe_ranges=[(0x140001000, 0xA00)])

    p2 = karyo.create(patched, tmp_path / "ws2")
    patched_rva = rep.functions[0].injected_code_va - p2.image_base
    pdata_ent = next((e for e in p2.pdata_entries if (e.start_va - p2.image_base) == patched_rva), None)
    assert pdata_ent is not None, "Missing .pdata entry for patched non-leaf function"
    assert pdata_ent.end_va > pdata_ent.start_va

    # Read UNWIND_INFO at unwind_va: byte 0 = Version(3b)|Flags(5b), byte 1 = SizeOfProlog, byte 2 = CountOfCodes
    uw = p2.overlay.read(pdata_ent.unwind_va, 4)
    version = uw[0] & 0x7
    prolog_sz = uw[1]
    code_cnt = uw[2]
    assert version == 1
    assert prolog_sz > 0 and code_cnt > 0


def test_x64_xmm0_fp_arg_binding(tmp_path: Path) -> None:
    """2.2: XMM0 in symbolic_regs binds double argument and lowers cvttsd2si cleanly."""
    # cvttsd2si rax, xmm0; ret
    code = b"\xF2\x48\x0F\x2C\xC0\xC3"
    exe = tmp_path / "xmm0.exe"
    exe.write_bytes(build_pe64_three_sections(code + b"\xCC" * (0x400 - len(code)), b""))
    proj = karyo.create(exe, tmp_path / "ws")
    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="sub_140001000",
            symbolic_regs=["XMM0"],
            num_args=1,
        )
    )
    assert res.ir.verify()[0]
    assert "fptosi double" in res.ir.text


def test_concolic_smt_switch_recovery_on_symbolic_branchind(tmp_path: Path) -> None:
    """1b/2.2: Symbolic BRANCHIND jump table in ConcolicExplorer expands via Bitwuzla into SwitchInst."""
    text = bytearray(b"\xCC" * 0x400)
    # 0x140001000: sub rsp, 0x28; and ecx, 3; movabs rax, 0x140002000; jmp qword ptr [rax + rcx*8]
    entry = (
        b"\x48\x83\xEC\x28" +
        b"\x83\xE1\x03" +
        b"\x48\xB8" + struct.pack("<Q", 0x140002000) +
        b"\xFF\x24\xC8"
    )
    text[0 : len(entry)] = entry
    # Case targets at 0x140001100, 0x140001110, 0x140001120, 0x140001130: mov eax, val; add rsp, 0x28; ret
    for idx, val in enumerate([11, 22, 33, 44]):
        off = 0x100 + idx * 0x10
        text[off : off + 10] = b"\xB8" + struct.pack("<I", val) + b"\x48\x83\xC4\x28\xC3"

    rdata = bytearray(0x200)
    struct.pack_into("<QQQQ", rdata, 0, 0x140001100, 0x140001110, 0x140001120, 0x140001130)

    exe = tmp_path / "smt_switch.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), bytes(rdata)))
    proj = karyo.create(exe, tmp_path / "ws")
    ov = proj.overlay
    ov.add_const(0x140002000, bytes(rdata[:32]), label="jtbl")

    # Default finite_domain=True resolves the 4-entry .rdata jump table directly without SMT.
    res_fd = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="sub_140001000",
            num_args=1,
        ),
        overlay=ov,
    )
    assert res_fd.ir.verify()[0]
    assert "karyo.jump_indirect" not in res_fd.ir.text
    assert res_fd.vm_exits == 4
    assert len(res_fd.resolved_indirect.get(0x140001011, [])) == 4

    # With finite_domain=False and use_smt=False, SMT is never invoked silently.
    res_no_smt = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="sub_140001000",
            num_args=1,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=False, use_smt=False),
        ),
        overlay=ov,
    )
    assert res_no_smt.ir.verify()[0]
    assert "karyo.jump_indirect" in res_no_smt.ir.text

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="sub_140001000",
            num_args=1,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=False, use_smt=True),
        ),
        overlay=ov,
    )
    assert res.ir.verify()[0]
    assert "karyo.jump_indirect" not in res.ir.text
    assert res.vm_exits == 4
    assert len(res.resolved_indirect.get(0x140001011, [])) == 4
    assert (
        "switch i64" in res.ir.text
        or "select " in res.ir.text
        or "switch.lookup" in res.ir.text
        or "mul i64" in res.ir.text
    )

    patched = tmp_path / "smt_switch.patched.exe"
    with proj.experiment("sw") as exp:
        r2 = proj.explore_concolic(
            karyo.ConcolicConfig(
                entry_va=0x140001000,
                func_name="sub_140001000",
                num_args=1,
                indirect=karyo.ConcolicIndirectSpec(finite_domain=False, use_smt=True),
            ),
            overlay=ov,
        )
        assert r2.ir.verify()[0]
        exp.commit("switch")
    proj.patch_binary(patched, functions=[proj.func(0x140001000)])
    eq = proj.func(0x140001000).verify_by_emulation(
        candidate=patched,
        inputs=[karyo.InputCase(args=[i]) for i in range(6)],
    )
    assert eq.passed, eq.reason


def test_concolic_smt_verify_equiv_raw_vs_optimized(tmp_path: Path) -> None:
    """4: Prove semantic equivalence (Bitwuzla QF_BV) between raw and optimized ConcolicExplorer IR."""
    # Linear MBA `(rcx ^ rdx) + 2 * (rcx & rdx)` == `rcx + rdx`
    # mov rax, rcx; xor rax, rdx; and rcx, rdx; lea rax, [rax + rcx*2]; ret
    code = (
        b"\x48\x89\xC8" +  # mov rax, rcx
        b"\x48\x31\xD0" +  # xor rax, rdx
        b"\x48\x21\xD1" +  # and rcx, rdx
        b"\x48\x8D\x04\x48" +  # lea rax, [rax + rcx*2]
        b"\xC3"
    )
    exe = tmp_path / "smt_equiv.exe"
    exe.write_bytes(build_pe64_three_sections(code + b"\xCC" * (0x400 - len(code)), b""))
    proj = karyo.create(exe, tmp_path / "ws")

    raw_res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="sub_140001000",
            num_args=2,
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    opt_res = proj.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="sub_140001000", num_args=2)
    )
    assert raw_res.ir.verify()[0] and opt_res.ir.verify()[0]
    proof = karyo.smt.verify_equiv(raw_res.ir, opt_res.ir)
    assert proof.equivalent, proof.reason


def test_lifted_ir_external_call_targets_discovery(tmp_path: Path) -> None:
    """3: LiftedIR.external_call_targets extracts @__karyo_va_<hex> helper VAs cleanly."""
    # call 0x140001200; ret
    text = bytearray(b"\xCC" * 0x400)
    text[0:6] = b"\xE8" + struct.pack("<i", 0x200 - 5) + b"\xC3"
    text[0x200:0x203] = b"\x31\xC0\xC3"
    exe = tmp_path / "ext_targets.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b""))
    proj = karyo.create(exe, tmp_path / "ws")
    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="sub_140001000",
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001020,
                internal_ranges=[(0x140001000, 0x140001050)],
                external_ranges=[(0x140001200, 0x140001300)],
            ),
        )
    )
    assert res.ir.external_call_targets == [0x140001200]


def test_emulator_record_trace_false_counts_insns_and_custom_pass_api(tmp_path: Path) -> None:
    """Verify record_trace=False reports accurate insns_executed, and test CustomPass/replace_ir/from_ir."""
    # mov rax, rcx; add rax, 7; ret
    code = b"\x48\x89\xC8\x48\x83\xC0\x07\xC3"
    exe = tmp_path / "custom_pass.exe"
    exe.write_bytes(build_pe64_three_sections(code + b"\xCC" * (0x400 - len(code)), b""))
    proj = karyo.create(exe, tmp_path / "ws")

    r_true = proj.emulate(0x140001000, regs={"rcx": 10}, record_trace=True)
    r_false = proj.emulate(0x140001000, regs={"rcx": 10}, record_trace=False)
    assert r_true.halted_cleanly and r_false.halted_cleanly
    assert r_false.insns_executed == r_true.insns_executed and r_false.insns_executed > 0
    assert r_false.final_regs["rax"] == 17

    # Test CustomPass, module_from_bitcode, module_from_ir, and Function.replace_ir
    def double_add_imm(ir_text: str) -> str:
        return ir_text.replace("add i64 %rcx, 7", "add i64 %rcx, 14")

    with proj.experiment("custom_pass") as exp:
        fn = proj.func(0x140001000)
        ir = fn.lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        bc_copy = karyo.module_from_bitcode(ir.bitcode, arch="x86_64", entry_va=0x140001000)
        assert bc_copy.verify()[0]
        ir.run_passes([karyo.passes.CustomPass(double_add_imm), karyo.passes.O1])
        assert "add i64 %rcx, 14" in ir.text
        # Test replace_ir with textual IR + module_from_ir
        reloaded = fn.replace_ir(karyo.module_from_ir(ir.text, arch="x86_64", entry_va=0x140001000))
        assert "add i64 %rcx, 14" in reloaded.text
        exp.commit("applied custom pass")

    saved = proj.func(0x140001000).load_ir()
    assert saved is not None and "add i64 %rcx, 14" in saved.text


def test_pe32_prologue_discovery_add_function_and_filtered_triage(tmp_path: Path) -> None:
    """Verify PE32 prologue discovery, Project.add_function, and filtered Project.triage."""
    text = bytearray(b"\xCC" * 0x400)
    # 0x401000 (entry_point): indirect jmp [0x403000] so entry closure alone finds only 1 fn
    text[0x00:0x06] = b"\xFF\x25" + struct.pack("<I", 0x403000)
    # 0x401020: push ebp; mov ebp, esp; mov eax, [ebp+8]; pop ebp; ret
    text[0x20:0x28] = b"\x55\x8B\xEC\x8B\x45\x08\x5D\xC3"
    # 0x401100: non-standard leaf without push ebp (xor eax, eax; inc eax; ret), registered manually
    text[0x100:0x104] = b"\x31\xC0\x40\xC3"

    exe = tmp_path / "pe32_disc.exe"
    exe.write_bytes(_build_pe32_three_sections(bytes(text)))
    proj = karyo.create(exe, tmp_path / "ws")

    vas = {f.va for f in proj.functions}
    assert 0x401020 in vas, f"Expected prologue scan to discover 0x401020, got {[hex(v) for v in vas]}"
    assert 0x401100 not in vas

    proj.add_function(0x401100, name="manual_fn")
    assert proj.func(0x401100).name == "manual_fn"

    filtered = proj.triage(10, vas=[0x401020, 0x401100], min_cc=1, section=".text")
    assert {e.va for e in filtered} == {0x401020, 0x401100}
    assert proj.triage(10, section=".nonexistent") == []


def test_cfg_truncated_resolve_reasons_optimize_if_smaller_and_read_bytes(tmp_path: Path) -> None:
    """Verify CFG.truncated, IndirectResolveResult.reasons, optimize_if_smaller, and read_bytes."""
    import pytest

    text = bytearray(b"\xCC" * 0x400)
    # 0x140001000: jmp rcx (unresolved indirect branch -> cfg.truncated = True)
    text[0x00:0x02] = b"\xFF\xE1"
    # 0x140001100: mov rax, rcx; ret
    text[0x100:0x104] = b"\x48\x89\xC8\xC3"

    exe = tmp_path / "cfg_cov.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b""))
    proj = karyo.create(exe, tmp_path / "ws")

    cfg = proj.func(0x140001000).cfg()
    assert cfg.truncated is True
    assert cfg.reachable_leaders >= 1

    res = proj.func(0x140001000).resolve_indirect_jumps()
    assert 0x140001000 in res.reasons

    # Strict overlay.read_bytes
    assert proj.overlay.read_bytes(0x140001100, 4) == b"\x48\x89\xC8\xC3"
    with pytest.raises(KeyError):
        proj.overlay.read_bytes(0x140099999, 4)

    # optimize_if_smaller keeps or rolls back cleanly
    with proj.experiment("opt_smaller") as exp:
        ir = proj.func(0x140001100).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        kept, _ = ir.optimize_if_smaller(karyo.passes.O3)
        assert isinstance(kept, bool)
        assert ir.verify()[0]
        exp.commit("checked")


def test_structured_ir_read_va_provenance_and_mutation_verbs(tmp_path: Path) -> None:
    """Verify !karyo.va provenance, IRBasicBlock/IRInstruction/IRValue reads, and all 5 mutation verbs."""
    import pytest

    # Function 1 @ 0x140001000:
    #   48 8B 01   mov rax, [rcx]      (addrspace(1) i64 load at 0x140001000)
    #   48 83 C0 05 add rax, 5         (at 0x140001003)
    #   C3         ret                 (at 0x140001007)
    # Function 2 @ 0x140001100:
    #   FF E1      jmp rcx             (unresolved indirect branch -> @karyo.jump_indirect)
    # Function 3 @ 0x140001200:
    #   85 C9      test ecx, ecx
    #   74 05      je +5 (0x140001209)
    #   B8 01 00 00 00 mov eax, 1; C3 ret
    #   B8 02 00 00 00 mov eax, 2; C3 ret
    text = bytearray(b"\xCC" * 0x400)
    text[0x00:0x08] = b"\x48\x8B\x01\x48\x83\xC0\x05\xC3"
    text[0x100:0x102] = b"\xFF\xE1"
    text[0x200:0x210] = (
        b"\x85\xC9"
        b"\x74\x06"
        b"\xB8\x01\x00\x00\x00\xC3"
        b"\xB8\x02\x00\x00\x00\xC3"
    )

    exe = tmp_path / "ir_verbs.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b""))
    proj = karyo.create(exe, tmp_path / "ws")

    # 1. Structured read + !karyo.va provenance + fold_load_const + replace_uses_with_const
    with proj.experiment("verbs_1") as exp:
        ir = proj.func(0x140001000).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        blocks = ir.blocks
        assert len(blocks) >= 1
        vas = {ins.va for ins in ir.instructions() if ins.va is not None}
        assert 0x140001000 in vas
        assert 0x140001003 in vas or 0x140001007 in vas

        loads = [ins for ins in ir.instructions() if ins.opcode == "load" and ins.addrspace == 1]
        assert len(loads) == 1
        assert loads[0].bitwidth == 64
        assert loads[0].va == 0x140001000

        # Reject folding non-load with fold_load_const
        rets = [ins for ins in ir.instructions() if ins.opcode == "ret"]
        assert len(rets) >= 1
        with pytest.raises(RuntimeError):
            ir.fold_load_const(rets[0], 0)

        # Reject replace_uses_with_const on pointer-typed instruction (addrspace safety)
        ptrs = [ins for ins in ir.instructions() if ins.addrspace is not None and ins.opcode == "inttoptr"]
        if ptrs:
            with pytest.raises(RuntimeError):
                ir.replace_uses_with_const(ptrs[0], 0)

        # Fold the addrspace(1) load to 37 -> add 37 + 5 = 42
        assert ir.fold_load_const(loads[0], 37)
        ir.run_passes([karyo.passes.InstCombine, karyo.passes.DCE])
        assert ir.verify()[0]
        assert "ret i64 42" in ir.text

        # Test erase_if_dead returns False on terminator
        term = ir.blocks[0].terminator
        assert term is not None
        assert ir.erase_if_dead(term) is False
        exp.commit("folded_load")

    # 2. replace_indirect_br on @karyo.jump_indirect
    with proj.experiment("verbs_2") as exp:
        ir2 = proj.func(0x140001100).lift(opt_pipeline="")
        jcalls = [
            ins for ins in ir2.instructions()
            if ins.opcode == "call" and ins.callee == "karyo.jump_indirect"
        ]
        assert len(jcalls) == 1
        target_bb = ir2.blocks[-1].name
        assert ir2.replace_indirect_br(jcalls[0], {0x140001100: target_bb})
        assert ir2.verify()[0]
        assert any(ins.opcode == "switch" for ins in ir2.instructions())
        exp.commit("replaced_indirect_br")

    # 3. redirect_branch on conditional terminator
    with proj.experiment("verbs_3") as exp:
        ir3 = proj.func(0x140001200).lift(opt_pipeline="mem2reg")
        br_bb = next(bb for bb in ir3.blocks if len(bb.succs) == 2)
        old_s, new_s = br_bb.succs[0], br_bb.succs[1]
        assert br_bb.terminator is not None
        assert ir3.redirect_branch(br_bb.terminator, old_s, new_s)
        assert ir3.verify()[0]
        exp.commit("redirected_branch")


def test_synthetic_two_table_xor_string_obfuscation_folding(tmp_path: Path) -> None:
    """End-to-end structured-IR detection & folding of a two-table byte-XOR string decryptor."""
    # Mirrors the 86ea366f!0x402494 pattern: byte_tblA[i] ^ byte_tblB[i] with two .rdata tables.
    secret = b"python312._pth\x00"
    key = bytes((0x5A + i * 7) & 0xFF for i in range(len(secret)))
    enc = bytes(a ^ b for a, b in zip(secret, key))

    rdata = bytearray(0x200)
    rdata[0x00 : len(enc)] = enc      # VA = 0x140002000
    rdata[0x40 : 0x40 + len(key)] = key  # VA = 0x140002040

    # x86-64 function @ 0x140001000(rcx = index):
    #   mov rax, 0x140002000; movzx eax, byte ptr [rax + rcx]
    #   mov rdx, 0x140002040; movzx edx, byte ptr [rdx + rcx]
    #   xor eax, edx; ret
    code = (
        b"\x48\xB8" + struct.pack("<Q", 0x140002000)
        + b"\x0F\xB6\x04\x08"  # movzx eax, byte ptr [rax + rcx]
        + b"\x48\xBA" + struct.pack("<Q", 0x140002040)
        + b"\x0F\xB6\x14\x0A"  # movzx edx, byte ptr [rdx + rcx]
        + b"\x31\xD0"          # xor eax, edx
        + b"\xC3"              # ret
    )
    text = bytearray(b"\xCC" * 0x400)
    text[0 : len(code)] = code

    exe = tmp_path / "xor_tables.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), bytes(rdata)))
    proj = karyo.create(exe, tmp_path / "ws")

    with proj.experiment("xor_table_fold") as exp:
        ir = proj.func(0x140001000).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)

        # Pure structured-IR detection (no regex over ir.text!)
        inst_by_pos = {(ins.bb_index, ins.inst_index): ins for ins in ir.instructions()}

        def trace_table_va(val: karyo.IRValue) -> int | None:
            if val.is_const and val.const_int is not None and val.const_int >= 0x140002000:
                return val.const_int
            if val.def_bb_index is not None and val.def_inst_index is not None:
                def_ins = inst_by_pos[(val.def_bb_index, val.def_inst_index)]
                for op in def_ins.operands:
                    hit = trace_table_va(op)
                    if hit is not None:
                        return hit
            return None

        xor_insts = [ins for ins in ir.instructions() if ins.opcode == "xor"]
        assert len(xor_insts) == 1
        table_vas = [trace_table_va(op) for op in xor_insts[0].operands]
        assert sorted(v for v in table_vas if v is not None) == [0x140002000, 0x140002040]

        # Decode string via strict overlay.read_bytes
        b0 = proj.overlay.read_bytes(table_vas[0], len(secret))
        b1 = proj.overlay.read_bytes(table_vas[1], len(secret))
        decoded = bytes(x ^ y for x, y in zip(b0, b1))
        assert decoded == secret

        # Fold index-0 decrypted byte directly into the IR via closed mutation verb
        assert ir.replace_uses_with_const(xor_insts[0], decoded[0])
        ir.run_passes([karyo.passes.InstCombine, karyo.passes.DCE])
        assert ir.verify()[0]
        assert f"ret i64 {ord('p')}" in ir.text
        exp.commit("folded_xor_string")


def test_multi_string_xor_loop_with_stack_probe_structured_folding(tmp_path: Path) -> None:
    """Self-contained regression mirroring 86ea366f!0x402494: stack probe + counted two-table XOR loops."""
    strings = [b"LOCALAPPDATA\x00", b"python.zip\x00", b"main.py\x00"]
    rdata_base = 0x140002000
    rdata = bytearray(0x400)
    off = 0
    table_pairs: list[tuple[int, int, int]] = []
    for idx, s in enumerate(strings):
        key = bytes(((0x37 + idx * 19 + i * 11) & 0xFF) for i in range(len(s)))
        enc = bytes(a ^ b for a, b in zip(s, key))
        va_enc = rdata_base + off
        rdata[off : off + len(enc)] = enc
        off += 0x40
        va_key = rdata_base + off
        rdata[off : off + len(key)] = key
        off += 0x40
        table_pairs.append((va_enc, va_key, len(s)))

    # Build x86-64 function @ 0x140001000:
    #   mov eax, 0x1000; call chkstk (0x140001300); sub rsp, rax
    #   For each (va_enc, va_key, n):
    #     xor rcx, rcx
    #     loop: mov r8, va_enc; mov al, [r8+rcx]; mov r9, va_key; xor al, [r9+rcx];
    #           mov [rsp+rcx], al; inc rcx; cmp rcx, n; jb loop
    #   add rsp, 0x1000; mov eax, 1; ret
    code = bytearray()
    code += b"\xB8\x00\x10\x00\x00"  # mov eax, 0x1000
    call_pos = len(code)
    code += b"\xE8" + struct.pack("<i", 0x300 - (call_pos + 5))  # call 0x140001300 (__chkstk)
    code += b"\x48\x29\xC4"  # sub rsp, rax

    expected_xor_vas: set[int] = set()
    for va_enc, va_key, n in table_pairs:
        code += b"\x48\x31\xC9"  # xor rcx, rcx
        loop_start = len(code)
        code += b"\x49\xB8" + struct.pack("<Q", va_enc)  # mov r8, va_enc
        code += b"\x41\x8A\x04\x08"  # mov al, [r8 + rcx]
        code += b"\x49\xB9" + struct.pack("<Q", va_key)  # mov r9, va_key
        expected_xor_vas.add(0x140001000 + len(code))
        code += b"\x41\x32\x04\x09"  # xor al, [r9 + rcx]
        code += b"\x88\x04\x0C"  # mov [rsp + rcx], al
        code += b"\x48\xFF\xC1"  # inc rcx
        code += b"\x48\x83\xF9" + bytes([n])  # cmp rcx, n
        rel = loop_start - (len(code) + 2)
        code += b"\x72" + struct.pack("<b", rel)  # jb loop_start
        # Pass decrypted stack string to an external sink so SROA/DCE does not eliminate the buffer
        code += b"\x48\x89\xE1"  # mov rcx, rsp
        sink_pos = len(code)
        code += b"\xE8" + struct.pack("<i", 0x380 - (sink_pos + 5))  # call 0x140001380 (use_str)

    code += b"\x48\x81\xC4\x00\x10\x00\x00"  # add rsp, 0x1000
    code += b"\xB8\x01\x00\x00\x00"  # mov eax, 1
    code += b"\xC3"  # ret

    text = bytearray(b"\xCC" * 0x400)
    text[0 : len(code)] = code
    text[0x300:0x301] = b"\xC3"  # stub __chkstk @ 0x140001300
    text[0x380:0x381] = b"\xC3"  # stub external sink @ 0x140001380

    exe = tmp_path / "xor_loops_chkstk.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), bytes(rdata)))
    proj = karyo.create(exe, tmp_path / "ws_xor_loops")

    with proj.experiment("structured_xor_loops") as exp:
        ir = proj.func(0x140001000).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        inst_by_pos = {(ins.bb_index, ins.inst_index): ins for ins in ir.instructions()}

        def bfs_table_base(start: karyo.IRValue) -> int | None:
            queue = [start]
            seen: set[tuple[int, int]] = set()
            while queue:
                cur = queue.pop(0)
                if cur.is_const and cur.const_int is not None:
                    if rdata_base <= cur.const_int < rdata_base + 0x400:
                        return cur.const_int
                if cur.def_bb_index is not None and cur.def_inst_index is not None:
                    pos = (cur.def_bb_index, cur.def_inst_index)
                    if pos in seen:
                        continue
                    seen.add(pos)
                    def_ins = inst_by_pos[pos]
                    if def_ins.opcode == "phi":
                        continue
                    queue.extend(def_ins.operands)
            return None

        recovered: set[str] = set()
        found_xor_vas: set[int] = set()
        for ins in ir.instructions():
            if ins.opcode == "xor" and ins.bitwidth == 8 and len(ins.operands) == 2:
                va_a = bfs_table_base(ins.operands[0])
                va_b = bfs_table_base(ins.operands[1])
                if va_a and va_b and va_a != va_b:
                    if ins.va is not None:
                        found_xor_vas.add(ins.va)
                    raw_a = proj.overlay.read_bytes(va_a, 32)
                    raw_b = proj.overlay.read_bytes(va_b, 32)
                    dec = bytes(x ^ y for x, y in zip(raw_a, raw_b)).split(b"\x00", 1)[0]
                    recovered.add(dec.decode("ascii"))

        assert recovered == {"LOCALAPPDATA", "python.zip", "main.py"}
        assert found_xor_vas == expected_xor_vas
        assert ir.verify()[0]
        exp.commit("verified_multi_xor_loops")


def test_replace_indirect_br_phi_fixup_fold_table_load_and_guards(tmp_path: Path) -> None:
    """Verify PHI fixup in replace_indirect_br (merge & self-loop), fold_table_load, diagnostics, and guards."""
    import pytest

    # 1. PHI-heavy CFF merge block + self-loop for replace_indirect_br
    ir_text = """
declare void @karyo.jump_indirect(i64)

define i64 @cff_phi_test(i64 %x, i64 %target) {
entry:
  %cmp = icmp eq i64 %x, 0
  br i1 %cmp, label %left, label %right

left:
  %v1 = add i64 %x, 10
  br label %merge

right:
  %v2 = add i64 %x, 20
  br label %merge

merge:
  %p = phi i64 [ %v1, %left ], [ %v2, %right ]
  call void @karyo.jump_indirect(i64 %target)
  ret i64 %p
}
"""
    ir = karyo.module_from_ir(ir_text, "x86_64", 0x140001000)
    assert ir.count_resolvable() == {"indirect_brs": 0, "karyo_jump_indirect": 1, "total": 1}
    jcalls = [ins for ins in ir.instructions() if ins.is_karyo_indirect_br()]
    assert len(jcalls) == 1
    # Target both self-loop (`merge`, which has a PHI) and `left` (plus duplicate case -> same target)
    assert ir.replace_indirect_br(jcalls[0], {1: "merge", 2: "merge", 3: "left"})
    ok, err = ir.verify()
    assert ok, err
    assert ir.count_resolvable()["total"] == 0

    # Stale IRInstruction guard after mutation
    with pytest.raises(RuntimeError, match="already erased or stale"):
        ir.replace_indirect_br(jcalls[0], {1: "left"})

    # 2. fold_table_load + count_foldable + None guard + stale erase guard + const_only overlay read
    tbl = b"HELLO_KARYO_TBL\x00"
    rdata = bytearray(0x200)
    rdata[0 : len(tbl)] = tbl  # VA = 0x140002000

    # mov rax, 0x140002000; movzx eax, byte ptr [rax + rcx]; ret
    code = b"\x48\xB8" + struct.pack("<Q", 0x140002000) + b"\x0F\xB6\x04\x08\xC3"
    text = bytearray(b"\xCC" * 0x400)
    text[0 : len(code)] = code

    exe = tmp_path / "tbl_fold.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), bytes(rdata)))
    proj = karyo.create(exe, tmp_path / "ws_tbl")

    # Overlay const_only vs mutable read consistency
    ov = proj.overlay.clone()
    ov.add_mutable(0x140009000, b"\x00\x00\x00\x00", label="bss_zero")
    assert ov.is_constant(0x140009000, 1) is False
    assert ov.read(0x140009000, 1) == b"\x00"
    assert ov.read(0x140009000, 1, const_only=True) is None
    assert ov.read_const_bytes(0x140009000, 1) is None
    with pytest.raises(KeyError):
        ov.read_bytes(0x140009000, 1, const_only=True)

    with proj.experiment("tbl_fold_exp") as exp:
        ir2 = proj.func(0x140001000).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        diag = ir2.count_foldable()
        assert diag["indexed_table_loads"] == 1
        assert diag["total_addrspace1_loads"] == 1

        loads = [ins for ins in ir2.instructions() if ins.opcode == "load" and ins.addrspace == 1]
        assert len(loads) == 1

        # None guard raises ValueError (not TypeError)
        with pytest.raises(ValueError):
            ir2.fold_load_const(loads[0], None)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ir2.replace_uses_with_const(loads[0], None)  # type: ignore[arg-type]

        # Fold indexed table load into addrspace(0) private constant table with OOB guard
        assert ir2.fold_table_load(loads[0], 0x140002000, 0, len(tbl))
        ok, err = ir2.verify()
        assert ok, err
        assert "karyo_tbl_140002000" in ir2.text
        assert "icmp ult" in ir2.text
        assert ir2.count_foldable()["total_addrspace1_loads"] == 1

        # Stale instruction reuse raises clear error
        with pytest.raises(RuntimeError, match="already erased or stale"):
            ir2.replace_uses_with_const(loads[0], 0)
        exp.commit("folded_table")


def test_chkstk_stack_probe_promotion_va_propagation_and_resolve_diagnostics(tmp_path: Path) -> None:
    """Verify __chkstk stack-probe modeling, dynamic stack promotion, !karyo.va propagation, and resolve diagnostics."""
    # Function 1 @ 0x140001000:
    #   mov eax, 0x1040
    #   call 0x140001300 (__chkstk)
    #   sub rsp, rax
    #   and ecx, 0xff
    #   mov byte ptr [rsp + rcx], dl
    #   movzx eax, byte ptr [rsp + rcx]
    #   add rsp, 0x1040
    #   ret
    code1 = bytearray()
    code1 += b"\xB8\x40\x10\x00\x00"  # mov eax, 0x1040
    cpos = len(code1)
    code1 += b"\xE8" + struct.pack("<i", 0x300 - (cpos + 5))  # call 0x140001300
    code1 += b"\x48\x29\xC4"  # sub rsp, rax
    code1 += b"\x81\xE1\xFF\x00\x00\x00"  # and ecx, 0xff
    code1 += b"\x88\x14\x0C"  # mov [rsp + rcx], dl
    code1 += b"\x0F\xB6\x04\x0C"  # movzx eax, byte ptr [rsp + rcx]
    code1 += b"\x48\x81\xC4\x40\x10\x00\x00"  # add rsp, 0x1040
    code1 += b"\xC3"  # ret

    # Function 2 @ 0x140001100: counted loop (produces PHI + icmp for !karyo.va propagation)
    #   xor eax, eax
    # loop: add eax, 1; cmp eax, ecx; jb loop; ret
    code2 = b"\x31\xC0\x83\xC0\x01\x39\xC8\x72\xF9\xC3"

    # Function 3 @ 0x140001200: jmp rcx (unconstrained indirect branch -> rich diagnostics)
    code3 = b"\xFF\xE1"

    text = bytearray(b"\xCC" * 0x400)
    text[0x00 : len(code1)] = code1
    text[0x100 : 0x100 + len(code2)] = code2
    text[0x200 : 0x200 + len(code3)] = code3
    text[0x300:0x301] = b"\xC3"  # __chkstk stub

    exe = tmp_path / "chkstk_diag.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b""))
    proj = karyo.create(exe, tmp_path / "ws_chkstk")

    # 1. __chkstk modeled as stack probe + dynamic [rsp+rcx] promoted to addrspace(0)
    with proj.experiment("chkstk_promote") as exp:
        ir = proj.func(0x140001000).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        assert "__karyo_va_140001300" not in ir.text
        assert ir.count_foldable()["total_addrspace1_loads"] == 0
        assert ir.verify()[0]
        exp.commit("chkstk_ok")

    # 2. Genuine !karyo.va preserved on lifted ops; synthesized PHIs do not get fabricated !karyo.va
    with proj.experiment("va_prop") as exp:
        ir2 = proj.func(0x140001100).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        non_allocas = [ins for ins in ir2.instructions() if ins.opcode != "alloca"]
        assert len(non_allocas) > 0
        phis = [ins for ins in non_allocas if ins.opcode == "phi"]
        adds = [ins for ins in non_allocas if ins.opcode == "add"]
        icmps = [ins for ins in non_allocas if ins.opcode == "icmp"]
        assert len(phis) > 0
        assert all(p.va is None for p in phis)
        assert len(adds) > 0 and all(a.va == 0x140001102 for a in adds)
        assert len(icmps) > 0 and all(ic.va == 0x140001105 for ic in icmps)
        exp.commit("va_prop_ok")

    # 3. Rich resolve_indirect_jumps diagnostics
    res = proj.func(0x140001200).resolve_indirect_jumps()
    assert 0x140001200 in res.diagnostics
    diag = res.diagnostics[0x140001200]
    assert diag["status"] in ("unconstrained_or_unmapped", "unmapped_candidates", "no_feasible_targets")
    assert res.reasons[0x140001200] == diag["status"]
    assert "candidates" in diag and "rejected_unmapped" in diag and "complete" in diag


def test_cet_lifting_state_expr_reg_mem_and_monolithic_pdata_split(tmp_path: Path) -> None:
    """Verify Intel CET lifting, StateExpr.reg_mem, and non-overlapping .pdata splitting in PEPatcher."""
    # 1. Intel CET instructions (`endbr64`, `rdsspq rdx`, `incsspq rdx`) + `lea rax, [rcx + 7]; ret`
    cet_code = (
        b"\xF3\x0F\x1E\xFA"      # endbr64
        b"\xF3\x48\x0F\x1E\xCA"  # rdsspq rdx
        b"\xF3\x48\x0F\xAE\xEA"  # incsspq rdx
        b"\x48\x8D\x41\x07"      # lea rax, [rcx + 7]
        b"\xC3"                  # ret
    )
    # 2. Non-leaf function @ 0x140001080 (calls 0x140001000) so COFF emits a .pdata entry
    nonleaf_code = (
        b"\x48\x83\xEC\x28"      # sub rsp, 0x28
        + b"\xE8" + struct.pack("<i", 0x00 - (0x84 + 5))  # call 0x140001000
        + b"\x48\x83\xC4\x28"    # add rsp, 0x28
        + b"\xC3"                # ret
    )

    text = bytearray(b"\xCC" * 0x400)
    text[0x00 : len(cet_code)] = cet_code
    text[0x80 : 0x80 + len(nonleaf_code)] = nonleaf_code

    # Add a monolithic .pdata entry covering [0x1000, 0x1400) in .rdata and point EXCEPTION_TABLE to it
    pe_bytes = bytearray(build_pe64_three_sections(bytes(text), struct.pack("<III", 0x1000, 0x1400, 0x2010)))
    # Patch EXCEPTION_TABLE DataDirectory (index 3) in OptionalHeader (PE64: opt_off + 112 + 3*8)
    pe_off = struct.unpack_from("<I", pe_bytes, 0x3C)[0]
    dd_exc_off = pe_off + 24 + 112 + 3 * 8
    struct.pack_into("<II", pe_bytes, dd_exc_off, 0x2000, 12)

    exe = tmp_path / "cet_pdata.exe"
    exe.write_bytes(bytes(pe_bytes))
    proj = karyo.create(exe, tmp_path / "ws_cet")

    # Verify CET lifting + optimization collapses cleanly to `add i64 %rcx, 7`
    with proj.experiment("cet_lift") as exp:
        ir = proj.func(0x140001000).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        assert ir.verify()[0]
        assert "add i64 %rcx, 7" in ir.text
        exp.commit("cet_ok")

    # Verify StateExpr.reg_mem signed offsets & ConcolicExplorer handling of CET instructions
    e_pos = karyo.StateExpr.reg_mem("rbp", 0x10, 8)
    assert e_pos.kind == "mem" and e_pos.lhs is not None and e_pos.lhs.kind == "add"
    e_neg = karyo.StateExpr.reg_mem("rsp", -0x8, 4)
    assert e_neg.kind == "mem" and e_neg.lhs is not None and e_neg.lhs.kind == "sub"

    with proj.experiment("cet_concolic") as exp:
        cfg = karyo.ConcolicConfig(
            entry_va=0x140001000,
            node_key=karyo.NodeKeySpec(vpc_expr=karyo.StateExpr.reg_mem("rbp", 0x10, 8)),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=32),
        )
        res = proj.func(0x140001000).explore_concolic(config=cfg)
        assert res.ir.verify()[0]
        exp.commit("cet_concolic_ok")

    # Verify PEPatcher splits the monolithic [0x1000, 0x1400) .pdata entry without overlaps
    with proj.experiment("pdata_split") as exp:
        ir_nl = proj.func(0x140001080).lift(opt_pipeline=karyo.passes.CLEAN_LIFT_PIPELINE)
        assert ir_nl.verify()[0]
        exp.commit("nonleaf_lifted")

    patched = tmp_path / "cet_pdata_patched.exe"
    proj.patch_binary(patched, [0x140001080], wipe_ranges=[(0x140001100, 0x140001380)])
    proj2 = karyo.create(patched, tmp_path / "ws_cet_patched")
    pdatas = proj2.pdata_entries
    assert len(pdatas) >= 2
    for prev, cur in zip(pdatas, pdatas[1:]):
        assert prev.start_va < prev.end_va
        assert prev.end_va <= cur.start_va, f"Overlapping .pdata: {prev} vs {cur}"


def test_concolic_fork_on_setcc_resolves_branchless_vm_jcc(tmp_path):
    """ConcolicConfig(fork_policy=ForkPolicy(fork_on_setcc=True)) forks on symbolic x86 `setcc` instructions and
    keeps both arms separated in `NodeKey` so branchless VM conditional dispatch tables
    (like Tencent VM `.tvm0`) resolve to clean native branches without overlay patching."""
    # Entry @ 0x140001000:
    #   85 c9                 test ecx, ecx
    #   0f 94 c2              setz dl
    #   48 0f b6 d2           movzx rdx, dl
    #   48 8d 05 f0 0f 00 00  lea rax, [rip + 0xff0] -> 0x140002000 (.rdata jump table)
    #   48 8b 04 d0           mov rax, [rax + rdx*8]
    #   ff e0                 jmp rax
    # Target 0 (dl==0, ecx!=0) @ 0x140001040: mov eax, 0x1111; ret
    # Target 1 (dl==1, ecx==0) @ 0x140001060: mov eax, 0x2222; ret
    entry = bytes.fromhex(
        "85 c9"
        "0f 94 c2"
        "48 0f b6 d2"
        "48 8d 05 f0 0f 00 00"
        "48 8b 04 d0"
        "ff e0"
    )
    # Fix exact RIP-relative disp32 from `lea rax, [rip + disp32]` (starts at +9, ends at +16 = 0x140001010)
    disp = 0x140002000 - 0x140001010
    entry = entry[:12] + struct.pack("<i", disp) + entry[16:]

    t0 = b"\xb8" + struct.pack("<I", 0x1111) + b"\xc3"
    t1 = b"\xb8" + struct.pack("<I", 0x2222) + b"\xc3"

    text = bytearray(b"\xCC" * 0x200)
    text[0x00 : len(entry)] = entry
    text[0x40 : 0x40 + len(t0)] = t0
    text[0x60 : 0x60 + len(t1)] = t1

    rdata = struct.pack("<QQ", 0x140001040, 0x140001060)
    exe = tmp_path / "setcc_branchless.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), rdata))
    proj = karyo.create(exe, tmp_path / "ws_setcc")

    with proj.experiment("fork_on_setcc") as exp:
        cfg = karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="branchless_jcc",
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001200,
                internal_ranges=[(0x140001000, 0x140001200)],
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=64),
            fork_policy=karyo.ForkPolicy(fork_on_setcc=True),
        )
        res = proj.explore_concolic(cfg)
        assert res.ir.verify()[0]
        assert res.vm_exits == 2
        assert "4369" in res.ir.text  # 0x1111
        assert "8738" in res.ir.text  # 0x2222
        assert "call i64 %" not in res.ir.text
        exp.commit("fork_on_setcc_ok")


def test_concolic_preserves_iat_data_loads(tmp_path):
    """Data loads from PE IAT slots (`mov rax, [__imp_Foo]`) must stay runtime loads from `iat_va`
    rather than folding into Karyo's synthetic `0x7DF00xxx` stub addresses, while direct
    `call [__imp_Foo]` instructions still resolve to `@__karyo_iat_Foo`."""
    # Build a PE64 with an import directory containing `ntoskrnl.exe!ProbeForWrite` at IAT 0x140002040
    # First build a base PE64, then add an import using `patch_binary(add_imports=...)`!
    # Entry @ 0x140001000:
    #   sub rsp, 0x28
    #   mov rax, [rip + disp_to_iat]   ; data load of IAT pointer (must NOT fold to 0x7DF00xxx)
    #   cmp rcx, rax
    #   sete al
    #   movzx eax, al
    #   add rsp, 0x28
    #   ret
    base_exe = tmp_path / "iat_base.exe"
    base_exe.write_bytes(build_pe64_three_sections(b"\xC3" + b"\xCC" * 0x1FF, b"\x00" * 0x200))
    p0 = karyo.create(base_exe, tmp_path / "ws_iat0")
    imp_exe = tmp_path / "iat_with_imp.exe"
    rep = p0.patch_binary(imp_exe, add_imports={"ntoskrnl.exe": ["ProbeForWrite"]})
    iat_va = rep.import_iat_vas["ProbeForWrite"]

    # Now patch function at 0x140001000 with `mov rax, [rip+disp]; cmp rcx, rax; sete al; movzx eax, al; ret`
    #   48 8b 05 <disp32>  (7 bytes, ends at 0x140001007)
    #   48 39 c1           (3 bytes) cmp rcx, rax
    #   0f 94 c0           (3 bytes) sete al
    #   0f b6 c0           (3 bytes) movzx eax, al
    #   c3                 (1 byte)  ret
    disp = iat_va - 0x140001007
    fn_code = b"\x48\x8b\x05" + struct.pack("<i", disp) + bytes.fromhex("48 39 c1 0f 94 c0 0f b6 c0 c3")
    p1 = karyo.create(imp_exe, tmp_path / "ws_iat1")
    final_exe = tmp_path / "iat_final.exe"
    rep2 = p1.patch_binary(final_exe, raw_patches=[(0x140001000, fn_code)])
    assert rep2.raw_patches_applied == 1

    proj = karyo.create(final_exe, tmp_path / "ws_iat2")
    assert any(imp["name"] == "ProbeForWrite" and imp["iat_va"] == iat_va for imp in proj.imports)
    with proj.experiment("iat_data_load") as exp:
        cfg = karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="cmp_iat_ptr",
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001040,
                internal_ranges=[(0x140001000, 0x140001040)],
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=32),
        )
        res = proj.explore_concolic(cfg)
        assert res.ir.verify()[0]
        assert str(iat_va) in res.ir.text, f"Expected runtime load from IAT {iat_va:#x}:\n{res.ir.text}"
        assert "2112880640" not in res.ir.text  # 0x7DF00000 synthetic stub must NOT be folded
        exp.commit("iat_data_load_ok")


def test_patch_binary_add_imports_raw_patches_import_rewrites_and_disasm_range(tmp_path):
    """Verify `proj.disasm_range`, non-destructive `add_imports`, `raw_patches`, and
    `import_rewrites` on both `E8` call sites and wrapper entries without lifted functions."""
    # Caller @ 0x140001000:
    #   sub rsp, 0x28          (48 83 ec 28)
    #   call 0x140001040       (e8 37 00 00 00)  ; call @ 0x140001004 -> wrapper 0x140001040
    #   add rsp, 0x28          (48 83 c4 28)
    #   ret                    (c3)
    # Wrapper @ 0x140001040:
    #   xor eax, eax; ret      (31 c0 c3 + nops to 16B)
    caller = bytes.fromhex("48 83 ec 28 e8 37 00 00 00 48 83 c4 28 c3")
    wrapper = bytes.fromhex("31 c0 c3 90 90 90 90 90")
    text = bytearray(b"\xCC" * 0x200)
    text[0x00 : len(caller)] = caller
    text[0x40 : 0x40 + len(wrapper)] = wrapper

    exe = tmp_path / "api_rewrite_in.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws_api_rw")

    # Verify `proj.disasm_range` covers exact caller instructions
    insns = proj.disasm_range(0x140001000, 0x140001000 + len(caller))
    assert [i["mnemonic"] for i in insns] == ["sub", "call", "add", "ret"]
    assert insns[1]["va"] == 0x140001004 and insns[1]["direct_target"] == 0x140001040

    out_exe = tmp_path / "api_rewrite_out.exe"
    rep = proj.patch_binary(
        out_exe,
        add_imports={"ntoskrnl.exe": ["ObReferenceObjectByName", "ZwQuerySystemInformation"]},
        raw_patches=[(0x140001080, b"\x90\x90\xC3")],
        import_rewrites={
            0x140001004: "ObReferenceObjectByName",
            0x140001040: "ObReferenceObjectByName",
        },
    )
    assert rep.raw_patches_applied == 1
    assert rep.import_rewrites_applied == 2
    assert "ObReferenceObjectByName" in rep.import_iat_vas
    assert "ObReferenceObjectByName" in rep.import_thunk_vas

    proj2 = karyo.create(out_exe, tmp_path / "ws_api_rw_verify")
    imp_names = {imp["name"] for imp in proj2.imports}
    assert {"ObReferenceObjectByName", "ZwQuerySystemInformation"}.issubset(imp_names)

    # Caller's `call` now targets the IAT thunk directly
    call_ins = proj2.disasm(0x140001004, max_insns=1)[0]
    assert call_ins["mnemonic"] == "call"
    assert call_ins["direct_target"] == rep.import_thunk_vas["ObReferenceObjectByName"]

    # Both the IAT thunk and the patched wrapper jump indirectly through the new IAT slot
    for va in (rep.import_thunk_vas["ObReferenceObjectByName"], 0x140001040):
        j = proj2.disasm(va, max_insns=1)[0]
        assert j["mnemonic"] == "jmp"
        assert j["va"] + j["length"] + j["operands"][0]["disp"] == rep.import_iat_vas["ObReferenceObjectByName"]

    # Raw patch landed cleanly
    assert [i["mnemonic"] for i in proj2.disasm_range(0x140001080, 0x140001083)] == ["nop", "nop", "ret"]


def test_concolic_subbuffer_splitting_folds_stack_xor_string_loop(tmp_path):
    """Sub-buffer arena splitting carves external-call stack buffers into isolated small allocas
    and attaches pointer-induction `PHINode` loops (`*p++ ^= i`) to them, allowing LLVM O3 to
    unroll and fold stack-string XOR decryptors directly into plaintext constants."""
    # Plaintext: b"ACE-CORE30\x00" (11 bytes)
    # Encrypted with buf[i] ^= i:
    #   qword0 = 0x42544a472e474241 ("ABG.GJTB"), dword1 = 0x000a393b (";9\n\0")
    # Function @ 0x140001000:
    #   48 83 ec 48                      sub rsp, 0x48
    #   48 b8 41 42 47 2e 47 4a 54 42    mov rax, 0x42544a472e474241
    #   48 89 44 24 20                   mov [rsp+0x20], rax
    #   c7 44 24 28 3b 39 0a 00          mov dword ptr [rsp+0x28], 0x000a393b
    #   48 8d 54 24 20                   lea rdx, [rsp+0x20]
    #   31 c0                            xor eax, eax
    # loop (@ +32 = 0x140001020):
    #   89 c1                            mov ecx, eax
    #   30 0a                            xor [rdx], cl
    #   48 ff c2                         inc rdx
    #   ff c0                            inc eax
    #   83 f8 0b                         cmp eax, 11
    #   72 f2                            jb loop (-14)
    #   48 8d 54 24 20                   lea rdx, [rsp+0x20]
    #   e8 ...                           call 0x140001080 (external native helper)
    #   48 83 c4 48                      add rsp, 0x48
    #   c3                               ret
    fn = bytes.fromhex(
        "48 83 ec 48"
        "48 b8 41 42 47 2e 47 4a 54 42"
        "48 89 44 24 20"
        "c7 44 24 28 3b 39 0a 00"
        "48 8d 54 24 20"
        "31 c0"
        "89 c1"
        "30 0a"
        "48 ff c2"
        "ff c0"
        "83 f8 0b"
        "72 f2"
        "48 8d 54 24 20"
    )
    call_va = 0x140001000 + len(fn)
    fn += b"\xe8" + struct.pack("<i", 0x140001080 - (call_va + 5)) + bytes.fromhex("48 83 c4 48 c3")

    text = bytearray(b"\xCC" * 0x200)
    text[0x00 : len(fn)] = fn
    text[0x80 : 0x83] = b"\x31\xc0\xc3"  # external helper @ 0x140001080

    exe = tmp_path / "stack_xor_str.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws_stack_xor")

    with proj.experiment("stack_xor_fold") as exp:
        cfg = karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="decrypt_stack_str",
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001080,
                internal_ranges=[(0x140001000, 0x140001080)],
                external_ranges=[(0x140001080, 0x140001200)],
                stack_out_param_sync_bytes=16,
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=128),
        )
        res = proj.explore_concolic(cfg)
        assert res.ir.verify()[0]
        assert "xor i8" not in res.ir.text, f"Expected XOR loop to fold completely:\n{res.ir.text}"
        # Plaintext "ACE-CORE" (either merged as i64 4995142086648218433 or stored byte-by-byte)
        # and "30\0" (12339) must be folded to constants in the stack buffer.
        has_qword = "4995142086648218433" in res.ir.text
        has_bytes = all(f"store i8 {b}," in res.ir.text for b in b"ACE-CORE")
        assert has_qword or has_bytes, res.ir.text
        assert "12339" in res.ir.text, res.ir.text
        assert "declare i64 @__karyo_va_140001080(i64, i64)" in res.ir.text, res.ir.text
        assert "@karyo.intrinsic.entry_reg" not in res.ir.text, res.ir.text
        exp.commit("stack_xor_fold_ok")


def test_concolic_x64_32bit_xchg_zero_extends_and_absorbing_folds(tmp_path: Path):
    """Regression (VMP 3.9.4): x86-64 32-bit GPR writes (e.g. `xchg [mem], esi`) must
    zero-extend the upper 32 bits, and absorbing ops (`0 & sym`) must fold to concrete 0."""
    fn = bytes.fromhex(
        "48 83 ec 28"                    # sub rsp, 0x28
        "c7 44 24 10 00 00 00 00"        # mov dword ptr [rsp+0x10], 0
        "48 be 05 00 00 00 02 00 00 00"  # mov rsi, 0x0000000200000005
        "87 74 24 10"                    # xchg dword ptr [rsp+0x10], esi  -> rsi must become 0
        "83 f9 05"                       # cmp ecx, 5 (symbolic)
        "0f 92 c0"                       # setb al    (symbolic)
        "24 00"                          # and al, 0  (absorbing fold -> concrete 0)
        "0f b6 c0"                       # movzx eax, al
        "48 01 f0"                       # add rax, rsi (0 + 0 = concrete 0)
        "48 c7 44 24 18 2a 00 00 00"     # mov qword ptr [rsp+0x18], 42
        "48 8b 44 04 18"                 # mov rax, [rsp + rax + 0x18]
        "48 83 c4 28 c3"                 # add rsp, 0x28; ret
    )
    text = bytearray(b"\xCC" * 0x200)
    text[0 : len(fn)] = fn

    exe = tmp_path / "x64_xchg_zext_absorb.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws_xchg_zext")

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="xchg_zext_absorb",
            num_args=1,
            budgets=karyo.ConcolicBudgetSpec(max_nodes=64),
        )
    )
    assert res.ir.verify()[0]
    assert res.vm_exits >= 1
    assert "inttoptr" not in res.ir.text, res.ir.text
    assert "ret i64 42" in res.ir.text, res.ir.text


def test_concolic_twoval_branchless_table_load_forks_vm_jcc_loop(tmp_path: Path):
    """Regression (VMP 3.9.4): TwoVal flat-pair domain propagates 2-valued branchless
    offsets across registers and concrete stack slots, forking `load [vsp + idx]` cleanly
    to recover a native loop with zero indirect branches."""
    loop_va = 0x140001030
    exit_va = 0x140001060

    entry = (
        bytes.fromhex("48 83 ec 28 31 c0 31 d2")
        + b"\x48\xbb" + struct.pack("<Q", exit_va)
        + bytes.fromhex("48 89 5c 24 10")
        + b"\x48\xbb" + struct.pack("<Q", loop_va)
        + bytes.fromhex("48 89 5c 24 18")
    )
    jmp_src = 0x140001000 + len(entry)
    entry += b"\xeb" + struct.pack("<b", loop_va - (jmp_src + 2))

    loop_body = bytes.fromhex(
        "89 d6"              # mov esi, edx
        "31 ce"              # xor esi, ecx
        "01 f0"              # add eax, esi
        "ff c2"              # inc edx
        "83 fa 0a"           # cmp edx, 10
        "0f 92 c3"           # setb bl
        "0f b6 db"           # movzx ebx, bl
        "48 c1 e3 03"        # shl rbx, 3         -> TwoVal{0, 8}
        "48 83 e3 08"        # and rbx, 8
        "48 8d 7c 24 10"     # lea rdi, [rsp+0x10]
        "48 01 df"           # add rdi, rbx       -> TwoVal{rsp+0x10, rsp+0x18}
        "48 89 3c 24"        # mov [rsp], rdi     (round-trip through mem_twoval)
        "48 8b 3c 24"        # mov rdi, [rsp]
        "48 8b 37"           # mov rsi, [rdi]     (2-way concrete table load -> fork!)
        "ff e6"              # jmp rsi
    )
    exit_body = bytes.fromhex("48 83 c4 28 c3")

    text = bytearray(b"\xCC" * 0x200)
    text[0x00 : len(entry)] = entry
    text[0x30 : 0x30 + len(loop_body)] = loop_body
    text[0x60 : 0x60 + len(exit_body)] = exit_body

    exe = tmp_path / "twoval_vm_jcc_loop.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws_twoval_jcc")

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="twoval_loop",
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001080,
                internal_ranges=[(0x140001000, 0x140001080)],
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=256),
        )
    )
    assert res.ir.verify()[0]
    assert res.vm_exits >= 1
    assert "karyo.jump_indirect" not in res.ir.text, res.ir.text

    patched = tmp_path / "twoval_vm_jcc_loop.patched.exe"
    proj.patch_binary(patched, [res.ir])
    proj_p = karyo.create(patched, tmp_path / "ws_twoval_jcc_patched")
    for x in (0, 3, 7, 0x1234):
        expected = sum((i ^ x) for i in range(10)) & 0xFFFFFFFF
        r_orig = proj.emulate(0x140001000, regs={"rcx": x}, max_insns=2000)
        r_new = proj_p.emulate(0x140001000, regs={"rcx": x}, max_insns=2000)
        assert r_orig.final_regs["rax"] == expected
        assert r_new.final_regs["rax"] == expected


def test_concolic_overlapping_misaligned_alloca_store_to_load_forwarding(tmp_path: Path):
    """Regression (VMP 3.9.4): byte-granular intra-block store-to-load forwarding collapses
    misaligned overlapping stores (`store i64` at `+2`, `store i32` at `+0`, `load i64` at `+0`)
    that LLVM SROA/GVN leave unpromoted."""
    # Function @ 0x140001000(ecx):
    #   sub rsp, 0x28
    #   mov rax, 0x0014000000000000
    #   mov [rsp+0x12], rax     ; writes bytes [0x12..0x19] (0x00 at 0x12..0x17, 0x14 at 0x18)
    #   mov [rsp+0x10], ecx     ; overwrites bytes [0x10..0x13] with symbolic ecx
    #   mov rax, [rsp+0x10]     ; reads bytes [0x10..0x17] -> must forward to `zext i32 ecx to i64`
    #   add rsp, 0x28
    #   ret
    fn = bytes.fromhex(
        "48 83 ec 28"
        "48 b8 00 00 00 00 00 00 14 00"
        "48 89 44 24 12"
        "89 4c 24 10"
        "48 8b 44 24 10"
        "48 83 c4 28 c3"
    )
    text = bytearray(b"\xCC" * 0x200)
    text[0 : len(fn)] = fn

    exe = tmp_path / "misaligned_alloca_fwd.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws_misaligned_fwd")

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="misaligned_fwd",
            num_args=1,
            budgets=karyo.ConcolicBudgetSpec(max_nodes=64),
        )
    )
    assert res.ir.verify()[0]
    assert "alloca" not in res.ir.text, f"Expected misaligned alloca to be eliminated:\n{res.ir.text}"
    assert "and i64 %rcx, 4294967295" in res.ir.text, res.ir.text


def test_patch_binary_and_verify_reject_raw_state_abi_mismatch(tmp_path: Path) -> None:
    """`patch_binary` and `verify_by_emulation` reject `use_raw_state_shim` mismatches vs cached `karyo.raw_state_abi`."""
    # mov rax, rcx; add rax, 7; ret
    fn_code = b"\x48\x89\xC8\x48\x83\xC0\x07\xC3"
    text = bytearray(b"\xCC" * 0x200)
    text[0x00 : len(fn_code)] = fn_code
    text[0x40 : 0x40 + len(fn_code)] = fn_code

    exe = tmp_path / "abi_mismatch.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws_abi")
    fn_raw = proj.add_function(0x140001000, name="fn_raw")
    fn_std = proj.add_function(0x140001040, name="fn_std")

    with proj.experiment("lift_both") as exp:
        ir_raw = fn_raw.lift(raw_state_abi=True)
        ir_std = fn_std.lift(raw_state_abi=False)
        assert ir_raw.verify()[0] and ir_std.verify()[0]
        exp.commit("committed")

    out_exe = tmp_path / "abi_mismatch.patched.exe"
    for fn, wrong_shim in [(fn_raw, False), (fn_std, True)]:
        with pytest.raises((ValueError, RuntimeError), match="raw_state_abi"):
            proj.patch_binary(out_exe, functions=[fn], use_raw_state_shim=wrong_shim)
        with pytest.raises((ValueError, RuntimeError), match="raw_state_abi"):
            fn.verify_by_emulation(inputs=[karyo.InputCase(args=[1])], use_raw_state_shim=wrong_shim)


def _rebase_pe32(pe_bytes: bytes, new_image_base: int) -> bytes:
    """Apply PE32 .reloc HIGHLOW fixups and update OptionalHeader.ImageBase for ASLR tests."""
    buf = bytearray(pe_bytes)
    e_lfanew = struct.unpack_from("<I", buf, 0x3C)[0]
    opt_off = e_lfanew + 24
    old_base = struct.unpack_from("<I", buf, opt_off + 28)[0]
    delta = (new_image_base - old_base) & 0xFFFFFFFF
    struct.pack_into("<I", buf, opt_off + 28, new_image_base)

    num_secs = struct.unpack_from("<H", buf, e_lfanew + 6)[0]
    opt_sz = struct.unpack_from("<H", buf, e_lfanew + 20)[0]
    dd_off = opt_off + 96
    rel_rva, rel_sz = struct.unpack_from("<II", buf, dd_off + 5 * 8)
    secs = []
    so = opt_off + opt_sz
    for _ in range(num_secs):
        vsz, va, rsz, rptr = struct.unpack_from("<IIII", buf, so + 8)
        secs.append((va, vsz, rptr, rsz))
        so += 40

    def rva_to_off(rva: int) -> int:
        for va, vsz, rptr, rsz in secs:
            if va <= rva < va + max(vsz, rsz):
                return rptr + (rva - va)
        raise AssertionError(f"Unmapped RVA {rva:#x}")

    if rel_rva and rel_sz:
        roff = rva_to_off(rel_rva)
        pos = 0
        while pos + 8 <= rel_sz:
            page_rva, blk_sz = struct.unpack_from("<II", buf, roff + pos)
            if blk_sz < 8:
                break
            for j in range(8, blk_sz, 2):
                entry = struct.unpack_from("<H", buf, roff + pos + j)[0]
                typ, off = entry >> 12, entry & 0xFFF
                if typ == 3:
                    foff = rva_to_off(page_rva + off)
                    val = struct.unpack_from("<I", buf, foff)[0]
                    struct.pack_into("<I", buf, foff, (val + delta) & 0xFFFFFFFF)
            pos += blk_sz
    return bytes(buf)


def test_aslr_rebase_no_corrupted_int_constants_and_indexed_tables_relocated(tmp_path: Path) -> None:
    """Rebased PE32 keeps integer constants inside [image_base, image_end) intact while relocating indexed global tables."""
    # 0x00401000: mov eax, [ecx*4 + 0x00403000]; ret
    fn_tbl = b"\x8B\x04\x8D" + struct.pack("<I", 0x00403000) + b"\xC3"
    # 0x00401040: mov eax, ecx; xor eax, 0x00401000; ret
    fn_hash = b"\x89\xC8\x35" + struct.pack("<I", 0x00401000) + b"\xC3"
    text = bytearray(b"\xCC" * 0x800)
    text[0x00 : len(fn_tbl)] = fn_tbl
    text[0x40 : 0x40 + len(fn_hash)] = fn_hash
    data = struct.pack("<4I", 100, 200, 300, 400) + b"\x00" * (0x200 - 16)

    exe = tmp_path / "pe32_aslr_real.exe"
    exe.write_bytes(_build_pe32_with_reloc(bytes(text), data))

    proj = karyo.create(exe, tmp_path / "ws_aslr")
    fn1 = proj.add_function(0x00401000, name="tbl_fn")
    fn2 = proj.add_function(0x00401040, name="hash_fn")

    def make_cfg(va: int, nm: str) -> karyo.ConcolicConfig:
        return karyo.ConcolicConfig(
            entry_va=va,
            func_name=nm,
            fresh_stack=False,
            stack_base=0x180000,
            stack_top=0x18FF00,
            sentinel_va=0x18FFFF,
            initial_regs={"ESP": 0x18FF00},
            symbolic_regs=["ECX"],
            num_args=1,
        )

    ov = proj.overlay.clone()
    ov.add_const(0x18FF00, struct.pack("<I", 0x18FFFF), label="ret")
    with proj.experiment("lift") as exp:
        r1 = proj.explore_concolic(make_cfg(0x00401000, "tbl_fn"), overlay=ov)
        r2 = proj.explore_concolic(make_cfg(0x00401040, "hash_fn"), overlay=ov)
        assert r1.ir.verify()[0] and r2.ir.verify()[0]
        exp.commit("committed")

    patched = tmp_path / "pe32_aslr_real.patched.exe"
    rep = proj.patch_binary(patched, functions=[fn1, fn2])
    patched_bytes = patched.read_bytes()
    _, _, _, relocs = _parse_pe_headers_and_relocs(patched_bytes)
    highlow_rvas = [rva for typ, rva in relocs if typ == 3]

    tbl_rec, hash_rec = rep.functions[0], rep.functions[1]
    tbl_start_rva = tbl_rec.injected_code_va - 0x00400000
    tbl_end_rva = tbl_start_rva + tbl_rec.code_size
    hash_start_rva = hash_rec.injected_code_va - 0x00400000
    hash_end_rva = hash_start_rva + hash_rec.code_size

    assert any(tbl_start_rva <= rva < tbl_end_rva for rva in highlow_rvas), highlow_rvas
    assert not any(hash_start_rva <= rva < hash_end_rva for rva in highlow_rvas), highlow_rvas

    rebased = tmp_path / "pe32_aslr_real.rebased.exe"
    rebased.write_bytes(_rebase_pe32(patched_bytes, 0x10400000))
    p_reb = karyo.create(rebased, tmp_path / "ws_reb")
    res_tbl = p_reb.emulate(0x10401000, regs={"ecx": 2})
    assert res_tbl.halted_cleanly and res_tbl.final_regs["eax"] == 300
    res_hash = p_reb.emulate(0x10401040, regs={"ecx": 0x1234})
    assert res_hash.halted_cleanly and res_hash.final_regs["eax"] == (0x1234 ^ 0x00401000)



