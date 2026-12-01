"""Tests for PE32 HIGHLOW relocations, single merged .reloc, multi-callsite & x86 stack arity
inference, x64 .pdata/.xdata unwind info, XMM0 FP arg binding, and Z3 switch recovery.
"""

from __future__ import annotations

import struct
from pathlib import Path

import karyo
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
        optimize=True,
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
    four_off = len(c64)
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
                entry_va=0x140001000,
                entry_end_va=0x140001100,
                vm_ranges=[(0x140001000, 0x140001150)],
                native_call_ranges=[(0x140001200, 0x140001300)],
            ),
            optimize=True,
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
                entry_va=0x401000,
                entry_end_va=0x401040,
                vm_ranges=[(0x401000, 0x401100)],
                native_call_ranges=[(0x401200, 0x401300)],
            ),
            optimize=True,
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
                    entry_va=0x140001000,
                    entry_end_va=0x140001040,
                    vm_ranges=[(0x140001000, 0x140001040)],
                    native_call_ranges=[(0x140001A00, 0x140001B00)],
                ),
                optimize=True,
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
            optimize=True,
        )
    )
    assert res.ir.verify()[0]
    assert "fptosi double" in res.ir.text


def test_concolic_z3_switch_recovery_on_symbolic_branchind(tmp_path: Path) -> None:
    """1b/2.2: Symbolic BRANCHIND jump table in ConcolicExplorer expands via Z3 into SwitchInst."""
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

    exe = tmp_path / "z3_switch.exe"
    exe.write_bytes(build_pe64_three_sections(bytes(text), bytes(rdata)))
    proj = karyo.create(exe, tmp_path / "ws")
    ov = proj.overlay
    ov.add_const(0x140002000, bytes(rdata[:32]), label="jtbl")

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="sub_140001000",
            num_args=1,
            optimize=True,
        ),
        overlay=ov,
    )
    assert res.ir.verify()[0]
    assert "karyo.jump_indirect" not in res.ir.text
    assert "switch i64" in res.ir.text or "select " in res.ir.text

    patched = tmp_path / "z3_switch.patched.exe"
    with proj.experiment("sw") as exp:
        r2 = proj.explore_concolic(
            karyo.ConcolicConfig(entry_va=0x140001000, func_name="sub_140001000", num_args=1, optimize=True),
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


def test_concolic_z3_verify_equiv_raw_vs_optimized(tmp_path: Path) -> None:
    """4: Prove semantic equivalence (Z3 QF_BV) between raw and optimized ConcolicExplorer IR."""
    # Linear MBA `(rcx ^ rdx) + 2 * (rcx & rdx)` == `rcx + rdx`
    # mov rax, rcx; xor rax, rdx; and rcx, rdx; lea rax, [rax + rcx*2]; ret
    code = (
        b"\x48\x89\xC8" +  # mov rax, rcx
        b"\x48\x31\xD0" +  # xor rax, rdx
        b"\x48\x21\xD1" +  # and rcx, rdx
        b"\x48\x8D\x04\x48" +  # lea rax, [rax + rcx*2]
        b"\xC3"
    )
    exe = tmp_path / "z3_equiv.exe"
    exe.write_bytes(build_pe64_three_sections(code + b"\xCC" * (0x400 - len(code)), b""))
    proj = karyo.create(exe, tmp_path / "ws")

    raw_res = proj.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="sub_140001000", num_args=2, optimize=False)
    )
    opt_res = proj.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="sub_140001000", num_args=2, optimize=True)
    )
    assert raw_res.ir.verify()[0] and opt_res.ir.verify()[0]
    proof = karyo.z3.verify_equiv(raw_res.ir, opt_res.ir)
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
                entry_va=0x140001000,
                entry_end_va=0x140001020,
                vm_ranges=[(0x140001000, 0x140001050)],
                native_call_ranges=[(0x140001200, 0x140001300)],
            ),
            optimize=True,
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
