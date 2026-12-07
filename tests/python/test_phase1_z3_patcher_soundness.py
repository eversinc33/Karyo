"""Soundness tests for PEPatcher and COFF codegen: x86 fastcall IAT/extra symbol
resolution, rejection of unresolved jump_indirect/entry_reg/clobber_reg intrinsics,
lowering of surviving clobber_range without runtime stub calls, and .pdata merge safety.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import karyo
from test_extracted_vm_regressions import _build_pe32_three_sections, _build_pe64_with_reloc_and_pdata
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_pe_patcher_resolves_x86_fastcall_iat_and_extra_symbols(tmp_path: Path) -> None:
    """PEPatcher must resolve x86 fastcall-mangled @__karyo_iat_*, @__karyo_va_*, and extra_symbols."""
    base_exe = tmp_path / "pe32_base.exe"
    base_exe.write_bytes(
        _build_pe32_three_sections(b"\xC3" + b"\xCC" * 0x2FF, b"\x00" * 0x200, b"\x00" * 0x200)
    )
    p0 = karyo.create(base_exe, tmp_path / "ws_imp")
    imp_exe = tmp_path / "pe32_with_iat.exe"
    p0.patch_binary(imp_exe, add_imports={"kernel32.dll": ["ExitProcess"]})

    proj = karyo.create(imp_exe, tmp_path / "ws_patch")
    ir_text = """
declare x86_fastcallcc void @__karyo_iat_ExitProcess(i32)
declare x86_fastcallcc i32 @__karyo_va_401200(i32)
declare x86_fastcallcc i32 @custom_fast(i32, i32, i32)

define i32 @sub_401000(i32 %x) {
entry:
  %a = call x86_fastcallcc i32 @__karyo_va_401200(i32 %x)
  %b = call x86_fastcallcc i32 @custom_fast(i32 %a, i32 2, i32 3)
  call x86_fastcallcc void @__karyo_iat_ExitProcess(i32 %b)
  ret i32 %b
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86", entry_va=0x401000)
    assert ir.verify()[0]

    out_exe = tmp_path / "pe32_patched.exe"
    rep = proj.patch_binary(
        out_exe,
        functions=[ir],
        extra_symbols={"custom_fast": 0x401200},
    )
    assert len(rep.functions) == 1
    assert out_exe.exists()


def test_coff_codegen_and_patcher_reject_unresolved_jump_indirect_and_entry_clobber_regs(
    tmp_path: Path,
) -> None:
    """Live @karyo.jump_indirect, @karyo.intrinsic.entry_reg, and @karyo.intrinsic.clobber_reg.i64
    must be rejected by both COFF codegen (`emit_coff`) and PE patching (`patch_binary`)."""
    exe = tmp_path / "pe64_base.exe"
    exe.write_bytes(build_pe64_three_sections(b"\xC3" + b"\xCC" * 0x1FF, b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws")

    cases = [
        (
            "jump_indirect",
            """
declare void @karyo.jump_indirect(i64, i64)

define i64 @sub_140001000(i64 %x) {
entry:
  call void @karyo.jump_indirect(i64 %x, i64 5368713232)
  ret i64 0
}
""",
        ),
        (
            "entry_reg",
            """
declare i64 @karyo.intrinsic.entry_reg(i32)

define i64 @sub_140001000() {
entry:
  %r = call i64 @karyo.intrinsic.entry_reg(i32 0)
  ret i64 %r
}
""",
        ),
        (
            "clobber_reg",
            """
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)

define i64 @sub_140001000() {
entry:
  %r = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  ret i64 %r
}
""",
        ),
    ]

    for name, ir_text in cases:
        ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
        assert ir.verify()[0], name

        with pytest.raises(Exception):
            ir.emit_coff()

        out_exe = tmp_path / f"rejected_{name}.exe"
        with pytest.raises(Exception):
            proj.patch_binary(out_exe, functions=[ir])


def test_coff_codegen_lowers_surviving_clobber_range_without_runtime_stub(tmp_path: Path) -> None:
    """Surviving @karyo.intrinsic.clobber_range must lower cleanly in COFF/patching
    without emitting an external call to a runtime clobber_range stub."""
    exe = tmp_path / "pe64_clobber_range.exe"
    exe.write_bytes(build_pe64_three_sections(b"\xC3" + b"\xCC" * 0x1FF, b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws")

    ir_text = """
declare void @karyo.intrinsic.clobber_range(ptr, i64)

define i64 @sub_140001000() {
entry:
  %a = alloca [16 x i8], align 8
  call void @karyo.intrinsic.clobber_range(ptr %a, i64 8)
  ret i64 42
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    assert ir.verify()[0]

    coff = ir.emit_coff()
    assert b"karyo.intrinsic.clobber_range" not in coff

    out_exe = tmp_path / "pe64_clobber_range.patched.exe"
    rep = proj.patch_binary(out_exe, functions=[ir])
    assert len(rep.functions) == 1

    p2 = karyo.create(out_exe, tmp_path / "ws_verify")
    insns = p2.disasm(rep.functions[0].injected_code_va, max_insns=16)
    assert not any(insn["mnemonic"] == "call" for insn in insns)


def test_pe_patcher_pdata_split_does_not_corrupt_unwind_info(tmp_path: Path) -> None:
    """Patching a non-leaf function mid-range inside an existing .pdata RUNTIME_FUNCTION entry
    must NOT fabricate a trailing split `{end, orig_end, old_unwind_va}` reusing `old_unwind_va`."""
    text = bytearray(b"\xCC" * 0xC00)
    text[0xA00:0xA03] = b"\x31\xC0\xC3"  # helper at 0x140001A00

    old_unwind_rva = 0x2000
    old_unwind_va = 0x140000000 + old_unwind_rva
    pe_bytes = _build_pe64_with_reloc_and_pdata(
        bytes(text),
        b"\x00" * 0x200,
        pdata_entries=[(0x1000, 0x1800, old_unwind_rva)],
        pdata_rva=0x1900,
    )
    exe = tmp_path / "pdata_split.exe"
    exe.write_bytes(pe_bytes)
    proj = karyo.create(exe, tmp_path / "ws")

    ir_text = """
declare i64 @__karyo_va_140001a00(i64)

define i64 @sub_140001020(i64 %x) {
entry:
  %r = call i64 @__karyo_va_140001a00(i64 %x)
  %res = add i64 %r, 1
  ret i64 %res
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001020)
    assert ir.verify()[0]

    patched = tmp_path / "pdata_split.patched.exe"
    rep = proj.patch_binary(
        patched,
        functions=[ir],
        wipe_ranges=[(0x140001020, 0x600)],
    )
    assert len(rep.functions) == 1

    p2 = karyo.create(patched, tmp_path / "ws_patched")
    patched_va = rep.functions[0].injected_code_va
    patched_pdata = next((e for e in p2.pdata_entries if e.start_va == patched_va), None)
    assert patched_pdata is not None
    assert patched_pdata.unwind_va != old_unwind_va

    assert not any(
        e.start_va > 0x140001020 and e.unwind_va == old_unwind_va for e in p2.pdata_entries
    ), f"Fabricated trailing .pdata split reusing old_unwind_va={old_unwind_va:#x}: {p2.pdata_entries}"
