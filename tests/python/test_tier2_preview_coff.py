"""Tests for opt-in preview COFF stubbing (`stub_open_sites_for_preview`, `emit_coff(allow_preview=True)`)
and strict mechanical rejection of preview-stubbed IR in production COFF emission and `patch_binary`.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import karyo
from karyo import passes
from test_extracted_vm_regressions import _build_pe32_three_sections
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def _parse_coff_symbols(coff: bytes) -> tuple[int, list[str]]:
    """Minimal COFF object header + symbol/string-table parser returning (machine, undefined_symbols)."""
    assert len(coff) >= 20
    machine, _num_secs, _ts, symtab_off, num_syms, _opt_sz, _chars = struct.unpack_from(
        "<HHIIIHH", coff, 0
    )
    assert symtab_off > 0 and num_syms > 0
    strtab_off = symtab_off + num_syms * 18
    assert strtab_off + 4 <= len(coff)
    undef_syms: list[str] = []
    idx = 0
    while idx < num_syms:
        ent_off = symtab_off + idx * 18
        raw_name = coff[ent_off : ent_off + 8]
        _val, sec_num, _sym_type, _storage, num_aux = struct.unpack_from("<IhHBB", coff, ent_off + 8)
        z0, str_off = struct.unpack_from("<II", raw_name, 0)
        if z0 == 0:
            end = coff.index(b"\x00", strtab_off + str_off)
            name = coff[strtab_off + str_off : end].decode("ascii", errors="replace")
        else:
            name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        if sec_num == 0:
            undef_syms.append(name)
        idx += 1 + num_aux
    return machine, undef_syms


def test_stub_open_sites_for_preview_bundles_va_phi_unexplored_and_clobber() -> None:
    ir_text = """
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @karyo.intrinsic.unexplored(i64)
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)
declare void @llvm.trap()

define i64 @sub_140001000(i1 %cond, i64 %tgt) {
entry:
  %clob = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  %x = add i64 %tgt, %clob
  br i1 %cond, label %open_bb, label %unexp_bb

open_bb:
  call void @karyo.jump_indirect(i64 %x, i64 5368713232, i64 42) [ "karyo.rsp"(i64 4096), "karyo.ret"(i64 %x) ], !karyo.va !0
  %dead = add i64 %x, 123
  br label %join

unexp_bb:
  call void @karyo.intrinsic.unexplored(i64 5368713248), !karyo.va !1
  call void @llvm.trap()
  unreachable

join:
  %p = phi i64 [ %dead, %open_bb ]
  %res = add i64 %p, 1
  ret i64 %res
}

!0 = !{i64 5368713232}
!1 = !{i64 5368713248}
"""
    # 1. Default zero_clobber_regs=False: stubs open sites & unexplored, preserves clobber_reg, sets taint.
    ir1 = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    assert ir1.stub_open_sites_for_preview(zero_clobber_regs=False) == 2
    ok, err = ir1.verify()
    assert ok, err
    assert "@__karyo_open_site_42_140001010(i64" in ir1.text
    assert "@__karyo_unexplored_0()" in ir1.text
    assert "karyo.jump_indirect" not in ir1.text
    assert "karyo.intrinsic.unexplored" not in ir1.text
    assert "karyo.intrinsic.clobber_reg.i64" in ir1.text
    assert "!karyo.preview_stubbed" in ir1.text
    assert "karyo.rsp" not in ir1.text
    assert "!karyo.va" in ir1.text

    # 2. zero_clobber_regs=True via PassSpec & pipeline token.
    assert passes.StubOpenSitesForPreview.to_pipeline_token() == "stub_open_sites_for_preview"
    assert (
        passes.StubOpenSitesForPreview(zero_clobber_regs=True).to_pipeline_token()
        == "stub_open_sites_for_preview<zero_clobber_regs=1>"
    )
    ir2 = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir2.run_passes([passes.StubOpenSitesForPreview(zero_clobber_regs=True)])
    ok, err = ir2.verify()
    assert ok, err
    assert "karyo.intrinsic.clobber_reg.i64" not in ir2.text
    assert "karyo.jump_indirect" not in ir2.text
    assert "karyo.intrinsic.unexplored" not in ir2.text
    assert "!karyo.preview_stubbed" in ir2.text


def test_emit_coff_preview_x64_and_x86_non_mutating_and_function_compile_coff(
    tmp_path: Path,
) -> None:
    ir64_text = """
declare void @karyo.jump_indirect(i64, i64, i64)
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)

define i64 @sub_140001000(i64 %x) {
entry:
  %c = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  %t = xor i64 %x, %c
  call void @karyo.jump_indirect(i64 %t, i64 5368713232, i64 5) [ "karyo.rsp"(i64 4096) ]
  unreachable
}
"""
    ir64 = karyo.module_from_ir(ir64_text, arch="x86_64", entry_va=0x140001000)
    orig64 = ir64.text

    with pytest.raises(RuntimeError, match="refusing to compile incomplete IR"):
        ir64.emit_coff()

    out64 = tmp_path / "preview64.obj"
    coff64 = ir64.emit_coff(out64, allow_preview=True)
    assert out64.read_bytes() == coff64
    # Source LiftedIR must remain completely untouched and untainted!
    assert ir64.text == orig64
    assert "!karyo.preview_stubbed" not in ir64.text
    machine64, syms64 = _parse_coff_symbols(coff64)
    assert machine64 == 0x8664
    assert "__karyo_open_site_5_140001010" in syms64

    # x86-32 preview COFF
    ir32_text = """
declare void @karyo.jump_indirect(i32, i32, i64)
declare i32 @karyo.intrinsic.clobber_reg.i32(i32, i64)

define i32 @sub_401000(i32 %x) {
entry:
  %c = call i32 @karyo.intrinsic.clobber_reg.i32(i32 0, i64 1)
  %t = add i32 %x, %c
  call void @karyo.jump_indirect(i32 %t, i32 4198432, i64 9)
  unreachable
}
"""
    ir32 = karyo.module_from_ir(ir32_text, arch="x86", entry_va=0x401000)
    orig32 = ir32.text
    with pytest.raises(RuntimeError, match="refusing to compile incomplete IR"):
        ir32.emit_coff(allow_preview=False)
    coff32 = ir32.emit_coff(allow_preview=True)
    assert ir32.text == orig32
    machine32, syms32 = _parse_coff_symbols(coff32)
    assert machine32 == 0x014C
    assert "___karyo_open_site_9_401020" in syms32

    # Function.compile_coff(out_path, allow_preview=True) vs allow_preview=False
    pe32 = tmp_path / "pe32.exe"
    pe32.write_bytes(
        _build_pe32_three_sections(b"\xC3" + b"\xCC" * 0x2FF, b"\x00" * 0x200, b"\x00" * 0x200)
    )
    proj32 = karyo.create(pe32, tmp_path / "ws32", discover_functions=False)
    proj32.add_function(0x401000, name="sub_401000")
    fn32 = proj32.func(0x401000)
    fn32.replace_ir(ir32)
    with pytest.raises(RuntimeError):
        fn32.compile_coff()
    fn_obj_path = tmp_path / "fn32_preview.obj"
    fn_coff = fn32.compile_coff(fn_obj_path, allow_preview=True)
    assert fn_obj_path.read_bytes() == fn_coff
    m_fn, syms_fn = _parse_coff_symbols(fn_coff)
    assert m_fn == 0x014C
    assert "___karyo_open_site_9_401020" in syms_fn


def test_production_safety_gates_reject_stubbed_ir_patch_and_linked_taint(tmp_path: Path) -> None:
    exe = tmp_path / "pe64_guard.exe"
    exe.write_bytes(build_pe64_three_sections(b"\xC3" + b"\xCC" * 0x1FF, b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws_guard")

    # 1. Stubbed IR MUST be rejected by emit_coff(allow_preview=False) AND proj.patch_binary().
    open_ir = karyo.module_from_ir(
        """
declare void @karyo.jump_indirect(i64, i64, i64)

define i64 @sub_140001000(i64 %x) {
entry:
  call void @karyo.jump_indirect(i64 %x, i64 5368713232, i64 1)
  unreachable
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    assert open_ir.stub_open_sites_for_preview() == 1
    assert "!karyo.preview_stubbed" in open_ir.text

    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        open_ir.emit_coff(allow_preview=False)

    out_exe = tmp_path / "must_not_exist.exe"
    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        proj.patch_binary(out_exe, functions=[open_ir])
    assert not out_exe.exists()

    # 2. Clobber-only zeroed IR MUST ALSO be tainted and rejected by production COFF & patch_binary!
    clob_ir = karyo.module_from_ir(
        """
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)

define i64 @sub_140001000() {
entry:
  %v = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  ret i64 %v
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    assert clob_ir.stub_open_sites_for_preview(zero_clobber_regs=True) == 1
    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        clob_ir.emit_coff()
    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        proj.patch_binary(out_exe, functions=[clob_ir])

    # 3. Linking a preview-stubbed module into a clean module MUST propagate `!karyo.preview_stubbed`!
    clean_ir = karyo.module_from_ir(
        """
declare i64 @helper_preview(i64)

define i64 @sub_140001000(i64 %x) {
entry:
  %r = call i64 @helper_preview(i64 %x)
  ret i64 %r
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    helper_ir = karyo.module_from_ir(
        """
declare void @karyo.jump_indirect(i64, i64, i64)

define i64 @helper_preview(i64 %x) {
entry:
  call void @karyo.jump_indirect(i64 %x, i64 5368717312, i64 2)
  unreachable
}
""",
        arch="x86_64",
        entry_va=0x140002000,
    )
    assert helper_ir.stub_open_sites_for_preview() == 1
    clean_ir.link(helper_ir, internalize=True)
    assert "!karyo.preview_stubbed" in clean_ir.text
    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        clean_ir.emit_coff(allow_preview=False)
    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        proj.patch_binary(out_exe, functions=[clean_ir])
    # Preview COFF still compiles the linked module cleanly!
    linked_preview_coff = clean_ir.emit_coff(allow_preview=True)
    _, syms = _parse_coff_symbols(linked_preview_coff)
    assert "__karyo_open_site_2_140002000" in syms


def test_preview_coff_still_rejects_entry_reg_and_sys_insn_and_handles_void_and_disambig() -> None:
    # 1. EntryReg and X86SysInsn MUST still fail closed even when allow_preview=True!
    entry_reg_ir = karyo.module_from_ir(
        """
declare i64 @karyo.intrinsic.entry_reg(i32)

define i64 @sub_140001000() {
entry:
  %r = call i64 @karyo.intrinsic.entry_reg(i32 0)
  ret i64 %r
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    with pytest.raises(RuntimeError, match="karyo.intrinsic.entry_reg"):
        entry_reg_ir.emit_coff(allow_preview=True)

    sys_insn_ir = karyo.module_from_ir(
        """
declare i64 @karyo.x86.sys_insn(i64)

define i64 @sub_140001000() {
entry:
  %r = call i64 @karyo.x86.sys_insn(i64 5368713216)
  ret i64 %r
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    with pytest.raises(RuntimeError, match="karyo.x86.sys_insn"):
        sys_insn_ir.emit_coff(allow_preview=True)

    # 2. Void function + duplicate (sid, va) with differing target/return types + live trailing insts.
    complex_ir = karyo.module_from_ir(
        """
declare void @karyo.jump_indirect(i64, i64, i64)

define void @void_raw_fn(ptr %state, i64 %tgt, i1 %c) "karyo.raw_state_abi" {
entry:
  br i1 %c, label %b1, label %b2

b1:
  call void @karyo.jump_indirect(i64 %tgt, i64 5368713232, i64 10)
  %trail = add i64 %tgt, 7
  store i64 %trail, ptr %state
  br label %after

b2:
  call void @karyo.jump_indirect(i64 %tgt, i64 %tgt, i64 10)
  unreachable

after:
  %p = phi i64 [ %trail, %b1 ]
  store i64 %p, ptr %state
  ret void
}

define i64 @ret_i64_fn(i64 %tgt) {
entry:
  call void @karyo.jump_indirect(i64 %tgt, i64 5368713232, i64 10)
  unreachable
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    coff = complex_ir.emit_coff(allow_preview=True)
    machine, syms = _parse_coff_symbols(coff)
    assert machine == 0x8664
    assert "__karyo_open_site_10_140001010" in syms
    assert "__karyo_open_site_10_140001010_2" in syms
    assert "__karyo_open_site_10_dyn" in syms

    # Also verify direct pass call produces valid LLVM IR.
    assert complex_ir.stub_open_sites_for_preview() == 3
    ok, err = complex_ir.verify()
    assert ok, err
    assert "declare dso_local void @__karyo_open_site_10_140001010(i64)" in complex_ir.text
    assert "declare dso_local i64 @__karyo_open_site_10_140001010_2(i64)" in complex_ir.text
    assert "declare dso_local void @__karyo_open_site_10_dyn(i64)" in complex_ir.text


def test_adversarial_taint_preservation_apply_pass_verify_by_emulation_and_ce(
    tmp_path: Path,
) -> None:
    # 1. `ir.apply_pass` dropping `!karyo.preview_stubbed` text MUST NOT launder away taint!
    ir = karyo.module_from_ir(
        """
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)

define i64 @sub_140001000(i64 %x) {
entry:
  %c = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  %r = add i64 %x, %c
  ret i64 %r
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    assert ir.stub_open_sites_for_preview(zero_clobber_regs=True) == 1
    assert "!karyo.preview_stubbed" in ir.text

    def strip_preview_md(txt: str) -> str:
        return "\n".join(
            ln for ln in txt.splitlines() if "karyo.preview_stubbed" not in ln and "preview_only" not in ln
        )

    ir.apply_pass(strip_preview_md)
    assert "!karyo.preview_stubbed" in ir.text
    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        ir.emit_coff(allow_preview=False)

    # 2. `fn.verify_by_emulation` MUST reject preview-stubbed IR (both direct candidate and workspace-saved).
    exe = tmp_path / "pe64_emu_guard.exe"
    exe.write_bytes(build_pe64_three_sections(b"\x48\x89\xC8\xC3" + b"\xCC" * 0x1FC, b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "ws_emu_guard", discover_functions=False)
    proj.add_function(0x140001000, name="sub_140001000")
    fn = proj.func(0x140001000)
    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        fn.verify_by_emulation(candidate=ir)
    fn.replace_ir(ir)
    with pytest.raises(RuntimeError, match="preview-stubbed IR"):
        fn.verify_by_emulation()

    # 3. Metadata-stripped `__karyo_open_site_*` / `__karyo_unexplored_*` references rejected in production COFF.
    stripped = karyo.module_from_ir(
        """
declare dso_local i64 @__karyo_open_site_1_1000(i64)
define i64 @sub_140001000(i64 %x) {
  %r = call i64 @__karyo_open_site_1_1000(i64 %x)
  ret i64 %r
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    with pytest.raises(RuntimeError, match="preview stub"):
        stripped.emit_coff(allow_preview=False)
    assert stripped.emit_coff(allow_preview=True)

    # 4. ConstantExpr-wrapped forbidden intrinsic fails closed in both production and preview COFF.
    ce_ir = karyo.module_from_ir(
        """
declare i64 @karyo.intrinsic.entry_reg(i32)
define i64 @sub_140001000() {
  %r = call addrspace(1) i64 addrspacecast (ptr @karyo.intrinsic.entry_reg to ptr addrspace(1))(i32 0)
  ret i64 %r
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    with pytest.raises(RuntimeError, match="karyo.intrinsic.entry_reg"):
        ce_ir.emit_coff(allow_preview=False)
    with pytest.raises(RuntimeError, match="karyo.intrinsic.entry_reg"):
        ce_ir.emit_coff(allow_preview=True)

