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


def test_emit_coff_embed_const_overlay_positive_and_negative(tmp_path: Path) -> None:
    """`emit_coff(..., embed_const_overlay=ov)` materializes referenced read-only `Constant`
    overlay slices as private constant globals while failing closed on `Mutable`/`Volatile`
    regions, direct writes, negative GEP offsets, and call targets."""
    ov = karyo.OverlayMap()
    table_bytes = bytes([0x10 + i for i in range(16)])
    str_bytes = b"KARYO_CONST_STR\x00"
    ov.add_const(0x140002000, table_bytes, label="const_tbl")
    ov.add_const(0x140002040, str_bytes, label="const_str")
    ov.add_mutable(0x140003000, b"\xAA\xBB\xCC\xDD" * 4, label="mut_data")
    ov.add_volatile(0x140003040, b"\x11\x22\x33\x44" * 4, label="vol_data")
    # Adjacent Constant [0x140003080, +16) followed immediately by Mutable [+16, +32)
    ov.add_const(0x140003080, b"\x55" * 16, label="short_const")
    ov.add_mutable(0x140003090, b"\x66" * 16, label="adj_mut")

    # 1. Positive: bounded dynamic table load + string pointer passed to external call.
    pos_ir = karyo.module_from_ir(
        """
declare i64 @puts_ext(i64)

define i64 @sub_140001000(i8 %idx) {
entry:
  %z = zext i8 %idx to i64
  %m = and i64 %z, 15
  %taddr = add i64 5368717312, %m
  %tptr = inttoptr i64 %taddr to ptr addrspace(1)
  %b = load i8, ptr addrspace(1) %tptr, align 1
  %zb = zext i8 %b to i64
  %c = call i64 @puts_ext(i64 5368717376)
  %r = add i64 %zb, %c
  ret i64 %r
}

!karyo.image_bounds = !{!0}
!karyo.reloc_vas = !{!1}
!0 = !{i64 5368709120, i64 5368725504}
!1 = !{i64 5368717376}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )

    # Without `embed_const_overlay`: both VAs remain external symbols.
    _, syms_default = _parse_coff_symbols(pos_ir.emit_coff())
    assert "__karyo_va_140002000" in syms_default
    assert "__karyo_va_140002040" in syms_default

    # With `embed_const_overlay=ov`: both Constant VAs are embedded as private data (zero external VA syms).
    coff_embed = pos_ir.emit_coff(embed_const_overlay=ov)
    _, syms_embed = _parse_coff_symbols(coff_embed)
    assert "__karyo_va_140002000" not in syms_embed, syms_embed
    assert "__karyo_va_140002040" not in syms_embed, syms_embed
    assert table_bytes in coff_embed
    assert str_bytes in coff_embed

    # Function.compile_coff(..., embed_const_overlay=ov) forwards identically.
    exe = tmp_path / "embed_pe64.exe"
    exe.write_bytes(build_pe64_three_sections(b"\xC3" + b"\xCC" * 0x1FF, b"\x00" * 0x200))
    proj = karyo.create(exe, tmp_path / "embed_ws", discover_functions=False)
    proj.add_function(0x140001000, name="sub_140001000")
    fn = proj.func(0x140001000)
    fn.replace_ir(pos_ir)
    out_obj = tmp_path / "embedded.obj"
    fn_coff = fn.compile_coff(out_obj, embed_const_overlay=ov)
    assert out_obj.read_bytes() == fn_coff
    assert str_bytes in fn_coff

    # 2. Negative: Mutable, Volatile, directly written Constant, and negative-offset VAs stay external.
    neg_ir = karyo.module_from_ir(
        """
define i64 @sub_140001000(i64 %x) {
entry:
  %pmut = inttoptr i64 5368721408 to ptr addrspace(1)
  %vmut = load i64, ptr addrspace(1) %pmut, align 1
  %pvol = inttoptr i64 5368721472 to ptr addrspace(1)
  %vvol = load i64, ptr addrspace(1) %pvol, align 1
  %pw = inttoptr i64 5368717312 to ptr addrspace(1)
  store i64 %x, ptr addrspace(1) %pw, align 1
  %pneg_a = sub i64 5368717376, %x
  %pneg = inttoptr i64 %pneg_a to ptr addrspace(1)
  %vneg = load i8, ptr addrspace(1) %pneg, align 1
  %zn = zext i8 %vneg to i64
  %s1 = add i64 %vmut, %vvol
  %s2 = add i64 %s1, %zn
  ret i64 %s2
}

!karyo.image_bounds = !{!0}
!0 = !{i64 5368709120, i64 5368725504}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    coff_neg = neg_ir.emit_coff(embed_const_overlay=ov)
    _, syms_neg = _parse_coff_symbols(coff_neg)
    assert "__karyo_va_140003000" in syms_neg, syms_neg
    assert "__karyo_va_140003040" in syms_neg, syms_neg
    assert "__karyo_va_140002000" in syms_neg, syms_neg
    assert "__karyo_va_140002040" in syms_neg, syms_neg

    # 3. Adversarial negatives: pointer-bump loop, wide dynamic load spilling past Constant into Mutable,
    #    and `icmp` address identity check MUST all fail closed (stay external `@__karyo_va_*`).
    adv_ir = karyo.module_from_ir(
        """
define i64 @sub_140001000(i64 %idx, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = phi ptr addrspace(1) [ inttoptr (i64 5368717312 to ptr addrspace(1)), %entry ], [ %pn, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc2, %loop ]
  %b = load i8, ptr addrspace(1) %p, align 1
  %zb = zext i8 %b to i64
  %acc2 = add i64 %acc, %zb
  %pn = getelementptr i8, ptr addrspace(1) %p, i64 1
  %inc = add i64 %i, 1
  %c = icmp ult i64 %inc, %n
  br i1 %c, label %loop, label %done
done:
  %m = and i64 %idx, 24
  %spill_a = add i64 5368721536, %m
  %spill_p = inttoptr i64 %spill_a to ptr addrspace(1)
  %spill_v = load i64, ptr addrspace(1) %spill_p, align 1
  %res = add i64 %acc2, %spill_v
  ret i64 %res
}

!karyo.image_bounds = !{!0}
!0 = !{i64 5368709120, i64 5368725504}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    _, syms_adv = _parse_coff_symbols(adv_ir.emit_coff(embed_const_overlay=ov))
    assert "__karyo_va_140002000" in syms_adv, syms_adv
    assert "__karyo_va_140003080" in syms_adv, syms_adv

    # 4. Call argument escaping past end of Constant slice (offset 20 on 16-byte Constant region) must fail closed.
    adv_oob_call = karyo.module_from_ir(
        """
declare i64 @puts_ptr(ptr)
define i64 @sub_140001000() {
entry:
  %p = inttoptr i64 5368721536 to ptr
  %g = getelementptr i8, ptr %p, i64 20
  %r = call i64 @puts_ptr(ptr %g)
  ret i64 %r
}

!karyo.image_bounds = !{!0}
!karyo.reloc_vas = !{!1}
!0 = !{i64 5368709120, i64 5368725504}
!1 = !{i64 5368721536}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    _, syms_oob = _parse_coff_symbols(adv_oob_call.emit_coff(embed_const_overlay=ov))
    assert "__karyo_va_140003080" in syms_oob, syms_oob

    # 5. Select/PHI of Constant VAs passed to external calls embed cleanly both WITH and WITHOUT `!karyo.reloc_vas`.
    for with_reloc in (True, False):
        reloc_md = "!karyo.reloc_vas = !{!1}\n!1 = !{i64 5368717312, i64 5368717376}\n" if with_reloc else ""
        sel_call_ir = karyo.module_from_ir(
            f"""
declare i64 @WriteFile(i64, i64, i64, i64, i64)
define i64 @sub_140001000(i1 %cond) {{
entry:
  %s = select i1 %cond, i64 5368717312, i64 5368717376
  %r1 = call i64 @WriteFile(i64 1, i64 5368717312, i64 11, i64 0, i64 0)
  %r2 = call i64 @WriteFile(i64 1, i64 %s, i64 8, i64 0, i64 0)
  %sum = add i64 %r1, %r2
  ret i64 %sum
}}

!karyo.image_bounds = !{{!0}}
{reloc_md}!0 = !{{i64 5368709120, i64 5368725504}}
""",
            arch="x86_64",
            entry_va=0x140001000,
        )
        coff_sel = sel_call_ir.emit_coff(embed_const_overlay=ov)
        _, syms_sel = _parse_coff_symbols(coff_sel)
        assert "__karyo_va_140002000" not in syms_sel, (with_reloc, syms_sel)
        assert "__karyo_va_140002040" not in syms_sel, (with_reloc, syms_sel)
        assert table_bytes in coff_sel, with_reloc
        assert str_bytes in coff_sel, with_reloc

    # 6. Adversarial B1/B2/B3 negatives:
    #    - Dead PHINode cycle with 0 CallBase users must NOT embed or leak `__karyo_va_*`.
    #    - Non-reloc call arg sharing a VA rejected by a StoreInst rolls back cleanly (no new leak).
    #    - Defined internal callee arg must NOT embed.
    #    - Select feeding both a CallBase arg and an ICmp must NOT embed.
    adv_embed_ir = karyo.module_from_ir(
        """
declare i64 @WriteFile(i64, i64, i64, i64, i64)

define i64 @internal_callee(i64 %x) {
entry:
  ret i64 %x
}

define i64 @sub_140001000(i1 %c) {
entry:
  br label %dead_loop
dead_loop:
  %dp = phi i64 [ 5368717312, %entry ], [ %dp, %dead_loop ]
  br i1 %c, label %dead_loop, label %next
next:
  %s = select i1 %c, i64 5368717376, i64 5368717312
  %cmp = icmp eq i64 %s, 5368717376
  %w1 = call i64 @WriteFile(i64 1, i64 %s, i64 4, i64 0, i64 0)
  %ic = call i64 @internal_callee(i64 5368717376)
  %pw = inttoptr i64 5368717312 to ptr addrspace(1)
  store i8 1, ptr addrspace(1) %pw, align 1
  %w2 = call i64 @WriteFile(i64 1, i64 5368717312, i64 4, i64 0, i64 0)
  %z = zext i1 %cmp to i64
  %r1 = add i64 %w1, %ic
  %r2 = add i64 %r1, %w2
  %r3 = add i64 %r2, %z
  ret i64 %r3
}

!karyo.image_bounds = !{!0}
!0 = !{i64 5368709120, i64 5368725504}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    coff_adv_embed = adv_embed_ir.emit_coff(embed_const_overlay=ov)
    _, syms_adv_embed = _parse_coff_symbols(coff_adv_embed)
    assert str_bytes not in coff_adv_embed
    assert "__karyo_va_140002040" not in syms_adv_embed, syms_adv_embed
    # `0x140002000` is directly written via `store`, so it stays external (`__karyo_va_140002000`), not embedded.
    assert table_bytes not in coff_adv_embed






