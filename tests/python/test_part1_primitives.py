"""Tests for trust_const overlay/LUT folding, LiftedIR.clone(), handle isolation, and rollback."""

from __future__ import annotations

import struct

import pytest

import karyo
from karyo import LiftedIR, OverlayMap, passes

_WIN64_HEADER = """\
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"
"""

_WIN32_HEADER = """\
target datalayout = "e-m:x-p:32:32-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:32-n8:16:32-a:0:32-S32"
target triple = "i386-pc-windows-msvc"
"""


def test_overlay_fold_and_fold_luts_trust_const():
    ov = OverlayMap()
    const_va = 0x140005000
    ov.add_const(const_va, struct.pack("<Q", 0xDEADBEEFCAFEBABE), label="const_qword")
    lut_va = 0x140006000
    ov.add_const(lut_va, bytes(i ^ 0xA5 for i in range(16)), label="xor_lut")

    ir_ov_text = (
        _WIN64_HEADER
        + f"""
declare void @ext_unknown(i64)

define i64 @test_ov(ptr addrspace(1) %dyn, i64 %x) {{
entry:
  store i64 %x, ptr addrspace(1) %dyn, align 8
  call void @ext_unknown(i64 %x)
  %p = inttoptr i64 {const_va} to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %p, align 8
  ret i64 %v
}}
"""
    )

    ir1 = LiftedIR.from_ir(ir_ov_text, arch="x86_64")
    assert ir1.fold_overlay(ov) == 0
    assert ir1.fold_overlay(ov, trust_const=True) == 1
    expected_s64 = str(struct.unpack("<q", struct.pack("<Q", 0xDEADBEEFCAFEBABE))[0])
    assert expected_s64 in ir1.text

    ir2 = LiftedIR.from_ir(ir_ov_text, arch="x86_64")
    ir2.run_passes([passes.OverlayFold], overlay=ov)
    assert "load i64, ptr addrspace(1)" in ir2.text
    ir2.run_passes([passes.OverlayFold(trust_const=True)], overlay=ov)
    assert "load i64, ptr addrspace(1)" not in ir2.text
    assert expected_s64 in ir2.text

    ir_lut_text = (
        _WIN64_HEADER
        + f"""
declare void @ext_unknown(i64)

define i8 @test_lut(ptr addrspace(1) %dyn, i64 %x) {{
entry:
  store i64 %x, ptr addrspace(1) %dyn, align 8
  call void @ext_unknown(i64 %x)
  %idx = and i64 %x, 15
  %addr = add i64 %idx, {lut_va}
  %p = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
}}
"""
    )

    ir3 = LiftedIR.from_ir(ir_lut_text, arch="x86_64")
    assert ir3.fold_luts(ov) == 0
    assert ir3.fold_luts(ov, trust_const=True) > 0
    assert "load i8, ptr addrspace(1)" not in ir3.text

    ir4 = LiftedIR.from_ir(ir_lut_text, arch="x86_64")
    ir4.run_passes([passes.FoldLuts], overlay=ov)
    assert "load i8, ptr addrspace(1)" in ir4.text
    ir4.run_passes([passes.FoldLuts(trust_const=True)], overlay=ov)
    assert "load i8, ptr addrspace(1)" not in ir4.text

    # Overlapping static-VA atomicrmw/memset must still block trust_const=True.
    ir_static_block = LiftedIR.from_ir(
        _WIN64_HEADER
        + f"""
declare void @llvm.memset.p1.i64(ptr addrspace(1) nocapture writeonly, i8, i64, i1 immarg)

define i64 @test_static_block() {{
entry:
  %wp = inttoptr i64 {const_va} to ptr addrspace(1)
  call void @llvm.memset.p1.i64(ptr addrspace(1) %wp, i8 0, i64 8, i1 false)
  %v = load i64, ptr addrspace(1) %wp, align 8
  ret i64 %v
}}
""",
        arch="x86_64",
    )
    assert ir_static_block.fold_overlay(ov, trust_const=True) == 0

    with pytest.raises(RuntimeError):
        ir4.run_passes("overlay_fold<trust_const=2>", overlay=ov)
    with pytest.raises(RuntimeError):
        ir4.run_passes("fold_luts<trust_const=yes>", overlay=ov)


def test_lifted_ir_clone_replace_ir_isolation_and_x86_rollback(tmp_path):
    # Simple x86 function: mov eax, 7; ret
    code = bytes([0xB8, 0x07, 0x00, 0x00, 0x00, 0xC3])
    proj = karyo.from_raw_code("x86", 0x00400000, 0x00401000, code, str(tmp_path / "ws_x86"))
    fn = proj.func(0x00401000)

    with proj.experiment("clone_test") as exp:
        ir = fn.lift()
        orig_text = ir.text
        orig_bounds = ir.image_bounds

        # 1. clone() returns a workspace-detached copy in an independent LLVMContext.
        cloned = ir.clone()
        assert cloned._project is None
        assert cloned._va == 0
        assert cloned.metrics == ir.metrics
        assert "ModuleID = 'karyo_sub_401000'" in cloned.text
        assert cloned.image_bounds == orig_bounds

        cloned.apply_pass(lambda txt: txt.replace("ret i32 7", "ret i32 99") if "ret i32 7" in txt else txt)
        assert ir.text == orig_text
        loaded_before = fn.load_ir()
        assert loaded_before is not None
        assert loaded_before.metrics == ir.metrics
        assert "ret i32 99" not in loaded_before.text

        # 2. replace_ir(cloned) clones the handle so later IN-PLACE mutations to `cloned` do not alias `bound`.
        cloned_with_dead = LiftedIR.from_ir(
            _WIN32_HEADER
            + """
define i32 @sub_401000(i32 %x) {
entry:
  %dead = add i32 %x, 1
  %live = add i32 %x, 99
  ret i32 %live
}
""",
            arch="x86",
            entry_va=0x00401000,
        )
        bound = fn.replace_ir(cloned_with_dead)
        bound_text = bound.text
        assert "%dead = add i32" in bound_text
        # Mutate `cloned_with_dead` in-place (same C++ LiftedModule instance).
        cloned_with_dead.run_passes([passes.DCE])
        assert "%dead = add i32" not in cloned_with_dead.text
        # `bound` and workspace must NOT be mutated by in-place edits on `cloned_with_dead`.
        assert bound.text == bound_text
        assert "%dead = add i32" in bound.text
        reloaded = fn.load_ir()
        assert reloaded is not None
        assert "%dead = add i32" in reloaded.text
        assert "%live = add i32" in reloaded.text

        # 2b. optimize_if_smaller rollback on a detached clone from a lifted x86 function preserves image_bounds.
        cloned_for_rb = ir.clone()
        kept_rb, _ = cloned_for_rb.optimize_if_smaller([passes.DCE])
        assert kept_rb is False
        assert cloned_for_rb.image_bounds == orig_bounds

        exp.commit("verified clone isolation")

    # 3. optimize_if_smaller rollback on a detached x86 clone preserves x86 arch (32-bit masking + COFF machine)!
    x86_va = 0x00405000
    ov_x86 = OverlayMap()
    ov_x86.add_const(x86_va, struct.pack("<I", 0x13572468), label="x86_const")

    ir_x86 = LiftedIR.from_ir(
        _WIN32_HEADER
        + f"""
define i32 @x86_rollback_fn() {{
entry:
  %p = inttoptr i64 {0x1_0000_0000 + x86_va} to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}}
""",
        arch="x86",
        entry_va=0x00401234,
    )
    cloned_x86 = ir_x86.clone()
    kept, _ = cloned_x86.optimize_if_smaller([passes.DCE])
    assert kept is False

    # If rollback had flipped arch_ to x86_64, 0x1_00405000 would NOT mask to 0x00405000!
    assert cloned_x86.fold_overlay(ov_x86) == 1
    assert str(0x13572468) in cloned_x86.text
    coff = cloned_x86.emit_coff()
    machine = struct.unpack_from("<H", coff, 0)[0]
    assert machine == 0x014C  # IMAGE_FILE_MACHINE_I386

    # 4. optimize_if_smaller rolls back handle and invalidates cached graph when a later pass raises.
    ir_exc = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @exc_rollback(i64 %x) {
entry:
  %dead = add i64 %x, 1
  %live = add i64 %x, 2
  ret i64 %live
}
""",
        arch="x86_64",
    )
    g_before = ir_exc.graph()
    assert any(ins.name == "%dead" for ins in g_before.instructions())
    with pytest.raises((ValueError, RuntimeError)):
        ir_exc.optimize_if_smaller([passes.DCE, passes.CustomPass(lambda _s: "NOT VALID IR")])
    assert "%dead = add i64" in ir_exc.text
    g_after = ir_exc.graph()
    assert g_after.ir_version > g_before.ir_version
    assert any(ins.name == "%dead" for ins in g_after.instructions())
