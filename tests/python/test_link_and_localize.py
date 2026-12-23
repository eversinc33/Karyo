"""Tests for `LiftedIR.link(...)` and metadata-free / multi-alloca `localize_stack_frame`."""

import pytest

import karyo


def test_lifted_ir_link_and_cross_handler_stack_forwarding():
    entry_ir_text = """\
declare i64 @sub_140002000(i64)
declare i64 @sub_140003000(i64)

define i64 @entry_point() "karyo.entry_func" {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  store i64 42, ptr %slot, align 8
  %base = ptrtoint ptr %karyo_cstack to i64
  %r = call i64 @sub_140002000(i64 %base)
  ret i64 %r
}

!karyo.local_frame = !{!0}
!karyo.extern_syms = !{!1, !2}
!0 = !{i64 5368709120, i64 5368713216, i64 5368709120, i64 5368713216, !"karyo_cstack"}
!1 = !{!"sub_140002000", i64 5368717312}
!2 = !{!"sub_140003000", i64 5368721408}
"""
    handler_ir_text = """\
define i64 @sub_140002000(i64 %ctx) "karyo.entry_func" {
entry:
  %p_addr = add i64 %ctx, 16
  %p = inttoptr i64 %p_addr to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %p, align 8
  %res = add i64 %v, 1
  ret i64 %res
}
"""
    entry_ir = karyo.module_from_ir(entry_ir_text, arch="x86_64", entry_va=0x140001000)
    handler_ir = karyo.module_from_ir(handler_ir_text, arch="x86_64", entry_va=0x140002000)

    ret = entry_ir.link(handler_ir, internalize=True, always_inline=True)
    assert ret is entry_ir
    ok, err = entry_ir.verify()
    assert ok, err
    assert "define internal i64 @sub_140002000" in entry_ir.text
    assert "alwaysinline" in entry_ir.text
    assert "sub_140002000" not in entry_ir.extern_symbols
    assert entry_ir.extern_symbols == {"sub_140003000": 5368721408}

    entry_ir.run_passes(
        "always-inline,localize_stack_frame,forward_alloca_loads,function(sroa,instcombine<max-iterations=4>,dce)"
    )
    ok, err = entry_ir.verify()
    assert ok, err
    assert "addrspace(1)" not in entry_ir.text
    assert "ret i64 43" in entry_ir.text


def test_lifted_ir_link_errors_preserve_original_module():
    base_ir_text = """\
declare i64 @helper(i64)

define i64 @entry_point(i64 %x) {
entry:
  %r = call i64 @helper(i64 %x)
  ret i64 %r
}
"""
    dst = karyo.module_from_ir(base_ir_text, arch="x86_64", entry_va=0x140001000)
    orig_text = dst.text

    # Arch mismatch
    x86_ir = karyo.module_from_ir(
        "define i32 @other(i32 %a) { ret i32 %a }", arch="x86", entry_va=0x401000
    )
    with pytest.raises(RuntimeError, match="architecture mismatch"):
        dst.link(x86_ir)
    assert dst.text == orig_text

    # Duplicate definition & self-link
    dup_ir = karyo.module_from_ir(
        "define i64 @entry_point(i64 %y) { ret i64 %y }", arch="x86_64", entry_va=0x140001000
    )
    with pytest.raises(RuntimeError, match="duplicate function"):
        dst.link(dup_ir)
    assert dst.text == orig_text

    with pytest.raises(RuntimeError, match="duplicate function"):
        dst.link(dst)
    assert dst.text == orig_text

    # Signature mismatch
    bad_sig_ir = karyo.module_from_ir(
        "define i32 @helper(i64 %a, i64 %b) { ret i32 0 }", arch="x86_64", entry_va=0x140002000
    )
    with pytest.raises(RuntimeError, match="signature mismatch"):
        dst.link(bad_sig_ir)
    assert dst.text == orig_text

    # Type check
    with pytest.raises(TypeError):
        dst.link("not_an_ir")  # type: ignore[arg-type]
    assert dst.text == orig_text


def test_localize_stack_frame_metadata_free_python():
    ir_text = """\
define i64 @no_meta_handler(ptr addrspace(1) %ext) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %in_a = add i64 %base, 64
  %in_p = inttoptr i64 %in_a to ptr addrspace(1)
  store i64 99, ptr addrspace(1) %in_p, align 8
  %v_in = load i64, ptr addrspace(1) %in_p, align 8
  %oob_a = add i64 %base, 8192
  %oob_p = inttoptr i64 %oob_a to ptr addrspace(1)
  %v_oob = load i64, ptr addrspace(1) %oob_p, align 8
  %v_ext = load i64, ptr addrspace(1) %ext, align 8
  %s1 = add i64 %v_in, %v_oob
  %s2 = add i64 %s1, %v_ext
  ret i64 %s2
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    changed = ir.localize_stack_frame()
    assert changed >= 2
    ok, err = ir.verify()
    assert ok, err
    assert "store i64 99, ptr addrspace(1)" not in ir.text
    assert "load i64, ptr addrspace(1) %in_p" not in ir.text
    assert "load i64, ptr addrspace(1) %oob_p" in ir.text
    assert "load i64, ptr addrspace(1) %ext" in ir.text
