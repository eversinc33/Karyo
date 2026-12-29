"""Tests for algebraic/MBA/PHI/finite-domain upgrades (odd-mul IVs, sign-bit range checks, i128 packing, select-linear, widened closed PHIs, and select condition bindings)."""

from __future__ import annotations

from karyo import LiftedIR, passes

_WIN64_HEADER = """\
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"
"""


def test_odd_mul_loop_iv_unencoding_and_invoke_guard():
    ir_text = (
        _WIN64_HEADER
        + """
define i64 @odd_mul_loop(i64 %n) {
entry:
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %u = mul i64 %iv, 3
  %next = add i64 %iv, -6148914691236517205
  %done = icmp eq i64 %u, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %u
}
"""
    )
    ir = LiftedIR.from_ir(ir_text, arch="x86_64")
    assert ir.simplify_mba() >= 1
    ok, err = ir.verify()
    assert ok, err
    assert "mul i64" not in ir.text
    assert "add i64 %iv.unenc, 1" in ir.text
    assert ir.simplify_mba() == 0

    ir_invoke = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
declare i32 @__gxx_personality_v0(...)
declare i64 @ext_fn()

define i64 @invoke_guard(i64 %n) personality ptr @__gxx_personality_v0 {
entry:
  %init = invoke i64 @ext_fn() to label %loop unwind label %lpad
loop:
  %iv = phi i64 [ %init, %entry ], [ %next, %loop ]
  %u = mul i64 %iv, 3
  %next = add i64 %iv, -6148914691236517205
  %done = icmp eq i64 %u, %n
  br i1 %done, label %exit, label %loop
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  ret i64 0
exit:
  ret i64 %u
}
""",
        arch="x86_64",
    )
    assert ir_invoke.simplify_mba() == 0
    ok, err = ir_invoke.verify()
    assert ok, err


def test_signbit_range_check_and_i128_pack_collapse():
    ir_text = (
        _WIN64_HEADER
        + """
define i1 @range_i64(i64 %a, i64 %b) {
entry:
  %ab = sub i64 %a, %b
  %t1 = add i64 %ab, -9223372036854775803
  %ba = sub i64 %b, %a
  %t2 = add i64 %ba, -9223372036854775803
  %m = and i64 %t1, %t2
  %r = icmp slt i64 %m, 0
  ret i1 %r
}

define i1 @range_i8_boundary_no_fold(i8 %x) {
entry:
  %t1 = sub i8 100, %x
  %t2 = add i8 %x, 28
  %m = and i8 %t1, %t2
  %r = icmp slt i8 %m, 0
  ret i1 %r
}

define i128 @pack_i128(i64 %x) {
entry:
  %hi = lshr i64 %x, 32
  %hi128 = zext i64 %hi to i128
  %hi_sh = shl i128 %hi128, 96
  %x96 = zext i64 %x to i96
  %lo96 = shl i96 %x96, 64
  %lo128 = zext i96 %lo96 to i128
  %out = or disjoint i128 %hi_sh, %lo128
  ret i128 %out
}

define i64 @pack_i64_16_16_off32(i32 %x) {
entry:
  %hi = lshr i32 %x, 16
  %hi64 = zext i32 %hi to i64
  %hi_sh = shl i64 %hi64, 48
  %lo = and i32 %x, 65535
  %lo64 = zext i32 %lo to i64
  %lo_sh = shl i64 %lo64, 32
  %out = or i64 %hi_sh, %lo_sh
  ret i64 %out
}

define i32 @pack_i32_8_8_off8(i16 %x) {
entry:
  %hi = lshr i16 %x, 8
  %hi32 = zext i16 %hi to i32
  %hi_sh = shl i32 %hi32, 16
  %lo = trunc i16 %x to i8
  %lo32 = zext i8 %lo to i32
  %lo_sh = shl i32 %lo32, 8
  %out = or i32 %hi_sh, %lo_sh
  ret i32 %out
}

define i32 @pack_i32_undef_multi_use_neg(i32 %x) {
entry:
  %hi = lshr i32 %x, 16
  %hi_sh = shl i32 %hi, 16
  %lo = and i32 %x, 65535
  %res = or i32 %hi_sh, %lo
  %sr = lshr i32 %res, 1
  %z = xor i32 %res, %sr
  ret i32 %z
}
"""
    )
    ir = LiftedIR.from_ir(ir_text, arch="x86_64")
    assert ir.simplify_mba() == 4
    ok, err = ir.verify()
    assert ok, err
    assert "icmp ult i64" in ir.text
    assert ", 11" in ir.text
    assert "icmp slt i8 %m, 0" in ir.text
    assert "shl nuw i128" in ir.text
    assert "shl nuw i64" in ir.text
    assert "shl nuw i32" in ir.text
    assert "xor i32 %res, %sr" in ir.text


def test_select_linear_multi_use_cond_match_and_guards():
    ir_pos = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @sel_pos(i1 noundef %c, i64 noundef %base, i64 noundef %a, i64 noundef %b) {
entry:
  %s1 = select i1 %c, i64 10, i64 20
  %s2 = select i1 %c, i64 30, i64 40
  %t = add i64 %base, %s1
  %r1 = add i64 %t, %s2

  %b01 = and i64 %a, 1
  %tr = trunc i64 %b01 to i1
  %eq0 = icmp eq i64 %b01, 0
  %sb0 = select i1 %tr, i64 50, i64 60
  %sb1 = select i1 %eq0, i64 1, i64 2
  %r2 = add i64 %sb0, %sb1

  %ic0 = icmp eq i64 %a, %b
  %ic1 = icmp ne i64 %a, %b
  %si0 = select i1 %ic0, i64 7, i64 9
  %si1 = select i1 %ic1, i64 1, i64 2
  %r3 = add i64 %si0, %si1

  %h1 = lshr i64 %r1, 1
  %o1 = xor i64 %h1, %t
  %h2 = lshr i64 %r2, 2
  %o2 = xor i64 %o1, %h2
  %h3 = lshr i64 %r3, 3
  %o3 = xor i64 %o2, %h3
  ret i64 %o3
}
""",
        arch="x86_64",
    )
    assert ir_pos.simplify_mba() >= 3
    ok, err = ir_pos.verify()
    assert ok, err
    assert "select i1 %c, i64 40, i64 60" in ir_pos.text
    assert "select i1 %tr, i64 52, i64 61" in ir_pos.text
    assert "select i1 %ic0, i64 9, i64 10" in ir_pos.text

    ir_neg = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @sel_neg_trunc_nuw(i64 noundef %y) {
entry:
  %c0 = trunc nuw i64 %y to i1
  %c1 = icmp eq i64 %y, 0
  %s0 = select i1 %c0, i64 10, i64 20
  %s1 = select i1 %c1, i64 1, i64 2
  %r = add i64 %s0, %s1
  ret i64 %r
}

define i64 @sel_neg_undef_cond_poison_arm(i1 %c, i64 %p) {
entry:
  %s0 = select i1 %c, i64 %p, i64 0
  %s1 = select i1 %c, i64 0, i64 %p
  %r = add i64 %s0, %s1
  ret i64 %r
}
""",
        arch="x86_64",
    )
    assert ir_neg.simplify_mba() == 0
    ok, err = ir_neg.verify()
    assert ok, err


def test_cleanup_split_phis_widened_types():
    ir = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define ptr @closed_ptr_and_i8(ptr %root, i8 %broot, i1 %c, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %pp = phi ptr [ %root, %entry ], [ %psel, %loop ]
  %bp = phi i8 [ %broot, %entry ], [ %bsel, %loop ]
  %psel = select i1 %c, ptr %pp, ptr %root
  %bsel = select i1 %c, i8 %bp, i8 %broot
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  %z = zext i8 %bp to i64
  %out = getelementptr i8, ptr %pp, i64 %z
  ret ptr %out
}
""",
        arch="x86_64",
    )
    ir.run_passes([passes.CleanupSplitPhis])
    ok, err = ir.verify()
    assert ok, err
    assert "%pp = phi" not in ir.text
    assert "%bp = phi" not in ir.text
    assert "getelementptr i8, ptr %root" in ir.text


def test_finite_domain_select_bindings_via_prune_covered_switches():
    ir_cov = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @sw_select_bound(i64 noundef %x) {
entry:
  %c = icmp eq i64 %x, 5
  %x10 = add i64 %x, 10
  %tgt = select i1 %c, i64 %x10, i64 99
  switch i64 %tgt, label %def [
    i64 15, label %b15
    i64 99, label %b99
  ]
b15:
  ret i64 1
b99:
  ret i64 2
def:
  ret i64 3
}
""",
        arch="x86_64",
    )
    assert ir_cov.prune_covered_switches() == 1
    ok, err = ir_cov.verify()
    assert ok, err
    assert "label %def" not in ir_cov.text

    # Non-`noundef` arg (may be `undef`) and `freeze` on condition must NOT prove switch coverage.
    ir_guards = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @sw_select_freeze_guard(i64 noundef %x) {
entry:
  %c_raw = icmp eq i64 %x, 5
  %c = freeze i1 %c_raw
  %x10 = add i64 %x, 10
  %tgt = select i1 %c, i64 %x10, i64 99
  switch i64 %tgt, label %def [
    i64 15, label %b15
    i64 99, label %b99
  ]
b15:
  ret i64 1
b99:
  ret i64 2
def:
  ret i64 3
}

define i64 @sw_select_undef_arg_guard(i64 %x) {
entry:
  %c1 = icmp eq i64 %x, 5
  %c2 = icmp eq i64 %x, 6
  %c_and = and i1 %c1, %c2
  %tgt = select i1 %c_and, i64 777, i64 42
  switch i64 %tgt, label %def [
    i64 42, label %b42
  ]
b42:
  ret i64 1
def:
  ret i64 2
}
""",
        arch="x86_64",
    )
    assert ir_guards.prune_covered_switches() == 0
    ok, err = ir_guards.verify()
    assert ok, err
    assert "label %def" in ir_guards.text
