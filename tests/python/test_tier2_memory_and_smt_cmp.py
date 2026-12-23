"""Tests for same-symbolic-base addrspace(1) forwarding, provenance-narrowed clobbering,
on-demand hoist_load before select-ptr stores, and smt_branch_cmp upgrades."""

from __future__ import annotations

from karyo import LiftedIR, passes, smt

_WIN64_HEADER = """\
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"
"""

_WIN32_HEADER = """\
target datalayout = "e-m:x-p:32:32-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:32-n8:16:32-a:0:32-S32"
target triple = "i386-pc-windows-msvc"
"""


def test_same_symbolic_base_as1_forwarding_and_guards():
    ir_pos = (
        _WIN64_HEADER
        + """
define i64 @as1_same_base_e2e(i64 %base, i64 %v1, i32 %v2) "karyo.entry_func" {
entry:
  %al = and i64 %base, -16
  %a0 = or disjoint i64 %al, 8
  %p0 = inttoptr i64 %a0 to ptr addrspace(1)
  %ld0 = load i64, ptr addrspace(1) %p0, align 1
  %a1 = add i64 %al, 16
  %p1 = inttoptr i64 %a1 to ptr addrspace(1)
  store i64 %v1, ptr addrspace(1) %p1, align 1
  %a2 = add i64 %al, 24
  %p2 = inttoptr i64 %a2 to ptr addrspace(1)
  store i32 %v2, ptr addrspace(1) %p2, align 1
  %a0_b = add i64 %al, 8
  %p0_b = inttoptr i64 %a0_b to ptr addrspace(1)
  %ld0_b = load i64, ptr addrspace(1) %p0_b, align 1
  %a1_hi = add i64 %al, 20
  %p1_hi = inttoptr i64 %a1_hi to ptr addrspace(1)
  %hi = load i32, ptr addrspace(1) %p1_hi, align 1
  %z = zext i32 %hi to i64
  %s1 = add i64 %ld0, %ld0_b
  %s2 = add i64 %s1, %z
  ret i64 %s2
}
"""
    )
    orig = LiftedIR.from_ir(ir_pos, arch="x86_64")
    opt = LiftedIR.from_ir(ir_pos, arch="x86_64")
    opt.run_passes([passes.ForwardAllocaLoads])
    ok, err = opt.verify()
    assert ok, err
    assert "%ld0_b = load" not in opt.text
    assert "%hi = load" not in opt.text
    assert "lshr i64 %v1, 32" in opt.text
    eq = smt.verify_equiv(orig, opt, timeout_ms=10000)
    assert eq.equivalent, eq.reason

    # Adversarial guards: distinct symbolic base clobbers, and 32-bit |C| >= 2^29 rejected.
    ir_diff = (
        _WIN64_HEADER
        + """
define i32 @diff_base_clobber(ptr addrspace(1) %p, ptr addrspace(1) %q) {
entry:
  store i32 42, ptr addrspace(1) %p, align 4
  store i32 99, ptr addrspace(1) %q, align 4
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
"""
    )
    neg_diff = LiftedIR.from_ir(ir_diff, arch="x86_64")
    neg_diff.run_passes([passes.ForwardAllocaLoads])
    assert "%v = load i32, ptr addrspace(1) %p" in neg_diff.text

    ir_x86_wrap = (
        _WIN32_HEADER
        + """
define i32 @x86_wrap_guard(i32 %esp) {
entry:
  %a = add i32 %esp, 536870912
  %p = inttoptr i32 %a to ptr addrspace(1)
  store i32 42, ptr addrspace(1) %p, align 4
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
"""
    )
    neg_wrap = LiftedIR.from_ir(ir_x86_wrap, arch="x86")
    neg_wrap.run_passes([passes.ForwardAllocaLoads])
    assert "%v = load i32, ptr addrspace(1) %p" in neg_wrap.text


def test_provenance_narrowed_clobber_and_hoist_load_select_store():
    ir_prov = (
        _WIN64_HEADER
        + """
define i32 @prov_narrow(i64 %raw, i32 %v, ptr addrspace(1) %sink) "karyo.entry_func" {
entry:
  %stk = alloca [256 x i8], align 16
  %other = alloca [32 x i8], align 16
  %p16 = getelementptr inbounds i8, ptr %stk, i64 16
  %p128 = getelementptr inbounds i8, ptr %stk, i64 128
  store i32 111, ptr %p16, align 4
  store i32 222, ptr %p128, align 4
  store i32 333, ptr %other, align 4
  %oi = ptrtoint ptr %other to i64
  store i64 %oi, ptr addrspace(1) %sink, align 8
  %bi = ptrtoint ptr %stk to i64
  %idx = and i64 %raw, 31
  %addr = add i64 %bi, %idx
  %p1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %p1, align 1
  %l16 = load i32, ptr %p16, align 4
  %l128 = load i32, ptr %p128, align 4
  %lo = load i32, ptr %other, align 4
  %s1 = add i32 %l16, %l128
  %res = add i32 %s1, %lo
  ret i32 %res
}
"""
    )
    opt_p = LiftedIR.from_ir(ir_prov, arch="x86_64")
    opt_p.run_passes([passes.ForwardAllocaLoads])
    ok, err = opt_p.verify()
    assert ok, err
    assert "%l16 = load i32, ptr %p16" in opt_p.text
    assert "%l128 = load i32" not in opt_p.text
    assert "%lo = load i32" not in opt_p.text

    # On-demand hoist_load before select-ptr store with diamond-initialized prior + Bitwuzla proof.
    ir_hoist = (
        _WIN64_HEADER
        + """
define i64 @hoist_load_diamond(i1 noundef %init_c, i1 noundef %c, i64 %sv) "karyo.entry_func" {
entry:
  %stk = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %stk, i64 0
  %p16 = getelementptr inbounds i8, ptr %stk, i64 16
  br i1 %init_c, label %b1, label %b2
b1:
  store i64 111, ptr %p0, align 8
  store i64 222, ptr %p16, align 8
  br label %join
b2:
  store i64 333, ptr %p0, align 8
  store i64 444, ptr %p16, align 8
  br label %join
join:
  %sel = select i1 %c, ptr %p0, ptr %p16
  store i64 %sv, ptr %sel, align 1
  %l0 = load i64, ptr %p0, align 1
  %l16 = load i64, ptr %p16, align 1
  %res = add i64 %l0, %l16
  ret i64 %res
}
"""
    )
    orig = LiftedIR.from_ir(ir_hoist, arch="x86_64")
    opt = LiftedIR.from_ir(ir_hoist, arch="x86_64")
    opt.run_passes([passes.ForwardAllocaLoads])
    ok, err = opt.verify()
    assert ok, err
    assert "%l0 = load i64" not in opt.text
    assert "%l16 = load i64" not in opt.text
    assert "hoist.prior = load i64" in opt.text
    eq = smt.verify_equiv(orig, opt, timeout_ms=10000)
    assert eq.equivalent, eq.reason

    # Negative: unread select-store slot must never hoist.
    ir_unread = (
        _WIN64_HEADER
        + """
define void @unread_select_store(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  ret void
}
"""
    )
    u = LiftedIR.from_ir(ir_unread, arch="x86_64")
    u.run_passes([passes.ForwardAllocaLoads])
    assert "hoist.prior" not in u.text


def test_smt_branch_cmp_ranges_compound_standin_and_non_branch_i1():
    ir_pos = (
        _WIN64_HEADER
        + """
define i32 @range_and_compound_and_non_branch(i8 noundef %b8, i64 noundef %ptr, i64 noundef %str, i32 noundef %x) "karyo.entry_func" {
entry:
  ; Wrap-around i8 range [0xF0, 0x10)
  %hi8 = icmp uge i8 %b8, -16
  %lo8 = icmp ult i8 %b8, 16
  %wrap_c = or i1 %hi8, %lo8
  br i1 %wrap_c, label %mid, label %exit_zero

mid:
  ; Compound sub limb-split range [10, 50)
  %d = sub i64 %ptr, %str
  %lo = trunc i64 %d to i32
  %hi = lshr i64 %d, 32
  %hi32 = trunc i64 %hi to i32
  %hi_z = icmp eq i32 %hi32, 0
  %lo_ge = icmp uge i32 %lo, 10
  %lo_lt = icmp ult i32 %lo, 50
  %in_lo = and i1 %lo_ge, %lo_lt
  %cond_d = and i1 %hi_z, %in_lo
  br i1 %cond_d, label %tail, label %exit_zero

tail:
  ; Non-branch i1 feeding select & zext
  %ge = icmp uge i32 %x, 48
  %le = icmp ule i32 %x, 57
  %dig = and i1 %ge, %le
  %dig_c = xor i1 %dig, false
  %r = select i1 %dig_c, i32 10, i32 20
  ret i32 %r

exit_zero:
  ret i32 0
}
"""
    )
    orig = LiftedIR.from_ir(ir_pos, arch="x86_64")
    opt = LiftedIR.from_ir(ir_pos, arch="x86_64")
    assert opt.recover_branch_comparisons(timeout_ms=1500) == 3
    assert opt.recover_branch_comparisons(timeout_ms=1500) == 0
    ok, err = opt.verify()
    assert ok, err
    assert "add i8 %b8, 16" in opt.text
    assert "add i64 %d, -10" in opt.text
    assert "add i32 %x, -48" in opt.text
    assert "lshr" not in opt.text
    eq = smt.verify_equiv(orig, opt, timeout_ms=10000)
    assert eq.equivalent, eq.reason

    # Adversarial negatives: 4-transition non-range and freeze_cone non-branch i1 must not fold.
    ir_neg = (
        _WIN64_HEADER
        + """
define i32 @neg_non_range_and_freeze(i32 noundef %a, i32 noundef %b) {
entry:
  %e1 = icmp eq i32 %a, 5
  %e2 = icmp eq i32 %a, 15
  %c = or i1 %e1, %e2
  br i1 %c, label %fblk, label %done
fblk:
  %d = sub i32 %a, %b
  %nd = sub i32 0, %d
  %o = or i32 %d, %nd
  %sh = lshr i32 %o, 31
  %nc = icmp eq i32 %sh, 0
  %z = zext i1 %nc to i32
  %fr = freeze i32 %z
  ret i32 %fr
done:
  ret i32 0
}
"""
    )
    neg = LiftedIR.from_ir(ir_neg, arch="x86_64")
    assert neg.recover_branch_comparisons(timeout_ms=1000) == 0
    ok, err = neg.verify()
    assert ok, err
