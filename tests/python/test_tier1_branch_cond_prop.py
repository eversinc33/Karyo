"""Tests for cone_eval scalar intrinsics and branch_cond_prop upgrades (logical select, widened zext, compound equalities, partial arm folding, non-int selects, truth-table entailment, cond-branch PHI edges, minterm/maxterm, and trunc i1)."""

from __future__ import annotations

from karyo import LiftedIR, passes, smt

_WIN64_HEADER = """\
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"
"""


def test_cone_eval_scalar_intrinsics_and_poison_guards():
    ir_text = (
        _WIN64_HEADER
        + """
declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.bswap.i32(i32)
declare i32 @llvm.ctlz.i32(i32, i1 immarg)
declare i32 @llvm.abs.i32(i32, i1 immarg)

define i32 @intrinsics_branch(i32 %x) {
entry:
  %is0 = icmp eq i32 %x, 0
  br i1 %is0, label %zbb, label %nzbb
zbb:
  %c_def = call i32 @llvm.ctlz.i32(i32 %x, i1 false)
  %fr_def = freeze i32 %c_def
  %c_p = call i32 @llvm.ctlz.i32(i32 %x, i1 true)
  %fr_p = freeze i32 %c_p
  %r = add i32 %fr_def, %fr_p
  ret i32 %r
nzbb:
  %is_k = icmp eq i32 %x, 305419896
  br i1 %is_k, label %kbb, label %mbb
kbb:
  %bs = call i32 @llvm.bswap.i32(i32 %x)
  %fs = call i32 @llvm.fshl.i32(i32 %x, i32 1, i32 8)
  %rk = add i32 %bs, %fs
  ret i32 %rk
mbb:
  %is_min = icmp eq i32 %x, -2147483648
  br i1 %is_min, label %minbb, label %done
minbb:
  %ap = call i32 @llvm.abs.i32(i32 %x, i1 true)
  %fr_a = freeze i32 %ap
  ret i32 %fr_a
done:
  ret i32 0
}
"""
    )
    ir = LiftedIR.from_ir(ir_text, arch="x86_64")
    assert ir.propagate_branch_conditions() > 0
    ok, err = ir.verify()
    assert ok, err
    assert "add i32 32, %fr_p" in ir.text
    assert "freeze i32 %c_p" in ir.text
    assert "freeze i32 %ap" in ir.text
    assert "add i32 2018915346, 878082048" in ir.text


def test_correlated_logical_select_widened_zext_compound_and_partial():
    ir_pos = (
        _WIN64_HEADER
        + """
define i64 @corr_ops(i32 noundef %x, i32 noundef %y, i32 noundef %z) {
entry:
  %eq5 = icmp eq i32 %x, 5
  %lt10 = icmp ult i32 %x, 10
  %ne5 = icmp ne i32 %x, 5
  %eq6 = icmp eq i32 %x, 6
  %la = select i1 %lt10, i1 %eq5, i1 false
  %lo = select i1 %eq6, i1 true, i1 %ne5
  %z1 = zext i1 %eq5 to i64
  %z2 = zext i1 %lt10 to i64
  %wa = and i64 %z1, %z2
  %yeq7 = icmp eq i32 %y, 7
  %cand = select i1 %eq5, i1 %yeq7, i1 false
  %sum_xy = add i32 %x, %y
  %s_comp = select i1 %cand, i32 %sum_xy, i32 %z
  %zx = add i32 %z, %x
  %s_part = select i1 %eq5, i32 %zx, i32 99
  %b0 = zext i1 %la to i64
  %b1 = zext i1 %lo to i64
  %c0 = zext i32 %s_comp to i64
  %c1 = zext i32 %s_part to i64
  %r0 = add i64 %b0, %b1
  %r1 = add i64 %r0, %wa
  %r2 = add i64 %r1, %c0
  %r3 = add i64 %r2, %c1
  ret i64 %r3
}
"""
    )
    orig = LiftedIR.from_ir(ir_pos, arch="x86_64")
    opt = LiftedIR.from_ir(ir_pos, arch="x86_64")
    assert opt.propagate_branch_conditions() > 0
    ok, err = opt.verify()
    assert ok, err
    assert "%la = select" not in opt.text
    assert "%lo = select" not in opt.text
    assert "%wa = and" not in opt.text
    assert "select i1 %cand, i32 12, i32 %z" in opt.text
    assert "add i32 %z, 5" in opt.text
    assert opt.propagate_branch_conditions() == 0
    eq = smt.verify_equiv(orig, opt, timeout_ms=10000)
    assert eq.equivalent, eq.reason

    ir_neg = (
        _WIN64_HEADER
        + """
declare void @obs_i32(i32)

define i1 @logical_side1_poison(i8 %x, i1 %q) {
entry:
  %a = icmp ult i8 %x, 10
  %eq5 = icmp eq i8 %x, 5
  %b = and i1 %eq5, %q
  %r = select i1 %a, i1 %b, i1 false
  ret i1 %r
}

define i32 @sel_undef_obs(i32 %x) {
entry:
  %c = icmp eq i32 %x, 5
  %t = add i32 %x, 10
  call void @obs_i32(i32 %t)
  %s = select i1 %c, i32 %t, i32 99
  ret i32 %s
}
"""
    )
    neg = LiftedIR.from_ir(ir_neg, arch="x86_64")
    assert neg.propagate_branch_conditions() == 0
    ok, err = neg.verify()
    assert ok, err


def test_non_int_select_and_truth_table_entailment():
    ir_text = (
        _WIN64_HEADER
        + """
define i64 @ptr_sel_and_tt(i1 noundef %a, i1 noundef %b, ptr %p1, ptr %p2) {
entry:
  %psel = select i1 %a, ptr %p1, ptr %p2
  %or_ab = or i1 %a, %b
  br i1 %or_ab, label %bb, label %other
bb:
  %za = zext i1 %a to i32
  %zb = zext i1 %b to i32
  %sum = add i32 %za, %zb
  %ne0 = icmp ne i32 %sum, 0
  %r0 = select i1 %ne0, i64 42, i64 99
  br i1 %a, label %a_true, label %a_false
a_true:
  %v1 = load i64, ptr %psel, align 8
  %out1 = add i64 %r0, %v1
  ret i64 %out1
a_false:
  %v2 = load i64, ptr %psel, align 8
  %out2 = add i64 %r0, %v2
  ret i64 %out2
other:
  ret i64 0
}
"""
    )
    ir = LiftedIR.from_ir(ir_text, arch="x86_64")
    ir.run_passes([passes.BranchCondProp])
    ok, err = ir.verify()
    assert ok, err
    assert "%ne0 = icmp" not in ir.text
    assert "load i64, ptr %p1" in ir.text
    assert "load i64, ptr %p2" in ir.text


def test_cond_branch_phi_edge_specialization():
    ir_text = (
        _WIN64_HEADER
        + """
define i64 @phi_edges(i64 %x, i64 %y, ptr %p1, ptr %p2, ptr %p3) {
entry:
  %c = icmp eq i64 %x, 5
  %v = add i64 %x, 10
  %ps = select i1 %c, ptr %p1, ptr %p2
  br i1 %c, label %merge, label %other
other:
  br label %merge
merge:
  %pm = phi i64 [ %v, %entry ], [ 99, %other ]
  %pp = phi ptr [ %ps, %entry ], [ %p3, %other ]
  br label %loop
loop:
  %lv = phi i64 [ %pm, %merge ], [ %lnext, %loop ]
  %lc = icmp eq i64 %lv, 5
  %lnext = select i1 %lc, i64 100, i64 %y
  br i1 %lc, label %loop, label %exit
exit:
  %ld = load i64, ptr %pp, align 8
  %out = add i64 %lv, %ld
  ret i64 %out
}
"""
    )
    ir = LiftedIR.from_ir(ir_text, arch="x86_64")
    assert ir.propagate_branch_conditions() > 0
    ok, err = ir.verify()
    assert ok, err
    assert "phi i64 [ 15, %entry ], [ 99, %other ]" in ir.text
    assert "phi ptr [ %p1, %entry ], [ %p3, %other ]" in ir.text
    assert "phi i64 [ %pm, %merge ], [ 100, %loop ]" in ir.text


def test_minterm_maxterm_and_trunc_i1_simplification_and_convergence():
    br_ir = (
        _WIN64_HEADER
        + """
define i64 @minterm_br(i1 %a, i1 %b) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %p = mul i64 %za, %zb
  %sh = shl i64 %p, 4
  %t = add i64 %sh, 4096
  %c = icmp eq i64 %t, 4112
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}
"""
    )
    orig_br = LiftedIR.from_ir(br_ir, arch="x86_64")
    opt_br = LiftedIR.from_ir(br_ir, arch="x86_64")
    assert opt_br.propagate_branch_conditions() >= 1
    ok, err = opt_br.verify()
    assert ok, err
    assert "and i1 %a, %b" in opt_br.text
    assert opt_br.propagate_branch_conditions() == 0
    eq_br = smt.verify_equiv(orig_br, opt_br, timeout_ms=10000)
    assert eq_br.equivalent, eq_br.reason

    tr_ir = (
        _WIN64_HEADER
        + """
define i1 @trunc_or(i1 %a, i1 %b) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %o = or i64 %za, %zb
  %tr = trunc i64 %o to i1
  ret i1 %tr
}
"""
    )
    orig_tr = LiftedIR.from_ir(tr_ir, arch="x86_64")
    opt_tr = LiftedIR.from_ir(tr_ir, arch="x86_64")
    assert opt_tr.propagate_branch_conditions() >= 1
    ok, err = opt_tr.verify()
    assert ok, err
    assert "or i1 %a, %b" in opt_tr.text
    assert opt_tr.propagate_branch_conditions() == 0
    eq_tr = smt.verify_equiv(orig_tr, opt_tr, timeout_ms=10000)
    assert eq_tr.equivalent, eq_tr.reason


def test_adversarial_undef_and_freeze_cone_regressions():
    ir_neg = (
        _WIN64_HEADER
        + """
declare void @sink_noundef(i1 noundef)

define i1 @ce1a_trunc_same_key_undef(i32 %x) {
entry:
  %a1 = and i32 %x, 1
  %a2 = and i32 %x, 1
  %xr = xor i32 %a1, %a2
  %tr = trunc i32 %xr to i1
  %eq = icmp eq i32 %a1, %a2
  %ntr = xor i1 %tr, true
  %neq = xor i1 %eq, true
  %res = and i1 %ntr, %neq
  ret i1 %res
}

define void @ce3b_trunc_select_noundef_ub(i1 %b) {
entry:
  %s = select i1 %b, i64 1, i64 0
  %tr = trunc i64 %s to i1
  call void @sink_noundef(i1 noundef %tr)
  ret void
}

define i1 @ce4a_phi_edge_undef_select(i1 %a) {
entry:
  %z1 = select i1 %a, i32 1, i32 0
  %z2 = select i1 %a, i32 1, i32 0
  %c = icmp eq i32 %z1, 1
  br i1 %c, label %merge, label %other
other:
  br label %merge
merge:
  %p = phi i32 [ %z2, %entry ], [ %z2, %other ]
  %chk = icmp eq i32 %p, %z2
  ret i1 %chk
}

define i1 @ce4a_phi_edge_undef_icmp(i32 %x) {
entry:
  %c = icmp eq i32 %x, 5
  %t = add i32 %x, 10
  br i1 %c, label %merge, label %other
other:
  br label %merge
merge:
  %p = phi i32 [ %t, %entry ], [ %t, %other ]
  %chk = icmp eq i32 %p, %t
  ret i1 %chk
}

define i1 @ce4b_phi_edge_freeze_nonstrict_implied(i1 %a, i1 %b, i1 %d) {
entry:
  %nb = xor i1 %b, true
  %zero_b = and i1 %b, %nb
  %t_arm = or i1 %d, %zero_b
  %c = select i1 %a, i1 %t_arm, i1 false
  br i1 %c, label %tbb, label %merge
tbb:
  br label %merge
merge:
  %p = phi i1 [ %zero_b, %entry ], [ true, %tbb ]
  %fr = freeze i1 %p
  ret i1 %fr
}

define i64 @r2_ce2a_br_not_select_cond_undef(i1 %a) {
entry:
  %na = xor i1 %a, true
  %s = select i1 %na, i64 1, i64 0
  %c = icmp ne i64 %s, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r2_ce2b_br_select_plus_zero_mul_undef(i1 %a) {
entry:
  %s = select i1 %a, i64 1, i64 0
  %za = zext i1 %a to i64
  %z0 = mul i64 %za, 0
  %t = add i64 %s, %z0
  %c = icmp ne i64 %t, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r3_ce1a_shared_cond_select_undef_bypass(i1 %a) {
entry:
  %na = xor i1 %a, true
  %s1 = select i1 %na, i64 0, i64 1
  %s2 = select i1 %na, i64 1, i64 0
  %za = zext i1 %a to i64
  %z1 = add i64 %za, -2
  %p1 = mul i64 %s1, %z1
  %p2 = mul i64 %s2, %z1
  %tmp = add i64 %p1, %p2
  %tmp2 = add i64 %tmp, %s1
  %res = sub i64 %tmp2, %z1
  %c = icmp eq i64 %res, 1
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i1 @r3_trunc_nsw_zext_fail_closed(i1 noundef %a) {
entry:
  %za = zext i1 %a to i64
  %tr = trunc nsw i64 %za to i1
  ret i1 %tr
}
"""
    )
    ir = LiftedIR.from_ir(ir_neg, arch="x86_64")
    assert ir.propagate_branch_conditions() == 0, ir.text
    ok, err = ir.verify()
    assert ok, err

    ir_3a = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i1 @ce3a_logical_select_side0_undef(i1 %b) {
entry:
  %z = zext i1 %b to i64
  %a = icmp eq i64 %z, 1
  %s = select i1 %b, i1 %a, i1 false
  %r = xor i1 %s, %s
  ret i1 %r
}
""",
        arch="x86_64",
    )
    ir_3a.propagate_branch_conditions()
    ok, err = ir_3a.verify()
    assert ok, err
    assert "xor i1 %s, %s" in ir_3a.text
    assert "xor i1 %b, %b" not in ir_3a.text

    ir_r2_1a = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i1 @r2_ce1a_br_cond_multi_use_undef(i1 %a) {
entry:
  %z1 = zext i1 %a to i32
  %z2 = zext i1 %a to i32
  %xr = xor i32 %z1, %z2
  %c = icmp ne i32 %xr, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i1 %c
fbb:
  %nc = xor i1 %c, true
  ret i1 %nc
}
""",
        arch="x86_64",
    )
    ir_r2_1a.propagate_branch_conditions()
    ok, err = ir_r2_1a.verify()
    assert ok, err
    assert "br i1 %c, label %tbb, label %fbb" in ir_r2_1a.text
    assert "br i1 false" not in ir_r2_1a.text

    ir_r3_1b = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @r3_ce1b_single_select_shared_ssa_arm(i1 %a) {
entry:
  %za = zext i1 %a to i64
  %nz = icmp ne i64 %za, 0
  %s = select i1 %nz, i64 1, i64 %za
  %c = icmp ne i64 %s, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}
""",
        arch="x86_64",
    )
    ir_r3_1b.propagate_branch_conditions()
    ok, err = ir_r3_1b.verify()
    assert ok, err
    assert "br i1 %c, label %tbb, label %fbb" in ir_r3_1b.text
    assert "br i1 %a" not in ir_r3_1b.text
