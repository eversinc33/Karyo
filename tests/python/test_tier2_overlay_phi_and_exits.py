"""Tests for mixed const/non-const overlay select lowering, correlated PHI passes, and loop-exit specialization."""

from __future__ import annotations

import struct

import karyo
from karyo import LiftedIR, OverlayMap, passes, smt

_WIN64_HEADER = """\
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"
"""


def test_overlay_fold_mixed_select_fast_alloca_and_diamond_split(tmp_path):
    ov = OverlayMap()
    const_va = 0x140005000
    ov.add_const(const_va, struct.pack("<I", 0xCAFEBABE), label="const_slot")

    # 1. Fast in-place static entry alloca path (zero CFG split) + downstream SROA collapse.
    ir_fast = (
        _WIN64_HEADER
        + f"""
define i32 @mixed_fast(i1 noundef %c, i32 noundef %v) {{
entry:
  %stk = alloca [16 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %stk, i64 4
  store i32 %v, ptr %slot, align 4
  %base_i = ptrtoint ptr %stk to i64
  %addr_s = add i64 %base_i, 4
  %sel = select i1 %c, i64 {const_va}, i64 %addr_s
  %ptr = inttoptr i64 %sel to ptr addrspace(1)
  %ld = load i32, ptr addrspace(1) %ptr, align 4
  ret i32 %ld
}}
"""
    )
    opt = LiftedIR.from_ir(ir_fast, arch="x86_64")
    assert opt.fold_overlay(ov) == 1
    ok, err = opt.verify()
    assert ok, err
    assert opt.metrics.block_count == 1
    assert "load i32, ptr addrspace(1)" not in opt.text
    assert "load i32, ptr %ov.alloca" in opt.text
    assert "-889275714" in opt.text
    opt.run_passes([passes.SROA, passes.InstCombine, passes.ADCE], overlay=ov)
    ok, err = opt.verify()
    assert ok, err
    assert "load " not in opt.text
    assert "select i1 %c, i32 -889275714, i32 %v" in opt.text

    # 2. General 1-arm diamond split + downstream BranchCondProp correlated diamond-PHI folding + Bitwuzla SMT!
    ir_diamond = (
        _WIN64_HEADER
        + f"""
define i32 @mixed_diamond_and_bcp(i1 noundef %c, ptr addrspace(1) %dyn, i32 noundef %fallback) {{
entry:
  %p = select i1 %c, ptr addrspace(1) inttoptr (i64 {const_va} to ptr addrspace(1)), ptr addrspace(1) %dyn
  %ld = load i32, ptr addrspace(1) %p, align 4
  %plus1 = add i32 %ld, 1
  %out = select i1 %c, i32 %plus1, i32 %fallback
  ret i32 %out
}}
"""
    )
    orig_d = LiftedIR.from_ir(ir_diamond, arch="x86_64")
    opt_d = LiftedIR.from_ir(ir_diamond, arch="x86_64")
    opt_d.run_passes([passes.OverlayFold, passes.BranchCondProp], overlay=ov)
    ok, err = opt_d.verify()
    assert ok, err
    assert opt_d.metrics.block_count == 3
    # BranchCondProp sees the 1-arm diamond PHI created by OverlayFold and folds %plus1 to 0xCAFEBABF (-889275713)!
    assert "select i1 %c, i32 -889275713, i32 %fallback" in opt_d.text
    eq_d = smt.verify_equiv(orig_d, opt_d, overlay=ov, timeout_ms=10000)
    assert eq_d.equivalent, eq_d.reason

    # 3. Unicorn execution proof on a real x86-64 function using `cmovne` between a constant `.rdata` VA
    #    and a parameter pointer `rdx`: calling with `rcx=1, rdx=0` (NULL!) must NOT fault after diamond split,
    #    and `rcx=0, rdx=<valid_buf>` must read the live buffer!
    #    mov rax, 0x140005000 ; test rcx, rcx ; cmove rax, rdx ; mov eax, [rax] ; ret
    code = (
        b"\x48\xb8" + struct.pack("<Q", const_va)
        + b"\x48\x85\xc9"
        + b"\x48\x0f\x44\xc2"
        + b"\x8b\x00"
        + b"\xc3"
    )
    proj = karyo.from_raw_code(
        "x86_64",
        0x140000000,
        0x140001000,
        code,
        tmp_path / "mixed_emu.karyo",
    )
    fn = proj.func(0x140001000)
    ov_emu = fn.overlay.clone()
    ov_emu.add_const(const_va, struct.pack("<I", 0xCAFEBABE), label="const_slot")
    with proj.experiment("diamond_emu") as exp:
        ir_emu = fn.lift(
            overlay=ov_emu,
            opt_pipeline=[passes.Mem2Reg, passes.SimplifyCFG, passes.InstCombine, passes.OverlayFold, passes.O2],
        )
        ok, err = ir_emu.verify()
        assert ok, err
        assert ir_emu.metrics.block_count >= 3
        exp.commit("Diamond split lowered")
    emu_res = fn.verify_by_emulation(
        inputs=[
            karyo.InputCase(args=[1, 0]),  # NULL rdx must NEVER be speculatively loaded!
            karyo.InputCase(args=[0, struct.pack("<I", 0xDEADBEEF)]),
        ],
        overlay=ov_emu,
    )
    assert emu_res.passed, emu_res.to_dict()


def test_overlay_fold_mixed_trust_const_and_undef_guards():
    ov = OverlayMap()
    const_va = 0x140005000
    ov.add_const(const_va, struct.pack("<I", 0x12345678), label="ro_word")

    ir_write = (
        _WIN64_HEADER
        + f"""
define i32 @with_unknown_write(i1 noundef %c, ptr addrspace(1) %w, ptr addrspace(1) %dyn) {{
entry:
  store i32 1, ptr addrspace(1) %w, align 4
  %p = select i1 %c, ptr addrspace(1) inttoptr (i64 {const_va} to ptr addrspace(1)), ptr addrspace(1) %dyn
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}}
"""
    )
    ir1 = LiftedIR.from_ir(ir_write, arch="x86_64")
    assert ir1.fold_overlay(ov, trust_const=False) == 0
    assert ir1.metrics.block_count == 1
    assert ir1.fold_overlay(ov, trust_const=True) == 1
    ok, err = ir1.verify()
    assert ok, err
    assert ir1.metrics.block_count == 3

    ir_undef_multi = (
        _WIN64_HEADER
        + f"""
define i32 @undef_multi_use(i1 %c, i64 %dyn) {{
entry:
  %a = select i1 %c, i64 {const_va}, i64 %dyn
  %p = inttoptr i64 %a to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 4
  %is_c = icmp eq i64 %a, {const_va}
  %z = zext i1 %is_c to i32
  %r = add i32 %v, %z
  ret i32 %r
}}
"""
    )
    ir2 = LiftedIR.from_ir(ir_undef_multi, arch="x86_64")
    assert ir2.fold_overlay(ov) == 0
    assert ir2.metrics.block_count == 1


def test_correlated_phi_pair_cancellation_and_select_backedge_canon():
    ir_valid = (
        _WIN64_HEADER
        + """
define i64 @phi_cancel_diamond(i1 noundef %c, i64 noundef %x, i64 noundef %y) {
entry:
  br i1 %c, label %b1, label %b2
b1:
  %u1 = add i64 %x, 5
  %v1 = sub i64 25, %x
  br label %join
b2:
  %u2 = sub i64 %y, 10
  %v2 = sub i64 40, %y
  br label %join
join:
  %pu = phi i64 [ %u1, %b1 ], [ %u2, %b2 ]
  %pv = phi i64 [ %v1, %b1 ], [ %v2, %b2 ]
  %k = add i64 %pu, %pv
  ret i64 %k
}

define i64 @phi_cancel_loop(i64 noundef %x, i64 noundef %step, i64 noundef %n) {
entry:
  %a0 = add i64 %x, 15
  %b0 = sub i64 55, %x
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %pa = phi i64 [ %a0, %entry ], [ %pa_n, %loop ]
  %pb = phi i64 [ %b0, %entry ], [ %pb_n, %loop ]
  %inv = add i64 %pa, %pb
  %pa_n = add i64 %pa, %step
  %pb_n = sub i64 %pb, %step
  %inext = add i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %inv
}
"""
    )
    opt = LiftedIR.from_ir(ir_valid, arch="x86_64")
    assert opt.simplify_mba() >= 2
    ok, err = opt.verify()
    assert ok, err
    assert "ret i64 30" in opt.text
    assert "ret i64 70" in opt.text
    assert opt.simplify_mba() == 0

    ir_neg = (
        _WIN64_HEADER
        + """
define i64 @phi_cancel_undef_guard(i1 noundef %c, i64 %x, i64 noundef %y) {
entry:
  br i1 %c, label %b1, label %b2
b1:
  %u1 = add i64 %x, 5
  %v1 = sub i64 25, %x
  br label %join
b2:
  %u2 = sub i64 %y, 10
  %v2 = sub i64 40, %y
  br label %join
join:
  %pu = phi i64 [ %u1, %b1 ], [ %u2, %b2 ]
  %pv = phi i64 [ %v1, %b1 ], [ %v2, %b2 ]
  %k = add i64 %pu, %pv
  ret i64 %k
}

define i64 @phi_cancel_freeze_disjoint_guard(i1 noundef %c, i64 noundef %x, i64 noundef %y) {
entry:
  br i1 %c, label %b1, label %b2
b1:
  %u1 = add i64 %x, 5
  %v1 = sub i64 25, %x
  br label %join
b2:
  %u2 = sub i64 %y, 10
  %v2 = sub i64 40, %y
  br label %join
join:
  %pu = phi i64 [ %u1, %b1 ], [ %u2, %b2 ]
  %pv = phi i64 [ %v1, %b1 ], [ %v2, %b2 ]
  %k = or disjoint i64 %pu, %pv
  %fr = freeze i64 %k
  ret i64 %fr
}
"""
    )
    neg = LiftedIR.from_ir(ir_neg, arch="x86_64")
    assert neg.simplify_mba() == 0
    ok, err = neg.verify()
    assert ok, err

    # Composed CleanupSplitPhis + BranchCondProp: correlated select-backedge PHIs share one `i1` PHI,
    # then sibling constant-arm selects in header fold!
    ir_canon = (
        _WIN64_HEADER
        + """
define i64 @canon_and_fold(i64 noundef %n, i64 noundef %other) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %body ]
  %p1 = phi i64 [ 10, %entry ], [ %s1, %body ]
  %p2 = phi i64 [ 0, %entry ], [ %z2, %body ]
  %p3 = phi i64 [ 100, %entry ], [ %a3, %body ]
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %body
body:
  %inext = add i64 %i, 1
  %cond = icmp eq i64 %inext, 4
  %s1 = select i1 %cond, i64 20, i64 10
  %z2 = zext i1 %cond to i64
  %s3 = select i1 %cond, i64 50, i64 90
  %a3 = add i64 %s3, 10
  br label %loop
exit:
  %r1 = add i64 %p1, %p2
  %r = add i64 %r1, %p3
  ret i64 %r
}
"""
    )
    ir_c = LiftedIR.from_ir(ir_canon, arch="x86_64")
    assert ir_c.cleanup_split_phis() == 3
    ok, err = ir_c.verify()
    assert ok, err
    assert "%corr.cond = phi i1 [ false, %entry ], [ %cond, %body ]" in ir_c.text
    assert ir_c.cleanup_split_phis() == 0


def test_phi_i1_loop_exit_specialization_and_guards():
    ir_pos = (
        _WIN64_HEADER
        + """
declare i64 @next_state(i64)

define i64 @phi_i1_exit(i64 noundef %k_arg) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %done, %body ]
  %st   = phi i64 [ 0, %entry ], [ %st_next, %body ]
  %tag  = phi i64 [ 111, %entry ], [ %tag_next, %body ]
  %sel  = select i1 %bphi, i64 %st, i64 555
  br i1 %bphi, label %exit, label %body
body:
  %v = call i64 @next_state(i64 %st)
  %done = icmp eq i64 %v, 77
  %st_next = add i64 %v, 23
  %tag_next = select i1 %done, i64 %k_arg, i64 %v
  br label %header
exit:
  %sum = add i64 %sel, %tag
  ret i64 %sum
}
"""
    )
    ir = LiftedIR.from_ir(ir_pos, arch="x86_64")
    assert ir.propagate_branch_conditions() > 0
    ok, err = ir.verify()
    assert ok, err
    assert "add i64 100, %k_arg" in ir.text
    assert ir.propagate_branch_conditions() == 0

    # Negative guards: back-local def must not escape dominance, Pre-reachable ExitBB must not fold,
    # and freeze_cone poison-absorbing op must not fold.
    ir_neg = (
        _WIN64_HEADER
        + """
declare i64 @probe()

define i64 @neg_back_local_alias() {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %done, %body ]
  %p = phi i64 [ 0, %entry ], [ %p_next, %body ]
  br i1 %bphi, label %exit, label %body
body:
  %loc = call i64 @probe()
  %done = icmp ne i64 %loc, 0
  %p_next = select i1 %done, i64 %loc, i64 5
  br label %header
exit:
  ret i64 %p
}

define i64 @neg_pre_takes_exit(i64 noundef %x) {
entry:
  br label %header
header:
  %bphi = phi i1 [ true, %entry ], [ %done, %body ]
  %p = phi i64 [ 0, %entry ], [ %p_next, %body ]
  br i1 %bphi, label %exit, label %body
body:
  %done = icmp eq i64 %x, 9
  %p_next = add i64 %x, 1
  br label %header
exit:
  ret i64 %p
}
"""
    )
    neg = LiftedIR.from_ir(ir_neg, arch="x86_64")
    neg.propagate_branch_conditions()
    ok, err = neg.verify()
    assert ok, err
    assert "ret i64 %loc" not in neg.text
    assert "ret i64 10" not in neg.text
