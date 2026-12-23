"""Wave 1 TDD tests for Track 3 — Memory & Stack Passes."""

from __future__ import annotations

import re

import pytest

from karyo import LiftedIR, passes

_WIN64_HEADER = """\
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"
"""


def test_stack_promote_aligned_frame_rejects_overlapping_win64_alias_and_escape():
    # (a) Win64 alignment alias: at entry RSP%16 == 8, so push rbp (%sp1 = %sp_entry - 8)
    # makes RSP%16 == 0, meaning `and rsp, -16` aliases %rbp at %sp1.
    ir_a = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @win64_align_alias() {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp0 = ptrtoint ptr %karyo_stack to i64
  %sp_entry = add i64 %sp0, 61440
  %sp1 = add i64 %sp_entry, -8
  %p1 = inttoptr i64 %sp1 to ptr addrspace(1)
  store i64 42, ptr addrspace(1) %p1, align 8
  %sp2 = and i64 %sp1, -16
  %p2 = inttoptr i64 %sp2 to ptr addrspace(1)
  store i64 99, ptr addrspace(1) %p2, align 8
  %rbp_p = inttoptr i64 %sp1 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %rbp_p, align 8
  ret i64 %v
}
""",
        arch="x86_64",
    )
    ir_a.run_passes([passes.StackPromote, passes.O2])
    ok, err = ir_a.verify()
    assert ok, err
    assert "ret i64 42" not in ir_a.text, (
        f"StackPromote + O2 wrongly folded Win64 aligned-stack alias load to 42:\n{ir_a.text}"
    )

    # (b) INT64_MIN mask (-9223372036854775808) must not cause signed-negation UB or mispromotion.
    ir_b = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @win64_int64_min_mask() {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp0 = ptrtoint ptr %karyo_stack to i64
  %sp_entry = add i64 %sp0, 61440
  %masked = and i64 %sp_entry, -9223372036854775808
  %p = inttoptr i64 %masked to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %p, align 8
  ret i64 %v
}
""",
        arch="x86_64",
    )
    ir_b.run_passes([passes.StackPromote])
    ok, err = ir_b.verify()
    assert ok, err
    assert "addrspace(1)" in ir_b.text, (
        f"INT64_MIN masked pointer was mispromoted out of addrspace(1):\n{ir_b.text}"
    )


def test_stack_promote_caller_frame_transitive_closure():
    # %pre reads caller frame at +10 (before the store at +8); %post reads +8 (dominated by store).
    # Because store i32 at +8..+12 overlaps +10..+12 and goes to caller_sp_base, %post at +8..+10
    # must transitively use caller_sp_base too and NEVER split onto %karyo_stack.
    ir = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i32 @caller_frame_transitive() {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp0 = ptrtoint ptr %karyo_stack to i64
  %sp_entry = add i64 %sp0, 61440
  %p_pre = add i64 %sp_entry, 10
  %ptr_pre = inttoptr i64 %p_pre to ptr addrspace(1)
  %pre = load i16, ptr addrspace(1) %ptr_pre, align 2
  %p_store = add i64 %sp_entry, 8
  %ptr_store = inttoptr i64 %p_store to ptr addrspace(1)
  store i32 287454020, ptr addrspace(1) %ptr_store, align 4
  %ptr_post = inttoptr i64 %p_store to ptr addrspace(1)
  %post = load i16, ptr addrspace(1) %ptr_post, align 2
  %pre32 = zext i16 %pre to i32
  %post32 = zext i16 %post to i32
  %sum = add i32 %pre32, %post32
  ret i32 %sum
}
""",
        arch="x86_64",
    )
    ir.run_passes([passes.StackPromote])
    ok, err = ir.verify()
    assert ok, err
    txt = ir.text
    assert "caller_sp_base" in txt, f"Expected caller_sp_base for caller-frame accesses:\n{txt}"
    assert not any("getelementptr" in line and "%karyo_stack" in line for line in txt.splitlines()), (
        f"Split caller-frame access promoted %post onto %karyo_stack:\n{txt}"
    )


def test_forward_alloca_loads_invalidates_atomicrmw_and_escaped_and_volatile_memset():
    # (a) atomicrmw modifies %a -> subsequent load must NOT fold to 123.
    ir_a = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @fwd_atomicrmw() {
entry:
  %a = alloca i64, align 8
  store i64 123, ptr %a, align 8
  %old = atomicrmw add ptr %a, i64 1 seq_cst
  %v = load i64, ptr %a, align 8
  ret i64 %v
}
""",
        arch="x86_64",
    )
    ir_a.run_passes([passes.ForwardAllocaLoads])
    ok, err = ir_a.verify()
    assert ok, err
    assert "ret i64 123" not in ir_a.text, f"ForwardAllocaLoads ignored atomicrmw:\n{ir_a.text}"
    assert "load i64, ptr %a" in ir_a.text, ir_a.text

    # (b) escaped ptrtoint->inttoptr memset must invalidate %a -> load must NOT fold to 123.
    ir_b = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define i64 @fwd_escaped_memset() {
entry:
  %a = alloca i64, align 8
  store i64 123, ptr %a, align 8
  %pi = ptrtoint ptr %a to i64
  %p = inttoptr i64 %pi to ptr
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 8, i1 false)
  %v = load i64, ptr %a, align 8
  ret i64 %v
}
""",
        arch="x86_64",
    )
    ir_b.run_passes([passes.ForwardAllocaLoads])
    ok, err = ir_b.verify()
    assert ok, err
    assert "ret i64 123" not in ir_b.text, f"ForwardAllocaLoads ignored escaped memset:\n{ir_b.text}"
    assert "load i64, ptr %a" in ir_b.text, ir_b.text

    # (c) volatile memset must NOT be forwarded into subsequent non-volatile load.
    ir_c = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define i64 @fwd_volatile_memset() {
entry:
  %a = alloca i64, align 8
  call void @llvm.memset.p0.i64(ptr %a, i8 7, i64 8, i1 true)
  %v = load i64, ptr %a, align 8
  ret i64 %v
}
""",
        arch="x86_64",
    )
    ir_c.run_passes([passes.ForwardAllocaLoads])
    ok, err = ir_c.verify()
    assert ok, err
    assert "ret i64 506381209866536711" not in ir_c.text, (
        f"ForwardAllocaLoads forwarded volatile memset:\n{ir_c.text}"
    )
    assert "load i64, ptr %a" in ir_c.text, ir_c.text


def test_localize_stack_frame_preserves_clobber_range_when_only_local_arith():
    ir = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
declare void @ext_fn()
declare void @karyo.intrinsic.clobber_range(ptr, i64)

define i64 @preserve_clobber() {
entry:
  %frame = alloca [64 x i8], align 16
  store i64 12345, ptr %frame, align 8
  %diff = add i64 87960930156560, -87960930156544
  call void @ext_fn()
  call void @karyo.intrinsic.clobber_range(ptr %frame, i64 64)
  %v = load i64, ptr %frame, align 8
  %out = add i64 %v, %diff
  ret i64 %out
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930156544, i64 87960930222080, i64 87960930156544, i64 87960930156608, !"frame"}
""",
        arch="x86_64",
    )
    ir.run_passes([passes.LocalizeStackFrame, passes.O3])
    ok, err = ir.verify()
    assert ok, err
    txt = ir.text
    assert "ret i64 12361" not in txt, f"clobber_range was wrongly dropped and folded:\n{txt}"
    assert "call void @ext_fn()" in txt, txt
    after_ext = txt.split("call void @ext_fn()", 1)[1]
    assert "load i64" in after_ext, f"Expected load i64 from %frame to survive after @ext_fn:\n{txt}"


def test_localize_stack_frame_rewrites_stored_stack_va_and_zeroes_upper_growth_and_preserves_atomics_and_all_funcs():
    # (a) Store of a typed synthetic stack pointer constant into another constant-VA stack slot.
    ir_a = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define void @store_stack_va() {
entry:
  store ptr inttoptr (i64 87960930156544 to ptr), ptr addrspace(1) inttoptr (i64 87960930156552 to ptr addrspace(1)), align 8
  ret void
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930156544, i64 87960930222080, i64 0, i64 0, !""}
""",
        arch="x86_64",
    )
    ir_a.run_passes([passes.LocalizeStackFrame])
    ok, err = ir_a.verify()
    assert ok, err
    assert not any("store " in line and "87960930156544" in line for line in ir_a.text.splitlines()), (
        f"Raw stack VA constant remained as operand of store:\n{ir_a.text}"
    )

    # (b) Growing %karyo_local_frame upward must zero-initialize the upper region too.
    ir_b = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define i64 @grow_upper_zero_init() {
entry:
  %karyo_local_frame = alloca [32 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_local_frame, i8 0, i64 32, i1 false)
  %v = load i64, ptr addrspace(1) inttoptr (i64 87960930156608 to ptr addrspace(1)), align 8
  ret i64 %v
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930156544, i64 87960930222080, i64 87960930156544, i64 87960930156576, !"karyo_local_frame"}
""",
        arch="x86_64",
    )
    ir_b.run_passes([passes.LocalizeStackFrame])
    ok, err = ir_b.verify()
    assert ok, err
    zero_memset_lens = [
        int(m)
        for m in re.findall(
            r"@llvm\.memset\.p0\.i64\(ptr [^,]+, i8 0, i64 (\d+), i1 false\)",
            ir_b.text,
        )
    ]
    assert sum(zero_memset_lens) > 32, (
        f"Expected grown local_frame to zero-initialize upper region (>32 bytes), got {zero_memset_lens}:\n{ir_b.text}"
    )

    # (c) Atomic ordering on load/store must be preserved after localization.
    ir_c = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @preserve_atomic_load() {
entry:
  %v = load atomic i64, ptr addrspace(1) inttoptr (i64 87960930156544 to ptr addrspace(1)) seq_cst, align 8
  ret i64 %v
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930156544, i64 87960930222080, i64 0, i64 0, !""}
""",
        arch="x86_64",
    )
    ir_c.run_passes([passes.LocalizeStackFrame])
    ok, err = ir_c.verify()
    assert ok, err
    assert "load atomic" in ir_c.text and "seq_cst" in ir_c.text, (
        f"Atomic ordering was dropped during localization:\n{ir_c.text}"
    )

    # (d) All defined functions in the module must be localized, not just the first one.
    ir_d = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @f1() {
entry:
  %v1 = load i64, ptr addrspace(1) inttoptr (i64 87960930156544 to ptr addrspace(1)), align 8
  ret i64 %v1
}

define i64 @f2() {
entry:
  %v2 = load i64, ptr addrspace(1) inttoptr (i64 87960930156544 to ptr addrspace(1)), align 8
  ret i64 %v2
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930156544, i64 87960930222080, i64 0, i64 0, !""}
""",
        arch="x86_64",
    )
    ir_d.run_passes([passes.LocalizeStackFrame])
    ok, err = ir_d.verify()
    assert ok, err
    assert "inttoptr" not in ir_d.text and "addrspace(1)" not in ir_d.text, (
        f"Not all functions were localized:\n{ir_d.text}"
    )


def test_must_derive_from_alloca_rejects_loaded_offset_and_cyclic_phi():
    # (a) %off loaded from memory can cancel %fb or point into arbitrary target RAM -> must stay addrspace(1).
    ir_a = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @loaded_offset(ptr addrspace(1) %g) {
entry:
  %karyo_cstack_frame = alloca [128 x i8], align 16
  %fb = ptrtoint ptr %karyo_cstack_frame to i64
  %off = load i64, ptr addrspace(1) %g, align 8
  %addr = add i64 %fb, %off
  %p = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %p, align 8
  ret i64 %v
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930156544, i64 87960930222080, i64 87960930156544, i64 87960930156672, !"karyo_cstack_frame"}
""",
        arch="x86_64",
    )
    ir_a.run_passes([passes.LocalizeStackFrame])
    ok, err = ir_a.verify()
    assert ok, err
    assert "load i64, ptr addrspace(1) %p" in ir_a.text, (
        f"Load using loaded offset from %fb must remain addrspace(1):\n{ir_a.text}"
    )

    # (b) Mutual PHI cycle carrying a %non_base arm -> load through %P2 must stay addrspace(1).
    ir_b = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @cyclic_phi(i1 %cond, i1 %loop_cond, i64 %non_base) {
entry:
  %karyo_cstack_frame = alloca [128 x i8], align 16
  %fb = ptrtoint ptr %karyo_cstack_frame to i64
  br i1 %cond, label %b0, label %b1

b0:
  br label %b2

b1:
  %P1 = phi i64 [ %P2, %b2 ], [ %non_base, %entry ]
  br label %b2

b2:
  %P2 = phi i64 [ %P1, %b1 ], [ %fb, %b0 ]
  br i1 %loop_cond, label %b1, label %exit

exit:
  %p = inttoptr i64 %P2 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %p, align 8
  ret i64 %v
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930156544, i64 87960930222080, i64 87960930156544, i64 87960930156672, !"karyo_cstack_frame"}
""",
        arch="x86_64",
    )
    ir_b.run_passes([passes.LocalizeStackFrame])
    ok, err = ir_b.verify()
    assert ok, err
    assert "load i64, ptr addrspace(1) %p" in ir_b.text, (
        f"Load through mutual PHI cycle with non-base arm must remain addrspace(1):\n{ir_b.text}"
    )


def test_dead_alloca_stores_soundness_and_escaped_frame_dse():
    """DeadAllocaStores eliminates dead/overwritten stores on escaped frames while preserving live reads."""
    # Escaped alloca via ptrtoint stored to addrspace(1):
    # - 111 overwritten by 222 before aliasing load -> 111 removed, 222 preserved
    # - 333 before non-stack (inttoptr %arg) load -> removed (disjoint provenance), final 444 before ret -> removed
    # - 555 before external call / unreachable leaf -> preserved
    ir = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
declare void @ext_fn()

define i64 @dead_stores_escaped(i1 %cond, ptr addrspace(1) %gptr, i64 %arg) {
entry:
  %frame = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %frame, i64 0
  %p8 = getelementptr inbounds i8, ptr %frame, i64 8
  %pti = ptrtoint ptr %frame to i64
  store i64 %pti, ptr addrspace(1) %gptr, align 8

  store i64 111, ptr %p0, align 8
  store i64 222, ptr %p0, align 8
  %gv = load i64, ptr addrspace(1) %gptr, align 8
  %ap = inttoptr i64 %gv to ptr
  %av = load i64, ptr %ap, align 8

  store i64 333, ptr %p8, align 8
  %nonstk = inttoptr i64 %arg to ptr addrspace(1)
  %nv = load i64, ptr addrspace(1) %nonstk, align 8
  store i64 444, ptr %p8, align 8
  br i1 %cond, label %dead_ret, label %halt

dead_ret:
  %sum = add i64 %av, %nv
  ret i64 %sum

halt:
  store i64 555, ptr %p8, align 8
  unreachable
}
""",
        arch="x86_64",
    )
    ir.run_passes([passes.DeadAllocaStores])
    ok, err = ir.verify()
    assert ok, err
    assert "store i64 111" not in ir.text
    assert "store i64 333" not in ir.text
    assert "store i64 444" not in ir.text
    assert "store i64 222" in ir.text
    assert "store i64 555" in ir.text


def test_scalarize_allocas_escaped_cstack_default_vs_opt_in_and_param_validation():
    """Default ScalarizeAllocas fails closed on call-escaped ptrtoint; opt-in assume_isolated_slots=True splits disjoint slots."""
    spec = passes.ScalarizeAllocas(max_bytes=128, assume_isolated_slots=True)
    assert spec.to_pipeline_token() == "scalarize_allocas<max_bytes=128;assume_isolated_slots=1>"

    ir_text = """
declare void @ext(i32)

define i32 @x86_cstack_escaped_call(i32 %x) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i32
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i32 512
  store i32 %x, ptr %p200, align 4
  call void @ext(i32 %base)
  %v = load i32, ptr %p200, align 4
  ret i32 %v
}
"""
    # Default sound mode refuses to split when %base escapes to external call @ext.
    ir_default = LiftedIR.from_ir(ir_text, arch="x86", entry_va=0x00401000)
    ir_default.run_passes([passes.ScalarizeAllocas, passes.SROA, passes.DCE])
    ok, err = ir_default.verify()
    assert ok, err
    assert "load i32, ptr %p200" in ir_default.text, ir_default.text

    # Opt-in assume_isolated_slots=True splits %p200 into an unescaped slice so SROA promotes it.
    ir_optin = LiftedIR.from_ir(ir_text, arch="x86", entry_va=0x00401000)
    ir_optin.run_passes([passes.ScalarizeAllocas(assume_isolated_slots=True), passes.SROA, passes.DCE])
    ok, err = ir_optin.verify()
    assert ok, err
    assert "load i32" not in ir_optin.text, ir_optin.text
    assert "ret i32 %x" in ir_optin.text, ir_optin.text
    assert "call void @ext(i32 %base)" in ir_optin.text, ir_optin.text

    # Invalid parameter value must raise an error.
    with pytest.raises((ValueError, RuntimeError)):
        ir_optin.run_passes("scalarize_allocas<assume_isolated_slots=2>")


