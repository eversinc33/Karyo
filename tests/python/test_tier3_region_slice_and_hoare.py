"""Tests for native LLVM IR region slicing (`LiftedIR.extract_region`) and
greatest-fixpoint Hoare loop-invariant proving (`LiftedIR.prove_loop_invariants` / `passes.ProveLoopInvariants`).
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import karyo
from karyo import passes, smt


def test_extract_region_single_block_loop_live_outs_and_taint() -> None:
    ir_text = """
@g_ro = internal constant i64 77, align 8
declare i64 @karyo.x86.rdtsc() #0
declare i64 @llvm.fshl.i64(i64, i64, i64)

define i64 @sub_140001000(i64 %a, ptr %buf, i1 %flag) {
entry:
  %seed = add i64 %a, 11
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %body ]
  %acc = phi i64 [ %seed, %entry ], [ %acc.next, %body ]
  %t = call i64 @karyo.x86.rdtsc(), !karyo.va !0
  %rot = call i64 @llvm.fshl.i64(i64 %acc, i64 %t, i64 5)
  %gv = load i64, ptr @g_ro, align 8
  %lv = load i64, ptr %buf, align 8
  %c = call i64 @callee_def(i64 %rot)
  %mix = xor i64 %c, %gv
  %val = add i64 %mix, %lv
  br i1 %flag, label %body, label %exit

body:
  %acc.next = add i64 %val, 9
  %i.next = add i64 %i, 1
  %cont = icmp ult i64 %i.next, 8
  br i1 %cont, label %loop, label %after

after:
  ret i64 %acc.next

exit:
  ret i64 %val
}

define internal i64 @callee_def(i64 noundef %x) #1 {
entry:
  %y = add i64 %x, 3
  ret i64 %y
}

attributes #0 = { nounwind willreturn memory(inaccessiblemem: readwrite) }
attributes #1 = { nounwind willreturn memory(none) }
!0 = !{i64 5368713232}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    orig_text = ir.text

    # 1. Single-block slice.
    single = ir.extract_region(["body"])
    ok, err = single.verify()
    assert ok, err
    assert ir.text == orig_text
    assert single._project is None
    assert "__karyo_region_exit." in single.text

    # 2. 2-block loop slice with live-out anchoring surviving -O2.
    sliced = ir.extract_region(["loop", "body"])
    ok, err = sliced.verify()
    assert ok, err
    assert "declare i64 @callee_def(i64)" in sliced.text
    assert "define internal i64 @callee_def" not in sliced.text
    assert "@karyo.x86.rdtsc()" in sliced.text
    assert "@llvm.fshl.i64" in sliced.text
    assert "@g_ro = external constant i64" in sliced.text
    assert "!karyo.va" in sliced.text
    # No optimistic attrs on live-in parameters.
    header_line = [ln for ln in sliced.text.splitlines() if ln.startswith("define void @")][0]
    for bad_attr in ("noalias", "noundef", "nonnull", "dereferenceable", "readonly"):
        assert bad_attr not in header_line, header_line

    sliced.run_passes(passes.O2)
    ok, err = sliced.verify()
    assert ok, err
    assert "__karyo_region_exit." in sliced.text

    # 3. `capture_live_outs=False` drops exit sinks.
    no_lo = ir.extract_region(["loop", "body"], capture_live_outs=False)
    ok, err = no_lo.verify()
    assert ok, err
    assert "__karyo_region_exit." not in no_lo.text
    assert "region.exit:" in no_lo.text

    # 4. `!karyo.preview_stubbed` taint propagates across `extract_region`.
    tainted_ir = karyo.module_from_ir(
        """
declare void @karyo.jump_indirect(i64, i64, i64)
define i64 @sub_140001000(i64 %x) {
entry:
  br label %b1
b1:
  %y = add i64 %x, 1
  br label %b2
b2:
  call void @karyo.jump_indirect(i64 %y, i64 5368713232, i64 1)
  unreachable
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    assert tainted_ir.stub_open_sites_for_preview() == 1
    assert "!karyo.preview_stubbed" in tainted_ir.text
    tainted_slice = tainted_ir.extract_region(["b1"])
    assert "!karyo.preview_stubbed" in tainted_slice.text
    with pytest.raises(RuntimeError, match="preview-stubbed"):
        tainted_slice.emit_coff()


def test_extract_region_multi_preheader_trampoline_and_errors() -> None:
    ir = karyo.module_from_ir(
        """
define i64 @multi_pre(i1 %c, i64 %a, i64 %b) {
entry:
  br i1 %c, label %p0, label %p1
p0:
  %a1 = add i64 %a, 1
  br label %hdr
p1:
  %b1 = add i64 %b, 2
  br label %hdr
hdr:
  %p = phi i64 [ %a1, %p0 ], [ %b1, %p1 ], [ %p.next, %hdr ]
  %p.next = add i64 %p, 3
  br i1 %c, label %hdr, label %exit
exit:
  ret i64 %p.next
}
""",
        arch="x86_64",
    )
    sliced = ir.extract_region(["hdr"])
    ok, err = sliced.verify()
    assert ok, err
    assert "__karyo_entry_edge" in sliced.text
    assert "region.in.0" in sliced.text
    assert "region.in.1" in sliced.text

    # Error handling: bare str, empty list, unknown block, duplicate block, irreducible, disconnected.
    with pytest.raises(TypeError):
        ir.extract_region("hdr")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        ir.extract_region([])
    with pytest.raises(RuntimeError):
        ir.extract_region(["nonexistent"])
    with pytest.raises(RuntimeError):
        ir.extract_region(["hdr", "hdr"])
    with pytest.raises(RuntimeError):
        ir.extract_region(["entry", "exit"])

    irred = karyo.module_from_ir(
        """
define i64 @irred(i1 %c) {
entry:
  br i1 %c, label %a, label %b
a:
  br i1 %c, label %b, label %exit
b:
  br i1 %c, label %a, label %exit
exit:
  ret i64 0
}
""",
        arch="x86_64",
    )
    with pytest.raises(RuntimeError):
        irred.extract_region(["a", "b"])
    with pytest.raises(RuntimeError):
        irred.extract_region(["a", "b"], entry_block="a")


def test_prove_loop_invariants_circular_2phi_and_3phi_verified_with_bitwuzla() -> None:
    # 2-PHI circular symbolic-coupled invariant where -O3 / IPSCCP cannot fold them.
    ir2_text = """
define i64 @circ2(i64 %n, i64 %x) {
entry:
  %bound = and i64 %n, 3
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = phi i64 [ 305419896, %entry ], [ %p.next, %loop ]
  %q = phi i64 [ 2596069104, %entry ], [ %q.next, %loop ]
  %xp = add i64 %x, %p
  %xc1 = add i64 %x, 305419896
  %mask_p = xor i64 %xp, %xc1
  %q.next = xor i64 %q, %mask_p
  %xq = add i64 %x, %q
  %xc2 = add i64 %x, 2596069104
  %mask_q = xor i64 %xq, %xc2
  %p.next = xor i64 %p, %mask_q
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %bound
  br i1 %c, label %loop, label %exit

exit:
  %r0 = xor i64 %p, %q
  %r1 = add i64 %r0, %x
  ret i64 %r1
}
"""
    ir2_orig = karyo.module_from_ir(ir2_text, arch="x86_64")
    # Confirm stock -O3 cannot fold the circular symbolic-coupled PHIs!
    ir2_o3 = ir2_orig.clone()
    ir2_o3.run_passes(passes.O3)
    assert "phi i64" in ir2_o3.text

    ir2_opt = ir2_orig.clone()
    assert ir2_opt.prove_loop_invariants() == 2
    ok, err = ir2_opt.verify()
    assert ok, err
    ir2_opt.run_passes([passes.InstCombine, passes.DCE])
    assert "%p = phi" not in ir2_opt.text
    assert "%q = phi" not in ir2_opt.text

    proof2 = smt.verify_equiv(ir2_orig, ir2_opt, fuzz_rounds=32, max_loop_iters=4)
    assert proof2.equivalent, proof2.reason

    # 3-PHI circular symbolic-coupled invariant.
    ir3_text = """
define i64 @circ3(i64 %n, i64 %x) {
entry:
  %bound = and i64 %n, 3
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %a = phi i64 [ 17, %entry ], [ %a.next, %loop ]
  %b = phi i64 [ 31, %entry ], [ %b.next, %loop ]
  %c = phi i64 [ 48, %entry ], [ %c.next, %loop ]
  %xa = add i64 %x, %a
  %xb = add i64 %x, %b
  %xc = add i64 %x, %c
  %k_a = add i64 %x, 17
  %k_b = add i64 %x, 31
  %k_c = add i64 %x, 48
  %da = xor i64 %xa, %k_a
  %db = xor i64 %xb, %k_b
  %dc = xor i64 %xc, %k_c
  %b.next = xor i64 %b, %da
  %c.next = xor i64 %c, %db
  %a.next = xor i64 %a, %dc
  %i.next = add i64 %i, 1
  %cond = icmp ult i64 %i.next, %bound
  br i1 %cond, label %loop, label %exit

exit:
  %s0 = add i64 %a, %b
  %s1 = add i64 %s0, %c
  %s2 = xor i64 %s1, %x
  ret i64 %s2
}
"""
    ir3_orig = karyo.module_from_ir(ir3_text, arch="x86_64")
    ir3_o3 = ir3_orig.clone()
    ir3_o3.run_passes(passes.O3)
    assert "phi i64" in ir3_o3.text

    ir3_opt = ir3_orig.clone()
    assert ir3_opt.prove_loop_invariants() == 3
    ok, err = ir3_opt.verify()
    assert ok, err
    ir3_opt.run_passes([passes.InstCombine, passes.DCE])
    proof3 = smt.verify_equiv(ir3_orig, ir3_opt, fuzz_rounds=32, max_loop_iters=4)
    assert proof3.equivalent, proof3.reason


def test_prove_loop_invariants_conditional_backedge_dominating_nonconst_and_shrinking() -> None:
    # 1. Conditional-backedge-guarded invariant (stay-in-loop condition restores constant; exit takes other value).
    cond_ir = karyo.module_from_ir(
        """
define i64 @cond_guard(i64 %n, i1 %ext_flag) {
entry:
  %bound = and i64 %n, 3
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %stay ]
  %state = phi i64 [ 55, %entry ], [ %state.next, %stay ]
  %is55 = icmp eq i64 %state, 55
  %raw = select i1 %ext_flag, i64 55, i64 99
  %stay_cond = and i1 %is55, %ext_flag
  br i1 %stay_cond, label %stay, label %exit

stay:
  ; Only reachable when `%ext_flag == true` and `%state == 55`, so `%raw == 55`!
  %state.next = add i64 %raw, 0
  %i.next = add i64 %i, 1
  %cont = icmp ult i64 %i.next, %bound
  br i1 %cont, label %loop, label %exit

exit:
  %out = phi i64 [ %raw, %loop ], [ %state.next, %stay ]
  ret i64 %out
}
""",
        arch="x86_64",
    )
    cond_orig = cond_ir.clone()
    assert cond_ir.prove_loop_invariants() == 1
    ok, err = cond_ir.verify()
    assert ok, err
    assert "%state = phi" not in cond_ir.text
    proof = smt.verify_equiv(cond_orig, cond_ir, fuzz_rounds=32, max_loop_iters=4)
    assert proof.equivalent, proof.reason

    # 2. Dominating non-constant (`ptrtoint %karyo_cstack` + `noundef` arg) + greatest-fixpoint shrinking.
    shrink_ir = karyo.module_from_ir(
        """
define i64 @shrink_dom(i64 noundef %k, i64 %n) {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %karyo_cstack_base = ptrtoint ptr %karyo_cstack to i64
  br label %loop

loop:
  %cnt = phi i64 [ 0, %entry ], [ %cnt.next, %loop ]
  %dep = phi i64 [ 10, %entry ], [ %dep.next, %loop ]
  %sp = phi i64 [ %karyo_cstack_base, %entry ], [ %sp.next, %loop ]
  %kv = phi i64 [ %k, %entry ], [ %kv.next, %loop ]
  %cnt.next = add i64 %cnt, 1
  %dep.next = add i64 %dep, %cnt
  %sp.tmp = add i64 %sp, 32
  %sp.next = sub i64 %sp.tmp, 32
  %kv.tmp = xor i64 %kv, 12345
  %kv.next = xor i64 %kv.tmp, 12345
  %cond = icmp ult i64 %cnt.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  %s0 = add i64 %sp, %kv
  %s1 = add i64 %s0, %dep
  ret i64 %s1
}
""",
        arch="x86_64",
    )
    # Needs 2 shrinking steps ({cnt,dep,sp,kv} -> {dep,sp,kv} -> {sp,kv}); max_iters=1 MUST commit 0!
    assert shrink_ir.clone().prove_loop_invariants(max_iters=1) == 0
    assert shrink_ir.prove_loop_invariants(max_iters=8) == 2
    assert "%sp = phi" not in shrink_ir.text
    assert "%kv = phi" not in shrink_ir.text
    assert "%cnt = phi" in shrink_ir.text
    assert "%dep = phi" in shrink_ir.text


def test_prove_loop_invariants_passspec_pipeline_overlay_nested_and_reentrancy(tmp_path: Path) -> None:
    assert passes.ProveLoopInvariants.to_pipeline_token() == "prove_loop_invariants"
    assert (
        passes.ProveLoopInvariants(max_loop_blocks=16, max_iters=8).to_pipeline_token()
        == "prove_loop_invariants<max_loop_blocks=16;max_iters=8>"
    )

    ov = karyo.OverlayMap()
    ov.add_const(0x140005000, struct.pack("<Q", 0x1122334455667788), "key")

    nested_ir = karyo.module_from_ir(
        """
define i64 @nested_ov(i64 %n, i64 %m) {
entry:
  br label %outer

outer:
  %oi = phi i64 [ 0, %entry ], [ %oi.next, %outer_latch ]
  %op = phi i64 [ 1234605616436508552, %entry ], [ %op.next, %outer_latch ]
  br label %inner

inner:
  %ii = phi i64 [ 0, %outer ], [ %ii.next, %inner ]
  %ip = phi i64 [ %op, %outer ], [ %ip.next, %inner ]
  %tbl = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %diff = xor i64 %ip, %tbl
  %ip.next = add i64 %diff, 1234605616436508552
  %ii.next = add i64 %ii, 1
  %ic = icmp ult i64 %ii.next, %m
  br i1 %ic, label %inner, label %outer_latch

outer_latch:
  %op.tmp = xor i64 %op, 99
  %op.next = xor i64 %op.tmp, 99
  %oi.next = add i64 %oi, 1
  %oc = icmp ult i64 %oi.next, %n
  br i1 %oc, label %outer, label %exit

exit:
  %res = add i64 %op, %ip
  ret i64 %res
}
""",
        arch="x86_64",
    )

    # Without overlay: outer `%op` proves, inner `%ip` cannot prove without `%tbl` constant.
    assert nested_ir.clone().prove_loop_invariants() == 1

    # 1. NewPM PassSpec invocation.
    ir_npm = nested_ir.clone()
    ir_npm.run_passes([passes.ProveLoopInvariants(max_loop_blocks=16, max_iters=8)], overlay=ov)
    ok, err = ir_npm.verify()
    assert ok, err
    assert "%op = phi" not in ir_npm.text
    assert "%ip = phi" not in ir_npm.text

    # 2. Custom pipeline parameter (sequence of PassSpec) & re-entrancy guard.
    ir_custom = nested_ir.clone()
    assert ir_custom.prove_loop_invariants([passes.OverlayFold, passes.InstCombine], overlay=ov) == 2

    # Re-entrancy guard: passing ProveLoopInvariants inside probe pipeline must not recurse infinitely!
    ir_re = nested_ir.clone()
    assert ir_re.prove_loop_invariants([passes.ProveLoopInvariants]) == 0

    # 3. Verify workspace sync when bound to a Project.
    code = bytes([0x48, 0x89, 0xC8, 0xC3])
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "ws.karyo")
    fn = proj.func(0x140001000)
    with proj.experiment("hoare_sync") as exp:
        bound = fn.replace_ir(nested_ir)
        v_before = bound._version
        assert bound.prove_loop_invariants(overlay=ov) == 2
        assert bound._version == v_before + 1
        reloaded = fn.load_ir()
        assert reloaded is not None
        assert "%op = phi" not in reloaded.text
        assert "%ip = phi" not in reloaded.text
        exp.commit("proved loop invariants")


def test_prove_loop_invariants_adversarial_soundness() -> None:
    # 1. Irreducible 2-entry loop -> 0 proved.
    irred = karyo.module_from_ir(
        """
define i64 @irred(i1 %c) {
entry:
  br i1 %c, label %a, label %b
a:
  %pa = phi i64 [ 7, %entry ], [ %pb, %b ]
  br i1 %c, label %b, label %exit
b:
  %pb = phi i64 [ 7, %entry ], [ %pa, %a ]
  br i1 %c, label %a, label %exit
exit:
  %r = phi i64 [ %pa, %a ], [ %pb, %b ]
  ret i64 %r
}
""",
        arch="x86_64",
    )
    assert irred.prove_loop_invariants() == 0

    # 2. Real loop counter -> 0 proved.
    counter = karyo.module_from_ir(
        """
define i64 @counter(i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %i
}
""",
        arch="x86_64",
    )
    assert counter.prove_loop_invariants() == 0

    # 3. Un-frozen non-`noundef` Argument `%arg` -> Alive2 undef/poison counterexample -> 0 proved!
    undef_arg = karyo.module_from_ir(
        """
define i64 @undef_arg(i64 %arg, i1 %c) {
entry:
  br label %loop
loop:
  %p = phi i64 [ %arg, %entry ], [ %next, %loop ]
  %eq = icmp eq i64 %p, %arg
  %next = select i1 %eq, i64 %p, i64 42
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
""",
        arch="x86_64",
    )
    assert undef_arg.prove_loop_invariants() == 0

    # 4. Loop mutating memory where PHI loads from memory initialized in preheader -> 0 proved!
    mem_mut = karyo.module_from_ir(
        """
define i64 @mem_mut(i1 %c) {
entry:
  %slot = alloca i64, align 8
  store i64 42, ptr %slot, align 8
  br label %loop
loop:
  %p = phi i64 [ 42, %entry ], [ %v, %loop ]
  %v = load i64, ptr %slot, align 8
  store i64 99, ptr %slot, align 8
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
""",
        arch="x86_64",
    )
    assert mem_mut.prove_loop_invariants() == 0

    # 4b. `freeze(poison)` inside loop body must NOT be refined to 0 -> 0 proved!
    freeze_poison = karyo.module_from_ir(
        """
declare void @observe(i64)
define i64 @freeze_multi_use(i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = phi i64 [ 0, %entry ], [ %next, %loop ]
  %bad = shl i64 %p, 64
  %next = freeze i64 %bad
  call void @observe(i64 %next)
  call void @observe(i64 %p)
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
""",
        arch="x86_64",
    )
    assert freeze_poison.prove_loop_invariants() == 0

    # 5. Overlay clobbered BEFORE loop or AFTER load inside loop -> 0 proved!
    ov = karyo.OverlayMap()
    ov.add_const(0x140005000, struct.pack("<Q", 42), "ro")
    ov_clob = karyo.module_from_ir(
        """
define i64 @ov_post_store(i1 %c) {
entry:
  br label %loop
loop:
  %p = phi i64 [ 42, %entry ], [ %v, %loop ]
  %v = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  store i64 999, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
""",
        arch="x86_64",
    )
    assert ov_clob.prove_loop_invariants(overlay=ov) == 0

    # 6. `max_loop_blocks` cap respected.
    two_blk = karyo.module_from_ir(
        """
define i64 @two_blk(i1 %c) {
entry:
  br label %h
h:
  %p = phi i64 [ 9, %entry ], [ %p.next, %b ]
  br label %b
b:
  %p.tmp = xor i64 %p, 3
  %p.next = xor i64 %p.tmp, 3
  br i1 %c, label %h, label %exit
exit:
  ret i64 %p
}
""",
        arch="x86_64",
    )
    assert two_blk.prove_loop_invariants(max_loop_blocks=1) == 0
    assert two_blk.prove_loop_invariants(max_loop_blocks=2) == 1


def test_adversarial_review_regressions_metadata_alias_musttail_freeze_and_x86() -> None:
    # 1. Global-referencing metadata (`!callees` / `!custom`), mismatched-type GlobalAlias, and `musttail`.
    md_ir = karyo.module_from_ir(
        """
@g = global i64 7
declare void @t1()
declare void @t2()
declare i64 @tail_callee(i64, i64)

define i64 @main_fn(i64 %a, i64 %b, ptr %fp) {
entry:
  br label %body
body:
  call void %fp(), !callees !0
  %x = add i64 %a, 1, !custom !1
  %y = call i64 @fn_alias()
  %z = add i64 %x, %y
  %r = musttail call i64 @tail_callee(i64 %z, i64 %b)
  ret i64 %r
}

define i64 @helper_2args(i32 signext %a, ptr byval(i64) %b) {
entry:
  ret i64 0
}

@fn_alias = alias i64 (), ptr @helper_2args

!0 = !{ptr @t1, ptr @t2}
!1 = !{ptr @g}
""",
        arch="x86_64",
    )
    sliced = md_ir.extract_region(["body"])
    ok, err = sliced.verify()
    assert ok, err
    assert "!callees" not in sliced.text
    assert "!custom" not in sliced.text
    assert "musttail" not in sliced.text

    # 2. Inner-loop `freeze(poison)` must not be hoisted/CSEd under `default<O2>`.
    inner_fr = karyo.module_from_ir(
        """
declare void @observe(i64)
define i64 @inner_loop_freeze_hoist(i64 %n) {
entry:
  br label %outer
outer:
  %op = phi i64 [ 0, %entry ], [ %op.next, %outer_latch ]
  br label %inner
inner:
  %ii = phi i64 [ 0, %outer ], [ %ii.next, %inner ]
  %prev = phi i64 [ 0, %outer ], [ %fr, %inner ]
  %bad = shl i64 1, 64
  %fr = freeze i64 %bad
  %ii.next = add i64 %ii, 1
  %ic = icmp ult i64 %ii.next, 2
  br i1 %ic, label %inner, label %outer_latch
outer_latch:
  %diff = xor i64 %prev, %fr
  call void @observe(i64 %diff)
  call void @observe(i64 %op)
  %op.next = add i64 %op, %diff
  %oc = icmp ult i64 %op, %n
  br i1 %oc, label %outer, label %exit
exit:
  ret i64 %op
}
""",
        arch="x86_64",
    )
    assert inner_fr.prove_loop_invariants(passes.O2) == 0

    # 3. Stale TargetWriteSummary + in-loop inductive-constant store under `trust_const=1`.
    ov = karyo.OverlayMap().add_const(0x140005000, struct.pack("<Q", 42), "ro")
    intra_store = karyo.module_from_ir(
        """
define i64 @intra_const_store(i1 %c) {
entry:
  br label %loop
loop:
  %idx = phi i64 [ 0, %entry ], [ %idx, %loop ]
  %p = phi i64 [ 42, %entry ], [ %v, %loop ]
  %v = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %addr = add i64 5368729600, %idx
  %wp = inttoptr i64 %addr to ptr addrspace(1)
  store i64 999, ptr addrspace(1) %wp, align 8
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
""",
        arch="x86_64",
    )
    assert (
        intra_store.prove_loop_invariants(
            [passes.OverlayFold(trust_const=True), passes.InstCombine], overlay=ov
        )
        == 1
    )
    assert "%p = phi" in intra_store.text

    # 4. x86-32 wraparound store clobbering VA 0x0 fails closed.
    ov32 = karyo.OverlayMap().add_const(0, struct.pack("<I", 42), "zero_page")
    x86_wrap = karyo.module_from_ir(
        """
define i32 @x86_wrap(i1 %c) {
entry:
  br label %loop
loop:
  %p = phi i32 [ 42, %entry ], [ %v, %loop ]
  %v = load i32, ptr addrspace(1) inttoptr (i32 0 to ptr addrspace(1)), align 1
  store i32 999, ptr addrspace(1) inttoptr (i32 -2 to ptr addrspace(1)), align 1
  br i1 %c, label %loop, label %exit
exit:
  ret i32 %p
}
""",
        arch="x86",
    )
    assert x86_wrap.prove_loop_invariants([passes.OverlayFold(trust_const=True)], overlay=ov32) == 0
