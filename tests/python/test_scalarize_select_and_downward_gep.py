"""Tests for downward dynamic GEP clamping and 2-arm select-ptr lowering in scalarize_allocas."""

from __future__ import annotations

from karyo import LiftedIR, passes, smt

_WIN64_HEADER = """\
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"
"""

_WIN32_HEADER = """\
target datalayout = "e-m:x-p:32:32-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:32-n8:16:32-a:0:32-S32"
target triple = "i386-pc-windows-msvc"
"""


def test_downward_dynamic_gep_splits_above_hi_excl_and_blocks_below() -> None:
    """Downward dynamic GEP with raw_smin < 0 blocks [0, hi_excl) and splits disjoint slots >= hi_excl."""
    ir_text = (
        _WIN64_HEADER
        + """
declare void @ext_call(i64)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define i64 @downward_gep_cstack(i64 %x, i64 %hi_val, i64 %lo_val) {
entry:
  %karyo_cstack = alloca [65576 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65576, i1 false)
  %base = ptrtoint ptr %karyo_cstack to i64
  %sh = shl i64 %x, 3
  %m = and i64 %sh, 4294967288
  %dyn_off = sub i64 64096, %m
  %pdyn = getelementptr i8, ptr %karyo_cstack, i64 %dyn_off
  store i64 777, ptr %pdyn, align 1
  %p_below = getelementptr inbounds i8, ptr %karyo_cstack, i64 64000
  %p_above = getelementptr inbounds i8, ptr %karyo_cstack, i64 64104
  %p_top = getelementptr inbounds i8, ptr %karyo_cstack, i64 65424
  store i64 %lo_val, ptr %p_below, align 8
  store i64 %hi_val, ptr %p_above, align 8
  store i64 1234, ptr %p_top, align 8
  call void @ext_call(i64 %base)
  %v_below = load i64, ptr %p_below, align 8
  %v_above = load i64, ptr %p_above, align 8
  %v_top = load i64, ptr %p_top, align 8
  %s1 = add i64 %v_below, %v_above
  %s2 = add i64 %s1, %v_top
  ret i64 %s2
}
"""
    )
    ir = LiftedIR.from_ir(ir_text, arch="x86_64")
    ir.run_passes([passes.ScalarizeAllocas(assume_isolated_slots=True)])
    ok, err = ir.verify()
    assert ok, err
    assert "karyo_slice" in ir.text, ir.text
    assert "i64 64104" not in ir.text, ir.text
    assert "i64 65424" not in ir.text, ir.text
    assert "i64 64000" in ir.text, ir.text

    ir.run_passes([passes.SROA, passes.InstCombine, passes.DCE])
    ok, err = ir.verify()
    assert ok, err
    assert ir.text.count("load i64") == 1, ir.text
    assert "load i64, ptr %p_below" in ir.text, ir.text
    assert "1234" in ir.text, ir.text
    assert "call void @ext_call(i64 %base)" in ir.text, ir.text


def test_downward_dynamic_gep_past_end_sign_wrap_and_strictly_negative() -> None:
    """Past-end and sign-wrapped GEPs fail closed; strictly negative (hi_excl <= 0) splits disjoint slots idempotently."""
    ir_past_end = (
        _WIN64_HEADER
        + """
declare void @ext_call(i64)

define i64 @past_end_dyn_gep(i64 %x, i64 %v) {
entry:
  %karyo_cstack = alloca [65576 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %m = and i64 %x, 255
  %dyn_off = add i64 %m, 65400
  %pdyn = getelementptr i8, ptr %karyo_cstack, i64 %dyn_off
  store i64 7, ptr %pdyn, align 1
  %p_safe = getelementptr inbounds i8, ptr %karyo_cstack, i64 64
  store i64 %v, ptr %p_safe, align 8
  call void @ext_call(i64 %base)
  %r = load i64, ptr %p_safe, align 8
  ret i64 %r
}
"""
    )
    mod_past = LiftedIR.from_ir(ir_past_end, arch="x86_64")
    mod_past.run_passes([passes.ScalarizeAllocas(assume_isolated_slots=True)])
    ok, err = mod_past.verify()
    assert ok, err
    assert "karyo_slice" not in mod_past.text, mod_past.text
    assert "i64 64" in mod_past.text, mod_past.text

    ir_sign_wrap = (
        _WIN64_HEADER
        + """
declare void @ext_call(i64)

define i64 @sign_wrapped_dyn_gep(i64 %x, i64 %v) {
entry:
  %karyo_cstack = alloca [65576 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %m = and i64 %x, 9223372036854775807
  %dyn_off = add i64 %m, 64096
  %pdyn = getelementptr i8, ptr %karyo_cstack, i64 %dyn_off
  store i64 7, ptr %pdyn, align 1
  %p_safe = getelementptr inbounds i8, ptr %karyo_cstack, i64 65424
  store i64 %v, ptr %p_safe, align 8
  call void @ext_call(i64 %base)
  %r = load i64, ptr %p_safe, align 8
  ret i64 %r
}
"""
    )
    mod_wrap = LiftedIR.from_ir(ir_sign_wrap, arch="x86_64")
    mod_wrap.run_passes([passes.ScalarizeAllocas(assume_isolated_slots=True)])
    ok, err = mod_wrap.verify()
    assert ok, err
    assert "karyo_slice" not in mod_wrap.text, mod_wrap.text
    assert "i64 65424" in mod_wrap.text, mod_wrap.text

    # Strictly negative dynamic GEP (hi_excl = -16 + 8 = -8 <= 0): leaves %buf and negative store
    # intact, splits disjoint in-bounds slot [128, 136), and converges on a second pass.
    ir_strict_neg = (
        _WIN64_HEADER
        + """
define i64 @strictly_negative_dyn_gep(i64 %x, i64 %v) {
entry:
  %buf = alloca [256 x i8], align 16
  %m = and i64 %x, 63
  %neg_off = sub i64 -16, %m
  %pdyn = getelementptr i8, ptr %buf, i64 %neg_off
  store i64 7, ptr %pdyn, align 1
  %p128 = getelementptr inbounds i8, ptr %buf, i64 128
  store i64 %v, ptr %p128, align 8
  %r = load i64, ptr %p128, align 8
  ret i64 %r
}
"""
    )
    mod_neg = LiftedIR.from_ir(ir_strict_neg, arch="x86_64")
    mod_neg.run_passes([passes.ScalarizeAllocas])
    ok, err = mod_neg.verify()
    assert ok, err
    assert "karyo_slice" in mod_neg.text, mod_neg.text
    assert "%buf = alloca [256 x i8]" in mod_neg.text, mod_neg.text
    assert "store i64 7, ptr %pdyn" in mod_neg.text, mod_neg.text
    before = mod_neg.text
    mod_neg.run_passes([passes.ScalarizeAllocas])
    assert mod_neg.text == before, mod_neg.text


def test_select_ptr_unescaped_forms_promote_to_ssa_smt_verified() -> None:
    """Unescaped select-ptr, GEP-with-select-index, two-alloca select, mixed-width, and <2 x i64> lower soundly."""
    # 1. Direct select ptr load & store on one unescaped aggregate alloca.
    ir_text = (
        _WIN64_HEADER
        + """
define i64 @unescaped_select_load_store(i1 noundef %c, i64 %a, i64 %b, i64 %v) {
entry:
  %buf = alloca [512 x i8], align 16
  %slot_a = getelementptr inbounds i8, ptr %buf, i64 64
  %slot_b = getelementptr inbounds i8, ptr %buf, i64 128
  store i64 %a, ptr %slot_a, align 8
  store i64 %b, ptr %slot_b, align 8
  %sel_st = select i1 %c, ptr %slot_a, ptr %slot_b
  store i64 %v, ptr %sel_st, align 8
  %sel_ld = select i1 %c, ptr %slot_b, ptr %slot_a
  %ld_sel = load i64, ptr %sel_ld, align 8
  %ra = load i64, ptr %slot_a, align 8
  %rb = load i64, ptr %slot_b, align 8
  %s1 = add i64 %ra, %rb
  %s2 = add i64 %s1, %ld_sel
  ret i64 %s2
}
"""
    )
    orig = LiftedIR.from_ir(ir_text, arch="x86_64")
    opt = LiftedIR.from_ir(ir_text, arch="x86_64")
    opt.run_passes([passes.ScalarizeAllocas, passes.SROA, passes.InstCombine, passes.DCE])
    ok, err = opt.verify()
    assert ok, err
    assert "load " not in opt.text, opt.text
    assert "store " not in opt.text, opt.text
    assert "select i1 %c, ptr" not in opt.text, opt.text
    eq = smt.verify_equiv(orig, opt, timeout_ms=10000)
    assert eq.equivalent, eq.reason

    # 2. GEP with select integer index: `getelementptr i8, ptr %buf, i64 (select i1 %c, i64 0, i64 8)`.
    ir_gep_isel = (
        _WIN64_HEADER
        + """
define i64 @gep_select_index_load_store(i1 noundef %c, i64 %a, i64 %b, i64 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 %a, ptr %p0, align 8
  store i64 %b, ptr %p8, align 8
  %off_st = select i1 %c, i64 0, i64 8
  %ptr_st = getelementptr inbounds i8, ptr %buf, i64 %off_st
  store i64 %v, ptr %ptr_st, align 8
  %off_ld = select i1 %c, i64 8, i64 0
  %ptr_ld = getelementptr inbounds i8, ptr %buf, i64 %off_ld
  %lv = load i64, ptr %ptr_ld, align 8
  %r0 = load i64, ptr %p0, align 8
  %r8 = load i64, ptr %p8, align 8
  %s1 = add i64 %r0, %r8
  %s2 = add i64 %s1, %lv
  ret i64 %s2
}
"""
    )
    orig_gi = LiftedIR.from_ir(ir_gep_isel, arch="x86_64")
    opt_gi = LiftedIR.from_ir(ir_gep_isel, arch="x86_64")
    opt_gi.run_passes([passes.ScalarizeAllocas, passes.SROA, passes.InstCombine, passes.DCE])
    ok, err = opt_gi.verify()
    assert ok, err
    assert "load " not in opt_gi.text, opt_gi.text
    assert "store " not in opt_gi.text, opt_gi.text
    eq_gi = smt.verify_equiv(orig_gi, opt_gi, timeout_ms=10000)
    assert eq_gi.equivalent, eq_gi.reason

    # 3. Two distinct unescaped allocas: `select i1 %c, ptr %a, ptr %b`.
    ir_two_allocas = (
        _WIN64_HEADER
        + """
define i64 @select_two_distinct_allocas(i1 noundef %c, i64 %va, i64 %vb, i64 %v) {
entry:
  %a = alloca i64, align 8
  %b = alloca i64, align 8
  store i64 %va, ptr %a, align 8
  store i64 %vb, ptr %b, align 8
  %sel_st = select i1 %c, ptr %a, ptr %b
  store i64 %v, ptr %sel_st, align 8
  %sel_ld = select i1 %c, ptr %b, ptr %a
  %lv = load i64, ptr %sel_ld, align 8
  %ra = load i64, ptr %a, align 8
  %rb = load i64, ptr %b, align 8
  %s1 = add i64 %ra, %rb
  %s2 = add i64 %s1, %lv
  ret i64 %s2
}
"""
    )
    orig_2a = LiftedIR.from_ir(ir_two_allocas, arch="x86_64")
    opt_2a = LiftedIR.from_ir(ir_two_allocas, arch="x86_64")
    opt_2a.run_passes([passes.ScalarizeAllocas, passes.SROA, passes.InstCombine, passes.DCE])
    ok, err = opt_2a.verify()
    assert ok, err
    assert "load " not in opt_2a.text, opt_2a.text
    assert "store " not in opt_2a.text, opt_2a.text
    eq_2a = smt.verify_equiv(orig_2a, opt_2a, timeout_ms=10000)
    assert eq_2a.equivalent, eq_2a.reason

    # 4. Mixed-width partial-poison safety: byte-wise RMW preserves defined sub-bytes when the other
    # half of the unchosen arm is uninitialized.
    ir_mixed = (
        _WIN64_HEADER
        + """
define i64 @mixed_width_partial_poison_safe(i1 noundef %c, i32 %x, i64 %y, i64 %v, i32 %z) {
entry:
  %buf = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p4 = getelementptr inbounds i8, ptr %buf, i64 4
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i32 %x, ptr %p0, align 4
  store i64 %y, ptr %p8, align 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  store i32 %z, ptr %p4, align 4
  %r0 = load i32, ptr %p0, align 4
  %r8 = load i64, ptr %p8, align 8
  %r0e = zext i32 %r0 to i64
  %sum = add i64 %r0e, %r8
  ret i64 %sum
}
"""
    )
    orig_mix = LiftedIR.from_ir(ir_mixed, arch="x86_64")
    opt_mix = LiftedIR.from_ir(ir_mixed, arch="x86_64")
    opt_mix.run_passes([passes.ScalarizeAllocas, passes.SROA, passes.InstCombine, passes.DCE])
    ok, err = opt_mix.verify()
    assert ok, err
    assert "load " not in opt_mix.text, opt_mix.text
    assert "store " not in opt_mix.text, opt_mix.text
    eq_mix = smt.verify_equiv(orig_mix, opt_mix, timeout_ms=10000)
    assert eq_mix.equivalent, eq_mix.reason

    # 5. FixedVectorType (<2 x i64>) load & store through select ptr, including per-lane poison preservation.
    ir_vec = (
        _WIN64_HEADER
        + """
define i64 @select_ptr_v2i64_preserves_lane0(i1 noundef %c, i64 %x, i64 %y) {
entry:
  %buf = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  %v0_a = insertelement <2 x i64> poison, i64 %x, i32 0
  %v0 = insertelement <2 x i64> %v0_a, i64 %y, i32 1
  %v1_a = insertelement <2 x i64> poison, i64 42, i32 0
  store <2 x i64> %v0, ptr %p0, align 16
  store <2 x i64> %v0, ptr %p16, align 16
  %sel_st = select i1 %c, ptr %p0, ptr %p16
  store <2 x i64> %v1_a, ptr %sel_st, align 16
  %sel_ld = select i1 %c, ptr %p0, ptr %p16
  br i1 %c, label %t, label %f
t:
  %lv_t = load <2 x i64>, ptr %sel_ld, align 16
  %l0_t = extractelement <2 x i64> %lv_t, i32 0
  %t_other = load <2 x i64>, ptr %p16, align 16
  %t_l0 = extractelement <2 x i64> %t_other, i32 0
  %t_sum = add i64 %l0_t, %t_l0
  ret i64 %t_sum
f:
  %lv_f = load <2 x i64>, ptr %sel_ld, align 16
  %l0_f = extractelement <2 x i64> %lv_f, i32 0
  %f_other = load <2 x i64>, ptr %p0, align 16
  %f_l0 = extractelement <2 x i64> %f_other, i32 0
  %f_sum = add i64 %l0_f, %f_l0
  ret i64 %f_sum
}
"""
    )
    opt_vec = LiftedIR.from_ir(ir_vec, arch="x86_64")
    opt_vec.run_passes([passes.ScalarizeAllocas, passes.SROA, passes.BranchCondProp, passes.InstCombine, passes.DCE])
    ok, err = opt_vec.verify()
    assert ok, err
    assert "load " not in opt_vec.text, opt_vec.text
    assert "store " not in opt_vec.text, opt_vec.text
    assert opt_vec.text.count("add i64 %x, 42") == 2, opt_vec.text
    assert "ret i64 poison" not in opt_vec.text, opt_vec.text


def test_select_ptr_escape_gates_same_slot_and_opt_in() -> None:
    """Default mode refuses speculative select-ptr load/store on escaped allocas; opt-in allows PtrToIntOnly; same_slot always lowers."""
    ir_ptrtoint = (
        _WIN64_HEADER
        + """
declare void @ext_call(i64)

define i64 @ptrtoint_select_load_and_store(i1 noundef %c, i64 %a, i64 %b, i64 %v) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %slot_a = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  %slot_b = getelementptr inbounds i8, ptr %karyo_cstack, i64 520
  store i64 %a, ptr %slot_a, align 8
  store i64 %b, ptr %slot_b, align 8
  %sel_ld = select i1 %c, ptr %slot_a, ptr %slot_b
  %lv = load i64, ptr %sel_ld, align 8
  %sel_st = select i1 %c, ptr %slot_a, ptr %slot_b
  store i64 %v, ptr %sel_st, align 8
  call void @ext_call(i64 %base)
  %ra = load i64, ptr %slot_a, align 8
  %rb = load i64, ptr %slot_b, align 8
  %s1 = add i64 %ra, %rb
  %s2 = add i64 %s1, %lv
  ret i64 %s2
}
"""
    )
    # Default assume_isolated_slots=0: refuses BOTH speculative load and store on PtrToIntOnly alloca.
    ir_def = LiftedIR.from_ir(ir_ptrtoint, arch="x86_64")
    ir_def.run_passes([passes.ScalarizeAllocas])
    ok, err = ir_def.verify()
    assert ok, err
    assert "load i64, ptr %sel_ld" in ir_def.text, ir_def.text
    assert "store i64 %v, ptr %sel_st" in ir_def.text, ir_def.text
    assert "karyo_slice" not in ir_def.text, ir_def.text

    # Opt-in assume_isolated_slots=1: lowers BOTH load and store, splits both slots, SROA promotes to SSA.
    ir_opt = LiftedIR.from_ir(ir_ptrtoint, arch="x86_64")
    ir_opt.run_passes("scalarize_allocas<assume_isolated_slots=1>,sroa,instcombine,dce")
    ok, err = ir_opt.verify()
    assert ok, err
    assert "load " not in ir_opt.text, ir_opt.text
    assert "store " not in ir_opt.text, ir_opt.text
    assert "call void @ext_call(i64 %base)" in ir_opt.text, ir_opt.text

    # Direct pointer escape (passed to external call) MUST reject BOTH speculative load and store even with opt-in.
    ir_direct_esc = (
        _WIN64_HEADER
        + """
declare void @ext_ptr(ptr)

define i64 @direct_ptr_escape_refuses_speculative_load_and_store(i1 noundef %c, i64 %v) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %slot_a = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  %slot_b = getelementptr inbounds i8, ptr %karyo_cstack, i64 520
  call void @ext_ptr(ptr %slot_a)
  %sel_ld = select i1 %c, ptr %slot_a, ptr %slot_b
  %lv = load i64, ptr %sel_ld, align 8
  %sel_st = select i1 %c, ptr %slot_a, ptr %slot_b
  store i64 %v, ptr %sel_st, align 8
  %ra = load i64, ptr %slot_a, align 8
  %sum = add i64 %lv, %ra
  ret i64 %sum
}
"""
    )
    for opt_in in (False, True):
        ir_dir = LiftedIR.from_ir(ir_direct_esc, arch="x86_64")
        ir_dir.run_passes([passes.ScalarizeAllocas(assume_isolated_slots=opt_in)])
        ok, err = ir_dir.verify()
        assert ok, err
        assert "load i64, ptr %sel_ld" in ir_dir.text, ir_dir.text
        assert "store i64 %v, ptr %sel_st" in ir_dir.text, ir_dir.text

    # Same-slot lowering performs ZERO speculation and therefore lowers even on a DirectEscaped alloca.
    ir_same_slot = (
        _WIN64_HEADER
        + """
declare void @ext_ptr(ptr)

define i64 @same_slot_lowers_on_direct_escaped(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  call void @ext_ptr(ptr %buf)
  %p8_a = getelementptr inbounds i8, ptr %buf, i64 8
  %p8_b = getelementptr inbounds i8, ptr %buf, i64 8
  %sel_st = select i1 %c, ptr %p8_a, ptr %p8_b
  store i64 %v, ptr %sel_st, align 8
  %sel_ld = select i1 %c, ptr %p8_a, ptr %p8_b
  %r = load i64, ptr %sel_ld, align 8
  ret i64 %r
}
"""
    )
    ir_ss = LiftedIR.from_ir(ir_same_slot, arch="x86_64")
    ir_ss.run_passes([passes.ScalarizeAllocas])
    ok, err = ir_ss.verify()
    assert ok, err
    assert "%sel_st =" not in ir_ss.text, ir_ss.text
    assert "%sel_ld =" not in ir_ss.text, ir_ss.text
    assert "select i1 %c, ptr" not in ir_ss.text, ir_ss.text


def test_select_ptr_provenance_padding_and_escape_divergence_regressions() -> None:
    """Negative soundness regressions: pointer provenance, sub-byte padding poison, and escape-path divergence."""
    # 1. Pointer provenance on unchosen arm (aggregate GEP, alloca ptr, and 1-byte store i8) MUST NOT lower.
    ir_ptr_prov = (
        _WIN64_HEADER
        + """
define ptr @provenance_agg_i64(i1 noundef %c, ptr %ext_p, i64 %v) {
entry:
  %buf = alloca [16 x i8], align 8
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store ptr %ext_p, ptr %p8, align 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  %r = load ptr, ptr %p8, align 8
  ret ptr %r
}

define ptr @provenance_alloca_ptr(i1 noundef %c, ptr %ext_p, i64 %v) {
entry:
  %pa = alloca ptr, align 8
  %pb = alloca ptr, align 8
  store ptr %ext_p, ptr %pb, align 8
  %sel = select i1 %c, ptr %pa, ptr %pb
  store i64 %v, ptr %sel, align 8
  %r = load ptr, ptr %pb, align 8
  ret ptr %r
}

define ptr @provenance_agg_i8(i1 noundef %c, ptr %ext_p, i8 %b) {
entry:
  %buf = alloca [16 x i8], align 8
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store ptr %ext_p, ptr %p8, align 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i8 %b, ptr %sel, align 1
  %r = load ptr, ptr %p8, align 8
  ret ptr %r
}
"""
    )
    mod_prov = LiftedIR.from_ir(ir_ptr_prov, arch="x86_64")
    mod_prov.run_passes([passes.ScalarizeAllocas])
    ok, err = mod_prov.verify()
    assert ok, err
    assert mod_prov.text.count("store i64 %v, ptr %sel") == 2, mod_prov.text
    assert "store i8 %b, ptr %sel" in mod_prov.text, mod_prov.text

    # 2. Sub-byte padding poison (i1, i3, <4 x i1>) on unchosen arm MUST NOT lower for i8 or i64 stores.
    ir_subbyte = (
        _WIN64_HEADER
        + """
define i1 @subbyte_i1_unchosen_with_i8_store(i1 noundef %c, i8 %b) {
entry:
  %buf = alloca [16 x i8], align 8
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i1 true, ptr %p8, align 1
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i8 %b, ptr %sel, align 1
  %r = load i1, ptr %p8, align 1
  ret i1 %r
}

define i1 @subbyte_i1_unchosen_with_i64_store(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [16 x i8], align 8
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i1 true, ptr %p8, align 1
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  %r = load i1, ptr %p8, align 1
  ret i1 %r
}

define i3 @subbyte_i3_unchosen(i1 noundef %c, i8 %b) {
entry:
  %buf = alloca [16 x i8], align 8
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i3 5, ptr %p8, align 1
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i8 %b, ptr %sel, align 1
  %r = load i3, ptr %p8, align 1
  ret i3 %r
}

define <4 x i1> @subbyte_v4i1_unchosen(i1 noundef %c, i8 %b) {
entry:
  %buf = alloca [16 x i8], align 8
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store <4 x i1> <i1 true, i1 false, i1 true, i1 false>, ptr %p8, align 1
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i8 %b, ptr %sel, align 1
  %r = load <4 x i1>, ptr %p8, align 1
  ret <4 x i1> %r
}
"""
    )
    mod_sub = LiftedIR.from_ir(ir_subbyte, arch="x86_64")
    mod_sub.run_passes([passes.ScalarizeAllocas])
    ok, err = mod_sub.verify()
    assert ok, err
    assert mod_sub.text.count("store i8 %b, ptr %sel") == 3, mod_sub.text
    assert "store i64 %v, ptr %sel" in mod_sub.text, mod_sub.text

    # 3. Escape-path divergence guards: memcpy, phi, freeze, and cross-AS addrspacecast MUST NOT be Unescaped.
    ir_esc_div = (
        _WIN64_HEADER
        + """
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)

define i64 @memcpy_not_unescaped(i1 noundef %c, ptr %ext_dst, i64 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 1, ptr %p0, align 8
  store i64 2, ptr %p8, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %ext_dst, ptr %buf, i64 16, i1 false)
  %sel_st = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel_st, align 8
  %sel_ld = select i1 %c, ptr %p8, ptr %p0
  %lv = load i64, ptr %sel_ld, align 8
  ret i64 %lv
}

define i64 @phi_not_unescaped(i1 noundef %c, i1 noundef %br_c, i64 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 1, ptr %p0, align 8
  store i64 2, ptr %p8, align 8
  br i1 %br_c, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
  %phi_p = phi ptr [ %p0, %left ], [ %p8, %right ]
  %pv = load i64, ptr %phi_p, align 8
  %sel_st = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel_st, align 8
  %sel_ld = select i1 %c, ptr %p8, ptr %p0
  %lv = load i64, ptr %sel_ld, align 8
  %s = add i64 %pv, %lv
  ret i64 %s
}

define i64 @freeze_not_unescaped(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 1, ptr %p0, align 8
  store i64 2, ptr %p8, align 8
  %fr = freeze ptr %buf
  %fv = load i64, ptr %fr, align 8
  %sel_st = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel_st, align 8
  %sel_ld = select i1 %c, ptr %p8, ptr %p0
  %lv = load i64, ptr %sel_ld, align 8
  %s = add i64 %fv, %lv
  ret i64 %s
}

define i64 @cross_as_not_unescaped(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 1, ptr %p0, align 8
  store i64 2, ptr %p8, align 8
  %as1 = addrspacecast ptr %buf to ptr addrspace(1)
  %av = load i64, ptr addrspace(1) %as1, align 8
  %sel_st = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel_st, align 8
  %sel_ld = select i1 %c, ptr %p8, ptr %p0
  %lv = load i64, ptr %sel_ld, align 8
  %s = add i64 %av, %lv
  ret i64 %s
}
"""
    )
    mod_ed = LiftedIR.from_ir(ir_esc_div, arch="x86_64")
    mod_ed.run_passes([passes.ScalarizeAllocas(assume_isolated_slots=True)])
    ok, err = mod_ed.verify()
    assert ok, err
    assert mod_ed.text.count("store i64 %v, ptr %sel_st") == 4, mod_ed.text
    assert mod_ed.text.count("load i64, ptr %sel_ld") == 4, mod_ed.text


def test_select_ptr_negative_guards_and_undef_freeze() -> None:
    """Overlapping store arms, lifetime allocas, volatile/atomic accesses refuse; undef cond freezes once."""
    # 1. Overlapping arms [64, 72) and [68, 76) must NOT lower store (select ptr).
    ir_overlap = (
        _WIN64_HEADER
        + """
define i64 @overlap_store_refused(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [512 x i8], align 16
  %p64 = getelementptr inbounds i8, ptr %buf, i64 64
  %p68 = getelementptr inbounds i8, ptr %buf, i64 68
  %sel = select i1 %c, ptr %p64, ptr %p68
  store i64 %v, ptr %sel, align 4
  %r = load i64, ptr %p64, align 4
  ret i64 %r
}
"""
    )
    mod_ov = LiftedIR.from_ir(ir_overlap, arch="x86_64")
    mod_ov.run_passes([passes.ScalarizeAllocas])
    ok, err = mod_ov.verify()
    assert ok, err
    assert "store i64 %v, ptr %sel" in mod_ov.text, mod_ov.text

    # 2. Lifetime-intrinsic alloca must NOT lower load or store through select ptr.
    ir_life = (
        _WIN64_HEADER
        + """
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)

define i64 @lifetime_alloca_refused(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [512 x i8], align 16
  call void @llvm.lifetime.start.p0(i64 512, ptr %buf)
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 10, ptr %p0, align 8
  store i64 20, ptr %p8, align 8
  %sel_st = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel_st, align 8
  %sel_ld = select i1 %c, ptr %p8, ptr %p0
  %r = load i64, ptr %sel_ld, align 8
  call void @llvm.lifetime.end.p0(i64 512, ptr %buf)
  ret i64 %r
}
"""
    )
    mod_lt = LiftedIR.from_ir(ir_life, arch="x86_64")
    mod_lt.run_passes([passes.ScalarizeAllocas])
    ok, err = mod_lt.verify()
    assert ok, err
    assert "store i64 %v, ptr %sel_st" in mod_lt.text, mod_lt.text
    assert "load i64, ptr %sel_ld" in mod_lt.text, mod_lt.text

    # 3. Volatile and atomic loads/stores must NOT lower.
    ir_vol_atom = (
        _WIN64_HEADER
        + """
define i64 @volatile_atomic_refused(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [512 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  %p24 = getelementptr inbounds i8, ptr %buf, i64 24
  %sel1 = select i1 %c, ptr %p0, ptr %p8
  store volatile i64 %v, ptr %sel1, align 8
  %sel2 = select i1 %c, ptr %p0, ptr %p8
  %l1 = load volatile i64, ptr %sel2, align 8
  %sel3 = select i1 %c, ptr %p16, ptr %p24
  store atomic i64 %v, ptr %sel3 seq_cst, align 8
  %sel4 = select i1 %c, ptr %p16, ptr %p24
  %l2 = load atomic i64, ptr %sel4 seq_cst, align 8
  %sum = add i64 %l1, %l2
  ret i64 %sum
}
"""
    )
    mod_va = LiftedIR.from_ir(ir_vol_atom, arch="x86_64")
    mod_va.run_passes([passes.ScalarizeAllocas])
    ok, err = mod_va.verify()
    assert ok, err
    assert "store volatile i64 %v, ptr %sel1" in mod_va.text, mod_va.text
    assert "load volatile i64, ptr %sel2" in mod_va.text, mod_va.text
    assert "store atomic i64 %v, ptr %sel3" in mod_va.text, mod_va.text
    assert "load atomic i64, ptr %sel4" in mod_va.text, mod_va.text

    # 4. Non-noundef (undef-possible) condition freezes %c ONCE and reuses it across both RMW selects.
    ir_undef = (
        _WIN64_HEADER
        + """
define i64 @undef_cond_freezes_once(i1 %c, i64 %a, i64 %b, i64 %v) {
entry:
  %buf = alloca [512 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 %a, ptr %p0, align 8
  store i64 %b, ptr %p8, align 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  %r0 = load i64, ptr %p0, align 8
  %r8 = load i64, ptr %p8, align 8
  %s = add i64 %r0, %r8
  ret i64 %s
}
"""
    )
    orig_u = LiftedIR.from_ir(ir_undef, arch="x86_64")
    opt_u = LiftedIR.from_ir(ir_undef, arch="x86_64")
    opt_u.run_passes([passes.ScalarizeAllocas])
    ok, err = opt_u.verify()
    assert ok, err
    assert opt_u.text.count("freeze i1 %c") == 1, opt_u.text
    assert opt_u.text.count("select i1 %c.fr, i64") == 2, opt_u.text
    assert "select i1 %c, ptr" not in opt_u.text, opt_u.text

    opt_u.run_passes([passes.SROA, passes.InstCombine, passes.DCE])
    ok, err = opt_u.verify()
    assert ok, err
    eq_u = smt.verify_equiv(orig_u, opt_u, timeout_ms=10000)
    assert eq_u.equivalent, eq_u.reason

    # 5. Multi-use shared %sel under undef-possible %c freezes %c ONCE at %sel so store and load stay synced.
    ir_shared = (
        _WIN64_HEADER
        + """
define i64 @shared_sel_undef_stays_synced(i1 %c, i64 %v) {
entry:
  %buf = alloca [512 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 10, ptr %p0, align 8
  store i64 20, ptr %p8, align 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  %r = load i64, ptr %sel, align 8
  ret i64 %r
}
"""
    )
    orig_sh = LiftedIR.from_ir(ir_shared, arch="x86_64")
    opt_sh = LiftedIR.from_ir(ir_shared, arch="x86_64")
    opt_sh.run_passes([passes.ScalarizeAllocas])
    ok, err = opt_sh.verify()
    assert ok, err
    assert opt_sh.text.count("freeze i1 %c") == 1, opt_sh.text
    opt_sh.run_passes([passes.SROA, passes.InstCombine, passes.DCE])
    ok, err = opt_sh.verify()
    assert ok, err
    assert "ret i64 %v" in opt_sh.text, opt_sh.text
    eq_sh = smt.verify_equiv(orig_sh, opt_sh, timeout_ms=10000)
    assert eq_sh.equivalent, eq_sh.reason


def test_x86_32_downward_gep_and_select_ptr_lowering() -> None:
    """x86-32 (32-bit GEP indices and ptrtoint i32) supports both downward GEP clamping and select-ptr lowering."""
    ir_x86 = (
        _WIN32_HEADER
        + """
declare void @ext_call32(i32)
declare void @llvm.memset.p0.i32(ptr nocapture writeonly, i8, i32, i1 immarg)

define i32 @x86_32_downward_and_select(i1 %cond, i32 %x, i32 %va, i32 %vb, i32 %vlo) {
entry:
  %karyo_cstack = alloca [65576 x i8], align 16
  call void @llvm.memset.p0.i32(ptr align 16 %karyo_cstack, i8 0, i32 65576, i1 false)
  %base = ptrtoint ptr %karyo_cstack to i32
  %sh = shl i32 %x, 2
  %m = and i32 %sh, 65532
  %dyn_off = sub i32 64096, %m
  %pdyn = getelementptr i8, ptr %karyo_cstack, i32 %dyn_off
  store i32 777, ptr %pdyn, align 1
  %p_below = getelementptr inbounds i8, ptr %karyo_cstack, i32 64000
  %slot_a = getelementptr inbounds i8, ptr %karyo_cstack, i32 65424
  %slot_b = getelementptr inbounds i8, ptr %karyo_cstack, i32 65428
  store i32 %vlo, ptr %p_below, align 4
  store i32 %va, ptr %slot_a, align 4
  store i32 %vb, ptr %slot_b, align 4
  %sel = select i1 %cond, ptr %slot_a, ptr %slot_b
  store i32 99, ptr %sel, align 4
  %sel_ld = select i1 %cond, ptr %slot_b, ptr %slot_a
  %lv = load i32, ptr %sel_ld, align 4
  call void @ext_call32(i32 %base)
  %r_below = load i32, ptr %p_below, align 4
  %ra = load i32, ptr %slot_a, align 4
  %rb = load i32, ptr %slot_b, align 4
  %s1 = add i32 %r_below, %ra
  %s2 = add i32 %s1, %rb
  %s3 = add i32 %s2, %lv
  ret i32 %s3
}
"""
    )
    ir = LiftedIR.from_ir(ir_x86, arch="x86", entry_va=0x00401000)
    ir.run_passes("scalarize_allocas<assume_isolated_slots=1>,sroa,instcombine,dce")
    ok, err = ir.verify()
    assert ok, err
    assert ir.text.count("load i32") == 1, ir.text
    assert "load i32, ptr %p_below" in ir.text, ir.text
    assert "i32 65424" not in ir.text, ir.text
    assert "i32 65428" not in ir.text, ir.text
    assert "select i1" in ir.text, ir.text
    assert "call void @ext_call32(i32 %base)" in ir.text, ir.text


def test_end_to_end_downward_gep_plus_select_store_and_call() -> None:
    """Combined downward dynamic GEP + 2-arm select-ptr store + opaque call resolves isolated slots to pure SSA."""
    ir_text = (
        _WIN64_HEADER
        + """
declare void @ext_call(i64)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define i64 @driver_entry_combined(i1 %cond, i64 %x, i64 %val_a, i64 %val_b) {
entry:
  %karyo_cstack = alloca [65576 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65576, i1 false)
  %base = ptrtoint ptr %karyo_cstack to i64
  %sh = shl i64 %x, 3
  %m = and i64 %sh, 4294967288
  %dyn_off = sub i64 64096, %m
  %pdyn = getelementptr i8, ptr %karyo_cstack, i64 %dyn_off
  store i64 777, ptr %pdyn, align 1
  %slot_a = getelementptr inbounds i8, ptr %karyo_cstack, i64 65424
  %slot_b = getelementptr inbounds i8, ptr %karyo_cstack, i64 65432
  store i64 %val_a, ptr %slot_a, align 8
  store i64 %val_b, ptr %slot_b, align 8
  %sel = select i1 %cond, ptr %slot_a, ptr %slot_b
  store i64 99, ptr %sel, align 8
  call void @ext_call(i64 %base)
  %ra = load i64, ptr %slot_a, align 8
  %rb = load i64, ptr %slot_b, align 8
  %ra2 = shl i64 %ra, 1
  %sum = add i64 %ra2, %rb
  ret i64 %sum
}
"""
    )
    ir = LiftedIR.from_ir(ir_text, arch="x86_64")
    ir.run_passes("scalarize_allocas<assume_isolated_slots=1>,sroa,instcombine,dce")
    ok, err = ir.verify()
    assert ok, err
    assert "load " not in ir.text, ir.text
    assert "i64 65424" not in ir.text, ir.text
    assert "i64 65432" not in ir.text, ir.text
    assert "select i1" in ir.text, ir.text
    assert "call void @ext_call(i64 %base)" in ir.text, ir.text
    assert "store i64 777" in ir.text, ir.text

    before = ir.text
    ir.run_passes("scalarize_allocas<assume_isolated_slots=1>")
    assert ir.text == before, ir.text
