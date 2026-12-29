"""End-to-end Python & Bitwuzla equivalence tests for general pass upgrades:
1. Exhaustive narrow-domain icmp inversion (branch_cond_prop)
2. Equality-conditioned select arm folding & implied-equality logic collapse (branch_cond_prop)
3. Dead-sink conditional-store lowering (branch_cond_prop)
4. Exact algebraic identities: narrowed widened mul, 2-limb split mul, positive lshr zero-cmp (mba_simplify)
"""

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


def _u64(v: int) -> int:
    return v & 0xFFFFFFFFFFFFFFFF


def _s64(v: int) -> int:
    v = _u64(v)
    return v - (1 << 64) if v >= (1 << 63) else v


def _splitmix64(x: int) -> int:
    x = _u64(x + 0x9E3779B97F4A7C15)
    x = _u64((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9)
    x = _u64((x ^ (x >> 27)) * 0x94D049BB133111EB)
    return _u64(x ^ (x >> 31))


def test_narrow_domain_icmp_inversion_and_guards():
    h_z19 = _s64(_splitmix64(19))
    h_sneg5 = _s64(_splitmix64(_u64(-5)))
    w_mask = 0x55
    m_tmp = _u64(w_mask * 0x9E3779B97F4A7C15)
    h_mask = _s64(_u64((m_tmp ^ (m_tmp >> 19)) + 0x777))

    ir_pos = (
        _WIN64_HEADER
        + f"""
declare i64 @llvm.fshl.i64(i64, i64, i64)

define i64 @narrow_domain_all(i8 %b, i8 %sb, i64 %x) {{
entry:
  %z = zext i8 %b to i64
  %a0 = add i64 %z, -7046029254386353131
  %r0 = lshr i64 %a0, 30
  %x0 = xor i64 %a0, %r0
  %m0 = mul i64 %x0, -4658895280553007687
  %r1 = lshr i64 %m0, 27
  %x1 = xor i64 %m0, %r1
  %m1 = mul i64 %x1, -7723592293110705685
  %r2 = lshr i64 %m1, 31
  %hz = xor i64 %m1, %r2
  %cz = icmp eq i64 %hz, {h_z19}

  %rot = call i64 @llvm.fshl.i64(i64 %z, i64 %z, i64 3)
  %ev = and i64 %rot, -2
  %f = icmp eq i64 %ev, 1
  %z0 = xor i64 %rot, %rot
  %t = icmp eq i64 %z0, 0

  %s = sext i8 %sb to i64
  %sa0 = add i64 %s, -7046029254386353131
  %sr0 = lshr i64 %sa0, 30
  %sx0 = xor i64 %sa0, %sr0
  %sm0 = mul i64 %sx0, -4658895280553007687
  %sr1 = lshr i64 %sm0, 27
  %sx1 = xor i64 %sm0, %sr1
  %sm1 = mul i64 %sx1, -7723592293110705685
  %sr2 = lshr i64 %sm1, 31
  %hs = xor i64 %sm1, %sr2
  %cs = icmp ne i64 %hs, {h_sneg5}

  %m = and i64 %x, 255
  %p = mul i64 %m, -7046029254386353131
  %sh = lshr i64 %p, 19
  %xr = xor i64 %p, %sh
  %hm = add i64 %xr, 1911
  %cm = icmp eq i64 %hm, {h_mask}

  %v0 = zext i1 %cz to i64
  %v1 = zext i1 %f to i64
  %v2 = zext i1 %t to i64
  %v3 = zext i1 %cs to i64
  %v4 = zext i1 %cm to i64
  %s0 = add i64 %v0, %v1
  %s1 = add i64 %s0, %v2
  %s2 = add i64 %s1, %v3
  %s3 = add i64 %s2, %v4
  ret i64 %s3
}}
"""
    )
    orig = LiftedIR.from_ir(ir_pos, arch="x86_64")
    opt = LiftedIR.from_ir(ir_pos, arch="x86_64")
    assert opt.propagate_branch_conditions() >= 5
    ok, err = opt.verify()
    assert ok, err
    assert "icmp eq i64 %z, 19" in opt.text
    assert "icmp ne i64 %s, -5" in opt.text
    assert "icmp eq i64 %m, 85" in opt.text
    assert "icmp eq i64 %ev, 1" not in opt.text
    assert "icmp eq i64 %z0, 0" not in opt.text
    assert opt.propagate_branch_conditions() == 0
    eq = smt.verify_equiv(orig, opt, timeout_ms=10000)
    assert eq.equivalent, eq.reason

    ir_neg = (
        _WIN64_HEADER
        + """
define i1 @neg_multi_leaf(i8 %a, i8 %b) {
entry:
  %za = zext i8 %a to i64
  %zb = zext i8 %b to i64
  %s = add i64 %za, %zb
  %c = icmp eq i64 %s, 999
  ret i1 %c
}

define i1 @neg_udiv(i8 %a) {
entry:
  %z = zext i8 %a to i64
  %d = udiv i64 %z, 5
  %c = icmp eq i64 %d, 999
  ret i1 %c
}

define i1 @neg_freeze(i8 %a) {
entry:
  %z = zext i8 %a to i64
  %f = freeze i64 %z
  %m = mul i64 %f, 2
  %c = icmp eq i64 %m, 3
  ret i1 %c
}

define i1 @neg_popcount_9(i64 %x) {
entry:
  %m = and i64 %x, 511
  %p = mul i64 %m, 2
  %c = icmp eq i64 %p, 3
  ret i1 %c
}

define i1 @neg_poison_flag_overflow(i8 %a) {
entry:
  %z = zext i8 %a to i64
  %sub = sub nuw i64 %z, 1
  %c = icmp eq i64 %sub, 10
  ret i1 %c
}
"""
    )
    neg = LiftedIR.from_ir(ir_neg, arch="x86_64")
    assert neg.propagate_branch_conditions() == 0
    ok, err = neg.verify()
    assert ok, err


def test_equality_select_arm_folding_and_implied_eq_logic():
    ir_sel = (
        _WIN64_HEADER
        + """
define i64 @select_partial_and_full(i64 noundef %x, i64 %base, i64 %y) {
entry:
  %eq = icmp eq i64 %x, 12
  %fx = mul i64 %x, 9
  %a1 = add i64 %base, %fx
  %a2 = xor i64 %a1, %y
  %s_part = select i1 %eq, i64 %a2, i64 77
  %s_full = select i1 %eq, i64 %fx, i64 33
  %out = add i64 %s_part, %s_full
  %keep_shared = add i64 %out, %a1
  ret i64 %keep_shared
}
"""
    )
    orig_sel = LiftedIR.from_ir(ir_sel, arch="x86_64")
    opt_sel = LiftedIR.from_ir(ir_sel, arch="x86_64")
    assert opt_sel.propagate_branch_conditions() >= 2
    ok, err = opt_sel.verify()
    assert ok, err
    assert "%a1 = add i64 %base, %fx" in opt_sel.text
    assert "add i64 %base, 108" in opt_sel.text
    assert "select i1 %eq, i64 108, i64 33" in opt_sel.text
    assert opt_sel.propagate_branch_conditions() == 0
    eq_sel = smt.verify_equiv(orig_sel, opt_sel, timeout_ms=10000)
    assert eq_sel.equivalent, eq_sel.reason

    ir_logic = (
        _WIN64_HEADER
        + """
define i64 @implied_logic_forms(i64 %x, i64 noundef %nx) {
entry:
  %ca = icmp eq i64 %x, 11
  %m = mul i64 %x, 5
  %h = add i64 %m, 2
  %cb = icmp eq i64 %h, 57
  %and_i1 = and i1 %ca, %cb

  %nca = icmp eq i64 %nx, 11
  %nm = mul i64 %nx, 5
  %nh = add i64 %nm, 2
  %ncb = icmp eq i64 %nh, 57

  %nne = icmp ne i64 %nx, 11
  %nnb = icmp ne i64 %nh, 57
  %or_i1 = or i1 %nnb, %nne

  %zca = zext i1 %nca to i64
  %zcb = zext i1 %ncb to i64
  %and_z = and i64 %zca, %zcb

  %zne = zext i1 %nne to i64
  %znb = zext i1 %nnb to i64
  %or_z = or i64 %zne, %znb

  %sel_and = select i1 %ncb, i1 %nca, i1 false
  %sel_or = select i1 %nnb, i1 true, i1 %nne

  %b0 = zext i1 %and_i1 to i64
  %b1 = zext i1 %or_i1 to i64
  %b2 = zext i1 %sel_and to i64
  %b3 = zext i1 %sel_or to i64
  %r0 = add i64 %b0, %b1
  %r1 = add i64 %r0, %b2
  %r2 = add i64 %r1, %b3
  %r3 = add i64 %r2, %and_z
  %r4 = add i64 %r3, %or_z
  ret i64 %r4
}
"""
    )
    orig_lg = LiftedIR.from_ir(ir_logic, arch="x86_64")
    opt_lg = LiftedIR.from_ir(ir_logic, arch="x86_64")
    assert opt_lg.propagate_branch_conditions() >= 6
    ok, err = opt_lg.verify()
    assert ok, err
    assert "%and_i1 = and" not in opt_lg.text
    assert "%or_i1 = or" not in opt_lg.text
    assert "%and_z = and" not in opt_lg.text
    assert "%or_z = or" not in opt_lg.text
    assert "%sel_and = select" not in opt_lg.text
    assert "%sel_or = select" not in opt_lg.text
    assert opt_lg.propagate_branch_conditions() == 0
    eq_lg = smt.verify_equiv(orig_lg, opt_lg, timeout_ms=10000)
    assert eq_lg.equivalent, eq_lg.reason

    ir_neg = (
        _WIN64_HEADER
        + """
define i1 @neg_logical_select_freeze_poison(i64 %x) {
entry:
  %fx = freeze i64 %x
  %cb = icmp eq i64 %fx, 5
  %ca = icmp eq i64 %x, 5
  %r = select i1 %cb, i1 %ca, i1 false
  ret i1 %r
}

define i1 @neg_logical_select_or_freeze_poison(i64 %x) {
entry:
  %fx = freeze i64 %x
  %cb = icmp ne i64 %fx, 5
  %ca = icmp ne i64 %x, 5
  %r = select i1 %cb, i1 true, i1 %ca
  ret i1 %r
}
"""
    )
    neg = LiftedIR.from_ir(ir_neg, arch="x86_64")
    assert neg.propagate_branch_conditions() == 0
    ok, err = neg.verify()
    assert ok, err


def test_dead_sink_conditional_store_lowering_and_guards():
    ir_pos = (
        _WIN64_HEADER
        + """
define i64 @lower_dead_sinks(i1 %cond, i1 noundef %ncond, i64 %v1, i64 %v2, i64 %init) {
entry:
  %real = alloca i64, align 8
  %dead = alloca i64, align 8
  %multi = alloca [16 x i8], align 8
  store i64 %init, ptr %real, align 8
  store i64 %init, ptr %multi, align 8

  %p1 = select i1 %cond, ptr %real, ptr %dead
  store i64 %v1, ptr %p1, align 8

  %dead_hi = getelementptr inbounds i8, ptr %multi, i64 8
  %p2 = select i1 %ncond, ptr %dead_hi, ptr %real
  store i64 %v2, ptr %p2, align 8

  %p3 = select i1 %cond, ptr %dead, ptr %dead_hi
  store i64 %v1, ptr %p3, align 8

  %a = load i64, ptr %real, align 8
  %b = load i64, ptr %multi, align 8
  %r = add i64 %a, %b
  ret i64 %r
}
"""
    )
    orig = LiftedIR.from_ir(ir_pos, arch="x86_64")
    opt = LiftedIR.from_ir(ir_pos, arch="x86_64")
    assert opt.propagate_branch_conditions() == 3
    ok, err = opt.verify()
    assert ok, err
    assert "freeze i1 %cond" in opt.text
    assert "freeze i1 %ncond" not in opt.text
    assert "select i1 %cond, ptr %real, ptr %dead" not in opt.text
    assert "select i1 %ncond, ptr %dead_hi, ptr %real" not in opt.text
    assert "select i1 %cond, ptr %dead, ptr %dead_hi" not in opt.text
    assert opt.propagate_branch_conditions() == 0
    eq = smt.verify_equiv(orig, opt, timeout_ms=10000)
    assert eq.equivalent, eq.reason

    ir_neg = (
        _WIN64_HEADER
        + """
declare void @sink_ptr(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)

define i64 @neg_escaped_ptrtoint(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %dead = alloca i64, align 8
  %i = ptrtoint ptr %dead to i64
  %p = select i1 %c, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  ret i64 %i
}

define void @neg_escaped_call(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %dead = alloca i64, align 8
  call void @sink_ptr(ptr %dead)
  %p = select i1 %c, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  ret void
}

define i64 @neg_overlap_load(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %buf = alloca [16 x i8], align 8
  %off4 = getelementptr inbounds i8, ptr %buf, i64 4
  %p = select i1 %c, ptr %real, ptr %off4
  store i64 %v, ptr %p, align 4
  %ld = load i64, ptr %buf, align 8
  ret i64 %ld
}

define void @neg_volatile_atomic_memcpy(i1 noundef %c, ptr %real, ptr %dst, i64 %v) {
entry:
  %d1 = alloca i64, align 8
  %d2 = alloca i64, align 8
  %d3 = alloca i64, align 8
  %p1 = select i1 %c, ptr %real, ptr %d1
  store volatile i64 %v, ptr %p1, align 8
  %p2 = select i1 %c, ptr %real, ptr %d2
  store atomic i64 %v, ptr %p2 seq_cst, align 8
  %p3 = select i1 %c, ptr %real, ptr %d3
  store i64 %v, ptr %p3, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %d3, i64 8, i1 false)
  ret void
}
"""
    )
    neg = LiftedIR.from_ir(ir_neg, arch="x86_64")
    assert neg.propagate_branch_conditions() == 0
    ok, err = neg.verify()
    assert ok, err


def test_mba_exact_algebraic_identities_and_guards():
    ir_wmul = (
        _WIN64_HEADER
        + """
define i64 @mba_widened_mul_64(i64 %x, i64 noundef %nx) {
entry:
  %z = zext i64 %x to i128
  %mz = mul i128 %z, 18446744073709551629
  %tz = trunc i128 %mz to i64

  %zn = zext i64 %nx to i128
  %mzn = mul i128 %zn, 18446744073709551629
  %tzn = trunc i128 %mzn to i64

  %s = sext i64 %x to i128
  %ms = mul i128 305419896, %s
  %ts = trunc i128 %ms to i32
  %ts64 = zext i32 %ts to i64

  %r0 = add i64 %tz, %tzn
  %r = add i64 %r0, %ts64
  ret i64 %r
}
"""
    )
    orig_w = LiftedIR.from_ir(ir_wmul, arch="x86_64")
    opt_w = LiftedIR.from_ir(ir_wmul, arch="x86_64")
    opt_w.run_passes([passes.MBASimplify])
    ok, err = opt_w.verify()
    assert ok, err
    assert "freeze i64 %x" in opt_w.text
    assert "mul i64 %mba.frz, 13" in opt_w.text
    assert "freeze i64 %nx" not in opt_w.text
    assert "mul i64 %nx, 13" in opt_w.text
    assert "trunc i64 %x to i32" in opt_w.text
    assert opt_w.simplify_mba() == 0
    eq_w = smt.verify_equiv(orig_w, opt_w, timeout_ms=10000)
    assert eq_w.equivalent, eq_w.reason

    ir_sp1 = (
        _WIN64_HEADER
        + """
define i64 @mba_split_mul_case1(i64 %x) {
entry:
  %hi1 = lshr i64 %x, 32
  %mhi1 = mul i64 %hi1, 429496729600
  %lo1 = and i64 %x, 4294967295
  %mlo1 = mul i64 %lo1, 100
  %sp1 = add i64 %mhi1, %mlo1
  ret i64 %sp1
}
"""
    )
    orig_s1 = LiftedIR.from_ir(ir_sp1, arch="x86_64")
    opt_s1 = LiftedIR.from_ir(ir_sp1, arch="x86_64")
    assert opt_s1.simplify_mba() == 1
    ok, err = opt_s1.verify()
    assert ok, err
    assert "mul i64 %x, 100" in opt_s1.text
    eq_s1 = smt.verify_equiv(orig_s1, opt_s1, timeout_ms=10000)
    assert eq_s1.equivalent, eq_s1.reason

    ir_sp2 = (
        _WIN64_HEADER
        + """
define i64 @mba_split_mul_case2(i64 %y, i8 %b) {
entry:
  %xsh = shl i64 %y, 8
  %hi2 = lshr i64 %xsh, 32
  %mhi2 = mul i64 %hi2, 30064771072
  %xmask = and i64 %xsh, 4294967040
  %lowp = zext i8 %b to i64
  %lov = or i64 %xmask, %lowp
  %mlo2 = mul i64 %lov, 7
  %sp2 = add i64 %mhi2, %mlo2
  ret i64 %sp2
}
"""
    )
    orig_s2 = LiftedIR.from_ir(ir_sp2, arch="x86_64")
    opt_s2 = LiftedIR.from_ir(ir_sp2, arch="x86_64")
    assert opt_s2.simplify_mba() == 1
    ok, err = opt_s2.verify()
    assert ok, err
    assert "or i64 %xsh, %lowp" in opt_s2.text
    eq_s2 = smt.verify_equiv(orig_s2, opt_s2, timeout_ms=10000)
    assert eq_s2.equivalent, eq_s2.reason

    ir_lshr = (
        _WIN64_HEADER
        + """
define i1 @mba_lshr_zero_pred(i64 %x, i64 %dyn) {
entry:
  %dyn_ok = and i64 %dyn, 31
  %s1 = lshr i64 %x, 32
  %s2 = lshr i64 %s1, %dyn_ok
  %c = icmp eq i64 %s2, %x
  ret i1 %c
}
"""
    )
    orig_l = LiftedIR.from_ir(ir_lshr, arch="x86_64")
    opt_l = LiftedIR.from_ir(ir_lshr, arch="x86_64")
    assert opt_l.simplify_mba() == 1
    ok, err = opt_l.verify()
    assert ok, err
    assert "icmp eq i64 %x, 0" in opt_l.text
    eq_l = smt.verify_equiv(orig_l, opt_l, timeout_ms=10000)
    assert eq_l.equivalent, eq_l.reason

    ir_pos32 = (
        _WIN32_HEADER
        + """
define i32 @split_mul_x86(i32 %y, i8 %b) {
entry:
  %x = shl i32 %y, 8
  %hi = lshr i32 %x, 16
  %mhi = mul i32 %hi, 327680
  %xmask = and i32 %x, 65280
  %lowp = zext i8 %b to i32
  %lov = or i32 %xmask, %lowp
  %mlo = mul i32 %lov, 5
  %r = add i32 %mhi, %mlo
  ret i32 %r
}
"""
    )
    orig32 = LiftedIR.from_ir(ir_pos32, arch="x86")
    opt32 = LiftedIR.from_ir(ir_pos32, arch="x86")
    assert opt32.simplify_mba() == 1
    ok, err = opt32.verify()
    assert ok, err
    assert "or i32 %x, %lowp" in opt32.text
    eq32 = smt.verify_equiv(orig32, opt32, timeout_ms=10000)
    assert eq32.equivalent, eq32.reason

    ir_neg = (
        _WIN64_HEADER
        + """
define i64 @neg_bad_chi(i64 %x) {
entry:
  %hi = lshr i64 %x, 32
  %mhi = mul i64 %hi, 429496729601
  %lo = and i64 %x, 4294967295
  %mlo = mul i64 %lo, 100
  %r = add i64 %mhi, %mlo
  ret i64 %r
}

define i64 @neg_unbounded_low_part(i64 %y, i64 %a) {
entry:
  %x = shl i64 %y, 8
  %hi = lshr i64 %x, 32
  %mhi = mul i64 %hi, 30064771072
  %xmask = and i64 %x, 4294967040
  %bad_low = and i64 %a, 511
  %lov = or i64 %xmask, %bad_low
  %mlo = mul i64 %lov, 7
  %r = add i64 %mhi, %mlo
  ret i64 %r
}

define i1 @neg_zero_shift(i64 %x) {
entry:
  %s = lshr i64 %x, 0
  %c = icmp eq i64 %s, %x
  ret i1 %c
}
"""
    )
    neg = LiftedIR.from_ir(ir_neg, arch="x86_64")
    assert neg.simplify_mba() == 0
    ok, err = neg.verify()
    assert ok, err


def test_wave2_arena_ints_and_symbolic_stack_window_python_api() -> None:
    # 1. `promote_memory_arena(..., localize_arena_ints=True)`
    ir_arena = LiftedIR.from_ir(
        _WIN64_HEADER
        + """
define i64 @arena_ints(i64 %idx) {
entry:
  %m = and i64 %idx, 63
  %addr = add i64 %m, 87960930222080
  %p = inttoptr i64 %addr to ptr addrspace(1)
  store i64 42, ptr addrspace(1) %p, align 8
  %v = load i64, ptr addrspace(1) %p, align 8
  ret i64 %v
}
""",
        arch="x86_64",
    )
    assert ir_arena.promote_memory_arena(
        0x500000000000, 4096, assume_isolated=True, localize_arena_ints=True
    ) > 0
    assert ir_arena.verify()[0]
    assert "store i64 42, ptr addrspace(1)" not in ir_arena.text
    assert "load i64, ptr addrspace(1)" not in ir_arena.text

    # 2. `ir.promote_symbolic_stack_window()` + `passes.PromoteSymbolicStackWindow` in `run_passes`
    sym_ir_txt = (
        _WIN64_HEADER
        + """
define i64 @sym_win(i64 %sp, i64 %x) {
entry:
  %p0 = add i64 %sp, -8
  %ptr0 = inttoptr i64 %p0 to ptr addrspace(1)
  store i64 %x, ptr addrspace(1) %ptr0, align 1
  %v = load i64, ptr addrspace(1) %ptr0, align 1
  %r = add i64 %v, 1
  ret i64 %r
}
"""
    )
    ir1 = LiftedIR.from_ir(sym_ir_txt, arch="x86_64")
    assert ir1.promote_symbolic_stack_window(max_window_bytes=256, min_accesses=2) == 2
    assert ir1.verify()[0]
    assert "%karyo_symwin = alloca [8 x i8]" in ir1.text

    ir2 = LiftedIR.from_ir(sym_ir_txt, arch="x86_64")
    ir2.run_passes([passes.PromoteSymbolicStackWindow(max_window_bytes=256, min_accesses=2), passes.SROA, passes.DCE])
    assert ir2.verify()[0]
    assert "alloca" not in ir2.text
    assert smt.verify_equiv(LiftedIR.from_ir(sym_ir_txt, arch="x86_64"), ir2).equivalent

