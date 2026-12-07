"""Regression tests: PE patcher, disasm, Python API hardening, and SSA/CFG queries & verbs."""

from __future__ import annotations

import pytest
import karyo
from karyo import ConcolicConfig, LiftedIR


def test_disasm_excludes_gs_fs_from_flat_mem_target(tmp_path):
    # mov rax, gs:[0x60]; ret  (65 48 8B 04 25 60 00 00 00 C3)
    code = bytes([0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00, 0xC3])
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "ws")
    insns = proj.disasm(0x140001000, max_insns=2)
    assert len(insns) == 2
    assert insns[0]["mnemonic"] == "mov"
    assert insns[0]["mem_target"] is None


def test_build_cfg_bfs_truncation_prunes_dangling_and_preserves_ret_extra_edges(tmp_path):
    # Layout:
    #   0x1000: ret (low VA block)
    #   0x1010 (entry): jmp 0x1020 (EB 0E)
    #   0x1020: jmp 0x1000 (EB DE)
    code = bytearray([0x90] * 0x30)
    code[0x00] = 0xC3  # 0x1000: ret
    code[0x10] = 0xEB  # 0x1010: jmp +0x0E -> 0x1020
    code[0x11] = 0x0E
    code[0x20] = 0xEB  # 0x1020: jmp -0x22 -> 0x1000
    code[0x21] = 0xDE

    base = 0x140000000
    proj = karyo.from_raw_code("x86_64", base, base + 0x1000, bytes(code), tmp_path / "ws1")

    # With max_blocks=2 starting at 0x1010, BFS must keep 0x1010 and 0x1020 (NOT drop entry_va 0x1010
    # in favor of lower VA 0x1000) and prune dangling successor 0x1000 from 0x1020.
    cfg = proj.func(base + 0x1010).cfg(max_blocks=2)
    assert (base + 0x1010) in cfg.blocks
    assert (base + 0x1020) in cfg.blocks
    assert (base + 0x1000) not in cfg.blocks
    assert cfg.truncated is True
    assert list(cfg.blocks[base + 0x1020].successors) == []

    # Preserves extra_edges on `ret` instructions (e.g., push-ret dispatch)
    cfg_ret = proj.func(base + 0x1000).cfg(extra_edges={base + 0x1000: [base + 0x1010]})
    assert (base + 0x1010) in cfg_ret.blocks[base + 0x1000].successors
    assert cfg_ret.blocks[base + 0x1000].is_return_block is False


def test_explore_concolic_does_not_mutate_config_and_rejects_unknown_kwargs(tmp_path):
    # xor eax, eax; ret
    code = bytes([0x31, 0xC0, 0xC3])
    proj = karyo.from_raw_code("x86", 0x00400000, 0x00401000, code, tmp_path / "ws")
    fn = proj.func(0x00401000)

    cfg = ConcolicConfig()
    orig_entry = cfg.entry_va
    orig_stack_top = cfg.stack_top

    res = fn.explore_concolic(cfg)
    assert res.vm_exits >= 1
    assert cfg.entry_va == orig_entry
    assert cfg.stack_top == orig_stack_top

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        fn.explore_concolic(nonexistent_option=123)


def test_ssa_cfg_graph_queries_def_of_users_of_dominates_and_sccs():
    ir_text = """
    define i64 @test_fn(i64 %a, i1 %cond) {
    entry:
      %x = add i64 %a, 1
      br label %loop
    loop:
      %iv = phi i64 [ %x, %entry ], [ %iv_next, %loop ]
      %iv_next = add i64 %iv, 1
      %cmp = icmp ult i64 %iv_next, 10
      br i1 %cmp, label %loop, label %exit
    exit:
      ret i64 %iv_next
    }
    """
    ir = LiftedIR.from_ir(ir_text)
    blocks = {b.name: b for b in ir.blocks}
    assert list(blocks["entry"].preds) == []
    assert list(blocks["entry"].succs) == ["loop"]
    assert set(blocks["loop"].preds) == {"entry", "loop"}
    assert set(blocks["loop"].succs) == {"loop", "exit"}

    d = ir.def_of("%iv_next")
    assert d is not None and d.opcode == "add"
    assert ir.def_of("iv_next") is not None

    users = ir.users_of("%iv_next")
    user_opcodes = {u.opcode for u in users}
    assert {"phi", "icmp", "ret"} <= user_opcodes

    assert ir.dominates("entry", "loop") is True
    assert ir.dominates("entry", "exit") is True
    assert ir.dominates("loop", "exit") is True
    assert ir.dominates("exit", "loop") is False

    cfg_sccs = ir.sccs("cfg")
    assert {"loop"} in cfg_sccs
    ssa_sccs = ir.sccs("ssa")
    assert any({"%iv", "%iv_next"} <= comp for comp in ssa_sccs)


def test_phi_safe_verbs_fold_icmp_fold_branch_and_prune_switch():
    ir_text = """
    define i64 @test_verbs(i64 %x, i1 %c) {
    entry:
      %cmp = icmp eq i64 %x, 0
      br i1 %cmp, label %then_bb, label %else_bb
    then_bb:
      br label %merge
    else_bb:
      br label %merge
    merge:
      %res = phi i64 [ 11, %then_bb ], [ 22, %else_bb ]
      %z = zext i1 %c to i64
      %mul = mul i64 %z, 100
      %target = add i64 %mul, 200
      switch i64 %target, label %dead_default [
        i64 200, label %case_a
        i64 300, label %case_b
      ]
    case_a:
      %pa = phi i64 [ %res, %merge ]
      ret i64 %pa
    case_b:
      %pb = phi i64 [ %res, %merge ]
      ret i64 %pb
    dead_default:
      %pd = phi i64 [ %res, %merge ]
      ret i64 %pd
    }
    """
    ir = LiftedIR.from_ir(ir_text)

    # 1. fold_icmp
    cmp_inst = ir.def_of("%cmp")
    assert cmp_inst is not None
    assert ir.fold_icmp(cmp_inst, True) is True
    ok, err = ir.verify()
    assert ok, err

    # 2. fold_branch (keeps then_bb, updates merge PHI to remove else_bb)
    entry_term = ir.blocks[0].insts[-1]
    assert entry_term.opcode == "br"
    assert ir.fold_branch(entry_term, True) is True
    ok, err = ir.verify()
    assert ok, err
    assert "label %else_bb" not in ir.blocks[0].insts[-1].text

    # 3. prune_covered_switches: %target = zext(%c)*100 + 200 in {200, 300}, both covered!
    pruned = ir.prune_covered_switches()
    assert pruned == 1
    ok, err = ir.verify()
    assert ok, err
    assert "label %dead_default" not in ir.text.split("dead_default:")[0]


def test_fold_icmps_batch_atomic_and_stale_guard():
    ir_text = """
    define i64 @test_batch(i64 %x, i64 %y) {
    entry:
      %c1 = icmp eq i64 %x, 123
      %c2 = icmp ne i64 %y, 456
      %s1 = select i1 %c1, i64 10, i64 20
      %s2 = select i1 %c2, i64 1, i64 2
      %r = add i64 %s1, %s2
      ret i64 %r
    }
    """
    ir = LiftedIR.from_ir(ir_text)
    insts = ir.blocks[0].insts
    c1, c2, s1 = insts[0], insts[1], insts[2]

    # Conflicting values on same icmp fails atomically without mutating IR.
    with pytest.raises(RuntimeError):
        ir.fold_icmps([(c1, False), (c1, True)])
    assert "%c1 = icmp eq" in ir.text

    # Non-icmp instruction fails atomically without mutating IR.
    with pytest.raises(RuntimeError):
        ir.fold_icmps([(c1, False), (s1, True)])
    assert "%c1 = icmp eq" in ir.text

    # Batch fold replaces both in one verified pass.
    n = ir.fold_icmps([(c1, False), (c2, True)])
    assert n == 2
    ok, err = ir.verify()
    assert ok, err
    assert "icmp" not in ir.text
    ir.run_passes("function(instcombine,dce)")
    assert "ret i64 21" in ir.text

    # Stale handle rejected after mutation.
    with pytest.raises(RuntimeError):
        ir.fold_icmps([(c1, False)])


def test_prune_switch_default_preserves_phi_multiplicity():
    ir_text = """
    define i64 @test_sw_phi(i1 %b) {
    entry:
      %k = select i1 %b, i64 1, i64 2
      switch i64 %k, label %def_bb [
        i64 1, label %case1
        i64 2, label %case2
      ]
    case1:
      %p1 = phi i64 [ 10, %entry ]
      ret i64 %p1
    case2:
      %p2 = phi i64 [ 20, %entry ]
      ret i64 %p2
    def_bb:
      %pd = phi i64 [ 99, %entry ]
      ret i64 %pd
    }
    """
    ir = LiftedIR.from_ir(ir_text)
    sw = ir.blocks[0].insts[-1]
    assert sw.opcode == "switch"
    assert ir.prune_switch_default(sw, fallback_case_val=1) is True
    ok, err = ir.verify()
    assert ok, err
    # case1 is now default, case 1 arm removed -> case1 still has exactly 1 incoming edge from %entry
    assert "i64 1, label %case1" not in ir.text
    assert "label %case1 [" in ir.text


def test_mba_simplify_ring_cancel_disjoint_masks_and_select_cancel():
    """mba_simplify cancels ring-linear opposite multiples, merges disjoint AND masks,
    and distributes Add/Sub into single-use Select when an arm cancels a variable term."""
    ir_text = """
define i64 @test_ring_cancel(i64 %r15) {
entry:
  %rbp = mul i64 %r15, -2578038227735635447
  %r11_0 = mul i64 %r15, 2578038227735635447
  %r11_1 = add i64 %r11_0, %rbp
  %r11_2 = add i64 %r11_1, 87960931269216
  ret i64 %r11_2
}

define i64 @test_disjoint_masks(i64 %x, i64 %y) {
entry:
  %a = and i64 %x, 4294967295
  %b = and i64 %x, 1095216660480
  %c = and i64 %x, -1099511627776
  %d = sub i64 %a, %y
  %e = add i64 %d, %b
  %f = add i64 %e, %c
  ret i64 %f
}

define i64 @test_select_cancel(i1 %cond, i64 %x, i64 %a) {
entry:
  %m1 = mul i64 %x, -2578038227735635447
  %m2 = mul i64 %x, 2578038227735635447
  %s0 = add i64 %a, %m2
  %sel = select i1 %cond, i64 %s0, i64 0
  %out = add i64 %sel, %m1
  ret i64 %out
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir.run_passes("mba_simplify,function(instcombine,dce)")
    ok, err = ir.verify()
    assert ok, err

    txt = ir.text
    assert "ret i64 87960931269216" in txt
    assert "sub i64 %x, %y" in txt
    assert "4294967295" not in txt
    assert "1095216660480" not in txt
    # Only the negative multiple survives on the false arm of select; the positive multiple is gone.
    assert " 2578038227735635447" not in txt
    assert "select i1 %cond, i64 %a," in txt


def test_mba_simplify_bool_linear_interpolation_and_select_store_arena_sroa():
    """mba_simplify lowers boolean linear interpolation (`a + (b - a)*bit01`, `a - (a - b)*bit01`,
    `C0 + C1*bit01`, `C0 + (x - C0)*bit01`) to SelectInst (Z3-proven equivalent), and
    promote_memory_arena splits predicated select stores so arenas SROA without escaping."""
    ir_text = """
define i64 @test_bool_lerp(i64 %a, i64 %b, i64 %raw) {
entry:
  %bit = and i64 %raw, 1
  %d1 = sub i64 %b, %a
  %m1 = mul i64 %d1, %bit
  %r1 = add i64 %a, %m1

  %d2 = add i64 %a, -1000
  %m2 = mul i64 %d2, %bit
  %r2 = sub i64 %a, %m2

  %m3 = mul i64 %bit, -848
  %r3 = add i64 %m3, 5497558203776

  %d4 = add i64 %b, -5497558203000
  %m4 = mul i64 %d4, %bit
  %r4 = add i64 %m4, 5497558203000

  %s1 = add i64 %r1, %r2
  %s2 = add i64 %r3, %r4
  %out = add i64 %s1, %s2
  ret i64 %out
}
"""
    orig = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    opt = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    opt.run_passes("mba_simplify,function(instcombine,dce)")
    ok, err = opt.verify()
    assert ok, err
    assert "mul i64" not in opt.text, f"Expected all boolean lerp muls eliminated:\n{opt.text}"
    assert "select i1" in opt.text, f"Expected SelectInst lowering:\n{opt.text}"

    proof = karyo.z3.verify_equiv(orig, opt)
    assert proof.equivalent, f"Z3 equivalence failed: {proof}\n{opt.text}"

    # Verify predicated store between dummy stack slot and heap ptr splits cleanly and unlocks SROA.
    arena_ir = """
define i64 @test_pred_store(i64 %dst, i64 %raw) {
entry:
  %bit = and i64 %raw, 1
  ; Constant write to stack slot +0x100 (0x5000000100 = 343597383936)
  store i64 42, ptr addrspace(1) inttoptr (i64 343597383936 to ptr addrspace(1)), align 8
  ; Predicated store to either real heap `%dst` (bit=1) or dummy stack slot +0x200 (0x5000000200 = 343597384192, bit=0)
  %d = add i64 %dst, -343597384192
  %m = mul i64 %d, %bit
  %addr = add i64 %m, 343597384192
  %p = inttoptr i64 %addr to ptr addrspace(1)
  store i64 99, ptr addrspace(1) %p, align 8
  ; Predicated store between two constant stack slots (+0x100 vs +0x200)
  %m2 = mul i64 %bit, -256
  %addr2 = add i64 %m2, 343597384192
  %p2 = inttoptr i64 %addr2 to ptr addrspace(1)
  store i64 77, ptr addrspace(1) %p2, align 8
  ; Reload stack slot +0x100 -> must become `select i1 %cond, i64 77, i64 42` with zero alloca!
  %v = load i64, ptr addrspace(1) inttoptr (i64 343597383936 to ptr addrspace(1)), align 8
  ret i64 %v
}
"""
    mod_a = karyo.module_from_ir(arena_ir, arch="x86_64", entry_va=0x140001000)
    mod_a.run_passes("mba_simplify,function(instcombine,dce)")
    promoted = mod_a.promote_memory_arena(0x5000000000, 0x400, "test_cstack", zero_init=True)
    assert promoted >= 4, f"Expected >= 4 arena ops promoted, got {promoted}:\n{mod_a.text}"
    mod_a.run_passes("function(sroa,early-cse,instcombine,dse,adce,simplifycfg)")
    ok, err = mod_a.verify()
    assert ok, err
    assert "alloca" not in mod_a.text, f"Expected test_cstack completely promoted by SROA:\n{mod_a.text}"
    assert "select i1" in mod_a.text and "77" in mod_a.text and "42" in mod_a.text, mod_a.text
    assert "store i64 99, ptr addrspace(1)" in mod_a.text, mod_a.text

    # Correlated `{0,1}` leaves (`and x, 1` vs `trunc x to i1`) must share one boolean variable
    # in eval_boolean_cone so opposite terms cancel rather than fabricating impossible values.
    corr_ir = """
define i64 @test_corr_bit0(i64 %x) {
entry:
  %b_and = and i64 %x, 1
  %b_tr = trunc i64 %x to i1
  %neg = mul i64 %b_and, -375176
  %sel = select i1 %b_tr, i64 5369094349, i64 5368719173
  %sum = add i64 %neg, %sel
  ret i64 %sum
}
"""
    mod_c = karyo.module_from_ir(corr_ir, arch="x86_64", entry_va=0x140001000)
    sum_ins = next(ins for bb in mod_c.blocks for ins in bb.insts if ins.opcode == "add")
    vals = mod_c.eval_boolean_cone(sum_ins, strict_01=True)
    assert vals == [5368719173], f"Expected correlated bit-0 cancellation to [5368719173], got {vals}"


def test_native_ir_verbs_canonicalize_calls_iat_and_split_allocas():
    """Verify canonicalize_constant_calls, replace_call_with_iat, split_overlapping_allocas, and cobra budget."""
    ir_text = """
define i64 @fn(i64 %a, i64 %b) {
entry:
  %buf = alloca [16 x i8], align 16
  store i64 %a, ptr %buf, align 8
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 %b, ptr %p8, align 8
  %wide = load i128, ptr %buf, align 16
  %lo = trunc i128 %wide to i64
  %hi_sh = lshr i128 %wide, 64
  %hi = trunc i128 %hi_sh to i64
  %r1 = call i64 inttoptr (i64 5368713216 to ptr)(i64 %lo, i64 %hi)
  %r2 = call i64 inttoptr (i64 5368717312 to ptr)(i64 %r1, i64 0)
  %sum = add i64 %r1, %r2
  ret i64 %sum
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)

    # 1. split_overlapping_allocas splits i128 load on non-escaping alloca so SROA promotes it
    n_split = ir.split_overlapping_allocas()
    assert n_split == 1
    ir.run_passes("function(sroa,instcombine,dce)")
    assert "alloca" not in ir.text

    # 2. canonicalize_constant_calls rewrites only in-range inttoptr calls to @sub_* + !karyo.extern_syms
    n_canon = ir.canonicalize_constant_calls([(0x140001000, 0x140002000)])
    assert n_canon == 1
    assert "@sub_140001000(" in ir.text
    assert 0x140001000 in ir.external_call_targets
    assert 0x140002000 not in ir.external_call_targets

    # Canonicalize remaining call without range filter
    assert ir.canonicalize_constant_calls() == 1
    assert "@sub_140002000(" in ir.text

    # 3. replace_call_with_iat replaces @sub_140002000 with ptrtoint @__karyo_iat_ZwOpenKey
    target_call = next(
        ins for bb in ir.blocks for ins in bb.insts if ins.opcode == "call" and ins.callee == "sub_140002000"
    )
    assert ir.replace_call_with_iat(target_call, "ZwOpenKey")
    assert "@__karyo_iat_ZwOpenKey" in ir.text
    assert "ptrtoint" in ir.text

    # 4. cobra_simplify accepts total_timeout_ms and max_exprs budgets cleanly
    assert ir.cobra_simplify(verify_z3=True, total_timeout_ms=500, max_exprs=10) == 0
    ok, err = ir.verify()
    assert ok, err


def test_concolic_custom_opt_pipeline(tmp_path):
    """ConcolicConfig.opt_pipeline overrides the Round-3 O3 pass pipeline cleanly."""
    # mov rax, rcx; add rax, rdx; ret
    code = bytes.fromhex("48 89 c8 48 01 d0 c3")
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "opt_pipe_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=2,
        optimize=True,
        opt_pipeline="cleanup_split_phis,function(early-cse,instcombine<no-verify-fixpoint>,adce,simplifycfg)",
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert "add i64" in res.ir.text


def test_concolic_diagnostics_regs_only_hash_regs_and_no_callback_cycle(tmp_path):
    """Verify JumpIndirectSiteInfo diagnostics, opt_level='regs_only', hash_regs_in_ranges, and callback cleanup."""
    # Indirect jump to symbolic rcx: jmp rcx (FF E1)
    code = bytes.fromhex("ff e1")
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "diag_ws")

    called = [0]

    def key_fn(st, next_va, h):
        called[0] += 1
        return h

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        opt_level="regs_only",
        node_key=karyo.NodeKeySpec(
            hash_regs_in_ranges=[(0x140001000, 0x140002000)],
            custom_key_fn=key_fn,
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    # regs_only promotes %karyo_regs to SSA (no %karyo_regs alloca left)
    assert "%karyo_regs = alloca" not in res.ir.text
    assert len(res.jump_indirect_sites) == 1
    site = res.jump_indirect_sites[0]
    assert site.target_kind == "symbolic"
    assert site.two_vals is None
    assert site.target_expr_preview != ""


def test_project_fast_create_func_containing_emulate_input_case_ret_edges_and_per_vector_verify(tmp_path):
    """Verify discover_functions=False, func_containing, emulate(input_case=...), ret edges, and per-vector verify."""
    # Function at 0x140001000:
    #   push 0x140001009; ret   (internal ret dispatch -> 0x140001009)
    # 0x140001009:
    #   mov eax, [rcx]          ; read 32-bit int from InputCase buffer arg0
    #   add eax, edx            ; add arg1
    #   ret
    code = bytes.fromhex(
        "48 b8 09 10 00 40 01 00 00 00 "  # movabs rax, 0x140001009 (10 bytes: 0x00..0x09 -> wait, target is +12!)
    )
    # Exact layout:
    # +0x00: movabs rax, 0x14000100c (10 bytes)
    # +0x0a: push rax                (1 byte)
    # +0x0b: ret                     (1 byte) -> lands at 0x14000100c
    # +0x0c: mov eax, [rcx]          (2 bytes)
    # +0x0e: add eax, edx            (2 bytes)
    # +0x10: ret                     (1 byte)
    code = bytes.fromhex("48 b8 0c 10 00 40 01 00 00 00 50 c3 8b 01 01 d0 c3")
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "emu_ws")

    # 1. func_containing maps interior VA to function entry
    fn_hit = proj.func_containing(0x14000100C)
    assert fn_hit is not None and fn_hit.va == 0x140001000
    assert proj.func_containing(0x140099999) is None

    # 2. emulate with InputCase (buffer arg0 + scalar arg1) + observed_indirect_edges records internal ret at 0x14000100b
    ic = karyo.InputCase(args=[(100).to_bytes(4, "little"), 23])
    eres = proj.emulate(0x140001000, input_case=ic, record_trace=True)
    assert eres.halted_cleanly
    assert (eres.final_regs["rax"] & 0xFFFFFFFF) == 123
    assert 0x14000100B in eres.observed_indirect_edges
    assert 0x14000100C in eres.observed_indirect_edges[0x14000100B]

    # 3. discover_functions=False on a PE image + per-vector verify_by_emulation results
    from test_concolic_soundness_and_effects import build_pe64_three_sections

    text = bytearray(0x200)
    text[: len(code)] = code
    pe_path = tmp_path / "fast_create.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj_fast = karyo.create(pe_path, tmp_path / "fast_ws", discover_functions=False)
    assert proj_fast.functions == []
    fn = proj_fast.add_function(0x140001000, name="test_fn", size_hint=len(code))
    res = proj_fast.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=2))
    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[
            karyo.InputCase(args=[(10).to_bytes(4, "little"), 5]),
            karyo.InputCase(args=[(20).to_bytes(4, "little"), 7]),
        ],
    )
    assert diff.passed
    assert len(diff.results) == 2
    assert all(r.status == "match" for r in diff.results)
    assert diff.results[0].expected_ret == 15 and diff.results[1].expected_ret == 27


def test_mba_simplify_same_condition_select_pair_collapse(tmp_path):
    """Pattern 7a collapses same-condition and inverted-condition select pairs in linear forms."""
    ir_text = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @select_pair_collapse(i64 %cond_raw, i64 %a, i64 %b, i64 %phi) {
entry:
  %c = icmp eq i64 %cond_raw, 0
  ; Direct select-pair collapse: select(c, a, b) + select(c, 0, a - b) == a
  %s0 = select i1 %c, i64 %a, i64 %b
  %diff = sub i64 %a, %b
  %s1 = select i1 %c, i64 0, i64 %diff
  %sum = add i64 %s1, %s0
  %cancel = sub i64 %sum, %a
  %out1 = add i64 %cancel, %phi

  ; Inverted-condition select-pair collapse: select(c, a, b) + select(!c, a - b, 0) == a
  %nc = xor i1 %c, true
  %s2 = select i1 %c, i64 %a, i64 %b
  %s3 = select i1 %nc, i64 %diff, i64 0
  %sum2 = add i64 %s2, %s3
  %cancel2 = sub i64 %sum2, %a

  ; Single-use select-pair merge with cancellation:
  ;   select(c, phi + a, b) + select(c, -a, 7) -> select(c, phi, b + 7)
  %pa = add i64 %phi, %a
  %na = sub i64 0, %a
  %s4 = select i1 %c, i64 %pa, i64 %b
  %s5 = select i1 %c, i64 %na, i64 7
  %merged = add i64 %s4, %s5

  %r0 = add i64 %out1, %cancel2
  %r1 = add i64 %r0, %merged
  ret i64 %r1
}
"""
    ir_orig = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir_opt = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir_opt.run_passes("mba_simplify,function(instcombine<no-verify-fixpoint>,dce,adce)")
    ok, err = ir_opt.verify()
    assert ok, err

    # %s0+%s1-%a and %s2+%s3-%a both vanish completely, leaving only the single merged select.
    assert ir_opt.text.count(" select ") == 1, f"Expected redundant select pairs to collapse:\n{ir_opt.text}"
    # Formal Z3 equivalence check against the unsimplified IR.
    eq = karyo.z3.verify_equiv(ir_orig, ir_opt)
    assert eq.equivalent, f"Select pair collapse broke Z3 equivalence:\n{ir_opt.text}"


def test_concolic_local_frame_negative_stack_const_and_full_top_sizing(tmp_path):
    """Negative synthetic stack constants (-sva) cancel cleanly and %karyo_local_frame spans up to stack_top."""
    import re
    import struct
    from test_concolic_soundness_and_effects import build_pe64_three_sections

    # 0x140001000:
    #   push rbx                    ; 53
    #   push rsi                    ; 56
    #   mov rbx, rcx                ; 48 89 cb
    #   mov rsi, rdx                ; 48 89 d6
    #   sub rsp, 0x208              ; 48 81 ec 08 02 00 00  (16-byte stack aligned for calls)
    #   lea rcx, [rsp + 0x20]       ; 48 8d 4c 24 20
    #   call 0x140001100            ; e8 <rel32> -> ext_id returns rcx (rsp + 0x20)
    #   lea r8, [rsp + 0x20]        ; 4c 8d 44 24 20
    #   sub rax, r8                 ; 4c 29 c0   -> canonicalizes to add %call_ret, -sva
    #   xor edx, edx                ; 31 d2
    #   test bl, 1                  ; f6 c3 01
    #   cmovz rax, rdx              ; 48 0f 44 c2 -> select(bit, %call_ret - p0, 0) keeps -sva uncancelled
    #   lea r9, [rsp + 0x180]       ; 4c 8d 8c 24 80 01 00 00
    #   add rax, r9                 ; 4c 01 c8   -> select(bit, %call_ret - p0, 0) + p1 (at +0x160 past p0!)
    #   mov [rax], rsi              ; 48 89 30   -> stores rdx into local frame at +0x160 past p0
    #   mov rcx, rax                ; 48 89 c1
    #   call 0x140001110            ; e8 <rel32> -> ext_read returns *(uint64_t*)rcx
    #   add rsp, 0x208              ; 48 81 c4 08 02 00 00
    #   pop rsi                     ; 5e
    #   pop rbx                     ; 5b
    #   ret                         ; c3
    entry = bytearray()
    entry += bytes.fromhex("53 56 48 89 cb 48 89 d6")
    entry += bytes.fromhex("48 81 ec 08 02 00 00")
    entry += bytes.fromhex("48 8d 4c 24 20")
    call1_off = len(entry)
    entry += b"\xe8" + struct.pack("<i", 0x100 - (call1_off + 5))
    entry += bytes.fromhex("4c 8d 44 24 20")
    entry += bytes.fromhex("4c 29 c0")
    entry += bytes.fromhex("31 d2 f6 c3 01 48 0f 44 c2")
    entry += bytes.fromhex("4c 8d 8c 24 80 01 00 00")
    entry += bytes.fromhex("4c 01 c8")
    entry += bytes.fromhex("48 89 30 48 89 c1")
    call2_off = len(entry)
    entry += b"\xe8" + struct.pack("<i", 0x110 - (call2_off + 5))
    entry += bytes.fromhex("48 81 c4 08 02 00 00 5e 5b c3")

    # 0x140001100 (ext_id):   mov rax, rcx; ret
    # 0x140001110 (ext_read): mov rax, [rcx]; ret
    helper_id = bytes.fromhex("48 89 c8 c3")
    helper_read = bytes.fromhex("48 8b 01 c3")

    text = bytearray(0x200)
    text[: len(entry)] = entry
    text[0x100 : 0x100 + len(helper_id)] = helper_id
    text[0x110 : 0x110 + len(helper_read)] = helper_read

    pe_path = tmp_path / "neg_stack_frame.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "neg_stack_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="neg_stack_fn", size_hint=len(entry))

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="neg_stack_fn",
        num_args=2,
        optimize=True,
        call_boundary=karyo.CallBoundarySpec(
            entry_va=0x140001000,
            entry_end_va=0x140001080,
            native_call_ranges=[(0x140001100, 0x140001140)],
            custom_symbols={
                0x140001100: ("ext_id", 1),
                0x140001110: ("ext_read", 1),
            },
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err

    # No surviving synthetic stack constants in the function body (positive 0x5000000fxxxx or negative -0x5000000fxxxx).
    fn_body = res.ir.text.split("!karyo.local_frame")[0]
    assert "879609312" not in fn_body, f"Synthetic stack VA leaked into final IR:\n{res.ir.text}"
    assert "-879609312" not in fn_body, f"Negated synthetic stack VA leaked into final IR:\n{res.ir.text}"

    # Verify %karyo_local_frame / stack arena covers up to stack_top (>= 0x1e0 bytes) so +0x160 is in-bounds.
    m_alloca = re.search(r"%(?:karyo_local_frame|karyo_cstack[^\s]*)\s*=\s*alloca\s*\[(\d+)\s*x\s*i8\]", res.ir.text)
    assert m_alloca is not None, f"Expected local stack frame alloca in IR:\n{res.ir.text}"
    assert int(m_alloca.group(1)) >= 0x1E0, f"Local frame alloca under-sized ({m_alloca.group(1)} B):\n{res.ir.text}"

    # End-to-end COFF + PE patch + Unicorn behavioral parity check.
    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[
            karyo.InputCase(args=[0, 0x1122334455667788]),
            karyo.InputCase(args=[1, 0xCAFEBABEDEADBEEF]),
        ],
    )
    assert diff.passed, f"Unicorn parity failed:\n{diff.results}\nIR:\n{res.ir.text}"


def test_mba_simplify_odd_affine_modular_inverse_icmp_switch_and_lsb():
    """Odd-affine modular inverse simplifies icmp eq/ne, switch conditions, and odd-mul LSB extraction."""
    odd_k = -2662801631726918529
    add_k = 1234567
    target_u64 = (42 * odd_k + add_k) & ((1 << 64) - 1)
    target_i64 = target_u64 - (1 << 64) if target_u64 >= (1 << 63) else target_u64
    ir_text = f"""
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @odd_affine_test(i64 %x, i64 %y) {{
entry:
  %bit = and i64 %x, 1
  ; Switch on odd-affine transform of a {{0, 1}} bit: bit * (-170267) + 5372393146
  %m0 = mul i64 %bit, -170267
  %sw_cond = add i64 %m0, 5372393146
  switch i64 %sw_cond, label %dead [
    i64 5372393146, label %arm0
    i64 5372222879, label %arm1
  ]

arm0:
  ; (y * odd + K) == (42 * odd + K) <=> y == 42
  %my = mul i64 %y, {odd_k}
  %ay = add i64 %my, {add_k}
  %eq = icmp eq i64 %ay, {target_i64}
  ; (y * odd) & 1 == y & 1
  %lsb = and i64 %my, 1
  %r0 = select i1 %eq, i64 100, i64 %lsb
  ret i64 %r0

arm1:
  ; On arm1, bit == 1, so (bit * odd) & 1 must simplify to 1 via GVN/CVP after switch unwrapping!
  %m1 = mul i64 %bit, {odd_k}
  %b1 = and i64 %m1, 1
  %r1 = add i64 %b1, 200
  ret i64 %r1

dead:
  ret i64 999
}}
"""
    ir_orig = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir_opt = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir_opt.run_passes(
        "mba_simplify,branch_cond_prop,function(instcombine<no-verify-fixpoint>,simplifycfg,gvn,correlated-propagation,instcombine<no-verify-fixpoint>,simplifycfg,dce)"
    )
    ok, err = ir_opt.verify()
    assert ok, err

    assert "mul i64" not in ir_opt.text, f"Expected all odd-affine multiplies eliminated:\n{ir_opt.text}"
    assert "icmp eq i64 %y, 42" in ir_opt.text, f"Expected modular inverse to recover y == 42:\n{ir_opt.text}"
    assert "201" in ir_opt.text and "200" not in ir_opt.text, (
        f"Expected dominating bit == 1 to fold arm1 to constant 201:\n{ir_opt.text}"
    )
    eq = karyo.z3.verify_equiv(ir_orig, ir_opt)
    assert eq.equivalent, f"Odd-affine modular inverse broke Z3 equivalence:\n{ir_opt.text}"


def test_finite_set_prop_phi_bit_invariant():
    """Finite-set lattice propagation proves loop-carried bit invariants that single-constant SCCP drops to Top."""
    # Positive case: PHI alternates between two distinct ODD constants (8266150012069388975 and -7830945847490261643),
    # with an unreachable EVEN select arm gated on `trunc %phi to i1`. Bit 0 is provably 1 on all iterations!
    ir_odd = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @odd_loop_invariant(i64 %n, i64 %flag) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %state = phi i64 [ 8266150012069388975, %entry ], [ %state.next, %loop ]
  %bit1 = trunc i64 %state to i1
  %s0 = select i1 %bit1, i64 8266150012069388975, i64 -5928736942442743234
  %cond = icmp eq i64 %i, %flag
  %state.next = select i1 %cond, i64 -7830945847490261643, i64 %s0
  %lsb = and i64 %state, 1
  %i.next = add i64 %i, 1
  %done = icmp uge i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i64 %lsb
}
"""
    mod_odd = karyo.module_from_ir(ir_odd, arch="x86_64", entry_va=0x140001000)
    mod_odd.run_passes("finite_set_prop,function(instcombine<no-verify-fixpoint>,dce,adce,simplifycfg)")
    ok, err = mod_odd.verify()
    assert ok, err
    assert "ret i64 1" in mod_odd.text, f"Expected loop-carried odd invariant to fold ret to 1:\n{mod_odd.text}"
    assert "-5928736942442743234" not in mod_odd.text, f"Dead even arm should vanish:\n{mod_odd.text}"

    # Negative soundness case: if the alternate constant is EVEN (-7830945847490261642), bit 0 is NOT invariant!
    ir_even = ir_odd.replace("-7830945847490261643", "-7830945847490261642")
    mod_even = karyo.module_from_ir(ir_even, arch="x86_64", entry_va=0x140001000)
    mod_even.run_passes("finite_set_prop,function(instcombine<no-verify-fixpoint>,dce,adce,simplifycfg)")
    ok, err = mod_even.verify()
    assert ok, err
    assert "ret i64 1" not in mod_even.text, f"Soundness violation: folded non-invariant bit 0:\n{mod_even.text}"
    assert "-5928736942442743234" in mod_even.text, f"Reachable even arm must be preserved:\n{mod_even.text}"


def test_branch_cond_prop_lowers_select_tree_switch_and_specializes_uses():
    """branch_cond_prop lowers switch(select-tree of constants) to br i1, sinks pure chains, and specializes selects."""
    # 1. Acyclic 3-way select-tree switch verified formally with Z3.
    ir_acyclic = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @switch_select_acyclic(i64 %a, i64 %b, i64 %base) {
entry:
  %c1 = icmp eq i64 %a, 7
  %c2_raw = icmp eq i64 %b, 13
  %c2 = freeze i1 %c2_raw
  %v_inner = select i1 %c2, i64 %a, i64 %b
  %v_outer = select i1 %c1, i64 999, i64 %v_inner
  %k_sel = select i1 %c2, i64 -2683593091081662187, i64 0
  %sub_k = sub i64 %k_sel, %base
  %addr_k = add i64 %sub_k, 2110364470893761988
  %sw_inner = select i1 %c2, i64 5369293326, i64 5369441054
  %sw_outer = select i1 %c1, i64 5369306213, i64 %sw_inner
  switch i64 %sw_outer, label %common.ret [
    i64 5369441054, label %arm_false
    i64 5369293326, label %arm_c2_true
    i64 5369306213, label %arm_c1_true
  ]

arm_c1_true:
  %r1 = add i64 %v_outer, 1
  br label %common.ret

arm_c2_true:
  %lsb = and i64 %k_sel, 1
  %r2 = xor i64 %addr_k, %lsb
  %r2b = add i64 %r2, %v_outer
  br label %common.ret

arm_false:
  %r3 = add i64 %v_outer, 2
  br label %common.ret

common.ret:
  %retv = phi i64 [ 0, %entry ], [ %r1, %arm_c1_true ], [ %r2b, %arm_c2_true ], [ %r3, %arm_false ]
  ret i64 %retv
}
"""
    mod_orig = karyo.module_from_ir(ir_acyclic, arch="x86_64", entry_va=0x140001000)
    mod_opt = karyo.module_from_ir(ir_acyclic, arch="x86_64", entry_va=0x140001000)
    mod_opt.run_passes("branch_cond_prop,function(instcombine<no-verify-fixpoint>,dce,simplifycfg)")
    ok, err = mod_opt.verify()
    assert ok, err
    assert "switch i64" not in mod_opt.text, f"Expected switch on select tree lowered to branches:\n{mod_opt.text}"
    assert "select i1" not in mod_opt.text, f"Expected correlated selects specialized away on all arms:\n{mod_opt.text}"
    assert "1000" in mod_opt.text, f"Expected arm_c1_true to fold v_outer+1 -> 1000:\n{mod_opt.text}"
    eq = karyo.z3.verify_equiv(mod_orig, mod_opt)
    assert eq.equivalent, f"branch_cond_prop broke Z3 equivalence:\n{mod_opt.text}"

    # 2. Self-looping switch with PHI update on back-edge and dead default block.
    ir_loop = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @switch_select_self_loop(i64 %n, i64 %base) {
entry:
  br label %loop

loop:
  %acc = phi i64 [ 10, %entry ], [ %next_acc, %loop ]
  %i = phi i64 [ 0, %entry ], [ %i_next, %loop ]
  %i_next = add i64 %i, 1
  %c_abort = icmp eq i64 %acc, 777
  %c_done = icmp uge i64 %i_next, %n
  %t_val = add i64 %acc, 5
  %f_val = add i64 %acc, 1
  %v_inner = select i1 %c_done, i64 %t_val, i64 %f_val
  %next_acc = select i1 %c_abort, i64 42, i64 %v_inner
  %k_sel = select i1 %c_done, i64 100, i64 0
  %k_off = sub i64 %k_sel, %base
  %sw_in = select i1 %c_done, i64 200, i64 100
  %sw_out = select i1 %c_abort, i64 300, i64 %sw_in
  switch i64 %sw_out, label %dead_def [
    i64 100, label %loop
    i64 200, label %exit_done
    i64 300, label %exit_abort
  ]

exit_done:
  %out_d = add i64 %next_acc, %k_off
  ret i64 %out_d

exit_abort:
  ret i64 %next_acc

dead_def:
  ret i64 -1
}
"""
    mod_loop = karyo.module_from_ir(ir_loop, arch="x86_64", entry_va=0x140001000)
    mod_loop.run_passes("branch_cond_prop,function(instcombine<no-verify-fixpoint>,dce,simplifycfg)")
    ok, err = mod_loop.verify()
    assert ok, err
    assert "switch i64" not in mod_loop.text, f"Expected self-loop select switch lowered:\n{mod_loop.text}"
    assert "select i1" not in mod_loop.text, f"Expected loop/exit selects specialized away:\n{mod_loop.text}"
    assert "[ 42, %loop ]" in mod_loop.text or "ret i64 42" in mod_loop.text, (
        f"Expected exit_abort specialized to 42:\n{mod_loop.text}"
    )
    assert "105" in mod_loop.text, f"Expected exit_done to fold (acc+5)+(100-base) -> (acc-base)+105:\n{mod_loop.text}"
    assert "dead_def" not in mod_loop.text and "ret i64 -1" not in mod_loop.text, (
        f"Expected unreachable default pruned:\n{mod_loop.text}"
    )


def test_site_targets_closing_loop_backedge_stays_open_for_exit(tmp_path):
    """Closing a CFG loop backedge via site_targets keeps .fswdef open even when loop header state is already symbolic."""
    import struct
    from test_concolic_soundness_and_effects import build_pe64_three_sections

    # 0x140001000 (entry):
    #   mov r9, rcx            ; 49 89 c9  (r9 = (rcx << 1) - (rcx + rcx): symbolic in concolic, 0 in InstCombine)
    #   shl r9, 1              ; 49 d1 e1
    #   mov rax, rcx           ; 48 89 c8
    #   add rax, rcx           ; 48 01 c8
    #   sub r9, rax            ; 49 29 c1
    #   mov rax, r9            ; 4c 89 c8
    #   mov rdx, r9            ; 4c 89 ca
    #   mov r8, 0x140001040    ; 49 b8 40 10 00 40 01 00 00 00
    #   test cl, 1             ; f6 c1 01  (diamond join strips TwoVal origin_ids on flags at 0x140001040 in r0)
    #   jz +5                  ; 74 05
    #   add rdx, r8            ; 4c 01 c2
    #   jmp 0x140001040        ; eb 17
    #   add rdx, r8            ; 4c 01 c2
    #   jmp 0x140001040        ; eb 12
    # 0x140001040 (loop):
    #   add rax, 1             ; 48 83 c0 01
    #   cmp rax, 4             ; 48 83 f8 04  (CF=1 iff rax < 4)
    #   sbb rdx, rdx           ; 48 19 d2     (rdx = -1 if rax < 4 else 0; branchless, no intra-insn fork)
    #   inc rdx                ; 48 ff c2     (rdx = 0 if rax < 4 else 1)
    #   shl rdx, 6             ; 48 c1 e2 06  (rdx = 0 if rax < 4 else 0x40)
    #   add rdx, r9            ; 4c 01 ca     (suppresses TwoVal in concolic; InstCombine folds rdx + 0 -> rdx)
    #   mov r8, 0x140001040    ; 49 b8 40 10 00 40 01 00 00 00
    #   add rdx, r8            ; 4c 01 c2
    #   jmp rdx                ; ff e2
    # 0x140001080 (exit):
    #   ret                    ; c3 (returns rax == 4)
    text = bytearray(0x100)
    entry_code = (
        bytes.fromhex("49 89 c9 49 d1 e1 48 89 c8 48 01 c8 49 29 c1 4c 89 c8 4c 89 ca 49 b8")
        + struct.pack("<Q", 0x140001040)
        + bytes.fromhex("f6 c1 01 74 05 4c 01 c2 eb 17 4c 01 c2 eb 12")
    )
    loop_code = (
        bytes.fromhex("48 83 c0 01 48 83 f8 04 48 19 d2 48 ff c2 48 c1 e2 06 4c 01 ca 49 b8")
        + struct.pack("<Q", 0x140001040)
        + bytes.fromhex("4c 01 c2 ff e2")
    )
    text[0x00 : len(entry_code)] = entry_code
    text[0x40 : 0x40 + len(loop_code)] = loop_code
    text[0x80:0x81] = b"\xc3"

    pe_path = tmp_path / "cycle_site_targets.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "cycle_st_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="cycle_loop_fn", size_hint=0x81)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="cycle_loop_fn",
        num_args=1,
        symbolic_regs=["RCX"],
        optimize=True,
        resolve_indirect_finite_domain=False,
        node_key=karyo.NodeKeySpec(dispatcher_ranges=[(0x140001000, 0x140001100)]),
    )

    # Round 0: iteration 1 only -> LLVM folds r9 == 0, rax == 1 != 4 -> only backedge 0x140001040 visible.
    r0 = proj.explore_concolic(cfg)
    assert len(r0.jump_indirect_sites) == 1
    s0 = r0.jump_indirect_sites[0]

    # Round 1: inject single cycle-closing backedge [0x140001040].
    # Because loop header already had fully widened symbolic state in ConcolicState, it does NOT widen or re-emit,
    # yet closing the backedge MUST keep .fswdef open so the newly-exposed loop exit is discoverable!
    r1 = proj.explore_concolic(cfg, resume_from=r0, resume_ir=r0.ir, site_targets={s0.site_id: [0x140001040]})
    assert r1.merge_widens == r0.merge_widens, f"Expected zero re-widening on backedge merge: r0={r0}, r1={r1}"
    assert r1.nodes_emitted == r0.nodes_emitted, f"Expected zero re-emission on backedge merge: r0={r0}, r1={r1}"
    assert len(r1.jump_indirect_sites) == 1, f"Closing loop backedge prematurely sealed exit:\n{r1.ir.text}"
    s1 = r1.jump_indirect_sites[0]

    # Verify the newly opened .fswdef site now exposes the loop exit 0x140001080!
    by_pos = {(ins.bb_index, ins.inst_index): ins for bb in r1.ir.blocks for ins in bb.insts}
    ji = next(ins for ins in by_pos.values() if ins.is_karyo_indirect_br() and ins.callee == "karyo.jump_indirect")
    tgt_op = ji.operands[0]
    if tgt_op.is_const:
        exit_targets = [tgt_op.const_int]
    else:
        exit_targets = r1.ir.eval_boolean_cone(by_pos[(tgt_op.def_bb_index, tgt_op.def_inst_index)], strict_01=True)
    assert 0x140001080 in exit_targets, f"Expected loop exit 0x140001080, got {exit_targets}\n{r1.ir.text}"

    # Round 2: resume with discovered exit -> forward exit closes .fswdef cleanly and matches Unicorn!
    r2 = proj.explore_concolic(cfg, resume_from=r1, resume_ir=r1.ir, site_targets={s1.site_id: exit_targets})
    assert len(r2.jump_indirect_sites) == 0, f"Expected all sites closed:\n{r2.ir.text}"
    assert r2.vm_exits >= 1
    diff = fn.verify_by_emulation(
        r2.ir,
        inputs=[karyo.InputCase(args=[0]), karyo.InputCase(args=[12345])],
    )
    assert diff.passed, f"Unicorn parity failed: {diff.results}\n{r2.ir.text}"


def test_localize_stack_frame_persists_metadata_and_rewrites_post_o3_constants():
    """localize_stack_frame rewrites post-O3 ptr inttoptr & integer synthetic stack VAs and grows %karyo_local_frame."""
    # Start with a module carrying !karyo.local_frame metadata (existing 0x100-byte frame covering
    # [0x5000000fff00, 0x500000100000)) and newly-exposed post-O3 synthetic stack addresses including
    # a lower address (0x5000000ffe80) that forces downward frame growth plus addrspace(0) ptr inttoptr.
    ir_text = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @post_o3_stack_leak(i64 %flag, ptr %ext_ptr) {
entry:
  %karyo_local_frame = alloca [256 x i8], align 16
  %local_frame_base = ptrtoint ptr %karyo_local_frame to i64
  %cond = icmp ne i64 %flag, 0
  %p0 = select i1 %cond, ptr inttoptr (i64 87960931270472 to ptr), ptr %ext_ptr
  store i64 42, ptr inttoptr (i64 87960931270272 to ptr), align 8
  %v0 = load i64, ptr inttoptr (i64 87960931270272 to ptr), align 8
  %v1 = load i64, ptr %p0, align 8
  %diff = add i64 %local_frame_base, -87960931270472
  %sum = add i64 %v0, %v1
  %out = xor i64 %sum, %diff
  ret i64 %out
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930222080, i64 87960931270656, i64 87960931270400, i64 87960931270656, !"karyo_local_frame"}
"""
    mod = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    # Round-trip through bitcode to confirm `!karyo.local_frame` persists across workspace storage.
    rt = karyo.module_from_bitcode(mod.bitcode, arch="x86_64", entry_va=0x140001000)
    assert "!karyo.local_frame" in rt.text

    n = rt.localize_stack_frame()
    assert n > 0
    rt.run_passes("function(instcombine<no-verify-fixpoint>,dce,adce)")
    ok, err = rt.verify()
    assert ok, err

    fn_body = rt.text.split("!karyo.local_frame")[0]
    assert "87960931270472" not in fn_body, f"Leaked positive synthetic stack VA:\n{rt.text}"
    assert "87960931270272" not in fn_body, f"Leaked lower synthetic stack VA:\n{rt.text}"
    assert "-87960931270472" not in fn_body, f"Leaked negated synthetic stack VA:\n{rt.text}"
    # Frame must have grown downward from 0x5000000fff00 to 0x5000000ffe80 (384 bytes total) and cancelled diff to -72.
    assert "alloca [384 x i8]" in fn_body, f"Expected grown 384-byte local frame:\n{rt.text}"
    assert "xor i64 %sum, -72" in fn_body, f"Expected frame_base - 0x5000000fff48 to cancel to -72:\n{rt.text}"
    # COFF emission must succeed cleanly on both localized and pre-localized bitcode.
    obj = mod.emit_coff()
    assert len(obj) > 0


def test_replace_with_icmps_batch_inst_and_arg_and_dominance_guard():
    """replace_with_icmps rewrites i1 instructions using inst/arg LHS and rejects non-dominating LHS."""
    ir_text = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @replace_icmps_test(i64 %arg0, i64 %arg1) {
entry:
  %h0 = xor i64 %arg0, 12345
  %c_arg_a = icmp eq i64 %h0, 12345
  %c_arg_b = icmp eq i64 %arg0, 0
  %comb_arg = and i1 %c_arg_a, %c_arg_b

  %sum = add i64 %arg0, %arg1
  %h1 = xor i64 %sum, 54321
  %c_inst_a = icmp ne i64 %h1, 54328
  %c_inst_b = icmp ne i64 %sum, 9
  %comb_inst = or i1 %c_inst_a, %c_inst_b

  %r0 = select i1 %comb_arg, i64 11, i64 22
  %r1 = select i1 %comb_inst, i64 %r0, i64 33
  ret i64 %r1
}
"""
    ir_orig = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)

    comb_arg = ir.def_of("%comb_arg")
    comb_inst = ir.def_of("%comb_inst")
    sum_ins = ir.def_of("%sum")
    c_arg_b = ir.def_of("%c_arg_b")
    assert comb_arg and comb_inst and sum_ins and c_arg_b
    arg0_val = c_arg_b.operands[0]
    assert arg0_val.is_arg

    # Dominance guard: `%sum` is defined AFTER `%comb_arg` in entry block -> must reject atomically.
    with pytest.raises((ValueError, RuntimeError), match="dominate"):
        ir.replace_with_icmps([(comb_arg, "eq", sum_ins, 0)])

    # Valid batch rewrite: `%comb_arg` -> `%arg0 == 0`, `%comb_inst` -> `%sum != 9`.
    n = ir.replace_with_icmps([(comb_arg, "eq", arg0_val, 0), (comb_inst, "ne", sum_ins, 9)])
    assert n == 2
    ir.run_passes("function(dce,adce)")
    ok, err = ir.verify()
    assert ok, err
    assert "xor i64" not in ir.text
    eq = karyo.z3.verify_equiv(ir_orig, ir)
    assert eq.equivalent, f"replace_with_icmps broke Z3 equivalence:\n{ir.text}"


def test_localize_stack_frame_dominance_mixed_provenance_and_cross_block_forwarding():
    """Verify localize_stack_frame hoisting/dominance, all-path alloca provenance, and cross-block byte forwarding."""
    # 1. Pre-existing %local_frame_base after another instruction + const inttoptr to addrspace(1)
    #    plus mixed select(cond, frame_ptr, external_va) that MUST stay addrspace(1).
    ir_text = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @loc_dom_and_prov(i1 %cond, i64 %ext_va) {
entry:
  %karyo_local_frame = alloca [128 x i8], align 16
  %other = add i64 %ext_va, 8
  %local_frame_base = ptrtoint ptr %karyo_local_frame to i64
  %s0 = add i64 %local_frame_base, 16
  %s1 = add i64 %local_frame_base, 24
  ; Pure frame-derived select -> must convert to addrspace(0)
  %pure_addr = select i1 %cond, i64 %s0, i64 %s1
  %pure_p1 = inttoptr i64 %pure_addr to ptr addrspace(1)
  store i64 42, ptr addrspace(1) %pure_p1, align 8
  ; Mixed frame + external pointer select -> MUST stay addrspace(1)
  %mixed_addr = select i1 %cond, i64 %s0, i64 %other
  %mixed_p1 = inttoptr i64 %mixed_addr to ptr addrspace(1)
  %mv = load i64, ptr addrspace(1) %mixed_p1, align 8
  ; Constant synthetic stack address (0x5000000fff88 = 343597449096) in addrspace(1)
  %cv = load i64, ptr addrspace(1) inttoptr (i64 343597449096 to ptr addrspace(1)), align 8
  %res = add i64 %mv, %cv
  ret i64 %res
}

!karyo.local_frame = !{!0}
!0 = !{i64 343597449088, i64 343597449216, i64 343597449088, i64 343597449216, !"karyo_local_frame"}
"""
    mod = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    n_loc = mod.localize_stack_frame()
    assert n_loc >= 2
    ok, err = mod.verify()
    assert ok, f"localize_stack_frame produced invalid IR: {err}\n{mod.text}"
    assert "store i64 42, ptr " in mod.text and "store i64 42, ptr addrspace(1)" not in mod.text, mod.text
    assert "load i64, ptr addrspace(1) %mixed_p1" in mod.text, (
        f"Mixed select pointer must stay addrspace(1):\n{mod.text}"
    )

    # 2. Cross-block RPO byte-granular forwarding across single-pred and diamond join.
    fwd_ir = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @cross_block_fwd(i1 %cond) {
entry:
  %buf = alloca [16 x i8], align 8
  store i8 113, ptr %buf, align 1
  %p1 = getelementptr inbounds i8, ptr %buf, i64 1
  store i32 272386560, ptr %p1, align 1
  %p5 = getelementptr inbounds i8, ptr %buf, i64 5
  store i16 1, ptr %p5, align 1
  %p7 = getelementptr inbounds i8, ptr %buf, i64 7
  store i8 0, ptr %p7, align 1
  br i1 %cond, label %left, label %right

left:
  %v_left = load i64, ptr %buf, align 1
  br label %join

right:
  br label %join

join:
  %v_join = load i64, ptr %buf, align 1
  %p = phi i64 [ %v_left, %left ], [ 0, %right ]
  %sum = add i64 %p, %v_join
  ret i64 %sum
}
"""
    fmod = karyo.module_from_ir(fwd_ir, arch="x86_64", entry_va=0x140001000)
    fmod.run_passes("forward_alloca_loads,function(instcombine,dce)")
    ok, err = fmod.verify()
    assert ok, err
    assert "load i64" not in fmod.text, f"Expected both cross-block loads forwarded:\n{fmod.text}"
    expected = 113 | (272386560 << 8) | (1 << 40)
    assert str(expected) in fmod.text and str(expected * 2) in fmod.text, fmod.text


def test_eval_boolean_cone_correlates_icmp_over_boolean_cone():
    """eval_boolean_cone correlates icmp over 0/1 subexpressions instead of treating them as independent leaves."""
    ir_text = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @correlated_icmp_cone(i64 %x, i64 %y) {
entry:
  %c0 = icmp eq i64 %x, 0
  %bit = and i64 %y, 1
  %b01 = select i1 %c0, i64 %bit, i64 0
  %b01_nz = icmp ne i64 %b01, 0
  %b01_z = icmp eq i64 %b01, 0
  %t0 = mul i64 %b01, 150
  %t1 = select i1 %b01_nz, i64 50, i64 0
  %t2 = select i1 %b01_z, i64 100, i64 0
  %s0 = add i64 %t0, %t1
  %res = add i64 %s0, %t2
  ret i64 %res
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    res_ins = ir.def_of("%res")
    assert res_ins is not None
    vals = ir.eval_boolean_cone(res_ins, strict_01=True, max_leaves=14)
    assert vals == [100, 200], f"Expected only correlated values [100, 200], got {vals}"


def test_branch_cond_prop_boolean_cone_switch_implication_and_diamond_threading():
    """branch_cond_prop specializes dominated switch arms via exact boolean-cone implications and threads correlated diamonds."""
    ir_text = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i64 @switch_cone_and_diamond(i64 %a, i64 %b, i64 %x) {
entry:
  %ca = icmp eq i64 %a, 7
  %cb = icmp eq i64 %b, 0
  %za = zext i1 %ca to i64
  %zb = zext i1 %cb to i64
  %ab = and i64 %za, %zb
  ; Reassociated switch key: ca=0 -> 10, ca=1&cb=0 -> 20, ca=1&cb=1 -> 30
  %m0 = mul i64 %za, 10
  %m1 = mul i64 %ab, 10
  %s0 = add i64 %m0, 10
  %key = add i64 %s0, %m1
  ; Downstream expression sharing the same leaves (%za, %zb, %ab)
  %down = add i64 %m0, %x
  %down2 = add i64 %down, %m1
  switch i64 %key, label %def_bb [
    i64 10, label %arm10
    i64 20, label %arm20
    i64 30, label %arm30
  ]

arm10:
  ; Here ca=0 => %m0=0, %m1=0 => %down2 == %x
  ret i64 %down2

arm20:
  ; Here ca=1 (so %a == 7), cb=0 => %m0=10, %m1=0 => %down2 == %x + 10
  %eq_a = add i64 %a, %down2
  ret i64 %eq_a

arm30:
  ; Correlated diamond on %x == 0
  %cx = icmp eq i64 %x, 0
  br i1 %cx, label %d_true, label %d_false

d_true:
  br label %d_join

d_false:
  br label %d_join

d_join:
  %tag = phi i64 [ 1, %d_true ], [ 0, %d_false ]
  %is1 = icmp eq i64 %tag, 1
  br i1 %is1, label %ret_t, label %ret_f

ret_t:
  %v30 = add i64 %down2, %x
  ret i64 %v30

ret_f:
  ret i64 %down2

def_bb:
  ret i64 999
}
"""
    orig = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    opt = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    opt.run_passes("branch_cond_prop,function(instcombine<no-verify-fixpoint>,dce,simplifycfg)")
    ok, err = opt.verify()
    assert ok, err
    txt = opt.text
    # arm10 specializes %down2 -> %x (merged into common.ret as `[ %x, %entry ]`);
    # arm20 specializes %a -> 7 and %m1 -> 0 (`%eq_a = add i64 %down, 7`);
    # arm30 threads the correlated diamond %d_join away.
    assert "[ %x, %entry ]" in txt or "ret i64 %x" in txt, f"Expected arm10 specialized to %x:\n{txt}"
    assert "add i64 %down, 7" in txt, f"Expected arm20 specialized (%a -> 7, %m1 -> 0):\n{txt}"
    assert "d_join:" not in txt, f"Expected correlated diamond threaded:\n{txt}"
    eq = karyo.z3.verify_equiv(orig, opt)
    assert eq.equivalent, f"branch_cond_prop broke Z3 equivalence:\n{txt}"




