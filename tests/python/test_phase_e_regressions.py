"""Phase E regression tests: PE patcher, disasm, Python API hardening, and SSA/CFG queries & verbs."""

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


def test_prune_switch_default_preserves_phi_multiplicity():
    ir_text = """
    define i64 @test_sw_phi(i64 %k) {
    entry:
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
