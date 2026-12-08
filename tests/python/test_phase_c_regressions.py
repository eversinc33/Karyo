"""Regression tests: ConcolicExplorer soundness, site targets, boolean cones, and ret sites."""

from __future__ import annotations

import copy
import struct
from pathlib import Path

import karyo
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_proposal_1_site_id_and_direct_site_targets_resume(tmp_path: Path) -> None:
    """JumpIndirectSiteInfo + per-site site_targets resolves without .fswdef."""
    # 0x140001000: jmp rcx (FF E1)
    # 0x140001010: mov eax, 99 (B8 63 00 00 00); ret (C3)
    code = bytearray(0x20)
    code[0x00:0x02] = b"\xFF\xE1"
    code[0x10:0x16] = b"\xB8\x63\x00\x00\x00\xC3"
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(code), tmp_path / "p1_ws")

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        symbolic_regs=["RCX"],
        node_key=karyo.NodeKeySpec(dispatcher_ranges=[(0x140001000, 0x140001010)]),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=32),
        post_opt=karyo.ConcolicPostOptSpec(level="none"),
    )
    res1 = proj.explore_concolic(cfg)
    assert len(res1.jump_indirect_sites) == 1
    site = res1.jump_indirect_sites[0]
    assert site.site_id >= 1
    assert site.from_va == 0x140001000
    assert not site.is_tail_call
    assert "@karyo.jump_indirect" in res1.ir.text

    # Resume with single direct target by site_id -> direct branch, no .fswdef, returns 99
    cfg2 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        symbolic_regs=["RCX"],
        node_key=karyo.NodeKeySpec(dispatcher_ranges=[(0x140001000, 0x140001010)]),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=32),
    )
    res2 = res1.resume(config=cfg2, site_targets={site.site_id: [0x140001010]})
    assert len(res2.jump_indirect_sites) == 0
    assert ".fswdef" not in res2.ir.text
    assert "ret i64 99" in res2.ir.text


def test_proposal_2_eval_boolean_cone_correlated_scalar_and_vec2() -> None:
    """Exact lockstep {0,1} cone (correlated scalar, <2 x i64>, and strict fail-closed)."""
    ir_text = """
define i64 @cone_test(i64 %x, i64 %y) {
entry:
  %c = icmp eq i64 %x, 0
  %z = zext i1 %c to i64
  %inv = sub i64 1, %z
  ; Correlated: z*16 + (1-z)*32 -> ONLY {1016, 1032}, NOT {1000, 1016, 1032, 1048}!
  %a = mul i64 %z, 16
  %b = mul i64 %inv, 32
  %s = add i64 %a, %b
  %corr = add i64 %s, 1000

  ; Vector <2 x i64> cone
  %v0 = insertelement <2 x i64> poison, i64 %z, i64 0
  %v1 = insertelement <2 x i64> %v0, i64 %inv, i64 1
  %v2 = mul <2 x i64> %v1, <i64 100, i64 200>
  %e0 = extractelement <2 x i64> %v2, i64 0
  %e1 = extractelement <2 x i64> %v2, i64 1
  %vsum = add i64 %e0, %e1

  ; Unconstrained 64-bit input -> strict_01=True must return None
  %unb = add i64 %y, 1000

  %r1 = add i64 %corr, %vsum
  %r2 = add i64 %r1, %unb
  ret i64 %r2
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    by_name = {ins.name: ins for ins in ir.instructions() if ins.name}
    assert ir.eval_boolean_cone(by_name["%corr"], strict_01=True) == [1016, 1032]
    assert ir.eval_boolean_cone(by_name["%vsum"], strict_01=True) == [100, 200]
    assert ir.eval_boolean_cone(by_name["%unb"], strict_01=True) is None


def test_proposal_4_ret_sites_balanced_and_imbalanced(tmp_path: Path) -> None:
    """ConcolicReport.ret_sites reports exact ret_va, stack_top_delta, and outcome."""
    # Balanced: mov eax, 7; ret
    code_ok = b"\xB8\x07\x00\x00\x00\xC3"
    proj_ok = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_ok, tmp_path / "ret_ok")
    res_ok = proj_ok.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            budgets=karyo.ConcolicBudgetSpec(max_nodes=16),
        )
    )
    assert len(res_ok.ret_sites) == 1
    rs = res_ok.ret_sites[0]
    assert rs.ret_va == 0x140001005
    assert rs.stack_top_delta == 0
    assert rs.outcome == "vm_exit_sentinel"

    # Imbalanced: sub rsp, 0x18; mov [rsp], rcx; ret
    code_bad = b"\x48\x83\xEC\x18\x48\x89\x0C\x24\xC3"
    proj_bad = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_bad, tmp_path / "ret_bad")
    res_bad = proj_bad.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            symbolic_regs=["RCX"],
            budgets=karyo.ConcolicBudgetSpec(max_nodes=16),
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    assert len(res_bad.ret_sites) == 1
    rs2 = res_bad.ret_sites[0]
    assert rs2.ret_va == 0x140001008
    assert rs2.stack_top_delta == -0x18
    assert rs2.outcome == "symbolic_indirect"


def test_overlay_fingerprint_hashes_byte_contents(tmp_path: Path) -> None:
    """Two same-size overlays at the same VA with different bytes must not serve stale P-Code."""
    base_code = b"\xB8\x01\x00\x00\x00\xC3"  # mov eax, 1; ret
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, base_code, tmp_path / "ov_fp_ws")

    ov1 = proj.overlay
    ov1.add_const(0x140001000, b"\xB8\x11\x00\x00\x00\xC3", "patch")  # mov eax, 0x11; ret
    r1 = proj.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, budgets=karyo.ConcolicBudgetSpec(max_nodes=16)),
        overlay=ov1,
    )
    assert "ret i64 17" in r1.ir.text

    ov2 = proj.overlay
    ov2.add_const(0x140001000, b"\xB8\x22\x00\x00\x00\xC3", "patch")  # mov eax, 0x22; ret
    r2 = proj.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, budgets=karyo.ConcolicBudgetSpec(max_nodes=16)),
        overlay=ov2,
    )
    assert "ret i64 34" in r2.ir.text


def test_writable_image_unknown_merge_from_soundness(tmp_path: Path) -> None:
    """Joining concrete write of on-disk byte 0x42 with untouched path under writable_image=unknown stays symbolic."""
    # .data at 0x140003000 has byte 0x42
    # test ecx, ecx; jz .merge; mov byte ptr [0x140003000], 0x42
    # .merge: movzx eax, byte ptr [0x140003000]; ret
    data = bytearray(0x200)
    data[0] = 0x42
    code = (
        b"\x85\xC9"                                      # test ecx, ecx (2)
        b"\x74\x0D"                                      # jz +13 (2)
        b"\x48\xBA" + struct.pack("<Q", 0x140003000)     # mov rdx, 0x140003000 (10)
        + b"\xC6\x02\x42"                                # mov byte ptr [rdx], 0x42 (3)
        # .merge:
        + b"\x48\xBA" + struct.pack("<Q", 0x140003000)   # mov rdx, 0x140003000 (10)
        + b"\x0F\xB6\x02"                                # movzx eax, byte ptr [rdx] (3)
        + b"\xC3"                                        # ret (1)
    )
    pe = build_pe64_three_sections(code, b"\x00" * 0x200, bytes(data))
    pe_path = tmp_path / "wr_merge.exe"
    pe_path.write_bytes(pe)

    proj = karyo.create(pe_path, tmp_path / "wr_merge_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        symbolic_regs=["RCX"],
        memory=karyo.ConcolicMemorySpec(writable_image="unknown"),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=32),
    )
    res = proj.explore_concolic(cfg)
    assert "ret i64 66" not in res.ir.text
    assert "load i8, ptr addrspace(1)" in res.ir.text


def test_eval_boolean_cone_mutual_phi_cycle_does_not_poison() -> None:
    """Mutual PHI cycle where one PHI takes an arbitrary input must not poison the other PHI as {0,1}."""
    ir_text = """
define i64 @phi_cycle(i1 %cond, i64 %arbitrary) {
entry:
  br label %loop
loop:
  %phiA = phi i64 [ %arbitrary, %entry ], [ %phiB, %loop ]
  %phiB = phi i64 [ 0, %entry ], [ %phiA, %loop ]
  br i1 %cond, label %loop, label %exit
exit:
  %r = add i64 %phiA, %phiB
  ret i64 %r
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    by_name = {ins.name: ins for ins in ir.instructions() if ins.name}
    assert ir.eval_boolean_cone(by_name["%phiA"], strict_01=True) is None
    assert ir.eval_boolean_cone(by_name["%phiB"], strict_01=True) is None


def test_function_explore_concolic_resume_from_does_not_crash_deepcopy(tmp_path: Path) -> None:
    """Function.explore_concolic(cfg1) + copy.deepcopy(cfg1) + res1.resume(...) must not crash on PyCapsules."""
    code = bytearray(0x20)
    code[0x00:0x02] = b"\xFF\xE1"
    code[0x10:0x16] = b"\xB8\x2A\x00\x00\x00\xC3"
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(code), tmp_path / "fn_resume_ws")
    fn = proj.func(0x140001000)
    cfg1 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        symbolic_regs=["RCX"],
        node_key=karyo.NodeKeySpec(dispatcher_ranges=[(0x140001000, 0x140001010)]),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=32),
        post_opt=karyo.ConcolicPostOptSpec(level="none"),
    )
    res1 = fn.explore_concolic(cfg1)
    cfg1_copy = copy.deepcopy(cfg1)
    assert cfg1_copy.entry_va == 0x140001000
    assert len(res1.jump_indirect_sites) == 1
    sid = res1.jump_indirect_sites[0].site_id

    cfg2 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        symbolic_regs=["RCX"],
        node_key=karyo.NodeKeySpec(dispatcher_ranges=[(0x140001000, 0x140001010)]),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=32),
    )
    res2 = res1.resume(config=cfg2, site_targets={sid: [0x140001010]})
    assert "ret i64 42" in res2.ir.text

