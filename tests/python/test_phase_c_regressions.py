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
    assert site.insn_va == 0x140001000
    assert site.block_va == 0x140001000
    assert site.xfer_kind == "jmp"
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


def test_force_succ_insn_va_and_non_blinding_resume_ir(tmp_path: Path) -> None:
    """force_succ matches mid-block insn_va only and never blinds resume_ir on other sites."""

    # 0x140001000:
    #   test ecx, ecx      ; 85 C9       (2B -> 0x140001002)
    #   jz +7              ; 74 07       (2B -> 0x140001004, target 0x14000100B)
    #   mov eax, 10        ; B8 0A 00 00 00 (5B -> 0x140001009)
    #   jmp rdx            ; FF E2       (2B @ 0x140001009, mid-block site 1)
    # 0x14000100B:
    #   mov eax, 20        ; B8 14 00 00 00 (5B -> 0x140001010)
    #   jmp r8             ; 49 FF E0    (3B @ 0x140001010, mid-block site 2)
    # 0x140001080: ret     ; C3
    # 0x140001090: ret     ; C3
    text = bytearray(b"\xCC" * 0x200)
    entry = (
        b"\x85\xC9"
        b"\x74\x07"
        b"\xB8\x0A\x00\x00\x00"
        b"\xFF\xE2"
        b"\xB8\x14\x00\x00\x00"
        b"\x49\xFF\xE0"
    )
    text[0 : len(entry)] = entry
    text[0x80:0x81] = b"\xC3"
    text[0x90:0x91] = b"\xC3"

    pe_path = tmp_path / "force_succ_non_blind.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x200, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "fs_ws", discover_functions=False)

    jmp1_va = 0x140001009
    jmp2_va = 0x140001010
    cb = karyo.CallBoundarySpec(
        internal_ranges=[(0x140001000, 0x140001100)],
        speculative_indirect_tail_calls=False,
        force_succ={jmp1_va: [0x140001080]},
    )
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=3,
        call_boundary=cb,
        post_opt=karyo.ConcolicPostOptSpec(level="none"),
    )
    res1 = proj.explore_concolic(cfg)
    assert res1.ir.verify()[0]
    assert res1.vm_exits == 1

    # jmp2 is still open; rewrite its jump_indirect target in Python IR and resume
    # WHILE keeping force_succ={jmp1_va: ...} active in cfg.
    open_jmp2 = [s for s in res1.jump_indirect_sites if s.insn_va == jmp2_va]
    assert len(open_jmp2) == 1
    assert open_jmp2[0].block_va == 0x14000100B
    assert open_jmp2[0].xfer_kind == "jmp"

    target_bname = open_jmp2[0].block_name
    lines = res1.ir.text.splitlines()
    in_blk = False
    replaced_ji = False
    for idx, line in enumerate(lines):
        if line.startswith(f"{target_bname}:"):
            in_blk = True
        elif in_blk and line.endswith(":") and not line.startswith(" "):
            in_blk = False
        if in_blk and "@karyo.jump_indirect(" in line and f"i64 {jmp2_va}," in line:
            prefix, rest = line.split("@karyo.jump_indirect(", 1)
            _arg0, tail = rest.split(", i64 ", 1)
            lines[idx] = f"{prefix}@karyo.jump_indirect(i64 {0x140001090}, i64 {tail}"
            replaced_ji = True
            break
    assert replaced_ji
    cleaned = karyo.module_from_ir("\n".join(lines), arch="x86_64", entry_va=0x140001000)

    res2 = res1.resume(config=cfg, resume_ir=cleaned)
    assert res2.ir.verify()[0]
    assert res2.vm_exits == 2
    assert len(res2.ret_sites) == 2


def test_jump_indirect_site_xfer_kinds_and_x86_stdcall_resume(tmp_path: Path) -> None:
    """JumpIndirectSiteInfo distinguishes ret/jmp/call/tail_call with exact insn_va & aligned ret_sites."""

    # Part A (PE64): compare call vs jmp vs tail_call on mid-block sites.
    # 0x140001000: mov r8, rdx (3B -> 0x140001003); call 0x140001080 (5B @ 0x140001003, deferred)
    text = bytearray(b"\xCC" * 0x100)
    code = b"\x49\x89\xD0\xE8" + struct.pack("<i", 0x80 - 0x08)
    text[0 : len(code)] = code
    text[0x80:0x81] = b"\xC3"
    pe64 = tmp_path / "xfer_kinds.exe"
    pe64.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x100, b"\x00" * 0x100))
    proj64 = karyo.create(pe64, tmp_path / "xk_ws", discover_functions=False)

    res_call = proj64.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            call_boundary=karyo.CallBoundarySpec(
                defer_vas={0x140001080},
                speculative_indirect_tail_calls=False,
            ),
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    assert len(res_call.jump_indirect_sites) == 1
    sc = res_call.jump_indirect_sites[0]
    assert (sc.insn_va, sc.block_va, sc.xfer_kind) == (0x140001003, 0x140001000, "call")
    assert res_call.vm_exits == 0

    # Tail-call classification on open jmp reg when speculative_indirect_tail_calls=True:
    text_jmp = bytearray(b"\xCC" * 0x100)
    text_jmp[0:7] = b"\xB8\x02\x00\x00\x00\xFF\xE1"  # mov eax, 2; jmp rcx (@ 0x140001005)
    text_jmp[0x80:0x86] = b"\xB8\x2A\x00\x00\x00\xC3"  # mov eax, 42; ret (@ 0x140001085)
    pe_tail = tmp_path / "tail_kind.exe"
    pe_tail.write_bytes(build_pe64_three_sections(bytes(text_jmp), b"\x00" * 0x100, b"\x00" * 0x100))
    proj_tail = karyo.create(pe_tail, tmp_path / "tk_ws", discover_functions=False)
    for spec_tail, expected_kind, expected_vm_exits in [(False, "jmp", 0), (True, "tail_call", 1)]:
        rt = proj_tail.explore_concolic(
            karyo.ConcolicConfig(
                entry_va=0x140001000,
                call_boundary=karyo.CallBoundarySpec(speculative_indirect_tail_calls=spec_tail),
                post_opt=karyo.ConcolicPostOptSpec(level="none"),
            )
        )
        assert len(rt.jump_indirect_sites) == 1
        assert rt.jump_indirect_sites[0].xfer_kind == expected_kind
        assert rt.jump_indirect_sites[0].insn_va == 0x140001005
        assert rt.jump_indirect_sites[0].block_va == 0x140001000
        assert rt.vm_exits == expected_vm_exits
        if spec_tail:
            rt_resumed = rt.resume(site_targets={rt.jump_indirect_sites[0].site_id: [0x140001080]})
            assert rt_resumed.ir.verify()[0]
            assert rt_resumed.vm_exits == 1
            assert len(rt_resumed.ret_sites) == 1
            assert rt_resumed.ret_sites[0].ret_va == 0x140001085

    # Part B (PE32): symbolic [ESP] on `ret 8` fails closed, then resume(site_targets={sid: [sentinel_va]})
    # promotes vm_exits=1, reconciles ret_sites (stack_top_delta == 8), and infers 2 stack_pop args!
    text32 = bytearray(b"\xCC" * 0x100)
    # 0x00401000: mov eax, [esp+4] (4B); mov [esp], ecx (3B); ret 8 (3B @ 0x00401007)
    text32[0:10] = b"\x8B\x44\x24\x04\x89\x0C\x24\xC2\x08\x00"
    proj32 = karyo.from_raw_code("x86", 0x00400000, 0x00401000, bytes(text32), tmp_path / "x86_ws")
    sentinel32 = 0x5000FFFF
    cfg32 = karyo.ConcolicConfig(
        entry_va=0x00401000,
        sentinel_va=sentinel32,
        symbolic_regs=["ECX"],
        post_opt=karyo.ConcolicPostOptSpec(level="none"),
    )
    r32_1 = proj32.explore_concolic(cfg32)
    assert r32_1.ir.verify()[0]
    assert r32_1.vm_exits == 0
    assert len(r32_1.ret_sites) == 1
    assert r32_1.ret_sites[0].outcome == "symbolic_indirect"
    assert r32_1.ret_sites[0].target_va is None
    assert len(r32_1.jump_indirect_sites) == 1
    sr = r32_1.jump_indirect_sites[0]
    assert (sr.insn_va, sr.block_va, sr.xfer_kind) == (0x00401007, 0x00401000, "ret")

    r32_2 = r32_1.resume(site_targets={sr.site_id: [sentinel32]})
    assert r32_2.ir.verify()[0]
    assert r32_2.vm_exits == 1
    assert r32_2.jump_indirect_sites == ()
    assert len(r32_2.ret_sites) == 1
    assert r32_2.ret_sites[0].outcome == "vm_exit_sentinel"
    assert r32_2.ret_sites[0].target_va == sentinel32
    assert r32_2.ret_sites[0].ret_va == 0x00401007
    assert r32_2.ret_sites[0].stack_top_delta == 8
    assert "x86_fastcallcc" in r32_2.ir.text
    assert "%stack_pop_0" in r32_2.ir.text
    assert "%stack_pop_1" in r32_2.ir.text

    # Part C: unknown [RSP] on non-call tail transfer to external stub fails closed (no fake ret/vm_exits)
    # and resumes cleanly to sentinel_va.
    # 0x140001000: mov rsp, rcx (3B); jmp 0x140001080 (rel32 = +0x78 -> E9 78 00 00 00)
    tail_text = bytearray(b"\xCC" * 0x100)
    tail_text[0:8] = b"\x48\x89\xCC\xE9\x78\x00\x00\x00"
    pe_tail_ext = tmp_path / "tail_ext_sym_rsp.exe"
    pe_tail_ext.write_bytes(build_pe64_three_sections(bytes(tail_text), b"\x00" * 0x100, b"\x00" * 0x100))
    proj_te = karyo.create(pe_tail_ext, tmp_path / "te_ws", discover_functions=False)
    cfg_te = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        call_boundary=karyo.CallBoundarySpec(
            internal_ranges=[(0x140001000, 0x140001040)],
            external_ranges=[(0x140001080, 0x1400010C0)],
            callee_effects={0x140001080: karyo.CallEffect(symbol_name="ext_tail", arity=0)},
        ),
        post_opt=karyo.ConcolicPostOptSpec(level="none"),
    )
    rt1 = proj_te.explore_concolic(cfg_te)
    assert rt1.ir.verify()[0]
    assert rt1.vm_exits == 0
    assert len(rt1.jump_indirect_sites) == 1
    assert rt1.jump_indirect_sites[0].xfer_kind == "ret"
    assert len(rt1.ret_sites) == 1
    assert rt1.ret_sites[0].outcome == "symbolic_indirect"
    assert rt1.ret_sites[0].target_va is None

    rt2 = rt1.resume(site_targets={rt1.jump_indirect_sites[0].site_id: [cfg_te.sentinel_va]})
    assert rt2.ir.verify()[0]
    assert rt2.vm_exits == 1
    assert rt2.jump_indirect_sites == ()
    assert len(rt2.ret_sites) == 1
    assert rt2.ret_sites[0].outcome == "vm_exit_sentinel"
    assert rt2.ret_sites[0].target_va == cfg_te.sentinel_va
    assert "@ext_tail" in rt2.ir.text


def test_post_opt_sentinel_fold_and_closed_switch_default_trap(tmp_path: Path) -> None:
    """Post-opt sentinel folding and closed switch resolution emit clean exits & trap defaults."""

    # Part A: post-opt folds ((rcx & 1) & 2) == 0 -> [rsp] becomes sentinel_va cleanly.
    text = bytearray(b"\xCC" * 0x100)
    code = (
        b"\x83\xE1\x01"              # and ecx, 1
        b"\x83\xE1\x02"              # and ecx, 2
        b"\x85\xC9"                  # test ecx, ecx
        b"\x74\x04"                  # jz +4
        b"\x48\x89\x14\x24"          # mov [rsp], rdx
        b"\xB8\x2A\x00\x00\x00"      # mov eax, 42
        b"\xC3"                      # ret (@ 0x140001013)
    )
    text[0 : len(code)] = code
    pe = tmp_path / "postopt_fold.exe"
    pe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x100, b"\x00" * 0x100))
    proj = karyo.create(pe, tmp_path / "po_ws", discover_functions=False)
    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            node_key=karyo.NodeKeySpec(track_rsp_always=False),
            post_opt=karyo.ConcolicPostOptSpec(level="full"),
        )
    )
    assert res.ir.verify()[0]
    assert "__karyo_keep_ret" not in res.ir.text
    assert "karyo.jump_indirect" not in res.ir.text
    assert res.vm_exits == 1
    assert res.jump_indirect_sites == ()
    assert len(res.ret_sites) == 1
    assert res.ret_sites[0].ret_va == 0x140001013
    assert "ret i64 42" in res.ir.text

    # Part B: closed multi-target switch via site_targets closes default with @llvm.trap(); unreachable
    # rather than fabricating ret i64 0, preserving exact vm_exits == 2.
    text_sw = bytearray(b"\xCC" * 0x100)
    text_sw[0x00:0x02] = b"\xFF\xE1"                 # jmp rcx
    text_sw[0x20:0x26] = b"\xB8\x0B\x00\x00\x00\xC3" # mov eax, 11; ret
    text_sw[0x40:0x46] = b"\xB8\x16\x00\x00\x00\xC3" # mov eax, 22; ret
    pe_sw = tmp_path / "closed_swdef.exe"
    pe_sw.write_bytes(build_pe64_three_sections(bytes(text_sw), b"\x00" * 0x100, b"\x00" * 0x100))
    proj_sw = karyo.create(pe_sw, tmp_path / "sw_ws", discover_functions=False)
    r1 = proj_sw.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            call_boundary=karyo.CallBoundarySpec(speculative_indirect_tail_calls=False),
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    assert len(r1.jump_indirect_sites) == 1
    r2 = r1.resume(site_targets={r1.jump_indirect_sites[0].site_id: [0x140001020, 0x140001040]})
    assert r2.ir.verify()[0]
    assert r2.vm_exits == 2
    assert r2.jump_indirect_sites == ()
    assert "llvm.trap" in r2.ir.text
    assert "ret i64 0" not in r2.ir.text


def test_escaped_stack_xchg_respects_symbolic_store_invalidates_stack(tmp_path: Path) -> None:
    """Escaped stack local `xchg [rsp], esi` stays concrete when symbolic_store_invalidates_stack=False."""
    text = bytearray(b"\xCC" * 0x100)
    # 0x140001000: mov [rcx], rsp; sub rsp, 8; mov qword ptr [rsp], 0x2B103F82;
    #              mov esi, 0xFFD4EF81; xchg [rsp], esi; mov eax, esi; add rsp, 8; ret
    code = (
        b"\x48\x89\x21"
        b"\x48\x83\xEC\x08"
        b"\x48\xC7\x04\x24\x82\x3F\x10\x2B"
        b"\xBE\x81\xEF\xD4\xFF"
        b"\x87\x34\x24"
        b"\x89\xF0"
        b"\x48\x83\xC4\x08"
        b"\xC3"
    )
    text[0 : len(code)] = code
    pe = tmp_path / "escaped_xchg.exe"
    pe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x100, b"\x00" * 0x100))
    proj = karyo.create(pe, tmp_path / "ex_ws", discover_functions=False)

    res_prop = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            memory=karyo.ConcolicMemorySpec(symbolic_store_invalidates_stack=False),
            node_key=karyo.NodeKeySpec(track_rsp_in_ranges=[(0x140001000, 0x140002000)]),
        )
    )
    assert res_prop.ir.verify()[0]
    assert res_prop.first_rsp_lost_va is None
    assert "atomicrmw" not in res_prop.ir.text
    assert "ret i64 722485122" in res_prop.ir.text

    res_safe = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            memory=karyo.ConcolicMemorySpec(symbolic_store_invalidates_stack=True),
        )
    )
    assert res_safe.ir.verify()[0]
    assert "atomicrmw xchg ptr" in res_safe.ir.text
    assert "ret i64 722485122" not in res_safe.ir.text



