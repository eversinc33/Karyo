"""Regression tests: lifter soundness, LLVM passes, memory arena promotion, and IR verbs."""

from __future__ import annotations

from pathlib import Path

import pytest

import karyo
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_lifter_oversized_8bit_shift_returns_zero_not_poison(tmp_path: Path) -> None:
    """8-bit `shl al, 16` (valid in x86 since count is masked by 0x1F) must fold to 0, not poison."""
    # mov eax, ecx (89 C8); shl al, 16 (C0 E0 10); movzx eax, al (0F B6 C0); ret (C3)
    code = b"\x89\xC8\xC0\xE0\x10\x0F\xB6\xC0\xC3"
    pe_bytes = build_pe64_three_sections(code, b"\x00" * 0x200, b"\x00" * 0x200)
    pe_path = tmp_path / "shift8.exe"
    pe_path.write_bytes(pe_bytes)

    proj = karyo.create(pe_path, tmp_path / "shift8_ws")
    fn = proj.add_function(0x140001000, "shift8")
    ir = fn.lift(opt_pipeline="default<O2>")
    ok, err = ir.verify()
    assert ok, err
    ir_txt = ir.text
    assert "poison" not in ir_txt
    assert "ret i64 undef" not in ir_txt
    assert "ret i64 0" in ir_txt


def test_lifter_shl_r_cl_preserves_flags_when_cl_zero_and_cmov_last_insn(tmp_path: Path) -> None:
    """Dead-flag elim must not kill prior ZF across `shl eax, cl` (cl==0 keeps ZF) and CMOVcc at BB end."""
    # mov eax, ecx (89 C8)
    # mov ecx, r8d (44 89 C1)       ; cl = r8b
    # test edx, edx (85 D2)         ; sets ZF if edx == 0
    # shl eax, cl (D3 E0)           ; if cl == 0, ZF from `test edx, edx` MUST survive!
    # cmovz eax, r9d (41 0F 44 C1)  ; if ZF==1, eax = r9d
    # ret (C3)
    code = b"\x89\xC8\x44\x89\xC1\x85\xD2\xD3\xE0\x41\x0F\x44\xC1\xC3"
    pe_bytes = build_pe64_three_sections(code, b"\x00" * 0x200, b"\x00" * 0x200)
    pe_path = tmp_path / "shl_cl.exe"
    pe_path.write_bytes(pe_bytes)

    proj = karyo.create(pe_path, tmp_path / "shl_cl_ws")
    fn = proj.add_function(0x140001000, "shl_cl")
    ir = fn.lift(opt_pipeline="default<O2>")
    ok, err = ir.verify()
    assert ok, err

    out_pe = tmp_path / "shl_cl_patched.exe"
    proj.patch_binary(out_pe, [0x140001000])
    patched = karyo.create(out_pe, tmp_path / "shl_cl_patched_ws")

    # Case 1: cl == 0, edx == 0 -> ZF == 1 preserved -> cmovz selects r9d (77)
    r1 = patched.emulate(0x140001000, regs={"rcx": 5, "rdx": 0, "r8": 0, "r9": 77}, max_insns=1000)
    assert r1.halted_cleanly, r1.error
    assert (r1.final_regs["rax"] & 0xFFFFFFFF) == 77

    # Case 2: cl == 0, edx == 1 -> ZF == 0 preserved -> cmovz does not fire -> eax stays 5
    r2 = patched.emulate(0x140001000, regs={"rcx": 5, "rdx": 1, "r8": 0, "r9": 77}, max_insns=1000)
    assert r2.halted_cleanly, r2.error
    assert (r2.final_regs["rax"] & 0xFFFFFFFF) == 5

    # Case 3: cl == 2, edx == 1 -> eax = 5 << 2 = 20 (ZF=0) -> result 20
    r3 = patched.emulate(0x140001000, regs={"rcx": 5, "rdx": 1, "r8": 2, "r9": 77}, max_insns=1000)
    assert r3.halted_cleanly, r3.error
    assert (r3.final_regs["rax"] & 0xFFFFFFFF) == 20


def test_promote_memory_arena_proposal_5_1_range_check_and_select_split() -> None:
    """Refuse unbounded dynamic offsets & non-disjoint OR; split mixed select loads."""
    ir_text = """
target triple = "x86_64-pc-windows-msvc"
define i64 @arena_test(i1 %cond, i64 %unbounded, i64 %idx) {
entry:
  ; 1. Unbounded dynamic offset (e.g. mixed stack + cond*(global-stack)): MUST stay addrspace(1)
  %p_unb_i = add i64 87960930222080, %unbounded
  %p_unb = inttoptr i64 %p_unb_i to ptr addrspace(1)
  %v_unb = load i64, ptr addrspace(1) %p_unb, align 1

  ; 2. Provably in-bounds dynamic offset (idx & 0xFF): MUST promote to addrspace(0)
  %masked = and i64 %idx, 255
  %p_ok_i = add i64 87960930222080, %masked
  %p_ok = inttoptr i64 %p_ok_i to ptr addrspace(1)
  %v_ok = load i64, ptr addrspace(1) %p_ok, align 1

  ; 3a. Non-disjoint OR that can exceed arena bounds (0x500000000004 | (idx & 0x1004)): MUST stay addrspace(1)
  %moob = and i64 %idx, 4100
  %p_or_oob_i = or i64 87960930222084, %moob
  %p_or_oob = inttoptr i64 %p_or_oob_i to ptr addrspace(1)
  %v_or_oob = load i64, ptr addrspace(1) %p_or_oob, align 1

  ; 3b. Non-disjoint OR that is provably in-bounds (0x500000000004 | (idx & 4)) must never mis-lower as `add %m4, 4`
  %m4 = and i64 %idx, 4
  %p_or_in_i = or i64 87960930222084, %m4
  %p_or_in = inttoptr i64 %p_or_in_i to ptr addrspace(1)
  %v_or_in = load i64, ptr addrspace(1) %p_or_in, align 1

  ; 4. Mixed select (in-arena const vs out-of-arena global): MUST split across condition
  %sel_i = select i1 %cond, i64 87960930222096, i64 5368713216
  %p_sel = inttoptr i64 %sel_i to ptr addrspace(1)
  %v_sel = load i64, ptr addrspace(1) %p_sel, align 1

  %s1 = add i64 %v_unb, %v_ok
  %s2 = add i64 %v_or_oob, %v_or_in
  %s3 = add i64 %s2, %v_sel
  %res = add i64 %s1, %s3
  ret i64 %res
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    # base_va = 0x500000000000 (87960930222080), size = 0x1000
    promoted = ir.promote_memory_arena(0x500000000000, 0x1000, "test_arena", zero_init=True)
    ok, err = ir.verify()
    assert ok, err
    # Promoted: #2 (provably in-bounds), #3b (in-bounds non-disjoint OR, lowered via sub from %p_or_in_i), #4 (select)
    assert promoted == 3
    txt = ir.text
    assert "asel.t" in txt and "asel.f" in txt
    assert "load i64, ptr addrspace(1) %p_unb" in txt
    assert "load i64, ptr addrspace(1) %p_or_oob" in txt
    assert "add i64 %m4, 4" not in txt


def test_ir_verbs_erase_if_dead_preserves_side_effects_and_redirect_self_noop() -> None:
    """erase_if_dead must not delete stores or void calls; redirect_branch(old==new) is a safe no-op."""
    ir_text = """
declare void @ext_side_effect(i64)

define i64 @verb_safety(i64 %x, ptr addrspace(1) %p) {
entry:
  store i64 %x, ptr addrspace(1) %p, align 1
  call void @ext_side_effect(i64 %x)
  %dead = add i64 %x, 123
  br label %done

done:
  %phi = phi i64 [ %x, %entry ]
  ret i64 %phi
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    insns = ir.instructions()
    stores = [i for i in insns if i.opcode == "store"]
    calls = [i for i in insns if i.opcode == "call"]
    adds = [i for i in insns if i.opcode == "add"]
    brs = [i for i in insns if i.opcode == "br"]

    assert len(stores) == 1 and len(calls) == 1 and len(adds) == 1 and len(brs) == 1
    assert not ir.erase_if_dead(stores[0])
    assert not ir.erase_if_dead(calls[0])
    assert ir.erase_if_dead(adds[0])

    # Re-fetch terminator after mutation and test old_succ == new_succ no-op
    br_fresh = [i for i in ir.instructions() if i.opcode == "br"][0]
    assert not ir.redirect_branch(br_fresh, "done", "done")
    ok, err = ir.verify()
    assert ok, err
    txt = ir.text
    assert "store i64" in txt
    assert "@ext_side_effect" in txt


def test_fold_table_load_rejects_short_range_and_avoids_inbounds() -> None:
    """fold_table_load rejects ranges shorter than load width and uses non-inbounds GEP."""
    ir_text = """
define i32 @tbl_fn(i64 %idx) {
entry:
  %addr = add i64 5368717312, %idx
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %ptr, align 1
  ret i32 %v
}
"""
    ov = karyo.OverlayMap()
    ov.add_const(0x140002000, b"\x01\x02\x03\x04\x05\x06\x07\x08", "tbl")

    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    load_inst = [i for i in ir.instructions() if i.opcode == "load"][0]

    # 2-byte range for a 4-byte i32 load must raise RuntimeError
    with pytest.raises(RuntimeError, match="smaller than load width"):
        ir.fold_table_load(load_inst, 0x140002000, 0, 2, ov)

    assert ir.fold_table_load(load_inst, 0x140002000, 0, 8, ov)
    ok, err = ir.verify()
    assert ok, err
    assert "getelementptr inbounds" not in ir.text


def test_promote_memory_arena_x86_signed_and_wraparound_soundness() -> None:
    """x86 `and i32 %x, 0x8000000F` and wrapping `add i32` must not be falsely promoted."""
    ir_text = """
target triple = "i386-pc-windows-msvc"
define i32 @arena_x86(i32 %x) {
entry:
  ; 0x8000000F has bit 31 set, so sign-extending to 64-bit can be negative (-2^31)
  %m = and i32 %x, -2147483633
  %p_i = add i32 268435456, %m
  %p = inttoptr i32 %p_i to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 1
  ret i32 %v
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86", entry_va=0x00401000)
    promoted = ir.promote_memory_arena(0x10000000, 0x1000, "arena")
    assert promoted == 0
    assert "ptr addrspace(1)" in ir.text

