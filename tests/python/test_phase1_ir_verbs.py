"""Phase 1 IR verbs soundness tests: remove replace_with_icmps, PHI preservation, store aliasing."""

from __future__ import annotations

import struct

import karyo
from karyo._native_loader import _native


def test_replace_with_icmps_removed() -> None:
    """Unsound replace_with_icmps verb must be removed from LiftedIR and native bindings."""
    ir = karyo.LiftedIR.from_ir(
        """
define i64 @f(i64 %x) {
entry:
  ret i64 %x
}
"""
    )
    assert not hasattr(ir, "replace_with_icmps")
    assert not hasattr(_native, "module_replace_with_icmps")


def test_replace_indirect_br_preserves_surviving_target_phis() -> None:
    """replace_indirect_br must preserve PHIs on surviving targets that drop to 1 predecessor temporarily."""
    ir_text = """
declare void @karyo.jump_indirect(i64)

define i64 @f(i1 %cond, i64 %t) {
entry:
  br i1 %cond, label %bb, label %other

bb:
  call void @karyo.jump_indirect(i64 %t)
  br label %t1

other:
  br label %t1

t1:
  %p = phi i64 [ 111, %bb ], [ 222, %other ]
  ret i64 %p

t2:
  ret i64 0
}
"""
    ir = karyo.LiftedIR.from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    jcalls = [ins for ins in ir.instructions() if ins.is_karyo_indirect_br()]
    assert len(jcalls) == 1

    assert ir.replace_indirect_br(jcalls[0], {1: "t1", 2: "t2"}) is True
    ok, err = ir.verify()
    assert ok, err

    t1_blocks = [b for b in ir.blocks if b.name == "t1"]
    assert len(t1_blocks) == 1
    t1_phis = [ins for ins in t1_blocks[0].insts if ins.opcode == "phi"]
    assert len(t1_phis) == 1, f"Expected surviving PHI in %t1, got:\n{ir.text}"
    assert "[ 111, %bb ]" in t1_phis[0].text
    assert "[ 222, %other ]" in t1_phis[0].text


def test_fold_table_load_rejects_aliasing_store() -> None:
    """fold_table_load must return False and preserve the load when an aliasing addrspace(1) store precedes it."""
    ir_text = """
define i64 @tbl_aliasing_store(i64 %idx, i64 %val) {
entry:
  %store_ptr = inttoptr i64 5368717312 to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %store_ptr, align 8
  %masked = and i64 %idx, 1
  %off = mul i64 %masked, 8
  %addr = add i64 5368717312, %off
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %ptr, align 8
  ret i64 %v
}
"""
    ov = karyo.OverlayMap()
    ov.add_const(0x140002000, struct.pack("<QQ", 111, 222), "tbl")

    ir = karyo.LiftedIR.from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    loads = [ins for ins in ir.instructions() if ins.opcode == "load" and ins.addrspace == 1]
    assert len(loads) == 1

    assert ir.fold_table_load(loads[0], 0x140002000, 0, 16, ov) is False
    ok, err = ir.verify()
    assert ok, err

    remaining_loads = [ins for ins in ir.instructions() if ins.opcode == "load" and ins.addrspace == 1]
    assert len(remaining_loads) == 1
    assert "karyo_tbl_" not in ir.text


def test_ir_verbs_signed_gep_call_attrs_and_overshift() -> None:
    """Verify signed GEP index sign-extension, call attrs/CC preservation, and overshift fail-closed."""
    # 1. Signed i8 GEP index must use sext (not zext).
    gep_ir = """
define i8 @tbl_signed(i8 %idx) {
entry:
  %ptr = getelementptr i8, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), i8 %idx
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
"""
    ov = karyo.OverlayMap()
    ov.add_const(0x140002000, bytes(range(256)), "tbl")
    ir = karyo.LiftedIR.from_ir(gep_ir, arch="x86_64", entry_va=0x140001000)
    loads = [ins for ins in ir.instructions() if ins.opcode == "load" and ins.addrspace == 1]
    assert len(loads) == 1
    assert ir.fold_table_load(loads[0], 0x140002000, 0, 256, ov, require_const=True) is True
    assert "sext i8 %idx to i64" in ir.text
    assert "zext i8 %idx to i64" not in ir.text

    # 2. canonicalize_constant_calls skips CallingConv mismatch and preserves call attrs/metadata.
    call_ir = """
declare x86_stdcallcc i32 @sub_402000(i32)

define i32 @calls(ptr %a, i32 %x) {
entry:
  %r1 = call x86_stdcallcc i32 inttoptr (i64 4198400 to ptr)(ptr byval(i64) %a, i32 inreg %x) #0, !karyo.va !0
  %r2 = call i32 inttoptr (i64 4202496 to ptr)(i32 %x)
  %s = add i32 %r1, %r2
  ret i32 %s
}
attributes #0 = { nounwind }
!0 = !{i64 4198400}
"""
    ir_calls = karyo.LiftedIR.from_ir(call_ir, arch="x86", entry_va=0x401000)
    assert ir_calls.canonicalize_constant_calls() == 1
    assert "@sub_401000" in ir_calls.text
    assert "byval(i64)" in ir_calls.text
    assert "!karyo.va" in ir_calls.text
    assert "inttoptr (i64 4202496 to ptr)" in ir_calls.text

    # 3. eval_boolean_cone returns None on overshift shl 1, 64.
    ovsh_ir = """
define i64 @ovsh(i1 %b) {
entry:
  %z = zext i1 %b to i64
  %sh = add i64 %z, 63
  %tgt = shl i64 1, %sh
  ret i64 %tgt
}
"""
    ir_ov = karyo.LiftedIR.from_ir(ovsh_ir, arch="x86_64", entry_va=0x140001000)
    tgt_ins = next(ins for ins in ir_ov.instructions() if ins.opcode == "shl")
    assert ir_ov.eval_boolean_cone(tgt_ins, strict_01=True) is None
