"""Regression tests: SmtEngine, CoBRA, and MicroEmulator verification soundness."""

from __future__ import annotations

from pathlib import Path

import karyo


def test_smt_verify_equiv_catches_deleted_ram_store() -> None:
    """Deleting a store to addrspace(1) RAM must NEVER prove equivalent."""
    ir_a = karyo.module_from_ir(
        """
define i64 @f(i64 %rcx, i64 %rdx) {
entry:
  %p = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 %rcx, ptr addrspace(1) %p, align 1
  ret i64 0
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    ir_b = karyo.module_from_ir(
        """
define i64 @f(i64 %rcx, i64 %rdx) {
entry:
  ret i64 0
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    proof = karyo.smt.verify_equiv(ir_a, ir_b, fuzz_rounds=0)
    assert not proof.equivalent
    assert proof.status != "proven"


def test_smt_verify_equiv_rejects_deleted_impure_call() -> None:
    """Deleting an impure void call must fail closed (Unknown), never Proven."""
    ir_a = karyo.module_from_ir(
        """
declare void @ext_winexec(i64)
define i64 @f(i64 %rcx) {
entry:
  call void @ext_winexec(i64 %rcx)
  ret i64 0
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    ir_b = karyo.module_from_ir(
        """
define i64 @f(i64 %rcx) {
entry:
  ret i64 0
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    proof = karyo.smt.verify_equiv(ir_a, ir_b, fuzz_rounds=0)
    assert not proof.equivalent
    assert proof.status == "unknown"


def test_smt_verify_equiv_catches_umul_with_overflow_flag() -> None:
    """umul.with.overflow flag (idx 1) must be modeled accurately, not hardcoded to 0."""
    ir_a = karyo.module_from_ir(
        """
declare {i64, i1} @llvm.umul.with.overflow.i64(i64, i64)
define i64 @f(i64 %rcx, i64 %rdx) {
entry:
  %m = call {i64, i1} @llvm.umul.with.overflow.i64(i64 %rcx, i64 %rdx)
  %ov = extractvalue {i64, i1} %m, 1
  %z = zext i1 %ov to i64
  ret i64 %z
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    ir_b = karyo.module_from_ir(
        """
define i64 @f(i64 %rcx, i64 %rdx) {
entry:
  ret i64 0
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    proof = karyo.smt.verify_equiv(ir_a, ir_b, fuzz_rounds=0)
    assert not proof.equivalent
    assert proof.status == "counterexample_found"


def test_smt_verify_equiv_does_not_prove_truncated_loops() -> None:
    """Loops exceeding max_loop_iters must return Unknown, never falsely Proven."""
    loop_tpl = """
define i64 @f(i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, 100
  br i1 %done, label %exit, label %loop
exit:
  ret i64 {RET}
}
"""
    ir_a = karyo.module_from_ir(loop_tpl.replace("{RET}", "42"), arch="x86_64", entry_va=0x140001000)
    ir_b = karyo.module_from_ir(loop_tpl.replace("{RET}", "99"), arch="x86_64", entry_va=0x140001000)
    proof = karyo.smt.verify_equiv(ir_a, ir_b, fuzz_rounds=0)
    assert not proof.equivalent
    assert proof.status == "unknown"


def test_smt_opaque_pred_does_not_fold_fptosi_vs_bitcast() -> None:
    """fptosi double->i64 and bitcast double->i64 must NOT be treated as identical in eval_cone."""
    ir = karyo.module_from_ir(
        """
define i64 @fp_branch(double %x) {
entry:
  %a = fptosi double %x to i64
  %b = bitcast double %x to i64
  %c = icmp eq i64 %a, %b
  br i1 %c, label %t, label %f
t:
  ret i64 1
f:
  ret i64 2
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    folded = ir.fold_opaque_predicates()
    assert folded == 0
    assert "br i1 %c" in ir.text


def test_emulator_infinite_loop_max_insns_not_halted_cleanly(tmp_path: Path) -> None:
    """Hitting max_insns on an infinite loop must set halted_cleanly=False."""
    code = b"\xEB\xFE"  # jmp $ (infinite self-loop)
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "inf_loop_ws")
    res = proj.emulate(0x140001000, max_insns=20)
    assert not res.halted_cleanly
    assert "max_insns" in res.error


def test_smt_verify_equiv_models_addrspace0_memset() -> None:
    """llvm.memset on addrspace(0) must overwrite prior stores instead of being silently skipped."""
    ir_a = karyo.module_from_ir(
        """
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
define i64 @f() {
entry:
  %p = alloca i64, align 8
  store i64 42, ptr %p, align 8
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 8, i1 false)
  %v = load i64, ptr %p, align 8
  ret i64 %v
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    ir_42 = karyo.module_from_ir(
        """
define i64 @f() {
entry:
  ret i64 42
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    ir_0 = karyo.module_from_ir(
        """
define i64 @f() {
entry:
  ret i64 0
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    proof_wrong = karyo.smt.verify_equiv(ir_a, ir_42, fuzz_rounds=0)
    assert not proof_wrong.equivalent
    proof_right = karyo.smt.verify_equiv(ir_a, ir_0, fuzz_rounds=0)
    assert proof_right.equivalent

