"""End-to-end Python tests for TraceLifter, ConcreteForkOracle, and !karyo.trace_slice firewall."""

from __future__ import annotations

import pytest

import karyo
from karyo import (
    BreakpointHitSpec,
    CaptureSpec,
    InjectSpec,
    TraceStopSpec,
)

CODE_BASE = 0x140001000


def test_python_capture_observe_lift_and_firewall(tmp_path):
    # rax = ((rcx ^ 0x1337) << 2) * rdx; ret
    #   0: 48 89 c8                mov rax, rcx
    #   3: 48 35 37 13 00 00       xor rax, 0x1337
    #   9: 48 c1 e0 02             shl rax, 2
    #  13: 48 0f af c2             imul rax, rdx
    #  17: c3                      ret
    code = bytes([
        0x48, 0x89, 0xC8,
        0x48, 0x35, 0x37, 0x13, 0x00, 0x00,
        0x48, 0xC1, 0xE0, 0x02,
        0x48, 0x0F, 0xAF, 0xC2,
        0xC3,
    ])
    proj = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, code, str(tmp_path / "ws"))

    snap = proj.capture_trace_snapshot(
        CODE_BASE,
        regs={"rcx": 0x100, "rdx": 7},
        break_on_pc_hits=[BreakpointHitSpec(CODE_BASE + 3, 1)],
    )
    assert snap.entry_pc == CODE_BASE + 3
    assert snap.regs["rax"] == 0x100

    obs = proj.trace_observe(
        snap,
        stop=TraceStopSpec(max_steps=100, stop_pcs=[CODE_BASE + 17]),
        watch_pcs=[CODE_BASE + 9],
        collect_builtins=True,
    )
    assert obs.stop_reason == "stop_pc"
    assert obs.final_regs["rax"] == (((0x100 ^ 0x1337) << 2) * 7)
    assert len(obs.shifts) >= 1
    assert obs.shifts[0].src == (0x100 ^ 0x1337)
    assert len(obs.mul_clusters) == 1
    assert obs.pc_hit_counts[CODE_BASE + 9] == 1

    res = proj.lift_trace(
        snap,
        injects=[
            InjectSpec.reg("x", "rax", bit_width=64),
            InjectSpec.reg("k", "rdx", bit_width=64),
        ],
        captures=[CaptureSpec.reg("out", "rax", bit_width=64)],
        stop=TraceStopSpec(max_steps=100, stop_pcs=[CODE_BASE + 17]),
        optimize_ir=True,
    )
    assert res.ok, res.error
    assert res.concrete_outputs["out"] == (((0x100 ^ 0x1337) << 2) * 7)
    assert res.ir is not None
    assert res.ir.is_trace_slice
    assert "!karyo.trace_slice" in res.ir.text

    # Concrete IR evaluation & verification against ConcreteForkOracle:
    oracle = proj.concrete_oracle(snap)
    verify = res.verify_against_oracle(
        oracle,
        cases=[
            [InjectSpec.reg("x", "rax", concrete_value=0x100), InjectSpec.reg("k", "rdx", concrete_value=7)],
            [InjectSpec.reg("x", "rax", concrete_value=0x9999), InjectSpec.reg("k", "rdx", concrete_value=13)],
        ],
        captures=[CaptureSpec.reg("out", "rax", bit_width=64)],
        stop=TraceStopSpec(max_steps=100, stop_pcs=[CODE_BASE + 17]),
    )
    assert verify.passed, verify.reason
    assert verify.cases_tested == 2

    # Firewall: production COFF emission must fail; preview COFF emission must succeed.
    with pytest.raises(RuntimeError):
        res.ir.emit_coff(allow_preview=False)
    preview_coff = res.ir.emit_coff(allow_preview=True)
    assert len(preview_coff) > 64


def test_python_concrete_fork_oracle_batch(tmp_path):
    #   0: 48 01 d0       add rax, rdx
    #   3: 48 31 c8       xor rax, rcx
    #   6: c3             ret
    code = bytes([
        0x48, 0x01, 0xD0,
        0x48, 0x31, 0xC8,
        0xC3,
    ])
    proj = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, code, str(tmp_path / "ws2"))
    snap = proj.capture_trace_snapshot(
        CODE_BASE,
        regs={"rax": 1, "rdx": 2, "rcx": 0xFF},
        break_on_pc_hits=[BreakpointHitSpec(CODE_BASE, 1)],
    )
    oracle = proj.concrete_oracle(snap)
    stop = TraceStopSpec(max_steps=50, stop_pcs=[CODE_BASE + 6])
    caps = [CaptureSpec.reg("out", "rax", bit_width=64)]

    outs = oracle.eval_batch(
        [
            [InjectSpec.reg("a", "rax", concrete_value=10), InjectSpec.reg("b", "rdx", concrete_value=20)],
            [InjectSpec.reg("a", "rax", concrete_value=100), InjectSpec.reg("b", "rdx", concrete_value=5)],
        ],
        caps,
        stop,
    )
    assert outs[0]["out"] == ((10 + 20) ^ 0xFF)
    assert outs[1]["out"] == ((100 + 5) ^ 0xFF)


def test_python_general_primitives_compose_for_masked_code(tmp_path):
    # Demonstrates composing ONLY general primitives (`trace_observe(..., perturbations=...)`,
    # `ShiftSample.src`, `TraceSnapshot.find_value`, `CaptureSpec.reg_at_pc`, `advance_to` + `snapshot`,
    # `xor_delta`, and `verify_against_oracle`) to analyze 2-share masked code cleanly in Python:
    #   rax = share0 = x ^ m, rbx = share1 = m
    #   0: 48 89 c1          mov rcx, rax
    #   3: 48 89 da          mov rdx, rbx
    #   6: 48 c1 e9 05       shr rcx, 5     <-- pc0
    #  10: 48 c1 ea 05       shr rdx, 5     <-- pc1
    #  14: 48 31 d1          xor rcx, rdx   (unmasked x >> 5)
    #  17: 90                nop            <-- stop_pc
    code = bytes([
        0x48, 0x89, 0xC1,
        0x48, 0x89, 0xDA,
        0x48, 0xC1, 0xE9, 0x05,
        0x48, 0xC1, 0xEA, 0x05,
        0x48, 0x31, 0xD1,
        0x90,
    ])
    proj = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, code, str(tmp_path / "ws3"))
    X = 0x1122334455667788
    M0 = 0xAAAAAAAAAAAAAAAA
    MASK_DELTA = 0x123456789ABCDEF0

    s0 = proj.capture_trace_snapshot(
        CODE_BASE, regs={"rax": X ^ M0, "rbx": M0}, break_on_pc_hits=[BreakpointHitSpec(CODE_BASE, 1)]
    )
    stop = TraceStopSpec(max_steps=50, stop_pcs=[CODE_BASE + 17])

    # 1. Differential observation via general `perturbations` (flipping mask on both shares):
    o0 = proj.trace_observe(s0, stop, collect_builtins=True)
    o1 = proj.trace_observe(
        s0,
        stop,
        collect_builtins=True,
        perturbations=[
            InjectSpec.reg("dm0", "rax", concrete_value=MASK_DELTA, xor_delta=True),
            InjectSpec.reg("dm1", "rbx", concrete_value=MASK_DELTA, xor_delta=True),
        ],
    )
    s0_sh5 = [s for s in o0.shifts if s.amount == 5]
    s1_sh5 = [s for s in o1.shifts if s.amount == 5]
    assert len(s0_sh5) == 2 and len(s1_sh5) == 2
    assert (s0_sh5[0].src ^ s0_sh5[1].src) == X
    assert (s1_sh5[0].src ^ s1_sh5[1].src) == X
    assert s0_sh5[0].src != s1_sh5[0].src

    # 2. General `advance_to` + `snapshot()` + `find_value()` + `RegAtPc` + `xor_delta`:
    oracle = proj.concrete_oracle(s0)
    oracle.advance_to(TraceStopSpec(max_steps=2))
    assert oracle.entry_pc == CODE_BASE + 6
    chk = oracle.snapshot()
    regs_found, _ = chk.find_value(X ^ M0)
    assert "rcx" in regs_found

    out = oracle.eval(
        [InjectSpec.reg("dx", "rcx", concrete_value=0xFF, xor_delta=True)],
        [
            CaptureSpec.reg_at_pc("s0", CODE_BASE + 6, "rcx"),
            CaptureSpec.reg_at_pc("s1", CODE_BASE + 10, "rdx"),
        ],
        stop,
    )
    assert (out["s0"] ^ out["s1"]) == (X ^ 0xFF)

    # 3. Lift symbolic slice capturing both shares independently via RegAtPc and verify:
    lifted = proj.lift_trace(
        chk,
        injects=[InjectSpec.reg("s0_in", "rcx")],
        captures=[
            CaptureSpec.reg_at_pc("s0", CODE_BASE + 6, "rcx"),
            CaptureSpec.reg_at_pc("s1", CODE_BASE + 10, "rdx"),
        ],
        stop=stop,
        optimize_ir=True,
    )
    assert lifted.ok, lifted.error
    ev = lifted.eval_concrete([0x12345])
    assert ev.ok and not ev.trapped
    assert ev.outputs == [0x12345, M0]


def test_python_trace_stepper_fails_closed_on_unsupported_op(tmp_path):
    # 0: 66 0f 38 dc c1   aesenc xmm0, xmm1
    # 5: 90               nop
    code = bytes([0x66, 0x0F, 0x38, 0xDC, 0xC1, 0x90])
    proj = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, code, str(tmp_path / "ws_unsup"))
    snap = proj.capture_trace_snapshot(
        CODE_BASE,
        regs={"xmm0": 0x1122334455667788, "xmm1": 0xCAFEBABE},
        break_on_pc_hits=[BreakpointHitSpec(CODE_BASE, 1)],
    )
    stop = TraceStopSpec(max_steps=10, stop_pcs=[CODE_BASE + 5])

    obs = proj.trace_observe(snap, stop, collect_builtins=False)
    assert obs.stop_reason == "unsupported"
    assert "aesenc" in obs.error
    assert obs.final_pc == CODE_BASE
    assert obs.final_regs["xmm0"] == 0x1122334455667788

    res = proj.lift_trace(
        snap,
        injects=[InjectSpec.reg("x", "xmm0", bit_width=64)],
        captures=[CaptureSpec.reg("out", "xmm0", bit_width=64)],
        stop=stop,
    )
    assert not res.ok
    assert res.stop_reason == "unsupported"
    assert "aesenc" in res.error
    assert res.ir is None

    oracle = proj.concrete_oracle(snap)
    with pytest.raises(RuntimeError, match="aesenc"):
        oracle.eval([], [CaptureSpec.reg("out", "xmm0", bit_width=64)], stop)
    with pytest.raises(RuntimeError, match="aesenc"):
        oracle.advance_to(stop)
    assert oracle.entry_pc == CODE_BASE
