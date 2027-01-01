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


def test_python_b2b_emulator_and_trace_fixes(tmp_path):
    # 1. InjectSpec.reg / InjectSpec.mem accept explicit `override_snapshot` kwarg.
    inj_r = InjectSpec.reg("x", "rax", concrete_value=42, override_snapshot=False)
    assert inj_r.override_snapshot is False
    inj_m = InjectSpec.mem("m", 0x1000, concrete_value=7, override_snapshot=False)
    assert inj_m.override_snapshot is False
    inj_def = InjectSpec.reg("y", "rbx", concrete_value=9)
    assert inj_def.override_snapshot is True

    # 2. Haswell AES-NI + KUSER_SHARED_DATA + custom stack_size + preserved `snap.bp_hits`/`snap.cpuid`
    #    + TraceLifter `cpuid`/`rdrand` + `max_tainted_ops` + ConcreteForkOracle fail-closed on fault.
    #   0: 66 0f 3a df c1 01       aeskeygenassist xmm0, xmm1, 1
    #   6: 8b 04 25 6c 02 fe 7f    mov eax, dword ptr [0x7FFE026C]
    #  13: 48 81 ec 00 00 20 00    sub rsp, 0x200000
    #  20: 48 89 04 24             mov [rsp], rax
    #  24: 48 81 c4 00 00 20 00    add rsp, 0x200000
    #  31: 0f a2                   cpuid
    #  33: 0f c7 f1                rdrand ecx
    #  36: c3                      ret
    code = bytes([
        0x66, 0x0F, 0x3A, 0xDF, 0xC1, 0x01,
        0x8B, 0x04, 0x25, 0x6C, 0x02, 0xFE, 0x7F,
        0x48, 0x81, 0xEC, 0x00, 0x00, 0x20, 0x00,
        0x48, 0x89, 0x04, 0x24,
        0x48, 0x81, 0xC4, 0x00, 0x00, 0x20, 0x00,
        0x0F, 0xA2,
        0x0F, 0xC7, 0xF1,
        0xC3,
    ])
    proj = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, code, str(tmp_path / "ws_b2b"))
    custom_cpuid = {10: (0xAAAA0001, 0xBBBB0002, 0xCCCC0003, 0xDDDD0004)}

    snap = proj.capture_trace_snapshot(
        CODE_BASE,
        stack_size=0x400000,
        cpuid=custom_cpuid,
        watch_pcs=[CODE_BASE + 6],
        break_on_pc_hits=[BreakpointHitSpec(CODE_BASE + 31, 1)],
    )
    assert len(snap.bp_hits) >= 1
    assert any(h.pc == CODE_BASE + 6 for h in snap.bp_hits)
    assert snap.entry_pc == CODE_BASE + 31
    assert snap.regs["rax"] == 10
    assert (10, None) in snap.cpuid or 10 in snap.cpuid

    # TraceLifter honors `snap.cpuid` and `rdrand`.
    obs = proj.trace_observe(snap, TraceStopSpec(max_steps=10, stop_pcs=[CODE_BASE + 36]), collect_builtins=False)
    assert obs.stop_reason == "stop_pc", obs.error
    assert obs.final_regs["rax"] == 0xAAAA0001
    assert obs.final_regs["rbx"] == 0xBBBB0002
    assert obs.final_regs["rdx"] == 0xDDDD0004
    assert obs.final_regs["rcx"] != 0

    # `max_tainted_ops` fails fast with `taint_budget`.
    loop_code = bytes([0x48, 0x83, 0xC0, 0x01, 0x48, 0x83, 0xF0, 0x55, 0xEB, 0xF6])
    proj_loop = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, loop_code, str(tmp_path / "ws_loop"))
    sl = proj_loop.capture_trace_snapshot(CODE_BASE, regs={"rax": 1}, stop_va=CODE_BASE, max_insns=0)
    res_bud = proj_loop.lift_trace(
        sl,
        injects=[InjectSpec.reg("x", "rax")],
        captures=[CaptureSpec.reg("out", "rax")],
        stop=TraceStopSpec(max_steps=50000),
        max_tainted_ops=8,
    )
    assert not res_bud.ok
    assert res_bud.stop_reason == "taint_budget"
    assert res_bud.ir is None

    # ConcreteForkOracle fails closed when explicit stop_pc is never reached within max_steps.
    oracle = proj_loop.concrete_oracle(sl)
    with pytest.raises(RuntimeError, match="max_steps"):
        oracle.eval([], [CaptureSpec.reg("out", "rax")], TraceStopSpec(max_steps=5, stop_pcs=[CODE_BASE + 99]))

    # Function.emulate forwards `stack_size`, and invalid `stack_size` raises in `capture_trace_snapshot`.
    fn = proj.add_function(CODE_BASE, name="aes_kusd")
    emu_fn = fn.emulate(stack_size=0x400000, cpuid=custom_cpuid)
    assert emu_fn.halted_cleanly
    assert emu_fn.hit_insn_limit is False
    assert emu_fn.halted_at_noreturn is False
    with pytest.raises(RuntimeError, match="stack_size"):
        proj.capture_trace_snapshot(CODE_BASE, stack_size=0x1000)

    # `EmulationResult.hit_insn_limit` is exposed on Python bindings.
    emu_limit = proj_loop.emulate(CODE_BASE, regs={"rax": 1}, max_insns=16)
    assert not emu_limit.halted_cleanly
    assert emu_limit.hit_insn_limit is True
    assert emu_limit.halted_at_noreturn is False

    # Resuming with explicit `rsp` preserves `[sp_init]` in overlay, and OOB `snapshot_ranges` fails closed.
    #   mov rax, [rcx]; nop
    resume_code = bytes([0x48, 0x8B, 0x01, 0x90])
    proj_res = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, resume_code, str(tmp_path / "ws_resume"))
    sp_init = 0x7FF00000 + 0x80000 - 0x1000 - 8
    ov_res = proj_res.overlay
    ov_res.add_mutable(sp_init, (0x1122334455667788).to_bytes(8, "little"), label="live_slot")
    emu_res = proj_res.emulate(
        CODE_BASE,
        overlay=ov_res,
        regs={"rsp": sp_init - 0x20, "rcx": sp_init},
        stop_va=CODE_BASE + 3,
    )
    assert emu_res.halted_cleanly, emu_res.error
    assert emu_res.final_regs["rax"] == 0x1122334455667788

    emu_oob = proj_res.emulate(
        CODE_BASE,
        overlay=ov_res,
        regs={"rsp": sp_init - 0x20, "rcx": sp_init},
        stop_va=CODE_BASE + 3,
        snapshot_ranges=[(0x7FF00000, 0x80001)],
    )
    assert not emu_oob.halted_cleanly
    assert "unmapped" in emu_oob.error
    assert emu_oob.snapshots == {}

    # Bug #13: SSE2 packed-integer CALLOTHER userops (`psubusw`, `pavgb`) work end-to-end in Python.
    #   movdqu xmm0, [rcx]; movdqu xmm1, [rdx]; psubusw xmm0, xmm1; pavgb xmm0, xmm1; movdqu [r8], xmm0; ret
    simd_code = bytes([
        0xF3, 0x0F, 0x6F, 0x01,
        0xF3, 0x0F, 0x6F, 0x0A,
        0x66, 0x0F, 0xD9, 0xC1,
        0x66, 0x0F, 0xE0, 0xC1,
        0xF3, 0x41, 0x0F, 0x7F, 0x00,
        0xC3,
    ])
    proj_simd = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, simd_code, str(tmp_path / "ws_simd"))
    ov_simd = proj_simd.overlay
    buf_a, buf_b, buf_out = 0x140020000, 0x140020010, 0x140020020
    a_bytes = (0x0005_FFFF_0010_0001).to_bytes(8, "little") + (0).to_bytes(8, "little")
    b_bytes = (0x000A_0002_0004_0005).to_bytes(8, "little") + (0).to_bytes(8, "little")
    ov_simd.add_mutable(buf_a, a_bytes + b_bytes + bytes(16), label="simd_io")
    snap_simd = proj_simd.capture_trace_snapshot(
        CODE_BASE, overlay=ov_simd, regs={"rcx": buf_a, "rdx": buf_b, "r8": buf_out}, stop_va=CODE_BASE, max_insns=0
    )
    res_simd = proj_simd.lift_trace(
        snap_simd,
        injects=[InjectSpec.mem("a0", buf_a, bit_width=64)],
        captures=[CaptureSpec.mem("o0", buf_out, bit_width=64)],
        stop=TraceStopSpec(max_steps=16, stop_pcs=[CODE_BASE + len(simd_code) - 1]),
        optimize_ir=True,
    )
    assert res_simd.ok, res_simd.error
    emu_simd = proj_simd.emulate(
        CODE_BASE, overlay=ov_simd, regs={"rcx": buf_a, "rdx": buf_b, "r8": buf_out}, snapshot_ranges=[(buf_out, 8)]
    )
    assert emu_simd.halted_cleanly, emu_simd.error
    expected_o0 = int.from_bytes(emu_simd.snapshots[buf_out], "little")
    assert res_simd.concrete_outputs["o0"] == expected_o0
    ev_simd = res_simd.eval_concrete([int.from_bytes(a_bytes[:8], "little")])
    assert ev_simd.ok and not ev_simd.trapped
    assert ev_simd.outputs[0] == expected_o0

    # Online simplification cancels masked shares (`((x ^ m1) ^ m2) ^ (m1 ^ m2) -> x`) without post-opt.
    unmask_code = bytes([
        0x49, 0x89, 0xC0,  # mov r8, rax
        0x49, 0x31, 0xD0,  # xor r8, rdx
        0x49, 0x31, 0xF0,  # xor r8, rsi
        0x49, 0x89, 0xD1,  # mov r9, rdx
        0x49, 0x31, 0xF1,  # xor r9, rsi
        0x4D, 0x31, 0xC8,  # xor r8, r9
        0xEB, 0x00,        # jmp +0
        0xC3,
    ])
    proj_um = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, unmask_code, str(tmp_path / "ws_um"))
    snap_um = proj_um.capture_trace_snapshot(
        CODE_BASE, regs={"rax": 0x1234, "rdx": 0xAAAA, "rsi": 0x5555}, stop_va=CODE_BASE, max_insns=0
    )
    res_um = proj_um.lift_trace(
        snap_um,
        injects=[InjectSpec.reg("x", "rax"), InjectSpec.reg("m1", "rdx"), InjectSpec.reg("m2", "rsi")],
        captures=[CaptureSpec.reg("r8", "r8")],
        stop=TraceStopSpec(max_steps=32, stop_pcs=[CODE_BASE + len(unmask_code) - 1]),
        optimize_ir=False,
        max_tainted_ops=12,
    )
    assert res_um.ok, res_um.error
    ev_um = res_um.eval_concrete([0xFEEDFACE12345678, 0x1111, 0x2222])
    assert ev_um.ok and not ev_um.trapped
    assert ev_um.outputs[0] == 0xFEEDFACE12345678

    # PC/call hooks in Python across `emulate`, `trace_observe`, `concrete_oracle`, and `lift_trace`.
    #   0x00: E8 0B 00 00 00       call +11 (0x10: helper)
    #   0x05: 48 01 D8             add rax, rbx
    #   0x08: C3                   ret
    #   0x09..0x0F: 90 * 7
    #   0x10: 0F 0B                ud2
    hook_code = bytes([
        0xE8, 0x0B, 0x00, 0x00, 0x00,
        0x48, 0x01, 0xD8,
        0xC3,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x0F, 0x0B,
    ])
    helper_va = CODE_BASE + 0x10
    proj_hk = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, hook_code, str(tmp_path / "ws_hook"))

    leaked_ctx = []

    def py_helper(ctx):
        leaked_ctx.append(ctx)
        ctx.return_from_call(ret_val=ctx.read_reg("rcx") * 2 + 1)

    emu_hk = proj_hk.emulate(CODE_BASE, regs={"rcx": 20, "rbx": 5}, pc_hooks={helper_va: py_helper})
    assert emu_hk.halted_cleanly, emu_hk.error
    assert emu_hk.final_regs["rax"] == 46
    with pytest.raises(RuntimeError, match="expired"):
        leaked_ctx[0].read_reg("rax")

    snap_hk = proj_hk.capture_trace_snapshot(
        CODE_BASE, regs={"rcx": 20, "rbx": 5}, break_on_pcs=[CODE_BASE], max_insns=1
    )
    obs_hk = proj_hk.trace_observe(
        snap_hk,
        TraceStopSpec(max_steps=32, stop_pcs=[CODE_BASE + 8]),
        collect_builtins=False,
        pc_hooks={helper_va: py_helper},
    )
    assert obs_hk.stop_reason == "stop_pc", obs_hk.error
    assert obs_hk.final_regs["rax"] == 46

    ora_hk = proj_hk.concrete_oracle(snap_hk, pc_hooks=[karyo.PcHookSpec.return_const(helper_va, 100)])
    out_hk = ora_hk.eval(
        [InjectSpec.reg("b", "rbx", concrete_value=7, override_snapshot=True)],
        [CaptureSpec.reg("out", "rax")],
        TraceStopSpec(max_steps=32, stop_pcs=[CODE_BASE + 8]),
    )
    assert out_hk["out"] == 107

    # In `lift_trace`, hooking with untainted `rcx` succeeds, while tainted `rcx` fails closed by default.
    res_hk_ok = proj_hk.lift_trace(
        snap_hk,
        injects=[InjectSpec.reg("b", "rbx")],
        captures=[CaptureSpec.reg("out", "rax")],
        stop=TraceStopSpec(max_steps=32, stop_pcs=[CODE_BASE + 8]),
        pc_hooks={helper_va: py_helper},
    )
    assert res_hk_ok.ok, res_hk_ok.error
    assert res_hk_ok.eval_concrete([50]).outputs[0] == 91

    res_hk_bad = proj_hk.lift_trace(
        snap_hk,
        injects=[InjectSpec.reg("c", "rcx")],
        captures=[CaptureSpec.reg("out", "rax")],
        stop=TraceStopSpec(max_steps=32, stop_pcs=[CODE_BASE + 8]),
        pc_hooks={helper_va: py_helper},
    )
    assert not res_hk_bad.ok
    assert res_hk_bad.stop_reason == "unsupported"

    # GC reference-cycle collection: hook callback closing over its owning ConcreteForkOracle,
    # PcHookSpec, EmulationOptions, or TraceLiftOptions must be collected cleanly via tp_traverse/tp_clear.
    import gc
    import weakref

    import _karyo_native

    def _make_cycle_refs():
        holder: list = []

        def cyc_hook(ctx):
            _ = holder
            ctx.return_from_call(ret_val=123)

        cyc_spec = karyo.PcHookSpec.from_callback(helper_va, cyc_hook)
        cyc_oracle = proj_hk.concrete_oracle(snap_hk, pc_hooks=[cyc_spec])
        cyc_emu_opts = _karyo_native.EmulationOptions()
        cyc_emu_opts.pc_hooks = [cyc_spec]
        cyc_lift_opts = _karyo_native.TraceLiftOptions()
        cyc_lift_opts.pc_hooks = [cyc_spec]
        cloned_specs = cyc_emu_opts.pc_hooks
        holder.extend([cyc_spec, cyc_oracle, cyc_emu_opts, cyc_lift_opts, cloned_specs[0]])
        return [
            weakref.ref(cyc_spec),
            weakref.ref(cyc_oracle),
            weakref.ref(cyc_oracle._handle),
            weakref.ref(cyc_emu_opts),
            weakref.ref(cyc_lift_opts),
            weakref.ref(cloned_specs[0]),
        ]

    cycle_refs = _make_cycle_refs()
    gc.collect()
    assert all(r() is None for r in cycle_refs)

    # `max_insns=0` in `capture_trace_snapshot` preserves TEB/PEB/stack snapshots & `gs_base`,
    # and 128-bit Python int in `regs={"xmm0": (hi << 64) | lo}` auto-splits into `xmm0` + `xmm0_hi`
    # without overriding an explicit `xmm0_hi`.
    teb_xmm_code = bytes([
        0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00,  # mov rax, gs:[0x30]
        0xF3, 0x0F, 0x7F, 0x01,                                 # movdqu [rcx], xmm0
        0x90,
    ])
    proj_tx = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, teb_xmm_code, str(tmp_path / "ws_tx"))
    ov_tx = proj_tx.overlay
    out_buf = 0x140020000
    ov_tx.add_mutable(out_buf, bytes(16), label="xmm_out")
    val128 = (0x4141414141414141 << 64) | 0x77AA137B8AF7FC2E
    snap0 = proj_tx.capture_trace_snapshot(
        CODE_BASE,
        overlay=ov_tx,
        regs={"rcx": out_buf, "xmm0": val128},
        max_insns=0,
        map_teb_peb=True,
    )
    assert snap0.regs["gs_base"] == 0x7FFDF0000000
    assert snap0.regs["xmm0"] == 0x77AA137B8AF7FC2E
    assert snap0.regs["xmm0_hi"] == 0x4141414141414141
    snap_explicit_hi = proj_tx.capture_trace_snapshot(
        CODE_BASE,
        overlay=ov_tx,
        regs={"rcx": out_buf, "xmm0": val128, "XMM0_HI": 0x1122334455667788},
        max_insns=0,
        map_teb_peb=True,
    )
    assert snap_explicit_hi.regs["xmm0"] == 0x77AA137B8AF7FC2E
    assert snap_explicit_hi.regs["xmm0_hi"] == 0x1122334455667788

    # Sibling setters (`EmulationOptions.initial_regs`, `TraceSnapshot.regs`), case-collision
    # merge with `base_options`, and leading-zero `"xmm00"` guard all behave consistently.
    emu_opts_128 = _karyo_native.EmulationOptions()
    emu_opts_128.initial_regs = {"xmm0": val128, "xmm00": val128}
    assert emu_opts_128.initial_regs["xmm0"] == 0x77AA137B8AF7FC2E
    assert emu_opts_128.initial_regs["xmm0_hi"] == 0x4141414141414141
    assert "xmm00_hi" not in emu_opts_128.initial_regs

    snap_setter = _karyo_native.TraceSnapshot()
    snap_setter.regs = {"XMM0": val128}
    assert snap_setter.regs["XMM0"] == 0x77AA137B8AF7FC2E
    assert snap_setter.regs["xmm0_hi"] == 0x4141414141414141

    base_ci = _karyo_native.EmulationOptions()
    base_ci.initial_regs = {"xmm0": 0x1111, "xmm0_hi": 0xDEADBEEF}
    base_ci.max_insns = 0
    snap_ci = proj_tx._handle.capture_trace_snapshot(
        CODE_BASE,
        overlay=ov_tx._handle,
        regs={"XMM0": (0x2222333344445555 << 64) | 0x6666777788889999},
        options=base_ci,
    )
    assert snap_ci.regs["xmm0"] == 0x6666777788889999
    assert snap_ci.regs["xmm0_hi"] == 0x2222333344445555

    ora_tx = proj_tx.concrete_oracle(snap0)
    tx_out = ora_tx.eval(
        [],
        [
            CaptureSpec.reg("teb", "rax"),
            CaptureSpec.mem("lo", out_buf, 64),
            CaptureSpec.mem("hi", out_buf + 8, 64),
        ],
        TraceStopSpec(max_steps=16, stop_pcs=[CODE_BASE + len(teb_xmm_code) - 1]),
    )
    assert tx_out["teb"] == 0x7FFDF0000000
    assert tx_out["lo"] == 0x77AA137B8AF7FC2E
    assert tx_out["hi"] == 0x4141414141414141

    # Online rotation cancellation (`rol rax, 13; rol rax, 51`) collapses cleanly to `ret i64 %x`.
    rot_code = bytes([0x48, 0xC1, 0xC0, 0x0D, 0x48, 0xC1, 0xC0, 0x33, 0xC3])
    proj_rot = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, rot_code, str(tmp_path / "ws_rot"))
    snap_rot = proj_rot.capture_trace_snapshot(CODE_BASE, regs={"rax": 0x123456789ABCDEF0}, max_insns=0)
    res_rot = proj_rot.lift_trace(
        snap_rot,
        injects=[InjectSpec.reg("x", "rax")],
        captures=[CaptureSpec.reg("out", "rax")],
        stop=TraceStopSpec(max_steps=16, stop_pcs=[CODE_BASE + len(rot_code) - 1]),
        optimize_ir=True,
    )
    assert res_rot.ok, res_rot.error
    assert "ret i64 %x" in res_rot.ir.text

    # SSE4.1 `pblendw xmm0, xmm1, 0xaa; movq rax, xmm0; ret` executes and lifts cleanly in TraceLifter.
    blend_code = bytes([0x66, 0x0F, 0x3A, 0x0E, 0xC1, 0xAA, 0x66, 0x48, 0x0F, 0x7E, 0xC0, 0xC3])
    proj_bl = karyo.from_raw_code("x86_64", 0x140000000, CODE_BASE, blend_code, str(tmp_path / "ws_bl"))
    snap_bl = proj_bl.capture_trace_snapshot(
        CODE_BASE,
        regs={"xmm0": 0x1111222233334444, "xmm1": 0xAAAABBBBCCCCDDDD},
        max_insns=0,
    )
    res_bl = proj_bl.lift_trace(
        snap_bl,
        injects=[InjectSpec.reg("x0", "xmm0")],
        captures=[CaptureSpec.reg("out", "rax")],
        stop=TraceStopSpec(max_steps=16, stop_pcs=[CODE_BASE + len(blend_code) - 1]),
        optimize_ir=True,
    )
    assert res_bl.ok, res_bl.error
    # imm8 = 0xAA = 0b10101010 -> words 0,2 from xmm0 (0x4444, 0x2222), words 1,3 from xmm1 (0xCCCC, 0xAAAA).
    assert res_bl.concrete_outputs["out"] == 0xAAAA2222CCCC4444
