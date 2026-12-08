"""Regression tests: memory safety, UAF, hangs, AVX reg buffer, __chkstk."""

from __future__ import annotations

from pathlib import Path

import pytest

import karyo
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_concolic_state_proxy_expires_outside_callback(tmp_path: Path) -> None:
    """Saving ConcolicStateProxy from a callback must not UAF after exploration returns."""
    # mov rax, rcx; add rax, 1; ret
    code = b"\x48\x89\xC8\x48\x83\xC0\x01\xC3"
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "proxy_uaf_ws")

    leaked_states: list[karyo.ConcolicStateProxy] = []

    def custom_key(state: karyo.ConcolicStateProxy, next_va: int, default_ctx: int) -> int:
        leaked_states.append(state)
        _ = state.reg("rax")
        return default_ctx

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        budgets=karyo.ConcolicBudgetSpec(max_nodes=16),
        node_key=karyo.NodeKeySpec(custom_key_fn=custom_key),
    )
    res = proj.explore_concolic(cfg)
    assert res.ir is not None

    # Force a branch so custom_key is definitely invoked (add a short jz)
    code_br = b"\x48\x85\xC9\x74\x03\x48\xFF\xC0\xC3"
    proj2 = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_br, tmp_path / "proxy_uaf_ws2")
    proj2.explore_concolic(cfg)
    assert len(leaked_states) >= 1

    with pytest.raises(RuntimeError, match="expired"):
        leaked_states[0].reg("rax")
    with pytest.raises(RuntimeError, match="expired"):
        leaked_states[0].mem(0x140001000, 8)


def test_concolic_symbolic_rep_movsb_terminates_cleanly(tmp_path: Path) -> None:
    """Symbolic `rep movsb` must not infinite-loop/OOM inside emit_node."""
    # rep movsb (F3 A4); mov eax, 7 (B8 07 00 00 00); ret (C3)
    code = b"\xF3\xA4\xB8\x07\x00\x00\x00\xC3"
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "rep_movsb_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        symbolic_regs=["RCX", "RSI", "RDI"],
        budgets=karyo.ConcolicBudgetSpec(max_nodes=32),
    )
    res = proj.explore_concolic(cfg)
    assert res.ir is not None
    ok, err = res.ir.verify()
    assert ok, f"IR verification failed: {err}"
    assert res.nodes_emitted <= 32


def test_concolic_avx_ymm_registers_no_overflow(tmp_path: Path) -> None:
    """Touching YMM0..YMM15 must not overflow the compact register buffer or break XMM aliasing."""
    # vpxor ymm0, ymm0, ymm0; vpxor ymm1..ymm15; movq rax, xmm0; ret
    code = bytearray()
    # VEX 2-byte vpxor ymmN, ymmN, ymmN for N=0..7 (C5 F5 EF C0, etc.)
    for i in range(8):
        vvvv = (~i) & 0xF
        byte1 = (1 << 7) | (vvvv << 3) | (1 << 2) | 1  # R=1, vvvv, L=1 (256-bit), pp=01 (66)
        modrm = 0xC0 | (i << 3) | i
        code += bytes([0xC5, byte1, 0xEF, modrm])
    # VEX 3-byte vpxor ymmN, ymmN, ymmN for N=8..15 (C4 41 .. EF ..)
    for i in range(8, 16):
        lo = i & 7
        vvvv = (~i) & 0xF
        # byte1: R=0 (ext reg), X=1, B=0 (ext rm), mmmmm=00001 (0F) -> 0x41
        byte1 = 0x41
        # byte2: W=0, vvvv, L=1 (256-bit), pp=01 (66)
        byte2 = (vvvv << 3) | (1 << 2) | 1
        modrm = 0xC0 | (lo << 3) | lo
        code += bytes([0xC4, byte1, byte2, 0xEF, modrm])
    # movq rax, xmm0 (66 48 0F 7E C0); ret (C3)
    code += b"\x66\x48\x0F\x7E\xC0\xC3"

    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(code), tmp_path / "avx_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        budgets=karyo.ConcolicBudgetSpec(max_nodes=16),
    )
    res = proj.explore_concolic(cfg)
    assert res.ir is not None
    ok, err = res.ir.verify()
    assert ok, f"IR verification failed: {err}"
    assert "ret i64 0" in res.ir.text


def test_x86_32_emulator_read_all_gprs_with_teb(tmp_path: Path) -> None:
    """32-bit emulation with TEB/watch_pcs must not overflow stack on UC_X86_REG_FS_BASE."""
    # mov eax, 0x1234; ret
    code = b"\xB8\x34\x12\x00\x00\xC3"
    proj = karyo.from_raw_code("x86", 0x00400000, 0x00401000, code, tmp_path / "emu32_ws")
    res = proj.emulate(
        0x00401000,
        map_teb_peb=True,
        watch_pcs=[0x00401000],
        max_insns=64,
    )
    assert res.halted_cleanly
    assert res.final_regs["eax"] == 0x1234
    assert len(res.bp_hits) >= 1


def test_pe_patcher_chkstk_stub_x64_executes_cleanly(tmp_path: Path) -> None:
    """Patched x64 function emitting `call __chkstk` (>4KB stack) must not hit 0xCC int3."""
    # Original function: mov rax, rcx; add rax, 42; ret
    orig_code = b"\x48\x89\xC8\x48\x83\xC0\x2A\xC3"
    pe_bytes = build_pe64_three_sections(orig_code, b"\x00" * 0x200, b"\x00" * 0x200)
    pe_path = tmp_path / "chkstk_orig.exe"
    pe_path.write_bytes(pe_bytes)

    proj = karyo.create(pe_path, tmp_path / "chkstk_ws")
    # Provide replacement LLVM IR with an 8KB local stack allocation to force LLVM to emit `call __chkstk`
    ir_text = """
target triple = "x86_64-pc-windows-msvc"
define i64 @sub_140001000(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %buf = alloca [8192 x i8], align 16
  %p0 = getelementptr inbounds [8192 x i8], ptr %buf, i64 0, i64 0
  store volatile i64 %rcx, ptr %p0, align 8
  %v = load volatile i64, ptr %p0, align 8
  %res = add i64 %v, 42
  ret i64 %res
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    fn = proj.add_function(0x140001000, "sub_140001000")
    fn.replace_ir(ir)

    out_pe = tmp_path / "chkstk_patched.exe"
    proj.patch_binary(out_pe, [0x140001000])

    patched_proj = karyo.create(out_pe, tmp_path / "chkstk_patched_ws")
    emu = patched_proj.emulate(0x140001000, regs={"rcx": 100}, max_insns=5000)
    assert emu.halted_cleanly, f"Patched __chkstk function crashed: {emu.error}"
    assert emu.final_regs["rax"] == 142
