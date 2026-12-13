"""Phase 3 E2E tests: Bitwuzla equivalence proof gate in Experiments, OpaquePredicatePass,
interleaved indirect-jump CFG recovery, and PE patching of recovered switch tables."""

from __future__ import annotations

import struct
from pathlib import Path

import unicorn.x86_const as x86

import karyo
from karyo import passes
from test_phase2_patching_e2e import build_pe64, emulate_pe64_call


def test_experiment_smt_proof_gate_and_verify_equiv(tmp_path: Path) -> None:
    """Combines OLLVM number-theoretic opaque predicate `((rcx * (rcx + 1)) & 1) != 0`
    with linear MBA `(rcx ^ rdx) + 2*(rcx & rdx)`, proves bit-exact equivalence via Bitwuzla
    across saved commits, patches PE, and executes under Unicorn."""
    # 0x140001000:
    #   lea rax, [rcx + 1]        (48 8d 41 01)
    #   imul rax, rcx             (48 0f af c1)
    #   test al, 1                (a8 01)
    #   jnz bogus                 (75 14) -> skips 20 bytes to bogus
    #   mov rax, rcx              (48 89 c8)   [3]
    #   xor rax, rdx              (48 31 d0)   [3]
    #   mov r10, rcx              (49 89 ca)   [3]
    #   and r10, rdx              (49 21 d2)   [3]
    #   shl r10, 1                (49 d1 e2)   [3]
    #   add rax, r10              (4c 01 d0)   [3]
    #   ret                       (c3)         [1] -> 19 bytes (0x13)
    # bogus:
    #   mov eax, 0xbadf00d        (b8 0d f0 ad 0b)
    #   ret                       (c3)
    code = bytes([
        0x48, 0x8D, 0x41, 0x01,
        0x48, 0x0F, 0xAF, 0xC1,
        0xA8, 0x01,
        0x75, 0x13,
        0x48, 0x89, 0xC8,
        0x48, 0x31, 0xD0,
        0x49, 0x89, 0xCA,
        0x49, 0x21, 0xD2,
        0x49, 0xD1, 0xE2,
        0x4C, 0x01, 0xD0,
        0xC3,
        0xB8, 0x0D, 0xF0, 0xAD, 0x0B,
        0xC3,
    ])

    orig_exe = tmp_path / "opaque_mba.exe"
    patched_exe = tmp_path / "opaque_mba_clean.exe"
    ws_dir = tmp_path / "opaque_mba.karyo"
    orig_exe.write_bytes(build_pe64(code))

    proj = karyo.create(orig_exe, ws_dir)
    fn = proj.func(0x140001000)

    # Commit unsimplified baseline lift
    with proj.experiment("baseline") as exp:
        base_ir = fn.lift(opt_pipeline="mem2reg,dce")
        assert base_ir.metrics.block_count >= 3
        base_commit = exp.commit("Baseline with opaque predicate + MBA")

    # Deobfuscate with SmtOpaquePred + MBASimplify and gate commit on Bitwuzla equivalence proof!
    with proj.experiment("smt_deobf") as exp:
        clean_ir = fn.lift(opt_pipeline=passes.DEOBF_SMT_PIPELINE)
        assert clean_ir.metrics.block_count == 1
        assert clean_ir.metrics.insn_count == 2  # literally `add i64 %rdx, %rcx` + `ret`!
        assert "xor" not in clean_ir.text

        proof = exp.verify_equiv(fn)
        assert proof.equivalent is True
        assert proof.status == "smt_proven"
        assert proof.fuzz_passed is True
        clean_commit = exp.commit(f"Verified deobfuscation ({proof.status})")

    # Verify Bitwuzla equivalence between baseline commit and clean commit via Python API
    ir_base = fn.load_ir(base_commit)
    ir_clean = fn.load_ir(clean_commit)
    assert ir_base is not None and ir_clean is not None
    api_proof = karyo.smt.verify_equiv(ir_base, ir_clean, overlay=fn.overlay)
    assert api_proof.equivalent is True
    assert api_proof.status == "smt_proven"

    # Patch PE and verify Unicorn execution
    proj.patch_binary(patched_exe, [fn])
    out_regs, _ = emulate_pe64_call(
        patched_exe,
        0x140001000,
        {x86.UC_X86_REG_RCX: 0x1000000000000005, x86.UC_X86_REG_RDX: 0x200000000000000A},
    )
    assert out_regs[x86.UC_X86_REG_RAX] == 0x300000000000000F


def test_interleaved_indirect_jump_recovery_patch_and_unicorn(tmp_path: Path) -> None:
    """End-to-end test of interleaved CFG <-> LLVM <-> Bitwuzla indirect jump table recovery,
    recompilation to COFF SwitchInst, PE binary patching, and Unicorn execution!"""
    # 0x140001000:
    #   and ecx, 3                      (83 e1 03)
    #   lea r10, [rip + 0xff6]          (4c 8d 15 f6 0f 00 00) -> next_ip=0x100a + 0xff6 = 0x2000
    #   mov rax, [r10 + rcx*8]          (49 8b 04 ca)
    #   jmp rax                         (ff e0)
    text = bytearray(b"\xCC" * 0x80)
    dispatch = bytes([
        0x83, 0xE1, 0x03,
        0x4C, 0x8D, 0x15, 0xF6, 0x0F, 0x00, 0x00,
        0x49, 0x8B, 0x04, 0xCA,
        0xFF, 0xE0,
    ])
    text[0 : len(dispatch)] = dispatch

    # 4 jump table case blocks in .text:
    #   0x1030: lea rax, [rdx + 100]; ret
    #   0x1040: lea rax, [rdx + 200]; ret
    #   0x1050: lea rax, [rdx + 300]; ret
    #   0x1060: lea rax, [rdx + 400]; ret
    for off, add_val in [(0x30, 100), (0x40, 200), (0x50, 300), (0x60, 400)]:
        insn = b"\x48\x8D\x82" + struct.pack("<i", add_val) + b"\xC3"
        text[off : off + len(insn)] = insn

    jtable = struct.pack("<4Q", 0x140001030, 0x140001040, 0x140001050, 0x140001060)

    orig_exe = tmp_path / "jtable.exe"
    patched_exe = tmp_path / "jtable_patched.exe"
    ws_dir = tmp_path / "jtable.karyo"
    orig_exe.write_bytes(build_pe64(bytes(text), jtable))

    proj = karyo.create(orig_exe, ws_dir)
    fn = proj.func(0x140001000)

    # Static CFG is incomplete (only 1 block)
    assert len(fn.cfg().blocks) == 1
    assert len(fn.cfg().unresolved_indirect_blocks) == 1

    # Interleaved Bitwuzla recovery discovers all 4 cases, lifts into SwitchInst, and optimizes!
    with proj.experiment("recover_jump_table") as exp:
        res = fn.resolve_indirect_jumps(opt_pipeline=passes.DEOBF_STANDARD_PIPELINE)
        assert len(res.cfg.blocks) == 5
        assert len(res.cfg.unresolved_indirect_blocks) == 0
        ok, err = res.ir.verify()
        assert ok, err
        assert "switch" in res.ir.text
        exp.commit("Recovered 4-way indirect jump table via Bitwuzla")

    proj.patch_binary(patched_exe, [fn])

    for rcx_val, bonus in [(0, 100), (1, 200), (2, 300), (3, 400), (6, 300), (7, 400)]:
        regs_in = {x86.UC_X86_REG_RCX: rcx_val, x86.UC_X86_REG_RDX: 1000}
        orig_out, _ = emulate_pe64_call(orig_exe, 0x140001000, regs_in)
        patch_out, _ = emulate_pe64_call(patched_exe, 0x140001000, regs_in)
        assert orig_out[x86.UC_X86_REG_RAX] == 1000 + bonus
        assert patch_out[x86.UC_X86_REG_RAX] == 1000 + bonus


def test_smt_branch_cmp_pass_and_method_e2e() -> None:
    ir_txt = """
define i32 @obf_lt(i32 %a, i32 %b) {
entry:
  %diff = sub i32 %a, %b
  %ab = xor i32 %a, %b
  %da = xor i32 %diff, %a
  %ov = and i32 %ab, %da
  %sfo = xor i32 %diff, %ov
  %cond = icmp slt i32 %sfo, 0
  br i1 %cond, label %lt, label %ge
lt:
  ret i32 1
ge:
  ret i32 0
}
"""
    ir_orig = karyo.module_from_ir(ir_txt, arch="x86_64")
    ir_method = karyo.module_from_ir(ir_txt, arch="x86_64")
    assert ir_method.recover_branch_comparisons(timeout_ms=1000) == 1
    assert ir_method.verify()[0]
    assert "icmp slt i32 %a, %b" in ir_method.text or "icmp sgt i32 %b, %a" in ir_method.text
    proof1 = karyo.smt.verify_equiv(ir_orig, ir_method)
    assert proof1.equivalent, proof1.reason

    ir_pass = karyo.module_from_ir(ir_txt, arch="x86_64")
    ir_pass.run_passes([passes.SmtBranchCmp(timeout_ms=1000), passes.DCE])
    assert ir_pass.verify()[0]
    proof2 = karyo.smt.verify_equiv(ir_orig, ir_pass)
    assert proof2.equivalent, proof2.reason
