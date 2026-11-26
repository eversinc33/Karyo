"""Phase 3 E2E tests: Z3 equivalence proof gate in Experiments, OpaquePredicatePass,
interleaved indirect-jump CFG recovery, PE patching of recovered switch tables, and CLI."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import unicorn.x86_const as x86

import karyo
from karyo import passes
from test_phase2_patching_e2e import build_pe64, emulate_pe64_call


def test_experiment_z3_proof_gate_and_cli_verify_equiv(tmp_path: Path) -> None:
    """Combines OLLVM number-theoretic opaque predicate `((rcx * (rcx + 1)) & 1) != 0`
    with linear MBA `(rcx ^ rdx) + 2*(rcx & rdx)`, proves bit-exact equivalence via Z3,
    verifies CLI `verify-equiv`, patches PE, and executes under Unicorn."""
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

    # Deobfuscate with Z3OpaquePred + MBASimplify and gate commit on Z3 equivalence proof!
    with proj.experiment("z3_deobf") as exp:
        clean_ir = fn.lift(opt_pipeline=passes.DEOBF_Z3_PIPELINE)
        assert clean_ir.metrics.block_count == 1
        assert clean_ir.metrics.insn_count == 2  # literally `add i64 %rdx, %rcx` + `ret`!
        assert "xor" not in clean_ir.text

        proof = exp.verify_equiv(fn)
        assert proof.equivalent is True
        assert proof.status == "z3_proven"
        assert proof.fuzz_passed is True
        clean_commit = exp.commit(f"Verified deobfuscation ({proof.status})")

    # Verify CLI `verify-equiv` between baseline commit and clean commit
    cli_res = subprocess.run(
        [sys.executable, "-m", "karyo", "verify-equiv", str(ws_dir), "0x140001000", base_commit, clean_commit],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_proof = json.loads(cli_res.stdout)
    assert cli_proof["equivalent"] is True
    assert cli_proof["status"] == "z3_proven"

    # Patch PE and verify Unicorn execution
    proj.patch_binary(patched_exe, [fn])
    out_regs, _ = emulate_pe64_call(
        patched_exe,
        0x140001000,
        {x86.UC_X86_REG_RCX: 0x1000000000000005, x86.UC_X86_REG_RDX: 0x200000000000000A},
    )
    assert out_regs[x86.UC_X86_REG_RAX] == 0x300000000000000F


def test_interleaved_indirect_jump_recovery_patch_and_unicorn(tmp_path: Path) -> None:
    """End-to-end test of interleaved CFG <-> LLVM <-> Z3 indirect jump table recovery,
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

    # Interleaved Z3 recovery discovers all 4 cases, lifts into SwitchInst, and optimizes!
    with proj.experiment("recover_jump_table") as exp:
        res = fn.resolve_indirect_jumps(opt_pipeline=passes.DEOBF_STANDARD_PIPELINE)
        assert len(res.cfg.blocks) == 5
        assert len(res.cfg.unresolved_indirect_blocks) == 0
        ok, err = res.ir.verify()
        assert ok, err
        assert "switch" in res.ir.text
        exp.commit("Recovered 4-way indirect jump table via Z3")

    proj.patch_binary(patched_exe, [fn])

    for rcx_val, bonus in [(0, 100), (1, 200), (2, 300), (3, 400), (6, 300), (7, 400)]:
        regs_in = {x86.UC_X86_REG_RCX: rcx_val, x86.UC_X86_REG_RDX: 1000}
        orig_out, _ = emulate_pe64_call(orig_exe, 0x140001000, regs_in)
        patch_out, _ = emulate_pe64_call(patched_exe, 0x140001000, regs_in)
        assert orig_out[x86.UC_X86_REG_RAX] == 1000 + bonus
        assert patch_out[x86.UC_X86_REG_RAX] == 1000 + bonus
