"""Synthetic, watermark-free regression tests covering VMProtect 3.12-style devirtualization patterns.

Zero external binaries and zero extracted binary bytes — all x86-64 snippets, lookup tables,
and LLVM IR fixtures are constructed synthetically from scratch.

Covers:
1. Branchless 2-valued bytecode/table dispatch (`ForkPolicy(fork_two_val_loads=True)`) combined
   with multi-block nibble LUT arithmetic, pre-GVN LUT folding (`fold_luts_before_gvn=True`),
   `passes.DEOBF_LUT_PIPELINE`, Bitwuzla SMT equivalence, and Unicorn differential verification.
2. Two-stage chained permuted 4-bit nibble LUTs feeding a multi-operand `add i64` leaf
   (exercising `CutMode::ThroughUnfoldedLoads`) plus deep (>6-PHI) EFLAGS `KnownBits` /
   non-poison `freeze` propagation and parallel concrete-prefiltered SMT passes.
3. Linear-chain coalescing (`max_refine_blocks`), `CallEffect.clobber_constant_memory`
   (`karyo.preserves_const_overlay` on non-SMC calls vs fail-closed SMC `VirtualProtect`),
   and `ConcolicIndirectSpec(recover_regs=True)` recovering a constant rolling-key GPR
   across `resume()`.
"""

from __future__ import annotations

import struct
from pathlib import Path

import karyo
from karyo import passes, smt


class _X64Asm:
    """Tiny deterministic x86-64 encoder for synthetic regression tests."""

    def __init__(self, base_va: int) -> None:
        self.base_va = base_va
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self._rel32_fixups: list[tuple[int, str]] = []

    def label(self, name: str) -> int:
        va = self.base_va + len(self.buf)
        self.labels[name] = va
        return va

    def emit(self, raw: bytes) -> None:
        self.buf.extend(raw)

    def jmp_label(self, name: str) -> None:
        self.buf.append(0xE9)
        self._rel32_fixups.append((len(self.buf), name))
        self.buf.extend(b"\x00\x00\x00\x00")

    def call_va(self, target_va: int) -> None:
        self.buf.append(0xE8)
        next_va = self.base_va + len(self.buf) + 4
        self.buf.extend(struct.pack("<i", target_va - next_va))

    def movabs(self, reg: str, imm64: int) -> None:
        opc = {
            "rax": b"\x48\xB8",
            "rcx": b"\x48\xB9",
            "rdx": b"\x48\xBA",
            "rbx": b"\x48\xBB",
            "rsi": b"\x48\xBE",
            "rdi": b"\x48\xBF",
            "r8": b"\x49\xB8",
            "r9": b"\x49\xB9",
            "r10": b"\x49\xBA",
            "r11": b"\x49\xBB",
            "r12": b"\x49\xBC",
            "r13": b"\x49\xBD",
        }[reg]
        self.buf.extend(opc + struct.pack("<Q", imm64 & 0xFFFFFFFFFFFFFFFF))

    def finish(self) -> bytes:
        for pos, name in self._rel32_fixups:
            target_va = self.labels[name]
            next_va = self.base_va + pos + 4
            struct.pack_into("<i", self.buf, pos, target_va - next_va)
        return bytes(self.buf)


def test_branchless_two_val_dispatch_and_lut_compound_devirt(tmp_path: Path) -> None:
    """Synthetic two-stage branchless 2-valued bytecode dispatch + nibble LUT handlers."""
    entry_va = 0x140001000
    tbl_xor_va = 0x140300000
    tbl_add_va = 0x140301000
    bc_stage1_va = 0x140302000  # 2 x uint64 handler VAs
    bc_stage2_va = 0x140302010  # 2 x uint64 handler VAs
    scratch_va = 0x140303000  # mutable globals

    xor_tbl = bytes(((a ^ b) & 0xF) for a in range(16) for b in range(16))
    add_tbl = bytes(((a + b) & 0xF) for a in range(16) for b in range(16))

    a = _X64Asm(entry_va)

    # Entry: select between bc_stage1_va (rcx >= 11) and bc_stage1_va + 8 (rcx < 11)
    # via branchless cmov, then load handler VA from the 2-valued address and jump.
    a.movabs("r9", bc_stage1_va)
    a.movabs("r10", bc_stage1_va + 8)
    a.emit(b"\x48\x83\xF9\x0B")  # cmp rcx, 11
    a.emit(b"\x4D\x0F\x42\xCA")  # cmovb r9, r10
    a.emit(b"\x49\x8B\x01")  # mov rax, [r9]
    a.emit(b"\xFF\xE0")  # jmp rax

    # Handler 1A (rcx >= 11): [scratch+0] += rcx; r11 = xor_tbl[(rcx&0xf)<<4 | (rdx&0xf)] + 10
    h1a_va = a.label("h1a")
    a.movabs("r10", scratch_va)
    a.emit(b"\x49\x01\x0A")  # add [r10], rcx
    a.emit(b"\x89\xC8")  # mov eax, ecx
    a.emit(b"\x83\xE0\x0F")  # and eax, 0xf
    a.emit(b"\xC1\xE0\x04")  # shl eax, 4
    a.emit(b"\x41\x89\xD3")  # mov r11d, edx
    a.emit(b"\x41\x83\xE3\x0F")  # and r11d, 0xf
    a.emit(b"\x44\x09\xD8")  # or eax, r11d
    a.movabs("r10", tbl_xor_va)
    a.emit(b"\x45\x0F\xB6\x1C\x02")  # movzx r11d, byte ptr [r10 + rax]
    a.emit(b"\x49\x83\xC3\x0A")  # add r11, 10
    a.jmp_label("stage2_dispatch")

    # Handler 1B (rcx < 11): [scratch+8] += rdx; r11 = add_tbl[(rcx&0xf)<<4 | (r8&0xf)] + 20
    h1b_va = a.label("h1b")
    a.movabs("r10", scratch_va + 8)
    a.emit(b"\x49\x01\x12")  # add [r10], rdx
    a.emit(b"\x89\xC8")  # mov eax, ecx
    a.emit(b"\x83\xE0\x0F")  # and eax, 0xf
    a.emit(b"\xC1\xE0\x04")  # shl eax, 4
    a.emit(b"\x45\x89\xC3")  # mov r11d, r8d
    a.emit(b"\x41\x83\xE3\x0F")  # and r11d, 0xf
    a.emit(b"\x44\x09\xD8")  # or eax, r11d
    a.movabs("r10", tbl_add_va)
    a.emit(b"\x45\x0F\xB6\x1C\x02")  # movzx r11d, byte ptr [r10 + rax]
    a.emit(b"\x49\x83\xC3\x14")  # add r11, 20

    # Stage 2 branchless 2-valued dispatch on rdx < r8
    a.label("stage2_dispatch")
    a.movabs("r9", bc_stage2_va)
    a.movabs("r10", bc_stage2_va + 8)
    a.emit(b"\x4C\x39\xC2")  # cmp rdx, r8
    a.emit(b"\x4D\x0F\x42\xCA")  # cmovb r9, r10
    a.emit(b"\x49\x8B\x01")  # mov rax, [r9]
    a.emit(b"\xFF\xE0")  # jmp rax

    # Handler 2A (rdx >= r8): return r11 + 100
    h2a_va = a.label("h2a")
    a.emit(b"\x4D\x8D\x43\x64")  # lea r8, [r11 + 100]
    a.emit(b"\x4C\x89\xC0")  # mov rax, r8
    a.emit(b"\xC3")  # ret

    # Handler 2B (rdx < r8): [scratch+16] += r8; return r11 + 200
    h2b_va = a.label("h2b")
    a.movabs("r10", scratch_va + 16)
    a.emit(b"\x4D\x01\x02")  # add [r10], r8
    a.emit(b"\x49\x8D\x83\xC8\x00\x00\x00")  # lea rax, [r11 + 200]
    a.emit(b"\xC3")  # ret

    code = a.finish()

    proj = karyo.from_raw_code("x86_64", 0x140000000, entry_va, code, tmp_path / "vmp312_dispatch_ws")
    ov = proj.overlay.clone()
    ov.add_const(tbl_xor_va, xor_tbl, label="lut_xor4")
    ov.add_const(tbl_add_va, add_tbl, label="lut_add4")
    ov.add_const(bc_stage1_va, struct.pack("<QQ", h1a_va, h1b_va), label="bc_stage1")
    ov.add_const(bc_stage2_va, struct.pack("<QQ", h2a_va, h2b_va), label="bc_stage2")
    ov.add_mutable(scratch_va, bytes(32), label="scratch")

    fn = proj.func(entry_va)
    cfg_regs = karyo.ConcolicConfig(
        entry_va=entry_va,
        num_args=3,
        fork_policy=karyo.ForkPolicy(fork_two_val_loads=True),
        post_opt=karyo.ConcolicPostOptSpec(level="regs_only"),
    )
    cfg_pre_gvn = karyo.ConcolicConfig(
        entry_va=entry_va,
        num_args=3,
        fork_policy=karyo.ForkPolicy(fork_two_val_loads=True),
        post_opt=karyo.ConcolicPostOptSpec(level="full", fold_luts_before_gvn=True),
    )

    res_orig = fn.explore_concolic(config=cfg_regs, overlay=ov)
    assert len(res_orig.jump_indirect_sites) == 0

    res_opt = fn.explore_concolic(config=cfg_pre_gvn, overlay=ov)
    assert len(res_opt.jump_indirect_sites) == 0
    assert "load i8" not in res_opt.ir.text, res_opt.ir.text

    # Verify SMT equivalence against unoptimized direct-SSA oracle.
    eq_smt = smt.verify_equiv(res_orig.ir, res_opt.ir, overlay=ov)
    assert eq_smt.equivalent, eq_smt.reason

    # Verify DEOBF_LUT_PIPELINE produces equivalent zero-LUT IR from regs_only as well.
    ir_pipe = karyo.module_from_ir(res_orig.ir.text, arch="x86_64", entry_va=entry_va)
    ir_pipe.run_passes(passes.DEOBF_LUT_PIPELINE, overlay=ov)
    assert "load i8" not in ir_pipe.text, ir_pipe.text
    eq_pipe = smt.verify_equiv(res_orig.ir, ir_pipe, overlay=ov)
    assert eq_pipe.equivalent, eq_pipe.reason

    # Verify Unicorn differential equivalence across all 4 quadrant paths and boundaries.
    cases = [
        karyo.InputCase(args=[0, 0, 0]),
        karyo.InputCase(args=[10, 5, 12]),
        karyo.InputCase(args=[10, 20, 5]),
        karyo.InputCase(args=[11, 5, 12]),
        karyo.InputCase(args=[11, 20, 5]),
        karyo.InputCase(args=[0xAB, 0xCD, 0xEF]),
        karyo.InputCase(args=[0xFF, 0x01, 0x01]),
    ]
    diff = fn.verify_by_emulation(candidate=res_opt.ir, inputs=cases, overlay=ov)
    assert diff.passed, f"Unicorn mismatch: {diff.reason} / {diff.results}\n{res_opt.ir.text}"


def test_chained_permuted_nibble_luts_sum_cut_and_deep_phi_eflags() -> None:
    """Two-stage chained permuted nibble LUTs + add-leaf cut + deep (>6-PHI) EFLAGS/freeze folding."""
    # Part A: Two-stage chained permuted nibble LUTs combined with an unfolded `add i64` leaf.
    #   stage1(x, y) = ((x ^ 5) ^ (y ^ 3)) & 0xF = (x ^ y ^ 6) & 0xF
    #   stage2(s1, z) = (s1 ^ z) & 0xF
    #   result = (nibble0 | (nibble1 << 4)) + (a + c)
    base_s1 = 0x140310000
    base_s2 = 0x140311000
    tbl_s1 = bytes((((x ^ 5) ^ (y ^ 3)) & 0xF) for x in range(16) for y in range(16))
    tbl_s2 = bytes(((x ^ y) & 0xF) for x in range(16) for y in range(16))

    ov = karyo.OverlayMap()
    ov.add_const(base_s1, tbl_s1, label="perm_xor_s1")
    ov.add_const(base_s2, tbl_s2, label="xor_s2")

    lines = ["define i64 @chained_lut_sum(i64 noundef %a, i64 noundef %b, i64 noundef %c) {", "entry:"]
    for i in range(2):
        sh = i * 4
        lines.extend(
            [
                f"  %as{i} = lshr i64 %a, {sh}",
                f"  %an{i} = and i64 %as{i}, 15",
                f"  %bs{i} = lshr i64 %b, {sh}",
                f"  %bn{i} = and i64 %bs{i}, 15",
                f"  %ash{i} = shl i64 %an{i}, 4",
                f"  %idx1_{i} = or i64 %ash{i}, %bn{i}",
                f"  %va1_{i} = add i64 {base_s1}, %idx1_{i}",
                f"  %p1_{i} = inttoptr i64 %va1_{i} to ptr addrspace(1)",
                f"  %l1_{i} = load i8, ptr addrspace(1) %p1_{i}, align 1",
                f"  %z1_{i} = zext i8 %l1_{i} to i64",
                f"  %cs{i} = lshr i64 %c, {sh}",
                f"  %cn{i} = and i64 %cs{i}, 15",
                f"  %s1sh{i} = shl i64 %z1_{i}, 4",
                f"  %idx2_{i} = or i64 %s1sh{i}, %cn{i}",
                f"  %va2_{i} = add i64 {base_s2}, %idx2_{i}",
                f"  %p2_{i} = inttoptr i64 %va2_{i} to ptr addrspace(1)",
                f"  %l2_{i} = load i8, ptr addrspace(1) %p2_{i}, align 1",
                f"  %z2_{i} = zext i8 %l2_{i} to i64",
                f"  %ls{i} = shl i64 %z2_{i}, {sh}",
            ]
        )
    lines.extend(
        [
            "  %lut_byte = or i64 %ls0, %ls1",
            "  %ac = add i64 %a, %c",
            "  %res = add i64 %lut_byte, %ac",
            "  ret i64 %res",
            "}",
        ]
    )
    ir_lut = "\n".join(lines)
    orig_lut = karyo.module_from_ir(ir_lut, arch="x86_64", entry_va=0x140001000)
    opt_lut = karyo.module_from_ir(ir_lut, arch="x86_64", entry_va=0x140001000)
    opt_lut.run_passes(passes.DEOBF_LUT_PIPELINE, overlay=ov)
    assert "load i8" not in opt_lut.text, opt_lut.text
    eq_lut = smt.verify_equiv(orig_lut, opt_lut, overlay=ov)
    assert eq_lut.equivalent, eq_lut.reason

    # Part B: Deep 8-stage PHI EFLAGS diamond chain with `freeze` and an opaque dead arm
    # whose condition tests bit 7 (provably 0 across all 8 PHI merges -> dead under KnownBits/SMT).
    ir_lines = [
        "define i64 @deep_phi_eflags(i64 noundef %x, i64 noundef %y) {",
        "entry:",
        "  %f0 = select i1 false, i64 0, i64 0",
        "  br label %s0",
    ]
    for stage in range(8):
        bit_val = 0x40 if (stage % 2 == 0) else 0x01
        ir_lines.extend(
            [
                f"s{stage}:",
                f"  %fp{stage} = phi i64 [ 0, %entry ]"
                if stage == 0
                else f"  %fp{stage} = phi i64 [ %fa{stage - 1}, %t{stage - 1} ], [ %fb{stage - 1}, %e{stage - 1} ]",
                f"  %sh{stage} = lshr i64 %x, {stage}",
                f"  %c{stage} = trunc i64 %sh{stage} to i1",
                f"  br i1 %c{stage}, label %t{stage}, label %e{stage}",
                f"t{stage}:",
                f"  %fa{stage} = or i64 %fp{stage}, {bit_val}",
                f"  br label %s{stage + 1}" if stage < 7 else "  br label %merge",
                f"e{stage}:",
                f"  %fb{stage} = and i64 %fp{stage}, 65",
                f"  br label %s{stage + 1}" if stage < 7 else "  br label %merge",
            ]
        )
    ir_lines.extend(
        [
            "merge:",
            "  %flags_raw = phi i64 [ %fa7, %t7 ], [ %fb7, %e7 ]",
            "  %flags = freeze i64 %flags_raw",
            "  %bit7 = and i64 %flags, 128",
            "  %opaque_dead = icmp ne i64 %bit7, 0",
            "  br i1 %opaque_dead, label %dead_arm, label %live_arm",
            "dead_arm:",
            "  %bad = add i64 %y, 9999",
            "  ret i64 %bad",
            "live_arm:",
            "  %zf_bit = and i64 %flags, 64",
            "  %zf_set = icmp ne i64 %zf_bit, 0",
            "  %out = select i1 %zf_set, i64 %x, i64 %y",
            "  ret i64 %out",
            "}",
        ]
    )
    ir_flags = "\n".join(ir_lines)
    orig_flags = karyo.module_from_ir(ir_flags, arch="x86_64", entry_va=0x140001000)
    opt_flags = karyo.module_from_ir(ir_flags, arch="x86_64", entry_va=0x140001000)
    opt_flags.run_passes([passes.FoldLuts(), passes.SmtOpaquePred(), passes.SimplifyCFG, passes.InstCombine])
    assert "9999" not in opt_flags.text, opt_flags.text
    eq_flags = smt.verify_equiv(orig_flags, opt_flags)
    assert eq_flags.equivalent, eq_flags.reason


def test_const_overlay_across_non_smc_call_vs_smc_and_recover_regs(tmp_path: Path) -> None:
    """Tests `clobber_constant_memory`, `max_refine_blocks`, and `recover_regs` across `resume()`."""
    entry_va = 0x140001000
    ext_va = 0x140005000
    const_target_slot = 0x140300000
    const_keyed_slot = 0x140300100
    rolling_key = 0x13572468

    # Part A: External call followed by a Constant-overlay LUT load (indexed by callee-saved r12 & 0xf).
    #   r12 = rcx & 0xf; call ext_va; mov r11, rax; mov r10, const_target_slot;
    #   movzx eax, byte ptr [r10 + r12]; add rax, r11; ret
    # Because `(r12 & 0xf)` is genuinely symbolic, EvalWalk emits a real `load i8` after the call.
    # Under a non-SMC call (`clobber_constant_memory=False`), the call carries
    # `"karyo.preserves_const_overlay"` so `fold_luts` folds the post-call Constant LUT completely.
    # Under an SMC call (`VirtualProtect` / `clobber_constant_memory=True`), the attribute is
    # omitted and `fold_luts` refuses to fold the post-call load (fail closed).
    lut16 = bytes(((i ^ 5) & 0xF) for i in range(16))
    a1 = _X64Asm(entry_va)
    a1.emit(b"\x49\x89\xCC")  # mov r12, rcx
    a1.emit(b"\x49\x83\xE4\x0F")  # and r12, 0xf
    a1.call_va(ext_va)
    a1.emit(b"\x49\x89\xC3")  # mov r11, rax
    a1.movabs("r10", const_target_slot)
    a1.emit(b"\x43\x0F\xB6\x04\x22")  # movzx eax, byte ptr [r10 + r12]
    a1.emit(b"\x4C\x01\xD8")  # add rax, r11
    a1.emit(b"\xC3")  # ret
    code1 = a1.finish()

    proj1 = karyo.from_raw_code("x86_64", 0x140000000, entry_va, code1, tmp_path / "const_call_ws")
    ov1 = proj1.overlay.clone()
    ov1.add_const(const_target_slot, lut16, label="const_lut16")

    # A1: Non-SMC external call (`clobber_constant_memory=False`, default) -> folds post-call LUT.
    cfg_non_smc = karyo.ConcolicConfig(
        entry_va=entry_va,
        num_args=1,
        call_boundary=karyo.CallBoundarySpec(
            external_ranges=[(ext_va, ext_va + 0x10)],
            callee_effects={ext_va: karyo.CallEffect("ext_helper", 1, clobber_constant_memory=False)},
        ),
        indirect=karyo.ConcolicIndirectSpec(max_refine_blocks=4096),
        post_opt=karyo.ConcolicPostOptSpec(level="full", fold_luts_before_gvn=True),
    )
    res_non_smc = proj1.func(entry_va).explore_concolic(config=cfg_non_smc, overlay=ov1)
    assert "karyo.preserves_const_overlay" in res_non_smc.ir.text, res_non_smc.ir.text
    assert "load i8" not in res_non_smc.ir.text, res_non_smc.ir.text
    assert "xor" in res_non_smc.ir.text, res_non_smc.ir.text

    # A2: SMC call (`VirtualProtect` / `clobber_constant_memory=True`) -> fails closed (no fold).
    cfg_smc = karyo.ConcolicConfig(
        entry_va=entry_va,
        num_args=1,
        call_boundary=karyo.CallBoundarySpec(
            external_ranges=[(ext_va, ext_va + 0x10)],
            callee_effects={ext_va: karyo.CallEffect("VirtualProtect", 4, clobber_constant_memory=True)},
        ),
        post_opt=karyo.ConcolicPostOptSpec(level="full", fold_luts_before_gvn=True),
    )
    res_smc = proj1.func(entry_va).explore_concolic(config=cfg_smc, overlay=ov1)
    assert "karyo.preserves_const_overlay" not in res_smc.ir.text, res_smc.ir.text
    assert "load i8" in res_smc.ir.text, res_smc.ir.text
    assert res_smc.ir.fold_luts(overlay=ov1) == 0, res_smc.ir.text

    # Part B: Deferred transfer + path-sensitive constant rolling-key GPR (volatile `r9`):
    #   if (rcx == 5): r9 = rcx + (rolling_key - 5)   (== rolling_key on the dominated true arm)
    #   else:          r9 = rolling_key
    # Path-insensitive `ValueFacts` in EvalWalk cannot prove `MergePhi(rcx + (rolling_key - 5),
    # rolling_key)` constant, so `r9` stays symbolic across the deferred transfer (`stage2`).
    # Under `recover_regs=True`, `probe_site_state_from_func` runs LLVM GVN/InstCombine on the
    # cloned IR, propagates `rcx == 5` into `arm1`, collapses the merge PHI to `rolling_key`,
    # recovers `r9 == rolling_key` from `"karyo.regs"` into the resumed EvalState, and lets
    # resumed EvalWalk resolve `stage3_va` immediately with `max_rounds=0`.
    a2 = _X64Asm(entry_va)
    a2.emit(b"\x48\x83\xF9\x05")  # cmp rcx, 5
    a2.emit(b"\x75\x00")  # jne arm2 (patched below)
    arm1_start = len(a2.buf)
    a2.movabs("r9", rolling_key - 5)
    a2.emit(b"\x49\x01\xC9")  # add r9, rcx
    a2.jmp_label("merge_pre_stage2")
    a2.buf[arm1_start - 1] = len(a2.buf) - arm1_start

    a2.label("arm2")
    a2.movabs("r9", rolling_key)
    a2.jmp_label("merge_pre_stage2")

    a2.label("merge_pre_stage2")
    a2.emit(b"\x90")  # nop
    a2.jmp_label("stage2")

    stage2_va = a2.label("stage2")
    a2.movabs("r10", rolling_key)
    a2.emit(b"\x4D\x31\xCA")  # xor r10, r9  (== 0 once r9 is recovered)
    a2.movabs("r11", const_keyed_slot)
    a2.emit(b"\x4D\x01\xD3")  # add r11, r10
    a2.emit(b"\x49\x8B\x03")  # mov rax, [r11]
    a2.emit(b"\xFF\xE0")  # jmp rax

    stage3_va = a2.label("stage3")
    a2.emit(b"\x48\x8D\x44\x11\x21")  # lea rax, [rcx + rdx + 33]
    a2.emit(b"\x4C\x01\xC0")  # add rax, r8
    a2.emit(b"\xC3")  # ret
    code2 = a2.finish()

    proj2 = karyo.from_raw_code("x86_64", 0x140000000, entry_va, code2, tmp_path / "recover_regs_ws")
    ov2 = proj2.overlay.clone()
    ov2.add_const(const_keyed_slot, struct.pack("<Q", stage3_va), label="keyed_stage3")

    fn2 = proj2.func(entry_va)
    cfg_pause = karyo.ConcolicConfig(
        entry_va=entry_va,
        num_args=3,
        call_boundary=karyo.CallBoundarySpec(defer_vas=[stage2_va]),
        indirect=karyo.ConcolicIndirectSpec(recover_regs=False, max_rounds=0),
        post_opt=karyo.ConcolicPostOptSpec(level="full"),
    )
    paused = fn2.explore_concolic(config=cfg_pause, overlay=ov2)
    assert len(paused.jump_indirect_sites) == 1
    sid = paused.jump_indirect_sites[0].site_id

    # Verify Python default contracts for new concolic primitives.
    default_ind = karyo.ConcolicIndirectSpec()
    assert default_ind.max_refine_blocks == 16384
    assert default_ind.recover_regs is False
    assert karyo.CallEffect("ext_helper", 1).clobber_constant_memory is False

    # Resuming with `recover_regs=False` and `max_rounds=0` leaves `r9` as MergePhi -> `jmp rax` stays open.
    cfg_no_rec = karyo.ConcolicConfig(
        entry_va=entry_va,
        num_args=3,
        indirect=karyo.ConcolicIndirectSpec(recover_regs=False, max_rounds=0),
        post_opt=karyo.ConcolicPostOptSpec(level="full"),
    )
    res_no_rec = paused.resume(site_targets={sid: [stage2_va]}, config=cfg_no_rec, overlay=ov2)
    assert len(res_no_rec.jump_indirect_sites) == 1, res_no_rec.ir.text

    # Resuming with `recover_regs=True` and `max_rounds=0` recovers `r9 == rolling_key` into
    # the resumed EvalState -> EvalWalk resolves `stage3_va` immediately with zero extra rounds!
    paused2 = fn2.explore_concolic(config=cfg_pause, overlay=ov2)
    sid2 = paused2.jump_indirect_sites[0].site_id
    cfg_rec = karyo.ConcolicConfig(
        entry_va=entry_va,
        num_args=3,
        indirect=karyo.ConcolicIndirectSpec(recover_regs=True, max_refine_blocks=4096, max_rounds=0),
        post_opt=karyo.ConcolicPostOptSpec(level="full"),
    )
    res_rec = paused2.resume(site_targets={sid2: [stage2_va]}, config=cfg_rec, overlay=ov2)
    assert len(res_rec.jump_indirect_sites) == 0, res_rec.ir.text

    diff2 = fn2.verify_by_emulation(
        candidate=res_rec.ir,
        inputs=[
            karyo.InputCase(args=[5, 10, 20]),
            karyo.InputCase(args=[0, 10, 20]),
            karyo.InputCase(args=[0x42, 0x1234, 0x5678]),
        ],
        overlay=ov2,
    )
    assert diff2.passed, f"Unicorn mismatch on recovered regs: {diff2.reason} / {diff2.results}\n{res_rec.ir.text}"
