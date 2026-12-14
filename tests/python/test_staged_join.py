"""End-to-end tests for the pure-P-Code staged-join concolic engine and direct-SSA lifting."""

from __future__ import annotations

import struct
from pathlib import Path

import karyo
import karyo.smt as karyo_smt
from test_extracted_vm_regressions import _build_pe32_three_sections
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def _make_pe64_proj(
    tmp_path: Path,
    name: str,
    text: bytes,
    rdata: bytes = b"\x00" * 0x100,
    data: bytes = b"\x00" * 0x100,
) -> tuple[karyo.Project, karyo.Function]:
    pe_path = tmp_path / f"{name}.exe"
    pe_path.write_bytes(build_pe64_three_sections(text, rdata, data))
    proj = karyo.create(pe_path, tmp_path / f"{name}_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name=f"fn_{name}", size_hint=max(len(text), 1))
    return proj, fn


def test_staged_diamond_merge_single_visit_and_parity(tmp_path: Path) -> None:
    """A diamond merge evaluates the join block once in topological order with zero allocas."""
    # 0x140001000:
    #   test cl, 1        ; F6 C1 01 (3B)
    #   jz   +7           ; 74 07    (2B -> +0x0C)
    #   mov  eax, 10      ; B8 0A 00 00 00 (5B)
    #   jmp  +7           ; EB 07    (2B -> +0x13)
    # +0x0C:
    #   mov  eax, 20      ; B8 14 00 00 00 (5B)
    #   jmp  +0           ; EB 00    (2B -> +0x13, explicit terminator so both arms merge at join)
    # +0x13 (join):
    #   add  eax, edx     ; 01 D0 (2B)
    #   ret               ; C3    (1B)
    code = (
        b"\xF6\xC1\x01"
        b"\x74\x07"
        b"\xB8\x0A\x00\x00\x00"
        b"\xEB\x07"
        b"\xB8\x14\x00\x00\x00"
        b"\xEB\x00"
        b"\x01\xD0\xC3"
    )
    text = code + b"\xCC" * (0x200 - len(code))
    proj, fn = _make_pe64_proj(tmp_path, "diamond_single", text)

    res_raw = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    assert res_raw.ir.verify() == (True, "")
    assert res_raw.unresolved_sites == ()
    assert res_raw.vm_exits == 1
    assert res_raw.unique_nodes == 4
    assert res_raw.nodes_emitted == 4
    assert res_raw.revisit_cap_hits == 0
    assert res_raw.ir.metrics.alloca_count == 0

    res_opt = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=2))
    assert res_opt.ir.verify() == (True, "")
    proof = karyo_smt.verify_equiv(res_raw.ir, res_opt.ir, fuzz_rounds=8)
    assert proof.equivalent, proof.reason

    diff = fn.verify_by_emulation(
        res_opt.ir,
        inputs=[
            karyo.InputCase(args=[0, 5]),
            karyo.InputCase(args=[1, 5]),
            karyo.InputCase(args=[2, 100]),
            karyo.InputCase(args=[7, 0xFFFF]),
        ],
    )
    assert diff.passed, diff.results


def test_staged_sequential_diamonds_linear_scaling(tmp_path: Path) -> None:
    """8 sequential diamonds scale linearly (O(N)) without 2^N path explosion."""
    # xor eax, eax
    # repeat 8 times for k = 0..7:
    #   test ecx, (1 << k)  ; F7 C1 <imm32> (6B)
    #   jz +5               ; 74 05         (2B)
    #   add eax, (k + 1)*7  ; 05 <imm32>    (5B)
    # ret
    code = bytearray(b"\x31\xC0")
    for k in range(8):
        code += b"\xF7\xC1" + struct.pack("<I", 1 << k)
        code += b"\x74\x07"
        code += b"\x05" + struct.pack("<I", (k + 1) * 7)
        code += b"\xEB\x00"
    code += b"\xC3"
    text = bytes(code) + b"\xCC" * (0x200 - len(code))
    proj, fn = _make_pe64_proj(tmp_path, "seq_diamonds", text)

    res = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=1))
    assert res.ir.verify() == (True, "")
    assert res.unresolved_sites == ()
    assert res.vm_exits == 1
    assert res.revisit_cap_hits == 0
    assert res.unique_nodes <= 25
    assert res.nodes_emitted <= 25

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[v]) for v in (0x00, 0x01, 0x05, 0x55, 0xAA, 0xFF)],
    )
    assert diff.passed, diff.results


def test_staged_correlated_diamond_indirect_jump(tmp_path: Path) -> None:
    """WayPhi preserves correlation between two registers merged at a diamond before an indirect jump."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   test cl, 1              ; F6 C1 01 (3B)
    #   jz   arm_false          ; 74 0D    (2B -> +0x12)
    #   mov  eax, 0             ; B8 00 00 00 00 (5B)
    #   mov  r8d, 0x11          ; 41 B8 11 00 00 00 (6B)
    #   jmp  join               ; EB 0D    (2B -> +0x1F)
    # +0x12 (arm_false):
    #   mov  eax, 1             ; B8 01 00 00 00 (5B)
    #   mov  r8d, 0x22          ; 41 B8 22 00 00 00 (6B)
    #   jmp  join               ; EB 00    (2B -> +0x1F)
    # +0x1F (join):
    #   movabs rdx, 0x140002000 ; 48 BA <imm64> (10B)
    #   jmp qword ptr [rdx + rax*8] ; FF 24 C2 (3B)
    entry = (
        b"\xF6\xC1\x01"
        b"\x74\x0D"
        b"\xB8\x00\x00\x00\x00"
        b"\x41\xB8\x11\x00\x00\x00"
        b"\xEB\x0D"
        b"\xB8\x01\x00\x00\x00"
        b"\x41\xB8\x22\x00\x00\x00"
        b"\xEB\x00"
        + b"\x48\xBA"
        + struct.pack("<Q", 0x140002000)
        + b"\xFF\x24\xC2"
    )
    text[0 : len(entry)] = entry
    # Target 0 (0x140001100): lea eax, [r8 + 0x100]; ret
    text[0x100:0x108] = b"\x41\x8D\x80\x00\x01\x00\x00\xC3"
    # Target 1 (0x140001120): lea eax, [r8 + 0x200]; ret
    text[0x120:0x128] = b"\x41\x8D\x80\x00\x02\x00\x00\xC3"

    rdata = bytearray(0x100)
    struct.pack_into("<QQ", rdata, 0, 0x140001100, 0x140001120)

    proj, fn = _make_pe64_proj(tmp_path, "corr_diamond", bytes(text), bytes(rdata))
    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=True, use_smt=False),
        )
    )
    assert res.ir.verify() == (True, "")
    assert res.unresolved_sites == ()
    assert res.vm_exits == 2

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[0]), karyo.InputCase(args=[1]), karyo.InputCase(args=[3])],
    )
    assert diff.passed, diff.results
    # Verify arm 0 returned 0x111 (0x11 + 0x100) and arm 1 returned 0x222 (0x22 + 0x200).
    assert [r.actual_ret for r in diff.results] == [0x222, 0x111, 0x111]


def test_staged_loop_header_convergence_and_smt_equiv(tmp_path: Path) -> None:
    """A symbolic counted loop converges cleanly with loop-carried SSA PHIs and proves SMT-equivalent."""
    # 0x140001000:
    #   and ecx, 7       ; 83 E1 07 (3B)
    #   xor eax, eax     ; 31 C0    (2B)
    #   xor edx, edx     ; 31 D2    (2B)
    # +0x07 (header):
    #   cmp edx, ecx     ; 39 CA    (2B)
    #   jge +6           ; 7D 06    (2B -> +0x11)
    #   add eax, edx     ; 01 D0    (2B)
    #   inc edx          ; FF C2    (2B)
    #   jmp -10          ; EB F6    (2B -> +0x07)
    # +0x11 (exit):
    #   ret              ; C3       (1B)
    code = (
        b"\x83\xE1\x07"
        b"\x31\xC0"
        b"\x31\xD2"
        b"\x39\xCA"
        b"\x7D\x06"
        b"\x01\xD0"
        b"\xFF\xC2"
        b"\xEB\xF6"
        b"\xC3"
    )
    text = code + b"\xCC" * (0x200 - len(code))
    proj, fn = _make_pe64_proj(tmp_path, "loop_conv", text)

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            post_opt=karyo.ConcolicPostOptSpec(
                pipeline="cleanup_split_phis,function(sroa,early-cse,instcombine,simplifycfg,adce)"
            ),
        )
    )
    assert res.ir.verify() == (True, "")
    assert res.unresolved_sites == ()
    assert res.vm_exits == 1
    assert res.revisit_cap_hits == 0

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[i]) for i in range(10)],
    )
    assert diff.passed, diff.results
    assert [r.actual_ret for r in diff.results[:8]] == [i * (i - 1) // 2 for i in range(8)]


def test_staged_concrete_loop_unrolls_without_widening(tmp_path: Path) -> None:
    """A fully concrete bounded loop unrolls to a constant return with zero merge widens."""
    # 0x140001000:
    #   xor eax, eax     ; 31 C0       (2B)
    #   mov ecx, 5       ; B9 05 00 00 00 (5B)
    # +0x07 (loop):
    #   add eax, ecx     ; 01 C8       (2B)
    #   dec ecx          ; FF C9       (2B)
    #   jnz -6           ; 75 FA       (2B -> +0x07)
    #   ret              ; C3          (1B)
    code = b"\x31\xC0\xB9\x05\x00\x00\x00\x01\xC8\xFF\xC9\x75\xFA\xC3"
    text = code + b"\xCC" * (0x200 - len(code))
    proj, _ = _make_pe64_proj(tmp_path, "concrete_unroll", text)

    res = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=0))
    assert res.ir.verify() == (True, "")
    assert res.unresolved_sites == ()
    assert res.vm_exits == 1
    assert res.merge_widens == 0
    assert "ret i64 15" in res.ir.text


def test_staged_rdata_jump_table_finite_domain_no_smt(tmp_path: Path) -> None:
    """A 4-entry .rdata jump table resolves via ValueFacts without invoking SMT."""
    text = bytearray(b"\xCC" * 0x300)
    # and ecx, 3; movabs rax, 0x140002000; jmp [rax + rcx*8]
    entry = b"\x83\xE1\x03\x48\xB8" + struct.pack("<Q", 0x140002000) + b"\xFF\x24\xC8"
    text[0 : len(entry)] = entry
    for idx, val in enumerate((101, 202, 303, 404)):
        off = 0x100 + idx * 0x10
        text[off : off + 6] = b"\xB8" + struct.pack("<I", val) + b"\xC3"
    rdata = bytearray(0x100)
    struct.pack_into("<QQQQ", rdata, 0, 0x140001100, 0x140001110, 0x140001120, 0x140001130)

    proj, fn = _make_pe64_proj(tmp_path, "rdata_jtbl", bytes(text), bytes(rdata))
    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=True, use_smt=False),
        )
    )
    assert res.ir.verify() == (True, "")
    assert res.unresolved_sites == ()
    assert res.vm_exits == 4
    assert len(res.resolved_indirect.get(0x14000100D, [])) == 4

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[i]) for i in range(8)],
    )
    assert diff.passed, diff.results


def test_staged_multi_arm_switch_joins_at_epilogue(tmp_path: Path) -> None:
    """All 4 switch arms writing registers and stack slots merge once at a shared epilogue."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x28            ; 48 83 EC 28
    #   and ecx, 3               ; 83 E1 03
    #   movabs rax, 0x140002000  ; 48 B8 <imm64>
    #   jmp [rax + rcx*8]        ; FF 24 C8
    entry = b"\x48\x83\xEC\x28\x83\xE1\x03\x48\xB8" + struct.pack("<Q", 0x140002000) + b"\xFF\x24\xC8"
    text[0 : len(entry)] = entry
    epilogue_va = 0x140001180
    for idx, (reg_v, stk_v) in enumerate(((1, 10), (2, 20), (3, 30), (4, 40))):
        off = 0x100 + idx * 0x20
        # mov eax, reg_v; mov dword ptr [rsp+0x10], stk_v; jmp epilogue
        arm = bytearray()
        arm += b"\xB8" + struct.pack("<I", reg_v)
        arm += b"\xC7\x44\x24\x10" + struct.pack("<I", stk_v)
        rel = epilogue_va - (0x140001000 + off + len(arm) + 5)
        arm += b"\xE9" + struct.pack("<i", rel)
        text[off : off + len(arm)] = arm
    # Epilogue @ 0x140001180: add eax, [rsp+0x10]; add rsp, 0x28; ret
    text[0x180:0x189] = b"\x03\x44\x24\x10\x48\x83\xC4\x28\xC3"

    rdata = bytearray(0x100)
    struct.pack_into("<QQQQ", rdata, 0, 0x140001100, 0x140001120, 0x140001140, 0x140001160)
    proj, fn = _make_pe64_proj(tmp_path, "multi_arm_join", bytes(text), bytes(rdata))

    res = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=1))
    assert res.ir.verify() == (True, "")
    assert res.unresolved_sites == ()
    assert res.vm_exits == 1
    assert res.revisit_cap_hits == 0

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[i]) for i in range(4)],
    )
    assert diff.passed, diff.results
    assert [r.actual_ret for r in diff.results] == [11, 22, 33, 44]


def test_staged_stack_spill_reload_across_diamond_join(tmp_path: Path) -> None:
    """Adjacent 32-bit stack spills across a diamond join stay cleanly scalarized with zero allocas."""
    # 0x140001000:
    #   sub rsp, 0x28                  ; 48 83 EC 28 (4B)
    #   test cl, 1                     ; F6 C1 01    (3B)
    #   jz +18                         ; 74 12       (2B -> +0x1B)
    #   mov dword ptr [rsp+0x10], ecx  ; 89 4C 24 10 (4B)
    #   mov dword ptr [rsp+0x14], edx  ; 89 54 24 14 (4B)
    #   jmp +10                        ; EB 0A       (2B -> +0x1D? Let's compute exact rel)
    arm_t = b"\x89\x4C\x24\x10\x89\x54\x24\x14"  # 8B
    arm_f = b"\x89\x54\x24\x10\x89\x4C\x24\x14"  # 8B (swapped)
    # arm_t followed by jmp +8 (EB 08) -> total 10B skipped by jz
    code = (
        b"\x48\x83\xEC\x28"
        b"\xF6\xC1\x01"
        + bytes([0x74, len(arm_t) + 2])
        + arm_t
        + bytes([0xEB, len(arm_f)])
        + arm_f
        # join: mov eax, [rsp+0x10]; mov r8d, [rsp+0x14]; lea eax, [rax + r8*2]; add rsp, 0x28; ret
        + b"\x8B\x44\x24\x10"
        + b"\x44\x8B\x44\x24\x14"
        + b"\x42\x8D\x04\x40"
        + b"\x48\x83\xC4\x28\xC3"
    )
    text = code + b"\xCC" * (0x200 - len(code))
    proj, fn = _make_pe64_proj(tmp_path, "stk_diamond", text)

    res_raw = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    assert res_raw.ir.verify() == (True, "")
    assert res_raw.unresolved_sites == ()
    assert res_raw.ir.metrics.alloca_count == 0

    res_opt = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=2))
    assert res_opt.ir.verify() == (True, "")
    proof = karyo_smt.verify_equiv(res_raw.ir, res_opt.ir, fuzz_rounds=8)
    assert proof.equivalent, proof.reason

    diff = fn.verify_by_emulation(
        res_opt.ir,
        inputs=[
            karyo.InputCase(args=[10, 3]),
            karyo.InputCase(args=[11, 3]),
            karyo.InputCase(args=[0, 99]),
            karyo.InputCase(args=[1, 99]),
        ],
    )
    assert diff.passed, diff.results
    assert [r.actual_ret for r in diff.results] == [23, 17, 99, 199]


def test_staged_known_bits_demorgan_mba_two_val_load(tmp_path: Path) -> None:
    """ValueFacts KnownBits resolves De Morgan NAND-masked `~(x | ~8)` 2-way stack pointer loads."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x28
    #   movabs rax, 0x140001100; mov [rsp+0x10], rax
    #   movabs rax, 0x140001120; mov [rsp+0x18], rax
    #   ; compute offset = ~((rcx << 3) | -9) == (~(rcx << 3)) & 8  in {0, 8}
    #   mov rax, rcx
    #   shl rax, 3
    #   or  rax, -9        ; 48 83 C8 F7
    #   not rax            ; 48 F7 D0
    #   lea rdx, [rsp+0x10]
    #   mov rax, [rdx + rax]
    #   add rsp, 0x28
    #   jmp rax
    entry = (
        b"\x48\x83\xEC\x28"
        + b"\x48\xB8"
        + struct.pack("<Q", 0x140001100)
        + b"\x48\x89\x44\x24\x10"
        + b"\x48\xB8"
        + struct.pack("<Q", 0x140001120)
        + b"\x48\x89\x44\x24\x18"
        + b"\x48\x89\xC8"
        + b"\x48\xC1\xE0\x03"
        + b"\x48\x83\xC8\xF7"
        + b"\x48\xF7\xD0"
        + b"\x48\x8D\x54\x24\x10"
        + b"\x48\x8B\x04\x02"
        + b"\x48\x83\xC4\x28"
        + b"\xFF\xE0"
    )
    text[0 : len(entry)] = entry
    text[0x100:0x106] = b"\xB8\x77\x00\x00\x00\xC3"  # mov eax, 0x77; ret
    text[0x120:0x126] = b"\xB8\x88\x00\x00\x00\xC3"  # mov eax, 0x88; ret

    proj, fn = _make_pe64_proj(tmp_path, "demorgan_twoval", bytes(text))
    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            fork_policy=karyo.ForkPolicy(fork_two_val_loads=True),
        )
    )
    assert res.ir.verify() == (True, "")
    assert res.unresolved_sites == ()
    assert res.vm_exits == 2
    assert res.ir.metrics.alloca_count == 0

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[0]), karyo.InputCase(args=[1]), karyo.InputCase(args=[2]), karyo.InputCase(args=[5])],
    )
    assert diff.passed, diff.results
    assert [r.actual_ret for r in diff.results] == [0x88, 0x77, 0x88, 0x77]


def test_staged_direct_ssa_zero_allocas_on_pure_arithmetic(tmp_path: Path) -> None:
    """Raw direct-SSA IR emits zero register or stack allocas on pure spill/MBA arithmetic."""
    code = (
        b"\x48\x83\xEC\x28"
        b"\x48\x89\x4C\x24\x10"
        b"\x48\x8B\x44\x24\x10"
        b"\x48\x31\xD0"
        b"\x48\x21\xD1"
        b"\x48\x8D\x04\x48"
        b"\x48\x83\xC4\x28"
        b"\xC3"
    )
    text = code + b"\xCC" * (0x200 - len(code))
    proj, _ = _make_pe64_proj(tmp_path, "zero_allocas", text)

    res_raw = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    res_opt = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=2))
    assert res_raw.ir.verify() == (True, "")
    assert res_opt.ir.verify() == (True, "")
    assert res_raw.ir.metrics.alloca_count == 0
    assert "%karyo_regs" not in res_raw.ir.text
    proof = karyo_smt.verify_equiv(res_raw.ir, res_opt.ir, fuzz_rounds=8)
    assert proof.equivalent, proof.reason


def test_staged_max_nodes_truncation_and_resume_completes(tmp_path: Path) -> None:
    """Mid-walk max_nodes truncation seals pending nodes cleanly and resume() finishes the CFG."""
    code = bytearray(b"\x31\xC0")
    for k in range(5):
        code += b"\xF7\xC1" + struct.pack("<I", 1 << k)
        code += b"\x74\x07"
        code += b"\x05" + struct.pack("<I", k + 1)
        code += b"\xEB\x00"
    code += b"\xC3"
    text = bytes(code) + b"\xCC" * (0x200 - len(code))
    proj, fn = _make_pe64_proj(tmp_path, "trunc_resume", text)

    cfg_small = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        budgets=karyo.ConcolicBudgetSpec(max_nodes=5),
        post_opt=karyo.ConcolicPostOptSpec(level="none"),
    )
    r0 = proj.explore_concolic(cfg_small)
    assert r0.ir.verify() == (True, "")
    assert r0.max_nodes_hits >= 1
    assert any(u.kind == "max_nodes_cap" for u in r0.unresolved_sites)
    assert "karyo.intrinsic.unexplored" in r0.ir.text

    cfg_full = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        budgets=karyo.ConcolicBudgetSpec(max_nodes=200),
    )
    r1 = r0.resume(config=cfg_full)
    assert r1.ir.verify() == (True, "")
    assert r1.unresolved_sites == ()
    assert r1.vm_exits == 1
    assert "karyo.intrinsic.unexplored" not in r1.ir.text

    diff = fn.verify_by_emulation(
        r1.ir,
        inputs=[karyo.InputCase(args=[v]) for v in (0, 1, 7, 21, 31)],
    )
    assert diff.passed, diff.results


def test_staged_resume_site_targets_preserves_prefix_and_closes(tmp_path: Path) -> None:
    """ConcolicSession.resume(site_targets=...) expands open sites directly on the live walk graph."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000: and ecx, 1; movabs rax, 0x140002000; jmp [rax + rcx*8]
    entry = b"\x83\xE1\x01\x48\xB8" + struct.pack("<Q", 0x140002000) + b"\xFF\x24\xC8"
    text[0 : len(entry)] = entry
    # 0x140001100: mov eax, 0x33; jmp 0x140001180
    text[0x100:0x10A] = b"\xB8\x33\x00\x00\x00\xE9" + struct.pack("<i", 0x180 - 0x10A)
    # 0x140001120: mov eax, 0x44; jmp 0x140001180
    text[0x120:0x12A] = b"\xB8\x44\x00\x00\x00\xE9" + struct.pack("<i", 0x180 - 0x12A)
    # 0x140001180: add eax, edx; ret
    text[0x180:0x183] = b"\x01\xD0\xC3"

    rdata = bytearray(0x100)
    struct.pack_into("<QQ", rdata, 0, 0x140001100, 0x140001120)
    proj, fn = _make_pe64_proj(tmp_path, "resume_targets", bytes(text), bytes(rdata))

    r0 = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=False, use_smt=False),
        )
    )
    assert len(r0.jump_indirect_sites) == 1
    sid = r0.jump_indirect_sites[0].site_id

    r1 = r0.resume(site_targets={sid: [0x140001100, 0x140001120]})
    assert r1.ir.verify() == (True, "")
    assert r1.jump_indirect_sites == ()
    assert r1.unresolved_sites == ()
    assert r1.vm_exits >= 1

    diff = fn.verify_by_emulation(
        r1.ir,
        inputs=[karyo.InputCase(args=[0, 10]), karyo.InputCase(args=[1, 10])],
    )
    assert diff.passed, diff.results
    assert [r.actual_ret for r in diff.results] == [0x3D, 0x4E]


def test_staged_resume_prune_dead_sites_peels_unreachable_arm(tmp_path: Path) -> None:
    """ConcolicSession.resume(prune_dead_sites=...) removes a dead open indirect arm cleanly."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   test cl, 1   ; F6 C1 01 (3B)
    #   jz   +2      ; 74 02    (2B -> +7)
    #   jmp  rdx     ; FF E2    (2B -> open indirect site)
    # +7:
    #   mov  eax, 99 ; B8 63 00 00 00 (5B)
    #   ret          ; C3 (1B)
    code = b"\xF6\xC1\x01\x74\x02\xFF\xE2\xB8\x63\x00\x00\x00\xC3"
    text[0 : len(code)] = code
    proj, _ = _make_pe64_proj(tmp_path, "prune_dead", bytes(text))

    r0 = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=2))
    assert len(r0.jump_indirect_sites) == 1
    sid = r0.jump_indirect_sites[0].site_id

    r1 = r0.resume(prune_dead_sites=[sid])
    assert r1.ir.verify() == (True, "")
    assert r1.jump_indirect_sites == ()
    assert r1.unresolved_sites == ()
    assert r1.vm_exits == 1
    assert "ret i64 99" in r1.ir.text


def test_staged_x86_32_diamond_and_stdcall_inference(tmp_path: Path) -> None:
    """x86-32 staged join handles caller stack args across a diamond and infers x86_stdcallcc."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x401000 (stdcall(i32 arg0)):
    #   mov eax, [esp+4]  ; 8B 44 24 04 (4B)
    #   test al, 1        ; A8 01       (2B)
    #   jz +5             ; 74 05       (2B -> +0x0D)
    #   add eax, 10       ; 83 C0 0A    (3B)
    #   jmp +5            ; EB 05       (2B -> +0x12)
    # +0x0D:
    #   add eax, 20       ; 83 C0 14    (3B)
    #   jmp +0            ; EB 00       (2B -> +0x12)
    # +0x12 (join):
    #   ret 4             ; C2 04 00    (3B)
    code = b"\x8B\x44\x24\x04\xA8\x01\x74\x05\x83\xC0\x0A\xEB\x05\x83\xC0\x14\xEB\x00\xC2\x04\x00"
    text[0 : len(code)] = code

    pe_path = tmp_path / "x86_diamond_stdcall.exe"
    pe_path.write_bytes(_build_pe32_three_sections(bytes(text)))
    proj = karyo.create(pe_path, tmp_path / "x86_diamond_ws", discover_functions=False)
    fn = proj.add_function(0x401000, name="stdcall_diamond", size_hint=len(code))

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x401000,
            func_name="stdcall_diamond",
            num_args=0,
        )
    )
    assert res.ir.verify() == (True, "")
    assert res.unresolved_sites == ()
    assert res.vm_exits == 1
    assert "x86_stdcallcc" in res.ir.text

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[
            karyo.InputCase(stack_args=[0]),
            karyo.InputCase(stack_args=[1]),
            karyo.InputCase(stack_args=[4]),
            karyo.InputCase(stack_args=[5]),
        ],
    )
    assert diff.passed, diff.results
    assert [r.actual_ret for r in diff.results] == [20, 11, 24, 15]


def test_staged_spilled_local_stack_ptr_array_store_invalidates_stack(tmp_path: Path) -> None:
    """Storing through a pointer reloaded from an unescaped local-stack pointer array invalidates stack shadow."""
    # sub rsp, 0x48
    # mov qword ptr [rsp+0x20], 1       ; x = 1
    # mov qword ptr [rsp+0x28], 0       ; y = 0
    # mov qword ptr [rsp+0x30], 0       ; z = 0
    # mov qword ptr [rsp+0x38], 0       ; w = 0
    # lea rax, [rsp+0x20]; mov [rsp+0x00], rax  ; ptrs[0] = &x
    # lea rax, [rsp+0x28]; mov [rsp+0x08], rax  ; ptrs[1] = &y
    # lea rax, [rsp+0x30]; mov [rsp+0x10], rax  ; ptrs[2] = &z
    # lea rax, [rsp+0x38]; mov [rsp+0x18], rax  ; ptrs[3] = &w
    # and ecx, 3
    # mov rdx, qword ptr [rsp+rcx*8]    ; symbolic load of concrete local stack ptr
    # mov qword ptr [rdx], 2            ; MUST invalidate local stack shadow ([rsp+0x20])
    # mov rax, qword ptr [rsp+0x20]     ; must NOT fold to stale 1
    # add rsp, 0x48
    # ret
    code = (
        b"\x48\x83\xEC\x48"
        b"\x48\xC7\x44\x24\x20\x01\x00\x00\x00"
        b"\x48\xC7\x44\x24\x28\x00\x00\x00\x00"
        b"\x48\xC7\x44\x24\x30\x00\x00\x00\x00"
        b"\x48\xC7\x44\x24\x38\x00\x00\x00\x00"
        b"\x48\x8D\x44\x24\x20\x48\x89\x04\x24"
        b"\x48\x8D\x44\x24\x28\x48\x89\x44\x24\x08"
        b"\x48\x8D\x44\x24\x30\x48\x89\x44\x24\x10"
        b"\x48\x8D\x44\x24\x38\x48\x89\x44\x24\x18"
        b"\x83\xE1\x03"
        b"\x48\x8B\x14\xCC"
        b"\x48\xC7\x02\x02\x00\x00\x00"
        b"\x48\x8B\x44\x24\x20"
        b"\x48\x83\xC4\x48"
        b"\xC3"
    )
    text = code + b"\xCC" * (0x200 - len(code))
    proj, fn = _make_pe64_proj(tmp_path, "spilled_ptr_arr", text)

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
        )
    )
    assert res.ir.verify() == (True, "")
    assert "ret i64 1" not in res.ir.text, f"Stale stack constant leaked:\n{res.ir.text}"

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[i]) for i in range(4)],
    )
    assert diff.passed, diff.results
    assert [r.actual_ret for r in diff.results] == [2, 1, 1, 1]


def test_staged_resume_ir_poison_stays_poisoned_across_cloned_sites(tmp_path: Path) -> None:
    """A cloned @karyo.jump_indirect site where one copy is symbolic stays open even if another copy is constant."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000: jmp rcx
    text[0:2] = b"\xFF\xE1"
    # 0x140001100: mov eax, 7; ret
    text[0x100:0x106] = b"\xB8\x07\x00\x00\x00\xC3"
    proj, _ = _make_pe64_proj(tmp_path, "poison_cloned_site", bytes(text))

    r0 = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=2))
    assert len(r0.jump_indirect_sites) == 1
    s0 = r0.jump_indirect_sites[0]

    cloned_ir_text = f"""
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define i64 @fn_poison_cloned_site(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) #0 {{
entry:
  %c = icmp eq i64 %rdx, 0
  br i1 %c, label %copy_sym, label %copy_const

copy_sym:
  call void @karyo.jump_indirect(i64 %rcx, i64 {s0.insn_va}, i64 {s0.site_id}), !karyo.site !0
  call void @llvm.trap()
  unreachable

copy_const:
  call void @karyo.jump_indirect(i64 {0x140001100}, i64 {s0.insn_va}, i64 {s0.site_id}), !karyo.site !0
  call void @llvm.trap()
  unreachable
}}

attributes #0 = {{ "karyo.entry_func" }}
!0 = !{{!"{s0.block_name}"}}
"""
    cloned_ir = karyo.module_from_ir(cloned_ir_text, arch="x86_64", entry_va=0x140001000)
    r1 = r0.resume(resume_ir=cloned_ir)
    assert r1.ir.verify() == (True, "")
    assert len(r1.jump_indirect_sites) == 1, f"Poisoned cloned site was unsoundly sealed:\n{r1.ir.text}"
    assert r1.vm_exits == 0


def test_staged_x86_32_second_stdcall_preserves_64bit_param_pop(tmp_path: Path) -> None:
    """Reusing a cached x86 stdcall symbol with >4*arity stack pop (64-bit param) preserves exact ESP delta."""
    text = bytearray(b"\xCC" * 0x400)
    code = bytearray()
    code += b"\x55\x89\xE5"  # push ebp; mov ebp, esp
    # First call to 0x401100 (stdcall, arity=2, pop=12 bytes = 3 dwords)
    code += b"\x6A\x03\x6A\x02\x6A\x01"
    code += b"\xE8" + struct.pack("<i", 0x100 - (len(code) + 5))
    # Second call to 0x401120 (same symbol name, stdcall_pop_bytes=0 -> must inherit pop=12, not 2*4=8!)
    code += b"\x6A\x06\x6A\x05\x6A\x04"
    code += b"\xE8" + struct.pack("<i", 0x120 - (len(code) + 5))
    # mov eax, esp; sub eax, ebp; pop ebp; ret -> returns 0 iff both calls popped 12 bytes
    code += b"\x89\xE0\x29\xE8\x5D\xC3"
    text[0 : len(code)] = code
    text[0x100:0x103] = b"\xC2\x0C\x00"  # ret 12
    text[0x120:0x123] = b"\xC2\x0C\x00"  # ret 12

    pe_path = tmp_path / "x86_stdcall64_pop.exe"
    pe_path.write_bytes(_build_pe32_three_sections(bytes(text)))
    proj = karyo.create(pe_path, tmp_path / "x86_stdcall64_pop_ws", discover_functions=False)

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x401000,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(0x401000, 0x401080)],
                external_ranges=[(0x401100, 0x401200)],
                callee_effects={
                    0x401100: karyo.CallEffect(
                        symbol_name="MyStdcall64", arity=2, calling_conv="stdcall", stdcall_pop_bytes=12
                    ),
                    0x401120: karyo.CallEffect(
                        symbol_name="MyStdcall64", arity=2, calling_conv="auto", stdcall_pop_bytes=0
                    ),
                },
            ),
        )
    )
    assert res.ir.verify() == (True, "")
    assert "ret i32 0" in res.ir.text, f"Expected exact ESP delta 0:\n{res.ir.text}"
