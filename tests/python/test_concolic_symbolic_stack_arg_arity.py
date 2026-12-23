"""Regression tests for indirect/unsummarized call arity with caller-written vs bulk-clobbered opaque stack slots."""

from __future__ import annotations

import struct
from pathlib import Path

import karyo


def _indirect_calls(ir: karyo.LiftedIR) -> list[karyo.IRInstruction]:
    return [
        inst
        for bb in ir.blocks
        for inst in bb.insts
        if inst.opcode == "call" and inst.callee is None
    ]


def test_win64_indirect_call_preserves_branchless_narrowed_symbolic_stack_arg7(tmp_path: Path) -> None:
    """Win64 indirect `call rax` preserves arg 7 when `[rsp+0x30]` (`[sp_at_call+0x38]`) is written via a
    3-target branchless narrowed symbolic stack address (avoiding 2-val `MidBlockFork` so `invalidate_symbolic_store_mem`
    genuinely produces `WrittenOpaque`)."""
    # 0x140001000:
    #   sub rsp, 0x68                     ; 48 83 EC 68
    #   mov qword ptr [rsp + 0x20], 5     ; 48 C7 44 24 20 05 00 00 00  (arg 5 -> [sp_at_call + 0x28])
    #   mov qword ptr [rsp + 0x28], 6     ; 48 C7 44 24 28 06 00 00 00  (arg 6 -> [sp_at_call + 0x30])
    #   lea r10, [rsp + 0x30]             ; 4C 8D 54 24 30              (target 0: arg 7 -> [sp_at_call + 0x38])
    #   lea r11, [rsp + 0x48]             ; 4C 8D 5C 24 48              (target 1: scratch; +0x38,+0x40 stay Unset)
    #   lea rax, [rsp + 0x50]             ; 48 8D 44 24 50              (target 2: scratch)
    #   test ecx, ecx                     ; 85 C9
    #   cmovz r10, r11                    ; 4D 0F 44 D3
    #   test r8d, r8d                     ; 45 85 C0
    #   cmovz r10, rax                    ; 4C 0F 44 D0                 (3-target select -> bypasses 2-val MidBlockFork)
    #   mov [r10], rdx                    ; 49 89 12                    (narrowed 3-target 8B store -> WrittenOpaque)
    #   mov rax, [rcx]                    ; 48 8B 01
    #   call rax                          ; FF D0                       (7 args -> 8 operands)
    #   add rsp, 0x68                     ; 48 83 C4 68
    #   ret                               ; C3
    code = (
        b"\x48\x83\xEC\x68"
        b"\x48\xC7\x44\x24\x20\x05\x00\x00\x00"
        b"\x48\xC7\x44\x24\x28\x06\x00\x00\x00"
        b"\x4C\x8D\x54\x24\x30"
        b"\x4C\x8D\x5C\x24\x48"
        b"\x48\x8D\x44\x24\x50"
        b"\x85\xC9"
        b"\x4D\x0F\x44\xD3"
        b"\x45\x85\xC0"
        b"\x4C\x0F\x44\xD0"
        b"\x49\x89\x12"
        b"\x48\x8B\x01"
        b"\xFF\xD0"
        b"\x48\x83\xC4\x68"
        b"\xC3"
    )
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "win64_narrow_arg7_ws")
    cfg = karyo.ConcolicConfig(entry_va=0x140001000, func_name="win64_narrow_arg7", num_args=4)
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert res.vm_exits == 1
    assert res.nodes_emitted == 2, f"Expected 2 walk nodes (pre-call + post-call), got {res.nodes_emitted}"
    assert len(res.ir.blocks) == 1, f"Expected single branchless block without MidBlockFork:\n{res.ir.text}"

    ind_calls = _indirect_calls(res.ir)
    assert len(ind_calls) == 1, res.ir.text
    # Operands are `(arg0, ..., arg6, callee_ptr)`.
    assert len(ind_calls[0].operands) == 8, f"Expected 7 args (8 operands), got:\n{ind_calls[0].text}\n{res.ir.text}"


def test_win64_indirect_call_preserves_diamond_joined_symbolic_stack_arg7(tmp_path: Path) -> None:
    """Win64 indirect `call rax` preserves arg 7 when `[rsp+0x30]` (`[sp_at_call+0x38]`) is widened to
    caller-written `Opaque` across diamond joins (`Unset ⊔ Part`, `WrittenOpaque ⊔ Known`, `BulkOpaque ⊔ Known`,
    and `Known ⊔ BulkOpaque`)."""
    # Case A: arg 7 written on fallthrough arm only (`Unset ⊔ Part` -> `WrittenOpaque`).
    #   sub rsp, 0x48                     ; 48 83 EC 48
    #   mov qword ptr [rsp + 0x20], 5     ; 48 C7 44 24 20 05 00 00 00
    #   mov qword ptr [rsp + 0x28], 6     ; 48 C7 44 24 28 06 00 00 00
    #   test ecx, ecx                     ; 85 C9
    #   jz skip                           ; 74 07
    #   mov [rsp + 0x30], rdx             ; 48 89 54 24 30
    #   jmp skip                          ; EB 00
    # skip:
    #   mov rax, [r8]                     ; 49 8B 00
    #   call rax                          ; FF D0
    #   add rsp, 0x48                     ; 48 83 C4 48
    #   ret                               ; C3
    code_a = (
        b"\x48\x83\xEC\x48"
        b"\x48\xC7\x44\x24\x20\x05\x00\x00\x00"
        b"\x48\xC7\x44\x24\x28\x06\x00\x00\x00"
        b"\x85\xC9"
        b"\x74\x07"
        b"\x48\x89\x54\x24\x30"
        b"\xEB\x00"
        b"\x49\x8B\x00"
        b"\xFF\xD0"
        b"\x48\x83\xC4\x48"
        b"\xC3"
    )
    proj_a = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_a, tmp_path / "win64_diamond_a_ws")
    res_a = proj_a.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="win64_diamond_arg7_a", num_args=4)
    )
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    assert res_a.vm_exits == 1
    ind_a = _indirect_calls(res_a.ir)
    assert len(ind_a) == 1, res_a.ir.text
    assert len(ind_a[0].operands) == 8, f"Expected 7 args (8 operands), got:\n{ind_a[0].text}\n{res_a.ir.text}"

    # Case B: arm 0 writes arg 7 via 3-target narrowed symbolic store (`WrittenOpaque`, no MidBlockFork);
    #         arm 1 writes concrete arg 7 (`Known`). Join merges `WrittenOpaque ⊔ Known -> WrittenOpaque`.
    #   sub rsp, 0x68                     ; 48 83 EC 68
    #   mov qword ptr [rsp + 0x20], 5     ; 48 C7 44 24 20 05 00 00 00
    #   mov qword ptr [rsp + 0x28], 6     ; 48 C7 44 24 28 06 00 00 00
    #   test ecx, ecx                     ; 85 C9
    #   jz arm_concrete                   ; 74 21  (skips 33B)
    #   lea r10, [rsp + 0x30]             ; 4C 8D 54 24 30 (5B)
    #   lea r11, [rsp + 0x48]             ; 4C 8D 5C 24 48 (5B)
    #   lea rax, [rsp + 0x50]             ; 48 8D 44 24 50 (5B)
    #   test edx, edx                     ; 85 D2          (2B)
    #   cmovz r10, r11                    ; 4D 0F 44 D3    (4B)
    #   test r9d, r9d                     ; 45 85 C9       (3B)
    #   cmovz r10, rax                    ; 4C 0F 44 D0    (4B)
    #   mov [r10], r9                     ; 4D 89 0A       (3B)
    #   jmp join                          ; EB 0B          (2B; total = 33B = 0x21)
    # arm_concrete:
    #   mov qword ptr [rsp + 0x30], 7     ; 48 C7 44 24 30 07 00 00 00 (9B)
    #   jmp join                          ; EB 00                      (2B)
    # join:
    #   mov rax, [r8]                     ; 49 8B 00
    #   call rax                          ; FF D0
    #   add rsp, 0x68                     ; 48 83 C4 68
    #   ret                               ; C3
    code_b = (
        b"\x48\x83\xEC\x68"
        b"\x48\xC7\x44\x24\x20\x05\x00\x00\x00"
        b"\x48\xC7\x44\x24\x28\x06\x00\x00\x00"
        b"\x85\xC9"
        b"\x74\x21"
        b"\x4C\x8D\x54\x24\x30"
        b"\x4C\x8D\x5C\x24\x48"
        b"\x48\x8D\x44\x24\x50"
        b"\x85\xD2"
        b"\x4D\x0F\x44\xD3"
        b"\x45\x85\xC9"
        b"\x4C\x0F\x44\xD0"
        b"\x4D\x89\x0A"
        b"\xEB\x0B"
        b"\x48\xC7\x44\x24\x30\x07\x00\x00\x00"
        b"\xEB\x00"
        b"\x49\x8B\x00"
        b"\xFF\xD0"
        b"\x48\x83\xC4\x68"
        b"\xC3"
    )
    proj_b = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_b, tmp_path / "win64_diamond_b_ws")
    res_b = proj_b.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="win64_diamond_arg7_b", num_args=4)
    )
    ok_b, err_b = res_b.ir.verify()
    assert ok_b, err_b
    assert res_b.vm_exits == 1
    assert res_b.nodes_emitted == 5, (
        f"Expected 5 diamond nodes (entry + 2 arms + join + post-call), got {res_b.nodes_emitted}"
    )
    ind_b = _indirect_calls(res_b.ir)
    assert len(ind_b) == 1, res_b.ir.text
    assert len(ind_b[0].operands) == 8, f"Expected 7 args (8 operands), got:\n{ind_b[0].text}\n{res_b.ir.text}"

    # Case C1 (`BulkOpaque ⊔ Known -> WrittenOpaque` on args 5..7; `BulkOpaque ⊔ Unset -> BulkOpaque` on arg 8+):
    #   sub rsp, 0x88                     ; 48 81 EC 88 00 00 00
    #   mov qword ptr [rsp + 0x20], 5     ; 48 C7 44 24 20 05 00 00 00
    #   mov qword ptr [rsp + 0x28], 6     ; 48 C7 44 24 28 06 00 00 00
    #   test ecx, ecx                     ; 85 C9
    #   jz arm_known                      ; 74 06  (skips 6B: mov [rsp+rdx*8], r9 + jmp)
    #   mov [rsp + rdx*8], r9             ; 4C 89 0C D4  (4B; whole-stack wipe -> BulkOpaque)
    #   jmp join                          ; EB 0B        (2B)
    # arm_known:
    #   mov qword ptr [rsp + 0x30], 7     ; 48 C7 44 24 30 07 00 00 00 (9B; Known on args 5..7, Unset on arg 8+)
    #   jmp join                          ; EB 00                      (2B)
    # join:
    #   mov rax, [r8]                     ; 49 8B 00
    #   call rax                          ; FF D0
    #   add rsp, 0x88                     ; 48 81 C4 88 00 00 00
    #   ret                               ; C3
    code_c1 = (
        b"\x48\x81\xEC\x88\x00\x00\x00"
        b"\x48\xC7\x44\x24\x20\x05\x00\x00\x00"
        b"\x48\xC7\x44\x24\x28\x06\x00\x00\x00"
        b"\x85\xC9"
        b"\x74\x06"
        b"\x4C\x89\x0C\xD4"
        b"\xEB\x0B"
        b"\x48\xC7\x44\x24\x30\x07\x00\x00\x00"
        b"\xEB\x00"
        b"\x49\x8B\x00"
        b"\xFF\xD0"
        b"\x48\x81\xC4\x88\x00\x00\x00"
        b"\xC3"
    )
    proj_c1 = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_c1, tmp_path / "win64_diamond_c1_ws")
    res_c1 = proj_c1.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="win64_diamond_bulk_known", num_args=4)
    )
    ok_c1, err_c1 = res_c1.ir.verify()
    assert ok_c1, err_c1
    assert res_c1.vm_exits == 1
    ind_c1 = _indirect_calls(res_c1.ir)
    assert len(ind_c1) == 1, res_c1.ir.text
    assert len(ind_c1[0].operands) == 8, f"Expected exact 7 args (8 operands), got:\n{ind_c1[0].text}\n{res_c1.ir.text}"

    # Case C2 (flipped arm order: `Known ⊔ BulkOpaque -> WrittenOpaque` on args 5..7, `Unset ⊔ BulkOpaque` on arg 8+):
    #   sub rsp, 0x88                     ; 48 81 EC 88 00 00 00
    #   mov qword ptr [rsp + 0x20], 5     ; 48 C7 44 24 20 05 00 00 00
    #   mov qword ptr [rsp + 0x28], 6     ; 48 C7 44 24 28 06 00 00 00
    #   test ecx, ecx                     ; 85 C9
    #   jz arm_bulk                       ; 74 0B  (skips 11B: mov [rsp+0x30], 7 + jmp)
    #   mov qword ptr [rsp + 0x30], 7     ; 48 C7 44 24 30 07 00 00 00 (9B)
    #   jmp join                          ; EB 06                     (2B)
    # arm_bulk:
    #   mov [rsp + rdx*8], r9             ; 4C 89 0C D4               (4B)
    #   jmp join                          ; EB 00                     (2B)
    # join:
    #   mov rax, [r8]                     ; 49 8B 00
    #   call rax                          ; FF D0
    #   add rsp, 0x88                     ; 48 81 C4 88 00 00 00
    #   ret                               ; C3
    code_c2 = (
        b"\x48\x81\xEC\x88\x00\x00\x00"
        b"\x48\xC7\x44\x24\x20\x05\x00\x00\x00"
        b"\x48\xC7\x44\x24\x28\x06\x00\x00\x00"
        b"\x85\xC9"
        b"\x74\x0B"
        b"\x48\xC7\x44\x24\x30\x07\x00\x00\x00"
        b"\xEB\x06"
        b"\x4C\x89\x0C\xD4"
        b"\xEB\x00"
        b"\x49\x8B\x00"
        b"\xFF\xD0"
        b"\x48\x81\xC4\x88\x00\x00\x00"
        b"\xC3"
    )
    proj_c2 = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_c2, tmp_path / "win64_diamond_c2_ws")
    res_c2 = proj_c2.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="win64_diamond_known_bulk", num_args=4)
    )
    ok_c2, err_c2 = res_c2.ir.verify()
    assert ok_c2, err_c2
    assert res_c2.vm_exits == 1
    ind_c2 = _indirect_calls(res_c2.ir)
    assert len(ind_c2) == 1, res_c2.ir.text
    assert len(ind_c2[0].operands) == 8, f"Expected exact 7 args (8 operands), got:\n{ind_c2[0].text}\n{res_c2.ir.text}"


def test_win64_indirect_call_preserves_concrete_atomic_stack_arg7(tmp_path: Path) -> None:
    """Escaped-stack concrete atomic `xchg [rsp+0x30], rdx` routes through `invalidate_concrete_store_shadow`
    with `mark_opaque=true` and must tag `[rsp+0x30]` as `WrittenOpaque` so indirect `call rax` preserves arg 7
    while leaving untouched `[rsp+0x38..]` as `Unset`."""
    #   sub rsp, 0x68                     ; 48 83 EC 68
    #   mov [rcx], rsp                    ; 48 89 21                    (sets stack_addr_escaped; [rsp+0x38..] stays Unset)
    #   mov qword ptr [rsp + 0x20], 5     ; 48 C7 44 24 20 05 00 00 00  (arg 5 -> Known)
    #   mov qword ptr [rsp + 0x28], 6     ; 48 C7 44 24 28 06 00 00 00  (arg 6 -> Known)
    #   xchg qword ptr [rsp + 0x30], rdx  ; 48 87 54 24 30              (escaped concrete atomic -> WrittenOpaque)
    #   mov rax, [r8]                     ; 49 8B 00
    #   call rax                          ; FF D0                       (exact 7 args -> 8 operands)
    #   add rsp, 0x68                     ; 48 83 C4 68
    #   ret                               ; C3
    code = (
        b"\x48\x83\xEC\x68"
        b"\x48\x89\x21"
        b"\x48\xC7\x44\x24\x20\x05\x00\x00\x00"
        b"\x48\xC7\x44\x24\x28\x06\x00\x00\x00"
        b"\x48\x87\x54\x24\x30"
        b"\x49\x8B\x00"
        b"\xFF\xD0"
        b"\x48\x83\xC4\x68"
        b"\xC3"
    )
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "win64_atomic_arg7_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="win64_atomic_arg7",
        num_args=4,
        memory=karyo.ConcolicMemorySpec(symbolic_store_invalidates_stack=True),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert res.vm_exits == 1
    assert "atomicrmw xchg" in res.ir.text, f"Expected escaped concrete atomicrmw xchg:\n{res.ir.text}"

    ind_calls = _indirect_calls(res.ir)
    assert len(ind_calls) == 1, res.ir.text
    assert len(ind_calls[0].operands) == 8, f"Expected exact 7 args (8 operands), got:\n{ind_calls[0].text}\n{res.ir.text}"


def test_win64_bulk_out_param_clobber_does_not_inflate_indirect_call_arity(tmp_path: Path) -> None:
    """External call receiving `&local_buf` (`rsp + 0x20`) triggers a 256-byte bulk out-param clobber window
    (`BulkOpaque`); subsequent 4-arg indirect `call rax` must still infer <= 4 args (never 32)."""
    text = bytearray(b"\xCC" * 0x180)
    # 0x140001000:
    #   push rbx                           ; 53                         (1B)
    #   sub rsp, 0x140                     ; 48 81 EC 40 01 00 00       (7B)
    #   mov rbx, rcx                       ; 48 89 CB                   (3B)
    #   mov qword ptr [rsp + 0x20], 0x11   ; 48 C7 44 24 20 11 00 00 00 (9B; inside clobber window)
    #   mov qword ptr [rsp + 0x28], 0x22   ; 48 C7 44 24 28 22 00 00 00 (9B; downgraded to BulkOpaque)
    #   lea rdx, [rsp + 0x20]              ; 48 8D 54 24 20             (5B; triggers 256B bulk clobber)
    #   call 0x140001100                   ; E8 <rel32>                 (5B; starts at +34, next RIP at +39)
    #   mov rcx, [rbx]                     ; 48 8B 0B                   (3B)
    #   mov rdx, [rbx + 8]                 ; 48 8B 53 08                (4B)
    #   mov r8, [rbx + 16]                 ; 4C 8B 43 10                (4B)
    #   mov r9, [rbx + 24]                 ; 4C 8B 4B 18                (4B)
    #   mov rax, [rbx + 32]                ; 48 8B 43 20                (4B)
    #   call rax                           ; FF D0                      (2B)
    #   add rsp, 0x140                     ; 48 81 C4 40 01 00 00       (7B)
    #   pop rbx                            ; 5B                         (1B)
    #   ret                                ; C3                         (1B)
    prefix = (
        b"\x53"
        b"\x48\x81\xEC\x40\x01\x00\x00"
        b"\x48\x89\xCB"
        b"\x48\xC7\x44\x24\x20\x11\x00\x00\x00"
        b"\x48\xC7\x44\x24\x28\x22\x00\x00\x00"
        b"\x48\x8D\x54\x24\x20"
    )
    rel32 = 0x100 - (len(prefix) + 5)
    entry = (
        prefix
        + b"\xE8"
        + struct.pack("<i", rel32)
        + b"\x48\x8B\x0B"
        + b"\x48\x8B\x53\x08"
        + b"\x4C\x8B\x43\x10"
        + b"\x4C\x8B\x4B\x18"
        + b"\x48\x8B\x43\x20"
        + b"\xFF\xD0"
        + b"\x48\x81\xC4\x40\x01\x00\x00"
        + b"\x5B"
        + b"\xC3"
    )
    text[0 : len(entry)] = entry
    text[0x100:0x103] = b"\x31\xC0\xC3"  # xor eax, eax; ret

    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(text), tmp_path / "win64_bulk_clobber_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="win64_bulk_clobber",
        num_args=4,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            callee_effects={0x140001100: karyo.CallEffect("ext_fill_buf", arity=2)},
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert res.vm_exits == 1

    ind_calls = _indirect_calls(res.ir)
    assert len(ind_calls) == 1, res.ir.text
    # Default max_inferred_call_arity (32) is uncapped; arity must stay <= 4 (4 args + callee = 5 operands).
    assert len(ind_calls[0].operands) <= 5, f"Bulk clobber inflated arity:\n{ind_calls[0].text}\n{res.ir.text}"
    assert len(ind_calls[0].operands) == 5, f"Expected 4 args (5 operands):\n{ind_calls[0].text}\n{res.ir.text}"

    # Also verify diamond join of bulk-clobbered arm (`BulkOpaque`) with untouched arm (`Unset`) keeps `BulkOpaque`.
    text_j = bytearray(b"\xCC" * 0x180)
    # 0x140001000:
    #   push rbx                           ; 53                   (1B)
    #   sub rsp, 0x140                     ; 48 81 EC 40 01 00 00 (7B)
    #   mov rbx, rcx                       ; 48 89 CB             (3B)
    #   test r8d, r8d                      ; 45 85 C0             (3B)
    #   jz skip_ext                        ; 74 0A                (2B; skips 10B: lea + call)
    #   lea rdx, [rsp + 0x20]              ; 48 8D 54 24 20       (5B)
    #   call 0x140001100                   ; E8 <rel32>           (5B; starts at +21, next RIP at +26)
    # skip_ext:
    #   mov rcx, [rbx]                     ; 48 8B 0B
    #   mov rdx, [rbx + 8]                 ; 48 8B 53 08
    #   mov r8, [rbx + 16]                 ; 4C 8B 43 10
    #   mov r9, [rbx + 24]                 ; 4C 8B 4B 18
    #   mov rax, [rbx + 32]                ; 48 8B 43 20
    #   call rax                           ; FF D0
    #   add rsp, 0x140                     ; 48 81 C4 40 01 00 00
    #   pop rbx                            ; 5B
    #   ret                                ; C3
    prefix_j = (
        b"\x53"
        b"\x48\x81\xEC\x40\x01\x00\x00"
        b"\x48\x89\xCB"
        b"\x45\x85\xC0"
        b"\x74\x0A"
        b"\x48\x8D\x54\x24\x20"
    )
    rel32_j = 0x100 - (len(prefix_j) + 5)
    entry_j = (
        prefix_j
        + b"\xE8"
        + struct.pack("<i", rel32_j)
        + b"\x48\x8B\x0B"
        + b"\x48\x8B\x53\x08"
        + b"\x4C\x8B\x43\x10"
        + b"\x4C\x8B\x4B\x18"
        + b"\x48\x8B\x43\x20"
        + b"\xFF\xD0"
        + b"\x48\x81\xC4\x40\x01\x00\x00"
        + b"\x5B"
        + b"\xC3"
    )
    text_j[0 : len(entry_j)] = entry_j
    text_j[0x100:0x103] = b"\x31\xC0\xC3"

    proj_j = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(text_j), tmp_path / "win64_bulk_join_ws")
    cfg_j = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="win64_bulk_join",
        num_args=4,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            callee_effects={0x140001100: karyo.CallEffect("ext_fill_buf", arity=2)},
        ),
    )
    res_j = proj_j.explore_concolic(cfg_j)
    ok_j, err_j = res_j.ir.verify()
    assert ok_j, err_j
    assert res_j.vm_exits == 1
    ind_j = _indirect_calls(res_j.ir)
    assert len(ind_j) == 1, res_j.ir.text
    assert len(ind_j[0].operands) <= 5, f"Joined bulk clobber inflated arity:\n{ind_j[0].text}\n{res_j.ir.text}"
    assert len(ind_j[0].operands) == 5, f"Expected 4 args (5 operands):\n{ind_j[0].text}\n{res_j.ir.text}"


def test_win64_unnarrowed_symbolic_store_does_not_inflate_indirect_call_arity(tmp_path: Path) -> None:
    """Both an unnarrowed whole-stack symbolic store wipe and a 256-byte bounded stack buffer store
    must mark stack slots bulk-opaque so a subsequent indirect `call rax` never inflates to 32 args."""
    # Case A: unnarrowed whole-stack wipe (`mov [rsp + rdx*8], r8`).
    #   sub rsp, 0x140                     ; 48 81 EC 40 01 00 00
    #   mov [rsp + rdx*8], r8              ; 4C 89 04 D4
    #   mov rax, [rcx]                     ; 48 8B 01
    #   call rax                           ; FF D0
    #   add rsp, 0x140                     ; 48 81 C4 40 01 00 00
    #   ret                                ; C3
    code_wipe = (
        b"\x48\x81\xEC\x40\x01\x00\x00"
        b"\x4C\x89\x04\xD4"
        b"\x48\x8B\x01"
        b"\xFF\xD0"
        b"\x48\x81\xC4\x40\x01\x00\x00"
        b"\xC3"
    )
    proj_wipe = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_wipe, tmp_path / "win64_wipe_ws")
    res_wipe = proj_wipe.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="win64_wipe_arity", num_args=4)
    )
    ok_w, err_w = res_wipe.ir.verify()
    assert ok_w, err_w
    assert res_wipe.vm_exits == 1
    ind_w = _indirect_calls(res_wipe.ir)
    assert len(ind_w) == 1, res_wipe.ir.text
    assert len(ind_w[0].operands) <= 5, f"Whole-stack wipe inflated arity:\n{ind_w[0].text}\n{res_wipe.ir.text}"

    # Case B: 256-byte bounded buffer store (`movzx r10d, dl; mov byte ptr [rsp + r10 + 0x20], r8b`).
    #   sub rsp, 0x140                       ; 48 81 EC 40 01 00 00
    #   movzx r10d, dl                       ; 44 0F B6 D2
    #   mov byte ptr [rsp + r10 + 0x20], r8b ; 46 88 44 14 20
    #   mov rax, [rcx]                       ; 48 8B 01
    #   call rax                             ; FF D0
    #   add rsp, 0x140                       ; 48 81 C4 40 01 00 00
    #   ret                                  ; C3
    code_buf = (
        b"\x48\x81\xEC\x40\x01\x00\x00"
        b"\x44\x0F\xB6\xD2"
        b"\x46\x88\x44\x14\x20"
        b"\x48\x8B\x01"
        b"\xFF\xD0"
        b"\x48\x81\xC4\x40\x01\x00\x00"
        b"\xC3"
    )
    proj_buf = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_buf, tmp_path / "win64_buf256_ws")
    res_buf = proj_buf.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="win64_buf256_arity", num_args=4)
    )
    ok_b, err_b = res_buf.ir.verify()
    assert ok_b, err_b
    assert res_buf.vm_exits == 1
    ind_b = _indirect_calls(res_buf.ir)
    assert len(ind_b) == 1, res_buf.ir.text
    assert len(ind_b[0].operands) <= 5, f"256-byte stack buffer store inflated arity:\n{ind_b[0].text}\n{res_buf.ir.text}"


def test_x86_indirect_call_preserves_diamond_merged_symbolic_stack_arg(tmp_path: Path) -> None:
    """x86-32 indirect `call eax` preserves stack arg at `[esp+4]` (`[sp_at_call+8]`) when merged across
    a diamond join or written via a 3-target branchless narrowed symbolic stack address."""
    # Case A: diamond-merged stack arg at `[esp+4]`.
    #   sub esp, 0x10                      ; 83 EC 10
    #   mov dword ptr [esp], 0x1111        ; C7 04 24 11 11 00 00  (arg 0 -> [sp_at_call + 4])
    #   test ecx, ecx                      ; 85 C9
    #   jz skip                            ; 74 06
    #   mov dword ptr [esp + 4], edx       ; 89 54 24 04           (arg 1 -> [sp_at_call + 8], 1 arm only)
    #   jmp skip                           ; EB 00
    # skip:
    #   mov eax, [esi]                     ; 8B 06
    #   call eax                           ; FF D0                 (2 stack args -> 3 operands)
    #   add esp, 0x10                      ; 83 C4 10
    #   ret                                ; C3
    code_diamond = (
        b"\x83\xEC\x10"
        b"\xC7\x04\x24\x11\x11\x00\x00"
        b"\x85\xC9"
        b"\x74\x06"
        b"\x89\x54\x24\x04"
        b"\xEB\x00"
        b"\x8B\x06"
        b"\xFF\xD0"
        b"\x83\xC4\x10"
        b"\xC3"
    )
    proj_d = karyo.from_raw_code("x86", 0x00400000, 0x00401000, code_diamond, tmp_path / "x86_diamond_ws")
    res_d = proj_d.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x00401000, func_name="x86_diamond_stack_arg", symbolic_regs=["ECX", "EDX", "ESI"])
    )
    ok_d, err_d = res_d.ir.verify()
    assert ok_d, err_d
    assert res_d.vm_exits == 1
    ind_d = _indirect_calls(res_d.ir)
    assert len(ind_d) == 1, res_d.ir.text
    assert len(ind_d[0].operands) == 3, f"Expected 2 args (3 operands), got:\n{ind_d[0].text}\n{res_d.ir.text}"

    # Case B: 3-target branchless narrowed symbolic store targeting `[esp+4]`, `[esp+12]`, or `[esp+16]`
    #         (3 targets bypasses 2-val MidBlockFork so `invalidate_symbolic_store_mem` produces `WrittenOpaque`).
    #   sub esp, 0x18                      ; 83 EC 18
    #   mov dword ptr [esp], 0x1111        ; C7 04 24 11 11 00 00  (arg 0 -> [sp_at_call + 4])
    #   lea edi, [esp + 4]                 ; 8D 7C 24 04           (target 0: arg 1 -> [sp_at_call + 8])
    #   lea ebx, [esp + 12]                ; 8D 5C 24 0C           (target 1: scratch; [esp+8] stays Unset)
    #   lea eax, [esp + 16]                ; 8D 44 24 10           (target 2: scratch)
    #   test ecx, ecx                      ; 85 C9
    #   cmovz edi, ebx                     ; 0F 44 FB
    #   test edx, edx                      ; 85 D2
    #   cmovz edi, eax                     ; 0F 44 F8              (3-target select)
    #   mov [edi], edx                     ; 89 17                 (narrowed 3-target 4B store -> WrittenOpaque)
    #   mov eax, [esi]                     ; 8B 06
    #   call eax                           ; FF D0                 (2 stack args -> 3 operands)
    #   add esp, 0x18                      ; 83 C4 18
    #   ret                                ; C3
    code_narrow = (
        b"\x83\xEC\x18"
        b"\xC7\x04\x24\x11\x11\x00\x00"
        b"\x8D\x7C\x24\x04"
        b"\x8D\x5C\x24\x0C"
        b"\x8D\x44\x24\x10"
        b"\x85\xC9"
        b"\x0F\x44\xFB"
        b"\x85\xD2"
        b"\x0F\x44\xF8"
        b"\x89\x17"
        b"\x8B\x06"
        b"\xFF\xD0"
        b"\x83\xC4\x18"
        b"\xC3"
    )
    proj_n = karyo.from_raw_code("x86", 0x00400000, 0x00401000, code_narrow, tmp_path / "x86_narrow_ws")
    res_n = proj_n.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x00401000, func_name="x86_narrow_stack_arg", symbolic_regs=["ECX", "EDX", "ESI"])
    )
    ok_n, err_n = res_n.ir.verify()
    assert ok_n, err_n
    assert res_n.vm_exits == 1
    assert res_n.nodes_emitted == 2, f"Expected 2 walk nodes (pre-call + post-call), got {res_n.nodes_emitted}"
    assert len(res_n.ir.blocks) == 1, f"Expected single branchless block without MidBlockFork:\n{res_n.ir.text}"
    ind_n = _indirect_calls(res_n.ir)
    assert len(ind_n) == 1, res_n.ir.text
    assert len(ind_n[0].operands) == 3, f"Expected 2 args (3 operands), got:\n{ind_n[0].text}\n{res_n.ir.text}"
