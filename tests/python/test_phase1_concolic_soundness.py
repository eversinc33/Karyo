"""Wave 1 (RED) soundness regression tests for ConcolicExplorer and FunctionSummary."""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import karyo
from karyo import (
    CallBoundarySpec,
    CallEffect,
    ConcolicConfig,
    ConcolicIndirectSpec,
    ConcolicMemorySpec,
    ConcolicPostOptSpec,
    NodeKeySpec,
)
from test_extracted_vm_regressions import _build_pe32_three_sections
from test_patcher_and_abi_hardening import _build_pe32_with_reloc
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_symbolic_ret_does_not_treat_as_call_or_resume_past_ret(tmp_path: Path) -> None:
    """Symbolic `ret` outside dispatcher_ranges must set `xfer_kind='ret'` and never resume past `ret`."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   mov qword ptr [rsp], rcx ; 48 89 0C 24 (replaces sentinel with symbolic rcx)
    #   ret                      ; C3          (pops symbolic target; RSP -> stack_top+8)
    #   mov eax, 0x1234          ; B8 34 12 00 00 (dead code immediately after ret)
    #   ret                      ; C3
    entry = b"\x48\x89\x0C\x24\xC3\xB8\x34\x12\x00\x00\xC3"
    text[0 : len(entry)] = entry
    # 0x140001100: xor eax, eax; ret
    text[0x100:0x103] = b"\x31\xC0\xC3"

    pe_path = tmp_path / "sym_ret.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "sym_ret_ws", discover_functions=False)

    cfg = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        call_boundary=CallBoundarySpec(speculative_indirect_tail_calls=False),
    )
    res = proj.explore_concolic(cfg)
    assert res.ir.verify()[0]
    assert len(res.jump_indirect_sites) == 1
    site = res.jump_indirect_sites[0]
    assert site.insn_va == 0x140001004
    assert site.block_va == 0x140001000
    assert site.xfer_kind == "ret", (
        f"Symbolic `ret` was misclassified (expected xfer_kind='ret'): {site}"
    )

    cfg_res = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x140001000, 0x140001020)],
            external_ranges=[(0x140001100, 0x140001200)],
            callee_effects={0x140001100: CallEffect(symbol_name="ext_ret_tgt", arity=0)},
            speculative_indirect_tail_calls=False,
        ),
    )
    res2 = res.resume(config=cfg_res, site_targets={site.site_id: [0x140001100]})
    ok, err = res2.ir.verify()
    assert ok, err
    assert res2.vm_exits == 0
    assert len(res2.jump_indirect_sites) == 1
    assert res2.jump_indirect_sites[0].xfer_kind == "ret"
    assert "@ext_ret_tgt" in res2.ir.text
    assert "4660" not in res2.ir.text, f"Execution resumed past `ret` into dead `mov eax, 0x1234`:\n{res2.ir.text}"


def test_unmapped_site_targets_no_infinite_recursion(tmp_path: Path) -> None:
    """Resuming an open `call rax` site with an unmapped target in `site_targets` must not infinitely recurse."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   sub rsp, 0x20        ; 48 83 EC 20
    #   and ecx, 8           ; 83 E1 08
    #   add rsp, rcx         ; 48 01 CC (symbolizes RSP so `call rax` creates an open jump_indirect site)
    #   call rax             ; FF D0
    #   add rsp, 0x20        ; 48 83 C4 20
    #   ret                  ; C3
    entry = b"\x48\x83\xEC\x20\x83\xE1\x08\x48\x01\xCC\xFF\xD0\x48\x83\xC4\x20\xC3"
    text[0 : len(entry)] = entry

    pe_path = tmp_path / "unmapped_site_tgt.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    ws_dir = tmp_path / "unmapped_site_tgt_ws"

    child_code = f"""
import karyo
proj = karyo.create({str(pe_path)!r}, {str(ws_dir)!r}, discover_functions=False)
cfg = karyo.ConcolicConfig(entry_va=0x140001000, num_args=1)
res = proj.explore_concolic(cfg)
assert len(res.jump_indirect_sites) == 1, res.jump_indirect_sites
sid = res.jump_indirect_sites[0].site_id
res2 = res.resume(site_targets={{sid: [0xDEADBEEF]}})
ok, err = res2.ir.verify()
assert ok, err
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Unmapped site_targets crashed/failed (rc={proc.returncode}):\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_open_indirect_call_switch_preserves_call_next_va(tmp_path: Path) -> None:
    """Open indirect-call `.fswdef` switch must preserve `call_next_va` when resumed under widened RSP."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000: diamond merge with track_rsp_always=False so RSP widens before `call rax`:
    #   push rbp             ; 55             (1B -> 0x140001001)
    #   mov rbp, rsp         ; 48 89 E5       (3B -> 0x140001004)
    #   test rcx, rcx        ; 48 85 C9       (3B -> 0x140001007)
    #   jz 0x14000100F       ; 74 06          (2B -> 0x140001009)
    #   sub rsp, 0x20        ; 48 83 EC 20    (4B -> 0x14000100D)
    #   jmp 0x140001013      ; EB 04          (2B -> 0x14000100F)
    # 0x14000100F:
    #   sub rsp, 0x30        ; 48 83 EC 30    (4B -> 0x140001013)
    # 0x140001013 (merge with widened RSP):
    #   call rax             ; FF D0          (call_va = 0x140001013, call_next_va = 0x140001015)
    #   add rax, 7           ; 48 83 C0 07
    #   mov rsp, rbp         ; 48 89 EC
    #   pop rbp              ; 5D
    #   ret                  ; C3
    entry = (
        b"\x55"
        b"\x48\x89\xE5"
        b"\x48\x85\xC9"
        b"\x74\x06"
        b"\x48\x83\xEC\x20"
        b"\xEB\x04"
        b"\x48\x83\xEC\x30"
        b"\xFF\xD0"
        b"\x48\x83\xC0\x07"
        b"\x48\x89\xEC"
        b"\x5D"
        b"\xC3"
    )
    text[0 : len(entry)] = entry
    call_va = 0x140001013
    text[0x100:0x103] = b"\x31\xC0\xC3"
    text[0x140:0x143] = b"\x31\xC0\xC3"

    pe_path = tmp_path / "call_next_va.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "call_next_va_ws", discover_functions=False)

    cb_spec = CallBoundarySpec(
        internal_ranges=[(0x140001000, 0x140001040)],
        external_ranges=[(0x140001100, 0x140001200)],
        callee_effects={
            0x140001100: CallEffect(symbol_name="ext_halt", arity=0, is_noreturn=True),
            0x140001140: CallEffect(symbol_name="ext_resume", arity=0),
        },
        force_succ={call_va: [0x140001100]},
    )
    cfg1 = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        node_key=NodeKeySpec(track_rsp_always=False),
        call_boundary=cb_spec,
    )
    res1 = proj.explore_concolic(cfg1)
    assert res1.ir.verify()[0]
    assert res1.vm_exits == 0
    def_site = next((s for s in res1.jump_indirect_sites if s.block_name.endswith(".fswdef")), None)
    assert def_site is not None, f"Expected .fswdef site in {res1.jump_indirect_sites}"
    assert def_site.insn_va == call_va
    assert def_site.xfer_kind == "call"

    cfg2 = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        node_key=NodeKeySpec(track_rsp_always=False),
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x140001000, 0x140001040)],
            external_ranges=[(0x140001100, 0x140001200)],
            callee_effects=cb_spec.callee_effects,
        ),
    )
    res2 = res1.resume(config=cfg2, site_targets={def_site.site_id: [0x140001140]})
    ok, err = res2.ir.verify()
    assert ok, err
    assert res2.vm_exits == 1
    assert "@ext_resume" in res2.ir.text
    add_7_present = any(
        ins.opcode == "add" and any(op.is_const and op.const_int == 7 for op in ins.operands)
        for ins in res2.ir.instructions()
    )
    assert add_7_present, (
        f"Resumed `.fswdef` indirect call truncated at `ret` instead of continuing at call_next_va (`add rax, 7`):\n"
        f"{res2.ir.text}"
    )


def test_indirect_call_site_effects_applies_clobbers_and_x86_arity(tmp_path: Path) -> None:
    """`site_effects` on indirect calls must apply clobbers and not force 4-arg stdcall pop on x86-32."""
    # (a) x86-64 indirect `call rax` with empty symbol_name hitting `emit_indirect_call`
    data_a = bytearray(0x200)
    struct.pack_into("<Q", data_a, 0x20, 0x11223344)
    text_a = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   sub rsp, 0x28          ; 48 83 EC 28
    # 0x140001004:
    #   call rax               ; FF D0
    #   mov rax, [0x140003020] ; 48 A1 <imm64>
    #   add rsp, 0x28          ; 48 83 C4 28
    #   ret                    ; C3
    entry_a = (
        b"\x48\x83\xEC\x28"
        b"\xFF\xD0"
        b"\x48\xA1" + struct.pack("<Q", 0x140003020)
        + b"\x48\x83\xC4\x28\xC3"
    )
    text_a[0 : len(entry_a)] = entry_a

    pe_a = tmp_path / "ind_clobber.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, bytes(data_a)))
    proj_a = karyo.create(pe_a, tmp_path / "ind_clobber_ws", discover_functions=False)

    cfg_a = ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x140001000, 0x140001040)],
            site_effects={
                0x140001004: CallEffect(
                    symbol_name="",
                    arity=1,
                    clobber_writable_image=True,
                    clobber_ranges=[(0x140003020, 8)],
                )
            },
        ),
    )
    res_a = proj_a.explore_concolic(cfg_a)
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    assert "287454020" not in res_a.ir.text, (
        f"Indirect call site_effects failed to clobber [0x140003020] (folded to 0x11223344):\n{res_a.ir.text}"
    )

    # (b) x86-32 `call eax` with arity=-1 and calling_conv="stdcall" when 0 stack args were pushed
    text_b = bytearray(b"\xCC" * 0x200)
    # 0x401000:
    #   push ebp               ; 55
    #   mov ebp, esp           ; 89 E5
    # 0x401003:
    #   call eax               ; FF D0
    #   mov eax, esp           ; 89 E0
    #   sub eax, ebp           ; 29 E8
    #   pop ebp                ; 5D
    #   ret                    ; C3
    entry_b = b"\x55\x89\xE5\xFF\xD0\x89\xE0\x29\xE8\x5D\xC3"
    text_b[0 : len(entry_b)] = entry_b

    pe_b = tmp_path / "x86_ind_arity.exe"
    pe_b.write_bytes(_build_pe32_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 64))
    proj_b = karyo.create(pe_b, tmp_path / "x86_ind_arity_ws", discover_functions=False)

    cfg_b = ConcolicConfig(
        entry_va=0x401000,
        num_args=0,
        symbolic_caller_stack_args=False,
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401020)],
            site_effects={
                0x401003: CallEffect(symbol_name="", arity=-1, calling_conv="stdcall")
            },
        ),
    )
    res_b = proj_b.explore_concolic(cfg_b)
    ok_b, err_b = res_b.ir.verify()
    assert ok_b, err_b
    assert "ret i32 0" in res_b.ir.text, (
        f"x86-32 indirect stdcall with arity=-1 and 0 pushed args wrongly popped stack:\n{res_b.ir.text}"
    )


def test_x86_second_auto_call_and_folded_indirect_call_preserve_stdcall(tmp_path: Path) -> None:
    """Second `auto` call to stdcall sym, folded indirect stdcall, and ret_kind='gpr64' EDX invalidation."""
    # (a) Second call with calling_conv="auto" to existing @ext_std2 must still pop 8 bytes
    text_a = bytearray(b"\xCC" * 0x200)
    # 0x401000:
    #   push ebp; mov ebp, esp ; 55 89 E5
    #   push 2; push 1         ; 6A 02 6A 01
    #   call 0x401100          ; E8 rel32 (at 0x401007 -> next=0x40100C, rel=0xF4)
    #   push 4; push 3         ; 6A 04 6A 03
    #   call eax               ; FF D0 (at 0x401010)
    #   mov eax, esp; sub eax, ebp ; 89 E0 29 E8
    #   pop ebp; ret           ; 5D C3
    entry_a = (
        b"\x55\x89\xE5"
        b"\x6A\x02\x6A\x01"
        b"\xE8" + struct.pack("<i", 0xF4)
        + b"\x6A\x04\x6A\x03"
        b"\xFF\xD0"
        b"\x89\xE0\x29\xE8\x5D\xC3"
    )
    text_a[0 : len(entry_a)] = entry_a
    # 0x401100: mov eax, [esp+4]; add eax, [esp+8]; ret 8
    text_a[0x100:0x10B] = b"\x8B\x44\x24\x04\x03\x44\x24\x08\xC2\x08\x00"

    pe_a = tmp_path / "second_auto_stdcall.exe"
    pe_a.write_bytes(_build_pe32_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 64))
    proj_a = karyo.create(pe_a, tmp_path / "second_auto_stdcall_ws", discover_functions=False)

    cfg_a = ConcolicConfig(
        entry_va=0x401000,
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401040)],
            external_ranges=[(0x401100, 0x401200)],
            callee_effects={
                0x401100: CallEffect(symbol_name="ext_std2", arity=2, calling_conv="stdcall", stdcall_pop_bytes=8)
            },
            site_effects={
                0x401010: CallEffect(symbol_name="ext_std2", calling_conv="auto")
            },
        ),
    )
    res_a = proj_a.explore_concolic(cfg_a)
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    assert res_a.ir.text.count("x86_stdcallcc") >= 2, res_a.ir.text
    assert "ret i32 0" in res_a.ir.text, (
        f"Second `auto` call to @ext_std2 lost stdcall_pop_bytes=8:\n{res_a.ir.text}"
    )

    # (b) Indirect call folding to 0x401100 (stdcall, pop=8) in post_opt must preserve x86_stdcallcc
    text_b = bytearray(b"\xCC" * 0x200)
    # 0x401000:
    #   mov ecx, [esp+4]       ; 8B 4C 24 04
    #   mov eax, ecx           ; 89 C8
    #   xor eax, ecx           ; 31 C8 (symbolic in step, 0 in InstCombine)
    #   add eax, 0x401100      ; 05 <imm32>
    #   push 2; push 1         ; 6A 02 6A 01
    #   call eax               ; FF D0
    #   ret                    ; C3
    entry_b = (
        b"\x8B\x4C\x24\x04\x89\xC8\x31\xC8\x05"
        + struct.pack("<I", 0x401100)
        + b"\x6A\x02\x6A\x01\xFF\xD0\xC3"
    )
    text_b[0 : len(entry_b)] = entry_b
    text_b[0x100:0x10B] = b"\x8B\x44\x24\x04\x03\x44\x24\x08\xC2\x08\x00"

    pe_b = tmp_path / "folded_stdcall.exe"
    pe_b.write_bytes(_build_pe32_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 64))
    proj_b = karyo.create(pe_b, tmp_path / "folded_stdcall_ws", discover_functions=False)

    cfg_b = ConcolicConfig(
        entry_va=0x401000,
        symbolic_caller_stack_args=True,
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401040)],
            external_ranges=[(0x401100, 0x401200)],
            callee_effects={
                0x401100: CallEffect(symbol_name="ext_folded_std", arity=2, calling_conv="stdcall", stdcall_pop_bytes=8)
            },
        ),
    )
    res_b = proj_b.explore_concolic(cfg_b)
    ok_b, err_b = res_b.ir.verify()
    assert ok_b, err_b
    assert "@ext_folded_std" in res_b.ir.text
    assert "x86_stdcallcc" in res_b.ir.text, (
        f"Folded indirect call to stdcall target lost x86_stdcallcc:\n{res_b.ir.text}"
    )

    # (c) ret_kind="gpr64" with preserved_regs=["EDX"] must still invalidate concrete pre-call EDX
    text_c = bytearray(b"\xCC" * 0x200)
    # 0x401000:
    #   mov edx, 0xCAFEBABE    ; BA BE BA FE CA (5 bytes)
    #   call 0x401100          ; E8 rel32 (at 0x401005 -> next=0x40100A, rel=0xF6)
    #   mov eax, edx           ; 89 D0
    #   ret                    ; C3
    entry_c = b"\xBA\xBE\xBA\xFE\xCA\xE8" + struct.pack("<i", 0xF6) + b"\x89\xD0\xC3"
    text_c[0 : len(entry_c)] = entry_c
    text_c[0x100:0x101] = b"\xC3"

    pe_c = tmp_path / "ret64_edx.exe"
    pe_c.write_bytes(_build_pe32_three_sections(bytes(text_c), b"\x00" * 64, b"\x00" * 64))
    proj_c = karyo.create(pe_c, tmp_path / "ret64_edx_ws", discover_functions=False)

    cfg_c = ConcolicConfig(
        entry_va=0x401000,
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401040)],
            external_ranges=[(0x401100, 0x401200)],
            callee_effects={
                0x401100: CallEffect(symbol_name="ext_i64", arity=0, ret_kind="gpr64", preserved_regs=["EDX"])
            },
        ),
    )
    res_c = proj_c.explore_concolic(cfg_c)
    ok_c, err_c = res_c.ir.verify()
    assert ok_c, err_c
    ir_c = res_c.ir.text
    assert "-889275714" not in ir_c and "3405691582" not in ir_c, (
        f"ret_kind='gpr64' call with preserved_regs=['EDX'] folded post-call EDX to stale 0xCAFEBABE:\n{ir_c}"
    )


def test_finite_targets_keeps_sentinel_exit_and_expand_classifies_external(tmp_path: Path) -> None:
    """Finite-domain resolution must keep `sentinel_va` exits, and non-call `site_targets` must classify externals."""
    # (a) rax = (rcx != 0) ? 0x140001050 : sentinel_va (0x500000FFFF); jmp rax
    text_a = bytearray(b"\xCC" * 0x200)
    sentinel_va = 0x500000FFFF
    delta = (0x140001050 - sentinel_va) & 0xFFFFFFFFFFFFFFFF
    entry_a = (
        b"\x48\x85\xC9"                                  # test rcx, rcx
        b"\x0F\x95\xC0"                                  # setnz al
        b"\x0F\xB6\xC0"                                  # movzx eax, al
        b"\x49\xBA" + struct.pack("<Q", delta)           # mov r10, delta
        + b"\x49\x0F\xAF\xC2"                            # imul rax, r10
        + b"\x48\xBA" + struct.pack("<Q", sentinel_va)   # mov rdx, sentinel_va
        + b"\x48\x01\xD0"                                # add rax, rdx
        + b"\xFF\xE0"                                    # jmp rax
    )
    text_a[0 : len(entry_a)] = entry_a
    # 0x140001050: mov ecx, 6; int 0x29 (fastfail -> 0 vm_exits if sentinel was dropped!)
    text_a[0x50:0x57] = b"\xB9\x06\x00\x00\x00\xCD\x29"

    pe_a = tmp_path / "fd_sentinel.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 0x200))
    proj_a = karyo.create(pe_a, tmp_path / "fd_sentinel_ws", discover_functions=False)

    res_a = proj_a.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=ConcolicIndirectSpec(finite_domain=True),
            call_boundary=CallBoundarySpec(speculative_indirect_tail_calls=False),
        )
    )
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    assert res_a.vm_exits >= 1, (
        f"Finite-domain indirect resolution dropped `sentinel_va` exit:\n{res_a.ir.text}"
    )

    # (b) Non-call `jmp rcx` resumed via `site_targets` with an `external_ranges` VA
    text_b = bytearray(b"\xCC" * 0x200)
    text_b[0:2] = b"\xFF\xE1"                            # jmp rcx
    text_b[0x100:0x106] = b"\xB8\x77\x77\x00\x00\xC3"    # mov eax, 0x7777 (30583); ret

    pe_b = tmp_path / "expand_ext.exe"
    pe_b.write_bytes(build_pe64_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 0x200))
    proj_b = karyo.create(pe_b, tmp_path / "expand_ext_ws", discover_functions=False)

    cfg_b0 = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        call_boundary=CallBoundarySpec(speculative_indirect_tail_calls=False),
    )
    res_b0 = proj_b.explore_concolic(cfg_b0)
    assert len(res_b0.jump_indirect_sites) == 1
    sid_b = res_b0.jump_indirect_sites[0].site_id

    cfg_b1 = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x140001000, 0x140001020)],
            external_ranges=[(0x140001100, 0x140001200)],
            callee_effects={0x140001100: CallEffect(symbol_name="ext_jmp_tgt", arity=1)},
            speculative_indirect_tail_calls=False,
        ),
    )
    res_b1 = res_b0.resume(config=cfg_b1, site_targets={sid_b: [0x140001100]})
    ok_b, err_b = res_b1.ir.verify()
    assert ok_b, err_b
    assert res_b1.external_calls >= 1, res_b1.ir.text
    assert "@ext_jmp_tgt" in res_b1.ir.text, res_b1.ir.text
    assert "30583" not in res_b1.ir.text, (
        f"Non-call indirect jump target in `external_ranges` was inlined instead of emitted as external call:\n"
        f"{res_b1.ir.text}"
    )


def test_multi_hop_cycle_keeps_fswdef_open_and_dynamic_stack_store_dirty(tmp_path: Path) -> None:
    """2-hop cycle expansion must keep `.fswdef` open, and dynamic stack stores must mark `kDirtySym`."""
    # (a) 2-hop cycle: entry -> loop_hdr (already widened in r0) -> jmp rdx -> body1 -> body2 -> loop_hdr -> exit
    text_a = bytearray(b"\xCC" * 0x200)
    entry_code = (
        bytes.fromhex("49 89 c9 49 d1 e1 48 89 c8 48 01 c8 49 29 c1 4c 89 c8 4c 89 ca 49 b8")
        + struct.pack("<Q", 0x140001080)
        + bytes.fromhex("f6 c1 01 74 05 4c 01 c2 eb 17 4c 01 c2 eb 12")
    )
    loop_hdr = (
        bytes.fromhex("48 83 c0 01 48 83 f8 04 48 19 d2 48 ff c2 48 c1 e2 06 4c 01 ca 49 b8")
        + struct.pack("<Q", 0x140001080)
        + bytes.fromhex("4c 01 c2 ff e2")
    )
    text_a[0x00 : len(entry_code)] = entry_code
    text_a[0x40 : 0x40 + len(loop_hdr)] = loop_hdr
    # 0x140001080 (body1): lea rax, [rax + 1]; jmp 0x1400010A0 (preserves flags & R8 so loop_hdr doesn't re-widen)
    text_a[0x80:0x86] = bytes.fromhex("48 8D 40 01 EB 1A")
    # 0x1400010A0 (body2): jmp 0x140001040
    text_a[0xA0:0xA2] = bytes.fromhex("EB 9E")
    # 0x1400010C0 (exit): ret
    text_a[0xC0:0xC1] = b"\xC3"

    pe_a = tmp_path / "two_hop_cycle.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 0x200))
    proj_a = karyo.create(pe_a, tmp_path / "two_hop_cycle_ws", discover_functions=False)

    cfg_a = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        symbolic_regs=["RCX"],
        indirect=ConcolicIndirectSpec(finite_domain=False),
        node_key=NodeKeySpec(dispatcher_ranges=[(0x140001000, 0x140001100)]),
    )
    r0 = proj_a.explore_concolic(cfg_a)
    assert len(r0.jump_indirect_sites) == 1
    s0 = r0.jump_indirect_sites[0]

    r1 = r0.resume(resume_ir=r0.ir, site_targets={s0.site_id: [0x140001080]})
    assert r1.merge_widens == r0.merge_widens, f"Expected zero re-widening on 2-hop backedge: r0={r0}, r1={r1}"
    assert len(r1.jump_indirect_sites) == 1, (
        f"2-hop cycle (body1 -> body2 -> loop_hdr) prematurely sealed exit switch:\n{r1.ir.text}"
    )
    s1 = r1.jump_indirect_sites[0]
    by_pos = {(ins.bb_index, ins.inst_index): ins for bb in r1.ir.blocks for ins in bb.insts}
    ji = next(ins for ins in by_pos.values() if ins.is_karyo_indirect_br() and ins.callee == "karyo.jump_indirect")
    tgt_op = ji.operands[0]
    exit_targets = (
        [tgt_op.const_int]
        if tgt_op.is_const
        else r1.ir.eval_boolean_cone(by_pos[(tgt_op.def_bb_index, tgt_op.def_inst_index)], strict_01=True)
    )
    assert 0x1400010C0 in exit_targets, f"Expected loop exit 0x1400010C0, got {exit_targets}\n{r1.ir.text}"

    r2 = r1.resume(resume_ir=r1.ir, site_targets={s1.site_id: exit_targets})
    assert len(r2.jump_indirect_sites) == 0
    assert r2.vm_exits >= 1

    # (b) Dynamic stack store must invalidate overlapping concrete bytes (`kDirtySym`) and
    # preserve exact stack provenance / Unicorn parity across post-opt levels.
    text_b = bytearray(b"\xCC" * 0x200)
    # 0x401000:
    #   sub esp, 0x40                    ; 81 EC 40 00 00 00
    #   mov dword [esp+0x10], 0x11223344 ; C7 44 24 10 44 33 22 11
    #   mov ecx, [esp+0x44]              ; 8B 4C 24 44
    #   and ecx, 3                       ; 83 E1 03
    #   mov byte [esp+ecx+0x10], 0x55    ; C6 44 0C 10 55
    #   mov edx, [esp+0x10]              ; 8B 54 24 10  (must not fold to stale 0x11223344)
    #   lea eax, [esp+0x10]              ; 8D 44 24 10
    #   push edx                         ; 52
    #   push eax                         ; 50
    #   call 0x401100                    ; E8 rel32 (next=0x401029 -> target=0x401100, rel=0xD7)
    #   add esp, 8                       ; 83 C4 08
    #   add esp, 0x40                    ; 81 C4 40 00 00 00
    #   ret                              ; C3
    entry_b = (
        b"\x81\xEC\x40\x00\x00\x00"
        b"\xC7\x44\x24\x10\x44\x33\x22\x11"
        b"\x8B\x4C\x24\x44"
        b"\x83\xE1\x03"
        b"\xC6\x44\x0C\x10\x55"
        b"\x8B\x54\x24\x10"
        b"\x8D\x44\x24\x10\x52\x50"
        b"\xE8" + struct.pack("<i", 0xD7)
        + b"\x83\xC4\x08\x81\xC4\x40\x00\x00\x00\xC3"
    )
    text_b[0 : len(entry_b)] = entry_b
    # ext_use_buf(ptr buf, u32 seen): returns *(u32*)buf ^ seen
    helper_b = bytes.fromhex("8B 44 24 04 8B 00 33 44 24 08 C3")
    text_b[0x100 : 0x100 + len(helper_b)] = helper_b

    pe_b = tmp_path / "dyn_stk_dirty.exe"
    pe_b.write_bytes(_build_pe32_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 64))
    proj_b = karyo.create(pe_b, tmp_path / "dyn_stk_dirty_ws", discover_functions=False)
    fn_b = proj_b.add_function(0x401000, name="dyn_stk_fn", size_hint=len(entry_b))

    stack_base = 0x500F0000
    stack_top = 0x50100000
    buf_va = stack_top - 0x30  # [esp+0x10] after `sub esp, 0x40`
    cfg_b = ConcolicConfig(
        entry_va=0x401000,
        func_name="dyn_stk_fn",
        stack_base=stack_base,
        stack_top=stack_top,
        num_args=1,
        symbolic_caller_stack_args=True,
        post_opt=ConcolicPostOptSpec(level="none"),
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401040)],
            external_ranges=[(0x401100, 0x401200)],
            callee_effects={0x401100: CallEffect(symbol_name="ext_use_buf", arity=2)},
        ),
    )
    res_b = proj_b.explore_concolic(cfg_b)
    assert res_b.ir.verify()[0]
    assert f"i32 {buf_va}" not in res_b.ir.text, f"Raw stack VA leaked instead of provenance pointer:\n{res_b.ir.text}"
    assert "call i32 @ext_use_buf(i32 %" in res_b.ir.text and "i32 287454020)" not in res_b.ir.text, (
        f"Dynamic stack store failed to invalidate [esp+0x10], folding loaded value to stale 0x11223344:\n"
        f"{res_b.ir.text}"
    )

    cfg_b_full = ConcolicConfig(
        entry_va=0x401000,
        func_name="dyn_stk_fn",
        stack_base=stack_base,
        stack_top=stack_top,
        num_args=1,
        symbolic_caller_stack_args=True,
        post_opt=ConcolicPostOptSpec(level="full"),
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401040)],
            external_ranges=[(0x401100, 0x401200)],
            callee_effects={0x401100: CallEffect(symbol_name="ext_use_buf", arity=2)},
        ),
    )
    res_b_full = proj_b.explore_concolic(cfg_b_full)
    assert res_b_full.ir.verify()[0]
    diff_b = fn_b.verify_by_emulation(
        res_b_full.ir,
        inputs=[karyo.InputCase(stack_args=[i]) for i in range(4)],
    )
    assert diff_b.passed, f"Dynamic stack store Unicorn parity failed:\n{diff_b.results}\nIR:\n{res_b_full.ir.text}"


def test_post_opt_neg_bias_rejects_oob_dmax_and_compact_stack_large_neg_offset(tmp_path: Path) -> None:
    """Negative-biased arena check must reject OOB dmax, and partition_and_compact_stack_arena must cover negative offsets."""
    # (a) Arena [0x403030, 0x403070), load from 0x40302C + ((arg & 0x3FF) + 4) -> dmax exceeds 0x403070!
    text_a = bytearray(b"\xCC" * 0x200)
    # 0x401000:
    #   mov ecx, [esp+4]       ; 8B 4C 24 04
    #   and ecx, 0x3FF         ; 81 E1 FF 03 00 00
    #   add ecx, 4             ; 83 C1 04
    #   mov eax, [ecx+0x40302C]; 8B 81 2C 30 40 00
    #   add eax, ecx           ; 01 C8 (multi-use keeps `add ecx, 4` separate from 0x40302C)
    #   ret                    ; C3
    entry_a = (
        b"\x8B\x4C\x24\x04\x81\xE1\xFF\x03\x00\x00\x83\xC1\x04\x8B\x81"
        + struct.pack("<I", 0x40302C)
        + b"\x01\xC8\xC3"
    )
    text_a[0 : len(entry_a)] = entry_a

    pe_a = tmp_path / "neg_bias_oob.exe"
    pe_a.write_bytes(_build_pe32_with_reloc(bytes(text_a), b"\x00" * 0x80))
    proj_a = karyo.create(pe_a, tmp_path / "neg_bias_oob_ws", discover_functions=False)

    cfg_a = ConcolicConfig(
        entry_va=0x401000,
        symbolic_caller_stack_args=True,
        memory=ConcolicMemorySpec(arenas=[karyo.MemoryArena("small_buf", 0x403030, 0x40)]),
        post_opt=ConcolicPostOptSpec(
            pipeline="default<O2>",
            attach_dynamic_arena_accesses=True,
        ),
        call_boundary=CallBoundarySpec(internal_ranges=[(0x401000, 0x401040)]),
    )
    res_a = proj_a.explore_concolic(cfg_a)
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    assert "addrspace(1)" in res_a.ir.text, (
        f"OOB dmax load at 0x40302C + [4, 0x403] wrongly attached to 64B arena [0x403030, 0x403070):\n"
        f"{res_a.ir.text}"
    )

    # (b) Large negative dynamic offset from esp+0x400: esp+0x400 - (arg & 0x2FF)
    text_b = bytearray(b"\xCC" * 0x200)
    # 0x401000:
    #   sub esp, 0x500             ; 81 EC 00 05 00 00
    #   mov byte [esp+0x101], 0xAA ; C6 84 24 01 01 00 00 AA
    #   mov byte [esp+0x400], 0x11 ; C6 84 24 00 04 00 00 11
    #   lea edx, [esp+0x400]       ; 8D 94 24 00 04 00 00
    #   mov ecx, [esp+0x504]       ; 8B 8C 24 04 05 00 00
    #   and ecx, 0x2FF             ; 81 E1 FF 02 00 00
    #   sub edx, ecx               ; 29 CA
    #   movzx eax, byte ptr [edx]  ; 0F B6 02
    #   add esp, 0x500             ; 81 C4 00 05 00 00
    #   ret                        ; C3
    entry_b = (
        b"\x81\xEC\x00\x05\x00\x00"
        b"\xC6\x84\x24" + struct.pack("<I", 0x101) + b"\xAA"
        b"\xC6\x84\x24" + struct.pack("<I", 0x400) + b"\x11"
        b"\x8D\x94\x24" + struct.pack("<I", 0x400)
        + b"\x8B\x8C\x24" + struct.pack("<I", 0x504)
        + b"\x81\xE1\xFF\x02\x00\x00"
        b"\x29\xCA"
        b"\x0F\xB6\x02"
        b"\x81\xC4\x00\x05\x00\x00\xC3"
    )
    text_b[0 : len(entry_b)] = entry_b

    pe_b = tmp_path / "cstack_neg_off.exe"
    pe_b.write_bytes(_build_pe32_with_reloc(bytes(text_b), b"\x00" * 0x80))
    proj_b = karyo.create(pe_b, tmp_path / "cstack_neg_off_ws", discover_functions=False)
    fn_b = proj_b.add_function(0x401000, name="neg_off_fn", size_hint=len(entry_b))

    cfg_b = ConcolicConfig(
        entry_va=0x401000,
        func_name="neg_off_fn",
        num_args=1,
        symbolic_caller_stack_args=True,
        post_opt=ConcolicPostOptSpec(
            pipeline="default<O2>",
            attach_dynamic_arena_accesses=True,
        ),
        call_boundary=CallBoundarySpec(internal_ranges=[(0x401000, 0x401060)]),
    )
    res_b = proj_b.explore_concolic(cfg_b)
    ok_b, err_b = res_b.ir.verify()
    assert ok_b, err_b
    m = re.search(r"%karyo_cstack_frame\w*\s*=\s*alloca\s*\[(\d+)\s+x\s+i8\]", res_b.ir.text)
    if m is not None:
        assert int(m.group(1)) >= 0x400, (
            f"Compacted %karyo_cstack_frame size ({m.group(1)} B) underflows esp+0x400 - 0x2FF:\n{res_b.ir.text}"
        )
    diff = fn_b.verify_by_emulation(
        res_b.ir,
        inputs=[karyo.InputCase(args=[0]), karyo.InputCase(args=[0x2FF])],
    )
    assert diff.passed, f"Unicorn equivalence failed on negative-offset stack buffer: {diff.results}\n{res_b.ir.text}"


def test_func_summary_mutable_tail_jump_and_bogus_preserved_and_implicit_regs(tmp_path: Path) -> None:
    """End-to-end `explore_concolic` checks for `func_summary` soundness bugs."""
    # (a) Mutable `.data` tail jump (`jmp [0x403000]` -> `ret 8`) with `writable_image="unknown"` must NOT infer stdcall
    text_a = bytearray(b"\xCC" * 0x600)
    # 0x401000: push ebp; mov ebp, esp; push 2; push 1; call 0x401500; mov eax, esp; sub eax, ebp; pop ebp; ret
    caller_a = (
        b"\x55\x89\xE5\x6A\x02\x6A\x01\xE8"
        + struct.pack("<i", 0x401500 - 0x40100C)
        + b"\x89\xE0\x29\xE8\x5D\xC3"
    )
    text_a[0 : len(caller_a)] = caller_a
    # 0x401500: jmp dword ptr [0x403000]
    text_a[0x500:0x506] = b"\xFF\x25" + struct.pack("<I", 0x403000)
    # 0x401540: mov eax, 7; ret 8
    text_a[0x540:0x548] = b"\xB8\x07\x00\x00\x00\xC2\x08\x00"

    data_a = bytearray(0x40)
    struct.pack_into("<I", data_a, 0, 0x401540)

    pe_a = tmp_path / "func_sum_mut_tail.exe"
    pe_a.write_bytes(_build_pe32_three_sections(bytes(text_a), b"\x00" * 64, bytes(data_a)))
    proj_a = karyo.create(pe_a, tmp_path / "func_sum_mut_tail_ws", discover_functions=False)

    res_a = proj_a.explore_concolic(
        ConcolicConfig(
            entry_va=0x401000,
            memory=ConcolicMemorySpec(writable_image="unknown"),
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x401000, 0x401040)],
                external_ranges=[(0x401500, 0x401600)],
            ),
        )
    )
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    assert "x86_stdcallcc" not in res_a.ir.text, (
        f"`summarize_function` followed mutable `.data` tail jump under writable_image='unknown' to infer stdcall:\n"
        f"{res_a.ir.text}"
    )

    # (b) Preserved/implicit registers: `push eax; pop eax; mov eax, 99; ret` and `cdq; ret`
    text_b = bytearray(b"\xCC" * 0x600)
    # 0x401000: mov eax, 42; call 0x401500; ret
    text_b[0x00:0x0B] = b"\xB8\x2A\x00\x00\x00\xE8" + struct.pack("<i", 0x401500 - 0x40100A) + b"\xC3"
    # 0x401040: mov edx, 0xCAFEBABE; call 0x401520; mov eax, edx; ret
    text_b[0x40:0x4D] = b"\xBA\xBE\xBA\xFE\xCA\xE8" + struct.pack("<i", 0x401520 - 0x40104A) + b"\x89\xD0\xC3"
    # 0x401500: push eax; pop eax; mov eax, 99; ret
    text_b[0x500:0x508] = b"\x50\x58\xB8\x63\x00\x00\x00\xC3"
    # 0x401520: cdq; ret
    text_b[0x520:0x522] = b"\x99\xC3"

    pe_b = tmp_path / "func_sum_regs.exe"
    pe_b.write_bytes(_build_pe32_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 0x40))
    proj_b = karyo.create(pe_b, tmp_path / "func_sum_regs_ws", discover_functions=False)

    cb_b = CallBoundarySpec(
        internal_ranges=[(0x401000, 0x401080)],
        external_ranges=[(0x401500, 0x401600)],
    )
    res_b1 = proj_b.explore_concolic(ConcolicConfig(entry_va=0x401000, call_boundary=cb_b))
    assert res_b1.ir.verify()[0]
    assert "ret i32 42" not in res_b1.ir.text, res_b1.ir.text

    res_b2 = proj_b.explore_concolic(ConcolicConfig(entry_va=0x401040, call_boundary=cb_b))
    assert res_b2.ir.verify()[0]
    assert "-889275714" not in res_b2.ir.text and "3405691582" not in res_b2.ir.text, res_b2.ir.text

    # (c) `mov ebp, ecx; mov [ebp], eax; ret` must report `writes_global_memory=True` -> clobbers `.data`
    text_c = bytearray(b"\xCC" * 0x600)
    # 0x401000:
    #   mov dword ptr [0x403020], 0x11223344 ; C7 05 20 30 40 00 44 33 22 11 (10B -> 0x40100A)
    #   call 0x401500                        ; E8 rel32 (5B -> 0x40100F, rel = 0x401500 - 0x40100F)
    #   mov eax, [0x403020]                  ; A1 20 30 40 00 (5B)
    #   ret                                  ; C3
    caller_c = (
        b"\xC7\x05" + struct.pack("<II", 0x403020, 0x11223344)
        + b"\xE8" + struct.pack("<i", 0x401500 - 0x40100F)
        + b"\xA1" + struct.pack("<I", 0x403020)
        + b"\xC3"
    )
    text_c[0 : len(caller_c)] = caller_c
    # 0x401500: mov ebp, ecx; mov [ebp], eax; ret
    text_c[0x500:0x506] = b"\x89\xCD\x89\x45\x00\xC3"

    pe_c = tmp_path / "func_sum_ebp_mem.exe"
    pe_c.write_bytes(_build_pe32_three_sections(bytes(text_c), b"\x00" * 64, b"\x00" * 0x40))
    proj_c = karyo.create(pe_c, tmp_path / "func_sum_ebp_mem_ws", discover_functions=False)

    res_c = proj_c.explore_concolic(
        ConcolicConfig(
            entry_va=0x401000,
            num_args=0,
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x401000, 0x401040)],
                external_ranges=[(0x401500, 0x401600)],
            ),
        )
    )
    ok_c, err_c = res_c.ir.verify()
    assert ok_c, err_c
    assert "ret i32 287454020" not in res_c.ir.text, (
        f"`summarize_function` treated `[ebp]` after `mov ebp, ecx` as stack_only, "
        f"allowing stale .data fold to 0x11223344:\n{res_c.ir.text}"
    )


def test_concolic_numeric_constant_in_stack_range_and_wide_stack_store_parity(tmp_path: Path) -> None:
    """Numeric constants inside [stack_base, stack_top) and wide overlapping stack stores must remain sound."""
    # (a) x86 PE function using literal constant 0x500F8000 (inside default x86 [stack_base, stack_top))
    text_a = bytearray(b"\xCC" * 0x200)
    caller_a = bytearray()
    caller_a += b"\x83\xEC\x40"                          # sub esp, 0x40
    caller_a += b"\x8D\x44\x24\x10\x50"                  # lea eax, [esp+0x10]; push eax
    rel_a = 0x100 - (len(caller_a) + 5)
    caller_a += b"\xE8" + struct.pack("<i", rel_a)       # call 0x401100
    caller_a += b"\x83\xC4\x04"                          # add esp, 4
    caller_a += b"\x8B\x44\x24\x10"                      # mov eax, [esp+0x10]
    caller_a += b"\x35" + struct.pack("<I", 0x500F8000)  # xor eax, 0x500F8000
    caller_a += b"\x83\xC4\x40\xC3"                      # add esp, 0x40; ret
    text_a[0 : len(caller_a)] = caller_a
    # 0x401100: cdecl helper writes 0x11223344 to *[esp+4]
    text_a[0x100:0x10D] = b"\x8B\x44\x24\x04\xC7\x00" + struct.pack("<I", 0x11223344) + b"\x31\xC0\xC3"

    pe_a = tmp_path / "num_const_stk32.exe"
    pe_a.write_bytes(_build_pe32_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 64))
    proj_a = karyo.create(pe_a, tmp_path / "num_const_stk32_ws", discover_functions=False)
    fn_a = proj_a.add_function(0x401000, name="stk_const_fn", size_hint=len(caller_a))
    res_a = proj_a.explore_concolic(
        ConcolicConfig(
            entry_va=0x401000,
            func_name="stk_const_fn",
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x401000, 0x401040)],
                callee_effects={0x401100: CallEffect(symbol_name="ext_init", arity=1)},
            ),
        )
    )
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    diff_a = fn_a.verify_by_emulation(res_a.ir, inputs=[karyo.InputCase(args=[1])])
    assert diff_a.passed, f"Numeric stack-range constant was corrupted:\n{diff_a}\n{res_a.ir.text}"

    # (b) x64 PE function writing 16-byte movups [rsp+0x18] straddling escaped out-param &[rsp+0x20]
    text_b = bytearray(b"\xCC" * 0x200)
    caller_b = bytearray()
    caller_b += b"\x48\x83\xEC\x48"                                      # sub rsp, 0x48
    caller_b += b"\x48\xB8" + struct.pack("<Q", 0x1122334455667788)      # movabs rax, ...
    caller_b += b"\x66\x48\x0F\x6E\xC0"                                  # movq xmm0, rax
    caller_b += b"\x66\x0F\x6C\xC0"                                      # punpcklqdq xmm0, xmm0
    caller_b += b"\x0F\x11\x44\x24\x18"                                  # movups [rsp+0x18], xmm0
    caller_b += b"\x48\x8D\x4C\x24\x20"                                  # lea rcx, [rsp+0x20]
    rel_b = 0x100 - (len(caller_b) + 5)
    caller_b += b"\xE8" + struct.pack("<i", rel_b)                       # call 0x140001100
    caller_b += b"\x48\x8B\x44\x24\x18"                                  # mov rax, [rsp+0x18]
    caller_b += b"\x48\x33\x44\x24\x20"                                  # xor rax, [rsp+0x20]
    caller_b += b"\x48\x33\x44\x24\x28"                                  # xor rax, [rsp+0x28]
    caller_b += b"\x48\x83\xC4\x48\xC3"                                  # add rsp, 0x48; ret
    text_b[0 : len(caller_b)] = caller_b
    # 0x140001100: rax = [rcx]; inc rax; [rcx+8] = rax; [rcx] = 0x55; ret
    text_b[0x100:0x112] = b"\x48\x8B\x01\x48\xFF\xC0\x48\x89\x41\x08\x48\xC7\x01\x55\x00\x00\x00\xC3"

    pe_b = tmp_path / "wide_straddle_stk64.exe"
    pe_b.write_bytes(build_pe64_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 64))
    proj_b = karyo.create(pe_b, tmp_path / "wide_straddle_stk64_ws", discover_functions=False)
    fn_b = proj_b.add_function(0x140001000, name="wide_straddle_fn", size_hint=len(caller_b))
    res_b = proj_b.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="wide_straddle_fn",
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x140001000, 0x140001060)],
                callee_effects={0x140001100: CallEffect(symbol_name="ext_wide", arity=1)},
            ),
        )
    )
    ok_b, err_b = res_b.ir.verify()
    assert ok_b, err_b
    assert "karyo_subbuf" not in res_b.ir.text, res_b.ir.text
    diff_b = fn_b.verify_by_emulation(res_b.ir, inputs=[karyo.InputCase(args=[1])])
    assert diff_b.passed, f"Wide straddling stack store failed parity:\n{diff_b}\n{res_b.ir.text}"


def test_concolic_sound_defaults_speculative_tail_call_cookie_and_external_ranges(tmp_path: Path) -> None:
    """Speculative heuristics default False and entry_end_va=0 never overrides explicit external_ranges."""
    default_cb = CallBoundarySpec()
    assert default_cb.speculative_indirect_tail_calls is False
    assert default_cb.auto_noop_security_cookie is False

    # (a) Internal helper switch `jmp rax` must not be hijacked into an indirect call by default.
    #   0x140001000: sub rsp, 0x28; call 0x140001020; add rsp, 0x28; ret
    #   0x140001020: mov rax, rcx; jmp rax
    text_a = bytearray(b"\xCC" * 0x100)
    caller_a = b"\x48\x83\xEC\x28\xE8\x17\x00\x00\x00\x48\x83\xC4\x28\xC3"
    text_a[0 : len(caller_a)] = caller_a
    text_a[0x20:0x25] = b"\x48\x89\xC8\xFF\xE0"
    pe_a = tmp_path / "default_no_spec_tail.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 64))
    proj_a = karyo.create(pe_a, tmp_path / "default_no_spec_tail_ws", discover_functions=False)
    res_a = proj_a.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="no_spec_tail_fn",
            num_args=1,
            call_boundary=CallBoundarySpec(internal_ranges=[(0x140001000, 0x140001080)]),
        )
    )
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    assert res_a.external_calls == 0, res_a.ir.text
    assert len(res_a.jump_indirect_sites) == 1
    assert res_a.jump_indirect_sites[0].xfer_kind == "jmp"

    # (b) Explicit external_ranges within entry_va + 0x400 must be honored when entry_end_va == 0.
    #   0x140001000: call 0x140001040; ret
    #   0x140001040: mov eax, 42; ret
    text_b = bytearray(b"\xCC" * 0x100)
    text_b[0x00:0x06] = b"\xE8\x3B\x00\x00\x00\xC3"
    text_b[0x40:0x46] = b"\xB8\x2A\x00\x00\x00\xC3"
    pe_b = tmp_path / "ext_range_within_400.exe"
    pe_b.write_bytes(build_pe64_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 64))
    proj_b = karyo.create(pe_b, tmp_path / "ext_range_within_400_ws", discover_functions=False)
    res_b = proj_b.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="ext_range_fn",
            call_boundary=CallBoundarySpec(
                entry_end_va=0,
                external_ranges=[(0x140001040, 0x140001060)],
            ),
        )
    )
    ok_b, err_b = res_b.ir.verify()
    assert ok_b, err_b
    assert "@__karyo_va_140001040" in res_b.ir.text, res_b.ir.text
    assert "ret i64 42" not in res_b.ir.text, res_b.ir.text


def test_concolic_stack_aliasing_spill_call_return_and_unbounded_dirty(tmp_path: Path) -> None:
    """Stack aliasing must track spilled stack ptrs, call return values, and mark Unbounded absent slots dirty."""
    # (a) Concrete stack pointer spilled across branch join -> dynamic store must invalidate stack slot.
    text_a = bytearray(b"\xCC" * 0x200)
    code_a = (
        b"\x48\x83\xEC\x60"              # sub rsp, 0x60
        b"\xC7\x44\x24\x40\x11\x11\x00\x00"  # mov dword [rsp+0x40], 0x1111
        b"\xC7\x44\x24\x48\x22\x22\x00\x00"  # mov dword [rsp+0x48], 0x2222
        b"\x48\x85\xC9"                  # test rcx, rcx
        b"\x74\x0C"                      # jz .else (+12)
        b"\x48\x8D\x44\x24\x40"          # lea rax, [rsp+0x40]
        b"\x48\x89\x44\x24\x20"          # mov [rsp+0x20], rax
        b"\xEB\x0A"                      # jmp .join (+10)
        b"\x48\x8D\x44\x24\x48"          # .else: lea rax, [rsp+0x48]
        b"\x48\x89\x44\x24\x20"          # mov [rsp+0x20], rax
        b"\x48\x8B\x54\x24\x20"          # .join: mov rdx, [rsp+0x20]
        b"\xC7\x02\x99\x99\x00\x00"      # mov dword [rdx], 0x9999
        b"\x8B\x44\x24\x40"              # mov eax, [rsp+0x40]
        b"\x48\x83\xC4\x60"              # add rsp, 0x60
        b"\xC3"                          # ret
    )
    text_a[0 : len(code_a)] = code_a
    pe_a = tmp_path / "spill_stk_join.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 64))
    proj_a = karyo.create(pe_a, tmp_path / "spill_stk_join_ws", discover_functions=False)
    fn_a = proj_a.add_function(0x140001000, name="spill_join_fn", size_hint=len(code_a))
    res_a = proj_a.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="spill_join_fn",
            num_args=1,
            call_boundary=CallBoundarySpec(internal_ranges=[(0x140001000, 0x140001080)]),
        )
    )
    ok_a, err_a = res_a.ir.verify()
    assert ok_a, err_a
    assert "ret i64 4369" not in res_a.ir.text, res_a.ir.text
    diff_a = fn_a.verify_by_emulation(
        res_a.ir,
        inputs=[karyo.InputCase(args=[1]), karyo.InputCase(args=[0])],
    )
    assert diff_a.passed, f"Spilled stack ptr join failed parity:\n{diff_a}\n{res_a.ir.text}"

    # (b) External call returning escaped stack ptr across a block boundary must keep stack taint on RAX.
    text_b = bytearray(b"\xCC" * 0x200)
    code_b = bytearray()
    code_b += b"\x48\x83\xEC\x48"                  # sub rsp, 0x48
    code_b += b"\xC7\x44\x24\x20\x11\x11\x00\x00"  # mov dword [rsp+0x20], 0x1111
    code_b += b"\x48\x8D\x4C\x24\x20"              # lea rcx, [rsp+0x20]
    rel_b = 0x100 - (len(code_b) + 5)
    code_b += b"\xE8" + struct.pack("<i", rel_b)   # call 0x140001100
    code_b += b"\x48\x85\xD2"                      # test rdx, rdx
    code_b += b"\x74\x06"                          # jz +6
    code_b += b"\xC7\x00\x55\x55\x00\x00"          # mov dword [rax], 0x5555
    code_b += b"\x8B\x44\x24\x20"                  # mov eax, [rsp+0x20]
    code_b += b"\x48\x83\xC4\x48\xC3"              # add rsp, 0x48; ret
    text_b[0 : len(code_b)] = code_b
    text_b[0x100:0x104] = b"\x48\x89\xC8\xC3"      # mov rax, rcx; ret
    pe_b = tmp_path / "call_ret_stk_ptr.exe"
    pe_b.write_bytes(build_pe64_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 64))
    proj_b = karyo.create(pe_b, tmp_path / "call_ret_stk_ptr_ws", discover_functions=False)
    fn_b = proj_b.add_function(0x140001000, name="call_ret_stk_fn", size_hint=len(code_b))
    res_b = proj_b.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="call_ret_stk_fn",
            num_args=2,
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x140001000, 0x140001060)],
                callee_effects={0x140001100: CallEffect(symbol_name="id_ptr", arity=1)},
            ),
        )
    )
    ok_b, err_b = res_b.ir.verify()
    assert ok_b, err_b
    assert "ret i64 4369" not in res_b.ir.text, res_b.ir.text
    assert fn_b is not None

    # (c) Unbounded symbolic store marks kAbsent outgoing arg5 slot dirty so infer_stack_arity sees >= 5 args.
    text_c = bytearray(b"\xCC" * 0x200)
    code_c = bytearray()
    code_c += b"\x48\x83\xEC\x60"              # sub rsp, 0x60
    code_c += b"\x48\x89\xE0"                  # mov rax, rsp
    code_c += b"\x48\x01\xC8"                  # add rax, rcx
    code_c += b"\x48\xC7\x00\x77\x77\x00\x00"  # mov qword [rax], 0x7777 (unbounded symbolic stack store!)
    rel_c = 0x100 - (len(code_c) + 5)
    code_c += b"\xE8" + struct.pack("<i", rel_c)  # call 0x140001100
    code_c += b"\x48\x83\xC4\x60\xC3"          # add rsp, 0x60; ret
    text_c[0 : len(code_c)] = code_c
    text_c[0x100:0x105] = b"\x8B\x44\x24\x28\xC3"  # mov eax, [rsp+0x28]; ret
    pe_c = tmp_path / "unbounded_dirty_arity.exe"
    pe_c.write_bytes(build_pe64_three_sections(bytes(text_c), b"\x00" * 64, b"\x00" * 64))
    proj_c = karyo.create(pe_c, tmp_path / "unbounded_dirty_arity_ws", discover_functions=False)
    res_c = proj_c.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="unbounded_arity_fn",
            num_args=1,
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x140001000, 0x140001060)],
                external_ranges=[(0x140001100, 0x140001120)],
            ),
        )
    )
    ok_c, err_c = res_c.ir.verify()
    assert ok_c, err_c
    m_decl = re.search(r"declare i64 @__karyo_va_140001100\(([^)]*)\)", res_c.ir.text)
    assert m_decl is not None, res_c.ir.text
    arg_count = len([a for a in m_decl.group(1).split(",") if a.strip()])
    assert arg_count >= 5, f"Expected >= 5 inferred args after unbounded stack store, got {arg_count}:\n{res_c.ir.text}"


def test_concolic_volatile_simd_x87_clobbers_high_arity_arena_init_and_x86_abi(tmp_path: Path) -> None:
    """Clobber volatile XMM/ST0, support arity > 12, respect Volatile/writable_image_unknown in arenas, and fix x86 entry ABI."""
    # (a) Volatile XMM0 and x87 ST0 clobbered across call; Win64 callee-saved XMM6 preserved.
    cases_simd = [
        (
            "xmm0_clob",
            # sub rsp, 0x28; pxor xmm0, xmm0; call 0x140001100; movd eax, xmm0; add rsp, 0x28; ret
            b"\x48\x83\xEC\x28\x66\x0F\xEF\xC0\xE8",
            b"\x66\x0F\x7E\xC0\x48\x83\xC4\x28\xC3",
            False,
        ),
        (
            "st0_clob",
            # sub rsp, 0x28; fldz; call 0x140001100; fstp dword [rsp+0x20]; mov eax, [rsp+0x20]; add rsp, 0x28; ret
            b"\x48\x83\xEC\x28\xD9\xEE\xE8",
            b"\xD9\x5C\x24\x20\x8B\x44\x24\x20\x48\x83\xC4\x28\xC3",
            False,
        ),
        (
            "xmm6_pres",
            # sub rsp, 0x28; pxor xmm6, xmm6; call 0x140001100; movd eax, xmm6; add rsp, 0x28; ret
            b"\x48\x83\xEC\x28\x66\x0F\xEF\xF6\xE8",
            b"\x66\x0F\x7E\xF0\x48\x83\xC4\x28\xC3",
            True,
        ),
    ]
    for label, pre, post, expect_zero in cases_simd:
        text = bytearray(b"\xCC" * 0x200)
        rel = 0x100 - (len(pre) + 4)
        fn_bytes = pre + struct.pack("<i", rel) + post
        text[0 : len(fn_bytes)] = fn_bytes
        text[0x100:0x103] = b"\x31\xC0\xC3"
        pe = tmp_path / f"{label}.exe"
        pe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 64))
        proj = karyo.create(pe, tmp_path / f"{label}_ws", discover_functions=False)
        res = proj.explore_concolic(
            ConcolicConfig(
                entry_va=0x140001000,
                func_name=label,
                call_boundary=CallBoundarySpec(
                    internal_ranges=[(0x140001000, 0x140001040)],
                    callee_effects={0x140001100: CallEffect(symbol_name="ext_fn", arity=1)},
                ),
            )
        )
        ok, err = res.ir.verify()
        assert ok, err
        if expect_zero:
            assert "ret i64 0" in res.ir.text, f"{label} expected Win64 XMM6 preserved:\n{res.ir.text}"
        else:
            assert "ret i64 0" not in res.ir.text, f"{label} folded stale volatile register across call:\n{res.ir.text}"

    # (b) arity > 12 (14 args on Win64 and x86 stdcall) must not truncate to 4.
    text_14_64 = bytearray(b"\xCC" * 0x200)
    code_14_64 = b"\x48\x83\xEC\x78\xE8\xF7\x00\x00\x00\x48\x83\xC4\x78\xC3"
    text_14_64[0 : len(code_14_64)] = code_14_64
    text_14_64[0x100:0x101] = b"\xC3"
    pe_14_64 = tmp_path / "arity14_64.exe"
    pe_14_64.write_bytes(build_pe64_three_sections(bytes(text_14_64), b"\x00" * 64, b"\x00" * 64))
    proj_14_64 = karyo.create(pe_14_64, tmp_path / "arity14_64_ws", discover_functions=False)
    res_14_64 = proj_14_64.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="arity14_64_fn",
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x140001000, 0x140001040)],
                callee_effects={0x140001100: CallEffect(symbol_name="api14", arity=14)},
            ),
        )
    )
    m14_64 = re.search(r"declare i64 @api14\(([^)]*)\)", res_14_64.ir.text)
    assert m14_64 is not None and len(m14_64.group(1).split(",")) == 14, res_14_64.ir.text

    text_14_32 = bytearray(b"\xCC" * 0x200)
    code_14_32 = b"\xE8\xFB\x00\x00\x00\xC3"
    text_14_32[0 : len(code_14_32)] = code_14_32
    text_14_32[0x100:0x103] = b"\xC2\x38\x00"
    pe_14_32 = tmp_path / "arity14_32.exe"
    pe_14_32.write_bytes(_build_pe32_three_sections(bytes(text_14_32), b"\x00" * 64, b"\x00" * 64))
    proj_14_32 = karyo.create(pe_14_32, tmp_path / "arity14_32_ws", discover_functions=False)
    res_14_32 = proj_14_32.explore_concolic(
        ConcolicConfig(
            entry_va=0x401000,
            func_name="arity14_32_fn",
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x401000, 0x401040)],
                callee_effects={
                    0x401100: CallEffect(
                        symbol_name="api14_std", arity=14, calling_conv="stdcall", stdcall_pop_bytes=56
                    )
                },
            ),
        )
    )
    m14_32 = re.search(r"declare x86_stdcallcc i32 @api14_std\(([^)]*)\)", res_14_32.ir.text)
    assert m14_32 is not None and len(m14_32.group(1).split(",")) == 14, res_14_32.ir.text

    # (c) Non-stack arena with writable_image="unknown", Volatile overlay, and name="stack" collision.
    text_ar = bytearray(b"\xCC" * 0x100)
    # mov rax, [0x140003008]; ret  (48 A1 08 30 00 40 01 00 00 00 C3)
    code_ar = b"\x48\xA1" + struct.pack("<Q", 0x140003008) + b"\xC3"
    text_ar[0 : len(code_ar)] = code_ar
    data_ar = bytearray(0x80)
    struct.pack_into("<Q", data_ar, 0x08, 0x11223344)
    pe_ar = tmp_path / "arena_unk_vol.exe"
    pe_ar.write_bytes(build_pe64_three_sections(bytes(text_ar), b"\x00" * 64, bytes(data_ar)))
    proj_ar = karyo.create(pe_ar, tmp_path / "arena_unk_vol_ws", discover_functions=False)
    fn_ar = proj_ar.add_function(0x140001000, name="arena_read_fn", size_hint=len(code_ar))

    for mode_label, w_mode, vol in [
        ("wr_unk_vmctx", "unknown", False),
        ("vol_vmctx", "file", True),
        ("named_stack", "file", False),
    ]:
        ov_ar = proj_ar.overlay.clone()
        if vol:
            ov_ar.mark_volatile(0x140003008, 8, label="mmio_slot")
        ar_name = "stack" if mode_label == "named_stack" else "vmctx"
        res_ar = proj_ar.explore_concolic(
            ConcolicConfig(
                entry_va=0x140001000,
                func_name=f"read_{mode_label}",
                memory=karyo.ConcolicMemorySpec(
                    writable_image=w_mode,
                    arenas=[karyo.MemoryArena(ar_name, 0x140003000, 0x40)],
                ),
            ),
            overlay=ov_ar,
        )
        ok_ar, err_ar = res_ar.ir.verify()
        assert ok_ar, err_ar
        if mode_label == "named_stack":
            assert f"ret i64 {0x11223344}" in res_ar.ir.text, (
                f"Arena literally named 'stack' skipped overlay init:\n{res_ar.ir.text}"
            )
        else:
            assert f"ret i64 {0x11223344}" not in res_ar.ir.text, (
                f"{mode_label} folded mutable/volatile arena byte to stale constant:\n{res_ar.ir.text}"
            )
            diff_ar = fn_ar.verify_by_emulation(
                res_ar.ir,
                inputs=[karyo.InputCase(mem={0x140003008: struct.pack("<Q", 0x99887766)})],
            )
            assert diff_ar.passed, f"{mode_label} failed Unicorn parity:\n{diff_ar}\n{res_ar.ir.text}"

    # (d) x86 entry ABI: fastcall register args (ECX, EDX, [esp+4]; ret 4) and stdcall ([esp+4], [esp+8]; ret 8).
    # Fastcall: mov eax, ecx; add eax, edx; add eax, [esp+4]; ret 4
    text_fc = bytearray(b"\xCC" * 0x100)
    code_fc = b"\x89\xC8\x01\xD0\x03\x44\x24\x04\xC2\x04\x00"
    text_fc[0 : len(code_fc)] = code_fc
    pe_fc = tmp_path / "x86_entry_fc.exe"
    pe_fc.write_bytes(_build_pe32_three_sections(bytes(text_fc), b"\x00" * 64, b"\x00" * 64))
    proj_fc = karyo.create(pe_fc, tmp_path / "x86_entry_fc_ws", discover_functions=False)
    fn_fc = proj_fc.add_function(0x401000, name="entry_fc", size_hint=len(code_fc))
    res_fc = proj_fc.explore_concolic(
        ConcolicConfig(entry_va=0x401000, func_name="entry_fc", num_args=3)
    )
    ok_fc, err_fc = res_fc.ir.verify()
    assert ok_fc, err_fc
    assert "x86_fastcallcc" in res_fc.ir.text, res_fc.ir.text
    diff_fc = fn_fc.verify_by_emulation(
        res_fc.ir,
        inputs=[karyo.InputCase(regs={"ecx": 100, "edx": 200}, stack_args=[7])],
    )
    assert diff_fc.passed, f"x86 entry fastcall failed Unicorn parity:\n{diff_fc}\n{res_fc.ir.text}"

    # Stdcall: mov eax, [esp+4]; add eax, [esp+8]; ret 8
    text_sc = bytearray(b"\xCC" * 0x100)
    code_sc = b"\x8B\x44\x24\x04\x03\x44\x24\x08\xC2\x08\x00"
    text_sc[0 : len(code_sc)] = code_sc
    pe_sc = tmp_path / "x86_entry_sc.exe"
    pe_sc.write_bytes(_build_pe32_three_sections(bytes(text_sc), b"\x00" * 64, b"\x00" * 64))
    proj_sc = karyo.create(pe_sc, tmp_path / "x86_entry_sc_ws", discover_functions=False)
    fn_sc = proj_sc.add_function(0x401000, name="entry_sc", size_hint=len(code_sc))
    res_sc = proj_sc.explore_concolic(
        ConcolicConfig(entry_va=0x401000, func_name="entry_sc", num_args=0)
    )
    ok_sc, err_sc = res_sc.ir.verify()
    assert ok_sc, err_sc
    assert "x86_stdcallcc" in res_sc.ir.text, res_sc.ir.text
    diff_sc = fn_sc.verify_by_emulation(
        res_sc.ir,
        inputs=[karyo.InputCase(args=[10, 20])],
    )
    assert diff_sc.passed, f"x86 entry stdcall failed Unicorn parity:\n{diff_sc}\n{res_sc.ir.text}"
