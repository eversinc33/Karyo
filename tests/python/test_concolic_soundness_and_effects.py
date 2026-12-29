"""Regression tests for ConcolicExplorer soundness, CallEffect, SecurityCookie, and diagnostics."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import karyo
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def _build_pe64_with_load_config_cookie(
    text_code: bytes,
    cookie_value: int = 0x00002B992DDFA232,
) -> bytes:
    """Minimal PE32+ with IMAGE_LOAD_CONFIG_DIRECTORY64 pointing SecurityCookie into `.data`."""
    rdata = bytearray(0x200)
    # IMAGE_LOAD_CONFIG_DIRECTORY64 at .rdata+0 (0x140002000):
    #   +0x00: Size (u32) = 0x70
    #   +0x58: SecurityCookie VA (u64) = 0x140003000 (.data+0)
    struct.pack_into("<I", rdata, 0x00, 0x70)
    struct.pack_into("<Q", rdata, 0x58, 0x140003000)

    data = bytearray(0x200)
    struct.pack_into("<Q", data, 0x00, cookie_value)
    struct.pack_into("<Q", data, 0x10, 0x1122334455667788)

    pe = bytearray(build_pe64_three_sections(text_code, bytes(rdata), bytes(data)))
    # Locate OptionalHeader DataDirectory[10] (LOAD_CONFIG_TABLE)
    e_lfanew = struct.unpack_from("<I", pe, 0x3C)[0]
    opt_off = e_lfanew + 4 + 20
    dd_off = opt_off + 112
    struct.pack_into("<II", pe, dd_off + 10 * 8, 0x2000, 0x70)
    return bytes(pe)


def test_triple_xor_swap_preserves_concrete_rsp_with_symbolic_entry_regs(tmp_path: Path) -> None:
    """`X ^ (A ^ X)` cancellation keeps `[rsp]` concrete even when `rbx` starts symbolic."""
    # sub rsp, 0x10
    # mov [rsp], rbx            ; rbx is symbolic under default initial_reg_policy="symbolic"
    # mov rax, 0x5000000FFFF8   ; concrete stack slot holding 0x42
    # mov qword ptr [rax], 0x42
    # xor rax, [rsp]            ; rax = A ^ X
    # xor [rsp], rax            ; [rsp] = X ^ (A ^ X) -> folds online to A!
    # xor rax, [rsp]
    # mov rcx, [rsp]            ; concrete A
    # mov rax, [rcx]            ; folds to 0x42!
    # add rsp, 0x10
    # ret
    code = (
        b"\x48\x83\xEC\x10"
        b"\x48\x89\x1C\x24"
        b"\x48\xB8" + struct.pack("<Q", 0x5000000FFFF8)
        + b"\x48\xC7\x00\x42\x00\x00\x00"
        b"\x48\x33\x04\x24"
        b"\x48\x31\x04\x24"
        b"\x48\x33\x04\x24"
        b"\x48\x8B\x0C\x24"
        b"\x48\x8B\x01"
        b"\x48\x83\xC4\x10"
        b"\xC3"
    )
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "xor_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        node_key=karyo.NodeKeySpec(track_rsp_always=True),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert res.vm_exits == 1
    assert res.first_rsp_lost_va is None
    assert "ret i64 66" in res.ir.text


def test_concrete_loop_exceeding_64_iters_completes_without_tieback(tmp_path: Path) -> None:
    """Concrete loops > 64 iterations run under `max_concrete_loop_iters` instead of tying to split 0."""
    # xor eax, eax; mov ecx, 200; L: add eax, 3; dec ecx; jnz L; ret -> 600
    code = (
        b"\x31\xC0"
        b"\xB9\xC8\x00\x00\x00"
        b"\x83\xC0\x03"
        b"\xFF\xC9"
        b"\x75\xF9"
        b"\xC3"
    )
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "loop_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        node_key=karyo.NodeKeySpec(dispatcher_ranges=[(0x140001000, 0x140001100)]),
        budgets=karyo.ConcolicBudgetSpec(max_node_splits=64, max_concrete_loop_iters=512),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert res.vm_exits == 1
    assert res.split_cap_hits == 0
    assert "ret i64 600" in res.ir.text
    assert len(res.places) > 0
    assert len(res.edges) > 0


def test_security_cookie_volatile_fastfail_and_symbolic_store_invalidation(tmp_path: Path) -> None:
    """LoadConfig SecurityCookie defaults to Volatile; `int 29h` emits noreturn fastfail;
    symbolic-address stores invalidate path-local `mem_ov` stores."""
    # Entry at 0x140001000:
    #   mov rax, [0x140003000]   ; SecurityCookie (auto-Volatile -> NOT folded!)
    #   cmp rax, rcx             ; symbolic check
    #   je ok
    #   mov ecx, 6
    #   int 0x29                 ; __fastfail(6) -> noreturn!
    #   mov eax, 0xDEAD          ; unreachable garbage after int 29h
    #   ret
    # ok:
    #   mov rdx, 0x140003010
    #   mov qword ptr [rdx], 7   ; concrete store into .data+0x10 (cached in mem_ov)
    #   mov qword ptr [r8], 9    ; symbolic-address store -> must invalidate mem_ov[.data+0x10]!
    #   mov rax, [rdx]           ; must NOT fold to 7!
    #   ret
    code = (
        b"\x48\xA1" + struct.pack("<Q", 0x140003000)
        + b"\x48\x39\xC8"
        b"\x74\x0D"
        b"\xB9\x06\x00\x00\x00"
        b"\xCD\x29"
        b"\xB8\xAD\xDE\x00\x00"
        b"\xC3"
        b"\x48\xBA" + struct.pack("<Q", 0x140003010)
        + b"\x48\xC7\x02\x07\x00\x00\x00"
        b"\x49\xC7\x00\x09\x00\x00\x00"
        b"\x48\x8B\x02"
        b"\xC3"
    )
    pe_path = tmp_path / "cookie.sys"
    pe_path.write_bytes(_build_pe64_with_load_config_cookie(code))
    proj = karyo.create(pe_path, tmp_path / "cookie_ws")
    assert proj.security_cookie_va == 0x140003000

    res = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000))
    ok, err = res.ir.verify()
    assert ok, err
    assert res.fastfails == 1
    assert res.vm_exits == 1
    ir_txt = res.ir.text
    assert "@karyo.intrinsic.fastfail" in ir_txt
    assert "57005" not in ir_txt  # 0xDEAD after int 29h was never explored
    assert "ret i64 7" not in ir_txt  # symbolic store [r8]=9 invalidated mem_ov[0x140003010]=7!


def test_call_effect_and_auto_resolved_custom_symbols_in_pe_patcher(tmp_path: Path) -> None:
    """`CallEffect` clobbers specified arena ranges and auto-binds custom symbol VAs for `patch_binary`."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   mov rax, 0x140003080 (arena slot)
    #   mov qword ptr [rax], 0x11
    #   call 0x140001100 (callee that mutates arena slot [0x140003080])
    #   mov rax, 0x140003080
    #   mov rax, [rax]     -> must NOT fold to 0x11 because CallEffect clobbered [0x140003080, 8]!
    #   ret
    entry = (
        b"\x48\xB8" + struct.pack("<Q", 0x140003080)
        + b"\x48\xC7\x00\x11\x00\x00\x00"
        b"\xE8\xEA\x00\x00\x00"  # 0x140001000 + 22 + 0xEA = 0x140001100
        b"\x48\xB8" + struct.pack("<Q", 0x140003080)
        + b"\x48\x8B\x00"
        b"\xC3"
    )
    text[0 : len(entry)] = entry
    # 0x140001100: mov rax, 0x140003080; mov qword ptr [rax], 0x99; xor eax, eax; ret
    callee = (
        b"\x48\xB8" + struct.pack("<Q", 0x140003080)
        + b"\x48\xC7\x00\x99\x00\x00\x00"
        b"\x31\xC0\xC3"
    )
    text[0x100 : 0x100 + len(callee)] = callee

    pe_path = tmp_path / "calleff.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "calleff_ws")

    def on_call(_state: karyo.ConcolicStateProxy, target_va: int):
        if target_va == 0x140001100:
            return karyo.CallEffect(
                symbol_name="custom_vm_helper",
                arity=2,
                clobber_ranges=[(0x140003080, 8)],
            )
        return None

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        memory=karyo.ConcolicMemorySpec(arenas=[karyo.MemoryArena("vmctx", 0x140003000, 0x100)]),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            custom_call_fn=on_call,
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert "ret i64 17" not in res.ir.text  # 0x11 was invalidated across CallEffect!
    assert res.ir.extern_symbols.get("custom_vm_helper") == 0x140001100
    assert 0x140001100 in res.ir.external_call_targets

    # Patch binary WITHOUT passing `extra_symbols`: `!karyo.extern_syms` resolves `custom_vm_helper`!
    out_pe = tmp_path / "calleff_patched.exe"
    rep = proj.patch_binary(out_pe, [res.ir])
    assert rep.karyo_section_size > 0


def test_concolic_resume_from_incremental_force_succ(tmp_path: Path) -> None:
    """`explore_concolic(..., resume_from=prev)` expands new `force_succ` cases incrementally without
    re-emitting prefix nodes and rejects reusing an already-consumed session."""
    buf = bytearray(b"\xCC" * 0x300)
    # 0x140001000: mov rax, rcx; jmp rax (5 bytes)
    buf[0x000:0x005] = b"\x48\x89\xC8\xFF\xE0"
    # 0x140001100: mov eax, 0xAA; ret
    buf[0x100:0x106] = b"\xB8\xAA\x00\x00\x00\xC3"
    # 0x140001200: mov eax, 0xBB; ret
    buf[0x200:0x206] = b"\xB8\xBB\x00\x00\x00\xC3"

    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(buf), tmp_path / "res_inc_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        node_key=karyo.NodeKeySpec(dispatcher_ranges=[(0x140001000, 0x140001020)]),
    )
    res1 = proj.explore_concolic(cfg)
    assert res1.nodes_emitted == 1
    assert res1.vm_exits == 0
    assert any(u.block_va == 0x140001000 and u.kind == "jump_indirect" for u in res1.unresolved_sites)

    assert len(res1.jump_indirect_sites) == 1
    assert res1.jump_indirect_sites[0].insn_va == 0x140001003
    assert res1.jump_indirect_sites[0].block_va == 0x140001000
    assert res1.jump_indirect_sites[0].xfer_kind == "jmp"

    # Round 2: force first case 0x140001100 -> only 1 additional node emitted!
    cfg.call_boundary.force_succ[0x140001003] = [0x140001100]
    res2 = res1.resume(config=cfg)
    ok, err = res2.ir.verify()
    assert ok, err
    assert res2.nodes_emitted == 2
    assert res2.vm_exits == 1
    assert "170" in res2.ir.text  # 0xAA

    # Consumed session cannot be resumed a second time
    import pytest

    with pytest.raises(ValueError, match="consumed"):
        res1.resume(config=cfg)

    # Round 3: append second case 0x140001200 -> SwitchInst expanded in-place, only 1 new node emitted!
    cfg.call_boundary.force_succ[0x140001003] = [0x140001100, 0x140001200]
    res3 = res2.resume(config=cfg)
    ok, err = res3.ir.verify()
    assert ok, err
    assert res3.nodes_emitted == 3
    assert res3.vm_exits == 2
    assert "170" in res3.ir.text and "187" in res3.ir.text


def test_concolic_resume_from_post_pass_folded_tail_call(tmp_path: Path) -> None:
    """`explore_concolic(..., resume_from=prev, resume_ir=...)` harvests indirect tail-call targets
    folded by post-exploration passes and continues into stage 2."""
    buf = bytearray(b"\xCC" * 0x300)
    # 0x140001000 (outside dispatcher_ranges, [RSP] == sentinel_va):
    #   mov rax, rdx; jmp rax -> emits speculative indirect tail-call `call i64 %fn_ptr(...)` + `ret`
    buf[0x000:0x005] = b"\x48\x89\xD0\xFF\xE0"
    # 0x140001180: lea rax, [rcx + 0x42]; ret
    buf[0x180:0x185] = b"\x48\x8D\x41\x42\xC3"

    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(buf), tmp_path / "res_tail_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=karyo.CallBoundarySpec(speculative_indirect_tail_calls=True),
    )
    res1 = proj.explore_concolic(cfg)
    assert res1.nodes_emitted == 1
    assert res1.external_calls == 1
    assert any(u.kind == "call_indirect" for u in res1.unresolved_sites)

    # Simulate a custom post-exploration deobfuscation pass folding `%rdx` target to `0x140001180`
    folded_txt = res1.ir.text.replace(
        "inttoptr i64 %rdx to ptr", f"inttoptr i64 {0x140001180} to ptr"
    )
    folded_ir = karyo.LiftedIR.from_ir(folded_txt, arch="x86_64", entry_va=0x140001000, project=proj)

    res2 = res1.resume(resume_ir=folded_ir)
    ok, err = res2.ir.verify()
    assert ok, err
    assert res2.nodes_emitted == 2
    assert res2.external_calls == 0
    assert res2.vm_exits == 1
    assert res2.unresolved_sites == ()
    assert "add i64 %rcx, 66" in res2.ir.text


def test_xmm_16byte_movups_preserves_partial_concrete_slot(tmp_path: Path) -> None:
    """Copying a 16-byte frame slice `[sym_qword, concrete_va]` via `movups xmm0` preserves
    byte-level concreteness of `concrete_va` during single-pass exploration."""
    buf = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   sub rsp, 0x40
    #   mov [rsp], rcx                    ; [rsp+0x00..0x07] = symbolic rcx
    #   mov rax, 0x140001100
    #   mov [rsp+0x08], rax               ; [rsp+0x08..0x0F] = concrete 0x140001100
    #   movups xmm0, [rsp]                ; 16-byte mixed sym+concrete load
    #   movups [rsp+0x20], xmm0           ; 16-byte mixed sym+concrete store
    #   mov rdx, [rsp+0x20]               ; symbolic rcx
    #   mov rax, [rsp+0x28]               ; concrete 0x140001100!
    #   add rsp, 0x40
    #   jmp rax
    entry = (
        b"\x48\x83\xEC\x40"
        b"\x48\x89\x0C\x24"
        b"\x48\xB8" + struct.pack("<Q", 0x140001100)
        + b"\x48\x89\x44\x24\x08"
        b"\x0F\x10\x04\x24"
        b"\x0F\x11\x44\x24\x20"
        b"\x48\x8B\x54\x24\x20"
        b"\x48\x8B\x44\x24\x28"
        b"\x48\x83\xC4\x40"
        b"\xFF\xE0"
    )
    buf[0x000 : len(entry)] = entry
    # 0x140001100: lea rax, [rdx + 5]; ret
    buf[0x100:0x105] = b"\x48\x8D\x42\x05\xC3"

    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(buf), tmp_path / "xmm_partial_ws")
    # Even with optimize=False (zero SMT/clone passes), `mov rax, [rsp+0x28]` must be concrete online!
    res_raw = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    assert res_raw.vm_exits == 1
    assert res_raw.unresolved_sites == ()
    assert res_raw.nodes_emitted == 2

    res_opt = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000))
    ok, err = res_opt.ir.verify()
    assert ok, err
    assert "add i64 %rcx, 5" in res_opt.ir.text


def test_folded_constant_indirect_call_resolves_to_extern_symbol(tmp_path: Path) -> None:
    """Indirect `call reg` whose MBA-obfuscated target folds to a constant VA during post-exploration
    optimization is resolved to a named external symbol (`!karyo.extern_syms`) with exact arity."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x38
    #   mov qword ptr [rsp+0x28], 0xDEAD  ; dirty stack slot that inflates inferred indirect arity
    #   ; compute MBA zero: ((rcx ^ rdx) + 2*(rcx & rdx)) - (rcx + rdx) == 0
    #   mov rax, rcx
    #   xor rax, rdx
    #   mov r8, rcx
    #   and r8, rdx
    #   lea rax, [rax + r8*2]
    #   sub rax, rcx
    #   sub rax, rdx
    #   mov r9, 0x140001100
    #   add rax, r9
    #   call rax                          ; symbolic at step time -> folds to 0x140001100 in opt!
    #   add rsp, 0x38
    #   ret
    entry = (
        b"\x48\x83\xEC\x38"
        b"\x48\xC7\x44\x24\x28\xAD\xDE\x00\x00"
        b"\x48\x89\xC8"
        b"\x48\x31\xD0"
        b"\x49\x89\xC8"
        b"\x49\x21\xD0"
        b"\x4A\x8D\x04\x40"
        b"\x48\x29\xC8"
        b"\x48\x29\xD0"
        b"\x49\xB9" + struct.pack("<Q", 0x140001100)
        + b"\x4C\x01\xC8"
        b"\xFF\xD0"
        b"\x48\x83\xC4\x38"
        b"\xC3"
    )
    text[0 : len(entry)] = entry
    # 0x140001100: lea rax, [rcx + rdx + 7]; ret
    callee = b"\x48\x8D\x44\x11\x07\xC3"
    text[0x100 : 0x100 + len(callee)] = callee

    pe_path = tmp_path / "indcall_fold.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "indcall_fold_ws")

    def on_call(_state: karyo.ConcolicStateProxy, target_va: int):
        if target_va == 0x140001100:
            return ("sub_140001100", 2)
        return None

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=2,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            custom_call_fn=on_call,
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    ir_txt = res.ir.text
    assert "inttoptr (i64 5368713472 to ptr)" not in ir_txt
    assert "@sub_140001100(i64 %rcx, i64 %rdx)" in ir_txt
    assert res.ir.extern_symbols.get("sub_140001100") == 0x140001100

    out_pe = tmp_path / "indcall_fold_patched.exe"
    proj.patch_binary(out_pe, [res.ir])
    proj_patched = karyo.create(out_pe, tmp_path / "indcall_fold_ver_ws")
    emu = proj_patched.emulate(0x140001000, regs={"rcx": 10, "rdx": 25}, max_insns=500)
    assert emu.final_regs["rax"] == 42


def test_folded_sentinel_jump_indirect_is_stripped(tmp_path: Path) -> None:
    """When symbolic `rep movsb` invalidates concrete stack tracking before `ret`,
    post-optimization folding of `@karyo.jump_indirect(sentinel_va, ...)` must strip
    the dead sentinel call so patching produces an equivalent binary."""
    code = bytes.fromhex(
        "48 83 ec 40 48 89 0c 24 48 89 54 24 08 4c 89 44 24 10 4c 89 4c 24 18 "
        "48 89 4c 24 20 48 89 54 24 28 4c 89 44 24 30 4c 89 4c 24 38 48 89 c8 "
        "49 89 d2 4d 89 c3 48 39 d1 57 56 48 8d 7c 24 10 48 8d 74 24 30 48 83 "
        "e1 0f fc f3 a4 5e 5f 48 29 c9 d1 f8 83 c9 03 99 f7 f9 57 48 8d 7c 24 "
        "08 48 83 e1 0f fc f3 aa 5f 48 31 c8 48 01 d0 4c 31 c0 4c 01 c8 4c 31 "
        "d0 4c 01 d8 48 33 04 24 48 03 44 24 10 48 83 c4 40 c3"
    )
    text = bytearray(0x200)
    text[: len(code)] = code

    pe_path = tmp_path / "sentinel_fold.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "sentinel_fold_ws")

    cfg = karyo.ConcolicConfig(entry_va=0x140001000, num_args=4)
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert "karyo.jump_indirect" not in res.ir.text
    assert not res.unresolved_sites
    assert not res.jump_indirect_sites
    assert res.vm_exits >= 1

    out_pe = tmp_path / "sentinel_fold_patched.exe"
    proj.patch_binary(out_pe, [res.ir])
    proj_patched = karyo.create(out_pe, tmp_path / "sentinel_fold_ver_ws")

    test_vectors = [
        {"rcx": 0x0, "rdx": 0x1, "r8": 0x2, "r9": 0x3},
        {"rcx": 0x123456789ABCDEF5, "rdx": 0xCAFEBABE, "r8": 0x1122334455667788, "r9": 0xFEDCBA9876543210},
        {"rcx": 0xFFFFFFFFFFFFFFFE, "rdx": 0x7FFFFFFFFFFFFFFF, "r8": 0x8000000000000000, "r9": 0x42},
    ]
    for regs in test_vectors:
        orig = proj.emulate(0x140001000, regs=regs, max_insns=5000)
        patched = proj_patched.emulate(0x140001000, regs=regs, max_insns=5000)
        assert orig.halted_cleanly
        assert patched.halted_cleanly
        assert patched.final_regs["rax"] == orig.final_regs["rax"]


def test_rep_stosb_on_stack_frame_aliases_concrete_stack_loads(tmp_path: Path) -> None:
    """Symbolic-count `rep stosb` targeting the local stack frame must alias concrete
    stack loads (`[rsp+6]`, `[rsp]`) so Round-1 SROA never folds stale pre-loop values."""
    code = bytes.fromhex(
        "48 83 ec 40 48 89 0c 24 48 89 54 24 08 4c 89 44 24 10 4c 89 4c 24 18 "
        "48 89 4c 24 20 48 89 54 24 28 4c 89 44 24 30 4c 89 4c 24 38 48 89 c8 "
        "49 89 d2 4d 89 c3 48 39 d1 57 48 8d 7c 24 08 48 83 e1 0f fc f3 aa 5f "
        "48 39 d0 7b 0e 03 44 24 06 0f ba e0 0b 49 83 fa 80 eb 05 66 33 4c 24 "
        "06 d3 ca 49 ba 08 30 00 40 01 00 00 00 49 33 02 49 01 12 4d 8b 1a 4c "
        "31 d8 48 31 c8 48 01 d0 4c 31 c0 4c 01 c8 4c 31 d0 4c 01 d8 48 33 04 "
        "24 48 03 44 24 10 48 83 c4 40 c3"
    )
    text = bytearray(0x200)
    text[: len(code)] = code
    data_init = bytes((i * 37 + 11) & 0xFF for i in range(64))

    pe_path = tmp_path / "rep_stosb_stack_alias.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, data_init + b"\x00" * (0x200 - 64)))
    proj = karyo.create(pe_path, tmp_path / "rep_stosb_stack_alias_ws")

    cfg = karyo.ConcolicConfig(entry_va=0x140001000, num_args=4)
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err

    out_pe = tmp_path / "rep_stosb_stack_alias_patched.exe"
    proj.patch_binary(out_pe, [res.ir])
    proj_patched = karyo.create(out_pe, tmp_path / "rep_stosb_stack_alias_ver_ws")

    test_vectors = [
        {"rcx": 0x1122334455667700, "rdx": 0x1122334455667701, "r8": 0x2, "r9": 0x3},
        {"rcx": 0x1122334455667701, "rdx": 0xAABBCCDDEEFF0011, "r8": 0x4, "r9": 0x5},
        {"rcx": 0x1122334455667707, "rdx": 0x123456789ABCDEF0, "r8": 0x6, "r9": 0x7},
        {"rcx": 0xFEDCBA987654320A, "rdx": 0xCAFEBABE1337BEEF, "r8": 0x1122334455667788, "r9": 0x99},
        {"rcx": 0x55AA33CC11EE770F, "rdx": 0x8000000000000001, "r8": 0x42, "r9": 0x84},
    ]
    for regs in test_vectors:
        orig = proj.emulate(0x140001000, regs=regs, max_insns=5000, snapshot_ranges=[(0x140003000, 64)])
        patched = proj_patched.emulate(0x140001000, regs=regs, max_insns=5000, snapshot_ranges=[(0x140003000, 64)])
        assert orig.halted_cleanly
        assert patched.halted_cleanly
        assert patched.final_regs["rax"] == orig.final_regs["rax"]
        assert patched.snapshots[0x140003000] == orig.snapshots[0x140003000]


def test_rep_stosb_on_const_initialized_stack_invalidates_concrete_overlay(tmp_path: Path) -> None:
    """When concrete constants are stored to the stack before a symbolic-count `rep stosb`,
    concolic exploration must invalidate concrete stack overlay bytes instead of folding stale constants."""
    # sub rsp, 0x20
    # mov rax, 0x1122334455667788
    # mov [rsp], rax
    # mov [rsp+8], rax
    # mov rax, rdx          ; fill byte al = dl
    # lea rdi, [rsp]
    # and rcx, 0x0f
    # cld
    # rep stosb
    # mov rax, [rsp+4]
    # add rsp, 0x20
    # ret
    code = bytes.fromhex(
        "48 83 ec 20 "
        "48 b8 88 77 66 55 44 33 22 11 "
        "48 89 04 24 "
        "48 89 44 24 08 "
        "48 89 d0 "
        "48 8d 3c 24 "
        "48 83 e1 0f "
        "fc f3 aa "
        "48 8b 44 24 04 "
        "48 83 c4 20 "
        "c3"
    )
    text = bytearray(0x200)
    text[: len(code)] = code

    pe_path = tmp_path / "rep_stosb_const_stack.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "rep_stosb_const_stack_ws")

    cfg = karyo.ConcolicConfig(entry_va=0x140001000, num_args=2)
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err

    out_pe = tmp_path / "rep_stosb_const_stack_patched.exe"
    proj.patch_binary(out_pe, [res.ir])
    proj_patched = karyo.create(out_pe, tmp_path / "rep_stosb_const_stack_ver_ws")

    for count in (0, 1, 4, 7, 10, 15):
        regs = {"rcx": count, "rdx": 0xAB}
        orig = proj.emulate(0x140001000, regs=regs, max_insns=5000)
        patched = proj_patched.emulate(0x140001000, regs=regs, max_insns=5000)
        assert orig.halted_cleanly
        assert patched.halted_cleanly
        assert patched.final_regs["rax"] == orig.final_regs["rax"], f"mismatch for count={count}"


def test_cap_leaf_unexplored_is_noreturn_unreachable_and_rejected_by_codegen(tmp_path: Path) -> None:
    """Cap leaves must emit a noreturn `@karyo.intrinsic.unexplored` + `unreachable` (never `ret 0`),
    must survive `-O2` / `dce,adce,simplifycfg`, and must be rejected by COFF codegen and PE patching."""
    # Entry at 0x140001000:
    #   test rcx, rcx        ; 48 85 C9           (3 -> 0x1003)
    #   jz fast_ret          ; 74 0F              (2 -> 0x1005, target 0x1014)
    #   xor eax, eax         ; 31 C0              (2 -> 0x1007)
    #   mov edx, 20          ; BA 14 00 00 00     (5 -> 0x100C)
    # L (0x14000100c):
    #   add eax, 3           ; 83 C0 03           (3 -> 0x100F)
    #   dec edx              ; FF CA              (2 -> 0x1011)
    #   jnz L                ; 75 F9              (2 -> 0x1013)
    #   ret                  ; C3                 (1 -> 0x1014)
    # fast_ret (0x140001014):
    #   mov eax, 42          ; B8 2A 00 00 00
    #   ret                  ; C3
    code = (
        b"\x48\x85\xC9"
        b"\x74\x0F"
        b"\x31\xC0"
        b"\xBA\x14\x00\x00\x00"
        b"\x83\xC0\x03"
        b"\xFF\xCA"
        b"\x75\xF9"
        b"\xC3"
        b"\xB8\x2A\x00\x00\x00"
        b"\xC3"
    )
    text = bytearray(0x200)
    text[: len(code)] = code

    pe_path = tmp_path / "split_cap.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "split_cap_ws")

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        budgets=karyo.ConcolicBudgetSpec(max_node_revisits=0),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert res.revisit_cap_hits >= 1
    assert any(u.kind == "revisit_cap" for u in res.unresolved_sites), (
        f"Expected revisit_cap leaf in unresolved_sites, got {res.unresolved_sites}"
    )

    # Run aggressive LLVM optimization passes to prove the marker cannot be DCE'd into `ret 0`
    res.ir.run_passes("default<O2>")
    res.ir.run_passes("function(dce,adce,simplifycfg)")
    ir_txt = res.ir.text
    assert "@karyo.intrinsic.unexplored" in ir_txt, f"Marker was deleted by LLVM opt:\n{ir_txt}"
    assert "noreturn" in ir_txt, f"Expected noreturn attribute on unexplored marker:\n{ir_txt}"
    assert "unreachable" in ir_txt, f"Expected unreachable terminator after unexplored marker:\n{ir_txt}"
    assert "ret i64 0" not in ir_txt, f"Cap leaf silently turned into ret 0:\n{ir_txt}"

    # Downstream codegen and PE patching must refuse incomplete IR containing unexplored leaves
    with pytest.raises(RuntimeError, match="karyo\\.intrinsic\\.unexplored"):
        res.ir.emit_coff()
    with pytest.raises(RuntimeError, match="karyo\\.intrinsic\\.unexplored"):
        proj.patch_binary(tmp_path / "split_cap_patched.exe", [res.ir])


def test_max_nodes_truncation_records_all_dropped_nodes_and_seals_with_unexplored(tmp_path: Path) -> None:
    """When `max_nodes` truncates exploration with multiple pending worklist nodes, ALL dropped
    nodes must be recorded in `unresolved_sites`, pending edges must be sealed with noreturn
    `@karyo.intrinsic.unexplored` + `unreachable` (never `ret 0`), and resuming with a higher
    cap must complete cleanly and allow patching."""
    # Entry at 0x140001000:
    #   test rcx, 1          ; 48 F7 C1 01 00 00 00  (7 bytes -> next 0x140001007)
    #   jnz branch_b         ; 75 07                 (2 bytes -> fallthrough 0x140001009, target 0x140001010)
    # branch_a (0x140001009):
    #   mov eax, 11          ; B8 0B 00 00 00
    #   ret                  ; C3
    #   nop                  ; 90
    # branch_b (0x140001010):
    #   mov eax, 22          ; B8 16 00 00 00
    #   ret                  ; C3
    code = (
        b"\x48\xF7\xC1\x01\x00\x00\x00"
        b"\x75\x07"
        b"\xB8\x0B\x00\x00\x00\xC3\x90"
        b"\xB8\x16\x00\x00\x00\xC3"
    )
    text = bytearray(0x200)
    text[: len(code)] = code

    pe_path = tmp_path / "max_nodes.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "max_nodes_ws")

    cfg_trunc = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        budgets=karyo.ConcolicBudgetSpec(max_nodes=1),
    )
    res_trunc = proj.explore_concolic(cfg_trunc)
    ok, err = res_trunc.ir.verify()
    assert ok, err
    assert res_trunc.max_nodes_hits >= 1

    dropped = [u for u in res_trunc.unresolved_sites if u.kind == "max_nodes_cap"]
    dropped_vas = {u.block_va for u in dropped}
    assert {0x140001009, 0x140001010}.issubset(dropped_vas), (
        f"Expected both truncated branches in unresolved_sites, got {dropped}"
    )

    res_trunc.ir.run_passes("default<O2>")
    ir_txt = res_trunc.ir.text
    assert "@karyo.intrinsic.unexplored" in ir_txt, f"Truncated leaves missing unexplored marker:\n{ir_txt}"
    assert "unreachable" in ir_txt, f"Expected unreachable terminator for truncated leaves:\n{ir_txt}"
    assert "ret i64 0" not in ir_txt, f"Truncated leaf silently turned into ret 0:\n{ir_txt}"

    with pytest.raises(RuntimeError, match="karyo\\.intrinsic\\.unexplored"):
        res_trunc.ir.emit_coff()
    with pytest.raises(RuntimeError, match="karyo\\.intrinsic\\.unexplored"):
        proj.patch_binary(tmp_path / "max_nodes_trunc_patched.exe", [res_trunc.ir])

    # Resuming with a sufficient `max_nodes` cap must complete both branches cleanly
    cfg_full = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        budgets=karyo.ConcolicBudgetSpec(max_nodes=16),
    )
    res_full = res_trunc.resume(config=cfg_full)
    ok2, err2 = res_full.ir.verify()
    assert ok2, err2
    assert not any(u.kind == "max_nodes_cap" for u in res_full.unresolved_sites)
    assert "@karyo.intrinsic.unexplored" not in res_full.ir.text

    out_pe = tmp_path / "max_nodes_full_patched.exe"
    proj.patch_binary(out_pe, [res_full.ir])
    proj_patched = karyo.create(out_pe, tmp_path / "max_nodes_full_ver_ws")
    assert proj_patched.emulate(0x140001000, regs={"rcx": 0}, max_insns=200).final_regs["rax"] == 11
    assert proj_patched.emulate(0x140001000, regs={"rcx": 1}, max_insns=200).final_regs["rax"] == 22


def test_call_clobbered_reg_does_not_fold_to_constant_or_collapse_indirect_jump(tmp_path: Path) -> None:
    """Call-clobbered volatile registers must use an opaque intrinsic (not `freeze poison`) so
    clone optimization cannot fold them to concrete constants and fabricate closed target sets."""

    def ext_hook(_state: karyo.ConcolicStateProxy, target_va: int):
        if target_va == 0x140001100:
            return karyo.CallEffect(symbol_name="ext_clobber_callee", arity=0)
        return None

    # Case 1: external call clobbers r10, then `rax = target_a + r10; jmp rax`.
    # r10 is arbitrary after the call, so `jmp rax` must stay unresolved (never collapse to target_a).
    text1 = bytearray(b"\xCC" * 0x200)
    entry1 = (
        b"\x48\x83\xEC\x28"  # sub rsp, 0x28
        b"\xE8\xF7\x00\x00\x00"  # call 0x140001100
        b"\x48\xB8" + struct.pack("<Q", 0x140001040)  # mov rax, 0x140001040
        + b"\x4C\x01\xD0"  # add rax, r10
        b"\xFF\xE0"  # jmp rax
    )
    text1[0 : len(entry1)] = entry1
    text1[0x40 : 0x4A] = b"\xB8\x11\x11\x00\x00\x48\x83\xC4\x28\xC3"  # mov eax, 0x1111; add rsp, 0x28; ret
    text1[0x100 : 0x103] = b"\x31\xC0\xC3"  # xor eax, eax; ret

    pe1 = tmp_path / "clobber_unbounded.exe"
    pe1.write_bytes(build_pe64_three_sections(bytes(text1), b"\x00" * 64, b"\x00" * 0x200))
    proj1 = karyo.create(pe1, tmp_path / "clobber_unbounded_ws")
    cfg1 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080, custom_call_fn=ext_hook
        ),
    )
    res1 = proj1.explore_concolic(cfg1)
    ok, err = res1.ir.verify()
    assert ok, err
    ir1 = res1.ir.text
    assert "freeze" not in ir1, f"Clobbered register emitted `freeze poison`:\n{ir1}"
    assert "@karyo.jump_indirect" in ir1, f"Unbounded indirect jump on clobbered r10 collapsed:\n{ir1}"
    assert any(u.kind == "jump_indirect" for u in res1.unresolved_sites)
    assert "4369" not in ir1, f"Bogus target 0x1111 was spuriously devirtualized:\n{ir1}"
    assert 0x140001040 not in [va for tgts in res1.resolved_indirect.values() for va in tgts]

    # Case 2: external call clobbers r10, then 2-way `cmovne` dispatch based on `test r10, r10`.
    # Must preserve BOTH targets (0x140001050 and 0x140001060), never collapse to 1 via `freeze poison`.
    text2 = bytearray(b"\xCC" * 0x200)
    entry2 = (
        b"\x48\x83\xEC\x28"  # sub rsp, 0x28
        b"\xE8\xF7\x00\x00\x00"  # call 0x140001100
        b"\x48\xB8" + struct.pack("<Q", 0x140001050)  # mov rax, 0x140001050
        + b"\x48\xBA" + struct.pack("<Q", 0x140001060)  # mov rdx, 0x140001060
        + b"\x4D\x85\xD2"  # test r10, r10
        b"\x48\x0F\x45\xC2"  # cmovne rax, rdx
        b"\xFF\xE0"  # jmp rax
    )
    text2[0 : len(entry2)] = entry2
    text2[0x50 : 0x5A] = b"\xB8\xAA\x00\x00\x00\x48\x83\xC4\x28\xC3"  # mov eax, 0xAA (170); add rsp, 0x28; ret
    text2[0x60 : 0x6A] = b"\xB8\xBB\x00\x00\x00\x48\x83\xC4\x28\xC3"  # mov eax, 0xBB (187); add rsp, 0x28; ret
    text2[0x100 : 0x103] = b"\x31\xC0\xC3"  # xor eax, eax; ret

    pe2 = tmp_path / "clobber_twoway.exe"
    pe2.write_bytes(build_pe64_three_sections(bytes(text2), b"\x00" * 64, b"\x00" * 0x200))
    proj2 = karyo.create(pe2, tmp_path / "clobber_twoway_ws")
    cfg2 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080, custom_call_fn=ext_hook
        ),
    )
    res2 = proj2.explore_concolic(cfg2)
    ok, err = res2.ir.verify()
    assert ok, err
    ir2 = res2.ir.text
    assert "freeze" not in ir2, f"Clobbered register emitted `freeze poison`:\n{ir2}"
    assert "@karyo.intrinsic.clobber_reg" in ir2, f"Expected opaque clobber_reg intrinsic in IR:\n{ir2}"
    assert res2.vm_exits == 2, f"Expected both branches of clobbered cmovne to survive, got {res2.vm_exits}:\n{ir2}"
    assert "170" in ir2 and "187" in ir2, f"Expected both 0xAA and 0xBB return values:\n{ir2}"

    # Case 3: indirect call (`call rcx`) clobbers r10, then `rax = target_a + r10; jmp rax`.
    text3 = bytearray(b"\xCC" * 0x200)
    entry3 = (
        b"\x48\x83\xEC\x28"  # sub rsp, 0x28
        b"\xFF\xD1"  # call rcx
        b"\x48\xB8" + struct.pack("<Q", 0x140001040)  # mov rax, 0x140001040
        + b"\x4C\x01\xD0"  # add rax, r10
        b"\xFF\xE0"  # jmp rax
    )
    text3[0 : len(entry3)] = entry3
    text3[0x40 : 0x4A] = b"\xB8\x22\x22\x00\x00\x48\x83\xC4\x28\xC3"  # mov eax, 0x2222; add rsp, 0x28; ret

    pe3 = tmp_path / "clobber_indcall.exe"
    pe3.write_bytes(build_pe64_three_sections(bytes(text3), b"\x00" * 64, b"\x00" * 0x200))
    proj3 = karyo.create(pe3, tmp_path / "clobber_indcall_ws")
    cfg3 = karyo.ConcolicConfig(entry_va=0x140001000, num_args=1)
    res3 = proj3.explore_concolic(cfg3)
    ok, err = res3.ir.verify()
    assert ok, err
    ir3 = res3.ir.text
    assert "freeze" not in ir3, f"Indirect call clobbered register emitted `freeze poison`:\n{ir3}"
    assert "@karyo.jump_indirect" in ir3, f"Unbounded jump after indirect call collapsed:\n{ir3}"
    assert "8738" not in ir3, f"Bogus target 0x2222 was spuriously devirtualized:\n{ir3}"

    # Case 4: dead clobbered registers are cleanly DCE'd and binary patching succeeds.
    text4 = bytearray(b"\xCC" * 0x200)
    entry4 = (
        b"\x48\x83\xEC\x28"  # sub rsp, 0x28
        b"\xE8\xF7\x00\x00\x00"  # call 0x140001100
        b"\x48\x83\xC0\x01"  # add rax, 1
        b"\x48\x83\xC4\x28"  # add rsp, 0x28
        b"\xC3"  # ret
    )
    text4[0 : len(entry4)] = entry4
    text4[0x100 : 0x106] = b"\xB8\x29\x00\x00\x00\xC3"  # mov eax, 41; ret

    pe4 = tmp_path / "clobber_dead.exe"
    pe4.write_bytes(build_pe64_three_sections(bytes(text4), b"\x00" * 64, b"\x00" * 0x200))
    proj4 = karyo.create(pe4, tmp_path / "clobber_dead_ws")
    cfg4 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080, custom_call_fn=ext_hook
        ),
    )
    res4 = proj4.explore_concolic(cfg4)
    ok, err = res4.ir.verify()
    assert ok, err
    ir4 = res4.ir.text
    assert "clobber_reg" not in ir4, f"Dead clobbered register intrinsics were not DCE'd:\n{ir4}"
    out_pe4 = tmp_path / "clobber_dead_patched.exe"
    rep4 = proj4.patch_binary(out_pe4, [res4.ir])
    assert rep4.karyo_section_size > 0


def test_external_call_pointer_clobber_invalidates_promoted_arena_ir(tmp_path: Path) -> None:
    """External and indirect calls receiving a pointer into a promoted arena must emit opaque
    arena clobber stores so SROA/GVN do not fold post-call loads back to stale pre-call constants."""
    # Case 1A: Direct external call with pointer arg into promoted `vmctx` arena (no clobber_ranges).
    text1 = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   sub rsp, 0x28                     (4 bytes)
    #   mov rcx, 0x140003080              (10 bytes)
    #   mov qword ptr [rcx], 0x11111111   (7 bytes)
    #   call 0x140001100                  (5 bytes -> next RIP = 0x14000101A, rel32 = 0xE6)
    #   mov rax, 0x140003080              (10 bytes)
    #   mov rax, [rax]                    (3 bytes)
    #   add rsp, 0x28                     (4 bytes)
    #   ret                               (1 byte)
    entry1 = (
        b"\x48\x83\xEC\x28"
        b"\x48\xB9" + struct.pack("<Q", 0x140003080)
        + b"\x48\xC7\x01\x11\x11\x11\x11"
        b"\xE8\xE6\x00\x00\x00"
        b"\x48\xB8" + struct.pack("<Q", 0x140003080)
        + b"\x48\x8B\x00"
        b"\x48\x83\xC4\x28"
        b"\xC3"
    )
    text1[0 : len(entry1)] = entry1
    # 0x140001100: mov qword ptr [rcx], 0x99; xor eax, eax; ret
    text1[0x100 : 0x10A] = b"\x48\xC7\x01\x99\x00\x00\x00\x31\xC0\xC3"

    pe1 = tmp_path / "ptr_clobber_vmctx.exe"
    pe1.write_bytes(build_pe64_three_sections(bytes(text1), b"\x00" * 64, b"\x00" * 0x200))
    proj1 = karyo.create(pe1, tmp_path / "ptr_clobber_vmctx_ws")

    def on_call_1(_state: karyo.ConcolicStateProxy, target_va: int):
        if target_va == 0x140001100:
            return ("mutate_vmctx", 1)
        return None

    cfg1 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        memory=karyo.ConcolicMemorySpec(arenas=[karyo.MemoryArena("vmctx", 0x140003000, 0x100)]),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            custom_call_fn=on_call_1,
        ),
    )
    res1 = proj1.explore_concolic(cfg1)
    ok, err = res1.ir.verify()
    assert ok, err
    ir1 = res1.ir.text
    assert "ret i64 286331153" not in ir1, f"SROA/GVN folded stale pre-call constant 0x11111111:\n{ir1}"
    assert "karyo.intrinsic.clobber_range" in ir1, f"Expected opaque arena clobber in IR:\n{ir1}"
    # Range clobber must be emitted as a compact barrier (not a 256-byte per-byte explosion).
    assert ir1.count("karyo.intrinsic.clobber_range") <= 4, f"Unexpected clobber_range explosion:\n{ir1}"
    out_pe1 = tmp_path / "ptr_clobber_vmctx_patched.exe"
    rep1 = proj1.patch_binary(out_pe1, [res1.ir])
    assert rep1.karyo_section_size > 0

    # Case 1B: Indirect call (`call rax`) with pointer arg into promoted `vmctx` arena.
    text2 = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   sub rsp, 0x28
    #   mov rax, rcx                      ; symbolic callee
    #   mov rcx, 0x140003040              ; pointer into promoted vmctx arena
    #   mov qword ptr [rcx], 0x22222222
    #   call rax
    #   mov rax, 0x140003040
    #   mov rax, [rax]
    #   add rsp, 0x28
    #   ret
    entry2 = (
        b"\x48\x83\xEC\x28"
        b"\x48\x89\xC8"
        b"\x48\xB9" + struct.pack("<Q", 0x140003040)
        + b"\x48\xC7\x01\x22\x22\x22\x22"
        b"\xFF\xD0"
        b"\x48\xB8" + struct.pack("<Q", 0x140003040)
        + b"\x48\x8B\x00"
        b"\x48\x83\xC4\x28"
        b"\xC3"
    )
    text2[0 : len(entry2)] = entry2
    pe2 = tmp_path / "ptr_clobber_indcall.exe"
    pe2.write_bytes(build_pe64_three_sections(bytes(text2), b"\x00" * 64, b"\x00" * 0x200))
    proj2 = karyo.create(pe2, tmp_path / "ptr_clobber_indcall_ws")
    cfg2 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        memory=karyo.ConcolicMemorySpec(arenas=[karyo.MemoryArena("vmctx", 0x140003000, 0x100)]),
    )
    res2 = proj2.explore_concolic(cfg2)
    ok, err = res2.ir.verify()
    assert ok, err
    ir2 = res2.ir.text
    assert "ret i64 572662306" not in ir2, f"Indirect call folded stale pre-call constant 0x22222222:\n{ir2}"
    assert "karyo.intrinsic.clobber_range" in ir2

    # Case 1C: External call with pointer into promoted stack arena when stack_out_param_sync_bytes=0.
    text3 = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   sub rsp, 0x48                     (4 bytes)
    #   lea rcx, [rsp + 0x20]             (5 bytes)
    #   mov qword ptr [rcx], 0x33333333   (7 bytes)
    #   call 0x140001100                  (5 bytes -> next RIP = 0x140001015, rel32 = 0xEB)
    #   mov rax, [rsp + 0x20]             (5 bytes)
    #   add rsp, 0x48                     (4 bytes)
    #   ret                               (1 byte)
    entry3 = (
        b"\x48\x83\xEC\x48"
        b"\x48\x8D\x4C\x24\x20"
        b"\x48\xC7\x01\x33\x33\x33\x33"
        b"\xE8\xEB\x00\x00\x00"
        b"\x48\x8B\x44\x24\x20"
        b"\x48\x83\xC4\x48"
        b"\xC3"
    )
    text3[0 : len(entry3)] = entry3
    text3[0x100 : 0x10A] = b"\x48\xC7\x01\x77\x00\x00\x00\x31\xC0\xC3"
    pe3 = tmp_path / "ptr_clobber_stack.exe"
    pe3.write_bytes(build_pe64_three_sections(bytes(text3), b"\x00" * 64, b"\x00" * 0x200))
    proj3 = karyo.create(pe3, tmp_path / "ptr_clobber_stack_ws")
    cfg3 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            custom_call_fn=on_call_1,
            stack_out_param_sync_bytes=0,
        ),
    )
    res3 = proj3.explore_concolic(cfg3)
    ok, err = res3.ir.verify()
    assert ok, err
    ir3 = res3.ir.text
    assert "ret i64 858993459" not in ir3, f"Stack pointer clobber folded stale constant 0x33333333:\n{ir3}"


def test_call_effect_clobber_ranges_marks_dirty_sym(tmp_path: Path) -> None:
    """`CallEffect.clobber_ranges` must mark clobbered bytes `kDirtySym` (not `kCleanSym`) for
    both image `.data` and stack/arena memory."""
    # Case 2A: Image `.data` constant clobbered via `clobber_ranges` must not fold to stale `.data` bytes.
    data1 = bytearray(0x200)
    struct.pack_into("<Q", data1, 0x20, 0x55667788)
    text1 = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   sub rsp, 0x28          (4 bytes)
    #   call 0x140001100       (5 bytes -> next RIP = 0x140001009, rel32 = 0xF7)
    #   mov rax, [0x140003020] (10 bytes: 48 A1 <imm64>)
    #   add rsp, 0x28          (4 bytes)
    #   ret                    (1 byte)
    entry1 = (
        b"\x48\x83\xEC\x28"
        b"\xE8\xF7\x00\x00\x00"
        b"\x48\xA1" + struct.pack("<Q", 0x140003020)
        + b"\x48\x83\xC4\x28"
        b"\xC3"
    )
    text1[0 : len(entry1)] = entry1
    text1[0x100 : 0x103] = b"\x31\xC0\xC3"

    pe1 = tmp_path / "clobber_range_data.exe"
    pe1.write_bytes(build_pe64_three_sections(bytes(text1), b"\x00" * 64, bytes(data1)))
    proj1 = karyo.create(pe1, tmp_path / "clobber_range_data_ws")

    def on_call_data(_state: karyo.ConcolicStateProxy, target_va: int):
        if target_va == 0x140001100:
            return karyo.CallEffect(
                symbol_name="ext_mutate_data",
                arity=0,
                clobber_ranges=[(0x140003020, 8)],
            )
        return None

    cfg1 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            custom_call_fn=on_call_data,
        ),
    )
    res1 = proj1.explore_concolic(cfg1)
    ok, err = res1.ir.verify()
    assert ok, err
    ir1 = res1.ir.text
    assert "ret i64 1432778632" not in ir1, f"Clobbered .data constant 0x55667788 was folded:\n{ir1}"

    # Case 2B: `clobber_ranges` marking a stack arg slot dirty must be seen by `has_dirty_in_range`
    # so a subsequent call with inferred arity (-1) includes the 5th argument slot.
    text2 = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x38          (4 bytes; rsp = stack_top - 0x38)
    #   call 0x140001100       (5 bytes; next RIP = 0x140001009, rel32 = 0xF7)
    #   call 0x140001200       (5 bytes; next RIP = 0x14000100E, rel32 = 0x1F2; at call: rsp = stack_top - 0x40,
    #                           5th arg slot = rsp + 0x28 = stack_top - 0x18)
    #   add rsp, 0x38          (4 bytes)
    #   ret                    (1 byte)
    entry2 = (
        b"\x48\x83\xEC\x38"
        b"\xE8\xF7\x00\x00\x00"
        b"\xE8\xF2\x01\x00\x00"
        b"\x48\x83\xC4\x38"
        b"\xC3"
    )
    text2[0 : len(entry2)] = entry2
    text2[0x100 : 0x103] = b"\x31\xC0\xC3"
    # 0x140001200 genuinely reads its 5th Win64 stack argument (`mov rax, [rsp + 0x28]; ret`)
    # so `summarize_function` reports `x64_max_stack_args == 1`.
    text2[0x200 : 0x206] = b"\x48\x8B\x44\x24\x28\xC3"

    pe2 = tmp_path / "clobber_range_dirty_arity.exe"
    pe2.write_bytes(build_pe64_three_sections(bytes(text2), b"\x00" * 64, b"\x00" * 0x200))
    proj2 = karyo.create(pe2, tmp_path / "clobber_range_dirty_arity_ws")

    stack_top = 0x50000010000
    arg5_slot = stack_top - 0x18

    def on_call_arity(_state: karyo.ConcolicStateProxy, target_va: int):
        if target_va == 0x140001100:
            return karyo.CallEffect(
                symbol_name="fill_arg5",
                arity=0,
                clobber_ranges=[(arg5_slot, 8)],
            )
        return None

    cfg2 = karyo.ConcolicConfig(
        entry_va=0x140001000,
        stack_top=stack_top,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            external_ranges=[(0x140001200, 0x140001220)],
            custom_call_fn=on_call_arity,
        ),
    )
    res2 = proj2.explore_concolic(cfg2)
    ok, err = res2.ir.verify()
    assert ok, err
    ir2 = res2.ir.text
    assert "declare i64 @__karyo_va_140001200(i64, i64, i64, i64, i64)" in ir2, (
        f"Expected clobber_ranges to mark arg5 slot kDirtySym so inferred arity is 5:\n{ir2}"
    )


def _build_two_call_helper_pe64() -> bytes:
    """PE64 with two calls to a shared helper at 0x140001100 from outside internal_ranges."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   test rcx, rcx             (48 85 C9)
    #   jz 0x140001010            (74 0B)
    #   call 0x140001100          (E8 F6 00 00 00) -> ret_va = 0x14000100A
    #   mov eax, 1                (B8 01 00 00 00)
    #   ret                       (C3)
    b1 = b"\x48\x85\xC9\x74\x0B\xE8\xF6\x00\x00\x00\xB8\x01\x00\x00\x00\xC3"
    text[0x000 : len(b1)] = b1
    # 0x140001010:
    #   call 0x140001100          (E8 EB 00 00 00) -> ret_va = 0x140001015
    #   mov eax, 2                (B8 02 00 00 00)
    #   ret                       (C3)
    b2 = b"\xE8\xEB\x00\x00\x00\xB8\x02\x00\x00\x00\xC3"
    text[0x010 : 0x010 + len(b2)] = b2
    # 0x140001100 (shared helper inside internal_ranges):
    #   add eax, 10               (83 C0 0A)
    #   ret                       (C3)
    helper = b"\x83\xC0\x0A\xC3"
    text[0x100 : 0x100 + len(helper)] = helper
    return build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200)


def test_node_key_tos_return_outside_internal_ranges_no_ret_collision(tmp_path: Path) -> None:
    """Two calls to a shared helper from distinct return addresses outside internal_ranges must not collide."""
    pe_path = tmp_path / "tos_outside_vm.exe"
    pe_path.write_bytes(_build_two_call_helper_pe64())
    proj = karyo.create(pe_path, tmp_path / "tos_outside_vm_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="caller_fn", size_hint=0x120)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001020,
            internal_ranges=[(0x140001100, 0x140001200)],
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    helper_places = [pl for pl in res.places if pl.addr == 0x140001100]
    assert len(helper_places) == 2, (
        f"Expected 2 distinct NodeKeys at helper 0x140001100 (one per return address outside internal_ranges), "
        f"got {len(helper_places)}: {helper_places}"
    )
    assert res.merge_widens == 0, f"Expected 0 merge_widens at helper, got {res.merge_widens}"
    assert len(res.unresolved_sites) == 0, f"Unexpected unresolved sites: {res.unresolved_sites}"
    assert res.vm_exits == 2, f"Expected 2 clean returns (eax=1 and eax=2), got {res.vm_exits}\n{res.ir.text}"

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[1]), karyo.InputCase(args=[0])],
    )
    assert diff.passed, f"Unicorn differential check failed: {diff.results}\n{res.ir.text}"
    assert diff.results[0].expected_ret == 1
    assert diff.results[1].expected_ret == 2


def test_node_key_constant_custom_key_fn_does_not_merge_distinct_states(tmp_path: Path) -> None:
    """A custom_key_fn returning a constant must not merge distinct structural NodeKey states."""
    pe_path = tmp_path / "const_custom_key.exe"
    pe_path.write_bytes(_build_two_call_helper_pe64())
    proj = karyo.create(pe_path, tmp_path / "const_custom_key_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="caller_fn", size_hint=0x120)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        node_key=karyo.NodeKeySpec(
            custom_key_fn=lambda _st, _va, _h: 0,
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    helper_places = [pl for pl in res.places if pl.addr == 0x140001100]
    assert len(helper_places) == 2, (
        f"Expected 2 distinct NodeKeys at helper 0x140001100 despite constant custom_key_fn, "
        f"got {len(helper_places)}: {helper_places}"
    )
    assert res.merge_widens == 0, f"Expected 0 merge_widens at helper, got {res.merge_widens}"
    assert len(res.unresolved_sites) == 0, f"Unexpected unresolved sites: {res.unresolved_sites}"
    assert res.vm_exits == 2, f"Expected 2 clean returns despite constant custom_key_fn, got {res.vm_exits}\n{res.ir.text}"

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[1]), karyo.InputCase(args=[0])],
    )
    assert diff.passed, f"Unicorn differential check failed: {diff.results}\n{res.ir.text}"
    assert diff.results[0].expected_ret == 1
    assert diff.results[1].expected_ret == 2


def test_split0_tieback_guard_compares_full_abstract_state(tmp_path: Path) -> None:
    """Two paths reaching a split-0 indirect-branch block with matching recorded deps (rdx)
    but a differing concrete register (r8) used downstream must NOT tie back into split 0."""
    text = bytearray(b"\xCC" * 0x500)
    # 0x140001000:
    #   test rcx, rcx                     (48 85 C9)
    #   jz 0x140001020                    (74 1B)
    #   movabs rdx, 0x140001200           (48 BA 00 12 00 40 01 00 00 00)
    #   movabs r8,  0x140001300           (49 B8 00 13 00 40 01 00 00 00)
    #   jmp 0x140001100                   (E9 E2 00 00 00)
    p1 = (
        b"\x48\x85\xC9"
        b"\x74\x1B"
        b"\x48\xBA" + struct.pack("<Q", 0x140001200)
        + b"\x49\xB8" + struct.pack("<Q", 0x140001300)
        + b"\xE9\xE2\x00\x00\x00"
    )
    text[0x000 : len(p1)] = p1

    # 0x140001020:
    #   movabs rdx, 0x140001200           (same rdx -> matches B1's recorded dep!)
    #   movabs r8,  0x140001340           (different r8 -> used downstream in B2!)
    #   jmp 0x140001040                   (extra hop so B1 split=0 is emitted first)
    p2 = (
        b"\x48\xBA" + struct.pack("<Q", 0x140001200)
        + b"\x49\xB8" + struct.pack("<Q", 0x140001340)
        + b"\xEB\x0A"
    )
    text[0x020 : 0x020 + len(p2)] = p2

    # 0x140001040: jmp 0x140001100 (0x1045 + 0xBB = 0x1100)
    text[0x040 : 0x045] = b"\xE9\xBB\x00\x00\x00"

    # 0x140001100 (B1): jmp rdx
    text[0x100 : 0x102] = b"\xFF\xE2"

    # 0x140001200 (B2): jmp r8
    text[0x200 : 0x203] = b"\x41\xFF\xE0"

    # 0x140001300 (exit1): mov eax, 0x111; ret
    text[0x300 : 0x306] = b"\xB8\x11\x01\x00\x00\xC3"

    # 0x140001340 (exit2): mov eax, 0x222; ret
    text[0x340 : 0x346] = b"\xB8\x22\x02\x00\x00\xC3"

    pe_path = tmp_path / "split0_tieback.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "split0_tieback_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="split0_fn", size_hint=0x410)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert len(res.unresolved_sites) == 0, (
        f"Unexpected unresolved sites (r8 widened on split-0 tie-back): {res.unresolved_sites}"
    )
    assert res.vm_exits == 2, f"Expected 2 clean exits, got {res.vm_exits}\n{res.ir.text}"

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[karyo.InputCase(args=[1]), karyo.InputCase(args=[0])],
    )
    assert diff.passed, f"Unicorn differential check failed: {diff.results}\n{res.ir.text}"
    assert diff.results[0].expected_ret == 0x111
    assert diff.results[1].expected_ret == 0x222


def test_func_summary_writes_global_memory_invalidates_data(tmp_path: Path) -> None:
    """A summarized external callee with `writes_global_memory == True` must invalidate
    cached concrete global `.data` bytes (both stored and initial mutable image bytes)
    so post-call reloads are NOT folded back to stale pre-call constants."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x28                         (48 83 EC 28)          [4]
    #   movabs rax, 0x140003040               (48 B8 <qword>)        [10] -> 0x100E
    #   mov qword ptr [rax], 0x11111111       (48 C7 00 11 11 11 11) [7]  -> 0x1015
    #   call 0x140001100                      (E8 E6 00 00 00)       [5]  -> 0x101A
    #   movabs rax, 0x140003040               (48 B8 <qword>)        [10] -> 0x1024
    #   mov rax, [rax]                        (48 8B 00)             [3]  -> 0x1027
    #   movabs rdx, 0x140003048               (48 BA <qword>)        [10] -> 0x1031
    #   add rax, [rdx]                        (48 03 02)             [3]  -> 0x1034
    #   add rsp, 0x28                         (48 83 C4 28)          [4]  -> 0x1038
    #   ret                                   (C3)                   [1]  -> 0x1039
    entry = (
        b"\x48\x83\xEC\x28"
        b"\x48\xB8" + struct.pack("<Q", 0x140003040)
        + b"\x48\xC7\x00\x11\x11\x11\x11"
        b"\xE8\xE6\x00\x00\x00"
        b"\x48\xB8" + struct.pack("<Q", 0x140003040)
        + b"\x48\x8B\x00"
        b"\x48\xBA" + struct.pack("<Q", 0x140003048)
        + b"\x48\x03\x02"
        b"\x48\x83\xC4\x28"
        b"\xC3"
    )
    text[0 : len(entry)] = entry

    # 0x140001100 (native callee that writes global `.data` memory):
    #   movabs rax, 0x140003040
    #   mov qword ptr [rax], 0x99999999
    #   xor eax, eax
    #   ret
    callee = (
        b"\x48\xB8" + struct.pack("<Q", 0x140003040)
        + b"\x48\xC7\x00\x99\x99\x99\x99"
        b"\x31\xC0\xC3"
    )
    text[0x100 : 0x100 + len(callee)] = callee

    data = bytearray(b"\x00" * 0x200)
    data[0x40:0x48] = struct.pack("<Q", 0x42424242)
    data[0x48:0x50] = struct.pack("<Q", 0x55555555)

    pe_path = tmp_path / "summary_global_write.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, bytes(data)))
    proj = karyo.create(pe_path, tmp_path / "summary_global_write_ws", discover_functions=False)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            external_ranges=[(0x140001100, 0x140001200)],
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    ir_txt = res.ir.text
    # The pre-call stored constant 0x11111111 (286331153) must NEVER be folded across a
    # callee whose summary has `writes_global_memory == True` (nor sum 0x66666666 = 1717986918).
    assert "ret i64 286331153" not in ir_txt, f"Folded stale stored .data constant:\n{ir_txt}"
    assert "ret i64 1717986918" not in ir_txt, f"Folded stale .data constants:\n{ir_txt}"
    assert "load i64, ptr addrspace(1)" in ir_txt, (
        f"Expected runtime load from stored global .data address after global-writing call:\n{ir_txt}"
    )

    # With `symbolic_store_invalidates_writable=True`, even untouched mutable `.data`
    # initial bytes (0x55555555 at 0x140003048) must also be invalidated across the call.
    cfg_strict = karyo.ConcolicConfig(
        entry_va=0x140001000,
        memory=karyo.ConcolicMemorySpec(symbolic_store_invalidates_writable=True),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001080,
            external_ranges=[(0x140001100, 0x140001200)],
        ),
    )
    res_strict = proj.explore_concolic(cfg_strict)
    ok, err = res_strict.ir.verify()
    assert ok, err
    ir_strict = res_strict.ir.text
    assert "1431655765" not in ir_strict, f"Folded untouched mutable .data constant 0x55555555:\n{ir_strict}"
    assert ir_strict.count("load i64, ptr addrspace(1)") >= 2, (
        f"Expected runtime loads from both global .data addresses in strict mode:\n{ir_strict}"
    )


def test_resume_clears_func_summary_cache_on_overlay_change(tmp_path: Path) -> None:
    """`resume()` must clear `summary_cache_` when the overlay is replaced so a callee whose
    bytes changed (e.g. from pure to writing global memory) gets re-summarized."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x28          (48 83 EC 28) [4]
    #   test rcx, rcx          (48 85 C9)    [3]
    #   jz 0x140001030         (74 27)       [2] -> next = 0x1009, 0x1009 + 0x27 = 0x1030
    #   jmp rcx                (FF E1)       [2] -> unresolved indirect jump for resume_from
    entry = b"\x48\x83\xEC\x28\x48\x85\xC9\x74\x27\xFF\xE1"
    text[0 : len(entry)] = entry

    # 0x140001030 (branch 1: calls 0x140001100 during initial explore, populating summary_cache_):
    #   call 0x140001100       (E8 CB 00 00 00) -> next = 0x1035, 0x1035 + 0xCB = 0x1100
    #   add rsp, 0x28          (48 83 C4 28)
    #   ret                    (C3)
    b1 = b"\xE8\xCB\x00\x00\x00\x48\x83\xC4\x28\xC3"
    text[0x30 : 0x30 + len(b1)] = b1

    # 0x140001060 (branch 2, forced on resume_from after patching 0x140001100):
    #   movabs rax, 0x140003040               (10) -> 0x106A
    #   mov qword ptr [rax], 0x22222222       (7)  -> 0x1071
    #   call 0x140001100                      (5)  -> next = 0x1076, rel32 = 0x8A
    #   movabs rax, 0x140003040               (10)
    #   mov rax, [rax]                        (3)
    #   add rsp, 0x28                         (4)
    #   ret                                   (1)
    b2 = (
        b"\x48\xB8" + struct.pack("<Q", 0x140003040)
        + b"\x48\xC7\x00\x22\x22\x22\x22"
        b"\xE8\x8A\x00\x00\x00"
        b"\x48\xB8" + struct.pack("<Q", 0x140003040)
        + b"\x48\x8B\x00"
        b"\x48\x83\xC4\x28"
        b"\xC3"
    )
    text[0x60 : 0x60 + len(b2)] = b2

    # Initially 0x140001100 is pure (writes_global_memory == False): xor eax, eax; ret
    text[0x100 : 0x103] = b"\x31\xC0\xC3"

    pe_path = tmp_path / "resume_summary_cache.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "resume_summary_cache_ws", discover_functions=False)

    cb = karyo.CallBoundarySpec(
        entry_end_va=0x1400010C0,
        external_ranges=[(0x140001100, 0x140001200)],
    )
    res1 = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=1, call_boundary=cb))
    assert len(res1.unresolved_sites) == 1

    # Replace 0x140001100 in a new overlay with a global-memory-writing callee:
    #   movabs rax, 0x140003040; mov qword ptr [rax], 0x88888888; xor eax, eax; ret
    patched_callee = (
        b"\x48\xB8" + struct.pack("<Q", 0x140003040)
        + b"\x48\xC7\x00\x88\x88\x88\x88"
        b"\x31\xC0\xC3"
    )
    ov2 = proj.overlay.clone()
    ov2.add_const(0x140001100, patched_callee, label="patched_callee_global_write")

    site_va = res1.jump_indirect_sites[0].insn_va
    cb2 = karyo.CallBoundarySpec(
        entry_end_va=0x1400010C0,
        external_ranges=[(0x140001100, 0x140001200)],
        force_succ={site_va: [0x140001060]},
    )
    res2 = res1.resume(
        config=karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            call_boundary=cb2,
        ),
        overlay=ov2,
    )
    ok, err = res2.ir.verify()
    assert ok, err
    ir_txt = res2.ir.text
    # Stale cached pure summary would fold [0x140003040] back to 0x22222222 (572662306)
    # in the return phi instead of emitting a runtime load after the call.
    assert "[ 572662306," not in ir_txt and "ret i64 572662306" not in ir_txt, (
        f"Stale summary_cache_ entry folded 0x22222222 after resume:\n{ir_txt}"
    )
    assert "load i64, ptr addrspace(1)" in ir_txt, f"Expected post-call reload from .data:\n{ir_txt}"


def test_sys_insn_invalidates_memory_and_uses_distinct_clobber_outputs(tmp_path: Path) -> None:
    """SLEIGH lift failures (`SpecialInsnKind::SysInsn`) must emit a memory-clobbering
    `@karyo.x86.sys_insn` barrier, invalidate abstract global memory, and assign each written
    output register a fresh `@karyo.intrinsic.clobber_reg` value (not reuse the single
    `sys_insn` return value or leak stale upper bits)."""
    # Part A: Memory invalidation across `movdiri [rax], rcx` (triggers SysInsn).
    text_a = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   movabs rax, 0x140003040
    #   mov qword ptr [rax], 0x33333333
    #   movdiri [rax], rcx                (0F 38 F9 08 -> SLEIGH lift failure -> SysInsn)
    #   mov rax, [rax]
    #   ret
    code_a = (
        b"\x48\xB8" + struct.pack("<Q", 0x140003040)
        + b"\x48\xC7\x00\x33\x33\x33\x33"
        b"\x0F\x38\xF9\x08"
        b"\x48\x8B\x00"
        b"\xC3"
    )
    text_a[0 : len(code_a)] = code_a
    pe_a = tmp_path / "sys_insn_mem.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 0x200))
    proj_a = karyo.create(pe_a, tmp_path / "sys_insn_mem_ws", discover_functions=False)
    res_a = proj_a.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=1))
    ok, err = res_a.ir.verify()
    assert ok, err
    ir_a = res_a.ir.text
    assert "@karyo.x86.sys_insn" in ir_a, f"Expected sys_insn barrier:\n{ir_a}"
    assert "ret i64 858993459" not in ir_a, f"SysInsn failed to invalidate global .data (folded 0x33333333):\n{ir_a}"
    assert "load i64, ptr addrspace(1)" in ir_a, f"Expected runtime load after SysInsn:\n{ir_a}"

    # Part B: Written register gets distinct `@karyo.intrinsic.clobber_reg` and 32-bit GPR write
    # does not leak stale upper 32 bits from pre-instruction RAX.
    text_b = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   movabs rax, 0x1122334455667788
    #   encodekey128 eax, ecx             (F3 0F 38 FA C1 -> SysInsn writing EAX)
    #   ret
    code_b = (
        b"\x48\xB8" + struct.pack("<Q", 0x1122334455667788)
        + b"\xF3\x0F\x38\xFA\xC1"
        b"\xC3"
    )
    text_b[0 : len(code_b)] = code_b
    pe_b = tmp_path / "sys_insn_reg.exe"
    pe_b.write_bytes(build_pe64_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 0x200))
    proj_b = karyo.create(pe_b, tmp_path / "sys_insn_reg_ws", discover_functions=False)
    res_b = proj_b.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=1))
    ok, err = res_b.ir.verify()
    assert ok, err
    ir_b = res_b.ir.text
    assert "@karyo.x86.sys_insn" in ir_b, f"Expected sys_insn barrier:\n{ir_b}"
    assert "@karyo.intrinsic.clobber_reg" in ir_b, (
        f"Expected distinct clobber_reg output rather than raw sys_insn return value:\n{ir_b}"
    )
    assert "1234605616436508552" not in ir_b and "287454020" not in ir_b, (
        f"Stale upper 32 bits of RAX leaked across 32-bit SysInsn write:\n{ir_b}"
    )


def test_rdtscp_ecx_is_symbolic_not_constant_zero(tmp_path: Path) -> None:
    """`RDTSCP` must model ECX (TSC_AUX) as an opaque symbolic value rather than constant 0,
    so anti-analysis code branching on ECX retains both paths."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   rdtscp                  ; 0F 01 F9
    #   test ecx, ecx           ; 85 C9
    #   jz +6                   ; 74 06 -> 0x14000100D
    #   mov eax, 0x11111111     ; B8 11 11 11 11 (286331153)
    #   ret                     ; C3
    # 0x14000100D:
    #   mov eax, 0x22222222     ; B8 22 22 22 22 (572662306)
    #   ret                     ; C3
    code = (
        b"\x0F\x01\xF9"
        b"\x85\xC9"
        b"\x74\x06"
        b"\xB8\x11\x11\x11\x11"
        b"\xC3"
        b"\xB8\x22\x22\x22\x22"
        b"\xC3"
    )
    text[0 : len(code)] = code
    pe = tmp_path / "rdtscp_aux.exe"
    pe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe, tmp_path / "rdtscp_aux_ws", discover_functions=False)
    res = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=0))
    ok, err = res.ir.verify()
    assert ok, err
    ir = res.ir.text
    assert "ret i64 572662306" not in ir, f"RDTSCP folded ECX to constant 0:\n{ir}"
    assert "286331153" in ir and "572662306" in ir, (
        f"Expected both non-zero and zero ECX branches to remain reachable:\n{ir}"
    )


def test_concolic_div_zero_and_sdiv_overflow_do_not_fold_to_numerator(tmp_path: Path) -> None:
    """Concrete divide-by-zero and signed INT_MIN / -1 in ConcolicExplorer must not fold
    to the numerator."""
    # Part A: concrete unsigned divide by zero
    text_a = bytearray(b"\xCC" * 0x200)
    #   xor edx, edx            ; 31 D2
    #   mov eax, 0x12345678     ; B8 78 56 34 12 (305419896)
    #   xor ecx, ecx            ; 31 C9
    #   div ecx                 ; F7 F1
    #   ret                     ; C3
    code_a = b"\x31\xD2\xB8\x78\x56\x34\x12\x31\xC9\xF7\xF1\xC3"
    text_a[0 : len(code_a)] = code_a
    pe_a = tmp_path / "div_zero.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 0x200))
    proj_a = karyo.create(pe_a, tmp_path / "div_zero_ws", discover_functions=False)
    res_a = proj_a.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=0))
    ok, err = res_a.ir.verify()
    assert ok, err
    ir_a = res_a.ir.text
    assert "ret i64 305419896" not in ir_a, f"Unsigned divide-by-zero folded to numerator:\n{ir_a}"
    assert "@llvm.trap" in ir_a, f"Expected @llvm.trap for div-by-zero:\n{ir_a}"
    assert "div_fault" not in ir_a, f"Legacy div_fault intrinsic should not remain:\n{ir_a}"

    # Part B: concrete signed INT64_MIN / -1 (EDX:EAX = 0x80000000_00000000, ECX = -1)
    text_b = bytearray(b"\xCC" * 0x200)
    #   mov edx, 0x80000000     ; BA 00 00 00 80
    #   xor eax, eax            ; 31 C0
    #   mov ecx, 0xFFFFFFFF     ; B9 FF FF FF FF
    #   idiv ecx                ; F7 F9  -> 64-bit INT64_MIN / -1 at CPUI_INT_SDIV
    #   ret                     ; C3
    code_b = b"\xBA\x00\x00\x00\x80\x31\xC0\xB9\xFF\xFF\xFF\xFF\xF7\xF9\xC3"
    text_b[0 : len(code_b)] = code_b
    pe_b = tmp_path / "sdiv_ovf.exe"
    pe_b.write_bytes(build_pe64_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 0x200))
    proj_b = karyo.create(pe_b, tmp_path / "sdiv_ovf_ws", discover_functions=False)
    res_b = proj_b.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=0))
    ok, err = res_b.ir.verify()
    assert ok, err
    ir_b = res_b.ir.text
    assert "ret i64 0" not in ir_b, f"Signed INT_MIN / -1 folded to numerator low 32 bits:\n{ir_b}"
    assert "@llvm.trap" in ir_b, f"Expected @llvm.trap for signed div overflow:\n{ir_b}"
    assert "div_fault" not in ir_b, f"Legacy div_fault intrinsic should not remain:\n{ir_b}"


def test_fork_on_setcc_correlates_flags_eliminating_infeasible_paths(tmp_path: Path) -> None:
    """When `fork_on_setcc` splits on `sete al` / `setc al`, it must concretize the corresponding
    flag(s) (`ZF` / `CF`) on each forked branch so subsequent `jz` / `jc` does not explore
    infeasible `(al==1 && flag==0)` or `(al==0 && flag==1)` paths."""
    # Part A: sete al; jz ...
    text_a = bytearray(b"\xCC" * 0x200)
    #   xor eax, eax            ; 31 C0
    #   test ecx, ecx           ; 85 C9   (ZF = (ecx == 0))
    #   sete al                 ; 0F 94 C0
    #   jz +6                   ; 74 06
    #   or eax, 0x100           ; 0D 00 01 00 00 -> 256 if al==0 (feasible), 257 if al==1 (infeasible!)
    #   ret                     ; C3
    # .zf_one:
    #   or eax, 0x200           ; 0D 00 02 00 00 -> 513 if al==1 (feasible), 512 if al==0 (infeasible!)
    #   ret                     ; C3
    code_a = (
        b"\x31\xC0"
        b"\x85\xC9"
        b"\x0F\x94\xC0"
        b"\x74\x06"
        b"\x0D\x00\x01\x00\x00"
        b"\xC3"
        b"\x0D\x00\x02\x00\x00"
        b"\xC3"
    )
    text_a[0 : len(code_a)] = code_a
    pe_a = tmp_path / "setcc_zf.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 0x200))
    proj_a = karyo.create(pe_a, tmp_path / "setcc_zf_ws", discover_functions=False)
    res_a = proj_a.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            fork_policy=karyo.ForkPolicy(on=("setcc",)),
        )
    )
    ok, err = res_a.ir.verify()
    assert ok, err
    ir_a = res_a.ir.text
    assert "256" in ir_a and "513" in ir_a, f"Expected feasible paths (256 and 513):\n{ir_a}"
    assert "257" not in ir_a and "512" not in ir_a, (
        f"Infeasible (al!=ZF) paths were explored after fork_on_setcc:\n{ir_a}"
    )
    assert res_a.nodes_emitted == 3 and len(res_a.edges) == 2 and len(res_a.ret_sites) == 2, (
        f"fork_on_setcc explored infeasible (al!=ZF) paths: nodes={res_a.nodes_emitted}, "
        f"edges={res_a.edges}, ret_sites={len(res_a.ret_sites)}"
    )

    # Part B: setc al; jc ...
    text_b = bytearray(b"\xCC" * 0x200)
    #   xor eax, eax            ; 31 C0
    #   cmp ecx, 10             ; 83 F9 0A  (CF = (ecx < 10))
    #   setc al                 ; 0F 92 C0
    #   jc +6                   ; 72 06
    #   or eax, 0x100           ; 0D 00 01 00 00 -> 256 if al==0 (feasible), 257 if al==1 (infeasible!)
    #   ret                     ; C3
    # .cf_one:
    #   or eax, 0x200           ; 0D 00 02 00 00 -> 513 if al==1 (feasible), 512 if al==0 (infeasible!)
    #   ret                     ; C3
    code_b = (
        b"\x31\xC0"
        b"\x83\xF9\x0A"
        b"\x0F\x92\xC0"
        b"\x72\x06"
        b"\x0D\x00\x01\x00\x00"
        b"\xC3"
        b"\x0D\x00\x02\x00\x00"
        b"\xC3"
    )
    text_b[0 : len(code_b)] = code_b
    pe_b = tmp_path / "setcc_cf.exe"
    pe_b.write_bytes(build_pe64_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 0x200))
    proj_b = karyo.create(pe_b, tmp_path / "setcc_cf_ws", discover_functions=False)
    res_b = proj_b.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            fork_policy=karyo.ForkPolicy(on=("setcc",)),
        )
    )
    ok, err = res_b.ir.verify()
    assert ok, err
    ir_b = res_b.ir.text
    assert "256" in ir_b and "513" in ir_b, f"Expected feasible paths (256 and 513):\n{ir_b}"
    assert "257" not in ir_b and "512" not in ir_b, (
        f"Infeasible (al!=CF) paths were explored after fork_on_setcc:\n{ir_b}"
    )
    assert res_b.nodes_emitted == 3 and len(res_b.edges) == 2 and len(res_b.ret_sites) == 2, (
        f"fork_on_setcc explored infeasible (al!=CF) paths: nodes={res_b.nodes_emitted}, "
        f"edges={res_b.edges}, ret_sites={len(res_b.ret_sites)}"
    )


def test_fork_policy_orthogonality_and_ranges(tmp_path: Path) -> None:
    """ConcolicConfig uses concise ForkPolicy(on=(...), ranges=[...]) controls with strict validation."""
    import pytest

    with pytest.raises(TypeError):
        karyo.ConcolicConfig(fork_on_setcc=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        karyo.ForkPolicy(fork_on_setcc=True)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="bare str"):
        karyo.ForkPolicy(on="setcc")
    with pytest.raises(ValueError, match="unknown trigger"):
        karyo.ForkPolicy(on=("bogus",))

    # Entry @ 0x140001000:
    #   +0x00 (2B): test ecx, ecx            (85 c9)
    #   +0x02 (3B): setz al                  (0f 94 c0)
    #   +0x05 (3B): movzx eax, al            (0f b6 c0)
    #   +0x08 (10B): mov rcx, 0x140002000    (48 b9 <imm64>)
    #   +0x12 (4B): mov rax, [rcx + rax*8]   (48 8b 04 c1)
    #   +0x16 (2B): jmp rax                  (ff e0)
    code = (
        b"\x85\xc9"
        b"\x0f\x94\xc0"
        b"\x0f\xb6\xc0"
        + b"\x48\xb9" + struct.pack("<Q", 0x140002000)
        + b"\x48\x8b\x04\xc1"
        + b"\xff\xe0"
    )
    text = bytearray(b"\xCC" * 0x200)
    text[0x00 : len(code)] = code
    text[0x40:0x46] = b"\xb8\x11\x00\x00\x00\xc3"  # mov eax, 0x11; ret
    text[0x60:0x66] = b"\xb8\x22\x00\x00\x00\xc3"  # mov eax, 0x22; ret
    rdata = struct.pack("<QQ", 0x140001040, 0x140001060)

    pe_path = tmp_path / "fork_policy.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), rdata, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "fork_policy_ws", discover_functions=False)

    # 1. ranges covering 0x140001002 enables SETcc fork; disjoint range disables it
    # (isolate ForkPolicy by disabling finite-domain jump-table enumeration).
    no_fd = karyo.ConcolicIndirectSpec(finite_domain=False)
    res_in = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=no_fd,
            fork_policy=karyo.ForkPolicy(on=("setcc",), ranges=[(0x140001002, 0x140001005)]),
        )
    )
    assert res_in.nodes_emitted == 3
    assert res_in.vm_exits == 2
    assert res_in.unresolved_sites == ()
    assert "34" in res_in.ir.text and "17" in res_in.ir.text

    res_out = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=no_fd,
            fork_policy=karyo.ForkPolicy(on=("setcc",), ranges=[(0x140001100, 0x140001200)]),
        )
    )
    assert res_out.nodes_emitted == 1
    assert len(res_out.unresolved_sites) >= 1

    # 2. "two_val_load" acts orthogonally and respects `ranges` (both in-range and out-of-range).
    assert karyo.ForkPolicy(on=("two_val_load", "two_val_load")).on == ("two_val_load",)
    res_tv = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=no_fd,
            fork_policy=karyo.ForkPolicy(on=("two_val_load",), ranges=[(0x140001012, 0x140001016)]),
        )
    )
    assert res_tv.nodes_emitted == 3
    assert res_tv.vm_exits == 2
    assert res_tv.unresolved_sites == ()
    assert "34" in res_tv.ir.text and "17" in res_tv.ir.text

    res_tv_out = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=no_fd,
            fork_policy=karyo.ForkPolicy(on=("two_val_load",), ranges=[(0x140001100, 0x140001200)]),
        )
    )
    assert res_tv_out.nodes_emitted == 1
    assert len(res_tv_out.unresolved_sites) >= 1

    res_off = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=no_fd,
            fork_policy=karyo.ForkPolicy(),
        )
    )
    assert len(res_off.unresolved_sites) >= 1
    assert res_off.vm_exits == 0

    # 3. With default finite_domain=True, ValueFacts resolves the .rdata jump table even with ForkPolicy empty.
    res_fd = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            fork_policy=karyo.ForkPolicy(),
        )
    )
    assert res_fd.vm_exits == 2
    assert res_fd.unresolved_sites == ()
    assert "34" in res_fd.ir.text and "17" in res_fd.ir.text



def test_concolic_symbolic_div_idiv_guarded_and_matches_lifter(tmp_path: Path) -> None:
    """Symbolic unsigned `div` and signed `idiv` in ConcolicExplorer must emit definedness-guarded
    division IR (`br i1 %defined, %div_ok, %div_trap` + `@llvm.trap`) via shared `pcode_lowering`,
    avoid raw LLVM UB on divisor 0 or `INT_MIN / -1`, and prove SMT-equivalent to `LLVMLifter`."""
    # Part A: symbolic unsigned div (arg0=rcx divisor, arg1=rdx dividend)
    #   mov eax, edx            ; 89 D0
    #   xor edx, edx            ; 31 D2
    #   div ecx                 ; F7 F1  -> eax = arg1 / arg0, edx = arg1 % arg0
    #   ret                     ; C3
    text_a = bytearray(b"\xCC" * 0x200)
    code_a = b"\x89\xD0\x31\xD2\xF7\xF1\xC3"
    text_a[0 : len(code_a)] = code_a
    pe_a = tmp_path / "sym_udiv.exe"
    pe_a.write_bytes(build_pe64_three_sections(bytes(text_a), b"\x00" * 64, b"\x00" * 0x200))
    proj_a = karyo.create(pe_a, tmp_path / "sym_udiv_ws", discover_functions=False)
    res_a = proj_a.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=4))
    ok, err = res_a.ir.verify()
    assert ok, err
    ir_a = res_a.ir.text
    assert "@llvm.trap" in ir_a, (
        f"Symbolic unsigned div must guard against divisor 0 via @llvm.trap:\n{ir_a}"
    )
    assert "br i1 " in ir_a, f"Symbolic unsigned div must emit definedness branch guard:\n{ir_a}"
    lifted_a = proj_a.add_function(0x140001000).lift(opt_pipeline="default<O2>")
    proof_a = karyo.smt.verify_equiv(lifted_a, res_a.ir, fuzz_rounds=0)
    assert proof_a.equivalent, f"LLVMLifter vs ConcolicExplorer mismatch on symbolic udiv: {proof_a.reason}"

    # Part B: symbolic signed idiv (arg0=rcx divisor, arg1=rdx dividend)
    #   mov eax, edx            ; 89 D0
    #   cdq                     ; 99     -> sign-extend eax into edx:eax (exercises PIECE/SUBPIECE)
    #   idiv ecx                ; F7 F9  -> eax = sdiv(edx:eax, ecx)
    #   ret                     ; C3
    text_b = bytearray(b"\xCC" * 0x200)
    code_b = b"\x89\xD0\x99\xF7\xF9\xC3"
    text_b[0 : len(code_b)] = code_b
    pe_b = tmp_path / "sym_sdiv.exe"
    pe_b.write_bytes(build_pe64_three_sections(bytes(text_b), b"\x00" * 64, b"\x00" * 0x200))
    proj_b = karyo.create(pe_b, tmp_path / "sym_sdiv_ws", discover_functions=False)
    res_b = proj_b.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=4))
    ok, err = res_b.ir.verify()
    assert ok, err
    ir_b = res_b.ir.text
    assert "@llvm.trap" in ir_b, (
        f"Symbolic signed idiv must guard against divisor 0 / INT_MIN / -1 via @llvm.trap:\n{ir_b}"
    )
    assert "br i1 " in ir_b, f"Symbolic signed idiv must emit definedness branch guard:\n{ir_b}"
    lifted_b = proj_b.add_function(0x140001000).lift(opt_pipeline="default<O2>")
    proof_b = karyo.smt.verify_equiv(lifted_b, res_b.ir, fuzz_rounds=0)
    assert proof_b.equivalent, f"LLVMLifter vs ConcolicExplorer mismatch on symbolic idiv: {proof_b.reason}"

    # Part C: Symbolic 64-bit dividend (EDX:EAX, both symbolic) divided by constant -1
    # Can overflow at INT64_MIN / -1 so it MUST still guard with @llvm.trap!
    text_c = bytearray(b"\xCC" * 0x200)
    #   mov eax, ecx            ; 89 C8   (EAX = arg0, EDX = arg1 -> full 64-bit symbolic EDX:EAX)
    #   mov r8d, -1             ; 41 B8 FF FF FF FF
    #   idiv r8d                ; 41 F7 F8  -> 64-bit symbolic dividend / -1 (can be INT64_MIN / -1!)
    #   ret                     ; C3
    code_c = b"\x89\xC8\x41\xB8\xFF\xFF\xFF\xFF\x41\xF7\xF8\xC3"
    text_c[0 : len(code_c)] = code_c
    pe_c = tmp_path / "sym_sdiv_neg1.exe"
    pe_c.write_bytes(build_pe64_three_sections(bytes(text_c), b"\x00" * 64, b"\x00" * 0x200))
    proj_c = karyo.create(pe_c, tmp_path / "sym_sdiv_neg1_ws", discover_functions=False)
    res_c = proj_c.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=4))
    ok, err = res_c.ir.verify()
    assert ok, err
    ir_c = res_c.ir.text
    assert "@llvm.trap" in ir_c, (
        f"Symbolic dividend / -1 must still guard against INT_MIN / -1 via @llvm.trap:\n{ir_c}"
    )
    lifted_c = proj_c.add_function(0x140001000).lift(opt_pipeline="default<O2>")
    proof_c = karyo.smt.verify_equiv(lifted_c, res_c.ir, fuzz_rounds=0)
    assert proof_c.equivalent, f"LLVMLifter vs ConcolicExplorer mismatch on idiv -1: {proof_c.reason}"


def test_shr_by_one_sets_of_to_pre_shift_msb_and_matches_unicorn(tmp_path: Path) -> None:
    """One-bit `SHR` (`D0 /5`, `D1 /5`) sets `OF` to the pre-shift MSB of the operand across
    register and memory widths (`r8`, `r32`, `m8`), matching Unicorn on both MSB=0 and MSB=1."""
    cases = [
        (
            "shr1_of_r8",
            # mov al, cl; shr al, 1; seto al; movzx eax, al; ret
            b"\x88\xC8\xD0\xE8\x0F\x90\xC0\x0F\xB6\xC0\xC3",
            [(0x00, 0), (0x01, 0), (0x7F, 0), (0x80, 1), (0xFF, 1)],
        ),
        (
            "shr1_of_r32",
            # mov eax, ecx; shr eax, 1; seto al; movzx eax, al; ret
            b"\x89\xC8\xD1\xE8\x0F\x90\xC0\x0F\xB6\xC0\xC3",
            [(0x00, 0), (0x01, 0), (0x7FFFFFFF, 0), (0x80000000, 1), (0xFFFFFFFF, 1)],
        ),
        (
            "shr1_of_m8",
            # mov [rsp-8], cl; shr byte ptr [rsp-8], 1; seto al; movzx eax, al; ret
            b"\x88\x4C\x24\xF8\xD0\x6C\x24\xF8\x0F\x90\xC0\x0F\xB6\xC0\xC3",
            [(0x00, 0), (0x01, 0), (0x7F, 0), (0x80, 1), (0xFF, 1)],
        ),
    ]

    for name, code, vectors in cases:
        text = bytearray(b"\xCC" * 0x200)
        text[0 : len(code)] = code
        pe_path = tmp_path / f"{name}.exe"
        pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
        proj = karyo.create(pe_path, tmp_path / f"{name}_ws", discover_functions=False)

        res = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=4))
        ok, err = res.ir.verify()
        assert ok, f"{name}: {err}"
        assert "ret i64 0" not in res.ir.text, f"{name} collapsed OF to constant 0:\n{res.ir.text}"

        lifted = proj.add_function(0x140001000).lift(opt_pipeline="default<O2>")
        proof = karyo.smt.verify_equiv(lifted, res.ir, fuzz_rounds=0)
        assert proof.equivalent, f"{name}: LLVMLifter vs ConcolicExplorer mismatch: {proof.reason}"

        out_pe = tmp_path / f"{name}_patched.exe"
        proj.patch_binary(out_pe, [res.ir])
        proj_patched = karyo.create(out_pe, tmp_path / f"{name}_ver_ws", discover_functions=False)
        for val, expected in vectors:
            orig = proj.emulate(0x140001000, regs={"rcx": val}, max_insns=200)
            patched = proj_patched.emulate(0x140001000, regs={"rcx": val}, max_insns=200)
            assert orig.halted_cleanly and patched.halted_cleanly
            assert orig.final_regs["rax"] == expected, f"{name} unicorn mismatch for {val:#x}"
            assert patched.final_regs["rax"] == orig.final_regs["rax"], (
                f"{name} patched mismatch for {val:#x}: got {patched.final_regs['rax']}, want {expected}"
            )


def test_pushf_sets_reserved_bit_one_in_x64_and_x86_matching_unicorn(tmp_path: Path) -> None:
    """`PUSHFQ` (x86-64) and `PUSHFD` (x86-32) must set reserved bit 1 (`0x2`) in the pushed
    flags image, returning 2 (not 0) and matching Unicorn."""
    # x86-64: pushfq; pop rax; and eax, 2; ret
    code_x64 = b"\x9C\x58\x83\xE0\x02\xC3"
    proj64 = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code_x64, tmp_path / "pushfq_ws")
    emu64 = proj64.emulate(0x140001000, regs={}, max_insns=100)
    assert emu64.halted_cleanly and emu64.final_regs["rax"] == 2
    res64 = proj64.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000))
    ok, err = res64.ir.verify()
    assert ok, err
    assert "ret i64 2" in res64.ir.text, f"pushfq lost reserved bit 1:\n{res64.ir.text}"

    # x86-32: pushfd; pop eax; and eax, 2; ret
    code_x86 = b"\x9C\x58\x83\xE0\x02\xC3"
    proj32 = karyo.from_raw_code("x86", 0x00400000, 0x00401000, code_x86, tmp_path / "pushfd_ws")
    emu32 = proj32.emulate(0x00401000, regs={}, max_insns=100)
    assert emu32.halted_cleanly and emu32.final_regs["eax"] == 2
    res32 = proj32.explore_concolic(karyo.ConcolicConfig(entry_va=0x00401000))
    ok32, err32 = res32.ir.verify()
    assert ok32, err32
    assert "ret i32 2" in res32.ir.text, f"pushfd lost reserved bit 1:\n{res32.ir.text}"


def test_subreg_self_identity_folds_prune_unreachable_branch(tmp_path: Path) -> None:
    """Self-referential binary ops on a 32-bit sub-register of a symbolic 64-bit register
    (`xor eax, eax`, `sub eax, eax`, `cmp eax, eax`) must reuse the LHS `SymVal` so identity
    folds collapse `ZF=1` online and never explore the unreachable `jnz` target."""
    cases = [
        (
            "xor_self",
            # mov rax, rcx; xor eax, eax; jnz +6; mov eax, 1; ret; L: jmp rdx
            b"\x48\x89\xC8\x31\xC0\x75\x06\xB8\x01\x00\x00\x00\xC3\xFF\xE2",
        ),
        (
            "sub_self",
            # mov rax, rcx; sub eax, eax; jnz +6; mov eax, 1; ret; L: jmp rdx
            b"\x48\x89\xC8\x29\xC0\x75\x06\xB8\x01\x00\x00\x00\xC3\xFF\xE2",
        ),
        (
            "cmp_self",
            # mov rax, rcx; cmp eax, eax; jnz +6; mov eax, 1; ret; L: jmp rdx
            b"\x48\x89\xC8\x39\xC0\x75\x06\xB8\x01\x00\x00\x00\xC3\xFF\xE2",
        ),
    ]

    for name, code in cases:
        proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / f"{name}_ws")
        emu = proj.emulate(
            0x140001000,
            regs={"rcx": 0x123456789ABCDEF0, "rdx": 0x140009000},
            max_insns=100,
        )
        assert emu.halted_cleanly, f"{name}: Unicorn failed to halt cleanly"
        assert emu.final_regs["rax"] == 1, f"{name}: Unicorn returned {emu.final_regs['rax']:#x}, expected 1"

        res = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=2))
        ok, err = res.ir.verify()
        assert ok, f"{name}: {err}"
        assert res.vm_exits == 1, f"{name}: expected 1 vm_exit, got {res.vm_exits}\n{res.ir.text}"
        assert len(res.unresolved_sites) == 0, (
            f"{name}: explored unreachable jnz branch with unresolved_sites={res.unresolved_sites}\n{res.ir.text}"
        )
        assert "ret i64 1" in res.ir.text, f"{name}: expected constant return 1:\n{res.ir.text}"


def _assemble_chunks(chunks: list[tuple[int, bytes]], size: int) -> bytes:
    buf = bytearray(b"\x90" * size)
    for off, data in chunks:
        buf[off : off + len(data)] = data
    return bytes(buf)


def _lea_r9(at: int, target: int) -> bytes:
    return b"\x4C\x8D\x0D" + struct.pack("<i", target - (at + 7))


def _lea_r10(at: int, target: int) -> bytes:
    return b"\x4C\x8D\x15" + struct.pack("<i", target - (at + 7))


def test_twoval_correlated_select_and_controls_match_unicorn(tmp_path: Path) -> None:
    """Correlated `TwoVal` origin tracking resolves branchless pointer select
    `p = (A & (c - 1)) + (B & -c); jmp [p]` (`twoval_select`) as well as the
    `twoval_index` control, with 2 exits, 0 unresolved sites, and full Unicorn parity."""
    code_va = 0x140001000
    ret1 = b"\xB8\x01\x00\x00\x00\xC3"  # mov eax, 1; ret
    ret2 = b"\xB8\x02\x00\x00\x00\xC3"  # mov eax, 2; ret
    two_targets = [
        (0x30, ret1),
        (0x38, ret2),
        (0x40, struct.pack("<QQ", code_va + 0x30, code_va + 0x38)),
    ]

    # Control: one two-valued value {0, 1} indexes the two-entry table.
    twoval_index = _assemble_chunks(
        [
            (0x00, b"\x39\xD1"),                  # cmp ecx, edx
            (0x02, b"\x0F\x94\xC0"),              # sete al
            (0x05, b"\x0F\xB6\xC0"),              # movzx eax, al
            (0x08, _lea_r9(0x08, 0x40)),          # lea r9, [table]
            (0x0F, b"\x49\x8B\x04\xC1"),          # mov rax, [r9 + rax*8]
            (0x13, b"\xFF\xE0"),                  # jmp rax
        ]
        + two_targets,
        0x50,
    )

    # Branchless select of a pointer: p = (A & (c - 1)) + (B & -c).
    twoval_select = _assemble_chunks(
        [
            (0x00, b"\x39\xD1"),                  # cmp ecx, edx
            (0x02, b"\x0F\x94\xC0"),              # sete al
            (0x05, b"\x0F\xB6\xC0"),              # movzx eax, al          -> c in {0, 1}
            (0x08, b"\x48\x8D\x50\xFF"),          # lea rdx, [rax - 1]     -> c - 1
            (0x0C, b"\x48\xF7\xD8"),              # neg rax                -> -c
            (0x0F, _lea_r9(0x0F, 0x40)),          # lea r9, [A]
            (0x16, b"\x49\x21\xD1"),              # and r9, rdx            -> A & (c - 1)
            (0x19, _lea_r10(0x19, 0x48)),         # lea r10, [B]
            (0x20, b"\x49\x21\xC2"),              # and r10, rax           -> B & -c
            (0x23, b"\x4D\x01\xD1"),              # add r9, r10
            (0x26, b"\x49\x8B\x01"),              # mov rax, [r9]
            (0x29, b"\xFF\xE0"),                  # jmp rax
        ]
        + two_targets,
        0x50,
    )

    for name, code in [("twoval_index", twoval_index), ("twoval_select", twoval_select)]:
        text = bytearray(b"\xCC" * 0x200)
        text[0 : len(code)] = code
        pe_path = tmp_path / f"{name}.exe"
        pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
        proj = karyo.create(pe_path, tmp_path / f"{name}_ws", discover_functions=False)

        span = [(code_va, code_va + len(code))]
        cfg = karyo.ConcolicConfig(
            entry_va=code_va,
            func_name=name,
            num_args=2,
            call_boundary=karyo.CallBoundarySpec(internal_ranges=span),
        )
        res = proj.explore_concolic(cfg)
        ok, err = res.ir.verify()
        assert ok, f"{name}: {err}"
        assert res.vm_exits == 2, f"{name}: expected 2 vm_exits, got {res.vm_exits}\n{res.ir.text}"
        assert len(res.unresolved_sites) == 0, (
            f"{name}: expected 0 unresolved_sites, got {res.unresolved_sites}\n{res.ir.text}"
        )

        out_pe = tmp_path / f"{name}_patched.exe"
        proj.patch_binary(out_pe, [res.ir])
        proj_patched = karyo.create(out_pe, tmp_path / f"{name}_ver_ws", discover_functions=False)
        for rcx, rdx in [(1, 1), (1, 2)]:
            orig = proj.emulate(code_va, regs={"rcx": rcx, "rdx": rdx}, max_insns=200)
            patched = proj_patched.emulate(code_va, regs={"rcx": rcx, "rdx": rdx}, max_insns=200)
            assert orig.halted_cleanly and patched.halted_cleanly, f"{name}: emulation failed on ({rcx}, {rdx})"
            assert patched.final_regs["rax"] == orig.final_regs["rax"], (
                f"{name}: parity mismatch on ({rcx}, {rdx}): "
                f"patched={patched.final_regs['rax']:#x}, orig={orig.final_regs['rax']:#x}"
            )


def test_twoval_bytewise_mem_load_spill32_and_spill64_match_unicorn(tmp_path: Path) -> None:
    """Reloading a 64-bit pointer from `[rsp-8]` after overwriting its low 32 bits with a
    32-bit `TwoVal` (`twoval_spill32`) reconstructs the full 64-bit `TwoVal` byte-wise,
    matching the `twoval_spill64` control and Unicorn on both `(0,)` and `(8,)`."""
    code_va = 0x140001000
    ret1 = b"\xB8\x01\x00\x00\x00\xC3"
    ret2 = b"\xB8\x02\x00\x00\x00\xC3"
    two_targets = [
        (0x30, ret1),
        (0x38, ret2),
        (0x40, struct.pack("<QQ", code_va + 0x30, code_va + 0x38)),
    ]

    # Control: 64-bit two-valued pointer spilled and reloaded whole.
    twoval_spill64 = _assemble_chunks(
        [
            (0x00, _lea_r9(0x00, 0x40)),          # lea r9, [table]
            (0x07, b"\x89\xC8"),                  # mov eax, ecx
            (0x09, b"\x83\xE0\x08"),              # and eax, 8             -> {0, 8}
            (0x0C, b"\x4C\x01\xC8"),              # add rax, r9
            (0x0F, b"\x48\x89\x44\x24\xF8"),      # mov [rsp-8], rax
            (0x14, b"\xEB\x01\xCC"),              # jmp +1
            (0x17, b"\x48\x8B\x44\x24\xF8"),      # mov rax, [rsp-8]
            (0x1C, b"\x48\x8B\x00"),              # mov rax, [rax]
            (0x1F, b"\xFF\xE0"),                  # jmp rax
        ]
        + two_targets,
        0x50,
    )

    # Low 32 bits of spilled 64-bit pointer overwritten with a 32-bit TwoVal; 64-bit reload in next block.
    twoval_spill32 = _assemble_chunks(
        [
            (0x00, _lea_r9(0x00, 0x40)),          # lea r9, [table]
            (0x07, b"\x4C\x89\x4C\x24\xF8"),      # mov [rsp-8], r9
            (0x0C, b"\x89\xC8"),                  # mov eax, ecx
            (0x0E, b"\x83\xE0\x08"),              # and eax, 8             -> {0, 8}
            (0x11, b"\x44\x01\xC8"),              # add eax, r9d
            (0x14, b"\x89\x44\x24\xF8"),          # mov [rsp-8], eax
            (0x18, b"\xEB\x01\xCC"),              # jmp +1
            (0x1B, b"\x48\x8B\x44\x24\xF8"),      # mov rax, [rsp-8]
            (0x20, b"\x48\x8B\x00"),              # mov rax, [rax]
            (0x23, b"\xFF\xE0"),                  # jmp rax
        ]
        + two_targets,
        0x50,
    )

    for name, code in [("twoval_spill64", twoval_spill64), ("twoval_spill32", twoval_spill32)]:
        text = bytearray(b"\xCC" * 0x200)
        text[0 : len(code)] = code
        pe_path = tmp_path / f"{name}.exe"
        pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
        proj = karyo.create(pe_path, tmp_path / f"{name}_ws", discover_functions=False)

        span = [(code_va, code_va + len(code))]
        cfg = karyo.ConcolicConfig(
            entry_va=code_va,
            func_name=name,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(internal_ranges=span),
        )
        res = proj.explore_concolic(cfg)
        ok, err = res.ir.verify()
        assert ok, f"{name}: {err}"
        assert res.vm_exits == 2, f"{name}: expected 2 vm_exits, got {res.vm_exits}\n{res.ir.text}"
        assert len(res.unresolved_sites) == 0, (
            f"{name}: expected 0 unresolved_sites, got {res.unresolved_sites}\n{res.ir.text}"
        )

        out_pe = tmp_path / f"{name}_patched.exe"
        proj.patch_binary(out_pe, [res.ir])
        proj_patched = karyo.create(out_pe, tmp_path / f"{name}_ver_ws", discover_functions=False)
        for rcx in (0, 8):
            orig = proj.emulate(code_va, regs={"rcx": rcx}, max_insns=200)
            patched = proj_patched.emulate(code_va, regs={"rcx": rcx}, max_insns=200)
            assert orig.halted_cleanly and patched.halted_cleanly, f"{name}: emulation failed on ({rcx},)"
            assert patched.final_regs["rax"] == orig.final_regs["rax"], (
                f"{name}: parity mismatch on ({rcx},): "
                f"patched={patched.final_regs['rax']:#x}, orig={orig.final_regs['rax']:#x}"
            )


def test_twoval_loop_reopening_does_not_correlate_distinct_iterations(tmp_path: Path) -> None:
    """Re-executing a comparison site in a loop must untie/clear the old `origin_id` from
    prior iterations so `c1 ^ c2` (from independent inputs `ecx == 0` and `edx == 0`)
    never falsely collapses to constant 0."""
    code_va = 0x140001000
    # 0x00: mov r8d, 2
    # 0x06: mov eax, ecx        ; iter 1: arg0, iter 2: arg1
    # 0x08: mov ecx, edx
    # 0x0a: test eax, eax
    # 0x0c: sete al             ; opens TwoVal origin at the same (pc, op_idx) on both iterations
    # 0x0f: movzx eax, al
    # 0x12: push rax            ; saves c1 on iter 1, c2 on iter 2
    # 0x13: dec r8d
    # 0x16: jnz 0x06
    # 0x18: pop rax             ; c2
    # 0x19: pop r9              ; c1
    # 0x1b: xor eax, r9d        ; must NOT collapse to 0!
    # 0x1e: ret
    code = (
        b"\x41\xB8\x02\x00\x00\x00"
        b"\x89\xC8"
        b"\x89\xD1"
        b"\x85\xC0"
        b"\x0F\x94\xC0"
        b"\x0F\xB6\xC0"
        b"\x50"
        b"\x41\xFF\xC8"
        b"\x75\xEE"
        b"\x58"
        b"\x41\x59"
        b"\x44\x31\xC8"
        b"\xC3"
    )
    text = bytearray(b"\xCC" * 0x200)
    text[0 : len(code)] = code
    pe_path = tmp_path / "twoval_loop_reopen.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "twoval_loop_reopen_ws", discover_functions=False)

    res = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=code_va,
            func_name="twoval_loop_reopen",
            num_args=2,
        )
    )
    ok, err = res.ir.verify()
    assert ok, err
    assert res.vm_exits == 1
    assert "ret i64 0" not in res.ir.text, f"Loop re-opening falsely correlated c1 and c2:\n{res.ir.text}"

    out_pe = tmp_path / "twoval_loop_reopen_patched.exe"
    proj.patch_binary(out_pe, [res.ir])
    proj_patched = karyo.create(out_pe, tmp_path / "twoval_loop_reopen_ver_ws", discover_functions=False)
    for rcx, rdx, expected in [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]:
        orig = proj.emulate(code_va, regs={"rcx": rcx, "rdx": rdx}, max_insns=200)
        patched = proj_patched.emulate(code_va, regs={"rcx": rcx, "rdx": rdx}, max_insns=200)
        assert orig.halted_cleanly and patched.halted_cleanly
        assert orig.final_regs["rax"] == expected
        assert patched.final_regs["rax"] == expected, (
            f"Loop reopen parity mismatch on ({rcx}, {rdx}): "
            f"got {patched.final_regs['rax']:#x}, expected {expected:#x}"
        )


def test_x86_iat_load_indirect_call_and_vm_ret_transfer(tmp_path: Path) -> None:
    """Loading an IAT slot (`mov eax, [__imp_lstrlenW]`) and transferring via `call eax`,
    cached callee-saved `call esi`, or VM-style `push ret; push eax; ret` must resolve to
    `@__karyo_iat_lstrlenW` with exact Win32 ABI arity (1) and `x86_stdcallcc` callee-pop
    (4 bytes) so ESP stays balanced across sequential calls and `verify_by_emulation` passes."""
    from test_extracted_vm_regressions import _build_pe32_three_sections

    # 1. Build a PE32 binary and add KERNEL32.dll!lstrlenW to its IAT.
    base_exe = tmp_path / "iat_x86_base.exe"
    base_exe.write_bytes(_build_pe32_three_sections(b"\xC3" + b"\xCC" * 0x2FF, b"\x00" * 0x200, b"\x00" * 0x200))
    p0 = karyo.create(base_exe, tmp_path / "ws_iat_x86_0", discover_functions=False)
    imp_exe = tmp_path / "iat_x86_imp.exe"
    rep = p0.patch_binary(imp_exe, add_imports={"KERNEL32.dll": ["lstrlenW"]})
    iat_va = rep.import_iat_vas["lstrlenW"]

    # Function 1 @ 0x401000: `mov eax, [iat_va]; push arg; call eax` twice in sequence.
    fn1_va = 0x401000
    fn1_code = (
        b"\x53"                                  # push ebx
        b"\xA1" + struct.pack("<I", iat_va)      # mov eax, [iat_va]
        + b"\xFF\x74\x24\x08"                    # push dword ptr [esp+8]
        b"\xFF\xD0"                              # call eax
        b"\x89\xC3"                              # mov ebx, eax
        b"\xA1" + struct.pack("<I", iat_va)      # mov eax, [iat_va]
        + b"\xFF\x74\x24\x0C"                    # push dword ptr [esp+12]
        b"\xFF\xD0"                              # call eax
        b"\x01\xD8"                              # add eax, ebx
        b"\x5B"                                  # pop ebx
        b"\xC3"                                  # ret
    )

    # Function 2 @ 0x401080: `mov esi, [iat_va]` once, then `push arg; call esi` twice across blocks.
    fn2_va = 0x401080
    fn2_code = (
        b"\x53"                                  # push ebx
        b"\x56"                                  # push esi
        b"\x8B\x35" + struct.pack("<I", iat_va)  # mov esi, [iat_va]
        + b"\xFF\x74\x24\x0C"                    # push dword ptr [esp+12]
        b"\xFF\xD6"                              # call esi
        b"\x89\xC3"                              # mov ebx, eax
        b"\xFF\x74\x24\x10"                      # push dword ptr [esp+16]
        b"\xFF\xD6"                              # call esi
        b"\x01\xD8"                              # add eax, ebx
        b"\x5E"                                  # pop esi
        b"\x5B"                                  # pop ebx
        b"\xC3"                                  # ret
    )

    # Function 3 @ 0x401100: VM-style `push arg; push ret_addr; push eax; ret` twice in sequence.
    fn3_va = 0x401100
    ret1_va = fn3_va + 0x11
    ret2_va = fn3_va + 0x23
    fn3_code = (
        b"\x53"                                  # push ebx
        b"\xA1" + struct.pack("<I", iat_va)      # mov eax, [iat_va]
        + b"\xFF\x74\x24\x08"                    # push dword ptr [esp+8]
        b"\x68" + struct.pack("<I", ret1_va)     # push ret1_va
        + b"\x50"                                # push eax
        b"\xC3"                                  # ret
        b"\x89\xC3"                              # ret1: mov ebx, eax
        b"\xA1" + struct.pack("<I", iat_va)      # mov eax, [iat_va]
        + b"\xFF\x74\x24\x0C"                    # push dword ptr [esp+12]
        b"\x68" + struct.pack("<I", ret2_va)     # push ret2_va
        + b"\x50"                                # push eax
        b"\xC3"                                  # ret
        b"\x01\xD8"                              # ret2: add eax, ebx
        b"\x5B"                                  # pop ebx
        b"\xC3"                                  # ret
    )

    p1 = karyo.create(imp_exe, tmp_path / "ws_iat_x86_1", discover_functions=False)
    final_exe = tmp_path / "iat_x86_final.exe"
    rep2 = p1.patch_binary(
        final_exe,
        raw_patches=[(fn1_va, fn1_code), (fn2_va, fn2_code), (fn3_va, fn3_code)],
    )
    assert rep2.raw_patches_applied == 3

    proj = karyo.create(final_exe, tmp_path / "ws_iat_x86_2", discover_functions=False)
    assert any(imp["name"] == "lstrlenW" and imp["iat_va"] == iat_va for imp in proj.imports)

    for label, fva in [
        ("call_eax_twice", fn1_va),
        ("call_esi_cached_twice", fn2_va),
        ("vm_ret_into_iat_twice", fn3_va),
    ]:
        fn = proj.add_function(fva, name=label, size_hint=0x40)
        cfg = karyo.ConcolicConfig(
            entry_va=fva,
            func_name=label,
            num_args=2,
            budgets=karyo.ConcolicBudgetSpec(max_nodes=64),
        )
        res = proj.explore_concolic(cfg)
        ok, err = res.ir.verify()
        assert ok, f"[{label}] IR verify failed: {err}\n{res.ir.text}"
        assert res.vm_exits == 1, f"[{label}] Expected 1 clean exit (ESP balanced), got {res.vm_exits}\n{res.ir.text}"
        assert len(res.unresolved_sites) == 0, f"[{label}] Unresolved sites: {res.unresolved_sites}\n{res.ir.text}"
        assert res.ir.text.count("call x86_stdcallcc i32 @__karyo_iat_lstrlenW(i32 ") == 2, (
            f"[{label}] Expected 2 x86_stdcallcc 1-arg calls to @__karyo_iat_lstrlenW:\n{res.ir.text}"
        )
        assert "call i32 %" not in res.ir.text, (
            f"[{label}] Unexpected generic indirect call in IR:\n{res.ir.text}"
        )

        # Verify end-to-end COFF codegen + IAT thunk linking + Unicorn emulation parity!
        diff = fn.verify_by_emulation(
            res.ir,
            inputs=[karyo.InputCase(args=[0x402000, 0x402020])],
        )
        assert diff.passed, f"[{label}] verify_by_emulation failed: {diff.results}\n{res.ir.text}"


def test_concrete_loop_outside_dispatcher_ranges_unrolls_and_resolves_table(tmp_path: Path) -> None:
    """A 300-pass concrete relocation loop of direct branches WITHOUT `dispatcher_ranges`
    unrolls under `max_concrete_loop_iters` and resolves a subsequent indirect table jump,
    while a symbolic loop does not blow up."""
    image_base = 0x140000000
    code_va = 0x140001000
    handler_va = 0x140001100
    table_va = 0x140003000
    reloc_delta = 0x1000
    n_entries = 300

    buf = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   xor ecx, ecx                                ; 31 C9
    #   mov rdx, table_va                           ; 48 BA <qword>
    # L (0x14000100C):
    #   add qword ptr [rdx + rcx*8], 0x1000         ; 48 81 04 CA 00 10 00 00
    #   inc rcx                                     ; 48 FF C1
    #   cmp rcx, 300                                ; 48 81 F9 2C 01 00 00
    #   jb L                                        ; 72 EC
    #   jmp qword ptr [rdx + 7*8]                   ; FF 62 38
    entry_code = (
        b"\x31\xC9"
        + b"\x48\xBA" + struct.pack("<Q", table_va)
        + b"\x48\x81\x04\xCA" + struct.pack("<I", reloc_delta)
        + b"\x48\xFF\xC1"
        + b"\x48\x81\xF9" + struct.pack("<I", n_entries)
        + b"\x72\xEC"
        + b"\xFF\x62\x38"
    )
    buf[0 : len(entry_code)] = entry_code
    # Handler at 0x140001100: mov eax, 7; ret
    buf[0x100:0x106] = b"\xB8\x07\x00\x00\x00\xC3"

    proj = karyo.from_raw_code("x86_64", image_base, code_va, bytes(buf), tmp_path / "concrete_loop_ws")
    ov = proj.overlay
    raw_table = struct.pack("<Q", handler_va - reloc_delta) * n_entries
    ov.add_mutable(table_va, raw_table, label="reloc_table")

    # Crucially: NO dispatcher_ranges set!
    cfg = karyo.ConcolicConfig(
        entry_va=code_va,
        budgets=karyo.ConcolicBudgetSpec(max_node_splits=16, max_concrete_loop_iters=512),
    )
    res = proj.explore_concolic(cfg, overlay=ov)
    ok, err = res.ir.verify()
    assert ok, f"IR verify failed: {err}\n{res.ir.text}"
    assert len(res.unresolved_sites) == 0, f"Unexpected unresolved sites: {res.unresolved_sites}\n{res.ir.text}"
    assert res.vm_exits == 1, f"Expected 1 clean exit, got {res.vm_exits}\n{res.ir.text}"
    assert "ret i64 7" in res.ir.text, f"Expected `ret i64 7`:\n{res.ir.text}"

    # Verify a symbolic loop (bound in rcx) does NOT blow up under max_concrete_loop_iters:
    #   xor eax, eax; xor edx, edx
    # L: cmp rdx, rcx; jae done; add eax, 3; inc rdx; jmp L
    # done: ret
    sym_loop = (
        b"\x31\xC0"
        b"\x31\xD2"
        b"\x48\x39\xCA"
        b"\x73\x08"
        b"\x83\xC0\x03"
        b"\x48\xFF\xC2"
        b"\xEB\xF3"
        b"\xC3"
    )
    proj_sym = karyo.from_raw_code("x86_64", image_base, code_va, sym_loop, tmp_path / "sym_loop_ws")
    res_sym = proj_sym.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=code_va,
            budgets=karyo.ConcolicBudgetSpec(max_node_splits=16, max_concrete_loop_iters=512),
        )
    )
    ok_s, err_s = res_sym.ir.verify()
    assert ok_s, f"Symbolic loop IR verify failed: {err_s}\n{res_sym.ir.text}"
    assert len(res_sym.places) < 32, f"Symbolic loop blew up to {len(res_sym.places)} places!"


def test_verify_by_emulation_raw_code_and_overlay(tmp_path: Path) -> None:
    """`verify_by_emulation` supports `from_raw_code` projects (both x64 and x86) and
    accepts an optional `overlay` for post-startup runtime state."""
    # x86-64 raw function: mov rax, [0x140003000]; add rax, rcx; ret
    data_va = 0x140003000
    code64 = b"\x48\xA1" + struct.pack("<Q", data_va) + b"\x48\x01\xC8\xC3"
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code64, tmp_path / "raw64_ws")

    ov = proj.overlay
    ov.add_mutable(data_va, struct.pack("<Q", 0x1000), label="runtime_global")

    # Lift matching IR (keeps load from runtime_global, or folds constant if const)
    res_good = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=1), overlay=ov)
    ok, err = res_good.ir.verify()
    assert ok, err

    # Build a mismatching IR from a different raw function: mov rax, 0x9999; ret
    proj_bad = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, b"\xB8\x99\x99\x00\x00\xC3", tmp_path / "bad64_ws")
    res_bad = proj_bad.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, num_args=1))

    fn = proj.func(0x140001000)
    cases = [karyo.InputCase(args=[1]), karyo.InputCase(args=[42])]

    diff_ok = fn.verify_by_emulation(candidate=res_good.ir, inputs=cases, overlay=ov)
    assert diff_ok.passed, f"Expected raw-code verify_by_emulation to pass: {diff_ok.reason} / {diff_ok.results}"
    assert diff_ok.vectors_tested == 2
    assert diff_ok.results[0].expected_ret == 0x1001
    assert diff_ok.results[0].actual_ret == 0x1001
    assert diff_ok.results[1].expected_ret == 0x102A
    assert diff_ok.results[1].actual_ret == 0x102A

    diff_bad = fn.verify_by_emulation(candidate=res_bad.ir, inputs=[karyo.InputCase(args=[1])], overlay=ov)
    assert not diff_bad.passed
    assert diff_bad.results[0].status == "ret_mismatch"
    assert diff_bad.results[0].expected_ret == 0x1001
    assert diff_bad.results[0].actual_ret == 0x9999

    # Also test 32-bit x86 raw-code project with overlay!
    data_va32 = 0x403000
    # mov eax, [0x403000]; add eax, [esp+4]; ret
    code32 = b"\xA1" + struct.pack("<I", data_va32) + b"\x03\x44\x24\x04\xC3"
    proj32 = karyo.from_raw_code("x86", 0x400000, 0x401000, code32, tmp_path / "raw32_ws")
    ov32 = proj32.overlay
    ov32.add_mutable(data_va32, struct.pack("<I", 0x200), label="runtime_global32")
    res32 = proj32.explore_concolic(karyo.ConcolicConfig(entry_va=0x401000, num_args=1), overlay=ov32)
    diff32 = proj32.func(0x401000).verify_by_emulation(
        candidate=res32.ir,
        inputs=[karyo.InputCase(args=[5]), karyo.InputCase(args=[10])],
        overlay=ov32,
    )
    assert diff32.passed, f"x86 raw-code verify_by_emulation failed: {diff32.reason} / {diff32.results}"
    assert diff32.results[0].expected_ret == 0x205
    assert diff32.results[1].actual_ret == 0x20A


def test_emulator_trace_truncated_flag(tmp_path: Path) -> None:
    """`EmulationResult.trace_truncated` is False on short runs and True when exceeding
    the 250,000-entry `executed_pcs` trace cap."""
    # Short run: xor eax, eax; inc eax; ret
    short_code = b"\x31\xC0\xFF\xC0\xC3"
    proj_short = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, short_code, tmp_path / "short_emu_ws")
    r_short = proj_short.emulate(0x140001000, record_trace=True)
    assert r_short.halted_cleanly
    assert r_short.trace_truncated is False
    assert len(r_short.executed_pcs) == r_short.insns_executed

    # Long run (> 250,000 instructions):
    #   mov ecx, 130000   ; B9 D0 FB 01 00
    # L:
    #   dec ecx           ; FF C9
    #   jnz L             ; 75 FC
    #   mov eax, 99       ; B8 63 00 00 00
    #   ret               ; C3
    long_code = b"\xB9" + struct.pack("<I", 130000) + b"\xFF\xC9\x75\xFC\xB8\x63\x00\x00\x00\xC3"
    proj_long = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, long_code, tmp_path / "long_emu_ws")
    r_long = proj_long.emulate(0x140001000, max_insns=300000, record_trace=True)
    assert r_long.halted_cleanly, f"Expected clean halt, error={r_long.error}"
    assert r_long.final_regs["rax"] == 99
    assert r_long.insns_executed > 250000
    assert len(r_long.executed_pcs) == 250000
    assert r_long.trace_truncated is True


def test_x86_concolic_normalizes_teb_and_stack_in_cpp(tmp_path: Path) -> None:
    """32-bit x86 concolic exploration normalizes stack_base/stack_top/sentinel_va/teb_base
    in C++ so `fs:[0x30]` lowers cleanly to `addrspace(257)` across all Python entrypoints."""
    # mov eax, dword ptr fs:[0x30] ; 64 A1 30 00 00 00
    # ret                          ; C3
    code = b"\x64\xA1\x30\x00\x00\x00\xC3"
    proj = karyo.from_raw_code("x86", 0x00400000, 0x00401000, code, tmp_path / "x86_teb_ws")

    res_proj = proj.explore_concolic(karyo.ConcolicConfig(entry_va=0x00401000))
    ok, err = res_proj.ir.verify()
    assert ok, err
    assert "addrspace(257)" in res_proj.ir.text, res_proj.ir.text

    res_fn = proj.func(0x00401000).explore_concolic()
    ok, err = res_fn.ir.verify()
    assert ok, err
    assert "addrspace(257)" in res_fn.ir.text, res_fn.ir.text

    res_batch = proj.explore_concolic_batch([karyo.ConcolicConfig(entry_va=0x00401000)])
    assert len(res_batch) == 1
    ok, err = res_batch[0].ir.verify()
    assert ok, err
    assert "addrspace(257)" in res_batch[0].ir.text, res_batch[0].ir.text


def test_bounded_symbolic_stack_store_preserves_disjoint_concrete_slots(tmp_path: Path) -> None:
    """A provably bounded stack write (`[rsp + (rcx & 7)]`) must invalidate `[rsp, rsp+8)` soundly
    while preserving disjoint concrete stack slots (`[rsp+0x10]`, e.g. jump target / VM state)."""
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x28                       ; 48 83 EC 28
    #   mov rax, 0x1122334455667788         ; 48 B8 88 77 66 55 44 33 22 11
    #   mov [rsp], rax                      ; 48 89 04 24
    #   mov rax, 0x140001100                ; 48 B8 00 11 00 40 01 00 00 00
    #   mov [rsp+0x10], rax                 ; 48 89 44 24 10
    #   and rcx, 7                          ; 48 83 E1 07
    #   mov byte ptr [rsp + rcx], dl        ; 88 14 0C
    #   jmp qword ptr [rsp+0x10]            ; FF 64 24 10
    entry = (
        b"\x48\x83\xEC\x28"
        b"\x48\xB8" + struct.pack("<Q", 0x1122334455667788)
        + b"\x48\x89\x04\x24"
        + b"\x48\xB8" + struct.pack("<Q", 0x140001100)
        + b"\x48\x89\x44\x24\x10"
        + b"\x48\x83\xE1\x07"
        + b"\x88\x14\x0C"
        + b"\xFF\x64\x24\x10"
    )
    text[0 : len(entry)] = entry
    # 0x140001100:
    #   mov rax, [rsp]                      ; 48 8B 04 24
    #   add rsp, 0x28                       ; 48 83 C4 28
    #   ret                                 ; C3
    text[0x100 : 0x109] = b"\x48\x8B\x04\x24\x48\x83\xC4\x28\xC3"

    pe_path = tmp_path / "bounded_stack_store.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "bounded_stack_store_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="bounded_stk", size_hint=0x120)

    res = proj.explore_concolic(
        karyo.ConcolicConfig(entry_va=0x140001000, func_name="bounded_stk", num_args=2)
    )
    ok, err = res.ir.verify()
    assert ok, err
    assert len(res.jump_indirect_sites) == 0, f"Disjoint [rsp+0x10] should stay concrete: {res.jump_indirect_sites}"
    assert "karyo.jump_indirect" not in res.ir.text, res.ir.text

    diff = fn.verify_by_emulation(
        res.ir,
        inputs=[
            karyo.InputCase(args=[0, 0xAA]),
            karyo.InputCase(args=[3, 0xBB]),
            karyo.InputCase(args=[7, 0xCC]),
            karyo.InputCase(args=[15, 0xDD]),
        ],
    )
    assert diff.passed, f"Bounded stack write must still invalidate [rsp, rsp+8): {diff.results}\n{res.ir.text}"


def test_explicit_stack_invalidation_and_indirect_resolution_flags(tmp_path: Path) -> None:
    """Explicit ConcolicConfig policy flags (`symbolic_store_invalidates_stack`,
    `resolve_indirect_finite_domain`, `attach_dynamic_arena_accesses`) behave predictably."""
    # 1. Unbounded `[rsp + rcx]` store with a concrete jump target at `[rsp + 0x20]`.
    text = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x38                       ; 48 83 EC 38
    #   mov rax, 0x140001100                ; 48 B8 00 11 00 40 01 00 00 00
    #   mov [rsp+0x20], rax                 ; 48 89 44 24 20
    #   mov byte ptr [rsp + rcx], dl        ; 88 14 0C
    #   jmp qword ptr [rsp+0x20]            ; FF 64 24 20
    entry = (
        b"\x48\x83\xEC\x38"
        b"\x48\xB8" + struct.pack("<Q", 0x140001100)
        + b"\x48\x89\x44\x24\x20"
        + b"\x88\x14\x0C"
        + b"\xFF\x64\x24\x20"
    )
    text[0 : len(entry)] = entry
    # 0x140001100: mov eax, 42; add rsp, 0x38; ret
    text[0x100 : 0x10A] = b"\xB8\x2A\x00\x00\x00\x48\x83\xC4\x38\xC3"

    pe_path = tmp_path / "unbounded_stack_policy.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "unbounded_stack_policy_ws", discover_functions=False)

    # Default (sound): unbounded stack write invalidates [rsp+0x20], leaving jmp symbolic.
    res_sound = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            memory=karyo.ConcolicMemorySpec(symbolic_store_invalidates_stack=True),
        )
    )
    assert res_sound.ir.verify()[0]
    assert len(res_sound.jump_indirect_sites) == 1

    # Explicit opt-out: preserves concrete [rsp+0x20], resolving jmp directly to 0x140001100.
    res_preserve = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            memory=karyo.ConcolicMemorySpec(symbolic_store_invalidates_stack=False),
            post_opt=karyo.ConcolicPostOptSpec(attach_dynamic_arena_accesses=False),
        )
    )
    assert res_preserve.ir.verify()[0]
    assert len(res_preserve.jump_indirect_sites) == 0
    assert "ret i64 42" in res_preserve.ir.text, res_preserve.ir.text

    # 2. Explicit `resolve_indirect_finite_domain=False` skips static finite-domain expansion.
    text2 = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   sub rsp, 0x28                       ; 48 83 EC 28
    #   test rcx, rcx                       ; 48 85 C9
    #   setnz al                            ; 0F 95 C0
    #   movzx eax, al                       ; 0F B6 C0
    #   shl rax, 4                          ; 48 C1 E0 04
    #   test rdx, rdx                       ; 48 85 D2
    #   setnz cl                            ; 0F 95 C1
    #   movzx ecx, cl                       ; 0F B6 C9
    #   shl rcx, 5                          ; 48 C1 E1 05
    #   add rax, rcx                        ; 48 01 C8
    #   mov rdx, 0x140001100                ; 48 BA ...
    #   add rax, rdx                        ; 48 01 D0
    #   jmp rax                             ; FF E0
    branchless_entry = (
        b"\x48\x83\xEC\x28"
        b"\x48\x85\xC9\x0F\x95\xC0\x0F\xB6\xC0\x48\xC1\xE0\x04"
        b"\x48\x85\xD2\x0F\x95\xC1\x0F\xB6\xC9\x48\xC1\xE1\x05"
        b"\x48\x01\xC8"
        b"\x48\xBA" + struct.pack("<Q", 0x140001100)
        + b"\x48\x01\xD0"
        + b"\xFF\xE0"
    )
    text2[0 : len(branchless_entry)] = branchless_entry
    for idx, val in enumerate([1, 2, 3, 4]):
        off = 0x100 + idx * 0x10
        text2[off : off + 10] = b"\xB8" + struct.pack("<I", val) + b"\x48\x83\xC4\x28\xC3"

    pe2 = tmp_path / "fd_flag.exe"
    pe2.write_bytes(build_pe64_three_sections(bytes(text2), b"\x00" * 64, b"\x00" * 0x200))
    proj2 = karyo.create(pe2, tmp_path / "fd_flag_ws", discover_functions=False)

    res_no_fd = proj2.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    assert res_no_fd.ir.verify()[0]
    assert len(res_no_fd.jump_indirect_sites) == 1

    res_zero_rounds = proj2.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=True, max_rounds=0),
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
    )
    assert res_zero_rounds.ir.verify()[0]
    assert len(res_zero_rounds.jump_indirect_sites) == 1

    res_fd = proj2.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=2,
            indirect=karyo.ConcolicIndirectSpec(finite_domain=True, max_rounds=1),
        )
    )
    assert res_fd.ir.verify()[0]
    assert len(res_fd.jump_indirect_sites) == 0
    assert res_fd.vm_exits == 4

    # 3. Explicit `speculative_indirect_tail_calls=False` keeps non-call `jmp rcx` with sentinel
    #    on stack as `@karyo.jump_indirect` rather than emitting a speculative indirect tail call.
    text3 = bytearray(b"\xCC" * 0x200)
    # 0x140001000: jmp rcx (FF E1)
    text3[0:2] = b"\xFF\xE1"
    # 0x140001100: mov eax, 99; ret
    text3[0x100 : 0x106] = b"\xB8\x63\x00\x00\x00\xC3"
    pe3 = tmp_path / "spec_tail_policy.exe"
    pe3.write_bytes(build_pe64_three_sections(bytes(text3), b"\x00" * 64, b"\x00" * 0x200))
    proj3 = karyo.create(pe3, tmp_path / "spec_tail_policy_ws", discover_functions=False)

    res_spec = proj3.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(speculative_indirect_tail_calls=True),
        )
    )
    assert res_spec.ir.verify()[0]
    assert res_spec.external_calls == 1
    assert len(res_spec.jump_indirect_sites) == 1
    assert res_spec.jump_indirect_sites[0].xfer_kind == "tail_call"

    res_nospec = proj3.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(speculative_indirect_tail_calls=False),
        )
    )
    assert res_nospec.ir.verify()[0]
    assert res_nospec.external_calls == 0
    assert len(res_nospec.jump_indirect_sites) == 1
    assert res_nospec.jump_indirect_sites[0].xfer_kind == "jmp"

    res_resumed = res_nospec.resume(
        config=karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            indirect=karyo.ConcolicIndirectSpec(recover_rsp_on_resume=False),
            call_boundary=karyo.CallBoundarySpec(speculative_indirect_tail_calls=False),
        ),
        site_targets={res_nospec.jump_indirect_sites[0].site_id: [0x140001100]},
    )
    assert res_resumed.ir.verify()[0]
    assert len(res_resumed.jump_indirect_sites) == 0
    assert "ret i64 99" in res_resumed.ir.text, res_resumed.ir.text


def test_widened_loop_preserves_expanded_indirect_backedge(tmp_path: Path) -> None:
    """When resuming an indirect jump forms a loop back-edge that widens and re-emits the loop
    block, previously expanded targets must stay wired in an open SwitchInst so SROA preserves
    the loop PHI and exposes the loop exit target instead of folding back to iteration 0."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000 (entry):
    #   sub rsp, 0x28                       ; 48 83 EC 28
    #   mov dword ptr [rsp], 0              ; C7 04 24 00 00 00 00
    #   jmp 0x140001010                     ; EB 03
    entry = b"\x48\x83\xEC\x28\xC7\x04\x24\x00\x00\x00\x00\xEB\x03"
    text[0 : len(entry)] = entry

    # 0x140001010 (loop_hdr):
    #   mov eax, dword ptr [rsp]            ; 8B 04 24
    #   inc eax                             ; FF C0
    #   mov dword ptr [rsp], eax            ; 89 04 24
    #   mov r9d, ecx                        ; 41 89 C9
    #   and r9d, 3                          ; 41 83 E1 03
    #   add r9d, 2                          ; 41 83 C1 02  (symbolic bound in [2, 5]; iter 0 never exits)
    #   cmp eax, r9d                        ; 44 39 C8
    #   sete dl                             ; 0F 94 C2
    #   movzx edx, dl                       ; 0F B6 D2
    #   mov r8, rcx                         ; 49 89 C8
    #   shl r8, 2                           ; 49 C1 E0 02
    #   and r8d, 3                          ; 41 83 E0 03 (0 in LLVM InstCombine, symbolic in emit_node)
    #   or edx, r8d                         ; 44 09 C2
    #   imul rdx, rdx, 0x70                 ; 48 6B D2 70
    #   mov rax, 0x140001010                ; 48 B8 ...
    #   add rax, rdx                        ; 48 01 D0
    #   jmp rax                             ; FF E0
    loop_hdr = (
        b"\x8B\x04\x24"
        b"\xFF\xC0"
        b"\x89\x04\x24"
        b"\x41\x89\xC9"
        b"\x41\x83\xE1\x03"
        b"\x41\x83\xC1\x02"
        b"\x44\x39\xC8"
        b"\x0F\x94\xC2"
        b"\x0F\xB6\xD2"
        b"\x49\x89\xC8"
        b"\x49\xC1\xE0\x02"
        b"\x41\x83\xE0\x03"
        b"\x44\x09\xC2"
        b"\x48\x6B\xD2\x70"
        b"\x48\xB8" + struct.pack("<Q", 0x140001010)
        + b"\x48\x01\xD0"
        + b"\xFF\xE0"
    )
    text[0x10 : 0x10 + len(loop_hdr)] = loop_hdr

    # 0x140001080 (exit):
    #   mov eax, dword ptr [rsp]            ; 8B 04 24
    #   add rsp, 0x28                       ; 48 83 C4 28
    #   ret                                 ; C3
    text[0x80 : 0x88] = b"\x8B\x04\x24\x48\x83\xC4\x28\xC3"

    pe_path = tmp_path / "widened_loop_backedge.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "widened_loop_backedge_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="widened_loop", size_hint=0x100)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="widened_loop",
        num_args=1,
        budgets=karyo.ConcolicBudgetSpec(max_concrete_loop_iters=0, max_node_splits=0),
        indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
    )

    def harvest_targets(ir_mod: karyo.IRModule) -> list[int]:
        by_pos = {(ins.bb_index, ins.inst_index): ins for bb in ir_mod.blocks for ins in bb.insts}
        ji_inst = next(ins for ins in by_pos.values() if ins.callee == "karyo.jump_indirect")
        tgt_op = ji_inst.operands[0]
        if tgt_op.is_const:
            return [int(tgt_op.const_int)]
        def_ins = by_pos[(tgt_op.def_bb_index, tgt_op.def_inst_index)]
        vals = ir_mod.eval_boolean_cone(def_ins, strict_01=True)
        assert vals is not None, f"Could not resolve indirect target:\n{ir_mod.text}"
        return sorted(int(v) for v in vals)

    # Round 0: straight-line iteration 0 proves `1 != (ecx & 3) + 2`, folding target to loop_hdr only.
    res0 = proj.explore_concolic(cfg)
    assert res0.ir.verify()[0]
    assert len(res0.jump_indirect_sites) == 1
    sid0 = res0.jump_indirect_sites[0].site_id
    r0_targets = harvest_targets(res0.ir)
    assert r0_targets == [0x140001010], f"Expected iter-0 loop back-edge only, got {r0_targets}:\n{res0.ir.text}"

    # Round 1: inject loop back-edge. Widening re-emits loop_hdr while preserving the
    # 0x140001010 case on an open SwitchInst so the loop PHI survives and exposes 0x140001080.
    res1 = res0.resume(site_targets={sid0: r0_targets})
    assert res1.ir.verify()[0]
    assert len(res1.jump_indirect_sites) == 1
    sid1 = res1.jump_indirect_sites[0].site_id
    r1_targets = harvest_targets(res1.ir)
    assert 0x140001080 in r1_targets, (
        f"Widened loop collapsed back to iter-0 back-edge instead of exposing exit 0x140001080; "
        f"got {[hex(v) for v in r1_targets]}:\n{res1.ir.text}"
    )

    # Round 2: close switch with the exit target -> loop exits cleanly and matches Unicorn
    # across all 4 symbolic trip counts.
    res2 = res1.resume(site_targets={sid1: r1_targets})
    assert res2.ir.verify()[0]
    assert len(res2.jump_indirect_sites) == 0
    assert res2.vm_exits == 1

    diff = fn.verify_by_emulation(
        res2.ir,
        inputs=[
            karyo.InputCase(args=[0]),
            karyo.InputCase(args=[1]),
            karyo.InputCase(args=[2]),
            karyo.InputCase(args=[3]),
            karyo.InputCase(args=[7]),
        ],
    )
    assert diff.passed, f"Recovered widened loop diverged from Unicorn: {diff.results}\n{res2.ir.text}"
    assert [r.expected_ret for r in diff.results] == [2, 3, 4, 5, 5]


def test_widened_ancestor_reuses_orphaned_expanded_successor(tmp_path: Path) -> None:
    """When a widened ancestor re-emits, an indirect-branch successor whose only predecessor was
    that ancestor must be widened in-place rather than abandoned into a new split_id that orphans
    its already-expanded downstream subgraph."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000 (entry):
    #   xor edx, edx                        ; 31 D2
    #   mov r10d, 1                         ; 41 BA 01 00 00 00
    #   jmp 0x140001010                     ; EB 06
    entry = b"\x31\xD2\x41\xBA\x01\x00\x00\x00\xEB\x06"
    text[0 : len(entry)] = entry

    # 0x140001010 (ancestor):
    #   inc edx                             ; FF C2
    #   jmp 0x140001020                     ; EB 0C
    text[0x10:0x14] = b"\xFF\xC2\xEB\x0C"

    # 0x140001020 (dispatch - indirect branch; uses r10 as concrete dep):
    #   movabs r8, 0x140003000              ; 49 B8 <imm64>
    #   mov r8, [r8]                        ; 4D 8B 00  (0 in .data at runtime; symbolic under writable_image="unknown")
    #   mov rax, r10                        ; 4C 89 D0
    #   xor rax, r10                        ; 4C 31 D0  (records r10 in node_cf_deps_, evaluates to 0)
    #   or rax, r8                          ; 4C 09 C0
    #   movabs r9, 0x140001060              ; 49 B9 <imm64>
    #   add rax, r9                         ; 4C 01 C8
    #   jmp rax                             ; FF E0
    dispatch = (
        b"\x49\xB8" + struct.pack("<Q", 0x140003000)
        + b"\x4D\x8B\x00"
        + b"\x4C\x89\xD0"
        + b"\x4C\x31\xD0"
        + b"\x4C\x09\xC0"
        + b"\x49\xB9" + struct.pack("<Q", 0x140001060)
        + b"\x4C\x01\xC8"
        + b"\xFF\xE0"
    )
    text[0x20 : 0x20 + len(dispatch)] = dispatch

    # 0x140001060 (body):
    #   cmp edx, 2                          ; 83 FA 02
    #   jge 0x140001090                     ; 7D 2B (0x1065 + 0x2B = 0x1090)
    #   mov r10d, 2                         ; 41 BA 02 00 00 00
    #   jmp 0x140001010                     ; EB A3 (0x106D + (-93) = 0x1010)
    body = b"\x83\xFA\x02\x7D\x2B\x41\xBA\x02\x00\x00\x00\xEB\xA3"
    text[0x60 : 0x60 + len(body)] = body

    # 0x140001090 (exit):
    #   mov eax, edx                        ; 89 D0
    #   add eax, r10d                       ; 44 01 D0  (2 + 2 = 4)
    #   ret                                 ; C3
    text[0x90:0x96] = b"\x89\xD0\x44\x01\xD0\xC3"

    pe_path = tmp_path / "widened_ancestor_orphan.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "widened_ancestor_orphan_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="widened_ancestor_fn", size_hint=0x100)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="widened_ancestor_fn",
        num_args=1,
        memory=karyo.ConcolicMemorySpec(writable_image="unknown"),
        budgets=karyo.ConcolicBudgetSpec(max_concrete_loop_iters=0, max_node_splits=4),
        indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
    )

    res0 = proj.explore_concolic(cfg)
    assert res0.ir.verify()[0]
    assert len(res0.jump_indirect_sites) == 1
    sid0 = res0.jump_indirect_sites[0].site_id

    # Round 1: expanding dispatch -> body widens ancestor (r10: 1 -> TOP).
    # Ancestor must reuse its orphaned dispatch(split=0) rather than allocating split=1 and
    # disconnecting body/exit.
    res1 = res0.resume(site_targets={sid0: [0x140001060]})
    assert res1.ir.verify()[0]
    assert res1.vm_exits == 1, f"Downstream body/exit was orphaned on ancestor widening:\n{res1.ir.text}"
    dispatch_places = [pl for pl in res1.places if pl.addr == 0x140001020]
    assert len(dispatch_places) == 1, f"Expected dispatch(split=0) reused in-place, got {dispatch_places}"
    assert "ret i64 4" in res1.ir.text, res1.ir.text

    ov_const = proj.overlay.clone()
    ov_const.mark_const(0x140003000, 8)
    res1.ir.run_passes("overlay_fold,default<O3>", overlay=ov_const)
    diff = fn.verify_by_emulation(res1.ir, inputs=[karyo.InputCase(args=[0]), karyo.InputCase(args=[5])])
    assert diff.passed, f"Unicorn mismatch: {diff.results}\n{res1.ir.text}"
    assert [r.expected_ret for r in diff.results] == [4, 4]


def test_concolic_resume_prune_dead_sites_peels_branch_and_respects_site_targets(tmp_path: Path) -> None:
    """`prune_dead_sites` seals dead indirect sites, peels dead predecessor branches/nodes,
    and skips any site_id also present in `site_targets`."""
    buf = bytearray(b"\xCC" * 0x300)
    # 0x140001000:
    #   test rcx, rcx       ; 48 85 C9
    #   jz   0x140001080    ; 0F 84 77 00 00 00 (0x1009 + 0x77 = 0x1080)
    #   jmp  0x140001040    ; E9 32 00 00 00    (0x100E + 0x32 = 0x1040)
    buf[0x00:0x0E] = b"\x48\x85\xC9\x0F\x84\x77\x00\x00\x00\xE9\x32\x00\x00\x00"
    # 0x140001040 (dead arm):
    #   mov rax, rdx        ; 48 89 D0
    #   jmp rax             ; FF E0  -> indirect site (dead)
    buf[0x40:0x45] = b"\x48\x89\xD0\xFF\xE0"
    # 0x140001080 (live arm):
    #   mov rax, r8         ; 4C 89 C0
    #   jmp rax             ; FF E0  -> indirect site (live)
    buf[0x80:0x85] = b"\x4C\x89\xC0\xFF\xE0"
    # 0x140001100 (live target):
    #   mov eax, 0x1337     ; B8 37 13 00 00
    #   ret                 ; C3
    buf[0x100:0x106] = b"\xB8\x37\x13\x00\x00\xC3"

    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(buf), tmp_path / "prune_dead_ws")
    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=3,
        indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
        call_boundary=karyo.CallBoundarySpec(speculative_indirect_tail_calls=False),
    )
    res1 = proj.explore_concolic(cfg)
    assert res1.ir.verify()[0]
    by_va = {s.block_va: s.site_id for s in res1.jump_indirect_sites}
    by_insn = {s.insn_va: s.site_id for s in res1.jump_indirect_sites}
    assert 0x140001040 in by_va and 0x140001080 in by_va, res1.jump_indirect_sites
    assert 0x140001043 in by_insn and 0x140001083 in by_insn, res1.jump_indirect_sites
    dead_sid = by_va[0x140001040]
    live_sid = by_va[0x140001080]
    assert res1.unique_nodes == 4

    # Pass BOTH dead_sid and live_sid in prune_dead_sites while targeting live_sid in site_targets:
    # dead_sid must be pruned and peeled (along with its unconditional pred 0x140001009), while
    # live_sid must be expanded (site_targets wins).
    res2 = res1.resume(
        site_targets={live_sid: [0x140001100]},
        prune_dead_sites=[dead_sid, live_sid],
    )
    ok, err = res2.ir.verify()
    assert ok, err
    assert res2.jump_indirect_sites == (), f"Expected dead site pruned and live site expanded: {res2.jump_indirect_sites}"
    assert res2.vm_exits == 1
    assert not any(p.addr in (0x140001009, 0x140001040) for p in res2.places), (
        f"Dead nodes survived pruning: {res2.places}"
    )
    assert "ret i64 4919" in res2.ir.text, res2.ir.text


def test_branch_tag_clears_across_call_and_branch_allowing_reconvergence(tmp_path: Path) -> None:
    """A 2-way concrete table-load fork (`branch_tag` 1 vs 2) must clear `branch_tag` across
    external calls and branch splits so downstream post-diamond join blocks reconverge into
    a single node instead of duplicating the remainder of the function."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000:
    #   sub rsp, 0x28                   ; 48 83 EC 28
    #   and ecx, 1                      ; 83 E1 01       (two_val {0, 1})
    #   mov rax, 0x140002000            ; 48 B8 <u64>
    #   mov rcx, [rax + rcx*8]          ; 48 8B 0C C8    (2-way concrete load -> forkT tag=1, forkF tag=2)
    #   call 0x140001180                ; E8 <rel32>     (external call -> clears branch_tag!)
    #   jmp  0x140001100                ; E9 <rel32>     (shared post-call join block)
    entry = bytearray()
    entry += b"\x48\x83\xEC\x28"
    entry += b"\x83\xE1\x01"
    entry += b"\x48\xB8" + struct.pack("<Q", 0x140002000)
    entry += b"\x48\x8B\x0C\xC8"
    call_next = 0x140001000 + len(entry) + 5
    entry += b"\xE8" + struct.pack("<i", 0x140001180 - call_next)
    jmp_next = 0x140001000 + len(entry) + 5
    entry += b"\xE9" + struct.pack("<i", 0x140001100 - jmp_next)
    text[0 : len(entry)] = entry

    # 0x140001100 (shared post-call join):
    #   add rax, 7                      ; 48 83 C0 07
    #   add rsp, 0x28                   ; 48 83 C4 28
    #   ret                             ; C3
    text[0x100:0x109] = b"\x48\x83\xC0\x07\x48\x83\xC4\x28\xC3"

    # 0x140001180 (external helper):
    #   lea rax, [rcx + 0x10]           ; 48 8D 41 10
    #   ret                             ; C3
    text[0x180:0x185] = b"\x48\x8D\x41\x10\xC3"

    rdata = struct.pack("<QQ", 0x100, 0x200)
    pe_path = tmp_path / "branch_tag_reconverge.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), rdata, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "branch_tag_reconverge_ws", discover_functions=False)
    fn = proj.add_function(0x140001000, name="reconverge_fn", size_hint=0x120)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="reconverge_fn",
        num_args=1,
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x140001120,
            internal_ranges=[(0x140001000, 0x140001120)],
            callee_effects={0x140001180: ("sub_140001180", 1)},
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    join_places = [p for p in res.places if p.addr == 0x140001100]
    assert len(join_places) == 1, f"Expected single reconverged join node at 0x140001100, got {join_places}"
    assert res.vm_exits == 1

    diff = fn.verify_by_emulation(
        res.ir, inputs=[karyo.InputCase(args=[0]), karyo.InputCase(args=[1])]
    )
    assert diff.passed, f"Unicorn mismatch: {diff.results}\n{res.ir.text}"
    assert [r.expected_ret for r in diff.results] == [0x117, 0x217]


def test_memory_arena_thread_private_flag() -> None:
    a_def = karyo.MemoryArena("vmctx", 0x140003000, 0x100)
    a_priv = karyo.MemoryArena("vmctx", 0x140003000, 0x100, thread_private=True)
    assert a_def.thread_private is False
    assert a_priv.thread_private is True


def test_concolic_minimal_post_opt_and_dirty_blocks(tmp_path: Path) -> None:
    """`post_opt.level='minimal'` runs arena/stack lowering + single caller pipeline cleanly,
    and `ConcolicResult.dirty_blocks` tracks only surviving blocks touched in the latest
    `explore_concolic` / `resume` call."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000: test ecx, ecx; jz 0x140001040; jmp 0x140001020
    text[0x00:0x0D] = (
        b"\x85\xC9"
        + b"\x0F\x84" + struct.pack("<i", 0x40 - 0x08)
        + b"\xE9" + struct.pack("<i", 0x20 - 0x0D)
    )
    # 0x140001020 (settled left arm): mov [0x140003000], edx; lea eax, [rdx + 0x11]; ret
    text[0x20:0x2A] = b"\x89\x15" + struct.pack("<i", 0x3000 - 0x1026) + b"\x8D\x42\x11\xC3"
    # 0x140001040 (right arm with open site): mov [0x140003008], edx; add edx, 1; jmp r8
    text[0x40:0x4C] = b"\x89\x15" + struct.pack("<i", 0x3008 - 0x1046) + b"\x83\xC2\x01\x41\xFF\xE0"
    # 0x140001060 (target injected on resume): mov [0x140003010], edx; lea eax, [rdx + 0x22]; ret
    text[0x60:0x6A] = b"\x89\x15" + struct.pack("<i", 0x3010 - 0x1066) + b"\x8D\x42\x22\xC3"

    pe_path = tmp_path / "minimal_dirty.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 0x100, b"\x00" * 0x100))
    proj = karyo.create(pe_path, tmp_path / "minimal_dirty_ws", discover_functions=False)
    proj.add_function(0x140001000, name="minimal_dirty_fn", size_hint=0x80)

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="minimal_dirty_fn",
        num_args=3,
        indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
        post_opt=karyo.ConcolicPostOptSpec(
            level="minimal",
            pipeline="function(early-cse,instcombine<max-iterations=2>,dce)",
            keep_site_bundles=True,
        ),
    )

    assert cfg.to_dict()["post_opt"]["level"] == "minimal"
    res0 = proj.explore_concolic(cfg)
    ok0, err0 = res0.ir.verify()
    assert ok0, err0
    assert '"karyo.rsp"' in res0.ir.text or '"karyo.regs"' in res0.ir.text
    assert isinstance(res0.dirty_blocks, tuple)
    live_bbs0 = {b.name for b in res0.ir.blocks}
    assert len(res0.dirty_blocks) > 0
    assert set(res0.dirty_blocks).issubset(live_bbs0)
    assert len(res0.jump_indirect_sites) == 1
    sid = res0.jump_indirect_sites[0].site_id

    # No-op resume must report zero dirty blocks.
    res_noop = res0.resume()
    ok_noop, err_noop = res_noop.ir.verify()
    assert ok_noop, err_noop
    assert res_noop.dirty_blocks == ()

    # Expanding the right-arm site marks the newly expanded frontier, NOT the settled left arm.
    res1 = res_noop.resume(site_targets={sid: [0x140001060]})
    ok1, err1 = res1.ir.verify()
    assert ok1, err1
    live_bbs1 = {b.name for b in res1.ir.blocks}
    assert len(res1.dirty_blocks) > 0
    assert set(res1.dirty_blocks).issubset(live_bbs1)
    assert "bb_140001020" in live_bbs1
    assert "bb_140001020" not in res1.dirty_blocks
    assert any("140001040" in b or "140001060" in b for b in res1.dirty_blocks), res1.dirty_blocks
    assert res1.vm_exits == 2

    # Invalid post_opt.level must still raise ValueError.
    bad_cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        post_opt=karyo.ConcolicPostOptSpec(level="bogus"),
    )
    with pytest.raises(ValueError, match="minimal"):
        bad_cfg.to_dict()
    with pytest.raises(ValueError, match="minimal"):
        proj.explore_concolic(bad_cfg)


def test_back_to_back_indirect_win64_calls_emit_coff_and_max_inferred_call_arity(tmp_path: Path) -> None:
    """Back-to-back indirect Win64 calls with stack-pointer clobbering and `max_inferred_call_arity`
    must avoid `Opaque` stack-arg blowup and `CallClobberReg` leaks, compile cleanly via `emit_coff()`,
    validate `max_inferred_call_arity`, and auto-apply `win32_abi_db` signatures for `arity=-1`."""
    # Win64 entry at 0x140001000:
    #   push rbx
    #   sub rsp, 0x100
    #   mov qword ptr [rsp+0x30], 0x99   ; initialized stack local above Call #1's out-param buffer
    #   mov rbx, [rcx + 8]               ; Call #2 fn ptr
    #   mov rax, [rcx]                   ; Call #1 fn ptr
    #   lea rdx, [rsp + 0x20]            ; out-param at [sp_at_call + 0x28] -> clobbers stack window to Opaque!
    #   call rax                         ; Call #1 (indirect, no site_effects)
    #   mov rcx, rax                     ; arg0 for Call #2
    #   mov edx, 1                       ; arg1 for Call #2
    #   call rbx                         ; Call #2 (indirect, no site_effects -> arity 2!)
    #   add rsp, 0x100
    #   pop rbx
    #   ret
    code = (
        b"\x53"
        b"\x48\x81\xEC\x00\x01\x00\x00"
        b"\x48\xC7\x44\x24\x30\x99\x00\x00\x00"
        b"\x48\x8B\x59\x08"
        b"\x48\x8B\x01"
        b"\x48\x8D\x54\x24\x20"
        b"\xFF\xD0"
        b"\x48\x89\xC1"
        b"\xBA\x01\x00\x00\x00"
        b"\xFF\xD3"
        b"\x48\x81\xC4\x00\x01\x00\x00"
        b"\x5B"
        b"\xC3"
    )
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "ind_arity_ws")

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="back_to_back_ind",
        num_args=2,
        call_boundary=karyo.CallBoundarySpec(max_inferred_call_arity=4),
    )
    assert cfg.to_dict()["call_boundary"]["max_inferred_call_arity"] == 4
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert res.vm_exits == 1
    assert "@karyo.intrinsic.clobber_reg" not in res.ir.text, res.ir.text
    assert "@karyo.intrinsic.entry_reg" not in res.ir.text, res.ir.text

    ind_calls = [
        inst
        for bb in res.ir.blocks
        for inst in bb.insts
        if inst.opcode == "call" and inst.callee is None
    ]
    assert len(ind_calls) == 2, res.ir.text
    # Each indirect call instruction's operands are `(arg0, ..., argN-1, callee_ptr)`.
    assert len(ind_calls[0].operands) == 3, ind_calls[0].text
    assert len(ind_calls[1].operands) == 3, ind_calls[1].text

    coff_bytes = res.ir.emit_coff()
    assert len(coff_bytes) > 0

    # Named site_effects with arity=-1 auto-populates win32_abi_db signature (6 args for NtAllocateVirtualMemory)
    # without being clamped by max_inferred_call_arity=4.
    call1_va = 0x140001000 + 29
    cfg_named = karyo.ConcolicConfig(
        entry_va=0x140001000,
        func_name="named_win32_ind",
        num_args=4,
        call_boundary=karyo.CallBoundarySpec(
            max_inferred_call_arity=4,
            site_effects={call1_va: karyo.CallEffect("NtAllocateVirtualMemory", arity=-1)},
        ),
    )
    res_named = proj.explore_concolic(cfg_named)
    ok_named, err_named = res_named.ir.verify()
    assert ok_named, err_named
    named_calls = [
        inst
        for bb in res_named.ir.blocks
        for inst in bb.insts
        if inst.opcode == "call" and inst.callee == "NtAllocateVirtualMemory"
    ]
    assert len(named_calls) == 1, res_named.ir.text
    assert len(named_calls[0].operands) == 7, named_calls[0].text  # 6 args + callee

    # Validation of CallBoundarySpec.max_inferred_call_arity (negative, overflow, bool, non-int, mutated).
    with pytest.raises(ValueError, match=">= 0"):
        karyo.CallBoundarySpec(max_inferred_call_arity=-1)
    with pytest.raises(ValueError, match=">= 0"):
        karyo.CallBoundarySpec(max_inferred_call_arity=-(10**50))
    with pytest.raises(ValueError, match="uint32"):
        karyo.CallBoundarySpec(max_inferred_call_arity=0x100000000)
    with pytest.raises(ValueError, match="uint32"):
        karyo.CallBoundarySpec(max_inferred_call_arity=10**50)
    with pytest.raises(TypeError, match="int"):
        karyo.CallBoundarySpec(max_inferred_call_arity=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="int"):
        karyo.CallBoundarySpec(max_inferred_call_arity="4")  # type: ignore[arg-type]

    mutated_cfg = karyo.ConcolicConfig(entry_va=0x140001000)
    mutated_cfg.call_boundary.max_inferred_call_arity = -2
    with pytest.raises(ValueError, match=">= 0"):
        proj.explore_concolic(mutated_cfg)
    mutated_cfg.call_boundary.max_inferred_call_arity = -(10**50)
    with pytest.raises(ValueError, match=">= 0"):
        proj.explore_concolic(mutated_cfg)
    mutated_cfg.call_boundary.max_inferred_call_arity = 0x100000000
    with pytest.raises(ValueError, match="uint32"):
        proj.explore_concolic(mutated_cfg)
    mutated_cfg.call_boundary.max_inferred_call_arity = 10**50
    with pytest.raises(ValueError, match="uint32"):
        proj.explore_concolic(mutated_cfg)
    mutated_cfg.call_boundary.max_inferred_call_arity = False  # type: ignore[assignment]
    with pytest.raises(TypeError, match="int"):
        proj.explore_concolic(mutated_cfg)
    mutated_cfg.call_boundary.max_inferred_call_arity = "4"  # type: ignore[assignment]
    with pytest.raises(TypeError, match="int"):
        proj.explore_concolic(mutated_cfg)


def _build_pe32_minimal(text_code: bytes) -> bytes:
    """Minimal PE32 image with `.text` at 0x00401000 and `.rdata` at 0x00402000."""
    pe = bytearray(0x1000)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)
    nt = 0x80
    pe[nt : nt + 2] = b"PE"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x014C)  # i386
    struct.pack_into("<H", pe, coff + 2, 2)
    struct.pack_into("<H", pe, coff + 16, 0xE0)
    struct.pack_into("<H", pe, coff + 18, 0x0102)
    opt = coff + 20
    struct.pack_into("<H", pe, opt + 0, 0x010B)
    struct.pack_into("<I", pe, opt + 16, 0x1000)
    struct.pack_into("<I", pe, opt + 28, 0x00400000)
    struct.pack_into("<I", pe, opt + 32, 0x1000)
    struct.pack_into("<I", pe, opt + 36, 0x200)
    struct.pack_into("<H", pe, opt + 40, 6)
    struct.pack_into("<H", pe, opt + 48, 6)
    struct.pack_into("<I", pe, opt + 56, 0x3000)
    struct.pack_into("<I", pe, opt + 60, 0x200)
    struct.pack_into("<H", pe, opt + 68, 3)
    struct.pack_into("<I", pe, opt + 92, 16)
    sec0 = opt + 0xE0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, 0x400)
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, 0x400)
    struct.pack_into("<I", pe, sec0 + 20, 0x200)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)
    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    struct.pack_into("<I", pe, sec1 + 8, 0x400)
    struct.pack_into("<I", pe, sec1 + 12, 0x2000)
    struct.pack_into("<I", pe, sec1 + 16, 0x400)
    struct.pack_into("<I", pe, sec1 + 20, 0x600)
    struct.pack_into("<I", pe, sec1 + 36, 0x40000040)
    pe[0x200 : 0x200 + min(0x400, len(text_code))] = text_code[:0x400]
    return bytes(pe)


def test_call_ret_push_elision_and_unicorn_soundness_x64_and_x86(tmp_path: Path) -> None:
    """Dead `CALL` return-address push elision removes spurious synthetic `call_next_va` stores
    while remaining 100% Unicorn-identical on adversarial callees and post-call reads."""
    base64 = 0x140001000

    # 1. x64 multi-call escaped stack WITH bounded stack-buffer loop:
    #    ext_fill(&deep_buf) writes 0x41..0x48 into [rcx..rcx+7]; bounded loop reads byte [rsp+0x20+idx];
    #    shallower call ext_add(byte) runs at sp_at_call > &deep_buf.
    text1 = bytearray(b"\xCC" * 0x300)
    ext1_va = base64 + 0x100
    ext2_va = base64 + 0x140
    code1 = bytearray(
        b"\x53"                          # push rbx
        b"\x48\x83\xEC\x60"              # sub rsp, 0x60
        b"\x48\x89\xCB"                  # mov rbx, rcx
        b"\x48\x8D\x4C\x24\x20"          # lea rcx, [rsp + 0x20]
        b"\xE8"
    )
    code1 += struct.pack("<i", ext1_va - (base64 + len(code1) + 4))
    call1_next_va = base64 + len(code1)
    code1 += (
        b"\x83\xE3\x07"                  # and ebx, 7
        b"\x0F\xB6\x44\x1C\x20"          # movzx eax, byte ptr [rsp + rbx + 0x20]
        b"\x48\x83\xC4\x40"              # add rsp, 0x40
        b"\x89\xC1"                      # mov ecx, eax
        b"\xE8"
    )
    code1 += struct.pack("<i", ext2_va - (base64 + len(code1) + 4))
    call2_next_va = base64 + len(code1)
    code1 += b"\x48\x83\xC4\x20\x5B\xC3"  # add rsp, 0x20; pop rbx; ret
    text1[0 : len(code1)] = code1
    # ext_fill (0x140001100): mov rax, 0x4847464544434241; mov [rcx], rax; ret
    text1[0x100:0x10E] = b"\x48\xB8\x41\x42\x43\x44\x45\x46\x47\x48\x48\x89\x01\xC3"
    # ext_add (0x140001140): lea eax, [rcx + 0x10]; ret
    text1[0x140:0x144] = b"\x8D\x41\x10\xC3"

    pe1 = tmp_path / "ret_push_loop.exe"
    pe1.write_bytes(build_pe64_three_sections(bytes(text1), b"\x00" * 64, b"\x00" * 0x100))
    proj1 = karyo.create(pe1, tmp_path / "ret_push_loop_ws", discover_functions=False)
    res1 = proj1.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={
                    ext1_va: karyo.CallEffect("ext_fill", arity=1),
                    ext2_va: karyo.CallEffect("ext_add", arity=1),
                },
            ),
        )
    )
    ok, err = res1.ir.verify()
    assert ok, err
    body1 = res1.ir.text.split("\n!", 1)[0]
    assert str(call1_next_va) not in body1, body1
    assert str(call2_next_va) not in body1, body1
    out1 = tmp_path / "ret_push_loop_patched.exe"
    proj1.patch_binary(out1, [res1.ir])
    proj1_p = karyo.create(out1, tmp_path / "ret_push_loop_ver_ws", discover_functions=False)
    for idx in (0, 3, 7):
        orig = proj1.emulate(base64, regs={"rcx": idx}, max_insns=500)
        pat = proj1_p.emulate(base64, regs={"rcx": idx}, max_insns=500)
        assert orig.halted_cleanly and pat.halted_cleanly
        assert pat.final_regs["rax"] == orig.final_regs["rax"] == (0x41 + idx + 0x10)

    # 2. Adversarial (a): `lea rcx, [rsp - 8]; call ext_read_ptr` -> callee reads `*rcx == call_next_va`!
    text2 = bytearray(b"\xCC" * 0x300)
    code2 = bytearray(
        b"\x48\x83\xEC\x20"              # sub rsp, 0x20
        b"\x48\x8D\x4C\x24\xF8"          # lea rcx, [rsp - 8]
        b"\xE8"
    )
    code2 += struct.pack("<i", ext1_va - (base64 + len(code2) + 4))
    adv_a_next_va = base64 + len(code2)
    code2 += b"\x48\x83\xC4\x20\xC3"
    text2[0 : len(code2)] = code2
    text2[0x100:0x104] = b"\x48\x8B\x01\xC3"  # mov rax, [rcx]; ret

    pe2 = tmp_path / "ret_push_adv_a.exe"
    pe2.write_bytes(build_pe64_three_sections(bytes(text2), b"\x00" * 64, b"\x00" * 0x100))
    proj2 = karyo.create(pe2, tmp_path / "ret_push_adv_a_ws", discover_functions=False)
    res2 = proj2.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=0,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={ext1_va: karyo.CallEffect("ext_read_ptr", arity=1)},
            ),
        )
    )
    assert res2.ir.verify()[0]
    assert str(adv_a_next_va) in res2.ir.text, res2.ir.text
    out2 = tmp_path / "ret_push_adv_a_patched.exe"
    proj2.patch_binary(out2, [res2.ir])
    proj2_p = karyo.create(out2, tmp_path / "ret_push_adv_a_ver_ws", discover_functions=False)
    orig2 = proj2.emulate(base64, max_insns=500)
    pat2 = proj2_p.emulate(base64, max_insns=500)
    assert orig2.halted_cleanly and pat2.halted_cleanly
    assert pat2.final_regs["rax"] == orig2.final_regs["rax"] == adv_a_next_va

    # 3. Adversarial (c): dynamic stack read `[rsp + rcx]` where rcx can be -8 -> store KEPT & Unicorn-identical!
    text3 = bytearray(b"\xCC" * 0x300)
    code3 = bytearray(
        b"\x53"                          # push rbx
        b"\x48\x83\xEC\x20"              # sub rsp, 0x20
        b"\x48\xC7\x04\x24\x77\x00\x00\x00"  # mov qword ptr [rsp], 0x77
        b"\x48\x89\xCB"                  # mov rbx, rcx
        b"\xE8"
    )
    code3 += struct.pack("<i", ext1_va - (base64 + len(code3) + 4))
    adv_c_next_va = base64 + len(code3)
    code3 += (
        b"\x83\xE3\x08"                  # and ebx, 8 (0 or 8)
        b"\x48\x83\xEB\x08"              # sub rbx, 8 (-8 or 0)
        b"\x48\x8B\x04\x1C"              # mov rax, [rsp + rbx]
        b"\x48\x83\xC4\x20\x5B\xC3"
    )
    text3[0 : len(code3)] = code3
    text3[0x100:0x103] = b"\x31\xC0\xC3"

    pe3 = tmp_path / "ret_push_adv_c.exe"
    pe3.write_bytes(build_pe64_three_sections(bytes(text3), b"\x00" * 64, b"\x00" * 0x100))
    proj3 = karyo.create(pe3, tmp_path / "ret_push_adv_c_ws", discover_functions=False)
    res3 = proj3.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={ext1_va: karyo.CallEffect("ext_noop", arity=0)},
            ),
        )
    )
    assert res3.ir.verify()[0]
    assert str(adv_c_next_va) in res3.ir.text, res3.ir.text
    out3 = tmp_path / "ret_push_adv_c_patched.exe"
    proj3.patch_binary(out3, [res3.ir])
    proj3_p = karyo.create(out3, tmp_path / "ret_push_adv_c_ver_ws", discover_functions=False)
    for rcx_v, expected in ((0, adv_c_next_va), (8, 0x77)):
        orig3 = proj3.emulate(base64, regs={"rcx": rcx_v}, max_insns=500)
        pat3 = proj3_p.emulate(base64, regs={"rcx": rcx_v}, max_insns=500)
        assert orig3.halted_cleanly and pat3.halted_cleanly
        assert pat3.final_regs["rax"] == orig3.final_regs["rax"] == expected

    # 4. Adversarial (b): concrete post-call read `[rsp - 8]` -> Unicorn-identical `call_next_va`!
    text4 = bytearray(b"\xCC" * 0x300)
    code4 = bytearray(b"\x48\x83\xEC\x20\xE8")  # sub rsp, 0x20; call ext1
    code4 += struct.pack("<i", ext1_va - (base64 + len(code4) + 4))
    adv_b_next_va = base64 + len(code4)
    code4 += b"\x48\x8B\x44\x24\xF8\x48\x83\xC4\x20\xC3"  # mov rax, [rsp - 8]; add rsp, 0x20; ret
    text4[0 : len(code4)] = code4
    text4[0x100:0x103] = b"\x31\xC0\xC3"
    pe4 = tmp_path / "ret_push_adv_b.exe"
    pe4.write_bytes(build_pe64_three_sections(bytes(text4), b"\x00" * 64, b"\x00" * 0x100))
    proj4 = karyo.create(pe4, tmp_path / "ret_push_adv_b_ws", discover_functions=False)
    res4 = proj4.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=0,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={ext1_va: karyo.CallEffect("ext_noop", arity=0)},
            ),
        )
    )
    assert res4.ir.verify()[0]
    out4 = tmp_path / "ret_push_adv_b_patched.exe"
    proj4.patch_binary(out4, [res4.ir])
    proj4_p = karyo.create(out4, tmp_path / "ret_push_adv_b_ver_ws", discover_functions=False)
    orig4 = proj4.emulate(base64, max_insns=500)
    pat4 = proj4_p.emulate(base64, max_insns=500)
    assert orig4.halted_cleanly and pat4.halted_cleanly
    assert pat4.final_regs["rax"] == orig4.final_regs["rax"] == adv_b_next_va

    # 5. Adversarial (e): x86 PIC thunk `call $+5; pop eax; ret` -> Unicorn-identical `base32 + 5`!
    base32 = 0x00401000
    pe5 = tmp_path / "pic_thunk_x86.exe"
    pe5.write_bytes(_build_pe32_minimal(b"\xE8\x00\x00\x00\x00\x58\xC3"))
    proj5 = karyo.create(pe5, tmp_path / "pic_thunk_x86_ws", discover_functions=False)
    res5 = proj5.explore_concolic(karyo.ConcolicConfig(entry_va=base32, num_args=0))
    assert res5.ir.verify()[0]
    out5 = tmp_path / "pic_thunk_x86_patched.exe"
    proj5.patch_binary(out5, [res5.ir])
    proj5_p = karyo.create(out5, tmp_path / "pic_thunk_x86_ver_ws", discover_functions=False)
    orig5 = proj5.emulate(base32, max_insns=200)
    pat5 = proj5_p.emulate(base32, max_insns=200)
    assert orig5.halted_cleanly and pat5.halted_cleanly
    assert pat5.final_regs["eax"] == orig5.final_regs["eax"] == base32 + 5

    # 6. Adversarial: subsequent call reads prior call's return-address push slot via `sub rsp, 0x10; lea rcx, [rsp+8]; call ext2`!
    text6 = bytearray(b"\xCC" * 0x300)
    code6 = bytearray(
        b"\x48\x83\xEC\x40"              # sub rsp, 0x40
        b"\xE8"                          # call ext1 (pushes call1_next_va at top - 0x48)
    )
    code6 += struct.pack("<i", ext1_va - (base64 + len(code6) + 4))
    post_obs_next_va = base64 + len(code6)
    code6 += (
        b"\x48\x83\xEC\x10"              # sub rsp, 0x10 (rsp = top - 0x50)
        b"\x48\x8D\x4C\x24\x08"          # lea rcx, [rsp + 8] (== top - 0x48!)
        b"\xE8"                          # call ext2(rcx)
    )
    code6 += struct.pack("<i", ext2_va - (base64 + len(code6) + 4))
    code6 += b"\x48\x83\xC4\x50\xC3"
    text6[0 : len(code6)] = code6
    text6[0x100:0x103] = b"\x31\xC0\xC3"          # ext1: xor eax, eax; ret
    text6[0x140:0x144] = b"\x48\x8B\x01\xC3"      # ext2: mov rax, [rcx]; ret

    pe6 = tmp_path / "ret_push_post_obs.exe"
    pe6.write_bytes(build_pe64_three_sections(bytes(text6), b"\x00" * 64, b"\x00" * 0x100))
    proj6 = karyo.create(pe6, tmp_path / "ret_push_post_obs_ws", discover_functions=False)
    res6 = proj6.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=0,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={
                    ext1_va: karyo.CallEffect("ext_noop", arity=0),
                    ext2_va: karyo.CallEffect("ext_read_ptr", arity=1),
                },
            ),
        )
    )
    assert res6.ir.verify()[0]
    body6 = res6.ir.text.split("\n!", 1)[0]
    assert str(post_obs_next_va) in body6, body6
    out6 = tmp_path / "ret_push_post_obs_patched.exe"
    proj6.patch_binary(out6, [res6.ir])
    proj6_p = karyo.create(out6, tmp_path / "ret_push_post_obs_ver_ws", discover_functions=False)
    orig6 = proj6.emulate(base64, max_insns=500)
    pat6 = proj6_p.emulate(base64, max_insns=500)
    assert orig6.halted_cleanly and pat6.halted_cleanly
    assert pat6.final_regs["rax"] == orig6.final_regs["rax"] == post_obs_next_va

    # 7a. Adversarial: `push rbx; mov rcx, rsp; sub rsp, 0x20; call ext_read_ptr` -> entry RBX spill at
    #     `stack_top - 8` MUST be preserved (not trimmed by `trim_hi`), keeping `@karyo.intrinsic.entry_reg` live!
    text7 = bytearray(b"\xCC" * 0x300)
    code7 = bytearray(
        b"\x53"                          # push rbx
        b"\x48\x89\xE1"                  # mov rcx, rsp (== stack_top - 8)
        b"\x48\x83\xEC\x20"              # sub rsp, 0x20
        b"\xE8"
    )
    code7 += struct.pack("<i", ext2_va - (base64 + len(code7) + 4))
    code7 += b"\x48\x83\xC4\x20\x5B\xC3"
    text7[0 : len(code7)] = code7
    text7[0x140:0x144] = b"\x48\x8B\x01\xC3"  # mov rax, [rcx]; ret

    pe7 = tmp_path / "entry_rbx_escape.exe"
    pe7.write_bytes(build_pe64_three_sections(bytes(text7), b"\x00" * 64, b"\x00" * 0x100))
    proj7 = karyo.create(pe7, tmp_path / "entry_rbx_escape_ws", discover_functions=False)
    res7 = proj7.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=0,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={ext2_va: karyo.CallEffect("ext_read_ptr", arity=1)},
            ),
        )
    )
    assert res7.ir.verify()[0]
    assert "karyo.intrinsic.entry_reg" in res7.ir.text, res7.ir.text
    assert "store i64" in res7.ir.text, res7.ir.text

    # 7b. Adversarial: `push rcx; mov rcx, rsp; sub rsp, 0x20; call ext_read_ptr` -> `stack_top - 8` spill
    #     is preserved in `%karyo_cstack_frame` and matches Unicorn!
    text7b = bytearray(b"\xCC" * 0x300)
    code7b = bytearray(
        b"\x51"                          # push rcx (writes arg0 at stack_top - 8)
        b"\x48\x89\xE1"                  # mov rcx, rsp (== stack_top - 8)
        b"\x48\x83\xEC\x20"              # sub rsp, 0x20
        b"\xE8"
    )
    code7b += struct.pack("<i", ext2_va - (base64 + len(code7b) + 4))
    code7b += b"\x48\x83\xC4\x20\x5A\xC3"
    text7b[0 : len(code7b)] = code7b
    text7b[0x140:0x144] = b"\x48\x8B\x01\xC3"  # mov rax, [rcx]; ret

    pe7b = tmp_path / "entry_rcx_escape.exe"
    pe7b.write_bytes(build_pe64_three_sections(bytes(text7b), b"\x00" * 64, b"\x00" * 0x100))
    proj7b = karyo.create(pe7b, tmp_path / "entry_rcx_escape_ws", discover_functions=False)
    res7b = proj7b.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={ext2_va: karyo.CallEffect("ext_read_ptr", arity=1)},
            ),
        )
    )
    assert res7b.ir.verify()[0]
    out7b = tmp_path / "entry_rcx_escape_patched.exe"
    proj7b.patch_binary(out7b, [res7b.ir])
    proj7b_p = karyo.create(out7b, tmp_path / "entry_rcx_escape_ver_ws", discover_functions=False)
    for rcx_val in (0x1122334455667788, 0xDEADBEEF12345678):
        orig7b = proj7b.emulate(base64, regs={"rcx": rcx_val}, max_insns=500)
        pat7b = proj7b_p.emulate(base64, regs={"rcx": rcx_val}, max_insns=500)
        assert orig7b.halted_cleanly and pat7b.halted_cleanly
        assert pat7b.final_regs["rax"] == orig7b.final_regs["rax"] == rcx_val

    # 8. Adversarial: pointer to future `sp_at_call` saved into `.data` global BEFORE call, then reloaded
    #    after call by an untracked 4-byte dynamic read -> store KEPT & Unicorn-identical!
    data_va = 0x140003000
    text8 = bytearray(b"\xCC" * 0x300)
    code8 = bytearray(
        b"\x48\x83\xEC\x40"                          # sub rsp, 0x40
        b"\x48\x8D\x44\x24\x10"                      # lea rax, [rsp + 0x10] (== stack_top - 0x30)
        b"\x48\xA3" + struct.pack("<Q", data_va)     # mov [0x140003000], rax
        + b"\x48\x83\xC4\x18"                        # add rsp, 0x18 (rsp = stack_top - 0x28)
        b"\xE8"                                      # call ext1 (pushes call1_next_va at stack_top - 0x30!)
    )
    code8 += struct.pack("<i", ext1_va - (base64 + len(code8) + 4))
    adv8_next_va = base64 + len(code8)
    code8 += (
        b"\x48\xA1" + struct.pack("<Q", data_va)     # mov rax, [0x140003000]
        + b"\x8B\x00"                                # mov eax, dword ptr [rax]
        b"\x48\x83\xC4\x28\xC3"                      # add rsp, 0x28; ret
    )
    text8[0 : len(code8)] = code8
    text8[0x100:0x103] = b"\x31\xC0\xC3"             # ext1: xor eax, eax; ret

    pe8 = tmp_path / "ret_push_pre_escape_global.exe"
    pe8.write_bytes(build_pe64_three_sections(bytes(text8), b"\x00" * 64, b"\x00" * 0x100))
    proj8 = karyo.create(pe8, tmp_path / "ret_push_pre_escape_global_ws", discover_functions=False)
    res8 = proj8.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=0,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={
                    ext1_va: karyo.CallEffect("ext_noop", arity=0, clobber_writable_image=True),
                },
            ),
        )
    )
    assert res8.ir.verify()[0]
    body8 = res8.ir.text.split("\n!", 1)[0]
    assert str(adv8_next_va) in body8, body8
    out8 = tmp_path / "ret_push_pre_escape_global_patched.exe"
    proj8.patch_binary(out8, [res8.ir])
    proj8_p = karyo.create(out8, tmp_path / "ret_push_pre_escape_global_ver_ws", discover_functions=False)
    orig8 = proj8.emulate(base64, max_insns=500)
    pat8 = proj8_p.emulate(base64, max_insns=500)
    assert orig8.halted_cleanly and pat8.halted_cleanly
    assert pat8.final_regs["rax"] == orig8.final_regs["rax"] == (adv8_next_va & 0xFFFFFFFF)

    # 9. Adversarial: intra-block spill + `lock xchg` reloading `&buf` then reading `[rbx - 0x28] == sp_at_call`
    #    -> store KEPT & Unicorn-identical!
    text9 = bytearray(b"\xCC" * 0x300)
    code9 = bytearray(
        b"\x53"                                      # push rbx
        b"\x48\x83\xEC\x40"                          # sub rsp, 0x40
        b"\xE8"                                      # call ext1
    )
    code9 += struct.pack("<i", ext1_va - (base64 + len(code9) + 4))
    adv9_next_va = base64 + len(code9)
    code9 += (
        b"\x48\x8D\x44\x24\x20"                      # lea rax, [rsp + 0x20]
        b"\x48\x89\x44\x24\x10"                      # mov [rsp + 0x10], rax
        b"\xF0\x48\x87\x5C\x24\x10"                  # lock xchg [rsp + 0x10], rbx
        b"\x8B\x43\xD8"                              # mov eax, dword ptr [rbx - 0x28]
        b"\x48\x83\xC4\x40\x5B\xC3"                  # add rsp, 0x40; pop rbx; ret
    )
    text9[0 : len(code9)] = code9
    text9[0x100:0x103] = b"\x31\xC0\xC3"

    pe9 = tmp_path / "ret_push_atomic_reload.exe"
    pe9.write_bytes(build_pe64_three_sections(bytes(text9), b"\x00" * 64, b"\x00" * 0x100))
    proj9 = karyo.create(pe9, tmp_path / "ret_push_atomic_reload_ws", discover_functions=False)
    res9 = proj9.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=0,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={ext1_va: karyo.CallEffect("ext_noop", arity=0)},
            ),
        )
    )
    assert res9.ir.verify()[0]
    body9 = res9.ir.text.split("\n!", 1)[0]
    assert str(adv9_next_va) in body9 or str(adv9_next_va & 0xFFFFFFFF) in body9, body9
    out9 = tmp_path / "ret_push_atomic_reload_patched.exe"
    proj9.patch_binary(out9, [res9.ir])
    proj9_p = karyo.create(out9, tmp_path / "ret_push_atomic_reload_ver_ws", discover_functions=False)
    orig9 = proj9.emulate(base64, max_insns=500)
    pat9 = proj9_p.emulate(base64, max_insns=500)
    assert orig9.halted_cleanly and pat9.halted_cleanly
    assert pat9.final_regs["rax"] == orig9.final_regs["rax"] == (adv9_next_va & 0xFFFFFFFF)


def test_stack_compaction_align16_and_self_store_reload_unicorn(tmp_path: Path) -> None:
    """`and esp/rsp, -16` and safe `SelfStore` reloads compact `%karyo_cstack` into a tiny
    `%karyo_cstack_frame` (no 64 KB alloca/memset) and remain Unicorn-identical on x64 and x86."""
    import re

    # 1. x64 `and rsp, -16` + escaped `&buf` -> compacts cleanly & Unicorn-identical!
    base64 = 0x140001000
    ext64 = base64 + 0x100
    text64 = bytearray(b"\xCC" * 0x300)
    code64 = bytearray(
        b"\x55"                          # push rbp
        b"\x48\x89\xE5"                  # mov rbp, rsp
        b"\x48\x83\xE4\xF0"              # and rsp, -16
        b"\x48\x83\xEC\x30"              # sub rsp, 0x30
        b"\x48\x89\x4C\x24\x20"          # mov [rsp + 0x20], rcx
        b"\x48\x8D\x4C\x24\x20"          # lea rcx, [rsp + 0x20]
        b"\xE8"
    )
    code64 += struct.pack("<i", ext64 - (base64 + len(code64) + 4))
    code64 += b"\x48\x89\xEC\x5D\xC3"    # mov rsp, rbp; pop rbp; ret
    text64[0 : len(code64)] = code64
    # ext64: mov rax, [rcx]; add rax, 5; ret
    text64[0x100:0x108] = b"\x48\x8B\x01\x48\x83\xC0\x05\xC3"

    pe64 = tmp_path / "align16_x64.exe"
    pe64.write_bytes(build_pe64_three_sections(bytes(text64), b"\x00" * 64, b"\x00" * 0x100))
    proj64 = karyo.create(pe64, tmp_path / "align16_x64_ws", discover_functions=False)
    res64 = proj64.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base64,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base64, base64 + 0x80)],
                callee_effects={ext64: karyo.CallEffect("ext_inc5", arity=1)},
            ),
        )
    )
    assert res64.ir.verify()[0]
    ir64 = res64.ir.text
    assert "65544" not in ir64 and "65536" not in ir64, ir64
    m64 = re.search(r"%karyo_cstack_frame\s*=\s*alloca\s*\[(\d+)\s+x\s+i8\]", ir64)
    assert m64 is not None and int(m64.group(1)) <= 128, ir64
    out64 = tmp_path / "align16_x64_patched.exe"
    proj64.patch_binary(out64, [res64.ir])
    proj64_p = karyo.create(out64, tmp_path / "align16_x64_ver_ws", discover_functions=False)
    for v in (0, 37, 0x12345):
        orig = proj64.emulate(base64, regs={"rcx": v}, max_insns=500)
        pat = proj64_p.emulate(base64, regs={"rcx": v}, max_insns=500)
        assert orig.halted_cleanly and pat.halted_cleanly
        assert pat.final_regs["rax"] == orig.final_regs["rax"] == v + 5

    # 2. x86 `and esp, -16` + escaped `&buf` -> compacts cleanly & Unicorn-identical!
    base32 = 0x00401000
    ext32 = base32 + 0x100
    text32 = bytearray(b"\xCC" * 0x300)
    code32 = bytearray(
        b"\x55"                          # push ebp
        b"\x89\xE5"                      # mov ebp, esp
        b"\x83\xE4\xF0"                  # and esp, -16
        b"\x83\xEC\x20"                  # sub esp, 0x20
        b"\x89\x4C\x24\x10"              # mov [esp + 0x10], ecx
        b"\x8D\x44\x24\x10"              # lea eax, [esp + 0x10]
        b"\x50"                          # push eax
        b"\xE8"
    )
    code32 += struct.pack("<i", ext32 - (base32 + len(code32) + 4))
    code32 += b"\x89\xEC\x5D\xC3"        # mov esp, ebp; pop ebp; ret
    text32[0 : len(code32)] = code32
    # ext32 (cdecl): mov eax, [esp + 4]; mov eax, [eax]; add eax, 9; ret
    text32[0x100:0x10A] = b"\x8B\x44\x24\x04\x8B\x00\x83\xC0\x09\xC3"

    pe32 = tmp_path / "align16_x86.exe"
    pe32.write_bytes(_build_pe32_minimal(bytes(text32)))
    proj32 = karyo.create(pe32, tmp_path / "align16_x86_ws", discover_functions=False)
    res32 = proj32.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base32,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base32, base32 + 0x80)],
                callee_effects={
                    ext32: karyo.CallEffect("ext32_inc9", arity=1, calling_conv="cdecl"),
                },
            ),
        )
    )
    assert res32.ir.verify()[0]
    ir32 = res32.ir.text
    assert "65540" not in ir32 and "65536" not in ir32, ir32
    m32 = re.search(r"%karyo_cstack_frame\s*=\s*alloca\s*\[(\d+)\s+x\s+i8\]", ir32)
    assert m32 is not None and int(m32.group(1)) <= 128, ir32
    out32 = tmp_path / "align16_x86_patched.exe"
    proj32.patch_binary(out32, [res32.ir])
    proj32_p = karyo.create(out32, tmp_path / "align16_x86_ver_ws", discover_functions=False)
    for v in (0, 100, 0xCAFE):
        orig = proj32.emulate(base32, regs={"ecx": v}, max_insns=500)
        pat = proj32_p.emulate(base32, regs={"ecx": v}, max_insns=500)
        assert orig.halted_cleanly and pat.halted_cleanly
        assert pat.final_regs["eax"] == orig.final_regs["eax"] == v + 9

    # 3. x86 `SelfStore` reload (`mov [ebp-0x10], &buf; mov ecx, [ebp-0x10]; push ecx; call ext`) -> compacts & matches Unicorn!
    text_ss = bytearray(b"\xCC" * 0x300)
    code_ss = bytearray(
        b"\x55"                          # push ebp
        b"\x89\xE5"                      # mov ebp, esp
        b"\x83\xEC\x30"                  # sub esp, 0x30
        b"\x89\x4D\xE0"                  # mov [ebp - 0x20], ecx
        b"\x8D\x45\xE0"                  # lea eax, [ebp - 0x20] (&buf)
        b"\x89\x45\xF0"                  # mov [ebp - 0x10], eax (SelfStore)
        b"\x85\xD2"                      # test edx, edx (prevent constant fold of [ebp-0x10])
        b"\x74\x03"                      # jz +3
        b"\x89\x45\xF0"                  # mov [ebp - 0x10], eax (same slot on both paths)
        b"\x8B\x4D\xF0"                  # mov ecx, [ebp - 0x10] (reload)
        b"\x51"                          # push ecx
        b"\xE8"
    )
    code_ss += struct.pack("<i", ext32 - (base32 + len(code_ss) + 4))
    code_ss += b"\x89\xEC\x5D\xC3"
    text_ss[0 : len(code_ss)] = code_ss
    text_ss[0x100:0x10A] = b"\x8B\x44\x24\x04\x8B\x00\x83\xC0\x09\xC3"

    pe_ss = tmp_path / "self_store_x86.exe"
    pe_ss.write_bytes(_build_pe32_minimal(bytes(text_ss)))
    proj_ss = karyo.create(pe_ss, tmp_path / "self_store_x86_ws", discover_functions=False)
    res_ss = proj_ss.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=base32,
            num_args=2,
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=[(base32, base32 + 0x80)],
                callee_effects={
                    ext32: karyo.CallEffect("ext32_inc9", arity=1, calling_conv="cdecl"),
                },
            ),
        )
    )
    assert res_ss.ir.verify()[0]
    ir_ss = res_ss.ir.text
    assert "65540" not in ir_ss and "65536" not in ir_ss, ir_ss
    out_ss = tmp_path / "self_store_x86_patched.exe"
    proj_ss.patch_binary(out_ss, [res_ss.ir])
    proj_ss_p = karyo.create(out_ss, tmp_path / "self_store_x86_ver_ws", discover_functions=False)
    for ecx_v, edx_v in ((10, 0), (20, 1)):
        orig = proj_ss.emulate(base32, regs={"ecx": ecx_v, "edx": edx_v}, max_insns=500)
        pat = proj_ss_p.emulate(base32, regs={"ecx": ecx_v, "edx": edx_v}, max_insns=500)
        assert orig.halted_cleanly and pat.halted_cleanly
        assert pat.final_regs["eax"] == orig.final_regs["eax"] == ecx_v + 9


def test_walk_diagnostics_key_explosion_and_second_vm_vip(tmp_path: Path) -> None:
    """Walk diagnostics pinpoint dominant NodeKey explosion dims, out-of-image VPCs, max_nodes_per_va cap,
    and loop-header candidate second-VM VIP registers (widened mapped in-image VAs under constant vpc)."""
    # 1. Over-keying explosion: `vpc_expr = Reg("r8")` tracks a counter (1, 2, 3, ...) in a loop.
    #    `max_nodes_per_va=4` must stop early and report dominant_key_dim="vpc" + out_of_image_vpc_nodes.
    #   0x140001000: mov r8d, 1          (41 b8 01 00 00 00)  [6B]
    #   0x140001006: add r8, 1           (49 83 c0 01)        [4B]  <- loop header
    #   0x14000100a: cmp r8, 20          (49 83 f8 14)        [4B]
    #   0x14000100e: jb -10 (0x140001006)(72 f6)              [2B]
    #   0x140001010: mov rax, r8         (4c 89 c0)           [3B]
    #   0x140001013: ret                 (c3)                 [1B]
    code_exp = (
        b"\x41\xb8\x01\x00\x00\x00"
        b"\x49\x83\xc0\x01"
        b"\x49\x83\xf8\x14"
        b"\x72\xf6"
        b"\x4c\x89\xc0"
        b"\xc3"
    )
    text1 = bytearray(b"\xCC" * 0x200)
    text1[0 : len(code_exp)] = code_exp
    pe1 = tmp_path / "key_exp.exe"
    pe1.write_bytes(build_pe64_three_sections(bytes(text1), b"\x00" * 0x200, b"\x00" * 0x200))
    proj1 = karyo.create(pe1, tmp_path / "key_exp_ws", discover_functions=False)

    res_exp = proj1.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            node_key=karyo.NodeKeySpec(vpc_expr=karyo.StateExpr.reg("r8")),
            budgets=karyo.ConcolicBudgetSpec(max_nodes_per_va=4),
        )
    )
    wp1 = res_exp.walk_profile
    assert wp1 is not None
    assert wp1.budget_hit == "max_nodes_per_va"
    assert wp1.budget_hit_va == 0x140001006
    assert any(u.kind == "max_nodes_per_va_cap" and u.block_va == 0x140001006 for u in res_exp.unresolved_sites)
    hv_loop = next(h for h in wp1.hot_vas if h.va == 0x140001006)
    assert hv_loop.dominant_key_dim == "vpc"
    assert hv_loop.key_dim_counts["vpc"] >= 4
    assert hv_loop.out_of_image_vpc_nodes == hv_loop.node_count
    assert len(hv_loop.sample_vpcs) >= 2
    diag1 = res_exp.diagnose_walk()
    assert "budget_hit: max_nodes_per_va @ 0x140001006" in diag1, diag1
    assert "driver=vpc" in diag1 and "out_of_image_vpc=" in diag1, diag1

    # Raising/disabling max_nodes_per_va on resume() reopens capped nodes cleanly.
    res_un = res_exp.resume(
        config=karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            node_key=karyo.NodeKeySpec(vpc_expr=karyo.StateExpr.reg("r8")),
            budgets=karyo.ConcolicBudgetSpec(max_nodes_per_va=0),
        )
    )
    assert res_un.ir.verify()[0]
    assert res_un.vm_exits == 1
    assert res_un.walk_profile is not None and res_un.walk_profile.budget_hit == ""

    # 2. Under-keying / second-VM VIP hint: `vpc_expr` stays constant (unset / 0) while a loop header
    #    widens `RDI` across mapped `.rdata` VAs (`0x140002000`, `0x140002008`, ...).
    #   0x140001000: mov rdi, 0x140002000  (48 bf <imm64>)    [10B]
    #   0x14000100a: add rdi, 8            (48 83 c7 08)      [4B] <- loop header
    #   0x14000100e: sub rcx, 1            (48 83 e9 01)      [4B]
    #   0x140001012: jnz -10 (0x14000100a) (75 f6)            [2B]
    #   0x140001014: mov rax, [rdi]        (48 8b 07)         [3B]
    #   0x140001017: ret                   (c3)               [1B]
    code_vm2 = (
        b"\x48\xbf"
        + struct.pack("<Q", 0x140002000)
        + b"\x48\x83\xc7\x08"
        + b"\x48\x83\xe9\x01"
        + b"\x75\xf6"
        + b"\x48\x8b\x07"
        + b"\xc3"
    )
    text2 = bytearray(b"\xCC" * 0x200)
    text2[0 : len(code_vm2)] = code_vm2
    pe2 = tmp_path / "vm2_vip.exe"
    pe2.write_bytes(build_pe64_three_sections(bytes(text2), b"\x00" * 0x200, b"\x00" * 0x200))
    proj2 = karyo.create(pe2, tmp_path / "vm2_vip_ws", discover_functions=False)

    res_vm2 = proj2.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            budgets=karyo.ConcolicBudgetSpec(max_node_splits=0),
        )
    )
    wp2 = res_vm2.walk_profile
    assert wp2 is not None
    lh = next((h for h in wp2.loop_headers if h.va == 0x14000100a), None)
    assert lh is not None, wp2.loop_headers
    assert "RDI" in lh.candidate_vips, lh.candidate_vips
    diag2 = res_vm2.diagnose_walk()
    assert "candidate_vip @ 0x14000100a" in diag2 and "RDI" in diag2, diag2


def test_volatile_clobber_policy_zero_vs_opaque_and_unknown_abi(tmp_path: Path) -> None:
    """Opt-in `volatile_clobber_policy="zero"` zeros caller-saved volatile regs/flags on
    ABI-resolved calls (preserving return register and default `"opaque"` soundness), while
    staying fail-closed `"opaque"` on unknown-ABI and unresolved indirect calls."""
    # Validation on both CallBoundarySpec and CallEffect
    with pytest.raises(ValueError, match="volatile_clobber_policy"):
        karyo.CallBoundarySpec(volatile_clobber_policy="bogus")
    with pytest.raises(ValueError, match="volatile_clobber_policy"):
        karyo.CallEffect("f", 0, volatile_clobber_policy="bogus")

    # External call at 0x140001100, then branch on volatile r10 (`test r10, r10; cmovne`)
    # returning `rax + 0xAA` (if r10 == 0) or `rax + 0xBB` (if r10 != 0) so return reg `rax` stays live!
    text = bytearray(b"\xCC" * 0x200)
    entry = (
        b"\x48\x83\xEC\x28"  # sub rsp, 0x28
        b"\xE8\xF7\x00\x00\x00"  # call 0x140001100
        b"\x48\xBB" + struct.pack("<Q", 0x140001050)  # mov rbx, 0x140001050
        + b"\x48\xBA" + struct.pack("<Q", 0x140001060)  # mov rdx, 0x140001060
        + b"\x4D\x85\xD2"  # test r10, r10
        b"\x48\x0F\x45\xDA"  # cmovne rbx, rdx
        b"\xFF\xE3"  # jmp rbx
    )
    text[0 : len(entry)] = entry
    # 0x50: add rax, 0xAA; add rsp, 0x28; ret
    text[0x50 : 0x5B] = b"\x48\x05\xAA\x00\x00\x00\x48\x83\xC4\x28\xC3"
    # 0x60: add rax, 0xBB; add rsp, 0x28; ret
    text[0x60 : 0x6B] = b"\x48\x05\xBB\x00\x00\x00\x48\x83\xC4\x28\xC3"
    text[0x100 : 0x103] = b"\x31\xC0\xC3"

    pe = tmp_path / "vol_policy.exe"
    pe.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe, tmp_path / "vol_policy_ws", discover_functions=False)

    # 1. Default ("opaque") preserves opaque clobber_reg and both branches.
    res_opq = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001080,
                callee_effects={0x140001100: karyo.CallEffect("known_api", arity=0)},
            ),
        )
    )
    assert res_opq.ir.verify()[0]
    assert "@karyo.intrinsic.clobber_reg" in res_opq.ir.text
    assert res_opq.vm_exits == 2

    # 2. Global `volatile_clobber_policy="zero"` on known-ABI call eliminates clobber_reg,
    #    folds dead r10!=0 branch, and keeps return value from `@known_api()` live.
    res_zero = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001080,
                volatile_clobber_policy="zero",
                callee_effects={0x140001100: karyo.CallEffect("known_api", arity=0)},
            ),
        )
    )
    assert res_zero.ir.verify()[0]
    ir_zero = res_zero.ir.text
    assert "@karyo.intrinsic.clobber_reg" not in ir_zero, ir_zero
    assert "@known_api()" in ir_zero, ir_zero
    assert res_zero.vm_exits == 1, ir_zero
    assert "170" in ir_zero and "187" not in ir_zero, ir_zero

    # 3. Per-callee override (`"zero"` under global `"opaque"`, and `"opaque"` under global `"zero"`).
    res_per_zero = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001080,
                volatile_clobber_policy="opaque",
                callee_effects={
                    0x140001100: karyo.CallEffect("known_api", arity=0, volatile_clobber_policy="zero")
                },
            ),
        )
    )
    assert res_per_zero.ir.verify()[0]
    assert "@karyo.intrinsic.clobber_reg" not in res_per_zero.ir.text
    assert res_per_zero.vm_exits == 1

    res_per_opq = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001080,
                volatile_clobber_policy="zero",
                callee_effects={
                    0x140001100: karyo.CallEffect("known_api", arity=0, volatile_clobber_policy="opaque")
                },
            ),
        )
    )
    assert res_per_opq.ir.verify()[0]
    assert "@karyo.intrinsic.clobber_reg" in res_per_opq.ir.text
    assert res_per_opq.vm_exits == 2

    # 4. Unknown-ABI callee (`arity=-1`) MUST stay fail-closed opaque even when global policy is `"zero"`.
    res_unk = proj.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=0x140001080,
                volatile_clobber_policy="zero",
                callee_effects={0x140001100: karyo.CallEffect("unknown_api", arity=-1)},
            ),
        )
    )
    assert res_unk.ir.verify()[0]
    assert "@karyo.intrinsic.clobber_reg" in res_unk.ir.text
    assert res_unk.vm_exits == 2

    # 5. Unresolved indirect call (`call rcx`) MUST stay fail-closed opaque even under global `"zero"`.
    text_ind = bytearray(b"\xCC" * 0x200)
    entry_ind = (
        b"\x48\x83\xEC\x28"  # sub rsp, 0x28
        b"\xFF\xD1"  # call rcx
        b"\x48\xB8" + struct.pack("<Q", 0x140001040)  # mov rax, 0x140001040
        + b"\x4C\x01\xD0"  # add rax, r10
        b"\xFF\xE0"  # jmp rax
    )
    text_ind[0 : len(entry_ind)] = entry_ind
    text_ind[0x40 : 0x4A] = b"\xB8\x22\x22\x00\x00\x48\x83\xC4\x28\xC3"
    pe_ind = tmp_path / "vol_ind.exe"
    pe_ind.write_bytes(build_pe64_three_sections(bytes(text_ind), b"\x00" * 64, b"\x00" * 0x200))
    proj_ind = karyo.create(pe_ind, tmp_path / "vol_ind_ws", discover_functions=False)
    res_ind = proj_ind.explore_concolic(
        karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(volatile_clobber_policy="zero"),
        )
    )
    assert res_ind.ir.verify()[0]
    assert "@karyo.jump_indirect" in res_ind.ir.text
    assert "8738" not in res_ind.ir.text




