"""Regression tests for ConcolicExplorer soundness, CallEffect, SecurityCookie, and diagnostics."""

from __future__ import annotations

import struct
from pathlib import Path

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
        max_node_splits=64,
        max_concrete_loop_iters=512,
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
        arenas=[karyo.MemoryArena("vmctx", 0x140003000, 0x100)],
        call_boundary=karyo.CallBoundarySpec(
            entry_va=0x140001000,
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
