"""Self-contained TDD regressions for x86 concolic, ABI, pass, and patcher fixes."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import karyo
from karyo import (
    CallBoundarySpec,
    CallEffect,
    ConcolicBudgetSpec,
    ConcolicConfig,
    ConcolicIndirectSpec,
    ConcolicMemorySpec,
    ConcolicPostOptSpec,
    NodeKeySpec,
    passes,
)
from test_extracted_vm_regressions import _build_pe32_three_sections
from test_patcher_and_abi_hardening import _build_pe32_with_reloc


def test_localize_stack_frame_reuses_compacted_cstack_frame(tmp_path: Path) -> None:
    """LocalizeStackFramePass must reuse %karyo_cstack_frame instead of splitting a second %karyo_local_frame."""
    # Entry at 0x401000 (x86 cdecl(int n)):
    #   sub esp, 0x400
    #   mov dword [esp+0x280], 0x11223344
    #   mov ecx, [esp+0x404]        ; arg0 = n
    #   and ecx, 7
    #   lea esi, [esp+0x280]
    # .loop:
    #   mov [esi], cl
    #   inc esi
    #   dec ecx
    #   jnz .loop                   ; pointer-induction loop -> triggers partition_and_compact_stack_arena -> %karyo_cstack_frame
    #   lea eax, [esp+0x10]
    #   push eax
    #   call 0x401100               ; external call taking &[esp+0x10] -> triggers localize_stack_frame
    #   add esp, 4
    #   mov eax, [esp+0x280]
    #   add eax, [esp+0x10]
    #   add esp, 0x400
    #   ret
    text = bytearray()
    text += bytes([0x81, 0xEC]) + struct.pack("<I", 0x400)
    text += bytes([0xC7, 0x84, 0x24]) + struct.pack("<II", 0x280, 0x11223344)
    text += bytes([0x8B, 0x8C, 0x24]) + struct.pack("<I", 0x404)
    text += bytes([0x83, 0xE1, 0x07])
    text += bytes([0x8D, 0xB4, 0x24]) + struct.pack("<I", 0x280)
    loop_va = len(text)
    text += bytes([0x88, 0x0E, 0x46, 0x49])
    text += bytes([0x75, (loop_va - (len(text) + 2)) & 0xFF])
    text += bytes([0x8D, 0x44, 0x24, 0x10, 0x50])
    rel = 0x100 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel)
    text += bytes([0x83, 0xC4, 0x04])
    text += bytes([0x8B, 0x84, 0x24]) + struct.pack("<I", 0x280)
    text += bytes([0x03, 0x44, 0x24, 0x10])
    text += bytes([0x81, 0xC4]) + struct.pack("<I", 0x400) + bytes([0xC3])
    text += b"\xCC" * (0x100 - len(text))
    # 0x401100: cdecl helper that overwrites *arg0
    text += bytes([0x8B, 0x44, 0x24, 0x04, 0xC7, 0x00]) + struct.pack("<I", 0xDEADBEEF) + bytes([0xC3])

    pe = tmp_path / "split_frame.exe"
    pe.write_bytes(_build_pe32_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="test_fn",
        symbolic_caller_stack_args=1,
        post_opt=ConcolicPostOptSpec(attach_dynamic_arena_accesses=True),
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401080)],
            callee_effects={0x401100: CallEffect(symbol_name="ext_fill", arity=1)},
        ),
    )
    res = proj.explore_concolic(cfg)
    ir_txt = res.ir.text
    assert res.ir.metrics.alloca_count == 1, f"Expected single unified frame alloca, got:\n{ir_txt}"
    assert not ("karyo_cstack_frame" in ir_txt and "karyo_local_frame" in ir_txt), (
        f"Split stack frame allocas detected:\n{ir_txt}"
    )


def test_stack_out_param_clobber_lowered_without_byte_explosion(tmp_path: Path) -> None:
    """Stack out-param clobbers must not emit mem_clobber_byte explosions or survive localization/COFF."""
    # Entry at 0x401000 (x86 cdecl(int idx)):
    #   sub esp, 0x80
    #   mov dword [esp+0x10], 0x11223344
    #   mov dword [esp+0x34], 0x55667788   ; offset +0x24 past &buf (> default 32-byte sync window!)
    #   lea eax, [esp+0x10]
    #   push eax
    #   call 0x401100                      ; external call writing out-params at [esp+0x10..+0x40]
    #   add esp, 4
    #   mov eax, [esp+0x10]
    #   add eax, [esp+0x34]                ; must stay a real load i32, never folded to 0x55667788, never mem_clobber_byte!
    #   add esp, 0x80
    #   ret
    text = bytearray()
    text += bytes([0x81, 0xEC]) + struct.pack("<I", 0x80)
    text += bytes([0xC7, 0x44, 0x24, 0x10]) + struct.pack("<I", 0x11223344)
    text += bytes([0xC7, 0x44, 0x24, 0x34]) + struct.pack("<I", 0x55667788)
    text += bytes([0x8D, 0x44, 0x24, 0x10, 0x50])
    rel = 0x100 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel)
    text += bytes([0x83, 0xC4, 0x04])
    text += bytes([0x8B, 0x44, 0x24, 0x10])
    text += bytes([0x03, 0x44, 0x24, 0x34])
    text += bytes([0x81, 0xC4]) + struct.pack("<I", 0x80) + bytes([0xC3])
    text += b"\xCC" * (0x100 - len(text))
    text += bytes([0x8B, 0x44, 0x24, 0x04, 0xC7, 0x00]) + struct.pack("<I", 0xDEADBEEF) + bytes([0xC3])

    pe = tmp_path / "clobber_stack.exe"
    pe.write_bytes(_build_pe32_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="clobber_test",
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401080)],
            callee_effects={0x401100: CallEffect(symbol_name="ext_fill", arity=1)},
        ),
    )
    res = proj.explore_concolic(cfg)
    ir_txt = res.ir.text
    assert "mem_clobber_byte" not in ir_txt, f"Unlowered mem_clobber_byte survived:\n{ir_txt}"
    assert "clobber_range" not in ir_txt, f"Unlowered clobber_range survived on escaped stack frame:\n{ir_txt}"
    assert "load <2 x i8>" not in ir_txt, f"Byte-shattered vector load survived:\n{ir_txt}"
    assert "1432778632" not in ir_txt.split("call i32 @ext_fill")[1], f"Stale pre-call store folded across call:\n{ir_txt}"
    assert res.ir.metrics.insn_count < 60, f"Clobber explosion ({res.ir.metrics.insn_count} insns):\n{ir_txt}"


def test_pe_patcher_resolves_x86_stdcall_and_fastcall_karyo_va_symbols(tmp_path: Path) -> None:
    """PEPatcher must resolve x86 stdcall (___karyo_va_...@N) and fastcall (@__karyo_va_...@N) symbols."""
    # Entry at 0x401000: pushes 2 args, calls stdcall helper at 0x401100 (ret 8), returns eax.
    text = bytearray()
    text += bytes([0x6A, 0x02, 0x6A, 0x01])                         # push 2; push 1
    rel = 0x100 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel)                        # call 0x401100
    text += bytes([0xC3])                                           # ret
    text += b"\xCC" * (0x100 - len(text))
    # 0x401100: stdcall(a, b) -> a + b; ret 8
    text += bytes([0x8B, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xC2, 0x08, 0x00])

    pe = tmp_path / "stdcall_patch.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="caller_fn",
        call_boundary=CallBoundarySpec(
            entry_end_va=0x401040,
            internal_ranges=[(0x401000, 0x401040)],
            external_ranges=[(0x401100, 0x401200)],
        ),
    )
    with proj.experiment("stdcall_patch") as exp:
        res = proj.explore_concolic(cfg)
        assert "x86_stdcallcc i32 @__karyo_va_401100" in res.ir.text, res.ir.text
        fn = proj.func(0x401000)
        fn.replace_ir(res.ir)
        exp.commit("unflattened stdcall caller")

    out_bin = tmp_path / "stdcall_patched.exe"
    rep = proj.patch_binary(out_bin, functions=[0x401000])
    assert rep.karyo_section_size > 0
    assert out_bin.exists()


def test_x86_thiscall_fastcall_and_64bit_return_call_effects(tmp_path: Path) -> None:
    """CallEffect must model x86 thiscall (ECX), fastcall (ECX/EDX), and 64-bit EDX:EAX returns."""
    # Entry at 0x401000 (x86 cdecl(int a, int b)):
    #   mov ecx, [esp+4]      ; a -> ECX (thiscall this)
    #   push dword [esp+8]    ; b on stack (arg1 of thiscall, callee pops 4)
    #   call 0x401100         ; thiscall(ECX=a, stack=b) -> EAX
    #   mov ecx, eax          ; arg0 of fastcall
    #   mov edx, [esp+8]      ; arg1 of fastcall
    #   push 7                ; arg2 of fastcall on stack (callee pops 4)
    #   call 0x401120         ; fastcall(ECX, EDX, 7) -> 64-bit EDX:EAX
    #   add eax, edx          ; combine low32 + high32 from 64-bit return!
    #   ret
    text = bytearray()
    text += bytes([0x8B, 0x4C, 0x24, 0x04])                         # mov ecx, [esp+4]
    text += bytes([0xFF, 0x74, 0x24, 0x08])                         # push dword [esp+8]
    rel1 = 0x100 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel1)                       # call 0x401100 (thiscall, ret 4)
    text += bytes([0x89, 0xC1])                                     # mov ecx, eax
    text += bytes([0x8B, 0x54, 0x24, 0x08])                         # mov edx, [esp+8]
    text += bytes([0x6A, 0x07])                                     # push 7
    rel2 = 0x120 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel2)                       # call 0x401120 (fastcall, ret 4, ret_kind="gpr64")
    text += bytes([0x01, 0xD0])                                     # add eax, edx
    text += bytes([0xC3])                                           # ret
    text += b"\xCC" * (0x100 - len(text))
    # 0x401100: thiscall(this=ecx, x=[esp+4]) -> ecx + x; ret 4
    text += bytes([0x8D, 0x04, 0x0C])                               # dummy body
    text += bytes([0x8B, 0x44, 0x24, 0x04, 0x01, 0xC8, 0xC2, 0x04, 0x00])
    text += b"\xCC" * (0x120 - len(text))
    # 0x401120: fastcall(ecx, edx, [esp+4]) -> ret 4
    text += bytes([0x89, 0xC8, 0xC2, 0x04, 0x00])

    pe = tmp_path / "x86_ccs.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="cc_test",
        symbolic_caller_stack_args=2,
        call_boundary=CallBoundarySpec(
            entry_end_va=0x401080,
            internal_ranges=[(0x401000, 0x401080)],
            callee_effects={
                0x401100: CallEffect(symbol_name="thiscall_fn", arity=2, calling_conv="thiscall"),
                0x401120: CallEffect(symbol_name="fastcall_i64_fn", arity=3, calling_conv="fastcall", ret_kind="gpr64"),
            },
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    ir_txt = res.ir.text
    assert "x86_thiscallcc i32 @thiscall_fn(i32" in ir_txt, ir_txt
    assert "x86_fastcallcc i64 @fastcall_i64_fn(i32" in ir_txt, ir_txt
    # Must extract both low 32 (EAX) and high 32 (EDX = lshr 32) and add them!
    assert "lshr i64" in ir_txt and "add i32" in ir_txt, ir_txt
    assert "clobber_reg" not in ir_txt, ir_txt


def test_indirect_call_site_effects_and_state_pc(tmp_path: Path) -> None:
    """Per-site indirect CallEffect and state.pc must handle dynamically resolved x86 stdcall APIs without ESP drift."""
    # Entry at 0x401000 (x86 cdecl(int x)):
    #   sub esp, 0x10
    #   mov eax, [esp+0x14]       ; arg0 = x
    #   mov [esp+0x0c], eax       ; local_x = x
    #   call 0x401100             ; resolve_api() -> returns symbolic function ptr in EAX
    #   push 4; push 3; push 2; push 1
    #   call eax                  ; <-- indirect stdcall(1,2,3,4), callee pops 16 bytes!
    #   add eax, [esp+0x0c]       ; reads local_x (ONLY right if ESP was restored by +16!)
    #   add esp, 0x10
    #   ret
    text = bytearray()
    text += bytes([0x83, 0xEC, 0x10])                               # sub esp, 0x10
    text += bytes([0x8B, 0x44, 0x24, 0x14])                         # mov eax, [esp+0x14]
    text += bytes([0x89, 0x44, 0x24, 0x0C])                         # mov [esp+0x0c], eax
    rel = 0x100 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel)                        # call 0x401100 (resolve_api)
    text += bytes([0x6A, 0x04, 0x6A, 0x03, 0x6A, 0x02, 0x6A, 0x01]) # push 4,3,2,1
    ind_call_va = 0x401000 + len(text)
    text += bytes([0xFF, 0xD0])                                     # call eax
    text += bytes([0x03, 0x44, 0x24, 0x0C])                         # add eax, [esp+0x0c]
    text += bytes([0x83, 0xC4, 0x10, 0xC3])                         # add esp, 0x10; ret
    text += b"\xCC" * (0x100 - len(text))
    text += bytes([0xB8, 0x00, 0x00, 0x00, 0x00, 0xC3])             # dummy resolver

    pe = tmp_path / "ind_stdcall.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    # 1) Declarative site_effects keyed by call-site VA
    cfg1 = ConcolicConfig(
        entry_va=0x401000,
        func_name="dyn_api_site",
        symbolic_caller_stack_args=1,
        call_boundary=CallBoundarySpec(
            entry_end_va=0x401080,
            internal_ranges=[(0x401000, 0x401080)],
            callee_effects={0x401100: CallEffect(symbol_name="resolve_api", arity=0)},
            site_effects={ind_call_va: CallEffect(symbol_name="MyStdcallApi", arity=4, calling_conv="stdcall")},
        ),
    )
    res1 = proj.explore_concolic(cfg1)
    ok, err = res1.ir.verify()
    assert ok, err
    assert res1.vm_exits == 1, f"Expected clean return (no ESP drift), got vm_exits={res1.vm_exits}:\n{res1.ir.text}"
    assert "x86_stdcallcc i32 @MyStdcallApi(i32 1, i32 2, i32 3, i32 4)" in res1.ir.text, res1.ir.text

    # 2) Dynamic custom_call_fn inspecting state.pc on the indirect call site
    seen_pcs: list[int] = []

    def on_call(state: karyo.ConcolicStateProxy, target_va: int):
        seen_pcs.append(state.pc)
        if target_va == 0 and state.pc == ind_call_va:
            return CallEffect(symbol_name="HookedStdcallApi", arity=4, calling_conv="stdcall")
        return None

    cfg2 = ConcolicConfig(
        entry_va=0x401000,
        func_name="dyn_api_hook",
        symbolic_caller_stack_args=1,
        call_boundary=CallBoundarySpec(
            entry_end_va=0x401080,
            internal_ranges=[(0x401000, 0x401080)],
            callee_effects={0x401100: CallEffect(symbol_name="resolve_api", arity=0)},
            custom_call_fn=on_call,
        ),
    )
    res2 = proj.explore_concolic(cfg2)
    assert ind_call_va in seen_pcs, f"Expected state.pc == {hex(ind_call_va)} in {list(map(hex, seen_pcs))}"
    assert "x86_stdcallcc i32 @HookedStdcallApi(i32 1, i32 2, i32 3, i32 4)" in res2.ir.text, res2.ir.text


def test_call_stack_keying_avoids_false_loop_in_stack_pushing_helper(tmp_path: Path) -> None:
    """Internal call-stack keying must distinguish multiple call sites of a helper that pushes locals/regs."""
    # Entry at 0x401000 (x86 cdecl(int x)): calls stack-pushing helper 5 times (exceeds default split cap if NodeKey collides!).
    text = bytearray()
    text += bytes([0x8B, 0x44, 0x24, 0x04])                         # mov eax, [esp+4]
    for _ in range(5):
        rel = 0x100 - (len(text) + 5)
        text += b"\xE8" + struct.pack("<i", rel)                    # call 0x401100
        text += bytes([0x83, 0xC0, 0x01])                           # add eax, 1
    text += bytes([0xC3])                                           # ret
    text += b"\xCC" * (0x100 - len(text))
    # 0x401100 helper: push ecx; test al, 1; jz .even; add eax, 10; jmp .done; .even: add eax, 20; .done: pop ecx; ret
    text += bytes([0x51])                                           # push ecx
    text += bytes([0xA8, 0x01])                                     # test al, 1
    text += bytes([0x74, 0x05])                                     # jz +5 (.even)
    text += bytes([0x83, 0xC0, 0x0A])                               # add eax, 10
    text += bytes([0xEB, 0x03])                                     # jmp +3 (.done)
    text += bytes([0x83, 0xC0, 0x14])                               # .even: add eax, 20
    text += bytes([0x59, 0xC3])                                     # .done: pop ecx; ret

    pe = tmp_path / "helper_push.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="five_helper_calls",
        symbolic_caller_stack_args=1,
        budgets=ConcolicBudgetSpec(max_node_splits=1),
        call_boundary=CallBoundarySpec(
            entry_end_va=0x401060,
            internal_ranges=[(0x401000, 0x401060), (0x401100, 0x401140)],
        ),
        node_key=NodeKeySpec(hash_call_stack=True),
    )
    res = proj.explore_concolic(cfg)
    assert len(res.unresolved_sites) == 0, f"Helper call-site collision caused unresolved sites: {res.unresolved_sites}"
    assert "karyo.jump_indirect" not in res.ir.text, res.ir.text
    assert res.split_cap_hits == 0, f"NodeKey collided inside stack-pushing helper (split_cap_hits={res.split_cap_hits})"
    # All 5 call sites must produce distinct NodeKeys inside .done (never merging across distinct callers!).
    done_places = [p for p in res.places if p.addr == 0x40110D]
    assert len(done_places) == 5, f"Expected 5 distinct call-site keys at .done (0x40110d), got {done_places}"
    assert res.vm_exits >= 1


def test_internal_ranges_precedence_and_auto_inline_outlined_gadgets(tmp_path: Path) -> None:
    """Narrow internal_ranges must override broad external_ranges, and auto_inline_max_insns must inline outlined leaf gadgets."""
    # Entry at 0x401000:
    #   mov eax, [esp+4]
    #   mov ecx, 0x5408DB9D
    #   call 0x401100            ; malware 0x443145 outlined index decoder (6 insns, leaf)
    #   call 0x401140            ; malware 0x40fb71 outlined parity opaque predicate (6 insns, leaf)
    #   jz .ok
    #   xor eax, eax
    # .ok:
    #   ret
    text = bytearray()
    text += bytes([0x8B, 0x44, 0x24, 0x04])                         # mov eax, [esp+4]
    text += bytes([0xB9]) + struct.pack("<I", 0x5408DB9D)           # mov ecx, 0x5408DB9D
    rel1 = 0x100 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel1)                       # call 0x401100
    rel2 = 0x140 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel2)                       # call 0x401140
    text += bytes([0x74, 0x02, 0x31, 0xC0, 0xC3])                   # jz +2; xor eax, eax; ret
    text += b"\xCC" * (0x100 - len(text))
    # 0x401100: exact bytes from stage2 0x443145 (add eax,ecx; xor eax,0xABF72462; add eax,ecx; bswap eax; mov ecx,0xE69ECCB8; ret)
    text += bytes.fromhex("01c8356224f7ab01c80fc8b9b8cc9ee6c3")
    text += b"\xCC" * (0x140 - len(text))
    # 0x401140: exact bytes from stage2 0x40fb71 with .data addr 0x403000 (mov eax,[0x403000]; mov ecx,eax; not ecx; imul ecx,eax; test cl,1; ret)
    text += bytes([0xA1]) + struct.pack("<I", 0x403000) + bytes.fromhex("89c1f7d10fafc8f6c101c3")

    pe = tmp_path / "outlined_gadgets.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    # Case A: narrow internal_ranges helpers inside broad external_ranges (whole .text)
    cfg_a = ConcolicConfig(
        entry_va=0x401000,
        func_name="narrow_internal_ranges",
        symbolic_caller_stack_args=1,
        call_boundary=CallBoundarySpec(
            entry_end_va=0x401040,
            internal_ranges=[(0x401000, 0x401040), (0x401100, 0x401120), (0x401140, 0x401160)],
            external_ranges=[(0x401000, 0x401800)],
        ),
    )
    res_a = proj.explore_concolic(cfg_a)
    assert "__karyo_va_401100" not in res_a.ir.text, f"Narrow vm_range was overridden by broad external_ranges:\n{res_a.ir.text}"
    assert "__karyo_va_401140" not in res_a.ir.text, res_a.ir.text

    # Case B: auto_inline_max_insns=8 automatically inlines both leaf gadgets without listing them in internal_ranges!
    cfg_b = ConcolicConfig(
        entry_va=0x401000,
        func_name="auto_inline_leaf",
        symbolic_caller_stack_args=1,
        call_boundary=CallBoundarySpec(
            entry_end_va=0x401040,
            internal_ranges=[(0x401000, 0x401040)],
            auto_inline_max_insns=8,
        ),
    )
    res_b = proj.explore_concolic(cfg_b)
    assert "__karyo_va_401100" not in res_b.ir.text, f"Leaf gadget 0x401100 was not auto-inlined:\n{res_b.ir.text}"
    assert "__karyo_va_401140" not in res_b.ir.text, f"Leaf gadget 0x401140 was not auto-inlined:\n{res_b.ir.text}"


def test_resolved_external_indirect_call_resumes_when_esp_widened(tmp_path: Path) -> None:
    """When a `call reg` resolves to an external function after ESP widened, exploration must resume at call_next_va."""
    # .rdata at 0x402000 holds 0x401100 (so 0x401100 + 0x100 = 0x401200 external callee).
    rdata = struct.pack("<I", 0x401100) + b"\x00" * 60
    # Entry at 0x401000:
    #   push ebp; mov ebp, esp
    #   and ecx, 0x1C; sub esp, ecx   ; dynamic alloca -> ESP is symbolic at `call eax`
    #   mov eax, [0x402000]
    #   add eax, 0x100                ; eax = 0x401200 (external!)
    #   call eax                      ; <-- indirect call to external 0x401200 with symbolic ESP
    #   add eax, 42
    #   call 0x401220                 ; <-- marker call that MUST be reached after resuming from `call eax`!
    #   mov esp, ebp; pop ebp; ret
    text = bytearray()
    text += bytes([0x55, 0x89, 0xE5])                               # push ebp; mov ebp, esp
    text += bytes([0x83, 0xE1, 0x1C])                               # and ecx, 0x1c
    text += bytes([0x29, 0xCC])                                     # sub esp, ecx  (symbolic ESP!)
    text += bytes([0xA1]) + struct.pack("<I", 0x402000)             # mov eax, [0x402000]
    text += bytes([0x05]) + struct.pack("<I", 0x100)                # add eax, 0x100
    text += bytes([0xFF, 0xD0])                                     # call eax
    text += bytes([0x83, 0xC0, 0x2A])                               # add eax, 42
    rel = 0x220 - (len(text) + 5)
    text += b"\xE8" + struct.pack("<i", rel)                        # call 0x401220
    text += bytes([0x89, 0xEC, 0x5D, 0xC3])                         # mov esp, ebp; pop ebp; ret
    text += b"\xCC" * (0x200 - len(text))
    text += bytes([0xB8, 0x05, 0x00, 0x00, 0x00, 0xC3])             # 0x401200: mov eax, 5; ret
    text += b"\xCC" * (0x220 - len(text))
    text += bytes([0xC3])                                           # 0x401220: ret

    pe = tmp_path / "widened_indcall.exe"
    pe.write_bytes(_build_pe32_three_sections(bytes(text), rdata, b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="widened_ind_call",
        symbolic_regs=["ecx"],
        budgets=ConcolicBudgetSpec(max_node_splits=0),
        indirect=ConcolicIndirectSpec(use_smt=True),
        call_boundary=CallBoundarySpec(
            entry_end_va=0x401080,
            internal_ranges=[(0x401000, 0x401080)],
            callee_effects={
                0x401200: CallEffect(symbol_name="first_ext", arity=0),
                0x401220: CallEffect(symbol_name="after_ind_call", arity=0),
            },
        ),
        node_key=NodeKeySpec(track_rsp_always=False),
    )
    res = proj.explore_concolic(cfg)
    ir_txt = res.ir.text
    assert "@first_ext" in ir_txt, ir_txt
    assert "@after_ind_call" in ir_txt, f"Exploration terminated at `call eax` instead of resuming:\n{ir_txt}"


def test_mba_simplify_folds_parity_opaque_predicates_without_smt(tmp_path: Path) -> None:
    """MBAAlgebraicPass must fold (x * ~x) & 1 == 0 and (x * (x +/- 1)) & 1 == 0 in O(1) without SMT."""
    # Exact parity opaque predicate pattern from stage2 (0x40fb71 / 0x418c8d):
    #   mov eax, [0x403000]       ; symbolic .data word
    #   mov ecx, eax
    #   not ecx
    #   imul ecx, eax             ; (~x) * x is always even
    #   test cl, 1                ; ZF is always 1
    #   jz .real
    #   mov eax, 0xBAD            ; dead arm
    #   ret
    # .real:
    #   mov eax, [esp+4]          ; x
    #   lea ecx, [eax-1]
    #   imul ecx, eax             ; x * (x - 1) is always even
    #   and ecx, 1                ; == 0
    #   add eax, ecx              ; == x
    #   ret
    text = bytearray()
    text += bytes([0xA1]) + struct.pack("<I", 0x403000)             # mov eax, [0x403000]
    text += bytes.fromhex("89c1f7d10fafc8f6c101")                   # mov ecx,eax; not ecx; imul ecx,eax; test cl,1
    text += bytes([0x74, 0x06])                                     # jz +6 (.real)
    text += bytes([0xB8]) + struct.pack("<I", 0xBAD) + bytes([0xC3])
    # .real:
    text += bytes([0x8B, 0x44, 0x24, 0x04])                         # mov eax, [esp+4]
    text += bytes([0x8D, 0x48, 0xFF])                               # lea ecx, [eax-1]
    text += bytes([0x0F, 0xAF, 0xC8])                               # imul ecx, eax
    text += bytes([0x83, 0xE1, 0x01])                               # and ecx, 1
    text += bytes([0x01, 0xC8, 0xC3])                               # add eax, ecx; ret

    pe = tmp_path / "parity_opaque.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 64))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="parity_fn",
        symbolic_caller_stack_args=1,
        memory=ConcolicMemorySpec(writable_image="unknown"),
        post_opt=ConcolicPostOptSpec(pipeline="mba_simplify,instcombine,simplifycfg,dce"),
        call_boundary=CallBoundarySpec(internal_ranges=[(0x401000, 0x401080)]),
    )
    res = proj.explore_concolic(cfg)
    ir_txt = res.ir.text
    assert "2989" not in ir_txt, f"Dead arm (0xBAD) survived without SMT:\n{ir_txt}"
    assert "mul " not in ir_txt, f"Consecutive-product parity mul was not folded by MBASimplify:\n{ir_txt}"


def test_dead_alloca_pass_eliminates_closed_cycle_chaff_preserves_live(tmp_path: Path) -> None:
    """DeadAllocaPass must eliminate unescaped allocas in closed dynamic-GEP RMW cycles while keeping live allocas."""
    # Entry at 0x401000 (x86 cdecl(int idx)):
    #   Maintains a dead chaff bank in .data [0x403000..0x403030) (promoted to an unescaped arena)
    #   with a self-feeding dynamic-index RMW cycle + dead diamond branch on chaff, alongside a live
    #   dynamically-indexed stack array whose element is returned.
    text = bytearray()
    text += bytes([0x83, 0xEC, 0x20])                               # sub esp, 0x20
    text += bytes([0x8B, 0x4C, 0x24, 0x24])                         # mov ecx, [esp+0x24] (arg0 = idx)
    text += bytes([0x83, 0xE1, 0x03])                               # and ecx, 3
    # Dead chaff RMW cycle on promoted arena [0x403000..0x403030):
    text += bytes([0x8B, 0x04, 0x8D]) + struct.pack("<I", 0x403000) # mov eax, [0x403000 + ecx*4]
    text += bytes([0x35]) + struct.pack("<I", 0x9E3779B9)           # xor eax, 0x9e3779b9
    text += bytes([0x89, 0x04, 0x8D]) + struct.pack("<I", 0x403000) # mov [0x403000 + ecx*4], eax
    # Dead diamond whose branch depends ONLY on chaff and whose arms only mutate chaff:
    text += bytes([0xA8, 0x01, 0x74, 0x07])                         # test al, 1; jz +7
    text += bytes([0x89, 0x04, 0x8D]) + struct.pack("<I", 0x403010) # mov [0x403010 + ecx*4], eax
    # Live local calculation (returned to caller):
    text += bytes([0xC7, 0x44, 0x24, 0x00]) + struct.pack("<I", 10)
    text += bytes([0xC7, 0x44, 0x24, 0x04]) + struct.pack("<I", 20)
    text += bytes([0xC7, 0x44, 0x24, 0x08]) + struct.pack("<I", 30)
    text += bytes([0xC7, 0x44, 0x24, 0x0C]) + struct.pack("<I", 40)
    text += bytes([0x8B, 0x04, 0x8C])                               # mov eax, [esp + ecx*4]
    text += bytes([0x83, 0xC4, 0x20, 0xC3])                         # add esp, 0x20; ret

    pe = tmp_path / "dead_chaff.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 0x40))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="chaff_vs_live",
        symbolic_caller_stack_args=1,
        memory=ConcolicMemorySpec(arenas=[karyo.MemoryArena("chaff_bank", 0x403000, 0x30)]),
        post_opt=ConcolicPostOptSpec(attach_dynamic_arena_accesses=True),
        call_boundary=CallBoundarySpec(internal_ranges=[(0x401000, 0x401080)]),
    )
    res = proj.explore_concolic(cfg)
    res.ir.run_passes([passes.DeadAlloca, passes.SimplifyCFG, passes.O2, passes.DCE])
    ok, err = res.ir.verify()
    assert ok, err
    ir_txt = res.ir.text
    assert "chaff_bank" not in ir_txt, f"Dead closed-cycle alloca survived DeadAllocaPass:\n{ir_txt}"
    assert "2654435769" not in ir_txt and "-1640531527" not in ir_txt, f"Dead chaff xor survived:\n{ir_txt}"
    # Live stack lookup must still be intact (must return one of 10,20,30,40, not collapsed to constant 0)
    assert "10" in ir_txt and "40" in ir_txt, f"Live local array was wrongly damaged:\n{ir_txt}"


def test_summarize_function_follows_tail_jmp_for_stdcall_pop(tmp_path: Path) -> None:
    """summarize_function must follow constant-slot tail jumps (`jmp [imm]`) to discover stdcall `ret N` pop bytes."""
    # Layout in .text (0x401000):
    #   0x401000: push ebp; mov ebp, esp; push 2; push 1; call 0x401500;
    #             mov eax, esp; sub eax, ebp; pop ebp; ret
    #     If 0x401500 is recognized as stdcall(pop=8), esp == ebp after the call, so eax == 0!
    #     If stdcall pop=8 is missed, esp == ebp - 8 after the call, so eax == -8 (wrong stack balance)!
    #   0x401500 (external thunk): jmp dword ptr [0x403000]  -> pointer stored in .data at 0x403000 = 0x401540
    #   0x401540 (real target):    mov eax, 7; ret 8
    text = bytearray(b"\x90" * 0x560)
    caller = bytearray()
    caller += bytes([0x55, 0x89, 0xE5])                              # push ebp; mov ebp, esp
    caller += bytes([0x6A, 0x02, 0x6A, 0x01])                        # push 2; push 1
    rel_call = 0x401500 - (0x401000 + len(caller) + 5)
    caller += bytes([0xE8]) + struct.pack("<i", rel_call)            # call 0x401500
    caller += bytes([0x89, 0xE0, 0x29, 0xE8])                        # mov eax, esp; sub eax, ebp
    caller += bytes([0x5D, 0xC3])                                    # pop ebp; ret
    text[0x00 : len(caller)] = caller

    # 0x401500: jmp dword ptr [0x403000]  (FF 25 00 30 40 00)
    thunk = bytes([0xFF, 0x25]) + struct.pack("<I", 0x403000)
    text[0x500 : 0x500 + len(thunk)] = thunk

    # 0x401540: mov eax, 7; ret 8
    callee = bytes([0xB8]) + struct.pack("<I", 7) + bytes([0xC2, 0x08, 0x00])
    text[0x540 : 0x540 + len(callee)] = callee

    data = bytearray(0x40)
    data[0:4] = struct.pack("<I", 0x401540)

    pe = tmp_path / "tail_jmp_stdcall.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), bytes(data)))
    proj = karyo.create(pe, tmp_path / "ws")

    ov = proj.overlay.clone()
    assert ov.mark_const(0x403000, 4)

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="caller_fn",
        post_opt=ConcolicPostOptSpec(pipeline="default<O2>"),
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x401000, 0x401040)],
            external_ranges=[(0x401500, 0x401560)],
        ),
    )
    res = proj.explore_concolic(cfg, overlay=ov)
    ir_txt = res.ir.text
    assert "x86_stdcallcc" in ir_txt, f"Tail-jump stdcall thunk did not emit x86_stdcallcc:\n{ir_txt}"
    assert "ret i32 0" in ir_txt, f"Caller stack delta (esp - ebp) did not fold to 0 after stdcall ret 8:\n{ir_txt}"


def test_attach_dynamic_arena_handles_negative_base_bias(tmp_path: Path) -> None:
    """promote_memory_arena / provenance attachment must handle `add %idx, (lo - K)` when `%idx >= K` provably lands in arena."""
    # Arena is [0x403030, 0x403070) (64 bytes).
    # Function computes a shifted dynamic index across a branch so InstCombine keeps
    # `add %scaled_idx, 0x403000` (base = lo - 48, negative bias K = 48) while `%scaled_idx >= 48`:
    #   edx = arg0
    #   if (edx & 1): ecx = ((edx >> 1) & 3) + 12   (in [12, 15])
    #   else:         ecx = ((edx >> 2) & 1) + 13   (in [13, 14])
    #   mov dword [0x403000 + ecx*4], 0x55          (address in [0x403030, 0x40306C])
    #   mov eax, [0x403000 + ecx*4]
    #   add eax, ecx                                (keeps ecx multi-use so add/shl stay uncollapsed)
    #   ret
    text = bytearray()
    text += bytes([0x8B, 0x54, 0x24, 0x04])                          # mov edx, [esp+4]
    text += bytes([0xF6, 0xC2, 0x01])                                # test dl, 1
    text += bytes([0x74, 0x0A])                                      # jz +10 (else)
    # then (10 bytes):
    text += bytes([0x89, 0xD1, 0xD1, 0xE9])                          # mov ecx, edx; shr ecx, 1 (4)
    text += bytes([0x83, 0xE1, 0x03, 0x83, 0xC1, 0x0C])              # and ecx, 3; add ecx, 12  (6) -> wait, jump over else!
    text += bytes([0xEB, 0x0B])                                      # jmp +11 (join) -- fix jz target below!
    # Rebuild cleanly with exact relative offsets:
    then_arm = bytes([0x89, 0xD1, 0xD1, 0xE9, 0x83, 0xE1, 0x03, 0x83, 0xC1, 0x0C])
    else_arm = bytes([0x89, 0xD1, 0xC1, 0xE9, 0x02, 0x83, 0xE1, 0x01, 0x83, 0xC1, 0x0D])
    text = bytearray()
    text += bytes([0x8B, 0x54, 0x24, 0x04])                          # mov edx, [esp+4]
    text += bytes([0xF6, 0xC2, 0x01])                                # test dl, 1
    text += bytes([0x74, len(then_arm) + 2])                         # jz else_arm
    text += then_arm
    text += bytes([0xEB, len(else_arm)])                             # jmp join
    text += else_arm
    # join:
    text += bytes([0xC7, 0x04, 0x8D]) + struct.pack("<II", 0x403000, 0x55)  # mov dword [0x403000 + ecx*4], 0x55
    text += bytes([0x8B, 0x04, 0x8D]) + struct.pack("<I", 0x403000)  # mov eax, [0x403000 + ecx*4]
    text += bytes([0x01, 0xC8, 0xC3])                                # add eax, ecx; ret

    pe = tmp_path / "neg_bias_arena.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 0x80))
    proj = karyo.create(pe, tmp_path / "ws")

    cfg = ConcolicConfig(
        entry_va=0x401000,
        func_name="neg_bias_fn",
        symbolic_caller_stack_args=1,
        memory=ConcolicMemorySpec(arenas=[karyo.MemoryArena("shifted_buf", 0x403030, 0x40)]),
        post_opt=ConcolicPostOptSpec(
            pipeline="default<O2>",
            attach_dynamic_arena_accesses=True,
        ),
        call_boundary=CallBoundarySpec(internal_ranges=[(0x401000, 0x401060)]),
    )
    res = proj.explore_concolic(cfg)
    ir_txt = res.ir.text
    assert "addrspace(1)" not in ir_txt, f"Negative-biased arena access stayed in addrspace(1):\n{ir_txt}"
    assert "85" in ir_txt, f"Expected store-to-load constant 0x55 (85) in return:\n{ir_txt}"


def test_stack_promote_handles_aligned_esp_prologue(tmp_path: Path) -> None:
    """StackPromotionPass must resolve local stack offsets across `and esp, -32` (and `-16`) alignment prologues."""
    # Classic MSVC/GCC x86 AVX-aligned prologue (`and esp, -32` exceeds default `align 16` on `%karyo_stack`):
    #   push ebp; mov ebp, esp; and esp, -32; sub esp, 0x40
    #   mov dword [esp+0x10], 0x42
    #   mov eax, [esp+0x10]
    #   mov esp, ebp; pop ebp; ret
    text = bytearray()
    text += bytes([0x55, 0x89, 0xE5])                                # push ebp; mov ebp, esp
    text += bytes([0x83, 0xE4, 0xE0])                                # and esp, -32
    text += bytes([0x83, 0xEC, 0x40])                                # sub esp, 0x40
    text += bytes([0xC7, 0x44, 0x24, 0x10]) + struct.pack("<I", 0x42)  # mov dword [esp+0x10], 0x42
    text += bytes([0x8B, 0x44, 0x24, 0x10])                          # mov eax, [esp+0x10]
    text += bytes([0x89, 0xEC, 0x5D, 0xC3])                          # mov esp, ebp; pop ebp; ret

    pe = tmp_path / "aligned_frame.exe"
    pe.write_bytes(_build_pe32_with_reloc(bytes(text), b"\x00" * 0x40))
    proj = karyo.create(pe, tmp_path / "ws")

    fn = proj.func(0x401000)
    ir = fn.lift()
    ir.run_passes([passes.SROA, passes.InstCombine, passes.StackPromote])
    ok, err = ir.verify()
    assert ok, err
    ir_after_promote = ir.text
    assert "inttoptr" not in ir_after_promote, (
        f"Aligned-frame local access fell back to inttoptr instead of GEP on %karyo_stack:\n{ir_after_promote}"
    )
    ir.run_passes([passes.SROA, passes.O2])
    ok, err = ir.verify()
    assert ok, err
    ir_txt = ir.text
    assert "karyo_stack" not in ir_txt, f"64KB %karyo_stack alloca was not scalarized away:\n{ir_txt}"
    assert "addrspace(1)" not in ir_txt, f"Aligned-frame local access stayed in addrspace(1):\n{ir_txt}"
    assert "ret i32 66" in ir_txt, f"Promoted aligned-frame local did not fold to 0x42 (66):\n{ir_txt}"


def test_emulate_auto_maps_overlay_pages_outside_pe_sections(tmp_path: Path) -> None:
    """Project.emulate() must auto-map OverlayMap regions outside PE sections for read/write and snapshot capture."""
    # mov eax, [0x4F2000]; add eax, 1; mov [0x4F2004], eax; ret
    text = (
        bytes([0xA1])
        + struct.pack("<I", 0x4F2000)
        + bytes([0x83, 0xC0, 0x01, 0xA3])
        + struct.pack("<I", 0x4F2004)
        + bytes([0xC3])
    )
    pe = tmp_path / "emu_ext_ov.exe"
    pe.write_bytes(_build_pe32_with_reloc(text, b"\x00" * 0x40))
    proj = karyo.create(pe, tmp_path / "ws")

    ov = proj.overlay.clone()
    ov.add_mutable(0x4F2000, struct.pack("<II", 41, 0), label="ext_buf")
    emu = proj.emulate(0x401000, overlay=ov, snapshot_ranges=[(0x4F2000, 8)])
    assert emu.halted_cleanly, f"Emulation failed: {emu.error}"
    assert (emu.final_regs["eax"] & 0xFFFFFFFF) == 42
    assert emu.snapshots[0x4F2000] == struct.pack("<II", 41, 42)


def test_project_read_bytes_reads_overlay_and_image(tmp_path: Path) -> None:
    """Project.read_bytes(va, size) must read base PE bytes and honor an optional OverlayMap."""
    text = bytes([0xB8, 0x34, 0x12, 0x00, 0x00, 0xC3])  # mov eax, 0x1234; ret
    data = b"HELLO_KARYO\x00" + b"\x00" * 0x30
    pe = tmp_path / "read_bytes.exe"
    pe.write_bytes(_build_pe32_with_reloc(text, data))
    proj = karyo.create(pe, tmp_path / "ws")

    assert proj.read_bytes(0x401000, len(text)) == text
    assert proj.read_bytes(0x403000, 11) == b"HELLO_KARYO"

    ov = proj.overlay.clone()
    ov.add_const(0x403000, b"PATCHED_BY!", label="patch")
    assert proj.read_bytes(0x403000, 11, overlay=ov) == b"PATCHED_BY!"
    assert proj.read_bytes(0x403000, 11, overlay=ov, const_only=True) == b"PATCHED_BY!"

    with pytest.raises(KeyError):
        proj.read_bytes(0x70000000, 4)









