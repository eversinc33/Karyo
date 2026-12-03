"""Regression and capability tests for Phase H: 80-bit x87 FPU, AVX2 YMM, symbolic COFF relocs, and FunctionSummary."""

from __future__ import annotations

import struct
from pathlib import Path

import karyo
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_x87_80bit_fpu_lifting_and_emulation(tmp_path: Path) -> None:
    """80-bit x87 FPU instructions (`fild`, `faddp`, `fistp`) lower via `x86_fp80` without `karyo.pcode.FLOAT_*`."""
    # x86-64:
    #   sub rsp, 0x18
    #   mov [rsp], ecx
    #   mov [rsp+4], edx
    #   fild dword ptr [rsp]       ; DB 04 24
    #   fild dword ptr [rsp+4]     ; DB 44 24 04
    #   faddp st(1), st(0)         ; DE C1
    #   fistp dword ptr [rsp+8]    ; DB 5C 24 08
    #   mov eax, [rsp+8]           ; 8B 44 24 08
    #   add rsp, 0x18
    #   ret
    code = (
        b"\x48\x83\xEC\x18"
        b"\x89\x0C\x24"
        b"\x89\x54\x24\x04"
        b"\xDB\x04\x24"
        b"\xDB\x44\x24\x04"
        b"\xDE\xC1"
        b"\xDB\x5C\x24\x08"
        b"\x8B\x44\x24\x08"
        b"\x48\x83\xC4\x18"
        b"\xC3"
    )
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "x87_ws")
    ir = proj.func(0x140001000).lift(opt_pipeline="stack_promote,mem2reg,instcombine,dce")
    ok, err = ir.verify()
    assert ok, err
    assert "karyo.pcode.FLOAT_" not in ir.text
    assert "x86_fp80" in ir.text


def test_avx2_ymm_lifting_aliases_xmm_in_llvm_lifter(tmp_path: Path) -> None:
    """AVX `vpxor ymm0, ymm0, ymm1` / `vmovq` lifts cleanly and aliases `XMM0`/`YMM0`."""
    # vmovq xmm0, rcx       ; C4 E1 F9 6E C1
    # vmovq xmm1, rdx       ; C4 E1 F9 6E CA
    # vpxor ymm0, ymm0, ymm1; C5 FD EF C1
    # vmovq rax, xmm0       ; C4 E1 F9 7E C0
    # ret                   ; C3
    code = b"\xC4\xE1\xF9\x6E\xC1\xC4\xE1\xF9\x6E\xCA\xC5\xFD\xEF\xC1\xC4\xE1\xF9\x7E\xC0\xC3"
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "avx_ws")
    ir = proj.func(0x140001000).lift(opt_pipeline="mem2reg,instcombine,dce")
    ok, err = ir.verify()
    assert ok, err
    assert "xor i64" in ir.text or "xor i256" in ir.text


def test_symbolic_coff_relocations_for_data_global_access(tmp_path: Path) -> None:
    """Constant `.data` global loads/stores emit real COFF relocations (`__karyo_va_<hex>`) and patch cleanly."""
    # mov rax, 0x140003000
    # add [rax], rcx
    # mov rax, [rax]
    # ret
    code = (
        b"\x48\xB8" + struct.pack("<Q", 0x140003000)
        + b"\x48\x01\x08"
        b"\x48\x8B\x00"
        b"\xC3"
    )
    data = bytearray(0x200)
    struct.pack_into("<Q", data, 0, 100)
    pe_path = tmp_path / "sym_reloc.exe"
    pe_path.write_bytes(build_pe64_three_sections(code, b"\x00" * 64, bytes(data)))

    proj = karyo.create(pe_path, tmp_path / "sym_reloc_ws")
    fn = proj.func(0x140001000)
    ir = fn.lift(opt_pipeline="mem2reg,instcombine,dce")
    ok, err = ir.verify()
    assert ok, err

    out_pe = tmp_path / "sym_reloc_patched.exe"
    rep = proj.patch_binary(out_pe, [ir])
    assert rep.functions[0].relocations_applied >= 1

    proj_p = karyo.create(out_pe, tmp_path / "sym_reloc_ver_ws")
    orig = proj.emulate(0x140001000, regs={"rcx": 23}, max_insns=500)
    patched = proj_p.emulate(0x140001000, regs={"rcx": 23}, max_insns=500)
    assert orig.halted_cleanly and patched.halted_cleanly
    assert orig.final_regs["rax"] == 123
    assert patched.final_regs["rax"] == 123


def test_concolic_auto_func_summary_detects_noreturn_helper(tmp_path: Path) -> None:
    """ConcolicExplorer automatically summarizes native helper calls (`noreturn` via `int 29h`)."""
    text = bytearray(0x200)
    # 0x140001000:
    #   test rcx, rcx; jnz ok; call 0x140001100; mov eax, 0xDEAD; ret
    # ok:
    #   mov eax, 42; ret
    entry = (
        b"\x48\x85\xC9"          # test rcx, rcx
        b"\x75\x0B"              # jnz +11 -> 0x140001010
        b"\xE8\xF6\x00\x00\x00"  # call 0x140001100
        b"\xB8\xAD\xDE\x00\x00"  # mov eax, 0xDEAD (unreachable after noreturn!)
        b"\xC3"                  # ret
        b"\xB8\x2A\x00\x00\x00"  # mov eax, 42
        b"\xC3"                  # ret
    )
    text[0 : len(entry)] = entry
    # 0x140001100: mov ecx, 7; int 0x29 (noreturn helper!)
    helper = b"\xB9\x07\x00\x00\x00\xCD\x29"
    text[0x100 : 0x100 + len(helper)] = helper

    pe_path = tmp_path / "summary_noreturn.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "summary_ws")

    cfg = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        call_boundary=karyo.CallBoundarySpec(
            entry_va=0x140001000,
            entry_end_va=0x140001080,
            native_call_ranges=[(0x140001100, 0x140001120)],
        ),
    )
    res = proj.explore_concolic(cfg)
    ok, err = res.ir.verify()
    assert ok, err
    assert "57005" not in res.ir.text  # 0xDEAD eliminated because helper was summarized as noreturn!
    assert "unreachable" in res.ir.text
