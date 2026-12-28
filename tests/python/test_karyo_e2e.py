"""End-to-end tests for Karyo OOP Python API, experiments, LLVM lifting, and COFF emission."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import karyo
from karyo import passes


def build_synthetic_pe64(text_code: bytes, rdata_bytes: bytes) -> bytes:
    pe = bytearray(0x1000)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x8664)  # AMD64
    struct.pack_into("<H", pe, coff + 2, 2)       # 2 sections
    struct.pack_into("<H", pe, coff + 16, 0xF0)   # Optional header size
    struct.pack_into("<H", pe, coff + 18, 0x0022) # Executable

    opt = coff + 20
    struct.pack_into("<H", pe, opt + 0, 0x020B)       # PE32+
    struct.pack_into("<I", pe, opt + 16, 0x1000)      # EntryPoint RVA
    struct.pack_into("<Q", pe, opt + 24, 0x140000000) # ImageBase
    struct.pack_into("<I", pe, opt + 32, 0x1000)      # SectionAlignment
    struct.pack_into("<I", pe, opt + 36, 0x200)       # FileAlignment
    struct.pack_into("<H", pe, opt + 40, 6)
    struct.pack_into("<H", pe, opt + 48, 6)
    struct.pack_into("<I", pe, opt + 56, 0x3000)      # SizeOfImage
    struct.pack_into("<I", pe, opt + 60, 0x200)       # SizeOfHeaders
    struct.pack_into("<H", pe, opt + 68, 3)           # CUI
    struct.pack_into("<I", pe, opt + 108, 16)

    sec0 = opt + 0xF0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, len(text_code))
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, 0x200)
    struct.pack_into("<I", pe, sec0 + 20, 0x200)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)  # RX

    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    struct.pack_into("<I", pe, sec1 + 8, len(rdata_bytes))
    struct.pack_into("<I", pe, sec1 + 12, 0x2000)
    struct.pack_into("<I", pe, sec1 + 16, 0x200)
    struct.pack_into("<I", pe, sec1 + 20, 0x400)
    struct.pack_into("<I", pe, sec1 + 36, 0x40000040)  # R

    pe[0x200 : 0x200 + len(text_code)] = text_code
    pe[0x400 : 0x400 + len(rdata_bytes)] = rdata_bytes
    return bytes(pe)


def test_oop_deobfuscation_experiments_and_coff(tmp_path: Path) -> None:
    # Entry function at 0x140001000:
    #   mov rax, [rip + 0xff9]   ; loads constant 0x1337 from 0x140002000
    #   mov r10, rcx             ; MBA: (rcx ^ rdx) + 2*(rcx & rdx) == rcx + rdx
    #   xor r10, rdx
    #   mov r11, rcx
    #   and r11, rdx
    #   shl r11, 1
    #   add r10, r11
    #   add rax, r10             ; result = (rcx + rdx) + 0x1337
    #   ret
    code = bytes([
        0x48, 0x8B, 0x05, 0xF9, 0x0F, 0x00, 0x00,
        0x49, 0x89, 0xCA,
        0x49, 0x31, 0xD2,
        0x49, 0x89, 0xCB,
        0x49, 0x21, 0xD3,
        0x49, 0xD1, 0xE3,
        0x4D, 0x01, 0xDA,
        0x4C, 0x01, 0xD0,
        0xC3,
    ])
    rdata = struct.pack("<Q", 0x1337)

    pe_path = tmp_path / "mba_sample.exe"
    pe_path.write_bytes(build_synthetic_pe64(code, rdata))
    ws_dir = tmp_path / "mba_sample.karyo"

    proj = karyo.create(pe_path, ws_dir)
    assert proj.arch == "x86_64"
    assert proj.image_base == 0x140000000
    assert proj.entry_point == 0x140001000

    # Progressive-disclosure triage + CFG outline
    triage = proj.triage(limit=5)
    assert len(triage) == 1
    assert triage[0].va == 0x140001000
    assert triage[0].bitwise_ratio > 0.4

    fn = proj.func(0x140001000)
    outline = fn.cfg().outline()
    assert outline["block_count"] == 1

    # 1. Baseline unoptimized lift committed
    with proj.experiment("baseline") as exp:
        base_ir = fn.lift(opt_pipeline="", promote_registers=False, fold_overlay=False)
        ok, err = base_ir.verify()
        assert ok, err
        base_insns = base_ir.metrics.insn_count
        exp.commit("Unoptimized baseline")

    # 2. Failed experiment auto-rolls back when uncommitted
    with proj.experiment("aborted_try") as exp:
        _ = fn.lift(opt_pipeline="mem2reg")
        # intentionally do NOT commit
    assert proj.branch == "main"
    assert fn.load_ir().metrics.insn_count == base_insns

    # 3. Successful deobfuscation experiment with OverlayFold + MBASimplify + LLVM O2
    with proj.experiment("deobf_mba_and_overlay") as exp:
        ov = fn.overlay.clone()
        assert ov.read_const_uint(0x140002000, 8) == 0x1337
        ir = fn.lift(
            overlay=ov,
            opt_pipeline=[
                passes.Mem2Reg,
                passes.InstCombine,
                passes.OverlayFold,
                passes.O2,
                passes.MBASimplify,
                passes.O2,
            ],
        )
        ok, err = ir.verify()
        assert ok, err
        assert ir.metrics.load_count == 0
        assert "4919" in ir.text  # 0x1337 == 4919
        assert "xor" not in ir.text  # MBA collapsed!

        diff = exp.diff(fn)
        assert diff.insns_delta < 0
        assert diff.insns_ratio < 0.2
        exp.commit("Collapsed MBA and folded constant overlay")

    # 4. Reopen workspace and emit Windows COFF .obj
    proj2 = karyo.open(ws_dir)
    out_obj = tmp_path / "entry.obj"
    coff = proj2.func(0x140001000).compile_coff(out_obj)
    assert out_obj.exists()
    assert len(coff) > 64
    assert struct.unpack_from("<H", coff, 0)[0] == 0x8664  # IMAGE_FILE_MACHINE_AMD64


def test_native_llvm_newpm_nested_pipeline(tmp_path: Path) -> None:
    """Karyo PassInfoMixin passes compose inside explicit LLVM NewPM module/function syntax."""
    code = bytes([0x48, 0x8D, 0x41, 0x05, 0xC3])  # lea rax, [rcx+5]; ret
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "newpm_ws")
    fn = proj.func(0x140001000)
    ir = fn.lift(opt_pipeline="module(stack_promote,function(mem2reg,instcombine<max-iterations=4>,dce),mba_simplify)")
    ok, err = ir.verify()
    assert ok, err
    assert "add i64 %rcx, 5" in ir.text


def test_patch_raw_shim(tmp_path: Path) -> None:
    """Verify `patch_binary(..., use_raw_state_shim=True)` wraps raw-state IR with GPR-preserving ABI shim."""
    code = bytes([0x48, 0x8D, 0x41, 0x05, 0xC3])  # lea rax, [rcx+5]; ret
    pe_path = tmp_path / "raw_shim.exe"
    pe_path.write_bytes(build_synthetic_pe64(code, b"\x00" * 16))
    ws_path = tmp_path / "raw_shim.karyo"
    out_exe = tmp_path / "patched_raw_shim.exe"

    proj = karyo.create(pe_path, ws_path)
    with proj.experiment("lift_raw") as exp:
        raw_ir = proj.func(0x140001000).lift(raw_state_abi=True)
        assert "karyo.raw_state_abi" in raw_ir.text
        exp.commit("raw_abi")

    # Without use_raw_state_shim=True, Project::patch_binary fails closed on raw_state_abi IR.
    with pytest.raises(RuntimeError):
        proj.patch_binary(tmp_path / "no_shim.exe", [0x140001000])

    rep = proj.patch_binary(out_exe, [0x140001000], use_raw_state_shim=True)
    assert len(rep.functions) == 1
    assert out_exe.exists()

    patched_proj = karyo.create(out_exe, tmp_path / "patched_ws", discover_functions=False)
    emu = patched_proj.emulate(0x140001000, regs={"rcx": 37, "rbx": 0x1122334455667788})
    assert emu.halted_cleanly, emu.error
    assert emu.final_regs["rax"] == 42
    assert emu.final_regs["rbx"] == 0x1122334455667788


def test_workspace_unicode_path_roundtrip(tmp_path: Path) -> None:
    ws_dir = tmp_path / "静态分析 Δ" / "📂.karyo"
    with pytest.raises(RuntimeError, match="Workspace not found") as exc:
        karyo.open(ws_dir)
    assert str(ws_dir) in str(exc.value)
    assert not ws_dir.exists()

    ws_dir.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Workspace not found"):
        karyo.open(ws_dir)
    assert not any(ws_dir.iterdir())
    ws_dir.rmdir()

    data = b"workspace bytes"
    project = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, data, ws_dir)
    assert project.workspace_dir == str(ws_dir)
    del project
    assert (ws_dir / "state.sqlite").is_file()
    assert any((ws_dir / "objects").glob("*.zst"))

    reopened = karyo.open(ws_dir)
    assert reopened.workspace_dir == str(ws_dir)
    assert reopened.read_bytes(0x140001000, len(data)) == data


def test_from_raw_code_reopen_roundtrip(tmp_path: Path) -> None:
    """Verify projects created with `karyo.from_raw_code()` reopen cleanly via `karyo.open()`."""
    code = bytes([0x48, 0x8D, 0x41, 0x05, 0xC3])  # lea rax, [rcx+5]; ret
    ws_dir = tmp_path / "raw_reopen.karyo"

    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, ws_dir)
    with proj.experiment("lift_raw") as exp:
        ir = proj.func(0x140001000).lift()
        assert "add i64 %rcx, 5" in ir.text
        exp.commit("lifted raw code")
    del proj

    reopened = karyo.open(ws_dir)
    assert reopened.arch == "x86_64"
    assert reopened.image_base == 0x140000000
    assert reopened.entry_point == 0x140001000
    assert reopened.read_bytes(0x140001000, len(code)) == code
    loaded_ir = reopened.func(0x140001000).load_ir()
    assert loaded_ir is not None
    assert "add i64 %rcx, 5" in loaded_ir.text
    emu = reopened.emulate(0x140001000, regs={"rcx": 37})
    assert emu.halted_cleanly, emu.error
    assert emu.final_regs["rax"] == 42


