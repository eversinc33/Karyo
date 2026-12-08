"""End-to-end tests for Karyo OOP Python API, experiments, LLVM lifting, COFF emission, and CLI."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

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


def test_python_cli_json(tmp_path: Path) -> None:
    code = bytes([0x48, 0x8D, 0x41, 0x01, 0xC3])  # lea rax, [rcx+1]; ret
    pe_path = tmp_path / "tiny.exe"
    pe_path.write_bytes(build_synthetic_pe64(code, b"\x00" * 16))
    ws_dir = tmp_path / "tiny.karyo"

    res = subprocess.run(
        [sys.executable, "-m", "karyo", "init", str(pe_path), str(ws_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(res.stdout)
    assert info["arch"] == "x86_64"
    assert info["functions"] == 1

    res_triage = subprocess.run(
        [sys.executable, "-m", "karyo", "triage", str(ws_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    rows = json.loads(res_triage.stdout)
    assert len(rows) == 1
    assert rows[0]["va"] == "0x140001000"


def test_cpp_and_python_cli_schema_parity(tmp_path: Path) -> None:
    """Verify karyo-cli (C++) and python -m karyo emit identical JSON keys across commands."""
    cli_bin = Path(__file__).resolve().parents[2] / "build" / "karyo-cli"
    assert cli_bin.exists(), f"Missing {cli_bin}"

    code = bytes([0x48, 0x8D, 0x41, 0x01, 0xC3])  # lea rax, [rcx+1]; ret
    pe_path = tmp_path / "parity.exe"
    pe_path.write_bytes(build_synthetic_pe64(code, b"\x00" * 16))
    ws_py = tmp_path / "py.karyo"
    ws_cpp = tmp_path / "cpp.karyo"

    py_init = json.loads(
        subprocess.run(
            [sys.executable, "-m", "karyo", "init", str(pe_path), str(ws_py)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    cpp_init = json.loads(
        subprocess.run(
            [str(cli_bin), "init", str(pe_path), str(ws_cpp)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert set(py_init.keys()) == set(cpp_init.keys())

    py_triage = json.loads(
        subprocess.run(
            [sys.executable, "-m", "karyo", "triage", str(ws_py), "--limit", "5"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    cpp_triage = json.loads(
        subprocess.run(
            [str(cli_bin), "triage", str(ws_cpp), "--limit", "5"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert set(py_triage[0].keys()) == set(cpp_triage[0].keys())

    py_cfg = json.loads(
        subprocess.run(
            [sys.executable, "-m", "karyo", "cfg", str(ws_py), "0x140001000"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    cpp_cfg = json.loads(
        subprocess.run(
            [str(cli_bin), "cfg", str(ws_cpp), "0x140001000"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert set(py_cfg.keys()) == set(cpp_cfg.keys())
    assert set(py_cfg["blocks"][0].keys()) == set(cpp_cfg["blocks"][0].keys())

    py_comp = json.loads(
        subprocess.run(
            [sys.executable, "-m", "karyo", "compile", str(ws_py), "0x140001000", str(tmp_path / "py.obj")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    cpp_comp = json.loads(
        subprocess.run(
            [str(cli_bin), "compile", str(ws_cpp), "0x140001000", str(tmp_path / "cpp.obj")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert set(py_comp.keys()) == set(cpp_comp.keys())

    py_patch = json.loads(
        subprocess.run(
            [sys.executable, "-m", "karyo", "patch", str(ws_py), str(tmp_path / "py.exe"), "0x140001000"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    cpp_patch = json.loads(
        subprocess.run(
            [str(cli_bin), "patch", str(ws_cpp), str(tmp_path / "cpp.exe"), "0x140001000"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert set(py_patch.keys()) == set(cpp_patch.keys())
    assert set(py_patch["functions"][0].keys()) == set(cpp_patch["functions"][0].keys())


def test_native_llvm_newpm_nested_pipeline(tmp_path: Path) -> None:
    """Karyo PassInfoMixin passes compose inside explicit LLVM NewPM module/function syntax."""
    code = bytes([0x48, 0x8D, 0x41, 0x05, 0xC3])  # lea rax, [rcx+5]; ret
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "newpm_ws")
    fn = proj.func(0x140001000)
    ir = fn.lift(opt_pipeline="module(stack_promote,function(mem2reg,instcombine<max-iterations=4>,dce),mba_simplify)")
    ok, err = ir.verify()
    assert ok, err
    assert "add i64 %rcx, 5" in ir.text


def test_native_cli_patch_raw_shim(tmp_path: Path) -> None:
    """Verify native karyo-cli `patch --raw-shim` wraps raw-state IR with GPR-preserving ABI shim."""
    cli_bin = Path(__file__).resolve().parents[2] / "build" / "karyo-cli"
    assert cli_bin.exists(), f"Missing {cli_bin}"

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

    # Without --raw-shim, Project::patch_binary fails closed on raw_state_abi IR.
    proc_no_shim = subprocess.run(
        [str(cli_bin), "patch", str(ws_path), str(tmp_path / "no_shim.exe"), "0x140001000"],
        capture_output=True,
        text=True,
    )
    assert proc_no_shim.returncode != 0

    proc = subprocess.run(
        [str(cli_bin), "patch", str(ws_path), str(out_exe), "--raw-shim", "0x140001000"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert len(payload["functions"]) == 1
    assert out_exe.exists()

    patched_proj = karyo.create(out_exe, tmp_path / "patched_ws", discover_functions=False)
    emu = patched_proj.emulate(0x140001000, regs={"rcx": 37, "rbx": 0x1122334455667788})
    assert emu.halted_cleanly, emu.error
    assert emu.final_regs["rax"] == 42
    assert emu.final_regs["rbx"] == 0x1122334455667788


