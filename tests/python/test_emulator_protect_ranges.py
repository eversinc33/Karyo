"""Tests for VirtualProtect-style `protect_ranges` on `Project.emulate` and `Function.emulate`."""

from __future__ import annotations

from pathlib import Path
import struct

import karyo
import pytest


def _build_minimal_pe64(text_code: bytes, rdata_bytes: bytes = b"\x00" * 8) -> bytes:
    pe = bytearray(0x1000)

    def w16(off: int, val: int) -> None:
        struct.pack_into("<H", pe, off, val)

    def w32(off: int, val: int) -> None:
        struct.pack_into("<I", pe, off, val)

    def w64(off: int, val: int) -> None:
        struct.pack_into("<Q", pe, off, val)

    pe[0:2] = b"MZ"
    w32(0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    w16(coff + 0, 0x8664)
    w16(coff + 2, 2)
    w16(coff + 16, 0xF0)
    w16(coff + 18, 0x0022)

    opt = coff + 20
    w16(opt + 0, 0x020B)
    w32(opt + 16, 0x1000)
    w64(opt + 24, 0x140000000)
    w32(opt + 32, 0x1000)
    w32(opt + 36, 0x200)
    w16(opt + 40, 6)
    w16(opt + 48, 6)
    w32(opt + 56, 0x3000)
    w32(opt + 60, 0x200)
    w16(opt + 68, 3)
    w32(opt + 108, 16)

    sec0 = opt + 0xF0
    pe[sec0 : sec0 + 5] = b".text"
    w32(sec0 + 8, len(text_code))
    w32(sec0 + 12, 0x1000)
    w32(sec0 + 16, 0x200)
    w32(sec0 + 20, 0x200)
    w32(sec0 + 36, 0x60000020)

    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    w32(sec1 + 8, len(rdata_bytes))
    w32(sec1 + 12, 0x2000)
    w32(sec1 + 16, 0x200)
    w32(sec1 + 20, 0x400)
    w32(sec1 + 36, 0x40000040)

    pe[0x200 : 0x200 + len(text_code)] = text_code
    pe[0x400 : 0x400 + len(rdata_bytes)] = rdata_bytes
    return bytes(pe)


def test_protect_ranges_self_modifying_text_project_and_function(tmp_path: Path) -> None:
    # mov byte ptr [rip + 3], 0x42; jmp short $+2; mov eax, 0; ret
    code = bytes(
        [
            0xC6,
            0x05,
            0x03,
            0x00,
            0x00,
            0x00,
            0x42,
            0xEB,
            0x00,
            0xB8,
            0x00,
            0x00,
            0x00,
            0x00,
            0xC3,
        ]
    )
    pe_path = tmp_path / "smc.exe"
    pe_path.write_bytes(_build_minimal_pe64(code))
    proj = karyo.create(pe_path, tmp_path / "ws")
    text_va = 0x140001000

    res_default = proj.emulate(text_va)
    assert not res_default.halted_cleanly
    assert "UC_ERR_WRITE_PROT" in res_default.error

    res_proj = proj.emulate(
        text_va,
        protect_ranges=[(text_va, len(code), "rwx")],
        snapshot_ranges=[(text_va, len(code))],
    )
    assert res_proj.halted_cleanly, res_proj.error
    assert res_proj.final_regs["rax"] == 0x42
    assert res_proj.snapshots[text_va][10] == 0x42

    fn = proj.func(text_va)
    res_fn = fn.emulate(
        protect_ranges=[(text_va, len(code), "RWX")],
        snapshot_ranges=[(text_va, len(code))],
    )
    assert res_fn.halted_cleanly, res_fn.error
    assert res_fn.final_regs["rax"] == 0x42
    assert res_fn.snapshots[text_va][10] == 0x42


def test_protect_ranges_guard_page_and_last_writer_wins(tmp_path: Path) -> None:
    # mov eax, dword ptr [rip + 0xFFA] (reads 0x140002000); ret
    code = bytes([0x8B, 0x05, 0xFA, 0x0F, 0x00, 0x00, 0xC3])
    rdata = struct.pack("<II", 0x12345678, 0)
    pe_path = tmp_path / "guard.exe"
    pe_path.write_bytes(_build_minimal_pe64(code, rdata))
    proj = karyo.create(pe_path, tmp_path / "ws")
    text_va = 0x140001000
    rdata_va = 0x140002000

    res_ok = proj.emulate(text_va)
    assert res_ok.halted_cleanly, res_ok.error
    assert res_ok.final_regs["rax"] == 0x12345678

    for none_perm in ("---", ""):
        res_guard = proj.emulate(text_va, protect_ranges=[(rdata_va, 0x1000, none_perm)])
        assert not res_guard.halted_cleanly
        assert "UC_ERR_READ_PROT" in res_guard.error

    # Last-writer-wins: guard then restore r--.
    res_restored = proj.emulate(
        text_va,
        protect_ranges=[(rdata_va, 0x1000, "---"), (rdata_va, 0x1000, "r--")],
    )
    assert res_restored.halted_cleanly, res_restored.error
    assert res_restored.final_regs["rax"] == 0x12345678


def test_protect_ranges_validation_errors(tmp_path: Path) -> None:
    code = bytes([0x31, 0xC0, 0xC3])  # xor eax, eax; ret
    pe_path = tmp_path / "val.exe"
    pe_path.write_bytes(_build_minimal_pe64(code))
    proj = karyo.create(pe_path, tmp_path / "ws")
    text_va = 0x140001000

    for bad_perm in ("rwz", "rr", "rR", "xwx", "rwx ", "r\x00x"):
        with pytest.raises(ValueError):
            proj.emulate(text_va, protect_ranges=[(text_va, 0x1000, bad_perm)])

    with pytest.raises(TypeError):
        proj.emulate(text_va, protect_ranges=[(text_va, -1, "rwx")])
    with pytest.raises(TypeError):
        proj.emulate(text_va, protect_ranges=[(text_va, False, "rwx")])
    with pytest.raises(TypeError):
        proj.emulate(text_va, protect_ranges=[(text_va, True, "rwx")])
    with pytest.raises(TypeError):
        proj.emulate(text_va, protect_ranges=[(True, 0x1000, "rwx")])
    with pytest.raises(TypeError):
        proj.emulate(text_va, protect_ranges="rwx")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        proj.emulate(text_va, protect_ranges=[(text_va, 0x1000)])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        proj.emulate(text_va, protect_ranges=[(text_va, 0x1000, 7)])  # type: ignore[list-item]

    res_unmapped = proj.emulate(text_va, protect_ranges=[(0x199999000, 0x1000, "rwx")])
    assert not res_unmapped.halted_cleanly
    assert "unmapped" in res_unmapped.error
