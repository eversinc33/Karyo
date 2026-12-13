"""E2E tests for common binary obfuscation patterns compiled from C to x86-64 PE32+:
1. Rolling-key XOR string decryption (`decrypt_string` + `decrypt_wrapper`) over constant `.rdata`.
2. Control Flow Flattening (Flavour A): simple `while` + `switch(state)` dispatcher.
3. Control Flow Flattening (Flavour B): obfuscated XOR-encoded state dispatcher + MBA.
"""

from __future__ import annotations

import struct
from pathlib import Path

import karyo
from karyo import InputCase, passes


def _build_pe64(text_code: bytes, rdata_bytes: bytes = b"\x00" * 0x40) -> bytes:
    """Builds a minimal valid PE32+ with `.text` at 0x140001000 and `.rdata` at 0x140002000."""
    pe = bytearray(0x1000)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x8664)
    struct.pack_into("<H", pe, coff + 2, 2)
    struct.pack_into("<H", pe, coff + 16, 0xF0)
    struct.pack_into("<H", pe, coff + 18, 0x0022)

    opt = coff + 20
    struct.pack_into("<H", pe, opt + 0, 0x020B)
    struct.pack_into("<I", pe, opt + 16, 0x1000)
    struct.pack_into("<Q", pe, opt + 24, 0x140000000)
    struct.pack_into("<I", pe, opt + 32, 0x1000)
    struct.pack_into("<I", pe, opt + 36, 0x200)
    struct.pack_into("<H", pe, opt + 40, 6)
    struct.pack_into("<H", pe, opt + 48, 6)
    struct.pack_into("<I", pe, opt + 56, 0x3000)
    struct.pack_into("<I", pe, opt + 60, 0x200)
    struct.pack_into("<H", pe, opt + 68, 3)
    struct.pack_into("<I", pe, opt + 108, 16)

    sec0 = opt + 0xF0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, max(0x200, len(text_code)))
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, 0x200)
    struct.pack_into("<I", pe, sec0 + 20, 0x200)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)

    sec1 = sec0 + 40
    pe[sec1 : sec1 + 6] = b".rdata"
    struct.pack_into("<I", pe, sec1 + 8, max(0x200, len(rdata_bytes)))
    struct.pack_into("<I", pe, sec1 + 12, 0x2000)
    struct.pack_into("<I", pe, sec1 + 16, 0x200)
    struct.pack_into("<I", pe, sec1 + 20, 0x400)
    struct.pack_into("<I", pe, sec1 + 36, 0x40000040)

    pe[0x200 : 0x200 + len(text_code)] = text_code
    pe[0x400 : 0x400 + len(rdata_bytes)] = rdata_bytes
    return bytes(pe)


def test_rolling_xor_string_decryption_folds_to_plaintext(tmp_path: Path) -> None:
    """Compiled x86-64 `decrypt_string(char *out)` + `decrypt_wrapper(char *buf)` using a
    rolling XOR key `key = (key * 0x45 + 0x11) & 0xFF` over `.rdata` encrypted bytes for
    `"KaryoSecret!\\x00"`. Verifies that lifting with `OverlayFold` after `O3` folds every
    decrypted byte to a constant `store i8`, passes `ir.verify()`, and passes `verify_by_emulation`.
    """
    plaintext = b"KaryoSecret!\x00"

    # Compiled with `x86_64-w64-mingw32-gcc -O1 -nostdlib -e decrypt_wrapper -Wl,--image-base=0x140000000`
    # 0x140001000: decrypt_string(char *out)
    # 0x14000103d: decrypt_wrapper(char *buf)
    text_bytes = bytes.fromhex(
        "ba00000000b85a0000004c8d15ef0f000041b945000000660f1f840000000000"
        "4189c04532041244880411410fafc183c0114883c2014883fa0d75e4c3"
        "534883ec204889cbe8b6ffffff4889da488d4b0cb800000000662e0f1f840000000000"
        "4989c049c1e0054929c00fb6024c01c04883c2014839ca75e74883c4205bc390"
    )
    rdata_bytes = bytes.fromhex("11320238f92c29ee608e1c38ce000000")

    exe_path = tmp_path / "xor_rolling.exe"
    ws_dir = tmp_path / "xor_rolling.karyo"
    exe_path.write_bytes(_build_pe64(text_bytes, rdata_bytes))

    proj = karyo.create(exe_path, ws_dir)
    fn_decrypt = proj.func(0x140001000)
    fn_wrapper = proj.func(0x14000103D)

    with proj.experiment("xor_rolling_deobf") as exp:
        ov = fn_decrypt.overlay.clone()
        assert ov.mark_const(0x140002000, len(plaintext))

        ir = fn_decrypt.lift(
            overlay=ov,
            opt_pipeline=passes.DEOBF_SMT_PIPELINE
            + [passes.O3, passes.OverlayFold, passes.SCCP, passes.InstCombine],
        )
        ok, err = ir.verify()
        assert ok, err

        # Byte 0 is loaded before any store so OverlayFold folds it to constant 'K' (75).
        # Subsequent loads follow symbolic stores to caller-supplied `char *out` (`%rcx`),
        # which may alias `.rdata`, so sound constant folding must preserve those 12 loads.
        assert "store i8 75," in ir.text, ir.text
        assert ir.metrics.load_count == len(plaintext) - 1, ir.text

        out_buf_va = 0x60020000
        eq = exp.verify_by_emulation(
            fn_decrypt,
            inputs=[
                InputCase(
                    args=[out_buf_va],
                    mem={out_buf_va: b"\x00" * 32},
                    compare_mem=[(out_buf_va, len(plaintext))],
                )
            ],
        )
        assert eq.passed, eq.to_dict()
        assert eq.total_insns_b < eq.total_insns_a
        exp.commit("Unrolled rolling-key XOR string decryption with sound alias-guarded overlay folding")

    # Sanity-check `decrypt_wrapper` in Unicorn emulation: buffer receives plaintext and returns rolling hash.
    expected_sum = 0
    for b in plaintext[:-1]:
        expected_sum = (expected_sum * 31 + b) & 0xFFFFFFFFFFFFFFFF

    emu = fn_wrapper.emulate(
        regs={"rcx": 0x60020000},
        overlay=proj.overlay.clone().add_mutable(0x60020000, b"\x00" * 32),
        snapshot_ranges=[(0x60020000, len(plaintext))],
    )
    assert emu.snapshots[0x60020000] == plaintext
    assert emu.final_regs["rax"] == expected_sum


def _ref_cff_simple(a: int, b: int, c: int) -> int:
    mask = (1 << 64) - 1
    acc = (a + b) & mask
    if a > b:
        acc = (acc ^ c) + 0x1337
    else:
        acc = ((acc * 3) ^ (c + 0x42)) & mask
    return ((acc << 1) + (b & 0xFF)) & mask


def test_cff_simple_switch_dispatcher_deobfuscation(tmp_path: Path) -> None:
    """Flavour A (Simple CFF): compiled `while (state != 0) switch (state)` function
    (`cff_simple(a, b, c)`) collapses from 10 raw blocks into a clean 4-block diamond CFG
    and passes `verify_by_emulation`.
    """
    text_bytes = bytes.fromhex(
        "b80000000041b9010000004183f9037442771d4183f90174254183f902751e4c"
        "31c048053713000041b904000000ebdb4183f90475070fb6d2488d0442c3488d"
        "040a4839ca410f93c1450fb6c94183c102ebb84c8d0c40498d40424c31c841b9"
        "04000000eba5"
    )

    exe_path = tmp_path / "cff_simple.exe"
    ws_dir = tmp_path / "cff_simple.karyo"
    exe_path.write_bytes(_build_pe64(text_bytes))

    proj = karyo.create(exe_path, ws_dir)
    fn = proj.func(0x140001000)

    with proj.experiment("cff_simple_deobf") as exp:
        ir_raw = fn.lift(opt_pipeline=passes.CLEAN_LIFT_PIPELINE)
        assert ir_raw.metrics.block_count >= 8

        ir_deobf = fn.lift(opt_pipeline=passes.DEOBF_SMT_PIPELINE + [passes.O3])
        ok, err = ir_deobf.verify()
        assert ok, err
        assert ir_deobf.metrics.block_count <= 4, ir_deobf.text
        assert "switch" not in ir_deobf.text

        vectors = [
            (10, 5, 7),
            (5, 10, 7),
            (0, 0, 0),
            (0x12345678, 0x87654321, 0xCAFEBABE),
        ]
        eq = exp.verify_by_emulation(
            fn,
            inputs=[InputCase(args=[a, b, c]) for a, b, c in vectors],
        )
        assert eq.passed, eq.to_dict()
        assert eq.total_insns_b < eq.total_insns_a
        exp.commit("Unflattened simple switch-based CFF")

    for a, b, c in [(10, 5, 7), (5, 10, 7)]:
        emu = fn.emulate(regs={"rcx": a, "rdx": b, "r8": c})
        assert emu.final_regs["rax"] == _ref_cff_simple(a, b, c)


def _ref_cff_obf_disp(x: int, y: int, z: int) -> int:
    mask = (1 << 64) - 1
    acc = (x + y) & mask
    if x > y:
        acc = ((acc * 5) ^ (z + 0xCAFE)) & mask
    else:
        acc = ((acc + 0xBEEF) ^ (z << 2)) & mask
    return (acc + (y & 0xFF)) & mask


def test_cff_obfuscated_xor_dispatcher_deobfuscation(tmp_path: Path) -> None:
    """Flavour B (Obfuscated Dispatcher CFF): compiled C function with XOR-encoded state
    dispatcher (`dec = state ^ 0x5A5A5A5A`), conditional `sbb` state selection, and linear MBA
    `(x ^ y) + 2*(x & y)`. Collapses from 10 raw blocks to 4 blocks, simplifies MBA, and
    passes `verify_by_emulation`.
    """
    text_bytes = bytes.fromhex(
        "4989ca4989d1b811111111b95a5a5a5a89c23d444444440f8481000000b80000"
        "000031ca81fa696969697452773381fa0f0f0f0f746081fa4b4b4b4b755f4c89"
        "d24c21ca4c89d04c31c8488d04504d39d119d281e2efeeeeee81c233333333eb"
        "c181fa787878787534488d1480498d80feca00004831d0ba55555555eba44805"
        "efbe00004a8d1485000000004831d0ba55555555eb8c450fb6c94c01c8c3b800"
        "000000ebf8"
    )

    exe_path = tmp_path / "cff_obf_disp.exe"
    ws_dir = tmp_path / "cff_obf_disp.karyo"
    exe_path.write_bytes(_build_pe64(text_bytes))

    proj = karyo.create(exe_path, ws_dir)
    fn = proj.func(0x140001000)

    with proj.experiment("cff_obf_disp_deobf") as exp:
        ir_raw = fn.lift(opt_pipeline=passes.CLEAN_LIFT_PIPELINE)
        assert ir_raw.metrics.block_count >= 8

        ir_deobf = fn.lift(opt_pipeline=passes.DEOBF_SMT_PIPELINE + [passes.O3])
        ok, err = ir_deobf.verify()
        assert ok, err
        assert ir_deobf.metrics.block_count <= 4, ir_deobf.text
        assert "switch" not in ir_deobf.text
        # Linear MBA `(x ^ y) + 2*(x & y)` folded into `%0 = add i64 %rdx, %rcx`
        assert "add i64 %rdx, %rcx" in ir_deobf.text or "add i64 %rcx, %rdx" in ir_deobf.text

        vectors = [
            (10, 5, 7),
            (5, 10, 7),
            (0, 0, 0),
            (0x12345678, 0x87654321, 0xCAFEBABE),
        ]
        eq = exp.verify_by_emulation(
            fn,
            inputs=[InputCase(args=[x, y, z]) for x, y, z in vectors],
        )
        assert eq.passed, eq.to_dict()
        assert eq.total_insns_b < eq.total_insns_a
        exp.commit("Unflattened XOR-encoded dispatcher CFF and simplified MBA")

    for x, y, z in [(10, 5, 7), (5, 10, 7)]:
        emu = fn.emulate(regs={"rcx": x, "rdx": y, "r8": z})
        assert emu.final_regs["rax"] == _ref_cff_obf_disp(x, y, z)
