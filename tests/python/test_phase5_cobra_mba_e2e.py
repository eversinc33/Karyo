"""Phase 5 E2E tests for Trail of Bits CoBRA MBA integration + Z3 & Emulation verification."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import karyo
from karyo import InputCase, passes
from karyo.cli import main as cli_main
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_cobra_standalone_expression_api_and_cli_tool_call(capsys) -> None:
    # 1. Direct Python API on Remus Stealer's 16-bit mixed-product MBA
    res = karyo.cobra_simplify(
        "((x | 23696) * (x & 23696)) + (((x & 23696) ^ 23696) * (x & 41839))",
        bitwidth=16,
        verify_z3=True,
    )
    assert res.simplified, res.to_dict()
    assert res.verified and res.z3_proven
    assert "23696" in res.output_expr
    assert "41839" not in res.output_expr

    # 2. CLI `karyo cobra-simplify --expr ...` JSON tool call
    rc = cli_main(
        [
            "cobra-simplify",
            "--expr",
            "((a^b)&c) | ((a&b)^c)",
            "--bitwidth",
            "32",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["simplified"] is True
    assert payload["verified"] is True
    assert payload["z3_proven"] is True
    assert payload["spot_checked"] is True
    assert set(payload["active_variables"]) == {"a", "b", "c"}


def test_cobra_expression_fail_closed_on_z3_timeout_and_spot_check_flag(capsys) -> None:
    # 1. Provable linear MBA: spot_checked, z3_proven, verified, simplified are all True
    provable = karyo.cobra_simplify("(x ^ y) + 2 * (x & y)", bitwidth=64, verify_z3=True)
    assert provable.simplified is True
    assert provable.spot_checked is True
    assert provable.z3_proven is True
    assert provable.verified is True
    assert provable.output_expr == "x + y"

    # 2. Explicit verify_z3=False: simplified + spot_checked, but NOT verified or z3_proven
    spot_only = karyo.cobra_simplify("(x ^ y) + 2 * (x & y)", bitwidth=64, verify_z3=False)
    assert spot_only.simplified is True
    assert spot_only.spot_checked is True
    assert spot_only.z3_proven is False
    assert spot_only.verified is False
    assert spot_only.output_expr == "x + y"

    # 3. Wide non-linear bvmul MBA that times out in Z3 -> MUST fail closed
    quad_mixed = (
        "-357*(x&~y)*(x&y)+102*(x&~y)*(x&~y)+374*(x&~y)*~(x^y)"
        "-306*(x&~y)*~(x|y)-17*(x&~y)*~(x|~y)-105*~(x|~y)*(x&y)+30*~(x|~y)*(x&~y)"
        "+110*~(x|~y)*~(x^y)-90*~(x|~y)*~(x|y)-5*~(x|~y)*~(x|~y)+34*(x&~y)*~x"
        "-85*(x&~y)*~y+10*~(x|~y)*~x-25*~(x|~y)*~y"
    )
    timed_out = karyo.cobra_simplify(quad_mixed, bitwidth=64, verify_z3=True, z3_timeout_ms=1)
    assert timed_out.spot_checked is True
    assert timed_out.z3_proven is False
    assert timed_out.verified is False
    assert timed_out.simplified is False

    # 4. CLI on the same timed-out expression must also fail closed with exit code 2
    rc = cli_main(["cobra-simplify", f"--expr={quad_mixed}", "--bitwidth", "64"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["spot_checked"] is True
    assert payload["z3_proven"] is False
    assert payload["verified"] is False
    assert payload["simplified"] is False


def test_remus_style_mixed_product_mba_wstring_decryptor_deobf_and_verify(
    tmp_path: Path, capsys
) -> None:
    """End-to-end test reproducing Remus Stealer's `0x140008EA0` mixed-product MBA wide-string
    decryption loop (`(uint16_t)(((i|0x5C90)*(i&0x5C90) + ((i&0x5C90)^0x5C90)*(i&0xA36F)) ^ enc[i-1])`),
    simplifying it via `passes.CoBRAMBA`, proving equivalence with Z3 & relocated-PE `verify_by_emulation`,
    and exercising `karyo cobra-simplify --workspace ... --va ...`.
    """
    plaintext = "\\BaseNamedObjects\\\x00"
    enc_words = []
    for idx, ch in enumerate(plaintext):
        i = idx + 1
        key = (23696 * i) & 0xFFFF
        enc_words.append(ord(ch) ^ key)
    enc_bytes = struct.pack(f"<{len(enc_words)}H", *enc_words)

    # Assemble `void decrypt_wstr(uint16_t* dst_rcx, const uint16_t* src_rdx, uint32_t len_r8d)`:
    #   r10d = 0
    # loop:
    #   cmp r10d, r8d; jae done
    #   ecx = r10d + 1
    #   eax = ecx & 0x5C90; r9d = (ecx | 0x5C90) * eax
    #   eax ^= 0x5C90; r11d = (ecx & 0xA36F) * eax; r9d += r11d
    #   eax = movzx word [rdx + r10*2]
    #   edx_tmp (esi): (r9d ^ eax) & ~(r9d & eax) -> store word [rcx + r10*2], ax
    #   inc r10d; jmp loop
    # done: mov rax, rcx; ret
    text = bytearray()
    text += b"\x56"                              # push rsi (callee-saved)
    text += b"\x45\x31\xD2"                      # xor r10d, r10d

    off_loop = len(text)
    text += b"\x45\x39\xC2"                      # cmp r10d, r8d
    p_jae = len(text) + 2; text += b"\x0F\x83\x00\x00\x00\x00"  # jae done

    text += b"\x41\x8D\x42\x01"                  # lea eax, [r10 + 1]
    text += b"\x41\x89\xC1"                      # mov r9d, eax
    text += b"\x25\x90\x5C\x00\x00"              # and eax, 0x5C90
    text += b"\x41\x89\xC3"                      # mov r11d, eax
    text += b"\x41\x81\xC9\x90\x5C\x00\x00"      # or r9d, 0x5C90
    text += b"\x45\x0F\xAF\xCB"                  # imul r9d, r11d
    text += b"\x41\x81,..."[:0]
    text += b"\x41\x81\xF3\x90\x5C\x00\x00"      # xor r11d, 0x5C90
    text += b"\x41\x8D\x72\x01"                  # lea esi, [r10 + 1]
    text += b"\x81\xE6\x6F\xA3\x00\x00"          # and esi, 0xA36F
    text += b"\x41\x0F\xAF\xF3"                  # imul esi, r11d
    text += b"\x41\x01\xF1"                      # add r9d, esi

    text += b"\x42\x0F\xB7\x04\x52"              # movzx eax, word ptr [rdx + r10*2]
    text += b"\x89\xC6"                          # mov esi, eax
    text += b"\x44\x31\xC8"                      # xor eax, r9d
    text += b"\x44\x21\xCE"                      # and esi, r9d
    text += b"\xF7\xD6"                          # not esi
    text += b"\x21\xF0"                          # and eax, esi
    text += b"\x66\x42\x89\x04\x51"              # mov word ptr [rcx + r10*2], ax

    text += b"\x41\xFF\xC2"                      # inc r10d
    rel_back = off_loop - (len(text) + 5)
    text += b"\xE9" + struct.pack("<i", rel_back)

    off_done = len(text)
    text += b"\x48\x89\xC8"                      # mov rax, rcx
    text += b"\x5E"                              # pop rsi
    text += b"\xC3"                              # ret

    struct.pack_into("<i", text, p_jae, off_done - (p_jae + 4))

    exe_path = tmp_path / "remus_mba.exe"
    ws_dir = tmp_path / "remus_mba.karyo"
    exe_path.write_bytes(build_pe64_three_sections(bytes(text), enc_bytes.ljust(0x100, b"\x00")))

    proj = karyo.create(exe_path, ws_dir)
    fn = proj.func(0x140001000)

    # 1. Verify `DEOBF_Z3_PIPELINE` (with `CoBRAMBA`) eliminates the mixed-product `0xA36F` (41839)
    with proj.experiment("cobra_deobf_loop") as exp:
        raw_ir = fn.lift(opt_pipeline=passes.CLEAN_LIFT_PIPELINE)
        assert "41839" in raw_ir.text

        deobf_ir = fn.lift(opt_pipeline=passes.DEOBF_Z3_PIPELINE)
        ok, err = deobf_ir.verify()
        assert ok, err
        assert "41839" not in deobf_ir.text, deobf_ir.text

        out_buf_va = 0x60020000
        eq = exp.verify_by_emulation(
            fn,
            inputs=[
                InputCase(
                    args=[out_buf_va, enc_bytes, len(enc_words)],
                    mem={out_buf_va: b"\x00" * 64},
                    compare_mem=[(out_buf_va, len(enc_bytes))],
                )
            ],
        )
        assert eq.passed, eq.to_dict()
        # Deobfuscated loop executes significantly fewer x86 instructions per character!
        assert eq.total_insns_b < eq.total_insns_a
        exp.commit("Simplified mixed-product MBA via CoBRA and verified output buffer")

    # Sanity-check actual decrypted string equals `"\\BaseNamedObjects\\\x00"`!
    emu = fn.emulate(
        regs={"rcx": 0x60020000, "rdx": 0x140002000, "r8": len(enc_words)},
        overlay=proj.overlay.clone().add_mutable(0x60020000, b"\x00" * 64),
        snapshot_ranges=[(0x60020000, len(enc_bytes))],
    )
    assert emu.snapshots[0x60020000].decode("utf-16le") == plaintext

    # 2. Test CLI `karyo cobra-simplify --workspace ... --va ...` on a fresh workspace
    ws_cli = tmp_path / "remus_cli.karyo"
    karyo.create(exe_path, ws_cli)
    capsys.readouterr()
    # Dynamic-length loop yields Z3 `unknown`, so default fail-closed gate rejects without `--allow-unknown`
    rc_closed = cli_main(["cobra-simplify", "--workspace", str(ws_cli), "--va", "0x140001000"])
    assert rc_closed == 2
    capsys.readouterr()
    rc = cli_main(["cobra-simplify", "--workspace", str(ws_cli), "--va", "0x140001000", "--allow-unknown"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["simplified_roots"] >= 1
    assert cli_out["after"]["insn_count"] < cli_out["before"]["insn_count"]
