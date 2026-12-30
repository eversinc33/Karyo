"""Self-contained E2E regression test for `examples/unmutate/unmutate.py`.

Synthesizes a minimal Win64 PE32+ containing a mutated RC5-32/15 encryption loop
(3 iterations x 5 rounds = 15 rounds with XOR-masked round keys, interleaved with
`rcr`/`rcl`, `bswap`, `btc`/`bts`/`btr`, `ror16`, `clc`/`stc`/`cmc`, dead comparisons,
and split jump chains). Runs `examples/unmutate/unmutate.py` end-to-end and verifies:
  1. All mutation junk (`bswap`, dead constants, `SF != OF` overflow intrinsics) is removed.
  2. The 3-iteration loop structure is preserved (`default<Oz>` does not unroll it flat).
  3. The patched `.karyo` binary matches both the original mutated PE (via Unicorn
     differential emulation) and an independent Python RC5-32/15 reference oracle.
"""

from __future__ import annotations

import re
import struct
import subprocess
import sys
from pathlib import Path

import karyo
from karyo import InputCase

REPO_ROOT = Path(__file__).resolve().parents[2]
UNMUTATE_SCRIPT = REPO_ROOT / "examples" / "unmutate" / "unmutate.py"

MASK_EVEN = 0x67A412AB
MASK_ODD = 0x69B508A6

# Mutated Win64 RC5-32/15 encryptor:
#   uint32_t rc5_encrypt_mutated(const uint32_t *masked_S, const uint32_t *in_blk, uint32_t *out_blk)
# Assembled from Intel-syntax x86-64 with `llvm-mc-19 -triple=x86_64-pc-windows-msvc` (386 bytes):
#   - 3-iteration loop (5 rounds per iteration = 15 rounds) over masked 32-word key schedule S[0..31]
#   - Interleaved dead `bswap`, `rcr`/`rcl`, `btc`/`bts`/`btr`, `ror16`, `clc`/`stc`/`cmc`,
#     dead constants (0x1843, 0x490C4B0A), and split basic blocks via unconditional jumps.
MUTATED_RC5_X64 = bytes.fromhex(
    "5356574154415541564157f8490fcf66d3df66410fbbc6f5448b094181f1ab12"
    "a46744030a448b51044181f2a608b56944035204488d5908bf03000000eb0290"
    "904589d366450fabcb4489d16641d3db490fce6641c1ce07f84531d14489d141"
    "d3c18b0335ab12a4674101c1eb0066450fb3cb4489c941d2d3f9664181fe4318"
    "4531ca4489c941d3c28b430435a608b5694101c24531d14489d141d3c18b4308"
    "35ab12a4674101c1eb004589ce410fce41c0de53410fbafb0b4531ca4489c941"
    "d3c28b430c35a608b5694101c24531d14489d141d3c18b431035ab12a4674101"
    "c14531ca4489c941d3c28b431435a608b5694101c2eb006641c1c3056641d3de"
    "f541f7c30a4b0c494531d14489d141d3c18b431835ab12a4674101c14531ca44"
    "89c941d3c28b431c35a608b5694101c24531d14489d141d3c18b432035ab12a4"
    "674101c14531ca4489c941d3c28b432435a608b5694101c24883c328ffcf0f85"
    "ddfeffff410fcb41c0d603f8458908458950044489c8415f415e415d415c5f5e"
    "5bc3"
)


def _rol32(val: int, shift: int) -> int:
    s = shift & 31
    v = val & 0xFFFFFFFF
    return ((v << s) | (v >> ((32 - s) & 31))) & 0xFFFFFFFF


def _rc5_32_15_ref(masked_subkeys: list[int], pt_a: int, pt_b: int) -> tuple[int, int]:
    """Reference RC5-32/15 64-bit block encryptor over XOR-masked subkeys."""
    s = [
        (masked_subkeys[i] ^ (MASK_EVEN if i % 2 == 0 else MASK_ODD)) & 0xFFFFFFFF
        for i in range(32)
    ]
    a = (pt_a + s[0]) & 0xFFFFFFFF
    b = (pt_b + s[1]) & 0xFFFFFFFF
    for r in range(1, 16):
        a = (_rol32(a ^ b, b) + s[2 * r]) & 0xFFFFFFFF
        b = (_rol32(b ^ a, a) + s[2 * r + 1]) & 0xFFFFFFFF
    return a, b


def _build_pe64(text_code: bytes) -> bytes:
    """Build a minimal valid PE32+ with `.text` at 0x140001000."""
    raw_size = max(0x200, (len(text_code) + 0x1FF) & ~0x1FF)
    virt_size = max(0x1000, (raw_size + 0xFFF) & ~0xFFF)
    pe = bytearray(0x200 + raw_size)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)

    nt = 0x80
    pe[nt : nt + 4] = b"PE\x00\x00"
    coff = nt + 4
    struct.pack_into("<H", pe, coff + 0, 0x8664)  # AMD64
    struct.pack_into("<H", pe, coff + 2, 1)       # NumberOfSections
    struct.pack_into("<H", pe, coff + 16, 0xF0)   # SizeOfOptionalHeader
    struct.pack_into("<H", pe, coff + 18, 0x0022) # EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    opt = coff + 20
    struct.pack_into("<H", pe, opt + 0, 0x020B)       # PE32+
    struct.pack_into("<I", pe, opt + 16, 0x1000)      # AddressOfEntryPoint
    struct.pack_into("<Q", pe, opt + 24, 0x140000000) # ImageBase
    struct.pack_into("<I", pe, opt + 32, 0x1000)      # SectionAlignment
    struct.pack_into("<I", pe, opt + 36, 0x200)       # FileAlignment
    struct.pack_into("<H", pe, opt + 40, 6)           # MajorOSVersion
    struct.pack_into("<H", pe, opt + 48, 6)           # MajorSubsystemVersion
    struct.pack_into("<I", pe, opt + 56, 0x1000 + virt_size)  # SizeOfImage
    struct.pack_into("<I", pe, opt + 60, 0x200)       # SizeOfHeaders
    struct.pack_into("<H", pe, opt + 68, 3)           # Windows CUI
    struct.pack_into("<I", pe, opt + 108, 16)         # NumberOfRvaAndSizes

    sec0 = opt + 0xF0
    pe[sec0 : sec0 + 5] = b".text"
    struct.pack_into("<I", pe, sec0 + 8, len(text_code))
    struct.pack_into("<I", pe, sec0 + 12, 0x1000)
    struct.pack_into("<I", pe, sec0 + 16, raw_size)
    struct.pack_into("<I", pe, sec0 + 20, 0x200)
    struct.pack_into("<I", pe, sec0 + 36, 0x60000020)

    pe[0x200 : 0x200 + len(text_code)] = text_code
    return bytes(pe)


def test_unmutate_example_rc5_loop_end_to_end(tmp_path: Path) -> None:
    """Runs `examples/unmutate/unmutate.py` on a synthetic mutated RC5-32/15 PE32+
    and verifies junk removal, loop preservation, PE patching, and bit-exact emulation.
    """
    orig_exe = tmp_path / "mutated_rc5.exe"
    patched_exe = tmp_path / "unmutated_rc5.exe"
    ir_dir = tmp_path / "ir"
    ws_dir = tmp_path / "unmut.karyo"
    orig_exe.write_bytes(_build_pe64(MUTATED_RC5_X64))

    res = subprocess.run(
        [
            sys.executable,
            str(UNMUTATE_SCRIPT),
            "--binary",
            str(orig_exe),
            "--func",
            "0x140001000",
            "--dump-ir",
            str(ir_dir),
            "--workspace",
            str(ws_dir),
            "--out",
            str(patched_exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"unmutate.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert patched_exe.exists()

    # 1. Inspect cleaned LLVM IR: junk eliminated, loop structure preserved.
    ll_path = ir_dir / "unmut_140001000.ll"
    assert ll_path.exists()
    ir_text = ll_path.read_text()

    assert "llvm.bswap" not in ir_text, "Dead bswap mutation junk survived in IR"
    assert "sadd.with.overflow" not in ir_text, "Signed overflow flag artifact survived in IR"
    assert "ssub.with.overflow" not in ir_text, "Signed overflow flag artifact survived in IR"
    assert str(0x1843) not in ir_text, "Dead comparison constant 0x1843 survived in IR"
    assert str(0x490C4B0A) not in ir_text, "Dead test constant 0x490C4B0A survived in IR"

    # Loop preservation & intact RC5 semantics: must retain a loop header with PHI nodes,
    # a conditional backedge, all 10 32-bit rotations (5 rounds x 2 half-rounds inside the
    # 3-iteration loop, NOT flatly unrolled to 30), and both XOR round-key mask constants.
    assert "phi " in ir_text, f"Expected loop PHI node in preserved loop:\n{ir_text}"
    assert "br i1 " in ir_text, f"Expected loop backedge branch in preserved loop:\n{ir_text}"
    fshl_calls = len(re.findall(r"call i32 @llvm\.fshl\.i32", ir_text))
    assert fshl_calls == 10, f"Expected 10 rotates (5 rounds in 3-iter loop), got {fshl_calls}"
    even_xors = len(re.findall(rf"xor i32 .*, {MASK_EVEN}\b", ir_text))
    odd_xors = len(re.findall(rf"xor i32 .*, {MASK_ODD}\b", ir_text))
    assert even_xors >= 5, f"Expected >=5 even-key XORs ({MASK_EVEN:#x}), got {even_xors}"
    assert odd_xors >= 5, f"Expected >=5 odd-key XORs ({MASK_ODD:#x}), got {odd_xors}"

    # Patched body must be significantly smaller than the 386-byte mutated original.
    m_size = re.search(r"size=(\d+)B", res.stdout)
    assert m_size is not None, res.stdout
    patched_size = int(m_size.group(1))
    assert patched_size < len(MUTATED_RC5_X64), (
        f"Expected unmutated body ({patched_size}B) < original ({len(MUTATED_RC5_X64)}B)"
    )

    # 2. Verify bit-exact semantic equivalence via Unicorn emulation against both the
    #    original mutated PE and the Python RC5-32/15 reference oracle.
    s_va = 0x60010000
    in_va = 0x60020000
    out_va = 0x60030000

    vectors = [
        ([(0x9E3779B9 * (i + 1) + 0xB7E15163) & 0xFFFFFFFF for i in range(32)], 0x01234567, 0x89ABCDEF),
        ([(0x13579BDF ^ (i * 0x01010101)) & 0xFFFFFFFF for i in range(32)], 0xDEADBEEF, 0xCAFEBABE),
        ([0x00000000] * 32, 0x00000000, 0x00000000),
    ]

    proj_orig = karyo.create(orig_exe, tmp_path / "verify_orig.karyo", discover_functions=False)
    proj_patched = karyo.create(patched_exe, tmp_path / "verify_patched.karyo", discover_functions=False)

    for masked_s, pt_a, pt_b in vectors:
        exp_a, exp_b = _rc5_32_15_ref(masked_s, pt_a, pt_b)
        expected_out = struct.pack("<II", exp_a, exp_b)
        s_bytes = struct.pack("<32I", *masked_s)
        in_bytes = struct.pack("<II", pt_a, pt_b)

        case = InputCase(
            args=[s_va, in_va, out_va],
            mem={s_va: s_bytes, in_va: in_bytes, out_va: b"\x00" * 8},
        )
        for label, proj in (("orig", proj_orig), ("patched", proj_patched)):
            res_emu = proj.emulate(
                0x140001000,
                input_case=case,
                snapshot_ranges=[(out_va, 8)],
                max_insns=5000,
            )
            assert res_emu.halted_cleanly, f"{label} emulation failed: {res_emu.stop_reason}"
            actual_out = res_emu.snapshots[out_va]
            assert actual_out == expected_out, (
                f"{label} ciphertext mismatch: got {actual_out.hex()}, expected {expected_out.hex()}"
            )
            assert (res_emu.final_regs["rax"] & 0xFFFFFFFF) == exp_a, (
                f"{label} return value mismatch: got {res_emu.final_regs['rax']:#x}, expected {exp_a:#x}"
            )


def test_project_summarize_function_and_fold_const_overlay_loops(tmp_path: Path) -> None:
    """Verify `Project.summarize_function` (`thiscall`/`fastcall`/`__chkstk`/`to_call_effect`)
    and `passes.FoldConstOverlayLoops` from Python.
    """
    # Code layout at 0x401000:
    # +0x00: thiscall (`mov eax, [ecx+4]; ret 4`)
    # +0x10: jmp +0x0B -> 0x401020 (fastcall thunk)
    # +0x20: fastcall (`lea eax, [ecx+edx]; ret 8`)
    # +0x30: MSVC x86-32 __chkstk probe
    buf = bytearray(b"\xcc" * 0x80)
    buf[0x00:0x06] = bytes([0x8B, 0x41, 0x04, 0xC2, 0x04, 0x00])
    buf[0x10:0x15] = bytes([0xE9, 0x0B, 0x00, 0x00, 0x00])
    buf[0x20:0x26] = bytes([0x8D, 0x04, 0x11, 0xC2, 0x08, 0x00])
    buf[0x30:0x5B] = bytes([
        0x51, 0x8D, 0x4C, 0x24, 0x04, 0x2B, 0xC8, 0x1B, 0xC0, 0xF7, 0xD0, 0x23, 0xC8,
        0x8B, 0xC4, 0x25, 0x00, 0xF0, 0xFF, 0xFF, 0x3B, 0xC8, 0x72, 0x0A, 0x8B, 0xC1,
        0x59, 0x94, 0x8B, 0x00, 0x89, 0x04, 0x24, 0xC3, 0x2D, 0x00, 0x10, 0x00, 0x00,
        0x85, 0x00, 0xEB, 0xE9,
    ])
    proj = karyo.from_raw_code("x86", 0x00400000, 0x00401000, bytes(buf), tmp_path / "sum.karyo")

    s_this = proj.summarize_function(0x00401000)
    assert s_this.analyzed and s_this.complete
    assert s_this.inferred_calling_conv == "thiscall"
    assert s_this.stdcall_pop_bytes == 4
    assert s_this.abi_input_regs == ["ECX"]
    eff = s_this.to_call_effect(volatile_clobber_policy="zero")
    assert eff is not None
    assert eff.calling_conv == "thiscall"
    assert eff.stdcall_pop_bytes == 4
    assert eff.arity == 2

    s_thunk = proj.summarize_function(0x00401010)
    assert s_thunk.thunk_target == 0x00401020
    assert s_thunk.inferred_calling_conv == "fastcall"
    assert s_thunk.stdcall_pop_bytes == 8

    s_chk = proj.summarize_function(0x00401030)
    assert s_chk.is_chkstk_probe
    assert s_chk.to_call_effect() is None

    # Non-ABI input reg (`mov eax, [eax]; ret`) must fail closed in `to_call_effect()`.
    proj_nonabi = karyo.from_raw_code("x86", 0x00400000, 0x00401000, bytes([0x8B, 0x00, 0xC3]), tmp_path / "na.karyo")
    s_na = proj_nonabi.summarize_function(0x00401000)
    assert s_na.non_abi_input_regs == ["EAX"]
    assert s_na.to_call_effect(allow_observed_pop=True) is None

    # Non-leaf Win64 callee with unknown stack args must NOT truncate arity to 4 (uses -1).
    # sub rsp, 0x28; call +5; add rsp, 0x28; ret; <callee: ret>
    w64_code = bytes([0x48, 0x83, 0xEC, 0x28, 0xE8, 0x05, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x28, 0xC3, 0xC3])
    proj64 = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, w64_code, tmp_path / "w64.karyo")
    s_w64 = proj64.summarize_function(0x140001000)
    assert s_w64.x64_max_stack_args is None
    eff64 = s_w64.to_call_effect()
    assert eff64 is not None and eff64.arity == -1

    # Verify `passes.FoldConstOverlayLoops` pass descriptor works end-to-end.
    ov = karyo.OverlayMap()
    ov.add_const(0x140002000, b"hello\x00")
    ir = karyo.module_from_ir(
        """
define i64 @len_hello() {
entry:
  br label %l
l:
  %i = phi i64 [ 0, %entry ], [ %ni, %l ]
  %a = add i64 %i, 5368717312
  %p = inttoptr i64 %a to ptr addrspace(1)
  %c = load i8, ptr addrspace(1) %p, align 1
  %z = icmp eq i8 %c, 0
  %ni = add i64 %i, 1
  br i1 %z, label %done, label %l
done:
  ret i64 %i
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    ir.run_passes([karyo.passes.FoldConstOverlayLoops(max_iters=32), karyo.passes.SimplifyCFG], overlay=ov)
    assert "ret i64 5" in ir.text
