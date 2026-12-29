"""Regression tests for TwoVal propagation, bit-scan normalization, split stack arrays,
moved .pdata directories, and __security_check_cookie auto-detection."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import karyo
from karyo import CallBoundarySpec, ConcolicConfig, InputCase
from test_concolic_soundness_and_effects import _build_pe64_with_load_config_cookie
from test_phase2_patching_e2e import build_pe64
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_twoval_propagates_across_spilled_copies_and_nand(tmp_path: Path) -> None:
    """Two-valued tags survive binary ops on distinct spilled/reloaded copies (e.g. NAND)."""
    # Target table in .rdata at 0x140002000: [0x140001060, 0x140001068]
    target0 = 0x140001060
    target1 = 0x140001068
    rdata = struct.pack("<QQ", target0, target1)

    text = bytearray()
    text += bytes([0x48, 0x83, 0xEC, 0x28])              # sub rsp, 0x28
    # cmp ecx, edx; sete al; movzx eax, al; shl eax, 31; or eax, 0x7fffffff
    # -> eax is TwoVal {0x7fffffff, 0xffffffff}
    text += bytes([0x39, 0xD1])                          # cmp ecx, edx
    text += bytes([0x0F, 0x94, 0xC0])                    # sete al
    text += bytes([0x0F, 0xB6, 0xC0])                    # movzx eax, al
    text += bytes([0xC1, 0xE0, 0x1F])                    # shl eax, 31
    text += bytes([0x0D, 0xFF, 0xFF, 0xFF, 0x7F])        # or eax, 0x7fffffff
    # Spill to two distinct stack slots and reload into eax and edx (distinct IR values!)
    text += bytes([0x89, 0x44, 0x24, 0x08])              # mov [rsp+8], eax
    text += bytes([0x89, 0x44, 0x24, 0x0C])              # mov [rsp+12], eax
    text += bytes([0x8B, 0x44, 0x24, 0x08])              # mov eax, [rsp+8]
    text += bytes([0x8B, 0x54, 0x24, 0x0C])              # mov edx, [rsp+12]
    # NAND(eax, edx): and eax, edx; not eax -> TwoVal {0x00000000, 0x80000000}
    text += bytes([0x21, 0xD0])                          # and eax, edx
    text += bytes([0xF7, 0xD0])                          # not eax
    # shr eax, 28 -> TwoVal {0, 8} (32-bit write zero-extends rax)
    text += bytes([0xC1, 0xE8, 0x1C])                    # shr eax, 28
    # Load target from [0x140002000 + rax] and jump to it
    text += bytes([0x48, 0xB9]) + struct.pack("<Q", 0x140002000)  # mov rcx, 0x140002000
    text += bytes([0x48, 0x8B, 0x04, 0x01])              # mov rax, [rcx + rax]
    text += bytes([0x48, 0x83, 0xC4, 0x28])              # add rsp, 0x28
    text += bytes([0xFF, 0xE0])                          # jmp rax

    assert len(text) <= 0x60
    text += b"\xCC" * (0x60 - len(text))
    # 0x140001060: return 111
    text += bytes([0xB8, 111, 0, 0, 0, 0xC3, 0xCC, 0xCC])
    # 0x140001068: return 222
    text += bytes([0xB8, 222, 0, 0, 0, 0xC3])

    pe_path = tmp_path / "twoval_nand.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), rdata, b"\x00" * 64))
    proj = karyo.create(pe_path, tmp_path / "ws")
    fn = proj.func(proj.entry_point)
    with proj.experiment("twoval_nand") as exp:
        rep = fn.explore_concolic(fork_policy=karyo.ForkPolicy(on=("two_val_load",)))
        assert len(rep.unresolved_sites) == 0, f"Unexpected unresolved sites: {rep.unresolved_sites}"
        assert rep.vm_exits == 2
        assert "karyo.jump_indirect" not in rep.ir.text

        inputs = [
            InputCase(args=[5, 5, 0, 0]),
            InputCase(args=[5, 6, 0, 0]),
            InputCase(args=[0, 0, 0, 0]),
            InputCase(args=[42, 99, 0, 0]),
        ]
        eq = exp.verify_by_emulation(fn, inputs=inputs)
        assert eq.passed, f"Differential mismatch: {eq.reason}"


def test_symbolic_bsf_bsr_tzcnt_lower_branchless_and_match_unicorn(tmp_path: Path) -> None:
    """Symbolic bsf/bsr/tzcnt lower without hitting symbolic_intra_loop and match Unicorn."""
    cases = [
        ("bsf64", bytes.fromhex("480fbcc1c3"), [1, 2, 8, 0x1000, 1 << 63, 0x123400]),
        ("bsr64", bytes.fromhex("480fbdc1c3"), [1, 2, 8, 0x1000, 1 << 63, 0x123400]),
        # Unicorn's default CPU lacks BMI1 and executes F3 0F BC as `rep bsf` on zero;
        # test non-zero inputs differentially against Unicorn and check zero-input = bitwidth below.
        ("tzcnt64", bytes.fromhex("f3480fbcc1c3"), [1, 2, 8, 0x1000, 1 << 63, 0x123400]),
        ("bsf32", bytes.fromhex("0fbcc1c3"), [1, 4, 0x80000000, 0x100020]),
        ("bsr32", bytes.fromhex("0fbdc1c3"), [1, 4, 0x80000000, 0x100020]),
        ("tzcnt32", bytes.fromhex("f30fbcc1c3"), [1, 4, 0x80000000, 0x100020]),
        ("bsf64_zf", bytes.fromhex("480fbcc10f94c00fb6c0c3"), [0, 1, 0x80]),
    ]
    for name, code, vals in cases:
        sub = tmp_path / name
        sub.mkdir()
        pe_path = sub / f"{name}.exe"
        pe_path.write_bytes(build_pe64(code))
        proj = karyo.create(pe_path, sub / "ws")
        fn = proj.func(proj.entry_point)
        with proj.experiment(name) as exp:
            rep = fn.explore_concolic()
            assert len(rep.unresolved_sites) == 0, f"{name}: {rep.unresolved_sites}"
            assert rep.vm_exits == 1, f"{name}: exits={rep.vm_exits}"
            assert "karyo.intrinsic.unexplored" not in rep.ir.text, f"{name}:\n{rep.ir.text}"

            inputs = [InputCase(args=[x, 0, 0, 0]) for x in vals]
            eq = exp.verify_by_emulation(fn, inputs=inputs)
            assert eq.passed, f"{name} differential mismatch: {eq.reason}"

            if name in ("tzcnt64", "tzcnt32"):
                expected_zero = 64 if name == "tzcnt64" else 32
                zero_eq = exp.verify_by_emulation(fn, inputs=[InputCase(args=[0, 0, 0, 0])])
                assert zero_eq.results[0].actual_ret == expected_zero


def test_stack_array_split_across_block_boundary_preserves_stores(tmp_path: Path) -> None:
    """Indexed stack load in a later block preserves concrete stack stores and matches Unicorn."""
    code = bytes([
        0x48, 0x83, 0xEC, 0x28,              # sub rsp, 0x28
        0x89, 0x54, 0x24, 0x08,              # mov [rsp+8], edx   (t[0] = a)
        0x44, 0x89, 0x44, 0x24, 0x0C,        # mov [rsp+12], r8d  (t[1] = b)
        0xC7, 0x44, 0x24, 0x10, 7, 0, 0, 0,  # mov dword [rsp+16], 7
        0xC7, 0x44, 0x24, 0x14, 9, 0, 0, 0,  # mov dword [rsp+20], 9
        0x83, 0xE1, 0x03,                    # and ecx, 3
        0xEB, 0x01, 0x90,                    # jmp +1; nop (block boundary)
        0x8B, 0x44, 0x8C, 0x08,              # mov eax, [rsp + rcx*4 + 8]
        0x48, 0x83, 0xC4, 0x28,              # add rsp, 0x28
        0xC3,                                # ret
    ])
    pe_path = tmp_path / "stack_split.exe"
    pe_path.write_bytes(build_pe64(code))
    proj = karyo.create(pe_path, tmp_path / "ws")
    fn = proj.func(proj.entry_point)
    with proj.experiment("stack_split") as exp:
        rep = fn.explore_concolic()
        assert len(rep.unresolved_sites) == 0, f"Unexpected unresolved sites: {rep.unresolved_sites}"
        assert "addrspace(1)" not in rep.ir.text, f"Unpromoted stack access:\n{rep.ir.text}"

        inputs = [InputCase(args=[i, 101, 202, 0]) for i in (0, 1, 2, 3, 4, 7)]
        eq = exp.verify_by_emulation(fn, inputs=inputs)
        assert eq.passed, f"Differential mismatch: {eq.reason}"


def test_pdata_prefers_moved_exception_directory_over_corrupt_pdata_section(tmp_path: Path) -> None:
    """When EXCEPTION_TABLE points outside a corrupt .pdata section, parse the directory."""
    # Put a valid RUNTIME_FUNCTION table in .rdata (RVA 0x2000), and garbage in the 3rd section
    # renamed to `.pdata` (RVA 0x3000), then point EXCEPTION_TABLE at RVA 0x2000.
    valid_table = struct.pack("<III", 0x1000, 0x1020, 0x2080) + struct.pack("<III", 0, 0, 0)
    rdata = valid_table + b"\x00" * (0x200 - len(valid_table))
    garbage_pdata = struct.pack("<III", 0x66C39C18, 0x30DD27A4, 0xAF4E7F47) + b"\x00" * 52
    pe = bytearray(build_pe64_three_sections(b"\x90" * 0x20 + b"\xC3", rdata, garbage_pdata))

    pe_off = struct.unpack_from("<I", pe, 0x3C)[0]
    dd_off = pe_off + 24 + 112  # OptionalHeader64 DataDirectory[0]
    struct.pack_into("<II", pe, dd_off + 3 * 8, 0x2000, 24)  # EXCEPTION_TABLE -> .rdata

    # Rename the 3rd section (`.data`) to `.pdata`
    num_secs = struct.unpack_from("<H", pe, pe_off + 6)[0]
    opt_sz = struct.unpack_from("<H", pe, pe_off + 20)[0]
    sec_off = pe_off + 24 + opt_sz
    renamed = False
    for i in range(num_secs):
        so = sec_off + i * 40
        if bytes(pe[so : so + 8]).rstrip(b"\x00") == b".data":
            pe[so : so + 8] = b".pdata\x00\x00"
            renamed = True
            break
    assert renamed

    pe_path = tmp_path / "moved_pdata.exe"
    pe_path.write_bytes(bytes(pe))
    proj = karyo.create(pe_path, tmp_path / "ws")

    assert len(proj.pdata_entries) == 1
    assert proj.pdata_entries[0].start_va == proj.image_base + 0x1000
    assert proj.pdata_entries[0].end_va == proj.image_base + 0x1020


def test_security_check_cookie_auto_detected_preserves_rax(tmp_path: Path) -> None:
    """MSVC __security_check_cookie is auto-detected from security_cookie_va and preserves RAX."""
    text = bytearray()
    text += bytes([0x48, 0x83, 0xEC, 0x28])        # sub rsp, 0x28
    text += bytes([0x48, 0x8D, 0x04, 0x11])        # lea rax, [rcx + rdx]
    text += bytes([0xB9, 0x78, 0x56, 0x34, 0x12])  # mov ecx, 0x12345678
    call_pos = len(text)
    rel32 = 0x100 - (call_pos + 5)
    text += bytes([0xE8]) + struct.pack("<i", rel32)  # call 0x140001100
    text += bytes([0x48, 0x83, 0xC4, 0x28])        # add rsp, 0x28
    text += bytes([0xC3])                          # ret

    text += b"\xCC" * (0x100 - len(text))
    # 0x140001100 (__security_check_cookie):
    #   cmp rcx, [rip + disp32]  -> 0x140003000 (security_cookie_va)
    #   jne +1
    #   ret
    #   int 29h
    cookie_va = 0x140003000
    disp = cookie_va - (0x140001100 + 7)
    text += bytes([0x48, 0x3B, 0x0D]) + struct.pack("<i", disp)
    text += bytes([0x75, 0x01])
    text += bytes([0xC3])
    text += bytes([0xCD, 0x29])

    pe_path = tmp_path / "sec_cookie_check.exe"
    pe_path.write_bytes(_build_pe64_with_load_config_cookie(bytes(text)))
    proj = karyo.create(pe_path, tmp_path / "ws")
    assert proj.security_cookie_va == cookie_va

    fn = proj.func(proj.entry_point)
    cb = CallBoundarySpec(
        entry_end_va=0x140001040,
        external_ranges=[(0x140001100, 0x140001120)],
        auto_noop_security_cookie=True,
    )
    cfg = ConcolicConfig(call_boundary=cb)
    rep = fn.explore_concolic(cfg)

    assert len(rep.unresolved_sites) == 0, f"Unexpected unresolved sites: {rep.unresolved_sites}"
    assert "__karyo_va_140001100" not in rep.ir.text, f"Cookie check was not treated as RAX-preserving:\n{rep.ir.text}"
    assert "fastfail" not in rep.ir.text, f"Cookie check was inlined instead of auto-nooped:\n{rep.ir.text}"
    assert "add i64" in rep.ir.text, f"Expected rax = rcx + rdx to survive:\n{rep.ir.text}"

    # Default (`auto_noop_security_cookie=False`) keeps it as an external call.
    cb_no_auto = CallBoundarySpec(
        entry_end_va=0x140001040,
        external_ranges=[(0x140001100, 0x140001120)],
    )
    cfg_no_auto = ConcolicConfig(call_boundary=cb_no_auto)
    rep_no_auto = fn.explore_concolic(cfg_no_auto)
    assert "__karyo_va_140001100" in rep_no_auto.ir.text, (
        f"auto_noop_security_cookie=False should not swallow cookie call:\n{rep_no_auto.ir.text}"
    )

    # Even with a generic custom_call_fn (e.g. .pdata-based classifier), auto_noop_security_cookie=True
    # recognizes __security_check_cookie as NoopHelper while default False delegates to custom_call_fn.
    def on_call(_st: karyo.ConcolicStateProxy, va: int):
        return (f"sub_{va:x}", 4) if va == 0x140001100 else None

    cb_custom = CallBoundarySpec(
        entry_end_va=0x140001040,
        auto_noop_security_cookie=True,
        custom_call_fn=on_call,
    )
    rep_custom_auto = fn.explore_concolic(ConcolicConfig(call_boundary=cb_custom))
    assert "sub_140001100" not in rep_custom_auto.ir.text and "add i64" in rep_custom_auto.ir.text
    cb_custom_off = CallBoundarySpec(
        entry_end_va=0x140001040,
        custom_call_fn=on_call,
    )
    rep_custom_off = fn.explore_concolic(ConcolicConfig(call_boundary=cb_custom_off))
    assert "sub_140001100" in rep_custom_off.ir.text


def test_keep_site_bundles_and_strip_site_bundles_pass(tmp_path: Path) -> None:
    """ConcolicPostOptSpec.keep_site_bundles retains site operand bundles until strip_site_bundles runs."""
    # sub rsp, 0x20; mov r12, rsp; xor r12, rdx; jmp rcx  (open indirect jump with symbolic GPR bundle)
    code = bytes([
        0x48, 0x83, 0xEC, 0x20,  # sub rsp, 0x20
        0x49, 0x89, 0xE4,        # mov r12, rsp
        0x49, 0x31, 0xD4,        # xor r12, rdx
        0xFF, 0xE1,              # jmp rcx
    ])
    pe_path = tmp_path / "site_bundles.exe"
    pe_path.write_bytes(build_pe64(code))
    proj = karyo.create(pe_path, tmp_path / "ws")
    fn = proj.func(proj.entry_point)

    cfg_keep = ConcolicConfig(
        indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
        post_opt=karyo.ConcolicPostOptSpec(level="full", keep_site_bundles=True),
    )
    rep_keep = fn.explore_concolic(cfg_keep)
    assert '"karyo.regs"' in rep_keep.ir.text or '"karyo.rsp"' in rep_keep.ir.text, rep_keep.ir.text
    assert rep_keep.ir.strip_site_bundles() >= 1
    assert '"karyo.regs"' not in rep_keep.ir.text and '"karyo.rsp"' not in rep_keep.ir.text

    # PassSpec("strip_site_bundles") also strips retained bundles via run_passes().
    rep_pass = fn.explore_concolic(cfg_keep)
    assert '"karyo.regs"' in rep_pass.ir.text or '"karyo.rsp"' in rep_pass.ir.text
    rep_pass.ir.run_passes([karyo.passes.StripSiteBundles])
    assert '"karyo.regs"' not in rep_pass.ir.text and '"karyo.rsp"' not in rep_pass.ir.text

    # Default (keep_site_bundles=False) strips bundles automatically.
    cfg_default = ConcolicConfig(
        indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
        post_opt=karyo.ConcolicPostOptSpec(level="full"),
    )
    rep_default = fn.explore_concolic(cfg_default)
    assert '"karyo.regs"' not in rep_default.ir.text and '"karyo.rsp"' not in rep_default.ir.text


def test_custom_key_fn_receives_from_va(tmp_path: Path) -> None:
    """ConcolicStateProxy.from_va exposes the predecessor block VA inside custom_key_fn."""
    # 0x140001000: test ecx, ecx (85 C9); jz 0x140001010 (74 0C)
    # 0x140001004: mov eax, 1 (B8 01 00 00 00); jmp 0x140001020 (EB 15)
    # 0x140001010: mov eax, 2 (B8 02 00 00 00); jmp 0x140001020 (EB 09)
    # 0x140001020: ret (C3)
    text = bytearray(b"\xCC" * 0x30)
    text[0x00:0x04] = bytes([0x85, 0xC9, 0x74, 0x0C])
    text[0x04:0x0B] = bytes([0xB8, 0x01, 0x00, 0x00, 0x00, 0xEB, 0x15])
    text[0x10:0x17] = bytes([0xB8, 0x02, 0x00, 0x00, 0x00, 0xEB, 0x09])
    text[0x20:0x21] = bytes([0xC3])

    pe_path = tmp_path / "from_va.exe"
    pe_path.write_bytes(build_pe64(bytes(text)))
    proj = karyo.create(pe_path, tmp_path / "ws")
    fn = proj.func(proj.entry_point)

    observed: list[tuple[int, int, int]] = []

    def key_fn(state: karyo.ConcolicStateProxy, next_addr: int, default_ctx: int) -> int:
        observed.append((state.from_va, state.pc, next_addr))
        return default_ctx ^ state.from_va

    cfg = ConcolicConfig(node_key=karyo.NodeKeySpec(custom_key_fn=key_fn))
    rep = fn.explore_concolic(cfg)
    assert rep.vm_exits == 2
    base = proj.entry_point
    assert (0, base, base) in observed
    assert (base + 0x04, base + 0x20, base + 0x20) in observed
    assert (base + 0x10, base + 0x20, base + 0x20) in observed


def test_set_param_range_folds_wraparound_compare_and_validates(tmp_path: Path) -> None:
    """LiftedIR.set_param_range attaches native LLVM Attribute::Range so O3 folds non-wrapping checks."""
    # Check whether `rdx - 8 <u rdx` (always true when rdx in [0x10000, 0x7FFFFFFF0000)):
    #   lea rax, [rdx - 8]  (48 8D 42 F8)
    #   cmp rax, rdx        (48 39 D0)
    #   jb ok               (72 06)
    #   mov eax, 0xdead     (B8 AD DE 00 00)
    #   ret                 (C3)
    # ok:
    #   mov eax, 0x1234     (B8 34 12 00 00)
    #   ret                 (C3)
    code = bytes([
        0x48, 0x8D, 0x42, 0xF8,
        0x48, 0x39, 0xD0,
        0x72, 0x06,
        0xB8, 0xAD, 0xDE, 0x00, 0x00,
        0xC3,
        0xB8, 0x34, 0x12, 0x00, 0x00,
        0xC3,
    ])
    pe_path = tmp_path / "param_range.exe"
    pe_path.write_bytes(build_pe64(code))
    proj = karyo.create(pe_path, tmp_path / "ws_pr")

    ir_no_range = proj.func(proj.entry_point).lift()
    ir_no_range.run_passes([karyo.passes.O3])
    assert "57005" in ir_no_range.text  # 0xdead branch stays live without range info

    ir_ranged = proj.func(proj.entry_point).lift()
    ir_ranged.set_param_range(1, 0x10000, 0x7FFFFFFF0000)
    assert "range(i64 65536, 140737488289792)" in ir_ranged.text
    ir_ranged.run_passes([karyo.passes.O3])
    assert "ret i64 4660" in ir_ranged.text
    assert "57005" not in ir_ranged.text
    assert ir_ranged.metrics.block_count == 1

    # Validation checks: invalid lo == hi, out-of-range arg_index, negative/overflow/bool args.
    with pytest.raises(ValueError):
        ir_ranged.set_param_range(1, 0x1000, 0x1000)
    with pytest.raises(ValueError):
        ir_ranged.set_param_range(99, 0, 10)
    with pytest.raises(ValueError):
        ir_ranged.set_param_range(-1, 0, 10)
    with pytest.raises(ValueError):
        ir_ranged.set_param_range(1, -5, 10)
    with pytest.raises(ValueError):
        ir_ranged.set_param_range(1, 0, 1 << 64)
    with pytest.raises(ValueError):
        ir_ranged.set_param_range(True, 0, 10)  # type: ignore[arg-type]

    # Overwriting an existing range, wrapping range (lo > hi), and i64 boundary [0, UINT64_MAX).
    ir_ranged.set_param_range(1, 0x20000, 0)  # wrapping [0x20000, 0) mod 2^64
    assert "range(i64 131072, 0)" in ir_ranged.text
    ir_ranged.set_param_range(1, 0, (1 << 64) - 1)
    assert "range(i64 0, -1)" in ir_ranged.text

    ir32 = karyo.LiftedIR.from_ir("define i32 @f32(i32 %x, ptr %p) {\nentry:\n  ret i32 %x\n}\n", arch="x86")
    ir32.set_param_range(0, 16, 4096)
    assert "range(i32 16, 4096)" in ir32.text
    with pytest.raises(ValueError):
        ir32.set_param_range(0, 16, 1 << 32)
    with pytest.raises(ValueError):
        ir32.set_param_range(1, 0, 10)  # ptr arg rejected
