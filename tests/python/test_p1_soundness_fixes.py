"""Regression tests for arena isolation defaults and split_overlapping_allocas bounds/index-width safety."""

from pathlib import Path

import karyo
from karyo import ConcolicConfig, ConcolicMemorySpec, ConcolicPostOptSpec, MemoryArena


def test_split_overlapping_allocas_x86_uses_i32_gep_index() -> None:
    """On x86-32, split_overlapping_allocas must emit i32 8 GEPs (never hardcoded i64 8)."""
    ir_text = """
define i128 @x86_wide_load_and_store(i64 %a, i64 %b, i128 %w) {
entry:
  %buf_ld = alloca [16 x i8], align 16
  store i64 %a, ptr %buf_ld, align 8
  %p8_ld = getelementptr inbounds i8, ptr %buf_ld, i32 8
  store i64 %b, ptr %p8_ld, align 8
  %loaded = load i128, ptr %buf_ld, align 16

  %buf_st = alloca [16 x i8], align 16
  store i128 %w, ptr %buf_st, align 16
  %lo_st = load i64, ptr %buf_st, align 8
  %z = zext i64 %lo_st to i128
  %out = add i128 %loaded, %z
  ret i128 %out
}
"""
    mod = karyo.module_from_ir(ir_text, arch="x86", entry_va=0x401000)
    assert mod.split_overlapping_allocas() == 2
    ok, err = mod.verify()
    assert ok, err
    txt = mod.text
    assert "load i128" not in txt, txt
    assert "store i128" not in txt, txt
    assert "i64 8" not in txt, txt
    assert txt.count("getelementptr inbounds i8, ptr ") >= 2, txt
    assert "i32 8" in txt, txt


def test_split_overlapping_allocas_refuses_oob_and_dynamic_wide() -> None:
    """split_overlapping_allocas must not split OOB straddling or dynamic-offset wide accesses."""
    # (a) OOB straddling i128 load at offset 8 of [16 x i8]
    ir_oob_load = """
define i128 @oob_load(i64 %a) {
entry:
  %buf = alloca [16 x i8], align 16
  store i64 %a, ptr %buf, align 8
  %p8 = getelementptr i8, ptr %buf, i64 8
  %v = load i128, ptr %p8, align 1
  ret i128 %v
}
"""
    mod_oob_load = karyo.module_from_ir(ir_oob_load, arch="x86_64", entry_va=0x140001000)
    assert mod_oob_load.split_overlapping_allocas() == 0
    assert "load i128" in mod_oob_load.text

    # (b) OOB straddling i128 store at offset 8 of [16 x i8]
    ir_oob_store = """
define i64 @oob_store(i128 %v) {
entry:
  %buf = alloca [16 x i8], align 16
  %p8 = getelementptr i8, ptr %buf, i64 8
  store i128 %v, ptr %p8, align 1
  %lo = load i64, ptr %buf, align 8
  ret i64 %lo
}
"""
    mod_oob_store = karyo.module_from_ir(ir_oob_store, arch="x86_64", entry_va=0x140001000)
    assert mod_oob_store.split_overlapping_allocas() == 0
    assert "store i128" in mod_oob_store.text

    # (c) OOB i128 load at offset 0 of [12 x i8]
    ir_too_small = """
define i128 @too_small(i32 %a) {
entry:
  %buf = alloca [12 x i8], align 8
  store i32 %a, ptr %buf, align 4
  %v = load i128, ptr %buf, align 1
  ret i128 %v
}
"""
    mod_too_small = karyo.module_from_ir(ir_too_small, arch="x86_64", entry_va=0x140001000)
    assert mod_too_small.split_overlapping_allocas() == 0
    assert "load i128" in mod_too_small.text

    # (d) Dynamic-offset i128 load (offset unknown -> must not emit inbounds +8)
    ir_dyn = """
define i128 @dyn_load(i64 %a, i64 %idx) {
entry:
  %buf = alloca [32 x i8], align 16
  store i64 %a, ptr %buf, align 8
  %p = getelementptr i8, ptr %buf, i64 %idx
  %v = load i128, ptr %p, align 1
  ret i128 %v
}
"""
    mod_dyn = karyo.module_from_ir(ir_dyn, arch="x86_64", entry_va=0x140001000)
    assert mod_dyn.split_overlapping_allocas() == 0
    assert "load i128" in mod_dyn.text


def test_memory_arena_assume_isolated_default_and_opt_in(tmp_path: Path) -> None:
    """MemoryArena.assume_isolated defaults to False (fail-closed) and opts in when set True."""
    a_def = MemoryArena("arena", 0x140003000, 0x40)
    a_iso = MemoryArena("arena", 0x140003000, 0x40, assume_isolated=True)
    assert a_def.assume_isolated is False
    assert a_iso.assume_isolated is True

    # mov eax, ecx
    # and eax, 3
    # movabs r10, 0x140003000
    # mov qword ptr [r10 + rax*8], 42
    # mov qword ptr [rdx], r8             ; aliasing unbounded addrspace(1) store
    # mov rax, qword ptr [r10 + rax*8]
    # ret
    code = bytes([
        0x89, 0xC8,
        0x83, 0xE0, 0x03,
        0x49, 0xBA, 0x00, 0x30, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,
        0x49, 0xC7, 0x04, 0xC2, 0x2A, 0x00, 0x00, 0x00,
        0x4C, 0x89, 0x02,
        0x49, 0x8B, 0x04, 0xC2,
        0xC3,
    ])
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "arena_iso_ws")
    ov = proj.overlay.clone()
    ov.add_mutable(0x140003000, bytes(0x40), label="arena")

    res_def = proj.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="arena_default",
            num_args=3,
            memory=ConcolicMemorySpec(arenas=[a_def]),
            post_opt=ConcolicPostOptSpec(level="full"),
        ),
        overlay=ov,
    )
    ok_def, err_def = res_def.ir.verify()
    assert ok_def, err_def
    assert "store i64 42, ptr addrspace(1)" in res_def.ir.text, res_def.ir.text
    assert "ret i64 42" not in res_def.ir.text, res_def.ir.text

    res_iso = proj.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            func_name="arena_isolated",
            num_args=3,
            memory=ConcolicMemorySpec(arenas=[a_iso]),
            post_opt=ConcolicPostOptSpec(level="full"),
        ),
        overlay=ov,
    )
    ok_iso, err_iso = res_iso.ir.verify()
    assert ok_iso, err_iso
    assert "store i64 42, ptr addrspace(1)" not in res_iso.ir.text, res_iso.ir.text
    assert "ret i64 42" in res_iso.ir.text, res_iso.ir.text
