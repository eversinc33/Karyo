"""Synthetic regression tests covering vm_thmd-style devirtualization patterns.

All x86-64 code sequences, VM contexts, handler tables, and bytecodes are constructed
synthetically from scratch with zero external files and zero real-binary bytes.

Covers:
1. Locked VM context (`lock cmpxchg`) + 8-byte scratch owner-tag cell promoted as
   thread-private `MemoryArena`s with a VPC-keyed dispatcher, `DeadAllocaStores` +
   `DeadAlloca` + `O3` cleanup, Bitwuzla SMT equivalence, and Unicorn verification.
2. Nested dual-VM modular boundary handoff (`internal_ranges` spanning `.text` with
   `external_ranges` + `callee_effects` isolating the inner VM callee with exact arity).
3. Dynamic XOR-decoded indirect `jmp reg` tail-call under `site_effects` (indirect and
   named direct), `speculative_indirect_tail_calls=True` (bounded arity with pre-written
   stack slots above `entry_sp + 0x28`), and default fail-closed `@karyo.jump_indirect`.
4. WDM x64 and Code Integrity ABI database lookups via `karyo.lookup_win32_api`.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import karyo
from karyo import passes, smt


class _X64Asm:
    """Minimal deterministic x86-64 encoder for synthetic regression tests."""

    def __init__(self, base_va: int) -> None:
        self.base_va = base_va
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self._rel32_fixups: list[tuple[int, str]] = []
        self._rel8_fixups: list[tuple[int, str]] = []

    def here(self) -> int:
        return self.base_va + len(self.buf)

    def label(self, name: str) -> int:
        va = self.here()
        self.labels[name] = va
        return va

    def emit(self, raw: bytes) -> None:
        self.buf.extend(raw)

    def jmp_label(self, name: str) -> None:
        self.buf.append(0xE9)
        self._rel32_fixups.append((len(self.buf), name))
        self.buf.extend(b"\x00\x00\x00\x00")

    def jcc_short(self, opcode: int, name: str) -> None:
        self.buf.append(opcode)
        self._rel8_fixups.append((len(self.buf), name))
        self.buf.append(0x00)

    def call_label(self, name: str) -> None:
        self.buf.append(0xE8)
        self._rel32_fixups.append((len(self.buf), name))
        self.buf.extend(b"\x00\x00\x00\x00")

    def movabs(self, reg: str, imm64: int) -> None:
        opc = {
            "rax": b"\x48\xB8",
            "rcx": b"\x48\xB9",
            "rdx": b"\x48\xBA",
            "rbx": b"\x48\xBB",
            "rbp": b"\x48\xBD",
            "rsi": b"\x48\xBE",
            "rdi": b"\x48\xBF",
            "r8": b"\x49\xB8",
            "r9": b"\x49\xB9",
            "r10": b"\x49\xBA",
            "r11": b"\x49\xBB",
        }[reg]
        self.buf.extend(opc + struct.pack("<Q", imm64 & 0xFFFFFFFFFFFFFFFF))

    def finish(self) -> bytes:
        for pos, name in self._rel32_fixups:
            target_va = self.labels[name]
            next_va = self.base_va + pos + 4
            struct.pack_into("<i", self.buf, pos, target_va - next_va)
        for pos, name in self._rel8_fixups:
            target_va = self.labels[name]
            next_va = self.base_va + pos + 1
            rel = target_va - next_va
            assert -128 <= rel <= 127, f"short branch to {name} out of range: {rel}"
            struct.pack_into("<b", self.buf, pos, rel)
        return bytes(self.buf)


def _emit_lock_acquire(a: _X64Asm, lock_off: int, scratch_ptr_off: int | None, spin_label: str) -> None:
    """Emit spinlock acquisition via `lock cmpxchg dword ptr [rbp + lock_off], r11d`."""
    a.label(spin_label)
    a.emit(b"\x31\xC0")  # xor eax, eax
    a.emit(b"\x41\xBB\x01\x00\x00\x00")  # mov r11d, 1
    a.emit(b"\xF0\x44\x0F\xB1\x9D" + struct.pack("<i", lock_off))  # lock cmpxchg [rbp+lock_off], r11d
    a.jcc_short(0x75, spin_label)  # jne spin_label
    if scratch_ptr_off is not None:
        a.emit(b"\x4C\x8B\x95" + struct.pack("<i", scratch_ptr_off))  # mov r10, [rbp+scratch_ptr_off]
        a.emit(b"\x4D\x89\x1A")  # mov [r10], r11


def _emit_lock_release(a: _X64Asm, lock_off: int, scratch_ptr_off: int | None) -> None:
    """Release spinlock dword and clear owner-tag scratch cell if present."""
    if scratch_ptr_off is not None:
        a.emit(b"\x4C\x8B\x95" + struct.pack("<i", scratch_ptr_off))  # mov r10, [rbp+scratch_ptr_off]
        a.emit(b"\x45\x31\xDB")  # xor r11d, r11d
        a.emit(b"\x4D\x89\x1A")  # mov [r10], r11
    a.emit(b"\xC7\x85" + struct.pack("<i", lock_off) + b"\x00\x00\x00\x00")  # mov dword [rbp+lock_off], 0


def _emit_vpc_dispatcher(a: _X64Asm, vip_off: int, tbl_ptr_off: int) -> None:
    """Emit bytecode fetch/advance/dispatch using volatile `r10`/`r11`."""
    a.emit(b"\x4C\x8B\x95" + struct.pack("<i", vip_off))  # mov r10, [rbp+vip_off]
    a.emit(b"\x41\x0F\xB6\x02")  # movzx eax, byte ptr [r10]
    a.emit(b"\x49\xFF\xC2")  # inc r10
    a.emit(b"\x4C\x89\x95" + struct.pack("<i", vip_off))  # mov [rbp+vip_off], r10
    a.emit(b"\x4C\x8B\x9D" + struct.pack("<i", tbl_ptr_off))  # mov r11, [rbp+tbl_ptr_off]
    a.emit(b"\x41\xFF\x24\xC3")  # jmp qword ptr [r11 + rax*8]


def _extract_call_args(ir_text: str, callee_pattern: str) -> list[str]:
    """Return raw argument list strings for all LLVM IR `call` instructions matching `callee_pattern`."""
    return re.findall(rf"\bcall\s+[^\n]*?{callee_pattern}\(([^)]*)\)", ir_text)


def _count_args(arg_list: str) -> int:
    s = arg_list.strip()
    if not s:
        return 0
    return len(s.split(","))


def test_locked_vmctx_scratch_arena_vpc_dispatcher(tmp_path: Path) -> None:
    """Locked VM context + thread-private scratch arena + VPC-keyed dispatcher + equivalence checks."""
    image_base = 0x140000000
    entry_va = 0x140001000
    vmctx_va = 0x140300000
    vmctx_size = 0x200
    vip_off = 0x110
    tbl_ptr_off = 0x120
    scratch_ptr_off = 0x128
    lock_off = 0x180
    tbl_va = 0x140301000
    bc_va = 0x140301100
    scratch_va = 0x140302000
    out_buf_va = 0x140303000

    a = _X64Asm(entry_va)
    a.emit(b"\x55")  # push rbp
    a.movabs("rbp", vmctx_va)
    _emit_lock_acquire(a, lock_off, scratch_ptr_off, "vm_spin")
    a.movabs("rax", bc_va)
    a.emit(b"\x48\x89\x85" + struct.pack("<i", vip_off))  # mov [rbp+vip_off], rax
    a.jmp_label("disp")

    disp_va = a.label("disp")
    _emit_vpc_dispatcher(a, vip_off, tbl_ptr_off)
    disp_end = a.here()

    # Handler 0: NT_SUCCESS-style sign check on ecx -> dispatch bytecode 1 or 2.
    h0_va = a.label("h0")
    a.emit(b"\x85\xC9")  # test ecx, ecx
    a.jcc_short(0x78, "h0_neg")  # js h0_neg
    a.movabs("rax", bc_va + 1)
    a.jcc_short(0xEB, "h0_set")
    a.label("h0_neg")
    a.movabs("rax", bc_va + 2)
    a.label("h0_set")
    a.emit(b"\x48\x89\x85" + struct.pack("<i", vip_off))
    a.jmp_label("disp")

    # Handler 1 (success): out->field10 = (uint32)(ecx * 3 + 7); return 0.
    h1_va = a.label("h1")
    a.emit(b"\x6B\xC1\x03")  # imul eax, ecx, 3
    a.emit(b"\x83\xC0\x07")  # add eax, 7
    a.emit(b"\x48\x89\x42\x10")  # mov [rdx + 0x10], rax
    a.emit(b"\x45\x31\xC0")  # xor r8d, r8d
    a.movabs("r10", bc_va + 3)
    a.emit(b"\x4C\x89\x95" + struct.pack("<i", vip_off))
    a.jmp_label("disp")

    # Handler 2 (failure): out->field18 = (uint32)(ecx - 1); return (uint32)(ecx - 1).
    h2_va = a.label("h2")
    a.emit(b"\x89\xC8")  # mov eax, ecx
    a.emit(b"\x83\xE8\x01")  # sub eax, 1
    a.emit(b"\x48\x89\x42\x18")  # mov [rdx + 0x18], rax
    a.emit(b"\x49\x89\xC0")  # mov r8, rax
    a.movabs("r10", bc_va + 3)
    a.emit(b"\x4C\x89\x95" + struct.pack("<i", vip_off))
    a.jmp_label("disp")

    # Handler 3 (exit): clear owner tag, release spinlock, return r8.
    h3_va = a.label("h3")
    _emit_lock_release(a, lock_off, scratch_ptr_off)
    a.emit(b"\x4C\x89\xC0")  # mov rax, r8
    a.emit(b"\x5D")  # pop rbp
    a.emit(b"\xC3")  # ret

    code = a.finish()
    code_end = entry_va + len(code)

    vmctx_bytes = bytearray(vmctx_size)
    struct.pack_into("<Q", vmctx_bytes, tbl_ptr_off, tbl_va)
    struct.pack_into("<Q", vmctx_bytes, scratch_ptr_off, scratch_va)
    struct.pack_into("<I", vmctx_bytes, lock_off, 0)

    tbl_bytes = struct.pack("<QQQQ", h0_va, h1_va, h2_va, h3_va)
    bc_bytes = bytes([0, 1, 2, 3])

    proj = karyo.from_raw_code("x86_64", image_base, entry_va, code, tmp_path / "locked_vm_ws")
    ov = proj.overlay.clone()
    ov.add_mutable(vmctx_va, bytes(vmctx_bytes), label="vmctx")
    ov.add_mutable(scratch_va, bytes(8), label="vm_scratch")
    ov.add_const(tbl_va, tbl_bytes, label="vm_handler_table")
    ov.add_const(bc_va, bc_bytes, label="vm_bytecode")
    ov.add_mutable(out_buf_va, bytes(0x40), label="out_buf")

    fn = proj.func(entry_va)
    cfg = karyo.ConcolicConfig(
        entry_va=entry_va,
        func_name="locked_vm_fn",
        num_args=2,
        memory=karyo.ConcolicMemorySpec(
            arenas=[
                karyo.MemoryArena("vmctx", vmctx_va, vmctx_size, thread_private=True, assume_isolated=True),
                karyo.MemoryArena("vm_scratch", scratch_va, 8, thread_private=True, assume_isolated=True),
            ],
        ),
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.mem(vmctx_va + vip_off, 8),
            track_rsp_in_ranges=[(entry_va, code_end)],
            dispatcher_ranges=[(disp_va, disp_end)],
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=code_end,
            internal_ranges=[(entry_va, code_end)],
        ),
        budgets=karyo.ConcolicBudgetSpec(
            max_nodes=1000,
            max_node_revisits=16,
            max_concrete_loop_iters=256,
        ),
        post_opt=karyo.ConcolicPostOptSpec(level="full"),
    )

    res = fn.explore_concolic(config=cfg, overlay=ov)
    assert len(res.unresolved_sites) == 0, res.unresolved_sites
    assert len(res.jump_indirect_sites) == 0, res.jump_indirect_sites
    ok_base, err_base = res.ir.verify()
    assert ok_base, err_base
    assert res.ir.metrics.indirect_br_count == 0

    clean_ir = karyo.module_from_ir(res.ir.text, proj.arch, entry_va)
    clean_ir.run_passes([passes.DeadAllocaStores, passes.DeadAlloca, passes.O3])
    ok_clean, err_clean = clean_ir.verify()
    assert ok_clean, err_clean
    assert clean_ir.metrics.indirect_br_count == 0
    assert "cmpxchg" not in clean_ir.text
    assert f"{vmctx_va}" not in clean_ir.text
    assert f"{scratch_va}" not in clean_ir.text

    # Bitwuzla SMT equivalence between baseline concolic IR and cleaned IR.
    proof = smt.verify_equiv(res.ir, clean_ir, fuzz_rounds=64, timeout_ms=5000)
    assert proof.equivalent, proof.reason

    # Unicorn differential equivalence across both NT_SUCCESS and failure branches.
    cases = [
        karyo.InputCase(args=[0, out_buf_va]),
        karyo.InputCase(args=[5, out_buf_va]),
        karyo.InputCase(args=[0x7FFFFFFF, out_buf_va]),
        karyo.InputCase(args=[0xFFFFFFFF, out_buf_va]),
        karyo.InputCase(args=[0x80000000, out_buf_va]),
        karyo.InputCase(args=[0xFFFFFFF6, out_buf_va]),
    ]
    diff = fn.verify_by_emulation(candidate=clean_ir, inputs=cases, overlay=ov, max_insns=100_000)
    assert diff.passed, f"Unicorn mismatch: {diff.reason} / {diff.results}\n{clean_ir.text}"


def test_nested_dual_vm_boundary_handoff(tmp_path: Path) -> None:
    """Outer VM #1 calling inner VM #2 isolated via `external_ranges` + `callee_effects`."""
    image_base = 0x140000000
    text_lo = 0x140001000
    vm1_ctx_va = 0x140300000
    vm1_ctx_size = 0x220
    vm1_vip_off = 0x110
    vm1_tbl_off = 0x120
    vm1_lock_off = 0x218
    vm1_tbl_va = 0x140301000
    vm1_bc_va = 0x140301100

    vm2_ctx_va = 0x140304000
    vm2_ctx_size = 0x1A0
    vm2_vip_off = 0xB4
    vm2_tbl_off = 0xC0
    vm2_lock_off = 0xD8
    vm2_tbl_va = 0x140305000
    vm2_bc_va = 0x140305100

    a = _X64Asm(text_lo)

    # Outer VM #1 function.
    outer_va = a.label("outer_fn")
    a.emit(b"\x55")  # push rbp
    a.movabs("rbp", vm1_ctx_va)
    _emit_lock_acquire(a, vm1_lock_off, None, "vm1_spin")
    a.movabs("rax", vm1_bc_va)
    a.emit(b"\x48\x89\x85" + struct.pack("<i", vm1_vip_off))
    a.jmp_label("vm1_disp")

    vm1_disp_va = a.label("vm1_disp")
    _emit_vpc_dispatcher(a, vm1_vip_off, vm1_tbl_off)
    vm1_disp_end = a.here()

    vm1_h0_va = a.label("vm1_h0")
    a.emit(b"\x48\x83\xEC\x28")  # sub rsp, 0x28
    a.call_label("inner_fn")
    a.emit(b"\x48\x83\xC4\x28")  # add rsp, 0x28
    a.emit(b"\x48\x83\xC0\x05")  # add rax, 5
    _emit_lock_release(a, vm1_lock_off, None)
    a.emit(b"\x5D")  # pop rbp
    a.emit(b"\xC3")  # ret
    outer_end = a.here()

    # Inner VM #2 function (separate vmctx2, VIP offset, lock offset, handler table).
    inner_va = a.label("inner_fn")
    a.emit(b"\x55")  # push rbp
    a.movabs("rbp", vm2_ctx_va)
    _emit_lock_acquire(a, vm2_lock_off, None, "vm2_spin")
    a.movabs("rax", vm2_bc_va)
    a.emit(b"\x48\x89\x85" + struct.pack("<i", vm2_vip_off))
    a.jmp_label("vm2_disp")

    vm2_disp_va = a.label("vm2_disp")
    _emit_vpc_dispatcher(a, vm2_vip_off, vm2_tbl_off)
    vm2_disp_end = a.here()

    vm2_h0_va = a.label("vm2_h0")
    a.emit(b"\x48\x89\xC8")  # mov rax, rcx
    a.emit(b"\x48\x31\xD0")  # xor rax, rdx
    a.emit(b"\x48\x05\x00\x01\x00\x00")  # add rax, 0x100
    _emit_lock_release(a, vm2_lock_off, None)
    a.emit(b"\x5D")  # pop rbp
    a.emit(b"\xC3")  # ret
    inner_end = a.here()

    code = a.finish()
    text_hi = text_lo + len(code)

    vm1_ctx = bytearray(vm1_ctx_size)
    struct.pack_into("<Q", vm1_ctx, vm1_tbl_off, vm1_tbl_va)
    vm2_ctx = bytearray(vm2_ctx_size)
    struct.pack_into("<Q", vm2_ctx, vm2_tbl_off, vm2_tbl_va)

    proj = karyo.from_raw_code("x86_64", image_base, outer_va, code, tmp_path / "dual_vm_ws")
    ov = proj.overlay.clone()
    ov.add_mutable(vm1_ctx_va, bytes(vm1_ctx), label="vmctx1")
    ov.add_const(vm1_tbl_va, struct.pack("<Q", vm1_h0_va), label="vm1_tbl")
    ov.add_const(vm1_bc_va, bytes([0]), label="vm1_bc")
    ov.add_mutable(vm2_ctx_va, bytes(vm2_ctx), label="vmctx2")
    ov.add_const(vm2_tbl_va, struct.pack("<Q", vm2_h0_va), label="vm2_tbl")
    ov.add_const(vm2_bc_va, bytes([0]), label="vm2_bc")

    # Devirtualize outer VM #1 with internal_ranges covering all of `.text` and inner isolated.
    outer_fn = proj.func(outer_va)
    cfg_outer = karyo.ConcolicConfig(
        entry_va=outer_va,
        func_name="outer_vm_fn",
        num_args=2,
        memory=karyo.ConcolicMemorySpec(
            arenas=[karyo.MemoryArena("vmctx1", vm1_ctx_va, vm1_ctx_size, thread_private=True)],
        ),
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.mem(vm1_ctx_va + vm1_vip_off, 8),
            track_rsp_in_ranges=[(text_lo, text_hi)],
            dispatcher_ranges=[(vm1_disp_va, vm1_disp_end)],
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=outer_end,
            internal_ranges=[(text_lo, text_hi)],
            external_ranges=[(inner_va, inner_end)],
            callee_effects={inner_va: karyo.CallEffect("inner_vm_fn", 2, ret_kind="gpr")},
        ),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=500, max_node_revisits=16),
        post_opt=karyo.ConcolicPostOptSpec(level="full"),
    )
    res_outer = outer_fn.explore_concolic(config=cfg_outer, overlay=ov)
    assert len(res_outer.unresolved_sites) == 0, res_outer.unresolved_sites
    assert len(res_outer.jump_indirect_sites) == 0, res_outer.jump_indirect_sites
    ok_o, err_o = res_outer.ir.verify()
    assert ok_o, err_o
    assert res_outer.ir.metrics.indirect_br_count == 0

    clean_outer = karyo.module_from_ir(res_outer.ir.text, proj.arch, outer_va)
    clean_outer.run_passes([passes.DeadAllocaStores, passes.DeadAlloca, passes.O3])
    assert clean_outer.verify()[0]
    assert f"{vm2_ctx_va}" not in clean_outer.text
    calls = _extract_call_args(clean_outer.text, r"@inner_vm_fn")
    assert len(calls) == 1, clean_outer.text
    assert _count_args(calls[0]) == 2, clean_outer.text

    # Devirtualize inner VM #2 independently and verify against Unicorn.
    proj.add_function(inner_va, name="inner_vm_fn")
    inner_fn = proj.func(inner_va)
    cfg_inner = karyo.ConcolicConfig(
        entry_va=inner_va,
        func_name="inner_vm_fn",
        num_args=2,
        memory=karyo.ConcolicMemorySpec(
            arenas=[karyo.MemoryArena("vmctx2", vm2_ctx_va, vm2_ctx_size, thread_private=True)],
        ),
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.mem(vm2_ctx_va + vm2_vip_off, 8),
            track_rsp_in_ranges=[(inner_va, inner_end)],
            dispatcher_ranges=[(vm2_disp_va, vm2_disp_end)],
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=inner_end,
            internal_ranges=[(inner_va, inner_end)],
        ),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=500, max_node_revisits=16),
        post_opt=karyo.ConcolicPostOptSpec(level="full"),
    )
    res_inner = inner_fn.explore_concolic(config=cfg_inner, overlay=ov)
    assert len(res_inner.unresolved_sites) == 0, res_inner.unresolved_sites
    assert len(res_inner.jump_indirect_sites) == 0, res_inner.jump_indirect_sites
    assert res_inner.ir.verify()[0]
    assert res_inner.ir.metrics.indirect_br_count == 0

    clean_inner = karyo.module_from_ir(res_inner.ir.text, proj.arch, inner_va)
    clean_inner.run_passes([passes.DeadAllocaStores, passes.DeadAlloca, passes.O3])
    assert clean_inner.verify()[0]
    diff_inner = inner_fn.verify_by_emulation(
        candidate=clean_inner,
        inputs=[
            karyo.InputCase(args=[0, 0]),
            karyo.InputCase(args=[0x1234, 0x5678]),
            karyo.InputCase(args=[0xDEADBEEF, 0x00FF00FF]),
        ],
        overlay=ov,
        max_insns=50_000,
    )
    assert diff_inner.passed, f"Inner VM mismatch: {diff_inner.reason} / {diff_inner.results}"


def test_xor_decoded_indirect_tail_call_modes(tmp_path: Path) -> None:
    """Dynamic XOR-decoded `jmp rax` tail-call across site_effects, speculative, and default modes."""
    entry_va = 0x140001000
    xor_key = 0x1122334455667788
    const_arg0 = 0x42

    a = _X64Asm(entry_va)
    # Pre-write stale stack slots above entry_sp + 0x28 (rsp remains at entry_sp so [rsp] == sentinel_va).
    a.movabs("r11", 0xCAFEBABE11112222)
    for off in (0x28, 0x30, 0x38, 0x40, 0x48):
        a.emit(b"\x4C\x89\x5C\x24" + struct.pack("B", off))  # mov [rsp + off], r11
    a.emit(b"\x48\x8B\x81" + struct.pack("<i", 0xE0))  # mov rax, [rcx + 0xe0]
    a.emit(b"\x48\x85\xC0")  # test rax, rax
    a.jcc_short(0x74, "done")  # je done
    a.movabs("r10", xor_key)
    a.emit(b"\x4C\x31\xD0")  # xor rax, r10
    a.emit(b"\xB9" + struct.pack("<I", const_arg0))  # mov ecx, const_arg0
    a.emit(b"\x31\xD2")  # xor edx, edx
    jmp_va = a.label("tail_jmp")
    a.emit(b"\xFF\xE0")  # jmp rax
    a.label("done")
    a.emit(b"\xC3")  # ret
    code = a.finish()

    proj = karyo.from_raw_code("x86_64", 0x140000000, entry_va, code, tmp_path / "xor_tail_ws")
    fn = proj.func(entry_va)

    def _run(
        *,
        site_effects: dict[int, karyo.CallEffect] | None = None,
        speculative: bool = False,
    ) -> karyo.ConcolicResult:
        cfg = karyo.ConcolicConfig(
            entry_va=entry_va,
            func_name="xor_tail_fn",
            num_args=2,
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=entry_va + len(code),
                internal_ranges=[(entry_va, entry_va + len(code))],
                site_effects=dict(site_effects or {}),
                speculative_indirect_tail_calls=speculative,
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=256, max_node_revisits=8),
            post_opt=karyo.ConcolicPostOptSpec(level="full"),
        )
        return fn.explore_concolic(config=cfg)

    # (a) Anonymous dynamic indirect site effect with exact arity=2.
    res_ind = _run(site_effects={jmp_va: karyo.CallEffect("", 2, ret_kind="gpr")}, speculative=False)
    assert len(res_ind.unresolved_sites) == 0, res_ind.unresolved_sites
    assert len(res_ind.jump_indirect_sites) == 0, res_ind.jump_indirect_sites
    assert res_ind.ir.verify()[0]
    assert res_ind.ir.metrics.indirect_br_count == 0
    ind_calls = _extract_call_args(res_ind.ir.text, r"%[A-Za-z0-9_.\-]+")
    assert len(ind_calls) == 1, res_ind.ir.text
    assert _count_args(ind_calls[0]) == 2, res_ind.ir.text
    assert f"i64 {const_arg0}" in ind_calls[0] and "i64 0" in ind_calls[0], res_ind.ir.text

    # (b) Named direct site effect with exact arity=2.
    res_dir = _run(
        site_effects={jmp_va: karyo.CallEffect("decoded_cb", 2, ret_kind="gpr")},
        speculative=False,
    )
    assert len(res_dir.unresolved_sites) == 0, res_dir.unresolved_sites
    assert len(res_dir.jump_indirect_sites) == 0, res_dir.jump_indirect_sites
    assert res_dir.ir.verify()[0]
    assert res_dir.ir.metrics.indirect_br_count == 0
    dir_calls = _extract_call_args(res_dir.ir.text, r"@decoded_cb")
    assert len(dir_calls) == 1, res_dir.ir.text
    assert _count_args(dir_calls[0]) == 2, res_dir.ir.text
    assert f"i64 {const_arg0}" in dir_calls[0] and "i64 0" in dir_calls[0], res_dir.ir.text

    # (c) Speculative indirect tail-call without site_effects emits an indirect call
    # with arity bounded to <= max(4, num_args) (no bogus stack-arg leakage) while
    # keeping a resumable `tail_call` / `call_indirect` site record.
    res_spec = _run(site_effects=None, speculative=True)
    assert res_spec.ir.verify()[0]
    assert res_spec.ir.metrics.indirect_br_count == 0
    assert "@karyo.jump_indirect" not in res_spec.ir.text, res_spec.ir.text
    spec_calls = _extract_call_args(res_spec.ir.text, r"%[A-Za-z0-9_.\-]+")
    assert len(spec_calls) == 1, res_spec.ir.text
    assert _count_args(spec_calls[0]) <= max(4, 2), res_spec.ir.text
    assert len(res_spec.unresolved_sites) == 1, res_spec.unresolved_sites
    assert res_spec.unresolved_sites[0].kind == "call_indirect", res_spec.unresolved_sites
    assert len(res_spec.jump_indirect_sites) == 1, res_spec.jump_indirect_sites
    assert res_spec.jump_indirect_sites[0].xfer_kind == "tail_call", res_spec.jump_indirect_sites

    # (d) Default mode stays fail-closed as an open @karyo.jump_indirect site.
    res_def = _run(site_effects=None, speculative=False)
    assert len(res_def.jump_indirect_sites) == 1, res_def.ir.text
    assert "@karyo.jump_indirect" in res_def.ir.text, res_def.ir.text


def test_wdm_x64_and_ci_abi_db_regressions() -> None:
    """Verify WDM x64 and Code Integrity ABI entries plus excluded data globals / __chkstk."""
    import _karyo_native as _native

    expected_sigs = [
        ("KeAcquireSpinLockRaiseToDpc", 1, False, False, True),
        ("ExQueryDepthSList", 1, False, False, True),
        ("IoWMIDeviceObjectToProviderId", 1, False, False, True),
        ("__C_specific_handler", 4, False, False, True),
        ("CiFreePolicyInfo", 1, True, False, False),
        ("CiValidateFileObject", 8, True, False, False),
        ("PsGetProcessPeb", 1, True, False, False),
    ]
    for name, num_args, is_stdcall, is_variadic, is_x64_only in expected_sigs:
        sig = karyo.lookup_win32_api(name)
        assert sig is not None, f"missing Win32 ABI entry: {name}"
        assert sig.has_known_arity is True, name
        assert sig.num_args == num_args, f"{name}: expected {num_args}, got {sig.num_args}"
        assert sig.is_stdcall is is_stdcall, f"{name}: expected is_stdcall={is_stdcall}"
        assert sig.is_variadic is is_variadic, f"{name}: expected is_variadic={is_variadic}"
        assert sig.is_x64_only is is_x64_only, f"{name}: expected is_x64_only={is_x64_only}"

    wmi_trace = karyo.lookup_win32_api("WmiTraceMessage")
    assert wmi_trace is not None
    assert wmi_trace.is_variadic is True
    assert wmi_trace.is_x64_only is False

    # x64-header-only entries must fail closed on x86 unless COFF `@N` decorated.
    assert _native.classify_win32_api_abi("x86_64", "NtOpenJobObjectToken") == "known"
    assert _native.classify_win32_api_abi("x86", "NtOpenJobObjectToken") == "not_found"
    assert _native.classify_win32_api_abi("x86", "NtOpenJobObjectToken@12") == "known"
    assert _native.classify_win32_api_abi("x86", "KeAcquireSpinLockRaiseToDpc") == "not_found"
    assert _native.classify_win32_api_abi("x86", "PsGetProcessPeb") == "known"

    excluded = (
        "IoFileObjectType",
        "PsProcessType",
        "KdDebuggerNotPresent",
        "MmHighestUserAddress",
        "MmSystemRangeStart",
        "__chkstk",
    )
    for name in excluded:
        assert karyo.lookup_win32_api(name) is None, f"expected None for non-function/helper: {name}"
