"""End-to-end Python tests for Tier 1 Batch C:
- Standalone `compact_stack_frame` pass (`passes.CompactStackFrame`, `ir.compact_stack_frame()`).
- Win64 entry function `num_args < 4` parameter trimming + emulation equivalence.
- `replace_symbol_addr` automatic `win32_abi_db` IAT arity/calling-convention normalization.
- Tightened cycle-probe guard + `probe_resume_ir_state=False` opt-out.
- `LiftedIR.apply_pass` no-op short-circuit + mixed `run_passes` workspace sync.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import karyo
from karyo import passes

STACK_BASE_64 = 0x5000000F0000
STACK_TOP_64 = 0x500000100000
STACK_SZ_64 = 0x10008  # 65544


def test_compact_stack_frame_pass_and_method_with_and_without_metadata() -> None:
    ir_with_md = f"""
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_sink(ptr)

define i64 @sub_140001000(i64 %rcx, i64 %rdx) {{
entry:
  %karyo_cstack = alloca [65544 x i8], align 32
  call void @llvm.memset.p0.i64(ptr align 32 %karyo_cstack, i8 0, i64 65544, i1 false)
  %esc = getelementptr inbounds i8, ptr %karyo_cstack, i64 65408
  store i64 %rcx, ptr %esc, align 8
  %priv = getelementptr inbounds i8, ptr %karyo_cstack, i64 65480
  store i64 %rdx, ptr %priv, align 8
  %r = call i64 @ext_sink(ptr %esc)
  %v = load i64, ptr %priv, align 8
  %out = add i64 %r, %v
  ret i64 %out
}}

!karyo.local_frame = !{{!0}}
!0 = !{{i64 {STACK_BASE_64}, i64 {STACK_TOP_64}, i64 {STACK_BASE_64}, i64 {STACK_BASE_64 + STACK_SZ_64}, !"karyo_cstack"}}
"""
    # 1. Via `passes.CompactStackFrame`
    ir1 = karyo.module_from_ir(ir_with_md, arch="x86_64", entry_va=0x140001000)
    assert passes.CompactStackFrame.name == "compact_stack_frame"
    assert passes.format_pipeline([passes.CompactStackFrame]) == "compact_stack_frame"
    ir1.run_passes([passes.CompactStackFrame])
    assert ir1.verify() == (True, "")
    assert "%karyo_cstack_frame = alloca [" in ir1.text
    assert "[65544 x i8]" not in ir1.text
    assert "align 32" in ir1.text
    assert '!"karyo_cstack_frame"' in ir1.text

    # 2. Via `ir.compact_stack_frame()` method (idempotent on second call)
    ir2 = karyo.module_from_ir(ir_with_md, arch="x86_64", entry_va=0x140001000)
    assert ir2.compact_stack_frame() == 1
    assert ir2.verify() == (True, "")
    assert "%karyo_cstack_frame = alloca [" in ir2.text
    assert ir2.compact_stack_frame() == 0

    # 3. Metadata-free IR compacts `%karyo_cstack` while leaving `%other_buf` untouched
    ir_no_md = """
declare i64 @ext_sink(ptr)

define i64 @sub_140001000(i64 %x) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %p = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  store i64 %x, ptr %p, align 8
  %r = call i64 @ext_sink(ptr %p)
  ret i64 %r
}

define i64 @helper_other(i64 %x) {
entry:
  %other_buf = alloca [65544 x i8], align 16
  %p = getelementptr inbounds i8, ptr %other_buf, i64 65472
  store i64 %x, ptr %p, align 8
  %r = call i64 @ext_sink(ptr %p)
  ret i64 %r
}
"""
    ir3 = karyo.module_from_ir(ir_no_md, arch="x86_64", entry_va=0x140001000)
    assert ir3.compact_stack_frame() == 1
    assert ir3.verify() == (True, "")
    assert "%karyo_cstack_frame = alloca [" in ir3.text
    assert "%other_buf = alloca [65544 x i8]" in ir3.text


def test_compact_stack_frame_adversarial_unbounded_escape_and_self_store_reload() -> None:
    ir_unbounded = """
declare i64 @ext_i64(i64)

define i64 @sub_140001000(i64 %dyn_off) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %addr = add i64 %base, %dyn_off
  %r = call i64 @ext_i64(i64 %addr)
  ret i64 %r
}
"""
    ir1 = karyo.module_from_ir(ir_unbounded, arch="x86_64", entry_va=0x140001000)
    assert ir1.compact_stack_frame() == 0
    assert "%karyo_cstack = alloca [65544 x i8]" in ir1.text

    ir_self_reload = """
declare void @ext_clobber(ptr)
declare i64 @ext_use(i64)

define i64 @sub_140001000() {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %target = getelementptr inbounds i8, ptr %karyo_cstack, i64 65480
  %t_int = ptrtoint ptr %target to i64
  store i64 %t_int, ptr %slot, align 8
  call void @ext_clobber(ptr %slot)
  %reloaded = load i64, ptr %slot, align 8
  %r = call i64 @ext_use(i64 %reloaded)
  ret i64 %r
}
"""
    ir2 = karyo.module_from_ir(ir_self_reload, arch="x86_64", entry_va=0x140001000)
    assert ir2.compact_stack_frame() == 0
    assert "%karyo_cstack = alloca [65544 x i8]" in ir2.text


def test_win64_num_args_entry_trimming_and_emulation_equivalence(tmp_path: Path) -> None:
    # 1. `num_args = 0`: `mov eax, 0x1234; ret` -> `()`
    code0 = b"\xB8\x34\x12\x00\x00\xC3"
    proj0 = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code0, tmp_path / "ws0")
    res0 = proj0.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, func_name="fn0", num_args=0))
    assert res0.ir.verify() == (True, "")
    assert "define i64 @fn0()" in res0.ir.text or "define noundef i64 @fn0()" in res0.ir.text
    with proj0.experiment("e0") as exp:
        fn0 = proj0.add_function(0x140001000)
        fn0.replace_ir(res0.ir)
        exp.commit("ok")
    eq0 = fn0.verify_by_emulation(inputs=[karyo.InputCase(args=[])])
    assert eq0.passed, eq0.to_dict()

    # 2. `num_args = 2`: `lea rax, [rcx + rdx*2]; ret` -> `(i64 %rcx, i64 %rdx)`
    code2 = b"\x48\x8D\x04\x51\xC3"
    proj2 = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code2, tmp_path / "ws2")
    res2 = proj2.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, func_name="fn2", num_args=2))
    assert res2.ir.verify() == (True, "")
    assert "(i64 %rcx, i64 %rdx)" in res2.ir.text
    assert "%r8" not in res2.ir.text and "%r9" not in res2.ir.text
    with proj2.experiment("e2") as exp:
        fn2 = proj2.add_function(0x140001000)
        fn2.replace_ir(res2.ir)
        exp.commit("ok")
    eq2 = fn2.verify_by_emulation(
        inputs=[
            karyo.InputCase(args=[10, 5]),
            karyo.InputCase(args=[0xFFFFFFFF, 1]),
            karyo.InputCase(args=[0, 0]),
        ]
    )
    assert eq2.passed, eq2.to_dict()

    # 3. `num_args = 4` (default) keeps 4-arg signature
    res4 = proj2.explore_concolic(karyo.ConcolicConfig(entry_va=0x140001000, func_name="fn4", num_args=4))
    assert res4.ir.verify() == (True, "")
    assert "(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9)" in res4.ir.text


def test_replace_symbol_addr_iat_arity_normalization_and_fail_closed() -> None:
    ir_txt = """
define i64 @sub_140001000(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %j6, i64 %j7) {
entry:
  %zw_raw = load i64, ptr addrspace(1) inttoptr (i64 5368721408 to ptr addrspace(1)), align 8
  %zw_ptr = inttoptr i64 %zw_raw to ptr
  %r1 = call i64 %zw_ptr(i64 %a0, i64 %a1, i64 %a2, i64 %a3)
  %reg_raw = load i64, ptr addrspace(1) inttoptr (i64 5368721416 to ptr addrspace(1)), align 8
  %reg_ptr = inttoptr i64 %reg_raw to ptr
  %r2 = call i64 %reg_ptr(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %j6, i64 %j7)
  %keep_addr = xor i64 %reg_raw, %r2
  %unk_raw = load i64, ptr addrspace(1) inttoptr (i64 5368721424 to ptr addrspace(1)), align 8
  %unk_ptr = inttoptr i64 %unk_raw to ptr
  %r3 = call i64 %unk_ptr(i64 %r1, i64 %keep_addr)
  ret i64 %r3
}
"""
    ir = karyo.module_from_ir(ir_txt, arch="x86_64", entry_va=0x140001000)
    g = ir.graph()
    by_name = {ins.name: ins for ins in g.instructions()}
    with ir.edit() as tx:
        tx.replace_symbol_addr(by_name["%zw_raw"], "__karyo_iat_ZwClose")
        tx.replace_symbol_addr(by_name["%reg_raw"], "__karyo_iat_RtlWriteRegistryValue")
        tx.replace_symbol_addr(by_name["%unk_raw"], "__karyo_iat_NotARealWin32Api999")
    assert ir.verify() == (True, "")
    out = ir.text
    assert "declare dso_local i64 @__karyo_iat_ZwClose(i64)" in out
    assert "call i64 @__karyo_iat_ZwClose(i64 %a0)" in out
    assert (
        "call i64 @__karyo_iat_RtlWriteRegistryValue(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5)"
        in out
    )
    assert "ptrtoint (ptr @__karyo_iat_RtlWriteRegistryValue to i64)" in out
    assert "declare dso_local i64 @__karyo_iat_NotARealWin32Api999(...)" in out

    # Fail closed on x86-32 calling-convention mismatch (`cdecl` indirect call to `fastcall` API)
    x86_ir_txt = """
define i32 @sub_401000(i32 %a0, i32 %a1) {
entry:
  %raw = load i32, ptr addrspace(1) inttoptr (i32 4202496 to ptr addrspace(1)), align 4
  %fp = inttoptr i32 %raw to ptr
  %r = call i32 %fp(i32 %a0, i32 %a1)
  ret i32 %r
}
"""
    x86_ir = karyo.module_from_ir(x86_ir_txt, arch="x86", entry_va=0x401000)
    raw_ins = next(ins for ins in x86_ir.graph().instructions() if ins.name == "%raw")
    assert x86_ir.replace_symbol_addr(raw_ins, "__karyo_iat_ObfDereferenceObject")
    assert x86_ir.verify() == (True, "")
    assert "ptrtoint (ptr @__karyo_iat_ObfDereferenceObject to i32)" in x86_ir.text
    assert "call x86_fastcallcc i32 @__karyo_iat_ObfDereferenceObject" not in x86_ir.text

    # Chained multi-op transaction: op 0 rewrites `%sym = call %gpa_ptr(...)`, op 1 replaces `%sym` via WeakTrackingVH.
    chained_txt = """
define i64 @sub_140001000(i64 %hmod, i64 %name, i64 %j2, i64 %j3) {
entry:
  %gpa_raw = load i64, ptr addrspace(1) inttoptr (i64 5368721408 to ptr addrspace(1)), align 8
  %gpa_ptr = inttoptr i64 %gpa_raw to ptr
  %sym = call i64 %gpa_ptr(i64 %hmod, i64 %name, i64 %j2, i64 %j3)
  %sym_ptr = inttoptr i64 %sym to ptr
  %r = call i64 %sym_ptr(i64 %hmod, i64 %j2, i64 %j3, i64 0)
  ret i64 %r
}
"""
    chained = karyo.module_from_ir(chained_txt, arch="x86_64", entry_va=0x140001000)
    c_by_name = {ins.name: ins for ins in chained.graph().instructions()}
    with chained.edit() as tx:
        tx.replace_symbol_addr(c_by_name["%gpa_raw"], "__karyo_iat_GetProcAddress")
        tx.replace_symbol_addr(c_by_name["%sym"], "__karyo_iat_ZwClose")
    assert chained.verify() == (True, "")
    assert "call i64 @__karyo_iat_ZwClose(i64 %hmod)" in chained.text

    # Reject already-named direct `@__karyo_iat_ExitProcess` call without deleting it.
    direct_exit_txt = """
define void @sub_140001000(i64 %code, i64 %j1, i64 %j2, i64 %j3) {
entry:
  %r = tail call i64 @__karyo_iat_ExitProcess(i64 %code, i64 %j1, i64 %j2, i64 %j3)
  call void @llvm.trap()
  unreachable
}
declare i64 @__karyo_iat_ExitProcess(i64, i64, i64, i64)
declare void @llvm.trap()
"""
    direct_exit = karyo.module_from_ir(direct_exit_txt, arch="x86_64", entry_va=0x140001000)
    exit_ins = next(ins for ins in direct_exit.graph().instructions() if ins.opcode == "call" and ins.callee == "__karyo_iat_ExitProcess")
    before_txt = direct_exit.text
    with pytest.raises((ValueError, RuntimeError)):
        with direct_exit.edit() as tx:
            tx.replace_symbol_addr(exit_ins, "__karyo_iat_ExitProcess")
    assert direct_exit.text == before_txt
    assert "@__karyo_iat_ExitProcess" in direct_exit.text

    # OverlayMap.mark_const fails closed on unmapped or zero-size spans.
    ov = karyo.OverlayMap()
    assert not ov.mark_const(0x140002000, 16)
    ov.add_mutable(0x140002000, b"\x01\x02\x03\x04")
    assert not ov.mark_const(0x140002000, 0)
    assert ov.mark_const(0x140002000, 4)
    assert ov.read_const_uint(0x140002000, 4) == 0x04030201


def test_cycle_probe_guard_and_probe_resume_ir_state_opt_out(tmp_path: Path) -> None:
    # Build two-block code:
    # 0x140001000: mov r12d, 0x1234; opaque pred dead arm `add r12, 0x10`; jmp rdx
    # 0x140001080: cmp r12, 0x1234; je ret_111; mov eax, 222; ret; ret_111: mov eax, 111; ret
    buf = bytearray(b"\xCC" * 0x120)
    entry = bytearray()
    entry += b"\x41\xBC\x34\x12\x00\x00"  # mov r12d, 0x1234
    # Always-true (ZF=1) 8-bit `div` opaque predicate: `(2*a + 1) % a == 1` for `a in [128, 255]`
    # survives EvalWalk and O3 so `smt_opaque_pred` + `resume()` recovery is exercised.
    entry += b"\x0F\xB6\xC1"  # movzx eax, cl
    entry += b"\x0C\x80"  # or al, 0x80
    entry += b"\x41\x88\xC1"  # mov r9b, al
    entry += b"\x66\x01\xC0"  # add ax, ax
    entry += b"\x66\xFF\xC0"  # inc ax
    entry += b"\x41\xF6\xF1"  # div r9b (al=2, ah=1)
    entry += b"\xFE\xCC"  # dec ah (ZF=1 always)
    entry += b"\x74\x06"  # jz +6 -> join_bb (skips 4+2 bytes)
    entry += b"\x49\x83\xC4\x10"  # add r12, 0x10 (dead arm)
    entry += b"\xEB\x00"  # jmp join_bb
    entry += b"\xFF\xE2"  # jmp rdx
    buf[0 : len(entry)] = entry

    handler = bytearray()
    handler += b"\x49\x81\xFC\x34\x12\x00\x00"  # cmp r12, 0x1234
    handler += b"\x74\x06"  # je +6 -> ret_111
    handler += b"\xB8" + struct.pack("<I", 222) + b"\xC3"
    handler += b"\xB8" + struct.pack("<I", 111) + b"\xC3"
    buf[0x80 : 0x80 + len(handler)] = handler

    def run_probe(probe_state: bool, via_session: bool) -> str:
        ws = tmp_path / f"probe_{probe_state}_{via_session}"
        proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(buf), ws)
        cfg = karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="probe_fn",
            num_args=2,
            budgets=karyo.ConcolicBudgetSpec(max_node_splits=0),
            indirect=karyo.ConcolicIndirectSpec(max_rounds=0, recover_regs=True, recover_rsp_on_resume=True),
            post_opt=karyo.ConcolicPostOptSpec(level="none", keep_site_bundles=True),
        )
        r1 = proj.explore_concolic(cfg)
        assert len(r1.jump_indirect_sites) == 1
        sid = r1.jump_indirect_sites[0].site_id
        r1.ir.run_passes("smt_opaque_pred,function(simplifycfg,instcombine<max-iterations=4>,adce)")

        cfg_none = karyo.ConcolicConfig(
            entry_va=0x140001000,
            func_name="probe_fn",
            num_args=2,
            budgets=karyo.ConcolicBudgetSpec(max_node_splits=0),
            indirect=karyo.ConcolicIndirectSpec(max_rounds=0, recover_regs=True, recover_rsp_on_resume=True),
            post_opt=karyo.ConcolicPostOptSpec(level="none"),
        )
        if via_session:
            r2 = r1.session.resume(
                resume_ir=r1.ir,
                site_targets={sid: [0x140001080]},
                config=cfg_none,
                probe_resume_ir_state=probe_state,
            )
        else:
            r2 = r1.resume(
                resume_ir=r1.ir,
                site_targets={sid: [0x140001080]},
                config=cfg_none,
                probe_resume_ir_state=probe_state,
            )
        assert r2.jump_indirect_sites == ()
        return r2.ir.text

    ir_probed = run_probe(probe_state=True, via_session=False)
    assert "ret i64 111" in ir_probed
    assert "ret i64 222" not in ir_probed

    ir_opt_out_res = run_probe(probe_state=False, via_session=False)
    assert "ret i64 111" in ir_opt_out_res
    assert "ret i64 222" in ir_opt_out_res

    ir_opt_out_sess = run_probe(probe_state=False, via_session=True)
    assert "ret i64 111" in ir_opt_out_sess
    assert "ret i64 222" in ir_opt_out_sess


def test_lifted_ir_apply_pass_noop_short_circuit_and_mixed_run_passes() -> None:
    ir_txt = """
define i64 @sub_140001000(i64 %x) {
entry:
  %a = add i64 %x, 0
  ret i64 %a
}
"""
    ir = karyo.module_from_ir(ir_txt, arch="x86_64", entry_va=0x140001000)
    handle_before = ir._handle
    ver_before = ir._version
    graph_before = ir.graph()

    # 1. No-op `apply_pass` MUST short-circuit without re-parsing, changing `_handle`, or bumping `_version`.
    ret = ir.apply_pass(lambda txt: txt)
    assert ret is ir
    assert ir._handle is handle_before
    assert ir._version == ver_before
    assert ir.graph() is graph_before

    # 2. Mutating `apply_pass` MUST update `_handle`, bump `_version`, and invalidate cached graph.
    ir.apply_pass(lambda txt: txt.replace("add i64 %x, 0", "add i64 %x, 1"))
    assert ir._handle is not handle_before
    assert ir._version == ver_before + 1
    assert ir.graph() is not graph_before
    assert "add i64 %x, 1" in ir.text

    # 3. Mixed `run_passes([native_pass, CustomPass(noop)])` MUST still bump `_version` for the native pass!
    ir2 = karyo.module_from_ir(ir_txt, arch="x86_64", entry_va=0x140001000)
    ver2_before = ir2._version
    graph2_before = ir2.graph()
    ir2.run_passes([passes.InstCombine, passes.CustomPass(lambda txt: txt)])
    assert ir2._version > ver2_before
    assert ir2.graph() is not graph2_before
    assert "ret i64 %x" in ir2.text


def test_promote_memory_arena_thread_private_lowers_atomicrmw_xchg() -> None:
    ir_txt = """
define i64 @sub_140001000(i64 %a, i64 %b) {
entry:
  store i64 %a, ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), align 1
  %old = atomicrmw xchg ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), i64 %b seq_cst, align 1
  %cur = load i64, ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), align 1
  %res = add i64 %old, %cur
  ret i64 %res
}
"""
    ir_priv = karyo.module_from_ir(ir_txt, arch="x86_64", entry_va=0x140001000)
    assert ir_priv.promote_memory_arena(0x5000000FF000, 0x1000, name="stk", zero_init=True, thread_private=True) >= 3
    assert "atomicrmw" not in ir_priv.text
    ir_priv.run_passes([passes.ForwardAllocaLoads, passes.SROA, passes.InstCombine, passes.DCE])
    assert "alloca" not in ir_priv.text

    # Default `thread_private=False` preserves `atomicrmw`.
    ir_shared = karyo.module_from_ir(ir_txt, arch="x86_64", entry_va=0x140001000)
    assert ir_shared.promote_memory_arena(0x5000000FF000, 0x1000, name="stk", zero_init=True) >= 3
    assert "atomicrmw xchg" in ir_shared.text
