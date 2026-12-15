"""Phase 3 framework primitive tests: IR inspection, IRGraph, IRTransaction, PassSpec,
strict ConcolicConfig validation, CallBoundarySpec, orthogonal NodeKeySpec, and ConcolicSession."""

from __future__ import annotations

import gc
import struct
import weakref
from pathlib import Path

import pytest

import karyo
from karyo import (
    CallBoundarySpec,
    CallEffect,
    ConcolicBudgetSpec,
    ConcolicConfig,
    ConcolicIndirectSpec,
    ConcolicMemorySpec,
    ConcolicPostOptSpec,
    LiftedIR,
    NodeKeySpec,
    StateExpr,
    passes,
)
from test_concolic_soundness_and_effects import _build_pe64_with_load_config_cookie
from test_extracted_vm_regressions import _build_pe32_three_sections
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


def test_ir_instruction_predicate_flags_and_i128_const() -> None:
    """IRInstruction exposes predicate/flags and IRValue preserves >64-bit i128 const_int."""
    big_const = (1 << 100) + 0x123456789ABCDEF
    ir_text = f"""
define i128 @inspect_test(i64 %a, i64 %b, ptr %p, i128 %w) {{
entry:
  %c_eq = icmp eq i64 %a, %b
  %c_ult = icmp ult i64 %a, 100
  %add_f = add nuw nsw i64 %a, 1
  %or_f = or disjoint i64 %a, 1
  %div_f = udiv exact i64 %b, 2
  %gep_f = getelementptr inbounds i8, ptr %p, i64 8
  %wide = add i128 %w, {big_const}
  %sel = select i1 %c_eq, i64 %add_f, i64 %or_f
  %z = zext i64 %sel to i128
  %res = add i128 %wide, %z
  %drop = zext i1 %c_ult to i64
  %sum = add i64 %div_f, %drop
  %p_int = ptrtoint ptr %gep_f to i64
  %s2 = add i64 %sum, %p_int
  %z2 = zext i64 %s2 to i128
  %out = add i128 %res, %z2
  ret i128 %out
}}
"""
    ir = LiftedIR.from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    by_name = {ins.name: ins for ins in ir.instructions() if ins.name}

    assert by_name["%c_eq"].predicate == "eq"
    assert by_name["%c_ult"].predicate == "ult"
    assert by_name["%add_f"].predicate is None

    assert "nuw" in by_name["%add_f"].flags
    assert "nsw" in by_name["%add_f"].flags
    assert "disjoint" in by_name["%or_f"].flags
    assert "exact" in by_name["%div_f"].flags
    assert "inbounds" in by_name["%gep_f"].flags

    wide_ins = by_name["%wide"]
    assert wide_ins.bitwidth == 128
    const_ops = [op for op in wide_ins.operands if op.is_const]
    assert len(const_ops) == 1
    assert const_ops[0].bitwidth == 128
    assert const_ops[0].const_int == big_const


def test_ir_graph_queries_and_cache_invalidation() -> None:
    """ir.graph() provides O(1) def-use/CFG/SCC queries and invalidates on IR mutations."""
    ir_text = """
define i64 @graph_loop(i64 %n) {
entry:
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %acc = phi i64 [ 1, %entry ], [ %acc2, %body ]
  %cond = icmp ult i64 %i, %n
  br i1 %cond, label %body, label %exit

body:
  %acc2 = add i64 %acc, %i
  %next = add i64 %i, 1
  br label %header

exit:
  ret i64 %acc
}
"""
    ir = LiftedIR.from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    g1 = ir.graph()
    assert ir.graph() is g1
    assert g1.ir_version == ir._version

    hdr_bb = g1.block("header")
    assert hdr_bb is not None
    assert set(g1.preds("header")) == {"entry", "body"}
    assert set(g1.succs("header")) == {"body", "exit"}

    cond_ins = g1.def_of("%cond")
    assert cond_ins is not None and cond_ins.opcode == "icmp"
    assert g1.def_of("cond") == cond_ins

    i_ins = g1.def_of("%i")
    assert i_ins is not None
    i_users = {u.name for u in g1.users_of(i_ins)}
    assert {"%cond", "%acc2", "%next"}.issubset(i_users)

    cfg_sccs = g1.sccs("cfg")
    assert any({"header", "body"} == comp for comp in cfg_sccs)
    ssa_sccs = g1.sccs("ssa")
    assert any({"%i", "%next"} == comp for comp in ssa_sccs)
    assert any({"%acc", "%acc2"} == comp for comp in ssa_sccs)

    # Mutation via ir.edit() invalidates cached IRGraph
    br_term = hdr_bb.terminator
    assert br_term is not None
    with ir.edit() as tx:
        tx.fold_branch(br_term, False)

    g2 = ir.graph()
    assert g2 is not g1
    assert g2.ir_version == g1.ir_version + 1
    assert g2.succs("header") == ("exit",)

    # Mutation via run_passes() invalidates cached IRGraph
    ir.run_passes([passes.SimplifyCFG, passes.DCE])
    g3 = ir.graph()
    assert g3 is not g2
    assert g3.ir_version == g2.ir_version + 1
    assert g3.block("body") is None


def test_ir_transaction_batch_atomic_rollback_and_stale_guard() -> None:
    """ir.edit() batches mixed ops in one _version bump, rolls back atomically, and guards stale handles."""
    ir_text = """
define i64 @tx_test(i64 %x, i64 %y) {
entry:
  %c = icmp eq i64 %x, 123
  %dead_tmp = add i64 %x, 999
  %val = add i64 %y, 1
  %sym = add i64 %x, 2
  br i1 %c, label %then_bb, label %else_bb

then_bb:
  %t = add i64 %val, %sym
  ret i64 %t

else_bb:
  ret i64 0
}
"""
    ir = LiftedIR.from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    v0 = ir._version
    orig_text = ir.text

    g = ir.graph()
    c_ins = g.def_of("%c")
    dead_ins = g.def_of("%dead_tmp")
    val_ins = g.def_of("%val")
    sym_ins = g.def_of("%sym")
    br_ins = g.block("entry").terminator
    ret_else = g.block("else_bb").terminator
    assert all(x is not None for x in (c_ins, dead_ins, val_ins, sym_ins, br_ins, ret_else))

    # 1. Atomic rollback: queueing a valid op + an invalid op leaves IR and _version untouched
    with pytest.raises(RuntimeError):
        with ir.edit() as tx_bad:
            tx_bad.replace_const(val_ins, 42)
            tx_bad.fold_branch(ret_else, True)  # ret is not a conditional br
    assert ir._version == v0
    assert ir.text == orig_text

    # 2. Mixed batch in a single transaction bumps _version once
    with ir.edit() as tx:
        tx.fold_icmp(c_ins, True)
        tx.replace_const(val_ins, 42)
        tx.replace_symbol_addr(sym_ins, "ext_sym")
        tx.fold_branch(br_ins, True)
        tx.erase_if_dead(dead_ins)

    assert tx.applied == 5
    assert ir._version == v0 + 1
    ok, err = ir.verify()
    assert ok, err
    assert "%dead_tmp" not in ir.text
    assert "@ext_sym" in ir.text
    assert "42" in ir.text
    assert "icmp eq" not in ir.text
    assert "label %else_bb" not in ir.text.split("else_bb:")[0]

    # 3. Stale instruction handles from before the transaction are rejected
    with pytest.raises(RuntimeError, match="stale"):
        with ir.edit() as tx_stale:
            tx_stale.replace_const(val_ins, 7)


def test_parameterized_pass_specs_and_unknown_param_error() -> None:
    """Parameterized PassSpec tokens work in run_passes and unknown params raise an error."""
    cobra_p = passes.CoBRAMBA(
        verify_smt=True, max_vars=4, min_ast_size=3, total_timeout_ms=5000, max_exprs=100
    )
    scal_p = passes.ScalarizeAllocas(max_bytes=64)
    spec_p = passes.PathSpecialize(max_hops=8, max_iters=16)

    assert cobra_p.to_pipeline_token() == (
        "cobra_mba<verify_smt=1;max_vars=4;min_ast_size=3;total_timeout_ms=5000;max_exprs=100>"
    )
    assert scal_p.to_pipeline_token() == "scalarize_allocas<max_bytes=64>"
    assert spec_p.to_pipeline_token() == "path_specialize<max_hops=8;max_iters=16>"

    ir_text = """
define i64 @mba_and_alloca(i64 %x, i64 %y) {
entry:
  %buf = alloca [16 x i8], align 8
  store i64 %x, ptr %buf, align 8
  %lx = load i64, ptr %buf, align 8
  %x_and_y = and i64 %lx, %y
  %x_xor_y = xor i64 %lx, %y
  %twice = mul i64 %x_and_y, 2
  %sum = add i64 %x_xor_y, %twice
  ret i64 %sum
}
"""
    ir = LiftedIR.from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir.run_passes([scal_p, passes.SROA, passes.InstCombine, cobra_p, spec_p])
    ok, err = ir.verify()
    assert ok, err
    assert ir.metrics.alloca_count == 0
    assert "xor" not in ir.text

    with pytest.raises(RuntimeError):
        ir.run_passes("scalarize_allocas<bogus=1>")


def test_concolic_config_strict_validation_and_opt_levels(tmp_path: Path) -> None:
    """ConcolicConfig validates enum fields strictly and post_opt.level controls optimization."""
    with pytest.raises(ValueError, match="ConcolicPostOptSpec.level"):
        ConcolicConfig(post_opt=ConcolicPostOptSpec(level="typo")).to_dict()
    with pytest.raises(ValueError, match="initial_reg_policy"):
        ConcolicConfig(initial_reg_policy="bad").to_dict()
    with pytest.raises(ValueError, match="writable_image"):
        ConcolicConfig(memory=ConcolicMemorySpec(writable_image="bad")).to_dict()

    # MBA (rcx ^ rdx) + 2*(rcx & rdx) with a local stack spill
    code = (
        b"\x48\x83\xEC\x28"        # sub rsp, 0x28
        b"\x48\x89\x4C\x24\x10"    # mov [rsp+0x10], rcx
        b"\x48\x8B\x44\x24\x10"    # mov rax, [rsp+0x10]
        b"\x48\x31\xD0"            # xor rax, rdx
        b"\x48\x21\xD1"            # and rcx, rdx
        b"\x48\x8D\x04\x48"        # lea rax, [rax + rcx*2]
        b"\x48\x83\xC4\x28"        # add rsp, 0x28
        b"\xC3"                    # ret
    )
    pe_path = tmp_path / "opt_levels.exe"
    pe_path.write_bytes(build_pe64_three_sections(code + b"\xCC" * (0x200 - len(code)), b""))
    proj = karyo.create(pe_path, tmp_path / "opt_levels_ws")

    res_none = proj.explore_concolic(
        ConcolicConfig(entry_va=0x140001000, num_args=2, post_opt=ConcolicPostOptSpec(level="none"))
    )
    res_regs = proj.explore_concolic(
        ConcolicConfig(entry_va=0x140001000, num_args=2, post_opt=ConcolicPostOptSpec(level="regs_only"))
    )
    res_full = proj.explore_concolic(
        ConcolicConfig(entry_va=0x140001000, num_args=2, post_opt=ConcolicPostOptSpec(level="full"))
    )

    for r in (res_none, res_regs, res_full):
        assert r.ir.verify()[0]

    # Direct-SSA lifting emits zero register/stack allocas on a pure spill/reload MBA snippet,
    # while `regs_only` collapses the entry->bb trampoline without running MBA simplification
    # and `full` simplifies `(rcx ^ rdx) + 2*(rcx & rdx)` to `rcx + rdx`.
    assert res_none.ir.metrics.alloca_count == 0
    assert res_none.ir.metrics.block_count > res_regs.ir.metrics.block_count
    assert "xor i64" in res_regs.ir.text
    assert "xor" not in res_full.ir.text
    assert "add i64" in res_full.ir.text


def test_call_boundary_callee_effects_and_toggles(tmp_path: Path) -> None:
    """CallBoundarySpec.callee_effects (CallEffect and tuple shorthand), auto_noop_security_cookie,
    and speculative_indirect_tail_calls all live on CallBoundarySpec."""
    # 1. x86-32 callee_effects: CallEffect + (name, arity) + (name, arity, pop)
    text32 = bytearray(b"\xCC" * 0x400)
    c32 = bytearray()
    c32 += b"\x55\x89\xE5"                    # push ebp; mov ebp, esp
    c32 += b"\x6A\x01"                        # push 1
    c32 += b"\xE8" + struct.pack("<i", 0x100 - (len(c32) + 5))  # call 0x401100 (CallEffect stdcall pop=4)
    c32 += b"\x6A\x03\x6A\x02"                # push 3; push 2
    c32 += b"\xE8" + struct.pack("<i", 0x120 - (len(c32) + 5))  # call 0x401120 (2-tuple cdecl)
    c32 += b"\x83\xC4\x08"                    # add esp, 8
    c32 += b"\x6A\x05\x6A\x04"                # push 5; push 4
    c32 += b"\xE8" + struct.pack("<i", 0x140 - (len(c32) + 5))  # call 0x401140 (3-tuple stdcall pop=8)
    c32 += b"\x89\xE0\x29\xE8\x5D\xC3"        # mov eax, esp; sub eax, ebp; pop ebp; ret
    text32[0 : len(c32)] = c32
    text32[0x100:0x103] = b"\xC2\x04\x00"
    text32[0x120:0x121] = b"\xC3"
    text32[0x140:0x143] = b"\xC2\x08\x00"

    pe32 = tmp_path / "callee_eff32.exe"
    pe32.write_bytes(_build_pe32_three_sections(bytes(text32)))
    p32 = karyo.create(pe32, tmp_path / "callee_eff32_ws")
    res32 = p32.explore_concolic(
        ConcolicConfig(
            entry_va=0x401000,
            call_boundary=CallBoundarySpec(
                internal_ranges=[(0x401000, 0x401080)],
                external_ranges=[(0x401100, 0x401200)],
                callee_effects={
                    0x401100: CallEffect(
                        symbol_name="eff_std1", arity=1, calling_conv="stdcall", stdcall_pop_bytes=4
                    ),
                    0x401120: ("tup2_cdecl", 2),
                    0x401140: ("tup3_std2", 2, 8),
                },
            ),
        )
    )
    assert res32.ir.verify()[0]
    assert "x86_stdcallcc i32 @eff_std1(i32 1)" in res32.ir.text
    assert "call i32 @tup2_cdecl(i32 2, i32 3)" in res32.ir.text
    assert "x86_stdcallcc i32 @tup3_std2(i32 4, i32 5)" in res32.ir.text
    assert "ret i32 0" in res32.ir.text

    # 2. auto_noop_security_cookie on CallBoundarySpec
    sec_text = bytearray()
    sec_text += b"\x48\x83\xEC\x28\x48\x8D\x04\x11\xB9\x78\x56\x34\x12"
    sec_text += b"\xE8" + struct.pack("<i", 0x100 - (len(sec_text) + 5))
    sec_text += b"\x48\x83\xC4\x28\xC3"
    sec_text += b"\xCC" * (0x100 - len(sec_text))
    disp = 0x140003000 - (0x140001100 + 7)
    sec_text += b"\x48\x3B\x0D" + struct.pack("<i", disp) + b"\x75\x01\xC3\xCD\x29"
    pe_cookie = tmp_path / "cb_cookie.exe"
    pe_cookie.write_bytes(_build_pe64_with_load_config_cookie(bytes(sec_text)))
    p_cookie = karyo.create(pe_cookie, tmp_path / "cb_cookie_ws")

    r_cookie_on = p_cookie.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            call_boundary=CallBoundarySpec(
                entry_end_va=0x140001040,
                external_ranges=[(0x140001100, 0x140001120)],
                auto_noop_security_cookie=True,
            ),
        )
    )
    r_cookie_off = p_cookie.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            call_boundary=CallBoundarySpec(
                entry_end_va=0x140001040,
                external_ranges=[(0x140001100, 0x140001120)],
                auto_noop_security_cookie=False,
            ),
        )
    )
    assert "__karyo_va_140001100" not in r_cookie_on.ir.text
    assert "__karyo_va_140001100" in r_cookie_off.ir.text

    # 3. speculative_indirect_tail_calls on CallBoundarySpec
    p_tail = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, b"\xFF\xE1", tmp_path / "cb_tail_ws")
    r_spec = p_tail.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            call_boundary=CallBoundarySpec(speculative_indirect_tail_calls=True),
        )
    )
    r_nospec = p_tail.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            call_boundary=CallBoundarySpec(speculative_indirect_tail_calls=False),
        )
    )
    assert r_spec.jump_indirect_sites[0].xfer_kind == "tail_call"
    assert r_nospec.jump_indirect_sites[0].xfer_kind == "jmp"


def test_orthogonal_node_key_dispatcher_ranges_and_key_exprs(tmp_path: Path) -> None:
    """key_exprs distinguishes states even inside dispatcher_ranges with dispatcher_stack_window > 0."""
    # 0x140001000:
    #   test cl, 1              ; F6 C1 01          (3B -> 0x140001003)
    #   jz .b                   ; 74 0B             (2B -> 0x140001005, target 0x140001010)
    #   mov r8d, 1              ; 41 B8 01 00 00 00 (6B -> 0x14000100B)
    #   jmp .disp               ; EB 13             (2B -> 0x14000100D, target 0x140001020)
    # .b (0x140001010):
    #   mov r8d, 2              ; 41 B8 02 00 00 00 (6B -> 0x140001016)
    #   jmp .disp               ; EB 08             (2B -> 0x140001018, target 0x140001020)
    # .disp (0x140001020):      <-- inside dispatcher_ranges!
    #   mov eax, r8d            ; 44 89 C0
    #   ret                     ; C3
    code = bytearray(b"\xCC" * 0x40)
    code[0x00:0x0D] = b"\xF6\xC1\x01\x74\x0B\x41\xB8\x01\x00\x00\x00\xEB\x13"
    code[0x10:0x18] = b"\x41\xB8\x02\x00\x00\x00\xEB\x08"
    code[0x20:0x24] = b"\x44\x89\xC0\xC3"
    disp_va = 0x140001020
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, bytes(code), tmp_path / "orth_nk_ws")

    res_no_expr = proj.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            budgets=ConcolicBudgetSpec(max_node_splits=0),
            node_key=NodeKeySpec(
                dispatcher_ranges=[(0x140001020, 0x140001040)],
                dispatcher_stack_window=16,
                hash_call_stack=True,
                key_exprs=[],
            ),
        )
    )
    res_with_expr = proj.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            budgets=ConcolicBudgetSpec(max_node_splits=0),
            node_key=NodeKeySpec(
                dispatcher_ranges=[(0x140001020, 0x140001040)],
                dispatcher_stack_window=16,
                hash_call_stack=True,
                key_exprs=[StateExpr.reg("r8")],
            ),
        )
    )
    places_no = [p for p in res_no_expr.places if p.addr == disp_va]
    places_with = [p for p in res_with_expr.places if p.addr == disp_va]
    assert len(places_no) == 1
    assert res_no_expr.merge_widens >= 1
    assert len(places_with) == 2
    assert places_with[0].state_hash != places_with[1].state_hash
    assert res_with_expr.merge_widens == 0
    assert res_with_expr.split_cap_hits == 0


def test_concolic_session_lifecycle_and_callback_preservation(tmp_path: Path) -> None:
    """ConcolicSession transitions consumed False -> True, rejects double-resume, and preserves callbacks."""
    text = bytearray(b"\xCC" * 0x200)
    # 0x140001000: jmp rcx (FF E1)
    text[0x00:0x02] = b"\xFF\xE1"
    # 0x140001040: sub rsp, 0x28; call 0x140001100; add rsp, 0x28; ret
    text[0x40:0x51] = b"\x48\x83\xEC\x28\xE8" + struct.pack("<i", 0x100 - 0x49) + b"\x48\x83\xC4\x28\xC3"
    # 0x140001100: xor eax, eax; ret
    text[0x100:0x103] = b"\x31\xC0\xC3"

    pe_path = tmp_path / "sess_cb.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x200))
    proj = karyo.create(pe_path, tmp_path / "sess_cb_ws", discover_functions=False)

    key_calls: list[int] = []
    ext_calls: list[int] = []

    def on_key(_st: karyo.ConcolicStateProxy, next_va: int, h: int) -> int:
        key_calls.append(next_va)
        return h

    def on_call(_st: karyo.ConcolicStateProxy, target_va: int):
        ext_calls.append(target_va)
        if target_va == 0x140001100:
            return CallEffect(symbol_name="resumed_ext_cb", arity=0)
        return None

    cfg = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        node_key=NodeKeySpec(custom_key_fn=on_key),
        call_boundary=CallBoundarySpec(
            internal_ranges=[(0x140001000, 0x140001080)],
            external_ranges=[(0x140001100, 0x140001200)],
            speculative_indirect_tail_calls=False,
            custom_call_fn=on_call,
        ),
    )
    res1 = proj.explore_concolic(cfg)
    assert res1.session is not None
    assert res1.session.consumed is False
    assert len(res1.jump_indirect_sites) == 1
    sid = res1.jump_indirect_sites[0].site_id

    key_count_before = len(key_calls)
    assert len(ext_calls) == 0

    # Drop Python config reference and trigger GC before resuming with config=None.
    del cfg
    gc.collect()
    res2 = res1.resume(site_targets={sid: [0x140001040]})
    assert res1.session.consumed is True
    assert res2.session is not None and res2.session.consumed is False
    assert res2.ir.verify()[0]
    assert "@resumed_ext_cb" in res2.ir.text
    assert 0x140001100 in ext_calls
    assert len(key_calls) > key_count_before

    with pytest.raises(ValueError, match="consumed"):
        res1.resume(site_targets={sid: [0x140001040]})
    with pytest.raises(ValueError, match="consumed"):
        res1.session.resume(site_targets={sid: [0x140001040]})

    # Cross-language callback cycle check: an object holding both its own callback and `res` must be GC-collectable.
    class _Holder:
        def __init__(self) -> None:
            self.res = None

        def on_key(self, _st: karyo.ConcolicStateProxy, _next_va: int, h: int) -> int:
            return h

        def on_call(self, _st: karyo.ConcolicStateProxy, _target_va: int):
            return None

    holder = _Holder()
    wr = weakref.ref(holder)
    holder.res = proj.explore_concolic(
        ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            node_key=NodeKeySpec(custom_key_fn=holder.on_key),
            call_boundary=CallBoundarySpec(custom_call_fn=holder.on_call),
        )
    )
    del holder
    gc.collect()
    assert wr() is None, "ConcolicSession retained an uncollectable reference cycle to Python callback!"


def test_lifted_ir_verbs_do_not_bump_version_on_false() -> None:
    ir_text = """
define i64 @sub_140001000(ptr addrspace(1) %p) {
entry:
  %v = load volatile i64, ptr addrspace(1) %p
  ret i64 %v
}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    g0 = ir.graph()
    ld = next(i for i in g0.instructions() if i.opcode == "load")
    v0 = ir._version
    assert ir.fold_load_const(ld, 42) is False
    assert ir._version == v0
    assert ir.graph() is g0


def test_emulate_input_case_avoids_scratch_collision_with_mem_and_matches_verify(tmp_path: Path) -> None:
    # movzx eax, byte ptr [rcx]; mov edx, 0x60000000; add eax, dword ptr [rdx]; ret
    code = b"\x0F\xB6\x01\xBA\x00\x00\x00\x60\x03\x02\xC3"
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "scratch_py")
    ic = karyo.InputCase(args=[b"\x41"], mem={0x60000000: b"\x10\x00\x00\x00"})
    res = proj.emulate(0x140001000, input_case=ic)
    assert res.halted_cleanly, res.error
    assert res.final_regs["rax"] == 0x51


def test_concolic_config_nested_subspecs_and_no_flat_kwargs(tmp_path: Path) -> None:
    cfg = ConcolicConfig(
        entry_va=0x140001000,
        memory=ConcolicMemorySpec(writable_image="unknown", symbolic_store_invalidates_writable=True),
        budgets=ConcolicBudgetSpec(max_nodes=500, max_node_revisits=8),
        indirect=ConcolicIndirectSpec(finite_domain=False, max_rounds=4, use_smt=True, smt_max_blocks=64),
        post_opt=ConcolicPostOptSpec(level="regs_only", run_cobra_mba=False),
    )
    d = cfg.to_dict()
    assert d["memory"]["writable_image_unknown"] is True
    assert d["budgets"]["max_nodes"] == 500
    assert d["indirect"]["use_smt"] is True
    assert d["post_opt"]["level"] == "regs_only"

    for bad_kw in [
        {"max_nodes": 100},
        {"opt_level": "none"},
        {"writable_image": "unknown"},
        {"arenas": []},
        {"resolve_indirect_smt": True},
    ]:
        with pytest.raises(TypeError):
            ConcolicConfig(**bad_kw)  # type: ignore[arg-type]


def test_lifted_ir_external_call_targets_ignores_comments_and_uncalled_decls() -> None:
    ir_text = """
; comment mentioning @__karyo_va_140009999(i64 0)
declare i64 @__karyo_va_140008888()
declare i64 @__karyo_va_140002000(i64, i64, i64, i64)
declare i64 @custom_api()

define i64 @sub_140001000(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %a = call i64 @__karyo_va_140002000(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9)
  %b = call i64 @custom_api()
  %s = add i64 %a, %b
  ret i64 %s
}

!karyo.extern_syms = !{!0}
!0 = !{!"custom_api", i64 5368721408}
"""
    ir = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    assert ir.external_call_targets == [0x140002000, 0x140003000]
    assert 0x140009999 not in ir.external_call_targets
    assert 0x140008888 not in ir.external_call_targets


def test_lifted_ir_apply_pass_preserves_image_bounds_and_arch(tmp_path: Path) -> None:
    proj = karyo.from_raw_code("x86", 0x00400000, 0x00401000, b"\xB8\x2A\x00\x00\x00\xC3", tmp_path / "ap_x86")
    ir = proj.func(0x00401000).lift()
    bounds_before = ir.image_bounds
    assert bounds_before[1] > bounds_before[0]
    assert bounds_before[0] == 0x00400000

    # Detach project handle and strip !karyo.image_bounds in custom transform; native state must persist.
    ir._project = None

    def stripped(txt: str) -> str:
        return "\n".join(ln for ln in txt.splitlines() if "!karyo.image_bounds" not in ln)

    ir.apply_pass(stripped)
    assert ir.image_bounds == bounds_before
    assert "i386-pc-windows-msvc" in ir.text


def test_input_case_compare_regs_and_auto_buffer_comparison(tmp_path: Path) -> None:
    """InputCase.compare_regs checks secondary registers (edx) and mutable byte buffers."""
    pe32 = _build_pe32_three_sections(
        b"\x8B\x44\x24\x04\xC6\x00\x41\xB8\x01\x00\x00\x00\xBA\x02\x00\x00\x00\xC3"
    )
    exe = tmp_path / "buf_and_edx.exe"
    exe.write_bytes(pe32)
    proj = karyo.create(exe, tmp_path / "ws", discover_functions=False)
    fn = proj.func(0x00401000)

    # Candidate returns matching eax=1 but mismatches on edx=9.
    cand_edx_bad = LiftedIR.from_ir(
        'define i32 @sub_401000(ptr %p) {\nentry:\n  store i8 65, ptr %p\n  ret i32 1\n}\n',
        arch="x86",
        entry_va=0x00401000,
    )
    diff_edx = fn.verify_by_emulation(
        inputs=[karyo.InputCase(args=[b"abcd"], compare_regs=["edx"])],
        candidate=cand_edx_bad,
    )
    assert not diff_edx.passed
    assert diff_edx.results[0].status == "ret_mismatch"

    # Candidate matches eax=1 & edx=2, but writes 0x42 ('B') instead of 0x41 ('A') to arg buffer.
    cand_buf_bad = LiftedIR.from_ir(
        'define i64 @sub_401000(ptr %p) {\nentry:\n  store i8 66, ptr %p\n  ret i64 8589934593\n}\n',
        arch="x86",
        entry_va=0x00401000,
    )
    diff_buf = fn.verify_by_emulation(
        inputs=[karyo.InputCase(args=[b"abcd"])],
        candidate=cand_buf_bad,
    )
    assert not diff_buf.passed
    assert diff_buf.results[0].status == "mem_mismatch"

    # Exact match: eax=1, edx=2 (i64 8589934593), and *p == 'A' (65).
    cand_ok = LiftedIR.from_ir(
        'define i64 @sub_401000(ptr %p) {\nentry:\n  store i8 65, ptr %p\n  ret i64 8589934593\n}\n',
        arch="x86",
        entry_va=0x00401000,
    )
    diff_ok = fn.verify_by_emulation(
        inputs=[karyo.InputCase(args=[b"abcd"])],
        candidate=cand_ok,
    )
    assert diff_ok.passed
    assert diff_ok.results[0].status == "match"


def test_nanobind_edge_cases_equality_negative_consts_lossy_utf8_and_callbacks(
    tmp_path: Path,
) -> None:
    """Verify IRMetrics equality/hash/from_dict kwargs, negative masked IR constants,
    lossy UTF-8 IR block/extern names, non-sequence iterables, bool rejection, and
    clean callback SystemExit unwinding."""
    # 1. IRMetrics equality, hashing, cross-type comparison, and keyword from_dict
    m1 = karyo.IRMetrics(1, 2, 3, 4, 5, 6, 7)
    m2 = karyo.IRMetrics.from_dict(d=m1.to_dict())
    assert m1 == m2
    assert not (m1 != m2)
    assert hash(m1) == hash(m2)
    assert m2 in {m1}
    assert (m1 == None) is False  # noqa: E711
    assert (m1 != None) is True  # noqa: E711
    assert (m1 == "not-metrics") is False

    # 2. Negative integer masking in fold_load_const, replace_uses_with_const, IRTransaction, StateExpr
    assert karyo.StateExpr("const", -1).imm == 0xFFFFFFFFFFFFFFFF
    ir_neg = karyo.module_from_ir(
        """
define i64 @neg_consts(ptr addrspace(1) %p, i64 %x) {
entry:
  %ld = load i64, ptr addrspace(1) %p, align 8
  %a = add i64 %ld, %x
  %b = xor i64 %a, %x
  ret i64 %b
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    ld = next(i for i in ir_neg.instructions() if i.opcode == "load")
    assert ir_neg.fold_load_const(ld, -1) is True
    add_i = next(i for i in ir_neg.instructions() if i.opcode == "add")
    assert ir_neg.replace_uses_with_const(add_i, -2) is True
    xor_i = next(i for i in ir_neg.instructions() if i.opcode == "xor")
    with ir_neg.edit() as tx:
        tx.replace_const(xor_i, -3)
    assert tx.applied == 1
    assert "ret i64 -3" in ir_neg.text

    # 3. Lossy UTF-8 on IR block preds/succs and !karyo.extern_syms
    ir_nonutf8 = karyo.module_from_ir(
        """
declare i64 @"ext_\\FF"()
define i64 @sub_140001000() {
"entry_\\FF":
  br label %"bb_\\FE"
"bb_\\FE":
  %v = call i64 @"ext_\\FF"()
  ret i64 %v
}
!karyo.extern_syms = !{!0}
!0 = !{!"ext_\\FF", i64 5368721408}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    blks = ir_nonutf8.blocks
    assert len(blks) == 2
    assert "\ufffd" in blks[0].name
    assert blks[0].succs == (blks[1].name,)
    assert blks[1].preds == (blks[0].name,)
    esyms = ir_nonutf8.extern_symbols
    assert any("\ufffd" in k and v == 5368721408 for k, v in esyms.items())

    # 4. Set/generator iterables in ConcolicConfig, bool rejection in force_succ, and SystemExit in callback
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, b"\x48\x89\xC8\xC3", tmp_path / "nb_edge_ws")
    cfg_iter = ConcolicConfig(
        entry_va=0x140001000,
        symbolic_regs={"rcx"},  # type: ignore[arg-type]
        memory=ConcolicMemorySpec(
            arenas=(a for a in [karyo.MemoryArena("a0", 0x140003000, 0x40)]),  # type: ignore[arg-type]
        ),
    )
    res_iter = proj.explore_concolic(cfg_iter)
    assert res_iter.ir.verify()[0]

    cfg_bool_fs = ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=CallBoundarySpec(force_succ={0x140001000: True}),  # type: ignore[dict-item]
    )
    with pytest.raises(TypeError):
        proj.explore_concolic(cfg_bool_fs)

    def _raise_system_exit(_st: karyo.ConcolicStateProxy, _va: int, _h: int) -> int:
        raise SystemExit(42)

    cfg_sysexit = ConcolicConfig(
        entry_va=0x140001000,
        node_key=NodeKeySpec(custom_key_fn=_raise_system_exit),
    )
    with pytest.raises(RuntimeError, match="custom_key_fn"):
        proj.explore_concolic(cfg_sysexit)


def test_iat_callee_effects_pe64_and_pe32_thunks_and_patch_linking(tmp_path: Path) -> None:
    """Project.iat_callee_effects covers synthetic stub_vas and Zydis-verified jmp [iat] thunks on PE64 & PE32."""
    # --- PE64 ---
    text64 = bytearray(b"\xCC" * 0x200)
    base_pe64 = tmp_path / "iat_base64.exe"
    base_pe64.write_bytes(build_pe64_three_sections(bytes(text64), b"\x00" * 64, b"\x00" * 0x100))
    p0 = karyo.create(base_pe64, tmp_path / "ws_iat_b64", discover_functions=False)
    pe64_with_iat = tmp_path / "iat_with_imports64.exe"
    p0.patch_binary(
        pe64_with_iat,
        functions=[],
        add_imports={"KERNEL32.dll": ["VirtualAlloc", "ExitProcess"]},
    )

    p1 = karyo.create(pe64_with_iat, tmp_path / "ws_iat_p64", discover_functions=False)
    imps = {imp["name"]: imp for imp in p1.imports}
    assert "VirtualAlloc" in imps and "ExitProcess" in imps
    assert imps["VirtualAlloc"]["stub_va"] != 0
    assert imps["ExitProcess"]["stub_va"] != imps["VirtualAlloc"]["stub_va"]

    # Place a PE64 `jmp qword ptr [rip + disp32]` thunk at 0x140001080 -> VirtualAlloc IAT slot
    # and a caller function at 0x140001000: sub rsp, 0x28; call 0x140001080; add rsp, 0x28; ret.
    thunk_va = 0x140001080
    va_iat = imps["VirtualAlloc"]["iat_va"]
    disp32 = va_iat - (thunk_va + 6)
    thunk_bytes = b"\xFF\x25" + struct.pack("<i", disp32)
    caller_bytes = b"\x48\x83\xEC\x28\xE8" + struct.pack("<i", thunk_va - (0x140001000 + 9)) + b"\x48\x83\xC4\x28\xC3"

    ov64 = p1.overlay
    ov64.add_const(0x140001000, caller_bytes, label="caller64")
    ov64.add_const(thunk_va, thunk_bytes, label="iat_thunk64")

    effects64 = p1.iat_callee_effects(arities={"VirtualAlloc": 4}, overlay=ov64)
    assert imps["VirtualAlloc"]["stub_va"] in effects64
    assert thunk_va in effects64
    assert effects64[thunk_va].symbol_name == "__karyo_iat_VirtualAlloc"
    assert effects64[thunk_va].arity == 4
    assert effects64[imps["ExitProcess"]["stub_va"]].is_noreturn is True

    # Explore caller using `callee_effects=effects64`, commit IR, and link via `patch_binary`!
    cfg64 = ConcolicConfig(
        entry_va=0x140001000,
        func_name="call_valloc_thunk",
        num_args=4,
        call_boundary=CallBoundarySpec(callee_effects=effects64),
    )
    res64 = p1.explore_concolic(cfg64, overlay=ov64)
    assert res64.ir.verify()[0]
    assert "@__karyo_iat_VirtualAlloc" in res64.ir.text
    with p1.experiment("link_iat_thunk") as exp:
        fn64 = p1.add_function(0x140001000, name="call_valloc_thunk")
        fn64.replace_ir(res64.ir)
        exp.commit("Linked IAT thunk call")
    patched64 = tmp_path / "iat_patched64.exe"
    rep64 = p1.patch_binary(patched64, functions=[0x140001000])
    assert rep64.functions and patched64.is_file()

    # --- PE32 ---
    text32 = bytearray(b"\xCC" * 0x200)
    base_pe32 = tmp_path / "iat_base32.exe"
    base_pe32.write_bytes(_build_pe32_three_sections(bytes(text32), b"\x00" * 64, b"\x00" * 0x100))
    p32_0 = karyo.create(base_pe32, tmp_path / "ws_iat_b32", discover_functions=False)
    pe32_with_iat = tmp_path / "iat_with_imports32.exe"
    p32_0.patch_binary(
        pe32_with_iat,
        functions=[],
        add_imports={"KERNEL32.dll": ["VirtualAlloc", "ExitProcess"]},
    )
    p32 = karyo.create(pe32_with_iat, tmp_path / "ws_iat_p32", discover_functions=False)
    imps32 = {imp["name"]: imp for imp in p32.imports}
    thunk32_va = 0x401080
    ov32 = p32.overlay
    ov32.add_const(thunk32_va, b"\xFF\x25" + struct.pack("<I", imps32["VirtualAlloc"]["iat_va"]), label="iat_thunk32")

    effects32 = p32.iat_callee_effects(overlay=ov32)
    assert thunk32_va in effects32
    assert effects32[thunk32_va].symbol_name == "__karyo_iat_VirtualAlloc"
    assert effects32[thunk32_va].stdcall_pop_bytes == 16
    assert effects32[imps32["ExitProcess"]["stub_va"]].is_noreturn is True


def test_strip_dead_timing_defer_vas_and_graph_site_inst(tmp_path: Path) -> None:
    """Tests ir.strip_dead_timing(), passes.StripDeadTiming, CallBoundarySpec.defer_vas, and IRGraph.site_inst()."""
    # 1. strip_dead_timing via direct method and PassSpec
    ir_txt = """
declare i64 @karyo.x86.rdtsc()
declare { i32, i32, i32, i32 } @karyo.x86.cpuid(i32, i32)

define i64 @sub_140001000(i32 %x) {
entry:
  %dead = call i64 @karyo.x86.rdtsc()
  %dc = call { i32, i32, i32, i32 } @karyo.x86.cpuid(i32 %x, i32 0)
  %d0 = extractvalue { i32, i32, i32, i32 } %dc, 0
  %live = call i64 @karyo.x86.rdtsc()
  ret i64 %live
}
"""
    ir1 = karyo.module_from_ir(ir_txt, arch="x86_64", entry_va=0x140001000)
    assert ir1.strip_dead_timing() == 2
    assert ir1.verify()[0]
    assert "karyo.x86.cpuid" not in ir1.text
    assert ir1.text.count("call i64 @karyo.x86.rdtsc()") == 1

    ir2 = karyo.module_from_ir(ir_txt, arch="x86_64", entry_va=0x140001000)
    ir2.run_passes([passes.StripDeadTiming])
    assert ir2.verify()[0]
    assert "karyo.x86.cpuid" not in ir2.text
    assert ir2.text.count("call i64 @karyo.x86.rdtsc()") == 1

    # 2. CallBoundarySpec.defer_vas + IRGraph.site_inst(site_id) + resume(site_targets=...)
    text = bytearray(b"\xCC" * 0x100)
    # 0x140001000: jmp 0x140001040 (EB 3E)
    text[0x00:0x02] = b"\xEB\x3E"
    # 0x140001040: mov eax, 77; ret
    text[0x40:0x46] = b"\xB8\x4D\x00\x00\x00\xC3"
    pe_path = tmp_path / "defer_site_inst.exe"
    pe_path.write_bytes(build_pe64_three_sections(bytes(text), b"\x00" * 64, b"\x00" * 0x100))
    proj = karyo.create(pe_path, tmp_path / "ws_defer_si", discover_functions=False)

    cfg = ConcolicConfig(
        entry_va=0x140001000,
        call_boundary=CallBoundarySpec(defer_vas={0x140001040}),
        indirect=ConcolicIndirectSpec(finite_domain=True, use_smt=True),
    )
    assert cfg.to_dict()["call_boundary"]["defer_vas"] == [0x140001040]
    res1 = proj.explore_concolic(cfg)
    assert res1.vm_exits == 0
    assert len(res1.jump_indirect_sites) == 1
    site = res1.jump_indirect_sites[0]
    assert site.target_kind == "deferred"

    g = res1.ir.graph()
    ins = g.site_inst(site.site_id)
    assert ins is not None
    assert ins.is_karyo_indirect_br()
    assert ins.operands[0].const_int == 0x140001040
    assert ins.operands[2].const_int == site.site_id
    assert g.site_inst(site.site_id + 999) is None

    res2 = res1.resume(site_targets={site.site_id: [0x140001040]})
    assert res2.vm_exits == 1
    assert not res2.jump_indirect_sites
    assert "ret i64 77" in res2.ir.text

    # 3. Single-pass generator in CallBoundarySpec.defer_vas must survive explore_concolic -> resume()
    text_gen = bytearray(b"\xCC" * 0x100)
    # 0x140001000: test rcx, rcx; jz 0x140001010; jmp 0x140001040
    text_gen[0x00:0x07] = b"\x48\x85\xC9\x74\x0B\xEB\x39"
    # 0x140001010: jmp 0x140001060
    text_gen[0x10:0x12] = b"\xEB\x4E"
    text_gen[0x40:0x46] = b"\xB8\x0B\x00\x00\x00\xC3"
    text_gen[0x60:0x66] = b"\xB8\x16\x00\x00\x00\xC3"
    pe_gen = tmp_path / "defer_gen.exe"
    pe_gen.write_bytes(build_pe64_three_sections(bytes(text_gen), b"\x00" * 64, b"\x00" * 0x100))
    proj_gen = karyo.create(pe_gen, tmp_path / "ws_defer_gen", discover_functions=False)

    cfg_gen = ConcolicConfig(
        entry_va=0x140001000,
        num_args=1,
        call_boundary=CallBoundarySpec(defer_vas=(v for v in [0x140001040, 0x140001060])),
    )
    g_res1 = proj_gen.explore_concolic(cfg_gen)
    assert len(g_res1.jump_indirect_sites) == 2
    sid_40 = next(s.site_id for s in g_res1.jump_indirect_sites if s.insn_va == 0x140001005)
    g_res2 = g_res1.resume(site_targets={sid_40: [0x140001040]})
    assert g_res2.vm_exits == 1
    assert len(g_res2.jump_indirect_sites) == 1
    assert g_res2.jump_indirect_sites[0].target_kind == "deferred"
    assert g_res2.jump_indirect_sites[0].insn_va == 0x140001010


def test_concrete_tsc_cpuid_explorer_emulate_and_verify(tmp_path: Path) -> None:
    """Tests concrete_tsc (rdtsc/rdtscp), concrete_cpuid (leaf + subleaf), resume(config=...),
    Project/Function.emulate(..., cpuid=...), and verify_by_emulation(..., cpuid=...)."""
    # push rbx; mov eax, 7; xor ecx, ecx; cpuid; mov r8d, ebx;
    # mov eax, 7; mov ecx, 1; cpuid; add eax, r8d;
    # mov r9d, eax; mov eax, 1; cpuid; add eax, r9d; pop rbx; ret
    code = bytes([
        0x53,
        0xB8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xC9, 0x0F, 0xA2, 0x41, 0x89, 0xD8,
        0xB8, 0x07, 0x00, 0x00, 0x00, 0xB9, 0x01, 0x00, 0x00, 0x00, 0x0F, 0xA2, 0x44, 0x01, 0xC0,
        0x41, 0x89, 0xC1, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0xA2, 0x44, 0x01, 0xC8,
        0x5B, 0xC3,
    ])
    pe_path = tmp_path / "cpuid_e2e.exe"
    pe_path.write_bytes(build_pe64_three_sections(code, b"\x00" * 64, b"\x00" * 0x100))
    proj = karyo.create(pe_path, tmp_path / "ws_cpuid_e2e", discover_functions=False)
    fn = proj.add_function(0x140001000, name="cpuid_e2e")

    cpuid_map = {
        (7, 0): (0, 0x1000, 0, 0),
        (7, 1): (0x0200, 0, 0, 0),
        1: (0x0034, 0, 0, 0),
    }

    # Project.emulate and Function.emulate both apply leaf + subleaf overrides.
    e1 = proj.emulate(0x140001000, cpuid=cpuid_map)
    assert e1.halted_cleanly and e1.final_regs["rax"] == 0x1234
    e2 = fn.emulate(cpuid=cpuid_map)
    assert e2.halted_cleanly and e2.final_regs["rax"] == 0x1234

    # ConcolicConfig with concrete_cpuid folds to ret i64 0x1234 (4660).
    cfg = ConcolicConfig(entry_va=0x140001000, func_name="cpuid_e2e", num_args=0, concrete_cpuid=cpuid_map)
    assert cfg.to_dict()["concrete_cpuid"][(7, 0)] == (0, 0x1000, 0, 0)
    res = proj.explore_concolic(cfg)
    assert res.ir.verify()[0]
    assert "karyo.x86.cpuid" not in res.ir.text
    assert "ret i64 4660" in res.ir.text

    # verify_by_emulation passes with matching cpuid and fails with mismatched cpuid.
    v_ok = fn.verify_by_emulation(candidate=res.ir, inputs=[karyo.InputCase()], cpuid=cpuid_map)
    assert v_ok.passed, v_ok.reason
    with proj.experiment("cpuid_verify") as exp:
        fn.replace_ir(res.ir)
        v_exp = exp.verify_by_emulation(fn, inputs=[karyo.InputCase()], cpuid=cpuid_map)
        assert v_exp.passed, v_exp.reason
        exp.rollback()

    v_bad = fn.verify_by_emulation(
        candidate=res.ir,
        inputs=[karyo.InputCase()],
        cpuid={1: (0x9999, 0, 0, 0), (7, 0): (0, 0, 0, 0), (7, 1): (0, 0, 0, 0)},
    )
    assert not v_bad.passed

    # Input validation on malformed cpuid dicts.
    with pytest.raises(ValueError):
        proj.emulate(0x140001000, cpuid={1: (1, 2, 3)})
    with pytest.raises(ValueError):
        proj.emulate(0x140001000, cpuid={(1, 2, 3): (0, 0, 0, 0)})
    with pytest.raises(ValueError):
        ConcolicConfig(concrete_cpuid={(1, 2, 3): (0, 0, 0, 0)}).to_dict()  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        proj.emulate(0x140001000, cpuid={True: (0, 0, 0, 0)})
    with pytest.raises(TypeError):
        proj.emulate(0x140001000, cpuid={(True, 0): (0, 0, 0, 0)})
    with pytest.raises(TypeError):
        proj.emulate(0x140001000, cpuid={1: (True, 0, 0, 0)})
    with pytest.raises(TypeError):
        proj.emulate(0x140001000, cpuid={1: bytearray(4)})
    with pytest.raises(TypeError):
        proj.emulate(0x140001000, cpuid={-1: (0, 0, 0, 0)})
    with pytest.raises(TypeError):
        proj.emulate(0x140001000, cpuid={1 << 32: (0, 0, 0, 0)})
    with pytest.raises(TypeError):
        proj.emulate(0x140001000, cpuid=[1, 2, 3])


def test_generated_win32_abi_db_and_unknown_api_diagnostics(tmp_path: Path) -> None:
    """Verify generated Win32/WDK/CRT ABI lookup and actionable UserWarning/unknown_apis diagnostics."""
    import warnings

    # 1. Direct Python lookup over generated Win32/WDK/NTDLL/CRT table.
    ver_mask = karyo.lookup_win32_api("VerSetConditionMask")
    assert ver_mask is not None
    assert ver_mask.num_args == 3 and ver_mask.x86_stdcall_pop_bytes == 16 and not ver_mask.is_noreturn

    stall = karyo.lookup_win32_api("KeStallExecutionProcessor")
    assert stall is not None and stall.num_args == 1 and stall.x86_stdcall_pop_bytes == 4

    iof = karyo.lookup_win32_api("IofCompleteRequest")
    assert iof is not None and iof.is_fastcall and iof.num_args == 2 and iof.x86_stdcall_pop_bytes == 0

    dbg = karyo.lookup_win32_api("DbgPrint")
    assert dbg is not None and dbg.is_variadic and not dbg.has_known_arity and dbg.x86_stdcall_pop_bytes == 0

    assert karyo.lookup_win32_api("TotallyUnknownCustomExport") is None

    # 2. PE64 calling an unknown custom DLL import triggers `res.unknown_apis` + `UserWarning`
    #    with explicit override instructions; supplying `callee_effects` silences both cleanly.
    base_pe64 = tmp_path / "unk_api64_base.exe"
    base_pe64.write_bytes(build_pe64_three_sections(b"\xCC" * 0x200, b"\x00" * 64, b"\x00" * 0x100))
    p0 = karyo.create(base_pe64, tmp_path / "ws_unk64_0", discover_functions=False)
    pe64_path = tmp_path / "unk_api64.exe"
    p0.patch_binary(
        pe64_path,
        functions=[],
        add_imports={
            "KERNEL32.dll": ["VirtualAlloc"],
            "ntdll.dll": ["DbgPrint"],
            "CustomPlugin.dll": ["MySecretApi"],
        },
    )
    p64 = karyo.create(pe64_path, tmp_path / "ws_unk64_1", discover_functions=False)
    imps64 = {imp["name"]: imp for imp in p64.imports}
    secret_iat = imps64["MySecretApi"]["iat_va"]
    secret_stub = imps64["MySecretApi"]["stub_va"]
    valloc_iat = imps64["VirtualAlloc"]["iat_va"]
    dbg_iat = imps64["DbgPrint"]["iat_va"]

    # Caller at 0x140001000: sub rsp, 0x28; call [VirtualAlloc]; call [DbgPrint]; call [MySecretApi]; add rsp, 0x28; ret
    def _call_rip_iat(pc: int, iat_va: int) -> bytes:
        return b"\xFF\x15" + struct.pack("<i", iat_va - (pc + 6))

    code64 = bytearray(b"\x48\x83\xEC\x28")
    code64 += _call_rip_iat(0x140001000 + len(code64), valloc_iat)
    code64 += _call_rip_iat(0x140001000 + len(code64), dbg_iat)
    code64 += _call_rip_iat(0x140001000 + len(code64), secret_iat)
    code64 += b"\x48\x83\xC4\x28\xC3"
    ov64 = p64.overlay
    ov64.add_const(0x140001000, bytes(code64), label="caller_unk64")

    # (a) Unoverridden exploration warns ONLY for MySecretApi (NOT VirtualAlloc or variadic DbgPrint).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_unk = p64.explore_concolic(
            ConcolicConfig(entry_va=0x140001000, num_args=4),
            overlay=ov64,
        )
    assert res_unk.ir.verify()[0]
    assert len(res_unk.unknown_apis) == 1
    diag = res_unk.unknown_apis[0]
    assert diag.name == "MySecretApi"
    assert diag.synth_va == secret_stub
    assert diag.iat_va == secret_iat
    assert "CallBoundarySpec(callee_effects=" in diag.message
    assert "iat_callee_effects(arities={'MySecretApi': <N>})" in diag.message
    user_warns = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warns) == 1 and "MySecretApi" in str(user_warns[0].message)

    # (b) `iat_callee_effects()` warns for MySecretApi; passing unresolved `eff64_unres` to
    #     `CallBoundarySpec(callee_effects=...)` must STILL report `MySecretApi` in `unknown_apis`.
    with warnings.catch_warnings(record=True) as caught_iat:
        warnings.simplefilter("always")
        eff64_unres = p64.iat_callee_effects(overlay=ov64)
    assert any("MySecretApi" in str(w.message) and "arities=" in str(w.message) for w in caught_iat)

    with warnings.catch_warnings(record=True) as caught_unres_exp:
        warnings.simplefilter("always")
        res_unres_exp = p64.explore_concolic(
            ConcolicConfig(
                entry_va=0x140001000,
                num_args=4,
                call_boundary=CallBoundarySpec(callee_effects=eff64_unres),
            ),
            overlay=ov64,
        )
    assert res_unres_exp.ir.verify()[0]
    assert len(res_unres_exp.unknown_apis) == 1
    assert res_unres_exp.unknown_apis[0].name == "MySecretApi"
    assert any("MySecretApi" in str(w.message) for w in caught_unres_exp)

    # Passing `arities` silences both `iat_callee_effects()` and exploration diagnostics.
    with warnings.catch_warnings(record=True) as caught_iat_ok:
        warnings.simplefilter("always")
        eff64 = p64.iat_callee_effects(arities={"MySecretApi": 2}, overlay=ov64)
    assert not caught_iat_ok
    assert eff64[secret_stub].arity == 2
    assert eff64[imps64["DbgPrint"]["stub_va"]].is_variadic is True

    # (c) Exploring with `callee_effects=eff64` emits ZERO unknown_apis and ZERO warnings.
    with warnings.catch_warnings(record=True) as caught_ok:
        warnings.simplefilter("always")
        res_ok = p64.explore_concolic(
            ConcolicConfig(
                entry_va=0x140001000,
                num_args=4,
                call_boundary=CallBoundarySpec(callee_effects=eff64),
            ),
            overlay=ov64,
        )
    assert res_ok.ir.verify()[0]
    assert res_ok.unknown_apis == ()
    assert not caught_ok

    # (d) Variadic x64 API (`DbgPrint`) called with 1 arg then 6 args must NOT clamp Call 2 to 4 args.
    code64_va = bytearray()
    # sub rsp, 0x38
    code64_va += b"\x48\x83\xEC\x38"
    # Call 1: DbgPrint(rcx) -> 4 register args
    code64_va += _call_rip_iat(0x140001080 + len(code64_va), dbg_iat)
    # Call 2: write stack args 5 & 6 at [rsp+0x20] and [rsp+0x28], then call DbgPrint -> 6 args
    code64_va += b"\x48\xC7\x44\x24\x20\x55\x00\x00\x00"  # mov qword ptr [rsp+0x20], 0x55
    code64_va += b"\x48\xC7\x44\x24\x28\x66\x00\x00\x00"  # mov qword ptr [rsp+0x28], 0x66
    code64_va += _call_rip_iat(0x140001080 + len(code64_va), dbg_iat)
    code64_va += b"\x48\x83\xC4\x38\xC3"
    ov64.add_const(0x140001080, bytes(code64_va), label="caller_vararg64")
    res_va = p64.explore_concolic(ConcolicConfig(entry_va=0x140001080, num_args=4), overlay=ov64)
    assert res_va.ir.verify()[0]
    dbg_calls = [ins for ins in res_va.ir.graph().instructions() if ins.opcode == "call" and ins.callee == "__karyo_iat_DbgPrint"]
    assert len(dbg_calls) == 2
    # Operands of a CallInst include the callee as the last operand, so 6 args => 7 operands.
    assert any(len(ins.operands) == 7 for ins in dbg_calls), res_va.ir.text

    # (e) x64 PE importing `NtProtectVirtualMemory` (x86 cleanup-only in win32_abi_db) gets accurate
    #     warning wording (`only x86 stack cleanup bytes are known`, NOT `API ABI not found`).
    pe64_ntp = tmp_path / "unk_api64_ntp.exe"
    p0.patch_binary(pe64_ntp, functions=[], add_imports={"ntdll.dll": ["NtProtectVirtualMemory"]})
    p64_ntp = karyo.create(pe64_ntp, tmp_path / "ws_unk64_ntp", discover_functions=False)
    with warnings.catch_warnings(record=True) as caught_ntp:
        warnings.simplefilter("always")
        _ = p64_ntp.iat_callee_effects()
    assert len(caught_ntp) == 1
    assert "only x86 stack cleanup bytes are known" in str(caught_ntp[0].message)
    assert "API ABI not found" not in str(caught_ntp[0].message)

    # 3. PE32: unknown import guidance (with thunk VA), x86 fastcall 0-pop non-scraping,
    #    explicit empty-symbol `__karyo_iat_VirtualAlloc` & `ExfInterlockedInsertHeadList` defaults,
    #    and folded indirect `VerSetConditionMask` (16-byte stack pop -> 4 i32 args).
    base_pe32 = tmp_path / "unk_api32_base.exe"
    base_pe32.write_bytes(_build_pe32_three_sections(b"\xCC" * 0x200, b"\x00" * 64, b"\x00" * 0x100))
    p32_0 = karyo.create(base_pe32, tmp_path / "ws_unk32_0", discover_functions=False)
    pe32_path = tmp_path / "unk_api32.exe"
    p32_0.patch_binary(
        pe32_path,
        functions=[],
        add_imports={
            "CustomPlugin.dll": ["MySecretApi32"],
            "KERNEL32.dll": ["VirtualAlloc"],
            "ntoskrnl.exe": [
                "ExfReleasePushLock",
                "ExfAcquirePushLockExclusive",
                "ExfInterlockedInsertHeadList",
                "VerSetConditionMask",
            ],
        },
    )
    p32 = karyo.create(pe32_path, tmp_path / "ws_unk32_1", discover_functions=False)
    imps32 = {imp["name"]: imp for imp in p32.imports}
    # 0x401000: call dword ptr [MySecretApi32]; ret
    # 0x401010: jmp dword ptr [MySecretApi32] (thunk scanned by iat_callee_effects)
    code32 = (
        b"\xFF\x15" + struct.pack("<I", imps32["MySecretApi32"]["iat_va"]) + b"\xC3"
    ).ljust(0x10, b"\x90") + (b"\xFF\x25" + struct.pack("<I", imps32["MySecretApi32"]["iat_va"]))
    ov32 = p32.overlay
    ov32.add_const(0x401000, code32, label="caller_unk32")

    with warnings.catch_warnings(record=True) as caught32:
        warnings.simplefilter("always")
        res32 = p32.explore_concolic(ConcolicConfig(entry_va=0x401000, num_args=0), overlay=ov32)
    assert res32.ir.verify()[0]
    assert len(res32.unknown_apis) == 1
    assert "stdcall_pop_bytes" in res32.unknown_apis[0].message
    assert "calling_conv" in res32.unknown_apis[0].message
    assert "iat_callee_effects(arities=" not in res32.unknown_apis[0].message
    assert any("MySecretApi32" in str(w.message) for w in caught32)

    with warnings.catch_warnings(record=True) as caught32_iat:
        warnings.simplefilter("always")
        _ = p32.iat_callee_effects(overlay=ov32)
    assert len(caught32_iat) == 1
    iat32_msg = str(caught32_iat[0].message)
    assert "MySecretApi32" in iat32_msg
    assert f"0x{imps32['MySecretApi32']['stub_va']:x}" in iat32_msg
    assert "0x401010" in iat32_msg
    assert "stdcall_pop_bytes" in iat32_msg and "calling_conv" in iat32_msg
    assert "arities=" not in iat32_msg

    # (a) x86-32 `ExfReleasePushLock` (unknown-arity fastcall, 0 stack pop) with written local at [esp+4]
    #     must pass ONLY (ECX, EDX) and pop 0 bytes — never scraping stack locals into x86_fastcallcc!
    fc_code = bytearray()
    fc_code += b"\x83\xEC\x10"                              # sub esp, 0x10
    fc_code += b"\xC7\x44\x24\x04\x44\x33\x22\x11"          # mov dword ptr [esp+4], 0x11223344 (local!)
    fc_code += b"\xB9\x01\x00\x00\x00"                      # mov ecx, 1
    fc_code += b"\xBA\x02\x00\x00\x00"                      # mov edx, 2
    fc_code += b"\xFF\x15" + struct.pack("<I", imps32["ExfReleasePushLock"]["iat_va"])
    fc_code += b"\xB9\x03\x00\x00\x00"                      # mov ecx, 3
    fc_code += b"\xFF\x15" + struct.pack("<I", imps32["ExfAcquirePushLockExclusive"]["iat_va"])
    fc_code += b"\x83\xC4\x10\xC3"                          # add esp, 0x10; ret
    ov32.add_const(0x401040, bytes(fc_code), label="caller_fc32")
    with warnings.catch_warnings(record=True) as caught_fc:
        warnings.simplefilter("always")
        res_fc = p32.explore_concolic(ConcolicConfig(entry_va=0x401040, num_args=0), overlay=ov32)
    assert res_fc.ir.verify()[0]
    assert res_fc.unknown_apis == ()
    assert not caught_fc
    assert "call x86_fastcallcc i32 @__karyo_iat_ExfReleasePushLock(i32 inreg 1, i32 inreg 2)" in res_fc.ir.text
    assert "call x86_fastcallcc i32 @__karyo_iat_ExfAcquirePushLockExclusive(i32 inreg 3)" in res_fc.ir.text

    # (b) Explicit callee_effects with empty symbol on VirtualAlloc stub AND explicit fastcall symbol
    #     must pick up x86 stdcall (16B) and fastcall (3 args, 4B) defaults cleanly.
    exp_code = bytearray()
    exp_code += b"\x6A\x04\x6A\x03\x6A\x02\x6A\x01"  # push 4; push 3; push 2; push 1
    exp_code += b"\xFF\x15" + struct.pack("<I", imps32["VirtualAlloc"]["iat_va"])
    exp_code += b"\x6A\x09"                          # push 9 (3rd arg on stack)
    exp_code += b"\xB9\x07\x00\x00\x00"              # mov ecx, 7
    exp_code += b"\xBA\x08\x00\x00\x00"              # mov edx, 8
    exp_code += b"\xFF\x15" + struct.pack("<I", imps32["ExfInterlockedInsertHeadList"]["iat_va"])
    exp_code += b"\xC3"
    ov32.add_const(0x401080, bytes(exp_code), label="caller_explicit32")
    res_exp = p32.explore_concolic(
        ConcolicConfig(
            entry_va=0x401080,
            num_args=0,
            call_boundary=CallBoundarySpec(
                callee_effects={
                    imps32["VirtualAlloc"]["stub_va"]: CallEffect("", 4),
                    imps32["ExfInterlockedInsertHeadList"]["stub_va"]: CallEffect("ExfInterlockedInsertHeadList", 3),
                }
            ),
        ),
        overlay=ov32,
    )
    assert res_exp.ir.verify()[0]
    assert "call x86_stdcallcc i32 @__karyo_iat_VirtualAlloc(i32 1, i32 2, i32 3, i32 4)" in res_exp.ir.text
    assert "call x86_fastcallcc i32 @ExfInterlockedInsertHeadList(i32 inreg 7, i32 inreg 8, i32 9)" in res_exp.ir.text

    # (c) Folded indirect x86-32 call to VerSetConditionMask (num_args=3, stack_bytes=16 -> 4 i32 stack args)
    #     reconciles to 4-arg x86_stdcallcc in post-opt (`(x & ~x) + vcm_stub` folds in LLVM InstCombine).
    vcm_stub = imps32["VerSetConditionMask"]["stub_va"]
    fold_code = bytearray()
    fold_code += b"\x8B\x44\x24\x04"                    # mov eax, [esp+4]
    fold_code += b"\x89\xC1"                            # mov ecx, eax
    fold_code += b"\xF7\xD1"                            # not ecx
    fold_code += b"\x21\xC8"                            # and eax, ecx
    fold_code += b"\x05" + struct.pack("<I", vcm_stub)  # add eax, vcm_stub
    fold_code += b"\x6A\x04\x6A\x03\x6A\x02\x6A\x01"    # push 4; push 3; push 2; push 1
    fold_code += b"\xFF\xD0"                            # call eax
    fold_code += b"\xC3"                                # ret
    ov32.add_const(0x4010C0, bytes(fold_code), label="caller_fold_vcm32")
    res_vcm = p32.explore_concolic(ConcolicConfig(entry_va=0x4010C0, num_args=1), overlay=ov32)
    assert res_vcm.ir.verify()[0]
    assert "call x86_stdcallcc i32 @__karyo_iat_VerSetConditionMask(i32 1, i32 2, i32 3, i32 4)" in res_vcm.ir.text

    # (d) x86-32 variadic `CallEffect` enforces `cdecl` (`CallingConv::C`), never attaches `inreg`
    #     past `fdecl->arg_size() == 0`, and passes LLVM verification even if `calling_conv` is
    #     passed as `"fastcall"` or `"stdcall"`.
    va32_code = b"\x6A\x02\x6A\x01\xFF\x15" + struct.pack("<I", imps32["MySecretApi32"]["iat_va"]) + b"\x83\xC4\x08\xC3"
    ov32.add_const(0x401100, va32_code, label="caller_va32")
    for cc in ("fastcall", "stdcall"):
        res_va32 = p32.explore_concolic(
            ConcolicConfig(
                entry_va=0x401100,
                num_args=0,
                call_boundary=CallBoundarySpec(
                    callee_effects={
                        imps32["MySecretApi32"]["stub_va"]: CallEffect(
                            "MyVarArg32", arity=2, calling_conv=cc, is_variadic=True
                        )
                    }
                ),
            ),
            overlay=ov32,
        )
        assert res_va32.ir.verify()[0], res_va32.ir.text
        assert "call i32 (...) @MyVarArg32(i32 1, i32 2)" in res_va32.ir.text

    # Folded indirect x86_fastcallcc call to a variadic target must fail closed cleanly in post-opt.
    va32_fold = bytearray()
    va32_fold += b"\x8B\x44\x24\x04\x89\xC1\xF7\xD1\x21\xC8"  # eax = arg0 & ~arg0 (folds to 0 in post-opt)
    va32_fold += b"\x05" + struct.pack("<I", imps32["MySecretApi32"]["stub_va"])
    va32_fold += b"\xB9\x01\x00\x00\x00\xBA\x02\x00\x00\x00"  # mov ecx, 1; mov edx, 2
    call_va32_fold = 0x401140 + len(va32_fold)
    va32_fold += b"\xFF\xD0\xC3"                              # call eax; ret
    ov32.add_const(0x401140, bytes(va32_fold), label="caller_va32_fold")
    res_va32_fold = p32.explore_concolic(
        ConcolicConfig(
            entry_va=0x401140,
            num_args=1,
            call_boundary=CallBoundarySpec(
                site_effects={call_va32_fold: CallEffect("", arity=2, calling_conv="fastcall")},
                callee_effects={
                    imps32["MySecretApi32"]["stub_va"]: CallEffect("MyVarArg32", arity=-1, is_variadic=True)
                },
            ),
        ),
        overlay=ov32,
    )
    assert res_va32_fold.ir.verify()[0], res_va32_fold.ir.text
    assert "@MyVarArg32" not in res_va32_fold.ir.text







