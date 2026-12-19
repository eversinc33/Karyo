"""Synthetic Python tests for Karyo's read-only discovery and forensics primitives.

Covers all 6 discovery primitives exposed via Python:
1. `LiftedIR.diagnose_indirect_sites()` / `ConcolicResult.diagnose_sites()`
2. `LiftedIR.inspect_global_memory()`
3. `LiftedIR.diagnose_residual_loads()`
4. `Project.pdata_callees_in_range()` & `Project.external_ranges_from_pdata()`
5. `ConcolicResult.walk_profile`
6. `Project.call_graph()`
"""

from __future__ import annotations

import struct
from pathlib import Path

import karyo


def test_ir_discovery_primitives_end_to_end() -> None:
    """Exercise indirect-site forensics, global memory clustering, and residual load forensics."""
    ov = karyo.OverlayMap()
    ov.add_const(0x140020000, bytes(range(64)), label=".rdata")
    ov.add_mutable(0x140030000, bytes(64), label=".data")

    # 1. Indirect site blocked by symbolic arg + mutable memory.
    ir_sites = karyo.module_from_ir(
        """
declare void @karyo.jump_indirect(i64, i64, i64)

define i64 @sub_140001000(i64 %arg0, i64 %arg1) {
entry:
  %c = icmp eq i64 %arg1, 0
  br i1 %c, label %arg_site, label %mut_site

arg_site:
  %t0 = xor i64 %arg0, 305419896
  call void @karyo.jump_indirect(i64 %t0, i64 5368713216, i64 1), !karyo.site !0, !karyo.va !2
  unreachable

mut_site:
  %p = inttoptr i64 5368905728 to ptr addrspace(1)
  %t1 = load i64, ptr addrspace(1) %p, align 8
  call void @karyo.jump_indirect(i64 %t1, i64 5368713232, i64 2), !karyo.site !1, !karyo.va !3
  unreachable
}

!0 = !{i64 1}
!1 = !{i64 2}
!2 = !{i64 5368713216}
!3 = !{i64 5368713232}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    sites = ir_sites.diagnose_indirect_sites(overlay=ov)
    assert len(sites) == 2
    by_id = {s.site_id: s for s in sites}
    assert by_id[1].reason == "symbolic_arg_dependent"
    assert by_id[1].suggestion
    assert by_id[2].reason == "blocked_by_mutable_memory"
    assert 0x140030000 in by_id[2].blocking_vas
    only_2 = ir_sites.diagnose_indirect_sites(overlay=ov, site_id=2)
    assert len(only_2) == 1 and only_2[0].site_id == 2

    # 2. Global memory clustering: atomic lock + readonly table + non-escaping arena candidate.
    ir_mem = karyo.module_from_ir(
        """
define i64 @sub_140001000(i64 %x) {
entry:
  %plock = inttoptr i64 5368905728 to ptr addrspace(1)
  %cmpx = cmpxchg ptr addrspace(1) %plock, i32 0, i32 1 seq_cst seq_cst
  %pctx0 = inttoptr i64 5368906240 to ptr addrspace(1)
  %pctx1 = inttoptr i64 5368906248 to ptr addrspace(1)
  store i64 %x, ptr addrspace(1) %pctx0, align 8
  store i64 7, ptr addrspace(1) %pctx1, align 8
  %v0 = load i64, ptr addrspace(1) %pctx0, align 8
  %v1 = load i64, ptr addrspace(1) %pctx1, align 8
  %ptbl = inttoptr i64 5368840192 to ptr addrspace(1)
  %tv = load i8, ptr addrspace(1) %ptbl, align 1
  %tv64 = zext i8 %tv to i64
  store i32 0, ptr addrspace(1) %plock, align 4
  %s0 = add i64 %v0, %v1
  %s1 = add i64 %s0, %tv64
  ret i64 %s1
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    ov2 = karyo.OverlayMap()
    ov2.add_const(0x140020000, bytes(range(64)), label=".rdata")
    ov2.add_mutable(0x140030000, bytes(0x400), label=".data")
    clusters = ir_mem.inspect_global_memory(overlay=ov2, cluster_gap_bytes=64)
    by_base = {c.base_va: c for c in clusters}
    assert 0x140020000 in by_base
    assert by_base[0x140020000].classification == "readonly_table"
    assert 0x140030000 in by_base
    assert by_base[0x140030000].classification == "atomic_lock"
    assert by_base[0x140030000].atomic_count >= 1
    assert by_base[0x140030000].restored_or_zeroed_on_exit is True
    assert 0x140030200 in by_base
    assert by_base[0x140030200].classification == "arena_candidate"
    assert by_base[0x140030200].written_before_read is True

    # 3. Residual load forensics: phi_ptr + non_const_overlay + arg_or_global_deref.
    ir_loads = karyo.module_from_ir(
        """
define i64 @sub_140001000(i64 %arg0, i1 %cond) {
entry:
  %pa = inttoptr i64 5368840192 to ptr addrspace(1)
  %pb = inttoptr i64 5368840200 to ptr addrspace(1)
  br i1 %cond, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %pphi = phi ptr addrspace(1) [ %pa, %left ], [ %pb, %right ]
  %lphi = load i64, ptr addrspace(1) %pphi, align 8
  %pmut = inttoptr i64 5368905728 to ptr addrspace(1)
  %lmut = load i64, ptr addrspace(1) %pmut, align 8
  %parg = inttoptr i64 %arg0 to ptr addrspace(1)
  %larg = load i64, ptr addrspace(1) %parg, align 8
  %s0 = add i64 %lphi, %lmut
  %s1 = add i64 %s0, %larg
  ret i64 %s1
}
""",
        arch="x86_64",
        entry_va=0x140001000,
    )
    rep = ir_loads.diagnose_residual_loads(overlay=ov2, max_examples=4)
    assert rep.total_target_loads == 3
    reasons = {g.reason: g for g in rep.groups}
    assert "phi_ptr" in reasons and reasons["phi_ptr"].count == 1
    assert "non_const_overlay" in reasons and reasons["non_const_overlay"].count == 1
    assert "arg_or_global_deref" in reasons and reasons["arg_or_global_deref"].count == 1


def test_project_discovery_and_walk_profile(tmp_path: Path) -> None:
    """Exercise `walk_profile`, `diagnose_sites`, `pdata_callees_in_range`, and `call_graph`."""
    base = 0x140001000
    # Synthetic x64 code:
    # 0x140001000 (root): call 0x140001020; jmp r8 (open indirect site)
    # 0x140001020 (callee): mov eax, 42; ret
    code = bytearray(b"\xCC" * 0x40)
    # call +0x1B (0x140001000 + 5 + 0x1B = 0x140001020); jmp r8
    code[0x00:0x08] = b"\xE8" + struct.pack("<i", 0x1B) + b"\x41\xFF\xE0"
    # mov eax, 42; ret
    code[0x20:0x26] = b"\xB8\x2A\x00\x00\x00\xC3"

    proj = karyo.from_raw_code("x86_64", 0x140000000, base, bytes(code), tmp_path / "ws")

    # Static call graph: callee (0x140001020) must precede root (0x140001000) in bottom_up_order.
    cg = proj.call_graph(base, max_depth=4, max_nodes=32)
    assert cg.root_va == base
    node_vas = {n.va for n in cg.nodes}
    assert base in node_vas and (base + 0x20) in node_vas
    assert any(e.from_va == base and e.to_va == base + 0x20 and e.kind == "direct_call" for e in cg.edges)
    assert cg.bottom_up_order.index(base + 0x20) < cg.bottom_up_order.index(base)

    # Concolic exploration produces populated walk_profile and diagnose_sites().
    cfg = karyo.ConcolicConfig(
        entry_va=base,
        num_args=3,
        call_boundary=karyo.CallBoundarySpec(
            external_ranges=[(base + 0x20, base + 0x30)],
            callee_effects={base + 0x20: karyo.CallEffect("helper_42", arity=0)},
        ),
        indirect=karyo.ConcolicIndirectSpec(finite_domain=False),
        post_opt=karyo.ConcolicPostOptSpec(level="none"),
    )
    res = proj.explore_concolic(cfg)
    assert res.walk_profile is not None
    assert res.walk_profile.total_live_nodes >= 1
    assert len(res.walk_profile.hot_vas) >= 1
    assert any(c.symbol_name == "helper_42" and c.call_count >= 1 for c in res.walk_profile.external_calls)
    # `r8` is Win64-volatile and clobbered by `helper_42`, so `jmp r8` is `blocked_by_call_return`.
    diags = res.diagnose_sites(overlay=proj.overlay)
    assert len(diags) == 1
    assert diags[0].reason == "blocked_by_call_return"
    assert proj.pdata_callees_in_range(base, [(base, base + 0x40)]) == []
    assert proj.external_ranges_from_pdata(base, [(base, base + 0x40)]) == []
